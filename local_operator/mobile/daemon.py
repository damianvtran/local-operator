"""The mobile daemon: one process, the phone-facing control plane.

``lop mobile serve`` runs this. It is deliberately small because the design
moved the hard parts elsewhere: sessions fold themselves into projections
(:mod:`.projection`), discovery is a directory scan (:mod:`.registry`), auth
is a signed cookie (:mod:`.auth`). What remains here is plumbing with three
moving parts:

- **Adoption** — scan the record directory, dial each live registrant's
  control socket with the record's key, and relay its projection pushes into
  an in-memory table the web layer reads. Owned sessions (started from the
  phone) register through the SAME socket path — every phone-visible session
  has one shape, so the web layer never branches on ownership.
- **The web app** — a Starlette application serving the built SPA, a small
  REST surface, and the SSE stream. SSE, never WebSocket, on the phone leg:
  an identity proxy's login redirect cannot be followed by a WebSocket
  handshake, so every realtime push here is an EventSource repaint.
- **Repaint, not deltas** — every push is the whole projection for one
  session. No delta protocol means no drift; caps in the fold keep repaints
  cheap.

Threading: one asyncio loop. Session runtimes run their own loops in their own
processes; this loop only dials them. Blocking work (session construction,
which reads provider catalogues) goes through ``asyncio.to_thread`` so a
phone starting a session never stalls the SSE streams of the others.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import copy
import functools
import gzip
import hashlib
import hmac
import html
import inspect
import io
import json
import logging
import math
import os
import re
import secrets
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Literal,
    Mapping,
    NamedTuple,
    Protocol,
)

if TYPE_CHECKING:
    from starlette.requests import Request

    # Both names serve ANNOTATIONS here and neither is redundant: this block is
    # `TYPE_CHECKING`-only, so the runtime objects come from the function-local
    # imports (`JSONResponse` at :2963, `Response` at :5529), while the
    # annotations spell the wider `Response` for the notification refusal helper
    # and `JSONResponse` for the rest of the module.
    from starlette.responses import JSONResponse, Response

    from local_operator.clients._http import APIError
    from local_operator.mobile.attach_client import AttachClient
    from local_operator.mobile.projection import LiveInlineUiEnvelope
    from local_operator.mobile.push_transport import PushLane
    from local_operator.mobile.push_worker import PushWorker
    from local_operator.mobile.types import ContinuationCommand
    from local_operator.providers.auth_store import StoredCredential
    from local_operator.skills.discovery import Skill
    from local_operator.skills.invoke import ExpandedInvocation

from local_operator.asks import answer_proof
from local_operator.harness.approval import (
    frame_authority,
    handshake_proof,
    handshake_proof_ok,
    is_wire_hex,
    operator_cap_for,
    operator_nonce,
    request_proof,
)
from local_operator.i18n import catalogues
from local_operator.i18n.frames import config_frame_payload
from local_operator.i18n.keys import relay_login
from local_operator.i18n.messages import Msg, render
from local_operator.i18n.resolve import locale_direction, resolve_language
from local_operator.macos_disclaim import DeadBootstrapError, spawn_disclaimed
from local_operator.mobile import mesh as mobile_mesh
from local_operator.mobile import projects as mobile_projects
from local_operator.mobile import push_devices as mobile_push_devices
from local_operator.mobile import push_handles
from local_operator.mobile.auth import (
    COOKIE_NAME,
    check_password,
    cookie_expiry,
    sign_cookie,
    verify_cookie,
)
from local_operator.mobile.community import community_routes
from local_operator.mobile.start_receipts import CAPABILITY as START_CAPABILITY
from local_operator.mobile.start_receipts import (
    START_BODY_MAX_BYTES,
    StartReceipts,
    StartRefusal,
    canonical_request,
    start_effort,
    start_target,
)
from local_operator.mobile.transfer_receipts import (
    ReceiptsUnreadable,
    TransferConflict,
    TransferReceipts,
    Unclaimed,
)
from local_operator.mobile.types import (
    CHILD_OPS,
    PROJECTION_TRANSCRIPT_LIMIT,
    PROTOCOL_VERSION,
    ImageRefsUnsupported,
    SessionProjection,
    SessionRecord,
    SubagentRow,
    has_image_refs,
)
from local_operator.network.types import MeshRefusal
from local_operator.session.creation import session_created_at
from local_operator.session.inline_ui_text import INLINE_UI_IMAGE_GRID_V1, INLINE_UI_V1
from local_operator.session.media import SUPPLEMENT_FILE_TYPES as _SUPPLEMENT_FILE_TYPES
from local_operator.session.media import SUPPLEMENT_JOB as _SUPPLEMENT_JOB
from local_operator.session.runtime import registry, standby
from local_operator.session.runtime.types import ENGAGED_ENV, reported_subagent_count

try:
    # The carriage capability token (mobile STT). cf9f's PR adds this beside the
    # other record-capability tokens; until that branch lands the name is absent,
    # and the two gates that ask it (the relay strip in ``MobileDaemon.request``
    # and the attach client's support flag) must fail CLOSED — strip the
    # annotation — rather than break this module's import.
    from local_operator.session.runtime.types import INPUT_MODE_CAPABILITY
except ImportError:  # pragma: no cover — only on a pre-carriage tree
    INPUT_MODE_CAPABILITY = ""
from local_operator.session.runtime.types import (
    ASK_ATTACHMENTS_CAPABILITY,
    ASK_ATTACHMENTS_UNSUPPORTED,
    BUSY_DELIVERY_CAPABILITY,
    BUSY_DELIVERY_UNSUPPORTED,
    IMAGE_REFS_CAPABILITY,
)
from local_operator.session.store_failures import store_failure
from local_operator.tui.sidebar_pins import PINS_FILE, read_pins, set_pin

# stdlib-only module (no httpx/starlette), unlike `tunnels.gateway` below.
from local_operator.tunnels.request_log import note_reason

_COMMAND_HTTP_HEADERS: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "lop_cmd_http_headers", default=None
)
logger = logging.getLogger(__name__)
#: The gateway's own spelling (``tunnels.gateway.STREAM_CLEANUP_FAILED``): one
#: name for the one failure class, with the logger name carrying the surface.
#: COPIED rather than imported on purpose — ``tunnels.gateway`` imports httpx,
#: jwt and starlette at module scope, while this module defers starlette into
#: ``build_app`` so a ``lop`` installed without the server extra never imports
#: it. Importing the constant would put that whole stack on every CLI start.
STREAM_CLEANUP_FAILED = "stream cleanup failed"


async def _cleanup_stream(close: Callable[..., Any] | None) -> None:
    """Run one stream cleanup, reporting a failure instead of raising it.

    Every phone stream cleans up in two places, and both can be running with an
    exception already in flight: the response's ``finally`` (a cancellation
    parked on ``send``) and the body generator's own ``finally`` (a plain client
    disconnect cancels the generator mid-await, where the response never sees
    the failure). The second shape is why the generator routes through here too
    — an exception escaping its cleanup replaces the request's CancelledError
    and surfaces as uvicorn's "Exception in ASGI application" for what is only
    a failed detach. ``CancelledError`` is a BaseException and still propagates.

    Both shapes are accepted because the two callers differ: a route detaches
    its subscriber synchronously, while the response closes an async generator.
    """
    if close is None:
        return
    try:
        outcome = close()
        if inspect.isawaitable(outcome):
            await outcome
    except Exception:
        logger.warning(STREAM_CLEANUP_FAILED, exc_info=True)


#: How often the record directory is scanned. Records change rarely (a
#: session starts or dies); the scan is cheap, and 2 s makes a new terminal
#: session appear on the phone before the user reaches for it.
SCAN_INTERVAL_S = 2.0

#: THE ONE HEALTH WINDOW behind the phone header's status dot
#: (``SessionProjection.heartbeat_stale``): an owner is "not answering" once
#: BOTH its record's ``heartbeat_at`` and the last projection frame this relay
#: received from it are older than this.
#:
#: WHY ``HEARTBEAT_TIMEOUT_S`` (45 s = three ``HEARTBEAT_INTERVAL_S`` beats).
#: It is the bound ``registry.classify`` already calls ``wedged`` and the
#: catalogue words as "not answering", so the dot, the session list and the
#: desktop catalogue flip on the same evidence at the same moment instead of
#: three surfaces disagreeing for 30 s. One interval would flicker on a single
#: late beat — the beat is written by the runtime's own event loop, which a
#: busy turn starves (see ``HEARTBEAT_INTERVAL_S``) — and anything longer only
#: delays a true report.
#:
#: WHY THE FRAME CLOCK TOO. A streaming turn starves exactly that loop, so its
#: beat can go 100 s+ stale while the session pushes frames many times a
#: second: alive and answering, which the dot must paint GREEN. A fresh frame
#: is therefore as good as a fresh beat; yellow needs both to be quiet.
SESSION_HEALTH_WINDOW_S = registry.HEARTBEAT_TIMEOUT_S

#: The bound on ONE push-worker pass, for the tick hook in ``_scan_once`` (S5).
#:
#: Deliberately ABOVE the 30 s the repo's own outbound Radient calls carry
#: (``tunnels/api.py``) so a transport that bounds itself is never cut off
#: mid-call — which matters because a pass cut off mid-call leaves the emit
#: in flight while the next pass may start. The worker's own single-claimant
#: guard is what makes that safe either way; this bound only stops a transport
#: that ignores its rule from holding the scan open indefinitely.
PUSH_TICK_TIMEOUT_S = 45.0

#: The pin-file fingerprint before the first scan has looked. Distinct from
#: ``None`` ("no file"), which is a real observation the first tick must still
#: compare against -- see ``MobileDaemon._refresh_pins_if_changed``.
_PINS_UNREAD = object()

#: The list-doorbell fingerprint before the first scan pass has looked. Distinct
#: from ``None`` ("no stamp file yet"), which is itself a real baseline: the
#: first pass must only record it, never drop warm caches on daemon start.
_LIST_SIGNAL_UNREAD = object()

#: Backoff before re-dialing a refused control socket. A registrant whose
#: record is fresh but whose socket refuses is mid-restart; hammering it
#: buys nothing.
REDIAL_BACKOFF_S = 5.0

#: SSE keepalive cadence — under the 60 s idle cutoff of common proxies, and
#: well under BOTH clients' 35 s silence watchdogs (the web relay's
#: ``openEventStream`` and the native app's ``relay/sse.ts``). At 25 s one
#: delayed keepalive was enough to trip a watchdog on a healthy stream; 15 s
#: leaves two chances inside the window. The tunnel gateway's own comment
#: already assumed 15 s for how quickly a backend revoke stops reads.
SSE_KEEPALIVE_S = 15.0

# Startup is acknowledged only after the authenticated welcome and control
# connection. The separate handoff lease bounds an abandoned HTTP response;
# it is NOT a session deadline. A real SSE subscriber holds its own viewer.
SESSION_START_TIMEOUT_S = 30.0
PHONE_HANDOFF_S = 60.0

#: How long a phone PROMPT WAKE may take to reach a runtime before it counts as
#: a real failure. Measured, not guessed: the wake supervisor's engagements
#: (the same ``engage_runtime`` path, its "took" log lines, Nov 21-23 2026) gave
#: n=2845, p50 10.1 s, p90 39.1 s, p99 106.8 s, max 169.6 s, and 34% exceeded
#: the 15 s ``ACK_TIMEOUT_S`` this path used to share with the ack. 180 s sits
#: above that observed max and matches ``wakes.supervisor.WAKE_DEADLINE_S``, the
#: bound already in production for the same boot.
#:
#: The phone composer's ``WAKE_SETTLED_BOUND_MS``
#: (``mobile/web/src/components/composer.tsx``) is derived from this value: it
#: is how long after a ``waking`` receipt a composer that missed the one-shot
#: ``wake_failed`` frame treats the wake as settled. Raise that bound with this
#: one; ``composer.wake-bound.test.ts`` fails if it falls below this deadline
#: plus its slack.
PROMPT_WAKE_DEADLINE_S = 180.0

#: How long ``/command`` holds a cold prompt open before answering "waking" when
#: it has seen neither an outcome nor a construction. Equal to the pre-change
#: ``ACK_TIMEOUT_S`` so no request waits longer than it did before; the common
#: cold case answers far sooner, the moment ``engage_runtime`` reports a runtime
#: constructing (``on_constructing``).
PROMPT_WAKE_ACK_WINDOW_S = 15.0

#: The ``detail`` of a "waking" acknowledgement. Not "prompt admitted": the
#: prompt is not admitted yet, and the receipt must not claim otherwise (see
#: ``engage_session_client``'s note on receipts). Clients key on ``waking``.
PROMPT_WAKE_DETAIL = "session is waking"

#: How long a conversation stays VIEWED after its last phone stream closes.
#:
#: A closed stream is usually not a phone that left. The tunnel gateway ends
#: every proxied response at its 60 s lease (``tunnels/gateway.py``
#: ``MAX_STREAM_SECONDS``, a security property that stays), a network change
#: drops the socket, and a list-to-session navigation closes one stream and
#: opens the next. Each of those used to run the whole last-viewer teardown —
#: release the attach client, ``unwatch`` the runtime, prune the projection
#: generation — and then the reconnect re-dialled and re-``watch``ed it, once a
#: minute per open conversation over a tunnel. Holding the view for a grace
#: makes a reconnect inside it a no-op on the runtime side. 20 s covers the
#: rotation reopen (<1 s), the web client's 5 s stream linger and a phone's
#: network handover, while staying far inside the runtime's own idle clocks
#: (``docs/design-idle-reap.md``: minutes), so a phone that really left still
#: releases the session promptly. ``0`` restores the immediate teardown.
PHONE_VIEW_GRACE_S = 20.0

#: Minimum spacing between projection frames on ONE ``/events`` stream.
#:
#: A streaming runtime pushes ~30 repaints/s and every one is a FULL capped
#: projection (repaints, never deltas). Forwarding each one saturated a phone
#: link behind a tunnel — the stream fell behind its own producer and the
#: phone showed stale text. Frames are full snapshots, so only the newest one
#: carries information: the stream sends the first frame at once, then at most
#: one frame per interval, and always flushes the trailing one. 100 ms is
#: below what a reader perceives as lag on streaming prose.
PROJECTION_FRAME_INTERVAL_S = 0.1

#: Minimum spacing between list frames on ONE ``/api/sessions/events`` stream.
#:
#: Every projection push from EVERY live session rings the list doorbell
#: (``notify_list_changed``), so K streaming sessions rang it ~30·K times a
#: second, and each ring rebuilt and re-sent the whole list. The list shows
#: badges and ordering, not streaming text; 400 ms keeps a badge change
#: prompt while bounding the stream to 2.5 builds/s however busy the
#: machine is. A frame byte-identical to the last one sent is suppressed too.
LIST_FRAME_INTERVAL_S = 0.4

#: Default daemon port. Loopback only; remote access is a tunnel's job.
DEFAULT_PORT = 4098

#: Projection summaries and their route detail are one cache unit. The daemon
#: may see many historical sessions over its lifetime, so bound both together;
#: evicting detail alone leaves a retained projection advertising dead routes.
MAX_RETAINED_SESSION_PROJECTIONS = 64

#: TTL for the summaries cache. The durable half of a listing is a 100-directory
#: scan plus bounded head reads (300 ms to several seconds under loop
#: contention, measured on the operator's 3,925-session store), and a live
#: session repaints the list ~30x/s — without a TTL every repaint re-ran that
#: scan and starved every other request on the single daemon loop. The TTL is
#: the staleness bound for the DURABLE half only (a new terminal session
#: appears within it); live-projection fields are merged fresh on every call,
#: so streaming/pending state never ages. Structural changes (registration,
#: heartbeat, wake, session death) invalidate the cache outright via
#: ``notify_list_changed``, so the TTL is only what a quiet machine pays.
SUMMARIES_CACHE_TTL_S = 1.0
#: Longer TTL for the expensive durable-session directory walk, guarded by
#: ``os.stat(sessions_dir).st_mtime_ns`` so newly created/deleted session
#: directories still trigger an immediate refresh.
DURABLE_ROWS_TTL_S = 10.0

#: How long ONE built ``GET /api/models`` answer is reused outright.
#:
#: Every call used to open the credential store, build a ``ProviderController``,
#: read each provider's cached catalogue, rank ~1,455 entries and serialise
#: ~234 KB -- 140-500 ms of GIL-holding work per request on the operator's
#: machine (tunnel request log, 2026-11-14: p50 281 ms, n=17), and the app asks
#: twice per screen open (pairs logged 10-30 ms apart). Those pairs, and the
#: re-opens minutes apart, are what this bound answers; the credential/config
#: fingerprint (:func:`_models_fingerprint`) still rebuilds at once on a login,
#: logout or default change, so the TTL is only a provider-side freshness bound.
MODELS_FRESH_S = 60.0

#: Past :data:`MODELS_FRESH_S`, an UNCHANGED fingerprint is answered from the
#: last build while ONE background rebuild refreshes it (stale-while-revalidate).
#:
#: The build's live pass refetches a provider listing older than
#: ``PICKER_TTL_S`` (15 min) ON THE REQUEST PATH, so the first sheet open after
#: any 15-minute idle paid the provider round trips: 1,360 ms and 1,452 ms in
#: the operator's log, both first-after-idle, against 140-500 ms otherwise.
#: The bound is the catalogue's own discovery TTL
#: (``model.catalogue.DEFAULT_TTL_S``, 24 h): older than that, the listing is
#: rebuilt before answering, exactly as before.
MODELS_STALE_S = 24 * 60 * 60.0

#: The bound on ONE bulk receipt call (``POST /api/attention/seen``).
#:
#: 1..500, the desktop contract's own bound (``SeenMany``'s ``max_length``):
#: the catalogue's maximum page, so a client can always send every unread row
#: it rendered in one call and never has to chunk a single user gesture. The
#: worst-case body is ~30 KB against the 900 KB control-frame limit.
SEEN_MANY_MAX_ITEMS = 500

#: The completion-token shape a bulk item may name, spelled once here: the
#: desktop route's own ``RequestID`` pattern (``server/routes/desktop_sessions.py``),
#: which is the canonical UUID the runtime mints (``str(uuid.uuid4())``; the
#: durable writer derives a uuid5). Refusing a malformed token at the SHAPE
#: layer (422) is what keeps this route's status semantics identical to
#: ``SeenItem``'s, instead of letting the store answer ``unknown`` for a string
#: that was never a token.
_COMPLETION_TOKEN_RE = re.compile(r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$")

#: The wire name for "the durable half of this listing could not be re-read".
#:
#: The phone's conversation list is MEMBERSHIP: the client replaces everything
#: it is showing with this frame, so a read that failed may not be published as
#: an empty list any more than it may be on the desktop sidebar. When the scan
#: cannot be walked the daemon now serves the last listing it actually read and
#: names the failure here, so a client can say "couldn't refresh" instead of
#: rendering a confident negative.
#:
#: DELIBERATELY ITS OWN WORD, not one of ``session.catalog.DECORATION_SOURCES``:
#: those name decorations whose failure costs a MARK while the rows stand, and
#: this names a failure of the read the rows THEMSELVES came from. A renderer
#: that treated the two as one vocabulary would under-report this one.
DEGRADED_DURABLE_LISTING = "sessions"

#: The mobile transcription upload: byte cap and format allowlist.
#:
#: Duration is bounded CLIENT-side (the recorder's 120 s cap) because the server
#: cannot decode duration cheaply; the byte cap is the server's own bound, and 20
#: MB covers two minutes of every codec a phone records with, with headroom.
#: The allowlist is compared on the BARE media type (lowercased): the recorder's
#: ``Blob.type`` carries codec parameters ("audio/webm;codecs=opus"), and the
#: list is the set of containers those parameters decorate.
STT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
STT_MIME_ALLOWLIST = frozenset(
    {
        "audio/mp4",
        "audio/webm",
        "audio/ogg",
        "audio/mpeg",
        "audio/wav",
        "audio/x-m4a",
        "audio/aac",
    }
)
#: The 413 sentence, derived from the cap so the copy can never claim a limit
#: the constant does not enforce.
STT_TOO_LARGE_ERROR = (
    f"Recording is too large — the limit is {STT_MAX_UPLOAD_BYTES // (1024 * 1024)} MB. "
    "Try a shorter clip."
)

#: Per-file RAM ceiling for mobile Voice Lock calibration samples (RFC §5.2 B4).
#: Matches ``agent-server`` and ``server/routes/stt.py``'s 10 MiB cap; clips are
#: parsed strictly in memory so biometric audio never spills to ``/tmp``.
VOICE_PROFILE_MAX_FILE_BYTES = 10 * 1024 * 1024
#: Multipart framing/field overhead slack above the per-file audio budget.
VOICE_PROFILE_MULTIPART_SLACK = 256 * 1024
#: Default max calibration samples per profile when Radient omits the ceiling.
VOICE_PROFILE_DEFAULT_MAX_SAMPLES = 8
#: Strict profile_id pattern preventing path traversal before calling Radient.
VOICE_PROFILE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
#: Upstream Radient statuses preserved verbatim so mobile clients can react to
#: auth, profile state, quality rejections, rate limits, and outages.
_VOICE_PROFILE_PASSTHROUGH_STATUSES = frozenset({400, 401, 403, 404, 409, 413, 422, 429, 503})
_VOICE_PROFILE_DEFAULT_EXT_BY_MIME: dict[str, str] = {
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
}


class _VoiceProfileBodyTooLarge(Exception):
    """Raised when a voice-profile multipart upload exceeds the RAM ceiling."""


class _BoundedMemoryFile(io.BytesIO):
    """Strict in-memory buffer for voice-profile audio clips (RFC §5.2 B4).

    Biometric calibration clips up to 10 MiB must never roll over to ``/tmp``.
    Setting ``_rolled = False`` and ``_max_size = 0`` keeps Starlette's
    ``UploadFile._in_memory`` true (zero temp files, zero threadpool rollover)
    and aborts immediately if the uploaded audio crosses ``max_bytes``.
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


def _upstream_voice_profile_error_message(exc: APIError) -> str:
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
    return str(exc).strip() or "Voice profile request failed."


def _voice_profile_api_error_response(exc: APIError) -> tuple[int, str, dict[str, Any]]:
    """Map an upstream Radient voice-profile ``APIError`` onto ``(status, code, body)``.

    Mirrors ``server/routes/stt.py::_raise_voice_profile_api_error`` so mobile
    receives the exact promoted quality codes (``enrollment_too_short``,
    ``enrollment_low_snr``, ``enrollment_clipped``,
    ``enrollment_multi_speaker_detected``, ``sample_limit_reached``,
    ``voice_profile_not_found``, ``personal_auth_required``,
    ``isolation_unavailable``) and optional ``sample_index``.
    """
    from local_operator.stt.voice_lock import (
        CODE_ISOLATION_UNAVAILABLE,
        extract_radient_enrollment_error,
    )

    code, sample_index = extract_radient_enrollment_error(exc)
    raw_status = exc.status_code
    if raw_status in _VOICE_PROFILE_PASSTHROUGH_STATUSES:
        status_code = raw_status
    elif raw_status is None or code == CODE_ISOLATION_UNAVAILABLE:
        status_code = 503
    else:
        status_code = 502
    effective_code = code or (
        CODE_ISOLATION_UNAVAILABLE if status_code == 503 else "voice_profile_upstream"
    )
    body: dict[str, Any] = {
        "error": _upstream_voice_profile_error_message(exc),
        "code": effective_code,
    }
    if sample_index is not None:
        body["sample_index"] = sample_index
    return status_code, effective_code, body


async def _mobile_voice_lock_radient_client(
    cfg_dir: Path,
) -> tuple[Any | None, tuple[int, str, dict[str, Any]] | None]:
    """Resolve a strictly personal-OAuth ``RadientClient`` for mobile Voice Lock routes.

    Enforces RFC §5.1 / B1: biometric voice-profile calls require a personal
    Radient OAuth session and never fall back to org/tenant API keys or ambient
    ``RADIENT_API_KEY``.
    """
    from pydantic import SecretStr

    from local_operator.clients.radient import RadientClient
    from local_operator.env import (
        DEFAULT_RADIENT_API_BASE_URL,
        resolve_radient_api_base_url,
    )
    from local_operator.providers.radient_credentials import (
        org_destination_refused_sentence,
        org_oauth_destination_allowed,
        resolve_radient_oauth_access,
    )
    from local_operator.stt.voice_lock import CODE_PERSONAL_AUTH_REQUIRED

    base_url = resolve_radient_api_base_url()
    access = await resolve_radient_oauth_access(cfg_dir, base_url)
    if access is None:
        if not org_oauth_destination_allowed(base_url):
            return None, (
                400,
                CODE_PERSONAL_AUTH_REQUIRED,
                {
                    "error": org_destination_refused_sentence(
                        base_url, DEFAULT_RADIENT_API_BASE_URL
                    ),
                    "code": CODE_PERSONAL_AUTH_REQUIRED,
                },
            )
        return None, (
            403,
            CODE_PERSONAL_AUTH_REQUIRED,
            {
                "error": (
                    "Voice Lock requires a signed-in personal Radient account "
                    "(organization API keys are not permitted). Run `lop login radient`."
                ),
                "code": CODE_PERSONAL_AUTH_REQUIRED,
            },
        )
    return RadientClient(api_key=SecretStr(access.access_token), base_url=base_url), None


async def _read_voice_profile_sample_upload(
    request: Request,
) -> tuple[tuple[str, bytes, str] | None, tuple[int, str, dict[str, Any]] | None]:
    """Read one voice-profile calibration audio clip strictly in bounded RAM.

    Enforces a two-layer 10 MiB hard ceiling (declared ``Content-Length``
    pre-check + counted ``request.stream()`` + :class:`_BoundedMemoryFile`
    replacing Starlette's ``SpooledTemporaryFile``) so biometric audio never
    rolls over to ``/tmp`` (RFC §5.2 B4). Accepts multipart audio field
    ``audio`` or ``file`` and validates normalized MIME type against
    :data:`STT_MIME_ALLOWLIST`.
    """
    from starlette.datastructures import UploadFile as StarletteUploadFile
    from starlette.formparsers import MultiPartException, MultiPartParser

    max_bytes = VOICE_PROFILE_MAX_FILE_BYTES
    limit = max_bytes + VOICE_PROFILE_MULTIPART_SLACK

    def _too_large() -> tuple[int, str, dict[str, Any]]:
        msg = (
            f"Audio file exceeds the {max_bytes // (1024 * 1024)} MiB limit."
            if max_bytes >= 1024 * 1024
            else f"Audio file exceeds the {max_bytes} byte limit."
        )
        return 413, "payload_too_large", {"error": msg, "code": "payload_too_large"}

    declared = (request.headers.get("content-length") or "").strip()
    # RFC 9110 Content-Length is ASCII digits only; ``str.isdigit()`` accepts
    # Unicode superscripts like ``²`` that raise ``ValueError`` in ``int()``.
    if declared.isascii() and declared.isdigit() and int(declared) > limit:
        return None, _too_large()
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        return None, (
            422,
            "invalid_multipart",
            {
                "error": "Request Content-Type must be multipart/form-data.",
                "code": "invalid_multipart",
            },
        )

    async def counted():  # type: ignore[no-untyped-def]
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise _VoiceProfileBodyTooLarge
            yield chunk

    class _InMemoryMultiPartParser(MultiPartParser):
        spool_max_size = max_bytes + 1

        def on_headers_finished(self) -> None:
            super().on_headers_finished()
            upload = self._current_part.file
            if upload is not None:
                old_file = upload.file
                bounded = _BoundedMemoryFile(max_bytes)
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
        max_files=1,
        max_fields=16,
        max_part_size=65536,
    )
    try:
        form = await parser.parse()
    except _VoiceProfileBodyTooLarge:
        for open_file in getattr(parser, "_files_to_close_on_error", ()):
            with contextlib.suppress(Exception):
                open_file.close()
        return None, _too_large()
    except MultiPartException as exc:
        return None, (
            422,
            "invalid_multipart",
            {
                "error": str(exc) or "Malformed multipart upload.",
                "code": "invalid_multipart",
            },
        )

    try:
        upload: StarletteUploadFile | None = None
        for field_name in ("audio", "file"):
            candidate = form.get(field_name)
            if isinstance(candidate, StarletteUploadFile):
                upload = candidate
                break
        if upload is None:
            return None, (
                422,
                "audio_missing",
                {"error": "audio file is required", "code": "audio_missing"},
            )
        payload = await upload.read(max_bytes + 1)
        if len(payload) > max_bytes:
            return None, _too_large()
        if not payload:
            return None, (
                422,
                "audio_empty",
                {"error": "audio file is empty", "code": "audio_empty"},
            )
        media_type = str(upload.content_type or "").split(";", 1)[0].strip().lower()
        if media_type not in STT_MIME_ALLOWLIST:
            return None, (
                422,
                "unsupported_media_type",
                {
                    "error": f"Unsupported audio format: {media_type or 'unknown'}.",
                    "code": "unsupported_media_type",
                },
            )
        raw_name = os.path.basename((upload.filename or "").replace("\\", "/"))
        default_name = f"sample{_VOICE_PROFILE_DEFAULT_EXT_BY_MIME.get(media_type, '.wav')}"
        filename = raw_name if raw_name and raw_name not in (".", "..") else default_name
        return (filename, payload, media_type), None
    finally:
        await form.close()


async def _read_transcription_session_chunk_upload(
    request: Request,
) -> tuple[
    tuple[dict[str, str], str, bytes, str] | None,
    tuple[int, str, dict[str, Any]] | None,
]:
    """Read one chunked transcription session upload strictly in bounded RAM.

    Enforces :data:`STT_MAX_UPLOAD_BYTES` via declared ``Content-Length``,
    counted streaming, and :class:`_BoundedMemoryFile` (zero ``/tmp`` rollover).
    Accepts either ``audio`` (Mobile Web) or ``file`` (Native Mobile) as the
    multipart upload part name, validates MIME against :data:`STT_MIME_ALLOWLIST`,
    and returns ``(fields, filename, payload, media_type)``.
    """
    from starlette.datastructures import UploadFile as StarletteUploadFile
    from starlette.formparsers import MultiPartException, MultiPartParser

    max_bytes = STT_MAX_UPLOAD_BYTES
    limit = max_bytes + VOICE_PROFILE_MULTIPART_SLACK

    def _too_large() -> tuple[int, str, dict[str, Any]]:
        return 413, "payload_too_large", {"error": STT_TOO_LARGE_ERROR, "code": "payload_too_large"}

    declared = (request.headers.get("content-length") or "").strip()
    if declared.isascii() and declared.isdigit() and int(declared) > limit:
        return None, _too_large()
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        return None, (
            422,
            "invalid_multipart",
            {
                "error": "Request Content-Type must be multipart/form-data.",
                "code": "invalid_multipart",
            },
        )

    async def counted():  # type: ignore[no-untyped-def]
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise _VoiceProfileBodyTooLarge
            yield chunk

    class _InMemorySessionChunkParser(MultiPartParser):
        spool_max_size = max_bytes + 1

        def on_headers_finished(self) -> None:
            super().on_headers_finished()
            upload = self._current_part.file
            if upload is not None:
                old_file = upload.file
                bounded = _BoundedMemoryFile(max_bytes)
                upload.file = bounded  # type: ignore[assignment]
                upload._max_mem_size = 0
                if self._files_to_close_on_error and self._files_to_close_on_error[-1] is old_file:
                    self._files_to_close_on_error[-1] = bounded  # type: ignore[assignment]
                else:
                    self._files_to_close_on_error.append(bounded)  # type: ignore[arg-type]
                old_file.close()

    parser = _InMemorySessionChunkParser(
        request.headers,
        counted(),
        max_files=1,
        max_fields=16,
        max_part_size=65536,
    )
    try:
        form = await parser.parse()
    except _VoiceProfileBodyTooLarge:
        for open_file in getattr(parser, "_files_to_close_on_error", ()):
            with contextlib.suppress(Exception):
                open_file.close()
        return None, _too_large()
    except MultiPartException as exc:
        return None, (
            422,
            "invalid_multipart",
            {
                "error": str(exc) or "Malformed multipart upload.",
                "code": "invalid_multipart",
            },
        )

    try:
        fields: dict[str, str] = {}
        upload: StarletteUploadFile | None = None
        for key, value in form.multi_items():
            if isinstance(value, StarletteUploadFile):
                if upload is None and key in ("audio", "file"):
                    upload = value
            else:
                fields[key] = str(value)

        if upload is None:
            return None, (
                422,
                "audio_missing",
                {"error": "audio file is required", "code": "audio_missing"},
            )
        payload = await upload.read(max_bytes + 1)
        if len(payload) > max_bytes:
            return None, _too_large()
        if not payload:
            return None, (
                422,
                "audio_empty",
                {"error": "audio file is empty", "code": "audio_empty"},
            )
        media_type = str(upload.content_type or "").split(";", 1)[0].strip().lower()
        if media_type not in STT_MIME_ALLOWLIST:
            return None, (
                422,
                "unsupported_media_type",
                {
                    "error": f"Unsupported audio format: {media_type or 'unknown'}.",
                    "code": "unsupported_media_type",
                },
            )
        raw_name = os.path.basename((upload.filename or "").replace("\\", "/"))
        default_name = f"chunk{_VOICE_PROFILE_DEFAULT_EXT_BY_MIME.get(media_type, '.webm')}"
        filename = raw_name if raw_name and raw_name not in (".", "..") else default_name
        return (fields, filename, payload, media_type), None
    finally:
        await form.close()


#: The client classes the transcribe log line may name. The web client and the
#: phone app declare themselves with a multipart ``client`` field; anything else
#: (an older client, a probe, a hand-rolled curl) is classified coarsely from
#: the User-Agent instead of being echoed, because that field is caller input
#: and this value lands in a log line.
STT_CLIENT_KINDS = frozenset({"web", "app"})


def _stt_log_text(value: str, limit: int = 200) -> str:
    """Caller-influenced text made safe to place in ONE log record.

    ``media_type`` is the uploaded part's own ``Content-Type`` and ``detail`` is
    a transport failure's sentence: both are caller text. A newline inside one
    forges a second record — python-multipart accepts a bare LF in a part-header
    value, so ``Content-Type: audio/x\\nFAKE status=200`` used to render as two
    lines, the second reading as a successful call in a grep of ``mobile.log``.
    Non-printables become spaces rather than escapes: a log file is read, never
    round-tripped, so a literal ``\\n`` would be noise, not fidelity.
    """
    printable = "".join(ch if ch.isprintable() else " " for ch in value)
    return printable.strip()[:limit]


def _stt_client_kind(declared: Any, user_agent: str) -> str:
    """The coarse client class for the transcription refusal line.

    ``declared`` is the request's own ``client`` field when the body parsed (a
    pre-parse refusal has none). The User-Agent fallback exists so a 413 that
    never read the body still says which surface hit the cap; React Native's
    fetch sends ``okhttp``/``CFNetwork`` and a browser sends ``Mozilla/5.0``,
    so two substrings separate the shipped surfaces without a UA database.
    """
    value = declared.strip().lower() if isinstance(declared, str) else ""
    if value in STT_CLIENT_KINDS:
        return value
    agent = user_agent.lower()
    if "okhttp" in agent or "cfnetwork" in agent or "expo" in agent:
        return "app"
    if "mozilla" in agent or "applewebkit" in agent:
        return "web"
    return "unknown"


#: Memo for the STATIC half of the lifted feature-flag dict
#: (``capabilities.features``). Only ``server.features.static_feature_flags``
#: is cached: those keys are build facts, while the live half (the
#: ``remote_compute`` consent switch, the ``references`` kill switch) must be
#: resolved on every negotiation. The lazy import keeps starlette-time cost off
#: daemon startup, and the memo keeps the static half off the list repaint path.
_FEATURE_FLAGS_MEMO: dict[str, Any] | None = None


def _durable_fold_cache():
    """The daemon-wide cache of incremental durable folds (see
    :mod:`.durable`). Created lazily so importing the daemon never pays for
    the fold machinery, and so tests that patch ``config_dir`` before first
    use get a cache keyed by THEIR directories."""
    global _DURABLE_FOLD_CACHE
    if _DURABLE_FOLD_CACHE is None:
        try:
            from local_operator.mobile.durable import DurableFoldCache
        except ImportError as exc:
            # The daemon's own lazy import is a seam that sees a torn install
            # directly (``durable`` pulls ``_journal_injection_ids`` at module
            # scope). Log it NAMED, then re-raise: the fold cannot run without
            # the module, and swallowing the import would turn a diagnosable
            # install race into "no projection" with no cause anywhere.
            _log_import_failure(exc, "local_operator.mobile.durable", where="durable fold cache")
            raise
        _DURABLE_FOLD_CACHE = DurableFoldCache()
    return _DURABLE_FOLD_CACHE


_DURABLE_FOLD_CACHE: Any = None

#: The build this DAEMON PROCESS loaded, stamped once at construction. Compared
#: against the install on disk by ``update.classify_import_failure``, which is
#: the only way to tell a lazy import that lost a name to a HALF-REPLACED
#: install from a genuine packaging bug (design §5.2). ``None`` means "not
#: stamped yet", which classifies nothing rather than guessing.
_BOOT_BUILD: Any = None
_BOOT_BUILD_STAMPED = False


def _boot_build() -> Any:
    """This daemon's boot build, memoised on first read.

    Called from ``MobileDaemon.__init__`` so the normal case stamps at process
    start, before any install can replace the tree. A seam that somehow runs
    first stamps there and then, which can only ever make the comparison MORE
    conservative (a stamp taken after the swap equals the install, so the
    failure stays an ordinary traceback).
    """
    global _BOOT_BUILD, _BOOT_BUILD_STAMPED
    if not _BOOT_BUILD_STAMPED:
        _BOOT_BUILD_STAMPED = True
        try:
            from local_operator.update import installed_build

            _BOOT_BUILD = installed_build()
        except Exception:  # noqa: BLE001 — an unreadable stamp classifies nothing
            _BOOT_BUILD = None
    return _BOOT_BUILD


def _log_import_failure(exc: BaseException, module: str, *, where: str) -> None:
    """Log a lazy-import failure, naming it when the install moved under us.

    One logger call for the daemon's two lazy-import seams, so the 605-occurrence
    ``durable fold failed for session X`` traceback becomes a sentence that says
    WHAT happened and WHY, and the cause can be fed to the next turn's cut-off
    vocabulary.
    """
    from local_operator.update import classify_import_failure

    reason = classify_import_failure(exc, module, boot=_boot_build())
    if reason is None:
        logger.error("%s failed while importing %s", where, module, exc_info=exc)
        return
    logger.error("%s failed: %s (%s)", where, reason, module, exc_info=exc)


def _custom_snapshot_cache():
    """The daemon-wide newest-wins custom-snapshot cache (see
    :class:`.durable.CustomSnapshotCache`). Deliberately separate from the
    fold cache: a deep roster asks every child transcript for its todo
    snapshot, and routing those reads through the bounded fold cache would
    evict the ROOT's fold — re-folding a 50 MB transcript on the next open."""
    global _CUSTOM_SNAPSHOT_CACHE
    if _CUSTOM_SNAPSHOT_CACHE is None:
        from local_operator.mobile.durable import CustomSnapshotCache

        _CUSTOM_SNAPSHOT_CACHE = CustomSnapshotCache()
    return _CUSTOM_SNAPSHOT_CACHE


_CUSTOM_SNAPSHOT_CACHE: Any = None


class _StaleProjection(Exception):
    """A capture that must not be re-inserted: a fenced owner frame with no
    retained payload to republish, or a fold that predates the display generation
    the follower last cleared on (see ``capture_subagent_details``)."""


@dataclass
class _ProjectionGeneration:
    """Daemon-local ordering for one registrant generation's projection epochs."""

    identity: tuple[int, float, str] | None
    started_at: float | None
    retired: tuple[tuple[int, float, str], ...]
    local_version: int
    offset: int
    epoch: int
    terminal: bool = False


_WEB_DIR = Path(__file__).parent / "web"
_DIST_DIR = _WEB_DIR / "dist"
#: The cropped LO mark (figure with a raised hand) served to the login page
#: and, via the same path, to the SPA. Lives next to this module so the
#: login HTML never depends on a Vite rebuild.
_STATIC_DIR = Path(__file__).parent / "static"


def _mark_data_uri() -> str:
    """The mark as a data URI — the login page and the SPA header inline it
    rather than fetch ``/mark.png``, because over an identity-proxied tunnel
    (Cloudflare Access) that fetch is itself gated: the pre-auth login page's
    <img> got a 302-to-IdP HTML body and rendered the broken-image glyph.
    An inline URI needs no request, so it renders behind Access and on the
    unauthenticated login screen alike. 7 KB; one copy in each surface.
    """
    import base64

    data = base64.b64encode((_STATIC_DIR / "mark.png").read_bytes()).decode()
    return "data:image/png;base64," + data


def _query_flag(request: Request, name: str) -> bool:
    """One boolean query parameter, spelled the way the phone's client spells it.

    The desktop plane gets this from FastAPI's ``Query(default=False)``; this
    plane parses by hand, so the accepted spellings are written down:
    ``true``/``1`` (what ``URLSearchParams``-built clients send), plus the
    three synonyms the HTML form world also uses. Everything else — an empty
    value, a misspelling, ``"false"`` — is ABSENT, which is the safe direction
    for every flag here: a caller that did not clearly ask for the extra read
    gets today's answer.
    """
    value = str(request.query_params.get(name, "")).strip().lower()
    return value in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# Session table
# ---------------------------------------------------------------------------


@dataclass
class _StatusAsks:
    # Only the last successful index reading since THIS full projection. A
    # replacement frame (even a zero) must retire the old fallback atomically.
    latest: tuple[int, int] | None = None


class SessionEntry:
    """One phone-visible session: its latest projection plus the dial state.

    The projection arrives whole on every push; ``subscribers`` are the open
    SSE queues waiting for repaints of this session.
    """

    def __init__(self, record: SessionRecord) -> None:
        self.record = record
        self._projection: SessionProjection | None = None
        self.status_asks: _StatusAsks | None = None
        # Runtime frames carry row deltas, not replacement snapshots. Keep
        # them beside the projection: a row and its sidecar can arrive in either
        # order, and neither changes the installed-client transcript shape.
        self._live_inline_ui: dict[str, LiveInlineUiEnvelope | None] = {}
        self._inline_ui_seeded = False
        self.writer: asyncio.StreamWriter | None = None
        #: The operator handshake's state for THIS connection (issue #1310). The
        #: relay is a legitimate console exactly when it spawned the runtime —
        #: the phone's "new session" path does that, a relay watching a
        #: terminal's session does not — so the capability is resolved per dial
        #: and the proof is only ever attached on an authority-increasing frame.
        #: Set by ``_dial`` (auth + welcome) and read by ``request``.
        self.operator_cap: bytes | None = None
        self.operator_nonce = ""
        self.operator_salt = ""
        self.authority_bearing = False
        self.ready = asyncio.Event()
        self.next_dial_at: float = 0.0
        self.degraded = False
        self.ended = False
        #: ``time.monotonic()`` of the last projection frame this relay received
        #: from the owner, the second clock of ``SESSION_HEALTH_WINDOW_S``.
        #: ``None`` until the first frame: no frame is no evidence of answering.
        self.last_frame_at: float | None = None
        # SSE ownership is session-level in SessionTable. A process entry is a
        # replaceable routing generation and must never own a conversation view.
        # Kept as an alias only for compatibility with focused diagnostics.
        self.subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        # Monotonic request id for control frames we originate.
        self._req_seq = 0
        # Last list-visible summary signature published by ``_dial`` /
        # ``_connect_phone``, so pure token streaming never calls
        # ``notify_list_changed()``.
        self._last_list_sig: tuple[Any, ...] | None = None

    @property
    def projection(self) -> SessionProjection | None:
        return self._projection

    @projection.setter
    def projection(self, projection: SessionProjection | None) -> None:
        # Either full-frame source restores authoritative counts, including 0.
        # Lightweight status updates mutate the existing projection in place.
        self._projection = projection
        self.status_asks = None

    def live_inline_ui(self) -> dict[str, LiveInlineUiEnvelope]:
        from local_operator.mobile.projection import project_live_inline_ui

        projection = self.projection
        if projection is None or projection.session_id != self.record.session_id:
            return {}
        return project_live_inline_ui(projection, self._live_inline_ui)

    def remember_inline_ui(self, messages: dict[str, LiveInlineUiEnvelope | None]) -> bool:
        from local_operator.mobile.projection import base_inline_ui_envelope

        # No provider superset enters the durable cache or any later fan-out.
        messages = base_inline_ui_envelope({"version": 1, "messages": messages}).get("messages", {})
        overlay = self._live_inline_ui
        changed = False
        for row_id, envelope in messages.items():
            if row_id in overlay and overlay[row_id] == envelope:
                continue
            overlay.pop(row_id, None)
            overlay[row_id] = envelope
            changed = True
        # Keep the display window plus one unpublished row (a sidecar may
        # win the race with the projection which first adds that row).
        while len(overlay) > PROJECTION_TRANSCRIPT_LIMIT + 1:
            overlay.pop(next(iter(overlay)))
        return changed

    async def seed_inline_ui(self) -> None:
        """Restore completed overlays when a rich viewer joins an existing dial."""
        from local_operator.mobile.projection import (
            durable_inline_ui,
            read_live_inline_ui,
        )

        projection = self.projection
        if self._inline_ui_seeded or projection is None:
            return
        needed = {
            row.id
            for row in projection.transcript
            if row.kind == "assistant" and row.final and row.id not in self._live_inline_ui
        }
        if not needed:
            return
        writer = self.writer

        def recover() -> dict[str, LiveInlineUiEnvelope | None]:
            from local_operator.paths import config_dir
            from local_operator.session import compression

            directory = config_dir() / "sessions" / self.record.session_id
            if not compression.has_transcript(directory):
                return {}
            try:
                state = _durable_fold_cache().load(directory)
            except Exception:  # noqa: BLE001 — inline UI recovery is best-effort
                logger.debug(
                    "seed_inline_ui: durable fold failed for %s",
                    self.record.session_id,
                    exc_info=True,
                )
                return {}
            return read_live_inline_ui(
                durable_inline_ui(
                    (row for row in state.render if row.id in needed),
                    # The cache is shared across phones: store the grid superset
                    # and filter per HTTP subscriber at SSE emission.
                    image_grid=True,
                ).get("inline_ui")
            )

        messages = await asyncio.to_thread(recover)
        if self.writer is not writer or self.ended:
            return
        # This fold ran off-loop. A newer live event (including a tombstone)
        # beats the journal snapshot, so only fill still-unknown ids.
        self._inline_ui_seeded = True
        self.remember_inline_ui(
            {
                row_id: envelope
                for row_id, envelope in messages.items()
                if row_id not in self._live_inline_ui
            }
        )

    def next_req(self) -> int:
        self._req_seq += 1
        return self._req_seq


def _live_state_of(entry: SessionEntry | None, *, provisional: bool = False) -> str:
    """Resolve the catalogue ``live_state`` token for a local session entry."""
    if entry is not None:
        record = entry.record
        # The catalogue's own mapping, so the two surfaces cannot disagree about
        # what a record means. ``wedged`` first: a stopped owner outranks the
        # busy flag, which may be a stale True from before the beat went quiet.
        heartbeat = float(getattr(record, "heartbeat_at", 0.0) or 0.0)
        if heartbeat > 0.0 and time.time() - heartbeat > registry.HEARTBEAT_TIMEOUT_S:
            return "wedged"
        if getattr(record, "busy", False):
            return "busy"
        if not getattr(record, "detached", False):
            return "attached"
        return "idle"
    if provisional:
        # The phone-woken window: ranked as the live idle row it is becoming.
        return "idle"
    return ""


def _rank_row(
    session_id: str,
    *,
    entry: SessionEntry | None,
    row: Any,
    created_at: float,
    mtime: float,
    attention: dict[str, Any],
    pending_kind: str,
    provisional: bool = False,
) -> tuple[tuple[int, int, float, str], bool, bool]:
    """``(rank, active, running)`` for one merged summary, taken from the SHARED home.

    WHY THIS EXISTS AT ALL — the jitter it removes. The phone used to sort on a
    key it derived here, out of whatever the merge happened to hold, while the
    terminal and the desktop app both sort on ``catalog.entry_for(...).rank``.
    Two homes for one order is exactly the drift this codebase forbids
    elsewhere, and it produced a list the operator could watch move:

    * **Membership was the live-entry test, not the shared ``active`` rule.**
      ``section`` came from "a live SessionEntry exists", but the shared rule is
      ``pending or unseen or live_state``. So a durable-only conversation that
      finished while nobody was watching carried an unseen receipt, ranked tier
      1 in the catalogue, and still landed under Previous here — the two
      surfaces disagreeing about which list a row is in.
    * **A brand-new session tied at birth zero.** ``created_at`` fell back to
      ``self._creation_dates.get(session_id, 0.0)`` for a live session whose
      durable row had not been built yet, so a just-started conversation sorted
      below every real birth and JUMPED to the top the moment the 1 s durable
      refresh resolved its date. Two rows sharing that 0.0 also swapped places
      on the id tie-break, which is a different order on every poll whose set of
      unresolved ids changed.
    * **``busy`` was the projection's ``streaming``, not the record's state.**
      Those are different facts — ``streaming`` is what the phone's fold has
      seen, ``busy`` is the runtime's own published flag — and the terminal and
      desktop rank on the latter. A session whose fold has not yet observed a
      turn start (a mid-turn attach, a frame that arrived before the projection
      did) therefore ranked one tier differently here than in the sidebar. It is
      the same class of defect as the two above: a ranking input read from
      whatever local state happened to be in hand instead of from the shared
      source.

    So this builds the SAME :class:`~local_operator.resume.SessionRow` the
    catalogue's own decorator builds, hands it the same attention state, and
    asks :func:`~local_operator.session.catalog.entry_for` for the key. The
    ``live_state`` mapping below is ``decorate_rows``'s, deliberately — that
    function is the other reader of a record's liveness, and a second spelling
    of ``busy``/``attached``/``idle`` is the drift this change removes.

    ``pending`` prefers the RECORD (what the catalogue reads) and falls back to
    the live projection's gate for the window where the record has not caught
    up, so a phone-visible gate is never unranked.

    ``provisional`` is the PHONE-WOKEN window: a ``/wake`` accepted by this
    daemon but whose runtime has not yet been discovered (``retain_provisional_active``
    holds the marker for one scan interval). That row has no ``SessionEntry`` yet,
    so the shared ``active`` rule would file it under Previous and it would pop
    into Active a moment later — the same jump this change exists to remove,
    arriving by another route. It is ranked as a live ``idle`` row instead, which
    is what it is about to become and what the wake path's own comment promises
    the list shows. Deliberately ranked as ``idle`` rather than as whatever the
    sidebar would say: the sidebar has no equivalent window because its wake
    transition is not observed the same way, so there is no second mode to
    match — the honest statement of a row in this window is "active and doing
    nothing yet".

    ONE DELIBERATE DIVERGENCE FROM THE SIDEBAR, stated rather than hidden: the
    catalogue's key carries a ``wake_rank`` band inside Previous, and these
    summaries carry no wake data at all (``decorate_rows`` reads the wake index;
    the mobile durable rows come from ``recent_session_rows``, which does not).
    So the wake band is a constant here. See ``CatalogEntry.rank``'s docstring,
    which names this asymmetry itself. Order within Active and Previous is
    otherwise identical to the sidebar's, because it is the same key.
    """
    from local_operator.resume import SessionRow
    from local_operator.session.catalog import entry_for

    live_state = _live_state_of(entry, provisional=provisional)
    pending: str | None = (
        getattr(entry.record, "pending", None) or None if entry is not None else None
    )
    if pending is None and pending_kind:
        # The record has not carried the gate yet (the live projection saw it
        # first). Same vocabulary the catalogue ranks on, so the row is ranked
        # rather than left in the idle band for a poll.
        pending = "approval" if pending_kind == "approval" else "answer"

    # A legacy queued question mirror is not a gate. Prefer the explicit
    # owner bit; the live projection may reach us before the registry update.
    queued = bool(entry and getattr(entry.record, "pending_queued", False))
    if entry is not None and entry.projection is not None:
        p = entry.projection
        if p.pending_count or pending_kind == "approval":
            queued = False
        elif pending_kind == "ask" and p.asks_open is not None:
            queued = True
    shared = SessionRow(
        session_id,
        mtime,
        str(getattr(row, "name", "") or ""),
        created_at=created_at,
        live_state=live_state,
        pending=pending,
        pending_queued=queued,
    )
    built = entry_for(shared, attention)
    return built.rank, built.active, built.for_sidebar().running


def _advertisable_counts(entry: SessionEntry | None) -> tuple[int | None, int | None]:
    """This entry's ``(running, queued)`` children, or ``(None, None)``.

    WHY THE DAEMON DECIDES THIS AND NOT THE CLIENT. The phone's summary carries
    no status CODE (see ``types.ts``), so a client drawing a mark from the
    counts alone keeps advertising delegated work for a session the terminal and
    the desktop are calling "Leaving…" or "Not answering" — the phone's row and
    the tooltip beside it disagreeing about the same session (UX round 1, U1;
    the counts pre-dated the mark, but the mark made the misreport twice as
    loud). The counts are a CLAIM ABOUT A LIVE RUNTIME, and this daemon is the
    only party that can say whether the runtime is still there to make it:

    * ``entry.ended`` — the conversation is over; nothing it says is current any
      more, and the row is kept only so the phone can still open it;
    * ``entry.degraded`` — the relay's own dial is down (``_dial`` sets it on a
      failed connect, the reader loop on a dropped one), so the daemon has not
      confirmed anything about this session for as long as the redial backoff
      has been running;
    * a beat older than ``HEARTBEAT_TIMEOUT_S``, or no beat at all — the owner
      has stopped reporting. THE SAME CONSTANT ``registry.classify`` uses,
      deliberately: a row the catalogue calls ``wedged`` must not be one the
      phone draws a count for, and two independent timeouts would let exactly
      that happen in the gap between them. (A record's beat defaults to now, so
      this arm only fires on a record that really stopped, or one that was
      never stamped — which is an unknown, not a fresh fact.)
    * ``leaving`` — the runtime has committed to exiting and is finishing the
      work in flight. Its children ARE running, but the phrase is the fact to
      lead with, exactly as ``SessionRow.delegating`` gates on it so the
      terminal, the desktop and this list cannot say three different things
      about one draining session (its children run under a parent that is
      leaving; the session is on its way out).

    ``None`` IS THE WIRE'S "NOT REPORTED", never ``0``. The client hides the
    mark AND the chip on it, which is the same rule the absent-field case
    already follows (an older runtime that has no such field, a durable-only
    row with no live entry): one unknown, one rendering, on every path.
    """
    # ``ended`` IS DEFENSIVE, and kept deliberately rather than dropped as dead
    # code: the ONLY caller today filters ended entries while building ``active``
    # (``_merge_summaries``: ``if entry.ended: continue``), so this arm cannot
    # fire from there. It stays because the gate's contract is "the counts this
    # daemon can vouch for", and an ended conversation is the clearest case of
    # one it cannot — a reader should not have to find the caller's filter to
    # learn that. The cost is one comparison on a path that runs once per row per
    # repaint; the alternative is a helper whose safety silently depends on a
    # filter three hundred lines away staying there (review round 2, NIT 1).
    if entry is None or entry.ended or entry.degraded:
        return None, None
    record = entry.record
    if str(getattr(record, "leaving", "") or ""):
        return None, None
    beat = float(getattr(record, "heartbeat_at", 0.0) or 0.0)
    if beat <= 0.0 or time.time() - beat > registry.HEARTBEAT_TIMEOUT_S:
        return None, None
    # THE SHARED RULE, applied here too: this summary is a fourth consumer of the
    # two fields, and a foreign or damaged record is exactly the population the
    # rule exists for. Returning the raw field would let ``4.5`` reach the wire,
    # where the client's ``typeof … === "number"`` accepts it and the chip prints
    # ``4.5 subagents`` as measured fact — the incident
    # ``reported_subagent_count``'s docstring records (review round 2, MINOR 1).
    return (
        reported_subagent_count(getattr(record, "subagents_running", None)),
        reported_subagent_count(getattr(record, "subagents_queued", None)),
    )


def _advertisable_background(entry: SessionEntry | None) -> dict[str, Any]:
    """``jobs_running``, ``waiting_on`` and ``background_work`` for one relayed row.

    THE SAME ORTHOGONAL RUNNING FACT the desktop list and feed publish
    (``resume.SessionRow.background_work``, derived HERE by that one property
    over this record's counts rather than restated), so a phone files a parent
    whose turn ended while its children run exactly where the desktop does
    (operator report, 2026-11-07). The mobile app adopts it on its own track; a
    client that does not know the keys renders as before.

    THE VOUCHING GATES ARE :func:`_advertisable_counts`' MINUS ``leaving``. A
    degraded dial, an ended entry or a stale beat is a session this daemon
    cannot speak for, so every value is unknown (``None``/``False``). A build
    drain is different: the runtime is staying up precisely BECAUSE this work is
    still running, so the flag stays true through it — the desktop and the TUI
    now say so too, which retires the "terminal says Leaving…" disagreement that
    gate guarded against for the flag. The subagent pair keeps its own gate
    unchanged; the phone's existing chip reads it.
    """
    unknown: dict[str, Any] = {"jobs_running": None, "waiting_on": None, "background_work": False}
    if entry is None or entry.ended or entry.degraded:
        return unknown
    record = entry.record
    beat = float(getattr(record, "heartbeat_at", 0.0) or 0.0)
    if beat <= 0.0 or time.time() - beat > registry.HEARTBEAT_TIMEOUT_S:
        return unknown
    from local_operator.resume import SessionRow

    row = SessionRow(
        "",
        0.0,
        "",
        waiting_on=getattr(record, "waiting_on", 0) or 0,
        jobs_running=getattr(record, "jobs_running", None),
        subagents_running=getattr(record, "subagents_running", None),
        subagents_queued=getattr(record, "subagents_queued", None),
    )
    _running, _queued, jobs, waits = row.background_counts
    return {"jobs_running": jobs, "waiting_on": waits, "background_work": row.background_work}


def _tags_stats(root: Path) -> tuple[Any, ...]:
    """A fingerprint of the two places a tag write lands, carried by every
    shape of :func:`_tags_marker` (see there for why the token alone is not
    enough). STATS ONLY: this runs on the scan tick and must never walk the
    assignment directory.

    The directory's own ``st_mtime_ns`` moves when a same-directory
    ``os.replace`` lands in it, which is how every assignment write in the
    store is performed; the inode and size of ``categories.json`` cover a
    rewrite that lands inside one clock tick. The residue is the same one
    ``_refresh_pins_if_changed`` states for the pin file: two same-size
    replaces inside a single mtime tick on a filesystem that recycles inodes
    can fingerprint equal, and the next write that moves size or inode is what
    picks the change up. Bounded to that burst, never unbounded.
    """

    def stat(path: Path) -> tuple[int, int, int] | None:
        try:
            value = path.stat()
        except OSError:
            return None
        return (value.st_ino, value.st_size, value.st_mtime_ns)

    return (stat(root / "tags" / "session"), stat(root / "tags" / "categories.json"))


def _tags_marker(root: Path) -> tuple[Any, ...]:
    """The equality marker for the shared tag store on this tick.

    Two shapes, and the stats component exists in BOTH because older readers
    and writers coexist with this build:

    * ``("revision", token, stats)`` -- the store's own change token, bumped
      by every real ``write_categories``/``set_entity_tags`` mutation (see
      ``session.session_tags``). No false move from a no-op rewrite.
    * ``("stats", stats)`` -- a store with no revision file yet, which is
      either one no build with the marker has written or one another build
      is writing.

    THE STATS ARE COMPARED EVEN WHEN THE TOKEN EXISTS. An older build that
    replaces an assignment without knowing about the token would otherwise be
    invisible forever once any marker-aware write created the file -- the
    fallback would end at the first marker. Two stats per scan tick, and still
    no directory walk; a no-op write moves neither the token nor the stats.

    Either shape is compared for equality only: a marker is never an order and
    never a timestamp a reader may reason about.
    """
    from local_operator.session.session_tags import read_tags_revision

    stats = _tags_stats(root)
    token = read_tags_revision(root)
    if token is not None:
        return ("revision", token, stats)
    return ("stats", stats)


def _read_tags_projection(root: Path) -> dict[str, dict[str, Any]]:
    """One snapshot of every conversation's tag assignment, names resolved.

    The registry is read ONCE and every assignment file is projected against
    that same list, so two names on a row can never come from two different
    registry generations. Unknown/deleted category ids are pruned by
    ``read_entity_tags`` rather than surfaced, which is why an operator who
    deletes a category never sees an error on the phone.

    Bounded by the store's own cap: at most 32 categories, and a session
    directory grows one assignment file per TAGGED conversation, so this walk
    is far smaller than the session listing it decorates. It runs ONLY when
    the marker moved; ``SessionTable.tags_snapshot`` owns that cache.
    """
    from local_operator.session.session_tags import read_categories, read_entity_tags

    categories = read_categories(root)
    lookup = {tag["id"]: tag["name"] for tag in categories}
    snapshot: dict[str, dict[str, Any]] = {}
    for path in (root / "tags" / "session").glob("*.json"):
        session_id = path.stem
        # The store's own id contract; a stray file was not written by it and
        # must not become a row's decoration.
        if not re.fullmatch(r"[a-f0-9]{12}", session_id):
            continue
        try:
            state = read_entity_tags(root, "session", session_id, categories=categories)
        except ValueError:
            continue
        snapshot[session_id] = {
            "tags": [{"id": key, "name": lookup[key]} for key in state["tags"]],
            "primary": state["primary"],
        }
    return snapshot


#: The body-shape refusal, shared by the two malformed-body branches of the tag
#: assignment route so a client cannot tell which check fired. Store-level
#: refusals use the STORE's sentences instead (see ``session.session_tags``),
#: because those are the ones the desktop surface shows and the two remain one
#: vocabulary.
_TAG_BODY_ERROR = "tags (a list of category ids) and primary (an id or null) are required"


def _tag_fields(projection: dict[str, dict[str, Any]], session_id: str) -> dict[str, Any]:
    """The two ALWAYS-PRESENT row fields for one conversation.

    ``[]``/``None`` is the untagged answer on every path -- a durable row, a
    live-only row, a past/search row -- so a client never needs a presence
    check to decide whether the conversation has tags.
    """
    assignment = projection.get(session_id)
    if assignment is None:
        return {"tags": [], "primary": None}
    return {"tags": list(assignment["tags"]), "primary": assignment["primary"]}


class SessionTable:
    """The daemon's whole runtime state. One instance, owned by the loop."""

    def __init__(self) -> None:
        self.entries: dict[int, SessionEntry] = {}  # by pid
        self.list_subscribers: set[asyncio.Queue[None]] = set()
        #: Bumped by every ``notify_list_changed`` ring. A list frame built
        #: after ring N reflects every change up to N, which is what lets two
        #: subscribers woken by the same ring share ONE build (see
        #: ``api_list_events``) instead of each rebuilding the whole list.
        self.list_revision = 0
        # Durable conversation identity owns viewers across zero or many host
        # generations. Entries route watch commands but never own these queues.
        self.session_subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self.provisional_active: set[str] = set()
        # Per-session seen state the "unseen" verdict reads. Owned by the table
        # (the merge reads it per row) and created LAZILY on first verdict (see
        # the property), so a test that patches config_dir AFTER construction
        # still gets ITS directory, and a bare SessionTable never touches disk
        # until a verdict actually runs. The daemon's own seen_store property
        # delegates here so the /seen endpoint and the verdict share ONE
        # instance.
        self._seen_store: Any = None
        # The durable half of summaries() is a directory scan; cache it behind a
        # short TTL (SUMMARIES_CACHE_TTL_S) with single-flight refresh so N
        # concurrent list consumers pay one scan, not N. The merged summary list
        # is cached separately because the merge itself walks every live entry.
        self._durable_rows_cache: dict[str, Any] | None = None
        self._durable_rows_at: float | None = None
        self._sessions_dir_mtime_ns: int | None = None
        self._durable_rows_task: asyncio.Task[dict[str, Any]] | None = None
        # The last durable listing that was actually READ, kept SEPARATELY from
        # the cache above because the two stop being the same question the
        # moment a read fails: ``_durable_rows_cache`` is cleared on every
        # structural change (that is what invalidation means), while this is
        # the fallback a failed re-read is answered from -- a failed read must
        # never be published as an empty conversation list, which is the defect
        # this pair exists to stop. Only ever replaced by a read that succeeded.
        self._durable_rows_last_good: dict[str, Any] | None = None
        #: Whether the most recent durable re-read FAILED. Published beside the
        #: rows (see ``listing_degraded``) so the marker and the rows cannot
        #: disagree: it is set exactly on the failed path and cleared on the
        #: next successful one.
        self._durable_listing_degraded = False
        #: Whether the most recent ATTENTION read (the decoration behind these
        #: rows) FAILED. A separate flag from the one above because the two
        #: reads fail independently -- the durable half is the filesystem, this
        #: one is ``attention.db`` -- and a lock on the store must not be
        #: published as a failure of the listing the rows came from. Set exactly
        #: on the failed read and cleared on the next successful one, published
        #: beside the rows (see ``listing_degraded``) so the marker and the marks
        #: on the rows cannot disagree.
        self._attention_listing_degraded = False
        self._summaries_cache: list[dict[str, Any]] | None = None
        self._summaries_at = 0.0
        self._summaries_task: asyncio.Task[tuple[list[dict[str, Any]], dict[str, Any]]] | None = (
            None
        )
        self._attention_states: dict[str, dict[str, Any]] = {}
        #: The unread aggregate of the most recent listing build (see
        #: :meth:`unread_snapshot` and :meth:`_unread_aggregate`). PUBLISHED BY
        #: ``summaries`` in the SAME assignment as ``_summaries_cache``, from
        #: the build result's own tuple -- so the badge and the list cannot be
        #: built from two different builds, which the equality the mobile
        #: lane's S1 freezes is a test of rather than a claim [review round 1,
        #: MINOR-1]. ``None`` until the first build: nothing has been READ
        #: then, and an unread count is a read of ``attention.db``.
        self._unread_snapshot: dict[str, Any] | None = None
        self._creation_dates: dict[str, float] = {}
        #: ``{session_id: {"agent_id", "avatar_sha256"}}``, resolved OFF the loop
        #: beside ``_creation_dates`` (the resolver reads ``attachment.json`` and
        #: the agent index, which is disk work the row merge must not pay on the
        #: event loop). A row absent from it carries the two ``None``s.
        self._avatar_fields: dict[str, dict[str, str | None]] = {}
        #: ``{session_id: _DurableIdentity}`` for the durable listing, resolved
        #: OFF the loop beside ``_avatar_fields``: the model, effort and cwd a row
        #: shows when no runtime is attached (see ``_DurableIdentity``).
        self._durable_identities: dict[str, _DurableIdentity] = {}
        #: ``{session_id: epoch seconds}`` of the person's own last message, for
        #: the RUNNING rows only, resolved OFF the loop by ``summaries``' build
        #: just before each merge (``_read_last_user_times``). A row absent from
        #: it carries ``last_user_at: None``. See ``_buys_last_user`` for which
        #: rows pay the transcript read and why the rest do not.
        self._last_user_times: dict[str, float] = {}
        #: The sidebar's durable pinned session ids, newest pin first, read by
        #: ``_merge_summaries``. Kept as table state rather than read per row so
        #: a pin change made in the terminal reaches the phone through exactly
        #: one read, and so the merge itself stays pure in-memory. WRITTEN ONLY
        #: BY THE TWO PIN PATHS that wake the list stream as they publish it --
        #: ``MobileDaemon._refresh_pins_if_changed`` (the periodic pass, which
        #: owns pins written by another surface) and :meth:`set_pins` (this
        #: daemon's own route). A reader that republished this without waking
        #: would swallow the wake; see the invariant in
        #: ``_refresh_pins_if_changed``.
        self.pins: tuple[str, ...] = ()
        #: The tag projection for every conversation, from ONE store snapshot:
        #: ``{session_id: {"tags": [{"id", "name"}], "primary": str | None}}``.
        #: Kept here rather than read per row for the same reason ``pins`` is --
        #: one read decorates the whole listing, and ``_merge_summaries`` stays
        #: in-memory -- and rebuilt ONLY when ``_tags_token`` (the store's
        #: equality marker, see ``_tags_marker``) moves, so the 2 s scan tick
        #: costs one small file read rather than a directory walk.
        self._tags_snapshot: dict[str, dict[str, Any]] | None = None
        #: The marker the projection above was built from. ``None`` means "no
        #: marker has ever been read", which is distinct from every real marker
        #: (both shapes are tuples), so the first read always builds.
        self._tags_token: tuple[Any, ...] | None = None

    def tags_snapshot(self, marker: tuple[Any, ...] | None = None) -> dict[str, dict[str, Any]]:
        """The tag projection, rebuilt only when the store's marker moved.

        BLOCKING WORK: one marker read on every call, plus ONE categories read
        and one assignment walk only when the marker changed -- which is why
        every async caller runs this through ``asyncio.to_thread``. The cached
        object is returned BY IDENTITY on an unchanged marker; that identity is
        the test that no tick rescanned the store.

        The projection is keyed by session id and holds plain JSON-ready
        values. Values are SHARED between rows and frames and must never be
        mutated by a reader (``_tag_fields`` copies what a row carries).

        ``marker`` lets the scan watcher hand over a marker it already read,
        so one tick costs ONE marker read rather than two; every other caller
        omits it and this reads its own.
        """
        from local_operator.paths import config_dir

        root = config_dir()
        if marker is None:
            marker = _tags_marker(root)
        cached = self._tags_snapshot
        if cached is not None and marker == self._tags_token:
            return cached
        snapshot = _read_tags_projection(root)
        self._tags_snapshot = snapshot
        self._tags_token = marker
        return snapshot

    def invalidate_merged_summaries(self) -> None:
        """Drop ONLY the merged summary cache, keeping the durable directory scan warm.

        Used for non-structural metadata updates (live repaints, pins, tags,
        seen receipts, attention changes) where the set of durable session
        directories on disk did not change.
        """
        self._summaries_cache = None
        self._summaries_at = 0.0

    def invalidate_durable_rows(self) -> None:
        """Drop BOTH the durable directory scan cache and the merged summaries cache.

        Used only on structural session-store changes (create, delete, exit,
        archive, temporary reap) where on-disk session membership moved.
        """
        self._durable_rows_cache = None
        self._durable_rows_at = None
        self._sessions_dir_mtime_ns = None
        # ``_durable_rows_last_good`` is deliberately NOT cleared: this method
        # is about the cache being STALE, and a re-read that then fails has to
        # be answerable from the last true listing rather than from nothing.
        self._summaries_cache = None
        self._summaries_at = 0.0

    def invalidate_summaries_cache(self) -> None:
        """Drop both summaries caches so the next read rescans.

        Alias for :meth:`invalidate_durable_rows` kept for structural callers
        and direct unit tests.
        """
        self.invalidate_durable_rows()

    async def _refresh_durable_rows(self) -> dict[str, Any] | None:
        """Single-flight TTL refresh of the durable listing rows.

        Runs ``recent_session_rows`` OFF the event loop: it stats and reads a
        hundred session directories, which measured 300 ms to several seconds
        under contention — blocking work that froze every SSE stream on this
        loop while it ran. A concurrent caller joins the in-flight task
        instead of starting a second scan.

        ``strict=True``, because this listing is MEMBERSHIP on the phone: the
        client replaces its conversation list with this frame, so a store that
        cannot be walked must not be published as "you have no conversations".
        The scan raises instead, and the failure is answered with the last
        listing that WAS read (``_durable_rows_last_good``) plus the marker
        ``listing_degraded`` reports — never with an empty list. That is the
        same contract the desktop route states for its own refusal: keep the
        rows you have and retry; the difference is only that this side holds
        the rows, so it can honour it itself.

        Returns ``None`` when there is nothing to serve: the read failed and no
        listing has ever been read on this daemon (a cold start against a store
        that cannot be opened). The caller falls back to an empty listing, which
        is the only answer left -- and the marker says so, so a client can tell
        it apart from a store with no conversations in it.
        """
        from local_operator.paths import config_dir
        from local_operator.session.errors import SessionStoreUnavailable

        task = self._durable_rows_task
        if task is not None and not task.done():
            return await task

        # Active conversations may fall outside the bounded history listing.
        # Resolve their immutable dates in the same worker, never from the
        # heartbeat or by adding filesystem work to the in-memory merge path.
        live_ids = {entry.record.session_id for entry in self.entries.values() if not entry.ended}

        def load() -> tuple[dict[str, Any], dict[str, float], int | None]:
            directory = config_dir()
            try:
                dir_mtime_ns: int | None = os.stat(directory / "sessions").st_mtime_ns
            except OSError:
                dir_mtime_ns = None
            # ``recent_session_rows`` itself pays no creation-metadata reads —
            # it is on the CLI startup path. Each surface that needs birth
            # dates pays for them itself, and the two surfaces differ in HOW
            # because their row counts differ. These stable-order listings are
            # bounded and need a date for EVERY row, so they enrich eagerly
            # here. The /resume picker needs one only for the row under the
            # cursor, over an unbounded list, so it resolves them lazily and
            # caches per session id instead (``session/preview.py``,
            # ``SessionPreviews.created_at``) — measured, an eager loop there
            # cost 24.6% of the picker's open on a 151-session store.
            rows = {
                row.id: row._replace(created_at=session_created_at(directory / "sessions" / row.id))
                # TEMPORARY CHATS ARE READ HERE AND FILTERED PER REQUEST
                # (``_list_frame(include_temporary=…)``): this durable half is
                # ONE cache shared by every listing on the daemon, so it carries
                # the rows and each frame decides whether its client asked.
                # The ordinary window stays 100 rows; temporary rows ride on top.
                for row in _durable_window_rows(directory)
            }
            dates = {}
            for session_id in live_ids - rows.keys():
                if session_id not in ("", ".", "..") and Path(session_id).name == session_id:
                    dates[session_id] = session_created_at(directory / "sessions" / session_id)
            # Picture identity for every row this listing can draw (durable AND
            # live-only), off the loop with the dates. Assigned whole, so the
            # merge never reads a half-built map.
            from local_operator.agent_avatar import session_row_fields

            self._avatar_fields = {
                session_id: session_row_fields(directory, session_id)
                for session_id in set(rows) | live_ids
                if session_id not in ("", ".", "..") and Path(session_id).name == session_id
            }
            # Model/cwd/effort for rows with no attached runtime, off the loop for
            # the same reason (journal reads). Durable rows only: their ids came
            # from the store scan, so they are already safe path components.
            self._durable_identities = {
                session_id: _durable_identity(directory / "sessions" / session_id)
                for session_id in rows
            }
            # THE PINS ARE DELIBERATELY *NOT* READ HERE. This load runs off the
            # loop and unannounced whenever something wants a listing — a second
            # client's first frame is enough — so a pins read here landed on
            # ``self.pins`` twice over: it made the pass's own comparison ("is
            # the set I just read the one the phone already has?") read true and
            # swallowed the wake for a list that was ALREADY open, and an
            # in-flight read finishing after a pass republished its older value
            # over the newer one the pass had just announced (review round 7,
            # F1/F2). See ``MobileDaemon._refresh_pins_if_changed``: the pin file
            # has exactly one reader that may publish ``SessionTable.pins``.
            return rows, dates, dir_mtime_ns

        async def _load() -> dict[str, Any]:
            rows, self._creation_dates, self._sessions_dir_mtime_ns = await asyncio.to_thread(load)
            return rows

        task = asyncio.ensure_future(_load())
        self._durable_rows_task = task
        try:
            rows = await task
        except SessionStoreUnavailable:
            # A store that exists but could not be walked. Logged (the operator
            # could not otherwise reconstruct why a phone list went quiet) and
            # answered from the last listing that was read -- never from an
            # empty one.
            logger.warning("phone listing could not read the session store", exc_info=True)
            if self._durable_rows_task is task:
                self._durable_rows_task = None
            self._durable_listing_degraded = True
            # Stamp the attempt: the TTL is a backoff here as much as a
            # freshness bound, or a store that stays unreadable would be
            # rescanned on every repaint of every phone screen.
            self._durable_rows_at = time.monotonic()
            return self._durable_rows_last_good
        except BaseException:
            # A failed scan must not poison the shared task: the next caller
            # retries instead of awaiting a raised future forever.
            if self._durable_rows_task is task:
                self._durable_rows_task = None
            raise
        self._durable_listing_degraded = False
        self._durable_rows_cache = rows
        self._durable_rows_at = time.monotonic()
        self._durable_rows_last_good = rows
        return rows

    def listing_degraded(self) -> list[str]:
        """What could not be read for the listing being published.

        Always a list, so a client reads it without a presence check, and empty
        when BOTH reads behind the listing were read on the most recent attempt.
        The values are the phone's own ``DEGRADED_DURABLE_LISTING`` word for the
        read the ROWS came from, and ``session.catalog.DECORATION_ATTENTION`` for
        the attention decoration read behind them -- because that failure IS the
        one the catalogue and the desktop listing already name with that word:
        the rows stand and a MARK on them is lost. A client keying on a
        vocabulary may not have to learn a second word for one thing, and the
        two read failures are independent, so both can be present at once.

        The attention word is shared with the build's OTHER attention read --
        the aggregate's revision token (push/ack-sync S1), which rides the same
        failure domain so this marker and the ``unread`` block's own
        ``degraded`` cannot disagree about whether the store was read. The
        widening is the safe direction deliberately: a client that repairs on
        this word over-repairs, where the opposite asymmetry would let a badge
        be cleared from a listing whose token was never read. Since review
        round 1 (MINOR-2) the aggregate's ``degraded`` array is a COPY of this
        list, whole: a failed durable walk withholds the block's ``count``
        exactly as a failed attention read does, because a listing built over
        either failed read is not an empty pile.

        The decoration name is looked up from ``session.catalog`` AT THE FAILURE
        rather than re-spelled here, and only in the degraded branch: importing
        the catalogue costs ~26 ms (measured), which a healthy phone listing must
        not pay on every repaint, and ``mobile/daemon.py`` imports its session
        modules lazily throughout for the same reason.
        """
        reasons: list[str] = []
        if self._durable_listing_degraded:
            reasons.append(DEGRADED_DURABLE_LISTING)
        if self._attention_listing_degraded:
            from local_operator.session.catalog import DECORATION_ATTENTION

            reasons.append(DECORATION_ATTENTION)
        return reasons

    async def summaries(self) -> list[dict[str, Any]]:
        """Reconcile live generations with durable conversations by session id.

        Async because its durable half is blocking disk work (see
        ``_refresh_durable_rows``); every call site awaits it off the loop.
        The result is cached for ``SUMMARIES_CACHE_TTL_S`` — live-projection
        fields are merged fresh on every build, so only the durable rows can
        age, and structural changes invalidate the cache outright.
        """
        now = time.monotonic()
        if getattr(self, "_summaries_dirty", False):
            self._summaries_dirty = False
            self.invalidate_summaries_cache()
        cached = self._summaries_cache
        if cached is not None and now - self._summaries_at < SUMMARIES_CACHE_TTL_S:
            return cached

        async def _build() -> tuple[list[dict[str, Any]], dict[str, Any]]:
            rows = self._durable_rows_cache
            # Refresh the expensive 100-dir durable walk when:
            # (a) cold / structurally invalidated (`_durable_rows_at` is None/<=0,
            #     or `rows is None` and not backing off a degraded store read),
            # (b) `DURABLE_ROWS_TTL_S` (10 s) has elapsed since the last attempt, or
            # (c) the `sessions/` directory's `st_mtime_ns` moved (session added/removed).
            needs_durable_refresh = (
                self._durable_rows_at is None
                or self._durable_rows_at <= 0.0
                or (rows is None and not self._durable_listing_degraded)
                or (time.monotonic() - self._durable_rows_at) >= DURABLE_ROWS_TTL_S
            )
            if not needs_durable_refresh and self._sessions_dir_mtime_ns is not None:
                from local_operator.paths import config_dir as _cfg_dir

                def _dir_mtime() -> int | None:
                    try:
                        return os.stat(_cfg_dir() / "sessions").st_mtime_ns
                    except OSError:
                        return None

                current_mtime = await asyncio.to_thread(_dir_mtime)
                if current_mtime != self._sessions_dir_mtime_ns:
                    needs_durable_refresh = True
            if needs_durable_refresh:
                rows = await self._refresh_durable_rows()
            if rows is None:
                # Nothing was ever read and the read is failing now, so there is
                # no listing to serve — empty, with ``listing_degraded`` naming
                # the read that failed so a client need not render that as "you
                # have no conversations".
                rows = self._durable_rows_last_good or {}
            from local_operator.session.attention import AttentionStore

            identities = {f"session/{session_id}" for session_id in rows}
            identities.update(
                f"session/{entry.record.session_id}" for entry in self.entries.values()
            )
            # THE LAST READ ON THIS ROUTE WITHOUT AN ARM, and the one the
            # incident's own traceback chain ends in (round-2 review MINOR-A,
            # round-2 QA Q-1). ``state_many`` rides out a contended lock for
            # ~10.8 s and then raises ``AttentionReadDeferred``; every ladder in
            # the tree classifies that verdict as 503-busy, but nothing here
            # caught it, so a lock that outlasted the store's retry budget left
            # ``_list_frame`` as an unhandled 500 on the phone's list route --
            # the only listing call site in the tree that behaved that way,
            # while its neighbours (``server/utils/desktop_sessions.py``,
            # ``session/catalog.py``, ``info/collect.py``) all degrade.
            #
            # The contract is the durable half's, one read further out: keep
            # what was last READ -- the previous states, or the store's own
            # DEFAULTS when nothing was ever read -- name the failure in
            # ``listing_degraded``, and let the next build heal it. THAT IS
            # RECENCY, NOT CURRENT TRUTH (round-3 review MINOR-2, round-3 QA
            # Q-1): a completion that lands or is acknowledged during the outage
            # is invisible to these marks until the next successful read, and
            # the direction that can be silently wrong is the dangerous one -- a
            # genuinely UNREAD completion served as ``unseen: false`` re-states
            # the confident negative this store exists to stop. Nothing in the
            # row discloses that, because no client can see it: ``degraded``
            # carrying ``["attention"]`` is the ONLY thing that says these marks
            # are stale rather than fresh.
            #
            # ``(sqlite3.Error, OSError)`` is the exact pair the two sibling
            # readers catch: the deferred verdict is a ``sqlite3.Error`` (it
            # subclasses ``OperationalError`` so the store's code rides
            # through), and a store that cannot be OPENED is an ``OSError``.
            try:
                # ONE store call, ONE connection, ONE snapshot: the aggregate
                # needs the states AND the change token together, and this
                # build's connection cost is pinned at one
                # (``test_summary_receipts_are_one_batch_off_the_event_loop``,
                # the read every phone repaint pays). ``state_many_and_revision``
                # states the pairing rationale; sharing the try block keeps the
                # listing's ``degraded`` and the aggregate's own marker from
                # disagreeing about whether the store was read.
                self._attention_states, revision = await asyncio.to_thread(
                    AttentionStore().state_many_and_revision, identities
                )
            except (sqlite3.Error, OSError):
                logger.warning("phone listing could not read attention state", exc_info=True)
                self._attention_listing_degraded = True
                revision = None
            else:
                self._attention_listing_degraded = False
            # Warm the tag projection OFF the loop (one marker read, and the
            # one store walk only when something really changed); the merge
            # below is then in-memory for tags like it is for pins.
            tags = await asyncio.to_thread(self.tags_snapshot)
            # The RUNNING clock, read off the loop like the tags above. The
            # candidate ids are taken HERE, on the loop, so the worker thread
            # never iterates ``self.entries`` while a dial mutates it.
            self._last_user_times = await asyncio.to_thread(
                _read_last_user_times,
                [
                    entry.record.session_id
                    for entry in self.entries.values()
                    if _buys_last_user(entry)
                ],
            )
            out = self._merge_summaries(rows, tags)
            # The rows and the aggregate leave the build TOGETHER and are
            # published by the caller in ONE assignment (review round 1,
            # MINOR-1): a caller that resumes late must never publish build A's
            # rows beside build B's aggregate.
            return out, await self._unread_aggregate(out, revision)

        task = self._summaries_task
        if task is None or task.done():
            # A done-but-unpublished task starts a NEW build (its own caller's
            # tail below is what publishes IT), so no caller ever serves a
            # build another caller has not captured yet.
            task = asyncio.ensure_future(_build())
            self._summaries_task = task
        try:
            out, aggregate = await task
        except BaseException:
            if self._summaries_task is task:
                self._summaries_task = None
            raise
        # ONE ASSIGNMENT SITE for the pair (review round 1, MINOR-1): the rows
        # and the unread block are published TOGETHER, so a payload can never
        # read build A's rows beside build B's aggregate -- joiners included,
        # which is why the assignment sits after the shared await rather than
        # inside ``_build``.
        self._summaries_cache = out
        self._unread_snapshot = aggregate
        self._summaries_at = time.monotonic()
        return out

    async def _unread_aggregate(
        self,
        rows: list[dict[str, Any]],
        revision: tuple[int, int, int] | None,
    ) -> dict[str, Any]:
        """The ONE unread-aggregate implementation behind both read surfaces.

        ``GET /api/attention/unread`` (the badge route) and the top-level
        ``unread`` block on the list payload are built from THIS result of THIS
        build, so they cannot disagree [ADR 0006 §1.1/§1.2 @5acb2331, and its
        equality test: the route count equals the number of rows carrying
        ``unseen: true`` in the ``/api/sessions`` body captured in the same
        pass].

        ``rows`` -- the merged listing this build is publishing, in its final
        order -- IS the population, and each half is filtered in ONE place: the
        durable rows carry the scan's own verdict, and the live half passes
        ``_live_generation_is_user_facing``, which asks the SAME one function of
        a live-only id's marker (``resume.is_user_session_origin``; the scan
        asks it of every marker it parses). So a conversation the listing does
        not paint is a conversation this method cannot count, BY CONSTRUCTION --
        there is deliberately no second filter here, and no store-side census,
        which on a real machine counts subagent receipts and ``agent/<id>``
        namespaces the app never shows [ADR §1.2's "one predicate, named once";
        review round 1 MAJOR-1]. The per-id ``_durable_user_session_dir``
        re-derivation this used to run is gone with it: §1.2 names that detail
        check (transcript + name + origin) as NOT the predicate, because it
        would put a durable-but-detail-less row -- a mail-spool conversation
        with no transcript yet -- in one set and not the other.

        ``degraded`` seeds from the build's WHOLE read verdict
        (``listing_degraded``: the durable walk AND the attention read), never
        from the attention read alone [review round 1, MINOR-2]: a listing
        built over a failed durable walk is serving last-good rows, or none, and
        ``count: 0`` beside it would clear the operator's badge on a listing
        that was never fully read. The absences are load-bearing: ``count`` must
        never be 0 on a degraded build (a store that could not be read is not an
        empty pile [docs/ATTENTION.md]), and ``revision``/``conversations`` are
        absent for the same reason -- this shape claims nothing it could not
        read, and every client's remedy for "unknown" is the one §1.4 states:
        do not touch the badge.

        Each included row also carries push/ack-sync S2's ``push_handle``
        (ADR §4), minted in ONE batched key read per build -- the one I/O
        this method does, which is why it is async. See
        :mod:`local_operator.mobile.push_handles` for the mint, the key
        refusal, and the documented rotation.
        """
        verdict = list(self.listing_degraded())
        if verdict or revision is None:
            if not verdict:
                # Defensive: a failed attention read sets the flag above, so an
                # empty verdict with ``revision is None`` is unreachable today
                # -- but the shape must still be the degraded one if a future
                # edit ever separates those two plain facts.
                from local_operator.session.catalog import DECORATION_ATTENTION

                verdict = [DECORATION_ATTENTION]
            return {"degraded": verdict}
        conversations: list[dict[str, Any]] = []
        for row in rows:
            if not row["unseen"]:
                continue
            session_id = row["session_id"]
            state = self._attention_states.get(f"session/{session_id}", {})
            conversations.append(
                {
                    "session_id": session_id,
                    "completion_token": state.get("completion_token"),
                    "kind": state.get("kind"),
                    # The row's existing pair [sequence, acknowledged], never
                    # widened (unlike the store-wide triple above): the mobile
                    # client mirrors this shape [ADR §1.1].
                    "revision": list(state.get("revision") or (0, 0)),
                }
            )
        if conversations:
            # Push/ack-sync S2 [ADR 0006 §4 @22e2cce2]: each served row carries
            # its conversation handle, minted in ONE key read for the whole
            # build, off the loop (the first build CREATES the key file). The
            # mint is deterministic and the key persists under the
            # config root, so a later completion -- or a daemon restart --
            # serves the SAME handle for the same conversation; nothing here
            # remints (push_handles states the refusal and the documented
            # rotation). The failure stays additive like the field itself: a
            # key this build cannot use leaves the rows without handles rather
            # than failing S1's read.
            from local_operator.paths import config_dir

            try:
                handles = await asyncio.to_thread(
                    push_handles.conversation_handles,
                    config_dir(),
                    [conversation["session_id"] for conversation in conversations],
                )
            except (push_handles.PushHandleKeyCorrupt, OSError) as exc:
                # One bounded line, no ``exc_info`` (the log hygiene the
                # device registry states at `_push_call`): a phone polling
                # the badge must not write a traceback per attempt while the
                # key stands unreadable -- the sentence IS the diagnosis.
                logger.warning(
                    "push handles unavailable at %s: %s",
                    push_handles.key_path(config_dir()),
                    exc,
                )
            else:
                for conversation, handle in zip(conversations, handles, strict=True):
                    conversation["push_handle"] = handle
        return {
            "count": len(conversations),
            "revision": list(revision),
            "degraded": [],
            "conversations": conversations,
        }

    def unread_snapshot(self) -> dict[str, Any]:
        """The unread aggregate of the listing snapshot last built.

        Read it right after awaiting :meth:`summaries` -- the two are the same
        build, which is what makes the badge number and the in-app count one
        fact instead of two. Both surfaces do exactly that: ``_list_frame``
        embeds the result as the top-level ``unread`` block, and
        ``api_attention_unread`` serves it as the route's whole body.

        Before the first build nothing has been READ AT ALL -- not a failed
        read, a read that has not happened -- and the answer claims nothing: the
        degraded SHAPE (``count`` absent), borrowing that vocabulary because
        every client's remedy for it is identical (do not touch the badge, try
        again), not because a read failed. That state is unreachable through
        either route (both build first), and it exists for a direct caller
        rather than as a contract.
        """
        snapshot = self._unread_snapshot
        if snapshot is None:
            # See the docstring: no read has happened yet -- the shape is the
            # degraded one because the remedy is identical, not because a read
            # failed (review round 1, NIT-1).
            from local_operator.session.catalog import DECORATION_ATTENTION

            return {"degraded": [DECORATION_ATTENTION]}
        return snapshot

    def listing_unread_count(self) -> int | None:
        """The listing's unread count for the push lane, or ``None`` when unknown.

        THE BADGE'S NUMBER, read from the same snapshot :meth:`unread_block`
        serves, so a push banner's "N conversations need you" equals the phone's
        badge (ADR 0006 §1.4/§3.2). The lane used to fall back to the worker's
        store census instead, and on 2026-11-14 the operator's first real push
        read "Task complete · 47502 conversations need you" — lifetime history,
        not his handful of unread conversations.

        ``None`` is the degraded shape (``count`` absent: a failed read, or no
        build yet). The census is deliberately NOT the fallback — it is the
        defect — and neither is 0, which this module already refuses to claim
        for a store it could not read; the payload drops the count term instead
        (``push_payload.wire_count``).

        THREADING: the push worker calls this from its ``to_thread`` pass, off
        the loop. It is a plain attribute read and nothing else: the snapshot is
        published by ONE reference assignment in :meth:`summaries` and never
        mutated afterwards, so a worker thread sees either the old dict or the
        new one, whole. No lock, no I/O and no loop hop — keeping it fresh is the
        scan's job (``MobileDaemon._refresh_push_count``), on the loop, before
        the worker's pass starts.
        """
        snapshot = self.unread_snapshot()
        count = snapshot.get("count")
        if snapshot.get("degraded") or not isinstance(count, int) or isinstance(count, bool):
            return None
        return count

    def unread_block(self) -> dict[str, Any]:
        """The list payload's ``unread`` block: the aggregate minus its rows.

        The block is a SIBLING of ``degraded`` on the list payload, not a
        member of ``capabilities``: that dict is a feature-flag bag where a
        missing key means "this build does not have it", so an unread count
        living there would be read as absent-by-construction on every older
        relay -- where absence must mean "unknown, do not touch the badge".
        The per-conversation list stays off the block because the payload's
        ``sessions`` rows are already the same conversations -- the block
        carries the number and the token, which is what the badge and its
        change detector need.
        """
        return {
            key: value for key, value in self.unread_snapshot().items() if key != "conversations"
        }

    def set_pins(self, session_id: str, pinned: bool) -> bool:
        """Set one session's durable pin and refresh the table's copy.

        Delegates to :mod:`local_operator.tui.sidebar_pins` — the ONE pin store —
        so a pin made on the phone is the same pin the terminal's ``F10`` and the
        desktop app's row action read and write. This is the whole reason the
        phone's pin rides this file rather than a relay-local list: a pin is a
        durable user statement about a conversation, not a per-surface view
        preference, and a second store would make the surfaces disagree about
        which conversations are pinned.

        BLOCKING WORK ONLY — the disk write and the read-back. It is called
        through ``asyncio.to_thread`` (see ``api_session_pin``), so it must NOT
        touch the loop: ``notify_list_changed`` does ``asyncio.Queue.put_nowait``
        on the SSE queues, and doing that from a foreign thread is not safe and
        can drop the repaint until the next keepalive (review round 1, MAJOR 2).
        The caller wakes the stream on the loop, right after this returns.

        Invalidates the summaries cache here rather than in the caller because
        that is plain in-memory state (``_summaries_cache = None``), which is
        safe off-loop and belongs beside the change that made it stale: the pin
        is membership in a display section, so the row must move even though
        nothing else about it changed.

        Returns the state the READER now reports, not ``set_pin``'s answer: the
        two differ exactly when the reader prunes the id (its folder is gone),
        and the phone must be told what its list will show (QA round 1, Q2).
        """
        from local_operator.paths import config_dir

        set_pin(config_dir(), session_id, pinned)
        self.pins = tuple(read_pins(config_dir()))
        self.invalidate_merged_summaries()
        return session_id in self.pins

    def _merge_summaries(
        self, durable: dict[str, Any], tags: dict[str, dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        """Merge cached durable rows with fresh live state into summary rows.

        Split out of ``summaries`` so the cache layer and the row shape are
        separately testable, and NOT pure in-memory work any more, with the one
        exception named: a LIVE-ONLY entry -- an id the durable scan did not
        return -- is checked against ``_live_generation_is_user_facing`` before
        it is merged, so the listing PAINTS exactly the set the unread
        aggregate COUNTS (push/ack-sync S1 remediation, review round 1
        MAJOR-1; that helper states the one-predicate rule and why a missing
        or unreadable marker is the user's own). An id the scan DID return
        skips the check: it is user-facing by the scan's own verdict, and
        re-reading its marker would be a second syscall for an answer already
        in hand.

        ``tags`` is the projection to decorate rows with; the caller passes the
        table's cached snapshot (warming it off the loop first), while the
        default is for direct callers and does the marker read itself. Either
        way a row ALWAYS carries ``tags``/``primary`` -- untagged is ``[]`` and
        ``None`` -- so a client never has to distinguish "no tags" from "this
        build does not send them".
        """
        if tags is None:
            tags = self.tags_snapshot()
        active: dict[str, SessionEntry] = {}
        for entry in self.entries.values():
            if entry.ended:
                continue
            session_id = entry.record.session_id
            if session_id not in durable and not _live_generation_is_user_facing(session_id):
                continue
            prior = active.get(session_id)
            if prior is None or entry.record.heartbeat_at > prior.record.heartbeat_at:
                active[session_id] = entry
        out: list[dict[str, Any]] = []
        ranks: dict[str, tuple[tuple[int, int, float, str], bool]] = {}
        from local_operator.paths import config_dir as _config_dir
        from local_operator.session.temporary import RowProjector

        # The ``temporary`` object per row (``null`` for every ordinary one):
        # a durable row already carries the scan's verdict, so only a live-only
        # row pays a stat for its mark.
        temporary_rows = RowProjector(_config_dir())
        for session_id in set(durable) | set(active):
            entry = active.get(session_id)
            # THE SESSION-HEALTH RECEIPTS (mobile UX batch 2, U7). The phone used
            # to render an ended or degraded session exactly like a live one —
            # the summary carried no flag, and the projection's own fields were
            # never True on any wire path. This is the daemon half of the fix:
            #
            # * ``ended`` — an entry for THIS id exists and is ended, and no
            #   non-ended entry does (``active`` holds only the latter). That
            #   ended entry is the receipt of a death THIS daemon observed, and
            #   the row itself keeps its place via the durable listing. A pure
            #   durable-only row (nothing registered since boot) reports False:
            #   the daemon has not observed this conversation end, and claiming
            #   it would be guessing.
            # * ``degraded`` — the live entry's own dial is down (``_dial`` sets
            #   it on a failed connect, the reader loop on a dropped one):
            #   "record fresh but socket unreachable". False for a durable-only
            #   row by construction.
            #
            # Both are additive and defaulted, the same rolling-upgrade rule
            # the counts follow: an older client ignores them and renders
            # exactly as before.
            ended = False
            degraded = False
            if entry is None:
                ended = any(
                    candidate.ended and candidate.record.session_id == session_id
                    for candidate in self.entries.values()
                )
            else:
                degraded = bool(entry.degraded)
            counts = _advertisable_counts(entry)
            p = entry.projection if entry else None
            opened = _open_ask_time(p)
            row = durable.get(session_id)
            identity = self._durable_identities.get(session_id) or _DurableIdentity()
            live_model = p.model_label if p else (entry.record.model_label if entry else "")
            attention = self._attention_states.get(f"session/{session_id}", {})
            # BIRTH, AND THE FALLBACK IS THE RUNTIME'S OWN START, never 0.0.
            # ``_creation_dates`` is resolved off-loop by ``_refresh_durable_rows``
            # for a live session the bounded history listing did not carry — but
            # there is a window (a session just started from the phone, before the
            # 1 s durable refresh runs) where neither a durable row NOR a resolved
            # date exists. Falling back to 0.0 there put a brand-new conversation
            # at the BOTTOM of its tier and then JUMPED it to the top the moment
            # the real date landed: the highest-sorting ``-created_at`` term
            # flips ends when a zero becomes a large number. ``started_at`` is the
            # runtime's own clock, which for a conversation that was just created
            # (and so was just started) is its birth to within the process
            # handshake — close enough that the row holds its place across the
            # transition instead of leaping, and honest about the fact that the
            # exact birth is not known yet. The id tie-break below makes the order
            # total for any remaining equal values.
            created_at = (
                row.created_at
                if row
                else self._creation_dates.get(session_id)
                or (float(getattr(entry.record, "started_at", 0.0) or 0.0) if entry else 0.0)
            )
            mtime = row.mtime if row else entry.record.started_at if entry else 0
            background = _advertisable_background(entry)
            provisional = session_id in self.provisional_active
            live_state = _live_state_of(entry, provisional=provisional)
            rank, is_active, running = _rank_row(
                session_id,
                entry=entry,
                row=row,
                created_at=created_at,
                mtime=mtime,
                attention=attention,
                pending_kind=(p.pending.kind if p and p.pending else ""),
                # THE PHONE-WOKEN WINDOW (review MAJOR 1): a /wake this daemon
                # accepted but has not yet seen register a record. Ranking it as a
                # live row is what makes it land in Active at once instead of
                # flashing under Previous until the runtime publishes.
                provisional=provisional,
            )
            ranks[session_id] = (rank, is_active)
            out.append(
                {
                    "session_id": session_id,
                    # SECTION IS THE SHARED ``active`` RULE, not "a live entry
                    # exists". See ``_rank_row``: a durable-only conversation
                    # with an unseen completion is Active on every other surface,
                    # and calling it Previous here is what put one conversation
                    # in two different lists depending on where you looked.
                    "section": "active" if is_active else "previous",
                    "pinned": session_id in self.pins,
                    "temporary": temporary_rows.info(
                        session_id, bool(getattr(row, "temporary", False)) if row else None
                    ),
                    # Tag decoration, from the same registry snapshot for every
                    # row in this listing. Always present (see the docstring).
                    **_tag_fields(tags, session_id),
                    "conversation_name": (p.conversation_name if p else "")
                    or (entry.record.conversation_name if entry else "")
                    or (row.name if row else ""),
                    # Live values first (projection, then the discovery record);
                    # with no attached runtime, the journal's own record
                    # (``_DurableIdentity``) instead of an empty field the phone
                    # renders as ``n/a``.
                    "cwd": (p.cwd if p else (entry.record.cwd if entry else "")) or identity.cwd,
                    "model_label": live_model or identity.selector,
                    # ADDITIVE: a rung from the model's ladder (the ``/api/models``
                    # ``efforts`` vocabulary) or ``None`` when unknown or the model
                    # has none. An older client ignores the key.
                    # A live projection's "" is a real answer (no ladder), so the
                    # journal is consulted only when no projection exists — OR
                    # when the row's model itself came from the journal (review
                    # m1): the pair is shown together, so it comes from ONE
                    # source rather than a journal model beside a live "no effort".
                    "effort": ((p.effort or None) if p and live_model else identity.effort),
                    "streaming": bool(p and p.streaming),
                    # A SIGNALLED RUNTIME STREAMS TOO, so this list's own spinner
                    # said "working" about a session somebody had already asked
                    # to leave. The record's phrase is carried here so the
                    # phone's row ladder CAN say what it is instead of inferring
                    # it from ``streaming``; the field is additive, so a client
                    # that does not know it renders exactly as before (UX
                    # round 2, U8).
                    "leaving": (str(getattr(entry.record, "leaving", "") or "") if entry else ""),
                    # THE UPDATE WINDOW, carried the same way and for the same reason as
                    # the phrase one line up: an idle runtime moving to the build on disk
                    # is alive, accepting messages and about to run them, and the phone's
                    # row would otherwise describe it exactly as it describes an idle
                    # session — the one state the operator most needs to be told about,
                    # because it is the one where their message is queued rather than
                    # refused (``types.UPDATING``). The value is the build pair; a client
                    # that does not know the field renders exactly as before.
                    "updating": (str(getattr(entry.record, "updating", "") or "") if entry else ""),
                    "needs_attention": bool(p and p.pending),
                    "pending_kind": p.pending.kind if p and p.pending else "",
                    # THE PARENT'S OWN COUNT, from the record — not from the live
                    # projection this used to walk. Two definitions of one number
                    # were in play: this line counted ``status == "running"`` over
                    # ``p.subagents`` while the record counts ``RUNNING_SUBAGENT_STATUSES``
                    # (``session/runtime/types.py``), which also holds ``starting``
                    # and ``pausing``. The record is the one source that answers for
                    # every row — the phone's own relay view exists only for a
                    # session it happens to be tailing — so one number cannot come
                    # out twice.
                    #
                    # AND THE DAEMON IS WHAT SAYS SO, NOT THE CLIENT.
                    # ``_advertisable_counts`` returns ``None`` for a session this
                    # daemon cannot vouch for (degraded dial, stale beat, a runtime
                    # that is leaving), because the summary carries no status CODE
                    # for a client to rank against and a client drawing a mark from
                    # the counts alone would keep advertising children the terminal
                    # and the desktop are calling "Leaving…" (UX round 1, U1).
                    # ``None`` is "not reported", never ``0``, and the client hides
                    # both marks on it.
                    #
                    # The pair is carried separately rather than summed because a
                    # child parked waiting for a capacity slot is not spending
                    # anything, and "queued with nothing running" is not an idle
                    # session — a distinction the CATALOGUE label draws (running ·
                    # queued) even though this list's chip deliberately sums the two
                    # (see ``session-list.tsx``).
                    "subagents_running": counts[0],
                    "subagents_queued": counts[1],
                    # The orthogonal Running fact and the two counts the pair
                    # above does not carry; see ``_advertisable_background``.
                    **background,
                    "running": bool(
                        running or background["background_work"] or (p and p.streaming)
                    ),
                    "ended": ended,
                    "degraded": degraded,
                    # Additive local liveness state (matching remote summaries)
                    # so Relay Web and Mobile App detect wedged local sessions.
                    "live_state": live_state,
                    # WHO opened this conversation, when an agent did — the
                    # frozen three-key object the desktop wire publishes
                    # (``resume.OPENED_BY_KEYS``), or None on every ordinary
                    # row. Present iff the row's marker says
                    # ``ORIGIN_AGENT_WORKSTREAM``: the durable scan already
                    # parsed that marker (``recent_session_rows`` reads
                    # ``workstream_opened_by`` on exactly those rows), so this
                    # line costs no read on the loop, and every other row pays
                    # a comparison. The PRESENCE is the fact — the phone chip
                    # is drawn from it, not from any member, because on a
                    # top-level requester's row all three members are null and
                    # the row is still not the operator's own conversation
                    # (the 2026-09-18 confusion class).
                    "opened_by": (row.opened_by if row else None),
                    # The bound agent's id and picture sha (``agent_avatar``
                    # contract), resolved off-loop in ``_refresh_durable_rows``.
                    # BOTH keys always: the phone's merge treats an absent key as
                    # no claim, so a removed picture must arrive as ``null``. The
                    # image itself is ``GET /v1/agents/{agent_id}/avatar?v=<sha>``
                    # on THIS relay (``api_agent_avatar``).
                    **self._avatar_fields.get(
                        session_id, {"agent_id": None, "avatar_sha256": None}
                    ),
                    "todos_open": sum(
                        1
                        for phase in (p.todos if p else [])
                        for todo in phase.items
                        if todo.status in ("pending", "blocked")
                    ),
                    "mtime": mtime,
                    # The SAME value the rank used, so the wire and the order
                    # cannot disagree about a row's birth (see the resolution
                    # note above).
                    "created_at": created_at,
                    # THE PERSON'S OWN LAST MESSAGE, epoch seconds (the same
                    # unit as ``created_at``/``mtime``), so the phone's drawer
                    # can order RUNNING rows the way the desktop sidebar does
                    # (``chat-list-sections.ts``: ``last_user_at``, falling back
                    # to ``created_at``). ``mtime`` cannot serve: it moves on
                    # every streamed reply and re-sorts the section under the
                    # thumb (``session/last_user.py`` has the measurement).
                    # ALWAYS PRESENT; ``None`` is "unknown" -- no user message
                    # yet, an unreadable transcript, or a row that is not
                    # running and so never paid the read -- and the client's
                    # fallback runs on it, never a minted epoch. Only a live,
                    # non-ended entry can carry a value (``_buys_last_user``).
                    "last_user_at": (
                        self._last_user_times.get(session_id) if entry is not None else None
                    ),
                    "completion_kind": attention.get("kind") or "",
                    "human_unread": attention.get("human_unread"),
                    # Bind explicit broad reads to the rendered head even when
                    # the row had no human token. A later badge is not a view.
                    **(
                        {"completion_revision": attention["revision"]}
                        if attention.get("unseen") and "revision" in attention
                        else {}
                    ),
                    # Shared completion receipts, not transcript activity or
                    # heartbeat freshness, decide whether an outcome is unread.
                    "unseen": self._is_unseen(session_id, row, entry),
                    # THE OUTSTANDING ASKS (design §4/§5.0), from the live
                    # projection's own count -- never re-derived here, because
                    # the projection IS the queue's fold and a second count
                    # would be a second answer to "how many questions are
                    # waiting". None while the runtime does not publish asks at
                    # all (the feature is dark there), and the row then OMITS
                    # the key; a LIVE runtime with nothing outstanding sends 0
                    # instead (the WIRE FIX), which the client reads as "engine
                    # is live, nothing waiting" — so the row can tell "nothing
                    # waiting" from "this runtime cannot say", which is the
                    # same presence rule the projection and the frontend state
                    # follow.
                    #
                    # It is NOT ``needs_attention``/``pending_kind``: those stay
                    # the APPROVAL signals, and an ask is a question the agent
                    # can keep working through rather than a run held hostage.
                    "asks_open": (p.asks_open if p is not None else None),
                    **({"ask_opened_at_ms": opened} if opened else {}),
                    # Cache-only provenance, removed by _list_frame. Tie it to
                    # THIS row, not a later poll or a namesake generation.
                    **({"_status_only": entry.status_asks} if entry and entry.status_asks else {}),
                }
            )
        # THE SHARED RANK, straight from ``_rank_row`` — not a key re-derived
        # here. Pins are NOT part of this sort: like the sidebar's ★ Pinned
        # section, a pin is a DISPLAY lift applied by the client (see
        # ``session-list.tsx``), so pinning a row never moves it within Active or
        # Previous and the two surfaces keep agreeing about the ranking itself.
        # The id tie-break inside ``entry_for``'s key makes the order total, so
        # two rows of equal birth cannot swap places between polls.
        for summary in out:
            # Absence, not ``null``: see the ``asks_open`` comment above.
            if summary.get("asks_open") is None:
                summary.pop("asks_open", None)
        out.sort(key=lambda summary: ranks[summary["session_id"]][0])
        return out

    def notify_list_changed(self) -> None:
        """Wake the list SSE subscribers for a repaint.

        Deliberately does NOT invalidate the summaries cache. Every projection
        push from a live registrant calls this (~30x/s while streaming), and
        invalidating here re-ran the full durable directory scan on each one —
        which defeated the TTL cache in exactly the busy case it was built for
        (measured: 30 repaints produced 30 scans at 42-92 ms each). A push
        changes only LIVE fields, and ``_merge_summaries`` recomputes those
        from ``self.entries`` on every build, so the cached durable rows stay
        correct across it. Callers that genuinely change the DURABLE set
        (registration, death, wake, seen) call
        :meth:`invalidate_summaries_cache` themselves.
        """
        self.list_revision += 1
        for queue in self.list_subscribers:
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    @property
    def seen_store(self):
        """The persisted seen-state store, created on first use.

        Lazy so the store resolves ``config_dir()`` at verdict time — tests
        patch it after building the table, and a bare SessionTable pays
        nothing until a verdict runs.
        """
        if self._seen_store is None:
            from local_operator.mobile.seen import SEEN_STORE_NAME, SeenStore
            from local_operator.paths import config_dir

            self._seen_store = SeenStore(config_dir() / SEEN_STORE_NAME)
        return self._seen_store

    def _is_unseen(self, session_id: str, row: Any, entry: SessionEntry | None) -> bool:
        """Only completed outcomes count; subscribers and mtimes prove no read."""
        return bool(self._attention_states.get(f"session/{session_id}", {}).get("unseen", False))


class _OutcomeReader:
    """``bootstrap_transcript``'s reads, without a writer-locked ``Transcript``.

    WHY. Both relay callers of ``bootstrap_transcript`` (the restart sweep and
    the discovered-death classification) used to construct a full
    ``Transcript`` per session: that takes the session's WRITER lock (waiting up
    to 5 s when it is held) and JSON-decodes the whole journal into memory --
    to answer two one-row questions (``latest_custom`` and
    ``latest_custom_entry``) plus ``.directory``. Under load that is the lock a
    booting runtime waits on, and the operator's ``mobile.log`` carried 165
    "stayed locked for 5.0s" lines from exactly these opens, clustered right
    after relay restarts. ``read_latest_custom_entry`` answers the same
    questions by a backward walk over complete lines, with no lock and no
    resident journal, and its docstring pins row-for-row agreement with the
    resident object for well-formed journals.

    The readable path is resolved EAGERLY (``read_only``, so a pure reader
    never restores an archive in place): an archive this build cannot read
    raises here, at construction, exactly where ``Transcript(...)`` raised, so
    the sweep's per-session skip-and-log contract is unchanged.

    THE LEGACY-BASELINE BRANCH needs the whole history. A conversation with no
    eligible marker and no ``completion_token`` makes ``bootstrap_transcript``
    call ``build_llm_history()`` and ``entries()`` to find its final assistant
    turn (``attention._import_transcript_outcome``). Those cannot be answered
    by a one-row backward walk, so ONLY that branch opens a full transcript --
    ``read_only``, so still no writer lock and no archive restore -- once, on
    first use. Without them the branch raised ``AttributeError``, which the
    bootstrap's broad guard logged as a traceback warning and the ``complete``
    baseline was never published (agent review round 1, R1-2).
    """

    def __init__(self, directory: Path) -> None:
        from local_operator.session.compression import transcript_for_read

        self.directory = directory
        transcript_for_read(directory, read_only=True)
        self._full: Any = None

    def _transcript(self) -> Any:
        if self._full is None:
            from local_operator.session.transcript import Transcript

            self._full = Transcript(self.directory, read_only=True)
        return self._full

    def build_llm_history(self) -> Any:
        return self._transcript().build_llm_history()

    def entries(self) -> Any:
        return self._transcript().entries()

    def latest_custom_entry(self, custom_type: str) -> Any:
        from local_operator.session.transcript import read_latest_custom_entry

        return read_latest_custom_entry(self.directory, custom_type, read_only=True)

    def latest_custom(self, custom_type: str) -> dict[str, Any] | None:
        # The same expression ``Transcript.latest_custom`` uses.
        entry = self.latest_custom_entry(custom_type)
        return dict(entry.payload.get("details", {})) if entry is not None else None


def _classify_discovered_death(session_id: str, *, reaped_owner: Any | None = None) -> None:
    """Publish the durable outcome for a runtime the scan just found dead.

    WHY THE DAEMON HAS TO DO THIS. Every other writer of a session's durable
    outcome needs either a process that still exists or an open that happens
    after the fact: the dying runtime writes its OWN marker (so a SIGTERM is
    covered and a SIGKILL is not), a watching viewer journals what it witnessed,
    and ``Session.__init__`` classifies on the next open. A daemon-OWNED session
    killed while nobody watched therefore had NO record at all — no notice on the
    phone, no ``completion_kind`` for the list, and no outcome for the frame's
    ``stop_reason`` to be filled from (UX round 1, U1/U5).

    The same import, on the same worker thread, as ``_bootstrap_mobile_attention``
    already runs for up to 100 directories at boot — this is that sweep moved to
    the moment the death is DISCOVERED, which is the only new thing about it.
    The caller bounds it to one call per discovered death and to a daemon that
    dials (an observer daemon's contract is to write nothing), and
    ``bootstrap_transcript`` itself publishes nothing while a live owner holds
    the record — which is what makes the successor race harmless: a runtime that
    retired has already republished, so this classifies nothing and the
    successor's own outcome stands.

    ``reaped_owner`` is the dead record ``registry.scan`` reported, handed on to
    the classification so a caller that classified after its own sweep still
    carries the record — ``scan`` MOVES a dead record into the run namespace's
    ``reaped/`` sidecar rather than deleting it (and the classifier reads that
    sidecar too), so this is now belt-and-braces rather than the only road to
    an answer. Without it a caller whose sweep was what proved the pid dead
    has nothing left to hand over, and a future ``scan`` that moved a record
    somewhere this reader does not look would erase the evidence for the very
    death it just discovered (review round 2, MINOR-1).
    """
    from local_operator.session.attention import bootstrap_transcript

    directory = _durable_user_session_dir(session_id)
    if directory is None:
        return
    try:
        bootstrap_transcript(_OutcomeReader(directory), reaped_owner=reaped_owner)
    except Exception:  # noqa: BLE001 — a listing must survive an unparsable transcript
        logger.debug("classifying a discovered death failed", exc_info=True)


def _bootstrap_mobile_attention() -> None:
    """Migrate the retained list once on daemon startup, not on passive reads."""
    from local_operator.paths import config_dir
    from local_operator.session.attention import bootstrap_transcript

    root = config_dir() / "sessions"
    if not root.is_dir():
        return
    # Match the relay's bounded recent-history surface. Older conversations are
    # imported when a real Session loads them, avoiding an unbounded boot scan.
    live = {record.session_id for record, state in registry.scan() if state == "live"}

    def _mtime(path: Path) -> float:
        # A directory deleted between ``iterdir`` and ``stat`` would otherwise
        # raise out of ``sorted`` and abort the sweep the same way an
        # unreadable transcript did; it sorts last and is skipped below.
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    directories = sorted(root.iterdir(), key=_mtime, reverse=True)
    skipped = 0
    for directory in directories[:100]:
        if directory.name in live:
            continue
        # ONE unreadable session must never abort the sweep. The caller marks
        # ``_attention_bootstrapped`` only after this returns, so a raise here
        # re-ran the whole sweep on every 2 s scan forever (57k+ warnings in
        # the field, phone stuck on "Not answering"). The field case was a
        # ``.zst`` archive written by a 3.14 runtime and read by a 3.13 daemon
        # (``ArchiveUnavailable``), but a truncated archive, a permission
        # error or a malformed journal line fail the same way, so the guard is
        # deliberately broad: a skipped session is still migrated later when a
        # real Session opens it. The log names only the session id and the
        # exception class — never transcript content — and is one line per
        # skipped session, bounded by the 100-directory window above.
        try:
            if _durable_user_session_dir(directory.name) is not None:
                bootstrap_transcript(_OutcomeReader(directory))
        except Exception as exc:  # noqa: BLE001 — see the comment above
            skipped += 1
            logger.warning(
                "mobile attention bootstrap skipped session %s: %s",
                directory.name,
                type(exc).__name__,
            )
    if skipped:
        logger.info("mobile attention bootstrap finished with %d skipped session(s)", skipped)


#: The outcome types the runtime NAMES as a completed mutation, and therefore the
#: only routed answers the phone paints in the success container. Deliberately a
#: CLOSED set of the runtime's own words rather than a guess from ``style``: the
#: runtime marks a completed write (``goal_set``, ``agent_attached``,
#: ``team_attached``, ``forked``) but leaves an informational report and a
#: completed write both at ``style="info"`` ("no goal set — /goal <text> to set
#: one" beside "renamed to x"), so anything else defaults to neutral and fails
#: safe when a new command ships without a type (design round 1, D1).
_SLASH_SUCCESS_TYPES = frozenset({"goal_set", "agent_attached", "team_attached", "forked"})

#: A folded listing is one notice line on a phone. The rows are joined until this
#: many characters and the remainder is elided, so a hundred-team roster cannot
#: push the composer off the screen.
_SLASH_RECEIPT_CHARS = 400


#: Registry descriptions that name a TERMINAL affordance, rewritten for the
#: phone's sheet. Only the rows that differ; see the catalogue builder.
_PHONE_SLASH_DESCRIPTIONS = {
    # "(shift+tab cycles)" is the TUI's own key chord — a phone has no shift and
    # no tab, so the parenthetical is an instruction the reader cannot follow.
    "effort": "Show or set this session's reasoning effort",
    # The `/title --refresh` half exists to teach the terminal's help table a
    # flag; the sheet's reader types `/rename <words>`.
    "rename": "Name this conversation",
}


def _slash_receipt(outcome: Any, command: str) -> tuple[str, str, bool]:
    """``(detail, tone, refused)`` for one routed slash outcome — the phone's line.

    THE RUNTIME'S OWN WORDS FIRST. ``text`` is written for a person and is what
    every other surface prints, so it passes through unchanged.

    A ``block`` outcome carries ROWS INSTEAD (``/context``'s two-slot rows,
    ``/team``'s and ``/agent``'s three-slot rows), and they are folded rather than
    dropped — a command that ran and said nothing reads as a dead tap, which is
    the defect this surface exists to remove (issue #1869). The fold takes EVERY
    row of arity >= 2 as ``row[0]: row[1]``: the third slot is the TUI's own
    description text and would triple the line, and keying on an exact arity is
    what dropped every real listing, since no producer emits two-slot rows for a
    roster (review round 1, R1-1; QA Q1). ``/mcp`` with servers configured carries
    NEITHER text nor rows — its roster is a live panel on the terminal, which the
    runtime says by putting the line in ``text``.

    ``tone`` is the container, and ``refused`` is the outcome saying it did not do
    the thing. One classification serves both readers: the composer paints the
    neutral surface for a receipt and keeps the draft when ``refused``, so a
    mistyped argument costs one word rather than the whole command (UX round 1,
    U3), and the success wash is reserved for the outcomes the runtime names as a
    completed mutation (design round 1, D1).
    """
    if not isinstance(outcome, dict):
        return f"ran /{command}", "neutral", False
    text = str(outcome.get("text") or "").strip()
    data = outcome.get("data")
    if not text:
        items = data.get("items") if isinstance(data, dict) else None
        if isinstance(items, list):
            rows = []
            for row in items:
                if not isinstance(row, (list, tuple)) or len(row) < 2:
                    continue
                rows.append(f"{row[0]}: {row[1]}")
            if rows:
                text = " · ".join(rows)
    if not text:
        # Nothing to show and nothing claimed: the same ``ran /…`` the runtime's
        # own receipt uses, so a noop (a listing the frontend owns) is not silent
        # without pretending to have printed something.
        text = f"ran /{command}"
    tone = (
        "success"
        if isinstance(data, dict) and str(data.get("type") or "") in _SLASH_SUCCESS_TYPES
        else "neutral"
    )
    # ``data.ok`` is the runtime's structured verdict and OUTRANKS the tint: a
    # successful loosening is deliberately painted `warning` (loosening is the
    # loud direction), so the old rule turned every success into a refusal on
    # the phone and kept the composer's draft (agent review round 1, B1). The
    # tint rule remains only for an older runtime that sends no verdict.
    if isinstance(data, dict) and "ok" in data:
        refused = not bool(data.get("ok"))
    else:
        refused = outcome.get("kind") == "error" or outcome.get("style") == "warning"
    if len(text) > _SLASH_RECEIPT_CHARS:
        text = text[: _SLASH_RECEIPT_CHARS - 1].rstrip() + "\u2026"
    return text, tone, refused


def _child_job_owner(daemon: "MobileDaemon", job_id: str) -> str | None:
    """The session id whose published roster lists ``job_id``, or ``None``.

    POSITIVE evidence only (docs/SUBAGENT_COMPOSER.md §3.7 lineage): a job the
    relay cannot place anywhere answers ``None`` and the runtime decides — a
    just-launched child may not have reached a projection yet, and refusing
    on that absence would be a false ``foreign_job``.
    """
    if not job_id:
        return None
    for entry in daemon.table.entries.values():
        projection = entry.projection
        if projection is None:
            continue
        for row in projection.subagents:
            if row.job_id == job_id:
                return entry.record.session_id
    return None


def _entry_for_session(daemon: "MobileDaemon", session_id: str) -> SessionEntry | None:
    """Select the newest live generation without exposing its pid publicly."""
    candidates = [
        entry
        for entry in daemon.table.entries.values()
        if entry.record.session_id == session_id and not entry.ended
    ]
    return max(candidates, key=lambda entry: entry.record.heartbeat_at, default=None)


#: How many rows ``GET /api/skills`` will ever return. A phone picker filters a
#: list; it does not scroll a library, so the bound is well past any catalogue
#: a person writes and far short of a frame worth refusing.
_SKILL_ROWS_MAX = 500

#: The description's wire length (SKM-D3). A SKILL.md description is the routing
#: signal (one line by convention); a row's second line on a phone is the whole
#: use for it, so this is a display prefix and not a truncation of record.
_SKILL_DESCRIPTION_CHARS = 160


def _skill_cwd(daemon: "MobileDaemon", session_id: str) -> Path:
    """The directory a session's skills are discovered from.

    THE SESSION'S DIRECTORY, NOT THE RELAY'S. A relay may serve several sessions
    started in different checkouts, and ``$name`` must resolve against the tree
    the conversation is working in — the same answer the TUI gets from its own
    process cwd because there the two are one process.

    Three sources, in this order, and each one is a different kind of fact:

    1. ``entry.record.cwd`` — the live runtime's cwd, copied into the record
       from the handle's projection seed by the 15-second republish, so a
       session that MOVED is followed once its runtime restarts there (a bound
       ``/move`` retires the runtime and publishes a successor's record). This
       is the answer while the session is live.
    2. ``session_files.service.session_cwd`` — the durable record, for a session
       whose runtime has exited (``desktop.json`` at create, else the code-request
       ledger). Without it a cold phone would discover the RELAY's skills.
    3. ``Path.home()`` — the honest fallback. A silent relay-cwd here would make
       the catalogue depend on where ``lop mobile serve`` was started.
    """
    entry = _entry_for_session(daemon, session_id)
    if entry is not None:
        recorded = str(getattr(entry.record, "cwd", "") or "")
        if recorded:
            return Path(recorded)
    directory = _durable_user_session_dir(session_id)
    if directory is not None:
        from local_operator.paths import config_dir
        from local_operator.session_files.service import session_cwd as durable_cwd

        try:
            stored = durable_cwd(config_dir(), session_id, directory)
        except Exception:  # noqa: BLE001 — an unknown cwd costs the home fallback
            stored = ""
        if stored:
            return Path(stored)
    return Path.home()


def _session_skill_roots(daemon: "MobileDaemon", session_id: str) -> list[Path]:
    """The discovery roots this session's ``$name`` vocabulary is read from.

    ``default_skill_roots`` walks UP from the session cwd and appends the home,
    ecosystem and packaged roots, so the relay sees exactly the set the TUI
    would from that directory — including the packaged catalogue every build
    ships. One helper rather than a cwd passed around: the catalogue route and
    the expansion must answer the same question, and two call sites computing
    roots is how a skill appears in the picker and does not fire.
    """
    from local_operator.skills.api import default_skill_roots

    return default_skill_roots(_skill_cwd(daemon, session_id))


def _session_skills(daemon: "MobileDaemon", session_id: str) -> dict[str, Skill]:
    """Discovered skills by name for this session, shadows already resolved.

    ``config_dir`` is passed so a managed skills root is marked as such, exactly
    as the TUI passes its own; ``discover_skills`` already applies the
    earlier-root-wins rule this dict relies on.
    """
    from local_operator.paths import config_dir
    from local_operator.skills.discovery import discover_skills

    skills, _warnings = discover_skills(
        _session_skill_roots(daemon, session_id), config_dir=config_dir()
    )
    return {skill.name: skill for skill in skills}


def _skill_rows(daemon: "MobileDaemon", session_id: str) -> list[dict[str, Any]]:
    """The phone's catalogue rows: name, a display prefix, and the hidden bit.

    Sorted by name so two reads of an unchanged tree produce the same bytes (a
    picker that reorders under the operator's finger is a different bug class
    from a wrong list), and capped at ``_SKILL_ROWS_MAX`` so a pathological tree
    cannot make this answer unbounded.
    """
    skills = _session_skills(daemon, session_id)
    rows = [
        {
            "name": skill.name,
            "description": skill.description[:_SKILL_DESCRIPTION_CHARS],
            "hidden": bool(skill.hide),
        }
        for skill in sorted(skills.values(), key=lambda item: item.name)
    ]
    return rows[:_SKILL_ROWS_MAX]


def _expand_session_skills(
    daemon: "MobileDaemon", session_id: str, text: str
) -> ExpandedInvocation:
    """Expand ``$name`` mentions against THIS session's vocabulary.

    Synchronous on purpose: it walks the filesystem (discovery plus one read per
    attached body), so the route runs it through ``asyncio.to_thread`` and never
    stalls an SSE stream for a submit.
    """
    from local_operator.skills.invoke import expand_invocation
    from local_operator.skills.protocol import resolve_skill_url

    skills = _session_skills(daemon, session_id)
    if not skills:
        return ExpandedInvocation(text=text)
    return expand_invocation(
        text, skills, lambda name: resolve_skill_url(f"skill://{name}", skills)
    )


def _session_folder_exists(session_id: str) -> bool:
    """Whether ``session_id`` has a folder under ``sessions/`` -- the pin reader's
    own keep rule (``sidebar_pins.read_pins`` prunes every id without one).

    Called after the route has already resolved the id to a known conversation,
    and name-checked again anyway so the join can never leave ``sessions/``.
    """
    from local_operator.paths import config_dir

    if session_id in ("", ".", "..") or Path(session_id).name != session_id:
        return False
    return (config_dir() / "sessions" / session_id).is_dir()


def _notification_row_session_id(row: Any) -> str:
    """The conversation a notification row belongs to, or "" when it names none.

    THE ROW CARRIES ITS CONVERSATION AS A NESTED OBJECT — the desktop answer's
    shape (`{"session": {"id": ..., "title": ...}}`) — so a top-level
    `session_id` read yields "" and silently marks every item unsendable. That
    mistake was paid for once on the ASKS wire and again on this route's DETAIL
    handler (QA Q4 on #2968): the list row said `durable: True` for a session
    while the same item's detail said `false`, so a client that honours those
    flags (the phone's "Open conversation") disabled it on every item.

    ONE FUNCTION, BOTH ROUTES: two spellings of this lookup is how the list and
    the detail came to disagree. The fallback to a top-level `session_id` is for
    an older writer's row, never the primary read.
    """
    if not isinstance(row, dict):
        return ""
    facts = row.get("session")
    if isinstance(facts, dict) and facts.get("id"):
        return str(facts.get("id") or "")
    return str(row.get("session_id") or "")


def _temporary_refusal(code: str, session_id: str, **extra: Any) -> "JSONResponse":
    """A temporary-chat refusal in the relay's ``{"error", "code"}`` shape.

    The sentence is the desktop plane's catalogued one
    (``server.utils.desktop_sessions.TemporaryRefusal``), so the phone and the
    desktop say the same thing in the operator's language.
    """
    from starlette.responses import JSONResponse

    from local_operator.server.utils.desktop_sessions import TemporaryRefusal

    refusal = TemporaryRefusal(code, session_id, **extra)
    # The relay's config-resolved language, like its other refusals: not the
    # process's active locale, which ambient TUI state can move.
    body = refusal.envelope(locale=resolve_language())
    return JSONResponse({"error": body.get("text") or code, **body}, status_code=refusal.status)


#: The phone home list's durable window: the ORDINARY conversations it shows.
DURABLE_WINDOW_ROWS = 100


def _durable_window_rows(directory: Path) -> list[Any]:
    """The newest :data:`DURABLE_WINDOW_ROWS` ordinary rows, plus the temporary ones among them.

    Temporary rows ride ON TOP of the window rather than inside it (review
    R1-m2): counted inside, every temporary chat pushed the oldest ordinary
    chat off the home list, including for a client that never asked for
    temporary rows. The scan is newest-first with temporary rows interleaved,
    so the limit grows by the temporary rows it met until the ordinary count
    is whole or the store runs out. Temporary chats are few and short-lived,
    so this is one scan in practice; the loop is bounded regardless.
    """
    from local_operator.resume import recent_session_rows

    limit = DURABLE_WINDOW_ROWS
    rows: list[Any] = []
    for _attempt in range(4):
        rows = recent_session_rows(directory, limit, strict=True, include_temporary=True)
        ordinary = sum(1 for row in rows if not row.temporary)
        if ordinary >= DURABLE_WINDOW_ROWS or len(rows) < limit:
            break
        limit += DURABLE_WINDOW_ROWS - ordinary
    return rows


def _mark_refusal_status(code: str) -> int:
    """A start's mark refusal: 500 when the write failed, 409 when admission said no."""
    return 500 if code == "temporary_mark_failed" else 409


def _temporary_deleted_response(session_id: str) -> "JSONResponse | None":
    """404 ``session_temporary_deleted`` (with ``deleted_at``) for a deleted temporary chat."""
    from local_operator.paths import config_dir
    from local_operator.session.temporary import CODE_DELETED, deleted_at

    stamp = deleted_at(config_dir(), session_id)
    if stamp is None:
        return None
    return _temporary_refusal(CODE_DELETED, session_id, deleted_at=stamp)


def _durable_user_session_dir(session_id: str, *, root: Path | None = None) -> Path | None:
    """Return a strictly addressed durable user conversation, if it exists.

    Mobile routes are public identifiers, not filesystem paths. Checking the
    name before joining prevents traversal and checking the origin marker keeps
    subagent/scheduled transcripts out of the human conversation surface.
    """
    from local_operator.paths import config_dir
    from local_operator.resume import is_user_session

    if session_id in ("", ".", "..") or Path(session_id).name != session_id:
        return None
    directory = (root if root is not None else config_dir()) / "sessions" / session_id
    from local_operator.session import compression

    # Both forms: judging only the plain name hid every compressed session from
    # the phone's session list, because its journal is an archive on disk.
    if not compression.has_transcript(directory) or not is_user_session(directory):
        return None
    return directory


@dataclass(frozen=True)
class _DurableIdentity:
    """Model, effort and working directory of a conversation, read from disk.

    WHY THIS EXISTS: the phone's list row and session detail named a session's
    model, effort and directory only while a runtime was ATTACHED — the values
    came from the live projection (``entry.projection``) or the discovery record,
    both of which die with the process. Every ended conversation, and every one
    the daemon has not seen live since it booted, therefore rendered ``n/a`` for
    all three, although the facts were already durable:

    * model + effort — the journal's ``selected_model`` row
      (``session.model_selection``). The owner writes it at birth with the level
      in force (the chosen one, else the spec's resolved level, which is where a
      configured ``model_effort`` default and a phone Start's ``effort`` land) and
      again on every ``/model``/``/effort``, so the newest row IS the effective
      selection. ``read_model_selection`` is the shared resolver the cold desktop
      open and ``/resume`` already use, memoised per journal stat.
    * cwd — the ladder the desktop's own cold open (``DesktopSessions._locate``)
      climbs: the ``desktop.json`` marker a created session carries, then the
      newest frontend checkpoint's ``state.cwd`` (absence proven by a byte scan
      first, so a legacy journal is not JSON-walked end to end), then the wake
      index's ``cwd``. Unknown stays ``""``: the row renders a cwd as the
      conversation's identity, so a guess (the store root, ``~``) would read as a
      recorded fact.

    Values match the live fields' vocabulary: ``selector`` is the selection's
    ``provider/model_id`` (what fills ``model_label`` and ``model_selector``) like
    ``_effective_label``, ``effort`` is a rung from the
    model's ladder (``/api/models`` ``efforts``) or ``None`` when the row carries
    none — never ``""`` invented for "unknown".
    """

    selector: str = ""
    cwd: str = ""
    effort: str | None = None


#: ``_durable_identity`` answers keyed on the journal's stat, so the 1 s listing
#: refresh pays one stat per durable row once a session's journal stops moving.
#: Bounded like the selection memo it sits on; an evicted row is recomputed.
_IDENTITY_MEMO: (
    "collections.OrderedDict[str, tuple[tuple[int, int, int, int], _DurableIdentity]]"
) = collections.OrderedDict()
_IDENTITY_MEMO_MAX = 512
_IDENTITY_MEMO_GUARD = threading.Lock()


def _durable_identity(directory: Path) -> _DurableIdentity:
    """:class:`_DurableIdentity` for the session stored at ``directory``.

    Blocking (stats and, on a miss, reads the journal): call it off the event
    loop. Best effort by contract — a store this cannot read costs the row its
    model/cwd/effort, never the listing or the projection it decorates.

    The memo key is the JOURNAL's stat only. The marker and wake index can in
    principle change without a journal append, but both are written alongside
    owner activity that appends to the journal, and a stale cwd on a cold row
    is cosmetic; keying on three files would triple the per-row stats.

    THE KEY IS THE PHYSICAL SOURCE'S STAT (``transcript_source``: the plain
    journal, else the ARCHIVE), checked before anything is decompressed (agent
    review round 1, M1). Keying on ``transcript_for_read``'s answer instead
    stat'd the decompressed CACHE copy: every hit still opened the decoder, and
    with more than ``CACHE_MAX_ENTRIES`` (64) compressed sessions among the
    listing's 100 rows the 1 s refresh evicted and re-materialised copies with
    fresh inodes, so every row missed and decompressed again on every refresh.
    An archive does not change once written, so it is now read at most once per
    daemon lifetime and costs one stat per refresh after that.

    NEVER RE-INFLATES (M2): every journal read below is ``read_only``. When an
    archive's cache copy cannot be made (low disk, unwritable cache) the journal
    facts are skipped — the row keeps the marker/wake-index cwd — and the answer
    is not memoised, so the model appears once space frees up. The fallback the
    non-read-only resolver takes there, ``restore_for_write``, would publish the
    plain journal back into every listed session for good, without the writer
    lock, on exactly the low-disk device compression exists for.
    """
    from local_operator.session import compression

    stat_key: tuple[int, int, int, int] | None = None
    source, codec = compression.transcript_source(directory)
    try:
        info = source.stat()
    except OSError:
        info = None
    if info is not None:
        stat_key = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    key = str(directory)
    if stat_key is not None:
        with _IDENTITY_MEMO_GUARD:
            cached = _IDENTITY_MEMO.get(key)
            if cached is not None and cached[0] == stat_key:
                _IDENTITY_MEMO.move_to_end(key)
                return cached[1]
    journal_readable = True
    if codec is not None:
        # Materialise the cache copy READ-ONLY once, up front: the typed error
        # here is the "cannot be made" signal, and the reads below then hit the
        # valid copy instead of each attempting (and failing) their own.
        try:
            cached = compression.transcript_for_read(directory, read_only=True)
            journal_readable = cached is not None
        except (OSError, compression.ArchiveError):
            journal_readable = False
    try:
        identity = _read_durable_identity(directory, journal_readable=journal_readable)
    except Exception as exc:  # noqa: BLE001 — a decoration, never a listing failure
        logger.debug("mobile: no durable identity for %s: %s", directory.name, exc)
        return _DurableIdentity()
    if stat_key is not None and journal_readable:
        with _IDENTITY_MEMO_GUARD:
            _IDENTITY_MEMO[key] = (stat_key, identity)
            _IDENTITY_MEMO.move_to_end(key)
            while len(_IDENTITY_MEMO) > _IDENTITY_MEMO_MAX:
                _IDENTITY_MEMO.popitem(last=False)
    return identity


def _read_durable_identity(directory: Path, *, journal_readable: bool = True) -> _DurableIdentity:
    """The uncached read behind :func:`_durable_identity` (see its docstring).

    ``journal_readable=False`` skips both journal reads (selection and the
    checkpoint cwd) and answers from the marker and wake index alone.
    """
    from local_operator.paths import config_dir
    from local_operator.session.frontend_state import FRONTEND_CHECKPOINT_CUSTOM_TYPE
    from local_operator.session.model_selection import read_model_selection
    from local_operator.session.retention import DESKTOP_MARKER_NAME
    from local_operator.session.transcript import (
        custom_type_proven_absent,
        read_latest_custom,
    )
    from local_operator.wakes import store as wake_store

    selection = read_model_selection(directory, read_only=True) if journal_readable else None
    selector = selection.selector if selection is not None and selection.model_id else ""
    effort = (selection.effort or None) if selection is not None else None

    cwd = ""
    try:
        marker = json.loads((directory / DESKTOP_MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        marker = None
    if isinstance(marker, dict) and isinstance(marker.get("cwd"), str):
        cwd = marker["cwd"]
    if (
        not cwd
        and journal_readable
        and not custom_type_proven_absent(directory, FRONTEND_CHECKPOINT_CUSTOM_TYPE)
    ):
        checkpoint = (
            read_latest_custom(directory, FRONTEND_CHECKPOINT_CUSTOM_TYPE, read_only=True) or {}
        )
        state = checkpoint.get("state")
        if isinstance(state, dict) and isinstance(state.get("cwd"), str):
            cwd = state["cwd"]
    if not cwd:
        entry = wake_store.read_entry(config_dir(), directory.name) or {}
        if isinstance(entry.get("cwd"), str):
            cwd = entry["cwd"]
    return _DurableIdentity(selector=selector, cwd=cwd, effort=effort)


def _buys_last_user(entry: SessionEntry) -> bool:
    """Whether this live entry's row pays a ``last_user_at`` transcript read.

    RUNNING ROWS ONLY, mirroring the two sibling listings
    (``server/utils/desktop_sessions.py``: ``entry.running``;
    ``network/relay.py``: busy, wedged or a pending gate): the value orders the
    Running section and nothing else, and a cold read can walk up to
    ``last_user.COLD_SCAN_CAP_BYTES`` of transcript, so paying it for every
    idle resident runtime would buy a number no reader consumes. "Running" here
    is what the phone itself can see: the record says busy or holds a gate, or
    the live projection is streaming or waiting on an approval. An ended entry
    never pays -- its row is not live.
    """
    if entry.ended:
        return False
    record = entry.record
    if record.busy or record.pending:
        return True
    projection = entry.projection
    return bool(projection and (projection.streaming or projection.pending))


def _read_last_user_times(session_ids: list[str]) -> dict[str, float]:
    """``{session_id: last_user_at}`` for ``session_ids``; unknowns are omitted.

    Blocking (a memoised transcript tail read per id), so the listing build
    calls it through ``asyncio.to_thread``. ``last_user_at`` never raises and
    answers ``None`` for a transcript with no user message, which the row then
    reports as ``None`` by absence from this map.
    """
    from local_operator.paths import config_dir
    from local_operator.session.last_user import last_user_at

    root = config_dir() / "sessions"
    out: dict[str, float] = {}
    for session_id in dict.fromkeys(session_ids):
        value = last_user_at(root / session_id)
        if value is not None:
            out[session_id] = value
    return out


def _live_generation_is_user_facing(session_id: str) -> bool:
    """Whether a LIVE session id names a conversation the user can be shown.

    THE SAME RULE THE DURABLE SCAN APPLIES, asked through the SAME function
    (``resume.is_user_session_origin``) -- and that sameness is the point
    (push/ack-sync S1 remediation, review round 1 MAJOR-1): a live runtime's
    record carries no origin, so its session directory's marker is the only
    truth, and while the two halves asked different questions the listing could
    PAINT a live entry the aggregate excluded (an ``agent-shell`` /
    ``agent-config`` runtime registers a mobile record like any other) -- or
    count a row the list did not paint. One predicate, called by both halves,
    is what makes the painted set and the counted set ONE set by construction.

    A DIRECTORY THAT IS GONE IS NOT A ROW: a conversation whose directory no
    longer exists is not offered (ADR §1.2's own exclusion), and its receipt is
    a receipt for something that no longer exists. A directory that exists but
    carries no READABLE marker is the user's own -- the fail-safe direction
    :func:`session_origin` documents -- so only a marker that was read and is
    not in ``USER_ORIGINS`` hides.
    """
    from local_operator.paths import config_dir
    from local_operator.resume import is_user_session_origin, session_origin

    directory = config_dir() / "sessions" / session_id
    if not directory.is_dir():
        return False
    return is_user_session_origin(session_origin(directory))


#: Children whose todo snapshot the cold durable projection reads, newest first
#: (see ``_durable_projection``). 96 covers every roster a person watches while
#: keeping the added cold CPU under ~100 ms on the 255-child real rosters that
#: measured a 2-3x projection regression without it.
_COLD_TODO_CHILD_LIMIT = 96


def _durable_projection(
    session_id: str, *, lapsed_visible_ms: int | None = None, root: Path | None = None
) -> SessionProjection | None:
    """Fold a user conversation and its routable child lineage from disk.

    Reads through the daemon's incremental fold cache (:mod:`.durable`): the
    first open of a session pays one full fold, every later open reads only
    the bytes appended since. The projection object itself is rebuilt on
    every call (callers mutate and fence it), so what is cached is the fold,
    not the projection.

    THE OPEN-FRAME SEAM (first-paint lanes T2/T3). This function is where the
    phone's first frame is assembled: the fold's replay, then
    ``ProjectionFold.fold_history``, then ``_cap_tail``. The desktop's
    ``open_frame: 1`` page builder (``docs/DESKTOP_API.md``,
    ``local_operator/session/open_frame.py``; docs-only at the time of
    writing) serves the same question — the rows a surface paints, with the
    turn facts and the bookkeeping stripped — so the day it lands, THIS is the
    call to replace: the run facts would come from the server instead of being
    re-derived here, and the phone would negotiate on the ``open_frame`` key
    the relay already lifts from ``server/features.py``. Nothing here depends
    on that landing: the fold's own boundary (``DurableFoldState.keep_start_id``)
    is the anchor a bounded-suffix fold needs, so lane T3 can bound this read
    without touching the shape above it.
    """
    from local_operator.mobile.projection import (
        SUBAGENT_ERROR_CHARS,
        SUBAGENT_OUTCOME_CHARS,
        SUBAGENT_PROMPT_PREVIEW_CHARS,
        ProjectionFold,
        _compact,
        _compact_multiline,
    )
    from local_operator.resume import stored_session_title
    from local_operator.session import compression
    from local_operator.session.attention import AttentionStore
    from local_operator.tools.builtin import todo_snapshot

    directory = _durable_user_session_dir(session_id, root=root)
    if directory is None:
        return None
    try:
        state = _durable_fold_cache().load(directory)
    except compression.ArchiveError as exc:
        # KEPT BEST EFFORT, BUT NO LONGER SILENT (review round 3, m-3). A transcript
        # this build cannot decode answers no projection — the daemon must not take a
        # 500 for one damaged archive — and the WARNING names the session and the
        # archive+codec the typed error carries, so the blank frame has a trace. The
        # history route reports the same condition to the surface as ``unavailable``;
        # see ``_history_page``.
        logger.warning(
            "mobile: no projection for %s, its transcript could not be decoded: %s",
            session_id,
            exc,
        )
        return None
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001 — an odd transcript yields no projection, not a 500
        _log_import_failure(
            exc, "local_operator.mobile.durable", where=f"durable fold for {session_id}"
        )
        return None
    projection = SessionProjection(
        session_id=session_id,
        pid=0,
        kind="daemon",
        conversation_name=stored_session_title(directory),
        attention=AttentionStore(root / "attention.db" if root is not None else None).state(
            f"session/{session_id}"
        ),
    )
    # Model/effort/cwd from the journal, so a session with no attached runtime
    # opens with the same identity its list row shows instead of ``n/a``. A live
    # payload, when one lands, replaces these with the runtime's own values.
    identity = _durable_identity(directory)
    projection.cwd = identity.cwd
    projection.model_label = identity.selector
    projection.model_selector = identity.selector
    projection.effort = identity.effort or ""
    from local_operator.cross_session import cross_session_hidden

    fold = ProjectionFold(projection)
    hide_cross = cross_session_hidden()
    cache_key = (state.fingerprint, hide_cross)
    # Reuse the cached capped fold output when the transcript fingerprint and
    # display visibility flag have not moved. On a cold fold whose ``state.render``
    # matches a plain ``fold_messages_to_entries(history)`` (no peer cycles or
    # >8 KiB tool-output truncation), cap ``state.render`` directly instead of
    # running a second full fold pass.
    with state.lock:
        if state.capped_key == cache_key and state.capped_transcript is not None:
            projection.transcript = list(state.capped_transcript)
            projection.transcript_has_older = state.capped_has_older
            projection.transcript_head_pinned = state.capped_head_pinned
            projection.transcript_opener_absent = state.capped_opener_absent
            projection.version = 1
        elif state.render_matches_plain_fold and state.render_hide_cross == hide_cross:
            projection.transcript_opener_absent = False
            projection.transcript_has_older = False
            projection.transcript = fold._cap_tail(list(state.render))
            fold._bump()
            state.capped_key = cache_key
            state.capped_transcript = list(projection.transcript)
            state.capped_has_older = projection.transcript_has_older
            state.capped_head_pinned = projection.transcript_head_pinned
            state.capped_opener_absent = projection.transcript_opener_absent
        else:
            # fold_history reads messages without mutating them, so the cached list
            # can be shared; the fold builds its own TranscriptEntry rows.
            fold.fold_history(
                state.history,
                invocation_start_message_ids=state.invocation_start_ids,
            )
            state.capped_key = cache_key
            state.capped_transcript = list(projection.transcript)
            state.capped_has_older = projection.transcript_has_older
            state.capped_head_pinned = projection.transcript_head_pinned
            state.capped_opener_absent = projection.transcript_opener_absent
    _mark_local_fork_point(directory, projection.transcript)
    #: Turn supplements (memo §3.1 row 18): the durable rows are CUSTOM entries,
    #: which fold_history (messages only) never sees, so the sibling map is
    #: copied from the durable fold's own per-anchor collection. Old app builds
    #: ignore the key; new ones render the settled blocks on a cold open.
    projection.supplements = {anchor: dict(row) for anchor, row in state.supplements.items()}

    # The persisted roster is the restart-safe ownership record for child
    # routes. Rebuilding from it keeps old session projections useful without
    # retaining every child's unbounded transcript in daemon memory forever.
    # Child disk ``todo_snapshot`` reads are now lazy inside ``api_subagent_detail``
    # (``capture_subagent_details`` already strips ``summary_row.todos = []`` from
    # the aggregate projection), eliminating up to 96 cold disk reads AND removing
    # the silent ``_COLD_TODO_CHILD_LIMIT`` truncation.
    with state.lock:
        if state.roster_fingerprint == state.fingerprint and state.roster_rows is not None:
            cached_roster = state.roster_rows
        else:
            snapshot = state.latest_customs.get("subagent_roster") or {}
            jobs = {str(row.get("id") or ""): row for row in snapshot.get("jobs") or []}
            records = [row for row in snapshot.get("records") or [] if row.get("job_id")]
            by_parent: dict[str | None, list[str]] = {}
            for record in records:
                parent = str(record["parent_job_id"]) if record.get("parent_job_id") else None
                by_parent.setdefault(parent, []).append(str(record["job_id"]))
            record_by_id = {str(item["job_id"]): item for item in records}
            built_rows: list[SubagentRow] = []
            for record in records:
                job_id = str(record["job_id"])
                job = jobs.get(job_id, {})
                raw_dir = record.get("session_dir")
                child_dir = Path(str(raw_dir)) if raw_dir else None
                status = str(record.get("outcome") or job.get("status") or "cancelled")
                if status in ("queued", "starting", "running"):
                    status = "cancelled"
                elif status in ("paused", "pausing") or record.get("paused"):
                    status = "parked"
                elif status in ("interrupted", "gone"):
                    status = "cancelled"
                parent_id = str(record["parent_job_id"]) if record.get("parent_job_id") else None
                peers = [item for item in by_parent.get(parent_id, []) if item != job_id]
                ancestors: list[str] = []
                ancestor_ids: list[str] = []
                cursor = parent_id
                while cursor and cursor in record_by_id:
                    ancestor = record_by_id[cursor]
                    ancestor_ids.insert(0, cursor)
                    ancestors.insert(0, str(ancestor.get("label") or cursor))
                    cursor = (
                        str(ancestor["parent_job_id"]) if ancestor.get("parent_job_id") else None
                    )
                built_rows.append(
                    SubagentRow(
                        job_id=job_id,
                        label=str(record.get("label") or job_id),
                        agent=str(record.get("agent_role") or job.get("agent_role") or "task"),
                        status=status,  # type: ignore[arg-type] -- normalized persisted literals
                        model_label=str(job.get("model_label") or ""),
                        result_text=_compact_multiline(
                            str(record.get("result_text") or ""), SUBAGENT_OUTCOME_CHARS
                        ),
                        error_text=_compact_multiline(
                            str(record.get("error_text") or job.get("error_text") or ""),
                            SUBAGENT_ERROR_CHARS,
                        ),
                        parent_job_id=parent_id,
                        session_id=child_dir.name if child_dir else None,
                        prompt=_compact(
                            str(record.get("prompt") or ""), SUBAGENT_PROMPT_PREVIEW_CHARS
                        ),
                        launch_message_id=str(record.get("launch_message_id") or ""),
                        effort=str(record.get("effort") or job.get("effort") or ""),
                        ancestors=ancestors,
                        ancestor_ids=ancestor_ids,
                        child_ids=list(by_parent.get(job_id, [])),
                        peer_ids=peers,
                        transcript=[],
                        todos=[],
                    )
                )
            state.roster_fingerprint = state.fingerprint
            state.roster_rows = built_rows
            cached_roster = built_rows
    for base_row in cached_roster:
        row = copy.copy(base_row)
        raw_todos = todo_snapshot(row.session_id) if row.session_id else []
        if raw_todos:
            row.todos = fold._todo_phases(raw_todos)
        projection.subagents.append(row)
    # A STOPPED CONVERSATION'S ASKS, from the index that outlives its runtime.
    # The phone's asks sheet lists only the conversation it was opened from, so
    # this screen is the one place a stopped conversation's asks can appear —
    # and with no runtime folding them, the derived index (``asks/store``) is the
    # only source. Apply the live conversation filter before counting or capping
    # so Requests inbox rows do not reappear when the runtime stops. The tally
    # spans all visible rows, not just the prefix (``ProjectionFold.set_asks``).
    # No index entry at all leaves BOTH fields absent: ``asks_open: 0`` would
    # claim a live, empty queue, which a stopped conversation does not have. An
    # entry whose rows are all hidden is the other case, handled below.
    #
    # ``asks.lapsed_visible_for`` applies here too (decision D8): a stopped
    # conversation's lapsed ask leaves its screen when the window says so. Read
    # off the process watcher's snapshot when the caller did not pass it —
    # ``service.amain`` starts that watcher at boot, so it follows another
    # process's write within one poll — and never polled from here, because
    # this runs in a worker thread and a poll fans out to loop-thread listeners.
    from local_operator.asks import store as ask_store
    from local_operator.asks.policy import PROJECTION_CAP
    from local_operator.asks.visibility import lapsed_visible_ms as _lapsed_visible_ms
    from local_operator.paths import config_dir

    read_root = root if root is not None else config_dir()
    window = lapsed_visible_ms if lapsed_visible_ms is not None else _lapsed_visible_ms(read_root)
    ask_rows = ask_store.session_asks(
        read_root, session_id, lapsed_visible_ms=window, conversation_only=True
    )
    if ask_rows:
        outstanding = sum(1 for row in ask_rows if ask_store.is_outstanding(row.get("status")))
        fold.set_asks(ask_rows[:PROJECTION_CAP], outstanding)
        # Stopped is not a reason a signature would not count: asking for the challenge
        # wakes the conversation first (``MobileDaemon.wake_for_ask_answer``).
        projection.ask_proof = _ask_proof_here()
    elif ask_store.read_entry(read_root, session_id) is not None:
        # AN ENTRY WHOSE ROWS ARE ALL HIDDEN still installs its (empty) fold.
        # Skipping ``set_asks`` here left this frame one version BELOW the frame
        # a viewed screen retained when it still had rows, and
        # ``capture_subagent_details`` re-served that retained frame as the
        # newer one — so a window that hid every row never reached a screen the
        # phone had already opened (QA round 1, Q1). Rows ``[]`` and a 0 tally
        # say "nothing left to show here"; with no entry at all both fields stay
        # absent, as before.
        fold.set_asks([], 0)
    projection.ended = False
    projection.degraded = False
    return projection


# ---------------------------------------------------------------------------
# Session runtime connections
# ---------------------------------------------------------------------------


#: How long the daemon accumulates unreadable-control-frame reports before it
#: emits one aggregated line.
OVERSIZED_CONTROL_WINDOW_S = 30.0


class _OversizedControlFrames:
    """Report the RATE of unreadable control frames, not each frame.

    Every one of these costs a session its live projection — a skipped frame
    leaves ``entry.projection`` stale, so the phone falls back to the durable
    disk fold and stops updating live — which makes the rate the signal worth an
    operator's attention. One line per frame is not a stronger signal, it is a
    buried one: measured on the operator's machine, 6,104,351 of these records
    were 78% of a 420 MB log file, and the other records in that file (the
    schedule, the MCP client, a stalled runtime) could not be read past them.

    The first sighting is always reported on its own, so a one-off is never lost;
    after that a run collapses into one line per window carrying the window count
    and a monotonic total.

    A flood that stops mid-window states neither figure by itself: the counts sit
    in memory until that pid queues another frame. That is the trade this makes,
    and it is worth naming rather than papering over — the stopped flood has
    already been seen once (its first sighting is unconditional) and its
    unreported residue is bounded by a single window, while the behaviour it
    replaces buried the file 6,104,351 times over. Flushing a stopped window would
    need a timer task inside the daemon, which is more machinery than the
    diagnostic is worth.
    """

    #: Ceiling on tracked pids. A long-lived daemon sees one entry per session it
    #: has ever dialled — ~32 MB at 100k pids — so the oldest is forgotten rather
    #: than kept forever. It is dropped by insertion order: the pid that has been
    #: known longest is the least likely to still be speaking, and a pid that
    #: speaks again is re-counted from its next first sighting.
    MAX_TRACKED_PIDS = 1024

    def __init__(self) -> None:
        self._windows: dict[int | None, tuple[float, int]] = {}
        self._totals: dict[int | None, int] = {}

    def note(self, pid: int | None) -> None:
        now = time.monotonic()
        started, count = self._windows.get(pid, (now, 0))
        total = self._totals.get(pid, 0) + 1
        self._totals[pid] = total
        if total == 1:
            self._windows[pid] = (now, 0)
            logger.warning(
                "mobile daemon: first oversized control frame from pid %s; each skipped "
                "frame leaves that session's projection stale",
                pid,
            )
            self._forget_oldest()
            return
        if now - started < OVERSIZED_CONTROL_WINDOW_S:
            self._windows[pid] = (started, count + 1)
            return
        self._windows[pid] = (now, 0)
        logger.warning(
            "mobile daemon: %d oversized control frame%s from pid %s over %.0fs "
            "(%d this process); each skipped frame leaves that session's projection stale",
            count + 1,
            "" if count + 1 == 1 else "s",
            pid,
            now - started,
            total,
        )

    def _forget_oldest(self) -> None:
        """Keep the tracked-pid map bounded when a daemon has seen many sessions."""
        while len(self._totals) > self.MAX_TRACKED_PIDS:
            oldest = next(iter(self._totals))
            self._totals.pop(oldest, None)
            self._windows.pop(oldest, None)


#: One instance per daemon process; the reader loop is single-threaded on one
#: event loop, so the counters need no lock.
_OVERSIZED_CONTROL_FRAMES = _OversizedControlFrames()


def _adopt_operator_handshake(entry: SessionEntry, frame: dict[str, Any]) -> None:
    """Verify the runtime's proof that it holds the capability this relay holds.

    The welcome is the only frame that carries it (see
    ``RuntimeServer._welcome_operator_proof``), and it is checked BEFORE any
    authority-increasing request is written for this connection. A record
    rewritten to point this dial at an impostor gets no proof, so nothing is
    presented to it — the harness/approval ``_proof`` rationale, applied to the
    relay's own socket rather than only to the attach client's.
    """
    # A REPAINT CARRIES NEITHER KEY; a handshake attempt carries at least one.
    # That, and not the salt's SHAPE, is what separates them — and the difference
    # is security-relevant rather than cosmetic: a frame with ``operator_salt``
    # present but unusable is exactly the impostor's answer to our nonce, and
    # treating it as a repaint would leave a previous handshake standing on a
    # connection that just failed one (agent review round 3, R3-3: the comment
    # claimed this while the guard checked ``is_wire_hex``).
    if "operator_salt" not in frame and "operator_proof" not in frame:
        # AN ORDINARY REPAINT, and it must leave this connection's authority
        # exactly as it is: only the WELCOME carries the handshake material
        # (``RuntimeServer._push_to``), while every projection push goes through
        # this loop. Clearing on each one destroyed the handshake 49-275 ms after
        # it was established, so the phone's next command was refused with the
        # authority copy — verified against a real socket, one ``_push()``
        # between the welcome and the request (agent review round 2 R2-2 = UX U6).
        return
    salt = frame.get("operator_salt")
    entry.operator_salt = ""
    entry.authority_bearing = False
    if entry.operator_cap is None or not entry.operator_nonce:
        return
    if is_wire_hex(salt) and handshake_proof_ok(
        supplied=frame.get("operator_proof"),
        held=entry.operator_cap,
        client_nonce=entry.operator_nonce,
        server_salt=str(salt),
    ):
        entry.operator_salt = str(salt)
        entry.authority_bearing = True


def _operator_request_proof(entry: SessionEntry, op: str, fields: dict[str, Any]) -> str | None:
    """This connection's proof for an authority-increasing frame, else ``None``.

    ``None`` covers every ordinary request — leaving the frame byte-identical to
    what an older runtime served — and every connection whose runtime never
    proved it holds the same capability.
    """
    # P6 §15.3/§C.3 + S-2a: the daemon is a COURIER for location proofs, never a
    # device signer. It attaches `operator_cap` here ONLY to authenticate its
    # courier transport identity (`relay_auth_device_id`, which `_forward_location_command`
    # and `api_location_provide_http` stamp ONLY after `_verify_location_key_sync`
    # verified `X-Lop-Device` + `X-Lop-Device-Key`). On the runtime, `operator_cap`
    # never sets `sig_verified` or `cert_device_id` — it proves custody of the
    # transport-verified `auth_device_id` and binds `conn.daemon_location_authority`
    # so a same-uid `control_key`-only socket (no `operator_cap`) cannot self-select
    # `client='daemon'` and forge or cancel a phone's prompt.
    if not entry.authority_bearing or entry.operator_cap is None:
        return None
    if frame_authority({"op": op, **fields}) != "authority-increasing":
        return None
    return request_proof(
        entry.operator_cap, client_nonce=entry.operator_nonce, server_salt=entry.operator_salt
    )


def _operator_handshake(entry: SessionEntry, op: str) -> str | None:
    """The handshake proof that lets a REPORT pick the true sentence.

    ``None`` on every ordinary op — leaving the frame byte-identical to what an
    older runtime served — and on every connection whose runtime never proved it
    holds the same capability. Only ``slash_result`` asks for it, because that is
    the op that builds a report whose wording depends on whether the READER may
    loosen (agent review round 3, R3-1 = UX U10).
    """
    if op != "slash_result" or not entry.authority_bearing or entry.operator_cap is None:
        return None
    return handshake_proof(
        entry.operator_cap, client_nonce=entry.operator_nonce, server_salt=entry.operator_salt
    )


def _optional_capabilities() -> dict[str, Any]:
    """Capabilities a build may or may not carry, keyed for the phone.

    ``library`` is the global asset catalog; ``librarian`` is the organizing
    agent that lives on top of it. Both are read from the installed tree rather
    than a constant so a packaged build without the module advertises nothing —
    the web's footer then hides the destination instead of rendering a screen
    whose every request would 404.
    """
    flags: dict[str, Any] = {}
    try:
        from local_operator.mobile.library import is_available, librarian_available

        if is_available():
            flags["library"] = 1
        if librarian_available():
            flags["librarian"] = 1
    except Exception:  # noqa: BLE001 - an absent module is "no capability"
        pass
    return flags


def _lapsed_window(config_dir: Path) -> int:
    """``asks.lapsed_visible_for``, polled once per request (the desktop route's rule).

    Reading it here, on the event loop, is the same choice the runtime-facing
    desktop route documents: the window is a config read plus an expiry, and the
    request that follows is the only consumer.
    """
    from local_operator.asks.visibility import lapsed_visible_ms

    return lapsed_visible_ms(config_dir, poll_now=True)


def _notifications_block(
    sessions: list[dict[str, Any]] | None = None, status_only: dict[str, _StatusAsks] | None = None
) -> dict[str, Any] | None:
    """The list payload's ``notifications`` block: the inbox badge, one read.

    A SIBLING of ``unread`` on the list payload, for that block's own reason: a
    missing key must read as "this relay has no inbox", never as a zero the
    phone could paint over a perfectly real badge. So a store that cannot be
    read answers ``None`` -- and the caller OMITS the key entirely (Q4-2).

    ``{}`` was the old answer and it was the wrong shape twice over: the frame
    says absent-means-unknown, and an empty object is a PRESENT block whose
    numbers happen to be missing -- a renderer walking the documented keys reads
    zero. Omitting the key leaves exactly one spelling of "cannot tell".

    The numbers are the desktop's own (``notifications.items.counts``), never
    recomputed here: ``waiting_unread_count`` is the ask half of the badge and
    ``waiting_count`` is every pending ask, and a second implementation of that
    split is a second thing that can disagree with the reel.
    """
    from local_operator.notifications import items as inbox
    from local_operator.paths import config_dir

    try:
        root = config_dir()
        unreadable: set[str] = set()
        asks = inbox.open_asks(root, unreadable=unreadable)
        block = dict(inbox.counts(root, asks=asks))
        if sessions is not None:
            # Enrich the frame's copies, not the cached list or badge aggregate.
            # A lost notification decoration cannot suppress a valid badge.
            try:
                counts, opened, notified, urgent = inbox.session_attention_with_urgent(root, asks)
                for row in sessions:
                    if row.get("locality") == "remote":
                        continue
                    sid = row["session_id"]
                    if sid in notified:
                        row["agent_unread_at_ms"] = notified[sid]
                    if sid in urgent:
                        row["agent_urgent_at_ms"] = urgent[sid]
                    if sid in unreadable:
                        continue
                    if status_only and sid in status_only and "asks_open" in row:
                        # The unwatched projection's tally and clock are frozen
                        # at its last full frame. The same index read that feeds
                        # the badge knows about arrivals, answers and deadlines.
                        row["asks_open"] = counts.get(sid, 0)
                        row.pop("ask_opened_at_ms", None)
                        status_only[sid].latest = (row["asks_open"], opened.get(sid, 0))
                    elif sid in counts and row.get("asks_open") is None:
                        # A cold conversation can still own a durable ask. Live
                        # counts (including zero) are authoritative when present.
                        row["asks_open"] = counts[sid]
                    if sid in opened and row.get("asks_open"):
                        row["ask_opened_at_ms"] = max(row.get("ask_opened_at_ms", 0), opened[sid])
            except Exception:  # noqa: BLE001 -- return the independent badge
                logger.debug("relay: sidebar attention unavailable", exc_info=True)
        return block
    except Exception:  # noqa: BLE001 -- absent means unknown, never zero
        logger.debug("relay: notifications block unavailable", exc_info=True)
        return None


def _notifications_frame(
    sessions: list[dict[str, Any]] | None = None, status_only: dict[str, _StatusAsks] | None = None
) -> dict[str, dict[str, Any]]:
    """The frame's inbox key, present only when the store could be read."""
    block = _notifications_block(sessions, status_only)
    return {} if block is None else {"notifications": block}


def _feature_flags() -> dict[str, Any]:
    """The lifted feature-flag dict for the mobile capabilities payload.

    The reader is cf9f's ``server/features.py``, imported lazily (the module is
    server-tier; the daemon must stay importable without it). ONLY ITS STATIC
    HALF IS MEMOISED -- every key there is a build fact -- while the live half
    is resolved on EVERY call. Memoising the merged map instead is what pinned
    ``remote_compute`` at the value it had on the first list request: a phone
    kept advertising the remote destination after the operator switched it off,
    and that switch is the consent gate for sending work off the device, so the
    stale direction is the dangerous one (``features.py`` promises withdrawal at
    the next negotiation).

    An absent module or symbol reads as an EMPTY dict -- deliberately, because
    the wire's contract for a missing feature is "this build does not have it",
    and a mobile-side literal restating a server key (``input_mode: 1``) would be
    a second spelling of a fact one hand owns. A failure in the live half fails
    CLOSED the same way: an unreadable reader advertises no live key rather than
    the last one it managed to read. QA asserts equality against the symbol,
    never a number.
    """
    global _FEATURE_FLAGS_MEMO
    if _FEATURE_FLAGS_MEMO is None:
        try:
            from local_operator.server.features import DESKTOP_ONLY_FEATURES
            from local_operator.server.features import static_feature_flags as reader

            # A key only the desktop routes serve must not be advertised by a
            # relay that would answer it with a legacy fallback.
            _FEATURE_FLAGS_MEMO = {
                key: value for key, value in reader().items() if key not in DESKTOP_ONLY_FEATURES
            }
        except Exception:  # noqa: BLE001 — an absent/unreadable reader is "no features"
            _FEATURE_FLAGS_MEMO = {}
    flags = dict(_FEATURE_FLAGS_MEMO)
    try:
        from local_operator.server.features import live_feature_flags

        flags.update(live_feature_flags())
    except Exception:  # noqa: BLE001 — fail closed: advertise no live key at all
        pass
    # `guard` is NOT in DESKTOP_ONLY_FEATURES (the relay now serves /api/guard*), but the key
    # is a promise that those routes exist, so it follows the mount rather than the build.
    if not _GUARD_TWIN_MOUNTED:
        flags.pop("guard", None)
    return flags


class _CapabilityCarrier(Protocol):
    """The one member the strip-gate reads off a record: its advertised list.

    A Protocol rather than ``SessionRecord`` so the gate's own tests can drive
    it with a two-line double — the same construction-free courtesy
    ``AttachClient``'s members extend to theirs — while the real call site
    (``entry.record``, always a ``SessionRecord``) still checks structurally.
    The function reads nothing else off the record, and this type says so.
    """

    capabilities: list[str]


def _prepare_continuation_frame(record: _CapabilityCarrier, frame: dict[str, Any]) -> None:
    """Apply the same capability gates at photo preflight and final socket write."""
    # Refuse, never strip: neither a caption alone nor an urgent steer is equivalent.
    if has_image_refs(frame.get("images")) and IMAGE_REFS_CAPABILITY not in record.capabilities:
        raise ImageRefsUnsupported()
    if (
        (delivery := frame.get("delivery"))
        and delivery != "steer"
        and BUSY_DELIVERY_CAPABILITY not in record.capabilities
    ):
        raise ValueError(BUSY_DELIVERY_UNSUPPORTED)
    # Unlike content and delivery, metadata is additive. Only the selected
    # owner can accept a viewer declaration on a negotiated connection.
    _strip_unsupported_annotation(record, frame)
    if frame.get("inline_ui") is not True or INLINE_UI_V1 not in record.capabilities:
        frame.pop("inline_ui", None)


def _strip_unsupported_annotation(record: _CapabilityCarrier, frame: dict[str, Any]) -> None:
    """Drop the input-mode annotation for an owner that cannot store it.

    THE RELAY'S HALF OF THE CARRIAGE GATE (mobile STT): the web always sends its
    provenance; the RELAY forwards it only if the owner's record advertised
    ``input-mode-v1``, and the attach client enforces the same rule on its own
    connections — the phone never gates, because it cannot see the record and
    gating on the HTTP ``features`` key is deliberately not the contract.

    Absence is the legacy reading: a stripped field lands exactly as today's
    messages always did, which is why the carriage needs no PROTOCOL_VERSION
    bump. An UNKNOWN capability fails closed (strip): an older runtime cannot
    honour the annotation, and neither can a tree that predates the constant.
    """
    if INPUT_MODE_CAPABILITY and INPUT_MODE_CAPABILITY in record.capabilities:
        return
    frame.pop("input_mode", None)
    frame.pop("input_path", None)


def _open_ask_time(projection: SessionProjection | None) -> int:
    """The newest open question may precede the next fleet-index write."""
    if not projection or not projection.asks_open:
        return 0
    return max((ask.created_at for ask in projection.asks or () if ask.status == "open"), default=0)


def _entry_list_sig(entry: SessionEntry) -> tuple[Any, ...]:
    """Compact signature of every field ``_merge_summaries`` reads from ``entry``.

    Used to gate ``notify_list_changed()`` on live projection repaints so pure
    token streaming (30 Hz text appends that move no list-visible field) never
    wakes list SSE subscribers or invalidates the merged summary cache.
    """
    p = entry.projection
    rec = entry.record
    counts = _advertisable_counts(entry)
    bg = tuple(sorted(_advertisable_background(entry).items()))
    work = (
        getattr(rec, "busy", False),
        getattr(rec, "pending", None),
        getattr(rec, "pending_queued", False),
    )
    if p is None:
        return (
            entry.ended,
            entry.degraded,
            rec.conversation_name,
            rec.cwd,
            rec.model_label,
            str(getattr(rec, "leaving", "") or ""),
            str(getattr(rec, "updating", "") or ""),
            counts,
            bg,
            work,
            None,
        )
    todos_open = sum(
        1 for phase in p.todos for todo in phase.items if todo.status in ("pending", "blocked")
    )
    return (
        entry.ended,
        entry.degraded,
        rec.conversation_name,
        rec.cwd,
        rec.model_label,
        str(getattr(rec, "leaving", "") or ""),
        str(getattr(rec, "updating", "") or ""),
        counts,
        bg,
        work,
        p.conversation_name,
        p.cwd,
        p.model_label,
        p.effort,
        bool(p.streaming),
        bool(p.pending),
        p.pending.kind if p.pending else "",
        p.pending_count,
        entry.status_asks is not None,
        p.asks_open,
        _open_ask_time(p),
        bool(p.asks),
        p.ended,
        p.degraded,
        p.heartbeat_stale,
        p.stop_reason,
        todos_open,
        tuple(sorted(p.attention.items())) if p.attention else (),
    )


async def _dial(daemon: "MobileDaemon", entry: SessionEntry) -> None:
    """Open (or re-open) the control socket to one registrant and pump its
    frames until the connection dies. One task per session."""
    from local_operator.mobile.projection import read_live_inline_ui

    record = entry.record
    inline_ui = INLINE_UI_V1 in record.capabilities
    try:
        # Match the registrant's 1 MB line limit. The default 64 KB
        # StreamReader cap is what made a transcript push raise
        # ValueError and leave the session stuck on "connecting…".
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", record.control_port, limit=1 << 20
        )
    except OSError:
        entry.degraded = True
        # Keep the payload a phone would be served honest too — see
        # ``_mirror_dial_health``.
        _mirror_dial_health(entry)
        entry.next_dial_at = time.monotonic() + REDIAL_BACKOFF_S
        return
    sock = writer.get_extra_info("socket")
    if sock is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    entry.ready.clear()
    entry.writer = writer
    entry.degraded = False
    try:
        # ``locality: remote`` is the truthful description of this connection.
        # The daemon dials over loopback, but it is a RELAY: the human driving
        # it is holding a phone, reaching this machine through the mobile
        # portal's tunnel. Operations that act on the user's physical
        # surroundings must not be run for it — an OAuth grant would open a
        # browser tab on this desktop, in front of nobody, and write a
        # credential the phone's owner cannot see or use.
        #
        # Loopback proves the CALLER is on this machine; it does not prove the
        # PERSON is (`ClientLocality`). The daemon is the one client today for
        # which those differ, and `mobile/types.py` already admits
        # ``slash_result``, so the phone can reach `/mcp reauth` through it.
        # THE RELAY'S HALF OF THE OPERATOR HANDSHAKE (issue #1310, UX round 1
        # U3). The relay is a console for the sessions IT started — the phone's
        # "new session" path spawns the runtime from this process — and a
        # follower for everyone else's. Resolving that here, per dial, is what
        # makes the surface table's "works iff the relay spawned that runtime"
        # true rather than aspirational: this frame carried no nonce before, so
        # NO phone command could ever loosen a gate its own relay owned.
        entry.operator_cap = operator_cap_for(record.pid)
        # STAGE D also resolves the DEVICE tier here: whether this relay has an
        # operator-signed certificate for the phone answering right now, and which
        # challenge the runtime minted for it. The capability above stays as it is
        # — it is still the no-prompt path for a relay that spawned the runtime —
        # and it is exactly the path that was always ``None`` on this surface
        # (`mobile/daemon.py` never passes `--operator-fd`), which is why the
        # phone could not loosen before revision 2.
        entry.operator_nonce = operator_nonce() if entry.operator_cap is not None else ""
        entry.operator_salt = ""
        entry.authority_bearing = False
        # ADR 0009: ``origin: "mobile"`` on every dial that carries the phone's
        # human input, so the runtime routes the completion of work started or
        # steered here back to the phone. The runtime reads it once at auth time
        # and never from a frame; the mesh relay never forwards it.
        auth: dict[str, Any] = {
            "key": record.control_key,
            "locality": "remote",
            "origin": "mobile",
            # Skip full 100-900 KB projection repaints while phone_watchers == 0;
            # the runtime sends lightweight ``status_meta`` frames on badge/turn
            # transitions and pushes a fresh projection on watch 0 -> 1.
            "watch_gated_projections": True,
        }
        if inline_ui:
            # This is a local viewer declaration, not phone/HTTP negotiation.
            auth["inline_ui"] = True
            if INLINE_UI_IMAGE_GRID_V1 in record.capabilities:
                # Ask the local owner for image_grid placements (with `span`) in
                # `op == "inline_ui"` frames. The runtime independently checks
                # INLINE_UI_IMAGE_GRID_V1 on the owner's record before honouring
                # this key, and phone HTTP subscribers are filtered per request.
                auth["inline_ui_image_grid"] = True
        if entry.operator_nonce:
            # A nonce, never the capability: see ``harness/approval._proof``.
            auth["operator_nonce"] = entry.operator_nonce
        # AND THE PAIRED-DEVICE DECLARATION (stage D). A certificate in this
        # machine's store says a phone is authorised to sign for the operator, so
        # the runtime can answer "this connection may loosen" before any frame
        # arrives — which is what decides whether `/approvals` offers the phone a
        # command it can carry out or sends it looking for a window it does not
        # have. A certificate is PUBLIC data; the private half never leaves the
        # phone, so declaring one here grants nothing and the runtime verifies it
        # under the anchored operator key regardless.
        #
        # Absent when nothing is paired, and an older runtime ignores the field
        # entirely, which is why no PROTOCOL_VERSION moves.
        device_certificate = daemon.operator_device_certificate()
        if device_certificate:
            auth["operator_device"] = device_certificate
        writer.write(json.dumps(auth).encode() + b"\n")
        await writer.drain()
        while True:
            try:
                line = await reader.readline()
            except ValueError:
                # A frame longer than the 1 MB stream limit is skipped, not a
                # reason to drop the session. ``StreamReader.readline`` already
                # DRAINS the oversized line on LimitOverrunError (it removes the
                # complete line through the separator, or clears the buffer when
                # no separator is in range) BEFORE raising — unlike
                # ``readuntil``, which would leave the bytes in place and make
                # this loop re-raise on the same data forever. So ``continue``
                # here degrades to "drop this one frame, keep the connection,
                # deliver the next" without any manual read-and-discard. The
                # real guard against ever reaching this path is keeping frames
                # small: subagent transcripts are no longer embedded in the
                # projection (see ``ProjectionFold.set_subagent_hydrated_details``
                # and ``_durable_projection``) and are fetched lazily instead. A
                # sustained flood of this warning means a producer regressed and
                # is pushing oversized frames again — every skipped frame leaves
                # ``entry.projection`` stale, so the phone falls back to the
                # durable disk fold and stops updating live.
                _OVERSIZED_CONTROL_FRAMES.note(record.pid)
                continue
            if not line:
                break
            try:
                frame = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                continue
            op = frame.get("op")
            if op in ("projection", "welcome"):
                _adopt_operator_handshake(entry, frame)
                try:
                    data = frame.get("data") or {}
                    incoming = await asyncio.to_thread(_projection_from_json, data, record)
                except (TypeError, ValueError, KeyError):
                    # A malformed push (mid-upgrade registrant, renamed field)
                    # must not tear the dial loop down to the reconnect path —
                    # the NEXT push is a full repaint that repairs the view.
                    logger.debug("mobile daemon: dropping malformed projection", exc_info=True)
                    continue
                incoming.degraded = False
                incoming.ended = False
                # A frame IS the owner answering: it clears the health verdict
                # here, and the scan (``_sync_heartbeat_stale``) is what raises it
                # again once both clocks go quiet.
                entry.last_frame_at = time.monotonic()
                try:
                    captured = daemon.capture_subagent_details(incoming, record=record)
                except _StaleProjection:
                    # A predecessor frame can arrive after its payload cache entry
                    # was evicted. Its identity remains fenced by the epoch ledger.
                    continue
                captured.heartbeat_stale = False
                entry.projection = captured
                entry.ready.set()
                if op == "welcome" and daemon.phone_viewing(record.session_id):
                    # A route can subscribe before registration. Replay only
                    # after the writer can actually accept the control op.
                    daemon.notify_watch_transition(record.pid, watching=True)
                # Only the FIRST push after a wake changes the durable picture:
                # it retires the provisional-active marker, which moves the row
                # between sections. Invalidating on EVERY push is what defeated
                # the summaries cache — a streaming session pushes ~30x/s and
                # each one re-ran the full directory scan.
                session_id = entry.record.session_id
                provisional_retired = session_id in daemon.table.provisional_active
                if provisional_retired:
                    daemon.table.provisional_active.discard(session_id)
                list_sig = _entry_list_sig(entry)
                if provisional_retired or list_sig != entry._last_list_sig:
                    entry._last_list_sig = list_sig
                    daemon.table.invalidate_merged_summaries()
                    daemon.table.notify_list_changed()
                _fan_out(entry, daemon)
            elif op == "status_meta" and entry.ready.is_set():
                # Lightweight metadata update sent while full projections are
                # watch-gated (phone_watchers == 0). Keeps list badges, pending
                # gate indicators, and turn status fresh without a full push.
                meta = frame.get("data")
                if _apply_status_meta(entry, meta):
                    session_id = entry.record.session_id
                    if session_id in daemon.table.provisional_active:
                        daemon.table.provisional_active.discard(session_id)
                    entry._last_list_sig = _entry_list_sig(entry)
                    daemon.table.invalidate_merged_summaries()
                    daemon.table.notify_list_changed()
            elif op == "inline_ui" and inline_ui and entry.ready.is_set():
                data = frame.get("data")
                reset = (
                    isinstance(data, dict)
                    and data.get("version") == 1
                    and data.get("reset") is True
                )
                changed = False
                if reset:
                    changed = bool(entry._live_inline_ui)
                    entry._live_inline_ui.clear()
                    entry._inline_ui_seeded = False
                if entry.remember_inline_ui(read_live_inline_ui(data)) or changed:
                    # The row may already be on the phone; no repaint is owed
                    # to a legacy viewer when only its optional overlay changed.
                    _fan_out(entry, daemon, inline_ui_only=True)
            # acks/errors are matched by req id in _request's future map.
            pending = daemon._pending_reqs.pop((record.pid, frame.get("req")), None)
            if pending is not None and not pending.done():
                pending.set_result(frame)
    except (ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        if entry.writer is writer:
            entry.writer = None
            entry.ready.clear()
            entry._live_inline_ui.clear()
            entry._inline_ui_seeded = False
        entry.next_dial_at = time.monotonic() + REDIAL_BACKOFF_S
        entry.degraded = not entry.ended
        _mirror_dial_health(entry)
        _fan_out(entry, daemon)


def _apply_status_meta(entry: Any, meta: Any) -> bool:
    """Apply a lightweight ``status_meta`` payload onto an unwatched entry's projection."""
    if not isinstance(meta, dict) or entry.projection is None:
        return False
    entry.last_frame_at = time.monotonic()
    if getattr(entry, "status_asks", None) is None:
        entry.status_asks = _StatusAsks()
    proj = entry.projection
    proj.heartbeat_stale = False
    if "streaming" in meta:
        proj.streaming = bool(meta["streaming"])
    if "conversation_name" in meta and isinstance(meta["conversation_name"], str):
        proj.conversation_name = meta["conversation_name"]
    if "model_label" in meta and isinstance(meta["model_label"], str):
        proj.model_label = meta["model_label"]
    if "stop_reason" in meta and isinstance(meta["stop_reason"], str):
        proj.stop_reason = meta["stop_reason"]
    if "queued_count" in meta and isinstance(meta["queued_count"], int):
        proj.queued_count = meta["queued_count"]
    if "pending" in meta:
        raw_pending = meta["pending"]
        if raw_pending in ("approval", "ask"):
            if proj.pending is None or proj.pending.kind != raw_pending:
                from local_operator.mobile.types import PendingRequest

                proj.pending = PendingRequest(
                    request_id="",
                    kind=raw_pending,
                    title="",
                )
        else:
            proj.pending = None
    return True


def _projection_from_json(data: dict[str, Any], record: SessionRecord) -> SessionProjection:
    """Rebuild a local dial frame with daemon-only repairs for older senders."""
    from local_operator.mobile.projection import (
        projected_job_result,
        visible_projected_rows,
    )
    from local_operator.mobile.types import _projection_from_json as _rebuild

    # Only the local dial's worker thread may reconcile with local history. An
    # older runtime stripped receipt metadata from *all* job notices, including
    # media. Match stable IDs in one cached display tail, never by position,
    # preview text or a scan per notice. Keep live-only invocation stamps.
    rows = data.get("transcript")
    if (
        data.get("session_id") == record.session_id
        and isinstance(rows, list)
        and any(projected_job_result(row) for row in rows)
    ):
        from local_operator.mobile.remote_sessions import (
            _legacy_seed_anchor,
            _seed_cursor,
            _splice_seed_history,
        )

        facts = {"job_status", "job_held", "media_result", "material", "content_type"}
        stripped = {
            index: cursor
            for index, row in enumerate(rows)
            if projected_job_result(row)
            and facts.isdisjoint(row.get("details") or {})
            and (cursor := _seed_cursor(row))
        }
        if stripped:
            tail, _ = _history_page(
                record.session_id, None, PROJECTION_TRANSCRIPT_LIMIT, durable_only=False
            )
            receipts = {entry.id: entry for entry in tail if projected_job_result(vars(entry))}
            rows = list(rows)
            for index, cursor in stripped.items():
                if receipt := receipts.get(cursor):
                    recovered = receipt.to_json()
                    if rows[index].get("invocation_start") is True:
                        recovered["invocation_start"] = True
                    rows[index] = recovered

        # A pin predates has_older and isn't itself a usable tail cursor. If
        # filtering stranded it, page from the raw window, as on a mesh owner.
        visible = visible_projected_rows(rows)
        data = {**data, "transcript": visible}
        pinned = data.get("transcript_head_pinned")
        anchor = _legacy_seed_anchor(rows, visible, head_pinned=pinned)
        if anchor is not None and (pinned or data.get("transcript_has_older")):
            page, more = _history_page(
                record.session_id, anchor.before, anchor.limit, durable_only=False
            )
            if page:
                data = _splice_seed_history(
                    data,
                    _history_response(page, more),
                    pinned=anchor.pinned,
                    limit=anchor.limit,
                )
    projection = _rebuild(data, record)
    _pin_opening_user_message(projection, record)
    # A still-running older owner has no stamp. Repair only the LOCAL dial,
    # after pinning; mesh frames share the serializer but not our provenance.
    sid = record.session_id
    if projection.session_id == sid and sid not in ("", ".", "..") and Path(sid).name == sid:
        from local_operator.paths import config_dir

        _mark_local_fork_point(config_dir() / "sessions" / sid, projection.transcript)
    return projection


# Bounded LRU memo for ``_pin_opening_user_message``.
# Positive entries are keyed on ``(path_str, inode)`` because the opening user
# turn never changes on append. Negative entries (no user message in the first
# MAX_SCAN lines) also store the observed ``st_size`` so a fresh/bookkeeping-only
# journal whose first user turn arrives later on the same inode is re-checked
# once it grows (while a file that already reached MAX_SCAN lines stays negative).
_OPENING_USER_CACHE: dict[tuple[str, int], tuple[str, str] | tuple[None, int, bool]] = {}
_OPENING_USER_CACHE_MAX = 512
_OPENING_USER_LOCK = threading.Lock()


def _pin_opening_user_message(projection: SessionProjection, record: SessionRecord) -> None:
    """Guarantee the transcript opens with the conversation's first user
    message, even when the SESSION that folded it is running older code.

    Memoized by ``(path, st_ino)`` (with size-validated negative misses) so
    repeated repaints do not reopen and scan the transcript head.
    """
    transcript = projection.transcript
    if any(e.kind == "user" for e in transcript):
        return
    try:
        from local_operator.mobile.types import TranscriptEntry
        from local_operator.paths import config_dir
        from local_operator.session import compression

        path = compression.transcript_for_read(config_dir() / "sessions" / record.session_id)
        if path is None:
            return
        try:
            st = path.stat()
        except OSError:
            return
        cache_key = (str(path), st.st_ino)
        hit = False
        found: tuple[str, str] | None = None
        with _OPENING_USER_LOCK:
            entry_val = _OPENING_USER_CACHE.get(cache_key)
            if entry_val is not None:
                if len(entry_val) == 2:
                    hit = True
                    found = entry_val  # type: ignore[assignment]
                else:
                    _, neg_size, reached_cap = entry_val
                    if reached_cap or st.st_size == neg_size:
                        hit = True
                        found = None
        if not hit:
            import json as _json

            reached_cap = False
            with path.open() as fh:
                MAX_SCAN = 400
                for i, line in enumerate(fh):
                    if i >= MAX_SCAN:
                        reached_cap = True
                        break
                    try:
                        entry = _json.loads(line)
                    except ValueError:
                        continue
                    if entry.get("type") != "message":
                        continue
                    payload = entry.get("payload") or {}
                    if payload.get("role") != "user":
                        continue
                    text = "".join(
                        block["text"]
                        for block in payload.get("content", [])
                        if isinstance(block, dict) and isinstance(block.get("text"), str)
                    )
                    if not text.strip():
                        continue
                    found = (entry["id"], text)
                    break
            store_val: tuple[str, str] | tuple[None, int, bool] = (
                found if found is not None else (None, st.st_size, reached_cap)
            )
            with _OPENING_USER_LOCK:
                if len(_OPENING_USER_CACHE) >= _OPENING_USER_CACHE_MAX:
                    _OPENING_USER_CACHE.pop(next(iter(_OPENING_USER_CACHE)))
                _OPENING_USER_CACHE[cache_key] = store_val
        if found is None:
            return
        entry_id, text = found
        projection.transcript = [
            TranscriptEntry(
                id=entry_id,
                kind="user",
                text=text,
                final=True,
            ),
            *transcript,
        ]
    except Exception:  # noqa: BLE001 — a missing/odd transcript must never break a repaint
        return


def _mark_local_fork_point(directory: Path, rows: list[Any]) -> None:
    """Apply owner evidence on a worker, before capping, digesting or diffing.

    The list belongs to this response, but its entries can be shared with the
    durable fold. Replace only changed rows, retaining verified page cuts.
    """
    from dataclasses import replace

    from local_operator.session.fork_point import fork_point_id

    if not rows:
        return
    anchor = fork_point_id(directory)
    for index, row in enumerate(rows):
        marked = anchor is not None and row.kind == "user" and row.id == anchor
        if row.fork_point is not marked:
            rows[index] = replace(row, fork_point=marked)


def _transcript_entry_json(entry: Any) -> dict[str, Any]:
    """Serialize one mobile TranscriptEntry for the history payload."""
    return entry.to_json()


def _projection_frame(projection: SessionProjection) -> dict[str, Any]:
    """The daemon's serialization boundary: one capped frame dict.

    Both wire paths must agree on size. The registrant caps before broadcast
    (see ``RuntimeServer._projection_payload``); the daemon serves the SAME
    projection shape over SSE and republishes durable rebuilds, so it caps at
    every serialization site too — a durable fold of a long session can embed
    80 rows x 8 KB tool outputs, which no socket or phone renderer wants
    whole. Degradation is tiered and lossless for the collapsed view (see
    ``cap_projection_frame``); the retained projection object is untouched.
    """
    from local_operator.harness.rows import completion_notice, retained_failure_notice
    from local_operator.mobile.projection import (
        cap_projection_frame,
        visible_projected_rows,
    )
    from local_operator.mobile.types import TranscriptEntry, advance_received_age

    # RE-DATE BEFORE SERIALIZING. The runtime re-dates its own frames, but this
    # copy is only as fresh as the frame it arrived on: during a long phase —
    # prose, a running call — no band event fires, so the runtime sends nothing
    # new and the age it named has been running down on this process's clock
    # ever since. Serving the stored number is what made a phone attaching
    # mid-phase paint `0s` counting from its own mount (review round 3, MAJOR
    # 1); the reference stamped at ingest says how long ago the reading was
    # taken, which is all the arithmetic needs. A projection with no reference
    # (a durable rebuild) is left as it is.
    advance_received_age(projection)
    # A relay can attach to a runtime that folded its window before this rule
    # existed. Put the same display filter on its way out, before frame budgeting
    # and SSE digesting, without changing the retained upstream projection.
    historical = None if projection.streaming else retained_failure_notice(projection.attention)
    visible = visible_projected_rows(projection.transcript)
    if historical is not None and any(row.id == historical[0] for row in visible):
        historical = None
    if historical is not None:
        earlier_anchor, label = historical
        visible.append(
            TranscriptEntry(
                id=earlier_anchor, kind="notice", text=label, details={"severity": "error"}
            )
        )
    if visible != projection.transcript:
        projection = copy.copy(projection)
        projection.transcript = visible
    data, degraded = cap_projection_frame(projection)
    attention = projection.attention
    # A projection can be the first frame of a deep link. Older relays already
    # passed through human_unread without supporting a retained-token receipt;
    # advertise that distinction here, never on the shared attach projection.
    data["attention"] = {**attention, "human_unread_supported": True} if attention else attention
    # A CUT-OFF'S END REACHES THE PHONE HERE OR NOWHERE. ``ProjectionFold``
    # learns ``stop_reason``/``cut_off`` from a folded ``AgentEndEvent``, and a
    # runtime that dies mid-turn never emits one — the follower's socket simply
    # closes, so the projection is left with the empty field that means "no turn
    # has ended yet". Measured on three real phone paths (attached with and
    # without another follower, and a daemon-OWNED session) × two signals
    # (SIGKILL/SIGTERM): ``stop_reason='' cut_off=False`` at every sample to
    # t+40 s, while a turn that COMPLETES does fold ``'completed'``. And
    # ``composer.tsx`` gates its whole resume affordance on
    # ``stop_reason === "aborted"``, so the notice and the list mark arrived and
    # the button that D7 exists to word never did — for a cut-off AND for a
    # deliberate stop issued from the phone (UX round 1, U1).
    #
    # The durable outcome this frame's notice is already built from carries the
    # end for exactly those arms, so the frame fills the MISSING end from it:
    # one record decides both the sentence and the button, which is what keeps
    # the word and the affordance from naming one act two ways (D7).
    # FILL, never override: the fold's own ABORT outranks a durable record. A
    # record may describe an EARLIER turn than the one the fold last saw, and
    # the fold is the only party that saw an end event for the current one — so
    # when it says `aborted`, its word and its `cut_off` flag stand, including
    # the deliberate stop it classified (`aborted` + `cut_off=False`).
    #
    # `"completed"` is NOT such an end for this purpose: a completion cannot be
    # the end being filled for (a completed turn publishes `kind='complete'`, so
    # the store would not be carrying an error), and a session that finished a
    # turn and then had the NEXT one stopped from the phone leaves exactly this
    # pair — `stop_reason='completed'` from the earlier fold plus an
    # `interrupted` outcome from the turn the fold never saw end. Requiring an
    # EMPTY field there silently withheld the button from a deliberate stop.
    if not projection.streaming and projection.stop_reason != "aborted":
        kind = str(attention.get("kind") or "")
        if kind in {"error", "interrupted", "retired"}:
            from local_operator.incidents import is_deliberate_cause

            data["stop_reason"] = "aborted"
            # WHICH word the button says. ``aborted`` covers both acts; only an
            # ``error`` kind that is not a recorded deliberate act is the
            # involuntary one. ``error`` with no cause at all is still a cut-off
            # — that is the "cause could not be determined" row, whose notice
            # above already says so. ``retired`` follows the same involuntary
            # rule (a build drain cut the turn — nothing the user asked for),
            # so resuming it is the offered action.
            data["cut_off"] = kind in {"error", "retired"} and not is_deliberate_cause(
                str(attention.get("cause") or "")
            )
    if not projection.streaming and attention.get("kind") in {
        "error",
        "interrupted",
        "closed",
        "retired",
    }:
        # The sentence AND its severity come from `harness/rows.py`, which owns
        # row decisions for both surfaces: the phone's `NoticeRow` picks its
        # glyph and ink from `details.severity`, so a frame that carried an empty
        # `details` painted a cut-off as a routine `·` receipt — the same
        # flattening the TUI's poller had, on the surface the operator reads from
        # a phone (design review round 1, D4). The suppression above is unchanged
        # and still correct: a LIVE mid-turn session banners nothing, regardless
        # of the last outcome.
        text, severity = completion_notice(
            str(attention["kind"]), str(attention.get("reason") or "")
        )
        data["transcript"] = [
            *data["transcript"],
            TranscriptEntry(
                id=attention["anchor_id"],
                kind="notice",
                text=text,
                details={"severity": severity},
            ).to_json(),
        ]
    if degraded:
        logger.debug(
            "mobile daemon: capped oversized projection frame for session %s",
            projection.session_id,
        )
    return data


#: The ops that settle a queued ask on a session with NO live runtime (design
#: §2.4). They are answered by id and OUTLIVE the runtime that queued them —
#: durability is the feature — so a relay with no live entry takes the COLD ARM for
#: them rather than refusing: `ask_respond`/`ask_revise`/`ask_decline` all settle a
#: durable question whose reader is the model, and "session not connected" (the
#: pre-engage answer) left the phone accepting an answer nobody would ever read.
#:
#: The COLD ARM is not one behaviour, though, and `ask_dismiss` is why (fork A,
#: §14). It is in this set because it is still a settle op on the durable log, and it
#: takes the same arm — the same gates, the same `ask_session_gone` refusal — but
#: inside it, a dismissal goes to `asks/dismiss.py` and BOOTS NOTHING: it has no
#: reader, so engaging for it started a session (a boot reconcile, the deadline
#: notice and a paid turn) behind a button labelled "send no reply".
_ASK_ANSWER_OPS = ("ask_respond", "ask_revise", "ask_decline", "ask_dismiss")

#: The three fields a phone's signature travels in, on every op that takes one.
_SIGNATURE_FIELDS = ("operator_sig", "operator_key_id", "operator_cert")


def _ask_proof_here() -> dict[str, Any]:
    """The ``ask_proof`` block from this computer's anchor (stopped row or ``/api/asks`` row).

    Computed off a runtime, from the anchor a session would load.

    The function a runtime publishes from, over the anchor one would load, so the block
    does not change meaning when the conversation wakes. ``load_anchor`` can raise on a
    path that is not a file (see :func:`_device_refusal`), which is no usable key.
    """
    from local_operator.operator.trust import load_anchor

    try:
        return answer_proof.mode_for(load_anchor())
    except OSError:
        return answer_proof.blocked(answer_proof.NO_OPERATOR_KEY)


def _stopped_ask_refusal(session_id: str, ask_id: str) -> str:
    """Why a stopped conversation's ask would not take an answer; ``""`` if it would.

    ``render.refusal_copy`` IS THE ANSWER PATH'S OWN RULE (``AskQueue.respond``), so
    the late window has one definition: a timed-out ask inside it can still be signed,
    an expired one cannot. Read from the log rather than the index, which is derived.
    """
    from local_operator.asks import render, store
    from local_operator.paths import config_dir

    events = store.read_events(store.session_dir(config_dir(), session_id))
    records = store.fold(events, store.now_ms(), session_id=session_id)
    return render.refusal_copy(next((r for r in records if r["ask_id"] == ask_id), None))


def _weigh_signature(op: str, body: dict[str, Any]) -> "tuple[JSONResponse | None, str]":
    """``(refusal, dropped)`` for the phone signature a command body may carry.

    AN ASK ANSWER IS NEVER REFUSED OVER ITS PROOF, which is where it parts from every
    other signed op: there the signature IS the authority, so a phone this computer
    does not admit is answered 403 (:func:`_device_refusal`); here it only decides
    the label, and refusing would cost the person their answer to a question the
    agent is waiting on. So the proof is removed from ``body``, the answer goes on,
    and ``dropped`` is the ``answer_proof`` token saying why (``""`` = nothing was
    dropped). That covers a revoked or unconfirmed phone and fields the frame
    validator would have refused. A dismissal is never signed, so any it carries go
    unremarked.
    """
    if op not in _ASK_ANSWER_OPS:
        return _device_refusal(body.get("operator_cert")), ""
    if not any(field in body for field in _SIGNATURE_FIELDS):
        return None, ""
    from local_operator.mobile.types import validate_signature_fields

    dropped = ""
    try:
        validate_signature_fields(body)
    except ValueError:
        dropped = answer_proof.MALFORMED
    if not dropped and _device_refusal(body.get("operator_cert")) is not None:
        dropped = answer_proof.DEVICE_REFUSED
    if dropped or op not in answer_proof.OP_TO_ACT:
        for field in _SIGNATURE_FIELDS:
            body.pop(field, None)
    return None, dropped


def _ask_proof_reply(op: str, reply: Mapping[str, Any], reason: str) -> dict[str, Any]:
    """``{"answer_proof": ...}`` for an ask answer's HTTP reply, ``{}`` for other ops.

    THE LABEL THAT WAS RECORDED, so the phone never has to infer whether its answer
    counts from whether it signed. The runtime's own block wins, except that a proof
    THIS relay dropped reached the runtime as no proof at all, so its "unsigned" is
    replaced by the reason the phone can act on. With no block (an older runtime, or
    the wake path, which cannot sign) the answer did not count, and the label is
    whatever the ack named, empty when it named none.
    """
    if op not in answer_proof.OP_TO_ACT:
        return {}
    reported = reply.get("answer_proof")
    if not isinstance(reported, dict):
        surface = str(reply.get("surface") or "")
        missing = reason or answer_proof.RUNTIME_UNSUPPORTED
        return {"answer_proof": {"counted": False, "surface": surface, "reason": missing}}
    block = dict(reported)
    if reason and block.get("reason") == answer_proof.UNSIGNED:
        block["reason"] = reason
    return {"answer_proof": block}


#: The refusal for an ask whose conversation is GONE (deleted, or an id that was
#: never a durable user session), SPLIT BY THE OP (design round 1, D2 = UX U2).
#: Engaging cannot help here — there is no transcript a runtime could own — and a
#: surface that reported success would be worse than one that refused, because
#: the user would believe a model had been told.
#:
#: WHY THE OP DECIDES THE SENTENCE, and why there are THREE of them (UX round 2,
#: U9). One string was returned for all four ops, so ``dismiss — send no reply``
#: — whose whole promise is that NOTHING is sent — was answered with "…ask
#: again", which is the remedy for an answer that could not be delivered and the
#: opposite of what the user asked for. The split then left ``decline``/``revise``
#: carrying the same re-ask clause, which is addressed to someone who was not
#: asking: a decline HANDS THE DECISION OVER, so there is no question left for
#: the user to put again. Three constants, one per thing that is actually lost —
#: an answer (unread, and still wanted), a decision (unread, and none of the
#: user's to re-ask) and a dismissal (nothing to record). All keep the register
#: of the queue's other sentences (lowercase start, em-dash clause, final full
#: stop). ``_ASK_GONE_RESPONSE`` — the answer's, remedy and all — is also the
#: sentence the phone shows PRE-EMPTIVELY, without any request, on a row the
#: aggregate has published as DEAD (``isDeadConversation``: not live AND not
#: durable, this route's own conjunction); the other two are only ever chosen
#: when the refusal comes back FROM THE WIRE, which the pre-emptive branch never
#: does.
_ASK_GONE_RESPONSE = (
    "this conversation no longer exists — the ask can never be read; "
    "start a new conversation and ask again."
)
_ASK_GONE_HANDOFF = "this conversation no longer exists — the ask can never be read."
_ASK_GONE_DISMISS = (
    "this conversation no longer exists — nothing was sent; the ask can never be read."
)


def _ask_gone_copy(op: str) -> str:
    """The gone sentence for ONE ask op — the dismissal's, the decision's, or the answer's."""
    if op == "ask_dismiss":
        return _ASK_GONE_DISMISS
    if op in ("ask_decline", "ask_revise"):
        return _ASK_GONE_HANDOFF
    return _ASK_GONE_RESPONSE


#: The typed category of :func:`_device_refusal`, so the phone can key on WHICH
#: refusal this is rather than pattern-match the sentence (the rule the
#: command route's ``ValueError`` arm already follows for authority refusals).
OPERATOR_DEVICE_REVOKED_CODE = "operator_device_revoked"

#: The second typed category: the certificate is GOOD (the operator really signed
#: it, for this key) but this computer has not confirmed the phone, so the anchor
#: does not admit it. A separate code from revocation because the two states need
#: OPPOSITE advice — a revocation is lifted from the computer's own device list,
#: whereas a not-yet-confirmed phone has already done everything the pairing flow
#: asks of it.
OPERATOR_DEVICE_UNCONFIRMED_CODE = "operator_device_unconfirmed"

#: Worded for the phone holding the revoked certificate: what happened, and the
#: way back IN ORDER. Re-pairing alone is refused while the revocation stands
#: (``/api/pair`` asks ``devices.is_revoked`` too, and the phone reuses its stored
#: key, so its device id is unchanged), so the machine-side lift comes first —
#: the same route and tone as the phone's pair screen (``screens/pair.tsx``, the
#: ``revoked`` state), which the phone shows verbatim as a fallback. Plain English
#: beside a typed code, like the sibling ``/api/pair`` revoked refusal here.
#:
#: ONE REFERENT, ONE WORD: "the computer it is connected to", then "that computer",
#: never "the machine" — the phone holds no name for the computer, so a second word
#: reads as a second computer. And the person is never told to ask the agent: bringing
#: the phone back is a gesture only they can make (design round 1, D1/D5).
_OPERATOR_DEVICE_REVOKED = (
    "This phone was removed on the computer it is connected to, and only that "
    "computer can bring it back — pairing again is refused until then. Bring it "
    "back there, then pair this phone again. Removing it on one computer does not "
    "remove it on your other computers."
)

#: The unconfirmed phone's sentence, and the one thing it must NOT say is "pair
#: again". Nothing is wrong with the pairing: the phone holds a certificate this
#: computer's own key signed, and the certificate is refused only because the
#: computer has not yet confirmed that this phone should act on it. Sending the
#: human through a re-pair would produce the same certificate and the same refusal
#: — a loop with no exit — so the copy names the action that actually clears it
#: (confirming the phone on that computer) and says explicitly that pairing will
#: not help.
#:
#: IT MUST NOT SAY "YOU NEVER CONFIRMED IT" EITHER, which is untrue in the state this
#: change creates: a phone confirmed on computer A and refused on computer B (B joined
#: earlier, or was re-planted) IS confirmed, just not here. So the sentence is about
#: THIS computer's list, names the gesture the person will meet there, and says where
#: the phone still works (design round 1, D1).
_OPERATOR_DEVICE_UNCONFIRMED = (
    "This phone is paired, but the computer it is connected to has not confirmed it "
    "yet, so it cannot act there. Confirm it on that computer — you will be asked to "
    "approve it there — and any computer that confirmed it keeps trusting it. "
    "Pairing it again will not help."
)


def _device_refusal(certificate: Any) -> "JSONResponse | None":
    """A 403 for a command presenting a device certificate the anchor does not admit.

    THE TWO-LIST GAP. ``lop operator devices --revoke`` writes the relay's own
    ``revoked.json`` and deletes the stored certificate, but the phone keeps its
    copy and can keep presenting it. The runtime re-checks only the root-owned
    ANCHOR, so a revocation recorded locally but not (yet) in the anchor —
    ``--revoke --print-only``, or the window before the privileged anchor write —
    left the phone with approval authority through this relay. ``/api/pair``
    already refuses such a device with ``devices.is_revoked`` (both lists); this
    is the same question asked on the command path, before any frame is written
    or future registered, so a refusal leaves nothing parked.

    ONE PREDICATE, TWO SENTENCES. The question is now the runtime's own
    ``devices.is_admitted`` — not revoked AND its id IS its key's id AND (a
    presence host, or a host whose anchor predates the rule (the migration guard), or
    a device the anchor lists). It is asked here for the same reason as before: the
    phone should
    hear about the refusal from the relay, in words that name the action that
    clears it, rather than watch a parked command fail later. The two refusals keep
    DIFFERENT typed codes because their remedies are different (lift the revocation
    at the computer; confirm the phone at the computer) — and the unconfirmed copy
    deliberately does not send the phone to re-pair, which would mint the same
    certificate and meet the same refusal.

    THE RELAY STAYS A COURIER. The check reads only public data — the device id and
    key in an operator-signed public statement, and the anchor — and mints nothing.
    It can only WITHHOLD a signature, never produce one. The certificate is parsed,
    not verified: an unparsable one keeps today's behaviour (it is forwarded and
    the runtime refuses it), and a forged certificate naming an admitted id gains
    nothing by being refused here.

    ``/api/pair`` IS DELIBERATELY NOT THIS PREDICATE (it asks ``is_revoked``, and
    must keep asking only that): a phone that has never been here is BY DEFINITION
    not listed yet, and its filing is what starts the confirmation. Refusing it
    would make a new phone unable to ask to be admitted at all.
    """
    if not isinstance(certificate, str) or not certificate:
        return None
    # Function-local, as in ``build_app``: ``lop`` without the server extra never
    # pays for starlette at import.
    from starlette.responses import JSONResponse

    from local_operator.operator import devices
    from local_operator.operator.verify import read_device_cert
    from local_operator.paths import config_dir

    parsed = read_device_cert(certificate)
    if parsed is None:
        return None
    try:
        revoked = devices.is_revoked(config_dir(), parsed.device_id)
        # THE SAME FAIL-OPEN ARM COVERS BOTH QUESTIONS: ``is_admitted`` reads the
        # same anchor through the same loader, and it answers "admit" when it cannot
        # read one — the runtime is the authority that verifies the signature, and
        # with no anchor it refuses every device certificate anyway.
        admitted = devices.is_admitted(certificate)
    except OSError:
        # ``load_anchor`` is NOT total: a root-owned DIRECTORY at the anchor path
        # passes its owner and mode checks and then raises ``IsADirectoryError``
        # on the read (agent review round 2, R2-1 — reproduced). Swallowing it
        # forwards the command, as round 1 did, rather than failing it with a 500.
        # Failing OPEN is deliberate (agent review round 3, R3-1), for three
        # reasons. (1) Only root can create this state — the anchor directory is
        # root-owned and an entry must be uid 0 to pass ``load_anchor`` — and root
        # can already rewrite the anchor's revocation list, delete it, or install
        # another key, so a refusal here protects nothing from the one actor who
        # can trigger it. (2) It keeps the three "anchor unusable" states
        # consistent: a DELETED anchor and a mode-0666 one already lose a stamped
        # local revocation and forward the command (R9-2: a stamp counts only
        # while its key is the installed anchor), and failing closed on this one
        # alone would not change that. (3) The ``operator_device_revoked`` refusal
        # would be false for a phone that is not revoked and would send it to a
        # re-pair, and ``/api/pair`` itself 500s in this state; an honest refusal
        # needs its own typed code and phone copy.
        # RESIDUAL: the runtime serves its pinned pre-failure anchor for up to
        # ``ANCHOR_REFRESH_S`` (~30 s), so in that window it can admit a
        # certificate revoked only in the stamped local record. The fix at the
        # source is ``load_anchor`` rejecting a non-regular file (a follow-up),
        # which makes this arm dead code. Only ``OSError``: anything else is a bug
        # and should surface.
        return None
    if revoked:
        return JSONResponse(
            {"error": _OPERATOR_DEVICE_REVOKED, "code": OPERATOR_DEVICE_REVOKED_CODE},
            status_code=403,
        )
    if not admitted:
        return JSONResponse(
            {
                "error": _OPERATOR_DEVICE_UNCONFIRMED,
                "code": OPERATOR_DEVICE_UNCONFIRMED_CODE,
            },
            status_code=403,
        )
    return None


def _session_is_live(daemon: "MobileDaemon", session_id: str) -> bool:
    """Whether the relay can deliver an op to this session RIGHT NOW.

    The exact predicate ``api_command`` branches on: an op reaches a live entry
    through ``daemon.request``, which needs a connected ``writer``, and every
    other case takes the engage arm. Published per ask row so the phone can say
    whether answering will have to bring the conversation up first (design round
    1, D1/D4 = UX U1/U3/U4) — before this the customer of that fact was an error
    message after the tap, and the in-flight state could not distinguish a warm
    answer from a ~30 s engage.
    """
    entry = _entry_for_session(daemon, session_id)
    return entry is not None and entry.writer is not None


def _is_turn_in_flight(exc: BaseException) -> bool:
    """Is this the owner's "a turn holds the session" refusal?

    The same two-sided test ``AttachClient.send_command`` makes: the TYPE when
    this build raised it, the sentence when the refusal crossed the wire (the
    error frame carries no code for it today, so ``daemon.request`` rebuilds a
    plain ``RuntimeError`` around :data:`TURN_IN_FLIGHT`).

    The text match covers ONLY that streaming sentence, deliberately: the same
    typed ``TurnInFlight`` also carries other wordings (e.g. "context compaction
    is running"), and those are not a turn a steer could join. The owner waits a
    compaction out before handing the prompt to the session, so the compaction
    wording does not reach this relay on the no-wait path.
    """
    from local_operator.session.errors import TURN_IN_FLIGHT, TurnInFlight

    return isinstance(exc, TurnInFlight) or (
        isinstance(exc, RuntimeError) and TURN_IN_FLIGHT in str(exc)
    )


def _check_photo_owner(daemon: "MobileDaemon", entry: SessionEntry, fields: dict[str, Any]) -> None:
    # A TUI's PID and socket survive /new and /resume. Neither a rebound
    # entry nor a replacement generation may inherit an in-flight upload.
    if has_image_refs(fields.get("images")):
        session_id = fields["session_id"]
        if entry.writer is None or _entry_for_session(daemon, session_id) is not entry:
            raise KeyError(session_id)


async def _deliver_continuation(
    daemon: "MobileDaemon", entry: SessionEntry, op: str, body: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    """Deliver a live prompt/steer, steering a prompt that meets a running turn.

    Returns the owner's reply and the op that actually carried the message
    (``"prompt"`` or ``"steer"``), which the route reports as ``delivered_as``.

    WHY THE PROMPT ASKS NOT TO WAIT. A serving owner's ``prompt`` otherwise
    waits out the turn in flight before it acks (``ServingSessionHandle.prompt``'s
    ``wait_for_turn``), and ``daemon.request`` bounds the ack at 15 s: a phone
    prompt sent mid-turn was answered ``504 session did not answer`` while the
    message sat queued, and the composer's same-id retry hung the same way
    (measured on 0.101.12). With ``wait_for_turn: false`` a busy owner refuses
    at once with ``TurnInFlight``, and that refusal is answered here exactly as
    ``AttachClient.send_command`` answers it: one steer under the SAME command
    id, so the message joins the running turn at its next boundary.

    IDEMPOTENCY rides the owner's shared prompt/steer reservations: the refusal
    releases the id before it is raised, the steer reserves it, and a retry of
    the same id — as a prompt or a steer, during the turn or after it — finds
    it reserved or durable and answers "already admitted". A turn that ends
    between the refusal and the steer is covered by the owner too: a steer to an
    idle session opens a turn for itself (``Session._ensure_steering_wake``).

    Only ``prompt`` is reconciled; a ``steer`` is forwarded as-is (an idle steer
    already starts a turn). An owner that predates the field ignores it and
    keeps its old wait, which is the pre-change behaviour, not a regression.
    """
    # Check after publication and again after a busy refusal, before even
    # negotiating capabilities (a different owner must not invite inline retry).
    _check_photo_owner(daemon, entry, body)
    pid = entry.record.pid
    if op != "prompt":
        return await daemon.request(pid, op, **body), op
    try:
        return await daemon.request(pid, "prompt", **{**body, "wait_for_turn": False}), "prompt"
    except RuntimeError as exc:
        if not _is_turn_in_flight(exc):
            raise
    _check_photo_owner(daemon, entry, body)
    return await daemon.request(pid, "steer", **body), "steer"


async def _engage_and_publish(
    daemon: "MobileDaemon",
    session_id: str,
    engage: "Callable[[], Awaitable[str]]",
    *,
    keep_claim_on_failure: bool = False,
) -> str:
    """Publish an accepted engage intent, run ``engage``, settle the claim by outcome.

    EXTRACTED FROM THE PROMPT BRANCH so the queued-ask answer's cold arm is the
    SAME code and not a second implementation that drifts (the defect this whole
    route avoids): an engage is announced optimistically — the session moves to
    the active section before process discovery, so even a 50 ms worker is
    observable in the phone's list SSE.

    ``engage`` does the dial-and-deliver itself and returns the detail string the
    route answers with. What happens to the claim when it RAISES is the caller's
    to say, because whether a runtime came up is a property of the arm:

    * ``keep_claim_on_failure=False`` (the prompt wake): a failure means the
      prompt never reached a runtime, so the claim is RETRACTED — leaving it
      would paint a session active forever.
    * ``keep_claim_on_failure=True`` (the queued-ask cold answer): the engage and
      the op are one call, so a raise is usually a REFUSAL from a runtime that
      IS live (an expired ask, a race lost to another surface) — discarding here
      flashes the session out of the active section on a refusal, which is a
      (brief) lie about a runtime that exists. ``retain_provisional_active``
      schedules the one-scan settle that discards the claim anyway if discovery
      finds nothing, so the optimistic side self-corrects.

    Returns the engage's detail; re-raises after settling the claim either way.
    """
    daemon.table.provisional_active.add(session_id)
    # Moves the session to the active section in the merged summary without
    # re-walking every durable directory on disk.
    daemon.table.invalidate_merged_summaries()
    daemon.table.notify_list_changed()
    projection = daemon.session_projections.get(session_id)
    if projection is None:
        # Off the loop: `_durable_projection` folds disk state and reads the
        # attention store, whose wait can run to seconds under contention -- the
        # hop every other call site takes.
        projection = await asyncio.to_thread(_durable_projection, session_id)
    if projection is not None:
        projection.ended = False
        projection.degraded = False
        try:
            projection = daemon.capture_subagent_details(projection)
        except _StaleProjection:
            # The optimistic wake repaint is a courtesy; a fenced reconstruction
            # just means the live owner's frame wins. The engage proceeds
            # regardless.
            projection = None
        if projection is not None:
            for target in daemon.table.session_subscribers.get(session_id, set()):
                target.put_nowait(_projection_frame(projection))
    try:
        detail = await engage()
    except BaseException:
        if keep_claim_on_failure:
            # See the docstring: the runtime may well exist and have only refused
            # the op, and the settle task clears a claim discovery can refute.
            daemon.retain_provisional_active(session_id)
        else:
            daemon.table.provisional_active.discard(session_id)
            # Failed wake moves the session back to previous without re-walking disk.
            daemon.table.invalidate_merged_summaries()
            daemon.table.notify_list_changed()
        raise
    daemon.retain_provisional_active(session_id)
    return detail


@dataclass
class _PromptWake:
    """One in-flight phone prompt wake, keyed by ``(session_id, command_id)``."""

    constructing: asyncio.Event
    #: Assigned by ``create_task`` AFTER the record is registered in
    #: ``_prompt_wakes``, so a ``run`` that finishes inside ``create_task``
    #: (an eager task factory) still finds and pops its own entry rather than
    #: leaving a finished one behind for a later retry to join.
    # ``dataclass_field``: this module uses ``field`` as a loop variable.
    task: "asyncio.Task[str]" = dataclass_field(init=False)
    #: Set once a request returned WITHOUT this wake's outcome -- a "waking"
    #: answer, a legacy 504 at the ack window, or a phone that hung up. From
    #: then on nobody is awaiting the outcome, so a failure owes the stream its
    #: terminal frame (a failure inside the window is answered on the request
    #: itself, as before).
    acknowledged: bool = False


async def _prompt_wake(
    daemon: "MobileDaemon",
    session_id: str,
    command_id: str,
    deliver: "Callable[[Callable[[], None]], Awaitable[str]]",
    *,
    accept_waking: bool = False,
) -> tuple[str, bool]:
    """Run (or join) a cold prompt wake; answer ``(detail, waking)``.

    WHY THE WAKE OUTLIVES THE REQUEST. A cold boot under load takes longer
    than any HTTP ack should be held (see ``PROMPT_WAKE_DEADLINE_S``): with the
    wake inside the request, 34% of phone wakes answered 504 "session did not
    answer" while the runtime kept booting, the provisional active mark was
    dropped, and the prompt only landed if the phone retried. Now the delivery
    runs as a daemon-owned task, and the request returns as soon as EITHER the
    delivery finished (same answer as before, error or detail) OR -- for a
    client that opted in -- a runtime is known to be constructing
    (``waking=True``, a 2xx).

    "WAKING" IS OPT-IN (``accept_waking``, the body flag ``accept_waking:
    true``). Until the runtime admits it, the prompt exists only in this
    task's memory: a relay restart or a boot failure after the answer loses
    it. A 2xx is only safe to a client that keeps its own retry copy until the
    session's stream shows the message (or ``ended``), so only a client that
    SAYS it does gets one (agent review round 1, R1-1; the repo's rule in
    ``command_reservation.py``: an "admitted" answer for a message in no
    transcript and no queue is a silent drop). Every other client gets exactly
    the old answer: the outcome if it lands inside ``PROMPT_WAKE_ACK_WINDOW_S``,
    else ``TimeoutError`` (the route's 504 "session did not answer", which
    those clients already treat as ambiguous and retry under the same id). The
    one difference for them is the better one: the wake keeps running instead
    of dying with the request, and their retry joins it. An opted-in client
    whose window passes with nothing constructing gets that same 504 too: a
    2xx promises a boot that is underway, and none is (R1-4).

    EXACTLY ONCE. A retry carrying the same ``command_id`` while the wake is in
    flight JOINS this task instead of starting a second engage, so a phone that
    resends after a dropped connection cannot double-deliver. After the task
    finishes the runtime's own ``command_id`` dedupe answers any later retry.

    A FAILURE AFTER "WAKING" is still reported: ``_engage_and_publish`` retracts
    the active claim (the list moves the row back), and the session's stream
    subscribers get the terminal ``ended`` frame the scan's settle path sends,
    so the phone shows the conversation as not running with its resume
    affordance rather than waiting on a reply nobody will produce.

    ``deliver`` receives the ``on_constructing`` callback to hand to the engage.
    """
    key = (session_id, command_id)
    wake = daemon._prompt_wakes.get(key)
    if wake is None:
        constructing = asyncio.Event()
        started = time.monotonic()

        async def run() -> str:
            try:
                detail = await _engage_and_publish(
                    daemon, session_id, lambda: deliver(constructing.set)
                )
            except BaseException as exc:
                # INFO, not DEBUG: phone wake latency was unmeasurable before
                # (mobile.log carried only warnings), and these two lines are
                # what settles it next time.
                logger.info(
                    "phone wake %s: failed after %.1fs (%s)",
                    session_id,
                    time.monotonic() - started,
                    type(exc).__name__,
                )
                if this.acknowledged and not isinstance(exc, asyncio.CancelledError):
                    await _publish_failed_wake(daemon, session_id, command_id=command_id)
                raise
            finally:
                if daemon._prompt_wakes.get(key) is this:
                    daemon._prompt_wakes.pop(key, None)
            logger.info(
                "phone wake %s: admitted after %.1fs", session_id, time.monotonic() - started
            )
            return detail

        this = _PromptWake(constructing=constructing)
        # Registered BEFORE the task exists (R1-6): see ``_PromptWake.task``.
        daemon._prompt_wakes[key] = this
        this.task = asyncio.create_task(run())
        # A failure nobody awaits (the request already answered) must not
        # surface as "Task exception was never retrieved"; it was logged.
        this.task.add_done_callback(lambda t: t.cancelled() or t.exception())
        wake = this
    # A legacy request waits for the outcome only; ``constructing`` is not a
    # reason to answer it early, because its only early answer is the 504.
    waiter = asyncio.create_task(wake.constructing.wait()) if accept_waking else None
    try:
        await asyncio.wait(
            {wake.task} if waiter is None else {wake.task, waiter},
            timeout=PROMPT_WAKE_ACK_WINDOW_S,
            return_when=asyncio.FIRST_COMPLETED,
        )
    except asyncio.CancelledError:
        # The phone hung up mid-wait: the wake carries on (that is the point)
        # and its outcome is now owed to the stream, not to this request.
        wake.acknowledged = True
        raise
    finally:
        if waiter is not None:
            waiter.cancel()
    if wake.task.done():
        # The engage's own answer, success or error, exactly as before.
        return wake.task.result(), False
    wake.acknowledged = True
    if accept_waking and wake.constructing.is_set():
        return PROMPT_WAKE_DETAIL, True
    # The pre-change answer at the pre-change moment; the wake runs on and a
    # same-``command_id`` retry joins it above.
    raise TimeoutError(f"phone wake {session_id}: no outcome within the ack window")


async def _publish_failed_wake(
    daemon: "MobileDaemon", session_id: str, *, command_id: str | None = None
) -> None:
    """Tell a session's stream that an acknowledged wake did not produce a runtime.

    ``command_id`` (a prompt wake; the resume route has none) rides the frame
    as ``wake_failed``. WHY A MARKER (agent review round 2, R2-1): the phone
    cannot read this failure off the frame's health. A cold conversation is
    served as a disk rebuild with ``pid=0``, which the web app's health reads
    as ``ended`` before, during and after the wake, so "ended" alone could not
    tell a failed boot from the seed it started on, and a reconnect's pid-0
    seed mid-wake looked like a failure. The marker names the one pending send
    this frame fails. Additive: it is set on this frame only (never stored on
    the projection, so no later frame repeats it), and a client that does not
    know the key ignores it.
    """
    if _entry_for_session(daemon, session_id) is not None:
        # A runtime is registered after all (another surface woke it); its live
        # frames are the truth, and an ended frame would contradict them.
        return
    try:
        projection = await daemon._capture_durable_projection(session_id, terminal=True, ended=True)
    except Exception:  # noqa: BLE001 - best effort; the list retraction already landed
        logger.debug("phone wake %s: failure frame unavailable", session_id, exc_info=True)
        return
    if projection is None:
        return
    frame = _projection_frame(projection)
    if command_id is not None:
        frame["wake_failed"] = command_id
    for queue in daemon.table.session_subscribers.get(session_id, set()):
        try:
            queue.put_nowait(frame)
        except asyncio.QueueFull:
            pass


async def _resume_answering_on_spawn(
    daemon: "MobileDaemon", cwd: str, session_id: str
) -> tuple[int, bool]:
    """Resume ``session_id``, answering as soon as its runtime is SPAWNED.

    Returns ``(pid, starting)``. ``starting`` is True when the child exists but
    has not finished booting: the phone may open the session's stream at once,
    because the stream serves the durable seed with no runtime
    (``api_session_events``' payload-less live-entry branch) and the live
    frames follow once discovery adopts the record.

    WHY. The resume route held the request through boot AND the relay's
    handshake under ``SESSION_START_TIMEOUT_S`` (30 s), and a cold boot under
    load routinely exceeds that (wake supervisor, Nov 21-23 2026: p90 39.1 s,
    p99 106.8 s; 15% of boots over 30 s), so the Past screen's resume answered
    500 with an empty message while the runtime was still constructing -- and
    the 30 s bound then asked the still-booting child to retire. Here the
    readiness wait runs under ``PROMPT_WAKE_DEADLINE_S`` (180 s, above the
    observed max) in the daemon-owned start task (``spawn_session`` shields it
    from this request), and a failure after the early answer sends the stream
    its terminal ``ended`` frame, as a failed prompt wake does.

    An owner that already exists answers exactly as before: the handshake with
    a live record is not a boot, so ``spawned`` never fires and the request
    waits for the (short) ready.
    """
    loop = asyncio.get_running_loop()
    spawned: asyncio.Future[int] = loop.create_future()

    def child_spawned(pid: int) -> None:
        if not spawned.done():
            spawned.set_result(pid)

    start = asyncio.ensure_future(
        daemon.spawn_session(
            cwd,
            resume=session_id,
            on_spawned=child_spawned,
            ready_timeout_s=PROMPT_WAKE_DEADLINE_S,
        )
    )
    await asyncio.wait({start, spawned}, return_when=asyncio.FIRST_COMPLETED)
    if start.done():
        spawned.cancel()
        return start.result(), False

    daemon._early_resumes.add(start)

    def settled(done: "asyncio.Future[int]") -> None:
        daemon._early_resumes.discard(done)
        if done.cancelled() or done.exception() is None:
            return
        # The phone was told "starting"; the stream is where it learns the
        # start did not finish. Held in the same set until it has run.
        notice = loop.create_task(_publish_failed_wake(daemon, session_id))
        daemon._early_resumes.add(notice)
        notice.add_done_callback(daemon._early_resumes.discard)

    start.add_done_callback(settled)
    return spawned.result(), True


def _journal_page(
    directory: Path,
    state: Any,
    *,
    before: str,
    limit: int,
) -> tuple[list[Any], bool]:
    """The journal's rows immediately older than ``before``, or an honest end.

    The reader behind every cursor page (see :func:`_history_page` for why the
    cursor pages the journal rather than the render). ``None`` from the reader
    means the cursor names no journal row at all — a row from a transcript that
    was replaced under the client, or an id narrowed wrongly — and the client
    then treats the answer as end-of-history rather than looping on the same
    rows.

    ``prunes_complete`` is the fold state's own fact (see
    ``DurableFoldState.scan_from_bof``): with a whole-journal fold its prune map
    is the file's own, and with a bounded suffix fold it is not, in which case
    the reader rebuilds the map before serving anything.
    """
    from local_operator.mobile.durable import journal_rows_older_than

    rows = journal_rows_older_than(
        directory,
        state.prunes,
        before_id=before,
        limit=limit,
        prunes_complete=bool(getattr(state, "scan_from_bof", True)),
    )
    return rows if rows is not None else ([], False)


class _UnavailablePage(list[Any]):
    """An EMPTY history page that remembers WHY it is empty (review round 3, m-3).

    The handler is best effort by contract — a phone that raises is worse than one
    that says "unavailable" — but a compressed transcript this build cannot decode
    used to arrive as a plain ``[]``, and an empty page reads as the TOP of the
    conversation: the reader believes it has seen the whole thing. This type is still
    a list (so every existing caller's ``if not entries`` keeps working) that carries
    the typed reason the route puts on the wire as ``unavailable``.
    """

    def __init__(self, reason: str) -> None:
        super().__init__()
        self.unavailable = reason


def _history_response(
    page: list[Any],
    has_more: bool,
    *,
    inline_ui: bool = False,
    inline_ui_image_grid: bool = False,
    journal: bool = False,
) -> dict[str, Any]:
    """The wire body for one history page, with the honest emptiness beside it.

    ``unavailable`` is ADDITIVE and present only when the page is empty for a
    REASON: an app build that ignores the key renders the old empty state, and one
    that reads it can say "history unavailable" instead of "that was the top".
    """
    body: dict[str, Any] = {
        "entries": [_transcript_entry_json(row) for row in page],
        "has_more": has_more,
    }
    reason = getattr(page, "unavailable", "")
    if reason:
        body["unavailable"] = reason
    if journal and not (reason or getattr(page, "reset", "")):
        # Presence is proof of a journal cut, not a capability inferred from
        # the clipped render (which can omit the journal's latest marker).
        body["journal_v1"] = True
    if inline_ui:
        from local_operator.mobile.projection import durable_inline_ui

        body.update(durable_inline_ui(page, image_grid=inline_ui_image_grid))
    return body


class _ResetPage(list[Any]):
    """An EMPTY forward page that means "your cursor is gone; read from scratch".

    The forward cursor (``?after=``, delta-sync Phase 2b) answers "the rows
    newer than the newest one I hold". When that row cannot be placed — the id
    was never this conversation's, the journal was replaced, a compaction moved
    it into the injected prefix, or the transcript is not readable — an empty
    list would read as "you are already current", which is the one answer that
    silently loses rows. This type is still a list (so the page plumbing stays
    one shape) and carries the reason the route turns into ``409`` +
    ``{"reset": true}``: the client drops its cursor and takes a full read.
    """

    def __init__(self, reason: str) -> None:
        super().__init__()
        self.reset = reason


def _forward_page(state: Any, after: str, limit: int) -> tuple[list[Any], bool] | None:
    """The render rows strictly NEWER than ``after``, oldest first, or ``None``.

    WHY THE RENDER AND NOT THE JOURNAL (the backward cursor's source). A forward
    cursor is the newest row a phone holds, so the rows newer than it are the
    conversation's TAIL — exactly the stretch the render replays in journal
    order (the kept window after the newest compaction). The render's only
    out-of-journal-order row is its HEAD, the compaction marker: the prefix's
    preserved user turns and carried tier (``DurableFoldState.prefix_ids``) are
    in ``history`` for the model but the fold paints neither (PR #4521). A
    cursor naming the marker means a compaction landed after the phone's newest
    row; slicing after it would hand back older kept-window rows as "newer", so
    it answers ``None`` (reset) instead, and so does an id the render does not
    hold at all — which now includes a preserved turn's id an older render
    painted, so that cursor resets too. ``None`` is
    always safe: it costs the client one full read, never a lost row.

    ``has_more`` is true when rows beyond this page remain; the client pages on
    with the id of the last row it was given. The cursor row itself is not
    re-served: its newer state (a tool call that finished) rides the live
    projection the client opens beside this read.
    """
    from local_operator.mobile.durable import _cursor_candidates

    render = state.render
    # From the tail: a forward cursor is, by construction, near the newest end.
    index = next((i for i in range(len(render) - 1, -1, -1) if render[i].id == after), None)
    if index is None:
        return None
    prefix_ids = getattr(state, "prefix_ids", frozenset())
    if prefix_ids and any(candidate in prefix_ids for candidate in _cursor_candidates(after)):
        return None
    start = index + 1
    page = list(render[start : start + limit])
    return page, len(render) > start + limit


#: Top-level projection fields that move with the CLOCK rather than with the
#: conversation: ``version`` bumps on every repaint, ``activity_started_s`` is
#: an age re-dated at every serialization (``advance_received_age``). Hashing
#: them would make a digest that never matches, so they are left out of the
#: digest and carried on the ``unchanged`` frame instead — the client patches
#: them onto the copy it keeps, and its version rule keeps working.
_PROJECTION_CLOCK_FIELDS: tuple[str, ...] = ("version", "activity_started_s")


def _frame_digest_and_canonical(
    frame: dict[str, Any], clock_fields: tuple[str, ...] = ()
) -> tuple[str, str]:
    """Return ``(digest, canonical_json)`` in a single ``json.dumps`` pass.

    ``canonical_json`` is sorted-keys compact JSON over ``frame`` minus
    ``clock_fields`` (and any stale ``digest`` key), so callers that emit a
    stamped SSE frame can splice clock fields + ``digest`` directly into
    ``canonical_json`` without serializing the frame a second time.
    """
    if clock_fields or "digest" in frame:
        excluded = set(clock_fields)
        excluded.add("digest")
        body = {key: value for key, value in frame.items() if key not in excluded}
    else:
        body = frame
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32], canonical


def _splice_json_fields(canonical_object: str, extra: dict[str, Any]) -> str:
    """Append ASCII-keyed ``extra`` fields to an already-serialized JSON object."""
    if not extra:
        return canonical_object
    extra_json = json.dumps(extra, separators=(",", ":"))[1:-1]
    if canonical_object == "{}":
        return "{" + extra_json + "}"
    return canonical_object[:-1] + "," + extra_json + "}"


def _frame_digest(frame: dict[str, Any], clock_fields: tuple[str, ...] = ()) -> str:
    """The seed-elision digest (delta-sync Phase 2a): cheap and deterministic.

    sha256 over the frame's canonical JSON (sorted keys, compact separators),
    minus ``clock_fields``, truncated to 128 bits (32 hex). Canonical rather
    than the wire bytes because the same projection reaches this function from
    two producers (a live registrant's dict and a durable rebuild) whose key
    ORDER can differ while the content does not. Computed from the CAPPED frame
    — the one the phone actually holds — so a digest match means the phone's
    copy equals what would have been sent.
    """
    digest, _canonical = _frame_digest_and_canonical(frame, clock_fields)
    return digest


def _projection_seed_event(frame: dict[str, Any], have: str | None) -> str:
    """The first SSE event of a session stream, honouring ``?have=``.

    ``have`` is ``None`` when the client did not send the parameter: a legacy
    phone, which receives the byte-identical ``projection`` event it always
    did. Any value (including empty, the opt-in with nothing cached) puts the
    ``digest`` on the frame; a value EQUAL to the current digest is answered
    with the tiny ``unchanged`` event instead of the full snapshot.
    """
    if have is None:
        return _sse("projection", frame)
    digest, canonical = _frame_digest_and_canonical(frame, _PROJECTION_CLOCK_FIELDS)
    if have == digest:
        unchanged: dict[str, Any] = {"digest": digest}
        for key in _PROJECTION_CLOCK_FIELDS:
            if key in frame:
                unchanged[key] = frame[key]
        return _sse("unchanged", unchanged)
    extra: dict[str, Any] = {key: frame[key] for key in _PROJECTION_CLOCK_FIELDS if key in frame}
    extra["digest"] = digest
    return f"event: projection\ndata: {_splice_json_fields(canonical, extra)}\n\n"


def _projection_live_event(frame: dict[str, Any], have: str | None) -> str:
    """A live repaint: unchanged for legacy streams, digest-stamped for opted-in
    ones so the client always knows the digest of the copy it holds."""
    if have is None:
        return _sse("projection", frame)
    digest, canonical = _frame_digest_and_canonical(frame, _PROJECTION_CLOCK_FIELDS)
    extra: dict[str, Any] = {key: frame[key] for key in _PROJECTION_CLOCK_FIELDS if key in frame}
    extra["digest"] = digest
    return f"event: projection\ndata: {_splice_json_fields(canonical, extra)}\n\n"


def _projection_delta_or_live_event(
    prev: dict[str, Any] | None,
    curr: dict[str, Any],
    *,
    have: str | None,
    delta: bool,
) -> str:
    """Emit ``event: projection_delta`` when smaller than 75% of full, else full."""
    if not delta or prev is None:
        return _projection_live_event(curr, have)
    from local_operator.mobile.projection import build_projection_delta

    digest: str | None = None
    canonical: str | None = None
    if have is not None:
        digest, canonical = _frame_digest_and_canonical(curr, _PROJECTION_CLOCK_FIELDS)
    delta_payload = build_projection_delta(prev, curr, digest=digest)
    if delta_payload is None:
        if canonical is not None and digest is not None:
            extra: dict[str, Any] = {
                key: curr[key] for key in _PROJECTION_CLOCK_FIELDS if key in curr
            }
            extra["digest"] = digest
            return f"event: projection\ndata: {_splice_json_fields(canonical, extra)}\n\n"
        return _sse("projection", curr)
    delta_json = json.dumps(delta_payload, separators=(",", ":"))
    if canonical is not None:
        full_len = len(canonical)
    else:
        full_json = json.dumps(curr, separators=(",", ":"))
        full_len = len(full_json)
        if len(delta_json) >= 0.75 * full_len:
            return f"event: projection\ndata: {full_json}\n\n"
        return f"event: projection_delta\ndata: {delta_json}\n\n"
    if len(delta_json) >= 0.75 * full_len:
        assert digest is not None
        extra = {key: curr[key] for key in _PROJECTION_CLOCK_FIELDS if key in curr}
        extra["digest"] = digest
        return f"event: projection\ndata: {_splice_json_fields(canonical, extra)}\n\n"
    return f"event: projection_delta\ndata: {delta_json}\n\n"


class _ListEvent:
    """One shared session-list build: a single compact canonical JSON
    serialization feeds the legacy wire event, the lazy digest, and the
    digest-stamped twin for ``?have=`` / ``?delta=1`` streams."""

    __slots__ = ("_canonical", "_digest", "event", "frame")

    def __init__(self, frame: dict[str, Any]) -> None:
        self.frame = frame
        canonical = json.dumps(frame, sort_keys=True, separators=(",", ":"))
        self._canonical = canonical
        self.event = f"event: sessions\ndata: {canonical}\n\n"
        self._digest: str | None = None

    @property
    def digest(self) -> str:
        if self._digest is None:
            self._digest = hashlib.sha256(self._canonical.encode("utf-8")).hexdigest()[:32]
        return self._digest

    def for_have(self, have: str | None, *, seed: bool) -> str:
        """The event for a subscriber: legacy bytes without ``have``; on the
        seed, ``unchanged`` when ``have`` matches; else the stamped frame."""
        if have is None:
            return self.event
        digest = self.digest
        if seed and have == digest:
            return _sse("unchanged", {"digest": digest})
        stamped = _splice_json_fields(self._canonical, {"digest": digest})
        return f"event: sessions\ndata: {stamped}\n\n"


def _history_page(
    session_id: str,
    before: str | None,
    limit: int,
    *,
    durable_only: bool = True,
    after: str | None = None,
    root: Path | None = None,
    journal: bool = False,
) -> tuple[list[Any], bool]:
    """Return the page of folded entries immediately OLDER than ``before``
    (chronological within the page) plus whether more history exists beyond it.

    With ``after`` instead (the forward cursor, delta-sync Phase 2b) it is the
    page immediately NEWER than that row (:func:`_forward_page`), and every way
    of not answering — no transcript, an unreadable fold, an unplaceable id —
    is a :class:`_ResetPage`, never a plain empty list: for a forward reader an
    empty page means "already current".

    THE EMPTINESS IS SPELLED WHEN IT IS A FAILURE (review round 3, m-3). A page
    that could not be read is an :class:`_UnavailablePage` — empty, like an honest
    end of history, but carrying the typed :class:`compression.ArchiveError`
    message, which the route serves as ``unavailable``. The error is caught HERE,
    before the blanket handler, and logged at WARNING with its own sentence (which
    names the archive and codec) rather than as an unexplained fold failure.

    Reads through the daemon's incremental fold cache (:mod:`.durable`), so a
    page costs one fold per session per daemon lifetime plus the appended
    tail since — not the whole-file re-parse every page used to pay. Runs off
    the event loop (``asyncio.to_thread`` at the call site): even the cached
    path touches disk and the fold is not loop-safe work.

    TWO SOURCES, CHOSEN BY THE QUESTION. Without a cursor this is the newest
    page a surface shows on open, so it comes from the render. With one it comes
    from the JOURNAL (:func:`_journal_page`) — and that split is what makes the
    phone's history complete and loop-free. The explicit ``journal`` mode also
    takes its first page from EOF and verifies every cut; ordinary opens still
    read the existing render cache and never pay this work.

    WHY NOT THE RENDER, for a cursor page. Paging it alone stopped a phone
    reader at the last compaction — measured on the S6 fixture, 640 of 3,348
    journal rows were reachable and the rest were evidence of a conversation the
    phone could not show — and it also served rows twice. The render's order is
    not the journal's: it opens with the compaction marker, and it used to
    re-inject the latest compaction's ``preserved_user_turns`` UNDER THEIR
    ORIGINAL ROW IDS, while those same rows sit in the journal below the cut. A
    cursor on one of them answered a page around the render's head plus a refill
    from the compaction boundary — rows the client already holds — so
    ``has_more`` stayed true and the walk cycled (measured: 117,020 mounted rows
    holding 408 distinct ids; 60 of the 60 largest journals on this host carry
    preserved turns). The fold no longer paints those copies (PR #4521), so the
    render is now the marker plus the kept window; the journal is still the
    only source that reaches below it.

    The desktop has always answered this question from the journal, and the rows
    agree because both surfaces fold them with the same fold
    (``fold_messages_to_entries``); the marker id fix in :mod:`.durable` is what
    makes the row identities match. One row is served once, at its journal
    position, in journal order.
    """
    if durable_only:
        directory = _durable_user_session_dir(session_id, root=root)
    else:
        # A live SessionEntry already established the route's identity. Keep
        # the pre-existing live behavior (including non-user hosts) while still
        # requiring one safe path component before touching disk.
        from local_operator.paths import config_dir

        directory = (
            config_dir() / "sessions" / session_id
            if session_id not in ("", ".", "..") and Path(session_id).name == session_id
            else None
        )
    from local_operator.session import compression

    if directory is None or (not journal and not compression.has_transcript(directory)):
        if journal:
            return _UnavailablePage("no_transcript"), False
        return (_ResetPage("no transcript") if after else []), False
    try:
        if journal:
            from local_operator.mobile.durable import journal_rows_page

            canonical = journal_rows_page(directory, before_id=before, limit=limit)
            if canonical is None:
                return _ResetPage("cursor not found"), False
            _mark_local_fork_point(directory, canonical[0])
            return canonical
        state = _durable_fold_cache().load(directory)
    except compression.ArchiveError as exc:
        # NOT AN EMPTY CONVERSATION: the transcript exists, it just could not be
        # decoded by this build (a truncated archive, or one written by a runtime
        # with a codec this one does not have).
        logger.warning(
            "mobile: history for %s is unavailable rather than empty: %s", session_id, exc
        )
        return _UnavailablePage("archive_unreadable" if journal else str(exc)), False
    except FileNotFoundError:
        if journal:
            return _UnavailablePage("no_transcript"), False
        return (_ResetPage("no transcript") if after else []), False
    except Exception:  # noqa: BLE001 — an odd transcript yields no history, not a 500
        logger.exception("history fold failed for session %s", session_id)
        if journal:
            return _UnavailablePage("journal_unavailable"), False
        return (_ResetPage("fold failed") if after else []), False

    if after:
        forward = _forward_page(state, after, limit)
        if forward is None:
            return _ResetPage("cursor not found"), False
        page, more = forward
    elif before:
        # Every cursor page comes from the journal: the render's order is not the
        # journal's, and its head re-serves rows whose originals sit below the
        # cut. See this function's docstring for the measurement.
        page, more = _journal_page(directory, state, before=before, limit=limit)
    else:
        entries = state.render
        page = entries[-limit:] if len(entries) > limit else list(entries)
        more = len(entries) > len(page)
    _mark_local_fork_point(directory, page)
    return page, more


def _image_bytes(record: SessionRecord, entry_id: str, index: int) -> tuple[bytes, str] | None:
    """The image family's resolution: ``_attachment_bytes`` with ``kind="image"``.

    Kept as its own name because the image route and its tests read through
    it; the split changed no image semantics — the walk below still counts
    inline images and store-backed artifacts of kind ``image`` on one shared
    index.
    """
    return _attachment_bytes(record, entry_id, index, "image")


def _retained_image_bytes(
    root: Path, session_id: str, entry_id: str, index: int
) -> tuple[bytes, str] | None:
    from local_operator.session.compression import ArchiveError
    from local_operator.session.media import session_media

    try:
        media = session_media(root, session_id, entry_id, index, "image")
        if media is None:
            return None
        # Use the verified read, not the path: a store object can disappear or
        # change after the resolver checked its digest.
        data = media.read(0, media.total)
    except (ArchiveError, OSError):
        return None
    if len(data) != media.total:
        return None
    # A retained/imported block is not authority to serve a non-image document
    # from the relay's origin. Keep image subtypes for legacy renderer support;
    # the route sandboxes even an SVG if opened as a top-level document.
    mime = media.mime
    if not re.fullmatch(r"image/[a-z0-9][a-z0-9._+-]*", mime, re.IGNORECASE | re.ASCII):
        mime = "application/octet-stream"
    return data, mime


def _attachment_bytes(
    record: SessionRecord, entry_id: str, index: int, kind: str
) -> tuple[bytes, str] | None:
    """Decode the ``index``-th block of ``kind`` on message ``entry_id`` from
    the session's on-disk transcript into raw bytes plus mime type.

    Reads from disk (not the live fold) so it serves attachments from history
    the projection tail dropped as well as recent ones, and reuses the
    transcript's own attachment resolution — the same bytes the model saw (or
    the store digest it referenced). Returns ``None`` for any miss (unknown
    message, out-of-range index, an unknown kind, a reference that no longer
    resolves) so the caller answers a clean 404.

    Runs off the event loop (``asyncio.to_thread`` at the call site): building
    the history rehydrates every message and is not loop-safe work.
    """
    import base64
    import binascii

    from local_operator.harness.types import AttachmentContent, ImageContent, Message
    from local_operator.paths import config_dir
    from local_operator.session.attachments import AttachmentStore

    root = config_dir()
    directory = root / "sessions" / record.session_id
    from local_operator.session import compression

    if not compression.has_transcript(directory):
        return None
    try:
        # Reuse the incremental durable fold cache rather than instantiating a
        # fresh read-only ``Transcript`` and re-parsing the entire JSONL on
        # every image/video/file fetch.
        history = _durable_fold_cache().load(directory).history
    except Exception:  # noqa: BLE001 — an odd transcript serves no image, not a 500
        logger.exception("image fetch: history fold failed for %s", record.session_id)
        return None
    message = next((m for m in history if isinstance(m, Message) and m.id == entry_id), None)
    if message is None:
        # ROW ids, not message ids (QA round 1, Q-1).  A tool row's
        # client-visible id is ``{assistant_message_id}:{call_id}`` on the
        # history fold or ``tc-{call_id}`` on the live fold — the message
        # carrying the RESULT is keyed by ``tool_call_id``, and the result's
        # own message id never reaches a client.  Resolving only the exact id
        # served every unit test (which passed the result id directly) while
        # every real phone fetch 404'd; both row shapes are recovered here so
        # the refs the projection emits are the refs this endpoint answers.
        call_id = ""
        if entry_id.startswith("tc-"):
            call_id = entry_id[3:]
        elif ":" in entry_id:
            call_id = entry_id.rsplit(":", 1)[-1]
        if call_id:
            message = next(
                (
                    m
                    for m in history
                    if isinstance(m, Message) and m.role == "tool" and m.tool_call_id == call_id
                ),
                None,
            )
    if message is None:
        if kind == "image" and index >= 0:
            # Cursor pages can publish rows older than the replay window.
            # Resolve that journal identity within this same admitted session;
            # the retained-media reader also denies explicitly pruned rows.
            return _retained_image_bytes(root, record.session_id, entry_id, index)
        return None
    if not isinstance(message.content, list):
        return None
    # ``index`` is the position among blocks of ``kind`` (what the family's
    # refs walk emits), not among all content blocks — text blocks do not
    # count. THE WALK IS THE CONTRACT with the projection: ``kind="image"``
    # (``projection._image_refs``) counts inline image blocks and output
    # artifacts of kind ``image`` on one shared index; ``kind="video"``
    # (``projection._video_refs``) counts ONLY output artifacts of kind
    # ``video``, in its own index space. Either side changing alone fetches
    # the wrong bytes for every later block.
    if kind == "image":
        blocks = [
            block
            for block in message.content
            if isinstance(block, ImageContent)
            or (isinstance(block, AttachmentContent) and block.kind == "image")
        ]
    elif kind == "video":
        blocks = [
            block
            for block in message.content
            if isinstance(block, AttachmentContent) and block.kind == "video"
        ]
    else:
        return None
    if index < 0 or index >= len(blocks):
        return None
    block = blocks[index]
    if isinstance(block, AttachmentContent):
        # Artifact bytes live in the attachment store, not in the row: the
        # digest is the reference, and a miss (hand-pruned store, session
        # moved without it) is an ordinary 404, never an exception.
        if not block.attachment:
            return None
        store = AttachmentStore()
        desc = store.describe_blob(block.attachment)
        resolved = store.get_bytes(block.attachment)
        if resolved is None:
            return None
        raw, sidecar_mime = resolved
        fallback = "image/png" if kind == "image" else "video/mp4"
        if desc is not None and desc.tier == "lossy":
            return raw, sidecar_mime or fallback
        return raw, block.content_type or sidecar_mime or fallback
    data = block.data
    if not data:
        return None
    try:
        raw = base64.b64decode(data)
    except (binascii.Error, ValueError):
        logger.warning("image fetch: undecodable base64 for %s[%d]", entry_id, index)
        return None
    return raw, block.mime_type or "image/png"


#: A single byte-range (RFC 9110 ``bytes=`` forms): an optional first byte
#: with an optional inclusive last, or the suffix form (``bytes=-N``).
#: Anchored, so a malformed or MULTI-range header (``bytes=0-1,5-6``) does
#: not match and the caller serves the full 200 — the spec's remedy for a
#: Range the server does not honour.
_SINGLE_RANGE = re.compile(r"bytes=(\d*)-(\d*)", re.ASCII)


def _range_window(header: str, size: int) -> tuple[int, int] | Literal["unsatisfiable"] | None:
    """Resolve one ``Range`` header against ``size``.

    Three answers, and each has a different HTTP shape on purpose: the
    inclusive ``(first, last)`` window to serve as 206; ``None`` when there
    is no single satisfiable range to honour (absent, malformed, multi, or
    an inverted pair like ``bytes=5-3`` — all ignored, full 200), and
    ``"unsatisfiable"`` for the one case the spec answers differently: a
    start at or past EOF is a 416, so a media client learns its request was
    refused instead of receiving a whole body it did not ask for.
    """
    match = _SINGLE_RANGE.fullmatch(header.strip())
    if match is None:
        return None
    first_txt, last_txt = match.groups()

    def number(text: str) -> int:
        # HTTP coordinates never need exceed the representation's length.
        # Compare decimal strings before int(): a huge valid Range must yield
        # its normal 206/416, not Python's integer-string-limit ValueError/500.
        digits = text.lstrip("0") or "0"
        ceiling = str(size)
        if len(digits) > len(ceiling) or (len(digits) == len(ceiling) and digits > ceiling):
            return size
        return int(digits)

    if not first_txt and not last_txt:
        return None  # ``bytes=-``: not one of the grammar's forms; ignore.
    if first_txt:
        first = number(first_txt)
        if first >= size:
            return "unsatisfiable"
        if not last_txt:
            return (first, size - 1)
        last = number(last_txt)
        if last < first:
            return None  # An inverted pair is invalid; ignore the header.
        return (first, min(last, size - 1))
    # Suffix form: the LAST N bytes. A suffix at or past EOF is the whole
    # representation (206 with everything), never an error; ``-0`` selects
    # nothing and is unsatisfiable by definition.
    length = number(last_txt)
    if length == 0:
        return "unsatisfiable"
    if length >= size:
        return (0, size - 1) if size > 0 else "unsatisfiable"
    return (size - length, size - 1)


def _inline_ui_frame(
    frame: dict[str, Any], entry: SessionEntry, *, image_grid: bool = False
) -> dict[str, Any]:
    from local_operator.mobile.projection import base_inline_ui_envelope
    from local_operator.session.runtime.inline_ui_egress import (
        _MAX_SIDECAR_BYTES,
        filter_image_grid,
    )

    messages = entry.live_inline_ui()
    if not messages:
        return frame
    # As with the durable page, bound the optional data without clipping its
    # exact text or widget offsets. Prefer the visible tail when both won't fit.
    visible: dict[str, dict[str, Any]] = {}
    envelope = {"version": 1, "messages": visible}
    used = len(json.dumps(envelope, separators=(",", ":")))
    for row in reversed(frame["transcript"]):
        row_id = row["id"]
        if row["kind"] != "assistant" or row_id not in messages:
            continue
        # The subscriber may still hold an older queued projection. Don't
        # join an overlay to a different revision of the same prose row.
        if row["text"].strip() != messages[row_id]["text"].strip():
            continue
        filtered = base_inline_ui_envelope({"version": 1, "messages": {row_id: messages[row_id]}})
        filtered = (
            filter_image_grid({"inline_ui": filtered}, capable=image_grid).get("inline_ui") or {}
        )
        row_envelope = filtered.get("messages", {}).get(row_id)
        if not isinstance(row_envelope, dict) or not row_envelope.get("widgets"):
            # A row whose only placement was image_grid on a non-opted phone
            # renders its ordinary `text` (which already carries `F`).
            continue
        size = len(json.dumps({row_id: row_envelope}, separators=(",", ":"))) - 2
        size += bool(visible)  # comma between entries
        if used + size <= _MAX_SIDECAR_BYTES:
            visible[row_id] = row_envelope
            used += size
    return {**frame, "inline_ui": envelope} if visible else frame


class _DeferredProjectionFrame:
    """Lazy projection serializer queued by ``_fan_out`` into SSE queues.

    Defers ``_projection_frame()`` from 30 Hz runtime pushes to the rate-capped
    (10 Hz) SSE emitter so superseded intermediate frames never pay ``to_json``
    or ``cap_projection_frame``. Holds a shallow copy of ``SessionProjection``
    so later in-place scalar updates (``heartbeat_stale``, ``degraded``,
    ``_apply_status_meta``) cannot mutate a queued snapshot, and memoizes the
    materialized dict so concurrent subscribers share one serialization.
    """

    __slots__ = ("_frame", "_projection", "version")

    def __init__(self, projection: SessionProjection) -> None:
        self._projection: SessionProjection | None = copy.copy(projection)
        self.version: int = projection.version
        self._frame: dict[str, Any] | None = None

    def get(self, key: str, default: Any = None) -> Any:
        if key == "version":
            return self.version
        return self.materialize().get(key, default)

    def materialize(self) -> dict[str, Any]:
        if self._frame is None:
            assert self._projection is not None
            self._frame = _projection_frame(self._projection)
            self._projection = None
        return self._frame


def _fan_out(
    entry: SessionEntry, daemon: "MobileDaemon | None" = None, *, inline_ui_only: bool = False
) -> None:
    """Push a repaint to durable session viewers, never one pid generation."""
    if entry.projection is None:
        return
    queues = (
        daemon.table.session_subscribers.get(entry.record.session_id, set())
        if daemon is not None
        else entry.subscribers
    )
    if not queues:
        # Every live session pushes ~30x/s while streaming and a phone views at
        # most one of them; capping a frame nobody reads is pure loop time
        # under exactly the load that made the phone lag. The re-date inside
        # ``_projection_frame`` is recomputed from its reference at the next
        # serialization, so skipping it here loses nothing.
        return
    if inline_ui_only:
        queues = {queue for queue in queues if isinstance(queue, _InlineUiProjectionQueue)}
        if not queues:
            return
    deferred = _DeferredProjectionFrame(entry.projection)
    for queue in queues:
        item: Any = (
            deferred if isinstance(queue, _LatestProjectionQueue) else deferred.materialize()
        )
        while True:
            try:
                queue.put_nowait(item)
                break
            except asyncio.QueueFull:
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break  # racing consumer drained it; retry the put


class _LatestProjectionQueue(asyncio.Queue[Any]):
    """One pending full snapshot, shared by every producer of projection frames.

    Producers also include disk rebuilds and wake/health repaints, not just
    `_fan_out`. Centralizing replacement here keeps a full slot from dropping
    the final repaint merely because one of those producers cannot retry.
    """

    def __init__(self) -> None:
        super().__init__(maxsize=1)

    def put_nowait(self, item: Any) -> None:
        if self.full():
            previous = self.get_nowait()
            if previous.get("version", 0) > item.get("version", 0):
                item = previous
        super().put_nowait(item)


class _InlineUiProjectionQueue(_LatestProjectionQueue):
    """A phone viewer that opted in to an overlay on its projection snapshots."""


def _latest_projection_frame(queue: "asyncio.Queue[Any]", frame: Any) -> dict[str, Any]:
    """Drain ``queue`` and return the one frame the phone would have ended on.

    Projection frames are FULL snapshots (``SessionProjection``: repaints, never
    deltas), so a superseded frame carries nothing the later one lacks — the
    transcript, the pending card, the attention token and the asks all ride
    every frame whole. That is also why the queue's drop-oldest overflow was
    always safe; this makes the drop deliberate rather than an overflow.

    The pick is the phone's OWN rule, not merely "the last one": within a
    connection the web store and the native client both ignore a frame whose
    ``version`` is lower than the one they hold (``store.ts``
    ``retainProjectionStream``). Folding the drained run with that same
    ``>=`` rule reproduces exactly the frame sequential delivery would have left
    on screen, so a late, lower-versioned durable repaint queued behind a live
    frame cannot win just by arriving last.
    """
    best = frame
    while True:
        try:
            candidate = queue.get_nowait()
        except asyncio.QueueEmpty:
            return best.materialize() if isinstance(best, _DeferredProjectionFrame) else best
        if candidate.get("version", 0) >= best.get("version", 0):
            best = candidate


def heartbeat_stale(
    entry: SessionEntry, *, now: float | None = None, monotonic_now: float | None = None
) -> bool:
    """Whether ``entry``'s owner has gone quiet past ``SESSION_HEALTH_WINDOW_S``.

    True only when BOTH clocks are quiet: the record's ``heartbeat_at`` (wall
    clock, written by the runtime) and ``last_frame_at`` (monotonic, stamped by
    this relay on every frame it receives). A streaming turn starves the beat
    but floods frames, so it reads fresh; an idle runtime sends no frames but
    keeps beating, so it reads fresh too. A record that was never stamped
    (``heartbeat_at <= 0``) is no evidence of answering, the same reading
    ``_advertisable_counts`` gives it.
    """
    wall = time.time() if now is None else now
    mono = time.monotonic() if monotonic_now is None else monotonic_now
    beat = float(getattr(entry.record, "heartbeat_at", 0.0) or 0.0)
    beat_quiet = beat <= 0.0 or wall - beat > SESSION_HEALTH_WINDOW_S
    frame_quiet = (
        entry.last_frame_at is None or mono - entry.last_frame_at > SESSION_HEALTH_WINDOW_S
    )
    return beat_quiet and frame_quiet


def _sync_heartbeat_stale(entry: SessionEntry, daemon: "MobileDaemon") -> None:
    """Publish ``entry``'s health verdict onto its payload, repainting on change.

    Called from every scan pass (``SCAN_INTERVAL_S``), so a verdict lags its
    evidence by at most one scan. Only a TRANSITION fans out: the frame is a
    full snapshot, and re-sending an unchanged one every 2 s would cost every
    watching phone a repaint for nothing. An ended entry or one with no payload
    yet has nothing to publish — ``ended`` outranks the verdict on the phone,
    and a payload-less entry is served a durable rebuild whose ``None`` already
    means "not measured".
    """
    projection = entry.projection
    if entry.ended or projection is None:
        return
    stale = heartbeat_stale(entry)
    if projection.heartbeat_stale is stale:
        return
    projection.heartbeat_stale = stale
    _fan_out(entry, daemon)


def _mirror_dial_health(entry: SessionEntry) -> None:
    """Mirror ``entry.degraded`` onto the payload peers are served.

    THE PHONE READS THE FLAG OFF THE PAYLOAD, not off this entry (mobile UX
    batch 2, U7): the session view renders its "not answering" strip from
    ``projection.degraded``, and a dial that drops while a phone watches must
    make the next frame say so — the reader loop's ``_fan_out`` sends what
    ``entry.projection`` holds, so it has to hold the truth. The next live
    frame clears the flag again (``incoming.degraded = False`` arrives with
    every projection), so a mirror never outlives a working socket.
    """
    if entry.projection is not None:
        entry.projection.degraded = bool(entry.degraded)


def _spawn_watched_runtime(
    loop: asyncio.AbstractEventLoop,
    exited: asyncio.Future[int],
    argv: list[str],
    *,
    spare: standby.OnDemandStandby,
    **kwargs: Any,
) -> Any:
    """Spawn a phone-started runtime disclaimed, and park ONE thread on its exit.

    WHY A THREAD: ``spawn_disclaimed`` returns a ``Popen`` or ``DisclaimedProcess``
    with a blocking ``wait``. ``create_subprocess_exec`` used to give two things for
    free: an awaitable exit, which ``_spawn_session`` races against readiness, and a
    reap through asyncio's child watcher. Without a waiter, a detached child that
    exits after the relay stopped watching (a timed-out start the relay must not
    signal, or a runtime's normal idle exit) stays ``<defunct>`` under a relay that
    lives for weeks. That is the leak ``launch._harvest_on_exit`` was written for.
    One daemon thread parked on ``wait()`` covers both: it reaps the child whatever
    the outcome of the start, and it resolves ``exited`` for the race. Not
    ``SIGCHLD``/``waitpid(-1)``, which are process-wide and could steal another
    child's status (same reasoning as ``_harvest_on_exit``).

    The thread starts INSIDE this function, which runs under ``asyncio.to_thread``,
    so a caller cancelled while the spawn is in flight still leaves its child
    reaped. The future is resolved through ``call_soon_threadsafe``, and only if it
    is still pending, so a finished start's cancelled future, or a closed loop,
    cannot make the reaper raise.
    """
    from local_operator.paths import config_dir

    # Unlike a prompt continuation, explicit Start/Resume has no operator
    # handoff and uses detached stdio. Keep both facts identical on adoption.
    process = spare.try_adopt(config_dir(), sys.executable, kwargs["env"], None, None)
    try:
        if process is None:
            process = spawn_disclaimed(argv, **kwargs)
    except DeadBootstrapError as exc:
        # Legacy start/resume can forward the exception text to the phone.
        from local_operator.session.runtime.launch import RuntimeStartupError

        raise RuntimeStartupError.dead_bootstrap() from exc

    def resolve(code: int) -> None:
        if not exited.done():
            exited.set_result(code)

    def reap() -> None:
        code = process.wait()
        try:
            loop.call_soon_threadsafe(resolve, code)
        except RuntimeError:  # loop closed: nobody is racing the exit any more
            pass

    threading.Thread(target=reap, name=f"reap-phone-{process.pid}", daemon=True).start()
    return process


# ---------------------------------------------------------------------------
# The daemon
# ---------------------------------------------------------------------------


class MobileDaemon:
    def __init__(
        self,
        *,
        port: int = DEFAULT_PORT,
        password: str | None = None,
        dial_registrants: bool = True,
        push_worker: PushWorker | None = None,
        push_lane: PushLane | None = None,
        push_lane_factory: Callable[[], PushLane | None] | None = None,
        table: SessionTable | None = None,
    ) -> None:
        self.port = port
        self.password = password
        # Injectable because the push lane is built BEFORE the daemon (service
        # ``amain``) and needs this table's ``listing_unread_count`` at
        # construction: the service makes the table, hands its reader to the
        # lane and the table itself here, so both read one snapshot.
        self.table = table if table is not None else SessionTable()
        #: Subscribers to ``/api/config/events`` (wave-5 slice D, the relay's
        #: half of the settings doorbell): one queue per open SSE response.
        #: Doorbell-style — a watcher listener hands the change over, the
        #: generator re-resolves and stamps when it drains. Mirrors
        #: ``table.list_subscribers``.
        self.config_subscribers: set[asyncio.Queue[Any]] = set()
        #: The fan-out listener's unsubscribe for that channel, held so the
        #: LAST subscriber can let go of the fan-out. The watcher itself is
        #: the process-wide singleton (``config_watch.process_watcher``) and is
        #: deliberately never stopped here: ``service.amain`` starts it for
        #: display-following anyway, and its idle cost is the one stat per 2 s
        #: the module already budgets for across 50 processes.
        self._config_unsubscribe: Callable[[], None] | None = None
        # Push/ack-sync S5: the emit loop's host, and ``None`` on every machine
        # that has not armed one. The worker is INJECTED rather than built here
        # because its transport is the cloud's (S7), and the transport is the
        # one thing this process cannot mint: until it exists, nothing in the
        # product constructs a worker, and the seam is how a deployment — or a
        # test — arms one. ``_scan_once`` ticks it when it is set.
        self.push_worker = push_worker
        # S7: the armed cloud lane (``push_transport.build_push_lane``), built by
        # ``service.amain`` only when this machine has a Radient tunnel. It
        # brings its own worker, which wins over a bare injected one, and it is
        # what the heartbeat and the register forward reach. ``None`` keeps the
        # pre-S7 behaviour exactly (ADR §2.4).
        self.push_lane = push_lane
        if push_lane is not None:
            self.push_worker = push_lane.worker
        # Late arming (follow-up to #3875): ``lop tunnel create`` after the
        # daemon started used to leave push dark until a restart, because the
        # lane was only ever built in ``service.amain``. With a factory (the
        # same ``build_push_lane`` gating: live tunnel id, integer credential
        # id, not revoked; ``service.amain`` passes none to a no-dial observer)
        # the scan retries the build while no lane exists. ``None`` — every
        # test and every embedder that did not ask for it — never reads the
        # tunnel config from the scan.
        self._push_lane_factory = push_lane_factory
        self._push_lane_tried_at: float | None = None
        #: The attention revision the push count's listing snapshot was last
        #: rebuilt at (``_refresh_push_count``); ``None`` forces the first one.
        self._push_count_revision: Any = None
        # Stamp the build THIS process loaded, before any lazy import can meet a
        # replaced tree: every later comparison in ``_log_import_failure`` is
        # against this value.
        _boot_build()
        # False makes this daemon a READ-ONLY observer of the record directory:
        # it lists sessions and serves durable folds, but never dials a
        # registrant's control socket and never reaps a stale claim. A second
        # daemon on the same machine MUST run this way: a registrant admits at
        # most ONE daemon connection, so a secondary dial would evict the
        # production daemon's live bridge mid-session. Set via
        # ``LO_MOBILE_NO_DIAL=1`` (see ``service.amain``).
        self.dial_registrants = dial_registrants
        # Per-session "last seen by phone" state lives on the table (the merge
        # reads it per row); the daemon's ``seen_store`` property delegates to
        # it so the /seen endpoint and the verdict share one lazily-created
        # store.
        # The session repaint carries only roster summaries. Full child state is
        # retained separately and fetched for the active route, otherwise one
        # busy descendant makes every root token repaint resend every transcript.
        # Dict insertion order is the LRU clock for projection/detail cache
        # units. A detail route must live exactly as long as the projection that
        # advertises it, never under an independent bound.
        self.subagent_details: dict[tuple[str, str], dict[str, Any]] = {}
        self._pending_reqs: dict[tuple[int, Any], asyncio.Future[dict[str, Any]]] = {}
        self._dial_tasks: dict[int, asyncio.Task[None]] = {}
        self._slash_commands: dict[str, list[dict[str, Any]]] = {}
        # A session route outlives every process generation. Retain its latest
        # repaint so an open phone remains a normal conversation while idle.
        self.session_projections: dict[str, SessionProjection] = {}
        # ProjectionFold versions restart at zero with every owner. Ordering is
        # deliberately NOT part of the bounded payload cache: an open route or
        # live registrant may outlive cache pressure, and its browser has already
        # observed this epoch. The ledger is retired only after payload, process,
        # and subscriber ownership are all gone.
        self._projection_generations: dict[str, _ProjectionGeneration] = {}
        self._wake_settle_tasks: dict[str, asyncio.Task[None]] = {}
        # In-flight phone prompt wakes by (session_id, command_id): the strong
        # reference that keeps each delivery alive past its HTTP request, and
        # the join point that makes a same-id retry wait on it instead of
        # engaging twice (see ``_prompt_wake``).
        self._prompt_wakes: dict[tuple[str, str], _PromptWake] = {}
        # Durable bookkeeping the scan loop starts but must not wait for (the
        # restart attention sweep, discovered-death classification): strong
        # references until each finishes, since the loop holds tasks weakly.
        self._scan_side_tasks: set[asyncio.Future[Any]] = set()
        # Per session id: the start task's "child spawned" signal (see
        # ``spawn_session``'s ``on_spawned``).
        self._session_spawned: dict[str, asyncio.Future[int]] = {}
        # Strong references to resumes answered before readiness, until their
        # start settles (``_resume_answering_on_spawn``).
        self._early_resumes: set[asyncio.Future[Any]] = set()
        #: The tag marker this daemon last PUBLISHED to the list stream (or
        #: adopted on its first scan pass). Deliberately separate from the
        #: table's ``_tags_token``, which any read path may advance by
        #: rebuilding the projection: a read that consumed a change must not
        #: make the watcher believe the change was already announced
        #: (QA round 1, Q-1). ``None`` until the first pass.
        self._tags_notified: tuple[Any, ...] | None = None
        #: ``session.temporary.change_token`` as last PUBLISHED by
        #: :meth:`refresh_temporary_if_changed`; ``None`` until the first pass.
        self._temporary_notified: tuple[Any, ...] | None = None
        self._phone_attaches: dict[str, AttachClient] = {}
        self._phone_generations: dict[str, tuple[int, str]] = {}
        self._phone_attach_tasks: dict[str, asyncio.Task[None]] = {}
        self._phone_handoffs: dict[str, asyncio.TimerHandle] = {}
        #: Conversations whose LAST phone stream closed less than
        #: ``PHONE_VIEW_GRACE_S`` ago, keyed to the timer that finishes the
        #: release. While a session is here it is still VIEWED for every
        #: decision that asks "is a phone looking?" (``phone_viewing``), so a
        #: reconnect inside the window resumes the same attach client and the
        #: runtime's watch count without a teardown or a redial.
        self._phone_view_graces: dict[str, asyncio.TimerHandle] = {}
        self._session_starts: dict[str, asyncio.Task[int]] = {}
        self._standby = standby.OnDemandStandby()
        #: In-flight wakes for a signed ask answer (``wake_for_ask_answer``).
        self._answer_wakes: dict[str, asyncio.Task[None]] = {}
        # The daemon's display-settings subscription (see
        # :meth:`watch_display_settings`); ``None`` until attached.
        self._display_watch_unsubscribe: Callable[[], None] | None = None
        # The ``asks.lapsed_visible_for`` subscription (see
        # :meth:`watch_ask_visibility`) and the repaints it has in flight, held
        # so a task is never garbage-collected mid-fold.
        self._ask_visibility_unsubscribe: Callable[[], None] | None = None
        self._ask_visibility_repaints: set[asyncio.Task[None]] = set()
        # The display-state generation: bumped by the follower's clear for
        # every ``display.*`` change a running daemon sees (see
        # ``watch_display_settings``). A fold site reads it BEFORE its fold
        # hops off-loop and hands it to ``capture_subagent_details``; a capture
        # stamped older than the current value is refused, because a fold that
        # straddled the clear would otherwise re-insert the very pre-flip
        # payload the clear just dropped (QA round 3, Q2). Loop-thread only,
        # like every ``session_projections`` mutation.
        self.display_generation = 0
        #: The transfer route's receipt journal (``transfer_receipts.py``),
        #: created lazily by :meth:`transfer_receipts` so ``config_dir()``
        #: resolves at first use — tests patch the root after building the
        #: daemon, the same reason ``SessionTable.seen_store`` is lazy.
        self._transfer_receipts: TransferReceipts | None = None
        self._start_receipts: StartReceipts | None = None
        # Single-flight background tasks for detached push tick / heartbeat so
        # slow outbound push network calls never stall the 2 s registry scan.
        # Single-flight detached push maintenance task (worker tick followed
        # sequentially by credentials heartbeat) so slow outbound push HTTP
        # calls never stall the 2 s registry scan loop while preserving ADR
        # §3.2 literal 3 ordering.
        self._push_maintenance_task: asyncio.Task[None] | None = None

    def transfer_receipts(self) -> TransferReceipts:
        """The one :class:`TransferReceipts` for this daemon's config root.

        Lazy, and for the reason ``seen_store`` states: the store resolves
        ``config_dir()`` at first use, so a test (or a relocated root) that
        patches the path after the daemon was built gets the store it means.
        """
        if self._transfer_receipts is None:
            from local_operator.paths import config_dir

            self._transfer_receipts = TransferReceipts(config_dir())
        return self._transfer_receipts

    def start_receipts(self) -> StartReceipts:
        """Resolve the owner-private root lazily, exactly like transfer receipts."""
        if self._start_receipts is None:
            from local_operator.paths import config_dir

            self._start_receipts = StartReceipts(config_dir())
        return self._start_receipts

    async def wake_for_ask_answer(self, session_id: str, ask_id: str) -> None:
        """Bring a stopped conversation up so a phone can SIGN an answer to its ask.

        WHY BEFORE THE ANSWER. Answering a stopped conversation already wakes it, but
        a signature needs a challenge first, minted on the connection the answer will
        arrive on. So the same engage (``engage_runtime`` with an ``AskErrand``, the
        one arbitration point) runs one step earlier, and then the relay adopts the
        runtime the way it adopts any started session, which is what puts its OWN
        connection there. The handoff lease (``PHONE_HANDOFF_S``) outlives the
        challenge, so an otherwise unwatched runtime does not exit before the answer.

        ONE WAKE PER CONVERSATION, and it outlives the request: concurrent callers
        and a retry after a timeout join the task in flight (``spawn_session``'s
        rule). THIS CALL waits ``SESSION_START_TIMEOUT_S`` and then raises
        ``TimeoutError`` with the wake still running; otherwise it raises whatever the
        engage refused with. The caller has checked the ask.
        """
        task = self._answer_wakes.get(session_id)
        if task is None:
            task = asyncio.create_task(self._wake_for_ask_answer(session_id, ask_id))
            self._answer_wakes[session_id] = task

            def finished(done: asyncio.Task[None]) -> None:
                if self._answer_wakes.get(session_id) is done:
                    self._answer_wakes.pop(session_id, None)
                if not done.cancelled():
                    done.exception()  # retrieve failure even if every caller left

            task.add_done_callback(finished)
        async with asyncio.timeout(SESSION_START_TIMEOUT_S):
            await asyncio.shield(task)

    async def _wake_for_ask_answer(self, session_id: str, ask_id: str) -> None:
        from local_operator.paths import config_dir
        from local_operator.session.runtime.launch import AskErrand, engage_runtime

        started = time.monotonic()

        async def engage() -> str:
            await engage_runtime(
                session_id,
                "",
                AskErrand(ask_id=ask_id),
                config_dir=config_dir(),
                # The BOOT deadline, not the request's: one boot in ten takes longer
                # than a request may wait (the figures at PROMPT_WAKE_DEADLINE_S), and
                # ending the wake with the request would leave a retry nothing to join.
                deadline_s=PROMPT_WAKE_DEADLINE_S,
            )
            # Armed BEFORE the adoption: the viewer that holds residency attaches only
            # for a conversation a phone wants, and one answering from a notification
            # has no stream open to say so.
            self._arm_phone_handoff(session_id)
            if await self.recover_started_session(session_id) is None:
                raise TimeoutError("the conversation stopped again before it could be reached")
            return ""

        # The claim is kept on failure for the cold answer's reason: the runtime may
        # exist and only be late, and the settle scan clears a claim it can refute.
        await _engage_and_publish(self, session_id, engage, keep_claim_on_failure=True)
        logger.info("phone ask signature: woke %s in %.1fs", session_id, time.monotonic() - started)

    async def recover_started_session(self, session_id: str) -> int | None:
        """Adopt a verified exact owner, never speculate a second constructor.

        A pending receipt survived an unknown crash edge. Absence of a record
        is not proof that the first constructor did not start or is not still
        booting, so this path deliberately never calls ``spawn_session``.
        """
        from local_operator.mobile.attach_client import find_runtime_record
        from local_operator.paths import config_dir

        record, _ = await asyncio.to_thread(find_runtime_record, config_dir(), session_id)
        if record is None:
            return None
        try:
            async with asyncio.timeout(SESSION_START_TIMEOUT_S):
                await self._prepare_phone_record(record)
            self._arm_phone_handoff(session_id)
            return record.pid
        except BaseException:
            self.release_phone_view(session_id)
            raise

    def watch_display_settings(self) -> None:
        """Make this daemon's folds follow ``display.*`` writes from other processes.

        THE cross-process invalidator for the daemon half of the phone
        (design review round 1 on #1746, D1/D2). The daemon reads display
        flags through the process-cached reader (``tui.settings``), whose
        invalidators are a same-process write and a config-watch subscription
        — and nothing in ``mobile/`` started one, so a running daemon kept
        the value from its first read, and ``/history`` kept a pre-flip render
        in the durable fold cache (which re-derives its render only when the
        transcript GROWS, never on a flag change), until a restart. The
        retained per-route projections are the same class of stale payload
        (QA round 2, Q1: a route the phone had viewed live kept re-serving
        them on every reconnect): the callback below drops BOTH.

        Called once at boot from ``service.amain``, on the daemon's own loop.
        Idempotent; degrades to the old behaviour (restart to apply) when
        there is no running loop or the watcher cannot start — serving
        history must not depend on a watcher.
        """
        if self._display_watch_unsubscribe is not None:
            return
        try:
            from local_operator.config_watch import process_watcher
            from local_operator.paths import config_dir
            from local_operator.tui.settings import follow_display_settings

            watcher = process_watcher(config_dir())
            watcher.start(asyncio.get_running_loop())

            def _drop_display_derived_state() -> None:
                # The settings reload alone is not enough, twice over.
                # 1. A cached fold's ``render`` is re-derived only on
                # transcript growth, so the phone's scroll-back pages would
                # serve the pre-flip rows until an unrelated append (D2).
                # ``invalidate_all`` costs one full fold per session on its
                # next open — rare, and the fold is the thing that must be
                # RIGHT.
                cache = _DURABLE_FOLD_CACHE
                if cache is not None:
                    cache.invalidate_all()
                # 2. ``session_projections`` retains the last repaint per route
                # so a reconnect renders immediately without a fold — and the
                # stale branch of ``capture_subagent_details`` re-serves that
                # exact object whenever a fresh durable fold loses against the
                # route's generation ledger, so a route the phone had VIEWED
                # kept republishing its pre-flip rows on every reconnect until
                # a restart (QA round 2, Q1). Dropped, the next seed
                # rematerializes at the retained epoch from the fresh fold
                # (that branch is built to tolerate a missing retained
                # payload), and one repaint rebuilds the summary for a
                # still-live route. Loop-thread-only state: listener fan-out
                # runs on the loop thread (ConfigWatcher's threading
                # contract), the same thread as every other mutation, so this
                # needs no lock. ``subagent_details`` deliberately stays: a
                # child transcript is never carried in it (``transcript=[]``
                # on the wire; the drill-in history reads the child's dir
                # through the fold cache above), and nothing else in it is
                # cross-session content. The generation ledgers stay too —
                # they are ordering, not payload, and they are what keeps an
                # open browser's observed epoch monotonic across the flip.
                self.session_projections.clear()
                # 3. Stamp the drop: a fold already in flight began before this
                # clear (its worker hop left the loop free), so its capture must
                # not land as the retained payload — it carries the pre-flip
                # frame the clear just dropped (QA round 3, Q2; the stamp check
                # is in ``capture_subagent_details``).
                self.display_generation += 1

            self._display_watch_unsubscribe = follow_display_settings(
                watcher, also=_drop_display_derived_state
            )
        except Exception:  # noqa: BLE001 — a missing invalidator costs a restart, not the boot
            logger.warning("display settings follower could not be attached", exc_info=True)

    def watch_ask_visibility(self) -> None:
        """Repaint open STOPPED-conversation screens when ``asks.lapsed_visible_for``
        changes (decision D9; QA round 1, Q1/Q3).

        A live session repaints itself: its runtime republishes on the change
        (``Session._apply_config_change``). A stopped one has no runtime, so its
        screen is a durable fold this daemon built, and nothing re-folded it on a
        setting change — an open screen kept the old rows until it reconnected.
        This follower re-folds each WATCHED stopped screen (a route with an SSE
        subscriber and no live entry) through the stamped capture and pushes the
        frame, the same path the scan uses for a session that just ended.
        Unwatched routes need nothing: their next open folds fresh.

        Called once at boot from ``service.amain`` beside
        :meth:`watch_display_settings`, on the daemon's loop. Idempotent; a
        watcher that cannot start leaves the old behaviour (correct on reopen).
        Not covered, deliberately: a window EDGE passing with no setting change
        while a stopped screen stays open (no daemon-side timer; the same gap as
        a deadline passing there, deferred on #2465 as R6).
        """
        if self._ask_visibility_unsubscribe is not None:
            return
        try:
            from local_operator.config_watch import process_watcher
            from local_operator.paths import config_dir

            watcher = process_watcher(config_dir())
            watcher.start(asyncio.get_running_loop())

            def _on_change(change: Any) -> None:
                changed = getattr(change, "changed_keys", None) or ()
                if "asks.lapsed_visible_for" not in changed:
                    return
                # Listener fan-out runs on the loop thread (ConfigWatcher's
                # contract), so these tables are read and mutated here unlocked
                # and the folds hop off-loop inside the capture.
                #
                # DROP EVERY STOPPED ROUTE'S RETAINED PAYLOAD FIRST, watched or
                # not (review round 2, R2-1). A conversation this daemon watched
                # die carries a TERMINAL ledger from the scan's capture, and
                # ``capture_subagent_details`` re-serves the retained frame for
                # every later non-terminal capture of it (``state.terminal and
                # not terminal``) — the old rows, on the open stream and on
                # reopen alike. With the payload gone, the same capture takes
                # the ``durable_rematerialize`` branch: the fresh fold at the
                # retained epoch, ended receipt kept. Live routes are left
                # alone; their runtime republishes on the change itself.
                for session_id in list(self.session_projections):
                    if _entry_for_session(self, session_id) is None:
                        self.session_projections.pop(session_id, None)
                # Stamp the drop, as the display follower does: a durable fold
                # already in flight was folded with the OLD window, and its
                # capture must not land as the retained payload just dropped.
                self.display_generation += 1
                for session_id in list(self.table.session_subscribers):
                    if _entry_for_session(self, session_id) is not None:
                        continue
                    task = asyncio.ensure_future(self._repaint_stopped_screen(session_id))
                    self._ask_visibility_repaints.add(task)
                    task.add_done_callback(self._ask_visibility_repaints.discard)

            self._ask_visibility_unsubscribe = watcher.subscribe(_on_change)
        except Exception:  # noqa: BLE001 — a missing follower costs a reopen, not the boot
            logger.warning("ask visibility follower could not be attached", exc_info=True)

    async def _repaint_stopped_screen(self, session_id: str) -> None:
        """Re-fold one watched stopped screen and push the frame to its subscribers."""
        try:
            # A RETAINED PAYLOAD PREDATES THE CHANGE THAT ASKED FOR THIS REPAINT, and
            # the generation fence serves it straight back: for a session whose death
            # this daemon already captured, ``capture_subagent_details`` answers
            # ``state.terminal and not terminal`` with the retained frame rather than
            # a fold — correct for a repaint that is only a re-send, wrong for one
            # that follows a write, where that frame is the frame from BEFORE the
            # write. The visibility follower drops the payload for the same reason
            # before it schedules this repaint; doing it here makes the repaint mean
            # what its name says for every caller. The generation LEDGER stays (it is
            # what republishes the fresh fold at the retained epoch, and what a live
            # owner's next frame advances).
            self.session_projections.pop(session_id, None)
            # The SSE route's own rule for the ended receipt (U7): a stopped
            # screen is ended iff an ended entry for it exists.
            ended = any(
                candidate.ended and candidate.record.session_id == session_id
                for candidate in self.table.entries.values()
            )
            projection = await self._capture_durable_projection(session_id, ended=ended)
        except Exception:  # noqa: BLE001 — a failed repaint leaves the reopen path correct
            logger.debug("ask visibility repaint failed for %s", session_id, exc_info=True)
            return
        if projection is None:
            return
        frame = _projection_frame(projection)
        for queue in self.table.session_subscribers.get(session_id, set()):
            try:
                queue.put_nowait(frame)
            except asyncio.QueueFull:
                try:
                    queue.get_nowait()
                    queue.put_nowait(frame)
                except asyncio.QueueEmpty:
                    pass

    # -- the relay's config channel (wave-5 slice D) -----------------------

    def attach_config_subscriber(self, queue: "asyncio.Queue[Any]") -> None:
        """Register one ``/api/config/events`` queue; first-in starts the fan-out.

        The watcher is the process-wide ``config_watch`` singleton, started at
        boot for display-following — the same stat-poll every sibling process
        uses on this machine — so the relay's language is resolved from the
        SAME file through the SAME resolver as every other surface: no second
        truth and no replay.
        """
        self.config_subscribers.add(queue)
        if self._config_unsubscribe is None:
            try:
                from local_operator.config_watch import process_watcher
                from local_operator.paths import config_dir

                watcher = process_watcher(config_dir())
                watcher.start()  # idempotent; boot already did it in the normal path
                self._config_unsubscribe = watcher.subscribe(self._fan_out_config_change)
            except Exception:  # noqa: BLE001 — a dead fan-out costs live updates, not the stream
                logger.warning("config subscriber could not be attached", exc_info=True)

    def detach_config_subscriber(self, queue: "asyncio.Queue[Any]") -> None:
        """Last-out releases the fan-out (the watcher itself stays; see ``__init__``)."""
        self.config_subscribers.discard(queue)
        if not self.config_subscribers and self._config_unsubscribe is not None:
            self._config_unsubscribe()
            self._config_unsubscribe = None

    def _fan_out_config_change(self, change: Any) -> None:
        """One change to every open stream; a full queue drops the EXTRA change.

        Called on the loop thread, synchronously (``config_watch``'s listener
        contract). Dropping is safe: the next frame carries the then-current
        resolved language either way, and ``changed_keys`` is advisory.
        """
        for queue in list(self.config_subscribers):
            try:
                queue.put_nowait(change)
            except asyncio.QueueFull:
                continue

    def _projection_route_owned(self, session_id: str) -> bool:
        """Whether an epoch can still be observed by a process or browser."""
        return self.phone_viewing(session_id) or any(
            entry.record.session_id == session_id and not entry.ended
            for entry in self.table.entries.values()
        )

    @property
    def seen_store(self):
        """The persisted seen-state store — delegates to the table so the
        /seen endpoint and the summaries verdict share one instance."""
        return self.table.seen_store

    def _prune_projection_generation(self, session_id: str) -> None:
        """Retire ordering only when no durable in-memory route can emit again."""
        if session_id in self.session_projections or self._projection_route_owned(session_id):
            return
        self._projection_generations.pop(session_id, None)

    def capture_subagent_details(
        self,
        projection: SessionProjection,
        *,
        record: SessionRecord | None = None,
        terminal: bool = False,
        display_generation: int | None = None,
    ) -> SessionProjection:
        """Cache full descendant state and return a lightweight aggregate copy.

        ``SessionRecord.started_at`` plus its per-registration control key forms
        the process birth identity: PID alone can be reused, while the key is
        regenerated for every registrant. The birth timestamp orders replacements;
        a bounded retired set fences a late predecessor even on a clock collision.

        ``display_generation`` is the stamp a fold site read BEFORE its fold
        hopped off-loop (:meth:`_capture_durable_projection`). ``None`` means the
        projection was computed on the loop (a live frame or a synchronous fold),
        where no display clear can have interleaved.
        """
        session_id = projection.session_id
        if display_generation is not None and display_generation != self.display_generation:
            # The fold this capture was built from began before the follower's
            # last clear: re-inserting it here — or letting the missing-payload
            # branch below re-materialize it — would resurrect the pre-flip
            # payload the clear just dropped, and a dead retained route would
            # then re-serve it on every reconnect (QA round 3, Q2). The fold
            # site recomputes for the current state where that is honest; a
            # recompute that raced ANOTHER clear lands here too and serves no
            # frame rather than retaining the stale payload.
            raise _StaleProjection
        previous_projection = self.session_projections.get(session_id)
        state = self._projection_generations.get(session_id)
        retained_recapture = projection is previous_projection
        identity = (
            (record.pid, record.started_at, record.control_key) if record is not None else None
        )
        started_at = record.started_at if record is not None else None
        generation_changed = False

        if previous_projection is not None and retained_recapture:
            # Wake and reconnect deliberately republish this stripped object. It
            # is already stamped with the daemon epoch and cannot be a new frame.
            self.session_projections.pop(session_id)
            self.session_projections[session_id] = previous_projection
            return previous_projection

        if state is not None and identity is not None and identity != state.identity:
            if identity in state.retired or (
                state.started_at is not None
                and started_at is not None
                and started_at < state.started_at
            ):
                # A predecessor socket may still have a decoded frame queued when
                # its replacement registers. Payload eviction must not make that
                # stale identity publishable; its caller drops the fenced frame.
                if previous_projection is None:
                    raise _StaleProjection
                self.session_projections.pop(session_id)
                self.session_projections[session_id] = previous_projection
                return previous_projection
            generation_changed = True
        elif state is not None and identity is not None and state.identity is None:
            # A disk-only repaint has no process identity. The first registrant is
            # authoritative even when its ProjectionFold counter starts lower.
            generation_changed = True

        # A durable fold carries no process identity (``record is None``). It is a
        # reconstruction of the session from disk, never a live registrant frame,
        # so it can never reopen or advance a generation — it only republishes the
        # retained epoch the browser already observed. This is the seam the whole
        # lifecycle contract turns on: an evicted payload on a still-owned route
        # must rematerialize here, while a genuine late predecessor frame (which
        # DOES carry its identity) stays fenced below.
        durable_rematerialize = False
        if state is not None and not generation_changed:
            stale = (
                (state.terminal and not terminal)
                or (terminal and state.terminal and projection.version <= state.local_version)
                or (not terminal and projection.version < state.local_version)
            )
            if stale:
                if previous_projection is not None:
                    self.session_projections.pop(session_id)
                    self.session_projections[session_id] = previous_projection
                    return previous_projection
                if identity is None:
                    # Payload cache pressure evicted this route's only payload
                    # while its generation ledger survived (a live/subscribed or
                    # durably reconstructable route keeps it). Rebuild the payload
                    # at the retained epoch instead of fencing detail/history/SSE
                    # reconstruction to an HTTP 500. Only a truly-gone session —
                    # whose ledger was already pruned — reaches ``state is None``.
                    durable_rematerialize = True
                else:
                    # A predecessor socket frame whose payload is gone: it must
                    # not become publishable, so its caller drops the fenced frame.
                    raise _StaleProjection

        if state is None:
            epoch = projection.version
            offset = 0
        elif durable_rematerialize:
            # Republish at exactly the observed epoch; the generation ledger is
            # left intact so a subsequent live owner frame still advances it.
            epoch = state.epoch
            offset = state.offset
        elif generation_changed or terminal:
            epoch = max(state.epoch + 1, projection.version)
            offset = epoch - projection.version
        else:
            offset = state.offset
            epoch = offset + projection.version

        retired = state.retired if state is not None else ()
        if generation_changed and state is not None and state.identity is not None:
            # A socket can only race a small number of replacements. Bounding the
            # fence avoids turning a frequently resumed route into an append-only
            # process history while still covering every plausible late frame.
            retired = (*retired, state.identity)[-8:]
        # A durable rematerialization only rebuilds the evicted payload; it must
        # leave the ledger's fencing fields exactly as the last live owner set
        # them. Writing the low durable version into ``local_version`` (or
        # clearing ``terminal``) would open a window for a genuine late old frame.
        self._projection_generations[session_id] = _ProjectionGeneration(
            identity=identity if identity is not None else (state.identity if state else None),
            started_at=(
                started_at if started_at is not None else (state.started_at if state else None)
            ),
            retired=retired,
            local_version=(
                state.local_version if durable_rematerialize and state else projection.version
            ),
            offset=offset,
            epoch=epoch,
            terminal=(state.terminal if durable_rematerialize and state else terminal),
        )
        # Root transcript and todo state are immutable during this call; copying
        # only descendant rows avoids duplicating the whole repaint per token.
        summary = copy.copy(projection)
        summary.subagents = copy.deepcopy(projection.subagents)
        summary.version = epoch
        # Reinsert on every repaint so active/reconnected routes are most recent.
        self.session_projections.pop(session_id, None)
        self.session_projections[session_id] = summary
        while len(self.session_projections) > MAX_RETAINED_SESSION_PROJECTIONS:
            expired = next(iter(self.session_projections))
            self.session_projections.pop(expired, None)
            for key in [key for key in self.subagent_details if key[0] == expired]:
                self.subagent_details.pop(key, None)
            self._prune_projection_generation(expired)
        # Every summary published in the roster must resolve through the detail
        # route. The process already bounds concurrent jobs; settled lineage is
        # intentionally durable, so a second arbitrary 256-row cache bound made
        # older rendered rows deterministic 404s in long-lived sessions.
        published_ids = {row.job_id for row in projection.subagents}
        for key in [
            key
            for key in self.subagent_details
            if key[0] == session_id and key[1] not in published_ids
        ]:
            self.subagent_details.pop(key, None)
        for row, summary_row in zip(projection.subagents, summary.subagents, strict=True):
            key = (session_id, row.job_id)
            incoming = row.to_json()
            existing = None if generation_changed else self.subagent_details.get(key)
            if existing is not None:
                # Summary fields are real lifecycle updates even when empty.
                # Detail-only empties are ambiguous after projection stripping,
                # so only nonempty values replace the richer cached payload.
                for field in ("prompt", "launch_message_id", "transcript", "todos"):
                    if not incoming[field]:
                        incoming[field] = existing.get(field, incoming[field])
                if retained_recapture:
                    # Only the retained aggregate is known to have had these
                    # lifecycle payloads stripped. A fresh host repaint owns
                    # empty values too, which clears stale terminal outcomes
                    # when a child is resumed or settles without result text.
                    for field in ("result_text", "error_text"):
                        if not incoming[field]:
                            incoming[field] = existing.get(field, incoming[field])
                if row.status == "completed":
                    incoming["error_text"] = ""
                elif row.status == "failed":
                    incoming["result_text"] = ""
                elif not retained_recapture:
                    incoming["result_text"] = ""
                    incoming["error_text"] = ""
            incoming["version"] = epoch
            self.subagent_details[key] = incoming
            # The aggregate needs enough to paint and route rows, not the launch
            # prompt or terminal payload. Those can each be many kilobytes and
            # belong to selected detail exactly like transcript and todos.
            summary_row.prompt = ""
            summary_row.launch_message_id = ""
            summary_row.result_text = ""
            summary_row.error_text = ""
            summary_row.transcript = []
            summary_row.todos = []
        return summary

    async def _capture_durable_projection(
        self,
        session_id: str,
        *,
        record: SessionRecord | None = None,
        terminal: bool = False,
        ended: bool = False,
        degraded: bool = False,
        live_pid: int = 0,
    ) -> SessionProjection | None:
        """Fold ``session_id`` from disk, then capture it for a phone route.

        THE STAMPED fold site for the hops that leave the loop. A fold runs in a
        worker thread (``asyncio.to_thread``), so the loop is free while it runs
        and the display follower's clear (``watch_display_settings``) can land
        mid-fold. Without the stamp, the resumed fold is captured against the
        cleared state and the missing-payload branch re-materializes exactly the
        pre-flip payload the clear just dropped; a dead retained route then
        re-served that frame on every reconnect (QA round 3, Q2). The generation
        is read BEFORE the fold starts and handed to the capture; a fold that
        straddled a clear is recomputed ONCE for the state the flip established.
        A recompute that straddles another clear is refused by the capture's own
        stamp check and this returns ``None`` — the caller serves no frame
        rather than retaining a payload the follower has already dropped.

        ``ended``/``degraded`` are the CALLER's knowledge about the session's
        life (mobile UX batch 2, U7): a death the scan just proved, a dial the
        relay cannot raise. The fold itself has no opinion — a disk rebuild
        alone is not evidence about a process — so the flags ride the repaint
        the caller is building, set before the capture so its summary carries
        them. ``live_pid`` is the same kind of knowledge (agent review round 1,
        M2): the pid of a LIVE entry whose first payload has not landed yet.
        The fold's own ``pid`` is 0, and 0 is the header dot's "no running
        owner" rung, so a phone opening a session it just started would paint
        it grey with a Resume offer until the dial's welcome arrived. 0 (the
        default) leaves history and wake rebuilds exactly as they were.

        Extra folds are only paid by a fold that actually raced a display write;
        no lock or new cache. Loop-thread only: every caller runs on the loop,
        and the generation is bumped on the loop (``config_watch``'s listener
        contract).
        """
        generation = self.display_generation
        projection = await asyncio.to_thread(_durable_projection, session_id)
        if projection is not None and self.display_generation != generation:
            generation = self.display_generation
            projection = await asyncio.to_thread(_durable_projection, session_id)
        if projection is not None:
            if ended:
                projection.ended = True
            if degraded:
                projection.degraded = True
            if live_pid:
                projection.pid = live_pid
            try:
                projection = self.capture_subagent_details(
                    projection,
                    record=record,
                    terminal=terminal,
                    display_generation=generation,
                )
            except _StaleProjection:
                if generation == self.display_generation:
                    # An owner-fence refusal (a predecessor frame with no
                    # retained payload): exactly the pre-change semantics.
                    raise
                # The recompute straddled another display clear: the capture
                # refused it. Serve no frame; the next fold reads the state
                # the latest clear left behind.
                projection = None
        return projection

    # -- scanning --------------------------------------------------------------

    async def scan_loop(self) -> None:
        try:
            while True:
                try:
                    await self._scan_once(detach_push=True)
                except Exception:  # noqa: BLE001 — the scan must never die
                    logger.warning("mobile daemon scan failed", exc_info=True)
                await asyncio.sleep(SCAN_INTERVAL_S)
        finally:
            await self._cancel_push_tasks()

    async def _cancel_push_tasks(self) -> None:
        task = self._push_maintenance_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._push_maintenance_task = None

    async def _run_push_worker_tick(self, push_worker: Any) -> None:
        try:
            await self._maybe_refresh_push_count_on_scan()
            await asyncio.wait_for(asyncio.to_thread(push_worker.tick), timeout=PUSH_TICK_TIMEOUT_S)
        except Exception:  # noqa: BLE001 — a push fault must not cost the tick
            logger.warning("push worker tick failed", exc_info=True)

    async def _run_push_lane_heartbeat(self, push_lane: Any) -> None:
        try:
            await asyncio.wait_for(
                asyncio.to_thread(push_lane.heartbeat), timeout=PUSH_TICK_TIMEOUT_S
            )
        except Exception:  # noqa: BLE001 — a push fault must not cost the tick
            logger.warning("push heartbeat failed", exc_info=True)

    async def _run_push_maintenance(self, push_worker: Any, push_lane: Any) -> None:
        if push_worker is not None:
            await self._run_push_worker_tick(push_worker)
        # The 15-minute credentials heartbeat (ADR §3.2 literal 3), strictly
        # after the worker so an emit that just carried the block resets its
        # clock first.
        if push_lane is not None:
            await self._run_push_lane_heartbeat(push_lane)

    async def _scan_once(self, *, detach_push: bool = False) -> None:
        if not getattr(self, "_attention_bootstrapped", False):
            # DETACHED, not awaited: this sweep visits up to 100 conversations
            # and used to sit in front of ``registry.scan`` on the first pass
            # after every relay restart, so a phone waking a session right then
            # waited for the sweep before its new runtime was even looked for.
            # Its writes land in the attention store, whose revision check
            # below repaints the list and watched streams on a later pass.
            self._attention_bootstrapped = True
            self._detach_scan_work(
                asyncio.to_thread(_bootstrap_mobile_attention),
                on_failure=self._attention_bootstrap_failed,
            )
        from local_operator.session.attention import AttentionStore

        await self._refresh_pins_if_changed()
        await self._refresh_list_signal_if_changed()
        await self._refresh_notifications_if_changed()
        await self.refresh_tags_if_changed()
        await self.refresh_temporary_if_changed()
        revision = await asyncio.to_thread(AttentionStore().revision)
        if revision != getattr(self, "_attention_revision", None):
            self._attention_revision = revision
            # Receipts change the merged badge, not durable transcript metadata.
            self.table._summaries_cache = None
            self.table._summaries_at = 0.0
            self.table.notify_list_changed()
            watched = list(self.table.session_subscribers.items())
            attention_states = await asyncio.to_thread(
                AttentionStore().state_many,
                [f"session/{session_id}" for session_id, _ in watched],
            )
            for session_id, queues in watched:
                entry = _entry_for_session(self, session_id)
                # A receipt changes no transcript generation. Reuse the relay's
                # existing epoch/fencing before a cold repaint — through the
                # stamped capture, so a display clear that raced the fold is
                # recomputed (never re-inserted pre-flip; QA round 3, Q2).
                projection = (
                    entry.projection
                    if entry is not None
                    else await self._capture_durable_projection(session_id)
                )
                if projection is not None:
                    projection.attention = attention_states.get(
                        f"session/{session_id}", projection.attention
                    )
                    frame = _projection_frame(projection)
                    for queue in queues:
                        if queue.full():
                            queue.get_nowait()
                        queue.put_nowait(frame)
        seen: set[int] = set()
        changed = False
        for record, state in await asyncio.to_thread(registry.scan):
            seen.add(record.pid)
            entry = self.table.entries.get(record.pid)
            registration_changed = entry is not None and (
                entry.record.started_at,
                entry.record.control_key,
            ) != (record.started_at, record.control_key)
            if entry is None or registration_changed:
                if entry is not None:
                    # PID reuse must replace every process-scoped flag and request
                    # sequence. Reusing the ended/degraded entry would make the
                    # new registrant permanently ineligible for adoption.
                    if entry.writer is not None:
                        entry.writer.close()
                    old_dial = self._dial_tasks.pop(record.pid, None)
                    if old_dial is not None and not old_dial.done():
                        old_dial.cancel()
                entry = SessionEntry(record)
                self.table.entries[record.pid] = entry
                changed = True
                # Durable viewers predate this process generation after a
                # Previous wake. Rebind only the reaper signal to the new host;
                # the SSE queues remain owned by session_id in the daemon.
                if self.phone_viewing(record.session_id):
                    self.notify_watch_transition(record.pid, watching=True)
            else:
                # Re-adopt record updates (model label, name, /resume's new
                # session id) — the socket survives them by design.
                entry.record = record
            if state == "stale":
                # ONE classification per discovered death, gated on the TRANSITION
                # (this branch re-runs every scan for as long as the stale record
                # stays on disk, and a transcript import per 2 s pass is not a
                # price a list may pay). Only a daemon that owns sockets writes:
                # an observer daemon's whole contract is that it lists and serves
                # and touches nothing durable.
                first_sighting = not entry.ended
                entry.ended = True
                changed = True
                if first_sighting and self.dial_registrants:
                    # THE RECORD RIDES ALONG, because `registry.scan` has already
                    # unlinked it: this branch runs on the tuple scan RETURNED,
                    # and by the time we classify, the dead record the
                    # classification depends on is gone from the run directory.
                    # Re-reading (which is what `_run_record_evidence` does) then
                    # finds nothing and every discovered death lands the
                    # no-evidence arm — "the cause could not be determined" for
                    # the one shape where the daemon just PROVED the pid dead
                    # (review round 2, MINOR-1; the same sentence was measured on
                    # the phone by the design round, D6). Passing the record in
                    # is the evidence, and it is exactly as trustworthy as the
                    # scan that produced it.
                    #
                    # STILL AWAITED, unlike the restart sweep: the ended frame
                    # below must carry this outcome (D6), and the read is now a
                    # lock-free backward walk (``_OutcomeReader``) rather than a
                    # locked whole-journal open, so it no longer waits on a
                    # booting runtime's writer lock. It runs only on a death's
                    # first sighting.
                    await asyncio.to_thread(
                        _classify_discovered_death, record.session_id, reaped_owner=record
                    )
                # SIGKILL cannot run owner cleanup. Discovery already proved the
                # record pid dead; the lease helper revalidates generation and
                # process identity under the recovery lock before removing only
                # that claim and its pid mirror. Transcript data is untouched.
                # A no-dial daemon is an observer: lease reaping belongs to the
                # production daemon that owns the session, and two reapers on
                # one store is a claim race.
                if self.dial_registrants:
                    from local_operator.paths import config_dir
                    from local_operator.session_lease import (
                        reap_proven_dead_session_claim,
                    )

                    await asyncio.to_thread(
                        reap_proven_dead_session_claim,
                        config_dir() / "sessions" / record.session_id,
                        record.pid,
                    )
                self.table.provisional_active.discard(record.session_id)
                # `ended=True`: the scan just PROVED this pid dead, and that
                # receipt is what the phone's ended state + resume affordance
                # render on (U7). Terminal fences the route; ended describes it.
                projection = await self._capture_durable_projection(
                    record.session_id, record=record, terminal=True, ended=True
                )
                if projection is not None:
                    for queue in self.table.session_subscribers.get(record.session_id, set()):
                        # Serialize ONCE per repaint: the QueueFull retry below
                        # re-puts the same frame, and capping is a json.dumps.
                        frame = _projection_frame(projection)
                        try:
                            queue.put_nowait(frame)
                        except asyncio.QueueFull:
                            try:
                                queue.get_nowait()
                                queue.put_nowait(frame)
                            except asyncio.QueueEmpty:
                                pass
                self._prune_projection_generation(record.session_id)
            elif state == "wedged":
                entry.degraded = True
            # Degraded is precisely "we owe this session a redial" — the only
            # gates are ended, an open socket, and the backoff clock. Excluding
            # degraded entries here was the starvation bug: one refused dial
            # meant never trying again. A no-dial daemon owes no dial at all:
            # its entries exist so the list and durable routes work, and the
            # production daemon owns every control socket.
            if self.dial_registrants and not entry.ended and entry.writer is None:
                if time.monotonic() >= entry.next_dial_at and (
                    record.pid not in self._dial_tasks or self._dial_tasks[record.pid].done()
                ):
                    self._dial_tasks[record.pid] = asyncio.ensure_future(_dial(self, entry))
            if not entry.ended and self.phone_viewing(record.session_id):
                self._schedule_phone_attach(record)
            _sync_heartbeat_stale(entry, self)
        # Reap entries whose record vanished entirely.
        for pid in list(self.table.entries):
            if pid not in seen:
                entry = self.table.entries[pid]
                if not entry.ended:
                    entry.ended = True
                    changed = True
                    session_id = entry.record.session_id
                    self.table.provisional_active.discard(session_id)
                    # `ended=True` — same receipt as the stale branch above: the
                    # record vanished entirely, so nothing is running for this
                    # conversation any more (U7).
                    projection = await self._capture_durable_projection(
                        session_id, record=entry.record, terminal=True, ended=True
                    )
                    if projection is not None:
                        for queue in self.table.session_subscribers.get(session_id, set()):
                            frame = _projection_frame(projection)
                            try:
                                queue.put_nowait(frame)
                            except asyncio.QueueFull:
                                try:
                                    queue.get_nowait()
                                    queue.put_nowait(frame)
                                except asyncio.QueueEmpty:
                                    pass
                    self._prune_projection_generation(session_id)
        if changed:
            # Structural: a session registered, was replaced, or died, so the
            # durable listing itself may have moved.
            self.table.invalidate_summaries_cache()
            self.table.notify_list_changed()
        # Push/ack-sync S5: the emit loop, on the polling loop that already
        # exists. Off the loop (its store reads and its wire call block), LAST in
        # this pass, and caught locally: the scan loop's own guard would log it
        # too, but only after the exception unwound out of this pass, and a push
        # fault is not a reason to skip anything else the scan does.
        await self._maybe_arm_push_lane()
        push_worker = self.push_worker
        push_lane = self.push_lane
        if push_worker is not None or push_lane is not None:
            if detach_push:
                if self._push_maintenance_task is None or self._push_maintenance_task.done():
                    self._push_maintenance_task = asyncio.create_task(
                        self._run_push_maintenance(push_worker, push_lane)
                    )
            else:
                await self._run_push_maintenance(push_worker, push_lane)

    async def _maybe_refresh_push_count_on_scan(self) -> None:
        """Scan-loop gate around :meth:`_refresh_push_count`.

        Direct calls to :meth:`_refresh_push_count` execute unconditionally so
        callers and bare-daemon unit tests get full revision/retry semantics.
        On the periodic scan loop, when neither ``push_lane`` nor
        ``push_worker`` is armed and no phone list subscriber is attached, mark
        summaries dirty and return WITHOUT advancing ``_push_count_revision``
        so late-arming or a new subscriber rebuilds on the very next tick.
        """
        if (
            self.push_lane is None
            and getattr(self, "push_worker", None) is None
            and not self.table.list_subscribers
        ):
            self.table._summaries_dirty = True
            return
        await self._refresh_push_count()

    async def _refresh_push_count(self) -> None:
        """Rebuild the listing snapshot the push count reads, when it can have moved.

        The push worker's count is ``SessionTable.listing_unread_count``, a read
        of the snapshot the LAST listing build published — and nothing builds
        the listing while no phone is looking, which is exactly when pushes go
        out. So the scan rebuilds it here, on the loop and before the worker's
        off-loop pass, whenever the attention revision differs from the one the
        snapshot was last built at (and once on the first armed scan). The
        invariant: unread state is a function of the attention store, so a
        snapshot built at the current revision is current for every emit this
        pass composes — a deferred digest included — without a rebuild per
        scan. The build is ``summaries()`` itself (its disk work is already off
        the loop), never a second implementation of the count.

        A failed build is logged and leaves the revision unrecorded, so the next
        scan retries; the worker then reads whatever the table holds, and a
        degraded snapshot drops the count term rather than inventing one.

        The revision is read FRESH here, immediately before the worker's tick,
        not taken from the start of the scan pass (PR #3989 review R1): the
        registry scan and projection captures sit between the two, and a
        completion published in that window would otherwise be counted against
        a snapshot that predates it. The window left (this read to the tick's
        collect) is closed by the worker flooring a completion's count at 1.

        The revision read sits INSIDE the guard (#3989 review m1): the store can
        answer ``AttentionReadDeferred`` while a writer holds it, and that must
        only skip this refresh to the next scan, never escape into the scan
        loop. The listing cache is invalidated before the rebuild (#3989 QA
        Q-1): ``summaries()`` answers from its ``SUMMARIES_CACHE_TTL_S`` cache,
        so a rebuild "at" the new revision could otherwise return a listing
        built before it, and the push count would lag the badge by up to a
        second while this method records the new revision as done.
        """
        from local_operator.session.attention import AttentionStore

        try:
            revision = await asyncio.to_thread(AttentionStore().revision)
            if revision == self._push_count_revision:
                return
            self.table.invalidate_summaries_cache()
            await self.table.summaries()
        except Exception:  # noqa: BLE001 — a push fault must not cost the tick
            logger.warning("push count refresh failed", exc_info=True)
            return
        self._push_count_revision = revision

    async def _maybe_arm_push_lane(self) -> None:
        """Build the push lane once a tunnel appears after start (late arming).

        Spaced to one attempt per ``EMIT_RETRY_INTERVAL_S`` (the disarmed
        lane's own re-check spacing) rather than every 2 s scan, and run off the
        loop because the build reads the tunnel config file and opens the
        attention store. A lane is never rebuilt once set: a disarmed lane
        re-arms itself (``push_transport`` RE-ARM), and a different tunnel id
        still needs a restart, as before. An injected bare worker is kept.
        """
        factory = self._push_lane_factory
        if factory is None or self.push_lane is not None:
            return
        from local_operator.mobile.push_worker import EMIT_RETRY_INTERVAL_S

        now = time.monotonic()
        tried = self._push_lane_tried_at
        if tried is not None and now - tried < EMIT_RETRY_INTERVAL_S:
            return
        self._push_lane_tried_at = now
        try:
            lane = await asyncio.to_thread(factory)
        except Exception:  # noqa: BLE001 — a push fault must not cost the tick
            logger.warning("push lane build failed", exc_info=True)
            return
        if lane is None:
            return
        self.push_lane = lane
        if self.push_worker is None:
            self.push_worker = lane.worker
        logger.info("mobile push armed for tunnel %s (tunnel appeared)", lane.transport.computer)

    async def _refresh_notifications_if_changed(self) -> None:
        """Wake the list stream when the INBOX store moved.

        The badge travels on the list payload (``_notifications_block``), and the
        store is written by every runtime and by the desktop routes -- processes
        this daemon never hears from. Without this pass the phone's badge only
        moved when an unrelated session event happened to repaint the list, which
        is the same defect ``_refresh_pins_if_changed`` was added for.

        ONE fingerprint per scan tick over ``notifications.db`` and its ``-wal``,
        not a watcher and not a poll of the inbox: the store is SQLite in WAL
        mode, so an in-flight writer moves the sidecar before the database does
        and a single-file stat would miss the tick that matters.
        """
        from local_operator.notifications.store import store_path
        from local_operator.paths import config_dir

        def fingerprint() -> tuple[Any, ...]:
            database = store_path(config_dir())
            out: list[Any] = []
            for path in (database, database.with_name(database.name + "-wal")):
                try:
                    stat = path.stat()
                except OSError:
                    out.append(None)
                    continue
                out.append((stat.st_ino, stat.st_size, stat.st_mtime_ns))
            return tuple(out)

        current = await asyncio.to_thread(fingerprint)
        if current == getattr(self, "_notifications_fingerprint", None):
            return
        self._notifications_fingerprint = current
        # ``agent_unread_at_ms`` and ``notifications.unread_count`` are NOT part
        # of ``_summaries_cache``: ``_list_frame`` copies each summary dict per
        # frame and ``_notifications_block`` enriches those copies from fresh
        # store reads. Ringing the bell is therefore enough for cross-process
        # ``notifications.db`` writes to reach the next SSE list frame clean.
        self.table.notify_list_changed()

    async def _refresh_list_signal_if_changed(self) -> None:
        """Wake the list stream when ANOTHER process changed a list-visible sidecar.

        ``title.json`` rewrites and team/agent ``attachment.json`` rewrites
        restore session-directory mtimes, and a non-registry birth adds no
        discovery record, so ``registry.scan`` and live projection pushes do not
        reliably ring for them. Producers ring the shared stamp
        ``<config>/run/session_list_epoch`` ONLY on real list-visible changes
        (never manifest-only or no-op rewrites).

        Rides the existing ``_scan_once`` pass (``SCAN_INTERVAL_S``) with ONE
        ``stat`` off the loop — no new task, timer or sleep. The FIRST
        observation only records the baseline so a daemon booting on an existing
        store does not stampede or drop its warm caches. On a subsequent move,
        ``invalidate_durable_rows`` drops BOTH the durable rows cache (whose
        10 s ``DURABLE_ROWS_TTL_S`` ``notify_list_changed`` alone would leave
        serving stale titles) and the merged summaries cache while keeping
        ``_durable_rows_last_good`` as fallback, and ``notify_list_changed``
        runs on the loop where its ``put_nowait`` is safe.
        """
        from local_operator.paths import config_dir
        from local_operator.session.list_signal import session_list_epoch_path

        path = session_list_epoch_path(config_dir())

        def fingerprint() -> tuple[int, int, int] | None:
            try:
                stat = path.stat()
            except OSError:
                return None
            return (stat.st_ino, stat.st_size, stat.st_mtime_ns)

        current = await asyncio.to_thread(fingerprint)
        previous = getattr(self, "_list_signal_fingerprint", _LIST_SIGNAL_UNREAD)
        self._list_signal_fingerprint = current
        if previous is _LIST_SIGNAL_UNREAD or previous == current:
            return
        self.table.invalidate_durable_rows()
        self.table.notify_list_changed()

    async def _refresh_pins_if_changed(self) -> None:
        """Wake the list stream when ANOTHER surface changed the shared pins.

        The pin store is shared with the terminal's ``F10`` and the desktop app
        (``local_operator.tui.sidebar_pins``), but the table's copy of it was
        refreshed only inside ``_refresh_durable_rows`` -- which runs only when
        something asks for the listing, and the list stream asks only after
        ``notify_list_changed``. Nothing rang that bell for a pin written
        outside this daemon's own route, so a terminal pin stayed invisible on
        an open phone until some unrelated event (a session registering, a
        completion) happened to repaint the list: QA round 1 measured no frame
        after 40 s and 110 s on an idle fleet (Q1).

        ONE ``stat`` PER SCAN TICK, riding the pass that already runs every
        ``SCAN_INTERVAL_S`` rather than a watcher or a poll of its own, so a
        terminal pin reaches the phone within one interval at the price of a
        single syscall. The file is re-read only when its fingerprint moves.
        The fingerprint is ``(st_ino, st_size, st_mtime_ns)`` -- the desktop
        feed's ``_fingerprint`` for this same file -- and the inode is what
        separates two writes that share an mtime tick and a size: every write is
        a same-directory ``os.replace`` onto a fresh ``mkstemp`` file, so the
        name lands on a different inode AS LONG AS the filesystem has not handed
        the replaced file's freed inode number straight back to that temp file.
        It is not airtight: ext4 does reuse a freed number at once (review round
        8, R8-1), so two same-size replaces inside one mtime tick CAN fingerprint
        equal there, and the pin is then picked up by the next write that moves
        size, mtime or inode. That residue is bounded to a burst of writes on one
        clock tick, which ``st_mtime_ns`` already makes rare. ``None`` (no file)
        is a fingerprint too, so the file appearing or being removed is a change
        like any other.

        Re-reads through ``read_pins`` (the one reader, with its store prune)
        and drops only the MERGED summaries cache, not the durable rows: a pin
        is membership in a display section, recomputed from ``self.table.pins``
        by the merge, so re-walking a hundred session directories for it would
        be waste. The first tick always reads, which also seeds the table's
        pins for a daemon no one has listed yet.

        THE INVARIANT: this pass and the pin route (``SessionTable.set_pins``,
        reached only through ``api_session_pin``) are the only writers of
        ``self.table.pins``, and each wakes the stream in the same breath as it
        publishes -- so the set compared below can never be moved by a path that
        would not also have repainted the list for it. No other reader may
        republish the pins, however cheap it looks: a publisher that does not
        wake either swallows the wake for a list that is already open (the set
        it just read then LOOKS current -- review round 7, F1) or, being a read
        that started before the write and lands after it, rolls the phone back
        to a set this pass has already replaced (F2). ``_refresh_durable_rows``
        is exactly that kind of reader, which is why it no longer touches the
        file.

        WHAT THAT COSTS, stated: a listing built in the window between an
        out-of-band write and the next pass reports the pins this pass last
        published, so it can lag the file by up to one pass. The pass that
        follows it drops the merged cache and repaints every subscriber
        (``notify_list_changed``), so the phone converges inside
        ``SCAN_INTERVAL_S`` -- the bound the list already promises.
        """
        from local_operator.paths import config_dir

        directory = config_dir()

        def fingerprint() -> tuple[int, int, int] | None:
            try:
                stat = (directory / PINS_FILE).stat()
            except OSError:
                return None
            return (stat.st_ino, stat.st_size, stat.st_mtime_ns)

        # Off the loop like every other filesystem touch in this pass: a stat on
        # a wedged or network-backed home must not stall every SSE stream.
        current = await asyncio.to_thread(fingerprint)
        if getattr(self, "_pins_fingerprint", _PINS_UNREAD) == current:
            return
        self._pins_fingerprint = current
        pins = tuple(await asyncio.to_thread(read_pins, directory))
        if pins == self.table.pins:
            # The file moved but the pinned SET did not (a rewrite of the same
            # list, or this daemon's own route, which published and woke in the
            # same breath): nothing on the phone would change, so no repaint is
            # owed. Sound to compare against the table BECAUSE of the invariant
            # above -- every writer of it wakes the stream itself.
            return
        self.table.pins = pins
        self.table._summaries_cache = None
        self.table._summaries_at = 0.0
        # On the loop, where ``notify_list_changed``'s ``put_nowait`` is safe.
        self.table.notify_list_changed()

    async def refresh_temporary_if_changed(self) -> None:
        """Repaint the list stream when a temporary-chat fact moved elsewhere.

        THE PINS/TAGS HOLE AGAIN (review R1-m1): a mark or Keep from the
        desktop or TUI deliberately leaves the directory mtime alone, and an
        expiry by another host's sweeper, or a hold starting or ending, rings
        nothing here -- so an idle phone kept a newly temporary chat in its
        ordinary list, and a reaped one in ``Temporary · N``. One token read
        per scan tick (``session.temporary.change_token``: stats, plus a small
        state read at most once per pass); on a move the DURABLE rows are
        dropped as well as the merge, because the temporary flag and its hold
        are durable-row facts.
        """
        from local_operator.paths import config_dir
        from local_operator.session.temporary import change_token, deleted_at

        root = config_dir()
        token = await asyncio.to_thread(change_token, root)
        previous, self._temporary_notified = self._temporary_notified, token
        if previous is None or token == previous:
            return
        # An EXPIRY also leaves this table holding the chat until the registry
        # scan sees its runtime stale; drop those entries now, so the frame
        # this repaint publishes no longer lists a chat the pass removed.
        held = {entry.record.session_id for entry in self.table.entries.values()}
        reaped = await asyncio.to_thread(
            lambda: {sid for sid in held if deleted_at(root, sid) is not None}
        )
        for session_id in reaped:
            self.forget_deleted_temporary(session_id)
        self.table.invalidate_summaries_cache()
        self.table.notify_list_changed()

    def forget_deleted_temporary(self, session_id: str) -> None:
        """Drop what this daemon still holds for a reaped temporary chat.

        Reached from the session routes' tombstone check: a table entry whose
        runtime the pass preempted is otherwise served until the registry scan
        sees it stale, and the cached durable rows still list it. The entry is
        dropped exactly as the scan drops a replaced registration (writer
        closed, dial cancelled); a record that is somehow still live is simply
        re-adopted by the next scan, and every route is refused regardless.
        """
        for pid, entry in list(self.table.entries.items()):
            if entry.record.session_id != session_id:
                continue
            if entry.writer is not None:
                entry.writer.close()
            dial = self._dial_tasks.pop(pid, None)
            if dial is not None and not dial.done():
                dial.cancel()
            self.table.entries.pop(pid, None)
        self.table.provisional_active.discard(session_id)
        self.table.invalidate_summaries_cache()
        self.table.notify_list_changed()

    async def refresh_tags_if_changed(self) -> None:
        """Wake the list stream when another surface changed a conversation's tags.

        THE SAME HOLE THE PINS HAD, for the same reason: assignment lives in a
        store shared with the desktop app, the TUI and agents/auto-tagging
        (``session.session_tags``), while the table's projection was built only
        when something asked for the listing -- and the list stream asks only
        after ``notify_list_changed``. So a tag written outside this daemon's
        route would stay invisible on an open phone until an unrelated event
        (a session registering, a completion) happened to repaint.

        ONE MARKER READ PER SCAN TICK, riding the pass that already runs every
        ``SCAN_INTERVAL_S``; the assignment directory is walked only when the
        marker moved (see ``_tags_marker`` for both shapes and their bound).
        The rebuild happens HERE, off the loop, rather than lazily on the next
        repaint: that keeps a store walk out of a request's path and warms the
        identity cache the repaint will read. On a real move it drops only the
        MERGED summaries cache -- tags are decoration the merge recomputes, so
        re-walking every session directory for them would be waste -- and rings
        the list bell on the loop, where ``put_nowait`` is safe.

        A NO-OP WRITE OWES NO REPAINT: the store bumps its token only on a real
        mutation, so an identical rewrite (the TUI saving the same assignment,
        an agent retrying a dropped response) leaves the marker still and this
        pass silent.

        THE WAKE IS NOT CONSUMED BY A READER. ``table.tags_snapshot`` advances
        the table's cache token whenever any request path rebuilds the
        projection, so comparing against that token let a concurrent
        ``GET /api/sessions`` spend an external write's change and leave an
        open SSE-only client unrepainted (QA round 1, Q-1). This pass compares
        against ``_tags_notified`` instead -- the marker the daemon last
        PUBLISHED -- which only this pass and the daemon's own route write.
        """
        from local_operator.paths import config_dir

        table = self.table
        marker = await asyncio.to_thread(_tags_marker, config_dir())
        if marker == self._tags_notified:
            return
        await asyncio.to_thread(table.tags_snapshot, marker)
        self._tags_notified = marker
        table._summaries_cache = None
        table._summaries_at = 0.0
        # On the loop, where ``notify_list_changed``'s ``put_nowait`` is safe.
        table.notify_list_changed()

    def _detach_scan_work(
        self,
        work: "Awaitable[None]",
        *,
        on_failure: "Callable[[], None] | None" = None,
    ) -> None:
        """Run ``work`` beside the scan loop, holding a reference until it ends.

        A detached failure has no awaiter, so it is RETRIEVED and logged here
        (otherwise asyncio reports "Task exception was never retrieved" at
        garbage collection, with no context) and ``on_failure`` runs so the
        caller can re-arm work that used to be retried by the scan loop's own
        ``except`` when it was awaited inline (agent review round 1, R1-3).
        """
        task = asyncio.ensure_future(work)
        self._scan_side_tasks.add(task)

        def settled(done: "asyncio.Future[None]") -> None:
            self._scan_side_tasks.discard(done)
            if done.cancelled() or done.exception() is None:
                return
            logger.warning("mobile daemon detached scan work failed", exc_info=done.exception())
            if on_failure is not None:
                on_failure()

        task.add_done_callback(settled)

    def _attention_bootstrap_failed(self) -> None:
        # Re-arm: the NEXT scan pass runs the sweep again, which is what the
        # inline ``await`` did before the sweep was detached (the flag was set
        # only after it returned). Per-session failures never reach here --
        # ``_bootstrap_mobile_attention`` skips and logs those itself -- so this
        # only retries a sweep-wide failure (the sessions root, the registry).
        self._attention_bootstrapped = False

    def retain_provisional_active(self, session_id: str) -> None:
        """Hold a wake transition until discovery or one scan interval wins."""
        previous = self._wake_settle_tasks.pop(session_id, None)
        if previous is not None:
            previous.cancel()

        async def settle() -> None:
            try:
                await asyncio.sleep(SCAN_INTERVAL_S)
                await self._scan_once()
                if _entry_for_session(self, session_id) is None:
                    self.table.provisional_active.discard(session_id)
                    # The wake settled into a durable (or dead) session. The
                    # frame is terminal — nothing is live to answer — so it
                    # carries the ended receipt too (U7); a registration that
                    # merely ran late clears it with its next live frame.
                    projection = await self._capture_durable_projection(
                        session_id, terminal=True, ended=True
                    )
                    if projection is not None:
                        for queue in self.table.session_subscribers.get(session_id, set()):
                            try:
                                queue.put_nowait(_projection_frame(projection))
                            except asyncio.QueueFull:
                                pass
                    # Structural: the wake settled into a durable (or dead)
                    # session, which changes what the listing scan returns.
                    self.table.invalidate_summaries_cache()
                    self.table.notify_list_changed()
            finally:
                self._wake_settle_tasks.pop(session_id, None)

        self._wake_settle_tasks[session_id] = asyncio.create_task(settle())

    # -- control requests ---------------------------------------------------------

    def notify_watch_transition(self, pid: int, *, watching: bool) -> None:
        """Push watch/unwatch to a session when its phone SSE subscriber
        count crosses 0 <-> N.

        Scheduled, not awaited: the SSE handshake must not block on a slow
        (or old, op-rejecting) registrant. The fire-and-forget task rides the
        daemon's loop; errors are swallowed at the task boundary — an OLD
        registrant's `error: unknown op` reply arrives as a RuntimeError from
        ``request`` and is expected during rolling upgrades."""

        async def send() -> None:
            try:
                await self.request(pid, "watch" if watching else "unwatch")
            except (RuntimeError, TimeoutError, KeyError, asyncio.CancelledError):
                # KeyError: no dial yet (the SSE stream can open before the
                # control connection is established). RuntimeError: old
                # registrant or op rejected. Both are fine — the session's
                # watch_supported latch stays unlatched and its reaper (if
                # any) stays inert, which is the safe direction.
                logger.debug("watch push to pid %s skipped (%s)", pid, watching)

        try:
            asyncio.get_running_loop().create_task(send())
        except RuntimeError:  # no loop (tests constructing the daemon directly)
            pass

    def operator_device_certificate(self) -> str:
        """A paired device certificate to DECLARE on this relay's auth frames, or "".

        Reads the same store the pairing flow writes (``operator/devices``), so a
        phone paired while the daemon is running is picked up on the next dial
        rather than needing a restart: the dial is the moment the value is read,
        and nothing caches it.

        It is a DECLARATION, not a credential. The relay forwards the phone's
        signature and can no more produce one having read this file than it could
        before — which is the property the whole stage turns on, and the reason
        this method is allowed to exist on a process that holds the portal
        password.
        """
        from local_operator.operator import devices
        from local_operator.paths import config_dir

        try:
            return devices.paired_certificate(config_dir()) or ""
        except (OSError, ValueError):  # pragma: no cover — an unreadable store
            return ""

    async def request(self, pid: int, op: str, **fields: Any) -> dict[str, Any]:
        """Send one control frame to a session and await its ack/error."""
        entry = self.table.entries.get(pid)
        if entry is None or entry.writer is None:
            raise KeyError(f"session {pid} is not connected")
        req = entry.next_req()
        # THE PHONE'S ROUTE TO THE SAME SOCKET, so it takes the same guard the
        # attach client does: a prompt relayed from the web composer carries
        # base64 images in one line, and an over-limit line makes the
        # registrant's reader discard the frame — the message would simply never
        # arrive. Shared helper rather than a second implementation, so the two
        # producers cannot disagree about what fits.
        #
        # Fitted BEFORE the future is registered: `OversizedRequest` is a
        # `ValueError`, which this module's HTTP layer already renders as a 422
        # the composer shows while RETAINING the user's command — so a refusal
        # must not leave a future parked in `_pending_reqs` for a frame that was
        # never written.
        from local_operator.mobile.attach_client import fit_request_frame

        frame: dict[str, Any] = {"op": op, "req": req, **fields}
        if (
            op == "ask_respond"
            and frame.get("images")
            and ASK_ATTACHMENTS_CAPABILITY not in entry.record.capabilities
        ):
            # REFUSE, NEVER STRIP — the relay's half of the gate the attach client
            # enforces on its own connections (``AttachClient.ask_respond``). The
            # annotation strip below is right for metadata; an image is content on
            # a TERMINAL answer, and an owner without the capability would record
            # the text and ignore the pictures with no error anywhere. Raised
            # before a future is registered, as a ``ValueError`` the HTTP layer
            # already renders as a 422 carrying this sentence.
            raise ValueError(ASK_ATTACHMENTS_UNSUPPORTED)
        if op in ("prompt", "steer"):
            # Recheck at send time, including the same-id busy fallback: the
            # owner may have changed since the phone's upload preflight.
            _prepare_continuation_frame(entry.record, frame)
        else:
            frame.pop("inline_ui", None)
        proof = _operator_request_proof(entry, op, fields)
        if proof is not None:
            frame["operator_cap"] = proof
        # STAGE D'S SEAM, marked rather than left to be found (revision 2, §5).
        # This is the relay's hand-written writer, and it is the ONE place a phone
        # signature has to be attached: the phone signs a challenge the runtime
        # minted for it, the relay forwards `operator_sig`/`operator_key_id`/
        # `operator_cert` here, and it must do so WITHOUT being able to mint any of
        # them — the certificate is operator-signed and the challenge is spent on
        # use. Nothing in this block may become a place where the relay computes a
        # signature of its own: the relay holds the portal password, and the whole
        # point of the device tier is that the password stops being authority.
        handshake = _operator_handshake(entry, op)
        if handshake is not None:
            frame["operator_handshake"] = handshake
        frame = await fit_request_frame(frame)
        if op in ("prompt", "steer"):
            _check_photo_owner(self, entry, frame)
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending_reqs[(pid, req)] = future
        try:
            entry.writer.write(json.dumps(frame).encode() + b"\n")
            await entry.writer.drain()
            reply = await asyncio.wait_for(future, timeout=15.0)
        finally:
            self._pending_reqs.pop((pid, req), None)
        if reply.get("op") == "error":
            # A TYPED refusal when the frame names one, so the phone's HTTP layer
            # can carry the copy verbatim (its ``ValueError`` arm answers 422) and
            # a client can key on the category rather than on the sentence; any
            # other error keeps the bare message it always had.
            from local_operator.session.errors import admission_error

            # THE TRIGGER TRAVELS TOO (UX round 3, U11): it is what picks WHICH
            # refusal sentence is rebuilt, and without it the phone — the surface
            # the card copy was written for — was answered with the COMMAND's
            # sentence, about a command its user never typed, on a card that
            # survived. ``attach_client`` has always forwarded it; this writer is
            # the relay's own and simply did not.
            known = admission_error(
                str(reply.get("error_code", "")),
                reply.get("error_count"),
                reply.get("error_trigger"),
                # Same carriage as ``attach_client`` (agent review round 1,
                # m2): the audio refusal's facts, so the phone's 422 copy names
                # the model and the reason; absent on an older runtime's frame,
                # which rebuilds the bare form as before.
                model=reply.get("error_model"),
                report=reply.get("error_report"),
                format_unsupported=reply.get("error_format"),
                # The same carriage ``attach_client`` performs, field for field,
                # ``error_reason`` included: without it a fork refusal's cause
                # would be dropped here and rebuilt as the generic sentence. No
                # ``/fork`` reaches this decoder today (it is frontend-local), but
                # the two writers are meant to move together — this one's own
                # comment above says so — and a silent divergence is exactly how
                # one of them is forgotten.
                reason=reply.get("error_reason"),
                # A refused team's widening reason (``AttachmentUnavailable.detail``).
                detail=reply.get("error_detail"),
                # The child-op family's token + resumable flag (contract §3.3),
                # the same carriage ``attach_client`` performs.
                child_code=reply.get("code"),
                resumable=reply.get("resumable"),
                job_id=reply.get("job_id"),
            )
            if known is not None:
                raise known
            raise RuntimeError(str(reply.get("message", "request failed")))
        return reply

    # -- owned sessions ---------------------------------------------------------

    def phone_viewing(self, session_id: str) -> bool:
        """Whether a phone is looking at this conversation, grace included.

        THE ONE ANSWER to "is a phone viewing?" for every decision that
        follows a viewer (the attach client, the runtime's watch count, a new
        generation's re-watch, the projection-generation ledger). A session in
        its release grace (``PHONE_VIEW_GRACE_S``) has no SSE queue for a
        moment, but its phone is reconnecting rather than gone; deciding
        from the queues alone would unwatch a runtime the phone is about to
        re-watch, or leave a new generation un-watched when the phone returns
        and skips the duplicate ``watch``. Frame fan-out still reads the
        queues: there is nobody to send a frame to during the grace.
        """
        return bool(self.table.session_subscribers.get(session_id)) or (
            session_id in self._phone_view_graces
        )

    def _phone_wanted(self, session_id: str) -> bool:
        return bool(
            self.phone_viewing(session_id)
            or session_id in self._phone_handoffs
            or session_id in self._session_starts
        )

    def _schedule_phone_attach(
        self,
        record: SessionRecord,
        *,
        suppress_projections: bool | None = None,
    ) -> asyncio.Task[None] | None:
        """One real viewer per OPEN phone route, never per adopted runtime.

        Modern runtimes count authenticated attach clients for idle residency;
        the daemon's permanent adoption dial and notification-only ``watch``
        ops do not. This bridge exists only while a human is opening/viewing
        the route, so an idle phone can think before sending its first prompt.
        """
        session_id = record.session_id
        if not self.dial_registrants or not self._phone_wanted(session_id):
            return None
        client = self._phone_attaches.get(session_id)
        generation = (record.pid, record.control_key)
        same_generation = self._phone_generations.get(session_id) == generation
        if client is not None and client.connected and same_generation:
            return self._phone_attach_tasks.get(session_id)
        task = self._phone_attach_tasks.get(session_id)
        if task is not None and not task.done():
            if same_generation:
                return task
            task.cancel()
        if client is not None:
            client.close()
        self._phone_generations[session_id] = generation
        task = asyncio.create_task(
            self._connect_phone(record, suppress_projections=suppress_projections)
        )
        self._phone_attach_tasks[session_id] = task

        def finished(done: asyncio.Task[None]) -> None:
            if self._phone_attach_tasks.get(session_id) is done:
                self._phone_attach_tasks.pop(session_id, None)
            if not done.cancelled() and done.exception() is not None:
                logger.debug("phone viewer attach failed for %s", session_id)

        task.add_done_callback(finished)
        return task

    async def _connect_phone(
        self,
        record: SessionRecord,
        *,
        suppress_projections: bool | None = None,
    ) -> None:
        from local_operator.mobile.attach_client import AttachClient

        session_id = record.session_id

        def repaint(projection: SessionProjection) -> None:
            if self._phone_attaches.get(session_id) is not client:
                return
            if projection.session_id != session_id:
                # A terminal may rebind an owner after the welcome. This
                # phone is still viewing the old conversation; neither its
                # paint nor its readiness lease may follow the new one.
                client.close()
                self._phone_attaches.pop(session_id, None)
                self._phone_generations.pop(session_id, None)
                return
            entry = self.table.entries.get(record.pid)
            if entry is not None and entry.record.control_key != record.control_key:
                # This callback belongs to the current verified client (fenced
                # above), so it can replace a cached predecessor at a reused
                # PID. Old callbacks cannot overwrite the replacement.
                if entry.writer is not None:
                    entry.writer.close()
                old_dial = self._dial_tasks.pop(record.pid, None)
                if old_dial is not None:
                    old_dial.cancel()
                entry = None
            if entry is None:
                entry = SessionEntry(record)
                self.table.entries[record.pid] = entry
            # THE OWNER'S PID, restamped on every viewer frame (agent review
            # round 1, B1). ``AttachClient._pump`` rebuilds each repaint after
            # the welcome against a placeholder ``pid=0`` record — the attach
            # screen keys nothing on it — but this callback publishes the frame
            # as the session's live projection, and the epoch ledger keeps the
            # later of two same-epoch frames, so the viewer's copy is the one
            # the phone is served. A ``pid`` of 0 there is the "no running owner"
            # rung of the header dot (``lib/session-health.ts``) and the pid
            # the supplement's ``jobLive`` rule reads, so a viewed session
            # would read as ended while it streams. ``record`` is the one this
            # client dialled and the identity check above fenced.
            projection.pid = record.pid
            captured = self.capture_subagent_details(projection, record=record)
            # A viewer frame IS the owner answering, exactly as a dial frame is
            # (``_dial``): clear the verdict and stamp the frame clock (M1).
            # Left ``None``, the next scan reads ``None -> False`` as a
            # transition and fans out a full frame every pass while the phone
            # watches — 4 scans, 4 pushes, measured in review.
            entry.last_frame_at = time.monotonic()
            captured.heartbeat_stale = False
            # AttachClient verifies the welcome's durable identity before this
            # callback. Retain that first paint before acknowledging creation,
            # while skipping duplicate repaints once ``_dial`` already owns live
            # streaming (compat guard for older runtimes that ignore
            # ``suppress_projections=True``).
            dial_owns_live = (
                entry.ready.is_set()
                and entry.writer is not None
                and entry.projection is not None
                and entry.projection.version >= captured.version
            )
            if dial_owns_live:
                return
            entry.projection = captured
            list_sig = _entry_list_sig(entry)
            if list_sig != entry._last_list_sig:
                entry._last_list_sig = list_sig
                self.table.invalidate_merged_summaries()
                self.table.notify_list_changed()
            _fan_out(entry, self)

        if suppress_projections is None:
            existing = self.table.entries.get(record.pid)
            dial_task = self._dial_tasks.get(record.pid)
            dial_in_flight = (
                self.dial_registrants and dial_task is not None and not dial_task.done()
            )
            dial_active = (
                existing is not None
                and existing.record.control_key == record.control_key
                and not existing.ended
                and ((existing.ready.is_set() and existing.writer is not None) or dial_in_flight)
            )
            suppress_projections = dial_active
        client = AttachClient(
            repaint,
            lambda _reason: None,
            locality="remote",
            # ADR 0009: this viewer carries the phone's input (see the control
            # socket's auth frame).
            origin="mobile",
            # When ``_dial`` already streams (or is connecting to stream) live
            # projections for this owner, suppress duplicate 30 Hz projection
            # traffic on the viewer socket while keeping residency, ``welcome``
            # identity verification, and ``phone_viewer``. Standalone viewer
            # links without ``_dial`` keep projections enabled.
            suppress_projections=suppress_projections,
            # A PROMPT RAISED FOR A RELAY'S OWN SIGNATURE NAMES THE SESSION IN THE
            # LOG (UX round 6, U3 = design round 6, D3). There is no human at this
            # process's terminal — the person who asked is on the phone, and the
            # gesture is on the machine — so `warning` rather than the reader-facing
            # pane notice the TUI paints, and it is the only channel this surface
            # has. Deliberately passed rather than left to `AttachClient`'s
            # debug-level fallback: a machine-side presence prompt with nobody
            # looking is the event an operator most needs to find afterwards.
            on_operator_prompt=lambda copy: logger.warning("relay: %s", copy),
        )
        self._phone_attaches[session_id] = client
        try:
            await client.connect(record, session_id)
            if not self._phone_wanted(session_id):
                self.release_phone_view(session_id)
        except BaseException:
            if self._phone_attaches.get(session_id) is client:
                self._phone_attaches.pop(session_id, None)
            client.close()
            raise

    def phone_viewer(self, session_id: str) -> "AttachClient | None":
        """This relay's OWN live viewer connection for a session, if any.

        THE MOVE'S TRANSPORT, and the whole reason this accessor exists. The
        runtime retires a pristine session only when NO OTHER attach client is
        registered, and it excludes exactly the connection that ASKED (see
        ``RuntimeServer._other_observers``). A relay that dialled a FRESH
        attach connection to ask would therefore be counted against itself:
        measured against a live relay, ``retire_if_pristine`` answers
        "kept: 1 viewer(s) still attached" while the phone's stream is open,
        and only an un-watched session (no SSE subscriber and the 60 s startup
        lease elapsed) retires from a fresh connection. So the ask must ride
        the connection the runtime already knows as this viewer —
        ``_phone_attaches`` — which is also exactly what the desktop's
        ``/move`` does: the mounted facade sends it over the socket the runtime
        counts as that viewer.

        Returns None when the relay holds no CONNECTED viewer for the session
        (no phone watching, or the client is mid-reconnect): the caller then
        dials a throwaway connection, which is correct precisely because there
        is no viewer to be counted against it.
        """
        client = self._phone_attaches.get(session_id)
        if client is None or not client.connected:
            return None
        return client

    def claim_phone_view(self, session_id: str) -> None:
        """Transfer the startup lease to the already-registered SSE subscriber."""
        timer = self._phone_handoffs.pop(session_id, None)
        if timer is not None:
            timer.cancel()
        entry = _entry_for_session(self, session_id)
        if entry is not None:
            self._schedule_phone_attach(entry.record)

    def release_phone_view(self, session_id: str) -> None:
        """Drop readiness ownership after the LAST phone leaves; never abort work.

        A session in its release grace is still viewed (``phone_viewing``):
        only the grace's own expiry (``_expire_phone_view_grace``, which pops
        the grace first) may release it, so a startup lease or an attach that
        lands mid-grace cannot tear down the view the phone is returning to.
        """
        if self.phone_viewing(session_id):
            return
        timer = self._phone_handoffs.pop(session_id, None)
        if timer is not None:
            timer.cancel()
        task = self._phone_attach_tasks.pop(session_id, None)
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        client = self._phone_attaches.pop(session_id, None)
        self._phone_generations.pop(session_id, None)
        if client is not None:
            client.close()

    def leave_phone_view(self, session_id: str) -> None:
        """The LAST phone stream for a conversation closed: release it LATER.

        A closed stream is mostly a reconnect in progress (the gateway's 60 s
        lease, a network change, a navigation) — see ``PHONE_VIEW_GRACE_S``.
        So the teardown (release the attach client, ``unwatch`` the runtime,
        prune the projection generation) is deferred, and a stream that
        opens inside the window cancels it via ``return_phone_view`` with no
        second ``watch``: the runtime never saw the phone leave.

        THE COST, accepted deliberately: for up to the grace after a phone
        really leaves, the runtime still counts it as watching, so a desktop
        toast for a card raised in that window is routed as if the phone
        were looking (``watching_surfaces``) and the idle reaper waits that
        much longer. Before, every rotation produced the opposite error — an
        unwatch/watch gap once a minute while the phone WAS looking.
        """
        prior = self._phone_view_graces.pop(session_id, None)
        if prior is not None:
            prior.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # a generator finalized off-loop: nothing can return
            loop = None
        if PHONE_VIEW_GRACE_S <= 0 or loop is None:
            self._release_phone_view_now(session_id)
            return
        self._phone_view_graces[session_id] = loop.call_later(
            PHONE_VIEW_GRACE_S, self._expire_phone_view_grace, session_id
        )

    def return_phone_view(self, session_id: str) -> bool:
        """A stream opened while the conversation was in its release grace.

        Returns True when a grace was cancelled — the runtime still counts
        this phone as watching, so the caller must NOT send ``watch`` again
        (a second ``watch`` would leave a count the single eventual
        ``unwatch`` cannot clear).
        """
        timer = self._phone_view_graces.pop(session_id, None)
        if timer is None:
            return False
        timer.cancel()
        return True

    def _expire_phone_view_grace(self, session_id: str) -> None:
        self._phone_view_graces.pop(session_id, None)
        self._release_phone_view_now(session_id)

    def _release_phone_view_now(self, session_id: str) -> None:
        """The last-viewer teardown, once nobody is viewing any more."""
        if self.phone_viewing(session_id):
            return
        self.release_phone_view(session_id)
        live = _entry_for_session(self, session_id)
        if live is not None:
            self.notify_watch_transition(live.record.pid, watching=False)
        self._prune_projection_generation(session_id)

    async def close_phone_views(self) -> None:
        """Retire only this relay's owned startup/viewer resources on shutdown."""
        for grace in self._phone_view_graces.values():
            grace.cancel()
        self._phone_view_graces.clear()
        tasks: list[asyncio.Task[Any]] = [
            *self._session_starts.values(),
            *self._answer_wakes.values(),
            *self._phone_attach_tasks.values(),
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for timer in self._phone_handoffs.values():
            timer.cancel()
        self._phone_handoffs.clear()
        for client in self._phone_attaches.values():
            client.close()
        self._phone_attaches.clear()
        self._phone_generations.clear()
        await self._cancel_push_tasks()

    async def _prepare_phone_record(self, record: SessionRecord) -> None:
        # ``_prepare_phone_record`` immediately starts ``_dial`` below and awaits
        # its readiness, so suppress duplicate live broadcasts on the viewer link
        # while still receiving ``welcome`` to populate ``table.entries``.
        task = self._schedule_phone_attach(record, suppress_projections=True)
        if task is not None:
            await task
        entry = self.table.entries[record.pid]
        # Commands use the relay's remote-locality adoption dial. Its actual
        # welcome is the readiness publication; the viewer holds residency
        # while that handshake is in flight.
        dial = self._dial_tasks.get(record.pid)
        if dial is None or dial.done():
            entry.ready.clear()
            self._dial_tasks[record.pid] = asyncio.create_task(_dial(self, entry))
        await entry.ready.wait()

    def _arm_phone_handoff(self, session_id: str) -> None:
        prior = self._phone_handoffs.pop(session_id, None)
        if prior is not None:
            prior.cancel()
        if not self.phone_viewing(session_id):
            self._phone_handoffs[session_id] = asyncio.get_running_loop().call_later(
                PHONE_HANDOFF_S, self.release_phone_view, session_id
            )

    def can_prewarm(self) -> bool:
        return self.dial_registrants and not standby.disabled()

    async def spawn_session(
        self,
        cwd: str,
        provider: str | None = None,
        model_id: str | None = None,
        resume: str | None = None,
        effort: str | None = None,
        *,
        on_spawned: Callable[[int], None] | None = None,
        ready_timeout_s: float | None = None,
    ) -> int:
        """Start (or join the start of) a session's runtime; its pid once READY.

        ``on_spawned`` is told the child's pid as soon as the child process
        exists, before it has booted -- including for a caller that JOINS a
        start already in flight. ``ready_timeout_s`` bounds the wait for the
        record and the relay's handshake (``None``: ``SESSION_START_TIMEOUT_S``,
        resolved in ``_spawn_session``); concurrent starts of one id share the
        first caller's task and therefore its bound. See
        ``_resume_answering_on_spawn`` for the caller that uses both.
        """
        session_id = resume or uuid.uuid4().hex[:12]
        task = self._session_starts.get(session_id)
        if task is None:
            spawned: asyncio.Future[int] = asyncio.get_running_loop().create_future()

            def child_spawned(pid: int) -> None:
                if not spawned.done():
                    spawned.set_result(pid)

            task = asyncio.create_task(
                self._spawn_session(
                    cwd,
                    provider,
                    model_id,
                    session_id,
                    effort,
                    on_spawned=child_spawned,
                    ready_timeout_s=ready_timeout_s,
                )
            )
            self._session_starts[session_id] = task
            self._session_spawned[session_id] = spawned

            def finished(done: asyncio.Task[int]) -> None:
                if self._session_starts.get(session_id) is done:
                    self._session_starts.pop(session_id, None)
                    self._session_spawned.pop(session_id, None)
                if not spawned.done():
                    # Ended without spawning (an existing owner, a refusal).
                    spawned.cancel()
                if not done.cancelled():
                    done.exception()  # retrieve failure even if the HTTP client left

            task.add_done_callback(finished)
        if on_spawned is not None:
            notify = on_spawned
            # Registered with the task above; never one without the other.
            self._session_spawned[session_id].add_done_callback(
                lambda signal: None if signal.cancelled() else notify(signal.result())
            )
        # Two resume requests share one constructor. A disconnected caller must
        # not cancel the other caller's operation; the startup deadline and
        # handoff lease still bound an abandoned request.
        return await asyncio.shield(task)

    async def _spawn_session(
        self,
        cwd: str,
        provider: str | None,
        model_id: str | None,
        session_id: str,
        effort: str | None = None,
        *,
        on_spawned: Callable[[int], None] | None = None,
        ready_timeout_s: float | None = None,
    ) -> int:
        """Spawn a daemon-owned session in a supervised CHILD process and let
        discovery adopt it.

        ``on_spawned`` is told the child's pid right after the spawn succeeds,
        and ``ready_timeout_s`` bounds the wait for its record and handshake
        (see ``_resume_answering_on_spawn`` for the caller that needs both).

        A child process, not an in-process session: the daemon is supervisable
        state (launchd restarts it), and a session living inside it would die
        with every restart — taking an in-flight turn with it. A child with
        its own pid gets the same lifetime as a terminal session: the daemon
        going away costs the phone its view, never the session its work. The
        child runs the registrant standalone (``python -m
        local_operator.session.runtime.process``), so the record + control socket path is
        literally the same code the TUI uses.
        """
        if not self.dial_registrants:
            # An observer daemon cannot adopt what it spawns (it never dials),
            # so a spawned child would be orphaned from its own control plane.
            raise RuntimeError("observer daemon cannot start sessions")
        from local_operator.mobile.attach_client import find_runtime_record
        from local_operator.paths import config_dir

        # A durable resume can already have an owner (including one started
        # by another surface). Acknowledge that verified owner, never the PID
        # of a losing speculative constructor.
        existing, _ = await asyncio.to_thread(find_runtime_record, config_dir(), session_id)
        if existing is not None:
            try:
                async with asyncio.timeout(SESSION_START_TIMEOUT_S):
                    await self._prepare_phone_record(existing)
                self._arm_phone_handoff(session_id)
                return existing.pid
            except BaseException:
                self.release_phone_view(session_id)
                raise

        # The runtime hosts the model's tools; withhold the desktop plane's
        # bearer from its launch environment as ``session.runtime.launch`` does
        # (PR #3022 QA round 1, Q1). Lazy for the same import-path reason.
        from local_operator.agent_shell import without_daemon_bearer
        from local_operator.session.runtime.launch import _prime_login_path

        # This hand-built spawn bypasses ``launch._runtime_env``, so it takes
        # that builder's PATH prime explicitly: launchd starts this daemon with
        # a bare PATH, and the child's bash tool must see the operator's login
        # PATH (Homebrew ``gh`` et al.). Free once the daemon's lineage is
        # primed; a thread because the first call runs a login shell.
        await asyncio.to_thread(_prime_login_path)
        env = dict(os.environ)
        without_daemon_bearer(env)
        env["LOP_MOBILE_CHILD_CWD"] = cwd
        if provider:
            env["LOP_MOBILE_CHILD_PROVIDER"] = provider
        else:
            env.pop("LOP_MOBILE_CHILD_PROVIDER", None)
        if model_id:
            env["LOP_MOBILE_CHILD_MODEL"] = model_id
        else:
            env.pop("LOP_MOBILE_CHILD_MODEL", None)
        # The birth level rides the channel ``session.runtime.launch`` already
        # uses for the desktop draft's chip, so the child applies it through the
        # one reader (``process.amain`` -> ``session_factory``'s birth_effort),
        # clamping to the model's ladder there. Popped when absent: a daemon
        # started from inside a session must not hand ITS level to a start that
        # asked for the configured default.
        if effort:
            env["LOP_MOBILE_CHILD_EFFORT"] = effort
        else:
            env.pop("LOP_MOBILE_CHILD_EFFORT", None)
        env["LOP_MOBILE_CHILD_RESUME"] = session_id
        # Unlike a viewer's synthesized birth seed these optional fields came
        # from the Start request itself, so they are deliberate overrides.
        if provider or model_id:
            env["LOP_MODEL_SELECTION_OVERRIDE"] = "1"
        else:
            env.pop("LOP_MODEL_SELECTION_OVERRIDE", None)
        # A deliberate Start is not speculative prewarming inherited from an
        # enclosing process. The child's existing adopt path mints this exact ID.
        env.pop("LOP_RUNTIME_DEFER_MATERIALISE", None)
        # …AND NEITHER IS IT AN ENGAGE, which the sibling above does not cover.
        # The claim is set in a WARM child's environment, so a daemon started
        # from inside a session inherits it and — without this line — hands every
        # session it starts a record claiming an engage that never happened, i.e.
        # the 300 s keep-alive window bought by the wrong fact. This spawn builds
        # its environment by hand rather than through ``launch._spawn_runtime``, so
        # it does not get that function's scrub (review round 1, M1). It DOES share
        # that function's spawn primitive (``spawn_disclaimed``, below).
        env.pop(ENGAGED_ENV, None)
        # A daemon started from a wake-owned runtime is not that supervisor.
        # Match the viewer spawn's ownership boundary: only the actual minting
        # supervisor may pass its owner token, never an inherited PID/marker.
        # Boot also strips these, but the exec-time environment is what a stop
        # sweep inspects, so clearing only after boot is too late (#3028 r5).
        from local_operator.wakes.owned_runtimes import stamp_child_env

        stamp_child_env(env)
        # The desktop bearer, for the same reason as the claim above: the viewer's spawn in
        # ``launch._spawn_runtime`` scrubs it and this one did not (#3002 review r2, R2-1).
        # A mobile daemon started from inside a desktop-owned tree would otherwise put the
        # bearer into this runtime's exec-time environment, where ``ps -E`` -- and so any
        # tool child of the session -- can read it (``agent_shell.DAEMON_BEARER_ENVS``).
        from local_operator.agent_shell import without_daemon_bearer

        without_daemon_bearer(env)
        # BOTH name axes, exactly as the viewer's own spawn in
        # ``session/runtime/launch.py`` does — this is the PHONE-started runtime,
        # and until now it was the one session start with no branding at all, so
        # every session begun from the phone showed up as a bare ``python3.x``
        # row in Activity Monitor for its whole life. The session id is truncated
        # to 8 to match ``launch.py``, so `ps` correlates the same handle from
        # either surface; `spawn_identity` applies the label only alongside a
        # planted image, because a labelled `argv[0]` costs the child its
        # `sys.executable` on Linux (see `procname.spawn_identity`).
        from local_operator import procname
        from local_operator.interpreter import SAFE_PATH_FLAG
        from local_operator.session.runtime.types import RUNTIME_MODULE

        argv0, executable = procname.spawn_identity(
            procname.LABEL_SESSION_ANON, id=str(session_id)[:8]
        )
        # A SURFACE DYING IS A DISPLAY EVENT, NOT A LIFECYCLE EVENT (operator,
        # 2026-11): closing or force-quitting any surface -- the app, the TUI, this
        # relay -- must never terminate a runtime. ``setsid`` alone does not buy
        # that on macOS. On 2026-10-09 an Activity Monitor force-quit SIGTERMed
        # nine detached runtimes within 17 ms because they still sat in the app's
        # macOS RESPONSIBILITY scope, which survives ``setsid`` and reparenting
        # (see ``local_operator.macos_disclaim``). Every other runtime spawn
        # (``launch._spawn_runtime``, standby warms, ``lop exec``) already goes
        # through ``spawn_disclaimed``. This one used ``create_subprocess_exec`` +
        # ``detached_popen_kwargs`` and so stayed in whatever responsibility chain
        # the relay sat in, e.g. a relay started from inside the app's tree.
        #
        # Constraints kept: the helper's fallback (non-macOS, missing symbols, a
        # refused attribute) is exactly the old ``Popen`` +
        # ``detached_popen_kwargs()`` -- Windows keeps its console detachment --
        # and it logs why it fell back, never silently. It is SYNCHRONOUS
        # (posix_spawn/Popen), so it runs off the loop. It returns a
        # ``Popen``/``DisclaimedProcess``, not an asyncio ``Process``: see
        # ``_spawn_watched_runtime`` for how exit and reaping are observed.
        loop = asyncio.get_running_loop()
        exited: asyncio.Future[int] = loop.create_future()
        process = await asyncio.to_thread(
            _spawn_watched_runtime,
            loop,
            exited,
            # ``python_argv``'s shape with the label in element 0: the label
            # replaces only argv[0], and ``SAFE_PATH_FLAG`` stays at index 1
            # because interpreter options are recognised only before ``-m``.
            # The flag is what this spawn gets from ``python_argv``: it passes
            # no ``cwd=`` either, so without it a daemon started from a checkout
            # of this project would run that checkout instead of the install —
            # the same defect as the viewer's spawn in
            # ``session/runtime/launch.py``, and harder to notice here because
            # nobody is watching a phone daemon's version. See
            # :mod:`local_operator.interpreter`.
            [
                argv0,
                SAFE_PATH_FLAG,
                "-m",
                # THE SPAWN CONTRACT, from its one home: the residency sweep's census
                # matches this module by this exact argv word, so a literal here could
                # drift from ``session/runtime/launch.py``'s without anything failing.
                RUNTIME_MODULE,
            ],
            spare=self._standby,
            executable=executable,
            env=env,
            # Detached stdio: the child speaks through its record and socket;
            # a pipe back to the daemon would die with the daemon and take
            # the child's stdout with it.
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        async def ready() -> None:
            while True:
                record, _ = await asyncio.to_thread(find_runtime_record, config_dir(), session_id)
                if record is not None:
                    if record.pid != process.pid:
                        raise RuntimeError("another runtime acquired this session; retry resume")
                    await self._prepare_phone_record(record)
                    return
                # Records are filesystem publication, with no in-process
                # notifier. Polling observes that fact; timeout only bounds a
                # wedged constructor and is never treated as proof of readiness.
                await asyncio.sleep(0.05)

        readiness = asyncio.create_task(ready())
        started = time.monotonic()
        if on_spawned is not None:
            on_spawned(process.pid)
        # Resolved here, at call time, not as a ``= SESSION_START_TIMEOUT_S``
        # default: a default binds the constant's value when the method is
        # defined, so the module constant would stop being the single knob for
        # the start deadline (tests and operators patch it on the module).
        if ready_timeout_s is None:
            ready_timeout_s = SESSION_START_TIMEOUT_S
        try:
            async with asyncio.timeout(ready_timeout_s):
                done, _ = await asyncio.wait(
                    {readiness, exited}, return_when=asyncio.FIRST_COMPLETED
                )
                if exited in done:
                    raise RuntimeError("session exited before becoming ready; check mobile logs")
                await readiness
                self._arm_phone_handoff(session_id)
                # INFO so phone start/resume latency is measurable from
                # mobile.log, which otherwise carries only warnings.
                logger.info(
                    "phone start %s: ready after %.1fs", session_id, time.monotonic() - started
                )
                return process.pid
        except BaseException as exc:
            logger.info(
                "phone start %s: failed after %.1fs (%s)",
                session_id,
                time.monotonic() - started,
                type(exc).__name__,
            )
            self.release_phone_view(session_id)
            # ``poll`` rather than ``returncode``: a sync process object only
            # learns its status when someone asks, and the watcher thread may not
            # have run yet. It is best-effort, not authoritative: on the ``Popen``
            # fallback (Linux, Windows) a ``poll`` racing the reaper thread's
            # blocking ``wait`` can still read ``None`` for a child that has just
            # exited (only ``DisclaimedProcess`` serialises the two on one lock).
            # That misread is harmless: the branch below only asks a published,
            # pid-matched owner to retire itself. ``find_runtime_record`` resolves
            # only a LIVE owner, so a dead child matches nothing, and a stale match
            # fails at connect, which the bounded wait below swallows. Either way
            # nothing is signalled.
            if process.poll() is None:
                # A known resume route can receive work from another surface
                # before this HTTP request finishes. Even a missing welcome is
                # not proof of an idle constructor: inbox/wake work starts
                # before publication. Only the owner's pristine-retire op may
                # decide to stop it. An unverifiable owner is left to its own
                # residency predicate, never blindly signalled by the relay.
                async def retire_if_pristine() -> None:
                    from local_operator.mobile.attach_client import AttachClient

                    record, _ = await asyncio.to_thread(
                        find_runtime_record, config_dir(), session_id
                    )
                    if record is None or record.pid != process.pid:
                        return
                    client = AttachClient(
                        lambda _projection: None,
                        lambda _reason: None,
                        locality="remote",
                        # Same reason as the phone attach above: the machine's key is
                        # what signs here and the log is this surface's only channel.
                        on_operator_prompt=lambda copy: logger.warning("relay: %s", copy),
                    )
                    try:
                        await client.connect(record, session_id)
                        await client.retire_if_pristine()
                    finally:
                        client.close()

                try:
                    await asyncio.wait_for(retire_if_pristine(), timeout=3)
                except (ConnectionError, RuntimeError, TimeoutError, OSError):
                    logger.debug("failed mobile startup left its owner to retire safely")
            raise
        finally:
            readiness.cancel()
            exited.cancel()
            await asyncio.gather(readiness, exited, return_exceptions=True)

    # -- slash command catalogue ----------------------------------------------------

    def slash_commands(self) -> list[dict[str, Any]]:
        """The phone's slash sheet: ONLY the commands the phone can run end to end.

        THE SCOPE COMES FROM THE ONE PLACE THAT CLASSIFIES IT, not from a second
        name list here. ``_slash_capabilities`` marks every registry command
        ``FRONTEND_LOCAL`` (the process drawing the widgets runs it: pickers,
        clipboard, session lifecycle, theme...) or ``AUTHORITATIVE_SESSION`` (the
        session's owner runs it, so any attached surface can). The phone is a
        remote surface with no terminal and no local handler for the first class,
        so offering it meant a tap that died with "terminal-only here" (issue
        #1869: 35 of the 46 entries it listed). The second class is exactly what
        the routed ``slash_result`` op reaches, which is what the composer sends;
        ``tests/unit/session/runtime/test_capability_surface.py`` pins that every
        one of those is dispatched by the runtime, so the sheet cannot offer a
        command the route does not run. A command that later gains structured
        phone behaviour (issue #1598) joins by changing its scope, not this list.

        Imported the TUI registry lazily (it pulls the app's command table).
        Cached PER LOCALE: the rows are a projection of the registry plus this
        request's resolved language, which the config watcher can move mid-
        process, so a single cache would serve the language of whichever request
        happened to arrive first.
        """
        # Resolve at the request boundary, the precedent this daemon already
        # follows for the relay's login page: nothing here activates a locale
        # process-wide, so the rows are rendered for THIS request's language.
        locale = resolve_language()
        cached = self._slash_commands.get(locale)
        if cached is not None:
            return cached
        # The PUBLIC seam, not the module's private `_slash_capabilities`:
        # production code reaching into a leading-underscore name is a
        # boundary the next refactor breaks silently (review round 1, R1-5).
        from local_operator.session.frontend_state import (
            CommandScope,
            slash_capabilities,
        )
        from local_operator.slash_commands import SLASH_COMMANDS, describe
        from local_operator.tui.autocomplete import ArgumentMode

        routed = {
            capability.command
            for capability in slash_capabilities()
            if capability.scope is CommandScope.AUTHORITATIVE_SESSION
        }
        cached = [
            {
                "name": cmd.name,
                # THE PHONE'S OWN COPY where the registry's names a control
                # this surface does not have (UX round 1, U5). The registry
                # description is written for a terminal: "(shift+tab cycles)"
                # is a key chord a touch device cannot send, and `/title
                # --refresh` points at a flag whose only reason to be spelled
                # out is the terminal help table. Every entry NOT listed here
                # ships the registry's words in the request's language, so this
                # stays a short exception list rather than a second catalogue.
                # The two overrides are deliberately NOT localised: their own
                # copy is a separate, translated-copy change (issue #1598).
                "description": _PHONE_SLASH_DESCRIPTIONS.get(cmd.name, describe(cmd, locale)),
                "aliases": list(cmd.aliases),
                "arguments": (
                    cmd.arguments.name.lower()
                    if isinstance(cmd.arguments, ArgumentMode)
                    else "none"
                ),
            }
            for cmd in SLASH_COMMANDS
            if cmd.name in routed
        ]
        self._slash_commands[locale] = cached
        return cached


# ---------------------------------------------------------------------------
# Web application
# ---------------------------------------------------------------------------


#: The phone's copy for ``POST /api/sessions/{id}/directory``, keyed by the
#: stable code the native app branches on. The app renders ``error`` VERBATIM,
#: so these strings are a published contract, not diagnostics: they are
#: deliberately plain, phone-sized sentences that do not name the transport,
#: the runtime generation or the relay.
#:
#: THREE CODES, AND ONLY THREE. The runtime can refuse a pristine retire for
#: several reasons ("session has work or history", "work arrived while stopping
#: was announced", "N viewer(s) still attached", a probe that failed, a runtime
#: too old to stop itself), and every one of them is mapped onto one of these
#: by :func:`_directory_refusal_code` rather than forwarded. The raw ``kept: …``
#: detail is a sentence written for a log, and a phone that echoed it would be
#: reciting the relay's internals back at the user.
_DIRECTORY_REFUSALS: dict[str, str] = {
    "session_has_history": (
        "This session already has messages, so its working directory can't change."
    ),
    "session_busy": ("This session is busy right now, so its working directory can't change."),
    "move_unavailable": "The working directory can't change right now.",
}


def _directory_refusal_code(detail: str) -> str:
    """Map the runtime's own ``kept: <why>`` detail onto a phone-facing code.

    Deliberately a SMALL, closed mapping: the runtime's vocabulary is wider than
    the phone's, and the extra detail is not something a user can act on
    differently. Two reasons ARE distinguishable and worth distinguishing —
    "this conversation already has content" is permanent for this session,
    while "work arrived while we were stopping" is a race the user can retry —
    so those two get their own codes and every other refusal falls to the
    generic ``move_unavailable``. Anything unrecognised must never be reported
    as a success, so the fallback is the refusal, not the happy path.
    """
    reason = detail.split(":", 1)[1].strip().lower() if ":" in detail else ""
    if "history" in reason:
        return "session_has_history"
    if "work arrived" in reason:
        return "session_busy"
    return "move_unavailable"


async def _wait_for_owner_to_unpublish(session_id: str, retired_pid: int, timeout: float) -> bool:
    """Wait, bounded, for a retiring owner's discovery record to disappear.

    THE ADOPTION GUARD: ``MobileDaemon.spawn_session`` reads the discovery
    record FIRST and adopts a live owner it finds (that is how a retried start
    reattaches instead of double-spawning). A successor engaged while the
    retiring owner's record is still on disk would therefore be handed the
    DYING runtime's pid and report a move that never happened — the exact
    same-id identity this route promises, silently broken. So the caller waits
    for the old record to go before spawning.

    ``retired_pid`` is matched rather than a bare existence check: a record
    that is already a DIFFERENT generation is not the owner we retired, and
    waiting for it would be waiting for the successor we are about to start.
    A fired bound returns False — the caller decides what to do with a
    retirement that will not settle, rather than blocking a request forever.
    """
    from local_operator.mobile.attach_client import find_runtime_record
    from local_operator.paths import config_dir

    deadline = time.monotonic() + timeout
    while True:
        record, _ = await asyncio.to_thread(find_runtime_record, config_dir(), session_id)
        if record is None or record.pid != retired_pid:
            return True
        if time.monotonic() >= deadline:
            return False
        # 50 ms: the owner unpublishes within a few hundred ms of the stop
        # ack, and the request is holding a phone's tap — a coarser poll would
        # add its granularity to the user-visible latency for no saving.
        await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------
# Turn supplements (memo §2.7) -- the relay's read routes
# ---------------------------------------------------------------------------

# The job shape (``_SUPPLEMENT_JOB``), the 10 MB cap and the suffix allowlist
# (``_SUPPLEMENT_FILE_TYPES``) are imported from
# ``session/media.py``: they belong to the ONE featured-file resolver
# (``resolve_supplement_file``) that this relay's local file route and a mesh owner
# answering a remote viewer both run. The private aliases keep existing readers on
# one spelling.

#: The read family's response policy (file-serving RFC D5; memo §2.7): the pair rides
#: EVERY response of both routes, errors included -- #2134 R4's lesson is that a policy
#: attached only to the success path is silently absent where it matters. Stamped by
#: ``_supplement_response`` at each return site below (the gate's refusals included).
_SUPPLEMENT_POLICY: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


def _notification_models() -> Any:
    """The desktop route module, imported lazily for its shared models.

    ONE VALIDATION, TWO TRANSPORTS (round-1 R7/Q5). The relay used to
    hand-roll these checks, and the two drifted exactly where a phone
    client would notice: five PATCH bodies and four list queries answered
    422 on the desktop and 200 here. The models, the item-id check, the
    transcript-anchor reader and the store-failure sentence now come from
    ``server/routes/desktop_notifications`` — server-tier, so imported at
    call time, the same rule the other relay adapters follow.
    """
    from local_operator.server.routes import desktop_notifications

    return desktop_notifications


#: Whether this process mounted the Guard relay twin (``/api/guard*``). ``features.guard`` is
#: the phone's only signal that those routes exist, so :func:`_feature_flags` republishes it
#: only while this is true: a relay that could not load the twin must not point a phone at
#: routes that 404. Set by :func:`_guard_relay_routes`, i.e. by ``build_app``.
_GUARD_TWIN_MOUNTED = False


def _guard_relay_routes(gate: Callable[[Request], Response | None]) -> list[Any]:
    """The Guard twin's routes (``mobile/guard_relay.py``), or none if they cannot load.

    Failing to load them must not take the phone's whole relay down (Guard is one Settings
    section, sessions are the product), so the failure is logged and the routes, and with
    them ``features.guard``, are simply absent: the phone then shows its calm "unavailable"
    line and makes no Guard request.
    """
    global _GUARD_TWIN_MOUNTED
    try:
        from local_operator.mobile import guard_relay
        from local_operator.paths import config_dir

        mounted = guard_relay.routes(gate, config_dir=config_dir)
    except Exception:  # noqa: BLE001 - one section of the app, never the relay's startup
        logger.warning("relay: Guard twin unavailable", exc_info=True)
        mounted = []
    _GUARD_TWIN_MOUNTED = bool(mounted)
    return mounted


def _notification_refusal(error: BaseException) -> Response | None:
    """This relay's answer for a classified store failure, or None (Q5).

    The same ``store_unavailable`` code and sentence the desktop route sends,
    so the phone can word it instead of painting a bare "Internal Server
    Error". ``None`` means "not a store failure": the caller re-raises rather
    than inventing a disposition.
    """
    from starlette.responses import JSONResponse

    from local_operator.paths import config_dir
    from local_operator.server.routes.desktop_notifications import notifications_refusal
    from local_operator.session.store_failures import store_failure

    # A cursor sqlite cannot bind is the WIRE's refusal, not a store failure:
    # the shared `NotificationsQuery` validator answers 422 for it, and this is
    # the backstop for any path that reaches the store first (QA round 2).
    if isinstance(error, OverflowError):
        return JSONResponse(
            {"error": "cursor is out of range", "code": "invalid_cursor"},
            status_code=422,
        )
    failure = store_failure(error, config_dir())
    if failure is None:
        return None
    return JSONResponse(
        {
            "error": notifications_refusal(failure, config_dir()),
            "code": failure.code,
        },
        status_code=failure.status,
    )


def _verify_location_key_sync(headers: Any) -> str:
    """Verify X-Lop-Device + X-Lop-Device-Key custody; return verified install_id or ''.

    Pure read of the custody device registry (via ``push_devices.verify_device_key``)
    — run via ``asyncio.to_thread``. Bare ``X-Lop-Device`` or
    ``X-Lop-Operator-Device-Id`` without the matching ``X-Lop-Device-Key`` never
    yields a device id.
    """
    from local_operator.mobile import push_devices as _pd
    from local_operator.paths import config_dir as _cd

    def _h(hdr_name: str) -> str:
        try:
            v = (
                headers.get(hdr_name)
                or headers.get(hdr_name.lower())
                or headers.get(hdr_name.upper())
            )
        except AttributeError:
            return ""
        return str(v or "").strip()

    install_id = _h("X-Lop-Device")
    device_key = _h("X-Lop-Device-Key") or _h(_pd.DEVICE_KEY_HEADER)
    if not install_id or not device_key:
        return ""
    try:
        ok = _pd.verify_device_key(Path(_cd()), install_id=install_id, device_key=device_key)
    except Exception:  # noqa: BLE001
        return ""
    return install_id if ok else ""


async def _forward_location_command(
    *,
    daemon: Any,
    entry: Any,
    body: dict[str, Any],
    headers: Any,
) -> Response:
    """Forward a verified phone ``location_provide``/``location_cancel`` to its runtime.

    Isolated from ``_local_command`` so custody checks stay in one place and
    ``_local_command`` stays under pyright's complexity budget. Identity comes
    ONLY from ``_verify_location_key_sync``; caller body identity keys are
    stripped and ``relay_auth_device_id`` is stamped only by daemon.
    """
    from local_operator.paths import config_dir as _loc_cfg_dir
    from local_operator.places.broker import record_phone_sensor as _rp_sensor
    from local_operator.places.http_api import app_caps_from_headers

    op = str(body.get("op") or "")
    caller_dev = await asyncio.to_thread(
        _verify_location_key_sync, headers if headers is not None else {}
    )
    if not caller_dev:
        return JSONResponse({"error": "device_identity_unverified"}, status_code=403)
    caps = app_caps_from_headers(headers) if headers is not None else []
    if op == "location_provide":
        await asyncio.to_thread(
            _rp_sensor,
            _loc_cfg_dir(),
            caller_dev,
            app_capabilities=caps,
            connected=True,
        )
    forward = {
        k: v
        for k, v in body.items()
        if k
        not in (
            "device_id",
            "auth_device_id",
            "relay_auth_device_id",
            "local_device_id",
            "transport_device_id",
            "local_authority",
            "cert_device_id",
            "location_device_id",
            "session_id",
            "req",
            "op",
        )
    }
    forward["relay_auth_device_id"] = caller_dev
    if entry is None or entry.writer is None:
        return JSONResponse(
            {"error": "session not connected", "code": "session_not_connected"},
            status_code=409,
        )
    try:
        reply = await daemon.request(entry.record.pid, op, **forward)
    except KeyError:
        return JSONResponse(
            {"error": "session not connected", "code": "session_not_connected"},
            status_code=409,
        )
    except TimeoutError:
        return JSONResponse({"error": "location_timeout"}, status_code=504)
    except ValueError as exc:
        code = getattr(exc, "code", "") or "invalid_fix"
        return JSONResponse({"error": str(code), "code": str(code)}, status_code=422)
    except (ConnectionError, OSError):
        return JSONResponse({"error": "session_not_connected"}, status_code=503)
    if op == "location_cancel":
        return JSONResponse(
            {
                "ok": True,
                "status": reply.get("status") or "cancelled",
            }
        )
    if reply.get("ok") is True:
        return JSONResponse(
            {
                "ok": True,
                "status": reply.get("status") or "accepted",
                "request_id": reply.get("request_id") or str(forward.get("request_id") or ""),
            }
        )
    code = str(reply.get("error") or reply.get("code") or "location_error")
    http_status = reply.get("http_status")
    status_code = (
        int(http_status)
        if isinstance(http_status, int)
        and not isinstance(http_status, bool)
        and 400 <= http_status <= 599
        else 422
    )
    return JSONResponse({"error": code, "code": code}, status_code=status_code)


async def _local_command_cold_paths(
    *,
    accept_waking: Any = None,
    answer: Any = None,
    body: Any = None,
    detail: Any = None,
    dropped_proof: Any = None,
    entry: Any = None,
    op: Any = None,
    outcome: Any = None,
    resolved: Any = None,
    session_id: Any = None,
    receipt: Any = None,
    daemon: Any = None,
    uploads: Any = None,
    relay_root: Any = None,
    _answer_cold: Any = None,
    config_dir: Any = None,
) -> Any:
    """Cold-start prompt and cold ask-answer branches."""
    if op == "prompt" and (starting := daemon.start_receipts().starting.get(session_id)):
        from local_operator.mobile.attach_client import fit_request_frame
        from local_operator.wakes.spooled import await_spool_write

        if body.get("files") or body.get("audio"):
            raise KeyError(session_id)
        frame = {**body, "session_id": session_id, "op": op, "req": 1}
        if resolved is not None:
            await uploads.publish(resolved)
        else:
            frame = await fit_request_frame(frame)
        command = ContinuationCommand.from_json(frame)
        async with starting.writer:
            if command.command_id not in starting.queued:
                await await_spool_write(_queue_first_prompt, relay_root, starting.cwd, command)
                starting.queued.add(command.command_id)
        return (JSONResponse(receipt("queued")), answer, detail, outcome)
    if op == "prompt" and entry is None:
        if _durable_user_session_dir(session_id) is None:
            raise KeyError(session_id)
        if not daemon.dial_registrants:
            raise RuntimeError("observer daemon cannot wake sessions")
        from local_operator.mobile.attach_client import continue_command

        command = ContinuationCommand.from_json(
            {**body, "session_id": session_id, "images": body.get("images", [])}
        )
        if resolved is not None:
            await uploads.publish(resolved)

        async def _deliver_prompt(on_constructing: Callable[[], None]) -> str:
            # ADR 0009: keep the phone's origin; hold standby engage slot (upstream).
            with daemon._standby.for_engage():
                client, detail = await continue_command(
                    config_dir(),
                    command,
                    origin="mobile",
                    # The BOOT deadline, decoupled from the 15 s ack.
                    deadline_s=PROMPT_WAKE_DEADLINE_S,
                    on_constructing=on_constructing,
                )
            client.close()
            return detail

        detail, waking = await _prompt_wake(
            daemon, session_id, command.command_id, _deliver_prompt, accept_waking=accept_waking
        )
        answer = receipt(detail)
        if waking:
            answer["waking"] = True
        return (JSONResponse(answer), answer, detail, outcome)
    if op in _ASK_ANSWER_OPS and (not _session_is_live(daemon, session_id)):
        if _durable_user_session_dir(session_id) is None:
            return (
                JSONResponse(
                    {"error": _ask_gone_copy(op), "code": "ask_session_gone"}, status_code=409
                ),
                answer,
                detail,
                outcome,
            )
        if op == "ask_dismiss":
            from local_operator.asks.dismiss import dismiss_cold

            outcome = await dismiss_cold(
                config_dir(),
                session_id,
                str(body.get("ask_id") or ""),
                by=str(body.get("by") or ""),
                reason=str(body.get("reason") or "") or None,
            )
            if outcome.get("ok"):
                await daemon._repaint_stopped_screen(session_id)
                return (JSONResponse({"ok": True, "detail": "dismissed"}), answer, detail, outcome)
            if outcome.get("code") != "ask_owner_present":
                raise ValueError(str(outcome.get("error") or "the dismissal was refused"))
        return (await _answer_cold(session_id, op, body, dropped_proof), answer, detail, outcome)
    return (None, answer, detail, outcome)


def build_app(daemon: MobileDaemon):
    """The Starlette app. Imported inside the function so ``lop`` without the
    server extra never pays for starlette at startup."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import (
        FileResponse,
        HTMLResponse,
        JSONResponse,
        PlainTextResponse,
        RedirectResponse,
        Response,
        StreamingResponse,
    )
    from starlette.routing import BaseRoute, Mount, Route

    class SessionEventResponse(StreamingResponse):
        """Close a stream's attachment even when ASGI cancels this response task.

        Two losses are covered separately. Starlette does not reliably finalize
        an async-for body blocked between sends, so the generator is closed
        explicitly; and a cancellation that lands before the generator's first
        ``__anext__`` — a parked ``http.response.start`` — leaves ``aclose()``
        on that generator a no-op, so ``release`` carries the detach itself. The
        streams here attach inside their iterators, which already keeps a
        never-consumed response free of a subscriber; giving the response the
        release as well is what stops that guarantee from depending on where
        the attach happens to sit.
        """

        def __init__(
            self,
            *args: Any,
            release: Callable[[], None] | None = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self._release = release

        async def stream_response(self, send) -> None:
            try:
                await super().stream_response(send)
            finally:
                # async-for does not close its generator when sending a chunk
                # raises. Explicit closure also covers cancelled proxy streams;
                # otherwise their unseen subscriber can pin a viewer forever.
                await _cleanup_stream(getattr(self.body_iterator, "aclose", None))
                await _cleanup_stream(self._release)

    from local_operator.mobile import image_uploads
    from local_operator.mobile.remote_sessions import RemoteSessionError, RemoteViews
    from local_operator.mobile.remote_sessions import (
        admit_command as admit_remote_command,
    )
    from local_operator.mobile.remote_sessions import (
        public_error as remote_public_error,
    )
    from local_operator.mobile.remote_sessions import (
        resolve_owner as resolve_remote_owner,
    )
    from local_operator.mobile.remote_sessions import visible_mesh_history
    from local_operator.notifications.team_restore import (
        TeamRestoreOpen,
        check_team_restore_item,
    )
    from local_operator.paths import config_dir as _relay_config_dir

    # Hold retry receipts for the same interval as a cold mobile wake.
    uploads = image_uploads.ImageUploads(PROMPT_WAKE_DEADLINE_S)
    relay_root = _relay_config_dir()
    remote_views = RemoteViews()

    async def remote_row(session_id: str) -> Any:
        # Existing local identity wins. Never place a peer's PID in SessionTable:
        # PIDs are device-local and would alias an unrelated local conversation.
        if _entry_for_session(daemon, session_id) is not None:
            return None
        if (
            await asyncio.to_thread(_durable_user_session_dir, session_id, root=relay_root)
            is not None
        ):
            return None
        return await asyncio.to_thread(resolve_remote_owner, relay_root, session_id)

    def remote_failure(error: Exception, *, command: bool = False) -> Response:
        failure = remote_public_error(error, command=command)
        return JSONResponse(failure.payload(), status_code=failure.status)

    async def remote_ranged_response(
        request: Request,
        fetch: Callable[..., Awaitable[tuple[dict[str, Any], bytes]]],
        headers: dict[str, str],
        *,
        mime: Callable[[str], str] = lambda declared: declared,
        buffer_cap: int | None = None,
    ) -> Response:
        """Stream one owner blob to HTTP with Range, one bounded mesh chunk at a time.

        ``fetch(offset=, length=, expected_media_id=)`` is the purpose's chunk call
        (retained media or a supplement); ``headers`` is the route family's policy;
        ``mime`` maps the PEER'S declared type to the one this viewer will serve —
        the supplement routes never let a peer choose ``text/html`` at this origin.
        Refusals raise; callers map them through ``remote_failure``.

        ``buffer_cap`` switches to collect-then-send for a body with a known cap
        (featured files, 10 MB): a streamed body has already sent ``200`` before a
        later chunk can be refused, so a mid-transfer mutation or grant revoke would
        reach the phone as a short read, not the ``409``/``403`` the contract names.
        Collecting the requested window first (every chunk still its own
        re-authorized, identity-checked frame) lets those refusals be real statuses.
        A peer-declared ``total`` over the cap is ``413 remote_too_large`` HERE: the
        owner applies the same cap, but the viewer does not trust the owner to.
        Uncapped bodies (retained media, sounds) keep streaming; there a mid-stream
        refusal is a truncated body (docs/mobile.md).
        """
        from local_operator.network.sync import SYNC_CHUNK_BYTES

        metadata, first_byte = await fetch(offset=0, length=1, expected_media_id=None)
        total = metadata["total"]
        if buffer_cap is not None and total > buffer_cap:
            raise RemoteSessionError("remote_too_large", 413)
        served_mime = mime(metadata["mime"])
        window = _range_window(request.headers.get("range", ""), total)
        headers = {"Accept-Ranges": "bytes", **headers}
        if window == "unsatisfiable":
            headers["Content-Range"] = f"bytes */{total}"
            return Response(status_code=416, headers=headers)
        start, end = window if window is not None else (0, total - 1)
        if window is not None:
            headers["Content-Range"] = f"bytes {start}-{end}/{total}"
        headers["Content-Length"] = str(max(0, end - start + 1))

        async def chunks():
            offset = start
            if offset == 0 and first_byte and end >= 0:
                yield first_byte
                offset = 1
            while offset <= end:
                # One bounded request at a time. Cancellation closes this
                # coroutine-owned courier socket, not an uncancellable worker
                # thread; no next byte window is requested after disconnect.
                # Each chunk is its own mesh frame, so the owner re-authorizes
                # the view grant before every one (a revoke stops the next).
                reply, data = await fetch(
                    offset=offset,
                    length=min(SYNC_CHUNK_BYTES, end - offset + 1),
                    expected_media_id=metadata["media_id"],
                )
                if reply["total"] != total or reply["mime"] != metadata["mime"]:
                    raise RemoteSessionError("remote_media_changed", 409)
                if buffer_cap is not None and not data:
                    # A hostile/broken owner answering empty would spin forever
                    # while nothing has been sent; refuse instead.
                    raise RemoteSessionError("remote_media_changed", 409)
                yield data
                offset += len(data)

        if buffer_cap is not None:
            # Bounded by buffer_cap (checked above); any refusal raises before a
            # single header leaves, so the caller answers a real status.
            body = bytearray()
            async for part in chunks():
                body.extend(part)
                if len(body) > buffer_cap:
                    raise RemoteSessionError("remote_too_large", 413)
            if len(body) != max(0, end - start + 1):
                # Over/under-long replies would contradict Content-Length.
                raise RemoteSessionError("remote_media_changed", 409)
            return Response(
                bytes(body),
                status_code=206 if window is not None else 200,
                media_type=served_mime,
                headers=headers,
            )
        return SessionEventResponse(
            chunks(),
            status_code=206 if window is not None else 200,
            media_type=served_mime,
            headers=headers,
        )

    async def remote_media_response(request: Request, owner_row: Any, kind: str) -> Response:
        from local_operator.mobile.remote_sessions import async_media_chunk

        entry_id = request.query_params.get("entry", "")
        if not entry_id or kind not in ("image", "video", "file"):
            return JSONResponse({"error": "invalid_media_reference"}, status_code=400)
        try:
            index = int(request.query_params.get("i", "0"))
            if index < 0:
                raise ValueError
        except ValueError:
            return JSONResponse({"error": "invalid_media_index"}, status_code=400)
        headers = {
            "Cache-Control": "private, max-age=31536000, immutable",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
        }
        if kind == "file":
            headers["Content-Disposition"] = "attachment"

        def fetch(**window: Any) -> Awaitable[tuple[dict[str, Any], bytes]]:
            return async_media_chunk(
                relay_root, owner_row, entry_id=entry_id, index=index, kind=kind, **window
            )

        try:
            return await remote_ranged_response(request, fetch, headers)
        except (RemoteSessionError, MeshRefusal, ConnectionError, TimeoutError) as exc:
            return remote_failure(exc)

    async def remote_supplement_response(
        request: Request, owner_row: Any, kind: str, ref: str, index: int
    ) -> Response:
        """A remote Highlight's featured file (``file``) or sound (``sound``) bytes.

        Same Range streaming as retained media, but the supplement family's policy:
        ``no-store`` (a featured file is read as it is NOW on the owner, so it must
        not be cached as immutable) plus ``nosniff`` and a sandbox CSP. The served
        type is re-derived HERE from the peer's declaration: a file must be one of
        the local allowlist's own types (``_SUPPLEMENT_FILE_TYPES``) and a sound
        must be ``audio/*``; anything else is ``application/octet-stream`` /
        refused, so no owner — buggy or hostile — gets ``text/html`` served from
        this relay's cookie-bearing origin.
        """
        from local_operator.mobile.remote_sessions import async_supplement_chunk
        from local_operator.session.media import SUPPLEMENT_FILE_MAX_BYTES

        headers = {
            **_SUPPLEMENT_POLICY,
            "Content-Security-Policy": "default-src 'none'; sandbox",
        }
        allowed_files = frozenset(_SUPPLEMENT_FILE_TYPES.values())

        def served(declared: str) -> str:
            if kind == "sound":
                if not declared.startswith("audio/"):
                    raise RemoteSessionError("remote_media_missing", 404)
                return declared
            chosen = declared if declared in allowed_files else "application/octet-stream"
            if not chosen.startswith("image/"):
                headers["Content-Disposition"] = "attachment"
            return chosen

        def fetch(**window: Any) -> Awaitable[tuple[dict[str, Any], bytes]]:
            return async_supplement_chunk(
                relay_root, owner_row, kind=kind, ref=ref, index=index, **window
            )

        try:
            return _supplement_response(
                await remote_ranged_response(
                    request,
                    fetch,
                    headers,
                    mime=served,
                    # Featured files have the local 10 MB cap, so they are collected
                    # before sending (refusals stay statuses); sounds have no cap and
                    # keep streaming, as retained media does.
                    buffer_cap=SUPPLEMENT_FILE_MAX_BYTES if kind == "file" else None,
                )
            )
        except (RemoteSessionError, MeshRefusal, ConnectionError, TimeoutError) as exc:
            return _supplement_response(remote_failure(exc))

    async def remote_supplement_document(owner_row: Any, digest: str) -> Response:
        """A remote Highlight component, assembled HERE, answered as JSON ``{html}``.

        The viewer collects the owner's RAW component (capped at
        ``SUPPLEMENT_DOCUMENT_MAX_BYTES``) and runs its own
        ``assemble_stored_component``, so the document's CSP comes from the build
        serving this phone, never from the peer. Still JSON, never ``text/html``.
        """
        from local_operator.mobile.remote_sessions import async_supplement_chunk
        from local_operator.network.sync import SYNC_CHUNK_BYTES
        from local_operator.session.media import SUPPLEMENT_DOCUMENT_MAX_BYTES
        from local_operator.supplements.document import assemble_stored_component

        collected = bytearray()
        try:
            metadata, data = await async_supplement_chunk(
                relay_root,
                owner_row,
                kind="document",
                ref=digest,
                index=0,
                offset=0,
                length=SYNC_CHUNK_BYTES,
            )
            total: int = metadata["total"]
            identity: str = metadata["media_id"]
            # Re-applied HERE, not trusted from the owner: this relay buffers the
            # blob to assemble it, so its own cap bounds its own memory.
            if total > SUPPLEMENT_DOCUMENT_MAX_BYTES:
                raise RemoteSessionError("remote_too_large", 413)
            collected.extend(data)
            while len(collected) < total:
                metadata, data = await async_supplement_chunk(
                    relay_root,
                    owner_row,
                    kind="document",
                    ref=digest,
                    index=0,
                    offset=len(collected),
                    length=SYNC_CHUNK_BYTES,
                    expected_media_id=identity,
                )
                if metadata["total"] != total or not data:
                    raise RemoteSessionError("remote_media_changed", 409)
                collected.extend(data)
        except (RemoteSessionError, MeshRefusal, ConnectionError, TimeoutError) as exc:
            return _supplement_response(remote_failure(exc))
        try:
            html_document = assemble_stored_component(bytes(collected).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return _supplement_response(
                JSONResponse({"error": "no such supplement"}, status_code=404)
            )
        return JSONResponse({"html": html_document}, headers=dict(_SUPPLEMENT_POLICY))

    # One per app: the memo holds the model sheet's last build for THIS daemon,
    # and a fresh app (every test's) starts cold.
    models_memo = _ModelsMemo(_models_payload, _models_fingerprint)
    # A finished background peer read rings the list, so an open stream repaints
    # with the fresh remote rows instead of waiting for an unrelated ring.
    peer_rows_refresher = _PeerRowsRefresher(daemon.table.notify_list_changed)

    # -- auth helpers -----------------------------------------------------------

    def authed(request: Request) -> bool:
        if not daemon.password:
            return False
        return verify_cookie(request.cookies.get(COOKIE_NAME), daemon.password)

    def cross_origin_mutation(request: Request) -> Response | None:
        """SameSite cookies do not separate sibling personal-tunnel subdomains.

        A page on another owner's hostname can send a simple text/plain POST
        carrying this host's cookies. Compare the exact authority before any
        mutation; the authenticated tunnel gateway independently verifies the
        public HTTPS Origin before forwarding to this loopback HTTP server.
        Non-browser local API callers legitimately have no Origin header.
        """
        if request.method in {"GET", "HEAD", "OPTIONS"}:
            return None
        origin = request.headers.get("origin")
        host = request.headers.get("host", "")
        if (
            origin is not None and origin not in {f"http://{host}", f"https://{host}"}
        ) or request.headers.get("sec-fetch-site") == "cross-site":
            note_reason(request.scope, "cross_origin")
            return JSONResponse({"error": "same-origin request required"}, status_code=403)
        return None

    def gate(request: Request) -> Response | None:
        """None = allowed. Browsers get the login redirect, API calls a 401 —
        the split contract the health check asserts."""
        origin_denied = cross_origin_mutation(request)
        if origin_denied is not None:
            return origin_denied
        if authed(request):
            return None
        if request.url.path.startswith("/api/"):
            # A reason code on the request log's entry (QA round 1, Q3): a 401
            # with an empty reason could not be told apart from a handler's own.
            note_reason(request.scope, "unauthorized")
            return JSONResponse({"error": "authentication required"}, status_code=401)
        return RedirectResponse("/login", status_code=303)

    def secure_cookie(response: Response, request: Request) -> None:
        # Secure only when the request arrived over TLS (the tunnel case);
        # plain loopback HTTP must still set the cookie or first-run dev is
        # impossible. HttpOnly + SameSite=Lax always: the cookie is never
        # read from JS and never rides a cross-site POST.
        response.headers["Cache-Control"] = "no-store"
        return None

    # -- routes -------------------------------------------------------------------

    async def healthz(request: Request) -> Response:
        return JSONResponse(
            {
                "ok": True,
                "version": PROTOCOL_VERSION,
                "sessions": len(daemon.table.entries),
                "dist": _DIST_DIR.exists(),
            }
        )

    async def login_page(request: Request) -> Response:
        if authed(request):
            return RedirectResponse("/", status_code=303)
        return HTMLResponse(await asyncio.to_thread(_render_login_html))

    async def login_submit(request: Request) -> Response:
        denied = cross_origin_mutation(request)
        if denied is not None:
            return denied
        form = await request.form()
        candidate = str(form.get("password", ""))
        if not daemon.password or not check_password(candidate, daemon.password):
            note_reason(request.scope, "login_failed")
            return HTMLResponse(
                await asyncio.to_thread(_render_login_html, error=True),
                status_code=401,
            )
        response = RedirectResponse("/", status_code=303)
        secure = request.url.scheme == "https"
        response.set_cookie(
            COOKIE_NAME,
            sign_cookie(daemon.password),
            max_age=30 * 24 * 3600,
            httponly=True,
            samesite="lax",
            secure=secure,
        )
        return response

    async def logout(request: Request) -> Response:
        if authed(request) and cross_origin_mutation(request) is None:
            await uploads.logout(request, daemon.password or "")
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(COOKIE_NAME)
        # Drafts and uncertain command bodies are private authenticated state.
        # The browser, not JavaScript lifecycle guesses, owns complete cleanup
        # when this cookie's user signs out.
        response.headers["Clear-Site-Data"] = '"storage"'
        return response

    async def mark_png(request: Request) -> Response:
        """The LO mark — unauthenticated because the login page needs it
        before a cookie exists. It is a public brand asset, not a secret."""
        path = _STATIC_DIR / "mark.png"
        if not path.exists():
            return PlainTextResponse("mark missing", status_code=404)
        # no-store: a phone that loaded this while the wheel lacked the file
        # cached the 404 and kept showing a broken image after the fix. The
        # asset is tiny; the freshness guarantee is worth more than the cache.
        response = FileResponse(path, media_type="image/png")
        response.headers["Cache-Control"] = "no-store"
        return response

    async def favicon_ico(request: Request) -> Response:
        """The multi-size ICO — unauthenticated like ``mark_png`` because it is a
        public brand asset fetched without a session cookie: by the browser's or
        Electron's implicit ``/favicon.ico`` probe and the login page before auth."""
        path = _STATIC_DIR / "favicon.ico"
        if not path.exists():
            return PlainTextResponse("favicon missing", status_code=404)
        # no-store for the same reason as mark_png: a cached 404 or stale icon
        # outlives the fix, and 4.5 KB is cheap to serve fresh every time.
        response = FileResponse(path, media_type="image/x-icon")
        response.headers["Cache-Control"] = "no-store"
        return response

    async def manifest(request: Request) -> Response:
        """The web app manifest — unauthenticated because the OS fetches it
        without the session cookie, and it holds nothing but the app's name,
        colours and the public mark. URLs are relative on purpose: a tunnel may
        mount the app under a path, and an absolute ``/`` would escape it."""
        response = JSONResponse(_WEB_MANIFEST, media_type="application/manifest+json")
        # no-store for the same reason as the mark: a cached error or stale
        # manifest on a phone outlives the fix.
        response.headers["Cache-Control"] = "no-store"
        return response

    async def index(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        if not _DIST_DIR.exists():
            return PlainTextResponse(
                "mobile web bundle not built — run: "
                "cd local_operator/mobile/web && pnpm install && pnpm build",
                status_code=503,
            )
        response = FileResponse(_DIST_DIR / "index.html")
        response.headers["Cache-Control"] = "no-store"  # the SPA shell; assets are hashed
        return response

    async def _list_frame(
        include_peers: bool = False, include_temporary: bool = False
    ) -> dict[str, Any]:
        """The session-list payload, in ONE place because it goes out two ways.

        ``/api/sessions`` and the ``sessions`` event frame are the same answer
        on two transports, and the phone's home screen reads the SECOND — so a
        marker added to only one of them would be a marker the screen never
        sees. The name is the thing a client keys on, so it is spelled once,
        and ``include_peers`` is a parameter of THIS function rather than a
        branch in the route for the same reason: both transports take the flag,
        or a phone that asked for the mesh watches its remote rows vanish on
        the next repaint.

        ``include_peers`` appends the sessions OTHER devices hold — the
        federated listing (``mobile.mesh.remote_session_rows``) after the local
        rows, the desktop listing's own "page first, then the extras" order.
        FALSE by default, and the default is the contract: a client that did
        not ask sees the byte-identical answer it always did, and on a machine
        in no network the read opens no socket (``session.peer_rows``' own
        zero-relay short circuit, inherited here). The read is a loopback
        fan-out behind a TTL cache, so it runs on a worker thread; the rows
        carry the peer's ``created_at`` claim, whose non-number shape the
        projection has ALREADY read as the no-claim zero — an old-build peer
        falls through the ordinary bins, never a crash and never special-cased
        here.

        ``degraded`` is present on every frame, empty when the durable half was
        read: the same additive shape the desktop listing uses, so a client can
        tell "nothing to report" from "this server is too old to know" (see
        ``DEGRADED_DURABLE_LISTING``).

        ``capabilities`` rides HERE for the same single-source reason: the phone
        shows the voice mic iff ``stt.available`` is true, so both transports
        must carry the same answer. ``features`` is the lifted feature-flag dict
        (:func:`_feature_flags` — lazy; its static half memoised, its live half
        resolved per negotiation; empty when the server module is
        absent; a missing key means "this build does not have it", never an
        error). ``stt`` is ``mobile.stt.stt_availability()``, TTL-cached inside
        that module so this payload's repaint cadence never becomes a
        credential-store read cadence. An OLD daemon omits the key entirely, and
        the web's rule for absence is the same as for ``available: false``:
        hide the mic. ``session_tags`` is the same shape for the tag routes:
        ``{"available": true}`` because they exist in this build, absent on an
        older relay, and never a substitute for ``features.session_tags``.

        ``unread`` rides beside ``degraded`` for the same single-source reason
        (push/ack-sync S1 [ADR 0006 §1.1 @22e2cce2]): it is the SAME aggregate
        ``GET /api/attention/unread`` serves, so the badge number and the rows
        the app paints cannot disagree. It is a SIBLING of ``degraded`` -- not
        inside ``capabilities``, whose rule is that a missing key means "this
        build does not have it": a badge read from there would be
        absent-by-construction on every older relay, where absence must mean
        "unknown, do not touch the badge".
        """
        from local_operator.mobile.stt import stt_availability
        from local_operator.paths import config_dir

        # A copy: ``summaries()`` hands out the cache, and the appends below are
        # this request's answer, not the table's state.
        sessions = [dict(row) for row in await daemon.table.summaries()]
        # Strip the internal marker before peer merging or any fallible enrichment.
        status_only = {}
        for row in sessions:
            state = row.pop("_status_only", None)
            if state is not None:
                status_only[row["session_id"]] = state
                # A failed read must not clear a new question or resurrect an
                # old one by reverting to the unwatched, frozen projection.
                if state.latest is not None:
                    row["asks_open"], opened = state.latest
                    row.pop("ask_opened_at_ms", None)
                    if opened:
                        row["ask_opened_at_ms"] = opened
        # TEMPORARY CHATS only for a client that asked (``include_temporary``,
        # gated on ``features.temporary_chats``): both transports take the flag,
        # for the reason ``include_peers`` does — the home screen reads the SSE
        # stream, and a flag honoured only by the GET would empty its group.
        if not include_temporary:
            sessions = [row for row in sessions if row.get("temporary") is None]
        if include_peers:
            # Never waits on the mesh fan-out once a listing exists: see
            # ``_PeerRowsRefresher`` (the 1.1-2.8 s read that made the phone's
            # every resume wait).
            peers = await peer_rows_refresher.rows(config_dir(), set(daemon.table.pins))
            for row in peers:
                # Remote rows carry the local row's ALWAYS-PRESENT shape with
                # the empty values, not an omitted key. Their assignment lives
                # in the other device's store, so this relay has nothing to
                # read -- and nothing to write, which is why the route below
                # refuses a remote id with 404 rather than needing a flag.
                row["tags"] = []
                row["primary"] = None
            sessions.extend(dict(row) for row in peers)
        pin_order = {sid: i for i, sid in enumerate(daemon.table.pins)}
        for row in sessions:
            if row.get("pinned") and row["session_id"] in pin_order:
                row["pin_order"] = pin_order[row["session_id"]]
        notifications_frame, feature_flags = await asyncio.to_thread(
            lambda: (_notifications_frame(sessions, status_only), _feature_flags())
        )
        return {
            "sessions": sessions,
            "degraded": daemon.table.listing_degraded(),
            # Read bare-observer, NOT awaited: it is the aggregate THIS build
            # computed (see ``unread_snapshot``), so the block cannot be served
            # from a later rebuild than the rows it sits beside.
            "unread": daemon.table.unread_block(),
            # The inbox badge (docs/design/notifications-inbox.md §5.4), read
            # per frame like ``unread``: a stale badge is the one thing a phone
            # must not show, and this answer is cheap beside it. AN UNREADABLE
            # STORE OMITS THE KEY (Q4-2): the wire's contract is that a missing
            # block reads as "this relay has no inbox", and a present ``{}``
            # would let a renderer paint a zero over a real badge.
            **notifications_frame,
            "capabilities": {
                # D11: the relay's own inbox receipt door, advertised so native
                # can turn its receipt feed on instead of probing a refusal.
                # Sourced from core's feature registry (`notifications_seen`), so
                # the phone keys on ONE fact rather than a relay-side literal.
                "features": feature_flags,
                "human_unread": 1,
                "i18n": {"catalogues": 1},
                "stt": await stt_availability(),
                # Relay capability advertising ``GET /api/voice-profiles`` and
                # ``POST /api/voice-profiles/{profile_id}/samples`` so mobile
                # clients can inspect Voice Lock profiles and upload phone
                # microphone calibration samples without probing older relays.
                "voice_profiles": 1,
                # Relay capability advertising ``/api/transcribe/sessions*`` for
                # chunked long-form dictation backed by Radient transcription
                # sessions. Absent on older relays so clients keep single-shot
                # ``/api/transcribe`` cleanly without probing a 404.
                "stt_sessions": {
                    "available": True,
                    "max_chunk_bytes": STT_MAX_UPLOAD_BYTES,
                    "chunk_rotation_s": 30,
                },
                # A RELAY capability, like ``i18n``: it says this build actually
                # serves ``GET /api/tags`` and ``PUT /api/sessions/{id}/tags``,
                # so a client may render assignment controls only when the
                # routes are there to back them. Deliberately NOT
                # ``features.session_tags``: that dict describes core's
                # contract, not this app's routing table (see the i18n note
                # above), and the two must not be conflated.
                "session_tags": {"available": True},
                "image_uploads": dict(image_uploads.CAPABILITY),
                # Rollout requires the complete remote baseline. Partial backend
                # builds explicitly declare their operations; old phones ignore
                # this object, new ones do not mistake local support for mesh.
                "remote_sessions": {
                    "available": True,
                    "version": 1,
                    "view": True,
                    "history": True,
                    "supported_command_ops": ["prompt", "steer"],
                    "media": True,
                    "supported_media_kinds": ["image", "video", "file"],
                    "file_sources": ["retained_document"],
                    "document_upload": False,
                    "audio_upload": False,
                    "skill_invocation": False,
                    # This relay serves remote Highlight bytes on the SAME URLs as
                    # local ones. Per-owner support is negotiated on the mesh
                    # (``mobile-session-supplements-v1``): an owner without it is a
                    # 409 ``remote_unsupported`` ("Update <owner>"), never a guess.
                    "supplements": True,
                    "supplement_kinds": ["document", "file", "sound"],
                },
                # THE ``$skill`` CONTRACT (SKM-D3). Three things travel together
                # and this key gates all of them: the catalogue route
                # (``GET /api/skills``), the ``expand_skills`` body flag on
                # prompt/steer, and the ``skills`` block those replies carry.
                # A client that checks this key before offering ``$`` inline
                # never sends a flag an older relay would silently drop — which
                # on the wire looks exactly like a skill that did not fire.
                "skill_invocation": {"available": True},
                # SIGNED ASK ANSWERS: this relay forwards an ask answer's phone
                # signature, mints its challenge (``action: "answer"``) and reports
                # ``answer_proof`` on the reply. Whether one COUNTS is per session:
                # the projection's ``ask_proof`` block. Absent on an older relay,
                # which would refuse the challenge.
                "ask_answer_proof": {"available": True, "version": 1},
                # The paired phone's notification-sound routes (C5): the list,
                # the sha-checked audio and the per-device cache report. A
                # RELAY capability like ``session_tags``: an older daemon lacks
                # the key, and the phone then stays on its bundled built-ins.
                "notification_sounds": {"available": True},
                # BACKGROUND PROMPT WAKE. A cold ``prompt`` keeps booting past
                # the 15 s ack window instead of dying with the request, and a
                # resend with the same ``command_id`` joins the in-flight wake
                # rather than delivering twice -- for EVERY client. A client
                # that sends ``"accept_waking": true`` in the command body
                # (``request_flag``) may additionally get 2xx ``waking: true``
                # as soon as a runtime is constructing; it MUST then keep its
                # retry copy until the session stream carries the message id
                # (= ``command_id``), and treat the frame naming it in
                # ``wake_failed`` as a failed send (not health ``ended``: a cold
                # session's pid-0 frames read as ended throughout the wake). A
                # failure after that answer retracts the active claim and sends
                # the stream its ``ended`` frame carrying ``wake_failed:
                # <command_id>``. A client that does
                # not opt in gets the old answers: the outcome within 15 s, else
                # 504 "session did not answer" (retry under the same id).
                "prompt_wake": {
                    "available": True,
                    "background": True,
                    "request_flag": "accept_waking",
                    "version": 1,
                },
                # Authenticated build support, not a claim that receipt storage
                # is writable right now. Typed refusals preserve the same key.
                "session_start": {
                    **START_CAPABILITY,
                    **({"prewarm": True} if daemon.can_prewarm() else {}),
                },
                # DELTA RESUME (delta-sync Phase 2, docs/mobile.md "Delta
                # resume"). RELAY capabilities like ``session_tags``: an older
                # daemon lacks the keys, and on it ``?after=`` is IGNORED (it
                # answers the newest page) and ``?have=`` is ignored (it sends
                # the full seed) — so a client must feature-detect, never probe.
                "history_after": {"available": True},
                "seed_digest": {"available": True},
                # STEER JOURNAL ORDER: ``?steer_journal_order=1`` on a session
                # events stream moves each delivered phone steer to its journal
                # slot (as a ``user`` row), so the live frame agrees with
                # ``/history``. A RELAY capability like ``seed_digest``: an older
                # relay ignores the parameter and keeps the send-time slot, so a
                # client must feature-detect rather than assume the order.
                "steer_journal_order": {"available": True},
                # Phone sends `X-Lop-App-Capabilities: location_sensor_v1` on SSE/consent.
                "location_sensor": {
                    "available": True,
                    "version": 1,
                    # Direct HTTP POST /api/location-provide needs no challenge
                    # (1 round trip, transport device id + nonce verified).
                    # Only /api/sessions/{id}/command op=location_provide needs
                    # an operator signature with action="location" (mint upfront).
                    "challenge_action": "location",
                    "location_challenge_required": True,
                    "http_fix_endpoint": "/api/location-provide",
                    "custody_enroll_endpoint": "/api/location-device/enroll",
                },
                # Per-device push preferences (Settings → Notifications): the
                # register body accepts ``preferences`` and the push worker
                # gates emits on them (``push_devices.PREFERENCE_KEYS``). A
                # RELAY capability like ``notification_sounds``, and it is what
                # an app MUST check before sending the field: ``POST
                # /api/push/register`` refuses unknown fields, so an older
                # daemon would refuse the whole registration.
                "push_preferences": {"available": True},
                # ``preferences.previews`` (session name + reply preview in the
                # completion banner) is accepted. Separate from
                # ``push_preferences`` because a daemon that shipped that
                # capability without this key refuses ``previews`` as an
                # unknown field, failing the whole registration; the app sends
                # the key only when this capability is present.
                "push_previews": {"available": True},
                # ADR 0009 routing by origin: the register body accepts the
                # enum keys ``preferences.completions_scope`` (phone | all) and
                # ``preferences.attention`` (away | always | never). Its own key
                # for the reason ``push_previews`` has one: an older daemon
                # refuses either as an unknown field and would fail the whole
                # registration, so the app sends them only when this is present.
                "push_routing": {"available": True},
                # ADR 0008 desk presence: ``GET/PATCH
                # /api/settings/phone-away-after`` reads and writes this
                # computer's ``notifications.phone_away_after_s`` ("send to
                # phone when I'm away for N"). The phone shows its
                # per-computer row only when this key is present; an older
                # relay 404s the route.
                "phone_away_after": {"available": True},
                # Additive wire-protocol performance capabilities (opt-in via
                # query params ``?delta=1``, ``?tail=<N>``, ``?details=lazy``).
                "projection_delta": {"available": True, "version": 1},
                "lazy_tool_details": {"available": True, "version": 1},
                "list_delta": {"available": True, "version": 1},
                # Conditional because this build may predate the Library module:
                # the phone's footer shows the destination iff the key is here,
                # and a missing key means "this relay cannot serve it".
                **_optional_capabilities(),
            },
        }

    async def api_i18n_catalogue(request: Request) -> Response:
        """Public negotiation data, never session/user content or a core proxy.

        The relay advertises this adapter separately from features.i18n: that
        feature describes core's contract, not this app's routing table. Only
        backend-owned wire namespaces may cross this seam; relay copy bundles
        with its own client. Existing catalogue loaders own path validation.
        """
        from local_operator.i18n import catalogues, resolve
        from local_operator.i18n.http import etag_matches

        locale = request.path_params["locale"]
        namespace = request.path_params["namespace"]
        # Match core's public asset boundary, not language-preference inference:
        # exact shipment and the operational switch precede hash/load/304, so
        # held bytes cannot be activated by a conditional request either.
        if (
            not resolve.is_shipped(locale)
            or resolve.eligible_locale(locale) != locale
            or not namespace.startswith("wire.")
        ):
            return JSONResponse(
                {"detail": "Catalogue not found."}, status_code=404
            )  # i18n: ignore protocol diagnostic

        def load() -> tuple[str, dict[str, str]]:
            return (
                catalogues.catalogue_sha256(locale, namespace),
                catalogues.load_catalogue(locale, namespace),
            )

        try:
            sha, messages = await asyncio.to_thread(load)
        except catalogues.CatalogueNotFound:
            return JSONResponse(
                {"detail": "Catalogue not found."}, status_code=404
            )  # i18n: ignore protocol diagnostic
        except catalogues.CatalogueInvalid as exc:
            return JSONResponse({"detail": str(exc)}, status_code=500)
        headers = {"ETag": f'"{sha}"', "Cache-Control": "no-cache"}
        if etag_matches(request.headers.get("if-none-match", ""), sha):
            return Response(status_code=304, headers=headers)
        # Same three-field CRUD envelope as core, without importing its
        # Pydantic/FastAPI models into the independent Starlette daemon.
        return JSONResponse(
            {
                "status": 200,
                "message": "Catalogue retrieved.",  # i18n: ignore protocol diagnostic
                "result": {"messages": messages, "content_sha256": sha},
            },
            headers=headers,
        )

    async def api_sessions(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        return _etag_json_response(
            request,
            await _list_frame(
                include_peers=_query_flag(request, "include_peers"),
                include_temporary=_query_flag(request, "include_temporary"),
            ),
        )

    async def api_agent_avatar(request: Request) -> Response:
        """``GET /v1/agents/{agent_id}/avatar`` -- an agent's picture, on the relay.

        THE PHONE REACHES ONLY THIS RELAY, never the core server, so the session
        rows' ``agent_id``/``avatar_sha256`` would be undrawable without the bytes
        served here. Mounted at the SAME path as the core route on purpose: a
        client builds one URL shape (``/v1/agents/{id}/avatar?v=<sha>``) on every
        surface. Same semantics as core: strong ETag = metadata sha256,
        ``Cache-Control: private, no-cache`` (auth-gated, and the tunnel gateway is
        a shared cache hop), 304 on a matching ``If-None-Match`` (decided from the
        memoised index, no file read), 404 when unset or unknown. A symlinked or
        digest-mismatched file is 404 too (``agent_avatar.read``).

        Behind relay auth; an unauthenticated read is a 401, never the login
        redirect the HTML pages get, because an ``<img>`` cannot follow a login.
        Reads the store directly (``agent_avatar.read_stored``); there is no
        write route here -- the phone has no editor in this scope.
        """
        origin_denied = cross_origin_mutation(request)
        if origin_denied is not None:
            return origin_denied
        if not authed(request):
            note_reason(request.scope, "unauthorized")
            return JSONResponse({"error": "authentication required"}, status_code=401)
        from local_operator import agent_avatar
        from local_operator.i18n.http import etag_matches
        from local_operator.paths import config_dir

        agent_id = str(request.path_params["agent_id"])
        # ``?size=64|128|256`` (feature ``agent_avatar_sizes``): the core route's
        # downscaled variant, so a 24px phone row is not sent the 512px original.
        # Absent keeps the original bytes and the bare-sha ETag.
        try:
            size = agent_avatar.parse_size(request.query_params.get("size"))
        except ValueError:
            return JSONResponse(
                # i18n: ignore protocol diagnostic
                {"error": "invalid size", "code": "invalid_size"},
                status_code=422,
            )
        root = config_dir()
        known = await asyncio.to_thread(agent_avatar.stored_sha, root, agent_id)
        known_tag = agent_avatar.sized_tag(known, size) if known else None
        if known_tag and etag_matches(request.headers.get("if-none-match", ""), known_tag):
            return Response(
                status_code=304,
                headers={
                    "ETag": agent_avatar.etag(known_tag),
                    "Cache-Control": "private, no-cache",
                },
            )
        try:
            data, mime, sha = await asyncio.to_thread(
                agent_avatar.read_stored_sized, root, agent_id, size
            )
        except agent_avatar.AvatarError as exc:
            return JSONResponse(
                {"error": exc.reason, "code": exc.reason},
                status_code=agent_avatar.HTTP_STATUS.get(exc.reason, 404),
            )
        # ``sha`` is the variant's tag here (``sized_tag``), the bare sha when unsized.
        headers = {"ETag": agent_avatar.etag(sha), "Cache-Control": "private, no-cache"}
        if etag_matches(request.headers.get("if-none-match", ""), sha):
            return Response(status_code=304, headers=headers)
        return Response(content=data, media_type=mime, headers=headers)

    async def api_attention_unread(request: Request) -> Response:
        """The badge number: conversations with unread completions, one read.

        Push/ack-sync S1 [ADR 0006 §1.1/§1.2 @5acb2331]: ``count`` counts
        CONVERSATIONS -- a conversation with three unread completions counts
        once -- over exactly the rows the list serves, ONE population filtered
        by the one predicate both halves call (``SessionTable._unread_aggregate``
        states it; the painted set and the counted set are one set by
        construction). ``revision`` is ``AttentionStore.revision()``: an
        equality token, and never an order. A non-empty ``degraded`` means the
        store could not be fully read, and then ``count`` is ABSENT rather
        than 0 -- a store that could not be read is not an empty pile, and
        clearing the badge on it is the lie the absence exists to prevent
        [docs/ATTENTION.md].

        Auth-gated exactly like ``/api/sessions`` (same ``gate``, same 401
        shape), and additive: a client that never calls it is unaffected, and
        one calling an older relay gets its 404 and falls back to the rows it
        already holds.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        # Build (or join) the listing snapshot first: the aggregate IS that
        # build's, so this route and the payload block cannot be two answers.
        await daemon.table.summaries()
        return JSONResponse(daemon.table.unread_snapshot())

    async def api_push_conversation(request: Request) -> Response:
        """Resolve a push deep-link handle to its conversation.

        Push/ack-sync S2 [ADR 0006 §3.1/§4 @22e2cce2]: a push carries only the
        opaque handle, so the cold tap -- the conversation is not in the unread
        set any more, or never was on this client -- lands through here. The
        handle is deliberately NOT checked against the unread aggregate:
        resolving an already-acknowledged conversation is the whole point.

        A handle this machine cannot mint for a conversation it still offers
        -- unknown, stale after a key rotation, or naming a conversation that
        no longer exists -- is a clean 404 (never a 500), shaped like the
        other ``unknown session`` refusals. The gate is the SAME one predicate
        the listing and the aggregate already share
        (``_live_generation_is_user_facing`` -> ``is_user_session_origin``),
        deliberately NOT the transcript-detail check: a mail-spool
        conversation with no transcript yet IS a row the aggregate mints a
        handle for, and a second, stricter predicate here would 404 it [S1
        remediation, review round 1 MAJOR-1]. Auth-gated exactly like
        ``/api/sessions``.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        handle = str(request.path_params["handle"])

        def resolve() -> str | None:
            session_id = push_handles.resolve_conversation(config_dir(), handle)
            if session_id is None or not _live_generation_is_user_facing(session_id):
                return None
            return session_id

        session_id = await asyncio.to_thread(resolve)
        if session_id is None:
            return JSONResponse({"error": "unknown conversation handle"}, status_code=404)
        return JSONResponse({"session_id": session_id})

    async def api_session_events(request: Request) -> Response:
        """SSE repaint stream for one session — the phone's only realtime
        channel. Opens with the current projection so a reconnecting phone
        renders immediately."""
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        from local_operator.paths import config_dir as _sse_config_dir
        from local_operator.places.http_api import (
            app_caps_from_headers,
            mark_sensor_disconnected,
            record_caller_sensor,
        )

        _sse_cfg = _sse_config_dir()
        _sse_dev = await asyncio.to_thread(_verify_location_key_sync, request.headers)
        _sse_caps = app_caps_from_headers(request.headers)
        if _sse_dev:
            await record_caller_sensor(_sse_cfg, request.headers, verified_device_id=_sse_dev)
        # STEER JOURNAL ORDER (``capabilities.steer_journal_order``): a client
        # that declares it gets each delivered phone steer at its journal slot,
        # so the live frame agrees with ``/history``. Absent, the frame is the
        # byte-identical legacy one — installed phones from before
        # local-operator-mobile #359 mis-place a held row that moves, so the
        # move must never reach a client that did not ask for it. Resolved per
        # stream because the frame is shared by every subscriber.
        # Local import, like ``_projection_frame``'s: the fold module is heavy
        # and the daemon keeps it off its import path.
        from local_operator.mobile.projection import (
            STEER_JOURNAL_ORDER_PARAM,
            lazy_tool_details_frame,
            parse_tail_param,
            steer_journal_order_frame,
            tail_slice_frame,
        )

        steer_order = request.query_params.get(STEER_JOURNAL_ORDER_PARAM) == "1"
        delta = request.query_params.get("delta") == "1"
        tail_limit = parse_tail_param(request.query_params.get("tail"))
        details_lazy = request.query_params.get("details") == "lazy"

        def client_frame(frame: dict[str, Any], *, allow_lazy: bool = True) -> dict[str, Any]:
            # Exact pipeline order per wire spec: steer_journal_order -> tail ->
            # details=lazy, always BEFORE _frame_digest. Remote mesh sessions
            # never apply details=lazy (allow_lazy=False).
            out = steer_journal_order_frame(frame, declared=steer_order)
            out = tail_slice_frame(out, tail=tail_limit)
            if allow_lazy and details_lazy:
                out = lazy_tool_details_frame(out, enabled=True)
            return out

        try:
            owner_row = await remote_row(session_id)
            if owner_row is not None:
                view, remote_queue = await remote_views.acquire(relay_root, owner_row)

                def release_remote() -> None:
                    remote_views.release(view, remote_queue)

                async def remote_stream():
                    have_remote = request.query_params.get("have")
                    last_remote: dict[str, Any] | None = None
                    try:
                        if view.frame is not None:
                            prepared = client_frame(view.frame, allow_lazy=False)
                            yield _projection_seed_event(prepared, have_remote)
                            last_remote = prepared
                        while True:
                            try:
                                frame = await asyncio.wait_for(remote_queue.get(), SSE_KEEPALIVE_S)
                            except TimeoutError:
                                # locate observes a runtime started elsewhere;
                                # reading never calls the peer's engage door.
                                try:
                                    await view.connect(keepalive=True)
                                except (
                                    RemoteSessionError,
                                    MeshRefusal,
                                    ConnectionError,
                                    TimeoutError,
                                ) as exc:
                                    view.publish(remote_public_error(exc).payload())
                                yield ": keepalive\n\n"
                                continue
                            if frame.get("remote"):
                                yield "event: remote_error\ndata: " + json.dumps(
                                    frame, separators=(",", ":")
                                ) + "\n\n"
                            else:
                                prepared = client_frame(frame, allow_lazy=False)
                                yield _projection_delta_or_live_event(
                                    last_remote, prepared, have=have_remote, delta=delta
                                )
                                last_remote = prepared
                    finally:
                        release_remote()

                return SessionEventResponse(
                    remote_stream(),
                    release=release_remote,
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
                )
        except (RemoteSessionError, MeshRefusal, ConnectionError, TimeoutError) as exc:
            return remote_failure(exc)
        # A DELETED TEMPORARY CHAT closes the stream with its own 404, so the
        # phone shows the tombstone screen instead of an endless reconnect.
        if _entry_for_session(daemon, session_id) is None:
            gone = await asyncio.to_thread(_temporary_deleted_response, session_id)
            if gone is not None:
                return gone
        # SEED ELISION (delta-sync Phase 2a, ``capabilities.seed_digest``): the
        # digest of the frame the phone already holds. A query parameter, not
        # ``If-None-Match``, because header pass-through on an SSE request via
        # the gateway and every RN fetch path is unverified. ``None`` (absent)
        # keeps the legacy byte-identical stream.
        have = request.query_params.get("have")

        # A response whose headers fail to send never began viewing. Own the
        # queue only inside the iterator — registration happens on the first
        # pull — while the RELEASE is owned by both callers below, because a
        # cancellation parked on ``http.response.start`` never starts the
        # iterator and so never runs its ``finally``.
        inline_ui = request.query_params.get("inline_ui") == "1"
        image_grid = inline_ui and request.query_params.get("inline_ui_image_grid") == "1"
        queue = _InlineUiProjectionQueue() if inline_ui else _LatestProjectionQueue()

        def release() -> None:
            """Detach this stream's queue, from whichever close arrives first.

            Membership is the idempotence: the second caller finds its queue
            already gone and returns, so ``leave_phone_view``'s grace timer is
            armed exactly once.
            """
            if _sse_dev:
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(
                        asyncio.to_thread(
                            mark_sensor_disconnected, _sse_cfg, _sse_dev, caps=_sse_caps
                        )
                    )
                except RuntimeError:
                    pass
            current = daemon.table.session_subscribers.get(session_id)
            if current is None or queue not in current:
                return
            current.discard(queue)
            if not current:
                daemon.table.session_subscribers.pop(session_id, None)
                # Deferred by ``PHONE_VIEW_GRACE_S``: the release, ``unwatch``
                # and generation prune run only if no stream for this
                # conversation opens meanwhile.
                daemon.leave_phone_view(session_id)

        temporary_memo: list[Any] = [None, None]

        async def _refresh_temporary() -> None:
            now = time.monotonic()
            if temporary_memo[1] is not None and now - temporary_memo[1] <= 5.0:
                return
            from local_operator.paths import config_dir
            from local_operator.session.temporary import RowProjector

            temporary_memo[0] = await asyncio.to_thread(RowProjector(config_dir()).info, session_id)
            temporary_memo[1] = time.monotonic()

        def local_client_frame(frame: dict[str, Any]) -> dict[str, Any]:
            """Prepare a local frame without mutating the cache or broadcast."""
            frame = {**frame, "temporary": temporary_memo[0]}
            if "effective_identity" in frame:
                # The epoch fence can retain an old live payload for history.
                # A TUI rebind also keeps its PID, so a cached or queued frame
                # needs the current owner's paint for this conversation, not
                # merely a process with the same PID. Check after the awaits
                # and before hashing so reconnects see the omission too.
                live = _entry_for_session(daemon, session_id)
                paint = live.projection if live is not None else None
                if (
                    paint is None
                    or paint.session_id != session_id
                    or frame.get("session_id") != session_id
                    or frame.get("pid") != paint.pid
                    or frame["effective_identity"] != paint.effective_identity
                ):
                    frame.pop("effective_identity")
            return client_frame(frame)

        async def stream():
            subscribers = daemon.table.session_subscribers.setdefault(session_id, set())
            first_watcher = not subscribers
            subscribers.add(queue)
            # A reconnect inside the release grace (the gateway's lease
            # rotation, a network blip) finds the runtime still counting this
            # phone: the grace's cancellation IS the watch, and a second one
            # would leave a count the one eventual ``unwatch`` cannot clear.
            resumed = first_watcher and daemon.return_phone_view(session_id)
            try:
                daemon.claim_phone_view(session_id)
                live = _entry_for_session(daemon, session_id)
                if live is not None and first_watcher and not resumed:
                    # Notification routing is distinct from idle readiness;
                    # mixed-version registrants may reject this optional op.
                    daemon.notify_watch_transition(live.record.pid, watching=True)
                if inline_ui and live is not None:
                    await live.seed_inline_ui()
                    # The off-loop journal read may have overlapped a handoff.
                    live = _entry_for_session(daemon, session_id)
                projection = live.projection if live is not None else None
                if projection is None:
                    # Stamped fold: a clear that lands while the fold is in
                    # flight makes it stale, and the capture then recomputes
                    # once (or refuses) rather than re-serving a pre-flip
                    # payload on every reconnect. A refusal just skips the seed
                    # frame — the next live repaint or keepalive carries the
                    # view rather than tearing down the handshake.
                    #
                    # U7: carry the health this daemon knows onto the rebuilt
                    # frame. No live entry: the session has ended iff an ended
                    # entry for it exists — the same receipt rule the summaries
                    # state. Live but payload-less: the dial's own flag.
                    ended = live is None and any(
                        candidate.ended and candidate.record.session_id == session_id
                        for candidate in daemon.table.entries.values()
                    )
                    projection = await daemon._capture_durable_projection(
                        session_id,
                        ended=ended,
                        degraded=live is not None and bool(live.degraded),
                        # Live but payload-less: the owner IS running (M2).
                        live_pid=live.record.pid if live is not None else 0,
                    )
                loop = asyncio.get_running_loop()
                sent_at: float | None = None
                last_sent: dict[str, Any] | None = None
                if projection is not None:
                    # Stamp FIRST, digest SECOND (convergence with #3832): the
                    # phone holds the ``temporary``-stamped frame, so the seed
                    # digest must cover it. ``temporary`` carries absolute times
                    # (``marked_at``/``deletes_at``), not a countdown, so it is
                    # stable between repaints; a mark, Keep or activity that
                    # moves it is a real change the phone must receive in full.
                    frame = _projection_frame(projection)
                    if inline_ui:
                        if live is not None and live.projection is projection:
                            frame = _inline_ui_frame(frame, live, image_grid=image_grid)
                        else:
                            from local_operator.mobile.projection import (
                                durable_inline_ui,
                            )

                            visible = {row["id"] for row in frame["transcript"]}
                            frame.update(
                                durable_inline_ui(
                                    (row for row in projection.transcript if row.id in visible),
                                    image_grid=image_grid,
                                )
                            )
                    await _refresh_temporary()
                    prepared_seed = local_client_frame(frame)
                    yield _projection_seed_event(prepared_seed, have)
                    # Record ``last_sent`` on BOTH ``projection`` and ``unchanged``
                    # seeds: on ``unchanged``, the server just confirmed the client
                    # holds this exact transformed frame, so subsequent repaints
                    # can diff incrementally from it immediately.
                    last_sent = prepared_seed
                    sent_at = loop.time()
                while True:
                    try:
                        frame = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_S)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    # Rate cap (``PROJECTION_FRAME_INTERVAL_S``): the first frame
                    # after a quiet spell goes at once; inside a burst the wait
                    # lets the producer's later repaints pile up behind this
                    # one, and only the winner is sent — so the trailing frame
                    # of every burst is always delivered.
                    if sent_at is not None:
                        wait = PROJECTION_FRAME_INTERVAL_S - (loop.time() - sent_at)
                        if wait > 0:
                            await asyncio.sleep(wait)
                    frame = _latest_projection_frame(queue, frame)
                    if inline_ui:
                        # Enrich at the last hop so queued ordinary repaints
                        # can't erase freshly seeded or newer row deltas.
                        pid = frame.get("pid")
                        owner = daemon.table.entries.get(pid) if isinstance(pid, int) else None
                        if owner is not None and owner.record.session_id == session_id:
                            frame = _inline_ui_frame(frame, owner, image_grid=image_grid)
                    await _refresh_temporary()
                    prepared_live = local_client_frame(frame)
                    yield _projection_delta_or_live_event(
                        last_sent, prepared_live, have=have, delta=delta
                    )
                    last_sent = prepared_live
                    sent_at = loop.time()
            finally:
                await _cleanup_stream(release)

        return SessionEventResponse(
            stream(),
            release=release,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                # Identity proxies buffer SSE by default; this is the header
                # that turns buffering off at nginx-family proxies.
                "X-Accel-Buffering": "no",
            },
        )

    # -- location consent, sensor status, location fix and Maps proxy (P4/P6) ----

    def _verify_location_key_sync(headers: Any) -> str:
        """Verify X-Lop-Device + X-Lop-Device-Key custody; return install_id or ''."""
        from local_operator.mobile import push_devices as _pd
        from local_operator.paths import config_dir as _cd

        def _h(name: str) -> str:
            try:
                v = headers.get(name) or headers.get(name.lower()) or headers.get(name.upper())
            except AttributeError:
                return ""
            return str(v or "").strip()

        install_id = _h("X-Lop-Device")
        device_key = _h("X-Lop-Device-Key") or _h(_pd.DEVICE_KEY_HEADER)
        if not install_id or not device_key:
            return ""
        try:
            ok = _pd.verify_device_key(Path(_cd()), install_id=install_id, device_key=device_key)
        except Exception:  # noqa: BLE001
            return ""
        return install_id if ok else ""

    async def _verified_location_caller(request: Request) -> tuple[str | None, Response | None]:
        """Verified phone install_id for daemon location HTTP mutations, or 403.

        Portal cookie alone NEVER authorizes a location consent/revoke/cancel or
        GPS fix write on daemon HTTP. Custody key proof via ``_verify_location_key_sync``
        runs in a thread off the event loop.
        """
        dev = await asyncio.to_thread(_verify_location_key_sync, request.headers)
        if not dev:
            return None, JSONResponse({"error": "device_identity_unverified"}, status_code=403)
        return dev, None

    async def _loc_json_body(request: Request) -> tuple[Any, Response | None]:
        raw_len = request.headers.get("content-length")
        if raw_len is not None:
            try:
                if int(raw_len) > 32768:
                    return None, JSONResponse({"error": "body_too_large"}, status_code=413)
            except ValueError:
                return None, JSONResponse({"error": "invalid_fields"}, status_code=422)
        try:
            raw = await request.body()
        except Exception:  # noqa: BLE001
            return None, JSONResponse({"error": "invalid_fields"}, status_code=400)
        if len(raw) > 32768:
            return None, JSONResponse({"error": "body_too_large"}, status_code=413)
        if not raw.strip():
            return {}, None
        import json as _json

        try:
            data = _json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None, JSONResponse({"error": "invalid_fields"}, status_code=422)
        return data, None

    async def api_location_consent_get(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir as _p_cd
        from local_operator.places.http_api import full_redacted_summary

        cd = _p_cd()
        dev = await asyncio.to_thread(_verify_location_key_sync, request.headers)
        return JSONResponse(full_redacted_summary(cd, this_device_id=dev or "", active_prompt=None))

    async def api_location_consent_post(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir as _p_cd
        from local_operator.places.http_api import daemon_post_consent

        dev, verr_id = await _verified_location_caller(request)
        if verr_id is not None:
            return verr_id
        assert dev is not None
        body, err = await _loc_json_body(request)
        if err is not None:
            return err
        return daemon_post_consent(_p_cd(), body, caller_device_id=dev)

    async def api_location_device_enroll(request: Request) -> Response:
        """Tokenless custody ``device_key`` enrollment (push-declined phones OK).

        Same paired ``gate(request)`` auth as ``/api/push/register``; never
        forwards to cloud push and never touches ``daemon.push_lane``.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir as _p_cd

        body, err = await _loc_json_body(request)
        if err is not None:
            return err
        return await _push_call(
            mobile_push_devices.enroll_location_custody,
            _p_cd(),
            body,
            credential_expires_at=presented_cookie_expiry(request),
        )

    async def api_location_consent_revoke(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir as _p_cd
        from local_operator.places.http_api import daemon_post_revoke

        dev, verr_id = await _verified_location_caller(request)
        if verr_id is not None:
            return verr_id
        assert dev is not None
        body, err = await _loc_json_body(request)
        if err is not None:
            return err
        return daemon_post_revoke(_p_cd(), body, caller_device_id=dev)

    async def api_location_sensor_status(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir as _p_cd
        from local_operator.places.http_api import sensor_status_payload

        return JSONResponse(sensor_status_payload(_p_cd()))

    async def api_maps_details(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir as _p_cd
        from local_operator.places.http_api import proxy_maps_details

        body, err = await _loc_json_body(request)
        if err is not None:
            return err
        return await proxy_maps_details(_p_cd(), body)

    async def api_maps_staticmap(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir as _p_cd
        from local_operator.places.http_api import proxy_maps_staticmap

        body, err = await _loc_json_body(request)
        if err is not None:
            return err
        return await proxy_maps_staticmap(_p_cd(), body)

    async def api_location_provide_http(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.places.http_api import (
            fix_result_response,
            validate_fix_submission_body,
        )

        dev, verr_id = await _verified_location_caller(request)
        if verr_id is not None:
            return verr_id
        assert dev is not None

        body, err = await _loc_json_body(request)
        if err is not None:
            return err
        clean, verr = validate_fix_submission_body(
            body, path_session_id=None, default_source="ios_corelocation"
        )
        if verr is not None:
            return verr
        assert clean is not None
        sid = str(clean.get("session_id") or "").strip()
        if not sid or len(sid) > 128:
            return JSONResponse({"error": "invalid_session_id"}, status_code=422)
        clean["session_id"] = sid

        from local_operator.paths import config_dir as _p_cd
        from local_operator.places.http_api import record_caller_sensor

        await record_caller_sensor(_p_cd(), request.headers, verified_device_id=dev)

        from local_operator.session.session import find_live_session

        sess = find_live_session(sid)
        if sess is not None:
            out = await sess.submit_location_fix(
                dict(clean), auth_device_id=dev, transport_verified=True
            )
            return fix_result_response(out)

        entry = _entry_for_session(daemon, sid)
        if entry is None:
            return JSONResponse({"error": "unknown_or_closed_request"}, status_code=404)
        try:
            reply = await daemon.request(
                entry.record.pid,
                "location_provide",
                **clean,
                relay_auth_device_id=dev,
            )
        except KeyError:
            return JSONResponse({"error": "unknown_or_closed_request"}, status_code=404)
        except TimeoutError:
            return JSONResponse({"error": "location_timeout"}, status_code=504)
        except (ConnectionError, OSError):
            return JSONResponse({"error": "session_not_connected"}, status_code=503)
        except ValueError as exc:
            code = getattr(exc, "code", "") or "invalid_fix"
            return JSONResponse({"error": str(code), "code": str(code)}, status_code=422)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)[:80] or "location_unavailable"}, status_code=503)
        return fix_result_response(reply)

    async def api_location_cancel_http(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.places.http_api import validate_cancel_body

        dev, verr_id = await _verified_location_caller(request)
        if verr_id is not None:
            return verr_id
        assert dev is not None

        body, err = await _loc_json_body(request)
        if err is not None:
            return err
        parsed, cerr = validate_cancel_body(body)
        if cerr is not None:
            return cerr
        assert parsed is not None
        sid = str(parsed["session_id"])
        rid = str(parsed["request_id"])
        reason = str(parsed["reason"])
        from local_operator.session.session import find_live_session

        sess = find_live_session(sid)
        if sess is not None:
            out = await sess.cancel_location_request(
                rid, reason=reason, by_device_id=dev, by_transport_verified=True
            )
            if isinstance(out, dict):
                out.setdefault("ok", True)
                return JSONResponse(out)
            return JSONResponse({"ok": True, "status": "cancelled"})
        entry = _entry_for_session(daemon, sid)
        if entry is None:
            return JSONResponse({"ok": True, "status": "cancelled"})
        try:
            reply = await daemon.request(
                entry.record.pid,
                "location_cancel",
                request_id=rid,
                reason=reason,
                relay_auth_device_id=dev,
            )
        except Exception:  # noqa: BLE001 — idempotent cancel
            reply = None
        if isinstance(reply, dict) and isinstance(reply.get("status"), str):
            out_d: dict[str, Any] = {"ok": True, "status": reply["status"]}
            if isinstance(reply.get("reason"), str):
                out_d["reason"] = reply["reason"]
            return JSONResponse(out_d)
        return JSONResponse({"ok": True, "status": "cancelled"})

    async def api_account_routing(request: Request) -> Response:
        """The authenticated phone may edit ONE non-security routing setting.

        Keep this projection narrow: adding a settings key later requires an
        explicit server change, never a caller-supplied arbitrary config path.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.mobile.account_routing import (
            AccountRoutingError,
            policy_payload,
        )
        from local_operator.paths import config_dir

        patch = None
        if request.method == "PATCH":
            try:
                patch = await request.json()
            except (ValueError, UnicodeDecodeError):
                from local_operator.i18n.keys import wire_settings_account_policy as _ap

                return JSONResponse(
                    {
                        "code": "invalid_setting",
                        # Match this relay's config-resolved metadata language,
                        # not envelope()'s no-locale default (the process's active
                        # locale, which ambient TUI state can move).
                        "error": _ap.error_invalid_json().envelope(locale=resolve_language())[
                            "text"
                        ],
                    },
                    status_code=422,
                )
        try:
            payload = await asyncio.to_thread(
                policy_payload, config_dir(), patch, write=request.method == "PATCH"
            )
        except AccountRoutingError as exc:
            return JSONResponse(
                {"code": exc.code, "error": str(exc)},
                status_code=exc.status,
                headers={"Cache-Control": "no-store"},
            )
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    async def api_phone_away_after(request: Request) -> Response:
        """ADR 0008: the phone edits THIS computer's "away for N" threshold.

        One named key, through the same projection as account routing
        (``account_routing.setting_payload``): the phone can never reach an
        arbitrary config path. It is a computer setting because it describes
        the desk; the desktop app reads it and sends it on its presence beat.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.i18n.keys import wire_settings_account_policy as _ap
        from local_operator.mobile.account_routing import (
            PHONE_AWAY_AFTER_CAPABILITY,
            PHONE_AWAY_AFTER_KEY,
            AccountRoutingError,
            setting_payload,
        )
        from local_operator.paths import config_dir

        patch = None
        if request.method == "PATCH":
            try:
                patch = await request.json()
            except (ValueError, UnicodeDecodeError):
                return JSONResponse(
                    {
                        "code": "invalid_setting",
                        "error": _ap.error_invalid_json().envelope(locale=resolve_language())[
                            "text"
                        ],
                    },
                    status_code=422,
                )
        try:
            payload = await asyncio.to_thread(
                setting_payload,
                config_dir(),
                PHONE_AWAY_AFTER_KEY,
                PHONE_AWAY_AFTER_CAPABILITY,
                patch,
                write=request.method == "PATCH",
                unavailable_code="setting_unavailable",
                # Unreachable in practice: the key is registered in this same
                # build (pinned by test_phone_away_routes). The generic
                # "could not be saved" copy is the honest fallback.
                unavailable=_ap.error_write_failed(),
            )
        except AccountRoutingError as exc:
            return JSONResponse(
                {"code": exc.code, "error": str(exc)},
                status_code=exc.status,
                headers={"Cache-Control": "no-store"},
            )
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    async def api_config_events(request: Request) -> Response:
        """SSE for the RESOLVED language: a settings change reaches the phone live.

        Wave-5 slice D. The relay web (and, through it, the mobile app)
        subscribe to the same ``config`` frame semantics the desktop feed
        publishes — one shape, shared builder
        (``i18n/frames.config_frame_payload``) — so a language write from any
        origin (agent tool, TUI page, UI, a hand edit) lands here the same way:
        the process watcher only fires when the file's VALUES moved.

        THE FIRST FRAME IS THE BASELINE, matching the desktop feed's no-replay
        discipline: on connect the stream sends the CURRENT resolved language
        with ``changed_keys: []`` — nothing historical is ever announced — and
        only real changes after that publish. An older daemon without this
        route answers 404; clients treat that as the stream being absent, not
        as a failure.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=4)

        def release() -> None:
            """Detach the config subscriber, from whichever close arrives first.

            ``detach_config_subscriber`` is already idempotent for a queue that
            was never attached, and it only releases the shared fan-out when
            the last subscriber goes.
            """
            daemon.detach_config_subscriber(queue)

        async def stream():
            # ATTACH ON FIRST PULL, not at route time (CI round 1, MINOR-1): a
            # response nobody consumes — a client that vanishes between the
            # call and the first read — must not leave its queue and fan-out
            # behind, which a route-time attach did (one leaked subscriber,
            # visible in ``config_subscribers``, per never-started stream).
            # The sibling per-session stream carries the same lesson, and
            # ``SessionEventResponse`` below closes this generator on the
            # send-raise path too, so the finally's detach cannot be skipped.
            daemon.attach_config_subscriber(queue)
            try:
                # ``to_thread``: the resolver falls back to constructing a
                # ConfigManager (a YAML parse) when no watcher snapshot exists,
                # and this daemon serves a 2 s SSE repaint loop (the module's
                # own rule for anything heavier than a dict read).
                yield _sse(
                    "config",
                    config_frame_payload((), await asyncio.to_thread(resolve_language)),
                )
                while True:
                    try:
                        change = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_S)
                        yield _sse(
                            "config",
                            config_frame_payload(
                                getattr(change, "changed_keys", ()) or (),
                                await asyncio.to_thread(resolve_language),
                            ),
                        )
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                await _cleanup_stream(release)

        return SessionEventResponse(
            stream(),
            release=release,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    #: The newest serialized list event per ``include_peers`` flag, with the
    #: ring revision observed BEFORE its build began: ``(revision, event)``.
    # Keyed by the subscriber's flags ``(include_peers, include_temporary)``:
    # each combination is its own serialized answer. The cached value is a
    # ``_ListEvent`` (delta-sync Phase 2a), so the per-``have`` digest twin is
    # also built once per flag combination, never per subscriber.
    list_events: dict[tuple[bool, bool], tuple[int, _ListEvent]] = {}
    list_event_locks = {
        (peers, temp): asyncio.Lock() for peers in (False, True) for temp in (False, True)
    }

    async def _shared_list_event(
        include_peers: bool, needed: int | None, include_temporary: bool = False
    ) -> _ListEvent:
        """One serialized ``sessions`` event that reflects ring ``needed``.

        A cached build is reusable iff its build began at or after that ring
        (``list_revision`` is read before the await, so a ring landing mid-build
        makes the cached copy too old for its own subscriber, never too new).
        Serializing once per ring rather than once per subscriber is what
        keeps a second open phone, or a phone holding both screens, from
        doubling the daemon's list work.

        ``needed=None`` always builds: a NEW connection's first frame is the
        phone's authoritative resync, and the durable half of a listing can
        change without a ring (a terminal session's files written elsewhere,
        aged out of the summaries TTL), so a reopened stream must not be seeded
        from a build made before it existed.
        """
        flags = (include_peers, include_temporary)
        async with list_event_locks[flags]:
            cached = list_events.get(flags)
            if needed is not None and cached is not None and cached[0] >= needed:
                return cached[1]
            revision = daemon.table.list_revision
            event = _ListEvent(
                await _list_frame(include_peers=include_peers, include_temporary=include_temporary)
            )
            newest = list_events.get(flags)
            if newest is None or newest[0] <= revision:
                list_events[flags] = (revision, event)
            return event

    async def api_list_events(request: Request) -> Response:
        """SSE for the session LIST, so the home screen needs no polling.

        ``include_peers`` is read ONCE, at connection open, and every frame on
        this stream takes it: the frames are the same answer as ``/api/sessions``
        (``_list_frame``), so a stream that dropped the remote rows the initial
        GET carried would make the phone's list FLAP between two answers on one
        screen. The flag is per-subscriber — another phone that did not ask for
        peers keeps the byte-identical stream it always had.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        include_peers = _query_flag(request, "include_peers")
        # Seed elision for the list (delta-sync Phase 2a): the same ``have``
        # contract as the session stream; see ``api_session_events``.
        have = request.query_params.get("have")
        # Incremental list deltas (``capabilities.list_delta``).
        delta = request.query_params.get("delta") == "1"
        # Read once at open, like ``include_peers`` and for the same reason.
        include_temporary = _query_flag(request, "include_temporary")
        queue: asyncio.Queue[None] = asyncio.Queue(maxsize=1)

        def release() -> None:
            """Detach the list subscriber, from whichever close arrives first."""
            daemon.table.list_subscribers.discard(queue)

        async def stream():
            from local_operator.mobile.projection import build_sessions_delta

            daemon.table.list_subscribers.add(queue)
            try:
                loop = asyncio.get_running_loop()
                # When ``delta=1`` is opted in without ``have=``, still stamp
                # ``digest`` on the seed so the client has the ``base_digest``
                # fence for subsequent ``sessions_delta`` events.
                effective_have = have if have is not None else ("" if delta else None)
                last = await _shared_list_event(include_peers, None, include_temporary)
                yield last.for_have(effective_have, seed=True)
                prev_frame: dict[str, Any] = last.frame
                prev_digest: str | None = last.digest if delta else None
                sent_at = wrote_at = loop.time()
                while True:
                    # The keepalive clock runs from the last WRITE, not from
                    # the last ring: with identical frames suppressed, a busy
                    # machine can ring this queue constantly while writing
                    # nothing, and a stream silent past the clients' 35 s
                    # watchdog is torn down as stalled.
                    idle = SSE_KEEPALIVE_S - (loop.time() - wrote_at)
                    try:
                        await asyncio.wait_for(queue.get(), timeout=max(idle, 0.0))
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        wrote_at = loop.time()
                        continue
                    # Coalesce (``LIST_FRAME_INTERVAL_S``): wait out the spacing,
                    # then drop every ring that arrived meanwhile — the ONE
                    # build below happens after all of them, so it answers
                    # them all.
                    wait = LIST_FRAME_INTERVAL_S - (loop.time() - sent_at)
                    if wait > 0:
                        await asyncio.sleep(wait)
                    while not queue.empty():
                        queue.get_nowait()
                    event = await _shared_list_event(
                        include_peers, daemon.table.list_revision, include_temporary
                    )
                    sent_at = loop.time()
                    if delta:
                        curr_digest = event.digest
                        if curr_digest == prev_digest:
                            continue
                        assert prev_digest is not None
                        delta_payload = build_sessions_delta(
                            prev_frame, prev_digest, event.frame, curr_digest
                        )
                        delta_json = json.dumps(delta_payload, separators=(",", ":"))
                        prev_frame = event.frame
                        prev_digest = curr_digest
                        last = event
                        if len(delta_json) >= 0.75 * len(event.event):
                            yield event.for_have(effective_have, seed=False)
                        else:
                            yield f"event: sessions_delta\ndata: {delta_json}\n\n"
                        wrote_at = loop.time()
                        continue
                    if event.event == last.event:
                        # A ring is "something MAY have changed"; most rings
                        # during streaming move nothing the list renders.
                        continue
                    last = event
                    yield event.for_have(effective_have, seed=False)
                    wrote_at = loop.time()
            finally:
                await _cleanup_stream(release)

        return SessionEventResponse(
            stream(),
            release=release,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    def known_device_id(value: object) -> str | None:
        """The device id a ``/seen`` body names that THIS machine knows, or ``None``.

        §3.1's ``device_id`` is the app's advice about who acted, and it ends up
        in the cloud's ``exclude`` for this machine's corrections, so it is
        accepted only when it names a device of this computer. Without the check
        an authenticated caller could put an arbitrary string into the fan-out's
        skip list; with it the field is bounded by the same read gate 4 already
        trusts (``push_devices.credential_facts``, read-only). The capability this
        closes is small and dominated — a paired device can already delete a row
        through the revoke route — so this is tidiness, not a boundary (review
        round 1, n1).

        A non-string, an empty string, one past the registry's own field bound,
        and a store this process cannot read all answer ``None``: none of them is
        a device id, and none of them fails the ack, because the field is
        advisory and the receipt is the read's whole purpose. The caller runs
        this off the event loop, for the reason ``_note_device_credential``
        states: this daemon serves a 2 s SSE repaint loop.
        """
        if not isinstance(value, str) or not value:
            return None
        if len(value) > mobile_push_devices.MAX_FIELD_CHARS:
            return None
        from local_operator.paths import config_dir

        try:
            facts = mobile_push_devices.credential_facts(config_dir())
        except (mobile_push_devices.PushRegistryCorrupt, OSError):
            return None
        return value if any(fact.get("device_id") == value for fact in facts) else None

    async def api_session_seen(request: Request) -> Response:
        """The phone marks a session seen; the unread verdict clears.

        Auth-gated like every /api route. The verdict is durable (see
        :mod:`.seen`), so it survives a daemon restart. Unknown ids 404 the
        same way the history route does — a live generation OR a durable user
        session — so the endpoint cannot be used to probe arbitrary paths.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        entry = _entry_for_session(daemon, session_id)
        if entry is None and await asyncio.to_thread(_durable_user_session_dir, session_id) is None:
            return await asyncio.to_thread(_temporary_deleted_response, session_id) or JSONResponse(
                {"error": "unknown session"}, status_code=404
            )
        from local_operator.session.attention import (
            SUPERSEDED_TOKEN_CODE,
            AttentionStore,
            SupersededCompletionToken,
        )

        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return JSONResponse(
                {"error": "completion_token is required; update the client"}, status_code=422
            )
        token = body.get("completion_token") if isinstance(body, dict) else None
        if not isinstance(token, str):
            return JSONResponse({"error": "completion_token is required"}, status_code=422)
        # §3.1's ADDITIVE field: the device that acted, when the caller is one.
        # It is advisory in the strict sense — it decides only who is SKIPPED by
        # the badge correction the worker emits for this ack — so a body that
        # omits it, or sends something that is not an id, acks exactly as it
        # always did. Refusing here would fail a read over a field the read does
        # not need; what IS checked is the value's shape and whether it names a
        # device of this computer (see ``known_device_id``).
        device_id = body.get("device_id") if isinstance(body, dict) else None
        if "target" in body and body["target"] != "human_unread":
            return JSONResponse({"error": "unknown receipt target"}, status_code=422)
        # Unadvertised, legacy `human: true` was ignored. Preserve that refusal:
        # only the new discriminator allows a read below the broad head.
        try:
            state = await asyncio.to_thread(
                AttentionStore().acknowledge, f"session/{session_id}", token, human="target" in body
            )
        except SupersededCompletionToken:
            # A REAL token that a newer completion has replaced. Its own 409
            # rather than the unknown-token sentence, because the phone's remedy
            # differs: the completion it is looking at is no longer the one the
            # conversation is asking about, so re-reading the projection and
            # acknowledging the token it now names is what clears the mark. The
            # body carries the machine code for exactly that branch (§ Read APIs
            # and transports in docs/ATTENTION.md).
            return JSONResponse(
                {
                    "error": "completion token superseded by a newer completion",
                    "code": SUPERSEDED_TOKEN_CODE,
                },
                status_code=409,
            )
        except ValueError:
            return JSONResponse({"error": "unknown completion token"}, status_code=409)
        # The next list paint must already show the authoritative verdict,
        # without discarding the 100-dir durable scan cache.
        daemon.table.invalidate_merged_summaries()
        daemon.table.notify_list_changed()
        # S6's nudge (ADR §3.1, step 2), and it is a NUDGE and nothing more: the
        # receipt was written above, so the worker is told which device acted and
        # on which conversation — and no more than that. It writes no receipt,
        # acks nothing and touches no ``deliveries`` row: the attention emit is a
        # consequence of the read state that moved here, never a second
        # acknowledgement path, and the pass that emits it reads the store for
        # itself. ``None`` on the in-process worker (a daemon with push not
        # armed) is not a failure — but note the guard also keeps an unarmed
        # daemon from paying the registry read below. The conversation is the
        # store key, because the hint is applied only to the change it names.
        worker = daemon.push_worker
        if worker is not None and device_id is not None:
            known = await asyncio.to_thread(known_device_id, device_id)
            # ``revision[1]`` is the acknowledged watermark this receipt just moved
            # the conversation to — the same value ``acknowledgement_map``
            # returns — and it rides the nudge so the pass can tell THIS change
            # from a later one on the same conversation (review round 2, m2).
            # Guarded rather than indexed: the receipt above is already written,
            # and a store shape this route does not recognise must not fail a read
            # that has succeeded.
            revision = state.get("revision") if isinstance(state, dict) else None
            if known is not None and isinstance(revision, list) and len(revision) == 2:
                worker.note_ack(
                    device_id=known,
                    conversation=f"session/{session_id}",
                    acknowledged=revision[1],
                )
        return JSONResponse({"ok": True, "attention": state})

    async def api_attention_seen_many(request: Request) -> Response:
        """The bulk sibling of ``/api/sessions/{id}/seen``: clear the pile, one write.

        The phone's list can enumerate every conversation ``GET /api/attention/unread``
        names, and issue #2016 is that clearing the pile was one-at-a-time. This
        route mirrors the desktop plane's ``POST /v1/desktop/attention/seen``
        contract: the body carries the completions the caller actually RENDERED
        (``{"items": [{"session_id", "completion_token"}, ...]}``, 1..500),
        the answer is the three per-item verdict buckets, and a batch that
        clears nothing is still 2xx -- the buckets ARE the answer.

        NOT A SWEEP, and the distinction is the whole safety story (shared with
        the desktop route's own wording): the receipt is compared against each
        conversation's CURRENT completion inside one write transaction
        (:meth:`AttentionStore.acknowledge_many`), so a completion published
        after the caller's render is not in the batch and stays unread. A
        real-but-replaced token answers ``superseded`` for that item; it never
        moves a watermark no surface can see.

        PER-ITEM, never per-call: an item for a conversation this machine cannot
        acknowledge answers ``unknown`` FOR THAT ITEM, so one stale row cannot
        cost the others their receipt. "Known" here is the MOBILE listing's own
        predicate rather than the desktop facade's, deliberately: a conversation
        is known iff it is among the rows ``daemon.table.entries`` serves (the
        list's population, ``ended`` included -- an ended conversation can still
        be listed while its receipt is unread) or
        :func:`_durable_user_session_dir` resolves it (the marker predicate the
        badge aggregate itself uses, plus a transcript). The desktop route
        reaches the same store through
        :meth:`DesktopSessions.acknowledge_attention_many`, whose check is
        ``is_dir()`` + ``is_user_session``; the two agree on every conversation
        either surface can render, and a receipt naming a row this daemon cannot
        see is the one thing both must refuse.

        SHAPE BEFORE BEHAVIOUR: an item's ``session_id`` (12 lowercase hex) and
        ``completion_token`` (the completion's UUID) are validated here, exactly
        as the desktop ``SeenItem`` validates them, so a malformed pair is a 422
        rather than a 200 whose bucket happens to say ``unknown`` -- the two
        surfaces answer the same shape the same way. The id pattern is the one
        the store's own receipt path uses, imported so a copy cannot drift.

        Body fields are additive forever: ``device_id`` (optional, advisory
        exactly as on the single route) decides only who is SKIPPED by the
        badge correction the push worker emits for a cleared conversation.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return JSONResponse({"error": "items is required; update the client"}, status_code=422)
        if isinstance(body, dict) and "target" in body:
            return JSONResponse({"error": "receipt target belongs on each item"}, status_code=422)
        items = body.get("items") if isinstance(body, dict) else None
        if not isinstance(items, list) or not items:
            return JSONResponse(
                {"error": "items (a non-empty list of receipts) is required; update the client"},
                status_code=422,
            )
        if len(items) > SEEN_MANY_MAX_ITEMS:
            return JSONResponse(
                {"error": f"items is limited to {SEEN_MANY_MAX_ITEMS} receipts per call"},
                status_code=422,
            )
        # The shared id shape, imported from the store's own receipt path so a
        # copy cannot drift (``local_operator.session.attention``'s own note).
        from local_operator.session.attention import _SESSION_ID_RE

        receipts: list[tuple[str, str, bool]] = []
        for item in items:
            session_id = item.get("session_id") if isinstance(item, dict) else None
            token = item.get("completion_token") if isinstance(item, dict) else None
            if not isinstance(session_id, str) or not isinstance(token, str):
                return JSONResponse(
                    {"error": "each item needs a session_id and a completion_token"},
                    status_code=422,
                )
            if not _SESSION_ID_RE.fullmatch(session_id) or not _COMPLETION_TOKEN_RE.fullmatch(
                token
            ):
                return JSONResponse(
                    {
                        "error": (
                            "session_id must be 12 lowercase hex characters and "
                            "completion_token must be the completion's UUID"
                        )
                    },
                    status_code=422,
                )
            if "target" in item and item["target"] != "human_unread":
                return JSONResponse({"error": "unknown receipt target"}, status_code=422)
            receipts.append((session_id, token, "target" in item))
        # The known-session check runs in the worker with the write: it stats
        # the durable directory, and the single route's own contract is the bar
        # (a live generation OR a durable user conversation; everything else is
        # `unknown` for its item rather than a refusal for the call).
        entry_ids = {entry.record.session_id for entry in daemon.table.entries.values()}

        def acknowledge() -> dict[str, Any]:
            from local_operator.session.attention import AttentionStore

            store = AttentionStore()
            outcomes: list[tuple[str, dict[str, Any] | None]] = [
                ("unknown", None) for _ in receipts
            ]
            batched: list[int] = []
            for index, (session_id, _, _) in enumerate(receipts):
                if session_id not in entry_ids and _durable_user_session_dir(session_id) is None:
                    continue
                batched.append(index)
            verdicts = store.acknowledge_many(
                [(f"session/{receipts[i][0]}", receipts[i][1], receipts[i][2]) for i in batched]
            )
            for index, verdict in zip(batched, verdicts):
                outcomes[index] = (verdict["status"], verdict["state"])
            result: dict[str, Any] = {"read": [], "superseded": [], "unknown": []}
            for (session_id, _, _), (status, state) in zip(receipts, outcomes):
                if status == "read":
                    result["read"].append(state)
                else:
                    result[status].append(session_id)
            return result

        result = await asyncio.to_thread(acknowledge)
        # The next list paint must already show the authoritative verdicts,
        # without discarding the durable scan cache.
        daemon.table.invalidate_merged_summaries()
        daemon.table.notify_list_changed()
        # S6's nudge, once per conversation the batch actually cleared -- the
        # same advisory half the single route carries, with the same guards
        # (``None`` on an unarmed daemon is not a failure, and the guard keeps
        # an unarmed daemon from paying the registry read).
        worker = daemon.push_worker
        device_id = body.get("device_id") if isinstance(body, dict) else None
        if worker is not None and device_id is not None:
            known = await asyncio.to_thread(known_device_id, device_id)
            if known is not None:
                for cleared in result["read"]:
                    revision = cleared.get("revision") if isinstance(cleared, dict) else None
                    if isinstance(revision, list) and len(revision) == 2:
                        worker.note_ack(
                            device_id=known,
                            conversation=str(cleared.get("conversation_id") or ""),
                            acknowledged=revision[1],
                        )
        return JSONResponse({"ok": True, **result})

    async def api_session_pin(request: Request) -> Response:
        """Set a conversation's durable pin to the state the caller asked for.

        THE SHARED STORE, through ``SessionTable.set_pins`` ->
        :mod:`local_operator.tui.sidebar_pins`. A pin made here is the SAME pin
        the terminal's ``F10`` and the desktop app's row action read and write,
        which is the requirement this route exists for: a pin is a durable
        statement about a conversation, and the moment the phone keeps its own
        list the three surfaces disagree about which conversations are pinned.

        DESIRED STATE, NOT A TOGGLE, matching ``POST
        /v1/desktop/sessions/{id}/pin`` rather than the TUI's keypress. A
        dropped response must not flip the pin BACK when the caller retries, so
        the body names the state wanted and a retry lands on the same one;
        re-pinning an already-pinned session is a no-op, which is also what
        keeps a re-pin from reordering the newest-pin-first store.

        Refused for an id this machine has no conversation for, exactly like
        ``/seen`` beside it — a live generation OR a durable user session — so
        the route cannot be used to plant arbitrary ids in the store, and a pin
        to a conversation that never existed cannot appear and then linger as an
        entry that resolves to nothing.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        entry = _entry_for_session(daemon, session_id)
        if entry is None and _durable_user_session_dir(session_id) is None:
            return _temporary_deleted_response(session_id) or JSONResponse(
                {"error": "unknown session"}, status_code=404
            )
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return JSONResponse({"error": "pinned (a boolean) is required"}, status_code=422)
        pinned = body.get("pinned") if isinstance(body, dict) else None
        # STRICT, for the reason the desktop route spells out: a truthy
        # int/string is not a state the client meant, and accepting it would
        # store a pin whose provenance nobody can reconstruct.
        if not isinstance(pinned, bool):
            return JSONResponse({"error": "pinned (a boolean) is required"}, status_code=422)
        # A PIN NEEDS THE CONVERSATION'S FOLDER, because that is what the one
        # reader keeps: ``read_pins`` prunes every id with no directory under
        # ``sessions/``. A live session in the window before its conversation
        # materialises passes the known-session check above yet has no folder, so
        # accepting it answered 200 ``pinned: true`` for a row that stayed
        # unpinned, and left the id in the file to pin itself silently once the
        # folder appeared (QA round 1, Q2). Refused rather than deferred: a 409
        # the phone shows as "could not save the pin" is honest, and the same
        # press works a moment later. The stream is woken so the client's
        # optimistic star is replaced by the listing's truth at once. Unpinning
        # stays allowed -- it cannot plant anything, and it answers ``false``.
        #
        # THE BODY CARRIES ONLY THE HALF THE WRAPPER CANNOT: both screens render
        # this as "Could not save the pin: <this>", so a body that also said the
        # pin was not saved read as two clauses doing one job -- and its second
        # clause landed on `message` for a screen that had just said there are
        # none (design round 5, D13). What is left names the reason and the
        # remedy in one sentence, from either surface: the list's long-press has
        # no composer in reach, so the advice is what to send, not where.
        if pinned:
            # A pin is a promise to keep; a temporary chat is one to delete.
            from local_operator.paths import config_dir
            from local_operator.session.temporary import pin_refusal

            code = await asyncio.to_thread(pin_refusal, config_dir(), session_id)
            if code:
                return _temporary_refusal(code, session_id)
        if pinned and not await asyncio.to_thread(_session_folder_exists, session_id):
            daemon.table.notify_list_changed()
            return JSONResponse(
                {"error": "no saved messages yet — pin it after you send one"},
                status_code=409,
            )
        state = await asyncio.to_thread(daemon.table.set_pins, session_id, pinned)
        # THE STREAM WAKE IS THE LOOP'S, not the worker's (review round 1, MAJOR 2).
        # ``notify_list_changed`` puts onto asyncio queues, which is only safe on the
        # loop; doing it inside the ``to_thread`` above could drop the repaint until
        # the next keepalive, so the pin would appear late for no reason.
        daemon.table.notify_list_changed()
        # The caller gets the state the list will show (the read-back), so a retry
        # is idempotent and the answer cannot claim a pin the reader pruned.
        return JSONResponse({"ok": True, "pinned": state})

    async def api_session_temporary(request: Request) -> Response:
        """Make a conversation temporary or keep it: ``{"temporary": bool}``.

        The relay twin of ``POST /v1/desktop/sessions/{id}/temporary``, with the
        same desired-state body, reply ``{"session_id", "temporary"}`` and
        refusals (409 ``session_pinned``/``session_in_project``/
        ``session_not_user``; 404 ``session_not_found``/``session_temporary_deleted``).
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir
        from local_operator.session import temporary as temp

        session_id = str(request.path_params["session_id"])
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            body = None
        wanted = body.get("temporary") if isinstance(body, dict) else None
        if not isinstance(body, dict) or set(body) != {"temporary"} or not isinstance(wanted, bool):
            return JSONResponse({"error": "temporary (a boolean) is required"}, status_code=422)

        def apply() -> JSONResponse | dict[str, Any]:
            root = config_dir()
            if session_id in ("", ".", "..") or Path(session_id).name != session_id:
                return _temporary_refusal(temp.CODE_NOT_FOUND, session_id)
            if not (root / "sessions" / session_id).is_dir():
                return _temporary_deleted_response(session_id) or _temporary_refusal(
                    temp.CODE_NOT_FOUND, session_id
                )
            result = temp.write_mark(root, session_id, wanted, by="relay")
            if not result.ok:
                return _temporary_refusal(result.code, session_id)
            daemon.table.invalidate_summaries_cache()
            return {"session_id": session_id, "temporary": temp.RowProjector(root).info(session_id)}

        answer = await asyncio.to_thread(apply)
        if isinstance(answer, JSONResponse):
            return answer
        # The row moves between the ordinary list and the Temporary group.
        daemon.table.notify_list_changed()
        return JSONResponse(answer)

    async def api_tags(request: Request) -> Response:
        """``GET /api/tags`` -- the shared catalogue, READ-ONLY on the phone.

        THE SAME STORE, the same wire shape as ``GET /v1/desktop/tags``: id,
        name, registry order, and the number of conversations assigned. That
        read is deliberately served rather than reimplemented, and there is
        deliberately no phone-side create/rename (``PUT /api/tags``): identity
        is a cross-surface contract, so forking category logic is how the phone
        ends up with a tag the desktop cannot see or cannot name. Creating and
        renaming stay where they already live -- desktop and agent callers --
        and the phone renders what they publish.

        ``conversations`` is the store's own ``usage_counts``: distinct session
        DIRECTORIES with an assignment, archived/hidden included (they still
        hold the assignment) and deleted excluded (an assignment file left
        below a deleted conversation is not a conversation). The count is not
        "rows on this phone's page", so it cannot disagree with the desktop's
        count for the same category.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir
        from local_operator.session.session_tags import read_categories, usage_counts

        def read() -> dict[str, Any]:
            counts = usage_counts(config_dir())
            return {
                "tags": [
                    {**tag, "order": order, "conversations": counts.get(tag["id"], 0)}
                    for order, tag in enumerate(read_categories(config_dir()))
                ]
            }

        return _etag_json_response(request, await asyncio.to_thread(read))

    async def api_checklist(request: Request) -> Response:
        """Read or replace one item without mutating the live projection or its ETag."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.session import checklist, compression

        sid = str(request.path_params["session_id"])
        directory = (
            await asyncio.to_thread(_durable_user_session_dir, sid)
            if re.fullmatch(r"[a-f0-9]{12}", sid)
            else None
        )
        if directory is None:
            return JSONResponse({"error": "unknown session"}, status_code=404)
        try:
            if request.method == "PUT":
                change = checklist.Change.model_validate(await request.json())
                state = await asyncio.to_thread(checklist.update, directory, change)
            else:
                state = await asyncio.to_thread(checklist.read, directory)
        except ValueError:
            return JSONResponse({"error": "invalid_checklist"}, status_code=422)
        except KeyError:
            return JSONResponse({"error": "unknown_message"}, status_code=404)
        except checklist.Conflict as exc:
            return JSONResponse(
                {
                    "error": "checklist_conflict",
                    "reason": exc.reason,
                    "source": exc.source,
                    "revision": exc.revision,
                },
                status_code=409,
            )
        except (OSError, compression.ArchiveError):
            return JSONResponse({"error": "checklist_unavailable"}, status_code=503)
        return JSONResponse(state.model_dump(), headers={"Cache-Control": "no-store"})

    async def api_session_tags(request: Request) -> Response:
        """``PUT /api/sessions/{session_id}/tags`` -- set ONE conversation's tags.

        DESIRED STATE, like the pin route above and like ``PUT
        /v1/desktop/sessions/{session_id}/tags``: the body names the whole
        assignment (``{"tags": [ids], "primary": id | null}``) and is applied
        atomically, so a dropped response can be retried and lands on the same
        state. ``tags: [], primary: null`` clears, which is the one shape that
        has to be expressible without inventing a separate verb.

        Refusals, each with NO file change:
        * 422 from the STORE's own validation -- unknown id, duplicate ids,
          more than 8, or a primary outside ``tags`` -- using the store's
          sentence verbatim. That sentence is what the desktop surface shows;
          re-wording it here would be a second vocabulary for one rule.
        * 422 for a malformed body: exactly two keys, ``tags`` (a list of
          category ids) and ``primary`` (an id or null), are required -- an
          absent ``primary`` or an unknown/extra key is refused rather than
          defaulted, because a defaulted ``primary`` silently re-primaries
          the conversation (review round 1, MINOR-1). Types only, so the
          store is never handed a value it would raise ``TypeError`` on.
        * 404 for an id this machine has no conversation for: bad shape,
          unknown, or a REMOTE/mesh id. The rule is the desktop route's own --
          a folder under ``sessions/`` -- not merely a live entry, because a
          live generation in the window before its folder materialises would
          leave an assignment no surface lists (review round 1, MINOR-2). A
          remote row is listed (see ``_list_frame``) but its assignment lives
          in the other device's store and this relay has no directory to
          write; refusing is what keeps a tag from binding to a conversation
          this surface cannot see.

        The read-back is canonical: names resolved from ONE registry snapshot
        AFTER the write, orphan ids pruned, and the settled primary -- so the
        client renders the answer instead of re-deriving it, and a concurrent
        category deletion answers the assignment the store actually kept.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        # The store's own id contract. Checked before the store so a shape it
        # would reject as ``ValueError`` is the ROUTE's documented 404 rather
        # than a 422 about a category.
        if not re.fullmatch(r"[a-f0-9]{12}", session_id):
            return JSONResponse({"error": "unknown session"}, status_code=404)
        # The desktop route's own admission rule: the conversation must have a
        # durable directory. A live entry alone is not enough -- the tag store
        # has no directory prune (unlike ``read_pins``), so accepting one would
        # store an assignment that no listing ever resolves against.
        if not await asyncio.to_thread(_session_folder_exists, session_id):
            return JSONResponse({"error": "unknown session"}, status_code=404)
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return JSONResponse({"error": _TAG_BODY_ERROR}, status_code=422)
        # EXACTLY TWO KEYS. An absent ``primary`` cannot default to null: that
        # turns a malformed request into a real, user-visible re-primary, and
        # an unknown key would be silently ignored where the desktop model
        # refuses it (``extra="forbid"``).
        if not isinstance(body, dict) or set(body) != {"tags", "primary"}:
            return JSONResponse({"error": _TAG_BODY_ERROR}, status_code=422)
        tag_ids = body["tags"]
        primary = body["primary"]
        # TYPES ONLY: every value-level rule (cap, duplicates, unknown ids,
        # primary membership) is the store's, in the store's words.
        if (
            not isinstance(tag_ids, list)
            or any(not isinstance(key, str) for key in tag_ids)
            or (primary is not None and not isinstance(primary, str))
        ):
            return JSONResponse({"error": _TAG_BODY_ERROR}, status_code=422)
        from local_operator.paths import config_dir
        from local_operator.session.session_tags import (
            read_categories,
            read_entity_tags,
            set_entity_tags,
        )

        def apply() -> dict[str, Any]:
            root = config_dir()
            # ``set_entity_tags`` validates EVERYTHING before it writes, so the
            # 422 paths below leave the store byte-identical.
            set_entity_tags(root, "session", session_id, list(tag_ids), primary)
            categories = read_categories(root)
            state = read_entity_tags(root, "session", session_id, categories=categories)
            lookup = {tag["id"]: tag for tag in categories}
            return {
                "session_id": session_id,
                "tags": [lookup[key] for key in state["tags"] if key in lookup],
                "primary": state["primary"],
            }

        try:
            state = await asyncio.to_thread(apply)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        # PUBLISH THIS WRITE'S MARKER BEFORE WAKING. The scan watcher compares
        # against ``_tags_notified`` rather than the table's cache token, so
        # recording the marker this route just produced keeps the next tick
        # from repainting the same change twice -- while an external write in
        # the window still differs and still wakes (QA round 1, Q-1).
        daemon._tags_notified = await asyncio.to_thread(_tags_marker, config_dir())
        # THE STREAM WAKE IS THE LOOP'S, never the worker's (same rule the pin
        # route states): ``notify_list_changed`` puts onto asyncio queues. Every
        # connected client repaints with this row's new tags, and the writer's
        # own optimistic render is replaced by the canonical read-back above.
        daemon.table.invalidate_merged_summaries()
        daemon.table.notify_list_changed()
        return JSONResponse(state)

    async def api_transfer_session(request: Request) -> Response:
        """``POST /api/sessions/{session_id}/transfer`` — move (or copy) one conversation.

        THE WRITE HALF of the phone's "sessions and delegation" parity, and the
        relay's half of ``POST /v1/desktop/sessions/{session_id}/transfer``:
        same body (``{to, keep?, wait_s?, request_id?}``, ``to`` a device id or
        ``"local"``), same receipt (``phases``, ``locality``, ``owner_device``,
        ``state``, ``source_retired``, ``session_id``, ``new_session_id``, ``mode``,
        ``replayed``), and — where the two planes differ — this plane's
        vocabulary: refusals carry the move's own sentence in ``error`` and its
        machine ``code`` beside it, which is what ``web/src/api.ts`` reads, and
        the codes themselves (``busy``/``unreachable``/``relay_unavailable``/…) are
        passed through un-smoothed, because the phone renders them.

        A LONG-HELD REQUEST, deliberately: the move is a retirement, a copy and
        a confirmation, and the only bound is ``mobility.request_move``'s own
        per-shape client deadline — a caller that gave up first would report its
        own timeout for a move the relay was about to answer. The blocking call
        runs on a worker thread, so the phone's stream and other sessions are
        not parked behind it.

        ``request_id`` IS THE IDEMPOTENCE KEY (at-most-once per id): a retried
        request replays its recorded receipt with ``replayed: true`` instead of
        starting a second move, and a same-id retry that ARRIVES MID-MOVE waits
        on the journal's per-key lock and then replays. The refusal shapes that
        are RECORDED — so a retry replays them rather than re-dialling — are
        the unconfirmed family (``mobile_mesh.MOVE_UNCONFIRMED_CODES``: the
        request may be in flight, or was never answered) and a control reply
        this build cannot read (``relay.control_request``'s ``frame_unreadable``
        / ``frame_too_large``: the relay ANSWERED, so whether the move ran is
        unknown and a same-id retry must not start a second one); every other
        refusal left nothing behind and RELEASES the id, so a user who frees the
        session up and presses again is not answered from a refusal forever.

        A STORE THAT CANNOT TAKE THE WRITE IS ITS OWN ANSWER, not a bare 500
        (QA round 2, Q2083-R2-1): the journal's disk-full condition is
        classified by the shared ladder (``session/store_failures.py``) and
        refused 507 ``store_out_of_space`` — the desktop plane's own status and
        code for it — while a condition the ladder does not claim (a read-only
        root's ``PermissionError``) is re-raised untouched, exactly as the
        desktop ladder re-raises it.

        A MOVE WHOSE ANSWER NEVER CAME IS A 503, never a 409 that reads as
        "nothing changed" (Addendum 2 C): the request was sent and the outcome
        is unknown, which is a different instruction to the user than "the move
        was refused". A reply that CAME back unreadable is the frame family
        above, mapped as the desktop route maps it: the default 409 with the
        relay's sentence verbatim (this route reaches that status through its
        one rule below — 503 only for ``MOVE_UNCONFIRMED_CODES``).
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        session_id = str(request.path_params["session_id"])
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return JSONResponse({"error": "a JSON body with 'to' is required"}, status_code=422)
        fields, refusal = mobile_mesh.parse_transfer_body(body)
        if fields is None:
            return JSONResponse({"error": refusal}, status_code=422)

        async def operation() -> dict[str, Any]:
            try:
                result = await asyncio.to_thread(
                    mobile_mesh.request_transfer,
                    config_dir(),
                    session_id,
                    to=fields["to"],
                    keep=fields["keep"],
                    wait_s=fields["wait_s"],
                )
            except MeshRefusal as error:
                # A CONTROL REPLY THIS BUILD CANNOT READ (``frame_unreadable`` /
                # ``frame_too_large`` from ``relay.control_request``): the relay
                # ANSWERED ``session_move`` — it is not a relay that stayed
                # silent — so the move may have run and the outcome is unknown.
                # RETURNED here (so the journal RECORDS it) rather than routed
                # through the refuse/Unclaimed branch below, which would RELEASE
                # it as a refusal that "left nothing behind" — untrue of an
                # answer nobody read. A same-id retry therefore replays this
                # verbatim sentence instead of starting a second move for a
                # request whose first attempt may still be running (the
                # at-most-once rule). Code and sentence are the desktop route's
                # own vocabulary for these raises, and the status is its own
                # default for the family too (409, ``_http_refusal``); no
                # ``changed`` key is carried — a reply this build could not read
                # makes no claim either way.
                return {"refused": True, "code": error.code, "message": str(error)}
            if not result.get("refused"):
                return result
            code = str(result.get("code") or "move_refused")
            if code in mobile_mesh.MOVE_UNCONFIRMED_CODES:
                # RETURNED rather than raised, so the receipt journal RECORDS it:
                # a retry of this request id replays "unconfirmed" instead of
                # starting a second move for a request whose first attempt may
                # still be running.
                return result
            # NOTHING WAS MOVED, so the id stays usable: see the docstring.
            raise Unclaimed(result)

        try:
            if fields["request_id"]:
                key = f"transfer:{session_id}:{fields['request_id']}"
                result = await daemon.transfer_receipts().run(key, fields, operation)
            else:
                try:
                    result = await operation()
                except Unclaimed as unclaimed:
                    # No journal, so there is nothing to release; the refusal is
                    # the answer either way.
                    result = unclaimed.result
        except TransferConflict as conflict:
            return JSONResponse(
                {"error": str(conflict), "code": "receipt_conflict"}, status_code=409
            )
        except ReceiptsUnreadable as unreadable:
            return JSONResponse(
                {"error": str(unreadable), "code": "receipt_store_unreadable"}, status_code=503
            )
        except OSError as error:
            # THE STORE'S DISK-FULL CONDITION, IN THE HOUSE LADDER'S WORDS (QA
            # round 2, Q2083-R2-1). The journal's writes raise raw ``OSError``s,
            # and this route used to let them escape as a bare 500 — a phone
            # cannot tell "the disk is full" from "the relay crashed", which is
            # the distinction the desktop's ladder exists to name. The
            # CLASSIFIER is the shared one (``session/store_failures.py``:
            # ENOSPC/EDQUOT -> 507 ``store_out_of_space``), so the two planes
            # keep one vocabulary for the condition; only the body's field
            # names remain this plane's (``error``/``code``, what
            # ``web/src/api.ts`` reads).
            #
            # Everything the ladder cannot classify is RE-RAISED untouched,
            # exactly as the desktop ladder re-raises it: a read-only root's
            # ``PermissionError`` keeps its existing 500 on both planes rather
            # than being reshaped into an answer, and so does every other
            # ``OSError`` whose own route has better words for it.
            failure = store_failure(error, config_dir())
            if failure is None:
                raise
            logger.log(
                failure.level,
                "mobile store failure %s at %s %s (session %s)",
                failure.code,
                request.method,
                request.url.path,
                session_id,
                exc_info=error if failure.traceback else None,
            )
            return JSONResponse(
                {"error": failure.message, "code": failure.code}, status_code=failure.status
            )
        if result.get("refused"):
            code = str(result.get("code") or "move_refused")
            return JSONResponse(
                {"error": str(result.get("message") or "the move was refused"), "code": code},
                status_code=503 if code in mobile_mesh.MOVE_UNCONFIRMED_CODES else 409,
            )
        return JSONResponse(result)

    async def api_subagent_detail(request: Request) -> Response:
        """Full state for the one descendant named by the active phone route."""
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        job_id = str(request.path_params["job_id"])
        detail = daemon.subagent_details.get((session_id, job_id))
        if detail is None:
            projection = await daemon._capture_durable_projection(session_id)
            if projection is not None:
                # A refused capture (a display clear raced the fold) still must
                # not 500: fall through to the durable 404; the next request
                # rebuilds once the state settles.
                detail = daemon.subagent_details.get((session_id, job_id))
        if detail is None:
            return JSONResponse({"error": "unknown subagent"}, status_code=404)
        # Lazy per-child todo snapshot read (moved out of cold ``_durable_projection``
        # so an 80-child roster pays zero child disk reads on root session open and
        # no older child silently loses its todos past ``_COLD_TODO_CHILD_LIMIT``).
        child_session_id = detail.get("session_id")
        if (
            not detail.get("todos")
            and isinstance(child_session_id, str)
            and child_session_id
            and child_session_id not in (".", "..")
            and Path(child_session_id).name == child_session_id
        ):

            def _load_child_todos(cid: str) -> list[dict[str, Any]]:
                from local_operator.mobile.projection import ProjectionFold
                from local_operator.paths import config_dir

                child_dir = config_dir() / "sessions" / cid
                if not child_dir.is_dir():
                    return []
                raw = (_custom_snapshot_cache().load(child_dir, "todo_snapshot") or {}).get(
                    "items"
                ) or []
                if not raw:
                    return []
                return [phase.to_json() for phase in ProjectionFold._todo_phases(raw)]

            lazy_todos = await asyncio.to_thread(_load_child_todos, child_session_id)
            if lazy_todos:
                detail = {**detail, "todos": lazy_todos}
                if daemon.subagent_details.get((session_id, job_id)) is not None:
                    daemon.subagent_details[(session_id, job_id)] = detail
        return JSONResponse(detail)

    async def api_subagent_history(request: Request) -> Response:
        """Page one child's transcript, never the root conversation.

        The selected detail proves the child session id belongs to this root
        lineage before the route reaches disk. That isolation matters because
        child transcripts intentionally do not qualify as public root routes.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        job_id = str(request.path_params["job_id"])
        detail = daemon.subagent_details.get((session_id, job_id))
        if detail is None:
            projection = await daemon._capture_durable_projection(session_id)
            if projection is not None:
                # See api_subagent_detail: a refused capture is not an error;
                # fall through to the durable 404 rather than a 500.
                detail = daemon.subagent_details.get((session_id, job_id))
        child_session_id = detail.get("session_id") if detail else None
        if not isinstance(child_session_id, str) or not child_session_id:
            return JSONResponse({"error": "subagent history unavailable"}, status_code=404)
        before = request.query_params.get("before")
        try:
            limit = max(1, min(int(request.query_params.get("limit", "80")), 200))
        except ValueError:
            limit = 80
        page, has_more = await asyncio.to_thread(
            _history_page, child_session_id, before, limit, durable_only=False
        )
        return JSONResponse(_history_response(page, has_more))

    async def api_session_history(request: Request) -> Response:
        """Older transcript entries for lazy loading.

        The live projection (SSE) is a tail WINDOW — the fold caps it, so a
        long session's older messages never reach the phone. This endpoint
        folds the session's FULL on-disk transcript with the same render
        semantics and serves the pages the cap dropped, so scrolling up
        back-fills history. ``before`` is the id of the oldest entry the
        phone already has; the response is the page of entries immediately
        OLDER than it (chronological within the page). ``journal=1`` starts
        at the actual end of the retained journal, not the render's tail. Its
        next request uses the same flag and ``before`` the page's oldest row.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        entry = _entry_for_session(daemon, session_id)
        # A host generation is optional for reads: Previous conversations keep
        # the same public route and page directly from their durable transcript.
        # Live sessions retain the existing eligibility path; durable-only
        # routes must prove they are user sessions before any filesystem read.
        try:
            owner_row = await remote_row(session_id) if entry is None else None
        except (RemoteSessionError, MeshRefusal) as exc:
            return remote_failure(exc)
        if (
            entry is None
            and owner_row is None
            and await asyncio.to_thread(_durable_user_session_dir, session_id) is None
        ):
            return await asyncio.to_thread(_temporary_deleted_response, session_id) or JSONResponse(
                {"error": "unknown session"}, status_code=404
            )
        return await serve_history(request, session_id, owner_row, durable_only=entry is None)

    async def serve_history(
        request: Request,
        session_id: str,
        owner_row: Any,
        *,
        durable_only: bool,
        receipt: TeamRestoreOpen | None = None,
    ) -> Response:
        # The receipt reader shares cursor/VIEW/render behavior but never the
        # generic session resolver or the generic reader's ETag cache.
        def history_response(data: dict[str, Any]) -> Response:
            return JSONResponse(data) if receipt else _etag_json_response(request, data)

        before = request.query_params.get("before")
        # FORWARD CURSOR (delta-sync Phase 2b, ``capabilities.history_after``):
        # the rows NEWER than the newest one the phone holds, so a resume reads
        # one forward page instead of healing backwards from the live tail.
        after = request.query_params.get("after")
        journal_values = request.query_params.getlist("journal")
        journal = journal_values == ["1"]
        if journal_values and not journal:
            return JSONResponse({"error": "journal must be 1"}, status_code=400)
        if journal and after is not None:
            return JSONResponse({"error": "journal and after are exclusive"}, status_code=400)
        if journal and (before == "" or len(request.query_params.getlist("before")) > 1):
            return JSONResponse({"error": "invalid journal cursor"}, status_code=400)
        if before and after:
            return JSONResponse({"error": "before and after are exclusive"}, status_code=400)
        try:
            limit = max(1, min(int(request.query_params.get("limit", "80")), 200))
        except ValueError:
            limit = 80
        if owner_row is not None:
            try:
                result = await visible_mesh_history(
                    relay_root,
                    owner_row,
                    journal=journal,
                    before_id=before,
                    after_id=after,
                    limit=limit,
                    receipt_source=receipt.view.source if receipt and receipt.view else None,
                )
            except (RemoteSessionError, MeshRefusal) as exc:
                return remote_failure(exc)
            result = {key: value for key, value in result.items() if key != "mobile_session_read"}
            if result.get("reset"):
                return JSONResponse(result, status_code=409)
            return history_response(result)
        page, has_more = await asyncio.to_thread(
            _history_page,
            session_id,
            before,
            limit,
            durable_only=durable_only,
            after=after,
            journal=journal,
        )
        reset = getattr(page, "reset", "")
        if reset:
            # 409, not an empty 200: the cursor no longer names a row this
            # conversation can continue from, and the client's only correct
            # move is a full (cursor-less) read. ``reset`` is in the body too so
            # a client that reads bodies before statuses sees the same answer.
            return JSONResponse(
                {"error": "history cursor not found", "reset": True, "reason": reset},
                status_code=409,
            )
        return history_response(
            _history_response(
                page,
                has_more,
                inline_ui=request.query_params.get("inline_ui") == "1",
                inline_ui_image_grid=request.query_params.get("inline_ui_image_grid") == "1",
                journal=journal,
            ),
        )

    async def api_session_entry_details(request: Request) -> Response:
        """``GET /api/sessions/{session_id}/entries/{entry_id}/details``.

        On-demand expand payload for tool rows stripped by ``?details=lazy``
        (``capabilities.lazy_tool_details``). Searches the live tail first, then
        the cached durable fold off-loop, matching both exact row ids and
        canonical ``tc-<call>`` / ``<msg>:<call>`` tool call ids.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        entry_id = str(request.path_params["entry_id"])

        def _match_entry(rows: list[Any], target_id: str) -> Any | None:
            for row in rows:
                if getattr(row, "id", None) == target_id:
                    return row
            call_id = ""
            if target_id.startswith("tc-"):
                call_id = target_id[3:]
            elif ":" in target_id:
                call_id = target_id.rsplit(":", 1)[-1]
            if call_id:
                for row in rows:
                    if getattr(row, "tool_call_id", "") == call_id:
                        return row
            return None

        entry = _entry_for_session(daemon, session_id)
        if entry is not None and entry.projection is not None:
            matched = _match_entry(entry.projection.transcript, entry_id)
            if matched is not None:
                return _etag_json_response(
                    request,
                    {
                        "entry_id": entry_id,
                        "details": dict(getattr(matched, "details", None) or {}),
                    },
                )

        def _load_durable_details() -> tuple[bool, dict[str, Any] | None]:
            directory = _durable_user_session_dir(session_id)
            if directory is None:
                return False, None
            from local_operator.session import compression

            if not compression.has_transcript(directory):
                return True, None
            try:
                state = _durable_fold_cache().load(directory)
            except Exception:  # noqa: BLE001 — unreadable journal is 404, not 500
                logger.debug("entry details: durable fold failed for %s", session_id, exc_info=True)
                return True, None
            matched = _match_entry(state.render, entry_id)
            if matched is None:
                return True, None
            return True, dict(getattr(matched, "details", None) or {})

        session_exists, details = await asyncio.to_thread(_load_durable_details)
        if details is not None:
            return _etag_json_response(request, {"entry_id": entry_id, "details": details})
        if entry is None and not session_exists:
            return await asyncio.to_thread(_temporary_deleted_response, session_id) or JSONResponse(
                {"error": "unknown session"}, status_code=404
            )
        return JSONResponse({"error": "entry not found"}, status_code=404)

    async def api_session_checkpoints(request: Request) -> Response:
        """The checkpoint manifest for one conversation: the rail's ticks.

        The relay half of ``GET /v1/desktop/sessions/{session_id}/checkpoints``
        (the desktop rail's manifest, design D9), derived from THIS machine's
        journal by ``session/transcript_index.py`` and served in the desktop's
        own wire shape through ``local_operator/mobile/checkpoints.py``.

        WHY THE PHONE NEEDS A ROUTE INSTEAD OF FOLDING ITS TRANSCRIPT: the
        phone's projection is a bounded tail WINDOW -- see
        ``api_session_history`` above, whose whole reason for existing is that
        the fold drops older rows -- so a rail built from the frames a phone
        holds would silently mark only the tail. The manifest covers every
        turn in the journal, loaded or not.

        Session resolution mirrors the history read beside it (a live
        generation, else a durable user conversation, else 404). No runtime is
        needed: a conversation nothing is serving still has its journal, which
        is where the manifest comes from.

        The manifest's own states carry the honesty: a journal that fails to
        READ after a successful stat (the case the mobile suite pins: a
        ``chmod 000`` file) answers ``index.state: "error"`` -- never the empty
        rail a ``ready`` manifest with no ticks means; a cold cache answers
        ``building`` while the background scan runs, and the phone polls like
        the desktop rail. The bound is exactly that: a journal that cannot be
        STAT'ED at all still maps to ``missing`` → ``ready`` + ``[]`` in the
        shared derivation -- pre-existing, deferred: the fix changes the
        desktop rail's and ``find``'s semantics and ships separately (recorded
        on PR #2068).
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        entry = _entry_for_session(daemon, session_id)
        if entry is None and await asyncio.to_thread(_durable_user_session_dir, session_id) is None:
            return await asyncio.to_thread(_temporary_deleted_response, session_id) or JSONResponse(
                {"error": "unknown session"}, status_code=404
            )
        from local_operator.mobile.checkpoints import manifest_payload
        from local_operator.paths import config_dir

        return _etag_json_response(request, await manifest_payload(config_dir(), session_id))

    def _ranged_media_response(
        request: Request, data: bytes, media_type: str, headers: dict[str, str]
    ) -> Response:
        """One media body, honouring a single byte Range.

        THE ONE RANGE SPELLING for every sound/attachment byte route. Phone Safari
        will not play audio or video that arrives as a full-body 200, and a media
        element asking for a byte window is its normal case. A range set the
        server does not honour (malformed, multi, inverted) is IGNORED into a
        full 200 — the spec's remedy — while a start at or past EOF is a genuine
        416 so the client learns its request was refused.
        """
        window = _range_window(request.headers.get("range", ""), len(data))
        if isinstance(window, str):
            # "unsatisfiable": the spec's own answer for a range set nothing
            # can satisfy (a start at or past EOF).
            return Response(
                content=b"",
                status_code=416,
                headers={
                    "Content-Range": f"bytes */{len(data)}",
                    "Accept-Ranges": "bytes",
                    **headers,
                },
            )
        if window is not None:
            first, last = window
            return Response(
                content=data[first : last + 1],
                status_code=206,
                media_type=media_type,
                headers={
                    "Content-Range": f"bytes {first}-{last}/{len(data)}",
                    "Accept-Ranges": "bytes",
                    **headers,
                },
            )
        return Response(
            content=data,
            media_type=media_type,
            headers={"Accept-Ranges": "bytes", **headers},
        )

    async def api_session_image(request: Request) -> Response:
        """One image attachment's bytes, fetched lazily by the transcript.

        The projection carries only lightweight image REFERENCES (entry id +
        block index + mime) so a per-token repaint stays small; the pixels are
        served here on demand. Live sessions use the cached replay for the
        tail. The retained journal resolves older rows from before compaction
        and all rows of ended conversations, without resuming a runtime.

        The session id, transcript row id and image-only index address the
        same image across runtime generations, so the response is immutable.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        entry = _entry_for_session(daemon, session_id)
        if entry is None:
            try:
                owner_row = await remote_row(session_id)
                if owner_row is not None:
                    return await remote_media_response(request, owner_row, "image")
            except (RemoteSessionError, MeshRefusal) as exc:
                return remote_failure(exc)
            # No remote owner can mean either a local conversation or an
            # unknown id. Apply history's user-session guard before parsing.
            directory = await asyncio.to_thread(
                _durable_user_session_dir, session_id, root=relay_root
            )
            if directory is None:
                return JSONResponse({"error": "unknown session"}, status_code=404)
        entry_id = request.query_params.get("entry", "")
        try:
            index = int(request.query_params.get("i", "0"))
        except ValueError:
            return JSONResponse({"error": "bad image index"}, status_code=400)
        if not entry_id:
            return JSONResponse({"error": "entry id is required"}, status_code=400)
        if entry is None:
            found = await asyncio.to_thread(
                _retained_image_bytes, relay_root, session_id, entry_id, index
            )
        else:
            found = await asyncio.to_thread(_image_bytes, entry.record, entry_id, index)
        if found is None:
            return JSONResponse({"error": "no such image"}, status_code=404)
        data, mime_type = found
        etag = f'"{hashlib.sha256(data).hexdigest()}"'
        # Compressible image attachments may be transcoded (e.g. PNG -> WebP)
        # under the same logical digest, so revalidate via ETag instead of
        # caching a stale Content-Type under ``immutable``.
        headers = {
            "ETag": etag,
            "Cache-Control": "private, max-age=86400, must-revalidate",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
        }
        if _weak_etag_matches(request.headers.get("if-none-match", ""), etag):
            return Response(status_code=304, headers=headers)
        return Response(
            content=data,
            media_type=mime_type,
            headers=headers,
        )

    async def api_session_inline_image(request: Request) -> Response:
        """One local `image_grid` `src` raster's bytes, resolved by session policy.

        `image_grid` placements carry local absolute/`~` paths rather than
        transcript attachment refs. `session/media.resolve_inline_image` owns
        the whole policy (allowed roots after symlink resolution, suffix
        allowlist, sensitive-path denylist, 20 MiB cap); this route adds the
        session gate, local-owner scope and ETag revalidation. Peer-hosted mesh
        sessions are a non-goal and answer 404 rather than proxying a path.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.session.media import (
            INLINE_IMAGE_MISSING,
            INLINE_IMAGE_TOO_LARGE,
            resolve_inline_image,
        )

        # Starlette already percent-decodes query params once; never unquote again
        # (a literal `%20` in a filename must survive as `%20`).
        raw_path = request.query_params.get("path")
        if raw_path is None or raw_path == "":
            return JSONResponse({"error": "path required"}, status_code=400)
        session_id = str(request.path_params["session_id"])

        try:
            owner_row = await remote_row(session_id)
        except (RemoteSessionError, MeshRefusal):
            return JSONResponse({"error": "image not found"}, status_code=404)
        if owner_row is not None:
            return JSONResponse({"error": "image not found"}, status_code=404)

        def load() -> Any:
            entry = _entry_for_session(daemon, session_id)
            durable_dir = _durable_user_session_dir(session_id, root=relay_root)
            if durable_dir is not None:
                directory = durable_dir
            elif (
                entry is not None
                and session_id not in ("", ".", "..")
                and Path(session_id).name == session_id
            ):
                # A live local session whose transcript is not materialised yet
                # still has a well-known session directory for its scratchpad.
                directory = relay_root / "sessions" / session_id
            else:
                return INLINE_IMAGE_MISSING
            cwd = str(getattr(entry.record, "cwd", "") or "") if entry is not None else ""
            if not cwd:
                cwd = _durable_identity(directory).cwd
            return resolve_inline_image(directory, raw_path, cwd=cwd)

        resolved = await asyncio.to_thread(load)
        if isinstance(resolved, str):
            if resolved == INLINE_IMAGE_TOO_LARGE:
                return JSONResponse({"error": "image too large"}, status_code=413)
            return JSONResponse({"error": "image not found"}, status_code=404)

        data = resolved.data or b""
        etag = f'"{hashlib.sha256(data).hexdigest()}"'
        # Agents overwrite files like `after.png` in place: never cache for a day.
        # Revalidate every load with ETag so unchanged bytes still cost only a 304.
        headers = {
            "ETag": etag,
            "Cache-Control": "private, no-cache",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; sandbox",
        }
        if _weak_etag_matches(request.headers.get("if-none-match", ""), etag):
            return Response(status_code=304, headers=headers)
        return Response(
            content=data,
            media_type=resolved.mime,
            headers=headers,
        )

    async def api_session_bridge_card_body(request: Request) -> Response:
        """The admitted body behind one inbound Team Bridge card (design §4).

        The relay twin of ``GET /v1/desktop/sessions/{id}/bridge-cards/{entry}/body``:
        both call ``team_bridge.card_body.resolve_card_body`` so a phone and a
        desktop can never disagree about what a card may show. Keyed by the
        transcript row the phone can already read, never by a message id, and
        only for a durable user conversation on THIS machine. Bodies are
        untrusted third-party text: private, never cached.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        entry_id = str(request.path_params["entry_id"])
        directory = await asyncio.to_thread(_durable_user_session_dir, session_id, root=relay_root)
        if directory is None:
            return JSONResponse({"error": "unknown session"}, status_code=404)
        from local_operator.team_bridge.card_body import (
            CardBodyNotFound,
            resolve_card_body,
        )

        try:
            answer = await resolve_card_body(
                relay_root, session_id, entry_id, sessions_root=directory.parent
            )
        except CardBodyNotFound:
            return JSONResponse({"error": "no such bridge card"}, status_code=404)
        return JSONResponse(answer, headers={"Cache-Control": "private, no-store"})

    async def api_session_attachment(request: Request) -> Response:
        """One attachment's bytes, with byte-Range (206) support.

        The generalization of ``api_session_image`` the video player needs:
        same on-disk transcript resolution, laziness and cache semantics,
        but keyed by the artifact ``kind`` and answering HTTP Range
        requests — phone Safari will not play a <video> that arrives as a
        full-body 200, and a media element asking for a byte window is the
        normal case, not an exotic one.

        ``kind`` scopes the index: each family (image, video) counts only
        its own blocks, exactly the walk its refs emitter writes, so a
        request answers the bytes its ref meant or nothing (404). An
        unknown kind is a 404 too — nothing of that family exists on this
        surface.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        entry = _entry_for_session(daemon, session_id)
        # File references are shared by local/remote mobile projections. Keep
        # the local half routable too, using the same retained-row resolver;
        # no client-supplied origin or stored path becomes a byte authority.
        if request.query_params.get("kind") == "file":
            directory = await asyncio.to_thread(
                _durable_user_session_dir, session_id, root=relay_root
            )
            if directory is not None:
                from local_operator.session.media import session_media

                try:
                    index = int(request.query_params.get("i", "0"))
                except ValueError:
                    return JSONResponse({"error": "invalid_media_index"}, status_code=400)
                source = await asyncio.to_thread(
                    session_media,
                    relay_root,
                    session_id,
                    request.query_params.get("entry", ""),
                    index,
                    "file",
                )
                if source is None:
                    return JSONResponse({"error": "media_missing"}, status_code=404)
                base_mime = source.mime.split(";", 1)[0].strip().lower()
                is_compressible_image = base_mime in {
                    "image/png",
                    "image/bmp",
                    "image/jpeg",
                    "image/webp",
                }
                headers = {
                    "Cache-Control": (
                        "private, max-age=86400, must-revalidate"
                        if is_compressible_image
                        else "private, max-age=31536000, immutable"
                    ),
                    "X-Content-Type-Options": "nosniff",
                    "Content-Disposition": "attachment",
                }
                if source.path is not None:
                    return FileResponse(source.path, media_type=source.mime, headers=headers)
                if is_compressible_image and source.data is not None:
                    etag = f'"{hashlib.sha256(source.data).hexdigest()}"'
                    headers["ETag"] = etag
                    if not request.headers.get("range") and _weak_etag_matches(
                        request.headers.get("if-none-match", ""), etag
                    ):
                        return Response(status_code=304, headers=headers)
                return _ranged_media_response(request, source.data or b"", source.mime, headers)
        if entry is None:
            try:
                owner_row = await remote_row(session_id)
                if owner_row is not None:
                    return await remote_media_response(
                        request, owner_row, request.query_params.get("kind", "")
                    )
            except (RemoteSessionError, MeshRefusal) as exc:
                return remote_failure(exc)
            return JSONResponse({"error": "unknown session"}, status_code=404)
        entry_id = request.query_params.get("entry", "")
        if not entry_id:
            return JSONResponse({"error": "entry id is required"}, status_code=400)
        kind = request.query_params.get("kind", "")
        if kind not in ("image", "video"):
            return JSONResponse({"error": "no such attachment"}, status_code=404)
        try:
            index = int(request.query_params.get("i", "0"))
        except ValueError:
            return JSONResponse({"error": "bad attachment index"}, status_code=400)
        found = await asyncio.to_thread(_attachment_bytes, entry.record, entry_id, index, kind)
        if found is None:
            return JSONResponse({"error": "no such attachment"}, status_code=404)
        data, mime_type = found
        if kind == "image":
            etag = f'"{hashlib.sha256(data).hexdigest()}"'
            headers = {
                "ETag": etag,
                "Cache-Control": "private, max-age=86400, must-revalidate",
            }
            if not request.headers.get("range") and _weak_etag_matches(
                request.headers.get("if-none-match", ""), etag
            ):
                return Response(status_code=304, headers=headers)
        else:
            headers = {"Cache-Control": "public, max-age=31536000, immutable"}
        return _ranged_media_response(request, data, mime_type, headers)

    async def api_session_sound(request: Request) -> Response:
        """One supplement sound's audio bytes, keyed by its attachment digest.

        WHY A DIGEST-KEYED ROUTE AND NOT ANOTHER ``kind``. ``api_session_attachment``
        indexes MESSAGE blocks by ``(entry, kind, i)``; a sound generated for a turn
        is a supplement artifact carried on the beat's own ``sounds[]`` as
        ``{attachment, mime, title, duration_s}``. It has no message block to index,
        so the digest IS its whole address — the same shape the component document
        route uses, and the shape the desktop plane's sound family uses.

        AUTHORISATION IS THREE FACTS, the document route's own shape (memo §2.7):
        the cookie (``gate``), the session existing on disk as a LOCAL USER
        conversation (``_durable_user_session_dir`` — a live generation and an ended
        conversation both qualify, because a played-back answer must still play), and
        the digest being REFERENCED by the ``sounds[]`` of a ``supplement_v1`` row in
        that session's journal (``_journal_references_sound``). The third is what
        makes a digest alone insufficient: a component digest is also an
        ``attachment`` on a supplement row, and it must not reach the audio family.
        Deliberately NOT ``_entry_for_session``: that serves only live generations,
        which would mute every historical turn's sounds.

        ONLY AUDIO IS SERVED (round-1 review B1). The store is shared with
        agent-authored ``text/html`` component blobs, and this route's origin is the
        relay's own — returning one as ``text/html`` would run script with the auth
        cookie. So a non-``audio/*`` sidecar is the same honest 404 as a missing
        sound; the type is never sniffed, rewritten or guessed around. Every answer
        also carries ``nosniff`` and ``same-origin`` (the library route's policy).

        RANGE + CACHE mirror the attachment route: phone Safari will not play a
        sound that arrives as a full-body 200, and the bytes are content-addressed so
        the year-long ``immutable`` cache is safe (the digest changes when the audio
        does). ``Content-Type`` is the sidecar's own ``mime_type``; ``audio/mpeg``
        stands in only when the sidecar states none (``get_bytes``'s
        ``application/octet-stream`` sentinel), never as a guess over a stated type.
        """
        denied = gate(request)
        if denied is not None:
            return _sound_response(denied)
        session_id = str(request.path_params["session_id"])
        digest = request.query_params.get("digest", "")
        from local_operator.supplements.contract import is_digest

        if not is_digest(digest):
            return _sound_response(JSONResponse({"error": "bad digest"}, status_code=400))
        # A peer-hosted conversation (``remote_row``: a local live entry or durable
        # directory always wins): the owner authorises by the same reference rule
        # (``session/media.supplement_digest_media``) and this relay streams it.
        try:
            owner_row = await remote_row(session_id)
        except (RemoteSessionError, MeshRefusal) as exc:
            return _sound_response(_supplement_response(remote_failure(exc)))
        if owner_row is not None:
            return _sound_response(
                await remote_supplement_response(request, owner_row, "sound", digest, 0)
            )

        def load() -> tuple[bytes, str] | None:
            from local_operator.session import compression
            from local_operator.session.attachments import AttachmentStore

            directory = _durable_user_session_dir(session_id)
            if directory is None:
                return None
            try:
                referenced = _journal_references_sound(compression.iter_lines(directory), digest)
            except (OSError, compression.ArchiveError):
                return None
            if not referenced:
                return None
            store = AttachmentStore()
            if store.describe_blob(digest) is None:
                return None
            return store.get_bytes(digest)

        found = await asyncio.to_thread(load)
        if found is None:
            return _sound_response(JSONResponse({"error": "no such sound"}, status_code=404))
        data, mime_type = found
        if mime_type == "application/octet-stream":
            mime_type = "audio/mpeg"
        if not mime_type.startswith("audio/"):
            # NEVER a page: a component's text/html blob must not become
            # executable content at this origin, whatever row references it.
            return _sound_response(JSONResponse({"error": "no such sound"}, status_code=404))
        headers = {"Cache-Control": "public, max-age=31536000, immutable"}
        return _sound_response(_ranged_media_response(request, data, mime_type, headers))

    async def api_session_waveform(request: Request) -> Response:
        """One supplement sound's waveform sidecar, keyed by the same digest.

        The reply is the stored ``<digest>.peaks.json`` payload
        (``{version, bars, peaks}``), read through the core reader the desktop
        library route also uses (``audiogen.recovery.waveform_payload``) so there is
        ONE sidecar decoder and its bounded legacy repair is not re-implemented
        here. ``no-store``: peaks are cheap to re-ask and a surface that renders a
        waveform must never draw yesterday's bars for a re-generated digest.

        The same three facts authorise it as the byte route: the cookie, a durable
        local user conversation, and a ``sounds[]`` entry in one of its
        ``supplement_v1`` rows naming this digest. Waveform data is not secret, but
        the peaks of another conversation's sound are not this session's to serve,
        and one authorisation rule for the whole family is easier to keep true than
        two.

        A missing sidecar is a 404, NEVER a fabricated flat line: the phone draws
        its honest flat scrubber from the absence itself, and a zero envelope the
        audio does not have would be a lie about the sound.
        """
        denied = gate(request)
        if denied is not None:
            return _sound_response(denied)
        session_id = str(request.path_params["session_id"])
        digest = request.query_params.get("digest", "")
        from local_operator.supplements.contract import is_digest

        if not is_digest(digest):
            return _sound_response(
                JSONResponse(
                    {"error": "bad digest"},
                    status_code=400,
                    headers={"Cache-Control": "no-store"},
                )
            )

        def load() -> dict[str, Any] | None:
            from local_operator.audiogen.recovery import waveform_payload
            from local_operator.session import compression
            from local_operator.session.attachments import AttachmentStore

            directory = _durable_user_session_dir(session_id)
            if directory is None:
                return None
            try:
                referenced = _journal_references_sound(compression.iter_lines(directory), digest)
            except (OSError, compression.ArchiveError):
                return None
            if not referenced:
                return None
            return waveform_payload(AttachmentStore(), digest)

        payload = await asyncio.to_thread(load)
        if payload is None:
            return _sound_response(
                JSONResponse(
                    {"error": "no waveform"},
                    status_code=404,
                    headers={"Cache-Control": "no-store"},
                )
            )
        return _sound_response(JSONResponse(payload, headers={"Cache-Control": "no-store"}))

    # -- the supplement read family (memo §2.7; RFC D5) ----------------------------------
    #
    # The response policy and the journal-reference check are shared by the two routes
    # below, so they live beside them rather than inside each handler.

    def _supplement_response(response: Response) -> Response:
        """Stamp the family policy (``_SUPPLEMENT_POLICY``) on ``response``.

        EVERY return of the two routes below goes through this, errors included
        (#2134 R4: a policy attached only to the success path is silently absent
        where it matters). Plain assignment, not ``setdefault``: the 200s set the
        same pair, and one spelling keeps the family uniform.
        """
        for name, value in _SUPPLEMENT_POLICY.items():
            response.headers[name] = value
        return response

    # The two journal-reference readers are module-level in ``session/media.py`` so a
    # mesh owner authorises a remote supplement read by the SAME rule as these routes;
    # their docstrings carry the authorisation reasoning (round-1 review R4, B1).
    from local_operator.session.media import (
        journal_references_component as _journal_references_digest,
    )
    from local_operator.session.media import (
        journal_references_sound as _journal_references_sound,
    )

    def _sound_response(response: Response) -> Response:
        """Stamp the sound family's policy on EVERY answer, refusals included.

        ``nosniff`` and ``same-origin`` are not only success-path facts: an error
        body must not become a sniffing surface either, and a policy attached only
        to the 200 is silently absent exactly where a caller is probing. One
        spelling, the supplement family's own ``_supplement_response`` pattern
        (qa round 1, Q1).
        """
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return response

    async def api_session_supplement_document(request: Request) -> Response:
        """One stored supplement component, assembled to a document, as ``{html}``.

        THE EXECUTING-DOCUMENT FAMILY (file-serving RFC §2 D5). Component blobs are
        agent-written documents that run script in an opaque-origin frame, so they are
        served ONLY from this digest-addressed family -- never by path, never through
        ``/v1/static/*`` -- and the reply is JSON (``{html}``), never ``text/html``:
        nothing here may become a URL a browsing context is navigated to (memo §4.1).
        The digest is the whole address; there is no caller-supplied path anywhere in
        the request. Headers carry ``X-Content-Type-Options: nosniff`` and
        ``Cache-Control: no-store``; the document's own CSP rides inside it as a
        <meta>, because the tunnel forwards a fixed response-header set (memo §2.7).

        AUTHORISATION IS THREE FACTS, the memo's §2.7 (a)-(c): the cookie (``gate``),
        the session existing on disk as a local USER conversation, and the digest
        The digest is the whole address; there is no caller-supplied path anywhere in
        the request. Headers carry ``X-Content-Type-Options: nosniff`` and
        ``Cache-Control: no-store`` -- on EVERY response of the route, refusals
        included (``_supplement_response``) -- and the document's own CSP rides
        inside it as a <meta>, because the tunnel forwards a fixed response-header
        set (memo §2.7).

        AUTHORISATION IS THREE FACTS, the memo's §2.7 (a)-(c): the cookie (``gate``),
        the session existing on disk as a local USER conversation, and the digest
        being REFERENCED by a ``supplement_v1`` row of that session's journal
        (``_journal_references_digest``). The third is what makes the route safe to
        key on a digest alone: a blob no row references is not servable here even
        when the caller holds a digest from somewhere else. It is deliberately
        scoped to supplement rows rather than sync's whole-journal byte grammar --
        the grammar also matches media references on other row types, and those
        must not become servable through this door without the authorisation being
        reconsidered (round-1 review R4). It deliberately does NOT use
        ``_entry_for_session`` -- that serves only live generations, and an ended
        conversation's history must still show its components.
        """
        denied = gate(request)
        if denied is not None:
            return _supplement_response(denied)
        session_id = str(request.path_params["session_id"])
        digest = str(request.path_params["digest"])
        from local_operator.supplements.contract import is_digest as _is_digest

        if _is_digest(digest):
            # A peer-hosted conversation (``remote_row``): the owner checks the
            # supplement-row reference, this relay assembles the document itself
            # (``remote_supplement_document``).
            try:
                owner_row = await remote_row(session_id)
            except (RemoteSessionError, MeshRefusal) as exc:
                return _supplement_response(remote_failure(exc))
            if owner_row is not None:
                return await remote_supplement_document(owner_row, digest)

        def load() -> str | None:
            import base64

            from local_operator.session.attachments import AttachmentStore
            from local_operator.supplements.contract import is_digest
            from local_operator.supplements.document import assemble_stored_component

            if not is_digest(digest):
                return None
            directory = _durable_user_session_dir(session_id)
            if directory is None:
                return None
            # Imported BEFORE the try it is caught in: the except clause names
            # ``compression.ArchiveError``, so an import failure inside the block
            # would make the handler itself raise ``NameError`` (pyright's
            # ``reportPossiblyUnboundVariable`` caught exactly that).
            from local_operator.session import compression

            try:
                # Stream through the codec and keep only the rows that can be
                # the reference being authorised: a whole-file ``read_bytes`` is
                # both unbounded and wrong for an archive (compressed bytes are
                # not JSONL).
                from local_operator.supplements.contract import SUPPLEMENT_CUSTOM_TYPE

                payload = b"\n".join(
                    line.encode("utf-8", "replace")
                    for line in compression.iter_lines(directory)
                    if SUPPLEMENT_CUSTOM_TYPE in line
                )
            except (OSError, compression.ArchiveError):
                return None
            if not _journal_references_digest(payload, digest):
                return None
            resolved = AttachmentStore().get(digest)
            if resolved is None:
                return None
            data_b64, _mime_type = resolved
            try:
                return assemble_stored_component(base64.b64decode(data_b64).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return None

        html = await asyncio.to_thread(load)
        if html is None:
            return _supplement_response(
                JSONResponse({"error": "no such supplement"}, status_code=404)
            )
        return JSONResponse({"html": html}, headers=dict(_SUPPLEMENT_POLICY))

    async def api_session_supplement_file(request: Request) -> Response:
        """One file callout's bytes, addressed by the row's own index (memo §2.7).

        THERE IS NO PATH PARAMETER AND THERE NEVER MAY BE. The only addressable file
        is ``row["files"][i]`` -- the path the row itself recorded, which the
        pre-filter admitted -- so a caller cannot ask for an arbitrary file however
        the query is shaped, and out-of-range indices (``-1``, past the end, a
        non-integer) resolve to nothing.

        Four refusals beyond that, each re-applied here rather than trusted from the
        decision (memo §4.3/S15): the resolved path must stay under the session's cwd
        or ``~`` (a tampered row does not become a read primitive); the §4.3
        sensitive-path denylist is re-applied; the file must be a regular file of at
        most 10 MB; and the ``Content-Type`` comes from a SUFFIX ALLOWLIST --
        text/markdown/CSV/TSV/JSON/image/PDF -- never ``text/html``, ``image/svg+xml``,
        ``application/xhtml+xml`` or any ``+xml``. A ``.txt`` whose body begins
        ``<script>`` therefore renders as text under ``nosniff``: content-type and
        disposition are decided by the allowlist alone, never by the bytes.
        ``Content-Disposition: attachment`` rides every non-image class, and nothing
        navigates a browsing context to this route (S-R6; bytes are rendered in-app).

        An ended session's cwd IS recorded durably (``_durable_identity``: marker,
        frontend checkpoint, wake index), but only as a recollection: a cwd-relative
        path without a live record is joined against it only when the file still
        matches the row's recorded size and mtime (``resolve_supplement_file``'s
        ``fallback_cwd``), else refused rather than resolved against a guess;
        ``~``-relative paths serve in either case. A peer-hosted conversation has no
        local directory and is refused the same way.
        """
        denied = gate(request)
        if denied is not None:
            return _supplement_response(denied)
        session_id = str(request.path_params["session_id"])
        job = str(request.path_params["job"])
        raw_index = request.query_params.get("i", "")
        try:
            index = int(raw_index)
        except ValueError:
            return _supplement_response(JSONResponse({"error": "bad file index"}, status_code=400))
        if index >= 0 and _SUPPLEMENT_JOB.fullmatch(job):
            # A peer-hosted conversation (``remote_row``): the OWNER runs
            # ``resolve_supplement_file`` -- this route's own policy -- with its own
            # live cwd; this relay streams the bytes with Range.
            try:
                owner_row = await remote_row(session_id)
            except (RemoteSessionError, MeshRefusal) as exc:
                return _supplement_response(remote_failure(exc))
            if owner_row is not None:
                return await remote_supplement_response(request, owner_row, "file", job, index)

        def load() -> tuple[bytes, str] | str:
            """``(bytes, mime)``, or a refusal token the route maps to a status.

            The policy itself is ``session/media.resolve_supplement_file`` -- the one
            definition a mesh owner also runs for a remote viewer -- fed this relay's
            LIVE record's cwd (``""`` when the conversation has no runtime here).
            """
            from local_operator.session.media import resolve_supplement_file

            directory = _durable_user_session_dir(session_id)
            if directory is None or not _SUPPLEMENT_JOB.fullmatch(job):
                return "missing"
            entry = _entry_for_session(daemon, session_id)
            resolved = resolve_supplement_file(
                directory,
                job,
                index,
                cwd=entry.record.cwd if entry is not None else "",
                # An ended session has no live record: its durable cwd may join a
                # relative path when the file matches the row's fingerprint.
                fallback_cwd="" if entry is not None else _durable_identity(directory).cwd,
            )
            if isinstance(resolved, str):
                return resolved
            return resolved.data or b"", resolved.mime

        outcome = await asyncio.to_thread(load)
        if outcome == "missing":
            return _supplement_response(JSONResponse({"error": "no such file"}, status_code=404))
        if outcome == "no-cwd":
            return _supplement_response(
                JSONResponse(
                    {"error": "file previews for an ended session need the session running"},
                    status_code=409,
                )
            )
        if outcome == "too-large":
            return _supplement_response(
                JSONResponse({"error": "file is larger than the preview limit"}, status_code=413)
            )
        data, mime = outcome
        headers = dict(_SUPPLEMENT_POLICY)
        if not mime.startswith("image/"):
            headers["Content-Disposition"] = "attachment"
        return Response(content=data, media_type=mime, headers=headers)

    async def api_image_chunk(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        if (
            _entry_for_session(daemon, session_id) is None
            and await asyncio.to_thread(_durable_user_session_dir, session_id) is None
        ):
            return JSONResponse({"error": "session not connected"}, status_code=409)
        if request.headers.get("content-type", "").lower() != "application/octet-stream":
            return JSONResponse({"error": "invalid_image_chunk"}, status_code=415)
        try:
            await uploads.chunk(request, daemon.password or "")
        except OverflowError as exc:
            return JSONResponse({"error": str(exc)}, status_code=413)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        return JSONResponse({"ok": True})

    async def api_image_command(request: Request) -> Response:
        # An old relay must refuse this route, never accept a bare caption.
        denied = gate(request)
        if denied is not None:
            return denied
        return await _command(request, binary=True)

    async def api_command(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        return await _command(request, binary=False)

    async def _command(request: Request, *, binary: bool) -> Response:
        """Shared mutation endpoint: {op, ...} → control frame."""
        session_id = str(request.path_params["session_id"])
        try:
            body = await image_uploads.command_body(request) if binary else await request.json()
        except OverflowError:
            return JSONResponse({"error": "image_command_too_large"}, status_code=413)
        except (ValueError, RecursionError):
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        body = dict(body)
        # THE OPERATOR CAPABILITY IS NOT PART OF THE REMOTE CONTRACT (issue
        # #1310). It is a LOCAL process fact: the relay attaches it itself
        # (``AttachClient._present_authority``) when this process is the one
        # that started the runtime, so a value arriving in an HTTP body can only
        # be a forgery attempt. Dropped rather than refused so a client that
        # sends one learns nothing about the field's shape — and so the
        # endpoint's error surface is unchanged for every ordinary request.
        body.pop("operator_cap", None)
        # Neither HTTP dialect is a general-purpose attachment lookup. Only
        # successful, scoped uploads below can introduce runtime image refs.
        if has_image_refs(body.get("images")) or (not binary and "image_uploads" in body):
            return JSONResponse({"error": "invalid_image_uploads"}, status_code=422)
        if binary:
            if (
                body.get("op") not in ("prompt", "steer")
                or body.pop("session_id", session_id) != session_id
                or not body.keys() <= image_uploads.COMMAND_FIELDS
            ):
                return JSONResponse({"error": "invalid_image_command"}, status_code=422)
        # Remote commands go to the resolved owner before any local continuation
        # admission. In particular an unresolved mesh id can NEVER enter spawn.
        try:
            owner_row = await remote_row(session_id)
            if owner_row is not None:
                if binary:
                    return JSONResponse({"error": "remote_unsupported"}, status_code=409)
                remote_op = body.pop("op", None)
                # Mesh has not negotiated the phone's widget egress contract.
                body.pop("inline_ui", None)
                if not isinstance(remote_op, str) or not remote_op:
                    return JSONResponse({"error": "invalid_op"}, status_code=422)
                denied = _device_refusal(body.get("operator_cert"))
                if denied is not None:
                    return denied
                if body.pop("expand_skills", False):
                    return remote_failure(RemoteSessionError("remote_unsupported", 409))
                # The prompt-wake opt-in is a transport flag between the phone and
                # THIS relay (see the local path below); a remote owner answers
                # from its own admission, never ``waking``, so the flag is dropped
                # here too rather than forwarded to a peer that does not know it
                # (agent review round 2, R2-3).
                body.pop("accept_waking", None)
                try:
                    answer = await admit_remote_command(relay_root, owner_row, remote_op, body)
                except ValueError:
                    return JSONResponse({"error": "invalid_command"}, status_code=422)
                except Exception as exc:
                    return remote_failure(exc, command=True)
                return JSONResponse(answer)
        except (RemoteSessionError, MeshRefusal) as exc:
            return remote_failure(exc, command=True)
        _hdr_tok = _COMMAND_HTTP_HEADERS.set(request.headers)
        try:
            return await _local_command(session_id, body, request if binary else None)
        finally:
            _COMMAND_HTTP_HEADERS.reset(_hdr_tok)

    async def _resolve_photo(
        upload: Request | None,
        session_id: str,
        entry: SessionEntry | None,
        op: str,
        body: dict[str, Any],
        expand_skills: bool,
    ) -> image_uploads.ResolvedUpload | None:
        """Substitute scoped refs only after the local admission gates pass."""
        if upload is None:
            return None
        if op == "steer" and entry is None:
            raise KeyError(session_id)
        from local_operator.mobile.types import validate_control_frame

        resolved = await uploads.resolve(
            upload,
            daemon.password or "",
            {"op": op, "expand_skills": expand_skills, **body},
        )
        body["images"] = resolved.images
        body.pop("image_uploads")
        # Bind the digest frame to the HTTP route, never a body field or the
        # mutable record returned by discovery. Keep it out of the upload hash.
        body["session_id"] = session_id
        validate_control_frame({"op": op, **body})
        return resolved

    async def _preflight_photo(
        session_id: str, op: str, body: dict[str, Any]
    ) -> SessionEntry | None:
        """Fit the digest frame against the owner still live after skill expansion."""
        from local_operator.mobile.attach_client import fit_request_frame

        entry = _entry_for_session(daemon, session_id)
        if entry is None or (op == "prompt" and session_id in daemon.start_receipts().starting):
            if op == "steer":
                raise KeyError(session_id)
            # The winner is unknown until engage. At minimum, the mandatory
            # fields of the cold errand must fit the socket.
            frame = {
                "op": op,
                "req": 1,
                "session_id": session_id,
                "command_id": body["command_id"],
                "text": body["text"],
                "images": body["images"],
            }
        else:
            if entry.writer is None:
                raise KeyError(session_id)
            frame = {"op": op, "req": entry._req_seq + 1, **body}
            if op == "prompt":
                frame["wait_for_turn"] = False
            _prepare_continuation_frame(entry.record, frame)
        await fit_request_frame(frame)
        return entry

    async def _answer_cold(
        session_id: str, op: str, body: dict[str, Any], dropped: str
    ) -> Response:
        """Engage a stopped session and deliver one queued-ask answer to it.

        ``_local_command``'s cold arm, called inside its ``try`` so every raise below
        keeps the status it always had. ``dropped`` is ``_weigh_signature``'s token.
        """
        if not daemon.dial_registrants:
            raise RuntimeError("observer daemon cannot wake sessions")
        from local_operator.mobile.attach_client import engage_session_client
        from local_operator.paths import config_dir
        from local_operator.session.runtime.launch import AskErrand

        ask_id = str(body.get("ask_id") or "")
        # The body's ``by`` is NOT forwarded: anyone holding the portal
        # cookie writes this body, and the runtime stamps the surface
        # itself (``asks/surfaces``). This client never opts into the
        # operator proof either, so a portal answer is recorded, never
        # read as a local operator's consent.
        by = ""
        answers = {
            str(key): [str(item) for item in (value or [])]
            for key, value in (body.get("answers") or {}).items()
        }
        # Already shape-checked by ``validate_control_frame`` above; the
        # client re-checks the owner's capability and REFUSES (a 422 via
        # ``_engage_and_publish``'s error path) rather than stripping.
        images = list(body.get("images") or [])

        async def _deliver_answer() -> str:
            # BUDGET, because the surface has to live with it: this call
            # is an ENGAGE plus a DIAL plus an ACK in one, so its worst
            # case composes ``DEFAULT_DEADLINE_S`` (30 s, the engage) with
            # ``ACK_TIMEOUT_S`` (15 s, the op) — measured end to end on
            # this fleet at ~30 s, not the 1-3 s a warm prompt pays. A
            # phone's in-flight state must be sized for that window;
            # nothing here may shorten it by dropping the engage, because
            # a refusal that arrives without a runtime is the bug this
            # arm exists to fix.
            # ``remote``: a portal answer is a relayed answer, so the
            # runtime records it as ``remote`` (``asks.surfaces``), the
            # label the live daemon route already gets — not consent.
            client, _ = await engage_session_client(
                config_dir(),
                session_id,
                AskErrand(ask_id=ask_id),
                locality="remote",
                # ADR 0009: the cold answer is the phone's input.
                origin="mobile",
            )
            try:
                if op == "ask_respond":
                    if images:
                        return await client.ask_respond(ask_id, answers, by=by, images=images)
                    return await client.ask_respond(ask_id, answers, by=by)
                if op == "ask_revise":
                    return await client.ask_revise(ask_id, answers, by=by)
                if op == "ask_decline":
                    return await client.ask_decline(ask_id, by=by)
                dismiss_reason = str(body.get("reason") or "")
                if dismiss_reason:
                    return await client.ask_dismiss(ask_id, by=by, reason=dismiss_reason)
                return await client.ask_dismiss(ask_id, by=by)
            finally:
                client.close()

        detail = await _engage_and_publish(
            daemon, session_id, _deliver_answer, keep_claim_on_failure=True
        )
        # Never counted here, signed or not. A phone that signs asked for a challenge,
        # which left this conversation running, so a signature arriving at a stopped
        # one outlived the runtime (and the connection) its challenge was bound to.
        stamped = {"surface": getattr(detail, "surface", None)}
        signed = "operator_sig" in body
        why = dropped or (answer_proof.CHALLENGE_MISSING if signed else answer_proof.UNSIGNED)
        return JSONResponse({"ok": True, "detail": detail, **_ask_proof_reply(op, stamped, why)})

    async def _local_command(
        session_id: str, body: dict[str, Any], upload: Request | None
    ) -> Response:
        # ...AND THE SIGNATURE FIELDS ARE ADMITTED (stage D, revision 2 §2.4,
        # §4.2). This is the NARROWING the earlier revision's comment marked as
        # its own reversal point, and the direction is the whole design: the
        # phone cannot be a signer while the relay refuses to carry its
        # signature. `operator_cap` above stays dropped forever — it is
        # MACHINE-HELD proof material, the relay mints its own when it is the
        # spawner, and a value arriving in an HTTP body can only be a forgery.
        #
        # The three admitted fields are a different class:
        #
        # * `operator_sig` is an ES256 signature over a challenge THIS runtime
        #   minted for THIS connection, action and request id; a local attacker
        #   who replays one gains nothing, because the challenge is single-used
        #   and popped before verification (`server._operator_signature_verdict`)
        #   — the second presentation finds no challenge at all;
        # * `operator_cert` is a PUBLIC statement the operator signed; presenting
        #   it proves nothing without the device's private half, which never
        #   leaves the phone;
        # * `operator_key_id` only routes which key to try.
        #
        # None of the three can be MINTED here, which is the property that keeps
        # the relay a courier: it holds the portal password and nothing else that
        # can produce a signature. `operator_handshake` is deliberately NOT in
        # this list and never arrives from a caller — the relay computes its own
        # in `request()` and overwrites whatever a body carried, so a forged one
        # is not refused, it is replaced.
        op = body.pop("op", None)
        if not isinstance(op, str) or not op:
            return JSONResponse({"error": "op must be a non-empty string"}, status_code=422)
        # THE ``$skill`` FLAG IS THE RELAY'S OWN (SKM-D1). It is popped BEFORE
        # the frame is validated or forwarded, so the runtime never sees a key
        # it does not know and a future runtime cannot reinterpret it. Only a
        # literal ``true`` expands: a phone that sends a string or a 1 gets the
        # additive-input treatment (ignore what you do not understand), which is
        # the same behaviour an older relay gives the whole flag.
        expand_skills = body.pop("expand_skills", False) is True
        # THE PROMPT-WAKE OPT-IN IS THE RELAY'S OWN TOO (capability
        # ``prompt_wake``), popped here for the same reason. A literal ``true``
        # says "I keep my retry copy until the stream shows this message or
        # ``ended``", which is the only condition under which a cold prompt may
        # be answered ``waking`` before the runtime admits it (see
        # ``_prompt_wake``). Anything else is the legacy client.
        accept_waking = body.pop("accept_waking", False) is True
        denied, dropped_proof = _weigh_signature(op, body)
        if denied is not None:
            return denied
        # The receipt's additive ``skills`` block, filled only when expansion ran.
        expansion_note: dict[str, list[str]] | None = None
        # The channel that carried a live continuation (see ``_deliver_continuation``).
        delivered_as = op

        def receipt(detail: Any) -> dict[str, Any]:
            """This route's ack, carrying the ``skills`` block when one ran.

            ADDITIVE, and present whenever the flag was honoured — even with
            both lists empty. That is how the phone tells "the relay expanded
            this and nothing matched" (send the literal text, say nothing) from
            "this relay predates the flag" (it will never expand anything),
            which the capability key alone cannot answer for one request.

            ``detail`` IS FORWARDED AS THE RUNTIME SENT IT, which is why it is
            typed ``Any`` rather than ``str``. The live ack's value is read off
            ``daemon.request``'s reply — this device's own runtime, not a peer —
            and the route put ``reply.get("detail", "")`` straight into the body
            before the flag existed. A ``str()`` on the way in would both render
            a mesh-shaped field (counted as a surface by
            ``tests/unit/network/test_reason_surfaces.py``) and change the wire
            type of a non-string detail for no reader's benefit.
            """
            answer: dict[str, Any] = {"ok": True, "detail": detail}
            if expansion_note is not None:
                answer["skills"] = expansion_note
            return answer

        try:
            from local_operator.mobile.types import (
                ContinuationCommand,
                validate_control_frame,
            )

            entry = _entry_for_session(daemon, session_id)
            if (
                op == "prompt"
                and entry is None
                and await asyncio.to_thread(_durable_user_session_dir, session_id) is None
            ):
                raise KeyError(session_id)
            if upload is None:
                validate_control_frame({"op": op, "session_id": session_id, **body})
            if op not in (
                "child_status",
                "interrupt",
                "cancel",
                "cancel_job",
                "child_pause",
                "child_recall",
                "supplement_cancel",
            ):
                from local_operator.guard.session_scope import is_session_sealed

                if await asyncio.to_thread(is_session_sealed, relay_root, session_id):
                    return JSONResponse(
                        {
                            "error": (
                                "This Guard work session is finished and read-only. "
                                "Start a new session to continue."
                            ),
                            "code": "session_guard_sealed",
                        },
                        status_code=409,
                    )
            resolved = await _resolve_photo(upload, session_id, entry, op, body, expand_skills)
            if op in CHILD_OPS:
                # THE OPERATOR→SUBAGENT FAMILY rides this route as its OWN ops
                # (docs/SUBAGENT_COMPOSER.md §3.7), never as a ``job_id`` on
                # ``prompt|steer``: the prompt branches below (cold wake, skill
                # expansion, busy reconciliation) must not fire for a child,
                # and an old runtime answers ``unknown op`` rather than
                # silently steering the root. LINEAGE: the runtime's registry
                # is the authority (``foreign_job``/``unknown_job``), but a job
                # the relay can already place under ANOTHER session's roster is
                # refused here, before a frame is spent on the wrong runtime.
                foreign = _child_job_owner(daemon, str(body.get("job_id") or ""))
                if foreign is not None and foreign != session_id:
                    return JSONResponse(
                        {
                            "error": "that subagent belongs to another session",
                            "code": "foreign_job",
                        },
                        status_code=404,
                    )
                if entry is None:
                    raise KeyError(session_id)
                reply = await daemon.request(entry.record.pid, op, **body)
                if op == "child_status":
                    return JSONResponse({"ok": True, "status": reply.get("data")})
                answer = receipt(reply.get("detail", ""))
                # The ack's additive fields are the contract's (§3.3):
                # ``job_id`` is canonical AFTER the call, ``outcome`` says
                # injected|queued|resumed, ``resumed_from`` the old id.
                for key in ("job_id", "outcome", "resumed_from", "model_label", "effort"):
                    if key in reply:
                        answer[key] = reply[key]
                return JSONResponse(answer)
            # HTTP is a reconnectable producer boundary, so prompt/steer identity
            # is mandatory even though protocol-v2 loopback clients remain valid.
            if op in ("prompt", "steer"):
                ContinuationCommand.from_json(
                    {**body, "session_id": session_id, "images": body.get("images", [])}
                )
            # EXPANSION SITS EXACTLY HERE: after the frame is known to be a
            # well-formed prompt (so a malformed one costs no filesystem walk)
            # and before EITHER delivery path reads ``body["text"]``. The live
            # path forwards ``**body`` and the cold path builds its
            # ``ContinuationCommand`` from the same dict, so one assignment
            # covers both and neither can send the unexpanded text.
            #
            # A COLD STEER IS EXCLUDED because its destination does not exist:
            # with no entry the route below raises the 409, so expanding first
            # spent a discovery walk plus one read per body on a request that
            # was already a refusal (agent review round 1, R-MINOR-4). A cold
            # PROMPT is the opposite — the wake path builds its command from
            # this same dict — so it must still expand.
            cold_steer = op == "steer" and entry is None
            if expand_skills and op in ("prompt", "steer") and not cold_steer:
                text = body.get("text")
                if isinstance(text, str):
                    from local_operator.skills.invoke import SkillPayloadTooLarge

                    try:
                        expansion = await asyncio.to_thread(
                            _expand_session_skills, daemon, session_id, text
                        )
                    except SkillPayloadTooLarge as exc:
                        return JSONResponse(
                            {
                                "error": str(exc),
                                "code": "skills_too_large",
                            },
                            status_code=422,
                        )
                    body["text"] = expansion.text
                    expansion_note = {
                        "attached": list(expansion.attached),
                        "skipped": [skipped.name for skipped in expansion.skipped],
                    }
            if resolved is not None:
                entry = await _preflight_photo(session_id, op, body)
            # ONE import for BOTH engage branches below: the prompt wake and the
            # queued-ask cold answer each need the resolved root, and two
            # function-local imports of the same name in one scope is an F811.

            answer: Any = None
            detail: Any = None
            outcome: Any = None
            _cold_r, answer, detail, outcome = await _local_command_cold_paths(
                accept_waking=accept_waking,
                answer=answer,
                body=body,
                detail=detail,
                dropped_proof=dropped_proof,
                entry=entry,
                op=op,
                outcome=outcome,
                resolved=resolved,
                session_id=session_id,
                receipt=receipt,
            )
            if _cold_r is not None:
                return _cold_r
            if op in ("location_provide", "location_cancel"):
                return await _forward_location_command(
                    daemon=daemon,
                    entry=entry,
                    body=body,
                    headers=_COMMAND_HTTP_HEADERS.get(),
                )
            if entry is None:
                raise KeyError(session_id)
            if resolved is not None:
                await uploads.publish(resolved)
            reply, delivered_as = await _deliver_continuation(daemon, entry, op, body)
        except KeyError:
            return JSONResponse({"error": "session not connected"}, status_code=409)
        except TimeoutError:
            return JSONResponse({"error": "session did not answer"}, status_code=504)
        except (ConnectionError, OSError) as exc:
            # Child construction and daemon/socket failures are transport
            # failures. The web composer maps every non-2xx continuation reply
            # to its stable retry message while retaining the original command.
            return JSONResponse({"error": str(exc)[:200]}, status_code=502)
        except ValueError as exc:
            # THE TYPED CODE TRAVELS WITH THE COPY (UX round 6, U6 = design round 6,
            # D5's mechanism). The phone is a REMOTE surface whose next step depends
            # on WHICH refusal this is — "operator authority is not installed on that
            # machine" is a different instruction from "that machine refused your
            # signature" — and it was left matching substrings of English that this
            # branch had already rewritten twice. `error` keeps the copy verbatim for
            # every client that exists today; `code` is additive and carries the
            # category alone, which is the same rule the module boundary states for
            # frames: an enumerated token, never prose this side composed.
            error_body: dict[str, Any] = {"error": str(exc)}
            code = getattr(exc, "code", "")
            if isinstance(code, str) and code:
                error_body["code"] = code
            # The child-op family's one extra fact (§3.3): a settled child's
            # refusal says whether a ``resume: true`` resend would land.
            if code in ("child_not_live",) and hasattr(exc, "resumable"):
                error_body["resumable"] = bool(getattr(exc, "resumable", False))
            status = 404 if code in ("unknown_job", "foreign_job") else 422
            if code == "child_not_live":
                status = 409
            return JSONResponse(error_body, status_code=status)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        if op == "slash_result" and reply.get("op") == "result":
            # A ROUTED command (``slash_result``) answers with a typed outcome, not
            # an ack, so ``detail`` was always "" and the phone could not say what a
            # command DID. The text is read from the outcome here, the one place
            # that knows this is a phone-shaped answer, rather than asking each
            # command to grow a second wording.
            outcome = reply.get("data")
            detail, tone, refused = _slash_receipt(outcome, str(body.get("command", "")))
            if isinstance(outcome, dict) and outcome.get("kind") == "error":
                # An error outcome is a refusal, so it travels as one (422 + the
                # runtime's own sentence) instead of a 200 the composer would paint
                # as a success. Built here rather than raised: this line sits past
                # the ``try`` that maps exceptions to responses. THE TYPED CODE
                # TRAVELS TOO, like every other 422 on this route (review round 1,
                # R1-3): the outcome carries its category in ``data.code``
                # (``loop_busy``, ``loop_invalid``), and a client that keys on the
                # category rather than the sentence must not be told less here than
                # anywhere else on the same route.
                outcome_data = outcome.get("data") if isinstance(outcome, dict) else None
                code = outcome_data.get("code") if isinstance(outcome_data, dict) else None
                body_out: dict[str, Any] = {"error": detail}
                if isinstance(code, str) and code:
                    body_out["code"] = code
                return JSONResponse(body_out, status_code=422)
            # ``tone`` is the container and ``refused`` keeps the reader's draft;
            # both are additive fields, so a client built before them reads
            # ``detail`` exactly as it always did.
            return JSONResponse({"ok": True, "detail": detail, "tone": tone, "refused": refused})
        answer = receipt(reply.get("detail", ""))
        answer.update(_ask_proof_reply(op, reply, dropped_proof))
        if op in ("prompt", "steer") and answer.get("detail") != "already admitted":
            # ADDITIVE: which channel carried a continuation, so the phone can say
            # "steered into the running turn" rather than imply a new turn. Absent
            # on every other op and on the cold-wake arm above (that delivery
            # happens inside a freshly engaged client this route does not see).
            # Absent on an "already admitted" retry too (review round 1, NIT-1):
            # that reply names THIS request's op, not the channel the original
            # attempt landed on (a steered first try replayed as a prompt would
            # read "prompt"), and the owner does not record which it was.
            answer["delivered_as"] = delivered_as
        return JSONResponse(answer)

    async def _wake_to_sign(session_id: str, ask_id: str) -> Response | None:
        """Wake a stopped LOCAL conversation for one answerable ask; ``None`` once up.

        EVERY CHECK COMES BEFORE THE WAKE, because a boot is the cost being guarded:
        an observer daemon, another device's conversation, one with no transcript, and
        an ask that would not take an answer all refuse without starting anything.
        ``approve`` and ``loosen`` never come here; what they act on is a live card or
        a live gate, which a stopped conversation does not have.

        A failed wake costs only the signature. The phone sends the answer unsigned,
        and the cold arm of the command route delivers it exactly as before.
        """
        # A conversation with a local transcript is this device's (``remote_row``'s rule).
        local = await asyncio.to_thread(_durable_user_session_dir, session_id)
        if not daemon.dial_registrants or local is None:
            return JSONResponse({"error": "session not connected"}, status_code=409)
        refusal = await asyncio.to_thread(_stopped_ask_refusal, session_id, ask_id)
        if refusal:
            return JSONResponse({"error": refusal, "code": "ask_not_answerable"}, status_code=409)
        try:
            await daemon.wake_for_ask_answer(session_id, ask_id)
        except Exception as exc:  # noqa: BLE001 — every cause has one remedy, sent unsigned
            logger.warning("phone ask signature: could not wake %s: %r", session_id, exc)
            return JSONResponse(
                {
                    "error": "this conversation could not be woken to sign the answer",
                    "code": answer_proof.SESSION_NOT_RUNNING,
                    # A boot that is late or a connection that dropped may work next
                    # time (``TimeoutError`` is an ``OSError``); a refusal will not.
                    "retryable": isinstance(exc, OSError),
                },
                status_code=503,
            )
        return None

    async def api_operator_challenge(request: Request) -> Response:
        """Mint a per-action operator challenge for THIS session's live connection.

        THE PHONE'S HALF OF THE SIGNING FLOW (stage D, revision 2 §2.3). The phone
        cannot ask the runtime directly — the runtime's control socket is loopback
        and speaks the record key, which lives on this machine — so it asks us and
        we relay one ordinary frame. Ordinary is the load-bearing word: the op
        grants nothing by itself, so it rides the record key like any other control
        request and needs no authority of its own. The SIGNATURE the phone then
        produces is what carries authority, and only the runtime can judge it.

        THE CHALLENGE MUST BE MINTED ON THE CONNECTION THE FRAME WILL ARRIVE ON,
        and that is why this goes through ``daemon.request`` rather than opening
        anything of its own: the runtime binds a challenge to
        ``(connection, session_id, action, request_id)``, and ``request()`` writes
        on the relay's single persistent connection per session. A challenge minted
        anywhere else would be refused — correctly.

        Only the CHALLENGE travels back. It is not a credential (it is worth
        exactly one signature, which only the paired phone can make), and holding
        one lets nobody sign: the private half never leaves the device.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be an object"}, status_code=400)

        # THE AUTHORITY FIELDS ARE STRIPPED FROM THIS BODY, and only here. This
        # endpoint's whole output is a challenge, so a body carrying proof or
        # signature material is a caller confusing two endpoints — and relaying
        # it would send a half-finished frame through the ordinary path, where an
        # accidental `operator_cap` could be replayed where it means something.
        # The real command arrives on the command endpoint, which is the one that
        # was deliberately narrowed to admit signatures.
        for field in ("operator_cap", "operator_sig", "operator_key_id", "operator_cert"):
            body.pop(field, None)
        action = body.pop("action", None)
        # ``answer`` (an ask answer, ``request_id`` = the ask id) is minted under its
        # own action so the signature it leads to can never approve a tool call.
        if action not in ("loosen", "approve", answer_proof.CHALLENGE_ACTION, "location"):
            return JSONResponse(
                {"error": "action must be 'loosen', 'approve', 'answer' or 'location'"},
                status_code=422,
            )
        request_id = body.pop("request_id", "")
        if not isinstance(request_id, str):
            return JSONResponse({"error": "request_id must be a string"}, status_code=422)
        session_id = str(body.pop("session_id", "") or request.path_params.get("session_id", ""))
        if action == answer_proof.CHALLENGE_ACTION and not _session_is_live(daemon, session_id):
            refused = await _wake_to_sign(session_id, request_id)
            if refused is not None:
                return refused
        entry = _entry_for_session(daemon, session_id)
        if entry is None:
            return JSONResponse({"error": "session not connected"}, status_code=409)
        try:
            # Minted only now, so the challenge's lifetime starts after any wake.
            reply = await daemon.request(
                entry.record.pid, "operator_challenge", action=action, request_id=request_id
            )
        except KeyError:
            return JSONResponse({"error": "session not connected"}, status_code=409)
        except TimeoutError:
            return JSONResponse({"error": "session did not answer"}, status_code=504)
        except (ConnectionError, OSError) as exc:
            return JSONResponse({"error": str(exc)[:200]}, status_code=502)
        except (ValueError, RuntimeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        challenge = reply.get("challenge")
        if not isinstance(challenge, str) or not challenge:
            return JSONResponse({"error": "the session sent no challenge"}, status_code=502)
        return JSONResponse(
            {
                "challenge": challenge,
                "expires_s": int(reply.get("expires_s") or 0),
                "session_id": entry.record.session_id,
                "action": action,
                "request_id": request_id,
            }
        )

    async def api_pair(request: Request) -> Response:
        """Claim a pairing code with a device's public key (stage D).

        A COURIER'S ENDPOINT, and the security argument is what it CANNOT do. It
        checks the code ``lop pair`` minted, records the device's public point,
        and answers — it holds no operator key, cannot obtain a signature, and
        therefore cannot make a device a signer. The certificate that does that
        is produced on the machine by the operator's own gesture and is written by
        ``lop pair``, not by anything reachable from here. A local attacker driving
        this endpoint with the portal password (matrix cell N2) can at most leave a
        pending request the operator must still refuse.

        The PRIVATE HALF IS NEVER SENT HERE, and the shape of the body is what
        enforces it: there is no field for it. The phone generates its key in
        WebCrypto with ``extractable: false``, so it could not export one even if
        this endpoint asked.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be an object"}, status_code=400)

        from local_operator.operator import devices
        from local_operator.paths import config_dir

        root = config_dir()
        code = str(body.get("code") or "").strip()
        live_code = devices.read_pairing(root)
        if live_code is None:
            # NO LIVE CODE and A WRONG CODE are answered identically on purpose:
            # the distinction would tell a guesser whether a pairing window is
            # open on this machine, which is the one fact they need to time an
            # attempt.
            return JSONResponse({"error": "that pairing code is not valid"}, status_code=403)
        if not secrets.compare_digest(code, live_code):
            return JSONResponse({"error": "that pairing code is not valid"}, status_code=403)

        spki = devices.decode_spki(body.get("spki"))
        if spki is None:
            return JSONResponse(
                {"error": "spki must be an uncompressed P-256 public point, base64url"},
                status_code=422,
            )
        device_id = devices.new_device_id(spki)
        if devices.is_revoked(root, device_id):
            # A revoked device must not be able to re-pair on a fresh code and
            # quietly become a signer again. The renaming attack is closed by the
            # id being DERIVED from the key rather than chosen.
            #
            # `is_revoked`, not `is_revoked_here` (UX round 6, U5): the anchor is
            # the authoritative list, and an operator who revokes by editing it —
            # which is the documented way to revoke a device whose certificate
            # this machine still holds — left the local record silent. Measured
            # before the fix: that device re-paired on a fresh code with HTTP 200.
            # The typed ``code`` (round-1 R5) is what the PWA keys its re-key on: it
            # deletes the device key and certificate, so it must never fire on prose.
            # ``error`` keeps its exact sentence for builds that match it.
            return JSONResponse(
                {"error": "this device has been revoked", "code": "pair_device_revoked"},
                status_code=403,
            )
        name = str(body.get("name") or "")[:64]
        devices.write_pending(
            root,
            device_id=device_id,
            name=name,
            spki=devices.encode_spki(spki),
            code=live_code,
        )
        return JSONResponse({"ok": True, "device_id": device_id})

    async def api_pair_request(request: Request) -> Response:
        """File a typed phone pairing request; never decide or apply one.

        The imported filer reaches only ``approvals.create_request``. There is no
        approve, deny, signer, or apply route here: the person on the desktop
        decides through the typed engine (the six-digit code, or -- on an
        edge-attested request only -- "Codes match" after comparing both screens),
        and ``pair_op.require_acked`` stays the decision guard either way.

        THE ROUTE IS EVIDENCE NOW (pairing design v2 §1): the gateway forwards the
        Radient edge's verified assertion under ``x-lop-radient-assertion`` for this
        one path, and ``pair_requests.attested_route`` re-verifies it against the raw
        body bytes. Anything that does not verify files as the custom route.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        raw = await request.body()
        try:
            body = json.loads(raw or b"null")
        except ValueError:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        from local_operator.mobile import pair_requests
        from local_operator.paths import config_dir

        route = None
        if "np" in body:
            route = await pair_requests.attested_route(
                request.headers.get(pair_requests.ASSERTION_HEADER),
                host=request.headers.get("host", ""),
                body=raw,
            )
        try:
            record = await pair_requests.file_request(body, config_dir(), route=route)
        except MeshRefusal as exc:
            status = 422
            if exc.code == "pair_filing_rate_limited":
                status = 429
            elif exc.code == "pair_request_pending":
                status = 409
            payload: dict[str, Any] = {"error": str(exc), "code": exc.code}
            payload.update(getattr(exc, "extras", {}) or {})
            return JSONResponse(payload, status_code=status)
        return JSONResponse(record, status_code=201 if "approval_id" in record else 200)

    async def api_pair_availability(request: Request) -> Response:
        """Whether this computer can take a phone pairing request at all (design v2 §2.2).

        Registered BEFORE ``/api/pair/{device_id}`` so ``availability`` is never read
        as a device id. A pre-C2 daemon 404s here, which the phone reads as "do not
        offer pairing" -- so no claim is ever made against a computer that has no
        operator authority to issue a certificate with.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.mobile import pair_requests

        return JSONResponse(pair_requests.availability())

    async def api_pair_request_status(request: Request) -> Response:
        """The phone's poll of ONE filed request: ``{state, reason, mode, ...}``.

        Keyed by the phone-chosen ``request_id`` it already holds; the answer names
        nothing the filer did not send or cannot already derive, and decides
        nothing.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.mobile import pair_requests
        from local_operator.paths import config_dir

        answer = pair_requests.request_status(str(request.path_params["request_id"]), config_dir())
        if answer is None:
            return JSONResponse(
                {"error": "no pairing request with that id", "code": "unknown_request"},
                status_code=404,
            )
        return JSONResponse(answer)

    async def api_pair_request_withdraw(request: Request) -> Response:
        """The phone's Cancel (U6): a key-signed, idempotent withdraw of its OWN request."""
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        from local_operator.mobile import pair_requests
        from local_operator.paths import config_dir

        try:
            answer = pair_requests.withdraw_request(
                str(request.path_params["request_id"]), body, config_dir()
            )
        except MeshRefusal as exc:
            status = {
                "unknown_request": 404,
                "pair_withdraw_forbidden": 403,
                "approval_in_progress": 409,
            }.get(exc.code, 422)
            return JSONResponse({"error": str(exc), "code": exc.code}, status_code=status)
        return JSONResponse(answer)

    async def api_pair_status(request: Request) -> Response:
        """Whether the operator has approved a claimed code yet.

        The phone polls this. It never returns private material — a certificate is
        a public statement — and it is the only way the device learns the string
        it has to present, since the certificate is minted on the machine rather
        than by anything the phone can reach.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.operator import devices
        from local_operator.paths import config_dir

        device_id = str(request.path_params["device_id"])
        try:
            stored = devices.read_device(config_dir(), device_id)
        except ValueError:
            return JSONResponse({"error": "bad device id"}, status_code=422)
        if stored is None:
            return JSONResponse({"paired": False, "device_id": device_id})
        # WHETHER THE MACHINE CAN HONOUR A SIGNATURE AT ALL (UX round 6, U2).
        # The phone's success box promised authority it may not have: between
        # `lop operator init` (which stages the anchor) and `lop operator install`
        # (the privileged step that lands it) a correctly paired device signs and
        # the runtime refuses every one of them, because there is no key to verify
        # against. The portal cannot read the machine's filesystem, so the machine
        # has to say — and it is the same predicate the runtime and the pairing
        # receipt use, so the three surfaces cannot disagree.
        from local_operator.operator import operator_authority_unusable
        from local_operator.operator.trust import load_anchor

        # THE KEY THE CERTIFICATE IS CHECKED AGAINST (B2), so the phone can verify
        # its own certificate instead of trusting this answer. Public material: the
        # installed anchor's point, the same read `_installed_key_id` makes. Sent
        # only when the installed anchor IS the key that signed this certificate —
        # a superseded anchor's point would verify nothing and look like a forgery.
        loaded = load_anchor()
        anchor = loaded.anchor if loaded.usable else None
        operator_spki = (
            devices.encode_spki(anchor.spki)
            if anchor is not None and anchor.key_id == stored.operator_key_id
            else ""
        )
        return JSONResponse(
            {
                "paired": True,
                "device_id": stored.device_id,
                "certificate": stored.certificate,
                "operator_key_id": stored.operator_key_id,
                "operator_spki": operator_spki,
                "scope": list(stored.scope),
                "exp": stored.not_after,
                "name": stored.name,
                "authority_ready": not operator_authority_unusable(),
            }
        )

    async def api_asks(request: Request) -> Response:
        """Every open/recent queued ask, across conversations (design §4).

        The relay half of ``GET /v1/desktop/asks``, and index-backed for the
        same reason: an ask outlives the runtime that queued it, so this answer
        must not need one — it is one directory scan of the derived index, with
        no session opened and no owner dialled.

        ``asks_truncated`` is always a boolean: ``true`` when the index scan was
        partial (directory unlistable or an entry unreadable), so clients that
        reconcile ``ask:`` banners against this list never read a failed or
        partial scan as proof that the missing asks closed.

        Each row also carries ``ask_proof`` (``_ask_proof_here()``), the same
        forecast a stopped projection publishes, computed ONCE per request from
        this computer's current operator anchor. Index-backed like the rest of
        the route: computing it dials or wakes no runtime and mints no
        ``operator_challenge``. It is still only a forecast — the answer
        reply's ``answer_proof`` is what happened. Older daemons omit it, which
        clients read as unknown, never as ``counts: true``.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.asks.store import index_asks
        from local_operator.asks.visibility import lapsed_visible_ms
        from local_operator.paths import config_dir

        # ``asks.lapsed_visible_for`` (decision D8), read HERE on the loop with
        # a fresh poll — the boundary the phone reads, and the one thread a
        # poll's listener fan-out may run on — then handed into the off-loop
        # index walk as a plain int.
        window = lapsed_visible_ms(config_dir(), poll_now=True)

        def _load_asks() -> tuple[list[dict[str, Any]], bool]:
            # ``unreadable`` opts into scan-error visibility: without it
            # ``index_asks`` swallows directory/entry failures and answers with
            # a partial list, which a reconciler would read as "every ask missing
            # here closed". Keep the rows that DID read (for the Asks UI) and
            # flag ``asks_truncated`` so reconcilers fail closed. A missing
            # ``asks/`` directory is still an ordinary complete empty scan.
            unreadable: set[str] = set()
            try:
                loaded = index_asks(config_dir(), lapsed_visible_ms=window, unreadable=unreadable)
            except OSError as exc:
                logger.warning("mobile /api/asks could not list the ask index: %s", exc)
                return [], True
            durable_cache: dict[str, bool] = {}
            for row in loaded:
                sid = str(row.get("session_id") or "")
                if sid not in durable_cache:
                    durable_cache[sid] = _durable_user_session_dir(sid) is not None
                row["durable"] = durable_cache[sid]
            return loaded, bool(unreadable)

        rows, asks_truncated = await asyncio.to_thread(_load_asks)
        # PER-ROW LIVENESS (design round 1, D1/D4 = UX U1/U3/U4). Read on the
        # loop from this process's dial table after the off-loop index/durability pass.
        # ``ask_proof`` is this computer's own anchor forecast for cross-session
        # ask sheets (which hold no session projection to read it from). Read it
        # ONCE per request — never per row, never by dialling/waking a runtime —
        # and hand each row its own dict so no caller can mutate a sibling's block.
        proof = _ask_proof_here()
        for row in rows:
            session_id = str(row.get("session_id") or "")
            row["runtime_live"] = _session_is_live(daemon, session_id)
            row["ask_proof"] = dict(proof)
        return _etag_json_response(request, {"asks": rows, "asks_truncated": asks_truncated})

    async def api_notifications(request: Request) -> Response:
        """``GET /api/notifications``: the inbox reel, the desktop route's answer.

        A THIN ADAPTER over ``notifications.items.list_page`` -- the same call the
        desktop route makes -- so the phone and the app cannot describe one store
        two ways: the paging cursor, the conservative ``through_seq`` boundary,
        the ``observed`` id/revision tokens a bulk write must echo, and the
        ``waiting_count``/``waiting_unread_count`` split all come from there.

        The QUERY is validated by the desktop route's own model (round-1 R7), so
        a bound the app refuses is refused here with the same status.

        PER-ROW LIVENESS, like ``/api/asks``: the index knows an item is durable,
        not whether the conversation behind it can answer now, so each row carries
        ``runtime_live`` (this process's dial table) and ``durable`` (a session
        directory that survives a restart). A row with neither is a receipt the
        reader can see and cannot open, which is what the two fields are for.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from pydantic import ValidationError

        from local_operator.notifications import items as inbox
        from local_operator.paths import config_dir

        models = _notification_models()
        try:
            query = models.NotificationsQuery.model_validate(dict(request.query_params))
        except ValidationError as error:
            return JSONResponse(
                {"error": error.errors()[0].get("msg", "invalid query")}, status_code=422
            )
        try:
            window = _lapsed_window(config_dir())

            def _load_notifications() -> dict[str, Any]:
                loaded = inbox.list_page(
                    config_dir(),
                    state=query.state,
                    source=query.source,
                    priority=query.priority,
                    session_id=query.session_id,
                    cursor=query.cursor,
                    limit=query.limit,
                    lapsed_visible_ms=window,
                    through_seq=query.through_seq,
                    include_session_counts=query.include_session_counts,
                )
                durable_cache: dict[str, bool] = {}
                for row in list(loaded.get("items") or []) + list(loaded.get("waiting") or []):
                    skey = _notification_row_session_id(row)
                    if skey not in durable_cache:
                        durable_cache[skey] = _durable_user_session_dir(skey) is not None
                    row["durable"] = durable_cache[skey]
                return loaded

            page = await asyncio.to_thread(_load_notifications)
        except ValueError:
            return JSONResponse({"error": "invalid cursor"}, status_code=422)
        except Exception as error:  # noqa: BLE001 - classified, never echoed raw
            refusal = _notification_refusal(error)
            if refusal is not None:
                return refusal
            raise
        for row in list(page.get("items") or []) + list(page.get("waiting") or []):
            # One reader for the row's conversation (`_notification_row_session_id`),
            # so this answer and the DETAIL route cannot disagree again.
            session_key = _notification_row_session_id(row)
            row["runtime_live"] = _session_is_live(daemon, session_key)
        return JSONResponse(page)

    async def api_notification_detail(request: Request) -> Response:
        """``GET /api/notifications/{id}``: one item, its context and the calls."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.notifications import items as inbox
        from local_operator.paths import config_dir

        models = _notification_models()
        item_id = str(request.path_params["item_id"])
        if not models.valid_item_id(item_id):
            return JSONResponse({"error": "invalid item id"}, status_code=422)
        try:

            def _load_notification_detail() -> dict[str, Any] | None:
                loaded = inbox.detail(
                    config_dir(),
                    item_id,
                    lapsed_visible_ms=_lapsed_window(config_dir()),
                    # Round-1 R7: the transcript anchor the desktop detail carries.
                    # Without it the phone's detail always showed ``anchor: null``.
                    anchor_excerpt=models.anchor_excerpt,
                )
                if loaded is not None:
                    item = loaded["item"]
                    # A bare local ID may name an unrelated conversation. Never
                    # publish local eligibility for a mirrored typed receipt.
                    item["durable"] = (
                        "receipt_open_available" not in item
                        and _durable_user_session_dir(_notification_row_session_id(item))
                        is not None
                    )
                return loaded

            answer = await asyncio.to_thread(_load_notification_detail)
        except Exception as error:  # noqa: BLE001 - classified, never echoed raw
            refusal = _notification_refusal(error)
            if refusal is not None:
                return refusal
            raise
        if answer is None:
            return JSONResponse({"error": "unknown notification"}, status_code=404)
        # QA Q4: this read `item["session_id"]`, a key the item does not have —
        # it carries a nested `session` block — so the detail answered
        # false/false for EVERY item while the list row said `durable: True`.
        # Same reader, same rules as the list row.
        item = answer["item"]
        item["runtime_live"] = "receipt_open_available" not in item and _session_is_live(
            daemon, _notification_row_session_id(item)
        )
        return JSONResponse(answer)

    async def api_notification_history(request: Request) -> Response:
        """Explicit typed Open (and older pages) with no bare session-ID route."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.session.peer_rows import refuse_team_restore_view

        # Starlette also maps HEAD to a GET route; it is not a reader action.
        if request.method != "GET":
            return Response(status_code=405, headers={"Allow": "GET"})
        item_id = str(request.path_params["item_id"])
        if not _notification_models().valid_item_id(item_id):
            return JSONResponse({"error": "invalid item id"}, status_code=422)

        def unavailable(*, retryable: bool = False) -> Response:
            code = (
                RemoteSessionError("remote_unreachable")
                if retryable
                else RemoteSessionError("remote_forbidden", 403)
            )
            response = remote_failure(code)
            response.headers["Cache-Control"] = "no-store"
            return response

        try:
            target = await asyncio.to_thread(
                check_team_restore_item, relay_root, item_id, refresh=True
            )
            if not isinstance(target, TeamRestoreOpen):
                return unavailable(retryable=target != "remote_forbidden")
            view = target.view
            response = await serve_history(
                request,
                target.session_id,
                view.row if view is not None else None,
                durable_only=True,
                receipt=target,
            )
            if view is not None and response.status_code in (403, 404):
                refuse_team_restore_view(view)
            if response.status_code == 200:
                current = await asyncio.to_thread(check_team_restore_item, relay_root, item_id)
                if not isinstance(current, TeamRestoreOpen):
                    return unavailable(retryable=current != "remote_forbidden")
                # A move, different source or new conflict vetoes the page.
                # This re-check is always passive, even on expiry mid-read.
                if (
                    current.issuer != target.issuer
                    or current.session_id != target.session_id
                    or (current.view.source if current.view is not None else None)
                    != (view.source if view is not None else None)
                ):
                    return unavailable()
            response.headers["Cache-Control"] = "no-store"
            return response
        except Exception as error:  # noqa: BLE001 - use the inbox's storage error surface
            refusal = _notification_refusal(error)
            if refusal is not None:
                return refusal
            raise

    async def api_notifications_patch(request: Request) -> Response:
        """``PATCH /api/notifications``: the desktop write, byte for byte.

        The BODY is ``NotificationsPatch`` itself (round-1 R7): one validator,
        so the phone and the app refuse the same bodies for the same reasons.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from pydantic import ValidationError

        from local_operator.notifications import items as inbox
        from local_operator.paths import config_dir

        models = _notification_models()
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return JSONResponse({"error": "a JSON body is required"}, status_code=422)
        if not isinstance(body, dict):
            return JSONResponse({"error": "a JSON object is required"}, status_code=422)
        try:
            patch = models.NotificationsPatch.model_validate(body)
        except ValidationError as error:
            return JSONResponse(
                {"error": error.errors()[0].get("msg", "invalid body")}, status_code=422
            )
        try:
            answer = await asyncio.to_thread(
                inbox.apply_patch,
                config_dir(),
                patch.op,
                ids=[entry.model_dump() for entry in patch.ids] if patch.ids is not None else None,
                session_id=patch.session_id,
                through_seq=patch.through_seq,
                all_items=patch.all,
                observed=(
                    [entry.model_dump() for entry in patch.observed]
                    if patch.observed is not None
                    else None
                ),
            )
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=422)
        except Exception as error:  # noqa: BLE001 - classified, never echoed raw
            refusal = _notification_refusal(error)
            if refusal is not None:
                return refusal
            raise
        if answer.get("changed"):
            # An explicit notification write moves ``agent_unread_at_ms`` and
            # ``unread_count`` on the list payload. Wake SSE subscribers and
            # drop cached merged summaries now rather than leaving open phones
            # stale until the next scan's fingerprint pass notices the file.
            daemon.table.invalidate_merged_summaries()
            daemon.table.notify_list_changed()
        return JSONResponse(answer)

    async def api_notifications_seen(request: Request) -> Response:
        """``POST /api/notifications/seen`` — the PHONE's own in-view receipt (D11).

        WHAT CHANGED, AND WHY. Round 1 refused every receipt here (R6), on
        contract §6.4's "explicit read only" for the relay. The manager replaced
        that rule (D11) after native #117 shipped its receipt feed as the inbox's
        only auto-read path: the refusal left a phone that had plainly viewed an
        item with no way to say so, retrying the refused write every 500 ms and
        painting an error where the list should be.

        The gate is the SAME ONE THE DESKTOP USES, not a second opinion. The
        evidence is validated by ``NativeSeenEvidence`` (surface pinned to
        ``native``; ``touch``/``press``/``scroll`` only), and
        ``notifications.items.apply_seen`` re-checks every item against the store
        exactly as the desktop route does: the row belongs to
        ``evidence.session_id``, names its current revision and anchor,
        ``visible_since`` sits between that row's own ``updated_at`` and the input
        edge, the edge is fresh (≤120 s) and old enough for the dwell. Anything
        else is ``skipped`` with its reason. A receipt is a claim about what the
        operator saw, so nothing here trusts the client: it only refuses fewer
        claims than round 1, each on the same evidence.

        A phone that labels itself ``desktop`` is still refused, with its own
        code (``relay_surface_mismatch``) so native can tell "wrong door" from
        "bad evidence" — the R6 negative, kept.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from pydantic import ValidationError

        from local_operator.notifications import items as inbox
        from local_operator.paths import config_dir

        models = _notification_models()
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001 - a body that is not JSON is a refusal
            return JSONResponse({"error": "a JSON body is required"}, status_code=422)
        if not isinstance(payload, dict):
            return JSONResponse({"error": "a JSON object body is required"}, status_code=422)
        evidence = payload.get("evidence")
        surface = str((evidence or {}).get("surface") or "") if isinstance(evidence, dict) else ""
        if surface != "native":
            # ANY other surface, including the desktop's own: this route serves
            # the phone, and an unlabelled or mislabelled claim has no evidence
            # story this transport can honour.
            return JSONResponse(
                {
                    "error": "read receipts on the relay are for the native surface, "
                    "which reports touch, press or scroll edges",
                    "code": "relay_surface_mismatch",
                },
                status_code=422,
            )
        try:
            body = models.NativeNotificationsSeen.model_validate(payload)
        except ValidationError as error:
            return JSONResponse(
                {"error": error.errors()[0].get("msg", "invalid receipt")}, status_code=422
            )
        try:
            answer = await asyncio.to_thread(
                inbox.apply_seen,
                config_dir(),
                [entry.model_dump(exclude_none=True) for entry in body.items],
                body.evidence.model_dump(),
            )
        except Exception as error:  # noqa: BLE001 - classified, never echoed raw
            refusal = _notification_refusal(error)
            if refusal is not None:
                return refusal
            raise
        if answer.get("changed"):
            # Same list-stream wake as PATCH above: other subscribers' frames
            # carry the per-session unread clock and badge derived from it.
            daemon.table.invalidate_merged_summaries()
            daemon.table.notify_list_changed()
        # The receipt's own answer carries the badge too, so the client need not
        # poll for it after a read.
        return JSONResponse(answer)

    async def api_schedules(request: Request) -> Response:
        """What is ARMED on this machine: the machine-wide wake and monitor
        indexes, in one answer (the phone's Schedules surface reads both).

        The relay half of ``GET /v1/desktop/wakes`` and ``GET /v1/desktop/monitors``,
        index-backed for the same reason asks is: a schedule outlives the
        runtime it was armed from, so this answer must not need one — one
        directory scan per store, no session opened and no owner dialled. The
        two families share the answer because they share every surface they
        are drawn on (the TUI paints both into its single wake band,
        ``wake_panel``), so one fetch feeds the phone's list.

        An unreadable index is NOT an empty list: each listing carries its
        store's own ``read_error`` — see ``local_operator/mobile/schedules.py``,
        which mirrors the desktop listings row for row.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.mobile.schedules import list_payload
        from local_operator.paths import config_dir

        payload = await asyncio.to_thread(list_payload, config_dir())
        # Exclude wall-clock ``generated_at`` from ETag hashing so unchanged
        # schedules actually hit 304 Not Modified instead of busting every ms.
        etag_basis = {
            section: (
                {k: v for k, v in block.items() if k != "generated_at"}
                if isinstance(block, dict)
                else block
            )
            for section, block in payload.items()
        }
        return _etag_json_response(request, payload, etag_payload=etag_basis)

    async def api_commands(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        return _etag_json_response(request, {"commands": daemon.slash_commands()})

    async def api_skills(request: Request) -> Response:
        """``GET /api/skills?session_id=``: the ``$name`` vocabulary for one session.

        SESSION-SCOPED, not relay-scoped: discovery walks up from the SESSION's
        directory, so a relay serving two checkouts answers each conversation
        with the skills that checkout would see. The session id is a public
        identifier, so the durability join goes through the same checked helper
        every other route uses.

        HIDDEN SKILLS ARE INCLUDED, marked. ``hide`` suppresses automatic
        selection; being typed is exactly the case that flag leaves open, so a
        catalogue for the picker that dropped them would conceal the entries a
        hand-typed invocation exists for.

        UNKNOWN SESSION IS 404 rather than an empty list: "this conversation
        does not exist" and "this conversation knows no skills" are different
        answers, and a phone that cannot tell them renders a picker for a
        session it cannot message.

        The walk and the reads are filesystem work, so they go through
        ``asyncio.to_thread`` like every other blocking read on this loop.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.query_params.get("session_id") or "")
        live = _entry_for_session(daemon, session_id)

        def _load_skills() -> list[dict[str, Any]] | None:
            if live is None and _durable_user_session_dir(session_id) is None:
                return None
            return _skill_rows(daemon, session_id)

        rows = await asyncio.to_thread(_load_skills)
        if rows is None:
            return JSONResponse(
                {"error": "unknown session", "code": "unknown_session"}, status_code=404
            )
        return _etag_json_response(request, {"skills": rows})

    async def _mark_started_temporary(session_id: str) -> Response | None:
        """Mark a session temporary BEFORE its runtime spawns; a refusal, or ``None``.

        BEFORE, for two reasons (review R1-m4). The chat is never listed as an
        ordinary one while its runtime comes up -- the desktop create's own
        order (mark, then marker, then runtime). And the mark belongs to the
        FRESH start only: a keyed start's replay never reaches the spawn, so a
        replay that arrives after the user kept the chat elsewhere cannot turn
        it temporary again. The directory is created here (the child adopts
        it, as it adopts the desktop's pre-made one). A mark that does not read
        back refuses the start with 500 ``temporary_mark_failed``: the phone
        must not believe a chat is temporary when it is not.
        """
        from local_operator.paths import config_dir
        from local_operator.session.temporary import write_mark

        def mark() -> str:
            if not session_id or Path(session_id).name != session_id:
                return "temporary_mark_failed"
            (config_dir() / "sessions" / session_id).mkdir(parents=True, exist_ok=True)
            result = write_mark(config_dir(), session_id, True, by="relay")
            return "" if result.ok else (result.code or "temporary_mark_failed")

        code = await asyncio.to_thread(mark)
        if not code:
            return None
        return JSONResponse(
            {"error": code, "code": code, "session_id": session_id},
            status_code=_mark_refusal_status(code),
        )

    async def api_warm_session(request: Request) -> Response:
        """A hint only. No session ID, draft, receipt or wake before Send."""
        denied = gate(request)
        if denied is not None:
            return denied
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 64:
                return JSONResponse({"error": "request too large"}, status_code=413)
            raw.extend(chunk)
        try:
            if json.loads(raw) != {}:
                raise ValueError
        except ValueError:
            return JSONResponse({"error": "expected an empty JSON object"}, status_code=400)
        if daemon.can_prewarm():
            await asyncio.to_thread(daemon._standby.hint)
        return JSONResponse({"ok": True})

    async def api_start_session(request: Request) -> Response:
        """Start a daemon-owned session in ``cwd`` and register it through
        the normal record+socket path, so it is indistinguishable from a
        terminal session to the web layer."""
        denied = gate(request)
        if denied is not None:
            return denied
        # BOUNDED BEFORE PARSING. ``request.json()`` buffers the whole body and
        # parses it before any field check could run, so an authenticated
        # caller could make the relay hold and parse megabytes it would only
        # refuse afterwards. ``Content-Length`` is the honest client's fast
        # path; the streamed byte count is the real bound, because the header
        # can be absent (chunked) or lie. Nothing is claimed or spawned before
        # the whole body is known to fit.
        too_large = JSONResponse(
            {"error": "start_request_too_large", "code": "start_request_too_large"},
            status_code=413,
        )
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > START_BODY_MAX_BYTES:
            return too_large
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > START_BODY_MAX_BYTES:
                return too_large
        try:
            body = json.loads(raw)
        except ValueError:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        if "create_request_id" in body:
            # The existing gate above precedes admission AND replay. A supplied
            # account label is never authority; keyed input has an exact schema.
            try:
                key, encoded_intent = canonical_request(body)
                intent = json.loads(encoded_intent)

                def resolve_start() -> dict[str, str]:
                    raw = intent["cwd"] or _default_start_cwd()
                    path = Path(raw).expanduser().resolve()
                    if not path.is_dir() or not _spawn_dir_allowed(path):
                        raise StartRefusal("invalid_start_directory", 400)
                    # Use the same birth precedence as the constructor, then
                    # persist the resolved pair before it can observe a later
                    # config edit. No alternate default-selection algorithm:
                    # ``GET /api/models`` publishes its ``default`` through this
                    # same resolver.
                    try:
                        provider, model = _resolve_start_model(
                            intent["provider"], intent["model_id"]
                        )
                    except ValueError as exc:
                        # A missing/unknown provider or model is a selection
                        # refusal (400), never an unreadable receipt store.
                        raise StartRefusal("invalid_start_selection", 400) from exc
                    chosen = {"cwd": str(path), "provider": provider, "model_id": model}
                    # Only a CHOSEN level is stored: an omitted one stays
                    # "the configured default", read by the child at birth
                    # exactly as before the field existed.
                    if intent.get("effort"):
                        chosen["effort"] = intent["effort"]
                    if intent.get("temporary"):
                        chosen["temporary"] = "1"
                    # Already off the loop (the receipt store runs ``resolve``
                    # in a thread). The CANONICAL name is frozen under the same
                    # key the intent used, keeping ``set(chosen)==set(intent)``;
                    # ``_resolve_start_target`` raises typed refusals so the
                    # store's handler cannot misreport them as a broken store.
                    for kind in ("agent", "team"):
                        if intent.get(kind):
                            chosen[kind] = _resolve_start_target(kind, intent[kind])
                    return chosen

                async def spawn_start(chosen: dict[str, str], sid: str) -> int:
                    fast = body.get("accept_starting") is True
                    if fast:
                        if not daemon.dial_registrants:
                            raise StartRefusal("create_indeterminate", session_id=sid)
                        # Reserve the exact freshly minted id before writing any
                        # sidecar. Never turn a collision into an existing chat.
                        directory = relay_root / "sessions" / sid
                        await asyncio.to_thread(directory.mkdir, mode=0o700, parents=True)
                    if chosen.get("temporary"):
                        refused = await _mark_started_temporary(sid)
                        if refused is not None:
                            # The receipt layer owns the keyed answer's shape;
                            # its refusal carries the same code/status/sid body.
                            code = json.loads(bytes(refused.body))["code"]
                            raise StartRefusal(code, refused.status_code, session_id=sid)
                    # Bound HERE, on the fresh start only: a completed replay
                    # never reaches ``spawn_start``, so it cannot clobber a
                    # later ``/team clear`` the user made in that chat.
                    for kind in ("agent", "team"):
                        if chosen.get(kind):
                            bound = await asyncio.to_thread(
                                _bind_started_session, sid, kind, chosen[kind]
                            )
                            if not bound:
                                raise StartRefusal("start_target_unsaved", 503, session_id=sid)
                    options: dict[str, Any] = {}
                    if fast:
                        await _materialize_start(relay_root, sid, chosen)
                        options = {
                            "on_spawned": lambda _pid: daemon.start_receipts().child_spawned(
                                key, sid, chosen
                            ),
                            "ready_timeout_s": PROMPT_WAKE_DEADLINE_S,
                        }
                    return await daemon.spawn_session(
                        chosen["cwd"],
                        provider=chosen["provider"],
                        model_id=chosen["model_id"],
                        resume=sid,
                        effort=chosen.get("effort"),
                        **options,
                    )

                answer = await daemon.start_receipts().start(
                    body, resolve_start, spawn_start, daemon.recover_started_session
                )
            except StartRefusal as exc:
                payload: dict[str, Any] = {"error": exc.code, "code": exc.code, **exc.detail}
                if exc.session_id is not None:
                    payload["session_id"] = exc.session_id
                return JSONResponse(payload, status_code=exc.status)
            except ValueError:
                return JSONResponse(
                    {"error": "invalid_start_selection", "code": "invalid_start_selection"},
                    status_code=400,
                )
            return JSONResponse(answer)
        # Checked before the directory read below so a bad level costs nothing;
        # the same validator the keyed path applies inside ``canonical_request``.
        try:
            effort = start_effort(body.get("effort"))
            target = start_target(body)
        except StartRefusal as exc:
            return JSONResponse({"error": exc.code, "code": exc.code}, status_code=exc.status)
        # Validated BEFORE the session id is minted, so every refusal leaves
        # nothing on disk. Off the loop: it builds both registries and walks a
        # team's roster. The capability flags (``session_start.agent/team``)
        # exist because THIS path, on an older relay, drops unknown fields: a
        # phone that sent ``team`` blind would get an unbound chat.
        canonical_target: tuple[str, str] | None = None
        if target is not None:
            try:
                canonical_target = (
                    target[0],
                    await asyncio.to_thread(_resolve_start_target, *target),
                )
            except StartRefusal as exc:
                return JSONResponse(
                    {"error": exc.code, "code": exc.code, **exc.detail}, status_code=exc.status
                )
        # NO DIRECTORY NAMED MEANS "WHERE THE USER HAS BEEN WORKING LATELY".
        # The one-tap start posts no cwd at all, so the resolution lives here,
        # server-side, and is the SAME function ``GET /api/directories``
        # publishes as ``default`` — the directory the phone lands in is
        # therefore always one the picker would also have offered.
        requested = str(body.get("cwd") or "").strip()
        # RESOLVED OFF THE LOOP, exactly as the sibling reader below does it:
        # ``_default_start_cwd`` builds an AgentRegistry and reads every agent's
        # metadata from disk, and this coroutine shares its loop with every
        # connected phone's SSE stream. The short-circuit stays, so an explicit
        # cwd -- the common case -- never pays for the read at all.
        cwd_raw = requested or await asyncio.to_thread(_default_start_cwd)
        # Resolve to a real directory the picker is allowed to open: anywhere
        # under the owner's home, OR the system temp dir. The spawn runs with
        # the daemon's own environment (it is the owner's account either way),
        # so the check guards against fat-fingered/traversed input, not trust
        # — /tmp is a deliberate, common scratch root the phone offers as a
        # starting directory, so it is on the allowlist beside home.
        cwd_path = Path(cwd_raw).expanduser().resolve()
        if not cwd_path.is_dir() or not _spawn_dir_allowed(cwd_path):
            return JSONResponse(
                {"error": f"not an allowed start directory: {cwd_raw}"}, status_code=400
            )
        cwd = str(cwd_path)
        provider = body.get("provider")
        model_id = body.get("model_id")
        # The route is a durable conversation identity, never a PID. Mint it
        # before spawn so the child, response and first SSE all agree.
        session_id = uuid.uuid4().hex[:12]
        if body.get("temporary") is True:
            refused = await _mark_started_temporary(session_id)
            if refused is not None:
                return refused
        if canonical_target is not None:
            # Sidecar before spawn: the child's restore binds the persona at
            # construction, so the first turn already runs as the chosen one.
            if not await asyncio.to_thread(_bind_started_session, session_id, *canonical_target):
                return JSONResponse(
                    {"error": "start_target_unsaved", "code": "start_target_unsaved"},
                    status_code=503,
                )
        try:
            pid = await daemon.spawn_session(
                cwd,
                provider=str(provider) if provider else None,
                model_id=str(model_id) if model_id else None,
                resume=session_id,
                effort=effort,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("mobile session spawn failed", exc_info=True)
            return JSONResponse({"error": str(exc)[:300]}, status_code=500)
        return JSONResponse({"ok": True, "pid": pid, "session_id": session_id})

    async def api_resume_session(request: Request) -> Response:
        """Reopen a past session as a NEW live session the phone can attach to.

        The old past-sessions flow made the user copy an id and run
        ``/resume <id>`` by hand. This is the button: spawn a daemon-owned
        child whose session resumes that transcript (the same ``--resume``
        mechanism the CLI uses), so the conversation comes back live, open,
        and able to take a command. The new session registers through
        discovery like any other; the phone keeps the durable session route.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        session_id = str(body.get("session_id") or "").strip()
        if not session_id:
            return JSONResponse({"error": "session_id is required"}, status_code=400)
        # Resolve to a real resumable directory first — spawning a child on a
        # bad id would exit with an unhelpful construction failure.
        from local_operator.paths import config_dir
        from local_operator.resume import ResumeNotFound, resume_dir

        try:
            resume_dir(config_dir(), session_id)
        except ResumeNotFound:
            return _temporary_deleted_response(session_id) or JSONResponse(
                {"error": f"no such past session: {session_id}"}, status_code=404
            )
        # spawn_session coalesces concurrent resume requests until the verified
        # owner is ready, and later retries reattach that same live owner.
        # The transcript dir does not reliably record a cwd, so resume in the
        # owner's home: always a valid directory under the spawn gate. The
        # user can steer the reopened session to a directory from there.
        #
        # …EXCEPT WHEN THE SESSION HAS A RECORDED MOVE. This spawn is the second
        # runtime spawn in the product (it does not go through
        # ``launch._spawn_runtime``), so it has to honour the same record: a
        # handoff written by a viewer-less move with nobody attached means the
        # session's next start belongs in the destination, and opening the
        # conversation from the phone is exactly that start. Booting in $HOME
        # instead made the child's boot reconcile settle a legitimate move as
        # ``superseded`` — a terminal state meaning "the caller asked to go
        # somewhere else", which nobody did (agent review round 1, MAJOR-2).
        #
        # An explicit third directory is still honoured by the resolver, and a
        # record that cannot be read or a destination that is gone becomes a
        # refusal here rather than a wrong spawn (QA: fail closed, never guess).
        from local_operator.paths import config_dir as _config_dir
        from local_operator.session import cwd_move

        # AN EMPTY REQUEST, NOT $HOME: the daemon has NO OPINION about where the
        # conversation lives — it defaulted to home only because the transcript
        # directory does not record one. Passing home as the requested cwd would
        # make it an "explicit third directory", which by design outranks the
        # record, and the recorded move would lose to a placeholder.
        try:
            replay_cwd = cwd_move.spawn_cwd_for_session(_config_dir(), session_id, "")
        except cwd_move.HandoffRefused as refused:
            logger.warning("mobile resume refused by a recorded move: %s", refused.message)
            return JSONResponse({"error": refused.message[:300]}, status_code=409)
        replay_cwd = replay_cwd or str(Path.home())
        try:
            pid, starting = await _resume_answering_on_spawn(daemon, replay_cwd, session_id)
        except TimeoutError:
            # ``str(TimeoutError())`` is empty: this used to answer 500 with
            # ``{"error": ""}``, which a phone can only render as a blank toast.
            logger.warning("mobile resume timed out", exc_info=True)
            return JSONResponse(
                {"error": "The session took too long to start. Try again."}, status_code=504
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("mobile resume spawn failed", exc_info=True)
            return JSONResponse({"error": (str(exc) or type(exc).__name__)[:300]}, status_code=500)
        answer: dict[str, Any] = {"ok": True, "pid": pid, "session_id": session_id}
        if starting:
            # ADDITIVE: the runtime was spawned and is still booting; the
            # stream seeds from disk now and goes live when it publishes. An
            # older app reads the same ``ok``/``pid`` it always did.
            answer["starting"] = True
        return JSONResponse(answer)

    async def api_search_sessions(request: Request) -> Response:
        """Search past sessions by name, id, OR what was said in them.

        The same mechanism the TUI's /resume picker uses: a cached digest per
        session (search_index.build_index, re-digested only when a transcript
        changes) plus a substring match over name/id (filter_rows semantics).
        A row that matched only on its conversation body is marked so the
        phone can say why it surfaced.

        The same ``degraded`` marker the two listing routes carry, for the same
        reason: this is the route the shipped ``#/past`` screen renders, and its
        empty branch is what a failed read must not reach (see
        ``_search_sessions``).
        """
        denied = gate(request)
        if denied is not None:
            return denied
        query = request.query_params.get("q", "")
        try:
            limit = max(1, min(int(request.query_params.get("limit", "40")), 200))
        except ValueError:
            limit = 40
        # The tag projection is the table's cached one, passed through the
        # thread boundary as plain values: one store read decorates the whole
        # page, under the same marker cache the home listing uses.
        tags = await asyncio.to_thread(daemon.table.tags_snapshot)
        rows, degraded = await asyncio.to_thread(_search_sessions, query, limit, tags)
        return JSONResponse({"sessions": rows, "query": query, "degraded": degraded})

    async def api_directories(request: Request) -> Response:
        """The new-session form's cwd picker: home plus the directories of
        recently active agents, plus the system temp dir, plus the DEFAULT a
        no-cwd start resolves to.

        ``default`` is resolved by the SAME function the start route uses
        (``_default_start_cwd``), never recomputed here: a picker that offered
        a default of its own would be a second answer to "where does a one-tap
        start land", and the two would drift the first time the resolution
        changed. ``recent`` is already filtered by the spawn gate inside
        ``_recent_directories`` — every row is a directory a session can start
        in, so no suggestion is a dead tap.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        recent = await asyncio.to_thread(_recent_directories)
        # ``default`` is the directory a no-cwd start resolves to, resolved by
        # the SHARED function rather than re-derived here: the directory the
        # picker marks as current and the directory a one-tap start lands in
        # are the same answer by construction (pinned by a test).
        default = await asyncio.to_thread(_default_start_cwd)
        # ``tmp`` is offered as an explicit scratch start dir beside home and
        # the recents — the spawn gate admits it (see _spawn_dir_allowed).
        return _etag_json_response(
            request,
            {
                "home": str(Path.home()),
                "recent": recent,
                "tmp": _tmp_dir(),
                "default": default,
            },
        )

    async def api_session_directory(request: Request) -> Response:
        """Point a PRISTINE session at a different working directory.

        A session's cwd is baked into its runtime at spawn
        (``LOP_MOBILE_CHILD_CWD``), so the only honest way to honour "start
        this conversation somewhere else" is to retire the pristine runtime
        and engage a successor in the new directory UNDER THE SAME SESSION ID.
        The identity is the published contract: the phone's route, the durable
        transcript directory, the transcript the user typed into and the SSE
        stream all key on ``session_id``, so a move that minted a new id would
        read as "your conversation was replaced by a different one".

        WHO IS ASKED, and why it is not a fresh connection: the runtime
        retires a pristine session only when no OTHER attach client is
        registered, and it excludes exactly the connection that asked
        (``RuntimeServer._other_observers`` / ``_retire_if_pristine``). The
        relay holds its own viewer connection whenever the phone is watching
        (``_phone_attaches``), so a fresh connection here would be counted
        against itself and ALWAYS refused (measured against a live relay:
        "kept: 1 viewer(s) still attached"). The ask therefore rides the
        relay's own viewer connection when one exists -- the same shape the
        desktop's ``/move`` uses, where the mounted facade sends it over the
        socket the runtime counts as that viewer -- and dials a throwaway
        connection only when there is no viewer to be counted against it.

        Refusals are ``{"error": <sentence>, "code": <stable-code>}`` and the
        sentences are the phone-facing contract (see ``_DIRECTORY_REFUSALS``).
        The raw ``kept: …`` detail never crosses the wire.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        session_id = str(request.path_params["session_id"])
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "invalid JSON"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        cwd_raw = str(body.get("cwd") or "").strip()
        if not cwd_raw:
            return JSONResponse({"error": "cwd is required"}, status_code=400)
        # THE SAME ADMISSION THE START ROUTE APPLIES TO A SPAWN PATH, resolved
        # the same way, so a directory this route accepts is always one a
        # successor can actually be spawned in. The STATUS AND SHAPE mirror the
        # start route (a bare ``error``, no code): a bad path is a typo, not one
        # of the three lifecycle refusals the phone branches on.
        #
        # TWO SENTENCES, NOT ONE, because these are two problems with two
        # different recoveries (UX round 1, U2): "there is nothing at that path"
        # is a typo the reader fixes, while "that is outside the directories a
        # session may work in" is a RULE they can only obey if it is stated --
        # the shipped single sentence covered both causes and named neither, so
        # the reader's only route back was to guess. Both echo the path AS
        # TYPED, because the typed spelling is what they have to change.
        cwd_path = Path(cwd_raw).expanduser().resolve()
        if not cwd_path.is_dir():
            return JSONResponse({"error": f"there's no directory at {cwd_raw}"}, status_code=400)
        if not _spawn_dir_allowed(cwd_path):
            return JSONResponse(
                {
                    "error": (
                        "a session can only work inside your home folder or the tmp root: "
                        f"{cwd_raw}"
                    )
                },
                status_code=400,
            )
        cwd = str(cwd_path)

        entry = _entry_for_session(daemon, session_id)
        if entry is None:
            # The same status and body the other session routes give an
            # unknown/ended session, so one client habit covers them all. Not a
            # 500: "there is no such live conversation" is an answer, not a
            # fault.
            return JSONResponse({"error": "session not connected"}, status_code=409)
        owner_pid = entry.record.pid

        # A LIVE TURN IS BUSY, not "has history". The runtime reports both as
        # "kept: session has work or history", and the two differ in exactly
        # the way the user cares about: a conversation with an answer is
        # permanently un-moveable, while a turn in flight is moveable the
        # moment it lands. The projection is the relay's own read of the
        # session, so this costs nothing and never races the runtime's own
        # judge: a session that stops streaming between this check and the ask
        # simply gets the runtime's answer instead.
        if entry.projection is not None and entry.projection.streaming:
            code = "session_busy"
            return JSONResponse({"error": _DIRECTORY_REFUSALS[code], "code": code}, status_code=409)

        from local_operator.mobile.attach_client import AttachClient

        viewer = daemon.phone_viewer(session_id)
        throwaway: AttachClient | None = None
        if viewer is None:
            throwaway = AttachClient(
                lambda _projection: None,
                lambda _reason: None,
                locality="remote",
                origin="mobile",
                on_operator_prompt=lambda copy: logger.warning(
                    "mobile session move: owner prompts an operator: %s", copy
                ),
            )
            try:
                await throwaway.connect(entry.record, session_id)
            except Exception:  # noqa: BLE001 -- dial failures are refusals
                logger.warning("mobile session move: could not reach the owner", exc_info=True)
                throwaway.close()
                code = "move_unavailable"
                return JSONResponse(
                    {"error": _DIRECTORY_REFUSALS[code], "code": code}, status_code=409
                )
            viewer = throwaway

        try:
            detail = await viewer.retire_if_pristine()
        except Exception:  # noqa: BLE001 -- a dead socket is a refusal, never a 500
            logger.warning("mobile session move: retire request failed", exc_info=True)
            code = "move_unavailable"
            return JSONResponse({"error": _DIRECTORY_REFUSALS[code], "code": code}, status_code=409)
        finally:
            if throwaway is not None:
                throwaway.close()

        if not str(detail).startswith("retired"):
            code = _directory_refusal_code(str(detail))
            logger.info("mobile session move: owner refused for %s (%s)", session_id, detail)
            return JSONResponse({"error": _DIRECTORY_REFUSALS[code], "code": code}, status_code=409)

        # THE ADOPTION GUARD (see ``_wait_for_owner_to_unpublish``): spawn only
        # once the retiring owner's discovery record is gone, or the successor
        # would adopt the dying runtime and the reply would name a pid that is
        # about to exit.
        if not await _wait_for_owner_to_unpublish(session_id, owner_pid, SESSION_START_TIMEOUT_S):
            logger.warning(
                "mobile session move: owner %s did not unpublish within %.0fs",
                owner_pid,
                SESSION_START_TIMEOUT_S,
            )
            code = "move_unavailable"
            return JSONResponse({"error": _DIRECTORY_REFUSALS[code], "code": code}, status_code=409)

        try:
            pid = await daemon.spawn_session(cwd, resume=session_id)
        except Exception as exc:  # noqa: BLE001 -- mirrors the start route's 500
            logger.warning("mobile session move failed", exc_info=True)
            return JSONResponse(
                {"error": str(exc)[:300], "code": "move_unavailable"}, status_code=500
            )
        # START-RESPONSE SHAPE, UNCHANGED: the phone reuses its start path for
        # the successor, so this route answers exactly what /start answers.
        return JSONResponse({"ok": True, "pid": pid, "session_id": session_id})

    async def api_past_sessions(request: Request) -> Response:
        """Resumable past sessions — the phone's "go back to a conversation"
        list, from the same store the TUI's /resume picker reads."""
        denied = gate(request)
        if denied is not None:
            return denied
        tags = await asyncio.to_thread(daemon.table.tags_snapshot)
        rows, degraded = await asyncio.to_thread(_past_sessions, 20, tags)
        # The same marker the home listing carries, for the same reason: this is
        # another list of the operator's conversations, and a read that failed
        # must not reach it as "there are none".
        return JSONResponse({"sessions": rows, "degraded": degraded})

    async def api_usage(request: Request) -> Response:
        # Pairing authorization precedes even the cached read. This endpoint
        # exposes no account identities, vendor notes, ambient accounts or live
        # provider probes; an empty cache is not a measured zero balance.
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            snapshot = await asyncio.to_thread(_cached_phone_usage)
        except Exception:  # noqa: BLE001 — no raw store/vendor errors over the tunnel
            return JSONResponse({"error": "Cached usage unavailable"}, status_code=503)
        return JSONResponse(snapshot)

    # One phone usage refresh at a time, per daemon. A second POST while one runs
    # JOINS it (no second vendor fan-out); the forced floor caps how often a
    # paired phone -- or a stolen pairing cookie -- can skip the cache, the lease
    # and per-account backoff. Lives in this closure so each app has its own.
    usage_refresh: dict[str, Any] = {"task": None, "task_forced": False, "last_forced_ms": 0}

    # ONE reset per (provider, account index) at a time, also per daemon. Keyed
    # by the phone's own index rather than an identity because that is all a
    # request may carry (see ``_phone_reset_identity``); two taps on the same
    # card therefore collide here, while a sibling account's index does not.
    # The value is the claim's bookkeeping only -- never a token or a name.
    usage_resets: dict[tuple[str, int], bool] = {}

    async def api_usage_refresh(request: Request) -> Response:
        """``POST /api/usage/refresh`` -- the phone sheet's refresh, body ``{force}``.

        POST rather than ``GET ?refresh=``: it reaches vendors and writes the
        usage cache (and rotated OAuth tokens), and ``cross_origin_mutation``
        only checks Origin on non-GET methods. ``force:false`` (sent on open)
        respects the 5-minute cache, lease and backoff; ``force:true`` (the
        button) is floored at ``desktop_quota.REFRESH_FLOOR_MS``.

        The work itself lives in :func:`_answer_phone_refresh`, which the reset
        route shares: a reset's answer must carry the envelope a refresh would
        have produced, and a second copy of the lease/floor/status rules is how
        the two would come to disagree about what "fresh" means.
        """
        denied = gate(request)
        if denied is not None:
            return denied

        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001 - an empty/garbled body is a plain refresh
            payload = {}
        want_force = isinstance(payload, dict) and payload.get("force") is True
        body = await _answer_phone_refresh(want_force)
        if body is None:
            return JSONResponse({"error": "Cached usage unavailable"}, status_code=503)
        return JSONResponse(body)

    async def _answer_phone_refresh(
        want_force: bool, *, after_spend: bool = False
    ) -> dict[str, Any] | None:
        """Run (or JOIN) ONE bounded phone refresh; ``None`` = no cache either.

        Returns the usage envelope with its ``refresh`` status block. ``None``
        means the refresh failed AND the cached projection could not be read
        as a fallback: the refresh route refuses with 503, while the reset
        route answers the reset alone (the spend is the fact it must report;
        the numbers are the part it could not re-read).

        ``after_spend`` is the reset route's own call. A spend drops the shared
        cache row, so this answer must describe the account AFTER it: an
        in-flight refresh that started before the spend read the vendor before
        it and would write those pre-spend numbers back after the row was
        dropped (R3/Q4). Such a task is awaited and then replaced by a forced
        fetch of our own, which the spend itself justifies -- the 15 s floor
        exists to stop taps from skipping the cache, not to keep a stale row
        beside a spent credit (Q6).
        """
        from local_operator.server.routes.desktop_quota import REFRESH_FLOOR_MS

        now_ms = int(time.time() * 1000)
        retry_after_ms: int | None = None
        throttled = False
        in_flight: asyncio.Task[dict[str, Any]] | None = usage_refresh["task"]
        joined = in_flight is not None and not in_flight.done()
        if in_flight is not None and joined and after_spend:
            # Its numbers predate the spend. Await it only so its cache write
            # lands BEFORE the fetch below (reporting it would be the bug), and
            # then take the not-joined path: the floor is bypassed because the
            # cache row was invalidated by a spend, not by a tap.
            try:
                await asyncio.wait_for(asyncio.shield(in_flight), PHONE_REFRESH_BOUND_S)
            except Exception:  # noqa: BLE001 - its answer is discarded either way
                pass
            joined = False
            in_flight = None
        if in_flight is not None and joined:
            task = in_flight
            # JOIN the in-flight refresh: no second vendor fan-out, and no
            # throttle -- the caller gets a refresh that is already running, so
            # "try again in 15 s" over numbers that are about to land would be
            # wrong (QA round 1, Q2). ``forced`` reports what the JOINED task
            # does, so a forced tap that lands on an unforced open-refresh can
            # tell it was not honoured (review round 1, R3).
            forced = bool(usage_refresh["task_forced"])
        else:
            if want_force and not after_spend:
                elapsed = now_ms - int(usage_refresh["last_forced_ms"])
                if elapsed < REFRESH_FLOOR_MS:
                    throttled = True
                    retry_after_ms = REFRESH_FLOOR_MS - elapsed
            forced = (want_force or after_spend) and not throttled
            if forced:
                usage_refresh["last_forced_ms"] = now_ms
            task = asyncio.create_task(_refresh_phone_usage(forced))
            # The shielded task outlives a timed-out request, and ``shield``
            # drops its own done-callback when the waiter is cancelled, so an
            # exception raised after the bound would otherwise surface only as
            # asyncio's GC-time "never retrieved" traceback (review round 1, R1).
            task.add_done_callback(_log_phone_refresh_failure)
            usage_refresh["task"] = task
            usage_refresh["task_forced"] = forced

        status = "throttled" if throttled else "ok"
        body: dict[str, Any] | None = None
        try:
            body = await asyncio.wait_for(asyncio.shield(task), PHONE_REFRESH_BOUND_S)
        except asyncio.TimeoutError:
            status = "timeout"
        except Exception:  # noqa: BLE001 - no raw vendor/store errors over the tunnel
            status = "failed"
        if body is None:
            try:
                body = await asyncio.to_thread(_cached_phone_usage)
            except Exception:  # noqa: BLE001
                return None
            body["refreshed_at"] = None
        elif status == "ok" and forced and body.get("source") != "live":
            # A FORCED refresh exists to reach vendors. The controller isolates
            # per-account vendor failures (last-good numbers are kept), so the
            # task "succeeds" even when every vendor refused; the only proof a
            # vendor answered is a report fetched after the task started, which
            # ``source`` already derives. Without it the tap fetched nothing new
            # and the phone must say so rather than "Updated" (QA round 1, Q1).
            # An UNFORCED refresh served from a fresh cache is still "ok".
            status = "failed"
        body["refresh"] = {
            "status": status,
            "forced": forced,
            "joined": joined,
            "retry_after_ms": retry_after_ms,
        }
        return body

    async def api_usage_reset(request: Request) -> Response:
        """``POST /api/usage/reset`` -- spend ONE usage-reset credit, body
        ``{provider, account_index, account_count, redeem_request_id,
        credential_ref?}``.

        NO PERSON NAMES CROSS THE TUNNEL. ``account_index`` is the 0-based
        number the phone's own card showed, ``account_count`` the total it
        displayed, and ``credential_ref`` the ALIAS the projection published
        beside a spendable count. The daemon turns those back into a stored
        login itself (:func:`_phone_reset_identity`): the alias is an HMAC of
        the row's raw ref under a secret this process never publishes, so the
        wire carries neither an email nor a vendor account id nor a hash any
        reader could reverse (Q7).

        WHY THE ALIAS, ON TOP OF THE INDEX. An index is a position in a list
        that can change (a login added or removed since the sheet painted), so
        the same index can name a different login on the next read -- and
        resolving it anyway would SPEND a credit on an account the operator
        never confirmed. The alias names the ROW, so a login removed and
        replaced by another (count unchanged, which the index/count check
        cannot see) is a 409 ``accounts_changed`` instead of a sibling's credit.
        It is REQUIRED: a request without one is refused the same way rather
        than resolved by position, because a card published without an alias is
        a label two logins answer to, and spending there is the wrong-login
        defect this route exists to prevent (Q1).

        WHY A CONTROLLER REFUSAL IS AN OUTCOME, NOT A 500. ``consume_usage_reset``
        sets ``refused`` when it decided BEFORE anything reached the vendor (no
        stored login, an unmintable token, the provider guard). Nothing was
        spent, so answering ``failed`` -- whose copy says the credit's fate is
        unknown -- would send the operator to retry a spend that never happened
        and, worse, hide that the account set moved (R1/Q1). It answers
        ``outcome="refused"`` instead: definitive, so the phone drops the
        idempotency id and shows refusal copy.

        POST, not GET, for the reason the refresh route gives: this reaches a
        vendor and writes (a spent credit, dropped cache row, rotated tokens),
        and ``cross_origin_mutation`` only checks Origin on non-GET methods.

        Answers 200 with ``{"reset": {"outcome", "windows_reset"}}`` plus the
        usage envelope, EXCEPT the refusals above (409) and a provider with no
        reset product (422) -- see the codes in the body. ``outcome=failed``
        stays a 200 because the attempt DID reach the vendor: the credit's fate
        is unknown, and the phone must show "couldn't confirm" with a retry
        that reuses ``redeem_request_id``.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001 - a garbled body is a refusal, never a crash
            payload = None
        if not isinstance(payload, dict):
            return JSONResponse(
                {"error": "Invalid reset request", "code": "bad_request"}, status_code=400
            )
        provider = payload.get("provider")
        account_index = payload.get("account_index")
        account_count = payload.get("account_count")
        redeem_request_id = payload.get("redeem_request_id")
        credential_ref = payload.get("credential_ref")
        # EXACT types, never ``isinstance``: ``bool`` is an ``int`` in Python, so
        # a ``true`` index would otherwise resolve to account 1, and a float or
        # numeric string is a wire bug rather than a number the daemon may
        # coerce onto some login.
        if (
            not isinstance(provider, str)
            or not provider
            or len(provider) > 64
            or type(account_index) is not int
            or account_index < 0
            or type(account_count) is not int
            or account_count < 1
            or not isinstance(redeem_request_id, str)
            or not redeem_request_id
            or len(redeem_request_id) > 200
            or (
                credential_ref is not None
                and (
                    not isinstance(credential_ref, str)
                    or not credential_ref
                    or len(credential_ref) > 200
                )
            )
        ):
            return JSONResponse(
                {"error": "Invalid reset request", "code": "bad_request"}, status_code=400
            )
        # UNKNOWN KEYS ARE A 400 (QA round 1, Q5). Only these five address a
        # spend; an ignored extra key is how a future client comes to believe
        # something it sent was honoured (``email`` in particular reads like an
        # account pin, and nothing here would apply it).
        if set(payload) - {
            "provider",
            "account_index",
            "account_count",
            "redeem_request_id",
            "credential_ref",
        }:
            return JSONResponse(
                {"error": "Invalid reset request", "code": "bad_request"}, status_code=400
            )
        # The SAME set the controller refuses on, imported rather than repeated:
        # two copies of "which providers sell resets" is how the phone would
        # come to offer a button the controller answers with a generic failure.
        from local_operator.providers.controller import _RESET_CREDIT_PROVIDERS

        if provider not in _RESET_CREDIT_PROVIDERS:
            logger.info("phone usage reset: refused for a provider without resets")
            return JSONResponse(
                {"error": "This account has no usage resets", "code": "not_supported"},
                status_code=422,
            )
        claim = (provider, account_index)
        if usage_resets.get(claim):
            return JSONResponse(
                {"error": "A reset is already in flight", "code": "in_flight"}, status_code=409
            )
        # Claim BEFORE the first await: the resolution below yields to the loop,
        # and a double tap must lose here rather than spend two credits.
        usage_resets[claim] = True
        try:
            login = await asyncio.to_thread(
                _phone_reset_identity, provider, account_index, account_count, credential_ref
            )
            if login is None:
                logger.info("phone usage reset: refused, the account list moved")
                return JSONResponse(
                    {"error": "The account list changed", "code": "accounts_changed"},
                    status_code=409,
                )
            result = await _consume_phone_usage_reset(
                provider, login.identity, redeem_request_id, login.credential_ref
            )
        finally:
            usage_resets.pop(claim, None)
        outcome = result.outcome if result.outcome in _PHONE_RESET_OUTCOMES else "failed"
        if getattr(result, "refused", False):
            # Pre-send refusal: nothing was spent, so this must not read as an
            # unknown outcome. The detail stays in the log, never on the wire:
            # it can name the login the daemon refused to spend on.
            logger.info("phone usage reset: refused before any vendor call")
            outcome = "refused"
            windows_reset = 0
        else:
            windows_reset = result.windows_reset
        if type(windows_reset) is not int or windows_reset < 0:
            windows_reset = 0
        body: dict[str, Any] = {}
        if outcome in _PHONE_RESET_REFRESH_OUTCOMES:
            # The credit is spent and the shared cache row was dropped: the
            # numbers on the phone are stale by construction, so the answer
            # re-fetches through the refresh route's own bounded path -- a
            # fetch of its own even when another refresh is already running,
            # because that one may have read the vendor before this spend
            # (R3/Q4). A timeout still answers this route's envelope-less reset.
            refreshed = await _answer_phone_refresh(True, after_spend=True)
            if refreshed is not None:
                body = refreshed
        else:
            # Nothing was spent, so the cached numbers are still true and no
            # vendor call is needed. A reset whose fate is UNKNOWN (``failed``)
            # deliberately skips the refresh: re-reading would quietly replace
            # the numbers under the sentence that says they are unconfirmed.
            try:
                body = await asyncio.to_thread(_cached_phone_usage)
            except Exception:  # noqa: BLE001 - the reset stands without the numbers
                body = {}
        body["reset"] = {"outcome": outcome, "windows_reset": windows_reset}
        return JSONResponse(body)

    async def api_models(request: Request) -> Response:
        """The model sheet's catalogue: providers with stored credentials and
        their models, reusing the server's model listing so the phone and the
        desktop see the same inventory."""
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            # Memoised, single-flight and stale-while-revalidate (see
            # ``_ModelsMemo``); the payload is the same two keys as before, and
            # a failed build is never memoised, so the 502 path is unchanged.
            payload = await models_memo.get()
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": str(exc)[:200]}, status_code=502)
        return _etag_json_response(request, payload)

    async def api_start_targets(request: Request) -> Response:
        """What a new chat may be bound to: agents and teams, for the phone's
        start picker. Licensed by ``capabilities.session_start.agent/team``.
        Built off the loop (two registries, ~0.3 s); never 500s -- a registry
        failure answers ``degraded: true`` with empty lists."""
        denied = gate(request)
        if denied is not None:
            return denied
        payload = await asyncio.to_thread(_start_targets_payload)
        return _etag_json_response(request, payload)

    async def api_transcribe(request: Request) -> Response:
        """Record-then-upload speech-to-text for the phone's voice mic.

        The web records a clip and POSTs it here (multipart, the login POST's
        parse idiom); the daemon reads availability, dispatches to the path it
        names, and answers ``{text, provider, model, path}``. ``path`` is the
        token that ACTUALLY ran — the web stores it as the send envelope's
        ``input_path`` and must not re-derive it from the cached availability
        (a TTL race would then record a path that did not run).

        Refusals, and why each:
        * 401/403 — the standard gate (``gate()``): auth and cross-origin.
        * 413 — the byte cap. Checked against ``Content-Length`` first (the
          honest-client fast path, with multipart-framing slack) and then
          against the read bytes (the real bound; the header can be absent).
        * 422 — missing/empty part, unsupported media type, or a refusal from
          the client's own validator (prompt length, language shape).
        * 402 — quota: Radient's own refused balance or a provider credit
          marker, in the same sentences the desktop route uses.
        * 502 — upstream: rejection, edge refusal, transport failure; a
          transport failure passes the client's own text through verbatim.
        * 503 ``stt_unavailable`` — nothing executable (defence in depth: the
          mic is hidden in this state, so this is the race-answer).
        * 500 — genuine internal faults only.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        # The refusal line's fields, filled in as the request is read: locals a
        # ``refusal`` closure reads at call time, so each arm below stays the
        # one-line answer it was instead of nine copies of the same log call.
        user_agent = str(request.headers.get("user-agent") or "")
        client_kind = _stt_client_kind(None, user_agent)
        session_ref: str | None = None
        audio_bytes: int | None = None
        media_type = ""
        provider = ""

        def refusal(
            status: int,
            code: str,
            body: dict[str, str],
            *,
            upstream: str = "-",
            detail: str = "",
        ) -> Response:
            """Answer a transcription refusal with ONE operator log line.

            WHY one line, and this shape: a phone report says "transcription
            failed" and this route used to answer with a status and nothing
            else, so afterwards nobody could name the hop (ours, Radient's, the
            provider's) or the reason. These are the fields that split that
            question: our status and code (also the request log's ``reason``,
            through ``note_reason``), the provider label, the upstream status
            or exception class, the client class, the session, the size and
            the media type.

            WHAT IS NEVER HERE: the audio, the Authorization header, the
            upstream body (it can carry a credential or an account name, and
            the classifier has already read it), any header value or cookie.
            ``detail`` is the ONE tolerated free text — a transport failure's
            own sentence ("connection refused"), truncated; it never carries a
            response body. Both fields below are caller text: ``media`` is
            allowlisted and ``detail`` goes through ``_stt_log_text`` before
            this ONE record is written.
            """
            note_reason(request.scope, code)
            # The part's Content-Type is whatever the client sent, and it lands
            # in a log line: only an allowlisted media type is echoed, anything
            # else is the literal ``other`` (a pre-parse arm has none: ``-``).
            # Logged raw, ``audio/x\nFAKE status=200`` forged a second record
            # that reads as a successful call — see ``_stt_log_text``.
            if not media_type:
                media_log = "-"
            elif media_type in STT_MIME_ALLOWLIST:
                media_log = media_type
            else:
                media_log = "other"
            detail_log = _stt_log_text(detail) if detail else ""
            logger.warning(
                "mobile transcription refused: status=%s code=%s provider=%s upstream=%s "
                "client=%s session=%s bytes=%s media=%s%s",
                status,
                code,
                provider or "-",
                upstream,
                client_kind,
                session_ref or "-",
                # The audio part's own size once it was read; the declared body
                # length when the header refused it before the parse.
                "-" if audio_bytes is None else audio_bytes,
                media_log,
                f" detail={detail_log}" if detail_log else "",
            )
            return JSONResponse(body, status_code=status)

        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit():
            # Multipart framing costs a few hundred bytes; the 1 MB of slack
            # keeps a 20 MB clip from being refused on the header while never
            # admitting a sizeably larger one (the post-read check is the real
            # bound).
            if int(declared) > STT_MAX_UPLOAD_BYTES + (1 << 20):
                audio_bytes = int(declared)
                return refusal(413, "stt_too_large", {"error": STT_TOO_LARGE_ERROR})
        try:
            form = await request.form()
        except Exception as exc:  # noqa: BLE001 — a malformed multipart body is a 422, not a 500
            return refusal(
                422,
                "stt_invalid_multipart",
                {"error": "invalid multipart body"},
                upstream=type(exc).__name__,
            )
        from starlette.datastructures import UploadFile as StarletteUploadFile

        def _optional_field(name: str) -> str | None:
            """A form text field, or None when absent/blank (forward-compat)."""
            value = form.get(name)
            return value if isinstance(value, str) and value.strip() else None

        # WHO is calling, for the log line only: an allowlisted ``client`` word
        # (never echoed) and the session, kept only when it matches the daemon's
        # own id shape — anything else is dropped rather than written out. Read
        # here, before the audio checks, so a 413/422 still names its caller.
        client_kind = _stt_client_kind(_optional_field("client"), user_agent)
        declared_session = _optional_field("session_id")
        if declared_session is not None:
            from local_operator.session.attention import _SESSION_ID_RE

            if _SESSION_ID_RE.fullmatch(declared_session):
                session_ref = declared_session

        audio = form.get("audio")
        if not isinstance(audio, StarletteUploadFile):
            return refusal(422, "stt_audio_missing", {"error": "audio file is required"})
        try:
            payload = await audio.read()
        finally:
            await audio.close()
        audio_bytes = len(payload)
        media_type = str(audio.content_type or "").split(";", 1)[0].strip().lower()
        if not payload:
            return refusal(422, "stt_audio_empty", {"error": "audio file is empty"})
        if len(payload) > STT_MAX_UPLOAD_BYTES:
            return refusal(413, "stt_too_large", {"error": STT_TOO_LARGE_ERROR})
        if media_type not in STT_MIME_ALLOWLIST:
            return refusal(
                422,
                "stt_unsupported_media",
                {"error": f"Unsupported audio format: {media_type or 'unknown'}."},
            )

        from local_operator.clients._http import APIError
        from local_operator.clients.stt import SttBackendUnavailable
        from local_operator.mobile.stt import (
            FallbackSttAPIError,
            describe_stt_failure,
            path_provider_label,
            stt_availability,
            transcribe_audio,
        )
        from local_operator.paths import config_dir
        from local_operator.stt.cleanup import configured_cleanup
        from local_operator.stt.voice_lock import (
            VoiceLockRejection,
            configured_voice_lock,
            resolve_voice_lock_config,
        )

        # The /settings key supplies the mode when the request names none; the
        # request field wins, so the YAML read is skipped entirely when one is
        # present. The read runs off the loop.
        requested_cleanup = _optional_field("cleanup")
        default_cleanup = (
            "auto"
            if requested_cleanup is not None
            else await asyncio.to_thread(configured_cleanup, config_dir())
        )
        base_voice_lock = await asyncio.to_thread(configured_voice_lock, config_dir())
        try:
            effective_voice_lock = resolve_voice_lock_config(
                base_voice_lock,
                mode=_optional_field("speaker_isolation"),
                profile_id=_optional_field("voice_profile_id"),
                sensitivity=_optional_field("isolation_sensitivity"),
                fail_mode=_optional_field("isolation_fail_mode"),
            )
        except ValueError as exc:
            return refusal(
                422,
                "stt_invalid_request",
                {"error": str(exc)},
                upstream=type(exc).__name__,
            )

        # Read availability HERE and hand it to the dispatch, so the answer the
        # provider label and the dispatch both use is the SAME read (the module
        # caches anyway; passing it makes the route's view internally coherent).
        answer = await stt_availability()
        dispatch_path: str | None = (
            "provider_stt_radient"
            if effective_voice_lock.mode == "voiceprint"
            else (str(answer.get("path")) if answer.get("path") else None)
        )
        provider = path_provider_label(dispatch_path)
        transcribe_kwargs: dict[str, Any] = {
            "language": _optional_field("language"),
            "prompt": _optional_field("prompt"),
            "model": _optional_field("model"),
            "cleanup": requested_cleanup or default_cleanup,
            "availability": answer,
            "radient_transport": getattr(request.state, "radient_stt", None),
        }
        if effective_voice_lock.mode != "off":
            transcribe_kwargs["voice_lock"] = effective_voice_lock
            # `/api/transcribe` serves the attended mobile composer mic button.
            transcribe_kwargs["attended_composer"] = True
        try:
            outcome = await transcribe_audio(
                payload,
                media_type,
                **transcribe_kwargs,
            )
        except VoiceLockRejection as exc:
            return refusal(
                exc.status_code,
                exc.code,
                {"error": exc.detail, "code": exc.code},
                upstream=type(exc).__name__,
            )
        except SttBackendUnavailable as exc:
            # Defence in depth: availability said available a moment ago (or the
            # caller raced a cache expiry); the fixed sentence keeps the phone's
            # copy stable whatever the rung-level reason was.
            return refusal(
                503,
                "stt_unavailable",
                {
                    "error": "Voice input isn't available on this machine.",
                    "code": "stt_unavailable",
                },
                upstream=type(exc).__name__,
            )
        except APIError as exc:
            if isinstance(exc, FallbackSttAPIError):
                dispatch_path = exc.fallback_path
                provider = path_provider_label(dispatch_path)
                use_voiceprint = False
                source_exc = exc.original
            else:
                use_voiceprint = effective_voice_lock.mode == "voiceprint"
                source_exc = exc
            status, body = describe_stt_failure(
                source_exc,
                provider=provider,
                voiceprint=use_voiceprint,
                path=dispatch_path,
            )
            # A transport failure (no status) never reached the upstream: its own
            # sentence is the diagnostic and carries no body. A statused refusal
            # is named by the NUMBER only — its body can carry an account name.
            transport = source_exc.status_code is None
            return refusal(
                status,
                str(body.get("code") or "stt_upstream"),
                body,
                upstream=(
                    str(source_exc.status_code) if not transport else type(source_exc).__name__
                ),
                detail=str(source_exc) if transport else "",
            )
        except ValueError as exc:
            # A pre-admission refusal from the client's own validators (prompt
            # length, language shape): 422, the daemon's shape-refusal status.
            return refusal(
                422,
                "stt_invalid_request",
                {"error": str(exc)},
                upstream=type(exc).__name__,
            )
        except RuntimeError as exc:
            # A plain RuntimeError is OURS: the clients raise one only for a
            # server-side configuration fault (no Radient key) or an unforeseen
            # internal error; every upstream failure arrives typed (above).
            return refusal(
                500,
                "stt_internal",
                {"error": str(exc)},
                upstream=type(exc).__name__,
            )
        except Exception as exc:  # noqa: BLE001 — an unforeseen fault stays a 500
            logger.exception("mobile transcription failed unexpectedly")
            return refusal(
                500,
                "stt_internal",
                {"error": "Voice input failed unexpectedly."},
                upstream=type(exc).__name__,
            )
        response_body: dict[str, Any] = {
            "text": outcome.text,
            "provider": outcome.provider,
            "model": outcome.model,
            "path": outcome.path,
            "cleanup": outcome.cleanup,
            "raw_text": outcome.raw_text,
            "raw_unavailable": outcome.raw_unavailable,
            "language": outcome.language,
            "removed": [
                {
                    "start": span.start,
                    "end": span.end,
                    "kind": span.kind,
                    "token": span.token,
                }
                for span in outcome.removed
            ],
        }
        speaker_isolation = getattr(outcome, "speaker_isolation", None)
        if speaker_isolation is not None:
            response_body["speaker_isolation"] = speaker_isolation.to_dict()
        return JSONResponse(response_body)

    def _session_proxy_error(
        request: Request,
        *,
        action: str,
        status: int,
        code: str,
        message: str,
        upstream: str = "-",
        extra_log: str = "",
    ) -> Response:
        safe_code = _stt_log_text(code, limit=80) or "transcription_session_upstream"
        note_reason(request.scope, safe_code)
        logger.warning(
            "mobile transcription session %s refused: status=%s code=%s upstream=%s%s",
            action,
            status,
            safe_code,
            upstream,
            f" {extra_log}" if extra_log else "",
        )
        return JSONResponse(
            {"error": message, "code": safe_code},
            status_code=status,
            headers={"Cache-Control": "no-store"},
        )

    def _validated_chat_session_ref(raw: Any) -> str | None:
        if not isinstance(raw, str) or not raw.strip():
            return None
        from local_operator.session.attention import _SESSION_ID_RE

        candidate = raw.strip()
        return candidate if _SESSION_ID_RE.fullmatch(candidate) else None

    async def api_transcribe_session_create(request: Request) -> Response:
        """Start a long-form chunked transcription session via Radient."""
        denied = gate(request)
        if denied is not None:
            return denied

        max_create_body = 16 * 1024
        declared = (request.headers.get("content-length") or "").strip()
        if declared.isascii() and declared.isdigit() and int(declared) > max_create_body:
            return _session_proxy_error(
                request,
                action="create",
                status=413,
                code="payload_too_large",
                message="Request body exceeds the 16 KiB limit.",
            )
        raw_chunks = bytearray()
        async for chunk in request.stream():
            raw_chunks += chunk
            if len(raw_chunks) > max_create_body:
                return _session_proxy_error(
                    request,
                    action="create",
                    status=413,
                    code="payload_too_large",
                    message="Request body exceeds the 16 KiB limit.",
                )
        raw_body = bytes(raw_chunks)
        if not raw_body.strip():
            payload: dict[str, Any] = {}
        else:
            try:
                parsed = json.loads(raw_body)
            except ValueError:
                return _session_proxy_error(
                    request,
                    action="create",
                    status=400,
                    code="invalid_json",
                    message="Request body must be valid JSON.",
                )
            if not isinstance(parsed, dict):
                return _session_proxy_error(
                    request,
                    action="create",
                    status=400,
                    code="invalid_request",
                    message="Request body must be a JSON object.",
                )
            payload = parsed

        from local_operator.clients._http import APIError
        from local_operator.paths import config_dir
        from local_operator.stt import sessions as stt_sessions
        from local_operator.stt.cleanup import InvalidCleanupMode, configured_cleanup

        cfg_dir = config_dir()
        try:
            client = await stt_sessions.resolve_radient_session_client(cfg_dir)
        except stt_sessions.TranscriptionSessionUnavailableError as exc:
            return _session_proxy_error(
                request,
                action="create",
                status=exc.status_code,
                code=exc.code,
                message=exc.message,
            )

        requested_cleanup = payload.get("cleanup")
        remove_disfluencies = payload.get("remove_disfluencies")
        include_audio_events = payload.get("include_audio_events")
        effective_cleanup: str | None = (
            requested_cleanup.strip()
            if isinstance(requested_cleanup, str) and requested_cleanup.strip()
            else None
        )
        if (
            effective_cleanup is None
            and remove_disfluencies is None
            and include_audio_events is None
        ):
            effective_cleanup = await asyncio.to_thread(configured_cleanup, cfg_dir)

        header_idem = (request.headers.get("idempotency-key") or "").strip() or None
        body_idem = payload.get("idempotency_key")
        idempotency_key = (
            body_idem.strip() if isinstance(body_idem, str) and body_idem.strip() else header_idem
        )
        chat_session_id = _validated_chat_session_ref(
            payload.get("session_id") or payload.get("chat_session_id")
        )

        try:
            raw_provider = payload.get("provider")
            raw_model = payload.get("model")
            raw_language = payload.get("language")
            raw_vad_mode = payload.get("vad_mode")
            result = await stt_sessions.create_session(
                client,
                provider=raw_provider if isinstance(raw_provider, str) else None,
                model=raw_model if isinstance(raw_model, str) else None,
                language=raw_language if isinstance(raw_language, str) else None,
                vad_mode=raw_vad_mode if isinstance(raw_vad_mode, str) else None,
                cleanup=effective_cleanup,
                remove_disfluencies=remove_disfluencies,
                include_audio_events=include_audio_events,
                idempotency_key=idempotency_key,
                session_id=chat_session_id,
            )
        except (InvalidCleanupMode, ValueError) as exc:
            return _session_proxy_error(
                request,
                action="create",
                status=400,
                code="invalid_request",
                message=str(exc),
                upstream=type(exc).__name__,
            )
        except APIError as exc:
            status, code, message = stt_sessions.map_session_api_error(exc)
            return _session_proxy_error(
                request,
                action="create",
                status=status,
                code=code,
                message=message,
                upstream=(
                    str(exc.status_code) if exc.status_code is not None else type(exc).__name__
                ),
            )
        except Exception:  # noqa: BLE001 — unforeseen faults stay structured 500s
            logger.exception("mobile transcription session create failed unexpectedly")
            return _session_proxy_error(
                request,
                action="create",
                status=500,
                code="transcription_session_internal",
                message="Failed to start transcription session.",
            )

        status_code = 200 if result.get("idempotent") is True else 201
        return JSONResponse(result, status_code=status_code, headers={"Cache-Control": "no-store"})

    async def api_transcribe_session_chunk(request: Request) -> Response:
        """Append one complete container audio chunk to a Radient transcription session."""
        denied = gate(request)
        if denied is not None:
            return denied

        from local_operator.clients._http import APIError
        from local_operator.paths import config_dir
        from local_operator.stt import sessions as stt_sessions

        raw_session_id = str(request.path_params.get("session_id") or "")
        try:
            valid_id = stt_sessions.validate_transcription_session_id(raw_session_id)
        except ValueError as exc:
            return _session_proxy_error(
                request,
                action="chunk",
                status=400,
                code="invalid_session_id",
                message=str(exc),
            )

        upload_result, upload_refusal = await _read_transcription_session_chunk_upload(request)
        if upload_refusal is not None or upload_result is None:
            status, code, body = upload_refusal or (
                422,
                "audio_missing",
                {"error": "audio file is required", "code": "audio_missing"},
            )
            return _session_proxy_error(
                request,
                action="chunk",
                status=status,
                code=code,
                message=str(body.get("error") or "Invalid chunk upload."),
            )

        fields, filename, audio_bytes, media_type = upload_result
        raw_chunk_index = fields.get("chunk_index", "").strip()
        if not raw_chunk_index.isascii() or not raw_chunk_index.isdigit():
            return _session_proxy_error(
                request,
                action="chunk",
                status=422,
                code="invalid_request",
                message="chunk_index must be a non-negative integer.",
            )
        chunk_index = int(raw_chunk_index)

        idempotency_key = (
            fields.get("idempotency_key", "").strip()
            or (request.headers.get("idempotency-key") or "").strip()
        )
        if not idempotency_key:
            return _session_proxy_error(
                request,
                action="chunk",
                status=422,
                code="invalid_request",
                message="idempotency_key is required.",
            )

        chat_session_id = _validated_chat_session_ref(
            fields.get("chat_session_id") or fields.get("session_id")
        )

        cfg_dir = config_dir()
        try:
            client = await stt_sessions.resolve_radient_session_client(cfg_dir)
        except stt_sessions.TranscriptionSessionUnavailableError as exc:
            return _session_proxy_error(
                request,
                action="chunk",
                status=exc.status_code,
                code=exc.code,
                message=exc.message,
            )

        transport = getattr(request.state, "radient_stt", None)
        try:
            result = await stt_sessions.append_chunk(
                client,
                valid_id,
                file_path=filename,
                audio_bytes=audio_bytes,
                chunk_index=chunk_index,
                idempotency_key=idempotency_key,
                content_type=media_type,
                session_id=chat_session_id,
                post=transport.post if transport is not None else None,
            )
        except ValueError as exc:
            return _session_proxy_error(
                request,
                action="chunk",
                status=400,
                code="invalid_request",
                message=str(exc),
                upstream=type(exc).__name__,
            )
        except APIError as exc:
            status, code, message = stt_sessions.map_session_api_error(exc)
            return _session_proxy_error(
                request,
                action="chunk",
                status=status,
                code=code,
                message=message,
                upstream=(
                    str(exc.status_code) if exc.status_code is not None else type(exc).__name__
                ),
                extra_log=f"chunk_index={chunk_index} bytes={len(audio_bytes)} media={media_type}",
            )
        except Exception:  # noqa: BLE001 — unforeseen faults stay structured 500s
            logger.exception("mobile transcription session chunk failed unexpectedly")
            return _session_proxy_error(
                request,
                action="chunk",
                status=500,
                code="transcription_session_internal",
                message="Failed to upload transcription chunk.",
            )

        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    async def api_transcribe_session_complete(request: Request) -> Response:
        """Finalize a chunked transcription session and flush buffered trailing speech."""
        denied = gate(request)
        if denied is not None:
            return denied

        from local_operator.clients._http import APIError
        from local_operator.paths import config_dir
        from local_operator.stt import sessions as stt_sessions

        raw_session_id = str(request.path_params.get("session_id") or "")
        try:
            valid_id = stt_sessions.validate_transcription_session_id(raw_session_id)
        except ValueError as exc:
            return _session_proxy_error(
                request,
                action="complete",
                status=400,
                code="invalid_session_id",
                message=str(exc),
            )

        chat_session_id = _validated_chat_session_ref(
            request.query_params.get("chat_session_id") or request.query_params.get("session_id")
        )
        cfg_dir = config_dir()
        try:
            client = await stt_sessions.resolve_radient_session_client(cfg_dir)
        except stt_sessions.TranscriptionSessionUnavailableError as exc:
            return _session_proxy_error(
                request,
                action="complete",
                status=exc.status_code,
                code=exc.code,
                message=exc.message,
            )

        try:
            result = await stt_sessions.complete_session(
                client,
                valid_id,
                session_id=chat_session_id,
            )
        except ValueError as exc:
            return _session_proxy_error(
                request,
                action="complete",
                status=400,
                code="invalid_request",
                message=str(exc),
                upstream=type(exc).__name__,
            )
        except APIError as exc:
            status, code, message = stt_sessions.map_session_api_error(exc)
            return _session_proxy_error(
                request,
                action="complete",
                status=status,
                code=code,
                message=message,
                upstream=(
                    str(exc.status_code) if exc.status_code is not None else type(exc).__name__
                ),
            )
        except Exception:  # noqa: BLE001 — unforeseen faults stay structured 500s
            logger.exception("mobile transcription session complete failed unexpectedly")
            return _session_proxy_error(
                request,
                action="complete",
                status=500,
                code="transcription_session_internal",
                message="Failed to complete transcription session.",
            )

        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    async def api_transcribe_session_get(request: Request) -> Response:
        """Retrieve the current state and accumulated metadata of a transcription session."""
        denied = gate(request)
        if denied is not None:
            return denied

        from local_operator.clients._http import APIError
        from local_operator.paths import config_dir
        from local_operator.stt import sessions as stt_sessions

        raw_session_id = str(request.path_params.get("session_id") or "")
        try:
            valid_id = stt_sessions.validate_transcription_session_id(raw_session_id)
        except ValueError as exc:
            return _session_proxy_error(
                request,
                action="get",
                status=400,
                code="invalid_session_id",
                message=str(exc),
            )

        cfg_dir = config_dir()
        try:
            client = await stt_sessions.resolve_radient_session_client(cfg_dir)
        except stt_sessions.TranscriptionSessionUnavailableError as exc:
            return _session_proxy_error(
                request,
                action="get",
                status=exc.status_code,
                code=exc.code,
                message=exc.message,
            )

        try:
            result = await stt_sessions.get_session(client, valid_id)
        except ValueError as exc:
            return _session_proxy_error(
                request,
                action="get",
                status=400,
                code="invalid_request",
                message=str(exc),
                upstream=type(exc).__name__,
            )
        except APIError as exc:
            status, code, message = stt_sessions.map_session_api_error(exc)
            return _session_proxy_error(
                request,
                action="get",
                status=status,
                code=code,
                message=message,
                upstream=(
                    str(exc.status_code) if exc.status_code is not None else type(exc).__name__
                ),
            )
        except Exception:  # noqa: BLE001 — unforeseen faults stay structured 500s
            logger.exception("mobile transcription session get failed unexpectedly")
            return _session_proxy_error(
                request,
                action="get",
                status=500,
                code="transcription_session_internal",
                message="Failed to get transcription session.",
            )

        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    async def api_transcribe_session_cancel(request: Request) -> Response:
        """Cancel a chunked transcription session and release upstream buffers."""
        denied = gate(request)
        if denied is not None:
            return denied

        from local_operator.clients._http import APIError
        from local_operator.paths import config_dir
        from local_operator.stt import sessions as stt_sessions

        raw_session_id = str(request.path_params.get("session_id") or "")
        try:
            valid_id = stt_sessions.validate_transcription_session_id(raw_session_id)
        except ValueError as exc:
            return _session_proxy_error(
                request,
                action="cancel",
                status=400,
                code="invalid_session_id",
                message=str(exc),
            )

        cfg_dir = config_dir()
        try:
            client = await stt_sessions.resolve_radient_session_client(cfg_dir)
        except stt_sessions.TranscriptionSessionUnavailableError as exc:
            return _session_proxy_error(
                request,
                action="cancel",
                status=exc.status_code,
                code=exc.code,
                message=exc.message,
            )

        try:
            result = await stt_sessions.cancel_session(client, valid_id)
        except ValueError as exc:
            return _session_proxy_error(
                request,
                action="cancel",
                status=400,
                code="invalid_request",
                message=str(exc),
                upstream=type(exc).__name__,
            )
        except APIError as exc:
            status, code, message = stt_sessions.map_session_api_error(exc)
            return _session_proxy_error(
                request,
                action="cancel",
                status=status,
                code=code,
                message=message,
                upstream=(
                    str(exc.status_code) if exc.status_code is not None else type(exc).__name__
                ),
            )
        except Exception:  # noqa: BLE001 — unforeseen faults stay structured 500s
            logger.exception("mobile transcription session cancel failed unexpectedly")
            return _session_proxy_error(
                request,
                action="cancel",
                status=500,
                code="transcription_session_internal",
                message="Failed to cancel transcription session.",
            )

        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    async def api_voice_profiles_list(request: Request) -> Response:
        """List enrolled Radient Voice Lock profiles alongside live ``stt.voice_lock.*`` state.

        Strictly person-scoped (RFC §5.1 / B1): resolves a personal OAuth token
        via :func:`_mobile_voice_lock_radient_client` and never accepts org API
        keys. Mobile clients use this to check whether a profile exists, read
        sample count/limits, and offer adding a phone-microphone sample.
        """
        denied = gate(request)
        if denied is not None:
            return denied

        from local_operator.clients._http import APIError
        from local_operator.paths import config_dir
        from local_operator.stt.voice_lock import (
            CODE_PERSONAL_AUTH_REQUIRED,
            configured_voice_lock,
        )

        cfg_dir = config_dir()
        voice_lock = await asyncio.to_thread(configured_voice_lock, cfg_dir)
        client, auth_refusal = await _mobile_voice_lock_radient_client(cfg_dir)
        if auth_refusal is not None or client is None:
            status, code, body = auth_refusal or (
                403,
                CODE_PERSONAL_AUTH_REQUIRED,
                {
                    "error": "Personal Radient authentication is required.",
                    "code": CODE_PERSONAL_AUTH_REQUIRED,
                },
            )
            note_reason(request.scope, code)
            logger.warning(
                "mobile voice-profiles list refused: status=%s code=%s",
                status,
                code,
            )
            return JSONResponse(body, status_code=status, headers={"Cache-Control": "no-store"})

        try:
            result = await asyncio.to_thread(client.list_voice_profiles)
        except APIError as exc:
            status, code, body = _voice_profile_api_error_response(exc)
            safe_code = _stt_log_text(code, limit=80) or "voice_profile_upstream"
            note_reason(request.scope, safe_code)
            logger.warning(
                "mobile voice-profiles list upstream refusal: status=%s code=%s upstream=%s",
                status,
                safe_code,
                exc.status_code if exc.status_code is not None else type(exc).__name__,
            )
            return JSONResponse(body, status_code=status, headers={"Cache-Control": "no-store"})
        except Exception:  # noqa: BLE001 — unforeseen faults stay structured 500s
            logger.exception("mobile voice-profiles list failed unexpectedly")
            note_reason(request.scope, "voice_profile_internal")
            return JSONResponse(
                {
                    "error": "Failed to load voice profiles.",
                    "code": "voice_profile_internal",
                },
                status_code=500,
                headers={"Cache-Control": "no-store"},
            )

        raw_profiles = result.get("profiles") if isinstance(result, dict) else None
        profiles = list(raw_profiles) if isinstance(raw_profiles, list) else []
        raw_max = result.get("max_samples_per_profile") if isinstance(result, dict) else None
        max_samples = (
            raw_max
            if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0
            else VOICE_PROFILE_DEFAULT_MAX_SAMPLES
        )
        return JSONResponse(
            {
                "profiles": profiles,
                "voice_lock": {
                    "mode": voice_lock.mode,
                    "profile_id": voice_lock.profile_id,
                    "sensitivity": voice_lock.sensitivity,
                },
                "max_samples_per_profile": max_samples,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def api_voice_profile_add_sample(request: Request) -> Response:
        """Append one phone-microphone calibration clip to a Radient Voice Lock profile.

        Validates ``profile_id`` strictly (preventing path traversal), parses a
        single audio part strictly in bounded RAM (10 MiB hard ceiling, zero
        ``/tmp`` rollover per RFC §5.2 B4), verifies normalized MIME type against
        :data:`STT_MIME_ALLOWLIST`, resolves personal OAuth (never org API keys),
        and forwards to ``RadientClient.add_voice_profile_sample``.
        """
        denied = gate(request)
        if denied is not None:
            return denied

        profile_id = str(request.path_params.get("profile_id") or "")
        if not VOICE_PROFILE_ID_RE.fullmatch(profile_id):
            note_reason(request.scope, "invalid_profile_id")
            return JSONResponse(
                {
                    "error": "Invalid voice profile identifier.",
                    "code": "invalid_profile_id",
                },
                status_code=400,
                headers={"Cache-Control": "no-store"},
            )

        upload_result, upload_refusal = await _read_voice_profile_sample_upload(request)
        if upload_refusal is not None or upload_result is None:
            status, code, body = upload_refusal or (
                422,
                "audio_missing",
                {"error": "audio file is required", "code": "audio_missing"},
            )
            note_reason(request.scope, code)
            logger.warning(
                "mobile voice-profile sample upload refused: status=%s code=%s",
                status,
                code,
            )
            return JSONResponse(body, status_code=status, headers={"Cache-Control": "no-store"})

        filename, payload, media_type = upload_result

        from local_operator.clients._http import APIError
        from local_operator.paths import config_dir
        from local_operator.stt.voice_lock import CODE_PERSONAL_AUTH_REQUIRED

        cfg_dir = config_dir()
        client, auth_refusal = await _mobile_voice_lock_radient_client(cfg_dir)
        if auth_refusal is not None or client is None:
            status, code, body = auth_refusal or (
                403,
                CODE_PERSONAL_AUTH_REQUIRED,
                {
                    "error": "Personal Radient authentication is required.",
                    "code": CODE_PERSONAL_AUTH_REQUIRED,
                },
            )
            note_reason(request.scope, code)
            logger.warning(
                "mobile voice-profile sample auth refused: status=%s code=%s",
                status,
                code,
            )
            return JSONResponse(body, status_code=status, headers={"Cache-Control": "no-store"})

        try:
            result = await asyncio.to_thread(
                client.add_voice_profile_sample,
                profile_id,
                filename=filename,
                audio_bytes=payload,
                content_type=media_type,
            )
        except ValueError as exc:
            note_reason(request.scope, "invalid_profile_id")
            return JSONResponse(
                {"error": str(exc), "code": "invalid_profile_id"},
                status_code=400,
                headers={"Cache-Control": "no-store"},
            )
        except APIError as exc:
            status, code, body = _voice_profile_api_error_response(exc)
            safe_code = _stt_log_text(code, limit=80) or "voice_profile_upstream"
            note_reason(request.scope, safe_code)
            logger.warning(
                "mobile voice-profile sample upstream refusal: status=%s code=%s "
                "upstream=%s bytes=%s media=%s",
                status,
                safe_code,
                exc.status_code if exc.status_code is not None else type(exc).__name__,
                len(payload),
                media_type,
            )
            return JSONResponse(body, status_code=status, headers={"Cache-Control": "no-store"})
        except Exception:  # noqa: BLE001 — unforeseen faults stay structured 500s
            logger.exception("mobile voice-profile sample upload failed unexpectedly")
            note_reason(request.scope, "voice_profile_internal")
            return JSONResponse(
                {
                    "error": "Failed to add voice profile sample.",
                    "code": "voice_profile_internal",
                },
                status_code=500,
                headers={"Cache-Control": "no-store"},
            )

        return JSONResponse({"profile": result}, headers={"Cache-Control": "no-store"})

    # --- projects ---------------------------------------------------------
    #
    # The phone's read-write surface over the project store
    # (:mod:`local_operator.mobile.projects`). It mirrors the desktop route
    # family on purpose — the same key resolution, the same refusal statuses
    # and machine codes, and the desktop's own wire models — so the phone and
    # the desktop cannot describe one project differently. The store is the
    # ``project`` tool's own store: every handler reads it fresh per call and
    # runs it off-loop, because a registry call touches the filesystem (and,
    # for the live-session counts, the runtime record directory).

    async def _project_body(request: Request) -> dict[str, Any] | None:
        """The JSON object a project write carries, or None when unreadable."""
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return None
        return body if isinstance(body, dict) else None

    async def _project_call(
        fn: Callable[..., dict[str, Any]],
        *args: Any,
        etag_request: Request | None = None,
    ) -> Response:
        """Run one project-store call off-loop; a refusal answers its JSON body."""
        try:
            payload = await asyncio.to_thread(fn, *args)
        except mobile_projects.ProjectRouteError as exc:
            # `extra` is empty for every refusal but `project_done_incomplete`
            # (its `incomplete` names), so the common body stays {error, code}.
            # `extra` is spread FIRST so it can never clobber `error`/`code`.
            return JSONResponse(
                {**exc.extra, "error": exc.message, "code": exc.code}, status_code=exc.status
            )
        if etag_request is not None:
            return _etag_json_response(etag_request, payload)
        return JSONResponse(payload)

    async def api_projects(request: Request) -> Response:
        """Every project as a summary, in the board's own order — status rank,
        then freshest — which is what both the list and the status-grouped
        board render, so the two views cannot order one store differently."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        return await _project_call(mobile_projects.list_payload, config_dir(), etag_request=request)

    async def api_project_create(request: Request) -> Response:
        """Create one project from ``{name, description?, status?, tags?}``.

        A phone-created project starts UNLINKED (the desktop create body
        carries no sessions either): linking is the tool's or the UI's
        deliberate next act, never a side effect of creation.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _project_body(request)
        if body is None:
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        from local_operator.paths import config_dir

        return await _project_call(mobile_projects.create_payload, config_dir(), body)

    async def api_project(request: Request) -> Response:
        """One project plus its linked sessions — the detail sheet's read.

        Composed by ``build_project_view`` — the same function the tool's
        ``show`` and the desktop route read — so the phone's per-session rows
        (state, subagents, todos) cannot disagree with the other surfaces.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        return await _project_call(
            mobile_projects.detail_payload, config_dir(), str(request.path_params["key"])
        )

    async def api_project_patch(request: Request) -> Response:
        """A partial edit: only the keys the caller sent are touched.

        The body is the desktop ``PATCH`` vocabulary (dates, estimate, status,
        progress…); the tri-state ``""``-clears-a-date rule lives in the same
        edit model both surfaces construct.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _project_body(request)
        if body is None:
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        from local_operator.paths import config_dir

        return await _project_call(
            mobile_projects.patch_payload, config_dir(), str(request.path_params["key"]), body
        )

    async def api_project_delete(request: Request) -> Response:
        """Delete one project, confirmed by repeating its NAME in the body.

        The name — not the id — is what the operator sees and can type; a
        mismatch is refused rather than treated as a silent success.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _project_body(request)
        if body is None:
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        from local_operator.paths import config_dir

        return await _project_call(
            mobile_projects.delete_payload, config_dir(), str(request.path_params["key"]), body
        )

    async def api_project_milestone(request: Request) -> Response:
        """Add-or-update one milestone; ``completed`` is the detail sheet's toggle."""
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _project_body(request)
        if body is None:
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        from local_operator.paths import config_dir

        return await _project_call(
            mobile_projects.milestone_payload, config_dir(), str(request.path_params["key"]), body
        )

    async def api_project_milestone_remove(request: Request) -> Response:
        """Remove one milestone by name."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        return await _project_call(
            mobile_projects.milestone_remove_payload,
            config_dir(),
            str(request.path_params["key"]),
            str(request.path_params["name"]),
        )

    async def api_project_link(request: Request) -> Response:
        """Link one session id to a project."""
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _project_body(request)
        if body is None:
            return JSONResponse({"error": "request body must be an object"}, status_code=400)
        from local_operator.paths import config_dir

        return await _project_call(
            mobile_projects.link_payload, config_dir(), str(request.path_params["key"]), body
        )

    async def api_project_unlink(request: Request) -> Response:
        """Unlink one session id from a project."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        return await _project_call(
            mobile_projects.unlink_payload,
            config_dir(),
            str(request.path_params["key"]),
            str(request.path_params["session_id"]),
        )

    # -- push device registry (push/ack-sync S4, ADR 0006 §3.1) -----------------

    async def _push_call(fn: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any) -> Response:
        """Run one registry call off-loop; a refusal answers its JSON body.

        ``mobile_push_devices``' refusals are typed, and the ORDER below is the
        contract: a state refusal (revoked/unpaired/absent) carries its own
        status and a machine-readable ``code``, the plain payload refusal is the
        422 the sibling routes answer, and a store that cannot be read or written
        is an internal fault (500) whose sentence names it — never a silent empty
        registry.

        ``**kwargs`` exists for the credential facts a route reads off the request
        rather than out of the body (``register``'s ``credential_expires_at``):
        they are per-call evidence, so they cannot live in the stored body shape.
        """
        try:
            payload = await asyncio.to_thread(fn, *args, **kwargs)
        except mobile_push_devices.PushDeviceStateRefusal as exc:
            return JSONResponse(
                {"code": exc.code, "error": exc.message}, status_code=exc.status_code
            )
        except mobile_push_devices.PushDeviceRefusal as exc:
            return JSONResponse({"error": exc.message}, status_code=422)
        except (mobile_push_devices.PushRegistryCorrupt, OSError) as exc:
            # One warning per refusal: uvicorn runs at ``log_level="warning"``
            # and a corrupt store refuses every registry route until someone
            # repairs the file — a standing state that must leave a trace
            # (review round 1, M3). No ``exc_info``: the refusal's sentence IS
            # the diagnosis, and a retrying phone must not add a traceback per
            # attempt.
            store = mobile_push_devices.store_path(args[0]) if args else "unknown store"
            return _push_fault(store, exc)
        return JSONResponse(payload)

    def _push_fault(store: Path | str, exc: Exception) -> Response:
        """The one 500 every unreadable-store refusal answers, and the one log line.

        Shared because two paths reach it: a registry call (``_push_call``) and
        the operators-only gate (``_push_operator_gate``), which reads the same
        store to check the key.
        """
        logger.warning("push device registry refused an operation at %s: %s", store, exc)
        return JSONResponse({"error": str(exc)[:300]}, status_code=500)

    async def _push_operator_gate(request: Request, config_dir: Path) -> Response | None:
        """None = this caller is the machine's own operator surface.

        THE ONLY PLACE THE OPERATOR DISTINCTION IS MADE, and the reason is the
        way a phone's request can reach this daemon at all (ADR 0006 §4 round 4
        B1). The daemon is loopback-only, so a device cannot address it directly:
        every device request arrives through the tunnel gateway, which REBUILDS
        the request headers from a fixed allowlist of presentation headers
        (``local_operator/tunnels/gateway.py``), so a header of our choosing
        cannot survive that hop — and a device that somehow managed to send one
        still would not have the value, because the key is minted on this machine
        and is never given to a device.

        Neither half is trusted alone: the transport property is what makes the
        header unforgeable from outside, and the key is what keeps the route
        honest if a future gateway ever forwards more than it does today. The
        limit this does NOT close is stated in ``push_devices``' module docstring:
        another process on THIS machine can read the key. It could also rewrite
        the store file, so the key is not a boundary against it, and the direction
        that matters — a device restoring its own revoked state — is closed.
        """
        try:
            allowed = await asyncio.to_thread(
                mobile_push_devices.verify_operator_key,
                config_dir,
                request.headers.get(mobile_push_devices.OPERATOR_KEY_HEADER),
            )
        except (mobile_push_devices.PushRegistryCorrupt, OSError) as exc:
            # NOT the machine_only refusal: a store this process cannot read is a
            # fault, and "a device cannot restore itself" would be a false
            # sentence for it.
            return _push_fault(mobile_push_devices.store_path(config_dir), exc)
        if allowed:
            return None
        return JSONResponse(
            {
                "code": mobile_push_devices.MACHINE_ONLY_CODE,
                "error": mobile_push_devices.MACHINE_ONLY_MESSAGE,
            },
            status_code=403,
        )

    def presented_cookie_expiry(request: Request) -> int | None:
        """The expiry the request's own cookie carries, or ``None`` when it has none.

        ``None`` covers three cases that a caller must not distinguish between: no
        cookie at all, a daemon with no password configured (nothing can verify a
        cookie then), and a cookie that does not verify. None of them is evidence
        of a lapse, and none of them may be read as one.
        """
        if not daemon.password:
            return None
        return cookie_expiry(request.cookies.get(COOKIE_NAME), daemon.password)

    async def _note_device_credential(request: Request, config: Path) -> dict[str, Any] | None:
        """Apply ONE authenticated request's credential evidence to ITS device.

        ADR §4 rule 2's evaluation, and the relay is where it lives because the
        relay is the only component that sees the ``lop_mobile`` cookie. The two
        headers are the proof and the claim (``X-Lop-Device`` names the
        ``install_id``; ``X-Lop-Device-Key`` carries the key minted for that device
        at registration), and ``push_devices.note_credential`` is the rule.

        WHY THE EARLY RETURN IS LOAD-BEARING, and the reason this is not simply a
        call: a request WITHOUT the key moves no device's state, so this returns
        before reading the cookie or the store at all. The registry is a file on
        the request path of the three push routes, and a key-less caller (the desktop
        app, the CLI, a paired harness — all of which hold the computer's cookie
        and none of which is a device) must not pay a disk read for evidence it
        cannot supply. It is also what makes the discrimination testable at all:
        the key-less branch has no write to reach.

        Blocking file IO goes through ``asyncio.to_thread`` for the same reason
        ``_push_call`` does: this daemon serves a 2 s SSE repaint loop, and a
        registry write on the event loop is a stall every streamed session feels.

        Returns what moved, or ``None`` — the return is not used by the routes
        (a credential evaluation never fails a request: a device whose report
        cannot be recorded still gets its sessions), it exists so the caller and
        the loopback drive can tell an evaluation apart from a no-op.
        """
        install_id = request.headers.get(mobile_push_devices.DEVICE_HEADER)
        device_key = request.headers.get(mobile_push_devices.DEVICE_KEY_HEADER)
        if not install_id or not device_key:
            return None
        presented = presented_cookie_expiry(request)
        if presented is None:
            # Nothing a request can present: it is authenticated off something
            # other than a cookie (a test client with a stubbed gate), and an
            # absent presented expiry is not evidence of a lapse.
            return None
        try:
            return await asyncio.to_thread(
                mobile_push_devices.note_credential,
                config,
                install_id=install_id,
                device_key=device_key,
                credential_expires_at=presented,
            )
        except (mobile_push_devices.PushRegistryCorrupt, OSError) as exc:
            # Logged and swallowed, deliberately, and it is NOT the refusal path:
            # delivery state is a side effect of a request that is otherwise
            # entitled to succeed, so a store this process cannot read must not
            # cost a phone its session list. The lapse keeps standing in the store
            # until the next request that can write it.
            logger.warning(
                "push credential not recorded at %s: %s",
                mobile_push_devices.store_path(config),
                exc,
            )
            return None

    async def api_push_register(request: Request) -> Response:
        """Record this phone's registration; idempotent on (install_id, platform).

        The body is the app's register contract (ADR 0006 §3.1). ``token`` is
        validated and deliberately dropped: the machine stores no push token
        (§4 — the cloud's registry is where tokens live), and the forward step
        that would hand it to the cloud is future work (S7); the store module
        carries the full citation. The response also mints and returns this
        device's ``device_key``, once per call — see ``push_devices.register``.

        TWO WRITES, IN THIS ORDER, and the order is the design:

        1. ``_note_device_credential`` — the credential evidence, evaluated
           BEFORE the registration overwrites the key. A re-registering app
           presents the key it still holds, which is the one on the row at this
           moment; evaluating afterwards would compare the NEW key against an
           OLD header and silently move nothing.
        2. ``register``, with the expiry the request PRESENTED (ADR §4 rule 2,
           round 7 Q-F15 / R8-m1: the registering row is the device that held the
           cookie, and ``/login`` knows no device). Register is also the act that
           clears a lapse, so a row that step 1 marked ``expired`` does not stay
           marked: the marker goes, and what is left is the honest answer about
           the expiry that was presented — which is NOT automatically "live"
           (review round 1, AR-6, against an earlier sentence here that claimed
           it was). A cookie accepted inside ``auth._SKEW_S`` is already past its
           own expiry, so register stores that past instant and
           ``credential_live_at`` answers not-live for it. That is the correct
           reading rather than a wart: the phone's credential really is dead, it
           simply has not noticed, and the next register after a fresh login
           writes a live expiry.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            body: object = await request.json()
        except (ValueError, UnicodeDecodeError):
            body = None
        from local_operator.paths import config_dir

        config = config_dir()
        await _note_device_credential(request, config)
        response = await _push_call(
            mobile_push_devices.register,
            config,
            body,
            credential_expires_at=presented_cookie_expiry(request),
        )
        await _forward_registration(body, response)
        lane = daemon.push_lane
        if response.status_code == 200 and lane is not None:
            # Old clients ignore the additive field. Only the authoritative
            # bound emit transport may supply it: local registry IDs do not
            # identify the computer in attention/completion pushes. A stale or
            # disarmed lane deliberately leaves it absent, never guessed.
            handle = await asyncio.to_thread(lane.transport.registration_computer_handle)
            if handle is not None:
                response = JSONResponse(
                    {**json.loads(bytes(response.body)), "computer_handle": handle}
                )
        return response

    async def _forward_registration(body: object, response: Response) -> None:
        """S7's register forward (ADR §3.2 literal 1), scheduled, never awaited.

        Only after the LOCAL register succeeded — a refused or malformed body
        was already answered and must not reach the cloud — and only on an
        armed lane. The token is read from the validated request body and handed
        to the forward task; it is still never written on this machine (ADR §4).
        The app's response does not wait on the cloud (SESSION-PUSH §4.5).
        """
        lane = daemon.push_lane
        if lane is None or response.status_code != 200 or not isinstance(body, dict):
            return
        try:
            local = json.loads(bytes(response.body))
        except ValueError:
            return
        if not isinstance(local, dict):
            return
        device = {
            "device_id": local.get("device_id"),
            "platform": body.get("platform"),
            "environment": body.get("environment"),
            "app_version": body.get("app_version"),
            "push_token": body.get("token"),
            "registered_at": local.get("registered_at"),
        }
        # Off the loop (review round 1 on #3875, R1): ``register_rows`` takes
        # ``PushLane.lock`` and re-reads the registry file, and this route runs
        # on the daemon's event loop — a lock wait here would stall every
        # mobile stream, not just this register. The heartbeat no longer holds
        # that lock across its HTTP call either, so the wait is a local read.
        try:
            rows = await asyncio.to_thread(lane.register_rows)
        except Exception:  # noqa: BLE001 — a report fault must not cost the forward
            logger.warning("push register: credential block unavailable", exc_info=True)
            rows = []
        lane.transport.schedule_register_forward(device, rows)

    async def api_push_devices(request: Request) -> Response:
        """The devices registered for this computer — what Settings renders."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        config = config_dir()
        await _note_device_credential(request, config)
        return await _push_call(mobile_push_devices.list_devices, config)

    async def api_push_device_delete(request: Request) -> Response:
        """REVOKE one device by id — any device in this registry, not just ours.

        A tombstone, not a removal (``push_devices.revoke`` carries the ADR §4
        citation): the row stays with ``revoked_at`` so the register route can
        refuse it, which is what makes the revoke stick for the same
        ``install_id``. There is no per-device caller identity to scope by (the
        cookie is the operator's, one for the whole computer), and the
        stolen-phone case (ADR §4) needs one device able to revoke another. An id
        the registry does not hold stays ``{"ok": true}``: the app retries this on
        sign-out, and a retry after a successful revoke must not read as a
        failure.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        config = config_dir()
        await _note_device_credential(request, config)
        return await _push_call(
            mobile_push_devices.revoke,
            config,
            str(request.path_params["device_id"]),
        )

    async def api_push_device_unrevoke(request: Request) -> Response:
        """Clear a revoke or unpair marker — THE MACHINE'S OPERATOR ONLY (ADR §4).

        THE WAY BACK IS NOT A DEVICE OPERATION (round 4 B1). A phone's requests
        travel through the machine's relay, so a revoked phone holding a live
        cookie could otherwise clear its own tombstone and be Live again without
        the password — the ADR's own named worst failure, undone by the device it
        exists to refuse. ``_push_operator_gate`` is what makes this route the
        machine's; a device session gets the refusal the app renders.

        Clears every RESTORABLE marker the row carries — ``revoked_at`` and/or
        ``unpaired_at``, different states with different refusals — and restores
        no token: the device must register again, which needs a live credential.
        ``expired_at`` is deliberately outside this route: a lapse is not a decision
        about the device and signing in again is what clears it.
        ``push_devices.unrevoke`` carries the full reasoning, including why the
        operator's result line names only the strongest marker it cleared.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        config = config_dir()
        machine_only = await _push_operator_gate(request, config)
        if machine_only is not None:
            return machine_only
        return await _push_call(
            mobile_push_devices.unrevoke,
            config,
            str(request.path_params["device_id"]),
        )

    # -- notification sounds for the paired phone (notification-sounds C5) ------
    #
    # WHY HERE AND NOT C2's ROUTER (addendum 2 §2.3): ``/v1/notification-sounds*``
    # is ``require_desktop`` — the desktop bearer, which a phone never holds. The
    # phone reaches this daemon (directly, or through the tunnel gateway), whose
    # one auth model is the paired cookie, so every route below sits behind
    # ``gate``. The rows come from ``notifications.catalog_view``, the builder the
    # desktop list also uses, so the two surfaces cannot disagree about which
    # sounds exist.

    async def api_notification_sounds(request: Request) -> Response:
        """Every sound the phone may fetch, plus the computer's selection.

        ``no-store``: the list changes whenever a sound is added, renamed or
        selected (on any surface), and a cached list would make the phone
        prefetch yesterday's selection.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.notifications import catalog_view

        payload = await asyncio.to_thread(catalog_view.phone_listing)
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    async def api_notification_sound_audio(request: Request) -> Response:
        """One sound's WAV bytes, by id, IF ``?sha=`` names exactly those bytes.

        The phone caches by sha and names the file after it (``c_<sha16>.wav``),
        so it asks for the sha it expects. A sha that does not match the bytes
        the id holds right now is a 404, never the current bytes: a stale
        prefetch (the sound was replaced since the list was read) must not cache
        new bytes under an old name. That match is also what makes the reply
        content-addressed, so it is ``immutable`` for a year with ``ETag`` = sha,
        exactly the policy ``api_session_sound`` uses for its digests.

        Unity gain (the stored/decoded file), never the computer's volume: the
        phone plays at its own notification volume (design §3.6). ``{id}`` is
        looked up in the catalog or the custom index and never reaches a path.
        """
        denied = gate(request)
        if denied is not None:
            return _sound_response(denied)
        sound_id = str(request.path_params["sound_id"])
        expected = request.query_params.get("sha", "")
        if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            return _sound_response(
                JSONResponse(
                    {"error": "bad sha"}, status_code=400, headers={"Cache-Control": "no-store"}
                )
            )
        from local_operator.notifications import catalog_view

        try:
            found = await asyncio.to_thread(catalog_view.phone_audio, sound_id)
        except OSError:
            logger.warning("notification sound %s could not be read", sound_id, exc_info=True)
            found = None
        if found is None or found[1] != expected:
            return _sound_response(
                JSONResponse(
                    {"error": "no such sound"},
                    status_code=404,
                    headers={"Cache-Control": "no-store"},
                )
            )
        data, sha = found
        etag = f'"{sha}"'
        headers = {"Cache-Control": "public, max-age=31536000, immutable", "ETag": etag}
        inm = request.headers.get("if-none-match", "")
        if any(tag.strip().removeprefix("W/") == etag for tag in inm.split(",")):
            return _sound_response(Response(status_code=304, headers=headers))
        return _sound_response(_ranged_media_response(request, data, "audio/wav", headers))

    async def api_notification_sounds_cached(request: Request) -> Response:
        """``PUT {shas: ["c_<sha16>", …]}``: the custom sounds THIS phone holds.

        The cookie proves the caller is paired; ``X-Lop-Device`` +
        ``X-Lop-Device-Key`` prove WHICH device it is, which is what the
        per-device ``sound_custom_ready`` bit needs (``push_devices.
        note_sound_cache`` carries the reasoning). Same-origin is enforced by
        ``gate`` for this mutation, like every other.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        try:
            body: object = await request.json()
        except (ValueError, UnicodeDecodeError):
            body = None
        if not isinstance(body, dict) or set(body) != {"shas"}:
            return JSONResponse({"error": 'body must be {"shas": [...]}'}, status_code=422)
        from local_operator.paths import config_dir

        config = config_dir()
        await _note_device_credential(request, config)
        return await _push_call(
            mobile_push_devices.note_sound_cache,
            config,
            install_id=request.headers.get(mobile_push_devices.DEVICE_HEADER),
            device_key=request.headers.get(mobile_push_devices.DEVICE_KEY_HEADER),
            stems=body["shas"],
        )

    # -- library --------------------------------------------------------------
    #
    # Transport only: every handler below calls ``local_operator.mobile.library``
    # which projects the shared service with ``display=True``. The module is
    # imported per handler (not at module scope) so an older build without it
    # still serves its whole route table — the same laziness the projects and
    # schedules handlers use for server-tier imports.

    async def _library_call(name: str, *args: Any) -> Response:
        from local_operator.mobile import library as mobile_library

        try:
            payload = await asyncio.to_thread(getattr(mobile_library, name), *args)
        except mobile_library.LibraryRouteError as error:
            return JSONResponse(
                {"error": error.message, "code": error.code}, status_code=error.status
            )
        if isinstance(payload, Response):
            return payload
        return JSONResponse(payload)

    async def _library_body(request: Request) -> dict[str, Any] | None:
        try:
            body = await request.json()
        except ValueError:
            return None
        return body if isinstance(body, dict) else None

    async def api_library_list(request: Request) -> Response:
        """One list frame. The server sorts and filters; the phone groups."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        return await _library_call("list_payload", config_dir(), dict(request.query_params))

    async def api_library_facets(request: Request) -> Response:
        """Counts, tags and build state without a page of rows."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        return await _library_call("facets_payload", config_dir())

    async def api_library_detail(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        return await _library_call(
            "detail_payload", config_dir(), str(request.path_params["asset_id"])
        )

    async def api_library_patch(request: Request) -> Response:
        """Editable metadata: name, description, favorite, locked, archived."""
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _library_body(request)
        if body is None:
            return JSONResponse(
                {"error": "request body must be an object", "code": "bad_body"},
                status_code=400,
            )
        from local_operator.paths import config_dir

        return await _library_call(
            "patch_payload",
            config_dir(),
            str(request.path_params["asset_id"]),
            body,
        )

    async def api_library_tags(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        return await _library_call("tags_payload", config_dir())

    async def api_library_tag_create(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _library_body(request)
        if body is None:
            return JSONResponse(
                {"error": "request body must be an object", "code": "bad_body"},
                status_code=400,
            )
        from local_operator.paths import config_dir

        return await _library_call("create_tag_payload", config_dir(), body)

    async def api_library_tag_patch(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _library_body(request)
        if body is None:
            return JSONResponse(
                {"error": "request body must be an object", "code": "bad_body"},
                status_code=400,
            )
        from local_operator.paths import config_dir

        return await _library_call(
            "rename_tag_payload",
            config_dir(),
            str(request.path_params["tag_id"]),
            body,
        )

    async def api_library_tag_merge(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _library_body(request)
        if body is None:
            return JSONResponse(
                {"error": "request body must be an object", "code": "bad_body"},
                status_code=400,
            )
        from local_operator.paths import config_dir

        return await _library_call(
            "merge_tag_payload",
            config_dir(),
            str(request.path_params["tag_id"]),
            body,
        )

    async def api_library_set_tags(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _library_body(request)
        if body is None:
            return JSONResponse(
                {"error": "request body must be an object", "code": "bad_body"},
                status_code=400,
            )
        from local_operator.paths import config_dir

        return await _library_call(
            "set_tags_payload",
            config_dir(),
            str(request.path_params["asset_id"]),
            body,
        )

    async def api_library_chat(request: Request) -> Response:
        """Record an asset↔session link AFTER the phone created the session."""
        denied = gate(request)
        if denied is not None:
            return denied
        body = await _library_body(request)
        if body is None:
            return JSONResponse(
                {"error": "request body must be an object", "code": "bad_body"},
                status_code=400,
            )
        from local_operator.paths import config_dir

        return await _library_call(
            "chat_payload",
            config_dir(),
            str(request.path_params["asset_id"]),
            body,
        )

    async def api_library_chat_clear(request: Request) -> Response:
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        return await _library_call(
            "clear_chat_payload", config_dir(), str(request.path_params["asset_id"])
        )

    def _library_response_headers(ref: Any, *, download: bool) -> dict[str, str]:
        """Policy for one content response, applied to errors by omission.

        ``nosniff`` is non-negotiable: the service's ``content_type`` comes from
        the classifier, never from the bytes, so a ``.txt`` holding HTML must
        render as text. ``inline`` (the default) is what makes a tap open the
        file in the phone's viewer; ``?download=1`` asks the browser to save it.
        HTML is additionally sandboxed by a response CSP: inline HTML from this
        same origin would otherwise run script with the relay's cookies, which
        is the one class of asset this route must not turn into a page.
        """
        from urllib.parse import quote

        name = (ref.name or "asset").replace("\r", "").replace("\n", "")
        ascii_name = (
            "".join(
                character
                for character in name
                if character not in '"\\' and 31 < ord(character) < 127
            )
            or "asset"
        )
        disposition = "attachment" if download else "inline"
        headers = {
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": (
                f'{disposition}; filename="{ascii_name}"; '
                f"filename*=UTF-8''{quote(name, safe='')}"
            ),
            "Cross-Origin-Resource-Policy": "same-origin",
        }
        content_type = (ref.content_type or "").lower()
        if content_type in ("text/html", "application/xhtml+xml"):
            headers["Content-Security-Policy"] = "sandbox"
        elif content_type in ("image/svg+xml", "image/svg"):
            # SVG is a document that can carry script. CSP sandbox neutralises
            # it on a direct navigation, and `default-src 'none'` denies every
            # subresource it might try to load; keeping the disposition inline
            # preserves the phone's image preview (an <img> never executes it).
            headers["Content-Security-Policy"] = "sandbox; default-src 'none'"
        if getattr(ref, "remote", False):
            # Another device's file, already typed by ``mobile.library._as_served``:
            # the phone opens it top-level on this origin (``target=_blank``), so it
            # is sandboxed whatever its type (#3872 R3-1).
            headers["Content-Security-Policy"] = "sandbox; default-src 'none'"
        if download:
            headers["Cache-Control"] = "no-store"
        else:
            headers["Cache-Control"] = "private, max-age=300"
        return headers

    async def api_library_waveform(request: Request) -> Response:
        """One audio asset's waveform payload, through the library service.

        A PROXY, not a decoder: ``library.service.waveform`` owns the two sources
        of truth (a digest-backed asset's sidecar, a path-backed asset's one
        bounded decode cached under ``cache/library/peaks``) and its refusals are
        the ordinary 404s ``_library_call`` already maps. ``no-store`` for the same
        reason the session route is: a re-indexed asset may change its peaks, and
        a player must not draw an envelope the audio no longer has.
        """
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        response = await _library_call(
            "waveform_payload", config_dir(), str(request.path_params["asset_id"])
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    async def api_library_bytes(request: Request) -> Response:
        """One asset's bytes. Addressed by id, Range-capable, never a path."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        config = config_dir()
        try:
            from local_operator.mobile import library as mobile_library

            ref = await asyncio.to_thread(
                mobile_library.content_ref, config, str(request.path_params["asset_id"])
            )
        except Exception as error:  # noqa: BLE001 - mapped below
            from local_operator.mobile import library as mobile_library

            if isinstance(error, mobile_library.LibraryRouteError):
                return JSONResponse(
                    {"error": error.message, "code": error.code},
                    status_code=error.status,
                )
            raise
        download = _query_flag(request, "download")
        headers = _library_response_headers(ref, download=download)
        if getattr(ref, "etag", None):
            etag = f'"{ref.etag}"'
            headers["ETag"] = etag
            if not request.headers.get("range") and _weak_etag_matches(
                request.headers.get("if-none-match", ""), etag
            ):
                return Response(status_code=304, headers=headers)
        ref_data: bytes | None = getattr(ref, "data", None)
        if ref_data is not None:
            return _ranged_media_response(
                request,
                ref_data,
                ref.content_type or "application/octet-stream",
                headers,
            )
        return FileResponse(
            ref.path,
            media_type=ref.content_type or "application/octet-stream",
            headers=headers,
        )

    async def api_library_thumb(request: Request) -> Response:
        """A bounded image thumbnail; non-images are refused, not faked."""
        denied = gate(request)
        if denied is not None:
            return denied
        from local_operator.paths import config_dir

        raw = request.query_params.get("w", "480")
        try:
            width = int(raw)
        except ValueError:
            return JSONResponse({"error": "bad width", "code": "bad_width"}, status_code=400)
        try:
            from local_operator.mobile import library as mobile_library

            ref = await asyncio.to_thread(
                mobile_library.thumb_ref,
                config_dir(),
                str(request.path_params["asset_id"]),
                width,
            )
        except Exception as error:  # noqa: BLE001 - mapped below
            from local_operator.mobile import library as mobile_library

            if isinstance(error, mobile_library.LibraryRouteError):
                return JSONResponse(
                    {"error": error.message, "code": error.code},
                    status_code=error.status,
                )
            raise
        # Thumbnail follows the same policy as content: an SVG thumbnail is
        # served original by the service, so it needs the same sandbox header.
        headers = _library_response_headers(ref, download=False)
        headers["Cache-Control"] = "private, max-age=3600"
        thumb_data: bytes | None = getattr(ref, "data", None)
        if thumb_data is not None:
            return Response(content=thumb_data, media_type=ref.content_type, headers=headers)
        return FileResponse(ref.path, media_type=ref.content_type, headers=headers)

    routes: list[BaseRoute] = [
        Route("/healthz", healthz),
        Route("/login", login_page, methods=["GET"]),
        Route("/login", login_submit, methods=["POST"]),
        Route("/logout", logout),
        Route("/api/sessions", api_sessions),
        Route("/v1/agents/{agent_id:str}/avatar", api_agent_avatar),
        Route("/api/i18n/catalogues/{locale:str}/{namespace:str}", api_i18n_catalogue),
        # The badge read (push/ack-sync S1): the same aggregate the list payload
        # carries as its top-level ``unread`` block, served on its own so a
        # client can refresh the number without pulling the rows.
        Route("/api/attention/unread", api_attention_unread),
        # The handle resolver (push/ack-sync S2): a push deep link carries only
        # the opaque handle, so the cold-tap case -- the conversation is no
        # longer unread -- needs one route to name its session again.
        Route("/api/push/conversation/{handle:str}", api_push_conversation),
        Route("/api/sessions/warm", api_warm_session, methods=["POST"]),
        Route("/api/sessions/start", api_start_session, methods=["POST"]),
        Route(
            "/api/sessions/{session_id:str}/directory",
            api_session_directory,
            methods=["POST"],
        ),
        Route("/api/sessions/events", api_list_events),
        Route("/api/directories", api_directories),
        Route("/api/sessions/past", api_past_sessions),
        Route("/api/sessions/resume", api_resume_session, methods=["POST"]),
        Route("/api/sessions/search", api_search_sessions),
        Route("/api/sessions/{session_id:str}/events", api_session_events),
        Route("/api/sessions/{session_id:str}/seen", api_session_seen, methods=["POST"]),
        # THE BULK SIBLING (issue #2016): one gesture clears the pile the
        # unread badge enumerates. Mirrors the desktop plane's
        # ``POST /v1/desktop/attention/seen`` -- rendered receipts in, per-item
        # verdict buckets out, a no-op batch still 2xx.
        Route("/api/attention/seen", api_attention_seen_many, methods=["POST"]),
        Route("/api/sessions/{session_id:str}/pin", api_session_pin, methods=["POST"]),
        Route("/api/sessions/{session_id:str}/temporary", api_session_temporary, methods=["POST"]),
        # Read-only catalogue + per-conversation desired-state assignment; see
        # the handlers for why creation/rename does not exist on this surface.
        Route("/api/tags", api_tags),
        Route("/api/sessions/{session_id:str}/checklist", api_checklist, methods=["GET", "PUT"]),
        Route("/api/sessions/{session_id:str}/tags", api_session_tags, methods=["PUT"]),
        Route("/api/sessions/{session_id:str}/agents/{job_id:str}", api_subagent_detail),
        Route(
            "/api/sessions/{session_id:str}/agents/{job_id:str}/history",
            api_subagent_history,
        ),
        Route("/api/sessions/{session_id:str}/history", api_session_history),
        Route(
            "/api/sessions/{session_id:str}/entries/{entry_id:str}/details",
            api_session_entry_details,
        ),
        # The checkpoint manifest read (mobile parity, read half): one
        # conversation's turn ticks for the transcript rail, EVERY turn -- the
        # phone's own transcript is a bounded tail window, so a rail from
        # frames would silently mark only the tail. Read-only: the naming warm
        # stays a desktop-plane spend.
        Route(
            "/api/sessions/{session_id:str}/checkpoints",
            api_session_checkpoints,
        ),
        # The transfer verb (mobile parity, write half): move or keep-copy a
        # conversation to another device (or home with ``to: "local"``),
        # through THIS device's relay -- the relay does the dialling and the
        # deciding, so this route is HTTP plus the refusal mapping. Same body
        # and receipt as POST /v1/desktop/sessions/{id}/transfer; the
        # ``request_id`` is the at-most-once key
        # (``mobile/transfer_receipts.py``).
        Route(
            "/api/sessions/{session_id:str}/transfer",
            api_transfer_session,
            methods=["POST"],
        ),
        Route("/api/sessions/{session_id:str}/image", api_session_image),
        Route(
            "/api/sessions/{session_id:str}/inline-image",
            api_session_inline_image,
            methods=["GET"],
        ),
        Route("/api/sessions/{session_id:str}/attachment", api_session_attachment),
        Route(
            "/api/sessions/{session_id:str}/bridge-cards/{entry_id:str}/body",
            api_session_bridge_card_body,
        ),
        # The supplement sound family (sound parity, lane C): digest-addressed audio
        # bytes with Range support, and the peaks sidecar beside them. Both are
        # keyed by the beat's own ``sounds[].attachment`` rather than a message
        # block index, because a turn's generated sound has no message block.
        Route("/api/sessions/{session_id:str}/sound", api_session_sound),
        Route("/api/sessions/{session_id:str}/waveform", api_session_waveform),
        Route(
            "/api/sessions/{session_id:str}/supplements/{digest:str}/document",
            api_session_supplement_document,
        ),
        Route(
            "/api/sessions/{session_id:str}/supplements/{job:str}/file",
            api_session_supplement_file,
        ),
        Route("/api/sessions/{session_id:str}/command", api_command, methods=["POST"]),
        Route("/api/location-consent", api_location_consent_get, methods=["GET"]),
        Route("/api/location-consent", api_location_consent_post, methods=["POST"]),
        Route(
            "/api/location-device/enroll",
            api_location_device_enroll,
            methods=["POST"],
        ),
        Route(
            "/api/location-consent/revoke",
            api_location_consent_revoke,
            methods=["POST"],
        ),
        Route(
            "/api/location-sensor/status",
            api_location_sensor_status,
            methods=["GET"],
        ),
        Route("/api/maps/details", api_maps_details, methods=["POST"]),
        Route("/api/maps/staticmap", api_maps_staticmap, methods=["POST"]),
        Route(
            "/api/location-provide",
            api_location_provide_http,
            methods=["POST"],
        ),
        Route(
            "/api/location-cancel",
            api_location_cancel_http,
            methods=["POST"],
        ),
        Route("/api/sessions/{session_id:str}/image-chunk", api_image_chunk, methods=["POST"]),
        Route("/api/sessions/{session_id:str}/image-command", api_image_command, methods=["POST"]),
        Route(
            "/api/sessions/{session_id:str}/operator/challenge",
            api_operator_challenge,
            methods=["POST"],
        ),
        Route("/api/pair", api_pair, methods=["POST"]),
        Route("/api/pair/request", api_pair_request, methods=["POST"]),
        # Literal paths BEFORE the ``{device_id}`` capture (design v2 §2.2): Starlette
        # matches in order, so ``/api/pair/availability`` placed after it would be a
        # certificate lookup for a device named "availability".
        Route("/api/pair/availability", api_pair_availability),
        Route("/api/pair/request/{request_id:str}", api_pair_request_status),
        Route(
            "/api/pair/request/{request_id:str}/withdraw",
            api_pair_request_withdraw,
            methods=["POST"],
        ),
        Route("/api/pair/{device_id:str}", api_pair_status),
        Route("/api/asks", api_asks),
        # The inbox (docs/design/notifications-inbox.md §5.4): the reel, one
        # item, the token-bound write and the in-view receipt. The SAME module
        # functions the desktop routes call, so the two surfaces cannot drift.
        Route("/api/notifications", api_notifications),
        Route("/api/notifications/{item_id:str}/history", api_notification_history),
        Route("/api/notifications/{item_id:str}", api_notification_detail),
        Route("/api/notifications", api_notifications_patch, methods=["PATCH"]),
        Route("/api/notifications/seen", api_notifications_seen, methods=["POST"]),
        # Radient Guard's relay twin (slice L2d, docs/design/guard-relay-twin.md): the SAME
        # engine calls as the desktop's /v1/desktop/guard, behind this app's own `gate` (the
        # paired-device cookie + exact-Origin mutation check). `features.guard` is advertised
        # because, and only while, these are mounted.
        *_guard_relay_routes(gate),
        # The armed index (mobile parity, read half): one fetch feeds the
        # phone's Schedules surface — the machine-wide wakes and monitors
        # listings, straight off the derived indexes. Read-only by design:
        # arming and cancelling stay on the terminal/desktop until the write
        # half ships.
        Route("/api/schedules", api_schedules),
        Route("/api/commands", api_commands),
        # The ``$skill`` vocabulary for ONE session (SKM-D3). A sibling of
        # /api/commands rather than a session sub-route because the picker
        # needs it BEFORE the composer is usable, and it is a pure read.
        Route("/api/skills", api_skills),
        Route("/api/models", api_models),
        # The new-chat target picker's listing (agents + teams); gated by the
        # ``session_start.agent/team`` capability flags.
        Route("/api/start-targets", api_start_targets),
        Route("/api/usage", api_usage),
        # The ONLY phone usage path that reaches vendors and writes the cache;
        # GET /api/usage above stays write-free (see PAID_USAGE.md "Refresh").
        Route("/api/usage/refresh", api_usage_refresh, methods=["POST"]),
        # Spending a reset credit from the phone. POST for the same reason: it
        # reaches a vendor and writes (credit, cache row, rotated token).
        Route("/api/usage/reset", api_usage_reset, methods=["POST"]),
        Route("/api/config/events", api_config_events),
        Route("/api/settings/account-routing", api_account_routing, methods=["GET", "PATCH"]),
        Route("/api/settings/phone-away-after", api_phone_away_after, methods=["GET", "PATCH"]),
        Route("/api/transcribe", api_transcribe, methods=["POST"]),
        Route("/api/transcribe/sessions", api_transcribe_session_create, methods=["POST"]),
        Route(
            "/api/transcribe/sessions/{session_id}/chunks",
            api_transcribe_session_chunk,
            methods=["POST"],
        ),
        Route(
            "/api/transcribe/sessions/{session_id}/complete",
            api_transcribe_session_complete,
            methods=["POST"],
        ),
        Route("/api/transcribe/sessions/{session_id}", api_transcribe_session_get, methods=["GET"]),
        Route(
            "/api/transcribe/sessions/{session_id}",
            api_transcribe_session_cancel,
            methods=["DELETE"],
        ),
        Route("/api/voice-profiles", api_voice_profiles_list),
        Route(
            "/api/voice-profiles/{profile_id}/samples",
            api_voice_profile_add_sample,
            methods=["POST"],
        ),
        Route("/api/projects", api_projects),
        Route("/api/projects", api_project_create, methods=["POST"]),
        Route("/api/projects/{key:str}", api_project),
        Route("/api/projects/{key:str}", api_project_patch, methods=["PATCH"]),
        Route("/api/projects/{key:str}", api_project_delete, methods=["DELETE"]),
        Route("/api/projects/{key:str}/milestones", api_project_milestone, methods=["POST"]),
        Route(
            "/api/projects/{key:str}/milestones/{name:str}",
            api_project_milestone_remove,
            methods=["DELETE"],
        ),
        Route("/api/projects/{key:str}/links", api_project_link, methods=["POST"]),
        Route(
            "/api/projects/{key:str}/links/{session_id:str}",
            api_project_unlink,
            methods=["DELETE"],
        ),
        # -- library -------------------------------------------------------
        # Asset routes live under ``/api/library/assets``; the vocabulary routes
        # (``facets``, ``tags``) are its siblings. The Expo client's schemas
        # already name this shape, so the relay follows it rather than growing a
        # second spelling for the same catalog.
        Route("/api/library/assets", api_library_list),
        Route("/api/library/facets", api_library_facets),
        Route("/api/library/tags", api_library_tags),
        Route("/api/library/tags", api_library_tag_create, methods=["POST"]),
        Route("/api/library/tags/{tag_id:str}", api_library_tag_patch, methods=["PATCH"]),
        Route(
            "/api/library/tags/{tag_id:str}/merge",
            api_library_tag_merge,
            methods=["POST"],
        ),
        Route("/api/library/assets/{asset_id:str}", api_library_detail),
        Route("/api/library/assets/{asset_id:str}", api_library_patch, methods=["PATCH"]),
        Route(
            "/api/library/assets/{asset_id:str}/tags",
            api_library_set_tags,
            methods=["PUT"],
        ),
        Route(
            "/api/library/assets/{asset_id:str}/chat",
            api_library_chat,
            methods=["PUT"],
        ),
        Route(
            "/api/library/assets/{asset_id:str}/chat",
            api_library_chat_clear,
            methods=["DELETE"],
        ),
        Route("/api/library/assets/{asset_id:str}/content", api_library_bytes),
        Route("/api/library/assets/{asset_id:str}/thumbnail", api_library_thumb),
        Route("/api/library/assets/{asset_id:str}/waveform", api_library_waveform),
        Route("/api/notification-sounds", api_notification_sounds),
        # Before ``{sound_id}/audio`` only for reading order: the two paths
        # cannot collide (``cached`` has no ``/audio`` suffix).
        Route(
            "/api/notification-sounds/cached",
            api_notification_sounds_cached,
            methods=["PUT"],
        ),
        Route("/api/notification-sounds/{sound_id:str}/audio", api_notification_sound_audio),
        Route("/api/push/register", api_push_register, methods=["POST"]),
        Route("/api/push/devices", api_push_devices),
        Route("/api/push/devices/{device_id:str}", api_push_device_delete, methods=["DELETE"]),
        Route(
            "/api/push/devices/{device_id:str}/unrevoke",
            api_push_device_unrevoke,
            methods=["POST"],
        ),
        # Relay web's community door (RFC v2.4 §7.2): exactly the member
        # operations of `community.member_ops.MEMBER_OPERATIONS`, behind this
        # daemon's own `gate`; no staff operation is reachable over relay.
        # Every template starts with the literal `/api/community/communities`,
        # which nothing above declares. See `mobile/community.py`.
        *community_routes(gate),
        Route("/mark.png", mark_png),
        Route("/favicon.ico", favicon_ico),
        Route("/manifest.webmanifest", manifest),
        Route("/", index),
    ]

    def _tombstone_first(endpoint: Callable[[Request], Awaitable[Response]]):
        """Answer a reaped temporary chat's 404 before the route uses ANY state.

        Each session route used to consult the tombstone only when it found no
        live entry and no durable directory, so the daemon that HOSTED a chat
        (whose table still held it) kept serving it after the temporary pass
        removed it, and a route that spawns could recreate ``sessions/<id>/``,
        after which the tombstone is never read again (``deleted_at`` answers
        only while the directory is absent). One wrapper on every
        ``/api/sessions/{session_id}`` route makes the order structural, the
        desktop pool's door twin. The gate runs first so an unauthenticated
        caller learns nothing about which ids were deleted.

        AN UNAUTHENTICATED CALLER GETS THE ROUTE'S OWN REFUSAL. Each route
        family dresses its 401 in its response policy (sound: nosniff +
        same-origin CORP; supplements: nosniff + no-store), so answering with
        the bare ``gate`` refusal here stripped those headers from every
        wrapped route. Every wrapped endpoint gates before touching state, so
        the endpoint is handed the refused request to answer and the tombstone
        is never read for it. Fail closed: anything but the gate's status from
        that call is discarded for the bare refusal.
        """

        @functools.wraps(endpoint)
        async def wrapped(request: Request) -> Response:
            denied = gate(request)
            if denied is not None:
                own = await endpoint(request)
                return own if own.status_code == denied.status_code else denied
            session_id = str(request.path_params.get("session_id") or "")
            gone = await asyncio.to_thread(_temporary_deleted_response, session_id)
            if gone is not None:
                daemon.forget_deleted_temporary(session_id)
                return gone
            return await endpoint(request)

        return wrapped

    routes = [
        (
            Route(
                route.path,
                _tombstone_first(route.endpoint),
                methods=list(route.methods or ()) or None,
                name=route.name,
            )
            if isinstance(route, Route) and route.path.startswith("/api/sessions/{session_id:str}")
            else route
        )
        for route in routes
    ]
    if _DIST_DIR.exists():
        # The mount is resolved at app build time: a rebuilt bundle needs
        # `lop mobile restart` to appear, which is the documented upgrade
        # path — per-request checks would slow every asset hit to catch a
        # once-per-upgrade event.
        routes.append(
            Mount(
                "/assets",
                app=__import__("starlette.staticfiles", fromlist=["StaticFiles"]).StaticFiles(
                    directory=_DIST_DIR / "assets"
                ),
                name="assets",
            )
        )

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        from local_operator.clients.stt import RadientSttTransport

        # The temporary-chat sweeper (``session.cleanup``), hosted by the phone
        # daemon too so a chat started from the phone still expires when no
        # session process is left. Idempotent per process; never fails startup.
        sweeper = False
        try:
            from local_operator.config import ConfigManager
            from local_operator.paths import config_dir
            from local_operator.session.cleanup import start_temporary_sweeper

            root = config_dir()
            sweeper = start_temporary_sweeper(ConfigManager(root), root, actor="phone-daemon")
        except Exception:  # noqa: BLE001 — housekeeping never fails the daemon
            logger.debug("temporary sweeper could not start", exc_info=True)
        try:
            with contextlib.closing(RadientSttTransport()) as transport:
                yield {"radient_stt": transport}
        finally:
            if sweeper:
                from local_operator.session.cleanup import stop_temporary_sweeper

                stop_temporary_sweeper()
            await asyncio.to_thread(daemon._standby.close)
            await daemon.close_phone_views()

    from starlette.middleware import Middleware

    return Starlette(
        routes=routes,
        lifespan=lifespan,
        middleware=[Middleware(_GzipMiddleware)],
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _past_sessions(
    limit: int = 20, tags: dict[str, dict[str, Any]] | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resumable past sessions for the phone's history list.

    ``forked`` rides along for the same reason the TUI picker draws it: a fork
    that has not named itself yet displays the title it inherited, so it and its
    parent are byte-identical rows — same name, same age — separable only by a
    12-hex id. The row builder already knows the fact (it is derived from the
    ``origin.json`` the scan parsed), and dropping it here is what would make
    the phone the one surface still showing the twin rows.

    STRICT, and the marker comes back with the rows for the reason the home
    listing is strict: this is a list of the operator's conversations, so a
    store that cannot be walked may not be answered as "there are none" — and
    the caller has to be able to tell the two apart, which is what the returned
    marker is for.

    The broad ``except Exception: return []`` this replaces is gone rather than
    narrowed. Swallowing everything made every failure look like an empty
    history, including the ones that are bugs — the same laundering the search
    path next door refuses in its own docstring. The one failure this function
    can actually answer for is the store read, and that is the one it catches;
    anything else is a defect and must reach the log as one.
    """
    from local_operator.paths import config_dir
    from local_operator.resume import recent_session_rows
    from local_operator.session.errors import SessionStoreUnavailable

    # ``tags`` is the caller's cached projection, handed through the thread
    # boundary as plain values. The default exists for direct callers/tests and
    # reads the store here, under this function's own thread hop.
    projection = tags if tags is not None else _read_tags_projection(config_dir())
    try:
        rows = recent_session_rows(config_dir(), limit=limit, strict=True)
    except SessionStoreUnavailable:
        logger.warning("phone history listing could not read the session store", exc_info=True)
        return [], [DEGRADED_DURABLE_LISTING]
    return [
        {
            "id": row.id,
            "name": row.name,
            "mtime": row.mtime,
            "forked": row.forked,
            **_tag_fields(projection, row.id),
        }
        for row in rows
    ], []


def _search_sessions(
    query: str, limit: int = 40, tags: dict[str, dict[str, Any]] | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Past sessions matching ``query`` by name, id, or conversation body.

    One call into ``session_search.search_store``, which is the SAME admission,
    soft-matching and ranking the TUI's ``/resume`` picker and the desktop chat
    search use. Before this it was a private second implementation: name/id and
    an EXACT body substring only, no typo/prefix tier and no ranking, so a query
    the picker resolved confidently found nothing on the phone. The phone's own
    composition is only what it RENDERS from the answer — the dict shape below
    is the wire format, not a second filter.

    ``body_match`` marks a row the conversation surfaced (exact body, a past
    name, or a soft match) rather than its visible name, so the phone can say
    why it is on screen instead of showing a row with no visible reason.

    STRICT, and the marker comes back with the rows for the same reason the
    history route's does: this is the query the shipped ``#/past`` screen runs
    on mount (``mobile/web/src/screens/past-sessions.tsx``, with an empty
    ``q``), and it renders the answer as the WHOLE list. An unreadable store
    delivered here as zero matches is the membership lie this change exists to
    stop — "no past sessions yet" about a history that was never read.
    ``search_store`` tolerates that ``OSError`` by design for the display-only
    callers; the phone's history screen is not one of them any more, so it asks
    for ``strict=True`` and answers with the marker instead.

    What is NOT caught here is anything else — a bug in the search must not be
    laundered into a confident "nothing matched".
    """
    from local_operator.paths import config_dir
    from local_operator.session.errors import SessionStoreUnavailable
    from local_operator.session.session_search import search_store

    # Same snapshot contract as ``_past_sessions`` above: the route passes the
    # table's cached projection; the default is for direct callers.
    projection = tags if tags is not None else _read_tags_projection(config_dir())
    try:
        matches = search_store(config_dir(), query, limit=limit, strict=True)
    except SessionStoreUnavailable:
        logger.warning("phone search could not read the session store", exc_info=True)
        return [], [DEGRADED_DURABLE_LISTING]
    return [
        {
            "id": match.row.id,
            "name": match.row.name,
            "mtime": match.row.mtime,
            "body_match": match.body_match,
            "forked": match.row.forked,
            **_tag_fields(projection, match.row.id),
        }
        for match in matches
    ], []


def _tmp_dir() -> str:
    """The system temp directory, resolved. Offered as a scratch start dir on
    the phone's new-session form and admitted by the spawn gate. Resolved (not
    the raw ``/tmp``) so it matches the gate's resolved comparison on hosts
    where ``/tmp`` is a symlink (macOS: ``/private/tmp``)."""
    import tempfile

    return str(Path(tempfile.gettempdir()).resolve())


def _spawn_dir_allowed(cwd_path: Path) -> bool:
    """Whether a resolved directory may host a phone-started session: anywhere
    under the owner's home, or the system temp dir (a common scratch root).
    Both bounds are on RESOLVED paths so a symlinked ``/tmp`` still matches."""
    home = Path.home().resolve()
    if cwd_path == home or home in cwd_path.parents:
        return True
    tmp = Path(_tmp_dir())
    return cwd_path == tmp or tmp in cwd_path.parents


def _recent_directories(limit: int = 8) -> list[str]:
    """The cwd suggestions the phone offers: the working directories of
    recently active agents from the on-disk registry (the durable store both
    the CLI and server write), deduped, live directories only — AND admitted by
    the spawn gate.

    THE GATE IS THE POINT (mobile new-session streamline). The picker offers
    these as one-tap choices, so a recent directory outside the spawn gate
    (home/tmp) would be a SUGGESTION THAT 400s at ``POST /api/sessions/start``
    — a dead tap the user can only diagnose by reading the error. Filtering the
    list through the SAME predicate the start route applies is what makes every
    row a directory a session can actually start in.

    THE FILTER BELONGS HERE because both readers want it: this list is served
    as the picker's rows (``GET /api/directories``) and read by
    ``_default_start_cwd`` for the directory a no-cwd start lands in -- and both
    of those answers have to be spawnable, or the phone offers a default it
    cannot honour. A future consumer that genuinely needs the unfiltered
    ranking should filter at that consumer rather than relaxing this, because
    the dead-tap property is a property of the SUGGESTION, not of the registry.
    """
    try:
        seen: list[str] = []
        # Filtered per call, never memoised: a directory deleted or moved since
        # the registry was read must stop being offered at once.
        for cwd in _ranked_agent_cwds():
            # The gate reads RESOLVED paths (the same way
            # ``api_start_session`` resolves what it is handed), while the list
            # keeps the registry's own spelling so the picker shows the
            # directory the way the user knows it.
            path = Path(cwd).expanduser()
            if path.is_dir() and _spawn_dir_allowed(path.resolve()):
                seen.append(cwd)
            if len(seen) >= limit:
                break
        return seen
    except Exception:  # noqa: BLE001
        return []


#: ``(fingerprint, ranked cwds)`` of the last agent-registry read; see
#: :func:`_ranked_agent_cwds`. Guarded by the lock because every caller runs on
#: a worker thread (``asyncio.to_thread``) and two may overlap.
_AGENT_CWDS_MEMO: tuple[Any, tuple[str, ...]] | None = None
_AGENT_CWDS_LOCK = threading.Lock()


def _agent_definitions_fingerprint(agents_dir: Path) -> tuple[Any, ...]:
    """Every input ``AgentRegistry._scan_agents_metadata`` reads, by ``stat``.

    The scan reads exactly one file per agent directory (``agent.yml``), and an
    agent's cwd and ``last_message_datetime`` are both written there, so the
    directory names plus each manifest's inode/mtime/size change whenever the
    ranking could. A few ``stat`` calls, against ~290 ms for the YAML scan.
    """
    parts: list[Any] = [str(agents_dir)]
    try:
        children = sorted(os.scandir(agents_dir), key=lambda entry: entry.name)
    except OSError:
        return (str(agents_dir), None)
    for child in children:
        try:
            if not child.is_dir():
                continue
            st = os.stat(Path(child.path) / "agent.yml")
        except OSError:
            parts.append((child.name, None))
        else:
            parts.append((child.name, st.st_ino, st.st_mtime_ns, st.st_size))
    return tuple(parts)


def _ranked_agent_cwds() -> tuple[str, ...]:
    """Distinct agent cwds, most recently active agent first, UNFILTERED.

    WHY MEMOISED: constructing ``AgentRegistry`` parses every ``agent.yml``
    (measured ~290-430 ms for 74 agents in an isolated store), and
    ``GET /api/directories`` paid it twice per request -- once for ``recent``
    and again inside ``_default_start_cwd`` -- on a worker thread holding the
    GIL against every other route of a phone's resume burst (the operator's
    log: p50 269 ms, max 597 ms). The memo is keyed on
    :func:`_agent_definitions_fingerprint`, so it is exact rather than
    time-bounded: any manifest write is seen by the next call. The spawn-gate
    and ``is_dir`` filtering stays in :func:`_recent_directories`, per call.
    """
    global _AGENT_CWDS_MEMO
    from local_operator.agents import AgentRegistry
    from local_operator.paths import config_dir

    root = config_dir()
    key = _agent_definitions_fingerprint(root / "agents")
    with _AGENT_CWDS_LOCK:
        memo = _AGENT_CWDS_MEMO
        if memo is not None and memo[0] == key:
            return memo[1]
        registry = AgentRegistry(config_dir=root)
        agents = sorted(
            registry.list_agents(),
            key=lambda agent: agent.last_message_datetime or "",
            reverse=True,
        )
        ranked: list[str] = []
        for agent in agents:
            cwd = agent.current_working_directory
            if cwd and cwd not in ranked:
                ranked.append(cwd)
        _AGENT_CWDS_MEMO = (key, tuple(ranked))
        return _AGENT_CWDS_MEMO[1]


def _default_start_cwd() -> str:
    """Where a phone-started session begins when the client names no directory.

    The FIRST recent directory the spawn gate admits, else the owner's home.
    Resolved SERVER-SIDE and shared: ``GET /api/directories``'s ``default``
    field and ``POST /api/sessions/start`` both call this ONE function, so the
    directory a one-tap start lands in is always a directory the picker also
    offers — the two cannot drift into disagreeing about "where the user has
    been working lately".

    Home is the fallback because it is the one path the gate always admits
    (``_spawn_dir_allowed``), so this function never returns something the
    start route would refuse.
    """
    for candidate in _recent_directories():
        path = Path(candidate).expanduser().resolve()
        if path.is_dir() and _spawn_dir_allowed(path):
            return str(path)
    return str(Path.home())


def _resolve_start_target(kind: str, name: str) -> str:
    """The canonical name of a Start request's ``agent``/``team``, or a typed refusal.

    BLOCKING (it builds both registries and walks a team's whole roster graph,
    ~0.3 s on a populated machine), so callers run it via ``asyncio.to_thread``.
    The SAME validator the desktop create uses (``validate_target``), against the
    same global registries, so a target one surface accepts the other does too,
    and validation canonicalises case (``LOPDEV`` -> ``lopdev``).

    It raises :class:`StartRefusal` ITSELF rather than letting ``KeyError`` /
    ``ValueError`` escape, and that is load-bearing on the keyed path: the
    receipt store's ``_database`` handler turns any ``KeyError``/``ValueError``
    raised inside ``resolve()`` into ``create_receipts_unavailable`` -- which
    would tell the phone its store is broken when the user simply picked a
    deleted team. ``ProfileRegistryUnavailable`` IS a ``ValueError``, so it is
    caught first.
    """
    from local_operator.agents import AgentRegistry
    from local_operator.paths import config_dir
    from local_operator.server.utils.desktop_profiles import (
        UnresolvedTarget,
        validate_target,
    )
    from local_operator.session.errors import ProfileRegistryUnavailable
    from local_operator.teams import TeamRegistry

    try:
        root = config_dir()
        return validate_target(AgentRegistry(root), TeamRegistry(root), kind, name)
    except UnresolvedTarget as exc:
        raise StartRefusal("unknown_start_target", 404, detail=exc.wire_fields()) from exc
    except KeyError as exc:
        raise StartRefusal("unknown_start_target", 404) from exc
    except (ProfileRegistryUnavailable, OSError) as exc:
        raise StartRefusal("start_target_registry_unavailable", 503) from exc
    except ValueError as exc:
        # A roster cycle or one past the nesting limit: the request named a
        # team that can never launch, which is the caller's answer (400).
        raise StartRefusal("invalid_start_target", 400) from exc


def _bind_started_session(session_id: str, kind: str, name: str) -> bool:
    """Write and read back ``attachment.json`` for a not-yet-spawned session.

    BLOCKING; run via ``asyncio.to_thread``. The sidecar must exist BEFORE the
    child spawns: ``Session.__init__`` restores it unconditionally, so the
    manager role, the team briefs and the roster are bound at construction and
    the first turn already runs as the chosen identity. The child adopts this
    directory (``resume=<sid>`` under ``config_dir()/sessions``), as it adopts
    the temporary mark's. ``False`` means "do not spawn".
    """
    from local_operator.paths import config_dir
    from local_operator.resume import bind_session_attachment

    if not session_id or Path(session_id).name != session_id:
        return False
    directory = config_dir() / "sessions" / session_id
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    return bind_session_attachment(
        directory,
        agent=name if kind == "agent" else "",
        team=name if kind == "team" else "",
    )


def _start_targets_payload() -> dict[str, Any]:
    """The body of ``GET /api/start-targets``: what a new chat may be bound to.

    BLOCKING; run via ``asyncio.to_thread``. Projected from the desktop menu's
    OWN catalogues (``profile_catalogue`` / ``team_catalogue``), never a second
    listing, so the phone offers exactly the names the desktop offers and the
    start route will accept. ``label`` is pre-painted through the shared display
    rules so the phone never reimplements them; ``avatar_sha256`` comes from the
    same ``agent_avatar.agent_index`` session rows use, so the image is fetched
    through the existing ``/v1/agents/{agent_id}/avatar?v=`` route.

    A registry failure answers ``degraded: true`` with empty lists (the listing
    convention), so the picker can say "couldn't load" instead of "you have no
    agents".
    """
    from local_operator import display_labels
    from local_operator import teams as teams_module
    from local_operator.agent_avatar import agent_index
    from local_operator.agents import AgentRegistry
    from local_operator.paths import config_dir
    from local_operator.server.utils.desktop_profiles import (
        profile_catalogue,
        team_catalogue,
    )
    from local_operator.teams import TeamRegistry

    root = config_dir()
    try:
        profiles = profile_catalogue(AgentRegistry(root))
        team_rows = team_catalogue(TeamRegistry(root))
    except Exception:  # noqa: BLE001 -- a degraded listing, never a 500
        logger.warning("start targets: registry unreadable", exc_info=True)
        return {"agents": [], "teams": [], "degraded": True}
    try:
        avatars = agent_index(root)
    except Exception:  # noqa: BLE001 -- avatars are decoration; names still list
        avatars = {}
    agents = []
    for row in profiles:
        name = str(row["name"])
        identity = avatars.get(name)
        agents.append(
            {
                "name": name,
                "label": display_labels.display_form(name, str(row.get("label") or "")),
                "kind": row.get("kind"),
                "source": row.get("source"),
                "description": str(row.get("description") or ""),
                "agent_id": row.get("agent_id"),
                "avatar_sha256": identity.avatar_sha256 if identity is not None else None,
            }
        )
    teams = [
        {
            "name": str(row["name"]),
            "label": teams_module.display_form(str(row["name"]), str(row.get("label") or "")),
            "description": str(row.get("description") or ""),
            "manager": str(row.get("manager") or ""),
            "member_count": len(row.get("members") or []),
        }
        for row in team_rows
    ]
    return {"agents": agents, "teams": teams, "degraded": False}


class _PhoneResetLogin(NamedTuple):
    """The stored login a phone reset resolved to, and the ref that names it.

    ``identity`` is the label :meth:`ProviderController.consume_usage_reset`
    matches on; ``credential_ref`` is the store's RAW one-row ref, which keeps a
    shared label from being refused as ambiguous. Neither leaves the daemon:
    the phone sent an alias, and the alias is all it ever saw.
    """

    identity: str
    credential_ref: str


#: The six answers a phone's reset card may show. Anything else the controller
#: cannot name reads as ``failed``: an unknown outcome is an UNKNOWN spend, and
#: that is the one outcome whose copy says so. ``refused`` is its opposite --
#: decided before anything was sent, so nothing was spent.
_PHONE_RESET_OUTCOMES = frozenset(
    {"reset", "nothing_to_reset", "no_credit", "already_redeemed", "failed", "refused"}
)

#: Outcomes after which the shared usage-cache row is GONE (see
#: :meth:`ProviderController.consume_usage_reset`), so the reset route re-fetches
#: instead of serving numbers the spend invalidated.
_PHONE_RESET_REFRESH_OUTCOMES = frozenset({"reset", "already_redeemed"})

#: Prefix of every reset-credential ALIAS on the wire. A versioned, obviously
#: non-identity spelling on purpose: nothing that reads like an email or an
#: account id can be mistaken for one, and a future handle format can move to
#: ``r2:`` without a client guessing which vintage it is holding.
_PHONE_RESET_ALIAS_PREFIX = "r1:"

#: Hex characters of the HMAC an alias keeps. 128 bits: an alias is a NAME for
#: a row this daemon already offered, not a bearer token -- forging one buys a
#: spend on a login the phone was already shown, so the cost is collisions, and
#: 128 bits makes one unobservable.
_PHONE_RESET_ALIAS_HEX = 32

#: The per-process key aliases are HMACed with; minted on first use.
_PHONE_RESET_ALIAS_KEY: bytes | None = None


def _phone_reset_alias_key() -> bytes:
    """The key every published alias is HMACed with, minted once per process.

    WHY AN ALIAS AT ALL. The store's raw ``credential_ref`` is ``identity_key``:
    the vendor account id for a ChatGPT login, and -- for a legacy row with no
    account id -- **the email** (Q7). It was published verbatim, which put an
    address on the tunnel. An alias is a one-way HMAC of that key, so the wire
    carries a value that names a row to THIS daemon and nothing at all to
    anyone else: it is not reversible without a key that never leaves the
    process, and it is not searchable against a list of emails.

    WHY NOT PERSISTED. Nothing else in this daemon owns a stable install
    secret, and the alias does not need one: the projection computes it and the
    reset route recomputes it from the same rows, both inside one process. A
    restart re-keys every alias, which costs exactly one refusal -- a phone
    holding a pre-restart alias is answered ``accounts_changed`` and re-reads
    the list, the same answer any other moved account list earns, and it never
    spends on a stale row.
    """
    global _PHONE_RESET_ALIAS_KEY
    if _PHONE_RESET_ALIAS_KEY is None:
        # 32 bytes from the OS CSPRNG; never written down, never logged.
        _PHONE_RESET_ALIAS_KEY = secrets.token_bytes(32)
    return _PHONE_RESET_ALIAS_KEY


def _phone_reset_alias(credential_ref: str) -> str:
    """The tunnel-safe handle for ONE stored login: ``r1:<32 hex>``.

    DETERMINISTIC inside this daemon (a publish and a resolve compute the same
    string from the same row) and OPAQUE outside it. Not a token either: it
    grants nothing on its own -- :func:`_phone_reset_identity` still re-checks
    the account count, the row list and the label, and only resolves an alias
    that one of the CURRENT rows publishes.
    """
    digest = hmac.new(
        _phone_reset_alias_key(), credential_ref.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return _PHONE_RESET_ALIAS_PREFIX + digest[:_PHONE_RESET_ALIAS_HEX]


def _phone_spendable_ref(report: Any) -> str | None:
    """The RAW ref a report may publish a reset for, or ``None`` when it may not.

    ONE definition for the projection and for the reset route, because the two
    must agree on what a phone was offered: a row is spendable only when it
    reports a plain non-negative int above zero AND carries the ref of the row
    behind it. A row with credits but no ref cannot be attributed to one login
    (two logins sharing a label, which is what the controller withholds the ref
    for, Q1), so it publishes neither -- and a phone that could not be told
    WHICH login gets the credit is not offered the spend at all.

    ``type(...) is not int`` rather than ``isinstance``: ``bool`` is an ``int``
    in Python, and ``True`` would otherwise read as "1 credit".
    """
    resets = getattr(report, "resets_available", None)
    if type(resets) is not int or resets <= 0:
        return None
    ref = getattr(report, "credential_ref", None)
    if not isinstance(ref, str) or not ref:
        return None
    return ref


def _phone_reset_identity(
    provider: str,
    account_index: int,
    account_count: int,
    credential_ref: str | None = None,
) -> _PhoneResetLogin | None:
    """The stored login the phone's "Account N" numbers, or ``None`` when it cannot be proven.

    The phone sends an INDEX, the COUNT it displayed, and the ALIAS of the row
    it showed. The daemon turns the alias back into the store's own ref and the
    ref into one login, here and only in this process. **The alias is what the
    projection minted** (:func:`_phone_reset_alias`): an HMAC of the row's raw
    ref, which never crosses the tunnel -- so what the phone echoes names
    nothing an eavesdropper could read, and an email or a vendor account id
    cannot be recovered from it (Q7).

    AN ALIAS IS REQUIRED (Q1). There is no index-only fallback: a row whose ref
    the controller withheld is a label TWO logins answer to, so resolving by
    position would spend on a login whose numbers the card never showed. A
    phone that sends none -- an older bundle, or a row that reached it without
    one -- is refused with the ``accounts_changed`` copy and re-reads the list
    instead.

    Resolution mirrors the projection exactly, and checks BOTH halves before
    naming anyone:

    * the provider's cached reports must still number ``account_count`` accounts
      -- the count the phone displayed. If the list moved since it painted, the
      same index names a different login now.
    * the stored oauth rows must be exactly those accounts, ordered by
      credential row id: that is the ranking key
      :meth:`ProviderController.order_persisted_usage_reports` sorts by, and
      the reason "Account N" stays stable across reads.

    The ALIAS is resolved FIRST and by ROW, not by position: that is what makes
    a removed-and-replaced login (count unchanged, so the checks above cannot
    see it) a refusal instead of a sibling's credit (Q3). It must also still be
    one that a CURRENT row publishes a reset for (:func:`_phone_spendable_ref`),
    so a phone cannot aim a spend at a login it was never offered. An alias that
    no longer exists, or that the cached envelope does not offer, is ``None`` --
    the same ``accounts_changed`` refusal an index mismatch earns.

    Any disagreement is ``None`` -- a refusal, never a guess. A reset cannot be
    refunded on the wrong login, so an unresolvable index must ask the phone to
    refresh rather than reset a sibling.
    """
    from typing import cast

    from local_operator.providers.auth_store import AuthStore, credential_identity
    from local_operator.providers.controller import ProviderController

    try:
        controller = ProviderController.read_only_for_persisted_usage()
    except Exception:  # noqa: BLE001 -- an unopenable store cannot prove an index
        return None
    try:
        try:
            # The ref is read off the same snapshot the projection published, so
            # "the phone echoed a ref we sent" is checked, not assumed.
            snapshot = controller.cached_persisted_usage_reports_read_only(provider, keep_refs=True)
        except Exception:  # noqa: BLE001 -- unreadable is not "no accounts"
            return None
        if snapshot.unavailable or len(snapshot.reports) != account_count:
            return None
        # ``account_positions`` is empty only on the early (Muse-only) answer,
        # which carries no resets anyway; a populated list that disagrees with
        # the count the phone showed means a different account set was read.
        if snapshot.account_positions and any(
            count != account_count for _, count in snapshot.account_positions
        ):
            return None
        if account_index >= account_count:
            return None
        # Only rows the projection OFFERED can be named, and only the raw ref
        # `_phone_spendable_ref` publishes is an address at all (R10/Q1).
        published = {
            _phone_reset_alias(ref): ref
            for ref in (_phone_spendable_ref(report) for report in snapshot.reports)
            if ref is not None
        }
        rows = controller.auth_store.list_credentials(provider)
    finally:
        try:
            controller.close()
        finally:
            # The read-only factory always builds the concrete AuthStore, whose
            # Protocol type omits close (the same note the cached GET carries).
            cast(AuthStore, controller.auth_store).close()
    oauth = sorted(
        (row for row in rows if getattr(row, "credential_type", None) == "oauth"),
        key=lambda row: int(getattr(row, "id", 0) or 0),
    )
    if len(oauth) != account_count:
        return None
    # NO INDEX FALLBACK (Q1). An absent alias means the card was published
    # without one -- a label two logins answer to, or a bundle older than the
    # alias -- and resolving it by position here is exactly how a card showing
    # one login's numbers spent another login's credit. Refuse, and let the
    # phone re-read the list.
    if not credential_ref:
        return None
    raw_ref = published.get(credential_ref)
    if raw_ref is None:
        return None
    row = next(
        (
            candidate
            for candidate in oauth
            if ProviderController._credential_ref(candidate) == raw_ref
        ),
        None,
    )
    if row is None:
        return None
    try:
        identity = credential_identity(row)
    except Exception:  # noqa: BLE001 -- an unlabelled row cannot be named, so no reset
        return None
    if not identity:
        return None
    # The row's OWN ref always goes on to the controller, even when the phone
    # sent none: a label two logins share is refused as ambiguous without one,
    # which is the whole reason a workspace login could never spend (R1/Q1).
    return _PhoneResetLogin(
        identity=identity, credential_ref=ProviderController._credential_ref(row)
    )


async def _consume_phone_usage_reset(
    provider: str, identity: str, redeem_request_id: str, credential_ref: str | None = None
) -> Any:
    """Spend one credit through a WRITING persisted-only controller.

    A different factory from the read-only seam on purpose: the spend rotates the
    account's OAuth token in ``auth.db`` and drops the shared usage-cache row,
    neither of which a read-only handle may do. Built and used on the loop thread
    (the SQLite handles are thread-affine, as the refresh path notes) and closed
    in the same call, so no handle outlives the request.

    ``identity`` and ``credential_ref`` are resolved by the caller from the
    phone's index and ALIAS and are used ONLY here -- never in the response.
    ``credential_ref`` here is the store's RAW ref (the row's ``identity_key``),
    the value :meth:`ProviderController.consume_usage_reset` matches on; the
    alias the phone sent never reaches this call.
    """
    from typing import cast

    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.controller import ProviderController
    from local_operator.providers.usage import ResetConsumeResult

    try:
        controller = ProviderController.for_persisted_usage_refresh()
    except Exception:  # noqa: BLE001 -- an unopenable store is an UNCONFIRMED attempt
        return ResetConsumeResult(outcome="failed", detail="store unavailable")
    try:
        return await controller.consume_usage_reset(
            provider, identity, redeem_request_id, credential_ref
        )
    finally:
        try:
            controller.close()
        finally:
            cast(AuthStore, controller.auth_store).close()


def _cached_phone_usage() -> dict[str, Any]:
    """Minimum paired-phone display payload, never credentials or live usage.

    The existing controller owns cache keys and normalized eligibility. Filtering
    by persisted providers follows the model sheet's remote boundary; unknown
    admission fails closed rather than advertising ambient accounts.
    """
    from typing import cast

    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.controller import ProviderController

    # The factory opens only read-only metadata handles. None requests the
    # persisted-only inventory, never environment/runtime/config accounts.
    controller = ProviderController.read_only_for_persisted_usage()
    try:
        # The raw ref is kept on purpose: the projection turns it into the
        # ALIAS it publishes for rows whose reset credits it offers, so a spend
        # can name the login the operator confirmed even after a login churn
        # (R1/Q1/Q3). Every other row -- and every row with nothing spendable --
        # still crosses ref-free; see ``_phone_usage_projection``. The raw value
        # itself never leaves this process (Q7).
        snapshot = controller.cached_persisted_usage_reports_read_only(None, keep_refs=True)
    finally:
        try:
            controller.close()
        finally:
            # The facade types its store as the narrow ControllerAuthStore
            # Protocol (no close); this factory always builds the concrete
            # AuthStore.open_read_only handle, which owns the connection.
            cast(AuthStore, controller.auth_store).close()
    # Empty/absent is successful; unreadable is not. Forward the seam's own
    # may-be-stale flag instead of guessing freshness from report timestamps.
    if snapshot.unavailable:
        raise RuntimeError("cached usage unavailable")
    return {
        "reports": _phone_usage_projection(snapshot.reports, snapshot.account_positions),
        "source": "cached",
        "may_be_stale": snapshot.may_be_stale,
        "cached_at": snapshot.cached_at,
    }


def _phone_usage_projection(
    reports: "list[Any]",
    positions: "list[tuple[int, int]] | None" = None,
) -> list[dict[str, Any]]:
    """Project identity-free ``UsageReport``s into the phone's display rows.

    Shared by the cached GET and the refresh POST so both answer in ONE shape:
    a second projection would let the two routes disagree about what a phone
    may see. ``reports`` must already be identity-stripped; ``positions`` is the
    parallel ``(account_index, account_count)`` list from
    :meth:`ProviderController.order_persisted_usage_reports`. When it is absent
    (an early Muse-only answer, a test double) each report is numbered by its
    order within its provider, which is the best the payload can say.

    ``credential_ref`` is published ONLY on a row that reports a positive
    ``resets_available``, and it is an ALIAS (``r1:<hex>``), never the store's
    raw key: an HMAC of the row's own ref under a per-process secret
    (:func:`_phone_reset_alias`), so the tunnel carries nothing that could be
    read as an email or a vendor account id (Q7). An alias names exactly one
    stored login for this daemon -- it exists so a spend can name the row the
    operator confirmed after the login list moves -- and a row with no credit
    to spend has no use for it. Where the daemon cannot name the login behind a
    credit (no raw ref), BOTH the count and the alias are withheld: a phone may
    not be offered a spend it could only resolve by position (Q1).

    Every key added after the first release (``account_index``,
    ``account_count``, ``state``, ``credential_invalid``, ``provider_name``,
    ``resets_available``, ``credential_ref``, and per limit
    ``remaining_fraction``/``tone``/``label``) is ADDITIVE: older phone builds
    read only the original keys and must keep working. Per limit ``label`` is
    emitted ONLY when :func:`phone_usage_label` allowlists a locally-rendered
    catalogue label (currently OpenRouter rows); vendor strings never cross.
    """
    import math

    from local_operator.providers.usage import (
        passive_usage_note,
        phone_usage_label,
        usage_report_state,
    )

    def finite(value: Any) -> float | None:
        # Invalid numeric data is unavailable, never a fake zero or JSON NaN.
        return (
            value
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            else None
        )

    if not positions or len(positions) != len(reports):
        counts: dict[str, int] = {}
        for report in reports:
            counts[report.provider] = counts.get(report.provider, 0) + 1
        seen: dict[str, int] = {}
        positions = []
        for report in reports:
            index = seen.get(report.provider, 0)
            seen[report.provider] = index + 1
            positions.append((index, counts[report.provider]))

    result: list[dict[str, Any]] = []
    for report, (account_index, account_count) in zip(reports, positions):
        provider = report.provider
        limits = []
        for limit in report.limits:
            amount = limit.amount
            # fraction() is Optional; bind once so the comparison narrows.
            fraction = amount.fraction()
            finite_fraction = finite(fraction)
            # Names/details/identity are not required for quota display.
            # Permit only normalized units; arbitrary vendor strings
            # must not become remote account/credential disclosures.
            unit = (
                amount.unit
                if amount.unit in {"credits", "usd", "percent", "tokens", "requests", "unknown"}
                else "unknown"
            )
            # The phone draws REMAINING, so Python owns the clamp: a vendor
            # reporting 104% used must render an empty bar, not a negative one.
            remaining_fraction = (
                min(1.0, max(0.0, 1.0 - finite_fraction)) if finite_fraction is not None else None
            )
            # A vendor-declared status wins when it is one the phone can colour;
            # otherwise the shared 0.85 threshold in UsageAmount.status() decides.
            # "unknown" means NO FRACTION TO JUDGE AGAINST (a paid wallet with a
            # balance and no limit, or an amount the vendor did not report). It
            # does not mean "not reported": the amount says which, and the sheet
            # prints no tone word for it (design round 1, D1/D3).
            tone = (
                limit.status
                if limit.status in {"ok", "warning", "exhausted", "unknown"}
                else amount.status() if finite_fraction is not None else "unknown"
            )
            # Allowlisted local labels only; omitting ``label`` when None keeps
            # every other row's wire shape byte-for-byte unchanged.
            label = phone_usage_label(report, limit)
            limits.append(
                {
                    **({"label": label} if label is not None else {}),
                    "amount": {
                        "used": finite(amount.used),
                        "limit": finite(amount.limit),
                        "remaining": finite(amount.remaining),
                        "used_fraction": finite(amount.used_fraction),
                        "unit": unit,
                    },
                    "paid_fallback": limit.paid_fallback,
                    "available": limit.available,
                    "unlimited": limit.unlimited,
                    "supersedes_tiers": limit.supersedes_tiers,
                    "family_cap": bool(limit.tier),
                    "shared": bool(limit.shared) and not bool(limit.tier),
                    # Only exact canonical metadata can name a phone row. Unknown
                    # vendor strings stay unknown, never become remote account copy.
                    "window": {
                        "5 hour": "5h",
                        "five_hour": "5h",
                        "5h": "5h",
                        "7 day": "7d",
                        "7d": "7d",
                        "weekly": "7d",
                        "1 month": "1mo",
                        "monthly": "1mo",
                        "lifetime": "lifetime",
                    }.get(limit.window, "unknown"),
                    "family": (
                        limit.tier
                        if limit.tier in {"opus", "sonnet", "fable", "zread"}
                        else "unknown"
                    ),
                    "resets_at_ms": finite(limit.resets_at_ms),
                    # Python owns the exact fraction-first eligibility.
                    "payable": limit.paid_usable(),
                    "exhausted": fraction is not None and fraction >= 1,
                    "remaining_fraction": remaining_fraction,
                    "tone": tone,
                }
            )
        # Spendable reset credits, or None when the vendor reported no
        # trustworthy count. The SAME exact-int rule the fetcher and the panel
        # apply: ``bool`` is an ``int`` in Python, and a count that reaches a
        # button which SPENDS something must be a plain non-negative int.
        resets_available = getattr(report, "resets_available", None)
        if type(resets_available) is not int or resets_available < 0:
            resets_available = None
        # The ALIAS travels ONLY with a credit to spend on it (see the
        # docstring): every other row states its numbers and nothing about who
        # they belong to. A row with credits but no ref is withdrawn entirely --
        # count included -- because the phone must not offer a spend it cannot
        # attribute to one login (Q1): an older bundle would otherwise paint the
        # badge and spend by position.
        raw_ref = _phone_spendable_ref(report)
        credential_ref = _phone_reset_alias(raw_ref) if raw_ref is not None else None
        if credential_ref is None and isinstance(resets_available, int) and resets_available > 0:
            # A CREDIT the daemon cannot attribute withdraws its own count. A
            # reported 0 stays 0: nothing was withheld, there is simply nothing
            # to spend.
            resets_available = None
        result.append(
            {
                "provider": provider,
                # The registry's human name: the sheet heads each provider with
                # it rather than shipping a second id->name map to the SPA.
                "provider_name": _provider_display_name(provider),
                "limits": limits,
                **({"notes": passive_usage_note(report)} if provider == "google-ai-ultra" else {}),
                "unavailable": report.usage_unavailable,
                "fetched_at": report.fetched_at,
                # Login-order numbering; no email or hashed id crosses the
                # tunnel (a per-daemon hash would be a trackable pseudonym).
                "account_index": account_index,
                "account_count": account_count,
                "state": usage_report_state(report),
                "credential_invalid": report.credential_invalid,
                "resets_available": resets_available,
                # The pointer at ONE stored login, offered only where there is a
                # credit to spend on it: it is what lets the spend survive a
                # login churn (Q3), and it names no person. An older phone build
                # ignores it.
                "credential_ref": credential_ref,
            }
        )
    return result


#: How long the phone's refresh POST waits for vendors before answering with the
#: cached projection. The fetchers' own HTTP timeout is 10 s; the desktop banner's
#: 4 s bound is sized for a banner, not a sheet the operator is staring at.
PHONE_REFRESH_BOUND_S = 8.0


async def _refresh_phone_usage(force: bool) -> dict[str, Any]:
    """Refresh stored logins' usage and project it, on the event-loop thread.

    Builds the persisted-only controller INSIDE the task so its SQLite handles
    live and die on one thread (the thread-affinity rule desktop_quota.py
    documents). Returns the projection directly rather than re-reading through
    the GET: the GET opens the cache ``immutable=1`` and cannot see the WAL
    frames this refresh just wrote.
    """
    from typing import cast

    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.controller import ProviderController

    started_at = int(time.time() * 1000)
    controller = ProviderController.for_persisted_usage_refresh()
    try:
        reports = await controller.refresh_persisted_usage(force)
        ordered = controller.order_persisted_usage_reports(reports)
    finally:
        try:
            controller.close()
        finally:
            # The factory always builds a concrete AuthStore (see the GET's note).
            cast(AuthStore, controller.auth_store).close()
    stripped = [
        ProviderController._without_identity(report, keep_ref=True) for report, _, _ in ordered
    ]
    fetched = [r.fetched_at for r in stripped if r.fetched_at > 0]
    # Only a report fetched after this refresh started proves a vendor was
    # reached. The rest are last-good rows kept for accounts whose probe failed
    # (or a reauth account's final numbers, which keep their old fetched_at).
    fresh = [at for at in fetched if at >= started_at]
    return {
        "reports": _phone_usage_projection(
            stripped, [(index, count) for _, index, count in ordered]
        ),
        # "live" is derived, never claimed.
        "source": "live" if fresh else "cached",
        "may_be_stale": False,
        "cached_at": max(fetched, default=None),
        # The status line's "Updated" time: what THIS refresh fetched, never a
        # kept last-good row -- a yesterday timestamp read as "Updated 3:40 PM"
        # looks like today (review round 1, R2). None when nothing was fetched.
        "refreshed_at": min(fresh, default=None),
        # The OLDEST report is the honest "as of" for the sheet as a whole: the
        # footer's fine print. Additive key, refresh answers only.
        "as_of": min(fetched, default=None),
    }


def _log_phone_refresh_failure(task: "asyncio.Task[Any]") -> None:
    """Retrieve a background phone-refresh exception and log it once, sanitized.

    Only the exception TYPE is logged: the message of a vendor/store error can
    carry account identities or vendor text, and this path exists precisely
    because nobody else will look at it (the request may already have answered
    ``timeout``).
    """
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.warning("phone usage refresh failed in the background (%s)", type(exc).__name__)


def _provider_display_name(provider_id: str) -> str:
    """The registry's human name for ``provider_id`` (the id when it has none).

    The unavailable-catalogue message names providers the way the owner met
    them in ``/login``, which is the registry's ``name`` — the id is an
    implementation spelling and reads as a typo in an error the phone shows.
    """
    from local_operator.providers.registry import get_provider_definition

    definition = get_provider_definition(provider_id)
    return definition.name if definition is not None else provider_id


#: Below this, compression costs more than it saves: the gzip header and the CPU
#: on both ends are not repaid by a few hundred bytes, and every small JSON
#: response on this daemon is well under it.
_GZIP_MIN_BYTES = 1024

#: Safety cap for response buffering inside ``_GzipMiddleware`` (16 MiB).
#: Responses larger than this stream through uncompressed immediately.
_GZIP_MAX_BUFFER_BYTES = 16 * 1024 * 1024

#: Strict media-type allowlist for ``_GzipMiddleware``. ``text/event-stream``
#: (SSE) and binary media are explicitly excluded so live streams never buffer
#: and compressed images/audio/video never waste CPU.
_GZIP_MEDIA_TYPES = frozenset(
    {
        "application/json",
        "text/html",
        "text/css",
        "application/javascript",
        "text/javascript",
        "application/manifest+json",
        "image/svg+xml",
    }
)


def _merge_vary_accept_encoding(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    """Append ``Accept-Encoding`` to ``Vary`` without duplicating tokens."""
    out: list[tuple[bytes, bytes]] = []
    found = False
    for name, value in headers:
        if name.lower() == b"vary":
            found = True
            existing = value.decode("latin-1")
            tokens = [tok.strip().lower() for tok in existing.split(",") if tok.strip()]
            if "accept-encoding" not in tokens and "*" not in tokens:
                merged = f"{existing}, Accept-Encoding" if existing.strip() else "Accept-Encoding"
                out.append((name, merged.encode("latin-1")))
            else:
                out.append((name, value))
        else:
            out.append((name, value))
    if not found:
        out.append((b"vary", b"Accept-Encoding"))
    return out


class _GzipMiddleware:
    """Pure ASGI gzip middleware that strictly exempts SSE and binary responses.

    Mounted inside ``RequestLog`` so per-request logs observe final status and
    headers. Any non-allowlisted media type (including ``text/event-stream``),
    ``HEAD``, non-2xx/204/206/304 status, already-encoded response, or client
    not accepting ``gzip`` passes straight through with zero buffering.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        is_head = str(scope.get("method") or "GET").upper() == "HEAD"
        accept_encoding = ", ".join(
            value.decode("latin-1")
            for name, value in (scope.get("headers") or ())
            if name.lower() == b"accept-encoding"
        )
        wants_gzip = (not is_head) and _accepts_gzip(accept_encoding)

        passthrough = False
        start_message: dict[str, Any] | None = None
        buffer = bytearray()

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal passthrough, start_message
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                status = int(message.get("status", 0))
                raw_headers = list(message.get("headers") or [])
                content_type = ""
                has_encoding = False
                declared_length: int | None = None
                for name, value in raw_headers:
                    lower = name.lower()
                    if lower == b"content-type":
                        content_type = value.decode("latin-1")
                    elif lower == b"content-encoding":
                        has_encoding = True
                    elif lower == b"content-length":
                        try:
                            declared_length = int(value.decode("latin-1").strip())
                        except ValueError:
                            declared_length = None
                media_type = content_type.split(";", 1)[0].strip().lower()
                allowlisted = media_type in _GZIP_MEDIA_TYPES
                if allowlisted and 200 <= status <= 299 and status not in (204, 206):
                    raw_headers = _merge_vary_accept_encoding(raw_headers)
                    message = {**message, "headers": raw_headers}
                should_buffer = (
                    wants_gzip
                    and allowlisted
                    and 200 <= status <= 299
                    and status not in (204, 206)
                    and not has_encoding
                    and (
                        declared_length is None
                        or _GZIP_MIN_BYTES <= declared_length <= _GZIP_MAX_BUFFER_BYTES
                    )
                )
                if not should_buffer:
                    passthrough = True
                    await send(message)
                    return
                start_message = message
                return

            if msg_type == "http.response.body":
                if passthrough or start_message is None:
                    await send(message)
                    return
                chunk = bytes(message.get("body") or b"")
                more_body = bool(message.get("more_body", False))
                if len(buffer) + len(chunk) > _GZIP_MAX_BUFFER_BYTES:
                    # Exceeded safety cap: flush buffered bytes uncompressed and
                    # stream the rest directly without further buffering.
                    passthrough = True
                    await send(start_message)
                    start_message = None
                    if buffer:
                        await send(
                            {"type": "http.response.body", "body": bytes(buffer), "more_body": True}
                        )
                        buffer.clear()
                    await send(message)
                    return
                buffer.extend(chunk)
                if more_body:
                    return
                body_bytes = bytes(buffer)
                buffer.clear()
                pending_start = start_message
                start_message = None
                if len(body_bytes) >= _GZIP_MIN_BYTES:
                    # Offload large payloads (>=16 KiB) so zlib compression
                    # (which releases the GIL in C) never stalls the event loop.
                    if len(body_bytes) >= 16384:
                        packed = await asyncio.to_thread(gzip.compress, body_bytes, 5)
                    else:
                        packed = gzip.compress(body_bytes, compresslevel=5)
                    if len(packed) < len(body_bytes):
                        headers = [
                            (name, value)
                            for name, value in pending_start["headers"]
                            if name.lower() != b"content-length"
                        ]
                        headers.append((b"content-encoding", b"gzip"))
                        headers.append((b"content-length", str(len(packed)).encode("ascii")))
                        pending_start = {**pending_start, "headers": headers}
                        body_bytes = packed
                await send(pending_start)
                await send({"type": "http.response.body", "body": body_bytes, "more_body": False})
                return

            await send(message)

        await self.app(scope, receive, send_wrapper)


def _weak_etag_matches(if_none_match: str, etag: str) -> bool:
    """RFC 9110 §8.8.3.2 weak comparison for ``If-None-Match``."""
    if not if_none_match:
        return False
    target = etag.strip()
    if target.startswith("W/"):
        target = target[2:]
    for part in if_none_match.split(","):
        token = part.strip()
        if not token:
            continue
        if token == "*":
            return True
        if token.startswith("W/"):
            token = token[2:]
        if token == target:
            return True
    return False


def _etag_json_response(
    request: Any,
    payload: Any,
    *,
    headers: dict[str, str] | None = None,
    etag_payload: Any = None,
) -> Any:
    """Compact JSON response with Weak ETag + ``304 Not Modified`` support.

    Uses a weak ETag (``W/"..."``) per RFC 9110 §8.8.3.2 so the same tag stays
    valid across ``Content-Encoding: gzip`` vs ``identity`` representations.
    When ``etag_payload`` is provided, the tag hashes that semantic projection
    (e.g. omitting wall-clock ``generated_at`` stamps) while returning ``payload``.
    """
    from starlette.responses import Response

    hash_raw = (
        json.dumps(etag_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if etag_payload is not None
        else None
    )
    raw = hash_raw if etag_payload is None else None
    if hash_raw is None:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        hash_raw = raw
    etag = f'W/"{hashlib.sha256(hash_raw).hexdigest()[:24]}"'
    out_headers = dict(headers) if headers else {}
    out_headers["ETag"] = etag
    if _weak_etag_matches(request.headers.get("if-none-match", ""), etag):
        out_headers.setdefault("Vary", "Accept-Encoding")
        return Response(status_code=304, headers=out_headers)
    if raw is None:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return Response(content=raw, media_type="application/json", headers=out_headers)


def _accepts_gzip(accept_encoding: str) -> bool:
    """Whether ``Accept-Encoding`` asks for gzip, per RFC 9110 §12.5.3.

    A substring test cannot tell ASKING FOR gzip from REFUSING it: ``gzip;q=0``
    is the spec's way of saying "not acceptable", and reading it as consent
    served a compressed body to a client that had explicitly declined one. That
    is not only a spec violation — a client which does not auto-decode (``urllib``
    does not) gets a ``UnicodeDecodeError`` on the gzip magic bytes rather than
    JSON.

    Deliberately requires gzip to be named EXPLICITLY: a lone ``*`` is left
    un-compressed exactly as before. RFC 9110 would permit treating the wildcard
    as consent, but that would newly compress for clients this daemon has always
    answered in the clear, which is a behaviour change this fix has no reason to
    make. ``identity``, ``deflate``, ``br`` and an absent header keep answering
    uncompressed for the same reason.
    """
    for part in accept_encoding.split(","):
        token, _, params = part.strip().partition(";")
        token = token.strip().lower()
        # ``x-gzip`` is the historical spelling of the same coding.
        if token not in {"gzip", "x-gzip"}:
            continue
        quality = 1.0
        for param in params.split(";"):
            key, _, value = param.partition("=")
            if key.strip().lower() != "q":
                continue
            try:
                quality = float(value.strip())
            except ValueError:
                # An unparseable qvalue is not consent to ignore it; the entry
                # is malformed, so fall back to "not acceptable" rather than
                # compressing on a guess.
                quality = 0.0
        if quality > 0:
            return True
    return False


def _maybe_gzip(request: Any, response: Any) -> Any:
    """Gzip ``response`` in place when the client accepts it and it is worth it.

    PER-ROUTE, not a middleware, and that is the whole design constraint.
    ``GZipMiddleware`` wraps every response including
    ``/api/sessions/{id}/events``, which is a Server-Sent Events stream: gzip
    buffers, so the stream the phone relies on for live turn output would stop
    arriving event-by-event and arrive in compressed blocks instead — trading a
    transfer saving on one endpoint for a broken realtime surface on another.
    Applying it at the one route whose body is large and one-shot keeps the
    streaming routes byte-for-byte untouched.

    ``/api/models`` is that route: the sheet's catalogue is ~234 KB of JSON that
    compresses to ~20 KB, and the phone is typically on a mobile link through a
    tunnel, where that difference is seconds of an empty sheet.
    """
    # BEFORE any early return: a cache keys on the headers of the representation
    # it stored, so announcing this only on the compressed leg leaves the
    # identity response — the variant an intermediary is most likely to keep —
    # looking like the single valid answer for this URL, to be replayed to
    # clients that did ask for gzip and to clients that did not alike.
    response.headers["vary"] = "Accept-Encoding"
    if not _accepts_gzip(request.headers.get("accept-encoding", "")):
        return response
    # Starlette strips a HEAD response's body after the handler returns, so
    # compressing here would advertise the compressed LENGTH for a body the
    # client never receives.
    if getattr(request, "method", "GET").upper() == "HEAD":
        return response
    body = getattr(response, "body", b"")
    if not body or len(body) < _GZIP_MIN_BYTES:
        return response
    packed = gzip.compress(body, compresslevel=6)
    if len(packed) >= len(body):
        # Already-compressed or incompressible payloads grow by the gzip header.
        # JSON never reaches this, but the guard keeps the helper honest for any
        # future route: spending CPU to make a response BIGGER is never right.
        return response
    response.body = packed
    response.headers["content-encoding"] = "gzip"
    response.headers["content-length"] = str(len(packed))
    return response


class _UnreadableAuthStore:
    """A store that answers "I hold no rows" to the one question asked of it.

    Used ONLY when ``AuthStore()`` itself could not open the database, to build
    the cached catalogue that degradation serves. It exists so that path reaches
    ``usable_providers``'s own documented degradation instead of restating the
    rule: with no rows, no provider is claimed connected, and
    ``picker_rows(usable=None)`` lists everything rather than asserting the owner
    owns nothing.

    Every member but the listing raises, which is deliberate rather than lazy.
    This stand-in must never be mistaken for a working store: the only
    legitimate use is the read-only catalogue build below, and a caller that
    tries to log in or persist a credential through it has a bug that should be
    loud rather than silently written to nowhere. The members are spelled out
    (not a ``__getattr__`` catch-all) so it structurally satisfies
    ``ControllerAuthStore`` and a future addition to that protocol fails the
    type check here instead of at runtime on a degraded phone.
    """

    def _unavailable(self, operation: str) -> RuntimeError:
        return RuntimeError(
            f"the credential store is unreadable; {operation} is not available on "
            "the catalogue-only fallback"
        )

    def list_credentials(self, provider: str | None = None) -> list[Any]:
        return []

    def upsert_credential(self, provider: str, credential: dict[str, Any]) -> Any:
        raise self._unavailable("upsert_credential")

    def complete_radient_login(self, result: dict[str, object]) -> "StoredCredential":
        # Unreadable storage cannot admit a login, even with a valid receipt.
        raise self._unavailable("complete_radient_login")

    def retained_radient_login_ids(self) -> tuple[int, ...]:
        # Empty would falsely claim readable history with no retained records.
        raise self._unavailable("retained_radient_login_ids")

    def delete_credentials_for_provider(self, provider: str, disabled_cause: str = "") -> int:
        raise self._unavailable("delete_credentials_for_provider")

    def disable_credential(self, credential_id: int, cause: str) -> None:
        raise self._unavailable("disable_credential")

    def active_local_credential(self, provider: str, endpoint: str) -> Any:
        raise self._unavailable("active_local_credential")

    async def get_oauth_access(self, provider: str, *, read_only: bool = False) -> Any:
        # ``read_only`` is accepted only to match ``ControllerAuthStore`` (the
        # authoring catalogue passes it); this stand-in raises either way.
        raise self._unavailable("get_oauth_access")

    async def get_catalogue_access(self, provider: str) -> Any:
        # This stand-in must fail explicitly, never invent a credential. The
        # controller catches the error and serves its degraded cached/static
        # catalogue without turning an unreadable store into a login success.
        raise self._unavailable("get_catalogue_access")

    async def list_oauth_accesses(self, provider: str) -> list[Any]:
        raise self._unavailable("list_oauth_accesses")

    async def ensure_oauth_fresh(self, credential_id: int) -> dict[str, Any] | None:
        # ``ProviderController.consume_usage_reset`` mints a token through this
        # member (the same one the per-account usage fetch uses). An unreadable
        # store can never mint one, and a spent reset credit cannot be undone,
        # so this refuses loudly rather than letting a degraded catalogue path
        # reach a vendor with an empty token.
        raise self._unavailable("ensure_oauth_fresh")

    def list_oauth_identities(self, provider: str) -> list[Any]:
        raise self._unavailable("list_oauth_identities")

    async def get_api_key(self, provider: str, *, read_only: bool = False) -> str | None:
        # Intentionally ignored, as in ``get_oauth_access`` above.
        raise self._unavailable("get_api_key")


def _queue_first_prompt(root: Path, cwd: str, command: "ContinuationCommand") -> None:
    """Same durable owner row and wake obligation as a runtime handover.

    A boot drain and the live inbox watcher both consume these rows. They
    reconcile command_id with both reservations and the transcript, including
    a retry that reached the normal socket after publication.
    """
    from local_operator.session.runtime.inbox import (
        SOURCE_USER,
        InboxLine,
        append_for_successor,
    )

    directory = _durable_user_session_dir(command.session_id, root=root)
    if directory is None:
        raise KeyError(command.session_id)
    refs = ()
    if command.images:
        from local_operator.session.runtime.server import image_blocks
        from local_operator.session.runtime.serving import _stage_image_refs

        try:
            blocks = image_blocks(command.images)
        except TypeError as exc:
            raise ValueError("invalid_image_uploads") from exc
        if len(blocks) != len(command.images):
            raise ValueError("invalid_image_uploads")
        refs = _stage_image_refs(blocks)
    line = InboxLine(
        text=command.text,
        source=SOURCE_USER,
        sender={"remote_origin": True, "input_surface": "mobile"},
        command_id=command.command_id,
        written_at=time.time(),
        inline_ui=command.inline_ui,
        image_refs=refs,
    )
    if not append_for_successor(root, directory, line, cwd=cwd):
        raise OSError("spool_write_failed")


async def _materialize_start(root: Path, sid: str, chosen: dict[str, str]) -> None:
    """Make the birth resumable BEFORE exposing its SID.

    A spool without a transcript is a ghost to the wake supervisor. A real
    birth row lets the usual recovery path finish the command even if both
    relay and child die before the handshake. Close the writer before spawn.
    """
    from local_operator.session.model_selection import (
        SELECTED_MODEL_CUSTOM_TYPE,
        SELECTION_VERSION,
    )
    from local_operator.session.transcript import Transcript

    def open_birth():
        from local_operator.agent_shell import stamp_agent_shell_session

        directory = root / "sessions" / sid
        stamp_agent_shell_session(directory, created_here=True)
        provider, model_id = chosen["provider"], chosen["model_id"]
        selector = f"{provider}/{model_id}"
        payload = {
            "version": SELECTION_VERSION,
            "selector": selector,
            "boot": selector,
            "effort": chosen.get("effort") or _configured_start_effort(provider, model_id),
        }
        return Transcript(directory, cwd=chosen["cwd"]), payload

    transcript, selection = await asyncio.to_thread(open_birth)
    try:
        await transcript.append_custom(SELECTED_MODEL_CUSTOM_TYPE, selection)
    finally:
        await asyncio.to_thread(transcript.close)


def _resolve_start_model(provider: str | None, model_id: str | None) -> tuple[str, str]:
    """The ``(provider, model_id)`` a phone Start births on, given its choice.

    ONE resolver for the keyed Start route and ``GET /api/models``'s
    ``default``, so what the phone displays as the default and what a Start
    without a model actually runs cannot disagree. It is the constructor's own
    precedence (``session_factory.resolve_hosting_model``: request, then the
    config file) with no agent, which is what a phone-started child resolves
    with. Raises ``ValueError`` when nothing names a pair.
    """
    from argparse import Namespace

    from local_operator.config import ConfigManager
    from local_operator.paths import config_dir
    from local_operator.session_factory import resolve_hosting_model

    return resolve_hosting_model(
        None, Namespace(hosting=provider, model=model_id), ConfigManager(config_dir())
    )


def _effort_ladder(
    provider: str, model_id: str, shipped: "dict[str, frozenset[str]] | None" = None
) -> tuple[list[str] | None, str | None]:
    """``(ladder, spec_default)`` for ``provider/model_id``; ladder ``None`` if unknown.

    ONE answer for both ``GET /api/models`` surfaces -- each row's ``efforts``
    and the ``default.effort`` clamp -- and the SAME answer the child session
    runs on, because it is derived through the child's own constructor:
    ``model.configure.build_model_spec(...).reasoning_efforts`` (provider
    listing memo, then the aggregator router ladder, then the direct DeepSeek
    ladder, then the offline effort table). Reading the table alone published
    ``[]`` for direct DeepSeek V4 (``deepseek-v4-pro`` & co.), whose ladder
    ``build_model_spec`` supplies outside the table, while the session ran
    ``none/low/high/max`` -- a picker that hid a knob the session honoured.

    OFFLINE by construction, because this runs once per catalogue row (~1000)
    inside a request that already pays the live listing: ``info`` comes from
    ``resolve_model_info_paint`` (the in-process memo, else the static
    registry row -- never discovery's HTTP legs), ``build_model_spec``'s own
    listing ladder is memo-only (``_listing_effort``), and a local provider is
    built with ``cached_only=True``. For a shipped registry model that is the
    same ``info`` the child resolves (registry first), which the parity test
    over every shipped model pins.

    Three answers, because the phone needs to tell them apart:

    * the spec's ladder, in its order, when it has one;
    * ``[]`` when the spec has none and the SHIPPED registry lists the model
      for this provider: we describe that model, so the silence is a
      statement -- no effort knob (Claude Haiku 4.5 is the motivating case);
    * ``None`` otherwise (an aggregator's or listing-only id whose ladder only a
      live listing the relay has not read could supply, or a spec that would
      not build): the child may well run a level there, so "none" would be a
      guess.

    ``shipped`` memoises the registry per credential provider: ``_model_rows``
    asks this for ~1000 rows and ``static_models`` copies its map per call.
    """
    from local_operator.model.configure import (
        build_model_spec,
        resolve_model_info_paint,
    )
    from local_operator.model.registry import static_models
    from local_operator.providers.local import LOCAL_PROVIDER_IDS, local_model_spec
    from local_operator.providers.registry import credential_provider_id

    try:
        if provider in LOCAL_PROVIDER_IDS:
            spec = local_model_spec(provider, model_id, cached_only=True)
        else:
            info, _memo_hit = resolve_model_info_paint(provider, model_id)
            spec = build_model_spec(provider, model_id, info=info)
    except Exception:  # noqa: BLE001 -- an unbuildable row is "unknown", not a failed sheet
        logger.debug("mobile models: no spec for %s/%s", provider, model_id, exc_info=True)
        return None, None
    ladder = list(spec.reasoning_efforts or ())
    if ladder:
        return ladder, spec.reasoning_default_effort
    key = credential_provider_id(provider)
    if shipped is None:
        shipped = {}
    if key not in shipped:
        shipped[key] = frozenset(static_models(key))
    return ([] if _shipped_describes(key, model_id, shipped[key]) else None), None


def _shipped_describes(key: str, model_id: str, shipped_ids: "frozenset[str]") -> bool:
    """Whether the shipped registry describes ``model_id`` on credential ``key``.

    Exact membership, plus the SAME Claude model under another spelling -- an
    undated alias of a shipped snapshot (``claude-haiku-4-5`` for
    ``claude-haiku-4-5-20251001``) or a dated snapshot of a shipped undated id.
    ``build_model_spec`` already resolves those through the registry's family
    match (same tier, same version), so the child runs exactly the shipped
    row's (empty) ladder; answering "unknown" there made ``default.effort``
    publish the raw configured level for a model the session runs with none
    (QA round 2, Q1). It reuses ``registry._anthropic_family`` -- the parser
    that family match uses -- so the two cannot disagree on what "same model"
    means. Aggregators are excluded: their live listing, which the relay has
    not read, is what can speak for a ladder there.
    """
    if model_id in shipped_ids:
        return True
    from local_operator.model.registry import _anthropic_family
    from local_operator.providers.registry import AGGREGATOR_PROVIDERS

    if key in AGGREGATOR_PROVIDERS:
        return False
    wanted = _anthropic_family(model_id)
    return wanted is not None and any(_anthropic_family(row) == wanted for row in shipped_ids)


def _models_payload() -> dict[str, Any]:
    """The whole ``GET /api/models`` body: the rows, then the default marker.

    The default is resolved after the listing and can never fail the sheet:
    ``_configured_default`` answers ``None`` for any config it cannot resolve,
    which the phone renders as "unavailable". Raises whatever ``_list_models``
    raises, which the route answers as a 502.
    """
    models, provider_status = _list_models()
    payload: dict[str, Any] = {"models": models, "default": _configured_default()}
    if provider_status:
        # ADDITIVE and omitted when empty, the ``efforts`` convention: an older
        # relay never sends it, so a client already has to read absence as
        # "nothing to act on", and a healthy owner's body stays byte-identical.
        payload["provider_status"] = provider_status
    return payload


def _file_stat(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


#: ``(config root, auth.db stats) -> credential digest`` for the last read, so
#: an untouched database answers from a stat. One entry: there is one config
#: root per daemon. Written from worker threads; a whole-tuple assignment is
#: atomic, and the worst race is one extra read-only query.
_CREDENTIAL_DIGEST_MEMO: tuple[Any, Any] | None = None


def _credential_digest(root: Path) -> tuple[Any, ...] | None:
    """:meth:`AuthStore.credential_identity_digest` over a read-only open.

    The stat pre-check only skips the query: the stats move on every lease
    and block write (that is R1's whole problem), but the digest under them
    then comes back equal, which is what keeps the memo key still.
    """
    global _CREDENTIAL_DIGEST_MEMO
    db = root / "auth.db"
    stats = (str(root), _file_stat(db), _file_stat(root / "auth.db-wal"))
    memo = _CREDENTIAL_DIGEST_MEMO
    if memo is not None and memo[0] == stats:
        return memo[1]
    from local_operator.providers.auth_store import AuthStore

    try:
        # ``open_read_only``: no mkdir, no O_CREAT, no WAL pragma, no DDL -- a
        # key read on every request must never write the operator's store.
        store = AuthStore.open_read_only(db)
    except Exception:
        logger.debug("mobile models: credential digest unreadable", exc_info=True)
        return None
    try:
        digest = store.credential_identity_digest()
    finally:
        store.close()
    if digest is not None:
        _CREDENTIAL_DIGEST_MEMO = (stats, digest)
    return digest


def _models_fingerprint() -> tuple[Any, ...]:
    """What, having changed, makes a memoised model sheet WRONG rather than old.

    The listing is authorized by the persisted credentials and its default
    comes from ``config.yml``. The credentials half is the digest of WHICH
    credentials exist and can authorize (:func:`_credential_digest`), not the
    ``auth.db`` file stats: the same database takes refresh leases, blocks and
    token refreshes from every concurrent session, and keying on its bytes
    rebuilt the sheet on nearly every open (PR #4020 agent review, R1). A
    login, logout, disable or default change is still visible to the very next
    request; only provider-side catalogue drift waits on the TTLs above.

    When the digest cannot be read, the key falls back to the file stats --
    churny, but never a reason to serve a sheet built under other credentials.
    """
    from local_operator.paths import config_dir

    root = config_dir()
    config = _file_stat(root / "config.yml")
    digest = _credential_digest(root)
    if digest is None:
        auth = (_file_stat(root / "auth.db"), _file_stat(root / "auth.db-wal"))
        return (str(root), "stat", auth, config)
    return (str(root), "digest", digest, config)


class _PeerRowsRefresher:
    """Answer ``include_peers`` from the cached mesh listing; refresh it off-path.

    WHY: the phone asks ``include_peers=true`` on BOTH list transports
    (local-operator-mobile ``connection-provider``), and the federated listing
    behind it (``session.peer_rows.read_listing``) is a blocking fan-out to
    every peer device, cached for ``LISTING_TTL_S`` (20 s). Measured on the
    operator's mesh, read-only, through that exact function: 2,796 / 1,187 /
    1,098 / 1,296 ms for 202 rows. Every resume after 20 s of quiet therefore
    waited on it inside ``GET /api/sessions`` (the operator's log: 1,974 ms and
    3,930 ms, both on a resume), and an open stream stalled one repaint per TTL.

    WHAT CHANGES, and the compatibility argument: the frame shape is untouched;
    only WHEN remote rows are fresh moves. With a listing cached (any age), the
    frame projects it at once and ONE background read refreshes it; when that
    read lands it rings the list (``notify_list_changed``), so every open
    ``/api/sessions/events`` stream -- which the phone opens beside the GET --
    repaints with the fresh rows within the fan-out's own duration. A shipped
    client already treats each frame as a full repaint, so an older-then-newer
    pair of frames is the ordinary case for it. With NO listing yet (first
    read since the daemon started, or only a seeded row), the frame waits for
    the read exactly as before: there is nothing honest to show instead.

    A refresh rings ONLY when its rows or unanswered set differ from the entry
    it replaced (agent review R2). The entry is stamped with the read's start,
    so a fan-out that takes the TTL (a black-holed member spends
    ``LISTING_CLIENT_TIMEOUT_S`` = the TTL) lands already stale; an
    unconditional ring made the open stream rebuild, see a stale entry and
    start the next read -- back-to-back fan-outs on an idle machine.

    One task per config root (R3): production has one root per daemon, but a
    read for another root must never be answered by the first root's task.

    SHUTDOWN (QA round 1, Q1 -- documented, not changed): a stop that lands
    while a background refresh is in flight waits for that fan-out (at most
    ``LISTING_CLIENT_TIMEOUT_S``), because ``asyncio.run`` joins the default
    executor the read runs on. The task itself is cancelled cleanly and nothing
    leaks. Not joining would mean a daemon thread abandoned mid-read at
    interpreter exit; before this class an in-flight request's inline read
    held exit the same way, so the bounded wait is the safer trade.

    Loop-confined; the read and the projection run on worker threads.
    """

    def __init__(self, on_refreshed: Callable[[], None]) -> None:
        self._on_refreshed = on_refreshed
        self._tasks: dict[str, asyncio.Future[None]] = {}

    async def rows(self, root: Path, pinned: set[str]) -> list[dict[str, Any]]:
        from local_operator.session import peer_rows

        age = peer_rows.listing_age_s(root)
        if age is None or not math.isfinite(age):
            # Cold: share one read with every concurrent frame (the phone's GET
            # and its stream arrive together), shielded so a hung-up client
            # cannot cancel the read the others wait on.
            with contextlib.suppress(Exception):
                await asyncio.shield(self._start(root))
        elif age >= peer_rows.LISTING_TTL_S:
            self._start(root)
        # ``inf``: project the cache, never dial here. If the cold read failed
        # and left no entry, this falls back to the listing's own inline read.
        return await asyncio.to_thread(
            mobile_mesh.remote_session_rows, root, pinned=pinned, ttl_s=math.inf
        )

    def _start(self, root: Path) -> "asyncio.Future[None]":
        task = self._tasks.get(str(root))
        if task is None or task.done():
            task = asyncio.ensure_future(self._run(root))
            task.add_done_callback(lambda done: done.cancelled() or done.exception())
            self._tasks[str(root)] = task
        return task

    async def _run(self, root: Path) -> None:
        from local_operator.session import peer_rows

        before = peer_rows.cached_listing(root)
        try:
            # ``ttl_s=0``: the forced read; the age check above already decided.
            after = await asyncio.to_thread(peer_rows.read_listing, root, ttl_s=0)
        except Exception:
            logger.warning("mobile list: peer listing refresh failed", exc_info=True)
            raise
        if after != before:
            self._on_refreshed()


class _ModelsMemo:
    """Single-flight, stale-while-revalidate memo for the model sheet's body.

    WHY: the build is 140-500 ms of GIL-holding work, plus provider round trips
    when a listing is past ``PICKER_TTL_S`` (see :data:`MODELS_FRESH_S` and
    :data:`MODELS_STALE_S` for the measurements). It ran per request, the app
    asks twice per open, and the burst of a phone resuming (sessions list,
    streams, asks, models, directories at once) contended for the same GIL, so
    the whole resume -- not just this sheet -- paid it.

    THE INVARIANT: a served body was built under the CURRENT fingerprint
    (credentials + config, :func:`_models_fingerprint`). Within that, a body
    younger than ``fresh_s`` is served outright; one younger than ``stale_s`` is
    served while ONE background rebuild runs; anything else (no body, another
    fingerprint, too old) waits for a build. Concurrent waiters share one
    build, and a failed build is never stored, so an error stays a per-request
    502 exactly as before and the next request retries.

    Loop-confined: every method runs on the daemon's event loop; only the
    builder and the fingerprint run on worker threads.
    """

    def __init__(
        self,
        build: Callable[[], dict[str, Any]],
        fingerprint: Callable[[], Any],
        *,
        fresh_s: float | None = None,
        stale_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._build = build
        self._fingerprint = fingerprint
        # Read at call time, not import time, so a test can patch the module
        # constants without reaching into an instance.
        self._fresh_s = fresh_s
        self._stale_s = stale_s
        self._clock = clock
        self._value: dict[str, Any] | None = None
        self._value_key: Any = None
        self._value_at = 0.0
        self._task: asyncio.Future[dict[str, Any]] | None = None
        self._task_key: Any = None

    async def get(self) -> dict[str, Any]:
        key = await asyncio.to_thread(self._fingerprint)
        fresh_s = MODELS_FRESH_S if self._fresh_s is None else self._fresh_s
        stale_s = MODELS_STALE_S if self._stale_s is None else self._stale_s
        if self._value is not None and self._value_key == key:
            age = self._clock() - self._value_at
            if age < fresh_s:
                return self._value
            if age < stale_s:
                self._start(key)
                return self._value
        # Shielded: a phone that hangs up must not cancel the build every other
        # waiter (and the memo) is sharing.
        return await asyncio.shield(self._start(key))

    def _start(self, key: Any) -> "asyncio.Future[dict[str, Any]]":
        task = self._task
        if task is not None and not task.done() and self._task_key == key:
            return task
        task = asyncio.ensure_future(self._run(key))
        # A background refresh nobody awaits must not log "exception never
        # retrieved"; the failure is already logged in ``_run``.
        task.add_done_callback(lambda done: done.cancelled() or done.exception())
        self._task, self._task_key = task, key
        return task

    async def _run(self, key: Any) -> dict[str, Any]:
        try:
            value = await asyncio.to_thread(self._build)
        except Exception:
            logger.warning("mobile models: catalogue build failed", exc_info=True)
            raise
        # The build began under ``key``; a credential change during it shows up
        # as a different fingerprint on the next request, which rebuilds.
        self._value, self._value_key, self._value_at = value, key, self._clock()
        return value


def _configured_start_effort(provider: str, model_id: str) -> str | None:
    """Offline by construction: a Start must never wait for a provider listing."""
    from local_operator.config import ConfigManager
    from local_operator.model.effort import (
        configured_effort,
        resolve_configured_effort_in,
    )
    from local_operator.paths import config_dir

    configured = configured_effort(ConfigManager(config_dir()))
    ladder, spec_default = _effort_ladder(provider, model_id)
    # A sentinel seed such as Radient ``auto`` outranks the standing level.
    if ladder is None:
        return configured
    return resolve_configured_effort_in(tuple(ladder), spec_default, configured)


def _configured_default() -> dict[str, Any] | None:
    """The model and effort a Start with no selection births on, or ``None``.

    Published so the phone never has to invent a default (the build-453 app
    painted the top-ranked catalogue row as "the default" because the relay
    named none). ``None`` -- not an absent key -- means "this relay resolved no
    default", which the client renders as unavailable rather than guessing; an
    ABSENT key means an older relay that does not publish one.

    ``effort`` follows :func:`_effort_ladder`, the ladder each row's
    ``efforts`` publishes:

    * a known ladder: the configured ``model_effort`` CLAMPED to it
      (``model.effort.resolve_configured_effort_in`` against the spec's ladder and
      ``reasoning_default_effort`` -- the call the child's configure path
      makes), i.e. the level the turn will actually send, or the spec's
      default when nothing is configured;
    * a known empty ladder: ``None`` -- the model exposes no levels;
    * an unknown model: the RAW configured ``model_effort`` (``None`` when
      unset). The child clamps against the spec's ladder, which a provider
      listing may supply, so publishing ``None`` there told the phone "no
      effort" while the child could run the configured level. The raw value is
      the honest unclamped answer; the child still clamps it at birth.

    Never raises: a broken config must cost the sheet its default marker, not
    its whole model list.
    """
    try:
        provider, model_id = _resolve_start_model(None, None)
        effort = _configured_start_effort(provider, model_id)
    except Exception:  # noqa: BLE001 -- no default is an answer, not a fault
        logger.debug("mobile models: no configured default", exc_info=True)
        return None
    return {
        "selector": f"{provider}/{model_id}",
        "provider": provider,
        "model_id": model_id,
        "effort": effort,
    }


def _model_rows(rows: "list[Any]") -> list[dict[str, Any]]:
    """Serialize ranked picker rows into the sheet's wire objects.

    The field set is what the phone RENDERS, deliberately. Shipping the whole
    row was 301 KB over a tunnel, 159 KB of which was
    ``context_window``/``input_price``/``output_price``/``routed`` — fields no
    ``.tsx`` in the bundle reads. A forward-looking payload is not free when the
    consumer is a phone on a mobile link; re-add a field here when a surface
    actually renders it.
    """
    # One registry memo for the whole listing: ``_effort_ladder`` is asked
    # once per row (~1000) and ``static_models`` copies its map per call.
    shipped: dict[str, frozenset[str]] = {}
    return [
        {
            "selector": row.selector,
            "provider": row.provider,
            "model_id": row.model_id,
            # ``name`` is pre-existing and keeps its meaning: a DISPLAY name for
            # this model. It is sourced from ``listing_name`` — the listing's OWN
            # human name — rather than from ``label``, because ``label`` is the
            # picker's resolved form and ``naming._unambiguous_name`` refuses a
            # RESELLER's name there (the two shipped aggregators share ~398 of
            # ~400 names, so a name alone cannot say which route answers, and the
            # route is what differs in price and quota). That refusal is right on
            # the TUI, whose row paints a separate selector column; here the row
            # has two slots and the provider slot ALREADY carries the route, so
            # the same rule left 916 of 996 rows rendering ``anthropic/claude-
            # opus-5`` where the desktop renders ``Claude Opus 5``. Falling back
            # through ``label`` and then the id keeps a row that named nothing
            # rendering exactly as it did.
            "name": (
                row.listing_name
                or (row.label if row.label and row.label != row.selector else "")
                or row.model_id
            ),
            # ``label`` stays EXACTLY as the TUI spells it, unresolved names and
            # all — it is the parity contract, not a display fallback, and a
            # surface comparing the two must see the same string the desktop got.
            "label": row.label,
            "connected": row.connected,
            "aggregated": row.aggregated,
            # ``efforts``: the levels the effort picker may offer for this row, from
            # the same ladder ``default.effort`` is clamped to (``_effort_ladder``).
            # ``[]`` = the model has no effort knob. The key is OMITTED, not
            # ``null``, when the relay does not know the ladder -- what an older
            # relay (which never sends it) means too, so a client has ONE "unknown"
            # spelling: offer the full vocabulary and let the session clamp.
            **_efforts_field(row.provider, row.model_id, shipped),
        }
        for row in rows
    ]


def _efforts_field(
    provider: str, model_id: str, shipped: "dict[str, frozenset[str]]"
) -> dict[str, list[str]]:
    """``{"efforts": ladder}`` for a known ladder, ``{}`` for an unknown one."""
    ladder, _default = _effort_ladder(provider, model_id, shipped)
    return {} if ladder is None else {"efforts": ladder}


def _list_models() -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """The model sheet's rows: what the owner can run, ranked exactly as ``/model``.

    Returns ``(rows, provider_status)``. ``provider_status`` is
    :meth:`ProviderController.provider_notices` over the live pass's statuses
    -- provider id -> ``{"status", "name"}`` for a state the owner must act on
    (today only ``reauth_required``: a stored sign-in whose grant the IdP
    refused for good). It is the same map the desktop route publishes, so the
    phone and the desktop say "sign in again" from one fact; it carries no
    credential detail because it crosses the tunnel.

    THE SAME CATALOGUE AND THE SAME ORDER AS THE DESKTOP, by construction rather
    than by convention. This used to walk ``model/registry.SupportedHostingProviders``
    and emit rows in registry order, which broke in three measurable ways:

    * ORDER. 962 rows went out grouped radient(445) > openai(12) > anthropic(18)
      > openrouter(445) > …, so ~445 aggregated Radient rows rendered before the
      first direct provider — roughly 45 phone screens of scrolling to reach
      ``anthropic/``. The sheet looked like it only knew Radient and OpenRouter.
      :func:`picker_rows` is the TUI's own ranking (direct-connected first,
      newest version first, aggregators last), so the two surfaces cannot drift.
    * COVERAGE. ``SupportedHostingProviders`` is the stale enumeration; the live
      one is ``providers.registry.PROVIDER_REGISTRY``. A phone therefore could
      not see ``alibaba-token-plan``, ``openai-device``, ``radient-key``,
      ``xai-oauth`` or ``zai-oauth`` at all, even fully logged in to them.
    * FRESHNESS. Non-aggregators were served from the SHIPPED registry, which
      offers ids the provider has since withdrawn (11 dead OpenAI ids the TUI's
      live catalogue does not list) and misses anything released after the last
      release of this package.

    Only PERSISTED credentials authorize a listing here — see
    :meth:`ProviderController.persisted_providers`. A service manager's ambient
    environment must never add an account to a picker reachable over a tunnel,
    which is exactly the rung that separates that method from ``usable_providers``.

    ONE catalogue per request, chosen by whether the credential question could
    be answered — NOT the picker's stale-then-update. The TUI paints
    ``initial_catalogue()`` and repaints on the live result because it has two
    frames to spend; this endpoint answers a single synchronous HTTP request, so
    a first catalogue would never be rendered and building one on the normal path
    is pure cost (measured: 1455 entries, 18 ms, discarded). The cached catalogue
    is therefore built only where it is the ANSWER — when the store could not be
    read and a live fetch would be unauthorized guessing.

    The live pass asks for :data:`PICKER_TTL_S` rather than discovery's 24 h
    default for the same reason the TUI does — opening the sheet is the one
    moment a fresh list is worth a request — and the fetch runs off the relay's
    event loop, which must never block on a provider round trip.
    """
    from contextlib import closing

    from local_operator.config import ConfigManager
    from local_operator.model.configure import _openai_use_max_context_window
    from local_operator.paths import config_dir
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.catalogue import picker_rows
    from local_operator.providers.controller import PICKER_TTL_S, ProviderController

    directory = config_dir()
    try:
        settings = dict(ConfigManager(directory).get_config().values)
    except Exception:  # noqa: BLE001 — an unreadable config must not empty the sheet
        settings = {}
    use_max_context = _openai_use_max_context_window(settings)
    try:
        store = AuthStore()
    except (sqlite3.Error, OSError) as exc:
        # The store could not be OPENED. This is the same rung
        # ``persisted_providers`` documents as ``None`` — "cannot tell" — and it
        # has to be caught HERE because that is where the read happens:
        # ``AuthStore.__init__`` connects eagerly, so an unreadable ``auth.db``
        # raised out of the constructor before the method with the degradation
        # was ever called, and the phone got a 502 carrying a raw SQLite string
        # instead of the cached list. 502-ing claims less than the app knows —
        # the disk cache still describes the catalogue — so the degradation
        # runs the same way the documented one does: show the cached models,
        # fetch nothing, because "which accounts may I speak for" is exactly the
        # question that just failed.
        logger.warning("credential store unreadable; serving the cached catalogue: %s", exc)
        # ``_UnreadableAuthStore`` rather than a bespoke branch: it makes
        # ``usable_providers()`` take its OWN documented degradation, so this
        # path produces exactly the catalogue an unreadable store already
        # produces one layer down — every model listed, none claimed
        # unconnected — instead of a second, drifting statement of that rule.
        controller = ProviderController(_UnreadableAuthStore())
        cached_rows, _cached_hidden = picker_rows(
            controller.initial_catalogue(),
            usable=None,
            use_max_context=use_max_context,
        )
        # No live pass ran, so there are no statuses to report.
        return _model_rows(cached_rows), {}
    with closing(store):
        controller = ProviderController(store, directory)
        admitted = controller.persisted_providers()
        statuses: dict[str, str] = {}
        if admitted is None:
            # The credential store could not be READ. Serving the cached
            # catalogue is right — an empty sheet would claim the owner owns no
            # models — but a live fetch is not, because "which accounts may I
            # speak for" is the question that just failed to resolve. This is
            # the ONE path that wants the cached catalogue, which is why it is
            # built here rather than unconditionally above: on every normal
            # request the live pass replaces it wholesale, so building it there
            # cost 1455 entries and ~18 ms per request for a value nothing read.
            entries = controller.initial_catalogue()
        else:
            # ``asyncio.run`` is safe here: ``api_models`` offloads this whole
            # synchronous helper to a worker thread, so there is no running loop
            # on it to clash with.
            entries, statuses = asyncio.run(
                controller.live_catalogue(ttl_s=PICKER_TTL_S, providers=admitted)
            )
        rows, _hidden = picker_rows(
            entries,
            usable=admitted,
            use_max_context=use_max_context,
        )
    if not rows:
        # A failed cold fetch is not an authoritative empty inventory — the same
        # rule this endpoint has always had, restated against the controller's
        # per-provider statuses. A provider counts as unavailable when it
        # contributed NO rows and did not say ``empty``: ``empty`` is the
        # provider itself answering "I list no models", which is a real answer,
        # while ``static``/``stale``/``unauthenticated`` on an aggregator (which
        # bundles nothing) means the listing never landed. Keep the message
        # credential-free while making a retry/re-login actionable.
        listed_providers = {entry.provider for entry in entries}
        unavailable = sorted(
            _provider_display_name(provider)
            for provider, status in statuses.items()
            if status != "empty" and provider not in listed_providers
        )
        if unavailable:
            raise RuntimeError(
                f"Model catalogue unavailable for {', '.join(unavailable)}; "
                "retry or log in again"
            )
    return _model_rows(rows), ProviderController.provider_notices(statuses)


#: The login page is server-rendered (not part of the SPA) so the auth gate
#: has zero client-side surface: no bundle, no router state, no way for a
#: stale cached SPA to sit in front of a password form.
#:
#: `role="alert"` on the refusal is the whole fix for U3 (mobile UX batch 2):
#: a bad POST re-renders this page with the field refocused and cleared, and
#: without a live region a screen-reader user was told nothing about the
#: failed attempt (measured: `role` null, parent `aria-live` null).
def _render_login_html(*, error: bool = False) -> str:
    """Resolve at the request boundary, not import time or browser preferences.

    The gate precedes the SPA/bootstrap and must work without JavaScript.
    Escape catalogue output even in text nodes: translator-supplied markup must
    never execute on the authentication surface. One-pass substitution prevents
    translated text resembling a token from being substituted twice.
    """
    locale = resolve_language()
    messages: dict[str, Msg] = {
        "TITLE": relay_login.page_title(),
        "PASSWORD": relay_login.password_label(),
        "SUBMIT": relay_login.submit_label(),
        "ERROR": relay_login.error_password(),
    }
    # Language-of-page describes the copy actually rendered, not preference.
    # A shipped locale may lack this newly extracted namespace; select its
    # English fallback once so assistive pronunciation and direction agree
    # with every message. Never probe any locale the backend did not resolve.
    try:
        source = catalogues.load_catalogue(locale, "relay.login")
        # A valid map can still be empty/partial. Include the refusal even on
        # GET so a failed attempt cannot switch languages or silently mix
        # English per-key fallback under non-English page metadata.
        if not {message.code for message in messages.values()}.issubset(source):
            locale = "en"
    except (catalogues.CatalogueNotFound, catalogues.CatalogueInvalid):
        locale = "en"

    def text(message: Msg) -> str:
        return html.escape(render(message.code, message.params, locale=locale))

    values = {
        "LANG": html.escape(locale, quote=True),
        "DIR": locale_direction(locale),
        "MARK_DATA_URI": html.escape(_mark_data_uri(), quote=True),
        "TITLE": text(messages["TITLE"]),
        "PASSWORD": text(messages["PASSWORD"]),
        "SUBMIT": text(messages["SUBMIT"]),
        "ERROR": (
            '<p class="error" role="alert">' + text(messages["ERROR"]) + "</p>" if error else ""
        ),
    }
    return re.sub(r"__([A-Z_]+)__", lambda match: values[match[1]], _LOGIN_HTML)


# The password input alone carries `dir="ltr"` (design round 1, D7 / QA Q-9): the
# page is `dir="rtl"` for RTL locales (Urdu, Arabic), and a field inheriting it puts
# the caret, and any Latin password, on the wrong edge. The label, submit and error keep the page
# direction — they are translated copy.
# Installed-app identity for "Add to Home Screen". ``display: standalone`` is what
# gives the client its full-screen shell (and what ``isStandalone`` in
# ``web/src/lib/viewport.ts`` keys the wide-view opt-out off). Colours match the
# ``theme-color`` meta and the login page ground.
_WEB_MANIFEST: dict[str, Any] = {
    "name": "local operator",
    "short_name": "lop",
    "start_url": "./",
    "scope": "./",
    "display": "standalone",
    "background_color": "#14110c",
    "theme_color": "#14110c",
    "icons": [{"src": "./mark.png", "sizes": "256x256", "type": "image/png"}],
}

_LOGIN_HTML = """<!doctype html>
<html lang="__LANG__" dir="__DIR__">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#14110c">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="local operator">
<link rel="manifest" href="manifest.webmanifest">
<link rel="apple-touch-icon" href="mark.png">
<!-- Inline PNG data URI needs no fetch behind Cloudflare Access or pre-auth and
     sorts ahead of http(s) in TabFaviconStore candidates; the relative favicon.ico
     link + route serve direct ICO fetchers without escaping a path-mounted tunnel. -->
<link rel="icon" type="image/png" sizes="256x256" href="__MARK_DATA_URI__">
<link rel="icon" type="image/x-icon" sizes="16x16 32x32 48x48" href="favicon.ico">
<title>__TITLE__</title>
<style>
  /* Values from local_operator/tui/theme.py BRAND_TOKENS.dark — the login
     page is server-rendered so the auth gate has zero client-side surface,
     so it tracks the TUI's own tokens by hand. Keep the two in sync: the
     TUI palette is the brand. Layout follows the TUI welcome lockup
     (welcome.py): the mark, then the letterspaced wordmark, then the
     form — no box, no accent spent on the identity. */
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0;
    min-height: 100dvh;
    display: grid;
    place-items: center;
    padding: max(env(safe-area-inset-top), 32px) 24px max(env(safe-area-inset-bottom), 32px);
    background: #14110c;                           /* bg */
    color: #e9e5db;                                /* fg */
    font: 16px/1.5 -apple-system, "SF Pro Text", system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  form {
    display: flex;
    flex-direction: column;
    align-items: stretch;
    width: min(320px, 100%);
  }
  .lockup {
    display: flex;
    flex-direction: column;
    align-items: center;
    margin-bottom: 40px;
  }
  .mark {
    width: 72px;
    height: 72px;
    display: block;
    /* The PNG is already tinted to TUI dim (#837c6d); do not fade it
       further — opacity on a white glyph is what made it read cooler
       and brighter than the TUI rest colour. */
  }
  h1 {
    margin: 20px 0 0;
    font-size: 13px;
    font-weight: 500;
    letter-spacing: 0.18em;
    text-transform: lowercase;
    color: #e9e5db;                                /* fg — the brightest row */
    text-align: center;
  }
  .field { display: flex; flex-direction: column; gap: 8px; }
  label {
    font-size: 12px;
    letter-spacing: 0.04em;
    color: #837c6d;                                /* dim */
  }
  input {
    font-size: 16px;                               /* iOS no-zoom floor */
    line-height: 1.4;
    padding: 14px 16px;
    border-radius: 10px;                           /* radius-md */
    border: 1px solid #3b3527;                     /* edge */
    background: #1e1a14;                           /* surface */
    color: #e9e5db;
    width: 100%;
    -webkit-appearance: none;
    appearance: none;
  }
  input::placeholder { color: #837c6d; }           /* dim */
  input:focus {
    outline: 2px solid #38c96a;                    /* accent — the one green */
    outline-offset: 1px;
    border-color: transparent;
  }
  button {
    margin-top: 20px;
    font-size: 15px;
    font-weight: 500;
    letter-spacing: 0.01em;
    padding: 14px 16px;
    min-height: 48px;
    border: 1px solid #3b3527;                     /* edge — not a filled bar */
    border-radius: 10px;
    background: #1e1a14;                           /* surface */
    color: #e9e5db;                                /* fg */
    cursor: pointer;
    -webkit-appearance: none;
    appearance: none;
  }
  button:active { background: #272219; }           /* raised */
  .error {
    color: #ef8078;                                /* danger */
    text-align: center;
    margin: 0 0 16px;
    font-size: 13px;
  }
</style>
</head>
<body>
<form method="post" action="/login">
  <div class="lockup">
    <img class="mark" src="__MARK_DATA_URI__" width="72" height="72" alt="">
    <h1>local operator</h1>
  </div>
  __ERROR__
  <div class="field">
    <label for="password">__PASSWORD__</label>
    <input id="password" type="password" name="password" dir="ltr"
           autocomplete="current-password" autofocus required>
  </div>
  <button type="submit">__SUBMIT__</button>
</form>
<script>
  /* U2: clear private authenticated state (uncertain command envelopes and
     drafts) whenever the unauthenticated login screen is shown. This is the
     one reachable, WebKit-safe cleanup path: logout, an expired cookie, and a
     401-driven reload ALL land here, and this runs in the page's own engine
     rather than depending on the `Clear-Site-Data` response header, which
     WebKit (the iOS phone target) may ignore. It deliberately does NOT touch
     theme or other non-private preferences — only the two private prefixes,
     kept in sync with web/src/private-storage.ts. */
  (function () {
    try {
      var prefixes = ["lo-mobile-command:", "lo-mobile-draft:"];
      for (var i = localStorage.length - 1; i >= 0; i--) {
        var key = localStorage.key(i);
        if (!key) continue;
        for (var p = 0; p < prefixes.length; p++) {
          if (key.indexOf(prefixes[p]) === 0) {
            localStorage.removeItem(key);
            break;
          }
        }
      }
    } catch (e) {
      /* Private mode or a storage-disabled engine has nothing to clear. */
    }
  })();
</script>
</body>
</html>
"""
