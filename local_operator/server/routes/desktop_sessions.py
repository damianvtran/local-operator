"""Additive authenticated session API; legacy per-turn chat stays unchanged."""

from __future__ import annotations

import asyncio
import base64
import functools
import inspect
import json
import logging
import pathlib
import sqlite3
import stat
import sys
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Iterator, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager, suppress
from itertools import islice
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Callable,
    Final,
    Literal,
    NamedTuple,
    cast,
)

from anyio import CancelScope
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Path,
    Query,
    Request,
    UploadFile,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    field_validator,
    model_serializer,
    model_validator,
)
from starlette.background import BackgroundTask
from starlette.types import Receive, Scope, Send

from local_operator.asks import surfaces
from local_operator.harness.types import ModelSpec
from local_operator.i18n.keys import tui_profile_actions as _pa
from local_operator.i18n.keys import wire_errors_desktop as _wd
from local_operator.media import (
    SUPPORTED_AUDIO_MIME_TYPES,
    SUPPORTED_IMAGE_MIME_TYPES,
    SUPPORTED_VIDEO_MIME_TYPES,
)
from local_operator.network.projection import ProjectionRefusal

# Preserve the private import surface while sharing cancellation-safe ownership.
from local_operator.owned_tasks import join_owned as _join_owned
from local_operator.server import early_paint_hold, interaction_timing
from local_operator.server.desktop import require_desktop
from local_operator.server.models.desktop_mesh import MESH_ID_PATTERN
from local_operator.server.models.desktop_sessions import (
    AdmissionStatus,
    AnswerReceipt,
    ArchiveState,
    AttentionState,
    CheckpointManifest,
    CheckpointWarmReceipt,
    ChildTrajectoryRelease,
    ChildTrajectoryWindow,
    ChildTranscriptPage,
    CommandReceipt,
    CreatedSession,
    DeletedSession,
    DraftPreviewPayload,
    DraftReceipt,
    HistoryPage,
    HistoryRowRange,
    HistorySpanPage,
    InterruptReceipt,
    JobCancelReceipt,
    MessageAdmission,
    MoveReceipt,
    NotificationClaim,
    PinState,
    PresenceReceipt,
    SessionFind,
    SessionList,
    SessionSearch,
    SessionSnapshot,
    StoredFile,
    SupplementReceipt,
    TemporaryState,
    ToolCallDiffPage,
    WarmReceipt,
    WatchReceipt,
)
from local_operator.server.models.schemas import CRUDResponse
from local_operator.server.retire import RETIRING_STATE_ATTR, DaemonRetiring
from local_operator.server.utils.browser_owner_status import (
    BrowserOwnerQuery,
    BrowserOwnerStatus,
    read_browser_owner_status,
)
from local_operator.server.utils.desktop_commands import OWNER_COMMANDS, native_action
from local_operator.server.utils.desktop_feed import DesktopFeed
from local_operator.server.utils.desktop_receipts import (
    DesktopReceipts,
    ReceiptConflict,
    ReceiptStoreIdentityError,
    ReceiptStoreSafetyError,
)
from local_operator.server.utils.desktop_sessions import (
    ADMISSION_FAILED_FRAME,
    CHILD_PAGE_LIMIT,
    FAILED_ADMISSION_STATUS,
    SUBSCRIBER_COUNT,
    WARM_FACADE_CANDIDATE_LIMIT,
    DesktopSessionBridge,
    DesktopSessions,
    DraftAlreadyMaterialised,
    LegacySubscriberDuringMove,
    OpenFrameTiming,
    PeerAttachmentFile,
    PeerAttachmentOutdated,
    PeerAttachmentRetryable,
    PeerAttachmentUnavailable,
    PeerSessionOwnerChanged,
    PeerSessionUnreachable,
    PreEncodedFrame,
    RemoteViewDenied,
    SessionDeletionRefused,
    SubagentChildUnavailable,
    TemporaryRefusal,
    consume_prewarm_handoff,
    facade_of,
    handoff_read_attach_outran_s,
    listed_facade_head_ids,
    move_session,
    resolve_working_directory,
    temporary_deleted_refusal,
)
from local_operator.server.utils.executors import (
    run_background,
    run_interactive,
    run_open_meta,
    run_snapshot,
)
from local_operator.server.utils.lazy_import import import_off_loop
from local_operator.server.utils.store_failures import (
    STORE_BUSY,
    STORE_OUT_OF_SPACE,
    StoreFailure,
    display_root,
    sqlite_store_failure,
    store_failure,
)
from local_operator.session import (
    checklist,
    compression,
    index_read_model,
    open_trace,
    transcript_index,
)
from local_operator.session.attached import RuntimeUnresponsiveError
from local_operator.session.attention import (
    BULK_RECEIPT_SESSION_ID_PATTERN,
    SUPERSEDED_TOKEN_CODE,
    SupersededCompletionToken,
)
from local_operator.session.catalog import (
    CATALOGUE_SORT_ACTIVITY,
    CATALOGUE_SORTS,
    SCOPE_KINDS,
    SCOPE_NAME_MAX_LENGTH,
    CatalogueScope,
)
from local_operator.session.checkpoint_naming import MAX_WARM_IDS
from local_operator.session.cold_model import synthesise_cold_state
from local_operator.session.condensed_reader import (
    SPAN_DEFAULT_LIMIT,
    SPAN_DEFAULT_MAX_BYTES,
    SPAN_MAX_LIMIT,
    SPAN_MAX_MAX_BYTES,
    SPAN_MIN_MAX_BYTES,
)
from local_operator.session.errors import (
    ApprovalDetailReviewRequired,
    MoveIndeterminate,
    OperatorAuthorityRequired,
    SessionStoreUnavailable,
)
from local_operator.session.frontend_state import (
    FRONTEND_STATE_VERSION,
    FrontendSync,
    SlashResult,
    sync_wire_payload,
)
from local_operator.session.goal import GOAL_CONTROL_RECEIPTS, goal_control_payload
from local_operator.session.goal_judge import goal_is_working
from local_operator.session.index_prewarm import start_session_warm
from local_operator.session.inline_ui import (
    inline_ui_image_grid_opt_in,
    inline_ui_opt_in,
    inline_ui_provider_login_opt_in,
)
from local_operator.session.remote_open import (
    PeerSessionAmbiguous,
    PeerSessionUnresolved,
)
from local_operator.session.retention import COMPUTER_SHAPE, read_desktop_shape
from local_operator.session.row_clip import (
    ROW_RANGE_MAX_BYTES,
    RowRangeUnsatisfiable,
    wire_json_chunks,
)
from local_operator.session.runtime.inline_ui_egress import (
    filter_desktop_image_grid,
    filter_desktop_provider_login,
    filter_image_grid_carrier,
    filter_provider_login,
    strip_durable_inline_ui_nulls,
    without_desktop_inline_ui,
)
from local_operator.session.runtime.presence import PRESENCE_TTL_S
from local_operator.slash_commands import (
    SESSION_COPY_FLAG,
    command_argument_refusal,
    slash_command_for,
    whole_draft_command,
)
from local_operator.supplements.contract import (
    STEER_TEXT_MAX_CHARS,
    supplement_read_options,
)

_DEFAULT_START_SESSION_WARM = start_session_warm


def _cloud_cache():
    from local_operator.server.utils.cloud_facade import cloud_listing_cache

    return cloud_listing_cache()


def _has_radient_login():
    # Retain the exact selection through the final asynchronous encoding step.
    return _cloud_cache().selected_login()


async def _search_cloud_login():
    # Bound both reads: an unavailable identity store must not cost the local hits.
    try:
        return await asyncio.wait_for(asyncio.to_thread(_has_radient_login), timeout=2.0)
    except Exception:  # noqa: BLE001 — cannot verify the current selection
        return None


if TYPE_CHECKING:
    from typing import TypedDict

    # Type-only: the ``cast`` on each ``diff_bindings`` unpack names it as a string, so
    # this route module keeps its lazy ``tools.diff_archive`` import at runtime.
    from local_operator.session.runtime.inbox import InboxLine
    from local_operator.tools.diff_archive import DiffBindingReadOptions

    class _AnswerSessionOptions(TypedDict, total=False):
        control_only: bool

    class _EventsSessionOptions(TypedDict, total=False):
        ingress_trace: open_trace.DesktopEventsIngressTrace

    class _DeltaResumeOptions(TypedDict, total=False):
        delta_resume: bool


logger = logging.getLogger(__name__)

#: How long a dispatched admission waits for the OWNER'S ACKNOWLEDGEMENT before
#: the receipt answers PENDING rather than waiting any longer. See
#: :func:`admit_receipt_request` for the measurement behind it.
#:
#: SECONDS RATHER THAN LOOP TURNS, and that is the whole of review round 2's F1.
#: The sibling's budget (``serving.py::_ADMISSION_PRELUDE_TURNS``) is correct for
#: its subject — an IN-PROCESS ``prompt``, whose reportable refusals are raised
#: before its first suspension point — and was the wrong instrument here:
#: ``bridge.remote`` is an ``AttachedSession`` whose ``admit_prompt`` is an
#: ``AttachClient`` SOCKET round trip, whose answer arrives on a selector cycle.
#: Three ``sleep(0)`` turns therefore never saw it, the ``task.done()`` arm below
#: was dead in practice, and a REFUSED admission was answered ``admitted`` while
#: the user's text was dropped with a log line as its only trace.
_ADMISSION_ACK_BOUND_S = 2.0

#: The machine code a CONTROL path answers when the session's runtime could not be
#: reached at all — a refused dial, a socket that died, a bind that ran out of its
#: envelope. A session-scoped fact, which the status alone cannot express: 503 is
#: also what a server that is not answering, and a daemon that is retiring, both
#: produce. Part of the two-repo contract in ``docs/DESKTOP_API.md``: the renderer
#: keys on this code, and the sentence below is carried for the clients that
#: predate it.
RUNTIME_UNREACHABLE = "runtime_unreachable"

#: The vetted sentence that accompanies :data:`RUNTIME_UNREACHABLE`.
#:
#: DELIBERATELY THE UNCHANGED TEXT, while the design (D8) says a read should stop
#: talking about an "owner" at all. Two reasons, and the first is a hard
#: constraint rather than caution: the shipped desktop app recognises this exact
#: prefix to give its MCP row the "this conversation's session is not running"
#: sentence, so rewording it here would change that copy on every machine whose
#: app has not been updated yet — a UI regression produced by a backend fix. The
#: code above is what removes the coupling; the wording goes when the renderer
#: keys on the code (the UI half of this change). Second, every READ that used to
#: reach this ladder now answers cold instead, so the remaining callers are
#: control paths, where the sentence is about a request that genuinely was not
#: served.
RUNTIME_UNREACHABLE_MESSAGE = (
    "Session owner is unavailable. Reconnect and reconcile before retrying."
)

#: The machine code for a control call whose runtime IS alive and reachable but
#: did not answer inside the desktop control envelope
#: (``session/attached.py::DESKTOP_CONTROL_ATTACH_S``) — a loop busy mid-turn, a
#: long synchronous step. Split from :data:`RUNTIME_UNREACHABLE` because the two
#: call for different client behaviour: unreachable means reconcile, busy means
#: the same request will very likely succeed shortly and is safe to resend (the
#: receipt journal makes an admission at-most-once per request id).
#:
#: TWO ARMS RAISE IT (``RuntimeUnresponsiveError``, a sync expiry, and a
#: ``ConnectionError`` carrying ``owner_alive`` — an ``OwnerAckTimeout``), so the
#: body is built in exactly one place; see :func:`_runtime_busy_refusal`.
#:
#: THE MESSAGE IS DELIBERATELY THE UNCHANGED :data:`RUNTIME_UNREACHABLE_MESSAGE`,
#: and this is now a settled decision rather than an oversight. A revision of this
#: branch drafted its own sentence for the busy arm ("Session owner is busy and
#: did not confirm this request. Retrying is safe.") and the design round ruled
#: it out on three counts, all of them about the SCREEN rather than the wire: the
#: renderer prepends its own not-sent lead to an echoed `detail` on this arm, and
#: a busy refusal on `/answers` is raised for a write-then-wait ack timeout, so
#: the answer may have been taken and "was not sent" is false; "retrying is safe"
#: is a promise about delivery the app cannot establish and the app has already
#: retried by the time the band paints; and "Session owner"/"Reconnect and
#: reconcile" are outside the app's vocabulary, whose noun is "the agent".
#: The shipped renderer also prefix-matches this unreachable sentence for its MCP
#: row, so a backend rewording is a regression on every un-updated machine
#: (``docs/design-ownerless-session-attach.md`` §5 risk 5). The user-facing words
#: therefore belong to the UI, keyed on this code plus ``retryable``; see the
#: design-round remediation on the PR for the agreed copy set.
RUNTIME_BUSY = "runtime_busy"

#: How soon a client may usefully resend a ``runtime_busy`` request. Short
#: because the refusal is produced in ``DESKTOP_CONTROL_ATTACH_S`` rather than
#: 15 s, so two retries still fit well inside the renderer's 20 s deadline.
#:
#: DELIBERATELY SHORTER THAN THE 3 s ENVELOPE (review round 1, N2). It is the
#: PAUSE before the next attempt, not a forecast of when the owner answers: the
#: retry spends its own ``DESKTOP_CONTROL_ATTACH_S`` waiting for the owner, so an
#: owner that recovers within ~5 s of the refusal is admitted by the first
#: retry, and refuse + pause + retry cycles (3 + 2 + 3 + 2 + 3 = 13 s) keep three
#: attempts inside the renderer's 20 s deadline. Aligning it to 3 s buys no extra
#: chance of admission and costs the third attempt's headroom.
RUNTIME_BUSY_RETRY_AFTER_MS = 2000

#: The WHOLE answer route's backend envelope, measured from the handler's first
#: statement, and it exists so the BACKEND gives up before the client does.
#:
#: The renderer abandons ``sessions.answer`` at its own per-op deadline
#: (``DESKTOP_CONTROL_DEADLINE_MS = 20 s``; the op is not a long-read), and a
#: response that arrives after that is not a refusal the operator can act on — the
#: UI can only paint "outcome unknown". Two full acknowledgement envelopes (15 s
#: each) plus the 3 s control attach is ~33 s, which is exactly how a fix whose
#: whole point was to deliver a ``retryable`` disposition ended up delivering
#: nothing (agent review round 1, MAJOR-1). 17 s = the control attach + a first
#: attempt shortened to leave the retry its reserve, with ~3 s left for the
#: response to travel and be painted; ``answer_gate`` spends it, this route only
#: hands it over.
DESKTOP_ANSWER_BUDGET_S = 17.0

#: The receipt's three dispositions (``AdmissionDetail.status``). ``status`` is
#: the ONE-WORD answer to "did the owner take this text", which is why a false
#: ``admitted`` is not a wording problem: it is the field a renderer branches on.
#:
#: * ``admitted`` — the owner acknowledged the admission. ``detail`` is the
#:   owner's own sentence, passed through verbatim (``prompt admitted``,
#:   ``steering queued``).
#: * ``pending`` — the acknowledgement had not arrived inside the bound. The
#:   request HAS been written to the owner's connection; whether the owner took
#:   it is unknown at the moment of answering, and this receipt says so. A later
#:   FAILURE of that admission is published as :data:`ADMISSION_FAILED_FRAME`.
#: * ``failed`` — the owner answered with an error, or the transport did. The
#:   request was NOT admitted and the caller may issue a new one.
#:
#: Annotated with ``AdmissionStatus`` rather than left to widen to ``str``: the
#: model's field is that ``Literal``, so a typo here is a pyright failure at the
#: constant instead of a pydantic rejection at response time (a 500 at the
#: caller, review round 3, NIT-2).
ADMITTED_ADMISSION_STATUS: AdmissionStatus = "admitted"
PENDING_ADMISSION_STATUS: AdmissionStatus = "pending"
#: The failure status and the two admission frames it bookends are IMPORTED
#: from ``server/utils/desktop_sessions.py``, where the frames are composed: the
#: names are re-exported here because this module is where the contract is
#: documented and where callers (and the UI's own mirror of it) look for them.
#: One definition, so the pool's purpose-named announcements cannot publish a
#: name this module has drifted away from.

#: The phrases this host ADDS to ``admission.detail``, one per pending shape.
#: Two rather than one because the caller must still be able to tell a text
#: handed to the running turn's steer path from one handed to a session with no
#: turn running (review round 1, NIT-1) — and neither claims the owner accepted
#: it, which is what the phrase they replace (``admitted; the owner's
#: acknowledgement was still in flight``) did.
PENDING_ADMISSION_DETAIL = "pending; the owner has not acknowledged it"
PENDING_STEER_ADMISSION_DETAIL = (
    "pending; the steer into the turn already running is not acknowledged yet"
)


#: The session-stream frame that carries a DETACHED admission's failure to the
#: UI. Session-scoped because the failure concerns one session's text, and the
#: stream is where a viewer is already listening (``DESKTOP_API.md``, "Stream
#: ordering and lifecycle": a renderer that does not know the type ignores it).
#: RETAINED ONLY FOR THE LIFE OF THE ATTACHMENT, and that bound is load-bearing
#: rather than incidental: publishing is the settle path's last act before it
#: releases, so a failure on the session's last held reference detaches the
#: bridge, and the next attach rebuilds the facade with a new epoch and an empty
#: replay — the reconnect that comes to read the frame is what discards it
#: (review round 3, F2). A client that must know reconciles against the durable
#: transcript and the receipt instead.


class AdmissionOutcome(NamedTuple):
    """What :func:`admit_receipt_request` reports: the receipt's own fields.

    ``status`` carries the MODEL's own ``Literal`` rather than a bare ``str``:
    the route copies it straight into ``AdmissionDetail.status``, so a mistyped
    status is caught here by the type checker instead of by pydantic at response
    time, on the caller's side of the wire (review round 3, NIT-2).
    """

    status: AdmissionStatus
    detail: str
    duplicate: bool


def _admission_failure_detail(error: BaseException) -> str:
    """A VETTED sentence for an admission that failed, never the transport's.

    The discipline is ``errors()``'s below and for the same reason: an
    ``AttachClient`` raises bare ``ConnectionError``s carrying socket errors and
    control ports, and an owner's ``RuntimeError`` carries the owner's own
    prose. Neither may be echoed at a renderer, so only two shapes are quoted —
    the enumerated admission refusals, whose wording is rebuilt LOCALLY from a
    category (``session/errors.py::admission_error``), and the transport
    distinction a caller acts on. Everything else gets the generic sentence.
    """
    from local_operator.session.errors import (
        AttachmentMissing,
        AttachmentUnavailable,
        AudioInputUnsupported,
        DocumentCarriageUnsupported,
        ProfileRegistryUnavailable,
        RemoteDocumentUnsupported,
        RuntimeRetiring,
    )

    if isinstance(error, AttachmentMissing):
        # The FILE NAME is client-supplied, so it is bounded and stripped
        # here rather than quoted through the category's sentence: the frame
        # may be replayed to later viewers, and this method's rule is that no
        # owner-supplied text crosses. The HTTP 409 carries the full sentence
        # to the composer that can act on it.
        name = "".join(character for character in error.filename if character.isprintable())[:120]
        subject = name or "an attached file"
        return f"failed; {subject} could not be found in the attachment store"
    if isinstance(
        error,
        (
            AttachmentUnavailable,
            AudioInputUnsupported,
            DocumentCarriageUnsupported,
            ProfileRegistryUnavailable,
            RemoteDocumentUnsupported,
            RuntimeRetiring,
        ),
    ):
        # Safe by construction: these carry no owner-supplied text, except
        # ``AttachmentUnavailable.detail`` -- a widened team's reason, built from
        # local definition names and sanitised/capped by ``admission_error``.
        return f"failed; {error}"
    if isinstance(error, TimeoutError):
        # BEFORE the ConnectionError arm: ``OwnerAckTimeout`` subclasses both,
        # and "the owner is alive but did not answer" is the actionable half.
        return "failed; the owner did not answer in time"
    if isinstance(error, ConnectionError):
        return "failed; the session owner could not be reached"
    return "failed; the owner did not admit the request"


def _admission_failure_payload(
    request_id: str,
    detail: str,
    *,
    mode: str | None = None,
    command: str | None = None,
) -> dict[str, Any]:
    """The outcome frame's body — ONE spelling for both submission surfaces.

    The inline ``/messages`` route and the detached receipt path both resolve an
    acknowledgement, and a viewer must be able to read either frame the same way:
    ``request_id`` is the correlation, ``status`` the named condition and
    ``detail`` the vetted sentence. Built here rather than written twice so the
    two call sites cannot drift into two shapes for one contract.

    Each surface adds the name IT knows the request by — the inline route the mode
    it submitted with, the receipt path the slash command it dispatched. Those are
    additive; a renderer that reads only the frame's contract needs neither.
    """
    payload: dict[str, Any] = {
        "request_id": request_id,
        "status": FAILED_ADMISSION_STATUS,
        "detail": detail,
    }
    if mode is not None:
        payload["mode"] = mode
    if command is not None:
        payload["command"] = command
    return payload


def _refusal_resolves_the_acknowledgement(error: BaseException) -> bool:
    """Whether THIS attempt's failure is the outcome its viewers are waiting for.

    Two failures are deliberately NOT published, and both would be wrong DATA
    rather than a missing frame:

    * ``ReceiptConflict`` — another attempt at the same request id is already
      running. Its outcome is that attempt's to report; publishing a failure here
      would resolve an acknowledgement whose work is still in flight.
    * Cancellation — the caller went away. There is nobody left to tell, and
      awaiting the publish inside a cancelled task is precisely where it would not
      happen.

    Everything else — an owner that cannot be reached or that leaves mid-admission,
    an acknowledgement that lapses, a daemon that latches, an attachment that is
    unavailable — IS this request's outcome, and the viewer holding its
    acknowledgement must be told rather than left with a promise that never
    resolves.
    """
    return not isinstance(error, (asyncio.CancelledError, ReceiptConflict))


async def _give_the_bridge_back(bridge: DesktopSessionBridge) -> None:
    """Release one reference taken by ``acquire()``, protected from cancellation.

    The RELEASE has cancellation windows of its own, and both are real rather
    than theoretical (review round 3, F1): ``release`` takes the bridge's
    lock, which every other route on this session contends — a concurrent
    ``acquire`` holds it across a cold ``attach_existing`` — and once ``users``
    reaches 0 its ``_detach`` awaits the owner connection's tear-down. A
    cancellation delivered inside either window propagated INTO the awaited
    release (a task's cancellation reaches the future it is waiting on), leaving
    the count undecremented — the same permanent pin, on a second path — and a
    retry from there would take ``users`` below zero instead.

    ``shield`` is what makes the reference's fate independent of the request's:
    the AWAIT is cancelled and the request unwinds promptly, while the release
    keeps running to completion, exactly once. When the request is already
    unwinding there is no caller left to raise the release's own failure to, so
    shield's own callback retrieves it rather than leaving the loop to log an
    unretrieved task exception.
    """
    await asyncio.shield(bridge.release())


async def _settle_detached_admission(
    bridge: DesktopSessionBridge,
    task: "asyncio.Task[tuple[str, bool]]",
    *,
    command: str,
    command_id: str,
) -> None:
    """Follow a dispatched admission to its end, and free the bridge it holds.

    THE RECEIPT IS ALREADY SENT when this runs, so a failure here has no caller
    left to reach — which is exactly why it must not be a log line alone (review
    round 2, F1): nobody else would ever tell the user their text was dropped,
    and nothing on the desktop feed would show it either. The failure is
    therefore published on the session's own stream as
    :data:`ADMISSION_FAILED_FRAME`, where the mounted viewer reads it, and the
    log line stays for an operator looking at the process.

    It also OWNS THE BRIDGE REFERENCE the dispatch took (see
    :func:`admit_receipt_request`), which is why the release is here rather than
    in the request's ``finally``: the lease must outlive the admission, not the
    reply.
    """
    try:
        await task
    except BaseException as error:  # noqa: BLE001 — a failed admission is data here
        detail = _admission_failure_detail(error)
        logger.warning("a receipt's request failed after admission: %s", error)
        bridge.publish(
            ADMISSION_FAILED_FRAME,
            _admission_failure_payload(command_id, detail, command=command),
        )
    finally:
        await _give_the_bridge_back(bridge)


async def admit_receipt_request(
    bridge: DesktopSessionBridge,
    text: str,
    *,
    command: str,
    command_id: str,
    images: list[dict[str, str]],
) -> AdmissionOutcome:
    """Admit one receipt's request on the owner, and report what the OWNER said.

    WHY IT IS BOUNDED RATHER THAN AWAITED. ``admit_prompt`` is an ack on the
    owner's ``prompt``/``steer`` op, and the ``prompt`` op resolves that ack on
    the DURABLE TRANSCRIPT APPEND, never on queue insertion
    (``serving.py::prompt``: "ACK is the durable transcript append, never
    insertion into this queue"). Awaiting it while a turn is running parks this
    reply for the whole of that turn; past the client's ``ACK_TIMEOUT_S`` (15 s)
    the caller is told the owner is unavailable and, on retry under the same
    request id, that the outcome is indeterminate — while the goal IS set and the
    turn IS queued. That is the failure the sibling host answers the same way
    (``serving.py::_admit_without_waiting_for_the_turn``).

    WHY THE BOUND IS ``_ADMISSION_ACK_BOUND_S`` AND WHY THAT CANNOT PARK THE
    CALLER. ``asyncio.wait`` returns the moment the ack lands, so the bound is a
    CEILING on the wedged case, not a cost every receipt pays. What it has to
    cover is one socket round trip plus the leg's own work, and the two legs are
    both short: a STEER (a turn is running) acks on QUEUE INSERTION, and a PROMPT
    on an idle session acks on the TURN'S OWN START — the drain reaches it
    immediately because nothing is ahead of it. Measured on the assembled stack
    (``tests/e2e/test_desktop_goal_mid_turn.py`` prints both legs) at single-digit
    milliseconds against a 2 s bound, which also covers what the loop-turn budget
    could not: an owner whose steer bounds images before its first refusal is a
    thread hop, and a thread hop resolves in milliseconds but never inside three
    ``sleep(0)`` turns (``serving.py:3427``, measured "not done at 2 sleep(0)s,
    done by 20"). 2 s is deliberately a seventh of the caller's own ack deadline,
    so a receipt that waits the whole bound is still answered long before the
    caller gives up — the park, and the 503-then-409 ladder on retry, stay gone.

    WHAT IT DOES WITH EACH ANSWER. The owner's own acknowledgement is reported
    VERBATIM under ``admitted``. An error that reaches inside the bound is
    reported as ``failed`` (:func:`_admission_failure_detail`) — a truthful
    disposition rather than a raise, because a raise leaves this request's
    receipt UNFINISHED (``DesktopReceipts._claim``) and the caller's retry under
    the same id then reads "outcome is indeterminate", which is the ladder this
    route exists to remove. Silence past the bound is reported as ``pending``:
    the text is with the owner, unacknowledged, and saying anything stronger
    would be a claim about a state nobody has observed.

    THE BRIDGE IS HELD ACROSS THE DISPATCH (review round 2, F2).
    ``bridge.remote`` is a facade the pool DISPOSES when its last user releases
    it (``DesktopSessionBridge.release`` → ``_detach`` → ``remote.dispose()`` →
    ``client.close()``), and the reader pump then fails every pending request
    future. Returning while the call is still in flight therefore handed the
    pool a promise it could not keep: a POST that was its session's only user
    closed the connection its own admission was still using, manufacturing this
    helper's failure — and a spurious warning — out of nothing. One extra
    reference makes the lease outlive the admission instead, released exactly
    once, by whichever path settles it; a teardown from anywhere else
    (``close()``, process shutdown) fails the admission deliberately, and
    :func:`_settle_detached_admission` reports that failure rather than hiding it.

    A turn already running takes the text the way both other hosts take it — the
    TUI's ``_submit_prompt`` and ``serving.py::_complete_unconsumed_action``
    steer when the session is streaming — so ``/goal <text>`` mid-turn behaves
    here as it does on one Enter in the terminal. That choice also keeps the ack
    off the running turn: ``steer`` answers on queue insertion ("steering
    queued"), where ``prompt`` would wait for the append.

    AN OWNER FROM BEFORE THE ``steer`` OP: the call fails, and the failure is one
    the caller can see — the owner never acknowledges an op it does not have, so
    the bound expires and the receipt answers ``pending``, with the refusal
    itself reported by the detached continuation (log plus
    :data:`ADMISSION_FAILED_FRAME`) rather than turned into an error for a goal
    that IS set. The same skew already governs the ``steer`` mode of
    ``/messages``, so this adds no new compatibility surface.

    EVERY EXIT FROM THE DISPATCH GIVES THE REFERENCE BACK EXACTLY ONCE (review
    round 3, F1). ``await asyncio.wait`` below is the one suspension point
    between ``acquire()`` and the hand-off, and it had no ``try``/``finally``: a
    cancellation landing in it (uvicorn cancels in-flight connection tasks once
    its graceful-shutdown timeout is exceeded; a supersession does the same)
    made BOTH release sites — the settled path and the detached continuation's
    ``finally`` — unreachable. The leak is permanent, not slow: ``release`` is
    the only thing that drops ``users`` and the only trigger for ``_detach``,
    and the pool's cap-eviction path only ever considers bridges at
    ``users == 0``, so the facade, the owner connection and its runtime stayed
    resident for the life of the process. The cancellation path therefore hands
    the task AND the reference to the SAME continuation the pending path uses.

    NOT AN IMMEDIATE RELEASE, deliberately: releasing while the admission is
    still in flight is the defect round 2's F2 is about — the pool would dispose
    the facade this call is using, the request would fail of our own teardown,
    and the ``admission.failed`` frame that followed would blame the owner for
    it. Handing the reference to the settling continuation keeps the hold for
    exactly as long as the admission lives, gives it back in one release, and
    keeps the report: a refusal that lands after the cancellation is published
    on the session's stream instead of becoming an unretrieved task exception.
    Every release then goes through :func:`_give_the_bridge_back`, because the
    release itself is the second place a cancellation can take the reference
    with it.
    """
    remote = bridge.remote
    assert remote is not None, "the route binds the runtime before admitting"
    queued = bool(getattr(remote, "is_streaming", False))
    await bridge.acquire()
    # THE BYTES STAY HERE, WHICH IS WHAT MAKES THE ROW THE OWNER WRITES RESOLVABLE
    # ON THIS DEVICE (§§2.2: what a local session gets) — and the list this
    # returns is the one that must be admitted, because the owner journals the
    # digest of what it RECEIVES. Staged BEFORE the dispatch, because the owner's
    # turn may journal the row the instant it admits and the read that follows is
    # not ordered against this call. A LOCAL conversation comes back untouched and
    # pays nothing (``prepare_peer_images`` returns the list it was given).
    images = await bridge.prepare_peer_images(images)
    # Non-``None`` only once the dispatch exists: before that the reference is
    # ours alone, with nothing to hand anywhere.
    task: asyncio.Task[tuple[str, bool]] | None = None
    try:
        task = asyncio.ensure_future(
            remote.admit_prompt(text, command_id=command_id, images=images, steer=queued)
        )
        done, _ = await asyncio.wait({task}, timeout=_ADMISSION_ACK_BOUND_S)
    except BaseException:
        if task is None:
            # Cancelled before the admission was dispatched: no continuation is
            # owed one, so this is the only releaser there is.
            await _give_the_bridge_back(bridge)
        else:
            # The continuation owns the task AND the bridge reference from here,
            # exactly as on the pending path below — it awaits the admission,
            # reports a refusal on the session's stream, and releases in its
            # ``finally``.
            asyncio.ensure_future(
                _settle_detached_admission(bridge, task, command=command, command_id=command_id)
            )
        raise
    if not done:
        # The continuation owns the task AND the bridge reference from here.
        # ``ensure_future`` rather than a done-callback so the release it owes is
        # awaited: a callback is sync, and ``release`` is where the pool tears a
        # facade down.
        asyncio.ensure_future(
            _settle_detached_admission(bridge, task, command=command, command_id=command_id)
        )
        return AdmissionOutcome(
            PENDING_ADMISSION_STATUS,
            PENDING_STEER_ADMISSION_DETAIL if queued else PENDING_ADMISSION_DETAIL,
            False,
        )
    await _give_the_bridge_back(bridge)
    if task.cancelled():
        # Not a refusal to report: the session is going away and the receipt is
        # the least of it. Reported as ``failed`` all the same, because the text
        # did not reach the owner and a caller must not read that as accepted.
        return AdmissionOutcome(
            FAILED_ADMISSION_STATUS, "failed; the admission was cancelled", False
        )
    error = task.exception()
    if error is not None:
        return AdmissionOutcome(FAILED_ADMISSION_STATUS, _admission_failure_detail(error), False)
    detail, duplicate = task.result()
    return AdmissionOutcome(ADMITTED_ADMISSION_STATUS, detail, duplicate)


router = APIRouter(tags=["Desktop sessions"], dependencies=[Depends(require_desktop)])
RequestID = Annotated[
    str, Field(pattern=r"^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$")
]
#: The attachment store names files ``<digest>.bin``, so the digest reaches a
#: filesystem path directly. Constraining the shape HERE rather than in the
#: handler is what makes traversal unreachable by construction: FastAPI rejects
#: a non-matching path before the handler runs, and a later edit inside the
#: handler cannot route around a declaration. 32 hex characters is
#: ``attachments._DIGEST_CHARS``.
AttachmentDigest = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$")]
#: What a stored attachment may claim to be on the wire. The store records the
#: mime its CALLER supplied — ``transcript._externalize_attachments`` copies
#: ``block["mime_type"]`` verbatim with no allowlist — and the sidecar carrying
#: it is not digest-verified, so neither the value's shape nor its meaning is
#: guaranteed at this boundary. Two failures follow from trusting it, and both
#: were measured on this route: a mime containing CRLF makes h11 reject the
#: header and the client gets NO response at all, contradicting the docstring's
#: "404, never 500"; and ``text/html``/``image/svg+xml`` round-trip out of here
#: as active content served from an authenticated local port. Today no live
#: ingress stores a non-image mime, but that is a property of callers upstream
#: that nothing HERE enforces, and this is the boundary that pays for it
#: changing. ``routes/static.py`` already establishes the allowlist convention
#: for image bytes over HTTP; the narrower ``media`` set is used because it is
#: exactly what the ingress can produce (``sniff_image`` returns these four)
#: and it excludes ``image/svg+xml``, which is script-bearing.
ATTACHMENT_FALLBACK_MIME = "application/octet-stream"

#: Mimes the two attachment-fetch routes may serve as themselves: the image
#: set above, the audio sniffer's output set, and the output-attachment
#: contract's video containers. Same principle the comment above states (an
#: allowlist, not the store's word) extended twice: recordings arrived with
#: durable user rows, and video arrives with artifacts produced by tools.
#: Video is the one member with no sniffer behind it — the container is what
#: the producing tool registered — so for it the set is the contract's closed
#: vocabulary; anything outside it, for every kind, still falls back to
#: octet-stream.
ATTACHMENT_SERVABLE_MIME_TYPES = (
    SUPPORTED_IMAGE_MIME_TYPES | SUPPORTED_AUDIO_MIME_TYPES | SUPPORTED_VIDEO_MIME_TYPES
)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Seen(Input):
    # A durable completion UUID is the only admission: timestamps or a caller's
    # runtime epoch could accidentally acknowledge a later, unseen outcome.
    completion_token: RequestID
    human: StrictBool = False


class Notified(Input):
    # Same admission as `Seen`, and for the same reason: a durable completion
    # UUID is the only identity that survives a runtime epoch, so nothing a
    # caller can invent (a timestamp, its own epoch) may enter the watermark.
    # The two routes are otherwise unrelated — this one claims the right to
    # notify and NEVER acknowledges a read.
    completion_token: RequestID


#: Renderer receipt stamps are epoch milliseconds (bounded to well past any
#: plausible clock, ~year 5138) or short spans; strict JSON numbers only, so a
#: string, boolean, NaN or Infinity is refused before the handler runs. The
#: bounds come from `interaction_timing` so the route and the logger agree on
#: the exact ceilings (a value accepted here is never dropped on write).
ReceiptEpochMs = Annotated[StrictFloat, Field(ge=0, le=interaction_timing.MAX_RECEIPT_EPOCH_MS)]
ReceiptSpanMs = Annotated[StrictFloat, Field(ge=0, le=interaction_timing.MAX_RECEIPT_SPAN_MS)]
ReceiptChars = Annotated[StrictInt, Field(ge=0, le=100_000_000)]


class OpenReceipt(Input):
    """The renderer's bounded, metadata-only timing receipt for ONE interaction.

    An open receipt (``kind`` absent or ``"open"``) is written by the desktop
    renderer once the open trace has settled (click -> routed -> snapshot
    parsed -> painted -> settled, plus the main-process snapshot receipt's own
    stamps), keyed by ``stream_id``. A pick/answer receipt (``kind`` ``model``
    | ``effort`` | ``answer``) carries no open trace: it stamps the gesture's
    click, the optional ack and the honestly observed *confirmed* moment
    (``confirmed_ms`` -- the store applied the slot, the answer intent reached
    ``applied``) and the bounded ``join_id`` of the record it describes (the
    settings-intent ``request_id`` UUID, or the answer intent id). Every field
    is a number, an id or a closed label: there is deliberately no free-text
    field, so conversation content cannot reach the interaction log through
    this route. The ids and bounds are re-checked in
    ``interaction_timing.record_receipt`` after pydantic has already refused
    malformed JSON shapes and unknown keys (``extra=forbid`` inherited from
    ``Input``).
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    #: Which interaction this receipt describes; absent means ``open`` (every
    #: pre-kind client's body, and its row, is unchanged: no ``kind`` key).
    kind: interaction_timing.ReceiptKind | None = None
    #: 16 random bytes from the desktop main process as lowercase hex: the same
    #: key its ``X-LOP-Open-Trace`` first-paint header carries, so this row
    #: joins the ``op:"switch"`` row of the same open. Required for an open
    #: receipt and refused on the pick/answer kinds, which have no open trace.
    stream_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] | None = None
    session_id: Annotated[str, Field(pattern=BULK_RECEIPT_SESSION_ID_PATTERN)]
    #: The bounded join key of a NON-OPEN receipt: the settings-intent
    #: ``request_id`` UUID for ``model``/``effort``, or the answer intent id (32
    #: lowercase hex) for ``answer``. Validated per kind by the model validator
    #: below against the one authority in ``interaction_timing``.
    join_id: Annotated[str, Field(min_length=32, max_length=36)] | None = None
    click_ms: ReceiptEpochMs | None = None
    #: When the route's reply arrived (the ACK), a bounded diagnostic stamp.
    ack_ms: ReceiptEpochMs | None = None
    #: When the applied state was ACTUALLY observed (never the ACK): the
    #: store applied the settings-intent slot / the answer intent reached
    #: ``applied``. For pick/answer receipts ``e2e_ms`` is click -> confirmed.
    confirmed_ms: ReceiptEpochMs | None = None
    routed_ms: ReceiptEpochMs | None = None
    parsed_ms: ReceiptEpochMs | None = None
    painted_ms: ReceiptEpochMs | None = None
    sendable_ms: ReceiptEpochMs | None = None
    settled_ms: ReceiptEpochMs | None = None
    renderer_entry_ms: ReceiptEpochMs | None = None
    main_fetch_start_ms: ReceiptEpochMs | None = None
    main_headers_ms: ReceiptEpochMs | None = None
    main_first_data_ms: ReceiptEpochMs | None = None
    main_record_ms: ReceiptEpochMs | None = None
    main_send_ms: ReceiptEpochMs | None = None
    preload_receipt_ms: ReceiptEpochMs | None = None
    main_fold_ms: ReceiptSpanMs | None = None
    main_observer_ms: ReceiptSpanMs | None = None
    main_emit_ms: ReceiptSpanMs | None = None
    preload_ready_ms: ReceiptSpanMs | None = None
    chars: ReceiptChars | None = None
    delivery: Literal["direct", "live", "replay"] | None = None
    #: Which surface rendered this open. The vocabulary is
    #: ``interaction_timing.ReceiptSurface`` so the route and the logger share
    #: ONE authority. Additive and optional: a client that predates the label
    #: omits it and its row records exactly as before; it is a closed label, not
    #: free text, so nothing a conversation contains can arrive through it.
    surface: interaction_timing.ReceiptSurface | None = None

    @model_validator(mode="after")
    def _shape_by_kind(self) -> "OpenReceipt":
        """Pin each kind's id fields to its own shape, refusing anything else.

        An open receipt (kind absent or ``open``) keeps the pre-kind contract:
        a ``stream_id`` and no ``join_id``. A pick/answer receipt carries its
        bounded ``join_id`` alone -- no ``stream_id``, since it has no open
        trace -- and the join id must match the kind's own id shape (the
        settings-intent request UUID for model/effort, the 32-hex answer intent
        id for answer). Anything else is a 422 from the route model, like every
        other unknown key or out-of-shape value.
        """
        kind = self.kind or "open"
        if kind == "open":
            if self.stream_id is None:
                raise ValueError("stream_id is required for an open receipt")
            if self.join_id is not None:
                raise ValueError("join_id belongs to a pick/answer receipt")
        else:
            if self.stream_id is not None:
                raise ValueError("stream_id belongs to an open receipt")
            if not interaction_timing.valid_receipt_join(kind, self.join_id):
                raise ValueError("join_id does not match the receipt kind")
        return self


class Pin(Input):
    """The pin STATE the caller wants this session to be in.

    A desired state rather than a toggle verb, and that is deliberate: see the
    route's docstring. ``extra="forbid"`` (inherited from ``Input``) is what
    makes an omitted ``pinned`` a 422 rather than a silent false — the field is
    the whole request, so a body that does not carry it is not a request this
    route can honour.

    ``StrictBool`` rather than a bare ``bool``, matching every other boolean on
    this plane (``PresenceWindow``, ``PresenceBeat``, ``Watch``, ``Answer``). A
    bare ``bool`` coerces the strings and integers a generous JSON client sends
    — ``{"pinned": "yes"}`` and ``{"pinned": 1}`` both pin the session — so a
    client whose serialiser is producing the wrong type gets a 200 and no
    signal, and the bug surfaces later as "the pin came from nowhere". The
    neighbours refuse that shape, and a pin is durable state rather than a
    display hint: being wrong about it silently is what this route exists to
    prevent.
    """

    pinned: StrictBool


class TagCategory(Input):
    id: str | None = None
    name: str = Field(
        description="Trimmed unique category name, 1..24 characters; Untagged is reserved."
    )


class TagRegistry(Input):
    tags: list[TagCategory] = Field(max_length=32)


class TagAssignment(Input):
    tags: list[str] = Field(
        max_length=8,
        description="Existing assignment order is preserved; new tags append in this order.",
    )
    primary: str | None
    expected_revision: str | int | None = Field(
        default=None,
        description="Optional exact per-session tags revision observed by this client.",
    )


class Archive(Input):
    """The ARCHIVE state the caller wants this session to be in.

    ``Pin``'s shape and ``Pin``'s reasons: a desired state rather than a toggle
    verb (a retried toggle flips the archive back, which the user reports as
    "the archive keeps un-archiving itself"), ``extra="forbid"`` so an omitted
    ``archived`` is a 422 rather than a silent false, and ``StrictBool`` so a
    client whose serialiser produces ``"yes"`` or ``1`` gets a signal instead of
    a 200 over state it did not mean to set.
    """

    archived: StrictBool


class TemporaryToggle(Input):
    """The TEMPORARY state the caller wants: ``Archive``'s shape and reasons."""

    temporary: StrictBool


class ConfirmDeletion(Input):
    """The explicit confirmation a PERMANENT deletion requires.

    THE FIELD IS THE WHOLE REQUEST, which is why it is required and why
    ``extra="forbid"`` is inherited: a delete that dispatch sends without a
    confirmation must not be a delete. ``confirmed: true`` is the only accepted
    value — see :meth:`_require_confirmation` for why ``false`` is a 422 rather
    than a quieter refusal.
    """

    confirmed: StrictBool

    @model_validator(mode="after")
    def _require_confirmation(self) -> "ConfirmDeletion":
        """Refuse ``confirmed: false`` as a malformed request, not as a decision.

        ``StrictBool`` alone is not enough: it accepts ``False``, and a body that
        explicitly says it is NOT confirming would then reach the handler, where
        the only honest things to do are refuse it (a 409 that says the user
        withholds consent for something they never asked to withhold) or delete
        (silence, and the worst possible reading). Recognising it HERE makes it a
        422 — the status this ladder already uses for a body it cannot honour,
        the same one an omitted field gets — so a client bug reads as a client
        bug. The UI only ever sends ``true``; this is the guard for the day it
        does not.
        """
        if not self.confirmed:
            raise ValueError("confirmed must be true")
        return self


class PresenceWindow(Input):
    """The desktop window's REAL state, as reported by its main process.

    NOT the renderer's ``document.visibilityState``/``hasFocus()``. The UI
    already documents that pair as unsound (a throttled window the user is
    looking at reports ``hidden``; a window behind another app reports
    ``visible``), and the backend cannot re-derive the truth from anything it
    holds. Electron main owns the window, so main reports it here and the
    backend believes it — which is the only judgement this field carries.

    ``exists`` is separate from ``visible`` on purpose: a macOS app with every
    window closed is alive in the dock and CAN raise a banner, but it is
    displaying nothing, so a `session_id` it reports must not be read as "that
    conversation is on screen".
    """

    exists: StrictBool = False
    focused: StrictBool = False
    visible: StrictBool = False
    minimized: StrictBool = False


class PresenceBeat(Input):
    """One desktop delivery-presence heartbeat.

    ``subscription_id`` is the id ``GET /v1/desktop/events`` handed the client
    in its ``open`` frame. The lease is held AGAINST that live SSE socket, which
    is what makes ``can_notify`` mean "whoever holds this can actually deliver"
    rather than "an app once said yes" — a dropped socket revokes the claim.

    ``can_notify_kinds`` is REQUIRED to be honest about what the app can
    deliver. The feed carries completions only, so the gate path keeps its
    existing per-session lease and its existing toast; an app that claimed every
    kind here would silence a background session's parked question with nothing
    to replace it.
    """

    subscription_id: str = Field(min_length=1, max_length=64)
    can_notify: StrictBool
    can_notify_kinds: list[str] = Field(default_factory=list, max_length=8)
    #: The conversation the app is showing, or "" for none. Constrained to the
    #: 12-hex session-id shape when present so a malformed id is a 422 rather
    #: than a value that silently matches no session and therefore reads as
    #: "nothing is on screen".
    session_id: str = Field(default="", pattern=r"^$|^[a-f0-9]{12}$")
    window: PresenceWindow = Field(default_factory=PresenceWindow)
    # -- ADR 0008 desk presence (slice 1) --------------------------------------
    # "Is a PERSON at this computer", as opposed to the window state above,
    # which answers "is this card on screen". All four are OPTIONAL so today's
    # beat stays valid byte-for-byte; the model is still `extra="forbid"`,
    # which is exactly why an app may only send them to a backend advertising
    # `features.desk_presence` (an undeclared field is a 422 the app swallows,
    # and the lease then lapses). Raw relative facts only: the receiver turns
    # them into wall-clock deadlines on its own clock (`presence.DeskReport`).
    #: Seconds since the last OS input, from Electron `getSystemIdleTime()`.
    idle_s: StrictInt | None = Field(default=None, ge=0)
    #: Screen locked (or a lock/suspend/resign event since the last unlock).
    locked: StrictBool | None = None
    #: False when the app cannot vouch for `idle_s` (e.g. Wayland, ADR R2).
    idle_trusted: StrictBool | None = None
    #: The operator's threshold, one of `presence.AWAY_AFTER_CHOICES_S`. A
    #: Literal rather than a range so no receiver ever computes a deadline
    #: from a value no settings surface can show.
    away_after_s: Literal[60, 120, 300, 600] | None = None

    @field_validator("away_after_s", mode="before")
    @classmethod
    def _strict_threshold(cls, value: Any) -> Any:
        # `Literal[60, ...]` would accept `True`/`60.0` in lax mode; a
        # threshold is an integer the app read from the setting, nothing else.
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("away_after_s must be an integer")
        return value

    def desk_fields(self) -> dict[str, Any]:
        """The desk fields as publisher kwargs, or ``{}`` for a legacy beat.

        Empty when the app sent none of them, which is what keeps a legacy
        beat's published record free of any `desk` entry (version skew row
        "old app, new core" falls back to the focus rule).
        """
        fields = {
            "idle_s": self.idle_s,
            "locked": self.locked,
            "idle_trusted": self.idle_trusted,
            "away_after_s": self.away_after_s,
        }
        if all(value is None for value in fields.values()):
            return {}
        return fields


class SessionTarget(Input):
    kind: Literal["agent", "team"]
    name: str = Field(min_length=1, max_length=128)


class DraftModel(Input):
    """The model a NEW conversation should be born on, plus its reasoning level.

    Deliberately the SAME shape the canonical frontend state publishes for a
    conversation's model (``selected_model``: ``provider``, ``model_id``,
    ``reasoning_effort``), so the client hands back the row its own picker is
    already showing rather than translating one vocabulary into another — a
    second shape is how the chip and the model that answers come to disagree.

    ``reasoning_effort=None`` means "no level chosen". It is NOT the same as "this
    model has no ladder": the ladder check is what refuses an unexpressible level
    below, and a model with an empty ladder refuses every level but ``None``. It is
    also NOT "the model's own default": the conversation is born on the machine's
    configured ``model_effort`` (clamped into this model's ladder), and only a
    config that expresses no opinion falls back to the model's seeded rung. The
    MARKER records the ``None`` — the choice — while the pane and the launch report
    that resolved level; see ``session.cold_model.resolve_birth_effort``.
    """

    provider: str = Field(min_length=1, max_length=64)
    model_id: str = Field(min_length=1, max_length=256)
    reasoning_effort: str | None = Field(default=None, max_length=32)
    #: The FAST dial for the first turn, or ``None`` for "the client said nothing".
    #:
    #: The third field of the same picker row, and the one ui#1265 reports: before
    #: the first message there is no session to hold the dial, so a pane could
    #: only offer fast mode once a conversation existed and had answered. It is
    #: the picker's own vocabulary either way — ``selected_model`` on the wire is
    #: a ``ModelSpec``, which already publishes ``fast_mode`` /
    #: ``supports_fast_mode`` — so nothing is translated, only carried.
    #:
    #: ``None`` is the absence an older client sends, and it changes nothing
    #: (``False`` is the spec's own default, so only ``True`` moves a byte). A
    #: model whose route does not sell the tier REFUSES the pick below rather than
    #: accepting it and running standard speed: the pane is the surface that has
    #: to explain the limitation, and it can only explain a refusal it was told
    #: about (the issue's own wording).
    fast_mode: bool | None = None


class CreateSession(Input):
    request_id: RequestID
    #: The folder the conversation runs in, ON THE DEVICE THAT HOSTS IT — this machine
    #: for a local create, the PEER for one that names ``peer``.
    #:
    #: EMPTY IS EXPRESSIBLE, AND ONLY FOR A PEER (review round 1, MINOR 3): absence
    #: means "the peer decides", which is the rule the peer's own resolver implements
    #: and documents (``relay._resolve_peer_cwd``: empty → that device's home), and this
    #: field used to be ``min_length=1``, which made the documented shape unreachable
    #: through this route. The contract is explicit in both directions: a create naming
    #: NO peer still has to name a folder, because an empty path resolves against the
    #: SERVER's working directory — a directory the user never named — so the validator
    #: below keeps that a 422.
    cwd: str = Field(default="", max_length=4096)
    target: SessionTarget | None = None
    #: Omitted or null ⇒ today's behaviour, byte for byte: the session is born on
    #: the configured default. This is the ONLY optional admission of the two
    #: routes, and it is what lets an older client keep posting the old body.
    model: DraftModel | None = None
    #: The DEVICE to create the conversation on (``features.peers``). Omitted means
    #: this device, and the body is then byte-identical to the pre-mesh one — the
    #: ``model`` field's own rule (Addendum 1, item 5). The id is shape-checked here
    #: rather than looked up: the PEER is the only party that can say whether it is a
    #: member of the network it is being addressed through, and its sentence is the
    #: one the user should see.
    peer: str | None = Field(default=None, pattern=MESH_ID_PATTERN)

    #: The draft id a mint handed this pane (spec §1.4), when the pane warmed a
    #: new chat before sending. It supplies the ID and the already-running warm;
    #: ``cwd``/``target``/``model`` stay THIS body's and its admissions re-run
    #: exactly as before. Constrained to the session-id shape HERE, at the
    #: declaration — the pool still only ever builds ``root / "sessions" /
    #: session_id``, so a malformed value must be a 422 and never a path. The id
    #: is an optimisation, never an authorization surface: unknown, expired or
    #: lost ids fall back to a freshly minted session with every ladder intact.
    draft_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{12}$")

    #: What this session is FOR, when the caller is not the operator opening a
    #: conversation. Omitted (``None``) means an ordinary create, and the body is
    #: then byte-identical to the pre-feature one — the same additive rule
    #: ``model`` and ``peer`` state above.
    #:
    #: ``"agents-config"`` is a CONFIGURATION RUN: the supervised session the
    #: Agents/Teams page starts to author agents and teams by conversation. The
    #: value is a closed ``Literal`` rather than a free string because everything
    #: downstream reads it as an enumeration — the marker key, the session's hidden
    #: origin and the server-owned tool declaration are three consequences of it —
    #: and an open string would let a client name a purpose no code implements.
    #:
    #: A MARKER KEY, NOT A REQUEST PARAMETER (see ``DesktopSessions.create``): the
    #: session it describes outlives this request, and a run resumed hours later is
    #: shaped identically without anyone having to remember to pass a flag.
    #:
    #: RELEASE SKEW IS THE REASON THIS IS A KEY ON ``features`` (``agents_config``),
    #: and the reason the refusal below exists rather than silent tolerance:
    #: ``Input`` is ``extra="forbid"``, so an OLDER backend answers this field with
    #: a 422 and the renderer must capability-gate before sending it.
    purpose: Literal["agents-config"] | None = None
    #: Start a TEMPORARY chat (``session/temporary.py``): left out of every
    #: history listing and deleted after its idle window. Capability-gated on
    #: ``features.temporary_chats`` for the same release-skew reason as
    #: ``purpose``. With ``peer`` it is refused (422 ``temporary_peer_unsupported``):
    #: a temporary chat on another device is deferred.
    temporary: StrictBool = False

    @model_validator(mode="after")
    def _a_local_create_still_names_a_folder(self) -> "CreateSession":
        """Refuse an empty ``cwd`` for a LOCAL create, as a 422 like ``min_length=1``.

        Same status and same shape as the field constraint this replaces; what is new
        is that the rule is stated where it can also say WHY, because the identical
        empty value is now legal a few characters to the right. An empty path on the
        local path resolves to the server's own working directory
        (``resolve_working_directory``: ``Path("")`` is ``.``), so accepting it would
        start a user's conversation somewhere nobody named — the failure this whole
        working-directory admission exists to prevent, arriving through the door the
        peer's "the peer decides" rule opens.

        A CONFIGURATION RUN IS THE THIRD CASE, and it is the ``peer`` case over
        again: the caller names no folder because the SERVER names one (the config
        root the run edits — see ``_config_run_admissions``). Requiring the client
        to spell a path it cannot verify would be the "directory the user never
        named" failure turned inside out: a path the user never chose, invented by
        a renderer, stored as authority.
        """
        if self.purpose is not None:
            return self
        if not self.peer and not self.cwd:
            raise ValueError("cwd is required: name the folder this conversation runs in")
        return self


class MoveSession(Input):
    """A live session's new working directory.

    Same field shape and bound as :class:`CreateSession.cwd` and
    :class:`DraftPreview.cwd`: one bound for "a path a user typed", so the two
    routes cannot disagree about what fits in one.

    The path is validated against the SESSION's directory, not this process's:
    `cwd` may therefore be relative (``../sibling``) or carry ``~``, exactly as
    the TUI's ``/move`` accepts, because the same machinery resolves it
    (`local_operator.tui.move_targets.expand_path`). `create` is the route that
    must resolve against the server's own cwd, and it keeps its own resolver.
    """

    request_id: RequestID
    cwd: str = Field(min_length=1, max_length=4096)


class DraftPreview(Input):
    """A new-conversation pane's readings, for a session that does not exist.

    Same shape as :class:`CreateSession` on purpose: the pane is asking the
    question it will ask for real on the first send, and a body that differed
    would let the two answers diverge.

    ``request_id`` is carried for envelope parity and deliberately NOT journalled
    as a durable receipt (see the route). A preview has no side effect to make
    at-most-once, receipts are never pruned, and a renderer may re-issue this on
    every re-render — writing a row per pane would make simply opening one cost
    disk, which is exactly what this op exists to avoid.
    """

    request_id: RequestID
    cwd: str = Field(min_length=1, max_length=4096)
    target: SessionTarget | None = None
    #: The same optional birth selection ``create`` accepts, resolved by the same
    #: authority — the pane is asking the question it will ask for real on the
    #: first send, so a body that may differ here would be a body that diverges.
    model: DraftModel | None = None


class DraftMint(Input):
    """The new-chat pane's first keystroke: mint an id and register a warmable draft.

    Same shape as :class:`CreateSession` on purpose — the mint is the first half
    of the question create asks for real, and a body that differed would let the
    two answers diverge. ``request_id`` IS JOURNALLED as a receipt (unlike
    :class:`DraftPreview`'s envelope-parity token): a mint is fired once per
    pane, and a retry (a StrictMode double-effect, a lost response) must return
    the SAME id — two ids for one pane would warm two runtimes and leave a
    second registry entry nobody can ever consume. The receipt is one row per
    new-chat pane that ever received a keystroke, the same order of cost as the
    ``create:`` row each chat already writes.
    """

    request_id: RequestID
    cwd: str = Field(min_length=1, max_length=4096)
    target: SessionTarget | None = None
    model: DraftModel | None = None


def _draft_model_spec(model: DraftModel) -> ModelSpec:
    """The spec the first turn will actually run on, or a 422 saying why not.

    REFUSED HERE, AT THE BOUNDARY, and never by silently degrading: the client
    rendered a choice the user made, and answering with a different model than
    the one it named is the failure this whole feature exists to remove. The
    three refusals are the three ways a pick can fail to be servable:

    * an unknown provider (``get_provider_definition``, which resolves the
      registry's legacy aliases, so an alias is accepted exactly where the
      engine accepts it and nowhere else);
    * a model id the provider's catalogue does not serve — the same authority
      the model picker paints from (:func:`discovery.offered_model_ids`), and no
      refusal at all for a catalogue that cannot be enumerated offline (an
      aggregator on a cold cache, a local endpoint): "we have not looked" is
      not "it does not exist", and refusing on it would kill working picks;
    * a ``reasoning_effort`` this model's ladder does not offer, including any
      level at all on a model with no ladder — the ladder is read off the SAME
      resolver the owner constructs its spec with (``build_model_spec``), so the
      level accepted here is the level the first turn will send.

    **A pick that named no level comes back carrying NONE**, never the model's
    seeded default rung. ``build_model_spec`` seeds that rung ("the level this
    model would use if nobody said"), and a seed is not a choice: letting it
    through would store a level the user never picked, pin it in the marker and
    have the first turn take it over the machine's configured ``model_effort``
    (review round 1, R1). ``null`` therefore stays distinguishable from "the
    level happened to equal the seed" all the way to the launch, where the
    owner's own resolution supplies the configured level, clamped by the ladder.

    Runs OFF the event loop by its callers: it reads the catalogue cache and, for
    a model the registry does not describe, resolves metadata (memoised, and
    disk-cached in the common case the picker just filled it).
    """
    from local_operator.model.configure import (
        ModelSelectionRefused,
        validate_model_selection,
    )

    provider = model.provider.strip()
    model_id = model.model_id.strip()
    # The pair checks (known provider, not decision-only — which must precede the
    # catalogue check because ``offered_model_ids`` answers ``None`` for such a
    # provider — offered by the catalogue, buildable) live in the ONE validator
    # the peer model switch shares. No ``usable`` probe: this route never
    # refused on credentials, and its 422 bodies are a pinned wire contract.
    from local_operator.network.types import MeshRefusal
    from local_operator.providers.shared_catalogue import prepare_selection_sync

    try:
        # This validator already runs in a worker. A direct cold birth cannot
        # require the user to warm a technical catalogue cache beforehand.
        prepare_selection_sync(provider)
        spec = validate_model_selection(provider, model_id)
    except MeshRefusal as refused:
        raise HTTPException(
            503, detail={"code": refused.code, "message": "catalogue metadata unavailable"}
        ) from refused
    except ModelSelectionRefused as refused:
        raise HTTPException(
            422, _wd.desktop_refusal(error=refused.message).envelope(code=refused.code)
        ) from refused
    effort = (model.reasoning_effort or "").strip().lower()
    if effort:
        if not spec.reasoning_efforts:
            raise HTTPException(
                422,
                _wd.effort_levels_missing(model=model_id).envelope(code="effort_unsupported"),
            )
        if effort not in spec.reasoning_efforts:
            raise HTTPException(
                422,
                _wd.effort_not_in_levels(
                    model=model_id,
                    levels=", ".join(spec.reasoning_efforts),
                    effort=effort,
                ).envelope(code="effort_unsupported"),
            )
        spec = spec.model_copy(update={"reasoning_effort": effort})
    elif spec.reasoning_effort is not None:
        # The seed, not a choice — and the two must not become indistinguishable
        # in the marker, which is the ONLY consumer of this cleared value
        # (``create`` persists it). This is NOT what the plane resolves against:
        # ``session.cold_model.resolve_birth_effort`` reads the SEED, and its third
        # case is defined on it, so a caller that hands it this cleared spec
        # answers "no level" where the launch answers the seed. Round 2's R6 is
        # exactly that mistake, made by the preview; the honest shape of the two
        # halves is ASYMMETRIC — the marker stores the CHOICE, the reading resolves
        # the RUNNING level — and the earlier comment here claimed they were the
        # same thing.
        spec = spec.model_copy(update={"reasoning_effort": None})
    if model.fast_mode:
        # The speed dial is the OTHER per-request capability a pick can name, and
        # it is REFUSED here for the reason the level beside it is: the client drew
        # a control the user turned on, so answering with a standard-speed turn is
        # the disagreement this boundary exists to remove. The authority is the
        # same one the wire uses — ``_fast_mode_support`` gates the key on
        # ``supports_fast_mode``, which ``build_model_spec`` seeds from the ROUTE
        # and model pair — so a pick accepted here sends the key the first turn.
        # ``False`` needs no clause: off is what a freshly built spec already says,
        # and an old client that sends nothing keeps today's bytes.
        if not spec.supports_fast_mode:
            raise HTTPException(
                422,
                _wd.fast_mode_unsupported(model=model_id).envelope(code="fast_mode_unsupported"),
            )
        spec = spec.model_copy(update={"fast_mode": True})
    return spec


def _preview_birth_model(root: pathlib.Path, model: DraftModel) -> ModelSpec:
    """The picked pair as the model describes it, at the level the turn will RUN at.

    Two values come out of the body's pick and they are NOT the same value:

    * what was CHOSEN, which is what ``create`` stores in the marker (``null`` for
      "this model, no level") — ``_draft_model_spec``'s answer, and it is used here
      only for its refusals;
    * what the first turn will RUN at, which is the reading this pane may publish.

    So the spec built here is ``build_model_spec``'s own result — it still carries
    the model's SEEDED rung, which is what ``resolve_birth_effort``'s third case is
    defined on. Handing it the seed-CLEARED spec instead made the preview report
    "no level" whenever the machine configured no ``model_effort``, while the cold
    frame and the first turn reported the seed (review round 2, R6).
    """
    from local_operator.model.configure import build_model_spec
    from local_operator.session.cold_model import resolve_birth_effort

    chosen = _draft_model_spec(model)
    spec = build_model_spec(chosen.provider, chosen.model_id)
    return spec.model_copy(
        update={
            "reasoning_effort": resolve_birth_effort(spec, chosen.reasoning_effort, root),
            # The DIAL is the choice itself, not a resolved reading: unlike the
            # level, ``fast_mode`` has no configured default to resolve against,
            # so the pane publishes exactly what the first turn will send.
            "fast_mode": chosen.fast_mode,
        }
    )


def _draft_marker_model(spec: ModelSpec) -> dict[str, Any]:
    """The pick as BOTH create paths store it: this device's marker and the peer frame.

    One builder because the two call sites must not drift: the marker is what a
    later engage re-resolves, and the peer frame is what a remote session is born
    on, so a field present in one and missing from the other is a first turn that
    runs a different model than the chip named — the defect class this feature
    exists to remove.

    ``fast_mode`` rides ONLY when it is ON. ``reasoning_effort`` is always written
    (``None`` included) because "this model, no level" is itself a choice; off is
    the spec's default, so a client that never asked for the dial must leave the
    marker's bytes exactly as the pre-fast-mode build wrote them — the additivity
    contract ``test_a_created_drafts_choice_is_stored_additively`` pins.
    """
    model: dict[str, Any] = {
        "provider": spec.provider,
        "model_id": spec.model_id,
        "reasoning_effort": spec.reasoning_effort,
    }
    if spec.fast_mode:
        model["fast_mode"] = True
    return model


class Image(Input):
    data_b64: str = Field(max_length=1_000_000)
    mime_type: Literal["image/png", "image/jpeg", "image/gif", "image/webp"]

    @field_validator("data_b64")
    @classmethod
    def validate_data(cls, value: str) -> str:
        if not value or not base64.b64decode(value, validate=True):
            raise ValueError("An image must contain base64 data")
        return value


class PromptImage(Input):
    """An image on the MESSAGE route: either legacy inline ``data_b64`` OR a
    content-addressed ``digest`` pre-staged via ``POST /v1/desktop/attachments``.

    Separate from :class:`Image` and :class:`AnswerImage` so the ANSWER route's
    strict ``model_dump`` equality contract stays untouched. Exactly one of
    ``data_b64`` or ``digest`` must be provided. Absent optional keys are
    omitted on dump so legacy inline payloads remain byte-identical.
    """

    data_b64: str | None = Field(default=None, max_length=1_000_000)
    digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    mime_type: Literal["image/png", "image/jpeg", "image/gif", "image/webp"]
    bytes: int | None = Field(default=None, ge=1)
    origin_path: str | None = Field(default=None, max_length=4096)

    @model_validator(mode="after")
    def _require_exactly_one_source(self) -> "PromptImage":
        has_data = self.data_b64 is not None
        has_digest = self.digest is not None
        if has_data == has_digest:
            raise ValueError("Provide exactly one of data_b64 or digest")
        if self.data_b64 is not None:
            if not self.data_b64 or not base64.b64decode(self.data_b64, validate=True):
                raise ValueError("An image must contain base64 data")
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_fields(self, handler: Any, info: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for key in ("data_b64", "digest", "bytes", "origin_path"):
                if data.get(key) is None:
                    data.pop(key, None)
        return data


class AnswerImage(Image):
    """One image on a QUEUED-ASK answer, tagged with the question it answers.

    A flat list tagged by ``question_id`` rather than a nested ``{qid: [Image]}``
    map, deliberately: the HTTP body IS the attach-socket frame (one shape end to
    end), and ``attach_client.fit_request_frame`` refits ONLY a top-level
    ``frame["images"]`` list when a line exceeds the socket's 1 MiB read limit. A
    nested map would need a second refit path; the flat list reuses the existing
    one unchanged (and ``_refit_images`` keeps extra keys, so ``question_id``
    survives the re-encode).

    ``extra="forbid"`` is inherited from :class:`Input` — an unknown key on an
    image is a 422, not a silently ignored field.
    """

    question_id: str = Field(min_length=1, max_length=128)


class Audio(Input):
    """One recorded-audio block on the wire (see ``harness.types.AudioContent``).

    The mime allowlist is the CAPTURE contract the sibling surfaces build to
    (wav / mp3 / m4a / webm / ogg — the browser's own recorder produces webm),
    enforced here so a typo'd container is refused by name before anything is
    admitted. The declared value is still never TRUSTED downstream: the owner's
    ingest sniffs the bytes (``media.sniff_audio``) and the block carries the
    sniffed container, because the model wire keys its ``input_audio.format``
    token on it. The size cap matches the image block's — the whole-body
    900_000-byte budget below is the binding one, and base64 inflates 4/3 —
    and v1 allows at most ONE block per send (``Prompt.audio``'s max_length).
    """

    data_b64: str = Field(max_length=1_000_000)
    mime_type: Literal["audio/wav", "audio/mpeg", "audio/mp4", "audio/webm", "audio/ogg"]

    @field_validator("data_b64")
    @classmethod
    def validate_data(cls, value: str) -> str:
        if not value or not base64.b64decode(value, validate=True):
            raise ValueError("A recording must contain base64 data")
        return value


class FileRef(Input):
    """One staged document the composer is sending, BY REFERENCE.

    The bytes live in the attachment store from the upload
    (``POST /v1/desktop/attachments``); this record is ~120 bytes, which is
    what lets a PDF ride a 900 kB control frame. ``name``/``path`` are the
    SEND's provenance (contract amendment 7): the store's sidecar keeps only
    MIME and size, so a second upload of identical bytes cannot inherit an
    earlier chip's name.

    ``digest`` is validated here as 32 lowercase hex — the store's own
    filename shape — before a handler can touch the disk. A digest that does
    not RESOLVE on the owner is a refusal of the send (409), never a drop.
    """

    digest: str = Field(pattern=r"^[a-f0-9]{32}$")
    name: str | None = Field(default=None, max_length=260)
    mime_type: str | None = Field(default=None, max_length=200)
    bytes: int | None = Field(default=None, ge=0)
    path: str | None = Field(default=None, max_length=4096)


# Also the finite request identity dimensions omitted from pre-declaration
# journal rows. Replay checks exact serialized receipts, not today's defaults.
PromptMode = Literal["prompt", "steer"]
PromptDelivery = Literal["steer", "queue", "both"]


class Prompt(Input):
    request_id: RequestID
    inline_ui: Annotated[bool, Field(strict=True)] = False
    text: str = Field(max_length=200_000)
    images: list[PromptImage] = Field(default_factory=list, max_length=8)
    # Documents ride as REFERENCES: the upload route stored the bytes, and the
    # frame carries only digests. The eight-file bound matches the image
    # bound, and the bytes do not ride the frame, so the 900 kB body cap is
    # untouched (contract §1.2).
    files: list[FileRef] = Field(default_factory=list, max_length=8)
    # The recording door: at most one block in v1 (a send is one recording —
    # the sidecar forks once per block, and the wire budgets in `stt/audio.py`
    # are sized for a single capture inside the 900 kB body cap).
    #
    # RETRY CONTRACT: the receipt journal fingerprints the WHOLE request body
    # (``server/utils/desktop_receipts.py``), so a retry under the same
    # ``request_id`` must repeat these bytes BYTE-FOR-BYTE — a re-encoded or
    # re-recorded capture under the same id reads as a changed body and is
    # answered 409 ("Request ID was already used with different input").
    # That is the correct at-most-once behaviour and a client bug if
    # provoked: a NEW recording needs a NEW ``request_id``.  Restated for this
    # field because it rides the same body as #1733's (``text``/``images``/
    # ``input_mode``/``input_path``) and the consequence is the same for all
    # of them.
    audio: list[Audio] = Field(default_factory=list, max_length=1)
    # Opaque capabilities only. Kept off the model/attach frame, but part
    # of a dictated send's retry identity just like the recording itself.
    stt_receipt_ids: list[str] = Field(default_factory=list)
    mode: PromptMode = "prompt"
    # SILENT INPUT METADATA (see ``harness.types.Message.input_mode``): how the
    # user produced this send, and the route slot beside it. The enum is
    # enforced HERE, at the wire, so a client outside the vocabulary gets a 422
    # before anything is admitted — the ``Message`` validator is the second
    # place the same rule lives, and a message the READER refuses is a dropped
    # row, not a refused request, so the refusal belongs at the door.
    input_mode: Literal["typed", "dictated", "mixed"] | None = None
    # THE BUSY-SEND DELIVERY MODE: how a send to a busy session is delivered.
    # ``steer`` is today's urgent behaviour; ``queue`` never cancels a running
    # tool; ``both`` is ``queue`` until it has waited, then urgent. The enum is
    # enforced HERE, at the wire, so a value outside the vocabulary gets a 422
    # before anything is admitted — never coerced into a mode nobody sent.
    # Absent/empty reads as ``steer``; ignored when the session is idle.
    #
    # RETRY CONTRACT: the receipt journal fingerprints the WHOLE request body
    # (``server/utils/desktop_receipts.py``), so a retry under the same
    # ``request_id`` must repeat these bytes BYTE-FOR-BYTE — a pinned delivery
    # is part of the retry identity, like ``input_mode`` above.
    delivery: PromptDelivery | None = None
    # An OPEN string on purpose (see ``Message.input_path``): the STT cascade
    # owns this vocabulary and the carriage must not fork it behind an enum.
    # Absent/null = the classic server-transcription path.
    input_path: str | None = None
    # ON-SCREEN TURN: True when the admitting surface is Local Operator
    # Computer's own (the Option+Space HUD's voice admission into a Computer
    # session) — the request must be carried out on screen with the ``computer``
    # tool, so the session stamps the row and, for that turn only, carries the
    # on-screen directive and withholds the off-screen surfaces. Absent/False is
    # every ordinary send, and is OMITTED from the dump (below) so a retry body
    # claimed before this field existed stays byte-identical.
    on_screen: StrictBool = False

    @model_serializer(mode="wrap")
    def _omit_absent_delivery(self, handler: Any, info: Any) -> Any:
        # The receipt journal fingerprints ``model_dump()`` bytes, so a
        # same-id retry claimed BEFORE a field existed must not read as a
        # changed body after an upgrade. Each optional field's absent reading
        # therefore leaves the dump exactly as the pre-field build wrote it
        # (the wrap-serializer pattern ``PromptImage._omit_absent_origin``
        # already uses for the same reason):
        #
        # * ``delivery``: ``None`` is absent.
        # * ``inline_ui``: ``False`` is absent. The flag is the viewer's
        #   per-send capability claim for inline UI widgets; a client that
        #   predates it never sends it, and every reader downstream treats a
        #   missing key as ``False`` (``frame.get("inline_ui") is True``), so
        #   omitting the default changes no behaviour. ``True`` stays in the
        #   dump: it is part of the retry identity, like ``input_mode``.
        # * ``on_screen``: ``False`` is absent, by the same rule — every reader
        #   downstream treats a missing key as ``False``, and ``True`` stays in
        #   the dump as part of the retry identity.
        data = handler(self)
        if isinstance(data, dict):
            if not data.get("stt_receipt_ids"):
                data.pop("stt_receipt_ids", None)
            if data.get("delivery") is None:
                data.pop("delivery", None)
            if data.get("inline_ui") is False:
                data.pop("inline_ui", None)
            if data.get("on_screen") is False:
                data.pop("on_screen", None)
        return data

    @model_validator(mode="after")
    def nonempty(self):
        if not self.text.strip() and not self.images and not self.audio and not self.files:
            raise ValueError("Enter a message or attach an image or recording")
        # A slash CONTROL must never become paid model chat, and this is the one
        # test that decides it: a draft that, as a whole, IS a command was meant
        # for the command endpoint. Anything else — every multi-line draft, every
        # leading command word followed by PROSE, every path and every sentence —
        # is a message and is accepted (the operator's own report: a three-line
        # draft opening with "/mcp logout …" was refused forever by the blanket
        # `lstrip().startswith("/")` this replaces).
        #
        # "IS a command" is not "starts with a command word": it is the word PLUS
        # an argument the desktop actually consumes — a prompt, a value from a
        # list, or a shape the command route validates or forwards
        # (`slash_commands.command_argument_is_used`). That is what keeps
        # `/compact hello` and `/usage more prose` messages while `/mcp logout`,
        # `/login openai` and `/move ~/x` stay refused: those three are controls
        # the composer RUNS, and a control that became prose here would spend a
        # paid turn on it.
        #
        # The predicate is `slash_commands.whole_draft_command`, not a second
        # inline test, because the composer plans the same draft and a second
        # derivation is how a prose draft gets planned as `send` and then refused
        # here with no way to resend it.
        if len(self.model_dump_json().encode()) > 900_000:
            raise ValueError("Message exceeds the canonical control-frame limit")
        command = whole_draft_command(self.text)
        # The sentence is GENERIC on purpose, and one row is why it must stay
        # that way: `/credential` is a whole-draft command whose text belongs to
        # the masked form, so "move it below your text" would name exactly the
        # prose form that still reaches the model (`MESSAGE_DRAFTS` pins those two
        # forms as messages). Latent rather than live, because the app's shaper
        # publishes "The request has invalid fields." for every body-validation 422
        # (`server/app.py`), so this text reaches no wire — an in-process caller
        # only, while the route keeps the masked-form instruction. Giving this row
        # its own sentence here is a behaviour change and does not belong in a
        # comment-only pass; if that shaper ever starts publishing validator
        # detail, this row needs one first.
        if command is not None:
            raise ValueError(
                f"/{command[0].name} is a command, not a message. "
                "Send it on its own, or move it below your text."
            )
        return self


class Command(Input):
    request_id: RequestID
    command: str = Field(
        pattern=r"^(?:/?[A-Za-z]+|goal-(?:edit|start|stop|finish|dismiss))$", max_length=64
    )
    args: str = Field(default="", max_length=200_000)
    images: list[Image] = Field(default_factory=list, max_length=8)
    #: Capability marker, not authority (team-bridge-egress.md: "bridge_ack"): set by a desktop
    #: build
    #: that knows Team Bridge taint, and only from the ``/approvals`` picker
    #: after it rendered the latched sentence -- never from a card escape. A
    #: loosening ``approvals auto`` for a latched conversation is refused
    #: without it, which is what keeps an older build's "Set auto" from
    #: re-loosening a latched session in one press.
    bridge_ack: bool = False

    @model_validator(mode="after")
    def wire_budget(self):
        if len(self.model_dump_json().encode()) > 900_000:
            raise ValueError("Command exceeds the canonical control-frame limit")
        return self


class ProfileActionStatus(Input):
    action_id: str = Field(pattern=r"^prv_[A-Za-z0-9_-]{32}$")
    receipt_id: str = Field(min_length=1, max_length=160)
    tool_call_id: str = Field(min_length=1, max_length=160)
    profile_kind: Literal["agent", "team"]
    profile_name: str = Field(min_length=1, max_length=128)


class Answer(Input):
    """Answer a gate, or a QUEUED ask (design ``docs/design/ask-nonblocking.md`` §4).

    Three shapes share one body, which is why the fields are all optional and the
    ``one_answer`` validator is what decides which one was sent:

    * ``{epoch, request_id, approved}`` — an approval;
    * ``{epoch, request_id, value, question_index}`` — the live single-slot ask
      picker (today's shape, unchanged);
    * ``{ask_id, answers}`` or ``{ask_id, decline}`` — a QUEUED ask, addressed by
      its own id. ``epoch`` is IGNORED for this shape and it is not sloppiness:
      an ask outlives the owner that queued it, so requiring an epoch would
      refuse exactly the case the feature exists for — a cold session whose asks
      are still open. The single-winner rule that replaces the epoch check lives
      on the ask log (the first ``answered`` event wins), so a stale screen
      cannot settle a question twice;
    * ``{ask_id, dismiss, reason?}`` — PUT AN OPEN ASK AWAY (SA-D5), on the same
      epoch-free door for the same reason.
    """

    #: The owner epoch, for the two gate shapes. Defaulted rather than required
    #: because a queued-ask answer has no epoch to give; the validator requires
    #: it whenever ``ask_id`` is absent, so nothing about the gate contract
    #: loosened.
    epoch: str = Field(default="", max_length=128)
    request_id: str = Field(default="", max_length=128)
    value: str | None = Field(default=None, max_length=32768)
    approved: StrictBool | None = None
    remember: Literal[False] = False
    question_index: int | None = Field(default=None, ge=0, strict=True)
    #: A queued ask's id (``a-3f9c``). Its presence selects the third shape.
    ask_id: str | None = Field(default=None, max_length=128)
    #: The WHOLE ask's answers, keyed by question id, each a list because a
    #: question may be multi-select. One atomic body rather than a per-question
    #: stream: the blocking path answered one question at a time over the wire,
    #: and a client that died mid-way left an ask half-settled.
    answers: dict[str, list[str]] | None = None
    #: "No answer — decide yourself", the explicit form of today's Esc.
    decline: StrictBool | None = None
    #: REVISE the recorded answer instead of submitting a first one (design §10,
    #: #1936). A modifier on the SAME ``{ask_id, answers}`` body — the intent
    #: cannot be inferred from the values, so the client has to say it here — and
    #: it rides a different wire op (``ask_revise``) rather than a flag the
    #: runtime has to interpret. Accepted while the answer is undelivered, refused
    #: once the response row exists; the runtime decides, not this schema.
    revise: StrictBool | None = None
    #: PUT AN ASK AWAY instead of answering it (SA-D5, design §15). A modifier on the
    #: ``{ask_id}`` body rather than a fourth route: a dismissal is the same
    #: epoch-free queued-ask door an answer is, addressed by an id that outlives
    #: any owner, and a separate route would be a second copy of that contract.
    #:
    #: Only ``true`` selects the shape — ``false`` is the same statement as
    #: omitting it, and a body that sets it beside answers/decline/revise is
    #: malformed rather than ambiguous (you cannot answer and dismiss one ask).
    #: ``Answer`` is ``extra="forbid"``, so a renderer gates the affordance on
    #: ``capabilities.features.ask_dismiss``: an older backend 422s this field
    #: rather than ignoring it, and the renderer's stale-read backstop is that 422.
    dismiss: StrictBool | None = None
    #: Why the operator put it away: ``answered_in_chat`` (the conversation
    #: already answered it) or ``moot`` (no longer needed). Optional; the log
    #: records ``moot`` when absent. Refused without ``dismiss`` — a no-op field
    #: is a 422 here rather than a silently dropped intent (§10).
    reason: Literal["answered_in_chat", "moot"] | None = None
    #: IMAGES attached to the answer, each tagged with the question it answers
    #: (``AnswerImage.question_id``). OMITTED by every client that has none —
    #: ``Answer`` is ``extra="forbid"``, so a client built before this field must
    #: be able to keep sending the exact body it always sent (absent ⇒ empty ⇒ a
    #: text-only answer whose frame is byte-identical to today's), and a client
    #: that sends it to a BACKEND built before it gets a 422 ``extra forbidden``
    #: rather than a silent drop; the renderer gates the attach affordance on
    #: ``capabilities.features.ask_attachments`` so that 422 is the stale-read
    #: backstop, not the normal path.
    #:
    #: v1 limits, all enforced HERE at the door rather than discovered at the
    #: owner: at most 8, only on a FIRST ``answers`` body (a decline has no
    #: content to attach; a revision carries text only — an answer's images are
    #: immutable once sent, design D5), each naming a question the body answers,
    #: and the whole body under the same 900,000-byte cap ``Prompt.nonempty``
    #: enforces. SECRET questions are refused later, at the session, because
    #: whether a question is secret is the ASK's fact and not this body's.
    images: list[AnswerImage] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def one_answer(self):
        if self.dismiss is True:
            # THE FOURTH SHAPE (SA-D5): an id and nothing else. Every other field
            # of this body is a different act, so a body that carries one is
            # refused here rather than at the owner.
            if not self.ask_id:
                raise ValueError("a dismissal needs an ask_id")
            if self.answers is not None or self.decline is True or self.revise is True:
                raise ValueError("a dismissal carries no answers, decline or revise")
            if self.images:
                raise ValueError("a dismissal carries no images")
            return self
        if self.reason is not None:
            # Same rule as ``images`` above: a field a shape cannot honour is
            # refused in words, never ignored.
            raise ValueError("reason applies to a dismissal")
        if self.images:
            # Checked FIRST and for every shape: the gate shapes (approval / ask
            # picker) have no use for images either, and a field a shape cannot
            # honour must be refused in words, never ignored (§10's no-op rule).
            if self.ask_id is None:
                raise ValueError("images apply to a queued ask answer")
            if self.decline is True or not self.answers:
                raise ValueError("images need answers; a decline carries none")
            if self.revise is True:
                raise ValueError(
                    "a revision carries text only: an answer's images cannot be changed once sent"
                )
            unknown = sorted({img.question_id for img in self.images} - set(self.answers))
            if unknown:
                raise ValueError(
                    "images must name a question the answers body answers (unknown: "
                    + ", ".join(unknown)
                    + ")"
                )
            # The same cap and the same measure as ``Prompt.nonempty``: a body
            # the control frame cannot carry is refused at the door as a 422 the
            # client can show, not as a dropped socket line.
            if len(self.model_dump_json().encode()) > 900_000:
                raise ValueError("Answer exceeds the canonical control-frame limit")
        if self.ask_id is not None:
            if not self.ask_id:
                raise ValueError("ask_id must be a non-empty string")
            # ``decline: false`` is NOT a way to say "answer with nothing": the
            # shape that carries no answers and no decline is malformed, and the
            # refusal must happen HERE (422) rather than at the queue (409).
            if self.decline is not True and not self.answers:
                raise ValueError("A queued-ask answer needs answers, or a decline")
            if self.decline is True and self.answers is not None:
                # Contradictory rather than merely redundant: "here are the
                # answers" and "no answer, decide yourself" cannot both settle
                # one ask, and the log records whichever arrives first.
                raise ValueError("Supply either answers or decline")
            if self.revise is True and self.decline is True:
                # Same class of contradiction as the row above: a revision is how
                # an answer is CHANGED, and a decline is the refusal to give one —
                # no single intent sends both.
                raise ValueError("Supply either decline or revise")
            if self.answers is not None:
                if not self.answers:
                    raise ValueError("answers must name at least one question")
                for key, values in self.answers.items():
                    if not isinstance(values, list) or not all(
                        isinstance(item, str) for item in values
                    ):
                        raise ValueError("answers values must be lists of strings")
            return self
        if not self.epoch:
            raise ValueError("An epoch is required to answer a gate")
        if self.revise is True:
            # A gate has no recorded answer to revise, so the field would be
            # silently ignored — the class of no-op §10 rules out. Refused in
            # words at the boundary instead of dropped on the floor.
            raise ValueError("revise applies to a queued ask")
        if not self.request_id:
            raise ValueError("A request_id is required to answer a gate")
        if (self.value is None) == (self.approved is None):
            raise ValueError("Supply either value or approved")
        if self.value is not None and self.question_index is None:
            raise ValueError("An ask answer requires question_index")
        if self.approved is not None and self.question_index is not None:
            raise ValueError("An approval cannot carry question_index")
        return self


class Watch(Input):
    subscription_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    visible: StrictBool
    can_notify: StrictBool


class Warm(Input):
    """No fields, and closed to any that arrive.

    The session is already named by the path and a warm carries no intent
    beyond "start one" — there is nothing a caller could usefully say here.
    Declared as a model rather than omitted so ``extra="forbid"`` still
    applies: a client that invents an option gets a 422 naming it, instead of
    having it silently ignored and believing it took effect.
    """


class CheckpointsWarm(Input):
    """Which checkpoints to buy names for (``sessions.checkpoints.warm``, D9).

    Both fields are optional: ``ids`` names specific ticks (a hover) and
    ``limit`` bounds the rail-open default selection — "the most recent <= 8
    checkpoints missing names" when neither is sent. Sending neither is the
    common case, not an omission to correct, which is what makes the op
    usable from a rail before the client has classified anything.

    ``ids`` entries are journal entry ids (a tick's own id, D1); the cap is
    the module's own :data:`~local_operator.session.checkpoint_naming.MAX_WARM_IDS`
    so an over-cap request is a 422 naming the field rather than a silently
    truncated batch.
    """

    ids: list[str] | None = Field(default=None, max_length=MAX_WARM_IDS)
    limit: int | None = Field(default=None, ge=1, le=MAX_WARM_IDS)


class Interrupt(Input):
    """One field, and deliberately no ``confirmed``.

    An interrupt destroys nothing: it stops the turn that is running and
    leaves the session, its runtime, its child sessions and its process alone,
    so it needs no confirmation to be safe. Requiring one would also make Esc
    unusable, which is the whole point of the keystroke — the stop this route
    replaces (``POST /v1/desktop/stop``) is confirmed precisely because it
    ends the session.

    ``request_id`` is the at-most-once key the receipt journal claims on, so a
    retry after a lost response cannot fire a second interrupt at a turn that
    has moved on. Declared as ``RequestID`` (the canonical UUID shape) rather
    than ``str`` because the journal keys are session-scoped and a caller-
    chosen free string would let two different presses collide on one row.
    """

    request_id: RequestID


def _bump_list_epoch(pool: Any) -> None:
    """Advance ``pool``'s listing mutation epoch when supported (no-op on test doubles)."""
    bump = getattr(pool, "bump_list_epoch", None)
    if callable(bump):
        bump()


def _schedule_bridge_refresh_watch(bridge: Any) -> Awaitable[None] | None:
    """Schedule coalesced background watch refresh; returns awaitable only for legacy doubles."""
    schedule = getattr(bridge, "schedule_refresh_watch", None)
    if callable(schedule):
        schedule()
        return None
    return cast(Awaitable[None], bridge.refresh_watch())


def pool_for(app: Any) -> DesktopSessions:
    """Return the app's desktop session pool, creating it on first need."""
    pool = getattr(app.state, "desktop_sessions", None)
    if pool is None:
        from local_operator.server.desktop_idle_update import stopping

        pool = DesktopSessions(
            app.state.config_manager.config_dir,
            # The DAEMON's retirement, asked of app state rather than of the pool:
            # the pool is built lazily by the first request that needs it, and a
            # pool built after the announcement must refuse for the same reason
            # (and with the same 503) as one built before it.
            retiring=lambda: bool(getattr(app.state, RETIRING_STATE_ATTR, False)) or stopping(app),
            executors=getattr(app.state, "executors", None),
        )
        app.state.desktop_sessions = pool
    return pool


def host(request: Request) -> DesktopSessions:
    return pool_for(request.app)


def arm_boot_handoff_prewarm(app: Any) -> tuple[str, ...]:
    """Consume and seed the serve-move hot-set handoff SYNCHRONOUSLY at boot.

    Called from the app lifespan as the FIRST prewarm step, before the rest of
    the boot critical path runs. A serve move (an in-place ``execve`` onto a
    new build, same pid) leaves nothing of the old image in memory, so the
    leaving image's one-shot handoff (its pool's warm/focus order, valid only
    for this pid) is consumed and queued as immediate focus candidates ahead
    of any store-derived sidebar head.

    This does NOT wait for a background task or a zero-delay timer: it seeds
    and starts the prewarm pass on the spot so the carried conversation's
    facade build is under way while the remaining boot setup runs. The moving
    client reattaches as soon as the daemon is reachable and opens that very
    conversation within ~1 s; a warm pass that only gets its first loop turn
    at readiness is guaranteed to lose that race and make the open join it for
    the whole build (measured ``facade_ms`` 1,153 on a 0.136.3 move). Returns
    the carried ids (empty when there was no handoff, on an unreadable store,
    or on any failure -- a warm-up hint must never fail startup).
    """
    try:
        config_dir = app.state.config_manager.config_dir
    except AttributeError:
        return ()
    try:
        handoff = consume_prewarm_handoff(config_dir)
        if not handoff:
            return ()
        pool = pool_for(app)
        seeded = pool.seed_prewarm_handoff(
            handoff, read_attach_outran_s=handoff_read_attach_outran_s(config_dir)
        )
        # WARNING so the desktop serve root (WARNING) records that the
        # arriving image DID consume the leaving image's handoff and how many
        # ids it queued; the per-id build and the pass summary follow as
        # ``decision=warm reason=handoff`` / ``handoff warmed`` and the durable
        # outcome lands in the handoff record's ``warmed`` section.
        logger.warning(
            "[facade-prewarm] handoff consumed: %d ids, seeded=%d, first=%s",
            len(handoff),
            seeded,
            handoff[0],
        )
        return handoff
    except Exception:  # noqa: BLE001 — a warm-up hint must never fail boot
        logger.debug("boot handoff prewarm unavailable", exc_info=True)
        return ()


async def arm_boot_listed_facade_prewarm(app: Any, *, carried: Sequence[str] | None = None) -> int:
    """Seed and arm the sidebar-head facade prewarm from the session store.

    Called once from the app lifespan before the first request is served. The
    store-derived candidates are derived read-only from the same catalogue
    listing the sidebar list route reads (pinned local rows first, then the
    rest of the local non-archived, non-temporary rows, bounded to
    ``WARM_FACADE_CANDIDATE_LIMIT``), so nothing is written and a fresh
    install (no sessions, no handoff) creates no pool. The ``/v1/desktop/events``
    activation remains the fallback.

    ``carried`` is the handoff id tuple the lifespan already consumed and
    seeded synchronously through :func:`arm_boot_handoff_prewarm`; those ids
    lead the queue and are never re-queued here (the store head often
    CONTAINS them, and re-queueing would move a handoff-warmed entry to the
    end of the pass and mark it list-priority). ``None`` keeps the standalone
    shape for callers that did not arm the handoff separately: consume and
    seed the one-shot marker here, before the store scan, with no await in
    between.
    """
    try:
        config_dir = app.state.config_manager.config_dir
    except AttributeError:
        return 0
    try:
        handoff: tuple[str, ...]
        if carried is None:
            handoff = consume_prewarm_handoff(config_dir)
            if handoff:
                pool = pool_for(app)
                seeded = pool.seed_prewarm_handoff(
                    handoff, read_attach_outran_s=handoff_read_attach_outran_s(config_dir)
                )
                logger.warning(
                    "[facade-prewarm] handoff consumed: %d ids, seeded=%d, first=%s",
                    len(handoff),
                    seeded,
                    handoff[0],
                )
        else:
            handoff = tuple(carried)
        ids = await run_background(
            getattr(app.state, "executors", None), listed_facade_head_ids, config_dir
        )
        if ids:
            # The store head often CONTAINS the carried ids (a pinned or
            # recently-active handoff session is on it too). Re-queueing them
            # as list candidates would move a handoff-warmed entry to the end
            # of the queue pass and mark it list-priority; the handoff already
            # placed them first, so the fallback adds only ids it did not carry.
            carried_set = set(handoff)
            fresh = [sid for sid in ids if sid not in carried_set]
            if fresh:
                pool = getattr(app.state, "desktop_sessions", None)
                if pool is None:
                    pool = pool_for(app)
                pool.seed_listed_facade_prewarm(fresh)
        return len(dict.fromkeys((*handoff, *ids)))
    except Exception:  # noqa: BLE001 — a warm-up hint must never fail boot
        logger.debug("boot listed facade prewarm unavailable", exc_info=True)
        return 0


#: ``request.state`` attribute carrying ONE request's owner-ACK budget for
#: ``prompt``'s admission. Set — and always cleared — by
#: ``desktop_voice._admit`` around a live voice admission only (the short
#: ``_LIVE_OWNER_ACK_TIMEOUT_S`` budget); absent for every other route and
#: request, which keep the generic ``attach_client.ACK_TIMEOUT_S`` (15 s).
#: Live voice ran on the generic envelope once and a loaded host's ~17 s
#: acknowledgement turned "Open Slack." into a 15.1 s stall before the inbox
#: spool even answered ``queued`` (2026-12-25).
ADMISSION_ACK_TIMEOUT_STATE_ATTR = "_admission_ack_timeout_s"


def admission_ack_budget(request: Request) -> dict[str, float]:
    """The per-request ``ack_timeout_s`` kwarg for ``admit_prompt``, or nothing.

    Empty for every request without the override, so a default send spreads
    nothing new into the admission call and its frame stays byte-identical.
    """
    timeout_s = getattr(request.state, ADMISSION_ACK_TIMEOUT_STATE_ATTR, None)
    if timeout_s is None:
        return {}
    return {"ack_timeout_s": float(timeout_s)}


def receipts(request: Request) -> DesktopReceipts:
    value = getattr(request.app.state, "desktop_receipts", None)
    if value is None:
        value = DesktopReceipts(
            request.app.state.config_manager.config_dir,
            executors=getattr(request.app.state, "executors", None),
        )
        request.app.state.desktop_receipts = value
    return value


#: Refusals that did NOT leave a session behind on the peer, so a request id stays
#: usable: a retry after freeing a slot up, or after joining the network, must be able
#: to run rather than replay a refusal forever. ``relay_unavailable`` and
#: ``peer_unreachable`` are deliberately NOT here — in both, this device could not
#: prove the frame never landed, and the one failure that matters most is a retry that
#: mints a SECOND conversation on the peer. These are recorded instead, and the route
#: answers 503 (unconfirmed) rather than 409 (nothing changed).
_CREATE_UNCONFIRMED_CODES = frozenset({"relay_unavailable", "peer_unreachable"})


async def _remote_lifecycle(
    request: Request,
    session_id: str,
    *,
    action: Literal["archive", "unarchive", "delete"],
    confirm: bool = False,
) -> dict[str, Any] | None:
    """Run a lifecycle verb on the OWNER when the row is a peer's, else ``None``.

    ``None`` means "this device's session", and the caller keeps its existing path,
    which is what makes the branch additive: on a machine in no network the owner
    lookup answers ``None`` having read no relay, and the local route behaves exactly
    as it did.

    A REMOTE REFUSAL IS A 409 WITH THE OWNER'S OWN SENTENCE, or 404 for the one code
    that means the conversation is not there at all. Not 500: nothing failed, and the
    conversation the user can see exists — the sentence names the condition and its
    remedy, which is the same argument the local ``session_delete_refused`` arm makes
    one level down.

    THE DAEMON FORGETS A DELETED ID HERE TOO, for the reason the local delete does:
    a session that MOVED home and is then deleted on the peer would otherwise stay
    resident in this process, and this daemon would answer 200 where a fresh one
    answers 404 (the failure PR #390 fixed on the local path).
    """
    from local_operator.server.utils.desktop_mesh import (
        lifecycle_on_owner,
        remote_owner,
    )

    host_root = host(request).root
    owner = await run_interactive(request, remote_owner, host_root, session_id)
    if owner is None:
        return None
    device_id, device_name = owner
    result = await asyncio.to_thread(
        lifecycle_on_owner,
        host_root,
        session_id,
        action=action,
        peer=device_id,
        confirmed=confirm,
    )
    if result.get("ok"):
        if action == "delete":
            try:
                await host(request).forget(session_id)
            except Exception:  # noqa: BLE001 - forgetting is best effort, never the answer
                logger.exception("desktop pool could not drop the removed session %s", session_id)
            return {"session_id": session_id, "deleted": bool(result.get("deleted"))}
        return {"session_id": session_id, "archived": action == "archive"}
    code = str(result.get("code") or "session_lifecycle_refused")
    message = str(result.get("message") or "")
    if not message:
        # The fallback sentence is catalogue-owned (E2a); the envelope's text is
        # the same string it always rendered.
        message = _wd.remote_refusal_silent(device=device_name or device_id).envelope()["text"]
    raise HTTPException(
        404 if code == "session_not_found" else 409,
        _wd.desktop_refusal(error=message).envelope(code=code),
    )


async def _remote_receipt(
    request: Request, session_id: str, token: str, *, human: bool = False
) -> dict[str, Any] | None:
    """Clear a read receipt on the OWNER when the row is a peer's, else ``None``.

    ``None`` means "this device's session", and the caller keeps its existing cold
    path, byte for byte: the owner lookup is cache-first and reads no relay for a
    local id (``remote_owner``'s own contract), so the branch is free on the
    ordinary path.

    THE RECEIPT LIVES ON THE OWNER — the operator-reported defect this exists for.
    The unread mark is written by the owner's runtime into the owner's own
    attention store, so a cold local write here could only answer the shared
    ladder's 404 about a conversation the user can see. Success returns the
    owner's own state, the same shape the local success returns; the owner's
    superseded/unknown-token verdicts are re-raised as the LOCAL exceptions, so
    one condition gets one answer on both paths.

    AN UNREACHABLE OR REFUSING OWNER IS A 409 ``session_is_remote`` NAMING THE
    DEVICE: never the shared 404 ("not found" would be a lie about the user's own
    conversation, whose row is on their screen), and never the older clause ("this
    desktop cannot open a conversation on another device yet") — opening works now
    — that clause's ``_remote_open_refusal`` has zero callers — and the action
    here is a receipt, not an open.
    """
    from local_operator.server.utils.desktop_mesh import receipt_on_owner, remote_owner

    host_root = host(request).root
    owner = await run_interactive(request, remote_owner, host_root, session_id)
    if owner is None:
        return None
    device_id, device_name = owner
    result = await asyncio.to_thread(
        receipt_on_owner, host_root, session_id, token=token, peer=device_id, human=human
    )
    if result.get("ok"):
        state = result.get("state")
        return dict(state) if isinstance(state, dict) else {}
    code = str(result.get("code") or "")
    if code == SUPERSEDED_TOKEN_CODE:
        raise SupersededCompletionToken()
    if code == "unknown_completion_token":
        raise ValueError("unknown completion token")
    label = device_name or device_id
    # ONE USER-FACING NOUN: "the unread mark" is what the operator's own copy
    # names; "read receipt" stays in code and docs (design round 1, D3).
    # The owner's (or this relay's) sentence may end with its own period;
    # joining it into a clause below must not produce "..". The build-skew
    # classifier reads this JOINED form, so it runs after the strip.
    reason = str(result.get("message") or "").strip().rstrip(".")
    if code == "unreachable":
        # The reason this branch gets is mobility's sentence for the failed DIAL
        # ("{label} is unreachable …; nothing was changed") and would restate
        # this clause twice over. The family's shared diagnostic pointer takes
        # its place (see ``session/remote_open.unreachable_peer_sentence``), so
        # the branch keeps a next step instead of dead-ending (D1, D2).
        cause = "unreachable"
        message = (
            f"The unread mark for {session_id} lives on {label}, and it could not be "
            f"cleared there right now. /network doctor {label} diagnoses the link."
        )
    elif _owner_build_behind(reason):
        # THE OPERATOR-HIT COPY (2026-10-05), and the reason this branch composes
        # its own sentence instead of echoing the owner's: an owner whose build
        # predates the receipt op answers its raw authoriser refusal, which
        # embeds the INTERNAL op name ("'net_session_receipt' is not an operation
        # this build dispatches") where the user needs three truths — where the
        # mark lives, why it did not clear (an older build), and that clearing
        # works when that device updates. No diagnostic pointer on purpose:
        # "/network doctor" diagnoses a LINK, so naming it for a build skew would
        # offer an action that cannot work (the design rounds' D1 rule — this
        # branch still keeps a next step, and it is the one that changes the
        # outcome here).
        cause = "owner_build_behind"
        message = (
            f"The unread mark for {session_id} lives on {label}, and it could not be "
            f"cleared there right now: {label} runs an older build, and the mark clears "
            f"when that device updates."
        )
    else:
        cause = "refused"
        message = (
            f"The unread mark for {session_id} lives on {label}, and it could not be "
            f"cleared there right now{(': ' + reason) if reason else ''}."
        )
    # ONE CAUSE BESIDE THE CODE, for clients that branch on the class rather than
    # on prose: all three arms share ``code`` (the client's move is the same in
    # all three — paint the sentence and never fall through to the local path),
    # and the values follow the family's existing tokens — mobility's ``Moved``
    # codes ("unreachable", "refused") and readiness's ``behind`` build class
    # with the party named (``readiness.CODE_BEHIND``) — in the
    # ``authorizer._CAUSE_FOR`` shape: finer words where a local caller branches,
    # one coarse class for the machine consumer.
    raise HTTPException(
        409,
        _wd.desktop_refusal(error=message).envelope(code="session_is_remote") | {"cause": cause},
    )


#: The fixed phrase inside the refusal ``Authorizer.check`` gives an op this
#: build does not dispatch (``authorizer._required_capability``). It crosses as
#: a SENTENCE — the code stays local, because "which guard fired" is not
#: something a remote peer is told — so words are the only signal the receiving
#: end can classify on.
_OWNER_BUILD_BEHIND_MARKER = "is not an operation this build dispatches"


def _owner_build_behind(reason: str) -> bool:
    """Is this refusal an owner whose build predates the receipt op?

    That owner answers ``authorizer._required_capability``'s unknown-op refusal
    ("'net_session_receipt' is not an operation this build dispatches") — the
    operator-hit copy — and keying on the fixed phrase is therefore the contract,
    not a shortcut: the wire deliberately carries an authoriser refusal codeless
    (``wire.refusal_frame``), and ``credentials.client._transport_refusal_code``
    reads its own transport refusals the same way. Matched as a phrase rather
    than the full sentence so a future op name cannot silently stop matching —
    the only op this route sends is ``net_session_receipt`` — and pinned to the
    real refusal by ``tests/unit/server/test_desktop_mesh.py``, so a reworded
    refusal fails there rather than quietly re-embedding the raw copy here.
    """
    return _OWNER_BUILD_BEHIND_MARKER in reason


async def _refuse_remote_write(request: Request, session_id: str, *, noun: str) -> None:
    """Refuse a peer's row IN WORDS for writes this build cannot forward yet.

    The pin index and the delivery watermark live on the owner exactly as the
    read receipt does, but only the receipt has an owner-side verb in this build;
    forwarding for these two is deferred. What must not survive is the lie they
    used to answer with — the shared 404 ("not found") about a row the user can
    see — and a silent 200-no-op is the other lie (it would report a write that
    did not happen). So the answer is the family's 409: the state lives on the
    named device, this device cannot write it there yet, and nothing here
    changed.

    ``_remote_open_refusal`` beside the snapshot route is NOT what this reuses:
    it has zero callers since peer conversations became openable (mesh slice
    DB2), and its sentence about "opening" is about a different act.
    """
    from local_operator.server.utils.desktop_mesh import remote_owner

    owner = await run_interactive(request, remote_owner, host(request).root, session_id)
    if owner is None:
        return
    device_id, device_name = owner
    label = device_name or device_id
    raise HTTPException(
        409,
        _wd.session_is_remote_write(noun=noun, session_id=session_id, label=label).envelope(
            code="session_is_remote"
        ),
    )


def _provider_login_read_capable(inline_ui: int, viewer: int, bridge: Any) -> bool:
    """Base viewer read AND provider opt-in AND authenticated owner advertisement."""
    return bool(inline_ui and viewer and getattr(bridge, "inline_ui_provider_login_capable", False))


def _image_grid_read_capable(inline_ui: int, viewer: int, bridge: Any) -> bool:
    """Base viewer read AND image_grid opt-in AND authenticated owner advertisement."""
    return bool(inline_ui and viewer and getattr(bridge, "inline_ui_image_grid_capable", False))


def _search_error_response(request: Request, exc: BaseException) -> JSONResponse:
    from fastapi import HTTPException

    from local_operator.remote_compute.errors import RemoteComputeError
    from local_operator.tunnels.errors import LoginRequired

    if isinstance(exc, HTTPException):
        status = int(exc.status_code)
    elif isinstance(exc, LoginRequired):
        status = 401
    elif (
        isinstance(exc, RemoteComputeError)
        and isinstance(exc.status, int)
        and not isinstance(exc.status, bool)
    ):
        status = max(400, min(599, exc.status))
    else:
        status = 503
    headers: dict[str, str] = {}
    ra = getattr(exc, "retry_after", None)
    if isinstance(ra, (int, float)) and not isinstance(ra, bool) and ra >= 0:
        headers["Retry-After"] = str(max(0, int(ra)))
    return JSONResponse(
        status_code=status, content={"detail": "Session search unavailable."}, headers=headers
    )


def reply(result: Any) -> CRUDResponse[Any]:
    return CRUDResponse(status=200, message="Desktop session result.", result=result)


def store_root(request: Request) -> pathlib.Path:
    """The config root whose volume a store failure is about.

    Read from the APP's config manager rather than from the process's env
    default so the answer is about the volume the stores actually live on: a
    backend started against a relocated root, or a test that mounted the app on
    a ``tmp_path``, must not have its free space measured somewhere else.
    """
    manager = getattr(request.app.state, "config_manager", None)
    directory = getattr(manager, "config_dir", None)
    if directory is not None:
        # ``pathlib`` rather than ``Path``: this module imports FastAPI's ``Path``
        # for path parameters, and the name is taken.
        return pathlib.Path(directory)
    from local_operator.paths import config_dir

    return config_dir()


#: Composes a route's refusal sentence from a classified store failure and the
#: volume the store lives on. ``None`` means the classifier's own sentence, which
#: is what every route that carries a MESSAGE gets -- see :func:`_store_refusal`.
StoreRefusalCopy = Callable[[StoreFailure, pathlib.Path | None], str]


def receipts_refusal(failure: StoreFailure, root: pathlib.Path | None) -> str:
    """The receipt routes' own refusal sentence.

    Both of them: ``POST /v1/desktop/sessions/{session_id}/seen`` clears one
    conversation's receipt and ``POST /v1/desktop/attention/seen`` clears a batch,
    and neither sends a message. A composer passed to one and not the other is how
    this defect shipped twice (review round 4, M1), so the pins below are
    handler-level on each route rather than on this function alone.

    WHY THESE ROUTES COMPOSE THEIR OWN COPY (QA round 2, Q1). The classifier's
    sentences are the SEND path's and were written for a request carrying a
    message: on a full volume both routes answered "the message could not be
    written ... and send it again" about a receipt clear, which has no message in
    it and sends nothing, and both answered "it will catch up on its own" to a
    write the user had just asked for. That is the defect this PR already fixed on
    the TUI (agent review round 1 F1 / UX round 1 U8), left standing on this
    surface; the fix has the same shape: the CLASSIFICATION stays shared, the
    SENTENCE says what the route was doing.

    Three conditions, three answers, because they need three different actions:
    contention is retryable and the remedy is to ask again -- the desktop client
    paints this sentence and reads the retry case from the CODE, so the sentence
    still has to carry the instruction; a full volume needs space freed on the
    volume this store lives on, then the request again; anything else needs the
    machine looked at and will not clear by retrying.

    ``root`` is the config root :func:`store_root` resolved, and it is named for
    the same reason the classifier names it: a machine has several volumes, and
    "check the disk" with no destination is not an instruction. No exception text
    is composed in here -- a store error names file paths, the rule
    :func:`_store_refusal` states at length.

    The shape follows the arm above it: the ``SessionStoreUnavailable`` arm
    already composes its own sentence rather than taking the exception's, and
    carries its own code. This is the same move for the same reason, one arm
    down.
    """
    where = display_root(root)
    if failure.code == STORE_BUSY:
        return "Read state is busy right now, so nothing was written. Try again in a moment."
    if failure.code == STORE_OUT_OF_SPACE:
        return (
            "This computer is out of disk space, so nothing was written. "
            f"Free some space on the volume holding {where}, then try again."
        )
    return (
        "The read state could not be written. Retrying will not help; "
        f"check {where} and the disk it is on."
    )


def _store_refusal(
    request: Request,
    failure: StoreFailure,
    error: BaseException,
    copy: StoreRefusalCopy | None = None,
) -> HTTPException:
    """Log what really happened, and build the client's vetted refusal.

    THE LOG RECORD IS THE DELIVERABLE, not a courtesy. This ladder used to raise
    ``from None`` with no record at all, so a store that could not be written
    left the operator a sentence about a busy read state and an empty log to
    check: attributing the 2026-09-17 disk-full incident took an hour of log
    archaeology through a runtime log that had recorded the same condition three
    other times. The exception is logged where it is still live, with the route
    and the session, because the client's copy may never carry it (a store error
    names file paths -- the rule the ConnectionError arm below states at length).

    ``copy`` is the route's own sentence composer, and ``None`` is every route that
    carries a message and can say so honestly: those keep the shared classifier's
    sentence, which a client paints verbatim rather than keeping a second copy of.
    The arms that need their own nouns say why at their own composer --
    :func:`receipts_refusal` today, because a receipt clear is not a message send.
    """
    session_id = request.path_params.get("session_id")
    logger.log(
        failure.level,
        "desktop store failure %s at %s %s%s",
        failure.code,
        request.method,
        request.url.path,
        f" (session {session_id})" if session_id else "",
        # The traceback rides only the two conditions an operator has to act on,
        # where the stack IS the finding; contention is routine and clears on its
        # own, so a traceback per retry is noise that buries the records worth
        # reading (review round 1, R5). The line itself is emitted either way.
        exc_info=error if failure.traceback else None,
    )
    return HTTPException(
        failure.status,
        {
            "code": failure.code,
            "message": failure.message if copy is None else copy(failure, store_root(request)),
        },
    )


def _runtime_busy_refusal() -> "HTTPException":
    """The RETRYABLE control refusal, built in exactly one place.

    TWO ARMS RAISE IT — ``RuntimeUnresponsiveError`` (a sync expiry, raised by the
    facade) and a ``ConnectionError`` carrying ``owner_alive`` (an
    ``OwnerAckTimeout``, raised when the owner accepted the socket and did not
    acknowledge in time). They are the same fact to a client, so they must not
    drift: the code and the disposition ARE the contract, and a second copy of the
    body is a second place to forget a field (agent review round 1, NIT-1).
    """
    return HTTPException(
        503,
        _wd.runtime_unreachable().envelope(code=RUNTIME_BUSY)
        | {"retryable": True, "retry_after_ms": RUNTIME_BUSY_RETRY_AFTER_MS},
        headers={"Retry-After": str(max(1, RUNTIME_BUSY_RETRY_AFTER_MS // 1000))},
    )


def _owner_busy(error: BaseException) -> bool:
    """Is ``error`` one of the two "alive but did not answer in time" facts?

    The same predicate :func:`errors` uses to choose :func:`_runtime_busy_refusal`
    (a sync expiry, or an ack timeout carrying ``owner_alive``), read here so the
    message route can QUEUE instead of refusing. Kept beside the refusal so the
    two cannot drift on what "busy" means.
    """
    return isinstance(error, RuntimeUnresponsiveError) or bool(getattr(error, "owner_alive", False))


#: The image MIME types a desktop image attachment may carry into an inbox row.
#: ONE set for both spool doors (the busy-owner queue and the cold first-prompt
#: queue) so the two cannot disagree about which stored bytes are stageable.
_INBOX_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})


def _stage_inbox_refs(
    root: pathlib.Path, body: "Prompt"
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]] | None:
    """Stage a prompt's images and files as store refs for an ``InboxLine``.

    THE ONE STAGING IMPLEMENTATION for both desktop spool writers — the
    busy-owner queue (:func:`_queue_or_refuse`) and the cold first-prompt queue
    (:func:`_queue_cold_first_prompt`). The refs are exactly what the runtime's
    boot/live drain hands to ``Session.prompt``, so a queued message carries the
    same attachment bytes an admitted one would.

    Returns ``None`` when an image cannot be staged: the digest is not in this
    store, its stored MIME is not an allowed image type, or the store write
    failed. Both callers treat that as "do not promise this message queued" —
    a row without its picture would answer a different message than the user
    sent. Files are references already stored by the upload route and travel
    verbatim, as they do on the ordinary admission frame.
    """
    if not body.images and not body.files:
        return (), ()
    from local_operator.session.attachments import AttachmentStore

    store = AttachmentStore(root / "attachments")
    staged_images: list[dict[str, Any]] = []
    for img in body.images:
        if img.digest is not None:
            if not store.has(img.digest):
                return None
            stored_mime = (store.mime_type_for(img.digest) or "").strip().lower()
            if stored_mime not in _INBOX_IMAGE_MIMES:
                return None
            entry: dict[str, Any] = {
                "digest": img.digest,
                "mime_type": stored_mime,
            }
            size = img.bytes or store.size_for(img.digest)
            if size is not None:
                entry["bytes"] = size
            if img.origin_path:
                entry["origin_path"] = img.origin_path
            staged_images.append(entry)
        elif img.data_b64 is not None:
            ref = store.put(img.data_b64, img.mime_type)
            if ref is None:
                return None
            entry = {
                "digest": ref.digest,
                "mime_type": ref.mime_type,
                "bytes": ref.bytes,
            }
            if img.origin_path:
                entry["origin_path"] = img.origin_path
            staged_images.append(entry)
    staged_files = [f.model_dump() for f in body.files]
    return tuple(staged_images), tuple(staged_files)


def _prompt_inbox_line(
    body: "Prompt",
    *,
    inline_ui: bool,
    image_refs: tuple[dict[str, Any], ...] = (),
    file_refs: tuple[dict[str, Any], ...] = (),
) -> "InboxLine":
    """Build the ONE ``InboxLine`` shape both desktop spool doors write."""
    from local_operator.session.runtime.inbox import SOURCE_USER, InboxLine

    return InboxLine(
        text=body.text,
        sender={"input_surface": "desktop"},
        mode="steer" if body.mode == "steer" else "mailbox",
        written_at=time.time(),
        # ``wake`` + ``SOURCE_USER`` is what makes ``append_for_successor``
        # record the turn as OWED, so if the owner dies before its live drain
        # runs, the wake supervisor raises a successor whose boot drain runs it
        # (``local_operator.wakes.spooled``). The live drain settles it.
        wake=True,
        source=SOURCE_USER,
        command_id=body.request_id,
        inline_ui=inline_ui,
        image_refs=image_refs,
        file_refs=file_refs,
        # Dictation provenance rides the row so a queued voice prompt keeps its
        # voice-summary note / input path when the drain replays it. Empty values
        # are omitted on serialization, keeping typed rows byte-identical.
        input_mode=body.input_mode or "",
        input_path=body.input_path or "",
    )


def _conversation_is_empty(directory: pathlib.Path) -> bool:
    """Whether this session has no durable conversation content yet.

    The cold-queue incident left zero-message directories with no
    ``transcript.jsonl`` at all, and a zero-byte plain file is the same empty
    conversation (``compression.transcript_state`` counts it present, hence the
    explicit size check). Any compressed archive, any non-empty plain file and
    an unreadable directory are NOT empty, so an existing conversation keeps
    taking the blocking admission path.
    """
    try:
        state = compression.transcript_state(directory)
        if state == compression.TRANSCRIPT_ABSENT:
            return True
        if state != compression.TRANSCRIPT_PRESENT:
            return False
        if compression.archive_path(directory) is not None:
            return False
        info = compression.plain_path(directory).stat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size == 0


def _cold_queue_body_eligible(body: "Prompt") -> bool:
    """Whether this prompt body can be carried faithfully by an inbox row.

    Carried: ``mode == "prompt"``, text, staged ``image_refs``/``file_refs``,
    ``input_mode``/``input_path`` (dictated and mixed prompts included — the row
    carries them so the drain's prompt keeps its voice-summary provenance), and
    ``stt_receipt_ids`` (claimed once AFTER the durable queue write, never in the
    owner's prompt frame).

    Refused (keeps blocking admission): a ``steer`` mode, pinned ``queue``/``both``
    delivery (the row has no delivery field and a live drain would read it as an
    urgent steer), raw ``body.audio`` (recordings have no inbox field), and
    ``on_screen`` Computer directives.
    """
    return (
        body.mode == "prompt"
        and not body.audio
        and body.delivery not in ("queue", "both")
        and not body.on_screen
    )


#: Upper bound on holding a bridge reference for a cold-queued prompt's warm /
#: delivery when no SSE viewer holds the bridge (patchable in tests).
_COLD_QUEUE_WARM_HOLD_S = 60.0
_COLD_QUEUE_WARM_POLL_S = 0.2
_COLD_QUEUE_WARM_FAILED_GRACE_S = 5.0
_COLD_QUEUE_WARM_STOP_POLL_S = 5.0
#: Strong references to detached hold tasks so asyncio's weak task registry never
#: garbage-collects an active warm hold mid-flight.
_COLD_QUEUE_WARM_TASKS: set[asyncio.Task[None]] = set()
#: Per-config-root single-flight background tasks that nudge the wake supervisor
#: (``wakes.spooled._raise_reader``) off the HTTP ``POST /messages`` path.
_RAISE_READER_TASKS: dict[str, asyncio.Task[None]] = {}
#: Trailing ``(root, session_id)`` rerun request coalesced while a nudge task is
#: already in flight for the same config root.
_RAISE_READER_RERUN: dict[str, tuple[pathlib.Path, str]] = {}


def _schedule_raise_spool_reader(root: pathlib.Path, session_id: str) -> asyncio.Task[None] | None:
    """Coalesce best-effort wake-supervisor nudges off the HTTP send path.

    ``wakes.spooled._raise_reader`` invokes ``launchctl`` (up to 15 s worst
    case). By the time this runs, the inbox row and its owed-turn obligation
    are already durable on disk, so blocking ``POST /messages`` on ``launchctl``
    stalls sends behind OS service supervision. Mirrors
    ``serving._schedule_raise_successor_reader_on`` with one in-flight task per
    config root plus at most one trailing rerun.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    key = str(root)
    existing = _RAISE_READER_TASKS.get(key)
    if existing is not None and not existing.done() and existing.get_loop() is loop:
        _RAISE_READER_RERUN[key] = (root, session_id)
        return existing

    async def _runner(initial_root: pathlib.Path, initial_session_id: str) -> None:
        from local_operator.wakes import spooled as spooled_module

        next_target: tuple[pathlib.Path, str] | None = (initial_root, initial_session_id)
        try:
            while next_target is not None:
                target_root, target_sid = next_target
                _RAISE_READER_RERUN.pop(key, None)
                try:
                    await asyncio.to_thread(spooled_module._raise_reader, target_root, target_sid)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 — raising the wake supervisor is best-effort
                    logger.debug("desktop: background spool reader nudge failed", exc_info=True)
                next_target = _RAISE_READER_RERUN.pop(key, None)
        finally:
            if _RAISE_READER_TASKS.get(key) is asyncio.current_task():
                _RAISE_READER_TASKS.pop(key, None)
                _RAISE_READER_RERUN.pop(key, None)

    task = loop.create_task(_runner(root, session_id), name=f"spool-raise-reader-{session_id[:8]}")
    _RAISE_READER_TASKS[key] = task
    return task


def _cold_queue_conversation_evidence(
    directory: pathlib.Path,
) -> "tuple[bool, Any]":
    """Sync predicate (run in a thread): brand-new local chat + stored attachment.

    0. The directory is a local-door session (``_door_may_open``). Peer / hidden
       origin sessions resolve to a remote bridge; taking ``control_only=True``
       for them skips ``attach_existing`` and breaks peer externalisation.
    1. The conversation is empty (no transcript / zero-byte plain, no archive).
       Non-empty follow-ups belong on direct ``admit_prompt`` (with our
       in-queue ``TurnInFlight`` retry + dispose spool), never inbox spool.
    2. ``attachment.json`` is readable, and a TEAM attachment carries the
       completed local authority create wrote (``bind_session_attachment`` ->
       ``authorize_named_team``): an absent, half-written or foreign
       ``local-team-binding.json`` stays on direct admission, which restores it
       or raises ``409 unresolved_attachment``. A binding with NO team
       attachment is inconsistent evidence and stays there too. An AGENT
       attachment has no local binding and is allowed; the caller still has to
       prove the named target resolves (``_cold_queue_target_resolves``), so an
       unresolved profile keeps the typed refusal on the wire.
    3. An unbound ``mesh.json`` origin stamp (``needs_reauthorization``) stays on
       direct admission: a peer-placed session owes an authority re-check the
       route owns.

    Returns ``(eligible, stored_attachment)``; ``stored_attachment`` is what
    the async caller resolves for a team/agent target.
    """
    from local_operator.network.move_team import (
        LOCAL_BINDING_NAME,
        has_local_authority,
        needs_reauthorization,
    )
    from local_operator.resume import read_session_attachment_evidence
    from local_operator.server.utils.desktop_sessions import _door_may_open

    if not (directory.is_dir() and _door_may_open(directory)):
        return False, None
    if not _conversation_is_empty(directory):
        return False, None
    try:
        stored = read_session_attachment_evidence(directory)
    except Exception:  # noqa: BLE001 — unreadable attachment evidence: direct refusal owns it
        return False, None
    binding_path = directory / LOCAL_BINDING_NAME
    if stored is not None and stored.team:
        if not binding_path.exists():
            return False, None
        try:
            if needs_reauthorization(directory) or not has_local_authority(directory, stored.team):
                return False, None
        except Exception:  # noqa: BLE001 — unreadable binding: direct admission owns it
            return False, None
    elif binding_path.exists():
        return False, None
    try:
        if (directory / "mesh.json").is_file() and needs_reauthorization(directory):
            return False, None
    except OSError:
        return False, None
    return True, stored


def _cold_queue_target_resolves(root: pathlib.Path, stored: Any) -> bool:
    """Whether a brand-new chat's stored attachment resolves locally NOW.

    Runs in a worker (``run_interactive``): builds the same agent/team
    registries the desktop create route builds and asks ``validate_target``,
    the predicate ``create``'s own admission used. A target that no longer
    resolves (a team deleted, a profile removed between create and send) stays
    on direct admission, so the sender receives the typed
    ``unresolved_attachment`` refusal instead of a queued promise the runtime
    drain would have to refuse asynchronously. The boot drain still runs the
    owner-side ``check_attachment`` authority check on delivery.

    KNOWN WINDOW (review round 1, MINOR): a team/profile deleted AFTER this
    probe passes but BEFORE the boot drain reaches the row (or the live pass
    rechecks) makes the delivered ``handle.prompt`` raise
    ``unresolved_attachment``; the drain re-spools the row and logs it loudly,
    so nothing is lost and the owed-turn wake row stays for a later admission.
    Closing it would require holding the target registry across the whole
    runtime boot, which is not worth the coupling for an edit this rare.
    """
    from local_operator.agents import AgentRegistry
    from local_operator.server.utils.desktop_profiles import validate_target
    from local_operator.teams import TeamRegistry

    try:
        agents = AgentRegistry(root)
        teams = TeamRegistry(root)
        if stored.team:
            validate_target(agents, teams, "team", stored.team)
        if stored.agent:
            validate_target(agents, teams, "agent", stored.agent)
    except Exception:  # noqa: BLE001 — unresolved/unreadable target: direct admission owns it
        return False
    return True


async def _session_was_stopped(
    target: Any, remote: Any, root: pathlib.Path, session_id: str
) -> bool:
    """Check whether ``remote`` was deliberately stopped without hitting ``lop-io-default``.

    ``AttachedSession.session_was_stopped`` calls ``asyncio.to_thread`` internally.
    When ``remote`` is an unpatched ``AttachedSession`` instance, perform the exact
    same ``wake_store.read_entry`` / ``find_runtime_record`` check on ``meta``
    (``lop-io-meta``) so ``POST /messages`` never queues behind saturated default
    workers; custom stubs or monkeypatched ``session_was_stopped`` methods still
    run verbatim.
    """
    from local_operator.session.attached import AttachedSession

    if (
        isinstance(remote, AttachedSession)
        and type(remote).session_was_stopped is AttachedSession.session_was_stopped
        and "session_was_stopped" not in remote.__dict__
    ):
        if getattr(remote, "_deliberate_stop", False):
            return True
        from local_operator.mobile.attach_client import find_runtime_record
        from local_operator.wakes import store as wake_store

        cfg_dir = getattr(remote, "_config_dir", root)
        sid = getattr(remote, "_session_id", session_id)
        entry = await run_open_meta(target, wake_store.read_entry, cfg_dir, sid)
        if entry is None or not entry.get("stopped_at"):
            return False
        record, _ = await run_open_meta(target, find_runtime_record, cfg_dir, sid)
        return record is None
    stopped_fn = getattr(remote, "session_was_stopped", None)
    if callable(stopped_fn):
        from collections.abc import Awaitable, Callable
        from typing import cast

        return (await cast(Callable[[], Awaitable[bool]], stopped_fn)()) is True
    return False


async def _await_interactive_spool_write(
    target: Any, function: Any, *args: Any, **kwargs: Any
) -> Any:
    """Join a spool write on the interactive pool (matching ``await_spool_write`` cancellation)."""
    task = asyncio.create_task(run_interactive(target, function, *args, **kwargs))
    cancellation: asyncio.CancelledError | None = None
    failure: BaseException | None = None
    while True:
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            if task.cancelled():
                failure = exc
                break
            if cancellation is None:
                cancellation = exc
            if not task.done():
                continue
        except BaseException as exc:
            failure = exc
            break
        try:
            result = task.result()
        except BaseException as exc:
            failure = exc
            break
        if cancellation is not None:
            raise cancellation
        return result
    if failure is None:  # pragma: no cover - defensive, not a reachable state
        raise RuntimeError("spool write settled without a result or failure")
    if cancellation is not None:
        raise BaseExceptionGroup("cancelled spool write also failed", [cancellation, failure])
    raise failure


async def _cold_queue_session_eligible(
    root: pathlib.Path, session_id: str, body: "Prompt", *, target: Any = None
) -> bool:
    if not _cold_queue_body_eligible(body):
        return False
    eligible, stored = await run_open_meta(
        target, _cold_queue_conversation_evidence, root / "sessions" / session_id
    )
    if not eligible:
        return False
    if stored is not None and (stored.team or stored.agent):
        return await run_interactive(target, _cold_queue_target_resolves, root, stored)
    return True


def _pending_held_command_ids(directory: pathlib.Path, command_ids: list[str]) -> set[str]:
    from local_operator.session.runtime.inbox import peek_inbox

    try:
        present = {str(getattr(r, "command_id", "") or "") for r in peek_inbox(directory)}
    except Exception:  # noqa: BLE001 — keep holding on a transient read error
        return set(command_ids)
    return {cid for cid in command_ids if cid in present}


async def _hold_warm_for_queued_rows(
    bridge: DesktopSessionBridge,
    *,
    root: pathlib.Path,
    directory: pathlib.Path,
    session_id: str,
    command_ids: list[str],
) -> None:
    """Own ONE already-acquired bridge reference until queued rows drain or budget ends.

    WHY: ``bridge.warm()`` only spawns ``self.warm_task``. When the HTTP request's
    bridge ref is released with no SSE viewer open, ``release()`` drops ``users``
    to 0 and ``_detach()`` cancels ``warm_task`` — stranding the spooled row for
    10s+ (or forever on non-default config dirs where the wake supervisor refuses
    to repoint). Holding one extra bridge ref from BEFORE the request releases
    keeps ``users >= 1`` so ``_detach`` cannot run; once a drain moves the row out
    of ``inbox.jsonl`` (or warm fails past its grace, the session stops, or the
    bounded deadline passes), ``finally`` releases the ref so the runtime
    process runs the turn on its own and idle residency can reclaim normally.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _COLD_QUEUE_WARM_HOLD_S
    failure_since: float | None = None
    next_stop_check = loop.time() + _COLD_QUEUE_WARM_STOP_POLL_S
    reason = "timeout"
    try:
        try:
            await bridge.warm()
        except Exception:  # noqa: BLE001 — warm refusal keeps row durable, grace-bounded
            logger.info("cold-queued warm start failed for session %s", session_id, exc_info=True)
            failure_since = loop.time()
        while True:
            remaining = await run_background(
                bridge, _pending_held_command_ids, directory, command_ids
            )
            if not remaining:
                reason = "delivered"
                break
            now = loop.time()
            if now >= deadline:
                break
            wt = getattr(bridge, "warm_task", None)
            warm_failed = False
            if wt is not None and wt.done():
                try:
                    warm_failed = wt.exception() is not None
                except BaseException:  # noqa: BLE001 — CancelledError counts as failed
                    warm_failed = True
            if warm_failed:
                if failure_since is None:
                    failure_since = now
                elif now - failure_since >= _COLD_QUEUE_WARM_FAILED_GRACE_S:
                    reason = "warm failed"
                    break
            else:
                failure_since = None
            if now >= next_stop_check:
                next_stop_check = now + _COLD_QUEUE_WARM_STOP_POLL_S
                remote = getattr(bridge, "remote", None)
                if remote is not None and callable(getattr(remote, "session_was_stopped", None)):
                    try:
                        if await _session_was_stopped(bridge, remote, root, session_id):
                            reason = "session stopped"
                            break
                    except Exception:  # noqa: BLE001 — a failed probe never drops the hold
                        pass
            await asyncio.sleep(_COLD_QUEUE_WARM_POLL_S)
        if reason == "delivered":
            logger.info(
                "cold-queued prompt(s) %s delivered for session %s; releasing bridge hold",
                command_ids,
                session_id,
            )
        else:
            logger.warning(
                "cold-queued warm hold for session %s ended (%s, %s remaining); "
                "rows remain durable in inbox.jsonl and owed-turn state",
                session_id,
                reason,
                len(_pending_held_command_ids(directory, command_ids)),
            )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 — a background warm monitor never raises out
        logger.warning("held cold-queue warm failed for session %s", session_id, exc_info=True)
    finally:
        try:
            await bridge.release()
        except Exception:  # noqa: BLE001 — release is best-effort on teardown
            logger.warning("cold-queue hold release failed for %s", session_id, exc_info=True)


def _start_held_warm(
    bridge: DesktopSessionBridge,
    *,
    root: pathlib.Path,
    directory: pathlib.Path,
    session_id: str,
    command_ids: list[str],
) -> asyncio.Task[None]:
    """Spawn a tracked warm/delivery monitor that owns the caller's extra bridge ref."""
    task = asyncio.create_task(
        _hold_warm_for_queued_rows(
            bridge,
            root=root,
            directory=directory,
            session_id=session_id,
            command_ids=command_ids,
        ),
        name=f"cold-queue-warm-{session_id[:8]}",
    )
    _COLD_QUEUE_WARM_TASKS.add(task)
    task.add_done_callback(_COLD_QUEUE_WARM_TASKS.discard)
    return task


async def _queue_cold_first_prompt(
    request: Request,
    session_id: str,
    body: "Prompt",
    bridge: DesktopSessionBridge,
    *,
    inline_ui: bool,
    cold_eligible_conversation: bool | None = None,
) -> dict[str, Any] | None:
    """Queue a brand-new local first prompt to the durable inbox in <1s.

    SUB-SECOND NEW-CHAT + SEND. Cold HTTP admission used to hold the request
    across engage/sync (measured 11-17 s under load — longer than the client's
    deadline). Desktop prewarms/watches new drafts so a spawning runtime record or
    ``owner_pid`` often already exists by send time; none of those prewarm signals
    disqualify an EMPTY, locally bound conversation. Scope exclusions are
    deliberate and shared with ``control_only_acquire`` via one predicate:
    non-empty follow-ups, ``attachment.json``/pre-binding sessions, ``steer``/
    ``queue``/``both``/raw audio/on_screen, explicitly stopped sessions, peer
    remotes and NON-COLD facades (``is_cold is not True``) keep direct admission
    (returning ``status: "admitted"`` once the runtime owns the turn, or the
    busy queue's ``"queued"``).

    A local cold-facade send writes the inbox row + owed-turn obligation
    (``raise_reader=False``, scheduling the wake-supervisor nudge off-loop via
    :func:`_schedule_raise_spool_reader`) and hands ONE extra bridge reference
    (acquired BEFORE the row is committed) to ``_hold_warm_for_queued_rows`` so
    ``bridge.warm()`` survives request release even when no SSE viewer is open.
    Receipt caching inside ``receipts.run_prompt`` replays ``request_id`` retries
    from the cached receipt plus transcript-index dedupe — never a second row.
    """
    root = store_root(request)
    directory = root / "sessions" / session_id
    if cold_eligible_conversation is None:
        cold_eligible_conversation = await _cold_queue_session_eligible(
            root, session_id, body, target=request
        )
    if not cold_eligible_conversation or not _cold_queue_body_eligible(body):
        return None
    remote = getattr(bridge, "remote", None)
    if remote is None or getattr(bridge, "remote_row", None) is not None:
        return None
    if getattr(remote, "can_ever_bind", True) is False:
        return None
    # Cold queue applies ONLY to genuinely cold facades (strict bool ``True``).
    # Non-cold facades have a bound/attached socket where direct admit_prompt is
    # already fast and MUST preserve RuntimeRetiring (409 runtime_retiring) and
    # TurnInFlight semantics — never spool behind a retiring owner's back. (Also
    # never treat stub ``__getattr__`` callables for ``is_cold`` as truthy.)
    if getattr(remote, "is_cold", None) is not True:
        return None
    if await _session_was_stopped(request, remote, root, session_id):
        return None

    from local_operator.mobile.attach_client import find_runtime_record
    from local_operator.session.runtime.inbox import (
        SPOOL_RECEIPT_PROMPT,
        append_for_successor,
        live_inbox_owner,
    )
    from local_operator.session.runtime.types import LIVE_INBOX_CAPABILITY

    # Never cold-spool into a published LIVE owner that lacks ``live-inbox-v1``
    # (an older build or TUI host whose loop never runs _watch_live_inbox): its
    # row would sit until a later boot while we claimed a runtime will run it.
    # A prewarmed/booting runtime record or lease pid WITH live-inbox capability
    # (or still unpublished) does NOT disqualify — boot/live drain owns it.
    record, _owner_pid = await run_open_meta(request, find_runtime_record, root, session_id)
    owner = await run_open_meta(request, live_inbox_owner, root, session_id)
    if (
        owner is None
        and record is not None
        and LIVE_INBOX_CAPABILITY not in (record.capabilities or [])
    ):
        # Published record without live-inbox capability and no live inbox
        # owner: an in-process non-draining host (or older owner) — keep socket.
        return None

    # Acquire the extra bridge hold BEFORE writing the row so a failed acquire
    # never leaves an unbacked "queued" row. ``control_only=True`` skips display
    # attach and only increments ``users`` under ``bridge.lock``. Exactly ONE
    # release happens on any failure exit below; once ``_start_held_warm`` runs,
    # ownership of the hold transfers to the monitor's ``finally``.
    try:
        await bridge.acquire(control_only=True)
    except Exception:  # noqa: BLE001 — DaemonRetiring or acquire failure: direct path owns
        logger.info("could not hold bridge ref for cold queue %s", session_id, exc_info=True)
        return None

    async def _give_up() -> None:
        try:
            await bridge.release()
        except Exception:  # noqa: BLE001
            logger.debug("pre-queue hold cleanup failed", exc_info=True)

    staged = await run_interactive(request, _stage_inbox_refs, root, body)
    if staged is None:
        await _give_up()
        return None
    image_refs, file_refs = staged
    line = _prompt_inbox_line(body, inline_ui=inline_ui, image_refs=image_refs, file_refs=file_refs)
    try:
        written = await _await_interactive_spool_write(
            request,
            append_for_successor,
            root,
            directory,
            line,
            raise_reader=False,
            cwd=str(getattr(remote, "cwd", "") or getattr(bridge, "cwd", "") or ""),
        )
    except Exception:  # noqa: BLE001 — spool failure falls through to direct admission
        logger.warning("could not queue a cold prompt for session %s", session_id, exc_info=True)
        await _give_up()
        return None
    if not written:
        await _give_up()
        return None
    # The prompt row + owed-turn obligation are durable on disk; nudge the wake
    # supervisor off the HTTP response path so ``launchctl`` never stalls send(200).
    _schedule_raise_spool_reader(root, session_id)

    # Bind the dictation spend receipt to this session once, AFTER the durable
    # row landed and inside the non-replayed receipt callback (replays never
    # re-enter this callback; replay=True repair runs only on replay).
    if body.stt_receipt_ids:
        try:
            await _claim_stt(request, session_id, body)
        except Exception:  # noqa: BLE001 — row is already durable; monitor still runs it
            logger.warning("cold queue STT claim failed for %s", session_id, exc_info=True)

    _start_held_warm(
        bridge,
        root=root,
        directory=directory,
        session_id=session_id,
        command_ids=[body.request_id],
    )
    logger.warning(
        "desktop message %s queued inbox-first for cold/not-ready session %s",
        body.request_id,
        session_id,
    )
    return {
        "status": "queued",
        "command_id": body.request_id,
        "duplicate": False,
        "detail": SPOOL_RECEIPT_PROMPT,
    }


async def _queue_or_refuse(
    request: Request,
    session_id: str,
    body: "Prompt",
    error: BaseException,
    *,
    bridge: Any | None = None,
) -> dict[str, Any]:
    """Queue ONE message for a live-but-busy or booting owner, or re-raise.

    Healthy live inbox owners (``live-inbox-v1``) keep the exact existing
    ``raise_reader=False`` live-drain spool with ``SPOOL_RECEIPT_LIVE``.

    BOOT / TRANSITION FALLBACK: while a runtime is still booting or re-attaching,
    ``live_inbox_owner`` is None even though a runtime record / owner pid exists
    or the bridge is cold/warming — refusing there gave a 503 ``runtime_busy``
    for a runtime seconds away from draining its boot inbox. When the facade is
    not a warm attached non-draining owner, the bridge is local, the session is
    not explicitly stopped, and a runtime record/owner pid exists (or the
    bridge is cold / warm in flight), write the row with ``raise_reader=False``,
    coalesce the wake-supervisor nudge off-loop via
    :func:`_schedule_raise_spool_reader`, schedule ``bridge.warm()`` and answer
    ``queued``. At-most-once is preserved
    by ``command_id=body.request_id`` and the receipt journal, exactly as above.

    Refusals kept unchanged in ALL branches: pinned ``delivery`` in
    ``("queue", "both")`` and raw ``body.audio`` are never downgraded or dropped.
    """
    if body.delivery in ("queue", "both"):
        raise error
    if body.audio:
        raise error
    from local_operator.mobile.attach_client import find_runtime_record
    from local_operator.session.runtime.inbox import (
        SPOOL_RECEIPT_LIVE,
        SPOOL_RECEIPT_PROMPT,
        append_for_successor,
        live_inbox_owner,
    )
    from local_operator.session.runtime.types import (
        INBOX_IMAGE_REFS_CAPABILITY,
        LIVE_INBOX_CAPABILITY,
    )

    root = store_root(request)
    directory = root / "sessions" / session_id
    owner = await run_open_meta(request, live_inbox_owner, root, session_id)
    boot_transition = False
    remote = getattr(bridge, "remote", None) if bridge is not None else None
    if owner is None:
        local = bridge is None or getattr(bridge, "remote_row", None) is None
        record, owner_pid = await run_open_meta(request, find_runtime_record, root, session_id)
        # Read capability from the DURABLE record, not bridge flags: on an
        # exception path pool.session has already released (and possibly
        # detached) the bridge, whose is_cold then flips True.
        if record is not None and LIVE_INBOX_CAPABILITY not in (
            getattr(record, "capabilities", ()) or ()
        ):
            # A published LIVE owner without live-inbox-v1 (older build, TUI
            # host) will not read its inbox until some later boot: keep its
            # busy refusal rather than parking a row nobody live reads.
            raise error
        warm_task = getattr(bridge, "warm_task", None) if bridge is not None else None
        warm_in_flight = warm_task is not None and not warm_task.done()
        booting_owner = (
            record is not None
            or owner_pid is not None
            or warm_in_flight
            or bridge is None
            or remote is None
            or bool(getattr(remote, "is_cold", False))
        )
        not_stopped = True
        if remote is not None and hasattr(remote, "session_was_stopped"):
            try:
                not_stopped = not await _session_was_stopped(request, remote, root, session_id)
            except Exception:  # noqa: BLE001 — unreadable stop fact fails closed
                not_stopped = False
        if not (local and booting_owner and not_stopped):
            raise error
        boot_transition = True

    image_refs: tuple[dict[str, Any], ...] = ()
    file_refs: tuple[dict[str, Any], ...] = ()
    if body.images or body.files:
        if owner is not None:
            owner_caps = getattr(owner, "capabilities", ()) or ()
            if INBOX_IMAGE_REFS_CAPABILITY not in owner_caps:
                raise error
        staged = await run_interactive(request, _stage_inbox_refs, root, body)
        if staged is None:
            raise error
        image_refs, file_refs = staged
    line = _prompt_inbox_line(
        body, inline_ui=body.inline_ui, image_refs=image_refs, file_refs=file_refs
    )
    boot_held = False
    if boot_transition and bridge is not None:
        try:
            await bridge.acquire(control_only=True)
            boot_held = True
        except Exception:  # noqa: BLE001 — DaemonRetiring / acquire failure: refuse cleanly
            logger.info("could not hold bridge ref for boot-transition queue", exc_info=True)
            raise error

    try:
        spool_kwargs: dict[str, Any] = {"raise_reader": False}
        if boot_transition:
            spool_kwargs["cwd"] = str(
                getattr(remote, "cwd", "") or getattr(bridge, "cwd", "") or ""
            )
        written = await _await_interactive_spool_write(
            request,
            append_for_successor,
            root,
            directory,
            line,
            **spool_kwargs,
        )
    except Exception:  # noqa: BLE001 — an unwritable spool is the busy refusal, not a crash
        logger.warning("could not queue a message for session %s", session_id, exc_info=True)
        written = False
    if not written:
        if boot_held and bridge is not None:
            try:
                await bridge.release()
            except Exception:  # noqa: BLE001
                logger.debug("boot queue hold release failed", exc_info=True)
        raise error

    if boot_transition:
        _schedule_raise_spool_reader(root, session_id)
        if boot_held and bridge is not None:
            _start_held_warm(
                bridge,
                root=root,
                directory=directory,
                session_id=session_id,
                command_ids=[body.request_id],
            )
        logger.warning(
            "desktop message %s queued for booting/transition session %s (receipt %s)",
            body.request_id,
            session_id,
            SPOOL_RECEIPT_PROMPT,
        )
        return {
            "status": "queued",
            "command_id": body.request_id,
            "duplicate": False,
            "detail": SPOOL_RECEIPT_PROMPT,
        }

    logger.warning(
        "desktop message %s queued for busy session %s (owner pid %s, receipt %s)",
        body.request_id,
        session_id,
        getattr(owner, "pid", "?"),
        SPOOL_RECEIPT_LIVE,
    )
    return {
        "status": "queued",
        "command_id": body.request_id,
        "duplicate": False,
        "detail": SPOOL_RECEIPT_LIVE,
    }


def peer_session_ambiguity(error: PeerSessionAmbiguous) -> HTTPException:
    return HTTPException(
        409,
        _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
        | {"candidates": error.candidate_payload()},
    )


@asynccontextmanager
async def errors(request: Request, copy: StoreRefusalCopy | None = None) -> AsyncIterator[None]:
    """The control plane's shared failure ladder.

    ``request`` is taken rather than reached for, the way ``host(request)`` and
    ``receipts(request)`` beside it are: two arms below must name the route they
    failed on and the volume the store lives on, and a ladder shared by six
    route modules cannot invent either.

    ``copy`` is the calling ROUTE's sentence composer for a classified store
    failure, and it is optional because almost every route here carries a message
    and can let the classifier speak for it. The routes that cannot pass their
    own: the two receipt routes (``POST /v1/desktop/sessions/{session_id}/seen``
    and ``POST /v1/desktop/attention/seen``) clear read receipts, so the send
    path's nouns are false about them (QA round 2, Q1; review round 4, M1, for
    passing it to one and not the other -- see :func:`receipts_refusal`).
    """
    try:
        yield
    except DaemonRetiring as error:
        # The daemon has announced its retirement and refuses to start work it
        # would not finish. 503, not 500: the process is alive and deliberately
        # not admitting, so the client's move is to rediscover the successor
        # through the record (design §7) — a message and a code it can key on,
        # never a traceback.
        raise HTTPException(
            503, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
        ) from None
    except OperatorAuthorityRequired as error:
        # THE REFUSAL IS THE ANSWER (agent review round 1 R1-2 = design D1 = UX
        # U4 = QA Q1). This one arrived as a bare ``RuntimeError`` and fell
        # through to the 503 below, so the desktop client was told the runtime
        # was UNREACHABLE and asked to reconcile — a different problem, with a
        # remedy that cannot work — while every other route (the phone relay's
        # 422) carried the copy that names the real remedies. 422, not 503: the
        # runtime answered, promptly and deliberately, and the request is the
        # thing that has to change.
        #
        # ``code`` rides along so a client can key on the category rather than
        # on the sentence, exactly as the ladder's other arms do.
        raise HTTPException(
            422, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
        ) from None
    except SubagentChildUnavailable as error:
        # The child read route's containment refusal (design § 9.1). Not folded
        # into the generic 404 below because the code is part of the contract:
        # the reader distinguishes nothing from it, but it is retryable, and a
        # client that cannot see WHY would have to guess whether to re-probe.
        raise HTTPException(
            404, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
        ) from None
    except PeerSessionAmbiguous as error:
        # The pool refused before attaching to any owner; this is neither a
        # missing session nor a transport failure to retry on another device.
        raise peer_session_ambiguity(error) from None
    except PeerSessionOwnerChanged as error:
        # The catalogue resolved a new placement, not simultaneous holders.
        raise HTTPException(
            409, _wd.desktop_refusal(error=error.code).envelope(code=error.code)
        ) from None
    except RemoteViewDenied as error:
        # THE OWNER'S ANSWER ABOUT ACCESS, so a 403 that says whose and a declared
        # code a client can act on. Not the 409 family below: those are about
        # reaching the device, and this one answered.
        raise HTTPException(
            403, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
        ) from None
    except PeerSessionUnreachable as error:
        # A PEER HOLDS THIS CONVERSATION AND THIS DEVICE CANNOT REACH THAT DEVICE
        # (mesh slice DB2). 409 with the family's own code, which is the answer
        # this id already had while the remote viewer was unwired — the
        # conversation EXISTS and the row is on the user's screen, so 404 would be
        # a lie about their own work, and a 5xx would be a lie about the machine.
        #
        # THE SENTENCE IS THE TUI'S, CHARACTER FOR CHARACTER, because it is the
        # same sentence: ``DesktopSessions``'s refusal is built from
        # ``remote_open.unreachable_peer_sentence``, which is what the TUI's own
        # pick refuses with, so the two surfaces cannot describe one situation two
        # ways (``mesh-ui.md`` §1.3's degraded states — the finding that produced
        # the shared composer).
        raise HTTPException(
            409, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
        ) from None
    except PeerSessionUnresolved as error:
        # A PEER WAS SILENT, SO THIS DEVICE CANNOT SAY THE CONVERSATION IS NOT
        # ITS OWN — the other half of mesh slice DB2 (design note §S2). The
        # resolution read missed AND the relay reported devices that did not
        # answer, which is not evidence of absence: 404 is what the renderer
        # turns into ``missing`` ("This conversation is no longer on this
        # machine" with the composer refused), and that is a deletion claim this
        # device cannot support. 409 with its OWN code, in the same family as
        # ``session_is_remote`` above and for the same reason — the conversation
        # is not known to be gone, only unknown — but with a DIFFERENT REMEDY:
        # there is no device to name, only a link to wait for, so the sentence
        # names the devices that stayed SILENT and never pins one as the holder.
        #
        # The sentence is composed in ``remote_open`` beside the unreachable
        # one, so the two refusals cannot drift apart on different surfaces.
        raise HTTPException(
            409, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
        ) from None
    except PeerAttachmentRetryable as error:
        # 504, NEVER 503 OR 409 (remote files parity §1): the renderer reads an
        # undeclared 503 under /v1/desktop/ as the plane closing, and a 409 as
        # permanent; only the STATUS reaches it for a non-plane code, so the
        # retryable answer has to differ by status. ``pending`` means the pull is
        # still running and a retry after ``Retry-After`` joins it.
        message = (
            _wd.attachment_fetch_pending(device=error.device)
            if error.pending
            else _wd.attachment_owner_unreachable(device=error.device)
        )
        raise HTTPException(
            504,
            message.envelope(code=error.code),
            headers={"Retry-After": "2"} if error.pending else None,
        ) from None
    except PeerAttachmentOutdated as error:
        raise HTTPException(
            409,
            _wd.attachment_peer_outdated(device=error.device, peer=error.peer).envelope(
                code=error.code
            ),
        ) from None
    except PeerAttachmentUnavailable as error:
        # The bytes are on the device that holds the conversation, and this
        # device's content-addressed store is what the route reads. 409 rather
        # than 404 for the same reason as above: the image exists, and the reader
        # is told where it is instead of being told it does not. The sentence
        # carries the OWNER's reason (#3872 Q1-1); the code stays, so the
        # renderer's handling does not change.
        raise HTTPException(
            409,
            _wd.attachment_owner_refused(reason=error.reason, device=error.device).envelope(
                code=error.code
            ),
        ) from None
    except SessionStoreUnavailable as error:
        # The catalogue refused to answer, most often because the store's
        # ``sessions/`` directory could not be walked at all (descriptor
        # exhaustion, an I/O error, a permissions change).
        #
        # 503 rather than 500, because neither the code nor the operator can
        # act on it: it is transient by construction and the correct client
        # behaviour is to keep the rows it already has and retry the poll. The
        # alternative this replaces was not an error at all — the route
        # answered ``200 {"sessions": []}`` and the sidebar, which adopts that
        # answer as MEMBERSHIP, wiped its visible catalogue until the next poll
        # succeeded. An empty list is a statement about the operator's
        # conversations; this sentence is a statement about the read, which is
        # the only true one available here.
        #
        # WHICH ARM THIS SITS AMONG is the only ordering constraint, and it is
        # satisfied by sitting above the catch-alls: no arm above matches an
        # ``OSError``, and the generic arms BELOW would report a store it could
        # not walk as a missing session. It is the third arm, not the first.
        #
        # THE BODY IS AN OBJECT BECAUSE THE STATUS ALONE MISLEADS ON THE ONE
        # ROUTE THAT IS ALSO A PROBE. ``GET /v1/desktop/sessions?limit=1`` is
        # what the desktop app asks to decide whether the daemon at an address
        # is usable with its credential, and a client that reads every non-2xx
        # as "refused" turns this transient store failure into a capability 403
        # on a daemon whose credential was never in question — which its attach
        # path answers by declining the live daemon and spawning a second one
        # over it. ``code`` is what removes the guess: 401/403 mean the
        # credential was refused, any other ANSWERED status means a daemon
        # answered. Same named-condition shape as ``DaemonRetiring`` above and
        # ``MoveIndeterminate`` below, for the same reason.
        #
        # THE CODE IS INERT UNTIL A CLIENT READS IT, and that half is not in
        # this repository: the classification lands in the app (the change that
        # makes only 401/403 mean "credential refused"). Nothing here depends
        # on it — an older client ignores the object's extra structure exactly
        # as it ignored nothing before, since it read ``detail`` as a string.
        #
        # The sentence is composed HERE rather than taken from the exception:
        # a store error's own text can name the operator's home directory, the
        # rule this ladder applies to every other category (see the
        # ConnectionError arm below).
        raise HTTPException(
            503,
            _wd.conversations_unreadable().envelope(code=error.code),
        ) from None
    except TemporaryRefusal as error:
        raise HTTPException(error.status, error.envelope()) from None
    except KeyError as error:
        # AN UNRESOLVABLE LAUNCH TARGET (``desktop_profiles.UnresolvedTarget``)
        # keeps the same 404 and the same catalogued sentence, and adds which
        # team/slot/member failed as machine fields, plus a log line: a team
        # whose roster names a row that is not a role used to surface only as a
        # bare 404 that the desktop rendered as "model was not resolved", with
        # nothing anywhere naming the member. Duck-typed so this ladder does not
        # import the profile helpers at module load; the ``isinstance(dict)``
        # check keeps that duck typing honest for the type checker and refuses
        # to merge anything but a mapping into the catalogued envelope.
        wire_fields = getattr(error, "wire_fields", None)
        fields = wire_fields() if callable(wire_fields) else None
        if isinstance(fields, dict):
            logger.warning("desktop launch target refused: %s", error)
            raise HTTPException(404, {**_wd.requested_not_found().envelope(), **fields}) from None
        # A DELETED TEMPORARY CHAT answers its own 404 code on every session
        # route (snapshot, history, events, message, pin, archive, temporary),
        # so a client can say "this temporary chat was deleted" rather than
        # "not found". The tombstone is consulted only on the not-found path.
        session_id = request.path_params.get("session_id")
        if isinstance(session_id, str):
            try:
                tombstone = temporary_deleted_refusal(host(request).root, session_id)
            except Exception:  # noqa: BLE001 — the generic 404 is still true
                tombstone = None
            if tombstone is not None:
                raise HTTPException(tombstone.status, tombstone.envelope()) from None
        raise HTTPException(404, _wd.requested_not_found().envelope()) from None
    except MoveIndeterminate as error:
        # 503 with the same NAMED-CONDITION body ``DaemonRetiring`` and
        # ``SubagentChildUnavailable`` use in this ladder (review round 2, N3),
        # not the 409 refusal below, and the distinction is the whole point of
        # the class: nothing was refused and NOTHING MAY BE ROLLED BACK — the
        # retire request reached the owner and no definitive answer came back, so
        # the session may already have moved. A 409 would tell the user the move
        # failed, and they would act on a directory the owner has left. 503 is
        # the ladder's own "reconcile before retrying" shape, and ``code`` is
        # what lets a renderer key on the condition instead of matching prose.
        # The client is already built for this shape: it reads
        # ``detail.message`` when ``detail`` is an object.
        #
        # ``error.detail`` is deliberately NOT echoed — it names sockets, control
        # ports and directories — and is logged at each raise site instead, which
        # is where the cause still exists to be named: the transport raise in
        # ``AttachedSession.set_working_directory`` (where the exception is still
        # live) and the settlement refusal in ``_settle_unconfirmed_move`` (with
        # all four readbacks).
        raise HTTPException(
            503, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
        ) from None
    except DraftAlreadyMaterialised as error:
        # THE DRAFT'S ONE REFUSAL (spec §1.4), sitting ABOVE the
        # ``(ReceiptConflict, ValueError)`` arm deliberately: that arm's
        # catch-all would render this as a bare 409 ``str(error)`` and drop the
        # machine code, and the client's remedy here is its own — drop the draft
        # reference and open the conversation it already became, rather than
        # retry a create that can never succeed. 422 as the spec fixes, in the
        # same named-condition body shape the arms above use, so a renderer keys
        # on the code instead of parsing prose.
        raise HTTPException(
            422, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
        ) from None
    except (ReceiptConflict, ValueError) as error:
        from local_operator.session.errors import (
            AsideAdoptRefused,
            AsideUnanswered,
            AttachmentMissing,
            AttachmentUnavailable,
            AudioInputUnsupported,
            ChildInputRefused,
            DocumentCarriageUnsupported,
            ForkRefused,
            ProfileRegistryUnavailable,
            RemoteDocumentUnsupported,
            RuntimeRetiring,
        )
        from local_operator.session.model_admission import RuntimeUpgradeNeededError

        if isinstance(error, ForkRefused):
            # THE REFUSAL IS THE ANSWER, exactly as it is for the arms around it.
            # The fork ran on the owner, which answered promptly and
            # deliberately, so nothing is broken and nothing needs reconnecting:
            # the conversation's own state is what refused the cut. Unclassified
            # this arrived as the owner's plain ``RuntimeError``, which the
            # ``(RuntimeError, asyncio.TimeoutError)`` arm far below can only read
            # as an unreachable owner and answer 503 ``runtime_unreachable``
            # ("reconnect and reconcile") — a remedy that cannot help and a
            # sentence that never rendered (measured on PR #1917, for the new cut
            # refusals and for the pre-existing compaction one alike).
            #
            # 409, not 422, and the distinction is the ladder's own. 422 is this
            # route family's "the BODY is the thing that has to change": the
            # malformed boundaries (an ``at_entry`` with no target, a cut id on
            # ``next_safe``) already answer 422 from the request model, before a
            # runtime is engaged. Every arm here is instead a well-formed request
            # against a conversation whose CURRENT state cannot honour it right
            # now — the shape ``aside_unanswered``, ``session_delete_refused`` and
            # ``loop_busy`` all take, each a 409 carrying the session's own
            # sentence. That is also literally true of the causes: the cut point
            # may exist a moment later (an uncommitted echo), and the compaction
            # or the unfinished batch the other three name are transients the
            # reader retries.
            #
            # THE CONTRACT SAYS BOTH HALVES OUT LOUD (``docs/DESKTOP_API.md``,
            # the control routes' refusal/status section): a session-scoped 503
            # ``runtime_unreachable`` is the answer for an owner that could not be
            # reached and "keeps its meaning — nothing could be dialled", with the
            # vetted sentence and no retry fields. So the status is what separates
            # a refusal from an outage here, and answering 503 for a fork the owner
            # answered was never merely unhelpful copy: it said something FALSE
            # about the transport. (The 422/409 split above is this file's own
            # convention; the contract quote is the general one, not a
            # route-specific rule.)
            #
            # ``code`` is the machine contract the renderer keys on; ``reason``
            # narrows it to WHICH of the family's causes fired (one token from the
            # closed set ``ForkRefused`` enumerates, never prose) so a surface can
            # offer the right way forward instead of parsing the sentence, and
            # ``message`` carries the cause-specific sentence rebuilt on this side
            # — the same reconstruction the TUI renders, character for character.
            # An additive field beside ``code``/``message`` is the established
            # shape on this ladder (``retryable``/``retry_after_ms`` on the 503s,
            # ``cold_reason``/``attaching`` on the snapshot), and it is present
            # (empty when the owner named no cause this build knows) so the body's
            # keys never vary.
            raise HTTPException(
                409,
                _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
                | {"reason": error.reason},
            ) from None
        if isinstance(error, ChildInputRefused):
            # THE SUBAGENT COMPOSER'S REFUSALS (docs/SUBAGENT_COMPOSER.md §3.3),
            # one arm for the family: ``unknown_job``/``foreign_job`` are 404s
            # (the id names nothing of this conversation's), ``child_not_live``
            # is a 409 carrying ``resumable`` so the reader can offer "send to
            # resume", ``model_refused`` a 409 the owner decided. Above the
            # ``RuntimeError`` arm by construction (a ``ValueError``), for the
            # reason ``ForkRefused`` states: a 503 would say something false
            # about the transport. ``code`` is the contract token the renderer
            # keys on; ``message`` the sentence rebuilt on this side.
            status = 404 if error.code in ("unknown_job", "foreign_job") else 409
            raise HTTPException(
                status,
                _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
                | {"resumable": error.resumable},
            ) from None
        if isinstance(error, AsideAdoptRefused):
            # The aside adopt's typed refusal (decision D3), in ``ForkRefused``'s
            # exact body shape and for its reason: the owner answered promptly
            # that it would not write the pair (the conversation closed, or its
            # live list ends in an open tool batch), so a 503
            # ``runtime_unreachable`` would say something false about the
            # transport. Above the ``RuntimeError`` arm by construction: this is
            # a ``ValueError``. ``reason`` is the closed-set token; the adopt
            # route reads ``code`` to release its ``adopted`` latch.
            raise HTTPException(
                409,
                _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
                | {"reason": error.reason},
            ) from None
        if isinstance(
            error,
            (
                AttachmentMissing,
                AttachmentUnavailable,
                AudioInputUnsupported,
                DocumentCarriageUnsupported,
                ProfileRegistryUnavailable,
                RemoteDocumentUnsupported,
                RuntimeRetiring,
            ),
        ):
            # ``RuntimeRetiring`` IS IN THIS TUPLE FOR THE REASON THE ARM'S
            # OTHER FOUR REFUSALS ARE: the code is the contract. A retiring runtime refuses an
            # admission the client can ACT on differently from a broken one —
            # the message was provably not admitted, so the app restores its
            # echo and retries the same id instead of holding the text in the
            # composer as a draft the backend already took (design of record
            # ``docs/design-ownerless-session-attach.md`` §1.6/F5, §6 U1, which
            # read this route as carrying ``{code: "runtime_retiring", ...}``).
            # It reached the bare ``str(error)`` answer below only because it
            # was never listed here, and that answer is the one shape a renderer
            # cannot key on: the category it needs was nowhere in the body.
            #
            # ADDITIVE FOR OLDER CLIENTS, which is what makes listing it here
            # safe rather than a wire change: such a client read ``detail`` as a
            # string and read it as nothing more than that here — the sentence a
            # refusal object carries in ``message`` is character-for-character
            # the one the bare 409 carried, so the only difference it can observe
            # is an object where it expected prose, which it ignores. The same
            # claim the ``MoveIndeterminate`` arm above states for the same
            # body shape ("The client is already built for this shape: it reads
            # ``detail.message`` when ``detail`` is an object").
            raise HTTPException(
                409, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
            ) from None
        if isinstance(error, AsideUnanswered):
            # THE REFUSAL IS THE ANSWER, exactly as it is for the three arms around
            # it: the aside ran, the provider answered, and the model would not
            # answer in text. Three shapes reach this one arm, and the sentence in
            # ``session/errors.py`` is worded for all of them: a bare tool call on
            # the corrected retry (``Session.complete_aside`` spends its one retry
            # first), nothing at all on that retry, and — as
            # ``AsideEmptyAnswer``, which subclasses this so it needs no arm of its
            # own — an answer that settled with no text whatsoever, which the
            # asides route refuses rather than storing as a finished exchange. A
            # bare 500 would tell the app the BACKEND broke, and the generic
            # ``RuntimeError`` arm would tell it the runtime was UNREACHABLE, whose
            # remedy (reconcile, reconnect) cannot help; the 409 named condition
            # carries the code a renderer keys on and the sentence that says what
            # to do (ask again). A ``ValueError`` subclass precisely so it lands in
            # THIS arm rather than the arms below.
            raise HTTPException(
                409, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
            ) from None
        if isinstance(error, SupersededCompletionToken):
            # Stale, not broken: the caller's token is real but no longer current,
            # and the remedy is to re-read the conversation's attention state and
            # acknowledge the token it names. The machine code is what lets the
            # renderer take that path quietly instead of backing off as if the
            # store had refused (the `code` field of its control error).
            raise HTTPException(
                409, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
            ) from None
        if isinstance(error, SessionDeletionRefused):
            # A DELETION THE MACHINE REFUSED, and it is a 409 rather than the
            # generic ``str(error)`` arm below for the one reason that matters to
            # the client: the sentence is a REMEDY (stop the session, cancel the
            # wake, read the mail) and the code is what lets a renderer offer
            # that control instead of retrying a call that cannot succeed. The
            # conversation exists, so 404 would be a lie about the user's own
            # work, and nothing failed, so 500 would be a lie about the machine.
            raise HTTPException(
                409, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
            ) from None
        if isinstance(error, RuntimeUpgradeNeededError):
            # THE TYPED MODEL-SWITCH REFUSAL (agent review round 1, R1-1). The
            # desktop's forwarded ``/model`` slash now pays the owner-record
            # admission BEFORE it reaches the owner
            # (``AttachedSession._require_routed_model_admission``); this arm is
            # what carries that refusal to the renderer. Unlisted, the class
            # landed in the catch-all below as a bare 409 whose body has no
            # ``code`` at all (measured on the R1-1 repro), so a client could
            # only parse prose. 409, in this block's established named-condition
            # shape: the request is well-formed and the conversation's CURRENT
            # runtime is what cannot honour it — the sentence itself names the
            # remedies (a new conversation, or resuming after an idle-boundary
            # update), and a sign-in repair is exactly what must NOT be
            # suggested. A ``ValueError`` subclass precisely so it lands in THIS
            # block rather than the generic arms below, exactly as
            # ``AsideUnanswered`` is one for the same reason.
            raise HTTPException(
                409, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
            ) from None
        raise HTTPException(409, str(error)) from None
    except ReceiptStoreSafetyError:
        raise HTTPException(
            409, {"code": "computer_session_receipt_unsafe", "retryable": False}
        ) from None
    except ReceiptStoreIdentityError:
        raise HTTPException(
            409, {"code": "computer_session_indeterminate", "retryable": False}
        ) from None
    except sqlite3.Error as error:
        # THREE CONDITIONS, THREE ANSWERS, and the split is the point: this arm
        # used to answer all of them (contention, a full disk, an unopenable
        # store, a corrupt one) with the CONTENTION sentence, raised ``from
        # None`` and logged nowhere. On a full volume that told the operator a
        # read state was momentarily busy and would heal itself, over the one
        # condition no amount of retrying clears -- and the client's hint is
        # exactly "send it again". ``session/store_failures`` owns the
        # classification and the copy; ``_store_refusal`` owns the log record.
        #
        # The text is still NOT echoed for the reason the ConnectionError arm
        # below refuses to echo: a store error can name file paths. ``copy`` is
        # the calling route's own sentence where it has one -- a receipt clear is
        # not a message send, and saying so is the route's job rather than the
        # classifier's (QA round 2, Q1).
        raise _store_refusal(
            request, sqlite_store_failure(error, store_root(request)), error, copy
        ) from None
    except RuntimeUnresponsiveError:
        # BEFORE the generic ConnectionError arm (it subclasses it). The runtime
        # is alive and this host reached it; it did not answer inside the desktop
        # control envelope. Answered fast and typed so the renderer can retry
        # instead of reporting a lost session at its 20 s deadline.
        raise _runtime_busy_refusal() from None
    except ProjectionRefusal as error:
        # THE MESH'S OWN REFUSAL, which carries a machine ``code`` AND the sentence
        # the device that refused composed (``network.projection``). Unmapped it was
        # a 500 with no sentence at all -- measured on this slice's own rig with a
        # peer whose runtime would not start: the user's send answered "Internal
        # Server Error" and nothing else.
        #
        # 503 RATHER THAN 409, because every code it carries is a RETRY condition
        # (``session.relay_unavailable``: no answer came back inside the engage
        # bound, so a first send to a cold session is worth sending again;
        # ``session.peer_unreachable``: this device's relay had no link to the
        # peer, or asked and heard no answer (PR #4956);
        # ``session.peer_refused``: the peer would not start the session). The 409
        # ``session_is_remote`` above is the UNOPENABLE case, where retrying changes
        # nothing; a link that is down is the opposite of that.
        #
        # THE SENTENCE TRAVELS VERBATIM, the rule the rest of this ladder follows:
        # the party that can see which guard fired is the only one that can say what
        # to do about it, and re-deriving words here is how two surfaces come to
        # disagree about one machine's state.
        raise HTTPException(
            503, _wd.desktop_refusal(error=error.sentence).envelope(code=error.code)
        ) from None
    except ConnectionError as error:
        if getattr(error, "owner_alive", False):
            # THE OWNER IS ALIVE AND SIMPLY DID NOT ANSWER THIS REQUEST IN TIME.
            # ``OwnerAckTimeout`` carries the ``owner_alive`` mark for exactly this
            # check. The generic arm below would call that ``runtime_unreachable``
            # and hand the renderer a reconnect-and-reconcile remedy for a socket
            # that is up and a runtime that is mid-turn — the refusal the design
            # says must carry its disposition
            # (``docs/design-ownerless-session-attach.md`` D6/D8). Same refusal as
            # the ``RuntimeUnresponsiveError`` arm above, because it is the same
            # fact and calls for the same client behaviour: the request was not
            # served, and resending the SAME request is safe — an admission is
            # at-most-once per request id (the receipt journal), and an answer gate
            # re-issues under its own idempotent settle.
            #
            # ``owner_alive`` rather than ``runtime_alive`` deliberately: the
            # latter is the name the TUI duck-checks for a SYNC EXPIRY, and a lost
            # ACK is not that (agent review round 1, MINOR-2).
            raise _runtime_busy_refusal() from None
        # A cold session that cannot start a runtime reports WHY -- but only when
        # the reason arrives as an `ActionableConnectionError`, whose TYPE is
        # what certifies the message as one of the vetted configuration
        # sentences (`launch._ACTIONABLE_STARTUP_REASONS`).
        #
        # Vettedness is deliberately NOT inferred from the text. Echoing every
        # ConnectionError leaked `owner socket unreachable: [Errno 61] Connect
        # call failed ('127.0.0.1', 54321)` and `owner moved to another
        # conversation (<session id>)` straight to the renderer: `attach_client`
        # raises bare ConnectionErrors carrying socket errors, internal control
        # ports and other sessions' ids. Those keep the generic sentence.
        detail = str(error).strip() if getattr(error, "actionable", False) else ""
        # A CODE, NOT ONLY A SENTENCE (design D8). The status says "this backend
        # could not complete the request", which the renderer cannot tell from a
        # server-wide outage — that conflation is what painted "the Local Operator
        # server is not running" over one conversation. ``code`` is the machine
        # contract the renderer branches on; ``message`` keeps the same vetted
        # sentence it has always carried, because the shipped app matches that
        # prefix for its MCP row and the two repositories must never have to move
        # in step for copy to keep rendering.
        raise HTTPException(
            503,
            _wd.desktop_refusal(
                error=detail or _wd.runtime_unreachable().envelope()["text"]
            ).envelope(code=RUNTIME_UNREACHABLE),
        ) from None
    except (RuntimeError, asyncio.TimeoutError):
        raise HTTPException(
            503, _wd.runtime_unreachable().envelope(code=RUNTIME_UNREACHABLE)
        ) from None
    except OSError as error:
        # THE LAST ARM, and only for the disk. Placed here rather than beside the
        # sqlite arm because ``ConnectionError`` -- caught above, with its own
        # vetted copy -- is an ``OSError``, and because
        # ``SessionStoreUnavailable`` (the third arm, an ``OSError`` subclass
        # whose sentence is about a store that could not be WALKED) must keep
        # winning for its own condition.
        #
        # Everything this ladder cannot classify is RE-RAISED untouched: it sits
        # under every desktop control-plane route, and answering for arbitrary
        # ``OSError``s would swallow the failures whose own routes have better
        # words for them -- ``move_session`` answers a bad target (an unmounted
        # volume, a symlink loop: ENOENT/ELOOP/ENOTDIR) with a 409 naming the
        # path, and that clause returns ``None`` for exactly those, so the
        # ladder must let them past rather than answer in its own voice.
        #
        # What it does answer is ENOSPC. The non-sqlite writes on the send path
        # (the transcript append, the attachment store) raise this rather than a
        # sqlite error, and a message that could not be persisted is the same
        # condition to the user as a store that could not be written.
        failure = store_failure(error, store_root(request))
        if failure is None:
            raise
        raise _store_refusal(request, failure, error) from None


def _requested_scope(scope_kind: str, scope_name: str) -> CatalogueScope | None:
    """The scope a request asked for, or ``None`` for the head listing.

    REFUSES BY NAME, which is why the query parameters are declared as plain
    strings and bounded here rather than left to ``Query(max_length=...)``: this
    codebase's rule for bad input on this route is that the answer names the
    offending field, and a framework-shaped validation error names a location
    instead. A HALF-SCOPE IS A CLIENT BUG, not an empty listing: a client that
    sent ``scope_kind`` and no name has concatenated a URL, and answering it with
    the whole catalogue would draw every team's rows under one team.

    An EMPTY STRING IS ABSENCE, not a scope named "". ``?scope_kind=&scope_name=``
    is what a client sends for "no scope", and a session's stored binding can
    never be empty (``write_session_attachment`` strips, and an empty name is how
    the file records "unattached"), so treating it as a refusal would refuse the
    ordinary case.

    Names are STRIPPED, matching the writer: ``write_session_attachment`` stores
    stripped values, so a trailing space in a query would otherwise look up a
    group that cannot exist and answer an empty page.
    """
    kind = scope_kind.strip()
    name = scope_name.strip()
    if kind and not name:
        raise HTTPException(
            422,
            _wd.scope_name_required().envelope(code="scope_name_required"),
        )
    if name and not kind:
        raise HTTPException(
            422,
            _wd.scope_kind_required().envelope(code="scope_kind_required"),
        )
    if not kind:
        return None
    if kind not in SCOPE_KINDS:
        raise HTTPException(
            422,
            _wd.scope_kind_unknown(kinds=", ".join(SCOPE_KINDS)).envelope(
                code="scope_kind_unknown"
            ),
        )
    if len(name) > SCOPE_NAME_MAX_LENGTH:
        raise HTTPException(
            422,
            _wd.scope_name_too_long(max_length=str(SCOPE_NAME_MAX_LENGTH)).envelope(
                code="scope_name_too_long"
            ),
        )
    return CatalogueScope(kind, name)


def _requested_sort(sort: str) -> str:
    """The order a request asked for, or ``""`` for the rank order.

    REFUSES BY NAME, the same rule :func:`_requested_scope` states: a client
    that sent an order this build does not know gets an answer naming the field
    and the accepted values. That answer is load-bearing here rather than
    courteous -- the framework IGNORES a query parameter a handler does not
    declare, so an unknown ``sort`` answered silently would be served the rank
    order the client did not ask for, and the caller could not tell a working
    new feature from an old backend.

    An EMPTY STRING IS ABSENCE, matching the scope parameters' own rule: ``""``
    is what a client sends for "the default order", and it is exactly the
    answer every pre-existing caller gets.
    """
    value = sort.strip()
    if value and value not in CATALOGUE_SORTS:
        raise HTTPException(
            422,
            _wd.sort_unknown(sorts=", ".join(CATALOGUE_SORTS)).envelope(code="sort_unknown"),
        )
    return value


async def _delegated_cleanup_notice(request: Request) -> dict[str, Any] | None:
    """The one-time "delegated sessions were cleaned up" notice as a READ-ONLY peek.

    A read must never consume it: this route is polled, and the app's own
    main-process reads (the attach probe, the auth probe, the serving-state
    reads) are among the pollers — consuming on read let them eat the notice
    before the renderer could render it, permanently, since it is once per
    store. It rides every listed read until the renderer acknowledges it
    through ``POST /v1/desktop/delegated-cleanup-notice/ack``; the TUI keeps
    its consume-on-show read. Read on a worker thread (a few-hundred-byte file,
    but this route is polled). Never raises into the listing it rides on.
    """
    try:
        from local_operator.session.delegated_retention import (
            notice_wire,
            peek_unannounced_delegated_notice,
        )
        from local_operator.session.retention import SESSIONS_DIRNAME

        root = pathlib.Path(request.app.state.config_manager.config_dir)
        # Don't queue the last step of a ready page behind unrelated default
        # executor work. This is the same interactive read as the page itself.
        payload = await run_interactive(
            request.app, peek_unannounced_delegated_notice, root / SESSIONS_DIRNAME
        )
        return None if payload is None else notice_wire(payload)
    except Exception:  # noqa: BLE001 — a notice never fails the sidebar
        logger.debug("delegated cleanup notice unavailable", exc_info=True)
        return None


@router.post(
    "/v1/desktop/delegated-cleanup-notice/ack", response_model=CRUDResponse[dict[str, Any]]
)
async def ack_delegated_cleanup_notice(request: Request):
    """Acknowledge the one-time delegated-cleanup notice, so it is never served again.

    The write half of the pair whose read half rides ``GET /v1/desktop/sessions``
    (which only PEEKS: every list read — the app's own attach and auth probes
    among them — must not consume a once-per-store notice). The renderer calls
    this after it has shown the band. Idempotent: acknowledging twice, an
    already-acknowledged record, or no record at all all answer
    ``{"acknowledged": true}`` — the state the caller asked for, the sibling
    pin/archive convention; a client that needs the store's own answer re-reads
    the listing, where the notice is simply gone. A store this process cannot
    write logs and the notice repeats rather than erroring.
    """
    from local_operator.session.delegated_retention import acknowledge_delegated_notice
    from local_operator.session.retention import SESSIONS_DIRNAME

    root = pathlib.Path(request.app.state.config_manager.config_dir)
    async with errors(request):
        await run_interactive(request, acknowledge_delegated_notice, root / SESSIONS_DIRNAME)
    return reply({"acknowledged": True})


@router.post("/v1/desktop/browser/owner-status", response_model=CRUDResponse[BrowserOwnerStatus])
async def browser_owner_status(request: Request, body: BrowserOwnerQuery):
    """Read generation-fenced owner evidence, independently of the sidebar roster."""
    return reply(
        await run_interactive(
            request, read_browser_owner_status, store_root(request), body.session_ids
        )
    )


_SESSION_PAGE_LIMIT = 500
_WorkspaceRestID = Annotated[str, Field(pattern=BULK_RECEIPT_SESSION_ID_PATTERN)]


@functools.lru_cache(maxsize=1)
def _session_list_crud_adapter() -> Any:
    from pydantic import TypeAdapter

    return TypeAdapter(CRUDResponse[SessionList])


@functools.lru_cache(maxsize=1)
def _snapshot_crud_adapter() -> Any:
    from pydantic import TypeAdapter

    return TypeAdapter(CRUDResponse[SessionSnapshot])


@functools.lru_cache(maxsize=1)
def _history_crud_adapter() -> Any:
    from pydantic import TypeAdapter

    return TypeAdapter(CRUDResponse[HistoryPage])


#: The placeholder row used to splice batched ``entries`` into a model dump.
#: A value no transcript row carries; the splice falls back to one whole dump
#: unless the serialized placeholder occurs exactly once in the skeleton.
_ENTRY_BATCH_SENTINEL: Final = "__lop-batched-entries-7d3f1a__"


@functools.lru_cache(maxsize=8)
def _entry_list_adapter(entry_type: Any) -> Any:
    """``TypeAdapter(list[entry_type])``, built once per row model class."""
    from pydantic import TypeAdapter

    # ``entry_type`` is a runtime class, not a type expression the checker can
    # subscript: cast the builtin to Any before subscripting it here.
    return TypeAdapter(cast(Any, list)[entry_type])


def _batched_crud_json(adapter: Any, validated: Any) -> Iterator[bytes] | None:
    """The model's UTF-8 JSON in GIL-yielding pieces, or ``None`` for one dump.

    The one list that grows with a conversation is ``HistoryPage.entries``.
    Serialising the whole page through Pydantic's Rust encoder holds the GIL
    for the entire multi-MB document; here the page is dumped with a single
    placeholder row in that list, and the placeholder is replaced by the rows
    serialised in ~``BATCH_BYTES`` batches through the same element schema, so
    a waiting thread gets the GIL between batches. Bytes are identical to one
    ``adapter.dump_json(validated)`` (pinned by parity test).
    """
    from pydantic import BaseModel

    from local_operator.session.batched_json import BATCH_BYTES

    page = getattr(validated, "result", None)
    if not isinstance(page, BaseModel) or not isinstance(validated, BaseModel):
        return None
    entries = getattr(page, "entries", None)
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], BaseModel):
        return None
    entry_type = type(entries[0])
    if any(type(entry) is not entry_type for entry in entries):
        return None
    sentinel_entry = entries[0].model_copy(update={"id": _ENTRY_BATCH_SENTINEL})
    skeleton = adapter.dump_json(
        validated.model_copy(
            update={"result": page.model_copy(update={"entries": [sentinel_entry]})}
        )
    )
    sentinel_bytes = _entry_list_adapter(entry_type).dump_json([sentinel_entry])[1:-1]
    at = skeleton.find(sentinel_bytes)
    if at < 0 or skeleton.find(sentinel_bytes, at + 1) >= 0:
        return None

    def pieces() -> Iterator[bytes]:
        yield skeleton[:at]
        iterator = iter(entries)
        count = 1
        first = True
        while batch := list(islice(iterator, count)):
            text = _entry_list_adapter(entry_type).dump_json(batch)[1:-1]
            yield (b"" if first else b",") + text
            first = False
            count = max(1, min(count * 8, count * BATCH_BYTES // max(1, len(text))))
        yield skeleton[at + len(sentinel_bytes) :]

    return pieces()


def _encode_crud_json(adapter: Any, result: Any) -> bytes:
    """Validate and JSON-encode ``CRUDResponse[...]`` off the event loop.

    Returning ``Response(content=..., media_type="application/json")`` keeps
    each route's ``response_model=CRUDResponse[...]`` OpenAPI contract intact
    while bypassing FastAPI's synchronous MainThread ``serialize_response`` /
    ``json.dumps`` on multi-MB session list, snapshot, and history payloads.
    Uses Pydantic's compiled Rust serializer directly to UTF-8 bytes so the
    wire output (including ``exclude_if``, validators, and defaults) is
    byte-for-byte identical to FastAPI's default path. A history page's
    ``entries`` are serialised in GIL-releasing batches (``_batched_crud_json``)
    with the same output bytes.
    """
    from fastapi.exceptions import ResponseValidationError
    from pydantic import ValidationError

    envelope = {
        "status": 200,
        "message": "Desktop session result.",
        "result": result,
    }
    try:
        validated = adapter.validate_python(envelope)
    except ValidationError as exc:
        raise ResponseValidationError(errors=exc.errors(), body=envelope) from exc
    pieces = _batched_crud_json(adapter, validated)
    if pieces is None:
        return cast(bytes, adapter.dump_json(validated))
    return b"".join(pieces)


@router.get("/v1/desktop/sessions", response_model=CRUDResponse[SessionList])
async def list_sessions(
    request: Request,
    limit: int = Query(default=100, ge=1, le=_SESSION_PAGE_LIMIT),
    include_archived: bool = Query(default=False),
    # Temporary chats (``features.temporary_chats``): off by default, so an
    # older client never sees one; the UI asks and partitions them into its
    # ``Temporary · N`` group. Search deliberately has no such parameter.
    include_temporary: bool = Query(default=False),
    include_peers: bool = Query(default=False),
    # THE SCOPED, PAGED PARAMETERS, all optional and all defaulted so that a
    # request which sends none of them is answered exactly as it was before this
    # existed. Declared as strings rather than as ``Literal``/``max_length``
    # because the refusals are answered BY NAME by ``_requested_scope`` and by
    # ``decode_cursor``'s tolerance, not by the framework's validation shape.
    scope_kind: str = Query(default=""),
    scope_name: str = Query(default=""),
    cursor: str = Query(default=""),
    # THE ORDER THE PAGE IS READ IN. Absent means the rank order -- byte for
    # byte the answer that existed before this parameter -- and "activity" is
    # the desktop sidebar's own head order (running rows first, then
    # everything else -- unread and attached rows included -- newest-
    # activity-first; ``CatalogEntry.activity_key`` says why unread rows
    # no longer lead, local-operator-ui#2069 Q3), which is what keeps a
    # reader's recent conversations inside the first page on a store whose
    # cold population a wake band would otherwise fill. Declared as a plain
    # string and refused BY NAME below (``_requested_sort``), the same rule
    # ``_requested_scope`` states: an unknown value must be told, not silently
    # answered with a different ordering.
    sort: str = Query(default=""),
    # THE CENSUS IS OPT-IN, and its POPULATION is fixed: visible sessions that are
    # NOT ARCHIVED (``ScopeCounts``' own docstring carries the reasoning -- every
    # default list in the app hides archived rows, and a badge inflated by rows
    # the panel cannot draw is the defect this route's change answers). This
    # request's ``include_archived`` still governs which ROWS come back; a client
    # that asks for archived rows gets them and the counts do not move.
    with_counts: bool = Query(default=False),
    # Only names a subset of the already authorized local page, never expands
    # membership or starts a feed. Share the page's existing cardinality bound.
    workspace_rest_id: list[_WorkspaceRestID] = Query(default=[], max_length=_SESSION_PAGE_LIMIT),
    include_cloud: bool = Query(default=True),
):
    # REFUSED BEFORE THE STORE IS TOUCHED, so a malformed scope costs no scan and
    # cannot be answered by anything the store says.
    scope = _requested_scope(scope_kind, scope_name)
    requested_sort = _requested_sort(sort)
    # Wrapped like its neighbours: the list gained a receipt-store read, and an
    # unmapped failure there answered the app's primary navigation surface with
    # a bare 500. The decoration is already omitted per row inside `list()`;
    # this ladder covers anything else the pool can raise — including the store
    # it could not walk, which is now a typed 503 rather than an empty 200.
    async with errors(request):
        # THE STATUS STAMPS, read WITHOUT constructing the feed. `getattr`
        # rather than `feed(request)` is deliberate: `feed()` BUILDS the
        # singleton (and the poller that comes with it), so calling it here
        # would make every list request start a feed on a backend the desktop
        # app has not opened — and would make the app's first list the reason a
        # machine-wide poller exists. A backend that never opened the feed has
        # no counters, and the rows are simply unstamped, which is the same
        # contract an older backend's rows carry.
        engine = getattr(request.app.state, "desktop_feed", None)
        stamps = engine.status_stamps() if engine is not None else None
        pool = host(request)
        page = await pool.list(
            limit,
            status_stamps=stamps,
            workspace_rest_ids=frozenset(workspace_rest_id),
            workspace_rest_epoch=(
                engine.epoch
                if workspace_rest_id and engine is not None and engine.subscribers
                else None
            ),
            include_archived=include_archived,
            include_temporary=include_temporary,
            include_peers=include_peers,
            scope=scope,
            cursor=cursor or None,
            with_counts=with_counts,
            sort=requested_sort,
        )
        # Release speculative startup work once the initial local page has
        # finished its disk reads. A scoped refresh isn't the sidebar head.
        sidebar = getattr(request.app.state, "boot_sidebar_ready", None)
        if sidebar is not None and scope is None and not cursor:
            sidebar.set()
        # THE PAGE, THEN THE PINNED CONVERSATIONS IT DID NOT CARRY, as ONE list.
        # DECIDED, not left open: concatenated on the wire rather than published
        # as a second field, because of what the client does with this array — it
        # REPLACES the rows it is holding with it. A pinned row parked in a
        # sibling field would be a row the client does not hold until it learns
        # about that field, and a client that missed it renders nothing for the
        # pin, which is the exact gap the extra exists to close. A second field
        # would also mean every consumer learns a second merge path for rows it
        # must render identically, while `pinned` already distinguishes them.
        #
        # WHAT THAT COSTS, stated so the next reader does not assume the old
        # invariant: ``len(sessions)`` MAY EXCEED ``limit``. ``limit`` and
        # ``truncated`` continue to describe the PAGE ONLY — the extras are not
        # page rows and do not make the page bigger.
        #
        # ORDER: the page first, then the extras, which is the catalogue's own
        # ranking continued below the page — the same order the page's rows
        # arrive in, and the same order the TUI's ``★ Pinned`` section draws. It
        # is deliberately NOT pin recency: the store holds that (newest pin
        # first) and it is one of the few orderings the two surfaces could
        # disagree about, so ordering the extras by it would put a second
        # ordering authority inside one section and make the app's Pinned list
        # read as catalogue order followed by pin order.
        sessions = page.rows + page.off_page + page.remote
        # The sources that could not be read for THIS page. Lifted from the rows
        # rather than plumbed beside them: every row of a poll carries the same
        # verdict (one registry scan answers for the whole listing), so the
        # listing-level statement is derivable, and a second channel through
        # `list()` would be one more thing a caller can forget to pass. Sorted
        # so the set is stable across polls, and computed over what is actually
        # sent — a row the page does not carry AND this answer does not send says
        # nothing about it. (The extras below ARE sent, so they are included.)
        #
        # The stamps and this marker are INDEPENDENT facts about the same rows
        # and neither may displace the other: a stamp answers "is this row newer
        # than the frame you already applied" for a session the feed publishes,
        # the marker answers "was every read behind this row the one that
        # produced it" — a listing can be fully stamped and still be degraded.
        degraded = sorted({source for row in sessions for source in row.get("degraded") or ()})
        local_count = len(sessions)
        listing_login = None
        if include_cloud:
            # Bound cloud login/cache checks like search_sessions: a slow keyring
            # lock or multi-page upstream fetch must never hold local sidebar rows.
            try:
                listing_login = await asyncio.wait_for(
                    asyncio.to_thread(_has_radient_login), timeout=2.0
                )
            except Exception:  # noqa: BLE001 — cloud merge is best-effort beside local rows
                listing_login = None
            _cs: list[Any] = []
            _cdeg = False
            if listing_login:
                try:
                    _cs, _cdeg = await asyncio.wait_for(
                        asyncio.to_thread(_cloud_cache().list_sync), timeout=3.0
                    )
                except Exception:  # noqa: BLE001 — degrade to local rows on timeout/failure
                    _cs, _cdeg = [], True
            from local_operator.server.utils.cloud_facade import (
                cloud_summary_to_desktop_row,
            )

            _existing = {
                (r.get("id") if isinstance(r, dict) else getattr(r, "id", None)) for r in sessions
            }
            for _s in _cs:
                _cd = cloud_summary_to_desktop_row(_s)
                if _cd["id"] not in _existing:
                    sessions.append(_cd)
                    _existing.add(_cd["id"])
            if _cdeg and "cloud_listing" not in degraded:
                degraded = [*degraded, "cloud_listing"]
        list_result = {
            "sessions": sessions,
            "truncated": page.truncated,
            "limit": limit,
            "degraded": degraded,
            # THE FOUR PAGING FIELDS, always present and defaulted (see
            # ``SessionList``): the position to resume this scope from, whether
            # the cursor the client sent could be used, an echo of the scope
            # this page answers, and the census when it was asked for.
            #
            # ``scope`` is echoed from the REQUEST rather than read off the
            # answer's rows, because a page may land after the operator
            # collapsed the group that asked for it: the client must be able to
            # attribute an answer to the request that produced it without
            # relying on the ordering of its own promises.
            "next_cursor": page.next_cursor,
            "cursor_missing": page.cursor_missing,
            "scope": None if scope is None else {"kind": scope.kind, "name": scope.name},
            "counts": page.counts,
            "delegated_cleanup_notice": await _delegated_cleanup_notice(request),
        }
    encoded = await run_interactive(
        request, _encode_crud_json, _session_list_crud_adapter(), list_result
    )
    # The cleanup read and encoding can both suspend after Cloud rows were
    # merged. Drop just that suffix on logout, preserving the complete local page.
    if len(sessions) > local_count and listing_login != await asyncio.to_thread(_has_radient_login):
        sessions = sessions[:local_count]
        list_result["sessions"] = sessions
        encoded = await run_interactive(
            request, _encode_crud_json, _session_list_crud_adapter(), list_result
        )
    # THE WARM HEAD IS THE SIDEBAR'S OWN HEAD ORDER, NOT WHOEVER ASKED.
    # ``sort=activity`` is the sidebar's head order and the same order the boot
    # head is derived in (``listed_facade_head_ids``). A listing read in
    # another order is a DIFFERENT list: the phone's rank-ordered
    # ``limit=200&include_peers`` catalogue poll used to schedule its own head
    # here, and two orders fighting over one bounded warm LRU ping-ponged the
    # same ids for minutes (measured live from the serve log: ``decision=evict
    # reason=cap`` every 10-30 s, the phone's poll warming one of its rows by
    # evicting the desktop's, the desktop's poll evicting it right back, each
    # warm 2-12 s of shared-pool CPU under load). Only the sidebar order
    # schedules.
    if scope is None and not cursor and requested_sort == CATALOGUE_SORT_ACTIVITY:
        # AHEAD-OF-TIME FACADE PREWARM (F3): the sidebar head is the likeliest
        # next click, so the pool builds the top rows' cold facades in the
        # background after this response is on its way (bounded LRU, settled
        # delay — see DesktopSessions.schedule_facade_prewarm). Local rows
        # only: a peer conversation's facade is a different, network-bound
        # seam. Best-effort and non-blocking: a scheduler failure or a test
        # double without the method changes nothing about the listing.
        local_rows = [
            row
            for row in sessions
            if isinstance(row, dict)
            and isinstance(row.get("id"), str)
            and row.get("locality") not in ("remote", "cloud")
            and not row.get("archived")
            and not row.get("temporary")
        ]
        # PINNED FIRST: a pin is the one row the user chose rather than the
        # recency ranking produced (the sidebar draws pins apart from the head,
        # and off-page pins ride at the END of the concatenated array), so a
        # pinned conversation the user keeps clicking must not be crowded out
        # of the bounded prewarm head by running/unread rows ranked above it.
        candidates = [row["id"] for row in local_rows if row.get("pinned")] + [
            row["id"] for row in local_rows if not row.get("pinned")
        ]
        # Only a surface with an ATTACHED subscriber warms from a listing (the
        # feed singleton persists for the process after a connection ends, so
        # `is not None` would let a later bare API read warm and write cache
        # records): the remembered ids activate when the feed connects
        # (``GET /v1/desktop/events``). Whichever arrives first works.
        # A page shorter than the bounded head (``?limit=1`` attach probe) is
        # only a prefix: it warms its own row but never shrinks a larger
        # remembered head before the desktop feed activates it.
        complete_head = limit >= WARM_FACADE_CANDIDATE_LIMIT
        if engine is not None and bool(engine.subscribers):
            schedule_prewarm = getattr(pool, "schedule_facade_prewarm", None)
            if callable(schedule_prewarm) and candidates:
                schedule_prewarm(candidates)
            else:
                remember_listed = getattr(pool, "note_listed_sessions", None)
                if callable(remember_listed) and not candidates:
                    remember_listed(candidates, complete=complete_head)
        else:
            remember_listed = getattr(pool, "note_listed_sessions", None)
            if callable(remember_listed):
                remember_listed(candidates, complete=complete_head)
    return Response(content=encoded, media_type="application/json")


@router.get("/v1/desktop/sessions/search", response_model=CRUDResponse[SessionSearch])
async def search_sessions(
    request: Request,
    q: str = Query(default="", max_length=256),
    limit: int = Query(default=100, ge=1, le=500),
    include_archived: bool = Query(default=False),
    include_peers: bool = Query(default=False),
    include_cloud: bool = Query(default=True),
):
    """Past conversations matching ``q`` by name, id, or what was SAID in them.

    ``session_search.search_store`` ranks the whole visible store before
    applying ``limit``. It searches titles, ids, past names and conversation
    text, including related word forms, reordered terms and conservative typo
    matches. Indexed later turns supplement the opening digest as background
    indexing catches up. Results come back best-first; the coarse match tier
    and body marker explain each hit rather than defining a client-side sort.

    **Declared BEFORE ``/v1/desktop/sessions/{session_id}``** and that order is
    load-bearing: FastAPI matches routes in declaration order, so a parent route
    declared first would swallow this path and the client would get the
    snapshot of a session literally named "search" (a 404, in practice) instead
    of an answer.

    The scan and index lookup run off the event loop. ``q`` is bounded at 256
    characters because the query is projected into every digest comparison.

    ``include_archived`` defaults FALSE and the default is the contract: an
    archived conversation is not a search result, which is why the archive had
    to be threaded through the scanning layer rather than filtered here — the
    index is built from the rows the scan returned, so an archived id is never
    handed to it and cannot be reached by a body match. Raising the flag is a
    deliberate act for a surface that has already revealed them (the picker's
    reveal toggle), and every hit carries its own ``archived`` either way.
    """
    cancel = threading.Event()

    async def _watch_disconnect() -> None:
        try:
            while not cancel.is_set():
                if await request.is_disconnected():
                    cancel.set()
                    return
                await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            pass

    watcher = asyncio.create_task(_watch_disconnect())
    try:
        try:
            _rows_s = await host(request).search(
                q,
                limit,
                include_archived=include_archived,
                include_peers=include_peers,
                cancel=cancel,
            )
        except Exception as exc:
            cancel.set()
            return _search_error_response(request, exc)
        # Never start cloud login/listing once the caller cancelled or disconnected:
        # local rows are already in hand and a departed client is not served cloud
        # work. Bound each step so a slow keyring or upstream read cannot stall search.
        _merged = list(_rows_s)
        listing_login = None
        if include_cloud and q and not cancel.is_set():
            listing_login = await _search_cloud_login()
            if listing_login and not cancel.is_set():
                try:
                    _cs, _cdeg = await asyncio.wait_for(
                        _cloud_cache().alist(query=q, limit=limit),
                        timeout=3.0,
                    )
                except Exception:  # noqa: BLE001 — cloud merge degrades to local rows
                    _cs = []
                if not cancel.is_set():
                    from local_operator.server.utils.cloud_facade import (
                        cloud_summary_to_desktop_row,
                    )

                    _existing = {
                        (r.get("id") if isinstance(r, dict) else getattr(r, "id", None))
                        for r in _merged
                    }
                    for _s in _cs:
                        _cd = cloud_summary_to_desktop_row(_s)
                        _cid = _cd.get("id")
                        if _cid not in _existing:
                            _merged.append(
                                {
                                    "id": _cid,
                                    "name": _s.title or "Radient Cloud",
                                    "mtime": _cd["mtime"],
                                    "conversation_activity_at": _cd["conversation_activity_at"],
                                    "created_at": _cd["created_at"],
                                    "rank": -1,
                                    "pinned": bool(_cd.get("pinned", False)),
                                    "archived": False,
                                    "locality": "cloud",
                                    "owner_device": "",
                                    "owner_device_name": "Radient Cloud",
                                    "reachable": True,
                                }
                            )
                            _existing.add(_cid)
        _capped = _merged[:limit]
    except asyncio.CancelledError:
        # Client/connection teardown cancelled the handler: signal cooperative
        # cancellation to search_store and exit without a noisy 500 traceback.
        cancel.set()
        raise
    finally:
        cancel.set()
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher

    # A warm cache hit can outlive its login during filtering or watcher teardown.
    # Recheck the full incarnation at publication, keeping the local/peer prefix.
    if len(_capped) > len(_rows_s) and listing_login != await _search_cloud_login():
        del _capped[len(_rows_s) :]
    return reply({"sessions": _capped, "query": q, "limit": limit})


def _config_run_directory(pool: Any) -> str:
    """The working directory a CONFIGURATION RUN is created in: the config root.

    THE SERVER NAMES IT, and the alternative is the reason. The run has no file
    tools (its declaration names ``agent`` and ``team``), so this directory is
    never an input to a path a tool resolves — but it IS stored in the session's
    marker and reported in diagnostics, and a renderer that supplied it would be
    inventing a path it cannot verify exists: the "a directory the user never
    named" failure the cwd admission exists to prevent, arrived at from the other
    side. The config root is the one directory the run's own work actually
    reaches, which is what makes it the honest value for a reader who inspects the
    marker — the run itself is absent from every listing by design
    (``resume.ORIGIN_AGENT_CONFIG``), so no list is the surface this is written
    for.

    ``pool.root`` rather than ``paths.config_dir()``: the pool was built from one
    root and every registry the run edits is derived from that same one, so
    reading the global here would let a run edit one store and claim another.
    """
    return str(pool.root)


def _seed_created_peer_row(root: pathlib.Path, peer: str, reply: Mapping[str, Any]) -> None:
    """Make a just-created peer session resolvable locally, before any read.

    THE CREATE'S OWN ANSWER IS AUTHORITATIVE HERE. The id in ``reply`` names a
    conversation the peer just minted, but every other route resolves peer ids
    through ``session/peer_rows``' cached listing — refreshed on the sidebar's
    cadence — which cannot contain an id minted a moment ago. Left unseeded, the
    message the user sends to the just-created conversation is refused with
    "This conversation no longer exists, so your message wasn't sent" (the
    operator's live defect: create at 02:25:52, every resolution 404ing at
    .631-.640, resolved only by the 02:26:39 federated read). ``seed_peer_row``
    merges this row into that cache, so the very next resolution finds it with
    no wire cost.

    THIS NEVER DIALS, and that is the point rather than a detail: the row is the
    peer's own reply (its id, and its ``record`` when the reply carries one) plus
    facts read from THIS device's membership records — which is also where the
    display name comes from, through the same local resolver ``/new remote``'s
    autofill reads. ``owner_device`` is the membership's canonical DEVICE ID
    whenever the destination resolves to one: ``MESH_ID_PATTERN`` admits a plain
    name, and a name must not ride where every federated row carries an id (the
    next read would replace it, but nothing downstream should have to know two
    spellings of one device). A name this device cannot resolve is left empty
    (the ordinary unnamed-device fallback), and a reply that names no session id
    seeds nothing. Everything here is local disk reads; the caller runs it off
    the event loop (``asyncio.to_thread``), like every other disk-touching
    admission in the route.
    """
    from local_operator.network.peers import resolve_peer
    from local_operator.network.types import peer_number
    from local_operator.resume import UNTITLED_CONVERSATION, SessionRow
    from local_operator.session.peer_rows import seed_peer_row

    session_id = str(reply.get("session_id") or "")
    if not session_id:
        return
    record = reply.get("record")
    record = record if isinstance(record, Mapping) else {}
    started_raw = record.get("started")
    # THE SAME BOUNDARY RULE THE POLL READS THE CLAIM WITH (``PeerRow.from_json``
    # calls this same ``peer_number``), so the seed and the next federated poll
    # cannot disagree about one claim: a bool (an int subclass — ``float(True)``
    # is 1.0, the epoch second into 1970 the sidebar dates "56y"), a null, a
    # garbage string, a negative or an over-long number all become the no-claim
    # ``0.0``, and a real epoch — including the numeric-string spelling the peer
    # boundary documents — passes. QA round 1 on #2044: the hand-rolled
    # ``isinstance`` reading here was a second spelling of the poll's rule.
    started = peer_number(started_raw, default=0.0)
    name_raw = record.get("conversation_name")
    name = name_raw if isinstance(name_raw, str) and name_raw else UNTITLED_CONVERSATION
    matches = resolve_peer(peer, root)
    seed_peer_row(
        root,
        SessionRow(
            session_id,
            started,
            name,
            locality="remote",
            owner_device=(matches[0].device_id if matches else peer),
            owner_device_name=(matches[0].name if matches else ""),
            # The peer's ``started`` claim is the row's ordering birth, exactly as
            # the federated read stamps ``created_at`` from the same claim.
            created_at=started,
        ),
    )


def _note_hub_session_start(request: Request) -> None:
    """A conversation just began: let the hub runner check, without waiting for it.

    WHY HERE AND NOWHERE ELSE. The runner's timer already keeps the sidebar
    current, but a session start is the moment the operator is about to look at
    it, and it is a natural, already-happening event -- so it is worth asking the
    hub once. It is NOT a per-message trigger: a check costs a network pass over
    every linked item, and a conversation sends dozens of messages for every one
    opening.

    NOTHING ABOUT A CREATE MAY DEPEND ON THIS. The runner schedules the work and
    returns (``HubSyncRunner.note_session_start``), the work never raises, and
    the lookup itself is a ``getattr`` because a bare router in a test has no
    ``hub_sync`` on ``app.state`` at all. A hub that is down, a runner that was
    never started, or a scheduling error costs nothing but this call: the create
    has already succeeded and its response is built either way. That is why the
    trigger sits AFTER the receipt settled, on the success path only -- a refused
    create did not start a conversation, and a receipt replay is a retry of one
    that already did (the runner would throttle it, but firing it at all would
    misrepresent what the route just did).

    The throttle (two minutes, one check in flight) lives in the runner, not
    here: it belongs to the check, so every caller inherits it and there is one
    place to reason about.
    """

    runner = getattr(request.app.state, "hub_sync", None)
    if runner is None:
        return
    try:
        runner.note_session_start()
    except Exception:  # noqa: BLE001 - auto-update never costs a conversation
        logger.debug("hub check for a session start could not be scheduled", exc_info=True)


def create_receipt_key(request_id: str, *, shape: str | None = None) -> str:
    """Namespace receipts by the server-owned shape, never by client input."""

    return f"create:{shape + ':' if shape else ''}{request_id}"


@router.post("/v1/desktop/sessions", response_model=CRUDResponse[CreatedSession])
async def create_session(body: CreateSession, request: Request):
    """Public ordinary create; internal shapes never enter ``CreateSession``."""

    return await _create_session_impl(body, request)


async def _create_session_impl(
    body: CreateSession,
    request: Request,
    *,
    shape: str | None = None,
    receipt_identity: tuple[int, int] | None = None,
):
    """Create a conversation, with optional server-owned shape and receipt pin.

    The body's admissions run BEFORE the receipt is claimed, in the same order
    ``preview`` applies them (cwd, target, model), for two reasons. A refusal has
    to leave the store exactly as it found it — the claim is a durable write, and
    a claimed-then-refused request would otherwise answer its own retry with
    "outcome indeterminate" instead of the refusal. And the two routes are
    documented as answering the same refusals, which is only true if they also
    agree on WHICH refusal a body that is bad in two ways gets (review round 1,
    R4).

    All three are the admissions ``DesktopSessions.create`` itself applies, so a
    body that passes here passes there — and the pool runs them again rather than
    trusting this pre-flight, because that is the callable's own contract and a
    second caller must not be able to reach it unvalidated. Two of the three are
    pure reads (a ``stat`` for the directory; the catalogue and the metadata cache
    for the model, which writes nothing at all), and they run BEFORE the target's,
    which builds the registries ``create`` would build anyway — on a fresh root that
    materialises ``<config>/agents``, so it is the one admission with a filesystem
    effect (review round 2, R8; the preview route documents the same carve-out).

    A REPLAYED request runs none of them: a retry whose directory has since vanished
    must answer what the first attempt recorded, not turn a success into a refusal
    (review round 2, R7).

    No ``model`` ⇒ the body, the marker and the launch are byte-for-byte today's.
    """
    if shape is not None:
        # This keyword is callable only by server code.  In particular it is
        # not a CreateSession field and cannot be supplied by an HTTP client.
        if shape != COMPUTER_SHAPE:
            raise ValueError("unsupported internal session shape")
        if (
            body.purpose is not None
            or body.peer is not None
            or body.temporary
            or body.target is not None
            or body.draft_id is not None
        ):
            # Refuse conflicting authorities before the receipt claim or any
            # peer/admission side effect.
            raise HTTPException(
                422,
                {"code": "computer_session_shape_conflict", "retryable": False},
            )

    if body.peer and body.temporary:
        # Before any receipt or peer dial: a refusal leaves the store untouched.
        raise HTTPException(422, TemporaryRefusal("temporary_peer_unsupported").envelope())

    async def create():
        if body.peer:
            # THE PEER MINTS THE ID (``relay._op_session_create``'s rule): an id that
            # exists in two places at once is the permanent routing ambiguity the
            # mesh exists to prevent, so this device does not choose one.
            #
            # ``cwd`` IS FORWARDED, AND THE PEER CHECKS IT (QA round 1, Q9). The field
            # names a path on the PEER's disk when a peer is chosen — that is what the
            # pane's own hint says ("Must exist on <peer>") — and the peer is the only
            # device that can stat it. This route therefore does NOT admit it here (the
            # path need not exist on this machine) and does NOT drop it either: dropping
            # it was measured as a 200 for ``/nonexistent/on/this/mac`` with the
            # conversation quietly started in the peer's home directory. The peer's
            # refusal names the peer and comes back as this route's 409, the same status
            # the local admission gives an unusable directory. An EMPTY ``cwd`` still
            # means "the peer decides" and becomes the peer's home
            # (``session/remote_open`` states the same rule for a remote attach).
            assert spec is not None or body.model is None
            # Imported here rather than at module scope: the mesh package is a boot
            # cost this file must not add for every backend, and a create that names
            # no peer never needs it (``routes/auth.py``'s rule for its own imports).
            from local_operator.network.types import MeshRefusal
            from local_operator.server.utils.desktop_mesh import create_on_peer
            from local_operator.server.utils.desktop_receipts import Unclaimed

            try:
                detail = await asyncio.to_thread(
                    create_on_peer,
                    host(request).root,
                    body.peer,
                    cwd=body.cwd,
                    model=_draft_marker_model(spec) if spec is not None else None,
                    # THE PICK TRAVELS, and the peer resolves it. The relay on this
                    # side reconciles the definition first (``definitions.push_to_peer``),
                    # so this works against a peer that has never seen the profile —
                    # which is the case this route used to refuse.
                    target=body.target.model_dump() if body.target else None,
                )
            except MeshRefusal as error:
                document = {
                    "refused": True,
                    "code": error.code,
                    "message": str(error),
                }
                if error.code in _CREATE_UNCONFIRMED_CODES:
                    # THE REQUEST MAY HAVE ARRIVED: the peer stopped answering after
                    # this device sent the frame, so the session may exist on it. The
                    # claim is KEPT (returned, not raised) so a retry replays this
                    # answer instead of minting a second conversation.
                    return document
                raise Unclaimed(document) from None
            # EVERY FIELD THE CALLER NEEDS IS FORWARDED, and the reason is the class of
            # defect this feature keeps producing: a value the PEER sends that this route
            # does not put in its own reply is a value that EXISTS and silently
            # disappears at the boundary (review round 1, MAJOR 2 — the peer has answered
            # ``warming``/``admitted``/``model`` since Q4b and the desktop saw none of
            # them, so it could not tell "joining" from "ready" and had no field in
            # which to tell the truth). The fields are declared on ``CreatedSession``:
            # adding one here without adding it there drops it again.
            #
            # THE BINDING IS THE PEER'S OWN ANSWER, and that is the same rule rather than
            # an exception to it: a remote session has no LOCAL attachment, it names the
            # agent or team recorded on the session's own marker, and that marker lives on
            # the peer — so resolving the name here would be a claim about a store that
            # does not hold this session. A create that named no target gets the peer's
            # ``null`` and reports ``None`` for both.
            peer_reply = detail if isinstance(detail, dict) else {}
            # THE AGENT IS BOUND ONLY WHEN ITS INSTRUCTIONS WERE APPLIED (review
            # round 1, R2 on #2754). The peer records an agent on the session's
            # attachment, which its listing reads back, only when the identity is
            # attachable. A legacy row is named in the reply with
            # ``instructions_applied: false`` and never recorded. Mapping the
            # name anyway drew a badge that the next listing poll took away.
            peer_agent = peer_reply.get("agent") or {}
            created: dict[str, Any] = {
                "session_id": str(peer_reply.get("session_id") or ""),
                "binding": {
                    "agent": (
                        peer_agent.get("name")
                        if isinstance(peer_agent, dict) and peer_agent.get("instructions_applied")
                        else None
                    ),
                    "team": ((peer_reply.get("team") or {}) or {}).get("name"),
                },
                # AN ABSENT ``admitted`` READS AS NOT ADMITTED: the claim it carries is
                # that an owner exists for the conversation, only the peer can make it,
                # and a reply that did not say so must not be reported as ready.
                "admitted": bool(peer_reply.get("admitted")),
                "warming": bool(peer_reply.get("warming")),
                "detail": str(peer_reply.get("detail") or ""),
                # The rest of the peer's receipt, so the renderer can show what it
                # needs (whether the profile's instructions were applied, and what the
                # session is actually running on) without a second round trip.
                "identity": {
                    "agent": peer_reply.get("agent"),
                    "team": peer_reply.get("team"),
                    "model": peer_reply.get("model"),
                },
            }
            model_result = peer_reply.get("model")
            if isinstance(model_result, dict):
                created["model"] = {
                    "applied": bool(model_result.get("applied")),
                    "detail": str(model_result.get("detail") or ""),
                }
            # THE FALLBACK'S SENTENCE CROSSES HERE TOO (remote-onboarding §6 defect
            # 2): ``create_on_peer`` attaches it when an implied unattended request
            # was refused and the create fell back attended, and an undeclared key
            # would be dropped at this route's own response model — the exact loss
            # class the block above documents. Absent reads as "", which is every
            # create that did not need one, local or remote.
            created["unattended_notice"] = str(peer_reply.get("unattended_notice") or "")
            # THE CREATE'S OWN ANSWER IS AUTHORITATIVE LOCALLY, and the operator's
            # defect is why: the id minted here resolved to nothing on every other
            # route until the next federated sidebar read, so the message sent to
            # the just-created conversation was refused with "This conversation no
            # longer exists". Every route resolves peer ids through
            # ``session/peer_rows``' cached listing, and a listing read before
            # this create cannot contain its id — so this route, which HOLDS the
            # peer's reply, seeds the row it names (``_seed_created_peer_row``).
            # OFF THE LOOP: the seed reads this device's membership records — the
            # same class of disk read every other admission in this route sends
            # through a worker (``create_on_peer`` above included).
            await run_interactive(
                request, _seed_created_peer_row, host(request).root, body.peer, peer_reply
            )
            _bump_list_epoch(host(request))
            return created
        pool = host(request)
        target = body.target.model_dump() if body.target else None
        create_options: dict[str, Any] = {
            "target": target,
            "model": _draft_marker_model(spec) if spec is not None else None,
            "draft_id": body.draft_id,
            "purpose": body.purpose,
            "temporary": body.temporary,
        }
        if shape is not None:
            create_options["shape"] = shape
        session_id = await pool.create(
            # THE RUN'S DIRECTORY IS RESOLVED HERE, from the config root the run
            # edits. A config run has no file tools at all (its declaration names
            # `agent` and `team`), so its cwd is not authority — but it is still
            # STORED in the marker and shown in diagnostics, and a renderer cannot
            # be the party that names it: it would have to invent a path it cannot
            # verify exists, which is the "a directory the user never named"
            # failure this route's cwd admission exists to prevent, arrived at
            # from the other side.
            _config_run_directory(pool) if body.purpose is not None else body.cwd,
            **create_options,
        )
        return {"session_id": session_id, "binding": await pool.binding(session_id)}

    async with errors(request):
        # THE LATCH IS ASKED FIRST — before the receipt is claimed and before
        # ANY admission runs (the three body admissions below, then the draft
        # probe). ``DesktopSessions.create``'s own FIRST statement is the same
        # question, so a caller that reaches the adapter another way gets the
        # same refusal; and a refused request leaves no pending receipt row
        # behind, or the client's retry against the SUCCESSOR would meet the
        # indeterminate 409 the receipts layer reserves for a crashed attempt
        # (``desktop_receipts``).
        host(request).assert_admitting()
        pool = host(request)
        key = create_receipt_key(body.request_id, shape=shape)
        spec: ModelSpec | None = None
        # A recorded key short-circuits the admissions below: see the docstring.
        # The probe and admissions must share the claim’s interactive lane; a
        # busy default pool otherwise stalls even a recorded retry before claim.
        if not await run_interactive(
            request.app, receipts(request).recorded, key, expected_identity=receipt_identity
        ):
            # The SAME admissions ``create`` applies, in the SAME order ``preview``
            # applies them: the working directory, then the model (which writes
            # nothing), then the target (whose registry build materialises
            # ``<config>/agents``). See ``DesktopSessions.create`` /
            # ``resolve_working_directory``.
            #
            # A PEER CREATE SKIPS THE TWO ADMISSIONS THAT ARE ABOUT THIS MACHINE, and
            # THE TARGET IS NO LONGER ONE OF ITS REFUSALS. ``cwd`` names a path HERE
            # and ``target`` names a registry HERE, so neither is validated on this
            # side: the peer owns the store the session will live in, and it is the
            # only party that can say whether the name resolves. The model IS admitted
            # (its catalogue is global, so the same pick is servable on the peer and a
            # bad one still 422s here) — and the target is validated by the PEER's own
            # resolution, which refuses by name rather than falling back to its default
            # agent. Forwarding the target rather than refusing it is the whole point of
            # the definitions sync: this route used to answer 422 with "pick the target
            # after moving it home" because a name could not travel.
            if body.purpose is not None:
                # A CONFIGURATION RUN IS ADMITTED BEFORE ANYTHING ELSE, and its
                # three refusals are stated here rather than left to `create`
                # for the reason every other admission on this route is: a
                # refusal has to leave no pending receipt row behind, or the
                # client's retry meets the indeterminate 409 the journal
                # reserves for a crashed attempt.
                #
                # IT IS LOCAL-ONLY. The registries it edits are THIS device's, so
                # a peer create would either write the peer's registries from a
                # local run or write local ones from a peer's — and the mesh has
                # no story for either. Refused by CODE rather than folded into the
                # client-fields refusal below, because the two say different
                # things: this one is "not on another device", that one is "the
                # server, not you, chooses the run's shape".
                if body.peer is not None:
                    raise HTTPException(
                        422,
                        _wd.agents_config_local_only().envelope(code="agents_config_local_only"),
                    )
                # THE SERVER OWNS THE RUN'S SHAPE, so these four are refused rather
                # than ignored. Silent tolerance would let a renderer believe it had
                # chosen a model, a folder or a draft for a run that used none of
                # them — and the model it named is a PAID turn, so the belief would
                # cost money. ``cwd`` is included even though an empty one is the
                # default: the field's own contract is "name the folder", and a
                # run that names one is a caller that has not read the shape.
                supplied = [
                    field
                    for field, value in (
                        ("cwd", body.cwd),
                        ("model", body.model),
                        ("target", body.target),
                        ("draft_id", body.draft_id),
                    )
                    if value is not None and value != ""
                ]
                if supplied:
                    raise HTTPException(
                        422,
                        _wd.agents_config_client_fields(fields=", ".join(supplied)).envelope(
                            code="agents_config_client_fields"
                        ),
                    )
                # SINGLE FLIGHT, per config root. The registries are global to
                # this machine and two runs racing on one row would be
                # last-writer-wins on the file — each writing a VALID definition,
                # the second silently replacing the first (the team registry's
                # own lock protects file integrity, not intent). So a second
                # create answers 409 WITH THE ACTIVE RUN'S ID, which is what a
                # second window uses to join the run rather than start a rival.
                # The same read is how a page that mounts mid-run finds it.
                active = await run_interactive(request.app, pool.active_config_run)
                if active is not None:
                    raise HTTPException(
                        409,
                        _wd.agents_config_running().envelope(code="agents_config_running")
                        | {"session_id": active},
                    )
            elif body.peer:
                if body.model is not None:
                    spec = await run_interactive(request.app, _draft_model_spec, body.model)
            else:
                await run_interactive(request.app, resolve_working_directory, body.cwd)
                if body.model is not None:
                    # Off the loop: the catalogue it reads is a disk document, and for
                    # an unshipped model the metadata resolver may consult the provider.
                    spec = await run_interactive(request.app, _draft_model_spec, body.model)
                if body.target is not None:
                    target_row = body.target.model_dump()
                    from local_operator.agents import AgentRegistry
                    from local_operator.server.utils.desktop_profiles import (
                        validate_target,
                    )
                    from local_operator.teams import TeamRegistry

                    await run_interactive(
                        request.app,
                        # The registries are BUILT in the worker too: both constructors walk
                        # their directories, which the argument list ran on the loop.
                        lambda: validate_target(
                            AgentRegistry(pool.root),
                            TeamRegistry(pool.root),
                            target_row["kind"],
                            target_row["name"],
                        ),
                    )
                if body.draft_id is not None:
                    # The DRAFT id is an admission of its own, decided AFTER the
                    # three body admissions above and BEFORE the claim: a draft that
                    # already became a conversation must refuse its retry with the
                    # refusal — not leave a pending receipt row behind that answers
                    # "outcome indeterminate" to the client's next attempt.
                    # ``assert_draft_unmaterialised`` is read-only (it never spends
                    # the draft; that is ``create``'s job) and ``create`` re-asks it
                    # itself, after its own admissions — so the two call sites cannot
                    # disagree.
                    await run_interactive(
                        request.app, pool.assert_draft_unmaterialised, body.draft_id
                    )
        result = await receipts(request).run(
            key,
            body.model_dump(),
            create,
            expected_identity=receipt_identity,
        )
        if result.get("refused"):
            # RAISED AFTER THE JOURNAL SETTLED THE CLAIM, the wakes family's rule: a
            # recorded refusal is what a retry replays, a released one re-runs. The
            # MESSAGE IS THE PEER'S own sentence, never re-derived here — that device
            # is the only party that saw which guard or which rung fired.
            code = str(result.get("code") or "peer_refused")
            raise HTTPException(
                503 if code in _CREATE_UNCONFIRMED_CODES else 409,
                _wd.desktop_refusal(
                    error=str(result.get("message") or "that device refused")
                ).envelope(code=code),
            )
        # A replayed receipt is a retry of a create that already ran: no new
        # conversation began, so it is not a session start. Anything else that
        # reached this line created one (locally or on a peer) and gets the
        # fire-and-forget check.
        if not result.get("replayed"):
            _note_hub_session_start(request)
        return reply(result)


@router.post("/v1/desktop/sessions/preview", response_model=CRUDResponse[DraftPreviewPayload])
async def preview_session(body: DraftPreview, request: Request):
    """The readings a new-conversation pane may show, for a session that is not.

    **Declared BEFORE ``/v1/desktop/sessions/{session_id}``** for the same reason
    ``search`` is: FastAPI matches in declaration order, and although no POST
    route exists under that path today, the client would otherwise get whatever
    one a later edit adds, for a session literally named "preview".

    A deliberately session-LESS op, and every absence below is the point. There
    is no session record, nothing under ``sessions/`` (no directory, no marker, no
    runtime lease), nothing handed to the canonical store, and no receipt row — a
    pane that is only being OPENED must cost nothing durable. The alternative
    (create the record at pane open, then cold-GET it) is honest but leaves a
    visible empty row in the sidebar for every abandoned pane: ``create`` writes a
    directory plus a marker, and a marker-only directory is listed.

    ONE filesystem effect it does share with ``create``, named here rather than
    glossed as "no directory": a ``target`` is validated against
    ``AgentRegistry``, whose constructor materialises ``<config>/agents``
    (``agents.py``; ``TeamRegistry`` deliberately does not mkdir). That is the
    object the design mandates reusing — a second, non-mkdir'ing registry would be
    a second profile-resolution path, which is the defect class this PR exists to
    remove. The ``cwd`` check below runs FIRST, so a bad working directory is
    refused before any registry is built.

    The state comes from the SAME synthesis a real cold open uses
    (``session.cold_model``), so the draft's model chip cannot disagree with the
    model the first send actually gets — the UI swaps this payload for the first
    cold frame at ``finishDraft``, where a flicker is visible.

    The account-metadata step is SKIPPED, unlike a cold session: a draft has no
    context reading to divide, and a synthetic stickiness key must not move a
    real account's stickiness. So the window this pane publishes is the MODEL's
    own (``build_model_spec``'s), carried with
    ``context_metadata_resolved: False`` — it is NOT a placeholder, and it is NOT
    a promise about the first turn: a cold open may apply plan-scoped account
    metadata and a window that metadata scopes, which is exactly the read this op
    must not perform. The LADDER and the LEVEL do agree with the first turn by
    construction (see ``session.cold_model.resolve_birth_effort``); the effective
    window cannot, and nothing here claims it does.

    ``target`` is validated exactly as ``create`` validates it, so an
    unresolvable profile fails here rather than becoming a session that cannot
    start — the pane renders no strip instead of a reading for a session that
    cannot exist.
    """

    async def preview():
        pool = host(request)
        # The SAME admissions ``create`` applies, in the SAME order, so one body gets
        # one answer from either route (and 409, not a 200 describing a session that
        # could never be created). See ``DesktopSessions.create`` /
        # ``resolve_working_directory``.
        await run_interactive(request, resolve_working_directory, body.cwd)
        # The MODEL before the TARGET, as in ``create``: the model admission writes
        # nothing at all, while building the registries the target needs
        # materialises ``<config>/agents`` (review round 2, R8).
        birth_model = (
            await run_interactive(request, _preview_birth_model, pool.root, body.model)
            if body.model is not None
            else None
        )
        if body.target is not None:
            target = body.target.model_dump()
            from local_operator.agents import AgentRegistry
            from local_operator.server.utils.desktop_profiles import validate_target
            from local_operator.teams import TeamRegistry

            await run_interactive(
                request,
                # The registries are BUILT in the worker too: both constructors walk
                # their directories, which the argument list ran on the loop.
                lambda: validate_target(
                    AgentRegistry(pool.root),
                    TeamRegistry(pool.root),
                    target["kind"],
                    target["name"],
                ),
            )
        state = await synthesise_cold_state(
            config_dir=pool.root,
            session_id="",
            cwd=body.cwd,
            # The chosen selection, when there is one, is synthesised exactly as
            # the first cold frame of the session it describes will be — same
            # resolver, same metadata — so the pane's identity, its effort LADDER
            # and the LEVEL the first turn runs at are the ones the first turn
            # gets rather than the configured default's. The WINDOW is the one
            # reading that cannot agree and is not claimed to: the account-metadata
            # step above is skipped, so this pane publishes the MODEL's window with
            # ``context_metadata_resolved: False``, while a cold open may apply a
            # plan-scoped account window a draft must not read. With NO selection
            # the same synthesis answers the CONFIGURED pair, and
            # ``session.cold_model`` resolves that through the model's own metadata
            # too, so the ladder and the level are there for an unpicked draft as
            # well (review round 2's effort-reading defect).
            # Still session-less and side-effect free: this is an INPUT, and the
            # state below writes nothing (see the docstring above).
            birth_model=birth_model,
        )
        sync = FrontendSync(
            epoch=state.epoch,
            sequence=state.sequence,
            snapshot=state,
            live_cursor=state.history_cursor,
        )
        return {"frontend": sync_wire_payload(sync)}

    async with errors(request):
        return reply(await preview())


@router.post("/v1/desktop/sessions/draft", response_model=CRUDResponse[DraftReceipt])
async def draft_mint(body: DraftMint, request: Request):
    """Mint a new-chat pane's draft id, so its first send need not pay the engage.

    **Declared BESIDE ``preview`` and before the parametrised routes** for the
    same declaration-order reason: no POST route exists under
    ``/v1/desktop/sessions/{session_id}`` today, and a literal segment must not
    become the fallback a later edit's route serves for a session named "draft".

    WHAT THIS DOES — AND, JUST AS IMPORTANTLY, WHAT IT DOES NOT (spec §0.2):
    it registers an in-memory draft (id + the body's validated cwd/model/target)
    and returns the id; nothing under ``sessions/`` is written and NO RUNTIME IS
    STARTED. The pane warms through the ordinary ``sessions.warm`` op once its
    ``/events`` subscription holds the bridge — the same one lifetime an
    existing session's warm uses — so abandonment is already solved: detach
    cancels an in-flight warm, and an engaged runtime with no live lease is
    reaped by the existing residency drain. An abandoned pane therefore leaves
    the registry entry to the TTL/cap and the runtime to that drain, and the
    draft is invisible to every listing (no transcript, no marker).

    THE RECEIPT IS DELIBERATE (unlike ``preview``, which skips it): a mint is
    fired once per pane, and a retry — a StrictMode double-effect, a lost
    response — must return the SAME id. Two ids for one pane would warm two
    runtimes and leave a second registry entry nobody can ever consume. The row
    is one per new-chat pane that ever received a keystroke, the same order of
    cost as the ``create:`` row each chat already writes.

    THE REPLAY IS CONDITIONAL ON THE ID STILL OPENING (operator-reported
    regression, 2026-10-23). The id a receipt records is not durable: the draft
    registry entry expires after ``DRAFT_TTL_S``, and a draft that materialised
    can have its conversation deleted. Replaying either handed the client an id
    every door answers "Unknown session" for — its ``/events`` streams 404 and
    the pane painted the terminal missing state over a brand-new chat. So the
    journal's ``replay_guard`` asks the pool whether the recorded id is still
    servable (``session_id_servable``); when it is not, the mint RUNS AGAIN and
    supersedes the row, so this retry and every later one answer the fresh id.
    A still-registered or still-materialised id replays unchanged.

    The SAME admissions ``create`` applies, in the same order (cwd, model,
    target) and BEFORE the receipt is claimed — for the two reasons
    ``create``'s own docstring states: a refusal must leave the store exactly as
    it found it, and the pool re-runs every admission as its own contract. A
    STALE replay is the one path where they run after a row already exists (it
    is superseded, not claimed): ``mint_draft`` re-runs the cwd and target
    checks and ``mint`` resolves the model spec, so the fresh draft is admitted
    exactly as the first one was.

    A LATCHED daemon mints nothing: the refusal is ``assert_admitting``'s, asked
    first, exactly as on ``create``.
    """

    async def mint():
        # ``spec`` is assigned below, in the admission block; the declaration is
        # needed because a STALE replay (see ``replay_guard``) re-runs this
        # operation after that block was skipped for the recorded key.
        nonlocal spec
        pool = host(request)
        target = body.target.model_dump() if body.target else None
        if spec is None and body.model is not None:
            # RESOLVED HERE TOO, not only in the admission block: that block is
            # skipped for a recorded key, and a stale record still mints. Same
            # resolver and same refusals as the first mint, so the fresh draft is
            # born on the model the body named rather than the configured default.
            # ``mint_draft`` re-runs the pool's own admissions (cwd, target) for
            # every mint, which is what makes the stale path's re-admission
            # complete without this route asking twice on the first path.
            spec = await run_interactive(request.app, _draft_model_spec, body.model)
        draft_id = await pool.mint_draft(
            body.cwd,
            target=target,
            # The NORMALISED spec, not the raw body: it is the exact value a
            # later create persists into the marker and the engage is born on.
            model=spec,
        )
        return {"draft_id": draft_id}

    async with errors(request):
        # REFUSED BEFORE ANYTHING IS ADMITTED OR CLAIMED, as on ``create``.
        host(request).assert_admitting()
        pool = host(request)
        key = "draft:" + body.request_id
        spec: ModelSpec | None = None
        # A recorded key short-circuits the admissions below, exactly as on
        # ``create``: a replayed retry replays, it does not re-admit.
        if not await run_interactive(request.app, receipts(request).recorded, key):
            await run_interactive(request.app, resolve_working_directory, body.cwd)
            if body.model is not None:
                spec = await run_interactive(request.app, _draft_model_spec, body.model)
            if body.target is not None:
                target_row = body.target.model_dump()
                from local_operator.agents import AgentRegistry
                from local_operator.server.utils.desktop_profiles import validate_target
                from local_operator.teams import TeamRegistry

                await run_interactive(
                    request.app,
                    # The registries are BUILT in the worker too: both constructors walk
                    # their directories, which the argument list ran on the loop.
                    lambda: validate_target(
                        AgentRegistry(pool.root),
                        TeamRegistry(pool.root),
                        target_row["kind"],
                        target_row["name"],
                    ),
                )
        return reply(
            await receipts(request).run(
                key,
                body.model_dump(),
                mint,
                # THE RECORDED ID IS ONLY AN ANSWER WHILE THE POOL CAN STILL
                # SERVE IT. Asked under the receipt's per-key lock, so the
                # judgement and the write that may follow cannot race another
                # same-id request; ``False`` re-mints and supersedes the row.
                replay_guard=lambda cached: pool.session_id_servable(
                    str(cached.get("draft_id") or "")
                ),
            )
        )


def _resolve_order_only_history_with_source(
    root: pathlib.Path,
    session_id: str,
    order_ids: list[str],
) -> tuple[dict[str, Any], bool, tuple[int, int, float] | None]:
    """Resolve ``order_ids`` coordinates off-loop, returning ``(history, needs_refresh, source)``.

    Consults the resident index first (two ``stat``s) and the persisted SQLite
    read-model companion second (bounded ``IN`` lookup via
    :func:`index_read_model.order_facts`). Returns the observed journal
    ``source`` witness alongside ``needs_refresh`` so a resident bridge can arm
    ``_schedule_order_correction`` and publish ``journal_order_ready`` when the
    refresh lands.
    """
    ids = list(dict.fromkeys(order_ids))
    answer: dict[str, Any] = {
        "entries": [],
        "has_more": False,
        "cursor_missing": False,
    }
    observed = compression.observe_transcript_source(
        root / "sessions" / session_id, plain_only=True
    )
    if observed is None:
        answer["journal_order_state"] = "unavailable"
        answer["reconcile"] = False
        return answer, False, None
    st = observed[1]
    source = (st.st_ino, st.st_size, st.st_mtime)
    if transcript_index.apply_journal_order(root, session_id, answer, source, ids):
        answer["reconcile"] = False
        return answer, False, source
    projected = index_read_model.order_facts(
        root,
        session_id,
        collected_ids=[],
        order_ids=ids,
        source=source,
        prefix_ok=True,
    )
    if projected.state == "ready" and index_read_model.apply_order(answer, projected.value):
        answer["reconcile"] = False
        return answer, False, source
    answer["journal_order_state"] = "building"
    answer["reconcile"] = False
    return answer, True, source


def _resolve_order_only_history(
    root: pathlib.Path,
    session_id: str,
    order_ids: list[str],
) -> tuple[dict[str, Any], bool]:
    """Backward-compatible 2-tuple wrapper over :func:`_resolve_order_only_history_with_source`."""
    answer, needs_refresh, _source = _resolve_order_only_history_with_source(
        root, session_id, order_ids
    )
    return answer, needs_refresh


async def _order_only_snapshot(
    pool: DesktopSessions,
    request: Request,
    session_id: str,
    *,
    order_ids: list[str] | None,
    peer_journal_source: bool,
) -> Response | None:
    """Fast-path ``order_only=1&journal_order=1`` coordinate lookup on ``GET /sessions/{id}``.

    Skips bridge/facade construction, ``FrontendSync`` wire serialization,
    ``RowProjector``, attention refresh, and raw transcript decoding while
    preserving the door's admission checks (404 / 409 / 503 / draft) and the
    standard ``CRUDResponse[SessionSnapshot]`` envelope. Returns ``None`` only
    when a peer session explicitly negotiated ``peer_journal_source=1`` so the
    caller falls through to the full peer-source bridge path.
    """
    async with errors(request):
        remote_row, epoch, seq, cold, cold_reason = await pool.order_only_admission(session_id)

        source: tuple[int, int, float] | None = None
        if remote_row is not None:
            if peer_journal_source:
                return None
            history: dict[str, Any] = {
                "entries": [],
                "has_more": False,
                "cursor_missing": False,
                "journal_order_state": "unsupported",
                "reconcile": False,
            }
            needs_refresh = False
        else:
            history, needs_refresh, source = await run_open_meta(
                request,
                _resolve_order_only_history_with_source,
                pool.root,
                session_id,
                list(order_ids or ()),
            )

        if needs_refresh:
            armed = await pool.schedule_order_correction_if_resident(
                session_id,
                history,
                source=source,
                extra_ids=list(order_ids or ()),
            )
            if not armed:
                try:
                    task, _started = transcript_index.start_refresh(pool.root, session_id)
                    task.add_done_callback(
                        lambda done: None if done.cancelled() else done.exception()
                    )
                except Exception:  # noqa: BLE001 — degrade honestly when refresh cannot arm
                    logger.debug("order_only: background refresh could not start", exc_info=True)
                    history["journal_order_state"] = "unavailable"
                    history["reconcile"] = True

        frame: dict[str, Any] = {
            "session_id": session_id,
            "epoch": epoch,
            "seq": seq,
            "type": "snapshot",
            "payload": {
                "frontend": {
                    "state_version": FRONTEND_STATE_VERSION,
                    "epoch": epoch,
                    "sequence": seq,
                    "snapshot": {
                        "state_version": FRONTEND_STATE_VERSION,
                        "session_id": session_id,
                        "epoch": epoch,
                        "sequence": seq,
                    },
                },
                "history": history,
                "cold": cold,
                "cold_reason": cold_reason,
                "attaching": False,
                "temporary": None,
            },
        }
        encoded = await run_open_meta(
            request,
            _encode_crud_json,
            _snapshot_crud_adapter(),
            frame,
        )
        return Response(content=encoded, media_type="application/json")


@router.get("/v1/desktop/sessions/{session_id}", response_model=CRUDResponse[SessionSnapshot])
async def snapshot(
    session_id: str,
    request: Request,
    entry_ts: int = Query(default=0, ge=0),
    open_frame: int = Query(default=0, ge=0),
    condensed: Annotated[int, Query(ge=0, le=1)] = 0,
    display_mode: Literal["by-turn", "by-response"] = "by-turn",
    hide_cross_session: Annotated[int, Query(ge=0, le=1)] = 0,
    journal_order: Annotated[int, Query(ge=0, le=1)] = 0,
    order_ids: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=128)]] | None,
        Query(max_length=512),
    ] = None,
    # Opt-in coordinate-only fast path (Phase 7): when combined with
    # ``journal_order=1``, resolves only ``order_ids`` off-loop and returns a
    # lightweight ``SessionSnapshot`` envelope with ``history.entries=[]``.
    order_only: Annotated[int, Query(ge=0, le=1)] = 0,
    peer_journal_source: Annotated[int, Query(ge=0, le=1)] = 0,
    supplements: int = Query(default=0, ge=0),
    inline_ui: Annotated[int, Query(ge=0, le=1)] = 0,
    inline_ui_provider_login: Annotated[int, Query(ge=0, le=1)] = 0,
    inline_ui_image_grid: Annotated[int, Query(ge=0, le=1)] = 0,
    # Viewer-declared (QA F5 on #3762): a client that can paint nested
    # write/edit binding rows sends 1; default 0 serves today's rows exactly.
    diff_bindings: Annotated[int, Query(ge=0, le=1)] = 0,
):
    # READ: an existing but silent owner must not fail a read. The durable answer
    # is on disk in this same process, so the attempt is bounded
    # (``READ_ATTACH_BUDGET_S``) and the cold facade serves it with a
    # ``cold_reason``; the previous envelope answered 503 "Session owner is
    # unavailable" after ~17 s for a runtime whose loop was merely busy.
    # A PEER'S CONVERSATION IS OPENED BY THIS READ NOW (mesh slice DB2). The row a
    # click lands on is resolved inside the pool
    # (``DesktopSessions.session``): a local id answers from its own directory, and
    # an id ANOTHER DEVICE holds resolves to a bridge whose owner is that device,
    # so the snapshot serves the peer's transcript over the mesh and every control
    # act (a prompt, a steer, stop, a model switch) executes on the PEER's runtime.
    #
    # WHICH CASES STILL REFUSE, and why each one is a refusal rather than a fault:
    #
    # * an UNREACHABLE peer — 409 ``session_is_remote``, carrying
    #   ``remote_open.unreachable_peer_sentence``: the SAME sentence the TUI refuses
    #   the same state with. The row is visible, so a 404 would be false about the
    #   user's own conversation, and a viewer built for a device that cannot answer
    #   can never bind;
    # * a peer that is reachable but whose runtime will not serve this surface at
    #   BIND TIME (an older build without the desktop watch capability, a relay that
    #   stopped between the row's listing and the dial) — the attach client's own
    #   vetted sentence, through the ladder's ``ConnectionError`` arm, because a
    #   runtime that did not answer is a retry rather than a refusal;
    # * a genuinely unknown id — the shared 404, unchanged, and still answered by
    #   the same lookup (one ``is_dir`` plus the peer cache, and no socket at all on
    #   a machine in no network).
    # ``allow_draft``: one of the five doors a new-chat pane may hold before a
    # session exists (spec §1.3); a draft answers the cold/empty shape.
    #
    # ``open_frame=1`` IS THE OTHER ADDITIVE FLAG, and it is on this route for
    # the same reason ``entry_ts`` is: the snapshot embeds a history page, and a
    # renderer that paints from the paint-only page must get the same shape from
    # the snapshot as from ``/history`` — two unit systems for one page is the
    # defect this capability exists to avoid. See ``docs/DESKTOP_API.md``
    # §"The open frame".
    #
    # ``entry_ts=1`` RIDES THIS ROUTE TOO, because the snapshot embeds a history
    # page (``payload.history``) and that page is served by the same reader — so a
    # renderer that declared the vocabulary must get the SAME answer from the
    # embedded page as from ``/history``, or the two frames would disagree about
    # the same rows. The flag is additive and defaults off, exactly as on
    # ``/history``.
    if session_id.startswith("cloud:"):
        from local_operator.server.routes.desktop_cloud_sessions import (
            proxy_cloud_snapshot,
        )

        return await proxy_cloud_snapshot(session_id)
    pool = host(request)
    if order_only == 1 and journal_order == 1:
        fast_response = await _order_only_snapshot(
            pool,
            request,
            session_id,
            order_ids=order_ids,
            peer_journal_source=bool(peer_journal_source),
        )
        if fast_response is not None:
            return fast_response
    release_paint_hold = (
        transcript_index.hold_paint(pool.root, session_id)
        if (open_frame == 1 or condensed == 1)
        else None
    )
    try:
        async with (
            errors(request),
            pool.session(session_id, read=True, allow_draft=True) as bridge,
        ):
            from local_operator.session.temporary import RowProjector

            frame, temporary_info = await asyncio.gather(
                bridge.snapshot(
                    **inline_ui_opt_in(inline_ui),
                    **inline_ui_provider_login_opt_in(
                        _provider_login_read_capable(inline_ui, inline_ui_provider_login, bridge)
                    ),
                    **inline_ui_image_grid_opt_in(
                        _image_grid_read_capable(inline_ui, inline_ui_image_grid, bridge)
                    ),
                    entry_times=bool(entry_ts),
                    open_frame=bool(open_frame),
                    condensed=bool(condensed),
                    display_mode=display_mode,
                    hide_cross_session=bool(hide_cross_session),
                    **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
                    peer_journal_source=bool(peer_journal_source),
                    **supplement_read_options(bool(supplements)),
                    **cast(
                        "DiffBindingReadOptions", {"diff_bindings": True} if diff_bindings else {}
                    ),
                ),
                run_interactive(request, RowProjector(pool.root).info, session_id),
            )
            provider_login_capable = _provider_login_read_capable(
                inline_ui, inline_ui_provider_login, bridge
            )
            image_grid_capable = _image_grid_read_capable(inline_ui, inline_ui_image_grid, bridge)

        def _finish_snapshot() -> bytes:
            out_frame = frame
            if inline_ui:
                out_frame = filter_desktop_provider_login(out_frame, capable=provider_login_capable)
                out_frame = filter_desktop_image_grid(out_frame, capable=image_grid_capable)
            # The temporary-chat object rides on the snapshot so an open chat shows
            # its pill and countdown without a list read. ``null`` for every other
            # conversation (a peer's id has no local mark, so it reads ``null`` too).
            payload = out_frame.get("payload") if isinstance(out_frame, dict) else None
            if isinstance(payload, dict):
                payload["temporary"] = temporary_info
            return _encode_crud_json(_snapshot_crud_adapter(), out_frame)

        encoded = await run_snapshot(request, _finish_snapshot)
        return Response(content=encoded, media_type="application/json")
    finally:
        if release_paint_hold is not None:
            release_paint_hold()


async def _remote_open_refusal(request: Request, session_id: str) -> None:
    """Refuse a peer's id IN WORDS when the desktop cannot open it, else do nothing.

    THE ROW A USER CAN SEE MUST NOT READ AS UNKNOWN. With ``include_peers`` a
    sidebar row can name a conversation another device holds, and a click reaches
    this route first; without this, the answer was the shared 404 ("Requested
    session, profile, team or subscription not found") about the user's own
    conversation — a dead affordance whose sentence is also false. So the id is
    looked up in the peer projection (cache-only on a hit, one cached read on a
    miss, and NO relay work at all on a machine in no network) and answered as a
    409 whose ``message`` names the device and the two ways to work with the
    conversation today.

    409 RATHER THAN 404, by the rule the delete route states for its own refusals:
    the conversation exists and the user can see it, so "not found" would be a lie
    about their own work. The ``code`` is what a renderer branches on; the sentence
    is what a person reads, and it is written in the same register as the TUI's own
    remote-session notice (that surface names the device and the way in).

    THE COST ON THE ORDINARY PATH IS ONE CACHE LOOKUP, and this is the important
    half: every local session answers from the projection's own directory check,
    which is why this can sit in front of the hottest read on this plane.
    """
    from local_operator.server.utils.desktop_mesh import remote_owner

    owner = await run_interactive(request, remote_owner, host(request).root, session_id)
    if owner is None:
        return
    device_id, device_name = owner
    label = device_name or device_id
    raise HTTPException(
        409,
        _wd.session_is_remote_open(session_id=session_id, label=label).envelope(
            code="session_is_remote"
        ),
    )


@router.get("/v1/desktop/sessions/{session_id}/history", response_model=CRUDResponse[HistoryPage])
async def history(
    session_id: str,
    request: Request,
    before_id: str | None = Query(default=None, max_length=128),
    around_id: str | None = Query(default=None, max_length=128),
    before: int | None = Query(default=None, ge=0, le=500),
    after: int | None = Query(default=None, ge=0, le=500),
    limit: int | None = Query(default=None, ge=1, le=500),
    entry_ts: int = Query(default=0, ge=0),
    open_frame: int = Query(default=0, ge=0),
    condensed: Annotated[int, Query(ge=0, le=1)] = 0,
    display_mode: Literal["by-turn", "by-response"] = "by-turn",
    hide_cross_session: Annotated[int, Query(ge=0, le=1)] = 0,
    journal_order: Annotated[int, Query(ge=0, le=1)] = 0,
    order_ids: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=128)]] | None,
        Query(max_length=512),
    ] = None,
    peer_journal_source: Annotated[int, Query(ge=0, le=1)] = 0,
    source_read: Annotated[str | None, Query(max_length=32)] = None,
    expected_journal_generation: Annotated[str | None, Query(max_length=128)] = None,
    supplements: int = Query(default=0, ge=0),
    inline_ui: Annotated[int, Query(ge=0, le=1)] = 0,
    inline_ui_provider_login: Annotated[int, Query(ge=0, le=1)] = 0,
    inline_ui_image_grid: Annotated[int, Query(ge=0, le=1)] = 0,
    # Viewer-declared (QA F5 on #3762): a client that can paint nested
    # write/edit binding rows sends 1; default 0 serves today's rows exactly.
    diff_bindings: Annotated[int, Query(ge=0, le=1)] = 0,
):
    # READ, for the same reason as ``snapshot`` beside it — and on a draft the
    # empty page is the correct answer (the open frame's own ``history()``
    # returns one for a directory that does not exist), not a 404.
    #
    # ``peer_journal_source=1`` IS THE COMPLETE CONTRACT'S DECLARATION (the
    # matching feature key is ``peer_journal_source`` in ``GET /v1/capabilities``
    # ``features``): a renderer that sends it, together with ``journal_order``,
    # is served the owner's own source state for a PEER session — including
    # ``building``, which an availability wake settles — and its answers carry
    # the per-response ACK. Without it every answer is byte-for-byte today's.
    # ``source_read`` selects one typed purpose (``metadata``/``payload``;
    # ``availability`` is the bridge's internal lane and is refused here like
    # any other value on a non-peer session), and ``expected_journal_generation``
    # is the payload purpose's REQUIRED domain fence.
    #
    # ``around_id``/``before``/``after`` are the anchored mode (design §D4): one
    # page centred on an entry id, for the renderer's far jump. The reader's own
    # validator rejects the combinations that describe no window (an anchor
    # named with a cursor, counts with no anchor) through ``errors()``, so the
    # request fails the same way whichever door it came through; the numeric
    # bounds here are the wire's (0..500 per side) and fail as the ordinary 422.
    #
    # ``open_frame=1`` ASKS FOR THE PAINT-ONLY, RUN-ALIGNED PAGE of
    # ``docs/DESKTOP_API.md`` §"The open frame" — a page counted in paintable
    # rows, cut back to a run's opening user row under a hard cap (with an honest
    # ``head_cut`` when the cap binds), with non-painted bytes stripped and the
    # per-run facts a collapsed turn's bar needs. It is additive in both
    # directions: without it every answer is byte-for-byte today's, and this
    # route's own reading is unchanged.
    #
    # ``entry_ts=1`` IS THE SAME KIND OF ADDITIVE NEGOTIATION as
    # ``frontend_replace`` on ``events`` beside it: it says this renderer can
    # consume the per-row ``ts_source`` vocabulary, so a wire row with no provable
    # entry time comes back ``ts: null`` + ``unstated`` instead of a
    # fabricated serve-stamp. An older client sends nothing, the parameter
    # defaults to 0, and every row keeps today's serve-stamp and today's bytes
    # (plus the additive ``ts_source: served``, which an old reader ignores).
    # The matching feature key is ``entry_ts`` in ``GET /v1/capabilities``' ``features``.
    if session_id.startswith("cloud:"):
        from local_operator.server.routes.desktop_cloud_sessions import (
            proxy_cloud_history,
        )

        return await proxy_cloud_history(session_id, before_id=before_id, limit=limit)
    async with (
        errors(request),
        host(request).session(session_id, read=True, allow_draft=True) as bridge,
    ):
        answer = await bridge.history(
            **inline_ui_opt_in(inline_ui),
            **inline_ui_provider_login_opt_in(
                _provider_login_read_capable(inline_ui, inline_ui_provider_login, bridge)
            ),
            **inline_ui_image_grid_opt_in(
                _image_grid_read_capable(inline_ui, inline_ui_image_grid, bridge)
            ),
            before_id=before_id,
            around_id=around_id,
            before=before,
            after=after,
            limit=limit,
            entry_times=bool(entry_ts),
            open_frame=bool(open_frame),
            condensed=bool(condensed),
            display_mode=display_mode,
            hide_cross_session=bool(hide_cross_session),
            **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
            peer_journal_source=bool(peer_journal_source),
            # Passed explicitly rather than unpacked: ``None`` IS "absent"
            # for both (the bridge tests ``is not None``), and a str-valued
            # unpack beside the bool-valued ones makes the whole kwargs
            # block one inferred union type under pyright.
            source_read=source_read,
            expected_journal_generation=expected_journal_generation,
            **supplement_read_options(bool(supplements)),
            **cast("DiffBindingReadOptions", {"diff_bindings": True} if diff_bindings else {}),
        )
        provider_login_capable = _provider_login_read_capable(
            inline_ui, inline_ui_provider_login, bridge
        )
        image_grid_capable = _image_grid_read_capable(inline_ui, inline_ui_image_grid, bridge)

    def _finish_history() -> bytes:
        out_answer = answer
        if inline_ui:
            out_answer = strip_durable_inline_ui_nulls(
                filter_image_grid_carrier(
                    filter_provider_login(out_answer, capable=provider_login_capable),
                    capable=image_grid_capable,
                )
            )
        return _encode_crud_json(_history_crud_adapter(), out_answer)

    encoded = await run_snapshot(request, _finish_history)
    return Response(content=encoded, media_type="application/json")


@router.get(
    "/v1/desktop/sessions/{session_id}/history/span",
    response_model=CRUDResponse[HistorySpanPage],
)
async def history_span(
    session_id: str,
    request: Request,
    from_id: str = Query(..., min_length=1, max_length=128),
    to_id: str = Query(..., min_length=1, max_length=128),
    after_id: str | None = Query(default=None, min_length=1, max_length=128),
    limit: int = Query(default=SPAN_DEFAULT_LIMIT, ge=1, le=SPAN_MAX_LIMIT),
    max_bytes: int = Query(
        default=SPAN_DEFAULT_MAX_BYTES, ge=SPAN_MIN_MAX_BYTES, le=SPAN_MAX_MAX_BYTES
    ),
    entry_ts: int = Query(default=0, ge=0),
    journal_order: Annotated[int, Query(ge=0, le=1)] = 0,
    supplements: int = Query(default=0, ge=0),
    inline_ui: Annotated[int, Query(ge=0, le=1)] = 0,
    inline_ui_provider_login: Annotated[int, Query(ge=0, le=1)] = 0,
    inline_ui_image_grid: Annotated[int, Query(ge=0, le=1)] = 0,
    diff_bindings: Annotated[int, Query(ge=0, le=1)] = 0,
):
    """Bounded forward slice of raw rows in ``[from_id..to_id]`` for lazy bar expand.

    Sits behind the exact same desktop admission door as ``/history`` and
    ``/history/rows/{ref}``: bearer auth, session placement, read admission,
    and draft tolerance. ``entry_ts`` is accepted for symmetry with ``/history``
    (local journal rows always carry ``ts_source: "entry"``).
    """
    _ = entry_ts
    async with (
        errors(request),
        host(request).session(session_id, read=True, allow_draft=True) as bridge,
    ):
        answer = await bridge.history_span(
            from_id=from_id,
            to_id=to_id,
            after_id=after_id,
            limit=limit,
            max_bytes=max_bytes,
            journal_order=bool(journal_order),
            **supplement_read_options(bool(supplements)),
            **cast("DiffBindingReadOptions", {"diff_bindings": True} if diff_bindings else {}),
            **inline_ui_opt_in(inline_ui),
            **inline_ui_provider_login_opt_in(
                _provider_login_read_capable(inline_ui, inline_ui_provider_login, bridge)
            ),
            **inline_ui_image_grid_opt_in(
                _image_grid_read_capable(inline_ui, inline_ui_image_grid, bridge)
            ),
        )
        provider_login_capable = _provider_login_read_capable(
            inline_ui, inline_ui_provider_login, bridge
        )
        if inline_ui:
            answer = strip_durable_inline_ui_nulls(
                filter_image_grid_carrier(
                    filter_provider_login(answer, capable=provider_login_capable),
                    capable=_image_grid_read_capable(inline_ui, inline_ui_image_grid, bridge),
                )
            )
        return reply(answer)


@router.get(
    "/v1/desktop/sessions/{session_id}/history/rows/{ref}",
    response_model=CRUDResponse[HistoryRowRange],
)
async def history_row(
    session_id: str,
    ref: str,
    request: Request,
    offset: int = Query(default=0, ge=0),
    # No ``le``: an oversized limit is CLAMPED to ``ROW_RANGE_MAX_BYTES`` (1 MiB)
    # and the answer's ``limit`` states the clamp, so a reader that asks for
    # "the rest" in one call still makes progress instead of failing.
    limit: int = Query(default=ROW_RANGE_MAX_BYTES, ge=1),
):
    """One byte range of the FULL content of a row ``/history`` served clipped.

    A clipped row (``truncated`` on a history entry, ``docs/DESKTOP_API.md``
    §"Clipped rows") names an opaque ``ref``; the reader pages this route with
    ``offset``/``limit`` and concatenates the decoded ranges, which reassemble
    to exactly ``truncated.bytes_total`` bytes of the row's wire JSON.

    THE SAME DOOR AS ``/history``, deliberately: this router's bearer auth and
    the identical ``host(request).session(session_id, read=True,
    allow_draft=True)`` admission, so placement, the retiring latch, the
    remote-owner refusal and the read-only engagement are whatever ``/history``
    gets — a full row is never reachable where its clipped page is not.
    ``/history`` writes no route-level audit record; neither does this (the
    request log is the shared middleware's, identical for both).

    THREAT MODEL: the ref is the only new input. It is an HMAC over
    ``(session_id, row_id)`` under a per-process secret
    (``session.row_clip.row_ref``), so a ref from another session, a forged
    or guessed ref, and a ref from an earlier serve process all fail the same
    constant-time check and answer the same 404 as a row that no longer
    exists. ``limit`` is clamped so one request can never re-create the
    oversized response the clip exists to prevent. An ``offset`` past the end
    answers 416; ``offset == bytes_total`` is an empty, ``eof`` range.
    """
    async with (
        errors(request),
        host(request).session(session_id, read=True, allow_draft=True) as bridge,
    ):
        try:
            return reply(await bridge.history_row(ref=ref, offset=offset, limit=limit))
        except RowRangeUnsatisfiable as error:
            raise HTTPException(416, {"code": "row_offset_past_end", "error": str(error)}) from None


@router.get(
    "/v1/desktop/sessions/{session_id}/checkpoints",
    response_model=CRUDResponse[CheckpointManifest],
)
async def checkpoints(session_id: str, request: Request):
    """The checkpoint rail's manifest: user ticks, completion ticks, outcomes.

    A READ like ``history`` beside it — and on a draft the empty manifest is
    the correct answer rather than a 404: there is no journal to derive from,
    which is exactly why the rail renders nothing.

    The manifest is derived and cached by ``session/transcript_index.py``. A
    cold or stale cache answers ``building`` while a background scan runs, so
    the rail's first paint is immediate even on a 272 MB journal; the renderer
    polls until ``ready`` (design D2's poll discipline). For a peer
    conversation the answer is ``state: "unsupported"`` (D4) — v1 derives
    checkpoints from this device's journal only.

    ``naming`` on each completion rides the same manifest; its ``state`` is
    what tells the rail to keep polling while a name is being generated
    (``sessions.checkpoints.warm`` is BE-2's op and is not part of this
    route).

    NO BRIDGE (CORE-PROFILE L1): ``DesktopSessions.checkpoints`` asks the
    door's own questions -- the 404, the draft admission, the retiring latch,
    the peer placement -- without building the cold facade or taking the
    bridge lock, so a cold open's parallel ``/events`` no longer waits behind
    this read. See that method for the one-by-one equivalence with the door.
    """
    async with errors(request):
        return reply(await host(request).checkpoints(session_id))


@router.post(
    "/v1/desktop/sessions/{session_id}/checkpoints/warm",
    response_model=CRUDResponse[CheckpointWarmReceipt],
)
async def checkpoints_warm(session_id: str, body: CheckpointsWarm, request: Request):
    """Buy names for this conversation's checkpoint ticks (D2/D9), lazily.

    The rail calls this when it opens (no ids: the backend selects the most
    recent names still missing, bounded) and on hover of one tick
    (``ids: [id]``). The call only ADMITS work: the owner schedules the
    generation as background tasks and answers at once, so this route never
    waits on a provider — a name arrives on a later manifest poll.

    A WRITE only in that it spends a model call per accepted checkpoint. The
    conversation, its runtime and its transcript are untouched, so this rides
    the READ envelope — the bounded attach whose failure is a cold answer
    rather than a refusal, the same reading ``/watch`` takes — and a draft
    answers the empty receipt exactly as the manifest beside it answers
    empty.

    The work runs on the OWNER (provider credentials and the errand tier are
    session state; see ``Bridge.checkpoints_warm``): a cold conversation's
    empty acceptance is the honest answer, and the rail's fallback text
    stands until a warm lands on a live runtime.

    Declared beside the manifest it feeds. A nested fixed suffix, so the
    route-order rule (``search`` before ``{session_id}``) is untouched: no
    earlier route can shadow ``.../checkpoints/warm``, and this cannot shadow
    a later one.
    """
    async with (
        errors(request),
        host(request).session(session_id, read=True, allow_draft=True) as bridge,
    ):
        return reply(await bridge.checkpoints_warm(ids=body.ids, limit=body.limit))


@router.get(
    "/v1/desktop/sessions/{session_id}/find",
    response_model=CRUDResponse[SessionFind],
)
async def find(
    session_id: str,
    request: Request,
    q: str = Query(..., min_length=1, max_length=256),
    limit: int = Query(default=100, ge=1, le=200),
):
    """In-thread find: messages of THIS conversation matching ``q``, best first.

    A READ like ``history`` and ``checkpoints`` beside it, and on a draft the
    empty answer is the correct one rather than a 404: there are no messages
    to search, which is exactly why the overlay renders "No matches".

    ``q`` is required and bounded at 256 characters (D9): it is only ever a
    user's typing, and every extra character is projected into every doc
    comparison. ``limit`` is 1..200 — find is a navigation surface, not an
    export, and the response's ``truncated`` says when the list was cut.

    The answer is served from the per-session transcript index
    (``session/transcript_index.py``, through ``session/transcript_find.py``):
    a warm index answers ``ready`` with ranked hits; a cold or stale one
    answers ``building`` inside the D3 first-paint budget (with the previous
    scan's hits marked ``partial``) while the background scan runs, and the
    renderer polls — the rail's own discipline. For a peer conversation the
    answer is ``state: "unsupported"`` (D4): the index reads this device's
    journal, and a peer's is elsewhere.
    """
    async with (
        errors(request),
        host(request).session(session_id, read=True, allow_draft=True) as bridge,
    ):
        return reply(await bridge.find(q, limit))


@router.get(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/transcript",
    response_model=CRUDResponse[ChildTranscriptPage],
)
async def child_transcript(
    session_id: str,
    child_id: str,
    request: Request,
    before_id: str | None = Query(default=None, max_length=128),
    limit: int = Query(default=100, ge=1, le=CHILD_PAGE_LIMIT),
    entry_id: str | None = Query(default=None, max_length=128),
):
    """One page of a subagent's own transcript, read through its parent.

    ``entry_id`` asks for ONE row by id instead of a page: the reader's way to
    fetch a busy child's launch row (``subagent-launch:<job>``, the full brief)
    when it sits far above the tail page, without paging the whole history in.
    An older runtime ignores the unknown parameter and answers its tail page,
    so a caller must check the returned id rather than trust the shape.

    The sidebar's child reader, and the ONLY door to a child's conversation:
    the renderer sends ids and never a ``session_dir``, so the backend (see
    ``_contained_child_dir``) is what proves the child belongs to the named
    parent, is a subagent rather than the user's own conversation or a fork,
    and lives under ``sessions/``. Refusals are 404 ``child_not_found``.

    The envelope is ``/history``'s, verbatim — ``entries`` are the child's raw
    transcript rows — plus the derived ``state``. ``pending`` and ``gone`` are
    answers, not errors: neither is a status the caller can act on, and both
    must be distinguishable from a refusal or the panel would report a missing
    child as "not yours".

    Read-only in the strongest sense: no bridge, no runtime, no message
    admission — a paused conversation answers exactly like a running one.
    """
    async with errors(request):
        return reply(
            await host(request).child_transcript(
                session_id, child_id, before_id=before_id, limit=limit, entry_id=entry_id
            )
        )


@router.post(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/trajectory",
    response_model=CRUDResponse[ChildTrajectoryWindow],
)
async def child_trajectory(session_id: str, child_id: str, request: Request) -> Any:
    """Seed AND subscribe to one child JOB's live trajectory window.

    The child reader's live path, and the read route beside it is the durable
    one: that one pages the child's own transcript off disk, this one hands over
    the in-memory event window its runtime is retaining and keeps it growing.
    ``child_id`` is the JOB id, not the child's session id — the window lives on
    the job, and a child with a superseded attempt has two job ids over one
    directory. Containment (a job of THIS conversation's own children) is the
    route adapter's proof, never the caller's claim.

    ONE op rather than a fetch plus a `watch`, deliberately: a client that did
    both would lose whatever events landed between the two calls and would need
    a third state ("resubscribe and re-fetch if the window moved") that the
    seed-then-subscribe shape makes unnecessary.

    The two ways it can answer WITHOUT rows are not the same fact and are not
    flattened into one: ``unsupported`` is a job type that records no trajectory
    (stop asking), ``no-owner`` is nothing live to read it from (keep polling).
    Both ride a 200, because neither is a failure of the request — a refusal
    (404 ``child_not_found``) is reserved for an id that is not one of this
    conversation's children.

    The subscription this opens must be closed by the ``DELETE`` of the same
    path. It is counted per job on the session's shared bridge, so closing one
    window does not stop another window's stream — but it must still be sent, or
    the owner keeps relaying a window nobody is reading.

    The bridge comes from the pool's own door, in the READ envelope, so this
    route is covered by the refusal matrix like every other bridge-taking route
    (the alternative — a pool adapter that acquires the bridge itself — reads
    identically at the call site and drops out of
    ``test_serve_retire``'s AST walk, which is the guard that keeps that matrix
    complete).
    """
    async with errors(request), host(request).session(session_id, read=True) as bridge:
        return reply(await bridge.load_child_trajectory(child_id))


@router.delete(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/trajectory",
    response_model=CRUDResponse[ChildTrajectoryRelease],
)
async def child_trajectory_release(session_id: str, child_id: str, request: Request) -> Any:
    """Release one reader's subscription to a child's live window.

    Idempotent, and deliberately built to be safe to send MORE often than it is
    needed: a release for a job nobody is watching, or for a session with no
    resident bridge, is an answer rather than an error, because this is what a
    client sends on unmount and after a reconnect. The reply states how many
    readers are left, which is the one thing a closing window cannot otherwise
    observe.

    It never BUILDS a bridge: materialising a session's bridge is the cost and
    the side effect (an attach, a warm task) that a cleanup must not pay, and a
    session with no bridge has nothing outstanding to release.
    """
    async with errors(request):
        return reply(await host(request).unload_child_trajectory(session_id, child_id))


# -- the subagent composer (docs/SUBAGENT_COMPOSER.md §3.6) -------------------------
#
# Five routes that make the child reader's composer the parent's composer: the
# body is ``Prompt`` verbatim (plus ``resume``/``model``) so ``MessageInput``
# needs no second serialiser, and each route is one control op on the PARENT
# runtime (``child_input``/``child_set_model``/``child_recall``/``child_pause``/
# ``child_status``), reached through the same bridge every other control route
# takes. Containment is the OWNER's: ``SubagentComms`` answers ``unknown_job``
# or ``foreign_job`` for an id outside this conversation's subtree, and the
# ladder maps those to 404 (``errors()``'s ``ChildInputRefused`` arm).


class ChildMessage(Prompt):
    """``Prompt`` plus the two child-only fields.

    ``mode`` is accepted and ignored: a live child is ALWAYS mid-turn, so every
    send is a steer and ``delivery`` is the whole of the send/steer/queue
    vocabulary (§3.1). ``resume`` is EXPLICIT — the client sends it when its
    snapshot shows the child settled; without it a settled target answers 409
    ``child_not_live`` with ``resumable: true`` rather than spending a relaunch
    the user did not see coming. ``model`` is read on a resume only.
    """

    resume: Annotated[bool, Field(strict=True)] = False
    model: str | None = Field(default=None, max_length=200)


class ChildMessageReceipt(BaseModel):
    status: Literal["admitted"] = "admitted"
    command_id: str
    #: Canonical AFTER the call: a resume answers the NEW job id.
    job_id: str
    outcome: Literal["injected", "queued", "resumed"]
    resumed_from: str | None = None
    detail: str = ""


class ChildModelRequest(Input):
    request_id: RequestID
    provider: str | None = Field(default=None, max_length=100)
    model_id: str | None = Field(default=None, max_length=200)
    effort: str | None = Field(default=None, max_length=32)

    @model_validator(mode="after")
    def _pair_or_effort(self) -> "ChildModelRequest":
        pair = bool(self.provider and self.model_id)
        if (self.provider is None) != (self.model_id is None):
            raise ValueError("provider and model_id must be given together")
        if not pair and not self.effort:
            raise ValueError("provide provider+model_id or effort")
        return self


class ChildModelReceipt(BaseModel):
    detail: str = ""
    model_label: str = ""
    effort: str = ""
    effort_choices: list[str] = Field(default_factory=list)


class ChildRecallRequest(Input):
    request_id: RequestID
    command_id: str = Field(min_length=1, max_length=128)


class ChildRecallReceipt(BaseModel):
    recalled: bool


class ChildPauseRequest(Input):
    request_id: RequestID
    reason: str = Field(default="", max_length=500)


class ChildPauseReceipt(BaseModel):
    detail: str = "paused"
    job_id: str
    outcome: str = ""


class ChildStatus(BaseModel):
    model_config = ConfigDict(extra="allow")
    job_id: str
    status: str
    live: bool
    paused: bool
    resumable: bool
    streaming: bool
    queued_steers: int
    input_ready: bool
    model: dict[str, Any]
    selected_model: dict[str, Any] = Field(default_factory=dict)
    effort: str
    effort_choices: list[str]
    audio_capable: bool
    session_id: str | None = None
    label: str = ""


@router.post(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/messages",
    response_model=CRUDResponse[ChildMessageReceipt],
)
async def child_message(session_id: str, child_id: str, body: ChildMessage, request: Request):
    """Message ONE subagent from the child reader's composer (op ``child_input``).

    The row the child reads is a real user row with the ``<operator-message>``
    envelope and the ``hub_receipt{actor: operator}`` marker — never a parent
    aside — and the parent is told once, as an aside, that the operator spoke to
    its child. Attachments ride exactly as the parent's ``/prompt``: images
    inline, ``files`` as digests the owner resolves (``attachment_missing`` 409
    when one is gone), one recording. The receipt journal is the prompt route's,
    keyed by ``request_id``, so a retry under the same id is answered from the
    first admission rather than steering the child twice.
    """
    async with errors(request):
        from local_operator.guard.session_scope import is_session_sealed

        if await run_interactive(
            request.app, is_session_sealed, request.app.state.config_manager.config_dir, session_id
        ):
            raise HTTPException(
                409,
                {
                    "code": "session_guard_sealed",
                    "text": (
                        "This Guard work session is finished and read-only. "
                        "Start a new session to continue."
                    ),
                },
            )
        pool = host(request)
        session_cm = (
            pool.session(session_id, join_warm=True)
            if isinstance(pool, DesktopSessions)
            else pool.session(session_id)
        )
        async with session_cm as bridge:

            async def admit(inline_ui: bool) -> dict[str, Any]:
                assert bridge.remote is not None
                images = await bridge.prepare_peer_images(
                    [image.model_dump() for image in body.images]
                )
                outcome = await bridge.remote.admit_child_input(
                    child_id,
                    body.text,
                    command_id=body.request_id,
                    images=images,
                    files=[reference.model_dump() for reference in body.files],
                    audio=[block.model_dump() for block in body.audio],
                    input_mode=body.input_mode,
                    input_path=body.input_path,
                    delivery=body.delivery,
                    resume=body.resume,
                    model=body.model,
                    **inline_ui_opt_in(inline_ui),
                )
                pending_watch = _schedule_bridge_refresh_watch(bridge)
                if pending_watch is not None:
                    await pending_watch
                return {
                    "status": "admitted",
                    "command_id": body.request_id,
                    "job_id": str(outcome.get("job_id") or child_id),
                    "outcome": str(outcome.get("outcome") or "injected"),
                    "resumed_from": outcome.get("resumed_from"),
                    "detail": str(outcome.get("detail") or ""),
                }

            return reply(
                await receipts(request).run_prompt(
                    session_id + ":child:" + body.request_id, body.model_dump(), admit
                )
            )


@router.post(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/model",
    response_model=CRUDResponse[ChildModelReceipt],
)
async def child_model(session_id: str, child_id: str, body: ChildModelRequest, request: Request):
    """``/model`` or ``/effort`` on ONE subagent, as the operator (op ``child_set_model``).

    Bypasses ``subagents.model_choice`` — that gate governs the delegating
    MODEL, not the human (§3.4). A settled child answers 409 ``child_not_live``:
    pick the model on the resume (``messages`` body ``model``) instead.
    """
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        return reply(
            await bridge.remote.child_set_model(
                child_id, provider=body.provider, model_id=body.model_id, effort=body.effort
            )
        )


@router.post(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/recall",
    response_model=CRUDResponse[ChildRecallReceipt],
)
async def child_recall(session_id: str, child_id: str, body: ChildRecallRequest, request: Request):
    """Unsend a queued operator steer to a child by its ``command_id`` (op ``child_recall``).

    ``recalled: false`` is an answer, not an error: the row was already drained
    at a boundary, and the composer keeps nothing to put back.
    """
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        return reply({"recalled": await bridge.remote.child_recall(child_id, body.command_id)})


@router.post(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/pause",
    response_model=CRUDResponse[ChildPauseReceipt],
)
async def child_pause(session_id: str, child_id: str, body: ChildPauseRequest, request: Request):
    """The composer's Stop on a child: pause, resumable (op ``child_pause``).

    Decided in the contract (§9): Stop on a child is a pause, never a cancel,
    so "stop, then continue with a correction" is one composer gesture.
    """
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        return reply(await bridge.remote.child_pause(child_id, reason=body.reason))


@router.get(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/status",
    response_model=CRUDResponse[ChildStatus],
)
async def child_status(session_id: str, child_id: str, request: Request):
    """The composer's on-demand snapshot (op ``child_status``): liveness, model,
    effort and its rungs, audio capability. Per-model rungs live here rather
    than on every roster row (§3.5)."""
    async with errors(request), host(request).session(session_id, read=True) as bridge:
        facade_of(bridge)
        assert bridge.remote is not None
        return reply(await bridge.remote.child_status(child_id))


def _peer_file_response(result: PeerAttachmentFile, request: Request) -> Response:
    """A peer session's blob, STREAMED from its open fd, with ``Range`` (206).

    The local branch keeps its whole-body ``Response`` (unchanged bytes for local
    sessions); a peer's file may be a 32 MiB video landed in the remote cache, so
    it is never buffered (remote files parity §1, I1-3). Same mime allowlist and
    ``nosniff`` as the local answer.
    """
    from local_operator.server.utils import byte_range

    return byte_range.handle_response(
        result.handle,
        media_type=(
            result.mime_type
            if result.mime_type in ATTACHMENT_SERVABLE_MIME_TYPES
            else ATTACHMENT_FALLBACK_MIME
        ),
        headers={"X-Content-Type-Options": "nosniff"},
        range_header=request.headers.get("range"),
    )


#: Tool-call ids are provider-minted opaque strings; the bound keeps a crafted
#: path segment from costing more than one transcript prefilter.
_TOOL_CALL_ID_MAX = 256


def _diff_reply(page: dict[str, Any]) -> JSONResponse:
    """The CRUD envelope with the headers this evidence must carry.

    ``no-store`` is also applied by ``managed_desktop_boundary``; stating it
    here keeps the contract true for any host that mounts the router alone.
    """
    body = reply(ToolCallDiffPage.model_validate(page)).model_dump(mode="json")
    return JSONResponse(
        body, headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"}
    )


async def _diff_page_or_422(load: Any) -> dict[str, Any]:
    from local_operator.tools.diff_archive import DiffPageRangeError

    try:
        return await load
    except DiffPageRangeError:
        # A start past the last row is the caller's request being wrong, not
        # the resource being absent, so it is not folded into the uniform 404.
        # The page is addressed by the server-issued (next_start, next_offset)
        # cursor, so the audited paging-cursor refusal is the localized body.
        raise HTTPException(422, _wd.session_files_bad_cursor().envelope()) from None


@router.get(
    "/v1/desktop/sessions/{session_id}/tool-calls/{call_id}/diff",
    response_model=CRUDResponse[ToolCallDiffPage],
)
async def tool_call_diff(
    session_id: str,
    request: Request,
    call_id: str = Path(min_length=1, max_length=_TOOL_CALL_ID_MAX),
    start: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    """One page of a write/edit call's COMPLETE, source-redacted diff.

    The inline ``details['diff']`` keeps 200 rows; ``details['diff_full']``
    names the archive that holds the rest (``tools/diff_archive``). The client
    sends ids only -- never a digest: membership is proved server-side from
    this session's own transcript row for ``call_id``. Unknown session,
    foreign call or a non-write/edit call are one 404; bad paging is 422; a
    captured-but-unservable diff (``oversized``/``withheld``/``unavailable``/
    ``evicted``) and an old row (``not_recorded``) are 200 answers with no rows;
    so is a call id that two distinct persisted rows share (``unavailable``:
    serving either could be the wrong capture). ``offset`` is the opaque,
    server-issued continuation into one row too large for a page (see
    ``ToolCallDiffPage``); a client echoes ``next_offset`` and never computes it.
    """
    async with errors(request):
        page = await _diff_page_or_422(
            host(request).tool_call_diff(
                session_id, call_id, start=start, limit=limit, offset=offset
            )
        )
    return _diff_reply(page)


@router.get(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/tool-calls/{call_id}/diff",
    response_model=CRUDResponse[ToolCallDiffPage],
)
async def child_tool_call_diff(
    session_id: str,
    child_id: str,
    request: Request,
    call_id: str = Path(min_length=1, max_length=_TOOL_CALL_ID_MAX),
    start: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    """The child reader's twin of :func:`tool_call_diff`.

    Same contract; the containment proof (``_contained_child_dir``) runs
    before the child's transcript is read, and refusals are the same 404.
    """
    async with errors(request):
        page = await _diff_page_or_422(
            host(request).child_tool_call_diff(
                session_id, child_id, call_id, start=start, limit=limit, offset=offset
            )
        )
    return _diff_reply(page)


@router.get(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/attachments/{digest}",
    # Same declaration as the parent's route, and for the same reason: the
    # response is raw bytes with the stored image's own type, which is not the
    # CRUD envelope its neighbours return.
    response_class=Response,
)
async def child_attachment(
    session_id: str, child_id: str, digest: AttachmentDigest, request: Request
):
    """Raw bytes of an attachment referenced by a CHILD transcript's rows.

    The parent's route cannot serve these: it takes the session whose transcript
    holds the reference, and a child's rows reference attachments in the same
    content-addressed store. Everything else is deliberately identical — the
    digest is the traversal gate (declared in the path, so FastAPI refuses a
    non-matching shape before the handler runs), the stored mime is allowlisted
    rather than trusted, ``nosniff`` rides the response, and a missing
    attachment is an ordinary 404.

    The route's scope is its parent's: containment proves the caller may read
    THIS child, and the store is shared across conversations by design, so the
    digest is not partitioned per child. The bearer already authorises the whole
    desktop surface; what this route must not become is a way to reach a child
    that is not the named session's, which ``_contained_child_dir`` refuses.
    """
    async with errors(request):
        result = await host(request).child_attachment(session_id, child_id, digest)
    if isinstance(result, PeerAttachmentFile):
        return _peer_file_response(result, request)
    data, mime_type = result
    return Response(
        content=data,
        media_type=(
            mime_type if mime_type in ATTACHMENT_SERVABLE_MIME_TYPES else ATTACHMENT_FALLBACK_MIME
        ),
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get(
    "/v1/desktop/sessions/{session_id}/children/{child_id}/attachments/{digest}/waveform",
)
async def child_attachment_waveform(
    session_id: str, child_id: str, digest: AttachmentDigest, request: Request
):
    """Waveform peaks of an attachment referenced by a CHILD transcript's rows.

    The child twin of :func:`attachment_waveform`, sharing its payload, gates
    and headers; the containment proof (``_contained_child_dir``) runs before
    the store is touched, so this is the same membership gate the child byte
    route is rather than a partition. A child's audio artifacts register in
    the same content-addressed store as the parent's, so a surface that
    renders a subagent's generated audio reaches it exactly as it reaches
    the parent's.
    """
    async with errors(request):
        payload = await host(request).child_attachment_waveform(session_id, child_id, digest)
    return JSONResponse(
        payload,
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
    )


@router.get(
    "/v1/desktop/sessions/{session_id}/bridge-cards/{entry_id}/body",
    response_model=CRUDResponse[Any],
)
async def bridge_card_body(
    session_id: str,
    request: Request,
    response: Response,
    entry_id: Annotated[str, Path(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")],
):
    """What one inbound Team Bridge card's messages are to THIS viewer.

    ``{v:1, items:[{message_id, conversation_id, state, body?, source?, hold?,
    reason?}], more, card?: {received_at?, thread_reply}}`` (bridge-body design
    §4; feature key ``team_bridge_card_body``). ``card`` is additive within
    ``v:1``: facts of the card's own journal row (``received_at`` ISO-8601 UTC,
    ``thread_reply`` bool), present on every answer for a found card so a client
    can show when and where beside the body (``card_body._card_facts``).
    ``state`` is one of admitted, pending, held, refused, not_admitted,
    unavailable; ``body`` is UNTRUSTED third-party markdown, present only when
    admitted. A READ: keyed by the transcript row
    the caller can already page, so it cannot be used to probe message ids.
    The display store and the hub's admitted-only history read are the only
    sources; the screener's classification fetch (``/messages/{id}/body``) is
    never used. Caching, SET vs SERVED (the same split as the owner-audit and
    owner-invitation routes in ``desktop_team_bridge.py``): the route SETS
    ``private, no-store`` (design §4) so it carries the body's contract
    wherever the router is mounted, but the running core's app-wide
    ``managed_desktop_boundary`` (server/app.py) rewrites every
    ``/v1/desktop/`` answer to plain ``no-store``, which is what is SERVED.
    That is no weaker -- ``no-store`` keeps third-party text out of every
    cache, shared or private. The boundary is deliberately not taught to keep
    a route's own value: that would change the served header of every
    existing route that sets ``private, no-store``.
    """
    async with errors(request):
        answer = reply(await host(request).bridge_card_body(session_id, entry_id))
    response.headers["Cache-Control"] = "private, no-store"
    return answer


@router.get(
    "/v1/desktop/sessions/{session_id}/attachments/{digest}",
    # The image's own mime type is the response type, so the published contract
    # must not claim the CRUD JSON envelope its neighbours return. Declaring the
    # class is what keeps the schema honest; without it FastAPI documents
    # `application/json` for a route that never sends any.
    response_class=Response,
)
async def attachment(session_id: str, digest: AttachmentDigest, request: Request):
    """Raw bytes of one content-addressed attachment referenced by a history row.

    ``/history`` serves durable rows verbatim, and a durable image block is
    ``{"attachment": <digest>, "mime_type": ...}`` with the payload stripped
    (``transcript._externalize_attachments``). Without this route a frontend can
    see that an image was in the conversation and can never render it after a
    reload — the live event stream carries the base64, the durable transcript
    does not.

    Three deliberate choices:

    - **Keyed by digest, not by (entry, index).** The history row hands the
      caller the digest directly, so nothing has to re-fold history per image,
      and identical screenshots across a whole conversation collapse to one
      request and one cache entry.
    - **The digest pattern is the traversal gate.** ``_DIGEST_CHARS`` is 32 hex
      characters and the store turns a digest straight into a filename, so the
      shape is validated in the path declaration rather than inside the handler
      where a later edit could route around it. FastAPI answers a non-matching
      path with 422 before any disk access.
    - **No HTTP caching, deliberately.** The digest IS the sha256 of the
      content, so an ``immutable`` response would be correct about the BYTES —
      and it is still the wrong header here. ``managed_desktop_boundary``
      applies ``Cache-Control: no-store`` to everything under ``/v1/desktop/``
      because these responses are bearer-gated session data, and a route that
      set ``public, max-age=31536000`` would either be silently overridden (it
      was: measured ``no-store`` on the wire) or, if the middleware were
      carved out for it, would invite a shared cache to retain one user's
      screenshots. The mobile daemon's equivalent route can afford
      ``immutable`` because it is a different process behind different auth;
      copying the header without the surrounding argument would not be reuse.
      Dedup belongs to the client, which already holds a digest-keyed cache
      for exactly this reason — and the digest being content-addressed is what
      makes that cache safe.

    A missing attachment is 404, never 500: the store's contract is that an
    unresolvable reference is ordinary (interrupted write, hand-pruned store)
    and the reader degrades to a placeholder. A corrupt-but-parseable sidecar
    is the same class of ordinary, which is why the mime is allowlisted rather
    than trusted (see :data:`ATTACHMENT_FALLBACK_MIME`).

    Two scopes this route does NOT have, stated because the URL shape implies
    otherwise:

    - ``session_id`` is an EXISTENCE check, not a binding. It proves *a* user
      conversation by that name is on this machine; it does not prove this
      attachment belongs to it. The store is content-addressed and shared
      across conversations by design, so any valid user session id resolves
      any digest in it. That is not an escalation — the bearer already
      authorises the whole desktop surface, ``/history`` included — but a
      future reader must not mistake the path segment for authorization.
    - The served ``Content-Type`` is not guaranteed to equal the ``mime_type``
      on the history row. The store dedups by content digest and the FIRST
      sidecar wins, so identical bytes stored once as ``image/png`` and later
      as ``image/gif`` keep the original sidecar while the newer row reports
      ``image/gif``. Harmless for real images (the bytes decide what renders),
      but the two values are not a matched pair.
    """
    async with errors(request):
        result = await host(request).attachment(session_id, digest)
    if isinstance(result, PeerAttachmentFile):
        return _peer_file_response(result, request)
    data, mime_type = result
    return Response(
        content=data,
        media_type=(
            mime_type if mime_type in ATTACHMENT_SERVABLE_MIME_TYPES else ATTACHMENT_FALLBACK_MIME
        ),
        # Defence in depth on the one response here that can carry a type the
        # caller did not choose: with the allowlist above, an unexpected mime
        # is served as opaque bytes, and nosniff stops a browser from
        # re-deciding that for itself. `tunnels/gateway.py` sets the same
        # header on this repo's other byte-serving surface.
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.post("/v1/desktop/attachments", response_model=CRUDResponse[StoredFile])
async def upload_attachment(
    request: Request,
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    origin_path: str | None = Form(default=None),
    kind: Literal["file", "image"] = Form(default="file"),
):
    """Store one composer attachment and return its digest-bearing reference.

    THE UPLOAD IS THE ONLY PATH THAT CARRIES THE BYTES, and it is deliberately
    NOT session-scoped: a composer stages a file before the conversation it
    will be sent to exists (the first message of a new chat), and the store is
    content-addressed and shared across conversations by design (the byte
    route beside this one states the same rule). ``session_id`` would be an
    existence check with nothing to check against.

    MULTIPART rather than base64 JSON: a 32 MB file is 43 MB of base64, and
    the control-frame limit (900 kB) is not a number this route may raise —
    the frame carries DIGESTS, never bytes.

    MIME COMES FROM THE BYTES (``sniff_document_mime``), never from the
    client's ``file.content_type``: the browser derives that from the
    extension, which is exactly the claim a renamed PDF has to survive. The
    sidecar keeps MIME and size only (contract amendment 7); ``name`` and
    ``origin_path`` ride this response and ``Prompt.files``, so a second
    upload of identical bytes cannot inherit an earlier chip's name.

    IDEMPOTENT by content digest: the store's own contract — the second write
    is a hash and a stat, and both sends get the same record.

    Refusals: an empty file is 400, over :data:`MAX_ATTACHMENT_UPLOAD_BYTES`
    is 413 (the cap matches Anthropic's request ceiling, the tightest native
    document limit), and a store write failure is 503 with the ladder's
    envelope. All three name the file: a chip that silently vanished is the
    class of defect this whole contract exists to remove.
    """
    from local_operator.i18n.keys import wire_errors_desktop as _wd
    from local_operator.session.attachments import (
        MAX_ATTACHMENT_UPLOAD_BYTES,
        AttachmentStore,
        sniff_document_mime,
    )

    display_name = name or (file.filename or "")
    # One byte over the cap is enough to answer 413; reading the whole upload
    # first would be the memory the cap exists to bound.
    raw = await file.read(MAX_ATTACHMENT_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(
            400,
            _wd.desktop_refusal(error=f"{display_name or 'the file'} is empty").envelope(
                code="attachment_empty"
            ),
        )
    if len(raw) > MAX_ATTACHMENT_UPLOAD_BYTES:
        raise HTTPException(
            413,
            _wd.desktop_refusal(
                error=(
                    f"{display_name or 'the file'} is larger than "
                    f"{MAX_ATTACHMENT_UPLOAD_BYTES // (1024 * 1024)} MB"
                )
            ).envelope(code="attachment_too_large"),
        )
    store = AttachmentStore()
    width: int | None = None
    height: int | None = None
    if kind == "image":
        allowed_image_mimes = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})

        def _normalize_and_store() -> tuple[Any, int | None, int | None, str | None]:
            from local_operator.imaging import bound_image_for_model
            from local_operator.media import sniff_image

            info = sniff_image(raw)
            if info is None or info.mime_type not in allowed_image_mimes:
                return None, None, None, "unsupported_image_type"
            try:
                bounded, wire_mime, _summary = bound_image_for_model(raw, info)
            except ValueError:
                return None, None, None, "invalid_image"
            if wire_mime not in allowed_image_mimes:
                return None, None, None, "unsupported_image_type"
            out_info = sniff_image(bounded)
            out_w = out_info.width if out_info is not None else info.width
            out_h = out_info.height if out_info is not None else info.height
            stored = store.put_bytes(bounded, wire_mime)
            return stored, out_w, out_h, None

        ref, width, height, err_code = await run_interactive(request, _normalize_and_store)
        if err_code is not None:
            raise HTTPException(
                400,
                _wd.desktop_refusal(error=err_code).envelope(code=err_code),
            )
    else:
        mime_type = sniff_document_mime(raw, display_name)
        ref = await run_interactive(request, store.put_bytes, raw, mime_type)
    if ref is None:
        raise HTTPException(
            503,
            _wd.desktop_refusal(
                error="the attachment store could not save the file; check free disk space"
            ).envelope(code="attachment_store_unavailable"),
        )
    return reply(
        StoredFile(
            digest=ref.digest,
            name=display_name or None,
            mime_type=ref.mime_type,
            bytes=ref.bytes,
            path=origin_path or None,
            stored_path=str(store.path_for(ref.digest)),
            width=width,
            height=height,
        )
    )


@router.get("/v1/desktop/sessions/{session_id}/attachments/{digest}/waveform")
async def attachment_waveform(session_id: str, digest: AttachmentDigest, request: Request):
    """Precomputed waveform peaks for one attachment: ``{version, bars, peaks}``.

    The audio surfaces' waveform source. Peaks are computed ONCE at artifact
    creation (``session.attachments.cache_media`` -> ``audiogen.peaks``: 240
    max-abs bars at 8 kHz mono, 0..1) and stored as the ``<digest>.peaks.json``
    sidecar beside the bytes. A missing legacy sidecar gets a bounded server
    repair off the event loop (8 MiB input, one decoder, 10-second deadline);
    successful repairs persist and failed attempts are cached. A render loop
    never decodes media. The server contract's v1 result carries no ``waveform`` field, so
    the sidecar is the default source and remains the source when a future
    server lane ships its own peaks.

    Shape and gates mirror the byte route beside it: the digest is the
    traversal gate (declared in the path — FastAPI refuses a non-matching
    shape before the handler runs, and trailing ``/waveform`` makes the two
    routes unambiguously distinct), the session id is the same existence
    check, and a digest held by another device answers the same 409
    ``attachment_on_peer`` the byte route does. A digest with no sidecar is an
    ordinary 404 when bounded recovery is unavailable or fails — and the
    surface paints its no-waveform state,
    exactly as a missing image degrades to a placeholder.

    ``no-store`` rides along with ``nosniff`` for the family's reason:
    everything under ``/v1/desktop/`` is bearer-gated session data, and a
    shared cache must not retain one user's media metadata.
    """
    async with errors(request):
        payload = await host(request).attachment_waveform(session_id, digest)
    return JSONResponse(
        payload,
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
    )


#: The closed query of the session notification-avatar route: exactly these two
#: names, each once, each from its own closed set. A frozen desktop<->core
#: contract (agent notification avatars, 2026-11-23); a widened query is a new
#: capability version, never a silently accepted parameter.
_SESSION_NOTIFICATION_AVATAR_QUERY = frozenset({"size", "theme"})
#: Developer-facing 422 diagnostics (the desktop main process is the only
#: caller and never shows them; the app's validation handler answers its own
#: catalogued sentence).
_SESSION_NOTIFICATION_AVATAR_DIAGNOSTICS = {
    "names": "Exactly size and theme are accepted",  # i18n: ignore protocol diagnostic
    "repeated": "Each parameter must appear once",  # i18n: ignore protocol diagnostic
    "size": "Input should be 64 or 256",  # i18n: ignore protocol diagnostic
    "theme": "Input should be 'light' or 'dark'",  # i18n: ignore protocol diagnostic
}


def _session_notification_avatar_query(request: Request) -> tuple[int, Literal["light", "dark"]]:
    """``(size, theme)`` from the closed query, or a 422 naming the offender."""
    query = request.query_params
    names = set(query)
    problem: tuple[str, str] | None = None
    if names != _SESSION_NOTIFICATION_AVATAR_QUERY:
        extra = sorted(names - _SESSION_NOTIFICATION_AVATAR_QUERY)
        missing = sorted(_SESSION_NOTIFICATION_AVATAR_QUERY - names)
        problem = (extra or missing)[0], "names"
    else:
        repeated = [name for name in sorted(names) if len(query.getlist(name)) != 1]
        if repeated:
            problem = repeated[0], "repeated"
        elif query["size"] not in ("64", "256"):
            problem = "size", "size"
        elif query["theme"] not in ("light", "dark"):
            problem = "theme", "theme"
    if problem is not None:
        name, kind = problem
        message = _SESSION_NOTIFICATION_AVATAR_DIAGNOSTICS[kind]
        raise RequestValidationError(
            [
                {
                    "type": "value_error",
                    "loc": ("query", name),
                    "msg": message,
                    "input": query.getlist(name) if name in names else None,
                }
            ]
        )
    return int(query["size"]), cast(Literal["light", "dark"], query["theme"])


@router.get(
    "/v1/desktop/sessions/{session_id}/notification-avatar",
    responses={
        200: {"content": {"image/png": {}}},
        304: {"description": "Not modified"},
        404: {"description": "Unknown session, no bound agent, or no usable agent picture"},
        422: {"description": "Query outside the closed set"},
        503: {"description": "Renderer busy (transient)"},
    },
)
async def session_notification_avatar(session_id: str, request: Request) -> Response:
    """The OS-banner image for a session bound to an agent with its own picture.

    Capability ``desktop_session_notification_avatar``. WHY: a banner about a
    session whose agent has a stored profile picture should read as "your
    agent is messaging you" rather than as a generic session notice, so the
    desktop main process (never the renderer, never a URL handed to the OS)
    fetches this ONE PNG -- the agent's picture circle-cropped with the Local
    Operator mark in the bottom-right badge, the Team Bridge banner's visual
    language minus its agent marker -- and passes it as the notification icon.

    Contract (frozen with the desktop half):

    * Closed query ``size=64|256`` and ``theme=light|dark``, each exactly once;
      anything else is a 422 before any disk read.
    * 404 with the ``agent_avatar`` refusal envelope (``not_found``) for an
      unknown session, a session with no bound agent, or an agent with no
      valid stored picture. There is deliberately no glyph fallback: the
      desktop's answer to a 404 is today's banner, unchanged.
    * ``ETag`` is derived from the agent picture's VERIFIED sha256 plus size
      and theme, so a picture change, or a theme flip, can never revalidate a
      stale composite; ``If-None-Match`` answers 304 without rendering.
    * The desktop waits at most its 250 ms budget for this (the Team Bridge
      pattern), so the render runs off the event loop under the shared,
      bounded renderer; overload is a transient 503 ``renderer_busy`` that the
      desktop treats like any other miss.

    Cache headers: the route sets ``no-cache`` (local data, revalidatable),
    but ``managed_desktop_boundary`` rewrites EVERY ``/v1/desktop/`` response to
    ``no-store``; that is the stricter of the two and is left to win -- the
    desktop's own in-memory cache keyed on the ETag is the only retention.
    """
    from local_operator import agent_avatar
    from local_operator.i18n.http import etag_matches
    from local_operator.team_bridge import notification_avatar as na

    size, theme = _session_notification_avatar_query(request)
    try:
        picture, sha = await host(request).agent_notification_picture(session_id)
    except KeyError:
        raise HTTPException(
            status_code=404, detail=agent_avatar.refusal_envelope(agent_avatar.NOT_FOUND)
        )
    # The composite's validator: same picture at another size or theme is a
    # different body, so both ride in the tag.
    tag = f"{sha}-notification-{size}-{theme}"
    headers = {
        "ETag": agent_avatar.etag(tag),
        "Cache-Control": "no-cache",
        "X-Content-Type-Options": "nosniff",
    }
    if etag_matches(request.headers.get("if-none-match", ""), tag):
        return Response(status_code=304, headers=headers)
    try:
        data = await na.render_agent_picture(picture, theme=theme, size=size)
    except na.RendererBusy:
        raise HTTPException(
            status_code=503,
            # The machine code IS the payload: only desktop main reads it
            # (it never shows this text), so no new user-facing copy.
            detail=_wd.desktop_refusal(error="renderer_busy").envelope(code="renderer_busy"),
        )
    except na.AvatarImageRejected:
        # Digest-verified but outside the decode ceilings (or not a PNG/JPEG):
        # for the banner that is the same as "no usable picture".
        raise HTTPException(
            status_code=404, detail=agent_avatar.refusal_envelope(agent_avatar.NOT_FOUND)
        )
    return Response(content=data, media_type="image/png", headers=headers)


@router.get("/v1/desktop/sessions/{session_id}/supplements/{digest}/document")
async def supplement_document(session_id: str, digest: AttachmentDigest, request: Request):
    """The assembled HTML document of one stored supplement component, as ``{html}``.

    The document (``docs/design/turn-supplements.md`` §2.6/§2.7) is assembled by
    ``supplements.document`` from the component blob this digest names and
    returned as JSON -- **never** a navigable ``text/html`` URL, because no host
    may point a frame at a URL (§4.1): the frame mounts these bytes at an opaque
    origin under the document's own meta CSP. The route is digest-only by
    construction: there is no caller-supplied path anywhere in the request, and
    ``digest`` reuses :data:`AttachmentDigest`, the traversal gate of the
    attachment route beside it (a non-matching path is a 422 before any handler
    code runs).

    Response headers are the executing-document family's (file-serving RFC D5):
    ``X-Content-Type-Options: nosniff`` and ``Cache-Control: no-store``. The
    digest-addressing would make an ``immutable`` cache semantically safe about
    the bytes, and it is still the wrong header: ``managed_desktop_boundary``
    applies ``no-store`` to everything under ``/v1/desktop/`` because these are
    bearer-gated session documents, and D5 names ``no-store`` for this family
    explicitly. The frame's own CSP rides INSIDE the document (the tunnel strips
    response headers; §2.7), so no policy depends on this response's headers --
    they are belt beside it.

    A digest held by another device is 409 ``attachment_on_peer`` (passed
    through by the error ladder); a missing or unassemblable blob is an ordinary
    404, and the frame-level fallback line is what the reader paints (§2.8).
    """
    async with errors(request):
        html = await host(request).supplement_document(session_id, digest)
    return JSONResponse(
        {"html": html},
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
    )


async def _claim_stt(
    request: Request, session_id: str, body: Prompt, *, replay: bool = False
) -> None:
    # Run only AFTER the local owner accepted the turn. The receipt store binds
    # once; failed bookkeeping can never turn an accepted send into a refusal.
    try:
        await run_interactive(
            request.app,
            receipts(request).claim_stt,
            session_id,
            body.stt_receipt_ids,
            replay=replay,
        )
    except Exception:  # noqa: BLE001
        logger.warning("could not bind desktop transcription receipt", exc_info=True)


@router.post(
    "/v1/desktop/sessions/{session_id}/messages", response_model=CRUDResponse[MessageAdmission]
)
async def prompt(session_id: str, body: Prompt, request: Request):
    """Admit ONE user turn, or refuse because this process is leaving.

    The refusal is the pool's door (``DesktopSessions.session``), which this
    route enters before it claims anything: it is the FIRST thing the handler
    does, before the receipt is claimed, and it covers ``admit_prompt``'s
    ``_ensure_bound`` (``session/attached.py``) — the one path in the desktop
    plane that can also START a session runtime, which is what ``warm``'s own
    gate exists to prevent (review round 1, MAJOR-2 measured this route
    answering 200 on a latched daemon while ``/warm`` answered 503 against the
    same process).

    The gate is at the DOOR rather than in this handler because this handler is
    one of fourteen that obtain a bridge, not the admission path itself (review
    round 2, MAJOR-1): see ``DesktopSessions.session`` for why the
    route-by-route question was the defect.

    NOT refused while the daemon is merely ANNOUNCED, which is why the gate is
    on the latch and not on the record: an announced daemon is still the only
    place its client can work (``server/retire.py``).
    """
    if session_id.startswith("cloud:"):
        from local_operator.server.routes.desktop_cloud_sessions import (
            proxy_cloud_prompt,
        )

        _txt = getattr(body, "text", None) or getattr(body, "message", "") or ""
        return await proxy_cloud_prompt(session_id, str(_txt))
    # THE ACKNOWLEDGEMENT GOES OUT BEFORE THE DOOR, AND THE OUTCOME FOLLOWS IT.
    # Both positions are the whole point of this handler:
    #
    # * BEFORE ``host(request).session(...)``, because that is what acquires a
    #   bridge, and a cold acquire waits on the bind lock behind any speculative
    #   warm the visible ``/watch`` lease armed — measured at ~1.0 s
    #   (``_BACKGROUND_YIELD_BUDGET_S``), which is exactly the case where a
    #   mounted viewer is waiting to be told something. The announcement takes no
    #   reference, builds nothing and can start nothing
    #   (``DesktopSessions.announce_admission``), is idempotent per request id, so
    #   the retry this route tolerates cannot announce twice, and declines on a
    #   latched daemon rather than contradicting the door's refusal.
    # * AND A REFUSAL RESOLVES IT, through the same reference-free path, because
    #   everything that can refuse this request — the door's dial, the owner's
    #   answer, the receipt journal's own conflicts — happens AFTER the
    #   acknowledgement is on the wire. Without the outcome frame the viewer (and
    #   every later viewer reading it from the replay) is left holding a promise
    #   that never resolves, while the caller learns what happened from a 5xx it
    #   may not even surface. The frame carries this request id, so the pair
    #   reads as one submit.
    #
    # THE SPECULATIVE WARM PUBLISHES NEITHER. A visible ``/watch`` lease arms a
    # warm of its own, and that spawn races this route's engage; only the submit
    # path owns the request, so only it acknowledges and only it resolves — which
    # is what keeps each frame to one per submit rather than one per racing path.
    #
    # THE WHOLE BODY SITS INSIDE ``errors(request)`` so a store failure on the
    # way in is classified by the same ladder as one on the way through: the
    # announcement is the first thing the handler does, and it must not be the
    # one step that answers a bare 500 (review round 1, R6-note).
    async with errors(request):
        # Durable one-way Guard work seal: refuse new turns before announcing admission.
        from local_operator.guard.session_scope import is_session_sealed

        if await run_interactive(
            request.app, is_session_sealed, request.app.state.config_manager.config_dir, session_id
        ):
            raise HTTPException(
                409,
                {
                    "code": "session_guard_sealed",
                    "text": (
                        "This Guard work session is finished and read-only. "
                        "Start a new session to continue."
                    ),
                },
            )
        announced = await host(request).announce_admission(
            session_id, request_id=body.request_id, mode=body.mode
        )
        # Optional caller-supplied outcome tracker (used by live voice admission
        # timeout rollback so an outer ``asyncio.wait_for`` cancellation knows
        # whether a viewer acknowledgement was published and remains unresolved).
        admission_outcome = getattr(request.state, "_admission_outcome", None)
        if isinstance(admission_outcome, dict):
            admission_outcome["announced"] = announced
            admission_outcome["mode"] = body.mode
            admission_outcome["admitted"] = False
            admission_outcome["failed_announced"] = False
        #: Whether the owner ADMITTED the turn. From that moment the request is
        #: the owner's: a later failure in this same request — recording the
        #: receipt, refreshing the watch lease — is not a refusal of the
        #: admission, and publishing one as ``admission.failed`` would tell every
        #: viewer the text was dropped while the turn is running. The
        #: acknowledgement resolves through the turn's own frames instead.
        admitted = False
        bridge: Any | None = None
        acquire_ms: float | None = None
        admit_ms: float | None = None
        receipt_ms: float | None = None
        cold_queued_flag = 0
        try:
            try:
                # Ordinary local prompts take the inbox-first cold queue or
                # the busy spool, neither of which needs display attachment at
                # bridge acquisition. ``control_only=True`` skips ONLY
                # ``acquire``'s ``attach_existing`` dial to any published runtime
                # record (a prewarmed but still-booting record otherwise costs
                # seconds or a failed dial BEFORE the cold queue can run).
                # Lookup, draft refusal, daemon-retire gate and reference
                # lifetime are unchanged, and warm/ready admission still binds
                # in ``admit_prompt``'s ``_ensure_bound``. Steer/audio/pinned
                # delivery keep the existing ``join_warm`` acquisition.
                from local_operator.session.runtime.inbox import live_inbox_owner

                pool = host(request)
                root = store_root(request)
                t_acquire = time.monotonic()
                # Compute ONCE before pool.session(...) and use for BOTH door
                # acquisition mode and _queue_cold_first_prompt so door and
                # helper can never drift. Non-empty follow-ups and pre-binding /
                # attachment sessions keep origin/main's normal join_warm +
                # attach_existing acquisition and direct admit_prompt (with
                # team/attachment restoration).
                cold_eligible_conversation = (
                    await _cold_queue_session_eligible(root, session_id, body, target=request)
                    if isinstance(pool, DesktopSessions)
                    else False
                )
                live_owner_at_door = (
                    await run_open_meta(request, live_inbox_owner, root, session_id)
                    if cold_eligible_conversation
                    else None
                )
                control_only_acquire = cold_eligible_conversation and live_owner_at_door is None
                session_cm = (
                    pool.session(
                        session_id,
                        control_only=control_only_acquire,
                        join_warm=not control_only_acquire,
                    )
                    if isinstance(pool, DesktopSessions)
                    else pool.session(session_id)
                )
                try:
                    async with session_cm as bridge:
                        acquire_ms = round((time.monotonic() - t_acquire) * 1000.0, 1)
                        admit_callback_ms = 0.0

                        async def admit(inline_ui: bool):
                            nonlocal admitted, admit_ms, admit_callback_ms, cold_queued_flag
                            assert bridge.remote is not None
                            t_admit_cb = time.monotonic()
                            try:
                                # A BRAND-NEW EMPTY LOCAL CHAT'S FIRST PROMPT IS MADE
                                # DURABLE HERE, NOT HELD ACROSS THE COLD BOOT. The
                                # blocking admit below awaits the full engage/sync
                                # envelope; on a loaded host that outlasts the client's
                                # deadline and loses the message (and its screenshot).
                                # This narrow path writes the same inbox row the busy
                                # path writes, warms in the background and answers
                                # "queued" immediately. Anything not exactly this shape
                                # — and any staging/spool failure — returns None and
                                # falls through to today's admission unchanged.
                                cold_queued = await _queue_cold_first_prompt(
                                    request,
                                    session_id,
                                    body,
                                    bridge,
                                    inline_ui=inline_ui,
                                    cold_eligible_conversation=cold_eligible_conversation,
                                )
                                if cold_queued is not None:
                                    cold_queued_flag = 1
                                    admit_ms = round((time.monotonic() - t_admit_cb) * 1000.0, 1)
                                    # A durable row + owed turn is the owner's from here,
                                    # exactly like an admitted/queued busy message: do
                                    # not publish ``admission.failed`` for it.
                                    admitted = True
                                    if isinstance(admission_outcome, dict):
                                        admission_outcome["admitted"] = True
                                    return cold_queued
                                # A PEER'S CONVERSATION KEEPS ITS PICTURES VISIBLE HERE: the
                                # owner externalises the payload into ITS store, so the row
                                # carries a digest this device could not resolve (§§2.2).
                                # ``prepare_peer_images`` bounds each image exactly as the
                                # owner will, stages THOSE bytes, and returns the list to
                                # admit — the owner journals what it receives, so sending
                                # anything else is the defect. Local sessions are untouched.
                                raw_images = [image.model_dump() for image in body.images]
                                if (
                                    raw_images
                                    and getattr(bridge, "remote_row", None) is not None
                                    and any(
                                        img.get("digest") and not img.get("data_b64")
                                        for img in raw_images
                                    )
                                ):
                                    from local_operator.session.attached import (
                                        _hydrate_image_refs_inline,
                                    )

                                    raw_images = await _hydrate_image_refs_inline(
                                        raw_images, root=store_root(request)
                                    )
                                images = await bridge.prepare_peer_images(raw_images)
                                detail, duplicate = await bridge.remote.admit_prompt(
                                    body.text,
                                    command_id=body.request_id,
                                    images=images,
                                    # Documents ride as REFERENCES and are resolved by the
                                    # OWNER (its store holds them for a local session).
                                    # A peer owner is refused on this side before the frame
                                    # is sent — ``admit_prompt`` raises
                                    # ``RemoteDocumentUnsupported`` (contract amendment 2).
                                    files=[reference.model_dump() for reference in body.files],
                                    # Recordings travel UNSTAGED, deliberately: the peer
                                    # image stage exists so the SENDER's viewer can resolve
                                    # the digest the owner journals, and v1 has no audio
                                    # rendering surface on either side of a peer send —
                                    # `prepare_peer_audio` would stage bytes nothing reads.
                                    # The owner's own ingest sniffs and externalises them
                                    # exactly as it does for a local send.
                                    audio=[block.model_dump() for block in body.audio],
                                    steer=body.mode == "steer",
                                    # Silent input metadata, omitted from the attach frame
                                    # when absent (``admit_prompt`` drops the None keys), so
                                    # a legacy-sender frame stays byte-identical and an
                                    # owner from before the carriage never sees the keys.
                                    input_mode=body.input_mode,
                                    input_path=body.input_path,
                                    # On-screen turn: True only for an admission from
                                    # Local Operator Computer's own surface (the
                                    # Option+Space HUD's live voice loopback); omitted
                                    # from the frame when False like the keys above.
                                    on_screen=body.on_screen,
                                    # Busy-send delivery mode, omitted from the attach frame
                                    # when absent/``steer`` (``admit_prompt`` drops it), so a
                                    # legacy-sender frame stays byte-identical and an owner
                                    # from before the modes never sees the key.
                                    delivery=body.delivery,
                                    **inline_ui_opt_in(inline_ui),
                                    # Live voice's short owner-ACK budget: a per-request
                                    # override only ``desktop_voice._admit`` sets (and
                                    # always clears) around THIS admission. Absent for
                                    # every other caller, who keep the generic 15 s
                                    # ``attach_client.ACK_TIMEOUT_S``; never a frame key.
                                    **admission_ack_budget(request),
                                )
                                admit_ms = round((time.monotonic() - t_admit_cb) * 1000.0, 1)
                                admitted = True
                                if isinstance(admission_outcome, dict):
                                    admission_outcome["admitted"] = True
                                try:
                                    if body.mode == "steer" and not duplicate:
                                        # Forward mid-turn steers directly to any live
                                        # non-terminal ComputerUseWorker owned by this session
                                        # strictly AFTER owner admission succeeds (and only on
                                        # a non-duplicate admission), so failed 503/409
                                        # admissions and idempotent replays never mutate worker
                                        # generation/trajectory or emit duplicate SSE events.
                                        from local_operator.computer_use.worker import (
                                            find_active_workers_for_session,
                                        )

                                        for (
                                            worker_ctrl,
                                            worker_rec,
                                        ) in find_active_workers_for_session(session_id):
                                            try:
                                                await worker_ctrl.steer(
                                                    worker_rec.worker_id,
                                                    command="instruct",
                                                    instruction=body.text,
                                                )
                                                announce_steer = getattr(
                                                    pool, "announce_computer_worker_steered", None
                                                )
                                                if callable(announce_steer):
                                                    res = announce_steer(
                                                        session_id,
                                                        worker_id=worker_rec.worker_id,
                                                        generation=worker_rec.generation,
                                                        request_id=body.request_id,
                                                    )
                                                    if inspect.isawaitable(res):
                                                        await res
                                            except Exception:  # noqa: BLE001
                                                logger.debug(
                                                    "direct computer worker steer skipped for %s",
                                                    worker_rec.worker_id,
                                                    exc_info=True,
                                                )
                                    if (
                                        body.stt_receipt_ids
                                        and getattr(bridge, "remote_row", None) is None
                                    ):
                                        await _claim_stt(request, session_id, body)
                                    # Admission can bind a cold viewer while an event
                                    # subscription is already open. Apply its still-live
                                    # lease in the background so HTTP 200 never stalls up
                                    # to 5 s waiting for a watch-ack round trip.
                                    pending_watch = _schedule_bridge_refresh_watch(bridge)
                                    if pending_watch is not None:
                                        await pending_watch
                                    _bump_list_epoch(pool)
                                except Exception:  # noqa: BLE001 — runtime already owns this turn
                                    logger.warning(
                                        "post-admission tail failed for %s after owner admission",
                                        body.request_id,
                                        exc_info=True,
                                    )
                                return {
                                    "status": "admitted",
                                    "command_id": body.request_id,
                                    "duplicate": duplicate,
                                    "detail": detail,
                                }
                            finally:
                                admit_callback_ms = (time.monotonic() - t_admit_cb) * 1000.0
                                if admit_ms is None:
                                    admit_ms = round(admit_callback_ms, 1)

                        t_receipt = time.monotonic()
                        result = await receipts(request).run_prompt(
                            session_id + ":" + body.request_id,
                            body.model_dump(),
                            admit,
                        )
                        receipt_ms = round(
                            max(0.0, (time.monotonic() - t_receipt) * 1000.0 - admit_callback_ms),
                            1,
                        )
                        if admit_ms is None:
                            admit_ms = 0.0
                        # A cached admission (including a prior busy spool) skips
                        # the callback. Repair only its unfinished local handoff.
                        if (
                            result.get("replayed")
                            and body.stt_receipt_ids
                            and getattr(bridge, "remote_row", None) is None
                        ):
                            await _claim_stt(request, session_id, body, replay=True)
                        return reply(result)
                finally:
                    if acquire_ms is None:
                        acquire_ms = round((time.monotonic() - t_acquire) * 1000.0, 1)
            except ConnectionError as error:
                # THE OWNER IS ALIVE AND DID NOT ACKNOWLEDGE IN TIME: QUEUE, NEVER
                # REFUSE. Both busy arms land here -- ``RuntimeUnresponsiveError``
                # from the control attach and an ``OwnerAckTimeout`` from the
                # admission frame -- and before this the operator's message was
                # answered ``runtime_busy`` and, once the renderer's resends were
                # spent, dropped (2026-11-04: two messages to a busy Aida never
                # reached the transcript). See :func:`_queue_or_refuse` for
                # when queueing is honest and why it is at-most-once.
                if not _owner_busy(error):
                    raise
                # The receipt callback must not close over the exception target
                # Python clears at the end of an except block.
                busy_error = error
                spool_callback_ms = 0.0

                async def spool(inline_ui: bool) -> dict[str, Any]:
                    nonlocal spool_callback_ms, admit_ms
                    t_spool = time.monotonic()
                    try:
                        result = await _queue_or_refuse(
                            request,
                            session_id,
                            body.model_copy(update={"inline_ui": inline_ui}),
                            busy_error,
                            bridge=bridge,
                        )
                        # Only a live LOCAL inbox can return a queued receipt.
                        if body.stt_receipt_ids:
                            await _claim_stt(request, session_id, body)
                        return result
                    finally:
                        spool_callback_ms = (time.monotonic() - t_spool) * 1000.0
                        admit_ms = round(spool_callback_ms, 1)

                t_spool_receipt = time.monotonic()
                queued = await receipts(request).run_prompt(
                    session_id + ":" + body.request_id, body.model_dump(), spool
                )
                receipt_ms = round(
                    max(0.0, (time.monotonic() - t_spool_receipt) * 1000.0 - spool_callback_ms),
                    1,
                )
                if admit_ms is None:
                    admit_ms = 0.0
                # A queued message is the owner's from here, exactly like an
                # admitted one: publishing ``admission.failed`` would tell every
                # viewer the text was dropped while it is in the owner's inbox.
                admitted = True
                if isinstance(admission_outcome, dict):
                    admission_outcome["admitted"] = True
                if (
                    queued.get("replayed")
                    and queued.get("status") == "queued"
                    and body.stt_receipt_ids
                ):
                    await _claim_stt(request, session_id, body, replay=True)
                _bump_list_epoch(host(request))
                return reply(queued)
        except BaseException as error:
            # ``announced`` rather than an unconditional publish: a request this
            # host never acknowledged (no resident viewer, a latched daemon, an
            # unknown session) owes no outcome, and publishing one would invent a
            # failure for a submit nobody was told about. ``not admitted`` for the
            # mirror-image reason: a request the owner DID take is the turn's, and
            # the turn is what resolves it.
            if announced and not admitted and _refusal_resolves_the_acknowledgement(error):
                await host(request).announce_admission_failure(
                    session_id,
                    request_id=body.request_id,
                    mode=body.mode,
                    detail=_admission_failure_detail(error),
                )
                if isinstance(admission_outcome, dict):
                    admission_outcome["failed_announced"] = True
            raise
        finally:
            # Bounded scalar stage breakdown for ``desktop-interactions.log``
            # (``cold_queued`` is 0/1 int because ``interaction_timing.annotate``
            # intentionally drops bool values).
            send_fields: dict[str, Any] = {
                "session": session_id,
                "cold_queued": cold_queued_flag,
            }
            if receipt_ms is not None:
                send_fields["receipt_ms"] = round(receipt_ms, 1)
            if acquire_ms is not None:
                send_fields["acquire_ms"] = round(acquire_ms, 1)
            if admit_ms is not None:
                send_fields["admit_ms"] = round(admit_ms, 1)
            interaction_timing.annotate(getattr(request, "scope", None), send_fields)


def desktop_viewer_must_submit(receipt_type: Any) -> bool:
    """Whether THIS route owes the request a slash receipt carries.

    The receipt vocabulary is shared with the runtime and the ownership rule is
    one predicate — :func:`runtime_must_complete`: the RUNTIME submits the
    request only when the dialing client did NOT declare that receipt type as
    its own. The desktop viewer is a DECLARING client — ``AttachedSession``
    dials with ``slash_consumers=list(ATTACHED_SLASH_CONSUMERS)`` on every
    surface, ``desktop`` included — so for the receipts in that vocabulary the
    runtime deliberately stands down, and the submit is this host's job.

    MEMBERSHIP COMES FIRST, and that clause is load-bearing rather than
    decorative: ``runtime_must_complete`` answers False both for "the client
    declared this type" and for "this is not an action receipt at all", so the
    bare inversion would claim every notice — including one carrying no request —
    as this host's to complete.

    THE ASSUMPTION, now readable rather than assumed: this host claims the WHOLE
    vocabulary because the client it serves declares the whole list. It reads
    that declaration — ``session/attached.py::ATTACHED_SLASH_CONSUMERS``, the
    value ``AttachedSession`` actually dials with — rather than the vocabulary
    itself, so the second half of the predicate decides something: a client kind
    that declared a SUBSET would have this host stand down for the types it did
    not declare, instead of racing the runtime into two user turns from one
    command. "The declaration covers the vocabulary" is pinned by a guard file
    (``tests/unit/server/test_desktop_goal_admission.py``), so a narrowing edit
    fails a test rather than double-submitting.

    The function-local import is what keeps the drift guard honest: the tuple is
    read AT CALL TIME, so a test that extends the vocabulary watches this answer
    change, where a module-level binding would freeze the answer it set out to
    check.

    NOT THE TUI'S FULL RULE, deliberately. The TUI also completes a TYPELESS
    legacy goal receipt (``tui/app.py``'s ``legacy_goal``: an older owner that
    reported ``stored`` and never admitted the turn). This host cannot: a
    receipt with no ``type`` is not in the vocabulary, no declaration covers it,
    and the runtime a desktop session talks to is never older than the client
    that spawned it.
    """
    from local_operator.session.attached import ATTACHED_SLASH_CONSUMERS
    from local_operator.session.runtime.types import (
        SLASH_ACTION_RECEIPTS,
        runtime_must_complete,
    )

    # The two halves of the one rule, read in the order that makes them true:
    # the type is an action receipt, and this host's client DECLARED it (so the
    # runtime stood down and the submit is ours). They coincide today because
    # the declaration IS the vocabulary; both are stated because a change to
    # either half has one place to be made and one test to fail.
    return receipt_type in SLASH_ACTION_RECEIPTS and not runtime_must_complete(
        receipt_type, ATTACHED_SLASH_CONSUMERS
    )


_MODEL_NON_SWITCH_SUBCOMMANDS = frozenset(
    {"saved", "default", "list", "status", "clear", "reset", "--all"}
)
_EFFORT_NON_SWITCH_SUBCOMMANDS = frozenset({"status", "show", "list"})
_FAST_SWITCH_TOKENS = frozenset({"on", "off", "true", "false"})


def _is_deferrable_setting_switch(command: str, args: str) -> bool:
    """Whether ``/command args`` is a setting-switch mutation eligible for fast deferral.

    Read-only or config-persisting forms (e.g. ``/model saved``, ``/model
    default``, ``/effort status``, ``/fast status``) stay synchronous on the
    owner so their exact reply text is preserved.
    """
    trimmed = (args or "").strip()
    if not trimmed:
        return False
    first = trimmed.split(None, 1)[0].lower()
    if command == "model":
        return first not in _MODEL_NON_SWITCH_SUBCOMMANDS
    if command == "effort":
        return first not in _EFFORT_NON_SWITCH_SUBCOMMANDS
    if command == "fast":
        return first in _FAST_SWITCH_TOKENS
    return False


def _parse_cold_setting_switch(command: str, args: str) -> tuple[str, Any, str | None] | None:
    """Parse ``(kind, value, effort)`` for cold ``SettingsApplier`` delegation, or ``None``."""
    parts = (args or "").strip().split()
    if not parts:
        return None
    if command == "model":
        if len(parts) > 2:
            return None
        return ("model", parts[0], parts[1].lower() if len(parts) == 2 else None)
    if command == "effort":
        if len(parts) != 1:
            return None
        return ("effort", parts[0].lower(), None)
    if command == "fast":
        if len(parts) != 1:
            return None
        token = parts[0].lower()
        if token not in _FAST_SWITCH_TOKENS:
            return None
        return ("fast", token in {"on", "true"}, None)
    return None


def _resolved_model_selector(candidate: str | None) -> str | None:
    """Return a well-formed ``provider/model_id`` selector, or ``None``.

    ``BridgeDriver.current()`` returns ``Current(model="/")`` on a fresh
    unconfigured install where neither the session nor ``config.yml`` specifies
    a default model. Passing ``"/"`` to ``_validate_model`` would refuse valid
    ``/effort`` picks as ``model_unknown: "/"``, so any candidate missing either
    side of ``/`` is treated as unresolved.
    """
    if not candidate:
        return None
    provider, sep, model_id = candidate.partition("/")
    if not sep or not provider.strip() or not model_id.strip():
        return None
    return f"{provider.strip()}/{model_id.strip()}"


def _cold_queued_command_payload(
    command_name: str,
    session_id: str,
    kind: str,
    slot: Mapping[str, Any],
    request_id: str,
) -> dict[str, Any]:
    """Build the immediate ``CommandReceipt`` payload for a queued cold setting switch."""
    intent_id = f"{session_id}:{kind}:{slot.get('generation', 0)}"
    queued_outcome = SlashResult(
        kind="notice",
        text="queued",
        style="info",
        data={
            "queued": True,
            "request_id": request_id,
            "intent_id": intent_id,
        },
    )
    return {
        "command": command_name,
        "result": queued_outcome.model_dump(mode="json"),
    }


def _has_runtime_record(root: pathlib.Path, session_id: str) -> bool:
    """Whether a live PID or non-stale discovery record exists for ``session_id``.

    Guards cold ``SettingsApplier`` delegation so sessions with an existing
    (possibly mute/busy or freshly gone) runtime record keep the exact owner
    dial + ``503 runtime_busy`` / ``runtime_unreachable`` classification.
    """
    from local_operator.mobile import attach_client
    from local_operator.session.runtime import registry

    record, owner_pid = attach_client.find_runtime_record(root, session_id)
    if record is not None or owner_pid is not None:
        return True
    try:
        for rec, state in registry.scan(root, check_zombie=False, reap=False):
            if getattr(rec, "session_id", None) == session_id and state != "stale":
                return True
    except OSError:
        pass
    return False


def _route_shared_slash_supports_defer(remote: Any) -> bool:
    """Whether ``remote.route_shared_slash`` accepts ``defer_ok`` and ``request_id``."""
    method = getattr(remote, "route_shared_slash", None)
    if not callable(method):
        return False
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return "defer_ok" in params and "request_id" in params


@router.post(
    "/v1/desktop/sessions/{session_id}/commands", response_model=CRUDResponse[CommandReceipt]
)
async def command(session_id: str, body: Command, request: Request):
    """Run ONE slash command, or refuse because this process is leaving.

    Refused by the pool's door (``DesktopSessions.session``) for the same reason
    as ``prompt`` and at the same seam, and here it matters twice:
    ``bridge.remote.bind_runtime()`` below is an explicit ``_ensure_bound``, so a
    latched daemon would start a runtime for a command alone. The door runs
    before the receipt is claimed, so a refused command leaves no receipt row for
    the client's retry against the successor to trip over.
    """
    # These private verbs inherit /goal's authorization, sealed-session guard
    # and receipt journal. Never send their arguments to a prose slash command.
    goal_receipt = GOAL_CONTROL_RECEIPTS.get(body.command)
    if goal_receipt and (body.images or body.bridge_ack):
        raise HTTPException(422, {"code": "goal_invalid"})
    spec = slash_command_for("/goal" if goal_receipt else "/" + body.command.removeprefix("/"))
    if spec is None or not spec.desktop_destination:
        raise HTTPException(422, _wd.unknown_command().envelope())
    if _is_deferrable_setting_switch(spec.name, body.args):
        interaction_timing.note_pick(request, spec.name)
    if spec.name == "credential" and body.args:
        # The ONE command whose trailing text this route REFUSES rather than
        # consumes, because the secret is entered in the masked form. Left as its
        # own check because the sentence is about the FORM, not about a shape
        # `command_argument_refusal` validates.
        #
        # It is NOT a row the admission rule calls prose, and that is the half
        # this comment used to get wrong: the registry publishes
        # `argument_shape=ANY` for it, so the messages endpoint reads a
        # whole-draft `/credential <secret>` as the command and answers 422 too.
        # The two 422s are one policy — the text belongs to the masked form —
        # and the registry's `ANY` is what keeps the secret out of a paid turn
        # for a client whose command surface is off and which therefore plans
        # every draft as `send`.
        raise HTTPException(422, _wd.masked_credential_form().envelope())
    if spec.name == "session" and body.args.strip() == SESSION_COPY_FLAG:
        # Beside `/credential` because it is the same kind of refusal: a sentence
        # naming where the gesture works, not a shape check. Forwarding it would
        # open the view and silently drop `--copy` (`native_action` has no
        # `session` branch), the `/compact hello` class. The copy is a terminal
        # gesture (decision D3); any other `/session` text forwards as before.
        raise HTTPException(
            422,
            _wd.session_copy_terminal_only(flag=SESSION_COPY_FLAG).envelope(),
        )
    refusal = command_argument_refusal(spec, body.args)
    if refusal is not None:
        # ONE derivation with the messages endpoint's admission test: the shape
        # validators live in `slash_commands` beside the registry, so the route
        # cannot start refusing text the admission rule accepts (or the reverse)
        # — the `/mcp logout` / `/login openai` class where a control was accepted
        # as a message while the route would still have run it.
        raise HTTPException(422, refusal)
    if spec.name not in (
        "guard",
        "help",
        "session",
        "new",
        "fork",
        "status",
        "cost",
        "context",
        "exit",
        "quit",
        "export",
    ):
        from local_operator.guard.session_scope import is_session_sealed

        if await run_interactive(
            request.app, is_session_sealed, request.app.state.config_manager.config_dir, session_id
        ):
            raise HTTPException(
                409,
                {
                    "code": "session_guard_sealed",
                    "text": (
                        "This Guard work session is finished and read-only. "
                        "Start a new session to continue."
                    ),
                },
            )
    pool = host(request)
    async with errors(request), pool.session(session_id) as bridge:
        receipt_key = session_id + ":" + body.request_id
        is_native_only = (
            (spec.name == "team" and (body.args == "chart" or body.args.startswith("chart ")))
            or (
                spec.name == "approvals"
                and (body.args == "default" or body.args.startswith("default "))
            )
            or spec.name not in OWNER_COMMANDS
            or (
                not body.args
                and spec.name
                in {"rename", "model", "effort", "fast", "approvals", "team", "agent", "loop"}
            )
        )
        deferrable = (
            not is_native_only
            and _is_deferrable_setting_switch(spec.name, body.args)
            and not body.bridge_ack
            and not body.images
        )
        # On genuinely cold local sessions (no bound owner AND no live/stale
        # runtime record on disk) with a configured SettingsApplier, run the
        # replay-before-validation check, ``seen_request`` guard, and offline
        # model/effort/fast validation BEFORE claiming ``DesktopReceipts`` so a
        # 422 or 409 refusal never strands an unfinished ``NULL`` receipt row.
        applier = getattr(request.app.state, "settings_applier", None) or getattr(
            request.app.state, "settings_intents", None
        )
        cold_submit: tuple[Any, str, Any, str | None, Any] | None = None
        if (
            deferrable
            and applier is not None
            and bridge.remote is not None
            and bool(getattr(bridge.remote, "is_cold", False))
            and getattr(bridge, "remote_row", None) is None
        ):
            parsed = _parse_cold_setting_switch(spec.name, body.args)
            if (
                parsed is not None
                and not await run_interactive(request.app, receipts(request).recorded, receipt_key)
                and not await run_interactive(
                    request.app, _has_runtime_record, store_root(request), session_id
                )
            ):
                from local_operator.model.effort import TIER_EFFORTS
                from local_operator.server.routes import desktop_settings_intents
                from local_operator.server.utils.settings_intents import (
                    ACTIVE_STATES,
                    Current,
                )

                kind, value, effort_arg = parsed
                existing = (await applier.snapshot(session_id)).get(session_id, {})
                replay = existing.get(kind)
                if replay is None or replay.get("request_id") != body.request_id:
                    seen_fn = getattr(applier, "seen_request", None)
                    if seen_fn is not None and await seen_fn(session_id, body.request_id):
                        raise desktop_settings_intents._generation_moved()
                if replay is not None and replay.get("request_id") == body.request_id:
                    # Replay precedes catalogue/target validation (matching
                    # ``desktop_settings_intents.submit_settings_intent``): a
                    # cached row disappearing after durable admission must not
                    # turn a retry into a refusal.
                    return reply(
                        _cold_queued_command_payload(
                            spec.name, session_id, kind, replay, body.request_id
                        )
                    )
                try:
                    current = await applier.driver.current(session_id)
                except Exception:  # noqa: BLE001 — validate what we can without a reading
                    current = Current()
                model_slot = existing.get("model")
                raw_target = (
                    str(model_slot["value"])
                    if model_slot and model_slot.get("state") in ACTIVE_STATES
                    else current.model
                )
                target = _resolved_model_selector(raw_target)
                if kind == "model":
                    await desktop_settings_intents._validate_model(
                        str(value), effort_arg, executors=request.app
                    )
                elif kind == "effort":
                    if target is not None:
                        await desktop_settings_intents._validate_model(
                            target, str(value), executors=request.app
                        )
                    elif str(value) not in TIER_EFFORTS:
                        raise HTTPException(
                            422,
                            _wd.effort_not_in_levels(
                                model=spec.name,
                                levels=", ".join(TIER_EFFORTS),
                                effort=str(value),
                            ).envelope(code="effort_unsupported"),
                        )
                elif kind == "fast" and value is True:
                    if target is not None:
                        await desktop_settings_intents._validate_fast(target, executors=request.app)
                cold_submit = (applier, kind, value, effort_arg, current.of(kind))

        async def execute():
            if is_native_only:
                return {"command": spec.name, "result": native_action(spec, session_id, body.args)}
            if cold_submit is not None:
                from local_operator.server.utils.desktop_receipts import Unclaimed
                from local_operator.server.utils.settings_intents import RequestReplaced

                cold_applier, kind, value, effort_arg, base = cold_submit
                try:
                    _created, slot, _slots = await cold_applier.submit(
                        session_id,
                        kind=kind,
                        value=value,
                        effort=effort_arg if kind == "model" else None,
                        request_id=body.request_id,
                        base=base,
                    )
                except RequestReplaced:
                    # Release the unfinished receipt claim inside the journal's
                    # lock so a concurrent superseding race never strands a NULL row.
                    raise Unclaimed({"__generation_moved__": True}) from None
                _bump_list_epoch(pool)
                return _cold_queued_command_payload(
                    spec.name, session_id, kind, slot, body.request_id
                )
            assert bridge.remote is not None
            await bridge.remote.bind_runtime()
            pending_watch = _schedule_bridge_refresh_watch(bridge)
            if pending_watch is not None:
                await pending_watch
            # THE THIRD DOOR, AND THE ONE THAT ALREADY BOUNDS ON THIS SIDE:
            # ``decode_images`` IS the owner's ingest (``image_blocks``), so the
            # blocks sent here are the bytes the owner journals — whether the
            # RUNTIME completes the command's receipt for itself
            # (``serving.slash_images``: "the owner completes them through normal
            # admission, including images") or this host re-admits it below with
            # the same bounded bytes. Only the write is owed, and it is owed
            # before the call: the owner can journal the row while this request
            # is still in flight.
            slash_images = await decode_images(body.images, request)
            await bridge.stage_ingested_images(
                [{"data_b64": block.data, "mime_type": block.mime_type} for block in slash_images]
            )
            # ``bridge_ack`` rides only when set (team-bridge-egress.md: "bridge_ack"):
            # an unmarked command keeps the pre-taint call shape, so a remote
            # whose ``route_shared_slash`` predates the keyword is not handed a
            # TypeError for every ordinary slash. Omitting it is the fail-closed
            # default — the owner reads absence as "not acknowledged" and still
            # refuses a loosening ``approvals auto`` for a latched conversation.
            if body.bridge_ack:
                outcome = await bridge.remote.route_shared_slash(
                    spec.name, body.args, images=slash_images, bridge_ack=True
                )
            elif deferrable and _route_shared_slash_supports_defer(bridge.remote):
                # Live/bound model, effort, and fast switches ride the runtime's
                # ``switch_chain`` with ``defer_ok=True`` so busy turns ACK
                # ``queued`` in milliseconds without bypassing ``require_owner_provider``
                # admission (which runs inside ``route_shared_slash`` before send).
                outcome = await bridge.remote.route_shared_slash(
                    spec.name,
                    body.args,
                    images=slash_images,
                    defer_ok=True,
                    request_id=body.request_id,
                )
            else:
                outcome = await bridge.remote.route_shared_slash(
                    body.command if goal_receipt else spec.name, body.args, images=slash_images
                )
            if goal_receipt:
                # An older owner may return a noop, or a different receipt. No
                # native fallback and no submit unless the exact Start succeeded.
                control = SlashResult.model_validate(outcome or {})
                payload = goal_control_payload(body.command, body.args)
                if control.kind != "error" and (
                    control.kind != "notice"
                    or control.style != "info"
                    or control.data.get("type") != goal_receipt
                    or payload is None
                    or (
                        body.command == "goal-start"
                        and (control.data.get("request"), control.data.get("stored"))
                        != (payload[1], payload[1])
                    )
                ):
                    control = SlashResult(kind="error", data={"code": "goal_edit_unavailable"})
                if control.kind == "error" or body.command != "goal-start":
                    _bump_list_epoch(pool)
                    return {"command": body.command, "result": control.model_dump(mode="json")}
            elif outcome is None or outcome.get("kind") == "noop":
                return {"command": spec.name, "result": native_action(spec, session_id, body.args)}
            outcome = SlashResult.model_validate(outcome)
            if spec.name == "rename" and outcome.kind != "error":
                # A manual rename can land on a TUI-owned session (no run/mobile
                # record) or race the title sidecar; ring the doorbell on an
                # already-running feed without constructing an idle one.
                desktop_feed = getattr(request.app.state, "desktop_feed", None)
                invalidate = getattr(desktop_feed, "invalidate_catalogue", None)
                if callable(invalidate):
                    invalidate()
            result = outcome.model_dump(mode="json")
            if outcome.kind == "error" and outcome.data.get("code") in {
                "loop_invalid",
                "loop_busy",
                # The third loop refusal: `/loop --clear` while the driver RUNS.
                # It rode a 200 error receipt before, so a client that reads the
                # status could not tell the refusal from a success — on the very
                # surface the flag exists for (round 1, reviewer MINOR-4). It
                # takes the 409 arm with its siblings' `outcome.text`, the
                # sentence that names `/loop --stop`.
                "loop_running",
            }:
                raise HTTPException(
                    422 if outcome.data["code"] == "loop_invalid" else 409, outcome.text
                )
            consumed = outcome.data.get("request", "")
            # The receipt's typed discriminator is the ONLY thing that decides
            # whether a request still needs a home — the runtime returns
            # attachment metadata for an attach and the goal text for a goal,
            # never a started turn — and it is read through the shared
            # vocabulary so a newly declared receipt cannot be missed here.
            # See ``desktop_viewer_must_submit`` for the ownership rule.
            #
            # ORDER, matching the TUI's (``app.py::_cmd_goal``): the goal is
            # stored and the receipt built BEFORE this admits anything — so
            # "goal set" describes the state the run began under — and the
            # admission is reported INSIDE that same receipt rather than as a
            # second answer the caller has to correlate.
            #
            # A NON-EMPTY request is the other half, and images alone are not a
            # substitute for it: an action-less receipt (``/agent clear`` returns
            # ``agent_attached`` with an empty request) carries no ask, and the
            # body's staged images are the CALLER's, not the receipt's — an
            # image-only turn opened for one is a paid turn and a durable row
            # nobody asked for. Images still ride along with a real request:
            # ``consumed`` is what admits, and they are passed with it.
            #
            # Deliberate difference from the TUI path, documented here: the text
            # submitted is the receipt's own ``request`` — the argument as the
            # runtime recorded it — and the body's structured images are passed
            # through unchanged. There is no composer on this host, so there is
            # no attachment map to resolve ``[Image #N]`` markers or collapsed
            # pastes against, unlike ``_submit_command_prompt``.
            #
            # The admission is BOUNDED, not awaited and not fire-and-forget: a
            # reply parked on a running turn's durable append is answered 503
            # past the client's ack deadline and reads as indeterminate on retry
            # while the goal is set and the turn is queued. ``admit_receipt_request``
            # carries the reasoning, the measurement behind the bound, the steer
            # choice that matches both other hosts, and the three dispositions
            # ``admission.status`` can now report.
            if desktop_viewer_must_submit(outcome.data.get("type")) and consumed:
                admission = await admit_receipt_request(
                    bridge,
                    str(consumed),
                    command=spec.name,
                    command_id=body.request_id,
                    images=[image.model_dump() for image in body.images],
                )
                result["admission"] = {
                    "status": admission.status,
                    "detail": admission.detail,
                    "duplicate": admission.duplicate,
                }
            _bump_list_epoch(pool)
            return {"command": body.command if goal_receipt else spec.name, "result": result}

        receipt_outcome = await receipts(request).run(receipt_key, body.model_dump(), execute)
        if receipt_outcome.get("__generation_moved__"):
            from local_operator.server.routes import desktop_settings_intents

            raise desktop_settings_intents._generation_moved()
        return reply(receipt_outcome)


async def decode_images(images: list[Image], target: Any = None):
    """Wire images to bounded ImageContent blocks, off the event loop.

    The shared helper resizes and re-encodes each image, which is CPU-bound;
    this runs inside a request handler, so it takes the threaded form. The
    module itself is resolved off the loop too: it is not on the boot import
    graph and its first import is ~0.8 s under load.
    """
    server = await import_off_loop("local_operator.session.runtime.server", target)

    return await server.image_blocks_in_thread([image.model_dump() for image in images])


#: The dismissal refusal's LAST RESORT, and not user copy (agent review round 1,
#: R1-5). Every refusal this door can receive already IS a sentence: the cold door
#: answers with ``render.dismiss_refusal``'s words and the facade's verdict with
#: the owner's, so an empty one means a door broke its contract, not that the user
#: needs telling something new. Keying this string would translate one of FOUR
#: identical guards (the two ``serving.py`` op refusals and the answer arm just
#: below keep theirs unkeyed) and would still leave a blank 409 the worse failure.
#: `test_a_door_that_refuses_without_a_sentence_still_answers_409` pins both
#: halves: a real door always supplies one, and a broken one still gets a body.
_DISMISSAL_REFUSED = "the dismissal was refused"


def _dismissal_refusal(error: object) -> HTTPException:
    """The 409 for a refused dismissal, in the ask's own words when there are any.

    ``None`` is normalised away explicitly: ``str(None)`` is ``"None"``, which a
    bare ``or`` would happily put on the wire.
    """
    sentence = "" if error is None else str(error).strip()
    return HTTPException(409, sentence or _DISMISSAL_REFUSED)


def _verified_decision_target(bridge: Any, body: Answer) -> tuple[str, str, str] | None:
    """``(ask_id, question_id, word)`` when this answer decides a signed-door ask.

    Read off the row the session's own frame publishes (``frontend_state.asks``)
    with the SAME mapping the TUI uses (``asks.decision.bridge_decision_target``),
    so the two surfaces cannot disagree on which word a tap means. ``None`` for
    every ordinary ask, for a decline/revise (those are not decisions — the
    plain door's own refusal stands), and when the row is not on the frame (the
    plain door then answers or refuses as it always did).
    """
    if body.decline or body.revise or not body.answers or body.ask_id is None:
        return None
    from local_operator.asks.decision import bridge_decision_target

    state = getattr(bridge.remote, "frontend_state", None)
    for row in getattr(state, "asks", None) or ():
        if str(getattr(row, "ask_id", "")) == str(body.ask_id):
            return bridge_decision_target(row, body.answers)
    return None


async def _decide_card_without_prompt(
    request: Request, bridge: Any, target: tuple[str, str, str]
) -> str | None:
    """Decide a Team Bridge request card with no OS prompt, or ``None`` to keep the runtime door.

    WHY (decision a-856f; PR #4208 security round 1, S-1). The runtime door's
    ``bridge_decide`` is signed by the attach client with the operator key — a
    Touch ID sheet, and a refusal on hosts without a presence key — whenever
    this backend did not start the session's runtime (a terminal-started
    designated session). For a Team Bridge request that prompt guards nothing:
    the bearer-only Approvals decide already reaches the same ask. So, only in
    that case, the card is decided by
    ``desktop_team_bridge.decide_request_from_card`` (same bearer, same intent
    ledger and hub audit as the list).

    ``None`` — the runtime door stays — for: a ``site:v1:`` card (a node's
    browser extension re-verifies that signature; it is real authority there),
    a peer's conversation (its ask lives on the other device), a holder with no
    probe (the in-process serving handle, which never signs), and a facade
    that reports the decision would go unsigned anyway (that path also injects
    the answer into the agent's turn, which the bearer path does not). Once the
    probe says the decision would be signed, a card whose ask is not one of
    this machine's Team Bridge asks is REFUSED (``no_open_ask``) rather than
    sent to the signing door (R2-1).
    """
    from local_operator.browser_bridge.site_approval import SITE_QUESTION_PREFIX

    ask_id, question_id, word = target
    if question_id.startswith(SITE_QUESTION_PREFIX):
        return None
    if getattr(bridge, "remote_row", None) is not None:
        return None
    probe = getattr(bridge.remote, "bridge_decide_signature_free", None)
    if not callable(probe) or await cast(Callable[[], Awaitable[bool]], probe)():
        return None
    # Imported here: desktop_team_bridge imports this module (``reply``).
    from local_operator.server.routes.desktop_team_bridge import (
        _CARD_REFUSALS,
        decide_request_from_card,
    )

    decided = await decide_request_from_card(
        store_root(request), ask_id=ask_id, message_id=question_id, word=word
    )
    if decided is None:
        # NEVER FALL THROUGH TO THE SIGNING DOOR HERE (PR #4208 review round 2,
        # R2-1). The probe already said this backend would sign, and the
        # runtime mints a ``decide`` challenge without checking the ask is
        # pending, so a stale card (a lapsed ask beside a re-raised one, or an
        # ask this machine no longer indexes) would raise Touch ID only to be
        # refused. No matching ask means the card is not waiting: say so.
        raise ValueError(_CARD_REFUSALS["no_open_ask"])
    return decided


async def _dismiss_queued_ask(request: Request, session_id: str, bridge: Any, body: Answer) -> str:
    """Put a queued ask away from the desktop — the NO-BOOT door (SA-D5, §14).

    THE ORDER IS THE CONTRACT. The cold door (``asks.dismiss.dismiss_cold``) runs
    FIRST because it is the only one that can settle an ask nobody is serving
    without starting something: it writes the ``dismissed`` event, rewrites the
    derived index and disarms the deadline wake row, and it refuses with
    ``ask_owner_present`` when a runtime IS serving the session. Dialling the
    facade first — ``bridge.remote.ask_respond``'s shape — would bind, and a bind
    on a cold session STARTS a runtime (§14: "a dismissal boots nothing"), which
    is the one regression this arm exists to prevent.

    So: a live owner gets the live op over the existing client (which is
    ``AttachedSession.dismiss_ask`` → the ``ask_dismiss`` frame → the owner's
    queue), and everything else is settled here. Every refusal that is not
    ``ask_owner_present`` is the ASK'S OWN sentence — the same words the phone and
    the TUI get from the same function — answered as a 409, never a 503: the
    owner is fine and the ask is settled, so a reconnect remedy would be a lie.

    A PEER'S CONVERSATION (``bridge.remote_row``) skips the cold door: this device
    holds no ask log for it (the rows come from the owner's projection), so the
    local fold could only answer "not in this session's queue". It takes the same
    live dial every other ask op on that surface takes, which is the viewer's
    "act warms the owner" model — not a new boot path.
    """
    from local_operator.asks.dismiss import dismiss_cold

    ask_id = str(body.ask_id or "")
    if getattr(bridge, "remote_row", None) is None:
        outcome = await dismiss_cold(
            store_root(request),
            session_id,
            ask_id,
            # The word every other desktop ask op records (``ask_respond`` passes
            # ``by="desktop"``), so an audit line names the surface that tapped.
            by="desktop",
            reason=body.reason,
        )
        if outcome.get("ok"):
            return "dismissed"
        if str(outcome.get("code") or "") != "ask_owner_present":
            raise _dismissal_refusal(outcome.get("error"))
    try:
        # THE FACADE'S VERDICT CONTRACT (``AttachedSession.dismiss_ask``): a dict,
        # and a refusal is ``{"ok": False, "error": …}`` rather than an exception.
        # Reading it as a detail string — what ``ask_respond`` one method up
        # returns — would answer 200 with the refusal buried in an object the
        # receipt's ``detail: str`` cannot even carry.
        verdict = await bridge.remote.dismiss_ask(ask_id, by="desktop", reason=body.reason)
    except (ValueError, RuntimeError, ConnectionError) as error:
        # Belt for a facade that predates the verdict shape: the same classes
        # ``_ask_verdict`` swallows, mapped to the refusal they describe rather
        # than to the 503 the shared ladder would produce.
        raise _dismissal_refusal(error) from None
    if not (isinstance(verdict, Mapping) and verdict.get("ok")):
        refusal = verdict.get("error") if isinstance(verdict, Mapping) else verdict
        raise _dismissal_refusal(refusal)
    return "dismissed"


def _indexed_ask(root: pathlib.Path, session_id: str, ask_id: str) -> bool:
    """Whether the cross-session ask index lists ``ask_id`` under ``session_id``.

    The index is what the Notifications page and the dock read
    (``notifications.items.open_asks``), so this is exactly "an ask the inbox
    could have shown". One small JSON read; never the session's log.
    """
    from local_operator.asks import store as ask_store

    entry = ask_store.read_entry(root, session_id) or {}
    return any(
        isinstance(row, Mapping) and str(row.get("ask_id") or "") == ask_id
        for row in entry.get("asks") or ()
    )


def _doorless_ask_target(root: pathlib.Path, session_id: str, ask_id: str) -> str | None:
    """Which doorless arm an ask op takes: ``"delegated"``, ``"deleted"`` or ``None``.

    WHY THIS EXISTS (operator report 2026-11-24, ask a-00ac). The Notifications
    page lists every ask in the index, including asks a SUBAGENT raised, but the
    desktop pool's door (``_door_may_open``) deliberately refuses hidden origins,
    so Answer, Decline and Dismiss on such a row all answered 404
    ``requested_not_found`` and the row could never be put away. The same 404
    met a row whose conversation had been deleted while a client still showed it.

    ``None`` keeps the ordinary door, and is the answer for every id the door can
    serve (a user conversation, a peer's conversation) and for every id this
    function cannot vouch for -- so nothing the door used to answer changes.

    * ``"delegated"``: the directory is here, the door refuses its origin, and
      the INDEX lists this ask under it. The widening is per ASK, not per origin:
      a subagent id with no indexed ask still gets the door's 404, so this is not
      the "hidden but reachable" catch-all ``_door_may_open`` forbids.
    * ``"deleted"``: no directory here and the shared orphan verdict
      (``asks.orphans.session_gone``: not handed away, not in the cached peer
      listing) agrees. Only reached AFTER the pool door answered "unknown",
      which already includes its own peer read -- a silent peer raises the
      retryable peer refusal there and never reaches this function.

    Blocking (a few stats, one JSON read): call it off the event loop.
    """
    from local_operator.server.utils.desktop_sessions import _door_may_open
    from local_operator.session.catalog import session_directory_name

    # Same id-shape guard ``cleanup.delete_session`` applies: ``Path`` joining
    # does not keep an id inside ``sessions/``.
    if not session_directory_name(session_id) or session_id != pathlib.Path(session_id).name:
        return None
    directory = root / "sessions" / session_id
    if directory.is_dir():
        if _door_may_open(directory):
            return None
        return "delegated" if _indexed_ask(root, session_id, ask_id) else None
    from local_operator.asks.orphans import session_gone

    return "deleted" if session_gone(root, session_id) else None


async def _answer_deleted_owner(request: Request, session_id: str, body: Answer) -> dict[str, Any]:
    """Settle an ask whose conversation no longer exists, locally (shared contract).

    Dismiss and Decline are the operator putting a row away, and there is no
    agent left to tell, so both succeed HERE: the ask is dropped from the index
    entry (if the reader's sweep has not already dropped it) and its inbox read
    mark is removed. Its deadline wake row is NOT touched: the wake supervisor
    already skips a session whose directory is gone (``_session_exists``), and
    the wake entry goes with the conversation's other records. Idempotent: a
    second tap on a stale row is the same 200.

    A plain answer (or a revision) is REFUSED 409 ``conversation_deleted``: an
    answer is addressed to an agent, and claiming it was delivered would be a
    lie. The sentence tells the user what to do instead.
    """
    from local_operator.asks import orphans

    if not (body.dismiss is True or body.decline is True):
        raise HTTPException(409, _wd.conversation_deleted().envelope(code="conversation_deleted"))
    word = "dismissed" if body.dismiss is True else "declined"
    await orphans.settle_deleted_ask(store_root(request), session_id, str(body.ask_id or ""))
    return {"detail": word, "consent_bearing": None}


async def _answer_delegated_ask(request: Request, session_id: str, body: Answer) -> dict[str, Any]:
    """Answer, decline or dismiss a SUBAGENT's indexed ask without the pool door.

    The same two doors the phone's cold ask route uses (``mobile/daemon.py``),
    so a delegated session is reached the way every other surface reaches it:

    * DISMISS goes cold first (``asks.dismiss.dismiss_cold``: boots nothing,
      SA-D5 / §14), and only a LIVE owner is dialled.
    * DECLINE / ANSWER / REVISE engage the session's runtime through the one
      engage-and-dial seam (``engage_session_client`` with an ``AskErrand``),
      so the answer lands in the subagent's own log and its runtime delivers it
      as a turn -- the same "late answer arrives as a turn" contract as any ask.

    POLICY DIFFERENCE FROM THE PHONE (review round 1, R2; deliberate, recorded
    here). The phone's cold ask route refuses a non-user session outright
    (``mobile/daemon.py`` ``_durable_user_session_dir`` -> 409
    ``ask_session_gone``); this desktop arm instead lets the operator settle a
    subagent's indexed ask. The cost: Decline on a COLD subagent boots its
    runtime and spends one turn whose output reaches no parent if the parent run
    has finished. There is no cold decline door to use instead -- a decline is
    addressed to the agent (``AskQueue.decline`` notifies it), unlike a dismiss,
    which ``dismiss_cold`` can record bootlessly. A user who only wants the row
    gone has Dismiss, which never boots.
    """
    from local_operator.asks.dismiss import dismiss_cold
    from local_operator.mobile.attach_client import engage_session_client
    from local_operator.session.runtime.launch import AskErrand

    root = store_root(request)
    ask_id = str(body.ask_id or "")
    if body.dismiss is True:
        outcome = await dismiss_cold(root, session_id, ask_id, by="desktop", reason=body.reason)
        if outcome.get("ok"):
            return {"detail": "dismissed", "consent_bearing": None}
        if str(outcome.get("code") or "") != "ask_owner_present":
            raise _dismissal_refusal(outcome.get("error"))
    # An engage failure (no provider, a runtime that died in the gap) reaches
    # the caller's ``errors(request)`` ladder as the SAME types the pool arm's
    # facade raises (``AttachedSession._ensure_bound``): a vetted sentence rides
    # ``ActionableConnectionError`` ("No model provider is configured yet..."),
    # anything else is a plain ``ConnectionError`` and gets the generic 503.
    from local_operator.session.runtime.launch import (
        ActionableConnectionError,
        RuntimeStartupError,
    )

    try:
        client, _ = await engage_session_client(root, session_id, AskErrand(ask_id=ask_id))
    except RuntimeStartupError as error:
        if error.actionable:
            raise ActionableConnectionError(error.actionable) from error
        raise ConnectionError(str(error)) from error
    try:
        if body.dismiss is True:
            detail: Any = await client.ask_dismiss(ask_id, by="desktop", reason=body.reason)
        elif body.decline is True:
            detail = await client.ask_decline(ask_id, by="desktop")
        elif body.revise is True:
            detail = await client.ask_revise(ask_id, body.answers or {}, by="desktop")
        elif body.images:
            detail = await client.ask_respond(
                ask_id,
                body.answers or {},
                by="desktop",
                images=[image.model_dump() for image in body.images],
            )
        else:
            detail = await client.ask_respond(ask_id, body.answers or {}, by="desktop")
    except (ValueError, RuntimeError) as error:
        # The ask's own sentence (already answered, expired...), as the pool
        # arm maps the same refusal: 409, never a reconnect remedy.
        raise HTTPException(409, str(error) or "the answer was refused") from None
    finally:
        client.close()
    if isinstance(detail, Mapping):
        if not detail.get("ok", True):
            raise _dismissal_refusal(detail.get("error"))
        detail = "dismissed"
    # Never consent: this backend did not start that runtime with an operator
    # proof, so the runtime stamps the answer ``unverified`` (incident a-48e3).
    consent = None if (body.decline or body.dismiss) else False
    return {"detail": str(detail), "consent_bearing": consent}


@router.post(
    "/v1/desktop/sessions/{session_id}/profile-action-status",
    response_model=CRUDResponse[dict[str, str]],
)
async def profile_action_status(session_id: str, body: ProfileActionStatus, request: Request):
    """Read only a bound action's live state; origin is this authenticated route."""
    async with errors(request), host(request).session(session_id, read=True) as bridge:
        facade_of(bridge)
        assert bridge.remote is not None
        return reply(await bridge.remote.profile_action_status(**body.model_dump()))


class _AskOwnerUnknown(Exception):
    """The pool door answered "unknown session" for a QUEUED-ASK op.

    Deliberately NOT a ``KeyError``: it must pass through the ``errors()``
    ladder (which would turn a ``KeyError`` into the 404) so :func:`answer` can
    try the doorless arms first. Raised only while ENTERING the door, never from
    the route body, so a ``KeyError`` from an ask op itself keeps its meaning.
    """


@asynccontextmanager
async def _ask_door(gate: Any) -> AsyncIterator[Any]:
    """The pool door ``gate``, with an unknown id raised as :class:`_AskOwnerUnknown`.

    Takes the ALREADY-BUILT ``host(request).session(...)`` context so the call
    that is the door stays visibly inside the route handler (the latch walk in
    ``tests/unit/server/test_serve_retire.py`` matches handlers on that call).
    The door stays the ONE place that decides "unknown" (its peer read, draft
    containment and hidden-origin refusal run unchanged); this only lets the
    answers route react to that verdict for an ask the inbox listed.
    """
    try:
        bridge = await gate.__aenter__()
    except KeyError as error:
        raise _AskOwnerUnknown() from error
    try:
        yield bridge
    except BaseException:
        if not await gate.__aexit__(*sys.exc_info()):
            raise
    else:
        await gate.__aexit__(None, None, None)


async def apply_answer_anywhere(session_id: str, body: Answer, request: Any) -> dict[str, Any]:
    """Apply an answer: the pool door first, then the doorless ask arms.

    Every answer runs :func:`apply_answer` exactly as before. Only when its door
    answers "unknown session" for a QUEUED ASK (``ask_id``) does this look
    further (``_doorless_ask_target``): a subagent's indexed ask, or an ask whose
    conversation is gone. Anything else keeps the door's 404 unchanged.
    Operator report 2026-11-24 (ask a-00ac): those two cases answered 404 on
    Answer, Decline and Dismiss alike, so the Notifications row was stuck.

    A coroutine rather than the decorator this replaces: the SAME apply path now
    runs from the background answer applier (``server/utils/answer_intents.py``)
    against a request-shaped shim, so the durable path cannot drift from the
    route.
    """
    try:
        return await apply_answer(session_id, body, request)
    except _AskOwnerUnknown:
        pass
    doorless = await run_interactive(
        request, _doorless_ask_target, store_root(request), session_id, str(body.ask_id or "")
    )
    if doorless is None:
        raise HTTPException(404, _wd.requested_not_found().envelope())
    async with errors(request):
        if doorless == "deleted":
            # A local settle of a row with nothing behind it: safe on a
            # latched daemon too, so the door's latch is not consulted.
            return await _answer_deleted_owner(request, session_id, body)
        # The delegated arm can ENGAGE a runtime, so the latch applies to it
        # exactly as it does to the door (``DesktopSessions.assert_admitting``).
        admitting = getattr(host(request), "assert_admitting", None)
        if callable(admitting):
            admitting()
        return await _answer_delegated_ask(request, session_id, body)


#: How long a POST /answers holds the connection waiting for the owner's ack
#: before answering the ACCEPTANCE and letting the durable applier finish.
#: An idle owner acks a gate in single-digit ms while a session loop blocked by
#: a long synchronous step held the old 17 s budget to a 503 (durable
#: interaction rows: 4 of 15 answers). 75 ms keeps the fast path — the same 200
#: receipt and the same refusals — and answers the slow path well inside the
#: ~100 ms acceptance budget.
ANSWER_GRACE_S = 0.075


def _answer_applier(request: Any) -> Any:
    """This process's answer applier (``routes.desktop_answer_intents``)."""
    from local_operator.server.routes.desktop_answer_intents import (
        ensure_answer_applier,
    )

    return ensure_answer_applier(request.app)


def _settled_answer_response(intent: Mapping[str, Any]) -> Any:
    """The synchronous reply for an intent that already settled inside the grace."""
    if intent.get("state") == "applied":
        return reply(intent.get("result"))
    recorded = intent.get("detail")
    if isinstance(recorded, Mapping) and recorded.get("http_status") is not None:
        raise HTTPException(int(recorded["http_status"]), recorded.get("detail"))
    error = intent.get("error")
    recorded_error = error if isinstance(error, Mapping) else {}
    code = str(recorded_error.get("code") or "runtime_unreachable")
    text = str(recorded_error.get("text") or "")
    raise HTTPException(503, _wd.desktop_refusal(error=text).envelope(code=code))


async def _accept_answer_intent(
    request: Request, session_id: str, kind: str, body: Mapping[str, Any]
) -> Any:
    """Persist the answer, then answer the caller: the receipt, or the acceptance.

    WAIT A GRACE, NEVER ON THE OWNER LOOP. The intent is fsynced first and the
    background applier starts on it immediately; this only waits
    ``ANSWER_GRACE_S`` for the terminal state so an owner that IS responsive
    keeps today's exact 200 receipt (and today's refusals, replayed from the
    recorded refusal). Past the grace the caller gets 202 with the intent id and
    its state; the outcome lands in the durable intent, the ``answer_intent``
    feed frame and ``GET /v1/desktop/answer-intents``.
    """
    from local_operator.server.utils.answer_intents import valid_session_key

    if not valid_session_key(session_id):
        # The old door's 404 shape for an id no store can name (the queue file
        # is per session id): unknown is unknown, never a 500.
        raise HTTPException(404, _wd.requested_not_found().envelope())
    applier = _answer_applier(request)
    created, intent = await applier.submit(session_id, kind, body)
    # The bounded join key of the renderer's answer receipt: the op:"answer"
    # interaction row for this POST carries the durable intent's own id, the
    # same id the 202 AnswerReceipt and the answer_intent frame publish, so a
    # pick/answer `op:"receipt"` row joins it by value.
    interaction_timing.annotate(getattr(request, "scope", None), {"intent_id": str(intent["id"])})
    settled = await applier.wait_settled(session_id, str(intent["id"]), ANSWER_GRACE_S)
    if settled is not None:
        return _settled_answer_response(settled)
    # Reuse ``reply()``'s envelope for the acceptance body rather than spelling
    # a new message literal here (the module's i18n literal ceiling is full).
    accepted = reply(
        AnswerReceipt(
            detail="accepted",
            state=str(intent.get("state") or "pending"),
            intent_id=str(intent["id"]),
            seq=int(intent.get("seq") or 0),
            replayed=not created,
        )
    )
    accepted.status = 202
    return JSONResponse(status_code=202, content=jsonable_encoder(accepted))


@router.post(
    "/v1/desktop/sessions/{session_id}/answers",
    response_model=CRUDResponse[AnswerReceipt],
    # Only the fields a receipt actually set reach the wire: the
    # durable-acceptance fields the AnswerReceipt model gained
    # (``state``/``intent_id``/``seq``/``replayed``) must not appear on the
    # synchronous 200 body. The ACCEPTANCE body is a JSONResponse (202) written
    # directly, so it is unaffected.
    response_model_exclude_unset=True,
)
async def answer(session_id: str, body: Answer, request: Request):
    """Accept an answer durably; the owner acknowledges it in the background.

    The durable-intent shape the settings picks already use: the answer is
    fsynced as an intent (``server/utils/answer_intents.py``) and applied by the
    process applier in acceptance order, retried through a busy owner loop until
    the session loop acks. A responsive owner still answers inside the grace with
    the exact receipt/refusal this route always returned.
    """
    return await _accept_answer_intent(
        request, session_id, "answer", body.model_dump(exclude_none=True)
    )


async def apply_answer(session_id: str, body: Answer, request: Request) -> dict[str, Any]:
    """Apply one answer to its owner and return the route's result payload.

    THE ONE APPLY PATH: the durable applier (``utils/answer_intents.py``) calls
    it through ``apply_answer_anywhere`` with a request-shaped shim, and the
    accept-within-grace design means the HTTP route no longer calls it itself.

    Answers the pending gate, or refuses because this process is leaving.

    Refused by the pool's door (``DesktopSessions.session``) like the two routes
    above, and the reason is NOT that this path can start a runtime — it cannot:
    ``answer_gate`` needs a connected client and raises otherwise, so a cold
    daemon cannot be warmed into a spawn from here. The reason is that a latched
    daemon is a process whose socket is about to close, and an answer delivered
    through it is a delivery nobody can confirm; the client's correct move is the
    same one every other refusal asks for (rediscover the successor through the
    record) rather than the 409 its own "no longer pending" check would produce,
    which reads like the question expired.

    BEFORE the epoch comparison, deliberately — and the door runs before this
    handler's first statement: a stale-epoch answer on a latched daemon must not
    get a refusal that suggests retrying against this process.
    """
    # TAKEN FIRST, before the pool hands the bridge over, because the control
    # attach inside that hand-over is the first thing to spend it — and because a
    # budget that starts after the attach is a budget the renderer can outlast.
    # ``answer_gate`` is the only consumer; the queued-ask branch below answers
    # from the ask log and is not subject to it.
    deadline = time.monotonic() + DESKTOP_ANSWER_BUDGET_S
    from local_operator.guard.session_scope import is_session_sealed

    if await run_interactive(
        request.app, is_session_sealed, request.app.state.config_manager.config_dir, session_id
    ):
        raise HTTPException(
            409,
            {
                "code": "session_guard_sealed",
                "text": (
                    "This Guard work session is finished and read-only. "
                    "Start a new session to continue."
                ),
            },
        )
    # A queued ask is addressed by durable ID, not by the display epoch. Its
    # control transport must remain usable when an older owner's canonical
    # snapshot exceeds the line limit; the pool still owns lookup and retirement.
    # Keep the key absent for gate answers, and don't infer that this bool can
    # fill unrelated pool keywords (such as the events-only ingress trace).
    session_options: _AnswerSessionOptions = (
        {"control_only": True} if body.ask_id is not None else {}
    )
    gate = host(request).session(session_id, **session_options)
    # A queued ask's "unknown session" is raised as ``_AskOwnerUnknown`` so
    # ``apply_answer_anywhere`` can try the doorless arms; a gate answer keeps
    # the plain door and its 404.
    door = _ask_door(gate) if body.ask_id is not None else gate
    async with errors(request), door as bridge:
        assert bridge.remote is not None
        if body.ask_id is not None:
            # A QUEUED ASK (design §2.4/§4). Answered by id, BEFORE the epoch
            # comparison and deliberately not subject to it: asks outlive owner
            # epochs, and a client that came back after the runtime was reaped
            # holds a stale epoch by construction — refusing it here would be
            # refusing the durability the feature is built on. The runtime (or,
            # for a cold session, the runtime this bind STARTS) validates against
            # the log instead, whose first ``answered`` event wins.
            #
            # The refusal is the ASK'S OWN sentence (``asks/render.refusal_copy``:
            # expired, already answered by <surface>, already declined) rather
            # than this route's generic "no longer pending", because unlike a
            # gate the ask is still there and the user's next move depends on
            # which of those it is.
            if body.dismiss is True:
                # PUT IT AWAY (SA-D5). Its own door, because a dismissal must not
                # bind: see ``_dismiss_queued_ask`` for the order and the §14 cost.
                return {
                    "detail": await _dismiss_queued_ask(request, session_id, bridge, body),
                    "consent_bearing": None,
                }
            try:
                # ``images`` is passed ONLY when the body carries some, so a
                # text-only answer calls the facade exactly as it always did —
                # which keeps every duck-typed ``bridge.remote`` that predates
                # the keyword (test doubles, an older facade) working, and is the
                # route-level half of "text-only frames stay byte-identical".
                image_kwargs: dict[str, Any] = (
                    {"images": [image.model_dump() for image in body.images]} if body.images else {}
                )
                target = _verified_decision_target(bridge, body)
                if target is not None:
                    # A question carrying a ``question_id`` (a Team Bridge
                    # request, or a headless node's ``site:v1:`` browser
                    # approval) is decided ONLY through the signed door: the
                    # plain ``ask_respond`` refuses it by construction. The
                    # facade's ``bridge_decide`` signs with the operator key on
                    # the way out (``attach_client``), which is what a node's
                    # browser extension re-verifies before approving a site.
                    # Two holder shapes answer this: the attached facade returns
                    # a ``{"ok", "error"}`` verdict, a serving handle raises
                    # ``ValueError`` (caught below with the plain door's). Both
                    # reach the user as the same 409 sentence.
                    #
                    # EXCEPT a Team Bridge request this backend would have to
                    # SIGN for (decision a-856f; PR #4208 security round 1,
                    # S-1): ordinary approve/deny never raises Touch ID, so it
                    # is decided through the bearer-authorised single-item path
                    # instead (``_decide_card_without_prompt``).
                    decided = await _decide_card_without_prompt(request, bridge, target)
                    if decided is not None:
                        return {"detail": decided, "consent_bearing": None}
                    verdict = await bridge.remote.bridge_decide(*target)
                    if isinstance(verdict, Mapping) and not verdict.get("ok", True):
                        from local_operator.session.errors import (
                            OPERATOR_AUTHORITY_REFUSAL_CODES,
                        )

                        vcode = verdict.get("code")
                        message = str(verdict.get("error") or "the decision was refused")
                        if isinstance(vcode, str) and vcode in OPERATOR_AUTHORITY_REFUSAL_CODES:
                            # Local signer/challenge refusals (and typed authority
                            # refusals) happen BEFORE any decision reaches the
                            # bridge/site card: it is still open, not expired.
                            raise HTTPException(
                                422,
                                _wd.desktop_refusal(error=message).envelope(code=vcode)
                                | {"still_pending": True},
                            ) from None
                        raise ValueError(message)
                    return {"detail": "decided", "consent_bearing": None}
                detail = await bridge.remote.ask_respond(
                    body.ask_id,
                    body.answers,
                    decline=bool(body.decline),
                    revise=bool(body.revise),
                    **image_kwargs,
                )
            except OperatorAuthorityRequired as error:
                # Serving handles / doubles that raise the typed refusal directly
                # (rather than returning a verdict dict) get the same 422.
                raise HTTPException(
                    422,
                    _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
                    | {"still_pending": True},
                ) from None
            except (ValueError, RuntimeError) as error:
                # BOTH classes, and the second is not defensive padding: a refusal
                # that crossed the WIRE arrives as a ``RuntimeError``
                # (``attach_client._request`` raises it for an error frame with no
                # known code), which the shared ``errors()`` ladder would map to
                # 503 ``runtime_unreachable`` — a reconnect remedy that cannot
                # work while the owner is answering perfectly well and the ask is
                # simply settled. QA round 1 measured exactly that: a second
                # answer, an answer after a decline and an unknown ask id all came
                # back 503 with a reconcile instruction instead of the ask's own
                # sentence. The gate branch below keeps its own mapping, so the
                # two shapes stay distinguishable.
                message = str(error) or "the answer was refused"
                raise HTTPException(409, message) from None
            # ``consent_bearing`` (feature ``ask_consent_bearing``): whether
            # the runtime stamped this answer with a guard-trusted surface.
            # False means it stamped ``unverified`` (or ``remote``): recorded,
            # but never delete/move consent (incident a-48e3, 2026-11-16).
            # Computed from the runtime's reply, never from the body
            # (``Answer`` is ``extra="forbid"``, so a body field of that name is
            # a 422). A peer's conversation is always
            # False: its answer is relayed and stamped ``remote`` whatever this
            # process holds for a same-numbered local pid. Absent probe (an
            # older facade or a test double) reads False: fail closed. A
            # DECLINE reads null: a decline is never consent, so "this answer
            # can authorise" must not be claimable for one, whatever proof the
            # connection held (PR #4127 QA Q2).
            #
            # PR #4132 convergence: the flag is the runtime's STAMP, read off the
            # ``StampedReceipt`` the client returns (``asks.surfaces``). After F2
            # the cap probe disagrees with the stamp both ways: an app-signature
            # attested answer is consent with no cap, and a cap answer to an ask
            # this runtime did not mint (Part C) is stamped ``unverified``. The
            # guard reads only the stamp, so the receipt must too. The cap probe
            # survives ONLY as the fallback for a runtime that predates the ack's
            # ``surface`` field (``surface is None``): such a runtime has neither
            # attestation nor Part C, so its stamp is exactly the cap decision.
            consent_bearing: bool | None
            if body.decline:
                consent_bearing = None
            elif getattr(bridge, "remote_row", None) is not None:
                consent_bearing = False
            else:
                stamped = surfaces.consent_bearing(getattr(detail, "surface", None))
                if stamped is None:
                    probe = getattr(bridge.remote, "ask_consent_bearing", None)
                    stamped = bool(callable(probe) and probe())
                consent_bearing = stamped
            _bump_list_epoch(host(request))
            return {"detail": str(detail), "consent_bearing": consent_bearing}
        if body.epoch != bridge.remote.frontend_state.epoch:
            raise HTTPException(409, _wd.answer_epoch_mismatch().envelope())
        if body.request_id.startswith("prv_"):
            if (
                type(body.approved) is not bool
                or body.value is not None
                or body.question_index is not None
            ):
                raise HTTPException(
                    409,
                    _wd.desktop_refusal(error="profile_action_answer_mismatch").envelope(
                        code="profile_action_answer_mismatch"
                    ),
                )
            try:
                detail = await bridge.remote.answer_profile_action(body.request_id, body.approved)
            except OperatorAuthorityRequired as error:
                # This is not a conversational gate: do not invent still_pending.
                raise HTTPException(
                    422, _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
                ) from None
            if detail["state"] not in {"succeeded", "pending"}:
                reason = {"stale": _pa.stale_reason, "failed": _pa.failed_reason}.get(
                    detail["state"], _pa.unavailable_reason
                )
                raise HTTPException(409, reason().envelope(code="profile_action_unavailable"))
            return {"detail": detail["state"], "consent_bearing": None}
        try:
            detail = await bridge.remote.answer_gate(
                body.request_id,
                value=body.value,
                approved=body.approved,
                question_index=body.question_index,
                deadline=deadline,
            )
        except (ApprovalDetailReviewRequired, OperatorAuthorityRequired) as error:
            # These refusals arrive after the owner reads the answer, but it
            # has not settled the card. Keep it answerable instead of falling
            # through to the 409 for a gate that actually went away.
            raise HTTPException(
                422,
                _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
                | {"still_pending": True},
            ) from None
        except RuntimeError:
            raise HTTPException(409, _wd.question_no_longer_pending().envelope()) from None
        _bump_list_epoch(host(request))
        return {"detail": detail, "consent_bearing": None}


class AnswerBatch(Input):
    epoch: str
    request_ids: list[str] = Field(min_length=1, max_length=100)
    approved: bool

    @model_validator(mode="after")
    def unique_request_ids(self) -> "AnswerBatch":
        if len(self.request_ids) != len(set(self.request_ids)):
            raise ValueError("duplicate request_id in batch")
        if any(not item for item in self.request_ids):
            raise ValueError("request_ids must be non-empty strings")
        return self


def _answer_batch_item_error(request_id: str, status: int, detail: Any) -> dict[str, Any]:
    item: dict[str, Any] = {"request_id": request_id, "ok": False, "status": int(status)}
    if isinstance(detail, Mapping):
        code = detail.get("code")
        if isinstance(code, str) and code:
            item["code"] = code
        text = detail.get("text") or detail.get("message") or detail.get("error")
        item["detail"] = str(text) if text is not None else str(detail)
    else:
        item["detail"] = str(detail or "")
    return item


async def apply_answer_batch(
    session_id: str,
    body: AnswerBatch,
    request: Any,
    *,
    progress: list[str] | None = None,
) -> dict[str, Any]:
    """Approve or deny N parked approval gates in one round trip.

    Each item goes through ``bridge.remote.answer_gate`` individually so the
    runtime's single-winner ``approval_answer`` rule decides every gate exactly
    as a single `/answers` approval does; a stale or unknown id refuses only
    itself, never its siblings. Approval-only (no queued-ask `ask_id` shape).

    The items are issued IN THE ORDER THE BATCH NAMED THEM: one intent is one
    ordered operation (the durable applier runs it as a unit), so two concurrent
    control envelopes against one session loop bought nothing but a race in the
    recorded order.

    A TRANSIENT owner failure (a lost acknowledgement, an unreachable owner, a
    retiring runtime) is NOT an item refusal: it propagates to the surrounding
    ``errors()`` ladder and out of here, so the durable applier retries the
    batch (the single-answer contract). ``progress`` carries the request ids an
    earlier attempt of THIS SAME intent already had acknowledged — a retry skips
    them (the gate is gone and it was this intent that settled it) and appends
    each id as its item is acknowledged here, so a re-attempt never reports an
    item it already applied as failed.
    """
    deadline = time.monotonic() + DESKTOP_ANSWER_BUDGET_S
    from local_operator.guard.session_scope import is_session_sealed

    if await run_interactive(
        request.app, is_session_sealed, request.app.state.config_manager.config_dir, session_id
    ):
        raise HTTPException(
            409,
            {
                "code": "session_guard_sealed",
                "text": (
                    "This Guard work session is finished and read-only. "
                    "Start a new session to continue."
                ),
            },
        )
    gate = host(request).session(session_id)
    async with errors(request), gate as bridge:
        remote = bridge.remote
        assert remote is not None
        if body.epoch != remote.frontend_state.epoch:
            raise HTTPException(409, _wd.answer_epoch_mismatch().envelope())

        async def answer_one(request_id: str) -> dict[str, Any]:
            try:
                await remote.answer_gate(
                    request_id,
                    approved=body.approved,
                    deadline=deadline,
                )
                return {"request_id": request_id, "ok": True}
            except HTTPException as exc:
                return _answer_batch_item_error(request_id, exc.status_code, exc.detail)
            except (ApprovalDetailReviewRequired, OperatorAuthorityRequired) as error:
                envelope = _wd.desktop_refusal(error=str(error)).envelope(code=error.code)
                return _answer_batch_item_error(request_id, 422, envelope)
            except RuntimeError as error:
                envelope = _wd.question_no_longer_pending().envelope()
                return _answer_batch_item_error(
                    request_id, 409, {**envelope, "text": str(error) or envelope.get("text")}
                )
            except ValueError as error:
                envelope = _wd.question_no_longer_pending().envelope()
                return _answer_batch_item_error(
                    request_id, 409, {**envelope, "text": str(error) or envelope.get("text")}
                )

        already = set(progress or ())
        results: list[dict[str, Any]] = []
        for request_id in body.request_ids:
            if request_id in already:
                # Acknowledged by an earlier attempt of THIS intent (a retry
                # after a transient owner failure): the gate is already gone,
                # and it is applied, not failed. Never re-answered.
                results.append({"request_id": request_id, "ok": True})
                continue
            item = await answer_one(request_id)
            results.append(item)
            if progress is not None and item.get("ok"):
                progress.append(request_id)
        _bump_list_epoch(host(request))
        return {
            "epoch": str(remote.frontend_state.epoch),
            "results": results,
            "answered": sum(1 for r in results if r["ok"]),
        }


@router.post("/v1/desktop/sessions/{session_id}/answers/batch")
async def answer_batch(session_id: str, body: AnswerBatch, request: Request):
    """Accept a batch of approval answers for durable, in-order application.

    One intent: its items apply in the order the batch named them, retried
    through a busy owner loop like a single answer. Same acceptance contract as
    ``/answers``: the 200 summary inside the grace, otherwise 202 with the
    intent id and ``GET /v1/desktop/answer-intents`` for the outcome.
    """
    return await _accept_answer_intent(
        request, session_id, "batch", body.model_dump(exclude_none=True)
    )


class AskAggregate(Input):
    """Every open or recently settled queued ask, across the operator's sessions.

    A LIST OF DICTS rather than a modelled row ON PURPOSE: the rows ARE the
    frozen wire shape (``PendingAsk``) that the frontend state and the phone
    projection already publish, and re-declaring those fields here would be a
    third copy to keep in step with §4 — the single place a wire change is
    allowed to start. Each row carries two extra keys a cross-session view needs
    (``session_id``, ``cwd``) so the caller can name the conversation without
    opening it.
    """

    asks: list[dict[str, Any]] = Field(default_factory=list)


@router.get("/v1/desktop/asks", response_model=CRUDResponse[AskAggregate])
async def asks(request: Request):
    """Open and recently settled asks, from the DERIVED INDEX (design §4).

    Index-backed on purpose, and the reason is the feature's whole durability
    claim: an ask outlives the runtime that queued it, so the cross-session view
    cannot be built from live sessions — it has to be answerable with nothing
    running, which is what ``<config_dir>/asks/<sid>.json`` exists for. This
    route therefore reads no session, dials no owner and starts no runtime.

    The read is a directory scan plus one small file per session with anything to
    show, so it runs off the event loop like every other store walk. A machine
    with no asks at all answers ``{"asks": []}``: absence of the directory is the
    ordinary state (``read_index``) and not an error.
    """
    async with errors(request):
        from local_operator.asks.store import index_asks
        from local_operator.asks.visibility import lapsed_visible_ms

        root = store_root(request)
        # ``asks.lapsed_visible_for`` (decision D8). The desktop server starts
        # no config watcher, so the window is polled fresh per request — ON the
        # loop, where a poll's listener fan-out belongs (the team-bridge status
        # route's pattern) — and only the int crosses into the worker thread.
        window = lapsed_visible_ms(root, poll_now=True)
        rows = await run_interactive(request, index_asks, root, lapsed_visible_ms=window)
        return reply({"asks": rows})


@router.post("/v1/desktop/interactions/receipt", response_model=CRUDResponse[dict[str, Any]])
async def interaction_receipt(body: OpenReceipt):
    """Record ONE renderer-side open receipt, keyed by its stream id.

    The desktop renderer posts this once, fire-and-forget, after a conversation
    open has settled: click, routed, snapshot parsed, painted and settled epoch
    stamps plus the main-process snapshot receipt's bounded scalars. It lands as
    one compact ``op:"receipt"`` row in ``desktop-interactions.log`` carrying
    the same ``stream_id`` its ``op:"switch"`` row has (sent as the first-paint
    ``X-LOP-Open-Trace`` header), so an offline reader joins both into one
    end-to-end click -> painted -> settled number. ``record_receipt`` derives
    ``e2e_ms`` and ``paint_e2e_ms`` beside the stamps.

    The optional closed label ``surface`` (``desktop`` | ``relay-web`` |
    ``native``) names which surface rendered the open, so the durable receipts
    can be measured per surface rather than desktop-only. It is additive and
    optional: absent means the client did not label the receipt (an older
    renderer, or a surface without one yet) and the row records as it always
    did; any other value is a 422 like every other unknown key.

    The optional closed ``kind`` (``open`` | ``model`` | ``effort`` |
    ``answer``) names WHICH interaction the receipt is for; absent means
    ``open`` and records exactly as before. A pick/answer receipt carries its
    bounded ``join_id`` (the settings-intent ``request_id`` UUID or the answer
    intent id) instead of a ``stream_id``, stamps ``click_ms`` /
    ``ack_ms`` / ``confirmed_ms``, and its row's ``e2e_ms`` is click ->
    confirmed. Capability-gated for clients as ``features.receipt_kind``: the
    model keeps ``extra="forbid"``, so an older server answers 422 to a body
    carrying the new fields and the renderer only sends them when the key is
    advertised.

    Cold and loop-only: no bridge, session store or disk write is awaited here.
    The row is queued on the bounded off-loop writer the interaction middleware
    already owns (a full queue or slow disk drops a receipt, never the request).
    An old server that predates this route answers 404 and the renderer ignores
    it; malformed bodies (bad id shapes, non-finite/out-of-range numbers,
    unknown keys, any text field) are refused 422 by the model before this runs.
    """
    recorded = interaction_timing.record_receipt(body.model_dump(exclude_none=True))
    return reply({"recorded": recorded})


@router.post("/v1/desktop/sessions/{session_id}/seen", response_model=CRUDResponse[AttentionState])
async def seen(session_id: str, body: Seen, request: Request):
    # Same composer as the bulk sibling: BOTH receipt routes clear read receipts
    # and neither sends a message, so the classifier's send-path nouns are false
    # about both (review round 4, M1 — this route is the shipped ``sessions.seen``
    # contract and was left on the classifier's copy).
    async with errors(request, receipts_refusal):
        # A PEER'S ROW IS CLEARED ON THE OWNER — the operator-reported defect this
        # branch exists for (see ``_remote_receipt``) — and the local cold path
        # below stays byte-identical for local ids.
        forwarded = await _remote_receipt(
            request, session_id, body.completion_token, human=body.human
        )
        if forwarded is not None:
            _bump_list_epoch(host(request))
            return reply(forwarded)
        return reply(
            await host(request).acknowledge_attention(
                session_id, body.completion_token, human=body.human
            )
        )


class SeenItem(Seen):
    """One completion the caller RENDERED, named by session id and token.

    Both halves are identity, not content: the id selects a session (the
    conversation identity ``session/<id>`` is DERIVED server-side, so a caller
    cannot name an identity it could not enumerate), and the token is the
    specific completion it was showing. A mark without a token is not ackable
    and must not be sent -- a timestamp or a caller's own epoch could clear a
    later, unseen result.
    """

    session_id: Annotated[str, Field(pattern=BULK_RECEIPT_SESSION_ID_PATTERN)]


class SeenMany(Input):
    #: 1..500, and the bound is the CATALOGUE's own maximum page
    #: (``GET /v1/desktop/sessions?limit=``, ``le=500``), so a client can always
    #: send every row it holds in one call and never has to chunk a single user
    #: gesture. The worst-case body is under 60 KB against the 900 KB control-frame
    #: limit.
    items: Annotated[list[SeenItem], Field(min_length=1, max_length=500)]


@router.post("/v1/desktop/attention/seen", response_model=CRUDResponse[dict[str, Any]])
async def seen_many(body: SeenMany, request: Request):
    """Clear the unread completion receipts a client enumerated, in ONE write.

    The bulk sibling of ``POST .../{session_id}/seen``, for the sidebar gesture
    that clears the whole pile rather than opening each conversation. Same cold
    contract, same store rule -- only the shape is additive.

    NOT A SWEEP: the body carries the completions the caller actually rendered,
    and the store compares each against the conversation's CURRENT token inside
    one write transaction, so a completion published after that render stays
    unread. A batch that clears nothing is still 200 -- the three verdict buckets
    ARE the answer, and a non-2xx would make a client throw away the partial
    result it did get -- while a per-item failure (a dead or foreign session) is
    ``unknown`` for that item rather than a 404 for the call.

    ``read`` is ``list[dict[str, Any]]`` and deliberately NOT
    ``AttentionState``: that model defaults ``supported`` to ``None``, so
    serialising through it would put ``"supported": null`` on the wire, and the
    renderer's attention merge honours only ``undefined`` as "inherit what you
    were told" -- a ``null`` would replace a known ``supported: true`` and
    silently disable its visible-read receipt. The store's own state dict has no
    such key, so the wire omits it and the merge inherits.

    The path cannot collide with ``GET /v1/desktop/sessions/{session_id}`` or
    with the per-session ``/seen`` at any registration order, hence the noun in
    the middle rather than a ``/v1/desktop/sessions/seen`` that the path
    parameter could shadow.
    """
    # This route composes its own refusal copy: a bulk read receipt has no
    # message in it and sends nothing, so the classifier's send-path sentences
    # are false about it (see ``receipts_refusal``).
    async with errors(request, receipts_refusal):
        result = await host(request).acknowledge_attention_many(
            [(item.session_id, item.completion_token, item.human) for item in body.items]
        )
        return CRUDResponse(status=200, message="Completion receipts marked read.", result=result)


@router.post(
    "/v1/desktop/sessions/{session_id}/notified", response_model=CRUDResponse[NotificationClaim]
)
async def notified(session_id: str, body: Notified, request: Request):
    """Claim the right to raise ONE banner for one completion.

    Called by the desktop app immediately before it constructs the OS
    notification, and only then: claim-then-deliver means the claimant has to
    be the deliverer, so a renderer that is going to suppress the banner
    (focused window, stale dedupe key) must not reach here. A claim taken for a
    toast nobody sees is delivered-to-nobody forever, and no other surface can
    ever pick it up.

    Cold and receipt-free, unlike ``/seen`` beside it: no bridge is acquired,
    no runtime is started, and neither ``unseen`` nor the read watermark moves.
    Notifying is not reading.
    """
    async with errors(request):
        await _refuse_remote_write(request, session_id, noun="notification")
        claimed = await host(request).claim_notification(session_id, body.completion_token)
        return reply({"claimed": claimed})


@router.get("/v1/desktop/tags", response_model=CRUDResponse[dict[str, Any]])
async def tags(request: Request):
    async with errors(request):
        return reply(await host(request).tags())


@router.put("/v1/desktop/tags", response_model=CRUDResponse[dict[str, Any]])
async def replace_tags(body: TagRegistry, request: Request):
    # Desired state is retry-safe and admits no work, so no receipt is needed.
    async with errors(request):
        try:
            return reply(
                await host(request).replace_tags([(tag.id, tag.name) for tag in body.tags])
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


async def _checklist_target(request: Request, session_id: str) -> pathlib.Path:
    # No bridge: viewing/ticking an old list must not start a turn or wake a
    # runtime. In particular a peer's row cannot fall back to a local file.
    kind, directory = await host(request).files_target(session_id)
    if kind == "peer":
        raise HTTPException(409, {"code": "session_is_remote"})
    if directory is None:
        raise KeyError(session_id)
    return directory


@router.get(
    "/v1/desktop/sessions/{session_id}/checklist", response_model=CRUDResponse[checklist.State]
)
async def session_checklist(session_id: str, request: Request):
    async with errors(request):
        directory = await _checklist_target(request, session_id)
        try:
            return reply(await run_interactive(request, checklist.read, directory))
        except OSError:
            raise HTTPException(503, {"code": "checklist_unavailable"}) from None


@router.put(
    "/v1/desktop/sessions/{session_id}/checklist", response_model=CRUDResponse[checklist.State]
)
async def change_checklist(session_id: str, body: checklist.Change, request: Request):
    async with errors(request):
        directory = await _checklist_target(request, session_id)
        try:
            return reply(await run_interactive(request, checklist.update, directory, body))
        except checklist.Conflict as exc:
            raise HTTPException(
                409,
                {
                    "code": "checklist_conflict",
                    "reason": exc.reason,
                    "source": exc.source,
                    "revision": exc.revision,
                },
            ) from None
        except (OSError, compression.ArchiveError):
            raise HTTPException(503, {"code": "checklist_unavailable"}) from None


@router.put("/v1/desktop/sessions/{session_id}/tags", response_model=CRUDResponse[dict[str, Any]])
async def session_tags(session_id: str, body: TagAssignment, request: Request):
    from local_operator.session.session_tags import TagRevisionConflict

    async with errors(request):
        await _refuse_remote_write(request, session_id, noun="tag assignment")
        try:
            return reply(
                await host(request).set_tags(
                    session_id, body.tags, body.primary, body.expected_revision
                )
            )
        except TagRevisionConflict as exc:
            raise HTTPException(
                409,
                _wd.desktop_refusal(error="Tags changed elsewhere.").envelope(code="tags_conflict")
                | {"result": exc.current},
            ) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


@router.post("/v1/desktop/sessions/{session_id}/pin", response_model=CRUDResponse[PinState])
async def pin(session_id: str, body: Pin, request: Request):
    """Set a session's durable pin to the state the caller asked for.

    THE PIN FILE IS NOW A CROSS-SURFACE CONTRACT. It began as the sidebar's own
    index and it is now the durable record two front ends share — the TUI writes
    it with f10 and reads it on every sidebar refresh, this route writes it for
    the desktop app, and the catalogue row below reports it — so a change to its
    shape is a coordinated change between the two surfaces and the backend, not
    a private refactor of a TUI index. It stays a bare JSON array of session
    directory names for the reasons `sidebar_pins` gives; nothing here adds a
    field to it.

    DESIRED STATE, NOT A TOGGLE. The TUI's verb is a toggle because it is a
    keypress; over HTTP a toggle is not idempotent, so a request retried after a
    dropped response flips the pin BACK and the user reports "the pin keeps
    un-pinning itself". The body therefore carries the state the caller wants
    and a retry lands on the same state — re-pinning a pinned session is a no-op
    that does not even rewrite the file, which is also what keeps a retry from
    reordering the user's pins (the store is newest-pin-first).

    RECEIPT-FREE, deliberately, unlike the mutating routes around it. Receipts
    buy at-most-once for calls that ADMIT WORK (a retried send must not run a
    turn twice); this call is idempotent by construction, which is strictly
    better than putting it on the ``ReceiptConflict`` 409 ladder.

    LAST WRITER WINS across processes, accepted and documented rather than
    fixed, and the unit of arbitration is the WHOLE LIST rather than this one id:
    every write is a read-modify-write of the entire index, so two presses
    landing inside one window do not merely arbitrate over the conversation they
    share — the later ``os.replace`` is what the file holds, and anything the
    earlier writer added in that same window is gone. That can be a pin to a
    DIFFERENT conversation.

    THAT LOSS IS NOT SOMETHING THIS ROUTE INTRODUCES. The store's own docstring
    already concedes it between two ``lop`` processes — the TUI was the only
    writer, not the only possible one — and what this route changes is how often
    the window is hit: a press here beside a press in the terminal is routine in
    a way two terminal processes colliding never was, so a few-microsecond race
    stops being a curiosity. A cross-process lock for a small index has no precedent in this
    codebase, the store's own docstring records why no read-back is wanted
    either, and the only consequence a user can observe is that two presses
    within one animation resolve to the second — the correct reading of their own
    two actions. Stated rather than left to the store's comment because the
    client reconciles its row on this answer: until the next catalogue read
    agrees, a pin the app just made is not yet durable, and it never is on a
    config root the backend cannot write.

    ID SHAPE AND IS-DIR ONLY. Deliberately NOT the ``is_user_session`` check its
    neighbour ``/seen`` applies: the sidebar pins delegated runs, and a route
    that refused to unpin one would leave a pin the user can see and cannot
    remove. Unknown and malformed ids both raise ``KeyError`` into ``errors()``
    above, which answers the generic 404 — the reader cannot act on the
    difference between the two, and inventing a code for it would be a
    distinction with no remedy behind it.
    """
    if session_id.startswith("cloud:"):
        from local_operator.server.routes.desktop_cloud_sessions import proxy_cloud_pin

        return await proxy_cloud_pin(session_id, body.pinned)
    async with errors(request):
        await _refuse_remote_write(request, session_id, noun="pin")
        return reply(await host(request).set_pin(session_id, body.pinned))


@router.post("/v1/desktop/sessions/{session_id}/archive", response_model=CRUDResponse[ArchiveState])
async def archive(session_id: str, body: Archive, request: Request):
    """Set a session's durable archive to the state the caller asked for.

    THE PIN ROUTE'S SHAPE, field for field, and for the same reasons — read that
    docstring before changing either, because the two are one convention:
    desired state rather than a toggle (a retry of a toggle flips the archive
    back and the user reports "the archive keeps un-archiving itself"),
    receipt-free because the call is idempotent by construction, last-writer-wins
    on the whole index across processes, and ID SHAPE AND IS-DIR as the only
    admission — deliberately NOT ``is_user_session``, because the sidebar can
    show a delegated run and a state the user can see must be a state the user
    can change.

    THE 200 REPORTS THE STATE THAT WAS ASKED FOR, which on a config root this
    process cannot write is not the state the store holds: ``set_archived``
    swallows its ``OSError`` and echoes the desired value, as ``set_pin`` does.
    The pin route's discipline, restated here because a reader of THIS docstring
    should not have to know the other one to learn that the response is a
    statement about intent rather than a durability claim (review round 1, NIT).
    A client that needs the store's own answer re-reads the listing, which is
    also what settles the two-writers race this route accepts.

    WHAT IT DOES NOT DO, because the pin route's silence about it was reasoned:
    archiving NEVER removes anything, so there is no guard, no refusal and no
    409 — the worst case is a flag on a conversation that is still on disk and
    still resumable by id. It also does not make the archived flag reachable in a
    listing: every surface that offers rows filters them out through the scan
    unless its own ``include_archived`` asked for them, so a client cannot
    archive a conversation and keep seeing it in a list it did not ask to change.

    A PEER'S SESSION IS ARCHIVED ON THE PEER, through the owner's own
    implementation (``mobility.lifecycle``): the archive index is a file beside the
    session, so writing it here would archive a conversation on a device that does
    not hold it — and the row the user sees would keep its state while the owner's
    own listing said the opposite. The 200 keeps this route's contract (the state the
    caller ASKED for), because that is what the client reconciles its row on, and an
    owner's refusal carries the owner's own sentence.
    """
    async with errors(request):
        remote = await _remote_lifecycle(
            request, session_id, action="archive" if body.archived else "unarchive"
        )
        if remote is not None:
            _bump_list_epoch(host(request))
            return reply(remote)
        return reply(await host(request).set_archived(session_id, body.archived))


@router.post(
    "/v1/desktop/sessions/{session_id}/temporary", response_model=CRUDResponse[TemporaryState]
)
async def temporary(session_id: str, body: TemporaryToggle, request: Request):
    """Make a conversation temporary, or keep it (desired state, like ``/archive``).

    ``{"temporary": true}`` marks it: it leaves every history listing and is
    deleted after its idle window. Refused 409 ``session_pinned`` /
    ``session_in_project`` / ``session_not_user``. ``{"temporary": false}`` is
    "Keep": always allowed, and idempotent. The UI owns the confirmation; the
    server does not confirm. A deleted temporary chat answers 404
    ``session_temporary_deleted`` with ``deleted_at``.
    """
    async with errors(request):
        return reply(await host(request).set_temporary(session_id, body.temporary))


@router.delete("/v1/desktop/sessions/{session_id}", response_model=CRUDResponse[DeletedSession])
async def delete_session_route(session_id: str, body: ConfirmDeletion, request: Request):
    """Permanently remove ONE conversation. Irreversible, so it is guarded.

    A DELETE WITH A BODY, which is unusual enough to state: the body is not
    parameters, it is the CONFIRMATION — the request is refused without it (422,
    see :class:`ConfirmDeletion`), so a client cannot reach this route by
    accident with the right URL and the wrong method. The alternative spellings
    were considered and rejected: a query parameter is invisible to anyone
    reading a log or a URL, and a header is a convention with no precedent in
    this API.

    THREE ANSWERS:

    * **200** — ``{"session_id", "deleted": true}``. The removal happened.
    * **404** — an unknown or malformed id, including a session the user did not
      open (a delegated subagent run). One generic answer for all of them, the
      pin route's rule: separate refusals would let an authenticated renderer
      enumerate the machine's store by the difference between them.
    * **409** — a hard guard refused, carrying the sentence that names the
      condition and its remedy (a live session, an armed wake, unread spooled
      mail, or a guard that could not be read). Not 404: the conversation exists
      and the user can see it. Not 500: nothing failed.

    WHAT IT REMOVES, exactly: the addressed session's own directory and nothing
    else. Subagent runs it launched live as SIBLINGS under ``sessions/`` and are
    not touched — the client is told that in the confirmation it shows BEFORE
    this call (the TUI states it in words), because a receipt is the wrong place
    to learn the blast radius of an irreversible act.

    Consistency for the two stores that mention sessions is FREE rather than
    handled here, and deliberately so: the pin and archive indexes both PRUNE AT
    READ against the store, so an id whose directory is gone reads back as
    neither pinned nor archived, and deletion needs no cooperation from either.
    The wake index is pruned by the deletion path itself (``cleanup``), and the
    search cache is keyed by ids the caller lists, so a stale entry is never
    consulted for a conversation that no longer exists.

    THE DAEMON'S OWN RESIDENCY IS NOT FREE, so the pool drops it explicitly
    (``DesktopSessions.forget``): a conversation this process has already opened
    is served from a resident bridge without re-reading the directory, so a
    deleted one stayed reachable — measured 200 on ``sessions.get`` and
    ``/history`` — until the daemon restarted, while a FRESH daemon over the same
    store answered 404 (desktop QA round 2, PR #390). After the fix every
    session-scoped route answers 404 for the removed id, exactly as a fresh daemon
    does, and that is measured rather than argued: the snapshot, ``/history``,
    ``/mcp``, ``/report`` and ``/failovers`` reads, the ``/pin`` and ``/archive``
    desired-state writes and the ``/seen`` receipt clear were each probed against
    both daemons after a delete, and every cell agrees.
    The RECORD plane needs no cooperation and gets none, which is the half that
    was already true: the catalogue (``GET /v1/desktop/sessions``) and the search
    digest are built from a store walk, so the id is simply gone from them —
    re-read after a delete, the catalogue lists the surviving conversation and
    nothing else. What a client holds until it re-reads is its own state, not this
    daemon's.

    A PEER'S SESSION IS DELETED ON THE PEER, through the owner's own
    implementation, and the 409 ``session_delete_refused`` SHAPE IS UNCHANGED: the
    sentence is the owner's (its guards are the ones that stat the records, the wake
    index and the spool) and the code is the family's, so a client that already
    branches on it needs no change. The confirmation is forwarded as the owner's own
    ``confirmed`` flag, which is what makes a delete without one a dry run rather
    than a deletion.
    """
    if session_id.startswith("cloud:"):
        from local_operator.server.routes.desktop_cloud_sessions import (
            proxy_cloud_delete,
        )

        res = await proxy_cloud_delete(session_id)
        if hasattr(res, "result"):
            _bump_list_epoch(host(request))
        return res
    async with errors(request):
        remote = await _remote_lifecycle(
            request, session_id, action="delete", confirm=bool(body.confirmed)
        )
        if remote is not None:
            _bump_list_epoch(host(request))
            return reply(remote)
        result = await host(request).delete(session_id)
    if result.get("deleted"):
        await _release_voice_slot(request, session_id)
    return reply(result)


async def _release_voice_slot(request: Request, session_id: str) -> None:
    """Clear the voice slot if the conversation just deleted held it.

    Best effort, never the answer: the delete already happened, and the voice
    routes treat a slot naming a missing directory as empty anyway. Clearing
    the file is what moves the machine feed's ``voice`` frame, so other windows
    learn voice is off without polling.
    """
    from local_operator.voice import slot as voice_slot

    config_dir = request.app.state.config_manager.config_dir
    # An unlocked read first, and the common answer ends here: on a machine that
    # never used voice this creates no ``voice/`` directory or lock file, and a
    # delete never waits on the slot lock (up to ``LOCK_WAIT_S``) for a session
    # that does not hold it. ``disable`` re-reads under the lock, so a slot that
    # moved after this read is left alone.
    if not voice_slot.is_voice_session(config_dir, session_id):
        return
    try:
        await run_interactive(request, voice_slot.disable, config_dir, session_id)
    except Exception:  # noqa: BLE001 - a busy or unreadable slot must not fail a delete
        logger.warning("voice slot not cleared after deleting %s", session_id, exc_info=True)


@router.post("/v1/desktop/sessions/{session_id}/watch", response_model=CRUDResponse[WatchReceipt])
async def watch(session_id: str, body: Watch, request: Request):
    if session_id.startswith("cloud:"):
        # Cloud presence beats are answered by the cloud stream/pump lease, never
        # by the local session pool (which 404s on `cloud:<id>`).
        return reply({"lease_seconds": 45})  # i18n: ignore wire field keys
    # READ: this is the renderer's presence BEAT (every 15 s), not a mutation of
    # the conversation. It must never be refused because an existing owner is
    # slow to answer — a lost beat costs one lease interval, while a 503 here
    # made the panel report a lost connection for a session that was running.
    # The visible lease this beat carries still CREATES residency (through
    # ``bridge.watch`` and its lease-warm loop); read mode bounds only the attach.
    # ``allow_draft``: the pane's watch beat for a new-chat draft is one of the
    # two users that hold its bridge across the engage (the other is
    # ``/events``), and the first beat is what arms ``_lease_warm_loop`` for a
    # warm the route may still be starting (spec §1.3).
    async with (
        errors(request),
        host(request).session(session_id, read=True, allow_draft=True) as bridge,
    ):
        await bridge.watch(body.subscription_id, visible=body.visible, can_notify=body.can_notify)
        return reply({"lease_seconds": 45})


@router.post("/v1/desktop/sessions/{session_id}/warm", response_model=CRUDResponse[WarmReceipt])
async def warm(session_id: str, body: Warm, request: Request):
    """Start this session's runtime without submitting anything to it.

    Closes the one gap that made the desktop app feel slower than the TUI:
    every other route here either reads or mutates, so the first message POST
    for a session paid the entire cold engage inline (1146 ms median; 12-42 ms
    once engaged). The renderer calls this on the first keystroke, so the spawn
    overlaps the time the user spends finishing their sentence.

    NOT THE ONLY WARM ANY MORE. The bridge also warms on a live VISIBLE watch
    lease, without going through this route, and keeps that intent across
    attempts: a live lease's warm is retried while it is live (see
    ``DesktopSessionBridge._lease_warm_loop``), paced by a bounded backoff after
    an attempt that failed. So a session the user is merely looking at is
    already warm when the first click arrives, and one attempted warm being
    lost is not the end of the intent. This route remains the renderer's
    explicit speculation and needs no change to keep working — it is the
    keystroke, which is a user action and is deliberately never paced.

    PRECONDITION, AND IT BINDS THE CALLER: a warm issued while nothing else
    holds the bridge is cancelled when its own request returns; the desktop UI
    satisfies this by firing the warm from the mounted, subscribed session
    panel. The bridge is reference-counted and detaching cancels an in-flight
    warm (a spawn must not outlive the facade it was started against), and this
    request is itself a user of that bridge. A caller with no subscription open
    therefore gets a 200, a ``warming`` receipt, and no warm — the send that
    follows pays the full cold engage exactly as it does today. Stated here
    because the symptom is a benchmark anomaly rather than a failure, and the
    next reader should not have to rediscover it from one.

    RECEIPT-FREE, unlike every mutating route beside it, and that is the point
    rather than an omission. Receipts buy at-most-once for calls that admit
    WORK, so a retried POST cannot run a turn twice. A warm admits nothing and
    is idempotent by construction, so a receipt would add a sqlite write per
    keystroke-debounce on the hottest new path in the app — and would put this
    route on the ``ReceiptConflict`` 409 ladder, where a speculative warm-up
    could answer a typing user with an error.

    ALWAYS 2xx FOR A WARMING FAILURE. The state at return time is genuinely
    "an engage was started"; what becomes of it is not this request's to
    report, and the send that follows reports it properly through its own
    ladder. The non-2xx answers that remain are the ones that mean the call
    itself was not admissible at all: an unknown session (404), a full
    bridge table (409), and a daemon that has LATCHED against new work (503,
    ``daemon-retiring``) — the last is the one refusal that says "this process is
    leaving", not "this call is wrong", so a client reconnects to the successor
    rather than retrying here, both from ``errors()``.

    ``body`` is declared and never read: it exists so FastAPI validates the
    request against a closed model. Dropping the parameter would make the route
    accept any JSON at all, which is the opposite of what the empty model is
    for.
    """
    if session_id.startswith("cloud:"):
        # WarmReceipt is `state` in warm/warming/cold; `lease_seconds` belongs to
        # `/watch` and previously triggered a ResponseValidationError 500 here.
        return reply({"state": "warming"})  # i18n: ignore receipt literal
    del body
    # ``allow_draft``: THIS is the engage for a new-chat pane — the warm that
    # must fire once ``/events`` holds the bridge, and the one lifetime the
    # feature adds nothing to (spec §0.1/§1.3).
    async with errors(request), host(request).session(session_id, allow_draft=True) as bridge:
        assert bridge.remote is not None
        # THE INDEX WARM RIDES THIS ROUTE (the per-session warm path), scheduled HERE
        # rather than before the admission checks (review round 3, F12): above this
        # line the call can still be refused — an unknown session (404) or a daemon
        # that has LATCHED against new work (503, ``daemon-retiring``) — and a
        # retiring daemon must not start a scan on its way out. Fire-and-forget by
        # contract: ``start_session_warm`` schedules and returns, never raises, and is
        # never awaited, so the engage below does not wait on a scan and a session
        # whose index cannot be warmed still opens, paying the scan itself.
        #
        # WHAT IT IS WORTH, stated honestly: the desktop UI fires ``sessions.warm``
        # on the FIRST KEYSTROKE while the manifest read on MOUNT already starts the
        # same refresh (``checkpoints_view`` -> ``start_refresh``), so the index half
        # usually JOINS a build that is already running. It is the anchor write the
        # stacked anchor change adds here that is new work on every open.
        warm_executors = getattr(request.app.state, "executors", None)
        if warm_executors is not None and start_session_warm is _DEFAULT_START_SESSION_WARM:
            start_session_warm(store_root(request), session_id, executors=warm_executors)
        else:
            start_session_warm(store_root(request), session_id)
        return reply({"state": await bridge.warm()})


def _work_is_running(remote: Any) -> bool:
    """Whether there is anything the interrupt rung would actually STOP.

    WHY THIS EXISTS AT ALL, and it is not an optimisation. Everything this route
    can stop is decided by the OWNER, but the answer the caller needs is a word —
    ``interrupted`` or ``idle`` — and the only structured read of the owner's
    state a follower has is its published roster. Without this, a press on a warm
    session that was merely sitting between turns ran an abort that stopped
    nothing and then reported ``interrupted``; that is exactly the class of
    overstatement the abort receipt itself was rewritten to remove, and it would
    stay invisible until something reads the field.

    The terms are the RUNG's own effects, one per thing ``abort`` does:

    * a live TURN — ``is_streaming``, the facade's own mirror of the canonical
      flag, and ``activity_phase_clock``, which is non-empty from the moment a
      turn's work begins until it ends. The second is not redundant: it covers
      the pipeline the streaming flag has not caught up with yet, which is the
      window a press would otherwise be swallowed in (see the LIMIT below);
    * a PARKED GATE — the orphan card that outlived its turn, which this rung
      settles (``_deny_pending_gates``). This term is why the predicate is not
      "is the follower streaming": that card is precisely the case the abort's
      deny-first ordering was added for, so a press that clears it DID do
      something and must not be answered ``idle``;
    * a running ``task`` JOB — a subagent, which the abort cancels;
    * a running GOAL LOOP — which the abort cancels;
    * a GOAL between two turns, being judged or about to continue — which the
      abort holds.

    A running ``bash`` job is deliberately NOT a term. Backgrounded jobs exist to
    outlive the turn that started them (``background=true``) and this rung never
    touches them, so a session whose only live work is one has nothing for an
    interrupt to stop — the receipt names those jobs as untouched, and a caller
    that wanted them gone has the Jobs surface.

    THE FIRST THREE READS ARE CLONE-FREE ON PURPOSE. ``is_streaming`` is the
    facade's mirror, and ``pending_gate``/``activity_phase_clock`` are the store's
    own documented copy-free seams. The roster itself is NOT: ``jobs`` is a mutable
    container, so the store deliberately keeps handing its readers a deep copy for
    it (``_SHAREABLE_STATE_FIELDS``), and one press therefore pays exactly one clone
    on this path — the overwhelmingly common press (a streaming turn) pays NONE,
    because it returns on the first read.

    LIMIT, STATED RATHER THAN HIDDEN: the owner's ``_turn_lock`` flush window is
    not visible from a follower at all, so a prompt admitted but not yet started
    cannot be told from an idle session by reading canonical state. The activity
    phase narrows that window to the admission-to-first-work gap, and a press CAN
    land in the gap: the desktop's liveness rides the live-event feed, which can
    outrun this predicate (the 2026-10-07 incident is that measurement), so this
    paragraph's old closing claim — "the residue is not reachable from the
    desktop" — is withdrawn rather than restated. The mitigation is the CALL
    SITE's, not this predicate's: see the RACE paragraph below.

    RACE, STATED RATHER THAN HIDDEN: the follower's roster can lag the owner by a
    delta. A stale ``True`` at worst reaches the abort a moment after the turn
    settled, which is the pre-existing behaviour of a press racing a turn's end.

    A STALE ``False`` IS NOT BENIGN, and the sentence that said it was — "a press
    cannot exist in a window where this predicate is false" — is REFUTED by the
    2026-10-07 incident rather than merely doubted. The premise was that the UI
    offers stop on the same ``streaming`` flag this reads, so the two cannot
    disagree; in production they CAN, because the UI's liveness rides the
    live-event feed while this predicate reads canonical state that a parked op
    chain can freeze at the previous turn boundary (see the route's ``execute``
    for the mechanism). The mitigation is NOT in this predicate — its terms stay
    exactly "what would the abort stop" — it is at the CALL SITE: a False from
    this function is presented as ``idle`` only while
    ``AttachedSession.canonical_current`` vouches the mirror is complete and
    current, and the unvouched case dials the owner instead.
    """
    if remote.is_streaming:
        return True
    if remote.pending_gate is not None:
        return True
    if remote.activity_phase_clock()[0]:
        return True
    state = remote.frontend_state
    # Bare attributes rather than getattr probes: the store hands out real
    # ``JobState`` rows (``_public_job`` detaches every one), so a probe would hide
    # a rename behind a silent ``""`` instead of failing, which is the opposite of
    # what this file's sibling reads want.
    if any(row.type == "task" and row.status == "running" for row in state.jobs):
        return True
    loop = state.loop or {}
    return loop.get("status") in {"running", "judging"} or goal_is_working(state)


def _running_work_counts(state: Any) -> tuple[int, int]:
    """(live subagents, live backgrounded ``bash`` jobs) from a published roster.

    Split by job TYPE because the two surviving kinds have different remaining
    levers and the notice a surface writes names one of them: a ``task`` row is
    a subagent, which the interrupt DID reach (so any row still running here
    refused to die), while a ``bash`` row was deliberately never touched and
    needs the Jobs surface. Collapsing them into one number would force the
    copy to say "3 things" about two situations with two different answers.

    Takes an already-read roster rather than the facade so one press reads the
    follower's canonical state once per question — before the press for "was
    there work", after it for "what survived" — instead of cloning it twice for
    one of them.
    """
    jobs = state.jobs
    running = [row for row in jobs if row.status == "running"]
    children = sum(1 for row in running if row.type == "task")
    background = sum(1 for row in running if row.type == "bash")
    return children, background


@router.post(
    "/v1/desktop/sessions/{session_id}/interrupt",
    response_model=CRUDResponse[InterruptReceipt],
)
async def interrupt(session_id: str, body: Interrupt, request: Request):
    """Stop this session's CURRENT WORK, and leave the session running.

    THE OP THE DESKTOP'S STOP BUTTON AND ESC MEAN, and the bug it fixes is
    that they meant nothing. The renderer posted ``sessions.command`` with
    ``command: "stop"``, which is not an ``OWNER_COMMAND``, so this API
    answered an ``native_action`` PRESENTATION for ``POST /v1/desktop/stop``
    and stopped no turn at all: the transport was fine and the button called
    the wrong op. Pointing it at ``/stop`` instead would have been worse than
    the bug — that route is the KILL SWITCH (deny gates, dispose, release the
    writer lease, unpublish, exit the runtime), and a control that promises
    "stop this session's current work" must not end the session.

    THE RUNG IT REUSES IS THE PHONE RELAY'S. ``abort`` already means exactly
    this on the control socket — stop the turn, cancel the children it
    started, leave the session and its process alive, and report honestly on
    what settled — so this route adds a way to REACH it from HTTP, not a
    second implementation of it. The mapping is one line in
    ``AttachedSession.interrupt`` (this route) to ``abort`` (the runtime op),
    and the name deliberately avoids ``/abort``: on this surface ``stop``
    already means "end the process", and a route one letter from it is a trap
    for the next reader.

    NO LADDER. A first press stops the turn and its children; a second press
    is simply a second interrupt, a no-op because nothing is left running. The
    keyboard's Esc ladder can afford a narrow first press because a second one
    is offered on screen (``DOUBLE_STOP_WINDOW_S``); this surface has no such
    offer and nothing rendering "press again", so a ladder here would be a
    press that does nothing once and explains itself nowhere. Backgrounded
    ``bash`` jobs are never touched — ``background=true`` exists so a build
    outlives the turn that started it — and the receipt names them.

    ``idle`` IS A SUCCESS, AND IT IS THE ANSWER FOR ANY SESSION WITH NOTHING TO
    STOP — WHEN THE FOLLOWER CAN PROVE IT. A cold session is NOT engaged to
    answer this (an interrupt is not a reason to spend a process, which is what
    ``warm`` is for), and a warm one that is merely sitting between turns is
    answered without dialling its owner at all — see ``_work_is_running`` for
    the terms, and note that a parked gate WITHOUT a live turn (the orphan card
    this release also taught ``abort`` to settle) counts as work, because that
    press really does clear the screen. A client putting an error in front of a
    press that had nothing to do would be reporting the user's own success as a
    failure, and a client told ``interrupted`` for a press that stopped nothing
    would be shown a success that did not happen.

    BUT ONLY A VOUCHED ``False`` MAY BE PRESENTED AS ``idle`` — the rule the
    2026-10-07 incident added. A slow head op parked the owner's op chain
    (``session/runtime/server.py`` chains ops per connection); the follower's
    canonical re-sync parked behind it; its store froze at the last turn
    boundary while the live turn's deltas buffered; ``_work_is_running`` read
    false on every term — and four stop presses (receipts 3891-3894) were
    answered ``idle`` with no dial, while the UI painted the live turn and the
    presses achieved nothing. So the shortcut now also requires
    ``AttachedSession.canonical_current``: a mirror whose own flags say it is
    mid-resync, owed a canonical re-sync, or recovering from a dropped socket
    cannot speak for the owner, and the press DIALS instead — the owner's
    receipt is the answer, and a dial that cannot complete is the ladder's 503,
    never ``idle``. The recovering half is the same rule one layer out: a
    dropped socket says nothing about the turn (the runtime is usually still
    running it), so it must not fold into the cold no-op either.

    "NO OWNER" MEANS ``owner_reachable``, NOT ``is_cold``, and the difference is
    the whole of review round 1's MAJOR-1: ``is_cold``'s third disjunct is a
    RESYNC state which is true of a connected, SERVING session for the duration
    of a frontend sync plus a history page load, so gating on it answered
    ``idle`` for a live streaming turn and stopped nothing — this PR's own defect
    class, arriving through its own new door.

    RECEIPTED ``retry_safe=True``, and both halves are deliberate. Receipted,
    because a retry after a lost response must not fire a second interrupt at a
    turn that has since moved on — the journal replays the stored answer
    verbatim. ``retry_safe=True``, because unlike ``/stop`` and ``/move`` the
    operation is idempotent: "make the current turn stop" creates and destroys
    nothing, and a pending row that never ran is re-executed to the same end.
    That is also why this route does NOT need ``/stop``'s ``assert_admitting``
    call before the claim (``desktop_lifecycle.stop``): its receipt is
    ``retry_safe=False``, so a claimed-but-unrun row is INDETERMINATE for the
    client, whereas here a retry is the remedy rather than a hazard.

    THE JOURNAL'S 409 ARM CANNOT FIRE HERE, and that is a property of the body
    rather than an omission (review round 1, MINOR-2). A receipt's fingerprint is
    a pure function of its request body, and this body has exactly one field, so
    the same ``request_id`` can only ever arrive with the same fingerprint —
    which replays — or with a body the closed model refuses, which is a 422
    before the journal is reached. ``extra="forbid"`` is what makes the second
    case a shape error rather than a silently-ignored extra, so nothing is lost
    by naming it plainly here instead of documenting a 409 a caller could never
    provoke. The journal's own rule is unchanged and tested where it lives
    (``test_receipts_survive_adapter_restart_and_reject_changed_body``).

    STATUS CODES are the shared ladder's, with one shape to state because it
    looks like a bug: an UNKNOWN session id and a MALFORMED one are both 404.
    The id validator raises ``KeyError`` for a bad shape, and ``errors()``
    answers that as "no such session" — deliberately not a 422, which is
    reserved for the BODY's shape (a non-UUID ``request_id``, or any extra
    field). 401 missing or wrong bearer, 403 a disallowed or browser-originated
    Origin, 503 a desktop capability that is not configured or an owner that
    cannot be reached (``ConnectionError``/``RuntimeError``/``TimeoutError``).
    """
    if session_id.startswith("cloud:"):
        from local_operator.server.routes.desktop_cloud_sessions import (
            proxy_cloud_interrupt,
        )

        return await proxy_cloud_interrupt(session_id)
    async with errors(request), host(request).session(session_id) as bridge:

        async def execute():
            assert bridge.remote is not None
            # NO REACHABLE OWNER is a no-op, NOT a runtime spawn — and the term is
            # REACHABILITY, deliberately not ``is_cold``. That property's third
            # disjunct is ``not _ready_for_events``, a RESYNC state which is true of
            # a connected, SERVING session for the whole of a frontend sync plus a
            # history page load: gating on it read a live streaming turn as `idle`
            # and stopped nothing, which is this PR's own defect class arriving
            # through its own new door (review round 1, MAJOR-1).
            #
            # ``recovering`` IS NOT "NO OWNER", though it is not reachable either.
            # A dropped socket says nothing about the turn — the runtime is
            # usually still running it — so folding recovery into this no-op
            # would answer the press ``idle`` while the OWNER may be mid-turn:
            # the 2026-10-07 shape one layer out. The press falls through to the
            # dial instead, and a dial that cannot be served is the ladder's 503,
            # never a claim this viewer cannot prove.
            if not bridge.remote.owner_reachable and not bridge.remote.recovering:
                return {
                    "status": "idle",
                    "receipt": "",
                    "children_running": 0,
                    "background_jobs": 0,
                }
            # NOTHING FOR THIS RUNG TO STOP IS THE SAME ANSWER as no owner to stop
            # it with: ``idle``, on a 200, without dialling — BUT ONLY when the
            # follower's own state says it can be trusted to speak for the owner
            # (``canonical_current``), because the roster this reads is only as
            # good as the feed that maintains it. The 2026-10-07 incident is that
            # sentence's counterexample: a slow head op parked the runtime's op
            # chain, the follower's canonical folds stalled behind it, the store
            # was frozen at the last turn boundary — and stop presses were
            # answered ``idle`` off a stale ``False``, which stopped nothing while
            # the owner was mid-turn. A mirror that cannot vouch for itself gets
            # DIALED: the owner's own receipt is the answer, and a dial that
            # cannot complete is the ladder's 503 (NOT ``idle``).
            # A dedicated local Computer owner may have an in-flight admission
            # or a worker between states even after the assistant settled. Only
            # that owner can stop it; never infer ownership from a peer's id.
            if (
                not _work_is_running(bridge.remote)
                and bridge.remote.canonical_current
                and (
                    getattr(bridge, "remote_row", None) is not None
                    or await run_open_meta(
                        request, read_desktop_shape, store_root(request) / "sessions" / session_id
                    )
                    != COMPUTER_SHAPE
                )
            ):
                # Nothing was stopped, so "what survived" is simply what is
                # running. ``children_running`` is zero by construction (a
                # running ``task`` job is a term above), while backgrounded
                # ``bash`` jobs are reported TRUTHFULLY rather than zeroed: the
                # press did not touch them, and a field that said "no jobs"
                # beside a build still going would be a lie told on a success.
                return {
                    "status": "idle",
                    "receipt": "",
                    "children_running": 0,
                    "background_jobs": _running_work_counts(bridge.remote.frontend_state)[1],
                }
            receipt = await bridge.remote.interrupt()
            _bump_list_epoch(host(request))
            # Read AGAIN, after the press: "what survived" is a different question
            # from "was there work", and the children settle in between.
            children_running, background_jobs = _running_work_counts(bridge.remote.frontend_state)
            return {
                "status": "interrupted",
                "receipt": receipt,
                "children_running": children_running,
                "background_jobs": background_jobs,
            }

        return reply(
            await receipts(request).run(
                session_id + ":interrupt:" + body.request_id,
                body.model_dump(),
                execute,
                retry_safe=True,
            )
        )


#: The job id a desktop cancel names, bounded the way the wire spells it
#: (``desktop-contract``'s ``jobId``: 1..64 characters). Deliberately NOT
#: patterned to the manager's 12-hex mint: ``AsyncJobManager.get`` also
#: resolves historical attempt ALIASES, and the lookup — never a regex — is
#: the one arbiter of whether an id names a job.
JobId = Annotated[str, Path(min_length=1, max_length=64)]

#: What a job cancel's refusal means, as an HTTP status. One table for every
#: refusal this route can surface, so the same mistake can never mean two
#: different statuses depending on which side raised it.
_JOB_STATUS_FOR_CODE = {
    # Our own payload could not be read — a protocol bug, not user input; the
    # same client-error class the wake/monitor ladders reserve for it.
    "jobs_invalid": 422,
    # The roster does not know the id: the frozen ``not_found`` class.
    "jobs_not_found": 404,
    # The row exists but was not running — the press asked for a stop that
    # cannot happen (it settled first, or a retried cancel arrived late).
    "jobs_not_cancelled": 409,
    # No manager attached — a session SHAPE, like the wake surface's
    # "unavailable" arm, so 409 rather than a transport 503.
    "jobs_unavailable": 409,
    # No live runtime to ask, or no receipt from the one asked: nothing was
    # cancelled and the client's move is to come back (the sibling routes' 503).
    "jobs_owner_unavailable": 503,
}


@router.post(
    "/v1/desktop/sessions/{session_id}/jobs/{job_id}/cancel",
    response_model=CRUDResponse[JobCancelReceipt],
)
async def cancel_job(session_id: str, job_id: JobId, request: Request) -> Any:
    """Cancel ONE background job on this conversation — the job rail's server half.

    ``POST`` rather than the wake/monitor cancels' ``DELETE``, and the
    difference is the resource's fate (the contract's own note): a cancelled
    wake or monitor is GONE from its listing, while a cancelled job is a row
    that stays and settles — the press is an action ON it, so the route is one
    too.

    WHO CANCELS. ``AsyncJobManager.cancel`` is the engine's one cancel call —
    the same call ``jobs op='cancel'`` makes — and the manager lives in the
    process that owns the session, so this route resolves the owner first and
    DELEGATES through ``route_shared_slash("jobs", …)`` to
    ``serving._jobs_slash`` inside that process (the wakes/monitors ladder's
    shape, deliberately the same seam). Nothing here cancels anything itself,
    and nothing here is a second mechanism: the runner's own cancellation
    semantics — a video runner's bounded ``best_effort_cancel`` — apply
    identically whoever asked.

    THE PRESS IS AN ACKNOWLEDGEMENT, NOT AN OUTCOME (the honesty rule every
    surface keeps): a 2xx says the manager received the cancel and signalled
    the job; only the job's own settle paints ``cancelled``. A refusal is a
    sentence the surface renders where it asked — the frozen ``not_found``
    phrase for an unknown id (the engine authors it from its own wording map,
    so no client has to substitute for it) and the engine's own "not
    cancelled (status: …)" sentence for a row that settled first.

    NO RECEIPT JOURNAL, the wake/monitor cancels' own reading: a retried
    cancel about a job the first attempt already stopped answers an honest
    refusal rather than a second side effect, so there is no duplicate a
    journal would prevent — and the call site sends no request id for one to
    claim on.
    """
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        cancelled = await _cancel_job_on_owner(bridge, session_id, job_id)
        _bump_list_epoch(host(request))
        return reply(cancelled)


async def _cancel_job_on_owner(bridge: Any, session_id: str, job_id: str) -> dict[str, Any]:
    """Ask the session's runtime to cancel one job, inside its own process.

    The route never holds a manager: job state lives in the runtime's
    ``AsyncJobManager``, and with no live owner there is nothing to reach (job
    state does not persist outside a runtime the way wake/monitor state does,
    so unlike those surfaces there is no cold path here — only an honest
    refusal). A RECOVERING facade is not folded into "no owner": it is dialled
    like a live one, and a dial that cannot be served is the ladder's 503
    (``runtime_unreachable``) — the interrupt route's own distinction, one
    rung over.
    """
    if not bridge.remote.owner_reachable and not bridge.remote.recovering:
        raise _job_refusal(
            503,
            "jobs_owner_unavailable",
            "The conversation has no live runtime, so the job cannot be cancelled.",
            session_id=session_id,
        )
    payload = json.dumps({"op": "cancel", "job_id": job_id})
    outcome = await bridge.remote.route_shared_slash("jobs", payload)
    if not isinstance(outcome, Mapping):
        # NOT a job refusal the runtime decided: the bridge answered nothing
        # at all (no ack shape from the owner). Nothing was cancelled, and the
        # client's move is to come back — the wake/monitor twins' 503 sentence
        # for the same state.
        raise _job_refusal(
            503,
            "jobs_owner_unavailable",
            "The conversation's runtime answered nothing for this job.",
            session_id=session_id,
        )
    if outcome.get("kind") == "error":
        data = outcome.get("data") or {}
        code = str(data.get("code") or "jobs_refused")
        raise _job_refusal(
            _JOB_STATUS_FOR_CODE.get(code, 409),
            code,
            str(outcome.get("text") or "The job was refused."),
            session_id=session_id,
        )
    data = outcome.get("data") or {}
    if not str(data.get("job_id") or ""):
        # AN OWNER THAT DOES NOT KNOW THE WORD. An older build falls through
        # the routed dispatch to its configuration notice — a non-error shape
        # with no job id — and reporting THAT as a receipt would be a silently
        # dead cancel with a 2xx (the class the wake/monitor routes exist to
        # remove), so an answer without a job id is treated as "no receipt".
        raise _job_refusal(
            503,
            "jobs_owner_unavailable",
            "The conversation's runtime did not confirm the job cancel.",
            session_id=session_id,
        )
    return {"job_id": str(data.get("job_id")), "cancelled": bool(data.get("cancelled"))}


def _job_refusal(status: int, code: str, message: str, *, session_id: str = "") -> HTTPException:
    """A job refusal, in the shape the wake and monitor surfaces' refusals use,
    so the desktop client unwraps all three families with one reader. The
    status is the caller's (the map's, or the ladder's own)."""
    detail: dict[str, Any] = {"code": code, "message": message}
    if session_id:
        detail["session_id"] = session_id
    return HTTPException(status, detail)


#: A supplement job id on a control route's path. Bounded, deliberately NOT
#: patterned: a stale id must REACH the runtime's identity gate and be refused
#: there (the neutral ``already finished`` receipt), not rejected as a shape
#: error here -- and the gate, never a regex, is the one arbiter of whether an
#: id names a job (the ``JobId`` rule above, one id space over).
SupplementJobId = Annotated[str, Path(min_length=1, max_length=64)]


class SupplementTarget(Input):
    """Which of an answer's supplement rows a control op names.

    ``anchor`` is the final assistant message id the row rides under -- the
    row's own ``anchor`` key (memo §2.4), which the TUI calls
    ``completion_anchor_id`` -- and every supplement op acts on the PAIR
    ``(anchor, job)``. The anchor is REQUIRED rather than resolved from the job
    id because the runtime's identity gate checks exactly this pair (C1b's
    review R1): a route that re-derived one half from the other would be a
    second lookup that can disagree with the one that decides. The bound
    mirrors the shipped renderer's schema (``desktop-contract``'s
    ``supplementAnchor``: 1..128), and journal entry ids are ``uuid4().hex``
    (32 chars), so it admits every real anchor.
    """

    anchor: str = Field(min_length=1, max_length=128)


class SupplementSteer(SupplementTarget):
    """The steer's body: the target pair plus the operator's instruction.

    ``text`` carries memo §2.7's bound at the wire
    (:data:`~local_operator.supplements.contract.STEER_TEXT_MAX_CHARS`), so an
    over-bound instruction is a 422 naming the field -- the same refusal the
    runtime's own dispatch makes for the same text, one layer earlier, where
    the caller's fix is a different body. A whitespace-only instruction is
    refused here for the same reason: the dispatch would answer it with an
    error frame ("supplement_steer needs a non-empty instruction"), which this
    family's ladder can only render as an unreachable owner -- a false
    statement about a body that was merely blank. The op itself still
    normalises the text (``steer_job``'s ``" ".join(...)``): the wire forwards
    the operator's words verbatim and the runtime is the one place they are
    flattened.
    """

    text: str = Field(min_length=1, max_length=STEER_TEXT_MAX_CHARS)

    @field_validator("text")
    @classmethod
    def _an_instruction_must_carry_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a steer instruction must not be blank")
        return value


async def _supplement_receipt(
    remote: Any,
    *,
    session_id: str,
    op: Literal["cancel", "steer", "restart"],
    anchor: str,
    job: str,
    text: str = "",
) -> dict[str, Any]:
    """Drive one supplement control op on the session's runtime and receipt its answer.

    THE ONE DISPATCH BEHIND THE THREE ROUTES BELOW, and the session DOOR stays in
    those routes rather than moving in here: the desktop plane's refusal-matrix
    walk (``tests/unit/server/test_serve_retire.py``) reads every module-level
    function that obtains a bridge as a route that must be listed and gated, and
    a helper holding the ``host(request).session(...)`` call would be a name no
    matrix row and no router could publish. The ops themselves live on
    the serving handle (``session/runtime/supplements.py``: ``cancel_job`` /
    ``steer_job`` / ``restart_job``, reached over the control socket by
    ``session/attached.py``'s facade methods), so this layer adds a way to
    REACH them from HTTP -- one line per op mapping to
    ``bridge.remote.supplement_*``, the interrupt route's own shape -- and not
    a second implementation of the state machine. Both consequences are
    deliberate: the runtime's identity gate and its journal-inside-the-write-
    lock invariants decide every act, and the receipt vocabulary is the
    runtime's own words (:class:`~local_operator.server.models.desktop_sessions.SupplementReceipt`).

    NO RECEIPT JOURNAL (the jobs-cancel route's own reading): the shipped
    client sends no request id for one to claim on -- these bodies carry
    identity and nothing else -- and a retried op that finds nothing live
    answers the neutral ``already finished`` receipt rather than a duplicate
    side effect, so there is no duplicate a journal would prevent.

    NO REACHABLE OWNER IS A REFUSAL, NOT A NO-OP: a supplement job exists only
    in a running runtime's memory, so a session with no live runtime has
    nothing this request could act on, and the sentence names the condition
    rather than a remedy that cannot help. The term is REACHABILITY,
    deliberately not ``is_cold`` (the interrupt route's lesson: a resyncing
    viewer reads cold while its owner keeps serving), and a RECOVERING facade
    is dialled like a live one -- a dropped socket says nothing about the job
    -- with a dial that cannot be served answered by the shared ladder's 503
    ``runtime_unreachable``.
    """
    if not remote.owner_reachable and not remote.recovering:
        raise _job_refusal(
            503,
            "supplements_owner_unavailable",
            "The conversation has no live runtime, so its highlights cannot be updated.",
            session_id=session_id,
        )
    if op == "steer":
        receipt = await remote.supplement_steer(anchor, job, text)
    elif op == "restart":
        receipt = await remote.supplement_restart(anchor, job)
    else:
        receipt = await remote.supplement_cancel(anchor, job)
    return {"op": op, "anchor": anchor, "job": job, "receipt": str(receipt)}


@router.post(
    "/v1/desktop/sessions/{session_id}/supplements/{job}/cancel",
    response_model=CRUDResponse[SupplementReceipt],
)
async def supplement_cancel(
    session_id: str, job: SupplementJobId, body: SupplementTarget, request: Request
):
    """Cancel the running attempt of one supplement job (the Highlights block's Cancel).

    WHY THIS ROUTE EXISTS, AND WHY HERE. The supplement control ops already
    ride the runtime's attach channel (memo §2.7), but the desktop renderer is
    HTTP-ONLY -- its IPC is main-process HTTP, with no attach channel to this
    daemon's runtimes -- so the block's controls were reachable from the TUI
    and the phone and not from the app, where a press answered 404. The fix
    belongs in this family rather than in the client because the runtime's ops
    are the one implementation of the semantics; the route is a door to them,
    and there is one route per op because the shipped client names three
    paths.

    WHAT THE CALLER GETS BACK. The runtime's receipt, verbatim, in
    ``SupplementReceipt``: ``cancelled`` when the running attempt was cut (the
    row's own settle is the durable evidence, exactly as it is for a job
    cancel), and the neutral ``already finished`` when there was nothing live
    to cut -- a settled job, one this runtime forgot, or a pair the identity
    gate refuses. THE NEUTRAL RECEIPT IS DELIBERATE (memo §2.7, reusing
    image-gen's ``ALREADY_FINISHED_NOTE``, which "must never wear the error
    ink or glyph"): a surface that lost a race with the job's own end must not
    be told something happened, and a press that changed nothing must not be
    rendered as a failure. A STALE JOB ID IS REFUSED BY THAT RECEIPT, NEVER
    RESOLVED onto the anchor's newer job: the runtime cuts only the task
    running under the exact ``(anchor, job)`` named (C1b's R1 identity gate),
    and this route passes the pair through untouched -- there is no lookup here
    that could re-point it.

    AUTHORISATION and RESPONSE POLICY are the family's, not re-decided here:
    the router's ``require_desktop`` dependency (bearer token, Origin
    allowlist, 503 while the plane is closed) gates every route in this module;
    a session this machine does not hold refuses through the pool's own lookup
    (404, and a peer's row through its own typed arms); and
    ``desktop_supplement_response_policy`` stamps ``nosniff`` +
    ``Cache-Control: no-store`` on every status of the ``/supplements/``
    namespace, errors included.

    REFUSALS: 503 ``supplements_owner_unavailable`` for a session with no live
    runtime (see the dispatcher above); the ladder's 404/409/503 for a session
    it cannot resolve; 422 for a body that is not exactly ``{anchor}``; and an
    owner that predates the op answers through the attach layer's error frame,
    which the ladder renders as its own 503.
    """
    async with errors(request), host(request).session(session_id) as bridge:
        assert bridge.remote is not None
        outcome = await _supplement_receipt(
            bridge.remote, session_id=session_id, op="cancel", anchor=body.anchor, job=job
        )
        _bump_list_epoch(host(request))
        return reply(outcome)


@router.post(
    "/v1/desktop/sessions/{session_id}/supplements/{job}/steer",
    response_model=CRUDResponse[SupplementReceipt],
)
async def supplement_steer(
    session_id: str, job: SupplementJobId, body: SupplementSteer, request: Request
):
    """Steer one supplement job: cut the in-flight attempt, start version + 1 with the text.

    The Adjust control's op (memo §2.7). NOT a turn: it never touches the
    session's turn lock, steering queue or model context -- it starts a new
    GENERATOR version with the operator's instruction, and the runtime's own
    ``steer_job`` owns every part of that distinction.

    THE QUEUE RULE IS THE RUNTIME'S (memo §2.9): when the named job is not the
    running one, the steer does not cut it -- it is queued behind the running
    job (depth 1; a newer request replaces the queued one) and runs when that
    job settles. The receipt is ``steering`` either way, BY DESIGN (the
    runtime's own test pins the queued case to the same word): it reports that
    the instruction was ACCEPTED, and this route neither claims nor implies
    that the new version started immediately. A pair the runtime cannot act on
    answers the neutral ``already finished`` (see ``supplement_cancel`` for the
    full receipt vocabulary and the family's authorisation, response policy and
    refusals).

    ``text`` is bounded at the wire (``SupplementSteer``: 1..500 chars,
    non-blank) and again by the runtime's dispatch, which is the owner of the
    spend this op authorises.
    """
    async with errors(request):
        from local_operator.guard.session_scope import is_session_sealed

        if await run_interactive(
            request.app, is_session_sealed, request.app.state.config_manager.config_dir, session_id
        ):
            raise HTTPException(
                409,
                {
                    "code": "session_guard_sealed",
                    "text": (
                        "This Guard work session is finished and read-only. "
                        "Start a new session to continue."
                    ),
                },
            )
        async with host(request).session(session_id) as bridge:
            assert bridge.remote is not None
            outcome = await _supplement_receipt(
                bridge.remote,
                session_id=session_id,
                op="steer",
                anchor=body.anchor,
                job=job,
                text=body.text,
            )
            _bump_list_epoch(host(request))
            return reply(outcome)


@router.post(
    "/v1/desktop/sessions/{session_id}/supplements/{job}/restart",
    response_model=CRUDResponse[SupplementReceipt],
)
async def supplement_restart(
    session_id: str, job: SupplementJobId, body: SupplementTarget, request: Request
):
    """Restart one supplement job: version + 1 with the previous instruction (the Retry).

    The Retry affordance's op, offered from ``failed``/``cancelled``/``done``
    (memo §2.7). It shares the steer's queue rule and receipt vocabulary --
    ``restarting`` on acceptance, the neutral ``already finished`` for a pair
    the runtime cannot act on -- and the steer's one distinction from a turn:
    it spends a generator call, never the session's turn machinery. See
    ``supplement_cancel`` for the family's authorisation, response policy and
    refusals, and ``SupplementReceipt`` for the vocabulary.
    """
    async with errors(request):
        from local_operator.guard.session_scope import is_session_sealed

        if await run_interactive(
            request.app, is_session_sealed, request.app.state.config_manager.config_dir, session_id
        ):
            raise HTTPException(
                409,
                {
                    "code": "session_guard_sealed",
                    "text": (
                        "This Guard work session is finished and read-only. "
                        "Start a new session to continue."
                    ),
                },
            )
        async with host(request).session(session_id) as bridge:
            assert bridge.remote is not None
            outcome = await _supplement_receipt(
                bridge.remote, session_id=session_id, op="restart", anchor=body.anchor, job=job
            )
            _bump_list_epoch(host(request))
            return reply(outcome)


@router.post(
    "/v1/desktop/sessions/{session_id}/working-directory",
    response_model=CRUDResponse[MoveReceipt],
)
async def move(session_id: str, body: MoveSession, request: Request):
    """Point a live session at ``body.cwd``, rebuilding its runtime if it has one.

    THE DESKTOP HALF OF THE TUI'S ``/move``, and the same operation: one
    implementation behind both surfaces (``move_session``), so "what does moving
    a session mean" has one answer. The desktop cannot reuse the TUI's route to
    it, because the TUI's is a key handler in the process that owns the session.

    WHY A DEDICATED ROUTE RATHER THAN ``/commands``. Three reasons, in order of
    weight. (1) The argument form cannot be answered through ``CommandReceipt``:
    its ``result`` is ``NativeAction | OwnerCommandResult``, a move produces
    neither, and adding a third member changes the renderer's shared
    ``SlashOutcome`` union and every consumer of it. (2) ``/commands`` executes
    slash commands and a move is not one — the runtime cannot respawn itself at
    a new cwd (its directory is baked in at spawn) and the state to change lives
    on the VIEWER, so routing it through a runtime slash handler would answer the
    user with the runtime's own "/move reads this machine's configuration…"
    notice: a false statement about ``move``, on a 200. (3) ``/warm`` is the
    structural precedent — both are lifecycle operations on this session's
    runtime, both have their own route, op and receipt. A move is a warm that
    goes somewhere else.

    ``/move`` ITSELF STAYS AS IT IS. It keeps its ``session.move`` destination in
    the command catalogue and stays out of ``OWNER_COMMANDS``: a bare ``/move``
    still answers a ``native_action`` (a request for PRESENTATION, claiming
    nothing ran) and the renderer opens its picker; a typed ``/move <path>`` is
    executed by the renderer calling THIS route. Nothing in the command path
    changes, so an older renderer against this backend still presents ``/move``
    correctly, and this backend against an older renderer is simply a route
    nobody calls.

    REACHABLE ONLY WITH ``features.session_move``, which is why that key is its
    own rather than a bump: a renderer that does not see it keeps its read-only
    working-directory chip and reports the degradation, exactly as it does
    today, instead of firing a request an older backend answers with a 404.
    That key is ``2`` from the exclusivity fence on, and a renderer additionally
    needs ``features.frontend_replace`` before it may offer the control: a move
    now refuses while another actual attach is registered (review R3) and while
    a mounted viewer cannot render the ``frontend.replace`` frame (review R4), so
    a renderer built for the unconditional ``1`` must not promise the old
    behaviour. Both refusals are 409s carrying the sentence to act on.

    WHAT THIS RESPONSE DOES NOT CLAIM: that the successor is up. The runtime
    leaves by the ``retiring`` route, and the successor is engaged by the retire
    frame on the BRIDGE (see ``DesktopSessionBridge._on_runtime_retired``), not
    by this request. The receipt says where the session now works and what
    happened to the old runtime; the renderer's chip settles when the successor
    binds and publishes its frontend state.

    RECEIPTED, unlike ``/warm`` beside it, because this DOES mutate: it writes
    the durable marker, may retire a runtime and may spend a spawn. The journal is
    AT MOST ONCE (``retry_safe=False``, review R1), and the reason is that a
    re-run is NOT provably a no-op: ``move_session`` answers ``unchanged`` only
    while the session is still in the directory the first attempt started from,
    and a relative target resolved after that attempt is resolved against the NEW
    directory (``child`` becomes ``child/child``) while an absolute one can undo a
    move that landed after it. A pending row is therefore INDETERMINATE — it
    answers the journal's own reconcile-before-retrying refusal, and a client
    that still wants the move issues a NEW request id. A row that finished
    replays its stored receipt verbatim, so a lost response is still recoverable;
    what no longer happens is raw re-execution.

    ``RuntimeError`` IS MAPPED TO 409 HERE, and that is the load-bearing line of
    this route. It is the SESSION's own refusal — "working right now", "too old
    to be moved", "could not move: <reason>" — and these are states of a HEALTHY
    session. ``errors()``'s ladder answers ``RuntimeError`` with its 503 sentence
    ("Session owner is unavailable. Reconnect and reconcile before retrying."),
    which would tell a user mid-turn that the backend is unreachable. The
    session's sentence is what the user needs, and 409 is the status the rest of
    this API uses for "your request is understood and refused".

    A REJECTED TARGET's own ``ValueError`` sentence (absent, not a directory,
    unenterable) is deliberately NOT caught here: the ladder already answers it
    with a 409 carrying the vetter's text, and catching it would be a second copy
    of that mapping to keep in step.

    ``MoveIndeterminate`` IS NOT A ``RuntimeError`` AND MUST NOT BECOME ONE. It
    is the other half of the split above (contract §A): the retire REQUEST
    reached the owner and no definitive answer came back, so the owner may
    already have accepted the new directory. ``errors()`` answers it with 503,
    which is the ladder's own "reconcile before retrying" answer, and nothing is
    rolled back — restoring the old marker there would overwrite a committed move
    with a stale one.
    """
    async with errors(request), host(request).session(session_id) as bridge:

        async def execute():
            try:
                moved = (await move_session(bridge, body.cwd)).model_dump(mode="json")
                _bump_list_epoch(host(request))
                return moved
            except RuntimeError as error:
                raise HTTPException(409, str(error)) from None

        # ONE OWNED TASK covering receipt claim → serialized move → receipt
        # finish, awaited under a shield-and-JOIN loop (review R2 / QA Q2).
        #
        # WHY NOT A DIRECT AWAIT. Cancelling this coroutine — the HTTP waiter
        # going away, a server shutdown — must not cancel the transaction: the
        # marker writer and the retire are already in flight, and a task
        # cancelled out of that releases ``move_lock`` while its filesystem work
        # is still running, so a later writer can overwrite a committed marker
        # with the cancelled request's directory. ``asyncio.shield`` alone is
        # not enough either, because its own await is still cancellable — hence
        # the loop in :meth:`_join_owned`, which rejoins after repeated
        # cancellation and re-raises the operation's real exception.
        operation = asyncio.create_task(
            receipts(request).run(
                session_id + ":" + body.request_id,
                body.model_dump(),
                execute,
                # AT MOST ONCE (review R1). A PENDING row is INDETERMINATE, not
                # retryable: re-executing it would resolve a relative target
                # against the directory the first attempt may already have moved
                # to (`child/child`), and an absolute one could undo a later
                # accepted move. A finished row still replays its stored receipt
                # exactly, and reusing the id with different input still
                # conflicts — only the raw re-execution goes away.
                retry_safe=False,
            )
        )
        return reply(await _join_owned(operation))


def _sse_data(frame: Any) -> str:
    """One SSE ``data:`` record for ``frame``; synchronous so it can run in a thread.

    ``wire_json_chunks`` is shared with ``session.row_clip`` on purpose: the
    row and page budgets are counted in exactly this encoding, so the bound and
    the record it bounds cannot drift apart. The snapshot frame's encode is
    split into ~``BATCH_BYTES`` C calls so the GIL is handed over between them
    while the bytes stay identical to one ``wire_json`` call (pinned by test).
    Pre-encoded fan-out frames (:class:`PreEncodedFrame`) already carry the
    exact wire chunk and return in O(1) without re-serializing per subscriber.
    """
    if isinstance(frame, PreEncodedFrame):
        return frame.sse_chunk
    return "data: " + "".join(wire_json_chunks(frame)) + "\n\n"


#: A first-snapshot open (route entry -> the snapshot frame's wire text ready)
#: slower than this logs ONE ``[open-slow]`` stage line. Same always-on
#: diagnostic shape as ``frontend_state``'s 50 ms slow-apply warning: numbers
#: only, never conversation content, and negligible when fast (a few monotonic
#: reads already on the open path).
OPEN_SLOW_THRESHOLD_S: Final[float] = 0.3


def _slow_open_fields(
    session_id: str, timing: OpenFrameTiming, now: float
) -> dict[str, Any] | None:
    """The ``[open-slow]`` stage breakdown, or ``None`` when the open was fast.

    Stages are raw milliseconds (the warning formats them with ``%.1f``);
    ``-1.0`` marks a stage that did not run on this open. ``preheader_ms`` is
    route entry -> response start (pool acquire, cold facade build, and the
    inline read-attach grace only on traced opens), ``pool_queue_ms`` is the
    wait for a ``_snapshot_pool`` worker to start the wire build,
    ``attention_ms``/``history_ms`` are the parallel snapshot reads,
    ``rest_ms`` is the snapshot total less the longest parallel wait in the
    same gather (``attention_ms``, ``history_ms`` and the read-attach gate's
    completion offset: the real uncovered capture/wire-build time),
    ``gen_snapshot_ms`` is generator start -> snapshot frame built, and
    ``encode_ms`` is the SSE encode (``_sse_data``).

    THE READ-ATTACH GRACE LIVES INSIDE THE SNAPSHOT, NOT THE PREHEADER. A
    normal open's bounded read-attach wait runs as the bridge's gate task
    (``_await_open_attach_gate``) and the snapshot gather joins it beside the
    history/attention reads, so its wait is part of ``snap_total_ms`` and
    counted in ``rest_ms``'s parallel maximum; ``attach_ms`` still spans from
    the read-attach start mark to the gate's end, now split into
    ``gate_delay_ms`` (delay before the wait actually began: lock section +
    event-loop starvation) and ``gate_wait_ms`` (the bounded wait itself),
    with ``attach_landed`` 1 when the wait ended because the attach task
    completed, 0 when the grace expired and -1 when no gate wait ran (e.g. the
    cold-built no-claim-mirror skip). Traced opens keep the inline wait, so
    their gate wait sits in ``preheader_ms`` instead.

    The trailing ``lock_held_ms``/``birth_await_ms``/``cold_ms`` are the
    facade-build sub-phase split (``lock_held_ms`` is the bridge lock held;
    the lock wait is ``bridge_lock_ms`` above, the trace row's
    ``lock_wait_ms``; ``birth_await_ms`` is ``run_open_meta``; ``cold_ms`` is
    ``AttachedSession.cold``), ``-1.0`` when that sub-phase did not run.
    """
    open_s = now - timing.route_at
    if open_s <= OPEN_SLOW_THRESHOLD_S:
        return None

    def ms(seconds: float | None) -> float:
        return -1.0 if seconds is None else seconds * 1000.0

    snap_total_s = timing.snap_total_s
    parallel_s = max(
        timing.attention_s or 0.0,
        timing.history_s or 0.0,
        timing.gate_join_s or 0.0,
    )
    rest_s = None if snap_total_s is None else max(0.0, snap_total_s - parallel_s)
    return {
        "session": session_id,
        "chars": timing.chars or 0,
        "open_ms": open_s * 1000.0,
        "preheader_ms": ms(timing.preheader_s),
        "pool_queue_ms": ms(timing.pool_queue_s),
        "attention_ms": ms(timing.attention_s),
        "history_ms": ms(timing.history_s),
        "rest_ms": ms(rest_s),
        "snap_total_ms": ms(snap_total_s),
        "gen_snapshot_ms": ms(timing.gen_snapshot_s),
        "encode_ms": ms(timing.encode_s),
        "locate_ms": ms(timing.locate_s),
        "bridge_lock_ms": ms(timing.bridge_lock_s),
        "facade_ms": ms(timing.facade_s),
        "attach_ms": ms(timing.attach_s),
        "subscribe_ms": ms(timing.subscribe_s),
        "fork_ms": ms(timing.fork_s),
        "header_ms": ms(timing.header_s),
        "offload_queue_ms": ms(timing.offload_queue_s),
        "history_worker_ms": ms(timing.history_worker_s),
        "history_resume_ms": ms(timing.history_resume_s),
        "history_read_ms": ms(timing.history_read_s),
        "history_size_ms": ms(timing.history_size_s),
        "history_select_ms": ms(timing.history_select_s),
        "history_assemble_ms": ms(timing.history_assemble_s),
        "history_stream_ms": ms(timing.history_stream_s),
        "history_select_cpu_ms": ms(timing.history_select_cpu_s),
        "history_assemble_cpu_ms": ms(timing.history_assemble_cpu_s),
        "history_select_retry": (
            -1 if timing.history_select_retry is None else timing.history_select_retry
        ),
        "condensed_state": timing.condensed_state or "none",
        "gate_delay_ms": ms(timing.gate_delay_s),
        "gate_wait_ms": ms(timing.gate_wait_s),
        "attach_landed": (
            -1 if timing.attach_landed is None else (1 if timing.attach_landed else 0)
        ),
        "lock_held_ms": ms(timing.lock_held_s),
        "birth_await_ms": ms(timing.birth_await_s),
        "cold_ms": ms(timing.cold_s),
    }


def _facade_build_fields(session_id: str, timing: OpenFrameTiming) -> dict[str, Any]:
    """The always-on facade-build sub-phases for the durable ``op:"switch"`` row.

    Empty unless this open awaited a facade build (``OpenFrameTiming.facade_built``:
    the bridge's ``_ensure_facade`` on a cold or joined single-flight build). A
    resident or warm-prewarm open awaited no build and leaves its row unchanged.
    Otherwise the numbers are the same stages the ``[open-slow]`` line carries:
    ``bridge_lock_ms`` (the acquire lock wait, the trace row's ``lock_wait_ms``),
    ``lock_held_ms`` (bridge lock held), ``facade_ms`` (the awaited build; the
    remaining wait when this open joined another caller's in-flight build),
    ``birth_await_ms`` (``run_open_meta``) and ``cold_ms``
    (``AttachedSession.cold``), with ``-1.0`` for a sub-phase that did not run
    (a peer-viewer facade calls neither). The slow line only fires past
    ``OPEN_SLOW_THRESHOLD_S``; a fast open that still paid a cold build keeps
    its attribution here.
    """

    if not timing.facade_built:
        return {}

    def ms(seconds: float | None) -> float:
        return -1.0 if seconds is None else seconds * 1000.0

    return {
        "session": session_id,
        "bridge_lock_ms": ms(timing.bridge_lock_s),
        "lock_held_ms": ms(timing.lock_held_s),
        "facade_ms": ms(timing.facade_s),
        "birth_await_ms": ms(timing.birth_await_s),
        "cold_ms": ms(timing.cold_s),
    }


def _log_slow_open(session_id: str, timing: OpenFrameTiming, now: float) -> dict[str, Any] | None:
    """Emit the ``[open-slow]`` stage breakdown when the open crossed the threshold.

    Returns those same stage fields (``None`` when the open was fast) so the
    route can also attach them to the durable interaction-timing row: the
    warning rides the serve process's stderr pipe, which can lose its reader,
    while ``desktop-interactions.log`` keeps the diagnosis. The warning line
    itself is unchanged.
    """
    stages = _slow_open_fields(session_id, timing, now)
    if stages is None:
        return None
    logger.warning(
        "[open-slow] session=%s chars=%d open_ms=%.1f preheader_ms=%.1f "
        "pool_queue_ms=%.1f attention_ms=%.1f history_ms=%.1f rest_ms=%.1f "
        "snap_total_ms=%.1f gen_snapshot_ms=%.1f encode_ms=%.1f "
        "locate_ms=%.1f bridge_lock_ms=%.1f facade_ms=%.1f attach_ms=%.1f "
        "subscribe_ms=%.1f fork_ms=%.1f header_ms=%.1f offload_queue_ms=%.1f "
        "history_worker_ms=%.1f history_resume_ms=%.1f history_read_ms=%.1f "
        "history_size_ms=%.1f history_select_ms=%.1f history_assemble_ms=%.1f "
        "history_stream_ms=%.1f history_select_cpu_ms=%.1f history_assemble_cpu_ms=%.1f "
        "history_select_retry=%d "
        "condensed_state=%s gate_delay_ms=%.1f gate_wait_ms=%.1f attach_landed=%d "
        "lock_held_ms=%.1f birth_await_ms=%.1f cold_ms=%.1f",
        stages["session"],
        stages["chars"],
        stages["open_ms"],
        stages["preheader_ms"],
        stages["pool_queue_ms"],
        stages["attention_ms"],
        stages["history_ms"],
        stages["rest_ms"],
        stages["snap_total_ms"],
        stages["gen_snapshot_ms"],
        stages["encode_ms"],
        stages["locate_ms"],
        stages["bridge_lock_ms"],
        stages["facade_ms"],
        stages["attach_ms"],
        stages["subscribe_ms"],
        stages["fork_ms"],
        stages["header_ms"],
        stages["offload_queue_ms"],
        stages["history_worker_ms"],
        stages["history_resume_ms"],
        stages["history_read_ms"],
        stages["history_size_ms"],
        stages["history_select_ms"],
        stages["history_assemble_ms"],
        stages["history_stream_ms"],
        stages["history_select_cpu_ms"],
        stages["history_assemble_cpu_ms"],
        stages["history_select_retry"],
        stages["condensed_state"],
        stages["gate_delay_ms"],
        stages["gate_wait_ms"],
        stages["attach_landed"],
        stages["lock_held_ms"],
        stages["birth_await_ms"],
        stages["cold_ms"],
    )
    return stages


@router.get("/v1/desktop/sessions/{session_id}/events")
async def events(
    session_id: str,
    request: Request,
    epoch: str | None = Query(default=None, max_length=128),
    after_seq: int = Query(default=0, ge=0),
    frontend_replace: int = Query(default=0, ge=0),
    entry_ts: int = Query(default=0, ge=0),
    open_frame: int = Query(default=0, ge=0),
    condensed: Annotated[int, Query(ge=0, le=1)] = 0,
    display_mode: Literal["by-turn", "by-response"] = "by-turn",
    hide_cross_session: Annotated[int, Query(ge=0, le=1)] = 0,
    journal_order: Annotated[int, Query(ge=0, le=1)] = 0,
    order_ids: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=128)]] | None,
        Query(max_length=512),
    ] = None,
    peer_journal_source: Annotated[int, Query(ge=0, le=1)] = 0,
    supplements: int = Query(default=0, ge=0),
    inline_ui: Annotated[int, Query(ge=0, le=1)] = 0,
    inline_ui_provider_login: Annotated[int, Query(ge=0, le=1)] = 0,
    inline_ui_image_grid: Annotated[int, Query(ge=0, le=1)] = 0,
    # Viewer-declared (QA F5 on #3762): a client that can paint nested
    # write/edit binding rows sends 1; default 0 serves today's rows exactly.
    diff_bindings: Annotated[int, Query(ge=0, le=1)] = 0,
    # Opt-in snapshot-free delta resume on warm revisit when epoch + after_seq
    # match the bridge's replay ring buffer (gap == False). Annotated default
    # ``False`` keeps direct Python calls to ``routes.events(...)`` falsy
    # instead of receiving a truthy ``Query`` sentinel.
    delta_resume: Annotated[bool, Query()] = False,
):
    if session_id.startswith("cloud:"):
        from local_operator.server.routes.desktop_cloud_sessions import (
            cloud_session_stream,
        )

        return await cloud_session_stream(session_id, request=request)
    # WHETHER THIS OPEN PAINTS THE PAGE (``open_frame=1`` / ``condensed=1``) OR
    # IS A BARE SUBSCRIPTION. A bare ``GET .../events`` with neither is a
    # headless lease/watch stream -- the desktop main process's computer-use
    # lease reopens it with NO query after every serve move -- and it is NOT an
    # interactive paint: it passes ``interactive_open=False`` to its acquire so
    # it yields to in-flight paint opens instead of cold-building inside a
    # click's wait window, it takes the transcript-index paint hold with
    # ``note_activity=False`` (its scan hold is for its own frame; it must not
    # stamp the process-wide interactive-open activity window for the whole
    # watch stream), its release does not credit the boot first-paint gate's
    # ``_interactive_served``, and it does not stamp ``note_view_open`` -- the
    # warm queue keeps following the on-screen conversation, not the lease.
    # IT DOES TAKE THE ADMISSION HOLD (``hold_interactive_open``): a bare open
    # cold-builds its facade too (0.136.34 live receipt, 06:49:08: open 548.9
    # ms, facade 456.5 ms), and with its hold uncounted the boot handoff tail's
    # patient prewarm ran on top of that build (handoff warm 227.3 -> 542.7
    # ms). The hold is released when the snapshot frame is written, never at
    # stream end, so a long-lived lease stream holds admission only for its
    # own first frame. One predicate for these uses, computed once at route
    # entry.
    paint_open = bool(open_frame == 1 or condensed == 1)
    # Per-open stage marks (always on, a few monotonic reads): the first
    # snapshot's slow-open warning is logged from this carrier.
    open_timing = OpenFrameTiming(time.monotonic())
    scope = getattr(request, "scope", None)
    ingress_trace = (
        scope.get(early_paint_hold.TRACE_SCOPE_KEY)
        if open_trace.enabled() and scope is not None and paint_open
        else None
    )
    if ingress_trace is not None:
        ingress_trace.start()
    # Acquire BEFORE returning response headers: invalid identity/capacity must
    # return JSON status, not a misleading 200 followed by a broken SSE stream.
    # ``allow_draft``: the pane's subscription is the bridge user that holds a
    # draft across its engage — the pane opens this stream before it warms, and
    # the warm is cancelled on detach precisely because this is the user whose
    # absence would leave a runtime with nobody to serve (spec §1.3).
    pool = host(request)
    # THE PAINT HOLD (CORE-PROFILE L2; ``transcript_index``'s "The paint hold"):
    # from here until the snapshot frame below has been written, a refresh that
    # would be a cold, unpayable full scan of this journal -- started by this
    # open's own frame read, its journal-order correction, or the parallel
    # ``/checkpoints`` -- waits instead of competing with the first paint for
    # the GIL. Taken BEFORE the acquire, because the cold facade build is part
    # of what the first frame waits on. Released on EVERY exit: the snapshot
    # written, an acquire/subscribe failure (the ``except`` just below), and
    # ``release_once`` -- which the generator's teardown and the response's
    # background task both reach on a disconnect or a never-consumed body. The
    # release is idempotent, and the index module's ceiling bounds a leak.
    # Keyed by the POOL's root: `host()` builds that pool from the app's config
    # dir, and every `start_refresh` on this plane keys by the bridge's root --
    # which is this same value. Read off the pool rather than off `app.state`
    # because the reduction some callers build is a request whose state carries
    # only the pool (`SimpleNamespace`), and the app-state attribute is not part
    # of what this route needs.
    # THE ADMISSION HOLD COVERS EVERY ``/events`` OPEN, PAINT OR BARE: the
    # renderer's first paint (``open_frame`` / ``condensed``) and a bare
    # headless lease/watch stream alike, from route entry to the snapshot frame
    # (released by ``release_paint`` below). It exists for the open's first
    # frame -- the cold facade build is part of what that frame waits on -- and
    # the route releases it as soon as the snapshot is written, so a lease
    # stream that stays open for hours holds admission only for its own first
    # frame. What stays PAINT-ONLY is the gate credit (``paint=paint_open``:
    # a bare lease must not release the parked handoff tail through
    # ``_interactive_served``) and the transcript-index activity window
    # (``note_activity=paint_open``): a lease's long-lived watch hold must not
    # defer unrelated background builders for its lifetime.
    release_index_hold = transcript_index.hold_paint(
        pool.root, session_id, note_activity=paint_open
    )
    release_admission = pool.hold_interactive_open(session_id, paint=paint_open)
    # THE SESSION BEING OPENED NOW: if it is parked in the boot-handoff tail (a
    # click on a carried id that was not the first carried id), promote it to the
    # front of the warm queue and focus-protect it ahead of the rest of the tail.
    # Cheap bookkeeping, never a build (the open's own acquire owns the facade).
    # Must never fail an open.
    note_interactive_open = getattr(pool, "note_interactive_open", None)
    if callable(note_interactive_open):
        note_interactive_open(session_id)
    if paint_open:
        # RESTAMP THE INTERACTIVE-OPEN WINDOW FOR THIS SESSION right before the
        # cold facade build (``pool.session`` -> ``AttachedSession.cold`` ->
        # ``defer_to_interactive_open_async(session_id=...)``). The paint hold
        # above already stamped it, but the stamp is process-wide and its
        # session id can be overwritten by another hold's RELEASE in the switch
        # moment (the previous conversation's stream tears down after the new
        # one opened, and its trailing stamp names the OLD session). With the
        # identity stolen, THIS conversation's own cold build would sleep out a
        # deferral budget for a window its own click started. One monotonic
        # write, no build; a bare lease open (``paint_open`` False) stays
        # unstamped so a long-lived watch stream never defers background work.
        transcript_index.note_interactive_open(session_id)

    def release_paint() -> None:
        release_index_hold()
        release_admission()

    # R1 HANDOFF: a first-paint open was already holding since before the
    # middleware stack (``server.early_paint_hold``). Dropped only AFTER the
    # route's hold is taken, so the count never reaches zero in between, and
    # from here on the snapshot-frame release above is the only one owed.
    early_paint_hold.hand_off(scope)
    # Keep one acquire for the OPEN handshake. Omit the trace keyword on the
    # untraced path; otherwise carry this request's trace explicitly because the
    # single-flight lookup and bridge are shared by concurrent streams.
    session_options: _EventsSessionOptions = (
        {} if ingress_trace is None else {"ingress_trace": ingress_trace}
    )
    context = pool.session(
        session_id,
        read=True,
        allow_draft=True,
        interactive_open=paint_open,
        # This open took its own admission hold above; its acquire yields to
        # every open PAST admission but never to that hold or to another bare
        # open still parked at admission, and admits this hold once it passes.
        own_admission_hold=release_admission,
        timing=open_timing,
        **session_options,
    )
    try:
        async with errors(request):
            bridge: DesktopSessionBridge = await context.__aenter__()
            try:
                # ADDITIVE NEGOTIATION (contract §C). ``frontend_replace=1`` says
                # this renderer can consume the desktop-only ``frontend.replace``
                # frame; an older client sends nothing, the parameter defaults to 0,
                # and the move path then refuses rather than leaving that mounted
                # viewer stale. The flag is retained on the subscription so the
                # fence in ``subscribe`` can refuse a LEGACY mount during a move.
                #
                # ``supplements=1`` is the same kind of declaration for the
                # ``supplements-v1`` family (memo §2.7): only a subscriber that
                # sends it is handed ``supplement_progress`` frames -- live or from
                # replay -- so an older renderer never meets the family. The rows
                # themselves are journaled either way; this gates the live carriage,
                # not the record.
                subscribe_at = time.monotonic()
                sub = bridge.subscribe(
                    frontend_replace=bool(frontend_replace),
                    supplements=bool(supplements),
                    diff_bindings=bool(diff_bindings),
                    journal_order=bool(journal_order),
                    peer_journal_source=bool(peer_journal_source),
                    inline_ui=bool(inline_ui),
                    inline_ui_provider_login=_provider_login_read_capable(
                        inline_ui, inline_ui_provider_login, bridge
                    ),
                    inline_ui_provider_login_requested=bool(inline_ui_provider_login),
                    inline_ui_image_grid=_image_grid_read_capable(
                        inline_ui, inline_ui_image_grid, bridge
                    ),
                    inline_ui_image_grid_requested=bool(inline_ui_image_grid),
                )
                open_timing.subscribe_s = time.monotonic() - subscribe_at
            except LegacySubscriberDuringMove as error:
                await context.__aexit__(None, None, None)
                raise HTTPException(409, str(error)) from None
            except BaseException:
                await context.__aexit__(None, None, None)
                raise
    except BaseException:
        release_paint()
        raise
    # LAST-VIEWED recency for the after-detach warm rebuild (F3): a session a
    # viewer actually opened is the likeliest switch-back target once its
    # stream ends and the bridge goes idle. Recording must never fail an open.
    note_viewed = getattr(pool, "note_viewed", None)
    if callable(note_viewed):
        note_viewed(session_id)
    # THE SESSION THE UI HAS OPEN (distinct from note_viewed, which is also
    # stamped when a stream ENDS and so can name a session the user already
    # left): the warm queue keeps this id sticky and warms it ahead of the
    # sidebar list, and the serve-move handoff leads with it. ONLY a first-paint
    # open counts: ``paint_open`` (``open_frame`` / ``condensed``) asks for the
    # page the renderer paints, while a bare ``/events`` subscription with
    # neither is a headless lease/watch stream (the desktop main process's
    # computer-use lease opens ``.../events`` with NO query) and must not
    # displace the conversation on screen in that ordering. Must never fail an
    # open.
    note_view_open = getattr(pool, "note_view_open", None)
    if callable(note_view_open) and paint_open:
        note_view_open(session_id)
    # COLD-CLICK FOLLOW-UP (F3): a click that paid the cold facade build proves
    # this is a session the user actually opens. Remember it (bounded focus
    # marker) so once this viewer's bridge goes idle its detach re-warms THIS
    # session ahead of the sidebar head and the next switch back is warm.
    if getattr(open_timing, "facade_cold_open", False):
        note_cold_open = getattr(pool, "note_facade_cold_open", None)
        if callable(note_cold_open):
            note_cold_open(session_id)

    # The bridge is acquired ABOVE, before any response exists, so that an
    # invalid session or a full subscriber table is a JSON error rather than a
    # 200 followed by a broken stream. That leaves the release owed by
    # something other than the generator: if the generator is never consumed --
    # the client disconnects between headers and body, or the response is
    # discarded before iteration -- its `finally` never runs and the bridge
    # stays acquired for the process's lifetime, holding a session attached.
    #
    # Released exactly once, from whichever path gets there first: the
    # generator's own teardown for a stream that ran, and the response's
    # background task for one that never did.
    released = False

    async def release_once() -> None:
        nonlocal released
        if released:
            return
        released = True
        release_paint()
        if opening:
            # Read for the status, then never sent: nothing else will close it.
            await bridge_frames.aclose()
        await context.__aexit__(None, None, None)

    query_params = getattr(request, "query_params", None)
    # On real HTTP requests, require ``after_seq`` to be present in query params.
    # For direct Python calls without ``query_params``, require an explicit ``int``
    # (never ``None`` or an un-injected ``fastapi.params.Query`` sentinel).
    is_explicit_int = isinstance(after_seq, int) and not isinstance(after_seq, bool)
    has_after_seq = ("after_seq" in query_params) if query_params is not None else is_explicit_int
    effective_after_seq = after_seq if is_explicit_int else 0
    delta_resume_opts: _DeltaResumeOptions = (
        {"delta_resume": True} if (delta_resume and epoch is not None and has_after_seq) else {}
    )

    # One HTTP request owns the correlation; the bridge and its cold/attach
    # tasks may be reused by another stream of this same session.
    open_id = ingress_trace.open_id if ingress_trace is not None else None
    bridge_frames = bridge.events(
        sub,
        epoch=epoch,
        after_seq=effective_after_seq,
        entry_times=bool(entry_ts),
        open_frame=bool(open_frame),
        condensed=bool(condensed),
        display_mode=display_mode,
        hide_cross_session=bool(hide_cross_session),
        **({"journal_order": True, "order_ids": order_ids} if journal_order else {}),
        **inline_ui_opt_in(inline_ui),
        **delta_resume_opts,
        peer_journal_source=bool(peer_journal_source),
        trace_open_id=open_id,
        open_timing=open_timing,
    )
    # A PEER'S CONVERSATION WITH NO LIVE STREAM IS THE OWNER'S TO ANSWER, and the
    # answer can be a refusal, which only has a status before the response starts.
    # So the first frame is read here rather than inside the body: the same one
    # read, a little earlier. Every other open streams exactly as before.
    opening: list[dict[str, Any]] = []
    if bridge.awaits_owner:
        try:
            async with errors(request):
                opening.append(await anext(bridge_frames))
        except BaseException:
            with CancelScope(shield=True):
                await bridge_frames.aclose()
                await release_once()
            raise

    async def stream():
        wire_open_id = open_id
        # True until the open's first authoritative snapshot is encoded, or the
        # open frame declares a snapshot-free delta resume: a later in-band
        # resync snapshot is not this open's first frame and must not log the
        # slow-open line against this open's route-entry clock.
        first_snapshot_pending = True
        try:
            # THE GENERATOR IS CLOSED BEFORE THE RELEASE, AND THAT ORDER IS THE
            # FIX (F-A). On a CANCELLED teardown -- which is what an SSE client's
            # disconnect *is*: the relay drops, the ASGI scope is cancelled while
            # this wrapper is suspended at its own ``yield`` -- the OUTER
            # ``finally`` used to run before the inner generator's, so
            # ``release_once()`` reached ``release()`` with ``users == 0`` and
            # ``dwelling`` still False, detached, and cleared ``self.remote``.
            # The dwell then armed LATE, on a bridge with no facade, so the next
            # ``acquire()`` minted a fresh epoch and the client's perfectly good
            # cursor could never match: measured 31 distinct epochs from 35 opens
            # on the operator's daemon, corroborated by "Task was destroyed but it
            # is pending!" (the async-generator finalizer being destroyed) and 24
            # ``/watch`` 404s. On an ORDERLY end the inner ``finally`` ran first
            # and the dwell worked, which is exactly why the earlier round's tests
            # passed while the product still churned.
            #
            # ``aclosing`` rather than a bare ``async for``: it guarantees the
            # generator's ``finally`` runs -- on this path, and on a ``return`` or
            # a raise -- which also restores the per-stream REASON LOG and
            # ``refresh_watch()`` on the cancellation path, both of which were
            # silently skipped there. Closing it *inside* the ``try`` is the
            # load-bearing part: the outer ``finally`` below has not run yet.
            async with aclosing(bridge_frames) as frames:
                try:
                    while (
                        frame := opening.pop() if opening else await anext(frames, None)
                    ) is not None:
                        if not sub.inline_ui:
                            if isinstance(frame, PreEncodedFrame):
                                frame = frame.without_inline_ui()
                            else:
                                frame = without_desktop_inline_ui(frame)
                        else:
                            # Re-resolve live capabilities on every yielded frame so
                            # cold-to-warm attaches upgrade and owner downgrades
                            # revoke optional cards immediately while preserving
                            # single-serialize caching on PreEncodedFrame.
                            capable = bridge._sub_provider_login_capable(sub)
                            grid_capable = bridge._sub_image_grid_capable(sub)
                            if isinstance(frame, PreEncodedFrame):
                                frame = frame.for_inline_ui(
                                    provider_login=capable, image_grid=grid_capable
                                )
                            else:
                                frame = filter_desktop_image_grid(
                                    filter_desktop_provider_login(frame, capable=capable),
                                    capable=grid_capable,
                                )
                        ser_at = time.monotonic() if open_trace.enabled() else 0.0
                        kind = frame.get("type") if isinstance(frame, dict) else ""
                        is_snapshot = kind == "snapshot"
                        delta_resumed_open = (
                            kind == "open"
                            and isinstance(frame, dict)
                            and bool((frame.get("payload") or {}).get("delta_resumed"))
                        )
                        if delta_resumed_open:
                            first_snapshot_pending = False
                        if is_snapshot:
                            # The one frame proportional to the session (bounded
                            # state + a history page): encode it in a thread so a
                            # large session's open does not spend loop time here
                            # (serve stall, 2026-11-15). Sequential with the
                            # other yields, so frame order is unchanged.
                            if first_snapshot_pending:
                                # The first snapshot is the open's critical path:
                                # time its encode and emit the slow-open line.
                                first_snapshot_pending = False
                                encode_at = time.monotonic()
                                text = await run_snapshot(request.app, _sse_data, frame)
                                open_timing.encode_s = time.monotonic() - encode_at
                                open_timing.chars = len(text)
                                slow_stages = _log_slow_open(
                                    session_id, open_timing, time.monotonic()
                                )
                                if slow_stages is not None:
                                    # Durable copy of the [open-slow] breakdown:
                                    # the warning rides stderr, whose reader can
                                    # be lost when the spawning host restarts;
                                    # this switch row in desktop-interactions.log
                                    # keeps the diagnosis. Fast opens add nothing.
                                    interaction_timing.annotate(scope, slow_stages)
                                # Facade-build sub-phases ride EVERY switch row
                                # that awaited a build, slow or not: a 250 ms
                                # cold build inside a 290 ms open never reaches
                                # [open-slow] but still needs attribution.
                                facade_fields = _facade_build_fields(session_id, open_timing)
                                if facade_fields:
                                    interaction_timing.annotate(scope, facade_fields)
                            else:
                                text = await run_snapshot(request.app, _sse_data, frame)
                        else:
                            text = _sse_data(frame)
                        if ser_at:
                            # Only the first authoritative snapshot is on the
                            # open's critical path. Resyncs and heartbeats keep
                            # their existing uncorrelated rows.
                            fields = {}
                            if is_snapshot and wire_open_id is not None:
                                fields["open_id"] = wire_open_id
                                wire_open_id = None
                            open_trace.mark(
                                "a.wire.frame",
                                (time.monotonic() - ser_at) * 1000,
                                session=session_id,
                                kind=kind,
                                chars=len(text),
                                **fields,
                            )
                        yield text
                        if is_snapshot or delta_resumed_open:
                            # Written: the first paint (or snapshot-free delta
                            # resume) no longer needs the GIL to itself, so a
                            # deferred scan may start now.
                            interaction_timing.painted(scope)
                            release_paint()
                except RemoteViewDenied:
                    # The owner ended the view under an open response, which has no
                    # status left to give. It ends, and the reopen is told why.
                    return
                finally:
                    # STAMPED BEFORE THE GENERATOR IS CLOSED, AND THE ORDER IS
                    # LOAD-BEARING RATHER THAN TIDY (F-B). Closing it arms the
                    # dwell, whose deadline is ``now + RECONNECT_DWELL_S``;
                    # stamping the grace afterwards would put ITS deadline a few
                    # microseconds LATER than the dwell's, so at the dwell's expiry
                    # the grace would still be open and ``_end_dwell`` would refuse
                    # the very detach it exists to perform -- leaving the bridge
                    # attached at ``users == 0`` with nothing left to wake it.
                    # Stamp first and the two deadlines agree in the only safe
                    # direction.
                    bridge.note_stream_ended(sub)
                    # LAST-VIEWED recency is stamped when the view ENDS, not
                    # only at open: a long-lived stream would otherwise age
                    # past the after-detach warm window before its own detach.
                    # Before release_once() (outer finally), so the detach the
                    # release may start sees the fresh stamp.
                    note_viewed = getattr(pool, "note_viewed", None)
                    if callable(note_viewed):
                        note_viewed(session_id)
        finally:
            await release_once()

    class PaintHeldResponse(StreamingResponse):
        """Release even if ASGI cancellation happens before body iteration.

        A generator's ``finally`` cannot run until it has been entered, and
        Starlette does not run background tasks if ``send(response.start)``
        raises. The synchronous hold release therefore also belongs to the
        response's outermost ``finally``. It is idempotent with the normal
        snapshot/stream/background exits and never awaits under cancellation.
        """

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            try:
                await super().__call__(scope, receive, send)
            finally:
                release_paint()

    # Route entry -> response start, measured where the response is handed
    # back; Starlette sends the headers immediately afterwards, before the
    # first body iteration.
    open_timing.preheader_s = time.monotonic() - open_timing.route_at
    return PaintHeldResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
        background=BackgroundTask(release_once),
    )


def feed(request: Request) -> DesktopFeed:
    """The process's ONE desktop feed, created lazily beside the session pool.

    A process singleton rather than per-request state for the same reason the
    daemon registry is: the whole point of this channel is that a completion in
    a session nobody has open is still announced, and a per-connection poller
    would make the cost of listening scale with the number of listeners. It also
    means the delivery lease has exactly one owner to attribute it to.
    """
    value = getattr(request.app.state, "desktop_feed", None)
    if value is None:
        pool = host(request)
        value = DesktopFeed(
            request.app.state.config_manager.config_dir,
            # Read-only and by reference: the feed needs to know which sessions
            # already have a stream so it never races one, and it must never
            # ACQUIRE anything of its own — see the module docstring. The hook
            # returns the FEED's key domain (``session/<id>``) and only for
            # bridges that will actually announce — see
            # ``DesktopSessions.bridged_notify_sessions``.
            bridged=pool.bridged_notify_sessions,
            executors=getattr(request.app.state, "executors", None),
        )
        request.app.state.desktop_feed = value
    return value


@router.get("/v1/desktop/events")
async def desktop_events(request: Request):
    """The machine-wide event feed: attention, catalogue and notifications.

    NO BRIDGE IS ACQUIRED AND NO RUNTIME IS SPAWNED. That is the property this
    route exists for — watching every session on the machine must not attach
    every session on the machine — and it is asserted directly in
    ``tests/unit/server/test_desktop_feed.py``.

    Unlike the per-session stream there is nothing to release eagerly before
    headers either: the subscriber table has its own ceiling and an unknown
    session cannot be asked for. The release is still wired to BOTH the
    generator's teardown and the response's background task, because a client
    that disconnects between headers and body would otherwise leak a subscriber
    and keep the process's poller alive for its lifetime.
    """
    engine = feed(request)
    if len(engine.subscribers) >= SUBSCRIBER_COUNT:
        raise HTTPException(503, _wd.feed_subscriber_limit().envelope())
    # A desktop surface just attached: if its sidebar list arrived before this
    # feed (or the pool remembers the last head), arm the bounded F3 prewarm
    # now. Never builds anything when there are no remembered ids.
    pool = getattr(request.app.state, "desktop_sessions", None)
    activate_prewarm = getattr(pool, "activate_listed_facade_prewarm", None)
    if callable(activate_prewarm):
        activate_prewarm()
    # Off the loop: the connect floor's store read can wait the contention
    # budget out, and this is the route a client is waiting on (see
    # ``DesktopFeed.subscribe_off_loop``).
    subscription = await engine.subscribe_off_loop()
    released = False

    async def release_once() -> None:
        nonlocal released
        if released:
            return
        released = True
        await engine.unsubscribe_off_loop(subscription)

    async def stream():
        try:
            async for frame in engine.events(subscription):
                yield _sse_data(frame)
        finally:
            await release_once()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
        background=BackgroundTask(release_once),
    )


@router.post("/v1/desktop/presence", response_model=CRUDResponse[PresenceReceipt])
async def desktop_presence(
    body: PresenceBeat,
    request: Request,
):
    """Record "a desktop app is here and can attempt a banner", and where.

    A ROUTE RATHER THAN A FILE WRITTEN BY THE APP. The app may be paired to a
    backend on another host, so it cannot write to this machine's filesystem;
    the server aggregates what its live subscriptions report and materialises
    that where every sibling process can read it. Local and remote apps then
    behave identically, which is the whole reason the presence is server-side.

    The lease is held against the SUBSCRIPTION, so an id the server does not
    know is refused rather than believed: a claim to deliver for a socket that
    does not exist is exactly the "presence that cannot deliver" this mechanism
    must not manufacture.
    """
    engine = feed(request)
    if body.subscription_id not in engine.subscribers:
        raise HTTPException(404, _wd.feed_subscription_unknown().envelope())
    await engine.presence.update_off_loop(
        body.subscription_id,
        can_notify=bool(body.can_notify),
        can_notify_kinds=list(body.can_notify_kinds),
        session_id=body.session_id,
        window=body.window.model_dump(),
        executors=getattr(request.app.state, "executors", None) or engine._executors,
        **body.desk_fields(),
    )
    return reply(PresenceReceipt(lease_seconds=int(PRESENCE_TTL_S)))
