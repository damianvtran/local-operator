"""The session runtime: make a live session reachable over a control socket.

Every interactive ``lop`` process (the TUI, and ``exec`` when it runs
attached) hosts one of these. It does three things:

1. **Publishes** the discovery record (see :mod:`.registry`) and rewrites it
   on a heartbeat — cheap enough that a machine with no daemon installed
   pays nothing but one small file write every 15 seconds.
2. **Listens** on a random loopback port for control connections,
   authenticating each with the record's key (constant-time
   compare — the key is the whole credential).
3. **Bridges**: folds the session's event stream into the phone projection
   (:class:`~local_operator.mobile.projection.ProjectionFold`) and pushes a
   repaint on change; applies clients' requests to the session through a
   host-provided :class:`SessionHandle`.

This was ``mobile/registrant.py`` and the class was ``Registrant``. Nothing
about it is phone-specific except the projection fold, which is an injected
:class:`ProjectionSink` collaborator built lazily on the first daemon dial
when none is supplied: the phone daemon, an attach terminal, and — later —
wakes and background automations are all VIEWERS of one session runtime.
``Registrant`` remains as an alias at the bottom of this module and at the old
import path, so no call site had to change in the move.

The handle indirection exists because the two runtime kinds drive their
session differently: the TUI must route mutations through Textual's message
pump and thread (``call_from_thread``), while an exec-mode host can call the
session directly. The runtime speaks to the handle, never to Textual.

Threading: the control socket server runs on its own thread with its own
event loop — the TUI's loop must never block on a phone, and clients'
requests (model switches, aborts) must land even while the TUI is mid-repaint.
All session mutations funnel through the handle, whose contract is "callable
from the runtime's loop, serialized by the implementor".
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import contextvars
import copy
import hmac
import inspect
import json
import logging
import os
import re
import secrets
import threading
import time
import weakref
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Mapping,
    Protocol,
    Sequence,
    TypeVar,
    cast,
)

from local_operator.profile_actions import (
    ProfileActionReply,
    ProfileActionStatusCapability,
)
from local_operator.session.runtime import courier_auth
from local_operator.session.runtime.types import (
    JOURNAL_ORDER_CAPABILITY,
    JOURNAL_ORDER_EVENT,
    PEER_JOURNAL_SOURCE_CAPABILITY,
)

if TYPE_CHECKING:
    from pathlib import Path

    from local_operator.buildwatch import OffLoopBuildRead
    from local_operator.harness.types import AudioContent, DocumentContent, ImageContent
    from local_operator.i18n.messages import Msg

from local_operator.asks import answer_proof
from local_operator.asks.store import parse_mirror_request_id
from local_operator.asks.surfaces import StampedReceipt, stamp_answer_surface
from local_operator.harness.approval import (
    AUTHORITY_OPS,
    OPERATOR_PROOF_OPS,
    admit_increasing,
    frame_authority,
    handshake_proof,
    handshake_proof_ok,
    is_wire_hex,
    operator_nonce,
    request_proof_ok,
    signature_target,
)
from local_operator.mobile.projection import ProjectionFold
from local_operator.mobile.types import PROJECTION_TRANSCRIPT_LIMIT, SessionProjection
from local_operator.network import origin as mesh_origin
from local_operator.operator import report_operator_authority
from local_operator.operator import verify as operator_verify
from local_operator.operator.trust import (
    ANCHOR_REFRESH_S,
    AnchorCache,
    AnchorLoad,
    OperatorAnchor,
    anchor_path,
    device_is_admitted,
)
from local_operator.paths import config_dir
from local_operator.session.attachments import AttachmentStore

# The merge taxonomy the queue fold below shares with the desktop bridge's
# subscriber fold; it lives in a zero-import leaf so neither side re-spells it.
from local_operator.session.delta_merge import mergeable_frame_key
from local_operator.session.frontend_state import FRONTEND_CAPABILITY
from local_operator.session.inline_ui import (
    inline_ui_image_grid_opt_in,
    inline_ui_provider_login_opt_in,
)
from local_operator.session.inline_ui_text import (
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_PROVIDER_LOGIN_V1,
    INLINE_UI_V1,
)
from local_operator.session.runtime import stall_watchdog
from local_operator.session.runtime.inline_ui_egress import (
    LiveEventPayload,
    fit_optional_carrier,
    inline_ui_retractions,
    partition_optional_carrier,
    restore_optional_carrier,
    restore_provider_carrier,
    strip_durable_inline_ui_nulls,
    strip_null_inline_ui_rows,
    without_inline_ui,
    without_live_inline_ui,
)
from local_operator.session.runtime.publication import PublicationGate
from local_operator.session.runtime.registry import RecordPublisher
from local_operator.session.runtime.types import (
    ASK_ATTACHMENTS_CAPABILITY,
    ASK_ATTACHMENTS_UNSUPPORTED,
    ASK_PROOF_CAPABILITY,
    ATTACH_ACTIVITY_CAPABILITY,
    ATTACH_MAX_CLIENTS,
    AUTO_STEER_CAPABILITY,
    BUSY_DELIVERY_CAPABILITY,
    DESKTOP_WATCH_CAPABILITY,
    DESKTOP_WATCH_LEASE_S,
    DOCUMENT_ATTACHMENTS_CAPABILITY,
    ENGAGED_ENV,
    EVENT_MUTE_CAPABILITY,
    EVENT_MUTE_DROP_TYPES,
    EXCLUSIVE_MOVE_CAPABILITY,
    HEARTBEAT_INTERVAL_S,
    IMAGE_REFS_CAPABILITY,
    INBOX_IMAGE_REFS_CAPABILITY,
    INPUT_MODE_CAPABILITY,
    LIVE_INBOX_CAPABILITY,
    MESH_PEER_MESSAGE_CAPABILITY,
    MESH_SENDER_DEVICE_ID_KEY,
    MESH_SENDER_DEVICE_NAME_KEY,
    OPERATOR_SIGNATURE_CAPABILITY,
    PEER_MESSAGE_ID_CAPABILITY,
    QUEUED_MOVE_CAPABILITY,
    RUNTIME_RECORD_KIND,
    TEAM_BRIDGE_ROUTED_INBOX_CAPABILITY,
    VIEWED_MOVE_REFUSAL,
    ClientKind,
    ClientLocality,
    SessionRecord,
)
from local_operator.session.transcript import (
    _ATTACHMENT_FLOOR_BYTES,
    ATTACHMENT_KEY,
    durable_conversation_path,
)
from local_operator.supplements.contract import (
    SUPPLEMENT_CONTROL_OPS,
    SUPPLEMENTS_AUTH_FIELD,
    SUPPLEMENTS_CAPABILITY,
    SUPPLEMENTS_READ_OP,
    negotiated,
)
from local_operator.supplements.prompt import MAX_INSTRUCTION_CHARS

logger = logging.getLogger(__name__)


def _stamp_ask_answer(
    authority: _ConnectionAuthority,
    *,
    op: str,
    ask_id: str,
    mirror: bool = False,
    minted: bool = True,
    attested: Callable[[], bool] | None = None,
) -> str:
    """Stamp one wire ask answer's surface (``asks.surfaces``) and log the decision."""
    # Stamp one wire ask answer's surface (``asks.surfaces``) and log the decision.
    # WHY THE LOG (incident a-48e3, 2026-11-16): the operator answered on his
    # desktop card, the runtime stamped ``unverified`` because that backend did
    # not start this runtime and so held no operator capability, and afterwards
    # nothing but the stamp itself recorded which connection had answered. One
    # INFO line per stamp makes "who answered, and could they prove it" readable
    # after the fact. Connection facts only: never the answer's content, never
    # the proof.
    # ``minted``/``attested`` are F2's inputs (``stamp_answer_surface``): the
    # Part C minted-here rule and the app-signature attestation. ``proof=`` in
    # the line names which one carried the stamp (``app-signature``, ``cap`` or
    # ``none``), so an inherited ask stamped ``unverified`` despite a cap reads
    # as such.
    used: list[bool] = []

    def _attested() -> bool:
        # Wrapped so the log can tell an attested stamp from a cap one; still
        # invoked only by ``stamp_answer_surface`` after its locality checks.
        hit = bool(attested()) if attested is not None else False
        used.append(hit)
        return hit

    stamped = stamp_answer_surface(
        proved=authority.operator_proved,
        surface=authority.surface,
        locality=authority.locality,
        kind=authority.kind,
        mirror=mirror,
        minted=minted,
        attested=_attested if attested is not None else None,
        phone_signed=authority.phone_signed,
    )
    from local_operator.asks import surfaces as _surfaces

    proof = (
        _surfaces.APP_SIGNATURE_PROOF
        if any(used)
        else (
            _surfaces.DEVICE_SIGNATURE_PROOF
            if stamped == _surfaces.PHONE
            else ("cap" if stamped in _surfaces.GUARD_TRUSTED_SURFACES else "none")
        )
    )
    # ``ask`` (and ``conn.surface``, from the dialer's hello) are client-supplied
    # and unvalidated here, so they are ``%r``: a newline in a forged id must not
    # mint a second, fake "surface=desktop proved=True" line in the very record
    # this log exists to be trusted for (PR #4127 review R1-m1).
    logger.info(
        "ask answer stamped: op=%s ask=%r surface=%s proof=%s conn.kind=%s "
        "conn.surface=%r locality=%s phone=%s minted=%s proved=%s",
        op,
        ask_id,
        stamped,
        proof,
        authority.kind or "-",
        authority.surface or "-",
        authority.locality,
        # Why a phone's signature did or did not count (``answer_proof``'s tokens);
        # ``-`` for every caller that is not the phone relay.
        authority.phone_reason or "-",
        minted,
        authority.operator_proved,
    )
    if any(used):
        # Persisted as ``answered_by.proof`` beside the stamp (R1-m3), so the
        # audit trail says WHY this answer is ``desktop`` without the log.
        return _surfaces.ProvenSurface(stamped, _surfaces.APP_SIGNATURE_PROOF)
    if stamped == _surfaces.PHONE:
        return _surfaces.ProvenSurface(stamped, _surfaces.DEVICE_SIGNATURE_PROOF)
    return stamped


def image_blocks(images: list[dict[str, str]] | None) -> list["ImageContent"]:
    """Decode the wire's [{data_b64, mime_type}] into BOUNDED ImageContent blocks.

    Bad entries are dropped, not fatal: a paste that half-decoded should cost
    that one image, not the whole prompt. Empty input yields an empty list,
    which ``_submit_prompt`` treats exactly like no images. This is part of
    the mobile contract — both handles use it.

    Every entry is bounded at the INGEST edge here, the same call the composer
    makes on a paste, because this is the equivalent seam: a phone camera roll
    produces 4032x3024 photos and a phone screenshot 2206x266, and a provider
    refuses an image over 2000 pixels on its long edge once a request carries
    more than twenty of them. Forwarding verbatim was not lossless, it was
    deferred: the block lands in the HISTORY, so every later request re-sends
    it. The render seam did repair oversize blocks afterwards, which made this
    degraded rather than broken — but a repair on every render is work paid
    repeatedly for a bound that costs nothing once, at entry.

    CPU-bound (~315 ms for a 20 MP image), so an async caller must use
    :func:`image_blocks_in_thread` instead.
    """
    if not images:
        return []
    from local_operator.harness.types import ImageContent
    from local_operator.imaging import bound_image_for_model
    from local_operator.media import sniff_image

    out: list[ImageContent] = []
    for item in images:
        if not isinstance(item, dict):
            logger.debug("mobile image dropped: not a dict (%r)", type(item).__name__)
            continue
        digest = item.get("digest")
        if isinstance(digest, str) and digest and not item.get("data_b64") and not item.get("data"):
            from local_operator.session.attachments import AttachmentStore
            from local_operator.session.errors import AttachmentMissing

            allowed_image_mimes = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
            max_image_ref_bytes = 5 * 1024 * 1024
            store = AttachmentStore()
            if not store.has(digest):
                raise AttachmentMissing(filename=digest)
            stored_mime = (store.mime_type_for(digest) or "").strip().lower()
            if stored_mime not in allowed_image_mimes:
                raise ValueError(
                    f"attachment {digest} is not an allowed image type ({stored_mime or 'unknown'})"
                )
            byte_len = store.size_for(digest)
            if byte_len is None or byte_len <= 0 or byte_len > max_image_ref_bytes:
                raise ValueError(
                    f"attachment {digest} exceeds the allowed image size limit ({byte_len})"
                )
            # Cheap 16-byte magic-header check so a spoofed `.json` sidecar over
            # non-image bytes is rejected without loading the entire attachment.
            try:
                with store.path_for(digest).open("rb") as fh:
                    head = fh.read(16)
            except OSError as exc:
                raise AttachmentMissing(filename=digest) from exc
            magic_ok = (
                head.startswith(b"\x89PNG\r\n\x1a\n")
                or head.startswith(b"\xff\xd8\xff")
                or head.startswith((b"GIF87a", b"GIF89a"))
                or (len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP")
            )
            if not magic_ok:
                raise ValueError(f"attachment {digest} does not contain valid image bytes")
            out.append(
                ImageContent(
                    data="",
                    mime_type=stored_mime,
                    path=str(item.get("origin_path") or "") or None,
                    digest=digest,
                    byte_len=byte_len,
                )
            )
            continue
        # The client's declared ``mime_type`` is deliberately NOT read: the
        # format is decided by CONTENT below, and the wire mime comes back from
        # the bound. A phone that mislabels a HEIC as image/png would otherwise
        # pick an encoder for a format the bytes are not.
        data = item.get("data_b64") or item.get("data") or ""
        if not data:
            logger.debug("mobile image dropped: no data_b64/data")
            continue
        try:
            raw = base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error):
            logger.debug("mobile image dropped: data_b64 is not valid base64")
            continue
        # Format comes from the CONTENT, never the client's mime_type: a phone
        # that mislabels a HEIC as image/png would otherwise pick the encoder
        # for a format the bytes are not.
        info = sniff_image(raw)
        if info is None:
            logger.debug("mobile image dropped: unrecognised image format")
            continue
        try:
            payload, wire_mime, _summary = bound_image_for_model(raw, info)
        except ValueError as error:
            # Undecodable, a decompression bomb, or too large to send with no
            # decoder available. Same contract as every other bad entry here:
            # this image is dropped, the rest of the prompt proceeds.
            logger.debug("mobile image dropped: %s", error)
            continue
        out.append(
            ImageContent(
                data=base64.b64encode(payload).decode("ascii"),
                mime_type=wire_mime,
                # The origin path is NOT trusted for any read: it is stored so
                # history can say where the picture came from. The bytes are
                # the bounded ones, so the path is provenance only.
                path=str(item.get("origin_path") or "") or None,
            )
        )
    return out


async def image_blocks_in_thread(images: list[dict[str, str]] | None) -> list["ImageContent"]:
    """:func:`image_blocks` off the event loop.

    The bound decodes and re-encodes, which is CPU-bound and unbounded in
    duration by an event loop's standards, so every async caller goes through
    here — the same discipline the composer's paste path follows.

    Returns WITHOUT suspending when there is nothing to decode, and that is
    load-bearing rather than an optimisation. ``asyncio.to_thread`` always
    yields to the loop, so an unconditional hop turns every image-less prompt
    and steer into a suspension point — and these callers reserve a producer
    identity and queue in FIFO order right after this call, so a yield here
    lets concurrently submitted turns interleave and be admitted out of order
    (three gathered prompts admitted 1,3,2). The overwhelming majority of
    prompts carry no images and must keep the await-free path they had.
    """

    if not images:
        return []
    # Pre-staged digest refs require only a single stat per image (no PIL or
    # base64 decode), so resolve them directly without a thread-pool hop when
    # every entry carries a digest and no inline data_b64.
    if all(
        isinstance(item, dict)
        and isinstance(item.get("digest"), str)
        and bool(item.get("digest"))
        and not item.get("data_b64")
        and not item.get("data")
        for item in images
    ):
        return image_blocks(images)
    return await asyncio.to_thread(image_blocks, images)


def audio_blocks(audio: list[dict[str, str]] | None) -> list["AudioContent"]:
    """Decode the wire's ``[{data_b64, mime_type}]`` into bounded AudioContent blocks.

    The mirror of :func:`image_blocks` with ONE deliberate difference and one
    deliberate sameness:

    * SAMENESS — bad entries are dropped, not fatal, and the format is decided
      by CONTENT (``local_operator.media.sniff_audio``), never by the client's
      declared ``mime_type``. That is not tidiness: the OpenAI-compatible part
      keys its ``input_audio.format`` token (wav|mp3) on the stored mime, so a
      browser that labels its webm capture ``audio/wav`` would otherwise pick
      a token for a container the bytes are not — a provider 400 inside a paid
      turn. The block's ``mime_type`` is therefore the SNIFFED one.
    * DIFFERENCE — there is no thread-hop form, and there must not be a silent
      one: the work here is one bounded base64 decode (the control frame's
      1 MiB line cap bounds it) plus a header sniff, with no re-encode, so the
      ~315 ms argument that puts ``image_blocks`` off-loop does not apply, and
      a hop added for symmetry would only open a suspension point in callers
      that reserve producer identities around this call.

    Empty input yields an empty list, which every caller treats exactly like
    no audio. v1 carries at most one block (the desktop ``Prompt`` bounds the
    list); this function stays shape-agnostic and the sidecar forks once per
    block it is handed.
    """
    if not audio:
        return []
    from local_operator.harness.types import AudioContent
    from local_operator.media import sniff_audio

    out: list[AudioContent] = []
    for item in audio:
        if not isinstance(item, dict):
            logger.debug("audio block dropped: not a dict (%r)", type(item).__name__)
            continue
        data = item.get("data_b64") or item.get("data") or ""
        if not data:
            logger.debug("audio block dropped: no data_b64/data")
            continue
        try:
            raw = base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error):
            logger.debug("audio block dropped: data_b64 is not valid base64")
            continue
        info = sniff_audio(raw)
        if info is None:
            logger.debug("audio block dropped: unrecognised audio format")
            continue
        # The client's declared mime_type is deliberately NOT read: see the
        # docstring. The bytes above are what a provider would decode.
        out.append(AudioContent(data=data, mime_type=info.mime_type))
    return out


def document_blocks(
    files: list[dict[str, Any]] | None, model: Any = None
) -> list["DocumentContent"]:
    """Resolve the wire's file REFERENCES into DocumentContent blocks.

    The ONE deliberate difference from :func:`image_blocks` is the failure
    contract, and it is the whole point of the ticket that added this: an
    image entry that cannot be decoded is dropped because a paste that
    half-decoded should cost that one picture, but a FILE the composer showed
    as a chip must never vanish — the model would then answer a question
    about a document it never received. An unresolvable digest, an empty
    store blob or an unreadable sidecar therefore raises
    :class:`~local_operator.session.errors.AttachmentMissing` naming the file,
    and the send is refused (409) before any paid work.

    The MIME is the STORE's (decided from the bytes at upload), never the
    ref's declared value; ``name``/``path`` are the SEND's provenance and ride
    the block, because the store sidecar keeps MIME and size only (contract
    amendment 7).

    ``injection`` is stamped here from the session's CURRENT model as
    historical metadata (amendment 6): it says how this turn was expected to
    reach the model. The serializer re-decides from the wire it actually
    speaks, so a ``/model`` switch after this row is written does not inherit
    the label.
    """
    if not files:
        return []
    from local_operator.harness.types import DocumentContent
    from local_operator.providers.documents import (
        admission_wire,
        document_form,
        document_injection,
    )
    from local_operator.session.errors import AttachmentMissing

    if len(files) > 8:
        # The HTTP door refuses a ninth file at the schema (422); the socket
        # exists for clients that do not share that model, so the bound is
        # enforced here too rather than letting a buggy frame put arbitrarily
        # many 32 MB references through the synchronous admission prelude
        # (agent review round 1, n2).
        raise ValueError("at most 8 document attachments are allowed per message")
    provider = str(getattr(model, "provider", "") or "")
    supports_responses = bool(getattr(model, "supports_responses_api", False))
    supports_images = bool(getattr(model, "supports_images", True))
    form = document_form(
        provider,
        admission_wire(
            provider,
            supports_responses_api=supports_responses,
            model_id=getattr(model, "model_id", None),
        ),
        supports_images=supports_images,
        context_window=getattr(model, "context_window", None),
        model_id=getattr(model, "model_id", None),
    )
    store = AttachmentStore()
    out: list[DocumentContent] = []
    for item in files:
        if not isinstance(item, dict):
            # A malformed frame is REFUSED, not skipped: this is the reference
            # path for a file the composer showed, and dropping the entry would
            # send the text of a message whose chip the user watched leave.
            raise ValueError("a document reference must be an object")
        digest = str(item.get("digest") or "")
        filename = str(item.get("name") or "") or (digest or "the attached file")
        resolved = store.get_bytes(digest) if digest else None
        if resolved is None:
            raise AttachmentMissing(filename=filename)
        raw, mime_type = resolved
        block = DocumentContent(
            data=base64.b64encode(raw).decode("ascii"),
            mime_type=mime_type,
            filename=filename,
            path=str(item.get("path") or "") or None,
            # The retained copy's absolute path, for the history card's
            # moved/deleted state (the UI must offer a path that exists).
            stored_path=str(store.path_for(digest)),
            bytes=len(raw),
            digest=digest,
        )
        block.injection = document_injection(block, form)
        out.append(block)
    return out


#: How much of a bind failure's exception text (head of the message, tail of
#: the traceback) is scrubbed for secrets before the final clips (400 / 4000
#: characters). The scrub runs on the runtime's event loop and is linear in its
#: input: measured in review round 1 of PR #3873, a 1 MB message held the loop
#: ~0.2 s and the traceback pass about doubled it. 16 KiB is 40x the message
#: clip and 4x the traceback clip, so nothing that could be kept is cut first.
_BIND_FAILURE_SCRUB_WINDOW = 16 * 1024

#: A prompt payload past 1 MB is a bug, not a prompt — the line limit the
#: control socket reader enforces.
_MAX_LINE_BYTES = 1 << 20
#: How long the per-connection sync task waits for the ON-LOOP frontend bind
#: before falling back to the off-loop one (``_serve_frontend_sync``).
#:
#: 100 ms, from the healthy owner's own distribution rather than a guess: a
#: healthy owner binds in 4.7-5.0 ms p50 and at most ~15 ms p95, so a healthy attach
#: never reaches this grace and its bytes on the wire are unchanged. An owner
#: busy inside a synchronous step of a turn is the case it exists for, and there
#: the wait has no ceiling of its own — the parked hop is what measured 15.0 s.
#:
#: Kept for viewers whose bind product is NOT replaceable off-loop:
#: ``window_requested`` viewers (the display window is captured on the session
#: loop) and remote viewers (a relayed attach whose negotiated history needs
#: the owner-loop capture). A local, window-less viewer uses
#: ``_LOCAL_BIND_GRACE_S`` instead.
_ONLOOP_BIND_GRACE_S = 0.1
#: How long a LOCAL, WINDOW-LESS viewer (the desktop read path never asks for a
#: display window) waits for the ON-LOOP bind before taking the off-loop one.
#:
#: The on-loop bind's only product the off-loop path cannot serve is the
#: negotiated display window, and this viewer requested none: the off-loop bind
#: is semantically equivalent (same store snapshot and subscription, with the
#: refresh deferred as an ordinary +1 delta). Measured live: runtime.log shows
#: 8 binds missing the 100 ms on-loop grace at 102-165 ms, while the desktop's
#: 50 ms first-frame read grace (``READ_FIRST_FRAME_GRACE_S``) had already
#: expired — so the viewer painted cold and the owner still paid a full 100 ms
#: loop-bound wait before binding. 25 ms stays above a healthy owner's p50
#: bind (4.7-5.0 ms) and hands off before the 50 ms first-frame budget ends.
_LOCAL_BIND_GRACE_S = 0.025
# A remote viewer cannot replay the origin's disk when an off-loop bind omits
# history. Give the owner a bounded chance to capture its negotiated window,
# comfortably below the attach client's 15s bound; timeout uses bind_failed's
# existing retry remedy and late-subscription cleanup, never a legacy welcome.
_REMOTE_HISTORY_BIND_WAIT_S = 2.0


def _frame_line_bytes(frame: dict[str, Any], *, payload: bytes | None = None) -> int:
    """Encoded bytes this frame occupies on the wire, with the delimiter counted."""
    # Encoded bytes this frame occupies on the wire, with the delimiter counted.
    # ONE definition, deliberately: the same arithmetic decides what the ceiling
    # may emit, what the relay guard must degrade, and what compaction may merge
    # — on THIS module's send path. Two spellings of it is how a producer's
    # "sendable" drifts from a reader's "readable", the failure this whole family
    # of guards exists to prevent.
    # It is NOT yet the only spelling in the tree, and saying it was would be a
    # claim this file cannot keep. ``session/frontend_state.py`` derives the same
    # number inline twice — its result-envelope reserve, and ``oversized_frame_report``'s
    # ``+1`` — against the very limit this module hands it as an argument, and it
    # cannot import this name because ``runtime.server`` imports THAT module, so the
    # import would close a cycle (its own comment at ``MODEL_CATALOGUE_FLOOR_ROWS``
    # pins the value for exactly that reason). Nothing is broken today: the
    # arithmetic is identical. Unifying those two onto one rule — by hosting it
    # where both can import it — is a follow-up, not something this docstring can
    # assert into being.
    # Counting the newline is CONSERVATIVE, not a requirement of the readers. The
    # boundary was probed against an asyncio ``StreamReader`` created with a buffer
    # limit of ``L`` — the limit is a property of the reader (``open_connection(limit=…)``),
    # not an argument to ``readline()``: a payload of exactly ``L`` bytes plus its
    # ``\n`` is RETURNED, and only a payload longer than ``L`` raises
    # ``ValueError("Separator is found, but chunk is longer than limit")``. Keeping
    # the delimiter in the count buys one byte of margin on a boundary where being
    # wrong costs the whole connection, which is worth more than the byte; it is
    # not a claim about where the limit sits.
    # ``payload`` is for a caller that has ALREADY encoded the frame: ``_send_to``
    # serializes to write, so measuring it here would serialize every frame twice
    # on the per-client repaint path — measured at 2.3 ms for a 188 KB frame on
    # this host, against 1.3 us for a small one. Reusing the bytes keeps the rule
    # in ONE place without paying for it twice.
    # Without ``payload`` the count is taken from the ``json.dumps`` string
    # itself: with its default ``ensure_ascii=True`` the serialization is pure
    # ASCII, so its character count is exactly its UTF-8 byte count and no
    # ``.encode()`` is allocated just to be measured. Do not pass
    # ``ensure_ascii=False`` without restoring the encoded-byte count.
    if payload is None:
        return len(json.dumps(frame)) + 1
    return len(payload) + 1


#: Fitted frames waiting for ``_send_to``. The relay fit pass serialises each
#: frame once to prove it fits, then ``_send_to`` used to serialise the SAME
#: frame again to write it — measured 0.5 ms at 188 KB, 1.3 ms at 500 KB per
#: recipient per event. ``fit_frame_for_wire`` stores the exact bytes its
#: fast-path encode produced; ``_send_to`` writes those bytes instead of
#: dumping a second time. Bounded LRU of 8 frames; an entry retains BOTH the
#: frame and its payload, so worst case is ~16 MiB traced at the 1 MiB line
#: ceiling (8 + 8 MiB), not ~8 MB. Evicted entries fall back to a normal encode.
_WIRE_PAYLOAD_CACHE_MAX = 8
_WIRE_PAYLOAD_CACHE: "OrderedDict[int, tuple[dict[str, Any], bytes]]" = OrderedDict()
#: ``_send_to`` and ``fit_frame_for_wire`` can run on different runtime loops
#: in one process (tests, multi-runtime hosts). The cache is global, so its
#: read/evict pair needs a lock: without it ``move_to_end`` after an eviction
#: can raise ``KeyError`` under concurrent fits.
_WIRE_PAYLOAD_LOCK = threading.Lock()


def _remember_wire_payload(frame: dict[str, Any], payload: bytes) -> None:
    key = id(frame)
    with _WIRE_PAYLOAD_LOCK:
        _WIRE_PAYLOAD_CACHE[key] = (frame, payload)
        _WIRE_PAYLOAD_CACHE.move_to_end(key)
        while len(_WIRE_PAYLOAD_CACHE) > _WIRE_PAYLOAD_CACHE_MAX:
            _WIRE_PAYLOAD_CACHE.popitem(last=False)


def _cached_wire_payload(frame: dict[str, Any]) -> bytes | None:
    with _WIRE_PAYLOAD_LOCK:
        entry = _WIRE_PAYLOAD_CACHE.get(id(frame))
        if entry is not None and entry[0] is frame:
            _WIRE_PAYLOAD_CACHE.move_to_end(id(frame))
            return entry[1]
    return None


def _frame_size_without_delta(frame: dict[str, Any]) -> int:
    """Encoded size of ``frame`` counting its ``delta`` as empty (plus the "\n")."""
    # Encoded size of ``frame`` counting its ``delta`` as empty (plus the "\n").
    # Compaction needs a candidate frame's encoded length, but the expensive part
    # of a ``message_update`` is the accumulated ``message`` — hundreds of KB that
    # a merge does not change. Measuring the whole frame per merge is what made
    # compaction quadratic (67.4 MB and 152 ms for one 64-frame pass). Splitting
    # the measurement lets the caller add the delta's escaped bytes itself, which
    # is exact because JSON escaping is per-character: the encoded length of
    # ``a + b`` is the encoded length of ``a`` plus that of ``b``.
    # The delta is blanked rather than removed so the key, its quotes and its
    # comma are all still counted — only the VALUE's bytes are the caller's to
    # add.
    data = frame.get("data")
    if not isinstance(data, dict) or "delta" not in data:
        return _frame_line_bytes(frame)
    probe = {**frame, "data": {**data, "delta": ""}}
    # ``- 2`` removes the two quotes of the blanked delta: the caller adds the
    # real value back including its own quotes.
    return _frame_line_bytes(probe) - 2


def _merged_frame_head(frame: Mapping[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    """The compacted head one merge leaves: ``frame``'s routing, ``data``'s text."""
    # The compacted head one merge leaves: ``frame``'s routing, ``data``'s text.
    # Built from the INCOMING frame rather than from the head it replaces, and
    # that is the whole reason this is a function rather than a literal: a frame
    # carries routing the merged text says nothing about. ``aside_delta`` is
    # addressed by its ``req`` — drop it and the viewer's pump has no stream to
    # deliver the fragment to, so a merged chunk would be discarded on arrival
    # while the frame counted as delivered. The event families describe no
    # routing beyond their payload, so their head stays the ``op``+``data`` pair
    # it always was.
    if frame.get("op") == "aside_delta":
        return {"op": "aside_delta", "req": frame.get("req"), "data": data}
    return {"op": "event", "data": data}


#: Line bytes the shedding stage deliberately leaves UNSPENT.
#:
#: The residual share is exact, so spending all of it parks the frame a handful
#: of bytes under the limit — measured at 11 on a 2 MiB text result. A frame
#: flush against the line is a frame the NEXT per-frame field flips from
#: "briefly clipped text" to the emptied fallback beneath it, and this codebase
#: has already paid for that lesson once (``JOB_TEXT_FRAME_BUDGET_CHARS``
#: carries the 13-byte precedent). Per-row tool text is the right place to buy
#: the room from: it is a preview by construction, and a few hundred characters
#: spread across a roster are invisible where an emptied payload is not.
_FIT_SHED_RESERVE_BYTES = 4 * 1024


def _reference_image_payloads(
    value: Any, store: AttachmentStore, *, key: str, floor: int
) -> tuple[Any, int]:
    """Copy ``value`` with oversized inline image payloads replaced by references."""
    # Copy ``value`` with oversized inline image payloads replaced by references.
    # ``key`` and ``floor`` are the durable encoder's own ``ATTACHMENT_KEY`` and
    # ``_ATTACHMENT_FLOOR_BYTES``, imported rather than restated: the live pass
    # must externalize exactly the blocks the transcript would, under exactly the
    # key it writes, or a viewer resolves one shape and a resume the other.
    # Returns ``(value_or_copy, moved)``. The input is NEVER mutated: one producer
    # frame is handed to every recipient by :meth:`RuntimeServer._relay_on_loop`,
    # so a pass that rewrote it in place would have the first connection decide
    # what every later connection sends — and the later connection would then
    # enqueue a reference for a frame nobody measured. Only the spine that
    # actually changed is copied, which is ``filter_update_trajectories``'s
    # precedent for the same reason.
    # An image block is identified by carrying a LONG ``data`` string alongside
    # either the ``image``/``audio`` type or a ``mime_type``, rather than by
    # ``data`` alone the way the durable encoder does it. The durable encoder
    # has to key on ``data`` because it dumps with ``exclude_defaults`` and so
    # loses the block's discriminant; the live wire dumps the models whole, so
    # the discriminant is right there to check. Audio rides the same pass — a
    # recording is heavier than any screenshot, so leaving it inline while
    # images externalize would be the one payload this machinery exists for
    # staying large — and the block it returns KEEPS its ``type``, which is what
    # keeps the receiving side (``attached._inline_attachment_references``)
    # from re-inlining it as an image.
    # That NARROWS the exposure of a tool's free-form ``details`` payload rather
    # than removing it, and the difference is worth stating: a ``details`` blob
    # carrying BOTH a long ``data`` string and a string ``mime_type`` is still
    # rewritten into a reference (and resolves back to the same bytes on every in
    # repo client, so it is harmless today). It is unreachable in this tree for
    # the reason QA checked rather than by construction — the only ``details``
    # producer that emits ``mime_type`` is ``read``'s image path, which carries no
    # ``data``. A future producer that puts a mime type beside a payload under
    # ``data`` should expect this pass to see it as an image block.
    # A store that refuses the write (read-only home, full disk) leaves the
    # payload inline. The frame then stays large and the guard degrades it
    # honestly; a half-reference with no resolvable digest would instead render
    # as an unavailable image on every client.
    if isinstance(value, dict):
        data = value.get("data")
        if (
            isinstance(data, str)
            and len(data) >= floor
            and (value.get("type") == "image" or isinstance(value.get("mime_type"), str))
        ):
            ref = store.put(data, str(value.get("mime_type") or "image/png"))
            if ref is None:
                return value, 0
            block = {field_name: item for field_name, item in value.items() if field_name != "data"}
            block[key] = ref.digest
            block["mime_type"] = ref.mime_type
            return block, 1
        moved = 0
        copied: dict[str, Any] = {}
        for field_name, item in value.items():
            fresh, count = _reference_image_payloads(item, store, key=key, floor=floor)
            moved += count
            copied[field_name] = fresh
        return (copied, moved) if moved else (value, 0)
    if isinstance(value, list):
        moved = 0
        items: list[Any] = []
        for item in value:
            fresh, count = _reference_image_payloads(item, store, key=key, floor=floor)
            moved += count
            items.append(fresh)
        return (items, moved) if moved else (value, 0)
    return value, 0


def _strip_input_from_relay_frame(frame: dict[str, Any]) -> dict[str, Any]:
    """Shed the carriage keys from one relayed frame, copying only on change."""
    # Shed the carriage keys from one relayed frame, copying only on change.
    # The per-frame counterpart of ``history_window.strip_input_metadata`` for the
    # RELAY chokepoint (``_enqueue_client_frame``), where an ``event`` or
    # ``frontend_update`` frame fans out to every recipient: the same frame
    # object is shared, so a strip for one viewer must never mutate it for the
    # others — each touched nested dict is REBUILT, never popped in place, and a
    # frame with nothing to strip is returned as the same object.
    # Only the two known carriers are checked (a message event's own ``message``,
    # and a frontend update's ``changes["live_events"]`` entries) rather than
    # the frame recursively: this runs on EVERY relayed frame for a viewer that
    # has not negotiated the carriage, and a full walk would tax every token
    # delta to protect keys only messages carry.
    from local_operator.session.history_window import INPUT_WIRE_MESSAGE_FIELDS

    def without_input(message: dict[str, Any]) -> dict[str, Any]:
        return {
            name: value for name, value in message.items() if name not in INPUT_WIRE_MESSAGE_FIELDS
        }

    op = frame.get("op")
    data = frame.get("data")
    if not isinstance(data, dict):
        return frame
    if op == "event":
        message = data.get("message")
        if not isinstance(message, dict):
            return frame
        if not any(name in message for name in INPUT_WIRE_MESSAGE_FIELDS):
            return frame
        return {**frame, "data": {**data, "message": without_input(message)}}
    if op == "frontend_update":
        changes = data.get("changes")
        if not isinstance(changes, dict):
            return frame
        events = changes.get("live_events")
        if not isinstance(events, list):
            return frame
        fresh_events: list[Any] = []
        moved = False
        for event in events:
            if not isinstance(event, dict):
                fresh_events.append(event)
                continue
            message = event.get("message")
            if isinstance(message, dict) and any(
                name in message for name in INPUT_WIRE_MESSAGE_FIELDS
            ):
                moved = True
                fresh_events.append({**event, "message": without_input(message)})
            else:
                fresh_events.append(event)
        if not moved:
            return frame
        return {
            **frame,
            "data": {**data, "changes": {**changes, "live_events": fresh_events}},
        }
    return frame


def _provider_login_capable(conn: Any) -> bool:
    """Base viewer capability AND authenticated provider owner negotiation."""
    return bool(
        getattr(conn, "inline_ui", False) and getattr(conn, "inline_ui_provider_login", False)
    )


def _image_grid_capable(conn: Any) -> bool:
    """Base inline_ui capability AND authenticated image_grid negotiation."""
    return bool(getattr(conn, "inline_ui", False) and getattr(conn, "inline_ui_image_grid", False))


def _fit_daemon_inline_ui_messages(conn: Any, messages: dict[str, Any]) -> dict[str, Any]:
    carrier = {"inline_ui": {"version": 1, "messages": messages}}
    fitted = fit_optional_carrier(
        carrier,
        provider_login=_provider_login_capable(conn),
        image_grid=_image_grid_capable(conn),
        fit_base=lambda base: base,
        fits=lambda candidate: _frame_line_bytes(
            {"op": "inline_ui", "data": candidate["inline_ui"]}
        )
        <= _MAX_LINE_BYTES,
    )
    envelope = fitted.get("inline_ui")
    rows = envelope.get("messages") if isinstance(envelope, dict) else None
    return rows if isinstance(rows, dict) else {}


def _without_sync_inline_ui(payload: dict[str, Any]) -> dict[str, Any]:
    snapshot = payload.get("snapshot")
    if isinstance(snapshot, dict):
        clean = without_live_inline_ui(snapshot)
        if clean is not snapshot:
            return {**payload, "snapshot": clean}
    return payload


def _map_tool_results(
    value: Any, transform: Callable[[dict[str, Any]], dict[str, Any]]
) -> tuple[Any, int]:
    """Copy ``value`` rewriting every payload-bearing ``tool_execution_end`` result."""
    # Copy ``value`` rewriting every payload-bearing ``tool_execution_end`` result.
    # ``transform`` must return a NEW dict: the caller's input frame is shared with
    # every recipient of the relay, exactly as above. Recursing rather than
    # reaching for known paths is what makes this work for both envelopes the
    # chokepoint sees — an ``event`` frame carries the end directly, a
    # ``frontend_update`` carries one inside ``changes["live_events"]`` or a job's
    # ``job_trajectory_appends``.
    if isinstance(value, dict):
        if value.get("type") == "tool_execution_end" and isinstance(value.get("result"), dict):
            return {**value, "result": transform(value["result"])}, 1
        moved = 0
        copied: dict[str, Any] = {}
        for field_name, item in value.items():
            fresh, count = _map_tool_results(item, transform)
            moved += count
            copied[field_name] = fresh
        return (copied, moved) if moved else (value, 0)
    if isinstance(value, list):
        moved = 0
        items: list[Any] = []
        for item in value:
            fresh, count = _map_tool_results(item, transform)
            moved += count
            items.append(fresh)
        return (items, moved) if moved else (value, 0)
    return value, 0


def _shed_tool_result_payloads(frame: dict[str, Any], cap_bytes: int) -> dict[str, Any]:
    """Bound the result payloads of the tool ends in ``frame``, on a copy."""
    # Bound the result payloads of the tool ends in ``frame``, on a copy.
    # The share is RESIDUAL, measured the way :func:`_frame_size_without_delta`
    # measures: the frame is re-measured with every such result's payload blanked
    # (empty ``content``, ``details`` None) and what is left under ``cap_bytes`` is
    # what the payloads may spend. A fixed budget would be wrong in both
    # directions here — the frame's other content (a compacted transcript row, a
    # deep roster) is not this pass's to spend, and what it leaves varies by
    # orders of magnitude.
    # The bounding itself is ``frontend_state._bound_live_result_in_place``, the
    # same machinery the in-flight seed uses, so a card that sheds here and a card
    # that sheds on reconnect elide the same thing and say the same thing about
    # it. The event is never dropped: the EVENT is what settles the card, which is
    # why the seed keeps its rows too.
    # Two fallbacks, in order, before the frame is handed to the guard. The
    # residual share can only buy each row its legible text floor if it is at
    # least that large, and below it the bound overshoots by the floor it just
    # promised; when the bounded frame still does not fit, an EMPTIED result is
    # tried, because a settled card with nothing in it still beats the notice,
    # which loses the event and with it the settling. Only a frame with no tool
    # end at all — or one too large regardless of them — reaches the guard.
    # The emptied form is tried in BOTH places the bounded one can fail, including
    # the band where the share itself is non-positive. There the whole frame is
    # within ``_FIT_SHED_RESERVE_BYTES`` of the line: the bounded form cannot be
    # afforded, but the frame that fits is exactly the emptied one, and returning
    # the original instead degraded a delta that had a settled-card form available
    # (`degraded: True`, which costs the viewer a full re-sync).
    from local_operator.session.frontend_state import _bound_live_result_in_place

    emptied, count = _map_tool_results(
        frame, lambda result: {**result, "content": [], "details": None}
    )
    if not count:
        return frame
    emptied_size = _frame_line_bytes(emptied)
    residual = cap_bytes - emptied_size - _FIT_SHED_RESERVE_BYTES
    if residual <= 0:
        return emptied if emptied_size <= cap_bytes else frame
    share = residual // count

    def bounded(result: dict[str, Any]) -> dict[str, Any]:
        # ``_bound_live_result_in_place`` edits its argument and its blocks in
        # place, and the argument here is a slice of the shared producer frame.
        fresh = copy.deepcopy(result)
        _bound_live_result_in_place(fresh, share=share)
        return fresh

    shed, _ = _map_tool_results(frame, bounded)
    if _frame_line_bytes(shed) <= cap_bytes:
        return shed
    if emptied_size <= cap_bytes:
        return emptied
    return shed


def fit_frame_for_wire(frame: dict[str, Any], cap_bytes: int) -> dict[str, Any]:
    """Return ``frame`` prepared for the socket line, or the honest stand-in.

    WHY A FIT PASS IN FRONT OF THE GUARD. :func:`relay_frame_or_degraded` is
    honest but destructive: it sheds the WHOLE frame, so an oversized
    ``tool_execution_end`` never reaches the viewer, the live tool card never
    settles (``session/attached.py`` carries ``_pending_tool_ends`` and the
    ``⊘ interrupted`` fallback for exactly that stranded card), and the viewer
    falls back to a full re-sync. Measured on the operator's own session bytes
    (digest ``b8758f0a``, a 317,726-byte page render, base64 through the real
    store): one ``message`` with two of them serializes to an 847,600-byte
    frame, and two such rows to 1,695,113 bytes — 1.62x the 1 MiB line
    ``start_server(..., limit=_MAX_LINE_BYTES)`` enforces.

    The asymmetry that says this is the right layer: the DURABLE path already
    solved the shape. ``transcript._externalize_attachments`` moves any block
    over ``_ATTACHMENT_FLOOR_BYTES`` into the content-addressed store and leaves
    ``{"attachment": <digest>, "mime_type": ...}``, which every frontend
    already resolves — the desktop route, the phone daemon, and the resume path
    all read that key. The live event stream was the only route still shipping
    the base64.

    Ordered stages, cheapest first, each re-measured because each can be enough:

    1. Fits already -> returned UNCHANGED (identity), so the common path costs
       the single ``json.dumps`` it always cost.
    2. Image payloads moved to the attachment store, under the durable path's
       own key. Never partial: a store that refuses the write keeps the inline
       payload and the frame simply stays large.
    3. A payload-bearing ``tool_execution_end`` still oversized -> its result
       payloads bounded on a copy, so the EVENT survives to settle the card
       while only its payload is replaced by the existing honest marker.
    4. :func:`relay_frame_or_degraded`, unchanged in behaviour and authority and
       still the terminal step. Only a frame that is genuinely unfittable — an
       image-free oversize, a store that cannot be written, a payload the
       residual share cannot buy down — reaches it, and it still says so at
       ERROR because that is now an alarm rather than the normal path.
    """
    encoded = json.dumps(frame).encode()
    original = _frame_line_bytes(frame, payload=encoded)
    if original <= cap_bytes:
        _remember_wire_payload(frame, encoded)
        return frame
    op = frame.get("op", "frame")
    data = frame.get("data")
    if isinstance(data, dict):
        if op == "event" and isinstance(sidecar := data.get("inline_ui"), dict):
            # Exact text and widget offsets are all-or-nothing. Try the base
            # frame before externalizing attachments or degrading an event.
            # Prefer tiny explicit retractions if there is even that much room.
            base = {**frame, "data": without_inline_ui(data)}
            retracted = {
                **base,
                "data": {**base["data"], "inline_ui": inline_ui_retractions(sidecar)},
            }
            if _frame_line_bytes(retracted) <= cap_bytes:
                return retracted
            frame = base
            if _frame_line_bytes(frame) <= cap_bytes:
                return frame
        elif op == "frontend_update" and isinstance(changes := data.get("changes"), dict):
            clean = without_live_inline_ui(changes)
            if clean is not changes:
                frame = {**frame, "data": {**data, "changes": clean}}
                if _frame_line_bytes(frame) <= cap_bytes:
                    return frame
    referenced, moved = _reference_image_payloads(
        frame, AttachmentStore(), key=ATTACHMENT_KEY, floor=_ATTACHMENT_FLOOR_BYTES
    )
    if moved:
        if _frame_line_bytes(referenced) <= cap_bytes:
            logger.info(
                "session runtime: fitted an oversized %s frame to the socket line: "
                "%d -> %d bytes, %d image payload(s) moved to the attachment store",
                op,
                original,
                _frame_line_bytes(referenced),
                moved,
            )
            return referenced
        frame = referenced
    shed = _shed_tool_result_payloads(frame, cap_bytes)
    if shed is not frame:
        # Name only what actually happened: the shed stage runs on frames with
        # no image payload at all (a 2 MB text result is the measured case), and
        # "0 image payload(s) moved" in the one log line an operator can find
        # reads as a bug in the fit rather than as the stage that did the work.
        what = "tool result payload(s) bounded in place of degrading the event"
        if moved:
            what = f"{moved} image payload(s) moved to the attachment store, then {what}"
        logger.info(
            "session runtime: fitted an oversized %s frame to the socket line: "
            "%d -> %d bytes; %s",
            op,
            original,
            _frame_line_bytes(shed),
            what,
        )
        frame = shed
    return relay_frame_or_degraded(frame, cap_bytes)


def _compose_reuses_key(retained: dict[str, Any], incoming: dict[str, Any]) -> bool:
    """Whether ``incoming`` is a DIFFERENT call that reused a compose key."""
    # Whether ``incoming`` is a DIFFERENT call that reused a compose key.
    # ``argument_bytes`` is the running size of the arguments dictated so far, so
    # within one call it only ever grows. A decrease therefore cannot happen on
    # the call that is already holding the slot — it proves the key was recycled
    # by a new call, and folding the two together would splice one call's
    # progress onto another's row.
    # This is the second half of the step-boundary defence, and it is deliberately
    # independent of the first: the boundary reset needs a ``turn_start`` to be
    # present in the SAME compaction batch, which holds for a viewer stalled
    # across a step but not for one whose queue happens to contain only compose
    # frames from either side of it. Monotonicity needs no boundary frame at all.
    # Both are cheap, and the failure they guard — a snapshot folded backwards
    # past an execution start — is the exact stranded row this fold exists to
    # remove.
    # Missing or non-integer counts are treated as NOT a reuse: the fold is the
    # safe default here (an equal or absent count is what an un-throttled repeat
    # of the same call looks like), and refusing on every malformed frame would
    # reopen the overflow this method exists to close.
    previous = (retained.get("data") or {}).get("argument_bytes")
    current = (incoming.get("data") or {}).get("argument_bytes")
    if not isinstance(previous, int) or not isinstance(current, int):
        return False
    return current < previous


def relay_frame_or_degraded(frame: dict[str, Any], cap_bytes: int) -> dict[str, Any]:
    """Return ``frame``, or a small stand-in when it cannot be read.

    WHY A FRAME THIS BIG IS NOT MERELY LARGE. The attach client dials with
    ``limit=_READ_LIMIT_BYTES`` (the same 1 MiB as ``cap_bytes``), so an
    oversized line makes its ``readline`` raise ``LimitOverrunError``. That is
    unrecoverable rather than lossy — not because the bytes stay in the buffer
    (``readline`` DRAINS them: it deletes through the separator when it found
    one and clears the buffer when it did not, the same fact ``_on_connection``'s
    INBOUND prose below depends on), but because a frame the client never sees whole is
    one it cannot apply: a relay frame is a delta carrying a sequence, and the
    client's own contract says resuming after a silent gap is drift. The pump
    therefore dies, and the viewer paints "owner sent a frame too large to
    read" — the message the operator hit — losing the whole connection over one
    delta. ``frontend_sync`` has been guarded since it caused exactly this
    (see ``oversized_frame_report``); ``frontend_update`` and ``event`` were
    not, and a single 1,039,374-byte transcript row produced a 1,129,319-byte
    ``event`` frame that killed the socket.

    DEGRADING ONE DELTA IS SAFE; KILLING THE SOCKET IS NOT. Both relay frame
    types are deltas over state the viewer can recover by other means: it holds
    durable history and re-syncs through ``frontend_sync``, which carries the
    canonical snapshot. Dropping the payload costs one animation step that the
    next snapshot supersedes. Killing the connection costs the session.

    THE STAND-IN MUST STILL BE A VALID FRAME OF ITS OWN OP, which is why this
    is not one generic placeholder:

    * ``event`` — the payload is deserialized by ``deserialize_event``, which
      REQUIRES ``type``. A bare marker raises there, and although the client
      swallows callback failures (so the pump survives), the viewer would then
      silently miss the frame with nothing said. It degrades to a ``notice``
      instead: a real event type, rendered, and honest about what happened.
    * ``frontend_update`` — canonical deltas are NOT replacement-safe. The
      client checks ``epoch``/``sequence`` and closes the connection on a gap
      by design, precisely so canonical state can never drift. A placeholder
      that dropped the sequence would trip that check and kill the connection
      this function exists to save, so the sequencing fields are carried
      through and only the oversized BODY is shed. The viewer sees a
      well-sequenced delta whose payload says it was degraded.

    NEVER DROP WITHOUT SAYING WHAT TO DO. Both stand-ins are also PAUSED
    state: the owner has stopped being able to describe canonical state on
    this stream, so a client that keeps painting the last delta is showing
    a view that no longer follows the session. ``paused`` says so, and
    ``action: "reload"`` (the notice only) names the one recovery that
    exists — re-sync through ``frontend_sync`` and durable history. The
    flag CLEARS CLIENT-SIDE on the next complete frame: a ``frontend_sync``
    carries the whole snapshot, and the next ``frontend_update`` that is not
    ``degraded`` carries a body this stream can apply again. No new frame op
    is needed for the clear, which is why this stays an additive key on the
    frames old readers already accept.

    Cost on the hot path: one ``json.dumps`` per frame, measured at ~48µs on a
    20 KB frame (about 41% of the send's own serialization). That is an
    ADDITIONAL serialization, not a reused one — the send does its own — and it
    is accepted deliberately: the alternative is a frame the viewer cannot read
    at all, which costs the connection.
    """
    encoded = _frame_line_bytes(frame)
    if encoded <= cap_bytes:
        return frame
    op = frame.get("op", "frame")
    # NAME WHAT GREW, not just how big it got. The size alone cannot answer the
    # only actionable question this line raises — which field needs bounding —
    # and the cost is one extra serialization of a handful of fields on a path
    # that is already the slow one: the frame is over the limit and cannot be
    # sent at all. The attribution helper has existed for the connect-time
    # ``frontend_sync`` path all along; this warning went without it, which is
    # how one machine accumulated 44,681 of these lines naming no cause.
    from local_operator.session.frontend_state import largest_frame_fields

    fields = largest_frame_fields(frame)
    logger.error(
        "session runtime: %s frame is %d bytes, over the %d-byte socket line limit%s; "
        "relaying a degraded placeholder instead of killing the connection "
        "(the viewer recovers this state through frontend_sync + durable history)",
        op,
        encoded,
        cap_bytes,
        f"; largest fields: {fields}" if fields else "",
    )
    text = (
        "A live update was too large to send and was dropped; "
        "the view refreshes from the session's own history."
    )
    if op == "frontend_update":
        data = frame.get("data")
        data = data if isinstance(data, dict) else {}
        # Sequencing preserved (see above): shed the body, never the epoch or
        # the sequence number the client's gap check depends on.
        return {
            "op": op,
            "data": {
                "epoch": data.get("epoch"),
                "sequence": data.get("sequence"),
                "degraded": True,
                "degraded_reason": text,
                # The rendering half of the same fact: a viewer that only
                # paints what it can apply needs to know it is paused, not
                # merely that one delta was dropped. Additive, so an older
                # reader ignores it exactly as it ignores any extra key.
                "paused": True,
            },
        }
    return {
        "op": op,
        "data": {
            "type": "notice",
            "text": text,
            "kind": "warning",
            # A notice is passive; these two keys are what make it
            # ACTIONABLE, and they are the event-frame half of the pair
            # documented on ``FrontendUpdate.degraded``.
            "paused": True,
            "action": "reload",
        },
    }


# A projection is replaceable state. If a peer cannot accept one within this
# bound, dropping that peer is safer than blocking authority-bearing ACKs for
# every healthy front end. Daemon and legacy attach clients still receive
# full projections; full-TUI clients (events + frontend_state) do not, so
# they get a longer bound — a 1 s stall on a TUI reflow was dropping a
# healthy viewer and synthesising a false "interrupted".
_SEND_TIMEOUT_S = 1.0
_TUI_SEND_TIMEOUT_S = 5.0
#: How long shutdown waits for a shielded frontend bind to land before the
#: runtime's loop can disappear — see ``RuntimeServer._drain_abandoned_binds``.
#: The same order as ``RuntimeServer.close``'s own bounded join (2.0s).
_ABANDONED_BIND_DRAIN_S = 2.0
# Raw events are lossless only while a follower keeps pace. One bounded FIFO per
# event client prevents a non-reader from retaining an unbounded stream before
# its active drain reaches the timeout; overflow drops that client so it can
# reconnect through durable history + canonical frontend_sync instead of drift.
_EVENT_QUEUE_MAX = 64

#: Drop reasons that are an ordinary part of a client's life, kept at INFO: a
#: close the runtime itself was asked for (``runtime shutdown``), a peer that
#: closed first, and a daemon dial that superseded its own predecessor. Every
#: OTHER reason means the runtime removed a client that had not asked to leave —
#: an attach-cap eviction, a queue overflow, a send timeout — which is exactly
#: the event a viewer learns about only as a cold facade, so those are logged at
#: WARNING. Derived from the call sites rather than guessed: see the eleven
#: ``_drop_client`` callers, and keep this list beside any new one.
#:
#: ``frontend requested but unsupported`` is deliberately NOT in this set, and
#: the call is a decision rather than an oversight (review n1). It reads like a
#: client-caused drop, but the level is chosen by what the user sees, and what
#: they see is identical to an eviction: a viewer that asked to be kept live is
#: cut off and reads cold next. The cause is also permanent rather than
#: transient — a runtime whose handler has no ``subscribe_frontend`` refuses
#: every reconnect the same way — so burying it at INFO would make the one
#: recurring reason a viewer keeps going cold the one reason the log does not
#: show without turning INFO on for the whole runtime.
_GRACEFUL_DROP_REASONS = frozenset(
    {"runtime shutdown", "reader eof", "reader reset", "daemon replaced"}
)

# Ops whose answer is structured data (a typed slash result, a cancel count)
# rather than a one-line receipt: they reply with a ``result`` frame so the
# invoker renders the outcome locally instead of the owner's transcript
# printing it.
#: How long ``announce_stop`` will wait for its frame to be handed to the
#: transport on the thread-hosted path. Bounds a courtesy write against a
#: stalled viewer: the caller is the TUI's event loop during a /stop, so this
#: is a frozen-UI budget, not a delivery guarantee. A viewer that misses the
#: frame degrades to the pre-announcement behaviour; the stop is unaffected.
_ANNOUNCE_WRITE_TIMEOUT_S = 0.25

#: How long a thread-mode serve loop waits between close-latch re-checks.
#: ``_request_close`` wakes the loop directly (``_wake_close_wait``), so this is
#: a BACKSTOP rather than the mechanism: work is signalled, not polled — the
#: same choice ``analytics/recorder.py`` makes when it wakes its writer with a
#: queue sentinel instead of sleeping on a flag. No ordering loses the signal:
#: the loop publishes its event and THEN reads the latch, the closer sets the
#: latch and THEN reads the event, so one of the two always sees the other. The
#: timeout only bounds a wake that failed outright (``call_soon_threadsafe``
#: refusing), because a serve loop parked forever would leave the listener bound.
#: It was 0.2 s, i.e. five timer wakes a second for the life of EVERY idle
#: runtime, which is a real share of a host carrying dozens of them.
_CLOSE_WAIT_BACKSTOP_S = 30.0

#: How long ``wait_until_published`` waits for ``start()``'s record to land.
#: ``start()`` hands the work to a thread and returns, so the caller's next
#: statement still sees ``control_port == 0`` and a record file that does not
#: exist yet. This is therefore a bound on a FAILURE rather than on the normal
#: path — the thread's first act is a loopback bind, measured in single-digit
#: milliseconds — and it is deliberately generous, because the two errors are
#: not symmetric: a caller that gives up early reports a control surface that is
#: about to exist, while one that waits an extra few seconds only delays a boot
#: that is already broken.
_PUBLISH_WAIT_TIMEOUT_S = 15.0

#: Sentinel for ``_retire_if_pristine``'s single-hop re-check. The re-check and
#: the stop go to the session's loop TOGETHER (see that method), so "work
#: arrived" has to come back as a value rather than as an early return, and the
#: value crosses a thread boundary — a module-level singleton is comparable by
#: identity from either side, where a local one would only work by luck.
_WORK_ARRIVED = object()

#: How long ``_shutdown_impl`` waits for requests the reader loops have ALREADY
#: admitted to finish answering, before it closes the sockets they answer on.
#:
#: Five seconds, and the number is chosen from the two bounds it sits between:
#: a hop into another thread's event loop is milliseconds when that loop is
#: healthy (measured: a TUI hop returns in 0.0-0.1 s), and every client
#: speaking to this socket gives a reply 15 s (``attach_client.ACK_TIMEOUT_S``)
#: — so a shutdown that waits a few seconds gets the ack out while still being
#: far below the caller's own patience. The wait exists because the ``stop`` op
#: is answered by a hook that tears this runtime down (see
#: ``_await_in_flight_requests``); a longer grace would buy nothing (a request
#: still parked after 5 s is parked on something that is not going to answer)
#: and would delay every genuine shutdown by that much.
_SHUTDOWN_REPLY_GRACE_S = 5.0

_PAYLOAD_OPS = {
    "slash_result",
    "cancel_subagents",
    "job_trajectory",
    "fork_snapshot",
    "credential",
    "mcp_credentials",
    # Session code memory: the desktop canvas panel's list/create/update/delete
    # verbs over the session's live eval-kernel namespace. A payload op rather
    # than a receipt op because its answer IS the data the panel renders (and a
    # `busy`/refusal state it must not paint as an empty list). Additive on the
    # wire: an older runtime does not list it in `_PAYLOAD_OPS`, so it answers
    # `unknown op`, which the viewer reports as `unsupported` — the honest
    # "this backend cannot read code memory" the panel has a sentence for.
    "variables",
    # The §6 redaction forward: the ONE other op that carries a secret's value,
    # and only in its own named field. It is a distinct op from ``credential``
    # on purpose — the handler registers the value with the runtime's redactor,
    # it does not store a credential — so it must never be reachable through
    # that verb table. Old runtimes answer unknown-op, which the viewer's sink
    # treats as a failure and (correctly) fails closed on.
    "register_secret_redaction",
    "history_page",
    "frontend_sync",
    # The subagent composer's on-demand snapshot (docs/SUBAGENT_COMPOSER.md
    # §3.5): its answer IS data (model, effort rungs, liveness), like
    # ``job_trajectory``. Additive: an older runtime answers ``unknown op``.
    "child_status",
    "record_shell",
}

#: Ops a connection may run while its canonical ``frontend_sync`` is still being
#: built and is not on the wire yet.
#:
#: The bind is a cross-thread hop onto the session's loop, so a session inside a
#: synchronous step of a turn parks it for the length of that step. Running the
#: bind inline therefore made a follower's socket DEAF rather than slow: the
#: reader loop had not started, so nothing the client sent was read at all — not
#: even a ``ping`` — while a daemon or phone dial to the same runtime kept
#: answering (measured: review round 2, UX U6). ``_on_connection`` now starts the
#: bind as a task and enters the reader loop first, which is what makes this set
#: necessary: a connection that is reachable but not yet AUTHORITATIVE must not be
#: allowed to act on state it has not been told about.
#:
#: So: health, and the FOUR ways to regain control of a turn — ``stop``,
#: ``abort``, ``steer`` and ``cancel``. The first three (with ``cancel``, whose
#: ``immediate`` mode routes to ``abort``) are the kill switch in its rungs, and
#: withholding them until a sync lands would deny a supervisor the ability to
#: stop a runaway session precisely when its loop is stuck — the situation this
#: set exists for.
_SYNC_PRIORITY_OPS = frozenset({"ping", "stop", "stop_if_idle", "abort", "steer", "cancel"})


class _StopRefused(ValueError):
    """A stop refusal that names its cause as a machine token."""

    # A stop refusal that names its cause as a machine token.
    # ``stop_if_idle`` is the idle-only verb, and the refusals it raises are the
    # only ones whose WHY the caller acts on differently: work in flight is worth
    # retrying, a missing idle-only capability never is. So the cause rides the
    # error frame as its own field instead of being parsed back out of the
    # sentence — the sentence may be translated or reworded, the cause may not
    # (agent review round 1 R2's "stable tokens" rule).
    # Deliberately NOT folded into ``wire.errors.*``'s ``error_code``: that
    # vocabulary is the desktop plane's closed category set that released clients
    # switch on by equality, and these four tokens are not part of it.

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _idle_refusal_reason(handle: Any) -> str:
    """The idle-latch's recorded cause for refusing ``stop_if_idle``."""
    # The idle-latch's recorded cause for refusing ``stop_if_idle``.
    # ``begin_retire`` records the reason ``may_refresh`` gave as it refuses, so
    # this reads the SAME sample that made the decision. Re-probing here would be
    # a second ``is_busy`` read against state that has moved on since.
    # Anything unexpected — a host that records nothing, an unknown reason
    # string — is reported as work in flight, which is the answer that says "this
    # may clear on its own" rather than the one that says "never retry".
    # THE ONE RECORDED REASON THAT IS NOT WORK IN FLIGHT IS CHECKED FIRST: a
    # handle that has already committed to its own disposal records "already
    # disposing" (:meth:`ServingSessionHandle.begin_retire`). It is leaving, not
    # busy, and folding that into ``busy`` told the operator to retry once the
    # session was idle — advice about a session that will be gone before the
    # retry (R3 / Q-1). Its own token, so the ladder reports the skip it already
    # reports for a record whose ``leaving`` field is set
    # (``control.REASON_LEAVING``).
    refusal = str(getattr(handle, "_retire_refusal", "") or "")
    if "already disposing" in refusal:
        return "leaving"
    # Updating is neither conversational work nor an accepted stop. Preserve
    # its own cause so the caller uses its conservative unconfirmed receipt,
    # not the busy sentence or a claim that this stop was already accepted.
    if refusal == "updating":
        return "updating"
    if "wake" in refusal:
        return "wake"
    return "busy"


#: Ops exempt from their connection's op CHAIN. A different question from
#: :data:`_SYNC_PRIORITY_OPS`: that set decides what may run before the sync
#: lands (ADMISSION), this one decides what may run without waiting for an
#: earlier op to finish (ORDERING).
#:
#: ``ping`` and ``abort``. ``ping``: its answer cannot depend on session state: it reports that the
#: runtime's loop is alive and serving. Chaining it made it report something
#: else entirely — measured over a real socket (review round 1, UX U3), a
#: ``ping`` sent after a parked ``steer`` on the SAME connection went unanswered
#: for 8-15 s, so the one request a surface speaks to ask "are you there" was
#: queued behind a mutation.
#:
#: ``abort``: the kill switch, and the same failure with worse consequences. A
#: prompt-class op sent while the owner is mid-turn parks inside the handle until
#: the turn lock frees, and every later op on that connection used to wait for
#: it — including the Stop. Measured against a real daemon (QA cancel matrix,
#: F1): a Stop pressed 1 s after such a parked ``prompt`` got no reply for
#: 15.02 s (the client's ack timeout, a 503 ``runtime_busy``) and stopped
#: nothing; the running tool lived to its natural end at +56.9 s; and because a
#: client-side timeout cancels nothing, the abort was still queued and then
#: executed the moment the parked op settled — aborting the user's NEXT turn
#: instead of the one the press was for. This is the "cannot stop the session
#: you are looking at" failure that :data:`_SYNC_PRIORITY_OPS` already refuses
#: at admission; exempting ``abort`` here extends the same promise to ordering.
#: Controls on the same daemon: an abort on a fresh connection took 4 ms, on the
#: same connection with nothing parked 11 ms — so the chain, not the abort, was
#: the whole delay.
#:
#: What the exemption changes, stated plainly: an earlier-admitted ``prompt``
#: whose turn has NOT begun is no longer waited for. The abort stops the turn
#: running now — exactly what it does on a fresh connection — and the queued
#: prompt then runs, unaborted. That is deliberate (a Stop pressed before the
#: owner has a turn answers ``idle``, and the message the user typed is not
#: eaten by it); the alternative is the deferred-abort bug above. ``abort`` is
#: repeat-safe only while it targets the same turn, not idempotent: each press
#: re-runs the gate and subagent teardown, and two Stops can now overlap within
#: ``_ABORT_SETTLE_BUDGET_S`` where the chain used to serialise them, so both
#: may report stopping the same children (harmless).
#:
#: ``steer`` is order-dependent (it must not overtake the ``steer`` before it),
#: so it stays chained. ``stop`` and ``cancel`` are left chained because no
#: surface sends them on a shared connection (supervisors and ``lop stop`` dial
#: afresh per request), NOT because they are order-dependent: ``cancel`` with
#: ``mode="immediate"`` routes straight to ``abort`` and stalls identically
#: behind a parked op, so it would deserve this same exemption if a surface
#: ever sends it on a shared connection. The cut is pinned by test so widening
#: it is a visible choice.
#:
#: Advertised on both ``SessionRecord.capabilities`` and the welcome frame's
#: ``capabilities`` map so attached clients know this runtime routes queued-ask
#: mutations onto :attr:`_ClientConn.ask_chain` and live gate answers off
#: :attr:`_ClientConn.op_chain`, making live-client reuse HOL-safe.
ASK_LANE_CAPABILITY = "ask-lane-v1"

#: Live gate answers (``approval_answer``, ``ask_answer``) resolve an in-memory
#: pending waiter in O(1), and ``operator_challenge`` mints a single-use
#: connection-local nonce before operator-signed ``approval_answer`` /
#: ``bridge_decide`` / authority-increasing requests. None of them touch the
#: session turn loop, and none may stall behind a parked prompt or slow slash
#: command on ``conn.op_chain`` (``_MAX_CHALLENGES_PER_CONN``,
#: ``_MAX_LIVE_CHALLENGES``, single-use ``pop``, and ``site_card_verified``
#: checks inside the ``operator_challenge`` handler remain unchanged).
#:
#: Everything else keeps its place in the chain, because ordering is what stops
#: two mutations interleaving. An exempt op never becomes the chain head — see
#: :meth:`RuntimeServer._dispatch_frame`.
# Location provide/cancel are prompt-settlement control ops (they never start
# model turns or write prompt-journal entries), so like ``approval_answer``
# they must reach ``broker.submit_fix`` / ``cancel_location_request`` promptly
# rather than head-of-line queue behind a slow chained op on ``conn.op_chain``.
_UNCHAINED_OPS = frozenset(
    {
        "ping",
        # A local cache hint has no effects on the turn or desktop. Never
        # park it behind a prompt, or a prompt behind its owner-loop hop.
        "desktop_computer_prewarm",
        "abort",
        "approval_answer",
        "ask_answer",
        "operator_challenge",
        "location_provide",
        "location_cancel",
        "location_provide_local",
        "location_cancel_local",
    }
)

#: Queued-ask control mutations routed onto :attr:`_ClientConn.ask_chain`.
#:
#: Why a dedicated chain rather than unchained: preserves strict FIFO ordering
#: *among* queued-ask mutations from the same client (e.g. ``ask_respond``
#: followed immediately by ``ask_revise`` on the same ask id) while completely
#: decoupling them from ``conn.op_chain`` (turns, prompts, steals, slash
#: commands) and ``conn.switch_chain``. ``stop`` and ``cancel`` stay on
#: ``conn.op_chain`` (pinned by test).
_ASK_QUEUE_OPS = frozenset(
    {"ask_respond", "ask_revise", "ask_decline", "ask_dismiss", "bridge_decide"}
)

#: Desktop presence lease mutations routed onto :attr:`_ClientConn.presence_chain`.
#:
#: Why a dedicated chain rather than unchained or ``conn.op_chain``: preserves
#: strict FIFO ordering *among* presence ops from the same connection (e.g.
#: ``desktop_watch`` followed immediately by ``desktop_withdraw`` cannot
#: reorder and clobber the newer lease state), while completely decoupling them
#: from ``conn.op_chain`` (turns, prompts, commands), ``conn.switch_chain``,
#: ``conn.ask_chain``, and ``conn.steer_chain`` so presence heartbeats never
#: stall behind parked prompts and prompts never head-of-line block behind
#: presence beats.
_PRESENCE_OPS = frozenset({"desktop_watch", "desktop_withdraw"})

#: The error frame's message bound. A refusal's prose is unbounded in principle
#: (provider text, nested causes), and every reader prints it on one receipt.
ERROR_MESSAGE_MAX = 400

#: The longest trailing remedy line :func:`bounded_error_message` keeps whole.
ERROR_REMEDY_MAX = 300

#: The shortest opening of a reason :func:`bounded_error_message` keeps when it
#: trims the MIDDLE: long enough for a refusal's leading clause (#3542's
#: "catalogue needs a device-scoped share" is 37), which older readers key on.
ERROR_REASON_OPENING_MIN = 60


def bounded_error_message(text: str, limit: int = ERROR_MESSAGE_MAX) -> str:
    """Bound an error frame's message WITHOUT cutting its trailing remedy command.

    WHY (QA round 1 Q3 on #3554): the frame used to be ``str(exc)[:400]``, and
    #3542's catalogue refusal — a reason, then the exact command on its own
    line in backticks (``shared_catalogue._device_scope_refusal``) — runs past
    400 characters, so a peer create printed the command with ``--scope device``
    and the network id cut off: a remedy that, pasted, does the wrong thing.

    WHY THIS ROUTE rather than a larger cap or a separate field: a larger cap
    only moves the cliff for the next long reason, and a field needs every hop
    (relay, CLI, desktop) to learn it while an older requester still reads the
    cut ``message``. The command is the part a reader acts on and the reason the
    part they can do without, so the REASON is clipped and the command kept. The
    rule is structural, not keyed on one sentence: a last line that is one
    backticked token (the house form for a pasteable command) and fits
    ``ERROR_REMEDY_MAX`` is kept whole; anything else is cut as before.

    THE LEAD-IN TRAVELS WITH THE COMMAND (design D4 = QA Q4 on #3554). Keeping
    only the command cut #3542's "To allow it, run on <owner>:" — the one
    clause saying WHERE to paste it — so a reader got a command with no
    instruction. When the reason ends in ``:`` (the house form for "the command
    below does this"), its trailing WHOLE sentences are kept too — as many as
    fit beside an opening of at least ``ERROR_REASON_OPENING_MIN`` — and the
    cut falls in the middle of the reason. Whole sentences, and the opening cut
    back to a word (#3556 round 1, design D2): a character cut there left
    "it l… To allow it", a broken word right before the line a reader acts on,
    and dropped the consent clause ("it lends openai to every session on X")
    the owner is being asked to accept. Boundaries are ``". "`` and a newline;
    one missed (an abbreviation, a lead with no sentence before it) only keeps
    less, never more than the limit. Chosen
    over re-flowing #3542's refusal onto three lines because the rule stays
    structural and in one place: the refusal's sentence is shared with
    ``lop network ready`` and keyed on by older readers, while every other
    remedy that ends "…, run:" gets the same protection for free.
    """
    if len(text) <= limit:
        return text
    head, newline, tail = text.rpartition("\n")
    if (
        newline
        and len(tail) <= ERROR_REMEDY_MAX
        and len(tail) > 2
        and tail.startswith("`")
        and tail.endswith("`")
        and tail.count("`") == 2
    ):
        budget = limit - len(tail) - len("\n")
        lead = ""
        if head.endswith(":"):
            # Earliest boundary first = the most whole sentences that still fit.
            for boundary in re.finditer(r"\. |\n", head):
                suffix = head[boundary.end() :]
                if len(suffix) + len("… ") + ERROR_REASON_OPENING_MIN <= budget:
                    lead = suffix
                    break
        # The opening never reaches into ``lead``: were the cut at or past its
        # boundary, head plus tail would already fit, which the guard ruled out.
        room = budget - len("…") - (len(lead) + 1 if lead else 0)
        if room > 0:
            opening = head[:room]
            space = opening.rfind(" ")
            if space > room // 2:
                opening = opening[:space]
            cut = f"{opening.rstrip(' ,;:—')}…"
            return f"{cut} {lead}\n{tail}" if lead else f"{cut}\n{tail}"
    return text[:limit]


#: Ops that change the model or reasoning effort, and so ride their OWN lane of
#: the connection's op chain instead of queuing behind whatever was admitted
#: before them.
#:
#: WHY. A switch takes effect at the next provider call, and the user reaches
#: for it mid-turn because the running model is doing badly (see
#: ``Session.set_model``). The desktop's attach connection is shared with its
#: sends, and a ``prompt`` sent while a turn runs PARKS inside the handle until
#: the turn lock frees (``wait_for_turn``). Chained behind it, the switch waited
#: for the whole remaining turn. Measured on a real runtime
#: (``scripts/bench_model_switch.py --condition parked``: 12 lanes, a 240-child
#: roster, a 40 MB transcript, one prompt parked on the same connection): the
#: dispatcher first SAW a ``set_model`` 31.3 s after it was sent and the client
#: gave up at its 15 s ack bound; ``set_effort`` the same (16.9 s). That is the
#: operator's "/model did not run: the app waits up to 20 seconds".
#:
#: WHAT ORDERING SURVIVES. Two guarantees, and the lane is shaped to keep both:
#:
#: * switches stay in order AMONG THEMSELVES — each waits for the previous
#:   switch on this connection (``_ClientConn.switch_chain``), so a quick
#:   A-then-B cannot land as B-then-A;
#: * anything admitted AFTER a switch still waits for it — the chain head
#:   becomes a join of the previous head and the switch, so a ``prompt`` sent
#:   after a ``/model`` runs on the model the user just picked (the draft's
#:   ``_consume_model_override`` awaits the switch before it sends, and a
#:   client that does not await is still ordered by this join).
#:
#: The one thing given up is that a switch no longer waits for an op admitted
#: BEFORE it that is still parked — which is the point: a parked prompt whose
#: turn has not begun will now run on the newly picked model, exactly what the
#: switch would have done to the turn in flight anyway.
#:
#: ``slash``/``slash_result`` belong here only for the commands that ARE
#: switches, or dials a switch resets (:data:`_SWITCH_SLASH_COMMANDS`): the desktop's model picker
#: dispatches its choice as ``slash_result`` ``/model`` (see
#: ``AttachedSession.route_shared_slash``), and every other slash keeps its
#: place in the main chain. See :func:`_is_switch_frame`.
_SWITCH_OPS = frozenset({"set_model", "set_effort"})

#: The routed slash commands that ride the switch lane, by registry PRIMARY name.
#:
#: ``/fast`` is here for ORDER, not speed (PR #3053 QA round 1, Q1-2). It is a
#: dial on the model's spec, and a genuine ``/model`` switch drops it. Left on
#: the main chain while ``/model`` overtook, a ``/fast on`` sent BEFORE a
#: ``/model B`` behind a parked prompt landed AFTER the switch, so the session
#: ended on B with the premium tier on, where the send order (and the base
#: behaviour) ends on B with it off. On the same lane the two keep send order
#: among themselves, which is the lane's first guarantee.
_SWITCH_SLASH_COMMANDS = frozenset({"model", "effort", "fast"})

#: DEFERRED SETTINGS ARE ACCEPTED IMMEDIATELY. A ``defer_ok`` switch is acked
#: ``queued`` without waiting on the session loop (``_run_deferrable_switch``),
#: idle or busy — once its hop is QUEUED there, never once it has run: an
#: earlier 1.5 s inline window, measured at busy medians of 528–796 ms,
#: failed the operator's instant-acceptance requirement. Application and
#: outcome delivery stay ordered on the switch lane; the outcome travels as
#: ``settings_result``/``settings_results`` state, never on the reply. A caller
#: that must carry a refusal on its reply (the relay's remote create) simply
#: does not send ``defer_ok``.


@dataclass
class _DeferredReply:
    """Suppress the body reply after the immediate queued receipt.

    The receipt task sends acceptance first. Its child body inherits this gate
    so deep dispatch/error arms cannot emit a second reply for the same req.
    State/event frames are not replies and remain unaffected.
    """

    conn: Any
    req: Any
    sent: bool = False
    queued: bool = False
    #: Set when the body reaches its handle call (``_settings_request_kw``),
    #: which is what lets the ``queued`` ack trail the session-loop hop it
    #: promises (see ``RuntimeServer._run_deferrable_switch``). Created lazily
    #: on the runtime loop that owns the gate.
    dispatched: asyncio.Event | None = None


#: The ``_DeferredReply`` of the switch body running in THIS task context, read
#: by ``_send_to``. A context variable rather than a per-connection map because
#: the body's reply is written from deep inside ``_on_request``'s many arms; the
#: deferred body task sets it once and every send it makes sees it, while no
#: other task (state pushes, other connections) can.
_DEFERRED_REPLY: contextvars.ContextVar[_DeferredReply | None] = contextvars.ContextVar(
    "lop_deferred_switch_reply", default=None
)

#: Reply ops ``_DeferredReply`` gates. Event and state frames are never replies.
_REPLY_OPS = frozenset({"ack", "result", "error"})


def _defers_reply(frame: dict[str, Any]) -> bool:
    """Whether a switch frame opted in to a ``queued`` ack (``defer_ok``).

    Strictly ``True`` and a present ``req``: without a ``req`` there is nothing
    to answer, and anything other than the literal ``true`` keeps the historic
    "answer when it lands" contract byte-for-byte.
    """
    return frame.get("defer_ok") is True and frame.get("req") is not None


def _is_switch_frame(frame: Any) -> bool:
    """Whether ``frame`` is a model/effort switch that rides the switch lane."""
    # Whether ``frame`` is a model/effort switch that rides the switch lane.
    # The slash command is resolved through the registry's alias table
    # (``primary_slash_name``) because the owner's dispatcher resolves it the same
    # way before it runs (``run_slash_authoritative``): a client sending the
    # advertised alias ``/models`` reaches the same ``/model`` branch, and must
    # reach it through the same lane (review round 1, R1-3).
    if not isinstance(frame, dict):
        return False
    op = frame.get("op")
    if op in _SWITCH_OPS:
        return True
    if op not in ("slash", "slash_result"):
        return False
    command = frame.get("command")
    if not isinstance(command, str):
        return False
    from local_operator.slash_commands import primary_slash_name

    return primary_slash_name(command.strip().lower()) in _SWITCH_SLASH_COMMANDS


#: Connection-LOCAL ops admitted alongside the priority set above. Not a widening
#: of it: each mutates only this connection's own relay state and never touches
#: the session, so none can act on a connection that has not yet been made
#: authoritative — which is the whole reason the priority set is closed. They
#: must be admitted, because the dial path re-asserts some of them immediately
#: after reading the welcome and BEFORE it awaits the sync frame, each under its
#: own bound; refusing those would turn every reconnect of a parked viewer into
#: an error frame.
#:
#: READ THE GATES PER MEMBER; DO NOT SUMMARISE THE SET. This paragraph carried a
#: count and a class for four consecutive review rounds and was wrong every time
#: (the artifact held a different set each round: ``watch_job``/``unwatch_job``
#: were called daemon-gated although they carry no shape gate at all, and the
#: attach-gated members went unnamed). So, from the ``_on_request`` arms:
#:
#: * ``watch`` / ``unwatch`` — gated to a REGISTERED DAEMON, and SILENTLY so:
#:   the arm runs only for ``conn.kind == "daemon"`` on a registered writer; an
#:   attach client's frame is accepted and changes nothing, deliberately, because
#:   only the daemon's count is ever cleared. Present here for the daemon's dial.
#: * ``watch_job`` / ``unwatch_job`` — NO SHAPE GATE AT ALL. The arm validates
#:   only that ``job_id`` is a non-empty string and then adds or discards it on
#:   this connection's own ``watched_jobs``; attach and daemon are treated
#:   identically.
#: * ``desktop_watch`` — REFUSED BY SHAPE: a registered ``kind == "attach"``
#:   connection whose ``surface == "desktop"``, plus boolean ``visible`` /
#:   ``can_notify``; anything else gets the error frame.
#: * ``desktop_withdraw`` — REFUSED BY SHAPE: a registered ``kind == "attach"``
#:   connection whose ``surface == "desktop"``; no fields are read. The
#:   bridge's explicit "the pane left" signal (the one frame that clears the
#:   session-scoped attach memory).
#: * ``viewer_watch`` — REFUSED BY SHAPE: a registered ``kind == "attach"``
#:   connection and a boolean ``displaying``.
#: * ``event_mute`` / ``event_unmute`` — REFUSED BY SHAPE: attach-only, because
#:   the relay they mute is never sent to a daemon at all.
#:
#: The dial path depends on the event mute, ``viewer_watch``,
#: ``desktop_watch`` and ``desktop_withdraw`` — four of the five
#: refusal-by-shape members enumerated above — which ``session/attached.py``
#: re-asserts (or, for the withdrawal, replays) right after the welcome,
#: exactly in the window where the canonical sync is still in flight. The
#: ``watch`` and ``watch_job`` families are here for the daemon and child-page
#: dials that send them, not for that reconnect.
#:
#: Their post-ack refresh/push exemption is what makes them a MIRROR of an
#: existing decision rather than a second one, and it covers ``watch``,
#: ``unwatch``, ``watch_job``, ``unwatch_job``, ``desktop_watch``,
#: ``desktop_withdraw``, ``event_mute`` and ``event_unmute`` — every member of
#: this set except ``viewer_watch`` and ``activity``.
_SYNC_LOCAL_OPS = frozenset(
    {
        "watch",
        "unwatch",
        "watch_job",
        "unwatch_job",
        "desktop_watch",
        "desktop_withdraw",
        "viewer_watch",
        "activity",
        "event_mute",
        "event_unmute",
    }
)


#: How often the queued move's watcher re-checks the boundary and the record
#: (design note §5.4). Half a second is the worst-case latency between a turn
#: ending and the move pausing, and the poll is one tiny-file read plus one hop
#: to the session loop.
QUEUED_MOVE_TICK_S = 0.5

#: The mesh watcher's stages that mean a move is IN FLIGHT in this runtime. Every
#: other value it leaves behind (``cancelled``, a terminal record phase) is a
#: stand-down kept only for the relay's ``queue_move`` reply, and must not block a
#: later cwd move (agent review round 2, R2-M1).
_MOVE_IN_FLIGHT_STAGES = frozenset({"finishing", "paused", "retiring"})


#: Default for ``network.move.attach_window_s``: how long a queued move holds
#: for attached clients to convert to remote viewers or detach cleanly before
#: the retirement commits. Matches the existing handoff announcements' window
#: (OQ13); the key is read at the moment of use so an operator's change lands
#: on the next queued move without a runtime restart.
QUEUED_MOVE_DEFAULT_WINDOW_S = 30.0


def _queued_move_window_s(root: Path) -> float:
    """The attach window for a queued move, clamped to sanity.

    ``read_config`` is the network package's one reader for ``network.*`` keys;
    a malformed value is the default rather than an error — a move must not
    fail on a config typo — and the clamp bounds a hostile or fat-fingered
    value to an hour.
    """
    from local_operator.network.store import read_config

    try:
        value = float(
            read_config(
                ("network", "move", "attach_window_s"),
                QUEUED_MOVE_DEFAULT_WINDOW_S,
                root=root,
            )
        )
    except (TypeError, ValueError):
        return QUEUED_MOVE_DEFAULT_WINDOW_S
    return max(0.0, min(value, 3600.0))


#: THIS PROCESS'S HOSTED RUNTIMES, by session id, and it exists for ONE message:
#: "the move intent for your session was just written — start consuming it".
#:
#: A QUEUED MOVE IS ASKED FOR MID-TURN, by a tool call running inside this very
#: process. Until this index existed, nothing in the asking runtime ever woke the
#: consumer again: the watcher had been started at boot (with no intent, so it
#: exited), and the request sat on disk until some later process boot happened to
#: find it — so a move did nothing at all in a live session (agent review round 1,
#: B1; UX round 1, U1). The index is weak on purpose: a runtime that goes away is
#: dropped by the collector, and the marker is the durable half a successor reads.
_HOSTED_RUNTIMES: "weakref.WeakValueDictionary[str, RuntimeServer]" = weakref.WeakValueDictionary()


#: What :func:`notify_move_queued` answers when the woken runtime can act at its
#: next idle point AND a viewer will follow the session there.
CWD_MOVE_READY = "ready"

#: The same, with NOBODY able to follow: the runtime retires and writes the
#: destination as the session's recorded truth, so the session goes COLD until it
#: is engaged again (a message, a wake, ``lop exec``) and that engage boots it in
#: the new directory. A caller words its reply from this, because "restarts at the
#: next idle point" and "stops now and restarts where I asked when you next use
#: it" are different promises to a model that then has to plan around them.
CWD_MOVE_HANDOFF = "handoff"


def move_host_refusal(session_id: str, root: Path) -> str:
    """The reason this process's runtime could never act on a cwd move, or ``""``.

    ASKED BEFORE A REQUEST IS RECORDED, and it does NOT wake the consumer:
    :func:`notify_move_queued` starts the watcher as part of its job, which is
    wrong for a call that may still be refused (the watcher would find no intent
    and exit, then be re-armed by the real notification anyway). The two answer
    from the same predicate, so they cannot disagree about the host.

    Returns the same reason ``notify_move_queued`` would — today only
    ``host_cannot_restart`` — and ``""`` when no runtime here hosts the session,
    which is a normal answer: the durable marker is then exactly what a later open
    consumes.
    """
    if not session_id:
        return ""
    wanted = os.path.realpath(str(root))
    for hosted_id, server in list(_HOSTED_RUNTIMES.items()):
        if hosted_id != session_id or server._closed.is_set():
            continue
        if os.path.realpath(str(getattr(server, "_config_root", "") or "")) != wanted:
            continue
        return server._cwd_move_predicted_hold()
    return ""


def notify_move_queued(session_id: str, root: Path) -> str:
    """Wake this process's runtime for ``session_id``, and say what it will do.

    Returns ``""`` when no runtime here was told, :data:`CWD_MOVE_READY` when the
    woken runtime can carry the move out at its next idle point with a viewer
    following, :data:`CWD_MOVE_HANDOFF` when it will do it by handoff (nobody can
    follow, so the session stops and the next engage starts in the destination),
    and otherwise the reason it can NEVER act (``host_cannot_restart``), which the
    tool turns into a refusal rather than a promise.

    The caller words its reply from this answer: "at the next idle point" was once
    printed whenever a runtime merely EXISTED, so a host that could never act told
    the model a restart was coming that never came (UX round 2, U9; agent review
    round 2, m-b).

    ``""`` IS A NORMAL ANSWER, not an error: a tool call can run in a process that
    hosts no runtime for its session (a plain ``exec`` worker, an embedder driving
    tools off the runtime), and there the durable marker is still exactly what a
    later boot consumes.

    ``root`` is compared REALPATH-ED against each hosted runtime's config root: a
    tool in one config tree must never wake a runtime in another, which is how an
    isolated test or a second store would otherwise cross-talk.
    """
    if not session_id:
        return ""
    wanted = os.path.realpath(str(root))
    for hosted_id, server in list(_HOSTED_RUNTIMES.items()):
        if hosted_id != session_id or server._closed.is_set():
            continue
        if os.path.realpath(str(getattr(server, "_config_root", "") or "")) != wanted:
            continue
        server._ensure_queued_move_watcher()
        never = server._cwd_move_predicted_hold()
        if never:
            return never
        return CWD_MOVE_READY if server._cwd_move_successor_guaranteed() else CWD_MOVE_HANDOFF
    return ""


def _cwd_move_host_hold(handle: Any) -> str:
    """The reason a host with this handle could NEVER act on a cwd move, or ``""``.

    One predicate for the watcher (``RuntimeServer._cwd_move_predicted_hold``)
    and for the boot pass below, so the two cannot disagree about which hold a
    request is under — a disagreement would announce the same request twice,
    once per reason.
    """
    if not callable(getattr(handle, "may_refresh", None)) or not callable(
        getattr(handle, "begin_retire", None)
    ):
        return "host_cannot_restart"
    return ""


async def _call_inline(call: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """The session-loop "hop" of a caller that is ALREADY on the session's loop."""
    return await _maybe_await(call(*args, **kwargs))


async def _announce_cwd_move_on(
    handle: Any,
    text: str,
    raw: str,
    *,
    hop_fallback: Callable[..., Awaitable[Any]],
) -> bool:
    """Paint ``text`` and journal it on ``handle``'s session; say if the journal LANDED."""
    # Paint ``text`` and journal it on ``handle``'s session; say if the journal LANDED.
    # THE SAME PAIR ``note_update_failed`` uses, for the same reason: a hold
    # nobody hears about is the silent failure the hold exists to prevent.
    # ``queue_notice`` paints on every attached viewer (after the running
    # turn's answer when one is running), and ``journal_incident`` lands in the
    # live context — parked to the next boundary mid-turn — and the transcript,
    # so the next open replays it when nobody was watching.
    # BOTH RUN ON THE LOOP THAT OWNS THE SESSION, never on a runtime's own
    # thread: ``journal_incident`` takes the transcript's lock, which is bound
    # to the session's loop, and taking it from the registrant thread failed
    # the session's OWN turn persistence ("bound to a different event loop",
    # QA round 3, Q5 — intermittent, 1/5 runs on an embedded ``OperatorApp``).
    # A handle that offers ``call_on_session`` is asked to run the call there:
    # ``TuiSessionHandle`` (whose loop is the app's and which publishes no
    # ``session_loop``, so the ordinary hop would run it INLINE here) and
    # ``ServingSessionHandle`` (which hops to its published loop, or runs inline
    # for a caller already on it). Any other handle — a reduced host — goes
    # through ``hop_fallback``: the runtime's ordinary hop, or
    # :func:`_call_inline` for a boot that is on the session's loop already.
    # THE ANSWER IS THE JOURNAL'S, not the paint's: the journal is the copy the
    # MODEL reads, and the caller's "already announced" memo may only be written
    # for a notice that exists (agent review round 1, MAJOR-1). Landed means the
    # session had the method, the call did not raise, and it did not answer
    # ``False`` — ``Session.journal_incident`` answers ``False`` for a disposed
    # session or a failed transcript write; a host whose journal returns nothing
    # is taken at its word. Never raises.
    hop = getattr(handle, "call_on_session", None)

    async def on_session(name: str, *args: Any, **kwargs: Any) -> bool:
        if callable(hop):
            reached = False

            def call(session: Any) -> Any:
                nonlocal reached
                method = getattr(session, name, None)
                if not callable(method):
                    return None
                reached = True
                return method(*args, **kwargs)

            result = await cast(Callable[[Callable[[Any], Any]], Awaitable[Any]], hop)(call)
            return reached and result is not False
        method = getattr(getattr(handle, "_session", None), name, None)
        if not callable(method):
            return False
        return await hop_fallback(method, *args, **kwargs) is not False

    try:
        await on_session("queue_notice", text, "warning")
    except Exception:  # noqa: BLE001 -- a notice never breaks the runtime
        logger.debug("queued move: could not paint the notice", exc_info=True)
    try:
        return await on_session("journal_incident", raw, rendered=f"[session incident] {text}")
    except Exception:  # noqa: BLE001 -- the caller's log line is the record
        logger.debug("queued move: could not journal the notice", exc_info=True)
        return False


async def _record_cwd_move_hold(
    handle: Any,
    root: Path,
    session_id: str,
    intent: Any,
    reason: str,
    *,
    hop_fallback: Callable[..., Awaitable[Any]],
) -> bool:
    """Announce one hold, then record it on the marker — in that order."""
    # Announce one hold, then record it on the marker — in that order.
    # JOURNAL FIRST, MARKER SECOND, and the order is the fix rather than a
    # preference: the marker's ``blocked_reason`` is the "already announced" memo
    # every later tick and every later boot trusts. Written first (as it was), a
    # journal that then failed left a marker claiming a notice nobody ever
    # received, and that memo silenced the hold for good (agent review round 1,
    # MAJOR-1). The cost of this order is the opposite failure — a notice whose
    # marker write then fails is repeated by the next process — and a repeated
    # true sentence is the cheaper of the two.
    # The marker write names ``intent``'s request, so a request that replaced it
    # while the journal was awaited is not marked with a reason it was never
    # announced under (``cwd_move.mark_blocked``).
    from local_operator.session import cwd_move
    from local_operator.tools.builtin import sessions_move_hold_sentence

    landed = await _announce_cwd_move_on(
        handle,
        sessions_move_hold_sentence(reason, intent.destination_cwd),
        f"cwd move held ({reason}): {intent.destination_cwd}",
        hop_fallback=hop_fallback,
    )
    logger.warning(
        "queued move: holding session %s in %s; moving to %s is blocked (%s)%s",
        session_id,
        intent.source_cwd or "?",
        intent.destination_cwd,
        reason,
        "" if landed else " -- the notice could not be journalled, so it is not recorded",
    )
    if not landed:
        return False
    cwd_move.mark_blocked(root, session_id, reason, request_id=intent.request_id)
    return True


async def hold_unreachable_cwd_move_at_boot(handle: Any, session_id: str) -> bool:
    """Tell a session its move did not happen BEFORE it is given its first turn.

    THE CALLER IS ON THE SESSION'S LOOP, HOLDS A BUILT SESSION, AND HAS NOT YET
    ADMITTED ANY WORK: ``process.amain`` calls this before its inbox drain (the
    first thing in a runtime child that can open a turn — a cold peer message
    is delivered there, before ``RuntimeServer`` even exists) and
    ``exec_control.start_exec_control`` before the surface starts, which is
    before the run's prompt. That position is the whole guarantee: the journal
    row is appended to the live context by an awaited call that has returned
    before the first turn can be built, so the first provider request carries
    it. No timing is involved.

    WHY NOT THE WATCHER, which reaches the same verdict on its own: it reaches
    it at its first IDLE tick, as a task on another loop, and nothing ordered
    that before the turn that woke the session. ``cwd_move.spawn_cwd_for_session``
    withdraws a ``handoff`` whose destination is gone and starts the session
    where it was, so the transcript's last word on location was the tool's
    "the next start is in the new directory" — and the model took its first
    step (a real ``bash`` call, measured on both the peer-wake and the
    ``exec --resume`` route) in the OLD tree before the notice reached it
    (agent review round 1, MAJOR-1). On the build before the withdrawal such a
    session could not start at all; the notice arriving first is what makes
    starting it sound.

    THE SAME DECISION THE WATCHER MAKES, pulled forward rather than duplicated
    in spirit: a ``queued`` request (the withdrawn handoff, or an orphan that
    was never published toward a missing directory) on a host that could act on
    it, whose destination fails ``resolve_destination``, not already recorded
    under this reason. The marker write is the memo the watcher reads, so its
    first tick finds the hold recorded and says nothing — still one notice per
    request, across this boot and every later one. A journal that did not land
    leaves the marker unmarked and the watcher's own attempt to follow.

    Never raises: evidence must not block a boot. Returns whether the hold was
    announced and recorded here.
    """
    reason = "destination_unavailable"
    try:
        from pathlib import Path

        from local_operator.session import cwd_move

        if not session_id:
            return False
        root = Path(config_dir())
        intent = cwd_move.read_move_intent(root, session_id)
        if intent is None or intent.stage != cwd_move.STAGE_QUEUED:
            return False
        if intent.blocked_reason == reason or _cwd_move_host_hold(handle):
            return False
        try:
            cwd_move.resolve_destination(
                intent.destination_cwd, effective_cwd=intent.destination_cwd
            )
        except cwd_move.CwdMoveRefused:
            pass
        else:
            return False
        return await _record_cwd_move_hold(
            handle, root, session_id, intent, reason, hop_fallback=_call_inline
        )
    except Exception:  # noqa: BLE001 -- the watcher still announces it; never a boot gate
        logger.warning("queued move: boot hold announcement skipped", exc_info=True)
        return False


def _running_loop() -> asyncio.AbstractEventLoop | None:
    """The loop this thread is running, or ``None`` on a plain thread."""
    # The loop this thread is running, or ``None`` on a plain thread.
    # The single spelling of "which loop am I on" for the two places on
    # ``RuntimeServer`` that must answer it — ``_on_runtime_loop`` (is the caller
    # THIS runtime's owner?) and ``_handle_call_on_session_loop`` (is the caller
    # already on the SESSION's?). A bare ``get_running_loop()`` in either would
    # raise on a plain thread, and both have legitimate plain-thread callers:
    # ``announce_stop`` documents one, and any synchronous wrapper around a
    # handle call is another.
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


async def _maybe_await(result: Any) -> Any:
    """``result``, awaited first if it is awaitable."""
    # ``result``, awaited first if it is awaitable.
    # A handle method may be a plain ``def`` returning a value (``subscribe``
    # hands back an unsubscribe closure) or an ``async def`` (``subscribe_frontend``
    # hands back a subscription). The code that HOPS a call has to preserve
    # whichever shape it was given, and it must not impose one on the other: a
    # hop that returned a coroutine object to be awaited by the caller would run
    # the body on the wrong loop, and a hop that insisted on an awaitable would
    # break the synchronous half of the same protocol.
    if inspect.isawaitable(result):
        return await result
    return result


#: Every control op that can reach an authority-INCREASING sink (issue #1310).
#:
#: The set itself lives in ``harness/approval.py`` beside the class predicate,
#: because the CONSOLE reads it too (it presents the capability on exactly these
#: frames) and a set that drifted between the two ends would leave a route the
#: client believes it authorised and the server believes is ordinary. What is
#: asserted here is the correspondence with THIS module's dispatch: every op
#: whose dispatch reaches ``SessionHandle.slash`` / ``slash_images`` /
#: ``run_slash_authoritative`` / ``approval_answer`` — the only ways to
#: ``_approvals_slash``, ``_set_approve_all`` or a card approval — must appear in
#: the set, and ``test_approval_authority_seam.py`` re-derives that group from
#: this file's source so a route added in a new op fails the suite instead of
#: shipping an unguarded way to loosen a running gate.
_AUTHORITY_OPS = AUTHORITY_OPS

#: How long a minted challenge stays usable. Short on purpose (revision 2, §2.3
#: spells 30 s): the window between a surface asking for a challenge and signing
#: it is one human gesture, and a long window is a long time for a captured
#: challenge to be spent by somebody else. Expiry is checked at USE, not at mint,
#: so a challenge that outlives a slow prompt is refused rather than silently
#: honoured — the surface asks again, which costs one more prompt only in the
#: case where the first one took half a minute.
_CHALLENGE_TTL_S = 30.0

#: How many challenges one connection may hold. Bounded because minting is an
#: ordinary op and therefore unauthenticated beyond the record key: without a
#: cap, a same-uid child could mint challenges in a loop and grow this runtime's
#: memory without limit. Eight is far more than a real surface needs (it asks for
#: one per action, signs it, and consumes it).
_MAX_CHALLENGES_PER_CONN = 8

#: Bound on unspent challenges for the WHOLE runtime, not per connection.
#:
#: The per-connection cap alone is not a bound on a subject that can dial freely:
#: the session record's ``control_key`` — which is what the very predicate this op
#: exists for refuses to accept as authority — is readable by the subject, so it
#: can open as many connections as it likes and hold the per-connection maximum on
#: each (agent review round 6, R6-4). The design already accepts denial rather than
#: escalation from that subject, so this is not an escalation either; it is the
#: difference between a bounded and an unbounded one. Set well above any real
#: surface's need — one human gesture is one challenge — and expired entries are
#: pruned before it is consulted, so an idle runtime never refuses a real caller.
_MAX_LIVE_CHALLENGES = 64

#: How long a runtime may keep trusting the revocation list it read at first need.
#:
#: THE SAME OBJECT THE PRODUCT QUOTES, not a second literal that happens to agree
#: (agent review round 7, M-2). ``trust.ANCHOR_REFRESH_S`` is what the design doc
#: and `lop operator devices --revoke`'s receipt state to an operator, so a runtime
#: enforcing its own copy could tell someone a window it does not honour — a
#: security claim outrunning the code, which is the class this round exists to
#: remove. Bound here as a module attribute as well, because a test shrinks the
#: window to zero by patching ONE name and this is the name the cache is built from.
_ANCHOR_REFRESH_S = ANCHOR_REFRESH_S

#: How long a verified device certificate is remembered. The certificate is
#: checked lazily and per certificate string; a TTL rather than a permanent cache
#: because the anchor's revocation list can change under a long-running session.
#:
#: IT DOES NOT BOUND A REFUSAL. Everything the anchor decides in the ADMITTING
#: direction — a phone the human has just confirmed — has to become visible inside
#: ``ANCHOR_REFRESH_S``, so a cached ``point=None`` expires with that window rather
#: than with this one (``_device_cert_point``); otherwise the confirmation copy tells
#: a human to do something the runtime then ignores for five minutes (agent review
#: round 1, m2).
_DEVICE_CERT_TTL_S = 300.0

#: Bound on the device-certificate cache. Keyed by an attacker-chosen string, so
#: an uncapped map is a memory leak with an on-demand trigger; clearing wholesale
#: on overflow is enough, because the entries are pure recomputable answers.
_MAX_CACHED_DEVICE_CERTS = 32


def _settings_request_kw(fn: Any, frame: dict[str, Any]) -> dict[str, Any]:
    """``{"request_id": ...}`` for a handle method that publishes switch outcomes.

    Empty unless the frame carries a non-blank string ``request_id`` AND the
    handle accepts the keyword (``_accepts_kw``): a TUI host, an older owner or
    a test double keeps the exact call it always received, which is what keeps
    the no-``request_id`` path byte-for-byte unchanged.
    """
    # THE DISPATCH MARK of a deferred switch body. Every switch arm evaluates
    # this helper as the LAST argument of the handle call, with nothing awaited
    # between it and the call, so once it runs the body goes on synchronously
    # into the handle until its first suspension — and for the serving handle
    # that suspension is AFTER ``run_coroutine_threadsafe`` has queued the
    # session-loop hop. The ack waiter wakes only when this task yields, so
    # the hop is already queued by the time ``queued`` is written. A non-
    # deferred call has no gate and is untouched.
    gate = _DEFERRED_REPLY.get()
    if gate is not None and gate.dispatched is not None:
        gate.dispatched.set()
    request_id = frame.get("request_id")
    if not isinstance(request_id, str) or not request_id.strip():
        return {}
    if not _accepts_kw(fn, "request_id"):
        return {}
    return {"request_id": request_id}


def _switch_reports_outcome(handle: Any, frame: dict[str, Any]) -> bool:
    """Whether the handle method this switch frame reaches publishes its outcome."""
    # Whether the handle method this switch frame reaches publishes its outcome.
    # WHY (PR #3697 review R1-M2, TUI-hosted owners). A ``defer_ok`` switch is
    # acked ``queued`` BEFORE its body runs, so the only place its refusal can
    # reach the requester is the ``settings_result(s)`` the body publishes for its
    # ``request_id``. A handle whose switch methods do not take ``request_id``
    # (the TUI host, ``mobile.tui_handle.TuiSessionHandle``, which applies a
    # switch through the app's slash commands and so cannot tell a refusal from
    # a landing; an older owner; a test double) would publish nothing, and the
    # early ack would read as a silent success. Such a switch keeps the historic
    # synchronous reply instead — slower while the owner is busy, never false.
    # Mirrors the method choice in ``_on_request``'s ``set_model``/``set_effort``/
    # ``slash_result`` arms; probed with the same ``_accepts_kw`` that decides
    # whether ``request_id`` is passed, so "acked queued" and "will publish" can
    # never disagree.
    # Independent ``if`` arms, NOT an ``elif`` chain: an ``elif`` is nested in the
    # previous arm's ``orelse``, so the authority-seam pin
    # (``test_the_authority_op_set_matches_the_dispatch_source``), which walks
    # each ``if op == ...`` body, would credit ``set_model``/``set_effort`` with
    # the ``slash_result`` arm's ``run_slash_authoritative`` probe. Kept flat so
    # each op is attributed only what its own arm touches: a switch never reaches
    # the slash sink, and this function only probes, never calls.
    op = frame.get("op")
    target: Any = None
    if op == "set_model":
        if frame.get("offered_only") is True or frame.get("effort"):
            target = getattr(handle, "set_model_effort", None) or getattr(handle, "set_model", None)
        else:
            target = getattr(handle, "set_model", None)
    if op == "set_effort":
        target = getattr(handle, "set_effort", None)
    if op == "slash_result":
        target = getattr(handle, "run_slash_authoritative", None)
    return callable(target) and _accepts_kw(target, "request_id")


def _accepts_kw(fn: Any, name: str) -> bool:
    """Whether ``fn`` takes the keyword ``name``."""
    # Whether ``fn`` takes the keyword ``name``.
    # Cached because it is asked on every routed slash command and
    # ``inspect.signature`` is not cheap. Keyed by the underlying function so
    # bound methods of the same class share one answer. A handle whose signature
    # cannot be read (a C callable, an exotic mock) is treated as not accepting
    # it: the caller then uses the narrow call, which every implementation has
    # always supported.
    # Generalised from a ``locality``-only probe when ``slash_consumers`` became
    # the second optional keyword on the same call. A handle is an INJECTED
    # collaborator — the TUI's, the runtime's, and several test doubles all
    # implement ``run_slash_authoritative`` — so each new keyword must stay
    # optional in the protocol rather than force a lockstep change across every
    # implementation. Two independent probes rather than one combined answer:
    # a handle may well accept one keyword and not the other.
    target = getattr(fn, "__func__", fn)
    by_name = _KEYWORD_SUPPORT.get(target)
    if by_name is not None:
        cached = by_name.get(name)
        if cached is not None:
            return cached
    else:
        by_name = {}
        _KEYWORD_SUPPORT[target] = by_name
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        answer = False
    else:
        answer = name in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    by_name[name] = answer
    return answer


#: Memo for ``_accepts_kw``, keyword name → answer per function. Keyed weakly
#: so a handle class that goes away (a per-test double) does not pin its
#: function objects in memory.
_KEYWORD_SUPPORT: "weakref.WeakKeyDictionary[Any, dict[str, bool]]" = weakref.WeakKeyDictionary()


async def _answer_attachment_kwargs(
    op: str,
    method: Any,
    wire_images: Any,
    answers: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Decode an ``ask_respond`` frame's ``images`` into ``{"attachments": ...}``."""
    # Decode an ``ask_respond`` frame's ``images`` into ``{"attachments": ...}``.
    # Every refusal here is a ``ValueError`` -- the dispatch turns it into an
    # ``error`` frame and the viewer shows the sentence on the answer card -- and
    # every one leaves the ask OPEN, because it is raised before the handle is
    # called. Refused, never dropped (see the call site for why).
    # * only a first answer carries images: a revision is text-only (an answer's
    # images are immutable once sent), so ``ask_revise`` + images is refused
    # even if a sender skipped its own check;
    # * the handle must take the keyword (``_takes_ask_attachments``) -- a handle
    # that predates it would ignore the images, so this is the owner-side twin of
    # the sender's capability gate for a frame that arrived anyway;
    # * a question's images are decoded with ``image_blocks_in_thread`` (sniffed,
    # bounded, off the loop) and ALL of them must survive: ``image_blocks``
    # drops what it cannot decode, so a short result is the signal to refuse.
    if op != "ask_respond":
        raise ValueError("a revision carries text only; images cannot be changed once sent")
    if not isinstance(wire_images, list):
        raise ValueError("images must be a list of image objects")
    try:
        accepts = "attachments" in inspect.signature(method).parameters
    except (TypeError, ValueError):
        accepts = False
    if not accepts:
        raise ValueError(ASK_ATTACHMENTS_UNSUPPORTED)
    by_question: dict[str, list[dict[str, str]]] = {}
    for image in wire_images:
        if not isinstance(image, dict):
            raise ValueError("images must be a list of image objects")
        question_id = image.get("question_id")
        if not isinstance(question_id, str) or question_id not in answers:
            raise ValueError("every image must name a question the answers body answers")
        by_question.setdefault(question_id, []).append(
            {
                "data_b64": str(image.get("data_b64") or ""),
                "mime_type": str(image.get("mime_type") or ""),
            }
        )
    attachments: dict[str, list[Any]] = {}
    for question_id, group in by_question.items():
        blocks = await image_blocks_in_thread(group)
        if len(blocks) != len(group):
            raise ValueError(
                f"an image attached to question {question_id!r} could not be read, so the "
                "answer was not recorded; re-attach it or send the answer as text"
            )
        attachments[question_id] = list(blocks)
    return {"attachments": attachments}


def _is_phone_relay(conn: _ClientConn) -> bool:
    """Whether this connection is this machine's phone relay, and nothing else."""
    # Whether this connection is this machine's phone relay, and nothing else.
    # The phone relay is the one non-local hop whose far end can be PROVED per answer
    # (a device signature), so the proof path must not open for any other relayed
    # connection. Auth-time facts only: ``origin`` is in no version of the mesh relay's
    # forwarded allowlist (``network/dial.AUTH_FIELDS``), so a peer cannot present it,
    # and a mesh dial names its ``peer``. This says where a frame came from, never that
    # it is genuine: any local process can dial this way, and none can sign.
    return (
        conn.kind == "daemon"
        and conn.locality == "remote"
        and conn.origin == "mobile"
        and not conn.peer
        and not conn.mesh_verified
    )


def _takes_auto_steer(handle: Any) -> bool:
    """Whether ``handle.prompt`` accepts ``auto_steer`` for 1-RTT busy steer routing."""
    method = getattr(handle, "prompt", None)
    if method is None:
        return False
    try:
        return "auto_steer" in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def _takes_document_files(handle: Any) -> bool:
    """Whether ``handle``'s ``prompt`` AND ``steer`` take the ``files`` keyword.

    Same literal-parameter rule as :func:`_takes_input_mode` and for the same
    reason: ``**kwargs`` would count as accepting while the dispatch only
    passes a keyword the literal name is present for, so advertising on it
    would promise carriage the dispatch drops.
    """
    for name in ("prompt", "steer"):
        method = getattr(handle, name, None)
        if method is None:
            return False
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            return False
        if "files" not in parameters:
            return False
    return True


def _takes_input_mode(handle: Any) -> bool:
    """Whether ``handle``'s ``prompt`` AND ``steer`` take BOTH carriage keywords."""
    # Whether ``handle``'s ``prompt`` AND ``steer`` take BOTH carriage keywords.
    # The answer must match what the DISPATCH will DO, because the string it
    # gates makes a claim about the row: the dispatch passes each keyword only
    # when the literal parameter name is present
    # (``inspect.signature(h.prompt).parameters`` in ``_dispatch``), so a
    # ``**kwargs``-only method would silently DROP the metadata and must not be
    # advertised. Deliberately not ``_accepts_kw`` for exactly that reason:
    # VAR_KEYWORD counts as accepting there, which is right for its
    # slash-keyword callers and wrong for this claim. BOTH NAMES ARE PROBED, on
    # both ops, because the token advertises the whole carriage: a handle that
    # took ``input_mode`` but silently dropped ``input_path`` would advertise a
    # capability it cannot honour — the silent loss the token exists to prevent
    # (review round 1, M1). An unreadable or missing method answers no, which is
    # the conservative side.
    for name in ("prompt", "steer"):
        method = getattr(handle, name, None)
        if method is None:
            return False
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            return False
        if "input_mode" not in parameters or "input_path" not in parameters:
            return False
    return True


def _takes_delivery(handle: Any) -> bool:
    """Whether ``handle``'s ``prompt`` AND ``steer`` take the ``delivery`` keyword."""
    # Whether ``handle``'s ``prompt`` AND ``steer`` take the ``delivery`` keyword.
    # Same literal-parameter rule as :func:`_takes_input_mode` and for the same
    # reason: the dispatch passes the keyword only when the literal parameter
    # name is present, so a ``**kwargs``-only method would silently DROP the
    # mode and must not be advertised. BOTH OPS ARE PROBED because the prompt
    # arm is the busy-session fallback that steers under the same command id:
    # a handle that took ``delivery`` on ``steer`` alone would advertise a
    # ``prompt`` that hands the mode to a fallback which ignores it. An
    # unreadable or missing method answers no, the conservative side.
    for name in ("prompt", "steer"):
        method = getattr(handle, name, None)
        if method is None:
            return False
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            return False
        if "delivery" not in parameters:
            return False
    return True


def _takes_ask_attachments(handle: Any) -> bool:
    """Whether ``handle``'s ``ask_respond`` takes the ``attachments`` keyword."""
    # Whether ``handle``'s ``ask_respond`` takes the ``attachments`` keyword.
    # Gates the ``ask-attachments-v1`` capability on what the DISPATCH will DO, for
    # ``_takes_input_mode``'s reason: the dispatch passes the keyword only when the
    # literal parameter name is present, so a ``**kwargs``-only method would
    # swallow the images and must not be advertised. Here the stakes are higher
    # than for the carriage metadata -- a handle that advertised the string and
    # dropped the pictures would record the text of a TERMINAL answer and lose the
    # attachments with nothing to say so. An unreadable or missing method answers
    # no, the conservative side.
    method = getattr(handle, "ask_respond", None)
    if method is None:
        return False
    try:
        return "attachments" in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def receives_message_id(target: Any) -> bool:
    """Whether ``target``'s ``receive_peer_message`` takes a ``message_id``.

    ONE helper for every site that must agree on this question, which is more
    than one object: the dispatch asks it of the HANDLE (it only passes the
    keyword when the literal parameter is present) and the record's capability
    advertisement asks it of the same handle (it claims the receiver can name
    its row with that id and dedupe a re-send), while BOTH hosts ask it of the
    SESSION OBJECT their handle wraps before handing the keyword on. That last
    site is why the name no longer says ``handle``: the handle's signature is
    what the wire sees, and a handle can outlive a session object that predates
    the carriage (a reduced double, a session built by an older build), where
    passing the keyword blind raised a ``TypeError`` INSIDE the hop callback —
    which surfaced as an empty card list rather than as an error (QA round 1,
    Q2). It takes the OBJECT, not the bound method, so every caller spells the
    same question. A ``**kwargs``-only method answers no here for
    ``_takes_input_mode``'s reason -- VAR_KEYWORD would silently swallow the
    id, and a sender that believed the capability would duplicate its retry.

    A target with no ``receive_peer_message`` at all answers no; the dispatch
    refuses that session with its own sentence before this matters.
    """
    method = getattr(target, "receive_peer_message", None)
    if method is None:
        return False
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "message_id" in parameters


def receives_custom_type(target: Any) -> bool:
    """Whether ``target``'s ``receive_peer_message`` takes a ``custom_type``.

    The ``receives_message_id`` discipline, one field over: the dispatch asks
    the HANDLE and both hosts ask the SESSION OBJECT their handle wraps before
    handing the keyword on, so a reduced double or an older build never sees a
    keyword its literal signature would refuse. VAR_KEYWORD answers NO for the
    same reason as above (swallowing the type would silently stamp the default
    and lose the provenance this carriage exists for); no method at all also
    answers NO — the dispatch refuses that session with its own sentence.
    """
    method = getattr(target, "receive_peer_message", None)
    if method is None:
        return False
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "custom_type" in parameters


def receives_bridge_meta(target: Any) -> bool:
    """Whether ``target``'s ``receive_peer_message`` takes ``bridge_meta``.

    The ``receives_custom_type`` discipline, one field over (H5 F3): the
    dispatch asks the HANDLE, and both hosts ask the SESSION OBJECT their
    handle wraps, before handing the keyword on — so a reduced double or an
    older build never sees a keyword its literal signature would refuse.
    VAR_KEYWORD answers NO for the same reason; no method at all also
    answers NO.
    """

    method = getattr(target, "receive_peer_message", None)
    if method is None:
        return False
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return "bridge_meta" in parameters


#: The receipt half of the operator→subagent family (docs/SUBAGENT_COMPOSER.md
#: §3.3); ``child_status`` is its payload op and rides ``_PAYLOAD_OPS``.
_CHILD_RECEIPT_OPS: frozenset[str] = frozenset(
    {"child_input", "child_set_model", "child_recall", "child_pause"}
)


def _child_ack(outcome: Any) -> Any:
    """Fold a child op's dict answer into an :class:`AckDetail`.

    The handle answers ``{detail, job_id, outcome, ...}``; the ack frame needs
    ``detail`` as its sentence and the rest as additive frame fields (the
    contract's ``job_id``/``outcome``/``resumed_from``). A bare string passes
    through unchanged.
    """
    if not isinstance(outcome, dict):
        return outcome
    rest = {key: value for key, value in outcome.items() if key != "detail"}
    return AckDetail(detail=str(outcome.get("detail", "") or ""), attention={}, fields=rest)


def _operator_actor_for(authority: "_ConnectionAuthority") -> str:
    """The ``by=`` token a composer-issued stop/pause stamps on the record.

    ``operator-<surface>`` so the record and the stop receipt name WHICH
    surface pressed Stop (``tools/builtin._ACTOR_LABELS`` renders the family
    as "you"); a connection with no origin reads plain ``operator``.
    """
    return _operator_actor_for_surface(getattr(authority, "input_surface", "") or "")


def _operator_actor_for_surface(surface: str) -> str:
    """:func:`_operator_actor_for` from the resolved input surface alone."""
    return f"operator-{surface}" if surface and surface != "unknown" else "operator"


def _ack_frame_parts(outcome: Any) -> tuple[str, dict[str, Any]]:
    """The ``(detail, extra)`` an op's answer contributes to its ack frame."""
    # The ``(detail, extra)`` an op's answer contributes to its ack frame.
    # ``AckDetail`` is the wrapper for state the caller must verify; a bare
    # ``str`` means "no extra state". The third shape is the one worth naming: the
    # session's own ``PeerReceiveDetail`` is ALREADY a ``str`` subclass carrying
    # ``.delivery``, so a handle that returns it instead of wrapping it in
    # ``AckDetail`` looks correct at every call site and used to lose the carriage
    # SILENTLY -- the frame went out without ``delivery`` and the sender then
    # classified a duplicate as an ordinary delivery (measured in QA round 1,
    # observation 2). The wrong thing was one keystroke from the right one, so the
    # frame reads the ATTRIBUTE rather than the type.
    if isinstance(outcome, AckDetail):
        return outcome.detail, {"attention": outcome.attention, **outcome.fields}
    if isinstance(outcome, StampedReceipt):
        # F2: an ask answer's ack names the label the runtime STAMPED, so the
        # caller reports what was recorded rather than inferring it from its cap.
        parts: dict[str, Any] = {"surface": outcome.surface}
        if outcome.answer_proof is not None:
            parts["answer_proof"] = outcome.answer_proof
        return str(outcome), parts
    delivery = getattr(outcome, "delivery", None)
    if isinstance(delivery, dict):
        return str(outcome), {"delivery": delivery}
    return outcome, {}


@dataclass(frozen=True)
class _ConnectionAuthority:
    """The two connection FACTS a dispatch may need, without the connection.

    ``RuntimeServer._dispatch`` deliberately has no ``conn``: it must not be able
    to read or write per-connection state, which is why every per-connection op
    (``event_mute``, ``watch_job``, ``operator_challenge``) is handled by the
    reader loop that owns the socket instead. Some ops do need a connection's
    AUTHORITY, though — the resolved capabilities and the caller's locality decide
    whether a verb may run at all — so those two facts travel as VALUES, and a
    dispatch can weigh a verb while remaining unable to touch a writer, a registry
    entry or a mute flag.

    They travel TOGETHER on purpose. Forwarding the locality and dropping the
    capabilities is precisely how round 1's V2 survived its first fix: the
    ``slash`` op reached the owner's dispatcher with no connection facts at all,
    so a ``drive`` member's ``/archive`` was weighed as a local request and ran.
    """

    locality: ClientLocality = "local"
    capabilities: frozenset[str] = frozenset()
    #: ``{"device_id", "name"}`` of the device a RELAYED connection speaks for,
    #: from the auth frame the owner's own relay wrote off its authenticated link
    #: (``relay._peer_block``) — empty for a local dial. ``peer_message`` stamps it
    #: onto the card (``_stamp_peer_sender``) so the receiver knows which device
    #: wrote and can answer with ``send peer=``.
    peer: Mapping[str, Any] = field(default_factory=dict)
    #: Whether THIS frame proved the operator capability for THIS connection
    #: (``request_proof_ok``). Computed by the reader that holds the connection
    #: (``_dispatch_with_authority``), only for :data:`OPERATOR_PROOF_OPS` (the
    #: ask answers and the operator's own chat ``prompt``/``steer``), and read
    #: only to stamp a surface label. ``False`` by default, so a direct
    #: ``_dispatch`` with no connection records a non-consent label.
    operator_proved: bool = False
    #: The connection's server-decided surface (``desktop``/``terminal``) and
    #: kind (``attach``/``daemon``): what a PROVED answer is labelled with, and
    #: how an unproven one is told apart (``asks/surfaces.stamp_answer_surface``).
    surface: str = ""
    kind: str = ""
    #: G6 (mesh-origin-stamp): whether the owner's relay PROVED, on this
    #: connection, that it holds ``K_relay`` over the peer block it declared
    #: (``RuntimeServer._relay_attest_reply``). False for every connection that
    #: sent no valid ``relay_attest`` as its first post-welcome frame.
    mesh_verified: bool = False
    #: The PROVED block's ``peer_verified``: whether the relay's link to the peer
    #: device proved that device's identity in its handshake. Meaningful only with
    #: ``mesh_verified``; ``verified`` on a stamp is the AND of the two.
    peer_verified: bool = False
    #: This runtime's own mesh ``device_id`` (``identity.load().device_id``): who
    #: MINTED a stamp, so a stamp imported from another device never counts here
    #: (``origin.mesh_origin_counts``). Empty when this install has no identity.
    stamped_by: str = ""
    #: ADR 0009 origin of human input on this connection
    #: (:func:`_input_surface_for`), decided once at auth time from the
    #: connection's facts. ``""`` is no connection at all (a direct
    #: ``_dispatch``), which leaves the handle's in-process default.
    input_surface: str = ""
    #: Presentation negotiation only; never grants permission to run an op.
    inline_ui: bool = False
    #: Whether THIS ask answer carried a paired phone's valid signature over its own
    #: content (``RuntimeServer._phone_answer_proof``), and the token saying why or
    #: why not. Empty reason = not an answer from the phone relay at all, which is
    #: also what decides whether the reply reports the outcome.
    phone_signed: bool = False
    phone_reason: str = ""

    def mesh_origin(self) -> dict[str, Any] | None:
        """The G5 stamp for a row or answer this connection writes, or ``None``.

        ``None`` for a LOCAL connection: rule 2 writes no stamp there. Every
        non-local connection gets one — ``verified`` only when the relay proved
        itself AND its link proved the peer (§2 rule 3); otherwise the claimed
        identity is kept for audit with ``verified: false``. Built from these
        connection facts alone, never from a frame (rule 1).
        """
        if self.locality == "local":
            return None
        return mesh_origin.build_stamp(
            self.peer,
            self.capabilities,
            verified=self.mesh_verified and self.peer_verified,
            stamped_by=self.stamped_by,
        )


def _strip_frame_origin(frame: Mapping[str, Any]) -> dict[str, Any]:
    """``frame`` without any frame-supplied mesh origin stamp (G5 rule 1).

    A stamp is minted by THIS runtime from the connection; a copy in a frame is
    at best noise and at worst a forgery, so it is dropped before any op reads
    the frame — for every connection, local ones included.
    """
    return {key: value for key, value in frame.items() if key not in mesh_origin.FRAME_ORIGIN_KEYS}


#: The auth-frame key the mobile daemon declares on every dial that carries the
#: phone's human input (ADR 0009 "How the tag is declared"). A NEW key rather
#: than ``surface``: ``surface`` is in the mesh relay's forwarded allowlist
#: (``network/dial.AUTH_FIELDS``), so an older relay would pass a peer's
#: ``surface: "mobile"`` through, while ``origin`` is in no version of it and
#: every relay drops it by construction. Only a process on this machine that
#: holds the control key can therefore declare ``mobile``.
ORIGIN_AUTH_KEY = "origin"


def _input_surface_for(*, declared_origin: str, kind: str, locality: str, surface: str) -> str:
    """The ADR 0009 vocabulary, from auth-time connection facts only, first match wins.

    Never from an op frame. ``unknown`` is a daemon-kind LOCAL dial (``lop
    send``, ``lop stop``, the viewer client, any CLI carrier) and routes as
    non-mobile, which errs quiet.
    """
    if declared_origin == "mobile":
        return "mobile"
    if kind == "daemon" and locality == "remote":
        # A mobile daemon from before the ``origin`` tag: only it dials so.
        return "mobile"
    if kind == "attach" and (locality == "remote" or declared_origin == "ssh"):
        return "remote"
    if kind == "attach" and surface == "desktop":
        return "desktop"
    if kind == "attach":
        return "tui"
    return "unknown"


def _operator_chat_surface(authority: "_ConnectionAuthority") -> str:
    """The surface a PROVED local operator chat prompt may lend an answer.

    ``""`` unless THIS frame carried the runtime's in-memory operator
    capability on a LOCAL ``attach`` connection the server classified as
    ``desktop`` or ``tui`` (``_input_surface_for``). That is the one proof
    ``asks/surfaces.stamp_answer_surface`` accepts for a wire answer, so a
    chat message typed on the operator's own desktop/TUI connection settles
    an open ask as the operator's word exactly as a card answer would
    (``asks/surfaces.chat_answer_surface``). A relayed/remote frame, the
    phone daemon (``kind == "daemon"``), a non-attach dial and any unproved
    local dial all read ``""`` — fail-closed, and never the frame's own
    ``by``/``surface``.
    """
    if (
        authority.locality == "local"
        and authority.kind == "attach"
        and authority.operator_proved
        and authority.input_surface in ("desktop", "tui")
    ):
        return authority.input_surface
    return ""


def _bump_operator_prompt_seq(server: Any) -> int:
    """Bump the server's prompt sequence for EVERY prompt/steer frame, any origin.

    A pending late-attestation upgrade belongs to the latest operator message
    only (agent review round 1, R1-2b). A newer prompt or steer — local,
    attested or not, and ALSO a remote/relayed/phone-daemon one — makes the
    older message no longer the newest, so the sequence advances here and
    ``_on_operator_message_attested`` refuses to upgrade a prompt whose
    sequence is no longer current.
    """
    seq = int(getattr(server, "_operator_chat_seq", 0)) + 1
    server._operator_chat_seq = seq
    return seq


def _remember_operator_prompt(server: Any, command_id: str, text: str, seq: int) -> None:
    """Remember the latest prompt a LOCAL attach frame carried (for a late attestation).

    PROMPT-BEFORE-ATTESTATION ORDER: the desktop app forwards the message first
    and attests asynchronously. The single latest local prompt carries all
    ``RuntimeServer._on_operator_message_attested`` needs: the ``command_id``
    (the renderer's ``request_id``), the text's sha256 digest, the text, a
    monotonic arrival time (the attestation TTL), the WALL-CLOCK arrival time
    in epoch ms (R1-2a: the ``created_at <= at_ms`` guard must see when the
    person actually typed, never the later attestation's time) and the prompt
    sequence number (R1-2b: a newer prompt/steer of ANY origin invalidates it).
    """
    from local_operator.asks import app_attest

    server._operator_chat_prompt = (
        str(command_id),
        app_attest.message_digest(text),
        str(text),
        time.monotonic(),
        int(time.time() * 1000),
        int(seq),
    )


def _attested_operator_chat(
    server: Any, text: str, authority: "_ConnectionAuthority", command_id: str = ""
) -> tuple[str, str]:
    """``(surface, proof)`` for a SIGNED-APP attestation of this exact message.

    The second prompt-free proof, for the runtime the desktop backend did NOT
    start (incident a-6159: the desktop app's connection has no capability, so
    :func:`_operator_chat_surface` reads ``""``). The signed app's main
    process dials this runtime's attest socket and attests one renderer message
    by its ``request_id`` and the sha256 of its text (``asks/app_attest``: the
    ``operator_message_attest`` frame; the desktop route forwards that same
    ``request_id`` as the prompt frame's ``command_id``). A prompt whose
    ``command_id`` AND text match a live row earns the ``desktop`` label with
    ``proof="app-signature"`` (``asks/surfaces.APP_SIGNATURE_PROOF``).

    ORDERING (the same discipline as ``_stamp_ask_answer``'s attested
    callable): only a LOCAL ``attach`` frame whose server-classified surface is
    ``desktop``/``tui`` may CONSUME an attestation, so a relayed, phone-daemon
    or other non-attach frame can neither use one nor burn it. A frame with no
    ``command_id``, or one whose ``command_id`` or text does not match the row,
    consumes nothing.
    """
    if not (authority.locality == "local" and authority.kind == "attach"):
        return "", ""
    if authority.input_surface not in ("desktop", "tui"):
        return "", ""
    request_id = str(command_id or "")
    if not request_id:
        # No renderer request to bind the attestation to: nothing can match it.
        return "", ""
    attest = getattr(server, "_attest", None)
    if attest is None:
        return "", ""
    from local_operator.asks import app_attest
    from local_operator.asks import surfaces as _surfaces

    try:
        consumed = bool(
            attest.table.consume_message(
                attest.session_id, request_id, app_attest.message_digest(text)
            )
        )
    except Exception:  # noqa: BLE001 — a malformed row or state is unattested
        logger.debug("attest: consume_message raised", exc_info=True)
        return "", ""
    if not consumed:
        return "", ""
    return "desktop", _surfaces.APP_SIGNATURE_PROOF


def _note_operator_chat(
    handle: Any,
    text: Any,
    authority: "_ConnectionAuthority",
    server: Any = None,
    command_id: str = "",
) -> None:
    """Hand the session the proof (or its absence) for one prompt/steer frame.

    Two prompt-free proofs, both derived from THIS frame and the server's own
    state (never from anything the frame says about itself), in either arrival
    order against the signed app's attestation:

    * the in-memory operator-capability proof on a local ``desktop``/``tui``
      attach (:func:`_operator_chat_surface`) — the process that started the
      runtime;
    * a single-use signed-app attestation of THIS message
      (:func:`_attested_operator_chat`, attestation-before-prompt) — the signed
      desktop app's main process, for a runtime the desktop backend did not
      start.

    Every local attach prompt/steer with a ``command_id`` is ALSO remembered on
    the server (:func:`_remember_operator_prompt`) so an attestation arriving
    AFTER the prompt can still upgrade it
    (``RuntimeServer._on_operator_message_attested``).

    Probed like every optional handle capability: a reduced handle or a test
    double without ``note_operator_chat`` is told nothing, and the session's
    record then stays/reads unverified (fail-closed). An empty surface is
    passed for an unproved message so it CLEARS any earlier verified one: the
    newest operator message is the only one a chat answer may quote.
    """
    text_s = str(text or "")
    command = str(command_id or "")
    if server is not None:
        try:
            seq = _bump_operator_prompt_seq(server)
            if command and authority.locality == "local" and authority.kind == "attach":
                _remember_operator_prompt(server, command, text_s, seq)
            else:
                # ANY other newest prompt/steer — a remote, relayed or phone-daemon
                # message, or a local one with no request id to bind — invalidates
                # a pending late-attestation upgrade for the older prompt (R1-2b).
                server._operator_chat_prompt = None
        except Exception:  # noqa: BLE001 — never cost a prompt its turn
            logger.debug("operator chat: could not remember the prompt", exc_info=True)
    note = getattr(handle, "note_operator_chat", None)
    if not callable(note):
        return
    surface, proof = "", ""
    try:
        surface = _operator_chat_surface(authority)
        if not surface and server is not None:
            surface, proof = _attested_operator_chat(server, text_s, authority, command)
        note(text_s, surface, proof)
    except Exception:  # noqa: BLE001 — never cost a prompt its turn
        logger.debug("operator chat: could not note the surface", exc_info=True)


def _note_answer_surface(
    handle: Any, ask_id: str | None, authority: _ConnectionAuthority
) -> Callable[[], None]:
    """Tell the session which surface answered (ADR 0009 R10), when it can hear it."""
    # Tell the session which surface answered (ADR 0009 R10), when it can hear it.
    # Probed like every optional handle capability: a test double or an older
    # owner without ``note_answer_surface`` is left exactly as it was. A direct
    # ``_dispatch`` with no connection (``input_surface == ""``) notes nothing.
    # Returns the note's UNDO, which :func:`_answer_noting_surface` runs when the
    # answer is refused (review round 1, m2). The note has to land BEFORE the
    # answer: the answer op itself starts delivery (``reconcile_asks``) on the
    # session's loop, so a note made after it returns can arrive after the
    # ``ask_response`` row was drained. Undo-on-refusal keeps that ordering while
    # a refused answer no longer relabels the run.
    note = getattr(handle, "note_answer_surface", None)
    if not authority.input_surface or not callable(note):
        return _no_answer_surface_undo
    try:
        undo = note(ask_id or None, authority.input_surface)
    except Exception:  # noqa: BLE001 — routing must never cost an answer
        logger.debug("origin: could not note the answer surface", exc_info=True)
        return _no_answer_surface_undo
    # An older handle returns nothing: it cannot undo, which is the old behaviour.
    return cast(Callable[[], None], undo) if callable(undo) else _no_answer_surface_undo


_T = TypeVar("_T")


def _no_answer_surface_undo() -> None:
    return None


async def _answer_noting_surface(
    handle: Any,
    ask_id: str | None,
    authority: _ConnectionAuthority,
    answer: Awaitable[_T],
) -> _T:
    """Await an answer op with its surface noted first and retracted on refusal.

    ``answer`` is an un-started coroutine, so nothing of the answer runs before
    the note is in place. Any exception is a refusal (the handles raise
    ``ValueError`` in the queue's own words) and undoes the note before it
    propagates; the undo itself never costs the refusal its error.
    """
    from local_operator.session.inline_ui import direct_answer_decision

    decision: Future[bool] | None = Future() if not ask_id else None
    token = direct_answer_decision.set(decision)
    try:
        undo = _note_answer_surface(handle, ask_id, authority)
    finally:
        direct_answer_decision.reset(token)
    try:
        result = await answer
    except BaseException:
        try:
            undo()
        except Exception:  # noqa: BLE001 — routing must never mask the refusal
            logger.debug("origin: could not undo the answer surface", exc_info=True)
        if decision is not None:
            decision.set_result(False)
        raise
    if decision is not None:
        decision.set_result(True)
    return result


def _ask_answer_stamp(
    server: Any,
    op: str,
    frame: dict[str, Any],
    authority: _ConnectionAuthority,
    *,
    ask_id: str,
) -> str:
    """The surface for one queued-ask answer: attestation, then Part C, then cap.

    A MODULE function over ``server`` read with ``getattr``: ``_dispatch`` is
    also driven on bare namespaces by test rigs that carry only ``_handle``.
    Minted-here is asked of the HANDLE (the queue that minted the ask knows its
    own session id); a handle without the probe reads not-minted, fail-closed.
    """
    probe = getattr(getattr(server, "_handle", None), "ask_minted_here", None)
    minted = bool(probe(ask_id)) if callable(probe) else False
    attest = getattr(server, "_attest", None)
    from local_operator.asks.app_attest import OP_TO_ACT, image_digests

    act = OP_TO_ACT.get(op) if attest is not None else None

    def attested() -> bool:
        if attest is None or act is None:
            return False
        try:
            return bool(
                attest.table.consume(
                    attest.session_id,
                    ask_id,
                    act,
                    frame.get("answers") if act in ("respond", "revise") else {},
                    image_digests(frame.get("images")) if act == "respond" else [],
                    # The SAME coercion the dismiss arm forwards with (R1-m1):
                    # an injected reason is content nobody attested.
                    str(frame.get("reason") or "") if act == "dismiss" else "",
                )
            )
        except Exception:  # noqa: BLE001 — R1-m2: a malformed frame is unattested
            logger.debug("attest: consume raised for ask=%r", ask_id, exc_info=True)
            return False

    # One stamping + log seam (``_stamp_ask_answer``, incident a-48e3's
    # ``%r``-quoted line) for every wire answer, attested or not.
    return _stamp_ask_answer(authority, op=op, ask_id=ask_id, minted=minted, attested=attested)


def _stamp_peer_sender(raw: Any, authority: "_ConnectionAuthority") -> dict[str, Any]:
    """The sender dict a ``peer_message`` card carries, device stamped by the OWNER."""
    # The sender dict a ``peer_message`` card carries, device stamped by the OWNER.
    # The frame's sender is ADVISORY (a session id and name the sending side read
    # off its own registry): it is display only. The device is a different kind of
    # fact — it decides where a reply goes — so it comes from the connection, never
    # the frame. Any frame-supplied device key is dropped first, for a local dial
    # too (a local caller must not be able to dress a note up as a mesh peer's),
    # and a remote connection then gets the link's identity plus the
    # ``remote_origin`` stamp a relayed ``prompt`` already carries. ``pid`` and
    # ``cwd`` of a remote sender name things on ANOTHER machine, which nothing
    # here can act on, so they are dropped rather than shown as if local.
    sender = dict(raw) if isinstance(raw, Mapping) else {}
    sender.pop(MESH_SENDER_DEVICE_ID_KEY, None)
    sender.pop(MESH_SENDER_DEVICE_NAME_KEY, None)
    # A sender dict rides peer rows (and their spool lines), which are PEER-
    # controlled: a stamp smuggled here would sit beside the provenance the owner
    # trusts. Both spellings go, for every locality (mesh-origin-stamp M-2).
    for key in mesh_origin.FRAME_ORIGIN_KEYS:
        sender.pop(key, None)
    if authority.locality == "local":
        return sender
    sender.pop("pid", None)
    sender.pop("cwd", None)
    # Local integration-app framing is trusted only from local bridge delivery,
    # never from a remote mesh peer frame.
    sender.pop("sender_kind", None)
    sender["remote_origin"] = True
    device_id = str(authority.peer.get("device_id") or "")
    if device_id:
        sender[MESH_SENDER_DEVICE_ID_KEY] = device_id
        sender[MESH_SENDER_DEVICE_NAME_KEY] = str(authority.peer.get("name") or "")
    return sender


#: What a dispatch under no connection at all is treated as: the pre-existing
#: default of every locality gate in this module, and the reading every direct
#: call site had before the connection's own facts were passed down.
_LOCAL_AUTHORITY = _ConnectionAuthority()


def _authority_kwargs(method: Any, authority: _ConnectionAuthority) -> dict[str, Any]:
    """``locality``/``capabilities`` for a handle method that can accept them."""
    # ``locality``/``capabilities`` for a handle method that can accept them.
    # ONE helper rather than a probe at each call site, because the two views of a
    # connection's authority have to travel TOGETHER: a dispatch that forwarded
    # ``locality`` and dropped ``capabilities`` leaves the owner's own dispatch
    # unable to weigh a verb it is about to RUN. That is the exact shape of round
    # 1's V2 — the resolved set never reached the verb — and it recurred one
    # carrier over, at the un-imaged half of the ``slash`` op, where a
    # ``drive`` member's ``/archive`` was executed by the owner's own dispatcher
    # under a default ``locality="local"``.
    # Both keywords stay OPTIONAL in the protocol for the reason ``_accepts_kw``
    # documents: a handle is an injected collaborator, so a double that has not
    # been updated is called the narrow way it always was rather than forced into
    # a lockstep change.
    kwargs: dict[str, Any] = {}
    if _accepts_kw(method, "locality"):
        kwargs["locality"] = authority.locality
    if _accepts_kw(method, "capabilities"):
        kwargs["capabilities"] = authority.capabilities
    return kwargs


#: Rows one ``job_trajectory`` reply may carry. The whole retained window is
#: 500 events with no size bound per event, which is what overflows the frame
#: limit in the first place, so the viewer pages rather than asking for all of
#: it: 120 rows of ordinary tool traffic sit far inside ``_MAX_LINE_BYTES``
#: while keeping the round trips for a full window in single digits.
_TRAJECTORY_PAGE_MAX = 120


@dataclass(frozen=True)
class AckDetail:
    """An op's ack: the one-line receipt, plus state the CALLER must verify.

    Most ops answer with a sentence and a sentence is all their caller needs.
    The receipt op cannot be one of them: its caller has to know whether this
    call actually moved the read watermark, and the projection it would
    otherwise read cannot tell it. ``frontend_update`` is delivered on the
    connection's event queue while the ack is written directly, so a follower
    resolves its ack a whole writer ahead of the state that ack produced -- the
    honest receipt reads as a lost one (agent review round 1, R4). Carrying the
    state the owner computed, on the ack itself, is what makes "verify, never
    assume" possible on an attached session at all.
    """

    detail: str
    attention: dict[str, Any]
    #: Extra keys merged into the ack FRAME beside ``detail`` (design note A.2).
    #:
    #: ``attention`` is the receipt op's one state today; this is the general slot
    #: for the next caller that has to verify something the ack itself must
    #: report. It is ADDITIVE and defaulted, so every existing ``AckDetail``
    #: construction and every handle that returns a bare ``str`` keeps working
    #: byte-identically -- the peer-message rail is the first user, carrying
    #: ``{"delivery": {...}}`` for the sender's outcome classification.
    #:
    #: A handle from before this field answers with a plain string, which the
    #: dispatch treats as "no extra state" rather than as a failure: the sender's
    #: contract with such a receiver is unchanged (it commits the row before it
    #: acks), so an absent ``delivery`` object still proves delivery.
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class _PendingFrame:
    """One pre-sync FIFO slot, possibly an append run straddling the owner's cut.

    Only the latest frame owns the cumulative fields (including inline UI).
    Retain earlier text by ordinal until the winning subscription is known;
    concatenating it sooner can replay a prefix that the snapshot already owns.
    """

    frame: dict[str, Any]
    earlier: list[tuple[int, str]] = field(default_factory=list)
    earlier_bytes: int = 0

    def try_append(self, frame: dict[str, Any]) -> bool:
        data, prior = frame["data"], self.frame["data"]
        if not isinstance(data, LiveEventPayload) or not isinstance(prior, LiveEventPayload):
            return False
        key = mergeable_frame_key(frame)
        if key is None or key != mergeable_frame_key(self.frame) or data.ordinal <= prior.ordinal:
            return False
        # Same escaped-byte arithmetic as the live FIFO. A run keeps neither
        # old message shells nor entries for empty (e.g. widget-only) beats.
        delta = prior["delta"]
        size = self.earlier_bytes + len(json.dumps(delta).encode()) - 2
        if size + _frame_line_bytes(frame) > _MAX_LINE_BYTES:
            return False
        if delta:
            self.earlier.append((prior.ordinal, delta))
        self.earlier_bytes = size
        self.frame = frame
        return True

    def after(self, cut: int) -> _PendingFrame | None:
        data = self.frame["data"]
        if isinstance(data, LiveEventPayload) and data.ordinal <= cut:
            return None
        if self.earlier and self.earlier[0][0] <= cut:
            self.earlier = [(n, text) for n, text in self.earlier if n > cut]
            self.earlier_bytes = sum(len(json.dumps(text).encode()) - 2 for _, text in self.earlier)
        return self

    def materialize(self) -> dict[str, Any]:
        if not self.earlier:
            return self.frame
        data = self.frame["data"]
        delta = "".join(text for _, text in self.earlier) + data["delta"]
        return _merged_frame_head(self.frame, {**data, "delta": delta})


@dataclass
class _ClientConn:
    """One authenticated control connection in the runtime's registry.

    Multiplexing is already half-there (frames carry caller-chosen ``req``
    ids), so multi-front-end needs N concurrent connections on the ONE
    socket rather than a second protocol: the daemon plus up to
    ``ATTACH_MAX_CLIENTS`` attach terminals. ``last_seen`` is the LRU clock
    for attach eviction — stamped on every request so the least-recently-ACTIVE
    follower is the one dropped when the cap is hit.
    """

    writer: asyncio.StreamWriter
    kind: ClientKind
    #: Whether the human on the other end is at this machine. Declared in the
    #: auth frame; see ``ClientLocality``. Only ops that act on the USER's
    #: surroundings (an OAuth browser tab) read it.
    locality: ClientLocality = "local"
    #: THE RESOLVED CAPABILITY SET the dialling relay declared (§3.3), empty for
    #: every local dial and for every client built before the field. It exists so
    #: the three ``locality == "remote"`` gates can become GRANT-AWARE: a member
    #: that already holds ``prompt`` can already run a command in this session, so
    #: refusing it a credential-store write is not a boundary — it is a speed bump
    #: that teaches members to paste secrets into chat, which is the leak that gate
    #: was protecting against. ABSENT MEANS LOCAL, exactly as every other additive
    #: auth field does: nothing that reaches this socket today changes behaviour.
    capabilities: frozenset[str] = frozenset()
    #: Whether this viewer can ADOPT a directory from a ``retiring`` frame — the
    #: one fact that decides whether a queued cwd move may retire this runtime
    #: (see ``RuntimeServer._cwd_move_successor_guaranteed``).
    #:
    #: FALSE BY DEFAULT, which is the safe direction rather than an oversight: a
    #: client built before the key exists re-engages at the OLD directory, so
    #: treating silence as "can follow" is how a session ends up booting in the
    #: source forever (agent review round 1, B2). The viewer that adopts turns it
    #: on in its own auth frame, in the same step it gained the adoption code.
    cwd_adoption: bool = False
    #: Whether a ``daemon`` connection opts out of full ``projection`` repaints
    #: while ``RuntimeServer.phone_watchers == 0`` (declared in the daemon auth
    #: frame). Legacy daemons leave this ``False`` and receive every repaint.
    watch_gated_projections: bool = False
    #: Whether an ``attach`` connection suppresses subsequent ``projection``
    #: repaints after ``welcome`` (the mobile daemon already receives live
    #: projections on its ``daemon`` control connection and keeps an attach
    #: socket only for residency / ``phone_viewer`` / move retirement).
    suppress_projections: bool = False
    #: Last lightweight ``status_meta`` signature sent to this connection while
    #: full projections are watch-gated, so unchanged streaming ticks emit zero
    #: daemon frames.
    last_status_meta: tuple[Any, ...] | None = None
    #: ``{"device_id", "name"}`` of the device a relayed viewer sits at, or empty
    #: for a local one. Carried for ONE reason: a refusal a remote viewer can hit
    #: has to name the machine to act on (§4.4 — "run it on build-box" is not
    #: something this runtime could otherwise say).
    peer: dict[str, Any] = field(default_factory=dict)
    #: ADR 0009: the routing origin the auth frame's ``origin`` key declared
    #: (``ORIGIN_AUTH_KEY``), ``""`` when absent. Kept apart from ``surface``,
    #: whose consumers compare only against ``"desktop"``, so a phone connection
    #: keeps reading ``terminal`` there exactly as before.
    origin: str = ""
    #: Which host is on the other end. ``"desktop"`` is declared in the attach
    #: frame; the remaining fields are that host's presentation state, which
    #: only it reports and only it is scored on.
    surface: str = "terminal"
    desktop_visible: bool = False
    desktop_can_notify: bool = False
    desktop_seen: float = 0.0
    #: Whether a TERMINAL attach is currently DISPLAYING this session.
    #:
    #: A multiplexing TUI keeps the outgoing session's connection open when the
    #: user switches away (the outgoing source is retained for the sidebar), so
    #: "connected" stopped implying "on screen" the moment one viewer could
    #: show several sessions. Routing a parked gate on the connection alone
    #: therefore suppressed the out-of-band toast for a card painted into a
    #: viewer showing something else.
    #:
    #: DEFAULTS TRUE, which is what makes this safe to add: a client that never
    #: sends ``viewer_watch`` (every build before this field, and every
    #: non-TUI attach) keeps counting exactly as it did. Only a client that
    #: explicitly declares it switched away is discounted, so the change can
    #: never invent a silent session out of an older viewer.
    terminal_displaying: bool = True
    #: EPOCH MILLISECONDS of the newest REAL key/mouse edge the attached
    #: terminal reported through the ``activity`` op, or 0 for "never reported".
    #:
    #: A TIMESTAMP, NEVER THE EVENT. The inbox needs to know whether the
    #: operator is at the keyboard (docs/notifications/contract §6.3) — whether a
    #: banner would be raised over a card they are already reading. What was
    #: typed is none of the runtime's business, so the message carries one
    #: integer and nothing else; a keystroke's content never leaves the UI.
    tui_input_at_ms: int = 0
    #: Which action-carrying slash receipts this client renders itself (see
    #: ``SLASH_ACTION_RECEIPTS``). ``None`` means the auth frame omitted the
    #: field, i.e. a client built before it existed — the runtime then
    #: completes the action on its behalf. An EMPTY frozenset is a different
    #: fact from ``None`` only in provenance, not in effect: both mean "this
    #: type was not declared", which is the one rule the completion path
    #: applies.
    slash_consumers: frozenset[str] | None = None
    last_seen: float = field(default_factory=time.monotonic)
    # Frames on one TCP stream must stay ordered, while unrelated streams must
    # never queue behind its backpressure.
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # v4: this attach client asked for the raw AgentEvent relay in its auth
    # frame. Daemon connections never set it; a v3 attach client that omitted
    # the flag keeps projection-only behaviour.
    wants_events: bool = False
    #: An attach connection's raw event relay is MUTED: it asked (see
    #: ``EVENT_MUTE_CAPABILITY``) to stop receiving delta-grade frames until it
    #: unmutes. Per connection, not per session — the same owner serves each
    #: viewer's own interest, so a parked viewer's mute never slows the one on
    #: screen. Flipped by the ``event_mute``/``event_unmute`` ops (handled in
    #: the control loop, which owns ``conn``) and read in ``_relay_on_loop``.
    events_muted: bool = False
    # v5 canonical state is attach-only and independently negotiated so daemon
    # projection bytes never gain frontend frames.
    wants_frontend: bool = False
    #: The per-connection operator proof material (issue #1310). The client
    #: offers a NONCE in its auth frame; this runtime answers with a random salt
    #: and a proof over both, and later demands the same construction on an
    #: authority-increasing request. Neither value is secret, and both die with
    #: the connection, so a proof seen on the wire is worthless on another one.
    #: Empty when the client offered no nonce — an old console, or one that
    #: holds no capability for this runtime — which is the fail-closed state.
    operator_nonce: str = ""
    operator_salt: str = ""
    #: Set True ONLY after this connection presents a valid ``operator_cap``
    #: request proof. Never derived from ``client`` or ``conn.kind`` (a
    #: ``control_key``-only socket can self-select ``kind == 'daemon'``).
    daemon_location_authority: bool = False
    #: Fresh per-connection server challenge for phone courier HMAC proofs.
    #: Never latched into ``daemon_location_authority`` and never persisted:
    #: a proof captured on one connection cannot be replayed on another.
    location_courier_nonce: str = field(default_factory=lambda: secrets.token_hex(16))
    #: G6 relay proof material (mesh-origin-stamp §3.1). The owner's relay offers
    #: ``relay_nonce`` in its auth frame; this runtime mints ``relay_salt`` per
    #: connection and returns it in the welcome, and the relay then proves itself
    #: with ``relay_attest`` as its FIRST post-welcome frame. Neither is secret;
    #: both die with the connection, so a proof is worthless on another one.
    relay_nonce: str = ""
    relay_salt: str = ""
    #: True until the first post-welcome frame has been read: the ONE position a
    #: ``relay_attest`` is accepted in (M-9). Cleared by that frame, whatever it is.
    awaiting_first_frame: bool = True
    #: Set by a valid ``relay_attest``: the relay proved the peer block on this
    #: connection (``mesh_verified``), and that block's ``peer_verified``.
    mesh_verified: bool = False
    peer_verified: bool = False
    #: The operator-signed device certificate this connection declared in its
    #: auth frame, or "" when it declared none. NOT yet verified at the point it
    #: is stored — ``_device_cert_point`` is what resolves it under the anchor,
    #: with the TTL cache and the revocation check — and every reader goes
    #: through that, so an unverified string here can only change an answer to
    #: ``False``. Kept per connection rather than per frame because the report
    #: needs it before a frame arrives; the SIGNATURE still arrives on the frame
    #: that claims authority, and is judged there.
    device_certificate: str = ""
    #: The per-action challenges this connection has been minted and not yet
    #: spent, keyed by ``(action, request_id)``. Per CONNECTION for the same
    #: reason the nonce is: a challenge is authority-bearing material, and one
    #: minted for a connection must not be spendable on another (a relay, or an
    #: attacker that merely read the record, would otherwise be able to have a
    #: challenge minted here and present the signature it harvested there).
    #: Consumed by ``pop`` on the first frame that uses it, which is the replay
    #: defence; expired entries are pruned on the next mint so a client that asks
    #: and never signs cannot grow this map
    #: (``_MAX_CHALLENGES_PER_CONN`` bounds it either way).
    operator_challenges: dict[tuple[str, str], tuple[str, float]] = field(default_factory=dict)
    #: This viewer negotiated ``display-history-audit-v1`` and can therefore be
    #: sent the audit fields on a display page. A property of the CONNECTION,
    #: so it is read where the connection is known and never inferred from the
    #: frame; see ``DISPLAY_HISTORY_AUDIT_CAPABILITY`` for what emitting them
    #: to a viewer that did not negotiate would do.
    audit_history: bool = False
    #: This viewer negotiated ``display-history-entry-times-v1`` and can therefore
    #: be sent the ``{entry id: ts}`` join on a display page. A property of the
    #: CONNECTION, read where the connection is known and never inferred from the
    #: frame; see ``DISPLAY_HISTORY_ENTRY_TIMES_CAPABILITY`` for what emitting it
    #: to a viewer that did not negotiate would do.
    entry_times: bool = False
    peer_cycle_records: bool = False
    journal_order: bool = False
    #: Whether this viewer negotiated the input-metadata carriage
    #: (``input-mode-v1``). While False, every message-bearing frame this
    #: connection receives sheds ``input_mode``/``input_path`` — the three page
    #: routes via ``strip_input_metadata`` and the ``event``/``frontend_update``
    #: relay via ``_strip_input_from_relay_frame``. Same negotiation shape and
    #: same reason as ``audit_history`` above: the keys serialize on EVERY
    #: message (nulls included) and a pre-carriage viewer's ``Message`` forbids
    #: extras, so an unstripped frame is a failed attach, not a degrade.
    input_metadata: bool = False
    #: This socket opted into live inline widgets; absence keeps the legacy shape.
    inline_ui: bool = False
    #: Viewer AND owner AND base negotiation for provider-login placements only.
    inline_ui_provider_login: bool = False
    inline_ui_image_grid: bool = False
    # Optional daemon sidecars are latest-by-row, not append-only events. Keep
    # tombstones here too: filling the base FIFO cannot strand a stale card.
    pending_inline_ui: dict[str, Any] = field(default_factory=dict)
    pending_inline_ui_reset: bool = False
    #: This viewer negotiated ``supplements-v1`` (``contract.negotiated``): the owner
    #: advertised it AND the viewer declared ``supplements`` on its auth frame. Only
    #: then may the runtime send it ``supplement_progress`` events or project
    #: ``supplement`` entries; rows are journaled either way. Nothing reads this until
    #: the runner lane (C1) sends the first event.
    supplements: bool = False
    frontend_ready: bool = False
    #: True only while ``_push_to`` is writing THIS connection's welcome. It is
    #: what tells ``_readable_frame`` whether an unreadable projection has a
    #: canonical sync coming behind it on the same connection (the welcome does;
    #: a mid-stream repaint does not), because the frame itself cannot say —
    #: "projection" is the op for both. Scoped to the send rather than latched
    #: afterwards so it can never be read as "this connection has had a welcome
    #: at some point".
    sending_welcome: bool = False
    # Updates can be scheduled back to this loop while the owner-loop
    # subscription call is returning. Hold them until the sync frame is queued;
    # dropping them creates an immediate sequence hole at every busy join.
    frontend_pending: list[_PendingFrame] = field(default_factory=list)
    # The winning desktop bind's owner-local text cut, not a wire sequence.
    live_cut: int = 0
    # Flipped only AFTER welcome + canonical frontend_sync are queued. Raw
    # events begin behind that boundary on the same FIFO, so a joining client
    # cannot see transcript animation ahead of the snapshot that seeded it.
    events_ready: bool = False
    #: One current restore line per attached view, not a session-wide broadcast
    #: or a persistent replay log. Rejected prompt retries must not repaint it.
    attachment_restore_notice: str = ""
    #: The canonical frontend sync for this connection is still being built and is
    #: not on the wire yet. Distinct from ``frontend_ready``, which is the
    #: RECIPIENT set's gate ("frontend frames may be enqueued now"): this one is the
    #: ADMISSION gate, and it is what ``_on_request`` consults to decide whether a
    #: connection may run a session-facing op at all. Set before the sync task is
    #: created and cleared when that task settles, so the two can never disagree
    #: about a LIVE connection (a failed sync drops the client).
    frontend_sync_pending: bool = False
    #: The task that binds this viewer and queues its sync frame — see
    #: ``RuntimeServer._serve_frontend_sync``. Held so ``_drop_client`` can cancel
    #: it, the same contract ``event_writer_task`` keeps, because a connection that
    #: goes away mid-bind owes the session an unsubscribe and must not queue a
    #: frame onto a socket nobody owns.
    frontend_sync_task: asyncio.Task[None] | None = None
    event_queue: asyncio.Queue[dict[str, Any]] = field(
        default_factory=lambda: asyncio.Queue(maxsize=_EVENT_QUEUE_MAX)
    )
    # Exactly one writer drains the queue, so delivery stays ordered without a
    # task per event. Held for shutdown and slow-client eviction.
    event_writer_task: asyncio.Task[None] | None = None
    #: In-flight ``aside_delta`` enqueues per request id — the flush handshake
    #: behind ``complete_aside``'s receipt. The sink INCREMENTS on the thread
    #: that calls ``on_delta`` before scheduling the enqueue; the enqueue
    #: callback DECREMENTS here when the frame is actually queued, and the
    #: receipt waits for zero. Counting rather than trusting scheduling order
    #: is the point: on 3.13 the completion wakeup can run ahead of callbacks
    #: appended earlier from the worker thread (measured — the receipt reached
    #: the socket while both chunks sat unwritten), which is exactly the
    #: overtake the receipt must not allow.
    pending_aside_deltas: dict[Any, int] = field(default_factory=dict)
    #: Guards ``pending_aside_deltas`` and ``aside_flushed``; the session
    #: thread and this loop both touch them.
    aside_flush_lock: threading.Lock = field(default_factory=threading.Lock)
    #: One waker per request, set when its last counted delta is queued.
    #: Bookkeeping only — the counter stays authoritative, so a waker not
    #: registered yet cannot hide a flush: the waiter re-checks under the
    #: lock after registering.
    aside_flushed: dict[Any, asyncio.Event] = field(default_factory=dict)
    frontend_unsubscribe: Callable[[], None] | None = None
    #: This connection's CURRENT bind generation, and the mechanism that keeps a
    #: late on-loop bind from relaying into a connection the off-loop fallback
    #: already bound (``_serve_frontend_sync``).
    #:
    #: An attach that outlasts its on-loop bind grace is served off-loop, but
    #: the on-loop bind it abandoned is SHIELDED and cannot be cancelled — it
    #: still lands in the store and still calls the relay. Without a stamp the
    #: same connection would see every delta twice, which is not a slow frame but
    #: a wrong one: the client's exact-``+1`` check reads the duplicate as a gap
    #: and redials. The generated callback compares the token it was stamped with
    #: against this field, so bumping it retires every callback created before the
    #: bump — the fallback's own included, if a THIRD attempt ever supersedes it.
    bind_token: int = 0
    #: The chain of ops this connection has ADMITTED: each waits for the one
    #: before it, so ordering is preserved, and none of them parks the reader —
    #: which is what lets a ``ping`` be answered while a mutation is still in
    #: flight. See ``RuntimeServer._dispatch_frame`` for the measured failure
    #: the shape fixes (a parked ``steer`` made the whole connection mute).
    op_chain: asyncio.Task[None] | None = None
    #: The last model/effort switch admitted on this connection. Switches wait
    #: on THIS rather than on ``op_chain`` so a parked op ahead of them cannot
    #: hold them, while still running in order among themselves — see
    #: :data:`_SWITCH_OPS`.
    switch_chain: asyncio.Task[None] | None = None
    #: The last queued-ask mutation admitted on this connection. Queued-ask ops
    #: wait on THIS rather than on ``op_chain`` so a parked prompt/turn/command
    #: cannot head-of-line block ask answers, while preserving FIFO ordering
    #: among ask mutations — see :data:`_ASK_QUEUE_OPS`.
    ask_chain: asyncio.Task[None] | None = None
    #: The last ``steer`` admitted on this connection. Steers wait only on this
    #: chain and any in-flight ``switch_chain`` (never on a parked prompt or
    #: slow command on ``op_chain``), preserving FIFO among steers and switch
    #: ordering while eliminating head-of-line stalls on busy sessions.
    steer_chain: asyncio.Task[None] | None = None
    #: The last desktop presence op admitted on this connection. Presence ops
    #: wait on THIS rather than on ``op_chain`` so a parked prompt/command
    #: cannot head-of-line block ``desktop_watch`` / ``desktop_withdraw`` (and
    #: vice versa), while preserving FIFO ordering among presence mutations —
    #: see :data:`_PRESENCE_OPS`.
    presence_chain: asyncio.Task[None] | None = None
    #: Set once the most recently admitted ``defer_ok`` switch on this
    #: connection has written its ``queued`` ack. A later deferred switch
    #: acks only after it, so acks stay in send order even though each ack
    #: now waits for its own body to dispatch (``_run_deferrable_switch``).
    last_deferred_ack: asyncio.Event | None = None
    #: Strong references to those tasks. A bare ``create_task`` can be collected
    #: mid-await, which would leave an op half-run and its reply never written —
    #: the same reason ``RuntimeServer._event_sends`` exists.
    op_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    # Job ids whose trajectory deltas this connection wants (``watch_job``).
    # Empty by default and per-connection by necessity: the snapshot ships no
    # trajectories at all (they overflow ``_MAX_LINE_BYTES``), so a viewer
    # opts in only for the child page a reader actually opened. A second
    # viewer watching a different child must not widen this one's stream.
    watched_jobs: set[str] = field(default_factory=set)


class SessionHandle(Protocol):
    """What the runtime needs from its host application.

    Every method is awaited on the RUNTIME'S loop (its own thread); the
    implementor guarantees any hop the session needs (for the TUI: Textual's
    ``call_from_thread``; for an owned session: ``run_coroutine_threadsafe``
    back to the daemon loop). Methods return a short human-readable receipt
    that becomes the ``ack`` detail — the same line the TUI would print as a
    notice.
    """

    @property
    def session_projection_seed(self) -> SessionProjection:
        """The projection skeleton: identity fields the runtime folds onto."""
        ...

    def subscribe(self, on_projection: Callable[[], None]) -> Callable[[], None]:
        """Feed the fold from the host's event stream; call ``on_projection``
        (thread-safe) whenever the projection changed and should be pushed.
        Returns an unsubscribe callable."""
        ...

    async def prompt(
        self,
        text: str,
        images: list[dict[str, str]] | None = None,
        command_id: str | None = None,
    ) -> str: ...
    async def steer(self, text: str, images: list[dict[str, str]] | None = None) -> str: ...
    async def abort(self) -> str: ...
    async def set_model(self, provider: str, model_id: str) -> str: ...
    async def set_effort(self, effort: str) -> str: ...

    async def slash(self, command: str, args: str) -> str: ...
    async def new_conversation(self) -> str: ...
    async def resume_session(self, session_id: str) -> str: ...

    async def approval_answer(
        self, request_id: str, approved: bool, remember: bool
    ) -> str | ProfileActionReply: ...
    async def ask_answer(  # noqa: E301
        self, request_id: str, value: str, question_index: int | None = None
    ) -> str: ...

    # THE QUEUED-ASK OPS ARE NOT DECLARED HERE ON PURPOSE
    # (``ask_respond``/``ask_decline``/``ask_dismiss``, design
    # docs/design/ask-nonblocking.md §2.4). They are OPTIONAL capabilities, and
    # they are documented in the probed-capabilities block below with the rest:
    # every existing ``SessionHandle`` double in the suite would have to grow
    # three methods to satisfy a protocol member, and the whole point of the op
    # family is that it is ADDITIVE — an old registrant answers ``unknown op``
    # and a handle without it is refused in words by the ``_dispatch`` probe.

    async def refresh(self) -> None:
        """Re-read session state into the projection (post-resume, rename,
        model change): the runtime pushes whatever changed."""
        ...

    # -- the kill switch: graceful self-stop (optional, probed) --------------
    # request_stop() -> None: deny parked gates, abort the turn, dispose the
    # session and begin the runtime's own shutdown, so the ``stop`` control
    # op ends this runtime the way SIGTERM would. Probed with getattr like
    # every optional capability below so reduced handles (tests, older
    # bridges) keep satisfying the protocol: a handle without it answers the
    # ``stop`` op with the unknown-op error, and the caller's escalation
    # ladder (session/runtime/control.py) proceeds to identity-confirmed
    # SIGTERM — which the runtime's signal handler has always honoured.
    # Sync and non-raising by contract: called ON the runtime loop from the
    # dispatch, and a stop that faults here is still a stop.
    #
    # -- v4 optional capabilities (probed with getattr, never required) -------
    # subscribe_events(on_event) -> unsubscribe: feed the host session's raw
    #   AgentEvent stream, serialized (``model_dump(mode="json")``) on the
    #   host's own loop, to ``on_event`` (thread-safe). The runtime relays
    #   the dicts to event-subscribed attach clients. Optional so old hosts
    #   and reduced test handles keep working — without it, attach clients
    #   simply get v3 projection-only behaviour.
    # recall_steer(command_id) -> str: unsend the queued steering message the
    #   follower submitted under ``command_id``; raises when it already
    #   drained. Optional for the same reason.
    # ask_respond(ask_id, answers, by="") -> str: answer a QUEUED ask,
    #   whole-ask and atomic (design §2.4). Raises ValueError carrying the
    #   queue's own refusal copy when the ask is not open, so a stale tap reads
    #   the same on every surface. Optional and getattr-probed in ``_dispatch``,
    #   which is what makes the op family ADDITIVE — no ``PROTOCOL_VERSION``
    #   bump, an old registrant answers ``unknown op``, and a handle without it
    #   is refused in words rather than with an AttributeError.
    # ask_revise(ask_id, answers, by="") -> str: SUPERSEDE that answer while it
    #   is still undelivered (design §10, #1936). Deliberately a separate OP
    #   rather than a flag on ``ask_respond``: the intent must be explicit on the
    #   wire so no layer can mistake a duplicate delivery for a change of mind.
    #   Same body, same atomicity, same optional/getattr shape; it answers
    #   "revised" when it superseded and "answered" when it degraded to a first
    #   answer.
    # ask_decline(ask_id, by="") -> str: the explicit "no answer, decide
    #   yourself" (today's Esc). Optional, same shape.
    # ask_dismiss(ask_id, by="") -> str: view-only removal of a TIMED-OUT ask;
    #   asks the model nothing (it can still deliver the deadline notice that ask
    #   never got — design §14). Optional, same shape.
    # receive_peer_message(text, *, mode="mailbox", wake=False, sender=None)
    #   -> str: deliver a message from another local lop session (`lop send`).
    #   Optional (getattr-probed in _dispatch) so reduced test handles and
    #   non-interactive exec hosts that never wired it keep working — a handle
    #   lacking it answers "this session cannot receive peer messages".
    # receive_peer_model(provider, model_id, *, sender=None) -> str: another
    #   local session switching this one's model (`send model=`, `lop model`).
    #   Validates against THIS session's config, applies through the host's own
    #   switch, reads back the model in force, and records a peer audit card.
    #   Raises ValueError("refused: …; still on …") on refusal. Optional and
    #   getattr-probed like receive_peer_message.
    # rehome_if_current(expected, provider, model_id) -> str: a sign-in moving
    #   this session off a model whose provider has no credential left, applied
    #   only if the selection has not moved and the session is idle. Answers
    #   "rehomed: <old> → <new>" or "kept: <why>". Optional and getattr-probed
    #   like receive_peer_model — an older handle cannot be re-homed, which the
    #   caller reports as zero moved sessions, never as an error.
    # cancel_gracefully() -> str: stop the turn at the POST-TOOL boundary
    #   instead of cutting the running tool (Session.request_graceful_cancel).
    #   Serves the ``cancel`` op's default mode. Deliberately distinct from
    #   ``abort`` rather than a parameter on it: abort's contract is "stop now,
    #   the human will repair the mess", and a supervised agent has no human to
    #   repair a half-finished push. Optional and getattr-probed so hosts that
    #   cannot honour a boundary (a reduced handle, an older bridge) say so
    #   plainly instead of silently doing the destructive thing.


class ProjectionSink(Protocol):
    """What the runtime needs from a projection collaborator.

    The phone renders from a :class:`SessionProjection` snapshot that the
    runtime broadcasts on change; :class:`ProjectionFold` is the production
    implementation. The runtime only ever READS ``projection`` (to serialize
    a frame) and calls ``set_pending`` (the reduced-handle bridge for gate
    cards), so that is the whole contract — narrow enough that a test can
    hand in a stub and a future runtime with no phone can hand in nothing.

    Read-only is a REAL constraint, not a description: the runtime re-dates the
    band's age through the handle's fold (the one the events are fed into) at
    frame build, and an injected sink must not do that from its own state. A
    fold that is never fed has no phase, and writing its emptiness over a shared
    projection object is what served every attached phone ``null`` for every
    phase (review round 4, BLOCKER 1).
    """

    @property
    def projection(self) -> SessionProjection: ...

    def set_pending(self, pending: Any) -> None: ...


def has_durable_history(session: Any) -> bool:
    """Whether this session's transcript already holds a REAL conversation turn.

    The seed signal for the record's ``started`` bit at two call sites that
    face the same question — ``RuntimeServer.__init__`` (a resumed boot must
    publish ``started=True`` before any turn runs in the NEW process) and
    ``TuiSessionHandle.rebind`` (a ``/resume`` mid-flight re-seeds the bit for
    the swapped identity). Thin wrapper over
    :func:`~local_operator.session.transcript.durable_conversation_path`,
    where the discriminator lives with the row shapes it reads: only a plain
    ``Message`` row counts — a CustomMessage row (a quiet-dialled
    ``peer_message`` note, a wake prompt) is persisted WITHOUT a turn running,
    and counting one seeds ``started=True`` on a session whose owner never
    typed, after which a peer ``--wake`` or broadcast drives an assistant
    turn into it (QA Q4). Read off the session's declared
    ``transcript_path`` rather than ``session.transcript.path`` — the same
    read, through the session's own contract instead of two privates deep;
    a session shape without one (a reduced host) answers False, the
    conservative "unstarted" direction a first real turn immediately
    corrects.
    """
    path = getattr(session, "transcript_path", None)
    if path is None:
        return False
    return durable_conversation_path(path)


def _accepts_keyword(fn: Any, name: str) -> bool:
    """Whether ``fn`` takes keyword ``name`` (a handle kind may predate it)."""
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _serve_peer_bounded_history(payload: dict[str, Any], sync: Any, locality: str) -> Any:
    """Swap in the bounded page for a NON-LOCAL viewer whose exact page escalated."""
    # Swap in the bounded page for a NON-LOCAL viewer whose exact page escalated.
    # ``full_required`` means "replay the transcript locally": exact for a viewer
    # on this machine, impossible for one on another device, whose facade then
    # refused the bind — and with it every mesh ``send``/``peek`` riding that
    # viewer — because ONE newest row was larger than a page. The session captured
    # the same cut's bounded page beside the exact one
    # (``FrontendSync._peer_display_history``); a local connection never sees it,
    # so a local viewer's frame is byte-for-byte what it was. The caller's strip
    # helpers run after this, so capability gating applies to the swapped page too.
    bounded = getattr(sync, "_peer_display_history", None)
    if locality != "local" and bounded is not None:
        payload["display_history"] = bounded.model_dump(mode="json")
        return bounded
    return sync.display_history


def _fit_sync_history_inline_ui(
    frame: dict[str, Any],
    window: Any,
    *,
    original_frame: dict[str, Any] | None = None,
    provider_login: bool = False,
    image_grid: bool = False,
) -> dict[str, Any] | None:
    sidecar = getattr(window, "_sync_inline_ui", None)
    if not sidecar:
        return original_frame
    page = frame["data"].get("display_history")
    if not isinstance(page, dict) or page.get("status") != "ok":
        return original_frame
    # Optional widgets must not cause loss of a page that fits without them,
    # and optional provider placements must never cause loss of base siblings
    # that fit under ``_MAX_LINE_BYTES``. Partition and fit the base sidecar
    # first, omitting null-only rows left by filtering provider-only messages.
    base_carrier = partition_optional_carrier({"inline_ui": sidecar})[0]
    base_sidecar = strip_null_inline_ui_rows(base_carrier.get("inline_ui"))
    if base_sidecar is not None:
        page["inline_ui"] = base_sidecar
        if _frame_line_bytes(frame) > _MAX_LINE_BYTES:
            del page["inline_ui"]
            return original_frame
    if not provider_login and not image_grid:
        return original_frame
    if original_frame is not None:
        original_data = original_frame.get("data")
        if isinstance(original_data, dict):
            return {
                **original_frame,
                "data": {
                    **original_data,
                    "display_history": {**page, "inline_ui": sidecar},
                },
            }
        return original_frame
    # Standalone path (e.g. unit tests calling ``_fit_sync_history_inline_ui``
    # directly): restore provider placements into whatever wire room remains.
    standalone_original = {
        **frame,
        "data": {**frame["data"], "display_history": {**page, "inline_ui": sidecar}},
    }
    # Provider-only standalone sync keeps the exact legacy provider restorer;
    # mixed optional restore runs only once image_grid joins the carrier.
    if provider_login and not image_grid:
        restored = restore_provider_carrier(
            frame,
            standalone_original,
            capable=provider_login,
            fits=lambda candidate: _frame_line_bytes(candidate) <= _MAX_LINE_BYTES,
        )
    else:
        restored = restore_optional_carrier(
            frame,
            standalone_original,
            provider_login=provider_login,
            image_grid=image_grid,
            fits=lambda candidate: _frame_line_bytes(candidate) <= _MAX_LINE_BYTES,
        )
    restored_page = restored.get("data", {}).get("display_history")
    if isinstance(restored_page, dict):
        cleaned = strip_null_inline_ui_rows(restored_page.get("inline_ui"))
        if cleaned is not None:
            page["inline_ui"] = cleaned
    return None


def _is_site_decide_target(request_id: str) -> bool:
    """Whether a ``decide`` request id (``ask#question#word``) names a headless
    node's ``site:v1:`` card (``browser_bridge/site_approval.py``).

    Delegates to ``operator_verify.is_site_decide_target`` so challenge minting,
    window eligibility and signature verification share ONE site-target rule.
    """
    return operator_verify.is_site_decide_target(request_id)


def _site_old_signer_refusal() -> str:
    """The keyed sentence for a site card answer this device cannot sign."""
    from local_operator.i18n.keys import browser_site_approval as _keys
    from local_operator.i18n.messages import render_resolved

    return render_resolved(_keys.refused_old_signer())


def _parent_pid_for_record() -> int:
    """The OS parent pid for this runtime's record, or 0 when unreadable.

    0 is the record's "no hint" value: a client then looks only under the
    record's own pid, which is the POSIX shape and the fail-closed answer.
    """
    try:
        parent = os.getppid()
    except (AttributeError, OSError):
        return 0
    return parent if isinstance(parent, int) and parent > 0 else 0


class RuntimeServer:
    """One per interactive process. Construct, ``start()``, ``close()``."""

    def __init__(
        self,
        handle: SessionHandle,
        *,
        kind: str = "tui",
        projection_sink: ProjectionSink | None = None,
        operator_cap: bytes | None = None,
        operator_anchor: OperatorAnchor | None = None,
        location_courier_key: bytes | None = None,
    ) -> None:
        #: The capability this runtime demands for an authority-INCREASING
        #: control request, or ``None`` when nothing handed one over (issue
        #: #1310). Minted by whichever process started this runtime — the
        #: detached spawn hands it over on an inherited descriptor, the TUI
        #: passes the one it minted for its own in-process gate — and held ONLY
        #: here. It is deliberately not a ``SessionRecord`` field and not on the
        #: handle's projection: everything published in the record is readable
        #: under this same uid, which is the defect this exists to close.
        #:
        #: ``None`` is a supported, fail-closed state rather than a bug: a
        #: runtime started by an older console, or by a background spawn with no
        #: console at all, keeps serving every ordinary operation and refuses
        #: every loosening (see ``_authority_admitted``).
        self._operator_cap = operator_cap
        # Per-runtime phone courier HMAC key, minted in RAM and independent of
        # ``operator_cap`` (a runtime spawned without ``--operator-fd`` still serves
        # verified phone location fixes relayed by ``lop mobile``). Pushed to the
        # daemon ONLY over the kernel-PID-verified UDS/named-pipe bootstrap; never
        # persisted to run records, logs or projections.
        self._location_courier_key: bytes = (
            location_courier_key if location_courier_key is not None else secrets.token_bytes(32)
        )
        self._loc_courier_last_push: float = 0.0
        self._loc_courier_last_ok: float = 0.0
        self._loc_courier_failures: int = 0
        self._loc_courier_inflight: asyncio.Task[None] | None = None
        self._loc_courier_timer: asyncio.Task[None] | None = None
        self._loc_courier_pending: bool = False
        self._loc_courier_pending_immediate: bool = False
        self._loc_courier_wake: asyncio.Event | None = None
        self._loc_courier_last_writer: Any = None
        #: Optional explicit loopback TCP port override for daemon HTTP listener
        #: (default ``None`` resolves LOP mobile config / ``DEFAULT_PORT``). Never
        #: sourced from any caller frame; used by embedders and test rigs binding
        #: the daemon HTTP server on an ephemeral port.
        self._location_courier_daemon_port: int | None = None
        #: The operator ANCHOR, read once and pinned in memory (revision 2).
        #: ``AnchorCache`` caches the FAILED load as well as the successful one,
        #: which is the point: re-reading per frame would let a same-uid subject
        #: race the read, and an attacker who could make the anchor unreadable
        #: could otherwise force a disk read on every frame it sends.
        #:
        #: ``operator_anchor`` is the INJECTION SEAM and mirrors ``operator_cap``:
        #: a caller that has already resolved an anchor (or a test that must not
        #: write to the root-owned path, which by construction it cannot) hands
        #: one in. It is a CONSTRUCTOR ARGUMENT rather than an environment lookup
        #: on purpose — an env-var anchor is the substitution attack this whole
        #: design exists to prevent, so the seam is a value the caller passes and
        #: never a name the process reads (see
        #: ``test_the_anchor_path_cannot_be_redirected``).
        self._anchor_cache = (
            AnchorCache(
                load=AnchorLoad(
                    anchor=operator_anchor,
                    path=anchor_path(),
                    root_owned=True,
                    reason="injected by the caller",
                    exists=True,
                )
            )
            if operator_anchor is not None
            else AnchorCache(refresh_s=_ANCHOR_REFRESH_S)
        )
        #: Verified device certificates, by certificate string, with a TTL — see
        #: ``_device_cert_point`` for why this is lazy, bounded and short-lived.
        #: ``(point, deadline, device_id, device_key)``: the id AND the key the
        #: certificate carries are kept so ADMISSION — which is revocation plus the
        #: id-is-the-key binding plus the anchor's list — can be re-checked on a
        #: cache hit. What is cached is the expensive half (the signature and the
        #: expiry, which cannot change); whether the anchor still admits the device
        #: can, because it is the operator's own action.
        self._device_certs: dict[str, tuple[bytes | None, float, str, bytes]] = {}
        #: Every unspent operator challenge in this runtime, by challenge string,
        #: with its deadline — the AGGREGATE bound the per-connection maximum
        #: cannot be (see ``_MAX_LIVE_CHALLENGES``). Pruned on mint and on
        #: consume, so it never needs a timer and never outlives what it counts.
        self._live_challenges: dict[str, float] = {}
        #: Live state mirrored into the discovery record. Held here rather
        #: than read off the record so the publish is one assignment and the
        #: fields have a defined value before the record exists.
        self._pending: str | None = None
        self._pending_queued = False
        #: True once this session has run at least one real turn. Starts
        #: False for every fresh boot (a ``/new`` session sitting in the
        #: composer) and flips True the first time a turn actually runs — the
        #: hook lives in ``Session._run_turn_pipeline``. One exception at
        #: birth, below: a boot that RESUMED a conversation with history
        #: seeds True from the transcript, because those turns already ran
        #: under an earlier process.
        self._started = False
        self._busy = False
        #: ``LEAVING_ON_SIGNAL`` once the signal drain has committed this
        #: runtime to an exit, else ``""``. Held on the server like the other
        #: live-state fields above so one assignment publishes it, and set from
        #: the drain (``RuntimeServer.note_leaving``) rather than read off the
        #: handle: this is the runtime's own decision to leave, which no handle
        #: predicate knows.
        self._leaving = ""
        #: The update window this runtime has opened (``SessionRecord.updating``),
        #: kept here so :meth:`note_updating` can dedupe like :meth:`note_leaving`.
        #: The HANDLE owns the window's admission behaviour and its lock; this is
        #: only the record's copy, written from the one place that owns the record.
        self._updating = ""
        #: The pair a window FAILED to move to, for :attr:`SessionRecord.update_failed`.
        self._update_failed = ""
        #: Subagent trajectory counts, ``None`` until the handle answers the
        #: probe at least once. Starting at ``None`` rather than 0 is what
        #: makes a runtime whose handle cannot report indistinguishable from
        #: one that predates the fields — both are honestly "unreported", and
        #: neither is a measured zero.
        self._waiting_on = 0
        self._jobs_running: int | None = None
        self._subagents_running: int | None = None
        self._subagents_queued: int | None = None
        #: True until a terminal attaches. A freshly spawned runtime genuinely
        #: has no viewer, so this starts True rather than False — the old
        #: default had every new runtime claiming a terminal it had never had.
        self._detached = True
        self._desktop_delivery = False
        self._handle = handle
        # Back-reference so the handle can publish record state it alone knows
        # about — today the parked-gate ``pending`` bit, which originates deep
        # inside the approval gate and has to reach the discovery record for
        # `lop sessions` and the picker to show it. Set defensively: reduced
        # handles in tests are plain objects and must not fail on an attribute
        # assignment they never asked for.
        try:
            handle._registrant = self  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 — an unwritable handle simply cannot publish
            logger.debug("handle does not accept a registrant back-reference", exc_info=True)
        # With the back-reference in place the handle can answer "is anyone
        # watching?", which is what the model needs in its prompt so a
        # detached session does not ask a question nobody can answer.
        installer = getattr(handle, "_install_interactivity_probe", None)
        if callable(installer):
            try:
                installer()
            except Exception:  # noqa: BLE001 — a probe is never worth a runtime
                logger.debug("could not install the interactivity probe", exc_info=True)
        seed = handle.session_projection_seed
        seed.kind = kind
        self._goal_recovery_enabled = kind != "exec"
        # The projection fold is an OPTIONAL, injected collaborator. A caller
        # that already owns a fold may hand it in and the runtime uses it
        # as-is — only tests do today; every production constructor call
        # (the TUI at ``tui/app.py``, the owned-session process) passes none.
        # Given none, nothing is built until a client that consumes
        # projection semantics (the mobile daemon) actually dials, so a
        # runtime that only ever serves a follower terminal or fires a wake
        # constructs no fold at all. Welcomes and repaints before that moment
        # serialize the seed directly: the seed IS the object the handle's
        # own fold mutates, so the bytes on the wire are identical either
        # way — and the band's age is re-dated through that same handle fold
        # at every frame build, because the runtime's own sink fold is never
        # fed and must not write state it does not own (review round 4,
        # BLOCKER 1). See ``_ensure_projection_sink`` and
        # ``_projection_payload``.
        self._projection_sink: ProjectionSink | None = projection_sink
        #: How many times this runtime built a fold on its own. Observable
        #: for tests and for the "did a headless runtime pay for a fold?"
        #: question; 0 after a lifetime with no daemon client is the claim.
        self.projection_sinks_built: int = 0
        #: How many viewers this runtime attached by binding OFF the session's
        #: loop because the on-loop bind missed its bind grace.
        #: Observable for the same reason ``projection_sinks_built`` is: it is
        #: the term that says whether the grace is mistuned for a given host. A
        #: healthy owner answers in one digit of milliseconds, so a nonzero count
        #: on an idle session is the signal that the grace (or the host) moved.
        self.frontend_off_loop_binds: int = 0
        # What build this runtime is running, stamped once at construction:
        # the answer cannot change while the process lives, and the record is
        # the channel an attach client reads it from before it dials.
        #
        # Imported function-locally although ``update`` is stdlib-only, because
        # server.py sits near the CLI startup path and the house style there
        # (see ``app.py``'s update imports) is to keep it off the import graph.
        from local_operator.update import installed_build, process_install_root

        # ``LOP_BUILD_PREFIX`` is the e2e stage's seam only (see
        # ``process._build_prefix``): the boot stamp and the reaper's re-read
        # must come from the SAME root, or a runtime under test would compare
        # a real install against a fake marker and retire at once.
        build = installed_build(os.environ.get("LOP_BUILD_PREFIX") or None)
        #: What this process LOADED, kept for the runtime's self-refresh check:
        #: ``process._should_refresh`` compares it against the install on disk
        #: on the reaper's tick and retires an idle runtime whose build has
        #: moved under it (design-runtime-autorefresh §3.2). Frozen dataclass,
        #: so the boot snapshot cannot drift toward the disk value it is
        #: compared against.
        self._boot_build = build
        #: The ``refresh_if_idle`` op's off-loop build reader, created lazily
        #: there (one per server so a stuck read is never re-issued per request).
        self._build_read: "OffLoopBuildRead | None" = None
        from local_operator.session.model_admission import native_chat_provider_ids

        self._record = SessionRecord(
            pid=os.getpid(),
            kind=kind,  # type: ignore[arg-type]
            session_id=seed.session_id,
            conversation_name=seed.conversation_name,
            cwd=seed.cwd,
            model_label=seed.model_label,
            # A RUNTIME SOMEBODY ASKED FOR, as opposed to one handed work: read
            # from the spawn, because that is the only place the fact exists — by
            # the time this server runs, the engage that caused it has already
            # returned (``launch._spawn_runtime`` writes the variable and scrubs
            # it from every other spawn, so an ordinary child reads None here).
            #
            # IT IS THE RESIDENCY POLICY'S SECOND CLAIM (see the field, and
            # ``process._drain_window_s``): without it a warmed runtime has no
            # viewer to hold it, takes the ordinary 3 s drain, and exits before
            # the attach it was warmed for — which is the bug this field exists
            # to remove. Set once here and never rewritten: it states how this
            # process came to exist, which does not stop being true.
            #
            # A RECORD HOLDS IT ONLY IF IT IS A RUNTIME ITSELF. The variable is
            # inherited by every descendant of a warm child, while two
            # registrants build a record straight from ``os.environ`` —
            # ``exec_control``'s ``lop exec`` and the TUI's own row — and neither
            # one's residency is the reaper's to decide. Their claim would not
            # change their own residency, but ``process._keep_alive_candidates``
            # charges every published record holding one, so a stray claim spends
            # a slot of the LRU cap and can preempt a genuine warm. The gate is
            # the kind the runtime itself boots with, which is the population the
            # window exists for (review round 1, N1).
            engaged_at=(
                time.time()
                if kind == RUNTIME_RECORD_KIND and os.environ.get(ENGAGED_ENV, "") == "1"
                else None
            ),
            # THE ONE-SHOT "an update applied" FACT, and this is the only writer
            # that can publish it: the marker the outgoing runtime left was
            # consumed at boot (``process._consume_update_marker``) BEFORE this
            # server existed, so it waits on the handle and is seeded onto the
            # record here. ``""`` for every ordinary boot, which is also what a
            # runtime too old to carry the attribute reads as.
            updated=getattr(handle, "applied_update", "") or "",
            control_port=0,  # stamped when the listener binds
            control_key=secrets.token_hex(32),
            # Independent capabilities, each gated by its own condition. The
            # desktop watch surface is unconditional (this server always serves
            # it), while the rest are advertised only when the handle actually
            # implements them -- advertising one the handle cannot honour is
            # worse than omitting it, because the client then negotiates a
            # surface that is not there.
            capabilities=(
                [DESKTOP_WATCH_CAPABILITY]
                # Unconditional, unlike the handle-gated entries below: the
                # mute is a property of the RELAY this server always runs, not
                # of anything the handle implements.
                + [EVENT_MUTE_CAPABILITY]
                # Unconditional for the identical reason: the input stamp is a
                # property of THIS server's attach records, not of the handle —
                # and the viewer must see the string before it sends the op,
                # because an unknown op costs it the whole stream.
                + [ATTACH_ACTIVITY_CAPABILITY]
                # Unconditional: the routed-inbox lookup is this runtime's own
                # code (see the constant), and the connector reads the string
                # to decide whether it may route a Team Bridge message here.
                + [TEAM_BRIDGE_ROUTED_INBOX_CAPABILITY]
                # Unconditional: the dedicated ask control lane is a property
                # of this server's frame dispatcher, not of the handle.
                + [ASK_LANE_CAPABILITY]
                + [INLINE_UI_V1]
                # Advertise only after every read path can refilter per viewer;
                # direct mobile/TUI projections still declare no provider capability.
                + [INLINE_UI_PROVIDER_LOGIN_V1]
                + [INLINE_UI_IMAGE_GRID_V1]
                + ([FRONTEND_CAPABILITY] if hasattr(handle, "subscribe_frontend") else [])
                + (["completion-ack-v1"] if hasattr(handle, "acknowledge_attention") else [])
                + (["display-history-window-v1"] if hasattr(handle, "history_page") else [])
                # The exclusive-move fence is advertised ONLY by a handle that
                # carries the safe retirement latch, because the fence's promise
                # is a re-check at that latch (``begin_retire``). A reduced
                # handle lacking it would advertise a guarantee it cannot keep,
                # and the desktop gates the move on seeing this exact string —
                # so a partial owner must NOT have it.
                + ([EXCLUSIVE_MOVE_CAPABILITY] if hasattr(handle, "begin_retire") else [])
                # The queued move's own gate, and it needs BOTH latches: the
                # intent install er is the flag (no fence), but the cancel
                # race's unwind (``end_retire``) is what keeps a latched-and-
                # abandoned departure from wedging the session. A handle
                # missing either half must not advertise it, so the relay
                # fails closed instead of installing an intent nobody can
                # honour.
                + (
                    [QUEUED_MOVE_CAPABILITY]
                    if hasattr(handle, "begin_retire") and hasattr(handle, "end_retire")
                    else []
                )
                # A SECOND string for the same op, because the one above is a
                # bare presence flag with no version handshake and cannot say
                # "this owner also pages pre-compaction history". The page
                # model forbids extra fields, so emitting the audit fields to a
                # viewer built before them fails that viewer's validation and
                # breaks the attach outright. See
                # ``DISPLAY_HISTORY_AUDIT_CAPABILITY``.
                + (["display-history-audit-v1"] if hasattr(handle, "history_page") else [])
                # A THIRD string for the same op, and again NOT folded into the
                # audit one: the page model forbids extras, so ``entry_times``
                # reaching a viewer built before it existed fails that viewer's
                # validation outright. See
                # ``DISPLAY_HISTORY_ENTRY_TIMES_CAPABILITY``.
                + (["display-history-entry-times-v1"] if hasattr(handle, "history_page") else [])
                + (
                    ["display-history-peer-cycle-records-v1"]
                    if hasattr(handle, "history_page")
                    else []
                )
                # TURN SUPPLEMENTS ("Highlights"): advertised only by a handle that
                # implements the lazy read op, for the reason every entry here is
                # gated on what the handle can honour. The attach gate is TWO halves --
                # this string ANDed with the viewer's own ``supplements`` auth boolean
                # (``contract.negotiated``) -- so an older viewer never receives a
                # ``supplement_progress`` event or a ``supplement`` entry it would
                # paint as an unknown kind. No handle implements the op in the
                # contract lane (C0), so no owner advertises it yet.
                + ([SUPPLEMENTS_CAPABILITY] if hasattr(handle, SUPPLEMENTS_READ_OP) else [])
                + (
                    [JOURNAL_ORDER_CAPABILITY]
                    if getattr(handle, "journal_order_supported", False)
                    else []
                )
                # THE COMPLETE PEER-SOURCE STRING, same gate shape: advertised
                # only by a build whose runtime serves the complete vocabulary
                # (an attaching peer declares it only against this string, and
                # its absence keeps every peer order request off the attach).
                + (
                    [PEER_JOURNAL_SOURCE_CAPABILITY]
                    if getattr(handle, "peer_journal_source_supported", False)
                    else []
                )
                # INPUT-MODE CARRIAGE, gated on the handle that would HONOUR it
                # rather than advertised unconditionally: the reader of this
                # string (the mobile stream) must never send the fields to an
                # owner whose ``prompt``/``steer`` would silently drop them.
                # One token gates both fields AND both send modes, so the probe
                # asks both methods — see ``_takes_input_mode``, which mirrors
                # the dispatch's own check exactly.
                + ([INPUT_MODE_CAPABILITY] if _takes_input_mode(handle) else [])
                # BUSY-SEND DELIVERY MODES, gated on the handle that would HONOUR
                # the mode rather than advertised unconditionally: the reader of
                # this string (the mobile stream, the desktop admit path) must
                # never send `queue`/`both` to an owner whose prompt/steer would
                # silently drop them — that is a silent downgrade to an urgent
                # steer. See ``_takes_delivery``.
                + ([BUSY_DELIVERY_CAPABILITY] if _takes_delivery(handle) else [])
                # DOCUMENTS, on the same gated-on-the-handle rule: the string
                # is the sender's licence to send ``Prompt.files``, and an
                # owner whose dispatch would drop the key must not advertise
                # it — the send is then REFUSED (contract amendment 1), never
                # forwarded without its files.
                + ([DOCUMENT_ATTACHMENTS_CAPABILITY] if _takes_document_files(handle) else [])
                # DIGEST-REF IMAGES: owner accepts ``{digest, mime_type, bytes?, origin_path?}``
                # pre-staged in ``AttachmentStore`` via ``stat`` at admission.
                + ([IMAGE_REFS_CAPABILITY] if getattr(handle, "supports_image_refs", False) else [])
                # 1-RTT AUTO-STEER: owner's ``prompt`` routes busy turns straight to ``steer``.
                + ([AUTO_STEER_CAPABILITY] if _takes_auto_steer(handle) else [])
                # IMAGES ON A QUEUED-ASK ANSWER, gated on the handle that would
                # KEEP them for the reason above, and read by senders that
                # REFUSE (rather than strip) when it is absent: an image is
                # content on a terminal answer. See ``ASK_ATTACHMENTS_CAPABILITY``.
                + ([ASK_ATTACHMENTS_CAPABILITY] if _takes_ask_attachments(handle) else [])
                # A PHONE'S SIGNED ANSWER, gated on the handle that can read the
                # ask back out of its own store: without that the runtime has
                # nothing to check the signed question against.
                + (
                    [ASK_PROOF_CAPABILITY]
                    if callable(getattr(handle, "ask_proof_view", None))
                    else []
                )
                # SENDER-MINTED MESSAGE IDENTITY, on the same fail-closed
                # argument as the carriage above: the string is the sender's
                # licence to RETRY a send, and a receiver that would silently
                # drop the id cannot dedupe that retry -- so an owner that does
                # not take the keyword must not advertise it.
                + ([PEER_MESSAGE_ID_CAPABILITY] if receives_message_id(handle) else [])
                # A MESH ``send`` MAY USE THE MAILBOX, gated on the handle that
                # can receive one at all: the dispatch below stamps the relayed
                # device on every remote ``peer_message``. See
                # ``MESH_PEER_MESSAGE_CAPABILITY`` for why the sender gates on it.
                + (
                    [MESH_PEER_MESSAGE_CAPABILITY]
                    if callable(getattr(handle, "receive_peer_message", None))
                    else []
                )
                # THE LIVE INBOX DRAIN, gated on the flag the runtime child sets
                # when it starts the watcher (``process._watch_live_inbox``): a
                # sender that sees it may queue a message to ``inbox.jsonl``
                # instead of refusing a busy owner, because this owner reads its
                # spool while it runs. Read at record construction, which is
                # after ``amain`` set the flag; a TUI host never sets it.
                + (
                    [LIVE_INBOX_CAPABILITY, INBOX_IMAGE_REFS_CAPABILITY]
                    if getattr(handle, "live_inbox_drain", False)
                    else []
                )
                # ADVERTISED UNCONDITIONALLY (revision 2, §2.3). The runtime can
                # always VERIFY an operator or device signature: the anchor is a
                # file it reads, and the public half is all verification needs.
                # Deliberately NOT gated on the anchor being installed, which
                # would make a host mid-onboarding look like a host that cannot
                # accept a signature at all — a client that then declined to ask
                # for a challenge would report "not supported" rather than "not
                # yet installed", and the refusal copy tells the reader to
                # install it. An uninstalled anchor fails the verification
                # (``signature_verdict`` returns False for a signature with no
                # anchor to place it against), which is the honest refusal.
                + [OPERATOR_SIGNATURE_CAPABILITY]
            ),
            # A runtime is born with no terminal watching it. Stamped at
            # construction rather than left to the first transition, because
            # the window before a viewer attaches is exactly when a detached
            # runtime is most interesting to look at.
            detached=True,
            # The heartbeat republishes this same dataclass, so the stamp
            # rides every rewrite without a second code path.
            version=build.version,
            native_provider_ids=native_chat_provider_ids(),
            source_ref=build.source_ref,
            # The tree THIS runtime imports from. Under the generation layout a
            # process belongs to exactly one generation and the record is where
            # that is written down; ``lop install prune`` reads it so a tree a
            # live session is still reading is never deleted. Resolved, so a
            # process launched through the pointer records the generation it
            # really got rather than the mutable path it came in through.
            install_root=process_install_root(),
            # The OS parent at publish. A lookup hint ONLY (see the field):
            # on Windows a venv ``Scripts\\python.exe`` is a redirector, so the
            # spawning process's Popen pid is this process's parent while the
            # record is keyed by this process's own pid. It can select the
            # minted capability as a candidate, never grant authority -- the
            # welcome handshake over that value still has to be proved.
            parent_pid=_parent_pid_for_record(),
        )
        # A resumed conversation has ALREADY run its turns under an earlier
        # process, and the record must say so from its FIRST publish. Until
        # the owner's first turn here, the bit would otherwise read False and
        # peers would treat a working session as a composer window (QA Q3:
        # after a terminal restart, `lop --resume <sid>` engaged a child whose
        # record said ``started=false``, making the idle session invisible to
        # broadcasts and degrading peer wakes to quiet notes until the owner
        # typed once). Seeded from the session's own durable transcript — the
        # same signal ``TuiSessionHandle.rebind`` uses — so a true ``/new``
        # (no message rows) still boots as the composer window.
        #
        # ``_session`` IS AN ATTRIBUTE ON SOME HANDLES AND A METHOD ON OTHERS,
        # and the difference is load-bearing rather than cosmetic. The owned
        # shapes (``ServingSessionHandle``, the exec handle) assign the Session
        # once, so ``getattr`` returns it; ``TuiSessionHandle._session`` is a
        # METHOD — the phone has to follow a ``/new``/``/resume`` swap, so the
        # TUI reads it per call. Probing only the attribute therefore bound a
        # function, read ``transcript_path`` off it, got ``None`` and reported
        # ``False`` for EVERY TUI window, including the very case this seed
        # exists for: a TUI booted on an existing conversation
        # (``lop --resume <sid>``, whose first session is adopted before any
        # ``rebind``) published ``started=false`` over hundreds of transcript
        # rows, and the peer gate then refused a send to it with a sentence
        # that was false about it (review round 1, F-1). Calling it is
        # GUARDED because a TUI whose session has not been bound yet raises
        # ``RuntimeError("session is still starting")``, and a runtime whose
        # handle cannot answer yet keeps the conservative False that its first
        # real turn corrects — the same direction as a reduced test host with
        # no session at all. Direct field writes, not ``set_record_started``:
        # nothing is published yet, and this is a derivation at birth, not the
        # per-turn signal.
        owned_session = getattr(handle, "_session", None)
        if callable(owned_session):
            try:
                owned_session = owned_session()
            except Exception:  # noqa: BLE001 — a boot that cannot answer yet is not an error
                owned_session = None
        try:
            # The DERIVATION is inside the guard too, not just the call. The
            # reader ends at ``durable_conversation_path``, which catches only
            # ``OSError``: a handle answering with something that is not a path
            # would raise ``TypeError`` straight out of this constructor. A
            # runtime that cannot boot is a far worse failure than one record
            # starting conservatively false until the owner's first turn.
            if owned_session is not None and has_durable_history(owned_session):
                self._started = True
                self._record.started = True
        except Exception:  # noqa: BLE001 — a host that cannot answer keeps the conservative False
            # WARNING, not debug (review round 3, N2): where this fires on a
            # RESUMED session the record publishes ``started=false`` over a
            # conversation that has run turns, which is the false-refusal shape
            # of the F-1 defect — a peer send to it is answered with "no user
            # message has been sent in it". Benign on a reduced host, and a
            # signal worth seeing when it is not.
            logger.warning(
                "could not read the resumed session's history at boot; " "publishing started=false",
                exc_info=True,
            )
        self._publisher: RecordPublisher | None = None
        #: The config dir this runtime was STARTED in, captured by ``start`` /
        #: ``start_in_process`` and handed to the publisher. The record path is
        #: ``<config dir>/run/mobile/<pid>.json``, so resolving it when the
        #: worker thread eventually reaches ``_serve`` lets a thread the OS did
        #: not schedule promptly publish into whatever directory is current by
        #: then — another session's, under a pid-keyed filename. Left as None
        #: until a start path runs, so a server that is never started keeps the
        #: publisher's own default.
        self._config_root: Path | None = None
        self._server: asyncio.AbstractServer | None = None
        #: F2: this runtime's app-attestation listener and table (macOS only;
        #: ``None`` elsewhere or when it could not bind). Read by the ask arms
        #: of ``_dispatch`` through ``getattr`` so test rigs that build a bare
        #: namespace in place of a server keep working.
        self._attest: Any = None
        #: The latest LOCAL attach prompt/steer frame: (command_id, sha256(text),
        #: text, monotonic arrival). A late signed-app attestation for THAT
        #: message upgrades the session record (``_on_operator_message_attested``:
        #: the app forwards the message first and attests asynchronously).
        self._operator_chat_prompt: tuple[str, str, str, float, int, int] | None = None
        #: Bumped by EVERY prompt/steer frame (all origins): a pending late
        #: attestation upgrade is valid only while its prompt's seq is current.
        self._operator_chat_seq: int = 0
        self._unsubscribe_events: Callable[[], None] | None = None
        # Strong references to the one event writer per subscribed client. A
        # bare create_task can be collected mid-flight, which drops frames.
        self._event_sends: set[asyncio.Task[None]] = set()
        #: Requests the reader loops have ADMITTED and not yet answered, and the
        #: event that fires when the count returns to zero. ``_shutdown_impl``
        #: waits on it so a reply the runtime has already admitted reaches its
        #: socket — see ``_await_in_flight_requests`` for why a shutdown can
        #: otherwise beat its own ack, and why the counter (rather than one
        #: long-lived Event) is what makes a later request wait on its own
        #: admission rather than on an older one's completion.
        self._in_flight_requests = 0
        self._in_flight_idle: asyncio.Event | None = None
        #: Frontend binds abandoned by a connection that died mid-bind, held
        #: until they land so their release callback can still fire (nothing
        #: awaits them any more — see ``_release_when_landed``).
        self._abandoned_binds: set[asyncio.Task[Any]] = set()
        # N authenticated connections keyed by id(writer): one daemon (a new
        # daemon dial evicts the old — that IS its reconnect story) plus up to
        # ATTACH_MAX_CLIENTS attach clients. A single _writer could not carry
        # the phone bridge and a follower terminal at once.
        self._clients: dict[int, _ClientConn] = {}
        # Only the optional early idle exit needs to exclude *raw* observers.
        # Its decision runs on the session thread, registration on this one.
        self._observer_lock = threading.Lock()
        self._idle_exit_fence = False
        #: WHEN A DESKTOP ATTACHMENT WAS LAST HEARD FROM, across sockets.
        #:
        #: THE SESSION-SCOPED HALF OF THE ATTACH FACT (docs/design/
        #: attached-interface-signal.md, "the transport-bound hole"). Every
        #: other desktop fact on this class is per-CONNECTION, so a drop
        #: erased it: the app was up, the pane was mounted, and between the
        #: socket closing and the bridge's re-dial landing the model was told
        #: "No interface is attached" — the exact lie this memory exists to
        #: stop (live incident 2026-09-25: drops at 09:14:46 and storms at
        #: 09:17:10-22 / 09:19:02-39, each coinciding with an injected
        #: detached block).
        #:
        #: RENEWED by every accepted ``desktop_watch`` op and CLEARED only by
        #: the explicit ``desktop_withdraw`` op; not cleared by a drop, not by
        #: a session swap, not by anything else. It is read by
        #: :meth:`attached_surfaces` ALONE — a stale memory must never keep a
        #: runtime resident, so ``attach_clients`` (the reaper), Tier B
        #: (``watching_surfaces``) and ``_desktop_visible`` do not read it.
        #:
        #: The window is the SAME ``DESKTOP_WATCH_LEASE_S`` the per-connection
        #: lease uses (45 s, ``session/runtime/types.py``) — not a second
        #: constant and not a wider window — so after the TTL with no
        #: heartbeat the answer is honest again. ``0.0`` is "never heard
        #: from", its own sentinel; every deliberate stop/retire path tears
        #: this runtime down and takes the memory with it, so no in-place
        #: clear exists beside the withdrawal op.
        self._desktop_attach_seen: float = 0.0
        #: In-flight ``_note_attended`` nudges, held so the loop's weak task
        #: reference cannot collect one mid-flight (R-3's re-arm half).
        self._attended_nudges: set[asyncio.Task[None]] = set()
        #: The attach connection that reserved an EXCLUSIVE move, or ``None``.
        #: Set on this loop in the same synchronous step that counts the other
        #: observers, so a viewer arriving after the count cannot be missed:
        #: ``_on_connection`` refuses a new attach while the fence is held. It
        #: is cleared on a definite refusal and left set once retirement
        #: commits, because a retiring runtime must not admit a facade that
        #: would then engage a successor from its own stale cwd.
        self._exclusive_move_fence: _ClientConn | None = None
        #: Whether the retirement LATCH has committed for this runtime. Read by
        #: the exclusive-move fence release: ``request_stop`` can raise after
        #: ``begin_retire`` has already committed, and that is precisely the
        #: state the retained fence exists for — the runtime is going away and a
        #: facade admitted now would engage the successor from its own cwd
        #: (review round 2, N6). Monotonic: a runtime never un-latches.
        self._retirement_committed = False
        #: The queued move's intent (design note §5.4), or ``None``. A FLAG,
        #: deliberately NOT ``_exclusive_move_fence`` above: the fence refuses
        #: attach admission, while the queued move's contract is the opposite
        #: — announce attached clients and hold a bounded window for them. Set
        #: by the ``queue_move`` op (this device's relay delivers it), cleared
        #: by the watcher when the record ends under it or the retirement
        #: commits. Runtime memory only, by design: the durable record is the
        #: relay-owned file, and a dead runtime's intent re-arms from it.
        self._queued_move: dict[str, Any] | None = None
        #: Whether the retire latch is currently HELD BY THIS WATCHER (step 3
        #: committed; step 4's claim not yet decided, step 6 not yet reached).
        #: Its whole job is the exception path in :meth:`_queued_move_watch`: a
        #: raise between the latch and the claim must RELEASE it, or a serving
        #: runtime refuses every admission for the rest of its process life —
        #: the same wedged state the cancel race exists to prevent, reached from
        #: the other direction (review round 1, F1).
        self._queued_move_latched = False
        #: The watcher's last stage ("", "finishing", "paused", "retiring") —
        #: what the relay's delivery polls see in the ``queue_move`` reply.
        self._queued_move_stage = ""
        #: The request id of the cwd intent this runtime last saw ``queued``, so
        #: an expiry is announced for a request THIS process was holding and
        #: never for a days-old marker a boot happens to read. The hold itself is
        #: read from the marker, which is per request by construction — a memo
        #: here once carried one request's hold onto the next (agent review
        #: round 2, m-a).
        self._cwd_move_watched_request = ""
        #: The ``(request id, reason)`` of the last hold this runtime TRIED to
        #: announce. The marker's ``blocked_reason`` is the durable memo, but it
        #: is written only once the journal row landed, so a journal (or marker
        #: write) that keeps failing would otherwise be retried — repainted and
        #: re-logged — on every half-second tick. One attempt per reason per
        #: request per process; the next boot tries again. Cleared where the
        #: marker's own reason is cleared.
        self._cwd_move_hold_attempted: tuple[str, str] | None = None
        #: The (session id, cwd) pair ``_note_session_cwd`` last recorded durably.
        self._cwd_noted: tuple[str, str] | None = None
        #: The one watcher task, started on the first ``queue_move`` op.
        self._queued_move_task: asyncio.Task[None] | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._unsubscribe: Callable[[], None] | None = None
        self._closed = threading.Event()
        #: Publication latch state, set by ``_serve`` once its boot prologue has
        #: SETTLED — the record is on disk with its bound port, or the prologue
        #: failed and there will never be one. Guarded by ``_publication_lock``
        #: because the reader is the CALLER's thread and the writer is the
        #: runtime's own; see :meth:`wait_until_published` for why a caller needs
        #: either, and :meth:`_settle_publication` for why the waiters are
        #: ``PublicationGate``s rather than executor threads.
        self._publication_settled = False
        self._publication_gates: list[PublicationGate] = []
        self._publication_lock = threading.Lock()
        #: Loop-side wake for ``_closed``. Created ON the runtime loop by
        #: ``_closed_wait``, awaited there and set by ``_request_close`` from
        #: whatever thread latches the close, via ``call_soon_threadsafe`` — an
        #: ``asyncio.Event`` may not be touched from a foreign thread directly.
        #: ``None`` outside thread mode (nothing parks, so nothing to wake) and
        #: until ``_closed_wait`` publishes it; a close that lands first finds
        #: the latch already set and never parks at all.
        self._close_event: asyncio.Event | None = None
        self._push_scheduled = False
        #: A change landed while a push was already past its snapshot. That push
        #: cannot carry it, and on an idle session (an idle `/new`/`/resume`) no
        #: later event would schedule one, so the record waited for the 15 s
        #: heartbeat. Set by ``_push_soon``; spent by ``_push_later``'s finally.
        self._push_dirty = False
        # One warning per contiguous run of oversized frames, not one per
        # frame: a busy session repaints ~30x/s and a per-frame warning is the
        # log flood the cap exists to prevent. Reset when a frame fits again.
        self._frame_cap_warned = False
        #: Frontend binds whose connection went away MID-BIND, held until they
        #: land so their registration can be released — see
        #: ``_release_when_landed``. Nothing else awaits these tasks, and an
        #: unreferenced task can be collected mid-flight, in which case its
        #: release never fires and the session keeps a subscriber for the life of
        #: the process.
        self._abandoned_binds: set[asyncio.Task[Any]] = set()
        # The delayed repaint must be owned like the heartbeat. A bare task can
        # still be sleeping when close tears down the runtime loop, producing
        # an orphan warning and proving teardown returned before its work ended.
        self._push_task: asyncio.Task[None] | None = None
        # Post-reply reconciliation must not hold the switch ordering lane.
        # One owned, dirty-coalesced worker prevents overlapping roster scans;
        # the revision also invalidates repaints built before a newer switch.
        self._switch_refresh_task: asyncio.Task[None] | None = None
        self._switch_refresh_dirty = False
        #: Switches acked ``queued`` (``defer_ok``) whose body is still waiting
        #: for the session loop. Held at SERVER level, not on the connection:
        #: a queued switch is a promise made to the user, and the desktop drops
        #: and redials its socket freely, so the socket closing must not unpick
        #: it. Drained by cancellation in ``_shutdown_impl`` only. See
        #: ``_run_deferrable_switch``.
        self._deferred_switches: set[asyncio.Task[None]] = set()
        self._switch_revision = 0
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._attention_task: asyncio.Task[None] | None = None
        # Shutdown is represented by one owner-loop task so synchronous close,
        # awaited close, and the thread runner can converge without cancelling
        # loop-owned objects from whichever thread happened to request teardown.
        self._shutdown_task: asyncio.Task[None] | None = None
        # -- front-end accounting (the child reaper's inputs, §4) --------------
        # Phone SSE watchers, fed by the daemon's watch/unwatch pushes. Floored
        # at 0: a daemon restart redials without unwatching, and a counter that
        # went negative would read as "watchers" to an == 0 check forever.
        #
        # READ THIS BEFORE YOU TOUCH THE COUNTER. It is SERVER-GLOBAL state
        # mutated from THREE per-connection contexts, and that mismatch — not
        # any one line — is what has produced four separate defects in this
        # predicate across four review rounds:
        #
        #   1. removal          `_drop_client` never released a dead daemon's
        #                       count, so a phantom viewer suppressed toasts
        #                       forever (R5).
        #   2. second removal   `_drop_client` is documented to run TWICE on
        #                       one connection; an unconditional release on the
        #                       late call wiped the REPLACEMENT's live count
        #                       (R7).
        #   3. request          a `watch`/`unwatch` buffered behind a parked op
        #                       still arrives after its connection is evicted,
        #                       because closing the writer does not stop the
        #                       `StreamReader` (R8) — and an `attach` client's
        #                       `watch` incremented a count only a `daemon`
        #                       drop could clear (R9).
        #
        # Every instance failed the same way: the count outlives, or is stolen
        # from, the connection it describes. Each is now defended separately,
        # which is why three guards say "is this connection still registered?"
        # in three places.
        #
        # THE DURABLE FIX IS STRUCTURAL, and deliberately not taken here: hold
        # the count on `_ClientConn` and fold over the live registry, exactly
        # as `watching_surfaces` already does for `attach` clients. A dropped
        # connection then removes its own contribution BY CONSTRUCTION — no
        # zeroing, no registry guards, and every one of these spellings becomes
        # unrepresentable rather than separately defended. It was scoped out of
        # this release as too large for a review round; do it before adding a
        # fourth mutation site, not after the fifth defect.
        self.phone_watchers: int = 0
        # Latched True on the first watch/unwatch EVER received. Until then
        # watcher count is UNKNOWN (an old daemon never sends the ops), and
        # unknown must be treated as "present" — a new child under an old
        # daemon must not reap a session a phone is actively watching. The
        # latch never resets: once a watch-capable daemon has spoken, absence
        # of the op means absence of watchers.
        self.watch_supported: bool = False

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Bind the listener, publish the record, start the heartbeat and the
        event feed — on a dedicated thread with its own loop. Idempotent.

        This is the path for EVERY kind whose session lives in this process:
        the TUI (which started here because Textual owns its loop) and, since
        the serving plane was decoupled from the workload, the daemon and exec
        children too (:func:`process.amain`, ``exec_control``). Their callers
        owe a :meth:`wait_until_published` before reading the record.
        """
        if self._thread is not None:
            return
        # PIN THE DISCOVERY DIRECTORY HERE, at the moment the caller asks this
        # runtime to announce itself. ``start`` only hands the work to a thread,
        # so this is the last point at which the answer is still the caller's:
        # a runner loaded enough to delay that thread past ``start``'s return
        # (and past the runtime's own ``close``, whose join is bounded) had
        # ``_serve`` create its publisher against a config dir the process had
        # already moved on from, publishing — and then deleting — a record in
        # a directory this runtime never started in. See
        # ``RecordPublisher.__init__`` for the other half of this invariant.
        self._config_root = config_dir()
        # The thread name is a runtime-observable diagnostic (py-spy, thread
        # dumps, `ps -M`) and deliberately keeps its mobile-era spelling: this
        # move changes no behaviour, and renaming it would silently invalidate
        # anyone's saved grep. Rename it only alongside RUN_DIRNAME, if ever.
        self._thread = threading.Thread(target=self._run, name="lop-mobile-registrant", daemon=True)
        self._thread.start()

    async def start_in_process(self) -> None:
        """The same startup as :meth:`start` but on the CALLER'S running loop.

        For a host whose session already lives on that loop and which is not a
        daemon or exec child: an in-process TUI host, ``lop serve``'s reload
        worker, a test. Those two kinds USED to choose this path, and reversing
        that choice is the whole of this change — the docstring here read "a
        second loop would force every handle call through a cross-thread hop for
        no benefit", which was measured and is wrong: the hop IS the benefit,
        because in process one synchronous step of a turn parks the listener,
        the welcome, ``ping`` and the heartbeat together, so a working session
        reads as ``wedged`` and a fresh dial is never served. See
        :func:`process.amain` for the readings.

        Kept rather than deleted, deliberately: the TUI's and the suite's
        in-process hosts are real, and the two modes share ``_serve`` so this
        is a caller-side choice rather than a second implementation.
        """
        if self._server is not None:
            return
        # The pin is LOAD-BEARING on this path too, not defence in depth:
        # `_serve` reaches its first yield — `await asyncio.start_server` —
        # BEFORE it builds the publisher, so a config dir that moves while this
        # await is suspended is otherwise resolved by `RecordPublisher` inside
        # `_serve`, and the record lands in a directory this runtime never
        # started in. (The caller-visible half of the same rule is
        # `RuntimeServer.record_path`.)
        self._config_root = config_dir()
        self._loop = asyncio.get_running_loop()
        await self._serve()

    async def wait_until_published(self, *, timeout: float = _PUBLISH_WAIT_TIMEOUT_S) -> bool:
        """Wait for :meth:`start`'s record, and answer whether it exists.

        ``start()`` only HANDS the work to a thread. Everything the record
        carries — the listener's port above all — is stamped on that thread, so
        a caller that reads ``record.control_port`` (or ``record_path``) on the
        next line reads the constructor's ``0`` and names a file nothing has
        written. That is not theoretical: ``exec_control.start_exec_control``
        builds the endpoint line a SUPERVISOR is handed from exactly those two
        fields, and the line exists so a supervisor can find this session —
        ``port=0`` plus a record path that may not exist breaks the one thing
        it is for. ``process.amain`` reads the record less eagerly (its parent
        polls ``launch.py``'s wait-for-record loop), but it asks for the same
        ordering and gets it from the same call rather than from a second
        convention.

        Returns True when the record was published, False when the boot
        prologue settled without publishing (a bind failure) or the bound
        expired. The two are ONE answer on purpose: both mean "there is no
        control surface to talk to", and a caller that needs to tell them apart
        has the runtime's own log for it.

        IT SETTLES AT THE END OF THE BOOT PROLOGUE, not at the instant the
        record lands, and that is a deliberately stronger guarantee: by the time
        this returns on the success path the boot registrations have come back
        from the session's loop and the heartbeat has been started. "The record
        exists" is not the same claim — a caller released at publication could
        hand the loop straight to a turn, starving the registration hop that
        ``_serve`` is still awaiting, and the runtime would publish a record and
        then never beat (measured: `wedged` at t=46 s with no client attached,
        i.e. the defect this change removes). ``_serve`` states the ordering
        where it is enforced.

        THE WAIT COSTS NO THREAD, which is a correction rather than a nicety.
        The obvious spelling — ``asyncio.to_thread(settled.wait, timeout)`` on a
        ``threading.Event`` — was measured at fleet depth and left a SECOND
        thread parked in the loop's default executor for the life of the
        process: 12 runtimes went from 1 thread each to 3, not 2, which is
        exactly the per-runtime cost §5.2 of the audit exists to watch. A
        ``PublicationGate`` binds the WAITER's loop and hops the open onto it
        with ``call_soon_threadsafe`` — the same class the deferred MCP wiring
        already uses for this exact cross-thread latch — so the wait is one
        parked coroutine and no thread at all. It is awaited here with
        ``asyncio.wait_for``, so a runtime that never publishes cannot park its
        caller for the life of the process either.
        """
        gate: PublicationGate | None = None
        with self._publication_lock:
            # Registered under the lock, and the settle path CLEARS the list
            # under the same lock, so a gate handed over here is guaranteed to
            # be opened: there is no window in which the prologue settles
            # between this check and this append.
            if not self._publication_settled:
                gate = PublicationGate()
                self._publication_gates.append(gate)
        if gate is not None:
            try:
                await asyncio.wait_for(gate.wait(), timeout=timeout)
            except TimeoutError:
                # A TIMED-OUT WAITER TAKES ITS GATE BACK OUT. The settle path
                # clears the list wholesale, so a gate left behind here is not a
                # leak in the ordinary case — but it IS one on the timeout path
                # this branch exists for: a runtime whose prologue never settles
                # keeps the list it was never cleared from, and a host that
                # starts many runtimes that never publish walks a list of dead
                # gates on every one of them. Under the same lock, and only
                # while the latch is still closed, so a concurrent settle cannot
                # race the removal.
                with self._publication_lock:
                    if not self._publication_settled:
                        with contextlib.suppress(ValueError):
                            self._publication_gates.remove(gate)
                return False
        # ``_publisher`` is written on the runtime's own thread BEFORE the latch
        # settles, so a settled latch is a read of it that has already happened
        # — the latch is the synchronisation, not a hint.
        return self._publisher is not None

    def _settle_publication(self) -> None:
        """Open the publication latch, from the runtime's own loop."""
        # Open the publication latch, from the runtime's own loop.
        # Called on EVERY way out of ``_serve``'s boot prologue, a failed bind
        # included: a caller waiting here must be released by a runtime that will
        # never serve as well as by one that is about to, or it waits out its
        # whole bound for an answer ``_serve`` already has. Which of the two it
        # was is ``_publisher``'s business, not this latch's.
        # The gates are taken OUT of the list under the lock before they are
        # opened, so a second settle (a re-entered prologue cannot happen today,
        # but a latch that only works once is a latch nobody can reuse) cannot
        # open them twice, and a late waiter cannot be added to a list no one will
        # walk again.
        with self._publication_lock:
            self._publication_settled = True
            gates, self._publication_gates = self._publication_gates, []
        for gate in gates:
            gate.set()

    def announce_stop(self) -> None:
        """Tell every attached viewer this session is ending DELIBERATELY.

        THE single emitter of the ``stopping`` frame, called by both triggers:
        the control-op path (a peer's ``lop stop``, another TUI's
        ``/stop all``) and the owner's own bare ``/stop``, which runs its
        teardown locally and never dispatches an op. Round 3 found that second
        route silent, so a follower watching an owner that stopped itself saw
        a plain EOF and took over the session the user had just ended — U2-4
        surviving on a different path.

        Must be called BEFORE the teardown that closes these sockets. Safe
        twice: a viewer reads the frame only as "the disconnect coming next
        is deliberate", so a duplicate is a no-op.

        There is deliberately no on-disk fallback. A wakeless session has no
        wake-index entry at all (``write_entry`` removes the file when a
        session has no schedules), so the wire is the only channel covering
        every session — which is why the marker approach was dropped.

        Safe from any thread, like :meth:`close`, and best-effort by
        contract: a viewer that never receives it degrades to the pre-round-2
        behaviour, which is strictly better than a stop failing because one
        socket was slow.
        """
        if self._closed.is_set():
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        frame = {"op": "stopping", "session_id": self._record.session_id}
        if self._on_runtime_loop():
            # An in-process runtime shares the TUI's loop, so the owner's own
            # /stop arrives HERE, from a synchronous caller whose very next
            # statement tears the sockets down. Awaiting a drain is therefore
            # not available and scheduling a task is too late — the teardown
            # would win the race. ``write`` is synchronous (it buffers into
            # the transport), and a transport closed afterwards still flushes
            # what it holds, so writing inline is what actually gets the frame
            # to the viewer ahead of the EOF it must explain.
            self._write_now(frame)
            return
        # The THREAD-HOSTED path, which is the one production takes: the TUI
        # hosts its registrant with `.start()`, and the caller is a coroutine
        # on the TUI's own event loop. Awaiting a drain here froze that loop
        # for up to two seconds against a viewer whose receive window was full
        # (round-4 MINOR-3, the #401 class) — on a path whose whole contract
        # is that announcing must never make a stop slower.
        #
        # The same reasoning the inline branch rests on applies once the write
        # is on the right thread: ``write`` only buffers, and a transport
        # closed afterwards still flushes what it holds. So hand the write to
        # the runtime's loop and wait only for it to have BEEN WRITTEN, with a
        # bound far below any user-perceptible pause. Missing that bound costs
        # a viewer its explanation, never the stop.
        written = threading.Event()

        def _write_and_signal() -> None:
            try:
                self._write_now(frame)
            finally:
                written.set()

        try:
            loop.call_soon_threadsafe(_write_and_signal)
        except RuntimeError:
            # Loop already closing: nothing is listening that could care.
            return
        if not written.wait(timeout=_ANNOUNCE_WRITE_TIMEOUT_S):
            logger.debug("stop announcement did not reach viewers before the teardown")

    async def announce_retiring(
        self,
        reason: str,
        *,
        to: str = "",
        draining: bool = False,
        leaving: str = "",
        checkpoint_id: str = "",
        cwd: str = "",
    ) -> None:
        """Tell attached viewers this runtime is leaving so a NEWER build can
        take its place — a planned refresh, not a stop and not a death.

        A sibling of :meth:`announce_stop` rather than a reuse of it, and that
        distinction is the whole point: a viewer that reads ``stopping`` parks
        in the stopped state and tells the user ``/resume`` reopens it, which
        is the wrong story for a runtime that retired only because
        ``lop-update`` ran. ``retiring`` says "a fresh runtime is owed; engage
        one" and the viewer does so eagerly (``AttachedSession._go_cold(refresh=
        True)``). Additive on the wire: an old viewer ignores the unknown op,
        sees the EOF, and runs its ordinary recovery (cold after 8 s) — the
        pre-refresh behaviour, so no ``PROTOCOL_VERSION`` bump.

        ``draining`` is the runtime's OWN verdict, and it is the only place
        that verdict can come from: it is True when the departure was
        committed while work was still in flight (:func:`process._begin_drain`
        announces and latches in one step, so everything after this frame is
        refused until the drain empties), False for the idle handover
        (:func:`process._refresh_for` and :meth:`_retire_if_pristine`), which
        leaves in about a second and refuses nothing. A viewer that must say
        something to the operator reads THIS field: asking itself instead asks
        a state that is already cold by the time it can look, which is how a
        notice meant for the drain ended up painted on every idle handover as
        well (QA round 3, Q-1).

        Sent to ATTACH clients only. The phone daemon's projection path stays
        byte-identical, and the daemon already handles owner exit by adopting
        the next record it sees.

        ``leaving`` is that same commit's OTHER rendering, and this method is
        where both are written — which is the reconciliation PR #1108 required.
        #1108 landed the drain on the runtime's side and made this frame's
        ``draining`` flag the authoritative word for the APP; this branch had
        added ``SessionRecord.leaving`` for the FLEET surfaces. Two renderings,
        one fact, so one writer: the flag stays authoritative for "is a drain in
        force", the phrase carries the trigger's own words for the surfaces an
        operator reads, and a caller cannot publish one without the other
        because the record is written here, before the frame goes out, from the
        same call that sends it. ``process._commit_to_leaving`` is the only
        caller that passes both.

        AND THE FRAME CARRIES THE PHRASE TOO, which is the half the phrase
        existed for and did not yet have (design round 3, D6). ``draining`` says
        only THAT a drain is in force; it cannot say WHICH trigger committed it,
        and the app's notice is a SENTENCE about the trigger — it promised a
        newer build, so a runtime terminated mid-turn told the operator it was
        switching to a build that does not exist and is not coming. The phrase
        is the same string the fleet surfaces print (``SessionRecord.leaving``,
        written two lines up), so both renderings of the commit leave this one
        method and a viewer that must speak can quote the trigger instead of
        inferring it. Additive like ``draining`` was — a runtime older than the
        key sends no ``leaving``, and its frame is read off the fields it DOES
        carry (``reason``/``to``: ``stale-build`` for the released build
        handover, ``shutdown-drain`` — ``process._SIGNAL_DRAIN_REASON`` — for the
        signal drain this branch added before it added this key). That reader is
        :func:`types.leaving_phrase_for_frame`, and it exists because the
        simpler rule — "no phrase means the build handover" — was true of every
        RELEASED runtime and false of this branch's own intermediate builds,
        which signal-drained into it (design round 4, D9; agent review round 4,
        MAJOR-1).

        Awaited (unlike ``announce_stop``) because its one caller is the
        reaper on the runtime's own loop, which has time to drain: the exit
        follows this frame, and a viewer that receives it late merely goes
        cold the slow way. ON that loop, not from anywhere: the send path below
        owns the loop's ``send_lock`` and the connections' writers, and
        ``_send_to`` refuses a foreign-loop caller outright rather than parking
        it forever — so this method HOPS, and a caller may now sit on either
        plane.

        THE HOP IS NEW, and it is a repair rather than a convenience. Its
        callers (``process._commit_to_leaving``, ``process._refresh_for``) run
        on the SESSION's loop — the reaper and the signal drain both do — which
        was the owner loop only while ``daemon``/``exec`` served in process.
        Once the serving plane moved to its own thread (``start()``), the send
        below met ``_send_to``'s foreign-loop refusal, and the refusal was
        SWALLOWED: ``_commit_to_leaving`` catches it at DEBUG ("a viewer that
        misses this goes cold the slow way"). Viewers would simply stop
        learning that a runtime was retiring, and the drain would proceed — the
        quietest possible failure, which is why the hop lives here rather than
        in a caller's discipline. ``announce_stop`` already carries this
        contract; the two announces now behave the same from any thread.
        """
        loop = self._loop
        if loop is not None and not loop.is_closed() and not self._on_runtime_loop():
            # Hop, never block: ``run_coroutine_threadsafe`` plus an awaited
            # ``wrap_future``, so the session's loop is not parked for as long
            # as the owner's is busy draining viewers. A caller with no owner
            # loop to hop to (a server that never started, and therefore has no
            # connections to reach) falls through to the body, which is what
            # that case did before this hop existed.
            await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(
                    self._announce_retiring_on_loop(
                        reason,
                        to=to,
                        draining=draining,
                        leaving=leaving,
                        checkpoint_id=checkpoint_id,
                        cwd=cwd,
                    ),
                    loop,
                )
            )
            return
        await self._announce_retiring_on_loop(
            reason,
            to=to,
            draining=draining,
            leaving=leaving,
            checkpoint_id=checkpoint_id,
            cwd=cwd,
        )

    async def _announce_retiring_on_loop(
        self,
        reason: str,
        *,
        to: str = "",
        draining: bool = False,
        leaving: str = "",
        checkpoint_id: str = "",
        cwd: str = "",
    ) -> None:
        """The retiring announcement, on the runtime's own loop.

        Split from :meth:`announce_retiring` — which carries the reasoning — so
        that exactly one place owns the thread question and the body below can
        assume it is where it must be, as ``announce_stop``'s caller does.
        """
        if self._closed.is_set():
            return
        if draining and leaving:
            # RECORD FIRST, FRAME SECOND, and they are one commit rather than
            # two publications of one fact (PR #1108 reconciliation). The frame's
            # ``draining`` flag is what the app paints its notice from at frame
            # receipt; ``SessionRecord.leaving`` is what the fleet surfaces read
            # (`lop sessions`, ``/info``, the catalogue, the stop ladder's
            # refusal). Writing the record here — inside the same call that
            # sends the flag, before the send — is what makes the two impossible
            # to disagree: every caller that announces a drain for the app has
            # already published the same drain for the fleet, and the only way
            # to send the frame is through this method.
            #
            # A caller that passes ``draining=True`` and no phrase has nothing
            # to publish (the fallback paths that never latched do exactly
            # that); a caller that passes a phrase without the flag announced no
            # drain and is ignored on purpose — the flag is the authority for
            # "is a drain in force".
            self.note_leaving(leaving)
        frame: dict[str, Any] = {
            "op": "retiring",
            "session_id": self._record.session_id,
            "reason": reason,
            "from": self._boot_build.label(),
            "to": to,
            "draining": bool(draining),
            # The checkpoint a successor may resume from, or "" — the
            # ready-to-resume signal for a coordinator driving a busy-turn
            # move. Additive on the wire like ``draining``: an older viewer
            # ignores the unknown key, and "" is exactly "no readable resume
            # record", which never advertises a continuation that cannot happen.
            "checkpoint_id": checkpoint_id,
            # ADDITIVE, like ``checkpoint_id``: the directory THIS departure is
            # a move TO, or "" for every departure that is not a move. A viewer
            # that does not know the key ignores it; a viewer that does adopts
            # it before it engages the successor (``attached._ensure_bound``),
            # so the successor is spawned in the directory the user asked for.
            "cwd": cwd,
            # The trigger's own words, for the sentence a viewer paints: see the
            # ``leaving`` paragraph above. ``""`` means THIS FRAME NAMED NO
            # TRIGGER — it is what every runtime older than this key sends, this
            # branch's own pre-D6 builds included, and the viewer answers it by
            # reading the ``reason``/``to`` above and only then falling back to a
            # sentence that is true of any drain (design round 4, D9). It is
            # deliberately not "the build handover": that reading painted a
            # signalled runtime with the build sentence (agent review round 4,
            # MAJOR-1).
            "leaving": leaving,
            # THE UPDATE WINDOW, additive like ``draining`` and ``leaving`` above,
            # and it is the key that makes an IDLE handover speakable at all: that
            # rung sends ``draining=False``, so before this key a viewer had
            # nothing to paint while the one handover that QUEUES messages was in
            # flight. ``""`` for every departure that is not a window, and for
            # every runtime older than this key.
            #
            # READ OFF THE RECORD rather than taken as an argument, and that is a
            # correction rather than a shortcut. A parameter here would be a second
            # copy of a field the server already holds, and — worse — a caller whose
            # ``announce_retiring`` predates the parameter would take a TypeError
            # inside the ``except Exception`` that guards a viewer's writer, so the
            # whole announcement would be swallowed by the failure path meant for
            # something else (measured: ``test_process_refresh``'s fake registrant
            # lost its only frame that way). The window is published on the record
            # BEFORE the announce — that ordering is the window's own contract — so
            # the record is the one place both ends can read it from.
            "updating": self._record.updating,
        }
        viewers = [conn for conn in list(self._clients.values()) if conn.kind == "attach"]
        await asyncio.gather(*(self._send_to(conn, frame) for conn in viewers))

    def _write_now(self, frame: dict[str, Any]) -> None:
        """Buffer one frame to every viewer without awaiting a drain."""
        # Buffer one frame to every viewer without awaiting a drain.
        # PRECONDITION: must run ON the runtime's event loop. Both callers
        # satisfy it — the in-process branch is already there, and the
        # thread-hosted branch hands this to the loop with
        # ``call_soon_threadsafe`` — and it is what makes skipping
        # ``conn.send_lock`` sound: no other coroutine can be mid-write at that
        # instant, so a partially-written frame is impossible, and taking the
        # lock would require awaiting, which the synchronous caller cannot do.
        # Called from any other thread the lock-free write would be unsafe
        # (round-4 NIT-2: the guarantee belongs to the call site, not the
        # method, and saying so is what stops the next reuse from breaking it).
        # This is the ONE write that does not go through :meth:`_send_to`, and it
        # may only stay that way because ``stopping`` is constant-size by
        # construction — a few hundred bytes regardless of session state.
        # ``retiring`` does NOT come through here: it carries free-text fields and
        # is sent via :meth:`_send_to`, under the ceiling, like everything else.
        # Reusing this for anything that can grow would put an unreadable line on
        # the wire with no ceiling in front of it.
        for conn in list(self._clients.values()):
            try:
                conn.writer.write(json.dumps(frame).encode() + b"\n")
            except Exception:  # noqa: BLE001 — announcing is best-effort
                logger.debug("stop announcement write failed", exc_info=True)

    def close(self) -> None:
        """Unpublish and shut down. Safe from any thread, safe twice.

        Thread-hosted runtimes are joined before returning. In-process hosts
        should prefer :meth:`aclose`; when ``close`` is called on their owning
        loop it schedules cleanup instead of deadlocking that loop waiting for
        itself.
        """
        self._request_close()
        loop = self._loop
        if self._thread is not None:
            # The thread runner observes the close latch and performs teardown
            # itself. Joining it is both simpler and race-free when close lands
            # while the thread is still publishing its loop reference.
            if threading.current_thread() is not self._thread:
                self._thread.join(timeout=2.0)
            return
        if loop is None or loop.is_closed():
            return
        if self._on_runtime_loop():
            self._ensure_shutdown_task()
            return
        shutdown = self._shutdown_on_loop()
        try:
            asyncio.run_coroutine_threadsafe(shutdown, loop).result(timeout=2.0)
        except RuntimeError:
            # run_coroutine_threadsafe does not consume the coroutine when the
            # loop wins the close race, so close it to avoid a false leak warning.
            shutdown.close()
            logger.debug("runtime loop exited during shutdown", exc_info=True)
        except TimeoutError:
            logger.debug("runtime shutdown did not finish before timeout", exc_info=True)

    async def aclose(self) -> None:
        """Await complete teardown on the owning loop.

        Repeated calls still join the original cleanup task; merely observing
        the cross-thread closed flag is not proof that loop-owned work ended.
        """
        self._request_close()
        if not self._on_runtime_loop():
            raise RuntimeError("RuntimeServer.aclose() must run on its owning event loop")
        await self._shutdown_on_loop()

    async def aclose_remote(self) -> None:
        """Tear down from a loop that does NOT own this runtime: a thread hop.

        :meth:`aclose` is deliberately owner-loop-only — it raises off that
        loop rather than parking a foreign caller forever — but the daemon and
        exec runtimes now publish and serve from their OWN thread
        (:meth:`start`), so their teardown callers are the SESSION's loop and
        the raise is a regression rather than a guard. It was already latent at
        all three call sites; one of them (``process._clean_exit``'s, which sits
        on the path that withdraws the boot record) does not wrap it, so the
        raise aborted the exit BEFORE the record was withdrawn — leaving a
        record for the reaper to read as a runtime that stopped without running
        its own exit ordering, which is exactly what that record is scanned as.

        :meth:`close` already carries every property this needs: synchronous,
        safe from any thread, safe twice, and bounded (a 2 s join of the
        runtime thread, and a bounded coroutine wait on the in-process path).
        Awaiting it off-loop is the whole of the difference.
        """
        await asyncio.to_thread(self.close)

    def _request_close(self) -> None:
        """Latch closure and detach the host feed exactly once."""
        if self._closed.is_set():
            return
        self._closed.set()
        # DROPPED FROM THE PROCESS INDEX FIRST: a tool call racing this shutdown
        # must find no consumer rather than a dead one, and the weak entry would
        # otherwise outlive the runtime for as long as its host holds it.
        self._unregister_queued_move_waker()
        self._wake_close_wait()
        if self._unsubscribe is not None:
            try:
                self._unsubscribe()
            except Exception:  # noqa: BLE001 — shutdown must not raise
                logger.debug("runtime unsubscribe failed", exc_info=True)
            self._unsubscribe = None
        if self._unsubscribe_events is not None:
            try:
                self._unsubscribe_events()
            except Exception:  # noqa: BLE001 — shutdown must not raise
                logger.debug("runtime event unsubscribe failed", exc_info=True)
            self._unsubscribe_events = None

    def _wake_close_wait(self) -> None:
        """Wake the thread-mode serve loop parked on its close event."""
        # Wake the thread-mode serve loop parked on its close event.
        # Safe from any thread, like every other caller of ``_request_close``:
        # ``call_soon_threadsafe`` is the only thread-safe way to touch another
        # loop's objects, and on the loop's own thread it merely schedules for the
        # next iteration. Both guards are load-bearing rather than defensive —
        # ``_close_event`` is None outside thread mode and until ``_closed_wait``
        # publishes it, and a loop that has already stopped raises ``RuntimeError``
        # from ``call_soon_threadsafe``. The 2.0 s join in ``close()`` covers both,
        # so this must never raise into a close.
        event = self._close_event
        loop = self._loop
        if event is None or loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(event.set)

    def _on_runtime_loop(self) -> bool:
        return self._loop is not None and _running_loop() is self._loop

    async def _handle_call_on_session_loop(
        self, call: Callable[..., Any], /, *args: Any, **kwargs: Any
    ) -> Any:
        """Run one SYNCHRONOUS handle call on the loop that owns the session."""
        # Run one SYNCHRONOUS handle call on the loop that owns the session.
        # The ``SessionHandle`` protocol has always specified this shape — *"every
        # method is awaited on the RUNTIME'S loop … the implementor guarantees any
        # hop the session needs"* — and ``ServingSessionHandle`` now keeps that
        # promise for its own asynchronous surface with ``@_on_session_loop``. A
        # ``def`` cannot: there is nowhere in a synchronous method to await, and
        # blocking on the other loop is exactly what this change forbids. So the
        # few ``def``s whose work belongs to the session's loop are hopped HERE,
        # by their caller, and this helper is the whole of that path:
        # * ``subscribe`` / ``subscribe_events`` — the two boot registrations,
        # whose bodies fold history and seed the projection's clocks and state;
        # * ``is_pristine`` / ``may_refresh`` / ``begin_retire`` / ``request_stop``
        # — the retire and kill-switch probes, where ``begin_retire`` in
        # particular is a latch whose value is that it commits in the same
        # synchronous step that checks, so it is hopped as ONE call rather than
        # sampled and then committed;
        # * ``has_admitted_command`` — the dedupe probe, which reads the
        # transcript;
        # * ``register_secret_redaction`` / ``cancel_subagents_count`` — the two
        # ``_dispatch`` arms that write session state. Added in review: the
        # first writes the redaction set the bash and eval redactors read, and
        # the second runs ``Session.cancel_subagents``, whose task creation and
        # loop-bound ``AsyncJobManager`` abort belong to the session's loop — on
        # the runtime's thread the cancel's execution ran on the wrong loop and
        # the manager swallowed its own cross-loop ``RuntimeError`` at WARNING
        # while the op still acked success. The completion the ``await task``
        # tracks is the manager's own, so what is lost is the caller's — the
        # count the user reads is not evidence the cancel ran where the job
        # lives.
        # ``reannounce_pending`` is the one named method that does NOT come
        # through here, deliberately: one of its four in-tree callers
        # (``_drop_client``) is synchronous, so it cannot await a hop, and it is a
        # read-then-NOTIFY whose notify path is the registrant's own
        # thread-safe-by-design callback surface (the same shape the TUI kind has
        # always used). See ``ServingSessionHandle.reannounce_pending``.
        # Hop, never block: ``run_coroutine_threadsafe`` plus ``await
        # asyncio.wrap_future`` — never ``.result()``, which would freeze the
        # runtime's loop for as long as the session's is busy and re-create the
        # coupling this whole change removes. An awaitable RESULT is awaited on
        # the session's loop too, so a caller may pass an ``async def`` handle
        # method (the TUI's ``request_stop`` is one) and receive its value.
        # A no-op in the two cases where there is nothing to hop: the caller is
        # already on the session's loop (an in-process host, where the note above
        # stays true), or the handle publishes no loop at all. That second case is
        # what keeps this additive — a handle that owns its own hopping (the TUI's,
        # which uses Textual's ``call_from_thread``) declares no ``session_loop``
        # and keeps the behaviour it shipped with, and a reduced test host is
        # driven inline exactly as before.
        loop = getattr(self._handle, "session_loop", None)
        if loop is None or loop.is_closed() or loop is _running_loop():
            # THE CLOSED-LOOP CASE RUNS INLINE, deliberately, and it is what
            # makes this helper and ``ServingSessionHandle._on_session_loop``
            # agree: ``run_coroutine_threadsafe`` raises ``Event loop is closed``
            # from the caller's side, which is a bare crash where the handle's
            # own refusal is what the dispatcher knows how to render. So a dead
            # loop takes the same path a handle without a loop takes — run it
            # here and let the handle refuse it.
            #
            # WHICH MEANS EVERY BODY REACHABLE THROUGH HERE MUST REFUSE, and that
            # is why the two ``def``s this helper hops for the ``_dispatch`` arms
            # call ``_check_loop_thread`` in their own bodies (review round 2,
            # MINOR-1 / QA Q4): a synchronous method cannot carry the decorator,
            # so without that call the closed-loop case executed the write on the
            # runtime's thread and acked success — the plane round 1 took these
            # two off. ``_resolve_pending`` carries one for the same reason (UX
            # U8): it is the body on the decorator half that touches the loop
            # itself, and its ``call_soon_threadsafe`` was raising the asyncio
            # internal in the middle of a gate tap.
            return await _maybe_await(call(*args, **kwargs))

        async def _invoke() -> Any:
            return await _maybe_await(call(*args, **kwargs))

        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_invoke(), loop))

    def _open_mcp_wiring_gate(self) -> None:
        """Tell the session's deferred MCP wiring that the record is published."""
        # Tell the session's deferred MCP wiring that the record is published.
        # The latch lives on the HANDLE (``ServingSessionHandle.
        # mcp_publication_gate``), read the same way this class reads every other
        # optional handle capability — ``subscribe_events``, ``refresh_attention``,
        # ``is_busy`` — so a handle that has none is inert rather than an error.
        # That covers every registrant constructed for a viewer or a test, and it
        # is why the gate is a handle attribute rather than a RuntimeServer
        # parameter: the runtime did not create the session and has no other
        # business naming its wiring.
        # WHAT THE LATCH IS, AND WHAT IT GUARANTEES: it is a
        # :class:`~local_operator.session.runtime.publication.PublicationGate`,
        # which binds the loop its waiting task runs on and hops with
        # ``call_soon_threadsafe`` when it is opened from anywhere else. So this
        # method is correct from the runtime's own thread (thread mode, via
        # ``start()``) as well as from the session's — the cross-thread case is
        # the latch's business rather than a caller's, which is the point of
        # using that class instead of a bare ``asyncio.Event``.
        # WHY IT EXISTS: the deferred wiring task's first instruction is a
        # synchronous import of the MCP SDK. A task starts at the loop's next free
        # instant, which in ``process.amain`` is the inbox drain BEFORE this
        # publisher runs, so on a machine with a server declared the import took
        # the loop for its full duration inside the pre-publication window and the
        # record waited behind it (measured +2.3 s, 14 of 14 runs). Setting the
        # latch here moves the wiring to the far side of publication, which is
        # what ``serving.spawn_owned_session`` states the design already promised.
        gate = getattr(self._handle, "mcp_publication_gate", None)
        if gate is not None:
            gate.set()

    # -- the runtime's own loop -----------------------------------------------

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        try:
            loop.run_until_complete(self._serve())
        except Exception:  # noqa: BLE001 — a dead runtime must not kill the host
            logger.warning("session runtime loop died", exc_info=True)
        finally:
            loop.close()

    def _on_operator_message_attested(self, session_id: str, request_id: str, digest: str) -> None:
        """A signed app just attested one operator chat message (possibly late).

        PROMPT-BEFORE-ATTESTATION ORDER: the desktop app forwards the message
        at once and attests asynchronously, so by the time this runs (from
        ``AttestService._frame_inner``, on the event loop) ``_dispatch`` may
        already have seen the prompt. Upgrade ONLY when the row names the SAME
        message the latest local operator prompt carried: same session, same
        ``command_id``/``request_id``, same text digest, and that prompt arrived
        within the attestation TTL. The row is then spent single-use
        (``consume_message``) and the handle is told the surface and proof for
        that exact text.

        A late attestation for an older request, or one that does not match the
        latest prompt, is left alone — NEVER consumed: it may belong to a
        prompt that has not arrived yet (then ``_attested_operator_chat`` spends
        it), and otherwise it simply expires.
        """
        try:
            latest = getattr(self, "_operator_chat_prompt", None)
            if latest is None:
                return
            command, latest_digest, text, arrived, wall_ms, seq = latest
            if str(session_id) != str(getattr(self._record, "session_id", "")):
                return
            if str(request_id) != command or str(digest) != latest_digest:
                return
            # R1-2b: a newer prompt/steer of ANY origin arrived since — the
            # attestation names an older message and must not upgrade anything
            # (and is left unconsumed to expire).
            if int(seq) != int(getattr(self, "_operator_chat_seq", 0)):
                return
            from local_operator.asks import app_attest
            from local_operator.asks import surfaces as _surfaces

            if time.monotonic() - float(arrived) > app_attest.ATTESTATION_TTL_S:
                return
            attest = getattr(self, "_attest", None)
            if attest is None:
                return
            if not attest.table.consume_message(session_id, request_id, digest):
                return
            note = getattr(getattr(self, "_handle", None), "note_operator_chat", None)
            if callable(note):
                # R1-2a: the ORIGINAL prompt's wall-clock time, never now.
                note(text, "desktop", _surfaces.APP_SIGNATURE_PROOF, at_ms=int(wall_ms))
        except Exception:  # noqa: BLE001 — a callback never breaks the attest path
            logger.debug("operator chat: could not upgrade from attestation", exc_info=True)

    async def _start_attest_listener(self) -> None:
        """Bind ``<config>/run/attest/<session_id>.sock`` on macOS (F2)."""
        # Bind ``<config>/run/attest/<session_id>.sock`` on macOS (F2).
        # The path is the app's dial contract (``app_attest.ATTEST_RUN_DIRNAME``),
        # pinned by ``test_the_runtime_binds_the_contract_path``.
        # Under this runtime's own config root (the one the record is published
        # in), so an isolated config never shares a listener with the operator's.
        # Any failure is logged and leaves ``_attest`` unset: answers then stamp
        # as they did before this listener existed, which is fail-closed.
        from local_operator.asks import app_attest

        if not app_attest.supported():
            return
        try:
            from local_operator.session.runtime.registry import run_dir

            # ``getattr``: a bare-namespace test rig driving this method carries
            # no callback, and then the prompt-before-attestation upgrade is
            # simply absent (the attestation-before-prompt consume still works).
            callback = getattr(self, "_on_operator_message_attested", None)
            on_message: Callable[[str, str, str], None] | None = (
                cast(Callable[[str, str, str], None], callback) if callable(callback) else None
            )
            service = app_attest.AttestService(
                str(self._record.session_id),
                on_message_attested=on_message,
            )
            attest_dir = run_dir(self._config_root, app_attest.ATTEST_RUN_DIRNAME)
            if await service.start(attest_dir) is not None:
                self._attest = service
        except Exception:  # noqa: BLE001 — additive, never a boot gate
            logger.warning("attest: listener not started", exc_info=True)

    async def _serve(self) -> None:
        # HOW STRONG THE CAPABILITY'S BOUNDARY IS ON THIS HOST, reported rather
        # than assumed, and reported HERE so every host says it exactly once (the
        # helper latches): on Linux with ``ptrace_scope=0`` and on Windows a
        # same-uid process can read this one's memory, so there the capability
        # raises the cost of the attack instead of closing it. See
        # ``harness/approval.operator_cap_guarantee`` and the residual section of
        # ``docs/design/approval-authority.md``.
        report_operator_authority()
        try:
            # Port 0: the OS picks; the record carries the number. Binding
            # loopback only is the security invariant of the whole design.
            self._server = await asyncio.start_server(
                self._on_connection, host="127.0.0.1", port=0, limit=_MAX_LINE_BYTES
            )
            port = self._server.sockets[0].getsockname()[1]
            self._record.control_port = port
            # Courier key push is LAZY, never scheduled at listen/boot: plain
            # local/TUI runtimes have no `lop mobile` daemon and must not touch
            # UDS sockets at boot. Daemon attach (`kind == "daemon"`) and later
            # triggers schedule it once a daemon is actually present.
            # F2: the app's signature-attestation listener, bound BEFORE the
            # record is published so a client that finds the record can dial
            # it. Additive and never a boot gate: without it desktop answers
            # stamp exactly as they did before (``asks/app_attest``).
            await self._start_attest_listener()
            # REGISTERED BEFORE PUBLICATION AND BEFORE THE WATCHER, so a tool
            # call that queues a move while this runtime is still coming up finds
            # it (see ``_HOSTED_RUNTIMES``): ``notify_move_queued`` then starts
            # the watcher itself, and the boot's own start below is idempotent.
            # A request that lands before this line is read from its durable
            # marker by that same boot start. Either way the watcher's first step
            # cannot run before the reconcile below: nothing between here and it
            # awaits, so the task (even one a notify created) waits for the loop.
            self._register_queued_move_waker()
            # INSTALL THE PUBLISHER BEFORE ITS RECORD CAN BE READ, and the
            # ordering is the guarantee rather than housekeeping: ``_republish``
            # no-ops while ``self._publisher`` is unset, so a record made
            # readable before the assignment (which the constructor's own
            # publish did) leaves a window where a write-through — a drain's
            # ``note_leaving``, a turn's ``set_record_started`` — lands on the
            # record object, no-ops against the attribute, and the readable
            # file keeps its pre-write state until the next 15 s heartbeat.
            # Thread preemption alone opens it, which is how the CI shards
            # flaked reading ``leaving == ''`` (test_cold_join_against_drain)
            # and ``started`` False (test_started_survives_the_republish);
            # reversing the order gives a reader the invariant the tests
            # assume — a readable record is one whose write-throughs land.
            publisher = RecordPublisher(
                self._record,
                self._config_root,
                defer_publish=True,
                # Every later write is asked for by an event loop (this one's
                # beat, the session's transitions), so none may run there.
                background=True,
            )
            self._publisher = publisher
            try:
                publisher.publish()
            except Exception:
                # A failed first publish must leave the boot exactly as the
                # constructor-native failure did — no publisher, so
                # ``wait_until_published`` still answers False — and no
                # readable record either. The record half is why the close is
                # here: a session thread's write-through can COMPLETE a
                # heartbeat while this publish is in flight, and without the
                # close that record outlives the rollback (nothing else
                # unlinks it — ``_shutdown_impl`` unpublishes only behind a
                # publisher, and thread mode swallows the raise). The close
                # serialises with the writes (``RecordPublisher.close``), so
                # it removes whatever raced it and refuses what comes after;
                # it is best-effort, so it cannot mask the original failure.
                # (agent review round 1, R1-1.)
                #
                # No reconcile ran, so a move intent keeps exactly the stage it
                # had: this runtime was never discoverable, so it observed
                # nothing.
                self._publisher = None
                publisher.close()
                raise
            # BOOT RECONCILIATION (best-effort), ONLY NOW THAT THIS RUNTIME IS
            # DISCOVERABLE: a move whose confirmation was lost is settled against
            # where THIS process actually booted, never reverted. ``committed``
            # means OBSERVED (``cwd_move.reconcile_move``) — a successor anyone
            # can find in the destination — so it may only be written behind
            # this pid's published record. Reconciling before the publish (as
            # this once did) let a reader see ``committed`` with no record for
            # the successor yet, and a first publish that then failed left the
            # move ``committed`` for a runtime nobody could ever find (CI,
            # v0.122.2: test_a_real_successor_boot_commits_the_move_and_nothing
            # _else_does). Still before the watcher starts and before any model
            # work: the watcher must read the settled stage, never act on a
            # ``queued`` request this very boot has already carried out.
            try:
                from pathlib import Path

                from local_operator.session import cwd_move

                # THE SESSION'S DIRECTORY, NOT THIS PROCESS'S, and the difference
                # is the whole check: ``launch._spawn_runtime`` passes no
                # ``cwd=``, so a successor starts where the ENGAGING host stood
                # and the directory the session actually uses rides
                # ``LOP_MOBILE_CHILD_CWD`` into the record. Reconcile against
                # ``Path.cwd()`` and the destination can never match — measured
                # against a real spawn (the branch's e2e cell): the successor's
                # record named the destination while the intent stayed `queued`
                # forever, i.e. no move could ever commit in production.
                cwd_move.reconcile_move(
                    Path(getattr(self, "_config_root", None) or config_dir()),
                    self._record.session_id,
                    effective_cwd=str(self._record.cwd or ""),
                )
            except Exception:  # noqa: BLE001 -- evidence must not block a boot
                logger.warning("session runtime: cwd-move boot reconcile skipped", exc_info=True)
            # The one move watcher; with no intent it reads a missing file and
            # does nothing.
            self._ensure_queued_move_watcher()
            # The record now names this runtime's cwd; the session's durable copy
            # follows it (``_note_session_cwd``) so it outlives this process.
            self._note_session_cwd(self._record.session_id, self._record.cwd)
            # BOTH BOOT REGISTRATIONS ARE PERFORMED ON THE SESSION'S LOOP. The
            # append itself is thread-tolerant, but the body of the same call is
            # not: ``subscribe`` folds the session's history, reconciles the
            # streaming flag and the clocks, and seeds the projection's state
            # (``ServingSessionHandle.subscribe``), all of which read and write
            # session state that belongs to the loop below. Under ``start()`` the
            # two planes have different loops, so each registration is hopped and
            # awaited here — one ``run_coroutine_threadsafe`` each, before the
            # first beat is written, which is also what makes the projection
            # correct from the first push rather than corrected by the first
            # event.
            #
            # INSIDE THE GUARDED PROLOGUE ON PURPOSE, and that is load-bearing
            # rather than tidy: the latch below is what a caller's
            # ``wait_until_published`` waits on, and the hop here WAITS ON THE
            # SESSION'S LOOP. Releasing the latch before this point would hand a
            # caller a runtime whose registrations are still in flight, so a
            # turn that blocks the session's loop immediately after boot —
            # exactly what the regression test does — could starve this hop
            # forever, and the runtime would then never start its heartbeat: the
            # serving plane would be up, the record published, and the beat
            # stale. Measured: that is a `wedged` reading at t=46 s with no
            # client attached, i.e. the defect this change exists to remove.
            # Coalesce the four boot registrations into ONE cross-thread hop on
            # the session loop (preserving exact order and per-step isolation)
            # instead of paying four sequential round-trips before publication.
            # Assign ``self._unsubscribe`` immediately once ``subscribe`` lands
            # (and clean it up on ``BaseException``) so cancellation during
            # steps 2-4 cannot leak the subscription.

            async def _register_on_session_loop() -> None:
                unsubscribe = await _maybe_await(self._handle.subscribe(self._schedule_push))
                self._unsubscribe = unsubscribe
                try:
                    # ONE RE-ARM PROBE PER BOOT, immediately after the fold
                    # subscription is live and inside the same guarded prologue.
                    # Probed, not required — a handle without the capability
                    # simply has no goal judge to re-arm.
                    rearm_goal_judge = getattr(self._handle, "rearm_goal_judge", None)
                    if self._goal_recovery_enabled and callable(rearm_goal_judge):
                        try:
                            await _maybe_await(rearm_goal_judge())
                        except Exception:  # noqa: BLE001 — additive, never a boot gate
                            logger.debug("goal judge re-arm probe failed", exc_info=True)
                    # AIDA'S SERVING-START TRIGGER DRAIN, probed like the judge
                    # above (see ``ServingSessionHandle.aida_reconcile_on_serve``).
                    aida_drain = getattr(self._handle, "aida_reconcile_on_serve", None)
                    if callable(aida_drain):
                        try:
                            await _maybe_await(aida_drain())
                        except Exception:  # noqa: BLE001 — additive, never a boot gate
                            logger.debug("aida serving-start reconcile failed", exc_info=True)
                    # v4: hosts that can serialize their event stream feed the
                    # relay. Probed, not required — a handle without the
                    # capability leaves attach clients on v3 projection-only
                    # behaviour, never broken.
                    subscribe_events = getattr(self._handle, "subscribe_events", None)
                    if callable(subscribe_events):
                        try:
                            subscribe = cast(
                                Callable[[Callable[[dict[str, Any]], None]], Callable[[], None]],
                                subscribe_events,
                            )
                            subscribe_kwargs: dict[str, Any] = {}
                            if _accepts_kw(subscribe, "inline_ui_sidecars"):
                                subscribe_kwargs["inline_ui_sidecars"] = True
                                if (
                                    INLINE_UI_PROVIDER_LOGIN_V1 in self._record.capabilities
                                    and _accepts_kw(subscribe, "inline_ui_provider_login")
                                ):
                                    subscribe_kwargs["inline_ui_provider_login"] = True
                                if (
                                    INLINE_UI_IMAGE_GRID_V1 in self._record.capabilities
                                    and _accepts_kw(subscribe, "inline_ui_image_grid")
                                ):
                                    subscribe_kwargs["inline_ui_image_grid"] = True
                            if _accepts_kw(subscribe, "has_viewers"):
                                subscribe_kwargs["has_viewers"] = self._has_order_viewers
                            self._unsubscribe_events = await _maybe_await(
                                subscribe(self._relay_event, **subscribe_kwargs)
                            )
                        except Exception:  # noqa: BLE001 — relay is additive, never a gate
                            logger.debug("event relay subscribe failed", exc_info=True)
                except BaseException:
                    self._unsubscribe = None
                    try:
                        unsubscribe()
                    except Exception:  # noqa: BLE001 — best-effort cleanup on unwind
                        logger.debug("subscribe cleanup on boot cancel failed", exc_info=True)
                    raise

            await self._handle_call_on_session_loop(_register_on_session_loop)
            heartbeat = asyncio.ensure_future(self._heartbeat_loop())
            self._heartbeat_task = heartbeat
            if hasattr(self._handle, "refresh_attention"):
                self._attention_task = asyncio.create_task(self._attention_loop())
        finally:
            # RELEASE THE DEFERRED MCP WIRING ON EVERY WAY OUT OF THIS PROLOGUE,
            # not only the happy one. The record is written by
            # ``RecordPublisher.publish()`` — from the constructor by default,
            # explicitly on this deferred boot path — so on the success path
            # this is genuinely post-publication; a bind that raises reaches
            # here too, and that case matters because ``_run`` (thread mode)
            # swallows the exception and the process lives on — with no record
            # and, without this, a latch shut for the session's life. MCP late
            # beats MCP never, and the release cannot mask the failure: the
            # exception still propagates.
            # See ``RuntimeServer._open_mcp_wiring_gate``.
            self._open_mcp_wiring_gate()
            # THE SERVING LATCH OPENS HERE, on every way out and in the same
            # place. On the success path the plane is genuinely serving by now —
            # the record is published, the registrations have returned from the
            # session's loop and the heartbeat has been started — which is the
            # stronger and more useful guarantee a ``start()`` caller needs; on
            # the failure path it means the callers stop waiting for a runtime
            # that is never coming up, and ``_publisher`` still tells the two
            # apart. See ``RuntimeServer._settle_publication``.
            self._settle_publication()
        if self._thread is not None:
            # Thread mode owns the loop: park here until closed. In-process
            # mode returns so the caller's loop keeps running its own work —
            # the caller then owns cancelling the heartbeat (close() does).
            await self._closed_wait()
            await self._shutdown_on_loop()

    async def _closed_wait(self) -> None:
        """Park until the close latch flips, woken by :meth:`_request_close`."""
        # Park until the close latch flips, woken by :meth:`_request_close`.
        # This used to re-check the latch on a 200 ms ``sleep``, so ``close()`` —
        # which joins this thread — inherited the remainder of whatever interval
        # it landed in as pure latency, on every close. The event is created HERE,
        # on the loop that awaits it, and published to the cross-thread writer
        # immediately before parking; a close that beat the publication has
        # already set ``_closed``, so the loop condition below is false and it
        # never parks. The timeout is the backstop, not the read path; see
        # ``_CLOSE_WAIT_BACKSTOP_S``.
        event = asyncio.Event()
        self._close_event = event
        while not self._closed.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(event.wait(), timeout=_CLOSE_WAIT_BACKSTOP_S)

    def _ensure_shutdown_task(self) -> asyncio.Task[None]:
        """Create the one teardown task; called only on the runtime loop."""
        task = self._shutdown_task
        if task is None:
            task = asyncio.create_task(self._shutdown_impl())
            self._shutdown_task = task
        return task

    async def _shutdown_on_loop(self) -> None:
        """Join idempotent teardown from a coroutine on the runtime loop."""
        await asyncio.shield(self._ensure_shutdown_task())

    def _admit_request(self) -> None:
        """Count one request as in flight. Called on the runtime's loop."""
        self._in_flight_requests += 1
        if self._in_flight_requests == 1:
            # A FRESH event per span, so a request admitted after an earlier one
            # finished waits on its OWN admission: an event that was left set
            # would make ``_await_in_flight_requests`` return immediately and
            # silently drop the guarantee it exists for.
            self._in_flight_idle = asyncio.Event()

    def _release_request(self) -> None:
        """Release one admitted request and wake the shutdown fence at zero."""
        self._in_flight_requests -= 1
        if not self._in_flight_requests and self._in_flight_idle is not None:
            self._in_flight_idle.set()

    async def _await_in_flight_requests(self) -> None:
        """Let admitted requests answer before the sockets they answer on close."""
        # Let admitted requests answer before the sockets they answer on close.
        # WHY THIS IS A FENCE AND NOT A COURTESY. The ``stop`` op is answered by a
        # host hook that tears its own runtime down: ``TuiSessionHandle.request_stop``
        # schedules the app's teardown, the teardown closes the registrant, and
        # :meth:`_shutdown_impl` drops every client — including the one waiting
        # for the ack of the op that is doing the stopping. Losing that race turns
        # a successful graceful stop into a client-side ``OwnerAckTimeout``, and
        # the ladder then escalates to the signal rung on a session that had
        # already ended politely. Measured on 2026-09-19 with a trace of
        # ``_send_to``/``_shutdown_impl``/``_drop_client``: the shutdown ran at
        # +1.035 s and dropped the connection with reason ``runtime shutdown``
        # BEFORE the ack was written, and the client read
        # ``ConnectionError('runtime closed the connection')``.
        # THE RACE IS NOT NEW — the guarantee was. Until ``mobile/tui_handle``
        # stopped blocking its own loop on the hop into Textual, the serving loop
        # was held by that hop for the whole dispatch, so the teardown (which
        # needs this loop to progress) could not overtake the ack. That was
        # accidental, and removing it was the point of the change; this restores
        # the guarantee deliberately, as the thing the runtime actually owes its
        # client: **a request it has admitted is answered before the socket
        # closes.**
        # BOUNDED, because what this waits for may be another thread's event loop
        # (a hop into Textual): a genuinely wedged app must not turn ``close``
        # into a hang. After the grace the shutdown proceeds and drops the
        # connection — the pre-existing behaviour — with a warning naming how many
        # requests were still open.
        # THE GRACE IS BOUNDED AGAINST THE CLIENT, NOT AGAINST THE CALLER, and
        # that distinction is the whole reason the two numbers differ. Every
        # client speaking to this socket gives a reply 15 s
        # (``attach_client.ACK_TIMEOUT_S``), so five seconds is what gets an ack
        # out while staying well inside its patience. A thread-hosted runtime's
        # own caller waits less — ``aclose_remote`` awaits ``close``, whose join
        # of the runtime thread is 2 s (``daemon=True``) — so THIS WAIT CAN
        # OUTLIVE THE CALLER THAT ASKED FOR THE SHUTDOWN, and that is safe rather
        # than an oversight: ``close`` already documents returning with the thread
        # still finishing its own teardown, the thread owns this fence, and what
        # the ack needs in order to land is the LOOP still running — not the
        # caller still waiting. Matching the grace to the join instead would trade
        # a live client's reply for the caller's tidiness. Measured in composition
        # (``aclose_remote`` → ``close``, a real thread-hosted runtime with one
        # admitted ``stop`` parked in its hook): a 1.5 s park — inside the grace —
        # has the caller return at 1.51 s with the ack already written and nothing
        # left in flight; a 6.0 s park — beyond both bounds — has the caller return
        # at its 2.00 s join while the fence runs on to its grace, warns, and then
        # proceeds to drop the connection. In that second case the parked op is
        # left to unwind on its own, exactly as it was before this fence existed
        # (``_dispatch_frame`` documents why op tasks are never cancelled), so the
        # composition costs nothing that was not already spent.
        idle = self._in_flight_idle
        if idle is None or not self._in_flight_requests:
            return
        try:
            await asyncio.wait_for(idle.wait(), timeout=_SHUTDOWN_REPLY_GRACE_S)
        except (asyncio.TimeoutError, TimeoutError):
            logger.warning(
                "session runtime: closing with %d request(s) still in flight; "
                "a reply may not reach its client",
                self._in_flight_requests,
            )

    async def _shutdown_impl(self) -> None:
        """Cancel and join every object owned by the runtime event loop."""
        # FIRST, and before anything else here touches a connection: a reply the
        # runtime has already admitted goes out. See
        # :meth:`_await_in_flight_requests` for the measured failure this
        # prevents (a ``stop`` whose ack lost a race with its own teardown) and
        # for why the wait is bounded.
        await self._await_in_flight_requests()
        await self._cancel_deferred_switches()
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
        if self._attention_task is not None:
            self._attention_task.cancel()
        if self._push_task is not None:
            self._push_task.cancel()
        if self._switch_refresh_task is not None:
            self._switch_refresh_task.cancel()
            await asyncio.gather(self._switch_refresh_task, return_exceptions=True)
            self._switch_refresh_task = None
        for task in list(self._event_sends):
            task.cancel()
        self._event_sends.clear()
        # THE MOVE WATCHER ENDS WITH THE RUNTIME, and is JOINED rather than left to
        # the loop's teardown. A cwd request asked for mid-turn keeps it polling
        # ("waiting") for as long as the host is busy, so a host that stops at the
        # end of that turn -- every `lop exec` -- closed its loop under a live
        # task: "Task was destroyed but it is pending!" on stderr, and, worse, a
        # watcher that could still be between its read and its write while
        # ``publish_queued_cwd_move_at_stop`` settles the same marker. Never the
        # current task: the watcher's own retirement must not cancel itself.
        watcher = self._queued_move_task
        if watcher is not None and not watcher.done() and watcher is not asyncio.current_task():
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        if self._server is not None:
            self._server.close()
        attest, self._attest = self._attest, None
        if attest is not None:
            await attest.close()
        clients = list(self._clients.values())
        for conn in clients:
            self._drop_client(conn, reason="runtime shutdown")
        await self._await_push_shutdown()
        heartbeat = self._heartbeat_task
        if heartbeat is not None:
            await asyncio.gather(heartbeat, return_exceptions=True)
            self._heartbeat_task = None
        if self._attention_task is not None:
            await asyncio.gather(self._attention_task, return_exceptions=True)
            self._attention_task = None
        self._cancel_location_courier_tasks()
        if self._server is not None:
            await self._server.wait_closed()
            self._server = None
        if clients:
            await asyncio.gather(
                *(conn.writer.wait_closed() for conn in clients), return_exceptions=True
            )
        # A SHIELDED BIND OUTLIVES ITS CONNECTION, deliberately: the shield is what
        # stops a cancel from aborting a registration halfway, so the bind is left
        # to land and its done-callback releases what it registered
        # (``_release_when_landed``). Give those a bounded chance to land BEFORE
        # the loop goes away — a task still pending at loop close is destroyed
        # with a warning, and its release never runs.
        #
        # THE RESIDUAL IS DISCLOSED RATHER THAN ARGUED AWAY: a bind parked on a
        # session loop that is itself stuck cannot be made to land, and it must
        # NOT be cancelled — cancelling it is the half-registered leak the shield
        # exists to prevent (#1327 round 1, F3), since a cancelled bind's
        # done-callback cannot tell whether a subscription got registered. So a
        # shutdown that races a STUCK session loop can still destroy one bind
        # pending and leave that one subscriber to the process's end. Bounded
        # here so the ordinary case — a bind in flight, the session's loop
        # healthy — always drains.
        await self._drain_abandoned_binds()
        if self._publisher is not None:
            self._publisher.close()
            self._publisher = None

    async def _cancel_deferred_switches(self) -> None:
        """Cancel switches still queued behind the session loop, and join them."""
        # Cancel switches still queued behind the session loop, and join them.
        # CANCELLED, NOT AWAITED. A queued switch is parked on a session loop that
        # is busy by definition (that is why it was queued), and shutdown cannot
        # wait out a turn step. Its client already holds the ``queued`` ack, so
        # nothing is left unanswered; the cancellation reaches the hop's remote
        # body (``serving._on_session_loop``'s documented propagation), so a
        # switch never lands on a session after its runtime has gone.
        pending = [task for task in self._deferred_switches if not task.done()]
        if not pending:
            return
        logger.info(
            "session runtime: cancelling %d queued settings switch(es) at shutdown",
            len(pending),
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self._deferred_switches.clear()

    async def _drain_abandoned_binds(self, timeout: float = _ABANDONED_BIND_DRAIN_S) -> None:
        """Let shielded binds land before the runtime's loop can disappear.

        WAITERS, NOT CANCELLERS, and that is the whole design: see the call site
        (and ``_release_when_landed``) for why a cancelled bind can leak the
        subscription it registered. Bounded, because this runs during shutdown
        and the loop a bind is waiting on may never answer.
        """
        pending = [task for task in self._abandoned_binds if not task.done()]
        if not pending:
            return
        _done, still = await asyncio.wait(pending, timeout=timeout)
        if still:
            logger.debug(
                "session runtime: %d frontend bind(s) still in flight at shutdown; each "
                "releases its subscription when it lands, or is dropped with the process",
                len(still),
            )

    async def _await_push_shutdown(self) -> None:
        """Join the coalesced repaint before its owning loop can disappear."""
        task = self._push_task
        if task is None:
            return
        await asyncio.gather(task, return_exceptions=True)
        if self._push_task is task:
            self._push_task = None
        self._push_scheduled = False
        self._push_dirty = False

    def wake_attention(self) -> None:
        """Wake :meth:`_attention_loop` promptly on an in-process attention change."""
        wake = getattr(self, "_attention_wake", None)
        if wake is not None:
            wake.set()

    async def _attention_loop(self) -> None:
        """Reconcile read receipts without making a liveness heartbeat a read."""
        previous: Any = None
        previous_rev: Any = None
        wake = getattr(self, "_attention_wake", None)
        if wake is None:
            wake = asyncio.Event()
            self._attention_wake = wake
        idle_s = 5.0
        while not self._closed.is_set():
            wake.clear()
            try:
                await asyncio.wait_for(wake.wait(), timeout=idle_s)
            except TimeoutError:
                pass
            if self._closed.is_set():
                return
            if not self._clients:
                continue
            try:
                rev: Any = None
                rev_fn = getattr(self._handle, "attention_revision", None)
                if callable(rev_fn):
                    rev = await asyncio.to_thread(rev_fn)
                    if rev is not None and rev == previous_rev and previous is not None:
                        continue
                state = await cast(Any, self._handle).refresh_attention()
                if rev is not None:
                    previous_rev = rev
                if state != previous:
                    previous = state
                    self._schedule_push()
            except Exception:
                logger.debug("runtime receipt reconciliation deferred", exc_info=True)

    async def _heartbeat_loop(self) -> None:
        # THE TWO MEASURED FACTS THIS BEAT PUBLISHES, and the clock they are
        # measured against: ``previous`` is (wall, this process's own CPU time)
        # as of the last beat, so the pair below separates a runtime that burned
        # its core from one the host descheduled. Both are read in-process — no
        # ``ps``/``lsof`` fork per tick, which is the lesson
        # ``control.py`` records at 201 forks per probe.
        previous = (time.monotonic(), time.process_time())
        while not self._closed.is_set():
            # THE WHOLE CYCLE IS GUARDED, INCLUDING THE STAMP, and this is the
            # previous change's own defect one plane over: ``_watch_stall_beats``
            # exists because a reporter that dies takes the plane's evidence with it
            # (the bound fires one deadline later on a healthy runtime, and a
            # ``faulthandler`` dump cannot show it — a dead TASK has no thread and no
            # frame). The WORKLOAD tick got that supervision in #1419; this tick, the
            # SERVING plane's only sign of life, was started as a bare
            # ``ensure_future`` and every statement before the record write below was
            # unguarded — so a raise from ``beat`` ended the serving plane's reporter
            # for the life of the process, with nothing observed, nothing logged and
            # nothing recorded. The dump would then show what an idle healthy process
            # shows, which is exactly the reading the census cannot settle.
            #
            # ``CancelledError`` IS NOT CAUGHT and needs no arm of its own: it is a
            # ``BaseException`` since 3.8, so a shutdown (``close`` cancels this task)
            # still propagates while everything else is logged, RECORDED through
            # ``note_tick_death`` — the instrument that names a dead reporter in the
            # dump — and left running. The tick is NOT re-stamped on the failure path,
            # deliberately: a stamp would claim this plane reported when it did not,
            # and the honest fail-safe is the one #1419 states — a plane whose
            # reporter is truly gone goes unreported and the bound fires on its
            # deadline, with the reason in the dump rather than one leg quietly
            # switched off.
            try:
                await asyncio.sleep(HEARTBEAT_INTERVAL_S)
                if self._closed.is_set():
                    return
                previous_wall, previous_cpu = previous
                moment = (time.monotonic(), time.process_time())
                lag_s, cpu_since_beat_s = moment[0] - previous_wall, moment[1] - previous_cpu
                previous = moment
                # PROGRESS, REPORTED TO THE STALL BOUND. This loop is the serving
                # plane's own sign of life, and it carries ONE stamp — the workload's
                # is its own (``process._beat_stall_watchdog``). The timer is
                # re-armed for the earliest of the two deadlines, so a tick here
                # cannot mask a parked workload loop; that is the whole point of
                # tracking them apart (see ``stall_watchdog``). Deliberately before
                # the record write below rather than after it: the bound must be
                # restarted by THIS LOOP HAVING RUN, not by the write having
                # succeeded — a failed write is self-healing and must not look like a
                # stall.
                stall_watchdog.beat(stall_watchdog.SERVING)
            except Exception:  # noqa: BLE001 — the guard's job is to keep the plane reported
                logger.warning(
                    "runtime heartbeat: the SERVING plane's tick failed; the loop keeps "
                    "running so the plane is still reported, and the death is recorded in "
                    "the stall dump",
                    exc_info=True,
                )
                # THROUGH THE TOTAL WRITE (``process._record_tick_death``'s sibling
                # contract): a raise from here would end the very supervision this arm
                # exists to keep, and this write reaches the dump's own path lookup.
                try:
                    stall_watchdog.note_tick_death(
                        stall_watchdog.SERVING,
                        "the serving plane's heartbeat raised; the loop continued, so the "
                        "plane is reported but this tick stamped nothing",
                    )
                except Exception:  # noqa: BLE001 — a diagnostic never ends a reporter
                    logger.debug("could not record the serving tick's death", exc_info=True)
                continue
            try:
                tick_goal_recovery = getattr(self._handle, "tick_goal_recovery", None)
                if self._goal_recovery_enabled and callable(tick_goal_recovery):
                    tick_goal_recovery()
                tick_aida_triggers = getattr(self._handle, "tick_aida_triggers", None)
                if callable(tick_aida_triggers):
                    tick_aida_triggers()
                # The FLOOR for the record's ``busy`` bit, not its fix: the
                # handle republishes at every turn boundary (the session's
                # ``on_turn_settled`` hook), and this only bounds how stale a
                # missed publish can get to one heartbeat. A 15 s-stale bit is
                # still wrong for the picker; it is right for a `lop sessions`
                # run hours later, which is the case the hook's absence cost.
                #
                # Reads the same predicate the handle publishes
                # (``is_conversationally_active``) rather than ``is_busy``:
                # this loop runs every 15 s forever, so a floor that disagreed
                # with the turn-boundary publisher would not merely be stale,
                # it would OVERWRITE the correct value within one heartbeat and
                # re-pin the spinner on every idle session holding a background
                # job. Falls back to ``is_busy`` only for a handle predating the
                # split, where the older answer is the only one available.
                probe = getattr(self._handle, "is_conversationally_active", None)
                if not callable(probe):
                    probe = getattr(self._handle, "is_busy", None)
                if callable(probe):
                    self.set_busy(bool(probe()))
                # The FLOOR for the subagent counts, for the same reason and
                # with the same hazard as ``busy`` directly above: this loop
                # runs forever, so it MUST read the same predicate the
                # transition publisher does (``subagent_counts`` on the
                # handle, which ``_publish_busy`` also calls) or it would
                # overwrite a correct value within one heartbeat instead of
                # merely bounding staleness. A handle that does not implement
                # the probe leaves the counts at ``None`` — unreported, which
                # is the honest answer and not a zero.
                waiting = getattr(self._handle, "waiting_on", None)
                if callable(waiting):
                    reported_wait = waiting()
                    if isinstance(reported_wait, int) and not isinstance(reported_wait, bool):
                        self.set_waiting(reported_wait)
                jobs = getattr(self._handle, "job_counts", None)
                if callable(jobs):
                    reported_jobs = jobs()
                    self.set_jobs(
                        reported_jobs
                        if isinstance(reported_jobs, int) and not isinstance(reported_jobs, bool)
                        else None
                    )
                counts = getattr(self._handle, "subagent_counts", None)
                if callable(counts):
                    # Shape-checked rather than unpacked blind: the probe is
                    # duck-typed off the handle, so a handle that answers with
                    # something else must leave the counts unreported instead
                    # of raising inside the loop that also refreshes the
                    # heartbeat — a heartbeat that stops is a runtime the whole
                    # fleet reads as wedged.
                    reported = counts()
                    if isinstance(reported, tuple) and len(reported) == 2:
                        self.set_subagents(reported[0], reported[1])
                # A dead renderer can leave its main-process socket alive.
                # Expiring the lease must reroute a parked gate even when no
                # TCP disconnect arrives to trigger the ordinary detach path.
                self._republish_detached()
                seed = self._handle.session_projection_seed
                # A cwd move or a /resume into another session changes the seed;
                # the beat that republishes it also updates the durable record.
                self._note_session_cwd(seed.session_id, seed.cwd)
                if self._publisher is not None:
                    self._publisher.heartbeat(
                        session_id=seed.session_id,
                        conversation_name=seed.conversation_name,
                        model_label=seed.model_label,
                        cwd=seed.cwd,
                        # Carried explicitly rather than trusted to survive on
                        # the record object: ``self._record is
                        # publisher.record`` today, so omitting it happens to
                        # work — but that identity is an implementation
                        # detail, and one rebuild or copied publish away from
                        # silently dropping the bit and making a working
                        # session broadcast-invisible.
                        started=self._started,
                        waiting_on=self._waiting_on,
                        jobs_running=self._jobs_running,
                        beat_lag_s=lag_s,
                        cpu_since_beat_s=cpu_since_beat_s,
                    )
            except Exception:  # noqa: BLE001 — a missed heartbeat is self-healing
                logger.debug("runtime heartbeat failed", exc_info=True)

    # -- connections -----------------------------------------------------------

    def _frontend_relay(self, conn: _ClientConn, token: int) -> Callable[[Any], None]:
        """A canonical-delta relay STAMPED with the bind generation it belongs to."""
        # A canonical-delta relay STAMPED with the bind generation it belongs to.
        # One factory for both bind attempts (on-loop and off-loop) so the two
        # cannot drift in what they put on the wire — the frame is built here, in
        # the only place that builds it.
        # The stamp is the whole mechanism behind ``_ClientConn.bind_token``: an
        # attach that outlives the grace is served off-loop, but the shielded
        # on-loop bind it abandoned still lands in the store and still calls this
        # callback. Its token is stale by then, so it returns early — without the
        # check the SAME connection would receive every delta twice, and a client
        # reading an exact-``+1`` stream treats a duplicate as a gap and redials.

        def on_update(update: Any) -> None:
            if conn.bind_token != token:
                return
            payload = update.model_dump(mode="json") if hasattr(update, "model_dump") else update
            self._relay_frontend_to(conn, payload, token)

        return on_update

    async def _bind_with_grace(
        self, bind_task: asyncio.Task[Any], *, grace: float | None = None
    ) -> Any | None:
        """The on-loop bind's subscription if it answers inside the grace, else ``None``."""
        # The on-loop bind's subscription if it answers inside the grace, else ``None``.
        # ``None`` means HAND OFF, never "failed": the caller binds off-loop
        # instead (``_serve_frontend_sync``), which is the whole point of the grace.
        # A genuine bind failure is NOT swallowed here — it is re-raised out of
        # ``bind_task.result()`` so the caller drops the connection exactly as it
        # always did.
        # A METHOD RATHER THAN AN INLINE ``wait_for`` because of the second exit.
        # ``wait_for`` expiring cancels the SHIELD it created, not the task it
        # shielded, so when the timeout's own callback runs before the shield's
        # completion callback the awaiting task is told the grace expired while
        # ``bind_task`` is ALREADY DONE and holding a live subscription. Handing off
        # there would bind this connection twice and then release the landed one,
        # and it would mark a HEALTHY owner window-less — the display window being
        # the one thing the on-loop path carries that the off-loop one cannot.
        # ``grace`` defaults to the window-requesting bound so direct callers
        # (and the race tests) keep the documented behaviour; the serving path
        # passes ``bind_grace`` chosen for this viewer.
        grace_s = _ONLOOP_BIND_GRACE_S if grace is None else grace
        try:
            return await asyncio.wait_for(asyncio.shield(bind_task), grace_s)
        except TimeoutError:
            if bind_task.done() and not bind_task.cancelled():
                return bind_task.result()
            return None

    async def _serve_frontend_sync(
        self,
        conn: _ClientConn,
        frame: dict[str, Any],
        subscribe_frontend: Callable[..., Any],
    ) -> None:
        """Bind one viewer and queue its canonical ``frontend_sync`` frame."""
        # Bind one viewer and queue its canonical ``frontend_sync`` frame.
        # A per-connection task rather than inline work in ``_on_connection``; the
        # reason it is deferred at all is at its creation site. It owns three
        # invariants:
        # * **The frame order is the frame order it always was.** Registration and
        # snapshot capture still happen atomically inside the handle call, the
        # sync frame is queued *before* ``frontend_ready`` opens, and every
        # update that lands while this task is in flight waits in
        # ``conn.frontend_pending`` — so a repaint cannot overtake the state it is
        # a delta against. The task changes WHEN the bind runs, never the
        # sequence of frames it produces.
        # * **A failed bind does not leave a half-open connection.** Inline, a raise
        # here escaped ``_on_connection`` — there is no caller to catch it, this is
        # a ``client_connected_cb`` — so asyncio logged it as an unhandled
        # exception in the callback while the connection stayed registered, never
        # read and never dropped. As a task it has an owner: the failure drops the
        # connection and releases its subscription.
        # * **A busy local owner does not hold the bind.** The on-loop bind is given
        # the bind grace (``_LOCAL_BIND_GRACE_S`` for a local window-less
        # viewer, ``_ONLOOP_BIND_GRACE_S`` for a window-requesting or remote
        # one); past it this task binds OFF-LOOP through
        # ``subscribe_frontend_nowait`` and queues the sync without a display
        # window. What that buys is the whole point of the path — measured 15.0 s
        # of control attach against a blocked owner, for a bind whose register
        # half never needed that loop at all. Negotiated remote history instead
        # keeps the owner-loop capture for a bounded wait: the windowless local
        # replay fallback is not valid on a different device's disk.
        # ``subscribe_frontend`` arrives as a PARAMETER, resolved and
        # capability-checked at the creation site: dropping a connection whose
        # handle cannot bind belongs on the connection path, where the socket still
        # exists to be closed, not inside a task. The off-loop capability is read
        # here instead, and its ABSENCE is not a refusal: a single-plane handle (the
        # TUI kind) simply keeps today's behaviour and waits the hop out.
        # Declared before the ``try`` so the failure path can hand the bind task
        # to ``_release_when_landed`` even when the raise happened before it was
        # created (a capability check, a sync-payload build).
        bind_task: asyncio.Task[Any] | None = None
        try:

            from local_operator.session.frontend_state import (
                FrontendSubscription,
                oversized_frame_report,
                sync_wire_payload,
            )
            from local_operator.session.history_window import (
                strip_audit_fields,
                strip_entry_time_fields,
                strip_input_metadata,
                strip_peer_cycle_fields,
                wire_payload,
            )

            window_requested = bool(frame.get("display_window")) and (
                "display-history-window-v1" in self._record.capabilities
            )
            # A local viewer that asked for no display window loses nothing by
            # the off-loop bind (it captures no loop-owned transcript), so it is
            # given the short local grace; a window-requesting or remote viewer
            # keeps the 100 ms on-loop bound.
            bind_grace = (
                _ONLOOP_BIND_GRACE_S
                if window_requested or conn.locality == "remote"
                else _LOCAL_BIND_GRACE_S
            )
            # Negotiated exactly like ``display_window``: the viewer opts in by
            # declaring the flag, and an older viewer that cannot name it never
            # receives the fields it would reject.
            conn.audit_history = bool(frame.get("display_history_audit")) and (
                "display-history-audit-v1" in self._record.capabilities
            )
            # Negotiated exactly like ``audit_history`` above: an older viewer
            # cannot name the flag, so it never receives ``entry_times`` — the
            # field its page model would reject.
            conn.entry_times = bool(frame.get("display_history_entry_times")) and (
                "display-history-entry-times-v1" in self._record.capabilities
            )
            conn.peer_cycle_records = bool(frame.get("display_history_peer_cycle_records")) and (
                "display-history-peer-cycle-records-v1" in self._record.capabilities
            )
            conn.journal_order = bool(frame.get("journal_order")) and (
                JOURNAL_ORDER_CAPABILITY in self._record.capabilities
            )
            # The input-metadata twin of the line above: a viewer built before
            # the carriage cannot name ``input_mode``, and one that does not
            # keeps every message-bearing frame shed of the two keys (see
            # ``_ClientConn.input_metadata``).
            conn.input_metadata = bool(frame.get("input_mode")) and (
                INPUT_MODE_CAPABILITY in self._record.capabilities
            )
            # The supplements twin: both halves of the gate, never the viewer's
            # word alone. ``is True``, not truthiness, on purpose: a declaration is
            # the JSON boolean, and a stray "false"/"0" string from a buggy client
            # must fail CLOSED (it would otherwise opt that viewer into an event
            # kind it may paint as unknown).
            conn.supplements = negotiated(
                self._record.capabilities, frame.get(SUPPLEMENTS_AUTH_FIELD) is True
            )

            # THE FRONTEND BIND IS A SESSION-LOOP CALL, for a stronger reason
            # than the two boot registrations: ``subscribe_frontend``'s first
            # act is ``refresh_from_session``, a PUBLISH that moves canonical
            # state and its sequence numbers, so running it on the runtime's
            # thread is a write to the publishing store from the wrong plane.
            # The handle's own seam takes care of it
            # (``@_on_session_loop``), so this call needs no hop of its own —
            # and deliberately has none, because two mechanisms for one hop is
            # how a later reader concludes that one of them is redundant and
            # removes the wrong one.
            #
            # It is also the one hop that can be SLOW, and what that slowness
            # costs is the viewer's canonical state and nothing else: this call
            # is made from ``_serve_frontend_sync``, a per-connection task, so
            # the connection is already in its reader loop and being served
            # while the hop is parked — and the accept, the heartbeat and every
            # other connection keep flowing for the same reason, because the
            # wait is on this task rather than on the runtime's loop.
            #
            # THE HOP IS BOUNDED NOW, BUT BY A FALLBACK TRIGGER RATHER THAN BY A
            # FAILURE BUDGET, and the difference is what keeps the old reasoning
            # intact. A budget belongs to a CALLER waiting for an answer; the only
            # caller here is a task nothing awaits, so letting the bind FAIL at a
            # deadline buys nothing and costs a live viewer its connection
            # (``mobile/tui_handle._on_app``'s unbounded branch carries that
            # measurement: a viewer dialled into a busy terminal was welcomed and
            # then killed at 10.01 s with ``owner exited`` while the app was
            # merely busy). Exceeding the bind grace therefore changes
            # WHO binds, never whether: past the grace this task binds off-loop
            # and the abandoned hop is released as it lands (``bind_token``, then
            # ``_release_when_landed``). A healthy owner answers in 4.7-5.0 ms
            # p50, far inside the grace, so the path taken there is unchanged.
            #
            # The seam is SINGLE for both handle shapes, and that is why no hop
            # is added here: ``ServingSessionHandle.subscribe_frontend`` carries
            # ``@_on_session_loop`` (daemon/exec), and the TUI handle hops
            # through its own ``_on_app`` — a handle that publishes no
            # ``session_loop`` is served inline by
            # ``_handle_call_on_session_loop``, so the TUI kind keeps the hop it
            # already had rather than gaining a second.
            async def bind(on_update: Callable[[Any], None]) -> Any:
                options = {}
                if window_requested:
                    options["display_window"] = True
                    if conn.inline_ui and _accepts_keyword(
                        subscribe_frontend, "inline_ui_sidecars"
                    ):
                        options["inline_ui_sidecars"] = True
                    if _provider_login_capable(conn) and _accepts_keyword(
                        subscribe_frontend, "inline_ui_provider_login"
                    ):
                        options.update(inline_ui_provider_login_opt_in(True))
                    if _image_grid_capable(conn) and _accepts_keyword(
                        subscribe_frontend, "inline_ui_image_grid"
                    ):
                        options.update(inline_ui_image_grid_opt_in(True))
                outcome = subscribe_frontend(on_update, **options)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
                return outcome

            # THE BIND IS NOT CANCELLABLE ONCE IT IS RUNNING. The subscription is
            # created INSIDE the awaited handle call — on the session's loop, one
            # message before the reply that carries it back here — so cancelling
            # this task mid-bind can land on either side of that registration.
            # Shielding lets it land, and the handler below releases what it
            # registered; with only one of the two halves a cancelled bind leaks a
            # subscriber the session keeps for the life of the process. That is
            # also what makes ``_drop_client``'s ordering — cancel this task, then
            # release the recorded subscription — safe rather than lucky.
            bind_task = asyncio.ensure_future(bind(self._frontend_relay(conn, conn.bind_token)))
            subscription: FrontendSubscription | None
            bind_started = time.perf_counter()
            try:
                subscription = await self._bind_with_grace(bind_task, grace=bind_grace)
            except asyncio.CancelledError:
                self._release_when_landed(bind_task)
                raise
            # The grace's own measurement, logged on both hand-off branches
            # below. It is what answers the design's rollout question — "is the
            # fallback firing on healthy owners?" — from a production log, since
            # a healthy owner answers in one digit of milliseconds (p50 4.7-5.0 ms
            # measured) and would never appear here at all.
            waited_ms = (time.perf_counter() - bind_started) * 1000.0
            if subscription is None and window_requested and conn.locality == "remote":
                # The local fast fallback intentionally has no display window.
                # A remote viewer has no truthful durable-replay alternative:
                # keep the original atomic snapshot/subscription, or fail this
                # connection honestly while the owner keeps running. Shielding
                # lets the existing failure/cancel cleanup release a late bind.
                try:
                    subscription = await asyncio.wait_for(
                        asyncio.shield(bind_task), _REMOTE_HISTORY_BIND_WAIT_S
                    )
                except asyncio.CancelledError:
                    self._release_when_landed(bind_task)
                    raise
            if subscription is None:
                bind_off_loop = getattr(self._handle, "subscribe_frontend_nowait", None)
                if not callable(bind_off_loop):
                    # A single-plane handle keeps today's behaviour: wait the hop
                    # out. The grace is then a delay and nothing else, which is
                    # the honest cost of the only handle that cannot be served
                    # this way (the TUI kind, whose subscribe goes through the
                    # app's own loop).
                    logger.info(
                        "session runtime: frontend bind for session %s missed the "
                        "%.0f ms on-loop grace (%.1f ms) and this handle has no "
                        "off-loop bind — waiting it out",
                        self._record.session_id,
                        bind_grace * 1000.0,
                        waited_ms,
                    )
                    subscription = await asyncio.shield(bind_task)
                else:
                    #: Counted as well as logged: the counter is the cheap signal
                    #: a status host can read, the line is the one a human greps.
                    self.frontend_off_loop_binds += 1
                    logger.info(
                        "session runtime: frontend bind for session %s missed the "
                        "%.0f ms on-loop grace (%.1f ms) — binding off the session "
                        "loop",
                        self._record.session_id,
                        bind_grace * 1000.0,
                        waited_ms,
                    )
                    # RETIRE THE ABANDONED ATTEMPT BEFORE IT REGISTERS. The bump
                    # makes every callback stamped before it (the parked on-loop
                    # bind's, when it lands) return early instead of relaying a
                    # second copy of every delta into this connection.
                    conn.bind_token += 1
                    # Retire buffered edges in the SAME synchronous step. The
                    # replacement atomic join's snapshot covers the old attempt;
                    # replaying its pending q after replacement sync q is a gap.
                    # Do this BEFORE joining: a new attempt's q+1 suffix must
                    # survive the unchanged sync-then-pending flush below.
                    conn.frontend_pending.clear()
                    # ...and its subscription is released as it lands. Registered
                    # BEFORE the off-loop call, not after: the released callback is
                    # attached to ``bind_task`` either way, and doing it first means
                    # a raise or a cancellation anywhere below cannot leave a
                    # subscription nobody will receive.
                    self._release_when_landed(bind_task)
                    # A SECOND ``frontend_sync`` MAY ARRIVE ON THIS CONNECTION
                    # LATER, and it is not this hand-off binding twice: a viewer
                    # rehydrates itself at turn end through its own
                    # ``frontend_sync`` RPC. What the token guard above rules out is
                    # a DUPLICATE DELTA STREAM, which is what the client's
                    # exact-``+1`` check reads as a gap (measured on the desk rig:
                    # ``sync_seqs`` 5 then 46 on one attach, contiguous throughout).
                    outcome = bind_off_loop(self._frontend_relay(conn, conn.bind_token))
                    if inspect.isawaitable(outcome):
                        outcome = await outcome
                    subscription = cast(FrontendSubscription, outcome)
            assert subscription is not None, "neither bind path produced a subscription"
            sync = subscription.sync
            # Trajectories are stripped here and re-fetched per job through
            # ``job_trajectory``; see ``sync_wire_payload`` for why the frame
            # cannot carry them.
            sync_payload = sync_wire_payload(
                sync,
                inline_ui_capable=conn.inline_ui,
                desktop=conn.surface == "desktop",
                **inline_ui_provider_login_opt_in(_provider_login_capable(conn)),
                **inline_ui_image_grid_opt_in(_image_grid_capable(conn)),
            )
            if not conn.inline_ui:
                sync_payload = _without_sync_inline_ui(sync_payload)
            sync_payload, original_sync_payload = partition_optional_carrier(sync_payload)
            served_window = _serve_peer_bounded_history(sync_payload, sync, conn.locality)
            # The sync frame carries the FIRST display page, so it is one of
            # the THREE places the audit fields reach the wire (the others are
            # the ``history_page`` and ``frontend_sync`` RPCs). All three strip
            # through the same helper; stripping in only some would produce a
            # viewer that attaches cleanly and then fails on its first scroll
            # or on its first post-append refresh.
            if isinstance(sync_payload.get("display_history"), dict):
                strip_audit_fields(
                    sync_payload["display_history"], audit_capable=conn.audit_history
                )
                strip_entry_time_fields(
                    sync_payload["display_history"], entry_times_capable=conn.entry_times
                )
                strip_peer_cycle_fields(
                    sync_payload["display_history"], peer_cycle_capable=conn.peer_cycle_records
                )
            # The message-level twin of the strip above, and it must walk both
            # carriers this payload has: the display page's messages AND the
            # snapshot's in-flight ``live_events`` seed, whose events serialize
            # the same message model. A pre-carriage viewer validates both.
            strip_input_metadata(sync_payload, input_capable=conn.input_metadata)
            conn.frontend_unsubscribe = subscription.unsubscribe
            # Registration and snapshot capture happened synchronously on the
            # authoritative loop. Mark ready only after queuing that snapshot;
            # later updates therefore cannot overtake it.
            sync_frame = {"op": "frontend_sync", "data": sync_payload}
            original_sync_frame = {**sync_frame, "data": original_sync_payload}
            # An oversized sync is unreadable, not merely large: the client's
            # readline raises and its pump dies, so the viewer waits out its
            # full sync timeout and then degrades to a cold session with no
            # roster and no todos. That looked exactly like a slow owner for
            # one release. Say so loudly and name the field responsible, so
            # the next unbounded list is one log line to find rather than a
            # profiling session.
            oversize = oversized_frame_report(sync_frame, _MAX_LINE_BYTES)
            if oversize is not None and sync.display_history is not None:
                # The budget covers the WHOLE frame, not just history. A busy
                # canonical state may leave too little room even for our page.
                # Request the existing exact local replay, never truncate prose.
                fallback = sync.display_history.model_copy(
                    update={
                        "status": "full_required",
                        "messages": [],
                        "durable_seed_ids": [],
                        "before_token": None,
                        "snapshot_token": None,
                        # A JOIN OVER ROWS THE PAGE NO LONGER CARRIES IS NOT A
                        # JOIN. `model_copy` keeps `entry_times` unless it is
                        # named here, so the fallback page would describe ids
                        # that are gone — a page whose map claims instants for
                        # rows nobody received. Blank it with the rows it maps.
                        "entry_times": {},
                        "peer_cycle_display_records": {"records": [], "status": "metadata_budget"},
                    }
                )
                sync_payload["display_history"] = wire_payload(
                    fallback,
                    audit_capable=conn.audit_history,
                    entry_times_capable=conn.entry_times,
                    peer_cycle_capable=conn.peer_cycle_records,
                )
                oversize = oversized_frame_report(sync_frame, _MAX_LINE_BYTES)
            if oversize is not None:
                # Still over the line limit even with the display window
                # reduced. Nothing more can be shed HERE, and the guarantee the
                # socket needs lives in ``_send_to``'s ceiling: it substitutes an
                # ``error`` frame naming the size instead of writing a line this
                # client cannot read (which used to kill its pump and cost the
                # user the whole session). Reported here as well because this is
                # where the field responsible is known — the next unbounded list
                # should cost one log line to find, not a profiling session.
                #
                # What follows is deliberately unchanged and deliberately not
                # prettier: the deltas queued below are applied against a base
                # that never arrived, so the client refuses the first one by its
                # own sequence rule (``attach_client`` raises "frontend state
                # gap") and goes cold at once. That is the honest end for
                # canonical state too large to send — fast, named, and no
                # different in effect from the dead socket it replaces.
                logger.error(
                    "session runtime: frontend_sync does not fit — %s — and will be "
                    "replaced by an error frame at the write",
                    oversize,
                )
            if oversize is None and conn.inline_ui:
                original_sync_frame = (
                    _fit_sync_history_inline_ui(
                        sync_frame,
                        served_window,
                        original_frame=original_sync_frame,
                        provider_login=_provider_login_capable(conn),
                        image_grid=_image_grid_capable(conn),
                    )
                    or original_sync_frame
                )
            if conn.surface == "desktop":
                # Retire covered slots before yielding to the write. Late
                # callbacks now see this same cut at admission, while the
                # suffix still waits behind the sync in producer FIFO order.
                conn.live_cut = sync.snapshot._live_ordinal
                conn.frontend_pending = [
                    suffix
                    for pending in conn.frontend_pending
                    if (suffix := pending.after(conn.live_cut)) is not None
                ]
            sync_frame = restore_optional_carrier(
                sync_frame,
                original_sync_frame,
                provider_login=_provider_login_capable(conn),
                image_grid=_image_grid_capable(conn),
                fits=lambda candidate: oversized_frame_report(candidate, _MAX_LINE_BYTES) is None,
            )
            await self._send_to(conn, sync_frame)
            conn.frontend_ready = True
            for pending in conn.frontend_pending:
                self._enqueue_client_frame(conn, pending.materialize())
            conn.frontend_pending.clear()
            if conn.wants_events:
                # Raw events ride the same FIFO as the canonical deltas and are
                # seeded by the sync frame just queued, so the gate opens only
                # now — a joiner must not receive transcript animation ahead of
                # the snapshot it animates.
                conn.events_ready = True
        except asyncio.CancelledError:
            # Cancellation is the connection going away (``_drop_client``), not a
            # bind failure: re-raise so the task settles as cancelled and the
            # subscription teardown stays in ``_drop_client``'s hands.
            raise
        except Exception as exc:  # noqa: BLE001 — one client's bind must not take the runtime down
            logger.warning(
                "session runtime: frontend bind failed for %s — dropping the connection",
                conn.surface,
                exc_info=True,
            )
            # A BIND THAT LANDS LATE STILL OWNS A SUBSCRIPTION (review round 2,
            # U7). The bind task is shielded, so a failure of THIS await does not
            # abort it: if it goes on to register a subscriber, that subscription
            # has no owner left to record it — the caller is unwinding — and the
            # session would keep pushing canonical state to it for the life of
            # the app. Measured on the timeout path this patch removes (BASELINE
            # subscribers = 2 → AFTER = 3, once per timed-out bind, compounding
            # with each redial). The same release the cancellation path uses
            # (F3) therefore runs here too: releasing a subscription nobody
            # received is always correct, and it makes the leak impossible by
            # construction rather than by the absence of a timeout.
            if bind_task is not None:
                self._release_when_landed(bind_task)
            # AND THE CLIENT IS TOLD WHAT HAPPENED (review round 2, U6). The
            # drop below closes a socket, and a closed socket reads to the far
            # side as "owner exited" — which is false and alarming: the process
            # is alive, this one connection could not be bound. Announced BEFORE
            # the drop, the same ordering ``stop``'s ``stopping`` frame uses and
            # for the same reason (there is no socket left afterwards); it is
            # additive on the wire, so an older client that does not know the op
            # falls back to exactly today's copy.
            await self._announce_bind_failure(conn, exc)
            self._drop_client(conn, reason="frontend bind failed")
        finally:
            # Opened by ``_on_connection`` before this task was created, and
            # cleared on every exit — including the drop above, where the
            # connection is gone and the gate no longer matters, and the
            # cancellation case, where ``_drop_client`` has already removed it.
            conn.frontend_sync_pending = False

    async def _announce_bind_failure(self, conn: _ClientConn, exc: BaseException) -> None:
        """Tell a viewer its connection could not be bound, before closing it."""
        # Tell a viewer its connection could not be bound, before closing it.
        # The frame is unsolicited (no ``req``) because the failure belongs to the
        # CONNECTION, not to a request: it is the same shape as the ``stopping``
        # and ``retiring`` announcements, and it is carried the same way — the
        # client turns it into the reason string it reports when the socket closes
        # moments later, so the person reads "owner could not prepare this
        # session's interface" instead of "owner exited".
        # Best-effort: a failure to announce must never stop the drop that
        # follows, and the send path drops the client itself when the write fails.
        # EVERYTHING HERE IS GUARDED (review M1 / QA Q1): the caller drops the
        # connection only after this returns, so a raise from rendering the
        # exception (a broken ``__str__``) or from the scrub would skip that
        # drop and leave the viewer on a dead, still-registered connection
        # until its 15 s sync timeout. Each step degrades instead of raising.
        message = self._bind_failure_message(exc)
        # REMOTE COORDINATORS WERE BLIND HERE (2026-11-12): the viewer dropped
        # this message and the traceback went only to the shared rotating
        # runtime.log, gone within minutes. The client now surfaces the message;
        # this keeps a durable per-session record on the owner as well. Written
        # before the announce so it exists even when the socket write fails.
        # ``_record_bind_failure`` never raises.
        self._record_bind_failure(conn, exc, message)
        try:
            await self._send_to(conn, {"op": "bind_failed", "message": message})
        except Exception:  # noqa: BLE001 — announcing is best-effort
            logger.debug("bind-failure announcement write failed", exc_info=True)

    def _bind_failure_message(self, exc: BaseException) -> str:
        """The redacted, clipped message a bind failure is announced with. Never raises.

        ``str(exc)`` can itself raise (an exception with bad args or a broken
        override); the type name then stands in, which still tells the viewer
        more than nothing. Should the scrub fail, the type name is sent too,
        never the unscrubbed text.
        """
        try:
            text = str(exc)
        except Exception:  # noqa: BLE001 — an unprintable exception still gets named
            logger.debug("bind-failure exception text unavailable", exc_info=True)
            return type(exc).__name__
        try:
            # Pre-clipped HEAD first (review m1): the scrub is linear in its
            # input and runs on the event loop — 1 MB held it ~0.2 s. Only the
            # first 400 characters survive the final clip anyway.
            return self._redacted_bind_failure_text(text[:_BIND_FAILURE_SCRUB_WINDOW])[:400]
        except Exception:  # noqa: BLE001 — fall back to a name, never to raw text
            logger.debug("bind-failure message scrub failed", exc_info=True)
            return type(exc).__name__

    def _redacted_bind_failure_text(self, text: str) -> str:
        """``text`` with known secret values and credential shapes masked."""
        # ``text`` with known secret values and credential shapes masked.
        # The exception text LEAVES THIS PROCESS (to a viewer, possibly on another
        # device) and lands on disk, so it gets the same side-effect-free passes
        # ``supplements._metadata_text`` uses: the runtime's retrieved-secret
        # ledger, then the shape scrubber. Not the session's tool-result redactor,
        # which also writes report rows into the transcript.
        import sys

        from local_operator.redaction_shapes import scrub_shapes

        safe = text
        runtime = sys.modules.get("local_operator.secrets.runtime")
        if runtime is not None:
            try:
                safe = runtime.scrub(safe)
            except Exception:  # noqa: BLE001 — the shape pass below still runs
                logger.debug("bind-failure secret scrub failed", exc_info=True)
        return scrub_shapes(safe)

    def _record_bind_failure(self, conn: _ClientConn, exc: BaseException, message: str) -> None:
        """Persist this bind failure beside ``runtime-exit.json`` (best-effort)."""
        try:
            import traceback
            from pathlib import Path

            from local_operator.session.runtime import journal

            session = getattr(self._handle, "_session", None)
            directory = getattr(getattr(session, "_transcript", None), "directory", None)
            if directory is None:
                return
            from local_operator.ansi import sanitize_prompt_line

            try:
                tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                # The TAIL is what the record keeps (the raising frame and the
                # exception line), so pre-clip to it before the on-loop scrub
                # (review m1), as the message pre-clips its head.
                tb = self._redacted_bind_failure_text(tb[-_BIND_FAILURE_SCRUB_WINDOW:])
            except Exception:  # noqa: BLE001 — keep the row; the traceback is a bonus
                logger.debug("bind-failure traceback render failed", exc_info=True)
                tb = ""
            journal.record_bind_failure(
                Path(directory),
                session_id=str(getattr(session, "session_id", "") or ""),
                exc_type=type(exc).__name__,
                # One line, control sequences stripped (QA Q2): a future reader
                # printing the record must not be repainted or line-forged by
                # it. The traceback stays multi-line by nature; its reader
                # must render it as a block.
                message=sanitize_prompt_line(message, limit=400),
                traceback_text=tb,
                surface=str(getattr(conn, "surface", "") or ""),
            )
        except Exception:  # noqa: BLE001 — an instrument never breaks the drop
            logger.debug("bind-failure record write failed", exc_info=True)

    def _release_when_landed(self, bind_task: asyncio.Task[Any]) -> None:
        """Release a bind's eventual subscription once nothing will receive it."""
        # Release a bind's eventual subscription once nothing will receive it.
        # Two callers, one contract. ``_drop_client`` cancels this connection's
        # bind task, and the reason a cancelled bind cannot leave a live subscriber
        # is STRUCTURAL rather than argued: the bind is shielded, so the cancel
        # cannot abort it half-registered (``_serve_frontend_sync``), and this runs
        # on the cancellation path to release whatever did register. The off-loop
        # fallback reaches here having SUPERSEDED the same bind (``conn.bind_token``)
        # — the shielded attempt still lands, and its subscription is just as
        # unreachable. ``_drop_client``'s ordering follows from it — cancel first,
        # then release the recorded subscription, so nothing is released twice.
        # A DONE-CALLBACK rather than an await, and the difference matters twice
        # over. ``_drop_client`` runs from the reader loop and from shutdown, so
        # awaiting the bind there would park the teardown — and the loop with it —
        # for as long as the abandoned hop takes, up to a whole hop budget, which is
        # exactly the coupling this change exists to remove. And a callback cannot be
        # skipped: a second cancellation racing the first would interrupt an await at
        # the moment the release has to happen, while a callback registered on the
        # task survives it.
        # The task is held in ``self._abandoned_binds`` until it lands, because
        # nothing else awaits it now: an unreferenced task can be collected
        # mid-flight, and then its release never fires.
        self._abandoned_binds.add(bind_task)

        def release(completed: asyncio.Task[Any]) -> None:
            self._abandoned_binds.discard(completed)
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                logger.debug("frontend bind failed after its connection went away", exc_info=error)
                return
            unsubscribe = getattr(completed.result(), "unsubscribe", None)
            if callable(unsubscribe):
                try:
                    unsubscribe()
                except Exception:  # noqa: BLE001 — connection cleanup must finish
                    logger.debug("late frontend unsubscribe failed", exc_info=True)

        bind_task.add_done_callback(release)

    async def _on_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """One control connection."""
        # One control connection. Auth is the first frame: ``{"key": ...}``
        # within a short deadline, constant-time compared. Anything else closes
        # without a reply — an open port that answers wrong keys with errors is
        # an oracle, however small.
        # Protocol v2 carries N connections: one ``daemon`` plus up to
        # ``ATTACH_MAX_CLIENTS`` ``attach`` followers. A new daemon dial still
        # REPLACES the old one (that is its reconnect story, preserved from the
        # single-writer era); a further attach dial past the cap evicts the
        # least-recently-seen attach client. Connection close is detected by
        # the reader loop's ``finally``; the cap only guards leaked-but-open
        # sockets liveness detection cannot see.
        peer = writer.get_extra_info("peername")
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            frame = json.loads(line.decode("utf-8", "replace"))
        except (TimeoutError, ValueError, UnicodeDecodeError):
            writer.close()
            return
        key = frame.get("key", "")
        if not isinstance(key, str) or not hmac.compare_digest(key, self._record.control_key):
            logger.warning("mobile control: rejected bad key from %s", peer)
            writer.close()
            return
        # Absent client field means daemon: an OLD daemon dialing a NEW
        # runtime must land on the class it always had, or every rolling
        # upgrade would demote the phone bridge to a follower.
        raw_kind = frame.get("client", "daemon")
        kind: ClientKind = "attach" if raw_kind == "attach" else "daemon"
        # ONLY THE EXACT EXPECTED VALUE TAKES THE LOCAL LANE (round 4, V4-2).
        # Absent is the pre-field default every client that exists today relies
        # on — the listener is loopback-only, so anything that dialed is on this
        # machine, and an old client that never heard of the field keeps the
        # behaviour it always had. The string ``"local"`` is what this repo's own
        # desktop router sends. Anything ELSE a client bothered to send — a typo,
        # ``""``, ``0``, ``"LOCAL"``, ``"loopback"`` — is read as RELAYED, because
        # ``local`` is now the WIDEST lane in the model (it types into the owner's
        # terminal): the old reading was ``"remote" if … else "local"``, which
        # handed every unrecognised spelling that lane, measured with a relayed
        # ``/move`` actually running. That is the fail-open shape rounds 1-3 closed
        # three times one layer down, so it is closed at the layer that PRODUCES the
        # value too. Nothing legitimate sends an unrecognised one: ``locality`` is
        # written only by a dialer (``mobile/daemon.py`` and ``network/dial.py``
        # hardcode ``"remote"``, ``dial.py``'s ``AUTH_FIELDS`` excludes it from a
        # caller-supplied ``auth`` dict), and the peer-link authorizer refuses a
        # frame claiming ``local`` (``network/authorizer.py``).
        raw_locality = frame.get("locality")
        locality: ClientLocality = (
            "local" if raw_locality is None or raw_locality == "local" else "remote"
        )
        # §3.3: the capabilities the dialling relay RESOLVED for the member it is
        # relaying for. Absent (every client that exists today, plus every local
        # dial) is the empty set, which leaves each gate below at the flat refusal
        # it has always applied.
        raw_caps = frame.get("capabilities")
        capabilities: frozenset[str] = (
            frozenset(str(item) for item in raw_caps)
            if isinstance(raw_caps, (list, tuple))
            else frozenset()
        )
        raw_peer = frame.get("peer")
        peer: dict[str, Any] = dict(raw_peer) if isinstance(raw_peer, dict) else {}
        # v4: only attach clients may subscribe to the raw event relay. The
        # daemon's projection path must stay byte-identical, so a daemon auth
        # carrying the flag (there is none today) is deliberately ignored.
        wants_events = kind == "attach" and bool(frame.get("events"))
        wants_frontend = kind == "attach" and bool(frame.get("frontend_state"))
        # The viewer's half of the cwd-move successor guarantee: only a client that
        # declares it will spawn the successor in the frame's ``cwd`` makes a move
        # retirable (see ``_ClientConn.cwd_adoption``). Absent is FALSE.
        cwd_adoption = kind == "attach" and bool(frame.get("cwd_adoption"))
        watch_gated_projections = kind == "daemon" and bool(frame.get("watch_gated_projections"))
        suppress_projections = kind == "attach" and bool(frame.get("suppress_projections"))
        # Which action-carrying receipts this client consumes itself. Parsed
        # ONCE here rather than per command: the answer cannot change for the
        # life of a connection. Absent (the common case today, and every
        # client built before the field) stays ``None`` so the completion path
        # can tell "did not declare" from "declared nothing" in the logs, even
        # though both admit. Advisory only — a malformed value degrades to
        # ``None`` and never refuses the connection, because a client that
        # cannot attach is strictly worse than one whose request gets run
        # twice-proof treatment it did not ask for.
        raw_consumers = frame.get("slash_consumers")
        slash_consumers: frozenset[str] | None = (
            frozenset(str(item) for item in raw_consumers)
            if isinstance(raw_consumers, (list, tuple))
            else None
        )
        # The client's half of the handshake (issue #1310). Only the SHAPE is
        # checked here — a nonce is not a credential, and an ill-shaped one
        # degrades to "this client asked for no handshake", which refuses rather
        # than admits. Nothing is remembered across connections.
        raw_nonce = frame.get("operator_nonce")
        client_nonce = raw_nonce if is_wire_hex(raw_nonce) else ""
        # The salt is minted per connection and only when there is a nonce to
        # bind it to: a connection that will never be offered a proof does not
        # need one minted.
        server_salt = operator_nonce() if client_nonce else ""
        # G6: only a RELAYED attach connection can be offered the relay proof —
        # the owner's relay is the only dialer that writes ``relay_nonce`` (and
        # always with ``locality: remote``). Same shape check as the operator
        # nonce; an ill-shaped one degrades to "no proof offered", i.e. unverified.
        raw_relay_nonce = frame.get("relay_nonce")
        relay_nonce = (
            raw_relay_nonce
            if kind == "attach" and locality == "remote" and is_wire_hex(raw_relay_nonce)
            else ""
        )
        relay_salt = mesh_origin.relay_nonce() if relay_nonce else ""
        # THE PAIRED-DEVICE DECLARATION (stage D). A relay says here that a phone
        # has been paired with THIS machine, and the runtime verifies the
        # certificate under the pinned anchor before it means anything — an
        # UNVERIFIED string changes no behaviour, so a forged one is refused
        # rather than denied service. Nothing crosses on it: the certificate is
        # public data, and the private half that could make it useful is on the
        # phone.
        #
        # It is DECLARED rather than derived from the frames because one report
        # needs the answer before any frame arrives: whether this connection can
        # carry out a loosening, which decides whether `/approvals` tells the
        # phone it may switch the gate or tells it to find another surface
        # (``_connection_may_loosen``).
        raw_device = frame.get("operator_device")
        device_certificate = (
            raw_device if isinstance(raw_device, str) and 0 < len(raw_device) <= 4096 else ""
        )

        if wants_frontend and FRONTEND_CAPABILITY not in self._record.capabilities:
            writer.close()
            return

        if kind == "attach" and self._exclusive_move_fence is not None:
            # REGISTRATION FENCE (review R3). An exclusive move has reserved
            # this runtime for one facade and is retiring it; a facade admitted
            # here would engage the successor from its OWN cwd, which is exactly
            # the contradictory-successor race the fence exists to prevent. The
            # check is one synchronous read on this loop, placed BEFORE the
            # insertion below so it cannot race the reservation.
            writer.close()
            return
        if kind == "daemon":
            # At most ONE daemon connection — a new dial evicts the old, which
            # is also the reconnect path after a daemon restart.
            for other in [
                c for c in self._clients.values() if c.kind == "daemon" and c.writer is not writer
            ]:
                self._drop_client(other, reason="daemon replaced")
        else:
            # Attach cap with LRU eviction: the least-recently-seen follower
            # goes. Sending on the evicted socket first (a goodbye) is not
            # worth the failure modes — its reader loop is still alive and
            # will observe the close as EOF, which is the attach screen's
            # owner-death signal minus a corpse.
            attaches = [c for c in self._clients.values() if c.kind == "attach"]
            if len(attaches) >= ATTACH_MAX_CLIENTS:
                victim = min(attaches, key=lambda c: c.last_seen)
                self._drop_client(victim, reason="attach cap")

        raw_origin = frame.get(ORIGIN_AUTH_KEY)
        declared_origin = ""
        if raw_origin == "mobile":
            declared_origin = "mobile"
        elif raw_origin == "ssh" and kind == "attach" and frame.get("surface") != "desktop":
            declared_origin = "ssh"
        inline_ui = (
            kind in {"attach", "daemon"}
            and frame.get("inline_ui") is True
            and INLINE_UI_V1 in self._record.capabilities
        )
        inline_ui_provider_login = (
            inline_ui
            and frame.get("inline_ui_provider_login") is True
            and INLINE_UI_PROVIDER_LOGIN_V1 in self._record.capabilities
        )
        inline_ui_image_grid = (
            inline_ui
            and frame.get("inline_ui_image_grid") is True
            and INLINE_UI_IMAGE_GRID_V1 in self._record.capabilities
        )
        conn = _ClientConn(
            writer=writer,
            kind=kind,
            locality=locality,
            capabilities=capabilities,
            peer=peer,
            surface=(
                "desktop" if kind == "attach" and frame.get("surface") == "desktop" else "terminal"
            ),
            # ADR 0009: read ONCE here, for any kind, and only the exact value
            # counts; it is never read off an op frame.
            origin=declared_origin,
            slash_consumers=slash_consumers,
            wants_events=wants_events,
            wants_frontend=wants_frontend,
            # Do not inherit a request or relay's truthy substitute for the viewer's opt-in.
            inline_ui=inline_ui,
            inline_ui_provider_login=inline_ui_provider_login,
            inline_ui_image_grid=inline_ui_image_grid,
            cwd_adoption=cwd_adoption,
            watch_gated_projections=watch_gated_projections,
            suppress_projections=suppress_projections,
            operator_nonce=client_nonce,
            operator_salt=server_salt,
            relay_nonce=relay_nonce,
            relay_salt=relay_salt,
            device_certificate=device_certificate,
        )
        with self._observer_lock:
            refused = kind == "attach" and self._idle_exit_fence
            if not refused:
                self._clients[id(writer)] = conn
        if refused:
            writer.close()
            return
        # A terminal arriving flips ``detached`` (round 1, U2: it was computed
        # only inside a pending transition, so every session claimed a viewer
        # it might never have had). Cheap and de-duplicated — see
        # ``_republish_detached``.
        if kind == "attach":
            self._republish_detached()
            self._note_attended()
        if kind == "daemon":
            # The daemon is the one client that renders projections (attach
            # clients read the welcome for identity only), so its arrival is
            # when a lazily-built fold earns its keep.
            self._ensure_projection_sink()
        await self._push_to(conn)  # the welcome: a full projection, unprompted
        if kind == "daemon":
            # Daemon re-attached (e.g. after daemon restart losing RAM keys):
            # push this runtime's courier key immediately in the background.
            self._schedule_courier_key_push(immediate=True, conn_writer=conn.writer)
        if conn.wants_frontend:
            subscribe_frontend = getattr(self._handle, "subscribe_frontend", None)
            if not callable(subscribe_frontend):
                self._drop_client(conn, reason="frontend requested but unsupported")
                return
            # THE BIND RUNS IN ITS OWN TASK, so this connection's reader loop is
            # already serving by the time the heavyweight part starts.
            #
            # It used to run inline, which made a follower's socket DEAF rather
            # than slow: the bind is a cross-thread hop onto the session's loop,
            # so a session inside a synchronous step of a turn held the connection
            # before it could read anything at all — no ``ping``, no ``stop``, no
            # ``steer`` — while a daemon dial and a phone dial to the same runtime
            # both answered in 0.00 s (measured; review round 2, UX U6). The reader
            # loop must therefore start FIRST.
            #
            # The welcome above stays synchronous and hop-free deliberately: it is
            # an identity frame read from the cached seed, so it costs no
            # session-loop access and there is nothing to defer.
            #
            # ``_on_request`` admits :data:`_SYNC_PRIORITY_OPS` while this task is
            # pending and refuses everything else, so the connection is reachable
            # without yet being authoritative.
            conn.frontend_sync_pending = True
            conn.frontend_sync_task = asyncio.create_task(
                self._serve_frontend_sync(conn, frame, subscribe_frontend)
            )
        elif conn.wants_events:
            # A client that asked for BOTH the frontend and events waits for the
            # sync task to open this gate (``_serve_frontend_sync``); one that
            # asked only for events has no snapshot to be seeded behind and starts
            # now.
            #
            # THE STREAM ITSELF STAYS INLINE — the relay, its writer task and the
            # ``epoch``/``sequence`` check a client closes a gapped connection over
            # are untouched. What moved is only the moment this gate opens, because
            # that is the part that has to be ordered after the sync frame: a
            # joiner receiving events first would fail its own gap check.
            conn.events_ready = True
        elif conn.kind == "daemon" and conn.inline_ui:
            # Sidecars are supplemental to the welcome projection, never a
            # replacement for it or an opt-in to the raw attach event stream.
            conn.events_ready = True
        # A FLOOR on the bytes discarded by the CURRENT oversized line, not the
        # exact figure — see where it is incremented. Doubles as the "already
        # reported this one" flag, since a run always starts at zero: one
        # oversized frame raises REPEATEDLY — once per limit-sized chunk,
        # measured at 7 raises for a 10 MB line — so a log call per raise would
        # turn one bad message into a burst that buries the fact that they were
        # all the same frame.
        overrun_bytes = 0
        try:
            while not self._closed.is_set():
                try:
                    line = await reader.readline()
                except ValueError:
                    # AN OVERSIZED INBOUND LINE MUST NOT BE A FATAL ERROR.
                    # ``start_server(..., limit=_MAX_LINE_BYTES)`` makes
                    # ``readline`` raise ``ValueError`` (wrapping
                    # ``LimitOverrunError``) for a line past the limit, and the
                    # raise happens HERE, outside the ``json.loads`` try below
                    # that looks like it covers it. Uncaught it escaped the
                    # ``ConnectionResetError``/``BrokenPipeError`` handler, the
                    # reader loop died, and the ``finally`` dropped the
                    # connection — so a client sending one large frame lost its
                    # whole session and the operator had to ``lop --resume``.
                    # A pasted screenshot over ~780 KB of source does it, which
                    # is how this was found.
                    #
                    # CONTINUING IS SAFE HERE and is NOT the infinite loop the
                    # sibling ``viewer_server`` guard warns about. The
                    # difference is ``readline`` vs ``readuntil``: ``readuntil``
                    # leaves the offending bytes in the buffer so the next read
                    # re-raises forever, while ``readline`` catches its own
                    # ``LimitOverrunError`` and DRAINS — deleting through the
                    # separator when one was found and clearing the buffer when
                    # it was not (CPython ``asyncio/streams.py``). So the next
                    # read starts at the following frame, and the connection
                    # survives to carry the user's NEXT message, which is the
                    # behaviour the operator actually missed.
                    #
                    # LOUDLY, at error: the frame is gone and whoever sent it
                    # is owed the reason. ``AttachClient`` now refits images
                    # before sending (``fit_request_frame``), so a line
                    # reaching this point means an old client, a non-attach
                    # peer, or a bug — each of which is worth one greppable
                    # line rather than a vanished session. (How OFTEN it fires
                    # is the next paragraph's subject — once per run of
                    # consecutive discards, not once per frame; an earlier
                    # version of this paragraph claimed the latter and was
                    # wrong, review round 3, MINOR-2.)
                    #
                    # ONCE PER RUN of consecutive discards, not once per frame,
                    # and it names the limit rather than the size because it is
                    # the row that arrives FIRST: a frame only marginally over
                    # produces a single raise whose separator lands inside the
                    # discarded chunk, so no read succeeds until the peer sends
                    # something else and the summary below may not come for a
                    # while (QA round 1, Q2). The operator learns a frame was
                    # dropped, and why, from this row alone.
                    #
                    # BE PRECISE ABOUT THE GAP, because an earlier version of
                    # this comment claimed the line "always fires" and it does
                    # not. The gate is ``overrun_bytes``, which clears only on a
                    # successful read, so an unbroken run of marginal frames
                    # logs this row for the FIRST one and nothing for the rest
                    # — measured at 4 marginal frames with no readable traffic
                    # between: 1 row, 3 silent. A large frame self-clears the
                    # latch through its own readable tail, which is why the run
                    # looks unconditional in testing (QA round 2, Q4).
                    #
                    # Kept as a run-level latch rather than made per-frame: the
                    # two cases are distinguishable only by the wording of
                    # CPython's own ``LimitOverrunError`` ("Separator is found"
                    # vs "is not found"), and pinning diagnostics to an
                    # undocumented message string trades a quiet log for a
                    # silent breakage on the next CPython. The frames are still
                    # discarded and the session still survives on every one of
                    # them — this is a diagnostic gap, not a delivery one — and
                    # the byte total below still accounts for the whole run.
                    if overrun_bytes == 0:
                        logger.error(
                            "session runtime: dropping an inbound frame from %s client %s "
                            "over the %d-byte line limit; the frame is discarded and the "
                            "connection kept — the sender must resize its payload",
                            conn.kind,
                            conn.writer.get_extra_info("peername"),
                            _MAX_LINE_BYTES,
                        )
                    # A FLOOR, and the summary below says so in words. CPython's
                    # ``readline`` clears ``len(self._buffer)`` on the
                    # no-separator path, and that buffer is ``>= limit`` — in
                    # practice more, because the overrun is only detected once a
                    # whole transport chunk has landed. The discarded amount is
                    # therefore not reachable from here without instrumenting the
                    # transport, and measured runs put the shortfall at 6.7-18.8%
                    # (QA round 1, Q1). Reporting a floor AS a floor is honest;
                    # reporting it as a total is what made the number wrong.
                    overrun_bytes += _MAX_LINE_BYTES
                    continue
                if overrun_bytes:
                    # ``overrun_bytes`` ALONE, without this line's length. The
                    # read that succeeds here is usually the tail of the
                    # oversized frame, but not always: when the separator landed
                    # inside a discarded chunk there is no tail, and this is the
                    # peer's next, innocent message — whose bytes were being
                    # added to the bad frame's total, attributing an unrelated
                    # message's size to it (QA round 1, Q2).
                    #
                    # Naming the size is what makes the log actionable: "over 1
                    # MiB" does not say whether to trim one screenshot or five.
                    # "at least" is what makes it TRUE — see the increment above.
                    logger.error(
                        "session runtime: discarded at least %d bytes of oversized inbound "
                        "frame from %s client %s; the connection is still up and the next "
                        "message will be read normally",
                        overrun_bytes,
                        conn.kind,
                        conn.writer.get_extra_info("peername"),
                    )
                    overrun_bytes = 0
                if not line:
                    self._drop_client(conn, reason="reader eof")
                    return  # client hung up
                try:
                    frame = json.loads(line.decode("utf-8", "replace"))
                except ValueError:
                    continue
                conn.last_seen = time.monotonic()
                attest_reply = self._relay_attest_reply(conn, frame)
                if attest_reply is not None:
                    await self._send_to(conn, attest_reply)
                    continue
                self._dispatch_frame(conn, frame)
        except (ConnectionResetError, BrokenPipeError):
            self._drop_client(conn, reason="reader reset")
            return
        finally:
            self._drop_client(conn, reason="reader eof")

    def _dispatch_frame(self, conn: _ClientConn, frame: dict[str, Any]) -> None:
        """Run one admitted request OFF this connection's reader loop."""
        # Run one admitted request OFF this connection's reader loop.
        # WHY THE READER NO LONGER AWAITS IT. The reader used to
        # ``await self._on_request(...)``, which made a connection strictly serial
        # — right for ORDERING (two mutations must not interleave) but wrong for
        # LIVENESS: while one op is parked inside a hop into the session's loop,
        # the reader cannot read the next frame, so everything else that client
        # sent waits behind it. Measured over a real socket (review round 1, UX
        # U3): a parked ``steer`` left ``ping`` on that same connection unanswered
        # for 8-15 s — the one request a surface speaks to ask "are you there",
        # queued behind a mutation. New connections were never affected (a fresh
        # dial, its ping and its refusals all answered in 0.00 s), so "always
        # connectable" held while "prioritize the health check" did not.
        # ORDERING IS PRESERVED BY CHAINING, not by concurrency: each op waits for
        # the one admitted before it, so a connection's frames still run one at a
        # time and in arrival order. What changes is only that the READER stays
        # free while it waits, and therefore keeps answering whatever else that
        # client sends.
        # The chain link is waited on with :func:`asyncio.wait`, which REPORTS a
        # task's outcome rather than raising it: the earlier op's failure is its
        # own business (``_on_request`` answers its own errors with an error
        # frame), and an ordering link must never be an error channel that takes
        # the next request down with it.
        # ``ping`` and ``abort`` are exempt from the chain (see
        # :data:`_UNCHAINED_OPS`; ``abort`` for the Stop queued behind a parked
        # ``prompt``, the stall that then aborted the NEXT turn). The rest of this
        # paragraph is argued from ``ping`` but holds for every exempt op. A health
        # check queued behind a mutation answers the wrong question, and measured
        # (review round 1, UX U3) it did exactly that — 8-15 s of silence on a
        # connection whose only sin was a parked ``steer``. An exempt op also does
        # NOT become the chain head, and that is load-bearing rather than tidiness:
        # the head is what the next mutation waits on, so letting a ping (which
        # finishes at once) take it would let the mutation admitted after the ping
        # overtake the one still in flight — reproduced before this line existed,
        # where a parked ``steer`` was overtaken by the next ``steer`` because a
        # ``ping`` had been admitted in between. The head therefore stays with the
        # last CHAINED op, and the chain is transitive: waiting on the head is
        # waiting on everything admitted before it.
        # Cancellation is deliberately NOT propagated to these tasks. An op parked
        # on a dead connection is left to unwind on its own, exactly as before
        # this change (``_drop_client``'s ``phone_watchers`` note depends on that:
        # an evicted daemon parked inside ``_on_request`` returns on its own), and
        # ``conn.op_tasks`` holds the strong references meanwhile.
        # ``isinstance`` FIRST, and it is load-bearing rather than defensive: a
        # frame that parses as a bare JSON scalar (``12345``, ``null``,
        # ``"str"`` — reachable when an oversized line is discarded and its
        # surviving TAIL happens to parse) reaches here as an int/None/str, and
        # ``.get`` on one raises. That exception would escape the reader loop's
        # ``ConnectionResetError``/``BrokenPipeError`` handler and take the
        # connection down — the exact session death
        # ``test_a_junk_scalar_frame_does_not_kill_the_connection`` exists to
        # prevent, which the reader loop already guards against INSIDE
        # ``_on_request``. This check must therefore never become a second,
        # crashing gate in front of it: a non-dict frame is chained like any
        # other and left to the dispatch to reject.
        op = frame.get("op") if isinstance(frame, dict) else None
        chained = op not in _UNCHAINED_OPS
        # A switch waits only on the switch before it, never on the main chain:
        # see :data:`_SWITCH_OPS` for the measured stall and what ordering is kept.
        switch = chained and _is_switch_frame(frame)
        # Queued-ask mutations wait only on the ask mutation before them, never
        # on ``op_chain`` or ``switch_chain``: see :data:`_ASK_QUEUE_OPS`.
        ask_queue = chained and not switch and op in _ASK_QUEUE_OPS
        # Steers inject into the running turn and must never head-of-line block
        # behind a parked prompt, slow non-switch slash command, or watch op on
        # ``op_chain``. They still wait on earlier steers (FIFO) and any active
        # model/effort switch on ``switch_chain``.
        steer = chained and not switch and not ask_queue and op == "steer"
        # Presence lease mutations wait only on earlier presence ops on this
        # connection, never on ``op_chain``, ``switch_chain``, ``ask_chain``, or
        # ``steer_chain``: see :data:`_PRESENCE_OPS`.
        presence = chained and not switch and not ask_queue and not steer and op in _PRESENCE_OPS
        previous: asyncio.Task[None] | None = None
        wait_set: set[asyncio.Task[None]] = set()
        if switch:
            previous = conn.switch_chain
            if previous is not None:
                wait_set.add(previous)
        elif ask_queue:
            previous = conn.ask_chain
            if previous is not None:
                wait_set.add(previous)
        elif steer:
            for dep in (conn.steer_chain, conn.switch_chain):
                if dep is not None and not dep.done():
                    wait_set.add(dep)
        elif presence:
            previous = conn.presence_chain
            if previous is not None and not previous.done():
                wait_set.add(previous)
        elif chained:
            previous = conn.op_chain
            if previous is not None:
                wait_set.add(previous)

        async def run() -> None:
            if wait_set:
                await asyncio.wait(wait_set)
            # ADMITTED BEFORE IT RUNS, and released when it settles however it
            # settles: this span is what ``_shutdown_impl`` waits on so the
            # reply to an admitted request is written before the socket it
            # belongs to is closed.
            self._admit_request()
            try:
                await self._on_request(frame, conn)
            finally:
                self._release_request()

        if switch and _defers_reply(frame) and _switch_reports_outcome(self._handle, frame):
            task = asyncio.create_task(self._run_deferrable_switch(conn, frame, previous))
        else:
            task = asyncio.create_task(run())
        if switch or steer:
            if switch:
                conn.switch_chain = task
            else:
                conn.steer_chain = task
            # The head becomes the JOIN of everything admitted so far, so an op
            # admitted after this switch/steer (e.g. ``stop``, ``cancel``, or a
            # later ``prompt``) still waits for it AND for whatever it overtook
            # — the chain stays transitive.
            head = conn.op_chain
            if head is None or head.done():
                conn.op_chain = task
            else:
                joined = {head, task}

                async def join() -> None:
                    await asyncio.wait(joined)

                join_task = asyncio.create_task(join())
                conn.op_chain = join_task
                conn.op_tasks.add(join_task)
                join_task.add_done_callback(conn.op_tasks.discard)
        elif ask_queue:
            # Completely decoupled from ``op_chain``: later turns/prompts/commands
            # do not stall behind ask mutations, and ``stop``/``cancel`` keep
            # their exact chaining on ``op_chain``.
            conn.ask_chain = task
        elif presence:
            # Completely decoupled from ``op_chain``: prompts/commands never
            # stall behind presence beats, and presence beats never stall behind
            # turns.
            conn.presence_chain = task
        elif chained:
            conn.op_chain = task
        conn.op_tasks.add(task)
        task.add_done_callback(lambda completed: self._op_settled(conn, completed))

    async def _run_deferrable_switch(
        self,
        conn: _ClientConn,
        frame: dict[str, Any],
        previous: asyncio.Task[None] | None,
    ) -> None:
        """Accept without waiting on the session loop, then apply in switch order."""
        # Accept without waiting on the session loop, then apply in switch order.
        # The chain retains this task until application completes: A→B and later
        # prompts cannot overtake the mutation. Only acceptance is detached from
        # the body's completion; it trails the body's dispatch (comment below).
        # The server owns queued bodies across socket closure and cancels
        # them at shutdown; outcomes arrive through ``settings_result``.
        # HOP FIRST, RECEIPT SECOND, and the receipt still never waits on the
        # session loop. ``queued`` promises "applies at the next step": work a
        # client puts on the session loop AFTER reading the ack must run after
        # the switch. Hops land FIFO, so that holds only if the body's hop is
        # already queued when the ack is written. The old order (ack, then
        # spawn the body) let a client's next step reach the loop first on a
        # slow host and read the old setting (full-suite shard 3.12/1 on PR
        # #3697, ``test_a_deferred_effort_switch_acks_queued_while_the_session_
        # loop_is_blocked``). So the body starts first and the ack waits only
        # until it has DISPATCHED (``_settings_request_kw`` marks it; the hop is
        # submitted, not awaited, before the body next yields) or settled.
        #
        # Exception, by design: while an earlier switch on this connection is
        # still applying, the body must wait for it before dispatching, and
        # acceptance must not inherit that latency — the ack goes as soon as
        # the earlier switch's own ack has (acks keep send order), and the
        # chain keeps application behind the previous switch.
        gate = _DeferredReply(
            conn=conn, req=frame.get("req"), queued=True, dispatched=asyncio.Event()
        )
        # Claimed before the first await: tasks start in admission order, so
        # each deferred switch sees exactly its predecessor's ack event.
        earlier_ack = conn.last_deferred_ack
        acked = asyncio.Event()
        conn.last_deferred_ack = acked

        async def body() -> None:
            _DEFERRED_REPLY.set(gate)
            if previous is not None:
                await asyncio.wait({previous})
            await self._on_request(frame, conn)

        inner = asyncio.create_task(body())
        self._deferred_switches.add(inner)
        inner.add_done_callback(self._deferred_switches.discard)
        try:
            if previous is None or previous.done():
                dispatched = asyncio.ensure_future(cast(asyncio.Event, gate.dispatched).wait())
                try:
                    await asyncio.wait({inner, dispatched}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    dispatched.cancel()
            elif earlier_ack is not None and not earlier_ack.is_set():
                await earlier_ack.wait()
            await self._send_queued_ack(conn, frame, gate)
        finally:
            # Set however this ends (a cancelled or failed ack included), so a
            # later switch never waits on an ack that will not come.
            acked.set()
        await asyncio.wait({inner})
        if not inner.cancelled() and inner.exception() is not None:
            raise cast(BaseException, inner.exception())

    async def _send_queued_ack(
        self, conn: _ClientConn, frame: dict[str, Any], gate: _DeferredReply
    ) -> None:
        """Write a deferred switch's ``queued`` receipt (one admitted request)."""
        self._admit_request()
        try:
            ack: dict[str, Any] = {
                "op": "ack",
                "req": gate.req,
                "detail": "queued",
                "duplicate": False,
                "queued": True,
            }
            if frame.get("request_id"):
                ack["request_id"] = frame["request_id"]
            await self._send_to(conn, ack)
        finally:
            self._release_request()

    def _op_settled(self, conn: _ClientConn, completed: asyncio.Task[None]) -> None:
        """Retire a dispatched op and consume its outcome."""
        # Retire a dispatched op and consume its outcome.
        # The strong reference goes away here, and an exception is LOGGED rather
        # than left for the garbage collector: ``_on_request`` answers its own
        # failures with an error frame, so anything that escapes it is a bug in
        # the dispatch path, and an unretrieved task exception would surface much
        # later as an asyncio "never retrieved" warning naming no connection.
        conn.op_tasks.discard(completed)
        if completed.cancelled():
            return
        error = completed.exception()
        if error is not None:
            logger.warning(
                "session runtime: an admitted request failed outside its own "
                "error frame for %s client %s",
                conn.kind,
                conn.writer.get_extra_info("peername"),
                exc_info=error,
            )

    def _drop_client(self, conn: _ClientConn, *, reason: str = "unspecified") -> None:
        """Remove one connection from the registry and close its socket.

        The ONLY removal path: reader-loop exit, shutdown, daemon eviction,
        and attach-cap eviction all funnel here so the registry can never
        retain an entry whose socket is closed (the reaper counts them)."""
        # DID THIS CALL ACTUALLY REMOVE THE CONNECTION? `_drop_client` is
        # designed to run TWICE on one connection — `_send_to` drops a client
        # whose send failed, and that connection's reader loop later observes
        # the close and drops it again from its `finally`, which the docstring
        # there calls "a no-op second removal". Anything below that mutates
        # SERVER-GLOBAL state has to honour that contract, or the late second
        # call reaches across to whatever connection replaced this one.
        was_registered = self._clients.pop(id(conn.writer), None) is not None
        # One line per actual removal, at ONE level chosen by WHY it happened.
        #
        # A view that went cold and was told to reselect used to leave nothing
        # in the log to read: the removal was recorded at INFO beside every
        # routine close, so the reason a watching terminal lost its owner — the
        # attach cap evicting it, an event queue overflowing, a send timing out
        # — could not be found without turning INFO on for the whole runtime.
        # The reasons below that mean "we dropped a client that did not ask to
        # leave" are therefore WARNING, and the ones that are an ordinary part
        # of a client's life stay INFO. The reader loop's `finally` always calls
        # again after a send-path drop; that second call is a no-op and must not
        # look like a second failure (DEBUG only).
        peer = conn.writer.get_extra_info("peername")
        if not was_registered:
            log = logger.debug
        elif reason in _GRACEFUL_DROP_REASONS:
            log = logger.info
        else:
            log = logger.warning
        # AND, FOR A DESKTOP ATTACH, WHETHER THE SESSION-SCOPED MEMORY
        # SURVIVED THE DROP (C5 — instrumentation only; the memory itself is
        # not touched here). The runtime-side half of making the attach churn
        # observable: a drop with ``live`` immediately after it is the shape
        # the model-facing fix is about, and one with ``lapsed`` is an honest
        # detachment. Appended only for ``surface=desktop`` so every other
        # drop line, and the tests that pin its exact tail, are unchanged.
        desktop_memory = ""
        if conn.kind == "attach" and conn.surface == "desktop":
            if self._desktop_attach_seen <= 0.0:
                desktop_memory = " [desktop memory: never]"
            elif self._desktop_attach_recent():
                desktop_memory = " [desktop memory: live]"
            else:
                desktop_memory = " [desktop memory: lapsed]"
        log(
            "session runtime: dropped %s client %s (events=%s frontend=%s surface=%s): %s%s",
            conn.kind,
            peer,
            conn.wants_events,
            conn.wants_frontend,
            conn.surface,
            reason,
            desktop_memory,
        )
        # The other half of the ``detached`` transition: the last terminal
        # leaving is precisely when the picker must start saying "nobody is
        # watching this". Published from the ONE removal path so no exit route
        # (reader-loop end, shutdown, eviction) can miss it.
        if conn.kind == "attach":
            self._republish_detached()
        # `phone_watchers` is the daemon CONNECTION's state kept in a
        # server-global counter, and only an `unwatch` op decrements it — an op
        # the daemon sends from an SSE generator's `finally`, in the process
        # that just died. So a daemon restart while a phone is watching left
        # the +1 behind forever: the new daemon's `_reconcile` replays `watch`
        # (a second +1), the phone's eventual close sends ONE `unwatch`, and
        # the residue reports a viewer nobody can see. Every parked approval on
        # that session then sends no toast and the model is told a human is
        # watching — round 3's B1 failure mode, restored by a third route
        # (round 5, R5).
        #
        # Zeroed rather than decremented: the count belongs to the connection
        # that reported it, a new daemon re-announces every session it watches,
        # and at most one daemon connection exists at a time.
        #
        # GUARDED ON `was_registered`, because at most one daemon connection
        # exists but its DROPS are not unique. An evicted daemon parked inside
        # `_on_request` unwinds only when its await returns — by then the
        # replacement has dialled, replayed `watch`, and owns the counter, so
        # an unconditional zero here wiped a LIVE watcher (round 6, R7). That
        # failed OPEN, unlike the leak it replaced: a phone being looked at
        # reported nobody watching, so every parked approval toasted a card
        # already on the user's screen and the model was told no one could
        # answer. Derived from the registry rather than asserted, the same way
        # the `attach` half above computes `detached`.
        if conn.kind == "daemon" and was_registered:
            self.phone_watchers = 0
        # The frontend bind's own task goes first, and for the same reason as the
        # writer above: it is a connection-owned task that must not outlive the
        # connection. Ordering matters here — cancel it BEFORE releasing the
        # recorded subscription, so the shielded bind cannot register an
        # unsubscribe nobody will ever call. ``_release_when_landed`` is the other
        # half of that guarantee, and ``is not current_task`` covers the bind
        # dropping its own connection when it fails.
        sync_task = conn.frontend_sync_task
        conn.frontend_sync_task = None
        if sync_task is not None and sync_task is not asyncio.current_task():
            sync_task.cancel()
        task = conn.event_writer_task
        conn.event_writer_task = None
        if task is not None:
            self._event_sends.discard(task)
            # A send timeout drops its own connection from inside this task.
            # Cancelling self here would interrupt the cleanup path at its next
            # await and leave the stream close only half-observed.
            if task is not asyncio.current_task():
                task.cancel()
        frontend_unsubscribe = conn.frontend_unsubscribe
        conn.frontend_unsubscribe = None
        if frontend_unsubscribe is not None:
            try:
                frontend_unsubscribe()
            except Exception:  # noqa: BLE001 — connection cleanup must finish
                logger.debug("frontend client unsubscribe failed", exc_info=True)
        try:
            conn.writer.close()
        except Exception:  # noqa: BLE001
            pass

    def set_record_pending(self, pending: str | None, *, queued: bool = False) -> None:
        """Record that this session is waiting for a PERSON (or no longer is).

        Named for the RECORD it writes, distinct from ``set_pending`` below,
        which carries a ``PendingRequest`` into the projection so a front end
        can paint the card. Two different consumers: that one is "show the
        user this question", this one is "tell the machine a person is owed".

        ``"approval"`` / ``"ask"`` / ``None``. Republished immediately rather
        than waiting for the 15 s heartbeat, because the whole value of the
        field is that a user hunting for "what is that 283 MB process doing"
        finds the answer at once.

        ``queued`` marks the claim as the ask QUEUE's (an open queued ask, no
        gate parked): a peer badges it but raises no park row
        (``SessionRecord.pending_queued``).
        """
        queued = bool(queued and pending)
        if self._pending == pending and getattr(self, "_pending_queued", False) == queued:
            return
        self._pending = pending
        self._pending_queued = queued
        self._republish()

    def _republish_detached(self) -> None:
        """Refresh the record when the attached-terminal count crosses 0↔1.

        De-duplicated on the resulting BOOLEAN rather than on the count: a
        second terminal attaching to a session that already had one changes
        nothing a reader can see, and republishing for it would put a staged
        write on every connection churn.
        """
        detached = not bool(self._visible_attach_surfaces())
        delivery = bool(self.notification_surfaces())
        if detached == self._detached and delivery == self._desktop_delivery:
            return
        self._detached = detached
        self._desktop_delivery = delivery
        # WHEN the last viewer left, which is a different fact from THAT it did:
        # the residency policy bounds how long (and how many) detached runtimes
        # stay warm by evicting the least recently detached, and this is the one
        # stamp that carries an order (``process._detached_at``,
        # ``SessionRecord.detached_at``). Cleared on the 0->1 transition so a
        # runtime being watched is not a keep-alive candidate — the reaper's own
        # record read is the inverse of this field.
        self._record.detached_at = time.time() if detached else None
        self._republish()
        if detached and self._pending:
            # A GATE WAS OPENED WHILE SOMEBODY WAS WATCHING, and they have now
            # closed the terminal. The routing decision was made once, at
            # announce time, and correctly sent no toast then — so without
            # this the question waits up to 24 h and the user is never told
            # (round 3, B2). "I approved something, shut the laptop, came back
            # to a session that had been waiting all day" is the ordinary
            # shape of it. Re-announcing on the transition is what turns the
            # one-shot decision into a live one.
            announce = getattr(self._handle, "reannounce_pending", None)
            if callable(announce):
                try:
                    announce()
                except Exception:  # noqa: BLE001 — a toast never breaks teardown
                    logger.debug("could not re-announce the parked gate", exc_info=True)

    def set_busy(self, busy: bool) -> None:
        """Record whether a turn is running, for the picker's liveness marker."""
        if self._busy == busy:
            return
        self._busy = busy
        self._republish()

    def note_leaving(self, phrase: str) -> None:
        """Publish that this runtime has committed to leave, and is finishing
        work in flight first (``LEAVING_ON_SIGNAL``; see
        ``SessionRecord.leaving`` for why the record carries it).

        Written THROUGH to the record in the same synchronous step as the
        assignment, exactly like :meth:`set_record_started`: a reader between
        here and the next heartbeat must already see it, and the whole point of
        the field is the window BEFORE the exit — a marker that arrived with the
        ordinary 15 s heartbeat would leave up to a seventh of the drain
        invisible, which is most of the window it exists to describe.

        Deduped like :meth:`set_busy`, and it matters more here: the drain calls
        this once, but a repeat signal or a second drain arm on the same runtime
        must not put a staged write and rename on the far side of a signal.

        A NEW DEPARTURE SUPERSEDES THE LAST FAILURE, which is :meth:`note_updating`'s
        rule one rung over (its NIT 4): without it the record keeps describing an
        abandoned move after the runtime has started a NEW one, so a fleet row reads
        "update failed" about a session that is moving right now.

        WHAT THE SUPERSEDE IS STILL FOR, now that the drain arm publishes no failure
        (operator ask, 2026-10-15: a drain abandon keeps its departing commitment, so
        only the WINDOW arm records ``update_failed`` — see :meth:`note_update_failed`).
        The stale case is a WINDOW failure left on the record when the watch later
        latches a fresh drain for the same session: ``update_failed`` is the window
        arm's field alone, so without the clear it would sit beside the new departure
        phrase and the two columns a fleet surface prints side by side
        (``info.collect``, ``cli``'s UPDATING cell, the incident row) would report the
        new attempt as the abandoned one. Cleared here rather than only on a change of
        phrase, because the second attempt at the same build announces the same words —
        the case that matters would otherwise be the one it got wrong.

        WHAT SURVIVES THE CLEAR, stated exactly: the failure is a DURABLE INCIDENT
        ROW (``note_update_failed`` writes ``UPDATE_FAILED_CAUSE`` with the pair and
        the bound it spent on the detail), which is the account an issue report
        cites, and the field is re-published if THIS attempt fails too. The handle's
        own memo is NOT part of that account — it is the WINDOW rung's
        (``serving.ServingSessionHandle.note_update_failed``, written by
        ``_abandon_update_window`` only, and it is what lets ``begin_update`` make the
        rung's ONE permitted retry: the pair is refused only once ``_update_retried``
        already holds it, so the memo stops a THIRD attempt rather than "re-opening a
        window that burned its bound"); the drain rung never writes it
        (agent review round 1, NIT-2; round 2, R2-NIT-1), and since the operator's ask
        it does not write the record's field either.
        """
        superseded = bool(phrase) and bool(self._record.update_failed)
        if superseded:
            self._record.update_failed = ""
        if self._leaving == phrase and not superseded:
            return
        self._leaving = phrase
        self._record.leaving = phrase
        self._republish_now()

    def note_updating(self, pair: str) -> None:
        """Publish that an UPDATE WINDOW is open for ``pair`` (``""`` clears it).

        THE ONE WRITER of ``SessionRecord.updating``, so the record and the handle's
        admission state cannot drift: ``serving.ServingSessionHandle.begin_update``
        and ``end_update`` both reach it through the server they hold, and a runtime
        whose handle is not this server's (a reduced host) simply never publishes.

        Written THROUGH to the record in the same synchronous step as the
        assignment, like :meth:`note_leaving` and for a sharper version of its
        reason: the window is about a second long, so a field that waited for the
        15 s heartbeat would be published only AFTER the handover it describes had
        ended — and the surfaces that read a record would never once see a session
        mid-update, which is the whole feature.

        Deduped like :meth:`set_busy`. Idempotent on the clear, because both
        ``end_update`` and :meth:`note_update_failed` close a window and neither can
        tell whether the other already has.
        """
        if self._updating == pair:
            return
        self._updating = pair
        self._record.updating = pair
        if pair:
            # A NEW WINDOW SUPERSEDES THE LAST FAILURE (agent review round 1, NIT 4).
            # Without this the record keeps describing an abandoned move for the rest
            # of the process's life — a fleet row that says "update failed" about a
            # session which has since moved on, or is moving right now — because
            # nothing else clears the field: the success arm's exit takes the whole
            # record away, and the abandon arm is what writes it. The field is
            # re-published by ``note_update_failed`` if THIS attempt fails too.
            self._record.update_failed = ""
        self._republish_now()

    async def note_update_failed(self, pair: str, bound: float = 0.0) -> None:
        """Publish that the window for ``pair`` ran out of its bound.

        THE FAILURE HAS TO BE REPORTABLE, which is the operator's own requirement
        ("indicate that the update failed so that it can be reported as an issue and
        addressed"), and it is stated twice on purpose, because the two surfaces
        answer different questions and either alone is a hole:

        * the RECORD (``update_failed``) is what a front end that was not watching
          at the time can still read — the TUI's fleet row, ``lop sessions``, the
          phone's projection, the desktop feed. It is also what says the runtime is
          still SERVING, which is the part a person acts on;
        * the INCIDENT ROW is the durable account in the conversation, carrying
          ``types.UPDATE_FAILED_CAUSE`` so every surface that repeats a cause can
          render it as a sentence (``incidents.CUT_OFF_CAUSES``). Without it the
          bounded window would be exactly the silent failure the bound was written
          to prevent — the shape of QA round 1, Q-2, where the overdue handover
          shipped with a token nothing could render.

        NEVER RAISES. The caller is the rung that has just decided to KEEP this
        runtime serving, and a runtime that stayed is a successful outcome even if
        its own bookkeeping could not be written.
        """
        self._updating = ""
        self._record.updating = ""
        self._update_failed = pair
        self._record.update_failed = pair
        self._republish_now()

        session = getattr(self._handle, "_session", None)
        journal = getattr(session, "journal_incident", None)
        if not callable(journal):
            return
        write_incident = cast(Callable[..., Awaitable[None]], journal)
        from local_operator import incidents
        from local_operator.session.runtime.types import UPDATE_FAILED_CAUSE

        # THE BOUND THE CALLER ACTUALLY ENFORCED, which is why it is a parameter
        # (design review round 1, D2): the shared sentence names no bound, so the
        # failure reports its own number here or it reports no number at all.
        # ONE ARM REACHES HERE (operator ask, 2026-10-15): the bounded update WINDOW
        # with ``buildwatch.UPDATE_LOCK_S``. The build DRAIN's two bounds used to be
        # the other two callers — rendering the window's constant for them told the
        # operator that an update which had spent fifteen minutes in the drain gave up
        # "within 5s" — and they now publish nothing, so the parameter is a fact about
        # the caller rather than a list of arms.
        rendered = incidents.render_cut_off_reason(
            UPDATE_FAILED_CAUSE, detail=incidents.update_failed_detail(pair, bound)
        )
        try:
            await write_incident(UPDATE_FAILED_CAUSE, token=UPDATE_FAILED_CAUSE, rendered=rendered)
        except Exception:  # noqa: BLE001 — a failure notice never breaks the runtime
            logger.warning("could not journal the failed update", exc_info=True)

    def _bridge_card_may_engage(self, frame: Mapping[str, Any]) -> bool:
        """The ONE exception to the unengaged peer gate: a Team Bridge card to."""
        # The ONE exception to the unengaged peer gate: a Team Bridge card to
        # the member's designated chief of staff, when their ACCEPTED consent
        # discloses that a message may engage it (live E2E F8).
        # Only a frame stamped ``custom_type=team_bridge_message`` is considered;
        # the type is validated against the allowlist further down this op, so a
        # forged value is still refused there. The decision itself is
        # ``team_bridge.engagement.designated_session_may_be_engaged``, read from
        # this runtime's own config root: enabled, a live enrollment naming THIS
        # session, and an accepted consent version in the explicit engaging set.
        # Anything else keeps the ordinary refusal. Imported in-function, inside
        # the refusal branch, so the happy path pays nothing.

        if frame.get("custom_type") != "team_bridge_message":
            return False
        try:
            from local_operator.team_bridge.engagement import (
                designated_session_may_be_engaged,
            )

            root = getattr(self, "_config_root", None) or config_dir()
            return designated_session_may_be_engaged(
                str(self._record.session_id or ""), config_dir=root
            )
        except Exception:  # noqa: BLE001 — a gate that cannot answer refuses
            logger.warning("bridge engagement check failed; refusing", exc_info=True)
            return False

    def set_record_started(self, started: bool) -> None:
        """Record that this session has run at least one real turn.

        One-way, and enforced: once a turn has run, ``False`` is IGNORED —
        the caller is the per-turn hook in ``_run_turn_pipeline``, for which
        ``False`` can only ever be a mistake (no code path un-runs a turn).
        The only legitimate way the bit drops again is a session-identity
        swap, which goes through :meth:`reset_record_started` instead.
        """
        if not started or self._started:
            return
        self._started = True
        # Write through to the record NOW, not only on the next republish: the
        # publisher serializes ``self._record``, and a caller reading the record
        # between here and the republish (or a republish that never comes, e.g.
        # no publisher yet) must already see the flipped bit.
        self._record.started = True
        self._republish_now()

    def reset_record_started(self, started: bool) -> None:
        """Re-seed the ``started`` bit for a NEW session identity.

        NOT the turn-running signal :meth:`set_record_started` answers: a
        TUI's registrant outlives ``/new`` and ``/resume``
        (``TuiSessionHandle.rebind`` re-points it at the new session), so the
        bit must be re-derived from the NEW session's own durable history
        instead of inherited from the old one. A ``/new`` after a working
        conversation must drop back to ``False`` — the composer window this
        flag exists for — while a ``/resume`` must read ``True``, because that
        conversation already ran turns and a peer wake could always reach it.
        Both directions are legal HERE only because the identity changed.
        """
        self._started = started
        self._record.started = started
        self._republish_now()

    def set_waiting(self, count: int) -> None:
        """Publish a changed wait count only; heartbeat polls must be cheap."""
        count = max(0, int(count))
        if self._waiting_on == count:
            return
        self._waiting_on = count
        self._republish()

    def set_jobs(self, count: int | None) -> None:
        """Preserve unknown versus measured zero for non-subagent jobs."""
        if self._jobs_running == count:
            return
        self._jobs_running = count
        self._republish()

    def set_subagents(self, running: int | None, queued: int | None) -> None:
        """Record this runtime's subagent trajectory counts.

        Deduped exactly like :meth:`set_busy`, and for the same reason: the
        driver is ``_publish_busy`` on every session event, so the steady-state
        cost has to be one comparison rather than a staged write.

        ``None`` is accepted and republished as ``None`` on purpose — a handle
        that cannot answer the probe (a ``kind="tui"`` runtime whose handle
        does not implement it) must publish "I do not report" rather than a
        fabricated zero, which is the distinction ``/info``'s lower-bound
        caveat is built on.
        """
        if self._subagents_running == running and self._subagents_queued == queued:
            return
        self._subagents_running = running
        self._subagents_queued = queued
        self._republish()

    def _note_session_cwd(self, session_id: str, cwd: str | None) -> None:
        """Keep the session's ``cwd.json`` in step with the cwd this runtime publishes."""
        # Keep the session's ``cwd.json`` in step with the cwd this runtime publishes.
        # WHY HERE: the discovery record is the one place this runtime states the
        # directory it works in, but it is unlinked when the process exits — so an idle
        # session's cwd vanished with its runtime and a later move planned nothing
        # (``creation.CWD_RECORD_NAME`` has the retest that found it). Written at boot
        # and on each heartbeat beside the record, only when the (session, cwd) pair
        # changed: the memo keeps the 15 s beat from re-reading the file, and a write
        # that failed (deferred, not-yet-materialised directory) is retried next beat
        # because the memo is set only on success. Never raises.
        try:
            key = (str(session_id or ""), str(cwd or ""))
            if not key[0] or not key[1] or getattr(self, "_cwd_noted", None) == key:
                return
            root = getattr(self, "_config_root", None) or config_dir()
            from pathlib import Path

            from local_operator.session.creation import record_session_cwd

            if record_session_cwd(Path(root) / "sessions" / key[0], key[1], source="runtime"):
                self._cwd_noted = key
        except Exception:  # noqa: BLE001 — metadata must never cost a boot or a beat
            logger.debug("session runtime: could not record the session cwd", exc_info=True)

    def _republish(self) -> None:
        """Refresh the discovery record with the current live state."""
        # Refresh the discovery record with the current live state.
        # Through ``RecordPublisher.heartbeat``, which is already the one way
        # this process rewrites its record — a second publish path here would be
        # a second thing that can disagree about the record's contents.
        # Best-effort: publishing is one small staged write and rename, performed
        # by the publisher's own thread (never on the calling loop), and a
        # failure costs a marker rather than a session. Called on every
        # transition rather than left to the 15 s heartbeat because the value of
        # these fields is that they are current when somebody looks.
        # The no-op below when the publisher is not installed yet cannot lose
        # anything a reader can see — ``_serve`` publishes the record only AFTER
        # installing the publisher, so a record that exists implies this call
        # finds one to write through.
        publisher = getattr(self, "_publisher", None)
        if publisher is None:
            return
        try:
            publisher.heartbeat(
                pending=self._pending,
                pending_queued=getattr(self, "_pending_queued", False),
                busy=self._busy,
                leaving=self._leaving,
                started=self._started,
                detached=not bool(self._visible_attach_surfaces()),
                # ATTACHMENT, not visibility: the reaper's own term 3, and the
                # fact the keep-alive cap charges a slot on. Published from the
                # same read as ``detached`` because the two answers come from one
                # snapshot of ``_clients`` (see ``_visible_attach_surfaces``).
                watching=bool(self.attach_clients()),
                waiting_on=self._waiting_on,
                jobs_running=self._jobs_running,
                subagents_running=self._subagents_running,
                subagents_queued=self._subagents_queued,
            )
        except Exception:  # noqa: BLE001 — a stale marker is not worth an exception
            logger.debug("could not republish the session record", exc_info=True)

    def record_settled(self) -> Future[None] | None:
        """When every record update made so far is on disk; ``None`` without a publisher.

        ``_republish`` only REQUESTS a write (``RecordPublisher``'s background
        mode), so this is the seam for a caller whose next step is allowed only
        behind the durable record: turn admission under the restart fence.
        """
        return publisher.settled() if (publisher := self._publisher) is not None else None

    def _republish_now(self) -> None:
        """``_republish``, returning only once the write has been attempted."""
        # ``_republish``, returning only once the write has been attempted.
        # For the ONE-SHOT lifecycle edges (``started``, ``leaving``, the update
        # window) whose callers go on to act on the record being readable: a drain
        # that refuses the next attach, a handover measured in one second. Each
        # happens a handful of times in a process's life, so it keeps its original
        # write-through; everything that repeats goes through ``_republish``.
        self._republish()
        try:
            settled = self.record_settled()
            if settled is not None:
                settled.result()
        except Exception:  # noqa: BLE001 — same contract as ``_republish``
            logger.debug("could not settle the session record", exc_info=True)

    def _republish_identity(self) -> None:
        """Carry a changed model or title from the projection into the record."""
        # Carry a changed model or title from the projection into the record.
        # `lop sessions` reads the RECORD, and only the 15 s heartbeat used to
        # copy these two fields into it, so a `/model` switch showed the old model
        # for up to a heartbeat — and ``_republish`` above does not carry them at
        # all. Called from every coalesced push, so the comparison is the steady
        # cost and a record write happens only on an actual change.
        # ``session_id`` moves WITH the title: after ``/resume`` or ``/new`` on a
        # TUI host the projection carries both, and writing the title alone paired
        # the new conversation's name with the old id until the heartbeat — an id
        # someone copies from `lop sessions` to resume the wrong conversation.
        publisher = getattr(self, "_publisher", None)
        if publisher is None:
            return
        try:
            seed = self._handle.session_projection_seed
            identity = {
                "session_id": seed.session_id,
                "model_label": seed.model_label,
                "conversation_name": seed.conversation_name,
            }
            if all(getattr(self._record, key) == value for key, value in identity.items()):
                return
            publisher.heartbeat(**identity)
        except Exception:  # noqa: BLE001 — the heartbeat still corrects it within 15 s
            logger.debug("could not republish the session identity", exc_info=True)

    def attach_clients(self) -> int:
        """Live terminal viewers or leased desktop delivery surfaces.

        The reaper must not keep an idle runtime forever because a crashed
        renderer left its HTTP proxy connection behind. Connection-cap eviction
        still counts raw sockets separately, so expired leases cannot bypass it.
        """
        return sum(
            1
            # SNAPSHOT BEFORE ITERATING (C8): ``attach_clients`` is read by the
            # reaper AND by the handle (``serving``'s attach-surface count) from
            # the session's loop, while this dict is mutated on the runtime's.
            # The reaper treats a raise as "no viewers", so the failure mode is a
            # runtime that keeps itself alive forever rather than an error.
            for c in list(self._clients.values())
            if c.kind == "attach"
            and (
                c.surface != "desktop"
                or (self._desktop_lease_live(c) and (c.desktop_visible or c.desktop_can_notify))
            )
        )

    def _desktop_lease_live(self, conn: _ClientConn) -> bool:
        return (
            conn.surface == "desktop"
            and time.monotonic() - conn.desktop_seen < DESKTOP_WATCH_LEASE_S
        )

    def _visible_attach_surfaces(self) -> set[str]:
        """Which KINDS of surface are actually being LOOKED AT right now."""
        # Which KINDS of surface are actually being LOOKED AT right now.
        # The difference between this and :meth:`notification_surfaces` is the
        # whole of rung 1 of the notification ladder. This one answers "is a
        # person reading this session"; that one answers "could a banner reach
        # them somewhere on this machine". Using the reachability predicate as a
        # SUPPRESSION predicate is what made "this machine can banner" read as "a
        # human is reading X": with the panel on X and the window behind another
        # app, every OS surface went quiet while nobody was looking.
        # A DESKTOP CONNECTION'S VISIBILITY IS NO LONGER THE RENDERER'S
        # ``document.visibilityState``. That value says nothing sound about the
        # window: a window behind another app is "visible", and a window Electron
        # is throttling can report "hidden" while the user is reading it. So when
        # a machine-wide delivery presence exists, ITS window state is the
        # authority, and it can both grant and deny. When no presence exists — an
        # older app, or none at all — the per-session flag below stands
        # unchanged, which is what keeps this additive: an old UI's behaviour is
        # byte-identical, and only a new one's occluded-window case changes (a
        # banner IS raised, per the design's matrix).
        # A TERMINAL ATTACH IS COUNTED ONLY WHILE IT IS DISPLAYING THIS SESSION,
        # for the same reason the desktop leg consults window state rather than
        # the socket. A multiplexing TUI retains the outgoing session's
        # connection when the user switches away, so a live attach stopped
        # meaning "on screen" and a gate parked behind one waited in silence for
        # a card painted into a viewer showing something else. ``viewer_watch``
        # carries that fact; a client that never sends it stays counted, so an
        # older viewer behaves exactly as before.
        # SNAPSHOT BEFORE ITERATING. ``_clients`` is mutated by the runtime's
        # own loop on every connect and disconnect, and this predicate is now
        # reached from the SESSION's loop too (the handle's ``_republish`` and
        # ``attach_clients`` callbacks), so a `RuntimeError: dictionary changed
        # size during iteration` is reachable. The fallout would not look like a
        # crash: the failure is caught by the caller and answers "no viewer",
        # i.e. a RESIDENCY decision taken on a failed read, which is how a
        # runtime with a viewer gets reaped.
        return {
            "desktop" if conn.surface == "desktop" else "attach"
            for conn in list(self._clients.values())
            if conn.kind == "attach"
            and (
                (conn.surface != "desktop" and conn.terminal_displaying)
                or (
                    conn.surface == "desktop"
                    and self._desktop_lease_live(conn)
                    and self._desktop_visible(conn)
                )
            )
        }

    def _desktop_visible(self, conn: _ClientConn) -> bool:
        """Whether this session is on a desktop window somebody is looking at."""
        # Whether this session is on a desktop window somebody is looking at.
        # See :meth:`_visible_attach_surfaces` for why the machine-wide answer
        # wins where it exists and the renderer's flag is the fallback where it
        # does not.
        # AN EMPTY ``session_id`` IS NOT EVIDENCE AGAINST THIS SESSION. The
        # publisher blanks the field whenever it cannot vouch for which
        # conversation the window shows (``server/utils/desktop_presence.py``), and
        # a renderer-report lapse blanks it too, so denial on an empty name reads
        # absence of evidence as evidence against — which is precisely what told
        # the operator's own focused, visible app that nobody was at a screen.
        # The per-connection flag is the per-session answer, and it is set by a
        # heartbeat that names THIS session's subscription, so falling through to
        # it is also the pre-presence behaviour the docstring above promises an
        # older app: byte-identical for an old UI.
        # The denied direction is preserved where the record IS evidence: an app
        # naming a DIFFERENT conversation still denies, which is what stops it
        # suppressing a background session's banner while showing someone else.
        try:
            from local_operator.session.runtime.presence import desktop_presence

            presence = desktop_presence(getattr(self, "_config_root", None) or config_dir())
        except Exception:  # noqa: BLE001 — a presence read must never break a gate
            logger.debug("could not read the desktop presence", exc_info=True)
            return conn.desktop_visible
        if not presence.present:
            return conn.desktop_visible
        if not presence.session_id:
            return conn.desktop_visible
        record = getattr(self, "_record", None)
        session_id = str(getattr(record, "session_id", "") or "")
        return presence.attended and presence.session_id == session_id

    def _desktop_attach_recent(self) -> bool:
        """Whether a desktop heartbeat was heard within the lease window (C1)."""
        # Whether a desktop heartbeat was heard within the lease window (C1).
        # The session-scoped sibling of :meth:`_desktop_lease_live`: same 45 s
        # ``DESKTOP_WATCH_LEASE_S`` window, renewed by every accepted
        # ``desktop_watch``, cleared by ``desktop_withdraw`` — and deliberately
        # NOT cleared when the connection carrying it is dropped, which is the
        # whole point (a fully-closed app leaves it honest after the TTL;
        # a dropped-but-live pane does not).
        seen = self._desktop_attach_seen
        return seen > 0.0 and time.monotonic() - seen < DESKTOP_WATCH_LEASE_S

    def _desktop_record_shows_this_session(self) -> bool:
        """Whether the app's own record says it is SHOWING this conversation (C3)."""
        # Whether the app's own record says it is SHOWING this conversation (C3).
        # The narrow reading, and both narrowings are decisions rather than
        # accidents:
        # * ``session_id`` must be NON-EMPTY and equal to THIS session's.
        # An empty name grants nothing — on this machine the record reads
        # ``session_id: ""`` while the operator IS watching (the UI withdraws
        # the name on every transient stream end), so granting on the empty
        # string would make every session on the machine claim an attached
        # interface. A name for ANOTHER conversation is not evidence for this
        # one either.
        # * ``has_window`` must hold: a windowless app is showing nothing, and
        # the record's own reader already enforces that when it builds
        # ``session_id`` — re-checked here so the two readers cannot drift.
        # Read only by :meth:`attached_surfaces`; ``_desktop_visible`` (Tier B)
        # keeps its own §2.3 fallback untouched.
        try:
            from local_operator.session.runtime.presence import desktop_presence

            presence = desktop_presence(getattr(self, "_config_root", None) or config_dir())
        except Exception:  # noqa: BLE001 — a presence read must never break an answer
            logger.debug("could not read the desktop presence", exc_info=True)
            return False
        if not presence.present or not presence.has_window:
            return False
        record = getattr(self, "_record", None)
        session_id = str(getattr(record, "session_id", "") or "")
        return bool(session_id) and presence.session_id == session_id

    def notification_surfaces(self) -> frozenset[str]:
        """Delivery reachability is independent of a person viewing a session."""
        return (
            frozenset({"desktop"})
            if any(
                conn.kind == "attach" and self._desktop_lease_live(conn) and conn.desktop_can_notify
                # SNAPSHOT BEFORE ITERATING (C8). This reader is called BY THE
                # HANDLE (``serving._notification_surfaces``), i.e. from the
                # session's loop, while the runtime's loop registers and drops
                # clients in the same dict. A ``RuntimeError: dictionary changed
                # size during iteration`` is not a crash here — it is caught and
                # answered as "nobody can be notified", which silently costs a
                # parked approval its toast.
                for conn in list(self._clients.values())
            )
            else frozenset()
        )

    def attached_surfaces(self) -> frozenset[str]:
        """Which KINDS of interface can PRESENT a card the operator will see.

        Sibling of :meth:`watching_surfaces`, NOT a replacement. That one answers
        "is a person looking at this session right now" and is the whole of rung 1
        of the notification ladder (``docs/DESKTOP_API.md``, "The notification
        eligibility ladder"). This one answers "is there an interface that could
        show this session a question, and that the operator returns to" — the
        question the MODEL needs, because a question asked now is answered when
        they look, not when they are looking.

        EXTENDED IN ROUND 3 (the transport-bound hole; see
        ``docs/design/attached-interface-signal.md``). The lease above is a fact
        about a SOCKET, and the socket is exactly what a bridge re-dial, a
        renderer stream restart or a runtime swap takes away — so the model was
        told "No interface is attached" while the app was open and the pane was
        mounted. Two bounded, independent terms answer that, either of which can
        grant:

        * the SESSION-SCOPED memory (``_desktop_attach_seen``) — the last
          accepted ``desktop_watch``, kept for the SAME 45 s window
          (``DESKTOP_WATCH_LEASE_S``; not a second constant and not wider) and
          not cleared by a drop. After the TTL with no heartbeat it is honest
          again, and an explicit ``desktop_withdraw`` clears it at once;
        * the app's own record, read narrowly — ``present ∧ has_window`` and a
          non-empty ``session_id`` equal to this session's, for a successor
          runtime booted under a still-open window before the re-dial lands
          (see ``_desktop_record_shows_this_session`` for why an empty name
          grants nothing).

        FOCUS IS DELIBERATELY ABSENT, and it must not be "tidied" into agreement
        with :meth:`_visible_attach_surfaces`. Focus flaps with window z-order,
        and this answer is rendered into the persisted system-prompt tail
        (``prompts_api.build_system_blocks``), so every flap would move a block
        the model carries on every request. A window that is merely not frontmost
        still holds a mounted pane this conversation can be painted into.

        THE DESKTOP CLAUSE IS THE LEASE AND NOTHING ELSE (round 1, MINOR 5). It
        used to read ``lease and (desktop_visible or desktop_can_notify)`` — the
        ``attach_clients()`` clause, on the theory that both asked "could this
        front end present something". That theory costs the model-facing answer
        its stability: ``desktop_visible`` is the app's ``visible &&
        focused``, so on a host with no OS-notification channel
        (``can_notify`` false — the JSON transport, browser dev) the clause
        collapses to ``visible``, and raising and lowering the window flips the
        persisted block and writes a ``[session-state]`` row. The lease is what
        the question actually asked for: it is renewed by a heartbeat that names
        THIS session's subscription and is withdrawn when the pane leaves
        (``desktop_withdraw``; a transient stream end is NOT a withdrawal — the
        memory above deliberately survives it), so "lease live" IS "a pane holds
        this conversation", with no window state and no notification capability
        in it. ``can_notify`` belongs to reachability (:meth:`notification_surfaces`)
        and ``visible`` to attention; neither is attachment.

        The reaper's own count (:meth:`attach_clients`) keeps the extra clause:
        it answers a RESIDENCY question, where an app that can neither show nor
        notify is not a reason to stay up, and the two are now deliberately not
        the same expression.

        A terminal attach is counted even while it is displaying ANOTHER session
        (``terminal_displaying`` False): the connection is the process that can
        paint the card the moment the operator switches back to it. This asks
        about presentation, not about attention.
        """
        attached: set[str] = set()
        # SNAPSHOT BEFORE ITERATING (C8): read from the session's loop while the
        # runtime's own loop registers and drops clients in this dict — the same
        # hazard ``attach_clients`` documents.
        for conn in list(self._clients.values()):
            if conn.kind != "attach":
                continue
            if conn.surface == "desktop":
                if self._desktop_lease_live(conn):
                    attached.add("desktop")
            else:
                attached.add("attach")
        # TWO ADDITIONAL, INDEPENDENT PATHS TO THE SAME ANSWER — either may
        # grant, and both are bounded by their own clocks:
        #
        # * THE SESSION-SCOPED MEMORY (C1). The only desktop fact that does
        #   not die with the socket that carried it, so a live pane's
        #   attachment survives a drop, a re-dial before its re-assert lands,
        #   and a runtime swap's blind window. It holds for the SAME 45 s
        #   ``DESKTOP_WATCH_LEASE_S`` window as the per-connection lease and
        #   is renewed by every accepted ``desktop_watch`` — after the TTL
        #   with no heartbeat it is honest again. NEVER read by
        #   ``attach_clients``/``watching_surfaces``/``_desktop_visible``:
        #   this is a model-facing fact, not a residency or attention one.
        #
        # * THE APPARATUS IS SHOWING THIS SESSION (C3). The app's own
        #   machine-wide record, read narrowly: ``present ∧ has_window`` and
        #   a NON-EMPTY ``session_id`` equal to THIS session's — bounded by
        #   that record's own TTL, which its reader already reaps. It covers
        #   a successor runtime booted under a still-open window before the
        #   bridge's re-dial lands. An EMPTY ``session_id`` grants NOTHING:
        #   on the operator's machine the record reads ``""`` WHILE the
        #   operator is watching (the UI withdraws it on transient stream
        #   ends), so granting there would tell every session on the machine
        #   "an interface is attached". A record naming ANOTHER conversation
        #   is likewise not evidence for this one.
        if "desktop" not in attached and self._desktop_attach_recent():
            attached.add("desktop")
        if "desktop" not in attached and self._desktop_record_shows_this_session():
            attached.add("desktop")
        if self.watch_supported and self.phone_watchers > 0:
            # Reported as ``viewer`` rather than ``daemon``, for the reason given
            # on :meth:`watching_surfaces`: a relay being dialled is true of every
            # session on a machine running ``lop mobile``.
            attached.add("viewer")
        return frozenset(attached)

    def attended_surfaces(self) -> frozenset[str]:
        """Which LOCAL human front ends hold this session: ``attach`` / ``desktop``.

        The fire-time gate for Aida's first-run greeting (review round 1, R-3),
        and deliberately NARROWER than :meth:`attached_surfaces` on exactly two
        axes, because the requirement is "a person is in the TUI or the desktop
        UI on this machine", not "something could present a card":

        * ``locality == "local"`` only. A relayed attach (the mobile daemon's
          dial, a peer's ``/move``) is a remote surface the operator named as
          NOT one the greeting may land on.
        * no ``viewer`` (phone watchers) for the same reason.

        And NOT narrower on focus: a TUI reports no focus at all, and the
        desktop's own focus gating already decides when it presses ``greet``
        (desktop QA round 2 measured delivery ~7 s after focus). The desktop
        clause is the same three bounded terms :meth:`attached_surfaces` uses
        (live lease, the session-scoped 45 s memory, the app's own record naming
        THIS session), so a renderer re-dial does not read as "nobody here".

        WHY THE RUNTIME AND NOT THE PROCESS. The first version of the gate asked
        ``activation.human_surface_present`` (a tty, or the desktop token in this
        process's environment). A TUI's session runs in a DETACHED runtime child
        spawned with ``stdin=DEVNULL`` (``runtime/launch.py``), so that answer
        was "no human" for the one surface the greeting is most often requested
        from. The connection table is the only component that knows.
        """
        attended: set[str] = set()
        # SNAPSHOT BEFORE ITERATING (C8): read from the session's loop while this
        # loop registers and drops clients in the same dict.
        for conn in list(self._clients.values()):
            if conn.kind != "attach" or conn.locality != "local":
                continue
            if conn.surface == "desktop":
                if self._desktop_lease_live(conn):
                    attended.add("desktop")
            else:
                attended.add("attach")
        if "desktop" not in attended and (
            self._desktop_attach_recent() or self._desktop_record_shows_this_session()
        ):
            attended.add("desktop")
        return frozenset(attended)

    def attended_inline_ui_surface(self) -> tuple[str, bool] | None:
        """Best attended surface and whether it supports ``inline-ui-v1``."""
        desktop_conns = [
            conn
            for conn in self._clients.values()
            if conn.kind == "attach"
            and conn.surface == "desktop"
            and self._desktop_lease_live(conn)
        ]
        if desktop_conns:
            return ("desktop", any(conn.inline_ui for conn in desktop_conns))
        if self._desktop_attach_recent() or self._desktop_record_shows_this_session():
            return ("desktop", INLINE_UI_V1 in self._record.capabilities)
        tui_conns = [
            conn
            for conn in self._clients.values()
            if conn.kind == "attach" and conn.surface != "desktop"
        ]
        if tui_conns:
            return ("tui", any(conn.inline_ui for conn in tui_conns))
        return None

    def _note_attended(self) -> None:
        """Tell the session a local human surface just arrived (R-3's re-arm half)."""
        # Tell the session a local human surface just arrived (R-3's re-arm half).
        # A greeting withheld at fire time goes back to ``requested``, and the
        # engine arms ``requested`` only on a reconcile. A runtime that is still
        # warm when the person comes back would otherwise sit on the request until
        # its next persist, so the arrival itself asks for one. Fire-and-forget on
        # the session's loop; a handle without the hook (every non-Aida session's
        # handle answers it as a no-op) costs nothing.
        hook = getattr(self._handle, "aida_attended", None)
        if not callable(hook) or not self.attended_surfaces():
            return

        async def _run() -> None:
            try:
                await self._handle_call_on_session_loop(hook)
            except Exception:  # noqa: BLE001 — a nudge is never worth a connection
                logger.debug("could not tell the session it is attended", exc_info=True)

        try:
            task = asyncio.get_running_loop().create_task(_run())
            # Held so the loop's weak reference cannot collect it mid-flight.
            self._attended_nudges.add(task)
            task.add_done_callback(self._attended_nudges.discard)
        except RuntimeError:
            logger.debug("no running loop to nudge the session from", exc_info=True)

    def tui_input_age_s(self) -> float | None:
        """Seconds since the newest REAL input edge a DISPLAYING terminal reported.

        THE READER BEHIND THE RUNG-4 STAND-DOWN (R6-1). ``serving.
        _tui_viewer_active`` reads this name; before it existed the probe always
        answered ``None`` and the runtime kept bannering the conversation the
        operator was reading, so the ladder's rung 3 and rung 4 disagreed.

        ``None`` is the honest answer for every case this cannot prove, and every
        caller treats it as "raise the banner" (contract §6.3):
        ``None`` when no attach connection ever reported an edge, when the only
        reporters have declared they are showing something else
        (``terminal_displaying`` False), or when the clock cannot be read.

        ONLY THE AGE. The connection keeps one epoch millisecond per the
        ``activity`` op; nothing about what was typed is stored or returned.
        """
        stale: float | None = None
        try:
            now = time.time()
            for conn in list(self._clients.values()):
                if getattr(conn, "kind", "") != "attach":
                    continue
                if not getattr(conn, "terminal_displaying", True):
                    continue
                stamp = int(getattr(conn, "tui_input_at_ms", 0) or 0)
                if stamp <= 0:
                    continue
                age = max(0.0, now - stamp / 1000.0)
                stale = age if stale is None else min(stale, age)
        except Exception:  # noqa: BLE001 — an unreadable table is "cannot tell"
            logger.debug("could not read the TUI input age", exc_info=True)
            return None
        return stale

    def watching_surfaces(self) -> frozenset[str]:
        """Which KINDS of surface have a HUMAN watching this session right now.

        Notification routing needs the kind, not the count: a question goes to
        whatever is actually watching, and only falls out to the OS when
        nothing is.

        **A ``daemon`` connection is NOT somebody watching.** ``"daemon"`` is
        the default kind for an auth frame with no ``client`` field, which is
        exactly what the mobile daemon's ADOPTION dial sends — and that dial
        covers every session on the machine and is held open permanently
        (`mobile/daemon.py::_dial`). Counting it meant that on any machine
        running ``lop mobile`` no parked approval ever sent a notification,
        the gate held ~283 MB for 24 h, and the model was told a human was
        watching (round 3, B1). ``process.py::_viewer_attached`` reads this
        same table and counts only ``"attach"`` for exactly this reason.

        **A PHONE THAT IS BEING LOOKED AT REGISTERS THROUGH ``watch``.**
        ``phone_watchers`` is incremented by the ``watch`` control op, which
        the daemon pushes when a session's SSE subscriber count crosses 0↔N
        (`mobile/daemon.py::notify_watch_transition`) — i.e. exactly when a
        person opens or closes the session on their phone. That is the signal
        production already produces, and reading anything else is how round 3
        traded B1's false positive for a false negative: the fix introduced a
        parallel `note_viewer_active` mechanism that NOTHING called, so a user
        reading the session on their phone got a desktop toast for a card
        already on their screen, and the model was told nobody could answer
        (round 4, R1/Q1).

        ``watch_supported`` guards the mixed-version case for us: it latches
        on the first ``watch``/``unwatch`` ever seen, so a daemon too old to
        send the op leaves it False and this reports no phone rather than
        inventing one. That matches the reaper's reading of the same pair.

        Deliberately the live connection table rather than a cached flag:
        surfaces come and go constantly, and a stale answer here means a
        notification delivered to a surface that has gone away.
        """
        watching = self._visible_attach_surfaces()
        if self.watch_supported and self.phone_watchers > 0:
            # Reported as ``viewer`` rather than ``daemon`` so a reader cannot
            # confuse "a relay is connected" (true of every session on a
            # machine running `lop mobile`) with "a person is looking".
            watching.add("viewer")
        return frozenset(watching)

    def _location_authority_admitted(self, frame: dict[str, Any], conn: _ClientConn) -> bool:
        """Admission gate for location fix/cancel ops on EVERY connection kind."""
        # Admission gate for location fix/cancel ops on EVERY connection kind.
        # Why separate from ``AUTHORITY_OPS``: ``location_cancel*`` and
        # ``location_provide_local`` are NOT authority-loosening transitions in
        # ``harness.approval.AUTHORITY_OPS`` (pinning ``derived == AUTHORITY_OPS``
        # in ``test_approval_authority_seam``), yet an unproven bare ``attach``
        # socket must never settle a parked location prompt or cancel one.
        # Admitted callers:
        # - This runtime's spawn-capability proof (``operator_cap``), e.g. trusted
        # local desktop/bridge host or the daemon courier running in that spawner
        # process (``operator_cap`` is memory-only and never in the run record).
        # Proving it once also binds ``conn.daemon_location_authority`` for the
        # life of this authenticated connection.
        # - Never ``conn.kind == "daemon"`` alone: ``kind`` is self-asserted by any
        # socket holding the on-disk ``control_key``.
        # - ``location_provide`` carrying a verified hardware-key/operator
        # signature on this exact frame and fix digest. Records the verified
        # ``(request_id, operator_sig)`` pair in RAM (consumed once by
        # ``_dispatch``) so ``operator_cert.device_id`` is trusted ONLY for a
        # signature-verified frame, never a body/cert field attached to a
        # capability-only frame.
        # An explicit fix signature must verify even on an authenticated
        # courier connection. Otherwise a bad digest or replay could fall
        # through to the daemon's independent proof of transport custody.
        op = frame.get("op")
        if op == "location_provide" and frame.get("operator_sig") is not None:
            signature, _challenge = self._operator_signature_check(frame, conn)
            if signature is True:
                pairs = getattr(self, "_loc_sig_ok_pairs", None)
                if pairs is None:
                    pairs = self._loc_sig_ok_pairs = set()
                pairs.add(
                    (
                        str(frame.get("request_id") or ""),
                        str(frame.get("operator_sig") or ""),
                    )
                )
                return True
            return False
        capability = request_proof_ok(
            supplied=frame.get("operator_cap"),
            held=self._operator_cap,
            client_nonce=conn.operator_nonce,
            server_salt=conn.operator_salt,
        )
        if capability:
            conn.daemon_location_authority = True
            return True
        if getattr(conn, "daemon_location_authority", False):
            return True
        if self._location_courier_ok(frame, conn, str(frame.get("op") or "")):
            return True
        return False

    def _location_courier_ok(self, frame: dict[str, Any], conn: _ClientConn, op: str) -> bool:
        """Per-frame HMAC proof from the local ``lop mobile`` daemon courier.

        True ONLY for ``location_provide`` / ``location_cancel`` with a 32-byte
        RAM key, this connection's fresh ``location_courier_nonce`` and a matching
        ``hmac.compare_digest`` over the canonical NUL-joined fields. Never sets
        ``conn.daemon_location_authority`` and never grants ``loc_local_operator``.
        """
        if op not in ("location_provide", "location_cancel"):
            return False
        key = getattr(self, "_location_courier_key", None)
        if not isinstance(key, bytes) or len(key) != 32:
            return False
        nonce_conn = getattr(conn, "location_courier_nonce", "")
        if not nonce_conn:
            return False
        return courier_auth.verify_proof(
            key,
            conn_nonce=str(nonce_conn),
            pid=str(self._record.pid),
            op=op,
            frame=frame,
            proof=frame.get("courier_proof"),
        )

    def _schedule_courier_key_push(
        self, *, immediate: bool = False, conn_writer: Any = None
    ) -> None:
        """Coalesced single-flight push of the courier key to the local daemon."""
        # Coalesced single-flight push of the courier key to the local daemon.
        # Never blocks the event loop on the daemon being up: socket/``lsof``/
        # ``/proc`` work runs in ``asyncio.to_thread`` after a UDS existence stat.
        # Each new daemon connection's writer pushes immediately once (self-heal
        # on redial); repeated churn after a success is rate-limited to 3 s, and
        # failed pushes retry sub-second ONLY while the UDS socket file exists
        # (daemon running). Missing UDS exits cleanly with zero socket calls.
        try:
            if self._closed.is_set():
                return
        except Exception:  # noqa: BLE001
            return
        is_new_conn = conn_writer is not None and conn_writer is not self._loc_courier_last_writer
        if conn_writer is not None:
            self._loc_courier_last_writer = conn_writer
        self._loc_courier_pending = True
        if immediate or is_new_conn:
            self._loc_courier_pending_immediate = True
        if self._loc_courier_wake is None:
            self._loc_courier_wake = asyncio.Event()
        inflight = self._loc_courier_inflight
        if inflight is None or inflight.done():
            self._loc_courier_inflight = asyncio.create_task(self._courier_push_loop())
        else:
            self._loc_courier_wake.set()

    async def _courier_wait_or_wake(self, delay: float) -> None:
        if self._loc_courier_wake is None:
            self._loc_courier_wake = asyncio.Event()
        if self._loc_courier_pending_immediate:
            return
        self._loc_courier_wake.clear()
        if self._loc_courier_pending_immediate:
            return
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._loc_courier_wake.wait(), timeout=max(0.01, delay))

    def _courier_uds_present(self) -> bool:
        """Whether the local daemon's courier bootstrap endpoint exists."""
        # Stat-only POSIX gate: never `connect` a UDS path that is absent (ENOENT
        # churn tripped UI isolation tripwires and wasted retries on idle
        # runtimes with no daemon). Windows named pipes have no filesystem inode;
        # daemon-attach and writer-gated `_push_soon` keep those pushes lazy.
        if os.name == "nt":
            return True
        try:
            cfg_root = getattr(self, "_config_root", None)
            if cfg_root is None:
                from local_operator.paths import config_dir as _cd

                cfg_root = _cd()
            return os.path.exists(courier_auth.posix_socket_path(cfg_root))
        except Exception:  # noqa: BLE001 — stat failure means do not connect
            return False

    async def _courier_push_loop(self) -> None:
        try:
            while not self._closed.is_set():
                now = time.monotonic()
                if not self._loc_courier_pending_immediate and self._loc_courier_last_ok > 0.0:
                    next_due = self._loc_courier_last_ok + 3.0
                    if now < next_due:
                        await self._courier_wait_or_wake(next_due - now)
                        continue
                self._loc_courier_pending = False
                self._loc_courier_pending_immediate = False
                self._loc_courier_last_push = time.monotonic()
                ok = await self._courier_push_once()
                if self._closed.is_set():
                    return
                if ok:
                    self._loc_courier_last_ok = time.monotonic()
                    self._loc_courier_failures = 0
                    if not self._loc_courier_pending:
                        return
                else:
                    if not self._courier_uds_present():
                        # No daemon UDS bound: stop with zero background work.
                        # Daemon attach (`kind == "daemon"`) or next immediate
                        # trigger starts a fresh loop once the daemon is up.
                        return
                    self._loc_courier_failures += 1
                    # Daemon UDS bound but transient push/lookup failure: short
                    # bounded backoff (0.15 s .. 1.0 s) until push lands.
                    delay = min(1.0, 0.15 * (2 ** min(self._loc_courier_failures - 1, 3)))
                    await self._courier_wait_or_wake(delay)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("location courier push loop ended (%s)", type(exc).__name__)

    async def _courier_push_once(self) -> bool:
        try:
            if not self._courier_uds_present():
                return False
            cfg_root = getattr(self, "_config_root", None)
            if cfg_root is None:
                from local_operator.paths import config_dir as _cd

                cfg_root = _cd()
            daemon_port = self._location_courier_daemon_port
            if not isinstance(daemon_port, int) or isinstance(daemon_port, bool):
                daemon_port = None
            return bool(
                await asyncio.to_thread(
                    courier_auth.push_key_to_daemon,
                    key=self._location_courier_key,
                    session_id=str(self._record.session_id),
                    config_dir=str(cfg_root),
                    daemon_port=daemon_port,
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — daemon may simply not be running
            logger.debug("location courier push skipped (%s)", type(exc).__name__)
            return False

    def _cancel_location_courier_tasks(self) -> None:
        for task in (
            getattr(self, "_loc_courier_inflight", None),
            getattr(self, "_loc_courier_timer", None),
        ):
            if task is not None and not task.done():
                task.cancel()

    def _authority_admitted(self, frame: dict[str, Any], conn: _ClientConn) -> bool:
        """Whether this frame may reach an authority-INCREASING sink."""
        # Whether this frame may reach an authority-INCREASING sink.
        # True for every frame that is not in :data:`_AUTHORITY_OPS` — the
        # overwhelming majority of traffic, and the set whose authorization really
        # is the record key alone. For an increasing frame, the answer comes from
        # :func:`local_operator.harness.approval.admit_increasing`, which consults
        # BOTH sources: THIS CONNECTION's proof of the runtime's spawn capability,
        # and a verified OPERATOR or DEVICE signature (issue #1310 revision 2; the
        # run-scoped supervisor credential joins them in stage E).
        # The connection is taken rather than reached for because both sources are
        # bound to it: the client's nonce came in on the auth frame that created
        # ``conn`` and the salt was minted for it, so a capability proof is only
        # ever valid where it was produced — and a challenge is minted per
        # connection for the same reason, so a signature harvested on one socket
        # cannot be presented on another.
        # The classification is by OP plus the fields that op carries, and it is
        # deliberately NOT by the handle method or by the resulting value: a frame
        # is judged before anything is dispatched, so a refused request cannot
        # have had a partial effect on the way to being refused.
        if frame.get("op") in (
            "location_provide",
            "location_provide_local",
            "location_cancel",
            "location_cancel_local",
        ):
            return self._location_authority_admitted(frame, conn)
        if frame.get("op") not in _AUTHORITY_OPS:
            return True
        authority = frame_authority(frame)
        if authority is None or authority == "ordinary":
            return True
        # TWO SOURCES, COMBINED IN THE STDLIB-ONLY MODULE (revision 2). The
        # runtime maps the frame to two facts and the PREDICATE answers: the
        # spawn capability's per-connection proof (the interactive console, which
        # must stay prompt-free), and a verdict on an operator/device signature
        # (the attached pane, the desktop backend for a session it did not start,
        # the CLI for a background-started run, and — stage D — the phone). The
        # crypto that produces the verdict stays in ``local_operator.operator
        # .verify``, which imports ``cryptography`` lazily; this method never
        # learns how a signature is checked.
        capability = request_proof_ok(
            supplied=frame.get("operator_cap"),
            held=self._operator_cap,
            client_nonce=conn.operator_nonce,
            server_salt=conn.operator_salt,
        )
        signature, challenge = self._operator_signature_check(frame, conn)
        admitted = admit_increasing(capability=capability, signature=signature)
        if admitted and frame.get("op") == "bridge_decide":
            # TB-02 P1: the one-shot ask-bound grant the decision needs is
            # minted HERE, on the admission this seam just granted (capability
            # proof or a verified operator/device signature). The dispatcher
            # consumes it at the point of effect; without it there is no POST.
            # Memory-only; see approval.py's grant table.
            from local_operator.harness.approval import mint_bridge_decide_grant

            # The signed PROOF rides with the grant ONLY when the signature
            # verdict is True: a headless node's extension re-verifies it before
            # approving a site (``browser_bridge/site_approval.py``). A
            # capability admission (the node's own console) carries none, which
            # the extension refuses as ``unsigned_decision`` — the operator, not
            # whoever holds the node, decides a site. Nor does an answer signed
            # by a DEVICE certificate (a paired phone): the extension knows only
            # the anchor point, so it could only call that signature "bad";
            # without proof it says "answer from your own computer", which is
            # the remedy (review R1-4).
            proof = (
                {
                    "operator_sig": str(frame.get("operator_sig") or ""),
                    "operator_key_id": str(frame.get("operator_key_id") or ""),
                    "challenge": challenge,
                }
                if (
                    signature is True
                    and challenge
                    and frame.get("operator_cert") is None
                    and not frame.get("operator_window_cert")
                )
                else None
            )
            mint_bridge_decide_grant(
                session_id=str(self._record.session_id),
                ask_id=str(frame.get("ask_id") or ""),
                question_id=str(frame.get("question_id") or ""),
                word=str(frame.get("word") or ""),
                proof=proof,
            )
        if not admitted:
            # Logged because the two refusals have different causes and only
            # one of them is an attack: a capability miss is a follower or a
            # model-authored child, a FALSE signature verdict is somebody
            # presenting a signature that did not hold.
            logger.info(
                "control: refused an authority-increasing %s (capability=%s signature=%s) on "
                "session %s",
                frame.get("op"),
                capability,
                signature,
                self._record.session_id,
            )
        return admitted

    def _presence_window_s(
        self, action: str, request_id: str, anchor: OperatorAnchor | None
    ) -> int:
        """Effective Touch ID presence window (seconds) for this action, or `0`."""
        # Effective Touch ID presence window (seconds) for this action, or `0`.
        # Returns `0` unless ALL hold: a usable anchor whose backend is
        # ``secure-enclave`` with ``presence is True`` (Touch ID is enrolled as this
        # Mac's operator presence backend), `window_action_allowed(action,
        # request_id)` — so non-site Team Bridge `bridge_decide` decisions
        # (`approve`/`deny` words on `ask#question#word`) ARE covered, while `answer`
        # phone-ask proofs and `site:v1:` extension-verified cards stay on the main
        # key because an external verifier checks `operator_sig` against the main
        # anchor point — and a positive configured `operator.presence_window_s`
        # (default 900, clamped `[0, 900]`). Because BOTH the `operator_challenge` ack and
        # `_operator_signature_check` call this same helper, setting
        # `operator.presence_window_s: 0` disables warm-window acceptance on this
        # live runtime on the very next check — already-minted grants stop being
        # honoured without waiting for expiry.
        if (
            anchor is None
            or anchor.backend != "secure-enclave"
            or anchor.presence is not True
            or not operator_verify.window_action_allowed(action, request_id)
        ):
            return 0
        from local_operator.operator.window_config import effective_config_window_s

        return effective_config_window_s(config_dir())

    def _operator_signature_verdict(self, frame: dict[str, Any], conn: _ClientConn) -> bool | None:
        """The verdict alone; see :meth:`_operator_signature_check`."""
        return self._operator_signature_check(frame, conn)[0]

    def _operator_signature_check(
        self, frame: dict[str, Any], conn: _ClientConn
    ) -> tuple[bool | None, str]:
        """``(verdict, challenge)``: ``True``/``False`` when a signature was."""
        # ``(verdict, challenge)``: ``True``/``False`` when a signature was
        # offered, ``None`` when not; the challenge it consumed (``""`` when none
        # was), which a site approval's proof needs because the extension
        # re-verifies the same signed message.
        # THE CHALLENGE IS CONSUMED HERE, before verification, and that is the
        # replay defence rather than a detail: a popped challenge cannot be
        # presented a second time, so a captured signature (and the ``operator_sig``
        # that carries it) has exactly one use. Pop-then-fail also means a client
        # whose signature was refused must ask for a NEW challenge, which it does
        # on its next attempt — the alternative, verifying first and popping on
        # success, would let a flood of replays re-verify forever and would let a
        # race present one challenge twice.
        # A missing challenge is a refusal rather than "not offered": a frame that
        # CARRIES a signature is claiming authority, and a claim with no live
        # challenge behind it is exactly what a replay looks like.
        target = signature_target(frame)
        if target is None:
            return None, ""
        supplied = frame.get("operator_sig")
        if supplied is None:
            return None, ""
        action, request_id = target
        entry = conn.operator_challenges.pop((action, request_id), None)
        if entry is None:
            return False, ""
        challenge, expires_at = entry
        if time.monotonic() > expires_at:
            return False, ""
        # The runtime-wide count follows the CONSUME as well as the mint: a
        # challenge handed back here is spent, and leaving it in the aggregate
        # would let a subject that never signs slowly fill the runtime's budget
        # with dead entries it minted itself.
        self._live_challenges.pop(challenge, None)
        loaded = self._anchor_cache.get()
        anchor = loaded.anchor if loaded.usable else None
        device_spki = self._device_cert_point(frame.get("operator_cert"), anchor)
        # A location signature binds the fix itself, not just the request id:
        # mobile signs DOMAIN + lp(action) + lp(sid) + lp(rid) + lp(challenge)
        # + lp(location_digest). Recompute the digest from the SERVER-RECEIVED
        # fix fields (never trust a client-supplied location_digest string) and
        # append it as ``extra`` so changing any coordinate by 1e-7 fails the
        # signature. Challenge is already consumed above either way.
        loc_extra = ""
        if action == "location" and frame.get("op") == "location_provide":
            from local_operator.places.broker import (
                compute_location_digest,
                valid_location_digest_inputs,
            )

            _lat, _lng, _acc = frame.get("lat"), frame.get("lng"), frame.get("accuracy_m")
            _nonce, _rm = frame.get("nonce"), frame.get("recorded_at_ms")
            try:
                if not valid_location_digest_inputs(
                    lat=_lat, lng=_lng, accuracy_m=_acc, nonce=_nonce, recorded_at_ms=_rm
                ):
                    return False, str(challenge)
                loc_extra = compute_location_digest(
                    lat=cast(Any, _lat),
                    lng=cast(Any, _lng),
                    accuracy_m=cast(Any, _acc),
                    nonce=cast(str, _nonce),
                    recorded_at_ms=cast(int, _rm),
                )
            except Exception:  # noqa: BLE001 — fail closed, challenge spent
                return False, str(challenge)
        verdict = operator_verify.signature_verdict(
            action=action,
            session_id=self._record.session_id,
            request_id=request_id,
            challenge=challenge,
            signature_hex=supplied,
            operator_spki=anchor.spki if anchor is not None else None,
            operator_key_id=frame.get("operator_key_id") or "",
            operator_cert=frame.get("operator_cert"),
            device_spki=device_spki,
            now=int(time.time()),
            window_cert=frame.get("operator_window_cert"),
            window_s=self._presence_window_s(action=action, request_id=request_id, anchor=anchor),
            anchor_backend=anchor.backend if anchor is not None else "",
            extra=loc_extra,
        )
        return verdict, str(challenge)

    async def _phone_answer_proof(
        self, op: str, frame: dict[str, Any], conn: _ClientConn
    ) -> tuple[bool, str]:
        """``(signed, reason)`` for one ask answer; ``(False, "")`` when not the phone's."""
        # ``(signed, reason)`` for one ask answer; ``(False, "")`` when not the phone's.
        # DECIDES A LABEL, NEVER ADMISSION. An ask answer is an ordinary op, so
        # nothing here may raise or refuse: every failure is a reason token, the
        # answer is applied, and it is recorded as ``remote``.
        # THE CHALLENGE IS SPENT FIRST, before any check that could fail, for
        # :meth:`_operator_signature_check`'s reason: a presented signature has
        # exactly one use whatever becomes of it.
        if op not in answer_proof.OP_TO_ACT or not _is_phone_relay(conn):
            return False, ""
        signature = frame.get("operator_sig")
        if signature is None:
            return False, answer_proof.UNSIGNED
        ask_id = frame.get("ask_id")
        if not isinstance(ask_id, str):
            return False, answer_proof.MALFORMED
        entry = conn.operator_challenges.pop((answer_proof.CHALLENGE_ACTION, ask_id), None)
        if entry is None:
            return False, answer_proof.CHALLENGE_MISSING
        challenge, expires_at = entry
        self._live_challenges.pop(challenge, None)
        if time.monotonic() > expires_at:
            return False, answer_proof.CHALLENGE_EXPIRED
        try:
            reason = await self._judge_phone_answer(op, frame, ask_id, signature, challenge)
        except (ValueError, TypeError):
            # The answers, images or signature are not a shape a phone would have
            # signed. ``binascii.Error`` is a ``ValueError``.
            reason = answer_proof.MALFORMED
        except Exception:  # noqa: BLE001 — a proof check must never cost the answer
            logger.warning("phone answer proof check failed for ask=%r", ask_id, exc_info=True)
            reason = answer_proof.MALFORMED
        return reason == answer_proof.OK, reason

    async def _judge_phone_answer(
        self, op: str, frame: dict[str, Any], ask_id: str, signature: object, challenge: str
    ) -> str:
        """The verdict on one signed answer whose challenge was live and is now spent.

        The question is read from THIS runtime's store, never from the frame: the
        relay carried both the question to the phone and the answer back, so its
        copy of either is what is being checked.
        """
        loaded = self._anchor_cache.get()
        mode = answer_proof.mode_for(loaded)
        if not mode["counts"]:
            return str(mode["reason"])
        point = self._device_cert_point(frame.get("operator_cert"), loaded.anchor)
        if point is None:
            return answer_proof.DEVICE_REFUSED
        view = await self._ask_proof_view(ask_id)
        if view is None:
            return answer_proof.ASK_UNKNOWN
        if not isinstance(signature, str):
            return answer_proof.MALFORMED
        message = answer_proof.message_for(
            session_id=str(self._record.session_id),
            ask_id=ask_id,
            act=answer_proof.OP_TO_ACT[op],
            questions=view["questions"],
            answers=frame.get("answers"),
            images=frame.get("images"),
            challenge=challenge,
        )
        held = operator_verify.verify_signature(
            spki=point, message=message, signature=bytes.fromhex(signature)
        )
        return answer_proof.OK if held else answer_proof.SIGNATURE_MISMATCH

    async def _ask_proof_view(self, ask_id: str) -> dict[str, Any] | None:
        """The stored ask a proof is checked against, read on the session's loop."""
        probe = getattr(self._handle, "ask_proof_view", None)
        if not callable(probe):
            return None
        view = await self._handle_call_on_session_loop(probe, ask_id)
        return view if isinstance(view, dict) else None

    async def _phone_answer_report(
        self, ask_id: str, stamped: str, authority: _ConnectionAuthority
    ) -> dict[str, Any]:
        """What the phone's reply says about the label that was RECORDED.

        Read back from the store after the write, because the record keeps the
        weakest of every write to the ask and the stamp describes only this one. A
        failed read falls back to the stamp rather than failing a recorded answer.
        """
        recorded = ""
        try:
            view = await self._ask_proof_view(ask_id)
            recorded = str((view or {}).get("answered_surface") or "")
        except Exception:  # noqa: BLE001 — the answer is already recorded
            logger.debug("could not read back the answer label", exc_info=True)
        return answer_proof.reply_block(
            stamped=str(stamped), recorded=recorded, reason=authority.phone_reason
        )

    def _device_cert_point(self, certificate: object, anchor: Any) -> bytes | None:
        """The device point behind a certificate, verified once per TTL."""
        # The device point behind a certificate, verified once per TTL.
        # A SHORT TTL rather than a permanent cache, and lazily rather than at
        # startup, for the two facts the design names: most sessions never see a
        # device frame, and a certificate can be REVOKED (an edit to the root-owned
        # anchor) — an unlimited cache would keep honouring a revoked phone for the
        # lifetime of a session that can run for days. The cache is keyed by the
        # certificate string, so a different certificate is always verified rather
        # than matched against a stale answer.
        # TWO WINDOWS, ONE ENTRY. What the anchor decides survives the entry for
        # ``ANCHOR_REFRESH_S`` at most: an ADMITTED point is re-checked against the
        # anchor on every use (so a revocation or a de-listing made after that entry was
        # filled takes effect within one anchor window, not only on a restart — the
        # anchor it is checked against is the caller's snapshot, refreshed every
        # ``ANCHOR_REFRESH_S``), and a REFUSAL expires after the same window rather than after
        # ``_DEVICE_CERT_TTL_S``, because listing is the transition a HUMAN causes and
        # the phone has to be admitted within the time the confirming copy promises
        # (agent review round 1, m2). Only the expensive half — the operator signature
        # and the expiry, which cannot change — is reused for the full certificate
        # TTL.
        if not isinstance(certificate, str) or not certificate:
            return None
        if anchor is None:
            return None
        cached = self._device_certs.get(certificate)
        now = time.monotonic()
        if cached is not None and cached[1] > now:
            # ADMISSION IS RE-CHECKED ON EVERY USE, even on a cache hit (agent
            # review round 6, R6-1 — the second half of it, and the half the
            # certificate TTL alone does not cover). What is cached is the
            # EXPENSIVE half: the signature and expiry verification, which cannot
            # change. Whether the anchor ADMITS the certificate's device can, and it
            # is the operator's own action — so it is read from the anchor every time
            # rather than frozen for `_DEVICE_CERT_TTL_S`. Without this, a device
            # revoked (or de-listed) while a runtime was running kept acting for up
            # to five minutes after the anchor re-read that was meant to stop it.
            point, _deadline, device_id, device_key = cached
            if point is None:
                return None
            return None if not device_is_admitted(anchor, device_id, device_key) else point
        parsed = operator_verify.read_device_cert(certificate)
        point = operator_verify.verify_device_cert(
            certificate, operator_spki=anchor.spki, now=int(time.time()), parsed=parsed
        )
        device_id = parsed.device_id if parsed is not None else ""
        device_key = parsed.spki if parsed is not None else b""
        if point is not None:
            # A certificate that does not ADMIT its device is refused here, at the
            # point its identity is known: ``verify_device_cert`` deliberately knows
            # nothing about admission (it checks a signature and an expiry), and
            # whether the anchor lists — or has revoked — this device is a property
            # of the anchor, while whether the declared id is the KEY's id is a
            # property of the statement the signature just covered.
            if not device_is_admitted(anchor, device_id, device_key):
                point = None
        deadline = now + (
            _DEVICE_CERT_TTL_S
            if point is not None
            # A REFUSAL IS CACHED FOR THE ANCHOR WINDOW, NOT THE CERTIFICATE TTL
            # (agent review round 1, m2). What was cached as "this certificate is
            # refused" was safe while the only anchor-driven transition was
            # admit -> revoked; listing introduced the REVERSE, and the human's own
            # gesture is what causes it. Frozen for five minutes, a phone the person
            # had just confirmed kept being refused with the very copy telling them
            # to confirm it — against the split's "accepted within 30 s" cell
            # (``ANCHOR_REFRESH_S``). The two directions now cost their own
            # window: a refusal expires with the anchor re-read it depends on, a
            # verified point keeps the certificate TTL, because re-verifying it on
            # every frame would buy nothing (a signature does not become valid).
            else min(_DEVICE_CERT_TTL_S, _ANCHOR_REFRESH_S)
        )
        self._device_certs[certificate] = (point, deadline, device_id, device_key)
        if len(self._device_certs) > _MAX_CACHED_DEVICE_CERTS:
            # Bounded: a client can present a new certificate string on every
            # frame, and an unbounded cache keyed by attacker-chosen strings is a
            # memory leak with an on-demand trigger.
            self._device_certs.clear()
        return point

    def _connection_may_loosen(self, frame: dict[str, Any], conn: _ClientConn) -> bool | None:
        """Whether THIS connection has PROVEN it may loosen this session's gate."""
        # Whether THIS connection has PROVEN it may loosen this session's gate.
        # ``True``, or ``None`` for "it has not said", which the sentence builders
        # read as the conservative branch. Never ``False``: a follower and a
        # capable console must not be indistinguishable by accident, and the
        # distinction that matters is "proved" vs "did not".
        # WHY NOT ``_authority_admitted`` ON A SYNTHETIC FRAME. That predicate
        # reads the proof off the ``frame`` it is handed, and a frame constructed
        # here has none — so it answered a constant ``False`` and told a console
        # that had just loosened the gate that loosening "has to come from the
        # window that started it" (agent review round 3, R3-1 = UX U10 = QA Q6:
        # measured on production objects, on both the desktop and the phone).
        # Passing the REQUEST frame instead is not a fix either: the request is
        # ordinary, so an ordinary op would answer "may loosen" for a follower.
        # What CAN be verified here is the HANDSHAKE proof: HMAC over THIS
        # connection's nonce and salt, computable only by a process holding the
        # capability. A client that spawned this runtime has both; a follower, an
        # impostor holding the rewritten record, and a relay forwarding someone
        # else's frames do not — the proof is bound to the connection's own nonce
        # and salt, so another connection's proof does not verify here.
        # AND THE OPERATOR SOURCE (revision 2). A LOCAL connection to a runtime with
        # a usable anchor may loosen too — it asks for a challenge, signs it, and
        # the signature costs one presence gesture. That is precisely the capability
        # this revision restores, so reporting ``None`` here would tell an attached
        # pane that loosening has to come from the window that started the session
        # while the pane is about to do it successfully.
        # ``local`` was once the whole of the condition, and the paragraph that said so
        # described stage D as unlanded (it was read by exactly the person reasoning
        # about a phone's refusal, so it is corrected rather than left: UX round 6,
        # U8). Stage D IS on this branch, and what widened is one call down: see
        # ``_local_operator_available``, which answers ``True`` for a REMOTE
        # connection whose device certificate verifies under the anchor — the phone,
        # whose authority does not depend on who spawned the runtime.
        if self._local_operator_available(frame, conn):
            return True
        if self._operator_cap is None:
            return None
        supplied = frame.get("operator_handshake")
        if not is_wire_hex(supplied) or not conn.operator_nonce or not conn.operator_salt:
            # Not proved: an unchanged client (the field is optional and
            # additive), a follower, or a relay. The conservative sentence is
            # the right answer for all three, and for a capable client on an
            # older build it is only cosmetically wrong until it updates.
            return None
        if not handshake_proof_ok(
            supplied=supplied,
            held=self._operator_cap,
            client_nonce=conn.operator_nonce,
            server_salt=conn.operator_salt,
        ):
            return None
        return True

    def _local_operator_available(self, frame: dict[str, Any], conn: _ClientConn) -> bool:
        """Whether THIS connection could carry out a loosening by signing."""
        # Whether THIS connection could carry out a loosening by signing.
        # Reads the anchor through the runtime's own cache, so the answer is the
        # same anchor the seam will verify against and cannot drift from it. The
        # server's own capability is deliberately NOT consulted: it is the
        # SPAWNER's proof, and the point of the revision is that a connection
        # without it can still hold authority.
        # THREE ANSWERS, and the third is what stage D widened — this predicate is
        # the single line the earlier revision named as the one that would:
        # * LOCAL, on a host with a usable anchor: yes. One presence gesture, and
        # an attached pane or the desktop backend is precisely the capability
        # this revision restores.
        # * REMOTE without a paired device: no. The relay cannot mint a signature,
        # and answering yes would put ``/approvals auto`` in a report on a
        # surface that cannot carry it out — the dead end UX round 2 removed.
        # * REMOTE with a device certificate that VERIFIES under the anchor: yes.
        # That is the phone, and it is the whole point of the stage: its
        # authority does not depend on who spawned the runtime.
        del frame
        if conn.locality == "local":
            return self._anchor_cache.get().usable
        return self._paired_device_can_sign(conn)

    def _paired_device_can_sign(self, conn: _ClientConn) -> bool:
        """Whether this connection declared a device certificate the anchor vouches for."""
        # Whether this connection declared a device certificate the anchor vouches for.
        # Goes through ``_device_cert_point`` rather than a verification of its own,
        # and that is the load-bearing part: that helper is where the certificate is
        # checked under the anchored key, where the anchor's REVOCATION list is
        # consulted, and where the TTL cache lives. A second verification path here
        # could answer "yes" for a phone the seam would then refuse — the same class
        # of drift the refusal copy's single-sentence rule exists to prevent.
        loaded = self._anchor_cache.get()
        anchor = loaded.anchor if loaded.usable else None
        if anchor is None or not conn.device_certificate:
            return False
        return self._device_cert_point(conn.device_certificate, anchor) is not None

    def _expire_challenges(self, conn: _ClientConn, now: float) -> None:
        """Drop this connection's spent-by-time challenges before minting another."""
        # Drop this connection's spent-by-time challenges before minting another.
        # Pruning on MINT rather than on a timer: there is no background task here
        # on purpose (a runtime that woke on a timer to sweep a per-connection map
        # would be paying for every idle viewer), and the failure mode pruning
        # prevents — a client that asks and never signs — is bounded by
        # ``_MAX_CHALLENGES_PER_CONN`` in any case.
        # The runtime-wide map is pruned on the same two events (a mint and a
        # consume), and it needs no timer for the same reason: every entry it holds
        # is one of the entries in some connection's map, so anything it can forget
        # has already been forgotten here, and any VALUABLE entry has a deadline.
        # THE RE-INSERTION BELOW CANNOT GROW THAT MAP (agent review round 7, N-2),
        # which is worth the half-sentence because it reads as though it could: it
        # refreshes deadlines only for entries ALREADY COUNTED AT MINT — a challenge
        # in this connection's map was inserted into the runtime map by the mint that
        # created it, under the ``_MAX_LIVE_CHALLENGES`` check — and the second loop
        # drops the expired ones. So the map's size is what the bound says it is,
        # whether or not this runs.
        stale = [key for key, (_, deadline) in conn.operator_challenges.items() if deadline < now]
        for key in stale:
            conn.operator_challenges.pop(key, None)
        for challenge, deadline in [
            (value[0], value[1]) for value in conn.operator_challenges.values()
        ]:
            self._live_challenges[challenge] = deadline
        for challenge in [
            challenge for challenge, deadline in self._live_challenges.items() if deadline < now
        ]:
            self._live_challenges.pop(challenge, None)

    async def _on_request(self, frame: dict[str, Any], conn: _ClientConn) -> None:
        # A FRAME THAT IS NOT AN OBJECT MUST NOT REACH `.get`, and the guard is
        # HERE rather than at the reader's parse because this is the line that
        # actually dereferences it: `op`/`req` are read BEFORE the `try` below,
        # so an `AttributeError` from them escapes this method entirely, sails
        # past the reader loop's `ConnectionResetError`/`BrokenPipeError`
        # handler, and reaches the `finally` that drops the client — killing the
        # session for a junk frame, which is the exact death the oversized-line
        # fix exists to prevent (review round 1, MAJOR-2).
        #
        # `json.loads` is the source: it succeeds on any JSON SCALAR, so a
        # discarded oversized line whose surviving tail happens to read `12345`,
        # `null`, `true`, `"str"` or `[1,2]` parses cleanly and arrives here as
        # an int/None/bool/str/list. That tail is now reachable in the ordinary
        # course of events precisely because the reader loop survives an
        # oversized frame instead of dying on it.
        #
        # Guarding at this seam rather than at the parse also covers the other
        # callers — a future dispatch route, and the tests that drive this
        # method directly — so the "discard and keep the connection" promise the
        # reader loop's log line makes is total rather than route-specific
        # (review round 1, NIT-2).
        #
        # DROPPED, not answered: an error reply is keyed by `req`, and a frame
        # that is not an object carries no `req` to answer on. One DEBUG line,
        # because the sender is a broken or ancient peer rather than the
        # operator, and the reader loop already logged the oversized frame that
        # produced the tail at `error`.
        if not isinstance(frame, dict):
            logger.debug(
                "session runtime: ignoring a non-object frame (%s) from %s client %s",
                type(frame).__name__,
                conn.kind,
                conn.writer.get_extra_info("peername"),
            )
            return
        op = str(frame.get("op") or "")
        req = frame.get("req")
        cloud_admission = None
        try:
            # A CONNECTION THAT IS STILL BINDING IS REACHABLE BUT NOT YET
            # AUTHORITATIVE. ``_on_connection`` starts this connection's reader
            # loop before the canonical ``frontend_sync`` is on the wire (the
            # why is there: the bind takes the cross-thread hop into a busy app
            # loop, and running it inline used to leave the socket mute, so a
            # user could neither steer nor stop the session they were looking
            # at). The price of that reachability is this gate: while the sync
            # is pending, the connection may run :data:`_SYNC_PRIORITY_OPS` —
            # health, and the four ways to regain control of a turn (``stop``,
            # ``abort``, ``steer`` and ``cancel``, which joined the set in review
            # round 1) — plus the connection-local bookkeeping in
            # :data:`_SYNC_LOCAL_OPS` that the dial path itself sends before it
            # awaits the sync.
            #
            # Everything else is REFUSED, through the ordinary error-frame path
            # below rather than by running it or silently dropping it: a
            # ``prompt`` or a ``slash`` admitted here would let a client act on a
            # connection that has not yet been told what state it is acting on.
            # Refusing is also not a dead end — the flag clears the moment the
            # sync settles, so the client's retry succeeds.
            if (
                conn.frontend_sync_pending
                and op not in _SYNC_PRIORITY_OPS
                and op not in _SYNC_LOCAL_OPS
            ):
                raise ValueError(
                    "this viewer is still connecting to the session; the request was not "
                    "run — retry once the interface has connected"
                )

            # THE TWO REFUSALS, AND WHY THE READINESS ONE RUNS FIRST (rebase onto
            # main, 2026-09-19). Upstream added the sync-pending gate above at the
            # same seam this branch added the authority check to. They answer
            # different questions: that one is "is this connection authoritative
            # yet at all?", this one is "may THIS caller remove the gate?". Running
            # the readiness gate first keeps its semantics intact — a follower
            # that has not received the sync gets the retryable connect copy
            # rather than the authority copy, which would be wrong advice for an
            # op it will be allowed to run a moment later. The authority check is
            # NOT skipped for what the priority and connection-local sets admit:
            # ``approval_answer`` is in neither today, and if a future base puts it
            # there, the check below still sees it.
            #
            # THE ONE SEAM WHERE THE GATE'S AUTHORITY IS DECIDED (issue #1310).
            #
            # `control_key` — published 0600 in the session record — is the
            # whole authorization story for ORDINARY operations and stays that
            # way. An authority-INCREASING one additionally demands the
            # per-session operator capability, which exists only in the memory
            # of the process that started this runtime and in the console that
            # typed the command. A model-authored `bash` call runs as this same
            # uid, can read the record, and can dial this loopback port; it
            # cannot hold a value that was never written anywhere it can read.
            #
            # HERE rather than at each sink, because every route in the tree —
            # the daemon's HTTP command surface, the phone relay, a peer send,
            # a follower terminal, the CLI — arrives at the handle through this
            # method. A second dispatch route added later is covered by
            # construction, and `tests/unit/session/runtime/
            # test_approval_authority_seam.py` fails if one appears that reaches
            # a sink without being classified below.
            #
            # The refusal is raised rather than answered inline so it reuses the
            # existing `{"op": "error"}` reply the branches below already
            # produce: one shape for the client to surface, and the copy names
            # the one-step remedies (see OPERATOR_AUTHORITY_REQUIRED_NOTICE).
            #
            # A TYPED refusal, not a bare `ValueError`, and the code is what
            # makes it survivable: every route that carries a control request
            # (the desktop command surface, the desktop card route, the relay,
            # the attach screen) can name this outcome instead of guessing from
            # the message, and the copy reaches the operator verbatim rather
            # than being reported as "the runtime is unreachable" or "the
            # question expired" (agent review round 1 R1-2 = design D1 = UX U4 =
            # QA Q1, from four independent rounds on the same defect).
            if not self._authority_admitted(frame, conn):
                logger.warning(
                    "session runtime: refused an authority-increasing request "
                    "(op %r) from %s at %s",
                    op,
                    conn.kind,
                    conn.writer.get_extra_info("peername"),
                )
                from local_operator.session.errors import (
                    OperatorAuthorityRequired,
                    OperatorAuthorityUnconfigured,
                )

                # WHICH REFUSAL, from the op rather than from prose: a card
                # answer is refused as a card (the question is still parked, and
                # a deny works from here), a slash is refused as a command. The
                # far side rebuilds the same sentence from this token, so the
                # copy never travels as text (UX round 2, U8).
                #
                # AND WHICH HOST, from the anchor rather than from a guess (UX
                # round 6, U1/U2): with no USABLE anchor the two named remedies
                # cannot run, so the refusal has to name the command that lands
                # one. ``usable`` is exactly the predicate the seam above used to
                # decide this caller could not be admitted, read from the same
                # cached load, so the sentence and the decision cannot disagree.
                anchored = self._anchor_cache.get().usable
                if op == "bridge_decide" and _is_site_decide_target(
                    f"#{frame.get('question_id') or ''}"
                ):
                    # A node site card answered unsigned: in practice an older
                    # build or a phone that was refused its challenge above. The
                    # generic "not proved" sentence (rebuilt by the CLIENT from
                    # its own catalogue) would name remedies that cannot sign
                    # a site card; this one says which device can (review U5).
                    raise ValueError(_site_old_signer_refusal())
                raise (
                    OperatorAuthorityRequired(trigger=op)
                    if (anchored or op.startswith("location_"))
                    else OperatorAuthorityUnconfigured(trigger=op)
                )
            # Only a Cloud owner has this fence. Stop and read-only liveness
            # remain independent; new mutation ops are fenced by default.
            live = getattr(self._handle, "_cloud_requests", None)
            if live is not None and op not in (
                "ping",
                "snapshot",
                "watch",
                "unwatch",
                "history_page",
                "abort",
                "stop",
            ):
                live.idle.enter()
                cloud_admission = live.idle
            # Attach clients are followers: rebinding the owner's conversation
            # from a follower terminal surprises the user AT THAT TERMINAL's
            # owner. The error frame is the reply — the attach screen surfaces
            # it like any other rejected op. The daemon keeps both ops (the
            # phone's resume button rides them).
            if conn.kind == "attach" and op in ("new_conversation", "resume_session"):
                # REFUSED, and the refusal STAYS: it protects the peer's own
                # screen from a follower rebinding the conversation under the
                # person sitting there. Only the SENTENCE gains a case (§4.4):
                # "detach and /resume" is ambiguous once several devices can
                # reach this session, so a relayed viewer is told which machine
                # to run it on instead of being told to detach from nothing.
                where = str((conn.peer or {}).get("name") or "")
                if where and conn.locality == "remote":
                    raise ValueError(
                        f"a viewer on another device cannot rebind this session — run "
                        f"`/resume {self._record.session_id}` on {where}, or reconnect here"
                    )
                raise ValueError(
                    "attached front ends cannot rebind the session; detach and /resume instead"
                )
            if op in ("watch_job", "unwatch_job"):
                # Trajectory subscription for ONE child page, per connection.
                # Handled here rather than in ``_dispatch`` because it mutates
                # this connection's own state and never touches the session:
                # the dispatcher deliberately has no ``conn``.
                job_id = str(frame.get("job_id") or "")
                if not job_id:
                    raise ValueError("job_id must be a non-empty string")
                if op == "watch_job":
                    conn.watched_jobs.add(job_id)
                else:
                    conn.watched_jobs.discard(job_id)
                detail = f"watching {len(conn.watched_jobs)} job(s)"
            elif op == "desktop_computer_prewarm":
                # No target choice over the wire. Only the local desktop
                # attachment can hint its own live Computer session. Even
                # on success the caller receives no observation or app data.
                include = frame.get("include_observation")
                sid = frame.get("session_id")
                hop = getattr(self._handle, "call_on_session", None)
                detail = "skipped"
                if (
                    _input_surface_for(
                        declared_origin=conn.origin,
                        kind=conn.kind,
                        locality=conn.locality,
                        surface=conn.surface,
                    )
                    == "desktop"
                    and id(conn.writer) in self._clients
                    and sid == self._record.session_id
                    and type(include) is bool
                    and callable(hop)
                ):

                    def prewarm(session: Any) -> bool:
                        trigger = getattr(session, "trigger_context_prewarm", None)
                        return bool(
                            getattr(session, "session_id", None) == sid
                            and callable(trigger)
                            and trigger(force=True, include_observation=include)
                        )

                    if await _maybe_await(hop(prewarm)):
                        detail = "prewarmed"
            elif op == "desktop_watch":
                if (
                    conn.kind != "attach"
                    or conn.surface != "desktop"
                    or id(conn.writer) not in self._clients
                ):
                    raise ValueError("desktop visibility requires a live desktop attach connection")
                visible, can_notify = frame.get("visible"), frame.get("can_notify")
                if type(visible) is not bool or type(can_notify) is not bool:
                    raise ValueError("desktop visibility fields must be booleans")
                now = time.monotonic()
                conn.desktop_visible = visible
                conn.desktop_can_notify = can_notify
                conn.desktop_seen = now
                # EVERY ACCEPTED BEAT RENEWS THE SESSION-SCOPED MEMORY TOO,
                # (False, False) INCLUDED, and that is load-bearing rather
                # than sloppy: ``(False, False)`` is NOT the withdrawal.
                # It is what a transient renderer stream end makes the bridge
                # send (``desktop_sessions.py``'s post-pop refresh) and what
                # a live pane on a host with no notification channel sends
                # while hidden — in both cases the pane is still mounted, and
                # clearing on this shape would re-open the incident during
                # exactly the churn the memory exists to survive (and would
                # flap the persisted block on a no-notify host, the round-2
                # churn pin). The explicit withdrawal is its own op, below.
                first_beat = self._desktop_attach_seen <= 0.0
                self._desktop_attach_seen = now
                self._republish_detached()
                needs_onboarding_nudge = False
                if not first_beat:
                    probe_nudge = getattr(self._handle, "aida_onboarding_needs_nudge", None)
                    if callable(probe_nudge):
                        try:
                            needs_onboarding_nudge = bool(probe_nudge())
                        except Exception:  # noqa: BLE001
                            needs_onboarding_nudge = False
                if first_beat or needs_onboarding_nudge:
                    # First beat of an attachment, or when Aida's onboarding
                    # ledger holds an armable request written while this
                    # runtime was already open (fixes 503-owner hang).
                    self._note_attended()
                detail = "desktop lease renewed"
            elif op == "desktop_withdraw":
                # THE EXPLICIT WITHDRAWAL (the bridge's "the pane left for
                # real" signal). Its own op rather than a ``desktop_watch``
                # shape because no pair of booleans can carry it: this frame
                # clears the session-scoped memory AND this connection's
                # lease, while ``(False, False)`` beats must keep renewing
                # both (see the note above). CLOSING THE CONNECTION IS NOT
                # THIS: a drop is the transport dying and the memory survives
                # it on purpose; only this frame means the attachment ended.
                if (
                    conn.kind != "attach"
                    or conn.surface != "desktop"
                    or id(conn.writer) not in self._clients
                ):
                    raise ValueError("desktop withdrawal requires a live desktop attach connection")
                conn.desktop_visible = False
                conn.desktop_can_notify = False
                # Both halves end together. ``desktop_seen = 0.0`` makes the
                # per-connection lease dead NOW rather than 45 s from its
                # last beat, so the model-facing answer drops promptly; the
                # memory above is cleared so a successor dial cannot read the
                # answer from it either.
                conn.desktop_seen = 0.0
                self._desktop_attach_seen = 0.0
                self._republish_detached()
                detail = "desktop lease withdrawn"
            elif op == "activity":
                # THE INPUT HALF OF "IS THE OPERATOR HERE?" (contract §6.1/§6.3).
                # ``viewer_watch`` says WHICH conversation a terminal is showing;
                # this says whether anyone is still at the keyboard. Together
                # they are the watched-AND-active predicate the item ladder's
                # rung 4 stands down for — without it the runtime bannered a
                # conversation the operator was demonstrably reading (R6-1).
                #
                # Throttled at the SENDER (one per 10 s) because this is a
                # freshness claim, not an event stream; an out-of-order beat is
                # harmless since only the maximum is read.
                #
                # ONLY A TIMESTAMP. No keycodes, no text, no counts: the age of
                # the newest edge is the entire information the ladder needs, and
                # anything more would put keystroke content on a socket for a
                # routing decision that never needs it.
                if conn.kind != "attach" or id(conn.writer) not in self._clients:
                    raise ValueError("activity requires a live attach connection")
                stamp = frame.get("input_at_ms")
                if type(stamp) is not int or stamp <= 0:
                    raise ValueError("activity input_at_ms must be a positive integer")
                conn.tui_input_at_ms = max(conn.tui_input_at_ms, stamp)
                detail = "activity noted"
            elif op == "viewer_watch":
                # A MULTIPLEXING TERMINAL SAYS WHETHER IT IS STILL SHOWING US.
                #
                # The desktop leg above answers the same question with window
                # state; a terminal had no way to answer it at all, so a viewer
                # that switched away kept its retained connection counted as a
                # person reading this session and every parked gate behind it
                # went silent.
                #
                # No lease and no timestamp, unlike ``desktop_watch``: this is
                # EDGE-TRIGGERED state a viewer sets when it switches, not a
                # liveness claim that has to expire. Socket close remains the
                # liveness signal, exactly as before.
                if conn.kind != "attach" or id(conn.writer) not in self._clients:
                    raise ValueError("viewer watch requires a live attach connection")
                displaying = frame.get("displaying")
                if type(displaying) is not bool:
                    raise ValueError("viewer watch field must be a boolean")
                conn.terminal_displaying = displaying
                # The 1<->0 transition this can cause is exactly the one
                # ``reannounce_pending`` exists for: a gate that opened while
                # somebody was watching, whose watcher has now looked away.
                self._republish_detached()
                detail = f"viewer {'watching' if displaying else 'away'}"
            elif op in ("watch", "unwatch"):
                # The reaper's phone-watcher signal (§2.8). watch_supported
                # latches on the FIRST op seen so a mixed-version child never
                # mistakes silence for zero watchers. Deliberately OUTSIDE the
                # registry guard below: it is a version signal, not a count,
                # and a frame proves the daemon speaks the op whenever it
                # arrived.
                self.watch_supported = True
                # ONLY A REGISTERED CONNECTION MAY MOVE THE COUNT. The reader
                # loop is strictly serial — `readline()` then `await
                # _on_request(...)` — so anything the daemon sent before it
                # died is still in the socket buffer while an op is parked.
                # `_drop_client` closes the WRITER, but the `StreamReader`
                # keeps yielding those buffered lines, so this runs on a
                # connection already evicted from the registry. A dying
                # daemon's `unwatch` (pushed from the SSE generator's
                # `finally`) then wiped the REPLACEMENT daemon's live count
                # (round 7, R8).
                #
                # Gated on `conn.kind` too: only the daemon's count is ever
                # cleared (`_drop_client` zeroes for `kind == "daemon"`), so an
                # attach client's `watch` would increment something nothing can
                # clear — a permanent phantom viewer (round 7, R9).
                if conn.kind != "daemon" or id(conn.writer) not in self._clients:
                    pass
                elif op == "watch":
                    with self._observer_lock:
                        retiring = self._idle_exit_fence
                        was_unwatched = self.phone_watchers == 0
                        if not retiring:
                            self.phone_watchers += 1
                    if retiring:
                        from local_operator.session.errors import RuntimeRetiring

                        raise RuntimeRetiring()
                    if was_unwatched and conn.watch_gated_projections:
                        # Transition 0 -> 1: immediately push a fresh projection
                        # snapshot (op="projection", NOT "welcome", so daemon
                        # does not re-trigger welcome watch replay).
                        conn.last_status_meta = None
                        self._schedule_push()
                else:
                    self.phone_watchers = max(0, self.phone_watchers - 1)
                detail = f"watchers: {self.phone_watchers}"
            elif op == "retire_if_pristine":
                # The counterpart to the eager engage: a viewer starts a
                # runtime at MOUNT now (so the band can show the model, the
                # MCP roster and the context reading immediately), and this is
                # how that runtime is handed back when the viewer leaves
                # without ever using it — the user quit the TUI, or `/resume`d
                # onto a different session.
                #
                # Handled HERE rather than in ``_dispatch`` for the same reason
                # ``watch`` is: the decision reads this connection's identity,
                # and the dispatcher deliberately has no ``conn``.
                #
                # CONDITIONAL AT THE RUNTIME, never at the caller, and that is
                # the whole design. The viewer cannot safely decide this:
                # between its own "looks empty" read and the stop arriving, a
                # wake can fire, a peer's `lop send` can open a turn, or a
                # second terminal can attach and start typing. Asking the
                # runtime to judge ITSELF shrinks that window to the runtime's
                # own loop — and what remains of it is closed in
                # ``_retire_if_pristine``: the ONE await between the decision
                # and the stop is the ``stopping`` broadcast, the pristine
                # check is repeated after it, and anything that still lands
                # inside is aborted by the stop the same way ``stop`` and
                # SIGTERM abort a turn (review round 1, MINOR-3).
                #
                # Two independent reasons to refuse, and both matter:
                #
                # * STILL OBSERVED — another attach client is connected. This
                #   is the long-forgotten-TUI case: a session left open for
                #   hours stays pristine, and if a second terminal is watching
                #   it (or a peer is about to send it an instruction) the
                #   runtime behind that terminal must not vanish because THIS
                #   viewer quit. The leaving viewer is excluded from the count
                #   — its own connection is still registered while this op is
                #   dispatched, so counting it would make every retirement
                #   refuse itself.
                # * NOT PRISTINE — something durable exists (a transcript row,
                #   an armed wake, live work). ``is_busy`` is not enough here;
                #   see ``ServingSessionHandle.is_pristine`` for why a finished
                #   conversation is idle but emphatically not disposable.
                #
                # Refusing is always safe: the runtime stays up and the
                # ordinary residency drain (``process._should_exit``) reaps it
                # seconds later once nobody is attached. This op only makes
                # that immediate for the one case where waiting is pointless.
                observers = self._other_observers(conn)
                if observers > 0:
                    detail = f"kept: {observers} viewer(s) still attached"
                else:
                    detail = await self._retire_if_pristine(leaving=conn)
            elif op == "retire_now":
                # ``/move``: the viewer changed the directory this session
                # works in, and the cwd is baked in at spawn
                # (``LOP_MOBILE_CHILD_CWD``), so the only way to honour it is
                # to retire and let the viewer engage a successor at the new
                # path.
                #
                # A SIBLING of ``refresh_if_idle`` rather than a reuse of it,
                # because the two differ in exactly one term and it is the
                # gating one: a refresh is owed only when the build on disk has
                # moved, whereas a move is owed whenever the user asked for it.
                # Everything downstream is deliberately identical — the same
                # idle predicate, the same ``retiring`` announcement, the same
                # re-check after it — so a moved runtime and a refreshed one
                # leave by one path and a viewer needs no new frame to
                # understand either.
                #
                # Handled HERE rather than in ``_dispatch`` for the same reason
                # its two siblings are: these are lifecycle ops that must not
                # trigger the post-ack refresh (the exemption list below), and
                # a dispatcher that has no ``conn`` cannot make that call.
                # EXCLUSIVITY (review R3). A move is honoured by retiring,
                # and every facade attached at that moment engages its own
                # successor from its OWN ``_cwd`` -- so a sibling desktop
                # window or terminal that never learned the new target asks
                # for a runtime in the OLD directory, and whichever engage
                # wins decides where the session actually works. The bounded
                # answer is to refuse the move while another ACTUAL attach is
                # registered rather than ship a cross-facade propagation
                # protocol this release does not have.
                exclusive = bool(frame.get("exclusive"))
                if exclusive and EXCLUSIVE_MOVE_CAPABILITY not in self._record.capabilities:
                    # Fail CLOSED. An old owner ignores the unknown field and
                    # would retire unguarded, so the desktop only sends it
                    # after reading this capability off the record; reaching
                    # here means a caller sent it blind, and the honest answer
                    # is a refusal, never a legacy retire.
                    detail = "kept: this runtime cannot move exclusively; /reload first"
                elif exclusive:
                    # Reserved BEFORE the first await, on this loop: the
                    # check-and-reserve is one synchronous step so a viewer
                    # attaching afterwards cannot slip behind the count and
                    # be missed (``_on_connection`` honours the fence).
                    self._exclusive_move_fence = conn
                    committed = False
                    try:
                        observers = self._other_observers(conn)
                        if observers > 0:
                            detail = f"kept: {VIEWED_MOVE_REFUSAL}"
                        else:
                            detail = await self._retire_for("moved", exclusive_owner=conn)
                            committed = detail == "retiring"
                    finally:
                        # CLEARED ON EVERY DEFINITE REFUSAL, and the funnel is
                        # this ``finally`` rather than the two exits above it:
                        # ``_retire_for`` has refusal returns of its own (not
                        # idle, no graceful stop, work arriving before the
                        # latch), and every one of them is a runtime that is
                        # STAYING ALIVE and must therefore admit viewers again.
                        # Leaving one of those paths latched would refuse every
                        # later attach for the rest of this runtime's life — an
                        # outage caused by a refused move. It is RETAINED only
                        # once retirement has really committed, because from
                        # then on a facade admitted here would engage the
                        # successor from its own cwd after the move's owner is
                        # gone. ``_retirement_committed`` is the latch's own
                        # record of that, which is how a ``request_stop`` that
                        # raises AFTER committing keeps the fence (N6).
                        if not committed and not self._retirement_committed:
                            self._exclusive_move_fence = None
                else:
                    detail = await self._retire_for("moved")
            elif op == "queue_move":
                # THE QUEUED MOVE'S INTENT (design note §5.4; the sender is
                # always this device's relay, ``network/move_queue.py``). The
                # intent is a FLAG — deliberately not ``_exclusive_move_fence``,
                # whose whole job is refusing attach admission, which is the
                # opposite of what the queue does: attached clients are to be
                # announced and given a window to follow or detach. Handled
                # HERE, with the retire family, because it is a lifecycle op
                # that must not trigger the post-ack refresh.
                detail = self._queue_move_op(conn, frame)
            elif op == "refresh_if_idle":
                # The viewer-side belt for the runtime's own self-refresh
                # (design-runtime-autorefresh §3.3): a `lop --resume` in the
                # seconds after `lop-update`, before the reaper has noticed,
                # binds to a stale idle owner. Rather than paint a notice and
                # wait ~15-40 s for the reaper, the viewer asks the runtime to
                # retire NOW if it is idle, and re-engages a fresh one on the
                # ``retiring`` frame. Same predicate as the reaper
                # (``ServingSessionHandle.may_refresh``), same announce, same
                # re-check after it; no stagger, because one viewer asking for
                # one runtime is not the sixteen-at-once storm the stagger
                # bounds. Answers ``retiring`` or ``kept: <reason>``; the
                # viewer paints its busy notice only on a ``kept: busy``.
                #
                # Handled here rather than in ``_dispatch`` for symmetry with
                # ``retire_if_pristine``: both are lifecycle ops that must not
                # trigger the post-ack refresh (the exemption list below).
                detail = await self._refresh_if_idle()
            elif op in ("event_mute", "event_unmute"):
                # Raw-event interest, per connection, for a viewer that stops
                # painting this session while parked (see
                # ``EVENT_MUTE_CAPABILITY``). Handled here rather than in
                # ``_dispatch`` for the same reason ``watch_job`` is: it
                # mutates this connection's own relay state and never touches
                # the session, and the dispatcher deliberately has no ``conn``.
                #
                # Delta-grade frames ONLY, and the set is deliberately the
                # same one the viewer's parked ``EventController`` discards
                # app-side: muting anything a client still needs for state
                # (turn boundaries, gates, notices) would change what a
                # reveal can reconstruct, and the unmute path rebuilds live
                # text from history plus the canonical seed either way.
                # Idempotent: re-asserting the current state is how a
                # reconnected parked viewer gets its mute back.
                #
                # Attach-only, like ``desktop_watch``: the relay this mutes is
                # never sent to daemon connections, so a daemon sending it is
                # a client bug and the error frame is the honest reply.
                if conn.kind != "attach":
                    raise ValueError("event muting requires an attach connection")
                conn.events_muted = op == "event_mute"
                detail = "delta-grade events muted" if conn.events_muted else "events resumed"
            elif op == "operator_challenge":
                # THE ORDINARY OP THAT LETS A SURFACE THAT IS NOT THE SOCKET PEER
                # SIGN (revision 2, §2.3). Ordinary by construction — it grants
                # nothing on its own; the signature it is used to produce is what
                # carries authority — so it needs no proof of its own and rides
                # the record key like every other control op.
                #
                # Handled HERE rather than in ``_dispatch`` because the binding
                # is per CONNECTION and the dispatcher deliberately has no
                # ``conn`` (the same reason ``watch_job`` and ``event_mute`` are
                # here). Two things are bound beyond that: the action, which
                # chooses what the signature will be accepted FOR, and the
                # request id, which for an ``approve`` is the card and for a
                # loosening is whatever the client chose. All four are baked into
                # the signed message, so a challenge cannot be moved between them.
                action = str(frame.get("action") or "")
                if action not in (
                    "loosen",
                    "approve",
                    "decide",
                    "location",
                    answer_proof.CHALLENGE_ACTION,
                ):
                    raise ValueError(
                        "action must be 'loosen', 'approve', 'decide', 'location' or 'answer'"
                    )
                if action == answer_proof.CHALLENGE_ACTION and not _is_phone_relay(conn):
                    # A signed answer counts only on the phone relay's own
                    # connection, so a challenge for one is worth nothing anywhere
                    # else. Refused here so that a mesh member holding ``approve``
                    # (``INNER_OP_CAPABILITY``) is handed no new kind of material.
                    raise ValueError("an answer challenge is only for this computer's phone relay")
                request_id = frame.get("request_id", "")
                if not isinstance(request_id, str):
                    raise ValueError("request_id must be a string")
                if action == "decide" and _is_site_decide_target(request_id):
                    # OLD SIGNERS FAIL CLOSED (review U5). A headless node's
                    # site card is signed only by a client that checked it
                    # against its ``site`` block first, and says so with this
                    # marker (``asks/decision.py`` → ``attach_client``). A build
                    # from before that check — or a phone, which cannot run it
                    # — gets no challenge, so it cannot sign a card it never
                    # verified. The marker is unsigned: it stops honest old
                    # clients, not an attacker who controls the signer (one
                    # who does holds the operator key anyway).
                    if frame.get("site_card_verified") is not True:
                        raise ValueError(_site_old_signer_refusal())
                now = time.monotonic()
                self._expire_challenges(conn, now)
                if len(conn.operator_challenges) >= _MAX_CHALLENGES_PER_CONN:
                    raise ValueError("too many unspent operator challenges on this connection")
                if len(self._live_challenges) >= _MAX_LIVE_CHALLENGES:
                    # THE AGGREGATE BOUND (agent review round 6, R6-4). The
                    # per-connection maximum alone bounds a socket, and the
                    # subject this predicate gates can dial as many as it likes;
                    # this is the term that makes the volume bounded rather than
                    # merely denied. A real surface raises one prompt per human
                    # gesture, so reaching this is the abuse it exists for.
                    raise ValueError("too many unspent operator challenges on this runtime")
                challenge = secrets.token_hex(32)
                conn.operator_challenges[(action, request_id)] = (
                    challenge,
                    now + _CHALLENGE_TTL_S,
                )
                self._live_challenges[challenge] = now + _CHALLENGE_TTL_S
                loaded = self._anchor_cache.get()
                ack_anchor = loaded.anchor if loaded.usable else None
                effective_window_s = self._presence_window_s(
                    action=action, request_id=request_id, anchor=ack_anchor
                )
                await self._send_to(
                    conn,
                    {
                        # AN ``ack`` FRAME, NOT AN ``operator_challenge`` ONE, and
                        # that is a protocol requirement rather than a style
                        # choice: ``AttachClient``'s reader routes replies by
                        # ``req`` but only admits the op names ``ack``, ``error``
                        # and ``result`` (``attach_client.py``), so a reply
                        # carrying a NEW op would fall through every branch and
                        # tear down the whole connection — taking the caller's
                        # in-flight request with it, which is exactly the "old
                        # front end must keep working" guarantee the additive
                        # design exists to keep. The two fields are additive on
                        # an existing frame shape, so a client built before the
                        # op existed (which never asks for a challenge) is
                        # unaffected, and a client that does ask reads them off
                        # the ack.
                        "op": "ack",
                        "req": req,
                        "challenge": challenge,
                        "expires_s": int(_CHALLENGE_TTL_S),
                        "presence_window_s": effective_window_s,
                    },
                )
                return
            elif op in _PAYLOAD_OPS:
                # Structured-answer ops reply with a ``result`` frame whose
                # ``data`` the invoker renders locally (a slash command's typed
                # outcome, a cancel's authoritative count) rather than a
                # one-line receipt that would paint in the owner's transcript.
                data = await self._dispatch_payload(
                    op,
                    frame,
                    conn.locality,
                    conn.slash_consumers,
                    audit_capable=conn.audit_history,
                    entry_times_capable=conn.entry_times,
                    peer_cycle_capable=conn.peer_cycle_records,
                    input_capable=conn.input_metadata,
                    inline_ui_capable=conn.inline_ui,
                    inline_ui_provider_login_capable=_provider_login_capable(conn),
                    inline_ui_image_grid_capable=_image_grid_capable(conn),
                    desktop=conn.surface == "desktop",
                    capabilities=conn.capabilities,
                    # Whether THIS connection PROVED it may loosen the gate,
                    # or ``None`` for "it has not said" (design round 2 D10, UX
                    # round 2 U9; corrected in agent review round 3, R3-1): the
                    # reports a routed command returns must not offer a command
                    # this connection would be refused, and must not deny one it
                    # could carry.
                    may_loosen=self._connection_may_loosen(frame, conn),
                    actor=_operator_actor_for_surface(
                        _input_surface_for(
                            declared_origin=conn.origin,
                            kind=conn.kind,
                            locality=conn.locality,
                            surface=conn.surface,
                        )
                    ),
                )
                if _is_switch_frame(frame):
                    self._switch_revision += 1
                await self._send_to(conn, {"op": "result", "req": req, "data": data})
                if _is_switch_frame(frame):
                    self._schedule_switch_refresh()
                else:
                    await self._handle.refresh()
                    # Explicit daemon-initiated RPCs (e.g. phone command or
                    # test fence) still receive their single response repaint
                    # while unsolicited background streaming repaints stay gated.
                    await self._push(force_unwatched=conn.kind == "daemon")
                return
            else:
                duplicate = await self._already_admitted(op, frame)
                if duplicate:
                    # A retry of an errand this transcript already owns (a
                    # sender that crashed after the row was durable, a wake
                    # re-fired by a restarted supervisor). Acked, not executed:
                    # the caller's outcome is "delivered", which is true, and
                    # nothing is appended twice. See
                    # ``ServingSessionHandle.has_admitted_command``.
                    detail = "already admitted"
                    extra: dict[str, Any] = {}
                else:
                    # The stream sink is built for the one op that uses it, so no
                    # other dispatch pays for a closure capture. See ``_dispatch``
                    # for why the dispatcher is handed a sink rather than ``conn``.
                    # It travels WITH the connection's authority through the same
                    # probe: a fold that kept only one of the two would either send
                    # a relayed frame unweighted (round 1's V2) or drop the aside
                    # stream for every caller.
                    outcome = await self._dispatch_with_authority(
                        op,
                        frame,
                        conn,
                        deliver=(
                            self._aside_delta_sink(conn, req) if op == "complete_aside" else None
                        ),
                    )
                    # An op may answer with state as well as with a sentence
                    # (``AckDetail``): the extra fields ride THIS frame rather
                    # than a follow-up push, because the caller of the receipt op
                    # has to verify what that op did and its own projection is
                    # delivered by a different writer. A ``str`` subclass that
                    # carries the state itself is read the same way rather than
                    # dropped -- see ``_ack_frame_parts``.
                    detail, extra = _ack_frame_parts(outcome)
                if not duplicate and _is_switch_frame(frame):
                    self._switch_revision += 1
                ack_frame = {
                    "op": "ack",
                    "req": req,
                    "detail": detail,
                    "duplicate": duplicate,
                    **extra,
                }
                if op == "complete_aside":
                    # THE RECEIPT MUST NOT OVERTAKE ITS OWN STREAM, and the
                    # flush below is what makes that a guarantee rather than a
                    # schedule. The chunks reach the FIFO through a
                    # ``call_soon_threadsafe`` hop from the session thread
                    # (``_aside_delta_sink``); on 3.13 that hop can run AFTER
                    # this op's completion wakeup — measured: the receipt was
                    # queued ahead of both chunks and the caller resolved while
                    # they sat unwritten, the exact dropped-stream CI saw. So
                    # the receipt first waits for the counted enqueues to land
                    # (``_await_aside_flush``) and is then queued behind them:
                    # ordering by construction, not by scheduling luck.
                    # ``drop_on_overflow=False``: losing the receipt is the one
                    # outcome the caller contract forbids, so in the corner
                    # where even a folded queue cannot take it, the direct
                    # write is the lesser failure.
                    await self._await_aside_flush(conn, req)
                    if not self._enqueue_client_frame(conn, ack_frame, drop_on_overflow=False):
                        await self._send_to(conn, ack_frame)
                else:
                    await self._send_to(conn, ack_frame)
                if not duplicate:
                    if _is_switch_frame(frame):
                        self._schedule_switch_refresh()
                    else:
                        await self._handle.refresh()
                        # ``snapshot`` already delivered its forced projection
                        # ahead of the ack; other explicit daemon-initiated RPCs
                        # (e.g. ``ping`` fence or phone command) get one repaint.
                        await self._push(force_unwatched=conn.kind == "daemon" and op != "snapshot")
                return
            await self._send_to(conn, {"op": "ack", "req": req, "detail": detail})
            # Mutations change the projection; push what every front end
            # should see. ``stop`` is exempt: its whole job is to END the
            # session, so a post-ack refresh would re-read a host that is
            # mid-dispose (the TUI's handle raises "session is still
            # starting" the moment its session reference drops) — the ack is
            # the reply and the ladder's exit-wait is the confirmation.
            #
            # ``retire_if_pristine`` is exempt for the same reason WHEN it
            # retired. It is listed unconditionally rather than by outcome
            # because the refuse path has nothing to push either: a refusal
            # changed no state at all, so the skipped refresh costs nothing
            # and the retire path is spared the mid-dispose read.
            if op not in (
                "watch",
                "unwatch",
                "watch_job",
                "unwatch_job",
                # Desktop presence lease ops mutate only connection/session
                # presence tracking, never session projection state: skipping
                # the post-ack refresh/push avoids hopping onto a busy session
                # loop and serializing a full projection frame on every beat.
                "desktop_watch",
                "desktop_withdraw",
                "stop",
                "stop_if_idle",
                "retire_if_pristine",
                "refresh_if_idle",
                # Same exemption, same reason: it either retired (nothing to
                # push, and the handle is mid-dispose) or refused (nothing
                # changed, so there is nothing to push).
                "retire_now",
                # Connection-local relay toggles, like ``watch`` above: they
                # mutate only this connection's OWN event interest, never the
                # session, so a refresh has nothing new to see and there is
                # no changed state to push.
                "event_mute",
                "event_unmute",
            ):
                await self._handle.refresh()
                await self._push(force_unwatched=conn.kind == "daemon")
        except Exception as exc:  # noqa: BLE001 — the error IS the reply
            from local_operator.session.errors import (
                ApprovalDetailReviewRequired,
                AsideAdoptRefused,
                AsideUnanswered,
                AttachmentMissing,
                AttachmentUnavailable,
                AudioInputUnsupported,
                DocumentCarriageUnsupported,
                FirstTurnFailed,
                ForkRefused,
                OperatorAuthorityRequired,
                ProfileRegistryUnavailable,
                RuntimeRetiring,
            )

            # Relays copy this message into the outer error as well as forwarding
            # the raw runtime frame. The keyed owner copy is never RPC prose.
            message = (
                str(AttachmentUnavailable())
                if isinstance(exc, AttachmentUnavailable) and exc.team_restore_copy is not None
                else str(exc)
            )
            frame = {"op": "error", "req": req, "message": bounded_error_message(message)}
            from local_operator.model.configure import ModelSelectionRefused
            from local_operator.session.errors import ChildInputRefused

            if isinstance(exc, ChildInputRefused):
                # The child-op family (docs/SUBAGENT_COMPOSER.md §3.3): ``code``
                # is the contract's additive token field and ``resumable`` the
                # one fact the composer needs to offer "send to resume".
                # ``error_code`` rides too so an attach client's generic decoder
                # (``admission_error``) rebuilds the typed exception.
                frame["error_code"] = exc.error_code
                frame["code"] = exc.code
                frame["resumable"] = exc.resumable
                if exc.job_id:
                    frame["job_id"] = exc.job_id
            elif isinstance(exc, AttachmentMissing):
                # The same family's ``attachment_missing`` arm, on the class the
                # parent's prompt/steer already raise.
                frame["code"] = exc.code

            if isinstance(exc, ModelSelectionRefused):
                # WHICH selection refusal, as the validator's own stable code
                # (``model_unknown`` …), so the mesh relay can add the hint only
                # it can word — the device a person must open to list the models
                # (QA round 1, Q2 on #3554). Its own field, not ``error_code``:
                # attach clients treat that one as a closed set of admission
                # rejections, and an older client drops an unknown field.
                frame["model_refusal"] = exc.code
            if isinstance(exc, _StopRefused):
                # A machine token from a closed set, never prose: the stop
                # ladder picks its own already-catalogued sentence from it, so
                # the SAME refusal can read in the operator's language while the
                # category that decides behaviour stays English (docs/I18N.md
                # ``{code, params, text}`` rule). Additive field — an older
                # caller ignores it and keeps the ``message`` it always read.
                frame["reason"] = exc.reason
            if isinstance(
                exc,
                (
                    ApprovalDetailReviewRequired,
                    AsideAdoptRefused,
                    AsideUnanswered,
                    AttachmentMissing,
                    AttachmentUnavailable,
                    AudioInputUnsupported,
                    DocumentCarriageUnsupported,
                    FirstTurnFailed,
                    ForkRefused,
                    OperatorAuthorityRequired,
                    ProfileRegistryUnavailable,
                    RuntimeRetiring,
                ),
            ):
                # Category, not arbitrary prose, certifies this as a repairable
                # admission rejection to older/newer attach clients alike.
                frame["error_code"] = exc.code
                if isinstance(exc, AttachmentMissing) and exc.filename:
                    # The refused file's NAME, as its own bounded field: the
                    # composer showed a chip, and a refusal that says "an
                    # attached file" makes the user hunt for which one. The far
                    # side sanitises and caps it again and rebuilds the
                    # sentence, so no prose crosses.
                    frame["error_name"] = str(exc.filename)[:200]
                if isinstance(exc, AttachmentUnavailable) and exc.detail:
                    # WHY the stored team was refused (a widened definition),
                    # as its own bounded field like ``error_name``: the far
                    # side sanitises and caps it again and rebuilds the
                    # sentence around it. Capped in the MIDDLE so the trailing
                    # ``/team`` repair always crosses.
                    from local_operator.session.errors import cap_attachment_detail

                    frame["error_detail"] = cap_attachment_detail(str(exc.detail))
                if isinstance(exc, OperatorAuthorityRequired) and exc.trigger:
                    # A token from a closed set, never text: the far side picks
                    # the sentence that matches the frame it refused (a refused
                    # command vs a refused card).
                    frame["error_trigger"] = exc.trigger
            if isinstance(exc, RuntimeRetiring) and exc.trigger:
                # WHICH DEPARTURE, as one of the enumerated tokens — the same
                # shape as ``error_count`` below, and for the same reason: the
                # far side rebuilds the sentence from the category, so the only
                # thing that may ride along is a value from a closed set. An
                # older client drops the unknown field and rebuilds the sentence
                # it has always rebuilt, which is what such a client's own
                # runtime means (design round 4, D10).
                frame["error_trigger"] = exc.trigger
            if isinstance(exc, ProfileRegistryUnavailable) and exc.count is not None:
                # The count rides as its own INTEGER field so the attach client
                # can rebuild the actionable wording locally. Without it the
                # client reconstructs from the bare code and renders the
                # countless sentence, which is the unactionable message this
                # detail exists to replace -- and ``/team`` attach is one of
                # the two surfaces that motivated it. An integer carries no
                # path, host or identity, so it does not widen what
                # ``session/errors.py`` admits across this boundary.
                frame["error_count"] = exc.count
            if isinstance(exc, ForkRefused) and exc.reason:
                # WHICH CAUSE of the one ``fork_refused`` code, as one token from
                # a closed set — the exact shape ``error_trigger`` uses above and
                # for the same reason: the far side rebuilds the sentence locally,
                # so the only thing that may ride along is a value the class
                # enumerates. Absent, the far side composes the generic sentence,
                # which is what an older peer's frame reads as anyway.
                frame["error_reason"] = exc.reason
            if isinstance(exc, AsideAdoptRefused) and exc.reason:
                # The same closed-set token carriage as ``ForkRefused`` above.
                frame["error_reason"] = exc.reason
            if isinstance(exc, AudioInputUnsupported):
                # THE REFUSAL'S FACTS, AS THEIR OWN FIELDS rather than prose
                # (agent review round 1, m2): the far side rebuilds the SAME
                # refusal sentence around them (``admission_error``
                # sanitises and caps each), so a desktop 409 names the model
                # and the reason instead of the bare form, and a NEWER frame
                # still degrades sanely on an older client — the unknown
                # fields are dropped and the bare sentence rebuilt, which is
                # what that client always produced. Bounded here as well as
                # there, defensively: the sender owns its own caps.
                # Present only when the refusal actually carries them: absent
                # fields are the SAME shape an older runtime's frame sends, so
                # the decoder has one absence to understand, and the bare form
                # stays byte-for-byte what it always was.
                if exc.model:
                    frame["error_model"] = str(exc.model)[:200]
                if exc.report:
                    frame["error_report"] = str(exc.report)[:300]
                if exc.format_unsupported:
                    frame["error_format"] = True
            await self._send_to(conn, frame)
            if op == "prompt" and isinstance(exc, AttachmentUnavailable) and exc.team_restore_copy:
                self._offer_attachment_restore_notice(conn, exc.team_restore_copy)
            await self._push()
        finally:
            if cloud_admission is not None:
                cloud_admission.leave()

    def _offer_attachment_restore_notice(self, conn: _ClientConn, copy: Msg) -> None:
        """Paint the refusal in the requester's own ready conversation view."""
        if not (
            conn.kind == "attach"
            and conn.wants_frontend
            and conn.events_ready
            and conn.mesh_verified
            and conn.peer_verified
            and "view" in conn.capabilities
            and conn.slash_consumers != frozenset()  # The one-shot pilot renders no view.
        ):
            return
        from local_operator.harness.types import NoticeEvent
        from local_operator.i18n.messages import render_resolved
        from local_operator.session.errors import TEAM_RESTORE_NOTICE_CODES
        from local_operator.session.placement import read_stamp

        # Only send codes that the mesh pump and desktop bridge recognize.
        if copy.code not in TEAM_RESTORE_NOTICE_CODES:
            return
        text = render_resolved(copy)
        if text == conn.attachment_restore_notice:
            return

        # The relay's proof binds its grant and peer, not the current placement.
        # Withhold presentation if the runtime no longer has a placed session.
        root = self._config_root
        stamp = read_stamp(root, self._record.session_id) if root is not None else None
        if stamp is None or not stamp.home_device or stamp.home_device != self._mesh_device_id():
            return
        if stamp.network_id and stamp.network_id != conn.peer.get("network_id"):
            return
        event = NoticeEvent(text=text, code=copy.code, params=dict(copy.params), kind="warning")
        self._enqueue_client_frame(conn, {"op": "event", "data": event.model_dump(mode="json")})
        conn.attachment_restore_notice = text

    def _try_retire_unobserved(self, commit: Callable[[], bool]) -> bool:
        """Reserve an observer-free exit across the session-loop latch.

        Attach registration and a daemon's watch increment take the same lock.
        Drops and unwatch can only remove observers. Never hold the lock across
        a probe, the latch or an await: the serving loop must stay responsive.
        """
        with self._observer_lock:
            if self._idle_exit_fence or self.phone_watchers or self._other_observers():
                return False
            self._idle_exit_fence = True
        committed = False
        try:
            committed = commit()
            return committed
        finally:
            if not committed:
                with self._observer_lock:
                    self._idle_exit_fence = False

    def _other_observers(self, leaving: _ClientConn | None = None) -> int:
        """Raw attach clients, excluding the one asking to leave if any.

        The residency predicate's term 3 with the leaving viewer excluded:
        its own connection is still registered while its op is dispatched,
        so counting it would make every retirement refuse itself.
        """
        # Snapshot for the session-loop reaper, as in attach_clients().
        return sum(
            1
            for other in list(self._clients.values())
            if other.kind == "attach" and other is not leaving
        )

    async def _retire_if_pristine(self, *, leaving: _ClientConn) -> str:
        """Stop this runtime iff nothing has ever happened in its session."""
        # Stop this runtime iff nothing has ever happened in its session.
        # The caller (``_on_request``) has already established that no OTHER
        # viewer is attached; this half answers "is there anything here worth
        # keeping". Split out so the observer check reads next to the connection
        # it inspects while the disposal ordering stays beside the ``stop`` op it
        # mirrors. Both checks are repeated after the one await below.
        # Every failure path RETURNS rather than raises, and every one of them
        # keeps the runtime alive. A wrong "retire" ends a session the user may
        # still want; a wrong "keep" costs one idle process for the few seconds
        # the residency drain needs to notice nobody is attached. Those are not
        # symmetric, so the uncertain answer is always "keep".
        h = self._handle
        pristine = getattr(h, "is_pristine", None)
        if not callable(pristine):
            # An older runtime, or a reduced test handle, that never grew the
            # probe. Unknown state is not an invitation to stop it.
            return "kept: this runtime cannot judge itself pristine"
        try:
            # HOPPED, all three of these: ``is_pristine`` and ``request_stop``
            # read and mutate the session (`_note_deliberate_stop`,
            # `_deny_pending_gates`, then the host hook), and this method runs on
            # the RUNTIME's loop. For a handle that publishes no loop (the TUI's,
            # a reduced test handle) the helper runs the call inline exactly as
            # it did before.
            if not await self._handle_call_on_session_loop(pristine):
                return "kept: session has work or history"
        except Exception as exc:  # noqa: BLE001 — uncertainty keeps the runtime
            logger.debug("pristine probe failed; keeping runtime", exc_info=True)
            return f"kept: pristine probe failed ({exc})"
        request_stop = getattr(h, "request_stop", None)
        if not callable(request_stop):
            return "kept: this runtime cannot stop itself gracefully"
        # The same announcement the ``stop`` op makes, for the same reason: a
        # follower must be able to tell a deliberate stop from owner death.
        #
        # This broadcast is the one await between the decision and the stop,
        # and it is a real one: ``_broadcast`` drains each client's writer
        # under its send lock (1 s cap), and the loop can run another
        # connection's reader meanwhile — a daemon-class ``peer_message`` or
        # ``prompt`` can open a turn in that gap. So the probe is asked AGAIN
        # after it, from the same loop step as ``request_stop()``. A turn that
        # starts between this re-check and the stop is aborted by the stop
        # itself (``ServingSessionHandle.dispose`` aborts in-flight work and
        # flushes the transcript), which is exactly what a ``stop`` op or a
        # SIGTERM racing a turn already does; the message is not lost, it is
        # persisted and the sender's next engage starts a fresh runtime.
        await self._broadcast({"op": "stopping", "session_id": self._record.session_id})
        # The observer count is repeated too: a viewer that attached DURING
        # the broadcast was not on the recipient list, so it never heard
        # `stopping` and would read the exit as owner death — and it is a
        # user who just opened this session (review round 2, MINOR-2).
        late = self._other_observers(leaving)
        if late > 0:
            return f"kept: {late} viewer(s) attached while stopping was announced"
        # ONE HOP, NOT TWO, and that is the point of the pair below rather than
        # tidiness: the re-check and the stop have to happen in the same
        # synchronous step on the session's loop, or a turn admitted between two
        # hops is stopped without having been seen. The helper awaits a single
        # callable, so the pair goes over together and the window the comment
        # above describes stays exactly as wide as it was written to be.

        def _recheck_and_stop() -> Any:
            if not pristine():
                # Refusing AFTER announcing is safe: ``stopping`` only latches
                # the disconnect REASON in an attach client (attach_client.py),
                # and does nothing unless the socket then closes. The only
                # attach client here is the leaving viewer (the caller counted
                # the others and found none), and it is about to close its own
                # socket anyway.
                return _WORK_ARRIVED
            return request_stop()

        try:
            result = await self._handle_call_on_session_loop(_recheck_and_stop)
        except Exception as exc:  # noqa: BLE001
            logger.debug("pristine re-check failed; keeping runtime", exc_info=True)
            return f"kept: pristine probe failed ({exc})"
        if result is _WORK_ARRIVED:
            return "kept: work arrived while stopping was announced"
        return "retired"

    async def _refresh_if_idle(self) -> str:
        """Retire this runtime for the build on disk iff it is idle and stale."""
        # Retire this runtime for the build on disk iff it is idle and stale.
        # The viewer-driven twin of the reaper's ``process._refresh_for``, with
        # the stagger removed (see the dispatch comment). Every failure path
        # RETURNS ``kept: …`` rather than raising, and every one keeps the
        # runtime alive — the same asymmetry ``_retire_if_pristine`` records: a
        # wrong "retire" aborts nothing (the predicate is idle by construction)
        # but costs the user a cold start they did not need, a wrong "keep"
        # costs the reaper's next check.
        # TWO ANSWERS ARE MORE PRECISE THAN THE QUESTION THEY REPLACE, because
        # the caller reads this answer as a STATE rather than as a verdict:
        # * A runtime that is ALREADY DRAINING its own exit says so instead of
        # reporting the ``kept: busy`` its work in flight would otherwise
        # produce. Those are different facts — "still working, moves when it
        # ends" versus "leaving whatever you do next" — and only the second
        # is true of a signalled runtime inside ``SIGNAL_DRAIN_S``.
        # * ``kept: build on disk matches`` is NOT returned for an install that
        # has moved but not settled. This is the answer ``lop refresh`` needs
        # most precisely: its own documentation says its first run is
        # ``lop-update``, so the operator calls it INSIDE the settle window,
        # and calling that "already current" (with a zero exit status) tells a
        # rotating script the fleet is done when every member of it is about
        # to be retired (D1/M2, PR #1141). ``_build_changed`` deliberately
        # folds "same stamp" and "not settled yet" into ``None`` — it answers
        # "may I act" — so ``pending_build`` asks the settle question
        # separately and the two cases answer differently.
        from local_operator import buildwatch
        from local_operator.session.runtime import process as process_mod

        if self._leaving:
            return "kept: already leaving"
        # OFF THE LOOP, bounded: both reads end in ``importlib.metadata``, which
        # stalled a daemon's loop for 145 s under swap (see
        # ``buildwatch.OffLoopBuildRead``). ONE reader per server, made on first
        # use (review round 1, m1): a per-request reader cannot see the read a
        # previous request left stuck, so every ``lop refresh`` during a stall
        # parked another thread on the same swapped-out pages and logged its own
        # warning. Shared, a request arriving mid-stall answers unknown at once.
        read = self._build_read
        if read is None:
            read = self._build_read = buildwatch.OffLoopBuildRead("session runtime refresh")
        newer = await read(process_mod._build_changed, self._boot_build)
        if newer is buildwatch.READ_UNKNOWN:
            return buildwatch.KEPT_UNREADABLE
        if newer is None:
            # The sentences are module constants, not literals: the caller
            # routes on them, so a reword here must break that match loudly
            # rather than fall through to its generic ``kept`` branch.
            pending = await read(buildwatch.pending_build, self._boot_build)
            if pending is buildwatch.READ_UNKNOWN:
                return buildwatch.KEPT_UNREADABLE
            if pending is not None:
                return buildwatch.KEPT_UNSETTLED
            return buildwatch.KEPT_MATCHES
        logger.info(
            "session runtime: viewer asked for a refresh; build on disk is %s, loaded %s",
            newer.label(),
            self._boot_build.label(),
        )
        answer = await self._retire_for("stale-build", to=newer.label())
        if answer == "retiring":
            # NAME THE BUILD IT LEAVES FOR, because "which of these is still on
            # the old build" is the question this op exists to answer and a
            # version-only label cannot answer it (same-version rebuilds are
            # this host's common drift — see ``proves_a_move``). The frame
            # already carries ``to``; a caller that wanted it previously had to
            # re-read the marker itself, which is a second, racier read of a
            # fact this process just committed to. Suffixing rather than
            # replacing keeps every consumer that reads the ``retiring``
            # PREFIX working (the TUI's bind-path refresh, and an attach client
            # passing the answer through verbatim); only ``retire_now``, whose
            # callers compare the whole string, is left alone.
            return f"retiring to {newer.label()}"
        return answer

    def _retire_detail(self, to: str) -> str:
        """``" (old → new)"`` for a retirement reason, when both stamps exist.

        The build pair is what makes the reason actionable later: "the runtime
        retired" says nothing about which build it left for.
        """
        boot = getattr(self, "_boot_build", None)
        if boot is None or not to:
            return ""
        return f" ({boot.label()} → {to})"

    async def _retire_for(
        self,
        reason_label: str,
        *,
        to: str = "",
        exclusive_owner: _ClientConn | None = None,
    ) -> str:
        """Retire this runtime iff it is idle, announcing ``reason_label``."""
        # Retire this runtime iff it is idle, announcing ``reason_label``.
        # The shared body of the two viewer-driven retirements — a stale build
        # (``refresh_if_idle``) and a directory change (``retire_now``). They
        # differ only in what makes the retirement OWED, which each caller
        # establishes before calling; everything after that decision is the same
        # ordering and must stay so, because a second copy of it is how one path
        # grows a re-check the other lacks.
        # Every failure path RETURNS ``kept: …`` rather than raising, and every
        # one keeps the runtime alive. The asymmetry ``_retire_if_pristine``
        # records holds here too: a wrong "retire" costs a cold start nobody
        # asked for, a wrong "keep" costs one more check.
        h = self._handle
        may_refresh = getattr(h, "may_refresh", None)
        if not callable(may_refresh):
            return "kept: this runtime cannot judge itself idle"
        try:
            reason = str(await self._handle_call_on_session_loop(may_refresh) or "")
        except Exception as exc:  # noqa: BLE001 — uncertainty keeps the runtime
            return f"kept: idle probe failed ({exc})"
        if reason:
            return f"kept: {reason}"
        request_stop = getattr(h, "request_stop", None)
        if not callable(request_stop):
            return "kept: this runtime cannot stop itself gracefully"
        await self.announce_retiring(reason_label, to=to)
        if exclusive_owner is not None and self._other_observers(exclusive_owner) > 0:
            # THE FENCE IS RE-CHECKED AT THE LATCH, not only at admission. The
            # announcement above is an await, and the initial count is a sample:
            # without this a viewer that attached during it would be counted by
            # nobody and the move would commit with a sibling already registered
            # — the R3 race in its narrowest form. ``_on_connection`` refuses new
            # attaches while the fence is held, so this recheck plus that gate
            # close the window from both sides. A refusal here RELEASES the
            # fence: nothing was retired, so the runtime must admit viewers
            # again.
            self._exclusive_move_fence = None
            # The SECOND producer of the viewer sentence (review R2-1 / QA O1):
            # routed through the shared constant so the fail-closed guarantee
            # covers both sites — the classifier in ``mobility.py`` matches
            # this exact prefix.
            return f"kept: {VIEWED_MOVE_REFUSAL}"
        # The ONE await between decision and stop, so the final check is a LATCH
        # and not another sample: a ``prompt`` admitted in this gap would open a
        # turn that ``request_stop`` then aborts one await later. ``begin_retire``
        # commits the runtime in the same synchronous step that checks it, so
        # from here the admissions refuse and the retirement is clean by
        # construction (design §5.1). The cut-off CAUSE is always
        # ``runtime-retired``: ``reason_label`` names the trigger for the log and
        # the wire announcement, while the cause is the vocabulary token a
        # restored session renders.
        begin_retire = getattr(h, "begin_retire", None)
        if callable(begin_retire):
            # HOPPED, and the hop is what preserves the property the comment
            # above claims: ``begin_retire`` commits in the same synchronous
            # step that checks, and the helper hands the WHOLE call to the
            # session's loop — so check-and-commit is still one step, just one
            # step over there rather than over here. Splitting it into a
            # sampled re-check followed by a separate commit would be the
            # window this latch exists to close.
            if not await self._handle_call_on_session_loop(
                begin_retire, "runtime-retired", self._retire_detail(to)
            ):
                return "kept: work arrived while retiring was announced"
            # THE LATCH HAS COMMITTED, recorded here rather than derived by the
            # caller from this function's return value: the stop below can
            # raise, and a raise must not read as "nothing committed" (review
            # round 2, N6).
            self._retirement_committed = True
        else:
            # A reduced/older handle without the latch keeps today's re-check
            # rather than retiring unguarded.
            try:
                reason = str(await self._handle_call_on_session_loop(may_refresh) or "")
            except Exception as exc:  # noqa: BLE001
                return f"kept: idle probe failed ({exc})"
            if reason:
                return f"kept: {reason} (arrived while retiring was announced)"
        logger.info("session runtime: retiring (%s)", reason_label)
        await self._handle_call_on_session_loop(request_stop)
        return "retiring"

    # -- the queued move (design note §5.4) ---------------------------------

    def _queue_move_op(self, conn: _ClientConn, frame: dict[str, Any]) -> dict[str, Any]:
        """The ``queue_move`` op body: install/refresh the intent, report the stage."""
        # The ``queue_move`` op body: install/refresh the intent, report the stage.
        # Idempotent by construction — re-sending the intent is the same intent
        # (the driver re-delivers after a runtime restart; see
        # ``network/move_queue.py``) — and deliberately cheap: it only records the
        # intent and makes sure the watcher exists. The work happens at the
        # boundary, in :meth:`_queued_move_watch`.
        if conn.kind != "attach" or id(conn.writer) not in self._clients:
            # Same shape gate as ``desktop_watch``: the queue's sender is a
            # live attach connection (this device's relay). A refusal travels
            # as the dispatcher's error frame.
            raise ValueError("a queued move requires a live attach connection")
        if not callable(getattr(self._handle, "begin_retire", None)) or not callable(
            getattr(self._handle, "end_retire", None)
        ):
            # The capability advertises exactly this pair; the check here is
            # belt to the wire's braces, and the sentence matches the relay's
            # own fold so both ends say one thing.
            raise ValueError("this runtime cannot queue a move; reload it first")
        to_device = str(frame.get("to_device") or "")
        to_name = str(frame.get("to_name") or "") or to_device
        existing = self._queued_move or {}
        self._queued_move = {
            "to_device": to_device,
            # The FIRST delivery's instant is kept: it is when the user asked,
            # and a re-delivery after a restart must not re-date the request.
            "at": float(existing.get("at") or time.time()),
            "to_name": to_name,
        }
        self._ensure_queued_move_watcher()
        return {
            "stage": self._queued_move_stage or "queued",
            "to_device": to_device,
            "to_name": to_name,
        }

    def _ensure_queued_move_watcher(self) -> None:
        """Start the watcher if it is not already running (idempotent)."""
        # Start the watcher if it is not already running (idempotent).
        # TWO CALLERS, TWO THREADS. The boot path and the ``queue_move`` op run on
        # the runtime's own loop; :func:`notify_move_queued` arrives from the tool
        # call that just wrote the marker, on the SESSION's loop (or a plain
        # thread, for a host that drives tools synchronously). The task must land
        # on the RUNTIME's loop either way, because everything the watcher awaits
        # (``announce_retiring``, the handle hops) is bound to it — a task created
        # on the caller's loop would announce through closures this runtime never
        # publishes on.
        task = self._queued_move_task
        if task is not None and not task.done():
            return
        target = self._loop or _running_loop()
        if target is None:
            # A reduced host driving the op body off any loop has nowhere to
            # schedule this; the intent stays set and a later op from the loop
            # path starts the watcher. Belt, not the wire path.
            return

        def start() -> None:
            existing = self._queued_move_task
            if existing is not None and not existing.done():
                return
            self._queued_move_task = target.create_task(self._queued_move_watch())

        if _running_loop() is target:
            start()
            return
        try:
            target.call_soon_threadsafe(start)
        except RuntimeError:
            # The runtime's loop is already closed: there is no session left to
            # honour the request, and the durable marker is what a successor
            # reads. Nothing to start, and nothing to report to the tool that
            # has already returned its receipt.
            logger.debug("queued move: runtime loop closed; intent left for the successor")

    def _register_queued_move_waker(self) -> None:
        """Publish this runtime in the process index a tool call wakes (idempotent).

        Named as a method rather than done inline at boot so the test rig and the
        boot path register the SAME way — a rig that spelled it differently would
        pass while production stayed unwoken, which is the class of defect the
        index exists to close (agent review round 1, B1).
        """
        _HOSTED_RUNTIMES[self._record.session_id] = self

    def _unregister_queued_move_waker(self) -> None:
        """Withdraw it again; a wake after this finds no consumer, by design."""
        if _HOSTED_RUNTIMES.get(self._record.session_id) is self:
            _HOSTED_RUNTIMES.pop(self._record.session_id, None)

    async def _apply_queued_cwd_move(self) -> str:
        """Consume a QUEUED cwd intent at an idle boundary; say why if not."""
        # Consume a QUEUED cwd intent at an idle boundary; say why if not.
        # THE SAME ACT AS A NETWORK MOVE with a different payload, so it rides the
        # one Trigger this runtime already has (this watcher, announce_retiring,
        # request_stop) rather than a second retirement path. Everything mesh-shaped
        # is skipped: no ``move_pending`` frame, no ``to_device``/``to_name``, no
        # ``to=`` on the announce -- the frame carries ``cwd`` and no peer.
        # THE CHECKS RUN IN THIS ORDER, and the order is the point:
        # 1. CAPABILITY. A host that cannot restart this runtime cannot act on a move
        # at all. The tool refuses such a request at the CALL
        # (``_cwd_move_predicted_hold``); a marker still reaching here was queued
        # by another host, so it is held rather than acted on.
        # 2. THE BOUNDARY, ``may_refresh`` — the one predicate that already answers
        # "is this runtime doing nothing it would lose" (a live turn, a parked
        # gate, a goal loop, subagents, background jobs, the wake window). Busy is
        # not a hold and records nothing: the intent simply stays queued.
        # 3. THE DESTINATION STILL EXISTS. It was checked at enqueue, but a turn can
        # delete it afterwards, and retiring toward it booted a successor in a
        # directory that was gone (QA round 2, Q2; agent review round 2, m-d).
        # 4. THE RETIREMENT, in one of two forms. When an attached viewer declares
        # ``cwd_adoption`` it follows the move, so the session simply retires. When
        # NOTHING can follow, the destination is written as the session's RECORDED
        # TRUTH first (``cwd_move.accept_handoff``) and the runtime retires second,
        # so the next engage of any kind boots there. Before this the viewer-less
        # case was a hold (``no_capable_viewer``) that aged out after thirty
        # minutes with the cwd unchanged: a headless session could never move
        # itself at all.
        # 5. THE LATCH, which re-checks idleness in the same synchronous step. A
        # refused latch rolls a written handoff back to ``queued``: work arrived,
        # this runtime is staying, and the next engage must not act on a move it
        # is still here to make.
        # ONLY TWO HOLD REASONS SURVIVE, both transient and both re-judged on the
        # next tick: a destination that went away, and a boundary that could not be
        # read. Each is written once per reason, logged, and ANNOUNCED — painted for
        # the user and journalled for the agent's next turn. Nothing is left to
        # lapse: a request ends committed, or at an explicit reason.
        # Returns ``"retiring"`` when it latched and announced, ``"waiting"`` when
        # an intent exists but cannot be acted on yet, ``""`` when there is nothing
        # to do.
        # ONLY AN IN-FLIGHT MESH MOVE BLOCKS: a stood-down one leaves the stage at
        # ``cancelled`` (or a terminal record phase) for the relay's ``queue_move``
        # reply to read, and treating that as in-flight made every later cwd move
        # in this runtime a silent no-op (agent review round 2, R2-M1).
        if (
            self._queued_move is not None
            or self._queued_move_stage in _MOVE_IN_FLIGHT_STAGES
            or self._retirement_committed
        ):
            return ""
        from pathlib import Path

        from local_operator.session import cwd_move

        root = Path(getattr(self, "_config_root", None) or config_dir())
        intent = cwd_move.read_move_intent(root, self._record.session_id)
        if intent is None:
            return ""
        if intent.stage != cwd_move.STAGE_QUEUED:
            # A STAGE THIS LOOP DOES NOT ACT ON. An ``expired`` document can still
            # sit on disk from a build that aged holds: announce it once (the
            # watched-request memo is what makes it once) so a lapse written by
            # that build is not silent, even though nothing ages anything now.
            if intent.stage == cwd_move.STAGE_EXPIRED and (
                intent.request_id == self._cwd_move_watched_request
            ):
                self._cwd_move_watched_request = ""
                await self._announce_cwd_move_expired(intent)
            return ""
        self._cwd_move_watched_request = intent.request_id
        # CAPABILITY FIRST: a host whose handle cannot restart the session in
        # another directory can never honour the request, and the tool refuses
        # this at the CALL (``_cwd_move_predicted_hold``), so reaching here means
        # another host queued it and this one picked it up.
        hold = self._cwd_move_predicted_hold()
        if hold:
            await self._note_cwd_move_blocked(root, cwd_move, intent, hold)
            return "waiting"
        probe = getattr(self._handle, "may_refresh", None)
        latch = getattr(self._handle, "begin_retire", None)
        if not callable(probe) or not callable(latch):
            return ""  # unreachable: the capability check above holds instead
        try:
            reason = str(await self._handle_call_on_session_loop(probe) or "")
        except Exception:  # noqa: BLE001 -- an unreadable probe keeps the runtime
            await self._note_cwd_move_blocked(root, cwd_move, intent, "boundary_unreadable")
            return "waiting"
        if reason:
            return "waiting"
        try:
            cwd_move.resolve_destination(
                intent.destination_cwd, effective_cwd=intent.destination_cwd
            )
        except cwd_move.CwdMoveRefused:
            await self._note_cwd_move_blocked(root, cwd_move, intent, "destination_unavailable")
            return "waiting"
        # The condition is gone (the directory came back), and so is this
        # process's "already tried" for it: a destination that vanishes again
        # is a new hold, announced again, exactly as the cleared marker says.
        self._cwd_move_hold_attempted = None
        if intent.blocked_reason:
            # Clear the notice in the same tick that acts on the request.
            cwd_move.mark_blocked(root, self._record.session_id, "")

        if self._cwd_move_successor_guaranteed():
            # A VIEWER FOLLOWS NOW. It declared ``cwd_adoption``, so its next
            # engage happens wherever it was told the session went; the durable
            # marker still commits on that successor's boot, exactly as below.
            return await self._retire_for_queued_move(latch, intent.destination_cwd)

        # NOBODY CAN FOLLOW, AND THE MOVE STILL HAS TO HAPPEN. Write the
        # destination as the session's RECORDED TRUTH first, then retire: the
        # successor is whoever engages next (a message, a wake, ``lop exec``),
        # and it boots at the destination because every engage path reads that
        # marker through ``engage_runtime``. This is the whole of the viewer-less
        # fix — before it, this branch recorded ``no_capable_viewer`` and the
        # request aged out with the cwd unchanged.
        handoff = cwd_move.accept_handoff(root, self._record.session_id, intent)
        if handoff is None:
            # Cancelled or replaced between the read above and this write: a
            # later request owns the document now, and this one must not publish
            # its destination over it.
            return "waiting"
        outcome = await self._retire_for_queued_move(latch, handoff.destination_cwd)
        if outcome != "retiring":
            # THE LATCH REFUSED: work arrived between the idle probe and the
            # claim, so this runtime is staying. Undo the write or the next
            # engage would act on a move this runtime is still here to make.
            # Same order as the desktop path: publish, then commit, and roll the
            # durable copy back if the commit is refused.
            cwd_move.rollback_handoff(root, self._record.session_id, handoff)
        return outcome

    async def _retire_for_queued_move(self, latch: Any, destination: str) -> str:
        """Claim the retire latch, then announce and stop. Shared by both paths.

        The latch RE-CHECKS idleness in the same synchronous step as the claim,
        which is why the probes above do not have to be atomic: a change between
        probe and latch simply refuses and the next tick retries.
        """
        accepted = await self._handle_call_on_session_loop(lambda: latch("cwd-move", "cwd move"))
        if not accepted:
            return "waiting"
        self._queued_move_stage = "retiring"
        await self.announce_retiring("cwd-move", cwd=destination)
        request_stop = getattr(self._handle, "request_stop", None)
        if callable(request_stop):
            await self._handle_call_on_session_loop(request_stop)
        return "retiring"

    def cwd_move_viewer_follows(self) -> bool:
        """Whether an attached viewer will carry a queued cwd move itself. Never raises.

        The public read of :meth:`_cwd_move_successor_guaranteed` for a host that
        is about to stop, and it has to be taken BEFORE the teardown: closing the
        runtime drops every client, after which "nobody is attached" is true of
        every session and says nothing about who was following this one.
        """
        try:
            return self._cwd_move_successor_guaranteed()
        except Exception:  # noqa: BLE001 -- unknown is treated as "somebody follows"
            return True

    def publish_queued_cwd_move_at_stop(self) -> str:
        """Hand a still-``queued`` cwd move to the record: this host is stopping.

        THE STOP IS THE IDLE POINT THE REQUEST WAS WAITING FOR. A move asked for
        mid-turn is consumed at the runtime's next point of idleness, and for a
        host whose lifetime IS its run -- `lop exec`, so every session the
        ``sessions`` tool spawns -- that point never arrives while it is alive:
        the turn ends and the process leaves. The tool had already answered
        "handing off ... the next thing to start it starts it in the new
        directory", and nothing wrote the handoff, so the request was left
        ``queued`` under a dead owner. The next engage then started a successor
        in the OLD directory, which consumed the request as its own and retired
        itself 0.17 s after it started -- under the peer message that had woken
        it (2026-12-10, 0.120.0; see ``cwd_move.spawn_cwd_for_session``).

        Same act as :meth:`_apply_queued_cwd_move` step 4, minus the retire that
        is already happening: ``accept_handoff`` makes the destination the
        session's recorded truth, so the next engage of any kind boots there.

        CALLED AFTER THE RUNTIME'S LOOP HAS STOPPED (``ExecControl.aclose``), so
        the watcher -- cancelled and joined in ``_shutdown_impl`` -- cannot be
        between its own read and write of the same marker.

        NOT EVERY QUEUED REQUEST IS PUBLISHED:

        * a mesh move in flight owns this retirement (the same guard the idle
          consumer applies);
        * a host that could never restart the session was refused at the call,
          and a marker reaching here was queued by another host;
        * a destination that is gone is left ``queued`` and UNMARKED, on purpose:
          the hold's announcement is keyed off the marker's reason
          (``_note_cwd_move_blocked``), so recording it here, where nobody can be
          told, would silence the runtime that boots next and can tell them.

        The caller decides the one thing this cannot know after a teardown --
        whether an attached viewer was going to follow (:meth:`cwd_move_viewer_follows`).

        Returns ``"handoff"`` when it published and ``""`` otherwise. Never
        raises: it runs in a teardown, and a marker that could not be written
        must not change how the run ends (the next engage adopts an orphaned
        request by itself, so the move is still not lost).
        """
        try:
            if (
                self._queued_move is not None
                or self._queued_move_stage in _MOVE_IN_FLIGHT_STAGES
                or self._retirement_committed
            ):
                return ""
            from pathlib import Path

            from local_operator.session import cwd_move

            root = Path(getattr(self, "_config_root", None) or config_dir())
            session_id = self._record.session_id
            intent = cwd_move.read_move_intent(root, session_id)
            if intent is None or intent.stage != cwd_move.STAGE_QUEUED:
                return ""
            if self._cwd_move_predicted_hold():
                return ""
            try:
                cwd_move.resolve_destination(
                    intent.destination_cwd, effective_cwd=intent.destination_cwd
                )
            except cwd_move.CwdMoveRefused:
                logger.warning(
                    "queued move: session %s stopped with its move to %s still queued; "
                    "that directory is gone, so the request waits for the next runtime",
                    session_id,
                    intent.destination_cwd,
                )
                return ""
            if cwd_move.accept_handoff(root, session_id, intent) is None:
                return ""
            logger.info(
                "queued move: session %s stopped before its idle point; its move to %s "
                "is handed to the next engage",
                session_id,
                intent.destination_cwd,
            )
            return "handoff"
        except Exception:  # noqa: BLE001 -- a teardown step must not fail the run
            logger.warning(
                "queued move: could not hand off at stop for %s",
                getattr(self._record, "session_id", "?"),
                exc_info=True,
            )
            return ""

    def _cwd_move_predicted_hold(self) -> str:
        """The reason this runtime could NEVER act on a cwd move, or ``""``."""
        # The reason this runtime could NEVER act on a cwd move, or ``""``.
        # ASKED AT THE CALL as well as at the idle point: :func:`notify_move_queued`
        # answers a tool call with this, so a host that cannot restart the session
        # anywhere refuses the request immediately instead of queueing one that can
        # only ever sit there. Busy and a vanished destination are facts of the idle
        # point and are judged there.
        # NO VIEWER IS NOT A HOLD ANY MORE. Before the durable handoff, "nobody can
        # follow" made a move impossible, so this used to record ``no_capable_viewer``
        # and wait for expiry. The destination is now written to the session's marker
        # and the next engage of any kind boots there, so the same fact only decides
        # WHICH retirement shape is taken — see :meth:`_apply_queued_cwd_move`.
        return _cwd_move_host_hold(self._handle)

    def _cwd_move_successor_guaranteed(self) -> bool:
        """Whether some live viewer will adopt the destination and re-engage."""
        # Whether some live viewer will adopt the destination and re-engage.
        # THE PRECONDITION OF THE WHOLE ACT (agent review round 1, B2). Retiring a
        # session toward a directory nothing will spawn into is how a move leaves a
        # session that boots, retires and exits on every open. A viewer proves it
        # can follow by declaring ``cwd_adoption`` in its auth frame — the same
        # additive-key negotiation every other capability uses — so an older build,
        # a phone viewer and a headless runtime are all honestly "nobody can take
        # this" instead of a guess about what another process does on disconnect.
        # EVENTUAL, NOT EAGER (agent review round 2, m-c): a viewer that is parked
        # (a sidebar facade with no refresh callback) adopts the destination on its
        # next engage rather than at once, so the session may sit cold in between.
        # It still converges on the destination and never loops.
        # NO VIEWER IS THE ORDINARY HEADLESS CASE, and it no longer blocks anything:
        # it selects the HANDOFF retirement instead (the destination is written to
        # the marker before the runtime stops, so the next engage boots there). This
        # predicate is therefore a routing question — does somebody follow me now,
        # or does the durable record carry the move until the next engage — and not
        # the precondition it used to be.
        for conn in list(self._clients.values()):
            if conn.kind == "attach" and conn.cwd_adoption:
                return True
        return False

    async def _note_cwd_move_blocked(
        self, root: Path, cwd_move: Any, intent: Any, reason: str
    ) -> None:
        """Record, log and ANNOUNCE a hold, once per reason per request."""
        # Record, log and ANNOUNCE a hold, once per reason per request.
        # THE MARKER IS THE MEMO. The consumer re-reads the intent every tick, so
        # "already recorded" is ``intent.blocked_reason == reason`` on the request
        # in hand — a new request starts with no reason and is announced afresh,
        # which a runtime-wide memo got wrong (agent review round 2, m-a). The
        # watcher ticks twice a second; nothing here runs again until the reason
        # changes.
        # THE MEMO IS WRITTEN BEHIND THE JOURNAL, never ahead of it
        # (:func:`_record_cwd_move_hold`), so it cannot claim a notice that was
        # never recorded. What bounds the retries that order would otherwise
        # allow is ``_cwd_move_hold_attempted``, below.
        if intent.blocked_reason == reason:
            return
        attempt = (str(intent.request_id), reason)
        if self._cwd_move_hold_attempted == attempt:
            return
        # Set BEFORE the awaits, and whatever they answer: this runtime tries a
        # given hold once. The marker is written only behind a journal row that
        # landed (``_record_cwd_move_hold``), so without this a failing journal
        # would repaint the notice at the watcher's rate.
        self._cwd_move_hold_attempted = attempt
        await _record_cwd_move_hold(
            self._handle,
            root,
            self._record.session_id,
            intent,
            reason,
            hop_fallback=self._handle_call_on_session_loop,
        )

    async def _announce_cwd_move_expired(self, intent: Any) -> None:
        """Say a held move ran out of time, instead of deleting it silently."""
        logger.warning(
            "queued move: the move of session %s to %s expired without happening",
            self._record.session_id,
            intent.destination_cwd,
        )
        from local_operator.tools.builtin import sessions_move_expiry_sentence

        await self._announce_cwd_move(
            sessions_move_expiry_sentence(intent.destination_cwd, intent.source_cwd),
            f"cwd move expired: {intent.destination_cwd}",
        )

    async def _announce_cwd_move(self, text: str, raw: str) -> bool:
        """Tell the USER now and the AGENT at its next turn."""
        # Tell the USER now and the AGENT at its next turn. Never raises.
        # The pair, its loop discipline and the meaning of the answer are
        # :func:`_announce_cwd_move_on`'s — shared with the boot pass
        # (:func:`hold_unreachable_cwd_move_at_boot`), which announces the same
        # hold before this runtime exists. Here the reduced-host fallback is the
        # runtime's ordinary hop to the session's loop.
        return await _announce_cwd_move_on(
            self._handle, text, raw, hop_fallback=self._handle_call_on_session_loop
        )

    async def _queued_move_watch(self) -> None:
        """Watch for the queued move's safe point; then pause, announce, retire."""
        # Watch for the queued move's safe point; then pause, announce, retire.
        # THE SEQUENCE (design note §5.4), and each step's reason:
        # 1. THE RECORD GATES EVERYTHING. A ``--cancel-queued``, a fold by the
        # relay, or a commit that overtook this runtime all read the same way:
        # the intent is dead and this stands down. Re-read before every step,
        # so a cancel is still honoured while the move is ``finishing``.
        # 2. THE BOUNDARY is ``is_busy`` — the design's own predicate (a live
        # turn, a parked gate, a running goal loop, live subagents and
        # background jobs). The queue refuses to drain turns; it waits for
        # one to end.
        # 3. THE LATCH (``begin_retire``) runs its check and its commit as ONE
        # hop, and from there every admission refuses: this is the design's
        # ``paused`` — "quiesced: no new turns admitted".
        # 4. THE CLAIM (``move_queue.claim_pause``) writes ``paused`` on the
        # record under the same lock ``--cancel-queued`` takes. It is the
        # cancel point of no return, and doing it in THIS order (latch, then
        # claim) is what makes the cancel race correct: a cancel that wins
        # the lock leaves the claim unwritable, and the latch is then
        # released with ``end_retire`` so the session serves again — a
        # latched runtime left holding a cancelled move would refuse every
        # admission for the rest of its life.
        # 5. ANNOUNCE + WINDOW. ``move_pending`` goes to every attached client,
        # then the bounded window (``network.move.attach_window_s``, default
        # 30 s) runs. Skipped entirely when NO attach client is registered:
        # there is nobody the window could be for, and every other case pays
        # 30 s for an empty room. (A client that attaches during the window
        # is admitted — no fence is held, by design — and hears the
        # retirement below like everyone else.)
        # 6. RETIRE: the ordinary ``retiring`` announcement, carrying
        # ``reason: "moved"`` and the destination's name in ``to`` — the
        # frame a client turns into ``MOVED_REASON``, going cold WITHOUT the
        # local re-engage a build refresh would justify — then the ordinary
        # stop request. The copy that follows is the relay's
        # (``network/move_queue.py``); this runtime's part ends here.
        try:
            await self._queued_move_run()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — a watcher must never take the server down
            logger.warning(
                "queued move: the watcher failed for %s", self._record.session_id, exc_info=True
            )
            # RELEASE THE LATCH ON THE WAY OUT (review round 1, F1). A raise
            # between the latch (step 3) and the claim (step 4) — `claim_pause`
            # on a lock timeout, a write error — must not leave a runtime that
            # serves yet refuses every admission. Best effort by contract: the
            # warning above is the record, and an unwind that raised would mask
            # the reason this block is running at all.
            if self._queued_move_latched and not self._retirement_committed:
                try:
                    end_retire = getattr(self._handle, "end_retire", None)
                    if callable(end_retire):
                        await self._handle_call_on_session_loop(end_retire)
                except Exception:  # noqa: BLE001 — the warning above is the record
                    logger.debug("queued move: could not release the latch", exc_info=True)
                finally:
                    self._queued_move_latched = False
            self._queued_move = None
            self._queued_move_stage = ""

    async def _queued_move_run(self) -> None:
        """One pass's loop body — split from the wrapper for the try/finally above."""
        # One pass's loop body — split from the wrapper for the try/finally above.
        # THE CWD INTENT IS POLLED, NOT SAMPLED (agent review round 1, B1; UX round
        # 1, U1). A tool call queues a move MID-TURN, so the first tick after it is
        # always "not at a boundary yet": a watcher that returned there would leave
        # the intent to whatever later start happened to occur, which in practice
        # was the next process boot. A queued intent therefore keeps this loop
        # alive until it is acted on, cancelled, expired or the runtime goes away,
        # and the plain "nothing queued" case still returns on the first tick — the
        # cost this loop is allowed to pay in an idle runtime is exactly zero.
        from pathlib import Path

        from local_operator.network import move_queue

        session_id = self._record.session_id
        # Function-local like the import above: this module deliberately keeps
        # its stdlib path imports at the point of use rather than widening the
        # module namespace for one reader.
        root = Path(getattr(self, "_config_root", None) or config_dir())

        while True:
            if self._closed.is_set():
                return
            # BEFORE ANY MESH WORK: a cwd intent must never reach the record
            # gate below, send a move_pending frame, or name a peer.
            cwd_outcome = await self._apply_queued_cwd_move()
            if cwd_outcome == "retiring":
                return
            if cwd_outcome == "waiting":
                # AN INTENT EXISTS AND IS NOT YET ACTIONABLE: stay on it. This is
                # the mid-turn case a tool call always creates, and the sleep is
                # the same tick the mesh poll below pays.
                await asyncio.sleep(QUEUED_MOVE_TICK_S)
                continue
            if self._queued_move is None:
                return
            movement = dict(self._queued_move)
            to_device = str(movement.get("to_device") or "")
            to_name = str(movement.get("to_name") or "") or to_device

            # 1. THE RECORD GATES EVERYTHING. A small JSON read; kept
            #    synchronous because it is a file read of a few hundred bytes
            #    on a half-second cadence, not a per-turn cost.
            try:
                record = move_queue.read_record(root, session_id)
            except Exception:  # noqa: BLE001 — an unreadable record is "stand by"
                record = None
            phase = str((record or {}).get("phase") or "")
            already_claimed = phase == move_queue.QUEUE_PHASE_PAUSED
            if not already_claimed and phase not in (
                move_queue.QUEUE_PHASE_QUEUED,
                move_queue.QUEUE_PHASE_FINISHING,
            ):
                # Absent, or terminal for this runtime's purposes (cancelled,
                # failed, resumed, or already copying): the intent is dead.
                # ``paused`` is handled above: a previous process claimed the
                # pause and died before retiring, and the claim IS the
                # commitment — this process re-runs the tail.
                self._queued_move = None
                self._queued_move_stage = "cancelled" if not phase else phase
                return

            # 2. THE BOUNDARY.
            #    ``getattr`` probe rather than a direct call: the base
            #    ``SessionHandle`` protocol does not publish ``is_busy``, and a
            #    reduced host without it has no turn to wait for — the same
            #    probe shape the dispatcher's other capability reads use.
            busy_probe = getattr(self._handle, "is_busy", None)
            busy = (
                bool(await self._handle_call_on_session_loop(busy_probe))
                if callable(busy_probe)
                else False
            )
            if busy:
                self._queued_move_stage = "finishing"
                await asyncio.sleep(QUEUED_MOVE_TICK_S)
                continue

            # 3. THE LATCH.
            if not already_claimed:
                begin_retire = getattr(self._handle, "begin_retire", None)
                latched = (
                    await self._handle_call_on_session_loop(
                        begin_retire,
                        "moved",
                        f"moving to {to_name}" if to_name else "moving to another device",
                    )
                    if callable(begin_retire)
                    else False
                )
                if not latched:
                    # Work arrived between the probe and the latch (the latch
                    # re-checks in its own synchronous step): back to waiting.
                    self._queued_move_stage = "finishing"
                    await asyncio.sleep(QUEUED_MOVE_TICK_S)
                    continue
                self._queued_move_latched = True

                # 4. THE CLAIM — the cancel race's fulcrum.
                _claimed, outcome = await asyncio.to_thread(
                    move_queue.claim_pause, root, session_id
                )
                if outcome not in ("claimed", "already"):
                    # The cancel (or a fold) took the lock first. Release the
                    # latch so the session serves again and stand down; the
                    # record already says why (cancelled / failed / ahead).
                    # ``already`` is NOT an error: the record says ``paused``,
                    # which is this very step done by an earlier instance of
                    # this process — the claim IS the commitment, so proceed.
                    released = False
                    end_retire = getattr(self._handle, "end_retire", None)
                    if callable(end_retire):
                        released = await self._handle_call_on_session_loop(end_retire)
                    self._queued_move_latched = False
                    logger.info(
                        "queued move: stood down for %s (record was %s, latch released: %s)",
                        session_id,
                        outcome,
                        released,
                    )
                    self._queued_move = None
                    self._queued_move_stage = "cancelled"
                    return
            self._queued_move_stage = "paused"

            # 5. ANNOUNCE + WINDOW.
            viewers = [conn for conn in list(self._clients.values()) if conn.kind == "attach"]
            if viewers:
                frame = {
                    "op": "move_pending",
                    "session_id": session_id,
                    "to": to_name,
                    "to_device": to_device,
                }
                await asyncio.gather(*(self._send_to(conn, frame) for conn in viewers))
                window = _queued_move_window_s(root)
                if window > 0:
                    await asyncio.sleep(window)

            # 6. RETIRE.
            self._queued_move_stage = "retiring"
            # READY-TO-RESUME, published WITH the retirement so the coordinator
            # learns the move is ready in the same frame the session declares
            # it is leaving for. The value is the checkpoint id a successor may
            # resume from, or "" when there is no readable resume record — a
            # deferred/absent checkpoint must NOT advertise readiness, so the
            # coordinator does not claim a continuation that cannot happen.
            ready = ""
            ready_probe = getattr(self._handle, "ready_to_resume", None)
            if callable(ready_probe):
                ready = await self._handle_call_on_session_loop(ready_probe)
            await self.announce_retiring("moved", to=to_name, checkpoint_id=ready or "")
            self._retirement_committed = True
            # THE RETIREMENT SUPERSEDES THE LATCH: past the announcement the
            # session is LEAVING, so an ``end_retire`` would be wrong — the
            # unwind only ever releases a latch that has not become a departure.
            self._queued_move_latched = False
            request_stop = getattr(self._handle, "request_stop", None)
            if callable(request_stop):
                await self._handle_call_on_session_loop(request_stop)
            else:
                # The queue op gates on the retire pair, not on this call, so
                # a handle without ``request_stop`` can reach here in a
                # reduced host. The announcement is already out: say what
                # could not be done rather than pretending the session left.
                logger.warning(
                    "queued move: handle for %s has no request_stop; the runtime stays up",
                    session_id,
                )
            self._queued_move = None
            self._queued_move_stage = ""
            return

    async def _already_admitted(self, op: str, frame: dict[str, Any]) -> bool:
        """Is this a retry of a turn the transcript already carries?."""
        # Is this a retry of a turn the transcript already carries?
        # Only ``prompt`` carries a durable, append-only identity, so only it can
        # be answered from the transcript. ``steer`` is deliberately excluded:
        # its idempotency is the handle's own reservation map, and a steer is not
        # an append-only user row to match against.
        # Optional capability, probed — a reduced handle without it simply never
        # reports a duplicate, which is the pre-idempotency behaviour; the same
        # probe failing for any other reason answers ``False`` for the same
        # reason (never fail a turn over a dedupe probe).
        # ASYNC, and hopped, because the read is the transcript's and the
        # transcript belongs to the session's loop — the same rule as the retire
        # probes below, through the same helper.
        if op != "prompt":
            return False
        command_id = str(frame.get("command_id") or "")
        if not command_id:
            return False
        checker = getattr(self._handle, "has_admitted_command", None)
        if not callable(checker):
            return False
        try:
            return bool(await self._handle_call_on_session_loop(checker, command_id))
        except Exception:  # noqa: BLE001 — never fail a turn over a dedupe probe
            logger.debug("admitted-command probe failed", exc_info=True)
            return False

    async def _dispatch_with_authority(
        self,
        op: str,
        frame: dict[str, Any],
        conn: _ClientConn,
        *,
        deliver: Callable[[str], None] | None = None,
    ) -> str | AckDetail | ProfileActionReply:
        """``_dispatch`` with THIS connection's authority, for a seam that takes it."""
        # ``_dispatch`` with THIS connection's authority, for a seam that takes it.
        # The probe rather than a plain call for the reason ``_accepts_kw`` exists:
        # test rigs replace ``_dispatch`` outright to raise a chosen exception and
        # exercise the error-frame machinery (``test_server_registry_error_count``),
        # and those doubles take the two arguments the method took before a
        # connection's authority had to travel with the frame. A double is an
        # injected collaborator, not a caller to be migrated — the fallback below is
        # the identical call every one of them has always received.
        # ``deliver`` rides the same probe, and for the same reason: it is the one
        # ``complete_aside`` stream sink, built by the CALLER so the target
        # connection and the request id stay the caller's facts. A double that
        # predates it must keep being called with the arguments it takes.
        kwargs: dict[str, Any] = {}
        if _accepts_kw(self._dispatch, "authority"):
            # THE ASK-ANSWER PROOF (forged-surface fix). An ask answer is an
            # ORDINARY op — the record key alone may settle it — but the label it
            # records is read by the guard as operator consent, so whether this
            # frame proved the capability travels down as a value, exactly like
            # locality: ``_dispatch`` holds no ``conn`` and must not.
            proved = op in OPERATOR_PROOF_OPS and request_proof_ok(
                supplied=frame.get("operator_cap"),
                held=self._operator_cap,
                client_nonce=conn.operator_nonce,
                server_salt=conn.operator_salt,
            )
            # AND THE PHONE'S SIGNATURE, for the same reason and with the same
            # consequence: it decides the label, never whether the answer lands.
            phone_signed, phone_reason = (
                await self._phone_answer_proof(op, frame, conn)
                if op in answer_proof.OP_TO_ACT
                else (False, "")
            )
            kwargs["authority"] = _ConnectionAuthority(
                conn.locality,
                conn.capabilities,
                dict(conn.peer),
                operator_proved=proved,
                phone_signed=phone_signed,
                phone_reason=phone_reason,
                surface=conn.surface,
                kind=conn.kind,
                # ``getattr``: a reader test may hand in a reduced connection
                # double; absent reads as the fail-closed "not proved".
                mesh_verified=bool(getattr(conn, "mesh_verified", False)),
                peer_verified=bool(getattr(conn, "peer_verified", False)),
                # Loaded only for a non-local connection: a local one writes no
                # stamp, so it never pays for the identity read.
                stamped_by=self._mesh_device_id() if conn.locality != "local" else "",
                input_surface=_input_surface_for(
                    declared_origin=conn.origin,
                    kind=conn.kind,
                    locality=conn.locality,
                    surface=conn.surface,
                ),
                inline_ui=conn.inline_ui,
            )
        if deliver is not None and _accepts_kw(self._dispatch, "deliver"):
            kwargs["deliver"] = deliver
        # Strip caller-asserted transport/local identity fields before any
        # dispatch. `relay_auth_device_id` survives ONLY from the daemon socket
        # kind (which derives it from verified X-Lop-Device + X-Lop-Device-Key);
        # `local_device_id` is never a verified transport fact on any socket.
        # ``relay_auth_device_id`` and verified flags survive ONLY when this
        # socket proved ``operator_cap`` (now or earlier on this connection).
        # ``conn.kind`` is self-selected from the on-disk ``control_key``.
        _cap_ok = request_proof_ok(
            supplied=frame.get("operator_cap"),
            held=self._operator_cap,
            client_nonce=conn.operator_nonce,
            server_salt=conn.operator_salt,
        )
        if _cap_ok:
            conn.daemon_location_authority = True
        _courier_ok = (
            False
            if (_cap_ok or getattr(conn, "daemon_location_authority", False))
            else self._location_courier_ok(frame, conn, op)
        )
        _loc_transport_ok = bool(
            _cap_ok or getattr(conn, "daemon_location_authority", False) or _courier_ok
        )
        _untrusted_loc_keys = (
            "local_device_id",
            "local_authority",
            "transport_device_id",
            "location_device_id",
            "transport_verified",
            "by_transport_verified",
            "by_local_operator",
            "loc_transport_verified",
            "loc_local_operator",
        )
        if not _loc_transport_ok:
            _untrusted_loc_keys = _untrusted_loc_keys + ("relay_auth_device_id",)
        # ``courier_proof`` is consumed here and NEVER reaches ``_dispatch``,
        # broker, logs or any model-facing projection.
        _strip = set(_untrusted_loc_keys) | {"courier_proof"}
        if any(k in frame for k in _strip):
            frame = {k: v for k, v in frame.items() if k not in _strip}
        if _accepts_kw(self._dispatch, "loc_transport_verified"):
            kwargs["loc_transport_verified"] = _loc_transport_ok
        if _accepts_kw(self._dispatch, "loc_local_operator"):
            kwargs["loc_local_operator"] = bool(_cap_ok)
        return await self._dispatch(op, frame, **kwargs)

    async def _dispatch(
        self,
        op: str,
        frame: dict[str, Any],
        authority: _ConnectionAuthority = _LOCAL_AUTHORITY,
        *,
        deliver: Callable[[str], None] | None = None,
        loc_transport_verified: bool = False,
        loc_local_operator: bool = False,
    ) -> str | AckDetail | ProfileActionReply:
        """Run one control op and return its receipt."""
        # Run one control op and return its receipt.
        # ``authority`` is the CONNECTION's, carried into the payload seam so a gate
        # can weigh the caller rather than assume the loopback reading (round 1's V2
        # survived its first fix by exactly that assumption).
        # ``deliver`` is the frame sink for the ONE op that answers with a STREAM
        # rather than a single receipt (``complete_aside``). It exists so the
        # dispatcher keeps holding no ``conn`` — see ``_on_request``'s note on the
        # relay toggles, which are handled there for the same reason — while the
        # chunks still reach the connection that ASKED. The CALLER builds it, so
        # the target connection and the request id stay the caller's facts, and the
        # dispatcher is handed one opaque callable.
        from local_operator.mobile.types import has_image_refs, validate_control_frame

        # G5 rule 1: no op ever reads a frame-supplied mesh origin stamp.
        frame = _strip_frame_origin(frame)
        validate_control_frame(frame)
        h = self._handle
        # Only digest continuations pin their destination. A fixed owner can
        # check it here; the TUI must also check on its loop after image I/O.
        target_session_id = None
        if op in ("prompt", "steer") and has_image_refs(frame.get("images")):
            target_session_id = frame.get("session_id")
            if target_session_id is not None and target_session_id != self._record.session_id:
                raise ValueError("session_mismatch")
        if op == "acknowledge_attention":
            token = frame.get("completion_token")
            if not isinstance(token, str) or len(token) != 36:
                raise ValueError("completion_token must identify the rendered completion")
            acknowledge = getattr(self._handle, "acknowledge_attention", None)
            if not callable(acknowledge):
                raise ValueError("completion acknowledgements unavailable; update the owner")
            if "target" in frame and frame["target"] != "human_unread":
                raise ValueError("unknown receipt target")
            state = (
                await cast(Any, acknowledge)(token, human=True)
                if "target" in frame
                else await cast(Any, acknowledge)(token)
            )
            self._schedule_push()
            # The store's own answer, computed in the same write transaction that
            # decided the receipt. A handle that returns nothing (a test double,
            # or an owner whose ack is a bare op) answers with no state rather
            # than a fabricated one: see ``AckDetail`` for why the caller must
            # then stay inconclusive.
            return AckDetail("completion acknowledged", state if isinstance(state, dict) else {})
        if op == "ping":
            return "pong"
        if op == "snapshot":
            # Explicit snapshot requests always answer with a fresh projection
            # before the ack (even for watch-gated daemons at phone_watchers=0),
            # keeping suppression limited to unsolicited background repaints.
            await self._push(force_unwatched=True)
            return "snapshot sent"
        if op == "prompt":
            images = frame.get("images")
            fields: dict[str, Any] = {"images": images}
            parameters = inspect.signature(h.prompt).parameters
            if target_session_id is not None and "target_session_id" in parameters:
                fields["target_session_id"] = target_session_id
            # WHETHER THIS CALLER WANTS THE TURN'S OUTCOME, not just its durable
            # admission — probed exactly like ``command_id`` below, and absent
            # from every frame that predates the field (a viewer, the desktop
            # composer, ``lop send``), so those callers keep the ack-at-append
            # contract byte for byte. It exists for ONE caller: the peer relay's
            # first-prompt hop, whose receipt is the only thing that device's user
            # will ever see about a turn that ran on somebody else's machine
            # (``network.relay._prompt_on`` / ``_op_session_create``).
            #
            # AND IT ANSWERS IN A SHAPE OLD OWNERS CANNOT EMIT: a handle that
            # honours the wait returns ``settled: true`` beside ``detail``. An
            # owner from before this field never hears ``wait_complete`` and acks
            # at the durable append, so its reply is byte-identical to a settling
            # owner's success — which is why the CALLER must key "the turn
            # finished" off this marker and never off its own request (agent
            # review round 1, BLOCKER-1).
            honours_wait = "wait_complete" in parameters and bool(frame.get("wait_complete"))
            if honours_wait:
                fields["wait_complete"] = True
            # THE OPPOSITE OPT-IN: refuse a busy session NOW instead of parking the
            # ack behind the turn in flight. Only a literal ``false`` asks for it,
            # and only the phone relay sends it (``mobile/daemon.py``), because it
            # answers the ``TurnInFlight`` refusal by steering the same command
            # id; every other producer omits the key and keeps the wait. Probed
            # like the rest: a handle without the keyword (the TUI's) already
            # refuses a busy session outright, which is the answer asked for.
            if "wait_for_turn" in parameters and frame.get("wait_for_turn") is False:
                fields["wait_for_turn"] = False
            if "auto_steer" in parameters and frame.get("auto_steer") is True:
                fields["auto_steer"] = True
            if "command_id" in parameters:
                fields["command_id"] = frame.get("command_id")
            # Silent input metadata (see ``Message.input_mode``), probed exactly
            # like ``command_id`` above: a handle from before the carriage — the
            # TUI's, a reduced test host — never receives a keyword it would
            # drop, and an older CLIENT that omits the keys leaves its frames
            # byte-identical (``frame.get`` answers ``None``, which
            # ``Session.prompt`` turns back into an absent row field).
            if "input_mode" in parameters:
                fields["input_mode"] = frame.get("input_mode")
            if "input_path" in parameters:
                fields["input_path"] = frame.get("input_path")
            # ON-SCREEN TURN: True only when the admitting surface marked the
            # send so (Local Operator Computer's own voice admission). A frame
            # without the key answers False — an ordinary turn — and a handle
            # that predates the keyword keeps its exact old call shape.
            if "on_screen" in parameters:
                fields["on_screen"] = frame.get("on_screen") is True
            # The busy-send delivery mode rides the same probe: absent is the
            # legacy steer, and a handle that predates the keyword keeps its
            # exact old call shape (the client that sent a mode has already
            # refused against this owner on the capability, so nothing the
            # dispatch drops can downgrade a queued send).
            if "delivery" in parameters:
                fields["delivery"] = frame.get("delivery")
            # The audio door rides the same probe. A frame that omits the key
            # answers ``None`` (no recording), so every legacy send stays
            # byte-identical, and a handle that predates this keyword never
            # receives it — the candidate-level transport of
            # ``input_mode``/``input_path``, one contract revision later.
            if "audio" in parameters:
                fields["audio"] = frame.get("audio")
            requested_files = frame.get("files")
            if requested_files:
                # DOCUMENTS ARE A REFUSAL, NEVER A DROP (contract amendment 1).
                # A handle from before this carriage cannot resolve the
                # references, so forwarding the text without them would answer
                # a question the user believes was about the attached file.
                if "files" not in parameters:
                    from local_operator.session.errors import (
                        DocumentCarriageUnsupported,
                    )

                    raise DocumentCarriageUnsupported()
                fields["files"] = requested_files
            if authority.locality != "local" and "owner_typed" in parameters:
                # A REMOTE prompt (mesh ``drive`` member, a peer's ``sessions
                # send``, the relayed phone) is the user's turn but not the owner
                # typing on this machine: it must never authorize a card-free
                # account profile save — those go to the approval card, which
                # the operator's own devices can still answer with their
                # capability. Local attaches keep the default.
                fields["owner_typed"] = False
            # G5: the receiver-built stamp rides beside ``owner_typed``. Probed, so
            # a handle from before the carriage keeps its exact call shape.
            stamp = authority.mesh_origin()
            if stamp is not None and "mesh_origin" in parameters:
                fields["mesh_origin"] = stamp
            if "_file_admission" in parameters:
                from local_operator.session.file_provenance import user_admission

                fields["_file_admission"] = user_admission(authority, op)
            if authority.input_surface and "input_surface" in parameters:
                # ADR 0009: the origin is derived from the AUTHENTICATED
                # connection, probed like ``owner_typed``; a handle without the
                # keyword keeps its exact old call shape.
                fields["input_surface"] = authority.input_surface
            if (
                authority.kind == "daemon"
                and "location_device_id" in parameters
                and isinstance(frame.get("relay_auth_device_id"), str)
            ):
                _raw_loc_dev = str(frame["relay_auth_device_id"]).strip()
                if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", _raw_loc_dev):
                    fields["location_device_id"] = _raw_loc_dev
            # A terminal behind a socket isn't the in-process TUI. Pass an
            # explicit False for a legacy attach to suppress the local default.
            if "inline_ui" in parameters and authority.input_surface in {
                "desktop",
                "mobile",
                "tui",
            }:
                fields["inline_ui"] = authority.inline_ui and frame.get("inline_ui") is True
            _note_operator_chat(
                h, frame.get("text"), authority, self, str(frame.get("command_id") or "")
            )
            receipt = await h.prompt(frame["text"], **fields)
            if not honours_wait:
                return receipt
            # THE RECEIPT A SETTLING OWNER OWNS, and the field is the whole point:
            # a bare "prompt admitted" is what an owner that did NOT wait also
            # says, so without this marker the caller cannot tell a settled turn
            # from an append ack, and would report either one as a finished turn.
            # ``AckDetail.fields`` merges into the ack frame beside ``detail``;
            # a failing turn never reaches here (it raises ``FirstTurnFailed``).
            return AckDetail(str(receipt), {}, {"settled": True})
        if op == "steer":
            fields = {"images": frame.get("images")}
            parameters = inspect.signature(h.steer).parameters
            if target_session_id is not None and "target_session_id" in parameters:
                fields["target_session_id"] = target_session_id
            if "command_id" in parameters:
                fields["command_id"] = frame.get("command_id")
            # Same probe and same reasoning as the prompt op: a mid-turn
            # dictation rides the steer with its provenance, and a handle that
            # predates the carriage keeps its exact old call shape.
            if "input_mode" in parameters:
                fields["input_mode"] = frame.get("input_mode")
            if "input_path" in parameters:
                fields["input_path"] = frame.get("input_path")
            # Same probe and same meaning as the prompt op above.
            if "on_screen" in parameters:
                fields["on_screen"] = frame.get("on_screen") is True
            # The busy-send delivery mode rides the same probe: absent is the
            # legacy steer, and a handle that predates the keyword keeps its
            # exact old call shape.
            if "delivery" in parameters:
                fields["delivery"] = frame.get("delivery")
            # ...and the recording rides it like an image does: a mid-turn
            # audio send lands its blocks on the queued row rather than
            # dropping them at a handle that cannot take the keyword.
            if "audio" in parameters:
                fields["audio"] = frame.get("audio")
            requested_files = frame.get("files")
            if requested_files:
                # Same refusal contract as the prompt op above: a steer that
                # names documents on a handle that cannot carry them refuses
                # the correction rather than applying it without the file.
                if "files" not in parameters:
                    from local_operator.session.errors import (
                        DocumentCarriageUnsupported,
                    )

                    raise DocumentCarriageUnsupported()
                fields["files"] = requested_files
            if authority.locality != "local" and "owner_typed" in parameters:
                # Same rule as the prompt op above.
                fields["owner_typed"] = False
            stamp = authority.mesh_origin()
            if stamp is not None and "mesh_origin" in parameters:
                fields["mesh_origin"] = stamp
            if "_file_admission" in parameters:
                from local_operator.session.file_provenance import user_admission

                fields["_file_admission"] = user_admission(authority, op)
            if authority.input_surface and "input_surface" in parameters:
                # Same rule as the prompt op above: a phone steer into a
                # desk-started run makes that run mobile-origin.
                fields["input_surface"] = authority.input_surface
            if (
                authority.kind == "daemon"
                and "location_device_id" in parameters
                and isinstance(frame.get("relay_auth_device_id"), str)
            ):
                _raw_loc_dev = str(frame["relay_auth_device_id"]).strip()
                if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", _raw_loc_dev):
                    fields["location_device_id"] = _raw_loc_dev
            if "inline_ui" in parameters and authority.input_surface in {
                "desktop",
                "mobile",
                "tui",
            }:
                fields["inline_ui"] = authority.inline_ui and frame.get("inline_ui") is True
            _note_operator_chat(
                h, frame.get("text"), authority, self, str(frame.get("command_id") or "")
            )
            return await h.steer(frame["text"], **fields)
        if op == "abort":
            # The person's stop button on every surface, and the only sender that
            # says so. Probed like the prompt fields: a reduced handle may not
            # take the keyword.
            stop: dict[str, Any] = {}
            if "user_stop" in inspect.signature(h.abort).parameters:
                stop["user_stop"] = True
            return await h.abort(**stop)
        if op == "cancel":
            # Two rungs, one op, because the CHOICE is the feature. The default
            # is graceful: a supervisor cancelling a sentinel mid-``git push``
            # must not tear the push in half, and defaulting the other way makes
            # the dangerous behaviour the one you get by not thinking. Asking
            # for ``immediate`` is asking for ``abort``, so it routes there
            # rather than growing a second implementation of "stop now".
            #
            # Optional capability, getattr-probed like every other addition to
            # this dispatch: a reduced test handle or an older bridge answers
            # the unknown-op error, and a caller that needs a stop regardless
            # falls back to ``abort`` (or to the stop ladder). Additive on the
            # wire for the same reason ``peer_message`` and ``stop`` were, so
            # no PROTOCOL_VERSION bump.
            if str(frame.get("mode", "graceful")) == "immediate":
                return await h.abort()
            cancel = getattr(h, "cancel_gracefully", None)
            if not callable(cancel):
                raise ValueError("this session cannot cancel at a tool boundary")
            typed_cancel = cast(Callable[[], Awaitable[str]], cancel)
            return await typed_cancel()
        if op in SUPPLEMENT_CONTROL_OPS:
            # Turn supplements ("Highlights"), memo §2.7. Additive and getattr-probed exactly
            # like ``cancel`` above: a reduced test handle or an older bridge answers the
            # unknown-op error rather than a silent no-op, so no PROTOCOL_VERSION moves.
            # NONE of these four is in ``_SYNC_PRIORITY_OPS``: ``steer`` and ``restart`` spend
            # money, and none of them is a way to regain control of a RUNNING turn.
            method = getattr(h, op, None)
            if not callable(method):
                raise ValueError("this session cannot run turn supplements; update the owner")
            anchor = str(frame.get("anchor", ""))
            if not anchor:
                raise ValueError(f"{op} needs the answer's anchor")
            if op == "supplement_dismiss":
                dismiss = cast(Callable[[str], Awaitable[str]], method)
                return await dismiss(anchor)
            job = str(frame.get("job", ""))
            if not job:
                raise ValueError(f"{op} needs the job id")
            if op == "supplement_steer":
                text = frame.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("supplement_steer needs a non-empty instruction")
                # The bound is the contract's (memo §2.7: <= 500 chars), enforced HERE so a
                # caller cannot spend a turn on text the fork's grammar would truncate.
                if len(text) > MAX_INSTRUCTION_CHARS:
                    raise ValueError(
                        f"supplement_steer text must be at most {MAX_INSTRUCTION_CHARS} "
                        "characters"
                    )
                steer = cast(Callable[[str, str, str], Awaitable[str]], method)
                return await steer(anchor, job, text)
            job_method = cast(Callable[[str, str], Awaitable[str]], method)
            return await job_method(anchor, job)
        if op == SUPPLEMENTS_READ_OP:
            # The lazy read (memo §2.11): `{anchor: newest row}` for the anchors a viewer
            # just mounted. Gated exactly like the four above, and it is the op the owner's
            # capability advertisement is keyed on -- a handle that cannot honour it must
            # not advertise `supplements-v1`.
            reader = getattr(h, SUPPLEMENTS_READ_OP, None)
            if not callable(reader):
                raise ValueError("this session cannot serve turn supplements; update the owner")
            anchors = frame.get("anchors")
            if not isinstance(anchors, list):
                raise ValueError("anchors must be a list of answer ids")
            read = cast(Callable[[list[str]], Awaitable[dict[str, Any]]], reader)
            rows = await read([str(item) for item in anchors])
            return AckDetail(detail="supplements", attention={}, fields={"supplements": rows})
        if op == "set_model":
            provider = str(frame.get("provider", ""))
            model_id = str(frame.get("model_id", ""))
            effort = frame.get("effort")
            if frame.get("offered_only") is True:
                # A remote create's choice (``relay._set_model_on``), which must
                # be one the catalogue here OFFERS: the requester never saw this
                # device's catalogue, so an id it does not serve is a typo or a
                # stale picker, never the deliberate escape hatch a local
                # ``/model <provider>/<id>`` is (QA round 1, Q2 on #3554).
                # Probed like ``effort``: a handle without the keyword applies
                # the pair as it always has, which is the pre-fix behaviour and
                # never a wrong refusal.
                strict = getattr(h, "set_model_effort", None)
                if callable(strict) and _accepts_kw(strict, "offered_only"):
                    typed_strict = cast(Callable[..., Awaitable[str]], strict)
                    return await typed_strict(
                        provider,
                        model_id,
                        str(effort) if effort else None,
                        offered_only=True,
                        **_settings_request_kw(strict, frame),
                    )
            if effort:
                # Optional capability, getattr-probed like every other addition
                # to this dispatch, and for the reason the ``cancel`` arm states:
                # the handle is duck-typed across several owners (the serving
                # session, a TUI-hosted one, and a long tail of test doubles),
                # so a third POSITIONAL argument would break every handler that
                # implements the two-argument call the protocol declares. An
                # owner without this method keeps answering ``set_model``, and
                # the level then degrades to the model's own default instead of
                # failing a switch the user asked for.
                with_effort = getattr(h, "set_model_effort", None)
                if callable(with_effort):
                    typed_model = cast(Callable[..., Awaitable[str]], with_effort)
                    return await typed_model(
                        provider, model_id, str(effort), **_settings_request_kw(with_effort, frame)
                    )
            set_model = cast(Callable[..., Awaitable[str]], h.set_model)
            return await set_model(provider, model_id, **_settings_request_kw(h.set_model, frame))
        if op == "set_effort":
            set_effort = cast(Callable[..., Awaitable[str]], h.set_effort)
            return await set_effort(
                str(frame.get("effort", "")), **_settings_request_kw(h.set_effort, frame)
            )
        if op == "rehome_if_current":
            # A sign-in re-homing a session whose model provider has no credential
            # left (design: the stranded default). Optional capability,
            # getattr-probed like every other addition to this dispatch: an older
            # or reduced handle answers the unknown-op sentence, which the caller
            # reads as "this session cannot be re-homed" and counts as zero moved
            # sessions — never as a failure of the sign-in that prompted it.
            #
            # Unlike the ``set_model`` arm above, there is no two-argument legacy
            # shape to preserve: the op is new in this build, so every
            # implementation takes all three fields, and the shape was validated
            # at the wire (``validate_control_frame``).
            rehome = getattr(h, "rehome_if_current", None)
            if not callable(rehome):
                raise ValueError("this session cannot be re-homed")
            typed_rehome = cast(Callable[[str, str, str], Awaitable[str]], rehome)
            return await typed_rehome(
                str(frame.get("expected", "")),
                str(frame.get("provider", "")),
                str(frame.get("model_id", "")),
            )
        if op == "complete_aside":
            complete_aside = getattr(h, "complete_aside", None)
            if not callable(complete_aside):
                raise ValueError("this owner cannot run off-record requests")
            # OPTIONAL CAPABILITY, probed rather than assumed (``_accepts_kw``,
            # the cached signature probe the routed-slash ops use): an older or
            # reduced owner takes ``turns`` alone, and a second ARGUMENT would
            # break every one of those handles. Such an owner simply never
            # streams, and the caller's settled answer is the whole reply — the
            # pre-stream behaviour.
            fields: dict[str, Any] = {}
            if deliver is not None and _accepts_kw(complete_aside, "on_delta"):
                fields["on_delta"] = deliver
            # ``aside_instruction`` is forwarded ONLY as the boolean False, and
            # only to a handle that advertises it. Two compatibility facts, one
            # direction each, and both are the reason the field is optional:
            # an owner built before this PR knows neither the body key nor the
            # keyword, so it wraps the turns it is sent (which is what a caller
            # that did not ask otherwise wants) — and a client built before this
            # PR sends no key at all, which reads here as "wrap", exactly as it
            # behaved then. A caller that supplied its own instruction says so,
            # and an owner that cannot hear it is still protected by
            # ``wrap_aside_turns`` being idempotent.
            if frame.get("aside_instruction") is False and _accepts_kw(
                complete_aside, "aside_instruction"
            ):
                fields["aside_instruction"] = False
            result = complete_aside(list(frame.get("turns") or []), **fields)
            if not inspect.isawaitable(result):
                raise ValueError("owner complete_aside operation must be awaitable")
            return await result
        if op == "slash":
            images = frame.get("images")
            if images:
                slash_images = getattr(h, "slash_images", None)
                if not callable(slash_images):
                    raise ValueError("this owner cannot route slash-command images")
                typed_slash_images = cast(
                    Callable[..., Awaitable[str]],
                    slash_images,
                )
                return await typed_slash_images(
                    str(frame.get("command", "")),
                    str(frame.get("args", "")),
                    images,
                    **_authority_kwargs(slash_images, authority),
                )
            # THE UN-IMAGED HALF CARRIES THE SAME AUTHORITY, and leaving it out is
            # how round 1's V2 survived the first fix: this branch used to call the
            # handle with no connection facts at all, and a TUI host's ``slash``
            # runs the line in the OWNER's terminal (``_run_slash_command``) —
            # where ``/archive`` writes the owner's own archive index. Measured
            # over two real relays on this head before the forward existed: a
            # ``drive`` member's ``{"op": "slash", "command": "archive"}`` with
            # one image attached archived the owner's session and wrote the
            # owner's index. The capability can only be weighed where the verb is
            # chosen, so it has to arrive.
            slash = getattr(h, "slash", None)
            if not callable(slash):
                raise ValueError("this owner cannot route slash commands")
            # Old daemon/reduced handles predate attachment-bearing slash ops AND
            # these two keywords; both are preserved for the call shape they have
            # always had, and ``_authority_kwargs`` is what makes the second half
            # of that true rather than assumed.
            typed_slash = cast(Callable[..., Awaitable[str]], slash)
            return await typed_slash(
                str(frame.get("command", "")),
                str(frame.get("args", "")),
                **_authority_kwargs(slash, authority),
            )
        if op == "new_conversation":
            return await h.new_conversation()
        if op == "resume_session":
            return await h.resume_session(str(frame.get("session_id", "")))
        if op == "profile_action_status":
            if not isinstance(h, ProfileActionStatusCapability):
                raise ValueError("this owner cannot verify profile actions")
            return await h.profile_action_status(
                action_id=frame["action_id"],
                receipt_id=frame["receipt_id"],
                profile_kind=frame["profile_kind"],
                profile_name=frame["profile_name"],
                tool_call_id=frame["tool_call_id"],
            )
        if op == "approval_answer":
            # ADR 0009 R10: an answer is human input; a live one flips the run in
            # flight to the answering connection's surface (undone if refused).
            return await _answer_noting_surface(
                h,
                None,
                authority,
                h.approval_answer(
                    frame["request_id"],
                    frame["approved"],
                    frame.get("remember", False),
                ),
            )
        if op in ("location_provide", "location_provide_local"):
            is_local_http = op == "location_provide_local"
            submit = getattr(h, "submit_location_fix", None)
            if not callable(submit):
                return AckDetail(
                    "location_unavailable",
                    {},
                    {
                        "ok": False,
                        "status": "location_unavailable",
                        "error": "location_unavailable",
                        "code": "location_unavailable",
                        "http_status": 503,
                    },
                )
            # `relay_auth_device_id` was stripped above on every non-daemon
            # connection, so reading it here can only observe daemon-stamped
            # verified identity. NEVER read `local_device_id` from caller frame.
            raw_dev = frame.get("relay_auth_device_id")
            auth_dev = raw_dev if isinstance(raw_dev, str) and raw_dev else None
            if is_local_http and auth_dev is None and loc_local_operator:
                # A `location_provide_local` frame that proved `operator_cap`
                # names the local desktop user; broker still enforces that the
                # prompt's `target_device_id` equals this host's device id (so
                # a phone-targeted prompt is never satisfied by it).
                from local_operator.paths import config_dir as _loc_cd
                from local_operator.places.consent import local_host_device_id as _lhid

                auth_dev = _lhid(_loc_cd())
            # `operator_cert` is trusted ONLY when this frame's `operator_sig`
            # was verified by `_location_authority_admitted` (consumable pair).
            sig_verified = False
            sig_pairs = getattr(self, "_loc_sig_ok_pairs", None)
            pair = (
                str(frame.get("request_id") or ""),
                str(frame.get("operator_sig") or ""),
            )
            if sig_pairs is not None and frame.get("operator_sig") and pair in sig_pairs:
                sig_pairs.discard(pair)
                sig_verified = True
            cert_dev = None
            if sig_verified and isinstance(frame.get("operator_cert"), str):
                try:
                    cert_obj = operator_verify.read_device_cert(frame["operator_cert"])
                    cd_val = getattr(cert_obj, "device_id", None)
                    cert_dev = cd_val if isinstance(cd_val, str) else None
                except Exception:  # noqa: BLE001 — cert chain already gated in signature check
                    cert_dev = None
            call_kw: dict[str, Any] = {}
            _auth_ok = loc_transport_verified or (is_local_http and bool(loc_local_operator))
            if _accepts_kw(submit, "auth_device_id"):
                call_kw["auth_device_id"] = auth_dev if _auth_ok else None
            if _accepts_kw(submit, "cert_device_id"):
                call_kw["cert_device_id"] = cert_dev
            if _accepts_kw(submit, "sig_verified"):
                call_kw["sig_verified"] = sig_verified
            if _accepts_kw(submit, "transport_verified"):
                call_kw["transport_verified"] = bool(_auth_ok)
            out = await cast(Any, submit)(frame, **call_kw)
            out_d: dict[str, Any] = dict(out) if isinstance(out, dict) else {}
            out_d.pop("attention", None)
            if is_local_http:
                fields = {k: v for k, v in out_d.items() if k != "detail"}
                return AckDetail(str(out_d.get("status") or "accepted"), {}, fields)
            if out_d.get("ok") is True:
                fields = {k: v for k, v in out_d.items() if k != "detail"}
                return AckDetail("accepted", {}, fields)
            st = str(out_d.get("status") or "")
            if st in ("already_settled", "unknown_or_closed_request"):
                return AckDetail(
                    "ignored_stale",
                    {},
                    {
                        "ok": True,
                        "status": "ignored_stale",
                        "request_id": str(frame.get("request_id") or ""),
                    },
                )
            code = str(out_d.get("error") or out_d.get("code") or st or "location_refused")
            return AckDetail(
                code,
                {},
                {
                    "ok": False,
                    "status": code,
                    "error": code,
                    "code": code,
                    "http_status": int(out_d.get("http_status") or 422),
                    "request_id": str(frame.get("request_id") or ""),
                },
            )
        if op in ("location_cancel", "location_cancel_local"):
            cancel = getattr(h, "cancel_location_request", None)
            rid_str = str(frame.get("request_id") or "")
            if not callable(cancel):
                # Never fake a cancel receipt when the host cannot cancel.
                return AckDetail(
                    "cancel_refused",
                    {},
                    {
                        "ok": False,
                        "status": "cancel_refused",
                        "error": "cancel_refused",
                        "code": "cancel_refused",
                        "http_status": 503,
                        "request_id": rid_str,
                    },
                )
            ckw: dict[str, Any] = {}
            if _accepts_kw(cancel, "reason"):
                ckw["reason"] = str(
                    frame.get("reason") or frame.get("cancel_reason") or "cancelled"
                )
            _cd_dev = frame.get("relay_auth_device_id") if loc_transport_verified else None
            if isinstance(_cd_dev, str) and _cd_dev.strip() and _accepts_kw(cancel, "by_device_id"):
                ckw["by_device_id"] = _cd_dev.strip()
            _has_cd_dev = isinstance(ckw.get("by_device_id"), str)
            if _accepts_kw(cancel, "by_transport_verified"):
                ckw["by_transport_verified"] = bool(loc_transport_verified and _has_cd_dev)
            if _accepts_kw(cancel, "by_local_operator"):
                ckw["by_local_operator"] = bool(loc_local_operator and not _has_cd_dev)
            out = await cast(Any, cancel)(rid_str, **ckw)
            out_d = dict(out) if isinstance(out, dict) else {}
            out_d.pop("attention", None)
            st = str(out_d.get("status") or "")
            if out_d.get("ok") is not False and st == "cancelled":
                fields = {k: v for k, v in out_d.items() if k != "detail"}
                fields["ok"] = True
                fields["status"] = "cancelled"
                return AckDetail("cancelled", {}, fields)
            # Non-destructive already-closed statuses only; never ``unverified_caller``
            # or target mismatch (broker emits ``status="ignored"`` with ``reason``).
            if st in ("already_settled", "unknown_or_closed_request") or (
                st in ("ignored", "closed") and out_d.get("reason") is None
            ):
                return AckDetail(
                    "ignored_stale",
                    {},
                    {"ok": True, "status": "ignored_stale", "request_id": rid_str},
                )
            code = str(out_d.get("reason") or st or "cancel_refused")
            if code == "unverified_caller":
                http_st = 403
            elif code in ("unknown_or_closed_request", "not_found"):
                http_st = 404
            elif code == "not_target_device":
                http_st = 409
            else:
                raw_http = out_d.get("http_status")
                http_st = (
                    int(raw_http)
                    if isinstance(raw_http, int)
                    and not isinstance(raw_http, bool)
                    and 400 <= raw_http <= 599
                    else (409 if st == "ignored" else 422)
                )
            return AckDetail(
                code,
                {},
                {
                    "ok": False,
                    "status": code,
                    "error": code,
                    "code": code,
                    "http_status": http_st,
                    "request_id": rid_str,
                },
            )
        if op == "recall_steer":
            # v4: follower Esc-recall parity. Optional capability — an owner
            # host that predates it answers with the unknown-op error, which
            # the follower surfaces as "cannot recall here".
            recall = getattr(h, "recall_steer", None)
            if not callable(recall):
                raise ValueError("this owner cannot recall queued steering")
            typed_recall = cast(Callable[[str], Awaitable[str]], recall)
            return await typed_recall(str(frame.get("command_id", "")))
        if op in ("ask_respond", "ask_revise", "ask_decline", "ask_dismiss"):
            # THE QUEUED-ASK OP FAMILY. Probed with getattr like every other
            # optional capability, so a reduced handle (an older bridge, a test
            # double) answers the unknown-op error rather than an AttributeError
            # — and the client renders "this session's runtime predates queued
            # asks" from it, which is the truthful claim.
            method = getattr(h, op, None)
            if not callable(method):
                raise ValueError(
                    "this session's runtime predates queued asks; update the runtime "
                    "to answer them"
                )
            # THE SURFACE IS STAMPED HERE, NEVER READ OFF THE FRAME. ``by`` used
            # to be copied verbatim, so anyone holding the record key (a model's
            # own ``bash``, any same-uid process) or a mesh peer with ``prompt``
            # could record ``desktop`` and the guard took it as delete consent.
            # The frame's ``by`` is ignored; see ``asks/surfaces``. F2 adds the
            # app-signature attestation and the minted-here rule
            # (``_ask_answer_stamp``), which logs through ``_stamp_ask_answer``.
            stamped_by = _ask_answer_stamp(
                self, op, frame, authority, ask_id=str(frame.get("ask_id", ""))
            )
            if op in ("ask_respond", "ask_revise"):
                raw = frame.get("answers") or {}
                if not isinstance(raw, dict):
                    raise ValueError(f"{op} needs an answers map")
                answers = {
                    str(key): [str(item) for item in (value or [])] for key, value in raw.items()
                }
                ask_kwargs: dict[str, Any] = {}
                wire_images = frame.get("images")
                if wire_images:
                    # ATTACHMENTS (``ask-attachments-v1``). Decoded HERE, per
                    # question, and REFUSED rather than dropped when anything
                    # fails -- the opposite of a prompt, where ``image_blocks``
                    # drops a bad entry because "a half-decoded paste costs one
                    # image". An answer is TERMINAL (the first ``answered`` event
                    # wins and nothing re-asks), so an image that quietly vanished
                    # would leave the user believing the agent saw a screenshot it
                    # never received, and they could not retry. The ask stays open
                    # on a refusal.
                    ask_kwargs.update(
                        await _answer_attachment_kwargs(op, method, wire_images, answers)
                    )
                # G5: the answer's mesh origin, minted here from the connection
                # and stored as ``answered_by.mesh_origin``; the store folds a
                # revision's stamp into it (design §2 rule 4).
                answer_stamp = authority.mesh_origin()
                if answer_stamp is not None and _accepts_kw(method, "mesh_origin"):
                    ask_kwargs["mesh_origin"] = answer_stamp
                outcome = method(
                    str(frame.get("ask_id", "")),
                    answers,
                    by=stamped_by,
                    **ask_kwargs,
                )
            elif op == "ask_dismiss" and frame.get("reason"):
                # Forwarded only when sent, so an older owner handle whose
                # ``ask_dismiss`` predates ``reason`` is still called as before.
                outcome = method(
                    str(frame.get("ask_id", "")),
                    by=stamped_by,
                    reason=str(frame["reason"]),
                )
            else:
                outcome = method(str(frame.get("ask_id", "")), by=stamped_by)
            # ``method`` came from a getattr probe, so what it returns is not
            # statically known to be awaitable; the same spelling the
            # ``adopt_aside`` arm below uses.
            if not inspect.isawaitable(outcome):
                raise ValueError(f"owner {op} operation must be awaitable")
            if op in ("ask_respond", "ask_revise", "ask_decline"):
                # ADR 0009 R10: the answer's surface rides to the run it opens. A
                # decline is an answer too ("decide yourself"); a dismissal asks
                # the model nothing, so it drives no run and is not noted.
                detail = await _answer_noting_surface(
                    h, str(frame.get("ask_id", "")), authority, outcome
                )
            else:
                detail = await outcome
            # THE STAMPED LABEL RIDES THE ACK (``surface``, ``_ack_frame_parts``),
            # so the caller can report what the runtime actually recorded (the
            # desktop's ``consent_bearing``) instead of inferring it from its own
            # cap. A ``str`` subclass: direct ``_dispatch`` callers still read
            # the sentence.
            return StampedReceipt(
                str(detail),
                stamped_by,
                # Only the phone relay is told more: its person has to know, before
                # walking away, whether this answer will count as their approval.
                (
                    await self._phone_answer_report(
                        str(frame.get("ask_id", "")), stamped_by, authority
                    )
                    if authority.phone_reason
                    else None
                ),
            )
        if op == "bridge_decide":
            # TB-02 P1: the VERIFIED door for a bridge decision. The authority
            # seam above has already admitted this frame (capability proof or a
            # verified operator/device signature for action ``decide`` over the
            # composite ask#question#word target) and minted the one-shot grant
            # the dispatcher consumes; a raw ``ask_respond`` on a bridge ask is
            # refused at the session, so this is the only way one is decided.
            method = getattr(h, "bridge_decide", None)
            if not callable(method):
                raise ValueError("this session's runtime predates verified bridge decisions")
            outcome = method(
                str(frame.get("ask_id", "")),
                str(frame.get("question_id", "")),
                str(frame.get("word", "")),
            )
            if not inspect.isawaitable(outcome):
                raise ValueError("owner bridge_decide operation must be awaitable")
            # ADR 0009 R10: a bridge decision answers the request ask, and the
            # decision's ``ask_response`` opens the next run like any answer.
            return cast(
                "str",
                await _answer_noting_surface(h, str(frame.get("ask_id", "")), authority, outcome),
            )
        if op == "ask_answer":
            # ``question_index`` is the question the phone was DISPLAYING when
            # the user tapped (U8 guard): the handle rejects the answer if the
            # picker has since advanced past it. Optional — an older client that
            # omits it falls back to answering the current question, the
            # pre-guard behaviour.
            raw_index = frame.get("question_index")
            question_index = int(raw_index) if isinstance(raw_index, (int, float)) else None
            answer_kwargs: dict[str, Any] = {"question_index": question_index}
            if _accepts_kw(h.ask_answer, "by"):
                # The legacy mirrored card used to stamp ``mirror`` (a trusted
                # label) for ANY caller. The handle now records what this seam
                # decides; a handle without the keyword is a test double or an
                # owner that never mirrors queued asks.
                mirrored_id = parse_mirror_request_id(str(frame.get("request_id", "")))
                minted_probe = getattr(h, "ask_minted_here", None)
                answer_kwargs["by"] = _stamp_ask_answer(
                    authority,
                    op=op,
                    ask_id=str(frame.get("request_id", "")),
                    mirror=True,
                    # Part C on the mirrored id (``<ask_id>.<qidx>``). Any other
                    # request id is a LIVE picker, which only this process can
                    # have opened, so it is minted here by construction.
                    minted=(
                        mirrored_id is None
                        or (callable(minted_probe) and bool(minted_probe(mirrored_id[0])))
                    ),
                )
            mirror_stamp = authority.mesh_origin()
            if mirror_stamp is not None and _accepts_kw(h.ask_answer, "mesh_origin"):
                answer_kwargs["mesh_origin"] = mirror_stamp
            # ADR 0009 R10: a legacy mirrored id names a QUEUED ask (its answer
            # reaches a later run as an ``ask_response`` row); any other id is a
            # live picker in the run in flight.
            from local_operator.asks import store as _ask_store

            mirrored = _ask_store.parse_mirror_request_id(str(frame.get("request_id", "")))
            return await _answer_noting_surface(
                h,
                mirrored[0] if mirrored else None,
                authority,
                h.ask_answer(frame["request_id"], frame["value"], **answer_kwargs),
            )
        if op == "adopt_aside":
            adopt = getattr(h, "adopt_aside", None)
            if not callable(adopt):
                raise ValueError("this owner cannot adopt an aside")
            result = adopt(list(frame.get("messages") or []))
            if not inspect.isawaitable(result):
                raise ValueError("owner adopt_aside operation must be awaitable")
            return await result
        if op == "peer_message":
            # THE RECEIVE-SIDE HALF OF THE UNENGAGED GATE, and the only one that
            # holds against a sender this build does not control. Resolution
            # refuses such a target and ``deliver_peer_message`` refuses it
            # again, but a sender on an OLDER build reads a pre-field record's
            # missing ``started`` key as True (``SessionRecord.from_json``) and
            # dials anyway — and a peer row written through this op becomes the
            # OPENING row of a conversation whose owner has not typed yet, which
            # is the symptom this gate exists for. Refusing HERE makes the
            # guarantee independent of the sender's build: the dispatch turns
            # the ValueError into an ``error`` frame, ``peer_client`` raises it
            # as a RuntimeError, and both send surfaces render
            # ``could not deliver: ...``.
            #
            # ``self._started`` IS the published bit (``set_record_started``
            # flips both together), so what this refuses is exactly what
            # ``lop sessions`` reports as an unengaged composer window. The
            # import is in-function and INSIDE the refusal branch: this module
            # keeps its import weight off the happy path, and peer_send is only
            # needed to name the refusal. The label follows the ADDRESS — a
            # dial arrives at this runtime's PID, so the pid is what the sender
            # typed (or what ``lop sessions`` showed it), not the session id it
            # never named; both come from ``unengaged_label`` so all four
            # refusal sites share one grammar.
            if not self._started and not self._bridge_card_may_engage(frame):
                from local_operator.mobile.peer_send import (
                    unengaged_label,
                    unengaged_refusal,
                )

                raise ValueError(
                    unengaged_refusal(
                        unengaged_label(pid=self._record.pid, session_id=self._record.session_id)
                    )
                )
            # Cross-session `lop send` delivery. Optional capability — an owner
            # host that predates peer messaging (or a non-interactive exec host
            # that never wired it) answers with a clear error, which the sender
            # surfaces as "this session cannot receive peer messages". Same
            # getattr guard as recall_steer above.
            receive = getattr(h, "receive_peer_message", None)
            if not callable(receive):
                raise ValueError("this session cannot receive peer messages")
            typed_receive = cast(Callable[..., Awaitable[Any]], receive)
            fields = {
                "text": frame["text"],
                "mode": str(frame.get("mode", "mailbox")),
                "wake": bool(frame.get("wake", False)),
                # THE DEVICE COMES FROM THE LINK, not the frame — see
                # ``_stamp_peer_sender`` (PR #3827 A1: mesh ``send`` lands here).
                "sender": _stamp_peer_sender(frame.get("sender"), authority),
            }
            # SENDER-MINTED MESSAGE IDENTITY, probed exactly like ``command_id``
            # above: a handle from before the carriage never receives a keyword
            # it would drop (which would silently lose the receiver's ability to
            # dedupe a re-send), and a frame from an older sender omits the key
            # entirely, leaving this op byte-identical.
            if receives_message_id(h):
                fields["message_id"] = frame.get("message_id")
            # PROVENANCE CARRIAGE (H4e-render): a sender-declared ``custom_type``
            # is VALIDATED against the client-local allowlist before anything
            # is forwarded — an unknown value is a typed refusal, never coerced
            # (a wrong provenance kind on the receiving card is worse than a
            # refused send), and a frame without the key stays byte-identical.
            # The allowlist import is IN-FUNCTION: this module keeps its import
            # weight off the happy path, and the common frame never carries the
            # field at all.
            custom_type = frame.get("custom_type")
            if custom_type == "profile_save_result":
                # This carrier is an INTERNAL hint, not a third peer provenance
                # kind. Only the dedicated verifier may consume it; an old or
                # reduced handle must never fall back to model/peer delivery.
                receipt_id = frame.get("message_id")
                if (
                    frame.get("mode") != "mailbox"
                    or frame.get("wake") is not False
                    or not isinstance(receipt_id, str)
                    or re.fullmatch(r"[A-Za-z0-9_-]{1,160}", receipt_id) is None
                ):
                    raise ValueError("invalid non-waking profile receipt hint")
                notify = getattr(h, "receive_profile_save_result", None)
                if not callable(notify):
                    raise ValueError("this owner cannot verify profile receipt hints")
                return await cast(Callable[[str], Awaitable[str]], notify)(receipt_id)
            if custom_type is not None:
                from local_operator.harness.message_types import (
                    PEER_DELIVERABLE_CUSTOM_TYPES,
                )

                if (
                    not isinstance(custom_type, str)
                    or custom_type not in PEER_DELIVERABLE_CUSTOM_TYPES
                ):
                    raise ValueError(
                        "peer_message carries an unknown custom_type; "
                        "refusing to stamp a provenance kind the receiver "
                        "cannot verify"
                    )
                if receives_custom_type(h):
                    fields["custom_type"] = custom_type
            # BRIDGE LOCATOR (H5 F3): the internal bounded ``bridge_meta`` is
            # validated against the closed key set BEFORE anything forwards
            # it — an unknown/oversized/non-scalar block is a typed refusal,
            # never a coercion — and a frame without the key stays
            # byte-identical, exactly like ``custom_type`` above.
            bridge_meta = frame.get("bridge_meta")
            if bridge_meta is not None:
                from local_operator.harness.message_types import validate_bridge_meta

                try:
                    bridge_meta = validate_bridge_meta(bridge_meta)
                except ValueError as failure:
                    raise ValueError(
                        f"peer_message carries an invalid bridge_meta: {failure}"
                    ) from failure
                if receives_bridge_meta(h):
                    fields["bridge_meta"] = bridge_meta
            return await typed_receive(**fields)
        if op == "peer_set_model":
            # Another local session switching THIS one's model (design D1). The
            # same two gates as ``peer_message`` directly above, for the same
            # reasons: an unengaged session is refused here because a sender on
            # an older build cannot be trusted to have refused it, and the
            # capability is getattr-probed so a reduced or older handle answers
            # a sentence instead of an AttributeError.
            #
            # A NEW op rather than ``set_model`` on purpose: every older runtime
            # already knows ``set_model`` and would apply it unvalidated and
            # unaudited, while an unknown op fails closed — the sender maps that
            # to "runs an older lop … nothing changed" (D7). The handle owns the
            # validation, the hop to the session's own loop/thread, the read-back
            # and the audit card; nothing here touches the Session.
            if not self._started:
                from local_operator.mobile.peer_send import (
                    MODEL_SWITCH_CAPABILITY,
                    unengaged_label,
                    unengaged_refusal,
                )

                raise ValueError(
                    unengaged_refusal(
                        unengaged_label(pid=self._record.pid, session_id=self._record.session_id),
                        capability=MODEL_SWITCH_CAPABILITY,
                    )
                )
            receive_model = getattr(h, "receive_peer_model", None)
            if not callable(receive_model):
                raise ValueError("this session cannot switch models remotely")
            typed_receive_model = cast(Callable[..., Awaitable[str]], receive_model)
            return await typed_receive_model(
                str(frame["provider"]),
                str(frame["model_id"]),
                sender=frame.get("sender") or {},
            )
        if op in ("stop", "stop_if_idle"):
            # PR 3 (the kill switch): the graceful rung of the stop ladder
            # (session/runtime/control.py). The plan is deny parked gates →
            # abort/dispose the session → release the lease → unpublish the
            # record → exit, executed by the host's ``request_stop`` hook
            # (ServingSessionHandle.request_stop owns the ordering); all this
            # dispatch does is trigger it and ack, so the ack reaching the
            # caller means "the stop is underway", not "it finished" — the
            # ladder's timeout decides what a slow exit costs.
            #
            # Optional capability, probed: a host that predates the hook (a
            # reduced test handle, an old TUI bridge) answers with an error,
            # which the ladder treats as a scheduled miss and proceeds to
            # identity-confirmed SIGTERM. Additive on the wire — no
            # PROTOCOL_VERSION bump, for the same reason ``peer_message``
            # needed none: an old runtime's unknown-op error is exactly the
            # answer the ladder is built to continue from.
            request_stop = getattr(h, "request_stop", None)
            if not callable(request_stop):
                raise _StopRefused("old_owner", "this owner cannot stop itself gracefully")
            if op == "stop_if_idle":
                # The tool's narrower authority must be checked AND latched on
                # the owner's loop. A sampled busy flag before an await races a
                # new turn/child delivery and would abort work despite consent
                # covering only a graceful idle stop. Old owners refuse this
                # distinct verb rather than silently ignoring a new flag.
                begin_retire = getattr(h, "begin_retire", None)
                if not callable(begin_retire):
                    raise _StopRefused("old_owner", "this owner cannot guarantee an idle-only stop")
                accepted = await self._handle_call_on_session_loop(
                    lambda: begin_retire("user-stop", "idle-only stop")
                )
                if not accepted:
                    # THE CAUSE, NOT JUST THE FACT. The latch refuses for two
                    # different reasons — work in flight, or a wake due inside
                    # the warm window a runtime keeps to avoid paying it twice —
                    # and they have different next steps for the caller: retry
                    # when idle, versus retry after the wake fires. It records
                    # which one on the handle as it decides, because a second
                    # sample here could see different state (agent review round
                    # 1 D2, UX round 1 U2).
                    raise _StopRefused(
                        _idle_refusal_reason(h),
                        "this owner is busy; no stop was requested",
                    )
            # Tell every attached viewer the disconnect they are about to see
            # is DELIBERATE, before the session goes away. Without this a
            # follower cannot distinguish a stop from owner death and its
            # recovery takes over the session a user just ended — republishing
            # a live record for a cold session (U2-4). Announced BEFORE the
            # hook runs because the hook's own teardown closes these sockets.
            # An old viewer ignores the unknown frame, so this stays additive.
            await self._broadcast({"op": "stopping", "session_id": self._record.session_id})
            # HOPPED: ``request_stop`` mutates the session (``_note_deliberate_stop``,
            # ``_deny_pending_gates``) and then runs the host hook, so it belongs
            # on the session's loop — a kill switch is the worst place to run a
            # mutation from the wrong thread. For a handle that does not publish
            # a loop (the TUI's) the helper runs it inline exactly as before.
            result = await self._handle_call_on_session_loop(request_stop)
            # The host's own line when it gives one (a TUI owner names the
            # session and the reopen command), else the bare progress word.
            return str(result) if isinstance(result, str) and result else "stopping"
        if op == "job_cancel":
            # The post-turn job rail's ONE mechanism (video programme §2.2,
            # contract §4.1): cancel ONE background job by id, landing on the
            # same engine call ``jobs op='cancel'`` makes
            # (``AsyncJobManager.cancel``). Optional capability, getattr-probed
            # like ``job_trajectory``: a reduced handle or an older bridge
            # answers the unknown-op error rather than a silent no-op, so the
            # caller can say the session cannot cancel the job. No
            # ``PROTOCOL_VERSION`` move — additive on the wire.
            cancel_job = getattr(h, "job_cancel", None)
            if not callable(cancel_job):
                raise ValueError("this session cannot cancel background jobs; update the owner")
            job_id = str(frame.get("job_id") or "")
            if not job_id:
                raise ValueError("job_id must be a non-empty string")
            cancel_fields: dict[str, Any] = {}
            if "by" in inspect.signature(cancel_job).parameters:
                # Stop attribution for task rows (docs/SUBAGENT_COMPOSER.md
                # §3.3): the connection's surface is the actor the record and
                # the stop receipt name. Probed, so a reduced handle keeps its
                # one-argument shape.
                cancel_fields["by"] = _operator_actor_for(authority)
            return await cast(Callable[..., Awaitable[Any]], cancel_job)(job_id, **cancel_fields)
        if op in _CHILD_RECEIPT_OPS:
            # THE OPERATOR→SUBAGENT FAMILY (docs/SUBAGENT_COMPOSER.md §3.3).
            # Job-addressed ops on the parent runtime, implemented once in
            # ``SubagentComms`` and reached here by every surface (TUI attach,
            # desktop bridge, phone relay, mesh peer). getattr-probed like
            # ``job_cancel``: an older owner answers ``unknown op`` and each
            # client renders "this runtime predates subagent messaging".
            # Additive — no ``PROTOCOL_VERSION`` move. ``child_status`` is the
            # family's payload op and lives in ``_dispatch_payload``.
            probe = getattr(h, op, None)
            if not callable(probe):
                raise ValueError("this session cannot message subagents; update the owner")
            # ``callable()`` narrows to ``(...) -> object``; every handle method
            # in this family is a coroutine (``ServingSessionHandle``), so the
            # cast states the awaitable shape the arms below rely on.
            method = cast(Callable[..., Awaitable[Any]], probe)
            job_id = str(frame.get("job_id") or "")
            if not job_id:
                raise ValueError("job_id must be a non-empty string")
            if op == "child_recall":
                return await method(job_id, str(frame.get("command_id") or ""))
            if op == "child_pause":
                return _child_ack(
                    await method(
                        job_id,
                        reason=str(frame.get("reason") or ""),
                        by=_operator_actor_for(authority),
                    )
                )
            if op == "child_set_model":
                return _child_ack(
                    await method(
                        job_id,
                        provider=frame.get("provider"),
                        model_id=frame.get("model_id"),
                        effort=frame.get("effort"),
                    )
                )
            # child_input: the connection's facts ride exactly as ``prompt``'s
            # do — ``input_surface`` (ADR 0009), ``owner_typed`` (a remote
            # connection is the user's turn but not the owner typing here),
            # ``mesh_origin`` (the receiver-minted stamp). The bridge taint on
            # the row is the CONNECTION's, never the parent's (§8); see the
            # handle for why a composer connection is always clean.
            parameters = inspect.signature(method).parameters
            fields: dict[str, Any] = {
                "command_id": frame.get("command_id"),
                "images": frame.get("images"),
                "audio": frame.get("audio"),
                "files": frame.get("files"),
                "input_mode": frame.get("input_mode") or None,
                "input_path": frame.get("input_path") or None,
                "delivery": frame.get("delivery") or None,
                "resume": frame.get("resume") is True,
                "model": frame.get("model") or None,
            }
            if authority.locality != "local" and "owner_typed" in parameters:
                fields["owner_typed"] = False
            stamp = authority.mesh_origin()
            if stamp is not None and "mesh_origin" in parameters:
                fields["mesh_origin"] = stamp
            if authority.input_surface and "input_surface" in parameters:
                fields["input_surface"] = authority.input_surface
            if "inline_ui" in parameters and authority.input_surface in {
                "desktop",
                "mobile",
                "tui",
            }:
                fields["inline_ui"] = authority.inline_ui and frame.get("inline_ui") is True
            return _child_ack(await method(job_id, str(frame.get("text") or ""), **fields))
        raise ValueError(f"unknown op: {op!r}")

    async def _dispatch_payload(
        self,
        op: str,
        frame: dict[str, Any],
        locality: ClientLocality = "local",
        consumers: frozenset[str] | None = None,
        audit_capable: bool = False,
        entry_times_capable: bool = False,
        input_capable: bool = False,
        inline_ui_capable: bool = False,
        inline_ui_provider_login_capable: bool = False,
        inline_ui_image_grid_capable: bool = False,
        desktop: bool = False,
        capabilities: frozenset[str] = frozenset(),
        may_loosen: bool | None = None,
        peer_cycle_capable: bool = False,
        actor: str | None = None,
    ) -> Any:
        """Structured-answer ops: the return value becomes the ``result`` data."""
        # Structured-answer ops: the return value becomes the ``result`` data.
        # ``actor`` is the connection's ``operator-<surface>`` token (the one
        # ``job_cancel`` stamps as ``by=``), read off the connection by the reader
        # loop for the same reason ``locality`` is; a routed ``/jobs cancel`` on a
        # task row stamps it as the record's ``ended_by``.
        # ``consumers`` is the calling connection's declared
        # ``slash_consumers`` set (``None`` when the auth frame omitted it),
        # carried here for the same reason ``locality`` is: it is a property of
        # the CONNECTION, not of the frame, and only the handle can act on it.
        # ``audit_capable`` is a third of the same kind — whether this viewer
        # negotiated ``display-history-audit-v1`` — and it decides whether a
        # display page may carry the audit fields at all. ``entry_times_capable`` is
        # its twin for ``display-history-entry-times-v1``: whether a page may carry
        # the ``{entry id: ts}`` join. ``input_capable`` is
        # the fourth: whether this viewer negotiated ``input-mode-v1``, which
        # decides whether the two message-level carriage keys may ride a page.
        h = self._handle
        if op == "fork_snapshot":
            # Fork destinations are resumed from this machine's session store.
            # A foreign viewer must not receive a local id it cannot reach, nor
            # select another parent's path through the authenticated owner.
            # §4.4: the second half of the old reason — "a foreign viewer must
            # not receive a local id it cannot reach" — is no longer true over
            # the mesh: a fork created on this owner is reachable from the
            # viewer through this device's own catalogue, so the id is remote,
            # which is a first-class state now. A caller that cannot resolve
            # the owner (no mesh path, not local) is still refused.
            if locality != "local" and "prompt" not in capabilities:
                raise ValueError("fork requires a terminal on the session's machine")
            if set(frame) - {"op", "req", "message"}:
                raise ValueError("fork_snapshot accepts only a message")
            message = frame.get("message", "")
            if not isinstance(message, str):
                raise ValueError("fork message must be text")
            snapshot = getattr(h, "fork_snapshot", None)
            if not callable(snapshot):
                raise ValueError("this owner cannot fork; update it and retry /fork")
            result = snapshot(message)
            if inspect.isawaitable(result):
                result = await result
            return result
        if op == "slash_result":
            run = getattr(h, "run_slash_authoritative", None)
            if not callable(run):
                raise ValueError("this owner cannot run typed slash results")
            args: list[Any] = [
                str(frame.get("command", "")),
                str(frame.get("args", "")),
                list(frame.get("images") or []),
            ]
            # ``locality`` and ``consumers`` are passed only to handles that
            # accept them. A handle is an injected collaborator — the TUI's,
            # the runtime's, and test doubles all implement this — so widening
            # the call unconditionally would break every implementation that
            # has not been updated. The probe keeps each parameter OPTIONAL in
            # the protocol rather than forcing a lockstep change, which is the
            # same capability-probe stance the ops above take with ``getattr``.
            #
            # ``consumers`` is what lets the handle decide whether the CLIENT
            # will submit an action-carrying receipt's request or whether the
            # runtime must do it. It is the connection's declaration, so it is
            # read here where the connection is known rather than threaded
            # through the frame.
            kwargs: dict[str, Any] = {}
            if _accepts_kw(run, "locality"):
                kwargs["locality"] = locality
            if _accepts_kw(run, "consumers"):
                kwargs["consumers"] = consumers
            if _accepts_kw(run, "may_loosen"):
                # The connection's own property, read where the connection is
                # known — the same reason ``consumers`` is (design round 2 D10,
                # UX round 2 U9).
                kwargs["may_loosen"] = may_loosen
            if _accepts_kw(run, "capabilities"):
                # THE AUTHORITY THE OWNER-SIDE DISPATCH NEEDS TO SEE. Some
                # routed commands have an effect the mesh vocabulary reserves
                # for a capability ``slash`` does not imply — ``/archive``,
                # ``/unarchive`` and ``/delete`` write this owner's archive
                # index and session store, which is ``delete``'s lane
                # (``network.types.OP_CAPABILITY["net_session_lifecycle"]``).
                # Which VERB was typed is only known where the verb is chosen,
                # so the resolved set has to travel with the call; without it a
                # member the lifecycle lane refuses could archive a session here
                # through the slash seam alone (round 1, V2). Same optional-probe
                # stance as the keywords above: a handle that has not been
                # updated is not forced into a lockstep change, and one that
                # cannot accept the set is left at the flat behaviour it had.
                kwargs["capabilities"] = capabilities
            if frame.get("bridge_ack") is True and _accepts_kw(run, "bridge_ack"):
                # Team Bridge capability marker (team-bridge-egress.md: "bridge_ack"), forwarded
                # only
                # when literally ``true``. Absent means "not acknowledged",
                # which refuses a loosening for a latched conversation.
                kwargs["bridge_ack"] = True
            if actor is not None and _accepts_kw(run, "actor"):
                # Stop attribution for ``/jobs cancel`` on a task row: the
                # same ``operator-<surface>`` token ``job_cancel`` stamps, read
                # off the connection because only the connection knows which
                # composer pressed Stop (docs/SUBAGENT_COMPOSER.md §3.4).
                kwargs["actor"] = actor
            # The settings switch's identity, so the owner can publish its
            # outcome as ``settings_result`` (a ``defer_ok`` ack may have
            # answered before it landed). Same optional probe as above.
            kwargs.update(_settings_request_kw(run, frame))

            result = run(*args, **kwargs)
            if inspect.isawaitable(result):
                result = await result
            return result
        if op == "mcp_credentials":
            from local_operator.mcp.credentials import MCPCredentials

            if locality == "remote" and "prompt" not in capabilities:
                # §3.3: a member with `prompt` may do what a member with
                # `prompt` can already do — it has a shell in this session.
                # Without it, the flat refusal stands.
                return {"code": "remote_client", "saved_ids": [], "failed_ids": []}
            try:
                body = MCPCredentials.model_validate(frame.get("body"))
            except Exception:
                # Pydantic diagnostics can include invalid raw values. Never
                # let its exception enter the generic RPC error serializer.
                raise ValueError("Invalid MCP credential fields") from None
            operation = getattr(h, "mcp_credentials_op", None)
            if not callable(operation):
                raise ValueError("Update the backend for secure MCP key entry")
            answer = operation(
                body.model_dump(mode="json")
                | {"values": {key: value.get_secret_value() for key, value in body.values.items()}}
            )
            # Both shapes accepted, exactly as ``credential`` above does it: a
            # handle may implement the verb synchronously (the in-process session
            # does) and a routed runtime asynchronously, and the caller must not
            # care which.
            if inspect.isawaitable(answer):
                answer = await answer
            return answer
        if op == "credential":
            # Validated HERE because the payload path does not run
            # ``validate_control_frame`` the way ``_dispatch`` does (a
            # pre-existing gap for every payload op). Only this op is wired,
            # deliberately: it is the one that carries a secret, and widening
            # the validator over ``slash_result`` is a behaviour change for
            # every routed slash that belongs in its own review.
            from local_operator.mobile.types import validate_control_frame

            validate_control_frame(frame)
            # A DEDICATED op rather than a `slash_result` with the secret in
            # its `args` string. The value must never sit in a general-purpose
            # field that other code paths echo, log, or put in a transcript —
            # `args` is the same field that carries `/goal` text. Here the
            # secret has exactly one named home and one consumer.
            #
            # The store lives on the owner because that is where the agent's
            # bash commands run and read it from the environment; a follower
            # storing it locally would tell the model about a key that no tool
            # on the executing side can use.
            #
            # Optional capability, getattr-probed like `cancel` above: a
            # reduced handle or an older runtime answers the unknown-op error
            # rather than silently accepting a secret it will not store.
            credential = getattr(h, "credential_op", None)
            if not callable(credential):
                raise ValueError("this owner cannot hold session credentials")
            action = str(frame.get("action", ""))
            if action == "store" and locality == "remote" and "prompt" not in capabilities:
                # Same locality rule the `/mcp` grant verbs apply
                # (``mcp/grants.py::REMOTE_GRANT_NOTICE``): a secret pasted on
                # a RELAYED client — a phone, in a future relay topology —
                # would be typed on a device the desktop's environment was
                # never meant to trust, and then injected into every bash
                # command here. Loopback attach clients are ``local`` by
                # construction, so no user today is refused; the gate exists
                # so the relay, when it lands, does not inherit a write it
                # never opted into (review round 1, R4). The read verbs stay
                # open: they return key NAMES only, never a value.
                return {"ok": False, "reason": "remote-client"}
            result = credential(
                action,
                str(frame.get("key", "")),
                str(frame.get("value", "")),
            )
            if inspect.isawaitable(result):
                result = await result
            return result
        if op == "variables":
            # Validated HERE for the same reason ``credential`` is: the payload
            # path does not run ``validate_control_frame``, and this op both
            # writes into a live namespace and reads values back out of it. The
            # frame carries no session identity — the owner answers for the
            # session it IS (``ServingSessionHandle.variables_op``), so a viewer
            # cannot reach another conversation's code memory by naming it.
            from local_operator.mobile.types import validate_control_frame

            validate_control_frame(frame)
            # Optional capability, getattr-probed like ``credential``: a reduced
            # handle (a test host, a TUI-owned handle) cannot answer it. The
            # refusal is worded as the unknown-op error the transport already
            # raises for an op an older runtime does not list at all, because
            # that is the same fact seen from the viewer's side — and the viewer
            # classifies ``unsupported`` on exactly that string. A descriptive
            # sentence of its own would reach the panel as a 503 instead of its
            # "update the backend" state.
            variables = getattr(h, "variables_op", None)
            if not callable(variables):
                raise ValueError("unknown op: 'variables'")
            result = variables(
                str(frame.get("action", "")),
                str(frame.get("key", "")),
                str(frame.get("value", "")),
                str(frame.get("type", "")),
            )
            if inspect.isawaitable(result):
                result = await result
            return result
        if op == "register_secret_redaction":
            # The viewer→runtime half of §6: the viewer's registration answered
            # the broker's notice because this runtime registered nothing (it
            # booted before a store existed at its config root, §13), and the
            # value has to land in THIS process's VariableStore — the one the
            # bash and eval redactors read. Validated for the same reason
            # ``credential`` is: the payload path skips the control-frame
            # validator, and this op carries a secret's value.
            from local_operator.mobile.types import validate_control_frame

            validate_control_frame(frame)
            # getattr-probed like every optional capability: a reduced or older
            # handle answers the unknown-op error rather than silently accepting
            # a value it will not scrub. The handler only writes the value into
            # the redaction set — never a credential, never an announcement,
            # never a log line, never the event stream.
            register = getattr(h, "register_secret_redaction", None)
            if not callable(register):
                raise ValueError("this owner cannot register a redaction")
            # HOPPED. This body WRITES the session's redaction set — the one the
            # bash and eval redactors read — so it belongs on the loop that owns
            # it, like every other mutating handle call. The helper resolves an
            # awaitable result too, so a handle whose registration is an
            # ``async def`` still works.
            await self._handle_call_on_session_loop(register, str(frame.get("value", "")))
            return True
        if op == "cancel_subagents":
            cancel = getattr(h, "cancel_subagents_count", None)
            if not callable(cancel):
                raise ValueError("this owner cannot cancel subagents")
            # HOPPED, and this one is not a tidiness call: the body runs
            # ``Session.cancel_subagents``, which creates the cancellation task
            # with ``asyncio.ensure_future`` and aborts a loop-bound
            # ``AsyncJobManager`` signal. On the runtime's thread that is a task
            # created on the wrong loop and a foreign-thread ``Event.set()``,
            # and the manager's ``RuntimeError: got Future … attached to a
            # different loop`` is SWALLOWED by its own
            # ``logger.warning("job %s task raised on cancel")`` while this op
            # still acks success — the cancel's execution left parked on the
            # wrong loop with its failure swallowed, and the caller shown a
            # count. NOT "cancels nothing": the instrument that found this
            # watched the child's ``CancelledError`` land and the job row settle
            # in BOTH arms, so the claim that survives is the plane and the
            # swallowed failure (review round 2, QA Q3 / design D-8). The
            # stronger reading needs a child parked on the manager's abort
            # signal rather than on a sleep, which no rig here built. This is
            # the operator's second-Esc path.
            result = await self._handle_call_on_session_loop(cancel)
            return result if isinstance(result, int) else 0
        if op == "record_shell":
            from local_operator.harness.types import ToolResult

            record = getattr(h, "record_shell", None)
            command = frame.get("command")
            if not callable(record) or not isinstance(command, str) or not command.strip():
                raise ValueError("invalid shell receipt")
            result = ToolResult.model_validate(frame.get("result"))
            if (
                result.tool_name != "bash"
                or not result.tool_call_id
                or len(result.tool_call_id) > 128
            ):
                raise ValueError("invalid shell receipt identity")
            outcome = record(command, result)
            if inspect.isawaitable(outcome):
                await outcome
            return "accepted"
        if op == "frontend_sync":
            from local_operator.session.frontend_state import (
                FrontendSubscription,
                oversized_frame_report,
                sync_wire_payload,
            )
            from local_operator.session.history_window import (
                strip_audit_fields,
                strip_entry_time_fields,
                strip_input_metadata,
                strip_peer_cycle_fields,
            )

            capture = getattr(h, "subscribe_frontend", None)
            if not callable(capture):
                raise ValueError("canonical history refresh is unavailable")
            options: dict[str, Any] = {"display_window": True}
            if inline_ui_capable and _accepts_keyword(capture, "inline_ui_sidecars"):
                options["inline_ui_sidecars"] = True
            if inline_ui_provider_login_capable and _accepts_keyword(
                capture, "inline_ui_provider_login"
            ):
                options.update(inline_ui_provider_login_opt_in(True))
            if inline_ui_image_grid_capable and _accepts_keyword(capture, "inline_ui_image_grid"):
                options.update(inline_ui_image_grid_opt_in(True))
            outcome = capture(lambda _update: None, **options)
            subscription = cast(
                FrontendSubscription, await outcome if inspect.isawaitable(outcome) else outcome
            )
            try:
                payload = sync_wire_payload(
                    subscription.sync,
                    inline_ui_capable=inline_ui_capable,
                    desktop=desktop,
                    **inline_ui_provider_login_opt_in(inline_ui_provider_login_capable),
                    **inline_ui_image_grid_opt_in(inline_ui_image_grid_capable),
                )
                if not inline_ui_capable:
                    payload = _without_sync_inline_ui(payload)
                payload, original_payload = partition_optional_carrier(payload)
                served_window = _serve_peer_bounded_history(payload, subscription.sync, locality)
                # The THIRD wire route, and the one an old viewer uses most:
                # ``AttachedSession._refresh_display_history`` calls this op on
                # every history refresh, which fires whenever the frontend's
                # ``history_generation`` moves — i.e. as soon as a new owner
                # appends a row. ``audit``/``audit_available`` are ordinary
                # model fields, so they serialize on an UNCOMPACTED page too;
                # missing the strip here is a hard ValidationError on the
                # viewer's nested ``DisplayHistoryWindow`` (``extra='forbid'``)
                # rather than a compaction-only or a racy failure.
                if isinstance(payload.get("display_history"), dict):
                    strip_audit_fields(payload["display_history"], audit_capable=audit_capable)
                    strip_entry_time_fields(
                        payload["display_history"], entry_times_capable=entry_times_capable
                    )
                    strip_peer_cycle_fields(
                        payload["display_history"], peer_cycle_capable=peer_cycle_capable
                    )
                # Both message carriers of a sync payload, same as the pushed
                # frame above: the page's messages and the live_events seed.
                strip_input_metadata(payload, input_capable=input_capable)
                # Keep the existing live subscription. This temporary capture
                # only supplies an atomic cut; it must not multiply observers.
                response = {"op": "result", "req": frame.get("req"), "data": payload}
                original_response = {**response, "data": original_payload}
                if oversized_frame_report(response, _MAX_LINE_BYTES) is not None:
                    window = subscription.sync.display_history
                    if window is not None:
                        # Re-serialized from the model, so it needs the same
                        # strip as the page above rather than inheriting it.
                        payload["display_history"] = strip_audit_fields(
                            window.model_copy(
                                update={
                                    "status": "full_required",
                                    "messages": [],
                                    "durable_seed_ids": [],
                                    "durable_seed_tool_ids": [],
                                    "before_token": None,
                                    "snapshot_token": None,
                                    # The second of the two fallbacks, and the
                                    # same rule as the push frame's above: a
                                    # join over blanked rows is cleared with
                                    # them, never left describing absent ids.
                                    "entry_times": {},
                                    "peer_cycle_display_records": {
                                        "records": [],
                                        "status": "metadata_budget",
                                    },
                                }
                            ).model_dump(mode="json"),
                            audit_capable=audit_capable,
                        )
                        # Re-serialized from the model a second time, so the
                        # entry-time join needs its own strip here too — the
                        # ``model_copy`` above keeps ``entry_times`` (it only
                        # blanks the row lists), and an older viewer would
                        # reject the page it rides.
                        strip_entry_time_fields(
                            payload["display_history"],
                            entry_times_capable=entry_times_capable,
                        )
                        strip_peer_cycle_fields(
                            payload["display_history"], peer_cycle_capable=peer_cycle_capable
                        )
                    if oversized_frame_report(response, _MAX_LINE_BYTES) is not None:
                        raise ValueError("canonical refresh exceeds the transport frame limit")
                elif inline_ui_capable:
                    original_response = (
                        _fit_sync_history_inline_ui(
                            response,
                            served_window,
                            original_frame=original_response,
                            provider_login=inline_ui_provider_login_capable,
                            image_grid=inline_ui_image_grid_capable,
                        )
                        or original_response
                    )
                restored = restore_optional_carrier(
                    response,
                    original_response,
                    provider_login=inline_ui_provider_login_capable,
                    image_grid=inline_ui_image_grid_capable,
                    fits=lambda candidate: (
                        oversized_frame_report(candidate, _MAX_LINE_BYTES) is None
                    ),
                )
                return restored["data"]
            finally:
                subscription.unsubscribe()
        if op == "history_page":
            fetch = getattr(h, "history_page", None)
            before = frame.get("before")
            anchor = frame.get("anchor", "")
            if not callable(fetch) or not isinstance(before, str) or not isinstance(anchor, str):
                raise ValueError("invalid history page request")
            if len(before) > 4096 or len(anchor) > 512:
                raise ValueError("invalid history page request")
            options = {}
            if locality != "local" and _accepts_keyword(fetch, "bound_oversized"):
                # A NON-LOCAL VIEWER cannot perform the local replay a
                # ``full_required`` page asks for, so an oversized older group
                # rides bounded and marked instead (see
                # ``_serve_peer_bounded_history``).
                options["bound_oversized"] = True
            if inline_ui_capable and _accepts_keyword(fetch, "inline_ui_sidecars"):
                options["inline_ui_sidecars"] = True
            if inline_ui_provider_login_capable and _accepts_keyword(
                fetch, "inline_ui_provider_login"
            ):
                options.update(inline_ui_provider_login_opt_in(True))
            if inline_ui_image_grid_capable and _accepts_keyword(fetch, "inline_ui_image_grid"):
                options.update(inline_ui_image_grid_opt_in(True))
            result = fetch(before, anchor, **options)
            payload = await result if inspect.isawaitable(result) else result
            # Same contract as the sync frame: a viewer that did not negotiate
            # the audit capability must not be handed fields its page model
            # forbids.
            if isinstance(payload, dict):
                payload, original_payload = partition_optional_carrier(payload)
                payload = strip_durable_inline_ui_nulls(payload)
                from local_operator.session.history_window import (
                    strip_audit_fields,
                    strip_entry_time_fields,
                    strip_input_metadata,
                    strip_peer_cycle_fields,
                )

                if not inline_ui_capable:
                    payload.pop("inline_ui", None)
                strip_audit_fields(payload, audit_capable=audit_capable)
                strip_entry_time_fields(payload, entry_times_capable=entry_times_capable)
                strip_peer_cycle_fields(payload, peer_cycle_capable=peer_cycle_capable)
                strip_input_metadata(payload, input_capable=input_capable)
                payload = strip_durable_inline_ui_nulls(
                    restore_optional_carrier(
                        payload,
                        original_payload,
                        provider_login=inline_ui_provider_login_capable,
                        image_grid=inline_ui_image_grid_capable,
                        fits=lambda candidate: (
                            _frame_line_bytes(
                                {"op": "result", "req": frame.get("req"), "data": candidate}
                            )
                            <= _MAX_LINE_BYTES
                        ),
                    )
                )
            return payload
        if op == "job_trajectory":
            # The other half of the frame-size fix: the attach snapshot omits
            # trajectories, so a viewer opening a child page pulls that one
            # job's window here, in pages. Optional capability — an older
            # runtime answers unknown-op and the viewer degrades to "trajectory
            # unavailable" rather than rendering the child as empty.
            fetch = getattr(h, "job_trajectory", None)
            if not callable(fetch):
                raise ValueError("this owner cannot serve job trajectories")
            job_id = str(frame.get("job_id") or "")
            if not job_id:
                raise ValueError("job_id must be a non-empty string")
            offset = max(0, int(frame.get("offset") or 0))
            requested = int(frame.get("limit") or _TRAJECTORY_PAGE_MAX)
            limit = max(1, min(requested, _TRAJECTORY_PAGE_MAX))
            result = fetch(job_id, offset, limit)
            if inspect.isawaitable(result):
                result = await result
            return result
        if op == "child_status":
            # The subagent composer's snapshot (docs/SUBAGENT_COMPOSER.md §3.5),
            # probed like ``job_trajectory`` so an older owner answers unknown-op.
            status: Any = getattr(h, "child_status", None)
            if not callable(status):
                raise ValueError("this session cannot message subagents; update the owner")
            job_id = str(frame.get("job_id") or "")
            if not job_id:
                raise ValueError("job_id must be a non-empty string")
            result = status(job_id)
            if inspect.isawaitable(result):
                result = await result
            return result
        raise ValueError(f"unknown op: {op!r}")

    # -- v5 frontend state relay ----------------------------------------------

    def _relay_frontend_to(self, conn: _ClientConn, data: dict[str, Any], token: int) -> None:
        loop = self._loop
        if loop is None or self._closed.is_set():
            return
        try:
            loop.call_soon_threadsafe(self._relay_frontend_to_on_loop, conn, data, token)
        except RuntimeError:
            pass

    def _relay_frontend_to_on_loop(
        self, conn: _ClientConn, data: dict[str, Any], token: int
    ) -> None:
        # Producer validation is only an optimization: retirement can occur
        # after call_soon_threadsafe queued this delivery. Keep its CAPTURED
        # generation, never stamp the current one onto an abandoned edge.
        # This complements clearing pending at handoff: neither alone retires
        # both the already scheduled and the already buffered old updates.
        if conn.bind_token != token or id(conn.writer) not in self._clients:
            return
        from local_operator.session.frontend_state import filter_update_trajectories

        # Per-connection, and applied on THIS loop rather than at the producer:
        # one canonical update fans out to every client, each of which has its
        # own open child page (or none).
        data = filter_update_trajectories(
            data, conn.watched_jobs.__contains__, line_limit_bytes=_MAX_LINE_BYTES
        )
        self._enqueue_after_sync(conn, {"op": "frontend_update", "data": data})

    def _enqueue_after_sync(self, conn: _ClientConn, frame: dict[str, Any]) -> None:
        if conn.frontend_ready:
            self._enqueue_client_frame(conn, frame)
        elif conn.frontend_pending and conn.frontend_pending[-1].try_append(frame):
            return
        elif len(conn.frontend_pending) >= _EVENT_QUEUE_MAX:
            # A join that cannot install its boundary before this many
            # edges is already stale. Reconnect for a fresh snapshot rather
            # than retain an unbounded suffix.
            self._drop_client(conn, reason="frontend pending overflow before ready")
        else:
            conn.frontend_pending.append(_PendingFrame(frame))

    def _enqueue_client_frame(
        self, conn: _ClientConn, frame: dict[str, Any], *, drop_on_overflow: bool = True
    ) -> bool:
        """Queue one state/event frame on the connection's sole ordered FIFO."""
        # Queue one state/event frame on the connection's sole ordered FIFO.
        # ORDERING IS THE POINT of routing a frame through here rather than
        # writing it directly: this FIFO feeds one drain task, the connection's
        # single writer, so two frames enqueued in order are written in order no
        # matter how the scheduler interleaves the producers. ``_send_to`` has no
        # such property — it serialises on ``send_lock``, but it cannot order
        # itself against frames still QUEUED — which is why the ``complete_aside``
        # receipt, whose chunks arrive through this FIFO, is enqueued here rather
        # than written (see the ack branch in ``_on_request``).
        # Returns whether the frame is now accounted for. ``True``: it is on the
        # FIFO — or the overflow drop removed the connection, which takes the
        # frame with it, so the caller must NOT write it anywhere else either
        # way. ``False`` is reachable only with ``drop_on_overflow=False`` and
        # means the FIFO stayed full even after a lossless fold: the frame was
        # NOT queued. The aside receipt must then be sent another way; a daemon
        # sidecar can be skipped without disrupting its ordinary projections.
        # THE chokepoint for both relay frame types: ``frontend_update`` and
        # ``event`` both arrive here, so guarding once covers both and no
        # future relay caller can bypass it by forgetting to check. (The
        # ``frontend_sync`` frame does not come through here — it is written
        # directly at connect time and carries its own report.)
        # THE MESSAGE-CARRIAGE STRIP SITS HERE for the same reason the guard
        # does: a viewer that did not negotiate ``input-mode-v1`` must not
        # receive ``input_mode``/``input_path`` on any relayed message, and
        # both relay types carry message dumps (an event directly, a frontend
        # update inside ``changes["live_events"]``). Copy-on-write, because
        # the frame is shared across recipients — see
        # ``_strip_input_from_relay_frame``.
        if not conn.input_metadata:
            frame = _strip_input_from_relay_frame(frame)
        if not conn.inline_ui:
            data = frame.get("data")
            if isinstance(data, dict):
                op = frame.get("op")
                if op == "event":
                    clean_data = without_inline_ui(data)
                    if clean_data is not data:
                        frame = {**frame, "data": clean_data}
                elif op == "frontend_update" and isinstance(changes := data.get("changes"), dict):
                    clean_changes = without_live_inline_ui(changes)
                    if clean_changes is not changes:
                        frame = {**frame, "data": {**data, "changes": clean_changes}}
        # The base fit runs before any optional provider is reconsidered. The
        # complete-candidate check spends only room left after that base fit.
        frame = fit_optional_carrier(
            frame,
            provider_login=_provider_login_capable(conn),
            image_grid=_image_grid_capable(conn),
            fit_base=lambda base: fit_frame_for_wire(base, _MAX_LINE_BYTES),
            fits=lambda candidate: _frame_line_bytes(candidate) <= _MAX_LINE_BYTES,
        )
        try:
            conn.event_queue.put_nowait(frame)
        except asyncio.QueueFull:
            # A full FIFO is not always a slow CLIENT: a provider can hand the
            # session a whole turn of token deltas in one loop tick, which
            # overflows any bound before the drain writes a byte. Those frames
            # are losslessly coalescible (each ``message_update`` carries the
            # full accumulated message and its append-only ``delta``), so
            # compact first and drop only a client that stays full — the
            # genuinely slow reader the bound exists for.
            compacted = self._compact_event_queue(conn)
            if compacted:
                try:
                    conn.event_queue.put_nowait(frame)
                    compacted = True
                except asyncio.QueueFull:
                    compacted = False
            if not compacted:
                if not drop_on_overflow:
                    return False
                self._drop_client(conn, reason=f"event queue overflow ({_EVENT_QUEUE_MAX} frames)")
                return True
        if conn.event_writer_task is None:
            task = asyncio.create_task(self._drain_event_queue(conn))
            conn.event_writer_task = task
            self._event_sends.add(task)
            task.add_done_callback(self._event_sends.discard)
        return True

    # -- v4 event relay --------------------------------------------------------

    def _relay_event(self, data: dict[str, Any]) -> None:
        """Thread-safe relay entry: events fire on the HOST's thread (the
        Textual loop for a TUI owner), and everything relay-ordered must run
        on the runtime loop. ``call_soon_threadsafe`` from one producer
        thread preserves emission order, which is the whole relay contract."""
        loop = self._loop
        if loop is None or self._closed.is_set():
            return
        try:
            loop.call_soon_threadsafe(self._relay_on_loop, data)
        except RuntimeError:  # loop closing
            pass

    def _aside_delta_sink(self, conn: _ClientConn, req: Any) -> Callable[[str], None]:
        """The per-request sink ``complete_aside`` streams its chunks through."""
        # The per-request sink ``complete_aside`` streams its chunks through.
        # TWO FACTS ARE LOAD-BEARING, and they are the ones ``_relay_event``
        # documents one method up:
        # * the frame goes to the CONNECTION THAT ASKED, NEVER to the fan-out.
        # An aside is a private question ("explain this model"); its text is not
        # the session's event stream, so ``_clients`` is not consulted and a
        # second viewer of the same conversation sees nothing of it HERE. That
        # claim is scoped to this hop on purpose: the next one — a host
        # forwarding to its renderers — is a fan-out of its own, and it is
        # addressed for the same reason
        # (``DesktopSessionBridge.publish_to_subscription``); a reader who takes
        # this paragraph as a statement about the whole path would be reading it
        # one hop too far.
        # * the callback fires on the SESSION's loop, not this one:
        # ``ServingSessionHandle.complete_aside`` is marshalled there whole, so
        # the ``on_delta`` calls inside ``Session.complete_aside`` run on that
        # thread. The one write below hops back with ``call_soon_threadsafe``
        # (a direct ``conn.event_queue.put_nowait`` from here would be a
        # cross-thread mutation of an ``asyncio.Queue``). The hop preserves
        # emission order AMONG chunks — single producer — but its EXECUTION can
        # lag the op's completion: on 3.13 the completion wakeup can pass
        # callbacks appended earlier from this thread, so the receipt cannot
        # infer "my chunks are queued" from having returned. That inference is
        # the counted flush instead: each send increments here, the enqueue
        # callback releases it, and ``_await_aside_flush`` waits for zero.
        # The frame is built fresh per chunk rather than mutated in place because
        # ``_enqueue_client_frame`` runs the wire size fit over it, and a shared
        # nested ``data`` dict is exactly the aliasing a future fit pass could
        # rewrite under a frame already queued.

        def send(delta: str) -> None:
            loop = self._loop
            if loop is None or self._closed.is_set():
                return
            frame: dict[str, Any] = {
                "op": "aside_delta",
                "req": req,
                "data": {"delta": delta},
            }
            # COUNTED BEFORE SCHEDULING: the op cannot return before its last
            # ``on_delta`` has called this, so when the receipt's flush looks
            # at the counter every chunk this request will send is already in
            # it. The reverse order would leave a window where the count
            # reached zero between a chunk's scheduling and its increment.
            with conn.aside_flush_lock:
                conn.pending_aside_deltas[req] = conn.pending_aside_deltas.get(req, 0) + 1
            try:
                loop.call_soon_threadsafe(self._aside_delta_enqueued, conn, req, frame)
            except RuntimeError:  # loop closing
                # Nothing will run the release; drop the count so a waiter
                # cannot park on a frame that will never be queued. No waker
                # either: a closing loop is the one place the waiter cannot
                # safely be woken from this thread.
                self._aside_delta_count_release(conn, req)

        return send

    def _aside_delta_count_release(self, conn: _ClientConn, req: Any) -> asyncio.Event | None:
        """Drop one in-flight delta count for ``req``; return the waker at zero.

        Returned rather than set here because the CALLER knows its thread: the
        enqueue callback runs on this loop and may set the event, while the
        sink's loop-closing fallback runs on the session thread and must not
        touch a loop primitive.
        """
        with conn.aside_flush_lock:
            remaining = conn.pending_aside_deltas.get(req, 0) - 1
            if remaining > 0:
                conn.pending_aside_deltas[req] = remaining
                return None
            conn.pending_aside_deltas.pop(req, None)
            return conn.aside_flushed.get(req)

    def _aside_delta_enqueued(self, conn: _ClientConn, req: Any, frame: dict[str, Any]) -> None:
        """The counted half of the sink hop: enqueue the chunk, then release.

        ENQUEUE FIRST so a receipt unblocked by the release always finds the
        chunk ahead of it in the FIFO; release in a ``finally`` so a refusal
        (which can only have dropped the client) cannot park the waiter.
        """
        try:
            self._enqueue_client_frame(conn, frame)
        finally:
            event = self._aside_delta_count_release(conn, req)
            if event is not None:
                event.set()

    async def _await_aside_flush(self, conn: _ClientConn, req: Any) -> None:
        """Block the receipt until every counted chunk of ``req`` is in the FIFO."""
        # Block the receipt until every counted chunk of ``req`` is in the FIFO.
        # THE COUNTER IS THE TRUTH; the waker is only a waker, and it is
        # registered BEFORE the re-check, so a release landing between check and
        # wait cannot be missed. Both sides of that race run on this loop — the
        # sink's increments all happen before the op returns, while this wait
        # starts after — and the double-check holds the same lock the release
        # does, so no interleaving of the two can lose a wakeup. The wait itself
        # is bounded by work already scheduled on this loop (non-blocking
        # enqueues), never by the network.
        with conn.aside_flush_lock:
            if not conn.pending_aside_deltas.get(req):
                return
            event = conn.aside_flushed.get(req)
            if event is None:
                event = asyncio.Event()
                conn.aside_flushed[req] = event
            if not conn.pending_aside_deltas.get(req):
                conn.aside_flushed.pop(req, None)
                return
        await event.wait()
        conn.aside_flushed.pop(req, None)

    def _has_order_viewers(self) -> bool:
        """Whether any connection receives journal-order events.

        The recipient rule of :meth:`_relay_on_loop`, minus the per-moment
        readiness: a viewer still joining counts. Asked from the session's loop,
        so the table is snapshotted like every other cross-loop read of it.
        """
        return any(
            conn.kind == "attach" and conn.wants_events and conn.journal_order
            for conn in list(self._clients.values())
        )

    def _relay_on_loop(self, data: dict[str, Any]) -> None:
        """Fan one serialized AgentEvent out to event-subscribed attach clients."""
        # Fan one serialized AgentEvent out to event-subscribed attach clients.
        # Folding into the live-turn tracker and snapshotting the recipient set
        # happen SYNCHRONOUSLY here — that, plus the seed block in
        # ``_on_connection``, is what makes a mid-turn join gapless (see the
        # comment there). Each connection owns one bounded FIFO writer: a slow
        # follower cannot delay healthy peers or accumulate tasks indefinitely,
        # while a healthy follower receives every frame in emission order.
        # A daemon can opt in to the validated sidecar alone; it never receives
        # raw events and its existing projection stream is unchanged.
        if self._closed.is_set():
            return
        # A muted connection (``EVENT_MUTE_CAPABILITY``) is filtered PER EVENT,
        # not dropped from the recipient snapshot: its interest is the delta
        # grade only, and turn boundaries, gates, notices and so on must keep
        # flowing or a parked viewer's state would silently rot while muted.
        event_type = str(data.get("type") or "")
        # Snapshotted for the same reason as ``_visible_attach_surfaces``: this
        # runs on the runtime's loop today, but the iteration is over a dict the
        # session's loop can mutate (see that method), and one line is cheaper
        # than the reasoning that would have to hold forever.
        # Supplements reach ONLY a viewer that negotiated ``supplements-v1`` (memo §2.7): the
        # owner advertised the capability AND the viewer declared it on its auth frame. The
        # filter is here, on the fan-out, and not on the emitter, because the gate is a fact
        # about the VIEWER; a runtime with no negotiated viewer still journals every row,
        # which is the half that must never depend on who is watching.
        supplement_event = event_type == "supplement_progress"
        clients = list(self._clients.values())
        if isinstance(sidecar := data.get("inline_ui"), dict):
            for conn in clients:
                if conn.kind == "daemon" and conn.inline_ui and conn.events_ready:
                    self._enqueue_inline_ui(conn, sidecar["messages"])
        recipients = [
            conn
            for conn in clients
            if conn.kind == "attach"
            and conn.wants_events
            and (
                conn.events_ready
                or (
                    isinstance(data, LiveEventPayload)
                    and conn.surface == "desktop"
                    and conn.wants_frontend
                )
            )
            and not (conn.events_muted and event_type in EVENT_MUTE_DROP_TYPES)
            and not (supplement_event and not conn.supplements)
            and not (event_type == JOURNAL_ORDER_EVENT and not conn.journal_order)
        ]
        if not recipients:
            return
        frame = {"op": "event", "data": data}
        for conn in recipients:
            # Raw events and canonical deltas share this FIFO. Their producer
            # callbacks are scheduled in session order, so a follower cannot
            # observe transcript animation ahead of the state edge that caused it.
            if (
                isinstance(data, LiveEventPayload)
                and conn.surface == "desktop"
                and conn.wants_frontend
            ):
                # A callback can land even after the send for a token already
                # inside the captured prefix. Compare position, never text.
                if data.ordinal > conn.live_cut:
                    self._enqueue_after_sync(conn, frame)
            else:
                self._enqueue_client_frame(conn, frame)

    def _compact_event_queue(self, conn: _ClientConn) -> bool:
        """Fold the delta-grade and compose frame families in place."""
        # Fold the delta-grade and compose frame families in place.
        # Merges runs of same-stream ``message_update``, ``reasoning_delta`` and
        # ``aside_delta`` frames, and keeps only the NEWEST ``tool_call_compose``
        # per ``tool_call_id``. Which frames belong to one stream is
        # :func:`mergeable_frame_key`'s rule (it delegates to
        # :func:`mergeable_delta_key` for the event families), and it is the only
        # family-specific thing here apart from the head it rebuilds: the size
        # accounting below is delta-sized and therefore family-agnostic.
        # ``aside_delta`` IS A THIRD DELTA FAMILY AND THE SAME ARITHMETIC COVERS
        # IT. One ``complete_aside`` streams a fragment per token, all but the last
        # of which are pure progress — the aside's authoritative text is the POST
        # receipt — so an unmergeable aside run is the reasoning family's failure
        # mode again, on the surface whose slow reader is the phone: with
        # ``_EVENT_QUEUE_MAX`` at 64 a stalled quick-ask takes
        # ``event queue overflow`` instead of being compacted. The fold itself
        # needs no special case for it: the same ``delta`` is concatenated, in
        # arrival order, and only frames from the SAME request fold together (the
        # request id is the stream — see :func:`mergeable_frame_key`).
        # All three are lossless by construction. For ``message_update`` the later
        # event's ``message`` already contains the earlier one's text, and
        # concatenating ``delta`` preserves the append contract UIs rely on. For
        # ``reasoning_delta`` there is no accumulated payload at all — the frame
        # carries one fragment, a ``message_id`` both frames agree on, and the
        # same concatenation reproduces the two fragments in arrival order; this
        # matters as much as it does for text, because reasoning arrives once per
        # token, and a long-thinking turn is thousands of frames, so without the
        # fold a stalled viewer's FIFO fills with incompressible reasoning frames
        # and is dropped — the same failure the compose fold below was written
        # for. ``aside_delta`` is that case again, one fragment per token of an
        # answer the viewer is watching arrive. For
        # ``tool_call_compose`` the argument is the one ``_fold_live_event``
        # (``frontend_state.py``) already relies on for the reconnect seed: a
        # compose frame is a SNAPSHOT of a call being dictated (``tool_name``,
        # CUMULATIVE ``argument_bytes``, ``intent``), never a delta, so an older
        # frame carries nothing the newer one lacks. Returns whether any room was
        # freed. Runs synchronously on the runtime loop, so the drain task cannot
        # observe a half-compacted queue.
        # WHY THE COMPOSE FOLD EXISTS. Without it these frames are
        # incompressible — each carries a distinct ``tool_call_id`` and a growing
        # ``argument_bytes`` — so a viewer stalled during a tool-argument
        # dictation fills its whole FIFO with frames compaction cannot touch,
        # frees nothing, and is dropped with ``event queue overflow``. That is
        # not hypothetical: at three concurrent calls the measured compose rate
        # is 16.0 frames/s, which overflows ``_EVENT_QUEUE_MAX`` in ~4.0 s —
        # BEFORE ``_TUI_SEND_TIMEOUT_S`` (5.0 s) can be reached, so the timeout
        # raised from 1.0 s specifically to stop dropping stalled TUI viewers was
        # bypassed for exactly the multi-call case it was meant to protect. The
        # dropped viewer re-attaches, its seed re-mounts the composing rows, and
        # nothing ever adopts or retires them: the user sees several tool cards
        # frozen at one identical elapsed time on calls that in fact ran fine.
        # Folding bounds the queue at ONE entry per in-flight call regardless of
        # how long the dictation runs, which closes the class; raising
        # ``_EVENT_QUEUE_MAX`` would only buy a linear factor against an
        # unbounded dictation and re-open the memory question the bound exists
        # for.
        # THE COMPOSE FOLD REPLACES IN PLACE AND NEVER APPENDS. The newer frame
        # takes the retained slot's FIFO position, and the fold is abandoned for
        # a call as soon as any OTHER frame for that same ``tool_call_id`` goes
        # by (``tool_execution_start``/``_update``/``_end``). Both halves are
        # load-bearing: appending would let a compose frame arrive after the
        # start that ends composition, and folding across an intervening start
        # would move a compose frame BACK past it. Either way the viewer adopts
        # out of order and can re-mount a composing row for a call that is
        # already executing — the stranded row this fold exists to prevent.
        # A COMPOSE KEY IS ONLY UNIQUE WITHIN ONE MODEL STEP, so two further
        # guards keep a recycled key from folding across one. The id may be a
        # placeholder (``compose:{index}``) derived from ``tool_states``, which
        # ``harness/loop.py`` scopes to a single ``_model_turn`` — one STEP of a
        # turn, not the whole run — so ``compose:0`` recurs on every tool-calling
        # step. A step boundary (``turn_start``/``turn_end``) clears every slot,
        # and independently a fold is refused when ``argument_bytes`` goes
        # BACKWARDS, which cannot happen within a call and so proves the key was
        # reused. Only clearing on ``agent_start``/``agent_end`` guarded the run
        # boundary while leaving the step boundary — the common one — open
        # (review R1).
        # A MERGE THAT WOULD NOT FIT IS REFUSED, and that check cannot be
        # skipped on the grounds that everything in this queue already passed
        # ``relay_frame_or_degraded``. It did — individually. Merging is the one
        # operation here that makes a frame BIGGER than anything the guard was
        # shown, so it can assemble individually-legal frames into an
        # unreadable one downstream of the only guard: 20 frames of 908,157 B
        # merged to 1,060,157 B and killed a real pump, and at 1 KiB deltas a
        # full 64-frame queue merged to 1,109,802 B — within 20 KB of the frame
        # that killed the operator's socket. The trigger is precisely the burst
        # this method exists to absorb.
        # REFUSED, not degraded, because refusing is lossless: both frames are
        # individually sendable, so keeping them apart costs one queue slot and
        # no content, while degrading would throw away deltas the viewer needs.
        # Refusing can leave nothing compacted, and that is the honest answer —
        # the caller then drops a client it genuinely cannot serve, which is the
        # documented slow-reader path rather than a silently broken socket.
        frames: list[dict[str, Any]] = []
        while True:
            try:
                frames.append(conn.event_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
            conn.event_queue.task_done()
        compacted: list[dict[str, Any]] = []
        # Escaped byte length of the DELTA currently held by ``compacted[-1]``.
        # Tracked incrementally so a merge never re-measures the deltas already
        # folded in; see the size check below for why this is exact.
        merged_delta_bytes: list[int] = []
        # ``tool_call_id`` -> index in ``compacted`` of the compose frame
        # retained for that call. An INDEX, not a list position to append at:
        # the newest snapshot overwrites the slot so the row's FIFO mount point
        # is the call's FIRST compose frame, unchanged. Only the snapshot's
        # contents refresh early, and they refresh an already-mounted row.
        #
        # INDEX-PARALLEL WITH ``merged_delta_bytes``, and a replacement here
        # deliberately does NOT touch that list. Safe only because a compose
        # frame carries no ``delta``: the outgoing and incoming frames both
        # contribute 0, so the two lists stay aligned AND correctly valued. A
        # future fold over any frame family that does carry a delta must update
        # ``merged_delta_bytes[slot]`` too, or the ``message_update`` size
        # accounting below silently under-counts and re-opens the oversize bug
        # that accounting exists to prevent.
        compose_slot: dict[str, int] = {}
        for frame in frames:
            if frame.get("op") == "event":
                event_data = frame.get("data") or {}
                event_type = event_data.get("type")
                call_id = str(event_data.get("tool_call_id") or "")
                if event_type == "tool_call_compose" and call_id:
                    slot = compose_slot.get(call_id)
                    if slot is not None and not _compose_reuses_key(compacted[slot], frame):
                        # REPLACE IN PLACE. The frame already passed
                        # ``relay_frame_or_degraded`` individually at enqueue,
                        # and a replacement is not a concatenation, so unlike
                        # the ``message_update`` merge below this cannot
                        # assemble an oversized frame and needs no size check.
                        compacted[slot] = frame
                        continue
                    compose_slot[call_id] = len(compacted)
                elif call_id:
                    # Any OTHER frame for this call ends its composition. Stop
                    # folding it, so a later compose frame appends after this
                    # one instead of moving back in front of it.
                    compose_slot.pop(call_id, None)
                elif event_type in {"turn_start", "turn_end", "agent_start", "agent_end"}:
                    # STEP boundary, not merely a turn boundary. Placeholder
                    # compose keys are index-derived (``compose:{index}``,
                    # ``harness/loop.py``) off ``tool_states``, which is local
                    # to ``_model_turn`` — and ``_model_turn`` runs once PER
                    # STEP, inside ``run()``'s ``while has_more_tool_calls``
                    # loop. So ``compose:0`` recurs on every tool-calling step,
                    # while ``agent_start``/``agent_end`` bracket the whole run.
                    # Resetting only on those left the COMMON boundary open:
                    # step 2's snapshot folded backwards past step 1's start
                    # and end (review R1). ``turn_start`` is the exact frame
                    # ``_model_turn`` emits after creating ``tool_states``, so
                    # it is the boundary the key's lifetime is defined by.
                    #
                    # The ``elif call_id`` branch above does NOT cover this:
                    # under the placeholder regime the compose frame is keyed
                    # ``compose:0`` while start/end carry the provider's real
                    # id, so the pop misses and the slot stays live.
                    compose_slot.clear()
            # A frame that must not merge is never compared to its neighbour:
            # :func:`mergeable_frame_key` answers only for the families whose
            # fragments are losslessly concatenable, and the FAMILY is part of
            # the key, so an aside fragment can never fold into a
            # ``message_update`` or ``reasoning_delta`` beside it.
            previous = compacted[-1] if compacted else None
            merge_key = mergeable_frame_key(frame)
            if (
                previous is not None
                and merge_key is not None
                and merge_key == mergeable_frame_key(previous)
            ):
                data = frame.get("data") or {}
                prior = previous.get("data") or {}
                # SIZE THE DELTA, NOT THE WHOLE FRAME. Re-dumping the
                # merged frame re-serializes the unchanged accumulated
                # ``message`` — hundreds of KB — on every merge, which is
                # quadratic in queue depth: one 64-frame compaction
                # serialized 67.4 MB and took 152 ms on the runtime loop.
                # A ``reasoning_delta`` frame has no ``message`` to re-dump,
                # so the same arithmetic is simply cheap there; it is the
                # SAME arithmetic, which is what keeps the reasoning family
                # from needing an accounting of its own.
                # That loop also owns the ``_SEND_TIMEOUT_S`` sends, so the
                # stall pushed a healthy peer's 0.90 s drain past 1.0 s and
                # dropped it — manufacturing the very false disconnect this
                # guard exists to prevent.
                #
                # Exact, not an estimate: JSON escaping is per-character,
                # so the escaped length of ``a + b`` is exactly the escaped
                # length of ``a`` plus that of ``b``. The merged frame is
                # THIS frame carrying its own delta with everything already
                # folded into ``compacted[-1]`` prepended, so its encoded
                # size is this frame's size plus those accumulated escaped
                # bytes. Measuring ``frame`` rather than the merge result
                # is what makes this O(one frame) per merge — and because
                # it is THIS frame's own ``message``, a message that grew
                # between frames is sized correctly rather than estimated
                # from a stale one. Verified equal to a full re-dump on
                # adversarial payloads (quotes, backslashes, control
                # characters, emoji, U+2028) and thousands of random ones.
                prior_delta_bytes = merged_delta_bytes[-1]
                frame_bytes = _frame_size_without_delta(frame) + len(
                    json.dumps(str(data.get("delta", ""))).encode()
                )
                if frame_bytes + prior_delta_bytes <= _MAX_LINE_BYTES:
                    # The new head owns cumulative fields (including inline_ui);
                    # only delta is append-only, so never copy the prior sidecar.
                    merged = dict(data)
                    merged["delta"] = str(prior.get("delta", "")) + str(data.get("delta", ""))
                    compacted[-1] = _merged_frame_head(frame, merged)
                    # ACCUMULATES: the new head carries the prior head's
                    # whole delta plus its own, so the next merge must be
                    # measured against both. Overwriting this with only the
                    # newly-folded delta under-counts every merge after the
                    # second and emitted a 1,048,795-byte frame — over the
                    # cap this method exists to respect.
                    merged_delta_bytes[-1] = prior_delta_bytes + (
                        len(json.dumps(str(data.get("delta", ""))).encode()) - 2
                    )
                    continue
            compacted.append(frame)
            # Seeded with THIS frame's own delta, not zero: the running total
            # is "escaped bytes of the delta ``compacted[-1]`` currently
            # holds", and a later merge prepends all of it. Seeding zero
            # under-counted the first merge of every run. Only the delta is
            # serialized here, never the accumulated message.
            own_delta = (frame.get("data") or {}).get("delta", "")
            merged_delta_bytes.append(len(json.dumps(str(own_delta)).encode()) - 2)
        for frame in compacted:
            conn.event_queue.put_nowait(frame)
        return len(compacted) < len(frames)

    def _enqueue_inline_ui(self, conn: _ClientConn, messages: dict[str, Any]) -> None:
        if not isinstance(messages, dict):
            return
        messages = _fit_daemon_inline_ui_messages(conn, messages)
        pending = conn.pending_inline_ui
        for message_id, row in messages.items():
            pending.pop(message_id, None)
            pending[message_id] = row
        # Bound the side state to the daemon's display window plus one row.
        # A catch-up event can touch older rows out of order, so eviction is
        # not proof an old tombstone is irrelevant. In that extreme case reset
        # the receiving overlay cache, then restore the retained latest rows.
        while len(pending) > PROJECTION_TRANSCRIPT_LIMIT + 1:
            pending.pop(next(iter(pending)))
            conn.pending_inline_ui_reset = True
        if conn.event_queue.empty():
            # Only a wake signal, never a wire frame. If the FIFO isn't empty,
            # its existing work already guarantees the writer a wakeup.
            self._enqueue_client_frame(conn, {"op": "inline_ui_tick"})

    async def _flush_inline_ui(self, conn: _ClientConn) -> None:
        pending, conn.pending_inline_ui = conn.pending_inline_ui, {}
        if conn.pending_inline_ui_reset:
            conn.pending_inline_ui_reset = False
            await self._send_to(
                conn,
                {
                    "op": "inline_ui",
                    "data": {"version": 1, "messages": {}, "reset": True},
                },
            )
        # Each admitted row was already bounded to the sidecar budget. Send
        # rows separately rather than building an unbounded combined frame if
        # a busy provider has completed several since the last socket drain.
        for message_id, row in pending.items():
            if id(conn.writer) not in self._clients:
                return
            if message_id in conn.pending_inline_ui:
                continue  # A newer revision arrived during a previous socket await.
            messages = _fit_daemon_inline_ui_messages(conn, {message_id: row})
            await self._send_to(
                conn,
                {
                    "op": "inline_ui",
                    "data": {"version": 1, "messages": messages},
                },
            )

    async def _drain_event_queue(self, conn: _ClientConn) -> None:
        """Drain one follower's raw event FIFO until it is dropped."""
        try:
            while id(conn.writer) in self._clients and not self._closed.is_set():
                frame = await conn.event_queue.get()
                try:
                    if frame.get("op") != "inline_ui_tick":
                        await self._send_to(conn, frame)
                    if conn.pending_inline_ui:
                        await self._flush_inline_ui(conn)
                finally:
                    conn.event_queue.task_done()
                if id(conn.writer) not in self._clients:
                    return
        except asyncio.CancelledError:
            pass
        finally:
            if conn.event_writer_task is asyncio.current_task():
                conn.event_writer_task = None

    # -- pushes ----------------------------------------------------------------

    def _schedule_push(self) -> None:
        """Called by the host on projection change, from ANY thread. Coalesce
        bursts (a streaming assistant row changes 30×/s) into one repaint per
        runtime-loop tick — pushes are snapshots, so intermediate states
        carry no information."""
        if self._loop is None or self._closed.is_set():
            return
        try:
            self._loop.call_soon_threadsafe(self._push_soon)
        except RuntimeError:  # loop closing
            pass

    def _push_soon(self) -> None:
        # A callback may already be queued when close flips the cross-thread
        # event. Recheck here so shutdown cannot create new work behind itself.
        if self._closed.is_set():
            return
        # Only wake courier push once a daemon writer has attached (or a push is
        # already pending): plain local/TUI projection churn with no daemon must
        # never spawn push tasks or touch sockets.
        if self._loc_courier_last_writer is not None or self._loc_courier_pending:
            self._schedule_courier_key_push()
        if self._push_scheduled:
            # Coalesced, never dropped: the in-flight push owes one more.
            self._push_dirty = True
            return
        self._push_scheduled = True
        self._push_task = asyncio.create_task(self._push_later())

    async def _push_later(self) -> None:
        try:
            # One short delay lets the current event batch fold before snapshot.
            await asyncio.sleep(0.05)
            # Cleared at the SNAPSHOT, not at scheduling: a change marked during
            # the delay above is read by the push below, so only one that lands
            # after this point is owed a follow-up.
            self._push_dirty = False
            if not self._closed.is_set():
                await self._push()
        finally:
            self._push_scheduled = False
            if self._push_dirty:
                # ONE follow-up, however many marks arrived; ``_push_soon``
                # re-checks ``_closed``, so shutdown cannot re-arm it.
                self._push_dirty = False
                self._push_soon()

    def _projection_recipients(
        self, *, include_unwatched_daemons: bool = False
    ) -> list[_ClientConn]:
        """Who still wants projection *repaints*."""
        # Who still wants projection *repaints*.
        # A client that declared ``events`` AND ``frontend_state`` is a full-TUI
        # viewer: it consumes ``frontend_sync`` / ``frontend_update`` / ``event``
        # and discards projections (``AttachedSession._dial`` installs
        # ``lambda _projection: None``). Pushing 100–900 KB × ~20 Hz onto that
        # socket is what filled the kernel buffer and tripped ``_SEND_TIMEOUT_S``.
        # The welcome (``_push_to``) still goes to everyone — ``AttachClient.connect``
        # reads it as the identity check. Daemon and legacy v3/v4-only attach
        # clients keep receiving repaints byte-for-byte.
        # Desktop uses the same two flags and the same no-op projection
        # callback (confirmed: ``desktop_sessions.py`` consumes events +
        # frontend_state, nothing keys on ``op == "projection"`` after welcome).
        return [
            conn
            for conn in list(self._clients.values())
            if not (conn.wants_events and conn.wants_frontend)
            and not conn.suppress_projections
            and (
                include_unwatched_daemons
                or not (
                    conn.kind == "daemon"
                    and conn.watch_gated_projections
                    and self.phone_watchers == 0
                )
            )
        ]

    def _status_meta_frame(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Build a tiny (~180 B) badge/status frame for unwatched daemon connections."""
        sink = getattr(self, "_projection_sink", None)
        proj = (
            sink.projection
            if sink is not None
            else getattr(self._handle, "session_projection_seed", None)
        )
        rec = self._record
        streaming = (
            bool(getattr(proj, "streaming", rec.busy)) if proj is not None else bool(rec.busy)
        )
        pending = rec.pending
        title = str(getattr(proj, "conversation_name", rec.conversation_name) or "")
        model_label = str(getattr(proj, "model_label", rec.model_label) or "")
        stop_reason = str(getattr(proj, "stop_reason", "") or "") if proj is not None else ""
        queued_count = int(getattr(proj, "queued_count", 0) or 0) if proj is not None else 0
        jobs_running = int(getattr(rec, "jobs_running", 0) or 0)
        subagents_running = int(getattr(rec, "subagents_running", 0) or 0)
        subagents_queued = int(getattr(rec, "subagents_queued", 0) or 0)
        sig = (
            streaming,
            pending,
            title,
            model_label,
            stop_reason,
            queued_count,
            jobs_running,
            subagents_running,
            subagents_queued,
            # A partial answer leaves pending="ask". Ring the list for the
            # changed index tally without adding anything to the wire frame.
            getattr(proj, "asks_open", None),
        )
        frame = {
            "op": "status_meta",
            "data": {
                "session_id": rec.session_id,
                "streaming": streaming,
                "pending": pending,
                "conversation_name": title,
                "model_label": model_label,
                "stop_reason": stop_reason,
                "queued_count": queued_count,
                "jobs_running": jobs_running,
                "subagents_running": subagents_running,
                "subagents_queued": subagents_queued,
            },
        }
        return sig, frame

    async def _push_unwatched_status_meta(self) -> None:
        gated = [
            conn
            for conn in list(self._clients.values())
            if conn.kind == "daemon" and conn.watch_gated_projections and self.phone_watchers == 0
        ]
        if not gated:
            return
        sig, frame = self._status_meta_frame()
        to_send = [conn for conn in gated if conn.last_status_meta != sig]
        if not to_send:
            return
        for conn in to_send:
            conn.last_status_meta = sig
        await asyncio.gather(*(self._send_to(conn, frame) for conn in to_send))

    def _schedule_switch_refresh(self) -> None:
        """Reconcile after a reply without keeping the mutation's chain alive.

        The switch has committed and replied; roster reconciliation and legacy
        projection serialization are maintenance, not part of its ordering
        fence. A dirty bit preserves a subsequent switch's refresh even when
        the first pass is parked. Shutdown cancels and joins this owned task.
        """
        self._switch_refresh_dirty = True
        if self._switch_refresh_task is None or self._switch_refresh_task.done():
            self._switch_refresh_task = asyncio.create_task(self._refresh_switches())

    async def _refresh_switches(self) -> None:
        try:
            while self._switch_refresh_dirty:
                self._switch_refresh_dirty = False
                await self._handle.refresh()
                await self._push()
        except Exception:
            # A maintenance failure cannot retract an already delivered reply.
            # Consume it here rather than leaving an unobserved task exception.
            logger.warning("session runtime: post-switch refresh failed", exc_info=True)

    async def _push(self, *, force_unwatched: bool = False) -> None:
        """Broadcast projection repaints, preserving daemon bytes exactly."""
        # Broadcast projection repaints, preserving daemon bytes exactly.
        # Full-TUI attach clients are skipped (see ``_projection_recipients``).
        # Phone daemon frames stay byte-identical. ``force_unwatched=True`` is
        # reserved for explicit ``op == "snapshot"`` requests and explicit
        # daemon-initiated RPCs so an unwatched watch-gated daemon still receives
        # its requested projection while unsolicited background repaints stay
        # suppressed.
        # FIRST, ahead of the no-recipients return: a detached owner has nobody
        # to repaint, but `lop sessions` still reads its record.
        self._republish_identity()
        # Keep the default call zero-arg so callers/tests overriding
        # ``_projection_recipients`` with ``lambda: [...]`` remain compatible.
        recipients = (
            self._projection_recipients(include_unwatched_daemons=True)
            if force_unwatched
            else self._projection_recipients()
        )
        if not recipients:
            # Detached owners, full-TUI-only viewers, and unwatched watch-gated
            # daemons have nobody consuming full repaints. Emit a tiny status
            # metadata frame only when turn/gate/title/job badges moved so list
            # views and push counts stay live without cap_projection_frame.
            # Keep ``_frame_cap_warned`` latched while unwatched so re-watching
            # a still-degraded session does not spam duplicate warnings; it
            # resets only in ``_projection_payload`` once ``not degraded``.
            if not force_unwatched:
                await self._push_unwatched_status_meta()
            return
        # BUILD AND CAP THE FRAME OFF THE EVENT LOOP. ``_projection_payload``
        # runs ``cap_projection_frame``, which serialises a payload that can sit
        # near the 1 MB wire cap; on the loop that is measured to park the whole
        # runtime — 13 of 50 runtime-stall dumps in one 24 h window hold the loop
        # thread in ``json.dumps -> _frame_bytes -> cap_projection_frame``, and
        # one of those fired the 300 s stall bound and killed the runtime. The
        # build is a pure function of the projection the fold publishes, so it
        # belongs in a worker: ``_push`` is a coalesced repaint, never a
        # request/response, so nothing waits on it within a turn.
        #
        # ONLY THE BUILD MOVES. ``_send_to`` stays on the loop and says why
        # itself (the writer and its lock are loop-owned objects), and the
        # per-connection frames are derived from ``ordinary`` on the loop after
        # the hop returns, so the wire bytes are unchanged.
        revision = self._switch_revision
        # A forced repaint supersedes the gated daemon's previous status. Sample
        # before the worker hop: a later mutation may already need another push.
        gated = (
            [c for c in recipients if c.kind == "daemon" and c.watch_gated_projections]
            if force_unwatched
            else []
        )
        baseline = self._status_meta_frame()[0] if gated else None
        ordinary = await asyncio.to_thread(self._projection_payload)
        if revision != self._switch_revision:
            # A worker may finish an old model's frame after the next switch
            # commits. Never publish that stale selection over its newer event.
            self._push_soon()
            return
        if baseline is not None:
            # If the queue moved during serialization, do not suppress either
            # edge on the strength of a count we did not actually send.
            if baseline[-1] != ordinary["data"].get("asks_open"):
                baseline = None
            for conn in gated:
                conn.last_status_meta = baseline
        await asyncio.gather(
            *(self._send_to(conn, self._projection_frame(conn, ordinary)) for conn in recipients)
        )
        if not force_unwatched:
            await self._push_unwatched_status_meta()

    def _projection_payload(self) -> dict[str, Any]:
        """The broadcast frame, capped to the soft size limit."""
        # The broadcast frame, capped to the soft size limit.
        # The daemon's control reader drops any line past 1 MB, so an oversized
        # projection is a silently lost repaint — and a flood of them starves
        # the daemon loop for every other session. ``cap_projection_frame``
        # degrades optional payload tiers (subagent text previews, transcript
        # expand details, then the transcript tail) until the frame fits, so a
        # busy deep-roster session degrades gracefully instead of wedging the
        # whole relay. The projection itself is never mutated.
        from local_operator.mobile.projection import cap_projection_frame

        # RE-DATE BEFORE SERIALIZING, through the fold the EVENTS REACH. The
        # band's age is a reading taken when the phase last moved, and this frame
        # is the moment it becomes an answer to "how long has this been going" —
        # for whoever is attached now, including a phone that just attached
        # mid-phase.
        #
        # It must be the HANDLE's fold, not ``self._projection_sink``: that sink
        # is the runtime's own lazily-built fold over the handle's projection
        # OBJECT, and nothing ever feeds it events — the feeders are the handles'
        # own folds. Re-dating through it stamped its empty state over the live
        # age, so every pushed frame carried ``null`` and the phone withheld its
        # clock for every phase, watched edges included (review round 4, BLOCKER
        # 1). Probed rather than required: a reduced handle has no fold, and the
        # sink contract deliberately stays read-only plus ``set_pending``.
        redate = getattr(self._handle, "redate_from_phase", None)
        if callable(redate):
            redate()
        sink = self._projection_sink
        projection = sink.projection if sink is not None else self._handle.session_projection_seed
        data, degraded = cap_projection_frame(projection)
        if degraded and not self._frame_cap_warned:
            self._frame_cap_warned = True
            logger.warning(
                "session runtime: projection frame for session %s exceeded the "
                "soft cap; degrading optional payload tiers to fit",
                self._record.session_id,
            )
        elif not degraded:
            self._frame_cap_warned = False
        if data.get("asks") and callable(getattr(self._handle, "ask_proof_view", None)):
            # WHETHER A SIGNED ANSWER WOULD COUNT HERE, said beside the asks it is
            # about so the phone can say so BEFORE the person answers. Added after
            # the cap, from the live anchor, and only when there is an ask: a frame
            # with none stays byte-identical, and an absent block with asks present
            # is how a phone recognises a runtime that predates signed answers.
            data["ask_proof"] = answer_proof.mode_for(self._anchor_cache.get())
        return {"op": "projection", "data": data}

    def _projection_frame(self, conn: _ClientConn, ordinary: dict[str, Any]) -> dict[str, Any]:
        # Projection is exclusively the mobile renderer. Full terminal clients
        # authenticate with this welcome but consume no semantic overlays from it.
        return ordinary

    async def _push_to(self, conn: _ClientConn) -> None:
        """The welcome form of a push: one frame to one connection."""
        # The welcome form of a push: one frame to one connection.
        # The ONE frame that may also carry the operator capability's handshake
        # proof (issue #1310) — deliberately here and not in ``_projection_frame``,
        # which every repaint goes through: the proof is per CONNECTION and belongs
        # to the frame that decides whether the client will present anything at
        # all. A client that sees no proof (this runtime holds no capability, or
        # the client offered no nonce) presents nothing, which is the fail-closed
        # reading of a runtime nobody handed one to.
        # WHICH frame is the welcome is ``_welcome_frame``'s decision, not this
        # method's: a full-TUI/desktop attach reads the projection for its
        # identity and discards the payload, and that payload is built and capped
        # inline on the serving loop.
        conn.sending_welcome = True
        try:
            # Slim welcomes (full-TUI/desktop attach) read only identity fields
            # and finish in microseconds on the loop. Full daemon/legacy
            # welcomes run off-loop via ``asyncio.to_thread`` so a near-cap
            # projection never stalls the runtime event loop on dial.
            if (
                self._uses_slim_welcome(conn)
                and getattr(self._handle, "session_projection_seed", None) is not None
            ):
                frame = dict(self._welcome_frame(conn))
            else:
                frame = dict(await asyncio.to_thread(self._welcome_frame, conn))
            # Per-connection challenge nonce for phone courier HMAC proofs. Always
            # present on welcome (fresh per ``_ClientConn``, never persisted).
            frame["location_courier_nonce"] = conn.location_courier_nonce
            # Advertise the dedicated ask lane on the welcome handshake so
            # attached clients can verify HOL-safe reuse directly from welcome.
            raw_caps = frame.get("capabilities")
            caps = dict(raw_caps) if isinstance(raw_caps, Mapping) else {}
            caps["ask_lane"] = True
            frame["capabilities"] = caps
            proof = self._welcome_operator_proof(conn)
            if proof is not None:
                # Salt alongside the proof, because the client needs both
                # nonces to build its own proof and only the PROOF is
                # credential-shaped: the salt is a value it just chose for a
                # connection that will not outlive this list.
                frame["operator_salt"] = conn.operator_salt
                frame["operator_proof"] = proof
            if conn.relay_salt:
                # G6: the salt the relay's proof must bind. Not a credential;
                # ``dial.dial_owner`` pops it before the welcome reaches a viewer.
                frame["relay_salt"] = conn.relay_salt
            await self._send_to(conn, frame)
        finally:
            conn.sending_welcome = False

    def _uses_slim_welcome(self, conn: _ClientConn) -> bool:
        """True for full-TUI/desktop attaches that consume welcome for identity only."""
        return conn.wants_events and conn.wants_frontend

    def _welcome_frame(self, conn: _ClientConn) -> dict[str, Any]:
        """The welcome for THIS connection: identity-only, or the full projection."""
        # Full-TUI/desktop attaches consume welcome for identity only and keep
        # the slim frame. Phone/daemon connections (including watch-gated
        # daemons) need the full projection so ``entry.projection`` carries
        # live transcript/asks/gates immediately; ``_push_to`` builds that
        # projection off-loop via ``asyncio.to_thread``.
        if self._uses_slim_welcome(conn):
            slim = self._slim_welcome_frame()
            if slim is not None:
                return slim
        return self._projection_frame(conn, self._projection_payload())

    def _slim_welcome_frame(self) -> dict[str, Any] | None:
        """The identity-only welcome, or ``None`` when the handle has no seed."""
        # The identity-only welcome, or ``None`` when the handle has no seed.
        # WHY IT EXISTS. ``_projection_payload`` builds and CAPS a whole projection
        # for the welcome, and the attach clients above read none of it — every byte
        # past the identity is serialized, walked by the cap tiers and discarded.
        # On the fixtures that is 0.7 ms of CPU, which is NOT why this exists: it
        # exists because ``_push_to`` calls it INLINE on the serving loop, once per
        # connection, and a field dump has caught ``cap_projection_frame`` on that
        # thread's stack (``lop-mobile-registrant`` ← ``_push_to`` ←
        # ``_on_connection``, runtime-stall-42983.log). A frame nobody reads is not
        # worth any chance of that.
        # THE PAYLOAD IS ``_identity_projection()``, the SAME object the send
        # ceiling substitutes when a projection cannot be written at all — one
        # notion of "identity only" rather than two that drift, and it keeps the
        # empty collections that make the frame a valid projection of its own op
        # for a client rebuilding it field by field.
        # The client accepts this op (``attach_client`` treats ``welcome`` exactly
        # as it treats ``projection``); an older client that only knew the
        # projection op never reaches here.
        if getattr(self._handle, "session_projection_seed", None) is None:
            return None
        return {"op": "welcome", "data": self._identity_projection()}

    def _relay_key_material(self) -> tuple[bytes, str] | None:
        """``(K_relay, device_id)``, derived ONCE per runtime and cached (M-10)."""
        # ``(K_relay, device_id)``, derived ONCE per runtime and cached (M-10).
        # The device seed is read, derived from and discarded inside
        # ``origin.relay_key_for``: this runtime only ever holds the purpose-bound
        # key. Only a SUCCESS is cached — an install paired after this runtime
        # started is picked up on the next relayed connection — and a rotation after
        # caching leaves the old key here, so the relay's new proof fails and the
        # stamp reads unverified (fail-closed, never stale-true). The root is this
        # runtime's own ``config_dir()``, the root its relay shares.
        cached = getattr(self, "_relay_key_cache", None)
        if cached is not None:
            return cast("tuple[bytes, str]", cached)
        from local_operator.paths import config_dir

        try:
            material = mesh_origin.relay_key_for(config_dir())
        except Exception:  # noqa: BLE001 — no key means no proof: unverified
            logger.debug("mesh origin: this install's device key is unreadable", exc_info=True)
            return None
        if material is not None:
            self._relay_key_cache = material
        return material

    def _mesh_device_id(self) -> str:
        """This install's mesh ``device_id`` for ``stamped_by``, or "" with none."""
        material = self._relay_key_material()
        return material[1] if material is not None else ""

    def _relay_attest_reply(self, conn: _ClientConn, frame: Any) -> dict[str, Any] | None:
        """Handle a ``relay_attest`` on the reader loop; ``None`` for any other frame."""
        # Handle a ``relay_attest`` on the reader loop; ``None`` for any other frame.
        # G6 (mesh-origin-stamp §3.1). Runs on the connection's READER, before the
        # frame is scheduled, because it mutates per-connection state and the
        # dispatcher deliberately holds no ``conn`` (the ``event_mute`` rule).
        # POSITION IS PINNED (M-9): accepted ONLY as the first frame after the
        # welcome, on a connection that was offered a salt. Anywhere else it is
        # REFUSED with no state change — so a viewer's frame pumped through the
        # owner's relay after its attest, or a second attempt, can neither verify
        # nor un-verify a connection. One attempt per connection, pass or fail.
        # ``verified`` on the stamp is ``proof_ok AND block.peer_verified``: the
        # block is recomputed from the auth frame's ``peer`` and ``capabilities``
        # exactly as the relay built it (``origin.canonical_block``), so a proof over
        # any other identity, link or ``peer_verified`` fails. Logged as facts only,
        # never the proof.
        first = conn.awaiting_first_frame
        conn.awaiting_first_frame = False
        if not isinstance(frame, dict) or frame.get("op") != mesh_origin.RELAY_ATTEST_OP:
            return None
        req = frame.get("req")
        if not first or not conn.relay_salt:
            logger.info(
                "relay attest refused: not the first post-welcome frame of a relayed "
                "connection (kind=%s locality=%s)",
                conn.kind,
                conn.locality,
            )
            return {
                "op": "error",
                "req": req,
                "message": "relay_attest is accepted only as the first frame of a relayed dial",
            }
        material = self._relay_key_material()
        block = mesh_origin.canonical_block(conn.peer, conn.capabilities)
        ok = material is not None and mesh_origin.relay_proof_ok(
            frame.get("proof"),
            key=material[0],
            relay_nonce=conn.relay_nonce,
            relay_salt=conn.relay_salt,
            block=block,
        )
        if ok:
            conn.mesh_verified = True
            conn.peer_verified = block["peer_verified"] is True
        logger.info(
            "relay attest: proof_ok=%s peer_verified=%s device=%r network=%r",
            ok,
            block["peer_verified"],
            block["device_id"],
            block["network_id"],
        )
        return {
            "op": "ack",
            "req": req,
            "detail": "relay attested" if ok else "relay not attested",
            "verified": bool(ok),
        }

    def _welcome_operator_proof(self, conn: _ClientConn) -> str | None:
        """This connection's handshake proof, or ``None`` when there is none to give."""
        # This connection's handshake proof, or ``None`` when there is none to give.
        # MUTUAL, and that direction is the point: the console must be able to
        # tell a real runtime from an endpoint that merely has the record's
        # ``control_port`` written into it. A rewritten record points the console
        # at an impostor, and an impostor cannot compute this proof — it does not
        # hold the capability — so the console presents nothing. See
        # ``harness/approval._proof`` for the attack this closes.
        if not conn.operator_nonce or not conn.operator_salt:
            return None
        if self._operator_cap is None:
            return None
        return handshake_proof(
            self._operator_cap, client_nonce=conn.operator_nonce, server_salt=conn.operator_salt
        )

    async def _broadcast(self, frame: dict[str, Any]) -> None:
        # Copy the registry: a send failure drops its own entry, and mutating
        # the dict mid-iteration is exactly the failure being handled.
        await asyncio.gather(*(self._send_to(conn, frame) for conn in list(self._clients.values())))

    async def _send_to(self, conn: _ClientConn, frame: dict[str, Any]) -> None:
        """One frame to one connection."""
        # One frame to one connection. A failed send drops ONLY that client
        # from the registry (never retried — the reader loop will observe the
        # close and its finally is a no-op second removal).
        # THE CEILING. Every frame the runtime emits reaches the socket through
        # here (``_write_now``'s ``stopping`` announcement is the one exception and
        # is constant-size by construction; ``retiring`` carries free-text fields
        # and goes through here like everything else), so the line limit is
        # enforced here rather than trusted to each family's own guard. A frame
        # past ``_MAX_LINE_BYTES`` is not merely large: the peer dials with the
        # SAME limit, its ``readline`` raises, and its pump dies — the viewer
        # then paints "owner sent a frame too large to read" and the session
        # cannot be opened at all. ``cap_projection_frame`` is a SOFT cap that
        # degrades optional tiers and can still return an over-limit payload
        # (measured at 1,254,249 B against this limit on a 256-sibling roster),
        # so the hard bound has to live at the write.
        # The check costs one length comparison, not a second serialization: the
        # frame is encoded here to be written, and ``_frame_line_bytes`` is handed
        # those bytes so the ONE definition of the wire-size rule is used without
        # dumping the frame twice on the ~30/s repaint path. What replaces an
        # oversized frame depends on what the frame IS — see
        # :meth:`_readable_frame`.
        # ON THE RUNTIME'S OWN LOOP, and that is enforced rather than assumed: the
        # writer and the lock below are loop-owned objects, so a foreign loop
        # cannot finish this coroutine once the lock is contended. The why, and the
        # CI failure it is there to prevent, are at the guard.
        if not self._on_runtime_loop():
            # CROSS-LOOP PRECONDITION, checked rather than trusted. Both objects
            # the send touches belong to the runtime's loop: ``conn.writer`` is a
            # StreamWriter whose transport and drain waiter were created on it,
            # and ``conn.send_lock`` is an asyncio.Lock, which binds itself to the
            # FIRST loop that contends it (``_get_loop``) and is then unusable
            # from any other.
            #
            # Why this is a hard error and not merely slow: when the lock is
            # contended, the foreign loop parks a waiter future of ITS OWN, and
            # the owner's ``Lock.release()`` completes it with ``set_result`` from
            # the wrong thread — which schedules the callback with plain
            # ``call_soon``, i.e. an append to the other loop's ready deque with
            # no self-pipe write. A loop already parked in ``select()`` is never
            # woken, so the await NEVER returns: the awaiting task, and the
            # process running it, are wedged for good. Measured, not inferred —
            # with the lock genuinely held on the runtime loop, a foreign-loop
            # await of this path was still parked 3.5 s after the lock was
            # released (see the PR's reproduction). That is the shape behind ten
            # cancelled CI shard jobs: the stall watchdog fired on one xdist
            # worker while its siblings armed and never fired.
            #
            # And when the lock is UNCONTESTED the failure is quieter but still
            # real: the fast path never creates a waiter, so the send appears to
            # work while silently binding ``send_lock`` to the foreign loop, after
            # which the runtime's own next contention raises inside the runtime.
            # Either way the honest answer is to fail at the call site, where the
            # mistake is, instead of parking a loop that owns a live session.
            # Mirrors the same precondition on ``aclose``.
            raise RuntimeError(
                "RuntimeServer._send_to() must run on its owning event loop "
                "(conn.send_lock and conn.writer belong to it)"
            )
        # ONE REPLY PER ``defer_ok`` SWITCH (see :class:`_DeferredReply`). Only
        # the body task of a deferred switch carries a gate, and only its reply
        # to its own request on its own connection is gated; a body whose window
        # expired has already been answered ``queued``.
        gate = _DEFERRED_REPLY.get()
        if (
            gate is not None
            and gate.conn is conn
            and frame.get("req") == gate.req
            and frame.get("op") in _REPLY_OPS
        ):
            if gate.queued:
                logger.debug(
                    "session runtime: queued switch landed; its reply is carried by "
                    "settings_result, not resent (req=%s op=%s)",
                    gate.req,
                    frame.get("op"),
                )
                return
            gate.sent = True
        timeout = (
            _TUI_SEND_TIMEOUT_S if conn.wants_events and conn.wants_frontend else _SEND_TIMEOUT_S
        )
        async with conn.send_lock:
            try:
                payload = _cached_wire_payload(frame)
                if payload is None:
                    payload = json.dumps(frame).encode()
                close_reason: str | None = None
                size = _frame_line_bytes(frame, payload=payload)
                if size > _MAX_LINE_BYTES:
                    replacement, close_reason = self._readable_frame(conn, frame, size)
                    if replacement is None:
                        return
                    payload = json.dumps(replacement).encode()
                    if _frame_line_bytes(replacement, payload=payload) > _MAX_LINE_BYTES:
                        # Not reachable for the substitutions this file builds
                        # (all are constant-size), but a frame that cannot be
                        # read must never be written, so the guarantee is kept
                        # by construction rather than by arithmetic.
                        logger.error(
                            "session runtime: dropped an unsendable %s frame for session %s "
                            "(%d bytes, over the %d-byte line limit) — its degraded "
                            "replacement does not fit either",
                            replacement.get("op"),
                            self._record.session_id,
                            _frame_line_bytes(replacement, payload=payload),
                            _MAX_LINE_BYTES,
                        )
                        return
                conn.writer.write(payload + b"\n")
                await asyncio.wait_for(conn.writer.drain(), timeout=timeout)
                if close_reason is not None:
                    # AFTER the drain, so the substitute frame — the peer's only
                    # trace of why — is actually on the wire before the close.
                    self._drop_client(conn, reason=close_reason)
            except TimeoutError:
                self._drop_client(conn, reason=f"send timeout ({timeout:.1f}s)")
            except (ConnectionResetError, BrokenPipeError, OSError) as exc:
                self._drop_client(conn, reason=f"send failed: {type(exc).__name__}")

    def _readable_frame(
        self, conn: _ClientConn, frame: dict[str, Any], size: int
    ) -> tuple[dict[str, Any] | None, str | None]:
        """What to write instead of an unreadable frame: ``(frame, close_reason)``."""
        # What to write instead of an unreadable frame: ``(frame, close_reason)``.
        # By op family, because the honest answer depends on what the frame MEANS
        # to the peer — and on whether there is anybody waiting for it:
        # * replaceable state the peer re-receives anyway → substitute it;
        # * an answer to a request → tell the requester it cannot be sent;
        # * a frame that is the BASE of a stream the peer cannot be told about →
        # substitute, then close, because a peer waiting on a frame that is
        # never coming reports the owner as slow/unresponsive 15 s later, which
        # is exactly the misdiagnosis this whole class of bug is made of;
        # * already-degraded relay traffic → degrade again (a belt);
        # * anything else → drop the frame and keep the connection.
        # ``None`` as the frame means "write nothing"; the connection survives
        # unless ``close_reason`` is set.
        op = frame.get("op")
        if op in ("projection", "welcome"):
            if not conn.sending_welcome:
                # A REPAINT, not a welcome, so there is no canonical sync behind
                # it to restore what a blank would cost — and dropping an
                # unreadable frame is what the daemon has always done with one
                # (it catches the ValueError and continues; its own comment names
                # the consequence). Pushes are full snapshots, so dropping one
                # applies nothing half-way, and the ERROR below carries op, size
                # and limit.
                #
                # THE RESIDUAL IS REAL, and is written down rather than glossed:
                # this branch fires only when a projection is STILL over the
                # ceiling after every cap tier, which is a property of the
                # SESSION — tier 6's identity rows did not fit, so the label
                # column alone is too large — not a transient spike. The next
                # repaint is therefore over the limit too, nothing supersedes
                # this frame, and the phone holds its last good projection and
                # stops updating live with NO client-side surface (it never sees
                # these frames, so it cannot warn); the only trace is an ERROR per
                # drop at repaint rate. That is the daemon's documented
                # ``stale``/skip behaviour, unchanged.
                #
                # It is still the right choice: a stall is recoverable once the
                # state shrinks or the session is reset, while an identity-only
                # payload would REPLACE the phone's good state with an empty
                # session, restorable only by the daemon's version fence (a lower
                # ``version`` is fenced out — ``mobile/daemon.py``'s staleness
                # check and ``mobile/web/src/store.ts``) — not ours to lean on.
                logger.error(
                    "session runtime: dropped an unreadable %s repaint for session %s "
                    "(%d bytes, over the %d-byte line limit) — a blank one would not "
                    "be restorable; the session stops updating live until a repaint "
                    "fits",
                    op,
                    self._record.session_id,
                    size,
                    _MAX_LINE_BYTES,
                )
                return None, None
            # The WELCOME. Only the mobile renderer consumes a projection at all,
            # and for every other client the identity fields are the whole
            # payload — and the canonical state genuinely follows on the
            # ``frontend_sync`` this same connect path sends next, which is what
            # makes blanking the collections here lossless for the terminal and
            # one lost repaint for the phone (a daemon already holding a
            # projection fences the lower version out entirely).
            logger.error(
                "session runtime: refusing to write an unreadable %s frame for session %s "
                "(%d bytes, over the %d-byte line limit) — sending the identity-only "
                "welcome instead; the canonical state follows on frontend_sync",
                op,
                self._record.session_id,
                size,
                _MAX_LINE_BYTES,
            )
            return {"op": "projection", "data": self._identity_projection()}, None
        if op in ("result", "frontend_sync") or "req" in frame:
            # An answer the requester is waiting for. Telling it the answer
            # cannot be sent is the same contract the ``frontend_sync`` RPC
            # already keeps by raising (see ``_dispatch_client``), and the
            # requester learns instead of the socket dying under it.
            #
            # The connect-time PUSH form of ``frontend_sync`` (no ``req``) has
            # nobody to tell, and that is the one case where substituting the
            # answer is not enough: the viewer sits on a base that never comes,
            # applies no delta (its first one would be refused as a sequence
            # gap) and reports "the runtime is not responding" when its envelope
            # expires — the exact misdiagnosis of a hard bug this code base
            # spent two rounds removing. So THIS one closes: the peer fails at
            # once with a disconnect instead of blaming the owner's liveness,
            # and the ERROR lines here and at the connect path (where the field
            # responsible is known) carry the diagnosis.
            logger.error(
                "session runtime: refusing to write an unreadable %s reply for session %s "
                "(%d bytes, over the %d-byte line limit) — replying with an error frame",
                op,
                self._record.session_id,
                size,
                _MAX_LINE_BYTES,
            )
            replacement = {
                "op": "error",
                "req": frame.get("req"),
                "message": (
                    f"{op or 'frame'} is {size:,} bytes, over the "
                    f"{_MAX_LINE_BYTES:,}-byte socket line limit; the owner cannot send it"
                ),
            }
            if "req" in frame:
                return replacement, None
            return replacement, f"unsendable {op} ({size} bytes)"
        if op in ("event", "frontend_update"):
            # Already fitted at enqueue (``_enqueue_client_frame`` routes both
            # relay families through ``fit_frame_for_wire``, whose terminal step
            # IS this guard), so this is a belt rather than the guard — but the
            # same rule holds: never write what the peer cannot read. A frame
            # that arrives here over the limit is one the fit pass could not
            # refit (an image-free oversize, an unwritable store), and the guard
            # says so at ERROR on the way through.
            return relay_frame_or_degraded(frame, _MAX_LINE_BYTES), None
        logger.error(
            "session runtime: dropped an unsendable %s frame for session %s "
            "(%d bytes, over the %d-byte line limit) with no readable substitute",
            op,
            self._record.session_id,
            size,
            _MAX_LINE_BYTES,
        )
        return None, None

    def _identity_projection(self) -> dict[str, Any]:
        """The smallest projection that still identifies the session."""
        # The smallest projection that still identifies the session.
        # A welcome's non-negotiable job is the client's identity check: the
        # projection names the conversation the owner is REALLY hosting, and
        # ``AttachClient.connect`` refuses anything else or anything malformed.
        # The rest of a projection is render payload — no terminal client
        # consumes it (``_projection_frame`` returns it untouched and the TUI's
        # projection callback is a no-op) and every other viewer receives the
        # canonical snapshot on the ``frontend_sync`` that follows immediately.
        # Empty collections rather than omitted keys, so the frame stays a valid
        # projection of its own op for a client that rebuilds it field by field.
        seed = self._handle.session_projection_seed

        def identity(field: str, fallback: str = "") -> str:
            return str(getattr(seed, field, "") or fallback)

        return {
            "session_id": self._record.session_id,
            "pid": self._record.pid,
            "kind": identity("kind", self._record.kind),
            "conversation_name": identity("conversation_name", self._record.conversation_name),
            "cwd": identity("cwd", self._record.cwd),
            "model_label": identity("model_label", self._record.model_label),
            "transcript": [],
            "todos": [],
            "subagents": [],
            "pending": None,
        }

    async def _send(self, frame: dict[str, Any]) -> None:
        """Broadcast alias kept for the pre-v2 call shape (tests, hosts that
        grabbed a reference before the bump)."""
        await self._broadcast(frame)

    # -- host-facing helpers ----------------------------------------------------

    def _ensure_projection_sink(self) -> ProjectionSink:
        """Return the sink, building the default :class:`ProjectionFold` on
        first need. Idempotent; the counter records only builds this runtime
        performed itself, never an injected sink."""
        sink = self._projection_sink
        if sink is None:
            # THE ASK GATE's mode (design docs/design/ask-gate.md §3 row 8):
            # the default fold is told once, from the session the HANDLE
            # owns, so this runtime's phone/web projection skips a diverted
            # ask's rows. ``_session`` is an attribute on some handles and a
            # method on others — the idiom and its reasons are stated at the
            # boot seed's own read — and a handle that cannot answer yet
            # keeps the conservative False: today's mount plus the
            # settle-marker drop.
            from local_operator.harness.rows import queued_ask_engine_live

            owned_session = getattr(self._handle, "_session", None)
            if callable(owned_session):
                try:
                    owned_session = owned_session()
                except Exception:  # noqa: BLE001 — a boot that cannot answer yet is not an error
                    owned_session = None
            sink = ProjectionFold(
                self._handle.session_projection_seed,
                queued_engine=queued_ask_engine_live(owned_session),
            )
            self._projection_sink = sink
            self.projection_sinks_built += 1
            logger.info(
                "session runtime: built projection fold for session %s",
                self._record.session_id,
            )
        return sink

    @property
    def record(self) -> SessionRecord:
        """The discovery record this runtime publishes.

        Read-only by intent — the runtime owns every mutation (the port is
        stamped when the listener binds, the heartbeat rewrites the liveness
        fields), and a caller that reassigned it would leave the publisher
        writing a record nobody else holds.

        Exposed because a host that starts a runtime and must then TELL
        someone where it is (``exec --control`` prints the endpoint to stderr)
        otherwise has to re-read the file the runtime just wrote, or reach for
        ``_record``. Deliberately not the control key by a separate accessor:
        the key rides the record, and the record's 0600 file is the whole
        authorization model, so nothing should be encouraged to copy it out.
        """
        return self._record

    @property
    def record_path(self) -> Path:
        """The file this runtime published its discovery record to.

        Read off the PUBLISHER, never recomputed from the config dir. The two
        only agree by circumstance: the record's directory is pinned when the
        runtime is asked to start, while ``_serve`` reaches its first yield —
        ``await asyncio.start_server`` — before it builds the publisher. A
        config dir that moves during that yield therefore leaves a
        ``config_dir()`` recomputation naming a ``<pid>.json`` no runtime ever
        wrote, and a caller that prints or dials this path has to have the file
        that exists (QA round 2, Q2 forced exactly that window).

        Raises rather than returning ``None``, like :attr:`record`'s habit of
        answering directly: asking an unstarted runtime where its record is has
        no useful answer, and a caller cannot print ``None`` as a path.
        """
        publisher = self._publisher
        if publisher is None:
            raise RuntimeError("this runtime has not published a record yet")
        return publisher.path

    @property
    def projection_sink(self) -> ProjectionSink | None:
        """The sink in use, or ``None`` while no consumer has needed one."""
        return self._projection_sink

    @property
    def fold(self) -> ProjectionFold:
        """The default fold, built on demand. Handles that reach for this want
        the full :class:`ProjectionFold` surface (subagent details, todos);
        an injected sink that is not one is a programming error here."""
        sink = self._ensure_projection_sink()
        if not isinstance(sink, ProjectionFold):
            raise TypeError("an injected projection sink is not a ProjectionFold")
        return sink

    def set_pending(self, pending: Any | None) -> None:
        """Set mobile pending state and canonical gate state for reduced hosts.

        Production TUI handles publish directly when their real widget mounts;
        this bridge keeps owned/reduced handles on the same contract.
        """
        self._ensure_projection_sink().set_pending(pending)
        frontend = getattr(self._handle, "_frontend", None)
        mutate = getattr(frontend, "mutate", None)
        if callable(mutate):
            payload: dict[str, Any] | None = None
            if pending is not None:
                # Same stamp as `ServingSessionHandle._publish_pending_gate`,
                # through the handle's own helper so the privacy gate cannot
                # hold on one publication site and not the other. Reduced hosts
                # reach the gate contract through here, and a desktop banner
                # raised from one of them must be as triageable as any other.
                namer = getattr(self._handle, "_notifiable_session_name", None)
                session_name = str(namer() or "") if callable(namer) else ""
                from local_operator.mobile.types import (
                    PendingRequest,
                    stamp_gate_payload,
                )

                if isinstance(pending, PendingRequest):
                    payload = stamp_gate_payload(pending, session_name=session_name)
                else:
                    raw = pending.to_json()
                    if isinstance(raw, dict):
                        stamped: dict[str, Any] = dict(raw)
                        if stamped.get("kind") == "approval":
                            from local_operator.harness.approval import (
                                approval_gate_spec,
                            )

                            spec = approval_gate_spec(str(stamped.get("title") or ""))
                            stamped["person_only"] = (
                                bool(stamped.get("person_only")) or spec.person_only
                            )
                            stamped["plain_text_detail"] = (
                                bool(stamped.get("plain_text_detail")) or spec.plain_text_detail
                            )
                            stamped["detail_review_required"] = (
                                bool(stamped.get("detail_review_required")) or spec.detail_review
                            )
                        stamped["session_name"] = session_name
                        payload = stamped
            is_blocking = False
            if payload is not None:
                if payload.get("kind") == "approval":
                    is_blocking = True
                elif payload.get("kind") == "ask":
                    from local_operator.asks import store as ask_store

                    is_blocking = (
                        ask_store.parse_mirror_request_id(str(payload.get("request_id") or ""))
                        is None
                    )
            rows = [payload] if (is_blocking and payload is not None) else []
            mutate(
                pending_gate=payload,
                pending_gates=rows,
                pending_gates_total=len(rows),
                pending_gates_truncated=None,
            )
        self._schedule_push()


#: The pre-move name. ``Registrant`` was mobile-era vocabulary for the same
#: object; it stays bound here (and re-exported from
#: ``local_operator.mobile.registrant``) so the rename costs no call site and
#: an out-of-tree caller keeps working. New code should use ``RuntimeServer``.
Registrant = RuntimeServer
