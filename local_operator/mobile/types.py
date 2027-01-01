"""Wire types for the mobile control plane.

This module is the CONTRACT between the three parties of the mobile stack —
the session runtime inside every interactive ``lop`` process
(:mod:`local_operator.session.runtime.server`), the daemon
(:mod:`local_operator.mobile.daemon`), and the phone web UI — and it is
deliberately stdlib-only (dataclasses, no pydantic): the runtime ships on
the CLI startup path where a pydantic import would cost every ``lop``
invocation real milliseconds, and the frames are small enough that
``dataclasses.asdict`` round-tripping is all the validation the loopback
channel needs.

The discovery record and the control-socket constants are NOT defined here
any more — they are session-runtime concepts and live in
:mod:`local_operator.session.runtime.types`, re-exported below.

Two wire formats live here:

1. **Control frames** — the newline-delimited JSON spoken on the runtime's
   loopback socket. Every frame is ``{"op": ..., ...}``; requests carry a
   caller-chosen ``req`` id the matching ``ack``/``error`` echoes so one
   socket multiplexes concurrent answers (an approval prompt and a model
   switch can be in flight together).
2. **Web payloads** — the REST/SSE JSON the daemon serves the phone. These
   are the daemon's *projection* of a session, not the harness's own event
   taxonomy: the phone never sees raw ``AgentEvent`` objects, it sees the
   same folded transcript/todo/subagent state the TUI renders, because the
   fold is where the TUI's semantics (one-line tool calls, todo marks,
   subagent roster) are defined. Keeping the fold server-side means the phone
   client stays a renderer and the TUI's semantics have exactly one
   implementation.

Both formats version together: bumping ``PROTOCOL_VERSION`` is a breaking
change for runtime and daemon alike, which is fine — they ship in the same
binary and a stale runtime is re-registered on its next heartbeat.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypedDict

# Discovery + control-plane primitives now live in the session runtime package:
# a record, a heartbeat, a client kind and an attach cap describe one session
# reachable over a control socket, and the phone is one client of that, not
# its runtime. They are re-exported here (and NOT redefined) so the whole mobile
# stack — daemon, web layer, attach client, peer send — keeps importing them
# from the path it always has. See local_operator/session/runtime/types.py for
# why that package is neutral and why RUN_DIRNAME keeps its mobile-era name.
from local_operator.harness.approval import (
    OPERATOR_CAP_BYTES,
    approval_gate_spec,
    is_operator_key_id,
    is_wire_hex,
)
from local_operator.session.runtime.types import (  # noqa: F401  (re-exported)
    ATTACH_MAX_CLIENTS,
    HEARTBEAT_INTERVAL_S,
    HEARTBEAT_TIMEOUT_S,
    PROTOCOL_VERSION,
    RUN_DIRNAME,
    SLASH_ACTION_RECEIPTS,
    ClientKind,
    SessionRecord,
)

#: The wire form of a handshake nonce, salt or proof (issue #1310): 32 bytes,
#: hex-encoded, which is what ``operator_nonce`` mints and what an HMAC-SHA256
#: proof renders as. Derived from the byte count rather than spelled as 64, so
#: the validator cannot accept a length the mint cannot produce. The SHAPE check
#: itself is ``harness.approval.is_wire_hex`` — one definition, shared with the
#: runtime's auth reader and the attach client's handshake verification.
OPERATOR_CAP_HEX_CHARS = OPERATOR_CAP_BYTES * 2

#: The ``input_mode`` vocabulary (mobile STT, input-mode-v1). Absence and an
#: explicit empty string BOTH read as legacy — every pre-carriage producer sends
#: nothing — while a present non-empty value must be one of these: the value is
#: stored on the durable user row (cf9f's carriage) and read by the model-side
#: annotation consumer, so a silently coerced mode would write a fact no
#: consumer agreed to.
INPUT_MODES = ("typed", "dictated", "mixed")

#: How long an ``input_path`` token may be. The frozen vocabulary's longest
#: token is ``provider_stt_superwhisper`` (25 chars); the bound leaves room for
#: a future token without letting an arbitrary string ride a control frame into
#: durable state.
INPUT_PATH_MAX_CHARS = 96

#: The busy-send delivery-mode vocabulary (``delivery``). Absence and an
#: explicit empty string BOTH read as ``steer`` — every pre-feature producer
#: sends nothing — while any other present value must be one of these. The
#: value is refused (never coerced) at the wire so a typo cannot silently
#: become an urgent steer.
DELIVERY_MODES = ("steer", "queue", "both")


def _delivery(data: Any) -> str:
    """Validate the reserved ``delivery`` mode on a payload; empty is legacy.

    Shared by every boundary this module serves (HTTP body, control frame,
    continuation envelope): absent is ``steer``, a present non-empty value
    must be in :data:`DELIVERY_MODES`, and anything else is refused rather
    than coerced. Returns the value as sent (``""`` for legacy), so callers
    that forward verbatim keep the legacy frame byte-identical.
    """
    if not isinstance(data, dict):
        raise ValueError("delivery payload must be an object")
    delivery = data.get("delivery", "")
    if not isinstance(delivery, str) or (delivery and delivery not in DELIVERY_MODES):
        raise ValueError("delivery must be one of 'steer', 'queue' or 'both'")
    return delivery


def _input_annotation(data: Any) -> tuple[str, str]:
    """Validate the reserved ``input_mode``/``input_path`` pair on a payload.

    Optional on BOTH boundaries this module serves (HTTP body, control frame):
    absence is the legacy reading. A PRESENT field is validated and a bad one is
    refused rather than coerced or dropped — dropping would mislabel a dictated
    turn as typed, and coercing would persist a mode nobody sent.
    """
    if not isinstance(data, dict):
        raise ValueError("annotation payload must be an object")
    mode = data.get("input_mode", "")
    if not isinstance(mode, str) or (mode and mode not in INPUT_MODES):
        raise ValueError("input_mode must be one of 'typed', 'dictated' or 'mixed'")
    path = data.get("input_path", "")
    if not isinstance(path, str) or len(path) > INPUT_PATH_MAX_CHARS:
        raise ValueError("input_path must be a bounded string")
    return mode, path


@dataclass(frozen=True)
class ContinuationCommand:
    """Producer-owned prompt retained until its transcript row is durable.

    Process discovery and request ids are transport details. This identity is
    the conversation-level receipt that survives reconnects and host changes.

    ``input_mode``/``input_path`` are the reserved SILENT annotation
    (mobile STT, input-mode-v1): how the user produced the text, and which
    voice path produced the dictated part. Absence ("") is the legacy reading;
    see ``_input_annotation`` for the validation rule. They ride the same
    envelope as text/images so a retry replays the annotation under the same
    UUID — the fields are part of the command's immutable identity, not a
    transport option.

    ``delivery`` is the busy-send mode (``steer``/``queue``/``both``), riding
    the same envelope for the same reason: a retry of a queued send must
    replay as queued, not as an urgent steer. Absence ("") is the legacy
    reading; see ``_delivery``. It is ignored when the session is idle.
    """

    command_id: str
    session_id: str
    text: str
    images: list[dict[str, str]] = field(default_factory=list)
    submitted_at: float = field(default_factory=time.time)
    input_mode: str = ""
    input_path: str = ""
    delivery: str = ""
    # A viewer declaration travels across cold-owner arbitration, but the
    # selected owner's advertised capability still gates the actual socket send.
    inline_ui: bool = False

    @staticmethod
    def create(
        session_id: str,
        text: str,
        images: list[dict[str, str]] | None = None,
        *,
        inline_ui: bool = False,
    ) -> "ContinuationCommand":
        return ContinuationCommand(
            command_id=str(uuid.uuid4()),
            session_id=session_id,
            text=text,
            images=list(images or []),
            inline_ui=inline_ui,
        )

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        if not self.inline_ui:
            data.pop("inline_ui", None)
        return data

    @staticmethod
    def from_json(data: dict[str, Any]) -> "ContinuationCommand":
        """Validate an untrusted continuation payload without coercing types.

        This constructor sits on both HTTP and control-socket boundaries. Silent
        ``str(...)`` coercion turns missing, object, and list fields into model
        input and lets malformed UUIDs escape as route-level 500s, so invalid
        producer data is rejected before any runtime is spawned or transcript is
        opened.
        """
        if not isinstance(data, dict):
            raise ValueError("command payload must be an object")
        command_id = data.get("command_id")
        if not isinstance(command_id, str) or not command_id:
            raise ValueError("command_id must be a UUID string")
        try:
            uuid.UUID(command_id)
        except (ValueError, AttributeError) as exc:
            raise ValueError("command_id must be a valid UUID") from exc
        session_id = data.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string")
        text = data.get("text")
        if not isinstance(text, str) or (
            not text.strip() and not _has_prompt_images(data.get("images"))
        ):
            raise ValueError("text must be a non-empty string")
        images = data.get("images", [])
        if not isinstance(images, list) or not all(isinstance(item, dict) for item in images):
            raise ValueError("images must be a list of objects")
        submitted_at = data.get("submitted_at", time.time())
        if not isinstance(submitted_at, (int, float)) or isinstance(submitted_at, bool):
            raise ValueError("submitted_at must be a number")
        input_mode, input_path = _input_annotation(data)
        return ContinuationCommand(
            command_id=command_id,
            session_id=session_id,
            text=text,
            images=[dict(item) for item in images],
            submitted_at=float(submitted_at),
            input_mode=input_mode,
            input_path=input_path,
            delivery=_delivery(data),
            inline_ui=data.get("inline_ui") is True,
        )


class ImageRefsUnsupported(ValueError):
    """Only a known, pre-dispatch refusal permits an inline photo retry."""

    code = "image_refs_unsupported"

    def __init__(self) -> None:
        super().__init__(self.code)


def has_image_refs(images: Any) -> bool:
    """Only the authenticated local control socket carries digest references."""
    return isinstance(images, list) and any(
        isinstance(item, dict)
        and item.get("digest")
        and not (item.get("data_b64") or item.get("data"))
        for item in images
    )


def _has_prompt_images(images: Any) -> bool:
    if _has_image_data(images):
        return True
    if not has_image_refs(images):
        return False
    from local_operator.session.attachments import AttachmentStore

    return any(
        isinstance(item, dict)
        and isinstance(digest := item.get("digest"), str)
        and AttachmentStore._is_valid_digest(digest)
        for item in images
    )


def _has_image_data(images: Any) -> bool:
    """An image-only user turn is real input, not an empty command.

    Match the existing decoder's two data spellings without fabricating user
    text. A malformed/empty image placeholder must not turn an empty prompt into
    an admission; text-bearing legacy prompts keep their tolerant image decoder.
    """
    return isinstance(images, list) and any(
        isinstance(image, dict)
        and isinstance(data := image.get("data_b64") or image.get("data"), str)
        and bool(data.strip())
        for image in images
    )


#: The operator→subagent family (docs/SUBAGENT_COMPOSER.md §3.3): job-addressed
#: ops on the PARENT runtime. One tuple so the relay's passthrough, the
#: validator and the attach client agree on the membership.
CHILD_OPS: tuple[str, ...] = (
    "child_input",
    "child_set_model",
    "child_recall",
    "child_pause",
    "child_status",
)

#: Inline composer limit (continuation-command.ts). The native binary
#: upload route has a separate selection limit in image_uploads.py.
COMPOSER_MAX_IMAGES = 8

#: Attachment ceilings for ``child_input`` (§3.3). Shape-level: the byte bound
#: is the 900 kB frame fit, these only stop a client from naming more parts
#: than a composer can show.
CHILD_INPUT_MAX_IMAGES = COMPOSER_MAX_IMAGES
CHILD_INPUT_MAX_FILES = 8
CHILD_INPUT_MAX_AUDIO = 1


def _validate_child_op(op: str, frame: dict[str, Any]) -> None:
    """Shape-check one child-addressed op (docs/SUBAGENT_COMPOSER.md §3.3).

    ``job_id`` as ``job_cancel`` checks it; ``child_input`` reuses the
    ``prompt|steer`` text/images/annotation/delivery/``command_id`` rules
    exactly, because the row it produces is a user row of the same shape;
    ``child_set_model`` needs the provider+model pair together or ``effort``
    alone. Whether the id names a live child is the runtime's question.
    """
    if not isinstance(frame.get("job_id"), str) or not frame["job_id"]:
        raise ValueError("job_id must be a non-empty string")
    if op == "child_input":
        text = frame.get("text", "")
        images = frame.get("images", [])
        files = frame.get("files", [])
        audio = frame.get("audio", [])
        has_media = (
            _has_image_data(images)
            or (isinstance(files, list) and bool(files))
            or (isinstance(audio, list) and bool(audio))
        )
        if not isinstance(text, str) or (not text.strip() and not has_media):
            raise ValueError("text must be a non-empty string")
        if not isinstance(images, list) or not all(isinstance(item, dict) for item in images):
            raise ValueError("images must be a list of objects")
        if len(images) > CHILD_INPUT_MAX_IMAGES:
            raise ValueError(f"at most {CHILD_INPUT_MAX_IMAGES} images per message")
        if not isinstance(files, list) or not all(isinstance(item, dict) for item in files):
            raise ValueError("files must be a list of objects")
        if len(files) > CHILD_INPUT_MAX_FILES:
            raise ValueError(f"at most {CHILD_INPUT_MAX_FILES} files per message")
        if not isinstance(audio, list) or not all(isinstance(item, dict) for item in audio):
            raise ValueError("audio must be a list of objects")
        if len(audio) > CHILD_INPUT_MAX_AUDIO:
            raise ValueError(f"at most {CHILD_INPUT_MAX_AUDIO} recording per message")
        _input_annotation(frame)
        _delivery(frame)
        if "resume" in frame and not isinstance(frame.get("resume"), bool):
            raise ValueError("resume must be a boolean")
        if "model" in frame and frame.get("model") is not None:
            model = frame.get("model")
            if not isinstance(model, str) or not model.strip():
                raise ValueError("model must be 'provider/model_id' or 'inherit'")
            if model != "inherit" and "/" not in model:
                raise ValueError("model must be 'provider/model_id' or 'inherit'")
        if "inline_ui" in frame and not isinstance(frame.get("inline_ui"), bool):
            raise ValueError("inline_ui must be a boolean")
        if "command_id" in frame:
            ContinuationCommand.from_json(
                {
                    "command_id": frame.get("command_id"),
                    "session_id": frame.get("session_id", "control-session"),
                    "text": text,
                    "images": images,
                }
            )
    elif op == "child_set_model":
        provider = frame.get("provider")
        model_id = frame.get("model_id")
        effort = frame.get("effort")
        has_pair = isinstance(provider, str) and provider.strip() and isinstance(model_id, str)
        has_pair = bool(has_pair and str(model_id).strip())
        half_pair = (provider is not None or model_id is not None) and not has_pair
        if half_pair:
            raise ValueError("provider and model_id must be given together")
        has_effort = isinstance(effort, str) and bool(effort.strip())
        if effort is not None and not has_effort:
            raise ValueError("effort must be a non-empty string")
        if not has_pair and not has_effort:
            raise ValueError("child_set_model needs provider+model_id or effort")
        if "request_id" in frame and not isinstance(frame.get("request_id"), str):
            raise ValueError("request_id must be a string")
    elif op == "child_recall":
        if not isinstance(frame.get("command_id"), str) or not frame["command_id"]:
            raise ValueError("command_id must be a non-empty string")
    elif op == "child_pause":
        if "reason" in frame and not isinstance(frame.get("reason"), str):
            raise ValueError("reason must be a string")
        if "cancel_reason" in frame and not isinstance(frame.get("cancel_reason"), str):
            raise ValueError("cancel_reason must be a string")
        for forbidden in (
            "device_id",
            "auth_device_id",
            "cert_device_id",
            "transport_device_id",
            "local_authority",
        ):
            if forbidden in frame:
                raise ValueError(f"{forbidden} is not accepted on location cancel frames")


def validate_control_frame(frame: dict[str, Any]) -> None:
    """Reject malformed authenticated mutations before dispatch side effects."""
    if not isinstance(frame, dict):
        raise ValueError("control frame must be an object")
    op = frame.get("op")
    if not isinstance(op, str) or not op:
        raise ValueError("op must be a non-empty string")
    if "operator_cap" in frame:
        # ONE OPTIONAL FIELD (issue #1310). It is validated wherever it appears —
        # the shape check is cheap and a field that reaches the seam untyped is
        # a field the seam has to defend against — and READ only on the three ops
        # that can carry an authority-increasing request (see
        # ``harness/approval.frame_authority``). Typed here for the reason
        # ``credential`` is: this is a CREDENTIAL's wire form, and a non-string or
        # an ill-shaped value must be refused rather than coerced into a
        # comparison the far side would then fail in its own way. The check is on
        # SHAPE only — this module never learns what the right value is, and must
        # not, since the runtime is the only holder.
        #
        # Length plus hexdigits, matching what ``mint_operator_cap`` produces
        # (``token_bytes(32).hex()``, always 64 lowercase hex characters). A
        # value that fails this is refused as malformed rather than as
        # unauthorised, so the two cases stay distinguishable in the logs.
        if not is_wire_hex(frame.get("operator_cap")):
            raise ValueError("operator_cap must be a hex string")
    validate_signature_fields(frame)
    if op in ("location_provide", "location_provide_local"):
        # Strict shape validation before any runtime side effect. Never read a
        # body `device_id` for device identity — transport headers are canonical.
        import math as _math

        for forbidden in (
            "device_id",
            "auth_device_id",
            "cert_device_id",
            "transport_device_id",
            "local_authority",
        ):
            if forbidden in frame:
                raise ValueError(f"{forbidden} is not accepted on location fix frames")
        if "session_id" in frame and (
            not isinstance(frame.get("session_id"), str) or len(str(frame.get("session_id"))) > 128
        ):
            raise ValueError("session_id must be a string (<=128 chars)")

        rid = frame.get("request_id")
        nonce = frame.get("nonce")
        if not isinstance(rid, str) or not rid or len(rid) > 64:
            raise ValueError("request_id must be a non-empty string (<=64 chars)")
        if (
            not isinstance(nonce, str)
            or len(nonce) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in nonce)
        ):
            raise ValueError("nonce must be 64 hex characters")
        for fkey in ("lat", "lng", "accuracy_m"):
            val = frame.get(fkey)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not _math.isfinite(float(val))
            ):
                raise ValueError(f"{fkey} must be a finite number")
        rm = frame.get("recorded_at_ms")
        if isinstance(rm, bool) or not isinstance(rm, int) or rm <= 0:
            raise ValueError("recorded_at_ms must be a positive integer")
        if "source" in frame and (
            not isinstance(frame.get("source"), str) or len(str(frame.get("source"))) > 32
        ):
            raise ValueError("source must be a short string")
        if "os_reduced_accuracy" in frame and type(frame.get("os_reduced_accuracy")) is not bool:
            raise ValueError("os_reduced_accuracy must be a boolean")
        if "location_digest" in frame:
            ld = frame.get("location_digest")
            if (
                not isinstance(ld, str)
                or len(ld) != 64
                or any(c not in "0123456789abcdefABCDEF" for c in ld)
            ):
                raise ValueError("location_digest must be 64 hex characters")
        if isinstance(frame.get("proof"), dict):
            raise ValueError("location proof fields must be top-level, not nested in proof")
    elif op in ("location_cancel", "location_cancel_local"):
        rid = frame.get("request_id")
        if not isinstance(rid, str) or not rid or len(rid) > 64:
            raise ValueError("request_id must be a non-empty string (<=64 chars)")
        if "reason" in frame and not isinstance(frame.get("reason"), str):
            raise ValueError("reason must be a string")
    # ``operator_nonce`` is deliberately NOT validated here, and the reason is the
    # one rule the two ends have to agree on (agent review round 2, R2-5/R2-6).
    # The nonce is read on exactly one frame — the CONNECT frame, by the runtime's
    # auth path — and an ill-shaped one there is demoted to "no handshake", which
    # fails closed: no handshake, no authority, and the ordinary ops are untouched.
    # On any OTHER frame it is inert, so shape-checking it there would refuse a
    # frame for a field that has no meaning in it, and the previous check was the
    # only place the two ends disagreed about what a malformed nonce meant.
    if op in ("prompt", "steer"):
        text = frame.get("text")
        if not isinstance(text, str) or (
            not text.strip() and not _has_prompt_images(frame.get("images"))
        ):
            raise ValueError("text must be a non-empty string")
        images = frame.get("images", [])
        if not isinstance(images, list) or not all(isinstance(item, dict) for item in images):
            raise ValueError("images must be a list of objects")
        # The annotation pair is shape-checked HERE because this validator is the
        # boundary that refuses malformed frames before any runtime sees them;
        # unknown fields are deliberately not rejected in general, so without
        # this a mangled input_mode would ride silently to a durable row.
        _input_annotation(frame)
        # Likewise the busy-send delivery mode: shape-checked here so a
        # mangled `delivery` never rides silently to a queued steer.
        _delivery(frame)
        # Protocol-v3 producers send identity on both paths. Older authenticated
        # loopback clients omitted it, so absence remains compatible; a supplied
        # id is always validated before reaching transcript or steering state.
        if "command_id" in frame:
            ContinuationCommand.from_json(
                {
                    "command_id": frame.get("command_id"),
                    "session_id": frame.get("session_id", "control-session"),
                    "text": text,
                    "images": images,
                }
            )
    elif op == "cancel":
        # An unknown mode is REFUSED rather than defaulted. The two modes differ
        # in whether a running tool is cut in half, so a typo ("gracefull",
        # "soft") silently resolving to either one is a wrong-semantics bug on
        # the exact op whose reason for existing is that the distinction
        # matters. Absent is fine and means graceful — the safe default that a
        # caller who has not thought about it should get.
        mode = frame.get("mode", "graceful")
        if mode not in ("graceful", "immediate"):
            raise ValueError("mode must be 'graceful' or 'immediate'")
    elif op == "complete_aside":
        turns = frame.get("turns")
        if not isinstance(turns, list) or not all(isinstance(item, dict) for item in turns):
            raise ValueError("turns must be a list of message objects")
        # ``aside_instruction`` is the CALLER's declaration that its turns still
        # need the off-record wrapper (absent means they do). Typed here for the
        # reason ``remember`` is on ``approval_answer``: the dispatch compares it
        # against the boolean ``False``, so a coerced value ("false", 0, "no")
        # would read as "the caller wrapped its own turns" and silently drop the
        # instruction from a real question — the exact regression the field was
        # added to stop, arriving as a wrong answer rather than as a refusal.
        if "aside_instruction" in frame and not isinstance(frame.get("aside_instruction"), bool):
            raise ValueError("aside_instruction must be a boolean")
    elif op == "profile_action_status":
        for key in ("action_id", "receipt_id", "profile_kind", "profile_name", "tool_call_id"):
            if not isinstance(frame.get(key), str) or not 0 < len(frame[key]) <= 160:
                raise ValueError(f"{key} must be a bounded non-empty string")
    elif op == "approval_answer":
        if not isinstance(frame.get("request_id"), str) or not frame["request_id"]:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(frame.get("approved"), bool):
            raise ValueError("approved must be a boolean")
        if "remember" in frame and not isinstance(frame.get("remember"), bool):
            raise ValueError("remember must be a boolean")
    elif op == "ask_answer":
        if not isinstance(frame.get("request_id"), str) or not frame["request_id"]:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(frame.get("value"), str):
            raise ValueError("value must be a string")
    elif op in ("ask_respond", "ask_revise", "ask_decline", "ask_dismiss"):
        # THE QUEUED-ASK FAMILY (design docs/design/ask-nonblocking.md §2.4).
        # Validated here so a malformed body is refused at the wire rather than
        # half-applied at the dispatch: `ask_respond` is ATOMIC per ask (one
        # answer for all its questions), which is what removes the per-question
        # race the blocking path had, so a partial map must not get through.
        # ``ask_revise`` has the identical body — it is the intent, not the
        # shape, that differs — so it is validated by the same branch.
        if not isinstance(frame.get("ask_id"), str) or not frame["ask_id"]:
            raise ValueError("ask_id must be a non-empty string")
        if "by" in frame and not isinstance(frame.get("by"), str):
            raise ValueError("by must be a string")
        if op == "ask_dismiss" and "reason" in frame:
            # The operator's word for why (design docs/design/ask-nonblocking.md
            # §15): the same two words ``ask_withdraw`` takes. Refused at the wire
            # so an unknown one is never half-applied; absent reads as ``moot``.
            from local_operator.asks.render import DISMISS_BAD_REASON
            from local_operator.asks.store import DISMISS_REASONS

            if frame.get("reason") not in DISMISS_REASONS:
                raise ValueError(DISMISS_BAD_REASON)
        if op in ("ask_respond", "ask_revise"):
            answers = frame.get("answers")
            if not isinstance(answers, dict):
                raise ValueError("answers must be a map of question id to a list of strings")
            for key, value in answers.items():
                if not isinstance(key, str):
                    raise ValueError("answers keys must be strings")
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    raise ValueError("answers values must be lists of strings")
        if "images" in frame:
            # IMAGES ON AN ANSWER (``ask-attachments-v1``). A flat list tagged by
            # question, one shape from the HTTP body to this frame so the socket
            # guard's refit (``fit_request_frame`` rewrites ``frame["images"]``)
            # needs no second path. Validated at the wire, not trusted to the
            # dispatch, because an answer is TERMINAL: a malformed entry that the
            # owner skipped would lose a picture with nothing to say so.
            #
            # Only ``ask_respond`` carries them: a revision is text-only (design
            # D5 — an answer's images are immutable once sent) and a decline or a
            # dismissal has nothing to attach, so on those ops the key is a
            # refusal rather than a field to ignore.
            images = frame["images"]
            if op != "ask_respond":
                if images:
                    raise ValueError(f"{op} does not carry images")
                images = []
            if not isinstance(images, list):
                raise ValueError("images must be a list of image objects")
            answered = frame.get("answers") or {}
            for image in images:
                if not isinstance(image, dict):
                    raise ValueError("images must be a list of image objects")
                qid = image.get("question_id")
                if not isinstance(qid, str) or not qid:
                    raise ValueError("every image needs a string question_id")
                if qid not in answered:
                    raise ValueError("every image must name a question the answers body answers")
    elif op in ("slash", "slash_result"):
        if not isinstance(frame.get("command"), str) or not frame["command"]:
            raise ValueError("command must be a non-empty string")
        if not isinstance(frame.get("args"), str):
            raise ValueError("args must be a string")
    elif op == "credential":
        # The one op that carries a SECRET (``value``, store only). Typed here
        # so a non-string value is refused rather than coerced by ``str()`` at
        # the dispatch and stored as its repr (review round 1, N2). The value
        # is never inspected beyond its type.
        if not isinstance(frame.get("action"), str) or not frame["action"]:
            raise ValueError("action must be a non-empty string")
        if not isinstance(frame.get("key", ""), str):
            raise ValueError("key must be a string")
        if not isinstance(frame.get("value", ""), str):
            raise ValueError("value must be a string")
    elif op == "variables":
        # Session code memory. Validated even though it carries no SECRET, for
        # the converse reason ``credential`` is: this op WRITES into the owner's
        # live interpreter namespace, so a coerced non-string would be stored as
        # its repr and a non-string key would reach a dict lookup the addressing
        # rules were written against. The action is checked against the four
        # verbs here rather than being defaulted, because an unknown action
        # silently resolving to a write is a wrong-semantics bug on the one op
        # that mutates user state.
        if frame.get("action") not in ("list", "set", "update", "delete"):
            raise ValueError("action must be list, set, update or delete")
        for name in ("key", "value", "type"):
            if not isinstance(frame.get(name, ""), str):
                raise ValueError(f"{name} must be a string")
    elif op == "register_secret_redaction":
        # The other op that carries a secret's value, and it carries ONLY that:
        # the value has one named home and one consumer (the owner's redactor).
        # Typed so a non-string is refused rather than coerced to its repr and
        # registered as a redaction that would never match the real secret.
        if not isinstance(frame.get("value"), str):
            raise ValueError("value must be a string")
    elif op == "adopt_aside":
        messages = frame.get("messages")
        if not isinstance(messages, list) or not all(isinstance(item, dict) for item in messages):
            raise ValueError("messages must be a list of message objects")
    elif op == "recall_steer":
        # v4: a follower unsending a queued steer names the message identity it
        # queued (the ContinuationCommand id that became the Message id). The
        # runtime matches by id in its steering queue; a drained or unknown id is
        # an ordinary "no longer queued" error, never a crash.
        if not isinstance(frame.get("command_id"), str) or not frame["command_id"]:
            raise ValueError("command_id must be a non-empty string")
    elif op == "peer_message":
        # Cross-session hand-off from another local lop process (`lop send`).
        # Only the body is load-bearing; the sender identity is advisory (it
        # feeds the cross-session indicator) so an older/leaner sender that
        # omits it still delivers, just less labelled. Do NOT bump
        # PROTOCOL_VERSION for this op: it is purely additive, and an OLD
        # registrant that predates it answers "unknown op" gracefully (see the
        # PROTOCOL_VERSION note above) — the bump is only load-bearing when an
        # old client must refuse a new registrant, which is the opposite risk.
        text = frame.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        mode = frame.get("mode", "mailbox")
        if mode not in ("mailbox", "steer"):
            raise ValueError("mode must be 'mailbox' or 'steer'")
        if "wake" in frame and not isinstance(frame.get("wake"), bool):
            raise ValueError("wake must be a boolean")
        sender = frame.get("sender", {})
        if not isinstance(sender, dict):
            raise ValueError("sender must be an object")
    elif op == "rehome_if_current":
        # A sign-in moving THIS session off an unreachable model, compare-and-set
        # style: ``expected`` is the selector the caller believes is selected, and
        # the owner refuses unless it still is (see
        # ``ServingSessionHandle.rehome_if_current``). SHAPE only here: whether
        # the pair is servable, whether the old provider is still stranded and
        # whether the conversation is idle are all the receiving handle's
        # questions, because only it can see its own store and its own work.
        #
        # A NEW op rather than a ``set_model`` with extra fields, for the reason
        # ``peer_set_model`` gives above: every runtime already knows ``set_model``
        # and would apply it unguarded and uninspected, while an unknown op fails
        # closed — an older runtime answers `unknown op`, which the caller reads
        # as "this session cannot be re-homed" and reports as zero moved
        # sessions. Additive; no PROTOCOL_VERSION bump.
        for name in ("expected", "provider"):
            value = frame.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        model_id = frame.get("model_id")
        # Empty is an intentional omission; a missing field or whitespace is
        # still malformed. Older runtimes reject empty rather than mis-pin it.
        if not isinstance(model_id, str) or (model_id and not model_id.strip()):
            raise ValueError("model_id must be a model ID or an empty string")
    elif op == "peer_set_model":
        # Another local lop session switching THIS one's model (`send model=` /
        # `lop model`). SHAPE only: whether the pair is servable is the
        # receiving handle's question (`validate_model_selection` against this
        # session's own config and credentials), because a sender that may run
        # under a different config dir cannot answer it. A new op rather than
        # `set_model` so an OLD registrant fails closed with `unknown op` instead
        # of applying an unvalidated, unaudited switch. Additive; no
        # PROTOCOL_VERSION bump, for the reason `peer_message` gives above.
        for name in ("provider", "model_id"):
            value = frame.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        sender = frame.get("sender", {})
        if not isinstance(sender, dict):
            raise ValueError("sender must be an object")
    elif op == "job_cancel":
        # The background-job rail's control (video programme §2.2): cancel ONE
        # job by its own id — the one `jobs` prints. SHAPE only here: whether
        # the id names anything, and whether the job has already settled, are
        # the receiving runtime's questions (it holds the job table). Typed
        # here so an empty or non-string id is refused at the wire rather
        # than forwarded to a lookup for "".
        if not isinstance(frame.get("job_id"), str) or not frame["job_id"]:
            raise ValueError("job_id must be a non-empty string")
    elif op in CHILD_OPS:
        _validate_child_op(op, frame)


def validate_signature_fields(frame: dict[str, Any]) -> None:
    """Shape-check the operator/device signature fields wherever they appear.

    Its own function because an ask answer is checked with it BEFORE the frame is:
    there an unusable proof is dropped and the answer sent on
    (``daemon._weigh_signature``), where every other op is refused.
    """
    # THE SIGNATURE FIELDS (revision 2). Same treatment as ``operator_cap`` and for
    # the same reason — a credential that reaches the seam untyped is a credential
    # the seam has to defend against — but validated WHERE THEY APPEAR rather than
    # only on the ops that read them, because these three travel together and a
    # client that sends one without the others has a bug worth naming: the seam
    # would otherwise answer with a generic authority refusal and hide it.
    #
    # SHAPE ONLY, and deliberately loose where the value's length is variable:
    # an ES256 signature is DER, so its hex length moves with the leading bytes
    # of each integer, and a validator that pinned it would refuse valid
    # signatures from some signers. The bound that matters is enforced at the
    # verifier (``verify.MAX_SIGNATURE_BYTES``), which is the only place that
    # knows what a signature is.
    if "operator_sig" in frame:
        signature = frame.get("operator_sig")
        if not isinstance(signature, str) or len(signature) > 160 or len(signature) % 2:
            raise ValueError("operator_sig must be a hex string")
        try:
            bytes.fromhex(signature)
        except ValueError as exc:
            raise ValueError("operator_sig must be a hex string") from exc
    if "operator_key_id" in frame:
        # ``is_operator_key_id``, NOT the nonce's shape: the key id is a truncated
        # digest (32 hex characters) while a nonce/salt/proof is a full 32-byte
        # value (64). The nonce's rule here rejected every signature the relay
        # carried before the runtime ever saw it (stage D, found by the phone
        # e2e cell) — the raw-socket path does not run through this validator,
        # which is why nothing caught it sooner.
        if not is_operator_key_id(frame.get("operator_key_id")):
            raise ValueError("operator_key_id must be a hex string")
    if "operator_cert" in frame:
        certificate = frame.get("operator_cert")
        if not isinstance(certificate, str) or not certificate or len(certificate) > 4096:
            raise ValueError("operator_cert must be a bounded string")
    if "operator_window_cert" in frame:
        # The anchor-signed WindowGrant admitting a local non-presence window
        # key (`verify.MAX_WINDOW_CERT_BYTES`, mirrored like operator_cert's
        # literal 4096 to keep types.py off operator's import graph). Shape only.
        window_cert = frame.get("operator_window_cert")
        if not isinstance(window_cert, str) or not window_cert or len(window_cert) > 4096:
            raise ValueError("operator_window_cert must be a bounded string")


# ---------------------------------------------------------------------------
# Control frames (daemon <-> runtime socket)
# ---------------------------------------------------------------------------

# Requests the daemon may send. Kept as Literal aliases rather than enums so
# frames stay plain dicts — json.loads output needs no decoding step.
ControlOp = Literal[
    "prompt",  # {command_id, text, images?} — durable idempotent user turn
    "steer",  # {command_id, text, images?} — idempotent mid-turn injection
    "abort",  # {} — the stop button; never kills the session
    # The supervised-agent counterpart of ``abort``, and the reason both exist.
    # ``abort`` fires the turn's AbortSignal immediately, cancelling the running
    # tool task — right for a human at a keyboard, who wants it to stop NOW and
    # can see and repair whatever was left half-done. A machine supervisor has
    # neither of those: its agent's tools push commits, open merge requests and
    # write rows, and a cut mid-``git push`` leaves damage nobody is watching
    # for. ``cancel`` defaults to the boundary-respecting mode, which lands
    # after the in-flight tool batch has produced its results and before the
    # next model request is spent (``Session.request_graceful_cancel``).
    # ``mode: "immediate"`` is the explicit opt-in to ``abort`` semantics, so a
    # caller only cuts a tool in half by asking for it in those words.
    "cancel",  # {mode?: graceful|immediate}
    # Both switches also take {defer_ok?: true, request_id?: str}: with
    # ``defer_ok`` a current runtime acks ``queued`` at once, before the switch
    # (or any refusal) runs, and the outcome arrives on the projection's
    # ``settings_results`` keyed by ``request_id`` (see
    # ``server._run_deferrable_switch``). Additive: an older runtime ignores
    # both and answers when the switch lands.
    "set_model",  # {provider, model_id} — the model sheet's choice
    "set_effort",  # {effort} — one rung from the model's ladder
    # A sign-in moving a session off a model whose provider has no credential:
    # {expected, provider, model_id}, applied only if the selection has not moved
    # and the session is idle. Additive like `peer_set_model` — an old runtime
    # answers unknown-op and the caller reports zero re-homed sessions.
    "rehome_if_current",
    "slash",  # {command, args} — execute a TUI slash command
    "complete_aside",  # {turns, aside_instruction?: false} — off-record request
    "new_conversation",  # {} — the TUI's /new
    "resume_session",  # {session_id} — rebind the runtime to another transcript
    "profile_action_status",  # read-only, bound receipt identity; no inverse values
    "approval_answer",  # {request_id, approved, remember}
    # {request_id, value} — the LEGACY per-question answer. For one release it
    # also carries a mirrored queued ask's synthetic id ``"<ask_id>.<qidx>"``,
    # which the runtime maps onto the whole-ask queue (design §4, legacy
    # mirror), so an old client's tap still resolves.
    "ask_answer",  # {request_id, value}
    # The QUEUED-ASK family (design §2.4). Additive, so NO ``PROTOCOL_VERSION``
    # bump for the same reason ``peer_message`` gives: an OLD registrant answers
    # ``error: unknown op`` gracefully, which the surfaces render as "this
    # session's runtime predates queued asks". ``ask_respond`` is atomic per ask
    # (whole-ask answers), ``ask_decline`` is the explicit no/decide-yourself,
    # and ``ask_dismiss`` is a view-only removal that asks the model nothing (it
    # can still deliver the deadline notice the ask never got — design §14).
    "ask_respond",  # {ask_id, answers: {qid: [str]}, by?}
    # ``ask_revise`` is the ONE sanctioned exception to the one-way answer rule
    # (design §10, #1936): the same atomic body, said as a CHANGE OF MIND rather
    # than a repeat tap. A separate op rather than a flag, because the intent has
    # to be explicit — no layer may infer a revision by comparing values — and a
    # separate op is also what makes it fail closed on an old runtime.
    "ask_revise",  # {ask_id, answers: {qid: [str]}, by?}
    "ask_decline",  # {ask_id, by?}
    "ask_dismiss",  # {ask_id, by?, reason?}
    "snapshot",  # {} — ask for a fresh welcome-equivalent projection
    "ping",  # {} — liveness probe; answered with {"op": "ack", ...}
    # v2 (attach + reaping): phone SSE subscriber transitions, daemon ->
    # registrant. "watch" = a phone just started following this session;
    # "unwatch" = the last phone left. The child's self-reaper counts these
    # to know whether a front end still holds the session. Additive on the
    # wire: an OLD registrant answers `error: unknown op`, which the daemon
    # tolerates (fire-and-forget), so a mixed-version machine keeps working.
    "watch",  # {} — a phone SSE subscriber appeared for this session
    "unwatch",  # {} — the last phone SSE subscriber left
    # v4 (full-TUI attach): unsend one queued steering message by identity.
    # Follower Esc-recall parity — the TUI matches queue contents by the
    # Message id it queued, and the runtime recalls exactly that entry.
    "recall_steer",  # {command_id}
    # Peer-to-peer session messaging (`lop send`): a short-lived sender process
    # from ANOTHER local lop session hands a message to this one. Additive; no
    # PROTOCOL_VERSION bump (see validate_control_frame + the version note).
    "peer_message",  # {text, mode: mailbox|steer, wake?, sender?}
    # A peer switching this session's model: validated, applied through the
    # host's own switch, read back, and audited with a peer card on the target.
    # Additive like peer_message; an old runtime answers unknown-op and the
    # sender reports that nothing changed.
    "peer_set_model",  # {provider, model_id, sender?}
    # The graceful rung of the kill switch (`lop stop` / `/stop`): deny parked
    # gates, abort the turn, dispose the session, release the lease, unpublish
    # the record, exit. Additive like peer_message — an old runtime answers
    # unknown-op and the stop ladder proceeds to identity-confirmed SIGTERM,
    # which old runtimes already honour, so no version bump and no split-brain.
    "stop",  # {}
    # A viewer that engaged a runtime at mount and is leaving without having
    # used it offers the runtime back. The RUNTIME decides: it stops only if
    # nothing durable ever happened in the session and no other attach
    # client is connected, and answers "kept: …" otherwise. Additive like
    # `stop` — an old runtime answers unknown-op, the viewer logs it, and the
    # residency drain reaps the runtime seconds later as it always did.
    "retire_if_pristine",  # {} — ack detail is "retired" or "kept: <why>"
    # Session code memory (the desktop canvas's "Code memory" panel): the
    # list/set/update/delete verbs over the owner's LIVE eval-kernel namespace.
    # `update` is a sibling of `set` rather than a mode field because only the
    # owner can see the namespace, and "create over an existing key" (409)
    # versus "update a missing key" (404) are refusals it must be told apart.
    # Additive like `peer_message`/`stop`: an OLD registrant answers `unknown
    # op`, which the viewer reports to the panel as `unsupported` — its own
    # sentence, distinct from "this chat has no code memory yet".
    "variables",  # {action: list|set|update|delete, key, value, type}
    # The background-job rail's ONE mechanism: cancel ONE background job by
    # id (the video programme's post-turn rail; design §2.2, contract §4.1).
    # It lands on the SAME engine call `jobs op='cancel'` makes
    # (``AsyncJobManager.cancel``) rather than a second cancel mechanism —
    # the relay mounts no rendered control in v1, and the op exists so the
    # first phone carrier and delegated surfaces can ride it. Additive like
    # the ask ops: an OLD registrant answers `unknown op` gracefully — no
    # ``PROTOCOL_VERSION`` bump.
    "job_cancel",  # {job_id}
    # The operator→subagent family (docs/SUBAGENT_COMPOSER.md §3.3): message,
    # re-model, recall, pause and inspect ONE child by job id, on the PARENT
    # runtime. Job-addressed like `job_cancel`, implemented once in
    # `SubagentComms`, reached by every surface through this wire. Additive:
    # an OLD registrant answers `unknown op`, which each client renders as
    # "this session's runtime predates subagent messaging".
    # {job_id, command_id, text, images?, files?, audio?, delivery?, resume?, model?}
    "child_input",
    "child_set_model",  # {job_id, provider?, model_id?, effort?}
    "child_recall",  # {job_id, command_id}
    "child_pause",  # {job_id, reason?}
    "child_status",  # {job_id} -> result payload
]

# Events the registrant streams to the daemon.
EventOp = Literal[
    "welcome",  # full projection, first frame after auth
    "projection",  # full projection repaint (the only push form — no deltas)
    "ack",  # {req, detail} — a request landed
    "error",  # {req, message} — a request was rejected/failed
    # v4, event-subscribed attach clients ONLY (never the daemon): the session
    # runtime's raw AgentEvent stream, serialized with model_dump(mode="json").
    # Fidelity by construction — the follower renders the same events the
    # runtime's own EventController consumes, so nothing is inverse-folded.
    "event",  # {data: <AgentEvent dump>}
    "frontend_sync",  # v5 attach-only atomic FrontendSessionState snapshot
    "frontend_update",  # v5 attach-only ordered state replacement
]


# ---------------------------------------------------------------------------
# Web payloads (daemon -> phone projection)
# ---------------------------------------------------------------------------

#: Transcript entries are the folded render model, mirroring the TUI's own
#: rows: user/assistant text, one line per tool call, notices. ``details``
#: carries the expand-on-tap payload (args, output, diff) so a collapsed row
#: is one line and an expanded one needs no round trip.
EntryKind = Literal[
    "user",
    "assistant",
    "tool",
    "notice",
    "steer",
    "compaction",
    "parent_message",
    "subagent_message",
    # An inbound message from another local lop session (`lop send`). Rendered
    # as a distinct cross-session card, never as the user's own turn.
    "peer_message",
    # The model's own PRIVATE reasoning, streamed while it thinks. Transient by
    # construction: it never joins the durable transcript, so this row is gone
    # after the next sync and must not be rendered as, or folded into, the
    # assistant's answer. A client that does not know this kind renders it
    # through its unknown-kind path, which is exactly what it rendered before
    # the runtime emitted reasoning at all.
    "reasoning",
    # A queued ask SETTLING (design docs/design/ask-nonblocking.md §4): one row
    # per answer, late answer or decline — ``details.status`` says which — and
    # one row for the deadline that passed with nobody answering. They are
    # distinct kinds rather than a generic notice because a client must be able
    # to key an affordance on them (the timed-out ask stays answerable) and
    # because the shared text already distinguishes them. A client that does not
    # know the kind renders nothing new, which is exactly what it rendered
    # before the queue existed.
    "ask_response",
    "ask_timeout",
]

ToolState = Literal["composing", "queued", "running", "done", "failed", "interrupted"]

SubagentStatus = Literal["running", "completed", "failed", "cancelled", "parked", "queued"]

TodoStatus = Literal["pending", "done", "blocked", "dropped"]


class ProviderRecoveryDetails(TypedDict, total=False):
    """Structured provider-error recovery affordance on a transcript notice."""

    switch_model: bool
    kind: str
    provider: str


@dataclass
class TranscriptEntry:
    """One renderable transcript row, pre-folded for the phone."""

    id: str
    kind: EntryKind
    text: str = ""
    # tool rows
    tool_call_id: str = ""
    tool_name: str = ""
    # NOT "done". A row whose state nobody set is a call nobody has seen
    # return, and defaulting to success ASSERTS an outcome that was never
    # observed — an unanswered call rendered ✓ while the TUI showed it
    # interrupted. This is the same class as the three shipped duration bugs:
    # one path silently defaulting where another is explicit. Every path that
    # knows the real state sets it (composing/queued/running on the live events,
    # done/failed when a result pairs), so the default is only ever read by a
    # row that genuinely has no outcome.
    #
    # `queued` is the state the compose family was missing: the model stopped
    # writing the call (the producer's terminal `dictation_complete` frame) and
    # nothing has started it — it is waiting behind a sibling's execution group,
    # or for a group the turn never reached. It is distinct from `composing`
    # (which claims the model is still dictating) and from `running` (which
    # claims execution), and before it existed the phone kept saying
    # "dictating <tool>" for the whole of a long sibling's run.
    tool_state: ToolState = "interrupted"
    summary: str = ""  # the one-line args summary (compacted path etc.)
    intent: str = ""  # the model's own narration, when it gave one
    diff_added: int = 0
    diff_removed: int = 0
    elapsed_s: float = 0.0
    error: str = ""
    details: dict[str, Any] = field(default_factory=dict)  # expand payload
    # Lightweight REFERENCES, not bytes: ``{"index": int, "mime_type": str}``
    # plus an optional ``name`` for assistant photos. The bytes are fetched
    # lazily from ``/api/sessions/{pid}/image?entry=<id>&i=<index>`` (which
    # reads them from the on-disk transcript), NEVER inlined here — a
    # projection repaint fires on every streaming token, and a few hundred KB
    # of base64 re-sent per token would swamp the SSE. ``id`` is the message
    # id the endpoint resolves against.
    images: list[dict[str, Any]] = field(default_factory=list)
    # Video attachments, as lightweight REFERENCES not bytes — the parallel
    # family to ``images`` with its OWN index space (a video artifact never
    # shifts an image index and vice versa; each family's walk is the whole
    # contract with its endpoint). Each is ``{"index": int, "mime_type":
    # str, "duration_s": float | None}``; the bytes are fetched lazily from
    # ``/api/sessions/{pid}/attachment?entry=<id>&i=<index>&kind=video`` —
    # which is the one Range-capable route, because phone Safari will not
    # play a <video> served as a full-body 200. ``duration_s`` rides only
    # when the artifact carried one (absence renders reduced, never a
    # synthesized zero).
    videos: list[dict[str, Any]] = field(default_factory=list)
    # Retained input documents, with a family-specific index like images and
    # videos. No origin/stored path or digest grants byte access: the session
    # attachment route resolves this row+index at its owner. Sparse on wire so
    # ordinary rows and older readers keep their existing byte-shaped contract.
    files: list[dict[str, Any]] = field(default_factory=list)
    # assistant rows stream: ``final`` flips true on message_end
    final: bool = True
    # Settled streaming is not the same as complete representation: transport
    # caps can replace this row with a prefix while preserving its message ID.
    text_complete: bool = True
    # --- CONDENSATION FACTS (sparse; see ``to_json``) ---------------------
    #
    # These four are what the CLIENT's condensation model reads and this wire
    # could not answer (docs/design/relay-condensation.md, gaps G2/G3/G5/G6):
    #
    # ``stop_reason`` - the provider's own declaration on an assistant row
    # (``toolUse`` / ``stop`` / ``refusal``). The plan's "a turn is settled"
    # rules read it: without it the lead-in frame - prose that settles a moment
    # before its own tool row paints - reads as a CLOSE, so a cycle condenses and
    # then un-condenses when the call arrives. That flip is what the desktop's
    # ``settledCloseOf`` exists to prevent.
    #
    # ``calls_tools`` - the assistant row carries its own tool calls. It cannot
    # be derived client-side: live tool ids are ``tc-<call>`` while durable ids
    # are ``<msg>:<call>``, so prefix matching fails on exactly the rows a
    # reconnect re-keys, and the fold legitimately drops some call rows (quiet,
    # hidden ``send``, diverted asks), so "a tool row follows" is wrong too.
    #
    # ``custom_type`` - the verbatim ``custom_type`` of the ``CustomMessage`` a
    # notice row was folded from (``job_result``, ``monitor_prompt``,
    # ``hub_message``, ``wake_prompt``, ``session_incident``, ...). It is the
    # receipt family: without it a wall of job results never folds and cannot
    # open a cycle.
    #
    # ``terminal`` - this notice ENDS the turn (the ``:stop`` notice, an
    # ``AgentEndEvent.error`` notice, a session incident). An explicit flag, not
    # a severity heuristic: ``compaction_refused`` is error-level and is not
    # terminal.
    #
    # TOP LEVEL, not in ``details``, because ``details`` is what the frame cap
    # drops first (tier 3 sets it to ``{}``) and a fact the client needs on every
    # repaint must survive that. SPARSE on the wire (``to_json``), because a
    # capped frame is 700 KB and these are absent on most rows.
    #
    # BACK-COMPAT, both directions. An older client ignores keys it does not
    # know (``_projection_from_json`` keeps only declared fields), so a new
    # daemon talking to an old bundle degrades to today's behaviour. A new client
    # reading an older daemon sees the defaults below, which is the desktop's own
    # "unknown is absent" rule.
    stop_reason: str = ""
    calls_tools: bool = False
    custom_type: str = ""
    terminal: bool = False
    # Sparse execution-invocation boundary stamp: ``True`` only on the first
    # paintable work/trigger row of a new wake, scheduled task, peer, monitor,
    # or job invocation (derived from journal ``attention_started``, stripped
    # ``no_reply``, or live ``AgentStartEvent`` / idle delivery). Omitted on the
    # wire when False so non-opening rows stay byte-identical.
    invocation_start: bool = False
    # An Ask summary selected from the whole uncompressed argument list.
    # False opts out of question captions; absent means an older/unknown row.
    # Like summary, this must survive a frame cap dropping expansion details.
    ask_caption_safe: bool | None = None
    # The branch's first own user row. Keep this out of details (dropped
    # under frame pressure) and out of the prompt, which must copy verbatim.
    fork_point: bool = False
    # Durable replay keeps the marked source beside the display row. It is
    # never an ordinary row field on the wire; only negotiated overlays use it.
    _inline_ui_source: str | None = field(default=None, repr=False, compare=False)

    def to_json(self) -> dict[str, Any]:
        # Explicit dict literal rather than ``asdict``: eliminates recursive
        # deep-copying of multi-kilobyte ``details`` payloads on every 30 Hz
        # repaint while keeping shallow container copies so downstream frame
        # capping cannot mutate the source row.
        data: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "tool_state": self.tool_state,
            "summary": self.summary,
            "intent": self.intent,
            "diff_added": self.diff_added,
            "diff_removed": self.diff_removed,
            "elapsed_s": self.elapsed_s,
            "error": self.error,
            "details": (
                {
                    **self.details,
                    **(
                        {"provider_recovery": dict(self.details["provider_recovery"])}
                        if isinstance(self.details.get("provider_recovery"), dict)
                        else {}
                    ),
                }
                if self.details
                else {}
            ),
            "images": [dict(item) for item in self.images] if self.images else [],
            "videos": [dict(item) for item in self.videos] if self.videos else [],
        }
        if self.files:
            data["files"] = [dict(item) for item in self.files]
        data["final"] = self.final
        data["text_complete"] = self.text_complete
        # SPARSE: each condensation fact goes out only when it differs from its
        # default. The fields are defaulted-and-omitted rather than
        # ``None``-valued because every reader's rule is "unknown is absent",
        # and a key that is always present but empty is the same absence with
        # 75 bytes of wire cost per row on every repaint.
        if self.stop_reason:
            data["stop_reason"] = self.stop_reason
        if self.calls_tools:
            data["calls_tools"] = self.calls_tools
        if self.custom_type:
            data["custom_type"] = self.custom_type
        if self.terminal:
            data["terminal"] = self.terminal
        if self.invocation_start:
            data["invocation_start"] = self.invocation_start
        if self.kind == "user" and self.fork_point is True:
            data["fork_point"] = True
        if self.ask_caption_safe is not None:
            data["ask_caption_safe"] = self.ask_caption_safe
        return data


@dataclass
class TodoItem:
    text: str
    status: TodoStatus = "pending"
    reason: str = ""
    active: bool = False

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"text": self.text, "status": self.status, "reason": self.reason}
        # Old frames and unselected items keep their exact shape. Never turn a
        # stale flag on a resolved item into a running step on another device.
        if self.status == "pending" and self.active is True:
            data["active"] = True
        return data


#: The name the tool store gives a flat/implicit list — one phase called
#: ``"Todos"`` (``builtin._IMPLICIT_PHASE``). Duplicated here rather than
#: imported so the wire types stay free of a tools dependency; the coupling is
#: that a projection with EXACTLY this one phase renders headerless, mirroring
#: the TUI's flat-list back-compat rule. Keep in sync with the builtin.
IMPLICIT_TODO_PHASE = "Todos"


@dataclass
class TodoPhase:
    """One named group of todos — the TUI's phase model on the wire.

    A single implicit ``"Todos"`` phase (``IMPLICIT_TODO_PHASE``) is how a
    legacy flat list is carried, and the front-end drops the header for that
    lone-phase case so it renders identically to the pre-phase flat list."""

    name: str
    items: list[TodoItem] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "items": [item.to_json() for item in self.items]}


@dataclass
class SubagentRow:
    """One row of the subagent roster — the TUI panel's shape."""

    job_id: str
    label: str
    agent: str = "task"
    status: SubagentStatus = "running"
    progress: str = ""  # latest step line while running
    #: The child's age, or ``None`` when this roster has NO age for it.
    #:
    #: ``None`` is not the same state as ``0.0``, and the drill-in's clock must
    #: tell them apart (design round 3, D8): the roster computes an age only for
    #: a child whose job row carries a start (``harness/comms.py``:
    #: ``age = (now - started) if started else None``), so a live child with no
    #: ``start_time`` arrives here at 0.0 — indistinguishable, for a plain float,
    #: from a child that began this instant. The phone then painted ``0s``
    #: counting up from its own mount where the TUI withholds the number
    #: (``transcript.py``: "the number is withheld rather than invented —
    #: ``clock=False``"), and the drill-in — which renders it through the same
    #: ``WorkingLine`` gate as the band — lost its withholding path entirely.
    #: Same discipline as ``activity_started_s``: a nullable number, absent when
    #: unknown.
    elapsed_s: float | None = None
    model_label: str = ""
    #: True while this child is off the pin its launch resolved: the phone's
    #: roster row paints its fallback line from THIS rather than parsing the
    #: badge prose back out of ``model_label`` — the two are written by one
    #: comparison in ``projection.py`` and cannot disagree. Additive on the
    #: wire; an absent value must read as False ("no substitution"), which is
    #: exactly the historical behaviour for a row that never had one.
    model_fallback: bool = False
    result_text: str = ""  # settled outcome, one line
    error_text: str = ""
    parent_job_id: str | None = None
    session_id: str | None = None
    prompt: str = ""
    launch_message_id: str = ""
    effort: str = ""
    ancestors: list[str] = field(default_factory=list)
    ancestor_ids: list[str] = field(default_factory=list)
    child_ids: list[str] = field(default_factory=list)
    peer_ids: list[str] = field(default_factory=list)
    transcript: list[TranscriptEntry] = field(default_factory=list)
    todos: list[TodoPhase] = field(default_factory=list)
    activity: str = ""
    #: The subagent composer's live facts (docs/SUBAGENT_COMPOSER.md §3.5),
    #: additive so an older phone ignores them. ``transcript_seq`` is the
    #: child's retained-event count — the phone refetches the child page when
    #: it or ``status`` moves instead of opening a second SSE route;
    #: ``input_ready`` is "live or pending: a send lands without ``resume``".
    transcript_seq: int = 0
    streaming: bool = False
    queued_steers: int = 0
    input_ready: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "label": self.label,
            "agent": self.agent,
            "status": self.status,
            "progress": self.progress,
            "elapsed_s": self.elapsed_s,
            "model_label": self.model_label,
            "model_fallback": self.model_fallback,
            "result_text": self.result_text,
            "error_text": self.error_text,
            "parent_job_id": self.parent_job_id,
            "session_id": self.session_id,
            "prompt": self.prompt,
            "launch_message_id": self.launch_message_id,
            "effort": self.effort,
            "ancestors": list(self.ancestors),
            "ancestor_ids": list(self.ancestor_ids),
            "child_ids": list(self.child_ids),
            "peer_ids": list(self.peer_ids),
            "transcript": [asdict(row) for row in self.transcript] if self.transcript else [],
            "todos": [phase.to_json() for phase in self.todos] if self.todos else [],
            "activity": self.activity,
            "transcript_seq": self.transcript_seq,
            "streaming": self.streaming,
            "queued_steers": self.queued_steers,
            "input_ready": self.input_ready,
        }


@dataclass
class AskOptionWire:
    """One selectable answer on an ``ask`` question, as it crosses the wire.

    The phone needs the SAME information the terminal picker shows: the label
    AND the one-line consequence under it (``AskOption.description``), because
    ``ask`` exists for consequential either/or decisions and dropping the
    description makes the remote user answer a materially thinner question
    (UX round 1, U3). A dataclass rather than a bare string so ``asdict``
    serializes it to ``{"label", "description"}`` — JSON-serializable, unlike
    the pydantic ``AskOption`` the harness uses (which ``asdict`` would leave
    as an object ``json.dumps`` cannot encode; that crash is what the label-only
    projection originally worked around)."""

    label: str
    description: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"label": self.label, "description": self.description}


@dataclass
class PendingAskWire:
    """One queued ask on the phone wire (design §4, frozen).

    The mobile twin of ``session.frontend_state.PendingAskState`` — the same
    frozen shape, because the phone and the desktop app must not be told about
    one ask in two vocabularies. ``questions`` stays a list of plain dicts (the
    log stores plain dicts and the wire carries the FULL question so a client
    can draw a picker without re-deriving the ask), and ``answers`` holds secret
    answers as KEYS ONLY — the value never leaves the session's memory store.
    """

    ask_id: str = ""
    created_at: int = 0
    expires_at: int = 0
    timeout_s: int = 0
    urgent: bool = False
    status: str = "open"
    delivered: bool = False
    questions: list[dict[str, Any]] = field(default_factory=list)
    answers: dict[str, list[str]] | None = None
    answered_by: dict[str, Any] | None = None
    answered_at: int | None = None
    #: WHY and WHEN an ask was dismissed (SA-D8, design §17), carried on the ROW
    #: because the desktop and the phone read rows, not sessions. ``dismissed_at``
    #: is the stamp the shared visibility rule reads (``asks.store.dismissed_hidden``:
    #: before the deadline keeps a settled receipt, at or after it leaves), and
    #: ``dismissed_reason`` is the operator's own word (``moot`` |
    #: ``answered_in_chat``). Absent on every other status, and ``to_json`` drops
    #: ``None``, so a non-dismissed row is byte-identical to what every build
    #: before these fields sent.
    dismissed_at: int | None = None
    dismissed_reason: str | None = None
    #: Refs to the images attached to the answer (``{qid: [{"attachment",
    #: "mime_type", "bytes"}]}``); never bytes. Absent for a text-only ask --
    #: ``to_json`` drops ``None`` -- so the phone wire is unchanged for them.
    attachments: dict[str, list[dict[str, Any]]] | None = None
    #: Question ids the LEGACY incremental path (design §4, A2 addendum) has
    #: already taken in THIS runtime for a still-open ask. They are not settled
    #: answers — the log holds none of them until the last question lands — and
    #: they exist so the mirrored card advances to the next question between an
    #: old client's taps. Absent on every ask answered the atomic way.
    draft_question_ids: list[str] | None = None
    #: THE ASK CARD'S CONTEXT LINE (SA-D7, design §15): operator messages admitted
    #: since this ask was raised, and the latest one's time (ms). ``None`` when the
    #: writing runtime could not count them (an older runtime, an ask older than
    #: its window, a session with no operator message yet), and ``to_json`` drops
    #: ``None`` — so an uncountable ask's wire row is byte-identical to what every
    #: build before this field sent. A zero IS sent: it states that the ask is
    #: newer than every message, and the card draws no line for it either way.
    user_messages_since: int | None = None
    last_user_message_at: int | None = None

    def to_json(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass
class PendingRequest:
    """An approval gate or ask dialog waiting on the user — the phone's
    highest-priority render (branding.md §7: a question for the user is the
    most prominent thing on screen)."""

    request_id: str
    kind: Literal["approval", "ask"]
    title: str
    detail: str = ""
    # Ask pickers; empty means a free-text/secret paste field. Objects, not
    # bare labels, so the phone can render each option's consequence line the
    # same way the terminal does (U3).
    options: list[AskOptionWire] = field(default_factory=list)
    # True when this ask requests a credential (``AskQuestion.secret``): the
    # phone must render a MASKED paste field with a "not stored in transcript"
    # affordance rather than a plain text box (D1/U2). The secret VALUE still
    # never rides the projection — only this flag does.
    secret: bool = False
    # Position of the CURRENT question within a multi-question ask, so the phone
    # can show "Question 1 of 2" the way the terminal header does and the user
    # knows more questions follow (U1). ``question_total`` is 1 for the common
    # single-question ask.
    question_index: int = 0
    question_total: int = 1
    # Index of the preselected option in the ALREADY-HOISTED ``options`` above.
    # ``AskQuestion._shape`` rotates the recommended option to index 0 and sets
    # this to 0, so on a normalised question it is ``0`` or ``None``. It indexes
    # ``options`` AS CARRIED, not the model's authored order — a consumer must
    # not re-sort ``options`` and keep this value. The phone has no
    # ``recommended`` concept yet and ignores the key; position is still its
    # only channel, which is why the hoist stays.
    #
    # The DEFAULT is load-bearing, not style: inbound reconstruction below
    # filters to known field names and calls ``PendingRequest(**pending_kwargs)``,
    # so a NEW viewer reading an OLD payload gets a dict with neither key. A
    # field without a default would raise TypeError there and turn a cosmetic
    # version skew into a crashed ask card.
    recommended: int | None = None
    # The ``AskQuestion.persist`` intent for a ``secret=True`` ask: save the
    # credential to the operator's encrypted long-term store, not only session
    # memory. The flag rides; the credential VALUE never does, same rule as
    # ``secret``. Defaulted for the same version-skew reason as ``recommended``.
    persist: bool = False
    # The approval rule in force when this gate was raised, and where it came
    # from (``session`` = the conversation's own record, ``global`` = the file,
    # ``pin`` = a --yolo start). The phone and desktop need BOTH halves to show
    # "Ask — session override; global Auto": the mode alone cannot say which
    # precedence rung won, and a surface that re-derives it from config.yml is
    # wrong exactly when the operator set a per-conversation mode. Empty on an
    # ask card, and on a payload from an older runtime — defaulted for the same
    # version-skew reason as ``recommended``.
    approval_mode: str = ""
    approval_provenance: str = ""
    #: The machine default the mode outranks (``ask``/``auto``), or ``""`` when
    #: the publisher cannot state it. Kept separate from ``approval_mode``
    #: because a session override and the file can hold the same word, and a
    #: viewer that derives "the other one" is wrong exactly then (U4).
    approval_global_mode: str = ""
    #: Team Bridge taint (``harness/bridge_egress.py``, team-bridge-egress.md: "Cards"). Host-set,
    #: never derived from the title. ``bridge_latched``: the conversation holds
    #: Team Bridge content, so this card is Allow/Deny only and no mode change
    #: or background approval may answer it (``requires_person``); a surface
    #: must not offer a one-press auto escape on it. ``taint_raised``: the
    #: taint seam is what made this call ask. Defaulted False for the same
    #: version-skew reason as ``recommended``; an older runtime simply never
    #: sets them.
    taint_raised: bool = False
    bridge_latched: bool = False
    #: Canonical gate descriptors from ``harness.approval.GATE_SPECS``.
    #: ``person_only`` is the gate's INHERENT policy (``never_auto_approved``),
    #: deliberately kept separate from ``bridge_latched`` (session-level latch)
    #: so clients can distinguish natively person-only gates from ordinary tool
    #: approvals temporarily latched by Team Bridge content.
    person_only: bool = False
    plain_text_detail: bool = False
    detail_review_required: bool = False
    #: Structured Team Bridge notice line when ``bridge_latched=True``. The
    #: same line still prefixes ``detail`` for older clients (S-46), while
    #: newer clients can strip or display it without breaking structured card
    #: parsing (e.g. ``account profile save`` proposal headers).
    bridge_notice: str = ""
    #: Proposal ids this approval gate decides (host-stamped, never model input).
    #: Omitted from ``to_json()`` unless non-empty so ordinary cards and ask cards
    #: keep their historical wire shape.
    profile_proposal_ids: list[str] | None = None

    def to_json(self) -> dict[str, Any]:
        # Emit the four additive gate-descriptor / bridge-notice keys sparsely
        # (omit default-false booleans and empty strings) so ask cards and
        # ordinary tool approvals preserve their historical projection wire
        # shape without paying dead bytes on every frame.
        data = asdict(self)
        if not self.person_only:
            data.pop("person_only", None)
        if not self.plain_text_detail:
            data.pop("plain_text_detail", None)
        if not self.detail_review_required:
            data.pop("detail_review_required", None)
        if not self.bridge_notice:
            data.pop("bridge_notice", None)
        if not self.profile_proposal_ids:
            data.pop("profile_proposal_ids", None)
        return data


def approval_pending_request(
    request_id: str,
    title: str,
    description: str,
    *,
    taint_raised: bool = False,
    bridge_latched: bool = False,
    bridge_notice: str = "",
    profile_proposal_ids: list[str] | None = None,
) -> PendingRequest:
    """Build an approval ``PendingRequest`` stamped with canonical gate descriptors.

    Shared by runtime-owned gates (``ServingSessionHandle``) and TUI-hosted
    gates (``TuiSessionHandle``) so every publisher emits the same inherent
    descriptors and structured ``bridge_notice`` while keeping the S-46 prefix
    on ``detail`` for older clients.
    """
    spec = approval_gate_spec(title)
    notice = bridge_notice if bridge_latched else ""
    if notice and not description.startswith(f"{notice}\n"):
        detail = f"{notice}\n{description}"
    else:
        detail = description
    return PendingRequest(
        request_id=request_id,
        kind="approval",
        title=title,
        detail=detail,
        taint_raised=bool(taint_raised),
        bridge_latched=bool(bridge_latched),
        person_only=spec.person_only,
        plain_text_detail=spec.plain_text_detail,
        detail_review_required=spec.detail_review,
        bridge_notice=notice,
        profile_proposal_ids=(list(profile_proposal_ids) if profile_proposal_ids else None),
    )


def stamp_gate_payload(
    pending: PendingRequest,
    *,
    approval_mode: str | None = None,
    approval_provenance: str | None = None,
    approval_global_mode: str | None = None,
    session_name: str | None = None,
) -> dict[str, Any]:
    """Serialize ``pending`` for ``PendingGateState`` with canonical descriptors and policy.

    One shared publication seam for ``ServingSessionHandle``,
    ``TuiSessionHandle``, and ``RuntimeServer.set_pending``. Ensures approval
    cards constructed directly via ``PendingRequest(...)`` (reduced hosts, test
    doubles) still carry ``GATE_SPECS`` descriptors alongside policy provenance
    and ``session_name``.
    """
    payload = pending.to_json()
    if pending.kind == "approval":
        spec = approval_gate_spec(pending.title)
        payload["person_only"] = bool(payload.get("person_only")) or spec.person_only
        payload["plain_text_detail"] = (
            bool(payload.get("plain_text_detail")) or spec.plain_text_detail
        )
        payload["detail_review_required"] = (
            bool(payload.get("detail_review_required")) or spec.detail_review
        )
    else:
        # Keep the four PendingGateState fields present with their canonical
        # defaults so FrontendStateStore.mutate compares dicts cleanly against
        # PendingGateState.model_dump(mode="json") on no-op refreshes.
        payload.setdefault("person_only", False)
        payload.setdefault("plain_text_detail", False)
        payload.setdefault("detail_review_required", False)
    payload.setdefault("bridge_notice", "")
    # Matches PendingGateState's declared default so FrontendStateStore.mutate
    # compares equal on no-op refreshes (same rule as bridge_notice above).
    payload.setdefault("profile_proposal_ids", None)
    if approval_mode is not None:
        payload["approval_mode"] = approval_mode
    if approval_provenance is not None:
        payload["approval_provenance"] = approval_provenance
    if approval_global_mode is not None:
        payload["approval_global_mode"] = approval_global_mode
    if session_name is not None:
        payload["session_name"] = session_name
    return payload


def _title_with_command(title: str, command: Any) -> str:
    """The legacy single-slot ``title`` with the ask's suggested command folded in.

    The legacy ``PendingRequest`` card has ONE text slot, and every client that
    reads it (an old desktop app, the native app, the blocking
    ``LOP_ASK_NONBLOCKING=0`` arm) predates ``AskQuestion.command``: without
    this, a question like "Sign in to GitLab first?" would reach them with the
    command that makes it answerable silently gone. Appending it as its own
    paragraph keeps it visible and copyable on every one of them; newer
    surfaces read the structured field instead.
    """
    if isinstance(command, str) and command.strip():
        return f"{title}\n\n{command.strip()}"
    return title


def ask_mirror_request(card: Mapping[str, Any]) -> PendingRequest:
    """The legacy single-slot card for the mirrored question of a QUEUED ask (§4).

    THE LEGACY MIRROR, client half: for one release a queued ask is ALSO
    projected as today's per-question ``pending`` card, so an OLD desktop app or
    native app — which reads ``pending`` and answers with the ``ask_answer`` op —
    can still see and answer it. ``request_id`` is ``"<ask_id>.<qidx>"`` (built
    by ``asks.store.mirror_request_id``, the one place that spelling lives) and
    the runtime's own ``ask_answer`` maps it back onto the whole-ask queue.

    ``card`` is the decision, not the raw rows: it comes from
    ``asks.render.mirror_card``, which owns "which ask is the head, which
    question is unanswered" for BOTH the server-side gate mirror and this
    projection. Re-deriving that choice here is how two publishers would come to
    disagree about which ask the user is looking at.
    """
    options = card.get("options") or []
    return PendingRequest(
        request_id=str(card.get("request_id") or ""),
        kind="ask",
        title=_title_with_command(
            str(card.get("title") or "the agent is asking"), card.get("command")
        ),
        detail="",
        options=[
            AskOptionWire(
                label=str(option.get("label") or ""),
                description=str(option.get("description") or ""),
            )
            for option in options
            if isinstance(option, Mapping)
        ],
        secret=bool(card.get("secret")),
        question_index=int(card.get("question_index") or 0),
        question_total=int(card.get("question_total") or 1),
        recommended=(card.get("recommended") if isinstance(card.get("recommended"), int) else None),
        persist=bool(card.get("persist")),
    )


def ask_pending_request(
    request_id: str,
    question: Any,
    *,
    question_index: int = 0,
    question_total: int = 1,
) -> PendingRequest:
    """Build the phone's ask card from an ``AskQuestion`` (harness type).

    The single seam both projection sites use — the TUI bridge
    (:mod:`.tui_handle`) and the daemon-owned gate
    (:mod:`local_operator.session.runtime.serving`) — so the two
    surfaces cannot drift in what they carry to the phone (was UX nit-1: one
    site used a ``str(option)`` fallback, the other ``""``). Reading through
    ``getattr`` keeps this decoupled from the pydantic model and lets tests pass
    a duck-typed stand-in.

    Carries the option consequence lines (U3), the ``secret`` flag so the card
    can mask the paste field (D1/U2) — never the secret value, which lives only
    in the picker's future — the question position for the "N of M" header
    (U1), the ``recommended`` marker so a viewer that rebuilds the question can
    draw the badge (an index into ``options`` AS CARRIED, already hoisted by
    ``AskQuestion._shape``, never into the model's authored order), and the
    ``persist`` intent so a rebuilt secret question stays a faithful copy."""
    options = [
        AskOptionWire(
            label=str(getattr(option, "label", "")),
            description=str(getattr(option, "description", "") or ""),
        )
        for option in (getattr(question, "options", []) or [])
    ]
    raw_recommended = getattr(question, "recommended", None)
    return PendingRequest(
        request_id=request_id,
        kind="ask",
        title=_title_with_command(
            str(getattr(question, "question", "") or "the agent is asking"),
            getattr(question, "command", None),
        ),
        detail="",
        options=options,
        secret=bool(getattr(question, "secret", False)),
        question_index=question_index,
        question_total=question_total,
        # ``isinstance`` rather than a truth test: ``recommended=0`` is the
        # COMMON case after the validator's hoist, and it is falsy.
        recommended=(raw_recommended if isinstance(raw_recommended, int) else None),
        persist=bool(getattr(question, "persist", False)),
    )


@dataclass
class SessionProjection:
    """The full snapshot the phone renders from — the ONLY push form.

    Pushes are repaints, not deltas (the omp mobile lesson): no delta
    protocol means no drift, and correctness comes free with caps. The
    transcript is capped at the tail the phone actually renders; history
    beyond it is fetched on demand when the user scrolls up.
    """

    session_id: str
    pid: int
    kind: str = "tui"
    conversation_name: str = ""
    cwd: str = ""
    model_label: str = ""
    model_selector: str = ""  # provider/model_id — the model sheet's value
    effort: str = ""  # current rung; "" when the model has no ladder
    effort_ladder: list[str] = field(default_factory=list)
    streaming: bool = False
    # What the turn is doing RIGHT NOW, TUI-working-line style: "thinking",
    # "responding", or the running tool's intent ("auditing merged MRs").
    # Folded from live events; empty when idle. The phone's working line
    # reads this and never invents a label.
    activity: str = ""
    # Monotonic-ish seconds since the activity began, for the clock next to
    # the label. Server-computed so every phone paints the same age.
    #
    # ``None`` is "this fold has no instant it can honestly date the phase
    # from" — a label joined mid-flight whose producer stated none — and it is
    # published AS absence rather than as a zero. A float, ``0.0`` included, is
    # a KNOWN zero (the phase edge the fold watched begin), which the phone
    # paints ``0s`` and counts up from; one field carries both because the
    # client's question is exactly "is there an instant", and a value-plus-flag
    # pair could disagree with itself. Same discipline as
    # ``ToolExecutionStartEvent.started_at_epoch`` and the session's folded
    # ``activity_phase_started_at``.
    activity_started_s: float | None = None
    # Why streaming last stopped: "completed" (turn finished) or "aborted"
    # (the user/agent stopped it) — the phone's "interrupted — tap to resume"
    # affordance reads THIS, never an inference from streaming flipping,
    # because a finished turn also flips it. Empty until the first turn ends.
    #
    # "aborted" covers TWO acts, which is why ``cut_off`` rides BESIDE it
    # rather than replacing it: a deliberate stop AND an involuntary cut-off. A
    # third value here is the obvious move and the wrong one — an older phone
    # bundle gates the whole affordance on ``=== "aborted"``, so a new token
    # would silently remove the only way back into a cut-off session for every
    # phone that had not been updated (design round 2, D7).
    stop_reason: str = ""
    #: Whether the turn ``stop_reason`` describes was CUT OFF by the harness
    #: rather than stopped on purpose. The composer's button reads it, so the
    #: action agrees with the danger notice above it instead of calling one act
    #: two things. Additive and defaulted False: an older phone ignores it and
    #: keeps today's word, and an older runtime never sends it — correct,
    #: because an older runtime cannot produce a cut-off at all.
    cut_off: bool = False
    queued_count: int = 0  # user messages waiting for the turn boundary
    ended: bool = False  # process gone; history still resumable
    degraded: bool = False  # record fresh but socket unreachable
    #: THE RELAY'S "IS THE OWNER STILL ANSWERING" VERDICT, for the phone's header
    #: status dot. ``True`` when the runtime's record has not been re-stamped
    #: (``heartbeat_at``) inside ``SESSION_HEALTH_WINDOW_S`` AND no projection
    #: frame has arrived from it inside the same window; ``False`` when either
    #: is fresh. Written only by the relay daemon (``daemon._sync_heartbeat_stale``,
    #: from its registry scan); a runtime never knows its own staleness.
    #:
    #: WHY A VERDICT AND NOT AN AGE. A ``heartbeat_age_s`` would be frozen at
    #: the instant the frame was serialised, and a phone holding that frame
    #: while the runtime goes quiet would keep painting the old, fresh number —
    #: the frame stops arriving exactly when the age would need to grow. The
    #: daemon re-evaluates the verdict on every scan and pushes a repaint on
    #: each transition, so the one window lives in ONE server constant.
    #:
    #: ``None`` IS "NOT REPORTED": an older daemon omits the key, and a durable
    #: rebuild has no live owner to measure. A client must read ``None`` as "no
    #: heartbeat evidence either way" and paint nothing from it — never as
    #: stale, which would turn every older relay's sessions yellow.
    heartbeat_stale: bool | None = None
    transcript: list[TranscriptEntry] = field(default_factory=list)
    #: Whether ``transcript[0]`` is the conversation's OPENING user message
    #: pinned ahead of a disjoint tail (see ``ProjectionFold._cap_tail`` and
    #: ``cap_projection_frame``'s tail tier), rather than the tail's own oldest
    #: row. The client's first history cursor is the oldest TAIL row: paging
    #: from the pinned opener asks for history older than the conversation's
    #: first message and gets nothing, which is the "gap then the very start"
    #: field report. Length is not a usable proxy — the frame cap can publish a
    #: pinned tail of ``FRAME_CAP_TRANSCRIPT_FLOOR`` rows — so the pin is
    #: stated here. SPARSE: absent means false, which is what an older daemon
    #: and an uncapped projection both mean.
    transcript_head_pinned: bool = False
    #: IN-PROCESS ONLY, never on the wire (popped in :meth:`to_json`): this
    #: transcript's first user row is NOT the conversation's opener, so no cap
    #: may pin it. Set by ``ProjectionFold._cap_tail`` when the folded render
    #: opens at a compaction marker (``projection._opening_user_row``). It has
    #: to outlive that one trim because the trim drops the marker itself: the
    #: next live append, and every frame-cap tail tier after it, would otherwise
    #: see a kept-window prompt as the first user row and pin it as the opener
    #: (PR #4521 R1-1/Q1). A projection rebuilt from the wire defaults to
    #: false; it was already capped by the process that folded it.
    #: The daemon DOES re-cap that rebuild (``daemon._projection_frame`` ->
    #: ``cap_projection_frame``), and with the flag false a tail tier there
    #: would re-derive the opener from rows that no longer hold the marker.
    #: It never gets that far because of one invariant: the rebuild is the
    #: frame the session process already fitted under the SAME
    #: ``PROJECTION_FRAME_SOFT_CAP_BYTES``, and the daemon adds its own fields
    #: (``attention``) only AFTER capping, so the re-cap fits before tier 4.
    #: A daemon-side change that grows the projection before
    #: ``cap_projection_frame`` (or a smaller daemon cap) breaks that and
    #: reopens R1-1; such a change must first get this decision to the daemon.
    transcript_opener_absent: bool = False
    #: OLDER ROWS EXIST THAN THIS TRANSCRIPT HOLDS: the journal has rows older
    #: than ``transcript``'s oldest (unpinned) row, so a client must offer "load
    #: earlier" and may page from the tail's oldest row. True when the render
    #: OPENS AT A COMPACTION MARKER (the durable seed and the live fold both
    #: start at the newest marker) or when a cap trimmed rows off the head.
    #:
    #: WHY A SEPARATE FIELD (PR #4521 QA Q3): before #4521 the compaction's
    #: carried user copies padded every compacted render past 80 rows, so the
    #: 80-row cap pinned an opener and ``transcript_head_pinned`` doubled as
    #: "capped". With the copies shed, a compacted session whose kept window
    #: is short seeds e.g. 14 rows with no pin, and the relay SPA read that as
    #: the WHOLE conversation: no load-earlier slot, no mount fetch, and nothing
    #: to scroll, so every turn before the compaction was unreachable. The pin
    #: cannot be reused to say this: both clients detach ``transcript[0]`` as
    #: the opener when it is set (the RN app regardless of the row's kind), which
    #: is exactly the false opener Q1 removed. So "older rows exist" and "row 0
    #: is the pinned opener" are two facts on the wire.
    #:
    #: STICKY until a wholesale re-seed (``ProjectionFold.fold_history``): the
    #: transcript's head only moves forward, so once older rows exist they keep
    #: existing; the trim that drops the marker must not forget it.
    #: SPARSE and ADDITIVE: absent means false, which is what an older daemon
    #: meant; an older client ignores the key.
    transcript_has_older: bool = False
    #: WHERE EACH DELIVERED PHONE STEER SITS IN THE JOURNAL: steer row id -> the
    #: id of the row it follows there. A phone steer is painted at SEND time
    #: (``ProjectionFold.note_user_message``) and upgraded in place when the
    #: drain delivers it at a later tool boundary, while the journal — and so
    #: ``/history`` and every fresh mount — records it at DELIVERY. This map is
    #: the delivery slot, written by the fold (which lives in the runtime) so
    #: the relay can reorder per client: only a stream that declared
    #: ``?steer_journal_order=1`` gets the move (``steer_journal_order_frame``).
    #: RELAY-INTERNAL: the relay strips it from every SSE frame, so no phone
    #: ever holds it. SPARSE: an empty map is popped by ``to_json`` so a
    #: steer-free projection stays byte-identical to the pre-capability wire.
    steer_journal_order: dict[str, str] = field(default_factory=dict)
    # Optional DISPLAY capability, never inferred from raw entry details. Old
    # owners omit it; only the updated owner source binding sets version 1.
    peer_cycles: int | None = None
    #: Todos grouped into phases (``builtin`` stores them phased). A single
    #: implicit ``"Todos"`` phase carries a flat list and renders headerless.
    todos: list[TodoPhase] = field(default_factory=list)
    subagents: list[SubagentRow] = field(default_factory=list)
    #: The FRONT waiting request; the phone renders it as the pinned card.
    pending: PendingRequest | None = None
    #: How many requests are waiting in total (>= 1 while ``pending`` is set).
    #: A parallel tool batch can open several approvals at once; the phone
    #: shows "1 of N" so the user knows more cards follow this one.
    #:
    #: THE APPROVAL QUEUE'S LENGTH, and it stays that: an outstanding ASK is
    #: counted by ``asks_open`` instead. ``pending`` may still carry a queued
    #: ask's mirrored card during the one-release mirror window, and the count
    #: deliberately does NOT include it — a badge that mixed the two would tell
    #: the user a blocking approval was waiting when the agent had merely asked
    #: something.
    pending_count: int = 0
    #: The session's queued asks (design §4), newest first with the OPEN ones in
    #: front, and how many are still OUTSTANDING — the open asks, still waiting
    #: on the user (``asks.store.OUTSTANDING_STATUSES``). A timed-out ask is
    #: settled (#2388): its row stays in ``asks`` as a dismissible receipt, but
    #: the tally does not count it.
    #:
    #: PRESENCE IS THE CAPABILITY PROXY (N2): both are ABSENT — ``None``, not
    #: empty — unless queued asks are live in the runtime that published this
    #: projection. A client may therefore treat the field's presence as "this
    #: runtime has queued asks" and render the new surfaces; absence must render
    #: exactly today's view.
    #:
    #: CLIENT RULE (N3): once ``asks`` is present, IGNORE any ``pending``/
    #: ``pending_gate`` whose ``kind == "ask"`` — it is the legacy mirror of an
    #: ask that is already in this list, and honouring both paints one ask
    #: twice. Approvals (``kind != "ask"``) are unaffected.
    asks: list[PendingAskWire] | None = None
    asks_open: int | None = None
    #: Whether a paired phone's signed ask answer would count as the operator's here,
    #: ``{"counts": bool, "reason": token}`` (``asks/answer_proof``). Stated by the
    #: runtime that would verify it, only beside ``asks``; ``None`` with asks present
    #: is a runtime that predates signed answers. Declared beside ``asks_open`` because
    #: ``to_json`` emits it there, and the ``asdict`` parity test compares key order.
    ask_proof: dict[str, Any] | None = None
    usage: dict[str, int] = field(default_factory=dict)  # input/output tokens
    # -- the spend + context glance (phase 1 of the mobile parity program) --
    # The session's spend, as the canonical store holds it: the SAME inputs the
    # desktop strip reads, never a formatted total. The phone spells them with
    # its own port of the TUI ladder, so the wire stays raw numbers and rungs.
    #
    # ``None`` on ``cumulative_parent_cost`` is "money we cannot state" —
    # distinct from ``0.0``, which is a real zero — and ``child_costs`` empty
    # means "no children", never "children cost nothing". ``subagent_cost`` /
    # ``subagent_cost_knowledge`` carry the owner ledger that SUPERSEDES the
    # compatibility map (a reader must use one or the other, never add both —
    # the double-count rule); ``cost_knowledge`` is the rung for the parent
    # figure alone (CostKnowledge's values: unknown|exact|partial|floor).
    cumulative_parent_cost: float | None = None
    child_costs: dict[str, float] = field(default_factory=dict)
    subagent_cost: float | None = None
    subagent_cost_knowledge: str | None = None
    cost_knowledge: str = "unknown"
    # The context reading: tokens in use, the window they are measured against
    # (``None``/0 = the window is unknown, and a percentage is impossible —
    # the phone spells ``12.4k/—`` instead), and whether the token figure is
    # the harness's estimate rather than a provider receipt. All three are
    # defaulted: a pre-upgrade runtime, a durable rebuild or a session that
    # has never reported must invent nothing.
    context_tokens: int | None = None
    context_window: int | None = None
    context_is_estimate: bool | None = None
    #: The PUBLISHED per-channel spend object (PR-2, design §5.1/§6), already
    #: serialised by the runtime's store (``FrontendStateStore.spend_channels_copy``)
    #: and bounded by the same row cap the desktop frame applies. Raw INTEGER
    #: micro-USD throughout — the phone spells it with its own port of the
    #: money ladder and never re-sums: ``total_micro`` already spans this
    #: session's inference, its channels and its children, and its
    #: ``knowledge``/``by_basis``/``rows`` are the backend's own readings.
    #: ABSENT (``None``, popped by ``to_json``) means "this runtime publishes
    #: no channel ledger" — the desktop frame's own absent-key rule — so an
    #: older daemon or a pre-upgrade reader renders the legacy reading above
    #: unchanged rather than an empty breakdown.
    spend_channels: dict[str, Any] | None = None
    version: int = 0  # projection epoch; the phone drops stale repaints
    attention: dict[str, Any] = field(default_factory=dict)
    #: Turn supplements (memo §2.7/§3.1 row 18; probe P5's fallback): the newest
    #: beat per anchor, as a SIBLING MAP rather than a new ``kind`` in
    #: ``transcript``. A projection is ONE snapshot fanned to every subscriber, so
    #: a per-viewer ``kind`` is not expressible here; an unknown entry kind is
    #: rendered visibly by older app builds, while an unknown sibling key is
    #: ignored by them (loose JSON, tolerantly rebuilt). New clients render the
    #: blocks from this map; the wire name matches the journal's anchor key.
    #: Emitted only when non-empty (see ``to_json``): an empty map is absence,
    #: and the frame pin holds a supplement-free frame to the parent's bytes.
    supplements: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The latest identified settings outcome PER KIND (``model``/``effort``/
    #: ``fast``), each ``{request_id, ok, code, message}`` — the phone's copy of
    #: ``FrontendSessionState.settings_results``. WHY: a ``defer_ok`` switch is
    #: acked ``queued`` before it runs, so the only place its refusal can reach
    #: the phone is this repaint, and the phone matches ``request_id`` against
    #: the picks it sent (PR #3697 review R1-M2). Keyed by kind rather than a
    #: list because settings are last-wins: an older outcome of the same kind
    #: is moot once a newer one lands, so the map is bounded by the number of
    #: kinds without a tuned cap. SPARSE like ``supplements``: an empty map is
    #: popped so a frame without switches stays byte-identical.
    settings_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Only a live runtime can state its effective identity. An empty team in
    #: that statement means unbound; omission is unknown (durable/older owner).
    effective_identity: dict[str, str] | None = None
    location_prompt: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        # Direct explicit dict literal rather than ``asdict(self)``: previously
        # ``asdict`` deep-copied every ``TranscriptEntry``, ``TodoPhase`` and
        # ``SubagentRow`` before ``transcript`` was immediately rebuilt via each
        # row's own ``to_json()`` (2x recursive copy per frame). Keeps exact key
        # order, shallow container copies, and every sparse omission rule.
        data: dict[str, Any] = {
            "session_id": self.session_id,
            "pid": self.pid,
            "kind": self.kind,
            "conversation_name": self.conversation_name,
            "cwd": self.cwd,
            "model_label": self.model_label,
            "model_selector": self.model_selector,
            "effort": self.effort,
            "effort_ladder": list(self.effort_ladder),
            "streaming": self.streaming,
            "activity": self.activity,
            "activity_started_s": self.activity_started_s,
            "stop_reason": self.stop_reason,
            "cut_off": self.cut_off,
            "queued_count": self.queued_count,
            "ended": self.ended,
            "degraded": self.degraded,
        }
        # Same absence rule for the health verdict: ``None`` ("not reported" —
        # a durable rebuild, a relay that never measured) is omitted, so a
        # durable frame stays byte-identical to what it was before the field
        # existed and only a live frame the daemon measured carries the key.
        if self.heartbeat_stale is not None:
            data["heartbeat_stale"] = self.heartbeat_stale
        data["transcript"] = [row.to_json() for row in self.transcript]
        if self.transcript_head_pinned:
            data["transcript_head_pinned"] = self.transcript_head_pinned
        # ``transcript_opener_absent`` is in-process only and never crosses the wire.
        if self.transcript_has_older:
            data["transcript_has_older"] = self.transcript_has_older
        if self.steer_journal_order:
            data["steer_journal_order"] = dict(self.steer_journal_order)
        if self.peer_cycles is not None:
            data["peer_cycles"] = self.peer_cycles
        data["todos"] = [phase.to_json() for phase in self.todos]
        data["subagents"] = [row.to_json() for row in self.subagents]
        data["pending"] = self.pending.to_json() if self.pending else None
        data["pending_count"] = self.pending_count
        if self.requests_v1 is not None:
            data["requests_v1"] = self.requests_v1
        # N2: absence is the capability proxy, so None fields are omitted.
        if self.asks is not None:
            data["asks"] = [row.to_json() for row in self.asks]
        if self.asks_open is not None:
            data["asks_open"] = self.asks_open
        if self.ask_proof is not None:
            data["ask_proof"] = dict(self.ask_proof)
        data["usage"] = dict(self.usage)
        data["cumulative_parent_cost"] = self.cumulative_parent_cost
        data["child_costs"] = dict(self.child_costs)
        data["subagent_cost"] = self.subagent_cost
        data["subagent_cost_knowledge"] = self.subagent_cost_knowledge
        data["cost_knowledge"] = self.cost_knowledge
        data["context_tokens"] = self.context_tokens
        data["context_window"] = self.context_window
        data["context_is_estimate"] = self.context_is_estimate
        if self.spend_channels is not None:
            data["spend_channels"] = dict(self.spend_channels)
        data["version"] = self.version
        data["attention"] = dict(self.attention)
        if self.supplements:
            data["supplements"] = {k: dict(v) for k, v in self.supplements.items()}
        if self.settings_results:
            data["settings_results"] = {k: dict(v) for k, v in self.settings_results.items()}
        if self.effective_identity is not None:
            data["effective_identity"] = dict(self.effective_identity)
        # Always present on snapshot/state payload: prompt snapshot dict or null.
        data["location_prompt"] = (
            dict(self.location_prompt) if self.location_prompt is not None else None
        )
        return data

    def __post_init__(self) -> None:
        """Give the copy its re-dating reference — deliberately NOT a field.

        ``activity_started_s`` is a DERIVED reading: the phase's age at the
        instant some process computed it. Every later reader of a COPY (the
        daemon, between the runtime's frames) otherwise serves that stale number
        to whoever attaches next, and a viewer attaching mid-phase then paints
        the stale value — at a known zero, ``0s`` counting from its own mount,
        which is the operator-reported defect on this very surface (review round
        3, MAJOR 1).

        Re-dating needs one thing this object cannot hold as a field: WHEN the
        reading was taken. ``None`` means "no reference" — a never-published
        projection, a durable rebuild — and :func:`advance_received_age` then
        leaves the value exactly as it found it. It is an instance attribute
        rather than a declared dataclass field because ``to_json`` is
        ``asdict``: a field would put a local monotonic instant on the wire, and
        this is a property of THIS COPY, not of the projection.
        """
        self.activity_age_reference: tuple[float, float] | None = None
        # A request page belongs to this live owner, not the durable session.
        # Keep it out of legacy dataclass copies (even a null key changes the
        # wire); only the explicit live encoder and decoder carry the page.
        self.requests_v1: dict[str, Any] | None = None
        # The frame cap's re-cap memo — also deliberately NOT a field, for the
        # same ``asdict`` reason: it is a cache over this object's rows, not a
        # property of the projection, and a field would ship it down the wire.
        # It lives HERE because the rows being re-capped are this object's, and
        # the object is retained across repaints by both wire paths, which is
        # the whole precondition for the memo (see
        # ``projection._frame_capped``). ``projection._reconcile_frame_cap_memo``
        # is what bounds it: to the roster, and to the shape each live row
        # carries, of the last frame PUBLISHED — capped or under the cap, since
        # the reconcile runs before the size check and the frame that shrinks a
        # roster is the one that comes in under the cap.
        self._frame_cap_memo: dict[str, dict[Any, tuple[str, int, Any, str]]] = {}


def stamp_activity_age(projection: SessionProjection) -> None:
    """Anchor a freshly ingested copy's band age to its arrival instant.

    Called by the wire parser, so EVERY ingestor gets the reference rather than
    each consumer having to remember. A projection with no age (``None``) gets
    no reference: there is nothing to run forward, and absence stays absence.

    The sibling of :func:`advance_received_age`, which spends the anchor.
    """
    age = projection.activity_started_s
    projection.activity_age_reference = None if age is None else (time.monotonic(), float(age))


def advance_received_age(projection: SessionProjection) -> None:
    """Publish this copy's received band age AS OF NOW.

    The second half of :func:`stamp_activity_age`, and the same one-shot
    discipline ``monotonic_from_epoch`` uses for a producer's epoch: the part
    already elapsed came from the producer, and everything after it is counted
    on THIS process's monotonic clock, so a wall-clock adjustment cannot move a
    running counter. Idempotent — the reference stays the anchor, so repeated
    calls recompute rather than accumulate.

    Deliberately NOT called ``redate_from_phase`` (the fold's method, which
    re-dates from a phase instant it took itself): these are two different
    clocks over the same field — one walks forward from an instant a fold owns,
    this one forward from a reading a wire delivered — and a reader who confuses
    them silently gets the wrong arithmetic (review round 4, NIT 1).

    A projection with no reference is left untouched: a value the fold just
    computed is already as fresh as this call could make it.
    """
    reference = projection.activity_age_reference
    if reference is None:
        return
    stamped_at, age = reference
    projection.activity_started_s = round(age + (time.monotonic() - stamped_at), 1)


#: Transcript cap for a projection push — the tail the phone renders without
#: scrolling. History fetches page backwards beyond it. Matches omp mobile's
#: finding that a phone renders a tail, not a log.
PROJECTION_TRANSCRIPT_LIMIT = 80


def _projection_from_json(data: dict[str, Any], record: SessionRecord) -> SessionProjection:
    """Rebuild a projection from a wire payload.

    The registrant already serialized dataclasses; this tolerates missing
    keys (a rolling upgrade mid-push) by constructing through the dataclass
    with defaults. Lives in the wire-types module (not the daemon) because
    BOTH consumers of the socket rebuild projections from the same frames —
    the daemon for the phone, the attach client for a follower terminal —
    and a copy in each is exactly how two renderers drift.

    ``record`` supplies the pid: the fold stamps 0 (the registrant does not
    know its own pid until the record is published), and the discovery record
    is the source of truth.
    """
    from dataclasses import fields

    def build(cls: type, items: list[dict[str, Any]]) -> list[Any]:
        known = {f.name for f in fields(cls)}
        result = []
        for item in items:
            values = {k: v for k, v in item.items() if k in known}
            if cls is TranscriptEntry:
                values.pop("_inline_ui_source", None)
                # Older runtimes did not say whether the real row ending survived.
                # Unknown completeness cannot authorize a completion receipt.
                values["text_complete"] = item.get("text_complete") is True
            result.append(cls(**values))
        return result

    known = {f.name for f in fields(SessionProjection)}
    base = {
        k: v
        for k, v in data.items()
        if k in known and k not in ("transcript", "todos", "subagents", "pending", "asks")
    }
    projection = SessionProjection(**base)
    requests = data.get("requests_v1")
    if isinstance(requests, dict):
        projection.requests_v1 = requests
    # The ask rows are rebuilt through the dataclass for the same rolling-upgrade
    # reason as every other nested shape: a NEW viewer reading an OLD payload
    # gets no key at all (``None``, i.e. absence — the capability proxy), and a
    # newer payload's extra keys are dropped rather than raising.
    if isinstance(data.get("asks"), list):
        projection.asks = build(PendingAskWire, data.get("asks") or [])
    projection.pid = record.pid
    projection.transcript = build(TranscriptEntry, data.get("transcript", []))
    # Todos arrive PHASED; rebuild the two nested dataclass levels, tolerating
    # missing keys the same way ``build`` does for a rolling upgrade mid-push.
    projection.todos = [
        TodoPhase(
            name=str(phase.get("name", "")),
            items=build(TodoItem, phase.get("items", []) or []),
        )
        for phase in data.get("todos", []) or []
    ]
    projection.subagents = build(SubagentRow, data.get("subagents", []))
    pending = data.get("pending")
    if isinstance(pending, dict):
        known_pending = {f.name for f in fields(PendingRequest)}
        pending_kwargs = {k: v for k, v in pending.items() if k in known_pending}
        # ``options`` crosses the wire as a list of {label, description} dicts;
        # rebuild the dataclass so downstream code (and to_json round-trips)
        # see AskOptionWire, not bare dicts.
        raw_options = pending_kwargs.get("options") or []
        pending_kwargs["options"] = [
            (
                AskOptionWire(
                    label=str(opt.get("label", "")),
                    description=str(opt.get("description", "")),
                )
                if isinstance(opt, dict)
                else AskOptionWire(label=str(opt))
            )
            for opt in raw_options
        ]
        projection.pending = PendingRequest(**pending_kwargs)
    else:
        projection.pending = None
    # The band's age is anchored to ITS arrival here, once, for every ingestor:
    # the value is a reading taken by another process, and the age it names is
    # only valid as of the instant this copy received it.
    stamp_activity_age(projection)
    return projection


# ---------------------------------------------------------------------------
# Slash command surface (exported to the phone)
# ---------------------------------------------------------------------------


@dataclass
class SlashCommandInfo:
    """One slash command as the phone's sheet needs it — the subset of the
    TUI's ``SlashCommand`` registry that makes sense off-terminal. Commands
    that only mutate TUI chrome (``/clear``) or quit the app (``/exit``) are
    excluded at export time, not here."""

    name: str
    description: str = ""
    aliases: list[str] = field(default_factory=list)
    arguments: str = "none"  # none | optional | required — ArgumentMode names, lowercased

    def to_json(self) -> dict[str, Any]:
        return asdict(self)
