"""Core harness types — the binding contract between all rewrite streams.

This module defines the ``packages/agent`` type surface. It deliberately knows
NOTHING about sessions, providers, persistence, skills, or UI. Every other
stream programs against these types:

- ``Message`` / ``CustomMessage`` — LLM-visible conversation entries.
- ``ToolCall`` / ``ToolResult`` / ``AgentTool`` — the tool protocol.
- ``AgentEvent`` — the ONLY boundary between engine and UI (TUI, print mode,
  server websockets all subscribe to these).
- ``LoopConfig`` — the callback bundle injected into the loop. The loop never
  imports session or provider code; everything is a callback here.
- ``ModelSpec`` / ``ChatRequest`` / ``StreamEvent`` — the provider wire
  contract implemented by ``local_operator.providers.clients``.

Design notes carried over from the reference engine:

- Messages carry an optional ``provider_payload`` for provider-native replay
  data (e.g. OpenAI Responses ids, Anthropic encrypted thinking). It rides
  through history untouched and is consumed only by wire clients.
- ``CustomMessage`` is the extension point for host-authored entries
  (compaction summaries, skill prompts, wake deliveries). It renders to an
  LLM-visible message via the session's ``convert_to_llm`` and NEVER goes to
  a provider raw.
- Aside commit/discard: the reference engine attaches symbols to message
  objects; here they
  are explicit optional callables excluded from serialization
  (``compare=False``), invoked by the loop when an aside message is actually
  injected (commit) or dropped as stale (discard).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import unicodedata
import urllib.parse
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import (
    Any,
    Awaitable,
    Callable,
    Generic,
    Literal,
    Mapping,
    Protocol,
    Sequence,
    cast,
    runtime_checkable,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

# TypeVar comes from typing_extensions, NOT typing: the ``default=`` parameter
# below is PEP 696, which landed in typing only in 3.13, while this package
# supports 3.12. On 3.12 ``typing.TypeVar(default=...)`` raises TypeError at
# import time, which surfaces as an undiagnosable "preflight failed" on every
# command. typing_extensions backports it and is a declared dependency for
# exactly this reason (it also arrives with pydantic).
from typing_extensions import TypeVar

# One-way, in-package dependencies: ``approval`` (the gate's type plus the one
# arity resolver) and ``wake`` (pure schedule data plus a timer) each import
# nothing else from the harness, so naming their types here cannot cycle. They
# buy the approval-gate and wake-scheduler contracts on ``ToolContext`` real
# types instead of ``Any``.
from local_operator.harness.approval import ApprovalGate
from local_operator.harness.intent import DelegatedInput, InputEpoch

# ``wake_types``, NOT ``wake``. The scheduler module defines nothing this file
# needs, so importing it here bought the whole live layer — asyncio timers, the
# recurrence math and its pydantic model classes — for one annotation. Measured
# at 203.3 ms cumulative on this host, and because ``harness.types`` is on the
# boot path of essentially everything, it landed on every entry point: a
# ``lop --version`` profile showed ``harness/wake.py`` at 0.402 s inside
# ``build_cli_parser``, for a command that schedules nothing. The two DTOs now
# live in a leaf module that costs only pydantic; ``harness.wake`` re-exports
# them, so both import paths give back the same class object.
from local_operator.harness.wake_types import WakeSchedule

# ``monitors.spec``, NOT ``monitors.scheduler`` or the package's other modules:
# ``spec`` is the monitor DTO leaf (pydantic + stdlib only, exactly like
# ``wake_types`` above) and the protocol below annotates its members with
# ``MonitorSpec``. Importing the scheduler here would put asyncio and the live
# loop on this module's path for every entry point — the same mistake the
# ``wake_types`` split above records.
from local_operator.monitors.spec import MonitorSpec
from local_operator.supplements.contract import SupplementState

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


#: Key under which ``ToolResult.details`` carries WHY a call did not run
#: cleanly. Declared HERE, and re-exported by ``harness.loop`` (which owns the
#: rest of the vocabulary and all classification), because tool modules import
#: this module and must not import the loop. One definition, two importers —
#: so the ledger's spelling cannot drift between writer and classifier.
FAULT_KEY = "__fault"

#: The single fault class a TOOL BODY may assert about itself: the arguments
#: the model emitted were MALFORMED. Lives here for the same layering reason;
#: the value must stay a member of ``analytics.model.MODEL_FAULTS``, which is
#: what a test pins.
FAULT_INVALID_ARGUMENTS = "invalid_arguments"

#: The fault class for a call the USER stopped: the turn aborted while it ran
#: (or before it could start). Declared HERE for ``FAULT_INVALID_ARGUMENTS``'s
#: reason and one stronger: a tool BODY writes it without importing the loop —
#: the bash and eval "pre-aborted" receipts each claim it at the source — and
#: every display surface needs it to settle the row as ``interrupted`` rather
#: than ``failed``. One spelling for writer and readers.
FAULT_ABORTED = "aborted"

#: The fault class for a call steering redirected away before it ran. The
#: verdict is decided in the loop, but it is half of the SAME
#: ``{skipped, aborted} → interrupted`` pair every frontend applies, so the two
#: values live together or the pair drifts apart.
FAULT_SKIPPED = "skipped"

#: The pair a frontend must settle as ``interrupted`` rather than ``failed``:
#: the operator redirected or stopped the work, so the row must not read as a
#: fault of the tool or the model. Every surface reads THIS set instead of
#: re-spelling the two values, so the live, replay and durable readings of one
#: call cannot disagree about which class it is in.
INTERRUPTED_FAULTS: frozenset[str] = frozenset({FAULT_ABORTED, FAULT_SKIPPED})

#: Key under which a SYNTHETIC tool result records that the OUTPUT LIMIT is why
#: its call never ran. A harness bookkeeping key like ``FAULT_KEY`` above, and
#: declared in the same place for the same reason: the loop writes it and a
#: display surface reads it, so one spelling has to hold for both.
#:
#: WHAT IT IS FOR. The text of those results is written for the MODEL, and the
#: one the length arm appends is prose addressed to it ("Reply with the call
#: itself, not with an explanation of why it cannot be sent"). The same text is
#: the tool message the transcript persists, so a resumed row used to paint
#: model-directed instruction as the operator's own receipt (review round 1,
#: F2). The row therefore takes its words from
#: ``harness.rows.output_limit_call_receipt`` instead, and this key is the whole
#: input to that decision — a surface must key on the MARKER, never on the
#: wording, so a later reword of the model-facing text cannot change what an
#: operator reads.
OUTPUT_LIMIT_KEY = "__output_limit"

#: The output limit cut this call's ARGUMENTS mid-dictation: the raw text is a
#: JSON fragment that never parsed. Only this arm may tell the model its
#: arguments were oversize and would be cut again.
OUTPUT_LIMIT_ARGUMENTS = "arguments"

#: ...or the turn ended at the limit with this call's arguments already
#: COMPLETE, so the call is intact and simply never ran. The two arms are
#: different facts and must not be collapsed: asserting the first for a call
#: whose 43-byte arguments were complete sent the model after a size problem it
#: did not have while the identical arguments executed fine on the next turn
#: (review F1 == QA Q1).
OUTPUT_LIMIT_TURN = "turn"

#: THE QUIET-TURN MARKER (``docs/design/quiet-turns.md`` §4): stamped on the
#: ``no_reply`` tool's successful result's ``details``, and the single fact the
#: loop's batch-end check (``_batch_ends_quiet``) and the session's quiet
#: predicate (``Session._run_ended_quiet``) read. A consumer keys on the
#: MARKER, never on the result's "Quiet." wording, so a later reword of the
#: model-facing text cannot change what a reader decides.
QUIET_TURN_KEY = "__quiet_turn"


class InvalidToolArgumentsError(ValueError):
    """The model emitted an argument this tool cannot parse.

    Raise this — never a bare ``ValueError`` — when an argument's SHAPE is
    wrong, and the executor records the call as ``invalid_arguments`` (a MODEL
    fault, counted in the tool-call error rate) instead of ``execution``.

    **MALFORMED, NOT MERELY UNSATISFIABLE. Read this before raising it.**
    The test is whether the argument could ever have been valid, not whether
    the call succeeded:

    - Malformed — raise this. ``range='"270-330"'`` is not a line range in any
      world; ``pattern='('`` is not a regex. The model could have known, from
      the schema alone, that the value was wrong before sending it.
    - Unsatisfiable — do NOT raise this; return an ordinary error result and
      let it classify as ``execution``. A path that does not exist, an HTTP
      500, a refused credential, a file that vanished between planning and
      execution. The argument was well-formed; the world did not cooperate.
      A missing file is the canonical case and is explicitly NOT a model fault
      even though it arrives at the same handler.

    Why the boundary is worth this much prose: ``invalid_arguments`` feeds
    ``analytics.model.MODEL_FAULTS``, and therefore the published
    ``validity`` / ``tool_call_error_rate`` benchmark figures. Marking an
    unsatisfiable call as a model fault INFLATES the error rate, which is the
    worse failure direction — under-reporting is merely incomplete, while
    over-reporting corrupts the measurement. When a case is genuinely
    ambiguous, leave it as ``execution``.

    This exists because a JSON-Schema type is coarser than an argument's real
    grammar. ``read``'s ``range`` is typed ``str | None``, so ``'"270-330"'``
    passes ``validate_tool_arguments`` and fails in the tool body — arriving
    at the generic handler indistinguishable from a genuine execution failure.
    The class is known where the value is parsed and nowhere else, which is
    exactly the principle ``AgentLoop._classify_fault`` is built on: the
    marker is SET at the source, never text-matched out of a message
    afterwards.
    """


class EnvironmentDependentRejectionError(ValueError):
    """A validator refused a value for a reason OUTSIDE the arguments.

    The escape hatch from :class:`InvalidToolArgumentsError`, for the case a
    params model rejects a value by consulting live config, the environment,
    the filesystem or the clock rather than by inspecting the argument's
    shape. Such a rejection is NOT the model's fault: the value may be exactly
    what the advertised schema offered, and the world moved underneath it.

    The motivating case is ``effort``. Its enum is rendered into the schema at
    tool-BUILD time from the configured tiers, but the validator re-checks the
    tier against config at CALL time. Between the two, an operator can edit a
    tier away — or ``config.yml`` can simply become unreadable, which
    ``configured_effort_tiers`` deliberately reports as "no tiers" rather than
    raising, precisely so a corrupt config costs a tier picker and not a
    session. Without this class the model emits the one value its own schema
    contained, gets refused, and is billed a model fault for the operator's
    config — inflating the published benchmark in the direction
    :class:`InvalidToolArgumentsError` calls the worse one.

    Raise it from inside a pydantic validator; ``ValidationError.errors()``
    preserves the original exception under ``ctx['error']``, which is how the
    tool layer tells this apart from a static shape violation WITHOUT matching
    on message text. Any rejection that is a pure function of the arguments
    (``extra="forbid"``, a type error, a constrained int, a cross-field
    validator) must NOT use this — those are genuine model faults.
    """


class RenderedStreamError(Exception):
    """A stream failure whose ``str()`` is the whole story for the user.

    Raised by wire clients for provider responses (``HTTP 400: ...``) as
    opposed to defects. The loop catches both, but only the latter is worth a
    traceback: a handled provider answer that the UI already prints as one
    clean line does not also need forty lines of stack painted over the
    interface. Lives here rather than in ``providers`` because the harness must
    not import the provider layer — the dependency only runs the other way.
    """

    #: The provider call was cut off MID-STREAM in a way that re-issuing the
    #: REMAINDER repairs, as opposed to a provider that answered about the
    #: request it was given. Declared here, on the base class, precisely BECAUSE
    #: the harness must not import ``providers``: the loop has to tell "the
    #: laptop moved between wifi networks" — or "the gateway's upstream host
    #: died mid-body" — apart from "the provider 500ed" to decide whether an
    #: interrupted turn may be continued, and this attribute is the only channel
    #: that does not invert the layering.
    #:
    #: The flag has TWO halves and they are stamped in different places, so a
    #: reader looking for both at construction will not find them:
    #:
    #: * The connectivity half is stamped by ``ProviderError.__init__`` itself
    #:   (``self.connectivity_loss = transport and is_connectivity_loss(self)``)
    #:   — available at construction, and only when OUR client observed the
    #:   transport die (see :func:`~local_operator.providers.failover.is_connectivity_loss`).
    #: * The aggregator half is stamped LATER, by the failover driver's
    #:   ``_mark_mid_stream_connectivity`` upgrade, which consults
    #:   ``is_aggregator_upstream_stream_failure`` — and only on the raise site
    #:   where bytes had already been forwarded, because "the caller has read
    #:   part of the answer" is the fact that inference turns on. A PRE-delta
    #:   aggregator 5xx is therefore marked nowhere, here or there, and stays the
    #:   terminal failure it has always been.
    #:
    #: Both classifiers carry one decision rather than defining a second one;
    #: every other stream error keeps the ``False`` default, so a client that
    #: knows nothing about it behaves exactly as before.
    connectivity_loss: bool = False


# ---------------------------------------------------------------------------
# Content blocks
# ---------------------------------------------------------------------------


class TextContent(BaseModel):
    """A plain text block inside a message."""

    model_config = ConfigDict(frozen=False)

    type: Literal["text"] = "text"
    text: str = ""


class CapturedFrame(BaseModel):
    """Harness-stamped provenance for one producer-owned capture.

    WHY THIS EXISTS. Compaction pressure must be able to reclaim SUPERSEDED
    captures without ever risking a user upload, an unknown image, or the
    newest frame of any stream — but today every image block is
    indistinguishable, so no selection is possible at all. This value is the
    minimal discriminator: which producing stream and revision a capture
    belongs to, and which producer scope may supersede it.

    WHAT IT IS NOT. Not authority, and never trusted as one: these fields are
    stamped by the HARNESS at the actual producer seam, scoped to the real
    producer identity — a server's own stream/revision claim rides inside
    that scope, and a producer-supplied copy of either identity is ignored.
    A malicious producer can therefore only supersede its OWN earlier
    captures; it can never label a user, unknown, or other-producer image
    disposable. Absence is not an error either — absent or malformed
    metadata means PROTECTED, so a bad claim degrades to retention, not to
    lost content.

    Shape: bounded opaque IDs only (no vocabulary that could drift), compared
    by exact string. Frozen: a capture identity is a fact about the past, and
    in-place mutation is how two readers would disagree about it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stream_id: str = Field(min_length=1, max_length=256)
    revision_id: str = Field(min_length=1, max_length=256)
    producer_scope: str = Field(min_length=1, max_length=256)


class ImageContent(BaseModel):
    """An image block. ``data`` is base64-encoded bytes of ``mime_type``.

    ``marker`` is the number on the composer chip that cites this image —
    ``1`` for ``[Image #1]`` — carried so a transport that has to REFUSE an
    attachment can name the one the user can see. Marker numbers do not
    renumber when an attachment is deleted, so after twenty pastes and one
    backspace the chips read ``#2..#20`` while wire positions run ``0..18``,
    and a refusal quoting the position pointed at a different chip than the
    one it refused (design round 1 D4, round 2 D8).

    ``exclude=True`` because this is a PRESENTATION fact, not conversation
    content: it must not reach a provider, a transcript row or a context hash.
    Excluded from every ``model_dump``, so persisted history stays
    byte-identical and only in-process consumers — the wire encoder here — can
    read it. ``None`` for every producer that has no chips to name (the phone
    relay, tool results, compaction frames), which is what makes the wire
    encoder's fallback to position the honest answer rather than a guess.
    """

    type: Literal["image"] = "image"
    data: str = ""
    mime_type: str = "image/png"
    marker: int | None = Field(default=None, exclude=True)
    #: Cached content-addressed ``AttachmentStore`` identity and raw byte size.
    #: Excluded from wire/LLM/transcript dumps so serialization stays identical
    #: while avoiding repeated base64 decode and SHA-256 re-hashing on the loop.
    digest: str | None = Field(default=None, exclude=True)
    byte_len: int | None = Field(default=None, exclude=True)
    #: Harness-stamped capture provenance (see :class:`CapturedFrame`).
    #: ``None`` for every image without producer-stamped identity — user
    #: uploads, unknown images, legacy rows — which is exactly the set
    #: compaction must treat as PROTECTED.
    #:
    #: Serialization contract: while unset, EVERY dump omits the key entirely
    #: (``_omit_absent_capture``, below), so absent metadata leaves wire,
    #: transcript and context-hash bytes exactly as they were — not a new
    #: null field. When present, the value travels on durable rows so replay
    #: can reproduce the same projection. Provider encoders build their
    #: image parts from ``data``/``mime_type`` explicitly and therefore
    #: never emit this bookkeeping object, exactly as they never emit
    #: ``marker``.
    captured_frame: CapturedFrame | None = None
    #: SHA-256 hex digest of the PRE-COMPRESSION original image bytes when
    #: stamped by a capture producer (e.g. ``mcp/tool_bridge.py`` before
    #: optional PNG->JPEG wire compression). Used by ``Session`` to elide
    #: consecutive byte-identical frames on the same ``(producer_scope,
    #: stream_id)`` in the outbound wire projection while preserving canonical
    #: pixels in durable history. Omitted from dumps while unset so pre-existing
    #: image rows stay byte-identical; never emitted on provider wires.
    source_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    #: The file's ABSOLUTE ORIGIN PATH, when the client had one (a drag from
    #: Finder, a picked file). Provenance and display only: no provider
    #: serializer reads it, and it is persisted so history can show where the
    #: picture came from. Omitted from every dump while unset, the same rule
    #: ``captured_frame`` follows, so a pre-existing image row stays
    #: byte-identical (a new null key would change every stored row and every
    #: context hash).
    path: str | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_capture(self, handler: Any, info: Any) -> Any:
        """Omit ``captured_frame`` and an unset ``path`` from every dump.

        Mirrors the ``_omit_absent_core_source``/``_omit_disabled_drag``
        pattern rather than a field-level ``exclude_if`` so the guarantee
        holds at EVERY dump site (plain dumps included, not only the
        ``exclude_defaults`` ones), which is what the byte-identical
        absent-metadata contract needs. ``marker`` keeps its own
        ``exclude=True`` rule.
        """

        data = handler(self)
        if isinstance(data, dict):
            if data.get("captured_frame") is None:
                data.pop("captured_frame", None)
            if data.get("source_sha256") is None:
                data.pop("source_sha256", None)
            if data.get("path") is None:
                data.pop("path", None)
        return data


class AudioContent(BaseModel):
    """A recorded-audio block. ``data`` is base64-encoded bytes of ``mime_type``.

    Mirrors :class:`ImageContent`, including ``marker`` (the composer chip the
    recording cites, if a surface ever numbers one) and its ``exclude=True``
    rule: a presentation fact must not reach a provider, a transcript row or a
    context hash. Unlike an image there is at most ONE block per message in
    v1 (the desktop ``Prompt`` bounds the list), which is why the sidecar
    below can assume a single recording per forked record.

    ``mime_type`` is the SNIFFED container, never the client's declaration
    (``media.sniff_audio`` decides it at ingest): the OpenAI-compatible chat
    wire keys its ``input_audio.format`` token on this field, and a mislabeled
    capture would otherwise select the wrong token for the bytes — a provider
    400 in the middle of a paid turn.

    ``duration_ms`` is capture-side information for caps and later UX; no
    writer computes it today (the daemon has no decoder) and no provider is
    ever sent it — every wire renderer builds its audio part from ``data`` and
    ``mime_type`` explicitly. It is deliberately NOT excluded from
    ``model_dump``: unlike ``marker`` it is a property of the recording, so a
    durable row keeping it is how a future surface can show a duration
    without re-measuring.
    """

    type: Literal["audio"] = "audio"
    data: str = ""
    mime_type: str = "audio/wav"
    duration_ms: int | None = None
    marker: int | None = Field(default=None, exclude=True)


class DocumentContent(BaseModel):
    """A user-attached DOCUMENT block. ``data`` is base64 bytes of ``mime_type``.

    The INPUT half of the attachment contract, and the reason it is a
    first-class block rather than a filename in the prompt text: a provider
    that can read a PDF natively must receive the bytes, and a provider that
    cannot must receive an extraction the harness produced — not a path a
    model would have to shell out to read, which it cannot do in every
    deployment (a confined session has no filesystem tools at all).

    WHERE THE BYTES LIVE. Live rows carry them inline in ``data``; durable
    rows are externalised into the attachment store exactly like images
    (``transcript._externalize_attachments`` writes ``attachment: <digest>``
    and ``_resolve_attachments`` restores ``data`` AND ``digest``). The
    store is the retention copy: moving or deleting the original at
    ``path`` never loses the document, which is what the history surface
    promises when it says the file moved but is still retained.

    ``injection`` records HOW this turn was actually delivered to the model
    (``native`` bytes, ``extracted`` text, or a ``reference``-only block),
    stamped at admission from the session's model. It is HISTORICAL
    metadata for the transcript and the path hint — never the serialization
    authority: a later request re-decides from the model it will actually
    call (a ``/model`` switch must not send a PDF natively to a provider
    that has no document input).

    ``marker`` is the composer chip number, the same presentation fact and
    ``exclude=True`` rule :class:`ImageContent` documents.
    """

    type: Literal["document"] = "document"
    data: str = ""
    mime_type: str
    filename: str
    #: Origin absolute path, display/provenance only (never used to read).
    path: str | None = None
    #: Absolute path of THIS device's RETAINED copy in the attachment store,
    #: set at admission for a document whose bytes were stored. The history
    #: card needs it for its moved/deleted state: offering to copy the origin
    #: path when that file no longer exists is a control whose copy is dead,
    #: while the retained copy is the human next step. Serializers ignore it
    #: (the wire reads ``data``; provenance reads ``path``), and
    #: ``exclude_defaults`` omits it from dumps when unset so every row
    #: written before this field stays byte-identical.
    stored_path: str | None = None
    bytes: int = 0
    #: Store digest, set when the bytes were cached (admission or transcript
    #: resolution). Kept on the live block so a path hint can name the
    #: retained copy without a second content hash.
    digest: str | None = None
    marker: int | None = Field(default=None, exclude=True)
    injection: Literal["native", "extracted", "reference"] | None = None


class AttachmentContent(BaseModel):
    """A first-class reference to binary media produced or fetched by a turn.

    The OUTPUT half of the attachment contract. Where an image the MODEL must
    see rides :class:`ImageContent` (base64, provider-bound), an artifact the
    user's surfaces must RENDER rides this block: a small, pointer-shaped
    record whose bytes live once, content-addressed, in the attachment store
    (``local_operator.session.attachments``). Generic over ``kind`` by
    construction — images ship first, video and audio ride the same fields,
    and nothing here assumes pixels or a screen.

    WHY A REFERENCE AND NOT INLINE BYTES. Generated media is arbitrarily
    large (a video dwarfs every payload the transcript was built for), and a
    durable row that carried it inline would be re-read on every page, every
    replay and every move of the session. The digest is machine-independent;
    a surface fetches bytes on demand through the same digest-keyed route
    user-pasted images already use, and a surface that cannot fetch falls
    back to ``source_url`` or its own unavailable state.

    WHY NOT REUSE ``ImageContent``. An image block IS an image block on the
    wire — its shape is what providers accept (``{type, data, mime_type}``)
    — and its ``marker`` is composer-chip presentation. An artifact needs
    facts no image block has (dimensions, duration, provider URL, generic
    content type) and must stay legal for media no provider accepts (video,
    audio). One generic model keeps every surface on ONE render path for all
    kinds instead of an image-shaped special case growing video fields.

    DURABLE SHAPE — the encoder dumps with ``exclude_defaults``, so a durable
    row carries only the set fields and NO ``type`` discriminant (it is the
    default). Readers identify a durable artifact by ``kind`` plus a media
    fact (``content_type``/``attachment``/``source_url``), NEVER by ``type``
    — the same rule image blocks learned (``session/transcript.py``), and
    :func:`coerce_content_blocks` is where that routing lives.

    ``data`` is deliberately NOT a field: producers cache bytes through
    ``attachments.cache_media`` and hand back the digest; nothing inlines
    artifact bytes into a frame or a row. A consumer that needs pixels reads
    the store, and if the store is gone it degrades visibly — never a
    silently empty block, because an empty ``data`` is exactly how a missing
    image disappears without a trace.
    """

    type: Literal["attachment"] = "attachment"
    #: REQUIRED, deliberately, with no default: ``exclude_defaults`` drops
    #: defaulted fields from every durable row, and a dropped ``kind`` would
    #: make an image artifact's row indistinguishable from a legacy image
    #: reference (both would read ``{content_type, attachment}``) — the exact
    #: ambiguity ``_stamp_audio_discriminants`` had to fix for audio one
    #: layer down. A required field is always on the row, so the durable
    #: identity is the format's own invariant rather than a producer habit.
    kind: Literal["image", "video", "audio"]
    #: MIME of the cached bytes. NULLABLE, unlike ``kind``: the design rule is
    #: "absent where unknown", and a hand-built or older block without it must
    #: parse (surfaces fall back to their own sniffs/constants).  The truthy
    #: default this class first shipped made three consumer fallbacks —
    #: ``daemon._image_bytes``'s sidecar mime, the TUI adapter's ``image/png``,
    #: and the mobile ref walk — unreachable code (agent review round 1, F5).
    content_type: str | None = None
    #: Digest of the cached bytes in the attachment store — the LOCAL copy
    #: every surface fetches first. ``None`` only when the store refused the
    #: write (the producer was then told ``None`` by ``cache_media`` and
    #: should not have built the block at all; a block with no digest renders
    #: as unavailable, which is the honest degradation).
    attachment: str | None = None
    #: Where the bytes came from, when a provider hosted them: provenance (a
    #: generated artifact says which service produced it) and the re-fetch
    #: fallback for a session moved without its attachment store.
    source_url: str | None = None
    size_bytes: int | None = None
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    #: A short human handle for labels and file-actions, derived from the
    #: REQUEST that produced the bytes (the prompt or an agent-supplied
    #: filename stem) — never from a model id, and never a filesystem path:
    #: an artifact is not a file on the user's disk.
    name: str | None = None


#: The media families :class:`AttachmentContent` may name, and — because the
#: coercion below routes on ``kind`` — the set every durable-shape check is
#: built on. Closed on purpose: a typo'd kind fails loudly at the ``Literal``
#: parse seam wherever a block is ROUTED there — every LIVE frame (the
#: ``type`` discriminant routes it regardless of ``kind``), and durable rows
#: whose ``kind`` is in this vocabulary. A durable row whose ``kind`` was
#: mangled OUT of vocabulary is not routed and reads as empty text, silently;
#: unreachable from in-tree producers (``cache_media`` types its argument),
#: and stated here rather than papered over (agent review round 1, F6).
ATTACHMENT_KINDS = frozenset({"image", "video", "audio"})

#: The reference key a durable document row carries in place of inline bytes.
#: Spelled here as well as in ``session/transcript.py`` because the coercion
#: below must recognise the legacy row shape without importing the encoder
#: (that module imports this one). Deliberately the same string: it is the
#: stored format, not a private convention.
ATTACHMENT_KEY_FOR_DOCUMENTS = "attachment"


def coerce_content_blocks(value: Any) -> Any:
    """Route raw content-block dicts to their concrete models before parsing.

    WHY THIS PASS EXISTS AT ALL, measured on this tree (2026-10-08): the
    ``Content`` union resolves a typed dict by structural match, and a durable
    attachment block has NO discriminant to match on. A pydantic smart union
    landed ``{"kind": "image", "content_type": ..., "attachment": ...}`` on
    ``TextContent`` — the leftmost member, which accepts any dict by ignoring
    unknown keys — where the artifact read as EMPTY TEXT and vanished with no
    error anywhere. That is the trap the encoder's own comment records for
    image blocks ("identify by ``data``, not by ``type``") one level deeper:
    it is not only a reader's detection that must avoid ``type``, but the
    model layer's routing too.

    So routing keys on FACTS a durable row carries: a ``kind`` in the media
    set plus at least one media fact (``content_type``/``attachment``/
    ``source_url``). Everything else — every existing shape, including the
    legacy image/audio reference dicts — is handed to the union untouched, so
    nothing that parsed before parses differently now. An attachment-SHAPED
    dict that is invalid is handed to ``AttachmentContent`` anyway: a
    ``ValidationError`` at the parse seam drops the row (or refuses the
    frame), which is the existing contract for malformed payloads — silently
    reading it as empty text is not.
    """
    if not isinstance(value, (list, tuple)):
        return value
    out: list[Any] = []
    for block in value:
        if isinstance(block, dict):
            kind = block.get("kind")
            if block.get("type") == "attachment" or (
                isinstance(kind, str)
                and kind in ATTACHMENT_KINDS
                and any(key in block for key in ("content_type", "attachment", "source_url"))
            ):
                block = AttachmentContent.model_validate(block)
            elif block.get("type") == "document" or (
                "type" not in block
                and "filename" in block
                and "mime_type" in block
                and ATTACHMENT_KEY_FOR_DOCUMENTS in block
            ):
                # DOCUMENTS ROUTE EXPLICITLY, on the same reasoning as the
                # attachment branch above: the durable encoder drops ``type``
                # (it is the model default) and a smart union resolves a
                # typeless dict with ``data`` toward ``ImageContent`` — a PDF
                # replayed as an image on every later turn. The legacy arm is
                # for rows an earlier build wrote with the reference key but
                # no discriminant (the shape contract §2 names): a document's
                # durable identity is ``filename`` + ``mime_type`` +
                # ``attachment``, facts an image row never carries together.
                block = DocumentContent.model_validate(block)
        out.append(block)
    return out


Content = TextContent | ImageContent | AudioContent | AttachmentContent | DocumentContent


def drop_blank_text_blocks(content: Sequence[Content]) -> list[Content]:
    """``content`` without the text blocks that carry nothing a reader can use.

    The ONE definition of a removable text block, shared by the constructor
    (``Message.user``), the transcript encoder and the transcript reader so the
    three cannot disagree about what is stored (#2460 follow-up):

    - an EMPTY text block always goes. It persists as ``{}`` (the encoder dumps
      with ``exclude_defaults``) and Anthropic refuses the whole request over it
      on every later turn, because the row is in history.
    - a WHITESPACE-ONLY text block goes only when the message carries media (an
      image, audio, an artifact) AND no text block with anything to read. There
      it is an artefact of the composer, not an utterance. On its own it is the
      only thing the user sent, so it is kept and left to the wires, which drop
      it and backfill the turn. Beside real text it may be a separator
      (``line1``, ``\\n``, ``line2``) that ``Message.text`` joins, so it is kept
      there too: dropping it would change the text a reader sees.

    Order of the remaining blocks is preserved and nothing else is touched, so
    ``Message.text`` loses only whitespace that has no readable text around it.
    """
    has_media = any(not isinstance(block, TextContent) for block in content)
    has_words = any(isinstance(block, TextContent) and block.text.strip() for block in content)
    drop_whitespace = has_media and not has_words
    return [
        block
        for block in content
        if not isinstance(block, TextContent)
        or (block.text.strip() if drop_whitespace else block.text)
    ]


# ---------------------------------------------------------------------------
# Tool calls and results
# ---------------------------------------------------------------------------


class ToolCall(BaseModel):
    """One requested tool invocation as emitted by the model."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # Raw JSON argument string when the provider gives us one; wire clients
    # replay this verbatim for providers that require it.
    raw_arguments: str | None = None


ONE_TURN_SECRET_RECEIPT = (
    "Secret resolved for one model request; value redacted from session history."
)

#: Request fields the session's own decoration passes may set on an ARMED
#: request. They are applied on every turn (effort fit, prompt-cache key,
#: aggregator host pin) and carry no message content; refusing them made a real
#: ``SessionStreamFn`` fail closed before dispatch (review S-9). ``with_model``
#: deliberately does NOT consult this set: a change to the model contract —
#: provider, model id, wire capability, fast mode or generation budget — still
#: raises, so an armed secret cannot be re-aimed at another model.
_CLONE_GUARD_FIELDS = frozenset(
    {
        "prompt_cache_key",
        "provider_affinity",
        "effort_override",
        "effort_ceiling",
        # Local native-accounting clone performed inside a wire builder
        # (``providers/context.bind_native_context``); it changes admission
        # bookkeeping for the same bytes, never the bytes themselves.
        "context_tokens_hint",
        "context_tokens_hint_model",
        "context_tokens_hint_measured",
        "context_binding",
        "native_context_tokens",
        # Cache-diagnostics opt-in stamped by ``SessionStreamFn``: it names a
        # previous provider response for a server-side prefix comparison and
        # never changes the prompt bytes the model reads.
        "cache_diagnostics",
        "cache_diagnostics_previous_id",
        "cache_diagnostics_chain",
        # Request role for the Anthropic cache-TTL policy, stamped by
        # ``SessionStreamFn`` on every request (``anthropic_cache_ttl``). It
        # selects a marker TTL, never message bytes, so an armed one-turn secret
        # stays in the one body it was approved for.
        "cache_role",
        # Marker placement for one-shot auxiliary calls (``cache_markers``):
        # where cache_control goes, never which bytes the model reads.
        "cache_markers",
        # Frozen-system marker policy (``system_blocks_frozen``): controls only
        # where cache_control lands on system blocks, never prompt bytes.
        "system_blocks_frozen",
        # Where the session-agnostic system head ends (marker placement only).
        "system_stable_head_blocks",
        # Same policy input, same stamper: "this conversation already had a
        # long-streaming turn" picks the marker TTL and nothing else.
        "cache_after_long_call",
        # Same stamper, same policy-only effect: "this main thread is an
        # exec/SDK run" and "its turn requests were once far apart".
        "cache_automation",
        "cache_after_long_gap",
    }
)
#: Model fields that same decoration may set: the per-turn effort fit.
_CLONE_GUARD_MODEL_FIELDS = frozenset({"reasoning_effort"})


def one_turn_secret_value_is_present(
    values: Iterable[SecretStr], text: str, redact: Callable[[str], str] | None
) -> bool:
    """Recognize the raw and encoded spellings the existing scrub supports.

    A no-op sink must not turn an opaque encoded value into an approved public
    identity. These bounded comparison forms mirror the redactor's exact-value
    JSON/URL coverage without trying to be a second credential-shape parser.
    """
    forms = {text}
    try:
        forms.add(json.loads('"' + text.replace('"', '\\"') + '"'))
    except (ValueError, TypeError):
        pass
    # BOTH URL decoders: ``quote_plus`` spells a space as ``+`` and ``quote`` as
    # ``%20``, and a canary with either character is only recognised by its own
    # decoder (review Q-5 measured ``quote_plus`` surviving).
    for decode in (urllib.parse.unquote, urllib.parse.unquote_plus):
        try:
            forms.add(decode(text))
        except (TypeError, ValueError):
            pass
    for secret in values:
        value = secret.get_secret_value()
        if not value:
            return True
        encoded = json.dumps(value, ensure_ascii=False)[1:-1]
        candidates = {
            value,
            encoded,
            urllib.parse.quote(value, safe=""),
            urllib.parse.quote_plus(value),
        }
        for candidate in candidates:
            if any(candidate and candidate in form for form in forms):
                return True
        if redact is not None:
            try:
                if any(redact(form) != form for form in forms if isinstance(form, str)):
                    return True
            except Exception:
                return True
    return False


#: Leaf-walk budget. Deep enough for message/tool-result trees, small enough
#: that a hostile or cyclic structure cannot turn a refusal into a hang.
_ONE_TURN_WALK_MAX_DEPTH = 64


def one_turn_container_has_secret(
    values: Iterable[SecretStr],
    value: Any,
    redact: Callable[[str], str] | None = None,
) -> bool:
    """Walk every LEAF of ``value`` with the coverage primitive.

    Never ``json.dumps`` a container first: dumping escapes the quotes of an
    already-escaped leaf, so an encoded value inside arguments, a tool result
    or a forwarded prompt stops matching its own spelling (review S-12/R3-1,
    measured as JSON-escaped args and results passing a no-op sink).

    Scalars are checked because the WIRE can turn them into text: ``bytes``,
    ``bytearray`` and ``memoryview`` are decoded as UTF-8 (and searched as raw
    bytes as a fallback), and pydantic models are dumped in JSON mode so a
    ``Path``, ``Enum``, UUID or similar renders exactly as it will in the body
    (review S-15: a tool result's ``details={"blob": value.encode()}`` reached
    the event stream, history and the later request because Python-mode dumps
    leave those objects untouched). A model that refuses to dump cannot be
    proven safe, so it counts as a hit. Depth and cycle bounds keep a
    pathological structure from becoming a hang.
    """
    seen: set[int] = set()
    limit = _ONE_TURN_WALK_MAX_DEPTH

    def walk(item: Any, depth: int = 0) -> bool:
        if depth > limit:
            # Cannot be proven safe inside the budget: fail closed.
            return True
        if isinstance(item, str):
            return one_turn_secret_value_is_present(values, item, redact)
        if isinstance(item, (bytes, bytearray, memoryview)):
            raw = bytes(item)
            for secret in values:
                needle = secret.get_secret_value()
                if needle and needle.encode("utf-8", "surrogatepass") in raw:
                    return True
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError:
                decoded = raw.decode("utf-8", "surrogateescape")
            return one_turn_secret_value_is_present(values, decoded, redact)
        if isinstance(item, Mapping):
            if id(item) in seen:
                return False
            seen.add(id(item))
            return any(
                walk(key, depth + 1) or walk(entry, depth + 1) for key, entry in item.items()
            )
        if isinstance(item, (list, tuple, set, frozenset)):
            if id(item) in seen:
                return False
            seen.add(id(item))
            return any(walk(entry, depth + 1) for entry in item)
        if isinstance(item, Enum):
            # A plain Enum renders as its VALUE on the wire, and its value may
            # itself be a container; ``str(member)`` would only show the name.
            return walk(item.value, depth + 1) or walk(str(item.name), depth + 1)
        dump = getattr(item, "model_dump", None)
        if callable(dump):
            if id(item) in seen:
                return False
            seen.add(id(item))
            try:
                return walk(dump(mode="json"), depth + 1)
            except Exception:
                return True
        if isinstance(item, (int, float, bool, type(None))):
            # JSON scalars with no text of their own. Rendering them would
            # refuse ordinary counters while armed for a one-character secret.
            return False
        # Any remaining object (``Path``, UUID, datetime, a decoder's output)
        # is rendered by the serializer rather than by this walker. Check the
        # two spellings Python would produce for it.
        try:
            rendered = str(item)
        except Exception:
            return True
        if one_turn_secret_value_is_present(values, rendered, redact):
            return True
        try:
            return one_turn_secret_value_is_present(values, repr(item), redact)
        except Exception:
            return False

    return walk(value)


def one_turn_public_text(request: "ChatRequest", value: str | None) -> str | None:
    """Return safe provider metadata, or None when it cannot be proven safe."""
    if value is None or not request.has_one_turn_secrets:
        return value
    redact = request._one_turn_redact
    if redact is None or one_turn_secret_value_is_present(
        request._one_turn_secrets.values(), value, redact
    ):
        return None
    return value


def one_turn_scrubbed_text(request: "ChatRequest", value: str, fallback: str) -> str:
    """Scrub provider prose; use static detail if coverage cannot be proven."""
    redact = request._one_turn_redact
    if redact is None:
        return fallback
    try:
        scrubbed = redact(value)
        if one_turn_secret_value_is_present(request._one_turn_secrets.values(), scrubbed, redact):
            return fallback
        return scrubbed
    except Exception:
        return fallback


def one_turn_safe_log_detail(request: "ChatRequest", error: Any) -> str:
    """Keep provider diagnostics only after active-sink coverage is proven."""
    status = getattr(error, "status", None)
    kind = getattr(error, "kind", None)
    selector = getattr(error, "failing_selector", None)
    if selector is None:
        selector = getattr(error, "attempted_selector", None)
    route = ""
    if selector is not None:
        provider = one_turn_public_text(request, getattr(selector, "provider", None))
        model_id = one_turn_public_text(request, getattr(selector, "model_id", None))
        if provider and model_id:
            route = f" {provider}/{model_id}"
    fallback = (
        f"provider failure{route} "
        f"(status={status!r}, kind={kind!r}, class={type(error).__name__}); "
        "detail withheld for one-turn secret request"
    )
    redact = request._one_turn_redact
    if redact is None:
        return fallback
    try:
        describe = getattr(error, "describe", None)
        detail = str(describe()) if callable(describe) else str(error)
        scrubbed = redact(detail)
        if one_turn_secret_value_is_present(request._one_turn_secrets.values(), scrubbed, redact):
            return fallback
        return scrubbed
    except Exception:
        return fallback


class OneTurnSecretSerializationError(ValueError):
    """An armed one-turn secret reached generic serialization."""


class OneTurnSecretScopeError(ValueError):
    """An armed one-turn secret escaped its exact request scope."""


# Harness-owned channels that can carry a prompt into another agent's history.
# This registry is shared by the native and nested-eval runner. Unknown future
# verbs are dispatch-capable by default; only explicitly read-only verbs pass.
_AGENT_FORWARDING_TOOLS = frozenset({"task", "hub", "send", "sessions", "network"})
_FORWARDING_READ_OPS: dict[str, frozenset[str]] = {
    "hub": frozenset({"list", "peek", "pause", "cancel"}),
    "sessions": frozenset({"list", "info", "stop", "park", "peek", "help"}),
    "network": frozenset(
        {
            "status",
            "ls",
            "show",
            "peers",
            "log",
            "doctor",
            "ready",
            "credentials",
            "definitions_state",
            "mcp_state",
        }
    ),
}


def is_agent_forwarding_call(tool_name: str, arguments: Mapping[str, Any]) -> bool:
    if tool_name not in _AGENT_FORWARDING_TOOLS:
        return False
    operation = arguments.get("op", arguments.get("action"))
    if tool_name == "network" and operation == "sessions":
        return any(
            arguments.get(field) for field in ("create", "engage", "send", "steer", "slash", "text")
        )
    return operation not in _FORWARDING_READ_OPS.get(tool_name, frozenset())


#: ``(before, after, preview_rows, full)`` -- see ``ToolResult._diff_source``.
DiffSourceCarrier = tuple[str, str, tuple[str, ...], tuple[str, ...] | str | None]


class ToolResult(BaseModel):
    """The outcome of executing one ``ToolCall``.

    ``is_error`` marks a NON-throwing failure that should go back to the model
    as a normal tool result (never raise into the loop for model-recoverable
    errors). ``useless`` flags a contextually worthless result (zero-match
    search, timed-out wait) that compaction may elide once consumed; it must
    never be set together with ``is_error`` (errors win).
    """

    tool_call_id: str
    tool_name: str = ""
    content: list[Content] = Field(default_factory=list)
    # Structured payload for renderers, logs and compaction pruning. Never
    # serialized to providers; always a JSON-ish mapping so consumers can
    # index it without probing the value's shape first.
    details: dict[str, Any] | None = None

    @field_validator("content", mode="before")
    @classmethod
    def _route_content_blocks(cls, value: Any) -> Any:
        """``coerce_content_blocks``; see there for the routing rule and why
        it cannot be left to the union (a durable artifact has no ``type``
        to discriminate on and was swallowed as empty text without this)."""
        return coerce_content_blocks(value)

    # Active wall time is captured beside execution, not reconstructed by a
    # replaying surface whose clock starts when it paints the historical row.
    duration_s: float | None = None
    is_error: bool = False
    useless: bool = False

    # Only a native fetch can offer a citation photo. Never accept digests from
    # model arguments, MCP output, transcript details or a previous run.
    _source_photo: tuple[str, AttachmentContent] | None = PrivateAttr(default=None)

    # Private by construction: JSON/MCP producers cannot inject this marker, and
    # the native loop must consume it before hooks or events can publish the row.
    _one_turn_secret: SecretStr | None = PrivateAttr(default=None)

    # The write/edit SOURCE EVIDENCE: the complete raw ``before``/``after``
    # file texts plus the raw rendered diff preview, as
    # ``(before, after, preview_rows, full)``. ``full`` is the COMPLETE raw
    # diff the preview was cut from (``None`` when nothing was cut, the string
    # ``"oversized"`` past the archive ceiling); the seam archives its
    # source-redacted form (``tools/diff_archive``). While it is attached,
    # ``details['diff']`` holds only the withheld receipt. The native loop's
    # seam (``AgentLoop._settle_write_diff``) redacts each COMPLETE side once,
    # masks every preview row whose source line the redactor touched, then runs
    # the ordinary per-hunk seam and publishes that. Hunks hold two context
    # lines, so a registered multi-line value longer than the hunk window never
    # appears whole in the diff and the per-hunk seam alone published its
    # fragments (architect proof on dfc7411: 5 of 10 lines of an edited
    # literal); only the whole file side carries the proof.
    #
    # RAW executor bytes, so it must never reach a public surface: a
    # PrivateAttr is outside ``model_dump``/JSON, and the hooks below drop it
    # from every copy (``model_copy``, ``copy``/``deepcopy``, pickle), because
    # pydantic otherwise carries private state into all of them -- a retained
    # event copy or deep-copied trajectory row would keep raw file text alive.
    # Only the ORIGINAL object carries it; a result that never reaches the
    # seam keeps the withheld receipt (fail-closed by construction).
    _diff_source: DiffSourceCarrier | None = PrivateAttr(default=None)

    def __copy__(self) -> "ToolResult":
        copied = super().__copy__()
        _drop_diff_source(copied)
        return copied

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> "ToolResult":
        copied = super().__deepcopy__(memo)
        _drop_diff_source(copied)
        return copied

    def __getstate__(self) -> dict[Any, Any]:
        state = super().__getstate__()
        private = state.get("__pydantic_private__")
        if isinstance(private, dict) and private.get("_diff_source") is not None:
            state = {**state, "__pydantic_private__": {**private, "_diff_source": None}}
        return state

    def take_diff_source(self) -> DiffSourceCarrier | None:
        """Return and CLEAR the raw source-evidence carrier (single consumption)."""
        source = self._diff_source
        self._diff_source = None
        return source

    @classmethod
    def one_turn_secret(
        cls,
        *,
        tool_call_id: str,
        tool_name: str,
        value: str,
        duration_s: float | None = None,
    ) -> "ToolResult":
        """Build the internal, not-yet-public form of a one-request secret.

        Only the native loop may turn this into a provider overlay. The fixed
        receipt prevents a producer from smuggling the value through public text
        or renderer details; the serializer guard makes an unconsumed marker a
        loud failure instead of a misleading redacted dump.
        """
        if not isinstance(value, str) or not value:
            raise ValueError("One-turn secret value must be a non-empty string.")
        result = cls(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            content=[TextContent(text=ONE_TURN_SECRET_RECEIPT)],
            details=None,
            duration_s=duration_s,
            is_error=False,
            useless=False,
        )
        result._one_turn_secret = SecretStr(value)
        return result

    def _assert_publicly_serializable(self) -> None:
        if self._one_turn_secret is not None:
            raise OneTurnSecretSerializationError(
                "An armed one-turn secret result cannot be serialized."
            )

    @model_serializer(mode="wrap")
    def _reject_unconsumed_secret(self, handler: Any) -> Any:
        self._assert_publicly_serializable()
        return handler(self)

    # Pydantic wraps exceptions raised INSIDE a wrap serializer. These direct
    # guards preserve the API's static exception type; the serializer above is
    # still required for nested event/model serialization.
    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._assert_publicly_serializable()
        return super().model_dump(*args, **kwargs)

    def model_dump_json(self, *args: Any, **kwargs: Any) -> str:
        self._assert_publicly_serializable()
        return super().model_dump_json(*args, **kwargs)

    @property
    def text(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextContent))


def _drop_diff_source(result: "ToolResult") -> None:
    """Clear a copy's raw source-evidence carrier without touching the original's.

    ``super().__copy__`` SHALLOW-copies the private dict, so the copy owns its
    own dict and rewriting it here cannot clear the original's carrier.
    """
    private = getattr(result, "__pydantic_private__", None)
    if isinstance(private, dict) and private.get("_diff_source") is not None:
        object.__setattr__(result, "__pydantic_private__", {**private, "_diff_source": None})


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

MessageRole = Literal["user", "assistant", "tool"]


class Message(BaseModel):
    """One LLM-visible message.

    Identity matters: compaction memoizes token estimates per message object.
    Mutating a message in place (pruning, streaming finalize) MUST call
    ``invalidate_message_cache`` on the compaction cache — see
    ``local_operator.compaction``.
    """

    model_config = ConfigDict(extra="forbid")

    role: MessageRole
    content: list[Content] = Field(default_factory=list)
    # assistant only: requested tool calls for this turn
    tool_calls: list[ToolCall] = Field(default_factory=list)

    @field_validator("content", mode="before")
    @classmethod
    def _route_content_blocks(cls, value: Any) -> Any:
        """``coerce_content_blocks``; see there for the routing rule."""
        return coerce_content_blocks(value)

    # tool only: which call this result answers
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False
    stop_reason: str | None = None  # stop | length | toolUse | refusal | error | aborted
    usage: "Usage | None" = None
    # HOW THE USER PRODUCED THIS ROW'S TEXT, user rows only: "typed", "dictated"
    # or "mixed" (history-based per send — a keystroke AND a dictation both fed
    # the draft since the composer's last accepted send — NOT per-span
    # attribution, which no producer can claim today; do not "fix" this into
    # range tracking). SILENT carriage by design: never rendered, never in
    # copy/export, never read by a provider (every serializer builds its wire
    # row from role/content/tool_calls rather than dumping this model). It is
    # stored on the durable user row so provenance survives a resume, and
    # ``None`` = legacy or unknown — it MUST stay the default, because
    # ``model_dump(exclude_defaults=True)`` is what keeps every pre-existing
    # row byte-identical (``transcript.encode_message_payload``).
    input_mode: Literal["typed", "dictated", "mixed"] | None = None
    # WHICH ROUTE PRODUCED A DICTATION — the extension slot beside
    # ``input_mode``, reserved for the STT cascade: absent/None = the classic
    # path (the server-side transcription hop the desktop has today). An OPEN
    # string on purpose — the resolver that produces the value owns its
    # vocabulary, and the carriage must never fork that behind an enum. Same
    # silence and same byte-identical defaulting rule as ``input_mode``; the
    # two travel as ONE contract revision (``input-mode-v1``).
    input_path: str | None = None
    # Provider-native replay payload (opaque to the harness). NOTE: the loop
    # stores harness bookkeeping under ``provider_payload["details"]`` (tool
    # result metadata for compaction) — wire clients MUST NOT replay that key
    # to providers; it is not provider data.
    provider_payload: dict[str, Any] | None = None
    # Stable id for transcript entries and cache memoization.
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)

    # None distinguishes a row with no admission from an explicit opt-out.
    # Replay must never restore this live intent from a journal declaration.
    _inline_ui_viewer_capable: bool | None = PrivateAttr(default=None)
    # Only the live driver's own prompt may self-stop. The durable harness
    # injection stamp also covers unrelated continuations and replayed rows.
    _loop_iteration: bool = PrivateAttr(default=False)
    # Set only for direct, owner-typed local input; never serialized or
    # recovered from model-visible text, transcript or provider metadata.
    _guard_direct_input: bool = PrivateAttr(default=False)
    # Set by the harness on a row a delegating AGENT wrote (a parent's hub steer,
    # a child's launch prompt): not a person's message, plus the sender's own
    # person stamp (``intent.DelegatedInput``). In memory only, for the same
    # reason as the line above: a replayed or model-written row must never be
    # able to say when a person spoke.
    _delegated_input: DelegatedInput | None = PrivateAttr(default=None)
    # Journal-envelope presentation provenance; never serialized as a Message field.
    _inline_ui_source_version: int | None = PrivateAttr(default=None)
    _inline_ui_overlay: dict[str, Any] | None = PrivateAttr(default=None)

    # Set only on the ephemeral raw copies returned by ChatRequest.wire_messages.
    # Explicit provider encoders may read the content; generic serialization may
    # not silently turn this raw-bearing row into apparently safe public JSON.
    _one_turn_secret: SecretStr | None = PrivateAttr(default=None)

    # Non-serialized internal marker for request-local transient frames (e.g.,
    # PendingTurn's admitted Team Bridge body frame). Never enters wire JSON or
    # transcript dumps; tells provider cache-breakpoint placement not to anchor
    # the tail cache_control marker on a message that vanishes after this turn.
    _ephemeral: bool = PrivateAttr(default=False)

    def _assert_publicly_serializable(self) -> None:
        if self._one_turn_secret is not None:
            raise OneTurnSecretSerializationError(
                "An armed one-turn secret message cannot be serialized."
            )

    @model_serializer(mode="wrap")
    def _reject_unconsumed_secret(self, handler: Any) -> Any:
        self._assert_publicly_serializable()
        return handler(self)

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._assert_publicly_serializable()
        return super().model_dump(*args, **kwargs)

    def model_dump_json(self, *args: Any, **kwargs: Any) -> str:
        self._assert_publicly_serializable()
        return super().model_dump_json(*args, **kwargs)

    @property
    def text(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextContent))

    @staticmethod
    def user(
        text: str,
        images: "Sequence[ImageContent] | None" = None,
        audio: "Sequence[AudioContent] | None" = None,
        documents: "Sequence[DocumentContent] | None" = None,
        **extra: Any,
    ) -> "Message":
        """A user turn, optionally carrying attachments.

        Images follow the text rather than leading it: the prompt says what to
        do with them, and a model reading the instruction first knows what it
        is looking for. Audio follows the images for the same reason with
        one addition: a wire that can carry a recording as its own part shape
        (``input_audio``, ``inline_data``) renders the text and stills it was
        asked about first, so the part order matches the reading order a
        model gets anywhere else.

        EMPTY TEXT YIELDS NO TEXT BLOCK, the same rule ``assistant`` follows
        one method down. It used to emit ``TextContent(text="")`` to "keep the
        shape every provider serializer expects", which was wrong: the block is
        not harmless. The row persists as ``{}`` and Anthropic 400s the WHOLE
        request with "text content blocks must be non-empty" on every later
        turn, because the poisoned row is in history and therefore resent
        forever (#2460). Dropping it is what makes an image-only send store
        ``[{attachment, mime_type}]`` instead of ``[{}, {attachment, ...}]``.
        Whitespace-only text BESIDE an attachment is dropped too (a composer
        artefact, never an utterance); whitespace-only text on its own is kept,
        because it is the whole of what the user sent — see
        ``drop_blank_text_blocks`` for the one rule all writers share.

        A message with no text and no attachments is therefore empty, and every
        wire has to HANDLE that rather than receive a block it cannot use —
        which is not the same as any wire being indifferent to it. Two of them
        needed work for this shape rather than tolerating it by accident: the
        Responses wire gained a backfill for a zero-block user item (an empty
        ``content`` array is a shape it had never sent), and Anthropic drops
        blank text blocks because rows already poisoned on disk cannot be
        repaired by the write side at all. See ``providers.clients``:
        ``_is_empty_assistant``, ``EMPTY_TOOL_RESULT_TEXT`` and
        ``EMPTY_USER_TEXT``.
        """
        content: list[Content] = [
            TextContent(text=text),
            *(images or ()),
            *(audio or ()),
            *(documents or ()),
        ]
        return Message(role="user", content=drop_blank_text_blocks(content), **extra)

    @staticmethod
    def assistant(text: str = "", **extra: Any) -> "Message":
        return Message(role="assistant", content=[TextContent(text=text)] if text else [], **extra)

    @staticmethod
    def tool_result(result: ToolResult) -> "Message":
        """A tool row carrying the harness bookkeeping beside its content.

        ``details``/``useless``/``duration_s`` are written HERE rather than by
        each caller because a caller that forgets them destroys information no
        later surface can rebuild. ``duration_s`` is the executor's MEASURED
        interval; a viewer repainting the row hours later has no clock that
        could recover it.

        That is not hypothetical. ``harness/loop.py::_append_results`` stamped
        the payload onto the message AFTER calling this, so the runtime's rows
        carried it and everyone else's did not — and
        ``AttachedSession._remember_live`` builds the live row for a relayed
        ``tool_execution_end`` through exactly this constructor. The interval
        reached the viewer on the wire (``event.result.duration_s``) and was
        dropped the moment the row was built, so every tool card on a session
        the viewer had WATCHED RUN repainted with a bare ``✓`` and no duration
        (and no diff badge, since ``details`` died on the same line) as soon as
        history was re-rendered — a sidebar switch, for instance. Only the
        newest card looked right, because it is the live-painted widget settled
        by ``_settle_painted_tool_card`` rather than replayed from history.

        Written only when there is something to carry: a bare result keeps
        ``provider_payload`` at ``None``, so rows that never had bookkeeping
        serialize exactly as before and no consumer sees a new empty dict.
        These are harness keys — every provider wire builder constructs its
        tool entry from ``role``/``tool_call_id``/``content`` explicitly, so
        they are structurally incapable of reaching a provider.
        """
        message = Message(
            role="tool",
            content=list(result.content),
            tool_call_id=result.tool_call_id,
            tool_name=result.tool_name,
            is_error=result.is_error,
        )
        if result.details is not None or result.useless or result.duration_s is not None:
            message.provider_payload = {
                "details": result.details,
                "useless": result.useless,
                "duration_s": result.duration_s,
            }
        return message


def _omit_unset_usage_stamp(data: dict[str, Any]) -> dict[str, Any]:
    """Drop unset optional provenance stamps without inflating attach frames.

    Every ``Usage`` subclass's own ``@model_serializer`` must route its result
    through here (see ``session/frontend_state``'s frozen wrappers), because a
    subclass serializer REPLACES this one rather than composing with it.

    Written as a serializer rather than as field metadata on purpose: a
    field-level ``exclude_if`` reads better but only exists in pydantic 2.12+,
    while ``pyproject.toml`` declares ``pydantic>=2.7`` — on 2.7-2.11 it degrades
    to schema metadata and every usage goes back to carrying ``"at_ms": null``,
    invisibly, until the attach frame crosses its 1 MiB socket line limit again
    (review round 1, MINOR 2).
    """
    for field in ("at_ms", "billing_basis", "funding", "openai_service_tier", "account_ref"):
        if data.get(field) is None:
            data.pop(field, None)
    if not data.get("openai_long_context"):
        data.pop("openai_long_context", None)
    if not data.get("reasoning_tokens_reported"):
        data.pop("reasoning_tokens_reported", None)
    return data


#: The call's decode window, carried BESIDE the fields rather than among them.
#:
#: PRIVATE, and that is the whole design (design §9.3, third shape, measured):
#: pydantic keeps a private attribute out of ``model_dump``, so the window travels
#: from the model seam to the frame for ZERO wire bytes — where declaring it as a
#: field cost 9,648 B and then 7,800 B, because a field is in the schema of every
#: value that shares it (a 200-cap list, and 200 roster rows). Measured on the
#: guard's own roster shape: the private pair on all 201 objects is +0 B, and
#: materialising it on the frame's ``last_usage`` value alone is +39 B at ONE
#: occurrence.
#:
#: TWO LEASHES on that. The seam must stamp it where the usage EVENT is handled,
#: not in the stream's ``finally``: ``on_usage`` fires while that generator is
#: suspended at ``yield``, so a late stamp is invisible to the frame's build (and
#: the ledger computes its own, complete value from the same rule). And the
#: consumers must materialise it on ``last_usage`` ONLY — ``usage_components`` is a
#: list of ``FrontendUsage``, whose ``extra="allow"`` WOULD carry it, so a pair put
#: on an object that also feeds that list resurrects the 201-object cost.
_DECODE_WINDOW_ATTR = "_decode_window"


class Usage(BaseModel):
    """Token accounting reported by a provider (or estimated locally).

    ``billing_basis`` is durable per-call provenance stamped at dispatch from
    the credential actually used. The same provider can serve subscription
    and API-key calls in one turn; replay and child aggregation cannot recover
    their payment relationship from its id or from today's logged-in account.
    An unset stamp means legacy/unknown and is omitted from serialized usage.
    """

    #: ``(decode_us, decode_tokens)`` for this call, or unset. See
    #: :data:`_DECODE_WINDOW_ATTR` — private so it costs the wire nothing, and read
    #: through :func:`decode_window_of` so a future shape change is one function.
    _decode_window: tuple[int, int] | None = PrivateAttr(default=None)
    #: The Anthropic response id of the DIAGNOSED request this usage belongs
    #: to, or unset. See :data:`CACHE_DIAGNOSTICS_ID_KEY` — private for the same
    #: zero-frame-bytes reason as the decode window; the transcript encoder is
    #: the one writer that puts it on disk.
    _cache_diagnostics_id: str | None = PrivateAttr(default=None)
    # This is live routing evidence, not durable billing data. Repeating even a
    # tiny field across hundreds of receipts breaks the bounded attach frame.
    # model_copy retains it; a serialized/replayed receipt safely becomes unknown.
    _cache_read_reported: bool | None = PrivateAttr(default=None)
    # Live wire completeness is not a zero token count; keep it off bounded
    # serialized frames, like cache evidence. Legacy/manual usage remains None.
    _token_counts_reported: bool | None = PrivateAttr(default=None)
    # Per-call cache diagnosis stamped by AgentLoop from StreamStartEvent (Anthropic)
    # or StreamEndEvent (Google); private so serialized frames and transcripts pay zero bytes.
    _cache_miss_type: str | None = PrivateAttr(default=None)
    _cache_missed_tokens: int = PrivateAttr(default=0)

    @model_serializer(mode="wrap")
    def _serialize_usage_without_unset_stamp(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Serialize normally, then drop a stamp that was never set."""
        return _omit_unset_usage_stamp(handler(self))

    # Durable per-call credential provenance: a provider can serve both plan and
    # API-key traffic, so consumers cannot reconstruct this from its id later.
    billing_basis: str | None = None
    # A finer distinction *within* a billing basis, not another price or a
    # credit balance. Never infer the funding of historical bills from today's
    # credentials. Absent on legacy calls and when no finer source is known.
    funding: str | None = None
    # Opaque, non-secret id of the ACCOUNT that served this call (see
    # ``providers.account_ref``). Same legacy/unknown-means-omitted rule as
    # ``billing_basis``; never an email, org name, or raw IdP id.
    account_ref: str | None = None

    # Only the actual public adapter can assert this per-call pricing tier;
    # unknown legacy/gateway receipts stay false. Omitted when false to avoid
    # adding bytes to every usage on the bounded attach frame.
    openai_long_context: bool = False
    # Only first-party dispatches can identify this tier. None is legacy or
    # unrelated; "unknown" means a qualifying call had no trustworthy terminal
    # tier. Persist it per call so a fold cannot turn uncertainty into a price.
    openai_service_tier: Literal["default", "fast", "unknown"] | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    # The TTL split of ``cache_write_tokens`` when the provider reports one
    # (Anthropic's ``usage.cache_creation.ephemeral_5m_input_tokens`` /
    # ``ephemeral_1h_input_tokens``). SUBSETS of ``cache_write_tokens``, never
    # added on top — the docs state ``cache_creation_input_tokens`` equals their
    # sum, and every existing consumer of ``cache_write_tokens`` stays correct.
    # They exist because the two TTLs are priced differently (1.25× vs 2× base):
    # once the Anthropic client starts writing 1h entries on large contexts,
    # analytics needs to tell the two apart to know whether the trade paid off.
    # Both stay 0 on providers without a TTL split, and on an Anthropic response
    # that omits the ``cache_creation`` object (older API versions).
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    context_tokens: int | None = None  # provider-reported full context size if given
    # The reasoning/thinking slice of ``output_tokens`` when the provider
    # breaks it out (OpenAI ``output_tokens_details.reasoning_tokens``). Kept
    # as a SUBSET of ``output_tokens`` — never added on top — so callers that
    # only read ``output_tokens`` stay correct, and the analytics recorder can
    # split output into thinking vs generation (``output_tokens`` minus this).
    # Anthropic bills thinking inside ``output_tokens`` without a separate
    # count, so this stays 0 there and the whole output reads as generation,
    # which is the honest thing to report when the wire does not separate it.
    reasoning_tokens: int = 0
    # Whether the provider explicitly reported ``reasoning_tokens`` on the wire
    # (including an explicit ``0``), distinct from omitting the field or sending
    # an invalid/negative count. Omitted from serialized dicts when False so
    # legacy transcripts and bounded attach frames add zero bytes.
    reasoning_tokens_reported: bool = False
    # Provider-reported dollar cost for this one request, when the provider
    # precomputes billing (OpenRouter's ``usage.cost``). This is the ground truth
    # a caller must prefer over any token×rate reconstruction: the provider has
    # already applied per-route pricing, reasoning-token splits, cache discounts
    # and time/value overrides that a single flat table price cannot express.
    # ``None`` means "not reported" and is distinct from a real ``0.0`` (a call
    # the provider billed as free) — the same three-way split the TUI's
    # ``None``-vs-``$0.0000`` contract already draws.
    usd_cost: float | None = None
    # Epoch milliseconds in UTC when the PROVIDER reported this usage. The window
    # a time-of-use tariff is evaluated in is a property of the CALL, not of when
    # somebody later read the ledger: a restored session or an attached receipt
    # priced at view time is wrong by up to 2x in either direction, and this
    # stamp is the call's own answer. Stamped where a provider response is parsed
    # (``providers/clients.py``); an aggregate leaves it unset — a turn's folded
    # total and a child's lifetime total carry their provenance in
    # ``cost_components`` instead, exactly as they already do for ``usd_cost``
    # (see ``harness/jobs._merge_accounting_component`` for the one fold that
    # keeps a stamp, and only while every call it merges shares it).
    #
    # SERIALIZATION is load-bearing here, not tidiness: the field is set on every
    # wire usage and unset on every aggregate, and the attach frame serializes up
    # to 80,000 usages in its worst-case roster — so a literal ``"at_ms": null``
    # on each one cost 8 KB of a frame that had 3 KB of headroom and pushed it past
    # the 1 MiB socket line limit (``tests/unit/session/test_attach_frame_size``).
    # Unset stamps are dropped by :func:`_omit_unset_usage_stamp` instead. That is
    # also the honest wire shape — "absent" and "None" mean the same thing to
    # every reader (``tariff.moment_for`` reads the stamp duck-typed off an object
    # OR a mapping) — it is still serialized wherever it IS set, so it travels the
    # wire and the checkpoint, and a legacy transcript's bytes are unchanged.
    at_ms: int | None = None
    # A record-time table estimate is durable money, but NOT a provider receipt.
    # Keeping the provenance separate lets offline viewers/resumes retain known
    # spend without pretending the provider reported a bill or repricing history.
    estimated_usd_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    # Aggregate-only copies of the calls behind this usage. Token buckets alone
    # cannot preserve which calls carried authoritative provider receipts and
    # which still need a table estimate; keeping the components lets money be
    # priced call-by-call without billing the aggregate tokens a second time.
    # Wire/provider usages leave this empty. Parent turns and child ledgers fill
    # it while folding message usages together.
    cost_components: list["Usage"] = Field(default_factory=list)
    # Serving identity, stamped by the failover layer from the on-the-wire
    # ``ChatRequest`` (the spec that actually went out). The analytics recorder
    # used to read ``request.model`` off the ORIGINAL ChatRequest, which still
    # names the session primary after ``stream_with_failover`` rewrites the
    # request to a fallback — every Grok call then landed under
    # ``anthropic/claude-opus-4-8`` and was priced at Opus rates. These fields
    # are the honest channel: a primary success, an isolated/naming call
    # (``route_state`` is None), and a mid-turn failover all carry the spec
    # that served THIS attempt. ``None`` means "not stamped"; the recorder
    # then falls back to ``request.model``.
    provider: str | None = None
    model_id: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CustomMessage(BaseModel):
    """Host-authored transcript entry that renders into LLM context via
    ``convert_to_llm``. Subclass-free extension: ``custom_type`` discriminates
    (``"compaction_summary"``, ``"skill_prompt"``, ``"wake_prompt"``,
    ``"handoff"``, ...), ``details`` carries the typed payload.

    ``id`` is the stable transcript entry id: the transcript persists it
    verbatim (never mints a new one) and ``convert_to_llm`` must carry it
    onto the rendered message, so ``first_kept_entry_id`` can reference a
    rendered custom entry and replay still finds it.

    The two callables are aside commit/discard hooks (see module docstring);
    they are never serialized. ``on_commit`` fires when the message is
    actually injected into context; ``on_discard`` fires when the aside is
    dropped as stale at injection time.
    """

    model_config = ConfigDict(extra="allow")

    custom_type: str
    attribution: Literal["user", "agent", "system"] = "system"
    details: dict[str, Any] = Field(default_factory=dict)
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    on_commit: Callable[[], None] | None = Field(
        default=None, exclude=True, json_schema_extra={"compare": False}
    )
    on_discard: Callable[[], None] | None = Field(
        default=None, exclude=True, json_schema_extra={"compare": False}
    )
    # Non-serialized internal marker propagated to the rendered Message so
    # transient frames (PendingTurn body frames) are skipped when placing the
    # tail prompt-cache breakpoint.
    _ephemeral: bool = PrivateAttr(default=False)
    # A hub note / ask a parent agent wrote: the sender's person stamp, in
    # memory only (see ``Message._delegated_input``).
    _delegated_input: DelegatedInput | None = PrivateAttr(default=None)
    # Attended surface + inline-UI viewer capability for Aida's first-run
    # hidden greeting wake (in memory only, never serialized to transcript).
    _aida_greeting_surface: str | None = PrivateAttr(default=None)
    _inline_ui_viewer_capable: bool = PrivateAttr(default=False)
    # A queued answer can interrupt desktop presentation, never opt into it.
    _inline_ui_driver_veto: bool = PrivateAttr(default=False)


class StaleAside:
    """Returned by an aside thunk when its payload is stale at injection
    time. Carries the originating :class:`CustomMessage` so the loop can fire
    its ``on_discard`` hook; the message itself is never injected. (A plain
    ``None`` thunk result is dropped silently — producers that need the
    discard receipt must return this instead.)"""

    __slots__ = ("message",)

    def __init__(self, message: CustomMessage) -> None:
        self.message = message


AgentMessage = Message | CustomMessage

#: What evaluating an aside yields: a live message to inject, a stale-receipt
#: so the producer's ``on_discard`` still fires, or nothing at all.
AsideResult = AgentMessage | StaleAside | None
#: A queued aside is either a ready message or a thunk evaluated at the
#: injection boundary. The thunk form is the point: a payload that went stale
#: while the turn ran can withdraw itself instead of being injected.
Aside = AsideResult | Callable[[], AsideResult]


# ---------------------------------------------------------------------------
# Abort signal
# ---------------------------------------------------------------------------


# Keep this before ToolContext so Pydantic can finish the base callback schema
# at declaration time, without needing to resolve it in a subclass's module.
class AbortSignal:
    """asyncio-flavored AbortSignal. Composable via :meth:`any_of`.

    The loop and every tool receive one; aborting sets the event, and long
    operations ``await signal.wait()``-race their work against it.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self.reason: str | None = None
        # Watcher tasks created by ``any_of``; kept so they can be cancelled
        # when the combined signal fires or is no longer needed (otherwise
        # they leak for the lifetime of the watched signals).
        self._watchers: set[asyncio.Task[None]] = set()

    def abort(self, reason: str = "aborted") -> None:
        if not self._event.is_set():
            self.reason = reason
            self._event.set()
        self._cancel_watchers()

    def cancel(self) -> None:
        """Cancel any watcher tasks without aborting (the combined signal is
        no longer needed — e.g. the run that wired it has ended)."""
        self._cancel_watchers()

    def _cancel_watchers(self) -> None:
        watchers, self._watchers = self._watchers, set()
        for task in watchers:
            if not task.done():
                task.cancel()

    @property
    def aborted(self) -> bool:
        return self._event.is_set()

    @property
    def watchers(self) -> tuple[asyncio.Task[None], ...]:
        return tuple(self._watchers)

    async def wait(self) -> None:
        await self._event.wait()

    @staticmethod
    def any_of(*signals: "AbortSignal") -> "AbortSignal":
        """Combine signals: aborts when any input aborts. Watcher task
        references live on the combined signal and are cancelled when it
        fires or :meth:`cancel` is called. With no running event loop the
        watchers cannot be created — return an already-aborted signal rather
        than silently dropping aborts."""
        combined = AbortSignal()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            combined.abort("no running event loop")
            return combined

        for sig in signals:
            if sig.aborted:
                combined.abort(sig.reason or "aborted")
                return combined

        async def _watch(sig: "AbortSignal") -> None:
            await sig.wait()
            combined.abort(sig.reason or "aborted")

        for sig in signals:
            task = loop.create_task(_watch(sig))
            combined._watchers.add(task)
            task.add_done_callback(combined._watchers.discard)
        return combined


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class AgentToolUpdate(BaseModel):
    """A partial result streamed from a running tool."""

    content: list[Content] = Field(default_factory=list)
    # Same contract as ``ToolResult.details``: a mapping or nothing.
    details: dict[str, Any] | None = None

    @field_validator("content", mode="before")
    @classmethod
    def _route_content_blocks(cls, value: Any) -> Any:
        """``coerce_content_blocks``; see there for the routing rule."""
        return coerce_content_blocks(value)


# --- capability contracts carried on ToolContext ---------------------------
#
# These are Protocols rather than concrete classes for two reasons: the
# harness must not import the session/app layers that own the
# implementations, and hosts (and tests) legitimately supply their own
# stand-ins. They are ``runtime_checkable`` because pydantic validates an
# arbitrary-type field with ``isinstance``.


@runtime_checkable
class WakeSchedulerProtocol(Protocol):
    """The slice of a wake scheduler the ``wake`` tool drives.

    Implemented by :class:`local_operator.harness.wake.WakeScheduler`. The tool
    only ever reads the current list and writes a replacement, so the
    arming/timer half of the scheduler stays out of the contract.
    """

    @property
    def schedules(self) -> Sequence[WakeSchedule]:
        """The complete OWNED view: runnable rows plus held (pending) ones.

        A held handle is a schedule this runtime still owns — its successor
        one-shot has not been handed over yet — so its id is taken. Every
        caller that asks "which ids exist / are free?" (the tool's
        create/cancel/edit, the cap count, the desktop owner helpers, the video
        check-wake) must read THIS, never a runnable-only list, or a create can
        allocate a handle a draining fire already reserved and be discarded when
        the handover lands. What the timer may actually run is the scheduler's
        own affair (:attr:`armed_schedules` on the concrete class); a reader that
        wants "what can fire here" rather than "what exists" must ask for it.
        """
        ...

    #: OPTIONAL capability, deliberately NOT a member of this protocol: a host
    #: that cannot report a live reservation (a read-only snapshot facade, a
    #: reduced test host) must stay a valid ``WakeSchedulerProtocol`` rather than
    #: fail ``isinstance``. ``tools.builtin`` probes it with ``getattr`` and reads
    #: the empty set when it is absent — the honest "no live phase known" answer,
    #: never a fabricated ``pending`` flag. The concrete ``WakeScheduler`` and any
    #: cross-process view that mirrors it implement it as
    #: ``()->frozenset[str]`` returning the ids held for the successor.

    async def update(self, schedules: list[WakeSchedule]) -> None: ...


@runtime_checkable
class MonitorSchedulerProtocol(Protocol):
    """The slice of a monitor scheduler the ``monitor`` tool drives.

    Implemented by :class:`local_operator.monitors.scheduler.MonitorScheduler`.
    The tool reads the list and calls ``create``/``cancel``; the create path
    lives on the SCHEDULER rather than in the tool because it needs state the
    tool cannot see — the live counters (a disabled row reactivates), the
    dedupe identities, the never-reused id sequence, and the read-only
    validator backed by the session's own tool inventory. Keeping it there is
    also what lets the run-time re-check and the arm-time gate share one
    implementation.
    """

    @property
    def monitors(self) -> Sequence[MonitorSpec]: ...

    async def update(self, monitors: list[MonitorSpec]) -> None: ...

    async def create(self, request: Mapping[str, Any], *, cwd: str) -> dict[str, Any]: ...

    async def cancel(self, monitor_id: str) -> dict[str, Any]: ...

    def index_rows(self) -> list[dict[str, Any]]:
        """Spec fields plus runtime health, the shape the index and list share.

        One producer for the session's derived index entry, the ``monitor
        list`` rendering and (later) the TUI band, so those cannot disagree
        about what a row says.
        """
        ...


@runtime_checkable
class PeerArrivalProtocol(Protocol):
    """A wakeable signal that a message FOR THE MODEL landed mid-turn.

    Named for its first producer (an inbound peer message, ``lop send``) but
    the contract is wider: every path that parks something for the model to
    read at the next injection boundary marks it — a mailbox delivery, a
    scheduled wake firing while a turn is busy, and a ``hub`` note or
    question queued as an aside. They share one signal because a parked
    ``wait`` cares about exactly one thing, "is there something new to read",
    and a path left out of this set is a message the waiting model does not
    see until its budget expires (up to an hour now, review round 1 of the
    sized-waits change). :meth:`arrivals` keeps the kinds apart so the wake
    can tell the model WHY it woke instead of blaming every wake on a peer.

    Exists so a blocking tool can park on this WITHOUT importing the
    session. ``wait`` is the only consumer today and the only one that should
    be: it is a read-only sleep, so waking it early costs nothing, and the
    message it wakes for is already in the session's journal or queues by
    then. Do NOT reuse this to preempt a MUTATING tool — mailbox delivery and
    courtesy wakes are non-interrupting by contract
    (``guides/peer-messaging/GUIDE.md``, ``Session._has_urgent_steering``),
    and cancelling a ``bash`` mid-side-effect to hand the model "skipped" is
    a price only a human pressing Esc gets to charge.

    Threading: the session's implementation sets the event on the loop that
    owns the session, because every registrant path hops there first
    (``mobile/tui_handle.py``, ``session/runtime/serving.py`` both use
    ``run_coroutine_threadsafe``). A future caller that invokes
    ``receive_peer_message`` from its own thread WITHOUT that hop would need
    ``loop.call_soon_threadsafe`` — ``asyncio.Event.set`` is not thread-safe.
    """

    def event(self) -> asyncio.Event:
        """An Event set on each inbound message.

        Never cleared by the producer. Consumers snapshot :meth:`count` before
        parking and compare after waking, which is what makes a message that
        arrives BETWEEN two parks impossible to miss.
        """
        ...

    def count(self) -> int:
        """Monotonic count of inbound messages delivered to this session."""
        ...

    def arrivals(self) -> Mapping[str, int]:
        """Monotonic per-kind counts summing to :meth:`count`.

        Kinds are the producer's vocabulary (``peer_message``, ``wake``,
        ``hub_message``); a consumer that snapshots this before parking can
        name every kind that landed while it slept, which is how ``wait``
        reports "a scheduled wake fired" rather than a generic wake-up.
        """
        ...


@runtime_checkable
class VariableStoreProtocol(Protocol):
    """The slice of a variable store the variables tools read.

    Implemented by :class:`local_operator.variables.VariableStore`. Listing
    yields names only — values are pulled one at a time — so the store's
    denylist stays the single gate on what the model can see.
    """

    def names(self) -> list[str]: ...

    def get(self, name: str) -> str | None: ...

    def read(self, name: str) -> str:
        """Resolve ``name`` or raise ``KeyError`` when unknown or denied."""
        ...

    def store_credential(
        self,
        raw_key: str,
        value: str,
        source: Literal["command", "ask", "vault"] = "command",
        *,
        trim: bool = True,
    ) -> Any:
        """Capture a session-only secret. See :class:`local_operator.variables.VariableStore`."""
        ...

    def forget_credential(self, raw_key: str) -> bool: ...

    def clear_credentials(self) -> int: ...

    def credential_names(self) -> list[str]: ...

    def list_credentials(self) -> list[Any]: ...

    def credential_env(self) -> dict[str, str]: ...

    def redact(self, text: str) -> str: ...

    def acquire_scoped_redaction(self, value: str) -> str: ...

    def release_scoped_redaction(self, token: str) -> bool: ...


@runtime_checkable
class BrowserSurfaceProtocol(Protocol):
    """Mutable handle to the host browser surface a session has open.

    The browser tool records the handle here on ``open`` and every later
    action drives that surface instead of leaking a fresh one per call.
    """

    surface_id: str


class BrowserSurface:
    """The concrete :class:`BrowserSurfaceProtocol` a HOST owns.

    Deliberately host-owned rather than created by the tool on demand: the
    session rebuilds its :class:`ToolContext` at the start of EVERY turn, so a
    handle the tool stashed on the context survived only the turn that opened
    it. That broke the ordinary shape of browsing ("open X" then, next
    message, "click Y") and stranded a cmux tab per turn that nothing could
    close. Injected like ``wake_scheduler``, the surface outlives the context
    and session teardown can close it.

    Lives here beside the protocol, and holds no cmux knowledge, so a host can
    own one without importing the tool layer.
    """

    __slots__ = (
        "surface_id",
        "resource",
        "extension_update_notified",
        "parent_session_id",
        "handed",
        "handed_to",
        "late_handoff_to_parent",
        "terminal_cleanup_generation",
    )

    def __init__(self, resource: Any = None, *, parent_session_id: str = "") -> None:
        self.surface_id = ""
        # Host-owned persistence stays outside the harness import graph.
        self.resource = resource
        # The child runner alone consumes this exact failed-close marker after
        # disposal, while it still owns the live job's resume fence.
        self.terminal_cleanup_generation: str = ""
        # Whether the tool has already spent its ONE line telling the agent that
        # a newer browser extension exists. It lives HERE, on the host-owned
        # holder, because the ToolContext is rebuilt at the start of every turn
        # and a flag stashed on it would reset the next turn — re-billing the
        # same sentence forever. Read through `getattr` by the tool (see
        # `_browser_update_note`), deliberately NOT added to
        # `BrowserSurfaceProtocol`: that protocol is `@runtime_checkable`, so a
        # new member would make every other implementor fail its isinstance
        # check for a purely advisory flag.
        self.extension_update_notified = False
        # CHILD → PARENT BROWSER HANDOFF (2026-11-11, session 363d303f3e48).
        #
        # A subagent that opened a tab for a HUMAN (a sign-in, a site approval)
        # used to end, have its teardown close that tab, and still tell the
        # operator "the tab is open" — twice in one evening the operator was sent
        # to a tab that no longer existed. A child's lifetime is one task; a
        # human's sign-in is not bounded by it. So a child's RETAINED surface is
        # not closed when the child ends: it is handed to the parent session,
        # which owns it from then on (lists it as its own, closes it, and closes
        # it on its own teardown, or hands it further up if it is a child too).
        #
        # * ``parent_session_id`` — the session a retained tab is handed to when
        #   this (child) session ends; "" for a top-level session, whose
        #   teardown simply closes. The browser tool reads it to tell a child,
        #   at open/retain time, exactly what will happen to its tab.
        # * ``handed`` — surfaces children handed to THIS session: a list of
        #   :class:`HandedBrowserSurface`. Each keeps the CHILD's ownership
        #   resource, because the host fences owner calls on the scope's
        #   ``requester``/``owner_proof``/``owner_generation`` params, not on the
        #   connection, so the parent speaking with the child's record is
        #   byte-identical to the child speaking — no host protocol change.
        # * ``handed_to`` — set on the CHILD once its surface was handed, so its
        #   own disposal does not close the tab the parent now owns.
        # * ``late_handoff_to_parent`` — set on a CHILD by its runner once a live
        #   parent took its handoff. A grandchild still RUNNING when this child
        #   ends is cancelled by this child's dispose and hands its tab here
        #   AFTER the handoff already ran (review R1); with this set, dispose
        #   leaves those late arrivals in ``handed`` for the runner to pass up
        #   (``subagent._hand_up_late_browser_surfaces``) instead of closing a
        #   tab a human may be using. Unset (top-level, or no live parent),
        #   dispose closes them, since nobody else would.
        self.parent_session_id = parent_session_id
        self.handed: list[HandedBrowserSurface] = []
        self.handed_to = ""
        self.late_handoff_to_parent = False


@dataclass
class HandedBrowserSurface:
    """One browser surface a finished child handed to this (parent) session.

    ``surface_id`` is the full capability token (never printed whole — see
    ``public_surface_label``); ``resource`` is the child's
    ``BrowserResource``, the only identity the host will accept owner calls
    for this scope from; ``from_session`` is the child that opened it, named
    in the parent's listing so the parent knows why it holds a tab it never
    opened; ``reason`` is the retention reason the child recorded.
    """

    surface_id: str
    resource: Any
    from_session: str
    reason: str = ""


@runtime_checkable
class JobManagerProtocol(Protocol):
    """The slice of ``harness.jobs.AsyncJobManager`` the tools drive.

    Declared HERE rather than importing the manager because ``harness.jobs``
    imports THIS module: annotating ``ToolContext.jobs`` with the concrete
    class would be an import cycle. Exposes exactly what ``wait``/``job``
    and cancellation need (get, list, cancel) and nothing more — spawning
    reaches the manager through session-installed launcher closures, never
    through this surface, so the tools cannot touch the manager's
    registration or delivery internals. Return types stay ``Any`` for the
    same edge reason: the ``AsyncJob`` row type cannot be named on this side
    of the cycle.
    """

    def get(self, job_id: str, *, registrant_id: str | None = None) -> Any: ...

    def list(self, *, registrant_id: str | None = None) -> list[Any]: ...

    async def cancel(self, job_id: str, *, registrant_id: str | None = None) -> bool: ...

    # Three methods are deliberately NOT declared here: ``settled_event``
    # (event-driven ``wait``) and ``append_output``/``read_output`` (the live
    # output channel behind ``jobs(op="peek")``).
    #
    # This Protocol is ``runtime_checkable`` and ``ToolContext.jobs`` validates
    # against it, so every method added becomes mandatory for every existing
    # implementation — a host, an embedder's manager, or a test double written
    # against the older surface would stop validating the moment it shipped.
    # Adding the output pair here really did break eight such doubles outright.
    #
    # Each caller therefore probes with ``getattr`` and degrades: ``wait`` falls
    # back to polling (``tools.builtin._await_any_settled``), and peek reports
    # "this manager records no live output" (``tools.builtin._peek_job``, and
    # bash's output mirror). That costs one branch and keeps the capability
    # opt-in for third-party managers rather than breaking them.


@runtime_checkable
class SubagentLauncher(Protocol):
    """Spawn a one-shot child session on the session's job manager.

    ``agent`` selects the tier: ``"task"`` is the full child, ``"scout"`` a
    read-only research child (its tool inventory is filtered to retrieval that
    changes nothing — local lookups plus web search/fetch — never to edits or
    execution). ``effort`` routes to a configured model tier (``lo``/``med``/
    ``hi`` in ``values.subagents.models``); omission keeps role pins, otherwise
    the parent's model. ``model="inherit"`` bypasses role pins; an exact
    ``provider/id`` pins this run. Model and effort are mutually exclusive.
    """

    def __call__(
        self,
        label: str,
        prompt: str,
        *,
        agent: str = "task",
        effort: str | None = None,
        model: str | None = None,
    ) -> str: ...


# Both models are NESTED in the ask tool's JSON schema, so their docstrings ride
# in the tools array of every request. The reasoning therefore lives in comments
# here and the docstrings stay one line — the same reason the other tool params
# models in `tools/builtin.py` carry no prose.
#
# `description` exists because the labels a model writes are short by necessity:
# a row reading `Escalate it` cannot say what escalating costs, and the prose
# version of this surface (lettered options printed into the transcript) always
# carried that second clause.
class AskOption(BaseModel):
    """One selectable answer on an ``ask`` question."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, description="The answer, as one short line.")
    description: str = Field(
        default="", description="One line under the label: what choosing it means."
    )


# Two options is the FLOOR, not a style preference: a one-option question is an
# announcement, and rendering it as a picker asks the user to ratify a decision
# that has already been made. A model with nothing to choose between should say
# so in prose instead.
#
# `recommended` indexes `options` and is validated rather than clamped: a silent
# clamp would preselect and visibly endorse a DIFFERENT option than the model
# meant to. Out of range is therefore an error the model can correct, and the
# bounds check has to run BEFORE the hoist below — reordering against an index
# that indexes nothing would turn that error into a scramble.
#
# Once the index is known good the recommended option is MOVED to the top and
# `recommended` becomes 0. Normalising in the model rather than in the picker is
# what makes it an invariant instead of one host's habit: the mobile wire
# (`local_operator/mobile/types.py`) now carries the marker alongside the option
# labels, so a surface that REBUILDS the question can draw a badge — but the
# PHONE still has no `recommended` concept and ignores the key, so there
# POSITION remains the only channel the recommendation has and the hoist stays.
# A surface that renders options in authored order would silently drop it. And
# even where the marker does render, a recommendation the user has to hunt for
# three rows down is a weaker recommendation than the same words at the top.
#
# The marker indexes `options` AS CARRIED, never the authored order: a consumer
# that re-sorts the list and keeps the index moves the badge to the wrong row.
#
# A MULTI-select may recommend several rows, so the AUTHORED `recommended` is
# `int | list[int]`. The wire keeps the old contract anyway: after validation
# `recommended` is ALWAYS `int | None` (0 or None, never a list), so every
# client and every stored row that only knows the int still shows the first
# pick correctly. The rest of the set rides a second, derived field,
# `recommended_all`, which is `[0..k-1]` and present only when k >= 2 — the
# listed rows are hoisted to the top IN THE ORDER THE MODEL LISTED THEM (that
# order is its ranking), then everything else in authored order. It is declared
# (so `model_dump()` -> `model_validate()` is a fixed point; the model forbids
# extras) but hidden from the published tool schema with `SkipJsonSchema`,
# because it is derived output, not something the model should author. Nothing
# is PRE-TICKED: on a multi-select the visible ticks are the answer, and the
# user builds them (see the pinned picker test). Consumers read
# `recommended_rows`, never `recommended`, so a set cannot be half-drawn.
#: The longest suggested command an ask may carry, in characters (after strip).
#: A one-liner the user is expected to READ before running it; the desktop's
#: Run confirmation shows the exact bytes untruncated, so the cap keeps that
#: dialog legible and bounds what a row adds to every frame that carries it.
ASK_COMMAND_MAX_CHARS = 500

#: Unicode categories a suggested command may not contain. ``Cc`` covers C0,
#: DEL and C1 — newline, carriage return, tab and ESC — so one command can never
#: smuggle a second line, an Enter, or a bracketed-paste terminator into the
#: terminal it is typed into. ``Cf`` covers bidi overrides, zero-width
#: characters and the BOM, which make the bytes a user reviews differ from the
#: bytes that run (Trojan Source). ``Zl``/``Zp`` are line/paragraph separators
#: some terminals and renderers treat as a newline.
_ASK_COMMAND_REFUSED_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})

#: ``Zs`` (space separators) is refused too, except the plain ASCII space. A
#: NO-BREAK SPACE, an en/em space or an ideographic space reads as a word break
#: in the dialog, but the shell does not split on it: ``echo<U+00A0>hi`` runs
#: as one word and fails with "command not found". Same class as ``Cf`` — the
#: bytes the user reads are not the bytes that run — so the same rule names the
#: code point back to the model instead (round 1, Q3).
_ASK_COMMAND_ALLOWED_SPACE = " "


def ask_command_problem(command: str) -> str | None:
    """Why ``command`` (already stripped) cannot ride an ask, or ``None``.

    The ONE rule for the ``AskQuestion.command`` field, shared by the tool's
    validator and by ``asks/queue._question_shape`` (which re-applies it to rows
    that reach the queue without passing the tool, e.g. a hand-built or older
    projection), so the two can never drift. Characters are REFUSED, never
    stripped: the message goes back to the model, which can correct the
    command, whereas silently rewriting it would put a command in front of the
    user that nobody wrote.
    """
    if not command:
        return "command is empty; omit it instead"
    if len(command) > ASK_COMMAND_MAX_CHARS:
        return f"command is longer than {ASK_COMMAND_MAX_CHARS} characters"
    for char in command:
        category = unicodedata.category(char)
        if category in _ASK_COMMAND_REFUSED_CATEGORIES or (
            category == "Zs" and char != _ASK_COMMAND_ALLOWED_SPACE
        ):
            return (
                f"command must be one plain line: U+{ord(char):04X} "
                f"({unicodedata.name(char, 'control character')}) is not allowed"
            )
    return None


class AskQuestion(BaseModel):
    """One question the ``ask`` tool puts to the user."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        min_length=1,
        description="Stable key for this question.",
    )
    question: str = Field(
        min_length=1,
        description="One-sentence plain-language question (no jargon).",
    )
    options: list[AskOption] = Field(
        default_factory=list,
        description="Choices (min 2; empty if secret).",
    )
    multi: bool = Field(default=False, description="Allow multiple selections.")
    recommended: int | list[int] | None = Field(
        default=None,
        description=(
            "Recommended 0-based index (list if multi); hoisted/badged. "
            "If clearly right & reversible, act — don't ask."
        ),
    )
    # Derived, never authored: see the comment above the class.
    recommended_all: SkipJsonSchema[list[int] | None] = None
    secret: bool = Field(
        default=False,
        description=(
            "Masked credential input (check `secret` store first; stored under `id`, value hidden)."
        ),
    )
    persist: bool = Field(
        default=False,
        description="With secret=true, also save to encrypted long-term store.",
    )

    # A SUGGESTED terminal command for the user (e.g. `glab auth login`), so a
    # surface can offer it as an action instead of the user copying inline code
    # out of the prose: the desktop app types it into a NEW terminal tab on the
    # device showing the card (Insert) or, after a confirmation dialog, types
    # and runs it (Run). Nothing ever runs it without that click + confirm. One
    # per question, not per option, to keep the card to one action row. Allowed
    # with `secret` ("run `gh auth token`, paste the result"). The field is
    # absent from a stored row unless supplied (`_question_shape`), and bridge
    # rows never carry it: another team's agent may not hand the operator a
    # command. The description is deliberately short — it rides every request's
    # tools array (see the two ask ledgers in AGENTS.md "The ask queue").
    command: str | None = Field(
        default=None,
        max_length=ASK_COMMAND_MAX_CHARS,
        description=(
            "One-line command ONLY when you cannot run/launch it yourself. " "Include cd if needed."
        ),
    )
    # WHICH DEVICE the command is for. The desktop's terminal is a node-pty on
    # the machine showing the card, which for a mesh-remote conversation is NOT
    # the machine the agent works on: `glab auth login` meant for the agent's
    # box would sign in the viewer's Mac instead. So the model names the
    # target, and the desktop offers one-click Run only when the terminal it
    # would type into IS that device (Insert/copy stay available everywhere).
    # "agent" is the default because nearly every suggested command fixes the
    # agent's own environment; "user" is for the operator's own computer
    # ("glab is signed out on your Mac"). Only valid alongside `command`, and
    # stamped "agent" on validation when omitted, so a stored row always
    # carries an explicit target and a consumer never has to guess a default.
    command_target: Literal["agent", "user"] | None = Field(
        default=None,
        description=(
            "Target: 'agent' (default) or 'user' (their box); "
            "one-click run only on right device."
        ),
    )

    @field_validator("command", mode="before")
    @classmethod
    def _strip_command(cls, value: object) -> object:
        # Strip BEFORE the `max_length` constraint runs, so the cap is measured
        # on the command the user will see — the same order the queue path
        # (`asks/queue._carried_command`) uses. As a plain (after) validator the
        # strip ran too late: `" " + "x" * 500` was refused by pydantic's
        # length check though the stripped command is exactly at the cap
        # (round 1, n1/Q2). `max_length` stays on the Field so the published
        # schema's `maxLength` hint, and the ledgers measuring it, are unchanged.
        return value.strip() if isinstance(value, str) else value

    @field_validator("command")
    @classmethod
    def _one_line_command(cls, value: str | None) -> str | None:
        # A field validator, not part of `_shape`: `_shape` returns early for a
        # secret question, and the command rule applies to both kinds.
        if value is None:
            return None
        value = value.strip()
        problem = ask_command_problem(value)
        if problem is not None:
            raise ValueError(problem)
        return value

    @model_validator(mode="after")
    def _shape(self) -> "AskQuestion":
        # Command target first: `_shape` returns early for a secret question
        # below, and a secret question may carry a command too.
        if self.command is None:
            if self.command_target is not None:
                raise ValueError("command_target only applies with a command")
        elif self.command_target is None:
            self.command_target = "agent"
        if self.secret:
            # A secret question is a masked paste, not a picker. Options and
            # multi-select have no meaning there, and a recommended option
            # would preselect a choice nobody can see. The id IS the
            # credential key, so it has to survive normalize_credential_key.
            if self.options:
                raise ValueError("a secret question has no options; the answer is a pasted value")
            if self.multi:
                raise ValueError("a secret question cannot be multi-select")
            if self.recommended is not None or self.recommended_all is not None:
                raise ValueError("a secret question has no options to recommend")
            from local_operator.variables import normalize_credential_key

            if normalize_credential_key(self.id) is None:
                raise ValueError(
                    "a secret question's id must be a usable credential key "
                    "(letters, digits, underscores)"
                )
            return self
        if self.persist:
            # `persist` is meaningless without a secret to persist, and a model
            # that set it on an ordinary question has misunderstood something
            # worth correcting rather than ignoring silently.
            raise ValueError("persist only applies to a secret question")
        if len(self.options) < 2:
            raise ValueError("at least two answers to pick from")
        if self.recommended_all is not None:
            # A previously normalised dump being re-validated. Only the exact
            # shape `_shape` itself emits is accepted, so a hand-built row
            # cannot smuggle in a set that disagrees with the hoisted order.
            if (
                self.recommended != 0
                or len(self.recommended_all) < 2
                or self.recommended_all != list(range(len(self.recommended_all)))
            ):
                raise ValueError(
                    "recommended_all is derived: it must be [0..k-1] (k >= 2) with recommended 0"
                )
            picks = list(self.recommended_all)
        elif isinstance(self.recommended, list):
            picks = list(self.recommended)
        elif self.recommended is not None:
            picks = [self.recommended]
        else:
            picks = []
        if isinstance(self.recommended, list) and not picks:
            raise ValueError("recommended is an empty list; omit it instead")
        if len(set(picks)) != len(picks):
            raise ValueError(f"recommended lists an option twice: {picks}")
        # Bounds first, before any reordering: see the comment above the class.
        for pick in picks:
            if not 0 <= pick < len(self.options):
                raise ValueError(
                    f"recommended must index options (0..{len(self.options) - 1}), got {pick}"
                )
        if len(picks) > 1 and not self.multi:
            raise ValueError("several recommendations need multi=true; give one index")
        if picks:
            # Rotate rather than swap: the authored order of everything the
            # model did NOT recommend is still its ranking, and a swap would
            # promote whatever happened to sit at index 0 over the rest of it.
            # Hoisting an already-normalised [0..k-1] set is the identity, so
            # a question passes through untouched however many times it is
            # re-validated.
            hoisted = [self.options[pick] for pick in picks]
            rest = [option for index, option in enumerate(self.options) if index not in picks]
            self.options[:] = hoisted + rest
            self.recommended = 0
            self.recommended_all = list(range(len(picks))) if len(picks) > 1 else None
        return self

    @property
    def recommended_rows(self) -> tuple[int, ...]:
        """Every recommended row index, first pick first; ``()`` when none.

        The one accessor consumers read, so a multi-select's set is drawn whole
        and pyright never sees ``recommended``'s authored ``list`` arm.
        """
        if self.recommended_all:
            return tuple(self.recommended_all)
        if isinstance(self.recommended, int):
            return (self.recommended,)
        return ()


# THE ROW SHAPE. The ask the TOOL takes and the ask a ROW stores are two shapes,
# and the difference is the bridge carriage's seat. ``AskQuestion`` above is the
# TOOL's schema: it rides the tools array of every request, and its
# ``extra="forbid"`` is what keeps a MODEL from stamping provenance words on its
# own ask — ``_is_bridge_ask_row`` reads ``bridge``/``question_id`` structurally
# and ``asks/queue._question_shape`` folds them, so a declared field THERE would
# be a forgeable label rather than a convenience (``team_bridge/decide_intents``
# spells the same rule out: "a generic ``human_required`` flag is NOT
# provenance"). A stored ROW legitimately carries the seat: the projection
# emits ``human_required``, ``question_id``, ``bridge`` and each option's own
# ``id``, and the doors key on them (``bridge_decision_target`` maps the picked
# label back through the option ids). So the seat is declared here, on the model
# a SURFACE reads a row with, and the tool's schema stays exactly as it was —
# the same split ``tui/widgets/ask_picker.py`` names for its free-text row ("a
# property of the SURFACE rather than of ``AskQuestion``, so the model-facing
# tool schema is unchanged").
class AskRowOption(AskOption):
    """An ``AskOption`` as a stored ask ROW carries it.

    ``id`` is the carriage's own option id (``approve``/``deny``). An answer
    travels to the door as the option's LABEL, and the row's ids are what the
    decide maps that label back through — so an id the row carries must survive
    validation or the decision cannot be minted at all.
    """

    id: str = ""


class AskRowQuestion(AskQuestion):
    """An ``AskQuestion`` as a stored ask ROW carries it (``_question_shape``).

    The three seat fields are the H5a/H5b carriage. ``question_id`` is the
    request's message id, which the decide receipt binds to (§10.1);
    ``human_required`` is the contract's requirement mark (§10.3, #125) the
    clearance gate short-circuits on; ``bridge`` is the ORIGINAL authority block
    frozen at issuance (S-3) that a recovery re-validates. Every one of them
    defaults empty/false/None, so an ordinary row validates exactly as the
    tool's own question does and the seat cannot be inferred from a default.
    """

    #: The carriage's question id — the request's message id (§10.1).
    question_id: str = ""
    #: §10.3's requirement mark: this ask is never eligible for clearance.
    human_required: bool = False
    #: The authority block frozen at issuance (S-3), present only when supplied.
    bridge: dict[str, Any] | None = None
    #: A headless node's site approval: the inputs its ``site:v1:`` question id
    #: binds, so the SIGNER can rebuild the id and the card it shows
    #: (``browser_bridge/site_approval.verify_site_card``). Present only then.
    site: dict[str, Any] | None = None
    # The row's options are the strict option PLUS the carriage's id, so the
    # field narrows to the seat-bearing subclass. A list is mutable and therefore
    # invariant, which pyright reports even though every ``AskRowOption`` IS an
    # ``AskOption``; the ignore is the one line that narrowing costs.
    options: list[AskRowOption] = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        default_factory=list
    )


#: The host's interactive-question hook: put these questions to the user and
#: return ``question id -> the strings they chose``. ``None`` means the user
#: answered NOTHING (escaped out), which is a legitimate outcome rather than a
#: failure — the ask tool reports it as one so the model falls back to its own
#: recommendation instead of retrying a question that will be refused again.
#:
#: A list of strings even for a single-select question, and a FREE string
#: rather than an option index: the picker's "Other" row hands back text that
#: was never in ``options``, which an index cannot express.
AskUserFn = Callable[[list[AskQuestion]], Awaitable[dict[str, list[str]] | None]]


@dataclass(frozen=True)
class ProposedProfileWrite:
    """Host-filed profile PROPOSAL, explicitly NOT a grant or a denial.

    The consent seam returns this when the account write was not asked for by
    the owner in their own words: the change is stored in
    ``local_operator.profile_proposals`` and reviewed in Agents → <name>, or
    applied with the ``profile_proposal`` tool after the user agrees.
    """

    proposal_id: str
    profile_kind: str
    profile_name: str
    changes: tuple[str, ...] = ()
    diff: tuple[str, ...] = ()
    #: Bounded per-field lines (``instructions: +12 −3 lines``) computed by the
    #: host from the filed record (``profile_proposals.summary_line``). The
    #: receipt shows THESE, never ``diff``: a replaced brief's ``diff`` is the
    #: whole new text, and an agent that saw it echoed it into its ask to the
    #: user, which filled the conversation (operator report 2026-11-10).
    summary: tuple[str, ...] = ()
    #: The record's real state. ``pending`` for a fresh filing; an identical
    #: re-filing of an already-decided or expired proposal reports that state
    #: so the receipt never claims a pending proposal that does not exist.
    state: str = "pending"
    #: This host can file drafts, but cannot accept conversational assent.
    review_only: bool = False


#: Kept for one release so out-of-tree imports of the old name keep resolving;
#: the signed mesh filing it described is gone (proposals live in Agents now).
QueuedProfileWrite = ProposedProfileWrite


@dataclass(frozen=True)
class QueuedHubPull:
    """The host filed a private Hub consent ask: NOT a grant or a denial.

    WHY a separate outcome. An org-hub pull is most often requested from a turn
    with nobody attached to answer a card (a Team Bridge message, a peer, a
    wake). Refusing there told users to run CLI commands they do not know. The
    host instead queues ONE host-authored ask carrying the exact plan; the
    user's affirmative answer, arriving as its own turn, is what the seam later
    grants on (single use, bound to tenant and kinds). The tool reports this as
    "asked — end the turn, retry when the answer arrives".
    """

    ask_id: str
    tenant: str
    #: True when an OPEN ask for the same tenant already existed and was reused,
    #: so the model is not told it filed a second question.
    reused: bool = False


@dataclass(frozen=True)
class DurableWriteIntent:
    """One TOOL-proposed account write or operator-only local routing edit.

    The host's consent seam (:attr:`ToolContext.authorize_durable_write`) is
    handed this value so it can show the user WHAT the tool will change
    before answering. It is deliberately a description and carries no authority:
    a model cannot construct one on the wire, and the origin string the seam
    returns is audit only.

    Why a separate type rather than passing ``params``: the seam must not be able
    to read or mutate the tool's payload, and the question the user answers is
    this small — kind, operation, name — not a whole AgentParams (whose fields
    would make the confirmation card a JSON dump).

    ``operation`` names the act in the tool's own vocabulary. ``install`` and
    ``reset`` are seed operations: they create a row from a packaged starter or
    overwrite one the tool did not author, and both are account mutations when
    they land in the account store.
    """

    kind: Literal["agent", "team", "skill"]
    #: ``sync`` is here because syncing rewrites installed account rows and its
    #: hub arm fetches account definitions — both are account mutations the
    #: seam is asked about, even though the tool's own verb is a different one.
    #: ``promote`` is the verb that copies a CONVERSATION definition into the
    #: account (LOH-9 S4): the tool may propose it, and only the user's own
    #: surface can authorise it, which is exactly what the seam answers.
    #: ``revert`` restores a row from the backup a granted save took; it is an
    #: account write like any other, so it goes through the same seam.
    #: ``hub_pull`` is the org-hub pull/update class (``org_pull`` with
    #: ``on_conflict`` adopt-link|skip): new items linked without overwriting
    #: anything, already-linked items updated through the sync merge with no
    #: forced conflict, and links re-subscribed. It is a separate operation so
    #: the consent it can earn (auto policy, the owner's request, an answered
    #: host-filed ask) can never authorise hub-wins ``adopt``/``reconcile``,
    #: which stay ``sync`` + ``confirm_replace``.
    operation: Literal[
        "create",
        "update",
        "delete",
        "install",
        "reset",
        "sync",
        "promote",
        "revert",
        "hub_pull",
        "org_subscribe",
    ]
    name: str
    #: Usually global. Conversation-local routing choices also need the
    #: operator: a session scope does not make provider selection harmless.
    scope: Literal["global", "session"] = "global"
    #: The fields this call would change, in the tool's vocabulary, and a short
    #: human diff summary of them. DESCRIPTION ONLY, like the rest of this type:
    #: the seam renders them on the approval card so the person approves the
    #: exact change rather than a bare name. Empty for the seed/sync operations,
    #: whose payload is a packaged starter rather than caller-chosen fields.
    changes: tuple[str, ...] = ()
    summary: str = ""
    #: The definition revision the change was computed against (``None`` for a
    #: create). The tool re-checks it under the registry's write lock, so an
    #: approval of this card can never land on a row that moved meanwhile.
    base_revision: str | None = None
    #: Internal executable values, never a tool-wire authority flag. The host
    #: binds session/anchor/expiry when filing the signed operation request.
    proposal: dict[str, Any] | None = None
    tool_call_id: str = ""
    #: Provider selection is the operator's, not an autonomous profile edit.
    operator_only: bool = False
    #: Validated selector/depth changes, separate from the clip-able prose diff.
    routing_summary: tuple[str, ...] = ()
    #: ``hub_pull`` only: the HOST-COMPUTED plan (tenant, kinds, new items,
    #: linked items with an available update and their revisions, links to
    #: re-subscribe). Built by the tool from the catalogue and the sync check,
    #: never from a model parameter; the seam renders it on the ask/card and
    #: binds a grant to its tenant and kinds. Shape: ``hub_org.consent``.
    plan: dict[str, Any] | None = None


class ToolContext(BaseModel):
    """Minimal host-provided context handed to tool execution.

    Kept tiny on purpose (a 100-field monolithic session object is a symptom
    of a 9000-line session class); grow by demand. ``extra="allow"`` remains
    so a host can stash something bespoke, but every capability the built-in
    tools look for is DECLARED below — a tool must not have to probe for an
    undeclared attribute to find out what its host supports.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    # Host-owned presence only: never serialize a callback onto the tool wire.
    note_waiting: Callable[[int], None] | None = Field(default=None, exclude=True, repr=False)
    #: Host pre-execution callback awaited inline by ``AgentLoop`` right before
    #: ``tool.execute`` so the host can snapshot pre-write provenance (e.g. file
    #: ``(mtime_ns, size)`` stats) even when a tool body never yields before writing.
    before_tool_execute: Callable[[str, str, Any], Awaitable[None] | None] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: Only the live conversation owner can control its own goal and loop. The
    #: host binds this capability per turn; there is deliberately no target ID.
    session_control: Callable[..., Awaitable[dict[str, Any]]] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: Host-bound live session team assignment (``Session._team_control``):
    #: ``(action, *, name=None) -> dict`` for ``attach``/``detach``/``status`` on
    #: THIS session. Declared per this class's contract (every capability a
    #: built-in tool reads is declared, never probed as an undeclared extra) and
    #: excluded from serialization because it mutates live session identity and
    #: never belongs on a wire payload. Bound ONLY on self-attach-capable
    #: top-level sessions (never subagents, confined, or unattended sessions).
    team_control: Callable[..., dict[str, Any]] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: Explicit remaining wall-clock budget callback (seconds), set ONLY on
    #: wall-capped autonomous sessions. ``None`` on interactive uncapped runs
    #: so foreground bash clamping and wall checkpoints are a strict no-op.
    remaining_wall_s_provider: Callable[[], float | None] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: Static or dynamic foreground soft-detach threshold (seconds) for wall-capped
    #: sessions on <=300s (5m) Anthropic cache TTL without ``jobs`` tool.
    #: ``None`` on uncapped interactive sessions, 1h TTL routes, or OpenAI routes.
    cache_ttl_fg_soft_detach_s: float | None = Field(default=None, exclude=True, repr=False)
    cache_ttl_fg_soft_detach_provider: Callable[[], float | None] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: Callback registering a soft-detached foreground subprocess ``(pid, watcher_task)``
    #: on the owning Session for cleanup on ``abort()`` / ``dispose()``.
    register_soft_detached_pid: Callable[[int, Any], None] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: Per-turn in-memory counter of ranged ``read`` calls per canonical file path.
    #: Rebuilt fresh on every turn by ``Session._build_tool_context()``; triggers a
    #: 1-line grep/eval pagination tip on the 3rd+ ranged read of the same file.
    ranged_read_counts: dict[str, int] = Field(default_factory=dict, exclude=True, repr=False)

    cwd: str = "."
    #: Explicit host-owned attention-turn identity. No value means the host has
    #: not opted into confirmed send reuse; never infer a turn from a call id
    #: or the session's lifetime. Hosts create a fresh context/scope per turn.
    send_turn_id: str | None = Field(default=None, frozen=True)
    #: Server-owned worker boundary: resolve target only as a conversation
    #: name. This is host context, never a SendParams/tool-wire field.
    send_name_only: bool = Field(default=False, exclude=True, repr=False)
    #: Only confirmed local deliveries live here, never in process-global or
    #: persistent storage. Off wire and isolated from another attention turn.
    #: Key: turn, sender SID, resolved target SID, exact body, mode, wake, patience.
    confirmed_send_receipts: dict[tuple[str, str, str, str, str, bool, int | None], ToolResult] = (
        Field(default_factory=dict, exclude=True, repr=False)
    )
    #: This session's own ``scratchpad://`` root (``<session dir>/scratchpad``),
    #: absolute, or ``None`` on a host with no session directory. The scratchpad
    #: is scratch the AGENT owns: ``read``/``write``/``edit`` take
    #: ``scratchpad://<name>`` and this is the one place the scheme resolves to
    #: disk.
    #:
    #: A string like ``cwd`` rather than a ``Path``, because it is a path and
    #: not a handle. Declared here because every capability a built-in tool
    #: looks for is declared (see the class docstring), and DERIVED per turn by
    #: the session from its transcript directory rather than passed into
    #: ``Session.__init__`` — a value a host can configure is a value a host can
    #: configure and then drop on the way to the executor, which is precisely
    #: the class of bug ``tests/unit/session/test_tool_context_parity.py``
    #: exists to catch.
    scratchpad_dir: str | None = None
    #: The root this session's LOCAL tools are confined to (its episode/main
    #: scratch), or ``None`` on an unconfined session. Set by
    #: ``Session.set_tool_confinement`` and carried into every tool call so the
    #: enforcement points -- the shell spawn, the path readers -- consult ONE
    #: answer instead of each re-deriving it. What a confined session's tools
    #: may reach, and what the boundary explicitly does not cover, is stated in
    #: ``local_operator.tools.confinement``.
    confinement_root: str | None = None
    #: The ONLY directory this session's SHELL may write to, or ``None`` for an
    #: ordinary shell. Unlike ``confinement_root`` it confines nothing else:
    #: reads stay open and ``read``/``glob``/``web_fetch`` are untouched. Set
    #: for ``scout`` children (``harness.subagent._with_readonly_shell_floor``)
    #: so a read-only role can run ``strings`` or unpack an archive into its
    #: scratchpad and still change nothing; enforced by the kernel sandbox in
    #: ``local_operator.tools.confinement.ShellWriteConfinement``, and a host
    #: that cannot enforce it refuses the command rather than run it.
    shell_write_root: str | None = None
    #: This session's own DIRECTORY on disk (``.../sessions/<id>``), absolute,
    #: or ``None`` wherever ``scratchpad_dir`` is ``None`` (agent directories
    #: are exported wholesale and stay free of runtime files). Its one consumer
    #: is the ``eval`` tool's cross-process kernel marker
    #: (``<session_dir>/eval-kernel.json``): a runtime that RESTARTS loses the
    #: in-memory receipt that announced a kernel reset, and this directory is
    #: where the restart is recorded so the first cell after it can say the
    #: namespace is fresh rather than silently answering from an empty one.
    #: Declared and derived like ``scratchpad_dir`` (same transcript gate).
    session_dir: str | None = None
    #: Whether this context's ``eval`` kernel is OWNED by a session runtime,
    #: whose life the kernel's life must match. ``True`` from a ``Session``,
    #: which already registers a dispose hook that closes the kernel when the
    #: runtime ends — so with this set, the eval side must NOT reap on its own
    #: kernel-only idle clock: a session can sit beyond the eval-side window
    #: between cells while its runtime is busy (turns, subagents, tool calls),
    #: which is not idle by the only clock that matters, the runtime's own
    #: continuously evaluated predicate. ``False`` everywhere else, where the
    #: on-access timer stays (no lifetime to anchor to).
    #:
    #: A declared fact rather than a liveness probe on purpose: at eval time
    #: THIS call is turn work, so every "is the session active?" probe answers
    #: true for a busy session and a dormant one alike — a probe would either
    #: never fire or invent a second idle definition beside the runtime's.
    kernel_managed_by_session: bool = False
    #: The guidance files this session's system prompt actually carries, as
    #: ``(resolved path, sha256 of the injected head)`` pairs; empty on a host
    #: that injects none. The ``read`` tool shapes a whole read of one into its
    #: section index only when the file is listed here and its head is still
    #: the injected one (``context_files.render_read_index``).
    injected_guidance: tuple[tuple[str, str], ...] = ()
    # Session-owned transport and duplicate-read coordinator. Kept off wire
    # payloads; its lifecycle belongs to the session that constructs tools.
    web_io: Any | None = Field(default=None, exclude=True)
    # Request-bound bridge reusing the harness's validation, approval and event
    # pipeline. Programmatic calls must never bypass ordinary tool policy.
    dispatch_tool: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = Field(
        default=None, exclude=True, repr=False
    )
    # H5d: the Team Bridge runtime (client + enrollment owner + session id) a
    # session stashes when it is signed in and designated. DECLARED rather
    # than probed (see the class docstring): the `bridge` tool builder reads
    # exactly this field, and its absence is what keeps the tool out of a
    # session that has no bridge. Stays None until the session lane wires it.
    bridge_runtime: Any | None = Field(default=None, exclude=True, repr=False)
    # Host identity frozen for this dispatch context, not a model argument.
    bridge_session_agent_display: str | None = Field(default=None, exclude=True, repr=False)
    #: Session-scoped System 1 pre-execution guardrail reviewer (e.g. for
    #: ``computer`` per-action guardrail checks). Never serialized on the wire.
    guard_system1: Any | None = Field(default=None, exclude=True, repr=False)
    # The path a READER resolved, reported by the reader itself the instant it
    # resolved it: ``(resolved_path, resolvable)``. Installed by the loop for the
    # duration of ONE call -- the recorder it holds is bound to that call's own id
    # and gated to ``READING_TOOLS``, so a tool that was handed this hook cannot
    # file a verdict for another call, and a tool that does not read files cannot
    # confer the exemption at all. Consumed by the guard-area exemption, which must
    # not resolve the argument a second time at a second moment -- a symlink moved
    # in between decided the verdict for bytes the reader had already taken from a
    # file the exemption does not cover (PR #1502 rounds 3-5). ``None`` is the
    # escalating direction: the guard falls back to resolving for itself, and an
    # unresolvable path is not exempt.
    record_resolved_path: Callable[[str, bool], None] | None = Field(
        default=None, exclude=True, repr=False
    )
    # The channel-spend ingest seam (``docs/design/spend-channels.md``): a tool
    # that spends money OUTSIDE the token path (image, web search, voice)
    # builds a frozen ``session.channel_spend.ChannelSpendRecord`` and hands it
    # here; the session folds it, journals it and publishes it. Declared rather
    # than probed because every capability a built-in tool looks for is
    # declared (see the class docstring). ``None`` is the documented "this host
    # does not track channels" value — an emission site must skip QUIETLY then,
    # never fail the call; a record it never records is money nobody can see,
    # which is today's behaviour and strictly better than a broken turn.
    #
    # The parameter is typed ``Any`` because ``harness`` must not import the
    # session package: ``session`` imports ``harness``, and a module-level
    # import here would close that cycle. The record's OWN module is a leaf
    # precisely so the tools can import it directly.
    record_channel_spend: Callable[[Any], None] | None = Field(
        default=None, exclude=True, repr=False
    )
    session_id: str = ""
    #: Parent, grandparent ... of a subagent session, nearest first. The
    #: guardrail creation ledger writes a child's creations under these ids
    #: too, so a parent may clean up after its subagents.
    ancestor_session_ids: tuple[str, ...] = ()
    # A default or Pydantic-coerced empty tuple is not a root assertion. Only
    # the host stamps its independently verified session ID; this marker is
    # neither constructor data nor serialized tool input.
    _bridge_roster_root_id: str | None = PrivateAttr(default=None)
    # An unforgeable in-process edge to this turn. Never constructor input,
    # provider metadata, transcript state, or a contextvar inherited by jobs.
    _work_friction: Any = PrivateAttr(default=None)

    def bind_bridge_roster_root(self, session_id: str, raw_ancestry: object) -> None:
        """Bind the host's verified root ID to this context's uncoerced lineage."""
        if type(raw_ancestry) is tuple and not raw_ancestry and session_id == self.session_id:
            self._bridge_roster_root_id = session_id

    def has_bridge_roster_root(self) -> bool:
        ancestry = getattr(self, "ancestor_session_ids", None)
        return bool(
            self._bridge_roster_root_id
            and self._bridge_roster_root_id == getattr(self, "session_id", None)
            and "ancestor_session_ids" in self.model_fields_set
            and type(ancestry) is tuple
            and not ancestry
        )

    #: The session's Team Bridge taint latch (``harness/bridge_egress.py``
    #: ``BridgeTaintLatch``), owned by the session and injected per turn. The
    #: loop's tier seam and the web tools' provider filter read it; ``None`` on
    #: a host that does not track taint, which is then judged by the live
    #: context alone. Never serialized: it is host state, not tool input.
    bridge_taint: Any = Field(default=None, exclude=True, repr=False)
    #: Set on a ``task`` child spawned from a latched session
    #: (team-bridge-egress.md: "Propagation between sessions").
    #: Tighten-only: a child inherits its parent's taint for life.
    inherited_bridge_taint: bool = False
    #: The session's community read flag (``community/taint.py``
    #: ``CommunityTaint``, RFC v2.4 §5.9), owned by the session and injected
    #: per turn. The bridge tool's ``community_post`` reads it to tell the owner
    #: why a standing permission does not apply; ``None`` on a host that does
    #: not track it, which then reads as tainted (fail closed). Host state,
    #: never serialized.
    community_taint: Any = Field(default=None, exclude=True, repr=False)
    # Human-readable title is display metadata only. Security-sensitive tools
    # must continue using ``session_id`` for identity and authorization.
    session_name: str = ""
    agent_id: str = ""
    # Registry identity, never a role/team display name. Hosts without a team
    # leave this empty; memory refuses that scope rather than guessing owners.
    team_id: str = ""
    # Resolve once at the host boundary so an injected/configured root cannot
    # drift to the process-global default on a later tool invocation.
    memory_config_dir: str | None = None
    # Host-owned onboarding capability, absent on delegated/SDK/bounded runs.
    # Arguments describe the requested effect; the host checks its own current
    # typed input before authorizing any account-wide mutation.
    plugin_setup_authority: Callable[[str, str, bool, tuple[str, ...]], str] | None = Field(
        default=None, exclude=True, repr=False
    )
    # Inspect (False) or activate (True) one native server in this session's
    # existing lazy MCP registry; the tool cannot choose a manager or config.
    native_plugin_mount: Callable[[str, bool], str] | None = Field(
        default=None, exclude=True, repr=False
    )
    # Joining deferred MCP startup is opt-in and cannot cancel session wiring.
    await_native_plugin_mcp: Callable[[AbortSignal | None], Awaitable[None]] | None = Field(
        default=None, exclude=True, repr=False
    )
    # A browser handoff stays visible even if the frontend folds tool progress.
    native_plugin_oauth_waiting: Callable[[str, str], Awaitable[None]] | None = Field(
        default=None, exclude=True, repr=False
    )
    # Which BACKGROUND JOB this execution belongs to, so a host can scope an
    # approval decision to the work that provoked it instead of to every
    # request that follows. ``None`` is the foreground: the session's own turn.
    # Not telemetry and not an identity — ``session_id``/``agent_id`` already
    # say who is asking; this says on whose behalf, which is the part a host
    # cannot otherwise recover. Live failure it exists for: a subagent running
    # past the end of its parent's turn inherited that turn's approval state
    # and had its tools denied with no prompt shown to anyone.
    job_id: str | None = None
    has_ui: bool = False
    # Live read of ``session_name``, for the display-only consumers that must
    # not see a stale title. ``session_name`` above is a SNAPSHOT: the session
    # rebuilds this context once per turn (``Session._build_tool_context``),
    # and a conversation is titled ASYNCHRONOUSLY a second or two into its
    # first turn — so a tool that read the snapshot during the very turn the
    # title landed got the empty string it was built with. Every browser tab
    # group opened in an opening turn latched the bare fallback label that way.
    # Optional and display-only for the same reason ``session_name`` is:
    # identity and authorization continue to use ``session_id``.
    session_name_provider: Callable[[], str] | None = None
    # The SESSION's own ``provider/model``, as a snapshot taken when this
    # context was built (its owner re-reads it per turn, so a ``/model`` switch
    # shows up on the next call).
    #
    # Its one consumer is the ``task`` tool's result line, which states the
    # model each child WILL run on: a child launched with no tier and no role
    # pin owns no model and inherits this one, and the line has to be able to
    # say that rather than leaving a blank the reader must interpret. Declared
    # rather than probed off the launcher's bound session — a tool that has to
    # read a session off a bound method is a coupling nobody declared.
    session_model_label: str = ""
    # The DELEGATED-WORK label, set only on a subagent's context: the short
    # name its parent launched it under (``zoom-scroll-fix``, ``bridge-qa``).
    #
    # A subagent has no conversation title and can never grow one — title
    # generation lives in the TUI host and the owned-session runtime, and a
    # one-shot child runs through neither, so every subagent session directory
    # on disk has no ``title.json``. That is by design (a child answers one
    # prompt and exits; naming it would cost a provider call for a title
    # nobody resumes), but it left every display surface that asks "which
    # session is this?" with nothing to say — browser tab groups above all,
    # where a fleet of children rendered as a wall of identical pills.
    #
    # The label is the identity the OPERATOR already recognises: it is what
    # they typed into ``task``, what the jobs list shows, and what they address
    # with ``hub``. Display-only and never an identity, exactly like
    # ``session_name`` — a child is authorized by ``session_id``/``requester``,
    # and two children may legitimately carry the same label.
    #
    # Named after ``job_id`` above rather than after the browser's wire field:
    # this is the human name of the same background job that field identifies,
    # and calling it ``session_label`` would collide with the DERIVED display
    # value the browser bridge already sends under that exact key.
    job_label: str = ""
    # Resolver hook for lazy internal URLs (``skill://`` and ``guide://``);
    # returns content or None when the URL is not handled. Installed by session.
    resolve_internal_url: Callable[[str], str | None] | None = None
    # Approval callback: returns True when the user approved. Tools with an
    # approval tier call this before mutating side effects. Two shapes are
    # accepted (see harness/approval.py); call it through ``ask_approval``
    # rather than directly, which is what picks the one this host wrote.
    request_approval: ApprovalGate | None = None
    #: The session's BASE approval gate, present even under ``--yolo`` (where
    #: ``request_approval`` is ``None`` because yolo skips the tool gate).
    #: Used by tools that decide after preflight (music upload follows host
    #: mode) and by person-only cards (e.g. the community post): every
    #: base gate routes those to a person or refuses (the TUI card, desktop
    #: serving, the yolo/tty gate, SDK ``auto()``), so handing it over lets the
    #: owner at the keyboard answer instead of the run refusing outright.
    #: ``None`` on hosts that do not set it; callers fall back to
    #: ``request_approval``. Host state, never serialized.
    person_approval: ApprovalGate | None = Field(default=None, exclude=True, repr=False)
    #: Lazy session-scoped LocationBroker provider for the Radient-only ``places`` tool.
    #: Host state, never serialized.
    places_broker_provider: Callable[[], Any] | None = Field(default=None, exclude=True, repr=False)
    # THE DURABLE-WRITE CONSENT SEAM (LOH-9 S2). A tool may create/update/delete
    # a CONVERSATION-scoped role or team on its own; changing the user's ACCOUNT
    # store is a user decision, and a model must not be able to stamp its own
    # provenance (which is why no tool parameter carries a grant). A host that
    # CAN show a specific, non-rememberable confirmation installs this callable;
    # it returns an audit origin string when the user approved, or ``None`` when
    # they did not. Declared rather than probed, per the class docstring.
    #
    # ``None`` IS NOT "ALLOW": with no seam a tool-issued account write is
    # REFUSED, never silently permitted. There is no in-tree installer in S2:
    # the existing approval card is satisfied by the session-scoped "approve
    # all" latch without showing the specific intent, so wiring this to it would
    # let a blanket shortcut authorize account-wide writes. The refusal names
    # the user surfaces that ARE the user's own act (desktop editor, TUI form,
    # CLI) plus the conversation-only retry.
    #
    # Off the tool wire, like every other host-owned presence field here: a
    # callback is a capability, never payload a provider may see.
    # Host-only receipt registration; never populated from model/transcript data.
    register_profile_action: Callable[..., dict[str, Any]] | None = Field(
        default=None, exclude=True
    )
    authorize_durable_write: (
        Callable[[DurableWriteIntent], Awaitable[str | ProposedProfileWrite | QueuedHubPull | None]]
        | None
    ) = Field(default=None, exclude=True, repr=False)
    #: A listed exec workstream may file a draft, never issue a write grant.
    #: Keep it separate from the owner seam that clean children may inherit.
    propose_profile_write: Callable[[DurableWriteIntent], ProposedProfileWrite | None] | None = (
        Field(default=None, exclude=True, repr=False)
    )
    #: Host-held consent decision, never a model-supplied permission flag.
    decide_profile_proposal: Callable[[str, str], Awaitable[str]] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: Batch sibling of ``decide_profile_proposal``: host-only decision for N
    #: proposals behind ONE review card; never a model-supplied permission flag.
    decide_profile_proposals: Callable[[list[str], str], Awaitable[str]] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: Host hook scheduled after proposal writes/denials so parked gates and open
    #: asks on this session converge immediately (non-blocking schedule).
    reconcile_profile_proposals: Callable[[], Awaitable[None]] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: Host-held operator-turn witness (``harness/owner_turn.py``): called with
    #: the exact command the operator must have typed, it answers
    #: whether THIS run's own operator turn asked for it, and which entry did.
    #: For tool ops that act AS the human owner. ``None`` (SDK hosts, children
    #: built without a session) is a refusal, never a permission. A transfer
    #: may pass a second argument, the host-read ``TransferSnapshot`` its
    #: plain-language binding is checked against (never authority by itself).
    owner_turn_witness: Callable[..., Any] | None = Field(default=None, exclude=True, repr=False)
    #: Host-held semantic consent witness for a card-free credential share
    #: (``Session.owner_consent_witness``): called with the canonical transfer
    #: command and the host-read ``TransferSnapshot``, it answers whether the
    #: operator asked for this share, falling back to a forked judge when the
    #: literal command wording does not match. ``None`` falls back to
    #: ``owner_turn_witness`` (never a permission by itself).
    owner_consent_witness: Callable[..., Awaitable[Any]] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: ``(session id, row id)`` of the row that witness would judge, here and in each
    #: live parent session. Never consent: it lets a card use those rows up even when
    #: the call could not be matched to them, or was made by a subagent.
    owner_turn_entries: Callable[[], tuple[tuple[str, str], ...]] | None = Field(
        default=None, exclude=True, repr=False
    )
    # Session-named variables behind the list_variables / read_variable tools.
    # Values are never baked into the prompt; the model lists names and reads
    # single values on demand. ``None`` degrades those tools to the process
    # environment only.
    variables: VariableStoreProtocol | None = None
    # Snapshot used only by the web_search createIf gate: it decides whether
    # the tool is IN the inventory being built. Execution re-reads config per
    # call — provider toggles AND the master ``enabled`` switch — so a
    # disabled tool refuses at once even while still advertised. A top-level
    # session rebuilds this from the config watcher's last-good values and
    # reconciles its inventory at the next turn boundary
    # (``Session._reconcile_web_tools``); a subagent keeps its spawn snapshot.
    web_search_settings: dict[str, Any] | None = None
    # Same contract as ``web_search_settings`` for the fetch tool. The per-call
    # ``enabled`` check lives in ``run_fetch``, so it also covers the
    # ``read <url>`` sugar, which has no createIf gate of its own.
    web_fetch_settings: dict[str, Any] | None = None
    # Session-owned capability tools that built-ins may delegate to. This is
    # deliberately a mapping rather than a second MCP client: OAuth transports
    # and reconnect state must remain owned by the one session MCP manager.
    delegated_tools: dict[str, Any] = Field(default_factory=dict)
    # Wake scheduling. ``None`` means the host has no scheduler, and the wake
    # tool is then not advertised at all (createIf) rather than advertised and
    # always failing.
    wake_scheduler: WakeSchedulerProtocol | None = None
    # Monitor scheduling — the wake field's twin. ``None`` means the host has
    # no monitor scheduler; the monitor tool is then not advertised at all.
    monitor_scheduler: MonitorSchedulerProtocol | None = None
    #: Host-only resolver for an exact ``todo block`` receipt. Resolved at the
    #: write, so a persisted block cannot inherit a later reuse of the handle.
    bind_todo_block: Callable[[str, str], str | None] | None = Field(default=None, exclude=True)
    #: The session's effective action class, resolved FRESH by the host each
    #: time this context is built (``local_operator.action_class``). The
    #: ``patience`` tool's createIf reads it (reactive sessions are never
    #: offered it — rung 3, zero schema), and the host re-resolves at ARM time
    #: too, so a class switch lands at the next decision point either way.
    #: Default ``reactive`` because a context built without a session (bare
    #: tool tests, reduced hosts) must not imply proactive machinery.
    action_class: str = "reactive"
    #: Whether an ENGINE hold (Aida's pause / disabled switch) currently
    #: suppresses proactive arming for this session. Separate from the class:
    #: pause is the temporary lever, class is the general one. The ``patience``
    #: tool refuses to arm while held.
    proactive_hold: bool = False
    #: Called by the ``patience`` tool after a successful arm, with the new
    #: row's id. The session uses it to collect rows whose ``armed_after``
    #: should be flushed with the turn's own output id at turn end (the default
    #: target — the id does not exist until the turn does). ``None`` when no
    #: session is behind the context.
    patience_sink: Callable[[str], None] | None = Field(default=None, exclude=True, repr=False)
    # Durable todo lists keyed by session id. A host that attaches one gets
    # todo state it can persist alongside the transcript; otherwise the tool
    # falls back to a process-local table.
    todos: dict[str, list[dict[str, str]]] | None = None
    # Optional host hook for canonical full-TUI state. Tools call it only after
    # a successful mutation, never on read-only view or validation failures.
    on_todos_changed: Callable[[], None] | None = None
    # Injected by the HOST (see BrowserSurface), not created by the tool: this
    # context is rebuilt every turn, so a tool-owned handle would not survive
    # to the next one. ``None`` degrades the browser tool to a single-call
    # surface the session can never close.
    browser: BrowserSurfaceProtocol | None = None
    # Launcher for one-shot child sessions run as background jobs (the
    # ``task`` tool). ``(label, prompt) -> job_id``, registering the run as
    # an AsyncJob on the host's job manager. The session installs a closure
    # over its own emit and job manager; ``None`` means the host has no
    # subagent engine and the task tool is then not advertised at all
    # (createIf) rather than advertised and always failing — the same
    # convention ``wake_scheduler`` uses.
    subagent_launcher: "SubagentLauncher | None" = None
    # A scoped preflight for delegated model defaults before tool registration.
    # Reduced hosts with a sync-only launcher keep their existing behavior.
    subagent_suggestion_selector: Callable[[str], str | None] | None = None
    # Whether THIS session's live tool inventory holds ``task`` — i.e. whether
    # its role may delegate at all. DERIVED, never configured: the session sets
    # it in ``Session._build_tool_context`` from ``self._tools``, and the
    # ``bash`` tool turns it into ``agent_shell.MAY_DELEGATE_ENV`` for the child
    # it spawns, which is the only way the session guard
    # (``local_operator/agent_shell.py``) can tell a delegating shell from one
    # with no ``task`` to delegate with. That guard reads the variable and not
    # this field because the guard runs in a DIFFERENT process — the `lop` a
    # command starts.
    #
    # ``subagent_launcher`` above is deliberately NOT the signal for that
    # question, and the difference is the whole reason this field exists: the
    # launcher is installed unconditionally, so a child whose ``task`` the
    # prune removed still carries one and would be read as a delegating session
    # if the presence of a launcher were the test. The inventory is the honest
    # answer — a role that does not delegate has ``task`` pruned from
    # ``self._tools`` (``harness.subagent``), and a declared inventory narrows
    # the same list (``Session._filter_declared``).
    may_delegate: bool = False
    # Whether THIS session can expand a ``spill://`` handle, i.e. holds ``read``
    # (deferred counts: a deferred tool is callable). DERIVED from the live
    # inventory in ``Session._build_tool_context``, exactly like
    # ``may_delegate``. ``spill_truncate`` reads it so a capped result's footer
    # never teaches a call the run cannot make: a bounded ``--tools`` run
    # without ``read`` answered "SAVED at spill://… read(path=…)" by calling
    # its MCP ``fetch`` on the handle or re-searching (head-to-head benchmark,
    # 2026-11-20: 11 such fetches across three arms). ``True`` by default so
    # every host that does not derive it keeps today's footer.
    spill_readable: bool = True
    #: Whether ``bash`` may detach commands into background jobs (explicit
    #: ``background=true`` or ``bash.auto_background_seconds``). ``True`` by
    #: default for standalone/interactive contexts; DERIVED from the live
    #: inventory in ``Session._build_tool_context`` (``"jobs" in active tools``)
    #: so sessions without ``jobs`` run ``bash`` synchronously up to ``timeout``
    #: and never detach commands into unreachable background jobs.
    allow_background_jobs: bool = True
    #: Whether ``read`` may delegate ``http://`` / ``https://`` URLs to
    #: ``web_fetch``. ``True`` by default for standalone contexts without a
    #: session; DERIVED from the live inventory in ``Session._build_tool_context``
    #: (``"web_fetch" in active tools``) so sessions launched with a restricted
    #: ``--tools`` inventory omitting ``web_fetch`` (e.g.
    #: ``--tools read,edit,write,grep,glob``) cannot bypass that exclusion via
    #: ``read <url>`` sugar.
    allow_web_fetch: bool = True
    # The user's persistent agent registry (``local_operator.agents``), behind
    # the ``agent`` tool and behind role resolution for ``task(agent=...)``.
    # Typed ``Any`` because that module is heavy (dill, yaml, the whole agent
    # state machine) and importing it here would pull it into every process
    # that merely wants a tool type. ``None`` means the host keeps no registry:
    # the ``agent`` tool is then not advertised (createIf) and delegation falls
    # back to packaged starter profiles.
    agent_registry: Any = None
    # The user's persistent team registry (``local_operator.teams``), behind
    # the ``team`` tool and behind ``/team <name> <request>``. Typed ``Any``
    # for the same reason ``agent_registry`` is: importing that module here
    # would pull yaml persistence into every process that merely wants a
    # tool type. ``None`` means the host keeps no teams: the ``team`` tool
    # is then not advertised (createIf).
    team_registry: Any = None
    # The user's project registry (``local_operator.projects``), behind the
    # ``project``/``project_delete`` tools and behind ``/project``. Typed
    # ``Any`` for the same import-graph reason as the two registries above.
    # ``None`` means the host keeps no projects: both tools are then not
    # advertised (createIf), exactly as ``team``/``team_delete`` behave.
    project_registry: Any = None
    # The session's background job manager. Declared as a Protocol because
    # the concrete class lives in ``harness.jobs``, which imports this
    # module (import cycle). The ``wait``/``job`` tools read it; ``None``
    # means no background work is tracked and both tools are then not
    # advertised at all (createIf) rather than advertised and always
    # failing.
    jobs: JobManagerProtocol | None = None
    #: True on a call the harness runs as a MONITOR CHECK (one tick of an
    #: armed watch): unattended — no turn, no user waiting, nothing that
    #: could carry a rehomed call forward. A cancellation of such a call is
    #: teardown or the scheduler's own deadline, never a steering redirect,
    #: so a tool that would otherwise convert the cancel into a background
    #: job must stop the call instead. Read by bash's cancel handler; set
    #: by ``Session._run_monitor_check`` and the parked probe's context. A
    #: tick's result text is also compared and parsed by the scheduler, never
    #: read raw by a model, so the MCP manager appends no advisory line of its
    #: own to it (see ``result_parsed_by_harness``).
    monitor_check: bool = False
    #: True on a call whose RESULT TEXT harness code parses itself instead of
    #: handing it to a model: a built-in delegating to a session-owned MCP
    #: tool (``web_search``'s Tavily delegate runs ``json.loads`` on it). The
    #: producer must then return the tool's text byte-for-byte: an advisory
    #: line the harness appends for a model's benefit (the MCP manager's
    #: dropped-argument note) has no reader there, and one trailing line turns
    #: a valid JSON body into a parse failure. Set on a per-call copy of the
    #: context by the delegating caller, never on a session's own context --
    #: a model's direct call must keep its notes.
    result_parsed_by_harness: bool = False
    # The video lane's durable-record writer (``Session.journal_video_job``):
    # appends one ``video_job_v1`` transcript row. Declared rather than probed
    # for, per this class's contract; ``None`` on a host that cannot journal
    # (a reduced host or a test) — the video runner then logs and continues,
    # losing restart durability for that transition but never the generation.
    # Typed as a plain callable: the payload is the record mapping
    # ``local_operator.video.records.build_record`` returns, and this module
    # must not import that module's way up the graph.
    journal_video_job: Callable[[dict[str, Any]], Awaitable[None]] | None = None
    # Music journals before paid submit so an interrupted HTTP response can be
    # replayed under the SAME idempotency key, never another purchase.
    journal_music_job: Callable[[dict[str, Any]], Awaitable[None]] | None = None
    # A separate namespace: upload recovery may only GET, never replay its POST.
    journal_music_reference: Callable[[dict[str, Any]], Awaitable[None]] | None = None
    # A lifecycle predicate, not a turn snapshot: teardown stops observation
    # without authorizing upstream cancellation or discarding purchased audio.
    session_disposed: Callable[[], bool] | None = Field(default=None, exclude=True)
    # The audio lane's late-settlement writer (``Session.journal_audio_settle``):
    # appends one ``audio_settle_v1`` bookkeeping row after a RUNNING cancel,
    # because a job refused cancellation may finish minutes later and the tool
    # call is long gone. Same rule as ``journal_video_job``: declared rather
    # than probed for, ``None`` on a host that cannot journal, and the payload
    # is a plain mapping (this module must not import the audiogen lane).
    journal_audio_settle: Callable[[dict[str, Any]], Awaitable[None]] | None = None
    #: The session's background-task door (``Session._spawn_background``): a
    #: fire-and-forget coroutine that is tracked so ``dispose`` cancels it.
    #: Bound by the session, absent on reduced hosts — the audio settle poll is
    #: its one caller today (a bounded observation that must outlive the tool
    #: call without blocking the turn). Typed loosely because the session's
    #: method takes a coroutine and returns its Task.
    spawn_background: Callable[[Any], Any] | None = Field(default=None, exclude=True)
    # Set by the session on each inbound ``lop send`` delivery so a blocking
    # ``wait`` can return early and let the model read its mailbox. Declared
    # rather than probed for, per this class's contract above. ``None`` means
    # the host has no peer surface, and ``wait`` keeps exactly its old three
    # wake sources (job settle / abort / deadline) — this field only ever adds
    # a fourth, it never removes one.
    peer_arrival: PeerArrivalProtocol | None = None
    # The parent↔child messaging surface behind the ``hub`` tool
    # (``harness.comms.SubagentComms``). Typed ``Any`` for the same import-
    # cycle reason ``jobs`` is a Protocol: ``harness.comms`` imports this
    # module. A CHILD carries its PARENT's instance — that is what lets
    # ``hub`` inside a subagent reach the agent that delegated to it, and
    # what ``is_child(job_id)`` uses to decide which shape of the tool to
    # advertise. ``None`` means no subagent engine, and the tool is then not
    # advertised at all (createIf).
    subagent_comms: Any | None = None
    # The interactive-question hook behind the ``ask`` tool: mount a picker and
    # hand back what the user chose. Installed only by a host that OWNS a
    # terminal it can draw on (the TUI, via
    # ``SessionProtocol.set_ask_handler``), which is what makes its absence the
    # honest capability signal — a subagent inherits ``has_ui`` from its parent
    # but is built without this hook, and a delegated child that advertised
    # ``ask`` would block on a human who is watching the parent's screen and
    # was never shown the question. ``None`` means the tool is not advertised
    # at all (createIf), for the same reason ``wake_scheduler`` is.
    ask_user: AskUserFn | None = None
    #: THE QUEUED-ASK DOOR (design §2.1). Set by the session ONLY while
    #: ``asks.policy.NONBLOCKING_ASK`` is on and a host has installed
    #: :attr:`ask_user` — i.e. exactly the sessions where ``ask`` exists at all.
    #: When it is set, ``execute_ask`` ENQUEUES and returns a receipt instead of
    #: awaiting :attr:`ask_user`; when it is absent the blocking path runs
    #: unchanged, which is what keeps the flag-off behaviour byte-for-byte
    #: today's (§5 invariant).
    #:
    #: It is a plain callable rather than a protocol: the session resolves it,
    #: and a second typed surface for one call site would be more contract than
    #: the thing it describes. It returns a mapping — ``{"ok": True, "text":…,
    #: "details":…}`` or ``{"ok": False, "error":…}`` — so the tool can report
    #: a cap or a bound without knowing anything about the queue.
    enqueue_ask: Callable[..., Mapping[str, Any]] | None = None
    #: THE AGENT-SIDE SETTLE'S DOOR (design §12). Bound by the session under the
    #: SAME two conditions as :attr:`enqueue_ask` — the flag on and a host that
    #: can show asks — so ``ask_withdraw`` exists exactly where the queued
    #: engine does and nowhere else (footprint ladder rung 3: a session on the
    #: blocking arm pays no schema for an op its log cannot hold). Same shape as
    #: :attr:`enqueue_ask`: a plain callable returning ``{"ok", "text"/"error",
    #: "details"}``, resolved once per session turn.
    withdraw_ask: Callable[..., Mapping[str, Any]] | None = None
    #: A headless node's site cards (``browser_bridge/site_approval.py``):
    #: ``withdraw_site_asks(origin, keep_question_id="")`` settles (``moot``)
    #: every OPEN site card in this session for ``origin`` except the one bound
    #: to ``keep_question_id``, and returns the ask ids it withdrew. The browser
    #: tool calls it on ``cancel_access`` and before raising a fresh card, so a
    #: card bound to a dead extension entry never blocks the live one (review
    #: U3/Q1). Bound beside :attr:`withdraw_ask`, ``None`` where it is.
    withdraw_site_asks: Callable[..., list[str]] | None = None
    #: ``site_ask_lapses(origin)``: how many of this session's site cards for
    #: ``origin`` lapsed unanswered since the operator's last admitted chat
    #: message. ``request_access`` refuses a further card past the one re-raise
    #: (review U15); an operator reply re-opens one card plus one re-raise
    #: (review R4-1). Bound beside
    #: :attr:`withdraw_site_asks`, ``None`` where it is.
    site_ask_lapses: Callable[[str], int] | None = None
    #: THE SITE-CARD DOOR (security review 60334). A ``task`` subagent is
    #: built without an ask handler, so it has no queue and :attr:`enqueue_ask`
    #: is ``None``. ``enqueue_site_card(facts, timeout, tool_call_id="",
    #: cancel=None)`` takes ONLY a typed ``site_approval.SiteAccessFacts``
    #: (never a question) and hands it to the nearest live ancestor with a
    #: queue, which rebuilds the canonical signed card itself and binds it to
    #: this requester and request. ``cancel`` is the tool's ``cancel_access``
    #: closure for the entry, kept for this requester's teardown. Returns the
    #: ask receipt shape (``{"ok", "details"/"error"}``); ``"busy": True``
    #: means another open card already asks about the origin (its ids in
    #: ``details``); ``"no_ancestor": True`` means no session up the tree can
    #: queue it. Bound ONLY on a subagent with no queue; a session with its
    #: own queue keeps :attr:`enqueue_ask`.
    enqueue_site_card: Callable[..., Mapping[str, Any]] | None = None
    #: THE TEARDOWN FENCE, before dispatch (60334 design correction (2)):
    #: ``begin_site_request(cancel)`` returns a ``finish()`` to call once the
    #: ``request_access`` reply has been handled, or ``None`` once the
    #: session's teardown has begun — then nothing may be dispatched. Bound
    #: beside :attr:`enqueue_site_card`.
    begin_site_request: Callable[..., Any] | None = None
    #: THE TEAM INTEGRATIONS CONSENT SEAM (RFC "Radient Team Integrations"
    #: §8.2): a ``team_bridge.integration_consent.IntegrationConsent`` over this
    #: session's ask queue and the ids a PERSON answered in this run. Only the
    #: session can say that — a tool reading the ask log cannot tell a card
    #: answer from ``answered_in_chat`` — so publishing an app or minting a
    #: credential is reachable only where the session binds this. ``None``
    #: without a queued-ask engine (blocking arm, children, headless hosts),
    #: which also keeps the ``integrations`` tool off those sessions.
    integration_consent: Any | None = Field(default=None, exclude=True, repr=False)
    #: Test seam only: a zero-arg factory returning an object with the
    #: ``IntegrationsClient`` surface (a faked HTTP layer). Production never
    #: sets it; the tool then rides the Team Bridge client's pinned OAuth row.
    integrations_client_factory: Callable[[], Any] | None = Field(
        default=None, exclude=True, repr=False
    )
    #: THE QUIET-END DOOR (docs/design/quiet-turns.md §4). Async: the
    #: ``no_reply`` tool awaits it for the run's refusal
    #: decision, and its presence IS the fact that this session may end a turn
    #: quietly — ``build_no_reply_tool`` returns ``None`` without it
    #: (footprint ladder rung 3: the tool is absent, not inert, where a quiet
    #: end cannot be honoured). The session binds it per turn; ``None`` for a
    #: subagent child (a parent's ``wait`` reads the child's final text as the
    #: report), a one-shot/headless host (the final text is the product), a
    #: session with an output contract (the gate reads a textless end as a
    #: missing final response), and under the ``LOP_NO_REPLY`` kill switch.
    #:
    #: TWO OF THOSE ARE ONLY KNOWABLE AFTER CONSTRUCTION (the contract, the
    #: one-shot declaration), so those setters also re-filter the MOUNTED
    #: inventory through ``refresh_tools`` — a door that turns ``None`` under an
    #: already-advertised tool would fire a refusal once per attempt. Door and
    #: inventory agree in both directions; see
    #: ``Session._quiet_end_callable`` and ``Session.set_output_contract``.
    #:
    #: TOTAL by contract, like the door pair above: it returns either a refusal
    #: SENTENCE the model must act on (write text instead) or ``None`` when the
    #: quiet end is allowed. A refusal is never coerced into a message.
    quiet_end: Callable[[], Awaitable[str | None]] | None = None
    #: THE INBOX DOOR (``docs/design/notifications-inbox.md`` §3.2): the
    #: ``notify`` tool's whole availability fact, bound by
    #: ``Session._notify_inbox_callable``. ``None`` for a delegated child (it
    #: reports through ``hub`` and its parent decides), a session the operator's
    #: own listings hide (``resume.is_user_session``), a one-shot host or an
    #: output-contract session (the ``quiet_end`` exclusions), and under
    #: ``LOP_NOTIFY=0``. Present, it is called with the validated arguments and
    #: the tool call id, writes the item as unread, and returns
    #: the sentence the model reads; it raises only for a store refusal the
    #: tool reports as a retryable error.
    notify_inbox: Callable[..., Awaitable[str]] | None = None
    #: Live read of "an interface is attached to the SESSION this tool is running
    #: in" — ``RuntimeServer.attached_surfaces`` seen through the session's own
    #: goal-state probe, so it is re-read per call rather than snapshotted per
    #: turn. The read SITE matters and is the contract's other half: the browser
    #: flow calls it where the text is rendered, so an ``await_access`` that waited
    #: reports the attachment at the end of the wait, not at the start (round 1,
    #: MINOR 3 — it used to be read once before the wait while three comments
    #: claimed otherwise). ``None`` means no session stands behind this context (a
    #: bare tool test), which reads as attached: the pre-existing default, and the
    #: direction every uncertain answer must fall (a wrong "attached" costs a
    #: parked gate, a wrong "unattached" costs a question the operator was ready
    #: to answer).
    #:
    #: NOT a synonym for :attr:`has_ui`, which says a host wired the tool surface
    #: at all, and NOT evidence that anybody is looking right now: an attached
    #: pane holds a question a person answers when they return. See
    #: ``docs/design/attached-interface-signal.md``.
    attached_probe: Callable[[], bool] | None = None
    # Optional host hook that makes a mid-session credential change VISIBLE to
    # the model (``Session.journal_credential_change``). The ``ask`` tool
    # stores secret answers through ``context.variables`` directly, so the
    # store write succeeds with no session in sight — but without this hook
    # nothing tells the model a key just appeared, and the live failure
    # (session 835fbcafdc27) was the model guessing names for ten minutes.
    # ``None`` (bare tool tests, hosts without a session) degrades to a
    # silent store: the credential still works through bash injection.
    journal_credential: Any | None = None
    # Optional host hook that records ONE durable notice when a ``send`` settles
    # in an amber state (``Session.journal_send_notice``). The tool RESULT
    # already carries the same facts, so this is the configurable second copy
    # (``send.journal_unconfirmed``, default off) an operator asks for when they
    # want the transcript itself to remember that a message was never
    # acknowledged. ``None`` (bare tool tests, hosts without a session) degrades
    # to exactly the shipped behaviour: the result is the notice.
    journal_send_notice: Any | None = None
    #: Session-owned ComputerUseWorkerController (``computer_use.worker``).
    #: Excluded from wire serialization and bound per turn by Session so
    #: direct leases and steerable background computer-use workers outlive
    #: individual tool calls and clean up deterministically on turn end/dispose.
    computer_worker: Any | None = Field(default=None, exclude=True, repr=False)


ToolExecuteFn = Callable[
    [
        str,
        dict[str, Any],
        "AbortSignal | None",
        Callable[[AgentToolUpdate], None] | None,
        ToolContext,
    ],
    Awaitable[ToolResult],
]


#: Renders the human sentence an approval prompt shows for one call. Takes the
#: call's parsed arguments and the session's working directory, and returns
#: ``"<verb>: <target>"`` — the shape the read-tier tools already use —
#: optionally led by one of two hazard markers:
#:
#: * ``[outside workspace]``: the target resolved, and it is not under the root.
#: * ``[unresolvable]``: the target could not be characterised at all, so nothing
#:   can be said about where it is. A describer may also return this in front of
#:   a sentence that is NOT ``<verb>: <target>`` — ``[unresolvable] unparsed url:
#:   <raw>`` — precisely because no verb-and-target pair could be determined.
#:
#: Both markers escalate identically; they differ only in the words the renderer
#: spells out, because a target visibly inside the workspace described as being
#: outside it teaches the reader to distrust the clause that matters. The cwd is
#: a parameter and not read
#: from the process because a session can be rooted anywhere (the server and the
#: scheduler both pass one), and "outside the workspace" is measured against the
#: session's root or it means nothing.
#:
#: This exists because the fallback the loop can build unaided
#: (``name({...json...})``) is the wrong string to put in front of a human who is
#: deciding whether to authorise something: the decision-relevant argument is
#: buried between quoting and irrelevant fields, and no amount of clever
#: truncation in the UI can recover which end of a JSON blob matters. Only the
#: tool knows which of its arguments IS the decision.
#:
#: A describer may declare a third, keyword-only ``context`` parameter. It is
#: OPT-IN by name (``AgentLoop._approval_summary`` resolves it the way
#: ``harness/approval.py`` resolves a gate's ``job_id``) precisely so that the
#: plain ``(args, cwd)`` form every existing describer uses keeps working
#: untouched: the only describer that needs more is the path one, and the only
#: thing it needs is the session's roots — a ``scratchpad://`` target has no
#: path to name until the scratchpad root is known, and an approval prompt must
#: name the file the user is authorising.
ApprovalDescribeFn = Callable[[dict[str, Any], str], str]


class AgentTool(BaseModel):
    """A tool the model can call.

    ``parameters`` is a JSON Schema object (pydantic model's
    ``model_json_schema()`` output). ``concurrency`` controls batch
    scheduling: ``"shared"`` tools run in parallel, ``"exclusive"`` alone.
    ``interruptible`` tools may be aborted mid-run to deliver steering.

    ``describe_approval`` is what the approval prompt says. Every write/exec
    tier tool should set it; without one the loop falls back to a JSON dump,
    which is legible to a reviewer of logs and not to a user answering a
    question under time pressure.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    name: str
    label: str = ""
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    approval_tier: Literal["read", "write", "exec"] = "exec"
    concurrency: Literal["shared", "exclusive"] = "shared"
    # Canonical resources locked by this call, derived from validated args and
    # cwd. An exclusive tool without this contract remains a global barrier.
    resource_keys: Callable[[dict[str, Any], str], tuple[str, ...]] | None = Field(
        default=None, exclude=True, repr=False
    )
    interruptible: bool = False
    #: Per-CALL interruptibility override. Mirrors ``call_approval_tier``: a
    #: multi-op tool whose static ``interruptible`` is ``False`` to protect
    #: mutating ops (such as ``sessions`` spawn/stop) may still allow steering
    #: to interrupt its read-only ops. ``None`` uses static ``interruptible``.
    call_interruptible: Callable[[dict[str, Any]], bool] | None = Field(
        default=None, exclude=True, repr=False
    )
    hidden: bool = False
    execute: ToolExecuteFn = Field(exclude=True)
    describe_approval: ApprovalDescribeFn | None = Field(default=None, exclude=True)
    #: TOP-LEVEL property names whose ``anyOf: [T, null]`` the schema collapse
    #: rewrote into a plain ``T`` (``tools.registry.collapse_optional_nulls``),
    #: and which the loop's validator must therefore NOT type-check.
    #:
    #: WHY THE VALIDATOR NEEDS THIS AT ALL, and it is a correctness contract
    #: rather than bookkeeping: ``validate_tool_arguments`` skips any property
    #: with no top-level ``type``, which is exactly the shape every optional
    #: field used to have — so the loop checked nothing and the TOOL's own
    #: pydantic model decided, including the coercers several tools ship
    #: deliberately (``hub``'s ``to`` accepts a bare job id or its JSON;
    #: ``jobs``' ``job_id`` accepts a number). Collapsing the union puts a
    #: ``type`` at the top level, so without this set the loop would enforce a
    #: type the tool is happy to coerce and refuse the call before the tool ran
    #: (review round 1, MAJOR-1).
    #:
    #: HOST-SIDE, deliberately, and ``exclude=True`` is the load-bearing half: an
    #: earlier revision carried this as an ``x-collapsed-optional-null`` key
    #: INSIDE the schema, which put 121 occurrences / ~3.4k characters on every
    #: published request — a third of what this feature saves — and asked strict
    #: providers to accept a keyword their schema dialect does not list (review
    #: round 2, MAJOR-2). Nothing about this belongs on the wire: it exists to
    #: keep the loop's own check off a property, which the loop can read here.
    #:
    #: Flat NAMES, not paths: the loop validates top-level arguments only, so a
    #: name is the whole key even for a property rewritten inside a nested
    #: ``$defs`` entry. Live MCP schemas never populate it — the collapse runs
    #: only on builtins (``create_tools``).
    optional_null_unions: frozenset[str] = Field(default_factory=frozenset, exclude=True)
    #: The MCP server's ``tools/list`` annotations for this tool, when one
    #: built it: ``{readOnlyHint: True, …}``. Read by exactly one consumer —
    #: the monitor read-only evaluator, whose §6.5 rule is
    #: ``annotations.readOnlyHint is True`` — and `exclude=True` like the other
    #: plumbing fields so it never reaches a provider wire object.
    mcp_annotations: dict[str, Any] | None = Field(default=None, exclude=True)
    #: MCP tool ``_meta`` captured from ``tools/list`` (e.g. SEP-1865
    #: ``io.modelcontextprotocol/ui`` and ``openai/outputTemplate``). Host-side
    #: only (``exclude=True``) so it never crosses onto LLM provider tool schemas.
    mcp_meta: dict[str, Any] | None = Field(default=None, exclude=True)
    #: Validated ``ui://`` MCP App resource URI extracted from ``mcp_meta``, or ``None``.
    ui_resource_uri: str | None = Field(default=None, exclude=True)
    #: Validated ``_meta.ui.visibility`` tuple (default ``("model", "app")``).
    ui_visibility: tuple[str, ...] = Field(default=("model", "app"), exclude=True)
    #: Per-CALL tier override. A tool whose tier is the highest of its ops
    #: (``hub``: resume starts a session, so the tool is write-tier) still has
    #: read-only ops (``list``, ``peek``) that must not prompt; this hook lets
    #: the call's arguments pick the tier. ``None`` means the static tier.
    call_approval_tier: Callable[[dict[str, Any]], Literal["read", "write", "exec"]] | None = Field(
        default=None, exclude=True
    )
    #: PLAN-TIME refusal: ``(validated args, offered tool names) -> message |
    #: None``. Runs during planning, before the batch, so a call this tool will
    #: not run is refused
    #: without a card being announced and — the reason this exists — WITHOUT an
    #: approval prompt. Without it the operator is asked to approve a call the
    #: tool then refuses itself, which reads as the harness wasting their
    #: decision (review Q-2 on #1546: a foreground ``sleep 1500`` is exec-tier,
    #: so the gate fired first).
    #:
    #: The refusal is reported as a MODEL fault (``FAULT_INVALID_ARGUMENTS``),
    #: like a schema violation, because the shape is one the harness declines to
    #: run and the result tells the model how to re-shape it — the same posture
    #: as a rejected line range. A tool with a hook keeps its execute-time check
    #: too: this path covers the loop, and ``execute`` is also reachable
    #: directly (tests, the dispatch bridge), from where no hook runs.
    #:
    #: The SECOND argument is the names of the tools the calling session
    #: actually holds (``_plan_call`` reads them off ``context.tools``), and it
    #: is there because a refusal that names a replacement the reader does not
    #: have routes it straight into ``Tool not found`` — the failure the first
    #: refusal in this family exists to remove. A hook that cannot tell must not
    #: guess; the loop always can.
    refuse_args: Callable[[dict[str, Any], frozenset[str]], str | None] | None = Field(
        default=None, exclude=True
    )


# ---------------------------------------------------------------------------
# Events — the engine→UI boundary
# ---------------------------------------------------------------------------


#: The discriminator literal of a concrete event, defaulting to plain ``str``
#: so an unparameterized ``AgentEvent`` still means "any event". Declaring it
#: covariant is what lets a handler take ``AgentEvent`` and receive any
#: concrete subclass while each subclass keeps its exact ``Literal`` type —
#: the discriminator is written once at construction and never reassigned.
EventTypeT = TypeVar("EventTypeT", bound=str, default=str, covariant=True)


class AgentEvent(BaseModel, Generic[EventTypeT]):
    """Base event. ``type`` discriminates; UIs match exhaustively."""

    model_config = ConfigDict(extra="allow")

    type: EventTypeT

    # Owner-local only. Relay callbacks can lag the canonical fold across a
    # desktop bind. This position never enters the journal or wire schema.
    _live_ordinal: int = PrivateAttr(default=0)


class AgentStartEvent(AgentEvent[Literal["agent_start"]]):
    type: Literal["agent_start"] = "agent_start"
    # Per-session monotonic turn counter; lets UIs drop a superseded
    # agent_end that arrives after the next agent_start.
    generation: int = 0


class ProviderFailure(BaseModel):
    """Typed evidence about the LAST failed provider request of a failed turn.

    Published on ``agent_end.provider_failure`` for an external supervisor that
    must decide, without reading prose, whether the request could have started
    work (``providers/failure_evidence.py`` has the why and the sources; the
    exec NDJSON contract is in ``docs/EXEC.md``). Every field is
    harness-authored typed state, never parsed from a message. ``None`` fields
    are OMITTED from every dump: absent reads as "not proven", never as false.
    """

    model_config = ConfigDict(extra="allow")

    #: lop hosting id and exact model id of the failing request.
    provider: str
    model_id: str
    #: HTTP status received, or absent when none was (transport failure, or a
    #: local refusal before dispatch).
    status: int | None = None
    #: ``ProviderErrorKind``: billing|quota|auth|timeout|transient|request|aborted|unknown.
    kind: str = "unknown"
    #: The provider's ``error.type``/``error.code``, from a finite allowlist
    #: (``failure_evidence.ERROR_TYPES``/``ERROR_CODES``); ``""`` when absent or
    #: outside it.
    error_type: str = ""
    error_code: str = ""
    #: False ONLY when the socket provably never wrote the request (dns/connect/
    #: tls failure, or a local pre-dispatch refusal).
    request_sent: bool | None = None
    #: True once the provider streamed any response event for this request;
    #: False when the status line itself was the error or the socket failed
    #: before a response could start; absent when unknown.
    accepted: bool | None = None
    #: dns|connect|tls|write|read for a transport failure, else ``""``.
    transport_phase: str = ""
    #: The provider's Retry-After (or equivalent reset), in milliseconds.
    retry_after_ms: int | None = None
    #: The selector the turn started from, when lop itself moved to another
    #: provider/model before this request (same meaning as
    #: ``AgentEndEvent.failover_from``); ``""`` otherwise.
    failover_from: str = ""
    #: Why failover stopped on this failure: ``"none_configured"`` (retry and
    #: modelFallback enabled with zero fallback hops), ``"disabled"`` (retry or
    #: modelFallback off), ``"exhausted"`` (configured hops all failed), or
    #: ``""`` when absent/not stamped. Omitted from serialized dumps when empty.
    failover_state: str = ""

    @model_serializer(mode="wrap")
    def _omit_unproven(self, handler: Any, info: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for field in ("status", "request_sent", "accepted", "retry_after_ms"):
                if data.get(field) is None:
                    data.pop(field, None)
            if not data.get("failover_state"):
                data.pop("failover_state", None)
        return data


class AgentEndEvent(AgentEvent[Literal["agent_end"]]):
    type: Literal["agent_end"] = "agent_end"
    messages: list[AgentMessage] = Field(default_factory=list)
    aborted: bool = False
    error: str | None = None
    generation: int = 0
    #: Why the turn was CUT OFF by something other than a deliberate stop, when
    #: that is what happened. ``cut_off_cause`` is the machine token
    #: (``incidents.CUT_OFF_CAUSES``); ``cut_off`` is its rendered operator
    #: sentence, carried so a viewer can name the cause without re-deriving it
    #: from the vocabulary. Both default to ``""``, which is also what an OLD
    #: runtime produces — and ``AgentEvent`` is ``extra="allow"``, so an old
    #: viewer that has never heard of these fields keeps them as extras and
    #: never fails validation. That is the whole backwards-compatibility story
    #: here: no ``PROTOCOL_VERSION`` bump is needed for an additive field on a
    #: frame old readers already accept.
    cut_off: str = ""
    cut_off_cause: str = ""
    #: WHICH model produced ``error``, as ``provider/model``, and the selector
    #: the request started from when the failure came from a DIFFERENT target.
    #:
    #: The failover stamps this on the ``ProviderError`` it raises; the loop
    #: copies it here. Without it the REPORTING layer could only read the
    #: session's selected model, which is how an OpenAI ``cyber_policy``
    #: refusal reached the operator attributed to Anthropic — a provider the
    #: turn had already failed over FROM and never reached. Additive with a
    #: ``""`` default: ``AgentEvent`` is ``extra="allow"``, so an old viewer
    #: keeps them as extras and an old runtime's event simply carries no
    #: attribution (the same story ``cut_off`` tells above).
    failing_model: str = ""
    failover_from: str = ""
    #: The LAST failed provider request of a FAILED turn, as typed evidence
    #: (:class:`ProviderFailure`); ``None`` -- and then OMITTED from the frame,
    #: see the serializer below -- on a successful or aborted turn, and on a
    #: failure that was not a provider request's. Additive on the same terms as
    #: ``cut_off`` above: old viewers keep it as an extra.
    provider_failure: ProviderFailure | None = None
    # A post-turn compaction happens after the loop creates this event but before
    # the session releases it. Keep the billed messages intact while letting the
    # session replace their now-invalid pre-compaction occupancy reading.
    context_tokens: int | None = None
    #: §14 (docs/design/monitor-tool.md): whether this turn's completion may
    #: notify. The SESSION computed the value once, at turn end, and stamped it
    #: here; every consumer gates on it and none re-derives it from the event's
    #: other fields. Defaults True so an event constructed without the field —
    #: a synthetic end, or one produced by a pre-field build — keeps every
    #: existing reader's behaviour.
    notify: bool = True
    #: ADR 0009 (mobile repo ``docs/adr/0009-*``): the run's ORIGIN, the surface
    #: of its most recent human input or the conversation's inherited driver
    #: (``mobile``/``remote``/``desktop``/``tui``/``unknown``). Stamped by the
    #: session beside ``notify``; ``""`` (a synthetic end, an older build) reads
    #: as ``unknown`` and routes as non-mobile.
    origin: str = ""
    #: ADR 0009 §3: an ask opened in this run's window is still open at its end.
    #: Computed independently of ``notify`` (a wake run ending on ``ask_user``
    #: has ``notify = False`` and must still reach an away phone).
    needs_user: bool = False
    #: Permission/request is not completion. The loop may nominate a settled
    #: invocation; only the owning Session, after host continuations settle,
    #: commits acceptance. Defaults never reconstruct authority on replay.
    quiet_requested: bool = False
    quiet_accepted: bool = False

    @model_serializer(mode="wrap")
    def _omit_absent_provider_failure(self, handler: Any, info: Any) -> Any:
        """Leave ``provider_failure`` out of every dump when there is none.

        A serializer rather than ``exclude_if`` for ``Usage``'s reason (pydantic
        floor is 2.7): the contract is that a successful turn's frame carries no
        such key at all, at every dump site.
        """
        data = handler(self)
        if isinstance(data, dict) and data.get("provider_failure") is None:
            data.pop("provider_failure", None)
        return data


class ProviderTurnStartEvent(AgentEvent[Literal["provider_turn_start"]]):
    """The provider began generating for the request that is on the wire.

    THE acceptance boundary for an external supervisor. A runtime that drives
    lop as a subprocess (Minerva's agent-runtime-svc does) commits "this prompt
    was accepted and must not be resubmitted" when it sees this event, because
    resubmitting a prompt the provider already acted on can duplicate external
    side effects — a pushed commit, an opened MR, a sent message.

    It is deliberately NOT ``message_start``. The loop yields that one from a
    bare placeholder message before the ``ChatRequest`` exists, so a boundary
    keyed on it would mark a prompt un-retryable that DNS, auth, or a rate
    limit could still reject — silently losing the work while the supervisor
    believed it was accepted.

    ``response_id`` is the provider's native turn identity, or ``None`` for
    a wire with no stable ID (Google) or a withheld ID. A consumer that
    requires no-replay proof must treat missing proof as indeterminate rather
    than inventing an ID. A native stream that omits its opener supplies no
    boundary; absence alone is not proof the request never went out.

    **One turn may emit SEVERAL of these, and the LATEST supersedes.** A
    credential rotation or a provider fallback retries the request, and each
    reported boundary names its own attempt. This is not a duplicate to be
    deduplicated: the earlier attempt failed
    before rendering anything, so its id names a turn that produced no output,
    while the last one names the turn actually being served. A consumer
    committing no-replay proof must therefore key on the most recent id rather
    than the first, or it will hold proof for an attempt that was abandoned.
    """

    type: Literal["provider_turn_start"] = "provider_turn_start"
    response_id: str | None = None
    provider: str | None = None
    model_id: str | None = None


class TurnStartEvent(AgentEvent[Literal["turn_start"]]):
    type: Literal["turn_start"] = "turn_start"


class TurnEndEvent(AgentEvent[Literal["turn_end"]]):
    type: Literal["turn_end"] = "turn_end"
    message: AgentMessage | None = None
    tool_results: list[ToolResult] = Field(default_factory=list)


class MessageStartEvent(AgentEvent[Literal["message_start"]]):
    type: Literal["message_start"] = "message_start"
    message: AgentMessage


class MessageUpdateEvent(AgentEvent[Literal["message_update"]]):
    type: Literal["message_update"] = "message_update"
    message: AgentMessage
    delta: str = ""  # incremental text for this update (UIs should append, not re-read)
    # The same assistant message can resume after commentary. Apply this edge
    # AFTER the delta: a slow subscriber may receive both in one update.
    prose_ended: bool = False

    @model_serializer(mode="wrap")
    def _omit_inactive_edge(self, handler: Any) -> Any:
        # Keep ordinary updates byte-compatible even at the pydantic 2.7 floor.
        data = handler(self)
        if not self.prose_ended:
            data.pop("prose_ended", None)
        return data


class MessageEndEvent(AgentEvent[Literal["message_end"]]):
    type: Literal["message_end"] = "message_end"
    message: AgentMessage


class ReasoningDeltaEvent(AgentEvent[Literal["reasoning_delta"]]):
    """A fragment of the model's PRIVATE reasoning channel reached the harness.

    The wire clients have always emitted ``StreamReasoningDelta``
    (``providers/clients.py``), but the loop had no case for it and dropped it:
    nothing about the model's thinking reached any front end, so the whole
    reasoning phase was a still screen. Measured, on the same question: the
    first reasoning fragment arrives 455 ms before the first text token on a
    102-token prompt, and 1,750 ms before it on a 142k-token cached prompt --
    and 86.5% of deepseek-flash turns reason at all. This event is that channel
    made visible, and nothing more.

    DISPLAY-ONLY is the contract, and it is load-bearing in three places:

    * it never enters an assistant message's content, so it never reaches the
      transcript, the compaction summariser, or the next request's messages;
    * it is never written back as ``reasoning_content`` on the wire -- the echo
      deepseek 400s on, and the reason ``providers.clients._replay_chat_message``
      validates provenance at all;
    * ``Content`` (``TextContent | ImageContent``) is deliberately NOT extended
      with a reasoning block. A content type would make reasoning legal
      transcript state, which is exactly what the two points above forbid; the
      event channel is the whole of its representation, so no consumer can
      accidentally persist it by appending content.

    ``message_id`` is the assistant message streaming when the fragment
    arrived, so a consumer can group one model call's reasoning and retire it
    when the answer starts. ``delta`` is the ONE fragment, never the accumulated
    text: reasoning arrives token by token, and a re-dumped accumulation is what
    made the desktop's frames oversize (``session/runtime/server.py``).

    A consumer that does not know this event renders exactly what it rendered
    before -- nothing.

    The ``type`` token is deliberately the wire fragment's OWN name
    (``StreamReasoningDelta``): this event is a 1:1 republication of that
    channel, so the shared word reads as one thing. The two are never seen by
    one dispatcher -- the wire union is consumed inside the harness's stream
    branch and this union only downstream of it -- so the name is not an
    ambiguity to resolve later.
    """

    type: Literal["reasoning_delta"] = "reasoning_delta"
    message_id: str = ""
    delta: str


class HistoryDeltaEvent(AgentEvent[Literal["history_delta"]]):
    """Settled transcript rows that became durable while no frontend painted them.

    Emitted by a reconnecting follower for the durable gap between what it
    painted before losing the runtime and the fresh sync's cursor. It is a
    HISTORY contract, not a live one: every row is already settled, so the
    consumer must project each row through the same role-aware settled-history
    renderer a cold resume uses — user rows as user rows, assistant prose and
    tool calls as prose and tool cards paired with their results, custom rows
    through their own block paths. Replaying the gap as per-row live
    ``message_end`` events collapsed every role into assistant speech (review
    round 3, MAJOR-1/U7/D1), which is exactly the failure this event exists to
    make unrepresentable.

    ``messages`` preserves durable order and carries tool-result rows beside
    the calls that asked for them, because the settled renderer pairs them by
    ``tool_call_id`` rather than by adjacency.
    """

    type: Literal["history_delta"] = "history_delta"
    messages: list[AgentMessage] = Field(default_factory=list)
    # A replay-changing generation cannot be appended to the old viewport.
    reset: bool = False


class ToolCallComposeEvent(AgentEvent[Literal["tool_call_compose"]]):
    """The model is STILL WRITING a tool call; nothing has run yet.

    Emitted while the arguments stream in, because for a large one they stream
    for a long time: asking for a file of any size means tens of kilobytes of
    `content` arriving token by token, and until the last one lands there is no
    call to execute, no `tool_execution_start`, and — before this event — nothing
    on screen. The user watches a spinner for minutes and reasonably concludes
    the agent has hung. It has not; it is dictating.

    ``argument_bytes`` is the running size of the arguments seen so far, which is
    the only honest progress signal available: the model never says how much is
    left. ``tool_call_id`` is the provider's id when it has arrived and an
    index-derived placeholder before that, so a UI can correlate this with the
    ``tool_execution_start`` that eventually follows.

    ``intent`` is the model's own ``i`` narration, scraped out of the partial
    JSON as soon as its string closes and ``None`` until then — never a
    half-word, because a label growing character by character on a repainting
    row reads worse than no label. This is the highest-value place the field
    appears: ``argument_bytes`` says the agent is alive, and only the intent
    says what for, across the longest silence of the turn.

    ``supersedes_tool_call_id`` announces that THIS frame and the frames that
    carried ``supersedes_tool_call_id`` as their id are the SAME call, whose
    real id has arrived. It is set only when the row was first announced under
    an index-derived placeholder, and then on EVERY later frame for that call:
    the identity moves once, but the announcement is repeated so a compacted or
    overflowing queue cannot drop the only copy of it. Applying it twice is
    defined to be the same as applying it once — the second time there is no
    placeholder left to retire.

    It exists because the two id spaces otherwise never meet. A provider that
    sends a call's ``name`` before its ``id`` makes the loop announce the row as
    ``compose:{index}``, while ``tool_execution_start``/``_end`` carry the
    provider's real id. Anything that keys rows by ``tool_call_id`` — the
    in-flight seed in ``_fold_live_event``, the TUI's composing cards, the
    mobile projection's rows — then holds TWO records for one call, and a
    viewer joining mid-turn is handed a composing row nothing can ever adopt or
    settle: at turn end it is painted ``⊘ interrupted`` on a call that
    SUCCEEDED. The promotion frame is what lets each of those consumers rekey
    the row it already has instead of opening a second one.

    Why an explicit announcement rather than silently re-deriving the key each
    frame: re-deriving is what this code used to do, and it changed the key
    mid-stream with nobody told, so the UI mounted a second row for one call and
    then marked the abandoned one interrupted (see the latch comment in
    ``harness/loop.py``). The identity moves exactly once, and it says so.

    Additive on purpose. An older runtime never sets it and every consumer
    keeps today's behaviour; an older viewer receiving it ignores it, because
    ``AgentEvent`` allows extra fields.

    ``dictation_complete`` marks the LAST frame of a call's dictation — the one
    the producer cannot send again, because the step's stream has ended. It
    exists because a composing row is a PREDICTION that a call exists, and the
    producer used to announce the prediction's beginning and then only one of
    its three endings (the call starts; it is queued behind a sibling's
    execution group and starts much later; it never runs at all). A call
    composed in a batch that ends with ``wait(wait_ms=1800000)`` ahead of an
    ``exclusive`` sibling therefore kept a row saying ``composing…`` — with a
    ticking clock — for the sibling's whole half-hour, which is exactly how it
    was reported. The frame carries the final ``argument_bytes`` (not merely the
    last reported one) so the row it settles keeps the size it really reached.

    ``not_run_reason`` is the never-run ending, bounded to one clipped line (the
    wire and the seed both budget text, and this rides both), and set only on a
    call parked at planning or skipped by steering. Those calls deliberately
    have no ``tool_execution_start``/``_end`` — the API server matches tool
    records by id, and a synthetic start would claim the tool ran — so the
    compose surface is the only one that announced them and the only one that
    can honestly settle them.

    ``not_run_kind`` is the FAULT_* CLASS of that verdict, for a consumer to
    route on rather than parse the reason's wording: the ``{skipped, aborted}``
    pair (``INTERRUPTED_FAULTS``) settles the row as ``interrupted``, while the
    planning faults keep the failure class ``not_run_reason`` already paints.
    A plain ``str`` rather than a Literal, deliberately — the field is additive,
    and a Literal would make today's viewer REJECT a future value instead of
    ignoring it. Only the terminal never-run frame carries a value; ``None``
    means "no verdict" (an ordinary dictation frame, or an older producer) and
    every consumer keeps today's behaviour for it.
    """

    type: Literal["tool_call_compose"] = "tool_call_compose"
    tool_call_id: str
    tool_name: str
    argument_bytes: int = 0
    intent: str | None = None
    supersedes_tool_call_id: str | None = None
    dictation_complete: bool = False
    not_run_reason: str | None = None
    not_run_kind: str | None = None


class ToolExecutionStartEvent(AgentEvent[Literal["tool_execution_start"]]):
    type: Literal["tool_execution_start"] = "tool_execution_start"
    tool_call_id: str
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    intent: str | None = None
    #: The WALL-CLOCK instant this call began executing, stamped by the
    #: producer because no consumer can recover it afterwards.
    #:
    #: Without it a frontend has only its own arrival instant, and the only
    #: frontend that notices is one that attaches to work already in flight —
    #: a sidebar switch back to a conversation whose tool is still running, a
    #: re-attach, a `/resume` onto a live turn. Those widgets are constructed
    #: at the switch, so the live row's elapsed clock restarts there and counts
    #: up from a zero belonging to the viewer rather than to the call: the
    #: reported frame was a `bash` row reading `27s` and this event's true
    #: start being half an hour earlier.
    #:
    #: ``None`` is a REAL answer rather than a missing value to be defaulted.
    #: The field is additive, so every event an older runtime produced lacks
    #: it, and a consumer that substituted its own fold or arrival instant
    #: would print an age it invented — exactly the failure the widgets' blank
    #: column exists to refuse. Consumers withhold the clock instead.
    #:
    #: Epoch rather than monotonic on purpose: this value crosses a process
    #: boundary (``live_events`` is serialized onto the attach wire), and a
    #: monotonic reading is not comparable across processes. It does NOT cross
    #: the durable boundary: ``FrontendSessionState.checkpoint()`` strips the
    #: folded map, so a resumed session never sees a stamp and withholds, which
    #: is why absence above is described as a real answer rather than an
    #: oversight. Readers convert the AGE once and then tick on their own
    #: monotonic clock, so a later system-clock adjustment cannot move a
    #: counter that is already running.
    started_at_epoch: float | None = None


class ToolExecutionUpdateEvent(AgentEvent[Literal["tool_execution_update"]]):
    type: Literal["tool_execution_update"] = "tool_execution_update"
    tool_call_id: str
    tool_name: str
    partial_result: AgentToolUpdate


class ToolExecutionEndEvent(AgentEvent[Literal["tool_execution_end"]]):
    """A tool finished. ``is_error`` mirrors ``result.is_error``.

    The flag is kept as a serialized field because UI clients and the JSON
    exec stream read it directly, but it is NOT an independent input: a
    producer that sets only ``result.is_error`` (or only the flag) would
    otherwise ship an event whose two halves disagree, and a UI reading the
    flag renders a failed tool as a success. The validator ORs them so the
    two can never drift.
    """

    type: Literal["tool_execution_end"] = "tool_execution_end"
    tool_call_id: str
    tool_name: str
    result: ToolResult
    duration_s: float | None = None
    is_error: bool = False

    @model_validator(mode="after")
    def _sync_error_flag(self) -> "ToolExecutionEndEvent":
        if self.result.is_error and not self.is_error:
            object.__setattr__(self, "is_error", True)
        return self


class NoticeEvent(AgentEvent[Literal["notice"]]):
    type: Literal["notice"] = "notice"
    text: str
    #: Optional catalogue id and parameters behind ``text`` (RFC §2.6).
    #:
    #: ``text`` stays present and English-first so older clients read exactly
    #: what they read before; a locale-aware viewer can re-render from
    #: ``code``/``params`` without parsing prose. Additive, like ``headline``.
    code: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    kind: Literal["info", "warning", "error"] = "info"
    # A nonterminal handoff can need attention independent of notice severity.
    # Correlate with the running call, not the translated text or a provider URL.
    attention: Literal["user_action"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    tool_call_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A SHORT glance for the boot toast, when the emitter knows the state.
    #:
    #: While the splash is up a notice is shown twice — as a durable splash row
    #: carrying the full sentence, and as a toast, which is one clause with no
    #: wrap. A toast with no headline falls through to a blind 35-cell cut
    #: (``tui/app.py:_splash_toast_headline``), which lands mid-phrase:
    #: ``tool approvals: auto — config.yml c…``. That fallback has already
    #: regressed once when a sibling message was added without a headline, and
    #: the fix recorded there is that callers which KNOW the state pass one
    #: rather than have prose re-parsed for a magic phrase.
    #:
    #: On the event rather than at the terminal because these notices are
    #: emitted by the RUNTIME, one process away: a headline derived at the
    #: viewer could only be derived by matching on the sentence, which is the
    #: fragile thing this field exists to replace. Empty means "no opinion" and
    #: the existing fallback applies, so every other emitter is unaffected.
    headline: str = ""


class WakeDeliveredEvent(AgentEvent[Literal["wake_delivered"]]):
    """A scheduled wake's prompt was handed to the session for delivery.

    Carries the FULL formatted text so a front end can render an expandable
    receipt (the collapsed line names the wake; the expansion is the message).
    ``catchup`` marks the aggregated resume prompt — several overdue wakes
    folded into one — which renders differently and, being user-attributed,
    must not also replay as a user row.

    Not a NoticeEvent: a wake delivery is expandable content (the delivered
    prompt), not a one-line statement, and a notice has no body to expand.
    """

    type: Literal["wake_delivered"] = "wake_delivered"
    text: str
    catchup: bool = False
    #: Identity of the delivery, so a front end can dedup its live receipt
    #: against the persisted ``wake_prompt`` on a later history replay. Empty
    #: for a catch-up (it folds several wakes and is never replayed).
    wake_id: str = ""
    occurrence: int = 0


class MonitorDeltaEvent(AgentEvent[Literal["monitor_delta"]]):
    """A material monitor delta was handed to the session for delivery.

    Modeled on :class:`WakeDeliveredEvent`: it carries the FULL formatted
    text so a front end can render an expandable receipt (the collapsed line
    names the monitor; the expansion is the envelope plus the bounded delta),
    and it is emitted BEFORE the turn spawn so the receipt paints ahead of
    the work it triggered. ``monitor_id`` is the cancel handle an agent needs
    to stop its own watch; the counts ride as fields so a surface can render
    them without re-parsing the sentence.
    """

    type: Literal["monitor_delta"] = "monitor_delta"
    text: str
    monitor_id: str = ""
    name: str = ""
    changes: int = 0
    skipped: int = 0


class AskResponseDeliveredEvent(AgentEvent[Literal["ask_response_delivered"]]):
    """A queued ask's answer (or decline, or late answer) was handed to the
    session for delivery.

    Modelled on :class:`WakeDeliveredEvent`, and emitted BEFORE the turn spawn
    so a front end paints the response card ahead of the work it triggers — the
    ask's whole value is that the answer arrives as a TURN, and a surface that
    only learned of it from the transcript would paint it a turn late.

    ``status`` is one of ``answered``/``late``/``declined``; a decline rides
    this type deliberately (design §2.3), because a decline is a
    response-shaped fact and a second type would be a second thing to register,
    render and drop silently.
    """

    type: Literal["ask_response_delivered"] = "ask_response_delivered"
    text: str
    ask_id: str = ""
    status: str = ""


class AskTimeoutDeliveredEvent(AgentEvent[Literal["ask_timeout_delivered"]]):
    """A queued ask's deadline passed and its notice was handed to the session.

    The receipt exists so a surface can mark the ask *timed out* the moment the
    notice is injected rather than waiting for a transcript replay — the ask
    stays answerable, and the state the human needs to see is "the agent moved
    on", which is exactly the moment this fires.
    """

    type: Literal["ask_timeout_delivered"] = "ask_timeout_delivered"
    text: str
    ask_id: str = ""
    urgent: bool = False


class PeerMessageDeliveredEvent(AgentEvent[Literal["peer_message_delivered"]]):
    """A message from ANOTHER local lop session (`lop send`) was delivered here.

    Fires the instant the message lands in this session's transcript/context,
    even while the session is idle, so the attached TUI can paint the
    cross-session indicator immediately rather than waiting for the next turn
    render. Carries ``body`` (the raw text the human reads) and ``sender`` (the
    advisory pid/conversation/model identity for the indicator label).

    Modeled on ``WakeDeliveredEvent`` (which also fires before/around a turn):
    ``message_id`` lets a front end dedup this live receipt against the
    persisted ``peer_message`` row on a later history replay, so a resumed
    session does not double-paint the same delivery.

    ``custom_type`` carries the DELIVERY's provenance kind (H4e-render): the
    persisted ``CustomMessage``'s ``custom_type``, so a live front end paints
    the same card the history replay will (a ``team_bridge_message`` is its own
    card, never a generic peer one — §13.4). Empty on events a pre-carriage
    build emitted, which reads as the legacy peer kind.
    """

    type: Literal["peer_message_delivered"] = "peer_message_delivered"
    body: str
    #: Advisory sender identity (pid/session_id/conversation_name/model_label/
    #: cwd). All fields optional — an older/leaner sender still delivers.
    sender: dict[str, Any] = Field(default_factory=dict)
    #: Transcript entry id of the persisted peer message, for replay dedup.
    message_id: str = ""
    #: The persisted row's ``custom_type`` (provenance kind), empty = peer.
    custom_type: str = ""
    #: The persisted row's ``details`` verbatim — the field a D1 bridge card is
    #: built from (``details["bridge"]``: the member, their organization, the
    #: screened excerpt, all of them the RECEIVER's validated provenance).
    #:
    #: WHY THE LIVE RECEIPT CARRIES IT (round 13). The live paint and the history
    #: replay must select the SAME card (§13.4) — the replay fold reads the row's
    #: ``details``, so a live receipt that carried only ``body`` left the live
    #: branch with nothing to build the provenance view from: it read a
    #: ``details`` attribute the TUI message did not have, raised
    #: ``AttributeError`` inside the message handler, and painted NO card at all
    #: for a bridge delivery that arrived live (measured: two of this file's
    #: sibling tests timed out waiting for the live card). Empty on a plain peer
    #: delivery and on an older/leaner sender, which paints the same degraded
    #: card it painted before.
    details: dict[str, Any] = Field(default_factory=dict)


class SteeringDeliveredEvent(AgentEvent[Literal["steering_delivered"]]):
    """Queued steering messages have entered the model's context.

    Emitted by the session at the moment its steering queue is DRAINED, which is
    the only moment anything can honestly say a mid-turn message was delivered.
    ``steer()`` is fire-and-forget by design — it drops a message on a queue the
    loop empties at its next tool/message boundary — so before this there was no
    signal at all between "queued" and the agent's eventual reply, and a front
    end that told the user "queued" had nothing to correct it with.

    ``count`` is how many messages went in together: a user who sent three lines
    while a tool ran has them all delivered at one boundary, and a receipt per
    message would claim three deliveries where there was one.

    Not a NoticeEvent: this is a state transition a UI RECONCILES against (the
    queued row it already painted), not a line to print. A notice would append a
    second row saying the first row is now wrong.
    """

    type: Literal["steering_delivered"] = "steering_delivered"
    count: int = 1


class SubagentStartEvent(AgentEvent[Literal["subagent_start"]]):
    """A child session was registered as a background job.

    Subagent events are NOT the parent loop's own boundary events: they relay
    one CHILD session's lifecycle onto the parent's stream so a front end can
    render the child's progress. ``job_id`` is the AsyncJob id every event of
    this subagent carries, which is what lets a UI group them.
    """

    type: Literal["subagent_start"] = "subagent_start"
    job_id: str
    label: str
    agent_id: str | None = None
    #: The ``provider/model-id`` the child actually runs on, once known. Set
    #: by the runner from the BUILT child (its effective label, so a resumed
    #: child restored onto a fallback reports that fallback). ``None`` only
    #: for emitters that predate the field. It exists so a consumer can name
    #: the model behind a delegated review from the event alone, which is the
    #: fact that was missing when a pinned reviewer silently ran on the
    #: author's model and nothing on the stream said so.
    model: str | None = None
    #: Mirrors ``run_subagent(announce=...)``. ``False`` marks a harness-internal
    #: child whose result is consumed by its launcher and never injected into the
    #: parent conversation, so surfaces must not paint its lifecycle as a
    #: user-facing completion/notice. ``True`` is the default so older emitters
    #: and consumers stay compatible (additive wire field: no PROTOCOL_VERSION bump).
    announced: bool = True


class SubagentProgressEvent(AgentEvent[Literal["subagent_progress"]]):
    """A throttled relay of a child session's activity.

    The relay emits one of these on tool starts/ends and message ends —
    NEVER on every stream delta — because a child streaming a file token by
    token would otherwise flood the parent stream with per-delta events.
    ``progress`` is a short human-readable description of the step.
    """

    type: Literal["subagent_progress"] = "subagent_progress"
    job_id: str
    label: str
    progress: str
    #: Mirrors ``run_subagent(announce=...)``; ``False`` for a harness-internal
    #: child that is never shown as a user-facing conversational notice.
    announced: bool = True


class SubagentEndEvent(AgentEvent[Literal["subagent_end"]]):
    """A child session settled. The front end renders completion from THIS
    event; the runner deliberately adds no NoticeEvent or transcript write
    for it, so there is exactly one delivery path."""

    type: Literal["subagent_end"] = "subagent_end"
    job_id: str
    label: str
    status: str  # completed | failed | cancelled
    result_text: str | None = None
    error_text: str | None = None
    #: Why the child was CUT OFF, when it was: the machine token
    #: (``incidents.CUT_OFF_CAUSES``) and its rendered operator sentence. Both
    #: ``""`` for a clean completion or a deliberate stop, which is also what an
    #: OLD child runtime produces — the same backwards-compatibility story
    #: ``AgentEndEvent.cut_off`` states at length, and the reason an additive
    #: field here needs no ``PROTOCOL_VERSION`` bump.
    cut_off: str = ""
    cut_off_cause: str = ""
    last_step: str = ""
    wip_ref: str = ""
    death_cause: str = ""
    #: Mirrors ``run_subagent(announce=...)``; ``False`` for a harness-internal
    #: child whose result the launcher consumes itself, so a surface must not
    #: render this end as a user-facing conversational completion/notice.
    announced: bool = True


class CompactionStartEvent(AgentEvent[Literal["compaction_start"]]):
    """A compaction pass began. ``reason`` is ``context-window`` for the
    automatic trigger, ``manual`` when the user asked for it."""

    type: Literal["compaction_start"] = "compaction_start"
    reason: str


class CompactionEndEvent(AgentEvent[Literal["compaction_end"]]):
    """A compaction pass settled.

    ``tokens_before`` is the figure the gate acted on (``max(provider
    context, local estimate)``); ``tokens_after`` is that figure minus the
    history-only saving, measured by one local ruler on both sides with
    archive frames priced at the provider's image billing — so a host can
    report what the pass ACHIEVED in numbers that agree with the status band
    and the next provider bill, and can subtract the pair from its own
    reading without double-counting the request overhead the pass never
    touched. Compaction is slow and its effect is invisible in the
    transcript, so "context compacted" alone asks the user to take it on
    faith. Both are zero when the pass failed, and ``strategy`` is the
    concrete mechanism that ran (``snapcompact`` or ``context-full``).
    """

    type: Literal["compaction_end"] = "compaction_end"
    reason: str
    success: bool
    strategy: str = ""
    tokens_before: int = 0
    tokens_after: int = 0
    #: Optional one-clause explanation appended to the receipt, for a pass
    #: whose timing the numbers alone do not explain. The compaction advisor
    #: (BETA) sets it when it pulled the trigger below the configured
    #: threshold: without it an early pass reads as the trigger misfiring.
    #: Optional and defaulting to ``None`` so a host that predates it (and
    #: every ordinary size-triggered pass) is unchanged.
    detail: str | None = None
    #: Which SIZE term the gate was over when this pass ran, so a reader of a
    #: recorded session need not reconstruct it: ``"tokens"``,
    #: ``"wire_bytes"`` (the serialized-request trigger, which fires on image
    #: weight far below any token line), ``"tokens+wire_bytes"``, or
    #: ``"none"`` for a pass neither size term forced (manual, advised, idle;
    #: ``reason`` and ``detail`` say which). Without it a byte-fired pass at
    #: 35k tokens of a 400k threshold is indistinguishable from a misfire, and
    #: the three episodes that motivated the field had to be diagnosed from
    #: estimated artifact sizes. ``""`` when the pass failed or the session
    #: could not measure. Diagnostic only: no host branches on it.
    trigger: str = ""
    #: Serialized request size (``compaction.tokens.estimate_wire_bytes``, a
    #: BYTE ruler, never comparable with the token figures above) of the
    #: history the pass planned against, and of the committed context the next
    #: request sends. ``wire_bytes_trigger`` is the resolved soft byte trigger
    #: the pair is read against (0 = disabled), so ``trigger - after`` is the
    #: room the pass left before the next byte-fired one. All three default to
    #: 0 so a host that predates them, and every failed pass, is unchanged.
    wire_bytes_before: int = 0
    wire_bytes_after: int = 0
    wire_bytes_trigger: int = 0


class RetryStartEvent(AgentEvent[Literal["retry_start"]]):
    type: Literal["retry_start"] = "retry_start"
    attempt: int
    error: str
    fallback_model: str | None = None


class ModelChangeEvent(AgentEvent[Literal["model_change"]]):
    """The model ACTUALLY SERVING requests changed mid-session.

    Emitted when a provider fallback pins a different model (``is_fallback``
    True), when the primary route recovers and requests return to the selected
    model (``is_fallback`` False), and when the user switches models. The
    fallback notice ("provider failure — falling back to …") narrates the
    moment; this event is what lets a front end keep its MODEL DISPLAY truthful
    for the rest of the fallback's lifetime — without it the status band keeps
    asserting the selected model while every request goes elsewhere.

    ``provider``/``model_id`` name the model now in force (the fallback while
    one is pinned, the selected model otherwise); ``effort`` is the reasoning
    level that model is actually running at, which matters because a fallback
    target may clamp the user's chosen level to its own ladder.
    """

    type: Literal["model_change"] = "model_change"
    provider: str
    model_id: str
    effort: str | None = None
    # A route edge (pin, recovery, switch) must carry its cause; a display-only
    # refresh sets ``context_metadata`` instead, and headless text skips it.
    reason: str = ""
    is_fallback: bool = False
    # The model-in-force's own window, carried so consumers that hold only the
    # event (a parent relaying a child's stream) can keep their usage
    # denominators truthful without re-resolving the model themselves. Zero
    # means the emitter did not know, and readers keep their previous value.
    context_window: int = 0
    default_context_window: int | None = None
    max_context_window: int | None = None
    context_metadata: bool = False
    context_metadata_resolved: bool = False


class RetryEndEvent(AgentEvent[Literal["retry_end"]]):
    type: Literal["retry_end"] = "retry_end"
    success: bool


class OutputValidationEvent(AgentEvent[Literal["output_validation"]]):
    """The harness checked a turn's final response against the output contract.

    One of these is emitted per checked attempt (so a passing first try is one
    event with ok=True). ``payload_text`` is the exact payload span that
    validated — the deterministic extraction result, not the whole message;
    assigning it the whole message's text is an easy and invisible misread of
    the contract, so it is named for what it is.

    ``exhausted`` says this rejection was the LAST one the budget allowed (the
    turn then ends with an ``AgentEndEvent(error=…)``); a rejected attempt
    with retries left is followed by one more model step, inside the same
    turn. Emitted only for sessions that installed a contract: with no
    contract there is no event, and the turn is byte-identical to before this
    event type existed.
    """

    type: Literal["output_validation"] = "output_validation"
    format: str = ""
    attempt: int = 1
    max_attempts: int = 1
    ok: bool = False
    exhausted: bool = False
    error: str = ""
    payload_text: str = ""


class SupplementProgressEvent(AgentEvent[Literal["supplement_progress"]]):
    """One beat of a turn supplement's ("Highlights") life, AFTER the turn's ``agent_end``.

    Contract frozen by lane C0 of ``docs/design/turn-supplements.md`` (§2.7); nothing
    emits it yet (the runner is lane C1). A NEW event family rather than a synthetic tool
    call on purpose: a tool row after the answer would break the UI fold and native
    condensing, risk ``lop exec --json`` consumers reading it as part of the turn, and
    inherit turn-interrupt cancel, which is precisely wrong for a background errand.

    ``anchor`` is the final assistant message id the supplement attaches to, so a late
    event (the next turn already started) still lands on the right answer. ``state`` is
    the image-gen vocabulary plus ``decided`` ("files known, graphics queued", painted as
    ``queued``); ``running``/``cancelling`` are LIVE-ONLY and never journaled (see
    :mod:`local_operator.supplements.contract`). ``files`` rides only ``decided``/``done``
    and ``components`` only ``done``, in the row's own shapes.

    Additive on a tolerant frame (``AgentEvent`` is ``extra="allow"``), the
    ``AgentEndEvent.cut_off`` precedent: no ``PROTOCOL_VERSION`` bump. The runtime sends it
    only to viewers that negotiated ``supplements-v1``.
    """

    type: Literal["supplement_progress"] = "supplement_progress"
    anchor: str
    job: str
    version: int
    state: SupplementState
    #: "deciding" | "generating" | "validating" | "repairing"; "" outside ``running``.
    stage: str = ""
    elapsed_s: float = 0.0
    files: list[dict[str, Any]] = Field(default_factory=list)
    components: list[dict[str, Any]] = Field(default_factory=list)
    #: Like files, stored turn audio is ready at decided; do not wait for graphics.
    sounds: list[dict[str, Any]] = Field(default_factory=list)
    #: How many sounds the row's ``SOUNDS_MAX`` bound (and the panel strip's byte
    #: budget) held back -- the row's own disclosure, ``files_more``'s sound twin.
    #: Zero means "nothing held back" and is OMITTED on the wire like the fields
    #: above, so a beat from a turn inside the bound stays byte-identical.
    sounds_more: int = 0
    #: The row's withheld notice (``SupplementWithheld`` dicts) and its cut, on the
    #: same beats as ``files``: without them a live done beat restated "nothing
    #: withheld" over the durable row and the notice vanished until a reload.
    withheld: list[dict[str, Any]] = Field(default_factory=list)
    withheld_more: int = 0
    model: str = ""
    model_source: str = ""
    attempts: list[str] = Field(default_factory=list)
    detail: list[str] = Field(default_factory=list)
    error: str = ""
    error_type: str = ""

    @model_serializer(mode="wrap")
    def _serialize_optional_diagnostics(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Old event fixtures remain byte-identical when no new facts were observed."""
        value = handler(self)
        for key in (
            "model",
            "model_source",
            "attempts",
            "detail",
            "sounds",
            "sounds_more",
            "withheld",
            "withheld_more",
        ):
            if not value.get(key):
                value.pop(key, None)
        return value


ComputerHudState = Literal["ack", "acting", "thinking", "answering", "delegated", "done", "error"]
ComputerHudMode = Literal["replace", "append", "clear"]
ComputerHudSource = Literal["system1", "system2"]


class ComputerHudDisplayEvent(AgentEvent[Literal["computer_hud_display"]]):
    """Ephemeral live HUD display update emitted by ``ComputerSession``.

    Carried over the normal runtime event relay and Desktop SSE stream with
    ``replay=False`` so reconnecting clients never paint stale HUD chrome.
    Host code stamps ``source``, ``turn_id``, ``generation``, and ``hud_seq``;
    models invoking ``computer_hud`` cannot forge ``system1`` or backtrack
    monotonic sequence numbers.
    """

    type: Literal["computer_hud_display"] = "computer_hud_display"
    text: str = ""
    state: ComputerHudState = "answering"
    step: str | None = None
    speak: bool = False
    mode: ComputerHudMode = "replace"
    turn_id: str = ""
    generation: int = 0
    hud_seq: int = 0
    source: ComputerHudSource = "system2"
    # Only host-issued initial/steer ACKs opt into the live completion fence.
    # Missing/false preserves the legacy generic-end behavior on older peers.
    await_settlement: bool = False


class ComputerTurnSettledEvent(AgentEvent[Literal["computer_turn_settled"]]):
    """Live-only boundary after Computer HUD delivery, not a display update.

    The generic step/run boundaries can precede both tool continuations and
    the final HUD card. Match the latest negotiated ACK, including a steer.
    """

    type: Literal["computer_turn_settled"] = "computer_turn_settled"
    turn_id: str = Field(min_length=1)
    generation: int = Field(gt=0, strict=True)
    outcome: Literal["complete", "stopped"]


class ComputerWorkerEscalationEvent(AgentEvent[Literal["computer_worker_escalation"]]):
    """Ephemeral live event emitted when a ComputerUseWorker calls ``ask_executive``."""

    type: Literal["computer_worker_escalation"] = "computer_worker_escalation"
    escalation_id: str
    worker_id: str
    session_id: str
    generation: int = 0
    question: str = ""
    context_summary: str = ""
    current_app_id: str | None = None


class ComputerWorkerEscalationResolvedEvent(
    AgentEvent[Literal["computer_worker_escalation_resolved"]]
):
    """Ephemeral live event emitted when a pending worker escalation resolves."""

    type: Literal["computer_worker_escalation_resolved"] = "computer_worker_escalation_resolved"
    escalation_id: str
    worker_id: str
    session_id: str
    generation: int = 0
    status: Literal["answered", "cancelled", "expired"] = "answered"


EventHandler = Callable[[AgentEvent], Awaitable[None] | None]


# ---------------------------------------------------------------------------
# Loop configuration — the host extension surface
# ---------------------------------------------------------------------------


DEFAULT_MAX_PARALLEL_TOOLS = 8


class FinalResponseCheck(BaseModel):
    """One verdict from a ``FinalResponseGate`` on a turn's final response.

    ``error`` is bounded and human-readable — it is fed back to the model (as
    a retry instruction), carried on the ``OutputValidationEvent`` and, on
    exhaustion, into the turn's ``AgentEndEvent.error``. ``payload_text`` is
    the EXACT span that validated (the winning candidate, stripped), which is
    what ``lop exec`` prints on stdout so ``--output-format json | jq .``
    works even when the payload arrived inside a fence or prose.
    """

    ok: bool = False
    error: str = ""
    payload_text: str = ""


@runtime_checkable
class FinalResponseGate(Protocol):
    """What the loop requires of an installed final-response gate.

    The concrete implementation is ``output_contract.OutputContract``; the
    protocol lives here so the harness owns the contract the loop reads
    (``LoopConfig.final_response_gate``) without importing the contract
    vocabulary. ``max_attempts`` is 1 + retries and is always >= 1.
    """

    #: 1 + retries: how many final answers one run may spend on the gate.
    max_attempts: int
    #: The format label ("json" | "yaml" | "toml" | "markdown").
    label: str

    def check(self, text: str) -> FinalResponseCheck: ...

    def retry_message(self, *, attempt: int, error: str) -> "AgentMessage": ...

    def exhausted_error(self, *, attempts: int, error: str) -> str: ...


#: Supported pre-execution ``tool_gate`` call shapes: legacy 0-arg request-cap
#: gates (``() -> str | None``) and call-aware gates that inspect the pending
#: tool name and arguments (``(tool_name, args) -> str | None``).
ToolGate = Callable[[], str | None] | Callable[[str, dict[str, Any]], str | None]


def tool_gate_accepts_call_info(gate: ToolGate) -> bool:
    """Return True iff ``gate`` accepts ``(tool_name, args)`` positionally."""
    try:
        params = list(inspect.signature(gate).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = 0
    for param in params:
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= 2


def invoke_tool_gate(
    gate: ToolGate,
    tool_name: str,
    arguments: Any,
    *,
    accepts_call_info: bool | None = None,
) -> str | None:
    """Invoke a legacy 0-arg or call-aware 2-arg ``ToolGate`` cleanly."""
    call_aware = (
        tool_gate_accepts_call_info(gate) if accepts_call_info is None else accepts_call_info
    )
    if call_aware:
        call_gate = cast(Callable[[str, dict[str, Any]], str | None], gate)
        return call_gate(tool_name, arguments if isinstance(arguments, dict) else {})
    simple_gate = cast(Callable[[], str | None], gate)
    return simple_gate()


#: What :attr:`LoopConfig.on_before_yield` reports; None when there is nothing to say.
YieldOutcome = Literal["cut", "waited"] | None


class LoopConfig(BaseModel):
    """Everything the loop needs from its host, injected as callbacks.

    The ``AgentLoopConfig`` configuration record. Only ``convert_to_llm``
    and a model streamer are required; everything else has a neutral default.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    # The model to call (see providers registry). A SNAPSHOT: hosts that can
    # change the model while a run is in flight supply ``get_model`` as well,
    # and this stays the value the run started on.
    model: "ModelSpec"

    # The model to call NOW, re-read immediately before every provider call.
    #
    # A run is not one provider call, it is a chain of them: model, tools,
    # model, tools. ``model`` above is bound once when the host builds this
    # config, so a switch made while a turn is running — the TUI's ``/model``
    # and the picker, which a user reaches precisely BECAUSE the current model
    # is doing badly — could not reach any call in that turn, however many
    # remained. It landed on the session, the status band repainted, and the
    # agent went on calling the old model until the user's next message, which
    # reads as the switch having been ignored.
    #
    # A callback rather than a mutable field because the model lives on the
    # host (``Session._model``) and this config is a per-run value object: the
    # host would otherwise have to hold a reference to the config of whatever
    # run happens to be live and write through it. The loop asks instead, so
    # the session stays the single authority on which model is current.
    #
    # The boundary is deliberately BETWEEN calls, never inside one. An
    # in-flight request keeps the spec it was issued with, so a switch cannot
    # tear down a stream that is already producing tokens or split one response
    # across two models.
    #
    # ``ModelSpec | None`` in the return, and the None is part of the contract
    # rather than defensive slack: it lets a host say "nothing better than the
    # snapshot right now" (still starting, spec briefly unavailable) without
    # having to invent a spec, and the loop treats it exactly like having no
    # resolver at all.
    get_model: Callable[[], "ModelSpec | None"] | None = Field(default=None, exclude=True)

    # The system blocks to send NOW, re-read immediately before every provider
    # call for the supplied model snapshot. A run may contain several
    # model→tools→model steps, and session-scoped
    # instructions such as ``/goal`` live in the volatile tail of these blocks.
    # Keeping only the turn-start snapshot makes a goal changed while a tool is
    # running miss the next model step and wait for another user turn. As with
    # ``get_model``, the in-flight request is never mutated; changes land only at
    # the safe boundary between provider calls. Supplying the model prevents the
    # prompt's model label and the request model from tearing across an async
    # block build. ``None`` keeps the snapshot in
    # ``LoopContext.system_blocks`` for embedders that do not expose live blocks.
    get_system_blocks: Callable[["ModelSpec"], Awaitable[list[str]] | list[str] | None] | None = (
        Field(default=None, exclude=True)
    )

    # Whether the system blocks resolved by ``get_system_blocks`` are frozen
    # for the current prefix epoch (trailing blocks stay byte-stable and live
    # state changes travel as append-only messages). Checked after
    # ``get_system_blocks`` runs so turn 1 reports ``True`` as soon as the
    # epoch freezes; ``None`` defaults to ``False`` for standalone callers.
    get_system_blocks_frozen: Callable[[], bool] | None = Field(default=None, exclude=True)
    # How many leading system blocks are session-agnostic (see
    # ``ChatRequest.system_stable_head_blocks``); read per call next to
    # ``get_system_blocks_frozen``. ``None`` means 0: no head marker.
    get_system_stable_head_blocks: Callable[[], int] | None = Field(default=None, exclude=True)

    # The tools array to send NOW, re-read immediately before every provider
    # call. Supplying this does NOT re-read ``LoopContext.tools`` per call — it
    # supersedes it, and the host is what decides how often the array may move.
    # That is the whole point: the array rides AHEAD of the conversation in the
    # same cache prefix, so on a strict contiguous prefix cache an appended tool
    # reprices every message behind it, measured at 38.77% of sent tokens
    # re-sent on live traffic where the leading region moved mid-turn (32 of 35
    # such pairs were the tools array). A host with live tools wires this to a
    # per-turn latch: one publish per turn, so an enable that lands while the
    # turn is already running reaches the array at the NEXT turn.
    #
    # Tool RESOLUTION is deliberately not routed through here. It keeps reading
    # the live ``LoopContext.tools``, which is what makes a tool enabled
    # mid-turn still executable on the call that a mid-turn enable makes
    # possible: the array is what the model was shown, not what it may run.
    # ``None`` keeps the historical behaviour — the live context array, re-read
    # on every call — for embedders that do not publish tools this way.
    get_tools: Callable[[], Sequence["AgentTool"]] | None = Field(default=None, exclude=True)

    # Required: render transcript messages (incl. custom entries) into the
    # LLM-visible list sent to the provider.
    convert_to_llm: Callable[[list[AgentMessage]], list[Message]] = Field(exclude=True)
    # Model-facing widget discovery is an input capability, not a new user
    # message. The host reads its current grant at each real request boundary.
    # It receives the spec THIS request is built for (like ``get_system_blocks``),
    # because where the hint goes depends on the model: on an Anthropic thinking
    # wire it is a fixed head row bound into every signed thinking block's
    # prefix, elsewhere it follows the live surface. A host re-reading its own
    # current model could disagree with the request after a mid-call ``/model``.
    get_inline_ui_hint: Callable[["ModelSpec"], str | None] | None = Field(
        default=None, exclude=True
    )
    # The conversation's inline-UI replay floor (a message id at or after which
    # native signed thinking may replay). Read per call beside the hint.
    get_native_replay_floor: Callable[[], str | None] | None = Field(default=None, exclude=True)

    # Required in practice: stream one assistant response. Providers implement
    # this; the loop only knows the signature.
    stream_fn: Callable[["ChatRequest", AbortSignal | None], Any] = Field(exclude=True)

    # Host context shaping, applied before every provider call.
    transform_context: (
        Callable[[list[AgentMessage]], Awaitable[list[AgentMessage]] | list[AgentMessage]] | None
    ) = Field(default=None, exclude=True)

    # Redact stored session-credential values out of tool RESULTS before the
    # message enters the transcript. A tool can legally echo a secret it was
    # handed (``cat key.pem`` after a bash `echo $TOKEN > key.pem`), and bash
    # alone redacting left ``read``/``grep``/fetch as open exfiltration paths.
    # One hook here covers every tool at the single choke point where a result
    # becomes a message. ``None`` means no credentials are stored.
    redact_tool_result: Callable[[str], str] | None = Field(default=None, exclude=True)

    #: Mask credentials out of tool-call ARGUMENTS before the retained copy is
    #: journaled and replayed. A SEPARATE hook from ``redact_tool_result`` because
    #: arguments are CODE that the harness executes and the model later reads back:
    #: a heuristic rewrite there is a rewrite of the program (session
    #: 6ccea512c372: a Python keyword masked in a ``bash`` call was copied into new
    #: cells, which died with ``NameError``). This pass runs the session's exact-value
    #: scrub first and then a shape pass with a value-level confidence floor, so only
    #: HIGH-CONFIDENCE credential values are masked; it never registers what it finds.
    #: ``None`` means no argument scrubbing, and the loop then falls back to
    #: ``redact_tool_result`` for backwards compatibility.
    redact_tool_arguments: Callable[[str], str] | None = Field(default=None, exclude=True)

    #: Reads the host's INPUT EPOCH: an opaque token the session replaces each
    #: time a PERSON-authored message enters the conversation, and at no other
    #: time (see ``harness.intent.CURRENT_INPUT_EPOCH``). ``None`` for a host
    #: with nobody to have spoken. A CALLABLE, not a value: the token can change
    #: between two tool calls of one loop run (a steer folded in at a tool
    #: boundary), and a value captured when the run started would hide exactly
    #: that. It returns the token AND the time a person began it as one
    #: ``InputEpoch``, so the pair is taken in a single read and a rotation can
    #: never pair a new token with the previous start time. The loop only
    #: republishes what it returns around ``tool.execute``; nothing in the loop
    #: branches on it.
    input_epoch: Callable[[], InputEpoch] | None = Field(default=None, exclude=True)

    #: Report one tool call's outcome to the host, as
    #: ``(tool_name, origin, fault, duration_ms)``. A CALLBACK rather than a
    #: direct analytics call because this package has no analytics dependency
    #: and must keep none: the harness is the thing being measured, and a
    #: measurement import here would make the loop depend on the ledger.
    #:
    #: ``origin`` is ``"model"`` (the model emitted a tool_use block) or
    #: ``"nested"`` (eval's ``dispatch_tool`` bridge). ``fault`` is ``""`` for a
    #: clean call, else the classification made where the reason is known \u2014 see
    #: ``_FAULT_*`` in ``loop.py``.
    #:
    #: The loop invokes this SYNCHRONOUSLY on the EVENT LOOP inside a live turn,
    #: once per finished tool call, so an implementation must be non-blocking and
    #: must not raise. The loop guards against the raising half — a host that
    #: breaks its contract must still not be able to kill a turn with a bad
    #: analytics hook — but it CANNOT guard against the blocking half: there is
    #: no timeout around the call, so whatever time this hook spends is added
    #: directly to the turn. Measured: a hook that sleeps 0.75 s turns a 0.002 s
    #: turn into a 0.754 s one. The shipped implementation is a single bounded
    #: ``put_nowait`` at ~0.0018 ms/call, which is the budget an implementer
    #: should hold to; anything that touches disk, a lock or a socket belongs on
    #: the far side of a queue, not here.
    capture_prepared_write: Callable[[ToolCall, ToolResult], None] | None = None
    #: Owner-only live file capture/binding. Unlike analytics this is awaited:
    #: metadata freezes adjacent to real producer completion, before arbitrary
    #: hooks or delayed event delivery. Handles never enter Message/wire JSON.
    file_provenance: Callable[[str, Any, Any], Awaitable[None]] | None = None
    #: Durably bind a NESTED (``eval`` -> ``tool('write'|'edit')``) archived
    #: full diff to this session as ``(outer_call_id, call_id, tool_name,
    #: descriptor)``; returns ``True`` only once the binding is written. AWAITED
    #: by the eval bridge before the descriptor reaches the nested end event or
    #: the cell (see ``tools.diff_archive.NESTED_DIFF_BINDING_TYPE``): a nested
    #: call has no tool row of its own, so this host-written journal entry is
    #: what the diff routes prove membership with. ``None`` (a host without a
    #: journal) or ``False`` downgrades the descriptor to ``unavailable``
    #: rather than advertise an archive no route could serve.
    bind_nested_diff: Callable[[str, str, str, dict[str, Any]], Awaitable[bool]] | None = None
    #: The session's divergence observer (``local_operator.divergence.
    #: DivergenceJudge``), or ``None`` for a host that does not wire one.
    #:
    #: Duck-typed rather than annotated with its real class on purpose: this
    #: module is on deliberately light import paths (the evaluation runner
    #: asserts the renderer's import closure stays clean) and the judge carries
    #: a filesystem audit writer, so naming it here would drag both in. The
    #: loop calls exactly one method on it — ``observe_turn(**kwargs)`` — and
    #: treats the return value as opaque.
    #:
    #: The loop invokes it SYNCHRONOUSLY once per finished tool call, inside the
    #: turn, wrapped so it cannot raise into the turn. An implementation must
    #: therefore stay cheap on the common path: the shipped judge extracts
    #: candidate paths with string work only and touches disk once per NOVEL
    #: root, never per call.
    #:
    #: OBSERVATION ONLY. Nothing this observer returns can deny, approve, delay
    #: or re-route a call — a guard that could is a gate, and this one exists to
    #: make a derailed turn *visible*, not to stop it.
    divergence_judge: Any = Field(default=None, exclude=True)
    record_tool_call: Callable[[str, str, str, float], None] | None = Field(
        default=None, exclude=True
    )

    #: Run the operator's forwarded Claude Code / Codex ``PostToolUse`` hooks
    #: for one finished call, as ``(tool_name, args, tool_call_id, result)``,
    #: and return the context notes the hooks produced (empty for none). The
    #: loop appends the notes to the tool result, which is where Claude Code
    #: puts ``additionalContext`` for this event. A callback for the reason
    #: ``record_tool_call`` is one: the harness keeps no config dependency.
    #: Must not raise for a hook's own failure (``hook_forwarding`` swallows
    #: those); the loop still guards it.
    post_tool_hooks: (
        Callable[[str, Mapping[str, Any], str, ToolResult], Awaitable[list[str]]] | None
    ) = Field(default=None, exclude=True)

    # Steering (CONSUMING) interrupts tool batches; peek (non-consuming) is
    # polled between calls. Asides never interrupt.
    get_steering_messages: Callable[[], Awaitable[list[AgentMessage]]] | None = Field(
        default=None, exclude=True
    )
    #: Registers the current model-call stream preemption signal while an LLM
    #: response is streaming (cleared in ``finally``). Used by
    #: ``Session.interrupt_stream_for_steer()`` to abort an obsolete non-tool
    #: stream in <20ms without marking the turn aborted or penalizing failover.
    register_stream_preempt: Callable[[AbortSignal | None], None] | None = Field(
        default=None, exclude=True
    )
    #: Optional turn-scoped pre-output short-circuit signal armed for
    #: ``ComputerSession`` parallel t=0 reflex resolution. Aborting it before
    #: System 2 emits visible output ends the turn cleanly with
    #: ``stop_reason="reflex_resolved"`` and zero provider-failure accounting.
    reflex_preempt: AbortSignal | None = Field(default=None, exclude=True)
    #: Polled once when ``stop_reason == "reflex_resolved"`` so the loop appends
    #: and emits the single System-1 assistant message inside the normal
    #: ``TurnEndEvent`` / ``AgentEndEvent`` lifecycle.
    get_reflex_assistant_message: Callable[[], "AgentMessage | None"] | None = Field(
        default=None, exclude=True
    )
    has_steering_messages: Callable[[], bool] | None = Field(default=None, exclude=True)
    #: Run-scoped opt-in: drain the steering queue ONCE before this run's first
    #: event/request, instead of only from the second inner iteration onward.
    #: Set by a host whose run exists BECAUSE of the queue — a session opening
    #: a turn for an idle-admitted steer — so the run's first call carries the
    #: queued message rather than spending an empty warm-up call and delivering
    #: it on a continuation. A run whose opening drain finds the queue already
    #: emptied retires BEFORE its first event: no ``agent_start``/``agent_end``
    #: pair, no provider call (the session documents the same silent settle for
    #: a dropped turn in ``_drop_pre_aborted_turn``). Off by default, so every
    #: ordinary turn keeps the historical shape where a steer can never appear
    #: in its first request (the loop comment carries the full rationale).
    drain_steering_on_open: bool = False
    #: Asked only when the opening drain came back EMPTY: True means the host
    #: dropped input the context already holds but the model has not answered
    #: (it de-duplicates rather than re-presenting a row), so the run must still
    #: spend its request on the existing context instead of retiring. ``None``
    #: keeps the historical "empty means retire".
    opening_drain_held_input: Callable[[], bool] | None = Field(default=None, exclude=True)
    #: Asks the host whether a boundary-respecting cancel is pending. Consulted
    #: at the post-tool boundary, where every call in the batch has produced a
    #: paired result and the next model request has not yet been spent — so a
    #: supervisor can stop a run WITHOUT cutting a tool that has external side
    #: effects (a push, an MR write) mid-flight. ``None`` leaves the behaviour
    #: exactly as it was: only the abort signal ends a turn early.
    graceful_cancel_requested: Callable[[], bool] | None = Field(default=None, exclude=True)
    #: Whether THIS run's ending on a WORDLESS stop -- a ``stop`` whose message
    #: carried no text and no tool calls -- is a failure the loop must recover
    #: with one bounded re-ask (``MAX_WORDLESS_STOP_RECOVERIES``). The session
    #: computes it from the quiet-end rule, INVERTED
    #: (``Session._silent_end_is_a_failure``): a run whose words someone is
    #: waiting on (a person asked or awaits, a notify wake) must not end in
    #: silence, while every internal arrival -- peer, hub_message, job_result,
    #: session_state, catch-up, a non-notify wake -- may end quietly, and for
    #: those the bare stop stays its legitimate ending. Off by default: a
    #: direct embedder keeps today's ending exactly.
    recover_wordless_stop: bool = False
    #: A truncation that produced VISIBLE text is, by contract, announced and
    #: left there: the reader can ask for the rest. That is right for an
    #: interactive session -- continuing prose the human did not ask for is its
    #: own annoyance. A delegated CHILD's deliverable is often exactly that last
    #: message (a review verdict, a QA report, a handoff), and its only reader is
    #: a parent that can continue it solely by paying for a resume -- the cost
    #: this flag exists to remove. With this on, ONE run-scoped continuation asks
    #: the model to finish the answer in place; when that budget is spent the end
    #: is stamped ``output-limit`` (``aborted=True``) so a cut PURE-PROSE report
    #: is never read as a finished one -- a text+call turn is the call arm's and
    #: keeps its own re-ask (``agent review round 1, M-1``). Off by default: every
    #: direct embedder keeps today's ending exactly.
    continue_truncated_answer: bool = False
    get_aside_messages: Callable[[], Awaitable[list[Aside]]] | None = Field(
        default=None, exclude=True
    )
    get_follow_up_messages: Callable[[], Awaitable[list[AgentMessage]]] | None = Field(
        default=None, exclude=True
    )

    # Gates and hooks.
    before_model_call: Callable[[], Awaitable[bool] | bool] | None = Field(
        default=None, exclude=True
    )
    # Called at the safe boundary after each tool batch lands (before the
    # next model call). May return a replacement ``context.messages`` list —
    # the loop swaps it in and prunes its own run accumulator to the
    # replacement's survivors, so a host that compacts mid-run (automatic
    # mid-turn compaction) never double-persists summarized history. The
    # replacement must keep surviving messages' ids stable: the accumulator
    # filter matches by id.
    on_turn_end: (
        Callable[
            [list[AgentMessage]],
            Awaitable[list[AgentMessage] | None] | list[AgentMessage] | None,
        ]
        | None
    ) = Field(default=None, exclude=True)
    #: Optional synchronous post-tool-batch hook polled when the loop will
    #: continue to another model call (e.g. an active ``ScopedRequestBudget``
    #: issuing a one-shot wrap-up notice right before the final tool-executing
    #: request). Returned text is appended as a ``RENDERED_INJECTION_KEY`` user
    #: message with zero prompt-cache prefix wipe.
    consume_budget_wrapup_notice: Callable[[], str | None] | None = Field(
        default=None, exclude=True
    )
    #: Validates the turn's terminal assistant text and drives bounded retries.
    #: Implements the ``FinalResponseGate`` protocol above (typing-only — the
    #: field is ``Any`` because pydantic cannot validate a Protocol; do not
    #: "fix" this). ``None`` (the default) leaves every turn byte-identical to
    #: today's behaviour: no check, no event, no retry.
    final_response_gate: Any = Field(default=None, exclude=True)
    #: Runs when the turn would end, before the last injections are collected.
    #: ``"cut"`` says a graceful stop arrived while the turn still owed work: it
    #: then ends as aborted, so the host's cut-off handling applies. Without that, a
    #: runtime leaving a removed install saw a finished turn and left its successor
    #: nothing (PR #5654 round 3, M5). ``"waited"`` says the turn sat idle here until
    #: something arrived, so that re-entry is not a runaway (see the limits below).
    on_before_yield: Callable[[], Awaitable[YieldOutcome] | YieldOutcome] | None = Field(
        default=None, exclude=True
    )
    #: Optional terminal assistant-message producer polled at the yield boundary
    #: right after late follow-ups/continuations settle and BEFORE
    #: ``final_response_gate`` / ``AgentEndEvent``. Used by the Independent
    #: Finisher to emit one factual synthetic update (``usage=None``, zero
    #: extra warm-parent LLM turns) when post-turn QA fixed or flagged work.
    get_terminal_assistant_message: (
        Callable[[], Awaitable[AgentMessage | None] | AgentMessage | None] | None
    ) = Field(default=None, exclude=True)

    # Fallback routing for unknown tool names (e.g. deferred MCP tools).
    resolve_fallback_tool: Callable[[str], AgentTool | None] | None = Field(
        default=None, exclude=True
    )

    # Urgency counterpart to ``has_steering_messages``: a peek that returns
    # True only when queued steering may cancel a RUNNING tool. The plain
    # peek feeds the immediate-interrupt poll, and courtesy injections (a
    # scheduled wake riding the busy path) share the steering queue with user
    # steers — without this split a wake's timer landing mid-`bash` would
    # kill the tool, exactly the interruption wakes exist not to cause. User
    # steers stay immediate; the session wires this to "a non-wake message is
    # queued". SUBSET, not superset: plain ≥ urgent always holds, so wiring
    # them the other way round would make every courtesy wake an interrupt.
    # ``None`` falls back to the plain peek so existing hosts keep immediate
    # semantics for everything they queue.
    has_urgent_steering_messages: Callable[[], bool] | None = Field(default=None, exclude=True)

    # A fork was requested and is waiting for a safe boundary to clone the
    # transcript at. Polled ALONGSIDE the steering peek (see
    # ``AgentLoop._peek_interrupt``) rather than through a second poll loop,
    # which would double the wakeups on every interruptible tool for no benefit.
    #
    # Deliberately NOT a steering message, which is the shape it superficially
    # resembles: a steer becomes a user turn in THIS session's context and
    # changes what this session is doing, whereas a fork must leave the parent's
    # conversation untouched — the entire point of forking is to try a direction
    # without leaving the one that got you here.
    #
    # The asymmetry that follows from that, and the subtlest rule in the
    # feature: a pending fork may CANCEL an ``interruptible=True`` tool (those
    # are re-runnable by construction, which is what the flag means), so the
    # boundary arrives in ~250 ms instead of after a ten-minute ``wait``. But it
    # must NEVER cause the remaining calls in a batch to be SKIPPED. Steering
    # skips them because the user redirected the work; a fork has redirected
    # nothing, and skipping would silently damage the parent's turn. The
    # batch-skip test in ``_execute_tool_calls`` therefore stays gated on
    # steering alone.
    has_pending_fork: Callable[[], bool] | None = Field(default=None, exclude=True)

    # The host's last reported input count, used as a coarse cache-TTL seed
    # across runs and resume. It excludes all subsequently appended content.
    # SessionStreamFn reconciles admission against its conversation-owned
    # counted boundary; this scalar alone cannot authorize an input budget.
    get_context_tokens_hint: Callable[[], int | None] | None = Field(default=None, exclude=True)

    # The pre-execution guardrail's forked judge (``local_operator.guardrails``):
    # ``(system, user) -> answer`` as ONE context-free model call, no tools and
    # no conversation. Added after the 2026-11-04 state-root deletion: calls the
    # classifier ranks dangerous-but-plausible are reviewed here before they
    # run. ``None`` (a host without wiring) means every such call is BLOCKED —
    # fail closed; CRITICAL calls are refused without consulting it at all.
    guard_judge: Callable[[str, str], Awaitable[str]] | None = Field(default=None, exclude=True)
    #: The dangerous-delete judge as a FORK of the session's stable prefix
    #: (``Session._guard_judge_forked``): it sees the history it judges and
    #: reuses the prompt cache. ``None`` -> the context-free ``guard_judge``.
    #: Its ALLOW is only a claim; ``guardrails/check.py`` verifies the cited
    #: evidence, so injected text in the prefix cannot pass a delete by itself.
    guard_judge_forked: Callable[[str, str], Awaitable[str]] | None = Field(
        default=None, exclude=True
    )
    #: Pre-execution System 1 guardrail reviewer (Jev 1.16 decision model).
    #: Runs first on flagged guardrail calls; falls back to ``guard_judge``
    #: when unavailable or returning no verdict.
    guard_system1: Any | None = Field(default=None, exclude=True)
    # Which guardrail LOOSENINGS (``guardrails.check.LOOSENING_KEYS``) an
    # operator — not the model — authorised in this process (``harness.approval.
    # loosening_is_authorised``). Read per call; ``None`` means none. A bare
    # bool is accepted as the critical-override-only spelling.
    guard_override_authorised: Callable[[], "frozenset[str] | bool"] | None = Field(
        default=None, exclude=True
    )
    #: Host-code-only flag passed to ``guardrails.check.CallContext`` for
    #: isolated disposable sandboxes with no interactive ``ask`` channel.
    #: Skips only the interactive ``review``-tier delete judge after CRITICAL,
    #: credential, policy, and cleanup-hold checks pass; never config-driven.
    guard_ephemeral_sandbox_deletes: bool = Field(default=False, exclude=True)

    interrupt_mode: Literal["immediate", "wait"] = "wait"
    # Epoch-ms deadline for the whole run, if any.
    deadline: float | None = None

    # Guardrails.
    # Both limits count CONSECUTIVE re-entries of one producer with no executed
    # tool call in between (``loop.is_executed_work``), never a run's lifetime
    # total: nobody limited a run that keeps working, however long it lasts. A
    # re-entry that ended an idle wait (``on_before_yield``) starts them again too.
    # Steering + asides: parent/peer-driven re-entries at the outer-loop yield
    # boundary. Each is a NEW instruction rather than a retry, so the budget is
    # generous, but it stays BOUNDED — a producer that speaks faster than the
    # child consumes is the runaway this exists for.
    max_paused_turn_continuations: int = 8
    # Follow-ups (the todo reminder): self-limiting already, because the
    # producer latches on a byte-identical list (``Session._todo_continuation``
    # returns ``[]`` while the list does not move). This budget is a backstop
    # against a model that keeps the latch open with trivial edits (so a ``todo``
    # call does not count as work), not the main bound. It is therefore
    # deliberately the larger one — and it is SEPARATE from the
    # steering/aside budget so a chatty parent cannot spend a child's todo
    # allowance (the defect the split exists to fix).
    max_follow_up_continuations: int = 64
    # Bound live tool work even when the model emits a very wide batch.
    max_parallel_tools: int = Field(default=DEFAULT_MAX_PARALLEL_TOOLS, ge=1)
    # Optional synchronous pre-execution gate (e.g. an active ScopedRequestBudget
    # reserving the final request for a concise handoff, or a call-aware Finisher
    # late-mutation gate). Accepts either 0-arg ``() -> str | None`` or 2-arg
    # ``(tool_name, args) -> str | None``; returning a string refuses the call
    # before approvals, guardrails, provenance, and tool execution.
    tool_gate: ToolGate | None = Field(default=None, exclude=True)
    #: Tool names exempted from :attr:`tool_gate` (e.g. Critic v5's terminal
    #: ``submit_verdict`` host tool, which must never be refused on the final
    #: answer turn even when request budget caps are reached).
    ungated_tools: frozenset[str] = Field(default_factory=frozenset, exclude=True)
    #: Optional loop-termination predicate checked right after a tool batch
    #: executes and its results are appended (before the next LLM request).
    #: Returning True ends the run cleanly (``aborted=False``, normal
    #: ``AgentEndEvent``) with zero extra post-verdict LLM request.
    stop_when: Callable[[], bool] | None = Field(default=None, exclude=True)
    #: Enable high-step strategic checkpoint nudges (``AUTONOMOUS_CHECKPOINT_STEPS``)
    #: for long autonomous turns without a human in the loop. Off by default so
    #: interactive TUI/Desktop turns and direct loop embedders are unaffected.
    autonomous_checkpoints: bool = False
    #: Optional explicit wall-clock budget (seconds), live remaining-wall
    #: callback, and persisted-deliverable probe for wall-capped autonomous
    #: sessions. All stay ``None`` on interactive uncapped sessions (#5622) so
    #: 50%/80% wall checkpoints are strictly a no-op.
    wall_budget_s: float | None = Field(default=None, exclude=True)
    remaining_wall_s_provider: Callable[[], float | None] | None = Field(default=None, exclude=True)
    has_persisted_deliverable: Callable[[], bool] | None = Field(default=None, exclude=True)


# ---------------------------------------------------------------------------
# Provider wire contract
# ---------------------------------------------------------------------------


#: Sentinel for the optional ``effort_choice`` argument on ``set_model``.
#:
#: THREE STATES, and the middle one is the reason this exists:
#: * a level string — the caller DECIDED on that reasoning level;
#: * ``None`` — the caller DECIDED to WITHDRAW it (``/effort auto``);
#: * this sentinel — the call made no reasoning-level decision at all (a model
#:   switch, a rehome, an adoption, a sampling override), so the conversation's
#:   held choice must be left exactly as it was.
#:
#: Inferring the choice from the spec's level instead cannot separate a chosen
#: level from one a failover CLAMP produced, nor see a withdrawal that did not
#: move the level at all — both were real defects in review round 1 (M1/M3).
#: Lives here, beside :class:`ModelSpec`, because every ``set_model``
#: implementation and its Protocol need the same object and this module is the
#: leaf they already share.
EFFORT_CHOICE_UNSET = object()


class ModelSpec(BaseModel):
    """A provider/model pair plus the knobs wire clients need."""

    # Persisted connection-scoped listing facts; dispatch performs no IAM lookup.
    bedrock_metadata: dict[str, Any] | None = None

    provider: str  # registry id: openai, anthropic, kimi, xai, ollama, ...
    model_id: str
    # A login-sensitive default can only be finalized once the request selects
    # its credential. Never infer this from the ID: users can name either ID.
    auth_route_default: bool = Field(default=False, exclude=True)
    context_window: int = 128_000
    # A conservative unknown route is still freshly resolved; absence of
    # positive provider limits must not let a legacy checkpoint override it.
    context_metadata_resolved: bool = False
    # context_window remains the active budget; these retain provider provenance.
    default_context_window: int | None = None
    max_context_window: int | None = None
    max_output_tokens: int = 8_192
    supports_tools: bool = True
    supports_images: bool = True
    # Whether ``supports_images`` above was STATED by a source (a shipped row,
    # a listing's modalities, a caller building the spec by hand) or merely
    # DEFAULTED because nothing described the model. The two must stay apart:
    # sending an undescribed model images is right (a text-only endpoint
    # refuses, and the session's refusal degrade strips them from then on),
    # but a decision that cannot be undone by that degrade must not bet on a
    # default. Snapcompact is the one that matters: it archives history AS
    # image frames, so an undescribed text-only model that compacted that way
    # lost the archived middle of its conversation for good (PR #3071 QA Q2).
    # Readers that need a positive answer gate on ``supports_images and
    # supports_images_stated``. Default ``True`` so a spec written out by hand
    # (tests, a bare ``ModelSpec(provider, model_id)``) keeps its meaning;
    # only ``configure.build_model_spec`` knows when the value was a default.
    supports_images_stated: bool = True
    # Whether the model takes AUDIO input on its wire (a recorded block, not a
    # transcription call). DEFAULT FALSE ON PURPOSE, and the asymmetry with
    # ``supports_images`` above is the whole argument: a wrong ``True`` sends a
    # recording to a model that refuses it MID-TURN — a paid request whose only
    # outcomes are a provider error or a silently useless attachment — while a
    # wrong ``False`` degrades to the STT cascade, which is a working path in
    # the safe direction (transcribe first, send text). Stated values come from
    # the discovery chain (listing modalities → ``ModelInfo`` → here); silence
    # stays ``False``.
    supports_audio_input: bool = False
    supports_prompt_cache: bool = False
    # Public OpenAI Responses routing is a model capability, not a provider-wire
    # guess: compatibility providers may serve the same model id while exposing
    # only chat/completions.
    supports_responses_api: bool = False
    # DeepSeek's THINKING MODE refuses requests that do not carry the
    # conversation's reasoning back. The provider answers HTTP 400 "The
    # `reasoning_content` in the thinking mode must be passed back to the API",
    # the operator's sessions record it as
    # ``[session incident (deepseek/deepseek-flash)]``, and it kills a turn
    # hundreds of messages deep.
    #
    # What is MEASURED, live against ``api.deepseek.com/v1`` (2026-09-12,
    # ``deepseek-flash``, thinking on): the request rebuilt from the transcript
    # at the point of failure (491 messages, 230 assistant turns, 66 of them
    # with no ``reasoning_content``) is REFUSED, and the same body with a
    # non-blank ``reasoning_content`` on every assistant turn is ACCEPTED --
    # repeatedly, for both that session and a minimal synthetic tool loop. A
    # body whose assistant turns all carry a blank value is accepted on one
    # shape where the same body with the keys absent is refused, which is what
    # moved the harness to send a real sentence rather than a blank -- but that
    # single shape is NOT evidence about the rule in general (the accepted
    # key-less bodies in the counter-shapes below are why), and this field does
    # not conclude one.
    #
    # The exact server-side rule is NOT fully characterised, and this field does
    # not claim to encode it. Requests that omit the echo are accepted in other
    # shapes -- adding a trailing user turn to the failing body answered 200,
    # and tool-call ids copied from a reply the endpoint itself generated
    # answered 200 where the same ids with one character changed answered 400 --
    # which reads like server-side state (leniency for its own ids, or a prefix
    # effect) rather than a syntactic property of the body. Filling every blank
    # assistant turn is therefore a SUPERSET of what the failing shapes need: it
    # is measured-safe on the shapes that are refused, and on the shapes that
    # are accepted it changes nothing but those turns.
    #
    # The turns with nothing to carry back are ordinary, which is what makes the
    # harness unable to satisfy the demand out of its own history: the model
    # produced no reasoning at all (no ``usage.reasoning_tokens``) on ~29% of the
    # assistant turns in the session that reported this (``9daa47ece7ad``, 66 of
    # 230 turns in the request built at the point of failure), and a turn whose
    # native payload was dropped -- by an edit, a truncation/abort, or a model,
    # endpoint or credential-scope change (see ``providers.replay``) -- has none
    # either. So the fix is compliance at the wire layer rather than better
    # capture.
    #
    # Derived from the model id at ``ModelSpec`` construction (see
    # ``_derive_deepseek_thinking_contract``) and, on the builder's path, in
    # ``build_model_spec`` — whichever runs, the SAME rule in
    # ``model.configure.reasoning_echo_required`` answers, so no wire client has
    # to recognise a model name. It is set for the DeepSeek-hosted thinking-mode
    # family -- which is a property of the WEIGHTS, so it is set on every route
    # that can serve them, the aggregator routes included -- and it stays off for
    # the legacy ``deepseek-chat`` / ``deepseek-reasoner`` rows.
    #
    # **``None`` is "no caller stated a value", not a third state on the wire.**
    # The default is tri-state for one measured reason: a STATED ``False`` has to
    # survive a round trip, and a plain ``bool`` default cannot distinguish "this
    # spec says no echo" from "nobody filled the field" the moment a persister
    # dumps with ``exclude_defaults=True`` -- the ``False`` IS the default, so it
    # is dropped, and re-validating what is left derives the echo back on for a
    # route whose caller deliberately said otherwise. With ``None`` as the
    # default, ``False`` is no longer equal to it and survives the dump (pinned by
    # ``test_a_defaults_excluding_dump_survives_a_stated_false``).
    #
    # No VALIDATED spec carries ``None``: the construction hook resolves it to the
    # rule's answer, so every reader may treat this as a bool. Only a value that
    # bypassed the hook (``model_construct``, a ``model_copy`` that writes
    # ``None`` itself) can read as ``None``, which is the same falsy answer an
    # unstated spec would get.
    #
    # It is NOT route-keyed, and an earlier revision's decision to key it on
    # the direct ``deepseek`` hosting was wrong on its own evidence. That
    # revision excluded OpenRouter's route to the same weights on the strength
    # of ONE 200: measured there, the SAME body the direct route answers 200 to
    # on one attempt answers 400 to on another, so a 200 is not a property of
    # the route -- and re-measured 2026-09-13, the provider that served that
    # 200 was ``Together``, one of THIRTEEN endpoints OpenRouter lists for
    # ``deepseek/deepseek-v4.1-flash``. DeepSeek's own endpoint is on that list
    # (with the others: DeepInfra, Fireworks, Morph, Together, SiliconFlow,
    # Modal, Wafer, Parasail, GMICloud, Io Net, Novita, Venice), the default
    # routing load-balances across them, and only the vendor's own runs this
    # validator -- so a conversation can be served by a lenient host on one turn
    # and refused on the next, with nothing in the request to tell them apart.
    # A capability the app can neither predict nor verify per request must fall
    # the safe way: the echo is one short sentence per assistant turn, measured
    # accepted on that route as well, where being wrong the other way kills a
    # turn hundreds of messages deep.
    requires_reasoning_echo: bool | None = None
    base_url: str | None = None  # override for OpenAI-compatible endpoints
    # ``None`` means OMIT: send no key at all and let the vendor's own default
    # apply. That is now the common case rather than an exotic one — most
    # current families either reject the pair, ignore it, or document a default
    # this app has no business overriding (see ``_SAMPLING_POLICY``). Optional
    # rather than a magic float because there is no in-band float that means
    # "unset", and the wire clients must distinguish "send 0.0" from "send
    # nothing". Derived in ``build_model_spec`` so no wire client needs
    # model-name knowledge.
    temperature: float | None = None
    top_p: float | None = None
    reasoning: bool = False
    # Explicit provider reasoning level. Fallback routes may change providers,
    # so the effort rides on the resolved spec rather than global session state.
    reasoning_effort: str | None = None
    # Whether the model accepts ``temperature``/``top_p`` at all. Some families
    # (Anthropic's Claude 5 generation, OpenAI's reasoning models) reject the
    # parameters outright with HTTP 400, so the defaults above are unsendable
    # and the wire clients must omit the keys rather than send a value.
    # Derived once in ``build_model_spec`` so the wire clients stay free of
    # model-name knowledge; see the note there for why it keys on the model
    # rather than the provider.
    supports_sampling_params: bool = True
    # The reasoning-effort ladder this model accepts, ASCENDING, and the level
    # it is currently set to. Same division of labour as the flag above: derived
    # once in ``build_model_spec`` from ``model.effort`` so no wire client and no
    # widget has to recognise a model name, and the KEY IS OMITTED rather than
    # sent with a null when the model exposes no knob — a provider that rejects
    # the key rejects it just as hard with an empty value.
    #
    # Two fields rather than one because the pair answers two different
    # questions asked by different callers: the wire clients need "what do I
    # send", the status band and ``/effort`` need "what else could this be set
    # to". An empty ``reasoning_efforts`` is the non-reasoning model, and it is
    # what makes ``/effort`` able to say so instead of accepting a level the
    # request would silently drop.
    reasoning_efforts: tuple[str, ...] = ()
    reasoning_effort: str | None = None
    # A role-local default is not a portable session preference: another
    # model in the retry chain must not pick up the suggestion's depth.
    reasoning_effort_model_only: bool = Field(default=False, exclude=True)
    # The level this model runs at when nothing is chosen — what ``/effort auto``
    # RESTORES, as distinct from ``reasoning_effort`` above, which is what is
    # selected right now. Carried on the spec rather than re-derived by the
    # reader because the source that won is not knowable from the model name:
    # ``build_model_spec`` prefers a provider listing's ``default_effort`` over
    # the hand-transcribed table, so a TUI asking the table directly would
    # answer ``None`` for a listing-derived model and report "the provider's
    # default (nothing sent)" while the band went on showing ``medium``. Setting
    # it once, beside the ladder it belongs to, is also what keeps model-name
    # knowledge out of the widgets — the division ``model.effort`` claims in its
    # own docstring and which those two sites were quietly breaking.
    reasoning_default_effort: str | None = None
    # Provider REASONING-BOUNDARY MARKERS this model's chat template emits at
    # the HEAD of the content channel, in the order they may appear. An EMPTY
    # tuple -- the default, and what every unlisted model gets -- means the
    # harness strips nothing from a reply, which is the ordinary case.
    #
    # **What this is.** MiniMax M3 through OpenRouter splits one model turn
    # across two wire channels: the reasoning text arrives as
    # ``reasoning_content`` and the answer as ``content``. The template's
    # closing boundary token (``</mm:think>``) is emitted at the JOINT -- the
    # opening half stays on the reasoning channel and only the closing half
    # leaks into ``content``. So the reply the harness assembles is not prose
    # and not model output at all: it is a template artifact welded to the
    # front of a byte-perfect action batch. Measured over the sealed MiniMax
    # campaign (329 rejection artifacts, 40 of which publish their reply text;
    # counted 2026-09-12): 17 replies carried the token, all 17 at offset 0, all
    # 17 CLOSING tags, zero opening tags -- an authorship signature no model
    # prose can produce.
    #
    # **Why it is declared here rather than stripped at the call site.** The
    # frontier this file already draws: no wire client, widget or runner
    # recognises a model name, so a template token must be derived once, in
    # ``build_model_spec``, and READ by the code that needs it. A hardcoded
    # ``</mm:think>`` in the reply assembler would be a model-name check wearing
    # a string literal, and it would silently mangle the first model whose
    # prose legitimately starts with that text.
    #
    # **Why only the HEAD and only an exact token.** The strip is the one place
    # in the reply path that can rewrite what the model sent, so its licence is
    # kept as narrow as the evidence: a declared token at the very start of the
    # assembled reply, removed whole. Nothing is searched for, nothing is
    # removed from the middle, and a token inside a string value or behind a
    # character of prose is left alone and judged as the bytes it is. A reply
    # behind an UNdeclared token is no longer lost either, and that is the
    # decoder's doing rather than this table's: ``_decode_leading_json`` reads a
    # decision behind leading junk when it is the reply's only decision
    # (``public_reply._locate_leading_object``), so what the declaration still
    # decides is whether the token is REMOVED from the reply the context carries
    # -- the byte-precise half of the job -- not whether the turn survives.
    reasoning_boundary_markers: tuple[str, ...] = ()
    # Whether this ROUTE can serve this model at the provider's fast tier, and
    # whether the user has asked it to. Same division of labour as the effort
    # pair above, and for the same reason: the wire clients need "do I send the
    # key", while ``/fast`` and the status band need "is this dial even
    # available here" so the command can say so instead of accepting a toggle
    # the request would silently drop.
    #
    # Derived once in ``build_model_spec`` from ``model.speed`` — which is keyed
    # on the PROVIDER AND MODEL together, unlike the effort table's model-only
    # key, because the dialect belongs to the route: the same Claude model takes
    # ``speed: "fast"`` direct and ``service_tier: "priority"`` through an
    # aggregator. Keeping the derivation there is what leaves the wire clients
    # and every widget free of model-name knowledge.
    #
    # Fast mode is a SPEED dial, not a depth dial: it buys the same answer
    # sooner at a premium price, where ``reasoning_effort`` changes how hard the
    # model thinks. The two are set and reported independently.
    supports_fast_mode: bool = False
    fast_mode: bool = False
    # The model's HUMAN name as metadata resolution found it — "Claude Opus 5"
    # for ``anthropic/claude-opus-5``, "MoonshotAI: Kimi K2" for an OpenRouter
    # id no registry row covers. Carried on the spec rather than looked up by
    # the reader because ``build_model_spec`` already holds the resolved
    # ``ModelInfo`` and then threw the name away, which left the status band
    # with nothing to print but the selector and left an aggregator model — the
    # case with no curated name at all — permanently unnamable without a disk
    # read inside a repaint.
    #
    # A RAW name, not a display decision: ``model/naming.py`` owns whether it is
    # safe to show and how it narrows. Empty means resolution had none, which is
    # different from "no name exists" and is why the readers fall back rather
    # than treat this as authoritative.
    display_name: str = ""

    @model_validator(mode="before")
    @classmethod
    def _derive_deepseek_thinking_contract(cls, data: Any) -> Any:
        """Derive the DeepSeek thinking-mode ECHO from the model id itself.

        ``build_model_spec`` derived ``requires_reasoning_echo`` as a local, so a
        ``ModelSpec`` built any other way took the field default -- echo off, which
        is the HTTP 400 this capability exists to prevent ("The
        `reasoning_content` in the thinking mode must be passed back to the
        API"). Measured in the field: 76 sessions carry that refusal wording, and
        the incidents continue past the release that shipped the derivation. A
        spec built by any path OTHER than the builder is what this hook removes.

        Deriving it here rather than asking every construction site to remember is
        the point: a capability that has to be REMEMBERED at each site is one that
        will be dropped at the next one, and the failure is silent until a user's
        turn dies hundreds of messages deep. The rule itself is IMPORTED from
        ``model.configure.reasoning_echo_required`` and never restated -- two
        copies of a family regex drift, and then the builder and a directly-built
        spec disagree about the same model, which is the defect this method
        removes rather than moves.

        **Only the echo.** The effort LADDER is deliberately NOT derived here,
        and that was a review finding rather than a preference: the ladder is not
        only a wire input, it is what decides whether the status band paints an
        effort segment at all (``tui/widgets/status_line.py``), and the cold
        viewer and the desktop draft preview render specs built by this path -- so
        filling it here moved a rendered surface (a new ``auto`` segment) for a
        backend resilience fix. It also left the ladder with two owners, since
        ``build_model_spec`` resolves it from the provider's own LISTING first and
        no construction hook can see a listing. The ladder therefore keeps its one
        owner, ``build_model_spec``, and no behaviour here depends on it: the
        harness-side recovery in ``harness/loop.py`` re-sends with the echo filled
        and needs no rung -- verified live on the worst case, capability off AND
        ladder empty.

        **Runs only for a spec being BUILT from a model id**, which is what makes
        it "cannot be dropped by omission" rather than "cannot be stated at all":

        * a mapping (``ModelSpec(provider=..., model_id=...)``,
          ``model_validate({...})``, the wire) is filled in only when it does not
          carry a value, so a caller that never heard of the capability -- or a
          spec rebuilt from a record written before it existed -- still lands on
          the right answer;
        * a value the caller DID state is left alone, because that is a statement
          rather than an omission. ``None`` means "unstated" (see the field's own
          docstring for why the default is tri-state), so both an absent key and
          an explicit ``None`` get the rule's answer;
        * an existing spec INSTANCE is not rewritten at all. Pydantic re-runs an
          ``after``-mode validator against a nested instance in place, which is
          why this is a ``before``-mode one: the instrument that reproduces the
          pre-fix body (``scripts/deepseek_reasoning_echo_probe.py``) and the
          loop's own regression tests state "this spec does not carry the echo",
          and a construction hook that overwrote them would delete the
          measurement rather than fix the bug. A spec only ever becomes an
          instance by passing through this hook first, so nothing is lost by
          trusting it.

        Scoped so nothing else moves. ``reasoning_echo_required`` is False for
        every family but the DeepSeek thinking one (the legacy ``deepseek-chat`` /
        ``deepseek-reasoner`` rows and a local user-operated server included), and
        it answers only for a spec that stated nothing -- so no route, and no
        caller with an opinion, can have behaviour changed here.
        """
        if not isinstance(data, Mapping):
            return data
        if data.get("requires_reasoning_echo") is not None:
            return data
        provider = data.get("provider")
        model_id = data.get("model_id")
        if not isinstance(provider, str) or not isinstance(model_id, str):
            # An incomplete or non-string pair is the caller's problem to
            # report, and duplicating pydantic's error here would only make the
            # message worse.
            return data
        # Function-local: ``model.configure`` imports this module at module
        # scope, so a top-level import here would be a cycle.
        from local_operator.model.configure import reasoning_echo_required

        # Resolve the tri-state unconditionally, so no validated spec carries
        # ``None`` and every reader may treat the field as a bool.
        return {
            **data,
            "requires_reasoning_echo": reasoning_echo_required(provider, model_id),
        }


#: The most tokens ONE model call may generate, reasoning included.
#:
#: ``ModelSpec.max_output_tokens`` is the ceiling a PROVIDER publishes, which is
#: a model capability and not the budget of a single turn: an aggregator states
#: "this model can emit 943,718 tokens" for a 1M-window model -- 90% of that
#: window -- and a request that named no ask of its own carried that capability
#: verbatim, so every call asked for it. Measured on the OSWorld arm, ONE
#: decision returned ``output_tokens=97189`` with ``reasoning_tokens=95098`` and
#: ``stop=stop``, 35 of 410 calls exceeded 16K, and the mean call took ~52 s. The
#: TUI shared the defect -- same request contract, same capability-shaped ask --
#: which is why the bound belongs in the contract rather than at the two call
#: sites that happened to be measured.
#:
#: The NUMBER is chosen so that a normal turn cannot become more truncatable than
#: it was before the bound existed, and the operator's own ledger
#: (``~/.local-operator/analytics.db``, 876,719 recorded calls) is what says
#: where that line is: 430 calls ever emitted more than 16,384 output tokens, and
#: 300 of those are ordinary calls in 127 ordinary sessions (91 conversations,
#: rolling each session up to its root the way the rollup does) -- which is why a
#: benchmark-sized ceiling was the wrong number for every other interface; 2
#: ordinary calls exceeded 65,536, both ``anthropic/claude-opus-5`` at exactly its
#: own 128,000 published ceiling, i.e. already truncated by the provider; NONE
#: exceeded 131,072. So 131,072 is the smallest round ceiling no ordinary turn
#: has ever crossed, while the capability-shaped asks that ARE the defect are cut
#: 4-8x (943,718 -> 131,072 on muse-spark, 1,041,903 -> 131,072 on gpt-4.1,
#: 524,288 -> 131,072 on kimi-k3).
#:
#: This is a POLICY, not a wire limit, and not a benchmark rule: the OSWorld arm
#: declares its own, much smaller, ceiling at its decision call
#: (``evaluation/runner/provider_client.py``), because 16,384 is the reference
#: agent's cap and a statement about THAT arm's requests. The wire clamp in
#: ``providers.clients._effective_max_tokens`` is untouched by all of this: it
#: still lowers the ask to whatever the window can actually fund, and it still
#: refuses a prompt that leaves no room for a usable reply.
#:
#: Lowering it is a deliberate act, not a default: name a
#: ``ChatRequest.max_tokens`` (a host bounding a model or a workflow that does
#: not need a long answer) or pass ``ceiling`` to :func:`turn_output_budget`.
DEFAULT_TURN_OUTPUT_TOKENS = 131_072


def turn_output_budget(model: "ModelSpec", ceiling: int | None = None) -> int:
    """The ``max_tokens`` a request carries when its caller names none.

    ONE number, decided in ONE place -- with one exception, stated here rather
    than left implicit: for a request that names nothing of its own,
    ``providers.clients._effective_max_tokens`` prefers a provider's OWN
    published default where it documents one (DeepSeek's effort ladder of
    8K/64K/64K/128K) over this ceiling. That is a provider-native ASK and not a
    second policy: it only ever lowers the ask, it applies only to the request
    that named nothing, and an ask the caller named is untouched by both.

    Model-aware only in the NARROWING direction. A model that publishes a
    smaller ceiling (MiniMax M3's 8K) keeps it, because that is a real provider
    limit; a model that publishes a LARGER one is NOT raised back to it, because
    raising the ask to an advertised capability is what let a single DeepSeek
    decision run to 97,189 output tokens (95,098 of them reasoning). A spec that
    publishes no cap at all (``0`` is "no data", not "unlimited") gets the
    policy ceiling: a turn with no bound is the defect this exists to remove.

    ``ceiling`` is the override -- ``None`` or a non-positive value means
    :data:`DEFAULT_TURN_OUTPUT_TOKENS`. It is the hook a configuration key would
    feed, but see AGENTS.md ("Adding a configuration key") before wiring one:
    a key that only exists in the code that reads it is invisible to /settings.

    WHERE THE ``0`` COMES FROM, because the narrowing rule above is only as good
    as the specs feeding it. ``model.configure.build_model_spec`` used to seed a
    route it could not resolve with ``UNKNOWN_MAX_OUTPUT`` (8192) -- a NUMBER, in
    a field whose whole contract is "the ceiling the PROVIDER publishes". A
    no-data route therefore arrived here looking exactly like a model that really
    states an 8k cap, and this function's ``advertised > 0`` arm clamped every
    aggregator ROUTER route (``radient/auto``, ``radient-key/auto``,
    ``openrouter/auto``) to 8192: the registry's ``max_tokens = -1`` ("the
    SELECTED model's cap is unknown") was erased at spec-build time. A
    reasoning-heavy turn then spent all 8192 on thinking, emitted nothing, and
    returned ``stop_reason='length'`` -- 138 of the fleet's silent stops measured
    ``output_tokens == reasoning_tokens == 8192``. The builder now carries ``0``
    ("no data"), which is the value this function already routes to the ceiling,
    so the 131072 policy applies to the router routes as it does to any other
    route that publishes no cap. Nothing here changed to make that work: the
    ``advertised > 0`` test was always correct, and the defect was one layer down.
    """
    limit = DEFAULT_TURN_OUTPUT_TOKENS if ceiling is None or ceiling <= 0 else int(ceiling)
    advertised = int(getattr(model, "max_output_tokens", 0) or 0)
    return min(limit, advertised) if advertised > 0 else limit


class ConsumerCut:
    """A consumer's receipt that it cut one provider call short on purpose.

    See ``ChatRequest._consumer_cut`` for why it exists and who reads it. A
    plain mutable object rather than a model: it is local bookkeeping between
    two layers of ONE process, never serialized, and every request copy must
    share the SAME instance.
    """

    __slots__ = ("output_chars", "estimated_usage")

    def __init__(self) -> None:
        #: Output characters (reasoning + text) streamed before the cut, or
        #: ``None`` while the call has not been cut.
        self.output_chars: int | None = None
        #: The recorder's estimated ``Usage`` for the cut call, handed BACK so the
        #: loop can put the same figure on the cut message (the session's spend
        #: band reads ``message.usage``). ``None`` until the recorder ran, and on
        #: a host whose stream fn does not record (a bare test stream).
        self.estimated_usage: "Usage | None" = None

    def mark(self, output_chars: int) -> None:
        self.output_chars = max(0, int(output_chars))


class ChatRequest(BaseModel):
    """One provider call. System prompt is a LIST of blocks so providers can
    place cache breakpoints per block (stable instruction block first,
    volatile context last)."""

    model: ModelSpec
    system_blocks: list[str] = Field(default_factory=list)
    messages: list[Message] = Field(default_factory=list)

    @field_validator("messages")
    @classmethod
    def _omit_display_photos(cls, messages: list[Message]) -> list[Message]:
        # Assistant image artifacts decorate the answer, not the conversation
        # sent back to a provider. Strip only on the request copy, including
        # after cold replay; tool artifacts and user inputs are independent.
        for index, message in enumerate(messages):
            if message.role == "assistant" and any(
                isinstance(block, AttachmentContent) and block.kind == "image"
                for block in message.content
            ):
                content = [
                    block
                    for block in message.content
                    if not (isinstance(block, AttachmentContent) and block.kind == "image")
                ]
                messages[index] = message.model_copy(update={"content": content})
        return messages

    tools: list[AgentTool] = Field(default_factory=list)
    # Not a conversation row: history/Saver, cache breakpoints and last-user
    # accounting must never treat it as one. Compatible wire builders append
    # it only after encoding the durable prefix. As a declared field it is
    # still covered by the armed one-turn retry/copy integrity check.
    inline_ui_hint: str | None = Field(default=None, exclude=True, repr=False)
    # Durable message-id anchor for the inline-UI head-row latch. When set, the
    # Anthropic renderer refuses NATIVE replay (signed thinking) for every
    # message BEFORE this id: those blocks were signed without the latched head
    # row, so replaying them under it is HTTP 400. ``None`` (every request built
    # before the latch needed a floor) keeps today's behaviour exactly.
    native_replay_floor: str | None = Field(default=None, exclude=True, repr=False)
    # The generation bound for THIS call. Left ``None`` it is filled from
    # :func:`turn_output_budget` by the validator at the end of this class, so a
    # request built anywhere in the harness is bounded without the caller having
    # to remember -- see :data:`DEFAULT_TURN_OUTPUT_TOKENS` for the number and
    # the measurement behind it. An explicit value WINS: errands name a
    # deliberate small one (``Session.ERRAND_MAX_TOKENS``, 1024 for titling) and
    # the compaction summariser names its own.
    #
    # ``0`` is REJECTED (``ge=1``), and that is a correction rather than a
    # tightening. It used to mean "ask the provider for no cap", but the four
    # wire builders never agreed on what an absent cap is -- the OpenAI-shaped
    # and Google bodies omit the key, while Anthropic's API REQUIRES one -- and
    # on a model that advertises a cap it did not mean "no cap" at all: the
    # clamp fell back to the advertised capability and put 943,718 back on the
    # wire, re-creating the very ask this contract exists to remove (QA round 1,
    # Q4). A caller that wants the provider's own default gets it by naming
    # nothing, which is also what keeps DeepSeek's published effort ladder
    # reachable (review m1 / QA Q3).
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = None
    top_p: float | None = None
    stop_sequences: list[str] = Field(default_factory=list)
    tool_choice: Literal["auto", "none", "required"] = "auto"
    # Opt-in transport invariant, not a role-name special case. Failover must
    # recheck it against the model and content it actually dispatches.
    required_image_count: int = Field(default=0, ge=0)

    def validate_required_images(self) -> None:
        if not self.required_image_count:
            return
        count = sum(
            isinstance(block, ImageContent)
            for message in self.messages
            for block in message.content
        )
        if (
            not self.model.supports_images
            or not self.model.supports_images_stated
            or count < self.required_image_count
        ):
            raise ValueError("required image evidence cannot be sent to the serving model")

    # A reasoning-effort ceiling the harness set DELIBERATELY (an empty
    # truncation retry stepped the effort down one rung). The session's
    # frozen auto-effort override must not raise the request back above it:
    # the override exists to hold a classification steady, not to undo a
    # retreat the loop made because the higher rung produced nothing.
    effort_ceiling: str | None = None
    # Helpers may deliberately choose a supported effort without changing the
    # user's frozen effort for the surrounding tool loop.
    effort_override: str | None = None
    purpose: str = "turn"
    preparation_ms: float = Field(default=0, exclude=True, repr=False)
    # Stable request-prefix identity used by providers' server-side prompt
    # caches. Session hosts populate it once from their session id; keeping it
    # on the request lets retries and fallback clones preserve the same value.
    prompt_cache_key: str | None = None
    # "Keep this conversation on the host that served it." Only the
    # OpenAI-compatible CHAT wire consumes this (``OpenAICompatClient._build_
    # body`` turns it into ``provider.order``); every other wire ignores it.
    #
    # It rides on the REQUEST rather than on the session for the same reason
    # ``prompt_cache_key`` does: the wire client is rebuilt per route-key
    # inside the failover driver, so client-held state cannot survive a call,
    # while the request is what failover CLONES for each retry — so the pin
    # follows a retry to the same host for free.
    #
    # Only OpenRouter populates it today. Its default route is price-weighted
    # load balancing across many upstream hosts, and each switch is a cold
    # prompt cache; the session records the host that served the last turn and
    # asks for it again. An unrecognized entry is silently ignored by
    # OpenRouter (verified: 200 + default routing), so a stale pin degrades to
    # today's behaviour rather than failing the call.
    provider_affinity: str | None = None
    # Hosts this conversation has RETIRED: they served warm turns and returned
    # no prefix reuse, so pinning to them is worse than churn (measured: one
    # upstream cached 38% of same-host turns while its peers managed 99%, and
    # the misses billed at full input price, 33x a cache read).
    #
    # Rendered as `provider.ignore`, which is a HARD filter — verified live
    # that it composes with `order` (the ignored host is never attempted while
    # the ordered host still serves). That hardness is why the set is bounded;
    # see ``SessionStreamFn.MAX_RETIRED_PROVIDERS``. Sorted by the producer so
    # the body stays byte-stable across turns, which matters for a field that
    # rides in front of a cached prefix.
    provider_avoid: list[str] = Field(default_factory=list)
    #: Coarse context-size hint for optional cache TTL, never wire content.
    #: The host seeds this from its last Usage; SessionStreamFn replaces it
    #: with the counted prefix plus estimated appended content when possible.
    #: Admission uses it only with matching context_tokens_hint_model below.
    #: On cold resume the scalar can still guide TTL, while admission measures
    #: the actual request until a counted boundary is available. ``0`` denotes
    #: an unrelated fresh one-shot prompt, whose own estimate should decide.
    context_tokens_hint: int | None = None
    # Admission trusts a hint only after the loop that owns the conversation reconciles it
    # against this request and names the provider/model it measured. A fallback
    # to another model must use its own tokenizer estimate instead.
    context_tokens_hint_model: str | None = None
    # The same measured prefix plus the unscaled local suffix. Output sizing
    # may use a conservative margin; refusal must use this uninflated evidence.
    context_tokens_hint_measured: int | None = None
    # Local, request-owned binding of the counted boundary to the native
    # protocol and credential selected by the wire client. Never serialized.
    context_binding: Any = Field(default=None, exclude=True, repr=False)
    #: How many leading ``messages`` are Radient Saver epochs (contract §4).
    #: Set ONLY by ``SessionStreamFn`` after a splice; ``None`` is today's
    #: behaviour exactly, which is also Saver's fail-open state. When set, the
    #: Anthropic and OpenAI-compatible wires put one cache marker on the last
    #: block of the last epoch message and one on the final block, so the frozen
    #: prefix is a byte-stable cache entry. Excluded from serialisation like
    #: ``context_binding``: it is a wire-layout hint, never conversation content.
    frozen_prefix_messages: int | None = Field(default=None, exclude=True, repr=False)
    #: Opt this request into Anthropic's cache diagnostics, comparing it with
    #: ``cache_diagnostics_previous_id`` (``None`` = the conversation's first
    #: diagnosed request, sent as an explicit JSON ``null``, which is still an
    #: opt-in: the API fingerprints only requests that carry the object).
    #:
    #: Stamped ONLY by ``SessionStreamFn`` for its own conversation turns, from
    #: that stream's last Anthropic response id. That is what makes the chain
    #: per-conversation: a forked subagent owns a separate ``SessionStreamFn``
    #: and asides/naming/compaction are never stamped, so no request can be
    #: compared against another conversation's response. Metadata, not
    #: content: only ``AnthropicClient._build_body`` reads it, and only for the
    #: first-party API (Bedrock/Vertex/proxies do not offer the feature).
    #: Excluded from dumps and ``repr`` like the neighbouring transport
    #: metadata: it is request policy for one wire, not conversation state.
    cache_diagnostics: bool = Field(default=False, exclude=True, repr=False)
    cache_diagnostics_previous_id: str | None = Field(default=None, exclude=True, repr=False)
    #: Per-stream local Google comparison identity; forks never share this even
    #: when they inherit prompt_cache_key. Never sent to any provider or saved.
    cache_diagnostics_chain: str | None = Field(default=None, exclude=True, repr=False)
    # Native reasoning is opaque: use provider-reported token counts rather
    # than treating encrypted bytes as text. Populated only after replay checks.
    native_context_tokens: int = Field(default=0, exclude=True, repr=False)
    #: Who is asking, for the Anthropic prompt-cache TTL policy
    #: (``providers/anthropic_cache_ttl.py``): ``"main"``, ``"subagent"`` or
    #: ``"auxiliary"``. Stamped by ``SessionStreamFn``, the one place that knows
    #: whether the conversation is a delegated child; ``None`` (a request built
    #: outside a session stream) derives the role from ``purpose`` alone, as a
    #: top-level conversation. Transport policy, never wire content.
    cache_role: str | None = Field(default=None, exclude=True, repr=False)
    #: Where the Anthropic wire may place ``cache_control`` markers.
    #: ``"auto"`` (default) is the conversation policy, byte-identical to the
    #: tree before this field: system breakpoints plus message breakpoints.
    #: ``"system"`` puts ONE marker on the last system block and none on
    #: messages; ``"none"`` sends no marker at all.
    #:
    #: WHY: one-shot auxiliary calls (screeners, judges) are isolated, single
    #: user-turn requests whose only marker landed on ``messages[-1]`` — AFTER
    #: content unique to that call — so every call paid the cache-WRITE premium
    #: for a prefix nothing would ever read. Measured on the 7-day usage ledger:
    #: ``team_bridge_screen`` 37,014 distinct prompt hashes over 37,457 calls
    #: (1.4% cache hit), ``guardrail`` 0% hit. Transport policy, never content.
    cache_markers: Literal["auto", "system", "none"] = Field(
        default="auto", exclude=True, repr=False
    )
    #: Whether every entry in ``system_blocks`` is frozen for the epoch.
    #:
    #: ``Session._prepare_system_blocks`` freezes all system blocks for the
    #: epoch (including ``env``, ``<skills/>``, and any ``OutputContract``) and
    #: ships later state changes as append-only messages, whereas standalone
    #: callers pass dynamic trailing blocks. Making the guarantee explicit lets
    #: ``AnthropicClient._system_blocks`` place one trailing breakpoint on
    #: ``system[-1]`` instead of guessing from block count. Transport metadata,
    #: never wire content.
    system_blocks_frozen: bool = Field(default=False, exclude=True, repr=False)
    #: How many LEADING ``system_blocks`` carry no date or cwd (persona + tool
    #: inventory; ``prompts_api.STABLE_HEAD_BLOCK_COUNT``), i.e. where the first
    #: volatile block (env: date, cwd) begins. ``0`` means unknown, and the wire
    #: places no head marker. Only meaningful with ``system_blocks_frozen``:
    #: ``AnthropicClient`` then adds a second system breakpoint after the head
    #: so a new session or subagent on another day reads tools+persona from
    #: cache instead of rewriting it. The head is shared only between sessions
    #: with the same tools AND the same repo guidance, custom instructions,
    #: language line and identity name (all folded into block 0); subagents'
    #: pruned tool set (no ``wake``/``monitor``) means they share a head with
    #: each other, not with the parent. Transport metadata, never wire content.
    system_stable_head_blocks: int = Field(default=0, exclude=True, repr=False)
    #: This conversation has already had a turn that ran at least
    #: ``anthropic_cache_ttl.SUBAGENT_LONG_CALL_1H_THRESHOLD_S`` from request
    #: start to stream end. Stamped by ``SessionStreamFn`` from its own
    #: per-instance history (a fork starts clean), read only by the cache-TTL
    #: policy, which moves such a subagent to 1h because its next request
    #: would otherwise find the 5m prefix expired. Transport policy, never
    #: wire content.
    cache_after_long_call: bool = Field(default=False, exclude=True, repr=False)
    #: This conversation is a non-interactive automation run (``lop exec``, an
    #: SDK session), marked on its ``SessionStreamFn`` by the entry point. Read
    #: only by the cache-TTL policy, which keeps such a main thread at 5m until
    #: a long gap: in the measured solo runs its next call followed within
    #: seconds and the run ended at the turn's end. The entry points leave it
    #: unset for workstream runs and for any session with a team, passed in or
    #: restored on resume. Transport policy, never wire content.
    cache_automation: bool = Field(default=False, exclude=True, repr=False)
    #: Two of this conversation's turn requests were already at least
    #: ``anthropic_cache_ttl.AUTOMATION_LONG_GAP_1H_THRESHOLD_S`` apart, start
    #: to start (a long stream, a long tool, a subagent wait). Returns an
    #: automation main thread to the ordinary main-thread TTL. Transport
    #: policy, never wire content.
    cache_after_long_gap: bool = Field(default=False, exclude=True, repr=False)
    #: This call's output has NOT been shown to anyone yet, so a failed attempt
    #: may be discarded and retried whole.
    #:
    #: Transport policy rather than wire content (no ``_build_body`` reads it):
    #: it lives here because the loop's ``stream_fn`` signature is
    #: ``(request, signal)`` in every host and fake, and the one fact the
    #: failover driver is missing is a property of the CALL.
    #:
    #: ``False`` for a turn and for an aside: their deltas reach the transcript
    #: as they arrive, and a retry would re-render text the user already read.
    #: ``True`` for the one-shot errand that collects the whole stream before
    #: returning a string — the compaction summary — where a stalled read
    #: (``_guarded_chunks`` gives up after 180s of silence) used to be a
    #: permanent failure because the driver had already forwarded events it
    #: could not take back. A failed compaction is not cosmetic: the context it
    #: was meant to shrink keeps growing. Auto-naming is the opposite case and
    #: sets ``isolated`` instead — see below.
    replayable: bool = False
    #: This call is a recovery re-ask for a turn an interrupted stream aborted,
    #: and it must go out on the SAME provider/model that actually served the
    #: attempt it continues.
    #:
    #: Transport policy like ``replayable`` above. It makes ``SessionStreamFn``
    #: skip the route-REWRITING machinery (quota-preflight activation, sticky
    #: and fallback routing) so nothing re-points the call, while every HARD
    #: constraint still applies: an exhausted quota, a disabled route or an
    #: auth failure stops the recovery with its own reason instead of moving
    #: the call to another credential or model. ``stream_with_failover`` reads
    #: it as single-attempt/no-fallback. It is deliberately NOT ``isolated``:
    #: errand cache/quota/account semantics stay intact -- see that field's
    #: six-point list for why the two must not be conflated.
    same_route_retry: bool = False
    #: This call is DECORATION running alongside a user turn, and it must not be
    #: able to change anything the turn depends on.
    #:
    #: Transport policy like ``replayable`` above, and it exists because
    #: auto-naming stopped waiting for the turn to finish. A title that arrives
    #: after the work is done is a title nobody needed, so the naming call now
    #: runs CONCURRENTLY with the turn — and a second in-flight request shares
    #: more than bandwidth with it. SIX pieces of session-wide state sit in the
    #: path of an ordinary request, and each is a live route by which a
    #: decorative failure could degrade the user's turn. Each line names where
    #: the denial is enforced, because an enumeration with an unlisted member is
    #: worse than no enumeration:
    #:
    #: 1. ``FailoverRouteState`` is session-sticky. A naming failure that walked
    #:    to a fallback target would ``activate`` it with a 60-second cooldown,
    #:    moving the TURN onto the fallback model — and a naming SUCCESS on the
    #:    primary would ``clear`` a pin the turn is relying on.
    #:    *Denied in* ``stream_with_failover``: ``route_state = None``, which
    #:    kills the target narrowing, the ``activate`` and the ``clear``.
    #: 2. ``AuthStore.rotate_sibling`` mutates the session's sticky credential,
    #:    so an auth failure on a title would re-point the turn's account.
    #:    *Denied in* ``stream_with_failover``: ``retry.enabled = False``, which
    #:    also removes the fallback chain and the backoff budget — every
    #:    rotation path sits behind it. The one exception is the errand's
    #:    single auth re-resolve, which deliberately does NOT rotate: it
    #:    re-reads the pool with the rejected bearer hidden and only spends a
    #:    second wire attempt when that read yields a different bearer.
    #: 3. ``SessionStreamFn`` consumes a pending message boundary to classify
    #:    auto-effort. Whoever arrives first spends it, so a naming call would
    #:    freeze the turn's effort from ITS prompt and emit an "auto effort"
    #:    notice for a request the user never made.
    #:    *Denied in* ``SessionStreamFn.__call__``: the isolated branch returns
    #:    before the classification.
    #: 4. The quota preflight can block a credential and activate a fallback
    #:    route for the whole session.
    #:    *Denied in* ``SessionStreamFn.__call__``: same early return, which is
    #:    also what leaves ``_message_boundary_pending`` unspent (the preflight
    #:    is what clears it).
    #: 5. The session's prompt cache key identifies a request PREFIX. A naming
    #:    call's prefix is a different system block, so sharing the key buys no
    #:    hit and writes a competing entry under the turn's name.
    #:    *Denied in* ``SessionStreamFn.__call__``: same early return, so the
    #:    key is never copied onto the request.
    #: 6. The credential CASCADE mutates routing state on what looks like a
    #:    read: ``AuthStore._resolve`` blocks an OAuth row whose refresh raises
    #:    (so ``_usable_key_rows`` hides it from every later resolve, and the
    #:    turn re-resolves on each tool-loop request) and writes or clears the
    #:    session's sticky credential on the way through its tiers. A transient
    #:    failure on the token endpoint during a title call could therefore
    #:    block the credential the turn is transacting on and repoint stickiness
    #:    to a sibling — the "cold cache prefix, alternating identity headers"
    #:    failure ``create_stream_fn`` warns about. This one is upstream of both
    #:    switches above, so neither reaches it.
    #:    *Denied in* ``_resolve_access_for_provider``, which passes
    #:    ``read_only=request.isolated`` into ``get_oauth_access`` /
    #:    ``get_api_key`` → ``AuthStore._resolve``: no ``block_credential``, no
    #:    ``_set_sticky`` write and none cleared.
    #:
    #: So an isolated request gets at most TWO AUTH attempts on the model it
    #: names, and the second only in one case: the bearer it was handed was
    #: refused on the class the TURN beside it rotates on
    #: (``is_rotation_eligible``: retryable, an auth error, or a bare 401/403)
    #: and a read-only re-resolve produced a different bearer. That re-resolve
    #: asks for a SIBLING first, and — when the pool has no sibling to offer —
    #: re-reads the SAME account with a forced refresh, which is the turn's own
    #: first rotation leg. (Auth attempts, because the pre-existing
    #: fast-mode-refusal re-ask is not gated on the retry budget and can add
    #: one same-key attempt at standard speed ahead of this one.)
    #: Deployment reality widened the original
    #: one-attempt rule: pools contain stale keys, a session can be sticky to an
    #: account the provider is currently throttling, and a stored bearer can be
    #: fresh by the store's reckoning while the provider has revoked it out of
    #: band — the pick is a hash of the session id, so an errand re-fires on the
    #: same row, while the turn beside it rotates (or force-refreshes) past the
    #: problem on its own. Without the re-resolve, every naming call for such a
    #: session would fail forever while the conversation itself stayed healthy.
    #: The errand spends one extra request only on that class — never on a
    #: deterministic request defect, which is the same answer on every account.
    #: Everything
    #: else holds: no fallback chain, no sticky route read or written, no
    #: credential ROTATION — no block, no demotion clear, no move of the
    #: session's sticky pointer; a forced refresh of the account already in hand
    #: is that account's own bookkeeping — no backoff sleep (the store's own
    #: refresh lease may wait ~50 ms once), no preflight, no boundary
    #: classification, no routing decision taken by its credential resolve,
    #: and not the session's cache key. It still resolves credentials under
    #: the session id, so that READ lands on the same account the turn is on
    #: whenever that account is usable, which is the point. What it cannot do
    #: is take the turn anywhere: if its own resolve finds the sticky
    #: credential's refresh broken it may serve ITSELF from a sibling, but the
    #: sticky pointer and the block list come out of the call exactly as they
    #: went in, so the turn's next resolve still lands where it did before. A
    #: successful OAuth refresh does persist the rotated token, which is that
    #: account's own bookkeeping rather than a decision about where requests
    #: go. It fails fast and alone, which is what lets the caller swallow the
    #: failure (see ``session.naming.generate_title``) without the turn ever
    #: knowing a second call happened.
    #:
    #: Enforced in three places, tested in three: ``stream_with_failover``
    #: (1, 2, and the retry budget), ``SessionStreamFn.__call__`` (3, 4, 5) and
    #: the read-only resolve (6). That the naming call actually SETS this flag
    #: is tested separately, over a real ``Session`` and a capturing stream fn.
    isolated: bool = False

    @model_validator(mode="after")
    def _bound_generation(self) -> "ChatRequest":
        """Give every request a generation bound, from the one policy.

        Here rather than at the loop's construction and the benchmark's, because
        those are two of N interfaces that build a ``ChatRequest`` and the defect
        is a request that carried the provider's capability as its own ask, not a
        mistake in either of them: whichever
        site is missed next re-opens it silently. Filling it at the contract makes
        a turn without a cap unrepresentable.

        The loop's construction (``harness/loop.py``, ``_model_turn``) and the
        benchmark's (``evaluation/runner/provider_client.py``, ``decide``) are
        the two that matter today; this covers both and the subset of hosts,
        errands and side channels that build their own.
        """
        if self.max_tokens is None:
            self.max_tokens = turn_output_budget(self.model)
            self._max_tokens_from_policy = True
        return self

    def _one_turn_model_contract(self) -> dict[str, Any]:
        """Provider-visible model contract protected by an armed request.

        Context/output limits stay in scope even though they are metadata: they
        govern admission and the effective generation bound. Pure discovery
        markers such as ``context_metadata_resolved`` may resolve only when this
        complete contract is unchanged.
        """
        return self.model.model_dump(
            mode="python",
            exclude={"context_metadata_resolved", "display_name"},
        )

    def _one_turn_safe_template(self, *, allow_local_decoration: bool = False) -> tuple[Any, ...]:
        # Direct field reads, NOT an armed model_dump exemption. Generic callers
        # must never be able to repeat the private comparison as a public dump.
        # preparation_ms and same_route_retry are the only outer-retry
        # normalizations; every other declared field is part of the contract.
        #
        # ``allow_local_decoration`` is the CLONE guard's view only (see
        # ``model_copy``). It tolerates the two passes ``SessionStreamFn`` runs
        # on every request -- the per-turn effort fit and the cache/routing
        # decoration -- plus the wire builder's native accounting. Refusing
        # those made a real session fail closed before dispatch (review S-9),
        # which made the feature unreachable where it must work. They steer
        # caching and host choice for the SAME model; none carries content.
        # ``with_model`` stays strict, so an armed secret still cannot change
        # model, provider, fast mode or generation budget.
        excluded = {"preparation_ms", "same_route_retry"}
        if allow_local_decoration:
            excluded |= _CLONE_GUARD_FIELDS
        values: list[Any] = []
        for name in type(self).model_fields:
            if name in excluded:
                continue
            value = getattr(self, name)
            if name == "model" and allow_local_decoration:
                value = value.model_dump(exclude=_CLONE_GUARD_MODEL_FIELDS)
            values.append(value)
        return tuple(values)

    def with_model(self, spec: "ModelSpec") -> "ChatRequest":
        """This request aimed at a DIFFERENT model, with its bound re-derived.

        The one production path that changes the model under an already-built
        request is failover (``providers/failover.py``), and it did
        ``model_copy(update={"model": spec})`` -- which cannot re-run the
        validator, by design. So the bound did not follow the swap: a 131,072
        bound copied onto a fallback publishing 4,096 asked above that model's
        published ceiling (a 400 from the provider where main re-read the spec),
        and a request built against a small model kept the small ask on a large
        fallback where a fresh request would carry the contract's own. Both
        directions are wrong for the same reason, and this is the fix for both:
        a policy FILLED bound is re-derived against the new spec, an ask the
        caller NAMED is carried untouched.

        The marker survives the copy (pydantic copies private attributes), so a
        request that has been through two hops is still recognisably
        policy-bounded on the third rather than silently becoming a named ask.

        The re-derivation runs through :func:`turn_output_budget` with no
        ``ceiling``, and so does the ``mode="after"`` validator on
        :class:`ChatRequest`. Those two are the only call sites that derive a
        bound from a spec, and ``turn_output_budget``'s own docstring invites a
        configuration key to feed ``ceiling``. When that key lands, BOTH have
        to be threaded with it: threading the validator alone would leave a
        failover hop re-deriving the unconfigured 131,072 and silently
        discarding the bound the hop exists to respect (review R2-n3).
        """
        update: dict[str, Any] = {"model": spec}
        if self._max_tokens_from_policy:
            update["max_tokens"] = turn_output_budget(spec)
        candidate = cast("ChatRequest", BaseModel.model_copy(self, update=update))
        if self.has_one_turn_secrets and (
            candidate._one_turn_model_contract() != self._one_turn_model_contract()
            or candidate.max_tokens != self.max_tokens
        ):
            # A secret overlay is authorized for one exact model/budget request.
            # Failover and fast-mode downgrade must not re-aim or rewrite it.
            # Stricter than the design's minimum ON PURPOSE (review M1): a
            # context-window-only change with an equal output bound is refused
            # too, because the window is part of what admitted this request and
            # the design says not to blanket-allow context-window changes. The
            # allowed relaxation is the METADATA marker handled by
            # ``_one_turn_model_contract``, not the budget itself.
            raise OneTurnSecretScopeError(
                "An armed one-turn secret request cannot change model or generation budget."
            )
        return candidate

    def model_copy(
        self, *, update: Mapping[str, Any] | None = None, deep: bool = False
    ) -> "ChatRequest":
        """Copy an ordinary request, or prove an armed rewrite is inert.

        Pydantic preserves private attributes on every bare clone. Enforcing the
        scope HERE closes present and future post-arming decoration paths rather
        than relying on every caller to remember ``with_model``.
        """
        candidate = cast("ChatRequest", BaseModel.model_copy(self, update=update, deep=deep))
        if self.has_one_turn_secrets and (
            candidate._one_turn_safe_template(allow_local_decoration=True)
            != self._one_turn_safe_template(allow_local_decoration=True)
        ):
            raise OneTurnSecretScopeError("An armed one-turn secret request cannot be rewritten.")
        return candidate

    # Shared only by the main turn's request clones; never serialized to a
    # transcript, telemetry row, helper call or independent conversation.
    _codex_turn_state: Any = PrivateAttr(default=None)
    # Shallow request clones must carry the same wire proof and receipt ID.
    _evidence_binding: Any = PrivateAttr(default=None)
    _auxiliary_request_id: str | None = PrivateAttr(default=None)

    _one_turn_secrets: dict[str, SecretStr] = PrivateAttr(default_factory=dict)

    @property
    def has_one_turn_secrets(self) -> bool:
        return bool(self._one_turn_secrets)

    def arm_one_turn_secrets(
        self,
        values: Mapping[str, SecretStr],
        *,
        redact: Callable[[str], str] | None = None,
    ) -> None:
        """Attach request-private values and the metadata scrub callback."""
        self._one_turn_secrets = dict(values)
        self._one_turn_redact = redact

    _one_turn_redact: Callable[[str], str] | None = PrivateAttr(default=None)

    def wire_messages(self) -> list[Message]:
        """Return public history, or narrowly scoped raw provider-bound copies.

        With no overlay this is the historical zero-cost path: the original list
        and message objects are returned untouched. An armed request instead
        proves that every id identifies exactly one tool row before making only
        those ephemeral copies; ambiguity fails before any provider call.
        """
        if not self._one_turn_secrets:
            return self.messages
        messages = list(self.messages)
        for call_id, secret in self._one_turn_secrets.items():
            matches = [
                index
                for index, message in enumerate(messages)
                if message.role == "tool" and message.tool_call_id == call_id
            ]
            if len(matches) != 1:
                raise OneTurnSecretScopeError(
                    "An armed one-turn secret must resolve to exactly one tool message."
                )
            index = matches[0]
            raw = messages[index].model_copy(
                update={"content": [TextContent(text=secret.get_secret_value())]}
            )
            raw._one_turn_secret = secret
            messages[index] = raw
        return messages

    def _assert_publicly_serializable(self) -> None:
        if self._one_turn_secrets:
            raise OneTurnSecretSerializationError(
                "An armed one-turn secret request cannot be serialized."
            )

    @model_serializer(mode="wrap")
    def _reject_armed_request_serialization(self, handler: Any) -> Any:
        self._assert_publicly_serializable()
        return handler(self)

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._assert_publicly_serializable()
        return super().model_dump(*args, **kwargs)

    def model_dump_json(self, *args: Any, **kwargs: Any) -> str:
        self._assert_publicly_serializable()
        return super().model_dump_json(*args, **kwargs)

    #: True when ``max_tokens`` was filled from :func:`turn_output_budget`
    #: because the caller named nothing, False when a caller named a value --
    #: including the errands' deliberate small asks. It is what
    #: :meth:`with_model` needs to tell a bound that must follow the model from
    #: an ask that must not be touched, and what
    #: ``providers.clients._effective_max_tokens`` needs to tell "nobody asked"
    #: from "the harness bounded it" when it prefers a provider's own default.
    _max_tokens_from_policy: bool = PrivateAttr(default=False)

    #: The consumer's cut receipt for this call, or ``None`` when the consumer
    #: never armed one. The loop arms it BEFORE dispatch (one fresh
    #: :class:`ConsumerCut` per model call) and its in-stream degeneration guard
    #: (``harness.degeneration``) fills it the moment it cancels the stream; the
    #: usage recorder (``model.configure.SessionStreamFn._record_stream``) reads
    #: it in its ``finally``.
    #:
    #: WHY A REQUEST-OWNED, SHARED OBJECT. Providers report usage only in the
    #: stream's closing frames, so a call the guard cancels arrives at the
    #: recorder with no usage at all -- and an unreported call is booked as
    #: UNKNOWN spend, which for a call that really billed its whole input context
    #: plus ~10 KB of output reads as free (review round 1, m3). The recorder is
    #: the one place that sees every provider call, but it sits BELOW the loop
    #: and cannot see why its stream stopped; the request is the one thing both
    #: hold. It must be an OBJECT armed before dispatch, not a scalar set at the
    #: cut: ``SessionStreamFn`` decorates the request with ``model_copy`` before
    #: streaming, and a copy made before a scalar is set never sees it (measured
    #: while writing this), whereas every copy shares the one armed object.
    #: Private, so it never reaches a wire body, a serialized request or the
    #: one-turn-secret template.
    _consumer_cut: "ConsumerCut | None" = PrivateAttr(default=None)

    def arm_consumer_cut(self) -> "ConsumerCut":
        """Arm (once) and return this call's cut receipt; copies share it."""
        if self._consumer_cut is None:
            self._consumer_cut = ConsumerCut()
        return self._consumer_cut

    @property
    def consumer_cut(self) -> "ConsumerCut | None":
        """The armed receipt, or ``None`` when no consumer armed one."""
        return self._consumer_cut

    @property
    def max_tokens_from_policy(self) -> bool:
        """Whether ``max_tokens`` is the harness's bound rather than an ask.

        A read-only view of the private marker above, for the wire clamp, which
        lives in another module and must not reach into a private attribute to
        answer a question the contract can answer itself.
        """
        return self._max_tokens_from_policy


class StreamStartEvent(BaseModel):
    """The provider began responding to THIS request, on the wire.

    Emitted at the wire client's acceptance boundary: the first chunk of an
    OpenAI-compatible stream, ``response.created`` on Responses, or Anthropic's
    ``message_start``. On the native streams a missing or nameless opener is
    not grounds to synthesize acceptance from output. This gives supervisors
    a boundary that means
    "the request crossed the wire and the provider started generating", which
    is NOT what ``MessageStartEvent`` means: the loop emits that one from a
    bare placeholder message before the ``ChatRequest`` is even constructed
    (see ``loop.py``), so a supervisor keying "accepted" on it would mark a
    prompt un-retryable that DNS, auth, or a rate limit could still reject.

    ``response_id`` is the provider's native turn identity, and is the token an
    external runtime commits as no-replay proof. It is ``None`` when a stable
    per-response id isn't available at that boundary, and a consumer must then
    treat acceptance as indeterminate for replay rather than inventing one.
    """

    type: Literal["start"] = "start"
    response_id: str | None = None
    # A native id belongs to the adapter's route, not the loop's display
    # model (ordinary API-key fallback need not emit StreamModelEvent).
    _native_selector: tuple[str, str] | None = PrivateAttr(default=None)
    #: Anthropic cache diagnostics for THIS request, when it was opted in (see
    #: ``ChatRequest.cache_diagnostics``). ``None`` = not diagnosed (another
    #: provider, the conversation's first request, or the feature latched off).
    #: Otherwise ``"unchanged"`` (compared, no divergence: a cache miss on such
    #: a call is TTL expiry, not a prefix break; measure the gap that explains
    #: it from the previous request's START, not its end — the TTL is
    #: refreshed when a request starts, so a call that streams for over five
    #: minutes expires its own prefix, and an end-to-start gap under five
    #: minutes does not rule expiry out), ``"pending"`` (the comparison
    #: had not finished when the response started), or the API's own
    #: ``cache_miss_reason.type`` (``system_changed``, ``tools_changed``,
    #: ``messages_changed``, ``model_changed``, ``previous_message_not_found``,
    #: ``unavailable``). ``cache_missed_tokens`` is that reason's
    #: ``cache_missed_input_tokens`` estimate, 0 when it gives none.
    cache_miss_type: str | None = None
    cache_missed_tokens: int = 0


class StreamTextDelta(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    delta: str


class StreamProseEndEvent(BaseModel):
    """The provider stopped writing mid-call, without disclosing reasoning."""

    type: Literal["prose_end"] = "prose_end"


class StreamReasoningDelta(BaseModel):
    """A fragment of the provider's private reasoning channel.

    Reasoning has always been COLLECTED -- the OpenAI-compatible wire client
    accumulates ``reasoning_content``/``reasoning`` to replay it in later
    requests -- but it was never SURFACED, so a turn that spent its whole
    output budget thinking looked identical to a client that dropped what it
    was handed. That ambiguity is not academic: a rejection of "the model
    emitted nothing" cannot be distinguished from "we discarded the model's
    output" without it, and the two call for opposite responses (re-prompt the
    model / fix the client).

    Emitted on the reasoning channel only, and the harness turns every fragment
    into an ``ReasoningDeltaEvent`` (the loop's stream dispatch), which is
    DISPLAY-ONLY: it reaches the front ends -- the TUI's transient block, the
    SSE ``reasoning.delta`` name, the desktop frames, the mobile projection and
    exec's JSON channel -- and never enters the transcript, the model-visible
    context, or the next request. So private reasoning stays private on the
    wire while the user can watch the phase happen. No consumer is REQUIRED to
    act on it: a consumer that does not simply renders what it rendered before,
    and the two that know the event and still drop it (a subagent's bounded
    trajectory, the record-keyed SSE channel) do so deliberately, because
    neither surface has a row to put it in.
    """

    type: Literal["reasoning_delta"] = "reasoning_delta"
    delta: str


class StreamToolCallDelta(BaseModel):
    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int
    id: str | None = None
    name: str | None = None
    argument_delta: str = ""


class StreamUsageEvent(BaseModel):
    type: Literal["usage"] = "usage"
    usage: Usage


class StreamEndEvent(BaseModel):
    type: Literal["end"] = "end"
    #: Local Google prefix diagnosis, available only after usageMetadata.
    #: Debug metadata for analytics/logging, never user-facing usage content.
    cache_miss_type: str | None = Field(default=None, exclude=True, repr=False)
    cache_missed_tokens: int = Field(default=0, exclude=True, repr=False)
    stop_reason: str  # stop | length | toolUse | refusal | error | aborted
    usage: Usage | None = None
    provider_payload: dict[str, Any] | None = None
    #: The upstream host an aggregator actually routed this call to, as the
    #: aggregator's own DISPLAY NAME (OpenRouter's ``provider`` chunk field:
    #: "AtlasCloud", "Z.AI", "Google AI Studio"). Verbatim on purpose — the
    #: display name is what an ``order`` entry accepts, and slug-normalising it
    #: is wrong for 13 of 106 providers (``Z.AI`` is ``z-ai``, ``AtlasCloud``
    #: is ``atlas-cloud``), so there is no table to keep in sync.
    #:
    #: Deliberately NOT ``provider_payload``: that dict is persisted per
    #: message and is the substrate for native replay and compaction, so a
    #: routing hint written there becomes transcript content. And deliberately
    #: on the END event, not the start: the start event is the acceptance
    #: boundary, and a stream that dies mid-way must not move the pin onto a
    #: host that did not actually serve a turn.
    served_provider: str | None = None
    #: The upstream VENDOR's identifier for the model that actually answered, as
    #: that upstream reported it in the stream itself (``model`` on an
    #: OpenAI-compatible chunk, ``response.model`` on the Responses dialect,
    #: ``message.model`` on Anthropic, ``modelVersion`` on Google). ``None`` when
    #: the wire never named one.
    #:
    #: WHY it is not ``model_id``: that is the REQUESTED route this harness
    #: stamped on the request (``radient/auto``), and an aggregator may answer an
    #: ``auto`` request with any family. The two are different facts, and the only
    #: place the served fact exists is the provider's own stream, which is why it
    #: is captured there and nowhere else -- never derived from ``model_id``.
    #:
    #: Same discipline as ``served_provider``: bounded and control-character
    #: gated at the client (``providers.clients._served_model_slug``), the LAST
    #: chunk that carries it wins, a refused value leaves the previous one
    #: standing, and on the END event for the same reason (acceptance is the
    #: start boundary; a stream that dies mid-way must not claim a serve).
    served_model: str | None = None
    #: The provider's own words about an abnormal end. For ``refusal`` this is
    #: the refusal message (or a line naming the provider's terminal marker when
    #: it sent no prose). Refusals used to be mapped onto ``stop``, which ended
    #: the turn with a clean frame and NOTHING on screen — the user saw an empty
    #: turn and could not tell a refusal from a no-op, let alone decide to
    #: switch models. The wire clients are the only place the provider's actual
    #: marker (``content_filter``, ``refusal``, ``SAFETY``…) is still visible,
    #: so they must put it here; downstream only ever sees the normalized stop.
    error: str | None = None
    #: A bare ``error`` finish with no refusal prose and no hard error object --
    #: the provider ended the stream mid-answer without saying why. Set ONLY on
    #: the shape ``providers/clients.py`` classifies there. It is a bounded
    #: ELIGIBILITY for the loop's interruption continuation (see
    #: ``MAX_CONNECTIVITY_CONTINUATIONS``), NOT a claim that the cause was the
    #: network nor that the failure is transient -- neither is knowable from
    #: the wire. Defaults False, so every other end shape keeps the existing
    #: terminal behaviour byte-for-byte until the loop decides otherwise.
    retryable_interruption: bool = False
    #: Effective API selector of the attempt that produced a MARKED end.
    #: FAULT-ONLY: stamped by ``providers/failover.py`` on the forwarded end
    #: (the frame that already holds the per-attempt ``spec``) and the value
    #: the interrupted-turn recovery pins its re-ask to. It names the
    #: ATTEMPTED API route -- never a claim about the underlying provider,
    #: quantization or checkpoint behind it -- and ``None`` means UNKNOWN, in
    #: which case the recovery REFUSES rather than guessing the route from the
    #: request's model (after a sticky handoff or driver fallback the request
    #: can name A while B served the failure).
    attempted_selector: "ModelSpec | None" = None
    #: Effective API selector of the attempt that produced THIS error end.
    #: FAULT-ONLY, stamped by ``providers/failover.py`` on any end carrying
    #: ``error``.
    #:
    #: The in-band twin of ``attempted_selector``, and it exists because the
    #: other provenance carriers do not reach this frame: no exception is raised
    #: (``clients.py`` composes a content-filter refusal onto the end event) and
    #: ``StreamModelEvent`` is published only when the budget changed or the
    #: credential is OAuth — never on an ordinary API-key hop. Without this
    #: field an in-band refusal from a fallback was attributed to the SELECTED
    #: model, which is the reported defect. ``None`` means UNKNOWN, and every
    #: consumer then falls back to its previous behaviour rather than guessing.
    failing_selector: "ModelSpec | None" = None


class StreamModelEvent(BaseModel):
    """Request-local serving metadata, emitted before dispatch, including rotation.

    Unlike a shared stream callback, this follows the parent or child request
    that selected the credential and cannot overwrite another session's spec.
    """

    type: Literal["model"] = "model"
    model: ModelSpec


class StreamAttemptReceipt(BaseModel, frozen=True):
    """Provider-to-loop metadata; never an AgentEvent or evidence of acceptance.

    None explicitly clears a previous route's opt-in before this attempt's
    output. Only the encoder of the posted body can supply version 1.
    """

    type: Literal["attempt_receipt"] = "attempt_receipt"
    inline_ui_source_version: Literal[1] | None = Field(exclude=True)


StreamEvent = (
    StreamStartEvent
    | StreamAttemptReceipt
    | StreamTextDelta
    # Beside the text delta it is the sibling of: one channel carries the
    # answer, the other carries the work behind it, and a consumer that
    # ignores this one sees exactly the stream it saw before.
    | StreamReasoningDelta
    | StreamProseEndEvent
    | StreamToolCallDelta
    | StreamUsageEvent
    | StreamEndEvent
    | StreamModelEvent
)


#: The key a transcript row's ``usage`` payload carries the diagnosed Anthropic
#: response id under (PR #2984 QA Q1). The cache-diagnostics chain
#: (``SessionStreamFn._cache_diagnostics_previous_id``) is per-process state, so
#: without a durable copy a RESUMED session restarted at ``previous_message_id:
#: null`` and recorded a prefix break caused by an edited instruction file as
#: ``baseline``. Persisted on the usage row because that row already IS the
#: per-call provider record a resume reads (``at_ms`` seeds the provider clock
#: from the same rows).
#:
#: Never in a ``Usage`` dump; present in served journal rows. The in-memory
#: value is a PRIVATE attribute (:meth:`Usage._cache_diagnostics_id`), so every
#: surface built from a ``Usage`` dump — the attach frame, the
#: ``usage_components`` receipts, job snapshots — pays nothing. Surfaces that
#: serve journal rows verbatim (desktop history pages, the peer
#: ``net_session_history``) DO carry the key, ~40 bytes per assistant row; it is
#: not a secret and their consumers ignore unknown keys (PR #3018 review round
#: 1, n1). ``Usage`` ignores unknown keys on validation, so a row carrying it
#: replays on this build and on older ones alike.
CACHE_DIAGNOSTICS_ID_KEY = "cache_diagnostics_id"


def stamp_cache_diagnostics_id(usage: Any, response_id: str) -> None:
    """Record on ``usage`` that its request was diagnosed as ``response_id``.

    Best-effort like the decode window: a frozen or foreign usage records
    nothing, which a resume reads as "no chain to continue" — the pre-fix
    behaviour, never a raise into the stream.
    """
    try:
        usage._cache_diagnostics_id = response_id
    except Exception:  # noqa: BLE001 — telemetry must never fail a call
        pass


def cache_diagnostics_id_of(usage: Any) -> str | None:
    """The diagnosed response id stamped on ``usage``, or ``None``."""
    value = getattr(usage, "_cache_diagnostics_id", None)
    return value if isinstance(value, str) and value else None


def stamp_cache_diagnosis(usage: Any, miss_type: str, missed_tokens: int = 0) -> None:
    """Record per-call cache diagnosis on ``usage`` (private, zero wire/frame bytes).

    Best-effort like :func:`stamp_cache_diagnostics_id`: telemetry must never fail a call.
    """
    try:
        usage._cache_miss_type = miss_type
        usage._cache_missed_tokens = max(0, int(missed_tokens or 0))
    except Exception:  # noqa: BLE001 — telemetry must never fail a call
        pass


def cache_diagnosis_of(usage: Any) -> tuple[str | None, int]:
    """Return ``(cache_miss_type, cache_missed_tokens)`` stamped on ``usage``."""
    raw_type = getattr(usage, "_cache_miss_type", None)
    miss_type = raw_type if isinstance(raw_type, str) and raw_type else None
    raw_tokens = getattr(usage, "_cache_missed_tokens", 0)
    try:
        missed = max(0, int(raw_tokens or 0)) if not isinstance(raw_tokens, bool) else 0
    except (TypeError, ValueError):
        missed = 0
    return miss_type, missed


def decode_window_of(usage: Any) -> tuple[int, int] | None:
    """The decode window stamped on ``usage``, or ``None`` when it has none.

    The one reader of :data:`_DECODE_WINDOW_ATTR`, so the wrap in
    ``session/frontend_state`` and any test can ask the same question without
    spelling the attribute — and so a shape change here is one edit rather than a
    grep. ``None`` means "no measured window", which every surface already renders
    as unknown rather than as zero.
    """
    window = getattr(usage, _DECODE_WINDOW_ATTR, None)
    if not window or len(window) != 2:
        return None
    decode_us, decode_tokens = int(window[0]), int(window[1])
    if decode_us <= 0 or decode_tokens <= 0:
        return None
    return (decode_us, decode_tokens)
