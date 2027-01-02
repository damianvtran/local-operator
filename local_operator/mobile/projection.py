"""Fold a live session into the phone-facing projection.

One class, :class:`ProjectionFold`, fed two ways:

- **events** — the harness ``AgentEvent`` stream (``session.subscribe``),
  folded incrementally so a streaming assistant row updates in place instead
  of repainting history;
- **history** — ``session.history()`` on attach/resume, folded wholesale so a
  phone that opens mid-conversation sees the same transcript the TUI shows.

The fold owns the render semantics the TUI established and the web UI must
match exactly: one row per tool call (state glyph + one-line summary +
diff counts, details behind a tap), notices as quiet system rows, steering
receipts reconciled against the queued count. Putting those semantics here —
server-side, once — is what keeps the phone a pure renderer; the alternative
(ship raw events, fold in TypeScript) is two implementations of the TUI's
contract drifting apart.

The fold is deliberately free of asyncio: it is a plain state machine the
daemon drives from its event callback, so it is testable without a loop and
safe to call from any thread that serializes calls per session.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from local_operator.ansi import sanitize_prompt_line
from local_operator.compaction.cutpoint import is_preserved_replay
from local_operator.compaction.marker import (
    COMPACTION_MARKER_TYPE,
    COMPACTION_REFUSED_TYPE,
)
from local_operator.cross_session import SEND_TOOL_NAME, cross_session_hidden
from local_operator.harness.approval import GATE_TIMEOUT_CUSTOM_TYPE
from local_operator.harness.comms import extract_parent_message
from local_operator.harness.hub_receipts import (
    hub_receipt_fields,
    hub_receipt_marker,
    hub_receipt_stamped,
)

# ``job_result`` is declared beside the job manager that writes it, not with the
# harness markers above — imported from its own home so this fold cannot drift
# from the type the writer stamps on the row.
from local_operator.harness.jobs import (
    JOB_RESULT_MESSAGE_TYPE,
    JOB_RESULT_STATUSES,
    failure_in_attention_window,
    model_fallback_badge,
)
from local_operator.harness.message_types import (
    ASK_RESPONSE_MESSAGE_TYPE as ASK_RESPONSE_CUSTOM_TYPE,
)
from local_operator.harness.message_types import (
    ASK_TIMEOUT_MESSAGE_TYPE as ASK_TIMEOUT_CUSTOM_TYPE,
)
from local_operator.harness.message_types import (
    ASK_WITHDRAWN_MESSAGE_TYPE as ASK_WITHDRAWN_CUSTOM_TYPE,
)
from local_operator.harness.message_types import (
    HUB_MESSAGE_TYPE,
    PEER_MESSAGE_MESSAGE_TYPE,
    SESSION_BINDING_NOTICE_MESSAGE_TYPE,
    SESSION_INCIDENT_MESSAGE_TYPE,
)

# The row DECISIONS both this fold and the TUI's must make identically. They
# live outside both hosts precisely so neither can own them: every divergence
# the convergence review found was a decision one surface made and the other
# did not (docs/design/history-fold-convergence.md §3).
from local_operator.harness.rows import (
    ask_gate_diverted_call_ids,
    ask_question_privacy,
    ask_response_notice,
    ask_timeout_notice,
    ask_withdrawn_notice,
    assistant_row_text,
    assistant_stop_notice,
    bridge_row,
    compaction_refused_notice,
    gate_timeout_notice,
    held_delivery_notice,
    is_ask_gate_divert_details,
    is_harness_chrome,
    is_harness_injection,
    is_harness_notice_row,
    is_internal_transcript_notice,
    is_quiet_turn_call,
    is_quiet_turn_name,
    is_quiet_turn_result,
    is_settle_only_ask,
    output_limit_call_receipt,
    sessions_row_summary,
    turn_cut_tool_call,
    user_row_text,
    wake_receipt_headline,
)
from local_operator.harness.types import (
    FAULT_KEY,
    INTERRUPTED_FAULTS,
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentStartEvent,
    AttachmentContent,
    CompactionEndEvent,
    CompactionStartEvent,
    CustomMessage,
    DocumentContent,
    ImageContent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelChangeEvent,
    NoticeEvent,
    ReasoningDeltaEvent,
    RetryEndEvent,
    RetryStartEvent,
    SteeringDeliveredEvent,
    SubagentEndEvent,
    SubagentProgressEvent,
    SubagentStartEvent,
    SupplementProgressEvent,
    ToolCallComposeEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
)
from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
from local_operator.mobile.types import (
    PROJECTION_TRANSCRIPT_LIMIT,
    PendingAskWire,
    PendingRequest,
    SessionProjection,
    SubagentRow,
    TodoItem,
    TodoPhase,
    TranscriptEntry,
    ask_mirror_request,
)
from local_operator.monitors.spec import MONITOR_PROMPT_MESSAGE_TYPE

# The PHASE WORDS the working line is dated by, imported rather than restated:
# the fold below matches its own phase against the one the producer folded
# (``FrontendStateStore.activity_phase_clock``), so a rename in either place
# must move together or the match silently stops and every attach-time clock
# goes back to counting from the phone's arrival — the divergence
# ``session/frontend_state.py`` warns about beside its own copies.
from local_operator.session.frontend_state import (
    ACTIVITY_PHASE_COMPOSING,
    ACTIVITY_PHASE_QUEUED,
    ACTIVITY_PHASE_RESPONDING,
    ACTIVITY_PHASE_RUNNING,
    ACTIVITY_PHASE_THINKING,
)
from local_operator.session.inline_ui_text import (
    INLINE_UI_IMAGE_GRID_V1,
    INLINE_UI_V1,
    InlineUiEnvelope,
    project_inline_ui,
)
from local_operator.team_bridge.display_receipt import projected_display_receipt

if TYPE_CHECKING:
    from local_operator.session.runtime.inline_ui_egress import InlineUiEvents
    from local_operator.session.transcript import Transcript

logger = logging.getLogger(__name__)

#: The folded phases an ATTACH may adopt the producer's instant for, by NAME.
#:
#: A phase qualifies only when the producer HOLDS its instant across the events
#: the fold renders that phase for — one zero per phase, restamped only when the
#: phase is ENTERED — so a fold that reads the instant while the producer is
#: already inside the phase is reading the number the producer itself holds.
#:
#: ``responding`` and ``composing`` are those phases: the prose edge is the first
#: non-empty delta of a model call, the dictation edge is a batch's first
#: announcement (and deliberately ONE zero for the batch's whole dictation).
#: ``thinking`` does NOT qualify: the producer re-zeroes it at every provider
#: call (``message_start``), turn boundary and tool end, and every label this
#: fold derives for it comes from one of those very events — so adopting an
#: older instant there would date a phase that has just begun by a previous
#: phase's zero, the exact pairing ``FrontendStateStore.activity_phase_clock``
#: exists to prevent. ``running`` does not qualify either: its finer anchor is
#: the call (step 1) and its folded edge is the batch's FIRST call, so a
#: narrowed label would report a shed sibling's age (the TUI's D9). ``queued``
#: is never folded by the producer, so it can match nothing.
_PHASE_ANCHOR_ADOPTABLE = frozenset({ACTIVITY_PHASE_RESPONDING, ACTIVITY_PHASE_COMPOSING})

#: How much of a tool result's text the expand payload carries. The phone's
#: expanded row is a readable window, not a log file — beyond this the right
#: surface is the terminal.
TOOL_OUTPUT_TAIL_CHARS = 8_000

#: Same bound for the args side of an expanded tool row.
TOOL_ARGS_CHARS = 4_000

#: The canonical live-detail keys a tool UPDATE may carry and the phone folds
#: through onto its row verbatim (the harness lane's frozen `generate_image`
#: bag, PR #2089: the six fields, `None` when no provider supplied a value,
#: plus the producing `tool_name`). The fold is the TRANSPORT SEAM for these —
#: a producer reports them as update details, and until this allowlist the
#: update arm carried none of an update's details onto the row, so the field
#: names the card's adapter reads never reached the phone on a real stream
#: (the capture fixtures seed the fold's OUTPUT, which is why a replay could
#: look green without it). Keys outside the list are never copied, so other tools' update
#: details stay untaxed on the wire, and a key ABSENT from an update is left
#: as it was: the same "absent means absent" tolerance the card's adapter
#: renders.
LIVE_IMAGE_DETAIL_KEYS: tuple[str, ...] = (
    "tool_name",
    "stage",
    "job_id",
    "estimated_cost_usd",
    "queue_position",
    "progress_fraction",
    "log_lines",
    "error",
    "error_type",
)

#: Monitor lifecycle alert kinds that pin visible across collapsed turns (#2354).
_MONITOR_ALERT_KINDS: frozenset[str] = frozenset({"disabled", "stalled", "blind"})

_MEDIA_JOB_ID_RE = re.compile(r"\A[a-zA-Z0-9_-]+\Z")
_VIDEO_CONTENT_TYPE_RE = re.compile(r"\Avideo/[a-z0-9.+-]+\Z", re.IGNORECASE)
_VIDEO_DIGEST_RE = re.compile(r"\A[a-f0-9]{32}\Z")

_TIER3_JOB_RESULT_DETAIL_KEYS: frozenset[str] = frozenset(
    {
        "job_status",
        "label",
        "media_result",
        "job_held",
        "severity",
        "job",
        "job_id",
        "content_type",
        "material",
    }
)
_TIER3_MEDIA_TOOLS: frozenset[str] = frozenset(
    {
        "generate_video",
        "video_status",
        "generate_music",
        "modify_music",
    }
)
_TIER3_MEDIA_TOOL_DETAIL_KEYS: frozenset[str] = frozenset(
    {
        "job_id",
        "stage",
        "material",
        "state",
        "content_type",
        "__fault",
    }
)

#: How much of a subagent's launch prompt the roster row carries on the wire.
#: The list projection is a full repaint pushed ~30x/s and every subagent row
#: rides in it, so an uncapped prompt is a per-repaint tax that scales with
#: roster depth: a power-user session at 80+ subagents put ~385 KB of prompt
#: text into a single frame, pushing it toward the daemon's 1 MB control-frame
#: cap (``daemon._dial`` ``limit=1 << 20``) and risking the same wedge that
#: keeping transcripts off the wire fixed. The row only needs a preview for the
#: sheet's "Parent request" line; the FULL prompt is reachable through the child
#: transcript's launch message (resolved by ``launch_message_id``), which the
#: phone fetches lazily from the /history endpoint. This bound is generous
#: enough to read as the task while staying bounded per row.
SUBAGENT_PROMPT_PREVIEW_CHARS = 1_000

#: Preview bound for a settled child's ``result_text`` on the wire, shared by
#: the live ``SubagentEndEvent`` path, the ``set_subagent_details`` lifecycle
#: merge, and the durable rebuild so no path carries unbounded result text. A
#: 200-char preview is safe here because ``result_text`` is the child's own last
#: assistant message: it appears verbatim in the child transcript, which the
#: phone now fetches in full lazily from
#: ``/api/sessions/{sid}/agents/{job_id}/history`` — so truncating it on the
#: wire loses nothing the reader cannot recover by opening the conversation.
SUBAGENT_OUTCOME_CHARS = 200

#: Failure-tail bound for a settled child's ``error_text`` on the wire. Unlike
#: ``result_text``, ``error_text`` is ``str(exc)`` raised in the PARENT runner
#: (``session.subagent``) and is NEVER appended to the child transcript, so the
#: lazy /history fetch cannot recover it — the wire value is the ONLY copy the
#: phone's Outcome panel ever renders. It is therefore carried generously,
#: matching ``session._ROSTER_ERROR_CAP``, so a provider error or stack-trace
#: tail survives to the surface an operator opens precisely to see "what went
#: wrong". This costs almost nothing on frame size: 2000 chars across the worst
#: ~81-subagent roster is ~150 KB, well under the 1 MB control-frame cap.
SUBAGENT_ERROR_CHARS = 2_000


#: Soft cap for one serialized projection frame, applied by
#: :func:`cap_projection_frame` BEFORE the frame is written to a socket or an
#: SSE stream. The daemon's control-socket StreamReader refuses a line past
#: 1 MB (``limit=1 << 20`` in ``daemon._dial``) and drains it, so an oversized
#: push is a silently dropped repaint; a FLOOD of them (one session measured
#: 48k drops at 14% idle CPU) starves the daemon loop and stalls EVERY other
#: session's load. 700 KB keeps a generous margin under the hard limit for the
#: frame envelope and JSON escaping inflation (a payload of quotes/backslashes
#: can nearly double when escaped).
PROJECTION_FRAME_SOFT_CAP_BYTES = 700_000

#: Minimal bounds the frame cap degrades subagent text to. The cap only fires
#: past the soft cap, so these are preview lengths, not the normal ones: the
#: full prompt/result stay reachable through the child transcript's lazy
#: /history fetch, and a degraded roster row still names the child and its
#: state — the wedge alternative is no repaint at all.
FRAME_CAP_PROMPT_CHARS = 120
FRAME_CAP_RESULT_CHARS = 200
FRAME_CAP_ERROR_CHARS = 400

#: Floor for the transcript tail under the frame cap. Tier 4 halves the tail
#: toward this bound; below it the phone keeps the opening user message plus
#: the newest few rows and pages the rest from /history, which is exactly the
#: scroll contract the 80-row cap already established.
FRAME_CAP_TRANSCRIPT_FLOOR = 16

#: Per-row text bound applied by the LAST tier, once dropping details and
#: trimming the tail have not been enough. A single row can exceed the whole
#: cap on its own — a pasted file or a long tool output — and the operator's
#: real store contains 33 transcript lines over the soft cap, the largest
#: 946,552 B, so this is a reachable case rather than a theoretical one.
#: Truncating the row's TEXT is the last thing to give up because it is the
#: content the reader came for, but a dropped frame shows them nothing at all;
#: the full text remains one /history fetch away.
FRAME_CAP_ENTRY_TEXT_CHARS = 4_000

#: Hard floor the text tier walks down to when even 4,000 chars/row does not
#: fit (many rows, each individually modest). Below this a row is a stub and
#: the frame is structurally as small as this function can make it. It does NOT
#: apply to answer text: see ``FRAME_CAP_ANSWER_TEXT_KINDS``.
FRAME_CAP_ENTRY_TEXT_FLOOR = 200

#: Row kinds whose ``text`` is the READER'S ANSWER, and so the one field the
#: text tier spends LAST: ``FRAME_CAP_ENTRY_TEXT_CHARS`` is where these rows stop
#: while everything else walks down to ``FRAME_CAP_ENTRY_TEXT_FLOOR``. Only a
#: frame still over the cap after that walks the answers too (the old behaviour),
#: because a frame over the cap is dropped whole by the daemon's reader.
#:
#: WHY THEY ARE SPARED FIRST. The tier is the last one, reached only when
#: everything cheaper has been spent, and it used to apply the SAME falling
#: bound to every field of every row. Two real messages of 3,012 and 1,842
#: source characters therefore crossed to the phone as 200-character rows ending
#: in "…" — the phone's rendering matched frame for frame — and nothing could
#: get the text back: the flag is not a recovery path (its only reader, the
#: peer-cycle restore predicate, uses it to refuse a drill-in) and the row is
#: never re-fetched.
#: The walk that did it usually cannot even buy the frame it is spent for: the
#: tail is at most ``FRAME_CAP_TRANSCRIPT_FLOOR`` rows, so 4,000 ASCII chars/row
#: is ~64 KB of a 700 KB budget, and a frame still over the cap at that point is
#: over it for a reason row text cannot shrink (an unbounded sibling payload,
#: say). Non-ASCII text escapes to 6-12 bytes a character on the wire, which is
#: why the answers still walk as a last resort rather than never.
#:
#: Tool output, notices and every other kind keep the old behaviour: their text
#: is the leading line of a result that expands, while the answer is the answer.
FRAME_CAP_ANSWER_TEXT_KINDS = ("assistant", "user")

#: Bound for one roster todo's text under the frame cap. Roster todos ride the
#: wire by design and are agent-authored, so a deep roster can carry hundreds
#: of unbounded strings; a todo only has to be recognisable in a working line.
FRAME_CAP_TODO_TEXT_CHARS = 120

#: Bounds for a pending card under the frame cap. The card is never dropped —
#: it is the one thing on the phone that blocks a turn — so these are generous
#: enough to answer the question and bounded enough to fit.
FRAME_CAP_PENDING_TITLE_CHARS = 2_000
FRAME_CAP_PENDING_DETAIL_CHARS = 2_000

#: The roster fields a "derived graph" shed can take: each is a pure
#: derivation of ``parent_job_id``, which is why they can be dropped at all.
#: ``peer_ids`` is the one that actually grows the frame — it is every sibling's
#: job id, so a wide fan-out (256 children under one parent) makes every row
#: list the other 255 and the field becomes O(n^2) in roster WIDTH: measured at
#: 1,044,992 B of a 1,396,444 B frame, 74.8% of it. Their order position is
#: decided by measurement, not by rank: see ``cap_projection_frame`` tiers 2
#: and 5 — early only when the graph alone brings the frame under the cap,
#: otherwise after the cheaper transcript tiers and before row text.
FRAME_CAP_DERIVED_ROSTER_FIELDS = ("peer_ids", "child_ids", "ancestor_ids", "ancestors")

#: What a roster row keeps in the LAST tier, when even the derived graph is not
#: enough. Only identity and the parent edge stay: a viewer can still render one
#: row per child, its label, its lifecycle state, and the hierarchy it belongs
#: to, and the list is its own count. Per-child detail is fetched on demand —
#: except ``error_text``, which exists nowhere else and is lost here (see the
#: tier's own comment in ``cap_projection_frame``).
FRAME_CAP_ROSTER_IDENTITY_FIELDS = ("job_id", "label", "parent_job_id", "status")


def _stated_epoch(value: Any) -> float | None:
    """The instant a producer STATED, or ``None`` when it stated none.

    ``bool`` is excluded deliberately: it is an ``int`` in Python, so a stray
    ``True`` in an epoch field would be read as 1970-01-01 and a live call
    would report itself as 56 years old. Same guard the fold already applies
    to a persisted ``duration_s``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _phase_pair(value: Any) -> tuple[str, float | None]:
    """The ``(phase, instant)`` a probed accessor answered, or an empty pair.

    The read is PROBED, so what comes back is whatever a host chose to return:
    a reduced facade or a stand-in may answer ``None``, a shape of its own, or
    a pair it built wrongly, and unpacking that here raises at the ATTACH — off
    ``RuntimeServer._serve``, whose handler ends the runtime ("session runtime
    loop died"), or into the app's rebind, which swallows it and leaves the
    bridge silently unsubscribed. Both are worse than the answer this returns:
    an empty pair matches no phase, so an unusable accessor withholds the clock
    exactly like a session that has no fold at all.

    ``str(phase or "")`` is why a stand-in's repr cannot match: an object whose
    string is not a phase word is not equal to any phase the fold displays.
    """
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return "", None
    phase, started_at = value
    return str(phase or ""), started_at


def monotonic_from_epoch(epoch: float, *, clock: Callable[[], float] = time.monotonic) -> float:
    """A monotonic instant whose age is ``now - epoch``, for a threaded clock.

    The phone's conversion from the wall-clock stamps that travel on events and
    in the producer's folded state (``ToolExecutionStartEvent.started_at_epoch``,
    ``FrontendStateStore.activity_phase_clock``) into the monotonic clock the
    projection counts on. Conversion is AGE-ONLY and happens ONCE: everything
    that ticks afterwards counts on ``clock()``, so a system-clock adjustment or
    a DST jump after the seed cannot move a counter that is already running.
    The clamp is the same rule for an epoch in the future (a producer whose
    clock is ahead of ours means "age unknown, treat as new" rather than a
    negative elapsed time that would render as a nonsense duration).

    Deliberately a second copy of ``tui/widgets/tool_card.monotonic_from_epoch``
    rather than an import of it: that module is a Textual widget module (it
    imports ``textual.timer`` and the transcript widget) and this fold is loaded
    by the phone daemon and by an owned session's runtime, neither of which
    should pull the TUI's widget tree in to divide one number. The TUI's own
    reader takes the same route the other way — ``tui/session_presentation.py``
    carries the folded-anchor helpers and imports no phone module — so the
    duplication is the module boundary, not a missing shared home. A change to
    the arithmetic here has to be made there too; the rule is small enough that
    two spellings stay cheaper than the coupling.
    """
    return clock() - max(0.0, time.time() - epoch)


def _live_call_map(value: Any) -> dict[str, Any]:
    """The live-call map a probed accessor answered, or an empty one.

    The sibling of :func:`_phase_pair` for the other anchor this fold reads at
    attach: ``live_tool_start_epochs()`` is PROBED, so what comes back is
    whatever the host returned, and the shapes a real facade might answer instead
    of a mapping — ``None``, a bare float, a string — raise where the phase half
    now does not (``TypeError: 'x' object is not iterable``, ``ValueError:
    dictionary update sequence element #0 has length 1``). Both reads sit on the
    same unattended attach path (``RuntimeServer._serve`` ends the session on a
    raise), and "cannot say" is the answer that keeps today's behaviour.
    """
    if not isinstance(value, Mapping):
        return {}
    return {str(key): item for key, item in value.items()}


class LiveInlineUiEnvelope(InlineUiEnvelope):
    # The runtime and phone repaint paths do not necessarily produce the same prose.
    text: str


def base_inline_ui_envelope(envelope: Any) -> dict[str, Any]:
    """Remove provider cards; keep base prose, widgets and image_grid candidates.

    The daemon's cache is shared by every HTTP subscriber, so per-phone
    ``image_grid`` opt-in is applied at the SSE/history emission edge, never here.
    """
    from local_operator.session.runtime.inline_ui_egress import filter_provider_carrier

    filtered = filter_provider_carrier({"inline_ui": envelope}, capable=False)
    base = filtered.get("inline_ui")
    return base if isinstance(base, dict) else {"version": 1, "messages": {}}


def read_live_inline_ui(data: object) -> dict[str, LiveInlineUiEnvelope | None]:
    """Read the shape of the authenticated runtime's already-validated sidecar."""
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        return {}
    messages = data.get("messages")
    if not isinstance(messages, dict):
        return {}
    messages = base_inline_ui_envelope(data).get("messages", {})
    if not isinstance(messages, dict):
        return {}
    decoded: dict[str, LiveInlineUiEnvelope | None] = {}
    for message_id, envelope in messages.items():
        if not isinstance(message_id, str) or not message_id:
            continue
        if envelope is None:
            # A final event can supersede a streaming widget with plain prose.
            # Tombstones are local runtime control frames, never HTTP overlays.
            decoded[message_id] = None
            continue
        if (
            not isinstance(envelope, dict)
            or type(envelope.get("version")) is not int
            or envelope["version"] != 1
        ):
            continue
        text = envelope.get("text")
        if not isinstance(text, str):
            continue
        # A valid UTF-16 position must also fall between Unicode code points.
        # Build boundaries only for typed rows, never their unrelated prose.
        boundaries = {0}
        cursor = 0
        for character in text:
            cursor += 2 if ord(character) > 0xFFFF else 1
            boundaries.add(cursor)
        widgets = envelope.get("widgets")
        if not isinstance(widgets, list) or not widgets:
            continue
        previous = 0
        for widget in widgets:
            if (
                not isinstance(widget, dict)
                or type(offset := widget.get("offset")) is not int
                or offset < previous
                or offset not in boundaries
                or not isinstance(widget.get("payload"), dict)
            ):
                break
            # Optional `span` (image_grid fallback replacement): keep it intact on
            # the cached envelope, and only reject spans that leave the basis text
            # or split a code point.
            span = widget.get("span", 0)
            if type(span) is not int or span < 0:
                break
            end_offset = offset + span
            if end_offset not in boundaries:
                break
            previous = max(offset, end_offset)
        else:
            decoded[message_id] = cast(LiveInlineUiEnvelope, envelope)
    return decoded


def project_live_inline_ui(
    projection: SessionProjection, messages: Mapping[str, LiveInlineUiEnvelope | None]
) -> dict[str, LiveInlineUiEnvelope]:
    """Associate sidecars with visible assistant rows without mutating wire rows.

    Offsets stay relative to the unchanged runtime basis. Legacy replay can
    strip edge whitespace, but if the actual prose changed then the current
    base row wins immediately, even before a queued retraction arrives.
    """
    if not messages:
        return {}
    messages = base_inline_ui_envelope({"version": 1, "messages": dict(messages)}).get(
        "messages", {}
    )
    return {
        row.id: envelope
        for row in projection.transcript
        if row.kind == "assistant"
        and (envelope := messages.get(row.id)) is not None
        and row.text.strip() == envelope["text"].strip()
    }


def durable_inline_ui(
    rows: Iterable[TranscriptEntry], *, image_grid: bool = False
) -> dict[str, Any]:
    """Build bounded overlays for visible durable rows, using their marked source.

    ``image_grid`` opts this response into grid placements; when False, grid
    placements are filtered out while ``text`` (and row ``text``) keeps ``F``.
    """
    from local_operator.session.runtime.inline_ui_egress import (
        _attach,
        filter_image_grid,
        filter_provider_carrier,
    )

    frame: dict[str, Any] = {}
    for row in rows:
        if row.kind != "assistant" or row._inline_ui_source is None:
            continue
        projection = project_inline_ui(
            row._inline_ui_source,
            streaming=False,
            source_version=1,
            capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
        )
        _attach(frame, row.id, projection, include_text=True, image_grid=True)
    # ``frame`` is a CARRIER ({"inline_ui": envelope}) -- callers read
    # ``["inline_ui"]`` from it or merge it into a history body -- so it is
    # filtered as one. Wrapping it with ``base_inline_ui_envelope`` (which takes
    # an envelope) nested it one level too deep and silently dropped every
    # durable overlay. ``filter_image_grid`` never rewrites ``text``: a row whose
    # only placement was image_grid becomes a ``None`` entry (ignored by
    # readers, which fall back to the row's own ``F`` prose), and a row with
    # surviving base widgets keeps them at their unchanged offsets.
    clean = filter_provider_carrier(frame, capable=False)
    return filter_image_grid(clean, capable=image_grid)


def _provider_recovery_details(
    raw_text: str,
    *,
    provider_failure: Any | None = None,
    cut_off: bool = False,
    aborted: bool = False,
    allow_incident_fallback: bool = False,
) -> dict[str, Any] | None:
    """Build additive ``details.provider_recovery`` for switchable provider errors.

    Returns ``None`` for user aborts, cut-offs, invalid requests, context
    overflows, content filters, MCP errors, and non-provider notices so the
    mobile web client renders the Switch model CTA strictly from backend-owned
    structured metadata with zero prose regexes.
    """
    from local_operator.providers.failure_evidence import classify_switch_model_error

    switch_model, kind, provider = classify_switch_model_error(
        raw_text,
        provider_failure=provider_failure,
        cut_off=cut_off,
        aborted=aborted,
        allow_incident_fallback=allow_incident_fallback,
    )
    if not switch_model:
        return None
    payload: dict[str, Any] = {"switch_model": True}
    if kind:
        payload["kind"] = kind
    if provider:
        payload["provider"] = provider
    return payload


def _session_incident_details(source: Mapping[str, Any] | None, text: str) -> dict[str, Any]:
    """Derive notice ``details`` for a durable ``session_incident`` row."""
    if not isinstance(source, Mapping):
        source = {}
    category = str(source.get("category") or "").strip().lower()
    is_cut_off = (
        bool(source.get("token"))
        or text.startswith("[session interrupted")
        or category in ("interrupted", "context-length", "reasoning-echo", "mcp")
    )
    pf = source.get("provider_failure")
    raw = str(source.get("raw") or text)
    recovery = _provider_recovery_details(
        raw,
        provider_failure=pf if isinstance(pf, Mapping) else None,
        cut_off=is_cut_off,
        aborted=False,
        allow_incident_fallback=(pf is None),
    )
    if recovery is None:
        return {}
    return {
        "severity": "error",
        "provider_recovery": recovery,
    }


def _tier3_notice_recovery_details(raw_details: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve bounded recovery metadata on error notices under tier-3 capping."""
    recovery = raw_details.get("provider_recovery")
    if not isinstance(recovery, dict) or recovery.get("switch_model") is not True:
        return {}
    preserved: dict[str, Any] = {
        "provider_recovery": {
            key: value
            for key, value in recovery.items()
            if key in ("switch_model", "kind", "provider")
        }
    }
    severity = raw_details.get("severity")
    if isinstance(severity, str) and severity in ("info", "warning", "error"):
        preserved["severity"] = severity
    return preserved


def _message_text(message: AgentMessage) -> str:
    if isinstance(message, Message):
        return message.text
    if isinstance(message, CustomMessage):
        # Custom entries render their details payload's text-ish field when
        # they have one (compaction summaries, handoffs); the rest are
        # bookkeeping the transcript never showed.
        for key in ("text", "summary", "content"):
            value = message.details.get(key)
            if isinstance(value, str):
                return value
    return ""


def _bridge_receipt_line(details: Mapping[str, Any] | None) -> str:
    """Human text of an inbound Team Bridge delivery, shared by live and replay."""
    from local_operator.harness.bridge_copy import bridge_delivery_receipt_line

    return bridge_delivery_receipt_line(details)


def _bridge_summary(
    args: Mapping[str, Any], details: Mapping[str, Any] | None, *, failed: bool = False
) -> str:
    """The Team Bridge row as one line, the TUI's words plus its outcome.

    Tokens from ``harness/rows.py::bridge_row`` and copy from
    ``harness/bridge_copy.py`` — the pair the TUI card calls — so a post, a
    refusal and an inbox-only send say the same thing on both surfaces. The
    phone cell has no status cap, so the outcome word (``not posted to a
    conversation``, ``refused · code``) rides the end of the line; compacted
    to the module's 80-character row cap like every other summary.
    ``details=None`` is a call that has not returned: the running verb.
    """
    from local_operator.harness.bridge_copy import bridge_row_line

    in_thread = bool(str(args.get("thread_root_id") or "").strip())
    line = bridge_row_line(
        bridge_row(args, details),
        running=details is None,
        in_thread=in_thread,
        failed=failed,
    )
    return _compact(line, 80)


def _settled_tool_summary(
    tool_name: str, args: Mapping[str, Any], details: object, *, summary: str, failed: bool
) -> str | None:
    """A result-derived summary, or None to keep the row's existing one."""
    # An end-only row starts blank; empty args replay as the bare tool name.
    # Match Desktop's native wire names, not MCP suffixes. The phone reads
    # summary, so use its existing budget rather than duplicating path in details.
    if (
        not args
        and summary in ("", tool_name)
        and tool_name.strip().lower() in {"read", "write", "edit"}
        and isinstance(details, Mapping)
        and isinstance(path := details.get("path"), str)
        and path.strip()
    ):
        return _compact(path, 80)
    return _settled_bridge_summary(tool_name, args, details, failed=failed)


def _settled_bridge_summary(
    tool_name: str, args: Mapping[str, Any], details: object, *, failed: bool
) -> str | None:
    """The settled bridge summary, or None for any other tool (keep the row's)."""
    if tool_name != "bridge":
        return None
    return (
        _bridge_summary(args, details if isinstance(details, Mapping) else {}, failed=failed)
        or tool_name
    )


#: Opaque Team Bridge ids (conversation, message, account, endpoint). The tail
#: takes ``_`` and ``-`` too: real ids include ``acc_remote_9`` and
#: ``ep_01J-ABC``, and a ``[A-Za-z0-9]`` tail left the second half visible
#: (review round 1, R3). Kept in step with ``harness/rows.py``'s prefix tuple.
_BRIDGE_ID_RE = re.compile(r"\b(?:bcv|bcmsg|acc|ep)_[A-Za-z0-9_-]+")


def _scrub_bridge_ids(text: str) -> str:
    """``text`` with every bridge id replaced by an ellipsis, spaces tidied."""
    return " ".join(_BRIDGE_ID_RE.sub("…", text).split())


def _bridge_copy(
    row: Mapping[str, Any], args: Mapping[str, Any], details: Mapping[str, Any] | None
) -> dict[str, str]:
    """The phone's bridge strings: chip word, expansion headline and sentence.

    ``outcome`` is the short word the row's chip shows (``None`` → "" for a
    plain landed call); ``outcome_sentence`` the expanded card's full sentence.
    Every value is id-free ON THE WIRE, not just on screen: the sentence
    interpolates the tool's raw ``error``, and real refusals name the
    conversation (``team_bridge/tool.py`` ``channel_id={conversation_id}``), so
    each value is scrubbed here rather than trusting every client to do it
    (review round 1, R3 / QA Q2). ``internals`` - where ids belong - is not
    carried.
    """
    from local_operator.harness.bridge_copy import bridge_expanded, outcome_word

    expanded = bridge_expanded(row, args, details)
    return {
        "outcome": _scrub_bridge_ids(outcome_word(row) or ""),
        "headline": _scrub_bridge_ids(str(expanded.get("headline") or "")),
        "outcome_sentence": _scrub_bridge_ids(str(expanded.get("outcome") or "")),
    }


def _ask_tool_question(args: dict[str, Any]) -> str | None:
    """Choose collapsed prose only from complete, display-safe Ask arguments."""
    # Singular legacy arguments can carry privacy metadata at the top level.
    # A relay reference has no original questions to classify here.
    if args.get("relay") or ask_question_privacy([args]):
        return None
    raw = args.get("questions")
    if raw is None:
        prompt = args.get("question")
        return _compact(prompt, 80) if isinstance(prompt, str) and prompt.strip() else None
    if not isinstance(raw, (list, tuple)) or not all(isinstance(q, (str, Mapping)) for q in raw):
        # A scalar collection may already be a compacted repr. Do not parse it
        # or fall back to `question` when we cannot classify the whole Ask.
        return None
    if ask_question_privacy([q for q in raw if isinstance(q, Mapping)]):
        return None
    caption = None
    for item in raw:
        prompt = item.get("question") if isinstance(item, Mapping) else item
        if not isinstance(prompt, str):
            return None
        if caption is None and prompt.strip():
            caption = _compact(prompt, 80)
    return caption


def _set_tool_summary(entry: TranscriptEntry, tool_name: str, args: dict[str, Any]) -> None:
    if tool_name == "ask":
        caption = _ask_tool_question(args)
        entry.summary = caption or tool_name
        entry.ask_caption_safe = caption is not None
    else:
        entry.summary = _summarize_args(tool_name, args)
        entry.ask_caption_safe = None


def _summarize_args(tool_name: str, args: dict[str, Any]) -> str:
    """The one-line summary the collapsed row shows.

    Mirrors the TUI's ``_summary_from_args`` contract: the most identifying
    argument, compacted — a path, a command line, a pattern — never a dump.
    The ordering below is the TUI's priority: what a reader scans for first
    is the file or command being touched, not the options around it.
    """
    if tool_name == "sessions":
        # The same shared decision the TUI draws (`harness/rows.py` —
        # `sessions_row_summary`), so the phone and the terminal say the same
        # thing about one call; compacted to this module's uniform row cap
        # like every other summary here. The op leads on both because both
        # rows shed from the right, and the generic `op=…` fallback this
        # replaces dropped the op entirely — a `stop` and a `peek` on one
        # session painted identical rows. A degenerate call (no readable op)
        # falls back to the tool NAME, the substitution the shared contract
        # documents and the TUI's row performs — without the `or tool_name`
        # the phone painted a blank summary cell while the terminal painted
        # `sessions` for the same call (round-1 review, R2).
        return _compact(sessions_row_summary(args), 80) or tool_name
    if tool_name == "bridge":
        # Replaces the `op=… channel_id=bcv_…` dump the generic tail painted.
        # At call start the running verb; the settle arms below repaint it
        # from the result's details (`_settled_tool_summary`).
        return _bridge_summary(args, None) or tool_name
    if tool_name == "ask":
        return _ask_tool_question(args) or tool_name
    for key in ("path", "file_path", "file", "command", "pattern", "query", "url"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return _compact(value, 80)
    if args:
        first_key = next(iter(args))
        value = args[first_key]
        text = value if isinstance(value, str) else repr(value)
        return _compact(f"{first_key}={text}", 80)
    return tool_name


#: Characters of reasoning a phone transcript row holds. Bounded because the
#: row is part of the projection the phone re-renders on every repaint, and
#: reasoning is chatty (one fragment per token). Generous enough to read a
#: sentence of thinking on a phone screen, far short of a whole phase.
REASONING_PREVIEW_CHARS = 600


def _reasoning_tail(text: str, limit: int = REASONING_PREVIEW_CHARS) -> str:
    """Length-bound reasoning text, keeping the NEWEST end.

    ``_compact`` keeps the HEAD, which is right for a prompt preview and wrong
    here: reasoning streams, so what a reader wants is what the model is
    thinking NOW. The bound matters because this row rides the whole projection
    on every repaint — a phone session that reasoned for a minute would
    otherwise re-send its entire thought per frame.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return "…" + collapsed[-(limit - 1) :]


#: The phone's own cap on a notice row's text. Named because TWO callers have to
#: agree on it now: the shared held-delivery decision reserves the marker's room
#: against it, and this fold applies it to the composed result (design round 3,
#: D15). A second literal would let the two drift and cut the sentence away again.
_NOTICE_CHARS = 400


def _compact(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _media_job_id(value: Any) -> str | None:
    return value if isinstance(value, str) and _MEDIA_JOB_ID_RE.match(value) else None


def _video_digest(source: Mapping[str, Any]) -> str | None:
    digest = source.get("digest")
    if isinstance(digest, str) and _VIDEO_DIGEST_RE.match(digest):
        return digest
    digests = source.get("digests")
    if isinstance(digests, list):
        for item in digests:
            if isinstance(item, str) and _VIDEO_DIGEST_RE.match(item):
                return item
    return None


def _has_progress_details_discriminator(details: Any) -> bool:
    """Port of Desktop ``tool-row-model.ts::progressDetailsFrom`` discriminator gate."""
    if not isinstance(details, Mapping):
        return False
    if any(
        key in details for key in ("stage", "error_type", "billing_basis", "settled", "artifacts")
    ):
        return True
    total = details.get("total")
    item = details.get("item")
    return (
        isinstance(total, (int, float))
        and not isinstance(total, bool)
        and isinstance(item, (int, float))
        and not isinstance(item, bool)
    )


def _is_music_receipt_details(source: Any) -> bool:
    return (
        isinstance(source, Mapping)
        and source.get("material") == "music"
        and isinstance(source.get("tracks"), list)
    )


def _is_video_receipt_details(source: Any) -> bool:
    """Exact Desktop ``transcript-reducer.ts::videoReceiptOf`` structural gate."""
    if not isinstance(source, Mapping):
        return False
    raw_job = source.get("job")
    job = _media_job_id(raw_job if raw_job is not None else source.get("job_id"))
    if (
        not job
        or not _media_job_id(source.get("job_id"))
        or not isinstance(source.get("content_type"), str)
        or not _VIDEO_CONTENT_TYPE_RE.match(source["content_type"])
        or (source.get("media_result") is not True and _media_job_id(raw_job) is None)
        or ("material" in source and source["material"] != "video")
    ):
        return False
    return True


def _has_media_job_result_receipt(source: Mapping[str, Any] | None) -> bool:
    return _is_music_receipt_details(source) or _is_video_receipt_details(source)


def _job_result_display(
    details: Any, *, projected: bool = False
) -> Literal["hidden", "warning", "result"]:
    """Only media and pauses need their payload. Never parse a report preview.

    An older runtime may already have reduced a hold to a severity or validated
    a music receipt and discarded its track list.
    """
    if isinstance(details, Mapping):
        if (
            details.get("job_status") == "paused"
            or details.get("media_result") is True
            or _has_media_job_result_receipt(details)
            or (projected and details.get("material") == "music")
        ):
            return "result"
        if details.get("held") is True or (
            projected and (details.get("job_held") is True or details.get("severity") == "warning")
        ):
            return "warning"
    return "hidden"


def _held_job_warning() -> tuple[str, dict[str, Any]]:
    # Ask the shared formatter for its marker and severity alone. Neither the
    # report nor its label (often the command itself) belongs on the phone.
    warning = held_delivery_notice({"held": True})
    assert warning is not None
    return warning[0], {"severity": warning[1], "job_held": True}


def _video_status_result_details(raw: Any) -> dict[str, Any] | None:
    """Bounded allowlist matching Desktop ``tool-result-details.ts::videoStatusDetails``.

    Never retains signed URLs, provider payloads, or arbitrary logs.
    """
    if (
        not isinstance(raw, Mapping)
        or raw.get("__fault")
        or ("material" in raw and raw["material"] != "video")
    ):
        return None
    direct = raw.get("state") is None and raw.get("job_id") is None
    job = _media_job_id(raw.get("job") if direct else raw.get("job_id"))
    if not job or (raw.get("job") is not None and raw.get("job") != job):
        return None
    state = raw.get("state")
    if state == "running":
        out: dict[str, Any] = {"job_id": job, "state": "running"}
        watcher = _media_job_id(raw.get("watcher_job_id"))
        if watcher and watcher != job:
            out["watcher_job_id"] = watcher
        return out
    if state in ("failed", "cancelled"):
        return {"job_id": job, "state": state}
    if not direct and state != "completed":
        return None
    ct = raw.get("content_type")
    if not isinstance(ct, str) or not _VIDEO_CONTENT_TYPE_RE.match(ct):
        return None
    out = {
        "job_id": job,
        "state": "completed",
        "content_type": ct,
    }
    digest = _video_digest(raw)
    if digest is not None:
        out["digest"] = digest
    dur = raw.get("duration_s")
    if isinstance(dur, (int, float)) and not isinstance(dur, bool) and math.isfinite(dur):
        out["duration_s"] = dur
    cost = raw.get("cost_usd")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost):
        out["cost_usd"] = cost
    basis = raw.get("billing_basis")
    if basis in ("billed", "estimated"):
        out["billing_basis"] = basis
    return out


def _monitor_prompt_details(source: Mapping[str, Any] | None) -> dict[str, Any]:
    """Project only producer-typed monitor alert kind and sanitized monitor name."""
    if not isinstance(source, Mapping):
        return {}
    details: dict[str, Any] = {}
    kind = source.get("kind")
    if isinstance(kind, str) and kind in _MONITOR_ALERT_KINDS:
        details["kind"] = kind
    name = source.get("name")
    if isinstance(name, str):
        safe_name = sanitize_prompt_line(name, limit=_NOTICE_CHARS)
        if safe_name:
            details["name"] = safe_name
    return details


def _job_result_notice(text: str, source: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Project only the display facts the producer stamped, never parse the preview."""
    if _job_result_display(source) == "warning":
        return _held_job_warning()
    details: dict[str, Any] = {}
    status = source.get("job_status")
    if isinstance(status, str) and status in JOB_RESULT_STATUSES:
        details["job_status"] = status
        label = source.get("label")
        if isinstance(label, str):
            safe_label = sanitize_prompt_line(label, limit=_NOTICE_CHARS)
            if safe_label:
                details["label"] = safe_label
    if source.get("media_result") is True:
        details["media_result"] = True
    if _is_music_receipt_details(source):
        details["material"] = "music"
    elif _is_video_receipt_details(source):
        job = _media_job_id(source.get("job"))
        if job is not None:
            details["job"] = job
        job_id = _media_job_id(source.get("job_id"))
        if job_id is not None:
            details["job_id"] = job_id
        details["content_type"] = source["content_type"]
        if source.get("material") == "video":
            details["material"] = "video"
    # Reserve room for the existing held marker before the preview cap.
    held = held_delivery_notice(source, report_budget=_NOTICE_CHARS)
    if held is not None:
        text, details["severity"] = held
        # The wire can cap text again; the warning suffix alone cannot mark a hold.
        details["job_held"] = True
    return text, details


def _compact_multiline(text: str, limit: int) -> str:
    """Length-bound ``text`` while preserving its line structure.

    ``_compact`` flattens ALL whitespace (``text.split()`` splits on newlines
    too), which is right for a one-line preview like a prompt or a tool summary
    but destroys a multi-line handoff or a stack trace \u2014 exactly the outcome
    fields (``result_text``/``error_text``) a reader most wants readable on the
    failure path. This variant collapses only intra-line runs of spaces/tabs and
    trims trailing blank lines, so a traceback stays legible line-by-line, then
    applies the same character cap.
    """
    # Collapse spaces/tabs within each line but keep the line breaks between them.
    lines = [" ".join(line.split()) for line in text.splitlines()]
    collapsed = "\n".join(lines).strip("\n")
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _image_refs(message: AgentMessage) -> list[dict[str, Any]]:
    """Lightweight references to a message's image blocks — index + mime,
    never the bytes. The phone fetches the pixels lazily from the image
    endpoint (see daemon.api_session_image), which reads them back out of the
    on-disk transcript by the same index. Carrying only the reference keeps a
    per-token projection repaint from re-sending megabytes of base64.

    A block with an empty ``data`` (an attachment reference that no longer
    resolves) is still listed: the endpoint degrades it to a broken-image
    marker, which is more honest than silently dropping the attachment row.

    TWO BLOCK SHAPES COUNT, on one shared index: an inline ``ImageContent``
    (a paste, a screenshot the model reads) and an output artifact of kind
    ``image`` (``AttachmentContent``), whose bytes live in the attachment
    store rather than in ``data``. ``daemon._image_bytes`` walks the same
    pair — the index is the whole contract between producer and consumer, so
    both sides change together or not at all. Artifacts of other kinds do NOT
    count HERE: a video artifact rides its own parallel family
    (``_video_refs_for_content`` / ``daemon._attachment_bytes(kind="video")``)
    with its own index space, and counting one here would shift every later
    image index onto the wrong bytes.
    """
    content = getattr(message, "content", None)
    return _image_refs_for_content(
        content if isinstance(content, list) else None,
        answer=isinstance(message, Message) and message.role == "assistant",
    )


def _answer_image_refs(message: Message, transcript: Any) -> list[dict[str, Any]]:
    # A fresh owner attach seeds from Session.history(), whose in-memory tail
    # can be ahead of disk. The bound owner's journal has an O(1) committed-ID
    # check. Cold replay reads the journal itself and needs no second lookup.
    # Tool-calling narration is not an answer. Keep ordinary inline images
    # and their original endpoint indices, but withhold the citation gallery.
    refs = (
        _image_refs_for_content(message.content, inline_only=True)
        if message.tool_calls
        else _image_refs(message)
    )
    if refs:
        has_entry = getattr(transcript, "has_entry", None)
        if has_entry is not None and not has_entry(message.id):
            return []
    return refs


def _image_refs_for_content(
    content: list[Any] | None, *, answer: bool = False, inline_only: bool = False
) -> list[dict[str, Any]]:
    """The walk both carriers share — a message's blocks or a result's blocks.

    Split out because a LIVE ``ToolExecutionEndEvent`` hands this fold a
    ``ToolResult``, not a ``Message``: both carry ``content`` lists with the
    same two image shapes, and the index emitted here must be the one
    ``daemon._image_bytes`` resolves against, so the walk exists once.
    """
    if not content:
        return []
    refs: list[dict[str, Any]] = []
    # ``index`` counts IMAGE blocks only (a text caption does not shift it),
    # which is exactly what the image endpoint's _image_bytes indexes by.
    image_index = 0
    for block in content:
        if isinstance(block, ImageContent):
            refs.append({"index": image_index, "mime_type": block.mime_type or "image/png"})
            image_index += 1
        elif isinstance(block, AttachmentContent) and block.kind == "image":
            if inline_only:
                image_index += 1
                continue
            refs.append({"index": image_index, "mime_type": block.content_type or "image/png"})
            # Only answer artifacts carry public citation labels; never expose
            # user or tool filenames as a side effect of naming photos.
            if answer and block.name:
                refs[-1]["name"] = block.name
            image_index += 1
    return refs


def _file_refs_for_content(content: list[Any] | None) -> list[dict[str, Any]]:
    """Retained documents, never origin paths or inline document bytes.

    The family index is also the owner media reader's index. Adding these facts
    to both durable and live folds makes an existing remote PDF discoverable
    without pretending the phone can upload a document across the mesh.
    """
    refs: list[dict[str, Any]] = []
    for block in content or []:
        if isinstance(block, DocumentContent):
            size = block.bytes
            if not size and block.data:
                size = len(block.data) // 4 * 3 - (
                    2 if block.data.endswith("==") else 1 if block.data.endswith("=") else 0
                )
            refs.append(
                {
                    "index": len(refs),
                    "filename": block.filename,
                    "mime_type": block.mime_type,
                    "bytes": size,
                }
            )
    return refs


def _file_refs(message: AgentMessage) -> list[dict[str, Any]]:
    content = getattr(message, "content", None)
    return _file_refs_for_content(content if isinstance(content, list) else None)


def _video_refs(message: AgentMessage) -> list[dict[str, Any]]:
    """Video artifact references on a transcript message — the parallel
    family to :func:`_image_refs`, never folded into it.

    The row carries only ``{index, mime_type, duration_s?}``; the bytes come
    from the Range-capable attachment route
    (``/api/sessions/{pid}/attachment?entry=<id>&i=<index>&kind=video``),
    which phone Safari needs because it will not play a <video> served as a
    full-body 200.
    """
    content = getattr(message, "content", None)
    return _video_refs_for_content(content if isinstance(content, list) else None)


def _video_refs_for_content(content: list[Any] | None) -> list[dict[str, Any]]:
    """The video family's walk — ``daemon._attachment_bytes(kind="video")``
    was built to resolve exactly this walk, one index space per family.

    Only store-backed ``AttachmentContent`` blocks of kind ``video`` count:
    the vocabulary has no inline video block, a video artifact carries a
    digest rather than bytes, and the entry id plus this index is the
    entire reference. ``duration_s`` rides when the artifact carried one —
    the player does not need it, but the ref is the row's whole account of
    the artifact and a later surface may.
    """
    if not content:
        return []
    refs: list[dict[str, Any]] = []
    video_index = 0
    for block in content:
        if isinstance(block, AttachmentContent) and block.kind == "video":
            ref: dict[str, Any] = {
                "index": video_index,
                "mime_type": block.content_type or "video/mp4",
            }
            if block.duration_s is not None:
                ref["duration_s"] = block.duration_s
            refs.append(ref)
            video_index += 1
    return refs


def _tool_row_details(
    args: dict[str, Any],
    output: str,
    result_details: dict[str, Any] | None,
    *,
    tool_name: str = "",
) -> dict[str, Any]:
    """The expand-on-tap payload for a settled tool row.

    Shared by the history fold and :meth:`ProjectionFold._tool_details` so a
    replayed row expands to exactly what the live one did. The caps are the
    wire budget's, not a display choice: this payload is re-sent on every
    projection repaint.
    """
    details: dict[str, Any] = {}
    if args:
        details["args"] = {k: _compact(str(v), TOOL_ARGS_CHARS) for k, v in args.items()}
        if tool_name == "todo":
            # Phase selectors are exact, including surrounding whitespace. A
            # clipped selector might itself name another group, so explicitly
            # distinguish the audit preview from a replayable phase name.
            phase = args.get("phase")
            if isinstance(phase, str):
                if len(phase) > TOOL_ARGS_CHARS:
                    phase = phase[: TOOL_ARGS_CHARS - 1] + "…"
                    details["todo_phase_truncated"] = True
                details["args"]["phase"] = phase
            # Keep the args map string-valued for older readers, but use JSON
            # rather than Python repr for replayable lists. Exact title matching
            # needs internal whitespace; a cut JSON value is deliberately invalid.
            for key in ("items", "phases"):
                value = args.get(key)
                if isinstance(value, list):
                    encoded = json.dumps(
                        value, ensure_ascii=False, separators=(",", ":"), default=str
                    )
                    details["args"][key] = (
                        encoded
                        if len(encoded) <= TOOL_ARGS_CHARS
                        else encoded[: TOOL_ARGS_CHARS - 1] + "…"
                    )
        if tool_name == "bridge":
            # The phone renders a bridge message's body as MARKDOWN, and
            # ``_compact`` flattens every newline - a list or a paragraph break
            # became one run-on line. Same character cap, line structure kept.
            for key in ("body", "text"):
                value = args.get(key)
                if isinstance(value, str):
                    details["args"][key] = _compact_multiline(value, TOOL_ARGS_CHARS)
    if output:
        details["output"] = output[-TOOL_OUTPUT_TAIL_CHARS:]
    if result_details:
        # Diff payloads ride through whole — the expanded row renders the
        # coloured unified diff from them. ``diff_truncated_rows`` is the
        # producer's count of rows the stored diff omits (``_diff_details``'s
        # caps), so a renderer can say the record is partial.
        for key in (
            "diff",
            "diff_truncated_rows",
            # The content-free full-diff descriptor (``tools/diff_archive``):
            # lets the phone say the complete diff WAS captured (or why not)
            # instead of reading a partial preview as the whole record.
            "diff_full",
            "added",
            "removed",
            "lines_added",
            "lines_removed",
        ):
            if key in result_details:
                details[key] = result_details[key]
        # THE SETTLE PATH CARRIES THE CANONICAL BAG TOO (review round 1, F1).
        # This function REPLACES the row's details at settle, so the live
        # update pass-through (``LIVE_IMAGE_DETAIL_KEYS``) is discarded here
        # — and without this read the card's settle arms (a landed cancel's
        # ``stage``, the ``media_already_completed`` conflict) are unreachable
        # on a real stream: the capture fixtures seed THIS function's output,
        # so they cannot see the drop. Same tolerance as the update arm —
        # present-key verbatim (`None` included), absent key not written —
        # which also keeps live and replayed rows identical: updates are
        # live-only, so a replayed row could never reproduce a retained live
        # value.
        if tool_name == "video_status":
            vs = _video_status_result_details(result_details)
            if vs:
                details.update(vs)
        elif tool_name in ("generate_image", "generate_video") and result_details.get("__fault"):
            # Match Desktop `tool-result-details.ts::preferToolResultDetails` and
            # `videoJobIdOf`: a faulted generation call must never forward a stale
            # queued `stage`/`job_id` without its `__fault` marker; keep only a
            # bounded string `__fault` so detached-job checks stay closed.
            fault = result_details.get("__fault")
            if isinstance(fault, str):
                details["__fault"] = _compact(fault, _NOTICE_CHARS)
        else:
            is_music_tool = tool_name in ("generate_music", "modify_music")
            music_has_progress = (
                _has_progress_details_discriminator(result_details) if is_music_tool else True
            )
            for key in LIVE_IMAGE_DETAIL_KEYS:
                if key == "job_id" and is_music_tool and not music_has_progress:
                    continue
                if key in result_details:
                    details[key] = result_details[key]
            if is_music_tool and music_has_progress and result_details.get("material") == "music":
                details["material"] = "music"
    if tool_name == "bridge":
        # The Team Bridge row's FACTS, decided once in ``harness/rows.py`` so
        # the phone, desktop and TUI agree on what a call did. The generic
        # args view cannot say it: an inbox-only ``send`` looks like any
        # landed call, and the most visible token in the args is a ``bcv_``
        # id. Computed from the UNCAPPED args and the full result details
        # (not the ``TOOL_ARGS_CHARS``-compacted copy above), because the
        # outcome reads result fields the compacted args never had. Small and
        # id-free by contract, so it is cheap to re-send on every repaint; a
        # frame-pressure tier that sheds ``details`` sheds it too, and the row
        # falls back to its summary alone.
        row = bridge_row(args, result_details)
        details["bridge_row"] = row
        # The WORDS ride beside the tokens, rendered here by the same
        # ``harness/bridge_copy.py`` the TUI card and this module's summary
        # call (``wire.tool_rows.bridge``, the daemon's locale). The phone
        # paints them verbatim instead of minting a parallel ``relay.*`` copy
        # of one decision: three surfaces, one translation. ``internals`` stay
        # behind - the expansion's generic args block already holds what the
        # operator debugging a call needs, and ids must not lead anything.
        details["bridge_copy"] = _bridge_copy(row, args, result_details)
    return details


def _diff_counts(details: dict[str, Any] | None) -> tuple[int, int]:
    """Green/red counts from a tool result's details, when the tool reported
    them (write/edit do). Zeroes, not guesses, everywhere else."""
    if not details:
        return 0, 0
    added = details.get("added") or details.get("lines_added") or 0
    removed = details.get("removed") or details.get("lines_removed") or 0
    try:
        return int(added), int(removed)
    except (TypeError, ValueError):
        return 0, 0


def _frame_bytes(data: dict[str, Any]) -> int:
    return len(json.dumps(data).encode("utf-8"))


def _subtree_bytes(value: Any) -> int:
    """The wire size of ONE edited subtree, for incremental accounting.

    ``_frame_bytes`` measures the WHOLE frame, and the degradation cascade used
    to call it after every tier — a full ``json.dumps`` of a payload that can
    sit near the 1 MB wire cap, up to eleven times per push. That is the cost
    this module's cascade now avoids: a tier that edits one list computes the
    size of THAT list and adjusts a running total, so the frame is dumped once
    on entry and once at the closing correctness check.

    Encoding is the same one ``_frame_bytes`` uses (``json.dumps`` defaults to
    ``ensure_ascii=True``), so a subtree's measured size is exactly the bytes it
    contributes to the frame's own serialisation — the accounting cannot drift
    from the measurement it is standing in for.
    """
    return len(json.dumps(value).encode("utf-8"))


#: Worst-case wire bytes per NON-ASCII character. ``_frame_bytes`` measures
#: ``json.dumps(...).encode("utf-8")`` and ``json.dumps`` defaults to
#: ``ensure_ascii=True``, so the wire never sees UTF-8 for these — it sees
#: ASCII escapes. Measured, per character:
#:
#:     'a'              -> 1 byte
#:     'é' / 'д' / '中'  -> 6 bytes   (\uXXXX)
#:     astral emoji     -> 12 bytes  (surrogate pair, \uXXXX\uXXXX)
#:
#: This is why counting CHARACTERS — or even UTF-8 bytes, which stops at 8x for
#: an emoji — under-counts the wire and let an oversized frame past the gate as
#: "not degraded". 12 is the true ceiling, so charging it can only ever
#: OVER-estimate, which is the safe direction for a gate that decides whether
#: to skip the real measurement: over-estimating forces a measurement that is
#: always correct, under-estimating drops a repaint in silence.
_WIRE_BYTES_PER_NON_ASCII_CHAR = 12

#: ASCII characters the serializer does NOT pass through 1:1. Quote and
#: backslash become two bytes; the C0 controls become six (``\u0007``), except
#: the five with short forms (``\n``, ``\t``, ``\r``, ``\b``, ``\f``) which
#: become two. Charging the 6-byte ceiling for every one of them is exact
#: enough and costs one ``str.count`` per class — both are C-level scans.
#:
#: Counting them rather than multiplying the whole string by a ceiling matters:
#: a flat 6x charge stopped an ordinary 140 KB English chat frame from taking
#: the cheap path at all, which is the hot repaint A7 exists to keep cheap.
_WIRE_ESCAPE_TWO_BYTE = '"\\'
_WIRE_ESCAPE_SIX_BYTE_CEILING = 6

#: Deletion table for :meth:`str.translate` holding every ASCII codepoint the
#: serializer escapes. Counting them as ``len(s) - len(s.translate(table))`` is
#: one C-level pass; the obvious Python generator over the string measured
#: 1,840 us across an 80-row frame against 152 us to serialize the whole thing,
#: i.e. it made the "cheap" estimate 12x more expensive than the work it
#: exists to avoid.
_WIRE_ESCAPED_ASCII = {
    ord(char): None for char in ('"', "\\", *(chr(i) for i in range(0x20)), "\x7f")
}


def _wire_charge(text: str) -> int:
    """Upper bound on the bytes ``text`` will occupy on the wire.

    ``str.isascii()`` is a single C-level scan with no allocation, so the
    overwhelmingly common all-ASCII field costs one branch plus its own
    length and the cheap path stays cheap (measured: 1.9 us across an 80-row
    frame, against 1.4 us for a bare ``len()`` sum). Non-ASCII text is charged
    the ceiling rather than measured exactly, because an exact per-field
    ``json.dumps`` costs 130 us across that same frame against 167 us to
    measure the WHOLE frame properly — exactness here would buy nothing over
    just doing the real thing.
    """
    if not text.isascii():
        return len(text) * _WIRE_BYTES_PER_NON_ASCII_CHAR
    # All-ASCII: one byte each, plus the extra bytes the escaped ones cost.
    # Quotes and backslashes take one extra byte; any control character is
    # charged the 6-byte ceiling, so \n (really 2) is over-charged by 4 — the
    # safe direction, and cheap enough that exactness buys nothing.
    escaped = len(text) - len(text.translate(_WIRE_ESCAPED_ASCII))
    return len(text) + escaped * (_WIRE_ESCAPE_SIX_BYTE_CEILING - 1)


#: Safety margin on the cheap size estimate, covering the fixed frame envelope
#: and the per-field quoting the estimate does not model. The CHARACTER->byte
#: inflation is charged exactly by :func:`_wire_charge`, not smuggled in here:
#: a divisor cannot absorb a 12x term (see that function).
_FRAME_CHEAP_PROXY_DIVISOR = 3

#: Per-row charge for the JSON envelope a transcript row carries regardless of
#: its text (keys, numeric fields, booleans). Without it the estimate
#: under-counts a frame made of many SHORT rows — measured 3.5x under on a
#: 90-row roster. Derived from the empty serialized size of the dataclass.
_FRAME_ROW_ENVELOPE_BYTES = 400

#: Transcript rows the STRUCTURAL gate will vouch for without measuring. A
#: frame of this many rows cannot approach the cap once each row is charged
#: the envelope above and its own text.
_FRAME_CHEAP_PROXY_MAX_ROWS = 120


def _frame_skips_measurement(projection: SessionProjection) -> bool:
    """Whether this projection is STRUCTURALLY too simple to need measuring.

    The gate is deliberately structural rather than exhaustive, and that
    choice is the whole point. An earlier revision summed every text field it
    knew about and skipped the measurement whenever the sum cleared a margin —
    which silently reintroduced the oversized-frame defect this cap exists to
    stop, because it did not know about the fields that actually grow: a
    subagent's ``todos`` (kept on the wire BY DESIGN by
    ``set_subagent_hydrated_details``, agent-authored and unbounded), a
    subagent's ``transcript``, and ``projection.pending``. Measured on the real
    shape: 80 children x 25 todos x 600 chars estimated 40,860 bytes against a
    real 1,331,102 — returned as "not degraded", so neither the registrant's
    warning nor the tier-4 warning fired and the daemon's 1 MB reader dropped
    the frame in silence.

    An exhaustive estimate is only correct until someone adds a field, and its
    failure mode is silent over-cap frames. So the gate asks a question that
    stays true as the payload evolves: does this projection have any of the
    parts that can grow without bound? A roster, a pending card, or more than
    a screenful of rows all mean "measure it". Anything added to those
    structures in future is covered automatically, because their mere presence
    already forces the measurement — the gate fails CLOSED.

    What remains is still the overwhelmingly common repaint: an ordinary
    conversation with no children and nothing waiting on the user.
    """
    if projection.subagents or projection.pending is not None:
        return False
    if projection.asks:
        # The ask list is one more part that GROWS with use — a question carries
        # its full option text, and the fold caps it at PROJECTION_CAP rather
        # than at a wire size — so its mere presence means "measure it", exactly
        # like the roster and the pending card above. Failing closed is what
        # keeps a future field on those rows covered without an edit here.
        return False
    if len(projection.transcript) > _FRAME_CHEAP_PROXY_MAX_ROWS:
        return False
    # Rows are bounded in COUNT above; bound them in SIZE here so one pasted
    # file cannot ride through. Only the fields a row can grow without bound
    # are summed, because the row count is already capped.
    #
    # Every text field goes through _wire_charge, never bare len(): the wire
    # charges BYTES and json.dumps escapes non-ASCII, so a character sum
    # under-counted a CJK or emoji frame by 6-12x and vouched for a payload
    # the socket then dropped in silence. Ordinary Chinese, Japanese, Russian
    # or accented French prose is on that curve — this was never exotic input.
    budget = PROJECTION_FRAME_SOFT_CAP_BYTES // _FRAME_CHEAP_PROXY_DIVISOR
    total = 0
    for entry in projection.transcript:
        total += _FRAME_ROW_ENVELOPE_BYTES
        total += _wire_charge(entry.text) + _wire_charge(entry.summary)
        total += _wire_charge(entry.error) + _wire_charge(entry.tool_name)
        total += _wire_charge(entry.tool_call_id) + _wire_charge(entry.intent)
        total += sum(_wire_charge(str(ref)) for ref in entry.images)
        total += sum(_wire_charge(str(ref)) for ref in entry.videos)
        for value in entry.details.values():
            total += _wire_charge(str(value))
        if total > budget:
            return False
    for phase in projection.todos:
        total += _wire_charge(phase.name) + _FRAME_ROW_ENVELOPE_BYTES
        for item in phase.items:
            total += _wire_charge(item.text) + _wire_charge(item.reason)
            total += _FRAME_ROW_ENVELOPE_BYTES
        if total > budget:
            return False
    return total <= budget


#: One frame-cap memo entry: the SOURCE object (held strongly, so an identity
#: match cannot be fooled by ``id`` reuse), the cap it was taken at, the
#: normalizer that produced it, and the value. See :func:`_frame_capped`.
_FrameCapEntry = tuple[str, int, Callable[[str, int], str], str]


def _frame_capped(
    row_memo: dict[Any, _FrameCapEntry],
    key: Any,
    source: str,
    limit: int,
    normalizer: Callable[[str, int], str],
) -> str:
    """``normalizer(source, limit)``, reused when that source object did not change.

    WHY. ``_compact``/``_compact_multiline`` walk the WHOLE source
    (``" ".join(text.split())``) even when the cap keeps a fraction of it, and
    the tiers below run on EVERY repaint that is over the soft cap, ~30x/s
    while a turn streams. Measured on this fold at N=256 with a hydrated
    roster: 13,824 normalizer calls scanning 3.56 MB per frame, and the frame
    after it scanned all of it again for the same answer. Those frames come
    off ONE retained projection object, which is what makes a memo possible at
    all.

    WHY IDENTITY, NOT EQUALITY. ``to_json`` is ``asdict``, and ``deepcopy``
    leaves an atomic ``str`` alone, so the source reaching the tiers IS the
    row's own string object until that field is reassigned — while an
    equality/hash pass over a multi-KB preview would cost the very walk this
    avoids. The entry therefore holds the source strongly and compares with
    ``is``: a recycled ``id()`` can never produce a wrong hit, and a
    distinct-but-equal string is treated as new work, which is the safe
    direction. ``limit`` and ``normalizer`` ride in the entry because one
    source can be capped differently by different callers (this cap vs the
    fold's own) and a monkeypatched normalizer must not read a stale value.

    ``row_memo`` is ONE roster row's slice of the memo (see
    :func:`_frame_cap_row_memo`), which is what keeps pruning proportional to
    the roster instead of to every cached string. ``key`` names the slot — the
    field for a row's own text, the field plus item indices for a todo — and it
    is only ever read THROUGH the guard above, so two callers cannot collide
    into a wrong value: a stale or shared slot can only cost recomputation.

    Nothing on this path holds a lock, and that is deliberate rather than
    assumed. Installing an entry is ONE assignment, so a concurrent reader sees
    the whole tuple or no entry at all, and the guard above validates it before
    use — the entry itself needs no lock. The get-then-create in
    :func:`_frame_cap_row_memo` is NOT atomic, so two threads capping one
    projection can install two different dicts for the same row and silently
    discard one of them; the cost is that the discarded entries are recomputed,
    and no wrong value can come of it (a lost entry means a miss, and a miss
    means the normalizer runs). A lock there would sit on the per-row hot path
    to buy back work that costs one normalizer call.

    The published bytes are unchanged BY CONSTRUCTION, not by an invariant
    about the callers: a hit returns exactly what ``normalizer(source, limit)``
    produced for this same object, so the tier that skips work and the tier
    that does it emit identical frames (pinned as a whole-frame digest in
    ``tests/unit/mobile/test_projection.py``).
    """
    cached = row_memo.get(key)
    if cached is not None:
        cached_source, cached_limit, cached_mode, capped = cached
        if cached_source is source and cached_limit == limit and cached_mode is normalizer:
            return capped
    capped = normalizer(source, limit)
    row_memo[key] = (source, limit, normalizer, capped)
    return capped


#: The preview slots tier 1 asks for on every published roster row, and the
#: family a todo item's two slots are keyed in. Named rather than inlined so the
#: reconcile below and the tier loops cannot drift apart on what a row holds.
_FRAME_CAP_PREVIEW_KEYS: tuple[str, ...] = ("prompt", "result_text", "error_text")


def _frame_cap_todo_item_count(row: Mapping[str, Any]) -> int:
    """How many todo items this frame's copy of a roster row carries."""
    return sum(len(phase.get("items") or []) for phase in (row.get("todos") or []))


def _frame_cap_row_memo(projection: SessionProjection, row_id: str) -> dict[Any, _FrameCapEntry]:
    """One roster row's slot in the projection's re-cap memo, created on demand.

    The memo is slotted BY ROW so that pruning stays proportional to the roster
    (one delete per departed child) rather than to every cached string — a flat
    memo made the liveness sweep itself the per-frame cost this change exists
    to remove.

    WHAT BOUNDS IT, EXACTLY. :func:`_reconcile_frame_cap_memo` runs on every
    frame this module publishes, before the size check and before any tier —
    not on the over-cap path only, which is what review round 1 measured
    (R1-1): a roster shrinking 32 -> 3 rows while the frame fell UNDER the cap
    ran no tier, so a release that waited for the tiers left every departed
    row's slots pinned. Once that pass has run, two things are true of the memo
    rather than merely expected of it: its keys are the roster that frame
    carried, and a live row holds at most ``previews + 4 x`` the todo items that
    frame carried for it (the UNION of those, for rows sharing one slot).

    WHY ``4 x`` AND NOT ``2 x``. The sweep is measured BEFORE the tiers, against
    the shape the row is publishing, so a row whose item COUNT is unchanged and
    whose ``(phase, item)`` POSITIONS moved passes that comparison and then adds
    the new positions' keys once the tiers run. That is a phase reshape — six
    items as ``[6]`` republished as ``[3, 3]`` — and it is the frame the tighter
    claim did not hold on (review round 2 on this PR, R2-2). Measured in slots
    for one row, on this file's own roster fixture (six items, so ``previews +
    2 x`` is 15 and ``previews + 4 x`` is 27): ``[6] -> [6]`` stays ``15 -> 15``,
    ``[6] -> [3, 3]`` goes ``15 -> 21``, and the envelope is ATTAINED rather
    than merely allowed — ``[6] -> [0, 6]`` gives ``15 -> 27``, because a
    leading empty phase is published rather than merged away and no old position
    survives. Every one of those settles to ``15`` on the NEXT frame, which is
    the sweep doing its work: the peak is one frame wide, nothing accumulates,
    and that is why the bound is stated here rather than enforced in the code —
    enforcing it means sweeping every row's slots on every repaint, which is the
    per-frame cost this memo exists to remove.

    ``row_id`` is ``str(row.get("job_id") or "")``, so rows that reach the cap
    WITHOUT a ``job_id`` all share the ``""`` slot. That costs reuse — the
    slots churn between those rows, and each churn is a recompute — and never
    correctness: the entry is validated by source object, limit and normalizer
    before it is used, so a shared slot can miss but cannot publish another
    row's text (QA round 1, Q-2: 16 such rows, 359 calls / 329 hits, every row's
    published text its own).
    """
    memo = projection._frame_cap_memo
    row_memo = memo.get(row_id)
    if row_memo is None:
        row_memo = {}
        memo[row_id] = row_memo
    return row_memo


def _reconcile_frame_cap_memo(
    projection: SessionProjection, rows: Sequence[Mapping[str, Any]]
) -> None:
    """Bound the memo by the roster — and the shapes — the frame about to publish carries.

    A fold is bounded by the frame it just emitted, not by memory of every child
    it has ever shown: a row that has left the roster cannot come back, so its
    slot can only hold strings nothing will ask for again. Per row, one delete —
    the rows are the keys, so this walks the ROSTER and not the cache; a flat
    memo, keyed by row and field together, made the liveness sweep itself the
    per-frame cost this change exists to remove (13,568 entries at N=256 with a
    hydrated roster, every repaint).

    WHY IT IS CALLED ON EVERY PUBLISHED FRAME rather than from the tiers. This
    is the fix for review round 1's R1-1, and the mechanism was the defect: the
    release used to live inside tier 1, so it ran only when the frame was over
    the cap, and the frame that needs it most — a roster that just shrank — is
    the frame that gets SMALLER and comes in under the cap. Measured then: a 32
    -> 3 row shrink with the frame under the cap pinned 1,694,671 B and ran 0
    tiers, and a 256 x 25 todo roster shrunk to 3 pinned 18,409,240 B. Keying
    the release on the published roster instead of on the cap tier having run is
    the whole of the fix; the tiers no longer prune anything.

    WHY IT STILL COSTS NOTHING PER REPAINT. The first test returns on an empty
    memo, and a projection that has never been over the cap has one — which is
    every ordinary conversation, including the ``_frame_skips_measurement`` fast
    path below. Once a memo exists, what remains is one pass over the roster
    (a ``str`` and a dict lookup per row, plus a length comparison) and, only
    when a row holds MORE slots than the shape it is publishing needs — i.e.
    exactly when that frame's shape is narrower than what the row still holds,
    whether the row shrank or only moved its ``(phase, item)`` positions — one
    sweep of that row's slots. A steady roster takes the comparison and nothing
    else, which is what keeps this from re-introducing the per-frame sweep the
    memo exists to remove.

    Rows sharing a key (no ``job_id``) are reconciled to the UNION of the
    shapes they ask for, so two rows on one slot do not sweep each other's
    entries away on alternate repaints. The fold's own path never drops a row
    (``_sync_subagents`` only sorts them), so what the roster half covers is the
    projection that DOES publish a shorter roster — a copy rebuilt from a
    partial frame — and it is what makes "bounded by the roster" true of every
    caller rather than of one.
    """
    memo = projection._frame_cap_memo
    if not memo:
        return
    live: set[str] = set()
    shrunk: set[str] = set()
    for row in rows:
        row_id = str(row.get("job_id") or "")
        live.add(row_id)
        row_memo = memo.get(row_id)
        if row_memo is None:
            continue
        # Preview slots are a fixed three and only a row's todo shape can
        # shrink, so this is a sound "is anything superseded?" test that costs
        # one length comparison on a roster that is not changing.
        if len(row_memo) > len(_FRAME_CAP_PREVIEW_KEYS) + 2 * _frame_cap_todo_item_count(row):
            shrunk.add(row_id)
    for row_id in tuple(memo):
        if row_id not in live:
            del memo[row_id]
    if not shrunk:
        return
    wanted: dict[str, set[Any]] = {row_id: set(_FRAME_CAP_PREVIEW_KEYS) for row_id in shrunk}
    for row in rows:
        bucket = wanted.get(str(row.get("job_id") or ""))
        if bucket is None:
            continue
        for phase_index, phase in enumerate(row.get("todos") or []):
            for item_index in range(len(phase.get("items") or [])):
                bucket.add(("todo_text", phase_index, item_index))
                bucket.add(("todo_reason", phase_index, item_index))
    for row_id, wanted_keys in wanted.items():
        row_memo = memo.get(row_id)
        if row_memo is None:
            continue
        for key in tuple(row_memo):
            if key not in wanted_keys:
                del row_memo[key]


#: The SSE query parameter a client sends to declare ``steer_journal_order``
#: (advertised as ``capabilities.steer_journal_order``). Only this exact value
#: opts in, so a typo or a ``0`` keeps the legacy frame.
STEER_JOURNAL_ORDER_PARAM = "steer_journal_order"


def steer_journal_order_frame(frame: dict[str, Any], *, declared: bool) -> dict[str, Any]:
    """One client's copy of a shared projection frame, steer order resolved.

    WHY PER CLIENT. A phone steer is painted at SEND time and upgraded in place
    at delivery, while the journal (``/history``, a fresh mount, a resume)
    records it at DELIVERY, so the live frame and the page disagree about
    where it sits (``steer, tool, tool`` live vs ``tool, tool, user`` on the
    page). Moving the row fixes that, but local-operator-mobile builds before
    #359 mis-place a held row that moves later, and those are installed on
    phones that will never update in step with this relay. So the move is
    opt-in: ``declared`` is the stream's ``?steer_journal_order=1``.

    - Not declared: the frame minus the relay-internal map, which is EXACTLY
      the pre-capability frame (the key is popped from a shallow copy; every
      other key keeps its position, so the bytes match).
    - Declared: each delivered steer moves to just after its journal anchor and
      takes the page's ``kind`` (``user`` \u2014 the journal has no steer marker, so
      ``fold_messages_to_entries`` folds it as a user row). Ids are unchanged,
      and both clients key user rows by id, so the kind flip is an in-place
      repaint, never a second row. A steer whose anchor is not in this frame
      (trimmed by a cap) keeps its slot; only its kind changes.

    The input frame is shared by every subscriber of the session and is never
    mutated. A frame with no map is returned AS IS \u2014 the common case costs one
    dict lookup. Otherwise O(n): one pass to index, one to emit.
    """
    order = frame.get("steer_journal_order")
    if order is None:
        return frame
    out = dict(frame)
    del out["steer_journal_order"]
    if not declared or not order:
        return out
    rows: list[dict[str, Any]] = list(out.get("transcript") or [])
    present = {row.get("id") for row in rows}
    delivered = {sid for sid in order if sid in present}
    # Membership settles the kind even without a durable anchor. A self-id
    # means keep the painted slot; excluding delivered targets also guards
    # against cycles in a hand-built map that would otherwise drop rows.
    movers = {
        sid: order[sid]
        for sid in delivered
        if order[sid] in present and order[sid] not in delivered
    }

    def settled(row: dict[str, Any]) -> dict[str, Any]:
        if row.get("id") in delivered and row.get("kind") == "steer":
            return {**row, "kind": "user"}
        return row

    after: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        anchor = movers.get(row.get("id"))  # type: ignore[arg-type]
        if anchor is not None:
            after.setdefault(anchor, []).append(settled(row))
    emitted: list[dict[str, Any]] = []
    for row in rows:
        if row.get("id") in movers:
            continue
        emitted.append(settled(row))
        # ``pop``: a duplicated anchor id must not emit its steers twice.
        emitted.extend(after.pop(row.get("id"), ()))  # type: ignore[arg-type]
    out["transcript"] = emitted
    return out


#: Minimum rows allowed by ``?tail=<N>`` on ``GET /api/sessions/{id}/events``.
TAIL_PARAM_MIN = 20

#: Tool names whose details are rendered live even while collapsed (media cards,
#: calm-ask summaries, places, and the inline todo card — the relay and the phone
#: both replay a turn's todo phases from ``details.args``, so ``todo`` args are a
#: display field rather than an expand payload) and therefore never stripped by
#: ``?details=lazy``.
_LAZY_DETAILS_EXEMPT_TOOLS = frozenset(
    {
        "generate_image",
        "generate_video",
        "generate_voiceover",
        "generate_sound_effect",
        "ask",
        "places",
        "todo",
    }
)
_LAZY_DETAILS_SETTLED_STATES = frozenset({"done", "failed", "interrupted"})
_LAZY_DETAILS_ALWAYS_STRIP = ("output", "diff", "partial")
_LAZY_DETAILS_SMALL_ARGS_BYTES = 256
#: Tools whose ``args.op`` drives always-rendered condensed copy (``jobs cancel``
#: is a cancellation, a bridge post says the team posted) even when the rest of
#: the args are bulky enough to shed: the op survives, the payload does not.
_LAZY_DETAILS_OP_TOOLS = frozenset({"jobs", "bridge"})
_LAZY_DETAILS_REPR_RE = re.compile(r"=\s*['\"]")
_APPEND_TEXT_MUTABLE_KEYS = frozenset({"text", "final", "text_complete", "elapsed_s"})
_PROJECTION_DELTA_TOP_KEYS = frozenset({"transcript", "digest", "version", "session_id"})
_SESSIONS_DELTA_TOP_KEYS = frozenset({"sessions", "digest"})


def parse_tail_param(raw: str | None) -> int | None:
    """Parse ``?tail=<N>`` clamped to ``[20, PROJECTION_TRANSCRIPT_LIMIT]``.

    Absent or invalid values return ``None`` (preserving full 80-row default).
    """
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return max(TAIL_PARAM_MIN, min(value, PROJECTION_TRANSCRIPT_LIMIT))


def tail_slice_frame(frame: dict[str, Any], *, tail: int | None) -> dict[str, Any]:
    """Slice ``frame['transcript']`` to its newest ``tail`` rows when larger.

    Sets ``transcript_has_older=True``, omits ``transcript_head_pinned`` (sparse
    unpinned seed so clients paginate cleanly from the oldest tail row without
    duplicating the opener), and prunes ``inline_ui.messages`` to surviving ids.
    Never mutates ``frame``.
    """
    if tail is None:
        return frame
    rows = frame.get("transcript")
    if not isinstance(rows, list) or len(rows) <= tail:
        return frame
    sliced = rows[-tail:]
    out = dict(frame)
    out["transcript"] = sliced
    out["transcript_has_older"] = True
    out.pop("transcript_head_pinned", None)
    inline_ui = out.get("inline_ui")
    if isinstance(inline_ui, dict):
        messages = inline_ui.get("messages")
        if isinstance(messages, dict):
            kept_ids = {row.get("id") for row in sliced if isinstance(row, dict)}
            pruned = {k: v for k, v in messages.items() if k in kept_ids}
            if pruned:
                out["inline_ui"] = {**inline_ui, "messages": pruned}
            else:
                out.pop("inline_ui", None)
    return out


def lazy_tool_details_frame(frame: dict[str, Any], *, enabled: bool) -> dict[str, Any]:
    """Strip bulky collapsed tool payloads when ``?details=lazy`` is opted in.

    Runs per-client AFTER ``steer_journal_order_frame`` and ``tail_slice_frame``
    and BEFORE ``_frame_digest``, never mutating the shared frame. Preserves
    every field collapsed rows and turn-condensing inspect (``user_run``,
    ``delivery``, ``bridge_row``, ``bridge_copy``, small ``args <= 256 B``,
    ``jobs``/``bridge`` ``args.op``, and bare/repr-summary ``args``), and every
    whole row whose details the transcript renders without a tap
    (``_LAZY_DETAILS_EXEMPT_TOOLS``). Stamps ``"details_lazy": True`` whenever
    any detail field was stripped.
    """
    if not enabled:
        return frame
    rows = frame.get("transcript")
    if not isinstance(rows, list) or not rows:
        return frame
    changed = False
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("kind") != "tool"
            or row.get("tool_state") not in _LAZY_DETAILS_SETTLED_STATES
        ):
            out_rows.append(row)
            continue
        details = row.get("details")
        if not isinstance(details, dict) or not details or details.get("user_run") is True:
            out_rows.append(row)
            continue
        tool_name = str(row.get("tool_name") or "").strip().lower()
        if tool_name in _LAZY_DETAILS_EXEMPT_TOOLS:
            out_rows.append(row)
            continue
        new_details = dict(details)
        stripped = False
        for key in _LAZY_DETAILS_ALWAYS_STRIP:
            if key in new_details and new_details[key]:
                del new_details[key]
                stripped = True
        if "args" in new_details and new_details["args"]:
            args = new_details["args"]
            summary = str(row.get("summary") or "").strip()
            bare_summary = (
                not summary
                or summary.lower() == tool_name
                or bool(_LAZY_DETAILS_REPR_RE.search(summary))
            )
            small_args = (
                len(json.dumps(args, separators=(",", ":"), default=str))
                <= _LAZY_DETAILS_SMALL_ARGS_BYTES
            )
            if not (small_args or bare_summary):
                if tool_name in _LAZY_DETAILS_OP_TOOLS and isinstance(args, dict) and "op" in args:
                    kept_args = {"op": args["op"]}
                    if args != kept_args:
                        new_details["args"] = kept_args
                        stripped = True
                else:
                    del new_details["args"]
                    stripped = True
        if stripped:
            changed = True
            out_rows.append({**row, "details": new_details, "details_lazy": True})
        else:
            out_rows.append(row)
    if not changed:
        return frame
    return {**frame, "transcript": out_rows}


def build_projection_delta(
    prev: dict[str, Any],
    curr: dict[str, Any],
    *,
    digest: str | None = None,
) -> dict[str, Any] | None:
    """Compute an incremental ``projection_delta`` from ``prev`` to ``curr``.

    Returns ``None`` whenever the transcript reordered, shrank unexpectedly,
    changed session id, or cannot be aligned cleanly — signalling the caller to
    emit a full ``event: projection`` snapshot instead.
    """
    if prev.get("session_id") != curr.get("session_id"):
        return None
    prev_rows = prev.get("transcript") or []
    curr_rows = curr.get("transcript") or []
    if not isinstance(prev_rows, list) or not isinstance(curr_rows, list):
        return None

    ops: list[dict[str, Any]] = []
    prev_aligned: list[dict[str, Any]] = prev_rows

    if prev_rows and curr_rows:
        if (
            prev.get("transcript_head_pinned")
            and curr.get("transcript_head_pinned")
            and len(prev_rows) >= 2
            and len(curr_rows) >= 2
            and prev_rows[0].get("id") == curr_rows[0].get("id")
        ):
            target_id = curr_rows[1].get("id")
            trim_k = -1
            for idx in range(1, len(prev_rows)):
                if prev_rows[idx].get("id") == target_id:
                    trim_k = idx - 1
                    break
            if trim_k < 0:
                return None
            if trim_k > 0:
                ops.append({"op": "trim_head", "count": trim_k, "keep_pinned_first": True})
                prev_aligned = [prev_rows[0], *prev_rows[1 + trim_k :]]
        else:
            target_id = curr_rows[0].get("id")
            trim_k = -1
            for idx, row in enumerate(prev_rows):
                if row.get("id") == target_id:
                    trim_k = idx
                    break
            if trim_k < 0:
                return None
            if trim_k > 0:
                ops.append({"op": "trim_head", "count": trim_k, "keep_pinned_first": False})
                prev_aligned = prev_rows[trim_k:]
    elif prev_rows and not curr_rows:
        return None

    if len(curr_rows) < len(prev_aligned):
        return None
    for idx in range(len(prev_aligned)):
        if prev_aligned[idx].get("id") != curr_rows[idx].get("id"):
            return None

    for idx in range(len(prev_aligned)):
        old = prev_aligned[idx]
        new = curr_rows[idx]
        if old == new:
            continue
        old_text = old.get("text")
        new_text = new.get("text")
        if (
            isinstance(old_text, str)
            and isinstance(new_text, str)
            and new_text.startswith(old_text)
            and (old.keys() - _APPEND_TEXT_MUTABLE_KEYS) == (new.keys() - _APPEND_TEXT_MUTABLE_KEYS)
            and all(old[k] == new[k] for k in old.keys() - _APPEND_TEXT_MUTABLE_KEYS)
            and all((k in old) == (k in new) for k in ("final", "text_complete", "elapsed_s"))
        ):
            op: dict[str, Any] = {
                "op": "append_text",
                "id": new["id"],
                "delta": new_text[len(old_text) :],
            }
            for k in ("final", "text_complete", "elapsed_s"):
                if k in new and new[k] != old.get(k):
                    op[k] = new[k]
            ops.append(op)
        else:
            ops.append({"op": "upsert", "row": new})

    for idx in range(len(prev_aligned), len(curr_rows)):
        ops.append({"op": "upsert", "row": curr_rows[idx]})

    meta = {
        k: v
        for k, v in curr.items()
        if k not in _PROJECTION_DELTA_TOP_KEYS and (k not in prev or prev[k] != v)
    }
    remove_meta = [k for k in prev if k not in _PROJECTION_DELTA_TOP_KEYS and k not in curr]

    delta: dict[str, Any] = {
        "session_id": curr.get("session_id", ""),
        "base_version": prev.get("version", 0),
        "version": curr.get("version", 0),
    }
    if digest is not None:
        delta["digest"] = digest
    if meta:
        delta["meta"] = meta
    if remove_meta:
        delta["remove_meta"] = remove_meta
    if ops:
        delta["transcript_ops"] = ops
    return delta


def build_sessions_delta(
    prev_frame: dict[str, Any],
    prev_digest: str,
    curr_frame: dict[str, Any],
    curr_digest: str,
) -> dict[str, Any]:
    """Compute an incremental ``sessions_delta`` from ``prev_frame`` to ``curr_frame``.

    Omits unchanged top-level keys (notably the 4-8 KiB ``capabilities`` dict),
    emits ``order`` only when the session-id order changed, and includes only
    new/changed ``SessionSummary`` rows in ``upsert``.
    """
    prev_sessions = prev_frame.get("sessions") or []
    curr_sessions = curr_frame.get("sessions") or []
    prev_by_id = {
        row["session_id"]: row
        for row in prev_sessions
        if isinstance(row, dict) and "session_id" in row
    }
    curr_by_id = {
        row["session_id"]: row
        for row in curr_sessions
        if isinstance(row, dict) and "session_id" in row
    }
    upsert = [
        row
        for row in curr_sessions
        if isinstance(row, dict)
        and "session_id" in row
        and prev_by_id.get(row["session_id"]) != row
    ]
    remove = [sid for sid in prev_by_id if sid not in curr_by_id]
    prev_order = [
        row["session_id"] for row in prev_sessions if isinstance(row, dict) and "session_id" in row
    ]
    curr_order = [
        row["session_id"] for row in curr_sessions if isinstance(row, dict) and "session_id" in row
    ]
    fields = {
        k: v
        for k, v in curr_frame.items()
        if k not in _SESSIONS_DELTA_TOP_KEYS and (k not in prev_frame or prev_frame[k] != v)
    }
    remove_fields = [
        k for k in prev_frame if k not in _SESSIONS_DELTA_TOP_KEYS and k not in curr_frame
    ]

    delta: dict[str, Any] = {
        "base_digest": prev_digest,
        "digest": curr_digest,
    }
    if upsert:
        delta["upsert"] = upsert
    if remove:
        delta["remove"] = remove
    if prev_order != curr_order:
        delta["order"] = curr_order
    if fields:
        delta["fields"] = fields
    if remove_fields:
        delta["remove_fields"] = remove_fields
    return delta


def _opening_user_row(
    rows: Sequence[Any], kind: Callable[[Any], str], custom_type: Callable[[Any], str]
) -> tuple[Any | None, bool]:
    """The row the 80-row cap (and the frame cap's tail tier) may pin as the
    conversation's OPENING message, or ``None`` when these rows do not hold it.

    The pin claims "this is how the conversation began" — the client shows it
    detached above the seam and pages from the row after it. That claim is only
    true when the first user row in the fold precedes every compaction. A render
    that STARTS at a compaction (the durable fold and the attach seed both open
    at the newest marker, ``DurableFoldState.keep_start_id``) holds no opener at
    all: its first user row is the first prompt of the KEPT window. Pinning that
    showed a mid-conversation prompt as the opener (PR #4521 review R1-1 / QA
    Q1: ``req-120`` pinned where the real opener was ``req-0``). Before #4521
    the carried preserved copies at the render's head hid this, because the
    oldest copy usually WAS the opener; with the copies shed the rule has to
    say what it means.

    So the first user-or-marker row decides: a user row first is the opener; a
    compaction marker first means no pin. Returns ``(opener, opens_at_marker)``;
    the second value is what the caller must REMEMBER
    (``SessionProjection.transcript_opener_absent``), because the trim that
    follows drops the marker and the next call could no longer see it.

    The journal's real first user row is NOT fetched instead: the live fold
    (``fold_history`` in the session process) has no journal handle, and an
    unpinned seed is already correct —
    the client's first cursor is then the tail's oldest row, and paging serves
    the real opener exactly once, at its journal position. The live fold's own
    ``cx-`` row (``kind="compaction"``) counts too, for the same reason, though
    a live opener painted before it still precedes it and stays pinned.
    """
    for row in rows:
        row_kind = kind(row)
        if row_kind == "user":
            return row, False
        if row_kind == "compaction" or custom_type(row) == COMPACTION_MARKER_TYPE:
            return None, True
    return None, False


def cap_projection_frame(
    projection: SessionProjection, *, cap_bytes: int = PROJECTION_FRAME_SOFT_CAP_BYTES
) -> tuple[dict[str, Any], bool]:
    """Serialize ``projection``, degrading optional payload tiers until the
    frame fits ``cap_bytes``. Returns ``(frame_dict, degraded)``.

    The registrant broadcasts ~30 repaints/s and the daemon's control reader
    drops any line past 1 MB, so an oversized projection is not an error the
    peer reports — it is a silently lost repaint, and a flood of them starves
    the daemon loop for every OTHER session (the wedge this cap exists to
    stop at the source). The tiers drop in order of recoverability:

    1. Subagent text previews (prompt/result/error) shrink to minimal bounds,
       any embedded child transcript is dropped, and — if that is not enough —
       roster todo text is truncated and then the roster's todo lists are
       dropped entirely. The full text stays reachable through the child
       transcript's lazy /history fetch, so nothing is lost that a tap cannot
       recover. Roster todos are agent-authored and unbounded, and a deep
       roster puts many of them on the wire at once, so they are the tier's
       real work rather than a corner of it. Every re-cap here is memoised on
       the source OBJECT (:func:`_frame_capped`), so an unchanged roster
       re-caps nothing on the next repaint.
    1b. A pending card's option consequence lines shrink to a readable bound.
       The card itself is the loudest thing on the phone and is never dropped;
       only the prose under each option is trimmed.
    2. The DERIVED roster graph is shed (``peer_ids``, ``child_ids``,
       ``ancestor_ids``, ``ancestors``) WHEN THAT ALONE BUYS THE FRAME. Each
       field is a derivation of ``parent_job_id``, which stays on every row
       (see ``FRAME_CAP_DERIVED_ROSTER_FIELDS``), and the one that scales with
       roster WIDTH: ``peer_ids`` is O(n^2) across a flat sibling group, so a
       wide roster's frame is mostly this graph and dropping it is the whole
       fix. When it is NOT enough on its own it is offered again as tier 5 —
       after the cheaper transcript tiers and before row text — because a small
       roster's graph buys the frame nothing and the Agents sheet still reads
       it. Tiers 3-4 shrink TEXT, so none of them can touch the field that
       scales with roster WIDTH.
    3. Transcript rows lose their ``details`` expand payload (args/output/
       diff), not the bounded job-result display facts. Expanding an old row is the
       one gesture that can re-fetch from /history. The derived-graph test is
       asked again here: after a spend, shedding the graph may now be enough on
       its own, and it is still cheaper than a whole row.
    4. The transcript tail halves toward ``FRAME_CAP_TRANSCRIPT_FLOOR``,
       keeping the pinned opening user message — the same scroll contract the
       80-row cap already establishes, just tighter. Pinning here also sets
       ``transcript_head_pinned``, which is how the client learns the head is
       not the tail's chronological neighbour.
    5. The derived roster graph, if tier 2 did not already take it.
    6. Row TEXT (plus ``summary``/``error``) is truncated, walking down from
       ``FRAME_CAP_ENTRY_TEXT_CHARS`` to ``FRAME_CAP_ENTRY_TEXT_FLOOR``. This
       is last because the text is what the reader came for — but one pasted
       file can exceed the whole cap by itself, and tiers 1-5 cannot touch it,
       so without this the function returned a frame the socket then dropped
       whole. The full text stays one /history fetch away. ONE EXEMPTION: the
       ``text`` of an ``assistant``/``user`` row is bounded at
       ``FRAME_CAP_ENTRY_TEXT_CHARS`` and walked down only in a second pass,
       when the frame is still over the cap after everything else reached the
       floor (see ``FRAME_CAP_ANSWER_TEXT_KINDS``).
    7. The roster drops to identity rows (``FRAME_CAP_ROSTER_IDENTITY_FIELDS``).
       A viewer renders one row per child with its label, lifecycle state and
       parent; per-child detail is fetched on demand, the same trade the
       transcript already makes.

    A frame still over ``cap_bytes`` after every tier is logged at WARNING
    rather than returned silently: the caller cannot fix it, but a dropped
    repaint that nobody can see is exactly the failure mode this cap exists to
    make impossible, so it must at least be visible in the log. That is now a
    genuine last resort rather than the shape of an ordinary wide-fan-out
    session: tiers 2 and 6 are what make a 256-sibling roster fit, and a frame that
    survives them carries something else that is not bounded at all (see the
    ``_send_to`` ceiling in ``session/runtime/server.py``, which refuses to put
    what is left on the wire).

    The projection's CONTENT is never mutated (the fold owns the row objects
    and republishes them; the daemon retains the projection): degradation
    happens on the serialized dict. The one thing this function does attach to
    the projection is the private re-cap memo (``_frame_capped``), a non-field
    attribute that is not payload and is never degraded.
    """
    data = projection.to_json()
    # Reconcile the memo against the roster THIS frame publishes, BEFORE the
    # size checks and any tier. Called here rather than from the tiers because
    # the frame that most needs a release — a roster that just shrank — is the
    # one that gets smaller, comes in under the cap and returns at one of the
    # early exits below without running a tier at all (review round 1, R1-1:
    # 1,694,671 B pinned for a 3-row roster, 18,409,240 B at 256 rows). It costs
    # one empty-memo test on the repaints that have never been over the cap.
    _reconcile_frame_cap_memo(projection, data.get("subagents") or [])
    # The under-cap repaint is the hot path (~30/s per streaming session), and
    # measuring it by serializing the whole frame doubles the cost of every
    # push. Skip that only for projections whose STRUCTURE cannot approach the
    # cap (see _frame_skips_measurement for why the test is structural rather
    # than a sum of known fields). Everything else is measured for real.
    if cap_bytes >= PROJECTION_FRAME_SOFT_CAP_BYTES and _frame_skips_measurement(projection):
        return data, False
    total = _frame_bytes(data)
    if total <= cap_bytes:
        return data, False

    # INCREMENTAL ACCOUNTING. The cascade below used to re-measure the WHOLE
    # frame after every tier — up to eleven full ``json.dumps`` of a payload
    # that can sit near the 1 MB wire cap, on the runtime's shared event loop.
    # Measured from the operator's own store, that is what parks the loop: 13 of
    # 50 runtime-stall dumps in one 24 h window hold the loop thread in
    # ``json.dumps → _frame_bytes → cap_projection_frame``, and one of those
    # fired the 300 s stall bound and killed the runtime. A tier edits ONE
    # top-level key, so the running total is adjusted by that key's own subtree
    # delta instead of re-serialising everything. ``total`` above already holds
    # the real full measurement, and each key's baseline ``sizes[key]`` is
    # measured lazily via :func:`touch` right before a tier first mutates that
    # key (avoiding both a duplicate full-frame dump and eager per-key dumps
    # for untouched subtrees). The closing check below is still a real full
    # measurement, so a bug in this bookkeeping cannot pass an oversized frame.
    sizes: dict[str, int] = {}
    dirty: set[str] = set()

    def touch(key: str) -> None:
        """Snapshot ``key``'s pre-mutation byte size lazily and mark dirty."""
        if key not in sizes:
            sizes[key] = _subtree_bytes(data[key]) if key in data else 0
        dirty.add(key)

    def fits() -> bool:
        """Whether the frame fits ``cap_bytes``, measuring only dirty keys."""
        nonlocal total
        if dirty:
            for key in dirty:
                measured = _subtree_bytes(data.get(key))
                total += measured - sizes.get(key, 0)
                sizes[key] = measured
            dirty.clear()
        return total <= cap_bytes

    # Tier 1: subagent text previews down to minimal bounds.
    #
    # The re-cap goes through ``_frame_capped``: this loop runs on every
    # over-cap repaint and the previews are the same string objects until a
    # field is reassigned, so an unchanged roster re-caps nothing. The memo is
    # already reconciled against THIS frame's roster (above), so it is bounded
    # by the rows just published rather than by every child the fold has ever
    # shown — and by the shape each of those rows publishes, not by the largest
    # shape it has ever had.
    rows = data.get("subagents") or []
    if rows:
        touch("subagents")
        for row in rows:
            row_id = str(row.get("job_id") or "")
            row_memo = _frame_cap_row_memo(projection, row_id)
            row["prompt"] = _frame_capped(
                row_memo,
                "prompt",
                str(row.get("prompt") or ""),
                FRAME_CAP_PROMPT_CHARS,
                _compact,
            )
            row["result_text"] = _frame_capped(
                row_memo,
                "result_text",
                str(row.get("result_text") or ""),
                FRAME_CAP_RESULT_CHARS,
                _compact_multiline,
            )
            row["error_text"] = _frame_capped(
                row_memo,
                "error_text",
                str(row.get("error_text") or ""),
                FRAME_CAP_ERROR_CHARS,
                _compact_multiline,
            )
            # A hydrated child transcript on the wire predates the lazy /history
            # fetch; if one is still embedded it is pure frame weight.
            row["transcript"] = []
        if fits():
            return data, True

    # Tier 1b: the pending card's option prose. The card is the loudest thing
    # on the phone, so the card and its option LABELS always survive — only
    # the consequence lines under them are bounded.
    pending = data.get("pending")
    if isinstance(pending, dict):
        touch("pending")
        pending["title"] = _compact(str(pending.get("title") or ""), FRAME_CAP_PENDING_TITLE_CHARS)
        pending["detail"] = _compact_multiline(
            str(pending.get("detail") or ""), FRAME_CAP_PENDING_DETAIL_CHARS
        )
        for option in pending.get("options") or []:
            if isinstance(option, dict):
                option["description"] = _compact(
                    str(option.get("description") or ""), FRAME_CAP_PENDING_DETAIL_CHARS
                )
        if fits():
            return data, True

    # Tier 1c: roster todo text, then the todo lists themselves. Kept on the
    # wire by design (set_subagent_hydrated_details), so a deep roster carries
    # many unbounded agent-authored strings — the shape that measured
    # 1,331,102 bytes from 80 children x 25 todos. Truncate first so the
    # working line still reads, and only drop the lists if that is not enough.
    #
    # THIS is the tier's real per-repaint cost, which is why it is memoised
    # too: the same measurement at N=256 found 13,056 todo calls scanning
    # 3.13 MB against 768 calls for the previews above, all of it repeated for
    # an unchanged roster. Todo text is not normalised before it lands on the
    # row (``set_subagent_hydrated_details`` copies the store's strings), so a
    # byte-identical shortcut here has to be the identity memo — a "skip it
    # when it is already short" gate would republish a raw double space.
    if rows:
        touch("subagents")
        for row in rows:
            row_id = str(row.get("job_id") or "")
            row_memo = _frame_cap_row_memo(projection, row_id)
            for phase_index, phase in enumerate(row.get("todos") or []):
                for item_index, item in enumerate(phase.get("items") or []):
                    item["text"] = _frame_capped(
                        row_memo,
                        ("todo_text", phase_index, item_index),
                        str(item.get("text") or ""),
                        FRAME_CAP_TODO_TEXT_CHARS,
                        _compact,
                    )
                    item["reason"] = _frame_capped(
                        row_memo,
                        ("todo_reason", phase_index, item_index),
                        str(item.get("reason") or ""),
                        FRAME_CAP_TODO_TEXT_CHARS,
                        _compact,
                    )
        if fits():
            return data, True
        touch("subagents")
        for row in rows:
            row["todos"] = []
        if fits():
            return data, True

    # Tier 2: shed the DERIVED roster graph WHEN THAT ALONE BUYS THE FRAME.
    #
    # The four fields are pure derivations of ``parent_job_id``, which every
    # tier keeps, so they are the most recoverable thing in the frame — and
    # ``peer_ids`` is every sibling's job id, so a flat fan-out costs O(n^2).
    # At 256 siblings it is 1,044,992 B of a 1,396,444 B frame (74.8%).
    #
    # MEASURED, NOT UNCONDITIONAL. Shed after the transcript tiers (the order
    # this tier shipped in), that dominance made the cap spend the reader's
    # messages first — text floored to 200 chars and the tail cut to 16 rows —
    # and then drop the graph anyway. Shed unconditionally FIRST, the opposite
    # failure appears: a small roster's graph costs a few hundred bytes, cannot
    # bring the frame under the cap by itself, and is still taken away from the
    # Agents sheet (``agents-sheet.tsx`` reads ``peer_ids``/``ancestor_ids`` and
    # nothing on the client rebuilds them) while the transcript pays anyway.
    # So shed it here only when ``total - derived <= cap``: that is the case
    # where this tier is the WHOLE fix and nothing else has to be spent. When
    # it is not, the graph is offered again below, after details and the tail
    # have been tried and before row text — never before the cheaper tiers.
    derived_bytes = sum(
        _subtree_bytes(row.get(field))
        for row in data.get("subagents") or []
        for field in FRAME_CAP_DERIVED_ROSTER_FIELDS
    )
    if derived_bytes and total - derived_bytes <= cap_bytes:
        touch("subagents")
        for row in data.get("subagents") or []:
            for field in FRAME_CAP_DERIVED_ROSTER_FIELDS:
                row[field] = []
        if fits():
            return data, True

    # Tier 3: drop expand payloads. Bounded display/condense facts for job
    # results, monitor alerts, and detached media tools still decide visibility
    # and grouping, so losing them here could change the verdict.
    transcript_rows = data.get("transcript") or []
    if transcript_rows:
        touch("transcript")
    for entry in transcript_rows:
        raw_details = entry.get("details")
        if not isinstance(raw_details, dict):
            raw_details = {}
        entry_custom_type = entry.get("custom_type")
        legacy_custom_kind = (
            raw_details.get("custom_kind")
            if not entry_custom_type and isinstance(raw_details.get("custom_kind"), str)
            else ""
        )
        custom_type = entry_custom_type or legacy_custom_kind
        if custom_type == JOB_RESULT_MESSAGE_TYPE:
            preserved = {
                key: value
                for key, value in raw_details.items()
                if key in _TIER3_JOB_RESULT_DETAIL_KEYS
            }
            if legacy_custom_kind:
                preserved["custom_kind"] = legacy_custom_kind
            entry["details"] = preserved
        elif custom_type == MONITOR_PROMPT_MESSAGE_TYPE:
            preserved = {
                key: value
                for key, value in raw_details.items()
                if (key == "kind" and isinstance(value, str) and value in _MONITOR_ALERT_KINDS)
                or key == "name"
            }
            if legacy_custom_kind:
                preserved["custom_kind"] = legacy_custom_kind
            entry["details"] = preserved
        elif entry.get("kind") == "tool" and entry.get("tool_name") == "todo":
            # Even when the audit payload cannot fit, distinguish the last
            # successful writer of the session list from a later read. Keep
            # only the operation, never item titles or arbitrary arguments.
            args = raw_details.get("args")
            op = args.get("op") if isinstance(args, dict) else None
            entry["details"] = (
                {"args": {"op": op}}
                if entry.get("tool_state") == "done"
                and op in ("init", "add", "start", "done", "block", "drop")
                else {}
            )
        elif entry.get("kind") == "tool" and entry.get("tool_name") in _TIER3_MEDIA_TOOLS:
            entry["details"] = {
                key: value
                for key, value in raw_details.items()
                if key in _TIER3_MEDIA_TOOL_DETAIL_KEYS
            }
        elif entry.get("kind") == "notice":
            entry["details"] = _tier3_notice_recovery_details(raw_details)
        else:
            entry["details"] = {}
    if transcript_rows and fits():
        return data, True

    # Tier 3b: re-offer the derived graph now that details are gone. Tier 2's
    # test is about the SAME question — does shedding the graph alone buy the
    # frame — and the answer can only improve after a spend. Without this, a
    # roster whose graph plus details is the whole weight sends the tail and the
    # text to the floor and drops the graph afterwards anyway.
    if derived_bytes and total - derived_bytes <= cap_bytes:
        touch("subagents")
        for row in data.get("subagents") or []:
            for field in FRAME_CAP_DERIVED_ROSTER_FIELDS:
                row[field] = []
        if fits():
            return data, True

    # Tier 4: halve the transcript tail toward the floor, pinning the opening
    # user message exactly like ``ProjectionFold._cap_tail`` does.
    entries = data.get("transcript") or []
    limit = max(FRAME_CAP_TRANSCRIPT_FLOOR, PROJECTION_TRANSCRIPT_LIMIT // 2)
    # Decided ONCE, before halving: the first halving can drop a compaction
    # marker, and re-deciding on the shorter list would then pin a kept-window
    # prompt as the opener (``_opening_user_row``). For an opener that exists
    # this is the same row every iteration would have found.
    first_user = (
        None
        if projection.transcript_opener_absent
        else _opening_user_row(
            entries,
            lambda row: str(row.get("kind") or ""),
            lambda row: str(row.get("custom_type") or ""),
        )[0]
    )
    while len(entries) > FRAME_CAP_TRANSCRIPT_FLOOR:
        trimmed = entries[-limit:]
        # A head this tier actually trims means older rows exist, even when the
        # fold's own transcript was short enough to say nothing
        # (``SessionProjection.transcript_has_older``).
        head_cut = len(trimmed) < len(entries)
        entries = trimmed
        if head_cut and not data.get("transcript_has_older"):
            touch("transcript_has_older")
            data["transcript_has_older"] = True
        if first_user is not None and first_user not in entries:
            entries = [first_user, *entries[1:]]
            # THE PINNED-HEAD FACT reaches the client here, because the client
            # cannot infer it: a frame-cap tail can be SHORTER than
            # ``PROJECTION_TRANSCRIPT_LIMIT`` while still pinning the opener,
            # and length is the only thing it could otherwise test (see
            # ``ProjectionFold._cap_tail``).
            # IN THE ACCOUNTING TOO: this key is a real part of the frame, and
            # leaving it out of ``sizes`` runs ``total`` low until the final
            # full measurement — the very window the tiers decide in.
            touch("transcript_head_pinned")
            data["transcript_head_pinned"] = True
        touch("transcript")
        data["transcript"] = entries
        if fits():
            return data, True
        limit = max(FRAME_CAP_TRANSCRIPT_FLOOR, limit // 2)

    # Tier 5: shed the derived roster graph. Reached only when tier 2 could not
    # buy the frame with it — so details and the tail have already been spent,
    # and the remaining choice is the graph or the reader's words. The graph
    # wins that comparison: it is a derivation of ``parent_job_id``, which stays
    # on every row, and the transcript is not recoverable without a fetch.
    if rows:
        touch("subagents")
        for row in rows:
            for field in FRAME_CAP_DERIVED_ROSTER_FIELDS:
                row[field] = []
        if fits():
            return data, True

    # Tier 6: truncate row text. Tiers 1-5 cannot shrink a single oversized
    # row, so this is the only tier that bounds the pasted-file case.
    #
    # ANSWER TEXT IS SPENT LAST (``FRAME_CAP_ANSWER_TEXT_KINDS``).
    # Pass 1 clips ``text`` on an ``assistant``/``user`` row to
    # ``FRAME_CAP_ENTRY_TEXT_CHARS`` and never touches it again while everything
    # else walks down to ``FRAME_CAP_ENTRY_TEXT_FLOOR``. Tool output and notices
    # are an expandable result's first line; the answer is the answer. The old
    # behaviour spent both equally, and a 3,012-character reply reached the phone
    # as 200 characters and an ellipsis with no way back (the flag is not a
    # recovery path — its only reader refuses a drill-in — and nothing
    # re-fetches the row) — usually in a frame that stayed over the cap anyway,
    # because at the tail floor this tier's own budget is ~64 KB of 700 KB.
    #
    # "Usually" is not "always": that ~64 KB is ASCII. JSON-escaped, a CJK
    # character costs 6 bytes and an emoji 12, so a frame carrying an unbounded
    # sibling payload AND non-ASCII answers can fit only if the answers are walked
    # too, and a frame still over the cap is dropped whole by the daemon's reader.
    # So pass 2 runs ONLY when pass 1 left the frame over the cap: it is the old
    # walk, answers included. Every limit pass 2 visits is one the old walk
    # visited, with every other field already at or below the old walk's size, so
    # a frame the old code kept is never dropped by this code.
    #
    # ``len(value) > limit`` is the ONLY edit condition, so a row already inside
    # the bound is skipped rather than re-normalised: an answer row bounded on
    # the first pass is byte-identical on every later pass and every repaint.
    # The completeness flag is written only where a clip actually happened — a
    # row still clipped reports ``false``, a full row keeps its ``true``.
    for spare_answers in (True, False):
        text_limit = FRAME_CAP_ENTRY_TEXT_CHARS
        while True:
            transcript_entries = data.get("transcript") or []
            if transcript_entries:
                touch("transcript")
            for entry in transcript_entries:
                answer_text = spare_answers and (entry.get("kind") in FRAME_CAP_ANSWER_TEXT_KINDS)
                for field in ("text", "summary", "error"):
                    value = entry.get(field)
                    if not isinstance(value, str):
                        continue
                    limit = (
                        FRAME_CAP_ENTRY_TEXT_CHARS
                        if answer_text and field == "text"
                        else text_limit
                    )
                    if len(value) <= limit:
                        continue
                    entry[field] = _compact_multiline(value, limit)
                    if field == "text":
                        # Keep this fact across runtime -> relay serialization.
                        # The retained ID names a prefix, not the final result end.
                        entry["text_complete"] = False
            if transcript_entries and fits():
                return data, True
            if text_limit <= FRAME_CAP_ENTRY_TEXT_FLOOR:
                break
            text_limit = max(FRAME_CAP_ENTRY_TEXT_FLOOR, text_limit // 4)

    # Tier 7: identity rows. What stays is what a reader can neither derive nor
    # fetch per child: the job id, the label, the parent edge and the lifecycle
    # state. What goes is recoverable through the per-child fetch the transcript
    # already relies on — with ONE exception, named rather than glossed:
    # ``error_text`` is ``str(exc)`` from the parent runner and is never written
    # to the child's transcript, so the lazy /history fetch cannot bring it back
    # (see ``test_live_fold_keeps_failed_child_error_text_generous``). Losing it
    # is the price of a frame this size; the alternative is a frame no viewer can
    # read at all.
    #
    # The rows themselves are the count, so no ``subagent_count`` key is added:
    # the client rebuild filters to ``SessionProjection``'s own fields and would
    # drop an unknown key on the floor, which would make it a number nobody
    # reads.
    rows = data.get("subagents")
    if rows:
        touch("subagents")
        data["subagents"] = [
            {key: row[key] for key in FRAME_CAP_ROSTER_IDENTITY_FIELDS if key in row}
            for row in rows
        ]
        if fits():
            return data, True

    final_size = _frame_bytes(data)
    if final_size > cap_bytes:
        logger.warning(
            "mobile projection frame for session %s is %d bytes after every "
            "degradation tier (cap %d) — the control socket will drop it",
            data.get("session_id", "?"),
            final_size,
            cap_bytes,
        )
    return data, True


def _stop_reason_of(message: Any) -> str:
    """The provider's own phase declaration on an assistant message, or ``""``.

    ONE spelling for both arms. The durable ``Message`` carries it as
    ``stop_reason``; a live event's message is the same shape, but a test double
    or an older rehydrated row may not carry the attribute at all, and a missing
    phase is the desktop's "unknown is absent" case - never an invented
    ``"stop"``.
    """
    value = getattr(message, "stop_reason", None)
    return value if isinstance(value, str) else ""


def _calls_tools_of(message: Any) -> bool:
    """Whether an assistant message carried calls of its own (the fold's fact).

    ONE spelling for both arms, and tolerant of the event type: a
    ``MessageEndEvent`` carries a ``Message`` and its ``tool_calls`` list today, but
    a ``CustomMessage`` travels the same union in other arms, so the attribute is
    read through ``getattr`` rather than assumed. A message that has no calls at
    all answers ``False``, which is the desktop's "unknown is absent" for the
    pre-V5 wire.
    """
    calls = getattr(message, "tool_calls", None)
    return bool(calls)


_MOBILE_INVOCATION_RECEIPT_CUSTOM_TYPES: frozenset[str] = frozenset(
    {
        "wake_prompt",
        "job_result",
        "monitor_prompt",
        "team_bridge_message",
        "hub_message",
    }
)


def _is_mobile_invocation_user_clear(entry: TranscriptEntry) -> bool:
    """Whether ``entry`` disarms a pending invocation boundary without stamping."""
    if entry.kind in ("user", "steer"):
        return True
    if entry.kind in ("parent_message", "subagent_message"):
        return str(entry.details.get("actor") or "").strip() == "operator"
    return False


def _is_mobile_invocation_start_candidate(entry: TranscriptEntry) -> bool:
    """Whether ``entry`` can carry sparse ``invocation_start=True`` on mobile wire."""
    if entry.kind in ("tool", "peer_message"):
        return True
    if entry.kind in ("parent_message", "subagent_message"):
        return str(entry.details.get("actor") or "").strip() != "operator"
    if entry.kind == "notice":
        if entry.terminal or str(entry.details.get("severity") or "") == "error":
            return False
        if entry.details.get("notice_kind") == "wake":
            return True
        ctype = entry.custom_type or str(entry.details.get("custom_kind") or "")
        return ctype in _MOBILE_INVOCATION_RECEIPT_CUSTOM_TYPES
    if entry.kind == "assistant":
        return bool(entry.text.strip())
    return False


def _stamp_preceding_mobile_job_result(
    entries: list[TranscriptEntry], inputs: Sequence[AgentMessage]
) -> bool:
    """Count raw inputs, not rows: a hidden result must not claim an older receipt."""
    idx = len(entries) - 1
    target: TranscriptEntry | None = None
    for message in reversed(inputs):
        if not isinstance(message, CustomMessage) or message.custom_type != JOB_RESULT_MESSAGE_TYPE:
            break
        if idx < 0 or entries[idx].id != message.id:
            continue  # No visible receipt for this input.
        if entries[idx].invocation_start:
            break
        target = entries[idx]
        idx -= 1
    if target is None:
        return False
    target.invocation_start = True
    return True


def fold_messages_to_entries(
    history: list[AgentMessage],
    *,
    session_id: str | None = None,
    peer_cycle_display_records: Any = None,
    proof_transcript: Any = None,
    validated_peer_cycle_records: Sequence[dict[str, Any]] = (),
    invocation_start_message_ids: AbstractSet[str] = frozenset(),
) -> list[TranscriptEntry]:
    """Fold a message history into transcript entries — THE phone's row fold.

    UNCAPPED and pure. Both phone surfaces come through here: the daemon's
    history endpoint calls it directly for the older pages a cap dropped, and
    :meth:`ProjectionFold.fold_history` calls it for the attach seed and then
    layers its correlation-map maintenance and ``_cap_tail`` on top.

    WHY ONE FUNCTION. This used to be two near-identical folds (this one and
    a copy inside ``fold_history``), each carrying a comment asserting the
    other could not disagree with it. They disagreed: a hub steer rendered as
    a clean ``parent_message`` card here and leaked the raw
    ``<parent-message>`` XML envelope as a ``notice`` on the attach seed, so
    the phone contradicted ITSELF one scroll gesture apart. A contract two
    functions promise to keep is a contract nothing checks — the only fix
    that holds is that there is one function to change.

    Row semantics that both the phone and the TUI must agree on live in
    ``harness/rows.py`` and are called from here, so a decision cannot be
    made on one surface and missed on the other.

    Tool-result diffs ride in ``provider_payload["details"]`` (where the
    harness stores them); rehydrated messages carry that payload, so the
    write/edit rows expand to their diff exactly like the live ones.
    """
    entries: list[TranscriptEntry] = []
    # `display.hide_cross_session`, read ONCE per fold: folds run per attach /
    # per history page, not per frame, and the reader is process-cached. The
    # hidden rows are dropped as they are FOLDED (never appended), so nothing
    # downstream — the result-pairing loop below, the cap, the client — can
    # see them.
    hide_cross_session = cross_session_hidden()
    # tool_call_id -> its row, local to this fold (a fresh fold re-pairs).
    tool_rows: dict[str, TranscriptEntry] = {}
    tool_args: dict[str, dict[str, Any]] = {}
    # tool_call_id -> the result that settled it, indexed UP FRONT. The
    # turn-level notice is decided on the ASSISTANT message, which this linear
    # fold reaches before the results that answer it, and the notice needs the
    # limit's arm to avoid naming a cause the call's own row contradicts
    # (design round 1, D1). One extra pass over the history, no extra state.
    # ``isinstance(Message)``, not a bare attribute read: a history holds
    # ``CustomMessage`` rows too (hub steers, gate timeouts), and those carry no
    # ``role`` or ``tool_call_id`` at all.
    settled: dict[str, AgentMessage] = {
        message.tool_call_id: message
        for message in history
        if isinstance(message, Message) and message.role == "tool" and message.tool_call_id
    }
    # Call ids whose RESULT is an ask-gate divert (design docs/design/
    # ask-gate.md §3): those calls paint NO chip and settle NO row — a diverted
    # ask leaves no trace on any surface. One up-front pass, like `settled`:
    # the marked result can sit several messages after the call it names.
    diverted = ask_gate_diverted_call_ids(history)
    # Message ids whose assistant turn opened a bang-mode (`! cmd`) command,
    # so the call it issues opens expanded exactly as the TUI's does.
    bang_pending = False
    # Sparse invocation boundary state: armed from journal ``attention_started``
    # (via ``invocation_start_message_ids`` or inline ``attention_started`` custom
    # message) AND whenever this fold strips a settled non-error ``no_reply``
    # close, so Relay Web separates consecutive wakes without needing a raw
    # ``no_reply`` row on the wire.
    pending_invocation_start = False

    def _emit(row: TranscriptEntry) -> None:
        nonlocal pending_invocation_start
        if _is_mobile_invocation_user_clear(row):
            pending_invocation_start = False
        elif pending_invocation_start and _is_mobile_invocation_start_candidate(row):
            row.invocation_start = True
            pending_invocation_start = False
        entries.append(row)

    for index, message in enumerate(history):
        if is_preserved_replay(message):
            # A COMPACTION'S CARRIED COPY, not a transcript row (operator report
            # 2026-11-23). The newest marker's ``preserved_user_turns`` — and the
            # elision notice standing in for the ones its cap dropped — are
            # re-injected after the marker so the MODEL keeps the operator's
            # words; they reuse the ORIGINAL row ids, and the original rows sit
            # in the journal below the cut, between the work that answered them.
            # Painting the copies did two things on the phone: a wall of
            # consecutive user bubbles with no agent rows or final answers (the
            # reported session carried 126), and — because the seed's oldest row
            # was then a copy — a ``?before=`` cursor at THAT prompt's journal
            # position, so every row between it and the compaction was newer
            # than the cursor and never served. The desktop pages the journal and
            # never paints them, so neither does the phone: each prompt is served
            # once, at its journal position, by the cursor pages
            # (``durable.journal_rows_older_than``). Shed by PROVENANCE (the
            # ``provider_payload`` stamp / elision id ``cutpoint`` mints), never
            # by wording, so a genuine user row cannot match.
            continue
        # MCP availability is agent context. Don't spend a tail row or move an
        # invocation boundary when projecting an attach seed or history page.
        if isinstance(message, CustomMessage) and is_internal_transcript_notice(
            message.custom_type
        ):
            continue
        if invocation_start_message_ids and message.id in invocation_start_message_ids:
            pending_invocation_start = True
        if isinstance(message, CustomMessage):
            if message.custom_type == "attention_started":
                details = message.details or {}
                opener = str(details.get("opener") or "")
                raw_count = details.get("input_count")
                count = (
                    raw_count
                    if isinstance(raw_count, int)
                    and not isinstance(raw_count, bool)
                    and raw_count >= 1
                    else 1
                )
                if opener == "job_result" and _stamp_preceding_mobile_job_result(
                    entries, history[max(0, index - count) : index]
                ):
                    pending_invocation_start = False
                else:
                    pending_invocation_start = True
                continue
            # Session-state snapshots are agent context, not conversation. Drop
            # the typed metadata before row budgets/grouping; never match text,
            # since users and peers can legitimately quote its marker.
            if message.custom_type == "session_state":
                continue
            if message.custom_type == SESSION_BINDING_NOTICE_MESSAGE_TYPE:
                # The account-change notice ("[session credential] This session
                # is now using …") is NOT a phone row — operator ruling
                # 2026-11-23: irrelevant on the device the tunnel reaches, and
                # hidden on a remote session too. Dropped by its typed
                # ``custom_type`` here, in the ONE phone fold, so the attach
                # seed (``ProjectionFold.fold_history``, the live arm — the
                # notice arrives as a context message, never as an event) and
                # every history page agree. TUI and desktop are unchanged; the
                # surface list on the type in ``harness/message_types.py``
                # records the exclusion.
                continue
            if message.custom_type == HUB_MESSAGE_TYPE:
                # The parent's own words (``body``), never the model-facing
                # envelope in ``details["text"]``. Reading the envelope here
                # is what leaked raw XML onto the attach seed.
                body, facts = hub_receipt_fields(message.details)
                direction = facts.get("direction")
                if body.strip():
                    _emit(
                        TranscriptEntry(
                            id=message.id,
                            kind=(
                                "parent_message" if direction == "to_child" else "subagent_message"
                            ),
                            text=body,
                            details=facts,
                        )
                    )
                continue
            if message.custom_type == PEER_MESSAGE_MESSAGE_TYPE:
                # A cross-session `lop send` delivery. The phone renders the raw
                # body plus the sender identity (from details["sender"]); the
                # model-facing wrapped envelope in details["text"] never travels.
                body = str(message.details.get("body") or "").strip()
                if body and not hide_cross_session:
                    _emit(
                        TranscriptEntry(
                            id=message.id,
                            kind="peer_message",
                            text=body,
                            details={"sender": message.details.get("sender") or {}},
                        )
                    )
                continue
            if message.custom_type == WAKE_PROMPT_MESSAGE_TYPE:
                # A wake delivery is a receipt with its own identity, not a
                # generic notice: a resumed session that showed the agent
                # answering a wake with no sign the wake fired is the bug this
                # row exists to prevent. The CATCH-UP prompt is skipped for the
                # opposite reason — it is user-attributed, so replaying it
                # would put a raw '(alarm) The session resumed…' line in the
                # transcript as if the user had typed it.
                details = message.details or {}
                if details.get("hidden"):
                    # A HIDDEN delivery paints nothing on the phone either —
                    # the same decision the TUI replay and the desktop window
                    # make through ``details.hidden``. This branch is reached
                    # BEFORE the shared ``is_harness_notice_row`` check below,
                    # so it has to ask itself: without it a patience fire, and
                    # Aida's first-run trigger, painted as a wake notice above
                    # her reply on the mobile feed (audit A4).
                    continue
                if not details.get("wake_catchup"):
                    # Strip the model-facing envelope with the SAME helper the
                    # TUI's WakeBlock uses. The raw payload is
                    # '(alarm) Scheduled wake w-9 (1, every 6h) — cancel with
                    # wake({op:"cancel",id:"w-9"})', which is markup addressed
                    # to the model; painting it verbatim on a human surface is
                    # the same defect as the leaked <parent-message> rows.
                    raw = details.get("text")
                    raw = raw if isinstance(raw, str) else ""
                    headline = " ".join(wake_receipt_headline(raw).split())
                    _, _, body = raw.partition("\n\n")
                    body = body.strip()
                    text = _compact(f"{headline} — {body}" if body else headline, _NOTICE_CHARS)
                    _emit(
                        TranscriptEntry(
                            id=message.id,
                            kind="notice",
                            # Keep the legacy line for native/technical rows.
                            # Mark the split for Web without resending the
                            # capped prompt, or ever sending the envelope.
                            text=text,
                            details={
                                "notice_kind": "wake",
                                "wake_headline_chars": min(len(headline), len(text)),
                            },
                            custom_type=message.custom_type,
                        )
                    )
                continue
            if message.custom_type == ASK_TIMEOUT_CUSTOM_TYPE:
                # A queued ask's deadline (design docs/design/ask-nonblocking.md
                # §2.5/§4). Its text comes prewritten because the SAME string
                # reaches the model: the notice quotes the questions, or names a
                # secret ask's key and never its prompt, and a phone that
                # paraphrased it would be a second author of the only account of
                # what expired.
                #
                # The kind is ``ask_timeout`` rather than a generic notice so a
                # client can key the one affordance that distinguishes this row:
                # the ask is still ANSWERABLE (a late answer is attributed with
                # the same ``ask_id``), which is invisible in a notice's words.
                details = message.details or {}
                text, severity = ask_timeout_notice(details)
                raw_questions = details.get("questions")
                questions = (
                    [q for q in raw_questions if isinstance(q, Mapping)]
                    if isinstance(raw_questions, (list, tuple))
                    else []
                )
                # Match the shared receipt's whole-ask privacy rule. A mixed
                # secret ask belongs in its own card, and Bridge wording must
                # stay in its own framing. For public asks the timeout card
                # only needs prose, never options, routing or command data.
                projected_questions = []
                if ask_question_privacy(questions) is None:
                    for question in questions:
                        prompt = question.get("question")
                        if isinstance(prompt, str) and prompt.strip():
                            projected_questions.append({"question": prompt.strip()})
                _emit(
                    TranscriptEntry(
                        id=message.id,
                        kind="ask_timeout",
                        text=_compact(text, _NOTICE_CHARS),
                        details={
                            "ask_id": str(details.get("ask_id") or ""),
                            "status": "timed_out",
                            "waited_s": int(details.get("waited_s") or 0),
                            "urgent": bool(details.get("urgent")),
                            "lapsed_while_stopped": bool(details.get("lapsed_while_stopped")),
                            "questions": projected_questions,
                            "text": str(details.get("text") or ""),
                            "severity": severity,
                        },
                    )
                )
                continue
            if message.custom_type == ASK_RESPONSE_CUSTOM_TYPE:
                # A queued ask's answer, late answer or decline — one message
                # type, three human readings, which is exactly the distinction
                # the shared row copy makes (``harness/rows.py``). The model's
                # text rides beside it as ``text`` so the phone never re-derives
                # Q&A from a sentence, and the Q&A itself rides structured for
                # the same reason (design §4's entry contract).
                details = message.details or {}
                text, severity = ask_response_notice(details)
                _emit(
                    TranscriptEntry(
                        id=message.id,
                        kind="ask_response",
                        text=_compact(text, _NOTICE_CHARS),
                        details={
                            "ask_id": str(details.get("ask_id") or ""),
                            "status": str(details.get("status") or "answered"),
                            "questions": [dict(q) for q in (details.get("questions") or [])],
                            "answers": {
                                str(key): [str(item) for item in (value or [])]
                                for key, value in (details.get("answers") or {}).items()
                            },
                            "at": int(details.get("at") or 0),
                            "text": str(details.get("text") or ""),
                            "severity": severity,
                        },
                    )
                )
                continue
            if message.custom_type == ASK_WITHDRAWN_CUSTOM_TYPE:
                # An ask the AGENT took back (display-only on this side too: the
                # row never reaches the model). It is a ``notice`` rather than a
                # new ``kind`` on purpose — a kind the client does not know yet
                # is a row it cannot paint, and the typed facts a client would
                # need to key it later ride ``details`` anyway. The text is the
                # shared receipt, so the phone and the terminal state the same
                # fact in the same words.
                details = message.details or {}
                text, severity = ask_withdrawn_notice(details)
                _emit(
                    TranscriptEntry(
                        id=message.id,
                        kind="notice",
                        text=_compact(text, _NOTICE_CHARS),
                        details={
                            "ask_id": str(details.get("ask_id") or ""),
                            "status": "withdrawn",
                            "by": "agent",
                            "questions": [dict(q) for q in (details.get("questions") or [])],
                            "at": int(details.get("at") or 0),
                            "text": str(details.get("text") or ""),
                            "severity": severity,
                        },
                    )
                )
                continue
            if message.custom_type == GATE_TIMEOUT_CUSTOM_TYPE:
                # A gate that timed out unattended is the most expensive event
                # in the detached feature — up to a day of held residency ends
                # here — and it rendered NOWHERE on the phone: the user
                # returned to a conversation that promised an action and
                # appeared to simply stop.
                _emit(
                    TranscriptEntry(
                        id=message.id,
                        kind="notice",
                        text=_compact(gate_timeout_notice(message.details or {}), 400),
                        details={"severity": "warning"},
                    )
                )
                continue
            if message.custom_type == COMPACTION_REFUSED_TYPE:
                # A compaction that did NOT run, correcting the optimistic
                # "compacting context…" receipt the routed command showed.
                # Severity is derived by the shared helper so the phone cannot
                # flatten a FAILURE into the same ink as a decline.
                text, severity = compaction_refused_notice(message.details or {})
                _emit(
                    TranscriptEntry(
                        id=message.id,
                        kind="notice",
                        text=_compact(text, 400),
                        details={"severity": severity},
                    )
                )
                continue
            if message.custom_type == JOB_RESULT_MESSAGE_TYPE:
                # Do this AFTER arming any journal invocation boundary: the
                # first visible work row inherits the hidden opener's stamp.
                source = message.details or {}
                if _job_result_display(source) == "hidden":
                    continue
                text, details = _job_result_notice(_message_text(message), source)
                if text.strip() or _has_media_job_result_receipt(source):
                    _emit(
                        TranscriptEntry(
                            id=message.id,
                            kind="notice",
                            text=_compact(text, _NOTICE_CHARS),
                            details=details,
                            custom_type=message.custom_type,
                        )
                    )
                continue
            text = _message_text(message)
            if message.custom_type == "team_bridge_message" and text:
                # View projection only: the stored row keeps the model envelope
                # and card. The phone's live arm (``note_nonpeer_delivery``)
                # builds the same line, so replay cannot disagree with it or leak
                # tenant/conversation ids and receiver rules.
                text = _bridge_receipt_line(message.details)
            if text:
                _emit(
                    TranscriptEntry(
                        id=message.id,
                        kind="notice",
                        text=_compact(text, 400),
                        # THE RECEIPT FAMILY, verbatim from the producer: the
                        # client's fold reads it to decide whether a wall of
                        # deliveries is one group and whether a row OPENS a
                        # cycle at all (a job result or a monitor prompt does,
                        # a generic notice does not).
                        custom_type=message.custom_type,
                        details=(
                            projected_display_receipt(message.details or {})
                            if message.custom_type == "team_bridge_message"
                            else (
                                _monitor_prompt_details(message.details)
                                if message.custom_type == MONITOR_PROMPT_MESSAGE_TYPE
                                else (
                                    _session_incident_details(message.details, text)
                                    if message.custom_type == SESSION_INCIDENT_MESSAGE_TYPE
                                    else {}
                                )
                            )
                        ),
                        # A session incident ENDS the turn. The relay paints no
                        # separate row for a ``completion_attention`` marker,
                        # so this flag is the only terminal fact some runs
                        # carry.
                        terminal=message.custom_type == SESSION_INCIDENT_MESSAGE_TYPE,
                    )
                )
            continue
        if message.role == "user":
            marker = hub_receipt_marker(message)
            if marker is not None:
                # Positive producer provenance: the typed facts ride the row
                # itself (``comms.py``), so the receipt classification no longer
                # re-parses the model envelope. ``text`` stays the envelope for
                # the facts record; the body comes from the marker.
                body, facts = hub_receipt_fields({**marker, "text": message.text})
                _emit(
                    TranscriptEntry(
                        id=message.id,
                        kind=(
                            "subagent_message"
                            if facts.get("direction") == "to_parent"
                            else "parent_message"
                        ),
                        text=body,
                        details=facts,
                        # The row's own attachments ride the receipt the same
                        # way they ride an unmarked prompt row: references
                        # with their ORIGINAL message id and index, resolved
                        # lazily by the client. Classifying the row as a
                        # receipt must never drop media the row carries
                        # (review round 3, R3-3) — the unmarked-image control
                        # beside it already does exactly this.
                        images=_image_refs(message),
                        files=_file_refs(message),
                    )
                )
                continue
            # A modern producer's stamp that FAILED validation must not be
            # re-guessed from the row's envelope: this legacy parse is
            # compatibility for rows the modern producer never stamped, and a
            # malformed stamp is still a claim on the row (review round 3,
            # R3-1 acceptance). Stamped-but-invalid rows stay human; an
            # id-correlated typed fact would vouch for the row in its own
            # entry and is handled above.
            parent_message = (
                None if hub_receipt_stamped(message) else extract_parent_message(message.text)
            )
            if parent_message is not None:
                # Legacy rows written before the marker existed: model-facing
                # XML around the parent's own words. The phone shows the body
                # the parent authored, never the envelope.
                _emit(
                    TranscriptEntry(id=message.id, kind="parent_message", text=parent_message.body)
                )
                continue
            if is_harness_chrome(message.text):
                # Harness chrome, not the user's words. The loop persists these
                # so the TRANSCRIPT records why the conversation continued, but
                # no front end paints one as a user bubble. The list is shared
                # with the TUI (``harness/rows.py``) because this fold used to
                # carry a PARTIAL copy of it — suppressing the connectivity
                # prompt while rendering the goal-loop and auto-continuation
                # prompts as the user's own words.
                continue
            if is_harness_notice_row(message):
                # A row the harness wrote — a stamped render of a
                # ``CustomMessage`` (model-switch notice, incident, wake
                # delivery) or a notice a compaction block carried forward from
                # before the stamp existed — and the operator never typed it.
                # The live fold has its own receipt for the moments these
                # announce, so dropping the rendered copy is live/replay
                # parity, and it also hides the rows an older build left in
                # existing transcripts. One decision, in ``harness/rows.py``,
                # for the same reason the chrome list lives there.
                continue
            # A `$skill` invocation persists as its EXPANDED payload, because
            # that is what the model was sent. Rendering it verbatim showed the
            # whole SKILL.md body as the user's bubble and titled the session
            # after it; the typed line rides the payload's own opening tag.
            text = user_row_text(message.text)
            # Carry image attachments as references so an image-only prompt
            # (the composer allows "" text + images) renders its thumbnails on
            # replay instead of round-tripping as an empty bubble — the same
            # inline render the live fold produces. The bytes are fetched
            # lazily from the image endpoint; only the reference travels here.
            refs = _image_refs(message)
            _emit(
                TranscriptEntry(
                    id=message.id, kind="user", text=text, images=refs, files=_file_refs(message)
                )
            )
            # A bang-mode receipt replays as open as it lived: the user row is
            # `! <command>` and the assistant message that follows carries
            # exactly one bash call, whose card opens expanded. SET only,
            # never cleared here — matching the TUI's replay exactly, which
            # clears the flag on the next ASSISTANT message rather than on an
            # intervening user row.
            if text.startswith("! "):
                bang_pending = True
        elif message.role == "assistant":
            # Consume the pending bang marker on EVERY assistant message:
            # record_shell writes the call-bearing assistant immediately after
            # the `!` row, so a later unrelated turn must not inherit the flag.
            message_bang = bang_pending
            bang_pending = False
            # Through the shared helper, not `if message.text:` — the latter
            # is truthy for `"   "`, so a whitespace-only turn painted an
            # extra EMPTY row here that the TUI (which tests its stripped
            # text) never emits. Same rows plus one blank one is not the
            # same rows.
            source = message.text if message._inline_ui_source_version == 1 else None
            text = (
                message.text
                if source is None
                else project_inline_ui(
                    source,
                    streaming=False,
                    source_version=1,
                    capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
                )["text"]
            )
            assistant_text = assistant_row_text(text)
            if assistant_text or (source is not None and source.strip()):
                _emit(
                    TranscriptEntry(
                        id=message.id,
                        kind="assistant",
                        text=assistant_text,
                        images=_answer_image_refs(message, proof_transcript),
                        _inline_ui_source=source,
                        # The condensation facts (types.TranscriptEntry): the
                        # provider's phase declaration and whether this row
                        # carried calls of its own. Both arms set them, and
                        # ``tests/unit/mobile/test_projection_condense_fields.py``
                        # is what pins them (``test_the_assistant_phase_survives_
                        # both_arms``); the arm each row type really reaches is
                        # stated in that file's comments.
                        stop_reason=_stop_reason_of(message),
                        calls_tools=_calls_tools_of(message),
                    )
                )
            saw_settled_quiet_close = False
            for call in message.tool_calls:
                # Only the FIRST call of a bang assistant message is the
                # command's own card; the shape record_shell writes has exactly
                # one, so consuming here is exact in practice.
                user_run = bool(
                    message_bang and message.tool_calls[0] is call and call.name == "bash"
                )
                if is_quiet_turn_call(call):
                    # THE QUIET PAIR (design docs/design/quiet-turns.md §5, S1):
                    # the call's row never paints on the phone. No correlation
                    # entry either — the result-pairing loop below reads
                    # `tool_rows.get(...)` and tolerates a missing row (the
                    # same tolerance the hidden `send` below documents), so
                    # the pair's result settles into nothing on every page.
                    # NOT a `HIDDEN_TOOL_NAMES` entry: the pair must stay in
                    # the journal and the display pages; only the folds skip
                    # it, and only at paint.
                    #
                    # Because the phone strips `no_reply`, arm
                    # `pending_invocation_start` after this assistant turn when
                    # the quiet close settled cleanly (non-error) so the next
                    # wake/tool row carries `invocation_start=True` even on
                    # journals without `attention_started`.
                    quiet_res = settled.get(call.id)
                    if quiet_res is not None and not getattr(quiet_res, "is_error", False):
                        saw_settled_quiet_close = True
                    continue
                if hide_cross_session and call.name == SEND_TOOL_NAME:
                    # `display.hide_cross_session`: no row and no correlation
                    # entry. The result-pairing loop below reads
                    # `tool_rows.get(...)` and already tolerates a missing row
                    # (a call whose result it never indexed), so a hidden
                    # `send`'s result settles into nothing rather than
                    # becoming a new silent path.
                    continue
                if call.id in diverted:
                    # THE ASK GATE (design docs/design/ask-gate.md §3): the
                    # diverted call's chip never paints either, and its
                    # marked result settles into nothing through the same
                    # missing-row tolerance the hidden `send` above documents.
                    continue
                entry = TranscriptEntry(
                    id=f"{message.id}:{call.id}",
                    kind="tool",
                    tool_call_id=call.id,
                    tool_name=call.name,
                    # UNKNOWN until a result pairs, not "done". A call whose
                    # result never arrived is a call that never returned, and
                    # painting it ✓ asserts an outcome nobody observed — the
                    # same "a default that means success" class as the three
                    # shipped duration bugs. The tool-role branch below settles
                    # it; anything this fold never pairs stays interrupted.
                    tool_state="interrupted",
                    details={"user_run": True} if user_run else {},
                )
                _set_tool_summary(entry, call.name, call.arguments or {})
                _emit(entry)
                tool_rows[call.id] = entry
                tool_args[call.id] = call.arguments or {}
            if saw_settled_quiet_close:
                pending_invocation_start = True
            notice = assistant_stop_notice(
                text=message.text,
                has_tool_calls=bool(message.tool_calls),
                stop_reason=getattr(message, "stop_reason", None),
                provider_payload=message.provider_payload,
                # The arm, from this turn's OWN results (design round 1, D1):
                # the notice may say the limit cut a call only when a call in
                # this turn says so, or it names a cause the call's own card
                # contradicts — the card is folded BEFORE this notice
                # (``[user, tool row, notice]``, measured on this fold), so the
                # claim and the row that refutes it are read as one turn rather
                # than as two facts about it.
                cut_tool_call=turn_cut_tool_call(message.tool_calls, settled),
            )
            if notice is not None:
                # A refused, failed or interrupted turn. The phone had no
                # ``stop_reason`` branch at all, so a truncated answer looked
                # complete and a failed turn looked like the agent ignoring
                # the user.
                text, severity = notice
                _emit(
                    TranscriptEntry(
                        id=f"{message.id}:stop",
                        kind="notice",
                        text=_compact(text, 400),
                        details={"severity": severity},
                        # A TERMINAL MARKER closes the turn (the plan's
                        # ``boundaryKindOf``/``settledCloseOf`` read it). An
                        # explicit flag rather than a severity heuristic:
                        # ``compaction_refused`` is error-level and is NOT
                        # terminal.
                        terminal=True,
                    )
                )
        elif message.role == "tool":
            entry = tool_rows.get(message.tool_call_id or "")
            if entry is not None:
                payload = message.provider_payload or {}
                result_details = payload.get("details")
                # The result's FAULT class, when its emitter marked one,
                # settles the tier BEFORE `is_error` does: {skipped, aborted}
                # means the user stopped the call or steering skipped it, and
                # the phone has an `interrupted` glyph/tier for exactly that
                # (tool-row.tsx GLYPH) — the failure wash is for calls that
                # really failed. Same {skipped, aborted} rule as the live arm
                # below and as the TUI, so a reconnect cannot repaint an
                # interrupted call as a failure.
                fault = (
                    result_details.get(FAULT_KEY) if isinstance(result_details, Mapping) else None
                )
                if fault in INTERRUPTED_FAULTS:
                    entry.tool_state = "interrupted"
                else:
                    entry.tool_state = "failed" if message.is_error else "done"
                # A call the OUTPUT LIMIT kept from running persists a SYNTHETIC
                # result whose text is addressed to the MODEL, so the failed row
                # used to carry an imperative meant for the agent ("Reply with
                # the call itself…") as the operator's own receipt, and carried
                # it twice: as the row's error line and, clipped, in the
                # expand-on-tap output (review round 1, F2). Both take the
                # harness's vocabulary for this condition instead, from the arm
                # marker on the result. EVERY other tool message keeps its text
                # untouched — this is keyed on the marker, never on the wording.
                settled_summary = _settled_tool_summary(
                    entry.tool_name or "",
                    tool_args.get(message.tool_call_id or "", {}),
                    result_details,
                    summary=entry.summary,
                    failed=entry.tool_state == "failed",
                )
                if settled_summary is not None:
                    entry.summary = settled_summary
                receipt = output_limit_call_receipt(result_details) if message.is_error else None
                result_text = receipt or message.text
                if message.is_error:
                    entry.error = _compact(result_text, 200)
                duration = payload.get("duration_s")
                if isinstance(duration, (int, float)) and not isinstance(duration, bool):
                    entry.elapsed_s = float(duration)
                entry.diff_added, entry.diff_removed = _diff_counts(
                    result_details if isinstance(result_details, dict) else None
                )
                details = _tool_row_details(
                    tool_args.get(message.tool_call_id or "", {}),
                    # The receipt belongs to the row's error line and NOWHERE
                    # else on this surface: passing it here as well put the
                    # identical sentence in the red paragraph above the args and
                    # in the sunken output block below them, so one tap showed
                    # one sentence twice (design round 1, D5). Nothing ran for
                    # this call, so it has no output to expand — the arguments
                    # still do, and that is what an operator opening the row is
                    # reading for.
                    "" if receipt else result_text,
                    result_details if isinstance(result_details, dict) else None,
                    tool_name=entry.tool_name,
                )
                # Output-artifact media rides the row as REFERENCES (index +
                # mime), the same lazy contract user attachments use: bytes
                # are fetched from the attachment endpoints on demand, never
                # re-sent per projection repaint. Set only when non-empty, so
                # a result with no media leaves the row shape unchanged. The
                # video family rides beside the images on its own index
                # (``_video_refs_for_content``); each walk is its own
                # endpoint's contract.
                refs = _image_refs(message)
                if refs:
                    entry.images = refs
                video_refs = _video_refs(message)
                if video_refs:
                    entry.videos = video_refs
                entry.files = _file_refs(message)
                # The expansion flag is set on the CALL and must survive the
                # result settling the row.
                if entry.details.get("user_run"):
                    details["user_run"] = True
                entry.details = details
    # Negotiated closure cannot promise a full disclosure over an 8k preview.
    # Keep the old default fold byte-shaped; only the owner-context path marks
    # an incomplete tool body so the private exception can refuse it.
    if session_id:
        incomplete = {
            message.tool_call_id
            for message in history
            if isinstance(message, Message)
            and message.role == "tool"
            and len(message.text) > TOOL_OUTPUT_TAIL_CHARS
        }
        for entry in entries:
            if entry.kind == "tool" and entry.tool_call_id in incomplete:
                entry.text_complete = False
    from local_operator.mobile.peer_cycles import project_peer_cycles

    return project_peer_cycles(
        entries,
        session_id=session_id,
        records=peer_cycle_display_records,
        validated_records=validated_peer_cycle_records,
        history=history,
        transcript=proof_transcript,
        child_row=_peer_cycle_child_row,
    )


def _peer_cycle_child_row(child: dict[str, Any]) -> TranscriptEntry:
    """Restore only the stored post-redaction child, with the existing live ID.

    This child has no model-history tool result to fetch later. Do not apply the
    ordinary preview's 8k clipping and then claim the disclosure is complete.
    The existing frame-cap tier drops ALL details (including the certificate)
    before it truncates transcript text, so an oversized frame loses proof.
    """
    from local_operator.harness.types import ToolResult

    result = ToolResult.model_validate(child["result"])
    arguments = child["arguments"]
    details = _tool_row_details(
        arguments, result.text, result.details, tool_name=child["tool_name"]
    )
    details["args"] = {key: str(value) for key, value in arguments.items()}
    details["output"] = result.text
    return TranscriptEntry(
        id=f"tc-{child['tool_call_id']}",
        kind="tool",
        tool_call_id=child["tool_call_id"],
        tool_name=child["tool_name"],
        tool_state="done",
        summary=_summarize_args(child["tool_name"], arguments),
        details=details,
        elapsed_s=result.duration_s if result.duration_s is not None else 0.0,
    )


def effective_owner_identity(session: Any) -> dict[str, str] | None:
    identity = getattr(session, "effective_identity", None)
    # Reduced hosts and older payloads are unknown, not an affirmative clear.
    if not isinstance(identity, dict):
        return None
    keys = ("speaker", "team", "role_of_speaker")
    if not all(isinstance(identity.get(key), str) for key in keys):
        return None
    return {key: identity[key] for key in keys}


def bind_owner_fork_point(
    fold: ProjectionFold, session: Any, notify: Callable[[], None]
) -> Callable[[], None]:
    """Bind the owner, never the viewing peer, to the first committed prompt.

    An optimistic echo can precede its durable ID, or never commit at all.
    Retry an empty lookup on user commits, not on every streaming token. The
    commit observer runs on the fold's loop; only that loop changes live rows.
    """
    transcript: Transcript | None = getattr(session, "transcript", None)
    if transcript is None or not callable(getattr(transcript, "subscribe_commits", None)):
        return lambda: None
    directory = getattr(transcript, "directory", None)
    sid = fold.projection.session_id
    if not isinstance(directory, Path) or directory.name != sid:
        return lambda: None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return lambda: None

    from local_operator.session.fork_point import fork_point_id

    # A synchronous unsubscribe may be the loop's last action, or come from
    # another thread after it stopped. Don't park a Task awaiting a worker:
    # even Task.cancel() needs another loop turn. Only the loop touches the
    # future; detach revokes publication synchronously, including queued results.
    lifetime = threading.RLock()
    pending = False
    dirty = False

    def lookup() -> str | None:
        # Observe failures here: the loop could close between copying an
        # exception to its Future and running the Future's done callback.
        try:
            return fork_point_id(directory)
        except Exception as error:
            logger.warning("Fork point lookup failed (%s)", type(error).__name__)
            return None

    def request() -> None:
        nonlocal pending, dirty
        if pending:
            dirty = True
            return
        future = loop.run_in_executor(None, lookup)
        pending = True
        dirty = False
        future.add_done_callback(resolved)

    def apply(anchor: str | None) -> None:
        if fold.projection.session_id != sid or session.transcript is not transcript:
            return
        if fold.fork_point_id is not None:
            return
        if anchor is not None:
            if fold.set_fork_point(anchor):
                notify()
        elif dirty:
            request()

    # Drop the owner's references on detach even if disk I/O is still blocked.
    publish: Callable[[str | None], None] | None = apply

    def resolved(future: asyncio.Future[str | None]) -> None:
        nonlocal pending
        pending = False
        if future.cancelled():
            return
        anchor = future.result()
        with lifetime:
            if publish is not None:
                publish(anchor)

    def committed(rows: tuple[Any, ...], _source: tuple[int, int, float]) -> None:
        if fold.fork_point_id is not None:
            return
        if any(row.type == "message" and row.payload.get("role") == "user" for row in rows):
            with lifetime:
                if publish is not None:
                    request()

    request()
    detach = transcript.subscribe_commits(committed)

    def unsubscribe() -> None:
        nonlocal publish
        with lifetime:
            publish = None
        detach()

    return unsubscribe


def bind_owner_identity(
    fold: ProjectionFold, session: Any, notify: Callable[[], None]
) -> Callable[[], None]:
    """Mirror idle attachment changes, which publish state but no turn event."""
    store = getattr(session, "_frontend_state_store", None)
    subscribe = getattr(store, "subscribe_updates", None)
    if not callable(subscribe):
        return lambda: None

    def on_update(update: Any) -> None:
        if "effective_identity" in update.changes and fold.set_effective_identity(
            effective_owner_identity(session)
        ):
            # The callback only schedules the registrant's projection push;
            # do not re-enter the canonical frontend publisher from here.
            notify()

    return cast(Callable[[], None], subscribe(on_update, internal=True))


def bind_location_prompt(
    fold: ProjectionFold, session: Any, notify: Callable[[], None]
) -> Callable[[], None]:
    """Mirror ``FrontendSessionState.location_prompt`` into phone projection frames."""
    store = getattr(session, "_frontend_state_store", None)
    store_state = getattr(store, "state", None)
    initial_prompt = getattr(store_state, "location_prompt", None)
    if isinstance(initial_prompt, dict):
        fold.set_location_prompt(initial_prompt)
    subscribe = getattr(store, "subscribe_updates", None)
    if not callable(subscribe):
        return lambda: None

    def on_update(update: Any) -> None:
        if "location_prompt" in getattr(update, "changes", {}):
            prompt = update.changes.get("location_prompt")
            if fold.set_location_prompt(prompt if isinstance(prompt, dict) else None):
                notify()

    return cast(Callable[[], None], subscribe(on_update, internal=True))


def _projected_notice_type(kind: Any, custom_type: Any, details: Any) -> str | None:
    if kind != "notice":
        return None
    if not custom_type and isinstance(details, dict):
        custom_type = details.get("custom_kind")
    return custom_type if isinstance(custom_type, str) else None


def is_internal_projected_notice(kind: Any, custom_type: Any, details: Any) -> bool:
    """Recognize an internal notice on both current and legacy relay frames."""
    notice = _projected_notice_type(kind, custom_type, details)
    if notice == JOB_RESULT_MESSAGE_TYPE:
        return _job_result_display(details, projected=True) == "hidden"
    return notice is not None and is_internal_transcript_notice(notice)


def projected_job_result(row: dict[str, Any]) -> bool:
    return (
        _projected_notice_type(row.get("kind"), row.get("custom_type"), row.get("details"))
        == JOB_RESULT_MESSAGE_TYPE
    )


def _visible_invocation_action(fields: dict[str, Any]) -> Literal["clear", "stamp"] | None:
    # Interpret only the fields used by the journal's rules. Unknown fields on
    # a forwarded row must survive version skew.
    details = fields.get("details")
    entry = TranscriptEntry(
        id="",
        kind=fields.get("kind", "notice"),
        custom_type=fields.get("custom_type") or "",
        details=details if isinstance(details, dict) else {},
        text=str(fields.get("text") or ""),
        terminal=fields.get("terminal") is True,
    )
    if _is_mobile_invocation_user_clear(entry):
        return "clear"
    if _is_mobile_invocation_start_candidate(entry):
        return "clear" if fields.get("invocation_start") is True else "stamp"
    return None


def projected_invocation_edge(rows: Iterable[Any]) -> Literal["open", "clear", "stamp"] | None:
    """First row that can arm or consume an invocation, in traversal order."""
    for row in rows:
        if not isinstance(row, dict):
            continue
        if is_internal_projected_notice(
            row.get("kind"), row.get("custom_type"), row.get("details")
        ):
            if row.get("invocation_start") is True and projected_job_result(row):
                return "open"
        elif action := _visible_invocation_action(row):
            return action
    return None


def visible_projected_rows(rows: Sequence[Any], *, pending: bool = False) -> list[Any]:
    """Filter old runtime entries and serialized owner pages before budgeting.

    Unlike bookkeeping, a hidden job report can open an invocation. Carry its
    boundary to visible work just as the journal fold does, without changing
    the upstream frame other viewers still hold.
    """
    visible = []
    for row in rows:
        fields = vars(row) if isinstance(row, TranscriptEntry) else row
        if not isinstance(fields, dict):
            visible.append(row)
            continue
        kind, details = fields.get("kind"), fields.get("details")
        custom_type = fields.get("custom_type")
        if is_internal_projected_notice(kind, custom_type, details):
            if fields.get("invocation_start") is True and projected_job_result(fields):
                pending = True
            continue
        if (
            projected_job_result(fields)
            and _job_result_display(details, projected=True) == "warning"
        ):
            # Old frames may have clipped the marker off a report, or carried
            # the command separately in details.label. Rebuild from typed facts.
            text, warning = _held_job_warning()
            clean = TranscriptEntry(
                id=fields.get("id", ""),
                kind="notice",
                text=text,
                details=warning,
                custom_type=JOB_RESULT_MESSAGE_TYPE,
                invocation_start=fields.get("invocation_start") is True,
            )
            row = clean if isinstance(row, TranscriptEntry) else clean.to_json()
            fields = vars(clean)
        if pending and (action := _visible_invocation_action(fields)):
            if action == "stamp":
                row = (
                    replace(row, invocation_start=True)
                    if isinstance(row, TranscriptEntry)
                    else {**row, "invocation_start": True}
                )
            pending = False
        visible.append(row)
    return visible


_EPHEMERAL_NESTED_TOOL_CALL_RE = re.compile(r"^(.+):([0-9a-f]{32})\Z")


def _outer_eval_call_id(tool_call_id: str) -> str | None:
    """Return the outer call id for a live nested ``eval`` sub-call id.

    ``harness/loop.py`` emits live ``tool_execution_start``/``_end`` events for
    nested ``eval`` ``tool()`` invocations under ``f"{outer_id}:{uuid.uuid4().hex}"``
    (32 lowercase hex chars). Those sub-calls never persist to
    ``transcript.jsonl`` as ordinary tool rows, so the mobile live projection
    shows them only while the outer call is running and retires them once the
    outer call or turn settles.
    """
    match = _EPHEMERAL_NESTED_TOOL_CALL_RE.match(tool_call_id)
    return match.group(1) if match else None


class ProjectionFold:
    """Incremental fold of one session's events into a SessionProjection."""

    def __init__(self, projection: SessionProjection, *, queued_engine: bool = False) -> None:
        self.projection = projection
        self.fork_point_id: str | None = None
        # Created only when a marked response actually streams. Normal turns
        # continue to append provider deltas without parsing Markdown.
        self._inline_ui_events: InlineUiEvents | None = None
        # Only an explicit owner-side source binding can negotiate this field;
        # reconstructing a projection with raw details is not authentication.
        projection.peer_cycles = None
        from local_operator.harness.peer_cycles import PeerCycleReplay

        self._peer_epoch = 0
        self._peer_owner_epoch: str | None = None
        self._peer_replay = PeerCycleReplay((projection.session_id, self._peer_epoch))
        self._peer_certificates: dict[str, Any] = {}
        self._peer_retained: list[dict[str, Any]] = []
        self._peer_records: Any = None
        self._peer_transcript: Any = None
        self._peer_join_key: Any = None
        #: Whether the session this fold serves runs the queued-ask engine
        #: (design docs/design/ask-gate.md §3 row 8). ``True`` makes an ask
        #: call's rows SETTLE-ONLY: no live row while it composes or runs, one
        #: row at settle (the receipt for a raise, nothing for a divert — the
        #: marker is read there). ``False`` keeps today's mount AND still
        #: drops a marker-carrying result, which is the fallback for the
        #: blocking arm and for an un-negotiated mixed build alike — the
        #: serving layers that own a session read it with
        #: ``harness.rows.queued_ask_engine_live`` at construction, because a
        #: fold has no session to ask later.
        self._queued_engine = bool(queued_engine)
        # tool_call_id -> transcript entry id, so start/update/end land on
        # the same row regardless of interleaving.
        self._tool_rows: dict[str, str] = {}
        self._tool_started_at: dict[str, float] = {}
        self._tool_args: dict[str, dict[str, Any]] = {}
        # outer tool_call_id -> active ephemeral nested eval sub-call ids
        # currently minted in ``projection.transcript``. Retired when the outer
        # call settles/drops or the turn ends so live matches durable replay.
        self._ephemeral_nested_calls: dict[str, set[str]] = {}
        # Running tool_call_id -> entry id of its transient
        # ``attention="user_action"`` waiting notice. Retired on tool end/drop
        # and on ``AgentEndEvent``; never persisted to durable history.
        self._tool_action_notice_ids: dict[str, str] = {}
        # The streaming assistant row, if one is open.
        self._open_message_id: str | None = None
        #: The open REASONING row's id, tracked explicitly for the same reason
        #: ``_open_compaction_id`` is: several model calls in one turn each
        #: reason, and a reverse-scan fallback could finalize a later phase's row
        #: once the tail cap starts dropping rows.
        self._open_reasoning_id: str | None = None
        # The open compaction row's id, tracked explicitly the same way: a
        # reverse-scan fallback could finalize a LATER compaction's row with
        # an EARLIER end event once the tail cap starts dropping rows.
        self._open_compaction_id: str | None = None
        # Subagent roster by job id; progress updates are throttled upstream
        # (SubagentProgressEvent is never per-delta by contract).
        self._subagents: dict[str, SubagentRow] = {}
        self._subagent_started_at: dict[str, float] = {}
        # Wall-clock epoch seconds when each child settled, read ONLY by the
        # subagent priority sort so failures past ``SUBAGENT_FAILURE_ATTENTION_S``
        # drop to the bottom of the wire roster. Never overload ``elapsed_s``:
        # graph sync stores seconds-since-settle there for settled children while
        # ``SubagentEndEvent`` stores run duration. Never placed on the wire; kept
        # bounded by pruning keys for jobs no longer in ``nodes()``.
        self._subagent_settled_at: dict[str, float] = {}
        # Hold each source object strongly so an identity match cannot be fooled
        # by id reuse, and replace the slot when that field's source changes.
        # Identity avoids an O(L) equality/hash walk over long previews on every
        # root event; pruning after each successful roster pass bounds retention
        # to the currently published job ids.
        self._subagent_compact_cache: dict[
            tuple[str, str], tuple[str, int, Callable[[str, int], str], str]
        ] = {}
        # The working line's label, the PHASE that label belongs to, and its
        # clock origin.
        #
        # ``_activity_started_at`` is the instant the current phase is dated
        # from, or ``None`` when this fold has none it can honestly use (a phase
        # joined mid-flight whose producer stated no instant) — and that
        # ``None`` is published as such, not as a zero. The phase is tracked
        # separately from the label because the clock belongs to the phase: a
        # batch's second announcement or an intent revised mid-call relabels the
        # line without restarting a number the producer never restarted either.
        self._activity_started_at: float | None = None
        self._activity_phase: str = ""
        # Without message_start (mid-reply attach), there is no open row, but
        # the first delta still identifies the reply. None means not yet known;
        # an observed end closes that window until a new start.
        self._attached_message_id: str | None = None
        # The producer's folded PHASE at attach, and its instant when one was
        # stated. The name alone answers a question the fold cannot answer from
        # its own events — "was this phase already running when I arrived?" —
        # which is what separates an edge the fold watched (its own zero, and a
        # true one) from one it joined late (the producer's instant, or no clock
        # at all). Applied only through ``_activity_anchor``.
        self._attach_phase: str = ""
        self._attach_phase_at: float | None = None
        # Whether the fold has folded a turn-terminal event (agent_end /
        # turn_end) that no later agent_start has superseded. This is what
        # makes ``reconcile_streaming`` safe on the abort/error path: there the
        # session emits AgentEndEvent INLINE while its ``is_streaming`` flag is
        # still True (the flag clears several awaits later, in the turn's
        # ``finally``), so a mobile command landing in that window must not be
        # allowed to raise ``streaming`` back to True over the fold's correct
        # False. Seeded False so a mid-turn attach can still seed streaming up.
        self._streaming_ended = False
        # Approval/ask requests waiting on the user, FIFO. Owned sessions can
        # have several at once (a parallel tool batch); the phone renders the
        # front one and a "1 of N" badge. See push_pending/pop_pending.
        self._pending_queue: list[PendingRequest] = []
        # Optimistic user rows this fold painted whose MessageStartEvent has
        # not arrived yet, keyed by the message id the handle handed the
        # session. `absorb_user_event` pops the entry instead of scanning the
        # transcript tail: a phone steer is announced at a LATER tool boundary,
        # so assistant and tool rows push its echo out of any fixed window and
        # the tail scan repainted it (issue #231, the mobile twin of the TUI's
        # #227). Holds the TranscriptEntry itself, because the event's job is
        # to upgrade that row in place (id and image refs) rather than to
        # suppress a second one.
        #
        # An entry is retired by its own event, and otherwise by the wholesale
        # `fold_history` rebuild — the rows it described are gone and the
        # rebuilt tail carries the persisted messages instead, so a surviving
        # entry would point at a row no longer in the transcript.
        # Message IDs are strings. For a legacy handle with no ID, use the
        # row's object identity (an int), never its synthetic wire ID. Only
        # these still-pending rows are eligible for a text match in the tail.
        self._pending_user_echoes: dict[str | int, TranscriptEntry] = {}
        # Live execution-invocation boundary tracking: armed on ``AgentStartEvent``
        # unless an idle receipt or idle user prompt already opened the turn
        # immediately beforehand, and consumed by the first newly-appended
        # paintable work/trigger row.
        self._pending_invocation_start: bool = False
        self._idle_invocation_receipt_pending: bool = False
        self._idle_user_opener_pending: bool = False

    # -- history -----------------------------------------------------------

    def set_fork_point(self, anchor: str) -> bool:
        # A commit may land before its message event OR after a painted echo.
        # Keep the exact ID even if its row is not in this bounded tail yet.
        self.fork_point_id = anchor
        row = self._find(anchor)
        if row is None or row.kind != "user" or row.fork_point:
            return False
        row.fork_point = True
        self._bump()
        return True

    def fold_history(
        self,
        history: list[AgentMessage],
        *,
        invocation_start_message_ids: AbstractSet[str] = frozenset(),
    ) -> None:
        """Wholesale fold on attach: rebuild the transcript tail from the
        session's persisted history.

        Row production is delegated ENTIRELY to
        :func:`fold_messages_to_entries` — this method owns only what is
        stateful and therefore cannot live in a pure function: the
        ``_tool_rows``/``_tool_args`` correlation maps that let a LATER live
        event settle a row this seed painted, and the ``_cap_tail`` trim to
        the render window.

        WHY THE DELEGATION. This method used to carry its own copy of the
        fold, under a comment promising it could not disagree with the
        original. It did disagree: a hub steer leaked its raw
        ``<parent-message>`` XML envelope here while rendering as a clean card
        on a history page, so the phone contradicted itself one scroll gesture
        apart. Both comments asserted a contract that nothing enforced. Now
        there is one function to change, and the seed and the page cannot
        disagree because they are the same code.

        The cap is applied AFTER the fold, so the extra notice rows the fold
        now produces (refusals, failed turns, gate timeouts) compete for the
        window like any other row — ``_cap_tail`` still pins the opening user
        message so a tail full of notices cannot push the conversation's
        subject out of the seed.
        """
        from local_operator.harness.peer_cycle_display import discover_records

        records = (
            discover_records(self._peer_transcript, history[-4096:], self.projection.session_id)
            if self._peer_transcript is not None
            else self._peer_records
        )
        entries = fold_messages_to_entries(
            history,
            session_id=self.projection.session_id if self.projection.peer_cycles == 1 else None,
            peer_cycle_display_records=records,
            proof_transcript=self._peer_transcript,
            invocation_start_message_ids=invocation_start_message_ids,
        )
        from local_operator.harness.peer_cycles import remember_peer_cycle_certificate

        self._peer_replay._reset()
        self._peer_certificates.clear()
        for message in history[-4096:]:
            closed = self._peer_replay.step(message)
            if closed is not None:
                remember_peer_cycle_certificate(self._peer_certificates, closed)
        # Rebuild the correlation maps from the rows just produced. Keyed off
        # the fold's output rather than maintained during it: the pure fold
        # cannot own instance state, and its row ids are stable
        # (``{message.id}:{call.id}``), so this is a total reconstruction
        # rather than a second pass over the messages.
        self._tool_rows = {
            entry.tool_call_id: entry.id
            for entry in entries
            if entry.kind == "tool" and entry.tool_call_id
        }
        self._tool_args = {}
        for message in history:
            if isinstance(message, CustomMessage) or message.role != "assistant":
                continue
            for call in message.tool_calls:
                self._tool_args[call.id] = call.arguments or {}
        # A resumed fold starts clean: no streaming row, no half-run tools, and
        # no pending echoes — the rows those entries pointed at have just been
        # replaced wholesale, and the persisted history already carries any
        # message that was really delivered.
        self._open_message_id = None
        self._attached_message_id = None
        self._pending_user_echoes.clear()
        self._ephemeral_nested_calls.clear()
        self._tool_action_notice_ids.clear()
        self._pending_invocation_start = False
        self._idle_invocation_receipt_pending = False
        self._idle_user_opener_pending = False
        # The rebuilt transcript IS journal order; a delivery slot recorded
        # against the replaced rows has nothing left to describe.
        self.projection.steer_journal_order = {}
        # A wholesale rebuild re-decides the opener — and whether older rows
        # exist (the only reset of that sticky fact) — from the whole render.
        self.projection.transcript_opener_absent = False
        self.projection.transcript_has_older = False
        self.projection.transcript = self._cap_tail(entries)
        if self.fork_point_id is not None:
            self.set_fork_point(self.fork_point_id)
        from local_operator.mobile.peer_cycles import retained_peer_graphs

        self._peer_retained = retained_peer_graphs(
            self.projection.transcript, self.projection.session_id
        )
        self._peer_join_key = None
        # Prune the correlation maps to the surviving tail: a long history
        # pairs every historical tool call, and keeping ids whose rows were
        # cut is dead weight per rebind (and a stale hit if a call id were
        # ever reused).
        surviving = {entry.id for entry in self.projection.transcript}
        self._tool_rows = {
            call_id: entry_id
            for call_id, entry_id in self._tool_rows.items()
            if entry_id in surviving
        }
        live_call_ids = set(self._tool_rows)
        self._tool_args = {
            call_id: args for call_id, args in self._tool_args.items() if call_id in live_call_ids
        }
        self._bump()

    def fold_supplement_rows(self, rows: Iterable[Mapping[str, Any]]) -> None:
        """Seed ``projection.supplements`` from journalled ``supplement_v1`` rows.

        An owner that did NOT run the turn (a resumed or restarted session) folds
        its history from messages only, which carry no supplement, so every pin and
        card journalled before this process started would be absent from the live
        projection the relay serves. ``rows`` are the journal's newest row per
        anchor (``contract.newest_per_anchor``), the same rule a cold open applies.

        Keep-newest against what the live fold already holds, with the LIVE beat
        winning a tie: a seeded row replaces nothing at an equal version, because a
        beat that arrived first carries the generator's progress fields the durable
        row lacks. Only anchors that are rows of the current tail are taken, which
        bounds the seed at ``PROJECTION_TRANSCRIPT_LIMIT`` rows: an old turn's row
        never rides every frame for a window the phone cannot show. A seed that
        changes nothing does not bump the version, which keeps a supplement-free
        projection byte-identical.
        """
        p = self.projection
        visible = {entry.id for entry in p.transcript}
        changed = False
        for row in rows:
            anchor, version = row.get("anchor"), row.get("version")
            if (
                not isinstance(anchor, str)
                or anchor not in visible
                or not isinstance(version, int)
                or isinstance(version, bool)
            ):
                continue
            held = p.supplements.get(anchor)
            if held is not None and version <= int(held.get("version") or 0):
                continue
            p.supplements[anchor] = dict(row)
            changed = True
        if changed:
            self._bump()

    # -- events ------------------------------------------------------------

    def set_peer_cycle_source(self, records: Any, *, transcript: Any, owner_epoch: str) -> None:
        """Receive only the owner's separate frontend slot, never row details."""
        if not isinstance(owner_epoch, str) or not owner_epoch:
            return
        if owner_epoch != self._peer_owner_epoch:
            from local_operator.harness.peer_cycles import PeerCycleReplay

            self._peer_owner_epoch = owner_epoch
            self._peer_epoch += 1
            self._peer_replay = PeerCycleReplay((self.projection.session_id, self._peer_epoch))
            self._peer_certificates.clear()
            self._peer_retained.clear()
            self._peer_join_key = None
        self._peer_records, self._peer_transcript = records, transcript
        self._join_peer_cycles()

    def invalidate_peer_cycles(self) -> None:
        """Forget the join memo so the next join re-validates the same inputs.

        The memo keys on the records, rows and transcript generation; it cannot
        see the transcript INDEX becoming current, which is what turns a
        not-yet-provable record into a provable one (the validator never builds
        an index on this loop). ``bind_owner_peer_cycles`` calls this when the
        armed refresh lands.
        """
        self._peer_join_key = None

    def _join_peer_cycles(self) -> None:
        from local_operator.mobile.peer_cycles import project_peer_cycles

        p = self.projection
        signature = tuple(
            (
                row.id,
                row.kind,
                row.tool_call_id,
                row.tool_name,
                row.tool_state,
                bool(row.error),
                bool(row.images),
                bool(row.videos),
                row.text_complete,
            )
            for row in p.transcript
        )
        key = (
            self._peer_owner_epoch,
            getattr(self._peer_transcript, "_history_generation", None),
            tuple(item.get("id") for item in (self._peer_records or {}).get("records", ())),
            tuple(self._peer_certificates),
            signature,
        )
        if key == self._peer_join_key:
            return
        self._peer_join_key = key
        rows = project_peer_cycles(
            p.transcript,
            session_id=p.session_id,
            records=self._peer_records,
            transcript=self._peer_transcript,
            child_row=_peer_cycle_child_row,
            certificates=self._peer_certificates.values(),
            retained=self._peer_retained,
            view_epoch=self._peer_epoch,
        )
        from local_operator.mobile.peer_cycles import retained_peer_graphs

        self._peer_retained = retained_peer_graphs(rows, p.session_id)
        changed = rows != p.transcript or p.peer_cycles != 1
        p.transcript = rows
        p.peer_cycles = 1
        if changed:
            self._bump()

    def fold_event(self, event: AgentEvent) -> None:
        from local_operator.harness.types import PeerMessageDeliveredEvent, ToolResult

        # Typed context metadata is invisible, including to the peer grouping
        # state machine. In particular it must not reset a pending peer cycle.
        if isinstance(event, PeerMessageDeliveredEvent) and (
            event.custom_type == "session_state"
            or is_internal_transcript_notice(event.custom_type)
            or (
                event.custom_type == JOB_RESULT_MESSAGE_TYPE
                and _job_result_display(event.details) == "hidden"
            )
        ):
            return
        self._fold_event(event)
        if self.projection.peer_cycles != 1:
            return
        from local_operator.harness.peer_cycles import remember_peer_cycle_certificate

        if isinstance(event, ToolExecutionEndEvent) and (
            not isinstance(event.result, ToolResult)
            or len(event.result.text) > TOOL_OUTPUT_TAIL_CHARS
        ):
            entry_id = self._tool_rows.get(event.tool_call_id)
            row = self._find(entry_id) if entry_id else None
            if row is not None:
                row.text_complete = False
        if isinstance(event, PeerMessageDeliveredEvent):
            # Delivery shares an event class with receiver-authored bridge
            # cards. Only the declared peer kind (or its legacy empty default)
            # grants ownership; a bridge is an explicit boundary and also
            # retires any pending candidate, so a foreign delivery can never be
            # certified against an earlier genuine peer. The typed body stays
            # visible through the notice row below either way.
            if event.custom_type in ("", PEER_MESSAGE_MESSAGE_TYPE):
                if event.message_id:
                    self.note_peer_message(
                        event.body, sender=event.sender, message_id=event.message_id
                    )
                    self._peer_replay.delivered_peer(event.message_id, event.sender)
            else:
                self._peer_replay.reset_pending()
                self.note_nonpeer_delivery(
                    event.body,
                    sender=event.sender,
                    message_id=event.message_id,
                    custom_type=event.custom_type,
                    display_details=event.details,
                )
        elif isinstance(event, ToolExecutionEndEvent):
            # The live stream settles a call with a typed END EVENT; the
            # persisted ``role="tool"`` Message never reaches this fold, so the
            # same shared replay arm is fed the result object directly. Without
            # it no live cycle could ever close and the phone diverged from its
            # own history replay.
            if isinstance(event.result, ToolResult):
                closed = self._peer_replay.step_live_result(event.result)
                if closed is not None:
                    remember_peer_cycle_certificate(self._peer_certificates, closed)
        elif isinstance(event, MessageEndEvent):
            # The typed delivery already supplied this receipt. Only ACTUAL
            # assistant Messages feed the live replay; no fake model row.
            if getattr(event.message, "role", None) == "assistant":
                closed = self._peer_replay.step(event.message)
                if closed is not None:
                    remember_peer_cycle_certificate(self._peer_certificates, closed)
        self._join_peer_cycles()

    def _fold_event(self, event: AgentEvent) -> None:
        """Fold one live event. The dispatch is explicit if/elif rather than
        a registry so a new harness event type fails loudly here (AttributeError
        on construction import) instead of being silently dropped."""
        p = self.projection
        if isinstance(event, AgentStartEvent):
            p.streaming = True
            self._streaming_ended = False
            self._attached_message_id = None
            # Mirror Desktop #2318 and ``AgentEndEvent``: if a prior turn never
            # delivered ``AgentEndEvent`` before the next run starts, clear any
            # lingering turn-scoped waiting notices and ephemeral nested eval
            # sub-calls so they cannot bleed into the new turn.
            self._retire_all_tool_action_notices()
            self._retire_all_ephemeral_nested_calls()
            if self._idle_invocation_receipt_pending or self._idle_user_opener_pending:
                # Either an idle wake/peer/monitor/job receipt already claimed
                # ``invocation_start=True`` or an idle user prompt already opened
                # a fresh user run immediately before this start; either way the
                # first tool row does not need a duplicate stamp.
                self._idle_invocation_receipt_pending = False
                self._idle_user_opener_pending = False
                self._pending_invocation_start = False
            else:
                self._pending_invocation_start = True
        elif isinstance(event, AgentEndEvent):
            p.streaming = False
            self._streaming_ended = True
            self._pending_invocation_start = False
            self._idle_invocation_receipt_pending = False
            self._idle_user_opener_pending = False
            p.queued_count = 0
            # A CUT-OFF TURN IS AN ABORT, not a completion. The taxonomy flips an
            # involuntary end to `aborted=False, error=<notice>` so every
            # existing surface paints it as a failure, and this fold naively read
            # that as "the turn finished" — which silently removed the phone's
            # only recovery affordance for exactly the sessions the operator
            # reports losing (`composer.tsx` gates `interrupted — tap to resume`
            # on `stop_reason === "aborted"`, review round 1 MAJOR-1). The field
            # means "why streaming last stopped", and a turn that was cut off
            # stopped without finishing; `cut_off`/`cut_off_cause` is how the
            # session states that, so it is read here rather than inferred from
            # `aborted` alone.
            cut_off = bool(event.cut_off or event.cut_off_cause)
            p.stop_reason = "aborted" if (event.aborted or cut_off) else "completed"
            # ...and the phone's BUTTON needs to know which of the two it was:
            # "aborted" is both a deliberate stop and a cut-off, and pairing a
            # `Stopped with an error — ...` notice with a button reading
            # `interrupted — tap to resume` names one act two ways (design round
            # 2, D7). Deliberately a separate flag rather than a third
            # `stop_reason` value: the affordance is gated on `=== "aborted"`,
            # so a new token would strip it from every bundle not yet updated.
            p.cut_off = cut_off
            # MessageEnd precedes the journal append. Only a successful AgentEnd
            # is held by Session until commit; publishing earlier can latch a
            # 404 in the phone's immutable image viewer for the entire visit.
            if not (event.aborted or cut_off or event.error):
                for message in event.messages:
                    if isinstance(message, Message) and message.role == "assistant":
                        if refs := _answer_image_refs(message, self._peer_transcript):
                            row = self._find(message.id)
                            if row is not None and row.kind == "assistant":
                                row.images = refs
            # A turn cut off mid-think ends with a reasoning row still open and
            # no ``message_end`` coming; sealing it here keeps the row from
            # absorbing the NEXT call's fragments ("closes the row" is about
            # which phase owns it, and this one is over).
            self._close_reasoning_row()
            self._close_open_message()
            # Retire transient turn-scoped live rows (waiting notices and
            # ephemeral nested eval sub-calls) and mark any remaining live tool
            # rows interrupted so an aborted/cut-off turn never leaves pulsing
            # cards or ghost nested rows after streaming stops.
            self._retire_all_tool_action_notices()
            self._retire_all_ephemeral_nested_calls()
            self._retire_abandoned_tool_rows()
            if event.error:
                error_details: dict[str, Any] = {
                    "severity": (
                        "warning" if event.cut_off_cause == "runtime-retired" else "error"
                    ),
                }
                recovery = _provider_recovery_details(
                    event.error,
                    provider_failure=getattr(event, "provider_failure", None),
                    cut_off=cut_off,
                    aborted=bool(event.aborted),
                )
                if recovery is not None:
                    error_details["provider_recovery"] = recovery
                self._append(
                    TranscriptEntry(
                        id=f"err-{time.time_ns()}",
                        kind="notice",
                        text=_compact(event.error, 400),
                        details=error_details,
                        # The run ended in an error: a terminal marker, the same
                        # fact the durable fold gets from its ``:stop`` notice.
                        terminal=True,
                    )
                )
        elif isinstance(event, TurnEndEvent):
            # NOT a streaming terminal. TurnEndEvent fires after EVERY model
            # turn within a run (harness.loop yields it whenever the assistant
            # produced tool calls and the run will continue — loop.py ~589), so
            # a multi-batch turn emits several before the run ends. The session
            # keeps ``is_streaming`` True across them and clears it only after
            # AgentEndEvent, and the TUI's working line stays up the same way,
            # so the phone must too. Flipping streaming False here (and, worse,
            # latching ``_streaming_ended``) blanked the working line mid-run
            # and pinned it off. This branch previously set streaming False and
            # was harmless ONLY because the removed per-event is_streaming
            # re-read overwrote it every time; with the fold now authoritative
            # it must leave streaming alone. AgentEndEvent is the sole terminal.
            pass
        elif isinstance(event, MessageStartEvent):
            if isinstance(event.message, Message) and event.message.role == "assistant":
                entry = TranscriptEntry(
                    id=event.message.id,
                    kind="assistant",
                    text=event.message.text,
                    final=False,
                    # The condensation facts, set from the SAME fields the
                    # history fold reads, so a row cannot change meaning when a
                    # reconnect re-seeds it (the equivalence test pins it).
                    stop_reason=_stop_reason_of(event.message),
                    calls_tools=_calls_tools_of(event.message),
                )
                self._append(entry)
                self._open_message_id = event.message.id
            elif isinstance(event.message, Message) and event.message.role == "user":
                self.absorb_user_event(event.message)
        elif isinstance(event, MessageUpdateEvent):
            # Apply the same ownership check to the text and the activity
            # edge. A late delta must not restart prose on a different reply.
            if not isinstance(event.message, Message) or event.message.role != "assistant":
                return
            owner = self._open_message_id or self._attached_message_id
            if not event.message.id or (owner is not None and event.message.id != owner):
                return
            if owner is None and (event.delta or event.prose_ended):
                # A seeded history row is already closed. Check once when
                # binding a startless stream, not on every incoming token.
                if self._find(event.message.id) is not None:
                    return
                self._attached_message_id = event.message.id
            if event.delta and self._open_message_id:
                row = self._find(self._open_message_id)
                if row is not None:
                    # Append the delta; never re-read the whole message — the
                    # delta contract is what makes 30 Hz streaming cheap.
                    if event.message._inline_ui_source_version == 1:
                        if self._inline_ui_events is None:
                            from local_operator.session.runtime import inline_ui_egress

                            self._inline_ui_events = inline_ui_egress.InlineUiEvents()
                        row.text += self._inline_ui_events.dump(event)["delta"]
                    else:
                        row.text += event.delta
                    if self._pending_invocation_start and row.text.strip():
                        row.invocation_start = True
                        self._pending_invocation_start = False
        elif isinstance(event, ReasoningDeltaEvent):
            # The model's reasoning, streamed onto its own row. Display-only in
            # the same sense the event is: the row is not the assistant message,
            # never becomes one, and disappears at the next sync because the
            # reasoning is not in the durable transcript the history path
            # projects from — which is the honest rendering of a phase that has
            # no durable form.
            if event.delta:
                self._reasoning_row(event.message_id, event.delta)
        elif isinstance(event, MessageEndEvent):
            row = self._find(event.message.id)
            if row is not None:
                text = _message_text(event.message)
                if (
                    isinstance(event.message, Message)
                    and event.message.role == "assistant"
                    and event.message._inline_ui_source_version == 1
                ):
                    text = project_inline_ui(
                        text,
                        streaming=False,
                        source_version=1,
                        capabilities=frozenset({INLINE_UI_V1, INLINE_UI_IMAGE_GRID_V1}),
                    )["text"]
                row.text = text
                row.final = True
                # The provider's phase declaration arrives WITH the end frame,
                # so it is stamped here rather than at start: a lead-in frame
                # (prose that settles before its own tool row) is only
                # distinguishable from a real close once this field is on the
                # row.
                row.stop_reason = _stop_reason_of(event.message)
                row.calls_tools = _calls_tools_of(event.message)
                if self._pending_invocation_start and row.kind == "assistant" and row.text.strip():
                    row.invocation_start = True
                    self._pending_invocation_start = False
            self._inline_ui_events = None
            self._close_reasoning_row()
            self._open_message_id = None
            if isinstance(event.message, Message) and event.message.role == "assistant":
                self._attached_message_id = ""  # Closed, not an unknown attach.
        elif isinstance(event, ToolCallComposeEvent):
            # Same rekey the TUI does: the call's real id has arrived for a row
            # opened under an index-derived placeholder, so move the existing
            # row's correlation onto the real id. Without it ``_tool_row``
            # misses and appends a SECOND row for one call, and the placeholder
            # row is left composing forever because every later start/end
            # carries the real id.
            #
            # The entry's own ``id`` is deliberately left alone: clients diff
            # the transcript by row id, so re-identifying a row mid-turn would
            # read as the row being replaced. Only the correlation key moves.
            # Plain attribute read is safe HERE, unlike in the TUI: this branch
            # sits behind ``isinstance(event, ToolCallComposeEvent)``, so the
            # field is guaranteed to exist with its ``None`` default. The TUI's
            # equivalent keeps ``getattr`` because its dispatch routes on
            # ``event.type`` without re-validating, so a legacy relayed frame
            # reaches it as a bare ``AgentEvent`` (see the comment there).
            # An older runtime that omits the field arrives as ``None`` and takes
            # the falsy no-op path below.
            superseded = event.supersedes_tool_call_id
            if superseded:
                entry_id = self._tool_rows.pop(str(superseded), None)
                if entry_id is not None:
                    self._tool_rows[event.tool_call_id] = entry_id
                    promoted = self._find(entry_id)
                    if promoted is not None:
                        promoted.tool_call_id = event.tool_call_id
            # A row's DEFAULT state is `interrupted` — the class for "no
            # outcome yet" (``mobile.types`` documents the choice) — so the
            # terminal-state guard cannot read the state alone: the row this
            # very frame is about to mint carries the same value a settled row
            # does, and treating it as settled would leave every fresh
            # announcement stuck at the default instead of going
            # `composing`/`queued`. `pre_existing` is what separates them: the
            # row existed BEFORE this frame, or this frame creates it. Computed
            # AFTER the rekey above, so a promotion frame (the real id arriving
            # for a placeholder row) is correctly seen as an existing row.
            pre_existing = event.tool_call_id in self._tool_rows
            # THE NEVER-RUN ENDING IS EXEMPT from the settle-only refusal, the
            # same contract line the TUI's composing gate carries (design
            # review): a compose frame with `not_run_reason` is a verdict, not
            # a dictation — no gate ran, a divert is impossible, and a call
            # that died before asking the user must stay visible exactly as
            # with the engine off. `settle=True` admits the mint; the arm
            # below settles it.
            row = self._tool_row(
                event.tool_call_id,
                event.tool_name,
                settle=bool(event.not_run_reason),
            )
            if row is None:
                # `display.hide_cross_session`: the frame is consumed with
                # nothing painted — `_tool_row` refused to mint (see there),
                # and a row built under flag-off would have been found above.
                return
            # Three endings to one dictation, in the frames the producer sends:
            #
            # * an ordinary frame — the model is still writing the call;
            # * `dictation_complete` — it has stopped, and the call may still be
            #   waiting behind a sibling's execution group (or for a group the
            #   turn never reached), so the row says `queued` rather than going
            #   on claiming the model is dictating something it finished
            #   writing. The TUI landed the same state in the same commit; the
            #   phone was the surface that used to keep the lie after the row
            #   above it had stopped;
            # * `not_run_reason` — it will never run (planning failure,
            #   duplicate id, steering skip), and the reason is the harness's
            #   own. Settled here rather than left to the client, because a
            #   phone has no retirement pass to fall back on.
            #
            # Both new fields are read off the model rather than with
            # `getattr`, unlike the TUI: this branch is behind an
            # ``isinstance`` check, so an older runtime's frame carries the
            # defaults (`False`/`None`) and takes the composing path below —
            # today's behaviour, unchanged.
            #
            # A row that has already STARTED outgrows the whole announcement,
            # and the TUI returns from its handler for exactly this case (its
            # running registry). The phone needs the guard too: a replayed
            # terminal frame for a call whose twin's start already landed would
            # otherwise relabel a running row `failed` — or, because the
            # terminal frame also carries `dictation_complete`, walk it BACK to
            # `queued`. Note the arms are exclusive on purpose: falling through
            # to them is the bug, not the fallback.
            #
            # `interrupted` is in the tuple for the same reason `done`/`failed`
            # are: it is a TERMINAL state a settled-by-end row can hold (a
            # marked abort end, or this very verdict applied once), and a late
            # frame for that call must not touch it — review round 1 measured
            # all three ways this leaked: a late duplicate-id twin verdict
            # re-reddened a user-stopped row, a late skipped verdict overwrote
            # the abort receipt, and an older dictation frame walked the row
            # back to `composing` (the state this guard exists to prevent).
            # Gated on `pre_existing` because the tuple's new member is ALSO
            # the freshly-created default — see above.
            started = pre_existing and row.tool_state in (
                "running",
                "done",
                "failed",
                "interrupted",
            )
            if event.not_run_reason:
                if not started:
                    # The verdict's FAULT class decides the tier, mirroring the
                    # TUI: {skipped, aborted} means the operator redirected or
                    # stopped the call, so the row takes the phone's own
                    # `interrupted` tier rather than the red failure the
                    # planning faults keep. The reason text is kept and shown
                    # either way — it is the row's whole content behind a tap.
                    if getattr(event, "not_run_kind", None) in INTERRUPTED_FAULTS:
                        row.tool_state = "interrupted"
                    else:
                        row.tool_state = "failed"
                    row.error = _compact(event.not_run_reason, 200)
                    # The reason in the one-line summary too: the row is all a
                    # phone shows by default, and "this call never ran, here is
                    # why" is the whole content of that fact.
                    row.summary = row.error
            elif started:
                pass
            elif event.dictation_complete:
                row.tool_state = "queued"
                row.summary = event.intent or f"waiting to run {event.tool_name}"
            else:
                row.tool_state = "composing"
                row.summary = event.intent or f"dictating {event.tool_name}"
            row.intent = event.intent or ""
            row.details["argument_bytes"] = event.argument_bytes
        elif isinstance(event, ToolExecutionStartEvent):
            row = self._tool_row(event.tool_call_id, event.tool_name)
            if row is None:
                # `display.hide_cross_session`: a start with no row to run —
                # nothing painted, and no start bookkeeping for a row that
                # does not exist (see `_tool_row`).
                #
                # THE SETTLE-ONLY ASK IS THE ONE EXCEPTION, and it is not a
                # row: the fold refuses to mint under the queued engine (§3),
                # but the identity THIS frame carries — args and the start
                # instant — is exactly what the settle arm's mint later reads
                # for the raise's receipt row (`_tool_details`, `elapsed_s`),
                # and the END frame does not carry it. Recorded here, popped
                # by the end arm either way (a divert's `_drop_tool_row`).
                if is_settle_only_ask(event.tool_name, queued_engine=self._queued_engine):
                    stated = _stated_epoch(event.started_at_epoch)
                    self._tool_started_at[event.tool_call_id] = (
                        monotonic_from_epoch(stated) if stated is not None else time.monotonic()
                    )
                    self._tool_args[event.tool_call_id] = event.args
                return
            row.tool_state = "running"
            # The failure TEXT goes with the failure STATE. This row may have
            # been settled by a never-run verdict before its call started — two
            # calls sharing an id, the loser settling the row and the winner
            # running it — and the renderer draws `error` as a red danger line
            # inside the expansion for ANY state, so the phone would otherwise
            # keep `Duplicate call id '…' skipped.` over a row that succeeded,
            # and `hasDetails` true because of it.
            row.error = ""
            _set_tool_summary(row, event.tool_name, event.args)
            row.intent = event.intent or row.intent
            # The call's OWN start instant where the producer stated one. A
            # start event this fold sees LATE — the fold was built at attach, the
            # stream was relayed, the event was redelivered — would otherwise be
            # dated from this fold's arrival, which is the fabricated zero the
            # operator's report is about: both the row's elapsed reading and the
            # duration its end event measures are taken from this instant. No
            # stated epoch keeps today's behaviour, which for a genuinely live
            # start IS the call's start (the row appears with the event that
            # began it) and for a late one is the arrival instant the end event's
            # own ``duration_s`` corrects.
            stated = _stated_epoch(event.started_at_epoch)
            self._tool_started_at[event.tool_call_id] = (
                monotonic_from_epoch(stated) if stated is not None else time.monotonic()
            )
            self._tool_args[event.tool_call_id] = event.args
        elif isinstance(event, ToolExecutionUpdateEvent):
            row = self._tool_row(event.tool_call_id, event.tool_name)
            if row is None:
                # `display.hide_cross_session`: an update for a row that was
                # never minted — consumed, nothing painted.
                return
            # Partial output means the call IS running. Normally the start
            # event already said so, but a relayed stream can deliver an
            # update whose start was dropped, and such a row would otherwise
            # keep the factory default — which must never be a state this
            # path can observe to be false.
            if row.tool_state not in ("done", "failed"):
                row.tool_state = "running"
            text = getattr(event.partial_result, "text", "") or ""
            if text:
                row.details["partial"] = text[-TOOL_OUTPUT_TAIL_CHARS:]
            # The canonical live bag folds through VERBATIM (see
            # ``LIVE_IMAGE_DETAIL_KEYS``): a key the update carries is copied
            # — `None` included, which is the canonical "no provider value"
            # statement — and a key it does not carry is left alone.
            live_details = event.partial_result.details
            if live_details:
                for key in LIVE_IMAGE_DETAIL_KEYS:
                    if key in live_details:
                        row.details[key] = live_details[key]
        elif isinstance(event, ToolExecutionEndEvent):
            # A settling call's waiting instruction no longer holds, and any
            # ephemeral nested ``eval`` sub-calls it spawned retire with it so
            # live counts and tail rows match durable replay.
            self._retire_tool_action_notice(event.tool_call_id)
            self._retire_ephemeral_nested_calls(event.tool_call_id)
            if is_ask_gate_divert_details(event.result.details):
                # THE DIVERT SETTLES NOTHING (design docs/design/ask-gate.md
                # §3): the result carries the gate's hidden marker, so no row
                # may settle for the call — under the queued engine none was
                # minted (the settle-only refusal in `_tool_row`), and a fold
                # that mounted one before the mode was knowable drops it here
                # (the settle-marker half of the mixed-build fallback).
                self._drop_tool_row(event.tool_call_id)
                return
            if is_quiet_turn_result(event.result):
                # THE QUIET RESULT SETTLES NOTHING (design §5, S1): the marker
                # is the quiet end's own fact, read off the result at the same
                # seam the divert check above reads it. `_tool_row`'s name gate
                # refuses the mint; this drop is the marker-read half, so a row
                # this fold already holds for the call is retired rather than
                # settled — the pair's end can only ever paint nothing.
                self._drop_tool_row(event.tool_call_id)
                return
            row = self._tool_row(event.tool_call_id, event.tool_name, settle=True)
            if row is None:
                # `display.hide_cross_session`: an end for a row that was never
                # minted — there is nothing to settle, and nothing was ever
                # tracked for it (see `_tool_row`).
                return
            # THE SUMMARY AT THE SETTLE MINT (Q-5, round 2): the start arm's
            # suppression defers this row to THIS event, so it is born with no
            # summary — while the gate-off live start arm above sets it from
            # the same args and every replay paints it from the call's
            # arguments (`fold_messages_to_entries`'s call-row creation). One
            # call, three paints, one field: without this the phone's row
            # visibly changed on reconnect and gate-on and gate-off renders
            # differed on the summary cell. The stashed args ARE the start
            # frame's args (the stash is written beside the suppression), so
            # the three paints cannot drift. With no stash a native file call
            # can still recover its target from the result below.
            stashed_args = self._tool_args.get(event.tool_call_id)
            if stashed_args is not None:
                _set_tool_summary(row, event.tool_name, stashed_args)
            # An end is where a settle-only ask's ONE row is created: the
            # `settle=True` above admits the mint for a RAISE (a divert
            # returned before it), so the receipt row appears at settle on the
            # phone exactly as it does in the TUI.
            result = event.result
            # The call's FAULT class, when its emitter marked one, decides the
            # tier first: {skipped, aborted} is an interruption (the user
            # stopped the run, or steering skipped the call) rather than the
            # red `failed` the is_error reading alone paints. Read RAW from the
            # result's details — the same value the TUI settles on, so the two
            # surfaces cannot disagree about one call.
            details = result.details
            fault = details.get(FAULT_KEY) if isinstance(details, Mapping) else None
            if fault in INTERRUPTED_FAULTS:
                row.tool_state = "interrupted"
            else:
                row.tool_state = "failed" if result.is_error else "done"
            # From the instant this fold holds for the call: its own observation
            # of the start, or the producer's seeded epoch
            # (``reconcile_clocks``), so a call that began BEFORE this fold
            # existed reports the duration it really ran rather than the time
            # since the phone attached. The default is the honest answer for a
            # call with no start at all — nothing to measure, which is exactly
            # what today's code measured — and the producer's own
            # ``duration_s``, when it stated one, is the authoritative half.
            measured = time.monotonic() - self._tool_started_at.pop(
                event.tool_call_id, time.monotonic()
            )
            row.elapsed_s = round(
                event.duration_s if event.duration_s is not None else measured,
                1,
            )
            row.diff_added, row.diff_removed = _diff_counts(result.details)
            # The live settle twin of the fold's arm above: same args (the
            # stash is still held here — `_tool_details` pops it below), same
            # details, so a watched call and its replay paint one summary.
            settled_summary = _settled_tool_summary(
                event.tool_name,
                self._tool_args.get(event.tool_call_id, {}),
                result.details,
                summary=row.summary,
                failed=row.tool_state == "failed",
            )
            if settled_summary is not None:
                row.summary = settled_summary
            if result.is_error:
                row.error = _compact(result.text, 200)
            # Output-artifact media rides the live row as the same lazily
            # fetched references the history fold attaches: the result's
            # content is walked by the one shared index (see
            # ``_image_refs_for_content``), so a phone watching live shows
            # a generated image the moment the call settles — and after a
            # reconnect the replayed row shows the identical references.
            # The video family rides beside it on its own index, which is
            # what the card's player fetches through the attachment route.
            refs = _image_refs_for_content(
                result.content if isinstance(result.content, list) else None
            )
            if refs:
                row.images = refs
            video_refs = _video_refs_for_content(
                result.content if isinstance(result.content, list) else None
            )
            if video_refs:
                row.videos = video_refs
            row.files = _file_refs_for_content(
                result.content if isinstance(result.content, list) else None
            )
            row.details = self._tool_details(
                self._tool_args.pop(event.tool_call_id, {}),
                result.text,
                result.details,
                tool_name=row.tool_name,
            )
        elif isinstance(event, NoticeEvent):
            if event.attention == "user_action":
                call_id = (event.tool_call_id or "").strip()
                text = _compact(event.text, 400)
                # Mirror ``frontend_state.py`` and Desktop #2318: keep a
                # transient waiting instruction ONLY while the exact tool call
                # is running, replacing any prior waiting notice for that call.
                # Stale or unlinked notices are dropped so they never linger in
                # settled transcripts.
                if not call_id or not text or not self._is_running_tool_call(call_id):
                    return
                self._retire_tool_action_notice(call_id)
                entry = TranscriptEntry(
                    id=f"nt-action-{call_id}",
                    kind="notice",
                    text=text,
                    details={
                        "severity": event.kind,
                        "attention": "user_action",
                        "tool_call_id": call_id,
                    },
                )
                self._append(entry)
                self._tool_action_notice_ids[call_id] = entry.id
            else:
                # ``kind`` rides into ``details`` as the phone's ``severity``. This
                # fold is the phone's ONLY view of a LIVE notice, `NoticeRow` reads
                # the glyph and the ink from that field alone, and dropping it drew
                # every live warning as the quiet ``·`` in ``text-ink-dim`` -- the
                # tier this surface's own test file calls "a receipt nobody has to
                # read" -- while the SAME event, replayed after a reconnect, took
                # the branch below and rendered amber ``!``. One event, two inks,
                # decided by whether the client attached before or after it
                # (design round 1, D1; measured, replay ``{'severity': 'warning'}``
                # against live ``{}``). The three kinds map 1:1 onto the phone's
                # ``info|warning|error``.
                self._append(
                    TranscriptEntry(
                        id=f"nt-{time.time_ns()}",
                        kind="notice",
                        text=_compact(event.text, 400),
                        details={"severity": event.kind},
                    )
                )
        elif isinstance(event, SteeringDeliveredEvent):
            p.queued_count = max(0, p.queued_count - event.count)
        elif isinstance(event, SubagentStartEvent):
            self._subagents[event.job_id] = SubagentRow(
                job_id=event.job_id, label=event.label, status="running"
            )
            self._subagent_started_at[event.job_id] = time.monotonic()
            # A fresh start (or resume) has not settled in its current run.
            self._subagent_settled_at.pop(event.job_id, None)
        elif isinstance(event, SubagentProgressEvent):
            row = self._subagents.get(event.job_id)
            if row is not None:
                row.progress = event.progress
                row.elapsed_s = round(
                    time.monotonic() - self._subagent_started_at.get(event.job_id, time.monotonic())
                )
        elif isinstance(event, SubagentEndEvent):
            row = self._subagents.get(event.job_id)
            if row is None:
                row = SubagentRow(job_id=event.job_id, label=event.label)
                self._subagents[event.job_id] = row
            row.status = event.status  # type: ignore[assignment] — Literal matches
            self._subagent_settled_at[event.job_id] = time.time()
            row.progress = ""
            # result_text is a preview (recoverable via the child transcript);
            # error_text is carried generously because it is NOT in the
            # transcript and the wire value is the only copy the phone renders.
            # Both preserve newlines so a multi-line handoff/trace stays legible.
            row.result_text = _compact_multiline(event.result_text or "", SUBAGENT_OUTCOME_CHARS)
            row.error_text = _compact_multiline(event.error_text or "", SUBAGENT_ERROR_CHARS)
            row.elapsed_s = round(
                time.monotonic() - self._subagent_started_at.pop(event.job_id, time.monotonic())
            )
        elif isinstance(event, CompactionStartEvent):
            entry = TranscriptEntry(
                id=f"cx-{time.time_ns()}",
                kind="compaction",
                text="compacting context…",
                final=False,
            )
            self._append(entry)
            self._open_compaction_id = entry.id
        elif isinstance(event, CompactionEndEvent):
            row = self._find(self._open_compaction_id)
            self._open_compaction_id = None
            if row is not None:
                row.final = True
                row.text = (
                    f"context compacted {event.tokens_before:,} → " f"{event.tokens_after:,} tokens"
                    if event.success
                    else "context compaction failed"
                )
        elif isinstance(event, RetryStartEvent):
            note = f"retrying ({event.attempt}): {_compact(event.error, 120)}"
            if event.fallback_model:
                note += f" — falling back to {event.fallback_model}"
            self._append(TranscriptEntry(id=f"rt-{time.time_ns()}", kind="notice", text=note))
        elif isinstance(event, RetryEndEvent):
            pass  # the retry row already reads; success is the next assistant row
        elif isinstance(event, ModelChangeEvent):
            # The composer chip and the session-list model must name the
            # model ACTUALLY answering. A display that kept the selected
            # primary after a quota fallback is the stale chip the phone
            # showed while Grok was serving.
            p.model_label = f"{event.provider}/{event.model_id}"
            if event.effort:
                p.effort = event.effort
        elif isinstance(event, SupplementProgressEvent):
            # Turn supplements (memo §3.1 row 18; P5's sibling map). The beat is
            # SELF-REPLACING by construction (§2.7), so this is a keep-newest fold
            # per anchor: a lower version than the one held is a replay or an
            # out-of-order delivery and never overwrites state the reader already
            # saw. The value is the beat's own fields (the live shape); the durable
            # row, which carries the same keys plus the generator's detail lines,
            # is what ``durable.py`` fills from the journal on a cold open.
            held = p.supplements.get(event.anchor)
            if held is None or event.version >= int(held.get("version") or 0):
                beat = {
                    "anchor": event.anchor,
                    "job": event.job,
                    "version": event.version,
                    "state": event.state,
                    "stage": event.stage,
                    "elapsed_s": event.elapsed_s,
                    "files": list(event.files),
                    "components": list(event.components),
                    "error": event.error,
                    "error_type": event.error_type,
                }
                # Sounds ride the beat only when it has one: the event serializer's
                # own absence rule, so a beat with no audio keeps the exact bytes
                # this fold produced before the field existed (the frame pins hold
                # supplement-free projections to the parent's bytes).
                if event.sounds:
                    beat["sounds"] = [dict(item) for item in event.sounds]
                # The bound's disclosure is part of the list: 200 shown + no count
                # reads as a complete list on the phone until a cold open restores
                # the row's own ``sounds_more``. Same absence rule (zero is no fact).
                if event.sounds_more:
                    beat["sounds_more"] = int(event.sounds_more)
                # The withheld notice, same absence rule: a refusal the live beat drops
                # is a refusal the phone never shows until a cold open.
                if event.withheld:
                    beat["withheld"] = [dict(item) for item in event.withheld]
                if event.withheld_more:
                    beat["withheld_more"] = int(event.withheld_more)
                p.supplements[event.anchor] = beat
        # Unknown events are dropped by design: the fold renders a SUBSET of
        # the harness taxonomy (the phone has no use for wake/loop internals),
        # and ``extra="allow"`` on AgentEvent means matching must stay
        # structural, not exhaustive-by-name.
        self._sync_subagents()
        self._derive_activity(event)
        self._bump()

    # -- user turns --------------------------------------------------------------

    def note_user_message(
        self, text: str, *, steer: bool = False, message_id: str | None = None
    ) -> None:
        """Append the user's own message to the transcript. Called by the
        handle's prompt/steer path, because the harness only emits
        MessageStartEvent for ASSISTANT messages — a live user prompt never
        reaches the fold as an event, so without this the phone showed the
        agent's reply with no sign of what the human asked (and, for a
        phone-sent prompt, no echo of the tap at all).

        ``message_id`` is the id the handle handed the session for this very
        message (the ``ContinuationCommand`` id, which becomes the ``Message``
        id). Recorded in the pending-echo registry so :meth:`absorb_user_event`
        recognises the eventual event as THIS row rather than guessing from the
        transcript tail — see that method for why the guess was wrong. Omitted
        by callers with no id to offer, which keeps the legacy tail match.

        The row carries ``user_row_text(text)``, not the raw argument: the
        handle may hold the EXPANDED payload a ``$skill`` invocation persists
        (the TUI expands at submit), and painting that verbatim showed the whole
        SKILL.md body on the phone — including as a phone steer's own echo —
        until the next full repaint replaced the row with the stripped one
        (SKM-D2). One helper, so the live row and both replay folds agree by
        construction.
        """
        entry = TranscriptEntry(
            # Synthetic id when the handle has none: the row still needs a
            # unique key for the web client's list reconciliation, and the
            # registry below is what carries the correlation instead.
            id=message_id or f"user-{time.time_ns()}",
            kind="steer" if steer else "user",
            text=user_row_text(text),
            final=True,
        )
        self._append(entry)
        if not self.projection.streaming and not steer:
            self._idle_user_opener_pending = True
        self._pending_user_echoes[message_id or id(entry)] = entry
        self._bump()

    def note_nonpeer_delivery(
        self,
        text: str,
        *,
        sender: dict[str, Any] | None = None,
        message_id: str | None = None,
        custom_type: str | None = None,
        display_details: dict[str, Any] | None = None,
    ) -> None:
        """Keep a NON-peer typed delivery visible as its own boundary row.

        A ``team_bridge_message`` (or any future custom kind) travels the same
        event class as a peer delivery, but it is a receiver-authored card, not
        peer provenance: it must never open or extend a peer cycle. Dropping it
        entirely hid a real delivery from the phone (the observed C1-2 RED), so
        it paints as a notice carrying its own message id, sender and ORIGINAL
        custom kind. It is never a ``peer_message`` row, never participates in
        proof, and any reserved ``peer_cycle`` stamp is stripped.

        ``custom_type`` rides under ``custom_kind`` -- a DISPLAY key, not a
        provenance one: only the declared peer kind grants ownership, and that
        decision is made by the caller BEFORE this method is reached (§ the
        ``PeerMessageDeliveredEvent`` arm). The phone tolerates detail keys it
        does not read, so this stays additive on the wire."""
        # Match the history fold: context snapshots must not become optimistic
        # delivery rows, consume the tail budget, or emit a changed frame.
        if (
            custom_type == "session_state"
            or is_internal_transcript_notice(custom_type)
            or (
                custom_type == JOB_RESULT_MESSAGE_TYPE
                and _job_result_display(display_details) == "hidden"
            )
            or cross_session_hidden()
        ):
            return
        # The account-change notice is never a phone row (operator ruling
        # 2026-11-23; see the history fold's arm). No producer delivers it as an
        # event today, but this is the live fold's one custom-delivery entry, so
        # it refuses the type here too rather than trusting that stays true.
        if custom_type == SESSION_BINDING_NOTICE_MESSAGE_TYPE:
            return
        if message_id and any(row.id == message_id for row in self.projection.transcript):
            return
        details: dict[str, Any] = {"notice_kind": "cross_session_boundary"}
        if isinstance(sender, dict) and sender:
            details["sender"] = {
                key: value
                for key, value in sender.items()
                if key not in ("bridge_receipt", "bridge_receipt_source")
            }
        if custom_type == "team_bridge_message" and display_details:
            details.update(projected_display_receipt(display_details))
        if custom_type == "team_bridge_message":
            # The card/envelope the model reads is not the row's human text; the
            # history fold builds the same line, so live and replay agree.
            text = _bridge_receipt_line(display_details)
        elif custom_type == JOB_RESULT_MESSAGE_TYPE:
            source = display_details or {}
            text, result_details = _job_result_notice(text, source)
            if not text.strip() and not _has_media_job_result_receipt(source):
                return
            details.update(result_details)
        elif custom_type == MONITOR_PROMPT_MESSAGE_TYPE:
            details.update(_monitor_prompt_details(display_details))
        if custom_type:
            details["custom_kind"] = _compact(custom_type, _NOTICE_CHARS)
        entry = TranscriptEntry(
            id=message_id or f"nonpeer-{time.time_ns()}",
            kind="notice",
            text=_compact(text, _NOTICE_CHARS),
            details=details,
            custom_type=custom_type or "",
        )
        if (
            not self.projection.streaming
            and not self._idle_invocation_receipt_pending
            and _is_mobile_invocation_start_candidate(entry)
        ):
            entry.invocation_start = True
            self._idle_invocation_receipt_pending = True
            self._idle_user_opener_pending = False
        self._append(entry)
        self._bump()

    def note_peer_message(
        self, text: str, *, sender: dict[str, Any] | None = None, message_id: str | None = None
    ) -> None:
        """Optimistic echo of an inbound cross-session (`lop send`) message.

        Same reason as ``note_user_message``: the handle calls this the instant
        it delivers a peer message so an attached phone paints the peer card
        immediately, rather than waiting for the next full projection repaint.
        The row carries the sender identity in ``details`` for the label."""
        if cross_session_hidden():
            # `display.hide_cross_session`: nothing to echo — the row would be
            # the very thing the flag hides. No append and no `_bump`: nothing
            # changed on screen, so there is no frame to push. The durable
            # history keeps the message; a repaint under flag-off shows it.
            return
        if message_id and any(row.id == message_id for row in self.projection.transcript):
            return
        entry = TranscriptEntry(
            id=message_id or f"peer-{time.time_ns()}",
            kind="peer_message",
            text=text,
            details={"sender": sender or {}},
            final=True,
        )
        if not self.projection.streaming and not self._idle_invocation_receipt_pending:
            entry.invocation_start = True
            self._idle_invocation_receipt_pending = True
            self._idle_user_opener_pending = False
        self._append(entry)
        self._bump()

    def absorb_user_event(self, message: Message) -> bool:
        """Fold a live user ``MessageStartEvent``. The session emits these for
        user turns now, so a prompt from ANY front end reaches the fold — the
        TUI→phone direction that was missing. Returns True when it added the
        row; False when the row was already there (the handle's optimistic
        ``note_user_message`` echo for a phone-sent prompt), so the same
        message never appears twice on the phone.

        De-duped against an explicit registry keyed by MESSAGE ID, not by a
        scan of the transcript tail (issue #231). A phone STEER is announced
        only when the drain takes it, at a later tool boundary, so assistant
        and tool rows land between the echo and its event and push the echo out
        of any fixed-size window — the three-entry scan this replaces repainted
        the steer the moment that happened. The id is exact and order-free,
        which also fixes the mirror-image failure the window had: a genuinely
        distinct message whose words collide with a recent row was swallowed.

        The in-place UPGRADE is preserved and load-bearing: a phone-sent prompt
        is echoed WITHOUT image refs (the handle holds only the wire images),
        so when the real event arrives carrying the attachments the echoed row
        takes the message's id and refs rather than being skipped — otherwise
        the thumbnails never appear for the sender.
        """
        if not isinstance(message, Message) or message.role != "user":
            return False
        # Mirror the history fold: a recovery event is model context, not a
        # user message, even when replayed by an older unstamped producer.
        if is_harness_injection(message) or is_harness_chrome(message.text):
            return False
        text = message.text
        refs = _image_refs(message)
        # The row this fold PAINTS, decided by the helper both replay folds use.
        # Envelope and marker detection below keep reading the RAW text: those
        # are facts about the producer's message, not what the row displays. A
        # `$skill` invocation persists as its expanded payload, so a live row
        # built from `text` showed the whole SKILL.md body until the next full
        # repaint — the very leak the replay folds already fixed (SKM-D2).
        row_text = user_row_text(text)
        # Echo reconciliation runs BEFORE the envelope branch, not after. A
        # message whose text matches the envelope shape can still be one the
        # phone sent (a user quoting the wrapper, or a phone-issued steer);
        # taking the envelope branch first left that echo unreconciled, so the
        # row double-rendered under one id — and the surviving echo displayed
        # the raw XML this whole path exists to suppress. Resolving the echo
        # once, here, also keeps the two arms from growing separate copies of
        # the registry/tail-scan rules.
        entry = self._pending_user_echoes.pop(message.id, None)
        if entry is None:
            # REDELIVERY IS A NO-OP. A row already carrying this message id was
            # reconciled by an earlier delivery of the same event (a relayed
            # stream, a replayed seed); appending it again painted the message
            # twice, and with ``steer_journal_order`` a second pass would also
            # re-anchor the steer past rows that arrived since. Exact id, so a
            # distinct message with the same words is never swallowed.
            if any(row.id == message.id for row in self.projection.transcript):
                return False
            # Legacy handles have only the displayed text to match. Consume
            # their echo once; a repeated prompt from another surface must
            # never re-key a committed row (including inherited fork history).
            for candidate in reversed(self.projection.transcript[-3:]):
                if candidate.kind in ("user", "steer") and candidate.text == row_text:
                    entry = self._pending_user_echoes.pop(id(candidate), None)
                    if entry is not None:
                        break
        marker = hub_receipt_marker(message)
        marker_body: str | None = None
        marker_facts: dict[str, Any] | None = None
        if marker is not None:
            marker_body, marker_facts = hub_receipt_fields({**marker, "text": text})
        # Stamped-but-INVALID markers stay human, for the durable fold's
        # reason (review round 3, R3-1 acceptance): the legacy envelope parse
        # below only ever runs for rows the modern producer never touched.
        # A VALID marker keeps this branch exactly as it was — only the
        # malformed case is withheld from the body guess.
        parent_message = (
            None
            if marker is None and hub_receipt_stamped(message)
            else extract_parent_message(text)
        )
        if entry is not None:
            # Adopt the persisted identity either way: the row was keyed by the
            # command id (or a synthetic one), and the message id is what later
            # history folds and the web client's list reconciliation agree on.
            entry.id = message.id
            entry.fork_point = entry.kind == "user" and entry.id == self.fork_point_id
            if entry.kind == "steer":
                self._note_steer_delivery(entry)
            if marker_body is not None and marker_facts is not None:
                # The echo captured the envelope verbatim; the marker carries
                # the typed provenance, so the reconciled row matches what the
                # durable fold will render for it later — body AND facts.
                entry.kind = (
                    "subagent_message"
                    if marker_facts.get("direction") == "to_parent"
                    else "parent_message"
                )
                entry.text = marker_body
                entry.details = marker_facts
            elif parent_message is not None:
                # The echo captured the model-facing envelope verbatim. Rewrite
                # it in place to the parent's own words so the reconciled row
                # matches what the durable folds will render for it later.
                entry.kind = "parent_message"
                entry.text = parent_message.body
            if refs and not entry.images:
                entry.images = refs
            entry.files = _file_refs(message)
            if _is_mobile_invocation_user_clear(entry):
                self._pending_invocation_start = False
                self._idle_invocation_receipt_pending = False
            return False
        if marker_body is not None and marker_facts is not None:
            # A hub steer delivered mid-turn announces itself as a user
            # MessageStartEvent; the marker is the positive provenance the
            # producer wrote, so the live fold and its later history page agree
            # about kind, body and facts without either re-reading the XML.
            self._append(
                TranscriptEntry(
                    id=message.id,
                    kind=(
                        "subagent_message"
                        if marker_facts.get("direction") == "to_parent"
                        else "parent_message"
                    ),
                    text=marker_body,
                    details=marker_facts,
                    final=True,
                    # Same rule as the durable fold above and the echoed row
                    # beside it: the receipt keeps the source's image refs
                    # (original id/index) rather than dropping them on
                    # reclassification (review round 3, R3-3).
                    images=refs,
                    files=_file_refs(message),
                )
            )
            return True
        if parent_message is not None:
            # Legacy rows written before the marker existed: a hub steer
            # delivered mid-turn whose text is the model-facing envelope. The
            # phone renders the parent's own words, never the XML — the same
            # rule the durable folds apply, so a live delivery and its later
            # history page agree about the row.
            self._append(
                TranscriptEntry(
                    id=message.id, kind="parent_message", text=parent_message.body, final=True
                )
            )
            return True
        self._append(
            TranscriptEntry(
                id=message.id,
                kind="user",
                text=row_text,
                images=refs,
                files=_file_refs(message),
                final=True,
            )
        )
        return True

    def note_prompt_rejected(self, reason: str) -> None:
        """A quiet notice that a phone prompt did NOT land (the session
        rejected it — busy or compacting). The user row is never echoed, so
        without this the tap would look like it vanished into nothing."""
        self._append(
            TranscriptEntry(
                id=f"rej-{time.time_ns()}",
                kind="notice",
                text=_compact(f"not sent: {reason}", 200),
            )
        )
        self._bump()

    # -- working line (TUI WorkingBlock's phone counterpart) -------------------

    def _set_activity(
        self,
        label: str,
        *,
        phase: str,
        epoch: float | None = None,
        edge: bool = True,
        restart_clock: bool = False,
    ) -> None:
        """Update the working line's label and date the phase it belongs to.

        The clock is (re)computed when the PHASE changes, when ``restart_clock``
        forces one, and on the fold's first label; a same-phase relabel keeps
        the instant it already holds. That is the TUI's rule — ``WorkingBlock``'s
        phase clock moves when the phase moves, so the elapsed number is the
        PHASE's age — and it is why a batch's second announcement or an intent
        revised mid-call no longer restarts a number the producer never
        restarted either.

        ``phase`` is the producer's own word for the kind of work this label
        names (``ACTIVITY_PHASE_*``, imported from ``session/frontend_state`` so
        both surfaces match the same strings). ``epoch`` is an instant a
        producer STATED for this very work — the ``tool_execution_start``
        event's ``started_at_epoch`` — and it outranks every inferred instant:
        for a running call the call's own start is the finer anchor the phase
        fold deliberately does not supply, since a batch's phase edge is its
        FIRST call's start and a narrowed label must not report a shed
        sibling's age (the TUI's D9).

        ``edge`` says whether THIS event is the phase's beginning as far as this
        fold can tell. When it is, the fold's own instant for it is a TRUE zero
        — the TUI's widget does the same with its phase clock, and the producer
        restamps at those events for the phases it re-zeroes — so the phone
        paints ``0s`` from the first frame and counts up. When the fold joined a
        phase already in flight, ``_activity_anchor`` decides between the
        producer's own instant and NO clock at all.

        ``restart_clock`` marks an edge this fold OBSERVED for itself, so its
        instant is now — a turn boundary, a tool finishing — and any attach-time
        reading for that phase is dropped rather than allowed to date it.
        """
        p = self.projection
        if restart_clock:
            self._drop_attach_anchor()
        if restart_clock or phase != self._activity_phase or self._activity_started_at is None:
            self._activity_started_at = self._activity_anchor(phase, epoch, edge=edge)
        self._activity_phase = phase
        p.activity = label
        if self._activity_started_at is None:
            # No instant to date this phase from: publish the ABSENCE rather than
            # a zero, which is the whole point of the nullable field.
            p.activity_started_s = None
        else:
            self.redate_from_phase()

    def redate_from_phase(self) -> None:
        """Re-date the published band age from THIS fold's phase instant.

        ``activity_started_s`` is otherwise a number written when the phase last
        moved, and the long phases are exactly the ones with no band event in
        them: prose streams deltas that do not re-enter the label's arm, and a
        running call has no arm at all. A frame built mid-phase therefore
        carried the age as of the last edge, and a viewer that attached on it
        painted that stale number — at a known zero, ``0s`` counting from its
        own mount, which is the operator's reported defect rendered as a
        fabricated zero on the one surface this change is about (review round 3,
        MAJOR 1).

        Called at every frame build (the runtime's push, the handle hand-off)
        rather than on a timer: those are the moments the number becomes an
        answer to "how long has this been going". The client needs no change — a
        fresher number simply re-seeds it.

        A fold that has never adopted a phase writes NOTHING here. Ownership is
        the rule, and it is load-bearing: the projection object can be SHARED
        with the fold that does own the age — the runtime builds its own
        ``ProjectionFold`` over the handle's seed, and only the handle's fold is
        ever fed events — so writing this fold's empty state over it would erase
        a live age on every frame. That is exactly what review round 4's blocker
        measured: a phone attached to the runtime was served ``null`` for every
        phase, watched edges included. An unknown instant stays unknown because
        ``_set_activity`` publishes that absence itself, not because a reader
        clears it.
        """
        if self._activity_started_at is None:
            return
        self.projection.activity_started_s = round(time.monotonic() - self._activity_started_at, 1)

    def _activity_anchor(self, phase: str, epoch: float | None, *, edge: bool) -> float | None:
        """The instant to date ``phase`` from, or ``None`` when there is none.

        Three sources, in order of authority:

        1. an epoch the producer STATED for this work — the call's real start,
           from the process that ran it. This is also what dates a start event
           the fold sees LATE (a relayed stream, a redelivered seed) from the
           call rather than from the phone's arrival.
        2. the folded PHASE instant, while it is pending, matching, and a phase
           the producer HOLDS (:data:`_PHASE_ANCHOR_ADOPTABLE`) — how a phone
           that attached mid-prose or mid-dictation learns how long that work
           has been going, which no per-call stamp can answer because there is
           no call behind it.
        3. the edge ``edge`` names: an event this fold watched BEGIN a phase is
           that phase's zero, exactly as the TUI's widget zeroes its own phase
           clock on entry. This is the source that makes the ordinary phone
           tick, and the one the previous head got wrong by spending it on
           phases this fold had joined late.

        ``None`` is the fourth answer, and a real one: a phase this fold joined
        mid-flight, whose producer stated no instant, and which no event of this
        fold's has dated. The label is then published WITHOUT a clock rather
        than with a number counted from the attach — carried on the wire as
        ``activity_started_s = None``, which the phone renders by withholding the
        digits and keeping the reserved cells.
        """
        stated = _stated_epoch(epoch)
        if stated is not None:
            return monotonic_from_epoch(stated)
        if (
            self._attach_phase_at is not None
            and phase in _PHASE_ANCHOR_ADOPTABLE
            and self._attach_phase == phase
        ):
            anchor = self._attach_phase_at
            # One-shot, exactly like the epoch path: the anchor is an AGE
            # converted once, and every tick after this counts on the monotonic
            # clock rather than re-reading a wall-clock stamp on each repaint.
            self._drop_attach_anchor()
            return anchor
        return time.monotonic() if edge else None

    def _drop_attach_anchor(self) -> None:
        """Retire the attach-time phase reading.

        Called when it is spent (adopted by a matching label) and when a phase
        edge has just been observed LIVE: the producer restamps its phase at
        exactly those events, so a reading folded before attach describes a
        phase that is already over. Retiring it is how one turn's attach cannot
        date the next turn's work; the clock itself is never moved here — a
        running counter is only ever moved by the code that owns its edge.
        """
        self._attach_phase = ""
        self._attach_phase_at = None

    def _derive_activity(self, event: AgentEvent) -> None:
        """The label the TUI's WorkingBlock would show for this event, from the
        SAME rule: a running tool's intent, else the stream phase, else
        "thinking". Empty once the turn settles.

        Each label carries the phase it belongs to, which is what lets
        ``reconcile_clocks``' attach-time anchor be adopted only where it is the
        same kind of work.
        """
        p = self.projection
        if isinstance(event, AgentStartEvent):
            # A new turn: every phase in it is observed live from here, so the
            # attach-time reading (the PREVIOUS turn's by definition) goes.
            self._set_activity(
                ACTIVITY_PHASE_THINKING, phase=ACTIVITY_PHASE_THINKING, restart_clock=True
            )
            return
        if isinstance(event, AgentEndEvent):
            # The one true terminal: the run is over, clear the working line.
            p.activity = ""
            p.activity_started_s = None
            self._activity_started_at = None
            self._activity_phase = ""
            # No turn is in flight any more, so there is no phase for an
            # attach-time reading to date — and none is ever inherited by the
            # next turn.
            self._drop_attach_anchor()
            return
        if isinstance(event, TurnEndEvent):
            # A per-model-turn boundary, NOT the end of the run (loop.py ~589
            # yields it after every assistant turn that made tool calls). The
            # run is now waiting on the next model call, exactly like the gap
            # after a tool finishes — show "thinking", restart the clock for the
            # wait. Clearing it here blanked the working line mid-run; only
            # AgentEndEvent settles the turn.
            self._set_activity(
                ACTIVITY_PHASE_THINKING, phase=ACTIVITY_PHASE_THINKING, restart_clock=True
            )
            return
        if not p.streaming:
            return
        if isinstance(event, ToolCallComposeEvent):
            # The same three endings as the row above, because the activity line
            # is the other place that can go on saying "dictating" for a call
            # the model finished writing: the terminal frame means the wait is
            # now on the harness (the call is queued), and a never-run verdict
            # means the wait is over and the call is not coming.
            #
            # The two terminal arms are dated ``queued``, a phase the producer
            # never folds and whose clock the TUI withholds outright — "there is
            # no instant a 'waiting to run' age could honestly count from"
            # (``frontend_state``'s own words beside the phase constants). An
            # ``edge`` of ``False`` is that refusal: the ``queued`` phase is also
            # outside ``_PHASE_ANCHOR_ADOPTABLE``, so neither an attach-time
            # reading nor this fold's own arrival can date these labels, and the
            # band shows no number until the call starts or the phase moves on.
            if event.not_run_reason:
                self._set_activity(event.not_run_reason, phase=ACTIVITY_PHASE_QUEUED, edge=False)
            elif event.dictation_complete:
                self._set_activity(
                    f"waiting to run {event.tool_name}",
                    phase=ACTIVITY_PHASE_QUEUED,
                    edge=False,
                )
            else:
                # A dictation's own edge is its batch's FIRST announcement: the
                # producer folds one zero per batch and does not restamp on the
                # later ones, so this fold dates the label from the edge it
                # watched and from the producer's folded instant when it joined
                # the batch late — never from a later announcement, which would
                # be the batch's age reset by a name change.
                self._set_activity(
                    event.intent or f"dictating {event.tool_name}",
                    phase=ACTIVITY_PHASE_COMPOSING,
                    edge=(
                        self._activity_phase not in ("", ACTIVITY_PHASE_COMPOSING)
                        or self._attach_phase not in ("", ACTIVITY_PHASE_COMPOSING)
                    ),
                )
        elif isinstance(event, ToolExecutionStartEvent):
            # The call's OWN start when the producer stated one: a start event
            # that reaches this fold late — the fold was built at attach, the
            # stream was relayed, the event was redelivered — dates the row and
            # the band from the call rather than from the phone's arrival.
            #
            # With NO epoch the start event is the phase's edge only if this
            # fold watched the phase begin. A producer that states no epoch (an
            # older runtime) plus a call already in flight at attach would
            # otherwise publish the fold's own arrival as a KNOWN zero, and the
            # band would count `0s` up from the phone's mount while the call's
            # own row withholds its duration in the same frame — design round
            # 3's D7, the D4 class inverted. The `running` phase is not an
            # adoptable one (the batch's phase edge is its FIRST call's start,
            # D9), so an unwatched start with no epoch publishes no clock at all.
            self._set_activity(
                event.intent or f"running {event.tool_name}",
                phase=ACTIVITY_PHASE_RUNNING,
                epoch=event.started_at_epoch,
                edge=(
                    self._activity_phase not in ("", ACTIVITY_PHASE_RUNNING)
                    or self._attach_phase not in ("", ACTIVITY_PHASE_RUNNING)
                ),
            )
        elif isinstance(event, ToolExecutionEndEvent):
            # Back to waiting on the model: restart the clock for the gap.
            self._set_activity(
                ACTIVITY_PHASE_THINKING, phase=ACTIVITY_PHASE_THINKING, restart_clock=True
            )
        elif isinstance(event, MessageStartEvent):
            # A model call is in flight with nothing streamed yet: "thinking",
            # not "responding". The loop yields this from a placeholder at the
            # top of EVERY provider call, before the first token, and a
            # tool-only turn never produces a text delta after it — so keying
            # "responding" here claimed prose for every model call. The TUI's
            # WorkingBlock says "responding" only once its streaming block is
            # mounted, which happens on the first non-empty delta below.
            #
            # No forced restart, and that is the producer's rule rather than an
            # omission: its fold restamps ``thinking`` at every ``message_start``
            # (``frontend_state._fold_activity_phase``), so the number this fold
            # publishes from here — its own arrival — is the same zero the
            # producer holds. An attach-time reading is never adopted for this
            # label and could not honestly be: ``thinking`` is re-zeroed by
            # every event that can carry it, so any folded instant predates the
            # phase the label names (``_PHASE_ANCHOR_ADOPTABLE``).
            if isinstance(event.message, Message) and event.message.role == "assistant":
                self._set_activity(ACTIVITY_PHASE_THINKING, phase=ACTIVITY_PHASE_THINKING)
        elif isinstance(event, MessageUpdateEvent):
            # The delta has already been appended. A coalesced boundary wins
            # over it, but can only end this reply's active prose span. Check
            # the phase, not a tool's freely chosen intent label.
            if event.prose_ended:
                if (self._activity_phase or self._attach_phase) == ACTIVITY_PHASE_RESPONDING:
                    self._set_activity(
                        ACTIVITY_PHASE_THINKING, phase=ACTIVITY_PHASE_THINKING, restart_clock=True
                    )
                return
            # The first text delta is the transition to prose. Only from the
            # model-wait: a running tool's intent outranks narration arriving
            # beside it, and once "responding" it stays until the phase ends.
            #
            # The prose edge is a delta only when the model-wait preceded it —
            # the producer's own rule is ``into(RESPONDING)`` from ``THINKING``
            # — so a fold built mid-prose either adopts the producer's instant
            # for the phase it is already in or publishes no clock. Its first
            # delta after such an attach is the middle of a phase, not its
            # beginning, and dating it from the attach is the fabricated zero
            # this whole path exists to remove.
            if event.delta and self._activity_phase in (ACTIVITY_PHASE_THINKING, ""):
                self._set_activity(
                    ACTIVITY_PHASE_RESPONDING,
                    phase=ACTIVITY_PHASE_RESPONDING,
                    edge=(
                        self._activity_phase == ACTIVITY_PHASE_THINKING
                        or self._attach_phase == ACTIVITY_PHASE_THINKING
                    ),
                )
        elif isinstance(event, MessageEndEvent):
            # Ends the PROSE phase only. `message_end` closes the model call,
            # but for a tool-calling turn it arrives AFTER the compose events
            # and BEFORE `tool_execution_start` — with the approval gate's wait
            # in between for a write/exec-tier call. The composed intent set
            # above must survive that window: the TUI's `_composing_cards` are
            # only adopted on tool start or cleared at turn settle, so its
            # working line keeps saying `composing …` across `message_end`
            # while only the streaming block unmounts. Downgrading anything but
            # "responding" here said "thinking" for the whole approval wait.
            #
            # The producer restamps its phase at this edge (the fold's
            # ``message_end`` arm), so the clock is restarted here too rather
            # than left to the label change alone.
            if (
                isinstance(event.message, Message)
                and event.message.role == "assistant"
                and self._activity_phase == ACTIVITY_PHASE_RESPONDING
            ):
                self._set_activity(
                    ACTIVITY_PHASE_THINKING, phase=ACTIVITY_PHASE_THINKING, restart_clock=True
                )

    # -- todos / pending / state -------------------------------------------

    def set_subagent_details(self, comms: Any) -> None:
        """Project descendant metadata without touching child transcripts.

        Only direct children emit lifecycle events through the root session;
        nested children still live in the shared comms registry. This method is
        called for every root event, so it is deliberately restricted to the
        in-memory registry. Child history and attachment hydration belongs to
        ``TuiSessionHandle``'s worker path.

        What it reads is ONE :meth:`SubagentComms.roster_pass`: the roster rows,
        the nodes and the job row behind each node all come off a single linear
        walk. Walking the registry three times here — and ``nodes()`` was itself
        quadratic, see ``RosterPass`` — was the per-event cost this removes; a
        fourth walk added below would put it straight back.
        """
        read = comms.roster_pass()
        # ``lifecycles()`` rather than ``roster()``: this runs per root event,
        # and ``roster()``'s resumable verdict (a transcript ``stat()`` per
        # record) is a field this fold never reads. Called directly, with no
        # ``roster()`` fallback: a fallback is a second path only test doubles
        # would reach, and the doubles are what must match production.
        roster = read.lifecycles()
        nodes = read.nodes()
        by_id = {node.job_id: node for node in nodes}
        children: dict[str | None, list[Any]] = {}
        for node in nodes:
            children.setdefault(node.parent_job_id, []).append(node)
        ancestor_nodes: dict[str, list[Any]] = {}

        def ancestors(job_id: str) -> list[Any]:
            """Root-to-parent lineage from the local maps (O(children), no I/O).

            Cycle-safe with the same stop-on-repeat contract as
            ``SubagentComms.ancestors``: a legacy snapshot may hold self or
            multi-node parent cycles, so a plain recursive walk would recurse
            forever. Building it here from ``by_id`` keeps the metadata path off
            any per-child comms lineage recomputation.
            """
            cached = ancestor_nodes.get(job_id)
            if cached is not None:
                return cached
            lineage: list[Any] = []
            seen = {job_id}
            parent_id = by_id[job_id].parent_job_id
            while parent_id is not None and parent_id not in seen:
                seen.add(parent_id)
                parent = by_id.get(parent_id)
                if parent is None:
                    break
                lineage.append(parent)
                parent_id = parent.parent_job_id
            lineage.reverse()
            ancestor_nodes[job_id] = lineage
            return lineage

        live_job_ids = {node.job_id for node in nodes}
        # Comms ``record.settled_at`` outlives a manager sweep and backs up
        # ``job.settled_at`` when a reduced pass cannot supply the job row.
        # Built off the pass's already-snapshotted tuples — no extra manager walk.
        record_settled: dict[str, float] = {}
        try:
            records = getattr(read, "records", None)
            keys = getattr(read, "keys", None)
            if records is not None:
                for idx, record in enumerate(records):
                    rec_stamp = getattr(record, "settled_at", None)
                    if rec_stamp is None:
                        continue
                    try:
                        value = float(rec_stamp)
                    except (TypeError, ValueError, OverflowError):
                        # One corrupt restored stamp must not wipe valid
                        # record stamps for every other settled row.
                        continue
                    for key in (
                        getattr(record, "job_id", None),
                        keys[idx] if keys is not None and idx < len(keys) else None,
                    ):
                        if key:
                            record_settled[str(key)] = value
        except Exception:  # noqa: BLE001 — pass doubles without record snapshots use job stamps
            record_settled = {}
        for node in nodes:
            job = read.job(node.job_id)
            lifecycle = roster.get(node.job_id)
            row = self._subagents.get(node.job_id)
            if row is None:
                row = SubagentRow(job_id=node.job_id, label=node.label)
                self._subagents[node.job_id] = row
            else:
                row.label = node.label
            row.parent_job_id = node.parent_job_id
            row.session_id = node.session_id
            # Compacted preview only — see SUBAGENT_PROMPT_PREVIEW_CHARS. The
            # full launch prompt is recoverable from the child transcript (its
            # launch user message, resolved by launch_message_id), which the
            # phone fetches lazily; carrying it uncapped in every repaint scales
            # the frame with roster depth.
            row.prompt = self._compact_subagent_field(
                node.job_id,
                "prompt",
                node.prompt or "",
                SUBAGENT_PROMPT_PREVIEW_CHARS,
                _compact,
            )
            row.launch_message_id = node.launch_message_id
            row.effort = node.effort
            # Preserve #298's ancestor_ids feature on the O(children) path.
            lineage = ancestors(node.job_id)
            row.ancestors = [ancestor.label for ancestor in lineage]
            row.ancestor_ids = [ancestor.job_id for ancestor in lineage]
            row.child_ids = [child.job_id for child in children.get(node.job_id, [])]
            row.peer_ids = [
                peer.job_id
                for peer in children.get(node.parent_job_id, [])
                if peer.job_id != node.job_id
            ]
            row.agent = str(getattr(job, "agent_role", None) or node.agent_role or "task")
            # The BADGE, not the bare label, while the child is off its pin: the
            # wire carries the same string the TUI band paints (see
            # ``jobs.model_fallback_badge``), so a client rendering a child's
            # model shows the substitution without re-deriving the rule — and a
            # restored row, which has no runtime flag, still shows it from the
            # two labels. "" (no pin recorded) leaves the effective label.
            requested = str(getattr(job, "requested_model_label", "") or "")
            effective = str(getattr(job, "model_label", None) or "")
            badge = model_fallback_badge(requested, effective)
            row.model_label = badge or effective
            # The marker's boolean, derived from the SAME comparison as the
            # badge string — a client that wants "is this child off its pin"
            # (e.g. the phone roster row's inline marker) must not have to
            # parse the badge's prose back out of ``model_label``, and the
            # two can never disagree because one is the other's emptiness.
            row.model_fallback = bool(badge)
            # The composer's four live facts (docs/SUBAGENT_COMPOSER.md §3.5),
            # read off the live child by comms; a registry that predates them
            # (a reduced double) leaves the additive defaults.
            facts_of = getattr(comms, "composer_facts", None)
            if callable(facts_of):
                facts: dict[str, Any]
                try:
                    facts = dict(
                        cast(Callable[..., dict[str, Any]], facts_of)(node.job_id, job=job) or {}
                    )
                except Exception:  # noqa: BLE001 — a dead probe keeps the defaults
                    facts = {}
                row.streaming = bool(facts.get("streaming", False))
                row.queued_steers = int(facts.get("queued_steers", 0) or 0)
                row.input_ready = bool(facts.get("input_ready", False))
            row.transcript_seq = len(getattr(job, "trajectory", None) or []) if job else 0
            if lifecycle is not None:
                # SubagentComms owns the merge between the live manager row and
                # its durable record. Consuming that resolved view here prevents
                # a swept/reconnected child from falling back to SubagentRow's
                # running default, and prevents stale live rows from reopening a
                # terminal outcome during the runner/manager settle window.
                status = lifecycle.status
                if status in ("running", "starting"):
                    mobile_status = "running"
                elif status == "queued":
                    # A CAPACITY-PARKED CHILD IS NOT RUNNING, and the fold is where
                    # that has to be true, because this field is what the session
                    # view's roster header COUNTS: it prints
                    # ``{running}/{direct.length} running`` over the rows this
                    # mapping produces. Folding ``queued`` into ``running`` made the
                    # header claim a child waiting for a slot was spending — the
                    # same contradiction as the list chip reading ``N queued``
                    # beside it (UX round 3). The runtime already keeps them apart
                    # (``RUNNING_SUBAGENT_STATUSES`` excludes ``queued``) and so does
                    # the phone's own summary, so the fold was the odd one out.
                    # ``starting`` stays in the running lane: a child that has been
                    # admitted and is spinning up IS spending.
                    mobile_status = "queued"
                elif status in ("paused", "pausing"):
                    mobile_status = "parked"
                elif status in ("interrupted", "gone"):
                    mobile_status = "cancelled"
                else:
                    mobile_status = status
                row.status = mobile_status  # type: ignore[assignment] -- normalized literals
                # Bounded for the wire (a roster preview pushed ~30x/s), but the
                # two outcome fields are recovered differently on the phone, so
                # their caps differ. ``result_text`` is a PREVIEW: it is the
                # child's own last assistant message and appears verbatim in the
                # child transcript, which the phone fetches in full lazily from
                # ``/api/sessions/{sid}/agents/{job_id}/history`` — so a short cap
                # loses nothing. ``error_text`` is ``str(exc)`` from the parent
                # runner and is NEVER in the transcript; the wire value is the
                # ONLY copy the Outcome panel renders, so it is carried
                # GENEROUSLY (see SUBAGENT_ERROR_CHARS) or the failure tail is
                # lost with no recovery path. Newlines preserved on both so a
                # multi-line handoff or stack trace stays legible.
                row.result_text = self._compact_subagent_field(
                    node.job_id,
                    "result_text",
                    str(lifecycle.result_text or ""),
                    SUBAGENT_OUTCOME_CHARS,
                    _compact_multiline,
                )
                row.error_text = self._compact_subagent_field(
                    node.job_id,
                    "error_text",
                    str(lifecycle.error_text or ""),
                    SUBAGENT_ERROR_CHARS,
                    _compact_multiline,
                )
                if lifecycle.age_s is not None:
                    row.elapsed_s = max(0.0, float(lifecycle.age_s))
            else:
                # A missing lifecycle no longer reaches the result/error
                # normalizers. Drop their source references while preserving the
                # existing row fields, which this legacy path leaves untouched.
                self._subagent_compact_cache.pop((node.job_id, "result_text"), None)
                self._subagent_compact_cache.pop((node.job_id, "error_text"), None)
            stamp = getattr(job, "settled_at", None) if job is not None else None
            settled_at = stamp if stamp is not None else record_settled.get(node.job_id)
            if row.status in ("running", "queued", "parked"):
                # Live or resumed child: no settle stamp for the current run.
                self._subagent_settled_at.pop(node.job_id, None)
            elif settled_at is not None:
                try:
                    self._subagent_settled_at[node.job_id] = float(settled_at)
                except (TypeError, ValueError):
                    pass
            details = getattr(job, "latest_details", None)
            progress = str(details.get("progress") or "") if isinstance(details, Mapping) else ""
            row.progress = progress if row.status == "running" else ""
            row.activity = row.progress or ("thinking" if row.status == "running" else "")
            # NOTE: no ``Transcript`` construction here. #298's full-screen
            # subagent conversation still gets its history and todos, but they
            # are hydrated OFF the Textual loop by ``TuiSessionHandle`` and
            # published through ``set_subagent_hydrated_details`` below. Reading
            # every child transcript synchronously on each root event was the
            # freeze this change removes.
        self._sync_subagents()
        # The map is a per-fold memo, not a history of every child this fold has
        # ever seen. Removed nodes cannot be returned on this successful pass.
        for key in tuple(self._subagent_compact_cache):
            if key[0] not in live_job_ids:
                del self._subagent_compact_cache[key]
        self._bump()

    def _compact_subagent_field(
        self,
        job_id: str,
        field: str,
        source: str,
        limit: int,
        normalizer: Callable[[str, int], str],
    ) -> str:
        """Reuse a compacted value only for this exact source object and policy."""
        key = (job_id, field)
        cached = self._subagent_compact_cache.get(key)
        if cached is not None:
            cached_source, cached_limit, cached_mode, compacted = cached
            if cached_source is source and cached_limit == limit and cached_mode is normalizer:
                return compacted
        compacted = normalizer(source, limit)
        self._subagent_compact_cache[key] = (source, limit, normalizer, compacted)
        return compacted

    def set_subagent_hydrated_details(
        self,
        job_id: str,
        transcript: list[TranscriptEntry],
        todos: list[dict[str, Any]],
    ) -> bool:
        """Publish one worker-hydrated child without rebuilding the roster."""
        row = self._subagents.get(job_id)
        if row is None:
            return False
        # A subagent transcript is NEVER placed on the wire. The projection is a
        # full repaint pushed to the daemon on every folded event (~30x/s during
        # a turn), and the daemon's control-socket reader caps a single frame at
        # 1 MB (``daemon._dial`` ``limit=1 << 20``). Embedding even a tail-capped
        # child transcript per subagent — multiplied across a deep roster — blew
        # past that cap, so every push was skipped as an oversized frame and the
        # phone silently fell back to the stale durable disk fold (the real-time
        # regression this fixes). Todos stay on the wire (small, and needed for
        # the live working line); the transcript is fetched lazily on demand from
        # ``/api/sessions/{sid}/agents/{job_id}/history``, which reads the child's
        # own on-disk transcript. ``transcript`` is intentionally left empty here;
        # the argument is kept for signature/call-site compatibility.
        _ = transcript  # deliberately not projected — see comment above
        row.todos = self._todo_phases(todos)
        self._sync_subagents()
        self._bump()
        return True

    @staticmethod
    def _todo_phases(phases: list[dict[str, Any]]) -> list[TodoPhase]:
        from local_operator.tools.builtin import _as_phases

        return [
            TodoPhase(
                name=str(phase.get("name", "")),
                items=[
                    TodoItem(
                        text=item.get("text", ""),
                        status=item.get("status", "pending"),  # type: ignore[arg-type]
                        reason=item.get("reason", ""),
                        active=item.get("active") is True
                        and item.get("status", "pending") == "pending",
                    )
                    for item in phase.get("items", [])
                ],
            )
            for phase in _as_phases(phases)
        ]

    def set_todos(self, phases: list[dict[str, Any]]) -> None:
        """Refresh the todo list from the tool store. Called by the runtime
        after every event batch: the store is the only writer, so re-reading
        it is the fold — there is no todo event to listen for.

        The store is PHASED (``builtin.TODO_STORE`` holds
        ``list[TodoPhase]``), so the argument is a list of phase dicts
        ``{"name", "items":[{"text","status"[,"reason"]}]}``. It is run through
        ``builtin._as_phases`` defensively: the same coercion every store
        reader uses, so a hand-attached legacy flat list still projects as one
        implicit ``"Todos"`` phase instead of rendering empty-text rows (the
        bug this fold had when it iterated phase dicts as items)."""
        # Imported at call time, not module top: keeps the mobile wire layer
        # free of a hard import-time dependency on the tools package, which the
        # registrant startup path deliberately avoids paying for.
        from local_operator.tools.builtin import _as_phases

        self.projection.todos = self._todo_phases(_as_phases(phases))
        self._bump()

    def pending_requests(self) -> tuple[PendingRequest, ...]:
        """Return the live blocking pending queue in FIFO order, excluding ask mirrors."""
        return tuple(self._pending_queue)

    def set_pending(self, pending: PendingRequest | None) -> None:
        """Replace the whole pending queue with zero or one request.

        The TUI-mirror handle (:class:`~local_operator.mobile.tui_handle`)
        uses this: the terminal owns approval serialization, so the phone only
        ever mirrors the ONE card the TUI shows. Owned sessions use the
        request-identified :meth:`push_pending`/:meth:`pop_pending` instead,
        because their gates resolve concurrently and a bare ``None`` cannot say
        WHICH one settled.
        """
        self._pending_queue = [pending] if pending is not None else []
        self._sync_pending()

    def push_pending(self, pending: PendingRequest) -> None:
        """Enqueue a request behind any already waiting; show the front one.

        A tool batch can open two write/exec approvals at once (``shared``
        tools run in parallel — see harness.loop._execute_tool_calls). Each
        gate calls this from its own task, so without a queue the second card
        overwrote the first and the first tool hung forever with no way to
        answer it. FIFO: the phone answers the oldest wait first, and the next
        surfaces on the repaint that clears it.
        """
        self._pending_queue.append(pending)
        self._sync_pending()

    def pop_pending(self, request_id: str) -> bool:
        """Remove a settled request by id; return False if already withdrawn.

        Identified by id, not position: concurrent gates settle in whatever
        order the user answers or a timeout fires, which is not the order they
        were enqueued."""
        return bool(self.pop_pending_matching(lambda req: req.request_id == request_id))

    def pop_pending_matching(
        self, matches: Callable[[PendingRequest], bool]
    ) -> list[PendingRequest]:
        """Withdraw even hidden matches in one repaint, preserving the rest in FIFO order."""
        removed: list[PendingRequest] = []
        remaining: list[PendingRequest] = []
        for req in self._pending_queue:
            if matches(req):
                removed.append(req)
            else:
                remaining.append(req)
        if removed:
            self._pending_queue = remaining
            self._sync_pending()
        return removed

    def latch_pending(self, notice: str) -> bool:
        """Re-stamp every queued APPROVAL as a Team Bridge latched card, in place.

        Why (security r7 lead on #3796, team-bridge-egress.md: "Cards"): a card
        raised while the session was clean carries ``bridge_latched=False``,
        and a viewer keeps offering that card's ``A``/``S``/``G`` escapes after
        the session latches. The owner re-broadcasts the latch on the SAME
        request ids (an answer still resolves the parked gate), using the
        fields the card was raised with: the flag, and ``notice`` -- the
        kind-selected ``bridge_card_notice`` line -- prefixed to the detail
        exactly as a card raised after the latch carries it. Returns whether
        anything changed (already-latched cards and ask cards are left alone).
        """
        from dataclasses import replace

        changed = False
        queue: list[PendingRequest] = []
        for req in self._pending_queue:
            if req.kind == "approval" and not req.bridge_latched:
                # Preserve S-46 prefix on ``detail`` for older clients without
                # double-prefixing if the notice line is already present.
                if notice and req.detail != notice and not req.detail.startswith(f"{notice}\n"):
                    detail = f"{notice}\n{req.detail}"
                else:
                    detail = req.detail
                req = replace(
                    req,
                    bridge_latched=True,
                    bridge_notice=notice,
                    detail=detail,
                )
                changed = True
            elif req.kind == "approval" and req.bridge_latched and notice and not req.bridge_notice:
                # Backfill structured ``bridge_notice`` and keep the S-46 prefix
                # consistent if an already-latched older caller omitted it.
                if req.detail != notice and not req.detail.startswith(f"{notice}\n"):
                    detail = f"{notice}\n{req.detail}"
                else:
                    detail = req.detail
                req = replace(req, bridge_notice=notice, detail=detail)
                changed = True
            queue.append(req)
        if changed:
            self._pending_queue = queue
            self._sync_pending()
        return changed

    def _sync_pending(self) -> None:
        """Project the queue onto the wire fields the phone renders: the front
        request as ``pending`` plus the total ``pending_count`` for the "1 of
        N" badge.

        THE LEGACY MIRROR lives here (design §4) and that placement is the
        point: this is the ONE sync every fold shares — the runtime's, the TUI
        host's and the daemon's — so a queued ask reaches an OLD client as
        today's per-question card on all three surfaces without a second
        implementation to drift. ``pending_count`` stays the APPROVAL queue's
        length: a mirrored ask is not a blocking gate, and a badge that counted
        it would report an approval nobody is waiting on.
        """
        if self._pending_queue:
            front: PendingRequest | None = self._pending_queue[0]
        else:
            front = self._mirror_pending()
        self.projection.pending = front
        self.projection.pending_count = len(self._pending_queue)
        self._bump()

    def set_asks(self, rows: list[dict[str, Any]] | None, outstanding_count: int | None) -> None:
        """Install the runtime's ask fold and re-front the legacy mirror.

        ``None`` for the ROWS is ABSENCE, not "no asks": a runtime that does
        not publish the field (the feature is dark there) sends
        ``(None, None)``, while a LIVE queue with nothing to fold sends
        ``(None, 0)`` — rows absent, the tally present — because the client's
        capability proxy is the presence of EITHER field (the WIRE FIX, the
        cross-repo contract with the desktop live-trace companion): an empty
        runtime must still be distinguishable from a blocking one. This fold
        keeps that distinction rather than collapsing the pair to absence.

        ``outstanding_count`` is the runtime's own tally of asks still wanting
        the user (open asks; a timed-out one is settled, #2388), passed through verbatim
        rather than re-counted from the rows: the rows are a CAP-20 prefix, so
        re-counting them here would under-report a queue longer than the cap —
        the exact disagreement (``asks_open: 20`` beside 9 drawn rows) QA found
        in round 1.

        Ends in ``_sync_pending`` so the mirrored card is refreshed from the
        SAME call that changed the ask list: a host that forgot the second step
        would keep showing a settled ask to exactly the clients the mirror
        exists for.
        """
        if rows is None:
            self.projection.asks = None
            # ``(None, count)`` is LIVE-BUT-EMPTY (see the docstring): the tally
            # rides as the capability signal. Only ``(None, None)`` — a runtime
            # that cannot say — clears it.
            self.projection.asks_open = (
                None if outstanding_count is None else int(outstanding_count)
            )
        else:
            known = {name for name in PendingAskWire.__dataclass_fields__}
            self.projection.asks = [
                PendingAskWire(**{k: v for k, v in row.items() if k in known}) for row in rows
            ]
            self.projection.asks_open = int(outstanding_count or 0)
        self._sync_pending()

    def _mirror_pending(self) -> PendingRequest | None:
        """The head OPEN ask as today's per-question card, or ``None`` (§4).

        The DECISION (which ask is the head, which question is unanswered) is
        ``asks.render.mirror_card``'s, shared with the server-side gate mirror,
        so the desktop's legacy card and the phone's cannot name different asks.
        No asks, or none still open, means no card — which is also the state an
        old client is in today, so absence renders exactly as it always did.
        """
        rows = self.projection.asks
        if not rows:
            return None
        from local_operator.asks.render import mirror_card

        card = mirror_card([row.to_json() for row in rows])
        return ask_mirror_request(card) if card else None

    def reconcile_streaming(self, is_streaming: bool) -> None:
        """Align ``streaming`` with the session's own ``is_streaming`` flag at
        the moments the fold cannot derive it from events alone: initial attach
        (a phone subscribing mid-turn never witnessed the ``agent_start``) and
        command boundaries (a prompt/abort/new/resume just changed turn state).

        Once the fold has folded a turn-terminal event (``_streaming_ended``),
        the fold is authoritative and reconcile does nothing: the session's
        ``is_streaming`` is briefly, lyingly still True on the abort/error path
        (it emits ``agent_end`` INLINE and clears the flag several awaits later,
        in the turn's ``finally``), so honouring the flag in that window is the
        exact bug this guard prevents — a command landing there would re-stick
        the phone on "in progress" with no later event to correct it. Before any
        terminal — a fresh attach that missed ``agent_start`` mid-turn, or a
        turn whose end the fold has not observed — the flag is the only truth
        there is, so reconcile trusts it in both directions. A later
        ``agent_start`` clears the latch so the next turn reconciles normally.
        """
        if self._streaming_ended:
            return
        if self.projection.streaming != bool(is_streaming):
            self.projection.streaming = bool(is_streaming)
            self._bump()

    def reconcile_clocks(self, session: Any) -> None:
        """Adopt the producer's start instants ONCE, at attach.

        The fold dates every clock from the events it observes, which is
        exactly wrong for a projection BUILT at attach: it never witnessed the
        ``agent_start``, the ``tool_execution_start`` or the ``tool_call_compose``
        that began the work in flight, so the first event it does see dates that
        work from the phone's own arrival. That is the operator's report — a
        live band reading ``0s`` and counting up from the moment the phone
        attached — and it is the same defect the TUI's cards and working block
        were fixed on by seeding from these very anchors
        (``tui/widgets/tool_card.py`` ``monotonic_from_epoch``,
        ``OperatorApp._current_activity``).

        The two anchors are read from the session, not from a second fold: both
        real session shapes answer them (``Session`` and ``AttachedSession``,
        declared in ``session/protocol.py``) and the PRODUCER is the process
        running the work, so its instants are the executor's own rather than a
        reconstruction. ``live_tool_start_epochs()`` dates calls that are in
        flight; ``activity_phase_clock()`` dates the phases with no call behind
        them (``thinking``/``responding``), which is the half a per-call stamp
        cannot answer.

        Both reads are probed and every refusal here is load-bearing:

        * a source that cannot answer at all — a reduced facade, a legacy
          producer, an embedder with no fold — seeds nothing, and today's
          behaviour stands rather than an exception being raised on attach. Both
          reads are SHAPE-checked as well as probed (``_phase_pair`` for the
          phase pair, ``_live_call_map`` for the call map): a host that has the
          member but answers the wrong shape would otherwise raise here, and
          this call sits on the unattended attach path
          (``RuntimeServer._serve``) where a raise ends the session for every
          viewer;
        * a call present in the map with ``None`` states that it STARTED
          without stating when, so NO entry is seeded for it: its end event
          then measures what it measured before rather than inheriting an
          instant this fold invented;
        * the phase instant is stored PENDING, never applied. A label asks for
          it through ``_activity_anchor``, which hands it over only when the
          phase it is about to display EQUALS the folded one AND that phase is
          one the producer HOLDS rather than re-zeroes on every event of its
          kind (:data:`_PHASE_ANCHOR_ADOPTABLE` — ``responding`` and
          ``composing``). A mismatch — the phone about to say ``responding``
          while the producer is still mid-``thinking``, a compaction fallback, a
          facade answering ``("", None)`` — adopts nothing, because one phase's
          zero under another phase's label is a wrong number where a blank one
          would be honest. ``FrontendStateStore.activity_phase_clock`` exists,
          and takes its two fields in one call, for the same reason.

        Entries seeded for live calls live exactly as long as an observed one:
        the call's own end event pops it, and a later start under a reused id
        overwrites it, so a seeded instant can never date a different call.
        """
        phase_clock = getattr(session, "activity_phase_clock", None)
        if callable(phase_clock):
            phase, phase_started_at = _phase_pair(phase_clock())
            self._attach_phase = phase
            stated = _stated_epoch(phase_started_at)
            self._attach_phase_at = monotonic_from_epoch(stated) if stated is not None else None
        starts = getattr(session, "live_tool_start_epochs", None)
        if not callable(starts):
            return
        for tool_call_id, epoch in _live_call_map(starts()).items():
            stated = _stated_epoch(epoch)
            if stated is None:
                continue
            # ``setdefault``, not assignment: a call this fold already watched
            # start keeps the instant it observed, so adopting an anchor can
            # never move a counter that is already running.
            self._tool_started_at.setdefault(str(tool_call_id), monotonic_from_epoch(stated))

    def set_state(
        self,
        *,
        model_label: str | None = None,
        model_selector: str | None = None,
        effort: str | None = None,
        effort_ladder: list[str] | None = None,
        conversation_name: str | None = None,
        cwd: str | None = None,
        queued_count: int | None = None,
        streaming: bool | None = None,
    ) -> None:
        p = self.projection
        if model_label is not None:
            p.model_label = model_label
        if model_selector is not None:
            p.model_selector = model_selector
        if effort is not None:
            p.effort = effort
        if effort_ladder is not None:
            p.effort_ladder = effort_ladder
        if conversation_name is not None:
            p.conversation_name = conversation_name
        if cwd is not None:
            p.cwd = cwd
        if queued_count is not None:
            p.queued_count = queued_count
        if streaming is not None:
            p.streaming = streaming
        self._bump()

    def set_spend_context(
        self,
        *,
        cumulative_parent_cost: float | None,
        child_costs: dict[str, float],
        subagent_cost: float | None,
        subagent_cost_knowledge: str | None,
        cost_knowledge: str,
        context_tokens: int | None,
        context_window: int | None,
        context_is_estimate: bool | None,
        usage: dict[str, int],
        spend_channels: dict[str, Any] | None,
    ) -> None:
        """Adopt the store's spend/context block EXACTLY, then bump.

        Why not ``set_state``: its ``None``-skipping is right for scalars whose
        only absence is "not provided this call", and wrong here, where
        ``None`` is a legitimate READING — "money we cannot state", "no window
        known yet". A skip-on-``None`` method would keep a stale older value
        alive exactly when the truth is unknown, which is the confident lie
        the whole unknown/floor/partial discipline exists to refuse
        (``cost_knowledge`` falling back to ``"unknown"`` is likewise a value,
        not an absence). Every parameter is therefore required and assigned
        unconditionally: the callers read the whole block from one store in
        one pass, so a partial update is not a state this fold expresses.

        ``child_costs``/``usage`` must be caller-owned copies (the store's
        ``spend_context_copy`` builds them fresh); the fold keeps the objects
        it is handed so a repaint never re-copies them.
        """
        p = self.projection
        p.cumulative_parent_cost = cumulative_parent_cost
        p.child_costs = child_costs
        p.subagent_cost = subagent_cost
        p.subagent_cost_knowledge = subagent_cost_knowledge
        p.cost_knowledge = cost_knowledge
        p.context_tokens = context_tokens
        p.context_window = context_window
        p.context_is_estimate = context_is_estimate
        p.usage = usage
        # The published per-channel object (PR-2): assigned UNCONDITIONALLY on
        # the same rule as every field above — ``None`` is a READING ("this
        # runtime publishes no channel ledger"), never "skip this update", and
        # a skip here would keep a stale breakdown alive after a republish that
        # withdrew it. The caller hands the copy it owns
        # (``spend_channels_copy``), so the fold keeps that object and a
        # repaint never re-copies it.
        p.spend_channels = spend_channels
        self._bump()

    # -- internals ----------------------------------------------------------

    def _reasoning_row(self, message_id: str, delta: str) -> None:
        """Fold one reasoning fragment onto this call's reasoning row.

        ONE row per model call, keyed by the message it belongs to, so a run of
        thousands of fragments cannot become thousands of transcript rows: the
        phone re-renders the whole projection on every repaint, and a row per
        token would be an unbounded wire cost for content that scrolls past.

        The row is inserted ABOVE the assistant row the same call already opened
        at ``message_start``. Appending would leave the empty assistant row on
        top and the thinking under it, so the answer would materialise above the
        reasoning that produced it — the TUI retires its block before the
        answer mounts for the same ordering reason (``app.py``).
        """
        entry_id = f"rz-{message_id}" if message_id else "rz"
        row = self._find(entry_id)
        if row is None:
            # ``final=False`` while it streams, exactly as the assistant row
            # does at ``message_start``: the phone's "is this row still moving"
            # question reads this flag. ``text_complete`` is deliberately left at
            # its default -- that flag means "this is a pageable PREFIX of a row
            # that exists in full elsewhere" (frame-cap truncation), and
            # reasoning is bounded here because there is nothing to page: it is
            # never persisted anywhere.
            row = TranscriptEntry(id=entry_id, kind="reasoning", final=False)
            self._append(row)
            self._open_reasoning_id = entry_id
            rows = self.projection.transcript
            anchor = next(
                (index for index, item in enumerate(rows) if item.id == self._open_message_id),
                None,
            )
            if anchor is not None:
                rows.insert(anchor, rows.pop(rows.index(row)))
        row.text = _reasoning_tail(row.text + delta)

    def _close_reasoning_row(self) -> None:
        """Seal the open reasoning row, so the next call's phase opens its own."""
        if self._open_reasoning_id:
            row = self._find(self._open_reasoning_id)
            if row is not None:
                row.final = True
            self._open_reasoning_id = None

    def _tool_row(
        self, tool_call_id: str, tool_name: str, *, settle: bool = False
    ) -> TranscriptEntry | None:
        """The live row for a tool call, minting one when absent.

        Returns ``None`` instead of minting a ``send`` row under
        ``display.hide_cross_session``: the live arms treat that as "this frame
        has no row to act on — consume it, paint nothing". The refusal lives
        here rather than at the arm heads so compose, start, update and end all
        get it from one place, and only ever BEFORE a ``TranscriptEntry`` is
        constructed. A frame whose row EXISTS — built while the flag was off —
        resolves through the lookup above and keeps updating; forward-only,
        matching the TUI (see ``tui/settings.py``'s ``_DEFAULT_NOTES``).

        ``settle`` admits the second refusal the same way: under the queued
        engine an ask call is SETTLE-ONLY (design docs/design/ask-gate.md §3),
        so compose/start/update frames mint nothing — the row is created at
        SETTLE instead, by the end arm (``settle=True``) for a raise and never
        for a divert (the marker returns before the mint). One refusal, at the
        one place all four arms share, is what keeps the four from drifting.
        """
        entry_id = self._tool_rows.get(tool_call_id)
        row = self._find(entry_id) if entry_id else None
        if row is None:
            if is_quiet_turn_name(tool_name):
                # THE QUIET PAIR (design §5, S1): no row is ever minted for
                # the quiet tool. One refusal here, before any
                # `TranscriptEntry` exists, covers compose, start, update and
                # end together — the same one-place rule the `send` refusal
                # beside it documents, and the reason no arm below needs its
                # own check.
                return None
            if cross_session_hidden() and tool_name == SEND_TOOL_NAME:
                return None
            if is_settle_only_ask(tool_name, queued_engine=self._queued_engine) and not settle:
                return None
            row = TranscriptEntry(
                id=f"tc-{tool_call_id}",
                kind="tool",
                tool_call_id=tool_call_id,
                tool_name=tool_name,
            )
            self._append(row)
            self._tool_rows[tool_call_id] = row.id
            outer_id = _outer_eval_call_id(tool_call_id)
            if outer_id is not None:
                self._ephemeral_nested_calls.setdefault(outer_id, set()).add(tool_call_id)
        return row

    def _is_running_tool_call(self, tool_call_id: str) -> bool:
        """Whether ``tool_call_id`` currently owns an in-flight ``running`` row."""
        entry_id = self._tool_rows.get(tool_call_id)
        row = self._find(entry_id) if entry_id else None
        return row is not None and row.kind == "tool" and row.tool_state == "running"

    def _retire_tool_action_notice(self, tool_call_id: str) -> None:
        """Remove any transient ``attention="user_action"`` notice for ``tool_call_id``."""
        entry_id = self._tool_action_notice_ids.pop(tool_call_id, None)
        if entry_id:
            self.projection.transcript = [
                row for row in self.projection.transcript if row.id != entry_id
            ]

    def _retire_all_tool_action_notices(self) -> None:
        """Remove every active ``attention="user_action"`` waiting notice."""
        if not self._tool_action_notice_ids:
            return
        drop_ids = set(self._tool_action_notice_ids.values())
        self._tool_action_notice_ids.clear()
        self.projection.transcript = [
            row for row in self.projection.transcript if row.id not in drop_ids
        ]

    def _retire_ephemeral_nested_calls(self, outer_call_id: str) -> None:
        """Drop all tracked live nested ``eval`` sub-call rows for ``outer_call_id``."""
        nested_ids = self._ephemeral_nested_calls.pop(outer_call_id, None)
        if not nested_ids:
            return
        for nested_id in tuple(nested_ids):
            self._drop_tool_row(nested_id)

    def _retire_all_ephemeral_nested_calls(self) -> None:
        """Drop every remaining tracked live nested ``eval`` sub-call row."""
        if not self._ephemeral_nested_calls:
            return
        nested_ids = [
            nested_id
            for children in self._ephemeral_nested_calls.values()
            for nested_id in children
        ]
        self._ephemeral_nested_calls.clear()
        for nested_id in nested_ids:
            self._drop_tool_row(nested_id)

    def _retire_abandoned_tool_rows(self) -> None:
        """Mark any still-live tool rows interrupted once a turn ends.

        An aborted or cut-off turn can emit ``AgentEndEvent`` without a
        ``ToolExecutionEndEvent`` for calls still composing, queued, or running.
        Settling them to ``interrupted`` matches ``fold_messages_to_entries``
        replay and keeps the mobile condense plan from staying live after
        streaming ends, while keeping ``_tool_args`` intact so a late real
        ``ToolExecutionEndEvent`` can still record the true outcome.
        """
        for row in self.projection.transcript:
            if row.kind == "tool" and row.tool_state in ("composing", "queued", "running"):
                row.tool_state = "interrupted"
                if row.tool_call_id:
                    self._tool_started_at.pop(row.tool_call_id, None)

    def _drop_tool_row(self, tool_call_id: str) -> None:
        """Remove a call's row and correlation state (the ask gate's drop).

        The phone's arm of the settle-marker contract (design
        docs/design/ask-gate.md §3 row 8): a diverted ask's result must leave
        no row behind. Under the queued engine none was minted (the
        settle-only refusal in `_tool_row`); a fold that mounted one before the
        mode was knowable — the mixed-build fallback — drops it here, together
        with the start/duration/args bookkeeping its end arm would otherwise
        read.
        """
        self._retire_tool_action_notice(tool_call_id)
        self._retire_ephemeral_nested_calls(tool_call_id)
        outer_id = _outer_eval_call_id(tool_call_id)
        if outer_id is not None:
            siblings = self._ephemeral_nested_calls.get(outer_id)
            if siblings is not None:
                siblings.discard(tool_call_id)
                if not siblings:
                    self._ephemeral_nested_calls.pop(outer_id, None)
        self._tool_args.pop(tool_call_id, None)
        self._tool_started_at.pop(tool_call_id, None)
        entry_id = self._tool_rows.pop(tool_call_id, None)
        if entry_id:
            # A mixed-build ask can look durable at delivery and only reveal
            # its divert at settle. Never move its steers past later arrivals.
            order = self.projection.steer_journal_order
            order.pop(entry_id, None)
            if entry_id in order.values():
                replacement = self._steer_anchor(before=entry_id)
                # Losing a slot cannot undo delivery. Keep live steers in
                # place by their own id if no durable predecessor survives.
                live = {row.id for row in self.projection.transcript}
                self.projection.steer_journal_order = {
                    sid: (replacement or sid) if anchor == entry_id else anchor
                    for sid, anchor in order.items()
                    if sid in live
                }
            self.projection.transcript = [
                row for row in self.projection.transcript if row.id != entry_id
            ]

    def _tool_details(
        self,
        args: dict[str, Any],
        output: str,
        result_details: dict[str, Any] | None,
        *,
        tool_name: str = "",
    ) -> dict[str, Any]:
        """The live path's expand payload — one implementation with replay's.

        Delegated rather than duplicated so a live row and the replayed row
        for the same call expand to the same thing; the caps here are the
        wire budget's and must not drift between the two paths.
        """
        return _tool_row_details(args, output, result_details, tool_name=tool_name)

    def _append(self, entry: TranscriptEntry) -> None:
        if entry.kind == "user" and entry.id == self.fork_point_id:
            entry.fork_point = True
        if _is_mobile_invocation_user_clear(entry):
            self._pending_invocation_start = False
            self._idle_invocation_receipt_pending = False
        elif self._pending_invocation_start and _is_mobile_invocation_start_candidate(entry):
            entry.invocation_start = True
            self._pending_invocation_start = False
        self.projection.transcript.append(entry)
        self.projection.transcript = self._cap_tail(self.projection.transcript)
        if self._pending_user_echoes:
            # Drop echo entries whose row the cap just trimmed. Two reasons,
            # both bounding: an entry pointing at a row no longer in the
            # projection can only upgrade something invisible, and a steer the
            # phone RECALLS is never announced, so without this its entry would
            # sit in the dict for the life of the session. A trimmed row's
            # event now paints at the tail, which is the honest rendering — the
            # row it would have upgraded is gone.
            live = {id(row) for row in self.projection.transcript}
            self._pending_user_echoes = {
                key: row for key, row in self._pending_user_echoes.items() if id(row) in live
            }

    def _cap_tail(self, entries: list[TranscriptEntry]) -> list[TranscriptEntry]:
        """Trim to the render tail WITHOUT losing the opening user message.

        A bare ``[-LIMIT:]`` drops the first user turn on any session longer
        than the cap — and the opening prompt is the one row that names what
        the whole conversation is about (and, per the field report, the row
        that was always missing). Keep the transcript's first user message
        pinned at the head, then fill the rest from the tail. The web client
        still pages older history on scroll; this is about the projection
        never omitting the conversation's own opening.

        THE PIN IS A WIRE FACT, not something the client can recover. The
        client's first history cursor must be the oldest row of the TAIL, not
        the pinned opener (paging from the opener asks for history older than
        the conversation's first message and gets nothing), and it used to
        decide that from ``len(transcript) == PROJECTION_TRANSCRIPT_LIMIT``.
        The frame cap can publish a SHORTER pinned tail —
        ``FRAME_CAP_TRANSCRIPT_FLOOR`` rows at its floor — so length is not a
        reliable signal. This flag is set here and by the cap's tail tier, and
        it rides the projection.
        """
        if len(entries) <= PROJECTION_TRANSCRIPT_LIMIT:
            self.projection.transcript_head_pinned = False
            # A SHORT render can still have a past: one that opens at a
            # compaction marker is the kept window, and every turn the
            # compaction summarised sits older in the journal (PR #4521 QA Q3:
            # a 3-turn kept window seeded 14 rows, and the relay SPA offered no
            # way to reach the 120 turns behind it). Sticky: once true it stays
            # true until ``fold_history`` re-seeds.
            if not self.projection.transcript_has_older:
                self.projection.transcript_has_older = _opening_user_row(
                    entries, lambda row: row.kind, lambda row: row.custom_type or ""
                )[1]
            return entries
        # Past the cap rows are trimmed off the head, so older rows exist
        # whether or not an opener gets pinned above them.
        self.projection.transcript_has_older = True
        tail = entries[-PROJECTION_TRANSCRIPT_LIMIT:]
        first_user: TranscriptEntry | None = None
        if not self.projection.transcript_opener_absent:
            first_user, opens_at_marker = _opening_user_row(
                entries, lambda row: row.kind, lambda row: row.custom_type or ""
            )
            # Remembered past this trim, which drops the marker that told us.
            self.projection.transcript_opener_absent = opens_at_marker
        if first_user is not None and first_user not in tail:
            # Pin the opener and make room by dropping the OLDEST tail row
            # (``tail[1:]``), never the newest (``tail[:-1]``). ``_cap_tail``
            # runs on EVERY append, so dropping ``tail[-1]`` here discarded the
            # row just appended — and did so on each subsequent append, which
            # froze the transcript: past the cap, no new tool call or message
            # ever reached the phone (the field report's "last several tool
            # calls I can't see"). Dropping the oldest keeps the bound (one
            # pinned + LIMIT-1 newest = LIMIT) while the newest row always
            # survives. Older rows page back in on scroll via the history API.
            self.projection.transcript_head_pinned = True
            return [first_user, *tail[1:]]
        self.projection.transcript_head_pinned = False
        return tail

    def _is_transient_steer_anchor(self, row: TranscriptEntry) -> bool:
        if row.kind == "reasoning":
            return True
        if row.kind == "notice":
            return row.details.get("attention") == "user_action"
        if row.kind == "tool":
            # Use the retirement registry, not the spelling alone: a certified
            # peer cycle can restore a durable send with the same nested ID.
            outer = _outer_eval_call_id(row.tool_call_id)
            return outer is not None and row.tool_call_id in self._ephemeral_nested_calls.get(
                outer, ()
            )
        return False

    def _steer_anchor(
        self, *, entry: TranscriptEntry | None = None, before: str | None = None
    ) -> str | None:
        rows = reversed(self.projection.transcript)
        if before is not None:
            for row in rows:
                if row.id == before:
                    break
        pending = {id(row) for row in self._pending_user_echoes.values()}
        order = self.projection.steer_journal_order
        for row in rows:
            # A delivered steer moves with its anchor. Walk past such echoes
            # to the durable row itself, never chaining through a moving ID
            # (including the very steers whose anchor is being removed).
            if row is entry or id(row) in pending or row.id in order:
                continue
            if not self._is_transient_steer_anchor(row):
                return row.id
        return None

    def _note_steer_delivery(self, entry: TranscriptEntry) -> None:
        """Record where a send-time steer row belongs in JOURNAL order.

        The row stays where it was painted (every existing client keeps the
        in-place upgrade, byte-identical); the relay moves it only for streams
        that declared ``steer_journal_order`` (see ``steer_journal_order_frame``
        and ``SessionProjection.steer_journal_order``). The fold records the
        slot because only it knows the delivery MOMENT: the frame alone cannot
        tell a delivered steer from a held one, both keep the same id.

        The anchor is the newest row at delivery that is a settled journal
        neighbour: undelivered echoes are skipped (they are not in the journal
        yet), and an earlier delivered steer resolves to ITS anchor, so steers
        drained at one boundary share it and keep their send order instead of
        chaining through each other. With no durable neighbour a self-id
        records delivery without moving the row. First delivery wins: a
        replayed event must not re-anchor the row past rows that came since.
        """
        order = self.projection.steer_journal_order
        if entry.id in order:
            return
        order[entry.id] = self._steer_anchor(entry=entry) or entry.id
        # Bound the map to rows still in the tail: a trimmed steer can no longer
        # be moved, so prune on delivery rather than on every append.
        live = {row.id for row in self.projection.transcript}
        self.projection.steer_journal_order = {k: v for k, v in order.items() if k in live}

    def _find(self, entry_id: str | None) -> TranscriptEntry | None:
        if not entry_id:
            return None
        for entry in reversed(self.projection.transcript):
            if entry.id == entry_id:
                return entry
        return None

    def _close_open_message(self) -> None:
        if self._open_message_id:
            row = self._find(self._open_message_id)
            if row is not None:
                row.final = True
            self._open_message_id = None

    def _sync_subagents(self) -> None:
        # Wire order IS the painted order on both mobile relay web and the native
        # mobile app (native explicitly documents that the daemon ranks its own
        # children). Shared cross-surface ranks (see ``SUBAGENT_FAILURE_ATTENTION_S``):
        #   0 = running/queued, 1 = recent failed, 2 = parked,
        #   3 = quietly settled (completed/cancelled/unknown), 4 = aged-out failed.
        # Python's sort is stable, so ties keep ``self._subagents`` insertion
        # (launch) order — deterministic, and never scrambling running lanes by
        # lexical ``job_id`` as the old ``(status != 'running', job_id)`` key did.
        # Prune against ``self._subagents`` (what this sort orders), NOT graph
        # ``nodes()``: ``_subagents`` retains rows after they leave comms (resume
        # fold, overflow eviction, event-only rows), and dropping a retained
        # row's stamp here would make ``None`` read as fresh and jump it back to
        # rank 1 permanently. Keeping keys a subset of ``_subagents`` bounds the
        # memo to rows the fold still holds.
        settled = self._subagent_settled_at
        for job_id in tuple(settled):
            if job_id not in self._subagents:
                del settled[job_id]
        now = time.time()  # one clock reading per sort pass

        def rank(row: SubagentRow) -> int:
            status = row.status
            if status == "failed":
                return 1 if failure_in_attention_window(settled.get(row.job_id), now=now) else 4
            if status in ("running", "queued"):
                return 0
            if status == "parked":
                return 2
            return 3

        self.projection.subagents = sorted(self._subagents.values(), key=rank)

    def set_location_prompt(self, prompt: dict[str, Any] | None) -> bool:
        if self.projection.location_prompt == prompt:
            return False
        self.projection.location_prompt = dict(prompt) if prompt is not None else None
        self._bump()
        return True

    def set_effective_identity(self, identity: dict[str, str] | None) -> bool:
        if self.projection.effective_identity == identity:
            return False
        self.projection.effective_identity = identity
        self._bump()
        return True

    def set_settings_result(self, kind: str, result: dict[str, Any]) -> None:
        """Record the latest settings outcome of ``kind`` for the phone (R1-M2).

        See ``SessionProjection.settings_results``: one slot per kind, the
        newest outcome replacing the older one because settings are last-wins.
        """
        if self.projection.settings_results.get(kind) == result:
            return
        self.projection.settings_results = {**self.projection.settings_results, kind: result}
        self._bump()

    def _bump(self) -> None:
        self.projection.version += 1
