"""Event controller — marshals SessionProtocol events into Textual messages.

The agent emits typed :class:`~local_operator.harness.types.AgentEvent`s on
whatever loop/task they originate from. The TUI must only mutate widgets on
the Textual thread, so the controller converts each engine event into a
Textual :class:`~textual.message.Message` and ``app.post_message``s it. All
widget mutation then happens in the app's message handlers, on the right
thread. This keeps the engine → UI boundary clean: the agent
never imports the TUI.

Threading: ``post_message`` is safe only from the app's own asyncio loop.
``SessionProtocol`` delivery is documented same-loop, so every ``_post``
here runs on the right loop. Cross-thread producers must use
``app.call_from_thread``; the flush timer is started by POSTING an internal
:class:`StartFlushTimer` message instead of calling ``set_interval`` from an
event callback (TUI-024).

Ordering hazards handled by the controller:

- A **superseded ``agent_end``** can arrive AFTER the next ``agent_start``
  (dispatch crosses an async hop). Running teardown then would kill the live
  turn's loader. The controller adopts the generation stamped on each
  ``agent_start`` and drops ``agent_end`` events carrying an older
  generation. When the producer does not stamp generations (older harnesses
  emit ``generation == 0``), a monotonic turn counter inside the controller
  keys the same guard off ``agent_start`` arrivals.
- **Orphaned ``tool_execution_end``** events (an end with no matching start
  card yet) are buffered keyed by ``tool_call_id`` and attached when the
  start arrives; the buffer is dropped at turn end.

``message_update`` deltas are coalesced: the controller buffers incoming
deltas and flushes them on a ~30 Hz timer rather than posting per-token,
with an equality guard so identical text is free.
"""

from __future__ import annotations

from typing import Any, Callable

from textual.message import Message

from local_operator.harness.types import (
    AgentEvent,
    CompactionEndEvent,
    CompactionStartEvent,
    HistoryDeltaEvent,
    ImageContent,
)
from local_operator.harness.types import Message as HarnessMessage
from local_operator.harness.types import (
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelChangeEvent,
    MonitorDeltaEvent,
    NoticeEvent,
    PeerMessageDeliveredEvent,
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
    TurnStartEvent,
    Usage,
    WakeDeliveredEvent,
)
from local_operator.session.inline_ui_text import (
    INLINE_UI_V1,
    InlineGridSegment,
    extract_image_grid_segments_overlay,
    extract_terminal_image_grid_segments,
    project_inline_ui,
    terminal_inline_ui,
)
from local_operator.session.runtime.types import EVENT_MUTE_DROP_TYPES
from local_operator.tui.widgets.transcript import NoticeKind

#: Streaming updates flush at ~30 fps (the coalesced cadence).
FLUSH_INTERVAL_S = 1.0 / 30.0


# --- Textual messages posted by the controller -----------------------------
# Each wraps the engine event so the app can mutate widgets on its own thread.


class SessionEvent(Message):
    """Queued events retain the viewer that emitted them across navigation."""

    origin: EventController | None = None
    projection: bool = False


class StartFlushTimer(SessionEvent):
    """Internal: start the 30 Hz flush timer on the app thread (TUI-024)."""


class TurnStarted(SessionEvent):
    """An ``agent_start`` for the CURRENT generation."""


class TurnEnded(SessionEvent):
    """An ``agent_end`` that matched the current generation."""

    def __init__(
        self,
        aborted: bool,
        error: str | None,
        *,
        context_tokens: int = 0,
        usage: Any = None,
        context_is_estimate: bool = False,
        cut_off: bool = False,
        cut_off_cause: str = "",
        notify: bool = True,
        quiet_accepted: bool = False,
        provider_failure: Any = None,
    ) -> None:
        super().__init__()
        self.quiet_accepted = quiet_accepted
        self.aborted = aborted
        self.error = error
        self.provider_failure = provider_failure
        #: True when the session CLASSIFIED this end as an involuntary cut-off
        #: (``AgentEndEvent.cut_off_cause``). A distinct fact from ``aborted``,
        #: and the only one that can tell a runtime death apart from the user's
        #: own cancel: the taxonomy reports both as an aborted end, with the
        #: cut-off carrying an error notice beside it. Consumers that need the
        #: WORD (the stranded ledger cards) read this.
        self.cut_off = cut_off
        #: The cause TOKEN behind ``cut_off`` (``AgentEndEvent.cut_off_cause``,
        #: e.g. ``runtime-retired``), carried for the one consumer that must
        #: tell the ARMS apart rather than just say "involuntary": the
        #: notification ladder, which raises a retire-for-build cut as the
        #: ``retired`` toast rather than the failure banner (agent review round
        #: 2, MAJOR-1 — the live OS toast is the one surface a poller restate
        #: cannot reach). Empty on synthetics, which keeps them on the
        #: pre-existing error wording.
        self.cut_off_cause = cut_off_cause
        #: §14: whether this turn's completion may notify — the session's ONE
        #: computed value, carried straight off ``AgentEndEvent.notify`` and
        #: consumed by ``_finalize_turn``'s notification tail. Defaulted True
        #: so a synthetic end (the follower's local ``_end_turn_locally``) and
        #: any pre-field producer keep notifying exactly as before.
        self.notify = notify
        self.context_tokens = context_tokens
        self.usage = usage
        self.context_is_estimate = context_is_estimate


class TurnAbandoned(SessionEvent):
    """A turn whose worker returned without a terminal ``agent_end`` reaching us.

    Posted by the APP's turn worker, not by the controller — the controller
    knows nothing of the worker that awaits ``prompt()``. It is deliberately a
    DISTINCT type rather than a synthetic :class:`TurnEnded`: a synthetic end
    would make ``TurnEnded`` mean two different things (a priced, sourced turn
    end and a "we simply stopped hearing about it"), which is the exact class
    of ambiguity that let the status band and the working line be retired by
    two different mechanisms and diverge in the first place. It also carries no
    ``usage``/``context_tokens``, because a turn that produced no ``agent_end``
    has no honest source for those numbers and must not fabricate them.

    ``epoch`` is the ``_turn_epoch`` the worker started under, so a fallback
    that dispatches after a NEWER turn has already opened is dropped rather
    than retiring the live turn's UI.

    ``outcome_known`` separates "this turn ended cleanly" from "this worker has
    nothing to say about how it ended", which ``error=None`` alone cannot
    express. A FOLLOWER's ``prompt()`` returns on the owner's ACK, not at the
    end of the turn, so its worker reaches the ``finally`` carrying
    ``error=None`` while the owner's real outcome is still in flight — and a
    fallback that won the gate on that then toasted "task complete" for a turn
    that had in fact FAILED, contradicting the terminal title, which read the
    real outcome from the end arriving behind it (review R4).
    """

    operation: int | None = None

    def __init__(
        self,
        epoch: int,
        *,
        aborted: bool,
        error: str | None,
        outcome_known: bool = True,
    ) -> None:
        super().__init__()
        self.epoch = epoch
        self.aborted = aborted
        self.error = error
        self.outcome_known = outcome_known


class ContextUsageReported(SessionEvent):
    """One model call reported how large the context was when it ran.

    Separate from :class:`TurnEnded` because it fires per CALL, not per turn.
    An agentic turn is many calls over many minutes, and the context reading
    used to move only when the whole turn settled — so during exactly the
    stretch a user is watching it grow, the band reported the size the context
    had before the turn began. On a long tool-using turn that is a number tens
    of thousands of tokens stale, and it looks live.

    ``usage`` is the whole reading the call reported, not just its size, so the
    band's COST segment can move on the same signal for the same reason. Before
    it did, money appeared only at ``agent_end``: a first turn that spent ten
    minutes in tools showed no cost at all while it ran, which reads as a free
    session precisely while it is becoming an expensive one. ``context_tokens``
    stays a separate field rather than being read back off ``usage`` because the
    controller resolves it with a fallback (``context_tokens or input_tokens``)
    that the raw object does not carry.
    """

    def __init__(self, context_tokens: int, usage: Any = None) -> None:
        super().__init__()
        self.context_tokens = context_tokens
        self.usage = usage


class TurnBoundaryStart(SessionEvent):
    """A ``turn_start`` engine event: one model call is beginning."""


class TurnBoundaryEnd(SessionEvent):
    """A ``turn_end`` engine event: one model call finished."""


class AssistantDelta(SessionEvent):
    """Flushed, coalesced assistant text (full accumulated text)."""

    def __init__(
        self,
        text: str,
        *,
        grids: tuple[dict[str, Any], ...] = (),
        segments: tuple[InlineGridSegment, ...] = (),
    ) -> None:
        super().__init__()
        self.text = text
        # Validated image_grid payloads lifted out of ``text`` (which carries
        # prose only, never fallback F links) in source/offset order.
        self.grids = grids
        # Ordered prose/grid segments preserving interleaving around grids.
        self.segments = segments


class ReasoningDelta(SessionEvent):
    """Flushed, coalesced REASONING text (full accumulated text).

    The reasoning channel's mirror of :class:`AssistantDelta`, and deliberately
    a separate session event rather than a field on it: the app renders the two
    into different blocks with different lifetimes, and a reducer that appends
    both as prose is exactly the transcript corruption
    ``harness/types.ReasoningDeltaEvent`` forbids.

    Carries the accumulated text for the same reason the assistant delta does —
    the app repaints the live block from one value instead of replaying every
    fragment — and it is bounded by the block, not the wire: the wire contract
    is one fragment per event, and this coalescing happens at the TUI's 30 Hz
    flush, above the session and below the renderer.
    """

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text


class ReasoningEnd(SessionEvent):
    """The reasoning phase is over for this model call."""


class AssistantMessageStart(SessionEvent):
    """A new assistant message began streaming."""


class UserMessageStart(SessionEvent):
    """A user message reached the session from ANY front end. Carries the
    prompt (and image count) so the TUI can paint it — the mobile→TUI half of
    keeping the two surfaces in step. The TUI's own prompt path already paints
    its UserBlock optimistically, so the app de-dupes on arrival. The field is
    ``prompt``, not ``text``: Textual's ``Message`` reserves ``text``.

    ``message_id`` is the announced ``Message``'s own id — the correlation key
    the app's pending-echo registry matches on, in the same role
    :class:`PeerMessageDelivered` uses it for. It is what tells a prompt this
    TUI painted apart from a DISTINCT message that happens to carry identical
    words (repeated "yes" / "continue" from the phone, issue #228); matching
    those by text swallowed the foreign row. Defaults to empty for reduced
    event producers and synthetic tests, where the app falls back to its
    historical text match.

    ``injected`` is the STRUCTURAL provenance signal — the announced message
    carried ``provider_payload["harness_injected"]``, so the harness minted this
    row and no person typed it. It is carried alongside the text recogniser
    rather than instead of it, because the two answer the same question by
    different means: the stamp is exact where it exists, and the recogniser
    covers rows written by a build that predates the stamp (the same "either
    signal" tolerance ``harness.rows.is_harness_injection`` documents).

    ``completion_gate`` narrows that: the row is the COMPLETION GATE's
    post-answer injection (``harness.rows.is_completion_gate_injection``), which
    opens a verification segment. The app never paints the row, but it does
    need to know the segment started — that marker is what folds the gate's
    calls, narration and closing summary under one verify bar.
    """

    def __init__(
        self,
        prompt: str,
        images: list[ImageContent] | int,
        message_id: str = "",
        *,
        injected: bool = False,
        completion_gate: bool = False,
    ) -> None:
        super().__init__()
        self.prompt = prompt
        self.message_id = message_id
        self.injected = injected
        self.completion_gate = completion_gate
        # Integer remains accepted for older synthetic tests and reduced event
        # producers. Production carries immutable blocks; only that path can
        # render thumbnails, while the compatibility path preserves its receipt.
        self.images = tuple(images) if not isinstance(images, int) else ()
        self.image_count = images if isinstance(images, int) else len(images)


class AssistantMessageEnd(SessionEvent):
    """The streaming assistant message is complete."""

    def __init__(
        self,
        text: str,
        message_id: str = "",
        *,
        stop_reason: str | None = None,
        has_tool_calls: bool = False,
        retract_inline_ui: bool = False,
        replies: tuple[dict[str, Any], ...] = (),
        grids: tuple[dict[str, Any], ...] = (),
        segments: tuple[InlineGridSegment, ...] = (),
    ) -> None:
        super().__init__()
        self.text = text
        self.message_id = message_id
        # The ONLY thing that distinguishes mid-turn narration from the final
        # answer. The harness sets both on the message immediately before it
        # yields the end event, and this event used to discard them — so the
        # app saw every finalized message as identical prose and could not
        # honour `display.narration`. Keyword-only with defaults: reduced
        # producers and synthetic test messages construct this positionally.
        self.stop_reason = stop_reason
        self.has_tool_calls = has_tool_calls
        self.retract_inline_ui = retract_inline_ui
        self.replies = replies
        self.grids = grids
        self.segments = segments


class HistoryRowsSettled(SessionEvent):
    """Durable rows that settled while no frontend painted them (reconnect gap).

    Carries the rows verbatim so the app projects them through the SAME
    role-aware settled-history renderer a cold resume uses — user rows as
    user blocks with their images, assistant rows as prose plus paired tool
    cards, custom rows through their own block paths. Routing these through
    :class:`AssistantMessageEnd` painted every role as assistant speech
    (review round 3, MAJOR-1/U7/D1).
    """

    def __init__(self, messages: list[Any], *, reset: bool = False) -> None:
        super().__init__()
        self.messages = messages
        self.reset = reset


class ToolComposing(SessionEvent):
    """The model is still dictating a tool call's arguments."""

    def __init__(self, event: ToolCallComposeEvent) -> None:
        super().__init__()
        self.event = event


class ToolStarted(SessionEvent):
    """A tool execution started; a buffered completion may follow."""

    def __init__(self, event: ToolExecutionStartEvent) -> None:
        super().__init__()
        self.event = event


class ToolEnded(SessionEvent):
    """A tool execution finished."""

    def __init__(self, event: ToolExecutionEndEvent) -> None:
        super().__init__()
        self.event = event


class ToolUpdated(SessionEvent):
    """A running tool streamed a partial result."""

    def __init__(self, event: ToolExecutionUpdateEvent) -> None:
        super().__init__()
        self.event = event


class WakeDelivered(SessionEvent):
    """A scheduled wake's prompt was delivered — render the expandable receipt."""

    def __init__(self, text: str, catchup: bool, wake_id: str = "", occurrence: int = 0) -> None:
        super().__init__()
        self.text = text
        self.catchup = catchup
        self.wake_id = wake_id
        self.occurrence = occurrence


class MonitorDelta(SessionEvent):
    """A material monitor delta was delivered — render the expandable receipt.

    The ``WakeDelivered`` sibling: a monitor re-runs a read-only call with no
    model in the loop, so the delivery arrives with no user keystroke either,
    and the collapsed line has to name WHICH monitor fired. ``monitor_id`` is
    the cancel handle; the counts ride along so a surface can render them
    without re-parsing the envelope sentence.
    """

    def __init__(
        self, text: str, monitor_id: str = "", name: str = "", changes: int = 0, skipped: int = 0
    ) -> None:
        super().__init__()
        self.text = text
        self.monitor_id = monitor_id
        self.name = name
        self.changes = changes
        self.skipped = skipped


class PeerMessageDelivered(SessionEvent):
    """A message from another local lop session (`lop send`) was delivered.

    Carries the raw body and the advisory sender identity so the app can paint
    the cross-session indicator immediately, even while the session is idle.
    ``message_id`` is the persisted transcript row's id, recorded by the app so
    a later history replay does not mount a second copy of the same delivery.
    ``custom_type`` is the delivery's provenance kind (empty = peer), so the
    live paint chooses the same card the replay fold does (§13.4).
    """

    def __init__(
        self,
        body: str,
        sender: dict[str, Any],
        message_id: str = "",
        custom_type: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.body = body
        self.sender = sender
        self.message_id = message_id
        self.custom_type = custom_type
        #: The persisted row's own ``details`` (round 13). The bridge card is
        #: built from the row's VALIDATED provenance, so the live paint needs
        #: the same input the replay fold reads; carrying only ``body`` here is
        #: what made the live bridge branch read an attribute this message does
        #: not have. Empty on a plain peer delivery, which is what every peer
        #: path paints from anyway.
        self.details: dict[str, Any] = dict(details or {})


class NoticePosted(SessionEvent):
    """A notice to surface in the transcript."""

    def __init__(
        self,
        text: str,
        kind: NoticeKind,
        headline: str = "",
        *,
        code: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.text = text
        self.code = code
        self.params = params or {}
        # Annotated, not inferred: pyright WIDENS a literal to ``str`` when it
        # infers an attribute's type from an assignment, which silently undid the
        # typing at the one hop that carries a kind across a thread boundary.
        self.kind: NoticeKind = kind
        #: The emitter's SHORT glance for the boot toast, or "" for none. See
        #: ``NoticeEvent.headline``: a toast with no headline falls through to a
        #: blind cell cut that lands mid-phrase, and these notices are emitted
        #: one process away, where the viewer could only recover a headline by
        #: matching on prose.
        self.headline = headline


class CompactionStarted(SessionEvent):
    """Context compaction began."""

    def __init__(self, reason: str) -> None:
        super().__init__()
        self.reason = reason


class CompactionEnded(SessionEvent):
    """Context compaction finished.

    Carries what the pass achieved (the history size either side of it, and the
    strategy that ran) so the notice can report a result rather than only the
    fact that something happened.
    """

    def __init__(
        self,
        reason: str,
        success: bool,
        strategy: str = "",
        tokens_before: int = 0,
        tokens_after: int = 0,
        detail: str | None = None,
    ) -> None:
        super().__init__()
        self.reason = reason
        self.success = success
        self.strategy = strategy
        self.tokens_before = tokens_before
        self.tokens_after = tokens_after
        #: Optional clause explaining a pass whose timing the numbers do not
        #: explain (the compaction advisor firing below the threshold).
        self.detail = detail


class RetryStarted(SessionEvent):
    """A provider call is being retried."""

    def __init__(self, attempt: int, error: str, fallback_model: str | None) -> None:
        super().__init__()
        self.attempt = attempt
        self.error = error
        self.fallback_model = fallback_model


class EffectiveModelChanged(SessionEvent):
    """The model actually serving requests changed (fallback or recovery).

    What the status band repaints its model segment from: ``provider`` and
    ``model_id`` name the model now answering, ``is_fallback`` says whether it
    is a fallback detour or the selected model back in force. Carried as data
    rather than read off the session at handling time because the event
    crosses the controller's thread boundary — by the time the app thread
    handles it, the session may already be mid-way through the NEXT edge.
    """

    def __init__(
        self,
        provider: str,
        model_id: str,
        effort: str | None,
        reason: str,
        is_fallback: bool,
    ) -> None:
        super().__init__()
        self.provider = provider
        self.model_id = model_id
        self.effort = effort
        self.reason = reason
        self.is_fallback = is_fallback


class RetryEnded(SessionEvent):
    """A provider retry resolved."""

    def __init__(self, success: bool) -> None:
        super().__init__()
        self.success = success


class SteeringDelivered(SessionEvent):
    """Queued mid-turn messages reached the model's context.

    The receipt the ``steering — may stop a running tool`` row was missing:
    the app settles that row against this instead of leaving a promise about the
    future standing after the future arrived. ``count`` is how many messages
    went in at the one boundary.

    ``origin`` is the controller that posted it, and it is what makes the
    receipt safe across a session swap (issue #160, F3). A generation number
    cannot answer this hazard: generations are per-controller, and the stale
    event comes from a DIFFERENT controller with its own counter, so the two
    numbers are not comparable. Identity is, and the app drops a delivery whose
    origin is no longer the controller it is listening to — see
    ``OperatorApp.on_steering_delivered``. ``None`` means "unstamped, treat as
    current": a hand-posted message in a test is simulating the live session,
    and only a stamped origin can be PROVEN stale.
    """

    def __init__(self, count: int, origin: "EventController | None" = None) -> None:
        super().__init__()
        self.count = count
        self.origin = origin


class SubagentStarted(SessionEvent):
    """A child session was registered as a background ``task`` job."""

    def __init__(self, job_id: str, label: str, agent_id: str | None = None) -> None:
        super().__init__()
        self.job_id = job_id
        self.label = label
        self.agent_id = agent_id


class SubagentProgress(SessionEvent):
    """A throttled relay of a child session's activity (tool starts/ends,
    message ends — never per-token deltas; the relay bounds that)."""

    def __init__(self, job_id: str, label: str, progress: str) -> None:
        super().__init__()
        self.job_id = job_id
        self.label = label
        self.progress = progress


class SubagentEnded(SessionEvent):
    """A child session settled; the app repaints the band's subagent row.

    The band is the only surface this touches — the row flips from its
    spinner to the ✓/✗ outcome glyph on the next refresh. No transcript line
    is appended; the live band row IS the news."""

    def __init__(
        self,
        job_id: str,
        label: str,
        status: str,
        result_text: str | None = None,
        error_text: str | None = None,
    ) -> None:
        super().__init__()
        self.job_id = job_id
        self.label = label
        self.status = status
        self.result_text = result_text
        self.error_text = error_text


class SupplementProgress(SessionEvent):
    """One ``supplement_progress`` beat (turn supplements, memo §2.7).

    Carries the row's own fields rather than a re-shaped view: the app places
    the beat by ``anchor`` and hands ``details`` to the block, and the block
    re-renders as a pure function of them — so a repeated or out-of-order
    beat repaints identically instead of accumulating state. No generation
    guard: a supplement job is not a turn boundary, and the beat's own
    ``(anchor, job, version)`` is its identity.

    ``files``/``components`` are the row's shapes (present on decided/done
    only, empty otherwise); ``error``/``error_type`` mirror the row. ``sounds``
    rides the same beats as ``files`` (a generated sound is ready at ``decided``,
    like a callout), and is kept OUT of ``details()`` when empty so a
    sound-free beat's mapping stays byte-identical to before the field existed.
    The mapping is assembled here, where the wire event is known, and NOT read
    from the live payload by the app.
    """

    def __init__(
        self,
        anchor: str,
        job: str,
        version: int,
        state: str,
        stage: str = "",
        elapsed_s: float = 0.0,
        files: list[dict[str, object]] | None = None,
        components: list[dict[str, object]] | None = None,
        error: str = "",
        error_type: str = "",
        sounds: list[dict[str, object]] | None = None,
        sounds_more: int = 0,
        withheld: list[dict[str, object]] | None = None,
        withheld_more: int = 0,
    ) -> None:
        super().__init__()
        self.anchor = anchor
        self.job = job
        self.version = version
        self.state = state
        self.stage = stage
        self.elapsed_s = elapsed_s
        self.files = list(files or [])
        self.components = list(components or [])
        self.sounds = list(sounds or [])
        self.sounds_more = int(sounds_more)
        self.withheld = list(withheld or [])
        self.withheld_more = int(withheld_more)
        self.error = error
        self.error_type = error_type

    def details(self) -> dict[str, object]:
        """The row-shaped mapping the block re-renders from.

        The event IS a partial row: ``anchor``/``job``/``version``/``state``
        are the row's own keys, and the two list fields are present exactly
        when the row carries them (decided/done). Building the mapping here
        keeps the app from re-deriving the wire in two places.
        """
        details: dict[str, object] = {
            "anchor": self.anchor,
            "job": self.job,
            "version": self.version,
            "state": self.state,
            "files": list(self.files),
            "components": list(self.components),
            "error": self.error,
        }
        if self.sounds:
            details["sounds"] = list(self.sounds)
        if self.sounds_more > 0:
            details["sounds_more"] = self.sounds_more
        if self.withheld:
            details["withheld"] = list(self.withheld)
        if self.withheld_more > 0:
            details["withheld_more"] = self.withheld_more
        return details


class EventController:
    """Subscribes to a session and posts Textual messages for each event.

    Construct with the session and the app (for ``post_message`` / timers).
    The controller is engine-agnostic; it works against any
    ``SessionProtocol``, including the test ``FakeSession``.

    Generation guard (TUI-001): the app-side current generation is adopted
    from each stamped ``agent_start``; an ``agent_end`` stamped with an
    OLDER generation is dropped so the live turn's loader survives. When the
    producer does not stamp generations (absent/None/0 on both sides), a
    monotonic turn counter inside the controller — bumped on every
    ``agent_start`` — provides the same guarantee for older harnesses.
    """

    def __init__(self, session: Any, app: Any) -> None:
        self._session = session
        self._app = app
        self._generation: int = 0
        self._turn_counter: int = 0  # monotonic fallback for older producers
        self._stamped_start_turn: int | None = None
        self._pending_tool_ends: dict[str, ToolExecutionEndEvent] = {}
        self._started_tools: set[str] = set()
        self._assistant_buffer: str = ""
        self._assistant_source_version: int | None = None
        self._assistant_inline_ui: tuple[str, object] = ("", None)
        self._assistant_seen: str = ""
        self._assistant_grids_seen: tuple[dict[str, Any], ...] = ()
        self._assistant_segments_seen: tuple[InlineGridSegment, ...] = ()
        #: The reasoning channel's buffer, flushed on the same 30 Hz tick as the
        #: assistant text and for the same reason: a reasoning model emits a
        #: fragment per token, and posting one session event per fragment would
        #: put thousands of messages through Textual's queue during a long
        #: think.
        self._reasoning_buffer: str = ""
        self._reasoning_seen: str = ""
        #: Whether a reasoning phase is currently OPEN -- at least one fragment
        #: has been buffered and the app has not yet been told it ended. Tracked
        #: rather than inferred so a turn that never reasons posts no
        #: ``ReasoningEnd`` at all (see :meth:`_close_reasoning_phase`).
        self._reasoning_open: bool = False
        self._flush_timer = None
        self._unsubscribe: Callable[[], Any] | None = None
        self._restoring_projection = False
        self._parked = False

    # -- lifecycle ----------------------------------------------------------
    def set_parked(self, parked: bool) -> None:
        """Mute delta-grade traffic for a source nobody is looking at.

        WHY THIS EXISTS. The sidebar prewarms every live session it can see, so
        opening it attaches up to ``RETAINED_PRESENTATIONS`` real subscriptions
        held for ``SIDEBAR_IDLE_RELEASE_S``. Each streaming delta of each of
        those OTHER conversations was then decoded, deserialized, deduped,
        dispatched, posted as a Textual message, and dequeued by the app --
        which discarded it, because ``_reduce_hidden_session_event`` paints
        nothing for a hidden source. Measured on 12 background sessions: ~229
        such events/s, every one hidden-source, +9 points of a core. The full
        delivery cost of a result thrown away.

        WHAT THIS DOES *NOT* FIX, stated here because this is where the next
        investigator lands. Typing is measurably slower with the sidebar open
        than closed, and THIS PATH IS NOT THE CAUSE -- do not re-derive the
        retracted attribution from the numbers above. An ABBA A/B put this
        change at 153.8 ms against 143.1 ms without it (within noise) while
        closed sat at 121.1 ms; an independent QA replication measured
        109.5 ms with / 100.3 ms without / 86.7 ms closed and reached the same
        conclusion. A CEILING ARM that dropped the identical events at the
        owner's ``_relay_on_loop`` -- i.e. before they ever reach a viewer --
        did not close the gap either, which retires viewer-side gating on the
        event path as a CLASS: no filter placed here can recover it, however
        aggressive. The leading open suspect is ``_prepare_sidebar_session``
        (93 ms median, on the event loop, two per prewarm refresh), not event
        fan-in. The justification for this mode is the discarded work above,
        and nothing else.

        WHY IT IS A MODE HERE, AND NOT A DEFERRED ``subscribe()``. The obvious
        fix -- do not subscribe a speculative source at all -- does not work,
        and it fails silently. ``AttachedSession._emit_or_buffer`` does not DROP
        an event when nobody is subscribed, it BUFFERS it (``attached.py``: ``if
        not self._ready_for_events or not self._handlers: ...append``). A
        parked source is ready-for-events with zero handlers, which is exactly
        that branch, so deferring the subscribe trades CPU for an unbounded
        list: measured at 8,169 events parked across 12 sources in 25 s (327/s
        and climbing), which the commit path would then hand over in ONE drain
        -- an avalanche landing on the click, i.e. on precisely the switch
        latency the retention tuning exists to protect. Staying subscribed and
        declining the work HERE keeps the drop where the events are already
        known to be discardable.

        WHAT SURVIVES THE MUTE. Only per-token/per-chunk traffic is dropped
        (see ``_PARKED_DROP_TYPES``). Everything that changes a parked
        conversation's OBSERVABLE state still flows: turn/agent boundaries keep
        ``source.turn`` honest (a turn that starts or ends while parked is
        still noticed, which is what the notifier, the abandon path and the
        commit-time gate read), tool starts/ends keep card pairing intact so a
        revealed view does not paint a succeeded call as interrupted,
        compaction boundaries still release input held for the source, and
        notices/wakes/peer deliveries are session facts a viewer must not miss.
        The dropped events are recoverable by construction: the owner folds
        them into ``live_events`` and ``restore_live_projection`` replays that
        seed at commit, which is the same path a mid-turn join already uses.
        ``reasoning_delta`` is the ONE exception to that sentence, and it is the
        exception the shared set documents: reasoning is display-only and never
        durable, so nothing a revealed viewer holds is WRONG without it -- the
        thinking simply starts at the reveal, which is also what a mid-turn join
        sees. It is dropped anyway because it is the chattiest member of the set.
        """
        if parked == self._parked:
            return
        self._parked = parked
        # The app-side drop above is the semantic contract; the DELIVERY
        # underneath it is not free — measured ~0.26 ms per delivered frame,
        # linear in frames/s, scaling with payload bytes (the frames carry the
        # accumulated message), on top of the owner serialising each frame per
        # connection. So the parked state is pushed DOWN to the wire as well:
        # a viewer whose owner advertises ``event-mute-v1`` asks it to stop
        # sending the same delta-grade types until reveal, which removes the
        # socket read, JSON decode and deserialization entirely. Best-effort
        # and idempotent — a viewer on an older owner, or a lost op, simply
        # keeps paying the delivery the app-side drop already covers.
        #
        # NOT the cause of the open-vs-closed TYPING gap (see the docstring:
        # the ceiling arm retired viewer-side gating as that class). This is a
        # throughput/CPU fix for what the parked subscription literally sends.
        session = self._session
        set_mute = getattr(session, "set_event_mute", None)
        if callable(set_mute):
            set_mute(parked)
        if parked:
            # A parked controller must not hold a 30 Hz timer for text nobody
            # can see; the buffer it would flush is dropped below anyway.
            self._stop_flush_timer()
            self._assistant_buffer = ""
            self._assistant_source_version = None
            self._assistant_inline_ui = ("", None)
            self._assistant_seen = ""
            self._assistant_grids_seen = ()
            self._assistant_segments_seen = ()
            # The reasoning buffer too. Not because it could have grown while
            # parked -- the drop above means no fragment reaches the handler --
            # but so a reveal cannot paint a stale partial phase inherited from
            # before the drop started. ``_reasoning_seen`` is left where it is,
            # so the flush that follows a reveal posts only what arrives after
            # it.
            self._reasoning_buffer = ""

    @property
    def parked(self) -> bool:
        """Whether delta-grade events are being dropped (test/inspection hook)."""
        return self._parked

    def restore_live_projection(
        self, state: Any, rendered_ids: set[str], settled_tools: set[str]
    ) -> None:
        """Rebuild a newly visible viewport from the owner's canonical seed.

        A hidden context reduced events without retaining widgets. Replaying
        the seed paints its in-flight state, but is not a new source turn or a
        completion acknowledgement.
        """
        from local_operator.harness.types import AgentStartEvent
        from local_operator.session.attached import deserialize_event
        from local_operator.session.runtime.inline_ui_egress import (
            filter_provider_carrier,
            strip_null_inline_ui_rows,
        )

        if not getattr(state, "streaming", False):
            return
        self._restoring_projection = True
        try:
            self._on_event(AgentStartEvent(generation=state.generation))
            raw_overlay = getattr(state, "_live_inline_ui", None)
            # Defense in depth: the TUI surface never negotiates provider-login
            # cards; strip them and omit empty envelopes even for synthetic states.
            local_overlay: dict[str, Any] | None = None
            if raw_overlay:
                filtered = filter_provider_carrier({"inline_ui": raw_overlay}, capable=False)
                local_overlay = strip_null_inline_ui_rows(filtered.get("inline_ui"))
            for data in state.live_events:
                # The local store, unlike a socket seed, holds the overlay
                # privately so an ordinary state dump stays a legacy shape.
                if local_overlay and data.get("type") == "message_update":
                    data = {**data, "inline_ui": local_overlay}
                elif "inline_ui" in data:
                    filtered_event = filter_provider_carrier(data, capable=False)
                    cleaned_overlay = strip_null_inline_ui_rows(filtered_event.get("inline_ui"))
                    if cleaned_overlay is None:
                        data = {k: v for k, v in filtered_event.items() if k != "inline_ui"}
                    else:
                        data = {**filtered_event, "inline_ui": cleaned_overlay}
                event = deserialize_event(data)
                identity = str(getattr(getattr(event, "message", None), "id", "") or "")
                if identity and identity in rendered_ids:
                    continue
                if getattr(event, "tool_call_id", None) in settled_tools:
                    continue
                self._on_event(event)
            # A prepared attachment's first frame must include the current
            # partial answer, not wait another coalescer interval for a token.
            self._flush_assistant()
        finally:
            self._restoring_projection = False

    def register_restored_tools(self, call_ids: set[str]) -> None:
        """A replayed call row is a valid start counterpart for a later result.

        A gate may precede tool_execution_start, and the owner can omit already
        durable call messages from its live seed. Without this registration the
        controller buffers the eventual end forever despite a real card already
        being present in the restored viewport.
        """
        self._started_tools.update(call_ids)
        for call_id in call_ids:
            buffered = self._pending_tool_ends.pop(call_id, None)
            if buffered is not None:
                self._post(ToolEnded(buffered))

    def subscribe(self) -> None:
        """Register with the session; the returned callable unsubscribes."""
        self._unsubscribe = self._session.subscribe(self._on_event)

    def dispose(self) -> None:
        """Unsubscribe and stop the flush timer (idempotent)."""
        self._stop_flush_timer()
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None

    @property
    def generation(self) -> int:
        """Current turn generation (test/inspection hook)."""
        return self._generation

    @property
    def pending_tool_ends(self) -> dict[str, ToolExecutionEndEvent]:
        """Orphaned tool ends awaiting their start (test hook)."""
        return self._pending_tool_ends

    # -- event dispatch -----------------------------------------------------
    def _on_event(self, event: AgentEvent) -> None:
        """Route one engine event to its handler (sync or async-safe)."""
        event_type = event.type
        # The drop is FIRST, before the handler lookup and before anything can
        # mint a Textual message: the cost this closes is the delivery, not the
        # handler (the reduction the app finally runs is 1.1 us/call, 0.025% of
        # a core -- the ~9 points sat in getting there). Guarded on the restore
        # path too, which replays the seed through this same entry point while
        # the source is being revealed and must NOT be muted.
        if self._parked and not self._restoring_projection:
            if event_type in self._PARKED_DROP_TYPES:
                return
        handler = self._HANDLERS.get(event_type)
        if handler is not None:
            handler(self, event)

    # -- per-event handlers -------------------------------------------------
    def _handle_agent_start(self, event: AgentEvent) -> None:
        # New turn: adopt the stamped generation when present; older
        # producers fall back to the controller's monotonic turn counter.
        gen = getattr(event, "generation", None)
        if gen:  # stamped by the harness (per-session monotonic, >= 1)
            self._generation = int(gen)
        else:
            self._generation += 1
        self._turn_counter += 1
        # The turn counter of the run whose start currently owns the UI:
        # an unstamped agent_end after a newer start must be dropped (see
        # _handle_agent_end).
        if gen:
            self._stamped_start_turn = None
        else:
            self._stamped_start_turn = self._turn_counter
        self._pending_tool_ends.clear()
        self._started_tools.clear()
        self._assistant_buffer = ""
        self._assistant_source_version = None
        self._assistant_inline_ui = ("", None)
        self._assistant_seen = ""
        self._assistant_grids_seen = ()
        self._assistant_segments_seen = ()
        # And the reasoning buffer: a new turn's first model call starts a new
        # thinking phase, and a fragment inherited from the previous turn would
        # be painted as this one's.
        self._reasoning_buffer = ""
        self._reasoning_seen = ""
        self._reasoning_open = False
        self._post(TurnStarted())

    def _handle_agent_end(self, event: AgentEvent) -> None:
        # Superseded hazard: an agent_end can arrive
        # AFTER the next agent_start when dispatch crosses an async hop.
        # Drop ends stamped with a generation OLDER than the current one;
        # unstamped ends (older producers) belong to the current turn.
        gen = getattr(event, "generation", None)
        if gen:
            if gen < self._generation:
                return  # superseded: belongs to an earlier (newer stamped) turn
        elif self._stamped_start_turn is not None and self._turn_counter > self._stamped_start_turn:
            # Unstamped end (older producer) but the controller has seen a
            # NEWER start since the one that opened this run: the end belongs
            # to the superseded earlier turn and must not tear down the live
            # one.
            return
        # Final flush BEFORE stopping the timer so no buffered tail is lost
        # (TUI-005); message_end also stops the timer after its own flush
        # (TUI-006). Reasoning rides along: a turn cut off mid-think ends with
        # buffered fragments and no message_end at all.
        self._flush_assistant()
        self._close_reasoning_phase()
        self._pending_tool_ends.clear()
        self._stop_flush_timer()
        # Feed usage into the status band (D10). Cost must SUM every model
        # call in the turn — the harness emits one assistant message per call
        # and a tool-using turn spends most of its tokens in the earlier
        # calls; the old overwrite-on-each-iteration loop counted only the
        # last one. context_tokens is a point-in-time size, taken from the
        # last message that reports it.
        usage = None
        totals = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        cost_components: list[Usage] = []
        context_tokens = 0
        for message in getattr(event, "messages", None) or []:
            message_usage = getattr(message, "usage", None)
            if message_usage is None:
                continue
            totals["input"] += getattr(message_usage, "input_tokens", 0) or 0
            totals["output"] += getattr(message_usage, "output_tokens", 0) or 0
            totals["cache_read"] += getattr(message_usage, "cache_read_tokens", 0) or 0
            totals["cache_write"] += getattr(message_usage, "cache_write_tokens", 0) or 0
            # Preserve each billed call rather than collapsing a partial receipt
            # beside every call's tokens. The consumer prices these components
            # independently, so reported calls stay authoritative while calls
            # without receipts still receive their estimate exactly once.
            components = getattr(message_usage, "cost_components", None)
            cost_components.extend(
                component.model_copy() for component in components or [message_usage]
            )
            usage = message_usage
            context_tokens = (
                getattr(message_usage, "context_tokens", None)
                or getattr(message_usage, "input_tokens", 0)
                or context_tokens
            )
        # ...AND THE RECEIPTS OF ROWS THE WIRE BOUND DROPPED. A REMOTE viewer
        # only sees what ``harness.wire.bound_agent_end_for_wire`` emits, and
        # that bound keeps the newest ``AGENT_END_MESSAGE_TAIL_MAX`` messages
        # when a deep turn would otherwise cross the socket line. Its
        # ``usage_aggregate`` folds every dropped row's receipt (see
        # ``wire._usage_aggregate``), so adding it here is what keeps the band
        # honest: without it a 3,000-message turn would report the spend of its
        # last 24 messages. In-process events never carry the key, so the local
        # TUI path is unchanged.
        aggregate = getattr(event, "usage_aggregate", None)
        if isinstance(aggregate, dict):
            totals["input"] += int(aggregate.get("input_tokens") or 0)
            totals["output"] += int(aggregate.get("output_tokens") or 0)
            totals["cache_read"] += int(aggregate.get("cache_read_tokens") or 0)
            totals["cache_write"] += int(aggregate.get("cache_write_tokens") or 0)
            cost_components.extend(
                Usage.model_validate(component)
                for component in aggregate.get("cost_components") or []
            )
            # Only when no retained message reported one: the aggregate is the
            # OLDER suffix, and the newest occupancy reading is the turn's.
            if not context_tokens:
                context_tokens = int(aggregate.get("context_tokens") or 0)
            if usage is None:
                usage = Usage.model_validate(aggregate)
        if usage is not None:
            usage = Usage(
                input_tokens=totals["input"],
                output_tokens=totals["output"],
                cache_read_tokens=totals["cache_read"],
                cache_write_tokens=totals["cache_write"],
                context_tokens=context_tokens or None,
                cost_components=cost_components,
                billing_basis=(
                    cost_components[0].billing_basis
                    if cost_components
                    and all(
                        c.billing_basis == cost_components[0].billing_basis for c in cost_components
                    )
                    else None
                ),
                account_ref=(
                    cost_components[0].account_ref
                    if cost_components
                    and all(
                        c.account_ref == cost_components[0].account_ref for c in cost_components
                    )
                    else None
                ),
            )
        # The aggregate still prices the calls. A post-turn compaction can stamp
        # a newer occupancy level on the boundary without corrupting that bill.
        settled_context = getattr(event, "context_tokens", None)
        self._post(
            TurnEnded(
                getattr(event, "aborted", False),
                getattr(event, "error", None),
                context_tokens=(settled_context if settled_context is not None else context_tokens),
                usage=usage,
                context_is_estimate=settled_context is not None,
                # The classifier's verdict, carried beside the outcome it
                # rewrote: `_classify_cut_off` reports a cut-off as
                # `aborted=False, error=<notice>`, so the fact that this was an
                # involuntary stop exists nowhere else on the wire.
                cut_off=bool(getattr(event, "cut_off_cause", "") or getattr(event, "cut_off", "")),
                # The TOKEN behind that verdict, for the notification ladder's
                # retire-for-build arm (round 2, MAJOR-1): the bool alone cannot
                # tell `runtime-retired` apart from every other cut.
                cut_off_cause=str(getattr(event, "cut_off_cause", "") or ""),
                # §14: the session's ONE notify value, forwarded untouched;
                # `_finalize_turn` gates the completion/error toasts on it.
                notify=bool(getattr(event, "notify", True)),
                quiet_accepted=bool(getattr(event, "quiet_accepted", False)),
                provider_failure=getattr(event, "provider_failure", None),
            )
        )

    def _handle_turn_start(self, event: TurnStartEvent) -> None:
        self._post(TurnBoundaryStart())

    def _handle_turn_end(self, event: TurnEndEvent) -> None:
        self._post(TurnBoundaryEnd())

    def _handle_message_start(self, event: MessageStartEvent) -> None:
        # User turns reach here too now (the session emits MessageStartEvent
        # for them so every front end stays in step). Route them apart from
        # assistant starts: an assistant start resets the stream buffer, a
        # user start carries the prompt for the app to paint.
        message = event.message
        # Narrow to Message (not CustomMessage) before touching role/content:
        # a user MessageStartEvent is always a Message, but the field's type
        # is the AgentMessage union, so pyright needs the isinstance.
        if isinstance(message, HarnessMessage) and message.role == "user":
            images = [b for b in message.content if isinstance(b, ImageContent)]
            # The message id rides along as the echo-dedup correlation key: the
            # app registered the same id when it painted the row optimistically,
            # so an event whose id it does not recognise is a genuinely new
            # message and must be painted even when the words repeat (#228).
            #
            # The provenance stamp rides along too, read through the shared
            # decision rather than by poking `provider_payload` here: whether a
            # row was minted by the harness is ONE question (`harness.rows`
            # answers it for the folds, the subagent panel and this bridge), and
            # a second reader of the raw key is the drift that function exists
            # to stop.
            from local_operator.harness.rows import (
                is_completion_gate_injection,
                is_harness_injection,
            )

            self._post(
                UserMessageStart(
                    message.text,
                    images,
                    message.id,
                    injected=is_harness_injection(message),
                    completion_gate=is_completion_gate_injection(message),
                )
            )
            return
        # A new model call: its reasoning is a NEW block, so the buffer starts
        # empty and the app is told the previous phase is over (it may have
        # ended with a tool call and no prose at all, which is the common shape
        # for a tool-use turn -- `on_assistant_message_end` retires it there
        # too, but a border-crossing phase must never inherit a stale buffer).
        self._close_reasoning_phase()
        self._assistant_buffer = ""
        self._assistant_source_version = None
        self._assistant_inline_ui = ("", None)
        self._assistant_seen = ""
        self._assistant_grids_seen = ()
        self._assistant_segments_seen = ()
        self._post(AssistantMessageStart())

    def _handle_reasoning_delta(self, event: AgentEvent) -> None:
        # Buffer the fragment; flush on the 30 Hz timer with the assistant text
        # (coalescing). `getattr` because the dispatch routes on ``event.type``
        # without re-validating: a frame relayed by an older runtime reaches
        # here as a bare AgentEvent and must degrade to nothing, not raise.
        delta = getattr(event, "delta", "")
        if not delta:
            return
        self._reasoning_buffer += delta
        self._reasoning_open = True
        self._request_flush_timer()

    def _close_reasoning_phase(self) -> None:
        """Flush the buffered reasoning and tell the app the phase is over.

        A NO-OP when no phase was ever opened, and that is not an optimisation:
        the app is told about every boundary, and a spurious ``ReasoningEnd``
        posts a message the app must dispatch for a phase that does not exist
        (it also makes the posted-message sequence of a NON-reasoning turn
        differ from what it was before this channel existed, which is exactly
        the kind of drift every front-end contract here tries to avoid). The
        flag is maintained by the first fragment rather than inferred from the
        buffer, because a flush may already have emptied the buffer while the
        phase is still live on screen.
        """
        if not self._reasoning_open:
            return
        self._flush_reasoning()
        self._reasoning_buffer = ""
        self._reasoning_seen = ""
        self._reasoning_open = False
        self._post(ReasoningEnd())

    def _handle_message_update(self, event: MessageUpdateEvent) -> None:
        # Buffer the delta; flush on the 30 Hz timer (coalescing).
        self._assistant_buffer += event.delta
        self._assistant_source_version = getattr(event.message, "_inline_ui_source_version", None)
        self._assistant_inline_ui = (event.message.id, getattr(event, "inline_ui", None))
        self._request_flush_timer()

    def _handle_message_end(self, event: MessageEndEvent) -> None:
        # Adopt the authoritative message text (TUI-020), not the local
        # buffer; final flush, then stop the timer (TUI-006).
        text = getattr(event.message, "text", None)
        if text is None:
            text = self._assistant_buffer
        envelope = getattr(event, "inline_ui", None)
        rows = envelope.get("messages") if isinstance(envelope, dict) else None
        message_id = event.message.id
        retract = isinstance(rows, dict) and message_id in rows and rows[message_id] is None
        if not text and self._assistant_source_version == 1:
            previous = project_inline_ui(
                self._assistant_buffer,
                streaming=True,
                source_version=1,
                capabilities=frozenset({INLINE_UI_V1}),
            )
            if "inline_ui" in previous:
                # An empty authoritative final usually preserves streamed prose.
                # A previously shown provisional widget is the exception.
                text = previous["text"]
                retract = True
        elif not text and retract:
            text = self._assistant_buffer  # Attached updates already contain prose only.
        self._assistant_buffer = text
        self._assistant_source_version = getattr(event.message, "_inline_ui_source_version", None)
        self._assistant_inline_ui = (message_id, envelope)
        replies: list[dict[str, Any]] = []
        text, grids, segments = self._assistant_segments(streaming=False, replies=replies)
        next_segments: tuple[InlineGridSegment, ...] = segments
        if retract and not text.strip():
            grids = ()
            next_segments = (("prose", text),) if text.strip() else ()
        # The final prose and action set must come from the *same* validated
        # lowering, including when a stale overlay was rejected.
        self._flush_assistant(final_text=text, grids=grids, segments=next_segments)
        # The model has stopped thinking for this call: flush whatever reasoning
        # is still buffered and close the phase, BEFORE the assistant end event
        # so the app sees the reasoning complete before the answer's block
        # settles (the ordering the app's retirement relies on).
        self._close_reasoning_phase()
        self._stop_flush_timer()
        message = event.message
        # `getattr` with a default on both: reduced event producers and
        # synthetic test messages do not always carry these fields.
        #
        # The fallback DIRECTION is deliberate: a missing `tool_calls` degrades
        # to `has_tool_calls=False`, which classifies as "not narration" and
        # KEEPS the prose. A producer we cannot interrogate must never cost the
        # user a message.
        self._post(
            AssistantMessageEnd(
                text,
                message.id,
                stop_reason=getattr(message, "stop_reason", None),
                has_tool_calls=bool(getattr(message, "tool_calls", None)),
                retract_inline_ui=retract,
                replies=(
                    tuple(replies)
                    if not retract and getattr(message, "role", None) == "assistant"
                    else ()
                ),
                grids=grids,
                segments=next_segments,
            )
        )
        # Keep the context reading live THROUGH the turn, not just after it.
        # One agentic turn is many model calls; each reports the context size
        # it ran against, and that is the only signal the band can move on
        # while the agent is still working.
        message_usage = getattr(event.message, "usage", None)
        if message_usage is not None:
            size = (
                getattr(message_usage, "context_tokens", None)
                or getattr(message_usage, "input_tokens", 0)
                or 0
            )
            if size:
                self._post(ContextUsageReported(int(size), message_usage))
            else:
                # A call that reported tokens but no size still cost money, and
                # the cost segment must not be gated on the context segment
                # having something to say. Posting with size 0 lets the app take
                # the money and leave the reading alone.
                self._post(ContextUsageReported(0, message_usage))

    def _handle_history_delta(self, event: HistoryDeltaEvent) -> None:
        # Settled history, not a live stream: nothing here touches the
        # assistant buffer or the flush timer, because these rows were never
        # streaming in THIS frontend. The app owns the role-aware projection.
        self._post(HistoryRowsSettled(list(event.messages), reset=event.reset))

    def _handle_tool_compose(self, event: ToolCallComposeEvent) -> None:
        self._post(ToolComposing(event))

    def _handle_tool_start(self, event: ToolExecutionStartEvent) -> None:
        self._started_tools.add(event.tool_call_id)
        self._post(ToolStarted(event))
        # Attach a buffered (orphaned) end now that the card exists.
        buffered = self._pending_tool_ends.pop(event.tool_call_id, None)
        if buffered is not None:
            self._post(ToolEnded(buffered))

    def _handle_tool_update(self, event: ToolExecutionUpdateEvent) -> None:
        self._post(ToolUpdated(event))

    def _handle_tool_end(self, event: ToolExecutionEndEvent) -> None:
        # Orphaned-end hazard: an end with no matching start card must
        # be BUFFERED, not crash — it attaches when the start arrives, and is
        # dropped at agent_end if the start never comes.
        if event.tool_call_id in self._started_tools:
            self._post(ToolEnded(event))
        else:
            self._pending_tool_ends[event.tool_call_id] = event

    def _handle_notice(self, event: NoticeEvent) -> None:
        self._post(
            NoticePosted(
                event.text, event.kind, event.headline, code=event.code, params=event.params
            )
        )

    def _handle_wake_delivered(self, event: WakeDeliveredEvent) -> None:
        # No generation guard: a wake receipt is a state fact about the
        # session (this prompt was delivered), not a turn-scoped boundary, so
        # a superseded turn cannot invalidate it.
        self._post(WakeDelivered(event.text, event.catchup, event.wake_id, event.occurrence))

    def _handle_monitor_delta(self, event: MonitorDeltaEvent) -> None:
        # The same no-generation-guard rationale as ``_handle_wake_delivered``:
        # a monitor delivery is a state fact about the session (this delta was
        # handed to it, and the receipt must paint ahead of the work it
        # triggered), not a turn-scoped boundary a superseded turn can void.
        self._post(
            MonitorDelta(event.text, event.monitor_id, event.name, event.changes, event.skipped)
        )

    def _handle_peer_message_delivered(self, event: PeerMessageDeliveredEvent) -> None:
        # No generation guard: a peer delivery is a state fact about the
        # session (this message landed), not a turn-scoped boundary, so a
        # superseded turn cannot invalidate it — same rationale as a wake.
        self._post(
            PeerMessageDelivered(
                event.body,
                dict(event.sender),
                event.message_id,
                event.custom_type,
                details=dict(event.details),
            )
        )

    def _handle_steering_delivered(self, event: SteeringDeliveredEvent) -> None:
        # No TURN guard, deliberately: the drain belongs to whichever turn is
        # running, and the app settles a row it is holding a direct reference to
        # rather than looking one up by turn. Within one session a late event
        # finds nothing held and does nothing.
        #
        # A SESSION guard, though, because that reasoning stops holding at a
        # swap (issue #160, F3). `/reload` disposes this controller, but a
        # `steering_delivered` already dispatched is a Textual message sitting
        # in the app's queue, and unsubscribing cannot recall it. It is handled
        # after the swap cleared the held lists — by which time the user may
        # have steered into the REPLACEMENT session, whose row is then held and
        # would be falsely settled by the dying session's drain.
        #
        # Stamped with `self`, not with a generation: generations are
        # per-controller counters, so the outgoing controller's number is not
        # comparable with the incoming one's and could collide with it outright.
        # The app compares against the controller it currently listens to, which
        # is the question actually being asked.
        self._post(SteeringDelivered(getattr(event, "count", 1), origin=self))

    def _handle_compaction_start(self, event: CompactionStartEvent) -> None:
        self._post(CompactionStarted(event.reason))

    def _handle_compaction_end(self, event: CompactionEndEvent) -> None:
        self._post(
            CompactionEnded(
                event.reason,
                event.success,
                event.strategy,
                event.tokens_before,
                event.tokens_after,
                # getattr: a host or session predating the field emits an
                # event without it, same tolerance the token pair had.
                getattr(event, "detail", None),
            )
        )

    def _handle_retry_start(self, event: RetryStartEvent) -> None:
        self._post(RetryStarted(event.attempt, event.error, event.fallback_model))

    def _handle_model_change(self, event: ModelChangeEvent) -> None:
        # No generation guard: the route edge belongs to the session, not to a
        # turn, and a fallback pinned by a stale turn's last request is still
        # the route the next request will take.
        self._post(
            EffectiveModelChanged(
                event.provider,
                event.model_id,
                event.effort,
                event.reason,
                event.is_fallback,
            )
        )

    def _handle_retry_end(self, event: RetryEndEvent) -> None:
        self._post(RetryEnded(event.success))

    # Subagent events ride the PARENT session stream: the child session's own
    # stream is the job manager's problem, and the TUI subscribes to exactly
    # one session. No generation guard here — a child's lifecycle events are
    # not the parent loop's boundary events, so a stale turn cannot supersede
    # them; the job id groups them.
    def _handle_subagent_start(self, event: SubagentStartEvent) -> None:
        self._post(SubagentStarted(event.job_id, event.label, event.agent_id))

    def _handle_subagent_progress(self, event: SubagentProgressEvent) -> None:
        self._post(SubagentProgress(event.job_id, event.label, event.progress))

    def _handle_subagent_end(self, event: SubagentEndEvent) -> None:
        self._post(
            SubagentEnded(
                event.job_id, event.label, event.status, event.result_text, event.error_text
            )
        )

    # Turn supplements ride the session's own stream, AFTER the turn's
    # ``agent_end`` (memo §2.7): the beat is anchored by the answer's message
    # id, so it needs no generation guard and may arrive while the next turn
    # is already running — the app places it by anchor, never by position in
    # the stream. No parked-source drop either: the family is not in
    # ``EVENT_MUTE_DROP_TYPES`` and must not be, because the owner's
    # ``live_events`` seed does NOT accumulate it — a parked viewer that never
    # received the beats would lose the block's live states entirely.
    def _handle_supplement_progress(self, event: SupplementProgressEvent) -> None:
        self._post(
            SupplementProgress(
                event.anchor,
                event.job,
                event.version,
                event.state,
                event.stage,
                event.elapsed_s,
                list(event.files),
                list(event.components),
                event.error,
                event.error_type,
                [dict(item) for item in event.sounds],
                event.sounds_more,
                [dict(item) for item in event.withheld],
                event.withheld_more,
            )
        )

    _HANDLERS = {
        "agent_start": _handle_agent_start,
        "agent_end": _handle_agent_end,
        "turn_start": _handle_turn_start,
        "turn_end": _handle_turn_end,
        "message_start": _handle_message_start,
        "message_update": _handle_message_update,
        "reasoning_delta": _handle_reasoning_delta,
        "message_end": _handle_message_end,
        "history_delta": _handle_history_delta,
        "tool_call_compose": _handle_tool_compose,
        "tool_execution_start": _handle_tool_start,
        "tool_execution_update": _handle_tool_update,
        "tool_execution_end": _handle_tool_end,
        "notice": _handle_notice,
        "wake_delivered": _handle_wake_delivered,
        "monitor_delta": _handle_monitor_delta,
        "peer_message_delivered": _handle_peer_message_delivered,
        "steering_delivered": _handle_steering_delivered,
        "compaction_start": _handle_compaction_start,
        "compaction_end": _handle_compaction_end,
        "retry_start": _handle_retry_start,
        "retry_end": _handle_retry_end,
        "model_change": _handle_model_change,
        "subagent_start": _handle_subagent_start,
        "subagent_progress": _handle_subagent_progress,
        "subagent_end": _handle_subagent_end,
        "supplement_progress": _handle_supplement_progress,
    }

    #: Event types a PARKED source drops outright (see :meth:`set_parked`).
    #: The ROLE split: this is the app-side half of the same contract the wire
    #: mute enforces, and the definition is SHARED with the server
    #: (``EVENT_MUTE_DROP_TYPES``, ``session/runtime/types.py``) so the two
    #: halves cannot drift — a parked viewer whose owner still sent a frame
    #: would pay delivery for it, and one whose owner stopped sending a frame
    #: this set does NOT contain would lose state on reveal.
    #:
    #: MEMBERSHIP RULE, all three clauses required: the event carries a
    #: fragment of something in flight, the owner's ``live_events`` seed
    #: already accumulates it (so a reveal rebuilds the same viewport through
    #: ``restore_live_projection``), AND it is emitted UNTHROTTLED, once per
    #: token or chunk. The third clause is what makes the set finite, and it is
    #: why ``tool_call_compose`` is DELIBERATELY EXCLUDED despite satisfying
    #: the first two: it carries partial argument bytes of an in-flight call,
    #: but ``harness/loop.py`` already rate-limits it to one per
    #: ``COMPOSE_NOTICE_INTERVAL_S`` (0.2 s), so it is not volume traffic and
    #: dropping it would buy nothing while costing a compose preview on reveal.
    #: Do not "complete" this set by adding it.
    #:
    #: Also deliberately absent: ``message_start``/``message_end`` (row
    #: identity and the settled row the dedupe and card pairing key on), every
    #: turn/agent boundary, tool start/end, compaction, retry, model change,
    #: and every delivery notice -- those change state a parked source is still
    #: expected to have right.
    #:
    #: These four ARE the volume: at 12 streaming sessions they were ~229
    #: events/s of the traffic measured, against a handful per turn for
    #: everything above. ``reasoning_delta`` joined them under the exception
    #: the shared set documents.
    _PARKED_DROP_TYPES: frozenset[str] = EVENT_MUTE_DROP_TYPES

    # -- flush timer --------------------------------------------------------
    def _request_flush_timer(self) -> None:
        """Ask the app thread to start the flush timer (TUI-024)."""
        if self._flush_timer is None:
            self._post(StartFlushTimer())

    def start_flush_timer(self) -> None:
        """App-thread entry: actually start the 30 Hz interval."""
        if self._flush_timer is None:
            self._flush_timer = self._app.set_interval(FLUSH_INTERVAL_S, self._flush_buffers)

    def _flush_buffers(self) -> None:
        """One tick, both delta channels.

        The interval's callback rather than ``_flush_assistant``, so the
        reasoning stream is painted at the same 30 Hz without a second timer
        (and without the assistant flush having to know reasoning exists).
        """
        self._flush_assistant()
        self._flush_reasoning()

    def _stop_flush_timer(self) -> None:
        if self._flush_timer is not None:
            self._flush_timer.stop()
            self._flush_timer = None

    def _assistant_segments(
        self, *, streaming: bool, replies: list[dict[str, Any]] | None = None
    ) -> tuple[str, tuple[dict[str, Any], ...], tuple[InlineGridSegment, ...]]:
        """Prose text, lifted grids, and ordered prose/grid segments together.

        Non-grid lowering stays byte-identical to ``terminal_inline_ui`` /
        ``terminal_inline_ui_overlay`` so existing consumers of ``text`` never
        see changed trailing newlines when no image grid was lifted.
        """
        if type(self._assistant_source_version) is int and self._assistant_source_version == 1:
            segs = extract_terminal_image_grid_segments(
                self._assistant_buffer, streaming=streaming, replies=replies
            )
            grids = tuple(s[1] for s in segs if s[0] == "grid" and isinstance(s[1], dict))
            if grids:
                text = "\n\n".join(s[1] for s in segs if s[0] == "prose" and isinstance(s[1], str))
                return text, grids, tuple(segs)
            text = terminal_inline_ui(self._assistant_buffer, streaming=streaming)
            flat: tuple[InlineGridSegment, ...] = (("prose", text),) if text.strip() else ()
            return text, (), flat
        message_id, overlay = self._assistant_inline_ui
        segs = extract_image_grid_segments_overlay(
            self._assistant_buffer, message_id, overlay, replies=replies
        )
        grids = tuple(s[1] for s in segs if s[0] == "grid" and isinstance(s[1], dict))
        if not grids:
            text = segs[0][1] if segs and isinstance(segs[0][1], str) else ""
            flat = (("prose", text),) if text else ()
            return text, (), flat
        text = "\n\n".join(s[1] for s in segs if s[0] == "prose" and isinstance(s[1], str))
        return text, grids, tuple(segs)

    def _assistant_display_text(
        self, *, streaming: bool, replies: list[dict[str, Any]] | None = None
    ) -> str:
        return self._assistant_segments(streaming=streaming, replies=replies)[0]

    def _flush_assistant(
        self,
        *,
        final_text: str | None = None,
        grids: tuple[dict[str, Any], ...] | None = None,
        segments: tuple[InlineGridSegment, ...] | None = None,
    ) -> None:
        """Post the buffered assistant display. Grid-only updates also count."""
        if final_text is not None:
            text = final_text
            next_grids = () if grids is None else grids
            if segments is None:
                fallback_segs: list[InlineGridSegment] = [("prose", text)] if text else []
                fallback_segs.extend(("grid", g) for g in next_grids)
                next_segments: tuple[InlineGridSegment, ...] = tuple(fallback_segs)
            else:
                next_segments = segments
        else:
            text, next_grids, next_segments = self._assistant_segments(streaming=True)
            if grids is not None:
                next_grids = grids
            if segments is not None:
                next_segments = segments
        if (
            text == self._assistant_seen
            and next_grids == self._assistant_grids_seen
            and next_segments == self._assistant_segments_seen
        ):
            return
        self._assistant_seen = text
        self._assistant_grids_seen = next_grids
        self._assistant_segments_seen = next_segments
        self._post(AssistantDelta(text, grids=next_grids, segments=next_segments))

    def _flush_reasoning(self) -> None:
        """Post the buffered reasoning text, guarded by equality.

        The mirror of :meth:`_flush_assistant`, on the same tick. Kept separate
        rather than folded into it because the two have independent lifetimes: a
        model call can reason and never write prose (a tool-only turn), and the
        reasoning buffer must be flushed on paths that do not touch the
        assistant one (``message_start`` of the next call, ``message_end`` of
        this one).

        An OLDER runtime never sends ``reasoning_delta`` at all, so the buffer
        stays empty and this is a no-op -- the equality guard is what makes the
        added tick free for every frame that carries no reasoning.
        """
        if self._reasoning_buffer == self._reasoning_seen:
            return
        self._reasoning_seen = self._reasoning_buffer
        self._post(ReasoningDelta(self._reasoning_buffer))

    def _post(self, message: SessionEvent) -> None:
        # Unsubscribe cannot retract messages already in Textual's queue.
        # The consumer rejects this origin after committing another session.
        message.origin = self
        message.projection = self._restoring_projection
        self._app.post_message(message)
