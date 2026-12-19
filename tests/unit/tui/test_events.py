"""EventController tests — turn generations and orphaned tool-end buffering.

Drives the controller with a ``FakeSession`` implementing ``SessionProtocol``
and a stub app that records posted messages (no Textual run needed).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any
from unittest.mock import patch

import pytest

from local_operator.harness.types import (
    AgentEndEvent,
    AgentStartEvent,
    AgentToolUpdate,
    ImageContent,
    Message,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    MonitorDeltaEvent,
    NoticeEvent,
    ReasoningDeltaEvent,
    ToolCall,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    ToolResult,
    Usage,
)
from local_operator.model.registry import ModelInfo
from local_operator.session.naming import ConversationName
from local_operator.session.protocol import (
    CompactionOutcome,
    RuntimeLocality,
    SessionProtocol,
)
from local_operator.tui.costs import turn_cost
from local_operator.tui.events import (
    AssistantDelta,
    AssistantMessageEnd,
    AssistantMessageStart,
    EventController,
    MonitorDelta,
    NoticePosted,
    ReasoningDelta,
    StartFlushTimer,
    ToolEnded,
    ToolStarted,
    TurnEnded,
    TurnStarted,
)


class FakeTimer:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class FakeApp:
    """Records posted Textual messages; supplies a manual flush timer.

    When the controller posts ``StartFlushTimer`` the fake app thread does
    what the real one would: call ``controller.start_flush_timer()``.
    """

    def __init__(self) -> None:
        self.posted: list[Any] = []
        self.intervals: list[tuple[float, Any]] = []
        self.timers: list[FakeTimer] = []
        self.controller: EventController | None = None

    def post_message(self, message: Any) -> None:
        self.posted.append(message)
        if isinstance(message, StartFlushTimer) and self.controller is not None:
            self.controller.start_flush_timer()

    def set_interval(self, interval: float, callback: Any) -> FakeTimer:
        timer = FakeTimer()
        self.timers.append(timer)
        self.intervals.append((interval, callback))
        return timer

    def flush(self) -> None:
        """Fire the pending interval callback (simulated 30 fps tick)."""
        if self.intervals:
            _interval, callback = self.intervals.pop(0)
            callback()


class FakeSession:
    """Minimal SessionProtocol that can emit events synchronously."""

    # Runtime role (SessionProtocol). This fake stands in for an OWNER:
    # it carries no attached runtime, which is what the absent legacy
    # `is_remote` meant.
    owns_runtime = True
    outcome_is_synchronous = True
    runtime_locality: RuntimeLocality = "this-process"

    def __init__(self) -> None:
        self._handlers: list[Any] = []
        self.asides: list[list[Any]] = []
        self.adopted: list[list[Any]] = []

    @property
    def session_id(self) -> str:
        return "sess"

    @property
    def agent_id(self) -> str:
        return "agent"

    @property
    def is_streaming(self) -> bool:
        return False

    @property
    def model_label(self) -> str:
        return "test/model"

    @property
    def model(self) -> Any:
        return None

    @property
    def effective_model(self) -> Any:
        return None

    @property
    def effective_model_label(self) -> str:
        return "test/model"

    def set_model(
        self, model: Any, *, explicit: bool = False, effort_choice: object = None
    ) -> None:
        pass

    @property
    def goal(self) -> str:
        return getattr(self, "_goal", "")

    def set_goal(self, text: str) -> str:
        self._goal = (text or "").strip()
        return self._goal

    @property
    def variables(self) -> Any:
        store = getattr(self, "_variables", None)
        if store is None:
            from local_operator.variables import VariableStore

            store = self._variables = VariableStore(cwd="/tmp", env={})
        return store

    # -- operator -> subagent composer family (docs/SUBAGENT_COMPOSER.md §3) --
    # ``SessionProtocol`` declares these five on BOTH session kinds, so a double
    # without them no longer types as a session at all: every boot against it
    # becomes a pyright error, which is the drift the declaration exists to
    # catch. Mirror the owner (``Session._child_comms``) rather than invent an
    # ack: delegate to ``_subagent_comms`` when a test installed one, otherwise
    # refuse with ``unknown_job`` exactly as a session that never delegated does.

    def _child_comms(self) -> Any:
        from local_operator.session.errors import ChildInputRefused

        comms = getattr(self, "_subagent_comms", None)
        if comms is None or not callable(getattr(comms, "operator_input", None)):
            raise ChildInputRefused("unknown_job", job_id="")
        return comms

    async def child_input(
        self,
        job_id: str,
        message: Any,
        *,
        delivery: str | None = None,
        resume: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_input(
            job_id, message, delivery=delivery, resume=resume, model=model
        )

    async def child_set_model(
        self,
        job_id: str,
        *,
        provider: str | None = None,
        model_id: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        return await self._child_comms().operator_set_model(
            job_id, provider=provider, model_id=model_id, effort=effort
        )

    async def child_recall(self, job_id: str, command_id: str) -> bool:
        return bool(self._child_comms().recall_steer(job_id, command_id))

    async def child_pause(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        return await self._child_comms().operator_pause(job_id, reason=reason)

    async def child_status(self, job_id: str) -> dict[str, Any]:
        return self._child_comms().child_status(job_id)

    async def variables_op(
        self, action: str, key: str = "", value: str = "", value_type: str = ""
    ) -> dict[str, Any]:
        """The REAL verb table against this fake's (empty) kernel registry.

        ``SessionProtocol`` declares code memory for every session shape and the
        desktop route reaches it BY NAME through the bridge's facade, so a double
        without it does not type as a session at all — the drift the declaration
        exists to catch rather than a test-only nuisance.

        The fake owns no interpreter, so the table answers exactly what a real
        session whose runtime has never run a cell answers: observed/absent for a
        read, ``no_kernel`` for a write. Delegating rather than hand-writing that
        envelope keeps ONE copy of the frozen shape in the tree, so the double
        cannot certify a branch the real session does not have.
        """
        from local_operator.session.variable_ops import run_variable_verb

        return await run_variable_verb(
            f"fake-{id(self):x}",
            action,
            key,
            value,
            value_type,
            redact=getattr(getattr(self, "variables", None), "redact", None),
        )

    async def credential_op(self, action: str, key: str = "", value: str = "") -> dict[str, Any]:
        """The REAL verb table against this fake's store, not a stub of it.

        ``SessionProtocol`` declares this verb for every session shape, and
        the TUI's submit seam probes it BY NAME — a double lacking it
        silently degrades every credential gesture driven through it to
        "this session cannot hold credentials", and a fake that swallows the
        verb is how #891 passed four review streams on an unreachable path.
        The canonical delegation rationale lives on
        ``test_app_pilot.FakeSession.credential_op``.
        """
        from local_operator.session.credential_ops import run_credential_verb

        return await run_credential_verb(
            self.variables, getattr(self, "journal_credential_change", None), action, key, value
        )

    async def prompt(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        pass

    async def seed_history(self, messages: list[Any]) -> None:
        pass

    def history(self) -> list[Any]:
        return getattr(self, "_history", [])

    def steer(self, text: str, images: Sequence[ImageContent] | None = None) -> None:
        pass

    def queued_steering(self) -> list[Any]:
        return []

    def steer_message(self, message: Any) -> None:
        pass

    def recall_steering(self, message: Any) -> bool:
        return False

    def set_approval_handler(self, handler: object | None) -> None:
        # The TUI installs its own approval gate on boot (the stdin gate
        # deadlocks under a full-screen app); fakes only need to accept it.
        self.approval_handler = handler

    def set_ask_handler(self, handler: object | None) -> None:
        # The TUI installs the `ask` tool's picker surface on boot, and that
        # install is what makes the tool exist; fakes only need to accept it.
        self.ask_handler = handler

    def abort(self, reason: str = "interrupted") -> None:
        pass

    def cancel_subagents(self, reason: str = "interrupted") -> int:
        """No subagents in this fake; the protocol requires the method."""
        return 0

    def running_subagents(self) -> int:
        """No subagents in this fake; the protocol requires the method."""
        return 0

    def subscribe(self, handler: Any) -> Any:
        self._handlers.append(handler)

        def unsubscribe() -> None:
            self._handlers.remove(handler)

        return unsubscribe

    @property
    def conversation_name(self) -> str:
        return self.conversation_name_state.text

    @property
    def conversation_name_state(self) -> ConversationName:
        # The real holder, created on first read: `user_set` precedence (a
        # human rename outranks every generated title, forever) is behaviour
        # the TUI reads before it spends a re-title call, so a fake that
        # reimplemented it as a bare string would hide a regression in it.
        state = getattr(self, "_name_state", None)
        if state is None:
            state = self._name_state = ConversationName()
        return state

    def set_conversation_name(self, text: str, *, user_set: bool = True) -> str:
        return self.conversation_name_state.set(text, user_set=user_set)

    async def complete_once(self, system: str, prompt: str) -> str:
        return ""

    async def complete_aside(
        self,
        turns: list[Any],
        *,
        aside_instruction: bool = True,
        on_delta: Callable[[str], None] | None = None,
        on_usage: Callable[[Any], None] | None = None,
    ) -> str:
        # Signature matched to ``SessionProtocol.complete_aside`` keyword for
        # keyword, including ``on_usage``: a fake that drifts from the protocol
        # is how a suite stops testing the thing it names.
        #
        # Recorded, not answered. The aside's no-trace contract is proven
        # against the real ``Session`` in tests/unit/session/test_aside.py;
        # here the only thing that must hold is that the app can call it.
        self.asides.append(list(turns))
        return ""

    async def adopt_aside(self, messages: list[Any]) -> None:
        self.adopted.append(list(messages))

    async def compact_now(self) -> CompactionOutcome:
        # No history to compact: this fake never carries a conversation, which
        # is the state a real session answers with the same refusal.
        return CompactionOutcome(
            ran=False, reason="nothing_to_compact", detail="nothing to compact"
        )

    async def dispose(self) -> None:
        pass

    def emit(self, event: Any) -> None:
        for handler in list(self._handlers):
            handler(event)


def _controller() -> tuple[EventController, FakeSession, FakeApp]:
    session = FakeSession()
    app = FakeApp()
    controller = EventController(session, app)
    app.controller = controller
    controller.subscribe()
    return controller, session, app


def test_fake_session_satisfies_protocol() -> None:
    assert isinstance(FakeSession(), SessionProtocol)


def test_agent_start_bumps_generation() -> None:
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    assert controller.generation == 1
    session.emit(AgentEndEvent())
    assert [type(m) for m in app.posted] == [TurnStarted, TurnEnded]


def test_superseded_agent_end_is_ignored() -> None:
    """TUI-025: a stamped agent_end for an OLDER generation is dropped.

    Driven entirely through the controller's real event path: two stamped
    starts (the second supersedes the first), then the stale stamped end —
    no self-manufactured shortcuts, only ``session.emit``.
    """
    controller, session, app = _controller()
    # Turn 1 starts (stamped)…
    session.emit(AgentStartEvent(generation=1))
    assert controller.generation == 1
    # …but before its end arrives, turn 2 has already started.
    session.emit(AgentStartEvent(generation=2))
    assert controller.generation == 2
    # Now the stale turn-1 end arrives (dispatch crossed an async hop).
    session.emit(AgentEndEvent(generation=1))
    # It must be ignored: no TurnEnded for the live turn.
    assert [type(m) for m in app.posted] == [TurnStarted, TurnStarted]
    # The live turn still ends normally.
    session.emit(AgentEndEvent(generation=2))
    assert [type(m) for m in app.posted][-1] is TurnEnded


def test_unstamped_agent_end_falls_back_to_turn_counter() -> None:
    """Older producers (generation absent/0) use the monotonic counter."""
    controller, session, app = _controller()
    session.emit(AgentStartEvent(generation=0))
    session.emit(AgentStartEvent(generation=0))
    assert controller.generation == 2  # counter, not stamp
    # An unstamped end always belongs to the current turn.
    session.emit(AgentEndEvent(generation=0))
    assert isinstance(app.posted[-1], TurnEnded)


def test_unstamped_agent_end_tears_down() -> None:
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(AgentEndEvent())
    assert isinstance(app.posted[-1], TurnEnded)


def test_agent_end_preserves_mixed_receipt_and_estimate_calls() -> None:
    """One provider receipt must not suppress another call's table estimate."""
    _controller_instance, session, app = _controller()
    messages: list[Any] = [
        Message.assistant(
            usage=Usage(
                input_tokens=1_000_000,
                usd_cost=0.001,
                provider="openrouter",
                model_id="routed",
            )
        ),
        Message.assistant(usage=Usage(input_tokens=1_000_000, provider="test", model_id="model")),
    ]
    session.emit(AgentEndEvent(messages=messages))

    ended = app.posted[-1]
    assert isinstance(ended, TurnEnded)
    assert ended.usage.usd_cost is None
    assert len(ended.usage.cost_components) == 2
    priced = ModelInfo(id="model", name="model", description="", input_price=20.0)
    # The paint-safe resolver is the one turn_cost consults now; patching the
    # full resolver alone would leave this pricing the real registry row.
    with patch(
        "local_operator.model.configure.resolve_model_info_paint", return_value=(priced, True)
    ):
        assert turn_cost(session.model_label, ended.usage) == pytest.approx(20.001)


def test_agent_end_folds_the_wire_tail_aggregate_into_the_band() -> None:
    """A remote viewer must not undercount a turn the socket bound shortened.

    ``bound_agent_end_for_wire`` keeps the newest messages when a deep turn
    would cross the socket line and folds the dropped rows' receipts into
    ``usage_aggregate``. The band sums ``event.messages``, so without this
    merge a 3,000-message turn would report the spend of its last 24 rows.
    """
    _controller_instance, session, app = _controller()
    retained = Message.assistant(
        usage=Usage(
            input_tokens=100,
            output_tokens=5,
            context_tokens=200_000,
            provider="test",
            model_id="m",
        )
    )
    aggregate = {
        "input_tokens": 1_800,
        "output_tokens": 90,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "context_tokens": 50_000,
        "cost_components": [
            Usage(input_tokens=1_800, output_tokens=90, provider="test", model_id="m").model_dump(
                mode="json"
            )
        ],
    }
    # Through ``model_validate`` like the wire does: ``usage_aggregate`` is an
    # EXTRA on ``AgentEndEvent`` (the additive-key contract), not a declared
    # field, so a direct keyword would be a type error against the model.
    session.emit(
        AgentEndEvent.model_validate(
            {"type": "agent_end", "messages": [retained], "usage_aggregate": aggregate}
        )
    )

    ended = app.posted[-1]
    assert isinstance(ended, TurnEnded)
    assert ended.usage.input_tokens == 1_900
    assert ended.usage.output_tokens == 95
    # The NEWEST retained reading wins: the aggregate is the older suffix.
    assert ended.usage.context_tokens == 200_000
    assert len(ended.usage.cost_components) == 2

    # ...and when the retained tail carries no receipt at all, the aggregate is
    # the only thing left that can settle the turn.
    session.emit(AgentStartEvent())
    session.emit(
        AgentEndEvent.model_validate(
            {"type": "agent_end", "messages": [], "usage_aggregate": aggregate}
        )
    )
    ended = app.posted[-1]
    assert isinstance(ended, TurnEnded)
    assert ended.usage.input_tokens == 1_800
    assert ended.usage.context_tokens == 50_000


def test_orphaned_tool_end_buffered_until_start() -> None:
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    result = ToolResult(tool_call_id="t1", tool_name="bash")
    # End arrives BEFORE its start: must be buffered, not crash, not posted.
    session.emit(ToolExecutionEndEvent(tool_call_id="t1", tool_name="bash", result=result))
    assert "t1" in controller.pending_tool_ends
    assert not any(isinstance(m, ToolEnded) for m in app.posted)
    # The start then arrives: card posted AND buffered end attached.
    session.emit(ToolExecutionStartEvent(tool_call_id="t1", tool_name="bash"))
    kinds = [type(m) for m in app.posted]
    assert ToolStarted in kinds and ToolEnded in kinds
    assert kinds.index(ToolStarted) < kinds.index(ToolEnded)
    assert "t1" not in controller.pending_tool_ends


def test_orphaned_buffer_dropped_on_agent_end() -> None:
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    result = ToolResult(tool_call_id="t2", tool_name="read")
    session.emit(ToolExecutionEndEvent(tool_call_id="t2", tool_name="read", result=result))
    assert "t2" in controller.pending_tool_ends
    session.emit(AgentEndEvent())
    assert controller.pending_tool_ends == {}


def test_paired_tool_end_posts_immediately() -> None:
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(ToolExecutionStartEvent(tool_call_id="t3", tool_name="grep"))
    result = ToolResult(tool_call_id="t3", tool_name="grep")
    session.emit(ToolExecutionEndEvent(tool_call_id="t3", tool_name="grep", result=result))
    assert [type(m) for m in app.posted] == [TurnStarted, ToolStarted, ToolEnded]


def test_message_update_coalesces_and_guards_equality() -> None:
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageStartEvent(message=Message.assistant("")))
    session.emit(MessageUpdateEvent(message=Message.assistant("He"), delta="He"))
    session.emit(MessageUpdateEvent(message=Message.assistant("Hello"), delta="llo"))
    # Nothing flushed yet — the 30 Hz timer owns the flush.
    assert not any(isinstance(m, AssistantDelta) for m in app.posted)
    controller._flush_assistant()
    deltas = [m for m in app.posted if isinstance(m, AssistantDelta)]
    assert len(deltas) == 1
    assert deltas[0].text == "Hello"
    # Identical flush is a no-op (equality guard).
    controller._flush_assistant()
    assert len([m for m in app.posted if isinstance(m, AssistantDelta)]) == 1


def test_message_update_posts_start_flush_timer() -> None:
    """TUI-024: the timer starts via a posted message, app-thread only."""
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageUpdateEvent(message=Message.assistant("x"), delta="x"))
    # The app thread handled StartFlushTimer and actually started a timer.
    assert any(isinstance(m, StartFlushTimer) for m in app.posted)
    assert len(app.timers) == 1
    assert not app.timers[0].stopped


def test_reasoning_delta_coalesces_on_the_same_tick_as_the_text() -> None:
    """The reasoning channel flushes with the text, at 30 Hz, never per token.

    A reasoning model emits one fragment per token; posting a session event per
    fragment would put thousands of Textual messages through the queue during one
    think. The flush is bounded by the same interval the text uses, and the
    equality guard makes a tick with no new fragment free.
    """
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageStartEvent(message=Message.assistant("")))
    for fragment in ("weigh", "ing"):
        session.emit(ReasoningDeltaEvent(message_id="m1", delta=fragment))
    # Nothing flushed yet - the 30 Hz timer owns the flush.
    assert not any(isinstance(m, ReasoningDelta) for m in app.posted)
    controller._flush_reasoning()
    deltas = [m for m in app.posted if isinstance(m, ReasoningDelta)]
    assert len(deltas) == 1
    assert deltas[0].text == "weighing"
    controller._flush_reasoning()
    assert len([m for m in app.posted if isinstance(m, ReasoningDelta)]) == 1


def test_reasoning_end_closes_the_phase_before_the_answer_settles() -> None:
    """The app must be told the thinking is over BEFORE the message settles.

    Ordering is the whole assertion: the app retires the reasoning block on both
    edges, and the message_end handler is the one that freezes the ANSWER. A
    reasoning phase still live when the answer settles would leave the block
    accepting fragments into the next model call's transcript row.
    """
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageStartEvent(message=Message.assistant("")))
    session.emit(ReasoningDeltaEvent(message_id="m1", delta="weighing"))
    session.emit(MessageUpdateEvent(message=Message.assistant("x"), delta="x"))
    session.emit(MessageEndEvent(message=Message.assistant("x")))

    kinds = [type(m).__name__ for m in app.posted]
    assert kinds.index("ReasoningEnd") < kinds.index("AssistantMessageEnd")
    # And the buffered tail reached the app rather than being dropped.
    assert [m.text for m in app.posted if isinstance(m, ReasoningDelta)][-1] == "weighing"


def test_a_new_model_call_ends_the_previous_reasoning_phase() -> None:
    """A tool-loop turn reasons once per call: each phase is announced and closed.

    Without the ``message_start`` edge the second call's fragments would land in
    the first call's block, and the app - which keys a block per phase - would
    paint one long thought spanning two model calls.
    """
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageStartEvent(message=Message.assistant("")))
    session.emit(ReasoningDeltaEvent(message_id="m1", delta="first"))
    session.emit(MessageStartEvent(message=Message.assistant("")))
    session.emit(ReasoningDeltaEvent(message_id="m2", delta="second"))
    controller._flush_reasoning()

    texts = [m.text for m in app.posted if isinstance(m, ReasoningDelta)]
    # The second phase carries ONLY its own fragment: the buffer was reset at
    # the new message start, so nothing from the first call is repainted.
    assert texts == ["first", "second"]
    assert [type(m).__name__ for m in app.posted].count("ReasoningEnd") >= 1


def test_message_end_stops_flush_timer() -> None:
    """TUI-006: message_end stops the timer after its final flush."""
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageStartEvent(message=Message.assistant("")))
    session.emit(MessageUpdateEvent(message=Message.assistant("x"), delta="x"))
    assert app.timers and not app.timers[0].stopped
    session.emit(MessageEndEvent(message=Message.assistant("x")))
    assert app.timers[0].stopped
    # The final flush delivered the buffered text before stopping.
    deltas = [m for m in app.posted if isinstance(m, AssistantDelta)]
    assert deltas[-1].text == "x"


def test_message_end_adopts_authoritative_text() -> None:
    """TUI-020: the block adopts event.message.text, not the local buffer."""
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageStartEvent(message=Message.assistant("")))
    session.emit(MessageUpdateEvent(message=Message.assistant("partial"), delta="partial"))
    # The authoritative message carries MORE than the buffered deltas.
    session.emit(MessageEndEvent(message=Message.assistant("partial and complete")))
    ends = [m for m in app.posted if isinstance(m, AssistantMessageEnd)]
    assert ends[-1].text == "partial and complete"


def test_message_end_carries_the_narration_signal() -> None:
    """The two fields that distinguish mid-turn narration from the answer.

    The harness sets ``tool_calls`` and ``stop_reason`` on the message
    immediately before it yields the end event, and this controller used to
    DISCARD both — so the app saw every finalized message as identical prose
    and could not honour ``display.narration``. Asserted here rather than only
    through the app, because the app's own tests post the event directly and
    would stay green with the controller reading nothing at all.
    """
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageStartEvent(message=Message.assistant("")))
    session.emit(
        MessageEndEvent(
            message=Message.assistant(
                "looking into it",
                tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": "ls"})],
                stop_reason="toolUse",
            )
        )
    )
    ends = [m for m in app.posted if isinstance(m, AssistantMessageEnd)]
    assert ends[-1].has_tool_calls is True
    assert ends[-1].stop_reason == "toolUse"


def test_message_end_reports_a_final_answer_as_final() -> None:
    """The other arm: no calls and a terminal reason must not read as narration.

    Without this, a controller that hardcoded ``has_tool_calls=True`` would
    pass the test above and silently sweep every answer the user asked for.
    """
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageStartEvent(message=Message.assistant("")))
    session.emit(MessageEndEvent(message=Message.assistant("here it is", stop_reason="stop")))
    ends = [m for m in app.posted if isinstance(m, AssistantMessageEnd)]
    assert ends[-1].has_tool_calls is False
    assert ends[-1].stop_reason == "stop"


def test_agent_end_final_flush_delivers_buffered_tail() -> None:
    """TUI-005: agent_end runs a final flush BEFORE stopping the timer."""
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageStartEvent(message=Message.assistant("")))
    session.emit(MessageUpdateEvent(message=Message.assistant("tail"), delta="tail"))
    session.emit(AgentEndEvent())
    # The buffered tail reached the app even without a timer tick.
    deltas = [m for m in app.posted if isinstance(m, AssistantDelta)]
    assert deltas[-1].text == "tail"
    assert app.timers[0].stopped


def test_dispose_stops_flush_timer() -> None:
    """Timer lifecycle: dispose stops any running flush timer."""
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    session.emit(MessageUpdateEvent(message=Message.assistant("x"), delta="x"))
    assert app.timers and not app.timers[0].stopped
    controller.dispose()
    assert app.timers[0].stopped


def test_agent_end_preserves_provider_reported_dollars_across_messages() -> None:
    """A tool-using turn retains each receipt without creating a partial total."""
    from local_operator.harness.types import Usage

    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    first = Message.assistant("")
    first.usage = Usage(input_tokens=10, output_tokens=0, usd_cost=0.001)
    second = Message.assistant("")
    second.usage = Usage(input_tokens=20, output_tokens=0, usd_cost=0.002)
    session.emit(AgentEndEvent(messages=[first, second]))
    ended = [m for m in app.posted if isinstance(m, TurnEnded)]
    assert ended and ended[-1].usage.usd_cost is None
    assert [component.usd_cost for component in ended[-1].usage.cost_components] == [
        0.001,
        0.002,
    ]


def test_agent_end_non_finite_reported_dollar_stays_component_scoped() -> None:
    """Malformed receipt data cannot poison a synthesized aggregate receipt."""

    from local_operator.harness.types import Usage

    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    good = Message.assistant("")
    good.usage = Usage(input_tokens=10, output_tokens=0, usd_cost=0.002)
    poison = Message.assistant("")
    poison.usage = Usage(input_tokens=20, output_tokens=0, usd_cost=float("inf"))
    session.emit(AgentEndEvent(messages=[good, poison]))
    ended = [m for m in app.posted if isinstance(m, TurnEnded)]
    assert ended
    assert ended[-1].usage.usd_cost is None
    assert [component.usd_cost for component in ended[-1].usage.cost_components] == [
        0.002,
        float("inf"),
    ]


def test_agent_end_reported_dollar_is_none_when_no_message_carried_one() -> None:
    """A turn whose calls carried only token counts must keep ``usd_cost`` as
    ``None`` ("provider did not report"), so the app falls back to the estimate."""
    from local_operator.harness.types import Usage

    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    message = Message.assistant("")
    message.usage = Usage(input_tokens=10, output_tokens=0)
    session.emit(AgentEndEvent(messages=[message]))
    ended = [m for m in app.posted if isinstance(m, TurnEnded)]
    assert ended and ended[-1].usage.usd_cost is None
    assert ended[-1].usage.input_tokens == 10


def test_notice_forwarded() -> None:
    controller, session, app = _controller()
    session.emit(NoticeEvent(text="heads up", kind="warning"))
    notices = [m for m in app.posted if isinstance(m, NoticePosted)]
    assert notices[0].text == "heads up"
    assert notices[0].kind == "warning"


def test_monitor_delta_forwarded() -> None:
    """A material monitor delta paints a receipt the way a wake delivery
    does (design §12): the full text rides the message so the front end can
    expand it, and the identity fields ride along for the collapsed line."""
    controller, session, app = _controller()
    session.emit(
        MonitorDeltaEvent(
            text="(monitor) 'watch' m1: 2 changes at 09:00 — check 12.",
            monitor_id="m1",
            name="watch",
            changes=2,
            skipped=1,
        )
    )
    posted = [message for message in app.posted if isinstance(message, MonitorDelta)]
    assert len(posted) == 1
    assert posted[0].monitor_id == "m1"
    assert posted[0].changes == 2 and posted[0].skipped == 1
    assert "(monitor)" in posted[0].text


def test_dispose_unsubscribes() -> None:
    controller, session, app = _controller()
    controller.dispose()
    session.emit(AgentStartEvent())
    assert app.posted == []


@pytest.mark.asyncio
async def test_controller_async_handler_compat() -> None:
    """Sessions may deliver events from async contexts; sync handlers stay safe."""
    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    assert controller.generation == 1


# -- parked sources: delta-grade traffic is declined, state is not ----------
#
# Guards the N-way fan-in fix. Opening the sidebar prewarms every live session
# it can see and holds a REAL subscription to each, so without a mute every
# streaming delta of every other conversation is decoded, dispatched, posted as
# a Textual message and dequeued by the app -- which discards it. Measured at 12
# streaming sessions: ~229 discarded events/s, +9 points of a core.
#
# What these guard is the removal of PROVABLY DISCARDED work, NOT keystroke
# latency: the open/closed typing gap is real but survives this change (ABBA:
# 153.8 ms with / 143.1 ms without / 121.1 ms closed), and a ceiling arm
# dropping the same events at the owner did not close it either. See
# `EventController.set_parked` for the full disproof before attributing any
# latency result to this path.
#
# Each of these fails on the pre-fix tree: without `set_parked` the controller
# posts for every event regardless of whether anyone is looking.


def test_parked_source_drops_delta_grade_events() -> None:
    """The volume traffic -- one event per token -- must not reach the app."""
    controller, session, app = _controller()
    controller.set_parked(True)
    session.emit(AgentStartEvent())
    app.posted.clear()

    message = Message.assistant("partial")
    message.id = "m1"
    for _ in range(50):
        session.emit(MessageUpdateEvent(message=message, delta="tok"))
    session.emit(
        ToolExecutionUpdateEvent(
            tool_call_id="call-1",
            tool_name="read",
            partial_result=AgentToolUpdate(),
        )
    )

    assert app.posted == []


def test_parked_source_still_reports_turn_boundaries() -> None:
    """A turn that STARTS or ENDS while parked is still an observable fact.

    `_reduce_hidden_session_event` maintains `source.turn` from these, and the
    sidebar row, the abandon path and the commit-time gate all read it. Muting
    them would leave a parked session showing the wrong live state.
    """
    controller, session, app = _controller()
    controller.set_parked(True)

    session.emit(AgentStartEvent(generation=7))
    session.emit(AgentEndEvent(generation=7))

    assert [type(m) for m in app.posted] == [TurnStarted, TurnEnded]
    assert controller.generation == 7


def test_parked_source_keeps_tool_and_message_boundaries() -> None:
    """Row identity and card pairing survive the mute.

    A dropped tool START would leave its END unmatched and the revealed view
    would paint a call that SUCCEEDED as interrupted -- so only the per-chunk
    `tool_execution_update` is in the drop set, never the boundaries.
    """
    controller, session, app = _controller()
    controller.set_parked(True)
    session.emit(AgentStartEvent())
    app.posted.clear()

    session.emit(ToolExecutionStartEvent(tool_call_id="call-1", tool_name="read"))
    session.emit(
        ToolExecutionEndEvent(
            tool_call_id="call-1",
            tool_name="read",
            result=ToolResult(tool_call_id="call-1", tool_name="read"),
        )
    )
    message = Message.assistant("final")
    message.id = "m2"
    session.emit(MessageStartEvent(message=message))
    session.emit(MessageEndEvent(message=message))
    session.emit(NoticeEvent(text="owner said something", kind="info"))

    kinds = [type(m) for m in app.posted]
    assert ToolStarted in kinds
    assert ToolEnded in kinds
    # `message_start` is ROW IDENTITY. Adding it to `_PARKED_DROP_TYPES` was a
    # mutation that survived every suite (review round 2, MINOR): membership
    # was asserted only positively, so the set could silently grow to include
    # the one boundary the docstring names as un-droppable. A parked source
    # that loses its starts has no row to key the dedupe and card pairing on,
    # and QA's residual histogram on the real seam is 100% `message_start` --
    # i.e. this is exactly the traffic the mute is supposed to let through.
    assert AssistantMessageStart in kinds
    assert AssistantMessageEnd in kinds
    assert NoticePosted in kinds


def test_unparking_restores_delta_delivery() -> None:
    """Committing a parked source makes it current: its tokens paint again."""
    controller, session, app = _controller()
    controller.set_parked(True)
    session.emit(AgentStartEvent())
    controller.set_parked(False)
    app.posted.clear()

    message = Message.assistant("live")
    message.id = "m3"
    session.emit(MessageUpdateEvent(message=message, delta="tok"))
    app.flush()

    assert any(isinstance(m, AssistantDelta) for m in app.posted)


def test_restoring_projection_is_never_muted() -> None:
    """The reveal replays the owner's live seed through this same entry point.

    `restore_live_projection` runs BEFORE the app clears the parked flag in
    some orderings, so the restore path must bypass the mute or a revealed
    conversation loses the in-flight answer it is supposed to show.
    """
    controller, session, app = _controller()
    controller.set_parked(True)
    message = Message.assistant("seeded")
    message.id = "m4"

    class _State:
        streaming = True
        generation = 3
        live_events = [MessageUpdateEvent(message=message, delta="seeded").model_dump(mode="json")]

    controller.restore_live_projection(_State(), set(), set())

    assert any(isinstance(m, AssistantDelta) for m in app.posted)


def test_a_turn_aggregate_leaves_at_ms_to_its_components() -> None:
    """The folded total has no moment of its own and must not invent one.

    A turn can straddle an 04:00/06:00 boundary, so stamping the aggregate would
    pick ONE window for calls that ran in two. The per-call stamps live on the
    components, which is what the pricing path reads — and ``usd_cost`` is ``None``
    on the aggregate for exactly the same reason (the components own provenance).
    """
    from local_operator.harness.types import Usage

    controller, session, app = _controller()
    session.emit(AgentStartEvent())
    first = Message.assistant("")
    first.usage = Usage(input_tokens=10, output_tokens=0, at_ms=1_700_000_000_000)
    second = Message.assistant("")
    second.usage = Usage(input_tokens=20, output_tokens=0, at_ms=1_700_000_060_000)
    session.emit(AgentEndEvent(messages=[first, second]))

    ended = [m for m in app.posted if isinstance(m, TurnEnded)]
    assert ended
    assert ended[-1].usage.at_ms is None
    assert [component.at_ms for component in ended[-1].usage.cost_components] == [
        1_700_000_000_000,
        1_700_000_060_000,
    ]


@pytest.mark.parametrize("with_sibling", [False, True])
def test_restore_live_projection_keeps_provider_login_out_of_tui_and_preserves_wire_seed(
    with_sibling: bool,
) -> None:
    """Local TUI reconnect strips provider-login placements; wire viewers stay negotiated."""
    import json

    from local_operator.session.frontend_state import (
        FrontendSessionState,
        FrontendStateStore,
        sync_wire_payload,
    )

    guidance = "Open Settings \u2192 Integrations to log in."
    provider_fence = (
        '```lop-ui\n{"type":"provider-login","target":{"kind":"mcp_plugin","id":"notion"}}\n```'
    )
    bar_fence = '```lop-ui\n{"type":"bar","title":"Checks","data":[["A",1]]}\n```'
    source = (
        f"Notion needs sign-in.\n\n{provider_fence}\nAfter.\n\n{bar_fence}\nDone.\n"
        if with_sibling
        else f"Notion needs sign-in.\n\n{provider_fence}\nDone.\n"
    )

    store = FrontendStateStore(
        FrontendSessionState(session_id="s-prov", epoch="e-prov", streaming=True, generation=2)
    )
    message = Message.assistant()
    message._inline_ui_source_version = 1
    store._fold_live_event(MessageStartEvent(message=message))
    store._fold_live_event(MessageUpdateEvent(message=message, delta=source))

    # Local state._live_inline_ui stays base-only (no provider-login, no null tombstone).
    state = store.state
    if with_sibling:
        assert state._live_inline_ui is not None
        local_widgets = state._live_inline_ui["messages"][message.id]["widgets"]
        assert [widget["payload"]["type"] for widget in local_widgets] == ["bar"]
    else:
        assert state._live_inline_ui is None

    # Local TUI reconnect renders fallback guidance exactly once and stores no provider-login card.
    controller, _session, app = _controller()
    controller.restore_live_projection(state, set(), set())
    overlay_msg_id, overlay = controller._assistant_inline_ui
    assert overlay_msg_id == message.id
    assert "provider-login" not in json.dumps(overlay)
    if with_sibling:
        assert isinstance(overlay, dict)
        assert [
            widget["payload"]["type"] for widget in overlay["messages"][message.id]["widgets"]
        ] == ["bar"]
    else:
        assert overlay is None

    deltas = [m for m in app.posted if isinstance(m, AssistantDelta)]
    assert deltas
    rendered = deltas[-1].text
    assert rendered.count(guidance) == 1
    if with_sibling:
        assert "Checks" in rendered

    # Wire sync_wire_payload keeps per-viewer capability separation without null tombstones.
    sync = store.subscribe(lambda _: None).sync

    capable_payload = sync_wire_payload(sync, inline_ui_capable=True, inline_ui_provider_login=True)
    capable_update = capable_payload["snapshot"]["live_events"][-1]
    capable_widgets = capable_update["inline_ui"]["messages"][message.id]["widgets"]
    expected_capable = ["provider-login", "bar"] if with_sibling else ["provider-login"]
    assert [widget["payload"]["type"] for widget in capable_widgets] == expected_capable

    base_payload = sync_wire_payload(sync, inline_ui_capable=True, inline_ui_provider_login=False)
    base_update = base_payload["snapshot"]["live_events"][-1]
    assert "provider-login" not in json.dumps(base_update)
    if with_sibling:
        base_messages = base_update["inline_ui"]["messages"]
        assert all(row is not None for row in base_messages.values())
        assert [widget["payload"]["type"] for widget in base_messages[message.id]["widgets"]] == [
            "bar"
        ]
    else:
        assert "inline_ui" not in base_update

    legacy_payload = sync_wire_payload(sync, inline_ui_capable=False)
    assert "inline_ui" not in legacy_payload["snapshot"]["live_events"][-1]


def test_restore_live_projection_filters_synthetic_provider_login_overlays() -> None:
    """Defense in depth: even a synthetic state injecting provider-login cannot leak into TUI."""
    import json

    guidance = "Open Settings \u2192 Integrations to log in."
    prose = f"Before.\n\n{guidance}\n"
    provider_placement = {
        "offset": len("Before.\n\n"),
        "payload": {"type": "provider-login", "target": {"kind": "mcp_plugin", "id": "notion"}},
    }
    message = Message.assistant(prose)
    message.id = "m-synth"
    live_event = MessageUpdateEvent(message=message, delta=prose).model_dump(mode="json")
    provider_envelope = {
        "version": 1,
        "messages": {
            message.id: {"version": 1, "text": prose, "widgets": [provider_placement]},
        },
    }

    # Case 1: injected via private _live_inline_ui on a synthetic state.
    class _PrivateOverlayState:
        streaming = True
        generation = 4
        live_events = [live_event]
        _live_inline_ui = provider_envelope

    controller, _session, app = _controller()
    controller.restore_live_projection(_PrivateOverlayState(), set(), set())
    assert controller._assistant_inline_ui == (message.id, None)
    deltas = [m for m in app.posted if isinstance(m, AssistantDelta)]
    assert deltas and deltas[-1].text.count(guidance) == 1

    # Case 2: injected directly inside live_events[0]["inline_ui"] with no _live_inline_ui.
    class _InlineEventState:
        streaming = True
        generation = 5
        live_events = [{**live_event, "inline_ui": provider_envelope}]

    controller2, _session2, app2 = _controller()
    controller2.restore_live_projection(_InlineEventState(), set(), set())
    assert "provider-login" not in json.dumps(controller2._assistant_inline_ui[1])
    assert controller2._assistant_inline_ui == (message.id, None)
    deltas2 = [m for m in app2.posted if isinstance(m, AssistantDelta)]
    assert deltas2 and deltas2[-1].text.count(guidance) == 1
