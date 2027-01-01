"""Session facade tests: turn flow, events, steering, abort, wake wiring,
compaction hook, dispose."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import sys
import textwrap
import time
import types
import warnings
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from local_operator.compaction.api import CompactionSettings
from local_operator.harness.jobs import JOB_RESULT_MESSAGE_TYPE, AsyncJob
from local_operator.harness.message_types import (
    HUB_MESSAGE_TYPE,
    SESSION_CREDENTIAL_MESSAGE_TYPE,
    SESSION_CREDENTIAL_REDACTION_MESSAGE_TYPE,
    SESSION_INCIDENT_MESSAGE_TYPE,
    SESSION_MCP_RECOVERY_MESSAGE_TYPE,
    SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
    SESSION_MODEL_SWITCH_MESSAGE_TYPE,
    TODO_REMINDER_MESSAGE_TYPE,
)
from local_operator.harness.types import (
    AbortSignal,
    AgentEndEvent,
    AgentEvent,
    AgentMessage,
    AgentStartEvent,
    AgentTool,
    ChatRequest,
    CompactionEndEvent,
    CompactionStartEvent,
    CustomMessage,
    ImageContent,
    Message,
    MessageStartEvent,
    ModelSpec,
    NoticeEvent,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolCall,
    ToolResult,
    Usage,
)
from local_operator.harness.wake import WAKE_PROMPT_MESSAGE_TYPE
from local_operator.providers.failover import ProviderError
from local_operator.session.attachments import AttachmentStore
from local_operator.session.inline_ui import INSTRUCTIONS
from local_operator.session.session import (
    _PRE_ABORT_DROP_NOTICE_AT,
    BUSY_QUEUE_ESCALATE_AFTER_S,
    IMAGE_DROPPED_NOTICE,
    IMAGE_MISSING_MEDIA_NOTICE,
    IMAGE_OMITTED_TEXT_ONLY_NOTICE,
    MISSING_MEDIA_NOTICE,
    Session,
    _callable_accepts_one_positional,
    _is_persistable_message,
    _paired_prefix,
    _without_unresolvable_frames,
)
from local_operator.session.transcript import Transcript

MODEL = ModelSpec(provider="test", model_id="m", context_window=100_000)
TEXT_ONLY_MODEL = ModelSpec(
    provider="test",
    model_id="Text Only Test",
    context_window=100_000,
    supports_images=False,
)


async def wait_for(predicate, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.005)


class ScriptedStream:
    """Replays per-call event scripts; records requests."""

    def __init__(self, turns: list[list[StreamEvent]]) -> None:
        self.turns = turns
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)
        turn = self.turns[len(self.requests) - 1]

        async def gen():
            for event in turn:
                yield event

        return gen()


class PreflightStream(ScriptedStream):
    def __init__(self) -> None:
        super().__init__([[StreamEndEvent(stop_reason="stop")]])
        self.notice_handler = None
        self.preflight_models: list[ModelSpec] = []

    def set_notice_handler(self, handler) -> None:
        self.notice_handler = handler

    async def preflight_usage(self, model: ModelSpec) -> None:
        self.preflight_models.append(model)
        assert self.notice_handler is not None
        await self.notice_handler("anthropic quota low — falling back to openai", "warning")


class CompactionAwareStream(ScriptedStream):
    """ScriptedStream that answers the compaction summariser's one-shot call.

    The pass summarises through ``_one_shot_complete``, which is a real
    ``stream_fn`` call carrying ``purpose="compaction"`` — it is not a model
    turn of the conversation, so it must not consume a turn script. It gets a
    constant reply and is counted apart from the turn index (the requests list
    still records it, so tests can assert nothing else was asked for).
    """

    def __init__(self, turns: list[list[StreamEvent]]) -> None:
        super().__init__(turns)
        self._turns_seen = 0

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        if getattr(request, "purpose", "") == "compaction":
            self.requests.append(request)

            async def summarize():
                yield StreamTextDelta(delta="SUMMARY")
                yield StreamEndEvent(stop_reason="stop")

            return summarize()
        self.requests.append(request)
        turn = self.turns[self._turns_seen]
        self._turns_seen += 1

        async def gen():
            for event in turn:
                yield event

        return gen()


def echo_tool(executed: list[str], delay: float = 0.0, name: str = "echo") -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):
        if delay:
            await asyncio.sleep(delay)
        executed.append(name)
        return ToolResult(
            tool_call_id=tool_call_id, tool_name=name, content=[TextContent(text="ok")]
        )

    return AgentTool(
        name=name,
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        execute=execute,
    )


def answer_then_bare_stops(bare: int) -> list[list[StreamEvent]]:
    """One prose turn, then ``bare`` turns on which the provider sends nothing.

    For cells whose PROMPT turn is incidental: a person-asked turn that opens with
    a bare stop is now re-issued and then fails, which would end the session.
    """
    answer: list[StreamEvent] = [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]
    return [answer] + [[StreamEndEvent(stop_reason="stop")] for _ in range(bare)]


def make_session(tmp_path, stream, tools=None, **kwargs) -> Session:
    transcript = Transcript(tmp_path / "sess")
    return Session(
        model=kwargs.pop("model", MODEL),
        stream_fn=stream,
        tools=tools or [],
        transcript=transcript,
        system_blocks_provider=kwargs.pop("system_blocks_provider", lambda: ["stable", "env"]),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_prompt_marks_only_explicit_producer_commands(tmp_path):
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="stop")],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)

    await session.prompt("local", message_id="collision")
    assert not session.has_admitted_command("collision")

    admitted = asyncio.get_running_loop().create_future()
    await session.prompt(
        "mobile",
        message_id="mobile-message",
        producer_command_id="collision",
        admitted=admitted,
    )
    assert admitted.done()
    assert session.has_admitted_command("collision")
    assert Transcript(tmp_path / "sess").has_admitted_command("collision")
    await session.dispose()


@pytest.mark.asyncio
async def test_steer_marks_only_explicit_producer_commands(tmp_path):
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    # ONE ROW PER DRAIN, deliberately (agent review round 1, MINOR-1): a
    # single-row take completes before the drain's first append suspension, so
    # the wake each admission spawns (see ``_ensure_steering_wake``) finds the
    # queue empty at its under-lock guard and retires. A multi-row drain lets
    # that wake's opening drain race the drain under test on a slow runner.
    session.steer("local", message_id="collision")
    drained = await session._drain_steering()
    assert [message.text for message in drained if isinstance(message, Message)] == ["local"]
    assert not session.has_admitted_command("collision")

    session.steer(
        "mobile",
        message_id="mobile-message",
        producer_command_id="producer-steer",
    )
    drained = await session._drain_steering()
    assert [message.text for message in drained if isinstance(message, Message)] == ["mobile"]
    assert session.has_admitted_command("producer-steer")
    assert Transcript(tmp_path / "sess").has_admitted_command("producer-steer")
    await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["write", "flush", "fsync"])
async def test_failed_steer_append_rejects_identity_and_allows_same_id_retry(
    tmp_path, monkeypatch, failure
):
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    rejected: list[tuple[str, str]] = []
    events: list[AgentEvent] = []
    session.subscribe_rejected_steering(
        lambda command_id, reason: rejected.append((command_id, reason))
    )
    session.subscribe(events.append)
    command_id = f"retry-{failure}"
    session.steer("first", message_id="first", producer_command_id=command_id)
    from pathlib import Path

    real_open = Path.open
    real_fsync = __import__("os").fsync
    fail_once = True

    class FailingHandle:
        def __init__(self, handle):  # noqa: ANN001
            self._handle = handle

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *args):  # noqa: ANN002, ANN202
            return self._handle.__exit__(*args)

        def write(self, value):  # noqa: ANN001, ANN201
            if failure == "write":
                raise OSError("injected write failure")
            return self._handle.write(value)

        def flush(self):
            if failure == "flush":
                raise OSError("injected flush failure")
            return self._handle.flush()

        def fileno(self):
            return self._handle.fileno()

    def failing_open(path, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        nonlocal fail_once
        handle = real_open(path, *args, **kwargs)
        if fail_once and path == session._transcript.path:
            fail_once = False
            return FailingHandle(handle)
        return handle

    monkeypatch.setattr(Path, "open", failing_open)
    if failure == "fsync":
        fsync_failed = False

        def failing_fsync(fd):  # noqa: ANN001, ANN202
            nonlocal fsync_failed
            if not fsync_failed:
                fsync_failed = True
                raise OSError("injected fsync failure")
            return real_fsync(fd)

        monkeypatch.setattr("local_operator.session.transcript.os.fsync", failing_fsync)

    assert await session._drain_steering() == []
    assert rejected == [(command_id, f"injected {failure} failure")]
    assert not session.has_admitted_command(command_id)
    assert session.queued_steering() == []
    assert not session._steering_producers
    assert any(
        isinstance(event, NoticeEvent)
        and command_id in event.text
        and "retry with the same command ID" in event.text
        for event in events
    )

    session.steer("retry", message_id="retry", producer_command_id=command_id)
    drained = await session._drain_steering()
    assert [message.text for message in drained if isinstance(message, Message)] == ["retry"]
    assert session.has_admitted_command(command_id)
    reopened = Transcript(tmp_path / "sess")
    assert reopened.has_admitted_command(command_id)
    assert [
        message.text for message in reopened.build_llm_history() if isinstance(message, Message)
    ] == ["retry"]
    await session.dispose()


@pytest.mark.asyncio
async def test_dispose_rejects_queued_producer_steer(tmp_path):
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    rejected: list[tuple[str, str]] = []
    session.subscribe_rejected_steering(
        lambda command_id, reason: rejected.append((command_id, reason))
    )
    session.steer("queued", producer_command_id="dispose-id")

    await session.dispose()

    assert rejected == [("dispose-id", "session closed before durable admission")]
    assert session.queued_steering() == []
    assert not session._steering_producers
    assert not session.has_admitted_command("dispose-id")


@pytest.mark.asyncio
async def test_prompt_full_turn_events_and_persistence(tmp_path):
    """prompt() drives a text→tool→text turn; handlers see ordered events;
    every produced message lands in the transcript."""
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="Hi"),
                StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta='{"text":"x"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="Bye"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[echo_tool(executed)])

    events: list[AgentEvent] = []
    session.subscribe(events.append)

    await session.prompt("hello")

    assert executed == ["echo"]
    # The user turn is announced FIRST (MessageStartEvent for role=user) so
    # every front end sees it, then the turn boundary opens.
    assert events[0].type == "message_start"
    assert isinstance(events[0], MessageStartEvent)
    first_message = events[0].message
    assert isinstance(first_message, Message)
    assert first_message.role == "user"
    assert events[1].type == "agent_start"
    assert events[-1].type == "agent_end"
    assert isinstance(events[-1], AgentEndEvent)
    assert events[-1].aborted is False
    assert session.is_streaming is False

    # Transcript: user msg + assistant1 + tool result + assistant2.
    message_entries = [e for e in session._transcript.entries() if e.type == "message"]
    assert len(message_entries) == 4

    # Context carries the same four messages.
    assert len(session._context.messages) == 4

    # System blocks reached the provider.
    assert stream.requests[0].system_blocks == ["stable", "env"]
    assert stream.requests[0].inline_ui_hint == INSTRUCTIONS
    await session.dispose()


@pytest.mark.asyncio
async def test_usage_preflight_warns_without_starting_model_turn(tmp_path):
    stream = PreflightStream()
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)

    await session.preflight_usage()

    assert stream.preflight_models == [MODEL]
    assert stream.requests == []
    assert [event.type for event in events] == ["notice"]
    assert isinstance(events[0], NoticeEvent)
    assert events[0].text == "anthropic quota low — falling back to openai"


@pytest.mark.asyncio
async def test_subscribe_sync_async_and_exception_isolation(tmp_path):
    """Sync and async handlers both receive events in order; a raising handler
    is isolated with a warning and never breaks the others."""
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    seen_sync: list[str] = []
    seen_async: list[str] = []
    broken_calls: list[int] = []

    def broken(event):
        broken_calls.append(1)
        raise RuntimeError("handler exploded")

    async def async_handler(event):
        seen_async.append(event.type)

    session.subscribe(lambda event: seen_sync.append(event.type))
    session.subscribe(broken)
    unsubscribe = session.subscribe(async_handler)

    await session.prompt("hi")

    assert len(broken_calls) == len(seen_sync)  # broken ran for every event...
    assert seen_sync == seen_async  # ...without breaking the others' ordering
    # The user message_start leads (announced so all front ends see the turn),
    # then agent_start; agent_end closes.
    assert seen_sync[0] == "message_start" and seen_sync[1] == "agent_start"
    assert seen_sync[-1] == "agent_end"

    seen_sync.clear()
    seen_async.clear()
    broken_calls.clear()
    unsubscribe()
    await session.prompt("again")
    # Unsubscribed async handler stops receiving; the remaining two still fire.
    assert seen_async == []
    assert "agent_end" in seen_sync
    assert len(broken_calls) == len(seen_sync)
    await session.dispose()


@pytest.mark.asyncio
async def test_steer_interrupts_and_persists(tmp_path):
    """steer() during a tool batch: the steering message reaches the next
    model call and is persisted to the transcript."""
    executed: list[str] = []
    started = asyncio.Event()

    async def execute(tool_call_id, args, signal, on_update, context):
        started.set()
        await asyncio.sleep(0.05)
        executed.append("echo")
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="echo", content=[TextContent(text="ok")]
        )

    tool = AgentTool(
        name="echo",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        execute=execute,
    )
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="adjusted"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[tool])

    prompt_task = asyncio.ensure_future(session.prompt("start"))
    await started.wait()
    session.steer("change direction")
    await prompt_task

    # Steering drained mid-turn and reached the second model call.
    assert len(stream.requests) == 2
    assert any(
        isinstance(m, Message) and m.text == "change direction" for m in stream.requests[1].messages
    )
    texts = [
        block.get("text")
        for entry in session._transcript.entries()
        if entry.type == "message" and entry.payload.get("kind") == "message"
        for block in entry.payload.get("content", [])
    ]
    assert "change direction" in texts
    await session.dispose()


@pytest.mark.asyncio
async def test_abort_emits_aborted_agent_end(tmp_path):
    """abort() mid-stream: the turn ends with an aborted agent_end."""
    started = asyncio.Event()

    async def slow_stream(request, signal):
        started.set()
        assert signal is not None
        await signal.wait()
        yield StreamEndEvent(stop_reason="aborted")

    session = make_session(tmp_path, slow_stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)

    prompt_task = asyncio.ensure_future(session.prompt("long task"))
    await started.wait()
    session.abort("user cancelled")
    await prompt_task

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True
    await session.dispose()


@pytest.mark.asyncio
async def test_tool_context_carries_live_conversation_name(tmp_path) -> None:
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    assert session._build_tool_context().session_name == ""
    session.set_conversation_name("Release planning")
    assert session._build_tool_context().session_name == "Release planning"
    await session.dispose()


@pytest.mark.asyncio
async def test_yolo_disables_approval(tmp_path):
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    approvals: list[str] = []

    async def approve(name, summary):
        approvals.append(name)
        return True

    session = make_session(tmp_path, stream, yolo=True, request_approval=approve)
    context = session._build_tool_context()
    assert context.request_approval is None
    assert approvals == []

    strict = make_session(tmp_path, stream, request_approval=approve, session_id="s2")
    assert strict._build_tool_context().request_approval is not None
    await session.dispose()
    await strict.dispose()


@pytest.mark.asyncio
async def test_wake_schedule_persistence_and_reload(tmp_path):
    """set_wake_schedules persists a wake_schedules custom entry; a reopened
    session loads them (newest entry wins)."""
    from local_operator.harness.wake import WakeSchedule

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    schedule = WakeSchedule(
        id="w1", message="check in", next_due_at=1_700_000_060_000, created_at=1_700_000_000_000
    )
    await session.set_wake_schedules([schedule])
    assert len(session.wake_scheduler.schedules) == 1

    details = session._transcript.latest_custom("wake_schedules")
    assert details is not None and len(details["schedules"]) == 1

    # Reopen: fresh Session over the same transcript adopts the schedules.
    reopened = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: [],
    )
    assert len(reopened.wake_scheduler.schedules) == 1
    assert reopened.wake_scheduler.schedules[0].id == "w1"
    await session.dispose()
    await reopened.dispose()


@pytest.mark.asyncio
async def test_wake_delivery_goes_through_prompt_path(tmp_path):
    """A fired wake is delivered as a user-attributed wake_prompt custom
    message through the prompt machinery."""
    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    from local_operator.harness.wake import DueWake, WakeSchedule

    schedule = WakeSchedule(id="w1", message="wake up", next_due_at=0, created_at=0)
    due = DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
    await session._deliver_wake(due)
    await wait_for(lambda: bool(stream.requests))  # the spawned turn ran

    delivered = stream.requests[0].messages
    assert any("(alarm) Scheduled wake w1" in m.text for m in delivered)
    assert any("wake up" in m.text for m in delivered)

    # The wake_prompt message was persisted with user attribution.
    wake_entries = [
        e
        for e in session._transcript.entries()
        if e.type == "message" and e.payload.get("kind") == "custom"
    ]
    # The wake_prompt message was persisted with user attribution.
    wake_entries = [
        e
        for e in session._transcript.entries()
        if e.type == "message" and e.payload.get("kind") == "custom"
    ]
    assert wake_entries
    assert wake_entries[0].payload["attribution"] == "user"
    await session.dispose()


def _persisted_wakes_payload(schedules) -> dict[str, object]:
    return {"schedules": [s.model_dump() for s in schedules]}


@pytest.mark.asyncio
async def test_queue_delivery_is_not_urgent_and_both_escalates_by_age(tmp_path, monkeypatch):
    """Busy-send modes at the session's urgent test (design D2/D4).

    ``queue`` never counts urgent; ``both`` counts urgent only after
    ``BUSY_QUEUE_ESCALATE_AFTER_S``; a later ``steer`` makes the whole queue
    urgent. A fake clock drives the escalation without waiting 45 s. The
    session is idle here, so ``steer``'s wake arm is quiesced by marking it
    streaming: only the map and the peek are under test.
    """
    import time as _time

    clock = {"now": 1000.0}
    monkeypatch.setattr(_time, "monotonic", lambda: clock["now"])
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    session._is_streaming = True
    try:
        queued = Message.user("held for later")
        session.steer_message(queued, delivery="queue")
        assert session._steering_queue.qsize() == 1
        assert not session._has_urgent_steering(), "a queue item must never count urgent"

        later = Message.user("escalates")
        session.steer_message(later, delivery="both")
        assert not session._has_urgent_steering()
        clock["now"] += BUSY_QUEUE_ESCALATE_AFTER_S - 1
        assert not session._has_urgent_steering(), "both must not escalate early"
        clock["now"] += 2
        assert session._has_urgent_steering(), "both must count urgent after the threshold"

        # D4: a later steer makes the whole FIFO queue urgent, even the queue
        # item ahead of it.
        urgent = Message.user("cut in")
        session.steer_message(urgent)
        assert session._has_urgent_steering()
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_delivery_entries_clear_on_recall_drain_and_dispose(tmp_path):
    """No count drift: every consumer leaves ``_steer_delivery`` empty."""
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="toolUse")],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    try:
        # Recall: the recalled item's entry is gone, a survivor keeps its own.
        recalled = Message.user("recalled")
        survivor = Message.user("survivor")
        session.steer_message(recalled, delivery="queue")
        session.steer_message(survivor, delivery="both")
        assert len(session._steer_delivery) == 2
        assert session.recall_steering(recalled)
        assert len(session._steer_delivery) == 1
        assert id(survivor) in session._steer_delivery

        # Drain: the boundary consumer clears the survivor's entry.
        await session._drain_steering()
        assert session._steering_queue.empty()
        assert session._steer_delivery == {}, "a drained item must not leave an entry"

        # Dispose: entries for still-queued items are cleared with the queue.
        pending = Message.user("pending")
        session.steer_message(pending, delivery="queue")
        assert len(session._steer_delivery) == 1
        await session.dispose()
        assert session._steer_delivery == {}
    finally:
        # ``dispose`` ran above; a second call must stay a no-op join.
        await session.dispose()


@pytest.mark.asyncio
async def test_wake_delivery_mid_turn_waits_for_the_running_tool(tmp_path):
    """A wake firing mid-turn is courtesy steering: the running tool completes
    untouched, and the wake's text reaches the next model call carrying the
    resume guidance (handle the wake, then continue the interrupted work)."""
    from local_operator.harness.wake import DueWake, WakeSchedule

    tool_started = asyncio.Event()
    release_tool = asyncio.Event()

    async def blocking_execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        await release_tool.wait()
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="block",
            content=[TextContent(text="finished")],
        )

    tool = AgentTool(
        name="block",
        parameters={"type": "object", "properties": {}},
        interruptible=True,  # even an interruptible tool must survive a wake
        execute=blocking_execute,
    )
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="block", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[tool])

    prompt_task = asyncio.ensure_future(session.prompt("long task"))
    await wait_for(lambda: tool_started.is_set())

    schedule = WakeSchedule(id="w1", message="wake up", next_due_at=0, created_at=0)
    due = DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
    await session._deliver_wake(due)
    # The wake is queued; the tool must still be running uninterrupted.
    assert not session._steering_queue.empty()
    assert not session._has_urgent_steering()

    release_tool.set()
    await prompt_task

    assert stream.requests[1].messages, "the wake must reach the follow-up model call"
    wake_texts = [
        m.text for m in stream.requests[1].messages if "(alarm) Scheduled wake w1" in m.text
    ]
    assert wake_texts, "the queued wake never reached the model"
    assert "wake up" in wake_texts[0]
    assert "resume the work" in wake_texts[0]
    # The tool ran to completion — its real result, not a synthetic skip.
    tool_messages = [
        m for m in stream.requests[1].messages if isinstance(m, Message) and m.role == "tool"
    ]
    assert any("finished" in m.text for m in tool_messages)
    await session.dispose()


@pytest.mark.asyncio
async def test_a_both_item_ages_past_the_threshold_and_the_poll_interrupts(tmp_path, monkeypatch):
    """Loop level: a ``both`` item cancels a running interruptible tool once
    the 0.25 s poll re-reads the clock past the threshold.

    The session-level twin (``test_queue_delivery_is_not_urgent_and_both_
    escalates_by_age``) pins the map and the peek; this one pins the wiring:
    the REAL ``Session._has_urgent_steering`` is the loop's
    ``has_urgent_steering_messages``, so ageing the item past the threshold
    mid-tool is what the running tool observes. The tool does not cancel
    before the threshold, and does after it. The threshold is shrunk rather
    than waited (45 s), and the clock is the real monotonic clock: patching
    ``time.monotonic`` also freezes the event loop's own clock and wedges
    the 0.25 s poll.
    """
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    outcome: dict[str, str] = {}

    async def blocking_execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        try:
            await release_tool.wait()
        except asyncio.CancelledError:
            outcome["block"] = "cancelled"
            raise
        outcome["block"] = "finished"
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="block",
            content=[TextContent(text="finished")],
        )

    tool = AgentTool(
        name="block",
        parameters={"type": "object", "properties": {}},
        interruptible=True,
        execute=blocking_execute,
    )
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="block", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    # Shrink the threshold for this cell only: the wait is the point (the
    # poll must re-read an aged item), and 45 s of wall clock for it is not.
    monkeypatch.setattr("local_operator.session.session.BUSY_QUEUE_ESCALATE_AFTER_S", 0.6)
    session = make_session(tmp_path, stream, tools=[tool])

    prompt_task = asyncio.ensure_future(session.prompt("long task"))
    await wait_for(lambda: tool_started.is_set())

    # A `both` steer lands mid-tool: queued, recorded with its escalate-at.
    session.steer_message(Message.user("change course"), delivery="both")
    assert session._steering_queue.qsize() == 1
    assert not session._has_urgent_steering(), "both must not cancel before the threshold"

    # Let the poll tick a little (0.25 s cadence); the tool still runs.
    await asyncio.sleep(0.3)
    assert outcome == {}, "both cancelled the tool before the threshold"

    # The item ages past the (shrunk) threshold on the real clock: the next
    # poll read must see it urgent and cancel the running interruptible tool.
    await wait_for(lambda: outcome.get("block") == "cancelled", timeout=5.0)

    await asyncio.wait_for(prompt_task, timeout=5.0)
    await session.dispose()


@pytest.mark.asyncio
async def test_fresh_session_catchup_fold_continues_instead_of_resuming(tmp_path):
    """A catch-up folded ahead of a FRESH session's first prompt interrupts no
    work, so its guidance says 'continue with the user's request', not
    'resume the work you were doing' (review round 1, m1)."""
    import time as _time

    from local_operator.harness.wake import WakeSchedule

    now = int(_time.time() * 1000)
    overdue = WakeSchedule(
        id="w1", message="check the backup", next_due_at=now - 3_600_000, created_at=now - 4_000_000
    )
    transcript = Transcript(tmp_path / "sess")
    await transcript.append_custom("wake_schedules", _persisted_wakes_payload([overdue]))

    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: [],
    )
    await session.async_init()
    # The catch-up is held behind the resume grace; expire it so the prompt
    # folds the catch-up instead of running bare.
    session._resume_grace_ends_ms = 0
    await session.prompt("hello")

    texts = [m.text for m in stream.requests[0].messages]
    catchup_texts = [t for t in texts if "came due while it was down" in t]
    assert catchup_texts, "the folded catch-up never reached the model"
    assert "continue with the user's request" in catchup_texts[0]
    assert "resume the work you were doing" not in catchup_texts[0]
    await session.dispose()


@pytest.mark.asyncio
async def test_idle_wake_delivery_carries_no_resume_note(tmp_path):
    """A wake that opens its OWN turn has no interrupted work to return to,
    so the resume guidance stays out of its text."""
    from local_operator.harness.wake import DueWake, WakeSchedule

    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    schedule = WakeSchedule(id="w1", message="wake up", next_due_at=0, created_at=0)
    due = DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
    await session._deliver_wake(due)
    await wait_for(lambda: bool(stream.requests))

    wake_texts = [
        m.text for m in stream.requests[0].messages if "(alarm) Scheduled wake w1" in m.text
    ]
    assert wake_texts and "resume the work" not in wake_texts[0]
    await session.dispose()


@pytest.mark.asyncio
async def test_resume_aggregates_overdue_wakes_into_one_catchup(tmp_path):
    """Close lop with overdue wakes, reopen: ONE aggregated catch-up prompt —
    not one turn per overdue schedule — and it names each missed schedule."""
    import time as _time

    from local_operator.harness.wake import WakeSchedule

    now = int(_time.time() * 1000)
    one_shot = WakeSchedule(
        id="w1", message="check the backup", next_due_at=now - 3_600_000, created_at=now - 4_000_000
    )
    recurring = WakeSchedule(
        id="w2",
        message="poll the queue",
        next_due_at=now - 5 * 3_600_000,
        every_ms=3_600_000,
        created_at=now - 6_000_000,
    )
    future = WakeSchedule(
        id="w3", message="later", next_due_at=now + 3_600_000, created_at=now - 2_000_000
    )

    transcript = Transcript(tmp_path / "sess")
    await transcript.append_custom(
        "wake_schedules", _persisted_wakes_payload([one_shot, recurring, future])
    )

    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: [],
    )

    # Construction prepared the catch-up: overdue wakes recorded, the future
    # one untouched, and the aggregated text composed once.
    assert session._missed_wake_occurrences == {"w1": 1, "w2": 5}
    assert session._resume_catchup_text is not None
    assert "check the backup" in session._resume_catchup_text
    assert "poll the queue" in session._resume_catchup_text
    assert "5 occurrences were missed" in session._resume_catchup_text
    assert "later" not in session._resume_catchup_text

    # Inside the grace window nothing has fired yet.
    session._handle_missed_wakes()
    assert not stream.requests

    # Pump after grace with the catch-up still pending: the re-armed folded
    # fires deliver the ONE aggregated catch-up (a cold runtime has no later
    # trigger to do it — round 2, U4/Q9), and never one turn per schedule.
    # The one-shot still retires and the recurring one still advances —
    # suppression must never leave a schedule stuck re-firing. Grace expiry
    # is simulated by zeroing BOTH the deadline and the grace-shifted
    # re-arm (the pump's own due check still honours next_due_at).
    session._resume_grace_ends_ms = 0
    await session.wake_scheduler.update(
        [
            s.model_copy(update={"next_due_at": now - 1}) if s.id != "w3" else s
            for s in session.wake_scheduler.schedules
        ]
    )
    await session._wake.pump()
    await wait_for(lambda: bool(stream.requests))
    remaining = {s.id: s for s in session.wake_scheduler.schedules}
    assert "w1" not in remaining  # retired
    assert remaining["w2"].fired_count == 1 and remaining["w2"].next_due_at > now

    # A second pump of the same folded fires and further handlings deliver
    # nothing more: the catch-up is exactly one turn.
    await session._wake.pump()
    session._handle_missed_wakes()
    session._handle_missed_wakes()  # idempotent — no second delivery
    assert len(stream.requests) == 1
    catchup_text = stream.requests[0].messages[-1].text
    assert "resumed after being closed" in catchup_text
    assert "check the backup" in catchup_text
    assert "poll the queue" in catchup_text

    # After the catch-up, the shim falls through to normal deliveries and the
    # future wake is untouched.
    await session._wake.pump()
    remaining = {s.id: s for s in session.wake_scheduler.schedules}
    assert remaining["w3"].next_due_at > now
    await session.dispose()


@pytest.mark.asyncio
async def test_catchup_inlines_before_first_user_prompt(tmp_path):
    """Review round 3, M2: a pending catch-up must reach the model BEFORE the
    user's first prompt, inlined into the SAME turn (user message last), not
    spawned as a competing turn that queues behind it."""
    import time as _time

    from local_operator.harness.wake import WakeSchedule

    now = int(_time.time() * 1000)
    overdue = WakeSchedule(
        id="w1", message="check the backup", next_due_at=now - 3_600_000, created_at=now - 4_000_000
    )
    transcript = Transcript(tmp_path / "sess")
    await transcript.append_custom("wake_schedules", _persisted_wakes_payload([overdue]))

    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: [],
    )
    session._resume_grace_ends_ms = 0  # grace already expired
    await session.prompt("hello")
    await asyncio.sleep(0.05)

    # ONE turn (not a user turn + a queued catch-up turn), and inside it the
    # catch-up precedes the user's text.
    assert len(stream.requests) == 1
    texts = [getattr(m, "text", "") for m in stream.requests[0].messages]
    catchup_at = next(i for i, t in enumerate(texts) if "resumed after being closed" in t)
    user_at = next(i for i, t in enumerate(texts) if t == "hello")
    assert catchup_at < user_at
    await session.dispose()


@pytest.mark.asyncio
async def test_shim_swallows_only_the_folded_wakes(tmp_path):
    """Review round 3, M1: while the catch-up is pending the shim swallows
    ONLY the overdue schedules it folds — a wake that comes due AFTER load
    (not in the folded text) must still be delivered, not lost."""
    import time as _time

    from local_operator.harness.wake import WakeSchedule

    now = int(_time.time() * 1000)
    overdue = WakeSchedule(
        id="w1", message="overdue wake", next_due_at=now - 3_600_000, created_at=now - 4_000_000
    )
    later = WakeSchedule(
        id="w2", message="future wake", next_due_at=now + 3_000, created_at=now - 2_000_000
    )
    transcript = Transcript(tmp_path / "sess")
    await transcript.append_custom("wake_schedules", _persisted_wakes_payload([overdue, later]))

    turns: list[list[StreamEvent]] = [
        [StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]
    ] * 4
    stream = ScriptedStream(turns)
    session = Session(
        model=MODEL,
        stream_fn=stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: [],
    )
    # Only the overdue wake is folded into the catch-up.
    assert session._resume_catchup_ids == {"w1"}

    # w2 comes due while the catch-up is still pending; pump fires it.
    await session.wake_scheduler.update(
        [
            s.model_copy(update={"next_due_at": now - 1}) if s.id == "w2" else s
            for s in session.wake_scheduler.schedules
        ]
    )
    await session._wake.pump()
    await wait_for(lambda: bool(stream.requests))

    # w2's message was delivered (its own turn), NOT swallowed by the shim.
    delivered = [getattr(m, "text", "") for r in stream.requests for m in r.messages]
    assert any("future wake" in t for t in delivered)
    # And the overdue w1 has NOT fired its own turn — it is still folded.
    assert not any("overdue wake" in t and "resumed after being closed" not in t for t in delivered)
    await session.dispose()


@pytest.mark.asyncio
async def test_late_one_shot_delivery_is_annotated_as_missed(tmp_path):
    """A wake delivered after a resume says so — the agent must not read a
    stale fire as a punctual one."""
    from local_operator.harness.wake import DueWake, WakeSchedule

    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    import time as _time

    overdue = WakeSchedule(
        id="w1",
        message="stale check",
        next_due_at=int(_time.time() * 1000) - 3_600_000,  # an hour overdue
        created_at=0,
    )
    due = DueWake(schedule=overdue, occurrence=1, planned_total=1, final=True)
    await session._deliver_wake(due)
    await wait_for(lambda: bool(stream.requests))
    text = stream.requests[0].messages[-1].text
    assert "missed" in text.lower()
    assert "stale check" in text
    await session.dispose()


@pytest.mark.asyncio
async def test_punctual_delivery_carries_no_missed_annotation(tmp_path):
    """A wake firing on time must NOT be told it was missed."""
    import time as _time

    from local_operator.harness.wake import DueWake, WakeSchedule

    stream = ScriptedStream([[StreamTextDelta(delta="ack"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    punctual = WakeSchedule(
        id="w1",
        message="on time",
        next_due_at=int(_time.time() * 1000),  # due right now — not overdue
        created_at=0,
    )
    due = DueWake(schedule=punctual, occurrence=1, planned_total=1, final=True)
    await session._deliver_wake(due)
    await wait_for(lambda: bool(stream.requests))
    text = stream.requests[0].messages[-1].text
    assert "missed" not in text.lower()
    await session.dispose()


@pytest.mark.asyncio
async def test_compaction_runs_when_due(tmp_path, monkeypatch):
    """Post-turn compaction: prune -> trigger (compaction_context_tokens) ->
    summarize -> transcript entry -> context rebuilt to marker + kept messages.
    The gate holds NO threshold arithmetic of its own: it hands the settings to
    ``should_compact``, which resolves min(percent * window, absolute)."""
    from pydantic import BaseModel, Field

    class CompactionSettings(BaseModel):
        enabled: bool = True
        reserve_tokens: int = 16384
        keep_recent_tokens: int = 20000
        threshold_percent: float = 0.80
        threshold_tokens: int = Field(default=600_000)
        auto_continue: bool = True

    prune_calls: list[tuple[int, int]] = []

    def prune_tool_outputs(messages, now_ts, last_activity_ts, **kwargs):
        prune_calls.append((now_ts, last_activity_ts))
        return list(messages), False

    fake_api = types.ModuleType("local_operator.compaction.api")
    setattr(fake_api, "CompactionSettings", CompactionSettings)
    setattr(fake_api, "MAX_SUMMARY_TOKENS", 16384)
    setattr(fake_api, "prune_tool_outputs", prune_tool_outputs)
    setattr(fake_api, "estimate_messages_tokens", lambda messages: 90_000)
    # Rigorous upper bound (>= the exact estimate) used by the cheap pre-check
    # that keeps tiktoken off the no-compaction path.
    setattr(fake_api, "messages_tokens_upper_bound", lambda messages: 95_000)
    setattr(
        fake_api, "compaction_context_tokens", lambda provider, local: max(provider or 0, local)
    )
    setattr(fake_api, "find_cut_point", lambda messages, keep: 1)  # cut after first message
    setattr(
        fake_api,
        "resolve_threshold_tokens",
        lambda window, settings: min(
            int(window * settings.threshold_percent), settings.threshold_tokens
        ),
    )
    setattr(fake_api, "RECOVERY_BAND", 0.8)

    seen_threshold: list[int] = []

    def should_compact(ctx_tokens, window, settings):
        threshold = fake_api.resolve_threshold_tokens(window, settings)
        seen_threshold.append(threshold)
        return ctx_tokens > threshold

    setattr(fake_api, "should_compact", should_compact)

    async def summarize(
        messages: Sequence[Message | CustomMessage],
        complete_fn: Callable[[str, str], Awaitable[str]],
    ) -> str:
        assert callable(complete_fn)
        summary = await complete_fn("sys", "summarize this")
        return f"SUMMARY({summary})"

    setattr(fake_api, "summarize_messages", summarize)

    fake_pkg = types.ModuleType("local_operator.compaction")
    setattr(fake_pkg, "api", fake_api)
    monkeypatch.setitem(sys.modules, "local_operator.compaction", fake_pkg)
    monkeypatch.setitem(sys.modules, "local_operator.compaction.api", fake_api)
    # Stub out strategy resolution to context-full (no snapcompact module).
    fake_thresholds = types.ModuleType("local_operator.compaction.thresholds")
    monkeypatch.setitem(sys.modules, "local_operator.compaction.thresholds", fake_thresholds)
    fake_snap = types.ModuleType("local_operator.compaction.snapcompact")
    monkeypatch.setitem(sys.modules, "local_operator.compaction.snapcompact", fake_snap)

    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="turn one"), StreamEndEvent(stop_reason="stop")],
            # The one-shot summary call (tool_choice none).
            [StreamTextDelta(delta="compressed"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, compaction_settings=CompactionSettings())

    events: list[AgentEvent] = []
    session.subscribe(events.append)
    await session.prompt("do work")

    # The threshold the gate acted on came from the resolver, not from the
    # session: min(100_000 * 0.80, 600_000). Twice, because the trigger is
    # two-stage — the cheap upper bound is tested first and only a bound that
    # clears the threshold buys the exact estimate.
    assert seen_threshold == [80_000, 80_000]
    # Prune ran BEFORE the trigger with millisecond timestamps.
    assert prune_calls and prune_calls[0][0] > 10**12

    # Compaction summary call was issued with no tools.
    summary_request = stream.requests[1]
    assert summary_request.tools == []
    assert summary_request.tool_choice == "none"
    assert summary_request.max_tokens == 16384
    assert summary_request.purpose == "compaction"
    # A terminal answer remains terminal even if the pass creates headroom.
    assert len(stream.requests) == 2

    # Context rebuilt: marker + the kept assistant message (cut=1 keeps it).
    assert len(session._context.messages) == 2
    marker = session._context.messages[0]
    assert isinstance(marker, CustomMessage)
    assert marker.custom_type == "compaction_summary"
    assert marker.details["summary"] == "SUMMARY(compressed)"

    # Transcript got a compaction entry.
    compactions = [e for e in session._transcript.entries() if e.type == "compaction"]
    assert len(compactions) == 1
    assert compactions[0].payload["summary"] == "SUMMARY(compressed)"

    assert [e.type for e in events if e.type.startswith("compaction")] == [
        "compaction_start",
        "compaction_end",
    ]
    await session.dispose()


@pytest.mark.asyncio
async def test_compaction_below_bound_never_pays_for_the_exact_estimate(tmp_path, monkeypatch):
    """A conversation the cheap UPPER bound already clears must not reach the
    exact estimator.

    The exact estimator is what loads tiktoken's cl100k_base table (~84 ms and
    ~43.6 MB RSS), and compaction runs after every turn, so a session that
    never approaches its threshold must never touch it. Asserting the call
    simply did not happen is the only way to pin that: the outcome (no
    compaction) is identical either way, so a behavioural assertion cannot
    tell the fast path from the slow one.
    """
    from pydantic import BaseModel, Field

    class CompactionSettings(BaseModel):
        enabled: bool = True
        reserve_tokens: int = 16384
        keep_recent_tokens: int = 20000
        threshold_percent: float = 0.80
        threshold_tokens: int = Field(default=600_000)
        auto_continue: bool = True

    exact_calls: list[int] = []

    fake_api = types.ModuleType("local_operator.compaction.api")
    setattr(fake_api, "CompactionSettings", CompactionSettings)
    setattr(fake_api, "MAX_SUMMARY_TOKENS", 16384)
    setattr(fake_api, "prune_tool_outputs", lambda messages, *a, **k: (list(messages), False))
    setattr(fake_api, "messages_tokens_upper_bound", lambda messages: 1_000)

    def estimate_messages_tokens(messages):
        exact_calls.append(len(messages))
        return 1_000

    setattr(fake_api, "estimate_messages_tokens", estimate_messages_tokens)
    setattr(
        fake_api, "compaction_context_tokens", lambda provider, local: max(provider or 0, local)
    )
    setattr(
        fake_api,
        "resolve_threshold_tokens",
        lambda window, settings: min(
            int(window * settings.threshold_percent), settings.threshold_tokens
        ),
    )
    setattr(
        fake_api,
        "should_compact",
        lambda ctx, window, settings: ctx > fake_api.resolve_threshold_tokens(window, settings),
    )
    setattr(fake_api, "RECOVERY_BAND", 0.8)

    fake_pkg = types.ModuleType("local_operator.compaction")
    setattr(fake_pkg, "api", fake_api)
    monkeypatch.setitem(sys.modules, "local_operator.compaction", fake_pkg)
    monkeypatch.setitem(sys.modules, "local_operator.compaction.api", fake_api)
    fake_thresholds = types.ModuleType("local_operator.compaction.thresholds")
    monkeypatch.setitem(sys.modules, "local_operator.compaction.thresholds", fake_thresholds)
    fake_snap = types.ModuleType("local_operator.compaction.snapcompact")
    monkeypatch.setitem(sys.modules, "local_operator.compaction.snapcompact", fake_snap)

    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream, compaction_settings=CompactionSettings())
    await session.prompt("do work")

    assert exact_calls == []  # bound alone settled it; tiktoken never needed
    assert [e.type for e in session._transcript.entries() if e.type == "compaction"] == []
    await session.dispose()


@pytest.mark.asyncio
async def test_no_compaction_module_degrades_gracefully(tmp_path, monkeypatch):
    """Without the compaction package, turns run without compaction."""
    monkeypatch.setitem(sys.modules, "local_operator.compaction", None)
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    await session.prompt("hi")
    compactions = [e for e in session._transcript.entries() if e.type == "compaction"]
    assert compactions == []
    await session.dispose()


@pytest.mark.asyncio
async def test_events_carry_monotonic_generation(tmp_path):
    """agent_start/agent_end carry the per-session turn generation (TUI
    supersede guard)."""
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="one"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="two"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    await session.prompt("first")
    await session.prompt("second")

    gens = [
        (e.type, e.generation) for e in events if isinstance(e, (AgentStartEvent, AgentEndEvent))
    ]
    assert gens == [("agent_start", 1), ("agent_end", 1), ("agent_start", 2), ("agent_end", 2)]
    await session.dispose()


@pytest.mark.asyncio
async def test_compaction_preserve_data_round_trip(tmp_path):
    """append_compaction stores preserve_data; replay surfaces it on the
    marker details."""
    transcript = Transcript(tmp_path / "sess")
    m1 = Message.user("before")
    await transcript.append_message(m1)
    keep = Message.user("kept")
    entry = await transcript.append_message(keep)
    await transcript.append_compaction(
        "S", entry.id, 100, preserve_data={"snapcompact": {"text": "archive"}}
    )
    compactions = [e for e in transcript.entries() if e.type == "compaction"]
    assert compactions[0].payload["preserve_data"] == {"snapcompact": {"text": "archive"}}

    history = transcript.build_llm_history()
    marker = history[0]
    assert isinstance(marker, CustomMessage)
    assert marker.details["preserve_data"] == {"snapcompact": {"text": "archive"}}


@pytest.mark.asyncio
async def test_dispose_cancels_jobs_and_wakes(tmp_path):
    stream = ScriptedStream([])
    session = make_session(tmp_path, stream)

    gate = asyncio.Event()

    async def blocked(job_id, signal, report_progress):
        await gate.wait()

    job_id = session.jobs.register("task", "bg", blocked)
    await session.dispose()
    job = session.jobs.get(job_id)
    assert job is not None
    assert job.status == "cancelled"
    assert session.wake_scheduler.disposed is True

    with pytest.raises(RuntimeError):
        await session.prompt("after dispose")


@pytest.mark.asyncio
async def test_async_system_blocks_provider(tmp_path):
    """system_blocks_provider may be async (skill selection needs await)."""

    async def provider():
        await asyncio.sleep(0)
        return ["block-a", "block-b"]

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream, system_blocks_provider=provider)
    await session.prompt("hi")
    assert stream.requests[0].system_blocks == ["block-a", "block-b"]
    assert stream.requests[0].inline_ui_hint == INSTRUCTIONS
    await session.dispose()


@pytest.mark.asyncio
async def test_model_label_and_ids(tmp_path):
    stream = ScriptedStream([])
    session = make_session(tmp_path, stream, session_id="sess-42", agent_id="Sub")
    assert session.session_id == "sess-42"
    assert session.agent_id == "Sub"
    assert session.model_label == "test/m"
    await session.dispose()


def test_callable_accepts_one_positional_classifies_arity() -> None:
    # A one-arg provider is certain; a zero-arg one is certainly not.
    assert _callable_accepts_one_positional(lambda label="": []) == (True, True)
    assert _callable_accepts_one_positional(lambda: []) == (False, True)

    # *args counts as accepting one positional.
    assert _callable_accepts_one_positional(lambda *a: [])[0] is True

    # A signature that cannot be read (str raises ValueError under
    # inspect.signature) defaults to "assume it takes it", uncertain.
    assert _callable_accepts_one_positional(str) == (True, False)


@pytest.mark.asyncio
async def test_live_model_label_reaches_a_label_aware_provider(tmp_path):
    """A provider that accepts the label is handed the session's LIVE model, so
    the env block names the running model and follows a mid-session switch."""
    seen: list[str] = []

    def provider(model_label: str = "") -> list[str]:
        seen.append(model_label)
        return [f"Model: {model_label}"]

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream, system_blocks_provider=provider)
    await session.prompt("hi")
    assert seen[-1] == "test/m"
    assert stream.requests[0].system_blocks == ["Model: test/m"]
    assert stream.requests[0].inline_ui_hint == INSTRUCTIONS
    await session.dispose()


@pytest.mark.asyncio
async def test_zero_arg_provider_still_works_after_the_label_addition(tmp_path):
    """A legacy zero-arg provider (some hosts, most tests) must keep working:
    the label is additive, not a required parameter."""
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream, system_blocks_provider=lambda: ["stable", "env"])
    assert session._blocks_provider_takes_label is False
    await session.prompt("hi")
    assert stream.requests[0].system_blocks == ["stable", "env"]
    assert stream.requests[0].inline_ui_hint == INSTRUCTIONS
    await session.dispose()


@pytest.mark.asyncio
async def test_set_model_journals_a_model_visible_switch(tmp_path):
    """A deliberate switch appends a model-visible record so the NEXT turn knows
    it is now a different model — not just the UI band."""
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    OTHER = ModelSpec(provider="zai", model_id="glm-5.3", context_window=100_000)
    session.set_model(OTHER, explicit=True)
    await wait_for(
        lambda: any(
            isinstance(m, CustomMessage) and m.custom_type == SESSION_MODEL_SWITCH_MESSAGE_TYPE
            for m in session._context.messages
        )
    )
    switches = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == SESSION_MODEL_SWITCH_MESSAGE_TYPE
    ]
    assert len(switches) == 1
    text = switches[-1].details["text"]
    assert "You are now running as zai/glm-5.3" in text
    assert "was test/m" in text

    # It renders into the request the provider sees on the next turn.
    await session.prompt("continue")
    rendered = "\n".join(getattr(m, "text", "") for m in stream.requests[0].messages)
    assert "[model switch]" in rendered and "zai/glm-5.3" in rendered
    await session.dispose()


@pytest.mark.asyncio
async def test_a_knob_only_change_does_not_journal_a_switch(tmp_path):
    """Same provider/model_id with a different effort is not a model switch and
    must not append a switch record (which would be one row per keystroke)."""
    stream = ScriptedStream([])
    session = make_session(tmp_path, stream)
    same_pair = MODEL.model_copy(update={"reasoning_effort": "hi"})
    session.set_model(same_pair)
    await asyncio.sleep(0.01)
    switches = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == SESSION_MODEL_SWITCH_MESSAGE_TYPE
    ]
    assert switches == []
    await session.dispose()


@pytest.mark.asyncio
async def test_credential_change_is_journaled_and_model_visible(tmp_path):
    """Storing a credential mid-session must ANNOUNCE itself into the live
    context (rendered as a user turn) — the fix for a model that never
    learned a key its operator had just stored. The record is deliberately
    NOT persisted: credentials are process-memory-only, so a replayed
    announcement would assert an env var a restarted session does not have
    (review round 1, R2)."""
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    secret = "ghp_value_that_must_never_ride_a_message"

    session.journal_credential_change("OSWORLD_OPENAI_API_KEY")
    await wait_for(
        lambda: any(
            isinstance(m, CustomMessage) and m.custom_type == SESSION_CREDENTIAL_MESSAGE_TYPE
            for m in session._context.messages
        )
    )
    records = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == SESSION_CREDENTIAL_MESSAGE_TYPE
    ]
    assert len(records) == 1
    text = records[-1].details["text"]
    # Names the key, states the bash contract, and NEVER carries the value
    # (this text is sent to the provider and written to the transcript).
    assert "OSWORLD_OPENAI_API_KEY" in text
    assert "bash" in text
    assert secret not in text

    # It renders into the request the provider sees on the next turn.
    await session.prompt("use the key I just gave you")
    rendered = "\n".join(getattr(m, "text", "") for m in stream.requests[0].messages)
    assert "[session credential] OSWORLD_OPENAI_API_KEY" in rendered
    assert secret not in rendered
    # Live-context ONLY: the record must not reach the transcript, or a
    # resume would replay a live-capability claim for an env var the
    # restarted session does not have (R2).
    await wait_for(
        lambda: len(list(session._transcript.entries())) > 0,
        timeout=1.0,
    )
    dumped = "\n".join(
        __import__("json").dumps(e.payload, default=str) for e in session._transcript.entries()
    )
    assert SESSION_CREDENTIAL_MESSAGE_TYPE not in dumped
    assert not _is_persistable_message(records[-1])
    await session.dispose()


@pytest.mark.asyncio
async def test_credential_announcement_does_not_replay_on_resume(tmp_path):
    """R2: the announcement is live-context-only, so a session reopened from
    the same transcript must NOT replay "[session credential] X was just
    stored" — the store is process-memory-only and the restarted session has
    no such env var. The honest resume advertisement is the
    ``<session-credentials>`` prompt-tail block, rebuilt from the live (empty)
    store each turn."""
    # Answers in prose: a wordless stop on a person-asked turn is re-asked
    # once (wordless-stop recovery), and this cell counts the one request.
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    session.journal_credential_change("OSWORLD_OPENAI_API_KEY")
    await session.prompt("use the key I just gave you")
    # Give the post-turn persistence pass a beat, then prove the LIVE session
    # saw the announcement (the request carried it)…
    await wait_for(lambda: len(stream.requests) == 1)
    rendered = "\n".join(getattr(m, "text", "") for m in stream.requests[0].messages)
    assert "[session credential] OSWORLD_OPENAI_API_KEY" in rendered
    await session.dispose()

    # …and the REOPENED session does not: replaying the transcript must
    # contain no credential record (the turn's real messages do persist).
    replayed = Transcript(session._transcript.directory).build_llm_history()
    texts = [getattr(m, "text", "") for m in replayed if isinstance(m, Message)]
    assert any("use the key I just gave you" in t for t in texts), texts
    assert not any("[session credential]" in t for t in texts), texts
    # A session constructed over that transcript (what --resume does) starts
    # with no credential announcement in context either.
    resumed = make_session(
        session._transcript.directory,
        ScriptedStream([[StreamEndEvent(stop_reason="stop")]]),
    )
    assert not any(
        isinstance(m, CustomMessage) and m.custom_type == SESSION_CREDENTIAL_MESSAGE_TYPE
        for m in resumed._context.messages
    )
    await resumed.dispose()


@pytest.mark.asyncio
async def test_credential_announcement_survives_into_compaction_kept_window_only_as_live(tmp_path):
    """R2 corollary: a compaction pass must not bake the live credential
    record into the kept window. The kept window is rebuilt from
    ``_render_for_compaction``, and a rendered record is a plain user Message
    carrying the same id — which the turn-end persist pass would then write,
    resurrecting the stale-on-resume replay the allow-list removal closed."""
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    session.journal_credential_change("OSWORLD_OPENAI_API_KEY")
    await wait_for(
        lambda: any(
            isinstance(m, CustomMessage) and m.custom_type == SESSION_CREDENTIAL_MESSAGE_TYPE
            for m in session._context.messages
        )
    )
    # The REQUEST render still carries it (the live announcement is the fix
    # for the model that never re-reads the tail)…
    rendered_request = session._render_history(session._context.messages)
    assert any(
        "[session credential] OSWORLD_OPENAI_API_KEY" in getattr(m, "text", "")
        for m in rendered_request
    )
    # …but the compaction render excludes it, so a pass that cuts anywhere
    # cannot bake it into the kept window.
    rendered_compaction = session._render_for_compaction()
    assert not any(
        "[session credential] OSWORLD_OPENAI_API_KEY" in getattr(m, "text", "")
        for m in rendered_compaction
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_credential_forget_is_journaled_as_removal(tmp_path):
    """The forget edge is announced too, so the model stops referencing an
    env var that no longer exists instead of failing every bash call."""
    stream = ScriptedStream([])
    session = make_session(tmp_path, stream)
    session.journal_credential_change("DEPLOY_KEY", action="forgot")
    await wait_for(
        lambda: any(
            isinstance(m, CustomMessage) and m.custom_type == SESSION_CREDENTIAL_MESSAGE_TYPE
            for m in session._context.messages
        )
    )
    record = next(
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == SESSION_CREDENTIAL_MESSAGE_TYPE
    )
    assert "removed" in record.details["text"]
    assert "no longer available" in record.details["text"]
    await session.dispose()


@pytest.mark.asyncio
async def test_model_switch_record_deduplicates(tmp_path):
    """The two edges that can fire for one change (set_model and a route event)
    must not double-announce the same target."""
    session = make_session(tmp_path, ScriptedStream([]))
    await session.journal_model_switch("zai/glm-5.3", "test/m", transient=True)
    await session.journal_model_switch("zai/glm-5.3", "test/m", transient=True)
    switches = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == SESSION_MODEL_SWITCH_MESSAGE_TYPE
    ]
    assert len(switches) == 1
    # A genuinely different target is not suppressed.
    await session.journal_model_switch("kimi/k3", "zai/glm-5.3", transient=True)
    switches = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == SESSION_MODEL_SWITCH_MESSAGE_TYPE
    ]
    assert len(switches) == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_failover_route_settled_journals_a_transient_switch(tmp_path):
    """A failover fallback tells the model it is now on a fallback, marked
    transient so it does not adopt the fallback as its identity, and persisted
    so the fact survives reload while the restored route keeps serving."""
    session = make_session(tmp_path, ScriptedStream([]))

    class _Target:
        selector = "zai/glm-5.3"
        effort = None

    await session._on_route_settled(_Target(), "test/m 429 — falling back")
    switches = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == SESSION_MODEL_SWITCH_MESSAGE_TYPE
    ]
    assert len(switches) == 1
    text = switches[-1].details["text"]
    assert "You are now running as zai/glm-5.3" in text
    assert "You stay on this fallback until a later [model switch] record" in text
    assert switches[-1].details["transient"] is True

    # The fallback record IS persisted now: the route itself is restored on
    # resume (``active_model_route``), so the record stays true there, and a
    # resume that drops the route journals its own correction
    # (``Session._journal_dropped_route``). A live-only row was lost to
    # reload while the fallback kept serving (2026-12-18).
    persisted = [
        e.payload
        for e in session._transcript.entries()
        if SESSION_MODEL_SWITCH_MESSAGE_TYPE in __import__("json").dumps(e.payload, default=str)
    ]
    assert len(persisted) == 1
    assert switches[-1].details["persist"] is True
    assert _is_persistable_message(switches[-1])
    await session.dispose()


@pytest.mark.asyncio
async def test_a_deliberate_switch_is_persisted_for_resume(tmp_path):
    """R1 boundary: a non-transient switch (a deliberate /model change) IS
    persisted, so a resumed session replays which model it ended up on."""
    session = make_session(tmp_path, ScriptedStream([]))
    await session.journal_model_switch("zai/glm-5.3", "test/m", transient=False)
    switches = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == SESSION_MODEL_SWITCH_MESSAGE_TYPE
    ]
    assert len(switches) == 1
    assert _is_persistable_message(switches[-1])
    dumped = "\n".join(
        __import__("json").dumps(e.payload, default=str) for e in session._transcript.entries()
    )
    assert SESSION_MODEL_SWITCH_MESSAGE_TYPE in dumped
    await session.dispose()


@pytest.mark.asyncio
async def test_refresh_tools_takes_effect_next_model_call(tmp_path):
    """refresh_tools (MCP-20 hook): swapping the inventory is live from the
    next model call onward — the refreshed set is what the provider sees."""

    def mk(name: str) -> AgentTool:
        async def execute(tool_call_id, args, signal, on_update, context):
            return ToolResult(
                tool_call_id=tool_call_id, tool_name=name, content=[TextContent(text="x")]
            )

        return AgentTool(name=name, execute=execute)

    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="first"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="second"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[])
    await session.prompt("one")
    # A session always self-merges its OWN capability tools (task/wait/jobs/
    # wake are createIf-gated on the session's launcher + job manager), so the
    # construction-time inventory is not empty even when the caller passed [].
    first_names = [t.name for t in stream.requests[0].tools]
    assert "task" in first_names and "wait" in first_names
    assert "mcp__late_one" not in first_names

    session.refresh_tools([mk("mcp__late_one"), mk("mcp__late_two")])
    await session.prompt("two")
    assert [t.name for t in stream.requests[1].tools] == ["mcp__late_one", "mcp__late_two"]
    await session.dispose()


@pytest.mark.asyncio
async def test_fallback_tool_resolver_dispatches_deferred_tool(tmp_path):
    """set_fallback_tool_resolver: a call to a name NOT in the inventory is
    routed through the resolver and executed (deferred MCP tools)."""
    executed: list[str] = []
    deferred = echo_tool(executed, name="deferred_mcp")

    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="deferred_mcp", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[])  # inventory empty
    session.set_fallback_tool_resolver(lambda name: deferred if name == "deferred_mcp" else None)
    await session.prompt("go")
    assert executed == ["deferred_mcp"]
    await session.dispose()


@pytest.mark.asyncio
async def test_compaction_continuation_emits_one_run_boundary(tmp_path, monkeypatch):
    """A post-compaction continuation is the SAME logical run.

    Compaction runs after the loop has already yielded agent_end, so forwarding
    that end plus the continuation run's agent_start would tell every UI the
    task finished and immediately restarted. The session holds the boundary
    events: exactly one agent_start and one agent_end per prompt, with the
    compaction events and the continuation's turns in between.
    """
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="first"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="resumed"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)

    # Force exactly one compaction that schedules exactly one continuation.
    calls = {"n": 0}
    original = session._maybe_compact

    async def fake_compact() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            await session._emit(CompactionStartEvent(reason="context-window"))
            await session._emit(CompactionEndEvent(reason="context-window", success=True))
            session._continuation_queue.append(Message.user("continue"))

    monkeypatch.setattr(session, "_maybe_compact", fake_compact)
    assert original is not None  # sanity: we replaced a real method

    seen: list[str] = []
    session.subscribe(lambda event: seen.append(type(event).__name__))
    await session.prompt("do the thing")

    assert seen.count("AgentStartEvent") == 1
    assert seen.count("AgentEndEvent") == 1
    # Ordering: the single end lands after the compaction pair, and the
    # continuation's turns sit between them.
    end_at = seen.index("AgentEndEvent")
    assert seen.index("CompactionEndEvent") < end_at
    assert seen.index("AgentStartEvent") < seen.index("CompactionStartEvent")
    assert seen.count("TurnStartEvent") == 2  # original turn + continuation
    assert len(stream.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("working_runs", "resumed"),
    [
        pytest.param(range(41), 40, id="every-run"),
        pytest.param((), 8, id="no-run"),
        pytest.param((0,), 8, id="opening-run-only"),
        pytest.param((3,), 3 + 8, id="third-resume-only"),
    ],
)
async def test_post_compaction_resumes_are_limited_only_while_nothing_is_done(
    tmp_path, monkeypatch, working_runs: Sequence[int], resumed: int
):
    """The resume cap counts resumes in a row that did no work themselves.

    Every run ends on a reply cut at the output limit and a compaction pass owes
    it a resume, 40 in all. Run 0 opens the user turn; run N is the Nth resume.
    Resumes that each execute a tool are one long job. Work done earlier in the
    turn restarts the count once and must not excuse the idle resumes after it.
    """
    executed: list[int] = []

    async def execute(tool_call_id, args, signal, on_update, context):
        executed.append(args["n"])
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="step", content=[TextContent(text="ok")]
        )

    tool = AgentTool(
        name="step",
        parameters={"type": "object", "properties": {"n": {"type": "integer"}}},
        execute=execute,
    )
    turns: list[list[Any]] = []
    for n in range(41):
        if n in working_runs:
            turns.append(
                [
                    StreamToolCallDelta(
                        index=0, id=f"c{n}", name="step", argument_delta=json.dumps({"n": n})
                    ),
                    StreamEndEvent(stop_reason="toolUse"),
                ]
            )
        turns.append([StreamTextDelta(delta=f"part {n}"), StreamEndEvent(stop_reason="length")])
    stream = ScriptedStream(turns)
    session = make_session(tmp_path, stream, tools=[tool], yolo=True)
    owed = 40

    async def fake_compact() -> None:
        nonlocal owed
        if owed:
            owed -= 1
            session._continuation_queue.append(Message.user("continue"))

    monkeypatch.setattr(session, "_maybe_compact", fake_compact)
    notices: list[str] = []
    session.subscribe(
        lambda event: notices.append(event.text) if isinstance(event, NoticeEvent) else None
    )
    await session.prompt("do the long job")

    assert executed == list(working_runs)
    assert len(stream.requests) == (resumed + 1) + len(working_runs)
    assert any("ontinuation" in text for text in notices) is (resumed < 40)
    await session.dispose()


@pytest.mark.asyncio
async def test_continuation_provider_usage_supersedes_compaction_estimate(tmp_path, monkeypatch):
    """Exercise the production boundary order: the first provider run ends,
    post-turn compaction stamps its estimate, and default auto-continuation runs
    the provider again before the one logical agent end is released. The later
    receipt must own occupancy; the estimate only bridges the gap between runs.
    """
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="first"),
                StreamEndEvent(
                    stop_reason="stop",
                    usage=Usage(input_tokens=590_400, context_tokens=590_400),
                ),
            ],
            [
                StreamTextDelta(delta="resumed"),
                StreamEndEvent(
                    stop_reason="stop",
                    usage=Usage(input_tokens=171_000, context_tokens=171_000),
                ),
            ],
        ]
    )
    session = make_session(tmp_path, stream)
    compactions = 0

    async def fake_compact() -> None:
        nonlocal compactions
        compactions += 1
        if compactions == 1:
            session._held_context_tokens = 131_100
            session._continuation_queue.append(Message.user("continue"))

    monkeypatch.setattr(session, "_maybe_compact", fake_compact)
    ends: list[AgentEndEvent] = []
    session.subscribe(
        lambda event: ends.append(event) if isinstance(event, AgentEndEvent) else None
    )

    await session.prompt("do the thing")

    assert len(stream.requests) == 2
    assert len(ends) == 1
    assert ends[0].context_tokens is None
    continuation = next(
        message
        for message in reversed(ends[0].messages)
        if isinstance(message, Message) and message.usage is not None
    )
    assert continuation.usage is not None
    assert continuation.usage.context_tokens == 171_000
    await session.dispose()


@pytest.mark.asyncio
async def test_post_compaction_readout_settles_once_and_never_resurrects(tmp_path, monkeypatch):
    """The desktop footer's bounce, as a frames series.

    After a post-turn compaction settles the occupancy, the next turn's tool
    calls must grow the reading from the settled level. The regression this
    pins: the tail refresh at a usage-bearing message end replayed the
    session's lagging ``_last_usage`` -- still the PRE-pass 404.9k until the
    first tool-batch boundary -- over the fresh receipt the event fold had
    just painted, so the reading alternated between the two scales (and
    repainted the pre-compaction count) at every boundary.

    Reproduced through the real event pipeline: a receipt ladder ramps past
    the trigger, a post-turn pass stamp settles ``tokens_after``, and the
    following tool-call turn's receipts are all post-pass. No frame after the
    settle may carry the pre-pass count, and the settled series must be
    non-decreasing.
    """
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="first"),
                StreamEndEvent(
                    stop_reason="stop",
                    usage=Usage(input_tokens=404_900, context_tokens=404_900),
                ),
            ],
            [
                StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta="{}"),
                StreamEndEvent(
                    stop_reason="toolUse",
                    usage=Usage(input_tokens=150_100, context_tokens=150_100),
                ),
            ],
            [
                StreamToolCallDelta(index=0, id="c2", name="echo", argument_delta="{}"),
                StreamEndEvent(
                    stop_reason="toolUse",
                    usage=Usage(input_tokens=150_400, context_tokens=150_400),
                ),
            ],
            [
                StreamTextDelta(delta="done"),
                StreamEndEvent(
                    stop_reason="stop",
                    usage=Usage(input_tokens=150_700, context_tokens=150_700),
                ),
            ],
        ]
    )
    session = make_session(tmp_path, stream, tools=[echo_tool([])])
    calls = {"n": 0}

    async def fake_compact() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            # The settled post-pass level a real pass stamps on the held end.
            session._held_context_tokens = 131_100

    monkeypatch.setattr(session, "_maybe_compact", fake_compact)

    store = session._frontend_state_store
    values: list[int] = []

    def watch(update) -> None:
        change = update.changes.get("context_tokens")
        if change is not None and (not values or values[-1] != change):
            values.append(int(change))

    session.subscribe_frontend(watch)

    await session.prompt("first question")
    await session.prompt("tool question")
    await session.dispose()

    settle = 131_100
    assert settle in values, f"the pass's stamped settle never painted: {values}"
    settled = values[values.index(settle) :]
    assert 404_900 not in settled, f"the pre-compaction count repainted after the settle: {values}"
    assert settled == sorted(settled), f"the settled readout did not grow monotonically: {values}"
    assert store.state.context_tokens == 150_700


@pytest.mark.asyncio
async def test_an_off_record_reading_keeps_the_settled_context_from_being_replayed_over(
    tmp_path,
):
    """Agent review round 1, R1-1: the aside path's third writer.

    An aside reads the live conversation off the record; its figures reach the
    store through the host's ``on_usage`` (``FrontendStateStore.accrue_usage``),
    which advances the store's occupancy and ``last_usage`` together. Before
    this test's fix the session's own reading stayed behind, so the next
    reconciliation refresh saw differing receipts and installed the session's
    stale pre-pass count — round 1 measured exactly that: settle 148.0k →
    aside 148.8k → both replay sites yield 404 900.
    """
    usage_aside = Usage(input_tokens=148_800, context_tokens=148_800, output_tokens=5)

    def aside_stream(request, signal):
        async def gen():
            yield StreamTextDelta(delta="sure")
            yield StreamUsageEvent(usage=usage_aside)
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    session = make_session(tmp_path, aside_stream)
    store = session._frontend_state_store
    stale = Usage(input_tokens=404_900, context_tokens=404_900)
    # The settled window a compaction pass leaves behind, with the PRE-pass
    # receipt still the store's `last_usage` basis and the session's reading
    # not yet caught up — the state the next refresh used to repair with the
    # wrong receipt.
    store.mutate(context_tokens=148_000, context_is_estimate=True, last_usage=stale)
    session._last_usage = stale

    assert await session.complete_aside([Message.user("what does this do?")]) == "sure"
    # The host charges the call (what the seams do with ``on_usage``).
    store.accrue_usage(session, usage_aside)

    # Both sides of the reconciliation hold the aside's reading...
    assert session._last_usage is not None
    assert session._last_usage.context_tokens == 148_800
    assert store.state.context_tokens == 148_800
    # ...so either replay site is a no-op rather than a resurrection.
    store.refresh_from_session(session)
    assert store.state.context_tokens == 148_800
    store.refresh_restored_usage(session)
    assert store.state.context_tokens == 148_800
    assert store.state.last_usage is not None
    assert store.state.last_usage.context_tokens == 148_800
    await session.dispose()


@pytest.mark.asyncio
async def test_a_mid_turn_pass_settles_once_and_the_run_continues_clean(tmp_path):
    """The mid-turn gate's settle, as a frames series (agent review round 1, R1-2).

    The pass that fires at a tool-batch boundary INSIDE a run settles the same
    way the post-turn one does, and the run then continues against the
    compacted window. The rig-only evidence showed the sequence
    (``03-series-midturn-after.log``); this pins it in CI through the real
    pipeline, with a real pass: the pre-pass count may never repaint after the
    settle, and the readings must grow monotonically from it.
    """
    padding = "detail " * 700
    stream = CompactionAwareStream(
        [
            [
                StreamTextDelta(delta=f"step one {padding}"),
                StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta="{}"),
                StreamEndEvent(
                    stop_reason="toolUse",
                    usage=Usage(input_tokens=100_000, context_tokens=100_000),
                ),
            ],
            [
                StreamTextDelta(delta=f"step two {padding}"),
                StreamToolCallDelta(index=0, id="c2", name="echo", argument_delta="{}"),
                StreamEndEvent(
                    stop_reason="toolUse",
                    usage=Usage(input_tokens=200_000, context_tokens=200_000),
                ),
            ],
            [
                StreamTextDelta(delta=f"step three {padding}"),
                StreamToolCallDelta(index=0, id="c3", name="echo", argument_delta="{}"),
                StreamEndEvent(
                    stop_reason="toolUse",
                    usage=Usage(input_tokens=300_000, context_tokens=300_000),
                ),
            ],
            [
                StreamToolCallDelta(index=0, id="c4", name="echo", argument_delta="{}"),
                StreamEndEvent(
                    stop_reason="toolUse",
                    usage=Usage(input_tokens=404_900, context_tokens=404_900),
                ),
            ],
            [
                StreamToolCallDelta(index=0, id="c5", name="echo", argument_delta="{}"),
                StreamEndEvent(
                    stop_reason="toolUse",
                    usage=Usage(input_tokens=150_100, context_tokens=150_100),
                ),
            ],
            [
                StreamTextDelta(delta="done"),
                StreamEndEvent(
                    stop_reason="stop",
                    usage=Usage(input_tokens=150_400, context_tokens=150_400),
                ),
            ],
        ]
    )
    session = make_session(
        tmp_path,
        stream,
        tools=[echo_tool([])],
        compaction_settings=CompactionSettings(
            keep_recent_tokens=40, threshold_tokens=400_000, strategy="context-full"
        ),
    )
    store = session._frontend_state_store
    values: list[int] = []

    def watch(update) -> None:
        change = update.changes.get("context_tokens")
        if change is not None and (not values or values[-1] != change):
            values.append(int(change))

    session.subscribe_frontend(watch)

    await session.prompt("go")
    await session.dispose()

    assert any(
        getattr(request, "purpose", "") == "compaction" for request in stream.requests
    ), "the real compaction pass never asked the summariser"
    cut = values.index(404_900)
    settled = values[cut + 1 :]
    assert settled and settled[0] < 404_900, f"the pass never settled the readout: {values}"
    assert 404_900 not in settled, f"the pre-pass count repainted mid-run: {values}"
    assert settled == sorted(settled), f"the settled readout did not grow monotonically: {values}"
    assert values[-1] == 150_400, f"the tail receipt never painted: {values}"
    assert store.state.context_tokens == 150_400


@pytest.mark.asyncio
async def test_the_auto_continuation_prompt_is_never_announced_as_user(tmp_path, monkeypatch):
    """The post-compaction continuation is harness chrome, not the user's words.

    `_run_turn` announces every user Message with a MessageStartEvent so other
    front ends can paint it — but the auto-continuation prompt is queued by
    the session itself, and painting "context was just compacted" as a user
    row on every surface would stack chrome rows for prompts the human never
    typed. The gate is at the emit point, so deleting it must fail this test
    even though the continuation still reaches the model either way.
    """
    from local_operator.session.session import _CONTINUATION_PROMPT

    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="first"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="resumed"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)

    calls = {"n": 0}

    async def fake_compact() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            session._continuation_queue.append(Message.user(_CONTINUATION_PROMPT))

    monkeypatch.setattr(session, "_maybe_compact", fake_compact)

    user_announcements: list[str] = []

    def watch(event) -> None:
        if isinstance(event, MessageStartEvent) and getattr(event.message, "role", None) == "user":
            user_announcements.append(getattr(event.message, "text", ""))

    session.subscribe(watch)
    await session.prompt("do the thing")

    # The prompt itself is announced; the continuation is not.
    assert user_announcements == ["do the thing"]
    # And the continuation still reached the model.
    assert len(stream.requests) == 2
    await session.dispose()


@pytest.mark.asyncio
async def test_aborted_run_end_is_never_held(tmp_path, monkeypatch):
    """An aborted run is a real boundary: it must surface immediately rather
    than waiting on a compaction pass that may never queue a continuation."""
    stream = ScriptedStream([[StreamTextDelta(delta="x"), StreamEndEvent(stop_reason="aborted")]])
    session = make_session(tmp_path, stream)

    async def no_compact() -> None:
        return None

    monkeypatch.setattr(session, "_maybe_compact", no_compact)
    ends: list[AgentEndEvent] = []
    session.subscribe(
        lambda event: ends.append(event) if isinstance(event, AgentEndEvent) else None
    )
    await session.prompt("go")
    assert len(ends) == 1
    assert ends[0].aborted is True
    await session.dispose()


@pytest.mark.asyncio
async def test_session_merges_capability_tools_into_inventory(tmp_path):
    """task/wait/jobs (and wake) are gated on the session's OWN capabilities
    (subagent_launcher/jobs/wake_scheduler), which the factory context lacks.
    A session must merge them at construction so the model can delegate even
    when the factory inventory was built without the engine (reproduced live:
    144 requests and 4M input tokens with zero task calls because task was
    never advertised)."""
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    names = [t.name for t in session._tools]
    assert "task" in names, f"task tool missing from inventory: {names}"
    assert "wait" in names
    assert "jobs" in names
    # The merge replaced/added without duplicating existing tools.
    assert len(names) == len(set(names))
    # And the merged tools are the createIf ones, wired to this session.
    task_tool = next((t for t in session._tools if t.name == "task"), None)
    assert task_tool is not None
    assert task_tool.name == "task"
    await session.dispose()


class TestMeasurePreloadedContext:
    """What a session is already carrying before the user has typed.

    The status line's only source used to be a provider's ``prompt_tokens``,
    which does not exist until a turn completes — so a session opened with a
    large tool inventory read as empty at the exact moment it was most loaded.
    """

    @pytest.mark.asyncio
    async def test_counts_system_blocks_and_tool_schemas(self, tmp_path) -> None:
        executed: list[str] = []
        session = make_session(
            tmp_path,
            ScriptedStream([]),
            tools=[echo_tool(executed)],
            system_blocks_provider=lambda: ["a system prompt", "an environment block"],
        )
        try:
            total = await session.measure_preloaded_context()

            blocks_only = make_session(
                tmp_path / "b",
                ScriptedStream([]),
                tools=[],
                system_blocks_provider=lambda: ["a system prompt", "an environment block"],
            )
            try:
                without_tools = await blocks_only.measure_preloaded_context()
            finally:
                await blocks_only.dispose()

            assert without_tools > 0, "system blocks alone must count for something"
            assert total > without_tools, "the tool schema is context too"
        finally:
            await session.dispose()

    @pytest.mark.asyncio
    async def test_an_async_blocks_provider_is_awaited(self, tmp_path) -> None:
        """The real provider is a coroutine (it builds the skills index)."""

        async def blocks() -> list[str]:
            return ["resolved asynchronously"]

        session = make_session(tmp_path, ScriptedStream([]), system_blocks_provider=blocks)
        try:
            assert await session.measure_preloaded_context() > 0
        finally:
            await session.dispose()

    @pytest.mark.asyncio
    async def test_it_tracks_a_tool_inventory_that_grows(self, tmp_path) -> None:
        """MCP servers connect AFTER boot, and their schemas are the big term.

        A measurement taken once at boot would understate the context for the
        rest of the session, so the figure must follow ``refresh_tools``. The
        new set is the incumbent PLUS the arrivals, which is what the manager
        hands over — ``refresh_tools`` replaces rather than appends.
        """
        executed: list[str] = []
        session = make_session(tmp_path, ScriptedStream([]), system_blocks_provider=lambda: ["sys"])
        try:
            before = await session.measure_preloaded_context()
            arrivals = [echo_tool(executed, name=f"mcp_{i}") for i in range(12)]
            session.refresh_tools([*session._tools, *arrivals])
            after = await session.measure_preloaded_context()
            assert after > before
        finally:
            await session.dispose()

    @pytest.mark.asyncio
    async def test_an_empty_context_reports_zero(self, tmp_path) -> None:
        """Zero must stay reachable: the segment renders nothing for it, and a
        host with no system prompt and no tools genuinely has nothing loaded.

        The inventory is emptied through ``refresh_tools`` because construction
        merges this session's own capability tools in regardless of what the
        caller passed.
        """
        session = make_session(
            tmp_path, ScriptedStream([]), tools=[], system_blocks_provider=lambda: []
        )
        try:
            session.refresh_tools([])
            assert await session.measure_preloaded_context() == 0
        finally:
            await session.dispose()


class TestMeasurementCosts:
    """The two costs a pre-turn status readout must not incur.

    Both were live defects: the measurement loaded tiktoken (~43.6 MB RSS, and
    a NETWORK fetch of the BPE ranks on a cold cache) and ran its counting on
    the caller's event loop — on the very boot path a sibling change cleared of
    a 700 ms freeze.
    """

    @pytest.mark.asyncio
    async def test_it_never_loads_the_tokenizer(self, tmp_path, monkeypatch) -> None:
        from local_operator.compaction import tokens as tokens_mod

        def _boom(*_args, **_kwargs):
            raise AssertionError("the boot measurement must not load tiktoken")

        monkeypatch.setattr(tokens_mod, "_get_encoding", _boom)
        monkeypatch.setattr(tokens_mod, "_get_model_encoding", _boom)

        executed: list[str] = []
        session = make_session(
            tmp_path,
            ScriptedStream([]),
            tools=[echo_tool(executed)],
            system_blocks_provider=lambda: ["a system prompt " * 200],
        )
        try:
            assert await session.measure_preloaded_context() > 0
        finally:
            await session.dispose()

    @pytest.mark.asyncio
    async def test_everything_that_scales_leaves_the_event_loop(
        self, tmp_path, monkeypatch
    ) -> None:
        """Not "it is fast enough": the inventory is unbounded, so the work has
        to leave the loop rather than merely be small today.

        Both halves are checked, because an earlier version passed a
        counting-only version of this test while leaving ~97% of the CPU work
        on the pump: it serialized every tool schema with ``json.dumps`` to
        BUILD the list, then crossed to the thread only to add up
        ``len(text) // 4``. The term that grows with the inventory was the one
        that stayed, and the hop cost more than it carried.
        """
        import json as json_mod
        import threading

        from local_operator.compaction import tokens as tokens_mod
        from local_operator.session import session as session_mod

        loop_thread = threading.get_ident()
        counted: list[int] = []
        dumped: list[int] = []
        real_count = tokens_mod.approx_text_tokens
        real_dumps = json_mod.dumps

        def count_spy(text: str) -> int:
            counted.append(threading.get_ident())
            return real_count(text)

        def dumps_spy(*args, **kwargs):
            dumped.append(threading.get_ident())
            return real_dumps(*args, **kwargs)

        monkeypatch.setattr(session_mod, "approx_text_tokens", count_spy)
        monkeypatch.setattr(session_mod.json, "dumps", dumps_spy)

        executed: list[str] = []
        session = make_session(
            tmp_path,
            ScriptedStream([]),
            tools=[echo_tool(executed, name=f"t{i}") for i in range(6)],
            system_blocks_provider=lambda: ["sys"],
        )
        try:
            await session.measure_preloaded_context()
        finally:
            await session.dispose()

        assert counted, "nothing was counted"
        assert dumped, "no schema was serialized — the test tools lost their parameters"
        assert loop_thread not in counted, "counting ran on the caller's loop"
        assert loop_thread not in dumped, "schema serialization ran on the caller's loop"

    @pytest.mark.asyncio
    async def test_a_tool_swap_mid_measurement_cannot_race(self, tmp_path) -> None:
        """The inventory is snapshotted before the thread hop, so an MCP
        refresh landing mid-measurement cannot mutate the list being walked."""
        executed: list[str] = []
        session = make_session(
            tmp_path,
            ScriptedStream([]),
            tools=[echo_tool(executed, name=f"t{i}") for i in range(8)],
            system_blocks_provider=lambda: ["sys"],
        )
        try:
            task = asyncio.create_task(session.measure_preloaded_context())
            await asyncio.sleep(0)
            session.refresh_tools([])
            assert await task > 0
        finally:
            await session.dispose()


class PoisonedThenFine:
    """Raises the provider's image refusal on the first call, then behaves.

    Models the reported failure exactly: the block is in HISTORY, so the
    refusal is not tied to what the user just typed and recurs on every
    request until something stops sending it.
    """

    #: Overridable so a subclass can pin a DIFFERENT provider wording against
    #: the same end-to-end path. The predicate's own tests cover the strings;
    #: what this class covers is the session actually recovering, which is the
    #: part that was broken.
    refusal = "Could not process image"
    #: Overridable for the same reason: OpenRouter's modality refusal is a 404.
    status = 400

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []
        self.calls = 0

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)
        self.calls += 1
        first = self.calls == 1
        refusal = self.refusal
        status = self.status

        async def gen():
            if first:
                raise ProviderError(status, refusal)
            yield StreamTextDelta(delta="ok")
            yield StreamEndEvent(stop_reason="endTurn")

        return gen()


class RefusedForTooManyImages(PoisonedThenFine):
    """The many-image dimension refusal, which is the one seen in the wild.

    Distinct from a malformed block in how it ARRIVES: nothing about the image
    changed and no request was malformed. The conversation simply grew past
    twenty images, at which point the provider applies a stricter 2000-pixel
    per-image limit and refuses a frame it had accepted for a hundred turns.
    """

    refusal = (
        "messages.0.content.2.image.source.base64.data: At least one of the image "
        "dimensions exceed max allowed size for many-image requests: 2000 pixels"
    )


def _image_blocks(request: ChatRequest) -> int:
    return sum(
        isinstance(block, ImageContent) for message in request.messages for block in message.content
    )


@pytest.mark.asyncio
async def test_an_image_the_provider_refuses_does_not_brick_the_session(tmp_path):
    """The reported bug: every turn after the refusal failed identically.

    An image block lives in the conversation history, so once the provider
    starts refusing it, the next request sends it again and gets the same 400 —
    and so does the one after that, and so does ``/compact``, which has to send
    the history in order to summarise it. The session could only be abandoned.

    Not preventable on our side: providers accept the same bytes for hours and
    then start refusing them (anthropics/claude-code#50708), so the client
    cannot validate its way out. It can only notice and stop.
    """
    stream = PoisonedThenFine()
    session = make_session(tmp_path, stream)
    await session.seed_history(
        [
            Message(
                role="user",
                content=[TextContent(text="look at this"), ImageContent(data="Zm9v")],
            )
        ]
    )

    await session.prompt("does it work")
    assert stream.calls == 1
    assert _image_blocks(stream.requests[0]) == 1, "the poisoned block was sent, as it must be"
    assert session._images_rejected, "the refusal was not recognised"

    # The whole point: the NEXT turn goes through.
    await session.prompt("try again")
    assert stream.calls == 2
    assert _image_blocks(stream.requests[1]) == 0, "the session is still sending the bad image"
    sent = [
        block.text
        for message in stream.requests[1].messages
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert "look at this" in sent, "the surrounding turn was dropped along with the image"
    assert IMAGE_DROPPED_NOTICE in sent, "the model was left with a silent hole"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_many_image_dimension_refusal_also_unbricks_the_session(tmp_path):
    """The refusal that wedged a real session on 2026-08-18.

    The degrade recognised several provider wordings and not this one, so the
    session answered every prompt — and every ``/compact``, which has to send
    the history in order to summarise it — with the same 400 until it was
    abandoned. The composer no longer attaches an image that can trip the
    2000-pixel many-image limit, but this backstop still has to hold: history
    written by an OLDER build already contains such blocks, and a resumed
    session replays them.
    """
    stream = RefusedForTooManyImages()
    session = make_session(tmp_path, stream)
    await session.seed_history(
        [
            Message(
                role="user",
                content=[TextContent(text="look at this"), ImageContent(data="Zm9v")],
            )
        ]
    )

    await session.prompt("does it work")
    assert session._images_rejected, "the many-image refusal was not recognised"

    await session.prompt("try again")
    assert stream.calls == 2
    assert _image_blocks(stream.requests[1]) == 0, "the session is still sending the bad image"
    await session.dispose()


_MODALITY_REFUSALS = [
    pytest.param(404, "No endpoints found that support image input", id="openrouter-404"),
    pytest.param(
        422,
        "Failed to deserialize the JSON body into the target type: messages[0]: "
        "unknown variant `image_url`, expected `text`",
        id="deepseek-422",
    ),
    pytest.param(
        400,
        "Invalid content type. image_url is only supported by certain models.",
        id="openai-compat-400",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("status, refusal", _MODALITY_REFUSALS)
async def test_a_text_only_model_refusing_images_unbricks_the_session(tmp_path, status, refusal):
    """PR #3071 M1/Q1: a model nothing described is now sent images, so a
    text-only endpoint behind one answers with a MODALITY refusal. The session
    must recognise it the way it recognises a bad block: the discovering turn
    fails (as the block-refusal path does — no in-turn retry), the sticky strip
    engages, the user is told once, and every later turn succeeds without the
    image. Before the markers, every turn failed and re-sent the image."""

    class Refusing(PoisonedThenFine):
        pass

    Refusing.status = status
    Refusing.refusal = refusal
    stream = Refusing()
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    await session.seed_history(
        [
            Message(
                role="user", content=[TextContent(text="look at this"), ImageContent(data="Zm9v")]
            )
        ]
    )

    await session.prompt("one")
    assert _image_blocks(stream.requests[0]) == 1
    assert session._images_rejected, "the modality refusal was not recognised"

    await session.prompt("two")
    await session.prompt("three")
    assert stream.calls == 3, "a later turn failed again"
    assert [_image_blocks(request) for request in stream.requests[1:]] == [0, 0]
    rejected = [
        event
        for event in events
        if isinstance(event, NoticeEvent) and event.code == "tui.notices.image_rejected_history"
    ]
    assert len(rejected) == 1, "the strip must be announced exactly once"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_modality_strip_lifts_on_a_switch_to_another_model(tmp_path):
    """The refusal is about the MODEL, not the block, so its strip is scoped
    like the count strip: a switch onto a vision model sees the images again
    instead of staying blind for the rest of the session."""

    class Refusing(PoisonedThenFine):
        status = 404
        refusal = "No endpoints found that support image input"

    stream = Refusing()
    session = make_session(tmp_path, stream)
    await session.seed_history(
        [
            Message(
                role="user", content=[TextContent(text="look at this"), ImageContent(data="Zm9v")]
            )
        ]
    )
    await session.prompt("one")
    assert session._images_rejected

    session.set_model(ModelSpec(provider="test", model_id="vision", context_window=100_000))
    await session.prompt("two")
    assert _image_blocks(stream.requests[-1]) == 1, "the switch did not lift the model-scoped strip"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_block_refusal_strip_survives_a_switch(tmp_path):
    """Control for the test above: a POISONED block stays stripped on any model."""
    stream = PoisonedThenFine()
    session = make_session(tmp_path, stream)
    await session.seed_history(
        [
            Message(
                role="user", content=[TextContent(text="look at this"), ImageContent(data="Zm9v")]
            )
        ]
    )
    await session.prompt("one")
    session.set_model(ModelSpec(provider="test", model_id="vision", context_window=100_000))
    await session.prompt("two")
    assert _image_blocks(stream.requests[-1]) == 0
    await session.dispose()


@pytest.mark.asyncio
async def test_an_ordinary_failure_leaves_images_alone(tmp_path):
    """The degrade is permanent and invisible, so it must not fire on weather.

    A 5xx or an unrelated 400 has nothing to do with the images, and stripping
    them would quietly cost the model every screenshot for the rest of the
    session.
    """

    class AlwaysDown:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            self.requests.append(request)

            async def gen():
                raise ProviderError(503, "upstream connect error")
                yield  # pragma: no cover - generator shape only

            return gen()

    stream = AlwaysDown()
    session = make_session(tmp_path, stream)
    await session.seed_history(
        [Message(role="user", content=[TextContent(text="hi"), ImageContent(data="Zm9v")])]
    )
    await session.prompt("go")
    assert not session._images_rejected
    assert _image_blocks(stream.requests[0]) == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_switching_to_a_text_only_model_omits_images_from_context(tmp_path):
    """The reported failure: a session with screenshots in its history was
    switched onto a model that cannot receive images, and every turn died with
    the provider's no-image-endpoint refusal until the session was abandoned.

    The render now omits the blocks for a model whose spec says
    ``supports_images=False`` — proactively, not after a wasted 4xx — and the
    switch announces WHY the model no longer sees the images. And because the
    omission reads the CURRENT spec, switching back to a vision model restores
    the images on the very next request: the transcript was never touched.
    """
    stream = ScriptedStream(
        [[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")] for _ in range(2)]
    )
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    await session.seed_history(
        [
            Message(
                role="user",
                content=[TextContent(text="look at this"), ImageContent(data="Zm9v")],
            )
        ]
    )

    session.set_model(TEXT_ONLY_MODEL)

    await session.prompt("what was in the image?")
    # The announcement rides the first render that strips the blocks, so it
    # lands right after the turn that triggered it.
    await wait_for(lambda: any(isinstance(event, NoticeEvent) for event in events))
    request = stream.requests[-1]
    assert _image_blocks(request) == 0, "the text-only model was sent the image"
    sent = [
        block.text
        for message in request.messages
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert IMAGE_OMITTED_TEXT_ONLY_NOTICE in sent, "the model was left with a silent hole"
    assert not session._images_rejected, "a capability switch must not trip the sticky degrade"
    notices = [event for event in events if isinstance(event, NoticeEvent)]
    assert any(
        "Text Only Test" in event.text and "does not accept images" in event.text
        for event in notices
    ), "the switch did not explain the omission"

    # Switching back to a vision model restores the images: the omission was
    # never written into the transcript.
    session.set_model(MODEL)
    await session.prompt("and now?")
    assert _image_blocks(stream.requests[-1]) == 1, "the restore did not put the image back"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_text_only_omission_notice_fires_exactly_once(tmp_path):
    """The announcement is latched: the render runs on every provider call, so
    an unlatched notice would repaint the same warning on every turn until the
    user learns to ignore it. One explanation per session is the contract."""
    stream = ScriptedStream(
        [[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")] for _ in range(2)]
    )
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    await session.seed_history(
        [Message(role="user", content=[TextContent(text="look"), ImageContent(data="Zm9v")])]
    )

    session.set_model(TEXT_ONLY_MODEL)
    await session.prompt("one")
    await session.prompt("two")
    notices = [event for event in events if isinstance(event, NoticeEvent)]
    assert len(notices) == 1, f"the omission was announced {len(notices)} times"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_new_attachment_on_a_text_only_model_is_announced(tmp_path):
    """A screenshot pasted AFTER the switch must not vanish silently: the
    first render that carries it posts the omission notice, so the transcript
    answers "where did my image go" right under the prompt that cites it
    (design review round 1, D2)."""
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)

    session.set_model(TEXT_ONLY_MODEL)
    # No images yet: the latch stays unset, so the switch itself is quiet.
    assert session._text_only_omission_announced is False
    assert [event for event in events if isinstance(event, NoticeEvent)] == []

    await session.prompt("look at this", [ImageContent(data="Zm9v")])
    assert _image_blocks(stream.requests[-1]) == 0
    notices = [event for event in events if isinstance(event, NoticeEvent)]
    assert len(notices) == 1 and "does not accept images" in notices[0].text
    await session.dispose()


@pytest.mark.asyncio
async def test_switching_to_a_text_only_model_without_images_stays_quiet(tmp_path):
    """The notice answers "where did my screenshots go"; a text-only
    conversation has nothing to omit, so the switch must not apologise for
    images nobody sent — that would be noise on every drop to a cheaper model.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)

    session.set_model(TEXT_ONLY_MODEL)
    # No images in the history: the latch stays unset and nothing is posted.
    # Asserting the latch directly is deterministic where sleeping and counting
    # notices only proves a negative (agent review round 1, NIT 1).
    assert session._text_only_omission_announced is False
    assert [event for event in events if isinstance(event, NoticeEvent)] == []
    await session.dispose()


@pytest.mark.asyncio
async def test_a_text_only_model_from_the_start_never_receives_images(tmp_path):
    """A session BOOTED on a text-only model with a replayed vision history
    (a resume of a session that ran on a vision model) omits the blocks from
    its very first request — no switch and no refusal needed — and the
    announcement still lands: the render-latch notice covers the boot path
    the switch-only notice left silent (design review round 1, D1)."""
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    transcript = Transcript(tmp_path / "sess")
    session = Session(
        model=TEXT_ONLY_MODEL,
        stream_fn=stream,
        tools=[],
        transcript=transcript,
        system_blocks_provider=lambda: ["stable", "env"],
    )
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    await session.seed_history(
        [Message(role="user", content=[TextContent(text="hi"), ImageContent(data="Zm9v")])]
    )
    await session.prompt("go")
    assert _image_blocks(stream.requests[0]) == 0
    await wait_for(lambda: any(isinstance(event, NoticeEvent) for event in events))
    await session.dispose()


@pytest.mark.asyncio
async def test_compaction_on_a_text_only_model_keeps_images_in_the_live_context(
    tmp_path, monkeypatch
):
    """A compaction committed while on a text-only model must NOT bake the
    omission into the live context (agent review round 1, MAJOR 1).

    The summary request is stripped (the text-only model cannot take images),
    but the KEPT window is rebuilt from the unstripped render, so switching
    back to a vision model afterwards still restores the screenshots for the
    kept messages — the non-sticky contract holds across a compaction."""
    from pydantic import BaseModel, Field

    class CompactionSettings(BaseModel):
        enabled: bool = True
        reserve_tokens: int = 16384
        keep_recent_tokens: int = 20000
        threshold_percent: float = 0.80
        threshold_tokens: int = Field(default=600_000)
        auto_continue: bool = False
        mid_turn_enabled: bool = False

    compacted = {"done": False}
    summary_requests: list[list[Message]] = []

    def estimate_messages_tokens(messages):
        return 5_000 if compacted["done"] else 90_000

    def messages_tokens_upper_bound(messages):
        return 5_500 if compacted["done"] else 95_000

    fake_api = types.ModuleType("local_operator.compaction.api")
    setattr(fake_api, "CompactionSettings", CompactionSettings)
    setattr(fake_api, "MAX_SUMMARY_TOKENS", 16384)
    setattr(
        fake_api,
        "prune_tool_outputs",
        lambda messages, now_ts, last, **kw: (list(messages), False),
    )
    setattr(fake_api, "estimate_messages_tokens", estimate_messages_tokens)
    setattr(fake_api, "messages_tokens_upper_bound", messages_tokens_upper_bound)
    setattr(
        fake_api, "compaction_context_tokens", lambda provider, local: max(provider or 0, local)
    )
    # Cut after the FIRST entry: it is summarized away (and its image must
    # NOT reach the summary request), while the second image-bearing message
    # lands in the KEPT window — exactly the blocks the strip would have
    # baked out of the live context.
    setattr(fake_api, "find_cut_point", lambda messages, keep: 1)
    setattr(
        fake_api,
        "resolve_threshold_tokens",
        lambda window, settings: min(int(window * 0.8), 600_000),
    )
    setattr(fake_api, "RECOVERY_BAND", 0.8)
    setattr(
        fake_api,
        "should_compact",
        lambda ctx_tokens, window, settings: ctx_tokens
        > fake_api.resolve_threshold_tokens(window, settings),
    )

    async def summarize(messages, complete_fn):
        compacted["done"] = True
        summary_requests.append(list(messages))
        return "SUMMARY"

    setattr(fake_api, "summarize_messages", summarize)

    fake_pkg = types.ModuleType("local_operator.compaction")
    setattr(fake_pkg, "api", fake_api)
    monkeypatch.setitem(sys.modules, "local_operator.compaction", fake_pkg)
    monkeypatch.setitem(sys.modules, "local_operator.compaction.api", fake_api)
    monkeypatch.setitem(
        sys.modules,
        "local_operator.compaction.thresholds",
        types.ModuleType("local_operator.compaction.thresholds"),
    )
    monkeypatch.setitem(
        sys.modules,
        "local_operator.compaction.snapcompact",
        types.ModuleType("local_operator.compaction.snapcompact"),
    )

    stream = ScriptedStream(
        [[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")] for _ in range(2)]
    )
    session = make_session(tmp_path, stream, compaction_settings=CompactionSettings())
    await session.seed_history(
        [
            Message(
                role="user",
                content=[TextContent(text="first shot"), ImageContent(data="Zm9v")],
            ),
            Message(
                role="user",
                content=[TextContent(text="second shot"), ImageContent(data="Zm9v")],
            ),
        ]
    )
    session.set_model(TEXT_ONLY_MODEL)

    await session.prompt("go")
    # The pass ran and its summary request carried no image blocks.
    assert compacted["done"]
    assert summary_requests
    assert not any(
        isinstance(block, ImageContent)
        for message in summary_requests[0]
        for block in message.content
    ), "the summary request was sent images the model cannot take"

    # The kept window in the LIVE context still holds the image block...
    kept_images = [
        block
        for message in session._context.messages
        if isinstance(message, Message)
        for block in message.content
        if isinstance(block, ImageContent)
    ]
    assert kept_images, "the compaction baked the omission into the live context"
    # ...so switching back to a vision model restores it on the wire.
    session.set_model(MODEL)
    await session.prompt("again")
    assert _image_blocks(stream.requests[-1]) == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_mid_turn_compaction_at_continuing_boundary(tmp_path, monkeypatch):
    """A tool-loop run that crosses the threshold mid-run compacts at the safe
    boundary — after the tool batch lands, before the next model call — inside
    the run's event boundary, and the next model call sees the compacted
    context. Post-run persistence must not resurrect what the pass summarized:
    the loop prunes its run accumulator to the replacement's survivors, so the
    transcript after the compaction entry holds only surviving run messages."""
    from pydantic import BaseModel, Field

    class CompactionSettings(BaseModel):
        enabled: bool = True
        reserve_tokens: int = 16384
        keep_recent_tokens: int = 20000
        threshold_percent: float = 0.80
        threshold_tokens: int = Field(default=600_000)
        auto_continue: bool = False
        mid_turn_enabled: bool = True

    compacted = {"done": False}

    def estimate_messages_tokens(messages):
        return 5_000 if compacted["done"] else 90_000

    def messages_tokens_upper_bound(messages):
        return 5_500 if compacted["done"] else 95_000

    def prune_tool_outputs(messages, now_ts, last_activity_ts, **kwargs):
        return list(messages), False

    fake_api = types.ModuleType("local_operator.compaction.api")
    setattr(fake_api, "CompactionSettings", CompactionSettings)
    setattr(fake_api, "MAX_SUMMARY_TOKENS", 16384)
    setattr(fake_api, "prune_tool_outputs", prune_tool_outputs)
    setattr(fake_api, "estimate_messages_tokens", estimate_messages_tokens)
    setattr(fake_api, "messages_tokens_upper_bound", messages_tokens_upper_bound)
    setattr(
        fake_api, "compaction_context_tokens", lambda provider, local: max(provider or 0, local)
    )
    # Cut before the run's user prompt: kept = [user, assistant, tool result].
    # The user prompt is a transcript entry (appended pre-run), so the cut is
    # replayable; a cut into run-produced-only history is refused by design.
    setattr(fake_api, "find_cut_point", lambda messages, keep: 3)
    setattr(
        fake_api,
        "resolve_threshold_tokens",
        lambda window, settings: min(int(window * 0.8), 600_000),
    )
    setattr(fake_api, "RECOVERY_BAND", 0.8)
    setattr(
        fake_api,
        "should_compact",
        lambda ctx_tokens, window, settings: ctx_tokens
        > fake_api.resolve_threshold_tokens(window, settings),
    )

    async def summarize(
        messages: Sequence[Message | CustomMessage],
        complete_fn: Callable[[str, str], Awaitable[str]],
    ) -> str:
        compacted["done"] = True
        summary = await complete_fn("sys", "summarize this")
        return f"SUMMARY({summary})"

    setattr(fake_api, "summarize_messages", summarize)

    fake_pkg = types.ModuleType("local_operator.compaction")
    setattr(fake_pkg, "api", fake_api)
    monkeypatch.setitem(sys.modules, "local_operator.compaction", fake_pkg)
    monkeypatch.setitem(sys.modules, "local_operator.compaction.api", fake_api)
    fake_thresholds = types.ModuleType("local_operator.compaction.thresholds")
    monkeypatch.setitem(sys.modules, "local_operator.compaction.thresholds", fake_thresholds)
    fake_snap = types.ModuleType("local_operator.compaction.snapcompact")
    monkeypatch.setitem(sys.modules, "local_operator.compaction.snapcompact", fake_snap)

    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="working"),
                StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta='{"text":"x"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            # The mid-run one-shot summary call.
            [StreamTextDelta(delta="compressed"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(
        tmp_path, stream, tools=[echo_tool(executed)], compaction_settings=CompactionSettings()
    )
    events: list[AgentEvent] = []
    session.subscribe(events.append)

    # Prime persisted + live history so the cut lands on a replayable entry:
    # three older user turns exist in both the transcript and the context.
    primed = [Message.user(f"earlier {i}") for i in range(3)]
    for message in primed:
        await session._transcript.append_message(message)
    session._context.messages.extend(primed)

    await session.prompt("go")

    assert executed == ["echo"]

    # Compaction events fired with the mid-turn reason, INSIDE the run
    # boundary (between agent_start and agent_end — the streaming contract's
    # SC-4 pairing rule).
    kinds = [(type(e).__name__, getattr(e, "reason", None)) for e in events]
    assert ("CompactionStartEvent", "mid-turn") in kinds
    start_idx = next(i for i, e in enumerate(events) if isinstance(e, AgentStartEvent))
    end_idx = next(i for i, e in enumerate(events) if isinstance(e, AgentEndEvent))
    compact_idx = next(i for i, e in enumerate(events) if isinstance(e, CompactionStartEvent))
    assert start_idx < compact_idx < end_idx

    # Exactly one compaction ran: the post-turn pass found the compacted
    # context below threshold and refused.
    compactions = [e for e in session._transcript.entries() if e.type == "compaction"]
    assert len(compactions) == 1
    assert compactions[0].payload["summary"] == "SUMMARY(compressed)"

    # Context rebuilt: marker + kept window (user, assistant, tool result)
    # plus the final assistant turn the loop went on to produce after the
    # compaction — the whole point of compacting mid-run instead of failing.
    assert len(session._context.messages) == 5
    marker = session._context.messages[0]
    assert isinstance(marker, CustomMessage)
    assert marker.custom_type == "compaction_summary"

    # The next model call saw the compacted context: the rendered marker
    # (a user message carrying the summary) leads the request.
    third = stream.requests[2]
    assert "SUMMARY(compressed)" in third.messages[0].text

    # No resurrection and no duplication. The mid-turn gate flushes the run's
    # messages BEFORE it cuts (the cut target has to be a persisted entry), so
    # surviving run messages legitimately sit on either side of the compaction
    # entry and counting the tail is no longer the question. What must hold is
    # the property that count stood in for: every message is stored exactly
    # once, and replaying the transcript reproduces the live context — the
    # summarized history does not come back, and the kept window is not lost.
    entries = session._transcript.entries()
    message_ids = [e.id for e in entries if e.type == "message"]
    assert len(message_ids) == len(set(message_ids)), "a message was persisted twice"

    replayed = Transcript(session._transcript.directory).build_llm_history()
    assert [
        (getattr(m, "role", None) or getattr(m, "custom_type", None), getattr(m, "text", ""))
        for m in replayed
    ] == [
        (getattr(m, "role", None) or getattr(m, "custom_type", None), getattr(m, "text", ""))
        for m in session._context.messages
    ]

    await session.dispose()


@pytest.mark.asyncio
async def test_mid_turn_compaction_disabled_by_setting(tmp_path, monkeypatch):
    """``mid_turn_enabled=False`` restores the old posture exactly: the
    boundary hook is a no-op and only the post-turn pass compacts."""
    from pydantic import BaseModel, Field

    class CompactionSettings(BaseModel):
        enabled: bool = True
        reserve_tokens: int = 16384
        keep_recent_tokens: int = 20000
        threshold_percent: float = 0.80
        threshold_tokens: int = Field(default=600_000)
        auto_continue: bool = False
        mid_turn_enabled: bool = False

    def prune_tool_outputs(messages, now_ts, last_activity_ts, **kwargs):
        return list(messages), False

    fake_api = types.ModuleType("local_operator.compaction.api")
    setattr(fake_api, "CompactionSettings", CompactionSettings)
    setattr(fake_api, "MAX_SUMMARY_TOKENS", 16384)
    setattr(fake_api, "prune_tool_outputs", prune_tool_outputs)
    setattr(fake_api, "estimate_messages_tokens", lambda messages: 90_000)
    setattr(fake_api, "messages_tokens_upper_bound", lambda messages: 95_000)
    setattr(
        fake_api, "compaction_context_tokens", lambda provider, local: max(provider or 0, local)
    )
    setattr(fake_api, "find_cut_point", lambda messages, keep: 0)
    setattr(
        fake_api,
        "resolve_threshold_tokens",
        lambda window, settings: min(int(window * 0.8), 600_000),
    )
    setattr(fake_api, "RECOVERY_BAND", 0.8)
    setattr(
        fake_api,
        "should_compact",
        lambda ctx_tokens, window, settings: ctx_tokens
        > fake_api.resolve_threshold_tokens(window, settings),
    )

    async def summarize(
        messages: Sequence[Message | CustomMessage],
        complete_fn: Callable[[str, str], Awaitable[str]],
    ) -> str:
        return "SUMMARY(post-turn)"

    setattr(fake_api, "summarize_messages", summarize)

    fake_pkg = types.ModuleType("local_operator.compaction")
    setattr(fake_pkg, "api", fake_api)
    monkeypatch.setitem(sys.modules, "local_operator.compaction", fake_pkg)
    monkeypatch.setitem(sys.modules, "local_operator.compaction.api", fake_api)
    fake_thresholds = types.ModuleType("local_operator.compaction.thresholds")
    monkeypatch.setitem(sys.modules, "local_operator.compaction.thresholds", fake_thresholds)
    fake_snap = types.ModuleType("local_operator.compaction.snapcompact")
    monkeypatch.setitem(sys.modules, "local_operator.compaction.snapcompact", fake_snap)

    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta='{"text":"x"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(
        tmp_path, stream, tools=[echo_tool(executed)], compaction_settings=CompactionSettings()
    )
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    await session.prompt("go")

    reasons = [
        getattr(e, "reason", None)
        for e in events
        if isinstance(e, (CompactionStartEvent, CompactionEndEvent))
    ]
    # No mid-turn pass; the single pass (if any) is the post-turn one.
    assert "mid-turn" not in reasons
    compactions = [e for e in session._transcript.entries() if e.type == "compaction"]
    assert len(compactions) <= 1
    await session.dispose()


@pytest.mark.asyncio
async def test_context_hint_advances_with_each_call_receipt_even_with_mid_turn_compaction_off(
    tmp_path,
):
    """The prompt-cache TTL hint moves with ``_last_usage`` at each completed
    call's own message end, and that update is NOT gated on mid-turn
    compaction (review F9): with ``mid_turn_enabled=False`` a session's asides
    and advisor calls during a long tool run would otherwise be stamped with
    the previous TURN's count. The note used to wait for the tool-batch
    boundary, which ALSO left it -- and ``_last_usage``, the frontend store's
    reconciliation figure -- a call behind the receipts the store folds (the
    measured post-compaction readout regression, 404.9k repainted over a
    settled 148.0k). Now the tool after call 1 sees call 1's own 200k, the
    one after call 2 sees 210k, and every request the loop builds is still
    stamped from the previous call of the same run, because the loop prefers
    its own in-run count over the host's seed once a call has reported.
    """
    seen_by_tool: list[int | None] = []

    def call(context_tokens: int, *, more: bool) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        if more:
            events.append(StreamToolCallDelta(index=0, id="c", name="peek", argument_delta="{}"))
        else:
            # Answers in prose: a wordless stop on a person-asked turn is
            # re-asked once (wordless-stop recovery), which would add a
            # fourth request whose hint this cell does not pin.
            events.append(StreamTextDelta(delta="done"))
        events.append(
            StreamUsageEvent(
                usage=Usage(input_tokens=context_tokens, context_tokens=context_tokens)
            )
        )
        events.append(StreamEndEvent(stop_reason="toolUse" if more else "stop"))
        return events

    stream = ScriptedStream(
        [call(200_000, more=True), call(210_000, more=True), call(220_000, more=False)]
    )
    holder: dict[str, Session] = {}

    async def peek(tool_call_id, args, signal, on_update, context):
        seen_by_tool.append(holder["session"]._context_tokens_hint)
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="peek", content=[TextContent(text="ok")]
        )

    tool = AgentTool(name="peek", parameters={"type": "object"}, execute=peek)
    session = make_session(
        tmp_path,
        stream,
        tools=[tool],
        compaction_settings=CompactionSettings(mid_turn_enabled=False),
    )
    holder["session"] = session
    assert session._context_tokens_hint is None

    await session.prompt("go")

    # The note advanced the session's hint at each call's own receipt even
    # though the compaction half of the boundary hook is switched off (the
    # first tool run saw call 1's 200k, the second call 2's 210k)...
    assert seen_by_tool == [200_000, 210_000]
    # ...the loop stamped each request from the previous call of THIS run, and
    # the post-run scan left the session on the final count as the next
    # turn's seed.
    assert [r.context_tokens_hint for r in stream.requests] == [None, 200_000, 210_000]
    assert session._context_tokens_hint == 220_000
    # The lockstep contract: the trigger figure cannot be staler than the hint
    # it is documented beside.
    assert session._last_usage is not None
    assert session._last_usage.context_tokens == 220_000
    await session.dispose()


# ---------------------------------------------------------------------------
# session incidents (why a run died, model-visible)
# ---------------------------------------------------------------------------


class ExplodingStream:
    """First call raises a provider-shaped error; later calls succeed."""

    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        self.requests.append(request)
        if len(self.requests) == 1:

            async def boom():
                yield StreamTextDelta(delta="partial")
                raise RuntimeError("429 Too Many Requests: rate limit exceeded")

            return boom()

        async def ok():
            yield StreamTextDelta(delta="recovered")
            yield StreamEndEvent(stop_reason="stop")

        return ok()


@pytest.mark.asyncio
async def test_error_run_journals_model_visible_incident(tmp_path):
    """A run that dies on a provider error leaves a classified incident in
    the LIVE context (the next prompt sees it) and in the transcript (a
    resumed session replays it) — the model learns WHY, not just the UI."""
    stream = ExplodingStream()
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    await session.prompt("go")

    incidents = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == "session_incident"
    ]
    assert incidents, "error run must journal a session incident"
    assert "rate-limit" in incidents[-1].details["text"]
    assert "429" in incidents[-1].details["raw"]

    # Persisted: the transcript replay carries it.
    dumped = "\n".join(
        __import__("json").dumps(e.payload, default=str) for e in session._transcript.entries()
    )
    assert "session_incident" in dumped

    # The NEXT prompt renders it into the request the provider sees.
    await session.prompt("continue")
    rendered = "\n".join(getattr(m, "text", "") for m in stream.requests[1].messages)
    assert "[session incident" in rendered and "rate-limit" in rendered
    await session.dispose()


@pytest.mark.asyncio
async def test_job_completion_auto_delivers_when_idle(tmp_path):
    """A settled model-owned job re-wakes the idle session: the result lands
    as a conversation turn without the model polling 'jobs'."""
    turn_count = {"n": 0}

    class TwoTurnStream:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            self.requests.append(request)
            turn_count["n"] += 1

            async def gen():
                yield StreamTextDelta(delta=f"turn {turn_count['n']}")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    stream = TwoTurnStream()
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)
    await session.prompt("start something")

    async def quick(job_id, signal, report_progress):
        return "the answer is 42"

    session.jobs.register("task", "researcher", quick)
    await wait_for(lambda: sum(1 for e in events if isinstance(e, AgentStartEvent)) >= 2)
    delivered = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == "job_result"
    ]
    assert delivered
    assert "the answer is 42" in delivered[-1].details["text"]
    await session.dispose()


@pytest.mark.asyncio
async def test_consumed_and_foreign_jobs_do_not_auto_deliver(tmp_path):
    """wait already returned the result (consumed) and host-registered job
    types stay quiet; only fresh model-owned work re-wakes the session."""
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("go")
    before = len(session._context.messages)

    async def runner(job_id, signal, report_progress):
        return "done"

    consumed_id = session.jobs.register("task", "consumed-job", runner)
    job = session.jobs.get(consumed_id)
    assert job is not None
    job.consumed = True
    await session._on_job_completed(consumed_id, "done", job)

    # Setting the flag WITHOUT a live loop leaves no safe boundary to drain
    # the result, so this synthetic busy session stays quiet. The runner must
    # still be RUNNING when the flag flips, or the manager's own settle-
    # delivery wins the race and delivers while idle.
    #
    # The flag must also stay up until the WHOLE settle path has run: the job
    # task covers runner -> settle -> ``_on_job_completed``, whose streaming
    # arm awaits an early journal write and then re-reads ``_is_streaming``
    # ("the turn ENDED while the row was being written") and delivers as an
    # idle arrival if it dropped meanwhile. That branch is correct for a real
    # turn end, so a fixed sleep before the flip was a bet that the write
    # beat it: on a loaded shard it lost and a whole wake turn landed
    # (#3790 gate, run 43243670779, test (3.12, 1): ``assert 4 == 2``). Join
    # the job's own task instead, gated by an event rather than a duration.
    release = asyncio.Event()

    async def gated_runner(job_id, signal, report_progress):
        await release.wait()
        return "done"

    busy_id = session.jobs.register("task", "while-busy", gated_runner)
    busy_task = session.jobs._tasks[busy_id]
    session._is_streaming = True
    try:
        release.set()
        await busy_task  # settles while the session is "streaming"
    finally:
        session._is_streaming = False
    # A delivery is a SPAWNED wake turn (``_spawn_background``), so it can land
    # after any fixed pause; drain the spawned tasks so a wrongful delivery is
    # in the context before the count is read, instead of after it.
    await _drain_journal_tasks(session)
    assert len(session._context.messages) == before  # nothing delivered
    # The streaming arm was taken (parked for a boundary), not skipped — without
    # this the count above would also hold for a settle that never ran.
    assert busy_id in session._deferred_job_results
    await session.dispose()


def test_set_output_contract_refuses_mid_turn_and_clears_after(tmp_path) -> None:
    """Review R-3: the setter's mid-turn refusal, on the seam the guard reads.

    The contract is read once per run, at the moment the run's final response
    is finalized, so an install or a clear that lands mid-stream would either
    apply to a response already in flight or be silently dropped — the setter
    refuses while the session is streaming (``_is_streaming``, the flag the
    refusing branch reads; set directly here, as the neighbouring streaming
    tests do) and takes ``None`` once the stream is over.
    """
    from local_operator.output_contract import OutputContract

    session = make_session(tmp_path, ScriptedStream([]))
    contract = OutputContract(format="json")

    session.set_output_contract(contract)
    assert session._output_contract is contract

    session._is_streaming = True
    try:
        with pytest.raises(RuntimeError, match="cannot change the output contract"):
            session.set_output_contract(None)
    finally:
        session._is_streaming = False

    session.set_output_contract(None)
    assert session._output_contract is None


def test_context_breakdown_counts_wire_schemas_and_messages(tmp_path):
    """The `/context` source measures what the provider actually receives:
    four system blocks, wire tool schemas (not just names), rendered messages,
    window and the last cache-read bucket."""
    tool = echo_tool([])
    session = make_session(tmp_path, ScriptedStream([]), tools=[tool])
    session._context.system_blocks = ["instructions", "inventory", "env", "skills"]
    session._context.messages = [Message.user("hello"), Message.assistant("world")]
    session._last_usage = Usage(input_tokens=10, cache_read_tokens=7, context_tokens=17)
    data = session.context_breakdown()
    assert data["instructions"] > 0
    assert data["tool_schemas"] > 0
    assert data["messages"] > 0
    assert data["context_window"] == MODEL.context_window
    assert data["cache_read"] == 7
    assert data["total"] == sum(
        data[key]
        for key in (
            "instructions",
            "tool_inventory",
            "environment",
            "knowledge_mcp_goal",
            "tool_schemas",
            "messages",
        )
    )


def _config_dir_with(tmp_path, monkeypatch, subagents: dict[str, object] | None):
    """Point the process at a throwaway config dir, optionally with a tier map.

    ``_errand_model`` reads ``subagents.models.lo`` from the real user config,
    so a test that did not redirect this would answer differently on a machine
    that happens to have a cheap tier configured.
    """
    from local_operator.config import ConfigManager

    config = tmp_path / f"config-{'tiered' if subagents else 'bare'}"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(config))
    manager = ConfigManager(config)
    manager.set_config_value("subagents", subagents or {})
    return config


@pytest.mark.asyncio
async def test_the_naming_errand_leaves_the_session_isolated_and_cheap(tmp_path, monkeypatch):
    """``complete_once`` is auto-naming's only route to a provider, and it now
    runs CONCURRENTLY with the user's turn, so everything that makes it safe to
    do so lives on the REQUEST it builds.

    The transport suites prove those flags are honoured, but they construct the
    flag themselves, and every host suite that reaches naming replaces
    ``complete_once`` on a fake — so nothing watched the one line that SETS it.
    This asserts the request exactly as it leaves the session.
    """
    _config_dir_with(tmp_path, monkeypatch, None)  # no `lo` tier configured
    captured: list[tuple[ChatRequest, AbortSignal | None]] = []

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        captured.append((request, signal))

        async def gen():
            yield StreamTextDelta(delta="<title>the login redirect loop</title>")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    session = make_session(tmp_path, stream_fn)
    text = await session.complete_once("name this conversation", "fix the login redirect loop")
    await session.dispose()

    assert text == "<title>the login redirect loop</title>"
    assert len(captured) == 1, "the errand is one call, not a loop"
    request, signal = captured[0]
    assert request.isolated is True, "the naming call reached the wire un-isolated"
    assert request.replayable is False, "a title is worth one attempt, not a replay"
    assert request.max_tokens == Session.ERRAND_MAX_TOKENS
    assert Session.ERRAND_MAX_TOKENS == 1024
    # The errand follows the MODEL's sampling policy instead of hardcoding 0.
    # A request value outranks the spec in ``_sampling_params``, so a literal 0
    # here re-asserted the exact number the per-family policy exists to stop
    # sending, on the families it was written for. `MODEL` reaches the OMIT
    # fallback, so the errand asserts nothing and the vendor's default applies.
    assert request.temperature == request.model.temperature
    assert request.temperature is None
    assert request.model == session._errand_model()
    assert request.model.model_id == MODEL.model_id, "no `lo` tier is configured here"
    assert request.tools == [] and request.tool_choice == "none"
    assert signal is None, "the errand carries no abort signal"
    # It is not a turn: nothing about it may reach the transcript.
    assert [entry.type for entry in session._transcript.entries()] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", ["responses", "codex", "chat_completions"])
@pytest.mark.parametrize("configured_tier", [False, True])
async def test_naming_uses_the_supported_floor_on_every_openai_wire(
    tmp_path, monkeypatch, wire, configured_tier
):
    """The title must traverse the real session AND wire shaper.

    A mocked completion hid this bug: the main turn's high effort worked,
    while the errand selected GPT-5's unsupported none floor for GPT-6. The
    fixture reproduces the provider's actual 400 instead of accepting whatever
    ladder our implementation invented. Both model-selection routes matter.
    """
    import json

    import httpx

    from local_operator.model.configure import build_model_spec
    from local_operator.providers.auth_store import OAuthAccess
    from local_operator.providers.clients import OpenAICompatClient
    from local_operator.session.naming import generate_title

    provider = "openrouter" if wire == "chat_completions" else "openai"
    model_id = "openai/gpt-6-astra" if provider == "openrouter" else "gpt-6-astra"
    config: dict[str, object] | None = (
        {"models": {"lo": f"{provider}/{model_id}"}} if configured_tier else None
    )
    _config_dir_with(tmp_path, monkeypatch, config)
    # A warm aggregator listing can already supply the corrected ladder. Pin
    # its absence so this regression also protects cold/offline discovery.
    monkeypatch.setattr("local_operator.model.configure._listing_effort", lambda *args: None)
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        effort = body.get("reasoning_effort") or body.get("reasoning", {}).get("effort")
        if effort not in ("low", "medium", "high", "xhigh", "max"):
            return httpx.Response(400, json={"error": {"message": "Unsupported reasoning effort"}})
        title = "<title>Fix the login redirect loop</title>"
        if wire == "chat_completions":
            chunks = [{"choices": [{"delta": {"content": title}, "finish_reason": "stop"}]}]
        else:
            chunks = [
                {"type": "response.output_text.delta", "delta": title},
                {"type": "response.completed", "response": {"id": "synthetic"}},
            ]
        return httpx.Response(
            200,
            text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http, openai_api=wire)
        access = OAuthAccess("synthetic", 1, org_id="synthetic") if wire == "codex" else None

        async def stream(request, signal):
            assert request.isolated and not request.replayable
            assert request.max_tokens == 1024
            async for event in client.stream(request, "synthetic", access):
                yield event

        selected = build_model_spec(provider, model_id).model_copy(
            update={"reasoning_effort": "high", "supports_responses_api": wire == "responses"}
        )
        # Discovery normally supplies the endpoint capability. Keep the lo
        # route on the same explicit fixture spec without consulting a cache.
        if configured_tier:
            monkeypatch.setattr(Session, "_resolve_subagent_model", lambda *args: selected)
        session = make_session(tmp_path, stream, model=selected)
        try:
            title = await generate_title("Fix the login redirect loop", session.complete_once)
            assert title == "Fix the login redirect loop"
            # TWO requests, by design: the canned reply IS the opener, so the
            # Tier 0 echo rule refuses it ("no naming happened") and the
            # corrective resample is spent — and refused again — after which
            # the Tier 3 opener fallback lands the very string this test
            # expects back. (With a NON-echoing reply and no fit seam the
            # classifier-unreachable hedge would still spend two samples, so
            # the count is the cascade's bound, not an artifact of the echo.)
            # The intent is the WIRE FLOOR on every request the errand makes,
            # so it is asserted per request rather than on the first alone.
            assert len(requests) == 2
            for body in requests:
                effort = body.get("reasoning_effort") or body.get("reasoning", {}).get("effort")
                assert effort == "low"
                assert "temperature" not in body and "top_p" not in body
            assert session.effective_model.reasoning_effort == "high"
            assert list(session._transcript.entries()) == []
        finally:
            await session.dispose()


@pytest.mark.asyncio
async def test_the_errand_lowest_effort_skips_the_auto_sentinel(tmp_path, monkeypatch):
    """``_lowest_effort`` must clamp onto the cheapest REAL rung, not
    ``efforts[0]``.

    On the Radient router ladder ``auto`` sits at index 0, so reading
    ``efforts[0]`` put the ``auto`` SENTINEL on the errand — a delegation, not
    a depth, which is exactly the whole-budget-burned-thinking case this clamp
    exists to prevent. The OpenRouter router has no sentinel, so its clamp is
    unchanged, and a spec already on the lowest real rung is returned as-is.
    A direct-model test holds vacuously (no sentinel), so both router ladders
    are exercised here.
    """
    from local_operator.model.configure import build_model_spec
    from local_operator.session.session import Session

    radient = build_model_spec("radient", "auto")
    assert radient.reasoning_efforts == (
        "auto",
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    at_high = radient.model_copy(update={"reasoning_effort": "high"})
    clamped = Session._lowest_effort(at_high)
    assert clamped.reasoning_effort == "none", "the cheapest REAL rung, not auto"

    # Already on the cheapest real rung: unchanged.
    at_none = radient.model_copy(update={"reasoning_effort": "none"})
    assert Session._lowest_effort(at_none) is at_none

    # OpenRouter's ladder has no sentinel, so ``low`` is simply the bottom.
    openrouter = build_model_spec("openrouter", "auto")
    assert openrouter.reasoning_efforts == ("low", "medium", "high")
    or_high = openrouter.model_copy(update={"reasoning_effort": "high"})
    assert Session._lowest_effort(or_high).reasoning_effort == "low"


@pytest.mark.asyncio
async def test_the_errand_model_is_effort_clamped_on_both_routes(tmp_path, monkeypatch):
    """``ERRAND_MAX_TOKENS`` is an output cap that COUNTS REASONING TOKENS, so an
    errand left on a reasoning model's default effort can spend the whole
    budget thinking, emit no visible title at all and make ``parse_title``
    return ``None`` — auto-naming would silently never work for that operator
    while still billing the thinking.

    Both routes out of ``_errand_model`` therefore clamp: the configured ``lo``
    tier (whose ``build_model_spec`` effort is ``None`` for OpenAI reasoning
    models, i.e. no ``reasoning.effort`` on the wire and the provider's own
    default applied) and the fallback to the session's own model.
    """
    from local_operator.model.configure import build_model_spec

    _config_dir_with(tmp_path, monkeypatch, {"models": {"lo": "openai/gpt-5-mini"}})
    reasoning_model = build_model_spec("anthropic", "claude-opus-5")
    session = make_session(tmp_path, ScriptedStream([]), model=reasoning_model)

    tier = build_model_spec("openai", "gpt-5-mini")
    assert tier.reasoning_efforts, "this test needs a tier WITH an effort ladder"
    assert tier.reasoning_effort is None, "unclamped, this spec sends no effort at all"

    errand = session._errand_model()
    assert (errand.provider, errand.model_id) == ("openai", "gpt-5-mini"), "the tier is preferred"
    assert errand.reasoning_effort == tier.reasoning_efforts[0]

    # Same clamp on the other route: no tier, so the session's own model.
    _config_dir_with(tmp_path, monkeypatch, None)
    fallback = session._errand_model()
    assert fallback.model_id == reasoning_model.model_id
    assert reasoning_model.reasoning_effort != reasoning_model.reasoning_efforts[0]
    assert fallback.reasoning_effort == reasoning_model.reasoning_efforts[0]


@pytest.mark.asyncio
async def test_the_errand_model_follows_a_pinned_fallback(tmp_path, monkeypatch):
    """Naming must not stay on a quota-exhausted primary.

    Isolated naming has no fallback chain of its own. After the turn pins a
    rescue route, the errand has to use THAT model or the title 429s forever
    and the phone stays untitled.
    """
    from local_operator.model.configure import build_model_spec

    _config_dir_with(tmp_path, monkeypatch, None)
    primary = build_model_spec("anthropic", "claude-opus-5")
    rescue = ModelSpec(provider="xai", model_id="grok-4.6", context_window=100_000)
    session = make_session(tmp_path, ScriptedStream([]), model=primary)
    session._active_fallback = rescue
    errand = session._errand_model()
    assert (errand.provider, errand.model_id) == ("xai", "grok-4.6")
    await session.dispose()


@pytest.mark.asyncio
async def test_a_failed_errand_tier_is_not_asked_again(tmp_path, monkeypatch):
    """A tier that already failed must not be re-resolved for the rest of the block.

    Without the block check, ``_errand_model`` keeps preferring a tier the
    session has ALREADY watched fail — so every auto-title and every
    ``/title --refresh`` for the rest of the week pays the dead route's full
    latency to learn what the session learned on the first call.
    """
    from local_operator.model.configure import build_model_spec

    _config_dir_with(tmp_path, monkeypatch, {"models": {"lo": "openai/gpt-5-mini"}})
    session = make_session(
        tmp_path, ScriptedStream([]), model=build_model_spec("anthropic", "claude-opus-5")
    )
    session._errand_tier_blocked_until = time.monotonic() + 60.0

    spec = session._errand_model()
    assert (spec.provider, spec.model_id) == (
        "anthropic",
        "claude-opus-5",
    ), "a blocked tier was asked again"
    assert (spec.provider, spec.model_id) != ("openai", "gpt-5-mini")
    # The clamp still applies on the route the block forces us onto.
    # `claude-opus-5` seeds at 'high' and its ladder bottoms at 'low', so this
    # is a real state change an unclamped spec cannot fake.
    assert spec.reasoning_effort == "low"

    # And the tier is genuinely reachable in this fixture, so the assertion
    # above is the block doing work rather than a misconfigured test.
    session._errand_tier_blocked_until = 0.0
    unblocked = session._errand_model()
    assert (unblocked.provider, unblocked.model_id) == ("openai", "gpt-5-mini")
    await session.dispose()


@pytest.mark.asyncio
async def test_a_failing_errand_tier_blocks_itself_for_the_hour(tmp_path, monkeypatch):
    """The failure that triggers the fallback must also MEMO the dead tier.

    Retrying without the memo fixes the call the user typed and nothing else:
    every later naming call would still open with a doomed request on the same
    route. This pins that the block is set, is bounded by
    ``ERRAND_TIER_BLOCK_S``, and survives the call that set it.
    """
    from local_operator.model.configure import build_model_spec

    _config_dir_with(tmp_path, monkeypatch, {"models": {"lo": "openai/gpt-5-mini"}})
    seen: list[ModelSpec] = []
    calls = {"n": 0}

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        seen.append(request.model)
        calls["n"] += 1
        if calls["n"] == 1:
            raise ProviderError(429, "rate limit or quota exceeded", retryable=True)

        async def gen():
            yield StreamTextDelta(delta="<title>a title</title>")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    session = make_session(
        tmp_path, stream_fn, model=build_model_spec("anthropic", "claude-opus-5")
    )
    await session.complete_once("name this", "some prompt")

    assert session._errand_tier_blocked_until > time.monotonic(), "the dead tier was not blocked"
    assert session._errand_tier_blocked_until <= time.monotonic() + Session.ERRAND_TIER_BLOCK_S
    assert Session.ERRAND_TIER_BLOCK_S == 3600.0

    # The block survives the call that set it: the next errand opens on the
    # session model instead of re-asking the tier.
    seen.clear()
    await session.complete_once("name this", "another prompt")
    await session.dispose()

    assert len(seen) == 1, "the blocked tier was asked again, costing a wire attempt"
    assert (seen[0].provider, seen[0].model_id) == ("anthropic", "claude-opus-5")
    assert (seen[0].provider, seen[0].model_id) != ("openai", "gpt-5-mini")


@pytest.mark.asyncio
async def test_a_dead_errand_tier_falls_back_once_and_answers(tmp_path, monkeypatch):
    """The bug's regression test: a quota-dead ``lo`` tier left naming with no
    route at all, so ``/title --refresh`` rendered "could not reach the model"
    forever while ordinary turns answered fine on the session's own model.

    The errand is ``isolated``, which buys it no fallback chain of its own — so
    the fallback has to live here. On unfixed code this raises ``ProviderError``
    instead of returning a title.
    """
    from local_operator.model.configure import build_model_spec

    _config_dir_with(tmp_path, monkeypatch, {"models": {"lo": "openai/gpt-5-mini"}})
    captured: list[ChatRequest] = []

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        captured.append(request)
        if request.model.model_id == "gpt-5-mini":
            raise ProviderError(429, "rate limit or quota exceeded", retryable=True)

        async def gen():
            yield StreamTextDelta(delta="<title>the login redirect loop</title>")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    session = make_session(
        tmp_path, stream_fn, model=build_model_spec("anthropic", "claude-opus-5")
    )
    text = await session.complete_once("name this conversation", "fix the login redirect loop")
    await session.dispose()

    assert text == "<title>the login redirect loop</title>", "the errand never answered"
    assert len(captured) == 2, "exactly one fallback attempt, no loop"
    assert captured[0].model.model_id == "gpt-5-mini", "the operator's tier is still asked first"
    assert (captured[1].model.provider, captured[1].model.model_id) == (
        "anthropic",
        "claude-opus-5",
    )
    # The retry is a SECOND isolated request, not a relaxation of the first:
    # every flag the first one carries, the fallback carries too.
    assert captured[1].isolated is True, "the fallback reached the wire un-isolated"
    assert captured[1].replayable is False
    assert captured[1].max_tokens == Session.ERRAND_MAX_TOKENS
    assert captured[1].tools == [] and captured[1].tool_choice == "none"
    # And the effort clamp survives the fallback route.
    assert captured[1].model.reasoning_effort == "low"


@pytest.mark.asyncio
async def test_the_session_model_errand_skips_the_tier_and_keeps_the_errand_shape(
    tmp_path, monkeypatch
):
    """``/title --refresh`` asks the model serving the conversation, never the
    ``lo`` tier — and it is still an errand: isolated, not replayable,
    token-capped, tools-free, on the lowest effort rung. The tier is not
    consulted, so it is neither asked nor blocked.
    """
    from local_operator.model.configure import build_model_spec

    _config_dir_with(tmp_path, monkeypatch, {"models": {"lo": "openai/gpt-5-mini"}})
    captured: list[ChatRequest] = []

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        captured.append(request)

        async def gen():
            yield StreamTextDelta(delta="<title>autovacuum tuning</title>")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    session = make_session(
        tmp_path, stream_fn, model=build_model_spec("anthropic", "claude-opus-5")
    )
    text = await session.complete_once_on_session_model("name this", "tune autovacuum")
    await session.dispose()

    assert text == "<title>autovacuum tuning</title>"
    assert len(captured) == 1
    request = captured[0]
    assert (request.model.provider, request.model.model_id) == ("anthropic", "claude-opus-5")
    assert request.model.reasoning_effort == "low"
    assert request.isolated is True and request.replayable is False
    assert request.max_tokens == Session.ERRAND_MAX_TOKENS
    assert request.tools == [] and request.tool_choice == "none"
    assert request.purpose == "naming"
    assert session._errand_tier_blocked_until == 0.0, "a tier that was never asked got blocked"


@pytest.mark.asyncio
async def test_the_session_model_errand_follows_a_pinned_fallback_and_drops_fast_mode(
    tmp_path, monkeypatch
):
    """``effective_model``, not the selected primary: a refresh on a session
    pinned to a rescue route asks the route that is actually answering turns.
    And fast mode is the turn's priority lane, not a title's — it is cleared.
    """
    from local_operator.model.configure import build_model_spec

    _config_dir_with(tmp_path, monkeypatch, {"models": {"lo": "openai/gpt-5-mini"}})
    captured: list[ChatRequest] = []

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        captured.append(request)

        async def gen():
            yield StreamTextDelta(delta="<title>t</title>")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    primary = build_model_spec("anthropic", "claude-opus-5")
    session = make_session(tmp_path, stream_fn, model=primary)
    session._active_fallback = ModelSpec(
        provider="xai", model_id="grok-4.6", context_window=100_000, fast_mode=True
    )
    await session.complete_once_on_session_model("name this", "tune autovacuum")
    await session.dispose()

    assert len(captured) == 1
    assert (captured[0].model.provider, captured[0].model.model_id) == ("xai", "grok-4.6")
    assert captured[0].model.fast_mode is False, "a title paid the fast-mode premium"


@pytest.mark.asyncio
async def test_no_errand_route_pays_the_fast_mode_premium(tmp_path, monkeypatch):
    """Auto-naming on the session model (no ``lo`` tier) used to inherit the
    turn's fast mode. Every errand route clears it; the turn keeps it."""
    from local_operator.model.configure import build_model_spec

    _config_dir_with(tmp_path, monkeypatch, None)  # no tier: complete_once uses the session
    captured: list[ChatRequest] = []

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        captured.append(request)

        async def gen():
            yield StreamTextDelta(delta="<title>t</title>")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    fast = build_model_spec("anthropic", "claude-opus-5").model_copy(update={"fast_mode": True})
    session = make_session(tmp_path, stream_fn, model=fast)
    await session.complete_once("name this", "p")
    await session.complete_once_on_session_model("name this", "p")
    assert session.effective_model.fast_mode is True, "clearing the errand moved the turn"
    await session.dispose()

    assert [r.model.fast_mode for r in captured] == [False, False]


@pytest.mark.asyncio
async def test_an_errand_on_the_session_model_does_not_retry_itself(tmp_path, monkeypatch):
    """Falling back to the route that just failed buys a second wire attempt for
    the same answer, and blocking a tier that was never in play would demote
    naming for an hour over a failure the tier had nothing to do with.

    Two shapes, same request count, opposite block state — which is what
    distinguishes them.
    """
    from local_operator.model.configure import build_model_spec

    def raising_stream(captured: list[ChatRequest]):
        def stream_fn(request: ChatRequest, signal: AbortSignal | None):
            captured.append(request)
            raise ProviderError(429, "rate limit or quota exceeded", retryable=True)

        return stream_fn

    # A: no tier at all. The session model failed; nothing is blocked, nothing
    # is retried, and the error reaches `_ask_for_title` as it always did.
    _config_dir_with(tmp_path, monkeypatch, None)
    bare: list[ChatRequest] = []
    session = make_session(tmp_path, raising_stream(bare))
    with pytest.raises(ProviderError):
        await session.complete_once("s", "p")
    assert len(bare) == 1, "the session model was asked twice for the same answer"
    assert session._errand_tier_blocked_until == 0.0, "a tier that was never used got blocked"
    await session.dispose()

    # B: a tier that resolves to the SAME route as the session model. There is
    # nowhere to fall back to, so no retry — but the route is dead either way,
    # so the block IS charged.
    _config_dir_with(tmp_path, monkeypatch, {"models": {"lo": "test/m"}})
    same: list[ChatRequest] = []
    session = make_session(tmp_path, raising_stream(same))
    assert (MODEL.provider, MODEL.model_id) == ("test", "m"), "this setup needs the same route"
    assert build_model_spec("test", "m") != MODEL, (
        "the specs differ as OBJECTS while naming one route — which is why "
        "provenance is non-comparative and the guard compares tuples"
    )
    with pytest.raises(ProviderError):
        await session.complete_once("s", "p")
    assert len(same) == 1, "the same route was asked twice for the same answer"
    assert (
        session._errand_tier_blocked_until > time.monotonic()
    ), "the tier failed; the block is charged even with no retry available"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_mid_turn_flush_never_persists_a_compaction_marker(tmp_path):
    """F1: the mid-turn flush must not write the compaction summary marker.

    The mid-turn gate persists the run's messages before it cuts, because the
    cut target has to be a replayable transcript entry. It flushes from the
    LIVE loop context — and after a pass that context is ``[marker, *kept]``.
    The marker is not a todo reminder and its id is in no transcript, so a
    flush excluding only reminders wrote it as a MESSAGE entry, while the pass
    had already stored it as its own ``compaction`` entry. Replay then
    reconstructs a superseded summary beside the live one.

    Driven through the real tool loop rather than ``compact_now``, because the
    flush lives in ``_on_turn_end`` and a manual pass never reaches it — an
    earlier version of this test used ``compact_now`` and passed with the fix
    reverted, pinning nothing.

    Asserted on transcript ENTRIES, not on a duplicate-id count: every marker
    carries a fresh uuid, so a resurrected marker is a new entry and never a
    duplicate. A duplicate check is structurally blind to this.
    """
    big = "lorem ipsum dolor sit amet consectetur " * 1200

    async def execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="echo", content=[TextContent(text=big)]
        )

    tool = AgentTool(name="echo", parameters={"type": "object", "properties": {}}, execute=execute)

    class ToolRunStream:
        """Many tool batches, each reporting the prompt size it was really sent."""

        def __init__(self, batches: int) -> None:
            self.batches = batches
            self.calls = 0

        def __call__(self, request, signal):
            index = self.calls
            self.calls += 1
            from local_operator.compaction.api import estimate_messages_tokens

            size = estimate_messages_tokens(list(request.messages))
            usage = Usage(input_tokens=size, context_tokens=size)

            async def gen():
                if index < self.batches:
                    yield StreamTextDelta(delta=f"step {index} ")
                    yield StreamToolCallDelta(
                        index=0, id=f"c{index}", name="echo", argument_delta="{}"
                    )
                    yield StreamEndEvent(stop_reason="toolUse", usage=usage)
                else:
                    yield StreamTextDelta(delta="done")
                    yield StreamEndEvent(stop_reason="stop", usage=usage)

            return gen()

    stream = ToolRunStream(batches=40)
    session = make_session(
        tmp_path,
        stream,
        tools=[tool],
        compaction_settings=CompactionSettings(keep_recent_tokens=20_000),
    )

    # Long enough to force several mid-run passes, so a marker is in the live
    # context at a later boundary — which is the state that reproduces this.
    await session.prompt("do the long thing " + "detail " * 200)

    entries = session._transcript.entries()
    assert [e for e in entries if e.type == "compaction"], "no pass ran; the test proves nothing"

    markers_as_messages = [
        entry
        for entry in entries
        if entry.type == "message" and entry.payload.get("custom_type") == "compaction_summary"
    ]
    assert markers_as_messages == [], (
        f"{len(markers_as_messages)} compaction marker(s) were persisted as message "
        "entries; on replay they resurrect superseded summaries beside the live one"
    )

    replayed = Transcript(session._transcript.directory).build_llm_history()
    markers = [
        m
        for m in replayed
        if isinstance(m, CustomMessage) and m.custom_type == "compaction_summary"
    ]
    assert len(markers) == 1, "replay must carry exactly one compaction summary"

    await session.dispose()


@pytest.mark.asyncio
async def test_cancelled_subagent_rescue_never_spawns_or_writes(tmp_path, monkeypatch):
    """Even a malicious cancellation suppressor cannot outlive child disposal."""
    from local_operator.harness.subagent import _persist_inflight

    child = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    child._job_id = "nested"
    notifications: list[str] = []
    child._subagent_comms = type(
        "Comms",
        (),
        {"notify_detail_persisted": lambda self, job_id: notifications.append(job_id)},
    )()
    writes = 0

    async def malicious_todos() -> None:
        nonlocal writes
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.Event().wait()
        writes += 1

    monkeypatch.setattr(child, "_maybe_persist_todos", malicious_todos)
    started = asyncio.get_running_loop().time()
    await _persist_inflight(child)
    assert asyncio.get_running_loop().time() - started < 0.05
    assert notifications == ["nested"]
    assert not [
        task
        for task in asyncio.all_tasks()
        if task.get_name() == "persist-cancelled-subagent" and not task.done()
    ]
    await asyncio.wait_for(child.dispose(), timeout=0.35)
    await asyncio.sleep(0.05)
    assert writes == 0
    assert not [
        task
        for task in asyncio.all_tasks()
        if task.get_name() == "persist-cancelled-subagent" and not task.done()
    ]


@pytest.mark.asyncio
async def test_a_cancelled_subagent_never_persists_a_marker_or_reminder(tmp_path):
    """Cancellation rescue never re-journals ephemeral live context.

    Message durability belongs to ``Session._run_turn``'s finally path and todo
    durability belongs to the todo tool-completion boundary. The cancellation
    helper therefore publishes only an invalidation and cannot write a stale
    compaction marker or reminder after child disposal.
    """
    from local_operator.harness.subagent import _persist_inflight

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    child = make_session(tmp_path, stream)

    # The live context a cancelled child can plausibly hold: a real user turn,
    # a compaction marker from a pass that already ran, and a live reminder.
    marker = CustomMessage(
        custom_type="compaction_summary",
        attribution="system",
        details={"summary": "an earlier stretch of this session"},
    )
    reminder = CustomMessage(
        custom_type=TODO_REMINDER_MESSAGE_TYPE,
        attribution="system",
        details={"text": "<system-reminder>still open</system-reminder>"},
    )
    real = Message.user("the work the child was doing")
    child._context.messages = [marker, real, reminder]

    await _persist_inflight(child)

    entries = child._transcript.entries()
    kinds = [
        entry.payload.get("custom_type")
        for entry in entries
        if entry.type == "message" and entry.payload.get("kind") == "custom"
    ]
    assert "compaction_summary" not in kinds, (
        "the cancelled child persisted a compaction marker; on resume it replays "
        "a superseded summary beside the live one"
    )
    assert TODO_REMINDER_MESSAGE_TYPE not in kinds, (
        "the cancelled child persisted a todo reminder, which replays as a user "
        "message the user never sent"
    )

    assert not entries, "cancellation rescue must not write after the owning boundaries"

    await child.dispose()


def _sized_png_b64(size: tuple[int, int]) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 60, 120)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _rendered_image_sizes(request: ChatRequest) -> list[tuple[int, int]]:
    from PIL import Image

    return [
        Image.open(io.BytesIO(base64.b64decode(block.data))).size
        for message in request.messages
        for block in message.content
        if isinstance(block, ImageContent)
    ]


@pytest.mark.asyncio
async def test_history_written_by_an_older_build_is_rebound_not_refused(tmp_path):
    """The reported bug, end to end: a resumed session was permanently wedged.

    Bounding images on the way in fixed the CAUSE but could not fix the sessions
    already poisoned by it. The oversized block is on disk, a transcript is
    replayed verbatim, and the ``images_rejected`` degrade is in-memory only —
    so every resume started clean, re-sent the same 2206x266 block, took the
    same 400, and did it again on the next prompt, forever.

    What makes this the right fix rather than "let the degrade catch it": the
    degrade costs the model EVERY image in the conversation, and here nothing
    was wrong with any of them except one that is merely too wide. Shrinking
    that one keeps the other screenshots the session was reviewing.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    await session.seed_history(
        [
            Message(
                role="user",
                content=[
                    TextContent(text="review these"),
                    ImageContent(data=_sized_png_b64((2206, 266)), mime_type="image/png"),
                    ImageContent(data=_sized_png_b64((1184, 624)), mime_type="image/png"),
                ],
            )
        ]
    )

    await session.prompt("continue")

    sizes = _rendered_image_sizes(stream.requests[0])
    assert sizes[0] == (1568, 189), "the oversized block was sent as it was"
    assert sizes[1] == (1184, 624), "an in-bounds block was resized for no reason"
    assert not session._images_rejected, "the repair should make the degrade unnecessary"
    sent = [
        block.text
        for message in stream.requests[0].messages
        for block in message.content
        if isinstance(block, TextContent)
    ]
    assert "review these" in sent
    await session.dispose()


@pytest.mark.asyncio
async def test_the_repair_does_not_resurrect_images_after_a_refusal(tmp_path):
    """The two mechanisms must compose in one direction only.

    Once a provider has refused an image the session stops sending images at
    all, and a repair pass that ran afterwards would put a (smaller) block back
    into the very request the degrade exists to clear.
    """
    stream = PoisonedThenFine()
    session = make_session(tmp_path, stream)
    await session.seed_history(
        [
            Message(
                role="user",
                content=[
                    TextContent(text="look"),
                    ImageContent(data=_sized_png_b64((2206, 266)), mime_type="image/png"),
                ],
            )
        ]
    )

    await session.prompt("go")
    assert session._images_rejected
    await session.prompt("again")
    assert _image_blocks(stream.requests[1]) == 0, "the degrade was undone by the repair"
    await session.dispose()


# --- durability: a run's progress survives a crash or interrupt -------------
#
# Regression cover for the loss reported from a long KOHO debugging session:
# a transcript held ONLY the user's prompt while the run was in flight, so a
# session that died mid-run replayed to nothing and every completed tool call
# was gone. The transcript store always flushed per append; what was missing
# was any append between the turn's first message and its post-run pass.


def _persisted_texts(session: Session) -> list[str]:
    """Message texts on DISK, read back through a fresh store (never the
    in-memory entry list, which would pass even if nothing was flushed)."""
    reopened = Transcript(session._transcript.directory)
    return [m.text for m in reopened.build_llm_history() if isinstance(m, Message) and m.text]


@pytest.mark.asyncio
async def test_tool_progress_is_on_disk_before_the_run_finishes(tmp_path):
    """Work completed at a tool boundary is durable IMMEDIATELY, not at the
    end of the run: a reader opening the file mid-run sees the assistant
    message and its tool result."""
    seen: list[list[str]] = []

    async def execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="probe", content=[TextContent(text="TOOL-OUTPUT")]
        )

    probe = AgentTool(
        name="probe", parameters={"type": "object", "properties": {}}, execute=execute
    )

    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="FIRST-STEP"),
                StreamToolCallDelta(index=0, id="c1", name="probe", argument_delta="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="DONE"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[probe])
    # Sample the file at the boundary between the two model calls.
    original = session._on_turn_end

    async def sampling_hook(messages):
        outcome = await original(messages)
        seen.append(_persisted_texts(session))
        return outcome

    session._on_turn_end = sampling_hook  # type: ignore[assignment]

    await session.prompt("go")

    assert seen, "the boundary hook never fired"
    mid_run = seen[0]
    assert "FIRST-STEP" in mid_run  # assistant message durable mid-run
    assert "TOOL-OUTPUT" in mid_run  # and so is the completed tool result
    await session.dispose()


@pytest.mark.asyncio
async def test_completed_work_survives_a_crash_mid_run(tmp_path):
    """The failure the report described: the run dies AFTER real work, before
    any normal persistence. Everything completed must still replay."""

    async def execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="probe", content=[TextContent(text="EXPENSIVE")]
        )

    probe = AgentTool(
        name="probe", parameters={"type": "object", "properties": {}}, execute=execute
    )

    class CrashOnSecondCall(ScriptedStream):
        def __call__(self, request, signal):
            self.requests.append(request)
            if len(self.requests) == 1:

                async def first():
                    yield StreamTextDelta(delta="REASONING")
                    yield StreamToolCallDelta(index=0, id="c1", name="probe", argument_delta="{}")
                    yield StreamEndEvent(stop_reason="toolUse")

                return first()

            async def boom():
                raise RuntimeError("provider exploded")
                yield  # pragma: no cover - generator shape only

            return boom()

    session = make_session(tmp_path, CrashOnSecondCall([]), tools=[probe])
    # A HARD failure: everything downstream of the run is dead. That is what a
    # SIGKILL, an OOM, or a bug between boundaries looks like from the
    # transcript's point of view, and it is the case the loop's own error
    # handling cannot cover, because the post-run pass never executes at all.
    # (A mere provider/stream error does NOT reproduce the loss: the loop
    # catches it, the run ends normally and the post-run pass still writes
    # everything. Measured on a build with the boundary flush removed: this
    # sabotage leaves ``['go']`` on disk, a stream error leaves the full run.)
    #
    # Sabotage is scoped to the POST-RUN call site rather than the method,
    # because the durability flushes share that method and disabling it
    # outright would remove the very thing under test.
    real_persist = session._persist_new_messages
    inside_durability_flush = {"now": False}
    real_progress = session._persist_progress

    async def tracking_progress(messages):
        inside_durability_flush["now"] = True
        try:
            return await real_progress(messages)
        finally:
            inside_durability_flush["now"] = False

    async def persist_or_die(messages):
        if inside_durability_flush["now"]:
            return await real_persist(messages)
        raise RuntimeError("post-run persistence never ran")

    session._persist_progress = tracking_progress  # type: ignore[assignment]
    session._persist_new_messages = persist_or_die  # type: ignore[assignment]

    with pytest.raises(RuntimeError):
        await session.prompt("go")

    replayed = _persisted_texts(session)
    assert "go" in replayed  # the prompt
    assert "REASONING" in replayed  # the assistant turn that ran
    assert "EXPENSIVE" in replayed  # the tool output that cost real time
    await session.dispose()


@pytest.mark.asyncio
async def test_completed_work_survives_cancellation(tmp_path):
    """Ctrl+C / dispose cancels the turn task. Cancellation must still
    propagate (the turn really is over) AND leave the COMPLETED work on disk.

    Completed is the operative word. An earlier version of this test cancelled
    during the FIRST batch and asserted that batch's assistant message was
    persisted — which is precisely the dangling ``tool_use`` that
    :func:`_paired_prefix` now refuses to write (see
    ``test_durability_flush_never_persists_a_dangling_tool_call``). The
    assertion was wrong, not the trim: an assistant message whose calls never
    reported is not work to preserve, it is a row that 400s every later
    resume. So the cancel here lands in the SECOND batch, and what must
    survive is the first batch, which really did finish.
    """
    started = asyncio.Event()

    async def execute(tool_call_id, args, signal, on_update, context):
        if tool_call_id == "c2":
            started.set()
            await asyncio.sleep(30)  # cancelled here, one batch in
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="slow", content=[TextContent(text="FINISHED")]
        )

    slow = AgentTool(name="slow", parameters={"type": "object", "properties": {}}, execute=execute)

    class Steps(ScriptedStream):
        def __call__(self, request, signal):
            self.requests.append(request)
            index = len(self.requests)

            async def gen():
                yield StreamTextDelta(delta=f"BEFORE-CANCEL-{index}")
                yield StreamToolCallDelta(index=0, id=f"c{index}", name="slow", argument_delta="{}")
                yield StreamEndEvent(stop_reason="toolUse")

            return gen()

    session = make_session(tmp_path, Steps([]), tools=[slow])

    task = asyncio.create_task(session.prompt("go"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    replayed = _persisted_texts(session)
    assert "go" in replayed
    assert "BEFORE-CANCEL-1" in replayed  # the batch that completed
    assert "FINISHED" in replayed  # and its tool result

    # Pairing is asserted HERE, on the cancellation path itself, and not only
    # in the dedicated dangling-call test. An earlier version of this test
    # checked text alone, and text alone is satisfied by a transcript carrying
    # an unanswered `tool_use` — so it ratified the corruption instead of
    # catching it (review round 1, R2).
    history = Transcript(session._transcript.directory).build_llm_history()
    calls = {
        call.id
        for message in history
        if isinstance(message, Message) and message.role == "assistant"
        for call in message.tool_calls
    }
    results = {
        message.tool_call_id
        for message in history
        if isinstance(message, Message) and message.role == "tool"
    }
    assert not calls - results, f"cancellation left a dangling tool_use: {sorted(calls - results)}"
    await session.dispose()


@pytest.mark.asyncio
async def test_durability_flush_never_duplicates_messages(tmp_path):
    """The boundary flush, the finally flush and the post-run pass all offer
    the same messages. Idempotence by id means each is stored exactly once."""
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="ONE"),
                StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta='{"text":"x"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="TWO"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, tools=[echo_tool(executed)])
    await session.prompt("go")

    texts = _persisted_texts(session)
    for expected in ("go", "ONE", "TWO"):
        assert texts.count(expected) == 1, f"{expected!r} stored {texts.count(expected)}x: {texts}"
    await session.dispose()


@pytest.mark.asyncio
async def test_progress_survives_when_mid_turn_compaction_is_off(tmp_path):
    """The reported loss, end to end.

    Before the durability flush, the ONLY thing that persisted mid-run was a
    side effect of the mid-turn compaction gate: it writes the run so far to
    get a replayable cut target. Every early return above that line therefore
    left the whole run unpersisted — and with ``mid_turn_enabled`` off the
    hook returns immediately, so a long tool run kept 100% of its work in
    memory. Measured against a build without the flush: this scenario left
    exactly ONE entry (the user's prompt) on disk against ten with it, which
    is the transcript the report described.
    """
    from pydantic import BaseModel, Field

    class CompactionSettings(BaseModel):
        enabled: bool = True
        reserve_tokens: int = 16384
        keep_recent_tokens: int = 20000
        threshold_percent: float = 0.80
        threshold_tokens: int = Field(default=600_000)
        auto_continue: bool = False
        mid_turn_enabled: bool = False  # the gate that used to carry persistence

    started = asyncio.Event()

    async def execute(tool_call_id, args, signal, on_update, context):
        started.set()
        if tool_call_id == "c2":
            await asyncio.sleep(30)  # interrupted here, after real work landed
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="work", content=[TextContent(text="REAL-WORK")]
        )

    work = AgentTool(name="work", parameters={"type": "object", "properties": {}}, execute=execute)

    class Steps(ScriptedStream):
        def __call__(self, request, signal):
            self.requests.append(request)
            index = len(self.requests)

            async def gen():
                yield StreamTextDelta(delta=f"STEP-{index}")
                yield StreamToolCallDelta(index=0, id=f"c{index}", name="work", argument_delta="{}")
                yield StreamEndEvent(stop_reason="toolUse")

            return gen()

    session = make_session(
        tmp_path, Steps([]), tools=[work], compaction_settings=CompactionSettings()
    )
    task = asyncio.create_task(session.prompt("debug the tenant"))
    await started.wait()
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    replayed = _persisted_texts(session)
    assert "STEP-1" in replayed, f"the first step was lost: {replayed}"
    assert "REAL-WORK" in replayed, f"completed tool work was lost: {replayed}"
    await session.dispose()


@pytest.mark.asyncio
async def test_durability_flush_never_persists_a_dangling_tool_call(tmp_path):
    """A crash or Ctrl+C MID-BATCH must not write an unanswered tool call.

    The loop appends the assistant message when the model turn ends and the
    tool results only when the batch finishes, so for the whole duration of a
    tool batch the live context ends in an assistant message whose calls have
    no answers. The ``finally`` flush persists that context — and a dangling
    ``tool_use`` on disk is permanent: every later resume replays it into a
    400 ("must be followed by tool messages responding to each
    tool_call_id"). Caught on a real Ctrl+C, which left ``['c1a', 'c1b']``
    unpaired before ``_paired_prefix`` trimmed the tail.

    Completed batches must still survive, or the trim would have thrown away
    the work the flush exists to save.
    """
    started = asyncio.Event()

    async def execute(tool_call_id, args, signal, on_update, context):
        if tool_call_id.startswith("c2"):
            started.set()
            await asyncio.sleep(30)  # cancelled inside the SECOND batch
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="work",
            content=[TextContent(text=f"DONE-{tool_call_id}")],
        )

    work = AgentTool(name="work", parameters={"type": "object", "properties": {}}, execute=execute)

    class TwoCallBatches(ScriptedStream):
        def __call__(self, request, signal):
            self.requests.append(request)
            index = len(self.requests)

            async def gen():
                yield StreamTextDelta(delta=f"STEP-{index}")
                yield StreamToolCallDelta(
                    index=0, id=f"c{index}a", name="work", argument_delta="{}"
                )
                yield StreamToolCallDelta(
                    index=1, id=f"c{index}b", name="work", argument_delta="{}"
                )
                yield StreamEndEvent(stop_reason="toolUse")

            return gen()

    session = make_session(tmp_path, TwoCallBatches([]), tools=[work])
    task = asyncio.create_task(session.prompt("go"))
    await started.wait()
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    replayed = Transcript(session._transcript.directory).build_llm_history()
    calls = {
        call.id
        for message in replayed
        if isinstance(message, Message) and message.role == "assistant"
        for call in message.tool_calls
    }
    results = {
        message.tool_call_id
        for message in replayed
        if isinstance(message, Message) and message.role == "tool"
    }
    assert calls, "the first batch should have been persisted"
    assert not calls - results, f"dangling tool_use persisted: {sorted(calls - results)}"

    texts = [m.text for m in replayed if isinstance(m, Message) and m.text]
    assert "DONE-c1a" in texts and "DONE-c1b" in texts, f"completed work lost: {texts}"
    await session.dispose()


@pytest.mark.asyncio
async def test_dispose_does_not_suppress_the_turns_own_flush(tmp_path):
    """``dispose()`` sets ``_disposed`` BEFORE aborting and awaiting the
    in-flight turn — deliberately, so that turn's persistence "must land on a
    live transcript" (HC-14). A ``_disposed`` guard inside the durability
    flush would therefore suppress exactly the flush dispose is waiting for
    (review round 1, R3). Completed work must be on disk after a dispose that
    lands mid-batch, and the tail must still be legal.
    """
    started = asyncio.Event()

    async def execute(tool_call_id, args, signal, on_update, context):
        if tool_call_id == "c2":
            started.set()
            await asyncio.sleep(30)  # dispose lands here
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="work",
            content=[TextContent(text=f"DONE-{tool_call_id}")],
        )

    work = AgentTool(name="work", parameters={"type": "object", "properties": {}}, execute=execute)

    class Steps(ScriptedStream):
        def __call__(self, request, signal):
            self.requests.append(request)
            index = len(self.requests)

            async def gen():
                yield StreamTextDelta(delta=f"STEP-{index}")
                yield StreamToolCallDelta(index=0, id=f"c{index}", name="work", argument_delta="{}")
                yield StreamEndEvent(stop_reason="toolUse")

            return gen()

    session = make_session(tmp_path, Steps([]), tools=[work])
    asyncio.create_task(session.prompt("go"))
    await started.wait()
    await asyncio.sleep(0.05)
    await session.dispose()

    history = Transcript(session._transcript.directory).build_llm_history()
    texts = [m.text for m in history if isinstance(m, Message) and m.text]
    assert "STEP-1" in texts and "DONE-c1" in texts, f"dispose dropped completed work: {texts}"

    calls = {
        call.id
        for message in history
        if isinstance(message, Message) and message.role == "assistant"
        for call in message.tool_calls
    }
    results = {
        message.tool_call_id
        for message in history
        if isinstance(message, Message) and message.role == "tool"
    }
    assert not calls - results, f"dispose left a dangling tool_use: {sorted(calls - results)}"


def test_paired_prefix_is_not_defeated_by_a_custom_message_in_the_tail():
    """A persistable ``CustomMessage`` must not shield an unanswered assistant.

    ``journal_mcp_unavailable`` appends through ``_append_or_park_journal`` and
    ``_on_mcp_incident`` fires it from a background task, so an MCP breaker
    tripping mid-batch can leave
    ``[..., assistant(tool_calls), session_mcp_unavailable]``. A tail scan that
    stopped at the first non-assistant entry declared that legal and persisted
    the dangling ``tool_use`` beneath it — R1's corruption through a narrower
    door (review round 2, R5).

    The custom itself is KEPT: it is real history, and dropping it would lose
    the warning the model needs to see on resume.
    """
    answered = Message(role="assistant", content=[TextContent(text="A1")])
    answered.tool_calls = [ToolCall(id="c1", name="work", arguments={})]
    result = Message(
        role="tool", tool_call_id="c1", tool_name="work", content=[TextContent(text="R1")]
    )
    unanswered = Message(role="assistant", content=[TextContent(text="A2")])
    unanswered.tool_calls = [ToolCall(id="c2", name="work", arguments={})]
    incident = CustomMessage(
        custom_type=SESSION_INCIDENT_MESSAGE_TYPE,
        attribution="system",
        details={"text": "MCP server 'linear': breaker tripped"},
    )

    prompt = Message.user("go")  # bound once: Message.user() mints a fresh id

    kept = _paired_prefix([prompt, answered, result, unanswered, incident])

    assert unanswered not in kept, "a custom in the tail shielded an unanswered assistant"
    assert incident in kept, "the incident must survive — it is real history"
    assert kept == [prompt, answered, result, incident]

    # And the ordinary cases still behave: an ANSWERED tail is untouched, and a
    # run of unanswered assistants under several customs is fully trimmed.
    answered_tail = [answered, result]
    assert _paired_prefix(answered_tail) == answered_tail
    assert _paired_prefix([answered, result, unanswered, incident, incident]) == [
        answered,
        result,
        incident,
        incident,
    ]


class TestAChangedGoalTakesEffectAtTheNextCall:
    """``set_goal`` reaches the running turn's next provider call."""

    @pytest.mark.asyncio
    async def test_a_goal_change_during_a_tool_reaches_the_next_call(self, tmp_path):
        holder: dict[str, Session] = {}
        stream = ScriptedStream(
            [
                [
                    StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
            ]
        )

        async def execute(tool_call_id, args, signal, on_update, context):
            holder["session"].set_goal("new goal")
            return ToolResult(
                tool_call_id=tool_call_id, tool_name="echo", content=[TextContent(text="ok")]
            )

        def blocks() -> list[str]:
            session = holder.get("session")
            return ["stable", f"goal: {session.goal if session is not None else 'old goal'}"]

        tool = AgentTool(name="echo", parameters={"type": "object"}, execute=execute)
        session = make_session(tmp_path, stream, tools=[tool], system_blocks_provider=blocks)
        holder["session"] = session
        session.set_goal("old goal")
        try:
            await session.prompt("go")
        finally:
            await session.dispose()

        assert [request.system_blocks for request in stream.requests] == [
            ["stable", "goal: old goal"],
            ["stable", "goal: new goal"],
        ]
        assert [request.inline_ui_hint for request in stream.requests] == [INSTRUCTIONS] * 2


class TestASwitchedModelTakesEffectAtTheNextCall:
    """``set_model`` reaches the RUNNING turn's next provider call.

    The session's spec used to be snapshotted into ``LoopConfig`` once per
    turn, so a ``/model`` switch made while the agent was working could not
    reach any of that turn's remaining calls: the status band repainted, and
    every remaining call still went to the old model. A user only reaches for
    ``/model`` mid-turn because the running model is doing badly, so "it
    applies on your next message" was the wrong boundary.
    """

    OTHER = ModelSpec(provider="test", model_id="other", context_window=100_000)

    @staticmethod
    def _labels(stream: ScriptedStream) -> list[str]:
        return [f"{r.model.provider}/{r.model.model_id}" for r in stream.requests]

    @staticmethod
    def _tool_then_text() -> ScriptedStream:
        return ScriptedStream(
            [
                [
                    StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
            ]
        )

    @pytest.mark.asyncio
    async def test_a_switch_during_a_tool_reaches_the_next_call(self, tmp_path):
        holder: dict[str, Session] = {}
        stream = self._tool_then_text()

        async def execute(tool_call_id, args, signal, on_update, context):
            holder["session"].set_model(self.OTHER)
            return ToolResult(
                tool_call_id=tool_call_id, tool_name="echo", content=[TextContent(text="ok")]
            )

        tool = AgentTool(name="echo", parameters={"type": "object"}, execute=execute)
        session = make_session(tmp_path, stream, tools=[tool])
        holder["session"] = session
        try:
            await session.prompt("go")
        finally:
            await session.dispose()

        assert self._labels(stream) == ["test/m", "test/other"]

    @pytest.mark.asyncio
    async def test_async_prompt_build_and_request_share_one_model_snapshot(self, tmp_path):
        """A switch during prompt construction applies next call, never half-call."""
        holder: dict[str, Session] = {}
        labels: list[str] = []
        stream = ScriptedStream(
            [
                [
                    StreamToolCallDelta(index=0, id="c1", name="echo", argument_delta="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
                [StreamTextDelta(delta="again"), StreamEndEvent(stop_reason="stop")],
            ]
        )

        async def blocks(model_label: str) -> list[str]:
            labels.append(model_label)
            await asyncio.sleep(0)
            # Call 1 builds provider step 1; call 2 builds the second provider
            # step after the tool result (one prompt build per provider step).
            if len(labels) == 2:
                holder["session"].set_model(self.OTHER)
            return [f"Model: {model_label}"]

        session = make_session(
            tmp_path,
            stream,
            tools=[echo_tool([])],
            system_blocks_provider=blocks,
        )
        holder["session"] = session
        try:
            await session.prompt("go")
            await session.prompt("again")
        finally:
            await session.dispose()

        assert self._labels(stream) == ["test/m", "test/m", "test/other"]
        assert [request.system_blocks for request in stream.requests] == [
            ["Model: test/m"],
            ["Model: test/m"],
            ["Model: test/other"],
        ]
        assert [request.inline_ui_hint for request in stream.requests] == [INSTRUCTIONS] * 3

    @pytest.mark.asyncio
    async def test_a_switch_mid_stream_never_re_targets_the_call_in_flight(self, tmp_path):
        """The boundary is BETWEEN calls: one response is never split in two.

        Without this, "read the model later" would be free to mean "read it
        while a stream is already producing tokens", which would attribute a
        half-finished response to a model that never produced it.
        """
        holder: dict[str, Session] = {}
        seen: list[str] = []

        class SwitchingStream:
            def __call__(self, request, signal):
                seen.append(f"{request.model.provider}/{request.model.model_id}")

                async def gen():
                    yield StreamTextDelta(delta="a")
                    holder["session"].set_model(TestASwitchedModelTakesEffectAtTheNextCall.OTHER)
                    yield StreamTextDelta(delta="b")
                    yield StreamEndEvent(stop_reason="stop")

                return gen()

        session = make_session(tmp_path, SwitchingStream())
        holder["session"] = session
        try:
            await session.prompt("go")
            assert seen == ["test/m"]
            # ...and the switch is not lost, it simply lands on the next call.
            await session.prompt("again")
        finally:
            await session.dispose()

        assert seen == ["test/m", "test/other"]

    @pytest.mark.asyncio
    async def test_a_real_switch_invalidates_state_frozen_for_the_old_model(self, tmp_path):
        """Auto-effort and the quota memo are frozen per message, per MODEL."""
        stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
        changed: list[ModelSpec] = []
        stream.on_model_changed = changed.append  # type: ignore[attr-defined]
        session = make_session(tmp_path, stream)
        try:
            session.set_model(self.OTHER)
        finally:
            await session.dispose()

        assert [f"{m.provider}/{m.model_id}" for m in changed] == ["test/other"]

    @pytest.mark.asyncio
    async def test_changing_only_the_effort_does_not_invalidate_anything(self, tmp_path):
        """``/effort`` and the server's sampling overrides write the spec constantly.

        Treating those as a model change would re-classify effort on every one
        of them — and re-classification is exactly what freezing exists to
        prevent within a single user message.
        """
        stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
        changed: list[ModelSpec] = []
        stream.on_model_changed = changed.append  # type: ignore[attr-defined]
        session = make_session(tmp_path, stream)
        try:
            session.set_model(MODEL.model_copy(update={"reasoning_effort": "high"}))
            session.set_model(MODEL.model_copy(update={"temperature": 0.9}))
        finally:
            await session.dispose()

        assert changed == []

    @pytest.mark.asyncio
    async def test_a_stream_fn_without_the_hook_is_fine(self, tmp_path):
        """Most stream fns are plain callables; the hook is optional."""
        stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
        session = make_session(tmp_path, stream)
        try:
            session.set_model(self.OTHER)
            assert session.model_label == "test/other"
        finally:
            await session.dispose()


# ---------------------------------------------------------------------------
# cancel_subagents: the second Esc press
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_subagents_stops_children_and_spares_background_bash(tmp_path):
    """The wider stop cancels delegated agents ONLY.

    ``task`` jobs are the parent's own work, delegated: a stop the user aimed
    at the agent must reach them, and before this it did not — ``abort`` only
    ever touched the parent's turn signal, so children carried on calling the
    provider after the turn that launched them had ended.

    ``bash`` jobs are the opposite case and must survive. ``background=true``
    exists precisely so a build or a deploy outlives the turn that started it;
    killing one on a keypress meant for the agent destroys work the user asked
    to be insulated from the agent.
    """
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    child_cancelled = asyncio.Event()
    bash_running = asyncio.Event()
    started = asyncio.Event()

    async def child(job_id, signal, report_progress):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            child_cancelled.set()
            raise
        return "never"

    async def build(job_id, signal, report_progress):
        bash_running.set()
        await asyncio.sleep(0.4)
        return "build finished"

    child_id = session.jobs.register("task", "child", child)
    bash_id = session.jobs.register("bash", "build", build)
    await asyncio.wait_for(asyncio.gather(started.wait(), bash_running.wait()), timeout=5)

    stopped = session.cancel_subagents()

    assert stopped == 1, "the running child should be reported as stopped"
    await asyncio.wait_for(child_cancelled.wait(), timeout=5)
    child_job = session.jobs.get(child_id)
    assert child_job is not None and child_job.status == "cancelled"
    # The build is untouched and still runs to completion.
    await asyncio.sleep(0.6)
    bash_job = session.jobs.get(bash_id)
    assert bash_job is not None
    assert bash_job.status == "completed"
    assert bash_job.result_text == "build finished"
    await session.dispose()


@pytest.mark.asyncio
async def test_cancel_subagents_reports_zero_when_nothing_is_delegated(tmp_path):
    """The count is what the UI prints, so "nothing was running" must be
    distinguishable from "children were stopped"."""
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    assert session.cancel_subagents() == 0
    await session.dispose()


@pytest.mark.asyncio
async def test_abort_alone_leaves_subagents_running(tmp_path):
    """The FIRST Esc press is deliberately narrow.

    A delegated child can be minutes into useful work, and the key that quiets
    the foreground should not destroy it by reflex — that is why stopping the
    children is a separate, explicitly offered second press rather than a
    silent consequence of the first.
    """
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    started = asyncio.Event()

    async def child(job_id, signal, report_progress):
        started.set()
        await asyncio.sleep(0.3)
        return "finished anyway"

    job_id = session.jobs.register("task", "child", child)
    await asyncio.wait_for(started.wait(), timeout=5)

    session.abort("interrupted")

    await asyncio.sleep(0.5)
    job = session.jobs.get(job_id)
    assert job is not None and job.status == "completed"
    await session.dispose()


@pytest.mark.asyncio
async def test_the_offered_count_and_the_stopped_count_agree(tmp_path):
    """Review round 1, M3. One predicate behind both numbers.

    The count a host OFFERS ("2 still running — esc again") and the count the
    stop REPORTS must come from the same filter. They did not: the TUI counted
    with a filter that excludes jobs parked at the capacity gate while the
    cancel took every ``running`` row including those. The confirmation
    contradicted the offer, and — worse — a press that found only queued
    children showed nothing and armed nothing, leaving children the second
    press would happily have cancelled unreachable from the keyboard.
    """
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))

    async def child(job_id, signal, report_progress):
        await asyncio.sleep(30)
        return "never"

    session.jobs.register("task", "running-child", child)
    # Parked at the capacity gate: `status == "running"` while `queued` is set.
    session.jobs.register("task", "queued-child", child, queued=True)
    await asyncio.sleep(0.2)

    offered = session.running_subagents()
    stopped = session.cancel_subagents()

    assert offered == 2, "a queued child is still a child the user asked to stop"
    assert stopped == offered, "the confirmation must not contradict the offer"
    await asyncio.sleep(0.3)
    await session.dispose()


@pytest.mark.asyncio
async def test_arriving_work_clears_a_stale_abort(tmp_path):
    """A peer message or wake arriving AFTER an abort is fresh intent.

    The regression: ``_abort_requested`` is sticky and was cleared only by
    ``prompt()``, so one abort left every later wake/peer/catch-up turn
    pre-aborted forever. Each arrival opened a turn that died before doing
    anything and spent a provider call doing it — observed live as `wait`/`jobs`
    pairs ending ``interrupted`` at sub-second cadence.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)

    await session.prompt("hello")
    spent_before = len(stream.requests)

    session.abort("interrupted")
    assert session._abort_requested is True

    await session.receive_peer_message(
        "child reporting in",
        mode="mailbox",
        wake=True,
        sender={"pid": 42, "conversation_name": "child"},
    )
    # The delivery is spawned in the background, so wait for the turn it opens
    # rather than for idleness — which is already true before it starts.
    await wait_for(lambda: len(stream.requests) > spent_before)
    await wait_for(lambda: not session.is_streaming and not session._turn_lock.locked())

    # The arrival ran a real turn, and cleared the stale stop while doing it.
    assert len(stream.requests) == spent_before + 1
    assert session._abort_requested is False
    await session.dispose()


@pytest.mark.asyncio
async def test_a_stopped_session_does_not_pay_for_its_children_reporting_in(tmp_path):
    """THE MONEY TEST. A stop must stop the spend, not just the current turn.

    The incident: the operator aborted, was acked, and the meter kept running
    because live subagents kept reporting in. Each report looked like fresh
    intent, cleared the sticky abort and bought a full provider call — measured
    at 39 paid calls in the 2 s after an acked abort, one per child report.

    A child's report is the ECHO of the work being stopped, not a new
    instruction, so it must be held rather than run. Held, not dropped: the row
    stays durable and the model reads it on the next real turn.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(12)])
    session = make_session(tmp_path, stream)

    await session.prompt("delegate some work")
    spent_before = len(stream.requests)

    session.abort("interrupted")

    # Ten children reporting in after the stop, the incident's cadence.
    for n in range(10):
        message = CustomMessage(
            custom_type=HUB_MESSAGE_TYPE,
            attribution="user",
            details={
                "direction": "to_parent",
                "job_id": "child",
                "text": f"<subagent-message>progress {n}</subagent-message>",
            },
        )
        await session._prompt_messages([message])

    # NOT ONE provider call. This is the whole bar: a stop the user sent must
    # end the spending, however many children are still talking.
    assert len(stream.requests) == spent_before
    # The stop is still in force, so the eleventh report is just as cheap.
    assert session._abort_requested is True
    # And nothing was lost on the way: every report is durable.
    hub_rows = [
        entry
        for entry in session._transcript.entries()
        if entry.type == "message" and entry.payload.get("custom_type") == HUB_MESSAGE_TYPE
    ]
    assert len(hub_rows) == 10
    await session.dispose()


@pytest.mark.asyncio
async def test_a_job_result_cannot_restart_a_stopped_session(tmp_path):
    """A background job finishing is the end of stopped work, not a new order.

    Same class as the hub report above and the other half of the producer set
    QA measured: a `wait` returning on its own deadline re-opened a turn on a
    session the user had stopped.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)

    await session.prompt("start a job")
    spent_before = len(stream.requests)
    session.abort("interrupted")

    await session._prompt_messages(
        [
            CustomMessage(
                custom_type=JOB_RESULT_MESSAGE_TYPE,
                attribution="user",
                details={"job_id": "j1", "text": "background job 'build' completed"},
            )
        ]
    )

    assert len(stream.requests) == spent_before
    assert session._abort_requested is True
    await session.dispose()


def _settled_job(job_id: str) -> AsyncJob:
    """A job that has settled, as the manager hands it to ``_on_job_completed``.

    The real object rather than a stand-in: the delivery guard reads ``type``,
    ``consumed`` and (for the message text) ``label``/``status``, and a cell that
    fakes those would not be testing the path the manager drives.
    """
    return AsyncJob(
        id=job_id,
        type="task",
        status="completed",
        label=job_id,
        start_time=1.0,
        result_text=f"{job_id} done",
    )


def _job_result_rows(session) -> list[Any]:
    """The durable ``job_result`` message rows, in transcript order."""
    return [
        entry
        for entry in session._transcript.entries()
        if entry.type == "message" and entry.payload.get("custom_type") == JOB_RESULT_MESSAGE_TYPE
    ]


def _attention_starts(session) -> list[Any]:
    """The durable ``attention_started`` rows — one per RUN that opened."""
    return [
        entry
        for entry in session._transcript.entries()
        if entry.type == "custom" and entry.payload.get("custom_type") == "attention_started"
    ]


@pytest.mark.asyncio
async def test_a_batch_the_disposal_got_to_first_is_still_made_durable(tmp_path):
    """MAJOR-1 (review round 1): the disposal must not destroy the batch.

    ``dispose`` reaches an in-flight turn before its flush can run whenever its
    bounded wait for that turn expires, and the flush then used to clear
    ``_deferred_job_results`` and return on ``_disposed`` -- no row, no incident,
    no log. That is the silent loss this change exists to prevent, one ordering
    over, and it is reachable on the arrival ordering the incident itself was one
    allocation away from (the incident's own batch was nine children).

    The transcript accepts appends until the very end of ``dispose``, so a row
    written here lands -- which is what makes routing the batch through the
    leaving arm the fix rather than a wish. Off the latch the old behaviour
    stands, and that is asserted here too: the guard is on the LATCH, not on a
    disposal having happened.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    session._is_streaming = True
    await session._on_job_completed("qa-r2", "one", _settled_job("qa-r2"))
    await session._on_job_completed("rev-r6", "two", _settled_job("rev-r6"))
    assert session._deferred_job_results, "precondition: the batch is deferred"
    session.retire_job_deliveries_to_transcript()

    # The disposal gets there first, exactly as it does when the bounded wait for
    # a turn with a batch behind it expires.
    session._disposed = True
    await session._deliver_deferred_job_results()

    assert [row.payload["details"]["job_id"] for row in _job_result_rows(session)] == [
        "qa-r2",
        "rev-r6",
    ], "the disposal must not destroy a batch it did not deliver"
    assert not session._deferred_job_results


@pytest.mark.asyncio
async def test_a_disposal_off_the_latch_still_delivers_nothing(tmp_path):
    """The other half of MAJOR-1's guard: the FLUSH keys on the LATCH, not on disposal.

    A session disposed with no departure armed has no arm that can write, and
    widening the guard to "any disposed session writes" would change a path
    nothing asked to change -- so the flush must add nothing here. What DOES
    stand is the row the settle itself journaled (the streaming early write):
    it is not the flush's doing, it landed while the turn was still up, and it
    is the operator's copy of a completion they watched arrive.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    spent_before = len(stream.requests)
    session._is_streaming = True
    await session._on_job_completed("qa-r2", "one", _settled_job("qa-r2"))
    assert [row.payload["details"]["job_id"] for row in _job_result_rows(session)] == [
        "qa-r2"
    ], "the settle-time row lands with or without a latch"
    session._disposed = True

    entries_before = list(session._transcript.entries())
    await session._deliver_deferred_job_results()

    assert session._transcript.entries() == entries_before, "off the latch, the flush adds nothing"
    assert len(stream.requests) == spent_before, "and it buys no turn"
    assert not session._deferred_job_results


@pytest.mark.asyncio
async def test_a_settled_result_is_readable_as_it_lands_not_at_turn_end(tmp_path):
    """The 2026-09-26 incident: rows must not wait for a marathon turn to end.

    One real turn ran 23.5 h (opened 09-25 09:29, ended 09-26 09:06:51), and
    every completion inside it -- five results, settled 11:37 through 19:31 --
    was deferred in ``_deferred_job_results`` and flushed together the next
    morning at 09:06:52. The operator read that as an aggregation of
    job-completed notices bunched at the end of the conversation.

    The ROW is durable at settle, and both safe-boundary delivery and the
    fallback below reuse that message, so the conversation holds one row.
    This cell exercises the fallback explicitly; the real-loop safe-boundary
    cells live in ``test_job_result_safe_boundary.py``.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    session._is_streaming = True  # the marathon turn
    prompts: list[list[Any]] = []

    async def fake_prompt(messages: list[Any], **_kwargs: Any) -> None:
        prompts.append(list(messages))

    session._prompt_messages = fake_prompt  # type: ignore[method-assign]
    await session._on_job_completed("j1", "the result", _settled_job("j1"))

    rows = _job_result_rows(session)
    assert [row.payload["details"]["job_id"] for row in rows] == [
        "j1"
    ], "the row must be durable as the job settles, not at the turn's end"
    early_id = rows[0].id
    assert session._deferred_job_results, "precondition: the model's hand-over is still pending"
    assert prompts == [], "the human's copy must not buy a turn while the turn is streaming"

    session._is_streaming = False
    await session._deliver_deferred_job_results()

    deadline = asyncio.get_running_loop().time() + 5.0
    while not prompts and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert len(prompts) == 1, "the model's hand-over is still ONE batched turn"
    assert [message.id for message in prompts[0]] == [early_id], (
        "the batch must hand over the row already written, not a twin -- a twin "
        "would be a second transcript row, since dedup is by message id"
    )
    assert [row.id for row in _job_result_rows(session)] == [early_id], "exactly one row"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_turn_ending_mid_write_does_not_strand_the_result(tmp_path, monkeypatch):
    """The early write awaits, so the turn can end inside it.

    Parking the entry after that would strand it: the finally-flush has
    already run, seen an empty dict, and nothing would pick the entry up until
    the NEXT turn's finally. The post-await re-check delivers it as the idle
    arrival it has become instead.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    transcript = session._transcript
    real_append = transcript.append_message

    async def ending_append(message, **kwargs):
        session._is_streaming = False  # the turn's finally lands mid-write
        return await real_append(message, **kwargs)

    monkeypatch.setattr(transcript, "append_message", ending_append)
    prompts: list[list[Any]] = []

    async def fake_prompt(messages: list[Any], **_kwargs: Any) -> None:
        prompts.append(list(messages))

    session._prompt_messages = fake_prompt  # type: ignore[method-assign]
    session._is_streaming = True
    await session._on_job_completed("j1", "the result", _settled_job("j1"))

    deadline = asyncio.get_running_loop().time() + 5.0
    while not prompts and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert session._deferred_job_results == {}, "the entry must not park after the flush ran"
    assert len(prompts) == 1, "it must be delivered as the idle arrival it became"
    assert [row.payload["details"]["job_id"] for row in _job_result_rows(session)] == [
        "j1"
    ], "and the idle delivery must not duplicate the early row"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_lost_settle_write_is_held_with_the_marker(tmp_path, monkeypatch):
    """A settle-time write that FAILED must still get the held shape (D-1).

    The combination the first cut missed: the early journal write raises (the
    best-effort path logs it and keeps going), so no row exists when the
    departure latch arms -- and the flush then holds the batch. Reusing the
    batch's unmarked object wrote a row every surface reads as delivered and
    none paints (the TUI replay paints only a marked row; the phone loses the
    notice sentence), silently losing the operator's only notice of a result
    no turn ever answered. The hold now picks the shape per row: already
    durable -> delivered, otherwise -> held.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    attempts = {"n": 0}
    real_append = session._transcript.append_message

    async def flaky_append(message, **kwargs):
        if getattr(message, "custom_type", None) == JOB_RESULT_MESSAGE_TYPE and attempts["n"] == 0:
            attempts["n"] += 1
            raise OSError("disk full (simulated)")
        return await real_append(message, **kwargs)

    monkeypatch.setattr(session._transcript, "append_message", flaky_append)
    session._is_streaming = True
    await session._on_job_completed("j1", "one", _settled_job("j1"))
    assert not _job_result_rows(session), "precondition: the settle-time write was lost"
    assert session._deferred_job_results, "precondition: the batch is deferred"

    session.retire_job_deliveries_to_transcript()
    session._is_streaming = False
    await session._deliver_deferred_job_results()

    from local_operator.harness.rows import held_delivery_notice

    rows = _job_result_rows(session)
    assert [row.payload["details"]["job_id"] for row in rows] == ["j1"]
    assert (
        held_delivery_notice(rows[0].payload.get("details")) is not None
    ), "a row no screen saw and no turn will answer must carry the held marker"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_delivery_turn_does_not_journal_its_row_twice(tmp_path):
    """The incoming-journal loop must skip a row that is already durable.

    The QA probe on the delivery fix (PR #1619) found the gap every other cell
    missed: the batch hands the row written at settle time back as the turn's
    INITIAL, and ``_run_turn_pipeline`` journaled every initial unconditionally
    -- two settled jobs became FOUR transcript rows under the same two ids, and
    a successor's first provider request carried each result twice. The cells
    that observe the hand-over replace ``_prompt_messages`` with a fake, which
    is exactly why none of them could see the real loop run; this cell drives
    the REAL pipeline and reads the transcript afterwards.
    """
    # The prompt turn answers in prose: a wordless stop on a person-asked turn
    # is re-asked once (wordless-stop recovery), which would insert a second
    # request before the delivery this cell indexes.
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
            *[[StreamEndEvent(stop_reason="stop")] for _ in range(3)],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    session._is_streaming = True  # the marathon turn
    await session._on_job_completed("j1", "one", _settled_job("j1"))
    await session._on_job_completed("j2", "two", _settled_job("j2"))
    session._is_streaming = False

    await session._deliver_deferred_job_results()

    deadline = asyncio.get_running_loop().time() + 5.0
    while len(stream.requests) < 2 and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert len(stream.requests) >= 2, "the delivery turn never reached the provider"

    rows = _job_result_rows(session)
    assert [row.payload["details"]["job_id"] for row in rows] == ["j1", "j2"], (
        "exactly one row per settled job -- a twin under the same id is the "
        f"regression the probe caught: {[row.id for row in rows]}"
    )
    assert len({row.id for row in rows}) == 2, "the two rows must be distinct entries"
    body = json.dumps(stream.requests[1].model_dump(mode="json"))
    assert body.count("background job 'j1' completed") == 1, "the result rides once"
    assert body.count("background job 'j2' completed") == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_a_dropped_delivery_turn_does_not_journal_its_row_twice(tmp_path):
    """The pre-abort drop path journals the initials, guarded the same way.

    Sir Knight review round 1, finding 1: a delivery turn whose batch is
    stopped-work residue enters ``_run_turn`` with ``_abort_requested`` still
    set (``_STOPPED_WORK_RESIDUE_TYPES`` includes ``job_result``), so the drop
    gate fires and ``_drop_pre_aborted_turn`` -- a second, sibling journal loop
    -- wrote each settle-time row AGAIN under the same id (reproduced before
    the guard: rows = 2, distinct ids = 1). The earlier cells all run the
    un-aborted path, so none covered this arm.
    """
    # The prompt turn answers in prose: a wordless stop on a person-asked turn
    # is re-asked once (wordless-stop recovery), which this cell's count of
    # provider calls does not admit.
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
            *[[StreamEndEvent(stop_reason="stop")] for _ in range(3)],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    session._is_streaming = True
    await session._on_job_completed("j1", "one", _settled_job("j1"))
    session._is_streaming = False
    session._abort_requested = True  # the abort the residue arrived under

    await session._deliver_deferred_job_results()

    deadline = asyncio.get_running_loop().time() + 5.0
    while session._pre_aborted_drops < 1 and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert session._pre_aborted_drops >= 1, "the drop gate never fired"
    assert len(stream.requests) == 1, "a dropped turn must not call the provider"

    rows = _job_result_rows(session)
    assert [row.payload["details"]["job_id"] for row in rows] == ["j1"]
    assert len({row.id for row in rows}) == 1, "the dropped turn re-journaled the row"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_dropped_turn_marks_a_lost_settle_write_as_held(tmp_path, monkeypatch):
    """The combination Sir Knight round 2 (finding 1) found: abort pending AND
    the settle-time write failed.

    The drop arm wrote the unmarked object durably -- a row no screen saw and
    no turn answered, which the TUI replay skips entirely and the phone loses
    its "held when it arrived" sentence for. The shape is now decided at the
    drop itself: a not-yet-durable ``job_result`` row is marked held before it
    is written, while a row already durable keeps its delivered shape.
    """
    # The prompt turn answers in prose: a wordless stop on a person-asked turn
    # is re-asked once (wordless-stop recovery), which this cell's count of
    # provider calls does not admit.
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
            *[[StreamEndEvent(stop_reason="stop")] for _ in range(3)],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    attempts = {"n": 0}
    real_append = session._transcript.append_message

    async def flaky_append(message, **kwargs):
        if getattr(message, "custom_type", None) == JOB_RESULT_MESSAGE_TYPE and attempts["n"] == 0:
            attempts["n"] += 1
            raise OSError("disk full (simulated)")
        return await real_append(message, **kwargs)

    monkeypatch.setattr(session._transcript, "append_message", flaky_append)
    session._is_streaming = True
    await session._on_job_completed("j1", "one", _settled_job("j1"))
    assert not _job_result_rows(session), "precondition: the settle-time write was lost"
    session._is_streaming = False
    session._abort_requested = True  # the abort the residue arrives under

    await session._deliver_deferred_job_results()

    deadline = asyncio.get_running_loop().time() + 5.0
    # Wait for the ROW, not the counter: ``_pre_aborted_drops`` increments at
    # the top of ``_drop_pre_aborted_turn``, before its append has landed.
    while not _job_result_rows(session) and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert session._pre_aborted_drops >= 1, "the drop gate never fired"
    assert len(stream.requests) == 1, "a dropped turn must not call the provider"

    from local_operator.harness.rows import held_delivery_notice

    rows = _job_result_rows(session)
    assert [row.payload["details"]["job_id"] for row in rows] == ["j1"]
    assert len({row.id for row in rows}) == 1
    assert (
        held_delivery_notice(rows[0].payload.get("details")) is not None
    ), "the dropped turn's lost-write row must carry the held marker"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_mismatched_message_batch_is_rebuilt_not_truncated(tmp_path):
    """A caller's pairing error must not silently drop a result (review R1-5).

    ``messages`` is paired with ``results`` positionally; a mismatch used to
    rely on ``zip``, which TRUNCATES. The guard rebuilds the rows instead, so
    every result still reaches the turn.
    """
    # The prompt turn answers in prose: a wordless stop on a person-asked turn
    # is re-asked once (wordless-stop recovery), and this cell waits for the
    # delivery turn's own request.
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
            *[[StreamEndEvent(stop_reason="stop")] for _ in range(3)],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    await session._deliver_job_results(
        [("j1", "one", _settled_job("j1")), ("j2", "two", _settled_job("j2"))],
        messages=[session._job_result_message("j1", "one", _settled_job("j1"))],
    )

    deadline = asyncio.get_running_loop().time() + 5.0
    while len(stream.requests) < 2 and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert len(stream.requests) >= 2, "the delivery turn never reached the provider"
    rows = _job_result_rows(session)
    assert [row.payload["details"]["job_id"] for row in rows] == [
        "j1",
        "j2",
    ], "a truncated pairing would deliver only j1"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_job_result_opens_no_turn_on_a_leaving_runtime(tmp_path):
    """A delivery that lands after the departure latch is DURABLE, not run.

    The measured defect (session a81ceec0982b, 2026-09-24): a finishing turn's
    ``finally`` flushed nine settled children into ONE delivery turn, the exit's
    disposal aborted that turn before its first provider call, and the operator
    got a cut-off error card 650 ms after their own honest ``complete``. The
    latches refuse ``prompt``/``receive_peer_message``, but a job result is not
    an admission — it entered through ``_deliver_job_results`` and nothing
    refused it.

    Three facts, and all three are the contract: no provider call, no run
    opened, and every result still durable in settle order.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    spent_before = len(stream.requests)
    session.retire_job_deliveries_to_transcript()

    await session._deliver_job_results(
        [("j1", "one", _settled_job("j1")), ("j2", "two", _settled_job("j2"))]
    )

    assert len(stream.requests) == spent_before, "the latch must not buy a provider call"
    assert len(_attention_starts(session)) == 1, "only the prompt's own run may exist"
    assert [row.payload["details"]["job_id"] for row in _job_result_rows(session)] == ["j1", "j2"]
    await session.dispose()


@pytest.mark.asyncio
async def test_a_deferred_batch_is_held_durably_when_the_latch_beats_its_flush(tmp_path):
    """The incident's exact shape: a turn's ``finally`` flushes a deferred batch
    onto a runtime that has already committed to leaving.

    Same three facts as the cell above, reached through the flush rather than
    through ``_deliver_job_results`` directly — because the flush is the path the
    incident took, and because it is the one that runs while the pipeline still
    holds ``_turn_lock``.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    spent_before = len(stream.requests)
    session._is_streaming = True
    await session._on_job_completed("j1", "one", _settled_job("j1"))
    await session._on_job_completed("j2", "two", _settled_job("j2"))
    assert session._deferred_job_results, "precondition: the batch is deferred"
    session.retire_job_deliveries_to_transcript()

    await session._deliver_deferred_job_results()

    assert len(stream.requests) == spent_before
    assert [row.payload["details"]["job_id"] for row in _job_result_rows(session)] == ["j1", "j2"]
    assert not session._deferred_job_results
    await session.dispose()


@pytest.mark.asyncio
async def test_a_job_result_settling_after_the_latch_is_not_left_in_memory(tmp_path):
    """A result arriving post-latch must not be DEFERRED onto a dying process.

    ``_deferred_job_results`` is memory, and the process that holds it is on its
    way out, so the deferral branch is a second way to lose the result — the one
    the latch makes reachable, because a turn can still be streaming when it is
    taken (the exit waits for that turn to finish).
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    spent_before = len(stream.requests)
    session.retire_job_deliveries_to_transcript()
    session._is_streaming = True  # the turn the exit is waiting out

    await session._on_job_completed("j1", "one", _settled_job("j1"))

    assert session._deferred_job_results == {}, "nothing may be parked in dying memory"
    assert len(stream.requests) == spent_before
    rows = _job_result_rows(session)
    assert [row.payload["details"]["job_id"] for row in rows] == ["j1"]
    # A row HELD AT ARRIVAL carries the marker the surfaces read (UX round 1,
    # U6): the operator never saw this one land, so it must not read as an
    # already-acknowledged delivery. A row the settle itself journaled while a
    # turn was up does NOT carry it -- there the operator watched it arrive,
    # and the marker's own first clause ("held when it arrived") would be
    # false on it (see ``_hold_job_results_for_next_turn``).
    assert rows[0].payload["details"].get("held") is True
    await session.dispose()


@pytest.mark.asyncio
async def test_a_delivery_that_cannot_be_made_durable_is_reported(tmp_path, monkeypatch, caplog):
    """A failed durability write is LOUD: an incident row, not silence and not a turn.

    The fix must not become silent data loss. The two fallbacks that look
    tempting are both wrong: opening the turn anyway re-creates the incident on a
    runtime that is leaving, and returning quietly is a result the operator never
    learns they lost.
    """
    # The prompt turn answers in prose: a bare stop (nothing at all from the
    # provider) on a person-asked turn is now re-issued once and then FAILS the
    # turn, which would abort the session before the delivery this cell exercises.
    stream = ScriptedStream(answer_then_bare_stops(3))
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    spent_before = len(stream.requests)
    session.retire_job_deliveries_to_transcript()
    transcript = session._transcript
    real_append = transcript.append_message

    async def exploding_append(message, **kwargs):
        if getattr(message, "custom_type", None) == JOB_RESULT_MESSAGE_TYPE:
            raise OSError("no space left on device")
        return await real_append(message, **kwargs)

    monkeypatch.setattr(transcript, "append_message", exploding_append)
    with caplog.at_level(logging.ERROR):
        await session._deliver_job_results([("j1", "one", _settled_job("j1"))])

    assert len(stream.requests) == spent_before, "a failure must not open the forbidden turn"
    incidents = [
        entry
        for entry in session._transcript.entries()
        if entry.type == "message"
        and entry.payload.get("custom_type") == SESSION_INCIDENT_MESSAGE_TYPE
    ]
    assert len(incidents) == 1, "the loss must be durable and model-visible"
    text = incidents[0].payload["details"]["text"]
    assert "j1" in text and "no space left on device" in text
    # It says what FAILED, in the row that exists because the hold did not happen
    # (design review round 2, D7 / UX U10): an earlier revision spent its first
    # clause on the hold it never achieved, which told the reader there was
    # nothing to go and read.
    assert "could not be held" in text
    # ...and names a route the reader can actually follow, by ID — the head used
    # to print labels only, so ``<job id>`` had nothing to substitute into it
    # (UX round 2, U9).
    assert "hub op='peek'" in text and "Jobs: j1" in text
    assert "range='a-b'" in text, "the printed paging parameter must be the one HubParams accepts"
    # Both shapes are told the truth about their own store: a subagent child has
    # a transcript, a background bash command does not.
    assert "a background bash command has no transcript at all" in text
    assert any(
        "could not persist the result of job j1" in record.message for record in caplog.records
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_a_failed_hold_is_still_durable_when_the_disposal_won(tmp_path, monkeypatch, caplog):
    """QA round 2, Q-R2-2: the failure path must not lose the batch SILENTLY.

    The whole point of this row is "do not lose this without saying so", and in the
    ordering this change exists for — the disposal reaching the turn before its
    flush — ``journal_incident`` returns early on ``self._disposed``, so the one
    path that must never be quiet ended as an ERROR log line and nothing else.
    Measured before the disposed-tolerant arm: ``job_result`` rows ``[]`` and
    ``session_incident`` rows ``0`` with the batch gone.

    Both halves are asserted: the failure is reported at all, and it is reported
    when the session is already disposed. The transcript is what makes the second
    possible — it accepts appends until the very end of ``dispose``, which is the
    same fact MAJOR-1's fix rests on.
    """
    # The prompt turn answers in prose: a bare stop (nothing at all from the
    # provider) on a person-asked turn is now re-issued once and then FAILS the
    # turn, which would abort the session before the delivery this cell exercises.
    stream = ScriptedStream(answer_then_bare_stops(3))
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    transcript = session._transcript
    real_append = transcript.append_message

    async def exploding_append(message, **kwargs):
        if getattr(message, "custom_type", None) == JOB_RESULT_MESSAGE_TYPE:
            raise OSError("no space left on device")
        return await real_append(message, **kwargs)

    # The ORDER is the incident's, and each step is load-bearing: the child settles
    # into a streaming turn (so it DEFERS rather than delivering), the departure is
    # latched, and only then does the disposal win — before the flush.
    monkeypatch.setattr(transcript, "append_message", exploding_append)
    session._is_streaming = True
    await session._on_job_completed("j1", "one", _settled_job("j1"))
    assert session._deferred_job_results, "precondition: the batch is deferred"
    session.retire_job_deliveries_to_transcript()
    with caplog.at_level(logging.ERROR):
        session._disposed = True
        await session._deliver_deferred_job_results()

    incidents = [
        entry
        for entry in session._transcript.entries()
        if entry.type == "message"
        and entry.payload.get("custom_type") == SESSION_INCIDENT_MESSAGE_TYPE
    ]
    assert len(incidents) == 1, (
        "a failure in the disposal-first ordering must still leave a durable row, "
        f"not only a log line: {incidents!r}"
    )
    assert "could not be held" in incidents[0].payload["details"]["text"]
    assert any(
        "could not persist the result of job j1" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_a_job_result_still_opens_exactly_one_turn_off_the_latch(tmp_path):
    """THE NEGATIVE CONTROL for the latch, and the guard against over-fixing.

    Consult the latch on the wrong side and every child's report in the fleet is
    held instead of delivered — silent under-delivery, the very bug the deferral
    path was written to fix (see ``_deferred_job_results``). Off the latch, N
    results are still exactly ONE batched turn.
    """
    # The prompt turn answers in prose: a bare stop (nothing at all from the
    # provider) on a person-asked turn is now re-issued once and then FAILS the
    # turn, which would abort the session before the delivery this cell exercises.
    stream = ScriptedStream(answer_then_bare_stops(3))
    session = make_session(tmp_path, stream)
    await session.prompt("start a job")
    spent_before = len(stream.requests)
    assert session._leaving_deliveries is False, "precondition: no latch is taken"

    await session._deliver_job_results(
        [("j1", "one", _settled_job("j1")), ("j2", "two", _settled_job("j2"))]
    )
    deadline = asyncio.get_running_loop().time() + 10.0
    while len(stream.requests) == spent_before:
        assert asyncio.get_running_loop().time() < deadline, "the batched turn never ran"
        await asyncio.sleep(0.01)

    assert len(stream.requests) == spent_before + 1, "one turn for the whole batch"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_users_own_wake_still_revives_a_stopped_session(tmp_path):
    """The guard against over-fixing the money bug.

    Holding subagent residue must not make a stopped session unreachable. A
    wake is the user's own "remind me" and a peer message is another human
    reaching in: both are fresh intent, both must still clear the stop, or the
    cure is a session that can only be recovered by restarting it — which is a
    worse bug than the one being fixed.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)

    await session.prompt("hello")
    spent_before = len(stream.requests)
    session.abort("interrupted")

    await session._prompt_messages(
        [
            CustomMessage(
                custom_type=WAKE_PROMPT_MESSAGE_TYPE,
                attribution="user",
                details={"text": "the reminder you asked for", "schedule_id": "w1"},
            )
        ]
    )

    assert len(stream.requests) == spent_before + 1
    assert session._abort_requested is False
    await session.dispose()


@pytest.mark.asyncio
async def test_a_mixed_batch_carrying_real_intent_is_not_held(tmp_path):
    """Residue is an ALL-of test, and the asymmetry is deliberate.

    A batch that mixes a child's report with a user-driven arrival contains
    fresh intent. The safe reading of a mixed batch is the one that still lets
    the user's work through: holding it would trade the money bug for an
    "Esc broke my session" bug.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)

    await session.prompt("hello")
    spent_before = len(stream.requests)
    session.abort("interrupted")

    await session._prompt_messages(
        [
            CustomMessage(
                custom_type=HUB_MESSAGE_TYPE,
                attribution="user",
                details={"direction": "to_parent", "job_id": "c", "text": "progress"},
            ),
            CustomMessage(
                custom_type=WAKE_PROMPT_MESSAGE_TYPE,
                attribution="user",
                details={"text": "and the user's own wake", "schedule_id": "w1"},
            ),
        ]
    )

    assert len(stream.requests) == spent_before + 1
    assert session._abort_requested is False
    await session.dispose()


@pytest.mark.asyncio
async def test_a_prompt_turn_recovers_a_wordless_stop_once(tmp_path):
    """A person asked: a wordless stop is a LOST ANSWER, so the loop re-asks
    ONCE -- the quiet-end rule's refusing half, wired through the turn's
    ``LoopConfig`` (``recover_wordless_stop``). Two requests for the turn: the
    prompt, then the re-ask. The delivery-shaped arrivals keep ONE request,
    which the latch and wake cells pin."""
    stream = ScriptedStream(
        [
            # A bare newline: the provider DID send something (the measured wordless
            # shape), so this stays on the re-ask path. A turn with NO content at all
            # is the provider-empty retry, pinned in the cells below.
            [StreamTextDelta(delta="\n"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="hello"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("hello")

    assert len(stream.requests) == 2, "the prompt turn spends exactly one re-ask"
    second = json.dumps(stream.requests[1].model_dump(mode="json"))
    assert "arrived with no text" in second, "the re-ask states the missing fact"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_prompt_turn_reissues_a_provider_empty_response_without_a_prompt(tmp_path):
    """A person asked and the provider sent NOTHING: the same request goes out
    again, with no "arrived with no text" prompt, and the answer lands."""
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="hello"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("hello")

    assert len(stream.requests) == 2
    assert "arrived with no text" not in json.dumps(stream.requests[1].model_dump(mode="json"))
    assert stream.requests[1].messages == stream.requests[0].messages
    await session.dispose()


@pytest.mark.asyncio
async def test_two_provider_empty_responses_journal_an_incident_naming_model_and_time(tmp_path):
    """The failure reaches the transcript through the ordinary incident path:
    exactly two requests, a persisted ``session_incident`` row that names the
    model and a UTC timestamp, and no re-ask prompt anywhere in the history."""
    import re

    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="stop")],
            [StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="never reached"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("hello")

    assert len(stream.requests) == 2
    rows = [
        json.loads(line)
        for line in (tmp_path / "sess" / "transcript.jsonl").read_text().splitlines()
        if line.strip()
    ]
    text = "\n".join(
        row["payload"]["details"]["text"]
        for row in rows
        if row.get("payload", {}).get("custom_type") == "session_incident"
    )
    assert f"({MODEL.provider}/{MODEL.model_id})" in text
    assert "Empty provider response" in text
    assert re.search(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", text), text
    assert "arrived with no text" not in json.dumps(rows)
    await session.dispose()


@pytest.mark.asyncio
async def test_a_child_session_continues_a_truncated_answer(tmp_path):
    """A delegated child's cut ANSWER is continued in place (the flag wiring).

    ``continue_truncated_answer`` is on only for a child session, and this is
    the real path that proves it: the same turn that ends cut for a person
    (notice only) spends one more request here, because the child's deliverable
    is that message and its only reader is a parent that would otherwise pay a
    resume for the rest.
    """
    from local_operator.harness.loop import CONTINUE_TRUNCATED_ANSWER_PROMPT

    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="half"), StreamEndEvent(stop_reason="length")],
            [StreamTextDelta(delta=" rest"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream, parent_session_id="parent-1")
    await session.prompt("write the report")

    assert len(stream.requests) == 2, "the child spends the one continuation"
    # ensure_ascii=False so the prompt's em dash is compared as the character the
    # wire carries, not as a \u2014 escape.
    second = json.dumps(stream.requests[1].model_dump(mode="json"), ensure_ascii=False)
    assert CONTINUE_TRUNCATED_ANSWER_PROMPT in second, "the continuation reached the wire"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_top_level_session_does_not_continue_a_truncated_answer(tmp_path):
    """NEGATIVE CONTROL for the wiring: with no parent, the same turn keeps one
    request — an interactive session's reader can ask for the rest."""
    from local_operator.harness.loop import CONTINUE_TRUNCATED_ANSWER_PROMPT

    stream = ScriptedStream([[StreamTextDelta(delta="half"), StreamEndEvent(stop_reason="length")]])
    session = make_session(tmp_path, stream)
    await session.prompt("write the report")

    assert len(stream.requests) == 1, "no continuation without a parent"
    assert CONTINUE_TRUNCATED_ANSWER_PROMPT not in json.dumps(
        stream.requests[0].model_dump(mode="json"), ensure_ascii=False
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_abort_stops_work_already_queued_behind_the_turn(tmp_path):
    """One Esc stops the running turn AND the arrivals queued behind it.

    Arrivals wait on ``_turn_lock``. Treating each as unconditionally fresh
    intent would clear the abort N times and run all N, so the user had to
    press Esc once per queued item and the loop looked unstoppable. Work that
    arrived BEFORE the abort is part of what the user is stopping; the abort
    epoch is what distinguishes it from work arriving after.
    """
    releases: list[asyncio.Event] = []

    async def slow_stream(request, signal):
        gate = asyncio.Event()
        releases.append(gate)
        await asyncio.wait([asyncio.ensure_future(gate.wait())], timeout=2.0)
        yield StreamEndEvent(stop_reason="stop")

    session = make_session(tmp_path, slow_stream)
    prompt_task = asyncio.ensure_future(session.prompt("start working"))
    await wait_for(lambda: bool(releases))

    # Three units of work arrive and queue behind the running turn.
    for n in range(3):
        message = CustomMessage(
            custom_type=WAKE_PROMPT_MESSAGE_TYPE,
            attribution="user",
            details={"text": f"arrival {n}", "schedule_id": f"w{n}"},
        )
        session._spawn_background(session._prompt_messages([message]))
    await asyncio.sleep(0.05)
    queued_at_abort = len(releases)

    session.abort("interrupted")
    releases[0].set()
    await prompt_task
    await wait_for(lambda: not session.is_streaming and not session._turn_lock.locked())

    # None of the queued arrivals opened a model call.
    assert len(releases) == queued_at_abort
    await session.dispose()


@pytest.mark.asyncio
async def test_pre_aborted_turn_is_dropped_and_its_message_kept(tmp_path):
    """A turn born pre-aborted is not run — and its message is not lost.

    Running it spends a provider request for an ``aborted`` end with no output:
    a paid no-op. Dropping it must still persist the arriving row, so the
    message reaches the model on the session's next real turn (the same
    guarantee the record-only delivery path gives a busy session).
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(3)])
    session = make_session(tmp_path, stream)

    await session.prompt("hello")
    spent_before = len(stream.requests)
    events: list[AgentEvent] = []
    session.subscribe(events.append)

    session.abort("interrupted")
    message = CustomMessage(
        custom_type=WAKE_PROMPT_MESSAGE_TYPE,
        attribution="user",
        details={"text": "held work", "schedule_id": "w1"},
    )
    # Straight to _run_turn: the arrival path clears the flag by design, so the
    # drop is exercised where a continuation-shaped caller would reach it.
    async with session._turn_lock:
        await session._run_turn([message])

    # No provider call, and no start/end pair painted for a turn that never ran.
    assert len(stream.requests) == spent_before
    assert not [e for e in events if isinstance(e, (AgentStartEvent, AgentEndEvent))]
    # The message is durable, so the next turn still reads it.
    assert any(
        entry.payload.get("custom_type") == WAKE_PROMPT_MESSAGE_TYPE
        for entry in session._transcript.entries()
        if entry.type == "message"
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_cancel_during_late_finally_step_still_runs_computer_use_cleanup(
    tmp_path, monkeypatch
):
    """A cancel landing after the keep-alive join must not skip turn cleanup.

    ``_run_turn``'s ``finally`` defers a cancellation raised while stopping the
    in-turn keep-alive or evaluating Guard friction; a cancel arriving later --
    while ``_persist_progress`` is mid-write, say -- must not skip
    ``_cleanup_computer_use_turn`` either (session b78fd6119b59 left the desktop
    cursor overlay "Thinking..." for the 15 s heartbeat TTL otherwise).
    """
    stream = ScriptedStream([[StreamTextDelta(delta="hi"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    persist_started = asyncio.Event()
    persist_gate = asyncio.Event()
    real_persist = session._persist_progress

    async def slow_persist(messages):
        persist_started.set()
        await persist_gate.wait()
        await real_persist(messages)

    cleanup_calls: list[dict[str, Any]] = []

    async def record_cleanup(*, turn_id=None, cancel_workers=False):
        cleanup_calls.append({"turn_id": turn_id, "cancel_workers": cancel_workers})

    monkeypatch.setattr(session, "_persist_progress", slow_persist)
    monkeypatch.setattr(session, "_cleanup_computer_use_turn", record_cleanup)

    async def run_turn() -> None:
        async with session._turn_lock:
            await session._run_turn([Message.user("hello")])

    turn = asyncio.create_task(run_turn())
    try:
        await asyncio.wait_for(persist_started.wait(), timeout=20.0)
        turn.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        # The cancelled turn is still parked in its teardown, not unwound early.
        assert not turn.done()
        persist_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn, timeout=20.0)

        assert len(cleanup_calls) == 1
        assert session._signal is None
        assert session._is_streaming is False
    finally:
        persist_gate.set()
        await session.dispose()


@pytest.mark.asyncio
async def test_in_gap_abort_still_stops_a_continuation(tmp_path):
    """The case the sticky flag EXISTS for, guarded against the fix above.

    A Ctrl+C between a turn and its post-compaction continuation has no live
    signal to fire, so only the flag carries it. Clearing the flag for arriving
    work must not clear it for a continuation of the turn being stopped.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(3)])
    session = make_session(tmp_path, stream)

    await session.prompt("hello")
    spent_before = len(stream.requests)

    session._continuation_queue.append(Message.user("continue"))
    session.abort("interrupted")
    await session._drain_continuation()

    assert len(stream.requests) == spent_before, "the stopped continuation ran"
    assert session._continuation_queue == []
    await session.dispose()


@pytest.mark.asyncio
async def test_dropped_plain_message_is_persisted_exactly_once(tmp_path):
    """The drop path must not double-write a plain ``Message``.

    The two parking paths have opposite persistence contracts:
    ``_append_or_park_journal`` (CustomMessage) only touches live context, so
    the durable write is owed at the drop; the steering queue's consumer
    (``_drain_steering``) persists whatever it drains, so appending there too
    wrote the row twice. The duplicate survived into replayed history, so a
    resumed session showed the message twice and sent it to the model twice.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("warm up")

    marker = "held-plain-message"
    session.abort("interrupted")
    async with session._turn_lock:
        await session._run_turn([Message.user(marker)])

    # The drain is the single writer, so the next real turn is what persists it.
    session._abort_requested = False
    await session.prompt("next turn")

    rows = [
        entry
        for entry in Transcript(tmp_path / "sess").entries()
        if entry.type == "message"
        for block in entry.payload.get("content", []) or []
        if isinstance(block, dict) and marker in str(block.get("text", ""))
    ]
    assert len(rows) == 1, f"the held message was persisted {len(rows)} times"
    await session.dispose()


@pytest.mark.asyncio
async def test_a_typed_prompt_is_never_dropped_silently(tmp_path):
    """A prompt caught by an abort mid-pipeline is interrupted, not swallowed.

    ``prompt()`` clears the flag under the lock, but the pipeline awaits twice
    before ``_run_turn`` reads it. An abort landing in that window (submit,
    then immediately Esc) would otherwise send the user's OWN prompt down the
    silent drop path: no start/end pair, and ``prompt()`` returning success for
    work that never ran. Arriving work may drop because nobody is waiting on
    it; a synchronous caller may not.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(3)])
    session = make_session(tmp_path, stream)
    events: list[AgentEvent] = []
    session.subscribe(events.append)

    # Fire the abort inside the pre-``_run_turn`` pipeline gap the race opens.
    original = session._open_owed_reply_run
    fired = False

    async def racing_open(*args, **kwargs):
        nonlocal fired
        result = await original(*args, **kwargs)
        if not fired:
            fired = True
            session.abort("interrupted")
        return result

    session._open_owed_reply_run = racing_open  # type: ignore[method-assign]

    await session.prompt("my typed prompt")

    # The turn is VISIBLY interrupted: the UI gets its pair, not silence.
    assert [e for e in events if isinstance(e, AgentStartEvent)]
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[-1].aborted is True
    await session.dispose()


@pytest.mark.asyncio
async def test_the_drop_notice_fires_once_across_a_stuttering_run(tmp_path):
    """One notice per run, held by a latch rather than counter equality.

    With ``==`` a run interrupted by a real turn at count 2 restarts the
    counter, so a long stuttering run could clear the threshold repeatedly and
    still never say anything.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(6)])
    session = make_session(tmp_path, stream)
    await session.prompt("warm up")
    notices: list[NoticeEvent] = []
    session.subscribe(lambda e: notices.append(e) if isinstance(e, NoticeEvent) else None)

    session.abort("interrupted")
    for index in range(_PRE_ABORT_DROP_NOTICE_AT + 3):
        async with session._turn_lock:
            await session._run_turn([Message.user(f"held {index}")])

    assert len(notices) == 1, f"expected one notice for the run, got {len(notices)}"
    # ...and the text does not tell the user to act, because a new arrival
    # clears the abort on its own.
    assert "send a message" not in notices[0].text.lower()
    await session.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["plain", "custom"])
async def test_a_held_message_survives_dispose(tmp_path, kind):
    """A dropped turn's message must be durable BEFORE the next turn.

    Round 1 removed the duplicate row by letting the steering drain be the only
    writer — but the drain runs on the next turn, and ``dispose()`` consumes
    the same queue and rejects without persisting. A session ending while a
    message was held therefore destroyed it: exactly-once had become
    exactly-zero for the peer/wake traffic this path exists to hold safely.

    Both message kinds are covered because they take different branches of the
    drop and only one of them regressed.
    """
    message: AgentMessage = (
        Message.user("held work")
        if kind == "plain"
        else CustomMessage(
            custom_type=WAKE_PROMPT_MESSAGE_TYPE,
            attribution="user",
            details={"text": "held work", "schedule_id": "w1"},
        )
    )
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(3)])
    session = make_session(tmp_path, stream)
    await session.prompt("warm up")

    session.abort("interrupted")
    async with session._turn_lock:
        await session._run_turn([message])

    # Durable while merely HELD — before any later turn, and before dispose.
    assert Transcript(tmp_path / "sess").has_entry(message.id)

    await session.dispose()

    # ...and still there after the session ends without ever running a turn.
    assert Transcript(tmp_path / "sess").has_entry(message.id), "the held message was lost"


@pytest.mark.asyncio
async def test_a_held_message_is_still_persisted_only_once(tmp_path):
    """The M4 fix must not reintroduce M1's duplicate row.

    The drop persists, so the steering drain must skip what the transcript
    already holds rather than writing it a second time.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    await session.prompt("warm up")

    marker = "held-then-drained"
    session.abort("interrupted")
    async with session._turn_lock:
        await session._run_turn([Message.user(marker)])

    # A later turn drains the queue; the row must not be written again.
    session._abort_requested = False
    await session.prompt("next turn")

    rows = [
        entry
        for entry in Transcript(tmp_path / "sess").entries()
        if entry.type == "message"
        for block in entry.payload.get("content", []) or []
        if isinstance(block, dict) and marker in str(block.get("text", ""))
    ]
    assert len(rows) == 1, f"the held message was persisted {len(rows)} times"
    # ...and the model sees it exactly once on replay.
    replayed = [
        message
        for message in Transcript(tmp_path / "sess").build_llm_history()
        if marker in str(getattr(message, "text", ""))
    ]
    assert len(replayed) == 1
    await session.dispose()


@pytest.mark.asyncio
async def test_mcp_recovery_is_not_persisted(tmp_path):
    """The recovery reaches the LIVE context and never the transcript.

    Mirror of the incident test above, inverted. An MCP connection is
    process-scoped — ``McpManager._connections`` is instance state and
    ``disconnect_all`` runs on dispose — so a resumed session re-runs discovery
    from scratch. Replaying "its 3 tools are available to you now" into a
    session that did NOT reconnect (an expired grant, a moved binary, an
    offline machine — the likely cases for exactly the servers this feature is
    about) would assert tools that are not in the inventory. Same class as the
    credential record, which is why the type is absent from
    ``_PERSISTABLE_CUSTOM_TYPES``.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    await session.journal_mcp_recovery("files", 3)

    live = [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == "session_mcp_recovery"
    ]
    assert live, "the recovery must reach the live context"
    assert "[mcp recovery]" in live[-1].details["text"]
    assert live[-1].details["server"] == "files"
    assert live[-1].details["tool_count"] == 3

    dumped = "\n".join(
        __import__("json").dumps(e.payload, default=str) for e in session._transcript.entries()
    )
    assert "session_mcp_recovery" not in dumped, (
        "the recovery was persisted; a resumed session would replay a claim "
        "about a connection it cannot re-verify"
    )
    await session.dispose()


@pytest.mark.asyncio
async def test_mcp_recovery_renders_as_a_user_message(tmp_path):
    """It must arrive on the same surface the INCIDENT arrived on.

    The failure reaches the model as a ``user`` turn; a recovery that rendered
    to nothing (or to a system aside) could not supersede it. This exercises
    the render whitelist branch in ``_default_convert_to_llm``.
    """
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="one"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="two"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("go")
    await session.journal_mcp_recovery("minerva-qa", 41)
    await session.prompt("continue")

    rendered = [m for m in stream.requests[1].messages if getattr(m, "role", "") == "user"]
    texts = "\n".join(getattr(m, "text", "") for m in rendered)
    assert "[mcp recovery] MCP server 'minerva-qa'" in texts
    assert "41 tools are available again" in texts
    assert "supersedes the earlier warning about this server" in texts
    await session.dispose()


@pytest.mark.asyncio
async def test_recovery_after_dispose_is_a_no_op(tmp_path):
    """A reconnect racing teardown must be silent, not noisy.

    ``_on_mcp_recovery`` is fired from the manager's connect path, which can
    land while the session is disposing (dispose calls ``disconnect_all``, and
    an in-flight reconnect may still complete). ``_spawn_background`` closes
    the coroutine after dispose, so this must neither raise nor leave an
    un-awaited coroutine warning.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)
    await session.dispose()

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        session._on_mcp_recovery("files", 3)
        await asyncio.sleep(0)

    assert not [
        m
        for m in session._context.messages
        if isinstance(m, CustomMessage) and m.custom_type == "session_mcp_recovery"
    ]


async def _drain_journal_tasks(session: Session) -> None:
    """Run every ``_spawn_background`` task to completion, oldest first.

    Bounded and looped because a drained task can spawn another; a
    self-respawning task fails the test instead of hanging it. Draining rather
    than sleeping is what keeps the ordering assertion below a statement about
    the code and not about the scheduler.
    """
    for _ in range(10):
        pending = [task for task in list(session._background_tasks) if not task.done()]
        if not pending:
            return
        await asyncio.gather(*pending, return_exceptions=True)
    raise AssertionError("background journal tasks never settled")


@pytest.mark.asyncio
async def test_incident_then_recovery_reaches_the_context_in_that_order(tmp_path):
    """A recovery must never overtake the warning it exists to supersede.

    Both hooks are fire-and-forget through ``_spawn_background``, and they do
    different amounts of work: ``journal_mcp_unavailable`` awaits a transcript
    write before its live append, ``journal_mcp_recovery`` persists nothing.
    Without the shared ``_journal_lock`` the recovery therefore finishes on its
    FIRST scheduling step and lands ahead of the warning, leaving the model
    reading "Its tools are not callable until the user restores it, and the agent
    should not retry them in a loop." as the LAST word on the server — precisely
    the state this notice exists to clear,
    now with a superseding message that arrived too early to supersede
    anything.

    Fired with ZERO separation deliberately (review round 1, R1). The old code
    inverted at 0, 1, 2, 3 and 5 loop ticks and only came right at 10; a test
    that inserted any separation would pass against the defect, so the guard
    would silently stop guarding. Ordering here is a property of the lock, not
    of how many awaits either method happens to contain.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    session._on_mcp_incident("minerva-qa", "MCP authorization failed")
    session._on_mcp_recovery("minerva-qa", 41)
    await _drain_journal_tasks(session)

    journal = [
        m.custom_type
        for m in session._context.messages
        if isinstance(m, CustomMessage)
        and m.custom_type in (SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE, "session_mcp_recovery")
    ]
    assert journal == [
        SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
        "session_mcp_recovery",
    ], f"the recovery overtook its own warning: {journal}"
    await session.dispose()


#: The wire value, asserted as a LITERAL on both sides of the pair.
#:
#: ``session_mcp_unavailable`` is written by this repo and read by the desktop
#: renderer in ``local-operator-ui``, which keys its row's ``level`` on
#: ``customType === "session_incident"`` and would otherwise fall through to
#: its default. A comparison against the constant would pass whatever the
#: constant became, so the two implementations' shared contract is pinned here.
_MCP_UNAVAILABLE_WIRE = "session_mcp_unavailable"


@pytest.mark.asyncio
async def test_mcp_unavailability_is_journalled_as_a_warning_not_an_incident(tmp_path):
    """The measured defect, at the hook that fired it.

    Live on 2026-09-20, ``_on_mcp_incident`` journalled a ``session_incident``
    for an expired ``minerva-qa`` grant, so the model and every UI were told
    "mcp: MCP authorization failed" plus "This is why the previous turn ended."
    — about an event that ended no turn. This drives the REAL hook (not
    ``journal_mcp_unavailable`` directly) because the hook is what the manager
    is wired to, and asserts the row that comes out the other end.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    session._on_mcp_incident("minerva-qa", "/mcp reauth minerva-qa — sign-in expired")
    await _drain_journal_tasks(session)

    assert SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE == _MCP_UNAVAILABLE_WIRE
    journalled = [m for m in session._context.messages if isinstance(m, CustomMessage)]
    assert [m.custom_type for m in journalled] == [SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE], (
        f"the hook journalled {[m.custom_type for m in journalled]}; an MCP server "
        f"going away must not reach the model as a session incident"
    )
    row = journalled[0]
    assert row.details["server"] == "minerva-qa"
    assert row.details["reason"] == "/mcp reauth minerva-qa — sign-in expired", (
        "the reason must arrive in the command-first shape the manager sends "
        "(D3); a redundant 'MCP authorization failed;' in front of it is what "
        "pushed the remedy off the front of the line"
    )
    text = row.details["text"]
    assert text.startswith("[session warning] ")
    assert "MCP server 'minerva-qa' is unavailable" in text
    assert "previous turn ended" not in text
    assert "suggested action:" not in text
    await session.dispose()


@pytest.mark.asyncio
async def test_the_persisted_reason_is_bounded_like_its_sibling(tmp_path):
    """R2: the rendered line is clipped at 200 characters; the copy was not.

    ``details["reason"]`` goes to the transcript for good, so an unbounded copy
    stores exactly what no surface ever shows — in the one place nothing prunes
    it. The bound is the transcript's own rather than a rendering rule:
    ``journal_incident`` stores its ``raw`` at 1000 for the same reason, and this
    mirrors it instead of inventing a second bound.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    await session.journal_mcp_unavailable("files", "x" * 5000)

    row = [m for m in session._context.messages if isinstance(m, CustomMessage)][-1]
    assert len(row.details["reason"]) == 1000
    assert len(row.details["text"].split("\n")[1]) == len("Reason: ") + 200
    await session.dispose()


@pytest.mark.asyncio
async def test_an_empty_server_name_writes_no_warning(tmp_path):
    """R3: the one input the new writer drops and the old one journalled.

    Pinned so the divergence is a decision rather than an accident: the row's
    whole subject is the server, and "MCP server '' is unavailable" is not
    something the model can act on. The manager's three ``on_incident`` sites
    all pass a name from the configured server table, so the arming that would
    otherwise have no row behind it is unreachable today — if a caller that can
    pass an empty name is ever added, the ARMING has to move rather than this
    guard being relaxed (the method's docstring says so).
    """
    stream = ScriptedStream([[StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")]])
    session = make_session(tmp_path, stream)

    await session.journal_mcp_unavailable("", "MCP authorization failed")

    assert [m for m in session._context.messages if isinstance(m, CustomMessage)] == []
    # The named-server case still writes, so the guard is a filter rather than a
    # blanket refusal on this path.
    await session.journal_mcp_unavailable("files", "/mcp reauth files")
    assert [m.custom_type for m in session._context.messages if isinstance(m, CustomMessage)] == [
        SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE
    ]
    await session.dispose()


@pytest.mark.asyncio
async def test_mcp_unavailability_is_persisted_and_reaches_the_model_as_a_user_turn(tmp_path):
    """Both halves of the decision, on the WIRE rather than in the live list.

    Persisted, unlike the recovery: the row is a historical fact, and the two
    stale directions do not cost the same (see ``journal_mcp_unavailable``).
    And rendered into the model's next request — a warning that only changed
    the UI would leave the model calling tools that are gone.
    """
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="one"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="two"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    session = make_session(tmp_path, stream)
    await session.prompt("go")
    await session.journal_mcp_unavailable("files", "MCP authorization failed")
    await session.prompt("continue")

    rendered = [m for m in stream.requests[1].messages if getattr(m, "role", "") == "user"]
    texts = "\n".join(getattr(m, "text", "") for m in rendered)
    assert "[session warning] MCP server 'files' is unavailable" in texts
    assert "Its tools are not callable until the user restores it" in texts
    assert "previous turn ended" not in texts

    dumped = "\n".join(
        __import__("json").dumps(e.payload, default=str) for e in session._transcript.entries()
    )
    assert _MCP_UNAVAILABLE_WIRE in dumped, (
        "the warning was not persisted; a resumed session would replay a "
        "conversation with the row the operator can still see missing from it"
    )
    await session.dispose()


def test_mcp_unavailable_is_persistable_and_the_recovery_is_not() -> None:
    """The asymmetry, pinned as membership rather than left to the comment.

    An allow-list decides both: the warning is IN ``_PERSISTABLE_CUSTOM_TYPES``
    so a resumed transcript keeps a row every surface already renders, and the
    recovery is OUT because it asserts a process-scoped capability. Swapping
    either one silently flips which of the two stale directions the replay
    risks — the model hammering tools that are gone, or the model trusting
    tools that are.
    """
    from local_operator.session.session import (
        _PERSISTABLE_CUSTOM_TYPES,
        _is_persistable_message,
    )

    assert SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE in _PERSISTABLE_CUSTOM_TYPES
    assert SESSION_MCP_RECOVERY_MESSAGE_TYPE not in _PERSISTABLE_CUSTOM_TYPES
    warning = CustomMessage(
        custom_type=SESSION_MCP_UNAVAILABLE_MESSAGE_TYPE,
        attribution="system",
        details={"text": "…", "server": "files", "reason": ""},
    )
    recovery = CustomMessage(
        custom_type=SESSION_MCP_RECOVERY_MESSAGE_TYPE,
        attribution="system",
        details={"text": "…", "server": "files", "tool_count": 3},
    )
    assert _is_persistable_message(warning) is True
    assert _is_persistable_message(recovery) is False


def test_the_credential_redaction_row_is_persistable() -> None:
    """The operator's ticket survives a resume, pinned as MEMBERSHIP.

    Agent review round 1 (F1-1): the comment beside the literal claimed this
    membership and the frozenset literal did not contain it — the member line
    was never added. The row survived anyway, because ``journal_shape_incident``
    wrote it with an explicit ``append_message`` rather than through this
    predicate, so the defect was latent: a comment asserting an invariant that a
    future path relying on the predicate would silently break. Pinned here so a
    comment cannot drift from the set again — this is the same shape the MCP
    pair is pinned with, for the same reason.

    STILL EXPECTED TO HOLD after the notice was retired (2026-09-27): no NEW row
    is written, but every transcript written before that date carries the ones
    already persisted, and a resumed session reloads them. Dropping the type here
    would silently change how those stored rows age the session's clock, which is
    a migration decision and not this change; the membership is what makes the
    replay of an old notice honest about the session's real activity.

    Persisted rather than live-only because what the row records (a credential
    reached a tool result, and it is readable in this context) is still true in
    a resumed session. The MODEL half of the split is deliberately NOT this
    predicate's business: the renderer's own allow-list excludes the type, which
    is why adding it here does not put the notice back in front of the model.
    """
    from local_operator.session.session import _PERSISTABLE_CUSTOM_TYPES

    assert SESSION_CREDENTIAL_REDACTION_MESSAGE_TYPE in _PERSISTABLE_CUSTOM_TYPES
    row = CustomMessage(
        custom_type=SESSION_CREDENTIAL_REDACTION_MESSAGE_TYPE,
        attribution="system",
        details={"text": "…", "tool": "bash", "shapes": [], "summary": ""},
    )
    assert _is_persistable_message(row) is True


# ---------------------------------------------------------------------------
# the session scratchpad root
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_first_shell_call_can_use_a_pad_that_does_not_exist_yet(tmp_path) -> None:
    """The advertised path is usable on its FIRST use, which is where it failed.

    The export exists so a shell can create directly into the pad, and the idioms
    that says — a bare ``> "$LOCAL_OPERATOR_SCRATCHPAD/x.log"``, the
    ``mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/rig.XXXXXX"`` template the guide
    documents — need the DIRECTORY, not just the name. On a session whose pad had
    never been written to, every one of them failed with ``No such file or
    directory``, at exactly the moment the model was being told where to put its
    scratch, so the recovery it reaches for under that error is ``/tmp`` — the
    behaviour the export was added to prevent. Nothing surfaced it either:
    ``read scratchpad://`` answers ``(0 entries)`` for a root that does not exist.
    Two channels were always fine (``write``/``edit`` create their own parents,
    and ``mkdir -p`` makes the root), which is exactly how the idiom came to look
    tested.

    The pad is made where it is HANDED OVER and nowhere earlier, and this pins
    both halves: it does not exist before the call (the session derives the path
    during construction, where a mkdir would defeat ``defer_materialise`` — see
    ``Transcript`` and ``test_birth_selection_is_durable_only_when_work_is_
    admitted``), and the call itself works. Asserted through the REAL tool on a
    REAL session rather than on the ``mkdir`` call, because the claim is about
    what a shell does with the path the session hands over. The session directory
    is spelled under ``sessions/`` on purpose: that predicate is what decides
    whether a directory is a session store directory at all, so a transcript
    anywhere else has no pad by design.
    """
    from local_operator.tools.registry import create_tools

    session = Session(
        model=MODEL,
        stream_fn=ScriptedStream([[StreamEndEvent(stop_reason="stop")]]),
        tools=[],
        transcript=await asyncio.to_thread(Transcript, tmp_path / "sessions" / "fresh01"),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        context = session._build_tool_context()
        pad = Path(str(context.scratchpad_dir))
        assert not pad.exists(), "deriving the path must not create anything"

        tools = {tool.name: tool for tool in create_tools(context)}
        result = await tools["bash"].execute(
            "c",
            {
                "command": (
                    'echo hi > "$LOCAL_OPERATOR_SCRATCHPAD/first.log" && '
                    'mktemp -d "$LOCAL_OPERATOR_SCRATCHPAD/rig.XXXXXX" && '
                    'cat "$LOCAL_OPERATOR_SCRATCHPAD/first.log"'
                )
            },
            None,
            None,
            context,
        )

        assert result.is_error is False, result.text
        assert "hi" in result.text, result.text
        assert (pad / "first.log").read_text(encoding="utf-8") == "hi\n"
        # The template landed inside the pad, so the rig idiom works with no
        # scratchpad call before it.
        assert [entry for entry in pad.iterdir() if entry.name.startswith("rig.")]
        # ...and it is now a real directory the durable channels can also see.
        assert pad.is_dir()
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_scratchpad_root_is_none_outside_the_session_store(tmp_path) -> None:
    """No pad for a directory that is not under ``sessions/`` — and therefore no
    directory created there either, which is the half that matters once the
    derivation is also a WRITE (an ``--train`` agent directory is zipped whole and
    published, so a scratch folder in one would ship to strangers)."""
    session = Session(
        model=MODEL,
        stream_fn=ScriptedStream([[StreamEndEvent(stop_reason="stop")]]),
        tools=[],
        transcript=await asyncio.to_thread(Transcript, tmp_path / "agents" / "trained"),
        system_blocks_provider=lambda: ["stable"],
    )
    try:
        assert session._build_tool_context().scratchpad_dir is None
        # Neither the name nor the DIRECTORY: the derivation is a write now.
        assert not (tmp_path / "agents" / "trained" / "scratchpad").exists()
    finally:
        await session.dispose()


# ---------------------------------------------------------------------------
# Missing attachment media: a block whose payload is gone must never be sent
# ---------------------------------------------------------------------------
#
# The transcript references media by digest and the store behind it is not
# guaranteed to still hold the bytes — an external cleaner deleted 20,715 of
# the operator's 21,051 payloads. ``_resolve_attachments`` degrades such a
# reference to empty ``data`` (correct: the archive must survive a resume), and
# the empty block then reached the wire as ``data:image/png;base64,``, which is
# what every provider refuses with a permanent 400 — for every turn, and for
# ``/compact`` too, because compaction has to send the history it summarises.
# These tests pin the RENDER seam that stops it, and the archive it leaves alone.


def _large_png_b64() -> str:
    """A VALID PNG comfortably over the store's externalization floor.

    A flat fill compresses to almost nothing, so the image is filled with
    incompressible noise — anything under ``_ATTACHMENT_FLOOR_BYTES`` stays
    inline in the transcript row and there would be no reference to lose.
    """
    import os

    from PIL import Image

    buffer = io.BytesIO()
    Image.frombytes("RGB", (256, 256), os.urandom(256 * 256 * 3)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _missing_media_message(prefix: str = "shot") -> Message:
    return Message(
        role="user",
        content=[
            TextContent(text=prefix),
            ImageContent(data="", mime_type="image/png"),
        ],
    )


def _wire_image_urls(messages: list[Message]) -> list[str]:
    """Every ``image_url`` the OpenAI-compatible client would put on the wire.

    Serialized through the REAL ``_message_to_openai`` rather than by reading
    ``block.data``: the defect was never in the block, it was in the string
    that serializer builds, so the assertion has to be made on that string.
    """
    from local_operator.providers.clients import _message_to_openai

    urls: list[str] = []
    for message in messages:
        content = _message_to_openai(message).get("content")
        if not isinstance(content, list):
            continue
        urls.extend(part["image_url"]["url"] for part in content if part.get("type") == "image_url")
    return urls


def test_a_payload_less_image_becomes_a_notice_and_never_a_wire_block():
    messages, dropped = _without_unresolvable_frames([_missing_media_message()])

    assert dropped == 1
    assert _wire_image_urls(messages) == [], "an empty image block reached the wire"
    assert [getattr(block, "text", None) for block in messages[0].content] == [
        "shot",
        IMAGE_MISSING_MEDIA_NOTICE,
    ]


def test_whitespace_and_corrupt_payloads_count_as_no_bytes():
    """The discriminator is "no decoder finds a byte", not "is the empty string".

    Contrast with ``test_real_bytes_survive_even_when_the_format_is_unrecognised``
    below: garbage that no decoder recovers is dropped, but garbage-SHAPED input
    that a tolerant decode DOES recover real bytes from is kept (round 1 review,
    MAJOR 1). The two tests together are the boundary.
    """
    for payload in ("", "   ", "\n\t", "!!! not base64 !!!"):
        messages, dropped = _without_unresolvable_frames(
            [
                Message(
                    role="user",
                    content=[
                        TextContent(text="x"),
                        ImageContent(data=payload, mime_type="image/png"),
                    ],
                )
            ]
        )
        assert dropped == 1, payload
        assert _wire_image_urls(messages) == [], payload


def test_junk_that_carries_base64_alphabet_characters_is_still_omitted():
    """The tolerant decode is all-or-nothing, not character-ignoring (QA round 2, Q-2).

    ``b64decode(validate=False)`` alone recovers bytes out of prose and markup,
    which flipped these shapes from OMIT to KEEP and put a malformed
    ``data:`` URL on the wire — ``data:image/png;base64,not an image at all``.
    Requiring every character to be in the base64 alphabet before the lenient
    decode restores the refusal without narrowing anything this pass was built
    for, and the wire assertion here is the point: the *rendered* message is
    serialized through the real client and must carry no image block.
    """
    for payload in (
        "not an image at all",
        "<html>error</html>",
        "data:image/png;base64,",
        "not base64 at all !!!",
    ):
        message = Message(
            role="user",
            content=[TextContent(text="x"), ImageContent(data=payload, mime_type="image/png")],
        )
        rendered, dropped = _without_unresolvable_frames([message])
        assert dropped == 1, payload
        assert _wire_image_urls(rendered) == [], payload


def test_a_short_payload_of_alphabet_characters_is_indistinguishable_and_kept():
    """The honest boundary of Q-2's fix, pinned so it is not mistaken for a miss.

    ``"AA"`` and ``"qw"`` are one and the same input to every decode that could
    be asked: both are two alphabet characters that become one byte under the
    tolerant path (``b"\\x00"`` and ``b"\\xab"``). ``"qw"`` MUST be kept — a
    padding-stripped real payload is exactly what the tolerant decode exists
    for — so ``"AA"`` is kept with it. Refusing either would mean refusing real
    media, which is the error this whole function is built to avoid; the
    provider-side strip handles a block the model will not take, whereas a
    wrongly-omitted image is gone for good. Tests the equivalence rather than a
    verdict, so the reason it is kept cannot be lost.
    """
    for payload in ("AA", "qw"):
        message = Message(
            role="user",
            content=[TextContent(text="x"), ImageContent(data=payload, mime_type="image/png")],
        )
        rendered, dropped = _without_unresolvable_frames([message])
        assert dropped == 0, payload
        assert len(_wire_image_urls(rendered)) == 1, payload


def test_a_payload_with_no_bytes_under_any_decode_is_still_omitted():
    """The refusal side of the extended discriminator.

    ``====`` and ``=`` are pure padding: the tolerant decode re-pads and returns
    nothing, so the block is refused exactly as before the third decode existed.
    This is the case that proves the tolerant decoder did not become a way for
    a genuinely byte-less payload to sneak through.
    """
    for payload in ("====", "=", "A===", "========"):
        messages, dropped = _without_unresolvable_frames(
            [
                Message(
                    role="user",
                    content=[
                        TextContent(text="x"),
                        ImageContent(data=payload, mime_type="image/png"),
                    ],
                )
            ]
        )
        assert dropped == 1, payload
        assert _wire_image_urls(messages) == [], payload


def test_real_bytes_survive_even_when_the_format_is_unrecognised():
    """The negative case: proves the discriminator is not too aggressive.

    ``_rebound_history_images`` documents that a block whose header
    ``sniff_image`` cannot name "may be perfectly acceptable to the provider" —
    a HEIF, or a host without Pillow to read the header. Dropping such a block
    destroys real context, so only a payload with no bytes is refused.
    """
    real_png = _sized_png_b64((8, 8))
    # Valid base64 that decodes to non-empty bytes no sniffer we ship knows.
    unknown_format = base64.b64encode(b"\x00\x00\x00\x18ftypmif1" + b"\x11" * 64).decode("ascii")
    # Line-wrapped base64: strict decoding refuses it, a lenient decoder reads
    # it. It holds real bytes, so refusing it here would be the one error this
    # pass must not make — hence the tolerant fallback decode.
    wrapped = "\n".join(textwrap.wrap(real_png, 64))
    # The shapes that BOTH standard decoders refuse while holding real bytes
    # (round 1 review, MAJOR 1): URL-safe alphabet, and standard base64 with its
    # padding stripped or truncated by one character. ``rebound_oversize_image``
    # returns such a block UNCHANGED when its strict decode raises, so this pass
    # must not be the only one in the file that drops it.
    raw = base64.b64decode(real_png)
    url_safe = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    stripped = real_png.rstrip("=")
    truncated = real_png[:-1]
    message = Message(
        role="user",
        content=[
            TextContent(text="look"),
            ImageContent(data=real_png, mime_type="image/png"),
            ImageContent(data=unknown_format, mime_type="image/heif"),
            ImageContent(data=wrapped, mime_type="image/png"),
            ImageContent(data=url_safe, mime_type="image/png"),
            ImageContent(data=stripped, mime_type="image/png"),
            ImageContent(data=truncated, mime_type="image/png"),
        ],
    )
    rendered, dropped = _without_unresolvable_frames([message])

    assert dropped == 0
    assert rendered[0] is message, "an untouched message must not be copied"
    urls = _wire_image_urls(rendered)
    assert len(urls) == 6
    assert all(not url.endswith("base64,") for url in urls), urls


def test_consecutive_missing_frames_collapse_to_one_notice():
    """A snapcompact archive replays dozens of frames between two text edges;
    an identical apology line per frame would cost more than the summary."""
    message = Message(
        role="user",
        content=[
            TextContent(text="shots"),
            ImageContent(data="", mime_type="image/png"),
            ImageContent(data="   ", mime_type="image/png"),
            ImageContent(data="", mime_type="image/png"),
            TextContent(text="tail"),
        ],
    )
    rendered, dropped = _without_unresolvable_frames([message])

    assert dropped == 3
    assert [getattr(block, "text", None) for block in rendered[0].content] == [
        "shots",
        IMAGE_MISSING_MEDIA_NOTICE,
        "tail",
    ]


async def _session_with_lost_media(tmp_path, monkeypatch):
    """A session whose transcript references media the store no longer holds.

    Built the way the product builds it: the image is externalized on append,
    the store's payload is deleted out from under the reference (exactly the
    external cleaner's effect), and replay resolves the digest to ``None``.
    Drives ``_resolve_attachments`` through ``build_llm_history`` so the fix is
    proven at the real seam rather than on a hand-made empty block.

    The payload must clear ``transcript._ATTACHMENT_FLOOR_BYTES`` or it stays
    inline in the row and there is no reference to lose: hence incompressible
    noise rather than a flat fill, which a 1 KiB floor would not even notice.
    """
    store_root = tmp_path / "attachments"
    monkeypatch.setattr("local_operator.session.attachments.attachments_dir", lambda: store_root)
    transcript = Transcript(tmp_path / "session")
    transcript._attachments = AttachmentStore(store_root)
    payload = _large_png_b64()
    assert len(payload) > 1024, "the payload must clear the externalization floor"
    await transcript.append_message(
        Message(
            role="user",
            content=[
                TextContent(text="the shot"),
                ImageContent(data=payload, mime_type="image/png"),
            ],
        )
    )
    assert list(store_root.glob("*.bin")), "the payload must have been externalized"
    for path in store_root.glob("*"):
        path.unlink()

    replayed = transcript.build_llm_history()
    assert any(
        isinstance(block, ImageContent) and block.data == ""
        for message in replayed
        if isinstance(message, Message)
        for block in message.content
    ), "replay must degrade the lost reference to empty data — the premise of the bug"

    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    session._context.messages = replayed
    return session, transcript


@pytest.mark.asyncio
async def test_render_history_omits_a_payload_the_store_lost(tmp_path, monkeypatch):
    session, transcript = await _session_with_lost_media(tmp_path, monkeypatch)

    rendered = session._render_history(list(session._context.messages))

    assert _wire_image_urls(rendered) == [], "the empty image still reached the wire"
    assert any(
        getattr(block, "text", None) == IMAGE_MISSING_MEDIA_NOTICE
        for message in rendered
        for block in message.content
    )
    # The ARCHIVE keeps its digest reference at this point — and across
    # subsequent prune folds too (see test_the_digest_reference_survives_a_prune_fold
    # below) — so /export, a fork, and a session rehydrated from a RESTORED
    # store still see the image.
    assert '"attachment"' in transcript.path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_the_digest_reference_survives_a_prune_fold(tmp_path, monkeypatch):
    """The attachment digest reference survives ``build_llm_history`` + ``compact_file``.

    ``_resolve_attachments`` deep-copies payloads instead of mutating resident
    entries in place, so replaying a missing attachment and then running a
    prune fold rewrites the file while keeping the original ``"attachment"``
    digest intact — neither overwritten by an empty placeholder nor replaced
    with inline base64.
    """
    store_root = tmp_path / "attachments"
    monkeypatch.setattr("local_operator.session.attachments.attachments_dir", lambda: store_root)
    transcript = Transcript(tmp_path / "session")
    transcript._attachments = AttachmentStore(store_root)
    raw_b64 = _large_png_b64()
    await transcript.append_message(
        Message(
            role="user",
            content=[
                TextContent(text="the shot"),
                ImageContent(data=raw_b64, mime_type="image/png"),
            ],
        )
    )
    await transcript.append_message(Message.assistant("a reply long enough to prune " * 20))
    for path in store_root.glob("*"):
        path.unlink()

    assert '"attachment"' in transcript.path.read_text(encoding="utf-8")

    transcript.build_llm_history()  # must not mutate the resident entry in place

    await transcript.append_prune(transcript._entries[1].id, "[pruned]")
    reclaimed = await transcript.compact_file(min_reclaim_bytes=0)

    assert reclaimed > 0, "the fold must have actually rewritten the file"
    after_fold = transcript.path.read_text(encoding="utf-8")
    assert '"attachment"' in after_fold
    assert raw_b64 not in after_fold
    assert '"data":""' not in after_fold


@pytest.mark.asyncio
async def test_render_history_omits_missing_media_on_the_keep_images_path(tmp_path, monkeypatch):
    """``keep_images=True`` is compaction's kept-window rebuild — the path that
    must not bake the hole into the live context, and the path that used to
    send the empty block and earn the 400 for ``/compact`` itself."""
    session, _transcript = await _session_with_lost_media(tmp_path, monkeypatch)

    rendered = session._render_history(list(session._context.messages), keep_images=True)

    assert _wire_image_urls(rendered) == []
    assert any(
        getattr(block, "text", None) == IMAGE_MISSING_MEDIA_NOTICE
        for message in rendered
        for block in message.content
    )


@pytest.mark.asyncio
async def test_render_for_compaction_omits_missing_media(tmp_path, monkeypatch):
    """``/compact`` failed identically because it sends the history it is
    summarising; the fix has to reach the compaction render too."""
    session, _transcript = await _session_with_lost_media(tmp_path, monkeypatch)

    rendered = session._render_for_compaction()

    assert _wire_image_urls(rendered) == []


@pytest.mark.asyncio
async def test_a_real_image_on_the_keep_images_path_still_reaches_the_wire(tmp_path):
    """The companion negative case at the session level: the pass must not be
    silently dropping every image it sees."""
    session = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    session._context.messages = [
        Message(
            role="user",
            content=[
                TextContent(text="look"),
                ImageContent(data=_sized_png_b64((8, 8)), mime_type="image/png"),
            ],
        )
    ]

    rendered = session._render_history(list(session._context.messages), keep_images=True)

    assert len(_wire_image_urls(rendered)) == 1


@pytest.mark.asyncio
async def test_the_loss_is_announced_once_per_session(tmp_path, monkeypatch):
    session, _transcript = await _session_with_lost_media(tmp_path, monkeypatch)
    notices: list[NoticeEvent] = []
    session.subscribe(
        lambda event: notices.append(event) if isinstance(event, NoticeEvent) else None
    )

    for _ in range(3):
        session._render_history(list(session._context.messages))
    await wait_for(lambda: any(event.text == MISSING_MEDIA_NOTICE for event in notices))

    assert [event.text for event in notices] == [MISSING_MEDIA_NOTICE]


async def _dispose_with_flagged_run(
    directory: Path, *, after_success: bool, produced: bool, dispatched: bool, carried: bool
) -> Path:
    """Boot a real session with a turn parked in ``_prepare_system_blocks``,
    stamp the v3 decision inputs, then dispose it.

    The parked state is the deterministic in-flight one: token minted,
    ``attention_started`` written, ``_turn_task`` live, no request built and no
    prompt-provenance race (``is_streaming`` flips before the pump's first
    iteration — see ``test_cut_off_turns``'s helper for the measured reason the
    wait must not be on it). The three inputs are stamped directly because this
    matrix pins the DECISION — which arm the disposal takes for a given set of
    facts — while the e2e cells pin the real machinery that produces them
    (``tests/e2e/test_delivery_during_leave_e2e.py``; v3, 2026-09-30).
    """
    directory.mkdir(parents=True, exist_ok=True)
    session = make_session(directory, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    await session.async_init()
    parked = asyncio.Event()
    release = asyncio.Event()
    original = session._prepare_system_blocks

    async def gated(*args: Any, **kwargs: Any) -> Any:
        parked.set()
        await release.wait()
        return await original(*args, **kwargs)

    session._prepare_system_blocks = gated  # type: ignore[method-assign]
    task = asyncio.ensure_future(session.prompt("a run the disposal meets"))
    await asyncio.wait_for(parked.wait(), timeout=10)
    session._attention_run_after_settled_success = after_success
    session._attention_run_produced = produced
    session._attention_run_request_dispatched = dispatched
    session._attention_run_carried_prompt = carried
    dispose_task = asyncio.ensure_future(session.dispose())
    # The parked run only unwinds once the abort lands; release it there so the
    # disposal's bounded wait sees a turn that is really ending.
    while not (session._signal is not None and session._signal.aborted):
        await asyncio.sleep(0.005)
    release.set()
    await asyncio.wait_for(dispose_task, timeout=10)
    await asyncio.wait_for(asyncio.shield(task), timeout=10)
    return session._transcript.directory


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("after_success", "produced", "dispatched", "carried", "expected_kind", "expected_cause"),
    [
        # v3 (2026-09-30): a post-completion admission that produced nothing
        # settles SILENTLY even though its request reached the provider — no
        # verdict is assertable about a run that was cut before it did anything
        # (the nine exec teardowns).
        (True, False, True, False, None, ""),
        # …or CLOSES neutrally when it carried a person's/peer's ask, because
        # that ask was real even though nothing was spent on it. The closure
        # OUTRANKS the dispatched arm above it in the chain, which is the
        # point: the run followed a delivered completion, so there is nothing
        # to cut off on the reader's screen.
        (True, False, True, True, "closed", "disposed"),
        # A run that PRODUCED something keeps the honest error: the arm must
        # never widen into "any disposal after a completion is neutral".
        (True, True, True, False, "error", "disposed"),
        # No settled success behind it: the v2 arms decide, unchanged.
        (False, False, True, False, "error", "disposed"),
        # The v2 carried arm itself (pre-dispatch, no settled success): still
        # the neutral closure — this matrix only moved the NEW arm in.
        (False, False, False, True, "closed", "disposed"),
    ],
)
async def test_the_post_completion_dispose_decision_matrix(
    tmp_path: Path,
    after_success: bool,
    produced: bool,
    dispatched: bool,
    carried: bool,
    expected_kind: str | None,
    expected_cause: str,
) -> None:
    """The v3 decision matrix, read off the store a successor reads.

    The new arm sits AFTER the deliberate-stop clause and BEFORE the dispatched
    one (``Session.dispose``): a post-completion admission that produced
    nothing settles neutral whether or not its request reached the provider —
    which is the whole case-3 point, because the cancelled-in-flight request IS
    a dispatch — while a produced run, and any run with no settled success
    behind it, keeps the previous verdicts.
    """
    from local_operator.session.attention import AttentionStore, conversation_identity

    directory = tmp_path / "sessions" / f"matrix-{after_success}-{produced}-{dispatched}-{carried}"
    transcript_dir = await _dispose_with_flagged_run(
        directory,
        after_success=after_success,
        produced=produced,
        dispatched=dispatched,
        carried=carried,
    )

    # ``make_session`` roots the transcript at ``tmp_path/"sess"``; the store
    # row is keyed by THAT identity, not by the sessions root this matrix
    # creates for the disposal.
    state = AttentionStore().state(conversation_identity(transcript_dir))
    assert state["kind"] == expected_kind, state
    assert state["cause"] == expected_cause, state


def test_the_run_output_predicate_counts_readers_visible_output_only() -> None:
    """``_arms_attention_run_output`` — the one definition of "produced".

    The disposal's neutral arm reads this mark, so each exclusion is load
    bearing: the cancelled-before-anything tail is an assistant message with an
    EMPTY content list and no calls (never a reader-visible word), the run's own
    markers are custom entries that never pass through ``_persist_new_messages``
    at all, and a user message is an input. A tool result counts however small —
    a result IS output.
    """
    from local_operator.session.session import _arms_attention_run_output

    empty_tail = Message(role="assistant", content=[])
    prose = Message(role="assistant", content=[TextContent(text="partial")])
    calling = Message(role="assistant", content=[], tool_calls=[ToolCall(id="c1", name="view")])
    result = Message(role="tool", content=[TextContent(text="ok")], tool_call_id="c1")
    ask = Message(role="user", content=[TextContent(text="do the thing")])

    assert not _arms_attention_run_output(empty_tail)
    assert _arms_attention_run_output(prose)
    assert _arms_attention_run_output(calling)
    assert _arms_attention_run_output(result)
    assert not _arms_attention_run_output(ask)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("predecessor_kind", "expected"),
    [
        # Only a SETTLED SUCCESS arms the post-completion arm: the masking
        # problem is a disposal superseding a delivered completion.
        ("complete", True),
        # Every non-complete settlement is a cut receipt, not a success — and a
        # run that follows one must keep the v2 verdicts (agent review round 1,
        # MINOR-2: this pin was missing; the gate was exercised only through
        # ``complete``).
        ("error", False),
        ("closed", False),
        ("retired", False),
    ],
)
async def test_the_after_settled_success_snapshot_reads_complete_only(
    tmp_path: Path, predecessor_kind: str, expected: bool
) -> None:
    """The snapshot gate, read at the pipeline head where the arm reads it.

    A ``completion_attention`` marker is seeded as the conversation's newest
    settlement — the ``error|disposed`` predecessor is the case-3 shape's
    honest sibling and the one a widening bug would mis-arm — and a run is then
    started and parked in ``_prepare_system_blocks``. The head has already
    appended this run's own ``attention_started``, so the read below is exactly
    the one ``Session.dispose`` will later consume.
    """
    from local_operator.session.attention import (
        ATTENTION_CUSTOM_TYPE,
        conversation_identity,
    )

    directory = tmp_path / "sessions" / f"snapshot-{predecessor_kind}"
    directory.mkdir(parents=True, exist_ok=True)
    session = make_session(directory, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    await session.async_init()
    await session._transcript.append_custom(
        ATTENTION_CUSTOM_TYPE,
        {
            "conversation_id": conversation_identity(session._transcript.directory),
            "token": "predecessor-token",
            "anchor": "predecessor-anchor",
            "kind": predecessor_kind,
            "cause": "disposed" if predecessor_kind in ("error", "closed", "retired") else "",
            "reason": "",
            "notify": False,
        },
    )
    parked = asyncio.Event()
    release = asyncio.Event()
    original = session._prepare_system_blocks

    async def gated(*args: Any, **kwargs: Any) -> Any:
        parked.set()
        await release.wait()
        return await original(*args, **kwargs)

    session._prepare_system_blocks = gated  # type: ignore[method-assign]
    task = asyncio.ensure_future(session.prompt("a run that follows a settlement"))
    await asyncio.wait_for(parked.wait(), timeout=10)
    # READ LEVEL: the snapshot was taken at the head, before this run's own
    # marker — see the cell's docstring for which marker is newest here.
    assert session._attention_run_after_settled_success is expected
    dispose_task = asyncio.ensure_future(session.dispose())
    while not (session._signal is not None and session._signal.aborted):
        await asyncio.sleep(0.005)
    release.set()
    await asyncio.wait_for(dispose_task, timeout=10)
    await asyncio.wait_for(asyncio.shield(task), timeout=10)


@pytest.mark.asyncio
async def test_a_dismissal_receipt_does_not_clear_a_stop_but_a_decline_does(tmp_path):
    """D2 (design docs/design/ask-nonblocking.md §15): tidying an ask is not a new
    instruction. A ``dismissed`` ask_response is stopped-work residue; a decline
    hands the decision back and stays fresh intent."""
    from local_operator.harness.message_types import ASK_RESPONSE_MESSAGE_TYPE
    from local_operator.session.session import Session

    def row(status: str) -> CustomMessage:
        return CustomMessage(
            custom_type=ASK_RESPONSE_MESSAGE_TYPE,
            attribution="user",
            id=f"ask-response-{status}",
            details={"ask_id": "a-1", "status": status},
        )

    assert Session._is_stopped_work_residue([row("dismissed")]) is True
    assert Session._is_stopped_work_residue([row("declined")]) is False
    assert Session._is_stopped_work_residue([row("answered")]) is False


def test_the_dismissal_batch_predicate_is_shared_by_both_rules():
    """SA-D4: the idle delivery arm and the residue rule ask ONE question.

    A batch that mixes a dismissal with anything else is not a dismissal batch:
    the rest of it is fresh intent, and both callers must see that.
    """
    from local_operator.harness.message_types import ASK_RESPONSE_MESSAGE_TYPE
    from local_operator.session.session import Session

    def row(status: str, kind: str = ASK_RESPONSE_MESSAGE_TYPE) -> CustomMessage:
        return CustomMessage(
            custom_type=kind,
            attribution="user",
            id=f"ask-response-{status}",
            details={"ask_id": "a-1", "status": status},
        )

    assert Session._is_dismissal_batch([row("dismissed")]) is True
    assert Session._is_dismissal_batch([row("dismissed"), row("dismissed")]) is True
    assert Session._is_dismissal_batch([]) is False
    assert Session._is_dismissal_batch([row("dismissed"), row("declined")]) is False
    mixed = [row("dismissed"), row("x", kind=JOB_RESULT_MESSAGE_TYPE)]
    assert Session._is_dismissal_batch(mixed) is False
    # The residue rule agrees on the same rows, which is the point of sharing.
    assert Session._is_stopped_work_residue([row("dismissed"), row("declined")]) is False


@pytest.mark.asyncio
async def test_an_idle_dismissal_is_held_without_a_turn(tmp_path):
    """SA-D4: an idle live runtime takes the receipt durably and buys NO turn.

    The dismissal is a tidy-up; spending a paid turn so the agent can say "noted"
    is work nobody asked for. The row still reaches the model — the next real turn
    reads it out of the live context — which the e2e covers end to end; this cell
    pins the cost (zero provider calls) and the durability.
    """
    from local_operator.harness.message_types import ASK_RESPONSE_MESSAGE_TYPE
    from local_operator.session.session import Session

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(2)])
    session = make_session(tmp_path, stream)
    try:
        receipt = CustomMessage(
            custom_type=ASK_RESPONSE_MESSAGE_TYPE,
            attribution="user",
            id="ask-response-a-1",
            details={"ask_id": "a-1", "status": "dismissed", "reason": "moot"},
        )
        await session.deliver_ask_messages([receipt])
        # Held, not run: no provider call, no turn lock, no agent start.
        await asyncio.sleep(0.1)
        assert stream.requests == [], "a dismissal must not spend a turn"
        assert not session._turn_lock.locked()
        assert session.transcript.has_entry("ask-response-a-1")
        assert Session._is_dismissal_batch([receipt]) is True
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_an_idle_answer_still_opens_its_turn(tmp_path):
    """The idle arm is DISMISSAL-ONLY. An answer is fresh intent and keeps the
    turn that delivers it (the pre-SA-D4 behaviour, unchanged)."""
    from local_operator.harness.message_types import ASK_RESPONSE_MESSAGE_TYPE

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(2)])
    session = make_session(tmp_path, stream)
    try:
        await session.deliver_ask_messages(
            [
                CustomMessage(
                    custom_type=ASK_RESPONSE_MESSAGE_TYPE,
                    attribution="user",
                    id="ask-response-a-2",
                    details={"ask_id": "a-2", "status": "answered", "answers": {"q0": ["yes"]}},
                )
            ]
        )
        for _ in range(200):
            if stream.requests:
                break
            await asyncio.sleep(0.02)
        assert stream.requests, "an answer must still open the turn that delivers it"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_user_message_stamp_counts_only_the_operators_own_words(tmp_path):
    """SA-D7: the ask card's count is over ADMITTED operator messages.

    Typed prompts and steers count; harness chrome (a goal continuation, an
    injected loop prompt) does not, and one row admitted twice counts once.
    """
    from local_operator.compaction.cutpoint import RENDERED_INJECTION_KEY

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(4)])
    session = make_session(tmp_path, stream)
    try:
        asked_at = int(time.time() * 1000)
        assert session.ask_context_line(asked_at) is None, "no messages yet -> no line"

        await session.prompt("first")
        await session.prompt("second")
        pair = session.ask_context_line(asked_at)
        assert pair is not None
        since, latest = pair
        assert since == 2, pair
        assert latest == session.latest_user_message_at()
        assert latest is not None and latest >= asked_at

        # A message stamped as harness-injected is not the operator writing.
        injected = Message.user("spooled owner prompt")
        injected.provider_payload = {RENDERED_INJECTION_KEY: True}
        session._note_admitted_user_message(injected)
        assert session.ask_context_line(asked_at)[0] == 2  # type: ignore[index]

        # The same row admitted twice counts once (two admission sites).
        steer = Message.user("third")
        session._note_admitted_user_message(steer)
        session._note_admitted_user_message(steer)
        assert session.ask_context_line(asked_at)[0] == 3  # type: ignore[index]

        # An ask OLDER than every admission counts them all, exactly — the ring
        # has dropped nothing, so the answer is a fact rather than "unknown".
        newest = session.latest_user_message_at() or 0
        assert session.ask_context_line(asked_at - 10_000_000) == (3, newest)
        # And an ask NEWER than every message is exactly zero (the ask is the
        # newest thing in the conversation).
        assert session.ask_context_line(newest + 1) == (0, newest)
        # Once the ring has dropped an entry, an ask older than what it retains is
        # no longer countable and says so rather than undercounting.
        session._user_message_stamp_truncated = True
        assert session.ask_context_line(asked_at - 10_000_000) is None
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_the_user_message_stamp_is_identical_across_a_restart(tmp_path):
    """R1-3: the live stamp and the replay seed are the SAME NUMBER per row.

    The count is compared with ``>`` against an ask's ``created_at``, so a
    millisecond of drift across a restart could flip a message that arrived in the
    ask's own millisecond — QA measured a 1 ms gap when the live path read the
    wall clock and the seed read ``entry.ts``. Both now read ``entry.ts`` through
    one conversion (:meth:`Session._operator_message_stamp_ms`), so a restart over
    the same directory reproduces the pairs exactly.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")] for _ in range(2)])
    session = make_session(tmp_path, stream)
    try:
        await session.prompt("first")
        await session.prompt("second")
        live = list(session._user_messages)
        assert len(live) == 2
    finally:
        await session.dispose()

    revived = make_session(tmp_path, ScriptedStream([[StreamEndEvent(stop_reason="stop")]]))
    try:
        assert list(revived._user_messages) == live, "the seed moved a stamp across the restart"
        assert revived.latest_user_message_at() == live[-1][1]
    finally:
        await revived.dispose()


@pytest.mark.asyncio
async def test_ask_agent_running_is_false_only_for_a_stopped_idle_session(tmp_path):
    """D6 predicate: pending abort AND no turn in flight. Idle-without-abort and
    mid-turn are both "running"."""
    stream = ScriptedStream(answer_then_bare_stops(2))
    session = make_session(tmp_path, stream)
    assert session.ask_agent_running() is True  # idle, never stopped
    session.abort("interrupted")
    assert session.ask_agent_running() is False  # stop pending, nothing running
    session._is_streaming = True
    assert session.ask_agent_running() is True  # the turn is still unwinding
    session._is_streaming = False
    await session._turn_lock.acquire()
    try:
        assert session.ask_agent_running() is True
    finally:
        session._turn_lock.release()
    await session.prompt("hello")  # a fresh prompt clears the stop
    assert session.ask_agent_running() is True
    await session.dispose()


@pytest.mark.asyncio
async def test_compaction_summary_never_receives_the_garbled_tool_name(tmp_path):
    """The compaction span is sanitised before the summary prompt is built.

    ``build_compaction_prompt`` renders each call's name and each error's
    tool name and text, so an unsanitised span handed the compaction model the
    raw garble — and a summary that kept it re-entered durable history in the
    compaction marker (review round 1, R1). The span the summarizer sees must
    be the sanitised view; the caller's list stays untouched.
    """
    from local_operator.compaction import api as compaction_api

    stream = ScriptedStream([[StreamEndEvent(stop_reason="stop")]])
    executed: list[str] = []
    session = make_session(tmp_path, stream, tools=[echo_tool(executed, name="bash")])
    try:
        span = [
            Message.user("go"),
            Message(
                role="assistant",
                content=[TextContent(text="running it")],
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="bashLecture",
                        arguments={"command": "echo hi"},
                    )
                ],
            ),
            Message(
                role="tool",
                content=[TextContent(text="Tool not found: bashLecture")],
                tool_call_id="c1",
                tool_name="bashLecture",
                is_error=True,
            ),
        ]
        seen: list[list[Message]] = []

        async def summarize(messages, complete_fn, previous_summary=None):
            seen.append(list(messages))
            return "SUMMARY"

        fake_api = types.SimpleNamespace(
            split_leading_marker=compaction_api.split_leading_marker,
            summarize_messages=summarize,
        )
        summary, _ = await session._produce_summary(fake_api, list(span), "context-full")
        assert summary == "SUMMARY"
        assert len(seen) == 1
        prompt = compaction_api.build_compaction_prompt(seen[0])
        assert "Lecture" not in prompt
        names = [c.name for m in seen[0] if m.role == "assistant" for c in m.tool_calls]
        assert names == ["bash"]
        # The caller's history is untouched (request-copy only).
        assert span[1].tool_calls[0].name == "bashLecture"
        assert span[2].text == "Tool not found: bashLecture"
    finally:
        await session.dispose()


@pytest.mark.asyncio
async def test_bridge_dispatch_context_freezes_resolved_profile_switch(tmp_path):
    from types import SimpleNamespace

    runtime = SimpleNamespace(session_agent_display="Birth agent")
    session = make_session(tmp_path, ScriptedStream([[]]), bridge_runtime=runtime)
    before = session._build_tool_context()
    assert before.bridge_session_agent_display == "Birth agent"
    session._stamp_agent_brief("resolved instructions", "Switched agent")
    after = session._build_tool_context()
    assert after.bridge_runtime is before.bridge_runtime is runtime
    assert before.bridge_session_agent_display == "Birth agent"
    assert after.bridge_session_agent_display == "Switched agent"
    # A later detach must not resurrect the birth or endpoint name.
    session.clear_agent_profile()
    assert session._build_tool_context().bridge_session_agent_display is None
    await session.dispose()
