"""AgentLoop tests: full turn shape, tool pairing on abort/length, steering
interrupts, validation errors back to the model, gates, follow-ups."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import Counter
from typing import Any, Literal

import httpx
import pytest

import local_operator.harness.loop as loop_module
from local_operator.harness.loop import (
    ABORT_DRAIN_TIMEOUT_S,
    CONTINUE_TRUNCATED_ANSWER_PROMPT,
    EMPTY_PROVIDER_RETRY_NOTICE_TEXT,
    LENGTH_ENDED_CALL_RESULT_TEXT,
    LENGTH_STOP_RECOVERY_PROMPT,
    MAX_CONNECTIVITY_CONTINUATIONS,
    STEERING_INTERRUPT_POLL_S,
    TRUNCATED_RESULT_TEXT,
    WORDLESS_STOP_RECOVERY_PROMPT,
    AgentLoop,
    LoopContext,
    _consume_claim,
    _get_before_timeout,
    validate_tool_arguments,
)
from local_operator.harness.message_types import TODO_REMINDER_MESSAGE_TYPE
from local_operator.harness.rows import (
    assistant_stop_notice,
    harness_chrome_prompts,
    is_harness_chrome,
    output_limit_call_receipt,
)
from local_operator.harness.types import (
    DEFAULT_TURN_OUTPUT_TOKENS,
    FAULT_KEY,
    OUTPUT_LIMIT_ARGUMENTS,
    OUTPUT_LIMIT_KEY,
    OUTPUT_LIMIT_TURN,
    QUIET_TURN_KEY,
    AbortSignal,
    AgentEndEvent,
    AgentTool,
    AgentToolUpdate,
    Aside,
    ChatRequest,
    CustomMessage,
    LoopConfig,
    Message,
    MessageStartEvent,
    MessageUpdateEvent,
    ModelSpec,
    NoticeEvent,
    ReasoningDeltaEvent,
    StreamEndEvent,
    StreamEvent,
    StreamModelEvent,
    StreamProseEndEvent,
    StreamReasoningDelta,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolCall,
    ToolCallComposeEvent,
    ToolContext,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolResult,
    TurnEndEvent,
    TurnStartEvent,
    Usage,
    turn_output_budget,
)
from local_operator.incidents import OUTPUT_LIMIT_CAUSE
from local_operator.providers.failover import (
    MAX_MEDIA_DOWNLOAD_RETRIES,
    ProviderError,
    _mark_mid_stream_connectivity,
    stream_with_failover,
    wrap_transport_error,
)
from local_operator.tools.registry import create_tools

MODEL = ModelSpec(provider="test", model_id="m")


class _ControlledDeadline:
    """Keep the abort drain live until a test-controlled parking boundary."""

    def __init__(self, parked: asyncio.Event) -> None:
        self.parked = parked

    def __sub__(self, _now: float) -> float:
        return -1.0 if self.parked.is_set() else 60.0


class ControlledDrainBudget:
    """Replace the numeric drain budget without adding a production test seam."""

    def __init__(self, parked: asyncio.Event) -> None:
        self.parked = parked

    def __radd__(self, _now: float) -> _ControlledDeadline:
        return _ControlledDeadline(self.parked)


class ScriptedStream:
    """Fake stream_fn: replays a per-call script of StreamEvents and records
    every ChatRequest it receives."""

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


def echo_tool(
    executed: list[str],
    name: str = "echo",
    concurrency: Literal["shared", "exclusive"] = "shared",
    delay: float = 0.0,
) -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):
        if delay:
            await asyncio.sleep(delay)
        executed.append(name)
        return ToolResult(
            tool_call_id=tool_call_id, tool_name=name, content=[TextContent(text=f"ok:{args}")]
        )

    return AgentTool(
        name=name,
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
        concurrency=concurrency,
        execute=execute,
    )


def make_config(stream_fn, **kwargs) -> LoopConfig:
    defaults: dict[str, Any] = dict(
        model=MODEL,
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        stream_fn=stream_fn,
    )
    defaults.update(kwargs)
    return LoopConfig(**defaults)


def tool_call_delta(index: int, *, id: str | None = None, name: str | None = None, args: str = ""):
    return StreamToolCallDelta(index=index, id=id, name=name, argument_delta=args)


@pytest.mark.asyncio
async def test_output_envelope_closes_transport_and_retires_pending_calls() -> None:
    """Neither an intact pending call nor a malformed sibling runs after a local refusal."""
    from local_operator.providers.clients import OpenAICompatClient

    closed: list[bool] = []
    executed: list[str] = []

    class Runaway(httpx.AsyncByteStream):
        async def __aiter__(self):
            for calls in [
                [
                    {
                        "index": 0,
                        "id": "call_intact",
                        "function": {"name": "echo", "arguments": '{"text":"ok"}'},
                    }
                ],
                [
                    {
                        "index": 1,
                        "id": "call_partial",
                        "function": {"name": "echo", "arguments": '{"text":"' + "x" * 200000},
                    }
                ],
            ]:
                payload = {"choices": [{"delta": {"tool_calls": calls}}]}
                yield ("data: " + json.dumps(payload) + "\n\n").encode()
                await asyncio.sleep(0)
            await asyncio.Event().wait()

        async def aclose(self):
            closed.append(True)

    def server(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=Runaway(), headers={"content-type": "text/event-stream"})

    spec = ModelSpec(provider="radient", model_id="auto", max_output_tokens=1024)
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        client = OpenAICompatClient("https://test.invalid/v1", http_client=http)

        def stream(request: ChatRequest, signal: AbortSignal | None):
            return client.stream(request, "test-token")

        events = [
            event
            async for event in AgentLoop().run(
                [Message.user("read metadata")],
                LoopContext(system_blocks=[], messages=[], tools=[echo_tool(executed)]),
                make_config(stream, model=spec),
                None,
            )
        ]
    end = next(event for event in events if isinstance(event, AgentEndEvent))
    assert "local output resource envelope" in (end.error or "")
    assert not end.aborted
    assert closed == [True]
    assert executed == []
    assert any(isinstance(event, ToolCallComposeEvent) for event in events)
    assert not any(isinstance(event, ToolExecutionStartEvent) for event in events)


@pytest.mark.asyncio
async def test_leaked_tool_markup_never_reaches_transcript_render_or_replay() -> None:
    """radient/auto leaks DeepSeek tool-call markup into ``delta.content`` beside a
    correct structured call. Through the real client and loop, neither the live
    deltas, the persisted assistant text, nor the next request's native replay
    may carry it; a turn that was ONLY markup persists as a tool-only turn."""
    from local_operator.providers.clients import OpenAICompatClient

    dsml = "\uff5cDSML\uff5c"

    def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
        payload = {"id": "gen-1", "choices": [{"delta": delta, "finish_reason": finish}]}
        return "data: " + json.dumps(payload) + "\n\n"

    def call(call_id: str, text: str) -> dict[str, Any]:
        arguments = json.dumps({"text": text})
        function = {"name": "echo", "arguments": arguments}
        return {"tool_calls": [{"index": 0, "id": call_id, "function": function}]}

    turns = [
        # Prose, then DSML residue split mid-token across chunks.
        [
            chunk({"reasoning_content": "Look it up."}),
            chunk({"content": "Checking the record."}),
            chunk({"content": "\n\n\uff5cDS"}),
            chunk({"content": 'ML\uff5c parameter name="text" str'}),
            chunk({"content": 'ing="true">alpha'}),
            chunk(call("call_1", "alpha"), "tool_calls"),
        ],
        # Nothing but a bare parameter tail: no DSML token at all.
        [
            chunk({"reasoning_content": "Again."}),
            chunk({"content": 'parameter name="text" string="true">beta'}),
            chunk(call("call_2", "beta"), "tool_calls"),
        ],
        [chunk({"content": "All done."}), chunk({}, "stop")],
    ]
    bodies: list[dict[str, Any]] = []

    def server(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        body = "".join(turns[len(bodies) - 1]) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    executed: list[str] = []
    spec = ModelSpec(provider="radient", model_id="auto", max_output_tokens=1024)
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        client = OpenAICompatClient("https://test.invalid/v1", http_client=http)

        def stream(request: ChatRequest, signal: AbortSignal | None):
            return client.stream(request, "test-token")

        events = [
            event
            async for event in AgentLoop().run(
                [Message.user("look it up")],
                LoopContext(system_blocks=[], messages=[], tools=[echo_tool(executed)]),
                make_config(stream, model=spec),
                None,
            )
        ]

    assert executed == ["echo", "echo"]
    rendered = "".join(e.delta for e in events if isinstance(e, MessageUpdateEvent) and e.delta)
    assert rendered == "Checking the record.All done."
    end = next(event for event in events if isinstance(event, AgentEndEvent))
    assistants = [m for m in end.messages if isinstance(m, Message) and m.role == "assistant"]
    assert [m.content for m in assistants[:2]] == [
        [TextContent(text="Checking the record.")],
        [],
    ]
    assert [m.tool_calls[0].arguments for m in assistants[:2]] == [
        {"text": "alpha"},
        {"text": "beta"},
    ]
    # The replayed history is clean, AND the native reasoning still rides along:
    # its fingerprint matched the persisted text, so it was not discarded.
    replayed = [m for m in bodies[2]["messages"] if m["role"] == "assistant"]
    assert [m.get("content") for m in replayed] == ["Checking the record.", None]
    assert [m.get("reasoning_content") for m in replayed] == ["Look it up.", "Again."]
    assert dsml not in json.dumps(bodies) and "parameter name" not in json.dumps(bodies)


@pytest.mark.asyncio
async def test_full_turn_text_tool_text():
    """Stream emits text, then a tool call (deltas split), then more text;
    after execution the model stops. Assert event order and final messages."""
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="Hello "),
                tool_call_delta(0, id="call_1", name="echo"),
                tool_call_delta(0, args='{"text":'),
                tool_call_delta(0, args='"hi"}'),
                StreamTextDelta(delta="world"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="Done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    config = make_config(stream)
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, config, None):
        events.append(event)

    types = [e.type for e in events]
    assert types == [
        "agent_start",
        "turn_start",
        "message_start",
        "message_update",
        # The model announces the call it is composing as soon as the tool's
        # NAME is known — long before the call exists for a large argument. A UI
        # with nothing between `message_end` and `tool_execution_start` has
        # nothing to paint while the arguments stream, which is the frozen frame
        # this event was added to remove.
        "tool_call_compose",
        "message_update",
        # The second is the end-of-stream flush: whatever the throttle swallowed
        # is announced before the call becomes an execution, so the row never
        # under-reports what the model actually wrote.
        "tool_call_compose",
        "message_end",
        "tool_execution_start",
        "tool_execution_end",
        "turn_end",
        "turn_start",
        "message_start",
        "message_update",
        "message_end",
        "turn_end",
        "agent_end",
    ]
    assert executed == ["echo"]

    final = events[-1]
    assert isinstance(final, AgentEndEvent)
    assert not final.aborted
    assert len(final.messages) == 3  # assistant1, tool result, assistant2

    assistant1 = final.messages[0]
    assert isinstance(assistant1, Message)
    assert assistant1.text == "Hello world"
    assert len(assistant1.tool_calls) == 1
    assert assistant1.tool_calls[0].name == "echo"
    assert assistant1.tool_calls[0].arguments == {"text": "hi"}
    assert assistant1.tool_calls[0].raw_arguments == '{"text":"hi"}'

    tool_msg = final.messages[1]
    assert isinstance(tool_msg, Message)
    assert tool_msg.role == "tool"
    assert tool_msg.tool_call_id == assistant1.tool_calls[0].id

    last = context.messages[-1]
    assert isinstance(last, Message)
    assert last.text == "Done"
    # System blocks and converted messages reached the provider.
    assert stream.requests[0].system_blocks == ["sys"]
    assert stream.requests[0].messages[0].text == "go"


@pytest.mark.asyncio
async def test_a_reasoning_delta_reaches_the_front_end_and_no_message() -> None:
    """Reasoning is PUBLISHED as an event and stays out of every message.

    Both halves are load-bearing, and they fail in opposite directions:

    * a harness that drops ``StreamReasoningDelta`` leaves the model's whole
      reasoning phase invisible (the operator's 3-5 s of nothing, measured at
      455 ms of hidden wait on a 102-token prompt and 1,750 ms on a 142k-token
      one), so the event must be yielded, as it arrives, attributed to the
      message being streamed;
    * a harness that treats it as content would append the model's private
      thinking to the answer -- the loop is the one consumer that could do that
      silently. What must never carry the fragment is any ``message`` field:
      the transcript, the summariser and the next request are all built from
      those, and deepseek refuses a request whose ``reasoning_content`` echo
      does not match what it sent (``providers.clients._replay_chat_message``).

    ``stream_with_failover`` carves ``StreamReasoningDelta`` out of its "the
    caller has seen output" gate on the strength of the second property (the
    first half is why it is now rendered, so a retry can re-emit thinking --
    cosmetic, and the retry is worth more).
    """

    fragment = "weighing the options"

    def turn(with_reasoning: bool) -> list[StreamEvent]:
        leading: list[StreamEvent] = (
            [StreamReasoningDelta(delta=fragment)] if with_reasoning else []
        )
        return [*leading, StreamTextDelta(delta="Done"), StreamEndEvent(stop_reason="stop")]

    async def run(with_reasoning: bool, events: list[Any] | None = None) -> list[Any]:
        stream = ScriptedStream([turn(with_reasoning)])
        context = LoopContext(system_blocks=["sys"], tools=[])
        return [
            event
            async for event in AgentLoop().run(
                [Message.user("go")], context, make_config(stream), None
            )
        ]

    with_reasoning = await run(True)
    without = await run(False)

    # 1. The reasoning ARRIVES, before the text it preceded on the wire, and it
    #    names the assistant message it belongs to (the same id message_start
    #    and message_end announce, which is what lets a consumer retire the
    #    phase when the answer starts).
    reasoning_events = [e for e in with_reasoning if isinstance(e, ReasoningDeltaEvent)]
    assert len(reasoning_events) == 1
    assert reasoning_events[0].delta == fragment
    assert reasoning_events[0].message_id == with_reasoning[-1].messages[0].id
    assert with_reasoning.index(reasoning_events[0]) < next(
        index for index, event in enumerate(with_reasoning) if isinstance(event, MessageUpdateEvent)
    )

    # 2. Nothing message-shaped carries it -- not the assembled message, not the
    #    raw message on any event, not the model's own text.
    assert with_reasoning[-1].messages[0].text == "Done"
    assert without[-1].messages[0].text == "Done"
    for event in with_reasoning:
        if isinstance(event, ReasoningDeltaEvent):
            continue
        dumped = json.dumps(event.model_dump(mode="json"))
        assert fragment not in dumped, event.type

    # 3. And the rest of the turn is untouched: the same event types, in the
    #    same order, as the run without a reasoning fragment.
    assert [
        event.type for event in with_reasoning if not isinstance(event, ReasoningDeltaEvent)
    ] == [event.type for event in without]


@pytest.mark.asyncio
async def test_return_to_reasoning_pauses_prose_without_ending_the_message() -> None:
    stream = ScriptedStream(
        [
            [
                StreamReasoningDelta(delta="before"),
                StreamTextDelta(delta="Checking."),
                StreamProseEndEvent(),
                StreamReasoningDelta(delta="still thinking"),
                StreamTextDelta(delta=" Almost."),
                StreamReasoningDelta(delta="again"),
                StreamReasoningDelta(delta="still"),
                StreamTextDelta(delta=" Done."),
                StreamEndEvent(stop_reason="stop"),
            ]
        ]
    )
    context = LoopContext(system_blocks=[], tools=[])
    events = [
        event
        async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None)
    ]
    updates = [e for e in events if isinstance(e, MessageUpdateEvent)]
    assert [(e.delta, e.model_dump().get("prose_ended")) for e in updates] == [
        ("Checking.", None),
        ("", True),
        (" Almost.", None),
        ("", True),
        (" Done.", None),
    ]
    assert [e.type for e in events].count("message_end") == 1
    assert len(context.messages) == 2
    answer = context.messages[-1]
    assert isinstance(answer, Message) and answer.text == "Checking. Almost. Done."
    assert {e.message.id for e in updates} == {answer.id}
    assert "prose_ended" not in answer.model_dump()


@pytest.mark.asyncio
async def test_a_tool_only_turn_carries_no_empty_text_block() -> None:
    """A turn that calls a tool and says nothing must keep ``content == []``.

    Anthropic rejects a message carrying an empty text block outright:

        HTTP 400: messages: text content blocks must be non-empty

    and it is the NEXT request of the turn that fails, so the run dies after
    the tool has already run. "Call the tool, say nothing" is an ordinary
    model turn — it is what most tool steps look like — so this is not an
    edge case.

    The assembly used to live inside the delta loop, where it was simply
    unreachable when no text delta arrived. Hoisting it out of the loop (to
    stop the per-delta rebuild being quadratic in response length) made it run
    unconditionally, which turned "no text" into an empty text block rather
    than no content at all. The guard is what keeps the optimization from
    changing what a silent turn sends.
    """

    executed: list[str] = []
    stream = ScriptedStream(
        [
            # No StreamTextDelta at all: tool call only.
            [
                tool_call_delta(0, id="call_1", name="echo"),
                tool_call_delta(0, args='{"text":"hi"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    final = events[-1]
    assert isinstance(final, AgentEndEvent)
    assistant = final.messages[0]
    assert isinstance(assistant, Message)
    assert assistant.content == [], "a silent turn must not carry a text block"
    assert len(assistant.tool_calls) == 1
    assert executed == ["echo"]

    # The regression is only observable on the SECOND request, which is the one
    # that carries the first assistant message back to the provider.
    replayed = stream.requests[1].messages
    assert not any(
        getattr(block, "text", None) == ""
        for message in replayed
        for block in (message.content or [])
    ), "an empty text block reached the provider"


@pytest.mark.asyncio
async def test_a_tool_result_is_redacted_before_it_reaches_the_model() -> None:
    """The ``read`` path the reviewer reproduced: a credential written by one
    tool and read by another must not survive into the tool message."""
    from local_operator.variables import VariableStore

    secret = "leaked-by-read-before-the-fix"
    store = VariableStore(cwd="/tmp", env={})
    store.store_credential("LO_TEST_TOKEN", secret, "command")

    async def read_execute(tool_call_id, args, signal, on_update, context):
        return ToolResult(
            tool_call_id=tool_call_id,
            tool_name="read",
            content=[TextContent(text=secret)],
        )

    read_tool = AgentTool(
        name="read",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        execute=read_execute,
    )
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="read", args='{"path": "/tmp/secret"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[read_tool])
    config = make_config(stream, redact_tool_result=store.redact)
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, config, None):
        events.append(event)

    tool_msg = next(m for m in events[-1].messages if isinstance(m, Message) and m.role == "tool")
    assert secret not in tool_msg.text
    assert tool_msg.text == "[redacted]"


@pytest.mark.asyncio
async def test_abort_pairs_dangling_tool_calls():
    """stop_reason 'aborted': every dangling tool call gets a synthetic
    is_error result; tools are NOT executed; agent_end is aborted."""
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="echo", args='{"text":"a"}'),
                tool_call_delta(1, id="c2", name="echo", args='{"text":"b"}'),
                StreamEndEvent(stop_reason="aborted"),
            ]
        ]
    )
    context = LoopContext(tools=[echo_tool(executed)])
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    assert executed == []
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True
    assert [e.type for e in events] == [
        "agent_start",
        "turn_start",
        "message_start",
        # Two calls were being composed when the abort landed. The announcements
        # stay in the stream: they are what the UI already painted, and a turn
        # that stops has to reconcile those rows rather than pretend they never
        # appeared.
        "tool_call_compose",
        "tool_call_compose",
        # ...and so does each call's TERMINAL dictation frame, which is new: the
        # old flush here was gated on the argument size having moved, so a call
        # whose size stopped changing (every call in this script — name and
        # arguments arrive in one delta) had no ending at all on the wire. An
        # interrupted turn is exactly where that matters, because the rows left
        # on screen are the ones the user reads afterwards. `dictation_complete`
        # says the model is no longer writing; the ABORT itself is the turn's
        # verdict and stays where the taxonomy puts it (turn-end retirement,
        # design round 1 D2), not on this frame.
        "tool_call_compose",
        "tool_call_compose",
        "message_end",
        "turn_end",
        "agent_end",
    ]

    assistant = next(
        m for m in context.messages if isinstance(m, Message) and m.role == "assistant"
    )
    call_ids = {c.id for c in assistant.tool_calls}
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert {m.tool_call_id for m in tool_messages} == call_ids
    assert all(m.is_error and m.text == "aborted" for m in tool_messages)
    # ...and each paired result carries the abort MARKER, which is what every
    # frontend routes on: an unmarked result here made the SAME turn settle as
    # an interruption on one surface and a red failure on another. Read RAW
    # from the persisted payload — this is the value a replay/durable view
    # reads too, not a live-only handle.
    from local_operator.harness.loop import FAULT_KEY

    payloads = [(m.provider_payload or {}).get("details") or {} for m in tool_messages]
    assert all(p.get(FAULT_KEY) == "aborted" for p in payloads), payloads


@pytest.mark.asyncio
async def test_length_pairs_but_does_not_execute():
    """stop_reason 'length': placeholders pair the dangling call (they go back
    to the model), but the tool is NEVER executed."""
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="echo", args="{}"),
                StreamEndEvent(stop_reason="length"),
            ],
            # The placeholder result goes back to the model; it stops cleanly.
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[echo_tool(executed)])
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    assert executed == []
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is False
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert len(tool_messages) == 1 and tool_messages[0].is_error
    # The model is told WHY the call did not run, not just that something ended.
    # A bare "aborted" read as an unexplained failure and a model that had just
    # emitted a large `write` declined to retry it, so the file was never written
    # (QA round 1, Q2).
    #
    # Which text is the COMPLETE-arguments arm of the limit, and that is the arm
    # this stream is in: `args="{}"` is a two-character argument object that
    # parses, so nothing about this call was cut. The size framing belongs to
    # ``TRUNCATED_RESULT_TEXT`` and to calls that were actually cut -- see
    # ``test_length_arms_are_distinguished`` -- because telling a call whose
    # arguments arrived complete that they were oversize sent the model after a
    # problem it did not have while the identical arguments ran fine on the next
    # turn (review round 1, F1 == QA Q1).
    assert tool_messages[0].text == LENGTH_ENDED_CALL_RESULT_TEXT
    # And the user is told the limit was hit, on the surface that renders the
    # loop's own events — with the arm this turn is actually in. `args="{}"`
    # PARSES, so nothing here was cut, and the line used to claim otherwise: it
    # read "mid tool call … re-emit the call in smaller pieces" over a model
    # whose own result said "Its arguments arrived complete, so there is nothing
    # here to shrink. Re-issue this call as it is." — one event described two
    # ways, the false-cause class this PR removes (design round 1, D1; QA
    # Q-R2-1; review round 2, MINOR-2).
    assert [e.text for e in events if isinstance(e, NoticeEvent)] == [
        "the model hit the output limit before the call ran "
        "— nothing was executed; re-asking it to "
        "re-issue the call as it is"
    ]


@pytest.mark.asyncio
async def test_length_arms_are_distinguished():
    """ONE limit, TWO arms, and each call is told only what is true of it.

    The length arm appends its placeholder to EVERY call in the turn, and not
    every one of them was cut: a turn can finish dictating a call — or two — and
    then spend whatever budget is left on a third. Telling a call whose
    arguments arrived complete that they "were larger than the output limit
    allows" and "will be cut again" asserts two things that are false there, and
    measurably so: re-issuing such a call's identical arguments on the next turn
    runs them and writes the file (review round 1, F1 == QA round 1, Q1).

    Nothing pinned this before. Both the old wording and the new one were green
    on this file, because every assertion compared the result against the
    imported constant — so a revert, or the two arms collapsing back into one,
    would pass CI (QA round 1, Q2). This test is that pin, and it asserts the
    operator-facing RECEIPT as well as the model-facing text, because the two
    are separate audiences with separate vocabularies (review F2): the row a
    resume paints for a cut call must never be the prose addressed to the model.
    """
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                # Three calls in one turn that the cap ends, one per arm boundary:
                #   1. NO argument deltas at all -- a zero-argument call, which
                #      is complete by definition and must not be told to shrink;
                #   2. arguments that finished arriving and PARSE -- the QA Q1
                #      shape, where the size claim is measurably false;
                #   3. arguments cut mid-dictation, left as a JSON fragment that
                #      never parses -- the only arm the size claim is true of.
                tool_call_delta(0, id="c_none", name="echo"),
                tool_call_delta(1, id="c_full", name="echo", args='{"text": "hi"}'),
                tool_call_delta(2, id="c_cut", name="echo", args='{"text": "'),
                StreamEndEvent(stop_reason="length"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    # No arm executes: the batch is paired with placeholders either way.
    assert executed == []
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["c_none", "c_full", "c_cut"]
    assert all(m.is_error for m in tool_messages)

    # The text follows the arm, and only the cut call gets the size claim.
    assert [m.text for m in tool_messages] == [
        LENGTH_ENDED_CALL_RESULT_TEXT,
        LENGTH_ENDED_CALL_RESULT_TEXT,
        TRUNCATED_RESULT_TEXT,
    ]
    assert "oversize" in tool_messages[2].text and "cut again" in tool_messages[2].text
    assert all("oversize" not in m.text and "cut again" not in m.text for m in tool_messages[:2])

    # The arm also rides in ``details``, because that MARKER -- not the wording
    # -- is what a display surface reads. Keying a row on a string the loop is
    # free to reword is a row whose text changes for a copy edit, and it cannot
    # tell the two arms apart at all.
    payloads = [m.provider_payload or {} for m in tool_messages]
    # Indexed rather than `.get`: a placeholder is minted by ``_synthetic_result``,
    # which always stamps ``details``, and a row that lost its marker must fail
    # loudly here rather than read as "no limit" in the assertions below.
    details = [p["details"] for p in payloads]
    assert [d[OUTPUT_LIMIT_KEY] for d in details] == [
        OUTPUT_LIMIT_TURN,
        OUTPUT_LIMIT_TURN,
        OUTPUT_LIMIT_ARGUMENTS,
    ]

    # And the RECEIPT the operator reads is neither of those model-facing
    # strings: model-directed prose must not reach the row (review round 1, F2).
    receipts = [output_limit_call_receipt(d) for d in details]
    assert receipts == [
        "turn cut off at the output limit before this call ran",
        "turn cut off at the output limit before this call ran",
        "tool call cut off at the output limit (nothing ran)",
    ]
    assert all(r not in (TRUNCATED_RESULT_TEXT, LENGTH_ENDED_CALL_RESULT_TEXT) for r in receipts)
    # The RECEIPT belongs to the call's own row, and the turn's notice is a
    # different sentence about a different subject -- not a second copy of it.
    # Both used to be the same string, which put one sentence twice on one
    # screen: the row two rows under the failed call card, byte-identical to it
    # (design round 1, D2). The notice states the TURN; the row states the CALL.
    cut_notice = assistant_stop_notice(
        text="",
        has_tool_calls=True,
        stop_reason="length",
        provider_payload=None,
        cut_tool_call=True,
    )
    complete_notice = assistant_stop_notice(
        text="",
        has_tool_calls=True,
        stop_reason="length",
        provider_payload=None,
        cut_tool_call=False,
    )
    assert cut_notice is not None and complete_notice is not None
    assert cut_notice == ("turn cut off at the output limit mid tool call — nothing ran", "warning")
    assert complete_notice == ("turn cut off at the output limit — nothing ran", "warning")
    assert not {cut_notice[0], complete_notice[0]} & set(receipts)
    # A MIXED turn takes the cut line, and takes it truthfully: a call in this
    # turn really was cut mid-dictation, which is the whole of that clause's
    # claim, and the complete calls' rows stay precise about themselves. It is
    # also what the loop itself announced on this same turn, which is the point
    # — the live notice and the fold now read one body of evidence.
    assert [e.text for e in events if isinstance(e, NoticeEvent)] == [
        "the model hit the output limit mid tool call "
        "— nothing was executed; re-asking it to "
        "re-emit the call in smaller pieces"
    ]

    # Every other result keeps its own text: the substitution is keyed on the
    # marker, not on the shape of an error row.
    assert output_limit_call_receipt({"__synthetic": True}) is None
    assert output_limit_call_receipt(None) is None


@pytest.mark.asyncio
async def test_length_with_prose_and_a_call_takes_the_answer_arm():
    """Design round 2 (D7): prose and a cut call is ONE event, one description.

    This turn -- the model streamed a partial answer and was still dictating a
    call when the limit hit -- used to be described two ways: the live loop
    checked ``tool_calls`` first and said "mid tool call — nothing was
    executed", while ``rows.assistant_stop_notice`` checked ``text`` first and
    folded the same turn as "answer cut off at the output limit". Prose wins on
    both sides now, and it is the honest reading: there IS an answer on this
    turn and it IS incomplete.

    The call half is not lost by that. It is still not executed (the
    placeholder below keeps Q2's fix), and the model still learns why from the
    limit result -- which says the call did not run on its own row, where a
    reader looks for that fact rather than in a notice about the answer.

    The call here is COMPLETE (``args="{}"`` parses), so the arm is
    ``LENGTH_ENDED_CALL_RESULT_TEXT``: a turn can stream prose and a finished
    call and still hit the cap, and this call is not the thing that ran out of
    room. Nothing about it needs shrinking, which is exactly what the other arm
    would have told the model to do.
    """
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="here is the file"),
                tool_call_delta(0, id="c1", name="echo", args="{}"),
                StreamEndEvent(stop_reason="length"),
            ],
            # The placeholder result goes back to the model; it stops cleanly.
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[echo_tool(executed)])
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    assert executed == []
    assert [e.text for e in events if isinstance(e, NoticeEvent)] == [
        "the model hit the output limit — this answer is cut off, and the rest "
        "was never sent — ask again to continue, or narrow the request"
    ]
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert len(tool_messages) == 1 and tool_messages[0].is_error
    assert tool_messages[0].text == LENGTH_ENDED_CALL_RESULT_TEXT

    # And the fold reads the same turn the same way: content, not "a call was
    # cut". If this ever diverges, the live row and the replayed row disagree
    # about one event -- which is what D7 caught.
    assert assistant_stop_notice(
        text="here is the file",
        has_tool_calls=True,
        stop_reason="length",
        provider_payload=None,
    ) == ("answer cut off at the output limit", "warning")


@pytest.mark.asyncio
async def test_invalid_arguments_go_back_to_model():
    """Validation failure never raises; the model receives an is_error result
    and may recover on the next turn."""
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                # echo.text is typed string; 42 violates the schema.
                tool_call_delta(0, id="c1", name="echo", args='{"text": 42}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="fixed"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[echo_tool(executed)])
    loop = AgentLoop()

    messages = await loop.run_to_end([Message.user("go")], context, make_config(stream), None)

    assert executed == []
    tool_result = next(m for m in messages if isinstance(m, Message) and m.role == "tool")
    assert tool_result.is_error
    assert "Invalid arguments" in tool_result.text
    # The error result was sent on the second model call.
    assert any(m.role == "tool" and m.is_error for m in stream.requests[1].messages)


@pytest.mark.asyncio
async def test_unknown_tool_reports_error_result():
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="ghost", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[])
    messages = await AgentLoop().run_to_end(
        [Message.user("go")], context, make_config(stream), None
    )
    tool_result = next(m for m in messages if isinstance(m, Message) and m.role == "tool")
    assert tool_result.is_error and "Tool not found" in tool_result.text


@pytest.mark.asyncio
async def test_fallback_tool_resolution():
    executed: list[str] = []

    def resolver(name: str):
        return echo_tool(executed, name=name) if name == "deferred" else None

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="deferred", args='{"text":"x"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[])
    config = make_config(stream, resolve_fallback_tool=resolver)
    await AgentLoop().run_to_end([Message.user("go")], context, config, None)
    assert executed == ["deferred"]


def _bash_tool(executed: list[str]) -> AgentTool:
    async def execute(tool_call_id, args, signal, on_update, context):
        executed.append("bash")
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="bash", content=[TextContent(text="ran")]
        )

    return AgentTool(
        name="bash",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
        execute=execute,
    )


@pytest.mark.asyncio
async def test_garbled_call_rejected_and_sanitised_on_next_request():
    """A garbled call never runs, and the second request never shows the junk."""
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="bashLecture", args='{"command":"echo hi"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[_bash_tool(executed)])
    messages = await AgentLoop().run_to_end(
        [Message.user("go")], context, make_config(stream), None
    )
    # The executor spy was never called: the call was rejected, not repaired.
    assert executed == []
    tool_result = next(m for m in messages if isinstance(m, Message) and m.role == "tool")
    assert tool_result.is_error
    assert tool_result.text.startswith("Tool not found: bashLecture")
    assert "Did you mean `bash`?" in tool_result.text
    # The durable history still holds the original garbled name.
    stored_call = next(m for m in context.messages if isinstance(m, Message) and m.tool_calls)
    assert stored_call.tool_calls[0].name == "bashLecture"
    # But the second request was sanitised: bash, and no Lecture anywhere.
    second = stream.requests[1]
    names = [call.name for m in second.messages if isinstance(m, Message) for call in m.tool_calls]
    texts = [
        block.text
        for m in second.messages
        if isinstance(m, Message)
        for block in m.content
        if isinstance(block, TextContent)
    ]
    assert names == ["bash"]
    joined = " ".join([*names, *texts])
    assert "Lecture" not in joined
    assert any(text.startswith("Not run:") for text in texts)


@pytest.mark.asyncio
async def test_garbled_call_with_valid_args_never_runs():
    """Schema-valid args do not save a garbled name: routing precedes validation."""
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                tool_call_delta(
                    0, id="c1", name="bashLectureLecture", args='{"command":"echo hi"}'
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[_bash_tool(executed)])
    await AgentLoop().run_to_end([Message.user("go")], context, make_config(stream), None)
    assert executed == []


@pytest.mark.asyncio
async def test_unknown_tool_error_text_keeps_the_full_name():
    """The durable result keeps the full name; the compose bound clips the frame."""
    long_name = "ghost" + "x" * 200
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name=long_name, args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[])
    messages = await AgentLoop().run_to_end(
        [Message.user("go")], context, make_config(stream), None
    )
    tool_result = next(m for m in messages if isinstance(m, Message) and m.role == "tool")
    assert tool_result.is_error
    assert tool_result.text == f"Tool not found: {long_name}"
    assert "Did you mean" not in tool_result.text


@pytest.mark.asyncio
async def test_unknown_tool_error_details_carry_near_miss():
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="bashLecture", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[_bash_tool([])])
    messages = await AgentLoop().run_to_end(
        [Message.user("go")], context, make_config(stream), None
    )
    tool_result = next(m for m in messages if isinstance(m, Message) and m.role == "tool")
    payload = tool_result.provider_payload or {}
    details = payload.get("details") or {}
    assert details.get("near_miss") == "bash"
    assert details.get(FAULT_KEY) == "unknown_tool"


@pytest.mark.asyncio
async def test_steering_interrupts_between_exclusive_calls():
    """interrupt_mode='immediate': after the first batch slot, a queued
    steering message skips the remaining calls with synthetic results."""
    executed: list[str] = []
    steering_flag = {"queued": False}

    async def slow_execute(tool_call_id, args, signal, on_update, context):
        executed.append("a")
        steering_flag["queued"] = True  # steering arrives while batch runs
        return ToolResult(tool_call_id=tool_call_id, tool_name="a", content=[TextContent(text="a")])

    tool_a = AgentTool(
        name="a", parameters={"type": "object"}, concurrency="exclusive", execute=slow_execute
    )
    tool_b = echo_tool(executed, name="b", concurrency="exclusive")

    drained = {"done": False}

    async def get_steering():
        if steering_flag["queued"] and not drained["done"]:
            drained["done"] = True
            return [Message.user("stop that")]
        return []

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="a", args="{}"),
                tool_call_delta(1, id="c2", name="b", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool_a, tool_b])
    config = make_config(
        stream,
        interrupt_mode="immediate",
        get_steering_messages=get_steering,
        has_steering_messages=lambda: steering_flag["queued"] and not drained["done"],
    )

    messages = await AgentLoop().run_to_end([Message.user("go")], context, config, None)

    assert executed == ["a"]  # b never ran
    results = [m for m in messages if isinstance(m, Message) and m.role == "tool"]
    assert len(results) == 2
    skipped = next(m for m in results if m.tool_call_id == "c2")
    assert skipped.is_error and "skipped" in skipped.text.lower()
    # The steering message entered context and reached the second model call.
    assert any(
        isinstance(m, Message) and m.text == "stop that" for m in stream.requests[1].messages
    )


@pytest.mark.asyncio
async def test_courtesy_steering_waits_for_the_running_tool():
    """has_urgent_steering_messages separates may-interrupt steering from
    courtesy injections: with it answering False, a queued message rides the
    queue PAST the running interruptible tool and is delivered at the next
    boundary instead of cancelling the call."""
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    steering_flag = {"queued": False, "drained": False}

    async def blocking_execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        await release_tool.wait()
        return ToolResult(tool_call_id=tool_call_id, tool_name="a", content=[TextContent(text="a")])

    tool_a = AgentTool(
        name="a",
        parameters={"type": "object"},
        interruptible=True,
        execute=blocking_execute,
    )

    async def get_steering():
        if steering_flag["queued"] and not steering_flag["drained"]:
            steering_flag["drained"] = True
            return [Message.user("scheduled wake")]
        return []

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="a", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool_a])
    config = make_config(
        stream,
        interrupt_mode="immediate",
        get_steering_messages=get_steering,
        has_steering_messages=lambda: steering_flag["queued"] and not steering_flag["drained"],
        has_urgent_steering_messages=lambda: False,  # nothing here may interrupt
    )
    loop = AgentLoop()
    events: list[Any] = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, config, None):
            events.append(event)

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(tool_started.wait(), timeout=5)
    steering_flag["queued"] = True
    # A poll cycle passes with the tool still running: no cancellation.
    await asyncio.sleep(STEERING_INTERRUPT_POLL_S * 3)
    assert not task.done(), "courtesy steering cancelled the running tool"
    release_tool.set()
    await asyncio.wait_for(task, timeout=5)

    # The tool produced its REAL result (no synthetic skip), and the steering
    # message was delivered into the follow-up model call.
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert len(tool_messages) == 1 and not tool_messages[0].is_error
    assert any(
        isinstance(m, Message) and m.text == "scheduled wake" for m in stream.requests[1].messages
    )


@pytest.mark.asyncio
async def test_queued_delivery_never_cancels_nor_skips():
    """A ``queue``-mode peek that never goes urgent rides past the tool.

    The session-level twin pins the map; here the loop's own behaviour: while
    the peek answers False the running interruptible tool completes with its
    REAL result and every batch call runs.
    """
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    executed: list[str] = []
    drained = {"done": False}

    async def blocking_execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        await release_tool.wait()
        executed.append("a")
        return ToolResult(tool_call_id=tool_call_id, tool_name="a", content=[TextContent(text="a")])

    async def echo_execute(tool_call_id, args, signal, on_update, context):
        executed.append("b")
        return ToolResult(tool_call_id=tool_call_id, tool_name="b", content=[TextContent(text="b")])

    tool_a = AgentTool(
        name="a", parameters={"type": "object"}, interruptible=True, execute=blocking_execute
    )
    tool_b = AgentTool(
        name="b", parameters={"type": "object"}, interruptible=True, execute=echo_execute
    )

    async def get_steering():
        if drained["done"]:
            return []
        drained["done"] = True
        return [Message.user("queued note")]

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="a", args="{}"),
                tool_call_delta(1, id="c2", name="b", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool_a, tool_b])
    config = make_config(
        stream,
        interrupt_mode="immediate",
        get_steering_messages=get_steering,
        has_steering_messages=lambda: True,
        has_urgent_steering_messages=lambda: False,
    )
    loop = AgentLoop()
    task = asyncio.ensure_future(loop.run_to_end([Message.user("go")], context, config, None))
    await asyncio.wait_for(tool_started.wait(), timeout=5)
    await asyncio.sleep(STEERING_INTERRUPT_POLL_S * 3)
    assert not task.done(), "a queued delivery cancelled the running tool"
    release_tool.set()
    messages = await asyncio.wait_for(task, timeout=5)
    assert sorted(executed) == ["a", "b"], "a queued delivery must not skip batch calls"
    results = [m for m in messages if isinstance(m, Message) and m.role == "tool"]
    assert results and not any(r.is_error for r in results), "results must be REAL, not synthetic"


@pytest.mark.asyncio
async def test_both_delivery_cancels_once_it_flips_urgent():
    """``both`` below threshold rides past; past threshold it cancels like steer.

    The peek is the session's ``_has_urgent_steering`` in production (wired at
    session.py:20618); here a mutable flag stands in for its time-based flip.
    """
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    outcome: dict[str, str] = {}
    urgent = {"value": False}
    drained = {"done": False}

    async def blocking_execute(tool_call_id, args, signal, on_update, context):
        tool_started.set()
        try:
            await release_tool.wait()
        except asyncio.CancelledError:
            outcome["a"] = "cancelled"
            raise
        outcome["a"] = "completed"
        return ToolResult(tool_call_id=tool_call_id, tool_name="a", content=[TextContent(text="a")])

    tool_a = AgentTool(
        name="a", parameters={"type": "object"}, interruptible=True, execute=blocking_execute
    )

    async def get_steering():
        if drained["done"]:
            return []
        drained["done"] = True
        return [Message.user("both note")]

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="a", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool_a])
    config = make_config(
        stream,
        interrupt_mode="immediate",
        get_steering_messages=get_steering,
        has_steering_messages=lambda: True,
        has_urgent_steering_messages=lambda: urgent["value"],
    )
    loop = AgentLoop()
    task = asyncio.ensure_future(loop.run_to_end([Message.user("go")], context, config, None))
    await asyncio.wait_for(tool_started.wait(), timeout=5)
    await asyncio.sleep(STEERING_INTERRUPT_POLL_S * 3)
    assert not task.done(), "both cancelled the tool before the threshold"
    urgent["value"] = True  # threshold passed: the item now counts urgent
    messages = await asyncio.wait_for(task, timeout=5)
    assert outcome == {"a": "cancelled"}
    results = [m for m in messages if isinstance(m, Message) and m.role == "tool"]
    assert results and results[0].is_error and "skipped" in results[0].text.lower()


@pytest.mark.asyncio
async def test_urgent_steering_still_interrupts_a_running_tool():
    """The urgent peek answering True keeps the immediate semantics: the
    running interruptible tool is cancelled and the steer jumps the queue."""
    tool_started = asyncio.Event()
    outcome: dict[str, str] = {}
    drained = {"done": False}

    async def get_steering():
        if drained["done"]:
            return []
        drained["done"] = True
        return [Message.user("stop that")]

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="block", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(
        tools=[_blocking_tool("block", tool_started, interruptible=True, outcome=outcome)]
    )
    config = make_config(
        stream,
        interrupt_mode="immediate",
        get_steering_messages=get_steering,
        has_steering_messages=lambda: True,
        has_urgent_steering_messages=lambda: True,
    )

    messages = await AgentLoop().run_to_end([Message.user("go")], context, config, None)

    assert outcome == {"block": "cancelled"}
    results = [m for m in messages if isinstance(m, Message) and m.role == "tool"]
    assert results[0].is_error and "skipped" in results[0].text.lower()


@pytest.mark.asyncio
async def test_follow_up_reenters_outer_loop():
    """A follow-up at the yield boundary re-enters the outer loop."""
    follow_ups = [[Message.user("one more thing")], []]
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="first"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="second"), StreamEndEvent(stop_reason="stop")],
        ]
    )

    async def get_follow_ups():
        return follow_ups.pop(0) if follow_ups else []

    context = LoopContext(tools=[])
    config = make_config(stream, get_follow_up_messages=get_follow_ups)
    messages = await AgentLoop().run_to_end([Message.user("go")], context, config, None)

    assert len(stream.requests) == 2
    texts = [m.text for m in messages if isinstance(m, Message) and m.role == "assistant"]
    assert texts == ["first", "second"]
    assert any(isinstance(m, Message) and m.text == "one more thing" for m in context.messages)


@pytest.mark.asyncio
async def test_an_injected_follow_up_is_announced_as_a_user_message_start():
    """The stamped follow-up's arrival is announced; an unstamped one stays silent.

    A follow-up supplied by ``get_follow_up_messages`` is folded into the
    context with no announcement — which is right for a composed continuation
    prompt nobody may paint, and was WRONG for the completion gate's stamped
    continuation: the live TUI never learned the host's verification segment
    started, while a replay of the same transcript saw the row (review
    round 1, BLOCKER B1). Announced like the session's own steering rows: one
    ``MessageStartEvent`` for the row, no end event (nothing streams).
    """
    from local_operator.compaction.cutpoint import (
        COMPLETION_GATE_INJECTION_KIND,
        INJECTION_KIND_KEY,
        RENDERED_INJECTION_KEY,
    )

    gate = Message.user(
        "=== FINAL EVIDENCE-GROUNDED VERIFICATION (HOST-COMPUTED GROUND TRUTH) ===",
        provider_payload={
            RENDERED_INJECTION_KEY: True,
            INJECTION_KIND_KEY: COMPLETION_GATE_INJECTION_KIND,
        },
    )
    plain = Message.user("one more thing")
    follow_ups = [[gate, plain], []]
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="first"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="second"), StreamEndEvent(stop_reason="stop")],
        ]
    )

    async def get_follow_ups():
        return follow_ups.pop(0) if follow_ups else []

    context = LoopContext(tools=[])
    config = make_config(stream, get_follow_up_messages=get_follow_ups)
    events = [
        event
        for event in await _collect(AgentLoop().run([Message.user("go")], context, config, None))
    ]

    announced = [
        event.message.id
        for event in events
        if isinstance(event, MessageStartEvent)
        and isinstance(event.message, Message)
        and event.message.role == "user"
    ]
    assert announced == [gate.id], "only the harness-stamped follow-up is announced"
    assert plain.id not in announced
    # Both rows still reached the context — the announcement is a signal, not a filter.
    assert {m.id for m in context.messages if isinstance(m, Message)} >= {gate.id, plain.id}


async def _collect(async_iter):
    return [event async for event in async_iter]


@pytest.mark.asyncio
async def test_todo_reminder_follow_up_reenters_and_stays_invisible():
    """The todo continuation guardrail, at the loop's own boundary.

    The session hands ``get_follow_up_messages`` a ``CustomMessage`` when todos
    are still open (``Session._todo_continuation``); the loop must re-enter for
    it — a turn that ended here is the bug the guardrail exists to fix — and it
    must do so without emitting an event or reporting the reminder in the run's
    messages, which is what keeps the nudge out of the transcript and off the
    user's screen. The real session renderer is pinned in
    ``tests/unit/session/test_todo_guardrail.py``; this stands in for it.
    """

    reminder = CustomMessage(
        custom_type=TODO_REMINDER_MESSAGE_TYPE,
        attribution="system",
        details={"text": "<system-reminder>still open: ship it</system-reminder>"},
    )
    follow_ups: list[list[Any]] = [[reminder], []]
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="answered in prose"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="back to work"), StreamEndEvent(stop_reason="stop")],
        ]
    )

    async def get_follow_ups():
        return follow_ups.pop(0) if follow_ups else []

    def convert(messages):
        # Mirrors the session's allow-list: a custom reminder renders as a user
        # turn. Without this the loop would re-enter with nothing to react to.
        out = []
        for message in messages:
            if isinstance(message, Message):
                out.append(message)
            elif message.custom_type == TODO_REMINDER_MESSAGE_TYPE:
                out.append(Message.user(message.details["text"]))
        return out

    context = LoopContext(tools=[])
    config = make_config(stream, convert_to_llm=convert, get_follow_up_messages=get_follow_ups)

    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, None):
        events.append(event)

    # Re-entered: a second provider request happened at all.
    assert len(stream.requests) == 2
    assert reminder in context.messages
    assert any("still open: ship it" in m.text for m in stream.requests[1].messages)
    # Invisible: no event carries it, and the run never reports it as a message
    # the host should persist.
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert reminder not in end.messages
    assert not any(getattr(event, "message", None) is reminder for event in events)


# ---------------------------------------------------------------------------
# The quiet turn: ``no_reply`` ends the turn (docs/design/quiet-turns.md §4).
# ---------------------------------------------------------------------------


async def _open_door() -> str | None:
    """A quiet-end door that allows every call — the tool's happy path."""
    return None


def _quiet_tool() -> list[AgentTool]:
    """The REAL ``no_reply`` tool, built exactly as a session builds it.

    Through ``create_tools`` (not ``build_no_reply_tool`` directly) so the
    schema carries the harness-injected ``i`` intent: that injection is what
    the pop below the loop keys on, and a hand-rolled tool would let these
    tests pass on a shape no session ever holds.
    """
    tools = create_tools(ToolContext(cwd=".", quiet_end=_open_door), enabled=["no_reply"])
    assert tools, "the builder must produce the tool over an open door"
    return tools


@pytest.mark.asyncio
async def test_a_quiet_completion_ends_the_turn_without_another_call() -> None:
    """The whole point of the tool: the call resolves, its marker rides the
    result, and the loop ends the turn exactly like a no-tool-calls message —
    no further provider request. The call carries the harness-injected ``i``
    intent (review R7), which must be lifted off before validation or the
    argumentless params model would refuse it."""
    stream = ScriptedStream(
        [
            [
                tool_call_delta(
                    0, id="q1", name="no_reply", args='{"i": "peer ping needs no reply"}'
                ),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            # A second request would consume this; the assertion below is that
            # it never happens.
            [StreamTextDelta(delta="should never run"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    door = ToolContext(cwd=".", quiet_end=_open_door)
    context = LoopContext(system_blocks=["sys"], tools=_quiet_tool(), tool_context=door)

    events = [
        event
        async for event in AgentLoop().run(
            [Message.user("peer said hi")], context, make_config(stream), None
        )
    ]

    assert len(stream.requests) == 1, "a quiet end must not buy another model call"
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert not end.aborted and not end.error
    result = end.messages[-1]
    assert isinstance(result, Message) and result.role == "tool"
    details = (result.provider_payload or {}).get("details") or {}
    assert details.get(QUIET_TURN_KEY) is True, "the marker is what every reader keys on"


@pytest.mark.asyncio
async def test_a_quiet_result_early_in_a_batch_does_not_end_the_turn() -> None:
    """Early quiet requests refuse, without skipping ordinary siblings.

    A successful marker could otherwise claim completion before later work.
    The refusal and every sibling result must still reach the provider.
    """
    executed: list[str] = []
    echo = echo_tool(executed)
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="q1", name="no_reply", args="{}"),
                tool_call_delta(1, id="e1", name="echo", args='{"text": "hi"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="both results seen"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    door = ToolContext(cwd=".", quiet_end=_open_door)
    context = LoopContext(system_blocks=["sys"], tools=[*_quiet_tool(), echo], tool_context=door)

    await AgentLoop().run_to_end(
        [Message.user("check two things")], context, make_config(stream), None
    )

    assert len(stream.requests) == 2, "the batch did not END quiet — the turn continues"
    assert executed == ["echo"]
    second = stream.requests[1].messages
    tool_rows = [m for m in second if isinstance(m, Message) and m.role == "tool"]
    assert len(tool_rows) == 2, "the whole batch's results are fed back"
    assert not any(
        ((m.provider_payload or {}).get("details") or {}).get(QUIET_TURN_KEY) for m in tool_rows
    ), "an early refusal must not claim a successful quiet exchange"
    assert any("ok:" in (m.text or "") for m in tool_rows), "so is the sibling's"


@pytest.mark.asyncio
async def test_a_late_follow_up_after_a_quiet_end_still_re_enters() -> None:
    """The quiet end shortens the TURN, never the run's inbox: a message that
    lands at the yield boundary still re-enters the loop, so a peer message
    arriving mid-settle is answered rather than lost (docs §4)."""
    follow_ups = [[Message.user("one more thing")], []]

    async def get_follow_ups():
        return follow_ups.pop(0) if follow_ups else []

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="q1", name="no_reply", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [
                StreamTextDelta(delta="replied to the late message"),
                StreamEndEvent(stop_reason="stop"),
            ],
        ]
    )
    door = ToolContext(cwd=".", quiet_end=_open_door)
    context = LoopContext(system_blocks=["sys"], tools=_quiet_tool(), tool_context=door)
    config = make_config(stream, get_follow_up_messages=get_follow_ups)

    messages = await AgentLoop().run_to_end([Message.user("go")], context, config, None)

    assert len(stream.requests) == 2, "the late message re-entered the loop"
    assert any(isinstance(m, Message) and m.text == "one more thing" for m in context.messages)
    assert any(isinstance(m, Message) and m.text == "replied to the late message" for m in messages)


@pytest.mark.asyncio
async def test_a_todo_reminder_after_a_quiet_end_still_fires() -> None:
    """The quiet end is an ordinary end for the guardrails: open todos move
    the fingerprint, the reminder re-enters the loop and the model gets its
    list back — the quiet call must not skip the follow-up path."""
    reminder = CustomMessage(
        custom_type=TODO_REMINDER_MESSAGE_TYPE,
        attribution="system",
        details={"text": "<system-reminder>still open: ship it</system-reminder>"},
    )
    follow_ups: list[list[Any]] = [[reminder], []]
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="q1", name="no_reply", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="back to work"), StreamEndEvent(stop_reason="stop")],
        ]
    )

    async def get_follow_ups():
        return follow_ups.pop(0) if follow_ups else []

    def convert(messages):
        # Mirrors the session's allow-list: a custom reminder renders as a user
        # turn. Without this the loop would re-enter with nothing to react to.
        out = []
        for message in messages:
            if isinstance(message, Message):
                out.append(message)
            elif message.custom_type == TODO_REMINDER_MESSAGE_TYPE:
                out.append(Message.user(message.details["text"]))
        return out

    door = ToolContext(cwd=".", quiet_end=_open_door)
    context = LoopContext(system_blocks=["sys"], tools=_quiet_tool(), tool_context=door)
    config = make_config(stream, convert_to_llm=convert, get_follow_up_messages=get_follow_ups)

    events = [event async for event in AgentLoop().run([Message.user("go")], context, config, None)]

    assert len(stream.requests) == 2, "the reminder re-entered the loop"
    assert reminder in context.messages
    assert any("still open: ship it" in m.text for m in stream.requests[1].messages)
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert reminder not in end.messages, "the reminder stays invisible, quiet end or not"


@pytest.mark.asyncio
async def test_aside_thunks_commit_and_none_dropped():
    """Aside thunks are invoked at injection; None results are dropped;
    on_commit fires when a custom payload reaches the model."""
    committed: list[str] = []
    aside_msg = CustomMessage(
        custom_type="note",
        attribution="user",
        details={"n": 1},
        on_commit=lambda: committed.append("kept"),
    )

    aside_calls: list[list[Aside]] = [[lambda: aside_msg, lambda: None], []]

    async def get_asides():
        return aside_calls.pop(0) if aside_calls else []

    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="a"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="b"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[])
    config = make_config(stream, get_aside_messages=get_asides)
    await AgentLoop().run_to_end([Message.user("go")], context, config, None)

    assert committed == ["kept"]
    assert aside_msg in context.messages
    assert len(stream.requests) == 2


@pytest.mark.asyncio
async def test_before_model_call_gate_stops_run():
    stream = ScriptedStream([])
    context = LoopContext(tools=[])
    config = make_config(stream, before_model_call=lambda: False)

    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, None):
        events.append(event)

    assert stream.requests == []
    assert isinstance(events[-1], AgentEndEvent)
    assert events[-1].aborted is True
    assert "gate" in (events[-1].error or "")


@pytest.mark.asyncio
async def test_tool_execution_update_events():
    """on_update partial results surface as tool_execution_update events."""

    async def execute(tool_call_id, args, signal, on_update, context):
        on_update(AgentToolUpdate(content=[TextContent(text="partial")]))
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="u", content=[TextContent(text="fin")]
        )

    tool = AgentTool(name="u", parameters={"type": "object"}, execute=execute)
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="u", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    updates = [e for e in events if e.type == "tool_execution_update"]
    assert len(updates) == 1
    assert updates[0].partial_result.content[0].text == "partial"


@pytest.mark.asyncio
async def test_approval_denied_returns_error_result():
    """A denied approval produces an is_error ToolResult, never a raise."""

    async def deny(name: str, summary: str) -> bool:
        return False

    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="echo", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(
        tools=[echo_tool(executed)], tool_context=ToolContext(request_approval=deny)
    )
    messages = await AgentLoop().run_to_end(
        [Message.user("go")], context, make_config(stream), None
    )
    assert executed == []
    tool_result = next(m for m in messages if isinstance(m, Message) and m.role == "tool")
    assert tool_result.is_error and "approval" in tool_result.text.lower()


class TestABrokenApprovalGateIsNotAUserRefusal:
    """The reported defect: two bash calls read ``User denied approv… ✕ 0.0s``
    in a session whose band said ``! auto-approve``.

    The gate had raised — a widget failing mid-render inside the TUI's
    callback — and ``except Exception: approved = False`` attributed our bug to
    the user as a deliberate refusal. Two things were wrong with that. It blames
    the user, so the report that comes back is "it denied my command" and nobody
    looks for the exception; and it turns a crash in a SECURITY gate into a quiet
    policy outcome, when a gate that could not run has not decided anything.
    """

    def _stream(self) -> ScriptedStream:
        return ScriptedStream(
            [
                [
                    tool_call_delta(0, id="c1", name="echo", args="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
            ]
        )

    async def _run(self, gate: Any) -> tuple[ToolResult, list[str]]:
        executed: list[str] = []
        result: list[ToolResult] = []
        context = LoopContext(
            tools=[echo_tool(executed)], tool_context=ToolContext(request_approval=gate)
        )
        async for event in AgentLoop().run(
            [Message.user("go")], context, make_config(self._stream()), None
        ):
            if isinstance(event, ToolExecutionEndEvent):
                result.append(event.result)
        return result[0], executed

    @pytest.mark.asyncio
    async def test_the_failure_names_itself_and_the_exception(self) -> None:
        async def broken(name: str, summary: str) -> bool:
            raise AttributeError("'NoneType' object has no attribute 'update'")

        result, executed = await self._run(broken)
        assert executed == [], "a gate that cannot answer has granted nothing"
        assert result.is_error
        text = result.text
        assert "denied" not in text.lower(), "the user did not deny anything"
        assert text.startswith("Approval gate failed for 'echo'")
        assert "AttributeError: 'NoneType' object has no attribute 'update'" in text
        assert "not a refusal by the user" in text

    @pytest.mark.asyncio
    async def test_the_first_line_alone_carries_the_diagnosis(self) -> None:
        """The TUI labels a failed card with ``_first_line(result_text)`` and
        then clips it, which is how the whole story reached the owner as
        ``User denied approv…``. So line one has to be the diagnosis, not a
        preamble to it."""

        async def broken(name: str, summary: str) -> bool:
            raise RuntimeError("widget exploded")

        result, _ = await self._run(broken)
        first = result.text.splitlines()[0]
        assert first == "Approval gate failed for 'echo' — the call was not run."
        # And the two outcomes are still distinguishable clipped to a narrow card.
        assert first[:14] != "User denied ap"[:14]

    @pytest.mark.asyncio
    async def test_an_argumentless_exception_still_says_what_it_was(self) -> None:
        """``str(TimeoutError())`` is the empty string — the same defect as a
        ``ProviderError`` that renders ``HTTP 404:`` and nothing else."""

        async def broken(name: str, summary: str) -> bool:
            raise TimeoutError()

        result, _ = await self._run(broken)
        assert "TimeoutError" in result.text

    @pytest.mark.asyncio
    async def test_a_host_can_tell_the_two_apart_without_reading_prose(self) -> None:
        """``__synthetic`` cannot: a refusal and a broken gate are the same shape
        and opposite meanings."""

        async def broken(name: str, summary: str) -> bool:
            raise RuntimeError("boom")

        async def deny(name: str, summary: str) -> bool:
            return False

        failed, _ = await self._run(broken)
        refused, _ = await self._run(deny)
        # Both now also carry ``__fault``, which the tool-call analytics hook
        # reads to classify the call at its SOURCE. It reinforces this test's
        # point rather than diluting it: the two cases were already
        # distinguishable by ``__approval_gate_failed``, and are now
        # distinguishable by a second, positively-named marker on each side —
        # a refusal says ``denied`` instead of merely lacking a flag.
        assert failed.details == {
            "__synthetic": True,
            "__approval_gate_failed": True,
            "__fault": "gate_failed",
        }
        assert refused.details == {"__synthetic": True, "__fault": "denied"}

    @pytest.mark.asyncio
    async def test_the_exception_is_findable_in_the_log_with_its_stack(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """At ERROR, not WARNING: a fault inside a security gate is not weather.
        The stack is the only thing there is to diagnose from."""

        async def broken(name: str, summary: str) -> bool:
            raise RuntimeError("boom")

        with caplog.at_level(logging.ERROR, logger="local_operator.harness.loop"):
            await self._run(broken)
        record = next(r for r in caplog.records if "approval gate raised" in r.getMessage())
        assert record.levelno == logging.ERROR
        assert record.exc_info is not None
        assert "the call was NOT run" in record.getMessage()

    @pytest.mark.asyncio
    async def test_a_real_refusal_is_untouched(self) -> None:
        """The other half must keep saying exactly what it said: the user's own
        decision is not a fault and must not be dressed up as one."""

        async def deny(name: str, summary: str) -> bool:
            return False

        result, executed = await self._run(deny)
        assert executed == []
        assert result.text == "User denied approval for 'echo'."

    @pytest.mark.asyncio
    async def test_a_broken_gate_does_not_abort_the_turn(self) -> None:
        """Judgement call, pinned: the failure is loud but it is still a RESULT.
        Every call has to come back paired (see ``_execute_batch``), and the
        sibling handler already answers a raising TOOL with an error result
        rather than a dead turn — so trading a misleading result for an aborted
        turn would be a different bug, not a fix."""

        async def broken(name: str, summary: str) -> bool:
            raise RuntimeError("boom")

        context = LoopContext(
            tools=[echo_tool([])], tool_context=ToolContext(request_approval=broken)
        )
        messages = await AgentLoop().run_to_end(
            [Message.user("go")], context, make_config(self._stream()), None
        )
        # The turn completed: the tool result was paired and the model answered.
        assert any(
            isinstance(m, Message) and m.role == "assistant" and m.text == "ok" for m in messages
        )


class TestAnUnanswerableGateIsNotAUserRefusal:
    """A gate that cannot reach a person SAYS SO, and it is not a fault either.

    ``ApprovalUnavailableError`` (``harness.approval``) is raised by a host
    that knows no human can answer — the headless CLI's non-tty gate. Rendering
    it through the broken-gate path would report "harness fault" for a run
    whose settings simply left nobody to ask; letting it fall through to the
    refusal copy is the incident this pins: a transcript reading "User denied
    approval for 'bash'." for calls no user ever saw. The text names the real
    cause and the remedies instead.
    """

    def _stream(self) -> ScriptedStream:
        return ScriptedStream(
            [
                [
                    tool_call_delta(0, id="c1", name="echo", args="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
            ]
        )

    async def _run(self, gate: Any) -> tuple[ToolResult, list[str]]:
        executed: list[str] = []
        result: list[ToolResult] = []
        context = LoopContext(
            tools=[echo_tool(executed)], tool_context=ToolContext(request_approval=gate)
        )
        async for event in AgentLoop().run(
            [Message.user("go")], context, make_config(self._stream()), None
        ):
            if isinstance(event, ToolExecutionEndEvent):
                result.append(event.result)
        return result[0], executed

    @pytest.mark.asyncio
    async def test_the_reason_and_remedies_replace_the_user_denial(self) -> None:
        from local_operator.harness.approval import ApprovalUnavailableError

        async def unanswerable(name: str, summary: str) -> bool:
            raise ApprovalUnavailableError(name, "no terminal is attached")

        result, executed = await self._run(unanswerable)
        assert executed == [], "an unavailable gate has granted nothing"
        assert result.is_error
        assert "User denied" not in result.text
        assert result.text.startswith("Approval unavailable for 'echo'")
        assert "(no terminal is attached)" in result.text
        for remedy in ("--yolo", "--tools", "--control"):
            assert remedy in result.text
        # ``denied`` (refused, not dispatched) and NOT ``gate_failed``: no fault
        # occurred — the host simply had nobody to ask — and the two markers
        # bucket differently in the host's stats. The text carries the cause.
        assert result.details == {"__synthetic": True, "__fault": "denied"}


@pytest.mark.asyncio
async def test_shared_calls_run_in_parallel():
    """Two shared tools overlap in time (gather), both results arrive."""
    order: list[str] = []

    def make_execute(tag: str):
        async def execute(tool_call_id, args, signal, on_update, context):
            order.append(f"{tag}-start")
            await asyncio.sleep(0.01)
            order.append(f"{tag}-end")
            return ToolResult(
                tool_call_id=tool_call_id, tool_name=tag, content=[TextContent(text=tag)]
            )

        return execute

    tool_x = AgentTool(name="x", parameters={"type": "object"}, execute=make_execute("x"))
    tool_y = AgentTool(name="y", parameters={"type": "object"}, execute=make_execute("y"))
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="x", args="{}"),
                tool_call_delta(1, id="c2", name="y", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool_x, tool_y])
    messages = await AgentLoop().run_to_end(
        [Message.user("go")], context, make_config(stream), None
    )

    results = [m for m in messages if isinstance(m, Message) and m.role == "tool"]
    assert {m.tool_name for m in results} == {"x", "y"}
    # Both started before either finished -> parallel.
    assert order[:2] == ["x-start", "y-start"]


def test_validate_tool_arguments():
    async def noop(tool_call_id, args, signal, on_update, context):
        return ToolResult(tool_call_id=tool_call_id, content=[])

    tool = AgentTool(
        name="t",
        parameters={
            "type": "object",
            "properties": {"n": {"type": "integer"}, "s": {"type": "string"}},
            "required": ["n"],
        },
        execute=noop,
    )
    assert validate_tool_arguments(tool, {"n": 3}) == []
    missing = validate_tool_arguments(tool, {})
    assert any("required" in e for e in missing)
    wrong = validate_tool_arguments(tool, {"n": "nope"})
    assert any("'n'" in e for e in wrong)
    bad_json = validate_tool_arguments(tool, {}, raw_arguments="{broken")
    assert any("JSON" in e for e in bad_json)


@pytest.mark.asyncio
async def test_exec_tier_prompts_exactly_once_per_call():
    """The loop is the single write/exec gate: one approval prompt per call,
    fired after tool_execution_start. A second prompt at the tool level was
    the defect this pins (the user answered twice per action)."""
    prompts: list[tuple[str, str]] = []

    async def approve(name: str, summary: str) -> bool:
        prompts.append((name, summary))
        return True

    executed: list[str] = []
    tool = echo_tool(executed)
    tool = AgentTool(
        name=tool.name,
        parameters=tool.parameters,
        execute=tool.execute,
        approval_tier="exec",
    )
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="echo", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool], tool_context=ToolContext(request_approval=approve))
    await AgentLoop().run_to_end([Message.user("go")], context, make_config(stream), None)
    assert executed == ["echo"]
    assert len(prompts) == 1
    assert prompts[0][0] == "echo"


@pytest.mark.parametrize(
    "exc, wants_traceback",
    [
        (ProviderError(400, "`temperature` is deprecated for this model."), False),
        (RuntimeError("dict changed size during iteration"), True),
    ],
)
@pytest.mark.asyncio
async def test_rendered_provider_errors_are_logged_without_a_stack(exc, wants_traceback, caplog):
    """A provider's 400 is an answer, not a defect. The loop hands it to the UI
    as `error`, which the TUI prints as one "× HTTP 400: ..." line; logging the
    same failure a second time as a traceback painted forty lines of stack over
    the interface. A genuine bug keeps its stack — the frames are the only clue
    there is."""

    def boom(request, signal):
        async def gen():
            raise exc
            yield  # pragma: no cover - generator marker

        return gen()

    caplog.set_level(logging.WARNING, logger="local_operator.harness.loop")
    events = [
        e
        async for e in AgentLoop().run([Message.user("go")], LoopContext(), make_config(boom), None)
    ]

    end = next(e for e in events if isinstance(e, AgentEndEvent))
    assert str(exc) in (end.error or ""), "the caller must still receive the message"
    records = [r for r in caplog.records if r.message.startswith("model stream failed")]
    assert len(records) == 1
    assert bool(records[0].exc_info) is wants_traceback
    assert str(exc) in records[0].getMessage()


@pytest.mark.asyncio
async def test_a_composing_call_reports_its_final_size():
    """Whatever the throttle swallowed is flushed when the stream ends.

    Arguments commonly land in one burst inside a single throttle window, so
    without a flush the row's size reports a fraction of the call — or, when the
    whole payload arrives faster than one window, never displays a size at all.
    It matters most on an aborted turn, where the frozen row is what is left on
    screen.
    """
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, id="c1", name="echo"),
                StreamToolCallDelta(index=0, argument_delta='{"text": "' + "x" * 4000 + '"}'),
                StreamEndEvent(stop_reason="tool_calls"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    executed: list[str] = []
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    loop = AgentLoop()

    composes = [
        event
        async for event in loop.run([Message.user("go")], context, make_config(stream), None)
        if isinstance(event, ToolCallComposeEvent)
    ]
    assert composes, "the call must be announced while it is being composed"
    assert composes[-1].argument_bytes == 4012
    # One id for the whole call: a key that changes mid-stream mounts a second row.
    assert len({event.tool_call_id for event in composes}) == 1


@pytest.mark.asyncio
async def test_a_late_call_id_never_changes_the_compose_key_unannounced():
    """The key never moves SILENTLY. It may move, but only by announcement.

    An OpenAI-compatible endpoint may send the tool NAME before the call id.
    Recomputing the key each time changed it mid-stream, and the UI — which keys
    its rows by it — mounted a second row and then marked the abandoned one
    interrupted, for a call that had in fact succeeded.

    This test originally asserted the proxy for that: one distinct id across the
    whole stream. The proxy stopped describing the invariant once the key
    acquired a way to move that consumers can FOLLOW — a frame naming both the
    old and the new id, which is how a row announced under a placeholder is
    reconciled with the real id every ``tool_execution_start``/``_end`` carries
    (without it a mid-turn joiner is left holding a composing row nothing can
    adopt, painted ``⊘ interrupted`` on a call that SUCCEEDED).

    So the assertion is now the invariant itself rather than its proxy: an id
    the stream introduces without saying what it replaces is the original bug,
    and a second unannounced id is exactly what mounted the second row. The
    proof that no second row results is in ``tests/unit/tui``, driven against
    the real app.
    """
    stream = ScriptedStream(
        [
            [
                StreamToolCallDelta(index=0, name="echo"),
                StreamToolCallDelta(index=0, argument_delta='{"text": '),
                StreamToolCallDelta(index=0, id="call_late"),
                StreamToolCallDelta(index=0, argument_delta='"hi"}'),
                StreamEndEvent(stop_reason="tool_calls"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    executed: list[str] = []
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    loop = AgentLoop()

    composes = [
        event
        async for event in loop.run([Message.user("go")], context, make_config(stream), None)
        if isinstance(event, ToolCallComposeEvent)
    ]

    # Walk the stream the way a consumer does and retire each superseded key.
    # Anything still standing at the end is a row that consumer would be
    # holding; more than one of those is the two-rows-for-one-call bug.
    outstanding: list[str] = []
    for event in composes:
        superseded = event.supersedes_tool_call_id
        if superseded and superseded in outstanding:
            outstanding.remove(superseded)
        if event.tool_call_id not in outstanding:
            outstanding.append(event.tool_call_id)
    assert outstanding == ["call_late"]

    # And the surviving key is the one execution uses, which is the equality
    # whose absence stranded the row in the first place.
    assert executed == ["echo"]


class TestSystemBlocksAreReadAtEveryCall:
    """Live session instructions reach the next model step of the same run."""

    @staticmethod
    def _two_call_stream() -> ScriptedStream:
        return ScriptedStream(
            [
                [
                    tool_call_delta(0, id="c1", name="echo", args="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
            ]
        )

    @pytest.mark.asyncio
    async def test_a_goal_change_between_calls_lands_on_the_next_one(self):
        live = [["stable", "goal: old"]]
        stream = self._two_call_stream()

        async def execute(tool_call_id, args, signal, on_update, context):
            # The user runs /goal while this tool is in flight.
            live[0] = ["stable", "goal: new"]
            return ToolResult(
                tool_call_id=tool_call_id, tool_name="echo", content=[TextContent(text="ok")]
            )

        tool = AgentTool(name="echo", parameters={"type": "object"}, execute=execute)
        context = LoopContext(system_blocks=["stable", "goal: old"], tools=[tool])
        config = make_config(stream, get_system_blocks=lambda _model: live[0])

        async for _ in AgentLoop().run([Message.user("go")], context, config, None):
            pass

        assert [request.system_blocks for request in stream.requests] == [
            ["stable", "goal: old"],
            ["stable", "goal: new"],
        ]

    @pytest.mark.asyncio
    async def test_an_async_block_resolver_is_supported(self):
        stream = self._two_call_stream()
        executed: list[str] = []
        context = LoopContext(system_blocks=["snapshot"], tools=[echo_tool(executed)])

        async def resolve(_model: ModelSpec) -> list[str]:
            await asyncio.sleep(0)
            return ["live"]

        async for _ in AgentLoop().run(
            [Message.user("go")], context, make_config(stream, get_system_blocks=resolve), None
        ):
            pass

        assert [request.system_blocks for request in stream.requests] == [["live"], ["live"]]

    @pytest.mark.asyncio
    async def test_goal_change_on_step_start_reaches_the_not_yet_started_call(self):
        live = [["goal: old"]]
        stream = ScriptedStream(
            [[StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]]
        )
        context = LoopContext(system_blocks=["goal: old"])
        events = AgentLoop().run(
            [Message.user("go")],
            context,
            make_config(stream, get_system_blocks=lambda _model: live[0]),
            None,
        )

        async for event in events:
            if event.type == "turn_start":
                live[0] = ["goal: new"]

        assert stream.requests[0].system_blocks == ["goal: new"]

    @pytest.mark.asyncio
    async def test_model_is_resolved_after_an_async_block_refresh(self):
        new = ModelSpec(provider="test", model_id="new")
        current = [MODEL]
        stream = ScriptedStream(
            [[StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]]
        )
        context = LoopContext(system_blocks=["snapshot"])

        async def blocks(model: ModelSpec) -> list[str]:
            await asyncio.sleep(0)
            current[0] = new
            return [f"Model: {model.model_id}"]

        async for _ in AgentLoop().run(
            [Message.user("go")],
            context,
            make_config(stream, get_system_blocks=blocks, get_model=lambda: current[0]),
            None,
        ):
            pass

        # A change DURING an async block build belongs to the next call; this
        # request stays internally consistent instead of pairing new-model wire
        # options with an old-model environment block.
        assert stream.requests[0].model == MODEL
        assert stream.requests[0].system_blocks == ["Model: m"]

    @pytest.mark.asyncio
    async def test_a_broken_block_resolver_uses_the_snapshot(self, caplog):
        stream = self._two_call_stream()
        executed: list[str] = []
        context = LoopContext(system_blocks=["snapshot"], tools=[echo_tool(executed)])

        def broken(_model: ModelSpec) -> list[str]:
            raise RuntimeError("block resolver exploded")

        with caplog.at_level(logging.ERROR):
            async for _ in AgentLoop().run(
                [Message.user("go")], context, make_config(stream, get_system_blocks=broken), None
            ):
                pass

        assert [request.system_blocks for request in stream.requests] == [
            ["snapshot"],
            ["snapshot"],
        ]
        assert "block resolver exploded" in caplog.text


class TestTheModelIsReadAtEveryCall:
    """A model switched mid-run reaches the run's NEXT provider call.

    A run is a chain of provider calls with tool batches between them, and
    ``LoopConfig.model`` is bound once when the host builds the config. On its
    own that pinned every call of a run to the model it started on, so a user
    switching model while the agent worked saw the switch ignored until their
    next message. ``get_model`` is asked once per call instead.
    """

    @staticmethod
    def _two_call_stream() -> ScriptedStream:
        return ScriptedStream(
            [
                [
                    tool_call_delta(0, id="c1", name="echo", args="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
            ]
        )

    @staticmethod
    def _labels(stream: ScriptedStream) -> list[str]:
        return [f"{r.model.provider}/{r.model.model_id}" for r in stream.requests]

    @pytest.mark.asyncio
    async def test_a_switch_between_calls_lands_on_the_next_one(self):
        """The point of the feature: the second call of the SAME run switches."""
        new = ModelSpec(provider="test", model_id="new")
        current = [MODEL]
        stream = self._two_call_stream()

        async def execute(tool_call_id, args, signal, on_update, context):
            # The user runs /model while this tool is in flight.
            current[0] = new
            return ToolResult(
                tool_call_id=tool_call_id, tool_name="echo", content=[TextContent(text="ok")]
            )

        tool = AgentTool(name="echo", parameters={"type": "object"}, execute=execute)
        context = LoopContext(system_blocks=["sys"], tools=[tool])
        config = make_config(stream, get_model=lambda: current[0])

        async for _ in AgentLoop().run([Message.user("go")], context, config, None):
            pass

        assert self._labels(stream) == ["test/m", "test/new"]

    @pytest.mark.asyncio
    async def test_a_config_without_a_resolver_still_runs(self):
        """Every embedder and test double builds a LoopConfig with no ``get_model``."""
        stream = self._two_call_stream()
        executed: list[str] = []
        context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])

        async for _ in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
            pass

        assert self._labels(stream) == ["test/m", "test/m"]

    @pytest.mark.asyncio
    async def test_a_broken_resolver_does_not_lose_the_turn(self, caplog):
        """A host accessor that raises is a host bug, not a reason to bin the work.

        Discriminating: it asserts the run COMPLETED on the snapshot model, so a
        resolver that raised into the loop would fail this rather than be
        silently tolerated by a test that only checked the label.
        """
        stream = self._two_call_stream()
        executed: list[str] = []
        context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])

        def broken() -> ModelSpec:
            raise RuntimeError("host accessor exploded")

        config = make_config(stream, get_model=broken)
        ends = []
        with caplog.at_level(logging.ERROR):
            async for event in AgentLoop().run([Message.user("go")], context, config, None):
                if isinstance(event, AgentEndEvent):
                    ends.append(event)

        assert self._labels(stream) == ["test/m", "test/m"]
        assert ends and ends[-1].error is None and not ends[-1].aborted
        assert "host accessor exploded" in caplog.text

    @pytest.mark.asyncio
    async def test_a_resolver_returning_none_falls_back_to_the_snapshot(self):
        """``None`` means "nothing better to say", not "call a model of None"."""
        stream = self._two_call_stream()
        executed: list[str] = []
        context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
        config = make_config(stream, get_model=lambda: None)

        async for _ in AgentLoop().run([Message.user("go")], context, config, None):
            pass

        assert self._labels(stream) == ["test/m", "test/m"]


class TestTheContextHintIsStampedPerRequestByTheLoop:
    """``ChatRequest.context_tokens_hint`` is stamped by the LOOP, per call.

    The hint picks the Anthropic prompt-cache TTL, and the loop is the owner
    of the conversation its calls belong to. Two contracts (review F8/F9):
    the host's ``get_context_tokens_hint`` is only the cross-turn SEED, and
    once a call in this run reports ``Usage.context_tokens`` that count wins
    for the rest of the run — a subagent is one turn for its whole life, and
    a tool loop crosses the threshold long before the host's figure moves.
    """

    @staticmethod
    def _three_call_stream(reported: list[int | None]) -> ScriptedStream:
        def turn(context: int | None, more: bool) -> list[StreamEvent]:
            events: list[StreamEvent] = []
            if more:
                events.append(tool_call_delta(0, id="c", name="echo", args="{}"))
            if context is not None:
                events.append(StreamUsageEvent(usage=Usage(input_tokens=1, context_tokens=context)))
            events.append(StreamEndEvent(stop_reason="toolUse" if more else "stop"))
            return events

        return ScriptedStream(
            [turn(reported[0], True), turn(reported[1], True), turn(reported[2], False)]
        )

    @staticmethod
    def _hints(stream: ScriptedStream) -> list[int | None]:
        return [r.context_tokens_hint for r in stream.requests]

    async def _run(self, stream: ScriptedStream, **kwargs: Any) -> None:
        executed: list[str] = []
        context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
        async for _ in AgentLoop().run(
            [Message.user("go")], context, make_config(stream, **kwargs), None
        ):
            pass

    @pytest.mark.asyncio
    async def test_the_seed_covers_the_first_call_and_in_run_counts_take_over(self):
        """Call 1 carries the host's seed; call N+1 carries what call N reported."""
        stream = self._three_call_stream([160_000, 170_000, 180_000])

        await self._run(stream, get_context_tokens_hint=lambda: 140_000)

        assert self._hints(stream) == [140_000, 160_000, 170_000]

    @pytest.mark.asyncio
    async def test_without_a_seed_the_first_call_is_unstamped(self):
        """No host callback (a subagent's first request, a bare embedder): the
        client's own estimate decides call 1, and the run still learns its
        size from call 1's report — the case the turn-boundary-only update
        never covered."""
        stream = self._three_call_stream([160_000, 170_000, 180_000])

        await self._run(stream)

        assert self._hints(stream) == [None, 160_000, 170_000]

    @pytest.mark.asyncio
    async def test_a_call_that_reports_no_count_keeps_the_last_one(self):
        """A wire that omits ``context_tokens`` must not blank the hint —
        that would send a large context out at 5m by the byte estimate."""
        stream = self._three_call_stream([160_000, None, 180_000])

        await self._run(stream, get_context_tokens_hint=lambda: None)

        assert self._hints(stream) == [None, 160_000, 160_000]


class TestNoTurnLeavesTheLoopWithoutAGenerationBound:
    """Every ``ChatRequest`` the loop builds carries a ``max_tokens``.

    The loop is where the TUI's turns go out, so it is the interface that
    shared the benchmark's defect: no request named a bound of its own, so the
    wire carried the model's advertised CAPABILITY (943,718 tokens on a 1M
    window) and one measured decision returned ``output_tokens=97189`` with
    ``reasoning_tokens=95098``. The bound is filled by the request contract
    (``harness/types.DEFAULT_TURN_OUTPUT_TOKENS``) rather than set at this call
    site, so this asserts the loop's requests ARE bounded by it -- including a
    tool loop, where the second call is built by the same code path as the
    first.
    """

    @staticmethod
    async def _run(stream: ScriptedStream, **kwargs: Any) -> None:
        context = LoopContext(system_blocks=["sys"], tools=[echo_tool([])])
        async for _ in AgentLoop().run(
            [Message.user("go")], context, make_config(stream, **kwargs), None
        ):
            pass

    @staticmethod
    def _two_calls() -> ScriptedStream:
        return ScriptedStream(
            [
                [
                    tool_call_delta(0, id="c", name="echo", args="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamEndEvent(stop_reason="stop")],
            ]
        )

    @pytest.mark.asyncio
    async def test_a_model_advertising_no_cap_is_bounded_by_the_policy(self):
        """The default ``ModelSpec`` advertises 8,192; the run must ask for
        something, not nothing."""
        stream = self._two_calls()

        await self._run(stream)

        assert [r.max_tokens for r in stream.requests] == [turn_output_budget(MODEL)] * 2
        assert all(r.max_tokens and r.max_tokens > 0 for r in stream.requests)

    @pytest.mark.asyncio
    async def test_a_model_advertising_a_huge_cap_is_capped_at_the_policy(self):
        """The muse-spark shape: 1M window, 943,718 advertised -- which is 90%
        of that window. Before the bound rode the contract, this is the request
        that asked for the advertised capability on every call."""
        spec = ModelSpec(
            provider="openrouter",
            model_id="meta/muse-spark-1.3",
            context_window=1_048_576,
            max_output_tokens=943_718,
        )
        stream = self._two_calls()

        await self._run(stream, model=spec)

        assert [r.max_tokens for r in stream.requests] == [DEFAULT_TURN_OUTPUT_TOKENS] * 2


# ---------------------------------------------------------------------------
# Immediate abort: Esc must halt the turn NOW, not at the next natural boundary
# ---------------------------------------------------------------------------


def _blocking_tool(
    name: str,
    started: asyncio.Event,
    *,
    interruptible: bool,
    outcome: dict[str, str],
) -> AgentTool:
    """A tool that parks forever and records how its run ended.

    ``outcome`` is written by the tool itself, so a test can tell "the abort
    cancelled it" apart from "the tool finished on its own and the loop merely
    stopped waiting" — a distinction the loop's own events cannot make.
    """

    async def execute(tool_call_id, args, signal, on_update, context):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            outcome[name] = "cancelled"
            raise
        outcome[name] = "completed"
        return ToolResult(
            tool_call_id=tool_call_id, tool_name=name, content=[TextContent(text="late")]
        )

    return AgentTool(
        name=name,
        parameters={"type": "object", "properties": {}},
        interruptible=interruptible,
        execute=execute,
    )


@pytest.mark.parametrize("interruptible", [False, True])
@pytest.mark.asyncio
async def test_abort_cancels_a_running_tool_whatever_its_interruptible_flag(interruptible):
    """Esc stops a tool mid-run even when it never opted into interruption.

    ``interruptible`` means "steering may redirect this", which is a different
    and weaker permission than "the user may stop this". Before this, a batch
    of non-interruptible calls ignored the abort completely and the turn ended
    only when the slowest one finished; the user's stop appeared to do nothing.
    """
    started = asyncio.Event()
    outcome: dict[str, str] = {}
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="block", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(
        tools=[_blocking_tool("block", started, interruptible=interruptible, outcome=outcome)]
    )
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()

    events: list[Any] = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, config, signal):
            events.append(event)

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(started.wait(), timeout=5)
    signal.abort("interrupted")
    # Generous relative to the ~0s the fix achieves, but far below the 30 s the
    # tool would otherwise run: the assertion is "promptly", not a stopwatch.
    await asyncio.wait_for(task, timeout=5)

    assert outcome == {"block": "cancelled"}
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True
    # Still paired: an abort must not leave a tool_use without its tool_result,
    # or the next request is rejected outright by the provider.
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["c1"]
    assert all(m.is_error for m in tool_messages)


@pytest.mark.asyncio
async def test_abort_cancels_every_tool_in_a_parallel_batch():
    """One press stops the whole batch, not just the call that noticed first."""
    started_a, started_b = asyncio.Event(), asyncio.Event()
    outcome: dict[str, str] = {}
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="a", args="{}"),
                tool_call_delta(1, id="c2", name="b", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(
        tools=[
            _blocking_tool("a", started_a, interruptible=False, outcome=outcome),
            _blocking_tool("b", started_b, interruptible=True, outcome=outcome),
        ]
    )
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()

    async def run() -> None:
        async for _ in loop.run([Message.user("go")], context, config, signal):
            pass

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(asyncio.gather(started_a.wait(), started_b.wait()), timeout=5)
    signal.abort("interrupted")
    await asyncio.wait_for(task, timeout=5)

    assert outcome == {"a": "cancelled", "b": "cancelled"}
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert {m.tool_call_id for m in tool_messages} == {"c1", "c2"}


@pytest.mark.asyncio
async def test_abort_cuts_a_stalled_model_stream():
    """A model that has gone quiet is dropped on abort, not waited out.

    The provider stream sits in an ``await`` between tokens, so an abort used
    to take effect only when the NEXT event arrived. On a stalled or
    slow-reasoning stream that is seconds of a UI painting a turn the user has
    already stopped.
    """
    reached_second_token = False
    first_token = asyncio.Event()

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        async def gen():
            nonlocal reached_second_token
            yield StreamTextDelta(delta="thinking")
            first_token.set()
            await asyncio.sleep(30)  # the model goes quiet
            reached_second_token = True
            yield StreamTextDelta(delta="never")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    context = LoopContext(tools=[])
    config = make_config(stream_fn, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()

    events: list[Any] = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, config, signal):
            events.append(event)

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(first_token.wait(), timeout=5)
    signal.abort("interrupted")
    await asyncio.wait_for(task, timeout=5)

    assert not reached_second_token, "the stalled stream was waited out instead of dropped"
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True
    # The text produced BEFORE the abort survives: a stop keeps what was said.
    assistant = next(
        m for m in context.messages if isinstance(m, Message) and m.role == "assistant"
    )
    assert assistant.text == "thinking"


@pytest.mark.asyncio
async def test_an_unaborted_stream_is_untouched_by_the_abort_wrapper():
    """The abort-aware pull must not drop, reorder or duplicate events."""
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="a"),
                StreamTextDelta(delta="b"),
                tool_call_delta(0, id="c1", name="echo", args='{"text":"x"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    executed: list[str] = []
    context = LoopContext(tools=[echo_tool(executed)])
    signal = AbortSignal()  # present but never fired
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, make_config(stream), signal):
        events.append(event)

    assert executed == ["echo"]
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is False
    assistants = [m for m in context.messages if isinstance(m, Message) and m.role == "assistant"]
    assert assistants[0].text == "ab"
    assert assistants[-1].text == "done"


@pytest.mark.asyncio
async def test_a_provider_failure_still_surfaces_through_the_abort_wrapper():
    """The stream wrapper must not swallow errors.

    It drains the provider on a pump task, so a failure now reaches the loop as
    that task's exception rather than as a raise from the ``async for``. If it
    were dropped, a dead provider would look like a clean empty turn — the loop
    would report success and the user would see a turn that did nothing.
    """

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        async def gen():
            yield StreamTextDelta(delta="partial")
            raise ProviderError(500, "upstream exploded", retryable=False)

        return gen()

    context = LoopContext(tools=[])
    signal = AbortSignal()  # present but never fired
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, make_config(stream_fn), signal):
        events.append(event)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is False, "a provider failure is an error, not a user abort"
    assert end.error is not None and "upstream exploded" in end.error


@pytest.mark.asyncio
async def test_a_signal_aborted_before_the_run_does_not_wedge_the_turn():
    """Review round 1, B1. An abort that has ALREADY fired must end the run.

    The stream is drained by a pump task, and ``ensure_future`` only SCHEDULES
    it — so a cancel landing before the body runs executed no statement inside
    it, ``finally`` included. Waking the consumer from that ``finally`` left
    the drain parked on a notification nobody would ever send, and the turn
    never ended: `is_streaming` stayed True and every later prompt was
    rejected, from the very keypress this feature is about.

    Reachable without touching internals: `Session._emit` awaits every handler,
    so an Esc during `turn_end` delivery lands after the loop's post-batch
    abort check and before the next model call.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="hi"), StreamEndEvent(stop_reason="stop")]])
    context = LoopContext(tools=[])
    signal = AbortSignal()
    signal.abort("interrupted")  # fired BEFORE the run starts
    loop = AgentLoop()

    events = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, make_config(stream), signal):
            events.append(event)

    # The bug was an infinite hang; the timeout IS the assertion.
    await asyncio.wait_for(run(), timeout=5)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True


@pytest.mark.parametrize("interruptible", [False, True])
@pytest.mark.asyncio
async def test_an_aborted_tool_still_emits_its_end_event(interruptible):
    """Review round 1, B2. Every start event needs its end event.

    The batch-wide abort watcher cancels the runner coroutine from OUTSIDE.
    ``interruptible_runner``'s handler only caught its INNER task's
    cancellation, so an outer cancel unwound past ``park`` — which is what
    emits ``tool_execution_end``. The backfill kept the wire legal, but it
    emits no events, so every consumer other than the TUI was left with a tool
    that never finished: the API server holds the record IN_PROGRESS forever
    and never publishes a TOOL_END. It hits bash, eval, wait, hub, ask, web
    search and every MCP tool, which set ``interruptible=True``.
    """
    started = asyncio.Event()
    outcome: dict[str, str] = {}
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="block", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(
        tools=[_blocking_tool("block", started, interruptible=interruptible, outcome=outcome)]
    )
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()

    events: list[Any] = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, config, signal):
            events.append(event)

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(started.wait(), timeout=5)
    signal.abort("interrupted")
    await asyncio.wait_for(task, timeout=10)

    starts = [e for e in events if isinstance(e, ToolExecutionStartEvent)]
    ends = [e for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert len(starts) == 1
    assert len(ends) == len(starts), "a started tool card was never settled"
    assert {e.tool_call_id for e in ends} == {e.tool_call_id for e in starts}
    # The backfill was the one abort emitter that forgot the marker. Pin it:
    # this end event IS the backfill's own, and the frontends settle it as the
    # dim `interrupted` row only because of this field.
    from local_operator.harness.loop import FAULT_KEY

    assert all((e.result.details or {}).get(FAULT_KEY) == "aborted" for e in ends)


@pytest.mark.asyncio
async def test_a_slow_tool_unwind_does_not_hold_the_turn_open():
    """Review round 1, M1. ``ABORT_DRAIN_TIMEOUT_S`` must actually bound.

    A cancelled tool is entitled to unwind — bash kills its process group — but
    not to hold the turn while it does. The first implementation bounded the
    wrong wait: the drain sat until every task had settled, so the ``finally``
    budget had nothing left to bound and a six-second unwind still cost six
    seconds. That is this feature's own bug, moved from the tool body into its
    cleanup.
    """
    started = asyncio.Event()
    unwind = 6.0

    async def execute(tool_call_id, args, signal, on_update, context) -> ToolResult:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(unwind)  # a process group refusing to die
            raise
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="stubborn", content=[TextContent(text="late")]
        )

    tool = AgentTool(
        name="stubborn",
        parameters={"type": "object", "properties": {}},
        execute=execute,
    )
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="stubborn", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool])
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()

    async def run() -> None:
        async for _ in loop.run([Message.user("go")], context, config, signal):
            pass

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(started.wait(), timeout=5)
    began = time.monotonic()
    signal.abort("interrupted")
    await asyncio.wait_for(task, timeout=unwind + 10)
    elapsed = time.monotonic() - began

    assert elapsed < unwind - 1, (
        f"the turn waited {elapsed:.1f}s for a {unwind}s unwind despite a "
        f"{ABORT_DRAIN_TIMEOUT_S}s budget"
    )
    # Still paired, even though the tool never parked its own result.
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["c1"]


@pytest.mark.asyncio
async def test_a_slow_unwind_still_reports_the_tool_as_ENDED():
    """Review round 2, R2. The drain timeout must not swallow the end event.

    A tool whose cleanup outruns ``ABORT_DRAIN_TIMEOUT_S`` had its start event
    announced and no end event ever: the backfill repaired the RESULTS so the
    wire stayed legal, but emitted nothing, so a consumer holding execution
    records by id kept that one IN_PROGRESS forever and never published a
    TOOL_END on its stream. The TUI survives it by retiring orphaned cards at
    the turn boundary; the API server does not.

    That is the same damage ``interruptible_runner``'s cancellation handler
    exists to prevent — it closes the fast path, and this closes the slow one.
    """
    started = asyncio.Event()

    async def execute(tool_call_id, args, signal, on_update, context) -> ToolResult:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(ABORT_DRAIN_TIMEOUT_S + 2)  # outruns the budget
            raise
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="stubborn", content=[TextContent(text="late")]
        )

    tool = AgentTool(
        name="stubborn",
        parameters={"type": "object", "properties": {}},
        execute=execute,
    )
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="stubborn", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool])
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()

    events: list[Any] = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, config, signal):
            events.append(event)

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(started.wait(), timeout=5)
    signal.abort("interrupted")
    await asyncio.wait_for(task, timeout=ABORT_DRAIN_TIMEOUT_S + 10)

    starts = [e for e in events if isinstance(e, ToolExecutionStartEvent)]
    ends = [e for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert len(starts) == 1, "the tool never announced its start"
    assert len(ends) == 1, (
        "the tool was announced as started and never as ended, so a consumer "
        "holding it by id keeps that execution IN_PROGRESS forever"
    )
    assert ends[0].tool_call_id == starts[0].tool_call_id
    assert ends[0].is_error, "an aborted tool must not be reported as a clean success"


@pytest.mark.asyncio
async def test_the_post_abort_backfill_reports_how_long_the_tool_actually_RAN():
    """Review round 2, MAJOR-3. The backfill was the one emitter with no clock.

    Three of the four ``ToolExecutionEndEvent`` emitters are built inside the
    runner that owns ``started_at`` and stamp ``duration_s`` from it. The
    post-abort backfill is built in the batch body instead, and so reported a
    call it had genuinely measured \u2014 the tool really did execute for a span
    before the abort cut it off \u2014 as having no duration at all.

    That mattered beyond tidiness because ``duration_s`` has no validator ORing
    it with ``result.duration_s`` the way ``_sync_error_flag`` does for the
    error bit. The number is the ONLY record of the interval: a viewer that
    watched the call start times it locally, but one that adopted the row
    mid-execution (a sidebar switch) has no zero of its own and can print only
    what the executor measured. So the same aborted call showed a duration to
    the viewer who happened to be watching and a blank to the one who was not,
    and a replay off the persisted payload agreed with neither.

    Both halves are asserted, because filling one alone is what produced the
    split: the live consumer reads the top-level field and a replay reads the
    nested one.
    """
    started = asyncio.Event()
    # Long enough that a stamp of 0.0 (or a missing one) is unambiguous, short
    # enough not to pad the suite. Asserted as a floor, never as an equality:
    # the sleep is a lower bound on the span, not a measurement of it.
    ran_for = 0.4

    async def execute(tool_call_id, args, signal, on_update, context) -> ToolResult:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            # Outrun the drain budget, which is what routes this call through
            # the BACKFILL rather than through `park`'s own stamped emitter.
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(ABORT_DRAIN_TIMEOUT_S + 2)
            raise
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="stubborn", content=[TextContent(text="late")]
        )

    tool = AgentTool(
        name="stubborn", parameters={"type": "object", "properties": {}}, execute=execute
    )
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="stubborn", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool])
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()

    events: list[Any] = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, config, signal):
            events.append(event)

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(started.wait(), timeout=5)
    # Let the tool genuinely execute before the abort, so "did it measure?" and
    # "did it stamp a zero?" are distinguishable in the assertion below.
    await asyncio.sleep(ran_for)
    signal.abort("interrupted")
    await asyncio.wait_for(task, timeout=ABORT_DRAIN_TIMEOUT_S + 10)

    ends = [e for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert len(ends) == 1
    end = ends[0]
    assert end.duration_s is not None, (
        "the backfill emitted an end event with no interval, so a viewer that "
        "adopted this row mid-execution can never learn how long it ran"
    )
    assert end.duration_s >= ran_for, "the stamp must be the measured span, not a zero"
    assert end.result.duration_s == end.duration_s, (
        "the two halves must agree: the live consumer reads the top-level "
        "field and a replay reads the nested one, and nothing syncs them"
    )
    # The receipt a REPLAY reads is the same number, which is the whole point.
    payload = Message.tool_result(end.result).provider_payload
    assert payload is not None, "the measured interval must survive into the persisted row"
    assert payload["duration_s"] == end.duration_s


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_s", [ABORT_DRAIN_TIMEOUT_S + 0.5, ABORT_DRAIN_TIMEOUT_S + 4.0])
async def test_the_backfill_measures_the_abort_not_the_drain_deadline(cleanup_s: float):
    """Review round 3, MAJOR-4. The stamp must be a property of the TOOL.

    Round 2 gave this emitter a duration; it stamped ``now``, and ``now`` here
    is not a fact about the tool. The backfill runs only after the drain loop
    has waited out ``ABORT_DRAIN_TIMEOUT_S``, and a call is routed here only
    BECAUSE its unwind outran that budget — so ``now - started_at`` always
    contains the whole drain wait. A tool that did 0.1s of work reported 2.1s,
    and reported it for cleanups of 2.5s, 4s and 8s alike: the number was the
    deadline, constant for every call that reaches this emitter.

    That is the failure this PR exists to remove, arriving through the fix for
    it — a plausible wrong number on the ONE surface that can print only what
    the executor measured (a viewer that adopted the row has no zero of its
    own), and it persists into ``provider_payload`` for every later replay.

    Parametrised over two cleanup lengths straddling nothing in particular but
    differing by 3.5s, because the tell is not the absolute value: it is that
    the reading does NOT move when only the cleanup moves. A stamp taken at the
    deadline would be ~equal across both AND ~equal to the budget; a stamp taken
    at the abort is ~equal across both AND ~equal to the work. Asserting against
    the work is what distinguishes them.
    """
    started = asyncio.Event()
    # The tool's REAL work, held constant while the cleanup varies. Generous
    # enough to sit well clear of scheduling noise and far below the budget, so
    # "measured the tool" and "measured the deadline" cannot be confused.
    ran_for = 0.3

    async def execute(tool_call_id, args, signal, on_update, context) -> ToolResult:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            # Outruns the drain budget, which is what routes this call through
            # the BACKFILL rather than through `park`'s own stamped emitter.
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(cleanup_s)
            raise
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="stubborn", content=[TextContent(text="late")]
        )

    tool = AgentTool(
        name="stubborn", parameters={"type": "object", "properties": {}}, execute=execute
    )
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="stubborn", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool])
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()

    events: list[Any] = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, config, signal):
            events.append(event)

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(started.wait(), timeout=5)
    await asyncio.sleep(ran_for)
    signal.abort("interrupted")
    await asyncio.wait_for(task, timeout=ABORT_DRAIN_TIMEOUT_S + cleanup_s + 15)

    ends = [e for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert len(ends) == 1
    measured = ends[0].duration_s
    assert measured is not None

    # THE ASSERTION THAT FAILS ON THE OLD CODE. The stamp must not contain the
    # drain wait: anything at or past the budget is the deadline leaking in.
    # Bounded well under it rather than at it, so the test states "measured the
    # tool" rather than merely "not quite the whole budget".
    assert measured < ABORT_DRAIN_TIMEOUT_S / 2, (
        f"reported {measured:.3f}s for {ran_for}s of work with a {cleanup_s}s cleanup: "
        "the stamp is measuring the drain budget, not the tool"
    )
    # And it IS the span, not merely a small number: a floor, because the sleep
    # bounds the work from below and nothing measures it exactly.
    assert measured >= ran_for
    # Both halves and the persisted receipt carry the corrected number.
    assert ends[0].result.duration_s == measured
    payload = Message.tool_result(ends[0].result).provider_payload
    assert payload is not None
    assert payload["duration_s"] == measured


@pytest.mark.asyncio
async def test_a_late_parking_tool_is_not_robbed_of_its_end_event_mid_backfill(monkeypatch):
    """The final flush must emit an end parked after the drain has expired.

    Two calls make the boundary observable: c1 parks immediately on abort, while
    c2 cannot finish cancellation until the consumer is suspended on c1's end.
    At that exact yield, c2 parks synchronously and the controlled budget expires.
    The backfill sees c2's filled slot and owes no synthetic end, leaving the
    final queue flush as the only path that can emit c2's real end event.
    """
    started = asyncio.Event()
    parked = asyncio.Event()
    allow_park = asyncio.Event()
    started_count = 0
    monkeypatch.setattr(loop_module, "ABORT_DRAIN_TIMEOUT_S", ControlledDrainBudget(parked))

    async def parks_immediately(tool_call_id, args, signal, on_update, context) -> ToolResult:
        nonlocal started_count
        started_count += 1
        if started_count == 2:
            started.set()
        await asyncio.sleep(30)
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="first", content=[TextContent(text="late")]
        )

    async def parks_at_flush_boundary(tool_call_id, args, signal, on_update, context) -> ToolResult:
        nonlocal started_count
        started_count += 1
        if started_count == 2:
            started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            with contextlib.suppress(asyncio.CancelledError):
                await allow_park.wait()
            # No await may separate this signal from the runner's synchronous
            # park: the consumer must resume only after c2 has filled its slot
            # and queued the end event that solely the final flush can emit.
            parked.set()
            raise
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="second", content=[TextContent(text="late")]
        )

    tools = [
        AgentTool(
            name="first",
            parameters={"type": "object", "properties": {}},
            execute=parks_immediately,
        ),
        AgentTool(
            name="second",
            parameters={"type": "object", "properties": {}},
            execute=parks_at_flush_boundary,
        ),
    ]
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="first", args="{}"),
                tool_call_delta(1, id="c2", name="second", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=tools)
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()
    events: list[Any] = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, config, signal):
            events.append(event)
            if isinstance(event, ToolExecutionEndEvent) and event.tool_call_id == "c1":
                # Every yielded event reaches an awaiting consumer, matching the
                # TUI paint/API write shape rather than draining synchronously.
                allow_park.set()
                await asyncio.wait_for(parked.wait(), timeout=5)
            await asyncio.sleep(0)

    task = asyncio.create_task(run())
    await asyncio.wait_for(started.wait(), timeout=5)
    signal.abort("interrupted")
    await asyncio.wait_for(task, timeout=15)

    started_ids = [e.tool_call_id for e in events if isinstance(e, ToolExecutionStartEvent)]
    ended_ids = [e.tool_call_id for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert sorted(started_ids) == ["c1", "c2"]
    for call_id in started_ids:
        assert ended_ids.count(call_id) == 1, (
            f"{call_id} was announced as started and ended {ended_ids.count(call_id)} "
            f"times; every started call needs exactly one end (ends={ended_ids})"
        )

    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert sorted(str(m.tool_call_id) for m in tool_messages) == ["c1", "c2"]


@pytest.mark.asyncio
async def test_a_call_that_never_started_is_never_announced_as_ended():
    """Review round 4, R4-1. The flush must share the backfill's own guard.

    A planning failure — an unknown tool name, a duplicate call id — is parked
    up front by ``park()``, which queues an end event for a call that never
    emitted a START. That was harmless only because nothing drained the queue
    afterwards; the flush added for R3-1 reads it and announces the end of a
    call no consumer ever saw begin, which is the mirror image of the bug the
    flush exists to fix and is what the backfill a few lines below explicitly
    refuses to do.

    Reachable from a hallucinated tool name alone: no abort, no timing window.
    """
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="no_such_tool", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[])
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    loop = AgentLoop()

    events: list[Any] = []
    async for event in loop.run([Message.user("go")], context, config, None):
        events.append(event)

    started_ids = {e.tool_call_id for e in events if isinstance(e, ToolExecutionStartEvent)}
    ended_ids = [e.tool_call_id for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert started_ids == set(), "a call with no resolvable tool must never start"
    assert [
        c for c in ended_ids if c not in started_ids
    ] == [], f"end event(s) {ended_ids} announced for calls that never started"
    # The wire is still paired: the failure's result reaches the model.
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert [str(m.tool_call_id) for m in tool_messages] == ["c1"]


@pytest.mark.asyncio
async def test_a_duplicate_call_id_does_not_suppress_the_real_calls_end_event():
    """Review round 5, R5-1. The flush's suppression must not be keyed by id.

    Call ids are NOT unique within a batch: a model can emit two calls with one
    id, and the loop keeps the first and turns the second into a planning
    failure. That leaves one id owned by two slots — one that STARTED and one
    that never did — so a suppression set keyed by id cannot tell them apart
    and swallows the genuine end event along with the parked one. The started
    call then keeps its start forever with no end, which is the same consumer
    damage the flush exists to prevent, arrived at from the other side.

    Counting per id is what makes it exact: swallow as many as are owed, no
    more. This asserts the invariant that survives either implementation —
    every call that STARTED gets exactly one end.
    """
    started = asyncio.Event()

    async def slow(tool_call_id, args, signal, on_update, context) -> ToolResult:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(ABORT_DRAIN_TIMEOUT_S + 0.3)
            raise
        return ToolResult(
            tool_call_id=tool_call_id, tool_name="slow", content=[TextContent(text="late")]
        )

    tool = AgentTool(
        name="slow",
        parameters={"type": "object", "properties": {}},
        execute=slow,
    )
    stream = ScriptedStream(
        [
            [
                # One id, twice: the second is dropped to a planning failure.
                tool_call_delta(0, id="dup", name="slow", args="{}"),
                tool_call_delta(1, id="dup", name="slow", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool])
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    signal = AbortSignal()
    loop = AgentLoop()

    events: list[Any] = []

    async def run() -> None:
        async for event in loop.run([Message.user("go")], context, config, signal):
            events.append(event)
            await asyncio.sleep(0.05)

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(started.wait(), timeout=5)
    signal.abort("interrupted")
    await asyncio.wait_for(task, timeout=ABORT_DRAIN_TIMEOUT_S + 15)

    started_ids = [e.tool_call_id for e in events if isinstance(e, ToolExecutionStartEvent)]
    ended_ids = [e.tool_call_id for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert started_ids == ["dup"], "exactly one of the colliding calls should run"
    assert ended_ids.count("dup") >= 1, (
        "the started call's end event was suppressed along with the duplicate's, "
        "leaving a start with no end"
    )
    # The duplicate never started, so it must not add an end of its own.
    assert ended_ids.count("dup") == len(
        started_ids
    ), f"expected one end per started call, got ends={ended_ids} starts={started_ids}"


@pytest.mark.asyncio
async def test_a_call_that_never_ran_still_reports_itself_to_the_operator():
    """Review round 6, R6-3. Suppressing the end event must not mean silence.

    `park` withholds the end event for a call that never started, which is
    right — but the headless renderer printed `✗ <name> failed` off exactly
    that event, so withholding it alone turned a visible diagnostic into
    nothing at all: an operator watching a hallucinated tool name saw the run
    simply produce no output about it.

    A notice is the honest carrier. It reports the failure without claiming a
    lifecycle that never began, and the model is unaffected either way because
    it still receives the parked `tool_result`.
    """
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="echo", args='{"text":"hi"}'),
                tool_call_delta(1, id="c2", name="no_such_tool", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[echo_tool(executed)])
    config = make_config(stream, interrupt_mode="immediate", has_steering_messages=lambda: False)
    loop = AgentLoop()

    events: list[Any] = []
    async for event in loop.run([Message.user("go")], context, config, None):
        events.append(event)

    notices = [e.text for e in events if isinstance(e, NoticeEvent)]
    assert any(
        "no_such_tool" in text for text in notices
    ), f"the unresolvable call produced no operator-visible diagnostic: {notices}"
    # Still no orphan end event, which is what R4-1/R5-1 fixed.
    started_ids = {e.tool_call_id for e in events if isinstance(e, ToolExecutionStartEvent)}
    ended_ids = [e.tool_call_id for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert [c for c in ended_ids if c not in started_ids] == []
    # And the model still gets both results, so the wire stays legal.
    tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
    assert sorted(str(m.tool_call_id) for m in tool_messages) == ["c1", "c2"]


def test_the_flush_suppression_counts_rather_than_matching():
    """Review round 6/7, R6-2 and R7-3. Pin the mechanism R5-1 was about.

    Exercises the REAL helper rather than a retyped copy of its logic. The
    behavioural tests cannot reach this branch: the source-side guard in `park`
    removes the collision it defends against (R6-1), so the code path is
    unreachable and a revert to a plain `set` leaves every other test green.
    A test that reproduced the rule inline had the same blind spot as the code
    it was meant to guard (R7-3) — this calls the function the loop calls.

    The rule: with N queued ends carrying one id and K owed suppression,
    exactly N-K survive. Matching by id instead of counting swallows both, and
    the one it must not swallow is the started call's genuine end.
    """
    # Two slots, one id: one started, one a duplicate that never did, so
    # exactly one suppression is owed.
    claimed: Counter[str] = Counter(["dup"])

    survived = [call_id for call_id in ("dup", "dup") if not _consume_claim(claimed, call_id)]

    assert survived == ["dup"], (
        "counting must swallow only what is owed; matching by id swallows the "
        "started call's genuine end event too, which is R5-1"
    )
    # And the claim is spent, not standing: a later end for the same id lives.
    assert _consume_claim(claimed, "dup") is False
    # An id nobody claimed is never suppressed.
    assert _consume_claim(Counter(), "other") is False


@pytest.mark.asyncio
async def test_wait_for_can_lose_an_item_delivered_at_its_timeout_boundary(monkeypatch):
    """Pin the production race that requires an explicit getter/timer race."""

    class ControlledTimeout:
        def __init__(self) -> None:
            self.armed = asyncio.Event()
            self.task: asyncio.Task[Any] | None = None
            self.expiring = False

        async def __aenter__(self):
            self.task = asyncio.current_task()
            self.armed.set()
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            if self.expiring and exc_type is asyncio.CancelledError:
                raise TimeoutError from exc
            return None

        def fire(self) -> None:
            self.expiring = True
            assert self.task is not None
            self.task.cancel()

    queue: asyncio.Queue[object] = asyncio.Queue()
    item = object()
    getter = asyncio.create_task(queue.get())
    await asyncio.sleep(0)  # Register the getter before arranging the boundary.
    controlled = ControlledTimeout()
    monkeypatch.setattr(asyncio.timeouts, "timeout", lambda _delay: controlled)
    waiting = asyncio.create_task(asyncio.wait_for(getter, timeout=30))
    await controlled.armed.wait()

    # Queue delivery runs first and dequeues the item; timeout cancellation then
    # wins before wait_for observes that result, reproducing the lost-item race.
    queue.put_nowait(item)
    asyncio.get_running_loop().call_soon(controlled.fire)

    with pytest.raises(TimeoutError):
        await waiting
    assert queue.empty()
    assert getter.done() and not getter.cancelled()
    assert getter.result() is item


@pytest.mark.asyncio
async def test_queue_get_wins_when_it_ties_the_timeout():
    queue = asyncio.Queue()
    item = object()
    queue.put_nowait(item)

    assert await _get_before_timeout(queue, timeout=0) is item
    assert queue.empty()


@pytest.mark.asyncio
async def test_queue_timeout_cancels_and_awaits_its_pending_getter():
    queue = asyncio.Queue()
    current = asyncio.current_task()
    tasks_before = {task for task in asyncio.all_tasks() if task is not current}

    with pytest.raises(TimeoutError):
        await _get_before_timeout(queue, timeout=0)

    tasks_after = {task for task in asyncio.all_tasks() if task is not current}
    assert tasks_after == tasks_before
    item = object()
    queue.put_nowait(item)
    await asyncio.sleep(0)
    assert queue.get_nowait() is item


@pytest.mark.asyncio
async def test_caller_cancellation_leaves_a_dequeued_item_in_the_queue():
    """A cancelled caller must not consume an item and drop it.

    The helper's whole purpose is that an item it takes off the queue is either
    returned or put back. The first version held that only for the TIMEOUT
    path: its cleanup cancelled and joined both contestants unconditionally, so
    a caller cancelled in the same turn a delivery landed discarded the item the
    getter had already dequeued. That is a silent divergence from the
    ``wait_for`` this replaced, which never touches an already-completed getter
    and so leaves the item in the queue (R1-1, agent review round 1).

    Unreachable as damage from today's sole caller — the abort drain is already
    unwinding and abandons the queue — but the divergence is exactly the class
    of bug this helper exists to prevent, so the invariant gets a test rather
    than an argument about reachability.

    Deterministic, not probabilistic: the loop below advances the event loop one
    turn at a time and cancels only once the getter has provably dequeued the
    item (``queue.empty()``), which is the precise state the old cleanup
    mishandled. Against the pre-fix helper this fails 200/200; after, 200/200
    preserve the item.
    """
    queue: asyncio.Queue[object] = asyncio.Queue()
    item = object()
    current = asyncio.current_task()
    tasks_before = {task for task in asyncio.all_tasks() if task is not current}

    # A timeout far past any scheduling jitter: the timer must never be the
    # reason this call ends, or the test would prove the already-covered path.
    caller = asyncio.create_task(_get_before_timeout(queue, timeout=30))
    await asyncio.sleep(0)  # Let the helper create and register its contestants.
    await asyncio.sleep(0)
    queue.put_nowait(item)

    # Spin until the getter has taken the item but the caller has not yet
    # resumed to receive it. Bounded so a helper that never dequeues fails here
    # rather than hanging.
    for _ in range(50):
        if queue.empty():
            break
        await asyncio.sleep(0)
    else:  # pragma: no cover - a helper that never dequeues is already broken
        pytest.fail("the getter never dequeued the item")
    assert not caller.done(), "caller resumed before it could be cancelled mid-delivery"

    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    # The item is back, and it is THE item: a reclaim that put back something
    # else would satisfy a bare length check.
    assert queue.qsize() == 1
    assert queue.get_nowait() is item

    # And the reclaim did not come at the cost of the property the timeout path
    # already had: no contestant survives this call.
    tasks_after = {task for task in asyncio.all_tasks() if task is not current}
    assert tasks_after == tasks_before


# ---------------------------------------------------------------------------
# Refusal terminal: the model said no, and the run must end saying WHY
# ---------------------------------------------------------------------------


class TestRefusalEndsTheRunVisibly:
    """``stop_reason="refusal"`` used to fall through to the clean-stop path:
    the loop treated it as a finished answer and the frame showed an empty
    turn. It must end the run the way an error does — dangling calls paired,
    no further model calls — while carrying the provider's refusal message
    on the ``agent_end`` so a UI can show it.
    """

    @pytest.mark.asyncio
    async def test_refusal_ends_the_run_with_the_providers_message(self) -> None:
        stream = ScriptedStream(
            [
                [
                    StreamEndEvent(
                        stop_reason="refusal",
                        error="model refused: I can't help with that. [finish_reason=stop]",
                    )
                ],
                # A second scripted turn that must NEVER run: a refusal is
                # terminal, and reaching this script means the loop fed the
                # refusal back for another call.
                [StreamTextDelta(delta="unreachable"), StreamEndEvent(stop_reason="stop")],
            ]
        )
        context = LoopContext()
        loop = AgentLoop()

        events = []
        async for event in loop.run([Message.user("go")], context, make_config(stream), None):
            events.append(event)

        assert len(stream.requests) == 1
        end = events[-1]
        assert isinstance(end, AgentEndEvent)
        assert end.aborted is False
        assert end.error is not None and "I can't help with that." in end.error

    @pytest.mark.asyncio
    async def test_refusal_pairs_dangling_calls_without_executing(self) -> None:
        """A stream can be cut by a filter mid-tool-call; the composed call must
        be paired (the wire stays legal) and must not execute."""
        executed: list[str] = []
        stream = ScriptedStream(
            [
                [
                    tool_call_delta(0, id="c1", name="echo", args='{"text":"a"}'),
                    StreamEndEvent(stop_reason="refusal", error="model refused [marker]"),
                ]
            ]
        )
        context = LoopContext(tools=[echo_tool(executed)])
        loop = AgentLoop()

        events = []
        async for event in loop.run([Message.user("go")], context, make_config(stream), None):
            events.append(event)

        assert executed == []
        tool_messages = [m for m in context.messages if isinstance(m, Message) and m.role == "tool"]
        assert [m.tool_call_id for m in tool_messages] == ["c1"]
        assert all(m.is_error for m in tool_messages)
        # The REFUSAL arm shares this branch with the abort arm and must NOT be
        # marked as an interruption: nothing was stopped, the provider declined
        # — a `{skipped, aborted}` marker here would relabel a genuine failure
        # as an interruption on every frontend AND drop it from the ledger's
        # execution-fault rate. So the refusal pair carries no `__fault` key.
        payloads = [(m.provider_payload or {}).get("details") or {} for m in tool_messages]
        assert all("__fault" not in p for p in payloads), payloads

    @pytest.mark.asyncio
    async def test_refusal_message_survives_onto_the_assistant_message(self) -> None:
        """The agent_end dies with the run; a resumed session replays the
        transcript's messages, so the refusal text must be stored on the
        assistant message it explains (under ``provider_payload``, the
        established home for harness bookkeeping that wire clients never
        replay)."""
        stream = ScriptedStream(
            [[StreamEndEvent(stop_reason="refusal", error="model refused: no. [m]")]]
        )
        context = LoopContext()
        loop = AgentLoop()
        async for _ in loop.run([Message.user("go")], context, make_config(stream), None):
            pass

        assistant = next(
            m for m in context.messages if isinstance(m, Message) and m.role == "assistant"
        )
        assert assistant.stop_reason == "refusal"
        assert (assistant.provider_payload or {}).get("refusal") == "model refused: no. [m]"

    @pytest.mark.asyncio
    async def test_a_bare_refusal_end_still_says_something(self) -> None:
        """A wire client that emits ``refusal`` with no message must not
        reintroduce the silent failure this stop_reason exists to fix."""
        stream = ScriptedStream([[StreamEndEvent(stop_reason="refusal")]])
        context = LoopContext()
        loop = AgentLoop()

        events = []
        async for event in loop.run([Message.user("go")], context, make_config(stream), None):
            events.append(event)

        end = events[-1]
        assert isinstance(end, AgentEndEvent)
        assert end.error is not None and "refused" in end.error


# ---------------------------------------------------------------------------
# Empty truncation: the silent-turn failure (session f3c058d1)
# ---------------------------------------------------------------------------


def _laddered_model() -> ModelSpec:
    return ModelSpec(
        provider="test",
        model_id="m",
        reasoning_efforts=("low", "medium", "high"),
        reasoning_effort="high",
    )


def test_lower_effort_declines_to_retreat_from_the_auto_sentinel():
    """The Radient router's ``auto`` sits at index 0 of its ladder, so the
    reader-safe retreat has nothing below it and returns ``None`` — the turn
    ends with the loop's own notice rather than dropping to a real rung.

    This is the DELIBERATE half of the unrankable-member audit (the ``auto``
    sentinel is not in ``EFFORT_ORDER``): ``auto`` delegates the level to the
    server, so inventing a rung below it would put a depth on the wire the user
    never chose while the band still read ``auto``. Pinned on the DERIVED spec,
    so it states the ladder production builds, and paired with the real-rung
    retreat so a later edit that reorders the ladder fails here rather than
    silently switching the behaviour.
    """
    from local_operator.harness.loop import _lower_effort
    from local_operator.model.configure import build_model_spec

    router = build_model_spec("radient", "auto")
    assert router.reasoning_efforts == (
        "auto",
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    assert router.reasoning_efforts[0] == "auto"
    assert _lower_effort(router) is None, "no rung below the sentinel: decline"

    # Control: from a REAL rung on the same ladder the retreat still works, so
    # the ``None`` above is the sentinel's placement and not a broken helper.
    on_high = router.model_copy(update={"reasoning_effort": "high"})
    assert _lower_effort(on_high) == "medium"


def test_lower_effort_steps_onto_real_rungs_only():
    """Walking the Radient router ladder from a REAL rung must land on the
    nearest real rung below, never on the ``auto`` sentinel at index 0.

    The predicate is ``is_effort_sentinel``: ``auto`` names no depth, so a
    retreat that reads ``ladder[index - 1]`` picks the delegation while the
    band still reads a rung — a level on the wire the user never chose. A
    DIRECT-model ladder test holds vacuously here (no sentinel), so this is
    pinned on the router ladder production builds.
    """
    from local_operator.harness.loop import _lower_effort
    from local_operator.model.configure import build_model_spec

    router = build_model_spec("radient", "auto")
    assert router.reasoning_efforts == (
        "auto",
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )

    def at(level: str):
        return router.model_copy(update={"reasoning_effort": level})

    assert _lower_effort(at("max")) == "xhigh"
    assert _lower_effort(at("xhigh")) == "high"
    assert _lower_effort(at("high")) == "medium"
    assert _lower_effort(at("medium")) == "low"
    assert _lower_effort(at("low")) == "minimal"
    assert _lower_effort(at("minimal")) == "none"
    # The regression: ``none`` is the cheapest real rung, so below it is nothing
    # — NOT the ``auto`` sentinel that merely sits at index 0.
    assert _lower_effort(at("none")) is None
    assert _lower_effort(at("auto")) is None


@pytest.mark.asyncio
async def test_empty_length_truncation_retries_at_lower_effort():
    """A length stop with NO text and NO calls is a silent turn: the loop
    retries one rung lower instead of ending with nothing on screen."""
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="length")],  # spent the budget thinking
            [StreamTextDelta(delta="here is the answer"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    loop = AgentLoop()
    events = []
    async for event in loop.run(
        [Message.user("go")], context, make_config(stream, model=_laddered_model()), None
    ):
        events.append(event)

    assert len(stream.requests) == 2
    assert stream.requests[0].model.reasoning_effort == "high"
    assert stream.requests[1].model.reasoning_effort == "medium"
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any("retrying once at effort medium" in n.text for n in notices)
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and not end.aborted
    # The empty assistant message must not survive into the context: it is an
    # illegal wire block and teaches the retry to say nothing.
    assert all(
        not (m.role == "assistant" and not m.text and not m.tool_calls)
        for m in context.messages
        if isinstance(m, Message)
    )


@pytest.mark.asyncio
async def test_the_empty_truncation_retreat_is_bounded_and_leaves_the_session_effort_alone():
    """A step-down is a RETRY, not a rewrite of the level the user chose.

    The reported symptom was "I set Max and it went back to High". The retreat
    exists for a good reason -- a turn that spends its whole output budget
    thinking and returns nothing should retry cheaper rather than be lost -- but
    its ceiling must not outlive the call it paid for, and it must never mutate
    the HOST's spec. (``config.model`` is the run's own snapshot; a host that
    resolves per call, which is every real one, hands back its own spec, so the
    snapshot is never the session.)

    The stream below stages the three calls that separate the two claims: an
    empty truncation at ``high``, the cheaper retry at ``medium``, then a tool
    batch and a second model call in the SAME run. That third call is the
    regression: with the ceiling left set it ran at ``medium`` -- silently, for
    the rest of the turn -- and with the host spec mutated it would have run at
    ``medium`` forever.
    """
    host_model = _laddered_model()  # effort ``high``
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="length")],
            [
                tool_call_delta(0, id="c1", name="echo", args='{"text":"x"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    executed: list[str] = []
    context = LoopContext(tools=[echo_tool(executed)])
    config = make_config(stream, model=host_model, get_model=lambda: host_model)

    events = [e async for e in AgentLoop().run([Message.user("go")], context, config, None)]

    assert [r.model.reasoning_effort for r in stream.requests] == ["high", "medium", "high"]
    assert executed == ["echo"]
    assert (
        host_model.reasoning_effort == "high"
    ), "the retreat must not rewrite the session's configured effort"
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any(
        "retrying once at effort medium (your reasoning effort is unchanged)" in n.text
        for n in notices
    )


@pytest.mark.asyncio
async def test_a_whitespace_only_length_stop_takes_the_silent_path_too():
    """Review R2-n4, the behaviour half: whitespace is nothing, so a turn that
    emitted only whitespace GETS the silent treatment — the same lower-rung retry
    an empty turn gets.

    This is the consequence of stripping on both sides, and it is stated rather
    than discovered: ``not assistant.text`` read "   " as a spoken answer, so the
    turn neither retried nor announced itself, and the reader was left holding an
    answer the fold called "no answer". The retry exists precisely for a turn
    with nothing visible on screen.
    """
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="   "),
                StreamEndEvent(stop_reason="length"),
            ],  # nothing a reader can see, then the limit
            [StreamTextDelta(delta="here is the answer"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    loop = AgentLoop()
    events = []
    async for event in loop.run(
        [Message.user("go")], context, make_config(stream, model=_laddered_model()), None
    ):
        events.append(event)

    assert len(stream.requests) == 2
    assert stream.requests[1].model.reasoning_effort == "medium"
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any("retrying once at effort medium" in n.text for n in notices)
    # And the whitespace turn does not ride into the retry's history, for the
    # same reason the empty one does not.
    assert all(
        not (m.role == "assistant" and not m.text.strip() and not m.tool_calls)
        for m in context.messages
        if isinstance(m, Message)
    )


@pytest.mark.asyncio
async def test_empty_length_truncation_ends_with_a_notice_when_no_lower_rung():
    """Retries are bounded; when they are spent the turn ends, but the user
    sees WHY instead of minutes of thinking followed by silence."""
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="length")],
            [StreamEndEvent(stop_reason="length")],
            [StreamEndEvent(stop_reason="length")],
        ]
    )
    context = LoopContext()
    loop = AgentLoop()
    events = []
    async for event in loop.run(
        [Message.user("go")], context, make_config(stream, model=_laddered_model()), None
    ):
        events.append(event)

    # initial + two lower-rung retries; the third empty truncation ends it.
    assert len(stream.requests) == 3
    efforts = [r.model.reasoning_effort for r in stream.requests]
    assert efforts == ["high", "medium", "low"]
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any("no visible output" in n.text for n in notices)
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    # THE LADDERED HALF OF THE SAME MISREAD CLASS (review m1). This end used to
    # be bare, and a bare end reads as a COMPLETED ANSWER on every surface -- the
    # exact shape that let a cut-off child reach its parent saying it had
    # finished. Branding it costs no extra request (the retries were already
    # spent); it only stops the end from lying. The `auto` half (no rung at all,
    # after the one re-ask) is pinned by
    # ``test_a_second_silent_length_turn_ends_the_run_NAMED``.
    assert end.aborted is True
    assert end.cut_off_cause == "output-limit", end.cut_off_cause


@pytest.mark.asyncio
async def test_a_silent_length_turn_with_no_rung_self_completes_once():
    """THE FIX. A ``length`` cut-off with NOTHING produced, on a model with no
    cheaper effort rung to retreat to, is re-asked instead of ending empty.

    The router's ``auto`` sentinel is the fleet's shape (141 of the 281 measured
    ``length`` stops): ``_lower_effort`` declines because the level is delegated
    to the server, so the old loop yielded a notice and ended -- with nothing on
    the wire, and every surface reading the end as a finished run. A delegated
    CHILD is where that cost the most: its deliverable is the point, and the
    parent paid to resume it.

    Pinned on the DERIVED spec, not a hand-built one, so this states the ladder
    and cap production builds.
    """
    from local_operator.model.configure import build_model_spec

    router = build_model_spec("radient", "auto")
    assert router.max_output_tokens == 0, "a no-data route must not assert a cap"
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="length")],  # nothing produced
            [StreamTextDelta(delta="carrying on"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    events = [
        e
        async for e in AgentLoop().run(
            [Message.user("go")], context, make_config(stream, model=router), None
        )
    ]

    # The re-ask is exactly ONE extra model call, and the run then finishes.
    assert len(stream.requests) == 2
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any("re-asking it to continue the work" in n.text for n in notices), [
        n.text for n in notices
    ]
    # The recovery prompt is PERSISTED, so a resumed session can see why the
    # conversation continued -- and it is harness chrome, so no surface paints it.
    assert any(
        m.role == "user" and m.text == LENGTH_STOP_RECOVERY_PROMPT
        for m in context.messages
        if isinstance(m, Message)
    )
    # The empty assistant turn must not ride into the re-ask's wire history -- an
    # assistant message with no content blocks is illegal on the Anthropic wire,
    # and replaying "I said nothing" teaches the re-ask to say nothing.
    assert all(
        not (m.role == "assistant" and not m.text and not m.tool_calls)
        for m in context.messages
        if isinstance(m, Message)
    )
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert not end.aborted and end.cut_off_cause == ""


@pytest.mark.asyncio
async def test_a_second_silent_length_turn_ends_the_run_NAMED():
    """The budget is spent by a second silent ``length`` turn, and the end must
    say so: a bare end reads as a COMPLETED ANSWER on every surface.

    This is the half that reaches a parent. The child settles either way; the
    difference is whether the end event carries the involuntariness and the
    cause (``Session._classify_cut_off`` turns the pair into an error outcome
    naming ``output-limit``), so the parent reads "cut off" rather than
    "finished".
    """
    from local_operator.model.configure import build_model_spec

    router = build_model_spec("radient", "auto")
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="length")],
            [StreamEndEvent(stop_reason="length")],
        ]
    )
    context = LoopContext()
    events = [
        e
        async for e in AgentLoop().run(
            [Message.user("go")], context, make_config(stream, model=router), None
        )
    ]

    # initial + the one re-ask; the second silent length ends the run.
    assert len(stream.requests) == 2
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True
    assert end.cut_off_cause == "output-limit", end.cut_off_cause
    # The loop stamps the TOKEN and the involuntariness; the rendered sentence is
    # the classifier's -- the one-writer-per-fact split every other arm uses.
    assert end.cut_off == ""


@pytest.mark.asyncio
async def test_a_silent_length_turn_with_a_lower_rung_still_takes_the_retreat():
    """NEGATIVE CONTROL for the new arm: a laddered model is offered no re-ask.

    It has a genuinely cheaper setting to retreat to, where the budget goes to
    output instead of thought, and that retreat is the better move -- so the new
    recovery must not spend its call on the wrong shape. The step down is the
    existing behaviour, pinned here beside the new arm so a later edit that
    widened the condition fails on the arm it moved.
    """
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="length")],
            [StreamTextDelta(delta="answered"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    events = [
        e
        async for e in AgentLoop().run(
            [Message.user("go")], context, make_config(stream, model=_laddered_model()), None
        )
    ]

    assert len(stream.requests) == 2
    assert [r.model.reasoning_effort for r in stream.requests] == ["high", "medium"]
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any("retrying once at effort medium" in n.text for n in notices)
    assert not any("re-asking it to continue the work" in n.text for n in notices)
    # And the re-ask prompt for the no-rung arm is not what was appended.
    assert not any(
        m.role == "user" and m.text == LENGTH_STOP_RECOVERY_PROMPT
        for m in context.messages
        if isinstance(m, Message)
    )
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and not end.aborted
    # NEGATIVE CONTROL for m1's widening: a laddered run that RECOVERS through
    # its retreat is NOT branded. The flag is reset per model call, so a run
    # that answers after a cut-off must not be reported to its parent as cut.
    assert end.cut_off_cause == "", end.cut_off_cause


@pytest.mark.asyncio
async def test_a_clean_stop_is_unaffected_by_the_length_recovery():
    """NEGATIVE CONTROL: the ordinary end keeps its bare shape.

    A fix that stamped a cause on every end would pass "a cause is present" while
    making every completion read as a cut-off. The flag is per MODEL CALL, so a
    run that recovers through the re-ask and then answers is not branded with the
    earlier call's cut-off either -- which is what the first test above measures.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]])
    events = [
        e
        async for e in AgentLoop().run(
            [Message.user("go")], LoopContext(), make_config(stream), None
        )
    ]
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert not end.aborted and end.cut_off_cause == ""


def test_the_output_limit_cause_is_a_named_involuntary_token():
    """The vocabulary half, beside the loop's own arm: a token missing from
    ``CUT_OFF_CAUSES`` -- or one in the deliberate half -- would leave the new
    end invisible on the surfaces this change exists to fix."""
    from local_operator.incidents import (
        CUT_OFF_CAUSES,
        DELIBERATE_CUT_OFF_CAUSES,
        is_cut_off_cause,
        is_deliberate_cause,
        render_cut_off_reason,
    )

    assert OUTPUT_LIMIT_CAUSE == "output-limit"
    assert OUTPUT_LIMIT_CAUSE in CUT_OFF_CAUSES
    assert OUTPUT_LIMIT_CAUSE not in DELIBERATE_CUT_OFF_CAUSES
    assert is_cut_off_cause(OUTPUT_LIMIT_CAUSE)
    assert not is_deliberate_cause(OUTPUT_LIMIT_CAUSE)
    assert render_cut_off_reason(OUTPUT_LIMIT_CAUSE)


def test_the_length_recovery_prompt_is_harness_chrome():
    """Persisted harness chrome must be registered, or the phone and a resumed
    session paint the harness's words as the operator's own."""
    assert LENGTH_STOP_RECOVERY_PROMPT in harness_chrome_prompts()
    assert is_harness_chrome(LENGTH_STOP_RECOVERY_PROMPT)
    assert not is_harness_chrome("please fix the failing length test")


@pytest.mark.asyncio
async def test_text_only_length_truncation_is_announced_but_not_retried():
    """A truncation that DID produce visible text is an ordinary truncation:
    the turn ends, no effort step, no retry -- and it is ANNOUNCED.

    The announcement is the half this test used to assert the absence of, and
    that absence was the defect (agent review round 1, B1): the prose that
    arrived reads as a complete short reply, so a cut answer was
    indistinguishable from a finished one in the transcript and on the phone.
    """
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="partial"), StreamEndEvent(stop_reason="length")],
            [StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    loop = AgentLoop()
    events = []
    async for event in loop.run(
        [Message.user("go")], context, make_config(stream, model=_laddered_model()), None
    ):
        events.append(event)

    assert len(stream.requests) == 1
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert len(notices) == 1
    assert "output limit" in notices[0].text
    assert notices[0].kind == "warning"
    # The copy is pinned here because it is the one row of the family the user
    # can be left holding with no other move: for an INTERACTIVE session a text
    # truncation is not auto-continued (a delegated child continues it once --
    # see the tests below), and its sibling rows all name one, so this one must
    # name a remedy too (design round 1, D4). It also uses the family's em dash,
    # not the `--` it shipped with on the first pass (D2).
    assert notices[0].text == (
        "the model hit the output limit — this answer is cut off, and the rest "
        "was never sent — ask again to continue, or narrow the request"
    )
    # The partial answer is still delivered as the turn's text -- the notice is
    # added beside it, not instead of it.
    assert "partial" in "".join(
        getattr(m, "text", "") or "" for m in context.messages if isinstance(m, Message)
    )
    # NEGATIVE CONTROL for the child continuation: with the flag off (the
    # default, every interactive session) the prose truncation keeps its bare
    # end -- only the notice changed, not the ending.
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert not end.aborted and end.cut_off_cause == ""


@pytest.mark.asyncio
async def test_a_child_continues_a_prose_truncation_once():
    """A cut ANSWER is continued IN PLACE for a delegated child.

    The prose arm deliberately does not auto-continue an interactive session:
    the human can ask for the rest. A child has no such reader -- its parent can
    continue it only by paying for a resume -- and its deliverable is often that
    very message (a verdict, a report, a handoff). One continuation spends one
    request to finish it; the notice says so, and the end is NOT branded because
    the run completed its answer.
    """
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="first half"), StreamEndEvent(stop_reason="length")],
            [StreamTextDelta(delta=" second half"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    events = [
        e
        async for e in AgentLoop().run(
            [Message.user("go")],
            context,
            make_config(stream, continue_truncated_answer=True),
            None,
        )
    ]

    assert len(stream.requests) == 2, "the continuation is one extra request"
    assert any(
        m.role == "user" and m.text == CONTINUE_TRUNCATED_ANSWER_PROMPT
        for m in context.messages
        if isinstance(m, Message)
    ), "the continuation must be persisted as harness chrome"
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any("continuing the answer where it stopped" in n.text for n in notices)
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert (
        not end.aborted and end.cut_off_cause == ""
    ), "a run that finished its answer through the continuation is not cut off"


@pytest.mark.asyncio
async def test_a_second_prose_truncation_ends_the_run_NAMED():
    """The prose continuation budget is ONE; a second cut ends the run as a
    NAMED ``output-limit`` cut-off.

    A bare end reads as a completed answer on every surface -- the exact misread
    the silent arm's brand removes, and just as wrong for a truncated report.
    """
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="first half"), StreamEndEvent(stop_reason="length")],
            [StreamTextDelta(delta="second half"), StreamEndEvent(stop_reason="length")],
        ]
    )
    context = LoopContext()
    events = [
        e
        async for e in AgentLoop().run(
            [Message.user("go")],
            context,
            make_config(stream, continue_truncated_answer=True),
            None,
        )
    ]

    assert len(stream.requests) == 2, "initial + exactly one continuation"
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True
    assert end.cut_off_cause == "output-limit", end.cut_off_cause


@pytest.mark.asyncio
async def test_a_whitespace_only_length_stop_is_silent_to_both_surfaces():
    """Review R2-n4: the live notice and the folded receipt must agree that a
    whitespace-only answer is NO answer.

    The loop tested ``not assistant.text`` while ``assistant_stop_notice``
    strips, so a ``length`` stop whose whole answer was ``"   "`` had the live
    row claim an answer was cut off over a fold that said no answer existed --
    two voices for one event, which is the failure this family exists to
    prevent. Both sides strip now.

    The model here has NO ladder, so the no-rung re-ask (see
    ``MAX_LENGTH_SILENT_RECOVERIES``) is the arm that owns this turn: whitespace
    is nothing, so the whitespace turn is exactly the silence a re-ask exists
    for. The run is given a second turn so the re-ask is a STEP in a run rather
    than the run's end, and the fold assertion below is still what the test is
    for.
    """
    stream = ScriptedStream(
        [
            # Whitespace, then the limit: no visible answer at all, and no rung
            # below this model -- so the loop re-asks it once.
            [StreamTextDelta(delta="   "), StreamEndEvent(stop_reason="length")],
            [StreamTextDelta(delta="answered"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    loop = AgentLoop()
    model = ModelSpec(provider="test", model_id="m")  # no ladder: no rung below
    events = []
    async for event in loop.run(
        [Message.user("go")], context, make_config(stream, model=model), None
    ):
        events.append(event)

    assert len(stream.requests) == 2
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    # The live notice names the limit the run is recovering from; the SILENT arm
    # decides WHICH notice, so "answer" must not appear in it (nothing was said).
    assert any("re-asking it to continue the work" in n.text for n in notices), [
        n.text for n in notices
    ]
    assert all("answer" not in n.text for n in notices)

    # And the fold reads the same turn the same way -- if this ever diverges,
    # the live row and the replayed row disagree about one event.
    assert assistant_stop_notice(
        text="   ", has_tool_calls=False, stop_reason="length", provider_payload=None
    ) == ("no answer: the model spent its whole output budget", "warning")


@pytest.mark.asyncio
async def test_empty_length_retry_clamps_the_resolved_model_too():
    """Review F1: the production session supplies ``get_model`` (its resolver
    ignores the loop's ``config.model`` mutation), so the retreat must clamp
    the RESOLVED spec or the retry goes back out at the same silent rung."""
    host_model = _laddered_model()  # always returns "high"
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="length")],
            [StreamTextDelta(delta="answered"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    loop = AgentLoop()
    config = make_config(stream, model=host_model, get_model=lambda: host_model)
    events = [e async for e in loop.run([Message.user("go")], context, config, None)]

    assert len(stream.requests) == 2
    assert stream.requests[0].model.reasoning_effort == "high"
    assert stream.requests[1].model.reasoning_effort == "medium"
    assert isinstance(events[-1], AgentEndEvent)


@pytest.mark.asyncio
async def test_a_hard_cancel_keeps_the_text_that_already_streamed() -> None:
    """A cancelled turn must still carry the partial answer it received.

    The assistant message is assembled once when the turn ends, because
    rebuilding it on every delta was quadratic in response length. A hard
    cancel never reaches that assembly, so it assembles in the
    ``CancelledError`` handler instead — without which a consumer still holding
    the message from ``MessageStartEvent`` would find it empty where it
    previously held every delta up to the cut.

    Asserted through the real ``_model_turn`` rather than by calling the
    handler, because the point is that the cancellation path reaches it.
    """
    started: dict[str, Message] = {}

    async def parked_stream(request: ChatRequest, signal: AbortSignal | None):
        yield StreamTextDelta(delta="partial ")
        yield StreamTextDelta(delta="answer")
        await asyncio.sleep(60)  # park mid-stream; the cancel lands here
        yield StreamEndEvent(stop_reason="stop")

    loop = AgentLoop()
    context = LoopContext(tools=[])
    config = make_config(parked_stream)

    async def drive() -> None:
        async for event in loop._model_turn(context, config, None):
            # Narrow to Message: the field is the AgentMessage union, and only
            # a real assistant Message carries the text this asserts on.
            if isinstance(event, MessageStartEvent) and isinstance(event.message, Message):
                started["message"] = event.message

    task = asyncio.create_task(drive())
    # Let both deltas land before cutting, so there is text to lose.
    for _ in range(100):
        await asyncio.sleep(0.01)
        if started.get("message") is not None:
            break
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert (
        started["message"].text == "partial answer"
    ), "a hard cancel dropped the text that had already streamed"


# ---------------------------------------------------------------------------
# A pending fork rides the interrupt poll, but is NOT a steer
# ---------------------------------------------------------------------------
#
# The asymmetry pinned here is the subtlest correctness point in `/fork`, and
# both halves of it fail silently:
#
# - Too weak, and a fork requested during a ten-minute `wait` waits out the
#   whole tool before the branch is taken.
# - Too strong, and the fork SKIPS the parent's remaining tool calls — the
#   parent's own turn is damaged by a command that was supposed to leave it
#   completely alone.


@pytest.mark.asyncio
async def test_a_pending_fork_interrupts_an_interruptible_tool():
    """A fork reaches its boundary promptly instead of waiting out the tool.

    Same mechanism steering uses (the tool is re-runnable by construction,
    which is what ``interruptible=True`` means), reached through the fork
    predicate alone — no steering message is queued anywhere in this test.
    """
    tool_started = asyncio.Event()
    outcome: dict[str, str] = {}

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="block", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(
        tools=[_blocking_tool("block", tool_started, interruptible=True, outcome=outcome)]
    )
    config = make_config(
        stream,
        interrupt_mode="immediate",
        has_pending_fork=lambda: True,
    )

    messages = await AgentLoop().run_to_end([Message.user("go")], context, config, None)

    assert outcome == {"block": "cancelled"}
    results = [m for m in messages if isinstance(m, Message) and m.role == "tool"]
    assert results[0].is_error


@pytest.mark.asyncio
async def test_a_pending_fork_does_not_skip_the_rest_of_the_batch():
    """T7. THE test. A fork must not damage the parent's turn.

    The control is ``test_steering_interrupts_between_exclusive_calls``, which
    is this exact shape with a steering message instead of a fork and asserts
    the opposite: there, ``b`` never runs and gets a SKIPPED result. Here every
    planned call must still execute and produce a real result, because a fork
    has not redirected the work — it is a copy of the conversation, taken to the
    side, and the parent was told to carry on.
    """
    executed: list[str] = []
    tool_a = echo_tool(executed, name="a", concurrency="exclusive")
    tool_b = echo_tool(executed, name="b", concurrency="exclusive")

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="a", args="{}"),
                tool_call_delta(1, id="c2", name="b", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="ok"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[tool_a, tool_b])
    config = make_config(
        stream,
        interrupt_mode="immediate",
        # Pending for the WHOLE run, which is the hostile case: every batch-slot
        # check sees it and none of them may skip anything.
        has_pending_fork=lambda: True,
    )

    messages = await AgentLoop().run_to_end([Message.user("go")], context, config, None)

    assert executed == ["a", "b"], "a pending fork skipped the parent's remaining tool calls"
    results = [m for m in messages if isinstance(m, Message) and m.role == "tool"]
    assert len(results) == 2
    assert not any(result.is_error for result in results)
    assert not any("skipped" in result.text.lower() for result in results)


@pytest.mark.asyncio
async def test_a_pending_fork_injects_nothing_into_the_parents_context():
    """T8. A fork is not a message.

    A steer becomes a user turn the parent's model is given; a fork must leave
    the conversation byte-identical to a run that never forked at all. Asserted
    against a CONTROL run rather than against a hand-written expectation, so the
    test cannot drift from what the loop actually produces.
    """

    def build() -> tuple[ScriptedStream, LoopContext, list[str]]:
        executed: list[str] = []
        stream = ScriptedStream(
            [
                [
                    tool_call_delta(0, id="c1", name="echo", args="{}"),
                    StreamEndEvent(stop_reason="toolUse"),
                ],
                [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
            ]
        )
        return stream, LoopContext(tools=[echo_tool(executed)]), executed

    control_stream, control_context, _ = build()
    await AgentLoop().run_to_end(
        [Message.user("go")],
        control_context,
        make_config(control_stream, interrupt_mode="immediate"),
        None,
    )

    fork_stream, fork_context, _ = build()
    await AgentLoop().run_to_end(
        [Message.user("go")],
        fork_context,
        make_config(fork_stream, interrupt_mode="immediate", has_pending_fork=lambda: True),
        None,
    )

    def texts(context: LoopContext) -> list[tuple[str, str]]:
        return [(m.role, m.text) for m in context.messages if isinstance(m, Message)]

    assert texts(fork_context) == texts(control_context)


@pytest.mark.asyncio
async def test_a_raising_fork_predicate_never_breaks_the_turn():
    """A host callback that raises costs an interrupt, never the run.

    Same posture the steering peek has: the fork is a convenience on top of a
    turn the user is waiting for, and a bug in the host's predicate must not be
    able to take that turn down.
    """
    executed: list[str] = []

    def boom() -> bool:
        raise RuntimeError("host bug")

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="echo", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[echo_tool(executed)])
    config = make_config(stream, interrupt_mode="immediate", has_pending_fork=boom)

    messages = await AgentLoop().run_to_end([Message.user("go")], context, config, None)

    assert executed == ["echo"]
    assert any(isinstance(m, Message) and m.text == "done" for m in messages)


# ---------------------------------------------------------------------------
# Mid-stream connectivity loss: the laptop closed at home, opened at work
# ---------------------------------------------------------------------------


class FailingStream:
    """Fake stream_fn whose Nth call dies PART WAY THROUGH the answer.

    The failure is raised after the deltas have already been yielded, which is
    the only shape that matters here: with nothing forwarded the provider layer
    retries in place and the loop never sees a failure at all.
    """

    def __init__(
        self, failures: list[BaseException | None], *, partial: str = "The answer is "
    ) -> None:
        self.failures = failures
        self.partial = partial
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest, signal: AbortSignal | None):
        index = len(self.requests)
        self.requests.append(request)
        failure = self.failures[index] if index < len(self.failures) else None

        async def gen():
            if failure is not None:
                yield StreamTextDelta(delta=self.partial)
                raise failure
            yield StreamTextDelta(delta="42.")
            yield StreamEndEvent(stop_reason="stop")

        return gen()

    def history(self, index: int) -> list[str]:
        """``role:text`` of the messages the Nth request carried."""
        return [f"{m.role}:{m.text}" for m in self.requests[index].messages]


#: The exceptions a REAL severed socket raises mid-answer, captured from a live
#: provider whose TCP connection was killed with SO_LINGER{1,0} half way through
#: an SSE body. This tuple is the fixture population these tests must exercise,
#: and writing it as exception OBJECTS rather than as message strings is the
#: point: an earlier round of these tests built every fixture from a hand-typed
#: ``ConnectError`` string and then asserted its own premise
#: (``assert error.connectivity_loss``), so the suite stayed green while the
#: shipped binary did not continue a single real mid-stream cut. A fixture that
#: cannot fail cannot catch a classifier that never matches.
#:
#: An EMPTY message is deliberately first: ``httpx.ReadError('')`` is the single
#: most common shape of a mid-body RST, and it is precisely the one a
#: text-matching classifier cannot see.
_REAL_MID_STREAM_EXCEPTIONS: tuple[Exception, ...] = (
    httpx.ReadError(""),
    httpx.ReadError("[Errno 54] Connection reset by peer"),
    httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
    # What a SILENT drop (lid closed, no RST) produces: the stall watchdog in
    # clients.py constructs exactly this after STREAM_READ_TIMEOUT_S.
    httpx.ReadTimeout("stream stalled: no data for 180s"),
    httpx.WriteError("[Errno 32] Broken pipe"),
)


def _offline(exc: Exception | None = None) -> ProviderError:
    """A mid-stream cut as the DRIVER hands it to the loop.

    Built by pushing a real ``httpx`` exception through the same two functions
    the live path uses — ``wrap_transport_error`` then the driver's
    ``forwarded_any`` marking — instead of asserting a hand-written string is
    classified the way the test wants. Nothing here asserts the premise: if the
    classifier stops recognising a severed socket, the fixture stops carrying
    the flag and the behavioural tests below fail, which is how it should have
    been able to catch Q1.

    Defaults to the empty-message ``ReadError`` observed against a real killed
    connection, so the DEFAULT fixture is the hardest case rather than the
    easiest.
    """
    error = wrap_transport_error(exc if exc is not None else httpx.ReadError(""))
    _mark_mid_stream_connectivity(error)
    return error


def _offline_preconnect() -> ProviderError:
    """A PRE-connection connectivity loss (DNS/route), for the arm that owns it.

    Kept distinct from :func:`_offline` because the two are classified by
    different predicates for different reasons — see
    ``is_mid_stream_connectivity_loss``.
    """
    return wrap_transport_error(
        httpx.ConnectError("[Errno 8] nodename nor servname provided, or not known")
    )


@pytest.mark.parametrize("exc", _REAL_MID_STREAM_EXCEPTIONS, ids=lambda e: type(e).__name__)
def test_every_real_mid_stream_exception_is_continuable(exc: Exception) -> None:
    """THE Q1 REGRESSION GUARD, at the classifier boundary.

    Each of these is an exception a real severed socket raises, and every one of
    them classified ``False`` before this fix — so the loop's continuation
    branch, which is reachable ONLY after deltas were forwarded, had a live
    population of exactly the failures it could not recognise.

    Asserted on objects httpx itself constructs, so this cannot be satisfied by
    a marker string that merely looks like one.
    """
    wrapped = wrap_transport_error(exc)
    # Before the driver marks it, a mid-stream shape is an ORDINARY transient:
    # seen pre-connect it must keep its fast retry and its fallback walk.
    assert not wrapped.connectivity_loss
    _mark_mid_stream_connectivity(wrapped)
    assert wrapped.connectivity_loss, f"{type(exc).__name__} must be continuable mid-stream"


def test_a_provider_that_answered_cannot_claim_the_machine_is_offline() -> None:
    """R6: an in-band error chunk has no status, so its TEXT alone used to be
    enough to route a provider's own upstream trouble down the continue path.

    Provenance is what separates them: only ``wrap_transport_error`` — our own
    client observing a socket die — sets ``transport``.
    """
    spoof = ProviderError(
        None,
        "upstream_error: upstream: network is unreachable at edge",
        retryable=True,
    )
    assert not spoof.transport
    _mark_mid_stream_connectivity(spoof)
    assert not spoof.connectivity_loss
    # THE CASE THAT ACTUALLY NEEDS THE PROVENANCE GATE. The spoof above is
    # already rejected by the NAME-position match — its message does not begin
    # with a mid-stream class name — so it holds whether or not `transport` is
    # checked, and on its own it left the gate untested. This one clears the
    # name match exactly: a provider narrating its own upstream trouble in a
    # word-for-word imitation of what our client writes for a severed socket.
    # Only provenance separates them, so deleting the `transport` gate flips
    # this assertion and nothing else does.
    impersonation = ProviderError(
        None,
        "ReadError: upstream link to model host reset",
        retryable=True,
    )
    assert not impersonation.transport
    _mark_mid_stream_connectivity(impersonation)
    assert not impersonation.connectivity_loss
    # And a provider that answered with a STATUS is never continuable either.
    for status in (500, 503, 429, 401, 400):
        answered = ProviderError(status, "boom", retryable=True)
        _mark_mid_stream_connectivity(answered)
        assert not answered.connectivity_loss


@pytest.mark.asyncio
async def test_connectivity_loss_after_deltas_continues_the_turn() -> None:
    """THE REPORTED BUG: the network changed mid-answer and killed the session.

    The provider layer cannot retry this — the deltas are already on the user's
    screen — so before this fix the run ended with `stop_reason="error"`. Now
    the partial answer is committed as history and the turn continues, so the
    user sees ONE uninterrupted answer.
    """
    stream = FailingStream([_offline(), None])
    config = make_config(stream)

    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)

    # The run did NOT end in an error: that is the whole fix.
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert len(ends) == 1
    assert ends[0].error is None
    assert ends[0].aborted is False

    # The user sees the partial answer and its continuation, each exactly once.
    on_screen = "".join(e.delta for e in events if e.type == "message_update")
    assert on_screen == "The answer is 42."

    # A visible notice explains the seam rather than the text silently jumping.
    # Its wording names what the loop KNOWS (the stream stopped mid-answer and
    # the turn is being resumed) rather than a cause: this one branch also serves
    # an aggregator whose upstream host died, where the machine's network is
    # fine.
    notices = [e.text for e in events if isinstance(e, NoticeEvent)]
    assert any("response stream cut mid-answer" in text for text in notices)

    # THE NO-DUPLICATION INVARIANT, asserted structurally: the retry carries the
    # partial answer as HISTORY, so the model writes the remainder instead of
    # re-streaming what was already read.
    history = stream.history(1)
    assert history[:2] == ["user:go", "assistant:The answer is "]

    # And it asks for a CONTINUATION rather than leaving the partial answer as a
    # trailing assistant turn. That shape is load-bearing, not cosmetic: a
    # trailing assistant message is a "prefill", which current Claude models
    # reject with HTTP 400 ("Prefilling assistant messages is not supported for
    # this model") — so the default model of this harness would turn a
    # recoverable blip into a hard failure. Ending on a user turn also keeps the
    # role alternation Anthropic documents.
    assert len(history) == 3
    assert history[2].startswith("user:")
    assert "cut off" in history[2]

    # The partial text keeps its trailing space, so the transcript is exactly
    # what the user read. Legal only because the assistant turn is not final.
    assert stream.requests[1].messages[-2].text == "The answer is "
    assert stream.requests[1].messages[-1].role == "user"


def _interrupted_events(
    *,
    attempted: ModelSpec | None = None,
    partial: str = "The answer is ",
    call: StreamToolCallDelta | None = None,
) -> list[StreamEvent]:
    """One failed turn for the interrupted-end family: the REAL wire shape.

    A wordless ``finish_reason 'error'`` is not an exception on this path -- it
    reaches the loop as an ordinary ``StreamEndEvent`` carrying the
    ``retryable_interruption`` marker the client set AND the fault-only
    ``attempted_selector`` the failover stamps (the effective route of the
    attempt that served the failure; the measured route emits NO
    ``StreamModelEvent``). These events are built the way the stack builds
    them, marker and selector included, so deleting either flips these tests.
    """
    events: list[StreamEvent] = []
    events.append(StreamTextDelta(delta=partial))
    if call is not None:
        events.append(call)
    events.append(
        StreamEndEvent(
            stop_reason="error",
            error="provider reported a mid-stream failure (finish_reason 'error')",
            retryable_interruption=True,
            attempted_selector=attempted,
        )
    )
    return events


@pytest.mark.asyncio
async def test_a_bare_error_end_continues_the_turn_on_the_same_route() -> None:
    """THE MEASURED DEFECT (2026-10-13): the wordless end now recovers.

    On the live OpenRouter route the stream twice ended mid-answer with a bare
    error finish -- reasoning tokens billed, no tool call, no cause. Before the
    fix the run ended there; now the turn is eligible for the loop's bounded
    continuation and is re-asked as a fresh request, PINNED to the spec that
    actually served the failure (``StreamModelEvent``) and marked
    ``same_route_retry`` so no layer may re-point it.
    """
    served = ModelSpec(provider="test", model_id="m-served")
    script = ScriptedStream(
        [
            # The turn BEFORE the fault: a complete call commits exactly once.
            [
                tool_call_delta(0, id="c1", name="echo", args='{"text":"x"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            _interrupted_events(attempted=served),
            [StreamTextDelta(delta="42."), StreamEndEvent(stop_reason="stop")],
        ]
    )
    executed: list[str] = []
    config = make_config(script)

    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], LoopContext(tools=[echo_tool(executed)]), config, None
    ):
        events.append(event)

    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert len(ends) == 1
    assert ends[0].error is None
    assert ends[0].aborted is False
    # The pre-fault call committed exactly once; the failed turn had none.
    assert executed == ["echo"]
    assert len(script.requests) == 3
    # The recovery re-ask is PINNED and marked: same_route_retry is what keeps
    # every rewriter (preflight, sticky, fallback) off it.
    assert script.requests[2].same_route_retry is True
    assert script.requests[2].model == served
    # Partial text rendered ONCE and the continuation carries it as history.
    on_screen = "".join(e.delta for e in events if e.type == "message_update")
    assert on_screen == "The answer is 42."
    notices = [e.text for e in events if isinstance(e, NoticeEvent)]
    assert any("same route" in t and "(1/3)" in t for t in notices)
    history = [f"{m.role}:{m.text}" for m in script.requests[2].messages]
    # The FULL continuation transcript, asserted (round-1 Q-2): the pre-fault
    # turn is a call-only assistant message plus its committed tool result;
    # the interrupted turn commits the partial the user saw; the re-ask prompt
    # is the trailing user message. The earlier two-entry slice checked the
    # PRE-FAULT turn and hid exactly the part under test.
    assert len(history) == 5
    assert history[0] == "user:go"
    assert history[1] == "assistant:"  # call-only turn: no prose
    assert "tool:ok:{'text': 'x'}" in history[2]
    assert history[3] == "assistant:The answer is "  # the committed partial
    assert history[4].startswith("user:")  # the continuation prompt


@pytest.mark.asyncio
async def test_a_complete_call_in_a_failed_end_stays_terminal() -> None:
    """NARROW FIRST SCOPE: a complete call in an abandoned stream is not run.

    The turn stays terminal rather than authorizing work from a response the
    provider abandoned; widening this is a contract change, not a tweak.
    """
    script = ScriptedStream(
        [
            _interrupted_events(
                attempted=MODEL,
                call=tool_call_delta(0, id="c1", name="echo", args='{"text":"x"}'),
            )
        ]
    )
    executed: list[str] = []
    config = make_config(script)
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], LoopContext(tools=[echo_tool(executed)]), config, None
    ):
        events.append(event)

    assert len(script.requests) == 1  # no re-ask
    assert executed == []  # nothing authorized from the abandoned end
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[0].error is not None
    assert "mid-stream" in ends[0].error


@pytest.mark.asyncio
async def test_an_incomplete_call_in_a_failed_end_is_dropped_and_never_executes() -> None:
    """Incomplete JSON may be dropped: the turn still recovers, call not run."""
    script = ScriptedStream(
        [
            _interrupted_events(
                attempted=MODEL,
                call=tool_call_delta(0, id="c1", name="echo", args=""),
            ),
            [StreamTextDelta(delta="42."), StreamEndEvent(stop_reason="stop")],
        ]
    )
    executed: list[str] = []
    config = make_config(script)
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], LoopContext(tools=[echo_tool(executed)]), config, None
    ):
        events.append(event)

    assert len(script.requests) == 2  # recovered
    assert executed == []
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[0].error is None


@pytest.mark.asyncio
async def test_repeated_bare_error_ends_exhaust_the_shared_budget() -> None:
    """The recovery is CAPPED by the one continuation budget (3), no fourth ask.

    The budget is shared with the connectivity family on purpose: it bounds the
    RUN's tolerance for streams dying mid-answer, not one family's.
    """
    script = ScriptedStream([_interrupted_events(attempted=MODEL)] * 4)
    config = make_config(script)
    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)

    assert len(script.requests) == 4  # 1 + the 3-budget
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[0].error is not None
    assert "continuation budget is spent" in ends[0].error


@pytest.mark.asyncio
async def test_a_spent_recovery_window_refuses_a_second_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fault-only window bounds the CHAIN: spent means terminal, not a loop."""
    import local_operator.harness.loop as loop_module

    monkeypatch.setattr(loop_module, "INTERRUPTED_RECOVERY_WINDOW_MS", 0.0)
    script = ScriptedStream([_interrupted_events(attempted=MODEL)] * 3)
    config = make_config(script)
    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)

    # One continuation still happens (the window arms AT the first fault); the
    # second fault finds it spent and the run ends there.
    assert len(script.requests) == 2
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[0].error is not None


@pytest.mark.asyncio
async def test_the_recovery_window_aborts_an_in_flight_stalled_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window cuts a STALLED recovery stream in flight, not only the next ask."""
    import time

    import local_operator.harness.loop as loop_module

    monkeypatch.setattr(loop_module, "INTERRUPTED_RECOVERY_WINDOW_MS", 200.0)
    aborted: list[bool] = []

    class StallingStream:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            self.requests.append(request)
            first = len(self.requests) == 1

            async def gen():
                if first:
                    yield StreamModelEvent(model=MODEL)
                    yield StreamTextDelta(delta="The answer is ")
                    yield StreamEndEvent(
                        stop_reason="error",
                        error="provider reported a mid-stream failure (finish_reason 'error')",
                        retryable_interruption=True,
                        attempted_selector=MODEL,
                    )
                    return
                yield StreamTextDelta(delta="more ")
                try:
                    while signal is None or not signal.aborted:
                        await asyncio.sleep(0.01)
                finally:
                    # The window's signal cancels the wrapper AROUND this
                    # generator, so the observation must survive cancellation
                    # to prove what happened: the abort really did land here.
                    if signal is not None and signal.aborted:
                        aborted.append(True)
                raise ProviderError(None, "stalled stream ended after the window aborted it")

            return gen()

    stream = StallingStream()
    config = make_config(stream)
    started = time.monotonic()
    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)
    elapsed = time.monotonic() - started

    # The stall's `while` has no other exit, so a run that returned in well
    # under the stall's 30 s can only mean the window's signal cut it in
    # flight. (The observation cannot live in the generator itself: the
    # window cancels the wrapper around it before the frame is resumed.)
    assert elapsed < 5.0
    assert len(stream.requests) == 2  # and no third request after the abort
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    # The window is not a user stop; the run still closes with an end event.
    assert ends


@pytest.mark.asyncio
async def test_normal_and_refusal_ends_keep_their_old_behavior() -> None:
    """CONTROLS: ordinary ends and refusals gain no continuation."""
    stop_script = ScriptedStream(
        [[StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]]
    )
    config = make_config(stop_script)
    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)
    assert len(stop_script.requests) == 1
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[0].error is None

    refusal_script = ScriptedStream(
        [[StreamTextDelta(delta="no"), StreamEndEvent(stop_reason="refusal", error="refused")]]
    )
    config = make_config(refusal_script)
    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)
    assert len(refusal_script.requests) == 1  # refusals are never continued
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[0].error == "refused"


@pytest.mark.asyncio
async def test_a_marked_end_without_an_effective_selector_refuses() -> None:
    """UNKNOWN route REFUSES: the recovery never guesses from the request model.

    After a sticky handoff or a driver fallback the request can name A while
    B served the failure, so a pin built from the request model would re-ask a
    route the failure never saw -- a silent rewrite wearing a same-route
    label. The loop therefore continues ONLY when the fault-only selector is
    present; absent it the turn ends exactly as before the feature.
    """
    script = ScriptedStream([_interrupted_events(attempted=None)] * 2)
    config = make_config(script)
    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)
    assert len(script.requests) == 1  # no re-ask without a known selector
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[0].error is not None


@pytest.mark.asyncio
async def test_the_recovery_pins_the_effective_selector_not_the_request_model() -> None:
    """The C5 handoff case at loop level: request A, served by B, re-ask B.

    The marked end carries the failover's per-attempt selector (B); the
    session's current model still resolves to the turn's request (A), and the
    switch gate passes on that. The re-ask must name B, not A.
    """
    requested = MODEL  # config.model below resolves to this
    served = ModelSpec(provider="test", model_id="m-fallback")
    script = ScriptedStream(
        [
            _interrupted_events(attempted=served),
            [StreamTextDelta(delta="42."), StreamEndEvent(stop_reason="stop")],
        ]
    )
    config = make_config(script)
    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)
    assert len(script.requests) == 2
    assert script.requests[1].same_route_retry is True
    assert script.requests[1].model == served  # B, the effective route
    assert script.requests[0].model == requested  # A was merely the request
    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert ends and ends[0].error is None


@pytest.mark.asyncio
async def test_connectivity_loss_does_not_duplicate_the_partial_text() -> None:
    """The continuation must never re-render text already in the transcript.

    Asserted on the FINAL assembled messages as well as on the stream, because
    a duplicate that only shows up in the persisted transcript is still a
    duplicate the user reads on reload.
    """
    stream = FailingStream([_offline(), None])
    config = make_config(stream)

    messages = await AgentLoop().run_to_end([Message.user("go")], LoopContext(), config, None)

    assistant_text = "".join(
        m.text for m in messages if isinstance(m, Message) and m.role == "assistant"
    )
    assert assistant_text == "The answer is 42."
    assert assistant_text.count("The answer is ") == 1


@pytest.mark.asyncio
async def test_mid_stream_5xx_after_deltas_still_ends_the_run() -> None:
    """A PROVIDER failure mid-answer keeps the old terminal behaviour.

    The distinction the fix rests on: an offline machine means nothing was wrong
    with the request, so re-asking is the entire fix. A 500 means the provider
    DID answer — replaying that turn would re-bill it and paper over a failure
    the user needs to see.
    """
    boom = ProviderError(500, "internal server error", retryable=True)
    assert not boom.connectivity_loss
    stream = FailingStream([boom, None])
    config = make_config(stream)

    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)

    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert len(ends) == 1
    assert ends[0].error is not None
    assert "internal server error" in ends[0].error
    # It never retried: one request only.
    assert len(stream.requests) == 1


@pytest.mark.asyncio
async def test_connectivity_continuation_budget_surfaces_a_bounded_error() -> None:
    """A genuinely dead network must END the run, not retry forever.

    Every attempt fails offline, so the run exhausts
    MAX_CONNECTIVITY_CONTINUATIONS and then surfaces the provider's own
    diagnostic error — bounded, named, and not a hang.
    """
    failures: list[BaseException | None] = [_offline() for _ in range(20)]
    stream = FailingStream(failures)
    config = make_config(stream)

    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)

    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert len(ends) == 1
    assert ends[0].error is not None
    # The provider layer's own diagnostic survives to the frame: the run ends
    # NAMED (here the severed-socket class), never as a bare hang or an empty
    # string — which is what `wrap_transport_error` keeps the class name for.
    assert "ReadError" in ends[0].error
    # Bounded: the initial attempt plus exactly the continuation budget.
    assert len(stream.requests) == MAX_CONNECTIVITY_CONTINUATIONS + 1
    # And the budget is SPENT VISIBLY: one notice per continuation, each naming
    # its position, rather than three identical claims of a reconnection.
    notices = [e.text for e in events if isinstance(e, NoticeEvent)]
    assert notices == [
        "response stream cut mid-answer — resuming the turn "
        f"({n}/{MAX_CONNECTIVITY_CONTINUATIONS})"
        for n in range(1, MAX_CONNECTIVITY_CONTINUATIONS + 1)
    ]
    # The terminal names its own history too (round-1 Q-1/D-1): retries used
    # and the exact budget — never a bare count that reads like total requests.
    assert (
        f"the continuation budget is spent ({MAX_CONNECTIVITY_CONTINUATIONS}/"
        f"{MAX_CONNECTIVITY_CONTINUATIONS} retries used)" in ends[0].error
    )


@pytest.mark.asyncio
async def test_connectivity_continuation_drops_truncated_tool_calls() -> None:
    """A tool call still streaming when the socket died is DROPPED, not run.

    Its arguments are truncated JSON: executing it would run a call the model
    never finished asking for. Dropping it also keeps the wire legal — no
    tool_use block means no unmatched tool_result.
    """
    executed: list[str] = []

    class _PartialCallStream:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            index = len(self.requests)
            self.requests.append(request)

            async def gen():
                if index == 0:
                    yield StreamTextDelta(delta="reading it ")
                    # Arguments cut mid-JSON by the network going away.
                    yield tool_call_delta(0, id="c1", name="echo", args='{"text": "hal')
                    raise _offline()
                yield StreamTextDelta(delta="done")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    stream = _PartialCallStream()
    config = make_config(stream)

    messages = await AgentLoop().run_to_end(
        [Message.user("go")], LoopContext(tools=[echo_tool(executed)]), config, None
    )

    # The half-dictated call never ran.
    assert executed == []
    # And no assistant message carries it, so the wire stays legal.
    assert all(
        not m.tool_calls for m in messages if isinstance(m, Message) and m.role == "assistant"
    )
    assert any(isinstance(m, Message) and m.text == "done" for m in messages)


#: The exact in-band failure OpenRouter served the reported sentinel pass when
#: one of its upstream hosts (Together) died mid-body. Written here as the wire
#: text rather than as a paraphrase, because the classifier reads the composed
#: message and a paraphrase would test the wrong string.
_AGGREGATOR_UPSTREAM_CUT = (
    "provider_unavailable: Upstream error from Together: Stream error: "
    "h2 protocol error: error reading a body from connection"
)

#: The F2 arm's recorded wording of the same class: OpenRouter's idle timer
#: killing the stream after a chosen upstream host stalls mid-generation
#: (control-repeat episode task 010 run c1,
#: ``runs/a1796-c1-task_010-20260930-034755``). Same class as the sentinel
#: pass's 502 above — the gateway reporting its upstream host failed — a
#: different wording, which is why the marker list had to learn it.
_AGGREGATOR_IDLE_TIMEOUT_CUT = "Upstream idle timeout exceeded"


class _AggregatorAuth:
    """Minimal ``FailoverAuthStore``: one bearer, no siblings to rotate to."""

    def __init__(self, keys: dict[str, list[str]]) -> None:
        self.keys = keys

    async def get_api_key(
        self, provider: str, session_id: str | None = None, **kwargs: Any
    ) -> str | None:
        pool = self.keys.get(provider, [])
        return pool[0] if pool else None

    def rotate_sibling(
        self,
        provider: str,
        session_id: str | None,
        error: Any,
        api_key: str | None = None,
        *,
        model_id: str = "",
    ) -> bool:
        return False


class _AggregatorGateway:
    """OpenRouter's behaviour on the wire: answer, stream, then die in band.

    ``failures`` is indexed by call number; an entry of ``None`` (or an
    exhausted list) means this call is served cleanly. Each failing call emits
    the partial answer and the HALF-DICTATED call first, because that is the
    only shape that reaches the driver's ``forwarded_any`` raise sites — with
    nothing forwarded the driver retries in place and the loop never sees a
    failure at all.
    """

    def __init__(self, failures: list[BaseException | None]) -> None:
        self.failures = failures
        self.calls = 0

    async def stream(self, request: ChatRequest, api_key: str | None, oauth_access: Any = None):
        index = self.calls
        self.calls += 1
        if index < len(self.failures) and self.failures[index] is not None:
            yield StreamTextDelta(delta="Let me write that down. ")
            yield tool_call_delta(
                0, id="c1", name="write", args='{"path": "/tmp/notes", "content": "hel'
            )
            raise self.failures[index]  # type: ignore[misc]
        yield StreamTextDelta(delta="done")
        yield StreamEndEvent(stop_reason="stop")


def _aggregator_cut() -> ProviderError:
    """The recorded in-band upstream failure, as OpenRouter delivers it."""
    return ProviderError(502, _AGGREGATOR_UPSTREAM_CUT, retryable=True)


def _idle_timeout_cut() -> ProviderError:
    """The F2 arm's recorded 504, as OpenRouter delivers it in band."""
    return ProviderError(504, _AGGREGATOR_IDLE_TIMEOUT_CUT, retryable=True)


def _aggregator_harness(
    failures: list[BaseException | None],
) -> tuple[Any, _AggregatorGateway, list[ChatRequest]]:
    """A loop ``stream_fn`` wired to the REAL failover driver, plus its parts.

    This is the shape ``create_stream_fn`` produces, minus the session plumbing
    this test does not exercise, and driving the driver is the whole point: a
    fake ``stream_fn`` would hand the loop an already-certified error, so the
    test would only be asserting that the loop reads a flag rather than that the
    incident is recovered end to end.

    Returns the stream_fn, the gateway (for call counts) and the requests that
    were actually sent (for history assertions).
    """
    gateway = _AggregatorGateway(failures)
    auth = _AggregatorAuth({"openrouter": ["k"]})
    sent: list[ChatRequest] = []

    async def client_for(spec: ModelSpec) -> Any:
        return gateway

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        sent.append(request)
        return stream_with_failover(request, auth, {"retry": {"baseDelayMs": 1}}, client_for)

    return stream_fn, gateway, sent


#: The loop config the aggregator cases run under: the reported sentinel pass's
#: own selector, so the provider half of the resumability decision is exercised.
_AGGREGATOR_MODEL = ModelSpec(provider="openrouter", model_id="deepseek/deepseek-v4.1-flash")


@pytest.mark.asyncio
async def test_aggregator_upstream_cut_mid_call_continues_the_turn() -> None:
    """THE REPORTED BUG: 13 minutes of work died on a gateway's upstream blip.

    Driven through the real failover driver, so the reproduction is the incident
    itself: OpenRouter commits 200, streams prose and the beginning of a tool
    call, and then one of its upstream hosts dies mid-body. Before the fix the
    driver handed that raise up uncertified, the loop took it as an ordinary
    stream error and the run ended with ``stop_reason="error"`` — discarding both
    the partial answer and the half-composed call. Now the partial answer becomes
    history and the continued turn finishes, so the user reads ONE answer.
    """
    executed: list[str] = []
    stream_fn, gateway, _sent = _aggregator_harness([_aggregator_cut(), None])

    events = []
    async for event in AgentLoop().run(
        [Message.user("go")],
        LoopContext(tools=[echo_tool(executed)]),
        make_config(stream_fn, model=_AGGREGATOR_MODEL),
        None,
    ):
        events.append(event)

    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert len(ends) == 1
    assert ends[0].error is None, "a gateway upstream blip must not end the pass"
    assert ends[0].aborted is False

    # What the user read, exactly once: the partial answer and its continuation.
    on_screen = "".join(e.delta for e in events if e.type == "message_update")
    assert on_screen == "Let me write that down. done"
    # The gateway was asked a second time — the re-route the incident needed.
    assert gateway.calls == 2
    # The truncated call never ran: it is dropped rather than executed, which the
    # sibling test above locks down. Here the point is that the turn lives.
    assert executed == []


@pytest.mark.asyncio
async def test_aggregator_idle_timeout_mid_call_continues_the_turn() -> None:
    """THE F2 ARM'S RECORDED 504: a stalled upstream host must not end the pass.

    The control-repeat episode died holding a partial answer — OpenRouter's idle
    timer killed the stream mid-generation and the loop ended the run with
    ``stop_reason="error"`` — because the driver's aggregator-upstream
    classifier knew every wording but this one. Driven through the real driver,
    like its 502 sibling above.
    """
    executed: list[str] = []
    stream_fn, gateway, _sent = _aggregator_harness([_idle_timeout_cut(), None])

    events = []
    async for event in AgentLoop().run(
        [Message.user("go")],
        LoopContext(tools=[echo_tool(executed)]),
        make_config(stream_fn, model=_AGGREGATOR_MODEL),
        None,
    ):
        events.append(event)

    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert len(ends) == 1
    assert ends[0].error is None, "a stalled upstream host must not end the pass"
    assert ends[0].aborted is False

    # What the user read, exactly once: the partial answer and its continuation.
    on_screen = "".join(e.delta for e in events if e.type == "message_update")
    assert on_screen == "Let me write that down. done"
    # The gateway was asked a second time — the re-route the incident needed.
    assert gateway.calls == 2
    assert executed == []


@pytest.mark.asyncio
async def test_aggregator_cut_mid_call_tells_the_model_the_call_was_aborted() -> None:
    """The MID-TOOL-CALL half: a dropped call must not vanish silently.

    The prose prompt tells the model to continue a sentence seamlessly. A call
    still being dictated when the socket died is truncated JSON — unrunnable and
    unreplayable — so the loop drops it, erasing the model's own record of having
    chosen that action. Without an instruction shaped for that cut the model
    continues the prose and the ``write`` it had already decided on is simply
    lost, one of the two things the incident cost.

    Asserted on the request that is actually re-sent, through the real Anthropic
    serializer, so the instruction AND the wire shape are both covered.
    """
    executed: list[str] = []
    stream_fn, _gateway, sent = _aggregator_harness([_aggregator_cut(), None])

    messages = await AgentLoop().run_to_end(
        [Message.user("go")],
        LoopContext(tools=[echo_tool(executed)]),
        make_config(stream_fn, model=_AGGREGATOR_MODEL),
        None,
    )

    retry_messages = sent[1].messages
    # The partial answer survives as history — what makes the retry additive.
    assert retry_messages[1].text == "Let me write that down. "
    # The truncated call is gone from history (unrunnable, unreplayable)...
    assert all(
        not m.tool_calls for m in retry_messages if isinstance(m, Message) and m.role == "assistant"
    )
    # ...and the instruction carries what the drop erased, naming the tool so a
    # multi-call turn is unambiguous.
    instruction = retry_messages[-1].text
    assert retry_messages[-1].role == "user"
    assert "write" in instruction
    assert "aborted" in instruction
    assert "issue the call again from scratch" in instruction
    # ...and replay must not paint it as the operator's own words: the composed
    # shape the loop persists has to be recognised by the one shared chrome
    # decision every surface folds through (round-1 M1).
    assert is_harness_chrome(instruction)
    # The prose half is still there, so a cut in BOTH places gets both rules.
    assert loop_module.CONNECTIVITY_CONTINUATION_PROMPT in instruction
    # Persisted too, so a resumed session can explain the seam.
    assert any(isinstance(m, Message) and m.text == instruction for m in messages)

    # WIRE LEGAL: it must serialize, not merely look right in the loop.
    from local_operator.providers.clients import AnthropicClient

    body = AnthropicClient("https://api.anthropic.com")._build_body(
        ChatRequest(
            model=ModelSpec(provider="anthropic", model_id="claude-opus-5"),
            messages=retry_messages,
        )
    )
    roles = [entry["role"] for entry in body["messages"]]
    assert roles[-1] == "user", "never a prefill"
    # No unpaired tool_use/tool_result survives the drop.
    assert roles.count("assistant") == 1


@pytest.mark.asyncio
async def test_aggregator_upstream_cut_budget_surfaces_a_bounded_error() -> None:
    """An aggregator that keeps failing must END the pass, not loop forever.

    The continuation budget is shared with the offline case on purpose: a gateway
    whose every upstream host is down is exactly the case a bounded, named
    failure is for, and the provider's own words must survive to the frame.
    """
    gateway = _AggregatorGateway([_aggregator_cut() for _ in range(20)])
    auth = _AggregatorAuth({"openrouter": ["k"]})

    async def client_for(spec: ModelSpec) -> Any:
        return gateway

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        return stream_with_failover(request, auth, {"retry": {"baseDelayMs": 1}}, client_for)

    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], LoopContext(), make_config(stream_fn, model=_AGGREGATOR_MODEL), None
    ):
        events.append(event)

    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert len(ends) == 1
    assert ends[0].error is not None
    # The gateway's own diagnosis survives, so the operator can see WHICH host died.
    assert "provider_unavailable" in ends[0].error
    assert "Upstream error from Together" in ends[0].error
    # Bounded: the initial attempt plus exactly the continuation budget.
    assert gateway.calls == MAX_CONNECTIVITY_CONTINUATIONS + 1
    # And the terminal names its own history (round-1 Q-1/D-1): retries used
    # and the exact budget — never a bare count that reads like total requests.
    assert (
        f"the continuation budget is spent ({MAX_CONNECTIVITY_CONTINUATIONS}/"
        f"{MAX_CONNECTIVITY_CONTINUATIONS} retries used)" in ends[0].error
    )


#: The F2 arm's recorded request-time class, verbatim apart from the relay id:
#: what the provider's data inspection answers when it cannot download media
#: the request carried (``runs/a1796-w3-task_009-20260930-001343``). Nothing
#: was forwarded before it — no model ever processed the request — which is
#: the only raise shape that reaches the walk's media branch.
_MEDIA_DOWNLOAD_FIELD_MESSAGE = (
    'data: {"error":{"code":"invalid_parameter_error","param":null,'
    '"message":"Failed to download multimodal content",'
    '"type":"invalid_request_error"},'
    '"id":"chatcmpl-92b0db86-abb3-91a7-8810-bebad3940f29"}'
)


class _MediaDownloadGateway:
    """A provider whose data inspection cannot download media the request carried.

    Request-time, like the field record's: the exception is raised before
    anything is forwarded, the only shape that reaches the walk's media branch
    (once output has been forwarded the mid-stream raise site owns the error).
    Shaped like the provider tests' ``ScriptedClient``: an async generator
    seeded with an exception, whose first iteration raises it.
    """

    def __init__(self, error: BaseException) -> None:
        self.error: BaseException | None = error
        self.calls = 0

    async def stream(self, request: ChatRequest, api_key: str | None, oauth_access: Any = None):
        self.calls += 1
        if self.error is not None:
            raise self.error
        yield StreamEndEvent(stop_reason="stop")


@pytest.mark.asyncio
async def test_media_download_failure_surfaces_a_legible_terminal(monkeypatch) -> None:
    """R1-m2: class 2's terminal is pinned at the FRAME, like class 1's.

    The walk-level tests pin the re-ask mechanics; this drives the persistent
    failure through the real driver all the way to ``AgentEndEvent.error`` —
    the surface a tranche record reads — and asserts the terminal names the
    class (the provider's words in front, "never processed by the model", and
    the spent re-ask budget) instead of the raw relay body.
    """
    monkeypatch.setattr("local_operator.providers.failover.MEDIA_DOWNLOAD_RETRY_DELAY_MS", 1)
    gateway = _MediaDownloadGateway(ProviderError(400, _MEDIA_DOWNLOAD_FIELD_MESSAGE))
    auth = _AggregatorAuth({"openrouter": ["k"]})

    async def client_for(spec: ModelSpec) -> Any:
        return gateway

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        return stream_with_failover(request, auth, {"retry": {"baseDelayMs": 1}}, client_for)

    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], LoopContext(), make_config(stream_fn, model=_AGGREGATOR_MODEL), None
    ):
        events.append(event)

    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert len(ends) == 1
    assert ends[0].aborted is False
    assert ends[0].error is not None

    # The terminal is legible: the provider's own words stay in front...
    assert "Failed to download multimodal content" in ends[0].error
    # ...and the note names the class, the never-processed fact, and the spent
    # budget, so a record reader can tell it apart from a malformed request.
    assert "the provider's data inspection could not download a media item" in ends[0].error
    assert "the request was never processed by the model" in ends[0].error
    assert "A bounded re-ask (2) also failed" in ends[0].error

    # Bounded, and never a hop: one attempt plus exactly the re-ask budget,
    # all on the pinned route.
    assert gateway.calls == 1 + MAX_MEDIA_DOWNLOAD_RETRIES


@pytest.mark.asyncio
async def test_aggregator_in_band_refusal_mid_stream_still_terminates() -> None:
    """A REFUSAL is not a routing failure, even in band from a gateway.

    Same channel and the same driver raise site — but a 400 is the provider
    answering about OUR bytes, deterministic in them, so it must not spend the
    continuation budget or hide itself behind a retry. This is the boundary the
    provider-layer controls assert directly; here it is proven to survive the
    whole loop, through the real driver.
    """
    refusal = ProviderError(400, "invalid_request_error: messages: field required", retryable=False)
    gateway = _AggregatorGateway([refusal, None])
    auth = _AggregatorAuth({"openrouter": ["k"]})

    async def client_for(spec: ModelSpec) -> Any:
        return gateway

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        return stream_with_failover(request, auth, {"retry": {"baseDelayMs": 1}}, client_for)

    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], LoopContext(), make_config(stream_fn, model=_AGGREGATOR_MODEL), None
    ):
        events.append(event)

    ends = [e for e in events if isinstance(e, AgentEndEvent)]
    assert len(ends) == 1
    assert ends[0].error is not None
    assert "invalid_request_error" in ends[0].error
    assert gateway.calls == 1, "a refusal must not be re-asked"


@pytest.mark.asyncio
async def test_connectivity_continuation_keeps_a_COMPLETE_tool_call() -> None:
    """A call whose arguments FINISHED arriving before the cut is not truncated.

    The sibling test above drops a half-dictated call, which is right. Dropping
    a complete one is not: the tool never runs, the model must re-derive it, and
    the continuation prompt then describes a turn whose own record of having
    asked for a tool has been deleted from the history it is being asked to
    continue.

    The surviving call is PAIRED rather than executed — the network died before
    the loop could run it, and an unmatched ``tool_use`` block is a 400 on the
    Anthropic wire — so the model sees the call it made did not run and may
    re-issue it.
    """
    executed: list[str] = []

    class _CompleteCallStream:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            index = len(self.requests)
            self.requests.append(request)

            async def gen():
                if index == 0:
                    yield StreamTextDelta(delta="Let me check that. ")
                    # Arguments complete: valid JSON, fully arrived...
                    yield tool_call_delta(0, id="c1", name="echo", args='{"text": "hello"}')
                    # ...and only THEN the socket dies.
                    raise _offline()
                yield StreamTextDelta(delta="done")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    stream = _CompleteCallStream()
    config = make_config(stream)
    messages = await AgentLoop().run_to_end(
        [Message.user("go")], LoopContext(tools=[echo_tool(executed)]), config, None
    )

    # It is not EXECUTED — the turn was abandoned, not completed.
    assert executed == []
    # But it survives in history, so the model's own record is intact.
    retry_history = stream.requests[1].messages
    carried = [m for m in retry_history if isinstance(m, Message) and m.tool_calls]
    assert len(carried) == 1
    assert carried[0].tool_calls[0].name == "echo"
    assert carried[0].tool_calls[0].arguments == {"text": "hello"}
    # And it is PAIRED, so the wire stays legal.
    paired = [
        m
        for m in retry_history
        if isinstance(m, Message)
        and m.role == "tool"
        and m.tool_call_id == carried[0].tool_calls[0].id
    ]
    assert len(paired) == 1
    # R9: THE PROSE STILL GETS ITS CONTINUATION INSTRUCTION. A cut that produced
    # both partial text and a complete call used to take the pairing arm and skip
    # the prompt, so "Let me check that. " was committed as history with nothing
    # saying not to repeat it — the model may restart the sentence and the user
    # reads it twice. The prompt must follow the tool result, not sit between the
    # `tool_use` and its `tool_result`, or the wire is illegal.
    roles = [m.role for m in retry_history if isinstance(m, Message)]
    assert roles == ["user", "assistant", "tool", "user"], roles
    assert retry_history[-1].text == loop_module.CONNECTIVITY_CONTINUATION_PROMPT
    assert any(isinstance(m, Message) and m.text == "done" for m in messages)


@pytest.mark.asyncio
async def test_connectivity_continuation_closes_the_turn_it_abandons() -> None:
    """Every TurnStart gets a TurnEnd, including on the continuation path.

    ``TurnEndEvent`` is what drives a front end's per-turn reconciliation — in
    the TUI, ``_retire_live_tool_cards``, the only routine path that settles a
    row for a call that never ran. Without it the abandoned turn's composing
    spinner animates forever and the working line goes on announcing "composing
    a call" while the continued turn streams prose.
    """

    class _ComposingThenCut:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            index = len(self.requests)
            self.requests.append(request)

            async def gen():
                if index == 0:
                    yield StreamTextDelta(delta="one moment ")
                    yield tool_call_delta(0, id="c1", name="echo", args='{"text": "hal')
                    raise _offline()
                yield StreamTextDelta(delta="done")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    events = []
    async for event in AgentLoop().run(
        [Message.user("go")],
        LoopContext(tools=[echo_tool([])]),
        make_config(_ComposingThenCut()),
        None,
    ):
        events.append(event)

    starts = [e for e in events if isinstance(e, TurnStartEvent)]
    ends = [e for e in events if isinstance(e, TurnEndEvent)]
    assert len(starts) == 2
    assert len(ends) == len(starts), "an abandoned turn must still be closed"
    # And the close lands BEFORE the continuation's TurnStart, so a front end
    # reconciles the dead turn's rows before the next one opens its own.
    order = [type(e).__name__ for e in events if isinstance(e, (TurnStartEvent, TurnEndEvent))]
    assert order == ["TurnStartEvent", "TurnEndEvent", "TurnStartEvent", "TurnEndEvent"]


@pytest.mark.asyncio
async def test_connectivity_continuation_prompt_is_persisted() -> None:
    """The prompt reaches the TRANSCRIPT, not just the live request.

    ``new_messages`` is what ``AgentEndEvent`` hands the host to persist. With
    the prompt appended only to the live context, a resumed session read the
    partial answer glued straight to its continuation with no record that a
    network interruption sat between them — and a run that continued more than
    once persisted a run of consecutive assistant messages that no longer
    explains itself, which compaction then summarises.
    """
    stream = FailingStream([_offline(), None])
    messages = await AgentLoop().run_to_end(
        [Message.user("go")], LoopContext(), make_config(stream), None
    )

    roles = [m.role for m in messages if isinstance(m, Message)]
    assert roles == ["assistant", "user", "assistant"], "no consecutive assistant runs"
    prompts = [
        m
        for m in messages
        if isinstance(m, Message) and m.text == loop_module.CONNECTIVITY_CONTINUATION_PROMPT
    ]
    assert len(prompts) == 1


@pytest.mark.asyncio
async def test_a_whitespace_only_partial_is_dropped_not_referenced() -> None:
    """R4: the guard must agree with the SERIALIZER about what counts as text.

    Both wire builders drop an assistant turn whose text is whitespace-only
    (``_is_empty_assistant``: "Whitespace-only text counts as empty"). A model
    that emits a newline before the cut therefore had its turn vanish from the
    request while the prompt went on telling it to continue "the partial text
    above" — text no wire carried. Aligning the guard routes this to the
    drop-and-re-ask arm instead.
    """
    stream = FailingStream([_offline(), None], partial="\n")
    await AgentLoop().run_to_end([Message.user("go")], LoopContext(), make_config(stream), None)

    retry = stream.requests[1].messages
    assert not any(isinstance(m, Message) and m.role == "assistant" for m in retry)
    # No dangling reference to text the model cannot see: the original question
    # is simply re-asked.
    assert not any(
        isinstance(m, Message) and m.text == loop_module.CONNECTIVITY_CONTINUATION_PROMPT
        for m in retry
    )
    assert [m.role for m in retry if isinstance(m, Message)] == ["user"]


@pytest.mark.asyncio
async def test_connectivity_loss_before_any_delta_is_unchanged() -> None:
    """The pre-first-token case belongs to the PROVIDER layer and must stay
    there: nothing was forwarded, so the driver retries in place and the loop
    never sees a failed turn at all. Asserted here so the harness fix cannot
    quietly start intercepting a case it does not own."""

    class _EmptyThenOk:
        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        def __call__(self, request: ChatRequest, signal: AbortSignal | None):
            self.requests.append(request)

            async def gen():
                # No delta before the end: the provider layer's own retry would
                # have handled a failure here, so the loop sees a clean turn.
                yield StreamTextDelta(delta="42.")
                yield StreamEndEvent(stop_reason="stop")

            return gen()

    stream = _EmptyThenOk()
    config = make_config(stream)

    events = []
    async for event in AgentLoop().run([Message.user("go")], LoopContext(), config, None):
        events.append(event)

    assert len(stream.requests) == 1
    assert [e.text for e in events if isinstance(e, NoticeEvent)] == []


@pytest.mark.asyncio
async def test_connectivity_continuation_request_is_wire_legal_for_anthropic() -> None:
    """The continuation must SERIALIZE legally, not merely look right in the loop.

    Two Anthropic rules make the obvious implementation — leave the partial
    answer as the last message and re-send — a hard 400, which would convert a
    recoverable network blip into a dead run on this harness's own default
    model:

    * a trailing assistant message is a PREFILL, and current Claude models
      answer "Prefilling assistant messages is not supported for this model";
    * a final assistant message may not end in whitespace, and an interrupted
      delta ("The answer is ") is precisely how one is produced.

    Asserted through the REAL client body builder rather than by re-reading the
    loop's own list, because the serializer is where the rule actually bites.
    """
    from local_operator.providers.clients import AnthropicClient

    stream = FailingStream([_offline(), None])
    config = make_config(stream)
    await AgentLoop().run_to_end([Message.user("go")], LoopContext(), config, None)

    retry_request = stream.requests[1]
    body = AnthropicClient("https://api.anthropic.com")._build_body(
        ChatRequest(
            model=ModelSpec(provider="anthropic", model_id="claude-opus-5"),
            messages=retry_request.messages,
        )
    )
    roles = [entry["role"] for entry in body["messages"]]

    # Not a prefill: the request ends on a user turn.
    assert roles[-1] == "user"
    # Roles alternate, which is what Anthropic documents for its turn model.
    assert roles == ["user", "assistant", "user"]
    # The one assistant turn is not final, so its trailing space is legal and
    # the transcript can stay byte-identical to what was displayed.
    assistant_text = body["messages"][1]["content"][0]["text"]
    assert assistant_text == "The answer is "


# ---------------------------------------------------------------------------
# The placeholder compose key and its supersession.
#
# A provider that announces a call's NAME before its ID makes the loop announce
# the row under `compose:{index}`, because that is the only identity available
# at the moment the UI needs a row. The real id arrives later and every
# `tool_execution_start`/`_end` carries it, so without an explicit hand-off the
# two id spaces never meet: anything keying rows by `tool_call_id` holds two
# records for one call, and a viewer joining mid-turn is left with a composing
# row nothing can adopt, painted `⊘ interrupted` at turn end on a call that
# SUCCEEDED.
#
# This branch had NO coverage before these tests, which is why a provider
# ordering change could start exercising it silently.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_late_id_announces_under_a_placeholder_then_supersedes_it():
    """Name-before-id: the row is announced as `compose:N`, then promoted ONCE.

    The promotion frame is the only carrier of the identity change, so it must
    name both ids and must not be swallowed by the compose throttle.
    """
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                # Name with no id — the shape `providers/clients.py` tolerates
                # on the Responses API, where `call_id` defaults to "".
                tool_call_delta(0, name="echo"),
                tool_call_delta(0, args='{"text":"hi"}'),
                # The id lands only now.
                tool_call_delta(0, id="real_0"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    composes = [e for e in events if isinstance(e, ToolCallComposeEvent)]
    # The row is announced before the id exists — that is the whole point of
    # the event, and the placeholder is the only key available then.
    assert composes[0].tool_call_id == "compose:0"
    assert composes[0].supersedes_tool_call_id is None

    promotions = [c for c in composes if c.supersedes_tool_call_id]
    assert promotions, "the real id arrived but no hand-off was announced"
    # The identity moves ONCE and always names the same pair. The announcement
    # is then REPEATED on later frames so a lossy path cannot drop the only
    # copy of it, which is safe precisely because it is idempotent: a consumer
    # that already rekeyed finds no placeholder left to drop. What must never
    # happen is a SECOND distinct promotion, which would mean the key was being
    # re-derived per frame — the latch bug that mounted two rows for one call.
    assert {(c.supersedes_tool_call_id, c.tool_call_id) for c in promotions} == {
        ("compose:0", "real_0")
    }

    # Every compose frame after the first promotion uses the real id, so
    # nothing downstream is left keyed on a placeholder.
    tail = composes[composes.index(promotions[0]) :]
    assert {c.tool_call_id for c in tail} == {"real_0"}

    # And the promoted key is the one execution actually uses: this is the
    # equality that was missing before, and its absence is what stranded rows.
    start = next(e for e in events if isinstance(e, ToolExecutionStartEvent))
    assert start.tool_call_id == "real_0"
    assert executed == ["echo"]


@pytest.mark.asyncio
async def test_id_before_name_never_supersedes():
    """The common ordering (OpenAI-compat, Anthropic, Gemini) is unchanged.

    The id is already latched when the row is announced, so there is no
    placeholder and no promotion frame — the wire for these providers must be
    byte-identical to before this field existed.
    """
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="call_1"),
                tool_call_delta(0, name="echo"),
                tool_call_delta(0, args='{"text":"hi"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    composes = [e for e in events if isinstance(e, ToolCallComposeEvent)]
    assert composes
    assert {c.tool_call_id for c in composes} == {"call_1"}
    assert all(c.supersedes_tool_call_id is None for c in composes)
    assert executed == ["echo"]


@pytest.mark.asyncio
async def test_id_arriving_before_the_first_announcement_needs_no_promotion():
    """A name+id pair split across deltas with no compose frame in between.

    Nothing has been announced yet, so there is no row to supersede: the key is
    corrected in place and no promotion frame is emitted. Emitting one anyway
    would tell every consumer to rekey a row that does not exist.
    """
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                # Name and id in the same delta: the key latches straight to the
                # real id, exactly as `:3380` (Anthropic) and `:3696` (Gemini) send it.
                tool_call_delta(0, id="real_0", name="echo"),
                tool_call_delta(0, args='{"text":"hi"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    composes = [e for e in events if isinstance(e, ToolCallComposeEvent)]
    assert {c.tool_call_id for c in composes} == {"real_0"}
    assert all(c.supersedes_tool_call_id is None for c in composes)
    assert executed == ["echo"]


@pytest.mark.asyncio
async def test_concurrent_late_id_calls_each_supersede_their_own_placeholder():
    """Three calls in flight, each promoted to its OWN id.

    This is the screenshot's shape, and it is why the promotion is announced
    per call rather than inferred: with several rows composing at once nothing
    downstream could otherwise tell which placeholder a real id belongs to.
    """
    executed: list[str] = []
    deltas: list[StreamEvent] = [tool_call_delta(i, name="echo") for i in range(3)]
    deltas += [tool_call_delta(i, args='{"text":"hi"}') for i in range(3)]
    deltas += [tool_call_delta(i, id=f"real_{i}") for i in range(3)]
    deltas.append(StreamEndEvent(stop_reason="toolUse"))
    stream = ScriptedStream(
        [deltas, [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    promotions = {
        c.supersedes_tool_call_id: c.tool_call_id
        for c in events
        if isinstance(c, ToolCallComposeEvent) and c.supersedes_tool_call_id
    }
    assert promotions == {"compose:0": "real_0", "compose:1": "real_1", "compose:2": "real_2"}
    assert executed == ["echo", "echo", "echo"]


@pytest.mark.asyncio
async def test_a_call_whose_id_never_arrives_keeps_its_placeholder_while_streaming():
    """No id at all: the placeholder stays latched for the whole STREAM.

    Re-deriving the key mid-stream is what mounted a second row for one call,
    so a call that never learns its provider id keeps the identity it was
    announced under for as long as arguments are arriving.

    Scoped to the streaming phase deliberately. At stream END the identity must
    be settled, because ``_assemble_tool_call`` would otherwise mint a fresh
    uuid and execute under an id this row has never seen — see
    ``test_a_call_whose_id_never_arrives_is_promoted_at_stream_end``. The
    invariant is "never re-keyed silently mid-stream", not "never re-keyed".
    """
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, name="echo"),
                tool_call_delta(0, args='{"text":"hi"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    composes = [e for e in events if isinstance(e, ToolCallComposeEvent)]
    # Every frame emitted WHILE the arguments stream keeps the placeholder and
    # announces no hand-off: the row a viewer is watching does not move under
    # it. Only the stream-end settle promotes, and it announces when it does.
    streaming = [c for c in composes if c.supersedes_tool_call_id is None]
    assert {c.tool_call_id for c in streaming} == {"compose:0"}
    assert executed == ["echo"]


@pytest.mark.asyncio
async def test_the_supersession_is_repeated_so_a_dropped_frame_cannot_strand_the_row():
    """The hand-off survives a lossy path, and stays idempotent.

    A single announcement is a single point of failure: the per-connection
    queue compacts and can overflow, and a viewer that was away sees only what
    the seed retained, so the one frame carrying the identity change is exactly
    the one that may be lost — and losing it strands the row this mechanism
    exists to rescue. Every compose frame after the promotion therefore repeats
    the placeholder it replaced. Safe because it is idempotent: a consumer that
    already rekeyed has no placeholder left to drop.
    """
    executed: list[str] = []
    payload = '{"text":"' + "z" * 200 + '"}'
    deltas: list[StreamEvent] = [tool_call_delta(0, name="echo")]
    deltas.append(tool_call_delta(0, args=payload[:10]))
    deltas.append(tool_call_delta(0, id="real_0"))
    # Enough argument frames after the promotion to outlast the compose
    # throttle, so later announcements really are emitted.
    deltas += [tool_call_delta(0, args=ch) for ch in payload[10:]]
    deltas.append(StreamEndEvent(stop_reason="toolUse"))
    stream = ScriptedStream(
        [deltas, [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    composes = [e for e in events if isinstance(e, ToolCallComposeEvent)]
    after = [c for c in composes if c.tool_call_id == "real_0"]
    assert len(after) > 1, "not enough post-promotion frames to prove the repeat"
    # EVERY frame under the real id carries the hand-off, so whichever survives
    # is enough to rekey the row.
    assert all(c.supersedes_tool_call_id == "compose:0" for c in after)
    assert executed == ["echo"]


@pytest.mark.asyncio
async def test_a_call_whose_id_never_arrives_is_promoted_at_stream_end():
    """THE SHAPE THE RESPONSES API ACTUALLY PRODUCES (review round 1, R1).

    ``clients.py`` yields the Responses API's id and name in ONE delta, with
    ``call_id`` falling back to the empty string, and the argument deltas that
    follow carry no id at all. So on that path the real id does not arrive
    LATE — it never arrives, and the late-arrival hand-off cannot fire.

    Left alone, ``_assemble_tool_call`` mints a fresh uuid for the ToolCall, so
    execution proceeds under an id the composing row has never seen and strands
    it exactly as a late id would. The identity is therefore minted once at
    stream end and ANNOUNCED, so the row and the execution agree.

    This is the only ordering a shipping provider is known to produce, which is
    why the PR that added the late-id hand-off had to cover it too.
    """
    executed: list[str] = []
    stream = ScriptedStream(
        [
            [
                # id and name together, id EMPTY — verbatim `clients.py:2568`.
                tool_call_delta(0, id="", name="echo"),
                # Argument deltas carry no id — verbatim `clients.py:2578`.
                tool_call_delta(0, args='{"text":"hi"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    composes = [e for e in events if isinstance(e, ToolCallComposeEvent)]
    # The row is announced under the placeholder, because that is all there is.
    assert composes[0].tool_call_id == "compose:0"

    promotions = [c for c in composes if c.supersedes_tool_call_id]
    assert promotions, "the id never arrived and no identity was ever announced"
    assert {c.supersedes_tool_call_id for c in promotions} == {"compose:0"}

    # THE EQUALITY THAT MATTERS: the announced id is the one execution uses.
    # Its absence is the whole defect — a stranded row and an unrenderable end.
    start = next(e for e in events if isinstance(e, ToolExecutionStartEvent))
    assert start.tool_call_id == promotions[-1].tool_call_id
    assert executed == ["echo"]

    # The minted id goes back to the provider as Anthropic's ``tool_use.id``
    # and Responses' ``call_id``, so it must be an ordinary opaque token —
    # never the ``compose:{index}`` placeholder, which contains a colon and
    # which no provider has agreed to accept.
    assert start.tool_call_id != "compose:0"
    assert start.tool_call_id.isalnum()

    # And the assistant message carries that same id, so the tool_use/
    # tool_result pairing the next request depends on stays legal.
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assistant = next(
        m for m in end.messages if isinstance(m, Message) and m.role == "assistant" and m.tool_calls
    )
    assert [c.id for c in assistant.tool_calls] == [start.tool_call_id]


@pytest.mark.asyncio
async def test_a_never_id_call_is_promoted_once_not_per_state():
    """Three never-id calls each mint their OWN identity, announced per call."""
    executed: list[str] = []
    deltas: list[StreamEvent] = [tool_call_delta(i, id="", name="echo") for i in range(3)]
    deltas += [tool_call_delta(i, args='{"text":"hi"}') for i in range(3)]
    deltas.append(StreamEndEvent(stop_reason="toolUse"))
    stream = ScriptedStream(
        [deltas, [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]]
    )
    context = LoopContext(system_blocks=["sys"], tools=[echo_tool(executed)])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    promotions = {
        c.supersedes_tool_call_id: c.tool_call_id
        for c in events
        if isinstance(c, ToolCallComposeEvent) and c.supersedes_tool_call_id
    }
    assert sorted(promotions) == ["compose:0", "compose:1", "compose:2"]
    # Distinct identities: one shared id would collapse three rows into one and
    # break tool_use/tool_result pairing on the next request.
    assert len(set(promotions.values())) == 3

    starts = [e.tool_call_id for e in events if isinstance(e, ToolExecutionStartEvent)]
    assert sorted(starts) == sorted(promotions.values())
    assert executed == ["echo", "echo", "echo"]


# ---------------------------------------------------------------------------
# The DeepSeek reasoning-echo refusal: bounded recovery
# ---------------------------------------------------------------------------
#
# A thinking-mode request that does not carry reasoning back on every assistant
# turn is refused with an HTTP 400, which the failover layer rightly treats as
# non-retryable (the same body cannot succeed). It arrives here as a rendered
# "invalid request (HTTP 400): ..." string on an ``error`` end, and the loop can
# recover from it where the client cannot: the SAME conversation answers 200
# with thinking turned off (measured live). One retry, then the failure surfaces.

_REASONING_ECHO_ERROR = (
    "invalid request (HTTP 400): The `reasoning_content` in the thinking mode "
    "must be passed back to the API."
)


def _echo_model(effort: str = "high") -> ModelSpec:
    return ModelSpec(
        provider="deepseek",
        model_id="deepseek-flash",
        reasoning_efforts=("none", "low", "high", "max"),
        reasoning_effort=effort,
        requires_reasoning_echo=True,
    )


def _fixed_aggregator_echo_model(monkeypatch, efforts: tuple[str, ...]) -> ModelSpec:
    """Derive a real route from fixed offline catalogue inputs, not a live claim."""
    from local_operator.model import configure
    from local_operator.model.registry import ModelInfo

    route = "deepseek/deepseek-v4.1-flash"
    resolver_calls = []

    def listing_effort(provider, model_id):
        assert (provider, model_id) == ("openrouter", route)
        return efforts

    def unexpected_resolution(*args, **kwargs):
        resolver_calls.append((args, kwargs))
        raise AssertionError("explicit fixture metadata must not resolve a live catalogue")

    # info= avoids enrichment/HTTP, but the ladder has a separate memo boundary.
    # Pin both so another test's warm listing cannot change this capability case.
    monkeypatch.setattr(configure, "resolve_model_info", unexpected_resolution)
    monkeypatch.setattr(configure, "_listing_effort", listing_effort)
    model = configure.build_model_spec(
        "openrouter",
        route,
        info=ModelInfo(
            id=route,
            name=route,
            description="offline catalogue fixture",
            context_window=128_000,
            max_tokens=8192,
        ),
    )
    # The builder deliberately catches resolver exceptions and keeps going.
    # Refusing inside the stub alone is therefore insufficient: observe calls
    # and trip OUTSIDE that catch so a future missing info= cannot pass silently.
    assert not resolver_calls, "explicit catalogue fixture unexpectedly resolved metadata"
    assert model.requires_reasoning_echo is True, "derive the echo from the actual route"
    assert model.reasoning_efforts == efforts
    return model


def test_fixed_aggregator_catalogue_guard_detects_omitted_info(monkeypatch):
    """The tripwire must survive the real builder swallowing its resolver error."""
    from local_operator.model import configure

    real_builder = configure.build_model_spec
    returned_models = []

    def omit_info(hosting, model_name, *, info):
        assert info is not None, "the helper supplied its intended offline metadata"
        # Drop ONLY this input at the test boundary. The actual builder must
        # catch the refusing resolver and return, before the helper detects it.
        model = real_builder(hosting, model_name)
        returned_models.append(model)
        return model

    monkeypatch.setattr(configure, "build_model_spec", omit_info)
    with pytest.raises(
        AssertionError, match="explicit catalogue fixture unexpectedly resolved metadata"
    ):
        _fixed_aggregator_echo_model(monkeypatch, ("none", "low", "high", "max"))
    assert len(returned_models) == 1, "the exception must be detected AFTER builder return"
    assert returned_models[0].requires_reasoning_echo is True
    assert returned_models[0].reasoning_efforts == ("none", "low", "high", "max")


def _unrecognised_thinking_route() -> ModelSpec:
    """A thinking-mode route the family table has not learned yet.

    The reachable shape for the echo-fill recovery: ``_DEEPSEEK_THINKING_MODELS``
    covers ``deepseek-(flash|v4)``, so the NEXT generation id -- and any
    rebranded or relayed endpoint serving these weights under another name --
    derives ``requires_reasoning_echo`` False while running the same validator.
    That is what the capability's own docstring calls a prediction, and a
    prediction that is wrong must not turn a recoverable refusal into a dead
    turn. (The other way in is a spec that STATES the flag off, which is what
    the probe does; this one is what production can still do by accident.)

    The ladder is set explicitly because that table has not learned this id
    either, and the first test needs a retreat to be AVAILABLE while proving the
    fill is chosen instead. The guard is not decoration: if the family rule ever
    learns this id the helper stops representing what it says it does, and a
    silent pass would hide that the recovery had stopped being exercised.
    """
    model = ModelSpec(
        provider="deepseek",
        model_id="deepseek-v5-flash",
        reasoning_efforts=("none", "low", "high", "max"),
        reasoning_effort="high",
    )
    assert model.requires_reasoning_echo is False, "the family rule learned this id"
    return model


@pytest.mark.asyncio
async def test_reasoning_echo_refusal_retries_once_with_thinking_disabled():
    """The refusal is recoverable: retry the turn with thinking off, and say so.

    The user is losing the model's reasoning for the rest of the run, which is a
    real degradation and must be visible rather than inferred from a quieter
    answer.
    """
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR)],
            [StreamTextDelta(delta="recovered"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=_echo_model()), None
    ):
        events.append(event)

    assert len(stream.requests) == 2
    assert stream.requests[0].model.reasoning_effort == "high"
    assert stream.requests[1].model.reasoning_effort == "none"
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any("thinking disabled" in n.text for n in notices)
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and not end.aborted and end.error is None
    # The refused turn carried nothing the user read, so it must not reach the
    # retry's history: the next request re-sends the conversation that failed.
    assert all(
        not (m.role == "assistant" and not m.text and not m.tool_calls)
        for m in context.messages
        if isinstance(m, Message)
    )


@pytest.mark.asyncio
async def test_reasoning_echo_refusal_is_retried_once_and_then_surfaces():
    """Retries are bounded at one, and a second refusal ends with the provider's
    own words rather than looping."""
    stream = ScriptedStream(
        [[StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR)]] * 2
    )
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=_echo_model()), None
    ):
        events.append(event)

    assert len(stream.requests) == 2
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is not None and "reasoning_content" in end.error


@pytest.mark.asyncio
async def test_reasoning_echo_recovery_never_replays_output_the_user_read():
    """Only a turn with nothing SHOWN may be replayed.

    A provider that emitted content before failing has already been read; a
    retry would show it twice, so the loop ends the run with the failure.
    """
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="partial answer"),
                StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR),
            ]
        ]
    )
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=_echo_model()), None
    ):
        events.append(event)

    assert len(stream.requests) == 1
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is not None and "reasoning_content" in end.error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        # The echo is already in force, so the FILL has nothing to add and the
        # only remaining lever is the retreat -- which this ladder lacks.
        ModelSpec(
            provider="test",
            model_id="m",
            reasoning_efforts=("low", "medium", "high"),
            reasoning_effort="high",
            requires_reasoning_echo=True,
        ),
        _echo_model("none"),  # already off: the retry could not change the body
    ],
)
async def test_reasoning_echo_recovery_needs_a_rung_to_retreat_to(model):
    """With no thinking-off rung there is nothing to retry, so the turn ends.

    The rung is the precondition, not the capability: a model that cannot turn
    thinking off would spend a call to be told the same thing.

    Both cases pin the RETREAT's precondition on a spec whose echo is already
    in force, which is what isolates it from the fill above: an echo-less spec
    would spend its fill retry first (that ordering is pinned by its own test),
    and the no-rung case would then never be reached.
    """
    stream = ScriptedStream([[StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR)]])
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=model), None
    ):
        events.append(event)

    assert len(stream.requests) == 1
    assert not [e for e in events if isinstance(e, NoticeEvent) and "thinking disabled" in e.text]
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is not None and "reasoning_content" in end.error


@pytest.mark.asyncio
async def test_an_echo_less_spec_fills_the_echo_before_giving_anything_up():
    """The benign recovery is spent FIRST, and at the SAME effort.

    A spec reaching the wire without the echo is what the provider refuses, and
    the fill is the one recovery that costs the user nothing: same route, same
    effort, same thinking mode, one short placeholder per blank assistant turn.
    The retreat below costs the model its reasoning for the rest of the run, so
    it must not be the first thing tried when a cheaper, measured answer exists.
    """
    model = _unrecognised_thinking_route()
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR)],
            [StreamTextDelta(delta="recovered"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=model), None
    ):
        events.append(event)

    assert len(stream.requests) == 2
    assert stream.requests[0].model.requires_reasoning_echo is False, "what was refused"
    assert stream.requests[1].model.requires_reasoning_echo is True, "the fill"
    assert stream.requests[1].model.reasoning_effort == "high", "same effort, not a retreat"
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any("echo" in n.text for n in notices)
    assert not any("thinking disabled" in n.text for n in notices)
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is None


@pytest.mark.asyncio
async def test_the_fill_and_the_retreat_are_each_spent_once_and_then_it_surfaces():
    """Two separate budgets, bounded, and the provider's own error is the end.

    They are separate on purpose: the fill answers exactly one failure mode (a
    request that went out without its echo) and the retreat answers the one that
    is left (a route that refuses even with the echo, or refuses for a second
    reason). Sharing one counter would spend the only retreat on the fill, and a
    fresh budget per turn would re-buy the same diagnosis every turn.

    Three calls and no fourth: the scripted stream has no fourth turn, so a
    recovery that looped would raise rather than pass.
    """
    model = _unrecognised_thinking_route()
    refusal = [StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR)]
    stream = ScriptedStream([list(refusal), list(refusal), list(refusal)])
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=model), None
    ):
        events.append(event)

    assert len(stream.requests) == 3
    assert stream.requests[1].model.requires_reasoning_echo is True
    assert stream.requests[1].model.reasoning_effort == "high"
    assert stream.requests[2].model.reasoning_effort == "none"
    notices = [n.text for n in events if isinstance(n, NoticeEvent)]
    assert any("echo" in text for text in notices)
    assert any("thinking disabled" in text for text in notices)
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is not None and "reasoning_content" in end.error


@pytest.mark.asyncio
async def test_the_echo_fill_is_not_spent_once_the_user_has_read_something():
    """A turn the user has already seen may not be replayed, however cheap it is.

    A 400 arrives before the first byte, so a refusal never reaches this state
    in practice; the gate is what keeps the recovery from ever rewriting a turn
    whose output is on screen.
    """
    model = _unrecognised_thinking_route()
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="half an answer"),
                StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR),
            ]
        ]
    )
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=model), None
    ):
        events.append(event)

    assert len(stream.requests) == 1
    assert not [e for e in events if isinstance(e, NoticeEvent) and "echo" in e.text]
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is not None


@pytest.mark.asyncio
async def test_the_refusals_own_words_fill_the_echo_on_a_route_the_capability_missed():
    """A route whose spec lacks the capability is recovered by FILLING the echo.

    The capability is a prediction about which routes run DeepSeek's
    thinking-mode validator, and it CAN be wrong: an aggregator load-balances
    one model across many endpoints, only one of which runs that validator, so
    the refusal can arrive on a spec that never got the bit -- and a spec built
    outside the derivation used to lose the bit outright. The provider's own
    wording is the direct evidence that this request lost the echo; treating the
    prediction as authoritative over it is what turned a recoverable refusal
    into a dead turn recorded as an unclassified
    ``unknown: invalid request (HTTP 400)`` incident.

    What this buys over the retreat that used to be the only answer here: the
    request goes back out at the SAME effort with the same thinking mode. The
    user loses nothing but the extra call, where the retreat below costs the
    model its reasoning for the rest of the run.

    The spec is DERIVED, deliberately, so the test states the configuration
    production actually builds rather than a hand-made one.
    """
    from local_operator.model.configure import build_model_spec

    missed_route = build_model_spec("openrouter", "openai/gpt-5.2")
    assert missed_route.requires_reasoning_echo is False, "the missed bit this covers"
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR)],
            [StreamTextDelta(delta="recovered"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=missed_route), None
    ):
        events.append(event)

    assert len(stream.requests) == 2
    # The fill, and ONLY the fill: the effort did not move.
    assert stream.requests[1].model.requires_reasoning_echo is True
    assert stream.requests[1].model.reasoning_effort == missed_route.reasoning_effort
    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any("echo" in n.text for n in notices)
    assert not any("thinking disabled" in n.text for n in notices)
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is None


@pytest.mark.asyncio
async def test_the_aggregator_deepseek_route_has_no_rung_and_still_ends_the_turn(monkeypatch):
    """No retreat is possible when this explicit catalogue scenario lacks none.

    The real builder still derives the aggregator's echo capability. The ladder
    is deliberately a fixed scenario, NOT a claim that the current/live route
    lacks none: catalogue enrichment and warm listing memos can advertise it.
    """
    aggregator = _fixed_aggregator_echo_model(monkeypatch, ("low", "high", "max"))
    assert "none" not in aggregator.reasoning_efforts, "the missing rung this case pins"
    stream = ScriptedStream([[StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR)]])
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=aggregator), None
    ):
        events.append(event)

    assert len(stream.requests) == 1
    assert not [e for e in events if isinstance(e, NoticeEvent) and "thinking disabled" in e.text]
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is not None and "reasoning_content" in end.error


@pytest.mark.asyncio
async def test_the_aggregator_deepseek_route_with_a_none_rung_can_retreat(monkeypatch):
    """A none-advertising catalogue input enables retreat on the same real route.

    This independently pins the supported none/low/high/max shape reported by
    CI without fetching or declaring a particular live catalogue snapshot.
    """
    aggregator = _fixed_aggregator_echo_model(monkeypatch, ("none", "low", "high", "max"))
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="error", error=_REASONING_ECHO_ERROR)],
            [StreamTextDelta(delta="recovered"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], LoopContext(), make_config(stream, model=aggregator), None
    ):
        events.append(event)

    assert len(stream.requests) == 2
    # None is the aggregator's unseeded default, not the explicit off rung.
    assert stream.requests[0].model.reasoning_effort != "none", "start with thinking not off"
    assert stream.requests[-1].model.reasoning_effort == "none"
    assert sum(isinstance(e, NoticeEvent) and "thinking disabled" in e.text for e in events) == 1
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and not end.aborted and end.error is None


@pytest.mark.asyncio
async def test_only_half_the_wording_is_not_the_condition():
    """``reasoning_content`` alone is a field name every DeepSeek-shaped error
    mentions; matching it alone would disable thinking on unrelated failures."""
    stream = ScriptedStream(
        [
            [
                StreamEndEvent(
                    stop_reason="error",
                    error="invalid request (HTTP 400): unsupported key reasoning_content",
                )
            ]
        ]
    )
    context = LoopContext()
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, model=_echo_model()), None
    ):
        events.append(event)

    assert len(stream.requests) == 1
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is not None


@pytest.mark.asyncio
async def test_an_input_refusal_recovery_is_narrated_and_rides_the_transcript():
    """A recovered refusal means the turn ran on a NARROWED request: say so.

    The failover walk records the degradation on the end event's payload (the
    durable trace); the loop's job is the visible half -- one warning notice --
    and keeping the payload on the message so a reader of the transcript can
    see the model reasoned over less than the caller built. A silent
    degradation would be worse than either.
    """
    stream = ScriptedStream(
        [
            [
                StreamTextDelta(delta="continued"),
                StreamEndEvent(
                    stop_reason="stop",
                    provider_payload={
                        "input_refusal_recovery": {
                            "degradations": [
                                "screenshots_removed",
                                "older_observations_removed",
                            ]
                        }
                    },
                ),
            ]
        ]
    )
    context = LoopContext()
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    notices = [e for e in events if isinstance(e, NoticeEvent)]
    assert any(
        "inappropriate input content" in n.text
        and "(screenshots omitted, then older observations removed)" in n.text
        for n in notices
    )
    # The durable record reaches the transcript message, not just the wire.
    assistant = [m for m in context.messages if isinstance(m, Message)][-1]
    assert assistant.provider_payload == {
        "input_refusal_recovery": {
            "degradations": ["screenshots_removed", "older_observations_removed"]
        }
    }
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is None


@pytest.mark.asyncio
async def test_an_ordinary_turn_shows_no_recovery_notice():
    """No payload key, no notice, no bookkeeping: the happy path is untouched."""
    stream = ScriptedStream([[StreamTextDelta(delta="hi"), StreamEndEvent(stop_reason="stop")]])
    context = LoopContext()
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    assert not [e for e in events if isinstance(e, NoticeEvent)]
    assistant = [m for m in context.messages if isinstance(m, Message)][-1]
    assert assistant.provider_payload is None


@pytest.mark.asyncio
async def test_a_conversation_continued_on_an_aggregator_route_echoes_reasoning():
    """The failing path, end to end against a server that ENFORCES the rule.

    This is the shape the operator's sessions died on: ``deepseek/deepseek-flash``
    failed over (or was switched) onto the aggregator's route to the same
    weights, where the capability used to be off, so a history carrying one
    assistant turn with nothing recorded went out with a blank echo and came
    back as ``unknown: invalid request (HTTP 400)``. The stub here implements the
    refusal itself -- any assistant turn without a non-blank
    ``reasoning_content`` draws the provider's own 400 -- so a regression is a
    FAILED REQUEST rather than an assertion about a body nobody sent.

    The spec is DERIVED (``build_model_spec``), not hand-built, because the
    derivation is half of what this covers: a spec with the capability set by
    hand would pass even if the registry had gone back to keying it on the
    hosting.
    """
    from local_operator.model.configure import build_model_spec
    from local_operator.providers.clients import OpenAICompatClient

    class _EnforcingServer:
        def __init__(self) -> None:
            self.bodies: list[dict[str, Any]] = []
            self.refusals = 0

        def __call__(self, request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.bodies.append(body)
            blank = [
                entry
                for entry in body.get("messages", [])
                if entry.get("role") == "assistant"
                and not str(entry.get("reasoning_content") or "").strip()
            ]
            if blank:
                # The provider's OWN words, verbatim: the sentence the
                # operator's incidents carry.
                self.refusals += 1
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": (
                                "The `reasoning_content` in the thinking mode must be "
                                "passed back to the API."
                            )
                        }
                    },
                )
            payloads: list[dict[str, Any] | str] = [
                {"id": "cmpl", "choices": [{"delta": {"content": "summarised"}, "index": 0}]},
                {
                    "id": "cmpl",
                    "choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}],
                },
                {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 2}},
            ]
            lines = [
                f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n"
                for payload in payloads
            ]
            lines.append("data: [DONE]\n\n")
            return httpx.Response(
                200,
                content="".join(lines).encode(),
                headers={"content-type": "text/event-stream"},
            )

    server = _EnforcingServer()
    spec = build_model_spec("openrouter", "deepseek/deepseek-v4.1-flash")
    assert spec.requires_reasoning_echo is True, "the derivation this test covers"
    client = OpenAICompatClient(
        spec.base_url or "https://openrouter.ai/api/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
    )

    def stream_fn(request: ChatRequest, signal: AbortSignal | None):
        return client.stream(request, "sk-test")

    # A history rebuilt from a transcript that carried no reasoning on one of
    # its assistant turns -- the state every one of those sessions was in.
    context = LoopContext(
        system_blocks=["Stable"],
        tools=[],
        messages=[
            Message.user("inspect a"),
            Message.assistant("", tool_calls=[ToolCall(id="call_a", name="inspect", arguments={})]),
            Message(role="tool", tool_call_id="call_a", content=[TextContent(text="found")]),
        ],
    )
    events = []
    async for event in AgentLoop().run(
        [Message.user("now summarise")], context, make_config(stream_fn, model=spec), None
    ):
        events.append(event)

    # The server refused nothing: every assistant turn it received echoed.
    assert server.refusals == 0
    assistants = [
        entry for entry in server.bodies[0]["messages"] if entry.get("role") == "assistant"
    ]
    assert assistants
    assert all(str(entry["reasoning_content"]).strip() for entry in assistants)
    # And the turn finished on the stub's reply rather than surfacing a refusal.
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is None and not end.aborted
    replies = [
        event.message.text
        for event in events
        if isinstance(event, TurnEndEvent) and isinstance(event.message, Message)
    ]
    assert "summarised" in replies


@pytest.mark.asyncio
async def test_a_parent_note_does_not_spend_the_todo_budget():
    """Parent notes plus a still-moving todo list must not end the run.

    RC1. The counter at the outer-loop yield boundary used to be RUN-SCOPED and
    shared by three unrelated producers (steering, asides, follow-ups), so a
    chatty parent spent a child's todo allowance: nine re-entries of ANY kind
    ended the turn on a BARE ``AgentEndEvent`` that every reader takes as a
    completed answer. Here a parent speaks five times while the child's todo
    list keeps MOVING (a fresh reminder every call, which is what the real
    ``Session._todo_continuation`` requires to fire at all), so the combined
    re-entry count passes eight while neither producer is anywhere near its own
    budget.

    The producer split is the discriminating property: on the parent commit the
    shared counter trips on the ninth re-entry and the run ends there; with
    per-producer budgets the run continues while the list moves.
    """
    follow_calls = 0

    async def get_follow_ups():
        nonlocal follow_calls
        follow_calls += 1
        if follow_calls > 12:
            return []
        return [
            CustomMessage(
                custom_type=TODO_REMINDER_MESSAGE_TYPE,
                attribution="system",
                details={
                    "text": f"<system-reminder>still open: item {follow_calls}</system-reminder>"
                },
            )
        ]

    # Fires at the YIELD boundary only. The inner loop's own inflight drain
    # consumes asides too, so a producer that answers every call would never
    # reach the outer guard at all — answering the even calls lands one note per
    # outer pass, which is the boundary the counter lives on.
    aside_calls = 0

    async def get_asides():
        nonlocal aside_calls
        aside_calls += 1
        if aside_calls % 2 == 0 and aside_calls <= 10:
            return [Message.user(f"parent note {aside_calls // 2}")]
        return []

    turns: list[list[StreamEvent]] = [
        [StreamTextDelta(delta=f"t{i}"), StreamEndEvent(stop_reason="stop")] for i in range(40)
    ]
    stream = ScriptedStream(turns)
    context = LoopContext(tools=[])
    config = make_config(
        stream,
        convert_to_llm=lambda messages: [m for m in messages if isinstance(m, Message)],
        get_aside_messages=get_asides,
        get_follow_up_messages=get_follow_ups,
    )

    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, None):
        events.append(event)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    # Not cut off, and not ended by an error...
    assert end.cut_off_cause == "", f"run was cut off: {end.cut_off_cause!r}"
    assert end.error is None, end.error
    # ...and the run did the WHOLE job. The five parent notes plus the twelve
    # moving todo reminders are thirteen re-entries, and the shared counter
    # tripped on the ninth: the parent commit ends here at NINE requests on a
    # BARE end, so this count is the discriminating assertion.
    assert len(stream.requests) == 13, len(stream.requests)
    assert follow_calls == 13, follow_calls  # the moving list ran to exhaustion


@pytest.mark.asyncio
async def test_the_aside_budget_still_bounds_a_runaway_parent():
    """A parent that never stops must end the run NAMED, not bare.

    The negative arm of the split: per-producer budgets are still budgets. A
    parent speaking faster than the child consumes is the runaway the guard
    exists for, and the end it produces must be involuntary AND named — the bare
    ``AgentEndEvent`` it used to be reads as a completed answer, which is the
    other half of the defect.
    """
    aside_calls = 0

    async def get_asides():
        nonlocal aside_calls
        aside_calls += 1
        # One note per outer pass; see the sibling test on why the even calls.
        return [Message.user(f"note {aside_calls // 2}")] if aside_calls % 2 == 0 else []

    turns: list[list[StreamEvent]] = [
        [StreamTextDelta(delta=f"t{i}"), StreamEndEvent(stop_reason="stop")] for i in range(30)
    ]
    stream = ScriptedStream(turns)
    context = LoopContext(tools=[])
    config = make_config(stream, get_aside_messages=get_asides)

    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, None):
        events.append(event)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.cut_off_cause == "continuation-limit", end.cut_off_cause
    assert end.aborted is True
    # The loop stamps the TOKEN and the involuntariness; the rendered sentence
    # is the classifier's (``Session._classify_cut_off`` — see
    # ``tests/unit/session/test_cut_off_turns.py``), which is the same
    # one-writer-per-fact split every other cut-off arm uses.
    assert end.cut_off == ""
    # Exactly one increment past the budget: the guard fires on the (N+1)th.
    assert len(stream.requests) == config.max_paused_turn_continuations + 1


@pytest.mark.asyncio
async def test_a_clean_completion_carries_no_cut_off():
    """The other negative arm: a normal end must stay bare.

    A fix that stamped a cause on every end would pass "a cause is present"
    while making every completion read as a cut-off, so the clean path is
    pinned here.
    """
    stream = ScriptedStream([[StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]])
    context = LoopContext(tools=[])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.cut_off_cause == ""
    assert end.cut_off == ""
    assert not end.aborted


def test_the_continuation_limit_cause_is_a_named_involuntary_token():
    """Why the loop's new end reads as a CUT-OFF everywhere for free.

    The loop stamps a token; the VOCABULARY decides whether every existing
    surface already renders it (the attention outcome, the roster, the panel
    row). A token missing from ``CUT_OFF_CAUSES`` — or one that landed in the
    deliberate half — would leave the new end invisible on the surfaces this
    change exists to fix, so the classification is pinned rather than assumed.
    """
    from local_operator.incidents import (
        CONTINUATION_LIMIT_CAUSE,
        is_cut_off_cause,
        is_deliberate_cause,
        render_cut_off_reason,
    )

    assert CONTINUATION_LIMIT_CAUSE == "continuation-limit"
    assert is_cut_off_cause(CONTINUATION_LIMIT_CAUSE)
    assert not is_deliberate_cause(CONTINUATION_LIMIT_CAUSE)
    assert render_cut_off_reason(CONTINUATION_LIMIT_CAUSE)


@pytest.mark.asyncio
async def test_a_mixed_batch_charges_the_follow_up_budget_not_the_aside_one():
    """A note arriving WITH a still-moving todo list must not cut the run.

    Reviewer MAJOR-1 (round 1), and the regression that made the first cut of
    the fix wrong: the collector appends steering, then asides, then follow-ups,
    so a boundary carrying an ASIDE *and* a follow-up was charged to whichever
    producer was first — the bounded 8-budget — and a parent's hub note could
    spend the allowance a child's own moving todo list needs. The charge must
    follow the producer whose budget actually bounds the re-entry: a follow-up
    in the batch WINS.

    WHY THE NOTE IS DEPOSITED IN ``on_before_yield``. A round-2 review proved an
    earlier version of this test was BLIND to the rule it claims to pin: an
    aside returned directly by ``get_aside_messages`` is eaten by the INNER
    loop's inflight drain (``_collect_inflight_injections``), so the run never
    reaches the OUTER-loop yield boundary the charge rule lives on — the old
    test passed with the charge reverted. ``on_before_yield`` runs at that
    boundary (``loop.py``, between ``before_yield`` and the collector), which is
    also where a real parent's hub note lands, so the note is charged to a
    producer budget and the rule is actually exercised. Measured on the pre-fix
    head this cut off on the aside budget; on this head it runs on.
    """

    class FreshReminder:
        """A follow-up whose fingerprint changes every call, like a moving list."""

        def __init__(self) -> None:
            self.n = 0

        async def __call__(self) -> list[Any]:
            self.n += 1
            return [
                CustomMessage(
                    custom_type=TODO_REMINDER_MESSAGE_TYPE,
                    attribution="system",
                    details={
                        "text": f"<system-reminder>still open: step {self.n}</system-reminder>"
                    },
                )
            ]

    reminder = FreshReminder()
    notes = {"n": 0}

    pending_notes: list[Any] = []

    def deposit_note() -> None:
        # A parent's hub note, staged so the ASIDE producer returns it at the
        # NEXT yield boundary. Depositing it into ``context.messages`` would not
        # work (the collector reads the producers, not the context), and
        # returning it from ``get_aside_messages`` on its own is eaten by the
        # inner loop's inflight drain before the guard is reached — which is
        # exactly why the first version of this test was blind to the rule.
        notes["n"] += 1
        pending_notes.append(lambda: Message.user(f"parent asks: how is it going? ({notes['n']})"))

    async def get_asides():
        items, pending_notes[:] = list(pending_notes), []
        return items

    def convert(messages):
        out = []
        for message in messages:
            if isinstance(message, Message):
                out.append(message)
            elif getattr(message, "custom_type", None) == TODO_REMINDER_MESSAGE_TYPE:
                out.append(Message.user(message.details["text"]))
        return out

    stream = ScriptedStream(
        [[StreamTextDelta(delta="working"), StreamEndEvent(stop_reason="stop")] for _ in range(24)]
    )
    context = LoopContext(tools=[])
    config = make_config(
        stream,
        convert_to_llm=convert,
        on_before_yield=deposit_note,
        get_aside_messages=get_asides,
        get_follow_up_messages=reminder,
    )

    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, None):
        events.append(event)

    # The run went past the aside budget: the fix charged the follow-up budget.
    assert notes["n"] > 8, "the note producer never fired at the yield boundary"
    assert len(stream.requests) > 8
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert getattr(end, "cut_off_cause", "") != "continuation-limit"


@pytest.mark.asyncio
async def test_a_runaway_follow_up_still_ends_the_run_as_a_named_cut_off():
    """The other arm: a producer that never stops is still bounded, and NAMED.

    The anti-runaway guard is why the budget exists at all; per-producer budgets
    must not remove it, and the follow-up producer now carries its OWN (larger)
    budget, so its bound has to be pinned independently of the shared one
    (review minor: the 8->64 change was verified by hand but had no test). A
    follow-up that reports progress on EVERY yield — a fresh fingerprint, as a
    genuinely moving todo list does — is bounded by
    ``max_follow_up_continuations``, and the end is an involuntary, NAMED cut-off
    (``aborted=True`` + ``CONTINUATION_LIMIT_CAUSE``), never the bare success it
    used to be, which every surface read as a completed answer.
    """
    from local_operator.incidents import CONTINUATION_LIMIT_CAUSE

    counter = {"n": 0}

    async def get_follow_ups():
        counter["n"] += 1
        return [
            CustomMessage(
                custom_type=TODO_REMINDER_MESSAGE_TYPE,
                attribution="system",
                details={
                    "text": f"<system-reminder>still open: step {counter['n']}</system-reminder>"
                },
            )
        ]

    def convert(messages):
        out = []
        for message in messages:
            if isinstance(message, Message):
                out.append(message)
            elif getattr(message, "custom_type", None) == TODO_REMINDER_MESSAGE_TYPE:
                out.append(Message.user(message.details["text"]))
        return out

    stream = ScriptedStream(
        [[StreamTextDelta(delta="working"), StreamEndEvent(stop_reason="stop")] for _ in range(30)]
    )
    context = LoopContext(tools=[])
    config = make_config(
        stream,
        convert_to_llm=convert,
        get_follow_up_messages=get_follow_ups,
        max_follow_up_continuations=3,
    )

    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, None):
        events.append(event)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.cut_off_cause == CONTINUATION_LIMIT_CAUSE
    assert end.aborted is True
    # Bounded: the guard fired rather than the pipeline spinning to the cap.
    assert len(stream.requests) <= 6


# --- continuation limits count re-entries that did no work ------------------


class YieldProducers:
    """Scripted producers that re-enter a run at its YIELD boundary.

    ``script`` lists one ``(source, tool)`` per re-entry. The message arrives at
    the yield, then the model answers it with one call to ``tool`` (none when
    empty) and a closing sentence. Steering and asides are also polled between
    model steps, which charges no budget, so they are only handed over on the
    second poll after a model step: the first is the in-flight one. Each yield
    delivers one message, so two producers never share a re-entry.
    """

    def __init__(self, script: list[tuple[str, str]]) -> None:
        self.script = script
        self.sent: list[str] = []
        turns: list[list[StreamEvent]] = [self._say("start")]
        for n, (_source, tool) in enumerate(script):
            if tool:
                call = tool_call_delta(0, id=f"c{n}", name=tool, args=json.dumps({"n": n}))
                turns.append([call, StreamEndEvent(stop_reason="toolUse")])
            turns.append(self._say(f"done {n}"))
        self.stream = ScriptedStream(turns)
        self._turns = turns
        self._polls: dict[tuple[str, int], int] = {}
        self._sent_at = 0  # the model step the latest message followed

    @staticmethod
    def _say(text: str) -> list[StreamEvent]:
        return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]

    def _producer(self, source: str):
        async def poll() -> list[Message]:
            step = len(self.stream.requests)
            self._polls[source, step] = polls = self._polls.get((source, step), 0) + 1
            spoke = step > 0 and isinstance(self._turns[step - 1][0], StreamTextDelta)
            due = len(self.sent) < len(self.script) and self.script[len(self.sent)][0] == source
            if not spoke or not due or self._sent_at == step:
                return []
            if source != "follow-up" and polls != 2:
                return []
            self._sent_at = step
            self.sent.append(f"{source} message {len(self.sent)}")
            return [Message.user(self.sent[-1])]

        return poll

    async def run(self, **config: Any) -> AgentEndEvent:
        self.executed: list[str] = []
        context = LoopContext(tools=[echo_tool(self.executed), echo_tool(self.executed, "todo")])
        loop_config = make_config(
            self.stream,
            get_steering_messages=self._producer("steering"),
            get_aside_messages=self._producer("aside"),
            get_follow_up_messages=self._producer("follow-up"),
            **config,
        )
        last: Any = None
        async for event in AgentLoop().run([Message.user("go")], context, loop_config, None):
            last = event
        assert isinstance(last, AgentEndEvent)
        return last

    def delivered(self) -> list[str]:
        """The producers' messages the model was shown, in order."""
        return [m.text for m in self.stream.requests[-1].messages if m.text in self.sent]


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "count"), [("steering", 20), ("aside", 20), ("follow-up", 80)])
async def test_reentries_that_do_work_never_reach_the_continuation_limit(
    source: str, count: int
) -> None:
    """A long healthy run: more re-entries than the limit, each doing real work.

    The limits used to be lifetime totals, so the 9th note (or 65th reminder) of
    a run that had worked for days ended it and discarded that message.
    """
    producers = YieldProducers([(source, "echo")] * count)
    end = await producers.run()

    assert (end.cut_off_cause, end.aborted, end.error) == ("", False, None)
    assert producers.executed == ["echo"] * count
    assert len(producers.sent) == count
    assert producers.delivered() == producers.sent


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["", "todo", "missing"])
@pytest.mark.parametrize(("source", "limit"), [("aside", 8), ("follow-up", 64)])
async def test_reentries_without_work_still_stop_at_the_same_limit(
    source: str, limit: int, tool: str
) -> None:
    """Prose, todo bookkeeping and calls that never ran are not work."""
    # ``missing`` alternates with prose: unchanged failing batches have a guard
    # of their own, which must not be what ends this run.
    script = [(source, tool if n % 2 else "") for n in range(limit + 5)]
    producers = YieldProducers(script)
    end = await producers.run()

    assert (end.cut_off_cause, end.aborted) == ("continuation-limit", True)
    assert len(producers.sent) == limit + 1  # the one past the limit is dropped
    assert producers.delivered() == producers.sent[:limit]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["steering", "aside"])
async def test_a_message_that_ends_an_idle_wait_is_not_a_runaway(source: str) -> None:
    """A turn held open for an hour takes any number of messages, but the limit is
    whole again once the waiting is over (PR #5654 round 4, M6)."""
    waits = 20
    producers = YieldProducers([(source, "")] * (waits + 12))
    yields = 0

    async def held() -> str | None:
        nonlocal yields
        yields += 1
        return "waited" if yields <= waits else None

    end = await producers.run(on_before_yield=held)

    limit = LoopConfig.model_fields["max_paused_turn_continuations"].default
    assert (end.cut_off_cause, end.aborted) == ("continuation-limit", True)
    assert producers.delivered() == producers.sent[: waits + limit]
    assert len(producers.sent) == waits + limit + 1


@pytest.mark.asyncio
async def test_one_producers_work_does_not_hide_anothers_runaway() -> None:
    """Asides that kept the run working buy a runaway follow-up nothing extra,
    and re-entering in between does not reset the other producer's count."""
    worked = [("aside", "echo")] * 20
    producers = YieldProducers([*worked, *[("follow-up", "")] * 10])
    end = await producers.run(max_follow_up_continuations=3)
    assert end.cut_off_cause == "continuation-limit"
    assert len(producers.sent) == len(worked) + 4

    interleaved = [("aside", ""), ("follow-up", "")] * 20
    producers = YieldProducers([*worked, *interleaved])
    end = await producers.run()
    assert end.cut_off_cause == "continuation-limit"
    # The first of these asides still follows work; the ninth in a row trips.
    assert producers.sent[-1].startswith("aside")
    assert sum(m.startswith("aside") for m in producers.sent) == len(worked) + 9


# --- final-response output contract -----------------------------------------


@pytest.mark.asyncio
async def test_attaching_cited_photos_invalidates_the_wire_byte_memo(monkeypatch) -> None:
    """A photo appended after an await must not leave the pre-photo size cached."""
    from local_operator.compaction import tokens as tokens_module
    from local_operator.compaction.tokens import estimate_wire_bytes
    from local_operator.harness import source_photos

    tokens_module.clear_estimate_cache()
    assistant = Message(
        role="assistant",
        content=[TextContent(text="see the note")],
        id="wire-memo-photo-attach",
        stop_reason="stop",
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    before = estimate_wire_bytes([assistant])
    monkeypatch.setattr(
        source_photos, "cited_photos", lambda text, candidates: [TextContent(text="p" * 700)]
    )
    try:
        verdict = await loop_module._attach_cited_photos(assistant, assistant, {}, None)
        assert verdict is None
        after = estimate_wire_bytes([assistant])
        assert after > before
        assert after == tokens_module._compute_message_wire_bytes(assistant, utf8_text=False)
    finally:
        tokens_module.clear_estimate_cache()


def _good_reply(text: str = '{"ok": true}') -> list[StreamEvent]:
    return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]


def _bad_reply(text: str = "this is not json") -> list[StreamEvent]:
    return [StreamTextDelta(delta=text), StreamEndEvent(stop_reason="stop")]


@pytest.mark.asyncio
async def test_final_response_gate_passes_on_the_first_attempt() -> None:
    from local_operator.output_contract import OutputContract

    stream = ScriptedStream([_good_reply()])
    context = LoopContext(tools=[])
    config = make_config(stream, final_response_gate=OutputContract(format="json"))

    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, None):
        events.append(event)

    validations = [e for e in events if e.type == "output_validation"]
    assert len(validations) == 1
    assert validations[0].ok is True
    assert validations[0].attempt == 1
    assert validations[0].max_attempts == 3
    assert validations[0].payload_text == '{"ok": true}'
    assert validations[0].exhausted is False
    assert len(stream.requests) == 1  # no extra model step on success
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is None and end.aborted is False


@pytest.mark.asyncio
async def test_no_gate_emits_no_output_validation_events() -> None:
    """The byte-identical default: no contract, no events, no retry."""
    stream = ScriptedStream([_good_reply("plain prose, no contract")])
    context = LoopContext(tools=[])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    assert not [e for e in events if e.type == "output_validation"]
    assert len(stream.requests) == 1


@pytest.mark.asyncio
async def test_final_response_gate_retries_inside_the_same_turn() -> None:
    """One rejected answer becomes ONE MORE MODEL STEP, not a second run:
    the retry is a visible, persisted user message on the wire."""
    from local_operator.output_contract import OutputContract

    stream = ScriptedStream([_bad_reply(), _good_reply()])
    context = LoopContext(tools=[])
    config = make_config(stream, final_response_gate=OutputContract(format="json"))

    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, None):
        events.append(event)

    validations = [e for e in events if e.type == "output_validation"]
    assert [(v.attempt, v.ok, v.exhausted) for v in validations] == [
        (1, False, False),
        (2, True, False),
    ]
    assert len(stream.requests) == 2
    last = context.messages[-1]
    assert isinstance(last, Message)
    assert last.text == '{"ok": true}'
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is None
    # Persisted shape: assistant, the retry notice, the answering assistant.
    # Narrow to ``Message``: ``AgentMessage`` is the union with the
    # host-authored ``CustomMessage``, and this path must produce plain rows.
    rows = [row for row in end.messages if isinstance(row, Message)]
    assert len(rows) == len(end.messages) == 3
    assert [row.role for row in rows] == ["assistant", "user", "assistant"]
    retry = rows[1]
    assert retry.text.startswith("Harness output check: ")
    assert "The required output format is json." in retry.text
    assert "(attempt 2 of 3)" in retry.text
    # And the retry rode the NEXT provider request.
    wire = [
        m.text for m in stream.requests[1].messages if isinstance(m, Message) and m.role == "user"
    ]
    assert any(text.startswith("Harness output check: ") for text in wire)


@pytest.mark.asyncio
async def test_final_response_gate_exhaustion_fails_the_turn() -> None:
    from local_operator.output_contract import OutputContract

    stream = ScriptedStream([_bad_reply(), _bad_reply(), _bad_reply()])
    context = LoopContext(tools=[])
    config = make_config(stream, final_response_gate=OutputContract(format="json"))

    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, None):
        events.append(event)

    validations = [e for e in events if e.type == "output_validation"]
    assert len(validations) == 3
    assert [v.attempt for v in validations] == [1, 2, 3]
    assert validations[-1].exhausted is True
    assert validations[-1].ok is False
    assert len(stream.requests) == 3  # the budget is 1 + retries; no fourth call
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is False
    assert end.error is not None
    assert end.error.startswith(
        "final response did not satisfy the output contract (json) after 3 attempts: "
    )
    # Exactly one terminal event per run, contract or not.
    assert [e.type for e in events].count("agent_end") == 1


@pytest.mark.asyncio
async def test_final_response_gate_ignores_non_clean_exits() -> None:
    """An aborted run fails for its own reason; the gate never masks it and
    never fires (no final response exists)."""
    from local_operator.output_contract import OutputContract

    abort = AbortSignal()

    class _AbortingStream:
        def __call__(self, request, signal):
            abort.abort("stopped")

            async def gen():
                yield StreamTextDelta(delta="partial")

            return gen()

    context = LoopContext(tools=[])
    config = make_config(_AbortingStream(), final_response_gate=OutputContract(format="json"))
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, config, abort):
        events.append(event)

    assert not [e for e in events if e.type == "output_validation"]
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True


# ---------------------------------------------------------------------------
# Nameless tool calls (incident 2026-09-29): dropped at assembly, model re-asked
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_nameless_tool_call_cannot_kill_the_run():
    """Live defect: a tool call whose name fragment never arrived was assembled
    with name "" and kept. It executed as an unknown tool, and the NEXT request
    replayed the row, which a strict provider refused as a whole body (HTTP 400
    ``tool_calls[0].function.name must be a non-empty string``). That refusal is
    non-retryable and ended a 44-step run as ``stop_reason: error`` with no
    finish. The call must now be dropped where it enters the transcript, the
    model re-asked once, and the run must complete."""
    executed: list[str] = []

    class ValidatingStream(ScriptedStream):
        """A provider that validates the body the way the live one did: one
        nameless call in the history refuses the WHOLE request."""

        def __call__(self, request, signal):
            for message in request.messages:
                for call in message.tool_calls:
                    if not call.name.strip():
                        raise ProviderError(
                            400,
                            "tool_calls[0].function.name must be a non-empty "
                            "string (got empty string)",
                        )
            return super().__call__(request, signal)

    stream = ValidatingStream(
        [
            [
                # The name fragment never arrives; only argument deltas do.
                tool_call_delta(0, id="call_n1", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [
                tool_call_delta(0, id="call_n2", name="echo", args='{"text":"ok"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[echo_tool(executed)])
    loop = AgentLoop()

    events = []
    async for event in loop.run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    # The run survived: it ended on its own terms, not on a provider refusal.
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is None and end.aborted is False
    assert executed == ["echo"]
    # The model was told why it was re-asked, in the harness's own words.
    notices = [event.text for event in events if isinstance(event, NoticeEvent)]
    assert any("without a tool name" in text for text in notices), notices
    reasked = any(
        isinstance(message, Message)
        and message.role == "user"
        and "arrived without a tool name" in message.text
        for message in stream.requests[1].messages
    )
    assert reasked, "the recovery message must reach the next model call"
    # No request ever carried a nameless call -- the raising validator is armed.
    for request in stream.requests:
        for message in request.messages:
            assert all(call.name.strip() for call in message.tool_calls)


@pytest.mark.asyncio
async def test_nameless_call_recovery_is_bounded():
    """A model that keeps emitting nameless calls gets two re-asks, not an
    unbounded relay: each nudge is a model call, and a third silent drop ends
    the turn instead."""

    def nameless_turn(call_id: str) -> list[StreamEvent]:
        return [tool_call_delta(0, id=call_id, args="{}"), StreamEndEvent(stop_reason="toolUse")]

    stream = ScriptedStream(
        [
            nameless_turn("n1"),
            nameless_turn("n2"),
            nameless_turn("n3"),
            [StreamTextDelta(delta="never reached"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    recoveries = [
        message
        for message in end.messages
        if isinstance(message, Message)
        and message.role == "user"
        and "arrived without a tool name" in message.text
    ]
    assert len(recoveries) == 2
    # Two re-asks, then the third drop ends the turn without a fourth call --
    # and the closing notice NAMES that ending, so it cannot read as a
    # completed answer (review N1).
    drops = [
        event.text
        for event in events
        if isinstance(event, NoticeEvent) and "without a tool name" in event.text
    ]
    assert len(drops) == 3, drops
    assert all("re-asking" in text for text in drops[:2]), drops
    assert drops[-1].endswith("no further re-asks; ending the turn"), drops[-1]
    assert len(stream.requests) == 3


# ---------------------------------------------------------------------------
# Wordless stops (OSWorld episode 2026-10-14): a blank terminal turn is re-asked
# ---------------------------------------------------------------------------


def _wordless_stop_turn() -> list[StreamEvent]:
    """One turn in the measured wordless-stop shape: blank text, no calls.

    The live terminal message carried a bare newline of text and no tool calls
    (OSWorld arm 325633a, episode ep-ccea28e40a23) -- nothing on any channel;
    the episode ended ``agent_stop``/``empty-message``.
    """
    return [StreamTextDelta(delta="\n\n"), StreamEndEvent(stop_reason="stop")]


@pytest.mark.asyncio
async def test_a_wordless_stop_gets_one_re_ask_and_the_turn_continues():
    """When the session bit says silence is a failure, the blank terminal turn
    must not end the run: the loop knows
    the one fact the model cannot see -- its message arrived empty -- and
    re-asks ONCE, after which the turn continues normally. The empty assistant
    row must never reach the wire: it is illegal on the Anthropic wire, and it
    teaches the re-ask to repeat it."""
    executed: list[str] = []
    stream = ScriptedStream(
        [
            _wordless_stop_turn(),
            [
                tool_call_delta(0, id="c1", name="echo", args='{"text":"ok"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[echo_tool(executed)])
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, recover_wordless_stop=True), None
    ):
        events.append(event)

    # The run continued: the model's next action executed, and the run ended
    # on its own terms.
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is None and end.aborted is False
    assert executed == ["echo"]
    # The model was told why it was re-asked, in the harness's own words.
    notices = [event.text for event in events if isinstance(event, NoticeEvent)]
    assert any("arrived empty" in text for text in notices), notices
    # The re-ask reached the next model call ...
    reasked = any(
        isinstance(message, Message)
        and message.role == "user"
        and message.text.strip() == WORDLESS_STOP_RECOVERY_PROMPT
        for message in stream.requests[1].messages
    )
    assert reasked, "the recovery message must reach the next model call"
    # ... and it is persisted, so a resumed session can see why the
    # conversation continued.
    assert any(
        isinstance(message, Message)
        and message.role == "user"
        and message.text.strip() == WORDLESS_STOP_RECOVERY_PROMPT
        for message in end.messages
    )
    # No request ever carried the empty assistant row.
    for request in stream.requests:
        for message in request.messages:
            assert not (
                isinstance(message, Message)
                and message.role == "assistant"
                and not message.text.strip()
                and not message.tool_calls
            ), "the empty assistant turn must be removed from the wire history"


@pytest.mark.asyncio
async def test_wordless_stop_recovery_is_bounded():
    """One re-ask, not a relay: a second wordless stop in the run is the
    model's answer and ends the turn the ordinary way -- no third request."""
    stream = ScriptedStream(
        [
            _wordless_stop_turn(),
            _wordless_stop_turn(),
            [StreamTextDelta(delta="never reached"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[])
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, recover_wordless_stop=True), None
    ):
        events.append(event)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    recoveries = [
        message
        for message in end.messages
        if isinstance(message, Message)
        and message.role == "user"
        and message.text.strip() == WORDLESS_STOP_RECOVERY_PROMPT
    ]
    assert len(recoveries) == 1
    # Exactly two requests: the empty turn, then the re-ask's own empty turn.
    assert len(stream.requests) == 2


@pytest.mark.asyncio
async def test_a_requested_stop_skips_the_wordless_re_ask():
    """A supervisor's stop outranks the recovery (the nameless rule): the
    re-ask would spend a request on a turn the caller already stopped, so the
    turn falls through and ends as before."""
    stream = ScriptedStream([_wordless_stop_turn(), _wordless_stop_turn()])
    context = LoopContext(tools=[])
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")],
        context,
        make_config(
            stream,
            recover_wordless_stop=True,
            graceful_cancel_requested=lambda: len(stream.requests) >= 1,
        ),
        None,
    ):
        events.append(event)

    assert len(stream.requests) == 1
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True
    assert not any(
        isinstance(message, Message)
        and message.role == "user"
        and message.text.strip() == WORDLESS_STOP_RECOVERY_PROMPT
        for message in end.messages
    )


@pytest.mark.asyncio
async def test_an_ordinary_answer_gets_no_wordless_re_ask():
    """The re-ask exists only for the turn that carried NOTHING: an ordinary
    prose stop still ends the turn on the first response."""
    stream = ScriptedStream(
        [
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="never reached"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[])
    events = []
    async for event in AgentLoop().run(
        [Message.user("go")], context, make_config(stream, recover_wordless_stop=True), None
    ):
        events.append(event)

    assert len(stream.requests) == 1
    assert not any(
        isinstance(event, NoticeEvent) and "arrived empty" in event.text for event in events
    )


@pytest.mark.asyncio
async def test_a_bare_stop_without_the_session_bit_keeps_the_old_ending():
    """Silence is a LEGITIMATE ending for internal arrivals -- delivery,
    catch-up, a non-notify wake -- so with the session bit unset (the default)
    the bare stop ends the turn exactly as before and spends no extra provider
    call. This is the shape the session delivery/wake/latch cells pin."""
    stream = ScriptedStream(
        [
            [StreamEndEvent(stop_reason="stop")],
            [StreamTextDelta(delta="never reached"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    assert len(stream.requests) == 1
    assert not any(
        isinstance(event, NoticeEvent) and "arrived empty" in event.text for event in events
    )


# ---------------------------------------------------------------------------
# Provider-empty responses: the provider sent NOTHING, so the request is re-issued
# ---------------------------------------------------------------------------


def _provider_empty_turn() -> list[StreamEvent]:
    """A turn on which the provider sent no content of any kind.

    No text delta, no call, no reasoning, no usage: what a 200 stream with zero
    ``choices`` (or an Anthropic message with an empty ``content`` array)
    assembles to.
    """
    return [StreamEndEvent(stop_reason="stop")]


def _reasoning_only_turn(kind: str) -> list[StreamEvent]:
    """A wordless stop that is NOT provider-empty: reasoning, no final text.

    One per way a wire shows it, because the discriminator must hold on each.
    """
    if kind == "anthropic_thinking_block":
        payload = {
            "native_replay": {
                "protocol": "anthropic-messages",
                "items": [{"type": "thinking", "thinking": "hm", "signature": "sig"}],
            }
        }
        return [StreamEndEvent(stop_reason="stop", provider_payload=payload)]
    if kind == "chat_reasoning_content":
        payload = {
            "native_replay": {
                "protocol": "openai-chat",
                "items": [{"reasoning_content": "thinking it through"}],
            }
        }
        return [
            StreamReasoningDelta(delta="thinking it through"),
            StreamEndEvent(stop_reason="stop", provider_payload=payload),
        ]
    if kind == "responses_reasoning_tokens":
        # The Responses wire keeps no payload without ``encrypted_content``: the
        # usage split is the ONLY trace of the reasoning there.
        usage = Usage(input_tokens=10, output_tokens=64, reasoning_tokens=64)
        return [StreamEndEvent(stop_reason="stop", usage=usage)]
    if kind == "google_thought_part":
        payload = {
            "native_replay": {
                "protocol": "google-content",
                "items": [{"text": "pondering", "thought": True}],
            }
        }
        return [StreamEndEvent(stop_reason="stop", provider_payload=payload)]
    if kind == "output_tokens_without_breakdown":
        # Generation the client could not show (hidden reasoning, or markup its
        # filter removed): the provider did not send nothing.
        return [StreamEndEvent(stop_reason="stop", usage=Usage(input_tokens=10, output_tokens=7))]
    raise AssertionError(kind)


def _user_prompts(messages: list[Any]) -> list[str]:
    return [m.text.strip() for m in messages if isinstance(m, Message) and m.role == "user"]


async def _run_empty_scenario(
    turns: list[list[StreamEvent]], tools: list[AgentTool] | None = None, **config: Any
) -> tuple[ScriptedStream, list[Any]]:
    stream = ScriptedStream(turns)
    events: list[Any] = []
    async for event in AgentLoop().run(
        [Message.user("go")],
        LoopContext(tools=tools or []),
        make_config(stream, recover_wordless_stop=True, **config),
        None,
    ):
        events.append(event)
    return stream, events


@pytest.mark.asyncio
async def test_a_provider_empty_response_is_reissued_once_with_no_prompt_added():
    """The provider sent nothing, so the SAME request goes out again: nothing is
    appended (no "you said nothing" prompt about a message the model never
    wrote), the empty row never reaches the wire, and the answer is delivered."""
    stream, events = await _run_empty_scenario(
        [
            _provider_empty_turn(),
            [StreamTextDelta(delta="the answer"), StreamEndEvent(stop_reason="stop")],
        ]
    )

    assert len(stream.requests) == 2
    # Byte-for-byte the same conversation: no chrome prompt, no empty assistant.
    assert [m.model_dump() for m in stream.requests[1].messages] == [
        m.model_dump() for m in stream.requests[0].messages
    ]
    assert WORDLESS_STOP_RECOVERY_PROMPT not in _user_prompts(stream.requests[1].messages)
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is None and end.aborted is False
    assert [m.text for m in end.messages if isinstance(m, Message) and m.role == "assistant"] == [
        "the answer"
    ]
    assert WORDLESS_STOP_RECOVERY_PROMPT not in _user_prompts(end.messages)
    # A distinct notice for this retry, not the re-prompt wording.
    notices = [event for event in events if isinstance(event, NoticeEvent)]
    assert [n.text for n in notices] == [EMPTY_PROVIDER_RETRY_NOTICE_TEXT], notices
    assert not any("arrived empty" in n.text for n in notices)


@pytest.mark.asyncio
async def test_a_second_provider_empty_response_stops_the_turn_and_names_model_and_time():
    """Exactly two requests, never three, and never the old re-prompt: the turn
    ends as a visible failure that says which model and when."""
    import re
    from datetime import datetime, timezone

    before = datetime.now(timezone.utc).replace(microsecond=0)
    stream, events = await _run_empty_scenario(
        [
            _provider_empty_turn(),
            _provider_empty_turn(),
            [StreamTextDelta(delta="never reached"), StreamEndEvent(stop_reason="stop")],
        ]
    )

    assert len(stream.requests) == 2
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error, "the failure must be a persisted error, not a silent stop"
    assert "test/m" in end.error
    assert end.failing_model == "test/m"
    stamp = re.search(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", end.error)
    assert stamp, end.error
    when = datetime.strptime(stamp.group(0), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    assert before <= when <= datetime.now(timezone.utc)
    assert WORDLESS_STOP_RECOVERY_PROMPT not in _user_prompts(end.messages)
    assert WORDLESS_STOP_RECOVERY_PROMPT not in _user_prompts(stream.requests[1].messages)
    # One retry notice (the first), and no re-prompt notice.
    notices = [event for event in events if isinstance(event, NoticeEvent)]
    assert [n.text for n in notices] == [EMPTY_PROVIDER_RETRY_NOTICE_TEXT], notices
    # The empty rows are not left in the transcript either.
    assert not any(isinstance(m, Message) and m.role == "assistant" for m in end.messages)


@pytest.mark.asyncio
async def test_the_failure_classifies_as_an_incident_naming_the_model():
    """The error text is what ``Session`` journals as the run's incident; it must
    survive that classifier readable (and not be mistaken for another category)."""
    from local_operator.incidents import classify_incident

    _, events = await _run_empty_scenario([_provider_empty_turn(), _provider_empty_turn()])
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error
    incident = classify_incident(end.error, "test", "m")
    assert incident.category == "unknown"
    rendered = incident.render()
    assert "test/m" in rendered and "no content" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    [
        "anthropic_thinking_block",
        "chat_reasoning_content",
        "responses_reasoning_tokens",
        "google_thought_part",
        "output_tokens_without_breakdown",
    ],
)
async def test_a_reasoning_only_wordless_stop_keeps_the_existing_single_re_ask(kind: str):
    """The pre-existing path, unchanged: reasoning with no final text is the
    model's own silence, so the re-ask WITH its prompt and its notice still runs,
    and the provider-empty retry never fires."""
    stream, events = await _run_empty_scenario(
        [
            _reasoning_only_turn(kind),
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )

    assert len(stream.requests) == 2
    assert _user_prompts(stream.requests[1].messages)[-1] == WORDLESS_STOP_RECOVERY_PROMPT
    codes = [e.code for e in events if isinstance(e, NoticeEvent)]
    assert codes == ["tui.notices.empty_reply"], codes
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is None


@pytest.mark.asyncio
async def test_a_whitespace_only_stop_keeps_the_existing_re_ask():
    """A bare newline is content the provider DID send (the measured OSWorld
    shape): it stays on the pre-existing path."""
    stream, events = await _run_empty_scenario(
        [_wordless_stop_turn(), [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")]]
    )
    assert len(stream.requests) == 2
    assert _user_prompts(stream.requests[1].messages)[-1] == WORDLESS_STOP_RECOVERY_PROMPT
    assert [e.code for e in events if isinstance(e, NoticeEvent)] == ["tui.notices.empty_reply"]


@pytest.mark.asyncio
async def test_a_provider_empty_retry_does_not_spend_the_wordless_re_ask():
    """Separate budgets: empty (retried), then a reasoning-only stop still gets
    its own re-ask, then the answer."""
    stream, events = await _run_empty_scenario(
        [
            _provider_empty_turn(),
            _reasoning_only_turn("anthropic_thinking_block"),
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    assert len(stream.requests) == 3
    assert WORDLESS_STOP_RECOVERY_PROMPT not in _user_prompts(stream.requests[1].messages)
    assert _user_prompts(stream.requests[2].messages)[-1] == WORDLESS_STOP_RECOVERY_PROMPT
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is None


@pytest.mark.asyncio
async def test_provider_empty_responses_separated_by_a_healthy_turn_each_get_their_retry():
    """The retry allowance is for CONSECUTIVE empties: a healthy turn between
    them proves the provider recovered, so a long run is not failed by its
    second, unrelated, blip."""
    executed: list[str] = []
    stream, events = await _run_empty_scenario(
        [
            _provider_empty_turn(),
            [
                tool_call_delta(0, id="c1", name="echo", args='{"text":"ok"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            _provider_empty_turn(),
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ],
        tools=[echo_tool(executed)],
    )
    assert len(stream.requests) == 4
    assert executed == ["echo"]
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is None
    assert [e.text for e in events if isinstance(e, NoticeEvent)] == [
        EMPTY_PROVIDER_RETRY_NOTICE_TEXT
    ] * 2


@pytest.mark.asyncio
async def test_healthy_turns_never_touch_the_provider_empty_branch():
    """Text, tool calls and a ``length`` stop with prose are not empty."""
    executed: list[str] = []
    stream, events = await _run_empty_scenario(
        [
            [
                tool_call_delta(0, id="c1", name="echo", args='{"text":"ok"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ],
        tools=[echo_tool(executed)],
    )
    assert len(stream.requests) == 2 and executed == ["echo"]
    assert not any(isinstance(e, NoticeEvent) for e in events)

    stream, events = await _run_empty_scenario(
        [[StreamTextDelta(delta="answer"), StreamEndEvent(stop_reason="stop")]]
    )
    assert len(stream.requests) == 1
    assert not any(isinstance(e, NoticeEvent) for e in events)


@pytest.mark.asyncio
async def test_a_requested_stop_skips_the_provider_empty_retry():
    """A supervisor's stop outranks the retry, as it does the wordless re-ask."""
    stream = ScriptedStream(
        [_provider_empty_turn(), [StreamTextDelta(delta="x"), StreamEndEvent(stop_reason="stop")]]
    )
    events = [
        event
        async for event in AgentLoop().run(
            [Message.user("go")],
            LoopContext(tools=[]),
            make_config(
                stream,
                recover_wordless_stop=True,
                graceful_cancel_requested=lambda: len(stream.requests) >= 1,
            ),
            None,
        )
    ]
    assert len(stream.requests) == 1
    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.aborted is True and end.error is None
    assert not any(isinstance(e, NoticeEvent) for e in events)


@pytest.mark.asyncio
async def test_provider_empty_response_without_the_session_bit_keeps_the_old_ending():
    """Where silence is legitimate (internal arrivals) nothing changes: no retry,
    no failure, one request."""
    stream = ScriptedStream(
        [_provider_empty_turn(), [StreamTextDelta(delta="x"), StreamEndEvent(stop_reason="stop")]]
    )
    events = [
        event
        async for event in AgentLoop().run(
            [Message.user("go")], LoopContext(tools=[]), make_config(stream), None
        )
    ]
    assert len(stream.requests) == 1
    end = events[-1]
    assert isinstance(end, AgentEndEvent) and end.error is None
    assert not any(isinstance(e, NoticeEvent) for e in events)


def test_wordless_stop_prompt_is_harness_chrome():
    """The re-ask is harness chrome: no surface may paint it as the user's own
    words (the tuple in ``harness.rows`` is the single decision)."""
    assert is_harness_chrome(WORDLESS_STOP_RECOVERY_PROMPT)
    assert WORDLESS_STOP_RECOVERY_PROMPT in harness_chrome_prompts()


@pytest.mark.asyncio
async def test_a_missing_required_argument_is_refused_but_never_fatal():
    """The incident's companion family: ``apply_actions`` arrived as ``{}``
    twice ("Invalid arguments: missing required argument 'actions'"), was
    refused per call, and the run CONTINUED — that part is correct and this
    pins it: the refusal is a normal tool result, nothing ends the run."""
    executed: list[str] = []

    def required_text_tool() -> AgentTool:
        async def execute(tool_call_id, args, signal, on_update, context):
            executed.append("ran")
            return ToolResult(
                tool_call_id=tool_call_id,
                tool_name="echo",
                content=[TextContent(text=args.get("text", ""))],
            )

        return AgentTool(
            name="echo",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            concurrency="shared",
            execute=execute,
        )

    stream = ScriptedStream(
        [
            [
                tool_call_delta(0, id="c1", name="echo", args="{}"),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [
                tool_call_delta(0, id="c2", name="echo", args='{"text":"ok"}'),
                StreamEndEvent(stop_reason="toolUse"),
            ],
            [StreamTextDelta(delta="done"), StreamEndEvent(stop_reason="stop")],
        ]
    )
    context = LoopContext(tools=[required_text_tool()])
    events = []
    async for event in AgentLoop().run([Message.user("go")], context, make_config(stream), None):
        events.append(event)

    end = events[-1]
    assert isinstance(end, AgentEndEvent)
    assert end.error is None and end.aborted is False
    assert executed == ["ran"]
    first_result = next(
        message for message in stream.requests[1].messages if message.role == "tool"
    )
    assert first_result.is_error
    assert "missing required argument 'text'" in first_result.text
