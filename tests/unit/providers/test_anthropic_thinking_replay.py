"""Anthropic thinking blocks: captured verbatim, replayed only where valid.

Anthropic requires the model's ``thinking``/``redacted_thinking`` blocks to be
passed back "complete and unmodified" on later requests of a tool-use turn, and
a signature replayed to another model or account is an HTTP 400. These tests
drive real SSE fixtures through ``AnthropicClient.stream``, persist the Message
through JSON (the transcript/resume representation), then inspect the next
request body. No network.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from local_operator.harness.types import (
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
)
from local_operator.providers.clients import AnthropicClient
from local_operator.providers.replay import credential_scope

pytestmark = pytest.mark.asyncio

KEY = "sk-ant-fixture"
SPEC = ModelSpec(provider="anthropic", model_id="claude-sonnet-5-5")
THINKING = {"type": "thinking", "thinking": "The median of 3,5,7 is 5.", "signature": "sig-AB"}
REDACTED = {"type": "redacted_thinking", "data": "opaque-encrypted-blob"}


def _sse(events: list[tuple[str, dict[str, Any]]]) -> bytes:
    return "".join(
        f"event: {name}\ndata: {json.dumps({'type': name, **payload})}\n\n"
        for name, payload in events
    ).encode()


def _thinking_turn(*, tool_json: tuple[str, ...] = ('{"cmd"', ': "ls"}')) -> bytes:
    """thinking (two thinking deltas + signature) -> redacted -> text -> tool_use."""
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"message": {"id": "msg_1", "usage": {"input_tokens": 9}}}),
        (
            "content_block_start",
            {"index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
        ),
        (
            "content_block_delta",
            {"index": 0, "delta": {"type": "thinking_delta", "thinking": "The median of "}},
        ),
        (
            "content_block_delta",
            {"index": 0, "delta": {"type": "thinking_delta", "thinking": "3,5,7 is 5."}},
        ),
        (
            "content_block_delta",
            {"index": 0, "delta": {"type": "signature_delta", "signature": "sig-"}},
        ),
        (
            "content_block_delta",
            {"index": 0, "delta": {"type": "signature_delta", "signature": "AB"}},
        ),
        ("content_block_stop", {"index": 0}),
        ("content_block_start", {"index": 1, "content_block": dict(REDACTED)}),
        ("content_block_stop", {"index": 1}),
        ("content_block_start", {"index": 2, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 2, "delta": {"type": "text_delta", "text": "Listing."}}),
        ("content_block_stop", {"index": 2}),
        (
            "content_block_start",
            {"index": 3, "content_block": {"type": "tool_use", "id": "tu_1", "name": "bash"}},
        ),
    ]
    events += [
        (
            "content_block_delta",
            {"index": 3, "delta": {"type": "input_json_delta", "partial_json": p}},
        )
        for p in tool_json
    ]
    events += [
        ("content_block_stop", {"index": 3}),
        ("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}}),
        ("message_stop", {}),
    ]
    return _sse(events)


def _plain_turn() -> bytes:
    return _sse(
        [
            ("message_start", {"message": {"id": "msg_2", "usage": {"input_tokens": 9}}}),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hi"}}),
            ("content_block_stop", {"index": 0}),
            (
                "message_delta",
                {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
            ),
        ]
    )


async def _stream(body: bytes) -> list[Any]:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AnthropicClient(http_client=http)
        request = ChatRequest(model=SPEC, messages=[Message.user("go")])
        return [event async for event in client.stream(request, KEY)]


def _persisted(events: list[Any]) -> Message:
    """Assemble the assistant row as the loop does, then round-trip it through JSON."""
    text = "".join(e.delta for e in events if isinstance(e, StreamTextDelta))
    calls: dict[int, dict[str, Any]] = {}
    for e in events:
        if isinstance(e, StreamToolCallDelta):
            slot = calls.setdefault(e.index, {"id": "", "name": "", "raw": ""})
            slot["id"] = e.id or slot["id"]
            slot["name"] = e.name or slot["name"]
            slot["raw"] += e.argument_delta
    end = next(e for e in reversed(events) if isinstance(e, StreamEndEvent))
    message = Message.assistant(
        text,
        tool_calls=[
            ToolCall(
                id=c["id"], name=c["name"], arguments=json.loads(c["raw"]), raw_arguments=c["raw"]
            )
            for c in calls.values()
        ],
        stop_reason=end.stop_reason,
        provider_payload=end.provider_payload,
    )
    return Message.model_validate_json(message.model_dump_json())


def _history(assistant: Message, model: ModelSpec = SPEC) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=[
            Message.user("go"),
            assistant,
            Message(
                role="tool",
                tool_call_id="tu_1",
                tool_name="bash",
                content=[TextContent(text="a b c")],
            ),
        ],
    )


def _assistant_content(body: dict[str, Any]) -> list[dict[str, Any]]:
    return next(m for m in body["messages"] if m["role"] == "assistant")["content"]


async def test_stream_captures_thinking_signature_and_redacted_verbatim() -> None:
    events = await _stream(_thinking_turn())
    # Thinking is never surfaced as visible text.
    assert "".join(e.delta for e in events if isinstance(e, StreamTextDelta)) == "Listing."
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    native = (end.provider_payload or {})["native_replay"]
    assert native["protocol"] == "anthropic-messages"
    assert native["model"] == "claude-sonnet-5-5"
    assert native["credential_scope"] == credential_scope(KEY)
    # Original order, every field intact; tool input lives on the Message, not here.
    assert native["items"] == [
        THINKING,
        REDACTED,
        {"type": "text", "text": "Listing."},
        {"type": "tool_use", "id": "tu_1", "name": "bash"},
    ]


async def test_replay_puts_thinking_first_unchanged_and_survives_resume() -> None:
    assistant = _persisted(await _stream(_thinking_turn()))
    assert assistant.text == "Listing."  # transcript prose excludes thinking
    request = _history(assistant)
    client = AnthropicClient()
    body = client._build_body(request, scope=credential_scope(KEY))
    content = _assistant_content(body)
    assert content[0] == THINKING
    assert content[1] == REDACTED
    assert content[2] == {"type": "text", "text": "Listing."}
    assert content[3] == {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"cmd": "ls"}}
    # The tool_result still follows as the next user message.
    assert body["messages"][2]["content"][0]["type"] == "tool_result"
    # No cache marker may land on a thinking block, and rendering must not
    # mutate the stored payload (it is replayed on every later request).
    assert all("cache_control" not in block for block in content[:2])
    stored = (assistant.provider_payload or {})["native_replay"]["items"]
    assert all("cache_control" not in item and "input" not in item for item in stored)
    assert client._build_body(request, scope=credential_scope(KEY))["messages"] == body["messages"]


@pytest.mark.parametrize(
    "change",
    ["model", "provider", "credential", "endpoint", "edited_text"],
)
async def test_thinking_dropped_when_provenance_or_visible_turn_changes(change: str) -> None:
    assistant = _persisted(await _stream(_thinking_turn()))
    model, scope, client = SPEC, credential_scope(KEY), AnthropicClient()
    if change == "model":
        model = SPEC.model_copy(update={"model_id": "claude-opus-5-5"})
    elif change == "provider":
        model = SPEC.model_copy(update={"provider": "anthropic-key"})
    elif change == "credential":
        scope = credential_scope("sk-ant-other-account")
    elif change == "endpoint":
        client = AnthropicClient(base_url="https://relay.example")
    else:
        assistant.content = [TextContent(text="Listing (redacted).")]
    body = client._build_body(_history(assistant, model), scope=scope)
    serialized = json.dumps(body)
    assert "sig-AB" not in serialized and "opaque-encrypted-blob" not in serialized
    # Falls back to today's visible render: text + tool_use only.
    assert [b["type"] for b in _assistant_content(body)] == ["text", "tool_use"]


async def test_legacy_session_without_payload_renders_as_before() -> None:
    legacy = Message.model_validate(
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Listing."}],
            "tool_calls": [{"id": "tu_1", "name": "bash", "arguments": {"cmd": "ls"}}],
            "stop_reason": "toolUse",
        }
    )
    body = AnthropicClient()._build_body(_history(legacy), scope=credential_scope(KEY))
    assert _assistant_content(body) == [
        {"type": "text", "text": "Listing."},
        {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"cmd": "ls"}},
    ]


async def test_turn_without_thinking_carries_no_payload() -> None:
    end = next(e for e in await _stream(_plain_turn()) if isinstance(e, StreamEndEvent))
    assert end.provider_payload is None


async def test_unparseable_tool_arguments_store_no_payload() -> None:
    # A truncated call is stored with repaired arguments the fingerprint could
    # never match; storing the payload would be dead weight.
    events = await _stream(_thinking_turn(tool_json=('{"cmd": "l',)))
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    assert end.provider_payload is None


async def test_trailing_thinking_block_is_never_replayed() -> None:
    # Anthropic refuses cache_control on a thinking block, and the breakpoint
    # pass marks a message's last block, so a turn ENDING on thinking (output
    # cut after the thinking block) takes the visible render instead.
    events = await _stream(
        _sse(
            [
                ("message_start", {"message": {"id": "m", "usage": {"input_tokens": 1}}}),
                ("content_block_start", {"index": 0, "content_block": dict(THINKING)}),
                ("content_block_stop", {"index": 0}),
                (
                    "content_block_start",
                    {"index": 1, "content_block": {"type": "text", "text": ""}},
                ),
                ("content_block_delta", {"index": 1, "delta": {"type": "text_delta", "text": " "}}),
                ("content_block_stop", {"index": 1}),
                (
                    "message_delta",
                    {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
                ),
            ]
        )
    )
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    assistant = Message.assistant("ok", provider_payload=end.provider_payload)
    request = ChatRequest(model=SPEC, messages=[Message.user("a"), assistant, Message.user("b")])
    assert "sig-AB" not in json.dumps(
        AnthropicClient()._build_body(request, scope=credential_scope(KEY))
    )


async def test_thinking_admission_cold_warm_and_invalidated_histories(monkeypatch) -> None:
    """F1: synthetic signed fixtures use real replay/admission, not a paid API.

    Long thinking must reduce output reservation, including after restore,
    prefix changes and pruning. A provider-counted prefix is counted ONCE;
    only its appended native suffix is added on a warm continuation.
    """
    from local_operator.harness.types import Usage
    from local_operator.providers import clients
    from local_operator.providers.context import (
        ContextBinding,
        ContextTokenTracker,
        measure_request,
    )

    model = SPEC.model_copy(update={"context_window": 250_000, "max_output_tokens": 128_000})
    scope = credential_scope(KEY)
    seen: list[ChatRequest] = []
    effective = clients._effective_max_tokens

    def capture(request: ChatRequest) -> int:
        seen.append(request)
        return effective(request)

    monkeypatch.setattr(clients, "_effective_max_tokens", capture)

    def assistant(chars: int, call_id: str) -> Message:
        payload = clients._anthropic_native_payload(
            model,
            "https://api.anthropic.com",
            {
                0: {"type": "thinking", "thinking": "x" * chars, "signature": "fixture"},
                1: {"type": "tool_use", "id": call_id, "name": "bash"},
            },
            {1: ['{"cmd":"ls"}']},
            "",
            scope,
        )
        return Message.assistant(
            "",
            tool_calls=[ToolCall(id=call_id, name="bash", arguments={"cmd": "ls"})],
            stop_reason="toolUse",
            provider_payload=payload,
        )

    def result(call_id: str, text: str = "done") -> Message:
        return Message(role="tool", tool_call_id=call_id, content=[TextContent(text=text)])

    client = AnthropicClient()
    initial = ChatRequest(
        model=model,
        messages=[Message.user("work"), assistant(400_000, "first"), result("first")],
        max_tokens=128_000,
    )
    # Cold/resumed histories carry no calibration; ALL replayed thinking counts.
    body = client._build_body(initial, scope=scope)
    assert seen[-1].native_context_tokens == 100_000
    assert body["max_tokens"] == 128_000

    tracker = ContextTokenTracker()
    first_binding = ContextBinding(tracker, measure_request(initial))
    client._build_body(initial.model_copy(update={"context_binding": first_binding}), scope=scope)
    tracker.record(first_binding.measured, Usage(context_tokens=110_000))
    continued = initial.model_copy(
        update={
            "messages": [*initial.messages, assistant(400_000, "second"), result("second")],
        }
    )
    cold = client._build_body(continued, scope=scope)
    assert seen[-1].native_context_tokens == 200_000
    assert cold["max_tokens"] < 50_000
    # Measure the exact message identities actually dispatched, not independently
    # reconstructed rows (the calibration intentionally keys those identities).
    continued.context_binding = ContextBinding(tracker, measure_request(continued))
    warm = client._build_body(continued, scope=scope)
    captured = seen[-1]
    assert captured.native_context_tokens == 200_000
    assert captured.context_tokens_hint is not None
    assert 210_000 <= captured.context_tokens_hint < 211_000
    assert warm["max_tokens"] < 40_000

    # The new user boundary must not discard Anthropic's calibration. Unlike
    # Responses, the signed thinking remains replayable across user turns.
    tracker.record(continued.context_binding.measured, Usage(context_tokens=220_000))
    next_turn = continued.model_copy(
        update={"messages": [*continued.messages, Message.user("next")]}
    )
    next_turn.context_binding = ContextBinding(tracker, measure_request(next_turn))
    client._build_body(next_turn, scope=scope)
    next_hint = seen[-1].context_tokens_hint
    assert next_hint is not None
    assert 220_000 <= next_hint < 221_000

    for updates in (
        {"system_blocks": ["changed instructions"]},
        {"messages": [*continued.messages[:2], result("first", "pruned"), *continued.messages[3:]]},
    ):
        invalidated = continued.model_copy(update=updates)
        invalidated.context_binding = ContextBinding(tracker, measure_request(invalidated))
        invalidated_body = client._build_body(invalidated, scope=scope)
        assert seen[-1].context_tokens_hint_model is None
        assert seen[-1].native_context_tokens == 200_000
        assert invalidated_body["max_tokens"] < 50_000

    # Foreign signatures are neither rendered nor admitted as native tokens.
    for updates, changed_scope in (
        ({"model": model.model_copy(update={"model_id": "different"})}, scope),
        ({}, credential_scope("other-account")),
    ):
        switched = continued.model_copy(update=updates)
        switched.context_binding = ContextBinding(tracker, measure_request(switched))
        body = client._build_body(switched, scope=changed_scope)
        assert seen[-1].native_context_tokens == 0
        assert "fixture" not in json.dumps(body)


async def test_redacted_thinking_is_counted_without_signature_bytes() -> None:
    from local_operator.providers.context import bind_native_context

    assistant = _persisted(await _stream(_thinking_turn()))
    bound = bind_native_context(
        _history(assistant),
        "https://api.anthropic.com",
        "anthropic-messages",
        credential_scope(KEY),
        1.0,
    )
    assert (
        bound.native_context_tokens == len(THINKING["thinking"]) // 4 + len(REDACTED["data"]) // 4
    )


# --- Earlier turns stay byte-stable across a thinking tool loop ----------------
#
# WHY: Sonnet/Opus/Haiku 5.5 (Bedrock and first-party) bind every signed
# thinking block to ALL content that preceded it when it was produced. v0.113.0
# appended the request-only inline-UI discovery hint as a TAIL user row; the
# model then produced its thinking right after that row, and the next request
# (where the hint had moved to the new tail) no longer carried it at the old
# position — HTTP 400 "Content that preceded this block when it was created is
# missing from this request" on the 2nd/3rd call of every tool turn. This test
# drives a three-call turn through the real stream parser and body builder and
# requires each request to be an exact prefix of the next, cache markers aside.

THINKING_SPEC = ModelSpec(
    provider="anthropic",
    model_id="claude-sonnet-5-5",
    reasoning_efforts=("low", "medium", "high"),
    reasoning_effort="medium",
)


def _signed_tool_step(step: int) -> bytes:
    return _sse(
        [
            ("message_start", {"message": {"id": f"msg_s{step}", "usage": {"input_tokens": 9}}}),
            (
                "content_block_start",
                {
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            ),
            (
                "content_block_delta",
                {"index": 0, "delta": {"type": "thinking_delta", "thinking": f"plan {step}"}},
            ),
            (
                "content_block_delta",
                {"index": 0, "delta": {"type": "signature_delta", "signature": f"sig-{step}"}},
            ),
            ("content_block_stop", {"index": 0}),
            (
                "content_block_start",
                {
                    "index": 1,
                    "content_block": {"type": "tool_use", "id": f"tu_{step}", "name": "bash"},
                },
            ),
            (
                "content_block_delta",
                {
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": f'{{"cmd": "s{step}"}}'},
                },
            ),
            ("content_block_stop", {"index": 1}),
            (
                "message_delta",
                {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
            ),
            ("message_stop", {}),
        ]
    )


def _without_cache_control(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_cache_control(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_without_cache_control(v) for v in value]
    return value


@pytest.mark.parametrize("hint", [None, "Inline charts are available on this turn."])
async def test_thinking_tool_loop_resends_every_earlier_turn_byte_identically(
    hint: str | None,
) -> None:
    client = AnthropicClient()
    scope = credential_scope(KEY)
    history: list[Message] = [Message.user("go")]
    bodies: list[dict[str, Any]] = []
    for step in range(3):
        request = ChatRequest(model=THINKING_SPEC, messages=list(history), inline_ui_hint=hint)
        body = client._build_body(request, scope=scope)
        assert body["thinking"] == {"type": "adaptive"}
        bodies.append(body)

        def handler(_: httpx.Request, step: int = step) -> httpx.Response:
            return httpx.Response(
                200,
                content=_signed_tool_step(step),
                headers={"content-type": "text/event-stream"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            streamed = AnthropicClient(http_client=http)
            events = [event async for event in streamed.stream(request, KEY)]
        persisted = _persisted(events)
        history += [
            persisted,
            Message(
                role="tool",
                tool_call_id=f"tu_{step}",
                tool_name="bash",
                content=[TextContent(text=f"out {step}")],
            ),
        ]

    for earlier, later in zip(bodies, bodies[1:]):
        before = _without_cache_control(earlier["messages"])
        after = _without_cache_control(later["messages"])
        assert after[: len(before)] == before
        assert len(after) == len(before) + 2  # only the new assistant + tool result
    signatures = [
        block["signature"]
        for message in bodies[-1]["messages"]
        for block in message["content"]
        if block.get("type") == "thinking"
    ]
    assert signatures == ["sig-0", "sig-1"]
    if hint is not None:
        # Request-only text still reaches the model, at a fixed position.
        assert all(
            body["messages"][0] == {"role": "user", "content": [{"type": "text", "text": hint}]}
            for body in bodies
        )


async def test_inline_ui_replay_floor_gates_native_thinking_before_it() -> None:
    """A request with ``native_replay_floor`` never replays signed thinking signed
    without the latched inline-UI head row: pre-floor turns render visible-only,
    the head hint row is first, and every thinking block left is after the floor."""
    hint = "Inline charts, data grids, and interactive preference/action cards are available."
    first = _persisted(await _stream(_thinking_turn()))
    first.id = "a-before-floor"
    second = _persisted(await _stream(_thinking_turn()))
    second.id = "a-after-floor"
    history = [
        Message.user("go", id="u-1"),
        first,
        Message(
            role="tool",
            tool_call_id="tu_1",
            tool_name="bash",
            content=[TextContent(text="a b c")],
        ),
        Message.user("next", id="u-floor"),
        second,
        Message(
            role="tool",
            tool_call_id="tu_1",
            tool_name="bash",
            content=[TextContent(text="a b c")],
        ),
    ]
    request = ChatRequest(
        model=THINKING_SPEC,
        messages=history,
        inline_ui_hint=hint,
        native_replay_floor="u-floor",
    )
    body = AnthropicClient()._build_body(request, scope=credential_scope(KEY))
    assert body["messages"][0] == {"role": "user", "content": [{"type": "text", "text": hint}]}
    floor_row = next(
        index
        for index, message in enumerate(body["messages"])
        if message["role"] == "user"
        and any(
            isinstance(block, dict) and block.get("text") == "next" for block in message["content"]
        )
    )
    thinking_rows = [
        index
        for index, message in enumerate(body["messages"])
        if message["role"] == "assistant"
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") in ("thinking", "redacted_thinking")
    ]
    assert thinking_rows, "the post-floor turn's signed thinking must still replay"
    assert all(index >= floor_row for index in thinking_rows)
    # The pre-floor assistant rendered visible-only: text + tool_use, no signature.
    pre_floor = next(
        message for message in body["messages"][1:floor_row] if message["role"] == "assistant"
    )
    assert [block["type"] for block in pre_floor["content"]] == ["text", "tool_use"]
    # Admission counts only the replayed (post-floor) thinking, not the dropped one.
    assert body["model"] == "claude-sonnet-5-5"
    assert "sig-AB" in json.dumps(body["messages"][floor_row:])
    assert "sig-AB" not in json.dumps(body["messages"][:floor_row])


async def test_inline_ui_replay_floor_absent_from_messages_keeps_native_thinking() -> None:
    """A floor id compacted away means every remaining message is post-floor.

    Compaction keeps its tail verbatim with ids intact, so once the cut passes
    the floor message the floor id is gone from the request while the signed
    tail survives. An absent floor must not refuse native replay for the whole
    request: the in-flight assistant tool_use turn would lose its thinking
    block and a thinking-on request would be rejected. Only a request that
    actually carries the head hint is gated at all.
    """
    from local_operator.providers.context import bind_native_context

    hint = "Inline charts, data grids, and interactive preference/action cards are available."
    assistant = _persisted(await _stream(_thinking_turn()))
    assistant.id = "a-kept"
    history = [
        Message.user("next", id="u-kept"),
        assistant,
        Message(
            role="tool",
            tool_call_id="tu_1",
            tool_name="bash",
            content=[TextContent(text="a b c")],
        ),
    ]
    request = ChatRequest(
        model=THINKING_SPEC,
        messages=history,
        inline_ui_hint=hint,
        native_replay_floor="u-compacted-away",
    )
    body = AnthropicClient()._build_body(request, scope=credential_scope(KEY))
    assert body["messages"][0] == {"role": "user", "content": [{"type": "text", "text": hint}]}
    assert _assistant_content(body)[0] == THINKING
    assert _assistant_content(body)[1] == REDACTED
    # No head hint, no head row to protect: the floor does not gate replay.
    unhinted = request.model_copy(update={"inline_ui_hint": None})
    unhinted_body = AnthropicClient()._build_body(unhinted, scope=credential_scope(KEY))
    assert _assistant_content(unhinted_body)[0] == THINKING
    # Admission counts the replayed thinking when the floor id is absent.
    bound = bind_native_context(
        request,
        "https://api.anthropic.com",
        "anthropic-messages",
        credential_scope(KEY),
        1.0,
        replay_floor="u-compacted-away",
    )
    assert bound.native_context_tokens == (
        len(THINKING["thinking"]) // 4 + len(REDACTED["data"]) // 4
    )
