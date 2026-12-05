"""Offline InvokeModel Messages wire tests, with deliberately inert signatures."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from local_operator.harness.render import _default_convert_to_llm
from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    ImageContent,
    Message,
    ModelSpec,
    TextContent,
    ToolCall,
    ToolResult,
)
from local_operator.providers.bedrock import client as bedrock
from local_operator.providers.bedrock.messages_binding import FIELD, THINKING
from local_operator.providers.context import (
    ContextBinding,
    ContextTokenTracker,
    measure_request,
)
from local_operator.providers.failover import ProviderError
from local_operator.providers.image_rejection import forget_rejected_images
from local_operator.research_evidence import (
    BedrockEvidenceBinding,
    bedrock_wire_identity,
)
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript
from local_operator.tools.builtin import build_read_tool
from local_operator.tools.library_tool import build_library_tool

from . import eventstream as es

MODEL = ModelSpec(provider="bedrock", model_id="ca.anthropic.claude-sonnet-5-5")
THINKING_MODEL = MODEL.model_copy(
    update={"reasoning_effort": "medium", "reasoning_efforts": ("medium",)}
)
KEY = "bedrock://env-bearer?region=ca-central-1"
INERT_BEARER = "inert-no-send"


def _thinking(tag: str) -> list[dict[str, Any]]:
    return [
        {"type": "content_block_start", "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "ponder"}},
        {"type": "content_block_delta", "delta": {"type": "signature_delta", "signature": tag}},
        {"type": "content_block_stop"},
    ]


def _tool() -> list[dict[str, Any]]:
    return [
        {
            "type": "content_block_start",
            "content_block": {"type": "tool_use", "id": "c-read", "name": "read", "input": {}},
        },
        {
            "type": "content_block_delta",
            "delta": {"type": "input_json_delta", "partial_json": '{"path":"tool://library"}'},
        },
        {"type": "content_block_stop"},
    ]


def _response(
    *,
    tool: bool = False,
    tag: str = "inert",
    complete: bool = True,
    input_tokens: int | None = None,
) -> httpx.Response:
    blocks = [_thinking(tag)]
    if tool:
        blocks.extend(
            [
                _tool(),
                [
                    {
                        "type": "content_block_start",
                        "content_block": {"type": "redacted_thinking", "data": "opaque-fixture"},
                    },
                    {"type": "content_block_stop"},
                ],
            ]
        )
    events = es.anthropic_events(
        text="portable output",
        extra_blocks=blocks,
        stop_reason="tool_use" if tool else "end_turn",
        usage={"input_tokens": input_tokens} if input_tokens is not None else None,
    )
    return httpx.Response(200, content=es.stream_bytes(events if complete else events[:-1]))


@pytest.fixture
def wire(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", INERT_BEARER)
    monkeypatch.delenv("LOP_BEDROCK_ENDPOINT_URL", raising=False)
    return []


def _client(wire, answer: Callable[[int], httpx.Response]):
    def handler(request: httpx.Request):
        assert request.url.path.endswith("/invoke-with-response-stream")
        assert request.headers["x-amzn-bedrock-accept"] == "application/json"
        assert request.headers["authorization"].partition(" ")[0] == "Bearer"
        assert "anthropic-beta" not in request.headers
        body = json.loads(request.content)
        assert body.keys() <= bedrock.ALLOWED_BODY_KEYS
        assert "block_binding" not in body.get("thinking", {})
        wire.append((str(request.url), request.content, body))
        return answer(len(wire))

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _send(client, request, key=KEY):
    return [event async for event in client.stream(request, key)][-1]


def _request(messages, **options):
    return ChatRequest(model=MODEL, messages=messages, **options)


def _native(body):
    return [
        block
        for message in body["messages"]
        for block in message["content"]
        if block["type"] in THINKING
    ]


def _portable(body):
    """Ignore actual placement of cache breakpoints, not identically named data."""
    return [
        (
            row["role"],
            [
                {k: v for k, v in block.items() if k != "cache_control"}
                for block in row["content"]
                if block["type"] not in THINKING
            ],
        )
        for row in body["messages"]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "thinking"),
    [
        ("same", 2),
        ("markers", 2),
        ("tools-order", 0),
        ("schema-order", 0),
        ("schema-value", 0),
        ("system", 0),
        ("history", 0),
        ("endpoint", 0),
        ("region", 0),
        ("scope", 0),
        ("model", 0),
        ("v1", 0),
        ("legacy", 2),
    ],
)
async def test_prefix_splices_only_native_blocks(wire, monkeypatch, mode, thinking):
    read, library = build_read_tool(), build_library_tool()
    # A cache_control property is real tool data, unlike the protocol marker.
    read.parameters = {
        "type": "object",
        "properties": {"path": {}, "cache_control": {"description": "real"}},
    }
    original = _request([Message.user("original")], tools=[read, library], system_blocks=["stable"])
    async with _client(wire, lambda _: _response(tool=True)) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        produced = await _send(client, original)
        replay = produced.provider_payload["native_replay"]
        assert list(replay[FIELD]) == ["0", "2"]
        if mode == "legacy":
            del replay[FIELD]
        elif mode == "v1":
            replay["bedrock_messages_prefix_v1"] = {
                index: proof[:2] for index, proof in replay.pop(FIELD).items()
            }
        call = ToolCall(id="c-read", name="read", arguments={"path": "tool://library"})
        assistant = Message.assistant(
            "portable output", tool_calls=[call], provider_payload=produced.provider_payload
        )
        result = Message.tool_result(
            ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                content=[TextContent(text="local result")],
            )
        )
        followup = original.model_copy(
            update={"messages": [*original.messages, assistant, result, Message.user("continue")]}
        )
        tracker = ContextTokenTracker()
        binding = ContextBinding(tracker, measure_request(followup))
        followup.context_binding = binding
        await _send(client, followup)
        positive = wire[-1][2]
        assert len(_native(positive)) == 2
        tracker.record(binding.measured, produced.usage.model_copy(update={"context_tokens": 99}))
        options: dict[str, Any] = {}
        key = KEY
        if mode == "markers":
            options["cache_markers"] = "none"
        elif mode == "tools-order":
            options["tools"] = [library, read]
        elif mode in {"schema-order", "schema-value"}:
            properties = read.parameters["properties"]
            changed = (
                dict(reversed(list(properties.items())))
                if mode == "schema-order"
                else {**properties, "cache_control": {"description": "changed"}}
            )
            options["tools"] = [
                read.model_copy(update={"parameters": {**read.parameters, "properties": changed}}),
                library,
            ]
        elif mode == "system":
            options["system_blocks"] = ["changed"]
        elif mode in {"history", "v1", "legacy"}:
            options["messages"] = [Message.user("changed"), *followup.messages[1:]]
        elif mode == "endpoint":
            monkeypatch.setenv("LOP_BEDROCK_ENDPOINT_URL", "http://127.0.0.1:9")
        elif mode == "region":
            key = "bedrock://env-bearer?region=us-west-2"
        elif mode == "scope":
            # Same endpoint and model, different existing replay scope (different
            # authorized selector; no network/credential lookup in this unit rig).
            from local_operator.providers.replay import credential_scope

            replay["credential_scope"] = credential_scope("different-inert-selector", None)
        elif mode == "model":
            options["model"] = MODEL.model_copy(
                update={"model_id": "us.anthropic.claude-sonnet-5-5"}
            )
        changed_request = followup.model_copy(update=options)
        changed_binding = ContextBinding(tracker, measure_request(changed_request))
        changed_request.context_binding = changed_binding
        await _send(client, changed_request, key)

    candidate = wire[-1][2]
    assert len(_native(candidate)) == thinking
    assert (changed_binding.measured.native_tokens > 0) == bool(thinking)
    calibrated = tracker.reconcile(changed_binding.measured, 1.0)
    assert calibrated == ((99, 99) if mode in {"markers", "same"} else None)
    if mode in {"markers", "same"}:
        assert _native(candidate) == _native(positive)
        assert (wire[-1][1] == wire[-2][1]) == (mode == "same")
    if mode not in {"region", "scope", "model"}:
        # For prefix-only splices (not the existing provenance fallback), preserve
        # the actual provider's portable block order, not merely flattened text.
        assert _portable(candidate)[1:] == _portable(positive)[1:]
    assert assistant.provider_payload is not None
    assert any(part["type"] == "redacted_thinking" for part in replay["items"])


@pytest.mark.asyncio
async def test_compaction_commit_and_canonical_rehydration(wire, tmp_path):
    transcript = Transcript(tmp_path / "session")
    old, keep = Message.user("earlier evidence"), Message.user("keep this evidence")
    await transcript.append_message(old)
    await transcript.append_message(keep)
    async with _client(wire, lambda _: _response()) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        produced = await _send(client, _request([old, keep]))
        assistant = Message.assistant("portable output", provider_payload=produced.provider_payload)
        await transcript.append_message(assistant)
        await transcript.append_message(Message.user("next"))
        warm = _default_convert_to_llm(Transcript(transcript.directory).build_llm_history())
        await _send(client, _request(warm))
        assert len(_native(wire[-1][2])) == 1
        await transcript.append_compaction("recap of earlier evidence", keep.id, tokens_before=99)
        restored = Transcript(transcript.directory).build_llm_history()
        messages = _default_convert_to_llm(restored)
        assert any(
            row.id == assistant.id and row.provider_payload == assistant.provider_payload
            for row in messages
        )
        await _send(client, _request(messages))
    sent = wire[-1][2]
    assert not _native(sent)
    assert [part["text"] for _, blocks in _portable(sent) for part in blocks][-3:] == [
        "keep this evidence",
        "portable output",
        "next",
    ]
    assert "recap of earlier evidence" in wire[-1][1].decode()


@pytest.mark.asyncio
async def test_library_discovery_publishes_next_turn_and_keeps_tool_result(
    wire, tmp_path, monkeypatch
):
    from local_operator.analytics import recorder

    analytics = recorder.AnalyticsRecorder()
    monkeypatch.setattr(recorder, "_recorder", analytics)
    async with _client(wire, lambda n: _response(tool=n == 1, tag=f"inert-{n}")) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)

        def stream(request: ChatRequest, signal: AbortSignal | None):
            return client.stream(request, KEY)

        # A thinking response must have the same latched discovery head at
        # mint and replay; a non-thinking fixture would send a moving tail.
        session = Session(
            model=THINKING_MODEL,
            stream_fn=stream,
            tools=[build_read_tool(), build_library_tool()],
            transcript=Transcript(tmp_path / "session"),
            system_blocks_provider=lambda: ["stable"],
        )
        try:
            session._tool_deferral = True  # Isolated machine config cannot choose the fixture.
            assert "library" in session.deferred_tool_names()
            await session.prompt("Find the Library tool documentation")
            await session.prompt("Continue")
        finally:
            await session.dispose()
            analytics.close()
    first, warm, changed = [entry[2] for entry in wire]
    assert "library" not in [tool["name"] for tool in first["tools"]]
    assert first["tools"] == warm["tools"]
    assert first["thinking"] == {"type": "adaptive"}
    assert _portable(first)[0] == _portable(warm)[0] == _portable(changed)[0]
    assert len(_native(warm)) == 2
    assert "library" in [tool["name"] for tool in changed["tools"]]
    assert not _native(changed)
    result = next(
        block
        for role, blocks in _portable(changed)
        if role == "user"
        for block in blocks
        if block["type"] == "tool_result"
    )
    assert result["tool_use_id"] == "c-read"
    assert "NEXT TURN" in repr(result["content"])
    assert not result.get("is_error")


@pytest.mark.asyncio
async def test_no_commitment_for_partial_or_armed_stream(wire):
    async with _client(wire, lambda n: _response(complete=n != 1)) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        incomplete = await _send(client, _request([Message.user("hi")]))
        armed = _request(
            [
                Message.user("test"),
                Message.assistant(tool_calls=[ToolCall(id="a", name="read", arguments={})]),
                Message.tool_result(
                    ToolResult(
                        tool_call_id="a", tool_name="read", content=[TextContent(text="redacted")]
                    )
                ),
            ]
        )
        armed.arm_one_turn_secrets({"a": SecretStr("fixture-raw-one-turn")})
        terminal = await _send(client, armed)
    assert b"fixture-raw-one-turn" in wire[-1][1]
    for event in (incomplete, terminal):
        assert FIELD not in event.provider_payload["native_replay"]


@pytest.mark.asyncio
async def test_later_thinking_minted_after_splice_survives(wire):
    async with _client(wire, lambda n: _response(tag=f"inert-{n}")) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        user = Message.user("first")
        first = await _send(client, _request([user]))
        stale = Message.assistant("portable output", provider_payload=first.provider_payload)
        next_turn = _request([user, stale, Message.user("second")], tools=[build_library_tool()])
        second = await _send(client, next_turn)
        assert not _native(wire[-1][2])
        fresh = Message.assistant("portable output", provider_payload=second.provider_payload)
        await _send(
            client,
            next_turn.model_copy(
                update={"messages": [*next_turn.messages, fresh, Message.user("third")]}
            ),
        )
    assert [block["signature"] for block in _native(wire[-1][2])] == ["inert-2"]


@pytest.mark.asyncio
async def test_later_block_proved_dependent_on_an_omission(wire):
    async with _client(wire, lambda n: _response(tag=f"inert-{n}")) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        user = Message.user("first")
        first = await _send(client, _request([user]))
        stale = Message.assistant("portable output", provider_payload=first.provider_payload)
        legacy = stale.model_copy(deep=True)
        assert legacy.provider_payload is not None
        del legacy.provider_payload["native_replay"][FIELD]
        tools = [build_library_tool()]
        # Intentionally let the no-send oracle mint a continuation on an
        # unproved legacy prefix. That establishes the causal dependency.
        next_user = Message.user("second")
        next_turn = _request([user, legacy, next_user], tools=tools)
        second = await _send(client, next_turn)
        assert [block["signature"] for block in _native(wire[-1][2])] == ["inert-1"]
        dependent = Message.assistant("portable output", provider_payload=second.provider_payload)
        third = Message.user("third")
        await _send(client, _request([user, stale, next_user, dependent, third], tools=tools))
        assert not _native(wire[-1][2])
        # If the earlier native block is already absent, the provider explicitly
        # allows leading-thinking removal by itself. No proved splice here.
        visible = stale.model_copy(update={"provider_payload": None})
        await _send(client, _request([user, visible, next_user, dependent, third], tools=tools))
    assert [block["signature"] for block in _native(wire[-1][2])] == ["inert-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("omit", "expected"),
    [(None, ["A", "B", "C"]), ("A", ["B", "C"]), ("B", ["A"]), ("C", ["A", "B"])],
)
async def test_cold_replay_with_prior_native_omission(wire, tmp_path, omit, expected):
    statuses = []

    def answer(n):
        signatures = [part["signature"] for part in _native(wire[-1][2])]
        # C was minted on [A, B]. Model the documented default error only
        # for the specific interior gap under test, not leading/trailing cuts.
        if signatures == ["A", "C"]:
            statuses.append(400)
            return httpx.Response(
                400,
                json={"message": "fixture: B missing inside C's native prefix"},
                headers={"x-amzn-errortype": "ValidationException"},
            )
        statuses.append(200)
        return _response(tag={1: "A", 2: "B", 3: "C"}.get(n, "reply"))

    transcript = Transcript(tmp_path / "session")
    rows = [Message.user("first")]
    async with _client(wire, answer) as http:
        mint = bedrock.BedrockAnthropicClient(http_client=http)
        for label in ("A", "B", "C"):
            event = await _send(mint, _request(rows))
            assert event.provider_payload is not None
            rows.extend(
                [
                    Message.assistant("portable output", provider_payload=event.provider_payload),
                    Message.user(f"after {label}"),
                ]
            )
        assert [part["signature"] for part in _native(wire[-1][2])] == ["A", "B"]
        for index, row in enumerate(rows):
            if omit is not None and index == ("ABC".index(omit) * 2 + 1):
                # Preserve the transcript identity and visible evidence; only
                # the native envelope is already absent when the selector runs.
                row = row.model_copy(update={"provider_payload": None})
            await transcript.append_message(row)
        cold = _default_convert_to_llm(Transcript(transcript.directory).build_llm_history())
        assert [row.id for row in cold] == [row.id for row in rows]
        replay = bedrock.BedrockAnthropicClient(http_client=http)
        try:
            await _send(replay, _request(cold))
        finally:
            body = wire[-1][2]
            assert _portable(body) == _portable(wire[-2][2]) + [
                ("assistant", [{"type": "text", "text": "portable output"}]),
                ("user", [{"type": "text", "text": "after C"}]),
            ]
            actual = [part["signature"] for part in _native(body)]
            assert (actual, statuses[-1]) == (expected, 200)


@pytest.mark.asyncio
async def test_remint_after_leading_cut_counts_only_actual_native_prefix(wire):
    def without(rows, *labels):
        omitted = {"ABCD".index(label) * 2 + 1 for label in labels}
        return [
            row.model_copy(update={"provider_payload": None}) if index in omitted else row
            for index, row in enumerate(rows)
        ]

    def actual():
        return [part["signature"] for part in _native(wire[-1][2])]

    rows = [Message.user("first")]
    async with _client(wire, lambda n: _response(tag="ABCD"[n - 1] if n <= 4 else "reply")) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        for label in "ABCD":
            mint = without(rows, "A") if label == "D" else rows
            event = await _send(client, _request(mint))
            rows.extend(
                [
                    Message.assistant("portable output", provider_payload=event.provider_payload),
                    Message.user(f"after {label}"),
                ]
            )
        assert actual() == ["B", "C"]
        for omissions, expected in (
            (("A",), ["B", "C", "D"]),
            (("A", "B"), ["C", "D"]),
            (("A", "C"), ["B"]),
            ((), ["A", "B", "C"]),
        ):
            # In the last case the normalized tip includes A, but the attempt
            # that minted D did not send it. Equal tips alone are insufficient.
            await _send(client, _request(without(rows, *omissions)))
            assert actual() == expected


@pytest.mark.asyncio
async def test_latched_inline_ui_head_is_part_of_finalized_prefix(wire):
    initial = ChatRequest(
        model=THINKING_MODEL, messages=[Message.user("first")], inline_ui_hint="latched"
    )
    async with _client(wire, lambda _: _response(tag="A")) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        produced = await _send(client, initial)
        followup = initial.model_copy(
            update={
                "messages": [
                    *initial.messages,
                    Message.assistant(
                        "portable output", provider_payload=produced.provider_payload
                    ),
                    Message.user("next"),
                ]
            }
        )
        for hint, expected in (("latched", ["A"]), ("changed", []), (None, [])):
            await _send(client, followup.model_copy(update={"inline_ui_hint": hint}))
            body = wire[-1][2]
            assert body["messages"][0]["content"][0]["text"] == (hint or "first")
            assert [block["signature"] for block in _native(body)] == expected
            assert _portable(body)[-2:] == [
                ("assistant", [{"type": "text", "text": "portable output"}]),
                ("user", [{"type": "text", "text": "next"}]),
            ]


@pytest.mark.asyncio
async def test_synthetic_continuation_revalidates_without_erasing_native_suffix(wire):
    def answer(count):
        return _response(tag={1: "A", 2: "B", 3: "C"}.get(count, "reply"))

    def signatures(body):
        return [block["signature"] for block in _native(body)]

    async with _client(wire, answer) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        first, second = Message.user("first"), Message.user("second")
        event = await _send(client, _request([first]))
        a = Message.assistant("portable output", provider_payload=event.provider_payload)
        event = await _send(client, _request([first, a, second]))
        b = Message.assistant("portable output", provider_payload=event.provider_payload)
        event = await _send(client, _request([first, a, second, b]))
        mint = wire[-1][2]
        assert signatures(mint) == ["A", "B"]
        synthetic = _portable(mint)[-1]
        assert synthetic[0] == "user" and synthetic != _portable(mint)[-3]
        c = Message.assistant("portable output", provider_payload=event.provider_payload)
        next_user = Message.user("third")
        for omit, expected in ((None, ["A", "B", "C"]), (a, ["B", "C"]), (b, ["A"])):
            rows = [first, a, second, b, c, next_user]
            replay = [
                row.model_copy(update={"provider_payload": None}) if row is omit else row
                for row in rows
            ]
            await _send(client, _request(replay))
            body = wire[-1][2]
            assert signatures(body) == expected
            assert _portable(body) == _portable(mint) + [
                ("assistant", [{"type": "text", "text": "portable output"}]),
                ("user", [{"type": "text", "text": "third"}]),
            ]
        await _send(client, _request(rows, system_blocks=["changed"]))
        changed = wire[-1][2]
        assert signatures(changed) == []
        assert _portable(changed) == [row for row in _portable(body) if row != synthetic]


@pytest.mark.asyncio
async def test_recovers_continuation_anchor_from_later_portable_checkpoint(wire):
    def without_native(row):
        return row.model_copy(update={"provider_payload": None})

    def signatures(body):
        return [block["signature"] for block in _native(body)]

    async with _client(
        wire, lambda n: _response(tag={1: "A", 2: "B", 3: "C"}.get(n, "later"))
    ) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        first, second, third = (Message.user(text) for text in ("first", "second", "third"))
        event = await _send(client, _request([first]))
        a = Message.assistant("portable output", provider_payload=event.provider_payload)
        event = await _send(client, _request([first, a]))
        synthetic = _portable(wire[-1][2])[-1]
        b = Message.assistant("portable output", provider_payload=event.provider_payload)
        event = await _send(client, _request([first, a, b, second]))
        mint = wire[-1][2]
        assert signatures(mint) == ["A", "B"] and _portable(mint)[2] == synthetic
        c = Message.assistant("portable output", provider_payload=event.provider_payload)
        for earlier, expected in (
            ((a, b), ["A", "B", "C"]),
            ((without_native(a), b), ["B", "C"]),
            ((without_native(a), without_native(b)), ["C"]),
            ((a, without_native(b)), ["A"]),
        ):
            rows = [first, *earlier, second, c, third]
            await _send(client, _request(rows))
            body = wire[-1][2]
            assert signatures(body) == expected
            assert _portable(body) == _portable(mint) + [
                ("assistant", [{"type": "text", "text": "portable output"}]),
                ("user", [{"type": "text", "text": "third"}]),
            ]
        rows[0] = Message.user("edited first")
        await _send(client, _request(rows))
        assert not _native(wire[-1][2]) and synthetic not in _portable(wire[-1][2])


@pytest.mark.asyncio
async def test_exact_continuation_is_checked_after_prefix_splicing(wire):
    def answer(n):
        if n != 2:
            return _response(tag={1: "A", 3: "C"}.get(n, "later"))
        blank = [
            {"type": "content_block_start", "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_stop"},
        ]
        events = es.anthropic_events(text="portable output", extra_blocks=[_thinking("B"), blank])
        return httpx.Response(200, content=es.stream_bytes(events))

    def signatures(body):
        return [block["signature"] for block in _native(body)]

    async with _client(wire, answer) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        first, second, third = (Message.user(text) for text in ("first", "second", "third"))
        event = await _send(client, _request([first]))
        a = Message.assistant("portable output", provider_payload=event.provider_payload)
        event = await _send(client, _request([first, a]))
        b = Message.assistant("portable output", provider_payload=event.provider_payload)
        assert b.provider_payload is not None
        replay = b.provider_payload["native_replay"]
        assert FIELD not in replay and replay["continuation_prefix_sha256_v1"]
        legacy = a.model_copy(deep=True)
        assert legacy.provider_payload is not None
        del legacy.provider_payload["native_replay"][FIELD]
        tools = [build_read_tool()]
        event = await _send(client, _request([first, legacy, b, second], tools=tools))
        assert signatures(wire[-1][2]) == ["A", "B"]
        c = Message.assistant("portable output", provider_payload=event.provider_payload)
        rows = [first, legacy, b, second, c, third]
        await _send(client, _request(rows, tools=tools))
        unchanged = wire[-1][2]
        assert signatures(unchanged) == ["A", "B", "C"]
        rows[1] = a
        await _send(client, _request(rows, tools=tools))
        pruned = wire[-1][2]
        assert not _native(pruned)
        assert _portable(pruned) == _portable(unchanged)


@pytest.mark.asyncio
async def test_evidence_binding_and_prefix_mint_share_the_authorized_post(wire):
    request = _request([Message.user("first")])
    exact = bedrock_wire_identity(MODEL.model_id, "ca-central-1", KEY, (INERT_BEARER,))
    wrong = bedrock_wire_identity(MODEL.model_id, "ca-central-1", KEY, ("different-fixture",))
    async with _client(wire, lambda n: _response(input_tokens=None if n == 1 else 20)) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        request._evidence_binding = BedrockEvidenceBinding(expected=wrong)
        with pytest.raises(ProviderError):
            await _send(client, request)
        assert not wire and request._evidence_binding.selected is None
        request._evidence_binding = BedrockEvidenceBinding(expected=exact)
        incomplete = await _send(client, request)
        produced = await _send(client, request)
    assert len(wire) == 2 and request._evidence_binding.selected == exact
    assert incomplete.stop_reason == "incomplete" and incomplete.provider_payload is None
    assert produced.stop_reason == "stop" and FIELD in produced.provider_payload["native_replay"]


@pytest.mark.asyncio
async def test_proof_captures_final_body_before_awaiting_response(wire):
    tool = build_library_tool()
    original = tool.model_copy(deep=True)

    def answer(count):
        if count == 1:
            # A shared schema can be updated while HTTP is opening; no extra
            # reference to the request's mutable schema is valid proof.
            tool.parameters["description"] = "changed after the send"
        return _response()

    request = _request([Message.user("first")], tools=[tool])
    async with _client(wire, answer) as http:
        client = bedrock.BedrockAnthropicClient(http_client=http)
        produced = await _send(client, request)
        new_messages = [
            *request.messages,
            Message.assistant("portable output", provider_payload=produced.provider_payload),
            Message.user("next"),
        ]
        await _send(
            client, request.model_copy(update={"messages": new_messages, "tools": [original]})
        )
        await _send(client, request.model_copy(update={"messages": new_messages}))
    assert wire[0][2]["tools"] == wire[1][2]["tools"] != wire[2][2]["tools"]
    assert len(_native(wire[1][2])) == 1
    assert not _native(wire[2][2])


@pytest.mark.asyncio
async def test_rejected_image_retry_binds_only_the_successful_wire_attempt(wire):
    def answer(count):
        if count == 1:
            return httpx.Response(
                400,
                headers={"x-amzn-ErrorType": "ValidationException"},
                json={"message": "messages.0.content.1.image.source.base64: invalid image"},
            )
        return _response()

    user = Message.user("look")
    user.content.append(ImageContent(data="aW5lcnQtaW1hZ2UtZml4dHVyZQ=="))
    try:
        async with _client(wire, answer) as http:
            client = bedrock.BedrockAnthropicClient(http_client=http)
            produced = await _send(client, _request([user]))
            assert len(wire) == 2
            assert wire[0][2]["messages"][0]["content"][1]["type"] == "image"
            assert wire[1][2]["messages"][0]["content"][1]["type"] == "text"
            assert FIELD in produced.provider_payload["native_replay"]
            assistant = Message.assistant(
                "portable output", provider_payload=produced.provider_payload
            )
            await _send(client, _request([user, assistant, Message.user("continue")]))
        # The same replacement recurs before the replay; it must match the
        # second attempt, not the failed image-bearing original.
        assert _portable(wire[1][2])[0] == _portable(wire[2][2])[0]
        assert len(_native(wire[2][2])) == 1
    finally:
        forget_rejected_images()
