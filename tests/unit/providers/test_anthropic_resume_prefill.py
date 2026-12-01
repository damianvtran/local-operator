"""A disk-resumed Session exercises the real Anthropic HTTP/SSE path offline."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_operator.harness.types import (
    AbortSignal,
    AgentEndEvent,
    AgentEvent,
    AgentTool,
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    TextContent,
    ToolCall,
    ToolResult,
)
from local_operator.harness.wake import DueWake, WakeSchedule
from local_operator.providers.clients import AnthropicClient, client_for_spec
from local_operator.session.session import Session
from local_operator.session.transcript import Transcript

from .bedrock import eventstream as bedrock_events

pytestmark = pytest.mark.asyncio

_SONNET = "claude-sonnet-5-5"
_ERROR = (
    "This model does not support assistant message prefill. "
    "The conversation must end with a user message."
)
_PROVENANCE = "[harness continuation — not an operator message]"
_REPLY = "Synthetic continuation succeeded."
_THINKING = {"type": "thinking", "thinking": "Check the fixture.", "signature": "fixture-sig"}


def _sse(blocks: list[dict[str, Any]], *, stop: str = "end_turn") -> httpx.Response:
    events = [("message_start", {"message": {"id": "msg_fixture", "usage": {"input_tokens": 12}}})]
    for index, block in enumerate(blocks):
        events.append(("content_block_start", {"index": index, "content_block": block}))
        if block["type"] == "text":
            events.append(
                (
                    "content_block_delta",
                    {"index": index, "delta": {"type": "text_delta", "text": _REPLY}},
                )
            )
        events.append(("content_block_stop", {"index": index}))
    events.extend(
        [
            ("message_delta", {"delta": {"stop_reason": stop}, "usage": {"output_tokens": 6}}),
            ("message_stop", {}),
        ]
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(
            f"event: {kind}\ndata: {json.dumps(dict(payload, type=kind))}\n\n"
            for kind, payload in events
        ),
    )


def _reply() -> httpx.Response:
    return _sse([{"type": "text", "text": ""}])


def _capture(request: httpx.Request) -> dict[str, Any]:
    assert request.url == "https://api.anthropic.com/v1/messages"
    assert request.method == "POST"
    return json.loads(request.content)


def _provider_reply(body: dict[str, Any]) -> httpx.Response:
    if body["model"] == _SONNET and body["messages"][-1]["role"] != "user":
        return httpx.Response(
            400,
            json={"type": "error", "error": {"type": "invalid_request_error", "message": _ERROR}},
        )
    return _reply()


def _roles(body: dict[str, Any]) -> list[str]:
    return [row["role"] for row in body["messages"]]


def _stream(
    http: httpx.AsyncClient,
) -> Callable[[ChatRequest, AbortSignal | None], AsyncIterator[StreamEvent]]:
    client = AnthropicClient(http_client=http)

    def stream(request: ChatRequest, _signal: AbortSignal | None) -> AsyncIterator[StreamEvent]:
        return client.stream(request, "synthetic-key")

    return stream


def _without_cache_markers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "role": row["role"],
            "content": [
                {k: v for k, v in block.items() if k != "cache_control"} for block in row["content"]
            ],
        }
        for row in rows
    ]


@pytest.mark.parametrize(
    ("model_id", "trigger", "want_roles"),
    [
        (_SONNET, "continuation", ["user", "assistant", "user"]),
        (_SONNET, "filtered_result", ["user", "assistant", "user"]),
        (_SONNET, "typed", ["user", "assistant", "user", "user"]),
        (_SONNET, "peer", ["user", "assistant", "user"]),
        (_SONNET, "wake", ["user", "assistant", "user"]),
        ("claude-sonnet-4-5-20250929", "continuation", ["user", "assistant"]),
    ],
)
async def test_saved_session_messages_transport(
    tmp_path: Path, model_id: str, trigger: str, want_roles: list[str]
) -> None:
    directory = tmp_path / "synthetic-session"
    saved = Transcript(directory)
    history = [Message.user("Synthetic request"), Message.assistant("Synthetic saved answer")]
    saved_rows = [*history, Message.assistant(" \n")]
    if trigger == "filtered_result":
        saved_rows.extend(
            [
                Message.assistant(
                    "", tool_calls=[ToolCall(id="toolu_invalid", name="", arguments={})]
                ),
                Message(
                    role="tool",
                    tool_call_id="toolu_invalid",
                    content=[TextContent(text="invalid pair")],
                ),
            ]
        )
    await saved.append_messages(saved_rows)
    original_entries = [entry.payload for entry in saved.entries()]
    captured: list[tuple[dict[str, Any], int]] = []
    settled: asyncio.Future[AgentEndEvent] = asyncio.get_running_loop().create_future()

    def handler(request: httpx.Request) -> httpx.Response:
        body = _capture(request)
        response = _provider_reply(body)
        captured.append((body, response.status_code))
        return response

    def on_event(event: AgentEvent) -> None:
        if isinstance(event, AgentEndEvent) and not settled.done():
            settled.set_result(event)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        resumed = Session(
            model=ModelSpec(provider="anthropic", model_id=model_id),
            stream_fn=_stream(http),
            tools=[],
            transcript=Transcript(directory),
            system_blocks_provider=lambda: ["Synthetic system"],
        )
        resumed.subscribe(on_event)
        try:
            if trigger == "typed":
                await resumed.prompt("Synthetic typed follow-up")
            elif trigger == "peer":
                await resumed.receive_peer_message("Synthetic peer follow-up", wake=True)
            elif trigger == "wake":
                schedule = WakeSchedule(
                    id="w_fixture", message="Synthetic wake", next_due_at=0, created_at=0
                )
                await resumed._deliver_wake(
                    DueWake(schedule=schedule, occurrence=1, planned_total=1, final=True)
                )
            else:
                # Shared autonomous pipeline, with no new input row emitted.
                await resumed._prompt_messages([])
            end = await asyncio.wait_for(settled, timeout=5)
        finally:
            await resumed.dispose()

    observations = [(_roles(body), status) for body, status in captured]
    assert observations == [(want_roles, 200)], (observations, end)
    body = captured[0][0]
    last = body["messages"][-1]["content"]
    marked = model_id == _SONNET and trigger in ("continuation", "filtered_result")
    assert (_PROVENANCE in json.dumps(body, ensure_ascii=False)) is marked
    if marked:
        assert last[0]["text"].startswith(_PROVENANCE)
        assert "cache_control" not in last[0]
    elif trigger == "peer":
        assert "<peer-session-message" in last[0]["text"]
        assert "Synthetic peer follow-up" in last[0]["text"]
    elif trigger == "wake":
        assert "(alarm) Scheduled wake w_fixture" in last[0]["text"]
        assert "Synthetic wake" in last[0]["text"]
    reopened = Transcript(directory)
    entries = [entry.payload for entry in reopened.entries()]
    assert entries[: len(original_entries)] == original_entries
    assert _PROVENANCE not in json.dumps(entries, ensure_ascii=False)
    assert reopened.build_llm_history()[-1].text == _REPLY


async def test_signed_tool_step_keeps_continuation_in_wire_prefix(tmp_path: Path) -> None:
    directory = tmp_path / "synthetic-signed-session"
    saved = Transcript(directory)
    await saved.append_messages(
        [Message.user("Synthetic request"), Message.assistant("Saved answer")]
    )
    sent: list[dict[str, Any]] = []

    async def lookup(call_id: str, *_args: Any) -> ToolResult:
        return ToolResult(
            tool_call_id=call_id, content=[TextContent(text="Synthetic lookup result")]
        )

    def handler(request: httpx.Request) -> httpx.Response:
        body = _capture(request)
        sent.append(body)
        if len(sent) == 1 and _roles(body)[-1] == "user":
            return _sse(
                [
                    dict(_THINKING),
                    {"type": "tool_use", "name": "lookup", "id": "toolu_fixture", "input": {}},
                ],
                stop="tool_use",
            )
        return _provider_reply(body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        model = ModelSpec(
            provider="anthropic",
            model_id=_SONNET,
            reasoning_effort="medium",
            reasoning_efforts=("medium",),
        )
        resumed = Session(
            model=model,
            stream_fn=_stream(http),
            tools=[AgentTool(name="lookup", execute=lookup)],
            transcript=Transcript(directory),
            system_blocks_provider=lambda: ["Synthetic system"],
        )
        try:
            await resumed._prompt_messages([])
        finally:
            await resumed.dispose()

        assert len(sent) == 2
        first, followup = [_without_cache_markers(body["messages"]) for body in sent]
        assert [row["role"] for row in first] == ["user", "assistant", "user"]
        assert first[-1]["content"][0]["text"].startswith(_PROVENANCE)
        assert followup[: len(first)] == first
        signed, result = followup[len(first) :]
        assert signed["role"] == "assistant"
        assert signed["content"][0] == _THINKING
        use = signed["content"][1]
        assert result["role"] == "user"
        assert result["content"][0]["type"] == "tool_result"
        assert result["content"][0]["tool_use_id"] == use["id"] == "toolu_fixture"
        assert "Synthetic lookup result" in result["content"][0]["content"][0]["text"]
        reopened = Transcript(directory)
        assert _PROVENANCE not in json.dumps(
            [entry.payload for entry in reopened.entries()], ensure_ascii=False
        )
        assert reopened.build_llm_history()[-1].text == _REPLY

        # Replay the durable native state after a fresh Session opens, rather
        # than relying on the original client or its in-memory request.
        resumed = Session(
            model=model,
            stream_fn=_stream(http),
            tools=[AgentTool(name="lookup", execute=lookup)],
            transcript=reopened,
            system_blocks_provider=lambda: ["Synthetic system"],
        )
        try:
            await resumed.prompt("Synthetic typed turn after reopen")
        finally:
            await resumed.dispose()
        assert len(sent) == 3
        assert _without_cache_markers(sent[-1]["messages"])[: len(followup)] == followup

        # If a replay edit removes the anchor, don't replay a signature that
        # depended on it or manufacture a new anchor. The pair remains visible.
        edited = [
            message
            for message in reopened.build_llm_history()
            if isinstance(message, Message) and message.text != "Saved answer"
        ]
        client = AnthropicClient(http_client=http)
        request = ChatRequest(model=model, messages=[*edited, Message.user("After edit")])
        assert [event async for event in client.stream(request, "synthetic-key")]
        repaired = json.dumps(sent[-1], ensure_ascii=False)
        assert _PROVENANCE not in repaired
        assert _THINKING["signature"] not in repaired
        assert repaired.count("toolu_fixture") == 2


@pytest.mark.parametrize(
    ("provider", "model_id", "want_marker"),
    [
        ("bedrock", "global.anthropic.claude-sonnet-5-5", True),
        ("bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v1:0", False),
        ("openrouter", "anthropic/claude-sonnet-5.5", True),
        ("openrouter", "anthropic/claude-sonnet-4.5", False),
        ("radient", "anthropic/claude-sonnet-5.5", True),
        ("radient-key", "anthropic/claude-sonnet-5-5", True),
    ],
)
async def test_hosted_claude_transport(
    monkeypatch: pytest.MonkeyPatch, provider: str, model_id: str, want_marker: bool
) -> None:
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "synthetic-key")
    spec = ModelSpec(provider=provider, model_id=model_id)
    request = ChatRequest(
        model=spec, messages=[Message.user("Fixture"), Message.assistant("Saved")]
    )
    requests = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        assert http_request.method == "POST"
        body = json.loads(http_request.content)
        requests.append(body)
        if provider == "bedrock":
            assert http_request.url.path.endswith("/invoke-with-response-stream")
            assert body["anthropic_version"] == "bedrock-2023-05-31"
            return httpx.Response(
                200,
                content=bedrock_events.stream_bytes(bedrock_events.anthropic_events(text=_REPLY)),
            )
        assert http_request.url.path.endswith("/chat/completions")
        chunk = {"choices": [{"delta": {"content": _REPLY}, "finish_reason": "stop"}]}
        return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = client_for_spec(spec, http_client=http)
        key = "bedrock://env-bearer?region=us-west-2" if provider == "bedrock" else "synthetic-key"
        events = [event async for event in client.stream(request, key)]
    assert isinstance(events[-1], StreamEndEvent)
    assert "".join(event.delta for event in events if isinstance(event, StreamTextDelta)) == _REPLY
    assert len(requests) == 1
    assert _roles(requests[0]) == ["user", "assistant", *(["user"] if want_marker else [])]
    assert (_PROVENANCE in json.dumps(requests[0], ensure_ascii=False)) is want_marker
