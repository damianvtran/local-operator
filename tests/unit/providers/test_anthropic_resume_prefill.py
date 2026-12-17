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
from local_operator.session.transcript import (
    INLINE_UI_HEAD_LATCH_CUSTOM_TYPE,
    Transcript,
)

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
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"message": {"id": "msg_fixture", "usage": {"input_tokens": 12}}})
    ]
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
    http: httpx.AsyncClient, *, head_hint: str | None = None
) -> Callable[[ChatRequest, AbortSignal | None], AsyncIterator[StreamEvent]]:
    client = AnthropicClient(http_client=http)

    def stream(request: ChatRequest, _signal: AbortSignal | None) -> AsyncIterator[StreamEvent]:
        if head_hint is not None:
            request = request.model_copy(update={"inline_ui_hint": head_hint})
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
                # Peer wake schedules the real prompt on a background task.
                # Join that task rather than racing its first cold import.
                prior_tasks = set(resumed._background_tasks)
                delivery = await resumed.receive_peer_message("Synthetic peer follow-up", wake=True)
                assert delivery.delivery["committed"]
                await asyncio.gather(*(resumed._background_tasks - prior_tasks))
                assert settled.done()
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
    reply = reopened.build_llm_history()[-1]
    assert isinstance(reply, Message) and reply.text == _REPLY


async def test_signed_tool_step_keeps_continuation_in_wire_prefix(tmp_path: Path) -> None:
    directory = tmp_path / "synthetic-signed-session"
    saved = Transcript(directory)
    foreign = "fixture.foreign"
    await saved.append_messages(
        [
            Message.user("Synthetic request"),
            Message.assistant(
                "",
                tool_calls=[
                    ToolCall(id=foreign, name="lookup", arguments={"cache_control": "tool input"}),
                    ToolCall(id="toolu_prior", name="lookup", arguments={}),
                ],
            ),
            Message(role="tool", tool_call_id=foreign, content=[TextContent(text="Prior one")]),
            Message(
                role="tool", tool_call_id="toolu_prior", content=[TextContent(text="Prior two")]
            ),
            Message.assistant("Saved answer"),
        ]
    )
    sent: list[dict[str, Any]] = []
    head_hint = "Synthetic fixed head hint"
    # The fake stream below pins the hint at the head on every request, which in
    # production is the conversation's persisted latch (``_inline_ui_head_hint``).
    # Seed that row so the reopened session sees the same state its signed
    # history was produced under instead of starting a latch over it.
    await saved.append_custom(
        INLINE_UI_HEAD_LATCH_CUSTOM_TYPE, {"text": head_hint, "compaction_id": None}
    )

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
                    {"type": "text", "text": ""},
                    {"type": "tool_use", "name": "lookup", "id": "toolu_fixture", "input": {}},
                ],
                stop="tool_use",
            )
        rows = _without_cache_markers(body["messages"])
        first = _without_cache_markers(sent[0]["messages"])
        for index, row in enumerate(rows):
            if _THINKING in row["content"] and (
                rows[:index] != first
                or [b["text"] for b in body.get("system", [])]
                != [b["text"] for b in sent[0].get("system", [])]
            ):
                return httpx.Response(
                    400,
                    json={"error": {"message": "Content that preceded this block is missing"}},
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
            stream_fn=_stream(http, head_hint=head_hint),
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
        assert [row["role"] for row in first] == [
            "user",
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
        ]
        assert first[0]["content"][0]["text"] == head_hint
        aliased = first[2]["content"][0]
        assert aliased["id"].startswith("toolu_lop_")
        assert aliased["input"] == {"cache_control": "tool input"}
        assert [block["tool_use_id"] for block in first[3]["content"]] == [
            aliased["id"],
            "toolu_prior",
        ]
        assert first[-1]["content"][0]["text"].startswith(_PROVENANCE)
        assert followup[: len(first)] == first
        signed, result = followup[len(first) :]
        assert signed["role"] == "assistant"
        assert signed["content"][0] == _THINKING
        assert signed["content"][1] == {"type": "text", "text": _REPLY}
        use = signed["content"][2]
        assert result["role"] == "user"
        assert result["content"][0]["type"] == "tool_result"
        assert result["content"][0]["tool_use_id"] == use["id"] == "toolu_fixture"
        assert "Synthetic lookup result" in result["content"][0]["content"][0]["text"]
        reopened = Transcript(directory)
        assert _PROVENANCE not in json.dumps(
            [entry.payload for entry in reopened.entries()], ensure_ascii=False
        )
        reply = reopened.build_llm_history()[-1]
        assert isinstance(reply, Message) and reply.text == _REPLY

        # Replay the durable native state after a fresh Session opens, rather
        # than relying on the original client or its in-memory request.
        resumed = Session(
            model=model,
            stream_fn=_stream(http, head_hint=head_hint),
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

        # IDs can survive an edit/projection; that is not proof that the
        # bytes still match. Also cover a missing anchor and each signed head.
        history = [m for m in reopened.build_llm_history() if isinstance(m, Message)]
        system = [block["text"] for block in sent[0]["system"]]
        removed = [m for m in history if m.text != "Saved answer"]
        edited = [
            (
                m.model_copy(update={"content": [TextContent(text="Edited answer")]})
                if m.text == "Saved answer"
                else m
            )
            for m in history
        ]
        assert [m.id for m in edited] == [m.id for m in history]
        assert any(m.text == "Edited answer" for m in edited)
        client = AnthropicClient(http_client=http)
        for messages, system_blocks, hint in (
            (edited, system, head_hint),
            (removed, system, head_hint),
            (history, ["Changed system"], head_hint),
            (history, system, "Changed head hint"),
        ):
            request = ChatRequest(
                model=model,
                messages=[*messages, Message.user("After edit")],
                system_blocks=system_blocks,
                inline_ui_hint=hint,
            )
            events = [event async for event in client.stream(request, "synthetic-key")]
            assert isinstance(events[-1], StreamEndEvent) and events[-1].error is None
            wire = _without_cache_markers(sent[-1]["messages"])
            assert _PROVENANCE not in json.dumps(wire, ensure_ascii=False)
            repaired, tool_result = next(
                (row, wire[index + 1]) for index, row in enumerate(wire) if use in row["content"]
            )
            assert repaired["content"] == [{"type": "text", "text": _REPLY}, use]
            assert tool_result == result
            assert _THINKING["signature"] not in json.dumps(wire)


@pytest.mark.parametrize(
    ("provider", "model_id", "base_url", "want_marker"),
    [
        ("anthropic-key", _SONNET, None, True),
        ("bedrock", "global.anthropic.claude-sonnet-5-5", None, True),
        ("bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v1:0", None, False),
        ("openrouter", "anthropic/claude-sonnet-5.5", None, True),
        ("openrouter", "anthropic/claude-sonnet-4.5", None, False),
        ("radient", "anthropic/claude-sonnet-5.5", None, True),
        ("radient-key", "anthropic/claude-sonnet-5-5", None, True),
        ("anthropic", _SONNET, "https://unaudited.invalid", False),
        ("radient", "anthropic/claude-sonnet-5.5", "https://unaudited.invalid", False),
        ("bedrock", "global.anthropic.claude-sonnet-5-5", "https://unaudited.invalid", False),
    ],
)
async def test_hosted_claude_transport(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model_id: str,
    base_url: str | None,
    want_marker: bool,
) -> None:
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "synthetic-key")
    if provider == "bedrock" and base_url:
        monkeypatch.setenv("LOP_BEDROCK_ENDPOINT_URL", base_url)
    spec = ModelSpec(provider=provider, model_id=model_id, base_url=base_url)
    request = ChatRequest(
        model=spec, messages=[Message.user("Fixture"), Message.assistant("Saved")]
    )
    requests = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        assert http_request.method == "POST"
        if base_url:
            assert str(http_request.url).startswith(base_url + "/")
        body = json.loads(http_request.content)
        requests.append(body)
        if provider in ("anthropic", "anthropic-key"):
            assert http_request.url.path == "/v1/messages"
            return _reply()
        if provider == "bedrock":
            if not base_url:
                assert http_request.url.host == "bedrock-runtime.us-west-2.amazonaws.com"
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
