"""Targeted tests for direct ``meta`` / ``meta-muse`` optimizations and reasoning telemetry.

Covers Spec §2.2:
- Visible fallback ``phase: "commentary"`` on known Meta Responses hosts only
  (absent/rejected native replay, aliased tool, blank text omitted, pure final
  unlabeled, never stamped on unknown OpenAI-compatible hosts).
- Outgoing Meta ``type: "reasoning"`` normalization guaranteeing ``summary: []``
  when absent/null while preserving existing summaries and ``encrypted_content``
  on the real second outbound HTTP request.
- ``tool_choice == "required"`` refused even when ``request.tools`` is empty.
- Diagnostic schema-name allowlist additions (``phase``, ``prompt_cache_key``,
  ``prompt_cache_retention``, ``output_index``) without leaking secrets.
- Known-vs-unknown ``reasoning_tokens_reported`` telemetry on both Chat and
  Responses usage parsing, JSON serialization, and usage folding.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from local_operator.harness.types import (
    AgentTool,
    ChatRequest,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamUsageEvent,
    TextContent,
    ToolCall,
    Usage,
)
from local_operator.model.configure import build_model_spec
from local_operator.providers.clients import OpenAICompatClient, client_for_spec
from local_operator.providers.failover import ProviderError
from local_operator.providers.meta_responses import MetaResponsesClient, tool_aliases
from local_operator.providers.replay import credential_scope, native_payload
from local_operator.session.frontend_state import _aggregate_usage, _folded_components

_PAYG_KEY = "LLM_1_fixture_payg_key"
_SUB_KEY = "LLM|1234|fixture_subscription_key"
_META_ENDPOINT = "https://api.meta.ai/v1/responses"


async def _never(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("wire fixtures never execute tools")


def _tool(name: str) -> AgentTool:
    return AgentTool(
        name=name,
        description=f"{name} tool",
        parameters={"type": "object", "properties": {"x": {"type": "string"}}},
        execute=_never,
    )


def _sse(*frames: dict[str, Any]) -> bytes:
    return "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames).encode("utf-8")


def _sub_usage_frame() -> dict[str, Any]:
    return {
        "type": "response.subscription_usage",
        "subscription": {"window": {"used_percent": 3, "resets_at": 1788431188}},
    }


def _unused_transport(_request: httpx.Request) -> httpx.Response:
    raise AssertionError("body-builder tests never send HTTP requests")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model_id", "api_key"),
    [
        ("meta", "muse-ember-1.1", _PAYG_KEY),
        ("meta", "muse-spark-1.3", _PAYG_KEY),
        ("meta-muse", "muse-wonder-1.0", _SUB_KEY),
    ],
)
async def test_meta_visible_fallback_stamps_commentary_phase_only_on_nonblank_text_with_calls(
    provider: str, model_id: str, api_key: str
) -> None:
    spec = build_model_spec(provider, model_id)
    scope = credential_scope(api_key)

    # 1. Absent native replay + nonblank text + aliased tool call -> phase: commentary
    absent_msg = Message.assistant(
        "Reading config now.",
        tool_calls=[ToolCall(id="call_1", name="read-file", arguments={"x": "a"})],
        stop_reason="toolUse",
    )
    # 2. Rejected native replay (wrong credential_scope) -> falls back to commentary phase
    bad_payload = native_payload(
        spec,
        _META_ENDPOINT,
        "openai-responses",
        [{"type": "reasoning", "id": "rs_old", "summary": [], "encrypted_content": "stale"}],
        "Retrying lookup.",
        [{"id": "call_2", "name": "read-file", "args": {"x": "b"}}],
        "wrong-scope",
    )
    rejected_msg = Message.assistant(
        "Retrying lookup.",
        tool_calls=[ToolCall(id="call_2", name="read-file", arguments={"x": "b"})],
        stop_reason="toolUse",
        provider_payload=bad_payload,
    )
    # 3. Whitespace-only assistant text with tool call -> NO message item emitted
    blank_msg = Message.assistant(
        "   \n\t ",
        tool_calls=[ToolCall(id="call_3", name="read-file", arguments={"x": "c"})],
        stop_reason="toolUse",
    )
    # 4. Pure final answer (no tool calls) -> remains unlabeled (no phase key)
    final_msg = Message.assistant("All checks passed.", stop_reason="stop")

    req = ChatRequest(
        model=spec,
        tools=[_tool("read-file")],
        messages=[
            Message.user("u1"),
            absent_msg,
            Message(role="tool", tool_call_id="call_1", content=[TextContent(text="r1")]),
            rejected_msg,
            Message(role="tool", tool_call_id="call_2", content=[TextContent(text="r2")]),
            blank_msg,
            Message(role="tool", tool_call_id="call_3", content=[TextContent(text="r3")]),
            final_msg,
            Message.user("u2"),
        ],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_unused_transport)) as http:
        client = client_for_spec(spec, http_client=http)
        assert isinstance(client, MetaResponsesClient)
        body = client._build_responses_body(req, scope=scope)
    wire_name = tool_aliases(req)["read-file"]
    inp = body["input"]

    assert inp[1] == {
        "type": "message",
        "role": "assistant",
        "phase": "commentary",
        "content": "Reading config now.",
    }
    assert inp[2]["type"] == "function_call" and inp[2]["name"] == wire_name
    assert inp[4] == {
        "type": "message",
        "role": "assistant",
        "phase": "commentary",
        "content": "Retrying lookup.",
    }
    assert inp[5]["type"] == "function_call" and inp[5]["name"] == wire_name
    # Blank text produced no assistant message before call_3.
    assert inp[7]["type"] == "function_call" and inp[7]["call_id"] == "call_3"
    # Pure final answer stays unlabeled.
    assert inp[9]["role"] == "assistant"
    assert "phase" not in inp[9]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "base_url", "model_id"),
    [
        ("openai", "https://api.openai.com/v1", "gpt-5"),
        ("openrouter", "https://openrouter.ai/api/v1", "meta/muse-ember-1.1"),
        ("custom-compat", "https://compat.example.test/v1", "muse-ember-1.1"),
    ],
)
async def test_non_meta_responses_hosts_never_receive_commentary_phase_fallback(
    provider: str, base_url: str, model_id: str
) -> None:
    spec = ModelSpec(
        provider=provider,
        model_id=model_id,
        supports_responses_api=True,
        supports_tools=True,
    )
    assistant = Message.assistant(
        "Checking file.",
        tool_calls=[ToolCall(id="call_1", name="read", arguments={"x": "1"})],
        stop_reason="toolUse",
    )
    req = ChatRequest(
        model=spec,
        tools=[_tool("read")],
        messages=[
            Message.user("u1"),
            assistant,
            Message(role="tool", tool_call_id="call_1", content=[TextContent(text="r1")]),
        ],
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_unused_transport)) as http:
        client = OpenAICompatClient(base_url, http_client=http, openai_api="responses")
        body = client._build_responses_body(req, scope=credential_scope("key"))
    assert body["input"][1] == {"role": "assistant", "content": "Checking file."}
    assert "phase" not in body["input"][1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model_id", "api_key"),
    [
        ("meta", "muse-ember-1.1", _PAYG_KEY),
        ("meta-muse", "muse-wonder-1.0", _SUB_KEY),
    ],
)
async def test_meta_second_outbound_request_normalizes_missing_summary_and_keeps_existing(
    provider: str, model_id: str, api_key: str
) -> None:
    """Verify the real second outbound HTTP request supplies ``summary: []`` for
    reasoning items missing summary while keeping existing summaries and encrypted_content."""
    spec = build_model_spec(provider, model_id)
    turn1_frames = [
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "output": [
                    # Missing summary key
                    {
                        "type": "reasoning",
                        "id": "rs_no_summary",
                        "encrypted_content": "ENC_A",
                    },
                    # Existing non-empty summary preserved verbatim
                    {
                        "type": "reasoning",
                        "id": "rs_with_summary",
                        "summary": [{"type": "summary_text", "text": "Plan step"}],
                        "encrypted_content": "ENC_B",
                    },
                    {
                        "type": "message",
                        "role": "assistant",
                        "phase": "commentary",
                        "content": [{"type": "output_text", "text": "Running tool."}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "read_file",
                        "arguments": '{"x":"1"}',
                    },
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        },
    ]
    turn2_frames = [
        {
            "type": "response.completed",
            "response": {
                "id": "resp_2",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Done."}],
                    }
                ],
                "usage": {"input_tokens": 20, "output_tokens": 3},
            },
        }
    ]
    if provider == "meta-muse":
        turn1_frames.append(_sub_usage_frame())
        turn2_frames.append(_sub_usage_frame())

    sent_bodies: list[dict[str, Any]] = []

    def _handle(req: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(req.content))
        frames = turn1_frames if len(sent_bodies) == 1 else turn2_frames
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(*frames),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handle)) as http:
        client = client_for_spec(spec, http_client=http)
        req1 = ChatRequest(
            model=spec,
            tools=[_tool("read_file")],
            messages=[Message.user("inspect")],
        )
        events1 = [e async for e in client.stream(req1, api_key)]
        end1 = next(e for e in events1 if isinstance(e, StreamEndEvent))
        # Durable JSON round-trip of the persisted Message
        assistant1 = Message.model_validate_json(
            Message.assistant(
                "Running tool.",
                tool_calls=[ToolCall(id="call_1", name="read_file", arguments={"x": "1"})],
                stop_reason=end1.stop_reason,
                provider_payload=end1.provider_payload,
            ).model_dump_json()
        )
        req2 = ChatRequest(
            model=spec,
            tools=[_tool("read_file")],
            messages=[
                Message.user("inspect"),
                assistant1,
                Message(role="tool", tool_call_id="call_1", content=[TextContent(text="ok")]),
            ],
        )
        _ = [e async for e in client.stream(req2, api_key)]

    assert len(sent_bodies) == 2
    replayed_items = sent_bodies[1]["input"]
    r0 = next(it for it in replayed_items if it.get("id") == "rs_no_summary")
    r1 = next(it for it in replayed_items if it.get("id") == "rs_with_summary")
    msg = next(
        it for it in replayed_items if it.get("type") == "message" and it.get("role") == "assistant"
    )
    assert r0 == {
        "type": "reasoning",
        "id": "rs_no_summary",
        "summary": [],
        "encrypted_content": "ENC_A",
    }
    assert r1 == {
        "type": "reasoning",
        "id": "rs_with_summary",
        "summary": [{"type": "summary_text", "text": "Plan step"}],
        "encrypted_content": "ENC_B",
    }
    assert msg["phase"] == "commentary"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model_id"),
    [("meta", "muse-ember-1.1"), ("meta-muse", "muse-wonder-1.0")],
)
@pytest.mark.parametrize("tools", [(), ("read_file",)])
async def test_meta_rejects_tool_choice_required_with_and_without_tools(
    provider: str, model_id: str, tools: tuple[str, ...]
) -> None:
    spec = build_model_spec(provider, model_id)
    req = ChatRequest(
        model=spec,
        messages=[Message.user("hi")],
        tools=[_tool(name) for name in tools],
        tool_choice="required",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_unused_transport)) as http:
        client = client_for_spec(spec, http_client=http)
        assert isinstance(client, MetaResponsesClient)
        with pytest.raises(ProviderError) as exc:
            client._build_responses_body(req)
    assert exc.value.status == 400
    assert exc.value.request_sent is False
    assert exc.value.retryable is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("param", "expected_in_message"),
    [
        ("input[1].phase", True),
        ("prompt_cache_key", True),
        ("prompt_cache_retention", True),
        ("output[0].output_index", True),
        ("input[1].phase.LLM_secret_leak", False),
        ("arbitrary_unknown_field", False),
    ],
)
async def test_meta_diagnostic_allowlist_accepts_new_schema_names_and_blocks_secrets(
    param: str, expected_in_message: bool
) -> None:
    spec = build_model_spec("meta", "muse-ember-1.1")

    def _reject(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_value",
                    "param": param,
                    "message": _PAYG_KEY,
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_reject)) as http:
        client = client_for_spec(spec, http_client=http)
        req = ChatRequest(model=spec, messages=[Message.user("hi")])
        with pytest.raises(ProviderError) as exc:
            _ = [e async for e in client.stream(req, _PAYG_KEY)]
    assert (param in exc.value.message) is expected_in_message
    assert _PAYG_KEY not in exc.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("details", "expected_tokens", "expected_reported"),
    [
        ({"reasoning_tokens": 0}, 0, True),
        ({"reasoning_tokens": 42}, 42, True),
        ({}, 0, False),
        (None, 0, False),
        ({"reasoning_tokens": None}, 0, False),
        ({"reasoning_tokens": -5}, 0, False),
        ({"reasoning_tokens": True}, 0, False),
        ({"reasoning_tokens": "0"}, 0, False),
        ({"reasoning_tokens": 1.5}, 0, False),
    ],
)
async def test_reasoning_tokens_reported_telemetry_on_chat_and_responses(
    details: Any, expected_tokens: int, expected_reported: bool
) -> None:
    # 1. Chat completions wire
    chat_usage: dict[str, Any] = {"prompt_tokens": 10, "completion_tokens": 50}
    if details is not None:
        chat_usage["completion_tokens_details"] = details
    chat_choice_frame = {
        "id": "c1",
        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
    }
    chat_sse = (
        f"data: {json.dumps(chat_choice_frame)}\n\n"
        f"data: {json.dumps({'id': 'c1', 'choices': [], 'usage': chat_usage})}\n\n"
        "data: [DONE]\n\n"
    ).encode("utf-8")
    chat_spec = ModelSpec(provider="radient", model_id="auto")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, content=chat_sse, headers={"content-type": "text/event-stream"}
            )
        )
    ) as http:
        chat_client = OpenAICompatClient("https://api.radienthq.com/v1", http_client=http)
        chat_events = [
            e
            async for e in chat_client.stream(
                ChatRequest(model=chat_spec, messages=[Message.user("hi")]), "key"
            )
        ]
    chat_u = next(e.usage for e in chat_events if isinstance(e, StreamUsageEvent))
    assert chat_u.reasoning_tokens == expected_tokens
    assert chat_u.reasoning_tokens_reported is expected_reported
    chat_dumped = json.loads(chat_u.model_dump_json())
    assert ("reasoning_tokens_reported" in chat_dumped) is expected_reported
    if expected_reported:
        assert chat_dumped["reasoning_tokens_reported"] is True
    assert Usage.model_validate(chat_dumped).reasoning_tokens_reported is expected_reported

    # 2. Responses wire (direct Meta PAYG)
    resp_usage: dict[str, Any] = {"input_tokens": 10, "output_tokens": 50}
    if details is not None:
        resp_usage["output_tokens_details"] = details
    resp_sse = _sse(
        {
            "type": "response.completed",
            "response": {
                "id": "r1",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": resp_usage,
            },
        }
    )
    meta_spec = build_model_spec("meta", "muse-ember-1.1")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, content=resp_sse, headers={"content-type": "text/event-stream"}
            )
        )
    ) as http:
        meta_client = client_for_spec(meta_spec, http_client=http)
        resp_events = [
            e
            async for e in meta_client.stream(
                ChatRequest(model=meta_spec, messages=[Message.user("hi")]), _PAYG_KEY
            )
        ]
    resp_u = next(e.usage for e in resp_events if isinstance(e, StreamUsageEvent))
    assert resp_u.reasoning_tokens == expected_tokens
    assert resp_u.reasoning_tokens_reported is expected_reported
    resp_dumped = json.loads(resp_u.model_dump_json())
    assert ("reasoning_tokens_reported" in resp_dumped) is expected_reported


def test_reasoning_tokens_reported_folds_honestly() -> None:
    u_zero_known = Usage(
        provider="meta",
        model_id="muse-ember-1.1",
        output_tokens=10,
        reasoning_tokens=0,
        reasoning_tokens_reported=True,
    )
    u_nonzero_known = Usage(
        provider="meta",
        model_id="muse-ember-1.1",
        output_tokens=20,
        reasoning_tokens=7,
        reasoning_tokens_reported=True,
    )
    u_unknown = Usage(
        provider="meta",
        model_id="muse-ember-1.1",
        output_tokens=15,
        reasoning_tokens=0,
        reasoning_tokens_reported=False,
    )
    assert _aggregate_usage([u_zero_known, u_nonzero_known]).reasoning_tokens_reported is True
    assert _aggregate_usage([u_zero_known, u_unknown]).reasoning_tokens_reported is False
    assert _folded_components([u_zero_known, u_nonzero_known])[0].reasoning_tokens_reported is True
    assert _folded_components([u_zero_known, u_unknown])[0].reasoning_tokens_reported is False
