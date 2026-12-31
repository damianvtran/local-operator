"""Wire client tests against httpx.MockTransport SSE fixtures. No network."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import unicodedata
from collections.abc import Sequence
from typing import Any, Literal

import httpx
import pytest

from local_operator.compaction.thresholds import (
    CompactionSettings,
    resolve_threshold_tokens,
)
from local_operator.harness.types import (
    DEFAULT_TURN_OUTPUT_TOKENS,
    AgentTool,
    AudioContent,
    ChatRequest,
    ImageContent,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamProseEndEvent,
    StreamReasoningDelta,
    StreamStartEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsageEvent,
    TextContent,
    ToolCall,
    ToolContext,
    ToolResult,
)
from local_operator.providers.clients import (
    DEFAULT_ESTIMATE_SLOPE,
    EMPTY_USER_TEXT,
    MIN_OUTPUT_TOKENS,
    OUTPUT_CLAMP_SAFETY_MARGIN,
    AnthropicClient,
    GoogleClient,
    MockClient,
    OpenAICompatClient,
    WireCannotCarryAudio,
    _anthropic_stream_error,
    _effective_max_tokens,
    _estimate_slope,
    _estimated_prompt_tokens,
    _is_empty_assistant,
    _message_to_openai,
    _messages_to_openai_responses,
    _output_reserve_tokens,
    client_for_spec,
    raise_for_status,
)
from local_operator.providers.failover import ProviderError
from local_operator.tools.registry import create_tools

pytestmark = pytest.mark.asyncio


def _sse(payloads: Sequence[dict[str, Any] | str]) -> bytes:
    """Render an SSE body (dicts as data JSON, strings verbatim)."""
    lines = []
    for payload in payloads:
        data = payload if isinstance(payload, str) else json.dumps(payload)
        lines.append(f"data: {data}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def _spec(provider: str = "openai", model_id: str = "gpt-4o") -> ModelSpec:
    return ModelSpec(provider=provider, model_id=model_id)


async def _collect(stream: Any) -> list[Any]:
    return [event async for event in stream]


@pytest.mark.parametrize("provider", ["kimi", "kimi-wechat"])
async def test_kimi_login_flavours_send_the_same_device_identity(
    provider: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The outgoing streaming URL stays Kimi's; only request identity is aliased."""
    from local_operator.providers.oauth.kimi import kimi_common_headers

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    expected = kimi_common_headers()
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            content=_sse(
                [
                    {
                        "id": "chatcmpl-synthetic",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "k3",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    from local_operator.providers.auth_store import OAuthAccess

    spec = _spec(provider=provider, model_id="k3")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = client_for_spec(spec, http_client=http)
        await _collect(
            client.stream(
                ChatRequest(model=spec, messages=[Message.user("synthetic")]),
                "synthetic-oauth",
                OAuthAccess(credential_id=1, kind="oauth", access_token="synthetic-oauth"),
            )
        )
    assert len(captured) == 1
    request = captured[0]
    assert str(request.url) == "https://api.kimi.com/coding/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer synthetic-oauth"
    fingerprint = {name: value for name, value in expected.items() if name.startswith("X-Msh-")}
    assert len(fingerprint) == 6
    assert all(request.headers.get(name) == value for name, value in fingerprint.items())


# ---------------------------------------------------------------------------
# OpenAI-compatible
# ---------------------------------------------------------------------------


def _openai_sse_with_tool_call() -> bytes:
    return _sse(
        [
            {"id": "chatcmpl-1", "choices": [{"delta": {"content": "Hello"}, "index": 0}]},
            {
                "id": "chatcmpl-1",
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "call_abc", "function": {"name": "get_weather"}}
                            ]
                        },
                        "index": 0,
                    }
                ],
            },
            {
                "id": "chatcmpl-1",
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]
                        },
                        "index": 0,
                    }
                ],
            },
            {
                "id": "chatcmpl-1",
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [{"index": 0, "function": {"arguments": ' "Paris"}'}}]
                        },
                        "index": 0,
                        "finish_reason": "tool_calls",
                    }
                ],
            },
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 12},
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            },
        ]
    )


async def test_openai_compat_text_tool_usage() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200, content=_openai_sse_with_tool_call(), headers={"content-type": "text/event-stream"}
        )

    transport = httpx.MockTransport(handler)
    client = OpenAICompatClient(
        "https://api.test.example/v1", http_client=httpx.AsyncClient(transport=transport)
    )
    request = ChatRequest(
        model=_spec(),
        system_blocks=["be brief"],
        messages=[Message.user("weather in paris?")],
    )
    events = await _collect(client.stream(request, "sk-test"))

    assert captured["url"] == "https://api.test.example/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test"
    assert captured["body"]["stream"] is True
    assert captured["body"]["messages"][0] == {"role": "system", "content": "be brief"}
    assert captured["body"]["messages"][1]["content"] == "weather in paris?"

    texts = [e.delta for e in events if isinstance(e, StreamTextDelta)]
    assert texts == ["Hello"]

    tool_events = [e for e in events if isinstance(e, StreamToolCallDelta)]
    assert any(e.id == "call_abc" for e in tool_events)
    assert any(e.name == "get_weather" for e in tool_events)
    assembled = "".join(e.argument_delta for e in tool_events if e.argument_delta)
    assert json.loads(assembled) == {"city": "Paris"}

    usage_events = [e for e in events if isinstance(e, StreamUsageEvent)]
    assert usage_events and usage_events[0].usage.input_tokens == 40
    assert usage_events[0].usage.cache_read_tokens == 12  # prompt_tokens_details.cached_tokens
    # completion_tokens_details.reasoning_tokens is the thinking slice of the
    # completion, a subset of output that analytics splits out.
    assert usage_events[0].usage.reasoning_tokens == 3

    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.stop_reason == "toolUse"
    assert end.usage is not None and end.usage.output_tokens == 7


async def test_openai_compat_surfaces_the_reasoning_channel() -> None:
    """Reasoning is REPLAYED and was never REPORTED, which is a diagnosis hole.

    The client accumulates ``reasoning_content``/``reasoning`` so it can replay
    the model's own thinking in later requests, but it emitted no event for it,
    so a caller watching the stream could not tell "the model thought for the
    whole budget and said nothing" from "we threw away what it said". Both
    spell an empty reply, and they call for opposite responses. Asserted beside
    the text channel because the point is that the two are distinguishable: the
    reasoning fragments surface as reasoning, and the visible text is still only
    the visible text.
    """

    body = _sse(
        [
            {
                "id": "chatcmpl-r1",
                "choices": [{"delta": {"reasoning_content": "weighing "}, "index": 0}],
            },
            {"id": "chatcmpl-r1", "choices": [{"delta": {"reasoning": "options"}, "index": 0}]},
            {
                "id": "chatcmpl-r1",
                "choices": [{"delta": {"content": "done"}, "index": 0, "finish_reason": "stop"}],
            },
        ]
    )
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    client = OpenAICompatClient(
        "https://api.test.example/v1", http_client=httpx.AsyncClient(transport=transport)
    )
    request = ChatRequest(model=_spec(), system_blocks=["be brief"], messages=[Message.user("hi")])

    events = await _collect(client.stream(request, "sk-test"))

    assert [event.delta for event in events if isinstance(event, StreamReasoningDelta)] == [
        "weighing ",
        "options",
    ]
    # The reasoning did NOT leak onto the visible channel: nothing renders it.
    assert [event.delta for event in events if isinstance(event, StreamTextDelta)] == ["done"]


@pytest.mark.parametrize(
    ("provider_field", "cached"),
    [("cached_tokens", 12), ("prompt_cache_hit_tokens", 12)],
)
async def test_openai_compat_normalizes_provider_specific_cache_hits(
    provider_field: str, cached: int
) -> None:
    """Kimi and DeepSeek expose cache hits beside ``prompt_tokens``.

    Missing these aliases prices the cached prefix at the full input rate, which
    is the reported per-session cost inflation this regression reproduces.
    """
    body = _sse(
        [
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 7,
                    provider_field: cached,
                },
            }
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    client = OpenAICompatClient(
        "https://api.test.example/v1", http_client=httpx.AsyncClient(transport=transport)
    )
    events = await _collect(
        client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
    )

    usage = [event.usage for event in events if isinstance(event, StreamUsageEvent)][-1]
    assert usage.input_tokens == 40
    assert usage.cache_read_tokens == 12
    assert usage.context_tokens == 40


@pytest.mark.parametrize(
    ("reported", "expected"),
    [(None, None), (0, 0), (12, 12), (True, None), (-1, None), (0.1, None), ("bad", None)],
)
async def test_openai_compat_preserves_cache_counter_presence(
    reported: Any, expected: int | None
) -> None:
    usage_body: dict[str, Any] = {"prompt_tokens": 30000, "completion_tokens": 7}
    if reported is not None:
        usage_body["prompt_tokens_details"] = {"cached_tokens": reported}
    body = _sse([{"choices": [], "usage": usage_body}])
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://api.test.example/v1", http_client=http)
        events = await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
    usage = [event.usage for event in events if isinstance(event, StreamUsageEvent)][-1]
    assert usage.cache_read_tokens == (expected or 0)
    assert usage._cache_read_reported is (expected is not None)
    assert usage.model_copy()._cache_read_reported is (expected is not None)
    assert usage.model_copy(deep=True)._cache_read_reported is (expected is not None)
    from local_operator.providers.failover import _stamp_serving_spec

    stamped = _stamp_serving_spec(StreamUsageEvent(usage=usage), _spec())
    assert isinstance(stamped, StreamUsageEvent)
    assert stamped.usage._cache_read_reported is (expected is not None)
    assert "cache_read_reported" not in usage.model_dump()
    # Replayed numeric zero has no reliable provenance and must stay unknown.
    assert type(usage).model_validate(usage.model_dump())._cache_read_reported is None


@pytest.mark.parametrize(
    ("raw", "known"),
    [
        ({}, False),
        ({"prompt_tokens": 12}, False),
        ({"completion_tokens": 7}, False),
        ({"prompt_tokens": 0, "completion_tokens": 0}, True),
        ({"prompt_tokens": 12, "completion_tokens": 7}, True),
        ({"cost": 0.0}, True),
    ],
)
async def test_evaluation_prices_only_complete_compat_usage(
    raw: dict[str, Any], known: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.evaluation.runner.provider_client import _usage_from
    from local_operator.model import configure

    # This checks the adapter and the static table, never discovery or a live API.
    monkeypatch.setattr(configure, "refresh_model_info_background", lambda *_: None)
    # Isolate token presence from service-tier uncertainty: the finish and
    # trailer both state the authoritative default tier.
    body = _sse(
        [
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "service_tier": "default"},
            {"choices": [], "usage": raw, "service_tier": "default"},
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        events = await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
    usage = [event.usage for event in events if isinstance(event, StreamUsageEvent)][-1]
    _, _, cost_known = _usage_from(
        usage, requested_provider="openai", requested_model_id="gpt-6-astra"
    )
    assert cost_known is known
    assert usage.model_copy(deep=True)._token_counts_reported is usage._token_counts_reported
    assert "_token_counts_reported" not in usage.model_dump()


@pytest.mark.parametrize(
    ("finish_tier", "trailer_tier", "known", "micros"),
    [
        ("priority", "default", False, 0),
        ("default", "priority", False, 0),
        ("priority", None, True, 3_000_000),
        (None, "default", True, 1_500_000),
        (None, "priority", True, 3_000_000),
        (None, None, False, 0),
    ],
)
async def test_evaluation_chat_uses_terminal_service_tier(
    finish_tier: str | None,
    trailer_tier: str | None,
    known: bool,
    micros: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.evaluation.runner.provider_client import _usage_from
    from local_operator.model import configure

    monkeypatch.setattr(configure, "refresh_model_info_background", lambda *_: None)
    finish: dict[str, Any] = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    trailer: dict[str, Any] = {
        "choices": [],
        "usage": {"prompt_tokens": 100_000, "completion_tokens": 10_000},
    }
    if finish_tier is not None:
        finish["service_tier"] = finish_tier
    if trailer_tier is not None:
        trailer["service_tier"] = trailer_tier
    body = _sse(
        [{"choices": [{"delta": {"content": "ok"}}], "service_tier": "priority"}, finish, trailer]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        spec = _spec(provider="openai").model_copy(
            update={"model_id": "gpt-6-astra", "supports_responses_api": False}
        )
        events = await _collect(
            client.stream(ChatRequest(model=spec, messages=[Message.user("hi")]), "synthetic")
        )
    usage = next(event.usage for event in events if isinstance(event, StreamUsageEvent))
    _, actual, cost_known = _usage_from(
        usage, requested_provider="openai", requested_model_id="gpt-6-astra"
    )
    assert cost_known is known
    assert actual == micros


async def test_openai_compat_prefers_standard_cache_detail_over_alias() -> None:
    """A compatibility alias must not double-count a standard cache detail."""
    body = _sse(
        [
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 7,
                    "cached_tokens": 20,
                    "prompt_cache_hit_tokens": 30,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            }
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    client = OpenAICompatClient(
        "https://api.test.example/v1", http_client=httpx.AsyncClient(transport=transport)
    )
    events = await _collect(
        client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
    )

    usage = [event.usage for event in events if isinstance(event, StreamUsageEvent)][-1]
    assert usage.cache_read_tokens == 0


async def test_openai_compat_mid_stream_error_chunk_raises_named_error() -> None:
    """OpenRouter mid-stream failures arrive in-band on HTTP 200.

    The gateway commits 200 before the upstream dies, so the failure is a
    ``chat.completion.chunk`` with a top-level ``error`` object and
    ``finish_reason: "error"``. The parser must raise it NAMED (status,
    message, retryability) so the failover driver can journal, retry and
    rotate — the old behaviour dropped the object and the turn died as a
    wordless interruption.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                [
                    {"id": "gen-1", "choices": [{"delta": {"content": "Gate"}, "index": 0}]},
                    {
                        "id": "gen-1",
                        "object": "chat.completion.chunk",
                        "provider": "OpenAI",
                        "error": {
                            "code": 429,
                            "message": "Rate limit exceeded",
                            "metadata": {"error_type": "rate_limit_exceeded"},
                        },
                        "choices": [
                            {"index": 0, "delta": {"content": ""}, "finish_reason": "error"}
                        ],
                    },
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProviderError) as excinfo:
        await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
    error = excinfo.value
    assert error.status == 429
    assert error.retryable is True
    assert error.kind == "quota"
    assert "Rate limit exceeded" in str(error)


async def test_openai_compat_mid_stream_error_chunk_unwraps_upstream_raw() -> None:
    """A 502-class chunk carries the upstream text in ``metadata.raw``."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                [
                    {
                        "id": "gen-2",
                        "error": {
                            "code": 502,
                            "message": "Provider returned error",
                            "metadata": {
                                "raw": json.dumps({"error": {"message": "upstream overloaded"}})
                            },
                        },
                        "choices": [
                            {"index": 0, "delta": {"content": ""}, "finish_reason": "error"}
                        ],
                    },
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProviderError) as excinfo:
        await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
    error = excinfo.value
    assert error.status == 502
    assert error.kind == "transient"
    assert "Provider returned error" in str(error)
    assert "upstream overloaded" in str(error)


async def test_openai_compat_mid_stream_error_chunk_bare_string() -> None:
    """Simpler compatible servers send the error as a bare string."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse([{"error": "upstream connection reset"}]),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProviderError) as excinfo:
        await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
    assert "upstream connection reset" in str(excinfo.value)


async def test_openai_compat_error_finish_reason_without_error_object() -> None:
    """A bare ``finish_reason: "error"`` still names the failure.

    Without the top-level error object the old parser passed the raw reason
    through as an exotic stop reason and the loop recorded a wordless error
    turn — no incident, no diagnosis. The end event now carries the reason in
    ``error`` so the session journals it.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                [
                    {"id": "gen-3", "choices": [{"delta": {"content": "x"}, "index": 0}]},
                    {"id": "gen-3", "choices": [{"delta": {}, "finish_reason": "error"}]},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    events = await _collect(
        client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
    )
    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.stop_reason == "error"
    # The incident text must name the failure, not merely contain the word
    # "error" — a regression to a tautology like "error: error" would still
    # pass a substring check.
    assert end.error == "provider reported a mid-stream failure (finish_reason 'error')"


async def test_openai_compat_captures_provider_reported_cost() -> None:
    """OpenRouter's ``usage.cost`` is the provider's own bill and must reach
    ``Usage.usd_cost`` intact, so the TUI can prefer it over a token×rate
    reconstruction."""
    body = _sse(
        [
            {"id": "chatcmpl-1", "choices": [{"delta": {"content": "boop"}, "index": 0}]},
            {
                "id": "chatcmpl-1",
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 16,
                    "cost": 7.5e-6,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    client = OpenAICompatClient(
        "https://api.test.example/v1", http_client=httpx.AsyncClient(transport=transport)
    )
    request = ChatRequest(
        model=_spec(provider="openrouter", model_id="deepseek/deepseek-v4-flash-0731"),
        messages=[Message.user("hi")],
    )
    events = await _collect(client.stream(request, "sk-test"))

    usage_events = [e for e in events if isinstance(e, StreamUsageEvent)]
    assert usage_events and usage_events[0].usage.usd_cost == pytest.approx(7.5e-6)


async def test_openai_compat_cost_is_none_when_provider_omits_it() -> None:
    """Providers that do not precompute billing leave ``usd_cost`` as ``None``,
    never a fabricated 0.0 — the distinction the whole estimate fallback depends on."""
    body = _sse(
        [
            {"id": "chatcmpl-1", "choices": [{"delta": {"content": "boop"}, "index": 0}]},
            {
                "id": "chatcmpl-1",
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    client = OpenAICompatClient(
        "https://api.test.example/v1", http_client=httpx.AsyncClient(transport=transport)
    )
    request = ChatRequest(model=_spec(), messages=[Message.user("hi")])
    events = await _collect(client.stream(request, "sk-test"))

    usage_events = [e for e in events if isinstance(e, StreamUsageEvent)]
    assert usage_events and usage_events[0].usage.usd_cost is None


def test_usd_cost_coerces_and_rejects_malformed() -> None:
    """The cost field is a JSON number but must not abort a stream when a
    provider spells it differently; absent/negative/non-numeric all yield None."""
    from local_operator.providers.clients import _usd_cost

    assert _usd_cost({"cost": 7.5e-6}) == pytest.approx(7.5e-6)
    assert _usd_cost({"cost": "0.1"}) == pytest.approx(0.1)
    assert _usd_cost({"cost": 0.0}) == 0.0  # a real zero: billed as free
    assert _usd_cost({}) is None
    assert _usd_cost({"cost": None}) is None
    assert _usd_cost({"cost": -1}) is None
    assert _usd_cost({"cost": "not-a-number"}) is None
    assert _usd_cost(None) is None
    # Non-finite is wire-reachable: ``json.loads`` parses the non-standard
    # ``Infinity``/``NaN`` literals by default, so a provider can emit them. An
    # unfloored ``inf`` would pin every summed total at infinity forever
    # (``inf + x == inf``), so both the JSON literal and the numeric-string
    # spelling must fall through to ``None`` and let the estimate answer.
    assert _usd_cost(json.loads('{"cost": Infinity}')) is None
    assert _usd_cost(json.loads('{"cost": -Infinity}')) is None
    assert _usd_cost(json.loads('{"cost": NaN}')) is None
    assert _usd_cost({"cost": float("inf")}) is None
    assert _usd_cost({"cost": "inf"}) is None
    assert _usd_cost({"cost": "nan"}) is None


async def test_openai_compat_tool_history_roundtrip() -> None:
    """Assistant tool_calls and tool results serialize for replay.

    Tool results are rendered from content blocks: plain text stays a string,
    image-only results become multipart data-URL parts, and empty results are
    backfilled (HC-03: never re-flatten via ``message.text``).
    """
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200, content=_sse([{"choices": [{"delta": {}, "finish_reason": "stop"}]}])
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    assistant = Message(
        role="assistant",
        tool_calls=[ToolCall(id="call_1", name="echo", arguments={"x": 1})],
    )
    tool_result = Message(
        role="tool", tool_call_id="call_1", tool_name="echo", content=[TextContent(text="done")]
    )
    image_result = Message(
        role="tool",
        tool_call_id="call_2",
        tool_name="screenshot",
        content=[ImageContent(data="aW1n", mime_type="image/png")],
    )
    empty_result = Message(role="tool", tool_call_id="call_3", tool_name="noop", content=[])
    await _collect(
        client.stream(
            ChatRequest(
                model=_spec(), messages=[assistant, tool_result, image_result, empty_result]
            ),
            None,
        )
    )
    messages = captured["body"]["messages"]
    assert messages[0]["role"] == "assistant"
    assert messages[0]["tool_calls"][0]["function"] == {
        "name": "echo",
        "arguments": json.dumps({"x": 1}),
    }
    assert messages[1] == {"role": "tool", "tool_call_id": "call_1", "content": "done"}
    assert messages[2]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1n"}}
    ]
    assert messages[3]["content"] == "[tool returned no output]"


@pytest.mark.parametrize(
    "status, auth_error, retryable",
    [
        (401, True, False),
        (403, True, False),
        (429, False, True),
        (500, False, True),
        (400, False, False),
    ],
)
async def test_openai_compat_error_mapping(status: int, auth_error: bool, retryable: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={"error": {"message": "nope"}},
            headers={"retry-after": "2"} if status == 429 else {},
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProviderError) as excinfo:
        await _collect(client.stream(ChatRequest(model=_spec()), "k"))
    assert excinfo.value.status == status
    assert excinfo.value.auth_error is auth_error
    assert excinfo.value.retryable is retryable
    assert "nope" in str(excinfo.value)
    if status == 429:
        assert excinfo.value.retry_after_ms == 2000


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


def _anthropic_sse() -> bytes:
    events = [
        (
            "message_start",
            {"message": {"usage": {"input_tokens": 30, "cache_read_input_tokens": 5}}},
        ),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Hi "}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "there"}}),
        ("content_block_stop", {"index": 0}),
        (
            "content_block_start",
            {"index": 1, "content_block": {"type": "tool_use", "id": "tu_1", "name": "bash"}},
        ),
        (
            "content_block_delta",
            {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"cmd"'}},
        ),
        (
            "content_block_delta",
            {"index": 1, "delta": {"type": "input_json_delta", "partial_json": ': "ls"}'}},
        ),
        ("content_block_stop", {"index": 1}),
        ("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 11}}),
        ("message_stop", {}),
    ]
    body = ""
    for name, payload in events:
        body += f"event: {name}\ndata: {json.dumps({'type': name, **payload})}\n\n"
    return body.encode()


async def test_anthropic_stream_and_cache_headers() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200, content=_anthropic_sse(), headers={"content-type": "text/event-stream"}
        )

    client = AnthropicClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    request = ChatRequest(
        model=_spec("anthropic", "claude-3-5-sonnet-latest"),
        system_blocks=[
            "stable instructions",
            "tools inventory",
            "skills (volatile)",
            "env/date (volatile)",
        ],
        messages=[Message.user("hi")],
    )
    events = await _collect(client.stream(request, "sk-ant-test"))

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant-test"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"

    # Cache breakpoints on the STABLE head only: the last two blocks
    # (skills + env/date) are volatile and stay breakpoint-free.
    system = captured["body"]["system"]
    assert len(system) == 4
    assert system[0]["cache_control"] == {"type": "ephemeral"}
    assert system[1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in system[2]
    assert "cache_control" not in system[3]

    texts = [e.delta for e in events if isinstance(e, StreamTextDelta)]
    assert texts == ["Hi ", "there"]

    tool_events = [e for e in events if isinstance(e, StreamToolCallDelta)]
    assert tool_events[0].id == "tu_1" and tool_events[0].name == "bash"
    arguments = "".join(e.argument_delta for e in tool_events if e.argument_delta)
    assert json.loads(arguments) == {"cmd": "ls"}

    end = events[-1]
    assert isinstance(end, StreamEndEvent)
    assert end.stop_reason == "toolUse"
    assert end.usage is not None
    assert end.usage.input_tokens == 30
    assert end.usage.cache_read_tokens == 5
    assert end.usage.output_tokens == 11


async def test_anthropic_tool_result_content_blocks() -> None:
    """Tool results render from content blocks; empty results are backfilled
    (HC-03: Anthropic 400s on empty tool_result content)."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200, content=_anthropic_sse(), headers={"content-type": "text/event-stream"}
        )

    client = AnthropicClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    text_result = Message(
        role="tool", tool_call_id="c1", content=[TextContent(text="done")], is_error=False
    )
    image_result = Message(
        role="tool", tool_call_id="c2", content=[ImageContent(data="aW1n", mime_type="image/png")]
    )
    empty_result = Message(role="tool", tool_call_id="c3", content=[], is_error=True)
    assistant = Message(role="assistant", tool_calls=[ToolCall(id="c1", name="t", arguments={})])
    await _collect(
        client.stream(
            ChatRequest(
                model=_spec("anthropic", "claude"),
                messages=[assistant, text_result, image_result, empty_result],
            ),
            "sk",
        )
    )
    # All tool results land in one grouped user message after the assistant.
    messages = captured["body"]["messages"]
    grouped = messages[-1]
    assert grouped["role"] == "user"
    content = grouped["content"]
    by_id = {block["tool_use_id"]: block for block in content if block["type"] == "tool_result"}
    assert by_id["c1"]["content"] == [{"type": "text", "text": "done"}]
    assert by_id["c2"]["content"] == [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1n"}}
    ]
    # Empty error result: backfilled, is_error preserved.
    assert by_id["c3"]["content"] == [{"type": "text", "text": "[tool returned no output]"}]
    assert by_id["c3"]["is_error"] is True


async def test_anthropic_error_mapping() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid x-api-key"}})

    client = AnthropicClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(ProviderError) as excinfo:
        await _collect(client.stream(ChatRequest(model=_spec("anthropic", "claude")), "bad"))
    assert excinfo.value.status == 401
    assert excinfo.value.auth_error is True


# ---------------------------------------------------------------------------
# Mock client
# ---------------------------------------------------------------------------


async def test_mock_client_text_is_deterministic() -> None:
    client = MockClient()
    first = await _collect(client.stream(ChatRequest(model=_spec("test", "mock")), None))
    second = await _collect(client.stream(ChatRequest(model=_spec("test", "mock")), None))
    assert first == second
    assert [e.delta for e in first if isinstance(e, StreamTextDelta)] == [
        "Hello",
        " from the mock provider!",
    ]
    assert first[-1].stop_reason == "stop"


async def test_mock_client_tool_branch() -> None:
    client = MockClient()
    request = ChatRequest(model=_spec("test", "mock"), messages=[Message.user("please [tool] now")])
    events = await _collect(client.stream(request, None))
    tool_events = [e for e in events if isinstance(e, StreamToolCallDelta)]
    assert tool_events[0].name == "echo"
    arguments = "".join(e.argument_delta for e in tool_events if e.argument_delta)
    assert json.loads(arguments) == {"text": "hi"}
    assert events[-1].stop_reason == "toolUse"


async def test_mock_client_ask_markers_emit_the_real_ask_tool() -> None:
    """``[ask]``/``[ask-secret]`` cross the LLM boundary as ordinary tool calls.

    The UI recovery needs a credential-free way to put a REAL ``ask`` card in
    front of a real runtime. This asserts only the wire vocabulary: the mock
    chooses the production tool and its arguments, exactly as a model would;
    dispatch, the permission tier and the blocking/queued gate remain the
    production paths under test.
    """
    client = MockClient()

    ordinary = await _collect(
        client.stream(
            ChatRequest(model=_spec("test", "mock"), messages=[Message.user("[ask]")]),
            None,
        )
    )
    ordinary_calls = [e for e in ordinary if isinstance(e, StreamToolCallDelta)]
    assert ordinary_calls[0].name == "ask"
    ordinary_args = json.loads(
        "".join(e.argument_delta for e in ordinary_calls if e.argument_delta)
    )
    assert ordinary_args["questions"] == [
        {
            "id": "mock_choice",
            "question": "Which option should the mock choose?",
            "options": [
                {"label": "First", "description": "The first mock option."},
                {"label": "Second", "description": "The second mock option."},
            ],
            "multi": False,
            "recommended": None,
            "secret": False,
            "persist": False,
        }
    ]
    assert ordinary[-1].stop_reason == "toolUse"

    secret = await _collect(
        client.stream(
            ChatRequest(model=_spec("test", "mock"), messages=[Message.user("[ask-secret]")]),
            None,
        )
    )
    secret_calls = [e for e in secret if isinstance(e, StreamToolCallDelta)]
    assert secret_calls[0].name == "ask"
    secret_args = json.loads("".join(e.argument_delta for e in secret_calls if e.argument_delta))
    question = secret_args["questions"][0]
    assert question["secret"] is True
    assert question["options"] == []
    assert question["persist"] is False
    assert secret[-1].stop_reason == "toolUse"


async def test_mock_client_ask_marker_settles_after_its_tool_result() -> None:
    """A tool result ends the turn; only the newest USER instruction selects a marker."""
    client = MockClient()
    request = ChatRequest(
        model=_spec("test", "mock"),
        messages=[
            Message.user("please [ask-secret]"),
            Message(
                role="tool",
                tool_call_id="call_mock_ask",
                tool_name="ask",
                content=[TextContent(text="mock_ask_key")],
            ),
        ],
    )
    events = await _collect(client.stream(request, None))
    assert not [event for event in events if isinstance(event, StreamToolCallDelta)]
    assert events[-1].stop_reason == "stop"
    assert [event.delta for event in events if isinstance(event, StreamTextDelta)] == [
        "Hello",
        " from the mock provider!",
    ]


async def test_mock_client_markers_ignore_an_ephemeral_request_tail() -> None:
    """A request-local ``_ephemeral`` tail is not the user's instruction.

    The voice session appends its spoken-summary note as the LAST request
    message of a dictated turn (flagged ``_ephemeral``, never stored). Reading
    that tail as the newest message answered the dictated turn at once with no
    tool call, so a steer landed on a finished turn (QA round 2, Q1).
    """
    client = MockClient()
    note = Message.user("(the spoken-summary note)")
    note._ephemeral = True
    dictated = Message.user("please [bash:1] list files")

    # The dictated text still selects the marker with the note behind it.
    events = await _collect(
        client.stream(ChatRequest(model=_spec("test", "mock"), messages=[dictated, note]), None)
    )
    tool_events = [e for e in events if isinstance(e, StreamToolCallDelta)]
    assert tool_events[0].name == "bash"
    assert json.loads("".join(e.argument_delta for e in tool_events if e.argument_delta)) == {
        "command": "sleep 1"
    }
    assert events[-1].stop_reason == "toolUse"

    # No ephemeral tail: the same message behaves identically.
    plain = await _collect(
        client.stream(
            ChatRequest(
                model=_spec("test", "mock"), messages=[Message.user("please [bash:1] list files")]
            ),
            None,
        )
    )
    plain_events = [e for e in plain if isinstance(e, StreamToolCallDelta)]
    assert plain_events[0].name == "bash"
    assert json.loads("".join(e.argument_delta for e in plain_events if e.argument_delta)) == {
        "command": "sleep 1"
    }
    assert plain[-1].stop_reason == "toolUse"

    # And the note is not "the newest message": once the tool result is the
    # newest real message the turn completes, exactly as without the note.
    settled = await _collect(
        client.stream(
            ChatRequest(
                model=_spec("test", "mock"),
                messages=[
                    dictated,
                    Message(
                        role="tool",
                        tool_call_id="call_mock_bash",
                        tool_name="bash",
                        content=[TextContent(text="done")],
                    ),
                    note,
                ],
            ),
            None,
        )
    )
    assert not [e for e in settled if isinstance(e, StreamToolCallDelta)]
    assert settled[-1].stop_reason == "stop"


async def test_mock_client_hang_branch_never_ends_the_stream() -> None:
    """``[hang]``: the one request that never returns — the drain's reap shape.

    The marker exists for the signal-drain e2e: the progress-gated drain
    (2026-10-01) only disposes a turn with nothing executing and nothing moving,
    and a parent provider request that has yielded nothing is exactly that —
    the stream counter the runtime reads is child-only. Pinned here at the wire
    level: the stream-start boundary IS emitted (the mock's contract), and then
    nothing — no text, no tool call, no end — so the consumer stays awaiting a
    request that is genuinely outstanding.
    """
    client = MockClient()
    request = ChatRequest(model=_spec("test", "mock"), messages=[Message.user("please [hang] now")])
    stream = client.stream(request, None)
    first = await anext(stream)
    assert isinstance(first, StreamStartEvent)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(anext(stream), timeout=0.25)
    # No close call: ``wait_for`` delivers its cancellation into the suspended
    # generator before it re-raises, so the stream above is already closed —
    # and the declared return type (``AsyncIterator``) carries no ``aclose``.


# ---------------------------------------------------------------------------
# OAuth inference routing (PR-01 blockers)
# ---------------------------------------------------------------------------


from local_operator.providers.auth_store import OAuthAccess  # noqa: E402


async def test_anthropic_oauth_sends_bearer_and_beta_header() -> None:
    """Anthropic OAuth: Authorization: Bearer + anthropic-beta oauth header,
    NOT x-api-key (which 401s OAuth-issued tokens)."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        return httpx.Response(
            200, content=_anthropic_sse(), headers={"content-type": "text/event-stream"}
        )

    client = AnthropicClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    access = OAuthAccess(
        access_token="oauth-token-1", credential_id=1, org_id="org-1", kind="oauth"
    )
    await _collect(
        client.stream(
            ChatRequest(model=_spec("anthropic", "claude"), messages=[Message.user("hi")]),
            "oauth-token-1",
            oauth_access=access,
        )
    )
    assert captured["headers"]["authorization"] == "Bearer oauth-token-1"
    assert captured["headers"]["anthropic-beta"] == "oauth-2025-04-20"
    assert "x-api-key" not in captured["headers"]


async def test_anthropic_api_key_still_uses_x_api_key() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        return httpx.Response(
            200, content=_anthropic_sse(), headers={"content-type": "text/event-stream"}
        )

    client = AnthropicClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    await _collect(
        client.stream(
            ChatRequest(model=_spec("anthropic", "claude"), messages=[Message.user("hi")]),
            "sk-ant-1",
        )
    )
    assert captured["headers"]["x-api-key"] == "sk-ant-1"
    assert "authorization" not in captured["headers"]
    assert "anthropic-beta" not in captured["headers"]


def _responses_sse() -> bytes:
    events = [
        {
            "type": "response.output_item.added",
            "item": {"type": "message", "id": "m1"},
        },
        {"type": "response.output_text.delta", "delta": "Hello"},
        {"type": "response.output_text.delta", "delta": " ChatGPT"},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "usage": {
                    "input_tokens": 12,
                    "output_tokens": 4,
                    "input_tokens_details": {"cached_tokens": 3},
                },
            },
        },
    ]
    return _sse(events)


def _public_responses_sse() -> bytes:
    return _sse(
        [
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_weather",
                    "name": "get_weather",
                },
            },
            {"type": "response.output_text.delta", "delta": "Checking"},
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 1,
                "delta": '{"city":',
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_1",
                "output_index": 1,
                "delta": '"Paris"}',
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_public_1",
                    "usage": {
                        "input_tokens": 80,
                        "output_tokens": 9,
                        "input_tokens_details": {"cached_tokens": 48},
                        "output_tokens_details": {"reasoning_tokens": 4},
                    },
                },
            },
        ]
    )


@pytest.mark.parametrize("route", ["chat", "responses", "codex"])
async def test_nonterminal_oversized_stream_closes_before_yield(route: str) -> None:
    """A chatty malformed provider must not keep composing past the local envelope."""
    from local_operator.providers.clients import StreamOutputEnvelopeExceeded

    responses = route != "chat"
    closed: list[bool] = []
    captured: dict[str, Any] = {}

    class Oversized(httpx.AsyncByteStream):
        async def __aiter__(self):
            if responses:
                payload = {
                    "type": "response.function_call_arguments.delta",
                    "item_id": "call_test",
                    "delta": "x" * 129,
                }
            else:
                payload = {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": "x" * 129}}]
                            }
                        }
                    ]
                }
            yield ("data: " + json.dumps(payload) + "\n\n").encode()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.append(True)

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200, stream=Oversized(), headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        emitted = []
        with pytest.raises(StreamOutputEnvelopeExceeded) as caught:
            async for event in client.stream(
                ChatRequest(
                    model=ModelSpec(
                        provider="openai", model_id="test", supports_responses_api=responses
                    ),
                    messages=[Message.user("test")],
                    max_tokens=1,
                ),
                "test-token",
                oauth_access=(
                    OAuthAccess("test-token", credential_id=1, org_id="test-account", kind="oauth")
                    if route == "codex"
                    else None
                ),
            ):
                emitted.append(event)
    assert closed == [True]
    assert not any(isinstance(e, StreamToolCallDelta) for e in emitted)
    assert caught.value.retryable is False
    assert caught.value.auth_error is False
    assert caught.value.transport is False
    if route == "codex":
        assert "max_output_tokens" not in captured
    else:
        assert (
            captured.get("max_output_tokens")
            or captured.get("max_completion_tokens")
            or captured.get("max_tokens")
        ) == 1


async def test_output_envelope_counts_utf8_and_accepts_boundary() -> None:
    from local_operator.providers.clients import (
        StreamOutputEnvelopeExceeded,
        _StreamOutputEnvelope,
    )

    budget = _StreamOutputEnvelope(1)
    budget.charge(" " * 124)
    budget.charge("😀")
    assert budget.bytes == 128
    with pytest.raises(StreamOutputEnvelopeExceeded):
        budget.charge("a")
    assert budget.bytes == 128


async def test_output_envelope_aggregates_mixed_calls_and_preserves_larger_asks() -> None:
    from local_operator.providers.clients import (
        StreamOutputEnvelopeExceeded,
        _StreamOutputEnvelope,
    )

    budget = _StreamOutputEnvelope(2)
    for part in ["a" * 64, "b" * 64, "c" * 64, "d" * 64]:
        budget.charge(part)
    with pytest.raises(StreamOutputEnvelopeExceeded):
        budget.charge("e")
    larger = _StreamOutputEnvelope(3)
    larger.charge(" " * 384)
    assert larger.bytes == 384


async def test_responses_output_snapshots_do_not_charge_deltas_twice() -> None:
    from local_operator.providers.clients import (
        _responses_output_bytes,
        _StreamOutputEnvelope,
    )

    envelope = _StreamOutputEnvelope(1)
    envelope.charge(" " * 128)
    snapshot = [{"type": "message", "content": [{"type": "output_text", "text": " " * 128}]}]
    envelope.check(_responses_output_bytes(snapshot))
    envelope.check(_responses_output_bytes(snapshot))
    assert envelope.bytes == 128


@pytest.mark.parametrize("explicit,model_cap", [(1, 10), (10, 1)])
async def test_output_envelope_uses_clamped_wire_ask(
    explicit: int, model_cap: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.providers.clients import StreamOutputEnvelopeExceeded

    # The context clamp has its own matrix below; inject its result here to
    # discriminate charging the wire ask from charging the caller's larger ask.
    monkeypatch.setattr("local_operator.providers.clients._effective_max_tokens", lambda request: 1)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["max_tokens"] == 1
        payload = {"choices": [{"delta": {"content": " " * 129}}]}
        return httpx.Response(
            200, content=_sse([payload]), headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient("https://test.invalid/v1", http_client=http)
        with pytest.raises(StreamOutputEnvelopeExceeded):
            await _collect(
                client.stream(
                    ChatRequest(
                        model=ModelSpec(
                            provider="radient", model_id="auto", max_output_tokens=model_cap
                        ),
                        messages=[Message.user("test")],
                        max_tokens=explicit,
                    ),
                    "test-token",
                )
            )


@pytest.mark.parametrize("mixed", [False, True])
async def test_output_envelope_legal_space_token_and_mixed_wire_deltas(mixed: bool) -> None:
    from local_operator.providers.clients import StreamOutputEnvelopeExceeded

    delta = (
        {
            "reasoning_content": "a" * 64,
            "content": "b" * 63,
            "tool_calls": [{"index": 0, "function": {"arguments": "{}"}}],
        }
        if mixed
        else {"content": " " * 128}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse([{"choices": [{"delta": delta, "finish_reason": "stop"}]}]),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient("https://test.invalid/v1", http_client=http)
        request = ChatRequest(model=ModelSpec(provider="radient", model_id="auto"), max_tokens=1)
        if mixed:
            with pytest.raises(StreamOutputEnvelopeExceeded):
                await _collect(client.stream(request, "test-token"))
        else:
            events = await _collect(client.stream(request, "test-token"))
            assert [e.delta for e in events if isinstance(e, StreamTextDelta)] == [" " * 128]
            assert any(isinstance(e, StreamEndEvent) for e in events)


@pytest.mark.parametrize("codex", [False, True])
@pytest.mark.parametrize(
    "channel", ["response.reasoning_text.delta", "response.reasoning_summary_text.delta"]
)
@pytest.mark.parametrize("mixed", [False, True])
async def test_responses_reasoning_is_charged_before_opaque_skip(
    codex: bool, channel: str, mixed: bool
) -> None:
    from local_operator.providers.clients import StreamOutputEnvelopeExceeded

    payloads: list[dict[str, Any]] = (
        [
            {"type": "response.output_text.delta", "delta": "x" * 128},
            {"type": channel, "delta": "y"},
        ]
        if mixed
        else [{"type": channel, "delta": "x" * 129}]
    )
    payloads.append({"type": "response.completed", "response": {"output": []}})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=_sse(payloads), headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        with pytest.raises(StreamOutputEnvelopeExceeded):
            await _collect(
                client.stream(
                    ChatRequest(
                        model=ModelSpec(
                            provider="openai", model_id="test", supports_responses_api=True
                        ),
                        max_tokens=1,
                    ),
                    "test-token",
                    oauth_access=(
                        OAuthAccess(
                            "test-token", credential_id=1, org_id="test-account", kind="oauth"
                        )
                        if codex
                        else None
                    ),
                )
            )


@pytest.mark.parametrize("codex", [False, True])
@pytest.mark.parametrize("item_done", [False, True])
async def test_responses_refusal_snapshot_is_bounded_before_retention(
    codex: bool, item_done: bool
) -> None:
    from local_operator.providers.clients import StreamOutputEnvelopeExceeded

    item = {"type": "message", "content": [{"type": "refusal", "refusal": "x" * 129}]}
    payloads = (
        [{"type": "response.output_item.done", "output_index": 0, "item": item}]
        if item_done
        else []
    )
    payloads.append({"type": "response.completed", "response": {"output": [item]}})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=_sse(payloads), headers={"content-type": "text/event-stream"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        with pytest.raises(StreamOutputEnvelopeExceeded):
            await _collect(
                client.stream(
                    ChatRequest(
                        model=ModelSpec(
                            provider="openai", model_id="test", supports_responses_api=True
                        ),
                        max_tokens=1,
                    ),
                    "test-token",
                    oauth_access=(
                        OAuthAccess(
                            "test-token", credential_id=1, org_id="test-account", kind="oauth"
                        )
                        if codex
                        else None
                    ),
                )
            )


async def test_openai_api_key_gpt5_uses_public_responses_end_to_end() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_public_responses_sse(),
            headers={"content-type": "text/event-stream"},
        )

    async def unused_execute(*_args: Any, **_kwargs: Any) -> ToolResult:
        raise AssertionError("wire serialization must not execute tools")

    spec = ModelSpec(
        provider="openai",
        model_id="gpt-5.4",
        supports_responses_api=True,
        supports_prompt_cache=True,
        reasoning=True,
        reasoning_effort="high",
        reasoning_efforts=("low", "medium", "high"),
        supports_sampling_params=False,
    )
    client = OpenAICompatClient(
        base_url="https://api.openai.com/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    events = await _collect(
        client.stream(
            ChatRequest(
                model=spec,
                system_blocks=["Be concise."],
                messages=[Message.user("weather in Paris?")],
                tools=[
                    AgentTool(
                        name="get_weather",
                        description="Get weather",
                        parameters={
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                        execute=unused_execute,
                    )
                ],
                prompt_cache_key="session-123",
            ),
            "sk-public",
        )
    )

    assert captured["url"] == "https://api.openai.com/v1/responses"
    assert captured["headers"]["authorization"] == "Bearer sk-public"
    for private_header in ("chatgpt-account-id", "openai-beta", "originator"):
        assert private_header not in captured["headers"]
    body = captured["body"]
    assert body["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "weather in Paris?"}],
        }
    ]
    assert body["tools"] == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            "strict": False,
        }
    ]
    assert body["reasoning"] == {"effort": "high"}
    assert body["prompt_cache_key"] == "session-123"
    assert "prompt_cache_retention" not in body

    assert [event.delta for event in events if isinstance(event, StreamTextDelta)] == ["Checking"]
    tool_events = [event for event in events if isinstance(event, StreamToolCallDelta)]
    assert tool_events[0].id == "call_weather" and tool_events[0].name == "get_weather"
    assert json.loads("".join(event.argument_delta for event in tool_events)) == {"city": "Paris"}
    usage = [event.usage for event in events if isinstance(event, StreamUsageEvent)][0]
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens) == (80, 9, 48)
    # output_tokens_details.reasoning_tokens is the thinking slice of output.
    assert usage.reasoning_tokens == 4
    assert events[-1].stop_reason == "toolUse"


@pytest.mark.parametrize(
    ("provider", "model_id", "base_url", "api_mode", "placement"),
    [
        ("openai", "gpt-6.2-astra", "https://api.openai.com/v1", "responses", "input"),
        ("openai", "gpt-6.10-sol", "https://api.openai.com/v1", "responses", "input"),
        ("openai", "gpt-6.2-sol", "https://gateway.invalid/v1", "responses", "instructions"),
        ("openrouter", "gpt-6.2-sol", "https://api.openai.com/v1", "responses", "instructions"),
        ("openai", "gpt-6.2-unknown", "https://api.openai.com/v1", "responses", "instructions"),
        ("openai", "gpt-6.2-sol", "https://api.openai.com/v1", "chat_completions", "chat"),
        ("openai-device", "gpt-6.2-sol", "https://api.openai.com/v1", "codex", "input"),
        ("openai", "gpt-6.2-sol", "https://gateway.invalid/v1", "codex", "instructions"),
    ],
)
async def test_responses_developer_instructions_are_scoped_to_official_models_and_endpoint(
    provider: str, model_id: str, base_url: str, api_mode: str, placement: str
) -> None:
    from local_operator.model.configure import build_model_spec
    from local_operator.providers.clients import CODEX_RESPONSES_URL

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        stream = (
            _sse([{"choices": [{"delta": {}, "finish_reason": "stop"}]}])
            if placement == "chat"
            else _public_responses_sse()
        )
        return httpx.Response(200, content=stream, headers={"content-type": "text/event-stream"})

    # Official models resolve through the same discovery fallback as a session.
    # Force Responses only for the negative controls so we exercise the body gate.
    spec = build_model_spec(provider, model_id)
    if placement == "instructions" and not spec.supports_responses_api:
        spec = spec.model_copy(update={"supports_responses_api": True})
    request = ChatRequest(
        model=spec, system_blocks=["Reusable guidance."], messages=[Message.user("hi")]
    )
    access = (
        OAuthAccess(access_token="fixture", credential_id=1, org_id="org", kind="oauth")
        if api_mode == "codex"
        else None
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient(
            base_url, http_client=http, openai_api="responses" if access else api_mode
        )
        await _collect(client.stream(request, "fixture", access))

    body = captured["body"]
    if placement == "chat":
        assert captured["url"] == f"{base_url}/chat/completions"
        assert body["messages"][0] == {"role": "system", "content": "Reusable guidance."}
        assert "instructions" not in body and "input" not in body
    else:
        assert captured["url"] == (CODEX_RESPONSES_URL if access else f"{base_url}/responses")
        if placement == "input":
            assert "instructions" not in body
            assert body["input"][0] == {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "Reusable guidance."}],
            }
            assert body["input"][1]["role"] == "user"
        else:
            assert body["instructions"] == "Reusable guidance."
            assert body["input"][0]["role"] == "user"


@pytest.mark.parametrize(
    ("provider", "model_id", "base_url", "api_mode", "placement"),
    [
        ("openrouter", "openai/gpt-6.2-sol", "https://openrouter.ai/api/v1", "responses", "input"),
        ("openrouter", "OpenAI/gpt-6.2-sol", "https://openrouter.ai/api/v1", "responses", "input"),
        (
            "openrouter",
            "openai/gpt-6.2-astra",
            "https://openrouter.ai/api/v1",
            "responses",
            "input",
        ),
        ("openai", "gpt-6.2-sol", "http://127.0.0.1:8080/v1", "responses", "input"),
        ("openrouter", "OpenAI/gpt-6.2-sol", "http://127.0.0.1:8080/v1", "responses", "input"),
        ("openai", "gpt-6.2-sol", "http://localhost:8080/v1", "responses", "input"),
        ("openai", "gpt-6.2-sol", "http://[::1]:8080/v1", "responses", "input"),
        ("openrouter", "openai/gpt-6.2-sol", "http://127.0.0.1:8080/v1", "responses", "input"),
        ("openrouter", "openai/gpt-6.2-sol", "http://localhost:8080/v1", "responses", "input"),
        ("openrouter", "openai/gpt-6.2-sol", "http://[::1]:8080/v1", "responses", "input"),
        # Negative controls: unsupported model, non-openai/ OpenRouter model,
        # unprefixed OpenRouter model, spoofed loopback host, and Codex custom base.
        ("openai", "gpt-6.2-unknown", "http://127.0.0.1:8080/v1", "responses", "instructions"),
        (
            "openrouter",
            "anthropic/claude-4.5",
            "http://127.0.0.1:8080/v1",
            "responses",
            "instructions",
        ),
        (
            "openrouter",
            "anthropic/claude-4.5",
            "https://openrouter.ai/api/v1",
            "responses",
            "instructions",
        ),
        ("openrouter", "gpt-6.2-sol", "https://openrouter.ai/api/v1", "responses", "instructions"),
        ("openrouter", "gpt-6.2-sol", "http://localhost:8080/v1", "responses", "instructions"),
        (
            "openai",
            "gpt-6.2-sol",
            "http://127.0.0.1.evil.invalid/v1",
            "responses",
            "instructions",
        ),
        (
            "openrouter",
            "openai/gpt-6.2-sol",
            "https://openrouter.ai.evil.com/api/v1",
            "responses",
            "instructions",
        ),
        (
            "openai",
            "gpt-6.2-sol",
            "http://127.0.0.1@evil.invalid/v1",
            "responses",
            "instructions",
        ),
        (
            "openai",
            "gpt-6.2-sol",
            "http://[bad]@evil.invalid/v1",
            "responses",
            "instructions",
        ),
        (
            "openai",
            "gpt-6.2-sol",
            "http://gwuser:pass[1]@gateway.invalid/v1",
            "responses",
            "instructions",
        ),
        (
            "openai",
            "gpt-6.2-sol",
            "http://user:pw@127.0.0.1:8080/v1",
            "responses",
            "instructions",
        ),
        (
            "openai",
            "gpt-6.2-sol",
            "http://@127.0.0.1:8080/v1",
            "responses",
            "instructions",
        ),
        (
            "openai",
            "gpt-6.2-sol",
            "http://127.0.0.1:8080/v1/responses?x=1",
            "responses",
            "instructions",
        ),
        (
            "openai",
            "gpt-6.2-sol",
            "http://127.0.0.1:8080/v1/responses#frag",
            "responses",
            "instructions",
        ),
        ("openai", "gpt-6.2-sol", "http://127.0.0.1:8080/v1", "codex", "instructions"),
    ],
)
async def test_responses_developer_instructions_support_openrouter_and_loopback_proxies(
    provider: str, model_id: str, base_url: str, api_mode: str, placement: str
) -> None:
    from local_operator.model.configure import build_model_spec
    from local_operator.providers.clients import CODEX_RESPONSES_URL

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_public_responses_sse(),
            headers={"content-type": "text/event-stream"},
        )

    spec = build_model_spec(provider, model_id)
    if not spec.supports_responses_api:
        spec = spec.model_copy(update={"supports_responses_api": True})
    request = ChatRequest(
        model=spec, system_blocks=["Reusable guidance."], messages=[Message.user("hi")]
    )
    access = (
        OAuthAccess(access_token="fixture", credential_id=1, org_id="org", kind="oauth")
        if api_mode == "codex"
        else None
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient(
            base_url, http_client=http, openai_api="responses" if access else api_mode
        )
        await _collect(client.stream(request, "fixture", access))

    body = captured["body"]
    expected_url = CODEX_RESPONSES_URL if access else str(httpx.URL(f"{base_url}/responses"))
    assert captured["url"] == expected_url
    if placement == "input":
        assert "instructions" not in body
        assert body["input"][0] == {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "Reusable guidance."}],
        }
        assert body["input"][1]["role"] == "user"
    else:
        assert body["instructions"] == "Reusable guidance."
        assert body["input"][0]["role"] == "user"


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://openrouter.ai.evil.com/api/v1/responses",
        "http://127.0.0.1@evil.invalid/v1",
        "http://127.0.0.1@evil.invalid/v1/responses",
        "http://[bad]@evil.invalid/v1",
        "http://[bad]@evil.invalid/v1/responses",
        "http://gwuser:pass[1]@gateway.invalid/v1",
        "http://gwuser:pass[1]@gateway.invalid/v1/responses",
        "http://user:pw@127.0.0.1:8080/v1/responses",
        "http://@127.0.0.1:8080/v1/responses",
        "http://127.0.0.1:8080/v1/responses?x=1",
        "http://127.0.0.1:8080/v1/responses?",
        "http://127.0.0.1:8080/v1/responses#frag",
        "http://127.0.0.1:8080/v1/responses#",
        "http://127.0.0.1:badport/v1/responses",
        "http://127.0.0.1:99999/v1/responses",
        "http://127.0.0.1:0/v1/responses",
        "http://[::1/v1/responses",
        "http://127.0.0.1:8080/v1/chat/completions",
        "http://127.0.0.1:8080/v1/myresponses",
        "http://127.0.0.1:8080/v1/responses/extra",
    ],
)
@pytest.mark.parametrize(
    ("provider", "model_id"),
    [
        ("openai", "gpt-6.2-sol"),
        ("openrouter", "openai/gpt-6.2-sol"),
        ("openrouter", "OpenAI/gpt-6.2-sol"),
    ],
)
def test_uses_developer_instructions_rejects_adversarial_and_malformed_endpoints(
    provider: str, model_id: str, endpoint: str
) -> None:
    from local_operator.model.configure import build_model_spec

    spec = build_model_spec(provider, model_id)
    client = OpenAICompatClient("http://127.0.0.1:8080/v1", openai_api="responses")
    assert client._uses_developer_instructions(spec, endpoint) is False


@pytest.mark.parametrize(
    (
        "model_id",
        "discovered_only",
        "base_url",
        "api_mode",
        "route",
        "developer_prefix",
        "cache_key",
        "retention",
    ),
    [
        ("gpt-6.2-sol", True, None, "responses", "responses", True, False, None),
        ("gpt-6.2-sol", True, None, "chat_completions", "chat/completions", False, False, None),
        (
            "gpt-6.2-sol",
            True,
            "https://gateway.invalid/v1",
            "responses",
            "chat/completions",
            False,
            False,
            None,
        ),
        (
            "gpt-6.2-sol",
            True,
            "http://127.0.0.1:8080/v1",
            "responses",
            "chat/completions",
            False,
            False,
            None,
        ),
        ("gpt-6.1-sol", True, None, "responses", "responses", False, True, None),
        ("gpt-5.6-sol", False, None, "responses", "responses", False, True, None),
        ("gpt-6.2-sol", False, None, "responses", "responses", True, True, None),
        ("gpt-6.2-sol", False, None, "chat_completions", "chat/completions", False, True, None),
        (
            "gpt-6.2-sol",
            False,
            "https://gateway.invalid/v1",
            "responses",
            "responses",
            False,
            True,
            "24h",
        ),
        (
            "gpt-6.2-sol",
            False,
            "http://127.0.0.1:8080/v1",
            "responses",
            "responses",
            True,
            True,
            "24h",
        ),
    ],
    ids=[
        "default-responses",
        "explicit-chat",
        "custom-base",
        "discovered-loopback",
        "older-discovered",
        "catalogue",
        "curated-responses",
        "curated-explicit-chat",
        "curated-custom-base",
        "curated-loopback",
    ],
)
async def test_openai_model_preserves_endpoint_and_cache_key_contract(
    model_id: str,
    discovered_only: bool,
    base_url: str | None,
    api_mode: str,
    route: str,
    developer_prefix: bool,
    cache_key: bool,
    retention: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.model import configure, discovery, prices, registry

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        stream = (
            _public_responses_sse()
            if request.url.path.endswith("/responses")
            else _sse([{"choices": [{"delta": {}, "finish_reason": "stop"}]}])
        )
        return httpx.Response(200, content=stream, headers={"content-type": "text/event-stream"})

    # Public /v1/models can expose an ID before either catalogue has a row.
    # Hide the bundled row as well as live pricing for those cases, so curating
    # the ID cannot mask the discovery-only fallback or change its assertions.
    if discovered_only:
        monkeypatch.delitem(registry.openai_models, model_id, raising=False)
    monkeypatch.setattr(configure, "_catalogue_credential", lambda *a, **kw: ("", False, None))
    monkeypatch.setattr(
        discovery,
        "available_models",
        lambda *a, **kw: ([discovery.DiscoveredModel(model_id)], "live"),
    )
    monkeypatch.setattr(prices, "price_catalogue_row", lambda *a, **kw: None)
    configure.invalidate_model_info_cache()
    try:
        spec = configure.build_model_spec("openai", model_id)
    finally:
        configure.invalidate_model_info_cache()
    if base_url is not None:
        spec = spec.model_copy(update={"base_url": base_url})
    request = ChatRequest(
        model=spec,
        system_blocks=["Reusable guidance."],
        messages=[Message.user("hi")],
        prompt_cache_key="lineage-123",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = client_for_spec(spec, http_client=http, openai_api=api_mode)
        await _collect(client.stream(request, "fixture"))

    assert captured["url"] == f"{base_url or 'https://api.openai.com/v1'}/{route}"
    body = captured["body"]
    if retention is None:
        assert "prompt_cache_retention" not in body
    else:
        assert body["prompt_cache_retention"] == retention
    if cache_key:
        assert body["prompt_cache_key"] == "lineage-123"
    else:
        assert "prompt_cache_key" not in body
    if developer_prefix:
        assert "instructions" not in body
        assert body["input"][0] == {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "Reusable guidance."}],
        }
        assert body["input"][1]["role"] == "user"
    elif route == "responses":
        assert body["instructions"] == "Reusable guidance."
        assert body["input"][0]["role"] == "user"
    else:
        assert body["messages"][0] == {"role": "system", "content": "Reusable guidance."}
        assert "instructions" not in body and "input" not in body


def _enum_members(node: Any) -> list[Any]:
    """Collect enum members from exactly the provider-bound JSON payload.

    Walking the serialized body, rather than Pydantic models one by one, keeps
    this guard on the path gateways inspect after the complete tool inventory
    and the shared intent field have both been assembled.
    """

    members: list[Any] = []
    if isinstance(node, dict):
        enum = node.get("enum")
        if isinstance(enum, list):
            members.extend(enum)
        for value in node.values():
            members.extend(_enum_members(value))
    elif isinstance(node, list):
        for value in node:
            members.extend(_enum_members(value))
    return members


class _FakeScheduler:
    """Just enough surface for build_wake_tool's capability check."""

    @property
    def schedules(self) -> list[Any]:
        return []

    async def update(self, schedules: Any) -> None:
        pass


class _FakeJobs:
    """Just enough surface for the job-tracking tools' capability check."""

    def get(self, job_id: str, *, registrant_id: str | None = None) -> Any:
        return None

    def list(self, *, registrant_id: str | None = None) -> list[Any]:
        return []

    async def cancel(self, job_id: str, *, registrant_id: str | None = None) -> bool:
        return False


class _FakeComms:
    """Just enough surface for build_hub_tool: the role test it branches on."""

    def is_child(self, job_id: str | None) -> bool:
        return False


async def _ask_user(questions: list[Any]) -> dict[str, list[str]] | None:
    return None


@pytest.fixture()
def three_effort_tiers(tmp_path, monkeypatch) -> None:
    """``lo``/``med``/``hi`` configured for the tests that audit the ``effort``
    enum on the wire. The ``agent``/``task`` schemas advertise only CONFIGURED
    tiers (an unconfigured one is a guaranteed launch failure), so with the
    suite's isolated HOME the enum would otherwise be ``["inherit"]`` alone and
    these tests would no longer prove that every tier survives the client.

    ``model_choice: "model"`` for the same reason, one level up: an enum on the
    wire exists only in the arm where a delegating model may pick a tier, and
    the shipped default (``operator``) removes the field entirely. This fixture
    is about what a CLIENT does with the members, so it opts into the arm that
    has any."""
    from local_operator.config import ConfigManager

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    ConfigManager(tmp_path / "config").set_config_value(
        "subagents",
        {
            "model_choice": "model",
            "models": {"lo": "openai/gpt-5-mini", "med": "openai/gpt-5", "hi": "anthropic/opus"},
        },
    )


def _default_tools_with_agent() -> list[AgentTool]:
    """Build the genuinely COMPLETE inventory, not merely the ungated part.

    A context carrying only ``agent_registry`` builds 15 of the 23 tools: every
    ``createIf``-gated one drops out, and five of those (``task``, ``hub``,
    ``jobs``, ``wake``, ``team``) declare enums of their own. ``ask`` is gated
    too but has no enum; it is still in the floor so a silent drop of the ask
    hook still fails here. Auditing enum members over that reduced set would
    let an empty member ship in any of the five while a test named for the
    full bundle stayed green — the same class of gap that let the ``agent``
    effort sentinel reach a provider. Every capability is therefore attached
    so the audit sees the whole emitted surface.
    """

    tools = create_tools(
        ToolContext(
            cwd=".",
            agent_registry=object(),
            team_registry=object(),
            wake_scheduler=_FakeScheduler(),
            jobs=_FakeJobs(),
            subagent_comms=_FakeComms(),
            subagent_launcher=lambda label, prompt, **kwargs: "job-fake",
            has_ui=True,
            ask_user=_ask_user,
        )
    )
    # The point of this helper is coverage breadth, so assert the breadth rather
    # than trusting it: a future gate that silently drops a tool must fail here
    # instead of quietly narrowing every audit built on top of it. ``browser``
    # is excluded from the floor because its builder probes a real CMUX surface
    # that CI does not have.
    names = {tool.name for tool in tools}
    assert {"agent", "task", "hub", "jobs", "wake", "ask", "team"} <= names
    return tools


async def test_openrouter_gemini_full_tool_bundle_has_no_empty_enum_member(
    three_effort_tiers,
) -> None:
    """Exercise the real OpenRouter client and complete registry-built bundle."""

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_sse([{"choices": [{"delta": {}, "finish_reason": "stop"}]}]),
            headers={"content-type": "text/event-stream"},
        )

    tools = _default_tools_with_agent()
    assert "agent" in {tool.name for tool in tools}
    spec = _spec(provider="openrouter", model_id="google/gemini-3.7-flash")
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = client_for_spec(spec, http_client=http)

    await _collect(
        client.stream(
            ChatRequest(
                model=spec,
                messages=[Message.user("Use the tools if useful")],
                tools=tools,
            ),
            "test-key",
        )
    )
    await http.aclose()

    assert "" not in _enum_members(captured["body"]["tools"])
    agent = next(tool for tool in captured["body"]["tools"] if tool["function"]["name"] == "agent")
    effort = agent["function"]["parameters"]["properties"]["effort"]
    assert effort["enum"] == ["lo", "med", "hi", "inherit"]


def test_direct_google_full_tool_bundle_has_no_empty_enum_member(three_effort_tiers) -> None:
    tools = _default_tools_with_agent()
    body = GoogleClient()._build_body(
        ChatRequest(
            model=_spec(provider="google", model_id="gemini-3.7-flash"),
            messages=[Message.user("Use the tools if useful")],
            tools=tools,
        )
    )

    declarations = body["tools"][0]["function_declarations"]
    assert "" not in _enum_members(declarations)
    agent = next(declaration for declaration in declarations if declaration["name"] == "agent")
    effort = agent["parameters"]["properties"]["effort"]
    assert effort["enum"] == ["lo", "med", "hi", "inherit"]


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [("openai", "gpt-5.4"), ("openrouter", "qwen/qwen3-coder")],
)
def test_openai_compatible_models_keep_agent_effort_semantics(
    three_effort_tiers, provider: str, model_id: str
) -> None:
    """Ordinary OpenAI/Qwen routes receive every tier plus the clear sentinel."""

    tools = _default_tools_with_agent()
    request = ChatRequest(
        model=_spec(provider=provider, model_id=model_id),
        messages=[Message.user("clear it")],
        tools=tools,
    )
    body = OpenAICompatClient("https://compat.example/v1")._build_body(request)
    agent = next(tool for tool in body["tools"] if tool["function"]["name"] == "agent")
    effort = agent["function"]["parameters"]["properties"]["effort"]

    # The optional field rides the wire as its plain enum: ``create_tools``
    # collapses pydantic's ``anyOf: [T, null]`` for an optional property
    # (``tools.registry.collapse_optional_nulls``); omitting it still clears.
    assert effort["enum"] == ["lo", "med", "hi", "inherit"]
    assert effort["type"] == "string" and "anyOf" not in effort


@pytest.mark.parametrize("provider", ["openrouter", "deepseek"])
async def test_compat_providers_stay_on_chat_completions_for_responses_model(
    provider: str,
) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            content=_sse([{"choices": [{"delta": {}, "finish_reason": "stop"}]}]),
            headers={"content-type": "text/event-stream"},
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    spec = ModelSpec(
        provider=provider,
        model_id="openai/gpt-5.4",
        supports_responses_api=True,
    )
    client = client_for_spec(spec, http_client=http, openai_api="responses")
    await _collect(client.stream(ChatRequest(model=spec, messages=[Message.user("hi")]), "key"))
    assert captured["url"].endswith("/chat/completions")
    await http.aclose()


async def test_openai_oauth_routes_to_codex_responses_with_required_headers() -> None:
    """ChatGPT OAuth uses the Codex endpoint rather than the public API."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200, content=_responses_sse(), headers={"content-type": "text/event-stream"}
        )

    client = OpenAICompatClient(
        base_url="https://api.openai.com/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    access = OAuthAccess(
        access_token="chatgpt-token", credential_id=2, org_id="acct-42", kind="oauth"
    )
    events = await _collect(
        client.stream(
            ChatRequest(model=_spec("openai", "gpt-5"), messages=[Message.user("hi")]),
            "chatgpt-token",
            oauth_access=access,
        )
    )
    assert captured["url"] == "https://chatgpt.com/backend-api/codex/responses"
    assert captured["headers"]["chatgpt-account-id"] == "acct-42"
    assert captured["headers"]["authorization"] == "Bearer chatgpt-token"
    assert captured["headers"]["openai-beta"] == "responses=experimental"
    assert captured["headers"]["originator"] == "local-operator"
    assert captured["body"]["store"] is False
    assert "input" in captured["body"] and "messages" not in captured["body"]
    assert "max_output_tokens" not in captured["body"]
    texts = [e.delta for e in events if isinstance(e, StreamTextDelta)]
    assert texts == ["Hello", " ChatGPT"]
    usage = events[-1].usage
    assert usage.input_tokens == 12 and usage.output_tokens == 4 and usage.cache_read_tokens == 3


async def test_openai_api_key_stays_on_completions() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        return httpx.Response(
            200,
            content=_sse([{"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]}]),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        base_url="https://api.openai.com/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    await _collect(
        client.stream(
            ChatRequest(model=_spec("openai", "gpt-4o"), messages=[Message.user("hi")]), "sk-test"
        )
    )
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert "chatgpt-account-id" not in captured["headers"]


async def test_google_system_instruction_and_tool_result_blocks() -> None:
    """PR-17: system blocks use systemInstruction; tool results render from
    content blocks with empty-backfill."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=(
                b'data: {"candidates": [{"content": {"parts": [{"text": "ok"}]}, '
                b'"finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 3, '
                b'"candidatesTokenCount": 1}}\n\n'
            ),
            headers={"content-type": "text/event-stream"},
        )

    client = GoogleClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    assistant = Message(role="assistant", tool_calls=[ToolCall(id="c1", name="t", arguments={})])
    result = Message(
        role="tool", tool_call_id="c1", tool_name="t", content=[TextContent(text="tool says hi")]
    )
    empty_result = Message(role="tool", tool_call_id="c2", tool_name="u", content=[])
    request = ChatRequest(
        model=_spec("google", "gemini-2.5-pro"),
        system_blocks=["instructions"],
        messages=[assistant, result, empty_result],
    )
    events = await _collect(client.stream(request, "goog-key"))
    body = captured["body"]
    assert body["systemInstruction"]["parts"] == [{"text": "instructions"}]
    # No system block folded into contents.
    assert all(c["parts"] != [{"text": "instructions"}] for c in body["contents"])
    responses = [
        p["functionResponse"]
        for c in body["contents"]
        for p in c["parts"]
        if "functionResponse" in p
    ]
    by_name = {r["name"]: r["response"]["content"] for r in responses}
    assert by_name["t"] == "tool says hi"
    assert by_name["u"] == "[tool returned no output]"
    assert events[-1].stop_reason == "stop"


def test_anthropic_cache_breakpoints_capped_at_four() -> None:
    """PR-18: many system blocks must not exceed the 4-marker cap; the
    stable head stays breakpointed, nothing beyond the cap."""
    blocks = [f"block-{i}" for i in range(9)]
    rendered = AnthropicClient._system_blocks(blocks)
    marked = [b for b in rendered if "cache_control" in b]
    assert len(marked) == 4  # capped at MAX_CACHE_BREAKPOINTS
    assert all(rendered[i]["cache_control"] == {"type": "ephemeral"} for i in range(4))
    assert all("cache_control" not in rendered[i] for i in range(4, 9))


def test_retry_after_http_date_parsed() -> None:
    """PR-22: Retry-After in HTTP-date form is converted to milliseconds."""
    import email.utils
    import time as _time

    from local_operator.providers.clients import _parse_retry_after

    future = _time.time() + 10
    header = email.utils.formatdate(future, usegmt=True)
    response = httpx.Response(429, headers={"retry-after": header})
    parsed = _parse_retry_after(response)
    assert parsed is not None and 8000 <= parsed <= 12000


# ---------------------------------------------------------------------------
# Error fidelity — what the provider actually said, and how fast it clears
# ---------------------------------------------------------------------------


class TestErrorMessageExtraction:
    """The reported frame was ``✕ HTTP 404:`` — a wrong status and an EMPTY
    message. This class covers the empty half: every body shape a provider
    packs its explanation into has to reach the frame, because that text is
    what says which limit was hit and when it resets.
    """

    def _error(self, response: httpx.Response) -> ProviderError:
        with pytest.raises(ProviderError) as excinfo:
            raise_for_status(response)
        return excinfo.value

    def test_openai_style_error_message(self) -> None:
        error = self._error(
            httpx.Response(429, json={"error": {"message": "You exceeded your quota."}})
        )
        assert error.message == "You exceeded your quota."

    def test_google_wraps_its_error_in_a_single_element_list(self) -> None:
        """``streamGenerateContent`` answers a pre-stream failure with
        ``[{"error": ...}]``. A mapping-only extractor read straight past the
        list to ``response.text``, which is how a real quota error arrived with
        its message replaced by raw JSON — or, once the body was empty, by
        nothing at all."""
        error = self._error(
            httpx.Response(
                429,
                json=[
                    {
                        "error": {
                            "code": 429,
                            "message": "Resource has been exhausted (e.g. check quota).",
                            "status": "RESOURCE_EXHAUSTED",
                        }
                    }
                ],
            )
        )
        assert error.message == "Resource has been exhausted (e.g. check quota)."
        assert error.kind == "quota"

    def test_blank_message_key_falls_through_instead_of_winning(self) -> None:
        """``error.get("message", error)`` treated a present-but-EMPTY key as an
        answer, so a provider that sent the field blank produced an error that
        printed nothing."""
        error = self._error(
            httpx.Response(400, json={"error": {"message": "", "detail": "model_not_supported"}})
        )
        assert error.message == "model_not_supported"

    def test_bare_error_string_and_detail_shapes(self) -> None:
        assert self._error(httpx.Response(500, json={"error": "server overloaded"})).message == (
            "server overloaded"
        )
        assert self._error(httpx.Response(422, json={"detail": "input too long"})).message == (
            "input too long"
        )

    def test_openrouter_upstream_text_is_recovered_from_metadata_raw(self) -> None:
        """OpenRouter's ``message`` is the useless half ("Provider returned
        error"); the ORIGIN provider's real text is JSON-encoded one level down
        in ``metadata.raw``. Both are kept because the raw part is the one that
        names the limit."""
        error = self._error(
            httpx.Response(
                429,
                json={
                    "error": {
                        "message": "Provider returned error",
                        "code": 429,
                        "metadata": {
                            "provider_name": "Google",
                            "raw": json.dumps(
                                {"error": {"message": "Quota exceeded for quota metric 'Requests'"}}
                            ),
                        },
                    }
                },
            )
        )
        assert error.message == (
            "Google returned error: Quota exceeded for quota metric 'Requests'"
        )
        assert error.kind == "quota"

    def test_empty_body_still_says_something(self) -> None:
        """The reported frame, reproduced: a gateway rejecting an unknown model
        answers 404 with no body at all. ``ProviderError`` refuses to be
        wordless, so the floor is the status's own meaning."""
        error = self._error(httpx.Response(404, content=b""))
        assert error.message == "Not Found — the provider sent no error message"
        assert str(error) == (
            "invalid request (HTTP 404): Not Found — the provider sent no error message"
        )

    def test_non_json_body_is_carried_through(self) -> None:
        error = self._error(httpx.Response(502, content=b"<html>bad gateway</html>"))
        assert error.message == "<html>bad gateway</html>"
        assert error.kind == "transient"


class TestOpaqueAggregator400:
    """An aggregator relays an UPSTREAM failure as an HTTP 400 whose body names
    nothing. Session e13d092c093c recorded the shape — ``message`` exactly
    "Provider returned error", ``metadata.raw`` a bare "ERROR", provider_name
    "Stealth" — arriving intermittently on a request that live probes at ~750k
    tokens answered 200 seconds later, and again during the investigation.
    Classified ``request``, it aborted the turn before rotation or fallback
    could serve it; these tests pin both sides of the new line: the opaque
    sentinel is transient/retryable, every 400 with real diagnostics stays an
    answer."""

    def _error(self, response: httpx.Response) -> ProviderError:
        with pytest.raises(ProviderError) as excinfo:
            raise_for_status(response)
        return excinfo.value

    @staticmethod
    def _openrouter_body(raw: str, provider: str = "Stealth") -> dict[str, Any]:
        return {
            "error": {
                "message": "Provider returned error",
                "code": 400,
                "metadata": {"raw": raw, "provider_name": provider},
            }
        }

    def test_the_reported_sentinel_is_transient(self) -> None:
        """The exact wire body from the session: bare "ERROR" in ``raw``."""
        error = self._error(httpx.Response(400, json=self._openrouter_body("ERROR")))
        assert (error.kind, error.retryable) == ("transient", True)
        # The frame still shows what the wire said — no invented diagnostics —
        # but the generic "Provider" is replaced by the origin host the
        # aggregator named, so the reader knows WHO failed.
        assert error.message == "Stealth returned error: ERROR"

    def test_a_quoted_json_string_sentinel_is_transient_too(self) -> None:
        """``raw`` is defined as JSON-encoded, so the sentinel can arrive as
        ``\"\\\"ERROR\\\"\"`` and parse straight back to quotes."""
        error = self._error(httpx.Response(400, json=self._openrouter_body(json.dumps("ERROR"))))
        assert (error.kind, error.retryable) == ("transient", True)

    def test_actionable_upstream_diagnostics_stay_request(self) -> None:
        """A ``raw`` holding the origin provider's REAL body is an answer, not
        weather: the same outer message with real diagnostics keeps kind
        ``request`` so a genuinely broken request is not retried."""
        body = self._openrouter_body(
            json.dumps({"error": {"message": "context length exceeded"}}),
            provider="Google",
        )
        error = self._error(httpx.Response(400, json=body))
        assert (error.kind, error.retryable) == ("request", False)
        assert "context length exceeded" in error.message

    def test_real_text_in_raw_stays_request(self) -> None:
        """A non-JSON ``raw`` that still SAYS something is actionable."""
        error = self._error(
            httpx.Response(
                400,
                json=self._openrouter_body("This model's maximum context length is 16385 tokens"),
            )
        )
        assert (error.kind, error.retryable) == ("request", False)

    def test_direct_provider_400s_are_untouched(self) -> None:
        """Only the aggregator's exact outer message qualifies; ordinary 400s
        keep their classification whatever their metadata holds."""
        plain = self._error(httpx.Response(400, json={"error": {"message": "bad field"}}))
        assert (plain.kind, plain.retryable) == ("request", False)
        other_message = self._error(
            httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Provider error",
                        "code": 400,
                        "metadata": {"raw": "ERROR", "provider_name": "Stealth"},
                    }
                },
            )
        )
        assert (other_message.kind, other_message.retryable) == ("request", False)

    def test_nested_error_object_sentinel_is_transient(self) -> None:
        """``_openrouter_upstream_text`` unwraps a nested ``error`` object, so a
        structurally-richer body whose CONTENT is still the bare word carries no
        more information than the flat sentinel and matches too. Documented as a
        deliberate widening rather than left to chance."""
        body = self._openrouter_body(json.dumps({"error": {"message": "ERROR"}}))
        error = self._error(httpx.Response(400, json=body))
        assert (error.kind, error.retryable) == ("transient", True)

    def test_unbalanced_quote_runs_stay_request(self) -> None:
        """Only MATCHED quote pairs are peeled, so this does NOT reduce to the
        sentinel -- and on a 400 that is the whole question.

        A body that says something, even something malformed, is the origin
        refusing our request, and a relayed 400 is not retried. Only a body
        that reduces exactly to the sentinel proves nobody tried to say
        anything. ``str.strip`` would take any run of either character and
        collapse this to "error", handing it the transient path by accident;
        peeling pairs keeps that a decision rather than an artefact of the
        API."""
        error = self._error(httpx.Response(400, json=self._openrouter_body("'''ERROR\"\"")))
        assert (error.kind, error.retryable) == ("request", False)

    def test_opaque_5xx_shape_is_unchanged(self) -> None:
        """A 5xx carrying the same opaque body was already retryable by status
        and must stay that way."""
        body = self._openrouter_body("ERROR")
        body["error"]["code"] = 502
        error = self._error(httpx.Response(502, json=body))
        assert (error.kind, error.retryable) == ("transient", True)


class TestRelayedUpstream404:
    """A relayed upstream 404 whose text READS like an answer but is weather.

    Session 2be018a98088 (2026-09-04) died twice in 75 seconds on
    ``openrouter/meta/muse-spark-1.3`` with HTTP 404 and the upstream words
    "The requested model was not found." Six successful calls on the IDENTICAL
    model id landed between the two failures, and the model's single endpoint
    reported 99.98% 30-minute uptime, so the id cannot have been the cause: it
    was Meta transiently failing to resolve its own snapshot, relayed by
    OpenRouter under a 404.

    The old predicate missed it on two counts \u2014 it was gated on 400, and it
    demanded a bare sentinel where this body carried plausible prose \u2014 so the
    failure was classified ``request`` and the turn was aborted with no retry
    and no failover.

    The discrimination pinned here is STRUCTURAL, verified against the live API
    on 2026-09-04: OpenRouter answers a model id it does not know with a flat
    400 naming the slug, and a routing refusal with a flat 404 naming the
    preference. Neither carries ``metadata.raw``. Only a genuine relay does.
    """

    def _error(self, response: httpx.Response) -> ProviderError:
        with pytest.raises(ProviderError) as excinfo:
            raise_for_status(response)
        return excinfo.value

    @staticmethod
    def _relay(status: int, raw: str, provider: str = "Meta") -> dict[str, Any]:
        return {
            "error": {
                "message": "Provider returned error",
                "code": status,
                "metadata": {"raw": raw, "provider_name": provider, "is_byok": False},
            }
        }

    def test_the_recorded_404_is_transient_and_names_the_upstream(self) -> None:
        """The exact wire body from the session."""
        raw = json.dumps(
            {
                "error": {
                    "message": "The requested model was not found.",
                    "type": "invalid_request_error",
                }
            }
        )
        error = self._error(httpx.Response(404, json=self._relay(404, raw)))
        assert (error.kind, error.retryable) == ("transient", True)
        # The frame must name Meta rather than the ambiguous "Provider": the
        # user is looking at an aggregator, so "provider" alone does not say
        # whether the gateway or the model host failed.
        assert str(error) == (
            "transient provider error (HTTP 404): "
            "Meta returned error: The requested model was not found."
        )

    def test_flat_unknown_model_400_still_fails_fast(self) -> None:
        """OpenRouter's OWN refusal of a bad slug: flat body, no relay
        envelope, names the slug. This is the case a user really can fix, so it
        must keep failing immediately instead of burning the retry budget."""
        body = {"error": {"message": "meta/muse-spark-9.9 is not a valid model ID", "code": 400}}
        error = self._error(httpx.Response(400, json=body))
        assert (error.kind, error.retryable) == ("request", False)

    def test_flat_routing_404_still_fails_fast(self) -> None:
        """The aggregator's own routing refusal, also flat and also actionable
        (the caller's provider preference is wrong)."""
        body = {
            "error": {
                "message": (
                    "No allowed providers are available for the selected model. "
                    "Providers serving meta/muse-spark-1.3-20260902: meta, but your "
                    "request's provider.only preference permits only: groq."
                ),
                "code": 404,
                "metadata": {"available_providers": ["meta"], "requested_providers": ["groq"]},
            }
        }
        error = self._error(httpx.Response(404, json=body))
        assert (error.kind, error.retryable) == ("request", False)

    def test_a_relayed_complaint_naming_a_request_field_stays_request(self) -> None:
        """Review finding B1, pinned.

        The relay envelope proves PROVENANCE, not retryability. These bodies
        were captured from the LIVE API on 2026-09-04 by sending deliberately
        malformed requests: each arrives fully wrapped, with a
        ``provider_name``, and each is a defect in our own bytes that no retry
        can fix. An earlier draft keyed on the envelope alone and retried them
        12 times over ~35s apiece.

        What separates them from the incident is ``param``: the origin names
        the offending field of OUR request. The incident names none, because
        nothing about the request was the problem."""
        for inner in (
            {
                "message": "Invalid 'tools[0].function.name': does not match pattern.",
                "type": "invalid_request_error",
                "param": "tools[0].function.name",
                "code": "invalid_value",
            },
            {
                "message": "Invalid schema for response_format 'x'.",
                "type": "invalid_request_error",
                "param": "response_format",
                "code": None,
            },
            {
                "message": "Invalid value: 'wizard'.",
                "type": "invalid_request_error",
                "param": "messages[0].role",
            },
        ):
            error = self._error(
                httpx.Response(400, json=self._relay(400, json.dumps({"error": inner}), "OpenAI"))
            )
            assert (error.kind, error.retryable) == ("request", False), inner["param"]

    def test_type_alone_cannot_discriminate(self) -> None:
        """Why the predicate does not key on ``type``.

        The incident and the malformed-request bodies are BOTH
        ``invalid_request_error``. Only the presence of ``param`` tells them
        apart, so a future edit that reaches for ``type`` instead has this test
        to explain why that cannot work."""
        shared = {"message": "...", "type": "invalid_request_error"}
        weather = self._error(
            httpx.Response(404, json=self._relay(404, json.dumps({"error": dict(shared)})))
        )
        ours = self._error(
            httpx.Response(
                400, json=self._relay(400, json.dumps({"error": {**shared, "param": "top_p"}}))
            )
        )
        assert weather.kind == "transient"
        assert ours.kind == "request"

    def test_relayed_overflow_without_param_stays_request(self) -> None:
        """Review finding M1, pinned.

        A provider can report an overflow WITHOUT naming a param -- anthropic's
        "prompt is too long" and google's token-count wording both do. Those
        are deterministic in the same way (the request is too big and stays too
        big), so they are carved out by the harness's canonical
        ``CONTEXT_LENGTH_MARKERS`` rather than by a second list maintained
        here, which is what stops the two from drifting apart."""
        for text in (
            "prompt is too long: 250000 tokens > 200000 maximum",
            "The input token count exceeds the maximum context window",
            "This model's maximum context length is 16385 tokens",
        ):
            error = self._error(
                httpx.Response(400, json=self._relay(400, json.dumps({"error": {"message": text}})))
            )
            assert (error.kind, error.retryable) == ("request", False), text

    def test_the_shared_marker_list_is_the_harness_one(self) -> None:
        """The carve-out must stay wired to the canonical list, not a copy.

        Asserting identity rather than contents is deliberate: a test that
        re-listed the wordings would itself become the third copy this finding
        was about."""
        from local_operator.incidents import CONTEXT_LENGTH_MARKERS as canonical
        from local_operator.providers import clients

        assert clients.CONTEXT_LENGTH_MARKERS is canonical

    def test_a_quoted_overflow_is_still_recognised(self) -> None:
        """Quoting is the aggregator's formatting, not part of the signal: a
        quoted overflow must carve out exactly like a bare one, or a
        deterministic failure would be retried purely because it arrived
        wrapped in quotes."""
        raw = json.dumps("This model's maximum context length is 16385 tokens")
        error = self._error(httpx.Response(400, json=self._relay(400, raw)))
        assert (error.kind, error.retryable) == ("request", False)

    def test_a_relayed_400_fails_fast_in_every_vendor_dialect(self) -> None:
        """Review finding B2 (round 2), pinned.

        The round-1 fix keyed on the OpenAI-dialect ``param`` field, which
        anthropic (via Vertex), google AI Studio and cohere do not send \u2014 so
        their malformed requests were still retried 12 times over ~35s. These
        bodies were captured from the LIVE API on 2026-09-04 and carry NO
        ``param``.

        The dialect-independent signal is the status. Probing a deliberately
        malformed request across six model families, every relayed complaint
        about our request was a 400 and not one was a 404, because "the request
        was bad" is what 400 MEANS. Keying on it needs no vendor schema
        knowledge, which is what made the previous attempt fragile: new
        provider, new dialect, same bug."""
        for provider, inner in (
            ("Google", {"message": "tools.0.custom.name: String should match pattern"}),
            (
                "Google AI Studio",
                {"message": "Invalid function name.", "code": 400, "status": "INVALID_ARGUMENT"},
            ),
            ("Cohere", {"message": "invalid request: tool name invalid"}),
            ("Meta", {"message": "`max_output_tokens` The number must be `>= 16`."}),
        ):
            error = self._error(
                httpx.Response(400, json=self._relay(400, json.dumps({"error": inner}), provider))
            )
            assert (error.kind, error.retryable) == ("request", False), provider

    def test_a_relayed_overflow_on_a_404_stays_request(self) -> None:
        """QA finding Q3 (round 2), pinned.

        An overflow is deterministic however it is delivered, so it must not
        take the 404 weather path. These are the vendor wordings an audit found
        the canonical list missing \u2014 google/vertex counts tokens, mistral and
        bedrock phrase it differently again \u2014 each of which would otherwise
        have re-created the very cascade this PR removes."""
        for text in (
            "The input token count (1200000) exceeds the maximum number of tokens allowed",
            "Too many tokens in prompt",
            "Input is too long for requested model",
            "prompt is too long: 250000 tokens > 200000 maximum",
        ):
            error = self._error(
                httpx.Response(404, json=self._relay(404, json.dumps({"error": {"message": text}})))
            )
            assert (error.kind, error.retryable) == ("request", False), text

    def test_caller_status_bodies_never_become_retryable(self) -> None:
        """Review finding M1 (round 3), pinned.

        401/403/402 describe the CALLER's standing, not a request, and each has
        its own recovery: rotation, or a bill. A draft that short-circuited a
        bare sentinel to retryable before checking the status bought a 401 ten
        same-credential retries (~51s) before rotation was reached, because the
        driver's ladder returns early on ``not retryable``.

        Asserts ``retryable`` as well as ``kind`` deliberately: the previous
        version of this test checked only the kind, so it passed throughout the
        regression and did not test the thing its name promised. 429 is
        included to pin the other direction -- it was already retryable by
        status and must stay so."""
        for status, kind, retryable in (
            (401, "auth", False),
            (403, "auth", False),
            (402, "quota", False),
            (429, "quota", True),
        ):
            error = self._error(httpx.Response(status, json=self._relay(status, "ERROR")))
            assert (error.kind, error.retryable) == (kind, retryable), status

    def test_an_absurdly_long_provider_name_is_not_rendered(self) -> None:
        """Review finding M3, pinned.

        ``provider_name`` is provider-controlled text sharing the 500-char
        frame budget with the upstream diagnostics. A 300-char attribution
        would push the part that says what actually went wrong off the end,
        making the frame strictly worse than the generic wording it replaced,
        so an implausible name is dropped instead of trusted."""
        body = {
            "error": {
                "message": "Provider returned error",
                "code": 404,
                "metadata": {
                    "raw": json.dumps({"error": {"message": "the real diagnostics"}}),
                    "provider_name": "X" * 300,
                },
            }
        }
        error = self._error(httpx.Response(404, json=body))
        assert "the real diagnostics" in error.message
        assert "XXX" not in error.message

    def test_a_hostile_provider_name_cannot_corrupt_the_frame(self) -> None:
        """Review B3 / QA Q2 (round 2), pinned.

        ``provider_name`` is provider-controlled text rendered into a terminal
        frame. An earlier draft collapsed whitespace only, which left ESC
        untouched \u2014 QA drove the real app and found the notice rendering as
        nothing but its ``!`` glyph, with a live ``ESC[2J`` and an OSC title
        injection reaching the terminal.

        Sanitised through the approval prompts' own primitive, so control
        sequences, C1 8-bit forms, and bidi/format characters (which reverse
        rendered order without being control codes) are all neutralised by the
        rule the rest of the app already trusts."""
        hostile = {
            "ansi-erase": "Meta\x1b[2K\x1b[1G",
            "ansi-clear": "Meta\x1b[2J",
            "osc-title": "Meta\x1b]0;pwned\x07",
            "c1-csi": "Meta\x9b31m",
            "bel": "Meta\x07",
            "nul": "Meta\x00",
            "rtl-override": "Meta\u202e",
            "zero-width-joiner": "Me\u200dta",
            "newline": "Meta\nFAKE: approved",
        }
        for label, name in hostile.items():
            body = {
                "error": {
                    "message": "Provider returned error",
                    "code": 404,
                    "metadata": {
                        "raw": json.dumps({"error": {"message": "the real diagnostics"}}),
                        "provider_name": name,
                    },
                }
            }
            message = self._error(httpx.Response(404, json=body)).message
            assert "the real diagnostics" in message, label
            for char in message:
                assert unicodedata.category(char) != "Cf", (label, message)
                assert not (ord(char) < 0x20 or 0x80 <= ord(char) <= 0x9F), (label, message)

    def test_message_without_provider_name_keeps_its_wording(self) -> None:
        """Attribution is never invented: a relay body that omits
        ``provider_name`` keeps the aggregator's original wording."""
        body = {
            "error": {
                "message": "Provider returned error",
                "code": 404,
                "metadata": {"raw": json.dumps({"error": {"message": "upstream exploded"}})},
            }
        }
        error = self._error(httpx.Response(404, json=body))
        assert error.message == "Provider returned error: upstream exploded"
        assert (error.kind, error.retryable) == ("transient", True)


class TestOpaqueAggregator400InBand:
    """The aggregator's OTHER relay channel for the identical upstream failure.

    Once the gateway has committed HTTP 200 it cannot use the status line, so it
    delivers the same opaque body as an in-band error chunk (the shape
    ``test_openai_compat_mid_stream_error_chunk_unwraps_upstream_raw`` pins for a
    502). Classified from ``code`` alone that body was ``request``/not-retryable
    and killed the turn, so the fix had to reach both channels: which relay the
    aggregator picks is not something the caller can influence, and the two must
    agree."""

    @staticmethod
    def _chunk(raw: str, code: int = 400) -> dict[str, Any]:
        return {
            "id": "gen-1",
            "error": {
                "code": code,
                "message": "Provider returned error",
                "metadata": {"raw": raw, "provider_name": "Stealth"},
            },
            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
        }

    async def _stream_error(self, chunk: dict[str, Any]) -> ProviderError:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse([chunk]),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.test.example/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        with pytest.raises(ProviderError) as excinfo:
            await _collect(
                client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
            )
        return excinfo.value

    async def test_in_band_sentinel_is_transient(self) -> None:
        """The reported body, delivered mid-stream instead of pre-stream."""
        error = await self._stream_error(self._chunk("ERROR"))
        assert error.status == 400
        assert (error.kind, error.retryable) == ("transient", True)
        assert "Stealth returned error" in str(error)

    async def test_in_band_actionable_diagnostics_stay_request(self) -> None:
        """Real upstream diagnostics in-band are still an answer, not weather."""
        chunk = self._chunk(json.dumps({"error": {"message": "context length exceeded"}}))
        error = await self._stream_error(chunk)
        assert (error.kind, error.retryable) == ("request", False)
        assert "context length exceeded" in str(error)

    async def test_in_band_other_400s_are_untouched(self) -> None:
        """A different outer message keeps the status-only classification."""
        chunk = self._chunk("ERROR")
        chunk["error"]["message"] = "Provider error"
        error = await self._stream_error(chunk)
        assert (error.kind, error.retryable) == ("request", False)


class TestRetryAfter:
    """ "try again in 40s" is the single most actionable fact in a rate-limit
    error, and providers disagree about where to put it."""

    def test_header_seconds(self) -> None:
        with pytest.raises(ProviderError) as excinfo:
            raise_for_status(
                httpx.Response(429, json={"error": "slow down"}, headers={"retry-after": "42"})
            )
        assert excinfo.value.retry_after_ms == 42_000
        assert "retry in 42s" in str(excinfo.value)

    def test_google_puts_the_delay_in_the_body_and_sends_no_header(self) -> None:
        """Gemini quota 429s carry ``error.details[].retryDelay`` ("41s") and NO
        ``Retry-After``, so the one number the user needs was being dropped."""
        with pytest.raises(ProviderError) as excinfo:
            raise_for_status(
                httpx.Response(
                    429,
                    json={
                        "error": {
                            "message": "Resource has been exhausted.",
                            "details": [
                                {"@type": "type.googleapis.com/google.rpc.QuotaFailure"},
                                {
                                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                    "retryDelay": "41.6s",
                                },
                            ],
                        }
                    },
                )
            )
        assert excinfo.value.retry_after_ms == 41_600
        assert "retry in 42s" in str(excinfo.value)

    def test_no_delay_anywhere_is_not_invented(self) -> None:
        with pytest.raises(ProviderError) as excinfo:
            raise_for_status(httpx.Response(429, json={"error": "slow down"}))
        assert excinfo.value.retry_after_ms is None
        assert "retry in" not in str(excinfo.value)


class TestStatusFlags:
    """``retryable`` and ``auth_error`` are what the failover driver acts on, so
    the mapping from status is pinned rather than inferred from behaviour."""

    @pytest.mark.parametrize(
        ("status", "retryable", "kind"),
        [
            (400, False, "request"),
            (401, False, "auth"),
            (403, False, "auth"),
            (404, False, "request"),
            (408, True, "timeout"),
            (429, True, "quota"),
            (500, True, "transient"),
            (503, True, "transient"),
            (504, True, "timeout"),
            (529, True, "transient"),
        ],
    )
    def test_status_maps_to_retryability_and_kind(
        self, status: int, retryable: bool, kind: str
    ) -> None:
        with pytest.raises(ProviderError) as excinfo:
            raise_for_status(httpx.Response(status, json={"error": "boom"}))
        assert excinfo.value.retryable is retryable
        assert excinfo.value.kind == kind


class TestAnthropicStreamErrorEvent:
    """A mid-stream ``error`` event arrives on an HTTP 200, so its status has to
    come from anthropic's ``type``. Blanket ``retryable=True`` re-sent requests
    the API had already refused."""

    def test_overloaded_is_transient(self) -> None:
        error = _anthropic_stream_error({"type": "overloaded_error", "message": "Overloaded"})
        assert (error.kind, error.retryable) == ("transient", True)
        assert error.message == "overloaded_error: Overloaded"

    def test_rate_limit_is_quota(self) -> None:
        error = _anthropic_stream_error(
            {"type": "rate_limit_error", "message": "Number of request tokens exceeded"}
        )
        assert (error.kind, error.retryable) == ("quota", True)

    def test_invalid_request_is_not_retried(self) -> None:
        error = _anthropic_stream_error(
            {"type": "invalid_request_error", "message": "max_tokens too large"}
        )
        assert (error.kind, error.retryable, error.status) == ("request", False, 400)

    def test_authentication_error_is_auth(self) -> None:
        error = _anthropic_stream_error({"type": "authentication_error", "message": "bad key"})
        assert (error.kind, error.auth_error) == ("auth", True)

    def test_an_event_with_no_text_still_names_itself(self) -> None:
        error = _anthropic_stream_error({"type": "api_error"})
        assert error.message == "api_error"
        assert str(error) == "transient provider error (HTTP 500): api_error"

    def test_an_empty_event_is_not_a_silent_error(self) -> None:
        error = _anthropic_stream_error({})
        assert error.message == "the provider failed without reporting a reason"
        assert error.retryable is True  # unknown type keeps the old assumption


class TestNoPythonReprReachesTheFrame:
    """``str(error)`` stood in the cascade's last slot and put a dict repr in the
    user's error frame — for the very shape the docstring claimed to fix."""

    def _error(self, response: httpx.Response) -> ProviderError:
        with pytest.raises(ProviderError) as excinfo:
            raise_for_status(response)
        return excinfo.value

    def test_a_blank_message_with_no_sibling_falls_to_the_wire_body(self) -> None:
        """The docstring's own example, which used to render
        `invalid request (HTTP 404): {'message': ''}` — a PYTHON repr of a parsed
        object. The fallback is now the body as the provider actually sent it:
        valid JSON, capped, and honest that the message field came through blank.
        A body that is genuinely empty still reaches ``_describe_bare_status`` —
        that is the owner's reported case, covered above."""
        error = self._error(httpx.Response(404, json={"error": {"message": ""}}))
        assert error.message == '{"error":{"message":""}}'
        assert "'message'" not in str(error), "a Python repr must never reach the frame"

    def test_a_non_string_message_falls_to_the_raw_body_not_a_repr(self) -> None:
        """This shape was strictly WORSE than before the cascade: `{'text': 'x'}`
        became `{'message': {'text': 'x'}}`. The real wire bytes beat both."""
        error = self._error(httpx.Response(400, json={"error": {"message": {"text": "nested"}}}))
        assert "'message':" not in error.message
        assert "nested" in error.message  # the body itself, JSON as sent

    def test_every_branch_is_length_capped(self) -> None:
        """The repr branch was the only uncapped one, so a 3 KB error object went
        into a one-line terminal notice whole."""
        from local_operator.providers.clients import MAX_ERROR_MESSAGE_CHARS

        for payload in (
            {"error": {"message": "x" * 4000}},
            {"error": {"code": "y" * 4000}},
            {"detail": "z" * 4000},
            {"error": {"blob": "q" * 4000}},
        ):
            error = self._error(httpx.Response(400, json=payload))
            assert len(error.message) <= MAX_ERROR_MESSAGE_CHARS, payload
        assert len(self._error(httpx.Response(502, content=b"w" * 4000)).message) <= (
            MAX_ERROR_MESSAGE_CHARS
        )


class TestAnAdvertisedWaitIsBounded:
    """``retry_after_ms`` is provider-supplied and reaches SQLite: a usage-limit
    failure feeds it to ``AuthStore.block_credential``, which floors the value
    and has no ceiling. One ``retryDelay: "99999999s"`` wrote a 27,777-hour block
    against a working credential and printed ``retry in 27777h46m``."""

    def _delay(self, response: httpx.Response) -> int | None:
        with pytest.raises(ProviderError) as excinfo:
            raise_for_status(response)
        return excinfo.value.retry_after_ms

    def test_an_absurd_body_delay_is_clamped(self) -> None:
        from local_operator.providers.clients import MAX_RETRY_AFTER_MS

        payload = {
            "error": {
                "message": "exhausted",
                "details": [{"@type": "RetryInfo", "retryDelay": "99999999s"}],
            }
        }
        assert self._delay(httpx.Response(429, json=payload)) == MAX_RETRY_AFTER_MS

    def test_an_absurd_header_delay_is_clamped(self) -> None:
        from local_operator.providers.clients import MAX_RETRY_AFTER_MS

        response = httpx.Response(429, json={"error": "slow"}, headers={"retry-after": "99999999"})
        assert self._delay(response) == MAX_RETRY_AFTER_MS

    def test_an_overflowing_header_does_not_escape_as_overflowerror(self) -> None:
        """``float("1e400")`` is ``inf`` and ``int(inf * 1000)`` raises. It escaped
        ``raise_for_status`` entirely, and in ``ApiEmbedder`` it escaped the
        degrade-gracefully handlers too."""
        response = httpx.Response(429, json={"error": "slow"}, headers={"retry-after": "1e400"})
        assert self._delay(response) is None

    def test_a_zero_header_does_not_erase_the_bodys_real_delay(self) -> None:
        """Zero is not an answer to "how long": the frame drops the wait entirely
        and ``_same_credential_retry_allowed`` reads it as a short throttle and
        grants an immediate same-key retry of a quota error."""
        response = httpx.Response(
            429,
            json={
                "error": {
                    "message": "exhausted",
                    "details": [{"@type": "RetryInfo", "retryDelay": "41s"}],
                }
            },
            headers={"retry-after": "0"},
        )
        assert self._delay(response) == 41_000


class TestEveryDocumentedAnthropicErrorTypeIsMapped:
    """Two were missing, and an unmapped type gets ``status=None`` so
    ``retryable = status is None`` is True — a billing failure was re-sent
    ``max_retries`` times and read as a transient blip."""

    def test_billing_and_conflict_are_not_retried(self) -> None:
        billing = _anthropic_stream_error(
            {"type": "billing_error", "message": "Your credit balance is too low"}
        )
        assert (billing.status, billing.kind, billing.retryable) == (402, "quota", False)
        conflict = _anthropic_stream_error(
            {"type": "conflict_error", "message": "concurrent write"}
        )
        assert (conflict.status, conflict.kind, conflict.retryable) == (409, "request", False)

    def test_the_documented_set_is_complete(self) -> None:
        """Anthropic documents exactly these; an omission is silently a retry."""
        from local_operator.providers.clients import _ANTHROPIC_ERROR_STATUS

        assert set(_ANTHROPIC_ERROR_STATUS) == {
            "invalid_request_error",
            "authentication_error",
            "billing_error",
            "permission_error",
            "not_found_error",
            "conflict_error",
            "request_too_large",
            "rate_limit_error",
            "api_error",
            "timeout_error",
            "overloaded_error",
        }


def test_unknown_provider_raises_value_error() -> None:
    """PR-22: client_for_spec rejects unknown providers instead of silently
    defaulting to the ollama endpoint."""
    from local_operator.providers.clients import client_for_spec

    with pytest.raises(ValueError, match="Unknown provider"):
        client_for_spec(ModelSpec(provider="not-a-provider", model_id="x"))


async def test_openai_compat_context_tokens_is_prompt_total() -> None:
    """OpenAI-style ``prompt_tokens`` already includes cached blocks, so the
    context the provider read equals prompt_tokens. The compaction trigger
    prefers this over its local estimate, so a missing value silently degrades
    the trigger to estimation only."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=_openai_sse_with_tool_call(), headers={"content-type": "text/event-stream"}
        )
    )
    client = OpenAICompatClient(
        "https://api.test.example/v1", http_client=httpx.AsyncClient(transport=transport)
    )
    events = await _collect(
        client.stream(
            ChatRequest(model=_spec(), system_blocks=["be brief"], messages=[Message.user("hi")]),
            "sk-test",
        )
    )
    usage = [e.usage for e in events if isinstance(e, StreamUsageEvent)][-1]
    assert usage.input_tokens == 40
    assert usage.cache_read_tokens == 12
    assert usage.context_tokens == 40


async def test_google_usage_includes_thinking_and_tool_use_tokens() -> None:
    """Gemini bills counters that sit outside candidates/prompt token counts."""
    body = _sse(
        [
            {
                "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "cachedContentTokenCount": 80,
                    "candidatesTokenCount": 20,
                    "thoughtsTokenCount": 30,
                    "toolUsePromptTokenCount": 10,
                    "totalTokenCount": 160,
                },
            }
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    client = GoogleClient(http_client=httpx.AsyncClient(transport=transport))
    events = await _collect(
        client.stream(
            ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
            "g-key",
        )
    )

    usage = [event.usage for event in events if isinstance(event, StreamUsageEvent)][-1]
    assert usage.input_tokens == 110
    assert usage.context_tokens == 110
    assert usage.cache_read_tokens == 80
    assert usage.output_tokens == 50
    assert usage.reasoning_tokens == 30
    assert usage.total_tokens == 160


@pytest.mark.parametrize(
    ("raw", "complete"),
    [
        ({"promptTokenCount": 3}, False),
        ({"candidatesTokenCount": 2}, False),
        ({"promptTokenCount": 0, "candidatesTokenCount": 0}, True),
    ],
)
async def test_google_usage_records_counter_completeness(
    raw: dict[str, Any], complete: bool
) -> None:
    body = _sse([{"candidates": [{"finishReason": "STOP"}], "usageMetadata": raw}])
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = GoogleClient(http_client=http)
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
                "synthetic",
            )
        )
    usage = next(event.usage for event in events if isinstance(event, StreamUsageEvent))
    assert usage._token_counts_reported is complete


@pytest.mark.parametrize(
    ("input_usage", "output_usage", "complete"),
    [
        ({}, {"output_tokens": 1}, False),
        ({"input_tokens": 1}, {}, False),
        ({"input_tokens": 0}, {"output_tokens": 0}, True),
    ],
)
async def test_anthropic_usage_records_counter_completeness(
    input_usage: dict[str, Any], output_usage: dict[str, Any], complete: bool
) -> None:
    body = _sse(
        [
            {"type": "message_start", "message": {"usage": input_usage}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": output_usage},
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = AnthropicClient(http_client=http)
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec(provider="anthropic"), messages=[Message.user("hi")]),
                "synthetic",
            )
        )
    usage = next(event.usage for event in events if isinstance(event, StreamUsageEvent))
    assert usage._token_counts_reported is complete


async def test_anthropic_context_tokens_sums_uncached_and_cached() -> None:
    """Anthropic reports ``input_tokens`` EXCLUDING cached blocks, so context is
    input + cache_read + cache_write. Normalizing here keeps the compaction
    trigger and the TUI status line provider-agnostic."""
    body = _sse(
        [
            {
                "type": "message_start",
                "message": {
                    "usage": {
                        "input_tokens": 500,
                        "cache_read_input_tokens": 8_000,
                        "cache_creation_input_tokens": 1_000,
                    }
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
            {"type": "content_block_delta", "index": 0, "delta": {"text": "ok"}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    client = AnthropicClient(http_client=httpx.AsyncClient(transport=transport))
    events = await _collect(
        client.stream(
            ChatRequest(model=_spec(provider="anthropic"), messages=[Message.user("hi")]), "sk-ant"
        )
    )
    end = [e for e in events if isinstance(e, StreamEndEvent)][-1]
    assert end.usage is not None
    assert end.usage.input_tokens == 500
    assert end.usage.cache_read_tokens == 8_000
    assert end.usage.context_tokens == 9_500


def test_anthropic_message_breakpoints_cover_the_conversation():
    """System-only cache_control stops the warm prefix before the first
    message; the conversation must carry markers too (the §A >=90% target is
    unreachable without them)."""
    from local_operator.providers.clients import AnthropicClient

    request = ChatRequest(
        model=_spec(provider="anthropic"),
        system_blocks=["instructions", "inventory", "skills", "env"],
        messages=[
            Message.user("first"),
            Message.assistant("mid"),
            Message.user("second"),
        ],
    )
    body = AnthropicClient()._build_body(request)
    system_markers = [i for i, e in enumerate(body["system"]) if "cache_control" in e]
    messages = body["messages"]
    last_block = messages[-1]["content"][-1]
    assert "cache_control" in last_block
    prev_user_block = messages[0]["content"][-1]
    assert "cache_control" in prev_user_block
    total = len(system_markers) + 2
    assert total <= AnthropicClient.MAX_CACHE_BREAKPOINTS


def test_openai_compat_markers_gate_on_cache_support():
    from local_operator.providers.clients import OpenAICompatClient

    spec = _spec()
    spec.supports_prompt_cache = True
    cached = OpenAICompatClient("https://x")._build_body(
        ChatRequest(model=spec, messages=[Message.user("a"), Message.user("b")])
    )
    assert cached["messages"][-1]["content"][-1].get("cache_control") == {"type": "ephemeral"}

    spec_nocache = _spec()
    spec_nocache.supports_prompt_cache = False
    plain = OpenAICompatClient("https://x")._build_body(
        ChatRequest(model=spec_nocache, messages=[Message.user("a"), Message.user("b")])
    )
    assert "cache_control" not in str(plain["messages"])


def _strip_cache_markers(value: Any) -> Any:
    """A body fragment normalized for content comparison.

    Drops every ``cache_control`` marker (a directive, not prompt content --
    the live probes behind the settled-boundary policy read token-identical
    prompts across different marker layouts) and normalizes a plain-string
    message body to its single-text-part form, since a marker landing on a
    message converts it from one shape to the other without changing the
    text the provider sees.
    """
    if isinstance(value, dict):
        if isinstance(value.get("content"), str):
            value = {**value, "content": [{"type": "text", "text": value["content"]}]}
        return {k: _strip_cache_markers(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_strip_cache_markers(v) for v in value]
    return value


def _tiny_frame(data: str) -> ImageContent:
    return ImageContent(data=data, mime_type="image/png")


def _frame_history(newest_data: str) -> list[Message]:
    """Task, one settled frame, an acting turn, and the newest frame.

    The shape that matters: the newest image-bearing message is last, so a
    later turn re-renders it while everything before it is already final.
    """
    return [
        Message.user("task"),
        Message.user("older observation", [_tiny_frame("b2xk")]),
        Message.assistant("acting"),
        Message.user("newest observation", [_tiny_frame(newest_data)]),
    ]


def _anthropic_frame_history(newest_data: str) -> list[Message]:
    """A screenshot session the way the ANTHROPIC renderer produces it.

    Screenshots arrive as TOOL RESULTS, and ``AnthropicClient._build_body``
    nests a tool result's frame inside ``tool_result.content`` -- so there is
    no top-level ``image`` part anywhere in the conversation, and a scan that
    only looks at the top level finds no frame at all. Each tool row is
    preceded by its assistant tool-call turn (which is also what stops the
    two rows from being grouped into one user message).
    """
    return [
        Message.user("task"),
        Message(role="assistant", tool_calls=[ToolCall(id="c1", name="shot", arguments={})]),
        Message(
            role="tool",
            tool_call_id="c1",
            content=[TextContent(text="step 1"), _tiny_frame("b2xk")],
        ),
        Message(role="assistant", tool_calls=[ToolCall(id="c2", name="shot", arguments={})]),
        Message(
            role="tool",
            tool_call_id="c2",
            content=[TextContent(text="step 2"), _tiny_frame(newest_data)],
        ),
    ]


def _marked_message_indices(messages: list[dict[str, Any]]) -> list[int]:
    """Every message index carrying a ``cache_control`` marker anywhere."""
    return [i for i, m in enumerate(messages) if "cache_control" in json.dumps(m.get("content"))]


def _image_message_indices(messages: list[dict[str, Any]], part_type: str) -> list[int]:
    return [
        i
        for i, m in enumerate(messages)
        if isinstance(m.get("content"), list)
        and any(p.get("type") == part_type for p in m["content"])
    ]


def test_openai_compat_settled_breakpoint_sits_before_the_newest_frame() -> None:
    """With frames in play the second conversation breakpoint must end its
    block BEFORE the newest image-bearing message -- the frame the wire-budget
    fit walk re-renders on a later turn -- and stay close enough to the tail
    for the provider's backward lookback to reach it. Measured on the 005
    benchmark renders (task_003 cost forensics): the older placement (previous
    user turn) read 9,850 cached tokens of 92,347 and cost $0.2079 on a churn
    turn; this placement read 90,360 and cost $0.0203."""
    spec = _spec()
    spec.supports_prompt_cache = True
    body = OpenAICompatClient("https://x")._build_body(
        ChatRequest(
            model=spec,
            system_blocks=["instructions", "inventory"],
            messages=_frame_history("ZnJhbWU="),
        )
    )
    messages = body["messages"]
    newest = _image_message_indices(messages, "image_url")[-1]
    assert "cache_control" in messages[newest - 1]["content"][-1]
    # still reachable from the final message's marker
    assert len(messages) - (newest - 1) <= 3
    # the head no longer carries the second marker
    assert all("cache_control" not in str(m.get("content")) for m in messages[: newest - 1])
    assert "cache_control" in messages[-1]["content"][-1]


def test_openai_compat_settled_block_survives_a_frame_rerender() -> None:
    """The regression this policy exists for: when the fit walk downsizes the
    newest frame on a later turn and the conversation appends, the bytes
    covered by the earlier turn's settled breakpoint are unchanged, so the
    provider can still serve that prefix from cache."""
    spec = _spec()
    spec.supports_prompt_cache = True

    def build(newest: str, extra: list[Message]) -> dict[str, Any]:
        return OpenAICompatClient("https://x")._build_body(
            ChatRequest(
                model=spec,
                system_blocks=["instructions", "inventory"],
                messages=_frame_history(newest) + extra,
            )
        )

    turn1 = build("RlJBTUU=", [])
    msgs1 = turn1["messages"]
    settled_idx = _image_message_indices(msgs1, "image_url")[-1] - 1
    covered = _strip_cache_markers(msgs1[: settled_idx + 1])
    # The policy has to be LIVE on that block, or this test holds under the
    # old placement too (it compares marker-STRIPPED content, which is the
    # same either way) and could not detect a revert -- which is the only
    # thing that makes it a regression test.
    assert "cache_control" in msgs1[settled_idx]["content"][-1]

    # turn 2: the previously-newest frame is re-rendered smaller (the churn)
    # and the conversation appends a batch
    turn2 = build(
        "RE5HUkU=",
        [
            Message.assistant("acting again"),
            Message.user("later observation", [_tiny_frame("bGF0ZXI=")]),
        ],
    )
    msgs2 = turn2["messages"]
    assert _strip_cache_markers(msgs2[: settled_idx + 1]) == covered
    assert len(msgs2) - settled_idx <= 4  # still inside the lookback
    # the boundary followed the tail: turn 2's own settled message is marked
    settled_idx2 = _image_message_indices(msgs2, "image_url")[-1] - 1
    assert "cache_control" in msgs2[settled_idx2]["content"][-1]
    # sanity: the churn is real -- the newest frame's bytes changed
    churned = _strip_cache_markers(msgs2)[settled_idx + 1]
    assert churned != _strip_cache_markers(msgs1)[settled_idx + 1]


def test_anthropic_settled_breakpoint_replaces_the_old_user_turn_marker() -> None:
    """The Anthropic client follows the same policy: with frames in play the
    second breakpoint ends its block before the newest frame instead of on
    the first user turn, whose block is invisible to the lookback once the
    conversation is long, while the marker budget still holds."""
    body = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic"),
            system_blocks=["instructions", "inventory", "skills", "env"],
            messages=_frame_history("ZnJhbWU="),
        )
    )
    messages = body["messages"]
    newest = _image_message_indices(messages, "image")[-1]
    assert "cache_control" in messages[newest - 1]["content"][-1]
    assert "cache_control" in messages[-1]["content"][-1]
    assert "cache_control" not in str(messages[0].get("content"))
    total = len([e for e in body["system"] if "cache_control" in e]) + 2
    assert total <= AnthropicClient.MAX_CACHE_BREAKPOINTS


def test_anthropic_settled_breakpoint_fires_on_nested_tool_result_frames() -> None:
    """The Anthropic half must fire on the shape the renderer REALLY sends.

    Screenshot sessions put every frame inside ``tool_result.content``, so
    the top level of the body carries no ``image`` part at all. A scan that
    only read the top level returned ``None`` here and left the second marker
    on the newest-but-one tool result -- the frame that is re-encoded on the
    next turn, which is the churn this policy exists to step over.
    """
    body = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic"),
            system_blocks=["instructions", "inventory"],
            messages=_anthropic_frame_history("ZnJhbWU="),
        )
    )
    messages = body["messages"]
    top_level = [
        p
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "image"
    ]
    nested = [
        p
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict)
        and p.get("type") == "tool_result"
        and any(q.get("type") == "image" for q in p["content"] if isinstance(q, dict))
    ]
    assert top_level == [] and len(nested) == 2  # every frame is nested

    # the boundary is the assistant tool-call turn before the newest frame
    assert messages[3]["content"][-1]["type"] == "tool_use"
    assert "cache_control" in messages[3]["content"][-1]
    assert "cache_control" in messages[-1]["content"][-1]
    # ...and not on the older frame's tool result, which is what base marked
    assert _marked_message_indices(messages) == [3, 4]
    total = len([e for e in body["system"] if "cache_control" in e]) + 2
    assert total <= AnthropicClient.MAX_CACHE_BREAKPOINTS


def test_identical_consecutive_frames_keep_the_settled_breakpoint() -> None:
    """Two byte-identical frames must still get two markers.

    An unchanged screen renders identical frame bytes, so the settled block
    and the newest message's block compare EQUAL while being different parts.
    Deduping by value dropped the settled marker and sent the turn with the
    system head and the last message only -- the collapse by another route,
    reached non-deterministically.
    """
    spec = _spec()
    spec.supports_prompt_cache = True
    same = "c2FtZS1mcmFtZQ=="
    body = OpenAICompatClient("https://x")._build_body(
        ChatRequest(
            model=spec,
            system_blocks=["instructions", "inventory"],
            messages=[
                Message.user("task"),
                Message.user("first observation", [_tiny_frame(same)]),
                Message.user("second observation", [_tiny_frame(same)]),
            ],
        )
    )
    messages = body["messages"]
    frames = _image_message_indices(messages, "image_url")
    assert len(frames) == 2
    # both frames keep a marker: the settled boundary is a DIFFERENT part that
    # happens to carry the same bytes, not the last message's block again
    assert _marked_message_indices(messages) == frames


def test_cache_markers_fall_back_to_the_previous_user_turn_without_frames() -> None:
    """Text-only histories keep the historical placement (the previous user
    turn): there is no frame to settle before, and that marker is the one
    that keeps a user-turn prefix warm."""
    spec = _spec()
    spec.supports_prompt_cache = True
    body = OpenAICompatClient("https://x")._build_body(
        ChatRequest(
            model=spec,
            system_blocks=["instructions", "inventory"],
            messages=[Message.user("first"), Message.assistant("mid"), Message.user("second")],
        )
    )
    first_user = next(m for m in body["messages"] if m.get("role") == "user")
    assert "cache_control" in first_user["content"][-1]

    anthropic_body = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic"),
            system_blocks=["instructions", "inventory"],
            messages=[Message.user("first"), Message.assistant("mid"), Message.user("second")],
        )
    )
    assert "cache_control" in anthropic_body["messages"][0]["content"][-1]


def test_tail_cache_breakpoint_skips_trailing_ephemeral_frame_on_both_clients() -> None:
    """A trailing ephemeral frame (e.g. PendingTurn's transient body frame)
    vanishes after the turn settles. Both AnthropicClient and
    OpenAICompatClient must place the tail cache_control breakpoint on the last
    persistent message before it (and keep prev_user on persistent turns),
    falling back to the ephemeral frame only if no persistent message exists."""
    frame = Message.user("ephemeral admitted body")
    frame._ephemeral = True
    assert "_ephemeral" not in frame.model_dump()

    history = [
        Message.user("earlier persistent turn"),
        Message.assistant("earlier reply"),
        Message.user("persistent wake card"),
        frame,
    ]
    spec_oai = _spec(provider="radient", model_id="anthropic/claude-sonnet-5.5")
    spec_oai.supports_prompt_cache = True
    oai_body = OpenAICompatClient("https://api.radienthq.com/v1")._build_body(
        ChatRequest(model=spec_oai, system_blocks=["instructions", "inventory"], messages=history)
    )
    assert "_ephemeral" not in json.dumps(oai_body)
    oai_conv = [m for m in oai_body["messages"] if m["role"] != "system"]
    # Index 0 = earlier persistent user, index 2 = persistent wake card, index 3 = ephemeral frame
    assert _marked_message_indices(oai_conv) == [0, 2]
    assert "cache_control" not in json.dumps(oai_conv[3])

    anth_body = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic"),
            system_blocks=["instructions", "inventory", "skills", "env"],
            messages=history,
        )
    )
    assert "_ephemeral" not in json.dumps(anth_body)
    assert _marked_message_indices(anth_body["messages"]) == [0, 2]
    assert "cache_control" not in json.dumps(anth_body["messages"][3])

    # Degenerate frame-only request falls back to marking the ephemeral message.
    only_oai = OpenAICompatClient("https://api.radienthq.com/v1")._build_body(
        ChatRequest(model=spec_oai, system_blocks=["instructions", "inventory"], messages=[frame])
    )
    only_oai_conv = [m for m in only_oai["messages"] if m["role"] != "system"]
    assert _marked_message_indices(only_oai_conv) == [0]

    only_anth = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic"),
            system_blocks=["instructions", "inventory"],
            messages=[frame],
        )
    )
    assert _marked_message_indices(only_anth["messages"]) == [0]


def test_deep_image_keeps_both_settled_and_prev_user_within_breakpoint_cap() -> None:
    """When an image sits deep in history behind newer text turns, ``prev_user``
    is strictly AFTER ``settled``'s message. Both AnthropicClient and
    OpenAICompatClient must keep BOTH ``settled`` and ``prev_user`` (plus tail)
    so a tail miss does not collapse 200k tokens back to the old image, while
    trimming trailing system markers to stay <= MAX_CACHE_BREAKPOINTS (4)."""
    deep_history = [
        Message.user("task"),
        Message.user("old screenshot", [_tiny_frame("b2xk")]),
        Message.assistant("analyzed"),
        Message.user("follow-up 1"),
        Message.assistant("reply 1"),
        Message.user("follow-up 2"),
        Message.assistant("reply 2"),
        Message.user("follow-up 3"),
    ]
    # Anthropic wire: settled=0 (before image at 1),
    # prev_user=5 (follow-up 2), tail=7 (follow-up 3).
    anth_body = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic"),
            system_blocks=["instructions", "inventory", "skills", "env"],
            messages=deep_history,
        )
    )
    assert _marked_message_indices(anth_body["messages"]) == [0, 5, 7]
    anth_sys_marked = [e for e in anth_body["system"] if "cache_control" in e]
    assert len(anth_sys_marked) == 1  # trimmed from 2 -> 1 to fit 1 + 3 <= 4
    assert len(anth_sys_marked) + 3 <= AnthropicClient.MAX_CACHE_BREAKPOINTS

    # OpenAICompatClient wire: 4 system messages (indices 0..3) + conversation (4..11).
    # settled=4 (task, before image at 5), prev_user=9 (follow-up 2), tail=11 (follow-up 3).
    spec_oai = _spec(provider="radient", model_id="anthropic/claude-sonnet-5.5")
    spec_oai.supports_prompt_cache = True
    oai_body = OpenAICompatClient("https://api.radienthq.com/v1")._build_body(
        ChatRequest(
            model=spec_oai,
            system_blocks=["instructions", "inventory", "skills", "env"],
            messages=deep_history,
        )
    )
    oai_sys = [m for m in oai_body["messages"] if m["role"] == "system"]
    oai_conv = [m for m in oai_body["messages"] if m["role"] != "system"]
    assert _marked_message_indices(oai_conv) == [0, 5, 7]
    oai_sys_marked = [m for m in oai_sys if "cache_control" in json.dumps(m.get("content"))]
    assert len(oai_sys_marked) == 1  # trimmed from 2 -> 1 to fit 1 + 3 <= 4
    total_oai = len(_marked_message_indices(oai_body["messages"]))
    assert total_oai <= OpenAICompatClient.MAX_CACHE_BREAKPOINTS

    # Nested tool_result screenshot deep in history on Anthropic wire too.
    nested_deep = [
        *_anthropic_frame_history("ZnJhbWU="),
        Message.assistant("done with screenshots"),
        Message.user("later text turn 1"),
        Message.assistant("later reply 1"),
        Message.user("later text turn 2"),
    ]
    nested_body = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic"),
            system_blocks=["instructions", "inventory", "skills", "env"],
            messages=nested_deep,
        )
    )
    # settled=3 (assistant tool_use before newest nested image at 4),
    # prev_user=6 (later text turn 1), tail=8 (later text turn 2).
    assert _marked_message_indices(nested_body["messages"]) == [3, 6, 8]
    nested_sys_marked = [e for e in nested_body["system"] if "cache_control" in e]
    assert len(nested_sys_marked) + 3 <= AnthropicClient.MAX_CACHE_BREAKPOINTS


def test_openai_compat_chat_body_carries_prompt_cache_key():
    """Chat-completions body carries prompt_cache_key when the model supports
    caching and the request carries a lineage key. OpenRouter uses this as the
    sticky-routing key; the field is absent when the model reports no cache
    support so non-caching providers are not sent a field they may not know."""
    from local_operator.providers.clients import OpenAICompatClient

    spec = _spec()
    spec.supports_prompt_cache = True
    body = OpenAICompatClient("https://openrouter.ai/api/v1")._build_body(
        ChatRequest(
            model=spec,
            messages=[Message.user("a")],
            prompt_cache_key="lineage-123",
        )
    )
    assert body["prompt_cache_key"] == "lineage-123"

    spec_nocache = _spec()
    spec_nocache.supports_prompt_cache = False
    body = OpenAICompatClient("https://openrouter.ai/api/v1")._build_body(
        ChatRequest(
            model=spec_nocache,
            messages=[Message.user("a")],
            prompt_cache_key="lineage-123",
        )
    )
    assert "prompt_cache_key" not in body


def test_openai_compat_chat_body_omits_prompt_cache_key_without_key():
    """No prompt_cache_key is sent when the request does not carry one, even if
    the model supports caching. This keeps the wire minimal for callers that
    have not opted into lineage-based cache affinity."""
    from local_operator.providers.clients import OpenAICompatClient

    spec = _spec()
    spec.supports_prompt_cache = True
    body = OpenAICompatClient("https://openrouter.ai/api/v1")._build_body(
        ChatRequest(model=spec, messages=[Message.user("a")])
    )
    assert "prompt_cache_key" not in body


def test_openai_compat_chat_body_preserves_fork_lineage(tmp_path):
    """A fork inherits the parent's cache_lineage_id via SessionStreamFn;
    ``_build_body`` must emit that inherited id on the chat-completions wire.

    Hardcoding the same key on both bodies would pass even if the stream-fn
    path stopped plumbing ``cache_lineage_id``. Drive the real fork →
    ``create_stream_fn(..., cache_lineage_id=...)`` path instead.
    """
    from local_operator.fork import fork_parent, fork_session
    from local_operator.model.configure import create_stream_fn
    from local_operator.providers.clients import OpenAICompatClient
    from local_operator.resume import TRANSCRIPT_NAME

    parent_id = "parent-sess"
    parent = tmp_path / "sessions" / parent_id
    parent.mkdir(parents=True)
    (parent / TRANSCRIPT_NAME).write_text("{}\n", encoding="utf-8")
    fork_id = fork_session(tmp_path, parent_id)
    fork_dir = tmp_path / "sessions" / fork_id

    class _Auth:  # only the resolved ids are inspected; nothing is streamed
        pass

    stream = create_stream_fn(
        _Auth(),  # type: ignore[arg-type]
        settings={},
        session_id=fork_id,
        cache_lineage_id=fork_parent(fork_dir) or None,
    )
    lineage = stream._cache_lineage_id
    assert lineage == parent_id

    spec = _spec()
    spec.supports_prompt_cache = True
    body = OpenAICompatClient("https://openrouter.ai/api/v1")._build_body(
        ChatRequest(
            model=spec,
            messages=[Message.user("a"), Message.user("forked")],
            prompt_cache_key=lineage,
        )
    )
    assert body["prompt_cache_key"] == parent_id


def test_reasoning_effort_reaches_openai_and_anthropic_wires() -> None:
    # The ladder is declared on both specs: `_reasoning_effort` refuses a level
    # the model does not accept, so a spec that names one but never lists it is
    # sent no key at all.
    openai_spec = ModelSpec(
        provider="openai",
        model_id="gpt-5.3-codex",
        reasoning=True,
        reasoning_effort="high",
        reasoning_efforts=("low", "medium", "high", "xhigh"),
        supports_sampling_params=False,
    )
    request = ChatRequest(model=openai_spec, messages=[Message.user("hi")])
    openai = OpenAICompatClient("https://api.openai.com/v1")
    assert openai._build_body(request)["reasoning_effort"] == "high"
    assert openai._build_responses_body(request)["reasoning"] == {"effort": "high"}

    anthropic_spec = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5",
        reasoning=True,
        reasoning_effort="max",
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        supports_sampling_params=False,
    )
    anthropic = AnthropicClient()
    body = anthropic._build_body(ChatRequest(model=anthropic_spec, messages=[Message.user("hi")]))
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "max"}
    assert "effort-2025-11-24" in anthropic._headers("key", effort="max")["anthropic-beta"]


# ---------------------------------------------------------------------------
# Sampling parameters — omitted for models that reject them
# ---------------------------------------------------------------------------

#: (wire name, that wire's spelling of top_p). Every wire is exercised for
#: every case on purpose: the pair was written into four bodies independently,
#: and a fix that lands on one leaves the others 400ing — the anthropic wire,
#: the one the bug report was filed against, was the easiest to miss.
WIRES = [
    ("openai-completions", "top_p"),
    ("openai-responses", "top_p"),
    ("anthropic", "top_p"),
    ("google", "topP"),
]


def _bodies(request: ChatRequest) -> dict[str, dict[str, Any]]:
    """Every wire's request body for one request, keyed by wire name."""
    from local_operator.providers.clients import GoogleClient

    openai = OpenAICompatClient("https://x")
    return {
        "openai-completions": openai._build_body(request),
        "openai-responses": openai._build_responses_body(request),
        "anthropic": AnthropicClient()._build_body(request),
        "google": GoogleClient()._build_body(request)["generationConfig"],
    }


@pytest.mark.parametrize("wire,top_p_key", WIRES)
def test_sampling_params_omitted_when_model_rejects_them(wire: str, top_p_key: str) -> None:
    """``claude-opus-5`` answers HTTP 400 "``temperature`` is deprecated for
    this model." — and the same for ``top_p`` once temperature is gone, so both
    have to go. The keys must be ABSENT, not null: a provider that rejects the
    key rejects it with a null value just as hard."""
    spec = ModelSpec(provider="anthropic", model_id="claude-opus-5", supports_sampling_params=False)
    body = _bodies(ChatRequest(model=spec, messages=[Message.user("hi")]))[wire]
    assert "temperature" not in body
    assert top_p_key not in body
    serialised = json.dumps(body)
    assert '"temperature"' not in serialised and f'"{top_p_key}"' not in serialised


@pytest.mark.parametrize(
    "provider,model_id",
    [
        # Google: documented looping below 1.0, and "remove this parameter".
        ("google", "gemini-3.8-flash"),
        ("google", "gemini-3-flash"),
        # The aggregator routes to the SAME weights — what a provider-keyed
        # rule would have missed.
        ("openrouter", "google/gemini-3.8-flash"),
        ("radient", "google/gemini-3-pro"),
        # Anthropic 4.7+: a documented HTTP 400 on any value but 1.0. The app
        # sent 0.2, so this row was a live outage.
        ("anthropic", "claude-opus-4-7"),
        # OpenAI GPT-6: "Remove `temperature`, `top_p`, and `top_logprobs`."
        ("openai", "gpt-6-astra"),
        # Accepted-but-inert, pinned, per-series, or undocumented defaults.
        ("deepseek", "deepseek-v4-pro"),
        ("zai", "glm-5.3"),
        ("mistral", "mistral-large-latest"),
        ("xai", "grok-4"),
        # Never overrule a local publisher's Modelfile.
        ("ollama", "qwen3:32b"),
        # The fallback: an uncharacterised model gets silence, not 0.2.
        ("openrouter", "some-vendor/model-nobody-has-characterised"),
    ],
)
@pytest.mark.parametrize("wire,top_p_key", WIRES)
def test_families_that_omit_sampling_send_neither_key(
    wire: str, top_p_key: str, provider: str, model_id: str
) -> None:
    """The keys must be ABSENT from the real body, not null: a provider that
    ignores or rejects a value is not helped by receiving an explicit one, and
    omission is what lets the vendor's own default apply."""
    from local_operator.model.configure import build_model_spec

    spec = build_model_spec(provider, model_id)
    body = _bodies(ChatRequest(model=spec, messages=[Message.user("hi")]))[wire]
    assert "temperature" not in body
    assert top_p_key not in body
    serialised = json.dumps(body)
    assert '"temperature"' not in serialised and f'"{top_p_key}"' not in serialised


@pytest.mark.parametrize(
    "provider,model_id,temperature,top_p",
    [
        # Google's own getModel reports these as the 2.x defaults.
        ("google", "gemini-2.5-pro", 1.0, 0.95),
        # Qwen's per-model table: the pair DIVERGES, which is why the knobs are
        # resolved independently rather than as an all-or-nothing pair.
        ("alibaba", "qwen3-coder-plus", 0.7, 0.8),
    ],
)
@pytest.mark.parametrize("wire,top_p_key", WIRES)
def test_families_that_seed_send_the_vendors_documented_values(
    wire: str, top_p_key: str, provider: str, model_id: str, temperature: float, top_p: float
) -> None:
    """Where a vendor documents a value silence would not reproduce, the pair is
    still sent — at the vendor's number, never the app's invented 0.2/0.9."""
    from local_operator.model.configure import build_model_spec

    spec = build_model_spec(provider, model_id)
    body = _bodies(ChatRequest(model=spec, messages=[Message.user("hi")]))[wire]
    assert body["temperature"] == temperature
    assert body[top_p_key] == top_p


@pytest.mark.parametrize("wire,top_p_key", WIRES)
def test_an_explicit_request_value_still_reaches_the_wire(wire: str, top_p_key: str) -> None:
    """The escape hatch, asserted at the WIRE rather than on the spec: a user
    who deliberately asks for determinism must still get it on a family whose
    default policy is to stay silent."""
    from local_operator.model.configure import build_model_spec

    spec = build_model_spec("google", "gemini-3.8-flash")
    request = ChatRequest(model=spec, messages=[Message.user("hi")], temperature=0.0, top_p=0.5)
    body = _bodies(request)[wire]
    # 0.0 in particular: a falsy value that an `or`-style default would eat.
    assert body["temperature"] == 0.0
    assert body[top_p_key] == 0.5


@pytest.mark.parametrize("wire,top_p_key", WIRES)
def test_sampling_params_still_sent_when_model_accepts_them(wire: str, top_p_key: str) -> None:
    """The regression guard for the fix itself: sampling is a real feature, and
    dropping it everywhere would be worse than the 400 it avoids."""
    spec = ModelSpec(provider="anthropic", model_id="claude-sonnet-4-5", temperature=0.7, top_p=0.4)
    body = _bodies(ChatRequest(model=spec, messages=[Message.user("hi")]))[wire]
    assert body["temperature"] == 0.7
    assert body[top_p_key] == 0.4


@pytest.mark.parametrize("wire,top_p_key", WIRES)
def test_explicit_request_sampling_loses_to_the_capability(wire: str, top_p_key: str) -> None:
    """A per-request override cannot resurrect a parameter the model rejects —
    honouring it would only move the 400 from the spec default to the caller."""
    spec = ModelSpec(provider="anthropic", model_id="claude-opus-5", supports_sampling_params=False)
    request = ChatRequest(model=spec, messages=[Message.user("hi")], temperature=0.9, top_p=0.1)
    body = _bodies(request)[wire]
    assert "temperature" not in body
    assert top_p_key not in body


@pytest.mark.parametrize("wire,top_p_key", WIRES)
def test_request_sampling_overrides_reach_the_wire_when_supported(wire: str, top_p_key: str):
    """...and the override path still works for a model that accepts them."""
    spec = ModelSpec(provider="openai", model_id="gpt-4o")
    request = ChatRequest(model=spec, messages=[Message.user("hi")], temperature=0.05, top_p=0.15)
    body = _bodies(request)[wire]
    assert body["temperature"] == 0.05
    assert body[top_p_key] == 0.15


def test_anthropic_omits_sampling_when_adaptive_thinking_is_on() -> None:
    """Thinking and the sampling pair are mutually exclusive on Anthropic's wire.

    ``claude-opus-4-8`` accepts ``temperature`` on its own — it is NOT in
    ``_NO_SAMPLING_PARAMS`` — but it carries an effort ladder, and the ladder is
    what switches ``thinking: {"type": "adaptive"}`` on. Anthropic answers that
    combination with HTTP 400 ``` `temperature` may only be set to 1 when
    thinking is enabled or in adaptive mode ``` (observed live 2026-08-21),
    which killed every turn on the 4.5–4.9 generation. Generation 5+ never hit
    it only because the sampling rule already dropped the pair.

    The guard is keyed on the SAME gate that writes ``thinking`` — not on a
    second model-name list — so any future model that gains an effort ladder is
    automatically safe whichever way the gate resolves.
    """
    spec = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-4-8",
        reasoning=True,
        reasoning_effort="high",
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        temperature=0.2,
        top_p=0.9,
    )
    body = AnthropicClient()._build_body(ChatRequest(model=spec, messages=[Message.user("hi")]))
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}
    # ABSENT, not null: the 400 is about the key appearing at all.
    assert "temperature" not in body
    assert "top_p" not in body

    # And the flip side: clearing the effort level turns thinking off, which
    # makes the sampling pair legal again — it must come back, because losing
    # a real setting silently would be the worse bug.
    plain = spec.model_copy(update={"reasoning_effort": None})
    body = AnthropicClient()._build_body(ChatRequest(model=plain, messages=[Message.user("hi")]))
    assert "thinking" not in body
    assert body["temperature"] == 0.2
    assert body["top_p"] == 0.9


def test_anthropic_oauth_prepends_the_claude_code_identity() -> None:
    """A subscription credential MUST carry the Claude Code identity block first.

    Anthropic gates OAuth credentials to Claude Code and refuses anything else with
    an opaque `HTTP 429 Error` — not a 401 — so the failure reads as rate limiting
    and sends the operator to look at their quota. Measured against the live
    endpoint with a valid subscription token and `claude-opus-5`: no system block
    and an ordinary system block both 429, this block first returns 200.
    """
    request = ChatRequest(
        model=_spec("anthropic", "claude-opus-5"),
        messages=[Message.user("hi")],
        system_blocks=["instructions", "tools", "env"],
    )
    access = OAuthAccess(access_token="oauth-token-1", credential_id=1, org_id=None, kind="oauth")
    client = AnthropicClient()

    oauth_body = client._build_body(request, oauth=client._is_oauth(access))
    texts = [block["text"] for block in oauth_body["system"]]
    assert texts[0] == AnthropicClient.CLAUDE_CODE_IDENTITY
    # The app's own blocks survive, in order, after it.
    assert texts[1:] == ["instructions", "tools", "env"]


def test_anthropic_api_key_does_not_get_the_claude_code_identity() -> None:
    """An API-key caller is not gated, and an identity line changes how the model
    answers — so a paying key user must not silently be told they are a CLI."""
    request = ChatRequest(
        model=_spec("anthropic", "claude-opus-5"),
        messages=[Message.user("hi")],
        system_blocks=["instructions", "tools", "env"],
    )
    client = AnthropicClient()

    assert client._is_oauth(None) is False
    key_body = client._build_body(request, oauth=client._is_oauth(None))
    texts = [block["text"] for block in key_body["system"]]
    assert AnthropicClient.CLAUDE_CODE_IDENTITY not in texts
    assert texts == ["instructions", "tools", "env"]


def test_anthropic_oauth_identity_keeps_the_cached_prefix_byte_stable() -> None:
    """The identity block is a constant, so two turns must render an identical
    system prefix — otherwise every turn would re-write the prompt cache instead
    of reading it (measured live: 3,911 cache-read vs 130 cache-write tokens)."""
    access = OAuthAccess(access_token="oauth-token-1", credential_id=1, org_id=None, kind="oauth")
    client = AnthropicClient()

    def system_for(user_text: str) -> list[dict[str, object]]:
        request = ChatRequest(
            model=_spec("anthropic", "claude-opus-5"),
            messages=[Message.user(user_text)],
            system_blocks=["instructions", "tools", "env"],
        )
        return client._build_body(request, oauth=client._is_oauth(access))["system"]

    first, second = system_for("turn one"), system_for("turn two different length")
    assert first == second, "the system prefix must not vary with the conversation"


# ---------------------------------------------------------------------------
# Reasoning effort — one setting, one key per family
# ---------------------------------------------------------------------------
#
# Specs come from `build_model_spec` rather than the bare `_spec` helper above,
# on purpose: the point of these is that a level chosen in the UI survives the
# whole path — derivation, spec, request, body — and a hand-built spec would
# test the last hop only. An effort the user selects that never reaches the
# provider is worse than no control at all, because the band then asserts a
# depth of thought that is not in force.

from local_operator.model.configure import build_model_spec  # noqa: E402


def _effort_spec(provider: str, model_id: str, level: str | None) -> ModelSpec:
    return build_model_spec(provider, model_id).model_copy(update={"reasoning_effort": level})


def test_anthropic_sends_effort_as_output_config() -> None:
    """Anthropic's own key. `output_config.effort` covers ALL response tokens —
    text, tool calls and thinking — where a `thinking` budget bounds only the
    thinking block and needs it enabled first."""
    request = ChatRequest(
        model=_effort_spec("anthropic", "claude-opus-5", "xhigh"),
        messages=[Message.user("hi")],
    )
    body = AnthropicClient()._build_body(request)
    assert body["output_config"] == {"effort": "xhigh"}


def test_anthropic_sends_the_suggested_models_documented_default() -> None:
    """Review round 1, #1: this PR makes Opus 5.5 the model a first-run Anthropic
    user lands on, and `output_config.effort` IS sent, so seeding it a rung above
    the model's own documented default is a real change to every turn."""
    request = ChatRequest(
        model=build_model_spec("anthropic", "claude-opus-5-5"), messages=[Message.user("hi")]
    )
    assert AnthropicClient()._build_body(request)["output_config"] == {"effort": "medium"}


def test_anthropic_boots_carrying_its_documented_default() -> None:
    """No `/effort` typed: the level on the wire is the one the band shows from
    the first frame, which is only truthful because Anthropic documents `high`
    as identical to omitting the parameter."""
    request = ChatRequest(
        model=build_model_spec("anthropic", "claude-opus-5"), messages=[Message.user("hi")]
    )
    assert AnthropicClient()._build_body(request)["output_config"] == {"effort": "high"}


def test_openai_chat_completions_sends_effort_flat() -> None:
    request = ChatRequest(
        model=_effort_spec("openai", "gpt-5.4", "medium"), messages=[Message.user("hi")]
    )
    body = OpenAICompatClient("https://api.openai.com/v1")._build_body(request)
    assert body["reasoning_effort"] == "medium"


def test_openai_responses_nests_the_same_value() -> None:
    """The ChatGPT-OAuth route speaks Responses, where the same level lives
    under `reasoning.effort`. Same setting, two spellings — which is exactly
    why the spec carries the level and not the key."""
    request = ChatRequest(
        model=_effort_spec("openai", "gpt-5.4", "xhigh"), messages=[Message.user("hi")]
    )
    body = OpenAICompatClient("https://api.openai.com/v1")._build_responses_body(request)
    assert body["reasoning"] == {"effort": "xhigh"}


@pytest.mark.parametrize(
    ("provider", "model_id", "level"),
    [
        # `none` is a real rung only on grok-4.3 (it disables reasoning there),
        # and it must reach the body verbatim rather than being suppressed.
        ("xai-oauth", "grok-4.3", "none"),
        ("xai", "grok-4.3", "low"),
        ("xai-oauth", "grok-4.7", "xhigh"),
        ("xai-oauth", "grok-4.5", "high"),
        # Beta grok-5's top rung is `max`, passed through unchanged.
        ("xai", "grok-5-beta", "max"),
    ],
)
def test_xai_grok_effort_reaches_the_chat_body(
    provider: str, model_id: str, level: str
) -> None:
    from local_operator.model.registry import ModelInfo

    spec = build_model_spec(
        provider, model_id, ModelInfo(id=model_id, name=model_id, description="")
    ).model_copy(update={"reasoning_effort": level})
    body = OpenAICompatClient("https://api.x.ai/v1")._build_body(
        ChatRequest(model=spec, messages=[Message.user("hi")])
    )
    assert body["reasoning_effort"] == level


def test_xai_grok_boots_sending_its_documented_default() -> None:
    """No `/effort` typed: the seeded rung the preview shows is the one the
    first turn puts on the wire (grok-4.7 documents `high` as its default)."""
    from local_operator.model.registry import ModelInfo

    spec = build_model_spec(
        "xai-oauth",
        "grok-4.7",
        ModelInfo(id="grok-4.7", name="Grok 4.7", description=""),
    )
    body = OpenAICompatClient("https://api.x.ai/v1")._build_body(
        ChatRequest(model=spec, messages=[Message.user("hi")])
    )
    assert body["reasoning_effort"] == "high"


@pytest.mark.parametrize("model_id", ["gpt-4.1", "gpt-4o"])
def test_a_model_without_a_ladder_gets_no_key_at_all(model_id: str) -> None:
    """Omitted, never sent empty or null: a provider that rejects the key
    rejects it just as hard with a null value — the same rule
    `supports_sampling_params` follows for temperature."""
    spec = _effort_spec("openai", model_id, "high")  # a level nothing could honour
    request = ChatRequest(model=spec, messages=[Message.user("hi")])
    client = OpenAICompatClient("https://api.openai.com/v1")
    assert "reasoning_effort" not in client._build_body(request)
    assert "reasoning" not in client._build_responses_body(request)


def test_a_level_outside_the_models_ladder_is_dropped_rather_than_sent() -> None:
    """The spec is mutable at runtime — `/effort`, `shift+tab` and failover all
    write it — so the body builder re-checks rather than trusting. Dropping
    costs one turn's depth; sending costs the turn."""
    spec = build_model_spec("anthropic", "claude-opus-4-5-20251101").model_copy(
        update={"reasoning_effort": "xhigh"}  # only 4.7+ accepts xhigh
    )
    request = ChatRequest(model=spec, messages=[Message.user("hi")])
    assert "output_config" not in AnthropicClient()._build_body(request)


def test_google_sends_no_effort_key() -> None:
    """Deliberate: this client speaks `generateContent`, whose thinking control
    on the shipped models is a token budget rather than the named tiers the
    Interactions API exposes. No Gemini model is given a ladder for that reason,
    so nothing here can put an unmappable level on the wire."""
    spec = build_model_spec("google", "gemini-2.5-pro").model_copy(
        update={"reasoning_effort": "high"}
    )
    request = ChatRequest(model=spec, messages=[Message.user("hi")])
    body = GoogleClient()._build_body(request)
    # Scanned inside `generationConfig`, where this client writes every
    # generation setting: a top-level scan cannot fail, because no plausible
    # edit would put the key there.
    assert "thinkingConfig" not in body["generationConfig"]
    assert not any("effort" in key.lower() for key in body["generationConfig"])


def _google_sse_parallel_calls() -> bytes:
    """One Gemini response carrying TWO same-name functionCalls — the exact
    shape that used to mint identical ids (``fc_read`` twice)."""
    return _sse(
        [
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"functionCall": {"name": "read", "args": {"path": "a.py"}}},
                                {"functionCall": {"name": "read", "args": {"path": "b.py"}}},
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            }
        ]
    )


async def test_google_parallel_same_tool_calls_get_unique_ids() -> None:
    """Two same-tool functionCalls in one Gemini response must survive as two
    tool calls. The loop dedups tool calls by id (first-wins), so ids minted
    from the tool name alone silently dropped every call after the first —
    the model believed two reads ran when only one did. The per-response
    index is minted alongside the id because it is the stream slot the loop
    assembles argument deltas into; two calls sharing slot 0 would overwrite
    each other even with distinct ids."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_google_sse_parallel_calls(),
            headers={"content-type": "text/event-stream"},
        )

    client = GoogleClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    events = await _collect(
        client.stream(
            ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
            "g-key",
        )
    )
    calls = [e for e in events if isinstance(e, StreamToolCallDelta)]
    assert len(calls) == 2
    assert calls[0].id != calls[1].id
    assert {calls[0].index, calls[1].index} == {0, 1}
    assert all(call.name == "read" for call in calls)


async def test_responses_failed_and_top_level_error_raise_provider_errors() -> None:
    for payload in (
        {
            "type": "response.failed",
            "response": {"error": {"code": "rate_limit_exceeded", "message": "quota gone"}},
        },
        {
            "type": "error",
            "error": {"code": "invalid_api_key", "message": "bad key"},
        },
    ):

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, content=_sse([payload]), headers={"content-type": "text/event-stream"}
            )

        client = OpenAICompatClient(
            "https://api.openai.com/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            openai_api="responses",
        )
        with pytest.raises(ProviderError) as error:
            await _collect(
                client.stream(
                    ChatRequest(
                        model=_spec("openai", "gpt-5.4").model_copy(
                            update={"supports_responses_api": True}
                        ),
                        messages=[Message.user("hi")],
                    ),
                    "sk-test",
                )
            )
        assert error.value.message


async def test_responses_ends_commentary_or_pauses_on_opaque_reasoning_only_once() -> None:
    def text(item_id: str) -> dict[str, Any]:
        return {"type": "response.output_text.delta", "item_id": item_id, "delta": item_id}

    def done(item_id: str, phase: str | None) -> dict[str, Any]:
        return {
            "type": "response.output_item.done",
            "item": {"type": "message", "role": "assistant", "phase": phase, "id": item_id},
        }

    thinking = {"type": "response.output_item.added", "item": {"type": "reasoning"}}
    hidden = {"type": "response.reasoning_summary_text.delta", "delta": "not for display"}
    body = _sse(
        [
            thinking,
            text("ack"),
            done("ack", "commentary"),
            done("ack", "commentary"),
            # This burst follows commentary with no reasoning opener between:
            # the boundary must already have been sent on the commentary close.
            text("next"),
            thinking,
            hidden,
            text("more"),
            hidden,
            text("answer"),
            done("ack", "commentary"),  # late close for an older item
            done("answer", None),
            done("answer", "final_answer"),
            {"type": "response.completed", "response": {"id": "resp_1"}},
        ]
    )

    def server(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
        client = OpenAICompatClient(
            "https://api.openai.com/v1", http_client=http, openai_api="responses"
        )
        model = ModelSpec(provider="openai", model_id="gpt-5.4", supports_responses_api=True)
        events = await _collect(
            client.stream(ChatRequest(model=model, messages=[Message.user("go")]), "test")
        )
    assert [
        e.delta if isinstance(e, StreamTextDelta) else e.type
        for e in events
        if isinstance(e, (StreamTextDelta, StreamProseEndEvent, StreamReasoningDelta))
    ] == ["ack", "prose_end", "next", "prose_end", "more", "prose_end", "answer"]
    assert "not for display" not in str(events)
    assert events[-1].stop_reason == "stop"


async def test_responses_incomplete_max_output_maps_to_length() -> None:
    payloads = [
        {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "id": "fc1", "call_id": "c1", "name": "read"},
        },
        {
            "type": "response.incomplete",
            "response": {
                "id": "r1",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=_sse(payloads), headers={"content-type": "text/event-stream"}
        )

    client = OpenAICompatClient(
        "https://api.openai.com/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        openai_api="responses",
    )
    events = await _collect(
        client.stream(
            ChatRequest(
                model=_spec("openai", "gpt-5.4").model_copy(
                    update={"supports_responses_api": True}
                ),
                messages=[Message.user("hi")],
            ),
            "sk-test",
        )
    )
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    assert end.stop_reason == "length"  # loop will never execute the partial call


async def test_responses_stream_without_terminal_is_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse([{"type": "response.output_text.delta", "delta": "partial"}]),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        "https://api.openai.com/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        openai_api="responses",
    )
    with pytest.raises(ProviderError, match="without a terminal event"):
        await _collect(
            client.stream(
                ChatRequest(
                    model=_spec("openai", "gpt-5.4").model_copy(
                        update={"supports_responses_api": True}
                    ),
                    messages=[Message.user("hi")],
                ),
                "sk-test",
            )
        )


def test_responses_tool_image_output_stays_native_image_content() -> None:
    from local_operator.providers.clients import _messages_to_openai_responses

    message = Message(
        role="tool",
        tool_call_id="c1",
        tool_name="read",
        content=[
            TextContent(text="screenshot"),
            ImageContent(data="aGVsbG8=", mime_type="image/png"),
        ],
    )
    output = _messages_to_openai_responses([message])[0]["output"]
    assert output == [
        {"type": "input_text", "text": "screenshot"},
        {"type": "input_image", "image_url": "data:image/png;base64,aGVsbG8="},
    ]


def _truncated_call() -> ToolCall:
    """A tool call as the loop stores it when a turn dies mid-stream.

    The argument deltas are concatenated verbatim, so an aborted call leaves a
    JSON fragment in ``raw_arguments`` and an empty ``arguments`` (the loop
    could not parse it either). Copied from a real session transcript.
    """
    return ToolCall(id="t1", name="write", arguments={}, raw_arguments='{"path": "/tmp/x.py"')


def _assistant_with(calls: list[ToolCall]) -> Message:
    return Message(role="assistant", content=[TextContent(text="ok")], tool_calls=calls)


def test_anthropic_body_survives_truncated_tool_arguments() -> None:
    """A mid-stream abort must not brick every later turn in the session.

    The fragment is written to the transcript and replayed on EVERY subsequent
    request, so parsing it unguarded raised JSONDecodeError out of body
    construction. Failover could only read that as a transient provider fault,
    retried, and rebuilt the identical body — the session became unusable and
    blamed the provider for its own corrupt row.
    """
    request = ChatRequest(
        model=_spec(provider="anthropic"),
        messages=[
            Message.user("hi"),
            _assistant_with([_truncated_call()]),
            Message(
                role="tool",
                tool_call_id="t1",
                tool_name="write",
                content=[TextContent(text="aborted")],
                is_error=True,
            ),
        ],
    )
    body = AnthropicClient()._build_body(request)
    tool_use = [b for b in body["messages"][1]["content"] if b.get("type") == "tool_use"]
    assert tool_use[0]["input"] == {}


def test_openai_replays_valid_json_for_truncated_tool_arguments() -> None:
    """The OpenAI shapes send the argument STRING, so a fragment goes on the
    wire as invalid JSON and the provider rejects the request — the same dead
    session by a longer route."""
    from local_operator.providers.clients import _messages_to_openai_responses

    message = _assistant_with([_truncated_call()])
    arguments = _message_to_openai(message)["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {}

    calls = [
        i for i in _messages_to_openai_responses([message]) if i.get("type") == "function_call"
    ]
    assert json.loads(calls[0]["arguments"]) == {}


def test_wire_clients_replay_well_formed_raw_arguments_verbatim() -> None:
    """Byte fidelity is the reason raw_arguments exists: a model reading back
    its own call must see its own bytes, non-canonical spacing included. Only
    unparseable strings are salvaged."""
    from local_operator.providers.clients import _messages_to_openai_responses

    raw = '{"command":  "ls"}'
    call = ToolCall(id="t2", name="bash", arguments={"command": "ls"}, raw_arguments=raw)
    message = _assistant_with([call])

    assert _message_to_openai(message)["tool_calls"][0]["function"]["arguments"] == raw
    calls = [
        i for i in _messages_to_openai_responses([message]) if i.get("type") == "function_call"
    ]
    assert calls[0]["arguments"] == raw

    request = ChatRequest(model=_spec(provider="anthropic"), messages=[message])
    body = AnthropicClient()._build_body(request)
    tool_use = [b for b in body["messages"][0]["content"] if b.get("type") == "tool_use"]
    assert tool_use[0]["input"] == {"command": "ls"}


def test_empty_raw_arguments_never_reach_the_wire_as_an_empty_body() -> None:
    """An empty string is not valid JSON and must not be replayed as one.

    Guards the salvage against the failure it exists to prevent: a check
    written as ``json.loads(raw or "{}")`` validates the placeholder and then
    returns ``raw``, so an empty string passes and goes out as an empty body.
    The assembler normalizes empty to None today, but the field is typed
    ``str | None`` and transcripts are external input.
    """
    from local_operator.providers.clients import _messages_to_openai_responses

    call = ToolCall(id="t5", name="bash", arguments={"command": "ls"}, raw_arguments="")
    message = _assistant_with([call])

    arguments = _message_to_openai(message)["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"command": "ls"}

    calls = [
        i for i in _messages_to_openai_responses([message]) if i.get("type") == "function_call"
    ]
    assert json.loads(calls[0]["arguments"]) == {"command": "ls"}

    request = ChatRequest(model=_spec(provider="anthropic"), messages=[message])
    body = AnthropicClient()._build_body(request)
    tool_use = [b for b in body["messages"][0]["content"] if b.get("type") == "tool_use"]
    assert tool_use[0]["input"] == {"command": "ls"}


def test_non_object_raw_arguments_fall_back_to_parsed_arguments() -> None:
    """A bare string or list parses cleanly but is not a legal argument object;
    it is as unusable on the wire as a fragment."""
    call = ToolCall(id="t4", name="x", arguments={"a": 1}, raw_arguments='"hello"')
    arguments = _message_to_openai(_assistant_with([call]))["tool_calls"][0]["function"][
        "arguments"
    ]
    assert json.loads(arguments) == {"a": 1}


# ---------------------------------------------------------------------------
# Nameless tool calls: dropped at the render boundary (incident 2026-09-29)
# ---------------------------------------------------------------------------


def _nameless_pair() -> list[Message]:
    """A history with one nameless call AND the result answering it.

    The shape the live incident left in the transcript: a call whose name
    fragment never arrived, refused under its minted id, plus the tool message
    that refusal was stored as. Replaying it on an OpenAI-family wire made the
    provider refuse the WHOLE request (``tool_calls[0].function.name must be a
    non-empty string``) — non-retryable, and it ended a 44-step run as
    ``stop_reason: error`` with no finish.
    """
    call = ToolCall(id="nk1", name="", arguments={}, raw_arguments="{}")
    return [
        Message(
            role="assistant",
            content=[TextContent(text="trying again")],
            tool_calls=[call],
        ),
        Message(
            role="tool",
            tool_call_id="nk1",
            content=[TextContent(text="Tool not found:")],
        ),
        Message(role="user", content=[TextContent(text="carry on")]),
    ]


def test_wire_builders_drop_a_nameless_call_and_its_result() -> None:
    """Every wire refuses an empty tool name, so the pair must leave the
    request TOGETHER — the call cannot be rendered, and a result whose call is
    gone is an orphan strict providers reject right after it."""
    from local_operator.providers.clients import (
        _messages_to_openai_responses,
        _without_unrenderable_tool_calls,
    )

    messages = _nameless_pair()

    # The repair pass itself: call and result both gone, everything else kept.
    repaired = _without_unrenderable_tool_calls(messages)
    assert [m.role for m in repaired] == ["assistant", "user"]
    assert repaired[0].tool_calls == []
    assert "carry on" in repaired[1].text

    # OpenAI chat-completions body.
    body = OpenAICompatClient(base_url="https://api.openai.com/v1")._build_body(
        ChatRequest(model=_spec(), messages=messages)
    )
    assert all(not entry.get("tool_calls") for entry in body["messages"])
    assert all(entry.get("role") != "tool" for entry in body["messages"])
    assert any(entry.get("content") == "carry on" for entry in body["messages"])

    # Responses body.
    items = _messages_to_openai_responses(messages)
    assert all(item.get("type") not in ("function_call", "function_call_output") for item in items)
    assert any(
        entry.get("role") == "user"
        and any(part.get("text") == "carry on" for part in entry.get("content") or [])
        for entry in items
    )

    # Anthropic body.
    request = ChatRequest(
        model=_spec(provider="anthropic", model_id="claude-sonnet-4"), messages=messages
    )
    body = AnthropicClient()._build_body(request)
    blocks = [
        block
        for entry in body["messages"]
        for block in (entry.get("content") or [])
        if isinstance(block, dict)
    ]
    assert all(block.get("type") not in ("tool_use", "tool_result") for block in blocks)
    assert any(block.get("text") == "carry on" for block in blocks)

    # Google body.
    gbody = GoogleClient()._build_body(
        ChatRequest(model=_spec(provider="google", model_id="gemini-2.5-pro"), messages=messages)
    )
    parts = [part for content in gbody["contents"] for part in (content.get("parts") or [])]
    assert all("functionCall" not in part and "functionResponse" not in part for part in parts)
    assert any(part.get("text") == "carry on" for part in parts)


def test_a_nameless_call_is_reported_once_not_once_per_request(caplog) -> None:
    """Observability contract: the repair runs on EVERY request build, so the
    line must count DISTINCT repairs. The sibling family (unparseable raw
    arguments) let one run produce 221 lines for 8 calls — a reader counting
    lines counted incidents that were not distinct."""
    from local_operator.providers import clients as clients_mod

    clients_mod._log_once.cache_clear()
    messages = _nameless_pair()
    with caplog.at_level("WARNING", logger="local_operator.providers.clients"):
        for _ in range(3):
            clients_mod._without_unrenderable_tool_calls(messages)
    lines = [
        record.getMessage() for record in caplog.records if "has no name" in record.getMessage()
    ]
    assert len(lines) == 1, lines
    assert "nk1" in lines[0], "the line must carry the call's identity"


def test_unparseable_replay_arguments_warn_once_per_call_with_identity(caplog) -> None:
    """The salvage path's warning must name the call and fire once, not on
    every later request that replays the same permanent fragment."""
    from local_operator.providers import clients as clients_mod

    clients_mod._log_once.cache_clear()
    message = _assistant_with([_truncated_call()])
    with caplog.at_level("WARNING", logger="local_operator.providers.clients"):
        for _ in range(3):
            _message_to_openai(message)
    lines = [
        record.getMessage()
        for record in caplog.records
        if "unparseable raw arguments" in record.getMessage()
    ]
    assert len(lines) == 1, lines
    assert "t1" in lines[0] and "write" in lines[0], lines[0]
    assert '{"path": "/tmp/x.py"' in lines[0], "the fragment leads the line"


# ---------------------------------------------------------------------------
# Refusal surfacing: the provider said no, and the user must see its words
# ---------------------------------------------------------------------------


class TestRefusalsAreSurfacedNotSwallowed:
    """A provider refusal used to end the turn as a clean ``stop``: nothing on
    screen, no explanation, indistinguishable from a no-op. Every wire's
    refusal marker must map to ``stop_reason="refusal"`` with the provider's
    own message (or a line naming the marker, when the wire sends no prose)
    in ``StreamEndEvent.error`` — that message is what lets the user decide
    between rephrasing and switching models.
    """

    @staticmethod
    def _end(events: list[Any]) -> StreamEndEvent:
        end = events[-1]
        assert isinstance(end, StreamEndEvent)
        return end

    async def test_chat_completions_content_filter_is_a_refusal(self) -> None:
        """``finish_reason=content_filter`` (Azure/OpenRouter-style filters)."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse([{"choices": [{"delta": {}, "finish_reason": "content_filter"}]}]),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.test.example/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        events = await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "content_filter" in end.error

    async def test_chat_completions_refusal_delta_carries_the_providers_words(self) -> None:
        """OpenAI streams refusal prose in ``delta.refusal`` with
        ``finish_reason=stop`` — the prose slot, not the finish reason, is the
        signal, and its text must reach the frame verbatim."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {"choices": [{"delta": {"refusal": "I can't help "}}]},
                        {
                            "choices": [
                                {"delta": {"refusal": "with that."}, "finish_reason": "stop"}
                            ]
                        },
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.test.example/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        events = await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
        # Refusal prose is not an answer: it must not have streamed as text.
        assert not [e for e in events if isinstance(e, StreamTextDelta)]
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "I can't help with that." in end.error

    async def test_responses_content_filter_is_a_refusal_not_a_provider_error(self) -> None:
        """``response.incomplete`` with ``reason=content_filter`` used to raise
        ProviderError, sending a content decline into transport-retry
        machinery. It is a refusal: terminal, visible, not retried."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {
                            "type": "response.incomplete",
                            "response": {
                                "id": "resp_1",
                                "incomplete_details": {"reason": "content_filter"},
                                "usage": {"input_tokens": 5, "output_tokens": 0},
                            },
                        }
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.openai.com/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            openai_api="responses",
        )
        events = await _collect(
            client.stream(
                ChatRequest(
                    model=_spec("openai", "gpt-5.4").model_copy(
                        update={"supports_responses_api": True}
                    ),
                    messages=[Message.user("hi")],
                ),
                "sk-test",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "content_filter" in end.error

    async def test_responses_refusal_item_beats_the_completed_terminal(self) -> None:
        """A ``response.completed`` whose only output was a refusal item says
        "completed" on the wire and "no" in the content; the content wins."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {"type": "response.refusal.delta", "delta": "I won't do that."},
                        {
                            "type": "response.completed",
                            "response": {
                                "id": "resp_2",
                                "usage": {"input_tokens": 5, "output_tokens": 3},
                            },
                        },
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.openai.com/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            openai_api="responses",
        )
        events = await _collect(
            client.stream(
                ChatRequest(
                    model=_spec("openai", "gpt-5.4").model_copy(
                        update={"supports_responses_api": True}
                    ),
                    messages=[Message.user("hi")],
                ),
                "sk-test",
            )
        )
        assert not [e for e in events if isinstance(e, StreamTextDelta)]
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "I won't do that." in end.error

    async def test_anthropic_refusal_stop_reason_is_mapped_and_named(self) -> None:
        """Anthropic's documented ``stop_reason: refusal`` passed through the
        terminal map unmapped, and downstream read the unknown value as a
        clean stop."""

        def handler(request: httpx.Request) -> httpx.Response:
            body = _sse(
                [
                    {
                        "type": "message_start",
                        "message": {"usage": {"input_tokens": 7}},
                    },
                    {"type": "message_delta", "delta": {"stop_reason": "refusal"}, "usage": {}},
                ]
            )
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

        client = AnthropicClient(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("anthropic", "claude-x"), messages=[Message.user("hi")]),
                "sk-ant",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "stop_reason=refusal" in end.error

    @pytest.mark.parametrize("reason", ["SAFETY", "RECITATION", "PROHIBITED_CONTENT", "OTHER"])
    async def test_google_safety_finishes_are_refusals(self, reason: str) -> None:
        """Every non-STOP/MAX_TOKENS/TOOL_USE Gemini finishReason is a refusal,
        and the visible line names WHICH classifier fired."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse([{"candidates": [{"finishReason": reason}]}]),
                headers={"content-type": "text/event-stream"},
            )

        client = GoogleClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
                "g-key",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and reason in end.error

    async def test_google_blocked_prompt_is_a_refusal(self) -> None:
        """A blocked prompt yields NO candidates, only promptFeedback — the
        exact shape that used to end as the silent ``stop`` default."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse([{"promptFeedback": {"blockReason": "SAFETY"}}]),
                headers={"content-type": "text/event-stream"},
            )

        client = GoogleClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
                "g-key",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "blockReason=SAFETY" in end.error

    async def test_google_normal_finishes_are_untouched(self) -> None:
        """The refusal mapping must not reclassify the three normal finishes."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {
                            "candidates": [
                                {"content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}
                            ]
                        }
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = GoogleClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
                "g-key",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "stop"
        assert end.error is None

    @pytest.mark.parametrize("narration", [None, "Checking the config first."])
    async def test_google_function_call_stop_finish_normalizes_to_tool_use(
        self, narration: str | None
    ) -> None:
        """Gemini sends ``finishReason="STOP"`` even on ``functionCall`` turns;
        normalize to ``toolUse`` while keeping any preceding narration text."""
        chunks: list[dict[str, Any]] = []
        if narration is not None:
            chunks.append({"candidates": [{"content": {"parts": [{"text": narration}]}}]})
        chunks.append(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"functionCall": {"name": "read", "args": {"path": "a.py"}}}]
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(chunks),
                headers={"content-type": "text/event-stream"},
            )

        client = GoogleClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
                "g-key",
            )
        )
        text = "".join(e.delta for e in events if isinstance(e, StreamTextDelta))
        tool_deltas = [e for e in events if isinstance(e, StreamToolCallDelta)]
        end = self._end(events)
        assert text == (narration or "")
        assert len(tool_deltas) == 1
        assert tool_deltas[0].name == "read"
        assert end.stop_reason == "toolUse"
        assert end.error is None

    @pytest.mark.parametrize(
        ("finish_reason", "expected_stop", "expect_error"),
        [
            ("MAX_TOKENS", "length", False),
            ("SAFETY", "refusal", True),
            ("MALFORMED_FUNCTION_CALL", "error", True),
        ],
    )
    async def test_google_non_stop_finish_with_function_call_is_preserved(
        self, finish_reason: str, expected_stop: str, expect_error: bool
    ) -> None:
        """Normalization only rewrites ``stop`` -> ``toolUse``; truncation,
        refusals, and provider errors stay intact even after a ``functionCall``."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [
                                            {
                                                "functionCall": {
                                                    "name": "read",
                                                    "args": {"path": "a.py"},
                                                }
                                            }
                                        ]
                                    },
                                    "finishReason": finish_reason,
                                }
                            ]
                        }
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = GoogleClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
                "g-key",
            )
        )
        end = self._end(events)
        assert end.stop_reason == expected_stop
        assert (end.error is not None) is expect_error

    async def test_mock_refuse_trigger_emits_the_full_shape(self) -> None:
        """``[refuse]`` exists so the whole path can be exercised against a
        real running app; it must produce the same event shape a real wire
        does."""
        client = MockClient()
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("test", "m"), messages=[Message.user("[refuse] hi")]),
                None,
            )
        )
        end = events[-1]
        assert isinstance(end, StreamEndEvent)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "can't help" in end.error

    async def test_chat_completions_refusal_truncated_by_length_still_surfaces(self) -> None:
        """Refusal prose cut by the token cap ended as a bare ``length`` with
        the collected prose dropped — the swallowed-refusal shape again
        (review R1-3)."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {"choices": [{"delta": {"refusal": "I can't hel"}}]},
                        {"choices": [{"delta": {}, "finish_reason": "length"}]},
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.test.example/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        events = await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "I can't hel" in end.error

    async def test_responses_refusal_truncated_by_output_cap_still_surfaces(self) -> None:
        """Same gap on the Responses wire: ``response.incomplete`` with
        ``reason=max_output_tokens`` after refusal deltas (review R1-3)."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {"type": "response.refusal.delta", "delta": "I won't"},
                        {
                            "type": "response.incomplete",
                            "response": {
                                "id": "resp_3",
                                "incomplete_details": {"reason": "max_output_tokens"},
                                "usage": {"input_tokens": 5, "output_tokens": 2},
                            },
                        },
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.openai.com/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            openai_api="responses",
        )
        events = await _collect(
            client.stream(
                ChatRequest(
                    model=_spec("openai", "gpt-5.4").model_copy(
                        update={"supports_responses_api": True}
                    ),
                    messages=[Message.user("hi")],
                ),
                "sk-test",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "I won't" in end.error

    async def test_responses_plain_length_is_still_length(self) -> None:
        """The R1-3 fix must not reclassify an ordinary truncation: no refusal
        deltas means ``max_output_tokens`` stays ``length``."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {"type": "response.output_text.delta", "delta": "partial answ"},
                        {
                            "type": "response.incomplete",
                            "response": {
                                "id": "resp_4",
                                "incomplete_details": {"reason": "max_output_tokens"},
                                "usage": {"input_tokens": 5, "output_tokens": 2},
                            },
                        },
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.openai.com/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            openai_api="responses",
        )
        events = await _collect(
            client.stream(
                ChatRequest(
                    model=_spec("openai", "gpt-5.4").model_copy(
                        update={"supports_responses_api": True}
                    ),
                    messages=[Message.user("hi")],
                ),
                "sk-test",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "length"
        assert end.error is None

    @pytest.mark.parametrize("reason", ["MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL"])
    async def test_google_model_defects_are_errors_not_refusals(self, reason: str) -> None:
        """Gemini's tooling-defect finishes are not content refusals: calling
        them refusals steers the user to rephrase/switch when a plain retry
        usually works (review R1-2). They end as ``error`` naming the marker."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse([{"candidates": [{"finishReason": reason}]}]),
                headers={"content-type": "text/event-stream"},
            )

        client = GoogleClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
                "g-key",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "error"
        assert end.error is not None and reason in end.error and "refused" not in end.error

    async def test_anthropic_refusal_after_partial_prose_says_cut_short(self) -> None:
        """Design review D1: 'sent no message' directly under a partially
        rendered answer asserts the opposite of what is on screen. When text
        streamed before the refusal terminal, the line says the reply was cut."""

        def handler(request: httpx.Request) -> httpx.Response:
            body = _sse(
                [
                    {"type": "message_start", "message": {"usage": {"input_tokens": 7}}},
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "Here is the beginning of"},
                    },
                    {"type": "message_delta", "delta": {"stop_reason": "refusal"}, "usage": {}},
                ]
            )
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

        client = AnthropicClient(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("anthropic", "claude-x"), messages=[Message.user("hi")]),
                "sk-ant",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None
        assert "cut the reply short" in end.error
        assert "sent no message" not in end.error

    async def test_google_refusal_after_partial_prose_says_cut_short(self) -> None:
        """Same D1 state on the Gemini wire, where safety stops commonly cut a
        partial answer."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {"candidates": [{"content": {"parts": [{"text": "Starting to answ"}]}}]},
                        {"candidates": [{"finishReason": "SAFETY"}]},
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = GoogleClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        events = await _collect(
            client.stream(
                ChatRequest(model=_spec("google", "gemini-2.5-pro"), messages=[Message.user("hi")]),
                "g-key",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None and "cut the reply short" in end.error

    async def test_prose_slot_refusal_names_the_slot_not_just_the_finish(self) -> None:
        """Design review D2: '(finish_reason=stop)' beside the word 'refused'
        names a mechanism that did not fire. When the prose slot detected the
        refusal, the marker names the slot."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [{"choices": [{"delta": {"refusal": "No."}, "finish_reason": "stop"}]}]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.test.example/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        events = await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
        end = self._end(events)
        assert end.error is not None and "delta.refusal" in end.error

    async def test_chat_content_filter_after_prose_says_cut_short(self) -> None:
        """Review R3-1: a third-party filter (Azure-style) commonly terminates
        with ``content_filter`` AFTER answer chunks rendered and sends no
        refusal prose — 'sent no message' under that partial reply is the D1
        contradiction on this wire."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {"choices": [{"delta": {"content": "The document says"}}]},
                        {"choices": [{"delta": {}, "finish_reason": "content_filter"}]},
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.test.example/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        events = await _collect(
            client.stream(ChatRequest(model=_spec(), messages=[Message.user("hi")]), "sk-test")
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None
        assert "cut the reply short" in end.error
        assert "sent no message" not in end.error

    async def test_responses_content_filter_after_prose_says_cut_short(self) -> None:
        """Same R3-1 state on the Responses wire: output text streamed, then
        ``response.incomplete`` with ``reason=content_filter`` and no refusal
        deltas."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=_sse(
                    [
                        {"type": "response.output_text.delta", "delta": "The document says"},
                        {
                            "type": "response.incomplete",
                            "response": {
                                "id": "resp_5",
                                "incomplete_details": {"reason": "content_filter"},
                                "usage": {"input_tokens": 5, "output_tokens": 3},
                            },
                        },
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )

        client = OpenAICompatClient(
            "https://api.openai.com/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            openai_api="responses",
        )
        events = await _collect(
            client.stream(
                ChatRequest(
                    model=_spec("openai", "gpt-5.4").model_copy(
                        update={"supports_responses_api": True}
                    ),
                    messages=[Message.user("hi")],
                ),
                "sk-test",
            )
        )
        end = self._end(events)
        assert end.stop_reason == "refusal"
        assert end.error is not None
        assert "cut the reply short" in end.error
        assert "sent no message" not in end.error


# Empty assistant turns (errored/aborted model turns) must not reach the wire
# ---------------------------------------------------------------------------


def _empty_assistant() -> Message:
    """The message an errored model turn persists: no text, no tool calls.

    `harness/loop.py` appends the assistant message to the context BEFORE the
    stream finishes; a stream that dies without a single token leaves exactly
    this shape in the transcript, and every later request replays it.
    """
    return Message(role="assistant", content=[], stop_reason="error")


def test_openai_chat_drops_empty_assistant_turns() -> None:
    """Moonshot/Kimi rejects the whole request over ONE empty assistant turn:
    HTTP 400 "the message at position N with role 'assistant' must not be
    empty" (observed live, 2026-08-19). The turn carries no information, so it
    is dropped at body-build time — which also repairs existing transcripts
    that already contain one."""
    request = ChatRequest(
        model=_spec(),
        messages=[Message.user("hi"), _empty_assistant(), Message.user("continue")],
    )
    body = OpenAICompatClient("https://x")._build_body(request)
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["user", "user"]


def test_openai_chat_drops_whitespace_only_assistant_turns() -> None:
    """Whitespace renders to content a strict provider may still reject, and
    a model cannot read anything from it — same drop as truly empty."""
    request = ChatRequest(
        model=_spec(),
        messages=[
            Message.user("hi"),
            Message(role="assistant", content=[TextContent(text="  \n")]),
        ],
    )
    body = OpenAICompatClient("https://x")._build_body(request)
    assert [m["role"] for m in body["messages"]] == ["user"]


def test_openai_chat_keeps_assistant_turns_with_tool_calls_or_content() -> None:
    """The drop must be surgical: a tool-call-only assistant turn is NOT empty
    (the calls are the content, and a paired tool message references them), and
    normal text turns pass through untouched."""
    tool_turn = _assistant_with([ToolCall(id="t1", name="x", arguments={})])
    request = ChatRequest(
        model=_spec(),
        messages=[
            Message.user("hi"),
            tool_turn,
            Message(role="tool", tool_call_id="t1", content=[TextContent(text="done")]),
            Message.assistant("all set"),
        ],
    )
    body = OpenAICompatClient("https://x")._build_body(request)
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["user", "assistant", "tool", "assistant"]


def test_openai_responses_drops_empty_assistant_turns() -> None:
    """Same normalization on the Responses route: an errored turn's empty
    assistant message must not become an empty output_text item."""
    from local_operator.providers.clients import _messages_to_openai_responses

    items = _messages_to_openai_responses(
        [Message.user("hi"), _empty_assistant(), Message.user("continue")]
    )
    assert [i.get("role") for i in items] == ["user", "user"]


def test_anthropic_drops_empty_assistant_turns() -> None:
    """Anthropic 400s on an assistant message with an empty content array —
    the exact serialization of an errored model turn."""
    request = ChatRequest(
        model=_spec(provider="anthropic", model_id="claude-sonnet-4-5"),
        messages=[Message.user("hi"), _empty_assistant(), Message.user("continue")],
    )
    body = AnthropicClient()._build_body(request)
    assert [m["role"] for m in body["messages"]] == ["user", "user"]


def test_anthropic_drops_empty_text_blocks_on_every_message() -> None:
    """#2460: Anthropic 400s the WHOLE request with "messages: text content
    blocks must be non-empty" over one empty block, and the message holding it
    is in history, so it is resent on every later turn — one image-only send
    killed a session permanently.

    A whitespace-only block is refused the same way and carries nothing a
    model can read, so it is dropped by the same rule.
    """
    message = Message(
        role="user",
        content=[
            TextContent(text=""),
            TextContent(text="  \n"),
            TextContent(text="real"),
            ImageContent(data="aGk=", mime_type="image/png"),
        ],
    )
    blocks = AnthropicClient._message_blocks(message)
    assert blocks == [
        {"type": "text", "text": "real"},
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
        },
    ]


def test_anthropic_recovers_a_transcript_that_already_stores_the_empty_block() -> None:
    """The render-side repair, on the EXACT row the issue reports.

    An image-only desktop send persisted ``content: [{}, {attachment...}]``.
    The ``{}`` parses back as an empty ``TextContent`` (pydantic's smart union
    takes the leftmost member, which ignores unknown keys), so the fix has to
    drop it at body-build time to recover sessions already poisoned on disk —
    a write-side fix alone cannot reach them.
    """
    stored = {
        "id": "row-1",
        "role": "user",
        "input_mode": "typed",
        "content": [{}, {"data": "aGk=", "mime_type": "image/png"}],
    }
    message = Message.model_validate(stored)
    assert [type(block).__name__ for block in message.content] == [
        "TextContent",
        "ImageContent",
    ], "the empty dict decodes to an empty TextContent — the poison this guards"

    body = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic", model_id="claude-opus-5-5"),
            messages=[message],
        )
    )
    # The cache marker is placed on the message's LAST block by
    # ``_message_cache_breakpoints``, so it rides the image now that the empty
    # text block is gone — that it lands on the image is itself proof the text
    # block was dropped, since the marker would otherwise sit on the empty one.
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    ]
    for entry in body["messages"]:
        for block in entry["content"]:
            assert (
                block.get("type") != "text" or block["text"].strip()
            ), "an empty text block is the 400 this issue is about"


def test_anthropic_never_sends_a_message_whose_blocks_all_dropped() -> None:
    """Dropping every block must not leave an empty content array behind: that
    is a 400 of its own, for the same reason ``_is_empty_assistant`` skips an
    errored turn instead of sending it empty."""
    request = ChatRequest(
        model=_spec(provider="anthropic", model_id="claude-sonnet-4-5"),
        messages=[
            Message(role="user", content=[TextContent(text="")]),
            Message(role="user", content=[TextContent(text="   ")]),
            Message.user("the actual question"),
        ],
    )
    body = AnthropicClient()._build_body(request)
    # Both blank USER turns keep their place in the sequence (round 1 M2) and
    # only the assistant-less real turn carries the question.
    assert [m["role"] for m in body["messages"]] == ["user", "user", "user"]
    assert [m["content"][0]["text"] for m in body["messages"]] == [
        EMPTY_USER_TEXT,
        EMPTY_USER_TEXT,
        "the actual question",
    ]


def test_anthropic_still_skips_an_empty_assistant_turn() -> None:
    """Backfilling a user turn must not change the ASSISTANT rule: an errored
    model turn is skipped, not backfilled, because dropping it loses nothing
    and the turn carries no role that anything references (see
    ``_is_empty_assistant``)."""
    request = ChatRequest(
        model=_spec(provider="anthropic", model_id="claude-sonnet-4-5"),
        messages=[Message.user("hi"), _empty_assistant(), Message.user("continue")],
    )
    body = AnthropicClient()._build_body(request)
    assert [m["role"] for m in body["messages"]] == ["user", "user"]


def test_anthropic_still_carries_an_image_only_turn() -> None:
    """The drop is surgical: an image-only message IS content and must reach
    the wire with its image, just without the empty text block beside it."""
    request = ChatRequest(
        model=_spec(provider="anthropic", model_id="claude-sonnet-4-5"),
        messages=[Message.user("", images=[ImageContent(data="aGk=", mime_type="image/png")])],
    )
    body = AnthropicClient()._build_body(request)
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert [block["type"] for block in body["messages"][0]["content"]] == ["image"]


def test_both_openai_wires_drop_a_poisoned_rows_empty_text_block() -> None:
    """M1/Q1 (review and QA round 1): the blank block a pre-fix row decodes to
    must be dropped on the OpenAI wires too, not only on Anthropic.

    New rows are no longer written this way, but a transcript poisoned before
    #2460 still holds the ``{}``, and these two wires kept serialising it
    verbatim:

        chat : {"content": [{"type": "text", "text": ""}, {"image_url": ...}]}
        resp : [{"content": [{"input_text", ""}, {"input_image", ...}]}]

    That matters because OpenAI-compatible routes are how Claude is reached
    off the native wire (Radient, OpenRouter), so leaving the empty part here
    would keep exactly the class of session this PR exists to recover exposed
    on the route those operators actually use.
    """
    stored = {
        "id": "row-1",
        "role": "user",
        "input_mode": "typed",
        "content": [{}, {"data": "aGk=", "mime_type": "image/png"}],
    }
    message = Message.model_validate(stored)

    chat = _message_to_openai(message)
    assert chat == {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}}],
    }, "the empty text part must not reach an openai-compat route"

    responses = _messages_to_openai_responses([message])
    assert responses == [
        {
            "role": "user",
            "content": [{"type": "input_image", "image_url": "data:image/png;base64,aGk="}],
        }
    ]


def test_openai_wires_still_backfill_a_content_less_user_turn() -> None:
    """M1's other half: dropping blank parts must not remove the shape a
    genuinely content-less turn depends on.

    With every part dropped, ``parts`` is empty and both wires keep a user turn
    because a request cannot drop its own subject (see ``EMPTY_USER_TEXT`` for
    why that is a backfill and not a skip). The chat wire used to join zero
    parts into ``"content": ""``, which an openai-compat route forwarding to
    Claude (OpenRouter, Radient) turns into the very blank block Anthropic
    refuses — so it backfills the placeholder like the Responses wire.
    """
    empty = Message(role="user", content=[])
    assert _message_to_openai(empty) == {"role": "user", "content": EMPTY_USER_TEXT}
    assert _messages_to_openai_responses([empty]) == [
        {"role": "user", "content": [{"type": "input_text", "text": EMPTY_USER_TEXT}]}
    ]


def test_a_blank_user_turn_keeps_its_place_in_the_role_sequence() -> None:
    """M2/Q2 (review and QA round 1): a user message whose blocks all dropped
    must not be SKIPPED.

    Skipping it changes the role sequence the provider sees. Review's exact
    case: ``[user "hi", assistant "ok", user "  "]`` lost its final user turn
    and became ``['user','assistant']`` — a trailing assistant turn, which
    newer Claude models read as a PREFILL and refuse. A blank LEADING user
    turn is worse: the body would open with ``assistant``, which Anthropic
    rejects outright ("first message must use the user role").

    The placeholder is what keeps the order while still removing the blank
    block the provider refuses.
    """
    request = ChatRequest(
        model=_spec(provider="anthropic", model_id="claude-opus-5-5"),
        messages=[
            Message.user("hi"),
            Message.assistant("ok"),
            Message(role="user", content=[TextContent(text="  ")]),
        ],
    )
    body = AnthropicClient()._build_body(request)
    assert [m["role"] for m in body["messages"]] == [
        "user",
        "assistant",
        "user",
    ], "a skipped blank user turn leaves a trailing assistant turn (a prefill)"
    assert body["messages"][-1]["content"][0]["text"] == EMPTY_USER_TEXT
    assert not any(
        block["text"].strip() == ""
        for message in body["messages"]
        for block in message["content"]
        if block.get("type") == "text"
    ), "no blank text block may reach the wire"


def test_a_blank_leading_user_turn_still_opens_the_body() -> None:
    """The mirror of the prefill case, and the one Anthropic refuses hardest:
    the first message must be ``user``."""
    request = ChatRequest(
        model=_spec(provider="anthropic", model_id="claude-opus-5-5"),
        messages=[
            Message(role="user", content=[TextContent(text="")]),
            Message.assistant("ok"),
            Message.user("real question"),
        ],
    )
    body = AnthropicClient()._build_body(request)
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert body["messages"][0]["content"][0]["text"] == EMPTY_USER_TEXT


def test_responses_keeps_a_shape_for_an_empty_user_turn() -> None:
    """#2460, second-order: ``Message.user`` no longer emits a text block for
    absent text, so an empty user message now reaches this wire with ZERO
    blocks.

    Every other wire already had a shape for that — Google backfills, the chat
    wire joins parts into one string — and the Responses wire is the one that
    would have emitted an empty ``content`` array it has never sent. Pinned
    here so the write-side fix cannot silently introduce it: an image-only turn
    must carry its image with no invented text part.

    The backfill is ``EMPTY_USER_TEXT`` rather than ``""`` (round 1, M1/Q1):
    the blank part is what this PR drops on every other wire, so reintroducing
    an empty string here would leave that shape reachable by another route.
    """
    assert _messages_to_openai_responses([Message.user("")]) == [
        {"role": "user", "content": [{"type": "input_text", "text": EMPTY_USER_TEXT}]}
    ]
    image_only = _messages_to_openai_responses(
        [Message.user("", images=[ImageContent(data="aGk=", mime_type="image/png")])]
    )
    assert image_only == [
        {
            "role": "user",
            "content": [{"type": "input_image", "image_url": "data:image/png;base64,aGk="}],
        }
    ]


def test_google_drops_whitespace_only_assistant_turns() -> None:
    """Google's builder already skipped no-part assistant turns; the shared
    predicate extends that to whitespace-only text so all three clients agree
    on what an empty assistant turn is."""
    request = ChatRequest(
        model=_spec(provider="google", model_id="gemini-2.0-flash"),
        messages=[
            Message.user("hi"),
            Message(role="assistant", content=[TextContent(text=" ")]),
            _empty_assistant(),
        ],
    )
    body = GoogleClient()._build_body(request)
    assert [c["role"] for c in body["contents"]] == ["user"]


def test_empty_assistant_with_image_content_is_kept() -> None:
    """An image block is content even with no text: dropping it would lose
    information. (No current model emits assistant images, but the predicate
    must not assume that.)"""
    from local_operator.providers.clients import _is_empty_assistant

    message = Message(
        role="assistant",
        content=[ImageContent(data="Zm9v", mime_type="image/png")],
    )
    assert not _is_empty_assistant(message)


def test_tool_call_turns_do_not_ship_whitespace_only_text() -> None:
    """F1 (PR #189 review round 1): the predicate treats whitespace as empty,
    so a tool-call turn must not ship a whitespace-only `content` either —
    the two paths have to agree about what counts as content."""
    from local_operator.providers.clients import _messages_to_openai_responses

    message = Message(
        role="assistant",
        content=[TextContent(text="  \n")],
        tool_calls=[ToolCall(id="t9", name="x", arguments={})],
    )
    chat = _message_to_openai(message)
    assert "content" not in chat
    assert chat["tool_calls"]

    items = _messages_to_openai_responses([message])
    assert [i.get("type") for i in items] == ["function_call"]


# ---------------------------------------------------------------------------
# GPT-5.6 prompt-caching (defects #1/#2 only): prompt_cache_key kept on the
# Codex ``store:false`` path, and encrypted-reasoning ``include`` requested when
# reasoning is on. Defect #3 (prompt_cache_breakpoint / prompt_cache_options /
# moving the stable prefix into developer messages) was REJECTED by the ChatGPT
# subscription Codex backend with HTTP 400 (OpenAI Codex bug #35300) and removed
# entirely; these tests are regression guards against it coming back.
# ---------------------------------------------------------------------------


def _gpt_5_6_spec(model_id: str = "gpt-5.6-sol") -> ModelSpec:
    """A reasoning GPT-5.6 Responses spec with prompt caching enabled."""
    return ModelSpec(
        provider="openai",
        model_id=model_id,
        supports_responses_api=True,
        supports_prompt_cache=True,
        reasoning=True,
        reasoning_effort="high",
        reasoning_efforts=("low", "medium", "high"),
        supports_sampling_params=False,
    )


def _has_breakpoint(items: list[dict[str, Any]]) -> bool:
    """Whether any content block in ``items`` carries a prompt_cache_breakpoint.

    Used purely as a regression guard: after defect #3 was removed, NO body we
    build may contain this field (the Codex backend 400s on it).
    """
    for item in items:
        for key in ("content", "output"):
            blocks = item.get(key)
            if not isinstance(blocks, list):
                continue
            for block in blocks:
                if isinstance(block, dict) and "prompt_cache_breakpoint" in block:
                    return True
    return False


def test_codex_5_6_body_keeps_cache_key_and_include() -> None:
    """Defects #1/#2 on the Codex ``store:false`` path: prompt_cache_key is kept
    (Codex parity), encrypted reasoning is requested, and the public-retention
    field is stripped. The stable prefix stays in top-level ``instructions`` and
    NONE of the rejected defect-#3 fields appear."""
    client = OpenAICompatClient("https://api.openai.com/v1")
    request = ChatRequest(
        model=_gpt_5_6_spec(),
        system_blocks=["Stable instructions.", "Tool inventory.", "Volatile env + date."],
        messages=[Message.user("hi")],
        prompt_cache_key="session-abc",
    )
    body = client._build_codex_responses_body(request)

    # #1: the key that was wrongly stripped is present; retention is not.
    assert body["prompt_cache_key"] == "session-abc"
    assert "prompt_cache_retention" not in body
    assert body["store"] is False
    # #2: reasoning is on, so encrypted reasoning content is requested.
    assert body["include"] == ["reasoning.encrypted_content"]
    # Stable prefix rides top-level ``instructions`` exactly as real Codex sends
    # it; nothing is moved into an injected developer message.
    assert body["instructions"] == "Stable instructions.\n\nTool inventory.\n\nVolatile env + date."
    assert not any(i.get("role") == "developer" for i in body["input"])
    # Defect #3 regression guard: the backend 400s on both of these.
    assert "prompt_cache_options" not in body
    assert not _has_breakpoint(body["input"])


def test_codex_5_6_body_no_include_when_reasoning_off() -> None:
    """Defect #2 is gated on reasoning: a 5.6 model with no effort ladder must
    not request encrypted reasoning content."""
    spec = _gpt_5_6_spec()
    spec = spec.model_copy(update={"reasoning_efforts": (), "reasoning_effort": None})
    client = OpenAICompatClient("https://api.openai.com/v1")
    body = client._build_codex_responses_body(
        ChatRequest(model=spec, system_blocks=["a", "b"], messages=[Message.user("hi")])
    )
    assert "include" not in body
    # #1 still holds regardless of reasoning: the codex path keeps the key.
    # Defect #3 fields never appear.
    assert "prompt_cache_options" not in body
    assert not _has_breakpoint(body["input"])
    assert body["instructions"] == "a\n\nb"


def test_public_5_6_body_uses_documented_cache_defaults_plus_include() -> None:
    """Modern public cache defaults omit legacy 24h retention without adding
    options or breakpoints; instructions, routing key and reasoning survive."""
    client = OpenAICompatClient("https://api.openai.com/v1")
    body = client._build_responses_body(
        ChatRequest(
            model=_gpt_5_6_spec(),
            system_blocks=["Stable.", "Volatile."],
            messages=[Message.user("hi")],
            prompt_cache_key="pub-1",
        )
    )
    assert body["prompt_cache_key"] == "pub-1"
    assert "prompt_cache_retention" not in body
    assert body["instructions"] == "Stable.\n\nVolatile."
    assert body["include"] == ["reasoning.encrypted_content"]
    assert "prompt_cache_options" not in body
    assert not _has_breakpoint(body["input"])


def test_public_pre_5_6_body_respects_org_retention() -> None:
    """Older models retain instructions without overriding organization retention."""
    spec = ModelSpec(
        provider="openai",
        model_id="gpt-5.4",
        supports_responses_api=True,
        supports_prompt_cache=True,
    )
    client = OpenAICompatClient("https://api.openai.com/v1")
    body = client._build_responses_body(
        ChatRequest(
            model=spec,
            system_blocks=["Stable.", "Volatile."],
            messages=[Message.user("hi")],
            prompt_cache_key="pub-2",
        )
    )
    assert body["instructions"] == "Stable.\n\nVolatile."
    assert "prompt_cache_retention" not in body
    assert "include" not in body
    assert "prompt_cache_options" not in body
    assert not _has_breakpoint(body["input"])


async def test_codex_5_6_stream_skips_reasoning_items() -> None:
    """Defect #2 stream side: encrypted ``reasoning`` output items and their
    deltas are dropped, never rendered as assistant text, and do not crash the
    parser."""
    events_sse = _sse(
        [
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "encrypted_content": "gAAAAAB-opaque-blob",
                },
            },
            {"type": "response.reasoning_summary_text.delta", "delta": "ignored thinking"},
            {"type": "response.output_text.delta", "delta": "Answer"},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_r",
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 2,
                        "input_tokens_details": {"cached_tokens": 5},
                    },
                },
            },
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=events_sse, headers={"content-type": "text/event-stream"}
        )

    client = OpenAICompatClient(
        base_url="https://api.openai.com/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    access = OAuthAccess(
        access_token="chatgpt-token", credential_id=2, org_id="acct-42", kind="oauth"
    )
    events = await _collect(
        client.stream(
            ChatRequest(model=_gpt_5_6_spec(), messages=[Message.user("hi")]),
            "chatgpt-token",
            oauth_access=access,
        )
    )
    texts = [e.delta for e in events if isinstance(e, StreamTextDelta)]
    assert texts == ["Answer"]  # the encrypted blob never became text
    assert events[-1].stop_reason == "stop"


# ---------------------------------------------------------------------------
# Aside cache-prefix regression: tools + tool_choice="none"
#
# `Session.complete_aside` (the /btw overlay and the /loop goal-mode judge)
# sends the SAME live tool schema a working turn sends so the aside rides the
# turn's cached prefix instead of re-processing the whole conversation. The
# tools block is the FRONT of every provider's cache prefix, so a future
# refactor that silently dropped `body["tools"]` for a `tool_choice="none"`
# request would reintroduce the exact prompt-cache regression these tests
# guard. Each of the three wires must emit the tools. The OpenAI and Gemini
# wires pin the choice to "none" (the aside reads the turn and calls nothing);
# Anthropic deliberately does NOT — see the block below.
# ---------------------------------------------------------------------------


async def _aside_execute(*_args: Any, **_kwargs: Any) -> ToolResult:
    """Never invoked: an aside sends tools but calls none."""
    raise AssertionError("aside tool must not be executed")


def _aside_tools() -> list[AgentTool]:
    return [
        AgentTool(
            name="bash",
            description="Run a shell command",
            parameters={"type": "object", "properties": {}},
            execute=_aside_execute,
        ),
        AgentTool(
            name="read",
            description="Read a file",
            parameters={"type": "object", "properties": {}},
            execute=_aside_execute,
        ),
    ]


def test_openai_compat_emits_tools_with_tool_choice_none() -> None:
    request = ChatRequest(
        model=_spec(provider="openai"),
        messages=[Message.user("why?")],
        tools=_aside_tools(),
        tool_choice="none",
    )
    body = OpenAICompatClient("https://x")._build_body(request)
    assert [t["function"]["name"] for t in body["tools"]] == ["bash", "read"]
    assert body["tool_choice"] == "none"


def test_openai_responses_emits_tools_with_tool_choice_none() -> None:
    request = ChatRequest(
        model=_spec(provider="openai"),
        messages=[Message.user("why?")],
        tools=_aside_tools(),
        tool_choice="none",
    )
    body = OpenAICompatClient("https://x")._build_responses_body(request)
    assert [t["name"] for t in body["tools"]] == ["bash", "read"]
    assert body["tool_choice"] == "none"


def test_anthropic_emits_tools_with_tool_choice_none_and_keeps_cache_control() -> None:
    request = ChatRequest(
        model=_spec(provider="anthropic"),
        system_blocks=["instructions", "env"],
        messages=[Message.user("first"), Message.assistant("mid"), Message.user("why?")],
        tools=_aside_tools(),
        tool_choice="none",
    )
    body = AnthropicClient()._build_body(request)
    assert [t["name"] for t in body["tools"]] == ["bash", "read"]
    # NOT {"type": "none"}: see test_anthropic_tool_choice_none_with_tools_rides_the_turns_auto.
    assert body["tool_choice"] == {"type": "auto"}
    # The message-tail cache_control placement is unchanged by restoring tools:
    # the tools block sits AHEAD of system+messages in the prefix, so the
    # existing breakpoint policy (last block of the final message, and the
    # prior user turn) must still hold.
    assert "cache_control" in body["messages"][-1]["content"][-1]
    assert "cache_control" in body["messages"][0]["content"][-1]


# ---------------------------------------------------------------------------
# Anthropic tool_choice: "none" with tools present goes out as the turn's
# "auto".
#
# Anthropic renders `tool_choice` into the MESSAGES level of its cache
# hierarchy (docs, "What invalidates the cache": Tool choice — tools ✓,
# system ✓, messages ✘). An aside/advisor sending `{"type": "none"}` against a
# working turn that sent `{"type": "auto"}` therefore kept only the
# tools+system head warm and re-wrote every message block — measured at a
# quarter of all daily cache-write tokens across the fleet. The fix is for the
# aside's body to be byte-identical to the turn's prefix, which means the same
# `tool_choice`; the "calls nothing" contract is enforced by the callers
# ignoring tool-call deltas (`Session.complete_aside`,
# `Session.advise_compaction`). The no-tools callers never reach the branch and
# must keep carrying no `tool_choice` key at all.
# ---------------------------------------------------------------------------


def _anthropic_request(
    tool_choice: Literal["auto", "none", "required"], *, tools: list[AgentTool]
) -> ChatRequest:
    return ChatRequest(
        model=_spec(provider="anthropic"),
        system_blocks=["instructions"],
        messages=[Message.user("first"), Message.assistant("mid"), Message.user("why?")],
        tools=tools,
        tool_choice=tool_choice,
    )


def test_anthropic_tool_choice_none_with_tools_rides_the_turns_auto() -> None:
    """The aside body must equal the turn body: same tools, same tool_choice."""
    client = AnthropicClient()
    turn = client._build_body(_anthropic_request("auto", tools=_aside_tools()))
    aside = client._build_body(_anthropic_request("none", tools=_aside_tools()))
    assert aside["tool_choice"] == {"type": "auto"}
    # Byte-identical prefix, not merely an equal tool_choice: any other key
    # that differed would break the messages cache just the same.
    assert aside == turn


def test_anthropic_tool_choice_mapping_with_tools() -> None:
    cases: list[tuple[Literal["auto", "none", "required"], dict[str, str]]] = [
        ("auto", {"type": "auto"}),
        ("none", {"type": "auto"}),
        ("required", {"type": "any"}),
    ]
    for choice, expected in cases:
        body = AnthropicClient()._build_body(_anthropic_request(choice, tools=_aside_tools()))
        assert body["tool_choice"] == expected, choice


def test_anthropic_tool_choice_none_without_tools_sends_no_tool_choice_key() -> None:
    """Naming, the compaction summary and the server operator send tools=[]
    with tool_choice="none"; they carry neither key, before and after."""
    body = AnthropicClient()._build_body(_anthropic_request("none", tools=[]))
    assert "tools" not in body
    assert "tool_choice" not in body


def test_other_wires_keep_a_literal_none_with_tools() -> None:
    """Non-Gemini OpenAI-compatible wires keep a literal ``none``; native
    Google/Gemini wires map ``none`` with non-empty tools to ``AUTO`` so
    Gemini does not strip Position #2 (``tools``) and invalidate the prefix."""
    openai_request = ChatRequest(
        model=_spec(provider="openai"),
        messages=[Message.user("why?")],
        tools=_aside_tools(),
        tool_choice="none",
    )
    assert OpenAICompatClient("https://x")._build_body(openai_request)["tool_choice"] == "none"
    assert (
        OpenAICompatClient("https://x")._build_responses_body(openai_request)["tool_choice"]
        == "none"
    )
    google_request = ChatRequest(
        model=_spec(provider="google", model_id="gemini-2.5-pro"),
        messages=[Message.user("why?")],
        tools=_aside_tools(),
        tool_choice="none",
    )
    body = GoogleClient()._build_body(google_request)
    assert body["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"


def test_google_emits_tools_and_preserves_auto_for_warm_prefix_none() -> None:
    """Gemini with non-empty tools maps ``tool_choice="none"`` to ``AUTO``,
    matching ``AnthropicClient`` so warm-prefix forks read the cached prefix
    instead of stripping Position #2 (``tools``)."""
    turn = GoogleClient()._build_body(
        ChatRequest(
            model=_spec(provider="google", model_id="gemini-2.5-pro"),
            messages=[Message.user("why?")],
            tools=_aside_tools(),
            tool_choice="auto",
        )
    )
    aside = GoogleClient()._build_body(
        ChatRequest(
            model=_spec(provider="google", model_id="gemini-2.5-pro"),
            messages=[Message.user("why?")],
            tools=_aside_tools(),
            tool_choice="none",
        )
    )
    decls = aside["tools"][0]["function_declarations"]
    assert [d["name"] for d in decls] == ["bash", "read"]
    assert aside["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"
    assert aside == turn


def test_google_function_calling_mode_maps_auto_and_required() -> None:
    cases: list[tuple[Literal["auto", "none", "required"], str]] = [
        ("auto", "AUTO"),
        ("required", "ANY"),
        ("none", "AUTO"),
    ]
    for choice, mode in cases:
        body = GoogleClient()._build_body(
            ChatRequest(
                model=_spec(provider="google", model_id="gemini-2.5-pro"),
                messages=[Message.user("hi")],
                tools=_aside_tools(),
                tool_choice=choice,
            )
        )
        assert body["toolConfig"]["functionCallingConfig"]["mode"] == mode


# ---------------------------------------------------------------------------
# Anthropic 1-hour prompt-cache TTL for large contexts
# ---------------------------------------------------------------------------


def _every_cache_control(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Every ``cache_control`` marker in a body, system blocks and messages.

    The wire constraint is request-wide (a 1h marker may not follow a 5m one),
    so the assertions below inspect EVERY marker rather than sampling one.
    """
    markers = [e["cache_control"] for e in body.get("system", []) if "cache_control" in e]
    for message in body["messages"]:
        content = message.get("content")
        if isinstance(content, list):
            markers.extend(b["cache_control"] for b in content if "cache_control" in b)
    return markers


def _large_context_request() -> ChatRequest:
    """A request whose TTL tests drive ``context_tokens_hint`` up to 900k.

    The window is stated explicitly (1M, Claude's real size) so these tests
    exercise the TTL policy on a session that plausibly holds that much, rather
    than inheriting the ``ModelSpec`` default of 128k.

    An earlier revision justified this by claiming a hint larger than the window
    "cannot occur in production". **That claim was false** and is corrected here
    rather than deleted, because it is the kind of premise someone later widens
    a refusal on: two real paths strand a hint from a bigger model —
    ``Session.set_model`` swaps the spec on a ``/model`` down-switch without
    clearing ``_context_tokens_hint``, and the failover clone keeps the primary's
    hint while moving to a smaller fallback spec. That case is covered directly
    by ``test_a_hint_larger_than_the_window_is_not_believed`` and by
    ``test_anthropic_ttl_hint_above_a_small_window_still_marks_1h`` below; the
    window here is large only so the TTL assertions stay about TTL.
    """
    return ChatRequest(
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5", context_window=1_000_000),
        system_blocks=["instructions", "inventory", "skills", "env"],
        messages=[Message.user("first"), Message.assistant("mid"), Message.user("second")],
    )


def test_anthropic_ttl_off_sends_no_ttl_keys() -> None:
    """Threshold 0 (and the constructor default) keeps the historical body:
    markers exist, none carries a ``ttl`` — even with a huge hint."""
    request = _large_context_request().model_copy(update={"context_tokens_hint": 900_000})
    for client in (AnthropicClient(), AnthropicClient(cache_ttl_1h_min_context_tokens=0)):
        body = client._build_body(request)
        markers = _every_cache_control(body)
        assert markers, "the breakpoint policy itself must be untouched"
        assert all(m == {"type": "ephemeral"} for m in markers)
        assert "ttl" not in json.dumps(body)


def test_anthropic_ttl_hint_above_threshold_marks_every_breakpoint_1h() -> None:
    """Above the threshold EVERY marker carries ``ttl: 1h`` and none is 5m —
    Anthropic rejects a 1h entry that follows a shorter one."""
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    request = _large_context_request().model_copy(update={"context_tokens_hint": 150_000})
    body = client._build_body(request, oauth=True)
    markers = _every_cache_control(body)
    assert len(markers) >= 3  # system head + last message + previous user turn
    assert all(m == {"type": "ephemeral", "ttl": "1h"} for m in markers)


def test_anthropic_ttl_hint_below_threshold_stays_5m() -> None:
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    request = _large_context_request().model_copy(update={"context_tokens_hint": 149_999})
    markers = _every_cache_control(client._build_body(request))
    assert markers and all(m == {"type": "ephemeral"} for m in markers)


def test_anthropic_ttl_hint_above_a_small_window_still_marks_1h() -> None:
    """The hint-larger-than-window case the original fixtures encoded, restored.

    A ``/model`` down-switch or a failover onto a smaller spec leaves the
    previous model's count on the request, so this pairing is real and the body
    must still build: the TTL policy reads the hint as a SIZE signal and is
    entitled to believe a large one, while the output clamp separately refuses to
    believe it as a prompt measurement. Raising these fixtures to a 1M window
    removed the only coverage of that combination and let the clamp's refusal
    ship without anyone deciding what should happen here (R10).
    """
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=150_000)
    request = _large_context_request().model_copy(
        update={
            "model": ModelSpec(
                provider="anthropic", model_id="claude-opus-4.1", context_window=128_000
            ),
            "context_tokens_hint": 900_000,
        }
    )

    body = client._build_body(request, oauth=True)

    markers = _every_cache_control(body)
    assert markers and all(m == {"type": "ephemeral", "ttl": "1h"} for m in markers)
    # And the clamp does not refuse it: the messages actually in hand are tiny.
    assert body["max_tokens"] > 0


def test_anthropic_ttl_without_hint_falls_back_to_byte_estimate() -> None:
    """No hint (first call, fork) → ``len(json)/4`` decides. A 2 KB body reads
    as ~500 tokens; the same body with a 4k-token threshold stays 5m and with
    a 100-token threshold goes 1h, so the estimate is what flipped it."""
    request = ChatRequest(
        model=_spec(provider="anthropic"),
        system_blocks=["x" * 1_000, "inventory", "skills", "env"],
        messages=[Message.user("a" * 1_000), Message.assistant("mid"), Message.user("second")],
    )
    assert request.context_tokens_hint is None
    small_threshold = AnthropicClient(cache_ttl_1h_min_context_tokens=100)
    assert all(
        m == {"type": "ephemeral", "ttl": "1h"}
        for m in _every_cache_control(small_threshold._build_body(request))
    )
    big_threshold = AnthropicClient(cache_ttl_1h_min_context_tokens=4_000)
    assert all(
        m == {"type": "ephemeral"} for m in _every_cache_control(big_threshold._build_body(request))
    )


def test_anthropic_ttl_estimate_excludes_base64_image_payloads() -> None:
    """The fallback byte estimate must not count base64 image data (F3).

    Anthropic bills an image by pixel area (~≤1.6k tokens), not by the bytes
    its base64 spelling takes in the serialized body. A naive ``len(json)/4``
    turns one ~1 MB screenshot into ~330k \"tokens\" and flips an image-bearing
    first/fork request to 1h on a prompt that is really tiny. The estimate
    swaps each image payload for a flat per-image allowance instead, wherever
    the image sits (message content or tool-result content)."""
    image = ImageContent(data="a" * 1_400_000, mime_type="image/png")  # ~1 MB decoded
    with_image = ChatRequest(
        model=_spec(provider="anthropic"),
        system_blocks=["instructions", "inventory", "skills", "env"],
        messages=[Message.user("first"), Message.assistant("mid"), Message.user("second")],
    ).model_copy(
        update={"messages": [Message(role="user", content=[TextContent(text="look"), image])]}
    )
    without_image = with_image.model_copy(update={"messages": [Message.user("look")]})
    two_images = with_image.model_copy(
        update={
            "messages": [Message(role="user", content=[TextContent(text="look"), image, image])]
        }
    )
    # Sanity: the payload is what dominates the serialized bytes — dropping it
    # must shrink the body by two orders of magnitude, or the test proves
    # nothing about the estimate.
    client = AnthropicClient()
    with_bytes = len(json.dumps(client._build_body(with_image), default=str))
    without_bytes = len(json.dumps(client._build_body(without_image), default=str))
    assert with_bytes > 100 * without_bytes

    # Threshold the naive estimate would blow past (1.4M base64 chars / 4 ≈
    # 350k \"tokens\") but the real prompt (~1.6k for the image + a tiny body)
    # cannot reach: the request stays 5m.
    stayed_5m = AnthropicClient(cache_ttl_1h_min_context_tokens=50_000)
    markers = _every_cache_control(stayed_5m._build_body(with_image))
    assert markers and all(m == {"type": "ephemeral"} for m in markers)
    # The allowance itself is counted, not just dropped: two images (2 x 1.6k
    # + body ≈ 3.3k) clear a 3k bar while the single-image body (≈1.7k) does
    # not — the estimate stays order-correct in image count.
    low_bar = AnthropicClient(cache_ttl_1h_min_context_tokens=3_300)
    assert all(
        m == {"type": "ephemeral"} for m in _every_cache_control(low_bar._build_body(with_image))
    )
    tipped = AnthropicClient(cache_ttl_1h_min_context_tokens=3_000)
    assert all(
        m == {"type": "ephemeral", "ttl": "1h"}
        for m in _every_cache_control(tipped._build_body(two_images))
    )


def test_anthropic_ttl_estimate_counts_tools_too() -> None:
    """Tools sit at position 0 of the cached prefix, so the byte estimate has
    to include them: a tool-heavy first request must not be undercounted."""
    tools = [
        AgentTool(
            name=f"tool{i}",
            description="d" * 400,
            parameters={"type": "object", "properties": {}},
            execute=_aside_execute,
        )
        for i in range(10)
    ]
    slim = ChatRequest(
        model=_spec(provider="anthropic"),
        system_blocks=["instructions", "inventory", "skills", "env"],
        messages=[Message.user("first"), Message.assistant("mid"), Message.user("second")],
    )
    heavy = slim.model_copy(update={"tools": tools})
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=800)
    assert all(m == {"type": "ephemeral"} for m in _every_cache_control(client._build_body(slim)))
    assert all(
        m == {"type": "ephemeral", "ttl": "1h"}
        for m in _every_cache_control(client._build_body(heavy))
    )


def test_anthropic_ttl_keeps_the_breakpoint_budget() -> None:
    """The TTL rides on the existing markers; it must not add any. Nine system
    blocks + two message targets still fit MAX_CACHE_BREAKPOINTS."""
    client = AnthropicClient(cache_ttl_1h_min_context_tokens=1)
    request = ChatRequest(
        # Explicit 1M window for the same reason as ``_large_context_request``:
        # a 500k hint against the spec default's 128k describes a session that
        # cannot exist, and the output clamp refuses it.
        model=ModelSpec(provider="anthropic", model_id="claude-opus-5", context_window=1_000_000),
        system_blocks=[f"block-{i}" for i in range(9)],
        messages=[Message.user("first"), Message.assistant("mid"), Message.user("second")],
        context_tokens_hint=500_000,
    )
    markers = _every_cache_control(client._build_body(request, oauth=True))
    assert len(markers) == AnthropicClient.MAX_CACHE_BREAKPOINTS
    assert all(m["ttl"] == "1h" for m in markers)
    rendered = AnthropicClient._system_blocks([f"b{i}" for i in range(9)], ttl="1h")
    assert sum("cache_control" in b for b in rendered) == AnthropicClient.MAX_CACHE_BREAKPOINTS


def test_client_for_spec_passes_anthropic_ttl_threshold() -> None:
    client = client_for_spec(
        _spec(provider="anthropic", model_id="claude-opus-4-8"),
        anthropic_cache_ttl_1h_min_context_tokens=123_456,
    )
    assert isinstance(client, AnthropicClient)
    assert client._cache_ttl_1h_min_context_tokens == 123_456


def test_client_for_spec_openrouter_attribution_headers() -> None:
    """OpenRouter specs attach app attribution headers for rankings and discovery."""
    from local_operator.providers.clients import openrouter_attribution_headers

    expected = {
        "HTTP-Referer": "https://local-operator.com",
        "X-OpenRouter-Title": "Local Operator",
        "X-Title": "Local Operator",
        "X-OpenRouter-Categories": "cli-agent,personal-agent",
    }
    assert openrouter_attribution_headers() == expected

    client = client_for_spec(_spec(provider="openrouter", model_id="anthropic/claude-3.5-sonnet"))
    assert isinstance(client, OpenAICompatClient)
    assert client._extra_headers == expected


# ---------------------------------------------------------------------------
# OpenRouter `provider` routing preferences
# ---------------------------------------------------------------------------


async def test_openrouter_provider_preferences_reach_the_request_body() -> None:
    """The wire shape itself: a configured routing object lands as `provider`,
    top-level, beside (never replacing) the rest of the body."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_sse([{"choices": [{"delta": {"content": "ok"}, "index": 0}]}]),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        openrouter_provider_preferences={"sort": "throughput", "ignore": ["some-host"]},
    )
    await _collect(
        client.stream(
            ChatRequest(
                model=_spec("openrouter", "deepseek/deepseek-chat"),
                messages=[Message.user("hi")],
            ),
            "sk-test",
        )
    )

    assert captured["body"]["provider"] == {"sort": "throughput", "ignore": ["some-host"]}
    # The routing object shares the body with everything else, it does not
    # replace it — the model and messages are still there.
    assert captured["body"]["model"] == "deepseek/deepseek-chat"
    assert captured["body"]["messages"]


async def test_openrouter_body_omits_provider_key_when_unconfigured() -> None:
    """The cache-safety default: no preferences → NO `provider` key at all, so
    OpenRouter's sticky routing (warm prompt cache) stays in force."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_sse([{"choices": [{"delta": {"content": "ok"}, "index": 0}]}]),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    await _collect(
        client.stream(
            ChatRequest(
                model=_spec("openrouter", "deepseek/deepseek-chat"),
                messages=[Message.user("hi")],
            ),
            "sk-test",
        )
    )
    assert "provider" not in captured["body"]


async def test_openrouter_provider_and_prompt_cache_key_coexist_on_one_body() -> None:
    """The two OpenRouter wire stamps share `_build_body` without clobbering.

    #938 stamps `prompt_cache_key` (sticky routing: keep DeepSeek's prompt
    cache warm on one host); the routing preferences stamp `provider` (a
    routing policy that may override that stickiness). A body carrying both
    is the legitimate combined state — a user with a price policy on a
    cache-capable model — and each is ONE top-level key assignment, so
    neither may replace the other or any sibling (`model`, `messages`)."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_sse([{"choices": [{"delta": {"content": "ok"}, "index": 0}]}]),
            headers={"content-type": "text/event-stream"},
        )

    spec = _spec("openrouter", "deepseek/deepseek-chat")
    spec.supports_prompt_cache = True
    client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        openrouter_provider_preferences={"sort": "price"},
    )
    await _collect(
        client.stream(
            ChatRequest(
                model=spec,
                messages=[Message.user("hi")],
                prompt_cache_key="lineage-123",
            ),
            "sk-test",
        )
    )

    assert captured["body"]["provider"] == {"sort": "price"}
    assert captured["body"]["prompt_cache_key"] == "lineage-123"
    assert captured["body"]["model"] == "deepseek/deepseek-chat"
    assert captured["body"]["messages"]


# ---------------------------------------------------------------------------
# OpenRouter cache affinity (`ChatRequest.provider_affinity`)
# ---------------------------------------------------------------------------


def _affinity_client(
    captured: dict[str, Any],
    *,
    preferences: dict[str, Any] | None = None,
    chunks: Sequence[dict[str, Any]] | None = None,
) -> OpenAICompatClient:
    """A MockTransport client that records each request body it is handed."""

    def handler(request: httpx.Request) -> httpx.Response:
        captured.setdefault("bodies", []).append(json.loads(request.content))
        captured["body"] = captured["bodies"][-1]
        return httpx.Response(
            200,
            content=_sse(
                list(chunks)
                if chunks is not None
                else [{"choices": [{"delta": {"content": "ok"}, "index": 0}]}]
            ),
            headers={"content-type": "text/event-stream"},
        )

    return OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        openrouter_provider_preferences=preferences,
    )


def _cacheable_spec() -> ModelSpec:
    spec = _spec("openrouter", "deepseek/deepseek-v4.1-flash")
    spec.supports_prompt_cache = True
    return spec


async def test_provider_affinity_pins_the_served_display_name_verbatim() -> None:
    """The pin reaches the wire as `provider.order`, spelled exactly as served.

    VERBATIM is the contract, not an accident: OpenRouter accepts its own
    display name as an `order` entry, and slug-normalising it is wrong for 13
    of 106 providers (`Z.AI` is `z-ai`, `AtlasCloud` is `atlas-cloud`). Sending
    what was served means there is no slug table to keep in sync.
    """
    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    await _collect(
        client.stream(
            ChatRequest(
                model=_cacheable_spec(),
                messages=[Message.user("hi")],
                provider_affinity="AtlasCloud",
            ),
            "sk-test",
        )
    )
    assert captured["body"]["provider"] == {"order": ["AtlasCloud"]}


@pytest.mark.parametrize("name", ["Z.AI", "Google AI Studio", "AtlasCloud"])
async def test_provider_affinity_does_not_reshape_awkward_display_names(name: str) -> None:
    """Names with dots, spaces and internal capitals survive byte-for-byte."""
    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    await _collect(
        client.stream(
            ChatRequest(
                model=_cacheable_spec(),
                messages=[Message.user("hi")],
                provider_affinity=name,
            ),
            "sk-test",
        )
    )
    assert captured["body"]["provider"]["order"] == [name]


async def test_no_affinity_leaves_the_body_without_a_provider_key() -> None:
    """The "no opinion" invariant: an unpinned request must not grow an empty
    `provider` object, which would itself be a routing statement."""
    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    await _collect(
        client.stream(
            ChatRequest(model=_cacheable_spec(), messages=[Message.user("hi")]),
            "sk-test",
        )
    )
    assert "provider" not in captured["body"]


async def test_provider_affinity_is_ignored_without_prompt_cache_support() -> None:
    """No server-side cache means nothing to keep warm, so narrowing the host
    pool would cost availability and buy nothing."""
    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    spec = _spec("openrouter", "deepseek/deepseek-v4.1-flash")
    assert spec.supports_prompt_cache is False
    await _collect(
        client.stream(
            ChatRequest(
                model=spec,
                messages=[Message.user("hi")],
                provider_affinity="AtlasCloud",
            ),
            "sk-test",
        )
    )
    assert "provider" not in captured["body"]


async def test_provider_affinity_merges_with_non_routing_preferences() -> None:
    """A privacy/compliance preference is not a host opinion, so the two
    coexist in one `provider` object rather than one suppressing the other."""
    captured: dict[str, Any] = {}
    client = _affinity_client(captured, preferences={"zdr": True})
    await _collect(
        client.stream(
            ChatRequest(
                model=_cacheable_spec(),
                messages=[Message.user("hi")],
                provider_affinity="AtlasCloud",
            ),
            "sk-test",
        )
    )
    assert captured["body"]["provider"] == {"zdr": True, "order": ["AtlasCloud"]}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("order", ["Novita"]),
        ("only", ["Novita"]),
        ("ignore", ["Novita"]),
        ("sort", "price"),
    ],
)
async def test_user_host_preferences_suppress_the_pin_and_survive_intact(
    key: str, value: Any
) -> None:
    """The user's typed routing opinion wins outright.

    Prepending a host to their `order`, or pinning against their `sort`, would
    make the settings page describe something other than what happens. The
    session-level gate refuses to pin at all in this state; this is the wire's
    own defence in depth, so a pin arriving by any other path is still dropped.
    """
    captured: dict[str, Any] = {}
    client = _affinity_client(captured, preferences={key: value})
    await _collect(
        client.stream(
            ChatRequest(
                model=_cacheable_spec(),
                messages=[Message.user("hi")],
                provider_affinity="AtlasCloud",
            ),
            "sk-test",
        )
    )
    assert captured["body"]["provider"] == {key: value}


async def test_pin_and_prompt_cache_key_are_siblings() -> None:
    """The two cache stamps are one top-level key each; neither clobbers the
    other or the rest of the body."""
    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    await _collect(
        client.stream(
            ChatRequest(
                model=_cacheable_spec(),
                messages=[Message.user("hi")],
                prompt_cache_key="lineage-123",
                provider_affinity="AtlasCloud",
            ),
            "sk-test",
        )
    )
    assert captured["body"]["provider"] == {"order": ["AtlasCloud"]}
    assert captured["body"]["prompt_cache_key"] == "lineage-123"
    assert captured["body"]["model"] == "deepseek/deepseek-v4.1-flash"
    assert captured["body"]["messages"]


async def test_body_construction_is_isolated_from_caller_and_callee_mutation() -> None:
    """DEEPCOPY, not `dict(...)`: `max_price` nests, and the `order` list this
    feature appends must not alias the caller's configuration.

    Two directions, both previously live bugs of the same class (review round
    1, m1): a caller mutating its nested preferences after construction, and a
    consumer mutating the returned body. Neither may reach a later request.

    Asserted against `_build_body` DIRECTLY rather than through the transport,
    because a MockTransport handler reads the body back with `json.loads` — a
    fresh object graph, so mutating what the handler captured cannot reach the
    client's state and the second direction would pass vacuously.
    """
    preferences: dict[str, Any] = {"max_price": {"prompt": 1}}
    client = _affinity_client({}, preferences=preferences)
    request = ChatRequest(
        model=_cacheable_spec(),
        messages=[Message.user("hi")],
        provider_affinity="AtlasCloud",
    )
    expected = {"max_price": {"prompt": 1}, "order": ["AtlasCloud"]}

    first = client._build_body(request, scope=None)
    assert first["provider"] == expected

    # A caller mutating its own nested mapping after construction, and a
    # consumer mutating the body it was handed — the appended `order` list and
    # the nested price cap alike.
    preferences["max_price"]["prompt"] = 99
    first["provider"]["order"].append("Novita")
    first["provider"]["max_price"]["prompt"] = 77

    assert client._build_body(request, scope=None)["provider"] == expected


async def test_retired_hosts_ride_out_as_ignore_beside_the_pin() -> None:
    """Both halves of the affinity decision reach one `provider` object.

    Verified live that the two COMPOSE rather than conflict: with `order`
    naming one host and `ignore` another, the ordered host served 8/8 calls and
    the ignored one was never attempted. Sorted so the body stays byte-stable
    across turns — this object sits in front of a cached prefix.
    """
    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    await _collect(
        client.stream(
            ChatRequest(
                model=_cacheable_spec(),
                messages=[Message.user("hi")],
                provider_affinity="Wafer",
                provider_avoid=["SiliconFlow", "GMICloud"],
            ),
            "sk-test",
        )
    )
    assert captured["body"]["provider"] == {
        "order": ["Wafer"],
        "ignore": ["GMICloud", "SiliconFlow"],
    }


async def test_retired_hosts_are_sent_even_with_no_pin_held() -> None:
    """After a retirement the conversation has NO pin until another host
    serves it, and it must not be routed straight back onto the host it just
    left — so `ignore` has to outlive the `order` it replaced."""
    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    await _collect(
        client.stream(
            ChatRequest(
                model=_cacheable_spec(),
                messages=[Message.user("hi")],
                provider_avoid=["SiliconFlow"],
            ),
            "sk-test",
        )
    )
    assert captured["body"]["provider"] == {"ignore": ["SiliconFlow"]}


async def test_a_user_host_preference_suppresses_retirements_too() -> None:
    """The user's own `ignore` (or any host opinion) wins whole: merging ours
    into theirs would make their setting mean something they did not type."""
    captured: dict[str, Any] = {}
    client = _affinity_client(captured, preferences={"ignore": ["Novita"]})
    await _collect(
        client.stream(
            ChatRequest(
                model=_cacheable_spec(),
                messages=[Message.user("hi")],
                provider_affinity="Wafer",
                provider_avoid=["SiliconFlow"],
            ),
            "sk-test",
        )
    )
    assert captured["body"]["provider"] == {"ignore": ["Novita"]}


async def test_served_provider_is_reported_on_the_end_event() -> None:
    """The capture half: OpenRouter names the routed host on every chunk, and
    the terminal event carries it so a session can pin the next turn."""
    events = await _collect(
        _affinity_client(
            {},
            chunks=[
                {"id": "gen-1", "provider": "AtlasCloud", "choices": [{"delta": {}, "index": 0}]},
                {
                    "provider": "AtlasCloud",
                    "choices": [{"delta": {"content": "ok"}, "index": 0}],
                },
                {"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]},
            ],
        ).stream(
            ChatRequest(model=_cacheable_spec(), messages=[Message.user("hi")]),
            "sk-test",
        )
    )
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    assert end.served_provider == "AtlasCloud"
    # Routing identity must NOT leak into the persisted message payload: that
    # dict is native-replay and compaction substrate, not a routing hint.
    assert "provider" not in (end.provider_payload or {})


async def test_served_provider_is_none_when_the_wire_does_not_name_a_host() -> None:
    """A direct (non-aggregator) endpoint sends no `provider` field, and must
    leave the pin unset rather than inventing one."""
    events = await _collect(
        _affinity_client(
            {},
            chunks=[
                {"id": "gen-1", "choices": [{"delta": {"content": "ok"}, "index": 0}]},
                {"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]},
            ],
        ).stream(
            ChatRequest(model=_cacheable_spec(), messages=[Message.user("hi")]),
            "sk-test",
        )
    )
    assert next(e for e in events if isinstance(e, StreamEndEvent)).served_provider is None


async def test_served_model_is_reported_on_the_end_event() -> None:
    """The served SLUG, not the requested route.

    The request above names ``openrouter/deepseek/deepseek-v4.1-flash`` -- the
    route this harness asked for. What answered it is the upstream's own slug,
    and that is the only thing that can answer "which family served this?" after
    the fact. Reported on the end event because it is a fact about a completed
    request, not about acceptance.
    """
    events = await _collect(
        _affinity_client(
            {},
            chunks=[
                {
                    "id": "gen-1",
                    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    "choices": [{"delta": {"content": "ok"}, "index": 0}],
                },
                {
                    "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
                },
            ],
        ).stream(
            ChatRequest(model=_spec("openrouter", "deepseek/deepseek-v4.1-flash")),
            "sk-test",
        )
    )
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    assert end.served_model == "deepseek-ai/DeepSeek-V4.1-Flash-1017"


async def test_the_last_chunk_naming_a_served_model_wins() -> None:
    """A mid-stream host switch re-reports the slug, and the one that FINISHED
    the turn is the honest record -- first-carrier-wins would keep the host that
    only served the opening chunks."""
    events = await _collect(
        _affinity_client(
            {},
            chunks=[
                {"model": "vendor/first-host", "choices": [{"delta": {}, "index": 0}]},
                {"choices": [{"delta": {"content": "o"}, "index": 0}]},
                {"model": "vendor/second-host", "choices": [{"delta": {}, "index": 0}]},
                {"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]},
            ],
        ).stream(ChatRequest(model=_cacheable_spec(), messages=[Message.user("hi")]), "sk-test")
    )
    assert next(e for e in events if isinstance(e, StreamEndEvent)).served_model == (
        "vendor/second-host"
    )


async def test_served_model_is_none_when_the_wire_does_not_name_one() -> None:
    """No slug on the wire means None, never the requested model id: deriving it
    would answer the incident question with the thing being asked about."""
    events = await _collect(
        _affinity_client(
            {},
            chunks=[
                {"id": "gen-1", "choices": [{"delta": {"content": "ok"}, "index": 0}]},
                {"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]},
            ],
        ).stream(ChatRequest(model=_cacheable_spec(), messages=[Message.user("hi")]), "sk-test")
    )
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    assert end.served_model is None
    assert end.served_model != "deepseek/deepseek-v4.1-flash"


@pytest.mark.parametrize(
    "hostile",
    [
        "vendor/bad\x00slug",
        "vendor/line\nbreak",
        "vendor/esc\x1b[31mred",
        "x" * 129,
        "   ",
    ],
)
async def test_a_hostile_served_model_is_refused_not_recorded(hostile: str) -> None:
    """The slug is provider-controlled text that a ledger stores per call, so it
    passes the same gate as the served host: over-long, blank or
    control-character-carrying values are REFUSED rather than sanitised into a
    plausible-looking name the provider never sent."""
    events = await _collect(
        _affinity_client(
            {},
            chunks=[
                {"model": "vendor/good", "choices": [{"delta": {}, "index": 0}]},
                {"model": hostile, "choices": [{"delta": {"content": "o"}, "index": 0}]},
                {"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]},
            ],
        ).stream(ChatRequest(model=_cacheable_spec(), messages=[Message.user("hi")]), "sk-test")
    )
    # The refused value leaves the previous good slug standing: the turn WAS
    # served by whoever the earlier chunk named.
    assert next(e for e in events if isinstance(e, StreamEndEvent)).served_model == "vendor/good"


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [
        ("deepseek", "deepseek-chat"),
        ("zai", "glm-4.6"),
        ("kimi", "kimi-k2"),
        ("radient", "deepseek/deepseek-v4.1-flash"),
    ],
)
def test_a_pinned_request_rendered_for_a_non_openrouter_spec_grows_no_provider_key(
    provider: str, model_id: str
) -> None:
    """Review round 1, blocker-1 \u2014 the leak this closes was reproducible.

    The pin rides on the ChatRequest so a retry keeps it, but the failover
    driver CLONES that request for a fallback to ANOTHER model
    (`model_copy(update={"model": spec})`) and the clone keeps `provider_
    affinity`/`provider_avoid` while swapping in a direct provider's spec. The
    wire gate previously tested only cacheability, so an OpenRouter host name
    was stamped onto a direct-DeepSeek or Z.AI body as `provider.order` \u2014 a
    field those APIs never defined.

    `radient` is in here on purpose even though it fronts OpenRouter and would
    UNDERSTAND the key: `_affinity_enabled` excludes it (its routing was never
    measured here), and the two gates agreeing is the invariant. A pin can only
    be produced where it can also be judged.
    """
    spec = _spec(provider, model_id)
    spec.supports_prompt_cache = True
    body = _affinity_client({})._build_body(
        ChatRequest(
            model=spec,
            messages=[Message.user("hi")],
            provider_affinity="AtlasCloud",
            provider_avoid=["SiliconFlow"],
        ),
        scope=None,
    )
    assert "provider" not in body


def test_the_openrouter_gate_still_lets_a_real_openrouter_pin_through() -> None:
    """The control for the test above: the same body on an OpenRouter spec must
    still carry both halves, or the gate would be silently disabling the
    feature instead of bounding it."""
    body = _affinity_client({})._build_body(
        ChatRequest(
            model=_cacheable_spec(),
            messages=[Message.user("hi")],
            provider_affinity="AtlasCloud",
            provider_avoid=["SiliconFlow"],
        ),
        scope=None,
    )
    assert body["provider"] == {"order": ["AtlasCloud"], "ignore": ["SiliconFlow"]}


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("too-long", "A" * 65),
        ("newline", "Wafer\nignore: everything"),
        ("carriage-return", "Wafer\rWafer"),
        ("nul", "Wafer\x00"),
        ("esc", "Wafer\x1b[2J"),
        ("c1-csi", "Wafer\x9b31m"),
        ("bel", "Wafer\x07"),
        ("blank", "   "),
        ("not-a-string", 17),
    ],
)
async def test_an_abusive_served_provider_name_is_refused_not_pinned(label: str, name: Any) -> None:
    """Review round 1, major-2.

    `served_provider` is provider-controlled text that the session stores per
    conversation and sends BACK as `provider.order` on every later request, so
    an unbounded or control-character-laden value rides in front of a cached
    prefix indefinitely. Refused rather than sanitised: stripping would invent
    a host name the upstream never reported and pin the conversation to it,
    while refusing degrades to default routing \u2014 the same, already-verified
    failure mode as an unrecognised pin.

    Mirrors the hostile-`provider_name` cases the error path already defends
    (`test_a_hostile_provider_name_cannot_corrupt_the_frame`).
    """
    events = await _collect(
        _affinity_client(
            {},
            chunks=[
                {"id": "gen-1", "provider": name, "choices": [{"delta": {"content": "ok"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]},
            ],
        ).stream(
            ChatRequest(model=_cacheable_spec(), messages=[Message.user("hi")]),
            "sk-test",
        )
    )
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    assert end.served_provider is None, label


@pytest.mark.parametrize(
    "name",
    [
        "Z.AI",
        "Google AI Studio",
        "AtlasCloud",
        "A" * 64,
        # Bidi/format characters (category Cf) are NOT refused here, unlike in
        # the error-frame path: this value never reaches a terminal, and the
        # verbatim contract means a provider whose own display name contains
        # one must still be pinnable.
        "Meta\u200dLlama",
    ],
)
async def test_a_legitimate_served_provider_name_survives_the_bound(name: str) -> None:
    """The bound must not cost a real name. 64 characters is ~2x the longest
    entry in OpenRouter's 106-provider list, so this is headroom for a rename
    rather than a fit."""
    events = await _collect(
        _affinity_client(
            {},
            chunks=[
                {"id": "gen-1", "provider": name, "choices": [{"delta": {"content": "ok"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]},
            ],
        ).stream(
            ChatRequest(model=_cacheable_spec(), messages=[Message.user("hi")]),
            "sk-test",
        )
    )
    assert next(e for e in events if isinstance(e, StreamEndEvent)).served_provider == name


def test_client_for_spec_routes_preferences_only_to_openrouter_routed_specs() -> None:
    # `max_price` nests — the shape the deep-copy isolation asserts below need.
    prefs = {"sort": "price", "max_price": {"prompt": 1}}

    openrouter = client_for_spec(
        _spec(provider="openrouter", model_id="deepseek/deepseek-chat"),
        openrouter_provider_preferences=prefs,
    )
    assert isinstance(openrouter, OpenAICompatClient)
    assert openrouter._openrouter_provider_preferences == prefs

    # Radient fronts OpenRouter, so its named models put the same object on the
    # wire. Its `auto` route rejects any `provider` object, so there the client
    # still HOLDS the preferences but the body never carries them: a limit it
    # cannot honour (`max_price` here) is refused instead.
    named_spec = _spec(provider="radient", model_id="deepseek/deepseek-chat")
    radient = client_for_spec(named_spec, openrouter_provider_preferences=prefs)
    assert isinstance(radient, OpenAICompatClient)
    assert radient._openrouter_provider_preferences == prefs
    named_body = radient._build_body(ChatRequest(model=named_spec, messages=[Message.user("hi")]))
    assert named_body["provider"] == prefs

    auto_spec = _spec(provider="radient", model_id="auto")
    auto = client_for_spec(auto_spec, openrouter_provider_preferences=prefs)
    assert isinstance(auto, OpenAICompatClient)
    assert auto._openrouter_provider_preferences == prefs
    with pytest.raises(ProviderError, match="providers.openrouter.max_price"):
        auto._build_body(ChatRequest(model=auto_spec, messages=[Message.user("hi")]))

    # Every other compat provider must never see the key it wouldn't understand.
    kimi = client_for_spec(
        _spec(provider="kimi", model_id="kimi-k2"),
        openrouter_provider_preferences=prefs,
    )
    assert isinstance(kimi, OpenAICompatClient)
    assert kimi._openrouter_provider_preferences is None

    # The constructor copies the mapping: mutating the caller's dict afterwards
    # must not leak into later request bodies. DEEP copy — the object nests
    # (`max_price` is a mapping), and a shallow `dict(...)` shared that inner
    # dict, so a caller mutating its own price cap reached later bodies
    # (review round 1, m1).
    prefs["sort"] = "latency"
    assert openrouter._openrouter_provider_preferences == {
        "sort": "price",
        "max_price": {"prompt": 1},
    }
    prefs["max_price"]["prompt"] = 99
    # Pyright cannot narrow the attribute away from None through the `==`
    # compares above, so bind and assert non-None before subscripting it.
    stored = openrouter._openrouter_provider_preferences
    assert stored is not None
    assert stored["max_price"] == {"prompt": 1}


async def _wire_bodies_with_preferences(
    spec: ModelSpec, preferences: dict[str, Any]
) -> tuple[list[dict[str, Any]], ProviderError | None]:
    """Stream once through the client ``client_for_spec`` builds; return what was sent."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=_sse([{"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}]),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = client_for_spec(
            spec, http_client=http, openrouter_provider_preferences=preferences
        )
        try:
            await _collect(
                client.stream(ChatRequest(model=spec, messages=[Message.user("hi")]), "sk-test")
            )
        except ProviderError as error:
            return bodies, error
    return bodies, None


_EVERY_PROVIDER_PREFERENCE: dict[str, Any] = {
    "sort": "throughput",
    "order": ["Azure"],
    "only": ["Azure"],
    "ignore": ["DeepInfra"],
    "data_collection": "deny",
    "quantizations": ["fp8"],
    "allow_fallbacks": False,
    "require_parameters": True,
    "zdr": True,
    "enforce_distillable_text": True,
    "max_price": {"prompt": 1},
    "preferred_min_throughput": 50,
    "preferred_max_latency": 3,
}


@pytest.mark.parametrize("provider", ["radient", "radient-key"])
@pytest.mark.parametrize(
    "preferences",
    [
        {"sort": "throughput"},
        {"order": ["Azure"]},
        {"allow_fallbacks": False},
        {"data_collection": "allow"},
        {"preferred_min_throughput": 50},
        {"preferred_max_latency": 3},
        {"sort": "price", "order": ["Azure"], "preferred_max_latency": 3},
    ],
)
async def test_radient_auto_is_sent_no_routing_hints(
    provider: str, preferences: dict[str, Any]
) -> None:
    """Radient's ``auto`` answers 400 to any non-empty ``provider`` object."""
    bodies, error = await _wire_bodies_with_preferences(_spec(provider, "auto"), preferences)
    assert error is None
    assert len(bodies) == 1
    assert "provider" not in bodies[0]


@pytest.mark.parametrize("provider", ["radient", "radient-key"])
@pytest.mark.parametrize(
    ("preferences", "named"),
    [
        ({"zdr": True}, ["zdr"]),
        ({"data_collection": "deny"}, ["data_collection"]),
        ({"only": ["Azure"]}, ["only"]),
        ({"ignore": ["DeepInfra"]}, ["ignore"]),
        ({"max_price": {"prompt": 1}}, ["max_price"]),
        ({"quantizations": ["fp8"]}, ["quantizations"]),
        ({"require_parameters": True}, ["require_parameters"]),
        ({"enforce_distillable_text": True}, ["enforce_distillable_text"]),
        ({"a_future_setting": 1}, ["a_future_setting"]),
        # Neither limits anything alone; together they mean the same as `only`.
        ({"order": ["Azure"], "allow_fallbacks": False}, ["allow_fallbacks", "order"]),
        ({"sort": "price", "zdr": True, "max_price": {"prompt": 1}}, ["max_price", "zdr"]),
    ],
)
async def test_radient_auto_refuses_a_limit_it_cannot_honour(
    provider: str, preferences: dict[str, Any], named: list[str]
) -> None:
    """A dropped limit is invisible, so nothing is sent and the setting is named."""
    bodies, error = await _wire_bodies_with_preferences(_spec(provider, "auto"), preferences)
    assert bodies == []
    assert error is not None
    assert (error.kind, error.retryable, error.request_sent) == ("request", False, False)
    assert not error.fail_closed
    assert re.findall(r"providers\.openrouter\.(\w+)", str(error)) == named
    assert "/model" in str(error) and "/settings" in str(error)


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [
        ("radient", "anthropic/claude-sonnet-5.5"),
        ("radient-key", "deepseek/deepseek-chat"),
        ("openrouter", "deepseek/deepseek-chat"),
        ("openrouter", "openrouter/auto"),
        ("openrouter", "auto"),
    ],
)
async def test_every_other_route_still_sends_the_whole_preference_object(
    provider: str, model_id: str
) -> None:
    bodies, error = await _wire_bodies_with_preferences(
        _spec(provider, model_id), _EVERY_PROVIDER_PREFERENCE
    )
    assert error is None
    assert [body["provider"] for body in bodies] == [_EVERY_PROVIDER_PREFERENCE]


@pytest.mark.parametrize(
    "base,provider,model,count,expected,tier",
    [
        ("https://api.openai.com/v1", "openai", "gpt-6-astra", 300_000, True, "unknown"),
        ("https://api.openai.com/v1", "openai-api-key", "gpt-6-astra", 272_000, False, "unknown"),
        ("https://gateway.example/v1", "openai", "gpt-6-astra", 300_000, False, None),
        ("https://api.openai.com/v1", "openai", "gpt-6-astra-mini", 300_000, False, "unknown"),
        ("https://api.openai.com/v1", "openrouter", "gpt-6-astra", 300_000, False, None),
    ],
)
async def test_compat_stream_stamps_only_qualified_real_endpoint(
    base, provider, model, count, expected, tier
) -> None:
    body = _sse([{"choices": [], "usage": {"prompt_tokens": count, "completion_tokens": 1}}])
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient(base, http_client=http, openai_api="chat_completions")
        request = ChatRequest(
            model=_spec(provider=provider).model_copy(update={"model_id": model}),
            messages=[Message.user("synthetic")],
        )
        events = await _collect(client.stream(request, "synthetic"))
    usage = next(event.usage for event in events if isinstance(event, StreamUsageEvent))
    assert usage.openai_long_context is expected
    assert usage.openai_service_tier == tier
    assert ("openai_long_context" in usage.model_dump()) is expected


@pytest.mark.parametrize(
    ("raw", "known"),
    [
        ({"input_tokens": 12}, False),
        ({"output_tokens": 7}, False),
        ({"input_tokens": 0, "output_tokens": 0}, True),
    ],
)
async def test_evaluation_prices_only_complete_responses_usage(
    raw: dict[str, Any], known: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.evaluation.runner.provider_client import _usage_from
    from local_operator.model import configure

    monkeypatch.setattr(configure, "refresh_model_info_background", lambda *_: None)
    # This matrix isolates token-count presence; the terminal tier is known.
    body = _sse(
        [
            {
                "type": "response.completed",
                "response": {"output": [], "usage": raw, "service_tier": "default"},
            }
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        spec = _spec(provider="openai").model_copy(
            update={"model_id": "gpt-6-astra", "supports_responses_api": True}
        )
        events = await _collect(
            client.stream(ChatRequest(model=spec, messages=[Message.user("hi")]), "synthetic")
        )
    usage = next(event.usage for event in events if isinstance(event, StreamUsageEvent))
    _, _, cost_known = _usage_from(
        usage, requested_provider="openai", requested_model_id="gpt-6-astra"
    )
    assert cost_known is known


@pytest.mark.parametrize(
    ("tier", "known", "micros"),
    [
        (None, False, 0),
        ("default", True, 1_500_000),
        ("priority", True, 3_000_000),
        ("ultrafast", False, 0),
    ],
)
async def test_evaluation_responses_uses_terminal_service_tier(
    tier: str | None, known: bool, micros: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.evaluation.runner.provider_client import _usage_from
    from local_operator.model import configure

    monkeypatch.setattr(configure, "refresh_model_info_background", lambda *_: None)
    response: dict[str, Any] = {
        "output": [],
        "usage": {"input_tokens": 100_000, "output_tokens": 10_000},
    }
    if tier is not None:
        response["service_tier"] = tier
    body = _sse(
        [
            {"type": "response.created", "response": {"service_tier": "priority"}},
            {"type": "response.completed", "response": response},
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        spec = _spec(provider="openai").model_copy(
            update={"model_id": "gpt-6-astra", "supports_responses_api": True}
        )
        events = await _collect(
            client.stream(ChatRequest(model=spec, messages=[Message.user("hi")]), "synthetic")
        )
    usage = next(event.usage for event in events if isinstance(event, StreamUsageEvent))
    _, actual, cost_known = _usage_from(
        usage, requested_provider="openai", requested_model_id="gpt-6-astra"
    )
    assert cost_known is known
    assert actual == micros


@pytest.mark.parametrize("model_id", ["gpt-7-synthetic", "gpt-4.1", "gpt-4o", "o3"])
async def test_future_openai_response_tier_is_not_silently_legacy(model_id: str) -> None:
    # Project-level Fast also applies to documented older models; neither
    # those nor future models may silently infer an absent terminal tier.
    body = _sse(
        [
            {
                "type": "response.completed",
                "response": {"output": [], "usage": {"input_tokens": 1, "output_tokens": 1}},
            }
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        spec = _spec(provider="openai").model_copy(
            update={"model_id": model_id, "supports_responses_api": True}
        )
        events = await _collect(
            client.stream(ChatRequest(model=spec, messages=[Message.user("hi")]), "synthetic")
        )
    usage = next(event.usage for event in events if isinstance(event, StreamUsageEvent))
    assert usage.openai_service_tier == "unknown"


@pytest.mark.parametrize(("input_tokens", "known"), [(271_999, True), (272_000, False)])
async def test_old_fast_tier_unquoted_boundary_is_unknown(
    input_tokens: int, known: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.evaluation.runner.provider_client import _usage_from
    from local_operator.model import configure
    from local_operator.model.registry import ModelInfo

    model = ModelInfo(
        id="gpt-5.5",
        name="synthetic",
        description="synthetic",
        input_price=5,
        output_price=30,
        cache_reads_price=0.5,
    )
    monkeypatch.setattr(configure, "resolve_model_info_paint", lambda *_: (model, True))
    body = _sse(
        [
            {
                "type": "response.completed",
                "response": {
                    "output": [],
                    "service_tier": "priority",
                    "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                },
            }
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        spec = _spec("openai", "gpt-5.5").model_copy(update={"supports_responses_api": True})
        events = await _collect(
            client.stream(ChatRequest(model=spec, messages=[Message.user("hi")]), "synthetic")
        )
    usage = next(event.usage for event in events if isinstance(event, StreamUsageEvent))
    _, _, cost_known = _usage_from(usage, requested_provider="openai", requested_model_id="gpt-5.5")
    assert cost_known is known


async def test_public_responses_stream_stamps_long_context_receipt() -> None:
    body = _sse(
        [
            {
                "type": "response.completed",
                "response": {"output": [], "usage": {"input_tokens": 300_000, "output_tokens": 1}},
            }
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as http:
        client = OpenAICompatClient("https://api.openai.com/v1", http_client=http)
        spec = _spec(provider="openai").model_copy(
            update={"model_id": "gpt-6-astra", "supports_responses_api": True}
        )
        events = await _collect(
            client.stream(
                ChatRequest(model=spec, messages=[Message.user("synthetic")]), "synthetic"
            )
        )
    usage = next(event.usage for event in events if isinstance(event, StreamUsageEvent))
    assert usage.openai_long_context is True


async def test_anthropic_usage_parses_cache_creation_ttl_split() -> None:
    """``usage.cache_creation`` splits the write count by TTL; both slices land
    on the Usage event and the sum still equals ``cache_write_tokens``."""
    body = _sse(
        [
            {
                "type": "message_start",
                "message": {
                    "usage": {
                        "input_tokens": 10,
                        "cache_read_input_tokens": 1_800,
                        "cache_creation_input_tokens": 248,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": 148,
                            "ephemeral_1h_input_tokens": 100,
                        },
                    }
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
            {"type": "content_block_delta", "index": 0, "delta": {"text": "ok"}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    client = AnthropicClient(http_client=httpx.AsyncClient(transport=transport))
    events = await _collect(
        client.stream(
            ChatRequest(model=_spec(provider="anthropic"), messages=[Message.user("hi")]), "sk-ant"
        )
    )
    usage = [e for e in events if isinstance(e, StreamEndEvent)][-1].usage
    assert usage is not None
    assert usage.cache_write_tokens == 248
    assert usage.cache_write_5m_tokens == 148
    assert usage.cache_write_1h_tokens == 100
    assert usage.cache_write_5m_tokens + usage.cache_write_1h_tokens == usage.cache_write_tokens
    assert usage.context_tokens == 10 + 1_800 + 248

    # Price the actual adapter receipt through both direct and persisted-call
    # paths: the 1h subset must not disappear between parsing and accounting.
    from local_operator.analytics.model import CallSnapshot, price_snapshot
    from local_operator.model import configure
    from local_operator.model.registry import ModelInfo

    info = ModelInfo(
        id="synthetic",
        name="synthetic",
        description="",
        input_price=10,
        output_price=50,
        cache_reads_price=1,
        cache_writes_price=12.5,
    )
    expected = (10 * 10 + 1800 * 1 + 148 * 12.5 + 100 * 20) / 1_000_000
    assert configure.cost_for_usage("anthropic", info, usage) == pytest.approx(expected)
    snapshot = CallSnapshot(
        ts_ms=1,
        session_id="synthetic",
        provider="anthropic",
        model_id="synthetic",
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        cache_write_1h_tokens=usage.cache_write_1h_tokens,
        reasoning_tokens=0,
        context_tokens=usage.context_tokens,
    )
    from unittest.mock import patch

    with patch.object(configure, "resolve_model_info", return_value=info):
        assert price_snapshot(snapshot) == (round(expected * 1_000_000), True)


async def test_anthropic_usage_without_cache_creation_object_leaves_split_zero() -> None:
    """Older API versions omit the object; the split must read 0, not raise."""
    body = _sse(
        [
            {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 5, "cache_creation_input_tokens": 40}},
            },
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        ]
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "text/event-stream"}
        )
    )
    client = AnthropicClient(http_client=httpx.AsyncClient(transport=transport))
    events = await _collect(
        client.stream(
            ChatRequest(model=_spec(provider="anthropic"), messages=[Message.user("hi")]), "sk-ant"
        )
    )
    usage = [e for e in events if isinstance(e, StreamEndEvent)][-1].usage
    assert usage is not None
    assert usage.cache_write_tokens == 40
    assert usage.cache_write_5m_tokens == 0
    assert usage.cache_write_1h_tokens == 0


# --- output-cap clamp -------------------------------------------------------
#
# Regression cover for the muse-spark 400: a listing that advertises 0.9 of the
# window as its completion cap reserves that much input capacity at admission,
# so the request overflows the window before a token is generated. See
# ``_effective_max_tokens``.

#: The wire key each client spells the output cap with. The Responses body and
#: the chat/completions body differ, and Google nests its own under
#: ``generationConfig`` (already unwrapped by ``_bodies``).
MAX_TOKEN_KEYS = [
    ("openai-completions", "max_tokens"),
    ("openai-responses", "max_output_tokens"),
    ("anthropic", "max_tokens"),
    ("google", "maxOutputTokens"),
]


def _muse_spark_spec() -> ModelSpec:
    """The real muse-spark shape: 1M window, 943718 advertised output cap."""
    return ModelSpec(
        provider="openrouter",
        model_id="meta/muse-spark-1.3",
        context_window=1_048_576,
        max_output_tokens=943_718,
    )


def _sonnet_spec() -> ModelSpec:
    """Claude Sonnet's real shape — the model round 1 silently truncated."""
    return ModelSpec(
        provider="anthropic",
        model_id="claude-sonnet-4-5",
        context_window=200_000,
        max_output_tokens=64_000,
    )


def _prose(tokens: int, *, non_ascii: bool = False) -> str:
    """About ``tokens`` tokens of ordinary prose (~4 chars/token).

    Realistic content matters here: the round-1 defect was invisible precisely
    because every test used a 2-token prompt or a 6x-window one, never the
    ordinary middle where real sessions spend their time.
    """
    chunk = "The quick brown fox jumps over the lazy dog. "
    if non_ascii:
        # One curly apostrophe per chunk. Under a byte-length bound this single
        # character multiplied the whole block's charge by 4; the output budget
        # must not depend on it.
        chunk = chunk.replace("dog.", "dog\u2019s.")
    return chunk * max(1, tokens * 4 // len(chunk))


@pytest.mark.parametrize("wire,key", MAX_TOKEN_KEYS)
def test_output_cap_clamped_so_prompt_plus_output_fits_window(wire: str, key: str) -> None:
    """The reported 400: 943718 of reserved output against a 1M window left only
    ~104k of prompt, and a real session died at ~113k of input. Every wire must
    now ask for an amount that fits BESIDE the prompt it is sending."""
    spec = _muse_spark_spec()
    # ~113k tokens of prompt — the size the real session failed at.
    request = ChatRequest(model=spec, messages=[Message.user("word " * 120_000)])

    body = _bodies(request)[wire]

    assert body[key] < spec.max_output_tokens
    # The whole point: admission counts prompt + max_tokens against the window.
    assert body[key] + len("word " * 120_000) // 4 < spec.context_window


@pytest.mark.parametrize("wire,key", MAX_TOKEN_KEYS)
@pytest.mark.parametrize("prompt_tokens", [2, 12_000, 30_000, 48_000])
def test_the_policy_ceiling_survives_the_clamp_at_every_occupancy(
    wire: str, key: str, prompt_tokens: int
) -> None:
    """A healthy session asks for the bound the contract NAMED, unshaved, at
    every occupancy real sessions actually occupy -- not just against a 2-token
    prompt.

    This is the test that let the round-1 defect ship: it made this exact claim
    against ``Message.user("hi")``, the one input where a 4-18x over-estimate
    cannot bite. At 48,000 tokens (24% of Sonnet's window) the previous revision
    sent 512 instead of a usable ask and truncated a real answer mid-sentence.

    What it protects is unchanged -- that the clamp does not shave a healthy ask
    below the bound the request contract named -- and the bound it names is now
    the contract's, not the spec's raw capability. For this spec the two coincide
    at 64,000, because a published ceiling BELOW the policy is a real provider
    limit and the narrowing direction keeps it.
    """
    spec = _sonnet_spec()
    request = ChatRequest(model=spec, messages=[Message.user(_prose(prompt_tokens))])

    assert request.max_tokens == spec.max_output_tokens
    assert _bodies(request)[wire][key] == request.max_tokens


@pytest.mark.parametrize("wire,key", MAX_TOKEN_KEYS)
def test_an_explicitly_named_ask_above_the_policy_is_honoured(wire: str, key: str) -> None:
    """The policy is a DEFAULT, not a hard cap: a caller that names its own
    larger budget gets it, which is the escape hatch a host raising the bound
    for one model or workflow uses."""
    spec = _sonnet_spec()
    request = ChatRequest(
        model=spec, messages=[Message.user("hi")], max_tokens=spec.max_output_tokens
    )

    assert _bodies(request)[wire][key] == spec.max_output_tokens


@pytest.mark.parametrize("wire,key", MAX_TOKEN_KEYS)
def test_output_budget_does_not_depend_on_non_ascii_characters(wire: str, key: str) -> None:
    """An identical prompt must not lose its output budget because it contains a
    curly apostrophe.

    A byte-length bound charges ``4 * len(text)`` for any block that is not
    ``str.isascii()``, so one ``\u2019`` — or an em dash, an emoji, an accented
    name, any non-English text — used to cut the same conversation's budget from
    64,000 to 512. The two asks must now agree, and the figure they agree on is
    the contract's fill for this spec (its published 64,000, below the policy
    ceiling, which the narrowing direction keeps).
    """
    spec = _sonnet_spec()
    ascii_request = ChatRequest(model=spec, messages=[Message.user(_prose(30_000))])
    unicode_request = ChatRequest(
        model=spec, messages=[Message.user(_prose(30_000, non_ascii=True))]
    )

    assert ascii_request.max_tokens == unicode_request.max_tokens == spec.max_output_tokens
    assert (
        _bodies(ascii_request)[wire][key]
        == _bodies(unicode_request)[wire][key]
        == ascii_request.max_tokens
    )


@pytest.mark.parametrize("wire,key", MAX_TOKEN_KEYS)
def test_explicit_small_max_tokens_is_still_honoured(wire: str, key: str) -> None:
    """``Session.ERRAND_MAX_TOKENS`` (1024, auto-naming) is a DELIBERATE ceiling.
    The clamp lowers an ask that does not fit; it must never raise one that
    does, or a title errand would start billing a full-window completion."""
    spec = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-5",
        context_window=1_000_000,
        max_output_tokens=128_000,
    )
    request = ChatRequest(model=spec, messages=[Message.user(_prose(30_000))], max_tokens=1024)

    assert _bodies(request)[wire][key] == 1024


@pytest.mark.parametrize("wire,key", MAX_TOKEN_KEYS)
def test_a_prompt_too_large_to_answer_is_refused_not_truncated(wire: str, key: str) -> None:
    """When the window cannot fund a usable reply the request is REFUSED.

    Sending a tiny cap anyway is the one outcome worse than the overflow this
    fixes: reasoning tokens are billed against the same budget (``grok-4.6``
    spent 689 of them thinking at a 512 cap and emitted no text at all), and
    ``harness/loop.py`` only retries a COMPLETELY silent truncation, so a partial
    answer is accepted with no notice. The user previously got a legible HTTP
    400 here and must still get something they can see.
    """
    spec = ModelSpec(
        provider="openrouter",
        model_id="tiny",
        context_window=10_000,
        max_output_tokens=8_000,
    )
    request = ChatRequest(model=spec, messages=[Message.user(_prose(20_000))])

    with pytest.raises(ProviderError) as excinfo:
        _bodies(request)[wire]

    # The message has to name the numbers that made it impossible, or it is just
    # another opaque failure.
    assert "too large" in str(excinfo.value)
    assert excinfo.value.kind == "request"


def test_the_clamp_still_lowers_an_overflowing_ask_before_refusing() -> None:
    """Between "fits untouched" and "cannot be answered" there is a real middle
    where the ask is reduced and the turn proceeds — the muse-spark case itself.
    Without this the refusal above could pass while the clamp did nothing."""
    spec = _muse_spark_spec()
    request = ChatRequest(model=spec, messages=[Message.user(_prose(400_000))])

    sent = _bodies(request)["openai-completions"]["max_tokens"]

    assert MIN_OUTPUT_TOKENS <= sent < spec.max_output_tokens


def test_system_blocks_and_tools_are_charged_against_the_window() -> None:
    """The reported 400 itemised **10,400 tokens of tool input** separately, so
    tools are a real term. A clamp that counted only ``messages`` would leave
    exactly that much of the overflow in place.

    The window and the ask are both narrowed deliberately. The ask is a model's
    own published 16,384 -- the policy's narrowing arm, and a real shape -- since
    the charge has to be visible against a modest ask: at 160k against a
    ~125k-token prompt the bare request still gets its full 16,384 while the one
    carrying the tool schema and system block does not, which is exactly the
    charge this pins. (Against the policy's own 131,072 the bare request would be
    shaved at that window too, and the test would pin nothing.)
    """
    spec = _muse_spark_spec().model_copy(
        update={"context_window": 160_000, "max_output_tokens": 16_384}
    )
    tool = AgentTool(
        name="write",
        description="x" * 40_000,
        parameters={"type": "object", "properties": {"content": {"type": "string"}}},
        execute=lambda ctx, **kw: ToolResult(),  # type: ignore[arg-type,return-value]
    )
    messages = [Message.user("word " * 100_000)]

    bare = _bodies(ChatRequest(model=spec, messages=messages))["openai-completions"]
    with_extras = _bodies(
        ChatRequest(
            model=spec,
            messages=messages,
            system_blocks=["s" * 40_000],
            tools=[tool],
        )
    )["openai-completions"]

    assert bare["max_tokens"] == spec.max_output_tokens
    assert with_extras["max_tokens"] < bare["max_tokens"]


def test_a_spec_with_no_published_cap_is_still_bounded() -> None:
    """``max_output_tokens=0`` is "no data", not "unlimited".

    This test used to assert the opposite -- that such a spec left the key off
    the wire entirely -- on the argument that capping a model nobody had
    published a limit for is worse than sending nothing. That was the wrong
    reading of the one state where it matters: the absence of a published limit
    is now filled by the policy ceiling instead.

    What is asserted is the bound, not a particular number: this spec's window is
    100,000, so the clamp legitimately lowers the 131,072 fill to what the window
    can fund. The omit-the-key arm is still pinned below, through the one input
    that can still reach it.
    """
    spec = ModelSpec(
        provider="openrouter", model_id="x", context_window=100_000, max_output_tokens=0
    )

    bounded = _bodies(ChatRequest(model=spec, messages=[Message.user("hi")]))
    assert 0 < bounded["openai-completions"]["max_tokens"] <= DEFAULT_TURN_OUTPUT_TOKENS
    assert 0 < bounded["openai-responses"]["max_output_tokens"] <= DEFAULT_TURN_OUTPUT_TOKENS
    assert 0 < bounded["google"]["maxOutputTokens"] <= DEFAULT_TURN_OUTPUT_TOKENS

    # The wire's "no cap of ours" arm survives for a request assembled WITHOUT
    # the validator -- ``model_construct`` is the only way to reach it now, since
    # the contract fills every constructed request and ``max_tokens`` is ``ge=1``.
    # Pinned here because the four body builders still have to agree about an
    # absent ask, and that agreement is what the old test was really protecting.
    hand_assembled = ChatRequest.model_construct(model=spec, messages=[Message.user("hi")])
    omitted = _bodies(hand_assembled)
    assert "max_tokens" not in omitted["openai-completions"]
    assert "max_output_tokens" not in omitted["openai-responses"]
    assert "maxOutputTokens" not in omitted["google"]


# --- the clamp's safety properties, not just its arithmetic --------------------
#
# Round-2 review mutation-tested the previous set and found it ONE-SIDED: raising
# the slope failed 12 tests, but emptying the table entirely — which is the
# aggregator bug made global, and re-opens the HTTP 400 — left all 766 provider
# tests green. Downward mutations are the dangerous direction, so these pin the
# floor, the family keying, the hinted path (previously untested altogether) and
# the compaction interaction.


def _tool(name: str = "t", schema_chars: int = 1_500) -> AgentTool:
    """A tool whose schema is bulky enough to move a token estimate."""
    return AgentTool(
        name=name,
        description="d" * schema_chars,
        parameters={"type": "object"},
        execute=lambda ctx, **kw: ToolResult(),  # type: ignore[arg-type,return-value]
    )


def test_context_tokens_hint_is_used_whole_and_not_re_padded() -> None:
    """``Usage.context_tokens`` already covers system blocks and tool schemas, so
    adding a locally-estimated prefix on top double-counts it.

    Measured at ~21.8k phantom tokens with this repo's default tool set (R7).
    The same hint must therefore produce the same budget no matter how large the
    prefix is — the hint already contains it.
    """
    spec = _sonnet_spec()
    bare = ChatRequest(
        model=spec,
        messages=[Message.user("hi")],
        context_tokens_hint=100_000,
        context_tokens_hint_model=f"{spec.provider}/{spec.model_id}",
    )
    padded = ChatRequest(
        model=spec,
        messages=[Message.user("hi")],
        system_blocks=["s" * 20_000],
        tools=[_tool(f"t{i}") for i in range(15)],
        context_tokens_hint=100_000,
        context_tokens_hint_model=f"{spec.provider}/{spec.model_id}",
    )

    assert _estimated_prompt_tokens(bare) == (100_000, 100_000)
    assert _estimated_prompt_tokens(padded) == _estimated_prompt_tokens(bare)


def test_the_refusal_never_pre_empts_compaction() -> None:
    """The invariant that keeps a recoverable session recoverable.

    The refusal must not fire below the compaction trigger, or the turn dies
    non-retryably on a session that would have compacted at the next boundary and
    continued. Asserted against the real ``resolve_threshold_tokens`` rather than
    a copied constant, and across tool counts, because it was a tool-scaled
    over-estimate that broke this (R8).
    """
    settings = CompactionSettings()
    # Starts at 8,000 deliberately. The previous range began at 64,000 — exactly
    # where the old constant reserve started holding — so the failing band was
    # never entered and the test passed while every 8k model was bricked.
    for window in (8_000, 8_192, 16_385, 32_768, 40_960, 64_000, 128_000, 200_000, 1_000_000):
        spec = ModelSpec(
            provider="anthropic",
            model_id="claude-sonnet-4-5",
            context_window=window,
            max_output_tokens=min(64_000, window // 2),
        )
        trigger = resolve_threshold_tokens(window, settings)
        for tool_count in (0, 10, 30):
            request = ChatRequest(
                model=spec,
                messages=[Message.user("hi")],
                tools=[_tool(f"t{i}") for i in range(tool_count)],
                # A session sitting exactly ON its compaction trigger is the last
                # moment compaction can still save it; it must not be refused.
                context_tokens_hint=trigger,
                context_tokens_hint_model=f"{spec.provider}/{spec.model_id}",
            )
            _effective_max_tokens(request)  # must not raise


def test_the_compaction_summarizer_is_never_refused() -> None:
    """``Session._one_shot_complete`` sends the transcript with
    ``context_tokens_hint=0``, so it takes the estimated branch.

    If that path can refuse, the one remedy the refusal's own message names
    cannot run and the session is wedged with no in-session recovery — strictly
    worse than the HTTP 400 this PR set out to fix. Measured before the fix: a
    200k Anthropic model past ~135k local tokens could not compact.
    """
    spec = _sonnet_spec()
    for local_tokens in (90_000, 135_000, 180_000):
        request = ChatRequest(
            model=spec,
            messages=[Message.user(_prose(local_tokens))],
            context_tokens_hint=0,
        )
        assert _effective_max_tokens(request) >= _output_reserve_tokens(spec.context_window)

    # Small windows too: the summarizer is refused there for the same reason a
    # turn is, and `/compact` is the remedy the refusal's own message names.
    for window in (8_192, 16_385, 32_768):
        small = ModelSpec(
            provider="openai",
            model_id="gpt-4",
            context_window=window,
            max_output_tokens=window // 2,
        )
        trigger = resolve_threshold_tokens(window, CompactionSettings())
        request = ChatRequest(
            model=small,
            messages=[Message.user(_prose(int(trigger * 0.9)))],
            context_tokens_hint=0,
        )
        assert _effective_max_tokens(request) > 0


def test_a_hint_larger_than_the_window_is_not_believed() -> None:
    """A stale hint must not refuse a session whose real context fits.

    Reachable two ways, both reproduced by reviewers: ``Session.set_model``
    swaps to a smaller-window model without clearing the hint (a ``/model``
    down-switch), and the failover clone keeps the primary's hint while moving
    to a smaller fallback spec. The hint cannot be describing THIS request, so
    the local estimate is the only honest figure (R10).
    """
    spec = ModelSpec(
        provider="anthropic",
        model_id="claude-opus-4.1",
        context_window=200_000,
        max_output_tokens=32_000,
    )
    request = ChatRequest(model=spec, messages=[Message.user("hi")], context_tokens_hint=600_000)

    # The contract's fill, which for THIS spec is its published 32,000: the
    # policy ceiling (131,072) is larger, so the provider limit wins in the
    # narrowing direction. The point of this test is that the stale hint neither
    # refuses the request nor inflates the ask above what the contract named.
    assert _effective_max_tokens(request) == request.max_tokens == spec.max_output_tokens


@pytest.mark.parametrize(
    "provider,model_id",
    [
        ("anthropic", "claude-sonnet-4-5"),
        ("openrouter", "anthropic/claude-sonnet-4.5"),
        ("radient", "anthropic/claude-opus-4.1"),
    ],
)
def test_claude_gets_its_measured_slope_on_every_route(provider: str, model_id: str) -> None:
    """The ratio belongs to the TOKENIZER, so the route must not change it.

    Keying on ``ModelSpec.provider`` gave every aggregator-served Claude a
    different number than the same model served directly, re-opening the original
    400 on the exact provider this bug was reported against (R9). ``openrouter``
    and ``radient`` are real registry ids. The value is uniform today; what this
    pins is that the ROUTE cannot change it.
    """
    assert _estimate_slope(ModelSpec(provider=provider, model_id=model_id)) == (
        DEFAULT_ESTIMATE_SLOPE
    )


def test_an_unknown_family_fails_safe_rather_than_cheap() -> None:
    """The slope must stay above every ratio actually measured.

    Under-estimating re-opens the HTTP 400, and the refusal cannot catch it
    because that fires on OVER-estimation. Live measurement puts Claude at
    1.10-1.16 and the cross-family spread at 1.005-1.18, so the floor asserted
    here is what keeps a future tuning pass from drifting under the evidence.
    """
    slope = _estimate_slope(ModelSpec(provider="xai", model_id="grok-4.6"))

    assert slope == DEFAULT_ESTIMATE_SLOPE
    # The floor is the point: a default that drifts down re-opens the bug, and
    # every previous test stayed green while it did exactly that.
    assert slope >= 1.25


def test_the_ask_stays_admissible_for_an_expensive_tokenizer() -> None:
    """The end-to-end property the slope exists for, stated as admission.

    A Claude prompt whose real cost is ~1.9x the local estimate must still leave
    ``prompt + max_tokens`` inside the window. This is the assertion that fails
    when the slope table is emptied — the mutation the previous suite could not
    detect.
    """
    spec = _sonnet_spec()
    request = ChatRequest(model=spec, messages=[Message.user(_prose(90_000))])

    sent = _bodies(request)["anthropic"]["max_tokens"]

    # Measured, not the nominal size asked for: `_prose` targets a character
    # count and the tokenizer decides the rest, so pinning the assertion to the
    # request's own estimate is what keeps this about admission.
    _, measured = _estimated_prompt_tokens(request)
    real_prompt = measured * 1.2  # above every live-measured Claude ratio (1.10-1.16)
    assert real_prompt + sent <= spec.context_window


# --- small windows and the healthy-session ask --------------------------------
#
# Round-3 review and QA both found the same two defects, and both were invisible
# to the suite because its smallest window under test was 10,000 and used only to
# assert that a refusal SHOULD fire. Nothing asserted that an ordinary prompt on a
# small window ADMITS, and nothing checked what the ask becomes once the measured
# figure has proved a session healthy.


@pytest.mark.parametrize("window", [8_000, 8_192, 16_385, 32_768])
def test_a_small_prompt_on_a_small_window_still_admits(window: int) -> None:
    """An 8k model must serve ``"hi"``.

    ``MIN_OUTPUT_TOKENS + OUTPUT_CLAMP_SAFETY_MARGIN`` is 8192, so a constant
    reserve consumed the ENTIRE window of ``gpt-4`` and ``moonshot-v1-8k`` and
    refused every request to them — a one-token prompt included, with 8,185
    tokens of real headroom. 7 bundled registry rows and 12 live OpenRouter rows
    sit at or below 8,192.
    """
    spec = ModelSpec(
        provider="openai", model_id="gpt-4", context_window=window, max_output_tokens=window
    )
    request = ChatRequest(model=spec, messages=[Message.user("hi")])

    assert _effective_max_tokens(request) > 0


@pytest.mark.parametrize("window", [1_000, 8_192, 32_768, 40_960, 200_000, 2_000_000])
def test_the_reserve_stays_inside_the_compaction_headroom_at_every_window(window: int) -> None:
    """The ordering that keeps a recoverable session recoverable, as ALGEBRA.

    The refusal point and the compaction trigger must keep a fixed order at every
    window size. A constant reserve against a fractional trigger cannot: it held
    above ~41k and inverted below, which is the same wedge the round-2 review
    found, relocated one window-band lower. Expressing the reserve in the
    trigger's own shape makes the ordering true by construction — so this asserts
    it across four orders of magnitude rather than over a lucky range.
    """
    settings = CompactionSettings()

    refusal_point = window - _output_reserve_tokens(window, settings)

    assert refusal_point > resolve_threshold_tokens(window, settings)


def test_the_reserve_tracks_a_raised_compaction_threshold() -> None:
    """``threshold_percent`` is user-configurable, so a hardcoded fraction would
    silently re-invert for anyone who raises it. The reserve is derived from the
    caller's own settings for that reason."""
    aggressive = CompactionSettings(threshold_percent=0.95)

    window = 200_000
    refusal_point = window - _output_reserve_tokens(window, aggressive)

    assert refusal_point > resolve_threshold_tokens(window, aggressive)


@pytest.mark.parametrize("occupancy", [0.25, 0.41, 0.50])
def test_a_healthy_session_keeps_its_full_ask_without_a_hint(occupancy: float) -> None:
    """The hint-less path must not be quietly capped at the reserve.

    Flooring at ``MIN_OUTPUT_TOKENS`` once the measurement proved a session
    healthy was round-1's truncation defect by another route: at 50% occupancy a
    Sonnet first call asked for 4,096 with ~95k tokens of real headroom and
    returned an answer cut mid-word with ``finish_reason='length'``, where main
    completed it. It bit only the hint-less branch — first call, forks, errands,
    the compaction summarizer — which is why a hinted measurement did not show it.

    Capped at 50% deliberately: past roughly 55% a reduced ask is CORRECT, since
    the prompt plus a full reply genuinely approaches the window. What this pins
    is the band where main answers in full and the branch must too.

    The ask it pins is the contract's fill rather than the spec's 64,000 as such:
    they coincide here, and the property under test is that the hint-less path
    does not quietly shave whichever bound the request carries.
    """
    spec = _sonnet_spec()
    request = ChatRequest(
        model=spec, messages=[Message.user(_prose(int(spec.context_window * occupancy)))]
    )

    assert _bodies(request)["anthropic"]["max_tokens"] == request.max_tokens


@pytest.mark.parametrize("window", [8_192, 32_768, 200_000])
@pytest.mark.parametrize("explicit", [128, 1024])
def test_an_explicit_small_ask_is_never_raised(window: int, explicit: int) -> None:
    """The clamp only ever LOWERS, which is what keeps ``ERRAND_MAX_TOKENS`` small.

    A caller that names its own budget (auto-naming asks for 1024) has already
    said how much it needs. An earlier revision carried a dedicated escape hatch
    for this and it was dead code twice over; the rescue clause subsumes it, so
    what needs pinning is the GUARANTEE rather than the branch that used to
    implement it.
    """
    spec = ModelSpec(
        provider="anthropic",
        model_id="claude-x",
        context_window=window,
        max_output_tokens=64_000,
    )
    # Half-full: past the point where the scaled taper has started biting, but
    # still a session the measurement calls healthy.
    request = ChatRequest(
        model=spec,
        messages=[Message.user(_prose(window // 2))],
        max_tokens=explicit,
    )

    assert _effective_max_tokens(request) <= explicit


# --- the rescue bound, pinned so it cannot silently regress -------------------
#
# Round-4 review and QA both found that three of the mutations claimed for this
# clause killed ZERO tests: reverting the rescue to a bare `MIN_OUTPUT_TOKENS`
# floor passed the whole suite. The reason is that `_output_reserve_tokens`
# saturates at `MIN_OUTPUT_TOKENS` on every window >= 40,960, so the two forms are
# the same value everywhere the earlier tests looked. These pin the properties
# that actually distinguish a correct bound from a constant.


def test_the_ask_falls_monotonically_as_the_prompt_grows() -> None:
    """A bigger prompt must never be handed a bigger reply budget.

    This is what a constant grant breaks: flooring at the reserve made the ask
    flat at 4,096 across 80%, 88% and 95% occupancy alike, so the curve stopped
    carrying information about how full the session was. Monotonicity is the
    property that distinguishes a taper from a cliff, and no earlier test had it.
    """
    spec = _sonnet_spec()

    asks = []
    for occupancy in (0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85):
        request = ChatRequest(
            model=spec,
            messages=[Message.user(_prose(int(spec.context_window * occupancy)))],
        )
        asks.append(_effective_max_tokens(request))

    assert asks == sorted(asks, reverse=True), asks


def test_a_mostly_full_session_still_gets_a_proportionate_ask() -> None:
    """At 80% occupancy the ask must reflect the measured headroom, not a floor.

    QA measured this live: the constant grant returned ``finish_reason='length'``
    on an answer main completed, with tens of thousands of tokens of real
    headroom in hand — up to 264k on a 1M-window model. The bound has to stay
    well clear of the floor here or that truncation returns.
    """
    spec = _sonnet_spec()
    request = ChatRequest(
        model=spec,
        messages=[Message.user(_prose(int(spec.context_window * 0.8)))],
    )

    ask = _effective_max_tokens(request)

    assert ask > MIN_OUTPUT_TOKENS * 2, ask


def test_the_ask_stays_admissible_at_the_worst_measured_ratio() -> None:
    """The other side of the same bound: proportionate must still mean safe.

    Live measurement puts realistic agent content at 1.098-1.219 against the local
    estimate. The ask plus a prompt that bills at the top of that range must fit,
    or the taper has simply traded truncation for the HTTP 400 this clamp exists
    to prevent.
    """
    spec = _sonnet_spec()

    for occupancy in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85):
        request = ChatRequest(
            model=spec,
            messages=[Message.user(_prose(int(spec.context_window * occupancy)))],
        )
        _, measured = _estimated_prompt_tokens(request)
        ask = _effective_max_tokens(request)

        assert measured * 1.219 + ask <= spec.context_window, (occupancy, ask)


@pytest.mark.parametrize("percent", [0.5, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95])
def test_the_ordering_holds_through_the_production_call(percent: float) -> None:
    """The refusal must sit above the trigger for a user's ACTUAL settings.

    The predecessor of this test passed `settings` to `_output_reserve_tokens` —
    an argument the production call site does not supply, since `ChatRequest`
    carries no compaction config. It therefore asserted the property on an input
    production cannot produce, and a raised `compaction.threshold_percent` (a
    first-class setting) re-opened the wedge underneath it (R19/Q12). This calls
    the helper the way production does: with no settings at all.
    """
    settings = CompactionSettings(threshold_percent=percent)

    for window in (8_192, 16_385, 32_768, 65_536, 200_000, 1_000_000):
        reserve = _output_reserve_tokens(window)  # production form
        margin = min(OUTPUT_CLAMP_SAFETY_MARGIN, reserve)
        trigger = resolve_threshold_tokens(window, settings)

        # Only meaningful where a pass could actually fund a reply. Past that the
        # trigger is so late that compaction reclaims less than a usable answer,
        # so there is no rescue for the refusal to pre-empt.
        if window - trigger < reserve:
            continue

        assert window - reserve - margin > trigger, (percent, window)


# --- the same bounds, exercised BELOW the reserve's saturation point ----------
#
# `_output_reserve_tokens` saturates at `MIN_OUTPUT_TOKENS` from a ~163,840-token
# window upward, so every assertion written against a 200k model compares two
# forms that are numerically identical there. That is why three separately
# claimed mutations killed nothing. These use small windows, where the forms
# genuinely differ.


@pytest.mark.parametrize("window", [16_385, 32_768, 65_536])
def test_the_rescue_is_proportional_to_the_window_not_a_constant(window: int) -> None:
    """Below saturation the rescue must scale, or it is a constant in disguise.

    A bare ``MIN_OUTPUT_TOKENS`` floor hands a 16k model the same 4,096 it hands a
    1M model — half that model's window as a reply reservation. The reserve is a
    fraction precisely so a small window gets a small one.
    """
    spec = ModelSpec(
        provider="anthropic",
        model_id="claude-x",
        context_window=window,
        max_output_tokens=window // 2,
    )
    # 0.92 is inside the band where the scaled taper has collapsed below the
    # reserve and the RESCUE, not the taper, decides the ask (measured at
    # 0.86-0.99 for every window here). Below it the taper is still positive and
    # the clause under test never runs, which is how earlier versions of this
    # assertion passed against a constant.
    request = ChatRequest(model=spec, messages=[Message.user(_prose(int(window * 0.92)))])

    assert _effective_max_tokens(request) < MIN_OUTPUT_TOKENS


@pytest.mark.parametrize("window", [16_385, 32_768, 65_536])
def test_the_rescue_never_spends_the_measured_headroom_outright(window: int) -> None:
    """The opposite bound, also invisible above saturation.

    Granting ``measured_available`` assumes the provider bills exactly the local
    estimate (ratio 1.0), which no measurement supports — it re-opens the overflow
    the clamp exists to prevent. The ask must stay admissible when the prompt
    bills at the top of the measured range.

    Asserted just BELOW the compaction trigger rather than at an arbitrary high
    occupancy. Past the trigger a pass fires and the session never presents such a
    prompt; there the prompt alone can exceed the window at 1.219 and no ask is
    admissible, so an assertion there would pin an unreachable state instead of
    the property.
    """
    spec = ModelSpec(
        provider="anthropic",
        model_id="claude-x",
        context_window=window,
        max_output_tokens=window // 2,
    )
    trigger = resolve_threshold_tokens(window, CompactionSettings())
    request = ChatRequest(model=spec, messages=[Message.user(_prose(int(trigger * 0.98)))])

    _, measured = _estimated_prompt_tokens(request)
    ask = _effective_max_tokens(request)

    assert measured * 1.219 + ask <= window, (window, measured, ask)


@pytest.mark.parametrize("window", [16_385, 32_768, 65_536])
def test_the_refusal_keeps_its_cushion_above_the_trigger(window: int) -> None:
    """The reserve and the margin must not sum to the whole post-trigger headroom.

    Both are subtracted at the refusal, so halving the headroom for each left
    ``window - 2*reserve == percent * window`` — the trigger exactly, with the
    only separation coming from integer truncation (1-2 tokens, review R20). A
    cushion that thin is consumed by any later change without a test noticing.
    """
    reserve = _output_reserve_tokens(window)
    margin = min(OUTPUT_CLAMP_SAFETY_MARGIN, reserve)
    trigger = resolve_threshold_tokens(window, CompactionSettings())

    cushion = (window - reserve - margin) - trigger

    assert cushion > window // 100, (window, cushion)


# ---------------------------------------------------------------------------
# Fast mode — the SPEED dial, orthogonal to reasoning effort
# ---------------------------------------------------------------------------


def _fast_spec(provider: str, model_id: str, *, on: bool = True, **kw) -> ModelSpec:
    """A spec with the fast dial resolved, as ``build_model_spec`` would leave it."""
    return ModelSpec(
        provider=provider,
        model_id=model_id,
        supports_fast_mode=True,
        fast_mode=on,
        **kw,
    )


def test_fast_mode_sends_service_tier_priority_on_openai_shaped_routes() -> None:
    """Both OpenAI bodies carry the key top-level, and the value is `priority`.

    NEVER `fast`: measured 2026-09-04 the Codex backend answers HTTP 400
    `Unsupported service_tier: fast` and xAI HTTP 422 for that value.
    """
    spec = _fast_spec("openai", "gpt-5.4", supports_sampling_params=False)
    request = ChatRequest(model=spec, messages=[Message.user("hi")])
    client = OpenAICompatClient("https://api.openai.com/v1")

    assert client._build_body(request)["service_tier"] == "priority"
    assert client._build_responses_body(request)["service_tier"] == "priority"


def test_fast_mode_sends_speed_and_its_beta_header_on_anthropic() -> None:
    """The key and the header travel together — the key alone is a 400."""
    spec = _fast_spec("anthropic", "claude-opus-5", supports_sampling_params=False)
    request = ChatRequest(model=spec, messages=[Message.user("hi")])
    client = AnthropicClient()

    assert client._build_body(request)["speed"] == "fast"
    headers = client._headers("key", fast_beta="fast-mode-2026-02-01")
    assert "fast-mode-2026-02-01" in headers["anthropic-beta"]


def test_fast_mode_beta_header_composes_with_the_effort_beta() -> None:
    """Two betas on one request must both survive, comma-joined."""
    headers = AnthropicClient()._headers("key", effort="high", fast_beta="fast-mode-2026-02-01")
    beta = headers["anthropic-beta"]
    assert "effort-2025-11-24" in beta
    assert "fast-mode-2026-02-01" in beta


def test_fast_mode_key_is_omitted_when_the_dial_is_off() -> None:
    """The default path must be byte-identical to one from before this feature."""
    spec = _fast_spec("openai", "gpt-5.4", on=False, supports_sampling_params=False)
    request = ChatRequest(model=spec, messages=[Message.user("hi")])
    client = OpenAICompatClient("https://api.openai.com/v1")

    assert "service_tier" not in client._build_body(request)
    assert "service_tier" not in client._build_responses_body(request)

    anthropic_spec = ModelSpec(
        provider="anthropic", model_id="claude-opus-5", supports_fast_mode=True, fast_mode=False
    )
    body = AnthropicClient()._build_body(
        ChatRequest(model=anthropic_spec, messages=[Message.user("hi")])
    )
    assert "speed" not in body
    assert "anthropic-beta" not in AnthropicClient()._headers("key")


def test_fast_mode_key_is_dropped_when_the_route_cannot_serve_it() -> None:
    """A stale `fast_mode=True` against an unsupporting route sends NOTHING.

    The spec is mutable at runtime — `/fast` writes it and a fallback can swap
    the model underneath it — so the client re-checks rather than trusting, the
    same rule `_reasoning_effort` follows. Sending the key here would be a
    guaranteed 400 on every turn.
    """
    spec = ModelSpec(
        provider="deepseek",
        model_id="deepseek-reasoner",
        supports_fast_mode=False,
        fast_mode=True,
    )
    request = ChatRequest(model=spec, messages=[Message.user("hi")])
    assert "service_tier" not in OpenAICompatClient("https://x")._build_body(request)


def test_fast_mode_is_independent_of_reasoning_effort() -> None:
    """The two dials are orthogonal: speed must not depend on the effort branch.

    A model on a fast tier with no effort ladder must still get its tier — the
    regression a nested implementation would have shipped.
    """
    spec = _fast_spec("anthropic", "claude-opus-5")  # no effort ladder declared
    body = AnthropicClient()._build_body(ChatRequest(model=spec, messages=[Message.user("hi")]))
    assert body["speed"] == "fast"
    assert "output_config" not in body


def test_fast_mode_on_openrouter_uses_the_aggregator_dialect() -> None:
    """The same Claude model takes `service_tier` through OpenRouter."""
    spec = _fast_spec("openrouter", "anthropic/claude-opus-5")
    body = OpenAICompatClient("https://openrouter.ai/api/v1")._build_body(
        ChatRequest(model=spec, messages=[Message.user("hi")])
    )
    assert body["service_tier"] == "priority"
    assert "speed" not in body


@pytest.mark.parametrize("provider", ["radient", "radient-key"])
def test_radient_auto_fast_mode_sends_priority_and_drops_it_when_unsupported(
    provider: str,
) -> None:
    """Radient's ``auto`` router takes OpenAI's existing ``service_tier`` shape.

    Built through ``build_model_spec`` (not a hand-set flag) so the capability
    comes from the real table. The sender re-checks support: `auto` sends
    `priority` while fast is on, omits the key when off, and omits it for an
    explicit Radient model even if a stale dial says fast.
    """
    from local_operator.model.configure import build_model_spec

    spec = build_model_spec(provider, "auto")
    assert spec.supports_fast_mode is True
    client = OpenAICompatClient("https://api.radienthq.com/v1")

    def body(model: ModelSpec) -> dict[str, Any]:
        return client._build_body(ChatRequest(model=model, messages=[Message.user("hi")]))

    assert body(spec.model_copy(update={"fast_mode": True}))["service_tier"] == "priority"
    assert "service_tier" not in body(spec.model_copy(update={"fast_mode": False}))

    explicit = build_model_spec(provider, "deepseek/deepseek-v4.1-flash")
    assert explicit.supports_fast_mode is False
    stale = explicit.model_copy(update={"fast_mode": True})
    assert "service_tier" not in body(stale)


async def test_router_model_request_carries_the_sticky_routing_key_and_cache_marker():
    """The router route must reach the wire with both cache emissions, built from
    the real registry rather than a hand-set spec.

    This is the consequence test for the router row: `aggregator_router_model_info`
    used to report `supports_prompt_cache=False`, and the effect was not a missing
    capability badge — it was a router conversation sent with no `prompt_cache_key`
    (OpenRouter's sticky-routing key) and no `cache_control` marker, so every turn
    after the first bought the whole prefix again at full input price. The unit
    tests above set the spec by hand, which is exactly how that stayed invisible.
    """
    from local_operator.model.configure import build_model_spec
    from local_operator.model.registry import get_model_info
    from local_operator.providers.clients import OpenAICompatClient

    spec = build_model_spec("radient", "auto", get_model_info("radient", "auto"))
    body = OpenAICompatClient("https://api.radienthq.com/v1")._build_body(
        ChatRequest(
            model=spec,
            messages=[Message.user("a"), Message.user("b")],
            prompt_cache_key="lineage-123",
        )
    )

    assert body["prompt_cache_key"] == "lineage-123"
    assert body["messages"][-1]["content"][-1].get("cache_control") == {"type": "ephemeral"}


@pytest.mark.parametrize(
    ("provider", "model_id", "base_url", "expected"),
    [
        # Radient resolves the `auto` sentinel server-side, so the seeded level
        # that reaches the wire IS the sentinel.
        ("radient", "auto", "https://api.radienthq.com/v1", "auto"),
        # OpenRouter has no `auto` enum member and 400s on one it does not
        # define, so its router still seeds the real rung `high`.
        ("openrouter", "openrouter/auto", "https://openrouter.ai/api/v1", "high"),
    ],
)
def test_the_router_request_carries_the_seeded_effort_on_the_wire(
    provider: str, model_id: str, base_url: str, expected: str
) -> None:
    """The consequence test for the router's ladder: the KEY reaches the body.

    The spec-level test pins the ladder and the seed; this pins that the seeded
    level survives all the way onto a real request built from the real registry
    row, which is the observable the operator asked for. Built from
    ``build_model_spec`` rather than a hand-set spec on purpose — the prior bug
    (the router's caching flag) stayed invisible exactly because the tests set
    the spec by hand.

    The expected value is PER PROVIDER because the ladder is: the seed is only
    meaningful if ``_reasoning_effort``'s membership re-check passes, so this
    asserts the seeded level and the ladder membership together.
    """
    from local_operator.model.configure import build_model_spec
    from local_operator.model.registry import get_model_info

    spec = build_model_spec(provider, model_id, get_model_info(provider, model_id))
    body = OpenAICompatClient(base_url)._build_body(
        ChatRequest(model=spec, messages=[Message.user("hi")])
    )

    assert body["reasoning_effort"] == expected, "the seeded router level must reach the wire"


def test_a_no_ladder_model_still_omits_reasoning_effort() -> None:
    """The omission rule is unchanged, and this is its control.

    A model with no ladder rejects the key however politely it is spelled, so
    the body must not carry it at all. The router's new ladder must not have
    widened this rule to models that still have none.
    """
    spec = _spec(provider="google", model_id="gemini-2.0-flash-001")
    assert spec.reasoning_efforts == ()

    body = OpenAICompatClient("https://x/v1")._build_body(
        ChatRequest(model=spec, messages=[Message.user("hi")])
    )

    assert "reasoning_effort" not in body


def test_an_explicit_override_wins_over_the_router_seed() -> None:
    """A user's ``/effort`` choice outranks the seeded default, and an off-ladder
    choice is still dropped rather than sent.

    The seed is only a starting point: ``_reasoning_effort`` re-checks the value
    against the ladder because the spec is mutable at runtime. Both halves are
    pinned here — the router route gained a ladder, not an exemption from the
    membership check.
    """
    from local_operator.model.configure import build_model_spec
    from local_operator.model.registry import get_model_info

    spec = build_model_spec("radient", "auto", get_model_info("radient", "auto"))
    client = OpenAICompatClient("https://api.radienthq.com/v1")

    chosen = spec.model_copy(update={"reasoning_effort": "low"})
    body = client._build_body(ChatRequest(model=chosen, messages=[Message.user("hi")]))
    assert body["reasoning_effort"] == "low"

    # `max` is on Radient's expanded 8-rung router ladder, so it is sent verbatim.
    chosen_max = spec.model_copy(update={"reasoning_effort": "max"})
    body_max = client._build_body(ChatRequest(model=chosen_max, messages=[Message.user("hi")]))
    assert body_max["reasoning_effort"] == "max"

    # A value outside the ladder is still dropped, not sent.
    off_ladder = spec.model_copy(update={"reasoning_effort": "ultra"})
    dropped = client._build_body(ChatRequest(model=off_ladder, messages=[Message.user("hi")]))
    assert "reasoning_effort" not in dropped


# ---------------------------------------------------------------------------
# Audio blocks on the wires (the STT cascade's recording door)
# ---------------------------------------------------------------------------

_WAV_B64 = base64.b64encode(b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 24).decode("ascii")


def _audio_message(mime: str = "audio/wav") -> Message:
    return Message.user("listen", audio=[AudioContent(data=_WAV_B64, mime_type=mime)])


async def test_openai_chat_renders_an_audio_block_as_input_audio() -> None:
    """The recording's one sendable chat shape: ``input_audio`` + wav/mp3 token.

    The format token is derived from the block's (sniffed) mime — never from a
    caller's declaration — because the provider decodes by this token.
    """
    rendered = _message_to_openai(_audio_message("audio/wav"))

    assert rendered["content"][-1] == {
        "type": "input_audio",
        "input_audio": {"data": _WAV_B64, "format": "wav"},
    }


async def test_openai_chat_renders_mp3_with_its_own_format_token() -> None:
    rendered = _message_to_openai(_audio_message("audio/mpeg"))

    assert rendered["content"][-1]["input_audio"]["format"] == "mp3"


async def test_openai_chat_refuses_a_container_the_part_cannot_take() -> None:
    """v1 does not transcode: anything but wav/mp3 is a TYPED refusal.

    A silent drop would send the message the user watched leave without its
    recording; a guessed token would 400 mid-turn.
    """
    with pytest.raises(WireCannotCarryAudio) as excinfo:
        _message_to_openai(_audio_message("audio/webm"))

    assert "audio/webm" in str(excinfo.value)


async def test_the_responses_wire_refuses_audio_structurally() -> None:
    """Responses takes text and images; audio input is a chat-completions
    pattern. The guard must name the constraint rather than ship a body whose
    audio quietly vanished."""
    with pytest.raises(WireCannotCarryAudio) as excinfo:
        _messages_to_openai_responses([_audio_message()])

    assert "Responses" in str(excinfo.value)
    # A renderer refusal precedes any HTTP call: its 400 is lop's own and
    # ``agent_end.provider_failure`` must read it as never sent (PR #5041 O-1 audit).
    assert excinfo.value.request_sent is False


async def test_anthropic_refuses_audio_structurally() -> None:
    with pytest.raises(WireCannotCarryAudio):
        AnthropicClient._message_blocks(_audio_message())


async def test_google_renders_an_audio_block_as_inline_data() -> None:
    body = GoogleClient()._build_body(
        ChatRequest(
            model=_spec(provider="google", model_id="gemini-3.7-flash"),
            messages=[_audio_message()],
        )
    )

    assert {"inline_data": {"mime_type": "audio/wav", "data": _WAV_B64}} in body["contents"][-1][
        "parts"
    ]


async def test_a_recording_counts_as_content_for_the_empty_assistant_drop() -> None:
    """``_is_empty_assistant`` must treat audio like an image: a block is
    content, and dropping a row that carried one is how a recording would be
    erased from a replayed history without any error."""
    message = Message(
        role="assistant", content=[AudioContent(data=_WAV_B64, mime_type="audio/wav")]
    )

    assert _is_empty_assistant(message) is False


_DSML = "\uff5cDSML\uff5c"


def _radient_leak_sse(content_chunks: Sequence[str], *, with_call: bool) -> bytes:
    """A radient/auto chat stream shaped like the live leak: reasoning, prose and
    native-markup residue on ``delta.content``, and (optionally) the parsed call."""
    events: list[dict[str, Any]] = [
        {"id": "gen-1", "choices": [{"delta": {"reasoning_content": "Plan the call."}}]}
    ]
    events += [{"id": "gen-1", "choices": [{"delta": {"content": c}}]} for c in content_chunks]
    if with_call:
        events.append(
            {
                "id": "gen-1",
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {
                                        "name": "read_channel",
                                        "arguments": '{"channel_id": "C0EXAMPLE01"}',
                                    },
                                }
                            ]
                        }
                    }
                ],
            }
        )
    events.append(
        {
            "id": "gen-1",
            "choices": [{"delta": {}, "finish_reason": "tool_calls" if with_call else "stop"}],
        }
    )
    return _sse(events)


_LEAK_CHUNKS = [
    "Reading the channel again.",
    "\n\n\uff5cDS",
    'ML\uff5c parameter name="channel_id" str',
    'ing="true">C0EXAMPLE01',
]


@pytest.mark.parametrize(
    ("chunks", "with_call", "expected"),
    [
        pytest.param(_LEAK_CHUNKS, True, "Reading the channel again.", id="dsml-split-with-call"),
        pytest.param(
            ['parameter name="channel_id" ', 'string="true">C0EXAMPLE01'],
            True,
            "",
            id="bare-whole-turn-with-call",
        ),
        pytest.param(
            ["Example:\n", 'parameter name="channel_id" ', 'string="true">C0EXAMPLE01'],
            False,
            'Example:\nparameter name="channel_id" string="true">C0EXAMPLE01',
            id="bare-without-call-kept",
        ),
        pytest.param(
            ["Checking.\n", 'i" string="true">value'],
            True,
            "Checking.",
            id="name-tail-head-with-call",
        ),
        pytest.param(
            ['i" string="true">value one two'],
            True,
            "",
            id="name-tail-whole-turn-with-call",
        ),
        pytest.param(
            ['keywords" string="false">["a"]'],
            True,
            "",
            id="whole-name-head-with-call",
        ),
    ],
)
async def test_openai_compat_strips_leaked_tool_markup_from_text_and_replay(
    chunks: list[str], with_call: bool, expected: str
) -> None:
    """Live deltas and the native replay text carry the same cleaned string."""
    from local_operator.providers.replay import visible_fingerprint

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_radient_leak_sse(chunks, with_call=with_call),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    request = ChatRequest(
        model=_spec("radient", "auto"), system_blocks=[], messages=[Message.user("go")]
    )
    events = await _collect(client.stream(request, "sk-test"))

    streamed = "".join(e.delta for e in events if isinstance(e, StreamTextDelta))
    assert streamed == expected
    assert all(e.delta for e in events if isinstance(e, StreamTextDelta))
    end = next(e for e in events if isinstance(e, StreamEndEvent))
    calls = (
        [{"id": "call_1", "name": "read_channel", "args": {"channel_id": "C0EXAMPLE01"}}]
        if with_call
        else []
    )
    native = (end.provider_payload or {})["native_replay"]
    assert native["visible"] == visible_fingerprint(expected, calls)


async def test_openai_compat_cancelled_stream_never_sends_held_text() -> None:
    """A consumer that closes the stream mid-turn gets the prose already
    classified and nothing that was still held: the tail after a markup line
    is only released by the end of the stream (``tool_markup`` docstring). An
    async generator cannot yield after ``GeneratorExit``, so this is by design."""
    chunks = ["Example:\n", 'name="x" string="true">held\n', "more prose\n"]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_radient_leak_sse(chunks, with_call=False),
            headers={"content-type": "text/event-stream"},
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    request = ChatRequest(
        model=_spec("radient", "auto"), system_blocks=[], messages=[Message.user("go")]
    )
    stream = client.stream(request, "sk-test")
    text: list[str] = []
    async for event in stream:
        if isinstance(event, StreamTextDelta):
            text.append(event.delta)
            if event.delta == "Example:":
                break
    await stream.aclose()  # type: ignore[attr-defined]  # an async generator

    # Run to the end, the same stream releases the tail (no calls arrived).
    assert text == ["Example:"]
    events = await _collect(client.stream(request, "sk-test"))
    streamed = "".join(e.delta for e in events if isinstance(e, StreamTextDelta))
    assert streamed == "".join(chunks)


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        pytest.param(["Gate"], "Gate", id="held-first-word"),
        pytest.param(
            ["Example:\n", 'name="x" string="true">kept\n', f"{_DSML} parameter dropped"],
            'Example:\nname="x" string="true">kept\n',
            id="held-tail-released-as-no-calls",
        ),
    ],
)
async def test_openai_compat_flushes_held_text_before_a_mid_stream_error(
    chunks: list[str], expected: str
) -> None:
    """A provider error must not swallow the end of the partial answer: held
    text is released with no-tool-call semantics, then the error is raised."""
    events = [{"id": "gen-1", "choices": [{"delta": {"content": c}}]} for c in chunks]
    events.append(
        {
            "id": "gen-1",
            "error": {"code": 502, "message": "Upstream went away"},
            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=_sse(events), headers={"content-type": "text/event-stream"}
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    request = ChatRequest(
        model=_spec("radient", "auto"), system_blocks=[], messages=[Message.user("go")]
    )
    seen: list[Any] = []
    with pytest.raises(ProviderError, match="Upstream went away"):
        async for event in client.stream(request, "sk-test"):
            seen.append(event)
    assert "".join(e.delta for e in seen if isinstance(e, StreamTextDelta)) == expected


async def test_openai_compat_error_flush_drops_residue_of_a_call_already_seen() -> None:
    """Review M1 / QA Q5: once a named call has arrived, a held bare-parameter
    line is its residue on the error path too -- an interrupted turn's partial
    text is committed and replayed, so releasing it would put the leak in history."""
    events: list[dict[str, Any]] = [
        {"id": "gen-1", "choices": [{"delta": {"content": c}}]}
        for c in ["Checking.\n", 'name="x" string="true">v1']
    ]
    events += [
        {
            "id": "gen-1",
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "function": {"name": "read_channel", "arguments": "{}"},
                            }
                        ]
                    }
                }
            ],
        },
        {
            "id": "gen-1",
            "error": {"code": 502, "message": "Upstream went away"},
            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=_sse(events), headers={"content-type": "text/event-stream"}
        )

    client = OpenAICompatClient(
        "https://api.test.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    request = ChatRequest(
        model=_spec("radient", "auto"), system_blocks=[], messages=[Message.user("go")]
    )
    seen: list[Any] = []
    with pytest.raises(ProviderError, match="Upstream went away"):
        async for event in client.stream(request, "sk-test"):
            seen.append(event)
    assert "".join(e.delta for e in seen if isinstance(e, StreamTextDelta)) == "Checking."


@pytest.mark.asyncio
async def test_default_stream_clients_configure_300s_keepalive_without_http2() -> None:
    """Fallback httpx pools hold keep-alive sockets for 300 s (not httpx's 5 s default)."""
    from local_operator.providers.clients import STREAM_HTTP_LIMITS

    assert STREAM_HTTP_LIMITS.max_connections == 100
    assert STREAM_HTTP_LIMITS.max_keepalive_connections == 20
    assert STREAM_HTTP_LIMITS.keepalive_expiry == 300.0

    clients_to_check = [
        OpenAICompatClient("https://api.test.example/v1"),
        AnthropicClient(),
        GoogleClient(),
    ]
    try:
        for client in clients_to_check:
            pool = client._http._transport._pool  # type: ignore[attr-defined]
            assert pool._max_connections == 100
            assert pool._max_keepalive_connections == 20
            assert pool._keepalive_expiry == 300.0
            assert pool._http2 is False
    finally:
        for client in clients_to_check:
            await client.aclose()


# ---------------------------------------------------------------------------
# OpenRouter `/v1/responses` sticky cache affinity, wire determinism & served_provider
# ---------------------------------------------------------------------------


def _openrouter_responses_spec(
    *,
    provider: str = "openrouter",
    model_id: str = "openai/gpt-6.2-sol",
    base_url: str | None = None,
    supports_prompt_cache: bool = True,
) -> ModelSpec:
    return ModelSpec(
        provider=provider,
        model_id=model_id,
        base_url=base_url,
        supports_responses_api=True,
        supports_prompt_cache=supports_prompt_cache,
    )


@pytest.mark.parametrize(
    ("base_url", "spec_provider", "client_kwargs"),
    [
        ("https://openrouter.ai/api/v1", "openrouter", {}),
        ("https://openrouter.ai/api/v1", "openrouter", {"provider": "openrouter"}),
        ("http://127.0.0.1:8080/v1", "openrouter", {}),
        ("http://localhost:8080/v1", "openrouter", {}),
        ("http://[::1]:8080/v1", "openrouter", {}),
        ("http://127.0.0.1:8080/v1", "openai", {"provider": "openrouter"}),
        (
            "http://127.0.0.1:8080/v1",
            "openai",
            {
                "extra_headers": {
                    "X-OpenRouter-Title": "Local Operator",
                    "X-OpenRouter-Categories": "cli-agent",
                }
            },
        ),
        (
            "http://localhost:8080/v1",
            "openai",
            {"openrouter_provider_preferences": {"zdr": True}},
        ),
    ],
)
async def test_openrouter_responses_emits_session_id_sticky_provider_and_omits_24h_retention(
    base_url: str, spec_provider: str, client_kwargs: dict[str, Any]
) -> None:
    """OpenRouter ``/v1/responses`` (direct and loopback proxy) emits
    ``session_id`` and sticky ``provider`` routing without attaching OpenAI's
    ``prompt_cache_retention: "24h"``."""
    client = OpenAICompatClient(base_url, openai_api="responses", **client_kwargs)
    try:
        request = ChatRequest(
            model=_openrouter_responses_spec(provider=spec_provider),
            system_blocks=["Reusable instructions."],
            messages=[Message.user("hello")],
            prompt_cache_key="lineage-or-resp-1",
            provider_affinity="OpenAI",
            provider_avoid=["DeepInfra", "Azure"],
        )
        body = client._build_responses_body(request)
        assert body["prompt_cache_key"] == "lineage-or-resp-1"
        assert body["session_id"] == "lineage-or-resp-1"
        assert "prompt_cache_retention" not in body
        expected_provider: dict[str, Any] = {
            "order": ["OpenAI"],
            "ignore": ["Azure", "DeepInfra"],
        }
        if "openrouter_provider_preferences" in client_kwargs:
            expected_provider = {
                **client_kwargs["openrouter_provider_preferences"],
                **expected_provider,
            }
        assert body["provider"] == expected_provider
    finally:
        await client.aclose()


async def test_openrouter_responses_session_id_length_cap_and_no_key_or_cache_omission() -> None:
    """Long cache keys are SHA-256-bounded to 256 chars; missing key or
    ``supports_prompt_cache=False`` omits ``session_id`` and affinity pins."""
    from local_operator.providers.clients import _openrouter_session_id

    client = OpenAICompatClient(
        "https://openrouter.ai/api/v1", openai_api="responses", provider="openrouter"
    )
    try:
        long_key = "k" * 280
        long_body = client._build_responses_body(
            ChatRequest(
                model=_openrouter_responses_spec(),
                messages=[Message.user("hi")],
                prompt_cache_key=long_key,
            )
        )
        assert long_body["prompt_cache_key"] == long_key
        assert long_body["session_id"] == _openrouter_session_id(long_key)
        assert len(long_body["session_id"]) == 256
        assert "prompt_cache_retention" not in long_body
        assert "provider" not in long_body

        no_key_body = client._build_responses_body(
            ChatRequest(
                model=_openrouter_responses_spec(),
                messages=[Message.user("hi")],
                provider_affinity="OpenAI",
            )
        )
        assert "prompt_cache_key" not in no_key_body
        assert "session_id" not in no_key_body
        assert "prompt_cache_retention" not in no_key_body
        assert no_key_body["provider"] == {"order": ["OpenAI"]}

        no_cache_body = client._build_responses_body(
            ChatRequest(
                model=_openrouter_responses_spec(supports_prompt_cache=False),
                messages=[Message.user("hi")],
                prompt_cache_key="lineage-no-cache",
                provider_affinity="OpenAI",
                provider_avoid=["Azure"],
            )
        )
        assert "prompt_cache_key" not in no_cache_body
        assert "session_id" not in no_cache_body
        assert "provider" not in no_cache_body
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    ("pref_key", "pref_value"),
    [
        ("order", ["Azure"]),
        ("only", ["Azure"]),
        ("ignore", ["Azure"]),
        ("sort", "throughput"),
    ],
)
async def test_openrouter_responses_user_routing_preferences_win_and_are_deepcopied(
    pref_key: str, pref_value: Any
) -> None:
    """Explicit user routing preferences suppress affinity pins and neither
    caller nor body mutation can cross-contaminate later requests."""
    prefs: dict[str, Any] = {pref_key: pref_value, "max_price": {"prompt": 2}}
    client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        openai_api="responses",
        openrouter_provider_preferences=prefs,
    )
    try:
        req = ChatRequest(
            model=_openrouter_responses_spec(),
            messages=[Message.user("hi")],
            prompt_cache_key="lineage-user-pref",
            provider_affinity="OpenAI",
            provider_avoid=["DeepInfra"],
        )
        first = client._build_responses_body(req)
        assert first["provider"] == {pref_key: pref_value, "max_price": {"prompt": 2}}
        prefs["max_price"]["prompt"] = 99
        first["provider"]["max_price"]["prompt"] = 77
        second = client._build_responses_body(req)
        assert second["provider"] == {pref_key: pref_value, "max_price": {"prompt": 2}}
    finally:
        await client.aclose()


# OpenRouter cache pinning on image-input turns (`Filter by Image Support`)
# ---------------------------------------------------------------------------


def _vision_pin_spec() -> ModelSpec:
    return ModelSpec(
        provider="openrouter",
        model_id="deepseek/deepseek-v4.1-flash",
        supports_prompt_cache=True,
        supports_images=True,
    )


async def _assistant_with_recorded_upstream(served_provider: str) -> Message:
    """Produce an assistant turn whose `reasoning_details` carry `served_provider`.

    Built by a real `client.stream` pass over SSE chunks rather than a hand-rolled
    `provider_payload` dict so the replay fingerprint, endpoint scope, and
    `served_provider` stamp match what a live turn persists.
    """
    client = _affinity_client(
        {},
        chunks=[
            {
                "id": "gen-vision-pin-1",
                "provider": served_provider,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_details": [
                                {
                                    "type": "reasoning.text",
                                    "text": "planning the read",
                                    "index": 0,
                                }
                            ]
                        },
                    }
                ],
            },
            {
                "provider": served_provider,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "calling read"},
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        ],
    )
    try:
        events = await _collect(
            client.stream(
                ChatRequest(model=_vision_pin_spec(), messages=[Message.user("look")]),
                "sk-test",
            )
        )
    finally:
        await client.aclose()
    end = next(e for e in reversed(events) if isinstance(e, StreamEndEvent))
    msg = Message.assistant(
        "calling read",
        stop_reason=end.stop_reason,
        provider_payload=end.provider_payload,
    )
    return Message.model_validate_json(msg.model_dump_json())


def _image_tool_result() -> Message:
    """A `read` screenshot result: text plus `ImageContent`, as tools return it."""
    return Message(
        role="tool",
        tool_call_id="call-shot-1",
        tool_name="read",
        content=[
            TextContent(text="Read image file (png):"),
            ImageContent(data="aGVsbG8=", mime_type="image/png"),
        ],
    )


@pytest.mark.parametrize("image_location", ["user", "tool"])
@pytest.mark.parametrize("affinity", [None, "relace/fp8"])
async def test_openrouter_image_turn_drops_cache_upstream_pin(
    image_location: str, affinity: str | None
) -> None:
    """Regression: a text-only upstream pinned on earlier text turns (e.g.
    `relace/fp8`) must not become `order` (or `allow_fallbacks: False`) once
    images enter the request — OpenRouter drops it via `Filter by Image Support`
    and every other host via `Filter by Fallback`, returning HTTP 404.

    Also covers both pin sources: `provider_affinity` (`order` branch) and the
    `reasoning_details` `served_provider` `pin_target` (`allow_fallbacks: False`).
    """
    prior = await _assistant_with_recorded_upstream("relace/fp8")
    if image_location == "user":
        tail = [
            Message(
                role="user",
                content=[
                    TextContent(text="what is in this screenshot?"),
                    ImageContent(data="aGVsbG8=", mime_type="image/png"),
                ],
            )
        ]
    else:
        tail = [_image_tool_result()]

    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    try:
        messages = [Message.user("hi"), prior, *tail]
        await _collect(
            client.stream(
                ChatRequest(
                    model=_vision_pin_spec(),
                    messages=messages,
                    provider_affinity=affinity,
                ),
                "sk-test",
            )
        )
        body = captured["body"]
        assert body.get("provider") is None or (
            "order" not in body["provider"] and "allow_fallbacks" not in body["provider"]
        )
        # The image really is on the wire, and prior upstream-bound
        # `reasoning_details` are NOT replayed to an unpinned vision route.
        assert any(
            isinstance(part, dict) and part.get("type") == "image_url"
            for m in body["messages"]
            if isinstance(m.get("content"), list)
            for part in m["content"]
        )
        assistant_entries = [m for m in body["messages"] if m["role"] == "assistant"]
        assert all("reasoning_details" not in m for m in assistant_entries)
    finally:
        await client.aclose()


async def test_openrouter_image_turn_keeps_provider_avoid_without_allow_fallbacks_false() -> None:
    """`provider_avoid` is an exclusion of failing hosts, not a single-host pin:
    `ignore` survives on image turns without `order` or `allow_fallbacks: False`."""
    prior = await _assistant_with_recorded_upstream("relace/fp8")
    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    try:
        await _collect(
            client.stream(
                ChatRequest(
                    model=_vision_pin_spec(),
                    messages=[Message.user("hi"), prior, _image_tool_result()],
                    provider_avoid=["SiliconFlow", "GMICloud"],
                ),
                "sk-test",
            )
        )
        assert captured["body"]["provider"] == {"ignore": ["GMICloud", "SiliconFlow"]}

        # Same when the sticky host is also the one avoided.
        await _collect(
            client.stream(
                ChatRequest(
                    model=_vision_pin_spec(),
                    messages=[Message.user("hi"), prior, _image_tool_result()],
                    provider_affinity="relace/fp8",
                    provider_avoid=["relace/fp8"],
                ),
                "sk-test",
            )
        )
        assert captured["body"]["provider"] == {"ignore": ["relace/fp8"]}
    finally:
        await client.aclose()


@pytest.mark.parametrize("with_reasoning_details", [True, False])
@pytest.mark.parametrize("affinity", [None, "relace/fp8"])
async def test_openrouter_text_only_turn_keeps_cache_pinning_unchanged(
    with_reasoning_details: bool, affinity: str | None
) -> None:
    """Text-only turns keep prompt-cache pinning 100% unchanged.

    - `provider_affinity` alone without recorded `reasoning_details` pins `order`.
    - `eligible_providers[-1]` / matching affinity pins `order` + `allow_fallbacks: False`.
    """
    messages: list[Message] = [Message.user("hi")]
    if with_reasoning_details:
        messages.append(await _assistant_with_recorded_upstream("relace/fp8"))
    captured: dict[str, Any] = {}
    client = _affinity_client(captured)
    try:
        await _collect(
            client.stream(
                ChatRequest(
                    model=_vision_pin_spec(),
                    messages=messages,
                    provider_affinity=affinity,
                ),
                "sk-test",
            )
        )
        provider = captured["body"].get("provider")
        if with_reasoning_details:
            expected_target = affinity or "relace/fp8"
            assert provider == {
                "order": [expected_target],
                "allow_fallbacks": False,
            }
            assistant_entries = [
                m for m in captured["body"]["messages"] if m["role"] == "assistant"
            ]
            assert assistant_entries[0]["reasoning_details"][0]["type"] == "reasoning.text"
        else:
            assert provider == ({"order": [affinity]} if affinity is not None else None)
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    ("preferences", "expected_provider"),
    [
        ({"order": ["Wafer"]}, {"order": ["Wafer"]}),
        (
            {"order": ["Wafer"], "allow_fallbacks": False},
            {"order": ["Wafer"], "allow_fallbacks": False},
        ),
        ({"only": ["Wafer"]}, {"only": ["Wafer"]}),
        ({"ignore": ["DeepInfra"]}, {"ignore": ["DeepInfra"]}),
        ({"sort": "price"}, {"sort": "price"}),
        # Non-routing user prefs survive without gaining `order`, and `ignore`
        # from `provider_avoid` still merges because `user_has_routing` is False.
        (
            {"allow_fallbacks": False},
            {"allow_fallbacks": False, "ignore": ["SiliconFlow"]},
        ),
        ({"zdr": True}, {"zdr": True, "ignore": ["SiliconFlow"]}),
    ],
)
async def test_openrouter_image_turn_preserves_explicit_user_routing_preferences(
    preferences: dict[str, Any], expected_provider: dict[str, Any]
) -> None:
    prior = await _assistant_with_recorded_upstream("relace/fp8")
    captured: dict[str, Any] = {}
    client = _affinity_client(captured, preferences=preferences)
    try:
        await _collect(
            client.stream(
                ChatRequest(
                    model=_vision_pin_spec(),
                    messages=[Message.user("hi"), prior, _image_tool_result()],
                    provider_affinity="relace/fp8",
                    provider_avoid=["SiliconFlow"],
                ),
                "sk-test",
            )
        )
        assert captured["body"]["provider"] == expected_provider
    finally:
        await client.aclose()


@pytest.mark.parametrize("image_location", ["user", "tool"])
async def test_openrouter_responses_image_turn_skips_affinity_order_pin(
    image_location: str,
) -> None:
    """Responses wire renders `input_image` and must not pin a text-only host either."""
    spec = _openrouter_responses_spec(model_id="deepseek/deepseek-v4.1-flash")
    client = OpenAICompatClient("https://openrouter.ai/api/v1", openai_api="responses")
    try:
        if image_location == "user":
            messages = [
                Message(
                    role="user",
                    content=[
                        TextContent(text="look"),
                        ImageContent(data="aGVsbG8=", mime_type="image/png"),
                    ],
                )
            ]
        else:
            messages = [
                Message.assistant(
                    "",
                    tool_calls=[ToolCall(id="call-r1", name="read", arguments={"path": "a.png"})],
                ),
                Message(
                    role="tool",
                    tool_call_id="call-r1",
                    tool_name="read",
                    content=[ImageContent(data="aGVsbG8=", mime_type="image/png")],
                ),
            ]
        req = ChatRequest(
            model=spec,
            messages=messages,
            provider_affinity="relace/fp8",
            provider_avoid=["SiliconFlow"],
        )
        body = client._build_responses_body(req)
        assert body["provider"] == {"ignore": ["SiliconFlow"]}
        serialized = json.dumps(body["input"])
        assert "input_image" in serialized

        # Text-only Responses turns keep sticky `order` unchanged.
        text_body = client._build_responses_body(
            ChatRequest(
                model=spec,
                messages=[Message.user("hi")],
                provider_affinity="relace/fp8",
                provider_avoid=["SiliconFlow"],
            )
        )
        assert text_body["provider"] == {
            "order": ["relace/fp8"],
            "ignore": ["SiliconFlow"],
        }
    finally:
        await client.aclose()


async def test_openrouter_responses_image_turn_preserves_user_preferences() -> None:
    spec = _openrouter_responses_spec(model_id="deepseek/deepseek-v4.1-flash")
    prefs = {"order": ["Wafer"], "allow_fallbacks": False}
    client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        openai_api="responses",
        openrouter_provider_preferences=prefs,
    )
    try:
        body = client._build_responses_body(
            ChatRequest(
                model=spec,
                messages=[
                    Message(
                        role="user",
                        content=[ImageContent(data="aGVsbG8=", mime_type="image/png")],
                    )
                ],
                provider_affinity="relace/fp8",
            )
        )
        assert body["provider"] == prefs
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    ("base_url", "spec_provider", "client_kwargs", "expect_retention"),
    [
        # Native public OpenAI: no session_id, no provider, no 24h retention.
        ("https://api.openai.com/v1", "openai", {"provider": "openai"}, False),
        # Native loopback OpenAI proxy (no OpenRouter markers): preserves legacy 24h retention.
        ("http://127.0.0.1:8080/v1", "openai", {"provider": "openai"}, True),
        ("http://localhost:8080/v1", "openai", {}, True),
        # Failover clone (non-openrouter spec) pointed at OpenRouter URL: fail closed.
        ("https://openrouter.ai/api/v1", "openai", {}, True),
        ("https://openrouter.ai/api/v1", "deepseek", {}, True),
        ("https://openrouter.ai/api/v1", "radient", {}, True),
        ("https://openrouter.ai/api/v1", "custom-compat", {}, True),
        # Client explicitly pinned to another provider fails closed even with openrouter spec.
        ("https://openrouter.ai/api/v1", "openrouter", {"provider": "openai"}, True),
        ("http://127.0.0.1:8080/v1", "openrouter", {"provider": "openai"}, True),
        # Unrelated request providers fail closed on loopback even with OpenRouter markers.
        ("http://127.0.0.1:8080/v1", "deepseek", {"provider": "openrouter"}, True),
        ("http://127.0.0.1:8080/v1", "xai", {"provider": "openrouter"}, True),
        (
            "http://127.0.0.1:8080/v1",
            "custom-compat",
            {"extra_headers": {"X-OpenRouter-Title": "Local Operator"}},
            True,
        ),
        (
            "http://127.0.0.1:8080/v1",
            "deepseek",
            {"openrouter_provider_preferences": {"zdr": True}},
            True,
        ),
        # Radient on loopback even with shared openrouter_provider_preferences: fail closed.
        (
            "http://127.0.0.1:8080/v1",
            "radient",
            {"provider": "radient", "openrouter_provider_preferences": {"zdr": True}},
            True,
        ),
        (
            "http://127.0.0.1:8080/v1",
            "radient-key",
            {"provider": "radient-key", "openrouter_provider_preferences": {"zdr": True}},
            True,
        ),
        # Custom non-loopback gateway or api.openai.com with openrouter spec: fail closed.
        ("https://custom.example/v1", "openrouter", {"provider": "openrouter"}, True),
        ("https://api.openai.com/v1", "openrouter", {"provider": "openrouter"}, True),
        # Adversarial / spoofed URLs: fail closed.
        ("https://openrouter.ai.evil.com/api/v1", "openrouter", {"provider": "openrouter"}, True),
        ("http://user:pw@127.0.0.1:8080/v1", "openrouter", {"provider": "openrouter"}, True),
        ("http://127.0.0.1.evil.invalid/v1", "openrouter", {"provider": "openrouter"}, True),
    ],
)
async def test_openrouter_responses_negative_controls_never_emit_session_id_or_provider(
    base_url: str,
    spec_provider: str,
    client_kwargs: dict[str, Any],
    expect_retention: bool,
) -> None:
    """Negative controls: native OpenAI (public and loopback), failover clones,
    Radient, non-loopback custom gateways, and spoofed URLs never receive
    OpenRouter ``session_id`` or ``provider`` affinity fields."""
    client = OpenAICompatClient(base_url, openai_api="responses", **client_kwargs)
    try:
        request = ChatRequest(
            model=_openrouter_responses_spec(provider=spec_provider, model_id="gpt-6.2-sol"),
            messages=[Message.user("hi")],
            prompt_cache_key="lineage-neg",
            provider_affinity="OpenAI",
            provider_avoid=["Azure"],
        )
        body = client._build_responses_body(request)
        assert "session_id" not in body
        assert "provider" not in body
        if expect_retention:
            assert body["prompt_cache_retention"] == "24h"
        else:
            assert "prompt_cache_retention" not in body
    finally:
        await client.aclose()


async def test_codex_responses_never_emits_openrouter_fields() -> None:
    """ChatGPT Codex ``/responses`` never emits OpenRouter ``session_id`` or ``provider``."""
    client = OpenAICompatClient(
        "https://api.openai.com/v1", openai_api="responses", provider="openrouter"
    )
    try:
        body = client._build_codex_responses_body(
            ChatRequest(
                model=_openrouter_responses_spec(provider="openrouter", model_id="gpt-6.2-sol"),
                messages=[Message.user("hi")],
                prompt_cache_key="lineage-codex",
                provider_affinity="OpenAI",
                provider_avoid=["Azure"],
            )
        )
        assert "session_id" not in body
        assert "provider" not in body
        assert "prompt_cache_retention" not in body
    finally:
        await client.aclose()


async def test_responses_tool_schemas_are_canonicalized_for_byte_stable_prefixes() -> None:
    """``_tools_to_openai_responses`` canonicalizes dict key order and
    deduplicates ``required`` lists (matching ``_tools_to_openai``) without
    reordering ``enum``/``anyOf`` or mutating the caller's schema."""

    async def _noop(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("tool must not execute")

    schema_a = {
        "required": ["z_field", "a_field", "z_field"],
        "properties": {
            "z_field": {
                "enum": ["second", "first"],
                "type": "string",
            },
            "a_field": {
                "properties": {"y": {"type": "integer"}, "x": {"type": "string"}},
                "required": ["y", "x", "y"],
                "type": "object",
            },
        },
        "type": "object",
    }
    schema_b = {
        "type": "object",
        "properties": {
            "a_field": {
                "type": "object",
                "required": ["y", "x"],
                "properties": {"x": {"type": "string"}, "y": {"type": "integer"}},
            },
            "z_field": {
                "type": "string",
                "enum": ["second", "first"],
            },
        },
        "required": ["z_field", "a_field"],
    }
    snapshot_a = json.dumps(schema_a)

    client = OpenAICompatClient("https://openrouter.ai/api/v1", openai_api="responses")
    try:
        body_a = client._build_responses_body(
            ChatRequest(
                model=_openrouter_responses_spec(),
                messages=[Message.user("hi")],
                tools=[
                    AgentTool(
                        name="sample",
                        description="Sample tool",
                        parameters=schema_a,
                        execute=_noop,
                    )
                ],
            )
        )
        body_b = client._build_responses_body(
            ChatRequest(
                model=_openrouter_responses_spec(),
                messages=[Message.user("hi")],
                tools=[
                    AgentTool(
                        name="sample",
                        description="Sample tool",
                        parameters=schema_b,
                        execute=_noop,
                    )
                ],
            )
        )
        assert json.dumps(body_a["tools"]) == json.dumps(body_b["tools"])
        params = body_a["tools"][0]["parameters"]
        assert list(params.keys()) == ["properties", "required", "type"]
        assert params["required"] == ["z_field", "a_field"]
        assert params["properties"]["a_field"]["required"] == ["y", "x"]
        # List ordering in enum is preserved verbatim; caller dict is unmutated.
        assert params["properties"]["z_field"]["enum"] == ["second", "first"]
        assert body_a["tools"][0]["strict"] is False
        assert json.dumps(schema_a) == snapshot_a
    finally:
        await client.aclose()


async def test_stream_responses_extracts_served_provider_and_rejects_abusive_values() -> None:
    """``_stream_responses`` captures ``served_provider`` from top-level SSE
    frames or nested ``response.provider`` (last valid carrier wins), refuses
    abusive values while keeping prior valid attribution, and omits it when
    absent."""

    async def _run_sse(frames: list[dict[str, Any]]) -> StreamEndEvent:
        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, content=_sse(frames), headers={"content-type": "text/event-stream"}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = OpenAICompatClient(
                "https://openrouter.ai/api/v1", http_client=http, openai_api="responses"
            )
            events = await _collect(
                client.stream(
                    ChatRequest(
                        model=_openrouter_responses_spec(),
                        messages=[Message.user("hi")],
                    ),
                    "sk-or-test",
                )
            )
        return next(e for e in events if isinstance(e, StreamEndEvent))

    # Top-level chunk provider then nested response.provider override; abusive
    # trailing provider must be ignored without clearing the valid value.
    end_nested = await _run_sse(
        [
            {"type": "response.created", "provider": "Azure", "response": {"id": "resp_1"}},
            {"type": "response.output_text.delta", "delta": "ok"},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "model": "openai/gpt-6.2-sol",
                    "provider": "OpenAI",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok"}],
                        }
                    ],
                },
            },
            {"type": "response.metadata", "provider": "Bad\nInjected"},
        ]
    )
    assert end_nested.served_provider == "OpenAI"
    assert end_nested.served_model == "openai/gpt-6.2-sol"
    assert "provider" not in (end_nested.provider_payload or {})

    # Top-level provider on response.completed when response object has none.
    end_top = await _run_sse(
        [
            {
                "type": "response.completed",
                "provider": "Google AI Studio",
                "response": {"id": "resp_2", "output": []},
            }
        ]
    )
    assert end_top.served_provider == "Google AI Studio"

    # Native OpenAI stream without provider field leaves served_provider None.
    end_none = await _run_sse(
        [{"type": "response.completed", "response": {"id": "resp_3", "output": []}}]
    )
    assert end_none.served_provider is None


@pytest.mark.parametrize(
    "base_url",
    ["https://openrouter.ai/api/v1", "http://127.0.0.1:18080/v1"],
)
async def test_openrouter_responses_sticky_affinity_round_trip_through_session_stream(
    base_url: str, tmp_path: Any
) -> None:
    """Real end-to-end round-trip through ``SessionStreamFn`` +
    ``OpenAICompatClient`` on OpenRouter ``/v1/responses`` (direct and loopback
    proxy): Turn 1 emits ``session_id`` and captures ``served_provider``; Turn 2
    pins ``provider.order`` to that host so OpenRouter cannot hop upstreams."""
    from contextlib import closing

    from local_operator.model.configure import SessionStreamFn
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.clients import openrouter_attribution_headers

    posted: list[tuple[str, dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        posted.append((str(req.url), json.loads(req.content)))
        return httpx.Response(
            200,
            content=_sse(
                [
                    {
                        "type": "response.created",
                        "response": {"id": f"resp_{len(posted)}", "provider": "OpenAI"},
                    },
                    {"type": "response.output_text.delta", "delta": "ok"},
                    {
                        "type": "response.completed",
                        "response": {
                            "id": f"resp_{len(posted)}",
                            "model": "openai/gpt-6.2-sol",
                            "provider": "OpenAI",
                            "output": [
                                {
                                    "type": "message",
                                    "role": "assistant",
                                    "content": [{"type": "output_text", "text": "ok"}],
                                }
                            ],
                            "usage": {
                                "input_tokens": 5000,
                                "output_tokens": 5,
                                "input_tokens_details": {
                                    "cached_tokens": 0 if len(posted) == 1 else 4500
                                },
                            },
                        },
                    },
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    spec = _openrouter_responses_spec(base_url=base_url)
    with closing(AuthStore(tmp_path / "auth.db", config_dir=tmp_path)) as store:
        store.set_runtime_api_key("openrouter", "sk-or-test")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            stream = SessionStreamFn(store, {}, "sess-or-resp", http_client=http)
            # Wire a Responses-mode OpenRouter client matching direct/proxy usage.
            stream._client_for = lambda s: OpenAICompatClient(  # type: ignore[method-assign]
                base_url=s.base_url or base_url,
                http_client=http,
                extra_headers=openrouter_attribution_headers(),
                openai_api="responses",
                provider=s.provider,
            )
            try:
                req1 = ChatRequest(
                    model=spec,
                    system_blocks=["Stable system instructions."],
                    messages=[Message.user("turn 1")],
                )
                await _collect(stream(req1, None))

                assert stream._provider_affinity == {"openai/gpt-6.2-sol": "OpenAI"}

                req2 = ChatRequest(
                    model=spec,
                    system_blocks=["Stable system instructions."],
                    messages=[
                        Message.user("turn 1"),
                        Message.assistant("ok"),
                        Message.user("turn 2"),
                    ],
                )
                await _collect(stream(req2, None))
            finally:
                await stream.close()

    assert len(posted) == 2
    url1, body1 = posted[0]
    url2, body2 = posted[1]
    assert url1 == f"{base_url}/responses"
    assert url2 == f"{base_url}/responses"
    assert body1["prompt_cache_key"] == "sess-or-resp"
    assert body1["session_id"] == "sess-or-resp"
    assert "provider" not in body1
    assert "prompt_cache_retention" not in body1
    assert body2["prompt_cache_key"] == "sess-or-resp"
    assert body2["session_id"] == "sess-or-resp"
    assert body2["provider"] == {"order": ["OpenAI"]}
    assert "prompt_cache_retention" not in body2


@pytest.mark.parametrize(
    ("usage_payload", "expected_reported", "expected_cached"),
    [
        (
            {
                "input_tokens": 12000,
                "output_tokens": 5,
                "input_tokens_details": {"cached_tokens": 0},
            },
            True,
            0,
        ),
        (
            {
                "input_tokens": 12000,
                "output_tokens": 5,
                "input_tokens_details": {"cached_tokens": 4500},
            },
            True,
            4500,
        ),
        ({"input_tokens": 12000, "output_tokens": 5, "input_tokens_details": {}}, False, 0),
        ({"input_tokens": 12000, "output_tokens": 5}, False, 0),
        (
            {
                "input_tokens": 12000,
                "output_tokens": 5,
                "input_tokens_details": {"cached_tokens": None},
            },
            False,
            0,
        ),
        (
            {
                "input_tokens": 12000,
                "output_tokens": 5,
                "input_tokens_details": {"cached_tokens": True},
            },
            False,
            0,
        ),
        (
            {
                "input_tokens": 12000,
                "output_tokens": 5,
                "input_tokens_details": {"cached_tokens": -1},
            },
            False,
            0,
        ),
    ],
)
async def test_stream_responses_sets_cache_read_reported_flag(
    usage_payload: dict[str, Any], expected_reported: bool, expected_cached: int
) -> None:
    """Wave 1 MAJOR-2: ``_stream_responses`` must stamp
    ``usage._cache_read_reported`` so explicit ``cached_tokens: 0`` counts as
    measured miss evidence in ``_score_cache_affinity`` while omitted/malformed
    counters remain unknown."""

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_sse(
                [
                    {
                        "type": "response.completed",
                        "response": {
                            "id": "resp_cache_flag",
                            "provider": "OpenAI",
                            "output": [],
                            "usage": usage_payload,
                        },
                    }
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAICompatClient(
            "https://openrouter.ai/api/v1", http_client=http, openai_api="responses"
        )
        events = await _collect(
            client.stream(
                ChatRequest(model=_openrouter_responses_spec(), messages=[Message.user("hi")]),
                "sk-or-test",
            )
        )
    usage_ev = next(e for e in events if isinstance(e, StreamUsageEvent))
    assert usage_ev.usage.cache_read_tokens == expected_cached
    assert usage_ev.usage._cache_read_reported is expected_reported


async def test_openrouter_responses_end_to_end_loopback_via_env_and_settings_retires_bad_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Wave 1 MAJOR-2 & MINOR-3 real loopback HTTP end-to-end proof (no
    ``_client_for`` monkeypatch):
    - ``build_model_spec("openrouter", "openai/gpt-6.2-sol")`` honours
      ``OPENROUTER_BASE_URL`` and ``providers.openrouter.api="responses"``.
    - Turn 1 hits ``/v1/responses`` with ``role="developer"`` system prompt,
      ``session_id``, canonicalized tool schema, and no ``prompt_cache_retention``.
    - Turn 2 pins ``BadHost`` via ``provider.order``; 2 consecutive explicit
      ``cached_tokens: 0`` misses (14k & 16k input tokens) retire ``BadHost``.
    - Turn 4 sends ``provider: {"ignore": ["BadHost"]}`` and switches to
      ``GoodHost``; Turn 5 sends ``{"order": ["GoodHost"], "ignore": ["BadHost"]}``.
    - Negative control: with default settings (``providers.openrouter.api``
      unset), the exact same ``build_model_spec`` routes to
      ``/v1/chat/completions``."""
    import threading
    from contextlib import closing
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from local_operator.model.configure import SessionStreamFn, build_model_spec
    from local_operator.providers.auth_store import AuthStore

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "empty-cfg"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    received: list[tuple[str, dict[str, Any]]] = []
    # Responses turns: T1=BadHost(0), T2=BadHost(0, strike 1), T3=BadHost(0, strike 2 -> retire),
    # T4=GoodHost(15000, warm), T5=GoodHost(17000, warm).
    responses_plan = [
        ("BadHost", 12_000, 0),
        ("BadHost", 14_000, 0),
        ("BadHost", 16_000, 0),
        ("GoodHost", 18_000, 15_000),
        ("GoodHost", 20_000, 17_000),
    ]

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            received.append((self.path, body))
            if self.path.endswith("/chat/completions"):
                payload = _sse(
                    [
                        {
                            "id": "chat_neg",
                            "provider": "OpenAI",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": "chat-ok"},
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                    ]
                )
            else:
                turn_idx = sum(1 for p, _ in received if p.endswith("/responses")) - 1
                host, inp_tokens, cached_tokens = responses_plan[turn_idx]
                payload = _sse(
                    [
                        {
                            "type": "response.created",
                            "response": {"id": f"resp_{turn_idx + 1}", "provider": host},
                        },
                        {"type": "response.output_text.delta", "delta": f"reply-{turn_idx + 1}"},
                        {
                            "type": "response.completed",
                            "response": {
                                "id": f"resp_{turn_idx + 1}",
                                "model": "openai/gpt-6.2-sol",
                                "provider": host,
                                "output": [
                                    {
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [
                                            {"type": "output_text", "text": f"reply-{turn_idx + 1}"}
                                        ],
                                    }
                                ],
                                "usage": {
                                    "input_tokens": inp_tokens,
                                    "output_tokens": 6,
                                    "input_tokens_details": {"cached_tokens": cached_tokens},
                                },
                            },
                        },
                    ]
                )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    async def _noop_tool(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("tool must not execute")

    tool_a = AgentTool(
        name="probe",
        description="Probe tool",
        parameters={
            "required": ["z", "a", "z"],
            "properties": {"z": {"type": "string"}, "a": {"type": "integer"}},
            "type": "object",
        },
        execute=_noop_tool,
    )
    tool_b = AgentTool(
        name="probe",
        description="Probe tool",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "z": {"type": "string"}},
            "required": ["z", "a"],
        },
        execute=_noop_tool,
    )

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("OPENROUTER_BASE_URL", f"http://127.0.0.1:{port}/v1")
        spec = build_model_spec("openrouter", "openai/gpt-6.2-sol")
        assert spec.base_url == f"http://127.0.0.1:{port}/v1"
        assert spec.supports_responses_api is False
        assert spec.supports_prompt_cache is True

        with closing(AuthStore(tmp_path / "or-e2e.db", config_dir=tmp_path)) as store:
            store.set_runtime_api_key("openrouter", "sk-or-e2e")
            async with httpx.AsyncClient(trust_env=False) as http:
                # Positive path: explicit providers.openrouter.api="responses" (no _client_for).
                resp_stream = SessionStreamFn(
                    store,
                    {"providers": {"openrouter": {"api": "responses"}}},
                    "sess-or-e2e",
                    http_client=http,
                )
                try:
                    history = [Message.user("turn 1")]
                    for turn_no in range(5):
                        if turn_no > 0:
                            history = [
                                *history,
                                Message.assistant(f"reply-{turn_no}"),
                                Message.user(f"turn {turn_no + 1}"),
                            ]
                        req = ChatRequest(
                            model=spec,
                            system_blocks=["Standing developer instructions."],
                            messages=list(history),
                            tools=[tool_a if turn_no % 2 == 0 else tool_b],
                        )
                        await _collect(resp_stream(req, None))
                    assert resp_stream._provider_retired == {"openai/gpt-6.2-sol": {"BadHost"}}
                    assert resp_stream._provider_affinity == {"openai/gpt-6.2-sol": "GoodHost"}
                finally:
                    await resp_stream.close()

            # Negative control: default settings stay on /v1/chat/completions!
            async with httpx.AsyncClient(trust_env=False) as chat_http:
                chat_stream = SessionStreamFn(store, {}, "sess-or-default", http_client=chat_http)
                try:
                    await _collect(
                        chat_stream(
                            ChatRequest(
                                model=spec,
                                system_blocks=["Standing instructions."],
                                messages=[Message.user("default chat turn")],
                            ),
                            None,
                        )
                    )
                finally:
                    await chat_stream.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert len(received) == 6
    resp_calls = received[:5]
    chat_path, _chat_body = received[5]
    assert chat_path == "/v1/chat/completions"
    assert [path for path, _ in resp_calls] == ["/v1/responses"] * 5

    b1, b2, b3, b4, b5 = [body for _, body in resp_calls]
    # (a) Turn 1: developer-role instructions, session_id, canonicalized tools, no 24h retention.
    assert "instructions" not in b1
    assert b1["input"][0] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "Standing developer instructions."}],
    }
    assert b1["session_id"] == "sess-or-e2e"
    assert "provider" not in b1
    assert "prompt_cache_retention" not in b1
    assert json.dumps(b1["tools"]) == json.dumps(b2["tools"])
    assert b1["tools"][0]["parameters"]["required"] == ["z", "a"]

    # (b) Turn 2 & Turn 3 pin BadHost; 2 misses retire BadHost.
    assert b2["provider"] == {"order": ["BadHost"]}
    assert b3["provider"] == {"order": ["BadHost"]}
    # (c) Turn 4 retires BadHost via provider.ignore (no order pin), switches to GoodHost.
    assert b4["provider"] == {"ignore": ["BadHost"]}
    # Turn 5 pins GoodHost while keeping BadHost ignored.
    assert b5["provider"] == {"order": ["GoodHost"], "ignore": ["BadHost"]}
    assert all("prompt_cache_retention" not in body for _, body in resp_calls)


def test_anthropic_error_tool_result_sanitizes_non_text_blocks_defense_in_depth() -> None:
    """Gen 16 PR 1: Anthropic rejects ANY non-text block inside a tool_result with
    ``is_error: true`` (HTTP 400). Even when a synthetic or third-party MCP tool
    returns images/documents alongside ``is_error=True``, the Anthropic serializer
    must emit ONLY ``type == 'text'`` blocks, while leaving ``is_error=False``
    multimodal tool results untouched."""
    from local_operator.harness.types import DocumentContent
    from local_operator.providers.documents import DOCUMENT_FORMS, DocumentBudget

    img = ImageContent(data="aGVsbG8=", mime_type="image/png")
    pdf = DocumentContent(
        data="JVBERi0xLjQK",
        mime_type="application/pdf",
        filename="report.pdf",
        bytes=9,
    )

    # 1. Text + Image on is_error=True -> strictly text-only blocks, note appended.
    err_with_img = Message(
        role="tool",
        tool_call_id="toolu_err_1",
        tool_name="custom_mcp",
        is_error=True,
        content=[TextContent(text="ModuleNotFoundError: no module 'pptx'"), img],
    )
    body = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic", model_id="claude-sonnet-5-5"),
            messages=[
                Message.user("inspect"),
                Message(
                    role="assistant",
                    content=[TextContent(text="calling tool")],
                    tool_calls=[ToolCall(id="toolu_err_1", name="custom_mcp", arguments={})],
                ),
                err_with_img,
            ],
        )
    )
    tr = body["messages"][-1]["content"][0]
    assert tr["type"] == "tool_result"
    assert tr["is_error"] is True
    assert all(b["type"] == "text" for b in tr["content"])
    assert any("ModuleNotFoundError" in b["text"] for b in tr["content"])
    assert any("omitted 1 non-text block on error tool_result" in b["text"] for b in tr["content"])

    # 2. Image-only (and whitespace + 2 images) on is_error=True -> strictly text-only, non-empty.
    img_only_err = Message(
        role="tool",
        tool_call_id="toolu_err_2",
        tool_name="custom_mcp",
        is_error=True,
        content=[TextContent(text="   "), img, img],
    )
    blocks_img_only = AnthropicClient._tool_result_blocks(img_only_err)
    assert blocks_img_only == [
        {"type": "text", "text": "[omitted 2 non-text blocks on error tool_result]"}
    ]

    # 3. Native-eligible PDF DocumentContent on is_error=True falls back to text
    #    without emitting type="document" and without burning DocumentBudget.
    budget = DocumentBudget(remaining=100_000)
    pdf_err = Message(
        role="tool",
        tool_call_id="toolu_err_3",
        tool_name="read",
        is_error=True,
        content=[TextContent(text="Failed partially"), pdf],
    )
    blocks_pdf = AnthropicClient._tool_result_blocks(
        pdf_err, document_form_=DOCUMENT_FORMS["anthropic"], document_budget_=budget
    )
    assert all(b["type"] == "text" for b in blocks_pdf)
    assert any("Failed partially" in b["text"] for b in blocks_pdf)
    assert any("report.pdf" in b["text"] for b in blocks_pdf)
    assert budget.remaining == 100_000

    # 4. Negative control: is_error=False keeps multimodal image blocks untouched!
    ok_with_img = Message(
        role="tool",
        tool_call_id="toolu_ok_1",
        tool_name="eval",
        is_error=False,
        content=[TextContent(text="rendered cleanly"), img],
    )
    ok_body = AnthropicClient()._build_body(
        ChatRequest(
            model=_spec(provider="anthropic", model_id="claude-sonnet-5-5"),
            messages=[
                Message.user("inspect"),
                Message(
                    role="assistant",
                    content=[TextContent(text="calling tool")],
                    tool_calls=[ToolCall(id="toolu_ok_1", name="eval", arguments={})],
                ),
                ok_with_img,
            ],
        )
    )
    ok_tr = ok_body["messages"][-1]["content"][0]
    assert ok_tr["type"] == "tool_result"
    assert "is_error" not in ok_tr
    assert [b["type"] for b in ok_tr["content"]] == ["text", "image"]
