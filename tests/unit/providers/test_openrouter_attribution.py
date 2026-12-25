"""Coverage for direct OpenRouter app attribution across provider surfaces."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import SecretStr

from local_operator.harness.types import ChatRequest, Message, ModelSpec
from local_operator.providers import clients as clients_mod
from local_operator.providers.clients import OpenAICompatClient, client_for_spec
from local_operator.providers.openrouter_attribution import (
    OPENROUTER_APP_TITLE,
    OPENROUTER_CATEGORIES,
    OPENROUTER_REFERER,
    is_openrouter_url,
    openrouter_attribution_headers,
)

EXPECTED_HEADERS = {
    "HTTP-Referer": "https://local-operator.com",
    "X-OpenRouter-Title": "Local Operator",
    "X-Title": "Local Operator",
    "X-OpenRouter-Categories": "cli-agent,personal-agent",
}


def _assert_wire_attribution(headers: httpx.Headers) -> None:
    for key, value in EXPECTED_HEADERS.items():
        assert headers.get(key) == value, f"missing/incorrect {key} on wire: {dict(headers)}"
    assert headers.get("Authorization") == "Bearer " + "sk-or-synthetic"


def _sse(payloads: list[dict[str, Any]]) -> bytes:
    body = "".join(f"data: {json.dumps(item)}\n\n" for item in payloads).encode()
    return body + b"data: [DONE]\n\n"


def _chat_sse() -> bytes:
    return _sse(
        [
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}],
            },
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        ]
    )


def _responses_sse() -> bytes:
    return _sse(
        [
            {"type": "response.output_text.delta", "delta": "ok"},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "object": "response",
                    "output": [],
                    "usage": {"input_tokens": 3, "output_tokens": 1},
                },
            },
        ]
    )


def test_constants_and_fresh_header_dicts() -> None:
    assert OPENROUTER_REFERER == "https://local-operator.com"
    assert OPENROUTER_APP_TITLE == "Local Operator"
    assert OPENROUTER_CATEGORIES == "cli-agent,personal-agent"
    assert openrouter_attribution_headers() == EXPECTED_HEADERS
    assert set(openrouter_attribution_headers()) == set(EXPECTED_HEADERS)
    assert "X-OpenRouter-App-Visibility" not in openrouter_attribution_headers()

    first = openrouter_attribution_headers()
    first["HTTP-Referer"] = "https://mutated.example"
    first["extra"] = "1"
    assert openrouter_attribution_headers() == EXPECTED_HEADERS
    # Re-export from providers.clients stays the exact same callable.
    assert clients_mod.openrouter_attribution_headers is openrouter_attribution_headers


@pytest.mark.parametrize(
    "url",
    [
        "https://openrouter.ai/api/v1",
        "https://openrouter.ai",
        "https://OPENROUTER.AI/api/v1",
        "http://openrouter.ai:80/api/v1",
        "https://api.openrouter.ai/v1",
        "https://openrouter.ai./api/v1",
        "https://api.openrouter.ai./v1",
    ],
)
def test_is_openrouter_url_accepts_openrouter_http_urls(url: str) -> None:
    assert is_openrouter_url(url) is True


@pytest.mark.parametrize(
    "url",
    [
        "https://openrouter.ai.evil.example/v1",
        "https://myopenrouter.ai/v1",
        "https://notopenrouter.ai/v1",
        "https://api.radienthq.com/v1",
        "http://localhost:11434/v1",
        "http://127.0.0.1:11434/v1",
        None,
        "",
        "openrouter.ai/api/v1",
        "not a url",
        "://openrouter.ai/v1",
        "ftp://openrouter.ai/v1",
        "https://openrouter.ai@evil.example/v1",
        "https://evil.example@openrouter.ai.evil.test/v1",
        "https://openrouter.ai.evil.test/@openrouter.ai",
        "https://[::1/v1",
        "https://openrouter.ai:badport/v1",
        "https://",
        "https://.openrouter.ai/v1",
        "https://./v1",
        "https://user@openrouter.ai@evil.com/v1",
    ],
)
def test_is_openrouter_url_rejects_non_openrouter_and_malformed(url: str | None) -> None:
    assert is_openrouter_url(url) is False


def test_client_for_spec_extra_headers_by_provider_and_host() -> None:
    direct = client_for_spec(
        ModelSpec(provider="openrouter", model_id="anthropic/claude-3.5-sonnet")
    )
    assert isinstance(direct, OpenAICompatClient)
    assert direct._extra_headers == EXPECTED_HEADERS

    compat_or = client_for_spec(
        ModelSpec(
            provider="openai-compatible",
            model_id="openai/gpt-4o-mini",
            base_url="https://openrouter.ai/api/v1",
        ),
        openrouter_api="responses",
        openrouter_provider_preferences={"sort": "price"},
    )
    assert isinstance(compat_or, OpenAICompatClient)
    assert compat_or._extra_headers == EXPECTED_HEADERS
    # Attribution only: body dialect and routing prefs must not change for custom specs.
    assert compat_or._openai_api == "chat_completions"
    assert compat_or._openrouter_provider_preferences is None

    for provider, base_url in [
        ("openai-compatible", "https://api.openai.com/v1"),
        ("openai-compatible", "https://openrouter.ai.evil.example/v1"),
        ("openai-compatible", "https://myopenrouter.ai/v1"),
        ("radient", "https://api.radienthq.com/v1"),
        ("radient-key", "https://api.radienthq.com/v1"),
        ("kimi", "https://api.moonshot.ai/v1"),
    ]:
        client = client_for_spec(
            ModelSpec(provider=provider, model_id="test-model", base_url=base_url)
        )
        assert isinstance(client, OpenAICompatClient)
        wire_headers = client._headers("sk-test")
        assert "HTTP-Referer" not in wire_headers
        assert not any(key.startswith("X-OpenRouter-") for key in wire_headers)
        if provider in ("radient", "radient-key", "openai-compatible"):
            assert client._extra_headers == {}


@pytest.mark.asyncio
async def test_openai_compat_wire_chat_and_responses_carry_attribution() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/responses"):
            return httpx.Response(
                200, content=_responses_sse(), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(
            200, content=_chat_sse(), headers={"content-type": "text/event-stream"}
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    chat_client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        http_client=http,
        extra_headers=openrouter_attribution_headers(),
        openai_api="chat_completions",
    )
    spec = ModelSpec(provider="openrouter", model_id="openai/gpt-4o")
    _ = [
        event
        async for event in chat_client.stream(
            ChatRequest(model=spec, messages=[Message.user("hi")]), "sk-or-synthetic"
        )
    ]

    resp_client = OpenAICompatClient(
        "https://openrouter.ai/api/v1",
        http_client=http,
        extra_headers=openrouter_attribution_headers(),
        openai_api="responses",
    )
    _ = [
        event
        async for event in resp_client.stream(
            ChatRequest(model=spec, messages=[Message.user("hi")]), "sk-or-synthetic"
        )
    ]

    assert [str(r.url) for r in seen] == [
        "https://openrouter.ai/api/v1/chat/completions",
        "https://openrouter.ai/api/v1/responses",
    ]
    for request in seen:
        _assert_wire_attribution(request.headers)


@pytest.mark.asyncio
async def test_client_for_spec_openai_compatible_openrouter_url_sends_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `openai-compatible` has an endpoint-identity guard in _stream_once; pin its
    # configured base to the spec's base so the request reaches the transport.
    monkeypatch.setattr(
        "local_operator.providers.local.resolve_base_url",
        lambda provider, **kwargs: "https://openrouter.ai/api/v1",
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, content=_chat_sse(), headers={"content-type": "text/event-stream"}
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    spec = ModelSpec(
        provider="openai-compatible",
        model_id="openai/gpt-4o-mini",
        base_url="https://openrouter.ai/api/v1",
    )
    client = client_for_spec(
        spec,
        http_client=http,
        openrouter_provider_preferences={"sort": "throughput"},
    )
    assert isinstance(client, OpenAICompatClient)
    _ = [
        event
        async for event in client.stream(
            ChatRequest(model=spec, messages=[Message.user("hi")]), "sk-or-synthetic"
        )
    ]

    assert len(seen) == 1
    _assert_wire_attribution(seen[0].headers)
    # Plain chat dialect: OpenRouter routing preferences never leak onto custom specs.
    assert "provider" not in json.loads(seen[0].content)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["radient", "radient-key"])
async def test_client_for_spec_radient_wire_has_no_openrouter_attribution(provider: str) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, content=_chat_sse(), headers={"content-type": "text/event-stream"}
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    spec = ModelSpec(provider=provider, model_id="auto")
    client = client_for_spec(spec, http_client=http)
    assert isinstance(client, OpenAICompatClient)
    _ = [
        event
        async for event in client.stream(
            ChatRequest(model=spec, messages=[Message.user("hi")]), "radient-token"
        )
    ]

    assert len(seen) == 1
    assert seen[0].url.host == "api.radienthq.com"
    assert seen[0].headers.get("HTTP-Referer") is None
    assert not any(k.lower().startswith("x-openrouter-") for k in seen[0].headers)


def test_list_models_and_validation_endpoint_share_attribution() -> None:
    from local_operator.clients._http import MODEL_LIST_TIMEOUT
    from local_operator.clients.openrouter import OpenRouterClient
    from local_operator.model.configure import VALIDATION_ENDPOINTS

    client = OpenRouterClient(SecretStr("sk-or-list"), base_url="https://openrouter.ai/api/v1")
    assert client.app_title == OPENROUTER_APP_TITLE
    assert client.http_referer == OPENROUTER_REFERER

    mock_get = MagicMock()
    mock_get.return_value.status_code = 200
    mock_get.return_value.json.return_value = {"data": []}
    with patch("requests.get", mock_get):
        client.list_models()

    headers = mock_get.call_args.kwargs["headers"]
    assert headers == {
        **EXPECTED_HEADERS,
        "Authorization": "Bearer sk-or-list",
        "Content-Type": "application/json",
    }
    mock_get.assert_called_once_with(
        "https://openrouter.ai/api/v1/models",
        headers=headers,
        timeout=MODEL_LIST_TIMEOUT,
    )

    assert VALIDATION_ENDPOINTS["openrouter"].extra_headers == openrouter_attribution_headers()
    assert VALIDATION_ENDPOINTS["radient"].extra_headers == {}
    assert VALIDATION_ENDPOINTS["openai"].extra_headers == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://openrouter.ai/api/v1", True),
        ("https://OPENROUTER.AI/api/v1", True),
        ("https://not-openrouter.ai/v1", False),
        ("https://openrouter.ai.evil.example/v1", False),
        ("https://api.radienthq.com/v1", False),
    ],
)
async def test_embeddings_attribution_uses_exact_openrouter_hostname(
    base_url: str, expected: bool
) -> None:
    from local_operator.skills.embeddings import ApiEmbedder

    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update({k.lower(): v for k, v in request.headers.items()})
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    embedder = ApiEmbedder(base_url=base_url, api_key="sk-test", client=http)
    await embedder.embed(["hello"])

    assert (captured.get("http-referer") == OPENROUTER_REFERER) is expected
    assert ("x-openrouter-title" in captured) is expected
    assert ("x-openrouter-categories" in captured) is expected
    assert captured.get("authorization") == "Bearer sk-test"
