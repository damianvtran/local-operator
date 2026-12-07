"""Anthropic Context Management (`clear_thinking_20251015`, `keep: "all"`) tests.

Verifies that adaptive-thinking Anthropic requests preserve prior-turn thinking
in the cached prefix via ``context_management`` + the paired
``context-management-2025-06-27`` beta header, non-effort and Bedrock requests
omit both, and HTTP 400 refusals fail open per base URL without affecting other
endpoints or unrelated 400s.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest

from local_operator.harness.types import ChatRequest, Message, ModelSpec
from local_operator.providers import clients
from local_operator.providers.auth_store import OAuthAccess
from local_operator.providers.bedrock.client import (
    BedrockAnthropicClient,
    transform_body,
)
from local_operator.providers.clients import (
    ANTHROPIC_CONTEXT_MANAGEMENT_BETA,
    AnthropicClient,
)
from local_operator.providers.failover import ProviderError


@pytest.fixture(autouse=True)
def _reset_latches():
    clients._ANTHROPIC_DIAGNOSTICS_REFUSED[0] = False
    clients._ANTHROPIC_CONTEXT_MGMT_REFUSED.clear()
    yield
    clients._ANTHROPIC_DIAGNOSTICS_REFUSED[0] = False
    clients._ANTHROPIC_CONTEXT_MGMT_REFUSED.clear()


def _sse_ok(msg_id: str = "msg_ok") -> bytes:
    events = [
        (
            "message_start",
            {
                "message": {
                    "id": msg_id,
                    "usage": {
                        "input_tokens": 5,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                }
            },
        ),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "ok"}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
        ("message_stop", {}),
    ]
    return "".join(
        f"event: {name}\ndata: {json.dumps({'type': name, **payload})}\n\n"
        for name, payload in events
    ).encode()


def _effort_request(
    *,
    provider: str = "anthropic",
    model_id: str = "claude-sonnet-5-5",
    reasoning_effort: str | None = "medium",
    reasoning_efforts: tuple[str, ...] = ("low", "medium", "high"),
    **overrides: Any,
) -> ChatRequest:
    return ChatRequest(
        model=ModelSpec(
            provider=provider,
            model_id=model_id,
            reasoning_effort=reasoning_effort,
            reasoning_efforts=reasoning_efforts,
        ),
        system_blocks=["stable"],
        messages=[Message.user("hi")],
        **overrides,
    )


async def _collect(stream: Any) -> list[Any]:
    return [event async for event in stream]


@pytest.mark.asyncio
async def test_adaptive_thinking_attaches_context_management_and_beta_header() -> None:
    seen: list[tuple[dict[str, Any], dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((json.loads(request.content), dict(request.headers)))
        return httpx.Response(200, content=_sse_ok(), headers={"content-type": "text/event-stream"})

    client = AnthropicClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    await _collect(client.stream(_effort_request(), "sk-test"))

    assert len(seen) == 1
    body, headers = seen[0]
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "medium"}
    assert body["context_management"] == {
        "edits": [{"type": "clear_thinking_20251015", "keep": "all"}]
    }
    betas = [b.strip() for b in headers["anthropic-beta"].split(",")]
    assert "effort-2025-11-24" in betas
    assert ANTHROPIC_CONTEXT_MANAGEMENT_BETA in betas

    # OAuth keeps oauth beta alongside effort and context-management betas.
    oauth = OAuthAccess(
        access_token="oauth-tok", credential_id=1, account_id="acct-1", kind="oauth"
    )
    await _collect(client.stream(_effort_request(), None, oauth_access=oauth))
    _, oauth_headers = seen[1]
    oauth_betas = [b.strip() for b in oauth_headers["anthropic-beta"].split(",")]
    assert oauth_betas == [
        "oauth-2025-04-20",
        "effort-2025-11-24",
        ANTHROPIC_CONTEXT_MANAGEMENT_BETA,
    ]


@pytest.mark.asyncio
async def test_non_effort_request_omits_context_management_and_beta_header() -> None:
    seen: list[tuple[dict[str, Any], dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((json.loads(request.content), dict(request.headers)))
        return httpx.Response(200, content=_sse_ok(), headers={"content-type": "text/event-stream"})

    client = AnthropicClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    # No reasoning_effort set.
    await _collect(client.stream(_effort_request(reasoning_effort=None), "sk-test"))
    # reasoning_effort set on a model whose ladder does not support it.
    await _collect(
        client.stream(_effort_request(reasoning_effort="high", reasoning_efforts=()), "sk-test")
    )

    for body, headers in seen:
        assert "context_management" not in body
        assert ANTHROPIC_CONTEXT_MANAGEMENT_BETA not in headers.get("anthropic-beta", "")


def test_bedrock_never_emits_or_forwards_context_management_or_beta() -> None:
    req = _effort_request(
        provider="bedrock",
        model_id="us.anthropic.claude-sonnet-5-5-v1:0",
    )
    bedrock_client = BedrockAnthropicClient(region="us-west-2")
    body = bedrock_client._build_body(req)
    assert body["thinking"] == {"type": "adaptive"}
    assert "context_management" not in body

    # Even if first-party body + headers carry both, transform_body strips both.
    transformed = transform_body(
        {
            **body,
            "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        },
        {
            "anthropic-beta": (
                f"oauth-2025-04-20,effort-2025-11-24,{ANTHROPIC_CONTEXT_MANAGEMENT_BETA}"
            )
        },
    )
    assert "context_management" not in transformed
    assert transformed["anthropic_beta"] == ["effort-2025-11-24"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal_message",
    [
        "context_management: Extra inputs are not permitted",
        "Unsupported edit type clear_thinking_20251015",
        (
            f"Unexpected value(s) '{ANTHROPIC_CONTEXT_MANAGEMENT_BETA}' "
            "for the 'anthropic-beta' header"
        ),
    ],
)
async def test_http_400_refusal_strips_body_and_beta_latches_per_base_url_and_retries(
    refusal_message: str, caplog: pytest.LogCaptureFixture
) -> None:
    relay_url = "https://relay.example.test"
    other_url = "https://other.example.test"
    relay_seen: list[tuple[dict[str, Any], dict[str, str]]] = []
    other_seen: list[tuple[dict[str, Any], dict[str, str]]] = []

    def relay_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        headers = dict(request.headers)
        relay_seen.append((body, headers))
        if "context_management" in body or ANTHROPIC_CONTEXT_MANAGEMENT_BETA in headers.get(
            "anthropic-beta", ""
        ):
            return httpx.Response(
                400,
                json={"error": {"type": "invalid_request_error", "message": refusal_message}},
            )
        return httpx.Response(200, content=_sse_ok(), headers={"content-type": "text/event-stream"})

    def other_handler(request: httpx.Request) -> httpx.Response:
        other_seen.append((json.loads(request.content), dict(request.headers)))
        return httpx.Response(200, content=_sse_ok(), headers={"content-type": "text/event-stream"})

    relay_client = AnthropicClient(
        base_url=relay_url,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(relay_handler)),
    )
    other_client = AnthropicClient(
        base_url=other_url,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(other_handler)),
    )

    with caplog.at_level(logging.INFO, logger="local_operator.providers.clients"):
        await _collect(relay_client.stream(_effort_request(), "sk-test"))

    # Attempt 1 carried both; attempt 2 stripped both while keeping effort beta.
    assert len(relay_seen) == 2
    assert "context_management" in relay_seen[0][0]
    assert ANTHROPIC_CONTEXT_MANAGEMENT_BETA in relay_seen[0][1]["anthropic-beta"]
    assert "context_management" not in relay_seen[1][0]
    assert relay_seen[1][1]["anthropic-beta"] == "effort-2025-11-24"
    assert (relay_url, "claude-sonnet-5-5") in clients._ANTHROPIC_CONTEXT_MGMT_REFUSED
    assert sum("context_management refused" in r.message for r in caplog.records) == 1

    # Subsequent turn on the refused (base URL, model) omits both up front (zero retries).
    await _collect(relay_client.stream(_effort_request(), "sk-test"))
    assert len(relay_seen) == 3
    assert "context_management" not in relay_seen[2][0]
    assert ANTHROPIC_CONTEXT_MANAGEMENT_BETA not in relay_seen[2][1].get("anthropic-beta", "")

    # A DIFFERENT model on the SAME relay base URL is NOT suppressed by the latch.
    same_relay_other_model: list[tuple[dict[str, Any], dict[str, str]]] = []

    def relay_opus_handler(request: httpx.Request) -> httpx.Response:
        same_relay_other_model.append((json.loads(request.content), dict(request.headers)))
        return httpx.Response(200, content=_sse_ok(), headers={"content-type": "text/event-stream"})

    relay_opus_client = AnthropicClient(
        base_url=relay_url,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(relay_opus_handler)),
    )
    await _collect(relay_opus_client.stream(_effort_request(model_id="claude-opus-5-5"), "sk-test"))
    assert len(same_relay_other_model) == 1
    assert "context_management" in same_relay_other_model[0][0]
    assert ANTHROPIC_CONTEXT_MANAGEMENT_BETA in same_relay_other_model[0][1]["anthropic-beta"]

    # Another base URL is NOT affected by the relay's refusal latch either.
    await _collect(other_client.stream(_effort_request(), "sk-test"))
    assert len(other_seen) == 1
    assert "context_management" in other_seen[0][0]
    assert ANTHROPIC_CONTEXT_MANAGEMENT_BETA in other_seen[0][1]["anthropic-beta"]


@pytest.mark.asyncio
async def test_refusal_removes_anthropic_beta_header_completely_when_only_beta() -> None:
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        if "context_management" in json.loads(request.content):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "context_management: Extra inputs are not permitted",
                    }
                },
            )
        return httpx.Response(200, content=_sse_ok(), headers={"content-type": "text/event-stream"})

    client = AnthropicClient(
        base_url="https://only-beta.example.test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    body = {
        "model": "claude-sonnet-5-5",
        "stream": True,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "max_tokens": 64,
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
    }
    headers = client._headers("sk-test", context_management_beta=True)
    assert headers["anthropic-beta"] == ANTHROPIC_CONTEXT_MANAGEMENT_BETA

    async with client._open_messages_stream(body, headers, "sk-test") as (response, _):
        assert response.status_code == 200
    assert len(seen_headers) == 2
    assert "anthropic-beta" not in seen_headers[1]


@pytest.mark.asyncio
async def test_combined_diagnostics_and_context_management_refusal_converges_cleanly() -> None:
    seen: list[tuple[dict[str, Any], dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        headers = dict(request.headers)
        seen.append((body, headers))
        # First reject diagnostics, then reject context_management on retry.
        if "diagnostics" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "diagnostics: Extra inputs are not permitted",
                    }
                },
            )
        if "context_management" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "context_management: Extra inputs are not permitted",
                    }
                },
            )
        return httpx.Response(200, content=_sse_ok(), headers={"content-type": "text/event-stream"})

    client = AnthropicClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    await _collect(client.stream(_effort_request(cache_diagnostics=True), "sk-test"))

    assert len(seen) == 3
    assert ("diagnostics" in seen[0][0], "context_management" in seen[0][0]) == (True, True)
    assert ("diagnostics" in seen[1][0], "context_management" in seen[1][0]) == (False, True)
    assert ("diagnostics" in seen[2][0], "context_management" in seen[2][0]) == (False, False)
    assert ANTHROPIC_CONTEXT_MANAGEMENT_BETA not in seen[2][1].get("anthropic-beta", "")


@pytest.mark.asyncio
async def test_unrelated_http_400_does_not_latch_or_retry_context_management() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            400,
            json={"error": {"type": "invalid_request_error", "message": "max_tokens: too big"}},
        )

    client = AnthropicClient(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(ProviderError):
        await _collect(client.stream(_effort_request(), "sk-test"))

    assert calls == 1
    assert not clients._ANTHROPIC_CONTEXT_MGMT_REFUSED
