"""Harness, client-version and User-Agent attribution on Radient-bound requests.

``agent-server`` reads ``X-Radient-Harness`` (``local-operator``),
``X-Radient-Client-Version`` and ``User-Agent`` to attribute usage and MAU to Local
Operator. These tests pin both halves of the contract: every Radient call family
carries grammatical attribution headers (alongside its existing auth, Content-Type
and correlation headers), and no non-Radient provider or host ever sees them.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import requests
from pydantic import SecretStr

from local_operator.classification.accounting import begin_attempt, end_attempt
from local_operator.classification.types import DecisionRequest, Question
from local_operator.classification.vendors import (
    OpenRouterVendor,
    RadientVendor,
    TypeSafeVendor,
)
from local_operator.clients import radient_attribution as attribution
from local_operator.clients.radient import RadientClient
from local_operator.clients.radient_attribution import (
    RADIENT_CLIENT_VERSION_HEADER,
    RADIENT_HARNESS,
    RADIENT_HARNESS_HEADER,
    is_radient_url,
    radient_client_headers,
)
from local_operator.harness.types import ChatRequest, Message, ModelSpec
from local_operator.providers.clients import OpenAICompatClient

VERSION_RE = re.compile(r"[A-Za-z0-9._+-]{1,32}\Z")
RADIENT_BASE = "https://api.radienthq.com/v1"


def _assert_attribution_headers(headers: Any) -> None:
    assert headers[RADIENT_HARNESS_HEADER] == RADIENT_HARNESS
    version = headers[RADIENT_CLIENT_VERSION_HEADER]
    assert VERSION_RE.match(version), version
    assert headers["User-Agent"] == f"{RADIENT_HARNESS}/{version}"


def _assert_no_attribution_headers(headers: Any) -> None:
    assert RADIENT_HARNESS_HEADER not in headers
    assert RADIENT_CLIENT_VERSION_HEADER not in headers
    assert not str(headers.get("User-Agent", "")).startswith(f"{RADIENT_HARNESS}/")


def _requests_response(
    status: int, content: bytes, content_type: str = "application/json"
) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    resp._content = content
    resp.raw = io.BytesIO(content)
    resp.headers["Content-Type"] = content_type
    return resp


# ---------------------------------------------------------------------------
# Canonical helper: grammar, caching, fallback, stdlib-only import, host gate
# ---------------------------------------------------------------------------


def test_radient_client_headers_contract_and_fresh_dict() -> None:
    first = radient_client_headers()
    _assert_attribution_headers(first)
    assert set(first) == {
        RADIENT_HARNESS_HEADER,
        RADIENT_CLIENT_VERSION_HEADER,
        "User-Agent",
    }
    first["User-Agent"] = "mutated"
    second = radient_client_headers()
    assert second["User-Agent"] != "mutated"


def test_version_lookup_is_cached_per_resolver(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_version(dist: str) -> str:
        calls.append(dist)
        return "9.8.7"

    monkeypatch.setattr(attribution, "version", fake_version)
    for _ in range(5):
        headers = radient_client_headers()
        assert headers[RADIENT_CLIENT_VERSION_HEADER] == "9.8.7"
        assert headers["User-Agent"] == "local-operator/9.8.7"
    assert calls == ["local-operator"]


@pytest.mark.parametrize(
    "raw",
    ["0.92.1", " 1.2.3rc1+dev.4 ", "0.9\r\nX-Evil: yes", "x" * 80, "", "!!!", "vérsión 1.0"],
)
def test_version_sanitization_always_matches_grammar(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setattr(attribution, "version", lambda dist: raw)
    headers = radient_client_headers()
    _assert_attribution_headers(headers)


@pytest.mark.parametrize("error", [PackageNotFoundError("local-operator"), RuntimeError("boom")])
def test_version_lookup_errors_fall_back_without_raising(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def raise_error(dist: str) -> str:
        raise error

    monkeypatch.setattr(attribution, "version", raise_error)
    _assert_attribution_headers(radient_client_headers())


def test_helper_module_adds_no_heavy_cold_imports() -> None:
    # Run in a fresh interpreter with this worktree first on sys.path: the System 1
    # decision path imports attribution helpers before latency-critical legs, so
    # importing the helper must not pull requests/httpx/pydantic or the sync client.
    worktree_root = str(Path(attribution.__file__).resolve().parents[2])
    probe = (
        "import sys;"
        "before = set(sys.modules);"
        "import local_operator.clients.radient_attribution as m;"
        "added = set(sys.modules) - before;"
        "bad = {n for n in added if n.split('.')[0] in ('requests', 'httpx', 'pydantic')};"
        "assert not bad, sorted(bad);"
        "assert 'local_operator.clients.radient' not in added;"
        "assert 'local_operator.providers.clients' not in added;"
        "assert m.radient_client_headers()['X-Radient-Harness'] == 'local-operator'"
    )
    env = dict(os.environ, PYTHONPATH=worktree_root)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://api.radienthq.com/v1/chat/completions", True),
        ("https://API.RadientHQ.com/v1/models", True),
        ("https://api.radienthq.com:443/v1/tools/speech", True),
        ("http://api.radienthq.com/v1/decisions", True),
        ("https://api.radienthq.com./v1/models", True),
        ("https://openrouter.ai/api/v1/chat/completions", False),
        ("https://api.typesafe.ai/v1/systemone", False),
        ("https://api.radienthq.com.evil.example/v1", False),
        ("https://evilapi.radienthq.com/v1", False),
        ("https://api.radienthq.com@evil.example/v1", False),
        ("https://evil.example@api.radienthq.com.evil/v1", False),
        ("api.radienthq.com/v1", False),
        ("ftp://api.radienthq.com/v1", False),
        ("https://api.radienthq.com:badport/v1", False),
        ("", False),
        (None, False),
    ],
)
def test_is_radient_url_exact_host_gate(url: str | None, expected: bool) -> None:
    assert is_radient_url(url) is expected


# ---------------------------------------------------------------------------
# RadientClient: _get_headers, bearer_headers, JSON, multipart, zip, speech
# ---------------------------------------------------------------------------


@pytest.fixture
def radient_client() -> RadientClient:
    return RadientClient(SecretStr("radient-test-key"), RADIENT_BASE)


def test_radient_client_get_headers_and_bearer_headers(radient_client: RadientClient) -> None:
    headers = radient_client._get_headers()
    _assert_attribution_headers(headers)
    assert headers["Authorization"] == "Bearer radient-test-key"
    assert headers["Content-Type"] == "application/json"
    assert headers["X-Title"] == "Local Operator"
    assert headers["HTTP-Referer"] == "https://local-operator.com"

    bearer = radient_client.bearer_headers()
    _assert_attribution_headers(bearer)
    assert bearer == headers


def test_radient_client_get_headers_without_content_type_or_key() -> None:
    client = RadientClient(None, RADIENT_BASE)
    headers = client._get_headers(content_type=None, require_api_key=False)
    _assert_attribution_headers(headers)
    assert "Content-Type" not in headers
    assert "Authorization" not in headers

    zip_headers = client._get_headers(content_type="application/zip", require_api_key=False)
    _assert_attribution_headers(zip_headers)
    assert zip_headers["Content-Type"] == "application/zip"


def test_radient_client_list_models_json_carries_attribution(radient_client: RadientClient) -> None:
    posted = MagicMock(return_value=_requests_response(200, b'{"data": []}'))
    with patch("requests.get", posted):
        radient_client.list_models()
    kwargs = posted.call_args.kwargs
    _assert_attribution_headers(kwargs["headers"])
    assert kwargs["headers"]["Authorization"] == "Bearer radient-test-key"
    assert kwargs["headers"]["Content-Type"] == "application/json"


def test_radient_client_transcription_multipart_keeps_boundary_free_headers(
    radient_client: RadientClient,
) -> None:
    body = b'{"msg": "ok", "result": {"text": "hi", "provider": "x", "status": "completed"}}'
    posted = MagicMock(return_value=_requests_response(200, body))
    with patch("requests.post", posted):
        radient_client.create_transcription(
            file_path="sample.wav",
            audio_bytes=b"RIFF-fake-wave-bytes",
            session_id="sess-123",
            client_request_id="req-123",
        )
    kwargs = posted.call_args.kwargs
    headers = kwargs["headers"]
    _assert_attribution_headers(headers)
    # Multipart MUST NOT set a fixed Content-Type (requests adds boundary itself).
    assert "Content-Type" not in headers
    assert kwargs["headers"]["Authorization"] == "Bearer radient-test-key"
    assert headers["X-Radient-Client-Session-Id"] == "sess-123"
    assert headers["X-Radient-Client-Request-Id"] == "req-123"
    assert kwargs.get("files"), "transcription must still upload multipart files"


def test_radient_client_speech_json_and_audio_carry_attribution(
    radient_client: RadientClient,
) -> None:
    json_post = MagicMock(
        return_value=_requests_response(
            200, b'{"msg": "ok", "result": {"audio_url": "https://example.invalid/a.mp3"}}'
        )
    )
    # create_speech delegates to create_speech_response (binary audio response).
    audio_post = MagicMock(
        return_value=_requests_response(200, b"ID3-binary-audio", content_type="audio/mpeg")
    )
    with patch("requests.post", audio_post):
        audio = radient_client.create_speech(input_text="hello", session_id="s1")
    assert audio == b"ID3-binary-audio"
    headers = audio_post.call_args.kwargs["headers"]
    _assert_attribution_headers(headers)
    assert headers["Content-Type"] == "application/json"
    assert headers["Authorization"] == "Bearer radient-test-key"
    assert json_post.call_count == 0


# ---------------------------------------------------------------------------
# OpenAICompatClient: chat/completions and responses, Radient gate vs others
# ---------------------------------------------------------------------------


def _chat_request(provider: str = "radient", model: str = "radient/auto") -> ChatRequest:
    return ChatRequest(
        model=ModelSpec(provider=provider, model_id=model, supports_prompt_cache=True),
        messages=[Message.user("synthetic attribution test")],
        system_blocks=["stable"],
        prompt_cache_key="000471114995",
    )


def _chat_sse() -> bytes:
    return (
        'data: {"id": "chatcmpl-a", "choices": [{"delta": {"content": "ok"}}]}\n\n'
        'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], '
        '"usage": {"prompt_tokens": 3, "completion_tokens": 1}}\n\n'
        "data: [DONE]\n\n"
    ).encode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,base,expected",
    [
        ("radient", RADIENT_BASE, True),
        ("radient-key", RADIENT_BASE, True),
        ("radient", "http://127.0.0.1:8123/v1", True),  # provider override mirrors correlation gate
        ("radient-key", "http://localhost:9999/v1", True),
        ("custom", RADIENT_BASE, True),  # custom provider targeting the Radient hub
        ("openrouter", "https://openrouter.ai/api/v1", False),
        ("openai", "https://api.openai.com/v1", False),
        ("anthropic", "https://api.anthropic.com/v1", False),
        ("deepseek", "https://api.deepseek.com/v1", False),
        ("custom", "http://127.0.0.1:8123/v1", False),  # local proxy without Radient provider/host
    ],
)
async def test_openai_compat_chat_completions_attribution_gate(
    provider: str, base: str, expected: bool
) -> None:
    wire: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        wire.append(request)
        return httpx.Response(200, content=_chat_sse())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = OpenAICompatClient(base, http_client=http)
        # Two calls stand in for sequential attempts / failover invocations.
        for _ in range(2):
            async for _event in client.stream(_chat_request(provider=provider), "sk-test"):
                pass

    assert len(wire) == 2
    for sent in wire:
        assert str(sent.url) == f"{base}/chat/completions"
        assert sent.headers["content-type"] == "application/json"
        assert sent.headers["authorization"] == "Bearer sk-test"
        if expected:
            _assert_attribution_headers(sent.headers)
            assert sent.headers["x-radient-client-session-id"] == "000471114995"
        else:
            _assert_no_attribution_headers(sent.headers)
            assert "x-radient-client-session-id" not in sent.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,base,expected",
    [
        ("radient", RADIENT_BASE, True),
        ("custom", RADIENT_BASE, True),
        ("openrouter", "https://openrouter.ai/api/v1", False),
    ],
)
async def test_openai_compat_responses_variant_attribution_gate(
    provider: str, base: str, expected: bool
) -> None:
    wire: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        wire.append(request)
        return httpx.Response(
            200,
            content=(
                'data: {"type":"response.completed","response":{"output":[],'
                '"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
            ).encode(),
        )

    request = _chat_request(provider=provider, model="some-model").model_copy(
        update={
            "model": ModelSpec(
                provider=provider, model_id="some-model", supports_responses_api=True
            )
        }
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = OpenAICompatClient(base, http_client=http, openai_api="responses")
        async for _event in client.stream(request, "sk-test"):
            pass

    assert len(wire) == 1
    assert str(wire[0].url) == f"{base}/responses"
    (
        _assert_attribution_headers(wire[0].headers)
        if expected
        else _assert_no_attribution_headers(wire[0].headers)
    )


@pytest.mark.asyncio
async def test_openai_compat_attribution_wins_over_extra_user_agent_only_on_radient() -> None:
    wire: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        wire.append(request)
        return httpx.Response(200, content=_chat_sse())

    extra = {"User-Agent": "custom-default/1.0", "X-Custom-Header": "preserved"}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        radient_wire = OpenAICompatClient(RADIENT_BASE, http_client=http, extra_headers=extra)
        async for _ in radient_wire.stream(_chat_request(provider="radient"), "sk-r"):
            pass
        other_wire = OpenAICompatClient(
            "https://openrouter.ai/api/v1", http_client=http, extra_headers=extra
        )
        async for _ in other_wire.stream(_chat_request(provider="openrouter"), "sk-o"):
            pass

    _assert_attribution_headers(wire[0].headers)
    assert wire[0].headers["x-custom-header"] == "preserved"
    assert wire[0].headers["authorization"] == "Bearer sk-r"
    assert wire[0].headers["content-type"] == "application/json"

    _assert_no_attribution_headers(wire[1].headers)
    assert wire[1].headers["user-agent"] == "custom-default/1.0"
    assert wire[1].headers["x-custom-header"] == "preserved"


# ---------------------------------------------------------------------------
# System 1 decisions: Radient leg vs TypeSafe native vs OpenRouter alpha
# ---------------------------------------------------------------------------


def _decision_request() -> DecisionRequest:
    question = Question(
        id="recommend",
        kind="choice",
        instructions="Pick one",
        criteria={"a": "Option A", "none": "None"},
    )
    return DecisionRequest(state={"request": "deploy"}, questions=(question,))


def _vendor_decision_client(wire: list[httpx.Request], status_plan: list[int]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        wire.append(request)
        status = status_plan.pop(0) if status_plan else 200
        return httpx.Response(200 if status == 200 else status, json={"model": "m", "answers": {}})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=httpx.Timeout(5.0))


@pytest.mark.asyncio
async def test_radient_decision_leg_sends_attribution_with_correlation(monkeypatch) -> None:
    wire: list[httpx.Request] = []
    client = _vendor_decision_client(wire, [])
    vendor = RadientVendor(None, client=client)
    monkeypatch.setattr(vendor, "credential", AsyncMock(return_value=SecretStr("rad-secret")))

    meter, token = begin_attempt()
    meter.session_id = "sess-dec-1"
    meter.client_request_id = "req-dec-1"
    try:
        resp = await vendor.decide(_decision_request(), timeout_s=5.0)
    finally:
        end_attempt(token)
    assert resp is not None
    assert len(wire) == 1
    sent = wire[0]
    assert str(sent.url) == "https://api.radienthq.com/v1/decisions"
    _assert_attribution_headers(sent.headers)
    assert sent.headers["authorization"] == "Bearer rad-secret"
    assert sent.headers["content-type"] == "application/json"
    assert sent.headers["x-radient-client-session-id"] == "sess-dec-1"
    assert sent.headers["x-radient-client-request-id"] == "req-dec-1"


@pytest.mark.asyncio
async def test_radient_decision_leg_retries_keep_attribution(monkeypatch) -> None:
    # 401 triggers in-place credential re-resolve and re-POST inside one decide():
    # every retry POST must carry the attribution headers, not only the first.
    wire: list[httpx.Request] = []
    client = _vendor_decision_client(wire, [401, 200])
    vendor = RadientVendor(None, client=client)
    monkeypatch.setattr(vendor, "credential", AsyncMock(return_value=SecretStr("rotated-secret")))

    await vendor.decide(_decision_request(), timeout_s=5.0)
    assert len(wire) == 2
    for sent in wire:
        _assert_attribution_headers(sent.headers)
        assert sent.headers["authorization"] == "Bearer rotated-secret"


@pytest.mark.asyncio
@pytest.mark.parametrize("leg", ["typesafe", "openrouter"])
async def test_non_radient_decision_legs_never_get_attribution(monkeypatch, leg: str) -> None:
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    wire: list[httpx.Request] = []
    client = _vendor_decision_client(wire, [])
    vendor_cls = TypeSafeVendor if leg == "typesafe" else OpenRouterVendor
    vendor = vendor_cls(None, client=client)
    monkeypatch.setattr(vendor, "credential", AsyncMock(return_value=SecretStr("other-secret")))

    # Even with a Radient correlation meter active in this context, non-Radient
    # legs must not receive Radient attribution (or correlation) headers.
    meter, token = begin_attempt()
    meter.session_id = "sess-dec-1"
    meter.client_request_id = "req-dec-1"
    try:
        await vendor.decide(_decision_request(), timeout_s=5.0)
    finally:
        end_attempt(token)

    assert len(wire) == 1
    sent = wire[0]
    _assert_no_attribution_headers(sent.headers)
    assert sent.headers["authorization"] == "Bearer other-secret"
    assert sent.headers["content-type"] == "application/json"
    assert "x-radient-client-session-id" not in sent.headers
    if leg == "typesafe":
        assert str(sent.url) == "https://api.typesafe.ai/v1/systemone"
    else:
        assert str(sent.url) == "https://openrouter.ai/api/alpha/decisions"
        # OpenRouter's own app attribution is untouched.
        assert sent.headers["http-referer"] == "https://local-operator.com"


# ---------------------------------------------------------------------------
# OAuth exchange/refresh/me and model listing / validation / usage / embeddings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_radient_oauth_exchange_and_profile_carry_attribution() -> None:
    from local_operator.providers.oauth.radient import RadientOAuthFlow

    wire: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        wire.append(request)
        if request.method == "GET":
            return httpx.Response(
                200,
                json={"result": {"identity": {"account_id": "acc-1"}, "account": {"id": "acc-1"}}},
            )
        return httpx.Response(
            200,
            json={
                "access_token": "rad-access",
                "refresh_token": "rad-refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        flow = RadientOAuthFlow(http_client=client)
        await flow.generate_auth_url("state", "http://localhost:54549/callback")
        creds = await flow.exchange_token("code", "state", "http://localhost:54549/callback")
    assert creds["access"] == "rad-access"
    assert len(wire) == 2  # token POST + /me profile GET
    for sent in wire:
        _assert_attribution_headers(sent.headers)
    assert wire[0].headers["content-type"] == "application/json"
    assert wire[1].headers["authorization"] == "Bearer rad-access"


@pytest.mark.asyncio
async def test_radient_oauth_refresh_carries_attribution() -> None:
    from local_operator.providers.oauth.radient import refresh_radient_token

    wire: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        wire.append(request)
        return httpx.Response(
            200,
            json={
                "access_token": "new-access",
                "refresh_token": "new-refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        out = await refresh_radient_token({"refresh": "old-refresh"}, http_client=client)
    assert out["access"] == "new-access"
    assert len(wire) == 1
    _assert_attribution_headers(wire[0].headers)
    assert wire[0].headers["content-type"] == "application/json"


def test_key_check_gates() -> None:
    from local_operator.providers import key_check
    from local_operator.providers.registry import get_provider_definition

    for pid in ("radient", "radient-key"):
        definition = get_provider_definition(pid)
        assert definition is not None
        res = key_check._request(definition, "sk-test")
        assert res is not None
        _url, headers = res
        _assert_attribution_headers(headers)
        assert headers["Authorization"] == "Bearer sk-test"

    for pid in ("openai", "openrouter", "deepseek"):
        definition = get_provider_definition(pid)
        assert definition is not None
        res = key_check._request(definition, "sk-test")
        assert res is not None
        _url, headers = res
        _assert_no_attribution_headers(headers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_id,base_url,expected",
    [
        ("radient", RADIENT_BASE, True),
        ("radient-key", RADIENT_BASE, True),
        ("custom", RADIENT_BASE, True),
        ("openrouter", "https://openrouter.ai/api/v1", False),
        ("custom", "http://127.0.0.1:11434/v1", False),
    ],
)
async def test_discovery_openai_compat_listing_attribution(
    provider_id: str, base_url: str, expected: bool
) -> None:
    from local_operator.model.discovery import _fetch_openai_compat, _FetchContext

    wire: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        wire.append(request)
        return httpx.Response(200, json={"data": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as sync_client:
        ctx = _FetchContext(
            provider_id=provider_id,
            base_url=base_url,
            api_key="sk-disc",
            is_oauth=False,
            account_id=None,
            client=sync_client,
            timeout=5.0,
        )
        _fetch_openai_compat(ctx)
    assert len(wire) == 1
    assert str(wire[0].url) == f"{base_url}/models"
    assert wire[0].headers["authorization"] == "Bearer sk-disc"
    if expected:
        _assert_attribution_headers(wire[0].headers)
    else:
        _assert_no_attribution_headers(wire[0].headers)


@pytest.mark.asyncio
async def test_fetch_radient_balance_and_api_embedder_attribution() -> None:
    from local_operator.providers.usage import fetch_radient_balance
    from local_operator.skills.embeddings import ApiEmbedder

    balance_wire: list[httpx.Request] = []

    def balance_handler(request: httpx.Request) -> httpx.Response:
        balance_wire.append(request)
        if request.url.path == "/v1/me":
            return httpx.Response(200, json={"result": {"account": {"tenant_id": "t_123"}}})
        return httpx.Response(200, json={"result": {"balance": "4.25"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(balance_handler)) as client:
        report = await fetch_radient_balance(client, "oauth-tok")
    assert report is not None
    # /me, /tenants/{t}/billing/credits, and best-effort /me/spend/series (whose
    # mock reply lacks buckets so balance-only fallback is used) all carry bearer
    # auth and Radient client attribution headers.
    assert len(balance_wire) == 3
    assert {r.url.path for r in balance_wire} == {
        "/v1/me",
        "/v1/tenants/t_123/billing/credits",
        "/v1/me/spend/series",
    }
    for sent in balance_wire:
        _assert_attribution_headers(sent.headers)
        assert sent.headers["authorization"] == "Bearer oauth-tok"

    embed_wire: list[httpx.Request] = []

    def embed_handler(request: httpx.Request) -> httpx.Response:
        embed_wire.append(request)
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(embed_handler)) as http:
        radient_embedder = ApiEmbedder(base_url=RADIENT_BASE, api_key="sk-emb", client=http)
        await radient_embedder.embed(["hello"])
        other_embedder = ApiEmbedder(
            base_url="https://api.openai.com/v1", api_key="sk-oai", client=http
        )
        await other_embedder.embed(["hello"])

    assert str(embed_wire[0].url) == f"{RADIENT_BASE}/embeddings"
    _assert_attribution_headers(embed_wire[0].headers)
    assert embed_wire[0].headers["authorization"] == "Bearer sk-emb"
    _assert_no_attribution_headers(embed_wire[1].headers)
