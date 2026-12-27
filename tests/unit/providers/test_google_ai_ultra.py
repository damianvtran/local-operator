"""Connect with Gemini contract tests: real loopback, encrypted store, mock Google HTTPS."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from local_operator.harness.types import (
    AbortSignal,
    ChatRequest,
    Message,
    StreamEndEvent,
    StreamTextDelta,
    StreamToolCallDelta,
    TextContent,
    ToolCall,
)
from local_operator.model.configure import build_model_spec
from local_operator.model.defaults import default_model_for
from local_operator.model.discovery import available_models
from local_operator.model.google_ai_ultra import DEFAULT_MODEL, MODELS
from local_operator.model.naming import ModelLabel, model_label
from local_operator.network.credentials.types import is_device_bound_provider
from local_operator.providers import failover
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.clients import client_for_spec
from local_operator.providers.controller import ProviderController
from local_operator.providers.failover import ProviderError, stream_with_failover
from local_operator.providers.google_ai_ultra_client import (
    ALLOWANCE_EXHAUSTED,
    INTERACTIONS_URL,
)
from local_operator.providers.google_ai_ultra_credentials import REF_FIELD, load_key
from local_operator.providers.oauth import google_ai_ultra as oauth
from local_operator.providers.oauth.callback_server import (
    ConfigurationError,
    LoginCallbacks,
    LoginCancelledError,
    LoginError,
)

PROVIDER = "google-ai-ultra"
CLIENT = "isolated-fixture.apps.googleusercontent.com"


@pytest.fixture(autouse=True)
def isolated_client(monkeypatch, tmp_path):
    monkeypatch.setenv(oauth.CLIENT_ID_ENV, CLIENT)
    monkeypatch.delenv(oauth.CLIENT_SECRET_ENV, raising=False)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture
def store(tmp_path: Path):
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    yield store
    store.close()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def _verify_proof(request: httpx.Request) -> tuple[dict[str, Any], dict[str, Any]]:
    assert str(request.url) == oauth.TOKEN_URL
    assert "Authorization" not in request.headers
    head, payload, signature = request.headers["DPoP"].split(".")
    protected = json.loads(_decode(head))
    claims = json.loads(_decode(payload))
    assert protected["typ"] == "dpop+jwt" and protected["alg"] == "ES256"
    jwk = protected["jwk"]
    assert set(jwk) == {"crv", "kty", "x", "y"}
    assert jwk["crv"] == "P-256" and jwk["kty"] == "EC"
    x, y = (int.from_bytes(_decode(jwk[k]), "big") for k in ("x", "y"))
    key = ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1()).public_key()
    raw = _decode(signature)
    assert len(raw) == 64
    r, s = (int.from_bytes(raw[i : i + 32], "big") for i in (0, 32))
    key.verify(encode_dss_signature(r, s), f"{head}.{payload}".encode(), ec.ECDSA(hashes.SHA256()))
    assert claims["htm"] == "POST" and claims["htu"] == oauth.TOKEN_URL
    assert isinstance(claims["iat"], int)
    return jwk, claims


async def _loopback(redirect_uri: str, **query: str) -> str:
    url = urlsplit(redirect_uri)
    assert url.scheme == "http" and url.hostname == "127.0.0.1"
    reader, writer = await asyncio.open_connection(url.hostname, url.port)
    try:
        writer.write(
            f"GET {url.path}?{urlencode(query)} HTTP/1.1\r\nHost: {url.netloc}\r\n\r\n".encode()
        )
        await writer.drain()
        return (await reader.read()).decode()
    finally:
        writer.close()
        await writer.wait_closed()


async def _enroll(*, sub: str, email: str, granted_seconds: int | None, wrong_audience=False):
    issuer = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub = issuer.public_key().public_numbers()
    jwk = {
        "kid": "fixture-idp",
        "kty": "RSA",
        "n": _b64(pub.n.to_bytes(256, "big")),
        "e": _b64(pub.e.to_bytes(3, "big")),
    }
    auth: dict[str, str] = {}
    enrollment: list[tuple[dict[str, Any], dict[str, Any]]] = []
    code = "fixture-local-callback-code"

    async def browser_launched(url: str, **_kwargs):
        parsed = urlsplit(url)
        assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == oauth.AUTHORIZE_URL
        auth.update({k: v[0] for k, v in parse_qs(parsed.query).items()})
        assert auth["client_id"] == CLIENT
        assert auth["scope"].split() == ["openid", "email", oauth.QUOTA_SCOPE]
        assert auth["code_challenge_method"] == "S256"
        assert auth["access_type"] == "offline" and "select_account" in auth["prompt"]
        assert auth["redirect_uri"].endswith("/oauth2callback")
        page = await _loopback(auth["redirect_uri"], code=code, state=auth["state"])
        assert "Authorization complete" in page and code not in page

    def google(request: httpx.Request) -> httpx.Response:
        if str(request.url) == oauth.JWKS_URL:
            assert "DPoP" not in request.headers and "Authorization" not in request.headers
            return httpx.Response(200, json={"keys": [jwk]})
        proof_key, claims = _verify_proof(request)
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        assert form == {
            "client_id": CLIENT,
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": auth["redirect_uri"],
            "code_verifier": form["code_verifier"],
        }
        assert auth["code_challenge"] == _b64(
            hashlib.sha256(form["code_verifier"].encode()).digest()
        )
        assert claims["jti"] == _b64(hashlib.sha256(code.encode()).digest())
        enrollment.append((proof_key, claims))
        if len(enrollment) == 1:
            assert "nonce" not in claims
            return httpx.Response(
                400, headers={"DPoP-Nonce": "challenge-one"}, json={"error": "use_dpop_nonce"}
            )
        assert proof_key == enrollment[0][0] and claims["nonce"] == "challenge-one"
        payload = {
            "iss": "https://accounts.google.com",
            "sub": sub,
            "email": email,
            "email_verified": True,
            "aud": CLIENT if not wrong_audience else "different-fixture.apps.googleusercontent.com",
            "nonce": auth["nonce"],
            "iat": int(time.time()),
            "exp": int(time.time() + 600),
        }
        encoded = ".".join(
            _b64(json.dumps(value).encode())
            for value in ({"alg": "RS256", "kid": jwk["kid"]}, payload)
        )
        signature = issuer.sign(encoded.encode(), padding.PKCS1v15(), hashes.SHA256())
        result = {
            "access_token": f"fixture-access-{sub}",
            "refresh_token": f"fixture-refresh-{sub}",
            "expires_in": 3_600,
            "scope": oauth.SCOPES,
            "token_type": "Bearer",
            "id_token": f"{encoded}.{_b64(signature)}",
        }
        if granted_seconds is not None:
            result["refresh_token_expires_in"] = granted_seconds
        return httpx.Response(200, headers={"DPoP-Nonce": "initial-refresh-nonce"}, json=result)

    async with httpx.AsyncClient(transport=httpx.MockTransport(google)) as http:
        result = await asyncio.wait_for(
            oauth.login_google_ai_ultra(
                LoginCallbacks(on_auth_url=browser_launched),
                open_browser=lambda _: None,
                http_client=http,
            ),
            timeout=5,
        )
    assert len(enrollment) == 2
    return result, enrollment[0][0]


@pytest.mark.asyncio
async def test_native_login_reenrollment_selection_and_serial_refresh(store, tmp_path, monkeypatch):
    a, _ = await _enroll(sub="account-a", email="a@example.test", granted_seconds=691_200)
    before_b = int(time.time() * 1000)
    b, proof_key = await _enroll(sub="account-b", email="b@example.test", granted_seconds=None)
    after_b = int(time.time() * 1000)
    one_week = 7 * 24 * 3_600_000
    assert a["refresh_expires"] > after_b + one_week
    assert before_b + one_week <= b["refresh_expires"] <= after_b + one_week
    row_a = store.upsert_credential(PROVIDER, a)
    row_b = store.upsert_credential(PROVIDER, b)
    assert row_a.id != row_b.id
    assert "dpop_private" not in row_b.data and row_b.data[REF_FIELD] != row_a.data[REF_FIELD]
    assert load_key(row_b.data, tmp_path) is not None
    assert load_key(row_b.data, tmp_path / "an-unenrolled-device") is None
    assert is_device_bound_provider(PROVIDER)
    first = await store.get_oauth_access(PROVIDER)
    assert first.credential_id == row_a.id
    assert store.select_google_ai_ultra_account(row_b.id)
    assert not store.select_google_ai_ultra_account(row_b.id + 900)

    refresh_claims = []

    def google(request: httpx.Request) -> httpx.Response:
        key, claims = _verify_proof(request)
        assert key == proof_key
        form = parse_qs(request.content.decode())
        assert form == {
            "client_id": [CLIENT],
            "grant_type": ["refresh_token"],
            "refresh_token": [b["refresh"]],
        }
        refresh_claims.append(claims)
        if len(refresh_claims) == 1:
            assert claims["nonce"] == "initial-refresh-nonce"
            return httpx.Response(
                400, json={"error": "use_dpop_nonce"}, headers={"DPoP-Nonce": "fresh-nonce"}
            )
        assert len(refresh_claims) == 2
        assert claims["nonce"] == "fresh-nonce" and claims["jti"] != refresh_claims[0]["jti"]
        return httpx.Response(
            200,
            headers={"DPoP-Nonce": "saved-nonce"},
            json={
                "access_token": "fixture-rotated-bearer",
                "refresh_token": "fixture-rotated-grant",
                "expires_in": 3_600,
                "token_type": "Bearer",
            },
        )

    real_refresh = oauth.refresh_google_ai_ultra
    async with httpx.AsyncClient(transport=httpx.MockTransport(google)) as http:

        async def refresh(row, *, base):
            return await real_refresh(row, base=base, http_client=http)

        monkeypatch.setattr(oauth, "refresh_google_ai_ultra", refresh)
        store._update_payload(row_b.id, lambda data: not data.update(expires=1))
        accesses = await asyncio.gather(*(store.get_oauth_access(PROVIDER) for _ in range(4)))
    assert all(access.credential_id == row_b.id for access in accesses)
    assert all(access.access_token == "fixture-rotated-bearer" for access in accesses)
    assert len(refresh_claims) == 2
    assert store.get_credential(row_b.id).data["dpop_nonce"] == "saved-nonce"
    assert store.get_credential(row_b.id).data["refresh_expires"] == b["refresh_expires"]
    assert store.get_credential(row_a.id).data["access"] == a["access"]

    reenrolled, changed_key = await _enroll(
        sub="account-b", email="new-b@example.test", granted_seconds=30_000
    )
    saved = store.upsert_credential(PROVIDER, reenrolled)
    assert changed_key != proof_key and saved.id == row_b.id
    assert saved.data["email"] == "new-b@example.test" and saved.data["selected"] is True
    assert load_key(row_b.data, tmp_path) is None
    assert store.remove_google_ai_ultra_account(saved.id)
    assert load_key(saved.data, tmp_path) is None and load_key(row_a.data, tmp_path) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["mismatch", "denied", "cancelled", "no_client", "bad_oidc"])
async def test_login_rejects_before_persistence(scenario, monkeypatch, store):
    if scenario == "bad_oidc":
        with pytest.raises(LoginError, match="couldn't complete"):
            await _enroll(
                sub="account-a", email="a@example.test", granted_seconds=None, wrong_audience=True
            )
        assert not store.list_credentials(PROVIDER)
        return
    signal = AbortSignal()
    seen = []

    async def browser_launched(url: str, **_kwargs):
        auth = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        seen.append(auth["redirect_uri"])
        if scenario == "cancelled":
            signal.abort()
            return
        if scenario == "mismatch":
            page = await _loopback(auth["redirect_uri"], code="bad", state="wrong-state")
        else:
            page = await _loopback(
                auth["redirect_uri"],
                error="access_denied",
                state=auth["state"],
                error_description="never-reflect-this",
            )
        assert "never-reflect-this" not in page

    def unexpected(request):
        pytest.fail(f"negative loopback case must not request {request.url.host}")

    if scenario == "no_client":
        monkeypatch.delenv(oauth.CLIENT_ID_ENV)
        monkeypatch.setattr(oauth, "REGISTERED_DESKTOP_CLIENT_ID", None)
    error = {"cancelled": LoginCancelledError, "no_client": ConfigurationError}.get(
        scenario, LoginError
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(unexpected)) as http:
        with pytest.raises(error) as exc:
            await asyncio.wait_for(
                oauth.login_google_ai_ultra(
                    LoginCallbacks(on_auth_url=browser_launched),
                    open_browser=lambda _: None,
                    signal=signal,
                    http_client=http,
                ),
                timeout=5,
            )
    assert "never-reflect-this" not in str(exc.value)
    assert not store.list_credentials(PROVIDER)
    if seen:
        port = urlsplit(seen[0]).port
        with pytest.raises(OSError):
            await asyncio.open_connection("127.0.0.1", port)
    else:
        assert scenario == "no_client"


def _seed(store: AuthStore, subject: str, **extra):
    key = ec.generate_private_key(ec.SECP256R1())
    return store.upsert_credential(
        PROVIDER,
        {
            "type": "oauth",
            "account_id": subject,
            "email": f"{subject}@example.test",
            "client_id": CLIENT,
            "access": f"fixture-access-{subject}",
            "refresh": f"fixture-refresh-{subject}",
            "expires": int(time.time() * 1000) + 900_000,
            "dpop_private": format(key.private_numbers().private_value, "064x"),
            **extra,
        },
    )


class FramedSSE(httpx.AsyncByteStream):
    def __init__(self, *events: dict[str, Any]):
        self.raw = (
            b"\r\n".join(
                b"event: ignored\r\ndata: " + json.dumps(event).encode() + b"\r\n"
                for event in events
            )
            + b"\r\n"
        )

    async def __aiter__(self):
        for start in range(0, len(self.raw), 37):
            yield self.raw[start : start + 37]


def _completion(status="completed"):
    return {
        "event_type": "interaction.completed",
        "interaction": {
            "status": status,
            "usage": {
                "total_input_tokens": 100,
                "total_output_tokens": 30,
                "total_cached_tokens": 20,
                "total_thought_tokens": 7,
                "total_tool_use_tokens": 3,
            },
        },
    }


def _sse(*events):
    return httpx.Response(
        200, stream=FramedSSE(*events), headers={"Content-Type": "text/event-stream"}
    )


def _text_response():
    return _sse(
        {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
        {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "Hello"}},
        {"event_type": "step.stop", "index": 0},
        _completion(),
    )


async def _stream(store, google, *messages, spec=None, session_id="fixture-only"):
    request = ChatRequest(
        model=spec or build_model_spec(PROVIDER, DEFAULT_MODEL), messages=list(messages)
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(google),
        headers={
            "X-Goog-Api-Key": "never-forward",
            "X-Goog-User-Project": "never-bill",
            "DPoP": "only-for-token-exchange",
        },
    ) as http:
        return [
            event
            async for event in stream_with_failover(
                request,
                store,
                {
                    "retry": {
                        "enabled": True,
                        "fallback_chains": {
                            PROVIDER + "/*": ["google/gemini-4-neon", "openai/gpt-6.2-sol"]
                        },
                    }
                },
                lambda model: client_for_spec(model, http_client=http),
                session_id=session_id,
            )
        ]


def _wire(request):
    assert str(request.url) == INTERACTIONS_URL and request.method == "POST"
    assert request.headers["accept"] == "text/event-stream"
    assert not {"x-goog-user-project", "x-goog-api-key", "dpop"} & set(request.headers)
    body = json.loads(request.content)
    assert body["store"] is False and body["stream"] is True
    assert not {"previous_interaction_id", "background", "continuation_token"} & set(body)
    return body


@pytest.mark.asyncio
async def test_real_driver_sse_tool_continuation_and_account_privacy(store):
    a, b = _seed(store, "A"), _seed(store, "B")
    user = Message(role="user", content=[TextContent(text="Look up the answer")])
    requests = []

    def google(request):
        body = _wire(request)
        requests.append((request.headers["Authorization"], body))
        assert body["model"] == DEFAULT_MODEL
        assert body["generation_config"]["thinking_level"] == "high"
        assert body["generation_config"]["thinking_summaries"] == "auto"
        if len(requests) == 1:
            return _sse(
                {"event_type": "step.start", "index": 0, "step": {"type": "thought"}},
                {
                    "event_type": "step.delta",
                    "index": 0,
                    "delta": {"type": "thought_signature", "signature": "signed-thought-A"},
                },
                {"event_type": "step.stop", "index": 0},
                {
                    "event_type": "step.start",
                    "index": 1,
                    "step": {
                        "type": "function_call",
                        "id": "google-call-1",
                        "name": "lookup",
                        "signature": "older-call-signature-A",
                    },
                },
                {
                    "event_type": "step.delta",
                    "index": 1,
                    "delta": {"type": "arguments_delta", "arguments": '{"key":'},
                },
                {
                    "event_type": "step.delta",
                    "index": 1,
                    "delta": {"type": "arguments_delta", "arguments": '"value"}'},
                },
                {
                    "event_type": "step.delta",
                    "index": 1,
                    "delta": {"type": "thought_signature", "signature": "signed-call-A"},
                },
                {"event_type": "step.stop", "index": 1},
                {
                    "event_type": "interaction.status_update",
                    "status": "in_progress",
                    "usage": _completion()["interaction"]["usage"],
                },
                {
                    "event_type": "interaction.completed",
                    "interaction": {"status": "requires_action"},
                },
            )
        return _text_response()

    assert store.select_google_ai_ultra_account(a.id)
    first = await _stream(store, google, user)
    call = next(event for event in first if isinstance(event, StreamToolCallDelta))
    ended = next(event for event in first if isinstance(event, StreamEndEvent))
    assert ended.stop_reason == "toolUse"
    assert ended.usage is not None
    assert (
        ended.usage.input_tokens,
        ended.usage.cache_read_tokens,
        ended.usage.output_tokens,
        ended.usage.reasoning_tokens,
    ) == (103, 20, 37, 7)
    assert ended.usage.billing_basis == "subscription_api_equivalent"
    assert call.id is not None and call.name is not None
    history = [
        user,
        Message(
            role="assistant",
            provider_payload=ended.provider_payload,
            tool_calls=[
                ToolCall(id=call.id, name=call.name, arguments=json.loads(call.argument_delta)),
            ],
        ),
        Message(
            role="tool",
            tool_call_id=call.id,
            tool_name=call.name,
            is_error=True,
            content=[TextContent(text="lookup failed")],
        ),
    ]
    second = await _stream(store, google, *history)
    assert [event.delta for event in second if isinstance(event, StreamTextDelta)] == ["Hello"]
    assert requests[1][1]["input"][1:] == [
        {"type": "thought", "signature": "signed-thought-A"},
        {
            "type": "function_call",
            "id": "google-call-1",
            "name": "lookup",
            "arguments": {"key": "value"},
            "signature": "signed-call-A",
        },
        {
            "type": "function_result",
            "call_id": "google-call-1",
            "name": "lookup",
            "result": "lookup failed",
            "is_error": True,
        },
    ]
    assert store.select_google_ai_ultra_account(b.id)
    await _stream(store, google, *history)
    assert [header for header, _ in requests] == [
        "Bearer fixture-access-A",
        "Bearer fixture-access-A",
        "Bearer fixture-access-B",
    ]
    switched = requests[-1][1]["input"]
    assert "signed-thought-A" not in json.dumps(switched)
    assert "signed-call-A" not in json.dumps(switched)
    assert switched[1]["signature"] == "skip_thought_signature_validator"


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["402", "403", "monthly", "burst", "truncated", "in_band"])
async def test_no_paid_or_sibling_fallback_and_passive_monthly_observation(store, cause):
    a, b = _seed(store, "A"), _seed(store, "B")
    store.upsert_credential("google", {"type": "api_key", "key": "fixture-paid-api-key"})
    count = 0

    def google(request):
        nonlocal count
        count += 1
        _wire(request)
        assert request.headers["Authorization"] == "Bearer fixture-access-A"
        if cause.isdigit():
            return httpx.Response(int(cause), json={"error": {"message": "never-echo-this"}})
        if cause == "monthly":
            return httpx.Response(
                429,
                headers={"Retry-After": "3"},
                json={
                    "error": {
                        "details": [
                            {
                                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                "violations": [
                                    {"quotaId": "TokensPer30DaysPerUser", "quotaValue": "100"}
                                ],
                            },
                            {
                                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                "retryDelay": "1200s",
                            },
                        ]
                    }
                },
            )
        if cause == "burst":
            return httpx.Response(
                429, headers={"Retry-After": "7"}, json={"error": {"message": "per minute burst"}}
            )
        if cause == "in_band":
            return _sse(
                {
                    "event_type": "error",
                    "error": {"code": "PERMISSION_DENIED", "message": "never-echo-this"},
                }
            )
        return _sse({"event_type": "step.start", "index": 0, "step": {"type": "model_output"}})

    with pytest.raises(ProviderError) as exc:
        await _stream(store, google, Message(role="user", content=[TextContent(text="synthetic")]))
    assert "never-echo-this" not in str(exc.value) and count == 1
    assert (exc.value.error_code == ALLOWANCE_EXHAUSTED) == (cause == "monthly")
    assert (
        exc.value.status
        == {
            "402": 402,
            "403": 403,
            "burst": 429,
            "monthly": 429,
            "truncated": None,
            "in_band": 403,
        }[cause]
    )
    if cause == "truncated":
        assert "ended the response before it was complete" in str(exc.value)
    if cause == "burst":
        assert exc.value.retry_after_ms == 7000
    controller = ProviderController(store, None)
    reports = controller.cached_usage_reports(PROVIDER)
    if cause == "monthly":
        assert "antigravity.google" in str(exc.value)
        reset = reports[0].limits[0].resets_at_ms
        assert reset is not None and reset > int(time.time() * 1000)
        assert reports[0].limits[0].amount.limit is None
        with pytest.raises(ProviderError) as blocked:
            await _stream(store, google)
        assert blocked.value.request_sent is False and count == 1
    else:
        assert "antigravity.google" not in str(exc.value)
        assert reports[0].limits == []
    sibling = store.get_credential(b.id)
    assert sibling is not None and not sibling.data.get("allowance_observation")
    selected = AuthStore.google_ai_ultra_account(store.list_credentials())
    assert selected is not None and selected.id == a.id


@pytest.mark.asyncio
@pytest.mark.parametrize("old_finishes_first", [True, False])
@pytest.mark.parametrize("newer_serves", [True, False])
async def test_ultra_allowance_follows_send_order_on_the_wire(
    store: AuthStore, monkeypatch: pytest.MonkeyPatch, old_finishes_first: bool, newer_serves: bool
):
    a, b = _seed(store, "A"), _seed(store, "B")
    assert store.select_google_ai_ultra_account(a.id)
    stamp = time.time()
    monkeypatch.setattr(
        failover, "time", SimpleNamespace(time=lambda: stamp, monotonic=time.monotonic)
    )
    started = {label: asyncio.Event() for label in ("older", "newer")}
    released = {label: asyncio.Event() for label in started}
    calls: list[str] = []
    exhausted = "older" if newer_serves else "newer"

    async def google(request: httpx.Request) -> httpx.Response:
        label = _wire(request)["input"][0]["content"][0]["text"]
        calls.append(label)
        assert request.headers["Authorization"].removeprefix("Bearer ") == a.data["access"]
        if label in started:
            started[label].set()
            await released[label].wait()
        if label == exhausted:
            return httpx.Response(
                429,
                headers={"Retry-After": "600"},
                json={"error": {"message": "You have reached your monthly allowance"}},
            )
        return _text_response()

    async def turn(label: str) -> tuple[str, bool]:
        try:
            events = await _stream(
                store,
                google,
                Message(role="user", content=[TextContent(text=label)]),
                session_id=f"fixture-{label}",
            )
        except ProviderError as error:
            assert error.status == 429 and error.error_code == ALLOWANCE_EXHAUSTED
            return "exhausted", error.request_sent is True
        assert any(
            isinstance(event, StreamEndEvent) and event.stop_reason == "stop" for event in events
        )
        return "served", True

    async with asyncio.TaskGroup() as tasks:
        old = tasks.create_task(turn("older"))
        await asyncio.wait_for(started["older"].wait(), timeout=5)
        stamp += 0.020
        new = tasks.create_task(turn("newer"))
        await asyncio.wait_for(started["newer"].wait(), timeout=5)
        pairs = [("older", old), ("newer", new)]
        if not old_finishes_first:
            pairs.reverse()
        for label, task in pairs:
            released[label].set()
            assert await task == ("exhausted" if label == exhausted else "served", True)

    controller = ProviderController(store)
    try:
        reports = {row.identity: row for row in controller.cached_usage_reports(PROVIDER)}
    finally:
        controller.close()
    assert bool(reports["A@example.test"].limits) is not newer_serves
    assert not reports["B@example.test"].limits
    assert await turn("following") == (("served", True) if newer_serves else ("exhausted", False))
    assert calls == (["older", "newer", "following"] if newer_serves else ["older", "newer"])
    assert store.get_credential(b.id) == b


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["served", "exhausted"])
async def test_ultra_equal_start_prefers_success(
    store: AuthStore, first: Literal["served", "exhausted"]
):
    a = _seed(store, "A")
    access = await store.get_oauth_access(PROVIDER)
    assert access is not None
    stamp = int(time.time() * 1000)
    assert store.record_google_ai_ultra_outcome(access, first, sent_at_ms=stamp)
    assert not store.record_google_ai_ultra_outcome(access, first, sent_at_ms=stamp)
    second = "served" if first == "exhausted" else "exhausted"
    assert store.record_google_ai_ultra_outcome(access, second, sent_at_ms=stamp) == (
        second == "served"
    )
    settled = store.get_credential(a.id)
    assert settled is not None and not settled.data.get("allowance_observation")
    assert store.record_google_ai_ultra_outcome(access, "exhausted", sent_at_ms=stamp + 1)


@pytest.mark.asyncio
async def test_ultra_replacement_keeps_display_but_rejects_old_grant_outcomes(store: AuthStore):
    a, b = _seed(store, "A"), _seed(store, "B")
    assert store.select_google_ai_ultra_account(a.id)
    old = await store.get_oauth_access(PROVIDER)
    assert old is not None
    stamp = int(time.time() * 1000)
    assert store.record_google_ai_ultra_outcome(
        old, "exhausted", sent_at_ms=stamp, retry_after_ms=60_000
    )
    prior = store.get_credential(a.id)
    assert prior is not None
    replacement = _seed(store, "A", access="new-fixture-access-A")
    assert replacement.id == a.id and replacement.data[REF_FIELD] != prior.data[REF_FIELD]
    assert replacement.data["allowance_observation"] == prior.data["allowance_observation"]
    assert not store.record_google_ai_ultra_outcome(old, "served", sent_at_ms=stamp + 1)
    assert not store.record_google_ai_ultra_outcome(old, "exhausted", sent_at_ms=stamp + 1)
    assert store.get_credential(a.id) == replacement
    new = await store.get_oauth_access(PROVIDER)
    assert new is not None and new.credential_id == replacement.id
    # A new grant owns its own clock ordering, even at/below the old watermark.
    assert store.record_google_ai_ultra_outcome(new, "served", sent_at_ms=stamp - 1)
    settled = store.get_credential(a.id)
    assert settled is not None and not settled.data.get("allowance_observation")
    assert store.get_credential(b.id) == b


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["expired", "revoked", "different_client"])
async def test_unusable_selected_grant_is_never_reused_or_replaced(store, monkeypatch, cause):
    a = _seed(
        store,
        "A",
        expires=1 if cause == "revoked" else int(time.time() * 1000) + 900_000,
        refresh_expires=1 if cause == "expired" else None,
        client_id=(
            "different-fixture.apps.googleusercontent.com"
            if cause == "different_client"
            else CLIENT
        ),
    )
    b = _seed(store, "B")
    assert store.select_google_ai_ultra_account(a.id)
    presented = []

    def token_endpoint(request):
        assert str(request.url) == oauth.TOKEN_URL
        presented.append(parse_qs(request.content.decode())["refresh_token"])
        return httpx.Response(400, json={"error": "invalid_grant", "error_description": "private"})

    def inference(request):
        _wire(request)
        assert request.headers["Authorization"].removeprefix("Bearer ") == b.data["access"]
        return _text_response()

    real_refresh = oauth.refresh_google_ai_ultra
    async with httpx.AsyncClient(transport=httpx.MockTransport(token_endpoint)) as http:

        async def refresh(credential, *, base):
            return await real_refresh(credential, base=base, http_client=http)

        monkeypatch.setattr(oauth, "refresh_google_ai_ultra", refresh)
        for _ in range(2):
            with pytest.raises(ProviderError) as error:
                await _stream(store, inference)
            assert error.value.request_sent is False
            assert "private" not in str(error.value)
    assert presented == ([[a.data["refresh"]]] if cause == "revoked" else [])
    assert store.grant_is_dead(a.id) is (cause != "different_client")
    assert not store.grant_is_dead(b.id)
    assert store.select_google_ai_ultra_account(b.id)
    events = await _stream(store, inference)
    assert any(isinstance(event, StreamEndEvent) for event in events)


@pytest.mark.asyncio
async def test_fixed_catalogue_including_effort_and_no_credential_reads(store):
    _seed(store, "A", expires=1)
    controller = ProviderController(store, None)
    assert await controller.listing_credential(PROVIDER, read_only=True) == (None, False, None)
    rows, source = available_models(PROVIDER, api_key=None)
    assert source == "static" and {row.id for row in rows} == set(MODELS)
    assert default_model_for(PROVIDER) == DEFAULT_MODEL
    for row in rows:
        spec = build_model_spec(PROVIDER, row.id)
        assert not spec.supports_images and not spec.supports_audio_input
        assert spec.reasoning_efforts == MODELS[row.id].thinking_levels
        assert spec.reasoning_effort == MODELS[row.id].default_thinking


def test_display_labels_stay_distinct_from_ai_studio_and_vertex() -> None:
    ultra = model_label(PROVIDER, "gemini-4-neon")
    studio = model_label("google", "gemini-4-neon")
    vertex = model_label("google-vertex", "gemini-4-neon")

    assert ultra == ModelLabel(full="Ultra 4 Neon", compact="Ultra 4 Neon")
    assert studio == ModelLabel(full="Gemini 4 Neon", compact="Gemini 4 Neon")
    assert vertex == ModelLabel(full="Vertex Gemini 4 Neon", compact="gemini-4-neon")
    assert len({ultra.full, studio.full, vertex.full}) == 3
    assert len({ultra.compact, studio.compact, vertex.compact}) == 3


@pytest.mark.asyncio
async def test_completed_stream_reaches_shared_analytics_db(store, tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    from local_operator.analytics import recorder as recorder_module
    from local_operator.analytics.store import AnalyticsStore
    from local_operator.model.configure import SessionStreamFn

    _seed(store, "A")
    analytics_path = tmp_path / "isolated-analytics.db"
    recorder = recorder_module.AnalyticsRecorder(
        AnalyticsStore(analytics_path), maintenance_root=tmp_path
    )
    monkeypatch.setattr(recorder_module, "_recorder", recorder)

    def google(request):
        _wire(request)
        return _text_response()

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(google)) as http:
            stream = SessionStreamFn(store, {}, "synthetic-ultra-analytics", http_client=http)
            request = ChatRequest(
                model=build_model_spec(PROVIDER, DEFAULT_MODEL),
                messages=[Message(role="user", content=[TextContent(text="synthetic")])],
            )
            try:
                events = [event async for event in stream(request, AbortSignal())]
                assert any(isinstance(event, StreamEndEvent) for event in events)
            finally:
                await stream.close()
        recorder.flush_for_test()
        with closing(sqlite3.connect(analytics_path)) as db:
            saved = db.execute(
                "SELECT provider, model_id, input_tokens, cache_read_tokens, output_tokens, "
                "reasoning_tokens, billing_basis FROM calls WHERE session_id = ?",
                ("synthetic-ultra-analytics",),
            ).fetchall()
        assert saved == [(PROVIDER, DEFAULT_MODEL, 103, 20, 37, 7, "subscription_api_equivalent")]
    finally:
        recorder.close()


@pytest.mark.asyncio
async def test_desktop_account_selector_and_static_model_route(store, tmp_path, monkeypatch):
    from fastapi import FastAPI

    from local_operator.config import ConfigManager
    from local_operator.env import get_env_config
    from local_operator.providers.usage import USAGE_PROVIDERS, usage_supported
    from local_operator.server.routes import auth, desktop_catalogues, models

    a, b = _seed(store, "A"), _seed(store, "B")
    # `google` is now a metered API-key usage provider (usage_supported('google')
    # is True, so a stored google key makes it usage_reportable and flips
    # probe_available). Use a genuinely non-usage API-key provider for the
    # foreign non-queryable account row.
    foreign_provider = "ollama"
    assert usage_supported(foreign_provider) is False
    assert foreign_provider not in USAGE_PROVIDERS
    foreign = store.upsert_credential(
        foreign_provider, {"type": "api_key", "key": "fixture-foreign-key"}
    )
    gate = "isolated-desktop-test-capability"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", gate)
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.state.env_config = get_env_config()
    app.include_router(auth.router)
    app.include_router(models.router)
    app.include_router(desktop_catalogues.router)

    def refuse_any_refresh(*args, **kwargs):
        pytest.fail("a desktop metadata read asked to resolve an Ultra account")

    monkeypatch.setattr(AuthStore, "_resolve_google_ai_ultra", refuse_any_refresh)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            path = f"/v1/auth/accounts/{b.id}/select"
            assert (await client.post(path)).status_code == 401
            client.headers["Authorization"] = f"Bearer {gate}"
            assert (await client.post(f"/v1/auth/accounts/{foreign.id}/select")).status_code == 404
            assert (await client.post("/v1/auth/accounts/999999/select")).status_code == 404
            selected = (await client.post(path)).json()
            assert selected["result"] == {"id": b.id, "selected": True}
            schema = app.openapi()
            assert "post" in schema["paths"]["/v1/auth/accounts/{account_id}/select"]
            account_schema = schema["components"]["schemas"]["StoredAccountStatus"]
            assert "selected" in account_schema["properties"]
            catalog = (await client.get("/v1/auth/providers")).json()["result"]["providers"]
            provider = next(row for row in catalog if row["id"] == PROVIDER)
            assert len(provider["auth_methods"]) == 1
            assert provider["auth_methods"][0]["kind"] == "browser"
            assert provider["auth_methods"][0]["label"] == "Sign in with Google"
            listing = await client.get("/v1/models", params={"provider": PROVIDER})
            assert listing.status_code == 200
            assert {row["id"] for row in listing.json()["result"]["models"]} == set(MODELS)
            status = await client.get("/v1/auth/status")
            assert status.status_code == 200
            rows = {row["id"]: row for row in status.json()["result"]["accounts"]}
            assert rows[a.id]["selected"] is False and rows[b.id]["selected"] is True
            assert "selected" not in rows[foreign.id]
            assert not {"access", "refresh", "dpop_secret_ref"} & rows[b.id].keys()
            assert (await client.delete(f"/v1/auth/accounts/{a.id}")).status_code == 200
            assert store.get_credential(b.id) is not None and store.get_credential(a.id) is None

            census = await client.get("/v1/desktop/usage")
            assert census.status_code == 200
            first = census.json()["result"]
            assert first["probe_available"] is False
            assert first["source"] == "cached"
            assert [row["provider"] for row in first["reports"]] == [PROVIDER]
            # A real queryable provider with no cached usage rows must not be
            # lost just because the cached payload still only contains Ultra.
            store.upsert_credential("deepseek", {"type": "api_key", "key": "fixture-cold"})
            mixed = await client.get("/v1/desktop/usage")
            assert mixed.status_code == 200
            second = mixed.json()["result"]
            assert second["probe_available"] is True and second["reports"] == first["reports"]
    finally:
        host = getattr(app.state, "desktop_auth", None)
        if host is not None:
            await host.close()


@pytest.mark.asyncio
async def test_phone_usage_reads_without_refresh_or_disclosing_google_identity(store, tmp_path):
    from local_operator.mobile.daemon import _phone_usage_projection

    a = _seed(store, "A")
    _seed(store, "B", expires=1)  # passive usage must never try to refresh B
    access = await store.get_oauth_access(PROVIDER)
    assert access is not None
    assert store.record_google_ai_ultra_outcome(
        access, "exhausted", sent_at_ms=int(time.time() * 1000)
    )
    assert access.credential_id == a.id
    # Force the no-usage-cache path, with an auth store reopened in read-only mode.
    cache = tmp_path / "never-created-usage.db"
    controller = ProviderController.read_only_for_persisted_usage(tmp_path / "auth.db", cache)
    try:
        snapshot = controller.cached_persisted_usage_reports_read_only(PROVIDER)
        assert not snapshot.unavailable
        assert len(snapshot.reports) == 2
        payload = _phone_usage_projection(snapshot.reports)
        text = json.dumps(payload)
        assert "Google reported that this account reached its monthly allowance" in text
        assert "Google does not provide a remaining allowance" in text
        assert "@example" not in text and "fixture-access" not in text
        assert not cache.exists()
    finally:
        controller.close()


def test_login_catalog_refreshes_on_active_locale_without_reading_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Locale switches refresh login catalog copy from the active locale, never config."""
    from local_operator.i18n import resolve, text
    from local_operator.providers import login_catalog

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("login_catalog refresh must not resolve configured language")

    monkeypatch.setattr(resolve, "resolve_language", forbidden)
    monkeypatch.setattr(resolve, "config_value", forbidden)

    previous = text.active_locale()
    try:
        text.set_active_locale("en")
        text.set_active_locale("fr")
        assert login_catalog.DESCRIPTIONS[PROVIDER] == "Se connecter avec Google"
        assert login_catalog.PICKER_DESCRIPTIONS[PROVIDER] == "Se connecter avec Google"

        text.set_active_locale("en")
        assert login_catalog.DESCRIPTIONS[PROVIDER] == "Sign in with Google"
        assert login_catalog.PICKER_DESCRIPTIONS[PROVIDER] == "Sign in with Google"
    finally:
        text.set_active_locale(previous)
