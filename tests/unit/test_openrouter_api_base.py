"""Tests for ``OPENROUTER_API_BASE`` environment override across OpenRouter surfaces."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from pydantic import SecretStr

from local_operator.clients.openrouter import OpenRouterClient
from local_operator.env import (
    DEFAULT_OPENROUTER_API_BASE,
    EnvConfig,
    get_env_config,
    normalize_http_base_url,
    normalize_openrouter_api_base,
    resolve_openrouter_api_base,
)
from local_operator.harness.types import ChatRequest, Message
from local_operator.model import discovery
from local_operator.model.configure import (
    build_model_spec,
    configure_model,
    validate_model,
)
from local_operator.providers import key_check
from local_operator.providers.clients import OpenAICompatClient, client_for_spec
from local_operator.providers.local import resolve_base_url
from local_operator.providers.registry import get_provider_definition


@pytest.fixture
def config_root(tmp_path: Path) -> Path:
    root = tmp_path / "config"
    root.mkdir()
    return root


def test_env_config_reads_openrouter_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """``EnvConfig`` / ``get_env_config`` parses, trims, and validates ``OPENROUTER_API_BASE``."""
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    assert EnvConfig().openrouter_api_base is None
    assert get_env_config().openrouter_api_base is None
    assert normalize_openrouter_api_base is normalize_http_base_url
    assert resolve_openrouter_api_base() == DEFAULT_OPENROUTER_API_BASE

    # Exact path (including /api/v1) is preserved verbatim without rewriting.
    monkeypatch.setenv("OPENROUTER_API_BASE", "http://127.0.0.1:18080/api/v1")
    assert get_env_config().openrouter_api_base == "http://127.0.0.1:18080/api/v1"
    assert resolve_openrouter_api_base() == "http://127.0.0.1:18080/api/v1"

    # Surrounding whitespace and trailing slashes are stripped.
    monkeypatch.setenv("OPENROUTER_API_BASE", "  http://127.0.0.1:18080/api/v1///  ")
    assert get_env_config().openrouter_api_base == "http://127.0.0.1:18080/api/v1"

    # Custom paths (/v1, bare host, IPv6 loopback) are never rewritten.
    monkeypatch.setenv("OPENROUTER_API_BASE", "http://127.0.0.1:18080/v1/")
    assert get_env_config().openrouter_api_base == "http://127.0.0.1:18080/v1"
    monkeypatch.setenv("OPENROUTER_API_BASE", "http://127.0.0.1:18080/")
    assert get_env_config().openrouter_api_base == "http://127.0.0.1:18080"
    monkeypatch.setenv("OPENROUTER_API_BASE", "http://[::1]:18080/api/v1/")
    assert get_env_config().openrouter_api_base == "http://[::1]:18080/api/v1"

    # Empty / whitespace-only values resolve to None -> canonical default.
    for blank in ("", "   ", "\t\n"):
        monkeypatch.setenv("OPENROUTER_API_BASE", blank)
        assert get_env_config().openrouter_api_base is None
        assert resolve_openrouter_api_base() == DEFAULT_OPENROUTER_API_BASE

    # Malformed or non-HTTP(S) values fail closed.
    for bad in (
        "file:///etc/passwd",
        "ftp://127.0.0.1:18080/api/v1",
        "not-a-url",
        "http://user:pw@127.0.0.1:18080/api/v1",
        "http://127.0.0.1:18080/api/v1?q=1",
        "http://127.0.0.1:18080/api/v1#frag",
        "http://127.0.0.1:0/api/v1",
        "http://127.0.0.1:65536/api/v1",
    ):
        assert normalize_openrouter_api_base(bad) is None
        monkeypatch.setenv("OPENROUTER_API_BASE", bad)
        assert get_env_config().openrouter_api_base is None
        assert resolve_openrouter_api_base() == DEFAULT_OPENROUTER_API_BASE


def test_resolve_openrouter_api_base_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit arg > ``OPENROUTER_API_BASE`` > ``OPENROUTER_BASE_URL`` > default."""
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    assert resolve_openrouter_api_base() == DEFAULT_OPENROUTER_API_BASE

    monkeypatch.setenv("OPENROUTER_BASE_URL", "http://127.0.0.1:18081/v1/")
    assert resolve_openrouter_api_base() == "http://127.0.0.1:18081/v1"

    monkeypatch.setenv("OPENROUTER_API_BASE", "http://127.0.0.1:18080/api/v1/")
    assert resolve_openrouter_api_base() == "http://127.0.0.1:18080/api/v1"

    assert (
        resolve_openrouter_api_base("https://explicit.example/api/v1/")
        == "https://explicit.example/api/v1"
    )

    # Invalid OPENROUTER_API_BASE falls back cleanly to valid OPENROUTER_BASE_URL.
    monkeypatch.setenv("OPENROUTER_API_BASE", "file:///etc/passwd")
    assert resolve_openrouter_api_base() == "http://127.0.0.1:18081/v1"


def test_configure_model_honors_openrouter_api_base(
    config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``configure_model`` and ``build_model_spec`` apply ``OPENROUTER_API_BASE``."""
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    default_cfg = configure_model("openrouter", "openai/gpt-6.2-sol", config_root)
    assert default_cfg.spec.base_url == DEFAULT_OPENROUTER_API_BASE
    assert build_model_spec("openrouter", "openai/gpt-6.2-sol").base_url == (
        DEFAULT_OPENROUTER_API_BASE
    )

    # Env var works with both env_config=None and env_config=get_env_config().
    monkeypatch.setenv("OPENROUTER_API_BASE", "http://127.0.0.1:18080/api/v1/")
    assert (
        configure_model("openrouter", "openai/gpt-6.2-sol", config_root).spec.base_url
        == "http://127.0.0.1:18080/api/v1"
    )
    assert (
        configure_model(
            "openrouter",
            "openai/gpt-6.2-sol",
            config_root,
            env_config=get_env_config(),
        ).spec.base_url
        == "http://127.0.0.1:18080/api/v1"
    )
    assert (
        build_model_spec("openrouter", "openai/gpt-6.2-sol").base_url
        == "http://127.0.0.1:18080/api/v1"
    )
    # Radient must not inherit OPENROUTER_API_BASE.
    assert build_model_spec("radient", "openai/gpt-6.2-sol").base_url != (
        "http://127.0.0.1:18080/api/v1"
    )

    # Explicit EnvConfig dependency injection overrides even when env is unset.
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    injected = EnvConfig(openrouter_api_base="http://127.0.0.1:18080/api/v1/")
    assert (
        configure_model(
            "openrouter",
            "openai/gpt-6.2-sol",
            config_root,
            env_config=injected,
        ).spec.base_url
        == "http://127.0.0.1:18080/api/v1"
    )

    # Minimal stub env_config without openrouter_api_base stays safe.
    stub_env = SimpleNamespace()
    assert (
        configure_model(
            "openrouter",
            "openai/gpt-6.2-sol",
            config_root,
            env_config=stub_env,  # type: ignore[arg-type]
        ).spec.base_url
        == DEFAULT_OPENROUTER_API_BASE
    )


@pytest.mark.asyncio
async def test_client_for_spec_routes_openrouter_requests_to_loopback_shim(
    config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real loopback proof: ``OPENROUTER_API_BASE`` routes wire requests to the shim."""
    captured: list[dict[str, object]] = []

    class _ShimHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            captured.append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "title": self.headers.get("X-OpenRouter-Title"),
                    "body": json.loads(raw),
                }
            )
            chunks = [
                {
                    "id": "chatcmpl-shim",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "shim ok"}}],
                },
                {
                    "id": "chatcmpl-shim",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                },
            ]
            payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            encoded = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = HTTPServer(("127.0.0.1", 0), _ShimHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        shim_base = f"http://127.0.0.1:{port}/api/v1"
        monkeypatch.setenv("OPENROUTER_API_BASE", shim_base)

        cfg = configure_model(
            "openrouter",
            "openai/gpt-6.2-sol",
            config_root,
            env_config=get_env_config(),
        )
        assert cfg.spec.base_url == shim_base

        async with httpx.AsyncClient(trust_env=False) as http:
            client = client_for_spec(cfg.spec, http_client=http)
            assert isinstance(client, OpenAICompatClient)
            assert client._base_url == shim_base
            assert client._oauth_base_url is None

            req = ChatRequest(
                model=cfg.spec,
                messages=[Message.user("ping shim")],
            )
            text_parts: list[str] = []
            async for event in client.stream(req, "sk-or-shim-token", None):
                if getattr(event, "type", None) == "text_delta":
                    text_parts.append(str(getattr(event, "delta", "")))

        assert "".join(text_parts) == "shim ok"
        assert len(captured) == 1
        assert captured[0]["path"] == "/api/v1/chat/completions"
        assert captured[0]["authorization"] == "Bearer sk-or-shim-token"
        assert captured[0]["title"] == "Local Operator"
        assert captured[0]["body"]["model"] == "openai/gpt-6.2-sol"  # type: ignore[index]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_openrouter_client_and_aux_paths_honor_openrouter_api_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``OpenRouterClient``, validation, discovery, and key check honor ``OPENROUTER_API_BASE``."""
    seen_paths: list[str] = []

    class _ListingHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            seen_paths.append(self.path)
            payload = json.dumps(
                {
                    "data": [
                        {
                            "id": "shim/test-model",
                            "name": "Shim Test Model",
                            "description": "Served by local shim",
                            "context_length": 64000,
                            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), _ListingHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        shim_base = f"http://127.0.0.1:{port}/api/v1"
        monkeypatch.setenv("OPENROUTER_API_BASE", f"{shim_base}/")

        # 1. OpenRouterClient default base_url honors OPENROUTER_API_BASE.
        client = OpenRouterClient(SecretStr("sk-or-test"))
        assert client.base_url == shim_base
        models = client.list_models()
        assert [m.id for m in models.data] == ["shim/test-model"]

        # Explicit base_url wins over OPENROUTER_API_BASE.
        explicit = OpenRouterClient(SecretStr("sk-or-test"), base_url="http://127.0.0.1:19999/v1/")
        assert explicit.base_url == "http://127.0.0.1:19999/v1"

        # 2. validate_model hits {OPENROUTER_API_BASE}/models.
        assert validate_model("openrouter", "shim/test-model", SecretStr("sk-or-test")) is True

        # 3. resolve_base_url + discovery.fetch_models hit {OPENROUTER_API_BASE}/models.
        assert resolve_base_url("openrouter") == shim_base
        with httpx.Client(trust_env=False) as http:
            fetched = discovery.fetch_models("openrouter", api_key="sk-or-test", client=http)
        assert fetched is not None
        assert any(row.id == "shim/test-model" for row in fetched)

        # 4. key_check._request targets {OPENROUTER_API_BASE}/key.
        openrouter_def = get_provider_definition("openrouter")
        assert openrouter_def is not None
        req_pair = key_check._request(openrouter_def, "sk-or-test")
        assert req_pair is not None
        assert req_pair[0] == f"{shim_base}/key"

        # 5. Skill/knowledge embeddings backend honors OPENROUTER_API_BASE
        #    so sandboxed runs never leak /embeddings requests to openrouter.ai.
        from local_operator.skills.embeddings import (
            ApiEmbedder,
            default_backend_from_env,
        )

        embed_backend = default_backend_from_env(
            lambda key: "sk-or-test" if key == "OPENROUTER_API_KEY" else None
        )
        assert isinstance(embed_backend, ApiEmbedder)
        assert embed_backend.base_url == shim_base

        assert seen_paths == ["/api/v1/models", "/api/v1/models", "/api/v1/models"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # When unset, OpenRouterClient falls back to the canonical OpenRouter base.
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    default_client = OpenRouterClient(SecretStr("sk-or-test"))
    assert default_client.base_url == DEFAULT_OPENROUTER_API_BASE
    with patch("requests.get") as mock_get:
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"data": []}
        default_client.list_models()
        assert mock_get.call_args.args[0] == f"{DEFAULT_OPENROUTER_API_BASE}/models"


@pytest.mark.asyncio
async def test_openrouter_classification_vendor_fails_closed_on_custom_base(
    config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``OpenRouterVendor`` must never contact ``openrouter.ai`` when OpenRouter is overridden."""
    from local_operator.classification.cascade import resolve_vendor
    from local_operator.classification.types import (
        DecisionRequest,
        DecisionVendorError,
        Question,
    )
    from local_operator.classification.vendors import (
        OpenRouterVendor,
        has_local_fallback,
    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-secret-never-leak")
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    sent_urls: list[str] = []

    def _boom_handler(request: httpx.Request) -> httpx.Response:
        sent_urls.append(str(request.url))
        raise AssertionError(f"unexpected outbound classification request to {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_boom_handler)) as client:
        vendor = OpenRouterVendor(config_root, client=client)

        # Control: on the default OpenRouter base (unset or explicitly canonical),
        # credential resolution and local fallback probe both succeed.
        cred_default = await vendor.credential(config_root)
        assert cred_default is not None
        assert cred_default.get_secret_value() == "sk-or-secret-never-leak"
        assert has_local_fallback([vendor], config_root) is True

        monkeypatch.setenv("OPENROUTER_API_BASE", f"{DEFAULT_OPENROUTER_API_BASE}/")
        assert await vendor.credential(config_root) is not None
        assert has_local_fallback([vendor], config_root) is True

        # Redirected via OPENROUTER_API_BASE: even a vendor that already memoized
        # a credential must fail closed with zero outbound requests.
        monkeypatch.setenv("OPENROUTER_API_BASE", "http://127.0.0.1:18080/api/v1")
        assert await vendor._resolve_key(config_root) == (None, None)
        assert await vendor.credential(config_root) is None
        assert has_local_fallback([vendor], config_root) is False
        assert has_local_fallback([OpenRouterVendor(config_root)], config_root) is False
        assert await resolve_vendor(config_root, {"vendor": "openrouter"}, client=client) is None

        req = DecisionRequest(
            state={"request": "test prompt that must not leave sandbox"},
            questions=(
                Question(
                    id="q1",
                    kind="choice",
                    instructions="Pick one",
                    criteria={"a": "Option A", "b": "Option B"},
                ),
            ),
        )
        with pytest.raises(DecisionVendorError) as exc_info:
            await vendor.decide(req, timeout_s=2.0)
        assert exc_info.value.kind == "auth"
        assert exc_info.value.status == 401
        assert exc_info.value.attempts == 0

        # Redirected via OPENROUTER_BASE_URL fails closed the same way.
        monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
        monkeypatch.setenv("OPENROUTER_BASE_URL", "http://127.0.0.1:18081/v1")
        assert await vendor._resolve_key(config_root) == (None, None)
        assert await vendor.credential(config_root) is None
        assert has_local_fallback([vendor], config_root) is False

    assert sent_urls == []


def test_discovery_cached_available_models_scopes_openrouter_cache_by_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cached_available_models`` aligns with ``available_models`` on custom OpenRouter bases."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    public_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "public/default-model",
                        "name": "Public Default Model",
                        "context_length": 128000,
                    }
                ]
            },
        )
    )
    shim_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "shim/only-model",
                        "name": "Shim Only Model",
                        "context_length": 32000,
                    }
                ]
            },
        )
    )

    # 1. Populate the default public OpenRouter listing cache.
    with httpx.Client(transport=public_transport) as http:
        live_pub, status_pub = discovery.available_models(
            "openrouter", api_key="sk-or-pub", cache_dir=cache_dir, client=http
        )
    assert status_pub == "ok"
    assert any(row.id == "public/default-model" for row in live_pub)

    # 2. Switch OPENROUTER_API_BASE to a local shim: cached_available_models must
    #    NOT leak public/default-model from openrouter.listing.json.
    monkeypatch.setenv("OPENROUTER_API_BASE", "http://127.0.0.1:18080/api/v1/")
    before_rows, before_status = discovery.cached_available_models(
        "openrouter", cache_dir=cache_dir
    )
    assert before_status == "static"
    assert not any(row.id == "public/default-model" for row in before_rows)

    # 3. Populate the shim's endpoint-scoped cache via available_models.
    with httpx.Client(transport=shim_transport) as http:
        live_shim, status_shim = discovery.available_models(
            "openrouter", api_key="sk-or-shim", cache_dir=cache_dir, client=http
        )
    assert status_shim == "ok"
    assert [row.id for row in live_shim] == ["shim/only-model"]

    # 4. cached_available_models hits the shim's endpoint-scoped cache and keeps
    #    the public OpenRouter rows isolated.
    cached_shim, cached_shim_status = discovery.cached_available_models(
        "openrouter", cache_dir=cache_dir
    )
    assert cached_shim_status == "cached"
    assert [row.id for row in cached_shim] == ["shim/only-model"]

    # 5. Unsetting OPENROUTER_API_BASE returns the public cache cleanly without shim rows.
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    cached_pub, cached_pub_status = discovery.cached_available_models(
        "openrouter", cache_dir=cache_dir
    )
    assert cached_pub_status == "cached"
    assert any(row.id == "public/default-model" for row in cached_pub)
    assert not any(row.id == "shim/only-model" for row in cached_pub)
