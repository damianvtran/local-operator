"""Exercise real discovery, PKCE callback, SDK sessions, refresh and exact-URL storage."""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

import httpx
import httpx2
import pytest

from local_operator.mcp import auth
from local_operator.web_search import oauth
from local_operator.web_search.models import WebSearchSettings
from local_operator.web_search.providers import provider_legs
from local_operator.web_search.service import WebSearchService


def test_grants_are_url_bound_renewable_and_rechecked_after_logout(tmp_path):
    store = oauth._store(tmp_path)
    endpoint = oauth.OAUTH_ENDPOINTS["tavily"]
    legacy = endpoint.url.rstrip("/")
    fake = auth.McpTokenStorage("https://unrelated.example/mcp", store)
    tokens: dict[str, object] = {"access_token": "synthetic", "expires_in": 1}
    grant = {"tokens": tokens, auth.TOKENS_OBTAINED_AT_KEY: 1}
    assert fake._write(grant)
    storage = auth.McpTokenStorage(legacy, store)
    assert storage._write(grant)
    assert not oauth.signed_in_endpoints(tmp_path)
    tokens["refresh_token"] = "renewable"
    assert storage._write(grant)
    assert oauth.signed_in_endpoints(tmp_path)["tavily"].url == legacy
    assert oauth.logout("tavily", tmp_path)
    assert not oauth.signed_in_endpoints(tmp_path)
    assert fake.has_stored_row()


class Issuer:
    """Synthetic provider HTTP boundary. No mock of the client or token store."""

    def __init__(self, provider):
        self.provider = provider
        self.endpoint = oauth.OAUTH_ENDPOINTS[provider]
        self.url = self.endpoint.url
        self.authority = "https://issuer.example/getServiceKeys"
        self.prm = self.endpoint.resource_metadata_url or (
            f"https://{urlsplit(self.url).netloc}/.well-known/oauth-protected-resource"
            f"{urlsplit(self.url).path}"
        )
        self.resource = {
            "exa": "https://mcp.exa.ai/mcp",
            "tavily": "https://mcp.tavily.com/mcp",
            "perplexity": "https://api.perplexity.ai",
        }.get(provider, self.url)
        self.grants = []
        self.resources = []
        self.calls = []
        self.browsers = 0
        self.refuse = False
        self.refuse_token = False
        self.requests = []

    def handle(self, request):
        url = str(request.url)
        self.requests.append((request.method, url))
        reply = httpx.Response if isinstance(request, httpx.Request) else httpx2.Response
        if url == self.prm:
            return reply(
                200,
                json={
                    "resource": self.resource,
                    "authorization_servers": [self.authority],
                    "scopes_supported": ["*"] if self.endpoint.scope is None else ["openid"],
                },
            )
        if url == "https://issuer.example/.well-known/oauth-authorization-server/getServiceKeys":
            return reply(
                200,
                json={
                    "issuer": self.authority,
                    "authorization_endpoint": self.authority + "/authorize",
                    "token_endpoint": self.authority + "/token",
                    "registration_endpoint": self.authority + "/register",
                    "response_types_supported": ["code"],
                    "grant_types_supported": ["authorization_code", "refresh_token"],
                    "token_endpoint_auth_methods_supported": ["none"],
                    "code_challenge_methods_supported": ["S256"],
                },
            )
        if url == self.authority + "/register":
            metadata = json.loads(request.content)
            assert metadata["token_endpoint_auth_method"] == "none"
            return reply(201, json={**metadata, "client_id": "synthetic-client"})
        if url == self.authority + "/token":
            fields = parse_qs(request.content.decode())
            self.resources.append(fields.get("resource"))
            if fields.get("resource") != [self.resource]:
                return reply(400, json={"error": "invalid_target"})
            if self.refuse_token:
                return reply(
                    400, json={"error": "invalid_grant", "error_description": "private-body"}
                )
            if fields["grant_type"] == ["authorization_code"]:
                assert fields["code"] == ["consented"] and fields["code_verifier"]
                self.grants.append("login")
            else:
                assert fields["refresh_token"] == [f"rotation-{len(self.grants)}"]
                self.grants.append("refresh")
            return reply(
                200,
                json={
                    "access_token": f"access-{len(self.grants)}",
                    "token_type": "Bearer",
                    "refresh_token": f"rotation-{len(self.grants)}",
                    "expires_in": 3600,
                },
            )
        if url != self.url:
            return reply(404)
        if not request.headers.get("authorization"):
            challenge = "resource_metadata" + f'="{self.prm}"'
            return reply(401, headers={"WWW-Authenticate": f"Bearer {challenge}"})
        assert request.headers["authorization"] == f"Bearer access-{len(self.grants)}"
        data = json.loads(request.content)
        if data["method"] == "notifications/initialized":
            return reply(202)
        result: dict[str, object]
        if data["method"] == "initialize":
            result = {
                "protocolVersion": data["params"]["protocolVersion"],
                "serverInfo": {"name": "fixture", "version": "1"},
                "capabilities": {"tools": {}},
            }
        elif data["method"] == "tools/list":
            result = {"tools": [{"name": self.endpoint.tool, "inputSchema": {"type": "object"}}]}
        else:
            assert data["method"] == "tools/call"
            assert data["params"]["name"] == self.endpoint.tool
            self.calls.append(data["params"]["arguments"])
            item: dict[str, object] = {"title": "Source", "url": "https://source.example"}
            if self.provider == "parallel":
                item.update(excerpts=["Evidence"], publish_date="2026-12-19")
            elif self.provider == "keenable":
                item.update(snippet="Evidence", published_at="2026-12-19")
            text = json.dumps({"results": [item]})
            if self.provider == "tavily":
                text = (
                    "Answer: Answer\n\nDetailed Results:\n\nTitle: Source\nID: source-1\n"
                    "URL: https://source.example\nContent: Evidence\nTitle: not a record\n"
                    "URL: https://untrusted-content.example"
                )
            if self.provider == "exa":
                text = "Title: Source\nURL: https://source.example\nHighlights: Evidence"
            if self.provider == "perplexity":
                text = (
                    "Found 1 search results:\n\n1. **Source**\n"
                    " URL: https://source.example\n Evidence"
                )
            result = {"content": [{"type": "text", "text": text}]}
            if self.provider == "perplexity":
                result["structuredContent"] = {"results": text}
        return reply(200, json={"jsonrpc": "2.0", "id": data["id"], "result": result})

    async def consent(self, url):
        self.browsers += 1
        params = parse_qs(urlsplit(url).query)
        assert params["resource"] == [self.resource]
        assert params["code_challenge_method"] == ["S256"]
        assert params["scope"] == [self.endpoint.scope or "*"]
        callback = {"state": params["state"][0]}
        if self.refuse:
            callback.update(error="access_denied", error_description="private-error")
        else:
            callback.update(code="consented")
        async with httpx.AsyncClient() as client:
            await client.get(params["redirect_uri"][0], params=callback)
        return True

    def install(self, monkeypatch, port, base):
        monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(base))
        monkeypatch.setattr(auth, "DEFAULT_CALLBACK_PORT", port)
        monkeypatch.setattr(auth, "open_authorization_url_quietly", self.consent)
        monkeypatch.setattr(auth, "_DISCOVERED_ENDPOINTS_CACHE", {})
        monkeypatch.setattr(auth, "_DISCOVERED_ENDPOINTS_NEGATIVE_CACHE", {})
        for lib in (httpx, httpx2):
            default = lib.AsyncClient._transport_for_url
            transport = lib.MockTransport(self.handle)

            def route(client, url, default=default, transport=transport):
                return default(client, url) if url.host in ("127.0.0.1", "localhost") else transport

            monkeypatch.setattr(lib.AsyncClient, "_transport_for_url", route)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", list(oauth.OAUTH_ENDPOINTS))
async def test_real_sdk_rotates_on_cold_search_and_logs_out(
    tmp_path, monkeypatch, unused_tcp_port, provider
):
    issuer = Issuer(provider)
    issuer.install(monkeypatch, unused_tcp_port, tmp_path)
    await oauth.login(provider, tmp_path, desktop=True)
    assert issuer.grants == ["login"]
    assert list(oauth.signed_in_endpoints(tmp_path)) == [provider]
    settings = WebSearchSettings()
    modes = [leg.mode for leg in provider_legs(provider, tmp_path, settings)]
    assert (
        modes
        == {
            "tavily": ["keyless", "oauth-mcp"],
            "parallel": ["keyless-mcp", "oauth-mcp"],
            "exa": ["keyless-mcp", "oauth-mcp"],
            "perplexity": ["anonymous", "oauth-mcp"],
            "keenable": ["oauth-mcp"],
        }[provider]
    )
    store = oauth._store(tmp_path)
    for rotation in (2, 3):
        (row,) = store.list_credentials(auth.MCP_OAUTH_PROVIDER)
        assert row.identity_key == issuer.url
        row.data[auth.TOKENS_OBTAINED_AT_KEY] = 1
        storage = auth.McpTokenStorage(issuer.url, store)
        assert storage._write(row.data)
        assert storage.stored_token_expiry() == 3601
        auth._DISCOVERED_ENDPOINTS_CACHE.clear()

        # A cold read has neither an MCP manager nor cached discovery metadata.
        def keyless(request):
            assert "authorization" not in request.headers
            return httpx.Response(429)

        service = WebSearchService(settings, tmp_path, transport=httpx.MockTransport(keyless))
        response = await service.search("query", forced_provider=provider)
        assert response.auth_mode == "oauth-mcp"
        assert response.sources[0].url == "https://source.example"
        assert "Evidence" in (response.sources[0].snippet or "")
        assert response.cost and response.cost.usd != 0
        if provider == "tavily":
            assert response.answer == "Answer"
            assert len(response.sources) == 1
            assert "untrusted-content.example" in (response.sources[0].snippet or "")
        if provider == "perplexity":
            assert response.cost.usd is None and "Sonar" not in response.cost.basis
        assert issuer.resources == [[issuer.resource]] * rotation
        assert issuer.grants == ["login"] + ["refresh"] * (rotation - 1)
        assert issuer.browsers == 1
        assert len(issuer.calls) == rotation - 1
    assert oauth.logout(provider, tmp_path)
    assert not oauth.signed_in_endpoints(tmp_path)
    with pytest.raises(RuntimeError, match="search_oauth_required"):
        await oauth.search(provider, tmp_path, "query", 2)
    assert issuer.browsers == 1
    assert not (tmp_path / "mcp.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource", ["https://unrelated.example/", "https://api.keenable.ai/other"]
)
async def test_refresh_does_not_adopt_an_unrelated_resource(
    tmp_path, monkeypatch, unused_tcp_port, resource
):
    from dataclasses import replace

    from mcp.shared.auth import ProtectedResourceMetadata

    issuer = Issuer("keenable")
    issuer.install(monkeypatch, unused_tcp_port, tmp_path)
    await oauth.login(issuer.provider, tmp_path, desktop=True)
    endpoints = await auth.discover_oauth_endpoints(issuer.url)
    assert endpoints is not None
    # A subsequent discovery might supply an unrelated origin or a sibling
    # path. Neither can replace the canonical server URL in a token request.
    metadata = ProtectedResourceMetadata.model_validate(
        {"resource": resource, "authorization_servers": [issuer.authority]}
    )
    storage = auth.McpTokenStorage(issuer.url, oauth._store(tmp_path))
    outcome = await auth._refresh_oauth_token_locked(
        issuer.url, storage, replace(endpoints, protected_resource_metadata=metadata)
    )
    assert outcome == "refreshed"
    assert issuer.resources == [[issuer.url], [issuer.url]]


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [True, False])
async def test_legacy_tavily_grant_accepts_structured_or_json_text(
    monkeypatch, tmp_path, structured
):
    from mcp.types import CallToolResult, TextContent

    payload = {
        "answer": "Source answer",
        "results": [{"url": "https://source.example", "title": "Title", "content": "Evidence"}],
    }

    async def exchange(provider, base, arguments):
        assert arguments == {"query": "query", "max_results": 2, "search_depth": "basic"}
        return CallToolResult(
            content=[
                TextContent(type="text", text="fallback" if structured else json.dumps(payload))
            ],
            structured_content=payload if structured else None,
        )

    monkeypatch.setattr(oauth, "_exchange", exchange)
    response = await oauth.search("tavily", tmp_path, "query", 2)
    assert response.answer == "Source answer"
    assert response.sources[0].url == "https://source.example"
    assert response.sources[0].snippet == "Evidence"
