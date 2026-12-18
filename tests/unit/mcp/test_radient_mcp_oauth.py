"""Radient Hosted MCP OAuth: canonical lop-mcp selection and explicit scope preservation.

Exercises both the pure URL/redirect/seeding contracts and the REAL installed
``mcp`` SDK ``OAuthClientProvider`` flow (via ``build_oauth_provider`` +
``httpx2.MockTransport`` + the real ``LoopbackAuthFlow`` listener) so SDK 2.3.0
401 discovery, SEP-2352 issuer matching, and SEP-2350 403 step-up unions are
verified on the real code path rather than mocked helpers.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import socket
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx2 as httpx
import pytest
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from local_operator.mcp import auth as auth_mod
from local_operator.mcp.auth import (
    GRANT_CHAIN_KEY,
    GRANT_OK_KEY,
    MCP_OAUTH_PROVIDER,
    RADIENT_HOSTED_MCP_CLIENT_ID,
    RADIENT_HOSTED_MCP_ISSUER,
    RADIENT_HOSTED_MCP_URL,
    TOKENS_OBTAINED_AT_KEY,
    McpTokenStorage,
    _is_canonical_radient_hosted_mcp_url,
    _is_lop_mcp_compatible_redirect,
    build_oauth_provider,
    wire_oauth_auth,
)
from local_operator.mcp.config import MCPAuthConfig, MCPHttpServerConfig, MCPOAuthConfig
from tests.unit.mcp.test_auth import FakeAuthStore

RADIENT_17_PRM_SCOPES = [
    "mcp:read",
    "mcp:write",
    "bridge:read",
    "bridge:write",
    "hub:read",
    "hub:write",
    "guard:read",
    "guard:write",
    "billing:read",
    "billing:write",
    "tunnels:read",
    "tunnels:write",
    "keys:read",
    "keys:write",
    "org:read",
    "org:write",
    "admin:read",
]


def _reserve_loopback_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestRadientCanonicalUrlPredicate:
    @pytest.mark.parametrize(
        "url",
        [
            "https://api.radienthq.com/mcp",
            "https://api.radienthq.com:443/mcp",
            "HTTPS://API.RADIENTHQ.COM/mcp",
            "https://Api.RadientHQ.Com:443/mcp",
        ],
    )
    def test_accepts_canonical_urls(self, url: str) -> None:
        assert _is_canonical_radient_hosted_mcp_url(url) is True

    @pytest.mark.parametrize(
        "url",
        [
            "http://api.radienthq.com/mcp",
            "https://api.radienthq.com:8443/mcp",
            "https://api.radienthq.com:/mcp",
            "https://api.radienthq.com:abc/mcp",
            "https://api.radienthq.com:99999/mcp",
            "https://api.radienthq.com.evil.com/mcp",
            "https://evil.api.radienthq.com/mcp",
            "https://api.radienthq.com./mcp",
            "https://api.radienthq.com@evil.com/mcp",
            "https://user:pass@api.radienthq.com/mcp",
            "https://@api.radienthq.com/mcp",
            "https://api.radienthq.com/mcp/",
            "https://api.radienthq.com/mcp/guard",
            "https://api.radienthq.com/MCP",
            "https://api.radienthq.com/mcp?x=1",
            "https://api.radienthq.com/mcp?",
            "https://api.radienthq.com/mcp#frag",
            "https://api.radienthq.com/mcp#",
            "https://api.radienthq.com/mcp\n",
            "https://[::1/mcp",
            "",
        ],
    )
    def test_rejects_non_canonical_urls(self, url: str) -> None:
        assert _is_canonical_radient_hosted_mcp_url(url) is False


class TestLopMcpCompatibleRedirectPredicate:
    @pytest.mark.parametrize(
        "redirect_uri",
        [
            "http://127.0.0.1:33441/callback",
            "http://127.0.0.1:4567/callback",
            "http://[::1]:33441/callback",
            "HTTP://127.0.0.1:33441/callback",
        ],
    )
    def test_accepts_loopback_callback_uris(self, redirect_uri: str) -> None:
        assert _is_lop_mcp_compatible_redirect(redirect_uri) is True

    @pytest.mark.parametrize(
        "redirect_uri",
        [
            "http://localhost:33441/callback",
            "http://127.0.0.1:33441/other",
            "http://127.0.0.1:33441/callback/",
            "https://127.0.0.1:33441/callback",
            "http://127.0.0.1/callback",
            "http://127.0.0.1:/callback",
            "http://127.0.0.1:0/callback",
            "http://127.0.0.1:abc/callback",
            "http://127.0.0.1:99999/callback",
            "http://[::1]/callback",
            "http://[::1]:0/callback",
            "http://[0:0:0:0:0:0:0:1]:33441/callback",
            "http://user@127.0.0.1:33441/callback",
            "http://127.0.0.1:33441/callback?a=1",
            "http://127.0.0.1:33441/callback?",
            "http://127.0.0.1:33441/callback#frag",
            "http://127.0.0.1:33441/callback#",
            "http://127.0.0.1:33441/callback\n",
            "",
        ],
    )
    def test_rejects_incompatible_redirect_uris(self, redirect_uri: str) -> None:
        assert _is_lop_mcp_compatible_redirect(redirect_uri) is False


class TestSeedClientInfoIssuerStamping:
    @pytest.mark.asyncio
    async def test_issuer_roundtrips_and_preserves_other_row_fields(self) -> None:
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        store.upsert_credential(
            MCP_OAUTH_PROVIDER,
            {
                "project_id": RADIENT_HOSTED_MCP_URL,
                "tokens": {
                    "access_token": "acc-1",
                    "refresh_token": "ref-1",
                    "token_type": "Bearer",
                },
                TOKENS_OBTAINED_AT_KEY: 1_700_000_000.0,
                GRANT_CHAIN_KEY: {"issued_at": 1_700_000_000.0, "attested_at": 1_700_000_000.0},
                GRANT_OK_KEY: {"at": 1_700_000_050.0, "chain": 1_700_000_000.0},
            },
        )

        storage.seed_client_info(
            RADIENT_HOSTED_MCP_CLIENT_ID,
            issuer=RADIENT_HOSTED_MCP_ISSUER,
        )

        info = await storage.get_client_info()
        assert info is not None
        assert info.client_id == RADIENT_HOSTED_MCP_CLIENT_ID
        assert info.client_secret is None
        assert info.token_endpoint_auth_method == "none"
        assert info.issuer == RADIENT_HOSTED_MCP_ISSUER

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data[GRANT_CHAIN_KEY] == {
            "issued_at": 1_700_000_000.0,
            "attested_at": 1_700_000_000.0,
        }
        assert row.data[GRANT_OK_KEY] == {"at": 1_700_000_050.0, "chain": 1_700_000_000.0}
        assert row.data[TOKENS_OBTAINED_AT_KEY] == 1_700_000_000.0
        assert row.data["tokens"]["refresh_token"] == "ref-1"

    @pytest.mark.asyncio
    async def test_issuer_defaults_to_none_for_existing_callers(self) -> None:
        store = FakeAuthStore()
        storage = McpTokenStorage("https://srv.example/mcp", store)
        storage.seed_client_info("client-1", "sec-1")

        info = await storage.get_client_info()
        assert info is not None
        assert info.client_id == "client-1"
        assert info.client_secret == "sec-1"
        assert info.token_endpoint_auth_method == "client_secret_post"
        assert info.issuer is None


class TestRadientWireOAuthAutoSelection:
    def test_auto_pins_lop_mcp_with_issuer_for_default_ipv4_loopback(self) -> None:
        store = FakeAuthStore()
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth"),
        )
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == RADIENT_HOSTED_MCP_CLIENT_ID
        assert row.data["client_info"]["token_endpoint_auth_method"] == "none"
        assert row.data["client_info"]["issuer"] == RADIENT_HOSTED_MCP_ISSUER

    @pytest.mark.parametrize(
        ("url", "oauth_cfg"),
        [
            ("https://api.radienthq.com:443/mcp", MCPOAuthConfig()),
            (
                RADIENT_HOSTED_MCP_URL,
                MCPOAuthConfig(redirect_uri="http://[::1]:33441/callback"),
            ),
        ],
    )
    def test_auto_pins_for_explicit_443_and_ipv6_loopback(
        self, url: str, oauth_cfg: MCPOAuthConfig
    ) -> None:
        store = FakeAuthStore()
        cfg = MCPHttpServerConfig(
            url=url,
            auth=MCPAuthConfig(type="oauth"),
            oauth=oauth_cfg,
        )
        wire_oauth_auth(url, cfg, store)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == RADIENT_HOSTED_MCP_CLIENT_ID
        assert row.data["client_info"]["issuer"] == RADIENT_HOSTED_MCP_ISSUER

    def test_explicit_lop_mcp_client_id_stamps_issuer(self) -> None:
        store = FakeAuthStore()
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth", client_id="lop-mcp"),
        )
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store, interactive=False)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == "lop-mcp"
        assert row.data["client_info"]["issuer"] == RADIENT_HOSTED_MCP_ISSUER

    @pytest.mark.parametrize(
        "oauth_cfg",
        [
            MCPOAuthConfig(callback_path="/other"),
            MCPOAuthConfig(redirect_uri="http://localhost:33441/callback"),
            MCPOAuthConfig(redirect_uri="http://127.0.0.1:33441/other"),
        ],
    )
    def test_incompatible_redirect_does_not_auto_pin(self, oauth_cfg: MCPOAuthConfig) -> None:
        store = FakeAuthStore()
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth"),
            oauth=oauth_cfg,
        )
        kwargs = wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store)

        assert store.list_credentials(MCP_OAUTH_PROVIDER) == []
        assert kwargs["client_metadata"].client_name == "local-operator"

    def test_client_secret_prevents_auto_pin(self) -> None:
        store = FakeAuthStore()
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth", client_secret="top-secret"),
        )
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store)
        assert store.list_credentials(MCP_OAUTH_PROVIDER) == []

    @pytest.mark.parametrize(
        "url",
        [
            "https://api.radienthq.com.evil.com/mcp",
            "https://api.radienthq.com/mcp/guard",
            "https://api.radienthq.com/mcp/",
            "https://other.example/mcp",
        ],
    )
    def test_non_canonical_url_does_not_auto_pin(self, url: str) -> None:
        store = FakeAuthStore()
        cfg = MCPHttpServerConfig(url=url, auth=MCPAuthConfig(type="oauth"))
        kwargs = wire_oauth_auth(url, cfg, store)

        assert store.list_credentials(MCP_OAUTH_PROVIDER) == []
        assert kwargs["client_metadata"].client_name == "local-operator"

    def test_custom_non_dcr_client_id_is_preserved(self) -> None:
        store = FakeAuthStore()
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth", client_id="custom-enterprise-client"),
        )
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == "custom-enterprise-client"
        assert row.data["client_info"].get("issuer") is None

    def test_stale_dcr_registration_without_tokens_is_replaced_even_non_interactively(
        self,
    ) -> None:
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        asyncio.run(
            storage.set_client_info(
                OAuthClientInformationFull(
                    client_id="mcp_dcr_stale001",
                    token_endpoint_auth_method="none",
                    issuer=RADIENT_HOSTED_MCP_ISSUER,
                )
            )
        )
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth"),
        )
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store, interactive=False)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == RADIENT_HOSTED_MCP_CLIENT_ID
        assert row.data["client_info"]["issuer"] == RADIENT_HOSTED_MCP_ISSUER

    def test_configured_stale_mcp_dcr_client_id_replaced_on_empty_store(self) -> None:
        store = FakeAuthStore()
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth", client_id="mcp_dcr_from_old_config"),
        )
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store, interactive=False)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == RADIENT_HOSTED_MCP_CLIENT_ID
        assert row.data["client_info"]["issuer"] == RADIENT_HOSTED_MCP_ISSUER

    @pytest.mark.parametrize("configured_client_id", [None, "mcp_dcr_live_grant"])
    def test_active_dcr_grant_is_preserved_on_noninteractive_reconnect(
        self, configured_client_id: str | None
    ) -> None:
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        asyncio.run(
            storage.set_client_info(
                OAuthClientInformationFull(
                    client_id="mcp_dcr_live_grant",
                    token_endpoint_auth_method="none",
                    issuer=RADIENT_HOSTED_MCP_ISSUER,
                )
            )
        )
        asyncio.run(
            storage.set_tokens(
                OAuthToken(
                    access_token="live-access",
                    refresh_token="live-refresh",
                    token_type="Bearer",
                    expires_in=3600,
                )
            )
        )

        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth", client_id=configured_client_id),
        )
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store, interactive=False)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == "mcp_dcr_live_grant"
        assert row.data["tokens"]["refresh_token"] == "live-refresh"

    @pytest.mark.parametrize("configured_client_id", [None, "mcp_dcr_live_grant"])
    def test_active_dcr_grant_switches_to_lop_mcp_on_interactive_login(
        self, configured_client_id: str | None
    ) -> None:
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        asyncio.run(
            storage.set_client_info(
                OAuthClientInformationFull(
                    client_id="mcp_dcr_live_grant",
                    token_endpoint_auth_method="none",
                )
            )
        )
        asyncio.run(
            storage.set_tokens(
                OAuthToken(
                    access_token="old-access",
                    refresh_token="old-refresh",
                    token_type="Bearer",
                    expires_in=3600,
                )
            )
        )

        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth", client_id=configured_client_id),
        )
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store, interactive=True)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == RADIENT_HOSTED_MCP_CLIENT_ID
        assert row.data["client_info"]["issuer"] == RADIENT_HOSTED_MCP_ISSUER


class TestRealSdkRadientOAuthFlow:
    """Drive the real installed mcp SDK OAuthClientProvider end-to-end."""

    @staticmethod
    def _make_radient_mock(
        *,
        step_up_scope: str | None = None,
        prm_issuer: str = RADIENT_HOSTED_MCP_ISSUER,
        oauth_asm_scopes: list[str] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        state: dict[str, Any] = {
            "register_calls": 0,
            "token_forms": [],
            "mcp_calls": 0,
            "step_up_issued": False,
        }

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            url = str(request.url)

            if url == RADIENT_HOSTED_MCP_URL:
                state["mcp_calls"] += 1
                auth_header = request.headers.get("authorization")
                if not auth_header:
                    return httpx.Response(
                        401,
                        headers={
                            "WWW-Authenticate": (
                                'Bearer resource_metadata="'
                                f"{RADIENT_HOSTED_MCP_ISSUER}"
                                '/.well-known/oauth-protected-resource/mcp"'
                            )
                        },
                        json={"error": "unauthorized"},
                    )
                if step_up_scope and not state["step_up_issued"]:
                    # Simulate a subsequent tool call needing a scope outside the current grant.
                    if request.headers.get("x-require-step-up") == "1":
                        state["step_up_issued"] = True
                        return httpx.Response(
                            403,
                            headers={
                                "WWW-Authenticate": (
                                    f'Bearer error="insufficient_scope", scope="{step_up_scope}"'
                                )
                            },
                            json={"error": "insufficient_scope"},
                        )
                return httpx.Response(200, json={"ok": True})

            if path.startswith("/.well-known/oauth-protected-resource"):
                return httpx.Response(
                    200,
                    json={
                        "resource": RADIENT_HOSTED_MCP_URL,
                        "authorization_servers": [prm_issuer],
                        "scopes_supported": RADIENT_17_PRM_SCOPES,
                    },
                )

            if path.startswith("/.well-known/oauth-authorization-server") or path.startswith(
                "/.well-known/openid-configuration"
            ):
                return httpx.Response(
                    200,
                    json={
                        "issuer": prm_issuer,
                        "authorization_endpoint": f"{prm_issuer}/v1/auth/oauth/authorize",
                        "token_endpoint": f"{prm_issuer}/v1/auth/oauth/token",
                        "registration_endpoint": f"{prm_issuer}/v1/auth/oauth/register",
                        "scopes_supported": oauth_asm_scopes
                        or [*RADIENT_17_PRM_SCOPES, "offline_access"],
                        "response_types_supported": ["code"],
                        "grant_types_supported": ["authorization_code", "refresh_token"],
                        "token_endpoint_auth_methods_supported": ["none"],
                        "code_challenge_methods_supported": ["S256"],
                    },
                )

            if path == "/v1/auth/oauth/register":
                state["register_calls"] += 1
                metadata = json.loads(request.content)
                return httpx.Response(
                    201,
                    json={
                        "client_id": f"mcp_dcr_{state['register_calls']}",
                        "redirect_uris": metadata["redirect_uris"],
                        "token_endpoint_auth_method": "none",
                    },
                )

            if path == "/v1/auth/oauth/token":
                form = parse_qs(request.content.decode())
                state["token_forms"].append(form)
                granted = state.get("last_requested_scope")
                body: dict[str, Any] = {
                    "access_token": f"radient-access-{len(state['token_forms'])}",
                    "refresh_token": f"radient-refresh-{len(state['token_forms'])}",
                    "token_type": "Bearer",
                    "expires_in": 3600,
                }
                if granted:
                    body["scope"] = granted
                return httpx.Response(200, json=body)

            raise AssertionError(
                f"Unexpected HTTP request in mock transport: {request.method} {url}"
            )

        return handler, state

    @staticmethod
    def _install_callback_simulator(
        monkeypatch: pytest.MonkeyPatch,
        *,
        issuer: str,
        state: dict[str, Any],
    ) -> list[dict[str, list[str]]]:
        captured_queries: list[dict[str, list[str]]] = []

        async def callback_simulator(authorization_url: str) -> bool:
            parsed = urlparse(authorization_url)
            query = parse_qs(parsed.query)
            captured_queries.append(query)
            state["last_requested_scope"] = query.get("scope", [None])[0]
            # Validate PKCE S256 challenge is present and complete loopback callback.
            assert query["code_challenge_method"] == ["S256"]
            callback_url = (
                query["redirect_uri"][0]
                + "?"
                + urlencode(
                    {
                        "code": f"auth-code-{len(captured_queries)}",
                        "state": query["state"][0],
                        "iss": issuer,
                    }
                )
            )
            async with httpx.AsyncClient() as local:
                cb_resp = await local.get(callback_url)
                assert cb_resp.status_code == 200
            return True

        monkeypatch.setattr(auth_mod, "open_browser_quietly", callback_simulator)
        return captured_queries

    @pytest.mark.asyncio
    async def test_configured_scope_preserved_verbatim_on_401_and_dcr_never_called(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        narrow_scope = "mcp:read bridge:read bridge:write hub:read"
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": f"  {narrow_scope}  "}),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        handler, state = self._make_radient_mock()
        captured_queries = self._install_callback_simulator(
            monkeypatch, issuer=RADIENT_HOSTED_MCP_ISSUER, state=state
        )

        provider = build_oauth_provider(RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider
        ) as client:
            resp = await client.post(RADIENT_HOSTED_MCP_URL, json={"method": "tools/list"})
            assert resp.status_code == 200

        # DCR must never be called because lop-mcp was pre-seeded with issuer.
        assert state["register_calls"] == 0
        assert len(captured_queries) == 1
        query = captured_queries[0]
        assert query["client_id"] == [RADIENT_HOSTED_MCP_CLIENT_ID]
        assert query["scope"] == [narrow_scope]
        assert query["redirect_uri"] == [f"http://127.0.0.1:{port}/callback"]

        # Verify PKCE verifier matched the challenge and client_id was lop-mcp.
        assert len(state["token_forms"]) == 1
        form = state["token_forms"][0]
        assert form["client_id"] == [RADIENT_HOSTED_MCP_CLIENT_ID]
        assert "client_secret" not in form
        verifier = form["code_verifier"][0]
        expected_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        assert expected_challenge == query["code_challenge"][0]

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == RADIENT_HOSTED_MCP_CLIENT_ID
        assert row.data["client_info"]["issuer"] == RADIENT_HOSTED_MCP_ISSUER
        assert row.data["tokens"]["scope"] == narrow_scope

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw_scope", [None, "", "   "])
    async def test_unset_or_blank_scope_uses_prm_scopes_supported_without_dcr(
        self, monkeypatch: pytest.MonkeyPatch, raw_scope: str | None
    ) -> None:
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        auth_kwargs: dict[str, Any] = {"type": "oauth"}
        if raw_scope is not None:
            auth_kwargs["scope"] = raw_scope
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(**auth_kwargs),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        handler, state = self._make_radient_mock()
        captured_queries = self._install_callback_simulator(
            monkeypatch, issuer=RADIENT_HOSTED_MCP_ISSUER, state=state
        )

        provider = build_oauth_provider(RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider
        ) as client:
            resp = await client.post(RADIENT_HOSTED_MCP_URL, json={"method": "tools/list"})
            assert resp.status_code == 200

        assert state["register_calls"] == 0
        assert len(captured_queries) == 1
        query = captured_queries[0]
        assert query["client_id"] == [RADIENT_HOSTED_MCP_CLIENT_ID]
        requested_scopes = query["scope"][0].split()
        for expected in RADIENT_17_PRM_SCOPES:
            assert expected in requested_scopes

    @pytest.mark.asyncio
    async def test_403_step_up_unions_challenged_scope_after_401_on_same_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        narrow_scope = "mcp:read bridge:read bridge:write hub:read"
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": narrow_scope}),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        handler, state = self._make_radient_mock(
            step_up_scope="guard:write",
            oauth_asm_scopes=RADIENT_17_PRM_SCOPES,
        )
        captured_queries = self._install_callback_simulator(
            monkeypatch, issuer=RADIENT_HOSTED_MCP_ISSUER, state=state
        )

        provider = build_oauth_provider(RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider
        ) as client:
            # First call triggers initial 401 -> must request ONLY narrow_scope.
            r1 = await client.post(RADIENT_HOSTED_MCP_URL, json={"method": "tools/list"})
            assert r1.status_code == 200
            # Second call triggers 403 insufficient_scope -> must union narrow_scope + guard:write.
            r2 = await client.post(
                RADIENT_HOSTED_MCP_URL,
                headers={"x-require-step-up": "1"},
                json={"method": "tools/call"},
            )
            assert r2.status_code == 200

        assert state["register_calls"] == 0
        assert len(captured_queries) == 2
        assert captured_queries[0]["scope"] == [narrow_scope]
        assert captured_queries[1]["scope"] == [f"{narrow_scope} guard:write"]

    @pytest.mark.asyncio
    async def test_403_step_up_unions_challenged_scope_on_fresh_provider_after_restart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        await storage.set_tokens(
            OAuthToken(
                access_token="persisted-access",
                refresh_token="persisted-refresh",
                token_type="Bearer",
                expires_in=3600,
                scope="mcp:read bridge:read",
            )
        )
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": "mcp:read bridge:read"}),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        handler, state = self._make_radient_mock(
            step_up_scope="guard:write",
            oauth_asm_scopes=RADIENT_17_PRM_SCOPES,
        )
        captured_queries = self._install_callback_simulator(
            monkeypatch, issuer=RADIENT_HOSTED_MCP_ISSUER, state=state
        )

        provider = build_oauth_provider(RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider
        ) as client:
            resp = await client.post(
                RADIENT_HOSTED_MCP_URL,
                headers={"x-require-step-up": "1"},
                json={"method": "tools/call"},
            )
            assert resp.status_code == 200

        assert state["register_calls"] == 0
        assert len(captured_queries) == 1
        assert captured_queries[0]["client_id"] == [RADIENT_HOSTED_MCP_CLIENT_ID]
        assert captured_queries[0]["scope"] == ["mcp:read bridge:read guard:write"]

    @pytest.mark.asyncio
    async def test_sep_2352_issuer_binding_rejects_foreign_authorization_server(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If PRM ever points at a different issuer, SEP-2352 discards the
        issuer-bound ``lop-mcp`` registration rather than sending it to a
        foreign authorization server."""
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        foreign_issuer = "https://foreign-idp.example"
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": "mcp:read"}),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        handler, state = self._make_radient_mock(prm_issuer=foreign_issuer)
        captured_queries = self._install_callback_simulator(
            monkeypatch, issuer=foreign_issuer, state=state
        )

        provider = build_oauth_provider(RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider
        ) as client:
            resp = await client.post(RADIENT_HOSTED_MCP_URL, json={"method": "tools/list"})
            assert resp.status_code == 200

        # Because lop-mcp was bound to https://api.radienthq.com, the SDK must
        # NOT present lop-mcp to foreign_issuer — it discards and registers anew.
        assert state["register_calls"] == 1
        assert len(captured_queries) == 1
        assert captured_queries[0]["client_id"] == ["mcp_dcr_1"]
        assert captured_queries[0]["scope"] == ["mcp:read"]

    @pytest.mark.asyncio
    async def test_401_adoption_followed_by_403_step_up_preserves_scope_union(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If a stale access token gets 401, peer-adoption retries with the
        fresher token, and THAT retry returns 403 insufficient_scope, the
        provider must recognize the step-up trigger and keep the SEP-2350 union
        rather than resetting to configured_scope."""
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        await storage.set_tokens(
            OAuthToken(
                access_token="stale-token",
                refresh_token="ref-1",
                token_type="Bearer",
                expires_in=3600,
                scope="mcp:read bridge:read",
            )
        )
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": "mcp:read bridge:read"}),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        base_handler, state = self._make_radient_mock(
            step_up_scope="guard:write",
            oauth_asm_scopes=RADIENT_17_PRM_SCOPES,
        )
        captured_queries = self._install_callback_simulator(
            monkeypatch, issuer=RADIENT_HOSTED_MCP_ISSUER, state=state
        )

        provider = build_oauth_provider(RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True)
        # Prime the provider with stale-token in memory, then simulate a peer
        # rotating storage to fresh-peer-token before the request goes out.
        await provider._initialize()

        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url) == RADIENT_HOSTED_MCP_URL:
                if request.headers.get("authorization") == "Bearer stale-token":
                    # Simulate sibling writing a newer token right before 401 recovery reads store.
                    store.upsert_credential(
                        MCP_OAUTH_PROVIDER,
                        {
                            **store.list_credentials(MCP_OAUTH_PROVIDER)[0].data,
                            "tokens": {
                                "access_token": "fresh-peer-token",
                                "refresh_token": "ref-2",
                                "token_type": "Bearer",
                                "expires_in": 3600,
                                "scope": "mcp:read bridge:read",
                            },
                        },
                    )
                    return httpx.Response(401, json={"error": "invalid_token"})
            return base_handler(request)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider
        ) as client:
            resp = await client.post(
                RADIENT_HOSTED_MCP_URL,
                headers={"x-require-step-up": "1"},
                json={"method": "tools/call"},
            )
            assert resp.status_code == 200

        assert state["register_calls"] == 0
        assert len(captured_queries) == 1
        assert captured_queries[0]["client_id"] == [RADIENT_HOSTED_MCP_CLIENT_ID]
        assert captured_queries[0]["scope"] == ["mcp:read bridge:read guard:write"]
