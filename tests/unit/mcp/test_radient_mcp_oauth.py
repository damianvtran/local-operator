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
import time
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx as std_httpx
import httpx2 as httpx
import pytest
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
    ProtectedResourceMetadata,
)
from pydantic import AnyHttpUrl

from local_operator.mcp import auth as auth_mod
from local_operator.mcp.auth import (
    GRANT_CHAIN_KEY,
    GRANT_DEAD_AT_KEY,
    GRANT_OK_KEY,
    MCP_OAUTH_PROVIDER,
    RADIENT_HOSTED_MCP_CLIENT_ID,
    RADIENT_HOSTED_MCP_ISSUER,
    RADIENT_HOSTED_MCP_URL,
    TOKENS_OBTAINED_AT_KEY,
    DiscoveredOAuthEndpoints,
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
            " https://api.radienthq.com/mcp",
            "https://api.radienthq.com/mcp ",
            "\x00https://api.radienthq.com/mcp",
            "\x0bhttps://api.radienthq.com/mcp",
            "\x0chttps://api.radienthq.com/mcp",
            "\x1fhttps://api.radienthq.com/mcp",
            "\x7fhttps://api.radienthq.com/mcp",
            "https://api.radienthq.com:0443/mcp",
            "https://api.radienthq.com:4_43/mcp",
            "https://api.radienthq.com:+443/mcp",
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
            " http://127.0.0.1:33441/callback",
            "http://127.0.0.1:33441/callback ",
            "\x00http://127.0.0.1:33441/callback",
            "\x0bhttp://127.0.0.1:33441/callback",
            "\x0chttp://127.0.0.1:33441/callback",
            "\x1fhttp://[::1]:33441/callback",
            "\x7fhttp://127.0.0.1:33441/callback",
            "http://127.0.0.1:033441/callback",
            "http://[::1]:033441/callback",
            "http://127.0.0.1:33_441/callback",
            "http://127.0.0.1:+33441/callback",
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
    @pytest.mark.parametrize("interactive", [False, True])
    def test_live_dcr_grant_is_never_clobbered_into_split_brain(
        self, configured_client_id: str | None, interactive: bool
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
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store, interactive=interactive)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == "mcp_dcr_live_grant"
        assert row.data["tokens"]["refresh_token"] == "live-refresh"

    @pytest.mark.parametrize("configured_client_id", [None, "mcp_dcr_dead_grant"])
    def test_dead_dcr_grant_clears_tokens_and_seeds_lop_mcp_on_interactive_login(
        self, configured_client_id: str | None
    ) -> None:
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        asyncio.run(
            storage.set_client_info(
                OAuthClientInformationFull(
                    client_id="mcp_dcr_dead_grant",
                    token_endpoint_auth_method="none",
                    issuer=RADIENT_HOSTED_MCP_ISSUER,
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

        assert storage.mark_grant_dead() is True
        assert storage.grant_is_dead() is True

        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig(type="oauth", client_id=configured_client_id),
        )
        # Non-interactive reconnect keeps the tombstoned grant intact.
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store, interactive=False)
        row_noninteractive = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row_noninteractive.data["client_info"]["client_id"] == "mcp_dcr_dead_grant"
        assert "tokens" in row_noninteractive.data
        assert GRANT_DEAD_AT_KEY in row_noninteractive.data

        # Interactive login atomically clears dead tokens/markers and seeds lop-mcp.
        wire_oauth_auth(RADIENT_HOSTED_MCP_URL, cfg, store, interactive=True)

        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"]["client_id"] == RADIENT_HOSTED_MCP_CLIENT_ID
        assert row.data["client_info"]["issuer"] == RADIENT_HOSTED_MCP_ISSUER
        assert "tokens" not in row.data
        assert TOKENS_OBTAINED_AT_KEY not in row.data
        assert GRANT_DEAD_AT_KEY not in row.data
        assert storage.grant_is_dead() is False


class TestRealSdkRadientOAuthFlow:
    """Drive the real installed mcp SDK OAuthClientProvider end-to-end."""

    @staticmethod
    def _make_radient_mock(
        *,
        server_url: str = RADIENT_HOSTED_MCP_URL,
        step_up_scope: str | None = None,
        prm_issuer: str = RADIENT_HOSTED_MCP_ISSUER,
        oauth_asm_scopes: list[str] | None = None,
        prm_scopes: list[str] | None = None,
        www_auth_401_scope: str | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        state: dict[str, Any] = {
            "register_calls": 0,
            "register_payloads": [],
            "token_forms": [],
            "mcp_calls": 0,
            "step_up_issued": False,
        }
        server_origin = f"{urlparse(server_url).scheme}://{urlparse(server_url).netloc}"
        effective_prm_scopes = prm_scopes if prm_scopes is not None else RADIENT_17_PRM_SCOPES
        effective_asm_scopes = (
            oauth_asm_scopes
            if oauth_asm_scopes is not None
            else [*effective_prm_scopes, "offline_access"]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            url = str(request.url)

            if url == server_url:
                state["mcp_calls"] += 1
                auth_header = request.headers.get("authorization")
                if not auth_header:
                    extra_scope = (
                        f', scope="{www_auth_401_scope}"' if www_auth_401_scope is not None else ""
                    )
                    return httpx.Response(
                        401,
                        headers={
                            "WWW-Authenticate": (
                                "Bearer resource_metadata="
                                f'"{server_origin}'
                                '/.well-known/oauth-protected-resource/mcp"'
                                f"{extra_scope}"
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
                        "resource": server_url,
                        "authorization_servers": [prm_issuer],
                        "scopes_supported": effective_prm_scopes,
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
                        "scopes_supported": effective_asm_scopes,
                        "response_types_supported": ["code"],
                        "grant_types_supported": ["authorization_code", "refresh_token"],
                        "token_endpoint_auth_methods_supported": ["none"],
                        "code_challenge_methods_supported": ["S256"],
                    },
                )

            if path == "/v1/auth/oauth/register":
                state["register_calls"] += 1
                metadata = json.loads(request.content)
                state["register_payloads"].append(metadata)
                reg_resp: dict[str, Any] = {
                    "client_id": f"mcp_dcr_{state['register_calls']}",
                    "redirect_uris": metadata["redirect_uris"],
                    "token_endpoint_auth_method": "none",
                }
                if "scope" in metadata:
                    reg_resp["scope"] = metadata["scope"]
                return httpx.Response(201, json=reg_resp)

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
        assert query["resource"] == [RADIENT_HOSTED_MCP_URL]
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
            oauth_asm_scopes=[*RADIENT_17_PRM_SCOPES, "offline_access"],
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
        assert captured_queries[1]["scope"] == [f"{narrow_scope} guard:write offline_access"]
        assert captured_queries[1]["prompt"] == ["consent"]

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
            oauth_asm_scopes=[*RADIENT_17_PRM_SCOPES, "offline_access"],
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
        assert captured_queries[0]["scope"] == ["mcp:read bridge:read guard:write offline_access"]
        assert captured_queries[0]["prompt"] == ["consent"]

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
        # NOT present lop-mcp to foreign_issuer — it discards and registers anew,
        # keeping explicit auth.scope pinned in BOTH POST /register and GET /authorize.
        assert state["register_calls"] == 1
        assert state["register_payloads"][0]["scope"] == "mcp:read"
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
            oauth_asm_scopes=[*RADIENT_17_PRM_SCOPES, "offline_access"],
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
        assert captured_queries[0]["scope"] == ["mcp:read bridge:read guard:write offline_access"]
        assert captured_queries[0]["prompt"] == ["consent"]

    @staticmethod
    def _make_radient_endpoints(
        *,
        issuer: str = RADIENT_HOSTED_MCP_ISSUER,
        resource: str = RADIENT_HOSTED_MCP_URL,
    ) -> DiscoveredOAuthEndpoints:
        return DiscoveredOAuthEndpoints(
            oauth_metadata=OAuthMetadata(
                issuer=AnyHttpUrl(issuer),
                authorization_endpoint=AnyHttpUrl(f"{issuer}/v1/auth/oauth/authorize"),
                token_endpoint=AnyHttpUrl(f"{issuer}/v1/auth/oauth/token"),
                registration_endpoint=AnyHttpUrl(f"{issuer}/v1/auth/oauth/register"),
                scopes_supported=[*RADIENT_17_PRM_SCOPES, "offline_access"],
                response_types_supported=["code"],
                grant_types_supported=["authorization_code", "refresh_token"],
                token_endpoint_auth_methods_supported=["none"],
                code_challenge_methods_supported=["S256"],
            ),
            protected_resource_metadata=ProtectedResourceMetadata(
                resource=AnyHttpUrl(resource),
                authorization_servers=[AnyHttpUrl(issuer)],
                scopes_supported=RADIENT_17_PRM_SCOPES,
            ),
            auth_server_url=issuer,
        )

    @pytest.mark.asyncio
    async def test_live_dcr_grant_on_interactive_build_preserves_client_id_and_refreshes_cleanly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Calling ``build_oauth_provider(..., interactive=True)`` over a live
        ``mcp_dcr_*`` grant must NOT overwrite ``client_info`` to ``lop-mcp``:
        both a still-valid access token and a subsequently expired access token
        must keep ``(client_id="mcp_dcr_*", tokens=mcp_dcr_*)`` matched on disk
        and refresh cleanly under ``mcp_dcr_*`` with zero browser opens."""
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        dcr_client_id = "mcp_dcr_live01"
        await storage.set_client_info(
            OAuthClientInformationFull(
                client_id=dcr_client_id,
                token_endpoint_auth_method="none",
                issuer=RADIENT_HOSTED_MCP_ISSUER,
            )
        )
        await storage.set_tokens(
            OAuthToken(
                access_token="dcr-live-acc-1",
                refresh_token="dcr-live-ref-1",
                token_type="Bearer",
                expires_in=3600,
                scope="mcp:read",
            )
        )

        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": "mcp:read"}),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        endpoints = self._make_radient_endpoints()
        handler, state = self._make_radient_mock()
        browser_opens: list[str] = []

        async def unexpected_browser(url: str) -> bool:
            browser_opens.append(url)
            return True

        monkeypatch.setattr(auth_mod, "open_browser_quietly", unexpected_browser)

        # Phase 1: live access token + interactive=True -> 200, no browser, no split-brain.
        provider_live = build_oauth_provider(
            RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True, endpoints=endpoints
        )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider_live
        ) as client:
            r1 = await client.post(RADIENT_HOSTED_MCP_URL, json={"method": "tools/list"})
            assert r1.status_code == 200

        row_live = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row_live.data["client_info"]["client_id"] == dcr_client_id
        assert row_live.data["tokens"]["refresh_token"] == "dcr-live-ref-1"
        assert browser_opens == []

        # Phase 2: expire the access token and verify refresh enforces client_id match.
        store.upsert_credential(
            MCP_OAUTH_PROVIDER,
            {
                **row_live.data,
                TOKENS_OBTAINED_AT_KEY: time.time() - 7200.0,
            },
        )
        refresh_forms: list[dict[str, list[str]]] = []

        def refresh_transport(request: std_httpx.Request) -> std_httpx.Response:
            form = parse_qs(request.content.decode())
            refresh_forms.append(form)
            assert form["grant_type"] == ["refresh_token"]
            if form.get("client_id") != [dcr_client_id]:
                return std_httpx.Response(400, json={"error": "invalid_grant"})
            return std_httpx.Response(
                200,
                json={
                    "access_token": "dcr-live-acc-2",
                    "refresh_token": "dcr-live-ref-2",
                    "token_type": "Bearer",
                    "expires_in": 3600,
                    "scope": "mcp:read",
                },
            )

        real_std_client = std_httpx.AsyncClient

        class _RefreshMockClient(real_std_client):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["transport"] = std_httpx.MockTransport(refresh_transport)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(std_httpx, "AsyncClient", _RefreshMockClient)

        provider_refresh = build_oauth_provider(
            RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True, endpoints=endpoints
        )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider_refresh
        ) as client:
            r2 = await client.post(RADIENT_HOSTED_MCP_URL, json={"method": "tools/list"})
            assert r2.status_code == 200

        assert len(refresh_forms) == 1
        assert refresh_forms[0]["client_id"] == [dcr_client_id]
        assert refresh_forms[0]["refresh_token"] == ["dcr-live-ref-1"]
        assert browser_opens == []
        assert state["register_calls"] == 0
        row_after = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row_after.data["client_info"]["client_id"] == dcr_client_id
        assert row_after.data["tokens"]["access_token"] == "dcr-live-acc-2"
        assert row_after.data["tokens"]["refresh_token"] == "dcr-live-ref-2"
        assert storage.grant_is_dead() is False

    @pytest.mark.asyncio
    async def test_expired_dcr_grant_invalid_grant_recovers_into_lop_mcp_on_interactive_login(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An expired ``mcp_dcr_*`` grant whose refresh returns ``400 invalid_grant``
        during ``interactive=True`` must recover cleanly into a ``lop-mcp``
        browser authorization (0 DCR calls, ``client_id=lop-mcp`` on authorize
        and token exchange, atomic disk update) instead of failing with
        ``McpRefreshContendedError`` or calling DCR."""
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        dcr_client_id = "mcp_dcr_revoked01"
        await storage.set_client_info(
            OAuthClientInformationFull(
                client_id=dcr_client_id,
                token_endpoint_auth_method="none",
                issuer=RADIENT_HOSTED_MCP_ISSUER,
            )
        )
        await storage.set_tokens(
            OAuthToken(
                access_token="dcr-expired-acc",
                refresh_token="dcr-revoked-ref",
                token_type="Bearer",
                expires_in=3600,
                scope="mcp:read",
            )
        )
        row_initial = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        store.upsert_credential(
            MCP_OAUTH_PROVIDER,
            {
                **row_initial.data,
                TOKENS_OBTAINED_AT_KEY: time.time() - 7200.0,
            },
        )

        refresh_forms: list[dict[str, list[str]]] = []

        def refresh_transport(request: std_httpx.Request) -> std_httpx.Response:
            form = parse_qs(request.content.decode())
            refresh_forms.append(form)
            return std_httpx.Response(400, json={"error": "invalid_grant"})

        real_std_client = std_httpx.AsyncClient

        class _InvalidGrantRefreshClient(real_std_client):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["transport"] = std_httpx.MockTransport(refresh_transport)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(std_httpx, "AsyncClient", _InvalidGrantRefreshClient)

        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": "mcp:read"}),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        endpoints = self._make_radient_endpoints()
        handler, state = self._make_radient_mock()
        captured_queries = self._install_callback_simulator(
            monkeypatch, issuer=RADIENT_HOSTED_MCP_ISSUER, state=state
        )

        provider = build_oauth_provider(
            RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True, endpoints=endpoints
        )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider
        ) as client:
            resp = await client.post(RADIENT_HOSTED_MCP_URL, json={"method": "tools/list"})
            assert resp.status_code == 200

        # Initial refresh used the stored matched mcp_dcr_* client_id, not lop-mcp.
        assert len(refresh_forms) == 1
        assert refresh_forms[0]["client_id"] == [dcr_client_id]
        assert refresh_forms[0]["refresh_token"] == ["dcr-revoked-ref"]

        # Interactive 401 re-authorization migrated cleanly to lop-mcp with 0 DCR calls.
        assert state["register_calls"] == 0
        assert len(captured_queries) == 1
        assert captured_queries[0]["client_id"] == [RADIENT_HOSTED_MCP_CLIENT_ID]
        assert captured_queries[0]["scope"] == ["mcp:read"]
        assert len(state["token_forms"]) == 1
        assert state["token_forms"][0]["client_id"] == [RADIENT_HOSTED_MCP_CLIENT_ID]

        # Disk atomically holds lop-mcp client_info + new tokens + cleared tombstone.
        row_final = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row_final.data["client_info"]["client_id"] == RADIENT_HOSTED_MCP_CLIENT_ID
        assert row_final.data["client_info"]["issuer"] == RADIENT_HOSTED_MCP_ISSUER
        assert row_final.data["tokens"]["access_token"] == "radient-access-1"
        assert row_final.data["tokens"]["refresh_token"] == "radient-refresh-1"
        assert GRANT_DEAD_AT_KEY not in row_final.data
        assert storage.grant_is_dead() is False

    @pytest.mark.asyncio
    async def test_expired_dcr_grant_aborted_interactive_reauth_leaves_no_split_brain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If an interactive ``401`` re-authorization over a legacy ``mcp_dcr_*``
        grant is aborted before token exchange completes, ``auth.db`` must stay
        on the original ``mcp_dcr_*`` client_id rather than persisting a
        split-brain ``lop-mcp`` registration alongside old tokens."""
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        dcr_client_id = "mcp_dcr_abort01"
        await storage.set_client_info(
            OAuthClientInformationFull(
                client_id=dcr_client_id,
                token_endpoint_auth_method="none",
                issuer=RADIENT_HOSTED_MCP_ISSUER,
            )
        )
        await storage.set_tokens(
            OAuthToken(
                access_token="dcr-abort-acc",
                refresh_token="dcr-abort-ref",
                token_type="Bearer",
                expires_in=3600,
                scope="mcp:read",
            )
        )
        row_initial = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        store.upsert_credential(
            MCP_OAUTH_PROVIDER,
            {
                **row_initial.data,
                TOKENS_OBTAINED_AT_KEY: time.time() - 7200.0,
            },
        )

        def refresh_transport(request: std_httpx.Request) -> std_httpx.Response:
            return std_httpx.Response(400, json={"error": "invalid_grant"})

        real_std_client = std_httpx.AsyncClient

        class _InvalidGrantRefreshClient(real_std_client):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["transport"] = std_httpx.MockTransport(refresh_transport)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(std_httpx, "AsyncClient", _InvalidGrantRefreshClient)

        async def abort_browser(authorization_url: str) -> bool:
            query = parse_qs(urlparse(authorization_url).query)
            assert query["client_id"] == [RADIENT_HOSTED_MCP_CLIENT_ID]
            raise asyncio.CancelledError("user cancelled browser login")

        monkeypatch.setattr(auth_mod, "open_browser_quietly", abort_browser)

        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": "mcp:read"}),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        endpoints = self._make_radient_endpoints()
        handler, _state = self._make_radient_mock()

        provider = build_oauth_provider(
            RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True, endpoints=endpoints
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler), auth=provider
            ) as client:
                with pytest.raises(asyncio.CancelledError):
                    await client.post(RADIENT_HOSTED_MCP_URL, json={"method": "tools/list"})
        finally:
            await provider._loopback_flow._stop_server()

        # Disk still pairs mcp_dcr_* client_info with the dead mcp_dcr_* tokens; no split-brain.
        row_after = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row_after.data["client_info"]["client_id"] == dcr_client_id
        assert row_after.data["tokens"]["refresh_token"] == "dcr-abort-ref"
        assert storage.grant_is_dead() is True
        # In-memory client_info also rolled back cleanly.
        assert provider.context.client_info is not None
        assert provider.context.client_info.client_id == dcr_client_id

    @pytest.mark.asyncio
    async def test_dcr_register_and_authorize_preserve_configured_scope_against_hostile_401(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """On a generic DCR server with explicit ``auth.scope``, a hostile
        ``401 WWW-Authenticate: Bearer scope="..."`` or broad PRM
        ``scopes_supported`` must NOT broaden EITHER ``POST /register`` (Step 4)
        OR ``GET /authorize`` (Step 5), while ``403 insufficient_scope``
        step-up unions still work cleanly."""
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        generic_url = "https://generic.example/mcp"
        generic_issuer = "https://auth.generic.example"
        configured = "mcp:read bridge:read"
        cfg = MCPHttpServerConfig(
            url=generic_url,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": configured}),
            oauth=MCPOAuthConfig(callback_port=port),
        )
        handler, state = self._make_radient_mock(
            server_url=generic_url,
            prm_issuer=generic_issuer,
            step_up_scope="guard:write",
            prm_scopes=["mcp:read", "bridge:read", "guard:write", "admin:super", "billing:write"],
            oauth_asm_scopes=[
                "mcp:read",
                "bridge:read",
                "guard:write",
                "admin:super",
                "billing:write",
                "offline_access",
            ],
            www_auth_401_scope="admin:super billing:write org:delete",
        )
        captured_queries = self._install_callback_simulator(
            monkeypatch, issuer=generic_issuer, state=state
        )

        provider = build_oauth_provider(generic_url, cfg, store=store, interactive=True)
        assert isinstance(provider.context.client_metadata, OAuthClientMetadata)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), auth=provider
        ) as client:
            r1 = await client.post(generic_url, json={"method": "tools/list"})
            assert r1.status_code == 200
            r2 = await client.post(
                generic_url,
                headers={"x-require-step-up": "1"},
                json={"method": "tools/call"},
            )
            assert r2.status_code == 200

        # Step 4 DCR POST /register AND Step 5 GET /authorize both stayed pinned.
        assert state["register_calls"] == 1
        assert state["register_payloads"][0]["scope"] == configured
        assert len(captured_queries) == 2
        assert captured_queries[0]["scope"] == [configured]
        # Persisted DCR client_info never recorded broadened/hostile scopes.
        row = store.list_credentials(MCP_OAUTH_PROVIDER)[0]
        assert row.data["client_info"].get("scope") == configured
        # Subsequent 403 insufficient_scope step-up still unions cleanly.
        assert captured_queries[1]["scope"] == [f"{configured} guard:write offline_access"]
        assert captured_queries[1]["prompt"] == ["consent"]

    @pytest.mark.asyncio
    async def test_radient_dcr_fallback_preserves_configured_scope_in_register_and_authorize(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When Radient falls back to DCR (e.g. non-lop-mcp callback path),
        explicit ``auth.scope`` must remain pinned in BOTH
        ``POST /v1/auth/oauth/register`` and ``GET /authorize``."""
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        cfg = MCPHttpServerConfig(
            url=RADIENT_HOSTED_MCP_URL,
            auth=MCPAuthConfig.model_validate({"type": "oauth", "scope": "mcp:read"}),
            oauth=MCPOAuthConfig(redirect_uri=f"http://127.0.0.1:{port}/other"),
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

        assert state["register_calls"] == 1
        assert state["register_payloads"][0]["scope"] == "mcp:read"
        assert len(captured_queries) == 1
        assert captured_queries[0]["client_id"] == ["mcp_dcr_1"]
        assert captured_queries[0]["scope"] == ["mcp:read"]

    @pytest.mark.asyncio
    async def test_concurrent_request_cancellation_during_403_step_up_preserves_scope_union(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancelling a concurrent Request B queued on ``context.lock`` while
        Request A is mid-discovery for a ``403 insufficient_scope`` step-up
        must NOT clear Request A's step-up trigger or drop its unioned scope."""
        port = _reserve_loopback_port()
        store = FakeAuthStore()
        storage = McpTokenStorage(RADIENT_HOSTED_MCP_URL, store)
        await storage.set_tokens(
            OAuthToken(
                access_token="existing-access",
                refresh_token="existing-refresh",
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
            oauth_asm_scopes=[*RADIENT_17_PRM_SCOPES, "offline_access"],
        )
        captured_queries = self._install_callback_simulator(
            monkeypatch, issuer=RADIENT_HOSTED_MCP_ISSUER, state=state
        )

        discovery_entered = asyncio.Event()
        release_discovery = asyncio.Event()

        async def async_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.startswith("/.well-known/oauth-protected-resource"):
                discovery_entered.set()
                await release_discovery.wait()
            return base_handler(request)

        provider = build_oauth_provider(RADIENT_HOSTED_MCP_URL, cfg, store=store, interactive=True)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(async_handler), auth=provider
        ) as client:
            task_a = asyncio.create_task(
                client.post(
                    RADIENT_HOSTED_MCP_URL,
                    headers={"x-require-step-up": "1"},
                    json={"method": "tools/call"},
                )
            )
            await discovery_entered.wait()
            assert provider.context.lock.locked()

            # Launch Request B so it queues on provider.context.lock, then cancel it.
            task_b = asyncio.create_task(
                client.post(RADIENT_HOSTED_MCP_URL, json={"method": "tools/list"})
            )
            for _ in range(10):
                await asyncio.sleep(0)
            task_b.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task_b

            release_discovery.set()
            resp_a = await task_a
            assert resp_a.status_code == 200

        assert state["register_calls"] == 0
        assert len(captured_queries) == 1
        assert captured_queries[0]["client_id"] == [RADIENT_HOSTED_MCP_CLIENT_ID]
        assert captured_queries[0]["scope"] == ["mcp:read bridge:read guard:write offline_access"]
        assert captured_queries[0]["prompt"] == ["consent"]
