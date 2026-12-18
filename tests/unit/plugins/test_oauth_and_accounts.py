"""Tests for multi-account OAuth engine, RS256 JWKS verification, broker/BYO, and refresh races."""

from __future__ import annotations

import base64
import html
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from local_operator.plugins.accounts import (
    GOOGLE_WORKSPACE_AUTH_PROVIDER,
    MICROSOFT_365_AUTH_PROVIDER,
    MICROSOFT_PERSONAL_TENANT_ID,
    PluginAccountError,
    PluginAccountSummary,
    disconnect_account,
    get_account,
    list_accounts,
    rename_account,
    resolve_account,
    set_default_account,
    upsert_plugin_account,
)
from local_operator.plugins.oauth import (
    BROKER_CONFIG_PATH,
    BROKER_TOKEN_PATH,
    GOOGLE_JWKS_URL,
    GOOGLE_OAUTH_CLIENT_ID_ENV,
    GOOGLE_OAUTH_CLIENT_SECRET_ENV,
    MICROSOFT_JWKS_URL,
    MS_OAUTH_CLIENT_ID_ENV,
    MS_OAUTH_TENANT_ID_ENV,
    OAUTH_BROKER_URL_ENV,
    _validate_endpoint_url,
    clear_oauth_caches,
    connect_plugin_account,
    fetch_broker_google_client_id,
    get_valid_access_token,
    refresh_plugin_oauth_credential,
    resolve_google_oauth_client,
    resolve_microsoft_oauth_client,
    verify_google_id_token,
    verify_microsoft_id_token,
)
from local_operator.plugins.store import PluginStore
from local_operator.providers.auth_store import (
    GRANT_DEAD_AT_KEY,
    REFRESH_SEND_UNCONFIRMED_KEY,
    AuthStore,
    CredentialInvalidError,
)
from local_operator.providers.oauth.callback_server import (
    ConfigurationError,
    LoginError,
)
from local_operator.secrets.access import open_store as open_secret_store


def _generate_rsa_jwk_pair(kid: str = "test-key-1") -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_nums = private_key.public_key().public_numbers()

    def _int_b64url(val: int) -> str:
        raw = val.to_bytes((val.bit_length() + 7) // 8, "big")
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    jwk = {
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": kid,
        "n": _int_b64url(pub_nums.n),
        "e": _int_b64url(pub_nums.e),
    }
    return private_key, jwk


def _sign_id_token(
    private_key: rsa.RSAPrivateKey,
    claims: dict[str, Any],
    *,
    kid: str = "test-key-1",
) -> str:
    return jwt.encode(claims, private_key, algorithm="RS256", headers={"kid": kid})


def _make_store(tmp_path: Path) -> AuthStore:
    return AuthStore(tmp_path / "auth.db", config_dir=tmp_path)


# ---------------------------------------------------------------------------
# Multi-Account Storage & Account Management CRUD
# ---------------------------------------------------------------------------


def test_multi_account_parallel_storage_and_crud(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    try:
        # 2 Google accounts (Work + Personal), same provider bucket, distinct sub keys
        g_work = upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "google-sub-work",
                "email": "alice@acme.com",
                "display_name": "Alice Acme",
                "domain": "acme.com",
                "account_type": "workspace",
                "bundles": ["gmail_read_draft", "gmail_send", "calendar", "drive"],
                "scopes": ["openid", "email", "https://www.googleapis.com/auth/gmail.readonly"],
                "access": "ya29.secret-work-access-token-1234567890",
                "refresh": "1//secret-work-refresh-token-1234567890",
                "expires": int(time.time() * 1000) + 3_600_000,
                "client_mode": "broker",
            },
            label="Work",
            config_root=tmp_path,
            auth_store=store,
        )
        g_personal = upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "google-sub-personal",
                "email": "alice.personal@gmail.com",
                "display_name": "Alice Personal",
                "domain": "gmail.com",
                "account_type": "personal",
                "bundles": ["gmail_read_draft", "drive"],
                "scopes": ["openid", "email", "https://www.googleapis.com/auth/gmail.readonly"],
                "access": "ya29.secret-personal-access-token-1234567890",
                "refresh": "1//secret-personal-refresh-token-1234567890",
                "expires": int(time.time() * 1000) + 3_600_000,
                "client_mode": "broker",
            },
            label="Personal",
            config_root=tmp_path,
            auth_store=store,
        )
        assert g_work.is_default is True
        assert g_personal.is_default is False

        # Strictly token-free summary check
        dumped_json = json.dumps(
            [g_work.model_dump(mode="json"), g_personal.model_dump(mode="json")]
        )
        assert "secret-work-access-token" not in dumped_json
        assert "secret-work-refresh-token" not in dumped_json
        assert "secret-personal-access-token" not in dumped_json
        assert "secret-personal-refresh-token" not in dumped_json

        # Extra forbidden on PluginAccountSummary prevents token smuggling
        with pytest.raises(Exception):
            PluginAccountSummary.model_validate({**g_work.model_dump(), "access": "leaked-token"})

        # 2 Microsoft accounts: Personal MSA + Work Entra (distinct tid:oid keys)
        m_personal = upsert_plugin_account(
            MICROSOFT_365_AUTH_PROVIDER,
            {
                "account_id": f"{MICROSOFT_PERSONAL_TENANT_ID}:oid-personal-1",
                "email": "alice@outlook.com",
                "display_name": "Alice Outlook",
                "domain": "outlook.com",
                "tenant_id": MICROSOFT_PERSONAL_TENANT_ID,
                "account_type": "personal",
                "bundles": ["mail_read_draft", "calendar", "onedrive"],
                "scopes": ["openid", "Mail.ReadWrite"],
                "access": "ms-personal-access-token-987654321",
                "refresh": "ms-personal-refresh-token-987654321",
                "expires": int(time.time() * 1000) + 3_600_000,
                "client_mode": "public_pkce",
            },
            label="Personal",
            config_root=tmp_path,
            auth_store=store,
        )
        m_work = upsert_plugin_account(
            MICROSOFT_365_AUTH_PROVIDER,
            {
                "account_id": "11111111-2222-3333-4444-555555555555:oid-work-1",
                "email": "alice@contoso.com",
                "display_name": "Alice Contoso",
                "domain": "contoso.com",
                "tenant_id": "11111111-2222-3333-4444-555555555555",
                "account_type": "work_school",
                "bundles": ["mail_read_draft", "mail_send", "calendar", "onedrive", "sharepoint"],
                "scopes": ["openid", "Mail.ReadWrite", "Mail.Send", "Sites.Read.All"],
                "access": "ms-work-access-token-987654321",
                "refresh": "ms-work-refresh-token-987654321",
                "expires": int(time.time() * 1000) + 3_600_000,
                "client_mode": "public_pkce",
            },
            label="Contoso",
            config_root=tmp_path,
            auth_store=store,
        )
        assert m_personal.account_type == "personal"
        assert m_work.account_type == "work_school"

        assert len(list_accounts("google-workspace", config_root=tmp_path, auth_store=store)) == 2
        assert len(list_accounts("microsoft-365", config_root=tmp_path, auth_store=store)) == 2

        # Rename preserves default flag and tokens
        renamed = rename_account(
            "google-workspace", "google-sub-work", "Acme HQ", config_root=tmp_path, auth_store=store
        )
        assert renamed.label == "Acme HQ"
        assert renamed.is_default is True

        # Switch default to Personal
        new_default = set_default_account(
            "google-workspace", "google-sub-personal", config_root=tmp_path, auth_store=store
        )
        assert new_default.is_default is True
        old_default = get_account(
            "google-workspace", "google-sub-work", config_root=tmp_path, auth_store=store
        )
        assert old_default is not None and old_default.is_default is False

        # Resolution tests
        default_read = resolve_account(
            "google-workspace", None, require_explicit_when_multiple=False, auth_store=store
        )
        assert default_read.summary.account_id == "google-sub-personal"
        assert default_read.default_used is True
        assert len(default_read.other_accounts) == 1

        with pytest.raises(PluginAccountError) as exc_info:
            resolve_account(
                "google-workspace", None, require_explicit_when_multiple=True, auth_store=store
            )
        assert exc_info.value.code == "explicit_account_required"

        # Match by label, email, domain, and substring
        assert (
            resolve_account("google-workspace", "Acme HQ", auth_store=store).summary.account_id
            == "google-sub-work"
        )
        assert (
            resolve_account(
                "google-workspace", "alice@acme.com", auth_store=store
            ).summary.account_id
            == "google-sub-work"
        )
        assert (
            resolve_account("google-workspace", "gmail.com", auth_store=store).summary.account_id
            == "google-sub-personal"
        )

        # Ambiguous selector fails cleanly listing candidates
        with pytest.raises(PluginAccountError) as amb_exc:
            resolve_account("google-workspace", "alice", auth_store=store)
        assert amb_exc.value.code == "ambiguous_account"
        assert len(amb_exc.value.candidates) == 2

        # Disconnecting the default promotes the remaining account automatically
        assert (
            disconnect_account("google-workspace", "google-sub-personal", auth_store=store) is True
        )
        remaining = list_accounts("google-workspace", auth_store=store)
        assert len(remaining) == 1
        assert remaining[0].account_id == "google-sub-work"
        assert remaining[0].is_default is True
    finally:
        store.close()


# ---------------------------------------------------------------------------
# RS256 JWKS OIDC Verification (Google + Microsoft)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_google_jwks_verification_happy_and_rejection_cases() -> None:
    clear_oauth_caches()
    priv1, jwk1 = _generate_rsa_jwk_pair("google-kid-1")
    priv2, jwk2 = _generate_rsa_jwk_pair("google-kid-2")
    jwks_fetches = 0
    serve_second_key = False

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal jwks_fetches
        if str(request.url) == GOOGLE_JWKS_URL:
            jwks_fetches += 1
            keys = [jwk1, jwk2] if serve_second_key else [jwk1]
            return httpx.Response(200, json={"keys": keys})
        return httpx.Response(404)

    now = int(time.time())
    client_id = "123456.apps.googleusercontent.com"
    nonce = "nonce-google-xyz"

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        valid_token = _sign_id_token(
            priv1,
            {
                "iss": "https://accounts.google.com",
                "aud": client_id,
                "azp": client_id,
                "sub": "109876543210",
                "email": "damian@gominerva.com",
                "email_verified": True,
                "name": "Damian Tran",
                "hd": "gominerva.com",
                "nonce": nonce,
                "iat": now - 5,
                "exp": now + 3600,
            },
            kid="google-kid-1",
        )
        identity = await verify_google_id_token(
            valid_token, client_id=client_id, nonce=nonce, http_client=http
        )
        assert identity.account_id == "109876543210"
        assert identity.email == "damian@gominerva.com"
        assert identity.domain == "gominerva.com"
        assert identity.account_type == "workspace"
        assert jwks_fetches == 1

        # Key rotation: unknown kid triggers one cache-bypass JWKS refetch
        serve_second_key = True
        rotated_token = _sign_id_token(
            priv2,
            {
                "iss": "accounts.google.com",
                "aud": client_id,
                "sub": "999999999",
                "email": "personal@gmail.com",
                "email_verified": True,
                "nonce": nonce,
                "iat": now - 5,
                "exp": now + 3600,
            },
            kid="google-kid-2",
        )
        identity2 = await verify_google_id_token(
            rotated_token, client_id=client_id, nonce=nonce, http_client=http
        )
        assert identity2.account_type == "personal"
        assert jwks_fetches == 2

        # Wrong aud rejected
        bad_aud = _sign_id_token(
            priv1,
            {
                "iss": "https://accounts.google.com",
                "aud": "other-client.apps.googleusercontent.com",
                "sub": "1",
                "email": "a@b.com",
                "email_verified": True,
                "nonce": nonce,
                "iat": now,
                "exp": now + 3600,
            },
            kid="google-kid-1",
        )
        with pytest.raises(LoginError):
            await verify_google_id_token(
                bad_aud, client_id=client_id, nonce=nonce, http_client=http
            )

        # Wrong iss rejected
        bad_iss = _sign_id_token(
            priv1,
            {
                "iss": "https://evil.example.com",
                "aud": client_id,
                "sub": "1",
                "email": "a@b.com",
                "email_verified": True,
                "nonce": nonce,
                "iat": now,
                "exp": now + 3600,
            },
            kid="google-kid-1",
        )
        with pytest.raises(LoginError):
            await verify_google_id_token(
                bad_iss, client_id=client_id, nonce=nonce, http_client=http
            )

        # Wrong nonce rejected
        bad_nonce = _sign_id_token(
            priv1,
            {
                "iss": "https://accounts.google.com",
                "aud": client_id,
                "sub": "1",
                "email": "a@b.com",
                "email_verified": True,
                "nonce": "wrong-nonce",
                "iat": now,
                "exp": now + 3600,
            },
            kid="google-kid-1",
        )
        with pytest.raises(LoginError):
            await verify_google_id_token(
                bad_nonce, client_id=client_id, nonce=nonce, http_client=http
            )

        # Expired token rejected
        expired_tok = _sign_id_token(
            priv1,
            {
                "iss": "https://accounts.google.com",
                "aud": client_id,
                "sub": "1",
                "email": "a@b.com",
                "email_verified": True,
                "nonce": nonce,
                "iat": now - 7200,
                "exp": now - 120,
            },
            kid="google-kid-1",
        )
        with pytest.raises(LoginError):
            await verify_google_id_token(
                expired_tok, client_id=client_id, nonce=nonce, http_client=http
            )


@pytest.mark.asyncio
async def test_microsoft_jwks_verification_personal_work_and_rejections() -> None:
    clear_oauth_caches()
    priv, jwk = _generate_rsa_jwk_pair("ms-kid-1")

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == MICROSOFT_JWKS_URL:
            return httpx.Response(200, json={"keys": [jwk]})
        return httpx.Response(404)

    now = int(time.time())
    client_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    nonce = "nonce-ms-123"

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        # Personal MSA account
        msa_tok = _sign_id_token(
            priv,
            {
                "iss": f"https://login.microsoftonline.com/{MICROSOFT_PERSONAL_TENANT_ID}/v2.0",
                "aud": client_id,
                "tid": MICROSOFT_PERSONAL_TENANT_ID,
                "oid": "00000000-0000-0000-1111-222222222222",
                "preferred_username": "damian@outlook.com",
                "name": "Damian Personal",
                "nonce": nonce,
                "iat": now - 5,
                "exp": now + 3600,
            },
            kid="ms-kid-1",
        )
        msa_id = await verify_microsoft_id_token(
            msa_tok, client_id=client_id, nonce=nonce, http_client=http
        )
        assert (
            msa_id.account_id
            == f"{MICROSOFT_PERSONAL_TENANT_ID}:00000000-0000-0000-1111-222222222222"
        )
        assert msa_id.account_type == "personal"
        assert msa_id.email == "damian@outlook.com"

        # Work/School Entra account
        work_tid = "77777777-8888-9999-aaaa-bbbbbbbbbbbb"
        work_tok = _sign_id_token(
            priv,
            {
                "iss": f"https://login.microsoftonline.com/{work_tid}/v2.0",
                "aud": client_id,
                "tid": work_tid,
                "oid": "cccccccc-dddd-eeee-ffff-111111111111",
                "email": "damian@contoso.com",
                "name": "Damian Work",
                "nonce": nonce,
                "iat": now - 5,
                "exp": now + 3600,
            },
            kid="ms-kid-1",
        )
        work_id = await verify_microsoft_id_token(
            work_tok, client_id=client_id, nonce=nonce, http_client=http
        )
        assert work_id.account_id == f"{work_tid}:cccccccc-dddd-eeee-ffff-111111111111"
        assert work_id.account_type == "work_school"
        assert work_id.tenant_id == work_tid

        # Mismatched issuer vs tid MUST be rejected
        spoofed_iss = _sign_id_token(
            priv,
            {
                "iss": "https://login.microsoftonline.com/other-tenant-id/v2.0",
                "aud": client_id,
                "tid": work_tid,
                "oid": "oid-1",
                "preferred_username": "spoof@contoso.com",
                "nonce": nonce,
                "iat": now - 5,
                "exp": now + 3600,
            },
            kid="ms-kid-1",
        )
        with pytest.raises(LoginError):
            await verify_microsoft_id_token(
                spoofed_iss, client_id=client_id, nonce=nonce, http_client=http
            )


# ---------------------------------------------------------------------------
# Broker Mode Discovery + Loopback PKCE + BYO Mode + Secret Redaction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_google_broker_discovery_loopback_exchange_and_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_oauth_caches()
    priv, jwk = _generate_rsa_jwk_pair("broker-kid-1")
    broker_base = "http://127.0.0.1:18888"
    discovered_client_id = "radient-broker-client.apps.googleusercontent.com"
    monkeypatch.setenv(OAUTH_BROKER_URL_ENV, broker_base)

    captured_broker_bodies: list[dict[str, Any]] = []
    captured_auth_params: dict[str, str] = {}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if url_str == f"{broker_base}{BROKER_CONFIG_PATH}":
            return httpx.Response(
                200,
                json={
                    "providers": {
                        "google-workspace": {
                            "enabled": True,
                            "client_id": discovered_client_id,
                        }
                    }
                },
            )
        if url_str == GOOGLE_JWKS_URL:
            return httpx.Response(200, json={"keys": [jwk]})
        if url_str == f"{broker_base}{BROKER_TOKEN_PATH}":
            body = json.loads(request.content.decode("utf-8"))
            captured_broker_bodies.append(body)
            now = int(time.time())
            if body["grant_type"] == "authorization_code":
                assert body["provider"] == "google-workspace"
                assert body["code_verifier"]
                assert body["redirect_uri"].startswith("http://127.0.0.1:")
                assert body["redirect_uri"].endswith("/oauth2callback")
                id_token = _sign_id_token(
                    priv,
                    {
                        "iss": "https://accounts.google.com",
                        "aud": discovered_client_id,
                        "sub": "sub-broker-user-1",
                        "email": "user@gominerva.com",
                        "email_verified": True,
                        "name": "Minerva User",
                        "hd": "gominerva.com",
                        "nonce": captured_auth_params["nonce"],
                        "iat": now - 2,
                        "exp": now + 3600,
                    },
                    kid="broker-kid-1",
                )
                return httpx.Response(
                    200,
                    json={
                        "access_token": "ya29.broker-access-initial-99999",
                        "refresh_token": "1//broker-refresh-initial-99999",
                        "expires_in": 3600,
                        "token_type": "Bearer",
                        "scope": (
                            "openid email profile "
                            "https://www.googleapis.com/auth/gmail.readonly "
                            "https://www.googleapis.com/auth/gmail.compose"
                        ),
                        "id_token": id_token,
                    },
                    headers={"Cache-Control": "no-store"},
                )
            if body["grant_type"] == "refresh_token":
                return httpx.Response(
                    200,
                    json={
                        "access_token": "ya29.broker-access-refreshed-77777",
                        "expires_in": 3600,
                        "token_type": "Bearer",
                    },
                )
        return httpx.Response(404)

    callback_threads: list[threading.Thread] = []

    def _simulate_browser(launch_url: str) -> None:
        parsed_launch = urlsplit(launch_url)
        assert parsed_launch.path == "/launch" and not parsed_launch.query

        def _hit_callback() -> None:
            with httpx.Client(follow_redirects=False) as sync_client:
                disclosure = sync_client.get(launch_url, timeout=5.0)
                assert disclosure.status_code == 200
                match = re.search(
                    r'action="/launch/confirm"[^>]*>.*?name="csrf_token"\s+value="([^"]+)"',
                    disclosure.text,
                    re.DOTALL,
                )
                assert match is not None
                confirm_url = launch_url.removesuffix("/launch") + "/launch/confirm"
                confirm = sync_client.post(
                    confirm_url,
                    data={"csrf_token": html.unescape(match.group(1))},
                    timeout=5.0,
                )
                assert confirm.status_code == 303
                auth_url = confirm.headers["location"]
                qs = parse_qs(urlsplit(auth_url).query)
                for k, v in qs.items():
                    captured_auth_params[k] = v[0]
                redirect_uri = qs["redirect_uri"][0]
                state = qs["state"][0]
                sync_client.get(
                    f"{redirect_uri}?code=auth-code-broker-1&state={state}",
                    timeout=5.0,
                )

        t = threading.Thread(target=_hit_callback, daemon=True)
        callback_threads.append(t)
        t.start()

    store = _make_store(tmp_path)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler)) as http:
            cid = await fetch_broker_google_client_id(broker_base, http_client=http)
            assert cid == discovered_client_id

            summary = await connect_plugin_account(
                "google-workspace",
                label="Minerva",
                bundles=["gmail_read_draft"],
                open_browser=_simulate_browser,
                config_root=tmp_path,
                auth_store=store,
                http_client=http,
            )
            assert summary.account_id == "sub-broker-user-1"
            assert summary.email == "user@gominerva.com"
            assert summary.label == "Minerva"
            assert summary.client_mode == "broker"
            assert summary.bundles == ["gmail_read_draft"]
            assert captured_auth_params["access_type"] == "offline"
            assert captured_auth_params["prompt"] == "select_account consent"
            assert captured_auth_params["include_granted_scopes"] == "true"

            # Verify refresh goes to broker JSON endpoint
            row = store.list_credentials(GOOGLE_WORKSPACE_AUTH_PROVIDER)[0]
            refreshed = await refresh_plugin_oauth_credential(
                dict(row.data),
                provider=GOOGLE_WORKSPACE_AUTH_PROVIDER,
                config_root=tmp_path,
                http_client=http,
            )
            assert refreshed["access"] == "ya29.broker-access-refreshed-77777"
            assert captured_broker_bodies[-1]["grant_type"] == "refresh_token"
            assert captured_broker_bodies[-1]["provider"] == "google-workspace"
    finally:
        for t in callback_threads:
            t.join(timeout=5.0)
        store.close()


@pytest.mark.asyncio
async def test_google_byo_mode_secret_store_and_error_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_oauth_caches()
    secret_val = "BYO_SUPER_SECRET_VALUE_DO_NOT_LEAK_9988"
    secret_store = open_secret_store(base=tmp_path, create=True)
    secret_store.set("MY_GOOGLE_BYO_SECRET", secret_val.encode("utf-8"))

    PluginStore(tmp_path).update_settings(
        "google-workspace",
        oauth_client_override={
            "client_id": "byo-client.apps.googleusercontent.com",
            "client_secret_ref": "MY_GOOGLE_BYO_SECRET",
        },
    )

    client = await resolve_google_oauth_client(config_root=tmp_path)
    assert client.mode == "byo"
    assert client.client_id == "byo-client.apps.googleusercontent.com"
    assert client.client_secret == secret_val

    # Token server echoes back secret in error body -> MUST be scrubbed from error message!
    refresh_tok = "1//super-secret-refresh-token-to-scrub-4455"

    def _error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "invalid_request",
                "error_description": f"echo secret={secret_val} refresh={refresh_tok}",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_error_handler)) as http:
        with pytest.raises(LoginError) as exc_info:
            await refresh_plugin_oauth_credential(
                {
                    "client_mode": "byo",
                    "client_id": "byo-client.apps.googleusercontent.com",
                    "refresh": refresh_tok,
                },
                provider=GOOGLE_WORKSPACE_AUTH_PROVIDER,
                config_root=tmp_path,
                http_client=http,
            )
        assert secret_val not in str(exc_info.value)
        assert refresh_tok not in str(exc_info.value)

    # Microsoft still fails cleanly if neither an override nor a default exists.
    monkeypatch.delenv(MS_OAUTH_CLIENT_ID_ENV, raising=False)
    monkeypatch.setattr("local_operator.plugins.oauth.DEFAULT_MICROSOFT_365_CLIENT_ID", "")
    with pytest.raises(ConfigurationError):
        resolve_microsoft_oauth_client(config_root=tmp_path)


@pytest.mark.asyncio
async def test_microsoft_loopback_pkce_connect_personal_and_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_oauth_caches()
    priv, jwk = _generate_rsa_jwk_pair("ms-flow-kid-1")
    ms_client_id = "12345678-1234-1234-1234-1234567890ab"
    monkeypatch.setenv(MS_OAUTH_CLIENT_ID_ENV, ms_client_id)

    captured_auth_params: dict[str, str] = {}
    captured_token_forms: list[dict[str, list[str]]] = []

    def _ms_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if url_str == MICROSOFT_JWKS_URL:
            return httpx.Response(200, json={"keys": [jwk]})
        if url_str == "https://login.microsoftonline.com/common/oauth2/v2.0/token":
            form = parse_qs(request.content.decode("utf-8"))
            captured_token_forms.append(form)
            assert form["client_id"] == [ms_client_id]
            assert "client_secret" not in form  # 100% secretless public PKCE
            assert form["code_verifier"][0]
            assert form["redirect_uri"][0].startswith("http://localhost:")
            assert form["redirect_uri"][0].endswith("/callback")
            now = int(time.time())
            id_token = _sign_id_token(
                priv,
                {
                    "iss": f"https://login.microsoftonline.com/{MICROSOFT_PERSONAL_TENANT_ID}/v2.0",
                    "aud": ms_client_id,
                    "tid": MICROSOFT_PERSONAL_TENANT_ID,
                    "oid": "oid-flow-personal-1",
                    "preferred_username": "damian@outlook.com",
                    "name": "Damian Outlook",
                    "nonce": captured_auth_params["nonce"],
                    "iat": now - 2,
                    "exp": now + 3600,
                },
                kid="ms-flow-kid-1",
            )
            return httpx.Response(
                200,
                json={
                    "access_token": "ms-access-flow-1",
                    "refresh_token": "ms-refresh-flow-1",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                    "scope": (
                        "openid profile email offline_access User.Read "
                        "Mail.ReadWrite Calendars.ReadWrite Files.ReadWrite"
                    ),
                    "id_token": id_token,
                },
            )
        return httpx.Response(404)

    callback_threads: list[threading.Thread] = []

    def _simulate_browser(auth_url: str) -> None:
        parsed = urlsplit(auth_url)
        qs = parse_qs(parsed.query)
        for k, v in qs.items():
            captured_auth_params[k] = v[0]
        redirect_uri = qs["redirect_uri"][0]
        state = qs["state"][0]

        def _hit_callback() -> None:
            with httpx.Client() as sync_client:
                sync_client.get(
                    f"{redirect_uri}?code=ms-code-1&state={state}",
                    timeout=5.0,
                )

        t = threading.Thread(target=_hit_callback, daemon=True)
        callback_threads.append(t)
        t.start()

    store = _make_store(tmp_path)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_ms_handler)) as http:
            summary = await connect_plugin_account(
                "microsoft-365",
                label="Outlook Personal",
                bundles=["mail_read_draft", "calendar", "onedrive"],
                open_browser=_simulate_browser,
                config_root=tmp_path,
                auth_store=store,
                http_client=http,
            )
            assert summary.account_id == f"{MICROSOFT_PERSONAL_TENANT_ID}:oid-flow-personal-1"
            assert summary.account_type == "personal"
            assert summary.label == "Outlook Personal"
            assert summary.client_mode == "public_pkce"
            assert captured_auth_params["prompt"] == "select_account"
            assert "offline_access" in captured_auth_params["scope"]
            assert captured_auth_params["code_challenge_method"] == "S256"
    finally:
        for t in callback_threads:
            t.join(timeout=5.0)
        store.close()


# ---------------------------------------------------------------------------
# Isolated invalid_grant Tombstone (Account A dies -> Account B unaffected!)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_isolated_invalid_grant_tombstone_leaves_sibling_healthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_oauth_caches()
    monkeypatch.setenv(GOOGLE_OAUTH_CLIENT_ID_ENV, "byo-iso.apps.googleusercontent.com")
    monkeypatch.setenv(GOOGLE_OAUTH_CLIENT_SECRET_ENV, "byo-iso-secret-12345678")

    # Spin up a tiny loopback mock token server: revokes token A, refreshes token B
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            form = parse_qs(raw)
            rt = (form.get("refresh_token") or [""])[0]
            if rt == "refresh-dead-A":
                body = json.dumps(
                    {"error": "invalid_grant", "error_description": "Token revoked"}
                ).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps(
                {
                    "access_token": "ya29.fresh-token-B",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    store = _make_store(tmp_path)
    try:
        token_url = f"http://127.0.0.1:{port}/token"
        past_ms = int(time.time() * 1000) - 60_000
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-A",
                "email": "a@example.com",
                "access": "ya29.expired-A",
                "refresh": "refresh-dead-A",
                "expires": past_ms,
                "client_mode": "byo",
                "client_id": "byo-iso.apps.googleusercontent.com",
                "token_url": token_url,
            },
            label="Account A",
            config_root=tmp_path,
            auth_store=store,
        )
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-B",
                "email": "b@example.com",
                "access": "ya29.expired-B",
                "refresh": "refresh-live-B",
                "expires": past_ms,
                "client_mode": "byo",
                "client_id": "byo-iso.apps.googleusercontent.com",
                "token_url": token_url,
            },
            label="Account B",
            config_root=tmp_path,
            auth_store=store,
        )

        with pytest.raises(CredentialInvalidError):
            await get_valid_access_token(
                GOOGLE_WORKSPACE_AUTH_PROVIDER,
                "sub-A",
                config_root=tmp_path,
                auth_store=store,
            )

        # Account A is tombstoned (needs_reauth), Account B refreshes cleanly and stays connected!
        acct_a = get_account(GOOGLE_WORKSPACE_AUTH_PROVIDER, "sub-A", auth_store=store)
        acct_b = get_account(GOOGLE_WORKSPACE_AUTH_PROVIDER, "sub-B", auth_store=store)
        assert acct_a is not None and acct_a.status == "needs_reauth"
        assert acct_b is not None and acct_b.status == "connected"

        fresh_b = await get_valid_access_token(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            "sub-B",
            config_root=tmp_path,
            auth_store=store,
        )
        assert fresh_b == "ya29.fresh-token-B"
    finally:
        store.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# REAL 2-Process Rotating-Refresh-Token Race Test (Microsoft 365)
# ---------------------------------------------------------------------------


def test_two_process_rotating_refresh_token_race_issues_single_post(tmp_path: Path) -> None:
    """Two real OS processes racing one expiring Microsoft rotating refresh token
    must issue EXACTLY ONE refresh POST, avoid reuse revocation, and both receive
    the newly rotated access token.
    """
    lock = threading.Lock()
    state = {
        "valid_refresh": "ms-rotating-rt-v1",
        "refresh_calls": 0,
        "reuse_revocations": 0,
    }

    class _RotatingMsTokenHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            form = parse_qs(self.rfile.read(length).decode("utf-8"))
            presented = (form.get("refresh_token") or [""])[0]
            # Hold the POST open long enough that the second subprocess
            # definitely arrives while the first subprocess owns the SQLite lease.
            time.sleep(0.30)
            with lock:
                state["refresh_calls"] += 1
                if presented != state["valid_refresh"]:
                    state["reuse_revocations"] += 1
                    body = json.dumps(
                        {
                            "error": "invalid_grant",
                            "error_description": "refresh token reused - family revoked",
                        }
                    ).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                state["valid_refresh"] = "ms-rotating-rt-v2"
                body = json.dumps(
                    {
                        "access_token": "ms-fresh-access-v2",
                        "refresh_token": "ms-rotating-rt-v2",
                        "expires_in": 3600,
                        "token_type": "Bearer",
                        "scope": "openid profile email offline_access User.Read Mail.ReadWrite",
                    }
                ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RotatingMsTokenHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    account_id = f"{MICROSOFT_PERSONAL_TENANT_ID}:oid-race-test"
    store = _make_store(tmp_path)
    try:
        upsert_plugin_account(
            MICROSOFT_365_AUTH_PROVIDER,
            {
                "account_id": account_id,
                "email": "race@outlook.com",
                "display_name": "Race User",
                "tenant_id": MICROSOFT_PERSONAL_TENANT_ID,
                "oauth_tenant_id": "common",
                "account_type": "personal",
                "bundles": ["mail_read_draft"],
                "scopes": ["openid", "offline_access", "Mail.ReadWrite"],
                "access": "ms-expired-access-v1",
                "refresh": "ms-rotating-rt-v1",
                "expires": int(time.time() * 1000) - 120_000,
                "client_mode": "public_pkce",
                "client_id": "race-public-client-uuid",
                "token_url": f"http://127.0.0.1:{port}/token",
            },
            label="RaceAccount",
            config_root=tmp_path,
            auth_store=store,
        )
    finally:
        store.close()

    # Coordinate simultaneous start via a start-gate file so both processes race
    # immediately after Python imports finish.
    gate_file = tmp_path / "go.gate"
    ready_dir = tmp_path / "ready"
    ready_dir.mkdir()

    worker_script = f"""
import asyncio, json, pathlib, sys, time
from pathlib import Path
from local_operator.plugins.oauth import get_valid_access_token

idx = sys.argv[1]
pathlib.Path({str(ready_dir)!r}).joinpath(f"ready_{{idx}}").write_text("1")
gate = pathlib.Path({str(gate_file)!r})
while not gate.exists():
    time.sleep(0.01)

token = asyncio.run(
    get_valid_access_token(
        "microsoft-365",
        {account_id!r},
        config_root=Path({str(tmp_path)!r}),
        wait_timeout_s=10.0,
    )
)
print(json.dumps({{"worker": idx, "token": token}}))
"""

    child_env = {
        "HOME": str(tmp_path),
        "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path),
        "PATH": os.environ.get("PATH", ""),
        "TERM": "xterm-256color",
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
    }

    procs: list[subprocess.Popen[str]] = []
    try:
        for idx in ("1", "2"):
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-c", worker_script, idx],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=child_env,
                )
            )

        # Wait until both workers have finished importing and hit the barrier
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if (ready_dir / "ready_1").exists() and (ready_dir / "ready_2").exists():
                break
            time.sleep(0.02)
        assert (ready_dir / "ready_1").exists() and (ready_dir / "ready_2").exists()
        gate_file.write_text("go")

        outputs: list[dict[str, Any]] = []
        for proc in procs:
            stdout, stderr = proc.communicate(timeout=20.0)
            assert proc.returncode == 0, f"worker failed: {stderr}"
            outputs.append(json.loads(stdout.strip().splitlines()[-1]))

        assert state["refresh_calls"] == 1
        assert state["reuse_revocations"] == 0
        assert [o["token"] for o in outputs] == ["ms-fresh-access-v2", "ms-fresh-access-v2"]

        # Verify persisted row is sealed at rest (no plaintext tokens in auth.db)
        # and unseals to the rotated tokens with cleared markers.
        from local_operator.plugins.token_seal import REF_FIELD, unseal_plugin_tokens

        verify_store = _make_store(tmp_path)
        try:
            row = verify_store.list_credentials(MICROSOFT_365_AUTH_PROVIDER)[0]
            assert "access" not in row.data
            assert "refresh" not in row.data
            assert isinstance(row.data.get(REF_FIELD), str)
            assert row.data.get("has_refresh") is True
            unsealed = unseal_plugin_tokens(row.data, tmp_path)
            assert unsealed["access"] == "ms-fresh-access-v2"
            assert unsealed["refresh"] == "ms-rotating-rt-v2"
            assert REFRESH_SEND_UNCONFIRMED_KEY not in row.data
            assert GRANT_DEAD_AT_KEY not in row.data
        finally:
            verify_store.close()
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Wave 1 Remediation Regressions (B1, M3, M4, m1, m2, m5, n2)
# ---------------------------------------------------------------------------


def test_plugin_providers_excluded_from_mesh_credential_offers(tmp_path: Path) -> None:
    """B1: plugin:* accounts in auth.db must never enter Mesh Credential Pairing offers."""
    from local_operator.network.credentials import offers as mesh_offers
    from local_operator.network.credentials.types import is_device_bound_provider

    assert is_device_bound_provider(GOOGLE_WORKSPACE_AUTH_PROVIDER) is True
    assert is_device_bound_provider(MICROSOFT_365_AUTH_PROVIDER) is True
    assert is_device_bound_provider("plugin:future-connector") is True
    assert is_device_bound_provider("openai") is False

    future = int(time.time() * 1000) + 3_600_000
    store = _make_store(tmp_path)
    try:
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-mesh-g",
                "email": "private@gmail.com",
                "access": "tok-g",
                "refresh": "rt-g",
                "expires": future,
                "client_mode": "broker",
            },
            label="Personal",
            config_root=tmp_path,
            auth_store=store,
        )
        upsert_plugin_account(
            MICROSOFT_365_AUTH_PROVIDER,
            {
                "account_id": f"{MICROSOFT_PERSONAL_TENANT_ID}:oid-mesh-m",
                "email": "private@outlook.com",
                "tenant_id": MICROSOFT_PERSONAL_TENANT_ID,
                "access": "tok-m",
                "refresh": "rt-m",
                "expires": future,
                "client_mode": "public_pkce",
            },
            label="Outlook",
            config_root=tmp_path,
            auth_store=store,
        )
    finally:
        store.close()

    items = mesh_offers.build_items(tmp_path)
    offered_keys = [str(item.get("key") or "") for item in items]
    assert not any(k.startswith("plugin:") for k in offered_keys)


@pytest.mark.asyncio
async def test_broker_discovery_does_not_negative_cache_disabled_response() -> None:
    """M3: an enabled=False broker response must not poison the discovery cache."""
    clear_oauth_caches()
    broker_base = "http://127.0.0.1:19991"
    state = {"enabled": False, "calls": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == f"{broker_base}{BROKER_CONFIG_PATH}":
            state["calls"] += 1
            if not state["enabled"]:
                return httpx.Response(
                    200,
                    json={"providers": {"google-workspace": {"enabled": False, "client_id": ""}}},
                )
            return httpx.Response(
                200,
                json={
                    "providers": {
                        "google-workspace": {
                            "enabled": True,
                            "client_id": "live-cid.apps.googleusercontent.com",
                        }
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        with pytest.raises(ConfigurationError):
            await fetch_broker_google_client_id(broker_base, http_client=http)
        assert state["calls"] == 1
        state["enabled"] = True
        assert (
            await fetch_broker_google_client_id(broker_base, http_client=http)
            == "live-cid.apps.googleusercontent.com"
        )
        assert state["calls"] == 2
        # Positive enabled response IS cached
        assert (
            await fetch_broker_google_client_id(broker_base, http_client=http)
            == "live-cid.apps.googleusercontent.com"
        )
        assert state["calls"] == 2


@pytest.mark.asyncio
async def test_granular_consent_records_only_actually_granted_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3: if user unchecks Gmail/Mail on granular consent, record bundles=[], never requested."""
    clear_oauth_caches()
    priv, jwk = _generate_rsa_jwk_pair("granular-kid-1")
    broker_base = "http://127.0.0.1:19992"
    cid = "granular-cid.apps.googleusercontent.com"
    monkeypatch.setenv(OAUTH_BROKER_URL_ENV, broker_base)

    captured: dict[str, str] = {}
    callback_threads: list[threading.Thread] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == f"{broker_base}{BROKER_CONFIG_PATH}":
            return httpx.Response(
                200, json={"providers": {"google-workspace": {"enabled": True, "client_id": cid}}}
            )
        if url == GOOGLE_JWKS_URL:
            return httpx.Response(200, json={"keys": [jwk]})
        if url == f"{broker_base}{BROKER_TOKEN_PATH}":
            body = json.loads(request.content.decode("utf-8"))
            if body["grant_type"] == "authorization_code":
                now = int(time.time())
                id_tok = _sign_id_token(
                    priv,
                    {
                        "iss": "https://accounts.google.com",
                        "aud": cid,
                        "sub": "sub-granular-1",
                        "email": "granular@acme.com",
                        "email_verified": True,
                        "nonce": captured["nonce"],
                        "iat": now - 2,
                        "exp": now + 3600,
                    },
                    kid="granular-kid-1",
                )
                return httpx.Response(
                    200,
                    json={
                        "access_token": "ya29.granular-1",
                        "refresh_token": "1//granular-rt-1",
                        "expires_in": 3600,
                        # User unchecked ALL Gmail scopes on Google's granular consent screen!
                        "scope": "openid email profile",
                        "id_token": id_tok,
                    },
                )
            if body["grant_type"] == "refresh_token":
                return httpx.Response(
                    200,
                    json={
                        "access_token": "ya29.granular-2",
                        "expires_in": 3600,
                        "scope": "openid email profile",
                    },
                )
        return httpx.Response(404)

    def _sim_browser(launch_url: str) -> None:
        parsed_launch = urlsplit(launch_url)
        assert parsed_launch.path == "/launch" and not parsed_launch.query

        def _hit() -> None:
            with httpx.Client(follow_redirects=False) as c:
                disclosure = c.get(launch_url, timeout=5.0)
                assert disclosure.status_code == 200
                match = re.search(
                    r'action="/launch/confirm"[^>]*>.*?name="csrf_token"\s+value="([^"]+)"',
                    disclosure.text,
                    re.DOTALL,
                )
                assert match is not None
                confirm_url = launch_url.removesuffix("/launch") + "/launch/confirm"
                confirm = c.post(
                    confirm_url,
                    data={"csrf_token": html.unescape(match.group(1))},
                    timeout=5.0,
                )
                assert confirm.status_code == 303
                qs = parse_qs(urlsplit(confirm.headers["location"]).query)
                captured["nonce"] = qs["nonce"][0]
                redirect_uri = qs["redirect_uri"][0]
                state = qs["state"][0]
                c.get(f"{redirect_uri}?code=gran-code&state={state}", timeout=5.0)

        t = threading.Thread(target=_hit, daemon=True)
        callback_threads.append(t)
        t.start()

    store = _make_store(tmp_path)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            summary = await connect_plugin_account(
                "google-workspace",
                bundles=["gmail_read_draft", "gmail_send"],
                open_browser=_sim_browser,
                config_root=tmp_path,
                auth_store=store,
                http_client=http,
            )
            assert summary.bundles == []
            assert summary.scopes == ["openid", "email", "profile"]

            # Refresh returning narrowed scope clears stale bundles too
            refreshed = await refresh_plugin_oauth_credential(
                {
                    "client_mode": "broker",
                    "client_id": cid,
                    "broker_url": broker_base,
                    "refresh": "1//granular-rt-1",
                    "bundles": ["gmail_send"],
                },
                provider=GOOGLE_WORKSPACE_AUTH_PROVIDER,
                config_root=tmp_path,
                http_client=http,
            )
            assert refreshed["bundles"] == []
    finally:
        for t in callback_threads:
            t.join(timeout=5.0)
        store.close()


@pytest.mark.asyncio
async def test_short_lived_token_and_ms_sovereign_token_url_preserved(tmp_path: Path) -> None:
    """M4: short-lived token (<=60s) must not spin-timeout; sovereign MS token_url preserved."""
    clear_oauth_caches()
    refresh_calls = 0

    class _ShortTtlHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            nonlocal refresh_calls
            refresh_calls += 1
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "access_token": "tok-fresh-short-45s",
                    "refresh_token": "rt-short-v2",
                    "expires_in": 45,
                    "token_type": "Bearer",
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ShortTtlHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    now_ms = int(time.time() * 1000)
    store = _make_store(tmp_path)
    try:
        upsert_plugin_account(
            MICROSOFT_365_AUTH_PROVIDER,
            {
                "account_id": f"{MICROSOFT_PERSONAL_TENANT_ID}:oid-short-ttl",
                "email": "short@outlook.com",
                "tenant_id": MICROSOFT_PERSONAL_TENANT_ID,
                "access": "tok-expired-old",
                "refresh": "rt-short-v1",
                "expires": now_ms - 5_000,
                "client_mode": "public_pkce",
                "client_id": "cid-short",
                "token_url": f"http://127.0.0.1:{port}/token",
            },
            label="ShortTTL",
            config_root=tmp_path,
            auth_store=store,
        )
        t0 = time.monotonic()
        tok = await get_valid_access_token(
            MICROSOFT_365_AUTH_PROVIDER,
            f"{MICROSOFT_PERSONAL_TENANT_ID}:oid-short-ttl",
            config_root=tmp_path,
            auth_store=store,
            wait_timeout_s=2.0,
        )
        elapsed = time.monotonic() - t0
        assert tok == "tok-fresh-short-45s"
        assert refresh_calls == 1
        assert elapsed < 1.5
    finally:
        store.close()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)

    # Sovereign Microsoft token_url override is honored on refresh
    sovereign_url = "https://login.microsoftonline.us/organizations/oauth2/v2.0/token"
    PluginStore(tmp_path).update_settings(
        "microsoft-365",
        oauth_client_override={
            "client_id": "gov-client-uuid",
            "tenant_id": "organizations",
            "token_url": sovereign_url,
        },
    )
    seen_urls: list[str] = []

    def _sov_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "access_token": "ms-gov-fresh",
                "refresh_token": "ms-gov-rt-2",
                "expires_in": 3600,
                "scope": "openid offline_access Mail.ReadWrite",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_sov_handler)) as http:
        updated = await refresh_plugin_oauth_credential(
            {
                "client_mode": "public_pkce",
                "client_id": "gov-client-uuid",
                "oauth_tenant_id": "organizations",
                "refresh": "ms-gov-rt-1",
            },
            provider=MICROSOFT_365_AUTH_PROVIDER,
            config_root=tmp_path,
            http_client=http,
        )
        assert updated["access"] == "ms-gov-fresh"
        assert seen_urls == [sovereign_url]
        assert updated["token_url"] == sovereign_url


@pytest.mark.asyncio
async def test_jwks_multi_aud_azp_non_sig_and_single_tenant_and_url_query_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m1, m5, n2: azp check on multi-aud, JWK use='sig', single-tenant MS tid, no query URLs."""
    clear_oauth_caches()
    priv, jwk_sig = _generate_rsa_jwk_pair("kid-sig")
    jwk_enc = {**jwk_sig, "kid": "kid-enc", "use": "enc"}
    tenant_uuid = "aaaaaaaa-1111-2222-3333-444444444444"
    tenant_jwks_url = f"https://login.microsoftonline.com/{tenant_uuid}/discovery/v2.0/keys"
    seen_jwks_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_jwks_urls.append(url)
        if url in (GOOGLE_JWKS_URL, tenant_jwks_url, MICROSOFT_JWKS_URL):
            return httpx.Response(200, json={"keys": [jwk_sig, jwk_enc]})
        return httpx.Response(404)

    now = int(time.time())
    cid = "multi-aud-cid.apps.googleusercontent.com"

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        # m1: JWK with use="enc" must NOT verify an RS256 ID token
        enc_tok = _sign_id_token(
            priv,
            {
                "iss": "https://accounts.google.com",
                "aud": cid,
                "sub": "sub-1",
                "email": "u@acme.com",
                "email_verified": True,
                "nonce": "n1",
                "iat": now - 2,
                "exp": now + 3600,
            },
            kid="kid-enc",
        )
        with pytest.raises(LoginError):
            await verify_google_id_token(enc_tok, client_id=cid, nonce="n1", http_client=http)

        # m1: Multi-audience Google JWT without matching azp rejected; with matching azp accepted
        multi_no_azp = _sign_id_token(
            priv,
            {
                "iss": "https://accounts.google.com",
                "aud": [cid, "other-cid.apps.googleusercontent.com"],
                "sub": "sub-1",
                "email": "u@acme.com",
                "email_verified": True,
                "nonce": "n1",
                "iat": now - 2,
                "exp": now + 3600,
            },
            kid="kid-sig",
        )
        with pytest.raises(LoginError):
            await verify_google_id_token(multi_no_azp, client_id=cid, nonce="n1", http_client=http)

        multi_good_azp = _sign_id_token(
            priv,
            {
                "iss": "https://accounts.google.com",
                "aud": [cid, "other-cid.apps.googleusercontent.com"],
                "azp": cid,
                "sub": "sub-1",
                "email": "u@acme.com",
                "email_verified": True,
                "nonce": "n1",
                "iat": now - 2,
                "exp": now + 3600,
            },
            kid="kid-sig",
        )
        verified = await verify_google_id_token(
            multi_good_azp, client_id=cid, nonce="n1", http_client=http
        )
        assert verified.account_id == "sub-1"

        # m5: Single-tenant Microsoft config uses tenant-specific JWKS & rejects wrong tid
        monkeypatch.setenv(MS_OAUTH_CLIENT_ID_ENV, "ms-tenant-cid")
        monkeypatch.setenv(MS_OAUTH_TENANT_ID_ENV, tenant_uuid)
        ms_client = resolve_microsoft_oauth_client(config_root=tmp_path)
        assert ms_client.jwks_url == tenant_jwks_url

        wrong_tid = "bbbbbbbb-1111-2222-3333-444444444444"
        wrong_tid_tok = _sign_id_token(
            priv,
            {
                "iss": f"https://login.microsoftonline.com/{wrong_tid}/v2.0",
                "aud": "ms-tenant-cid",
                "tid": wrong_tid,
                "oid": "oid-1",
                "preferred_username": "wrong@other.com",
                "nonce": "n2",
                "iat": now - 2,
                "exp": now + 3600,
            },
            kid="kid-sig",
        )
        with pytest.raises(LoginError):
            await verify_microsoft_id_token(
                wrong_tid_tok,
                client_id="ms-tenant-cid",
                nonce="n2",
                expected_tenant=tenant_uuid,
                jwks_url=ms_client.jwks_url,
                http_client=http,
            )
        assert tenant_jwks_url in seen_jwks_urls

    # n2: Endpoint URL validator rejects query strings and fragments
    with pytest.raises(ConfigurationError):
        _validate_endpoint_url("https://api.radienthq.com?evil=1", label="broker")
    with pytest.raises(ConfigurationError):
        _validate_endpoint_url("https://api.radienthq.com#frag", label="broker")


@pytest.mark.asyncio
async def test_microsoft_reauth_scope_upgrade_preserves_existing_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m2: upgrading a Microsoft account with bundles=['sharepoint'] unions existing bundles."""
    clear_oauth_caches()
    priv, jwk = _generate_rsa_jwk_pair("ms-upgrade-kid")
    ms_client_id = "12345678-1234-1234-1234-1234567890ab"
    work_tid = "33333333-4444-5555-6666-777777777777"
    acct_id = f"{work_tid}:oid-upgrade-1"
    monkeypatch.setenv(MS_OAUTH_CLIENT_ID_ENV, ms_client_id)

    store = _make_store(tmp_path)
    callback_threads: list[threading.Thread] = []
    captured_scope: dict[str, str] = {}

    try:
        upsert_plugin_account(
            MICROSOFT_365_AUTH_PROVIDER,
            {
                "account_id": acct_id,
                "email": "alice@contoso.com",
                "tenant_id": work_tid,
                "account_type": "work_school",
                "bundles": ["mail_read_draft", "calendar", "onedrive"],
                "scopes": ["openid", "offline_access", "Mail.ReadWrite", "Calendars.ReadWrite"],
                "access": "old-tok",
                "refresh": "old-rt",
                "expires": int(time.time() * 1000) + 3_600_000,
                "client_mode": "public_pkce",
                "client_id": ms_client_id,
            },
            label="Contoso",
            config_root=tmp_path,
            auth_store=store,
        )

        def _handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url == MICROSOFT_JWKS_URL:
                return httpx.Response(200, json={"keys": [jwk]})
            if url == "https://login.microsoftonline.com/common/oauth2/v2.0/token":
                now = int(time.time())
                id_tok = _sign_id_token(
                    priv,
                    {
                        "iss": f"https://login.microsoftonline.com/{work_tid}/v2.0",
                        "aud": ms_client_id,
                        "tid": work_tid,
                        "oid": "oid-upgrade-1",
                        "preferred_username": "alice@contoso.com",
                        "nonce": captured_scope["nonce"],
                        "iat": now - 2,
                        "exp": now + 3600,
                    },
                    kid="ms-upgrade-kid",
                )
                return httpx.Response(
                    200,
                    json={
                        "access_token": "upgraded-tok",
                        "refresh_token": "upgraded-rt",
                        "expires_in": 3600,
                        "scope": captured_scope["scope"],
                        "id_token": id_tok,
                    },
                )
            return httpx.Response(404)

        def _sim_browser(auth_url: str) -> None:
            qs = parse_qs(urlsplit(auth_url).query)
            captured_scope["scope"] = qs["scope"][0]
            captured_scope["nonce"] = qs["nonce"][0]
            redirect_uri = qs["redirect_uri"][0]
            state = qs["state"][0]

            def _hit() -> None:
                with httpx.Client() as c:
                    c.get(f"{redirect_uri}?code=upg-code&state={state}", timeout=5.0)

            t = threading.Thread(target=_hit, daemon=True)
            callback_threads.append(t)
            t.start()

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            upgraded = await connect_plugin_account(
                "microsoft-365",
                bundles=["sharepoint"],
                reauth_account_id=acct_id,
                open_browser=_sim_browser,
                config_root=tmp_path,
                auth_store=store,
                http_client=http,
            )
            assert "Mail.ReadWrite" in captured_scope["scope"]
            assert "Calendars.ReadWrite" in captured_scope["scope"]
            assert "Files.ReadWrite" in captured_scope["scope"]
            assert "Sites.Read.All" in captured_scope["scope"]
            assert set(upgraded.bundles) >= {
                "mail_read_draft",
                "calendar",
                "onedrive",
                "sharepoint",
            }
    finally:
        for t in callback_threads:
            t.join(timeout=5.0)
        store.close()
