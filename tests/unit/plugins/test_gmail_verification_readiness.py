"""Unit tests for Google OAuth Restricted Scope / Gmail verification readiness.

Covers all 5 cohesive deliverables:
1. Narrow default Google OAuth scopes (``gmail_read_draft`` only).
2. Encrypted-at-rest plugin OAuth tokens in ``SecretStore`` (``token_seal`` +
   ``AuthStore`` upsert/add/refresh/delete + legacy fallback + fail-closed refs).
3. Prominent pre-consent disclosure: in-app person-only gate
   (``GOOGLE_WORKSPACE_CONSENT_GATE``) and CSRF-protected ``/launch`` HTML page.
4. User-facing ``lop plugins accounts`` and ``lop plugins disconnect`` CLI.
5. Updated ``local_operator/guides/plugins/GUIDE.md`` documentation.
"""

from __future__ import annotations

import asyncio
import html
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from local_operator.cli import build_cli_parser
from local_operator.harness.approval import (
    GOOGLE_WORKSPACE_CONSENT_GATE,
    ApprovalUnavailableError,
    never_auto_approved,
)
from local_operator.plugins import cli as plugins_cli
from local_operator.plugins.accounts import (
    GOOGLE_WORKSPACE_AUTH_PROVIDER,
    MICROSOFT_365_AUTH_PROVIDER,
    MICROSOFT_PERSONAL_TENANT_ID,
    disconnect_account,
    get_account,
    list_accounts,
    upsert_plugin_account,
)
from local_operator.plugins.oauth import (
    GOOGLE_ACCOUNT_PERMISSIONS_URL,
    GOOGLE_API_LIMITED_USE_URL,
    GOOGLE_API_USER_DATA_POLICY_URL,
    GOOGLE_BASE_SCOPES,
    GOOGLE_DEFAULT_BUNDLES,
    GOOGLE_OAUTH_CLIENT_ID_ENV,
    GOOGLE_OAUTH_CLIENT_SECRET_ENV,
    GOOGLE_WORKSPACE_PRIVACY_POLICY_URL,
    GoogleOAuthClient,
    GoogleWorkspaceOAuthFlow,
    Microsoft365OAuthFlow,
    MicrosoftOAuthClient,
    build_google_consent_disclosure,
    clear_oauth_caches,
    describe_google_consent_scopes,
    expand_scopes,
    get_valid_access_token,
)
from local_operator.plugins.token_seal import (
    REF_FIELD,
    REF_PATTERN,
    delete_plugin_tokens,
    seal_plugin_tokens,
    unseal_plugin_tokens,
)
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.oauth.callback_server import LoginCancelledError
from local_operator.providers.registry import provider_secret_value
from local_operator.secrets.access import open_store as open_secret_store
from tests.unit.plugins.test_agent_onboarding import (
    _BROKER,
    GOOGLE,
    MICROSOFT,
    Provider,
    loopback_get,
    loopback_post_form,
    owner_session,
)

# ---------------------------------------------------------------------------
# 1. Narrow default Google OAuth scopes
# ---------------------------------------------------------------------------


def test_google_default_bundles_narrowed_to_gmail_read_draft_only() -> None:
    assert GOOGLE_DEFAULT_BUNDLES == ("gmail_read_draft",)

    default_bundles, default_scopes = expand_scopes("google-workspace", None)
    assert default_bundles == ["gmail_read_draft"]
    assert set(default_scopes) == {
        *GOOGLE_BASE_SCOPES,
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.compose",
    }
    assert "https://www.googleapis.com/auth/gmail.send" not in default_scopes
    assert "https://www.googleapis.com/auth/gmail.modify" not in default_scopes
    assert not any("calendar" in s or "drive" in s for s in default_scopes)

    # Explicit incremental opt-in bundles remain supported.
    opt_bundles, opt_scopes = expand_scopes(
        "google-workspace", ["gmail_read_draft", "gmail_send", "calendar", "drive"]
    )
    assert opt_bundles == ["gmail_read_draft", "gmail_send", "calendar", "drive"]
    assert "https://www.googleapis.com/auth/gmail.send" in opt_scopes
    assert "https://www.googleapis.com/auth/calendar.events" in opt_scopes
    assert "https://www.googleapis.com/auth/drive.readonly" in opt_scopes

    full_bundles, full_scopes = expand_scopes("google-workspace", ["drive_full"])
    assert full_bundles == ["drive_full"]
    assert "https://www.googleapis.com/auth/drive" in full_scopes


# ---------------------------------------------------------------------------
# 2. Encrypted-at-rest plugin OAuth tokens in SecretStore
# ---------------------------------------------------------------------------


def test_token_seal_round_trip_and_fail_closed_ref_validation(tmp_path: Path) -> None:
    # Seed an arbitrary operator secret that a tampered ref must never read.
    sec = open_secret_store(base=tmp_path, create=True)
    sec.set("MY_PRIVATE_OPERATOR_SECRET", b"do-not-read-me")

    sealed = seal_plugin_tokens(
        {
            "type": "oauth",
            "account_id": "sub-1",
            "email": "alice@example.com",
            "access": "synthetic-secret-access-token",
            "refresh": "synthetic-rt-secret-refresh-token",
            "id_token": "eyJ.secret-id-token",
        },
        tmp_path,
    )
    ref = sealed[REF_FIELD]
    assert isinstance(ref, str) and REF_PATTERN.fullmatch(ref)
    assert sealed["has_refresh"] is True
    assert "access" not in sealed
    assert "refresh" not in sealed
    assert "id_token" not in sealed

    # Already-sealed dict with no new plaintext returns untouched without minting a new ref.
    sealed_again = seal_plugin_tokens(sealed, tmp_path)
    assert sealed_again == sealed

    # Unseal restores tokens cleanly in memory.
    unsealed = unseal_plugin_tokens(sealed, tmp_path)
    assert unsealed["access"] == "synthetic-secret-access-token"
    assert unsealed["refresh"] == "synthetic-rt-secret-refresh-token"
    assert unsealed["id_token"] == "eyJ.secret-id-token"

    # Malformed ref or arbitrary secret name fails closed (no fallback, no stray plaintext).
    for tampered in (
        {REF_FIELD: "MY_PRIVATE_OPERATOR_SECRET", "access": "spoofed"},
        {REF_FIELD: "PLUGIN_OAUTH_TOKENS_nothex", "refresh": "spoofed"},
        {REF_FIELD: "PLUGIN_OAUTH_TOKENS_" + "0" * 32},  # valid pattern, absent secret
    ):
        result = unseal_plugin_tokens(tampered, tmp_path)
        assert "access" not in result
        assert "refresh" not in result
        assert "id_token" not in result

    # Legacy unsealed row without REF_FIELD passes through cleanly.
    legacy = {"type": "oauth", "access": "legacy-access", "refresh": "legacy-refresh"}
    assert unseal_plugin_tokens(legacy, tmp_path)["access"] == "legacy-access"
    assert unseal_plugin_tokens(legacy, tmp_path)["refresh"] == "legacy-refresh"

    # Delete removes the secret cleanly and is idempotent.
    delete_plugin_tokens(sealed, tmp_path)
    assert provider_secret_value(ref, base=tmp_path) is None
    delete_plugin_tokens(sealed, tmp_path)  # idempotent on SecretNotFound

    # Absent store directory does not crash delete_plugin_tokens.
    delete_plugin_tokens({REF_FIELD: "PLUGIN_OAUTH_TOKENS_" + "a" * 32}, tmp_path / "missing-dir")


@pytest.mark.asyncio
async def test_auth_store_seals_rotates_upgrades_legacy_and_cleans_up_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_oauth_caches()
    monkeypatch.setenv(GOOGLE_OAUTH_CLIENT_ID_ENV, "byo-seal.apps.googleusercontent.com")
    monkeypatch.setenv(GOOGLE_OAUTH_CLIENT_SECRET_ENV, "byo-seal-secret-12345")

    refresh_counter = {"n": 0}

    class _TokenHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            form = parse_qs(self.rfile.read(length).decode("utf-8"))
            rt = (form.get("refresh_token") or [""])[0]
            refresh_counter["n"] += 1
            # First call: omit refresh_token (Google's standard non-rotating refresh)
            # Second call: rotate refresh_token
            payload: dict[str, Any] = {
                "access_token": f"synthetic-rotated-access-{refresh_counter['n']}-from-{rt}",
                "expires_in": 3600,
                "token_type": "Bearer",
            }
            if refresh_counter["n"] == 2:
                rotated_rt = "synthetic-rt-rotated-refresh-v2"
                payload["refresh_token"] = rotated_rt
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _TokenHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        token_url = f"http://127.0.0.1:{port}/token"
        past_ms = int(time.time() * 1000) - 60_000

        # 1) Upsert seals tokens at rest — raw SQLite auth.db holds ZERO plaintext tokens.
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-seal-1",
                "email": "sealed@acme.com",
                "bundles": ["gmail_read_draft"],
                "scopes": ["openid", "email", "https://www.googleapis.com/auth/gmail.readonly"],
                "access": "synthetic-initial-plaintext-access-SECRET",
                "refresh": "synthetic-rt-initial-plaintext-refresh-SECRET",
                "expires": past_ms,
                "client_mode": "byo",
                "client_id": "byo-seal.apps.googleusercontent.com",
                "token_url": token_url,
            },
            label="Work",
            config_root=tmp_path,
            auth_store=store,
        )

        def _raw_db_text() -> str:
            with sqlite3.connect(tmp_path / "auth.db") as conn:
                rows = conn.execute("SELECT data FROM auth_credentials").fetchall()
            return "\n".join(r[0] for r in rows)

        raw_before = _raw_db_text()
        assert "initial-plaintext-access-SECRET" not in raw_before
        assert "initial-plaintext-refresh-SECRET" not in raw_before

        row_before = store.list_credentials(GOOGLE_WORKSPACE_AUTH_PROVIDER)[0]
        old_ref = row_before.data[REF_FIELD]
        assert REF_PATTERN.fullmatch(old_ref)
        assert row_before.data["has_refresh"] is True
        assert provider_secret_value(old_ref, base=tmp_path) is not None

        # list_accounts reads status from metadata
        # (has_refresh=True -> connected even when access expired).
        acct = get_account(GOOGLE_WORKSPACE_AUTH_PROVIDER, "sub-seal-1", auth_store=store)
        assert acct is not None and acct.status == "connected"

        # 2) Refresh without refresh_token rotation preserves original refresh token,
        # seals under a fresh ref, and deletes old_ref after SQLite commit.
        tok1 = await get_valid_access_token(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            "sub-seal-1",
            config_root=tmp_path,
            auth_store=store,
        )
        assert (
            tok1 == "synthetic-rotated-access-1-from-synthetic-rt-initial-plaintext-refresh-SECRET"
        )
        row_after_1 = store.list_credentials(GOOGLE_WORKSPACE_AUTH_PROVIDER)[0]
        ref_1 = row_after_1.data[REF_FIELD]
        assert ref_1 != old_ref
        assert provider_secret_value(old_ref, base=tmp_path) is None
        assert provider_secret_value(ref_1, base=tmp_path) is not None
        assert "rotated-access-1" not in _raw_db_text()
        unsealed_1 = unseal_plugin_tokens(row_after_1.data, tmp_path)
        assert unsealed_1["refresh"] == "synthetic-rt-initial-plaintext-refresh-SECRET"

        # 3) Force refresh with refresh_token rotation seals new refresh token & deletes ref_1.
        tok2 = await get_valid_access_token(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            "sub-seal-1",
            force_refresh=True,
            stale_access_token=tok1,
            config_root=tmp_path,
            auth_store=store,
        )
        assert (
            tok2 == "synthetic-rotated-access-2-from-synthetic-rt-initial-plaintext-refresh-SECRET"
        )
        row_after_2 = store.list_credentials(GOOGLE_WORKSPACE_AUTH_PROVIDER)[0]
        ref_2 = row_after_2.data[REF_FIELD]
        assert ref_2 != ref_1
        assert provider_secret_value(ref_1, base=tmp_path) is None
        assert "rotated-refresh-v2" not in _raw_db_text()
        unsealed_2 = unseal_plugin_tokens(row_after_2.data, tmp_path)
        assert unsealed_2["refresh"] == "synthetic-rt-rotated-refresh-v2"

        # 4) disconnect_account removes both the auth.db row AND its SecretStore entry.
        assert disconnect_account(GOOGLE_WORKSPACE_AUTH_PROVIDER, "sub-seal-1", auth_store=store)
        assert store.list_credentials(GOOGLE_WORKSPACE_AUTH_PROVIDER) == []
        assert provider_secret_value(ref_2, base=tmp_path) is None

        # 5) Legacy unsealed row inserted directly into auth.db works AND auto-seals on refresh.
        legacy_payload = {
            "type": "oauth",
            "account_id": "sub-legacy-1",
            "email": "legacy@acme.com",
            "bundles": ["gmail_read_draft"],
            "scopes": ["openid", "email", "https://www.googleapis.com/auth/gmail.readonly"],
            "access": "synthetic-legacy-access",
            "refresh": "synthetic-rt-legacy-refresh",
            "expires": past_ms,
            "client_mode": "byo",
            "client_id": "byo-seal.apps.googleusercontent.com",
            "token_url": token_url,
            "is_default": True,
        }
        now_ms = int(time.time() * 1000)
        with sqlite3.connect(tmp_path / "auth.db") as conn:
            conn.execute(
                "INSERT INTO auth_credentials "
                "(provider, credential_type, identity_key, data, created_at, updated_at) "
                "VALUES (?, 'oauth', ?, ?, ?, ?)",
                (
                    GOOGLE_WORKSPACE_AUTH_PROVIDER,
                    "sub-legacy-1",
                    json.dumps(legacy_payload),
                    now_ms,
                    now_ms,
                ),
            )
            conn.commit()
        legacy_acct = get_account(GOOGLE_WORKSPACE_AUTH_PROVIDER, "sub-legacy-1", auth_store=store)
        assert legacy_acct is not None and legacy_acct.status == "connected"
        tok3 = await get_valid_access_token(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            "sub-legacy-1",
            config_root=tmp_path,
            auth_store=store,
        )
        assert tok3 == "synthetic-rotated-access-3-from-synthetic-rt-legacy-refresh"
        upgraded_row = store.list_credentials(GOOGLE_WORKSPACE_AUTH_PROVIDER)[0]
        assert REF_FIELD in upgraded_row.data
        assert "access" not in upgraded_row.data and "refresh" not in upgraded_row.data
        assert "legacy-refresh" not in _raw_db_text()
    finally:
        store.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 3. Prominent Pre-Consent Disclosure (person-only gate + /launch HTML + CSRF)
# ---------------------------------------------------------------------------


def test_google_consent_disclosure_content_and_person_only_gate() -> None:
    assert never_auto_approved(GOOGLE_WORKSPACE_CONSENT_GATE) is True

    default_text = build_google_consent_disclosure(None)
    assert "Local Operator" in default_text
    assert "Radient Cloud" in default_text
    assert "https://www.googleapis.com/auth/gmail.readonly" in default_text
    assert "https://www.googleapis.com/auth/gmail.compose" in default_text
    assert "technically permits sending" in default_text
    assert "stateless" in default_text
    assert "configured AI model provider" in default_text
    assert "encrypted at rest locally" in default_text
    assert "lop plugins disconnect google-workspace" in default_text
    assert GOOGLE_WORKSPACE_PRIVACY_POLICY_URL in default_text
    assert GOOGLE_API_USER_DATA_POLICY_URL in default_text
    assert GOOGLE_API_LIMITED_USE_URL in default_text
    assert GOOGLE_ACCOUNT_PERMISSIONS_URL in default_text
    assert "gmail.send" not in default_text

    # Optional bundles are accurately described when requested.
    wide_scopes = describe_google_consent_scopes(["gmail_read_draft", "calendar", "drive"])
    uris = {item["scope"] for item in wide_scopes}
    assert "https://www.googleapis.com/auth/calendar.events" in uris
    assert "https://www.googleapis.com/auth/drive.readonly" in uris


@pytest.mark.asyncio
async def test_google_launch_disclosure_html_csrf_confirm_and_cancel() -> None:
    client = GoogleOAuthClient(
        mode="broker",
        client_id="verify-client.apps.googleusercontent.com",
        client_secret=None,
        broker_url="https://broker.example.invalid",
        token_url="https://broker.example.invalid/v1/oauth/broker/token",
    )
    bundles, scopes = expand_scopes("google-workspace", None)
    async with httpx.AsyncClient() as http:
        flow = GoogleWorkspaceOAuthFlow(
            client,
            http,
            bundles=bundles,
            scopes=scopes,
            open_browser=lambda _url: None,
        )
        await flow._start_server()
        try:
            state = "test-state-123"
            flow._sent_state = state
            flow._launch_csrf_token = "csrf-secret-token-xyz"
            flow._pending_auth_url = await flow.generate_auth_url(state, flow.redirect_uri())
            loop = asyncio.get_running_loop()
            flow._captured = loop.create_future()
            flow._capture_error = loop.create_future()
            flow._cancelled = loop.create_future()

            base = f"http://127.0.0.1:{flow.bound_port}"

            # 1) GET /launch returns 200 OK disclosure HTML with strict security headers (NOT 302).
            launch_resp = await loopback_get(f"{base}/launch")
            headers_raw, body_bytes = launch_resp.split(b"\r\n\r\n", 1)
            headers_text = headers_raw.decode("latin-1")
            assert headers_text.startswith("HTTP/1.1 200 OK\r\n")
            assert "Cache-Control: no-store" in headers_text
            assert "X-Frame-Options: DENY" in headers_text
            assert (
                "Content-Security-Policy: "
                "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'" in headers_text
            )
            assert "Location:" not in headers_text

            body = body_bytes.decode("utf-8")
            assert "Local Operator" in body and "Radient Cloud" in body
            assert "https://www.googleapis.com/auth/gmail.readonly" in body
            assert "https://www.googleapis.com/auth/gmail.compose" in body
            assert GOOGLE_WORKSPACE_PRIVACY_POLICY_URL in body
            assert GOOGLE_API_USER_DATA_POLICY_URL in body
            assert GOOGLE_API_LIMITED_USE_URL in body
            assert GOOGLE_ACCOUNT_PERMISSIONS_URL in body
            assert "lop plugins disconnect google-workspace" in body
            assert "Continue to Google sign-in" in body

            match = re.search(
                r'action="/launch/confirm"[^>]*>.*?name="csrf_token"\s+value="([^"]+)"',
                body,
                re.DOTALL,
            )
            assert match is not None
            csrf = html.unescape(match.group(1))
            assert csrf == "csrf-secret-token-xyz"

            # 2) GET /launch/confirm -> 405 Method Not Allowed, no redirect.
            get_confirm = await loopback_get(f"{base}/launch/confirm")
            assert get_confirm.startswith(b"HTTP/1.1 405 Method Not Allowed\r\n")
            assert b"Location:" not in get_confirm

            # 3) POST /launch/confirm with bad/missing CSRF -> 403 Forbidden, no redirect.
            for bad_form in ({}, {"csrf_token": "wrong-token"}):
                bad_confirm = await loopback_post_form(f"{base}/launch/confirm", bad_form)
                assert bad_confirm.startswith(b"HTTP/1.1 403 Forbidden\r\n")
                assert b"Location:" not in bad_confirm

            # 4) POST /launch/confirm with valid CSRF -> 303 See Other to Google with narrow scopes.
            ok_confirm = await loopback_post_form(f"{base}/launch/confirm", {"csrf_token": csrf})
            assert ok_confirm.startswith(b"HTTP/1.1 303 See Other\r\n")
            loc = next(
                line.split(b": ", 1)[1].decode("latin-1")
                for line in ok_confirm.split(b"\r\n")
                if line.lower().startswith(b"location: ")
            )
            parsed_loc = urlsplit(loc)
            assert parsed_loc.scheme == "https" and parsed_loc.netloc == "accounts.google.com"
            qs = parse_qs(parsed_loc.query)
            assert set(qs["scope"][0].split()) == {
                "openid",
                "email",
                "profile",
                "https://www.googleapis.com/auth/gmail.readonly",
                "https://www.googleapis.com/auth/gmail.compose",
            }

            # 5) POST /cancel with bad CSRF -> 403 and flow stays alive.
            bad_cancel = await loopback_post_form(f"{base}/cancel", {"csrf_token": "nope"})
            assert bad_cancel.startswith(b"HTTP/1.1 403 Forbidden\r\n")
            assert not flow._cancelled.done()

            # 6) POST /cancel with valid CSRF -> 200 OK and cancels flow with LoginCancelledError.
            ok_cancel = await loopback_post_form(f"{base}/cancel", {"csrf_token": csrf})
            assert ok_cancel.startswith(b"HTTP/1.1 200 OK\r\n")
            assert b"Sign-in cancelled" in ok_cancel
            assert flow._cancelled.done()
            with pytest.raises(LoginCancelledError):
                await flow._await_code()
        finally:
            await flow._stop_server()


@pytest.mark.asyncio
async def test_microsoft_launch_keeps_immediate_302_redirect() -> None:
    ms_client = MicrosoftOAuthClient(client_id="12345678-1234-1234-1234-1234567890ab")
    bundles, scopes = expand_scopes("microsoft-365", ["mail_read_draft"])
    async with httpx.AsyncClient() as http:
        flow = Microsoft365OAuthFlow(
            ms_client,
            http,
            bundles=bundles,
            scopes=scopes,
            open_browser=lambda _url: None,
        )
        await flow._start_server()
        try:
            flow._pending_auth_url = await flow.generate_auth_url("ms-state", flow.redirect_uri())
            resp = await loopback_get(f"http://127.0.0.1:{flow.bound_port}/launch")
            assert resp.startswith(b"HTTP/1.1 302 Found\r\n")
            assert b"Location: https://login.microsoftonline.com/" in resp
        finally:
            await flow._stop_server()


@pytest.mark.asyncio
async def test_in_app_google_consent_gate_approves_denies_and_fails_closed_headless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.plugins import oauth as plugins_oauth
    from local_operator.tools import plugins_tool

    monkeypatch.setenv(plugins_oauth.OAUTH_BROKER_URL_ENV, _BROKER)
    monkeypatch.delenv(GOOGLE_OAUTH_CLIENT_ID_ENV, raising=False)
    monkeypatch.delenv(GOOGLE_OAUTH_CLIENT_SECRET_ENV, raising=False)
    monkeypatch.setattr(plugins_tool, "_browser_on_this_host", lambda: True)
    clear_oauth_caches()

    # 1) Denied disclosure fails closed: no browser opened, no config written.
    deny_dir = tmp_path / "deny"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(deny_dir / "config"))
    fake = Provider(GOOGLE)
    fake.install(monkeypatch)
    seen_gates: list[tuple[str, str]] = []

    async def deny_google_consent(tool_name: str, description: str) -> bool:
        seen_gates.append((tool_name, description))
        return tool_name != GOOGLE_WORKSPACE_CONSENT_GATE

    async with owner_session(deny_dir, approval=deny_google_consent) as (
        session,
        script,
        _,
        _,
    ):
        script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE}))
        await session.prompt("Connect my Gmail", input_surface="desktop")
        details = script.details()
        assert details["state"] == "denied", details
        assert not fake.browser_urls
        assert not list_accounts(GOOGLE, config_root=deny_dir / "config")
        assert any(name == GOOGLE_WORKSPACE_CONSENT_GATE for name, _ in seen_gates)
        consent_card = next(
            desc for name, desc in seen_gates if name == GOOGLE_WORKSPACE_CONSENT_GATE
        )
        assert GOOGLE_WORKSPACE_PRIVACY_POLICY_URL in consent_card
        assert "gmail.readonly" in consent_card and "gmail.compose" in consent_card

    # 2) Headless / missing approval gate fails closed without opening a browser.
    headless_dir = tmp_path / "headless"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(headless_dir / "config"))
    fake_headless = Provider(GOOGLE)
    fake_headless.install(monkeypatch)
    async with owner_session(headless_dir, approval=None) as (session, script, _, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE}))
        await session.prompt("Connect my Gmail", input_surface="desktop")
        assert script.details()["state"] == "denied", script.details()
        assert not fake_headless.browser_urls

    # 3) ApprovalUnavailableError from gate fails closed without opening a browser.
    unavail_dir = tmp_path / "unavail"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(unavail_dir / "config"))
    fake_unavail = Provider(GOOGLE)
    fake_unavail.install(monkeypatch)

    async def unavailable_gate(tool_name: str, _description: str) -> bool:
        if tool_name == GOOGLE_WORKSPACE_CONSENT_GATE:
            raise ApprovalUnavailableError(GOOGLE_WORKSPACE_CONSENT_GATE, "no interactive terminal")
        return True

    async with owner_session(unavail_dir, approval=unavailable_gate) as (
        session,
        script,
        _,
        _,
    ):
        script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE}))
        await session.prompt("Connect my Gmail", input_surface="desktop")
        assert script.details()["state"] == "denied", script.details()
        assert not fake_unavail.browser_urls

    # 4) Install-only, already-connected short-circuit, and Microsoft 365 do NOT prompt Google gate.
    scope_dir = tmp_path / "scope"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(scope_dir / "config"))
    recorded: list[str] = []

    async def record_and_approve(tool_name: str, _description: str) -> bool:
        recorded.append(tool_name)
        return True

    fake_ok = Provider(GOOGLE)
    fake_ok.install(monkeypatch)
    async with owner_session(scope_dir, approval=record_and_approve) as (
        session,
        script,
        _,
        _,
    ):
        # Install does not open OAuth or prompt Google consent gate.
        script.calls.append(("plugins", {"op": "install", "plugin": GOOGLE}))
        await session.prompt("Install Gmail", input_surface="tui")
        assert script.details()["state"] == "installed"
        assert GOOGLE_WORKSPACE_CONSENT_GATE not in recorded

        # First connect prompts Google consent gate once.
        script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE}))
        await session.prompt("Connect my Gmail", input_surface="tui")
        assert script.details()["state"] == "connected", script.details()
        assert recorded.count(GOOGLE_WORKSPACE_CONSENT_GATE) == 1

        # Second connect short-circuits on already-connected account -> no second consent prompt.
        script.calls.append(("plugins", {"op": "connect", "plugin": GOOGLE}))
        await session.prompt("Connect my Gmail", input_surface="tui")
        assert script.details()["state"] == "connected"
        assert recorded.count(GOOGLE_WORKSPACE_CONSENT_GATE) == 1

    # Microsoft 365 does not prompt Google consent gate.
    ms_dir = tmp_path / "ms"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(ms_dir / "config"))
    recorded_ms: list[str] = []

    async def record_ms(tool_name: str, _description: str) -> bool:
        recorded_ms.append(tool_name)
        return True

    fake_ms = Provider(MICROSOFT)
    fake_ms.install(monkeypatch)
    async with owner_session(ms_dir, approval=record_ms) as (session, script, _, _):
        script.calls.append(("plugins", {"op": "connect", "plugin": MICROSOFT}))
        await session.prompt("Connect my Outlook", input_surface="tui")
        assert script.details()["state"] == "connected", script.details()
        assert GOOGLE_WORKSPACE_CONSENT_GATE not in recorded_ms


# ---------------------------------------------------------------------------
# 4. User-facing `lop plugins accounts` & `lop plugins disconnect` CLI
# ---------------------------------------------------------------------------


def test_lop_plugins_cli_accounts_and_disconnect(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_cli_parser()
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        future = int(time.time() * 1000) + 3_600_000
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-cli-work",
                "email": "work@acme.com",
                "bundles": ["gmail_read_draft"],
                "scopes": ["openid", "email", "https://www.googleapis.com/auth/gmail.readonly"],
                "access": "synthetic-cli-access-1",
                "refresh": "synthetic-cli-refresh-1",
                "expires": future,
            },
            label="Work",
            config_root=tmp_path,
            auth_store=store,
        )
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-cli-personal",
                "email": "me@gmail.com",
                "bundles": ["gmail_read_draft"],
                "scopes": ["openid", "email", "https://www.googleapis.com/auth/gmail.readonly"],
                "access": "synthetic-cli-access-2",
                "refresh": "synthetic-cli-refresh-2",
                "expires": future,
            },
            label="Personal",
            config_root=tmp_path,
            auth_store=store,
        )
        upsert_plugin_account(
            MICROSOFT_365_AUTH_PROVIDER,
            {
                "account_id": f"{MICROSOFT_PERSONAL_TENANT_ID}:oid-cli-ms",
                "email": "me@outlook.com",
                "tenant_id": MICROSOFT_PERSONAL_TENANT_ID,
                "bundles": ["mail_read_draft"],
                "scopes": ["openid", "Mail.ReadWrite"],
                "access": "ms-cli-secret-access",
                "refresh": "ms-cli-secret-refresh",
                "expires": future,
            },
            label="Outlook",
            config_root=tmp_path,
            auth_store=store,
        )
        g_rows = store.list_credentials(GOOGLE_WORKSPACE_AUTH_PROVIDER)
        refs_by_id = {r.data["account_id"]: r.data[REF_FIELD] for r in g_rows}
    finally:
        store.close()

    # 1) `lop plugins accounts` lists all providers, token-free.
    args = parser.parse_args(["plugins", "accounts"])
    assert plugins_cli.main(args, config_root=tmp_path) == 0
    out = capsys.readouterr().out
    assert "work@acme.com" in out and "me@gmail.com" in out and "me@outlook.com" in out
    assert "cli-secret-access" not in out and "cli-secret-refresh" not in out

    # 2) `lop plugins accounts google-workspace --json` filters cleanly.
    args_json = parser.parse_args(["plugins", "accounts", "google-workspace", "--json"])
    assert plugins_cli.main(args_json, config_root=tmp_path) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert len(parsed) == 2
    assert {item["email"] for item in parsed} == {"work@acme.com", "me@gmail.com"}
    assert "synthetic-cli-" not in json.dumps(parsed)

    # 3) Ambiguous disconnect with 2 accounts and no selector refuses with exit code 2.
    args_ambig = parser.parse_args(["plugins", "disconnect", "google-workspace"])
    assert plugins_cli.main(args_ambig, config_root=tmp_path) == 2
    err = capsys.readouterr().err
    assert "multiple google-workspace accounts" in err.lower()
    assert len(list_accounts("google-workspace", config_root=tmp_path)) == 2

    # 4) Disconnect one account by --account deletes row AND SecretStore entry, promotes sibling.
    args_one = parser.parse_args(
        ["plugins", "disconnect", "google-workspace", "--account", "work@acme.com"]
    )
    assert plugins_cli.main(args_one, config_root=tmp_path) == 0
    out_one = capsys.readouterr().out
    assert "work@acme.com" in out_one
    assert GOOGLE_ACCOUNT_PERMISSIONS_URL in out_one
    assert provider_secret_value(refs_by_id["sub-cli-work"], base=tmp_path) is None
    assert provider_secret_value(refs_by_id["sub-cli-personal"], base=tmp_path) is not None
    remaining_google = list_accounts("google-workspace", config_root=tmp_path)
    assert len(remaining_google) == 1 and remaining_google[0].email == "me@gmail.com"
    assert remaining_google[0].is_default is True

    # 5) Disconnect sole remaining account without --account succeeds and deletes its secret.
    args_sole = parser.parse_args(["plugins", "disconnect", "google-workspace"])
    assert plugins_cli.main(args_sole, config_root=tmp_path) == 0
    out_sole = capsys.readouterr().out
    assert "me@gmail.com" in out_sole
    assert GOOGLE_ACCOUNT_PERMISSIONS_URL in out_sole
    assert list_accounts("google-workspace", config_root=tmp_path) == []
    assert provider_secret_value(refs_by_id["sub-cli-personal"], base=tmp_path) is None

    # Microsoft account untouched until explicitly disconnected with --all.
    assert len(list_accounts("microsoft-365", config_root=tmp_path)) == 1
    args_ms_all = parser.parse_args(["plugins", "disconnect", "microsoft-365", "--all"])
    assert plugins_cli.main(args_ms_all, config_root=tmp_path) == 0
    assert list_accounts("microsoft-365", config_root=tmp_path) == []


def test_lop_plugins_cli_real_subprocess_entrypoint(tmp_path: Path) -> None:
    """Real-path CLI check via `python -m local_operator.cli plugins accounts --json`."""
    repo_root = Path(__file__).resolve().parents[3]
    env = {
        "HOME": str(tmp_path),
        "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path / "cfg"),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(repo_root),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "local_operator.cli", "plugins", "accounts", "--json"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == []


# ---------------------------------------------------------------------------
# 5. GUIDE.md verification
# ---------------------------------------------------------------------------


def test_plugins_guide_documents_narrow_scopes_disclosure_and_deletion() -> None:
    guide_path = (
        Path(__file__).resolve().parents[3] / "local_operator" / "guides" / "plugins" / "GUIDE.md"
    )
    text = guide_path.read_text(encoding="utf-8")
    assert "gmail_read_draft" in text
    assert "gmail.readonly" in text and "gmail.compose" in text
    assert GOOGLE_WORKSPACE_PRIVACY_POLICY_URL in text
    assert GOOGLE_API_USER_DATA_POLICY_URL in text
    assert GOOGLE_ACCOUNT_PERMISSIONS_URL in text
    assert "lop plugins accounts" in text
    assert "lop plugins disconnect google-workspace" in text
    assert "## Manage and delete your data" in text
