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
    infer_bundles_from_scopes,
    render_google_launch_disclosure_html,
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
    assert default_text.startswith("Connect Google Workspace?")
    assert "Local Operator" in default_text
    assert "Radient Cloud" in default_text
    assert "email & basic profile" in default_text
    assert "read Gmail & save drafts" in default_text
    assert "technically allows sending" in default_text
    assert "Limited Use" in default_text
    assert "never sold" in default_text
    assert "encrypted" in default_text
    assert "revoke anytime" in default_text
    assert GOOGLE_WORKSPACE_PRIVACY_POLICY_URL in default_text
    # No internal snake_case jargon or raw scope URIs in the compact in-app card (D3).
    assert "gmail_read_draft" not in default_text
    assert "https://www.googleapis.com/auth/" not in default_text
    assert "send & organize" not in default_text

    # Optional bundles are accurately described when requested, including base identity (D7).
    wide_scopes = describe_google_consent_scopes(["gmail_read_draft", "calendar", "drive"])
    uris = {item["scope"] for item in wide_scopes}
    assert "openid email profile" in uris
    assert "https://www.googleapis.com/auth/calendar.events" in uris
    assert "https://www.googleapis.com/auth/drive.readonly" in uris

    wide_text = build_google_consent_disclosure(["gmail_read_draft", "calendar", "drive"])
    assert "Calendar" in wide_text and "Drive" in wide_text
    assert "gmail_read_draft" not in wide_text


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
            assert "X-Content-Type-Options: nosniff" in headers_text
            assert "Referrer-Policy: no-referrer" in headers_text
            assert (
                "Content-Security-Policy: "
                "default-src 'none'; style-src 'unsafe-inline'; "
                "form-action 'self' https://accounts.google.com" in headers_text
            )
            assert "*" not in next(
                line
                for line in headers_text.splitlines()
                if line.lower().startswith("content-security-policy:")
            )
            assert "Location:" not in headers_text

            body = body_bytes.decode("utf-8")
            assert "Local Operator" in body and "Radient Cloud" in body
            assert "Bundles:" not in body and "gmail_read_draft" not in body
            assert "Gmail: read &amp; drafts" in body
            assert "Google email address and basic profile" in body
            assert "openid &middot; email &middot; profile" in body
            assert "https://www.googleapis.com/auth/<wbr>gmail.readonly" in body
            assert "https://www.googleapis.com/auth/<wbr>gmail.compose" in body
            assert "word-break: break-all" not in body
            assert GOOGLE_WORKSPACE_PRIVACY_POLICY_URL in body
            assert GOOGLE_API_USER_DATA_POLICY_URL in body
            assert GOOGLE_API_LIMITED_USE_URL in body
            assert GOOGLE_ACCOUNT_PERMISSIONS_URL in body
            assert "lop plugins disconnect google-workspace" in body
            assert "Continue to Google sign-in" in body
            # No redundant bottom link bar (D9) and no whitespace inside anchors (D5).
            assert 'class="links"' not in body
            assert not re.search(r"<a\b[^>]*>\s|\s</a>", body)
            assert "permissions ." not in body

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

            # 3b) Duplicate Content-Length or Transfer-Encoding fails closed with 403 (m2).
            valid_body = f"csrf_token={csrf}".encode("utf-8")
            for bad_raw_headers in (
                (
                    "POST /launch/confirm HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{flow.bound_port}\r\n"
                    f"Content-Length: {len(valid_body)}\r\n"
                    f"Content-Length: {len(valid_body)}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("latin-1")
                + valid_body,
                (
                    "POST /launch/confirm HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{flow.bound_port}\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    f"Content-Length: {len(valid_body)}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("latin-1")
                + valid_body,
            ):
                reader, writer = await asyncio.open_connection("127.0.0.1", flow.bound_port)
                try:
                    writer.write(bad_raw_headers)
                    await writer.drain()
                    smuggle_resp = await reader.read()
                finally:
                    writer.close()
                    await writer.wait_closed()
                assert smuggle_resp.startswith(b"HTTP/1.1 403 Forbidden\r\n")
                assert b"Location:" not in smuggle_resp

            # 4) POST /launch/confirm with valid CSRF -> 303 See Other to Google with narrow scopes.
            ok_confirm = await loopback_post_form(f"{base}/launch/confirm", {"csrf_token": csrf})
            assert ok_confirm.startswith(b"HTTP/1.1 303 See Other\r\n")
            assert b"Referrer-Policy: no-referrer\r\n" in ok_confirm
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

            # 6) POST /cancel with valid CSRF -> 200 OK, no duplicate close copy (D10).
            ok_cancel = await loopback_post_form(f"{base}/cancel", {"csrf_token": csrf})
            assert ok_cancel.startswith(b"HTTP/1.1 200 OK\r\n")
            assert b"Sign-in cancelled" in ok_cancel
            assert b"You may close this window." not in ok_cancel
            assert flow._cancelled.done()

            # 7) Post-settlement POST /launch/confirm is invalidated and returns 403 (m1).
            replay_confirm = await loopback_post_form(
                f"{base}/launch/confirm", {"csrf_token": csrf}
            )
            assert replay_confirm.startswith(b"HTTP/1.1 403 Forbidden\r\n")
            assert b"Location:" not in replay_confirm
            post_cancel_launch = await loopback_get(f"{base}/launch")
            assert post_cancel_launch.startswith(b"HTTP/1.1 404 Not Found\r\n")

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
        assert "read Gmail & save drafts" in consent_card
        assert "email & basic profile" in consent_card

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
    assert "calendar_readonly" in text
    assert "gmail.readonly" in text and "gmail.compose" in text
    assert GOOGLE_WORKSPACE_PRIVACY_POLICY_URL in text
    assert GOOGLE_API_USER_DATA_POLICY_URL in text
    assert GOOGLE_ACCOUNT_PERMISSIONS_URL in text
    assert "lop plugins accounts" in text
    assert "lop plugins disconnect google-workspace" in text
    assert "## Manage and delete your data" in text


# ---------------------------------------------------------------------------
# 6. Wave 1 Remediation Regression Tests (M1-M5, m1-m3, D1-D2)
# ---------------------------------------------------------------------------


def test_auth_store_typeless_plugin_oauth_upsert_and_null_identity_row_preservation(
    tmp_path: Path,
) -> None:
    """M1 + M2: typeless plugin OAuth stays type=oauth; unreplaced NULL identity_key row intact."""
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        future = int(time.time() * 1000) + 3_600_000
        # M1: omit "type" on an OAuth payload with access + refresh.
        stored = store.upsert_credential(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-notype-1",
                "email": "notype@acme.com",
                "bundles": ["gmail_read_draft"],
                "access": "synthetic-notype-access",
                "refresh": "synthetic-notype-refresh",
                "expires": future,
            },
        )
        assert stored.credential_type == "oauth"
        assert stored.data["type"] == "oauth"
        assert REF_FIELD in stored.data
        assert "access" not in stored.data and "refresh" not in stored.data
        listed = list_accounts(GOOGLE_WORKSPACE_AUTH_PROVIDER, auth_store=store)
        assert [acct.account_id for acct in listed] == ["sub-notype-1"]

        # M2: seed a legacy sealed row with identity_key IS NULL and matching account_id.
        legacy_sealed = seal_plugin_tokens(
            {
                "type": "oauth",
                "account_id": "sub-legacy-null",
                "email": "legacy-null@acme.com",
                "access": "synthetic-legacy-null-access",
                "refresh": "synthetic-legacy-null-refresh",
                "expires": future,
            },
            tmp_path,
        )
        legacy_ref = legacy_sealed[REF_FIELD]
        now_ms = int(time.time() * 1000)
        with sqlite3.connect(tmp_path / "auth.db") as conn:
            conn.execute(
                "INSERT INTO auth_credentials "
                "(provider, credential_type, identity_key, data, created_at, updated_at) "
                "VALUES (?, 'oauth', NULL, ?, ?, ?)",
                (
                    GOOGLE_WORKSPACE_AUTH_PROVIDER,
                    json.dumps(legacy_sealed),
                    now_ms,
                    now_ms,
                ),
            )
            conn.commit()

        # Upserting with the same account_id inserts a new keyed row without replacing NULL row;
        # the unreplaced NULL row's SecretStore entry MUST remain intact.
        new_row = store.upsert_credential(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "type": "oauth",
                "account_id": "sub-legacy-null",
                "email": "legacy-null@acme.com",
                "access": "synthetic-new-keyed-access",
                "refresh": "synthetic-new-keyed-refresh",
                "expires": future,
            },
        )
        assert new_row.identity_key == "sub-legacy-null"
        assert provider_secret_value(legacy_ref, base=tmp_path) is not None
        assert provider_secret_value(new_row.data[REF_FIELD], base=tmp_path) is not None

        # A subsequent upsert replacing the keyed row deletes only the replaced keyed row's ref,
        # still leaving the unreplaced NULL row's secret alive.
        replaced_ref = new_row.data[REF_FIELD]
        updated_row = store.upsert_credential(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "type": "oauth",
                "account_id": "sub-legacy-null",
                "email": "legacy-null@acme.com",
                "access": "synthetic-new-keyed-access-2",
                "refresh": "synthetic-new-keyed-refresh-2",
                "expires": future,
            },
        )
        assert updated_row.id == new_row.id
        assert provider_secret_value(replaced_ref, base=tmp_path) is None
        assert provider_secret_value(updated_row.data[REF_FIELD], base=tmp_path) is not None
        assert provider_secret_value(legacy_ref, base=tmp_path) is not None
    finally:
        store.close()


def test_auth_store_refresh_deferred_unseals_plugin_oauth_credentials(tmp_path: Path) -> None:
    """M3: refresh_deferred unseals plugin OAuth rows before verifying the live send marker."""
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        past_ms = int(time.time() * 1000) - 60_000
        refresh_token = "synthetic-sealed-refresh-token-m3"
        row = store.upsert_credential(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "type": "oauth",
                "account_id": "sub-m3",
                "email": "m3@acme.com",
                "access": "synthetic-expired-access-m3",
                "refresh": refresh_token,
                "expires": past_ms,
            },
        )
        assert store.refresh_deferred(row.id) is False

        # Arm a live send-unconfirmed marker matching the sealed refresh token.
        assert store._arm_send_marker(row.id, refresh_token) is not None
        assert store.send_unconfirmed(row.id) is True
        assert store.refresh_deferred(row.id) is True

        # A live bearer (unexpired access token) is NOT deferred even with a live marker.
        now_ms = int(time.time() * 1000)

        def _make_bearer_live(data: dict[str, Any]) -> bool:
            data["expires"] = now_ms + 3_600_000
            return True

        store.update_credential_payload(row.id, _make_bearer_live, moves_write_stamp=False)
        assert store.refresh_deferred(row.id) is False
    finally:
        store.close()


@pytest.mark.asyncio
async def test_google_flow_direct_run_opens_launch_csp_origin_and_post_callback_invalidation() -> (
    None
):
    """M4 + D1 + m1: direct run() opens /launch, CSP pins origin, finish invalidates confirm."""
    stub_origin = "http://127.0.0.1:41999"
    client = GoogleOAuthClient(
        mode="byo",
        client_id="stub-client-id",
        client_secret="stub-client-secret",
        authorize_url=f"{stub_origin}/o/oauth2/v2/auth",
        token_url=f"{stub_origin}/token",
    )
    bundles, scopes = expand_scopes("google-workspace", None)
    opened_urls: list[str] = []
    callback_threads: list[threading.Thread] = []
    observed: dict[str, Any] = {}

    class _StubGoogleFlow(GoogleWorkspaceOAuthFlow):
        async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
            # m1: while exchange_token runs (server still listening before finally),
            # /launch/confirm must already return 403 because _finish cleared launch state.
            csrf = observed["csrf"]
            base = f"http://127.0.0.1:{self.bound_port}"
            replay = await loopback_post_form(f"{base}/launch/confirm", {"csrf_token": csrf})
            observed["post_finish_replay"] = replay
            return {"code": code, "state": state, "redirect_uri": redirect_uri}

    def _browser(url: str) -> None:
        opened_urls.append(url)
        parsed = urlsplit(url)
        assert parsed.path == "/launch" and not parsed.query

        def _drive() -> None:
            with httpx.Client(follow_redirects=False) as sync_http:
                launch = sync_http.get(url, timeout=5.0)
                observed["csp"] = launch.headers.get("content-security-policy", "")
                match = re.search(
                    r'action="/launch/confirm"[^>]*>.*?name="csrf_token"\s+value="([^"]+)"',
                    launch.text,
                    re.DOTALL,
                )
                assert match is not None
                csrf = html.unescape(match.group(1))
                observed["csrf"] = csrf
                confirm = sync_http.post(
                    url.removesuffix("/launch") + "/launch/confirm",
                    data={"csrf_token": csrf},
                    timeout=5.0,
                )
                assert confirm.status_code == 303
                loc = confirm.headers["location"]
                qs = parse_qs(urlsplit(loc).query)
                sync_http.get(
                    f"{qs['redirect_uri'][0]}?code=direct-flow-code&state={qs['state'][0]}",
                    timeout=5.0,
                )

        t = threading.Thread(target=_drive, daemon=True)
        callback_threads.append(t)
        t.start()

    try:
        async with httpx.AsyncClient() as http:
            flow = _StubGoogleFlow(
                client,
                http,
                bundles=bundles,
                scopes=scopes,
                open_browser=_browser,
            )
            result = await flow.run()
    finally:
        for t in callback_threads:
            t.join(timeout=5.0)

    assert len(opened_urls) == 1
    assert urlsplit(opened_urls[0]).path == "/launch"
    assert "accounts.google.com" not in opened_urls[0]
    assert result["code"] == "direct-flow-code"
    # D1: CSP form-action includes the exact configured authorize origin, never '*'.
    assert f"form-action 'self' {stub_origin}" in observed["csp"]
    assert "*" not in observed["csp"]
    # m1: post-callback POST /launch/confirm rejected with 403 and no redirect.
    assert observed["post_finish_replay"].startswith(b"HTTP/1.1 403 Forbidden\r\n")
    assert b"Location:" not in observed["post_finish_replay"]


def test_lop_plugins_cli_rejects_blank_account_and_handles_storage_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """M5 + m3: blank/whitespace --account exits 2; storage/secret errors exit 1 cleanly."""
    from local_operator.secrets.errors import SecretCorrupt

    parser = build_cli_parser()
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        future = int(time.time() * 1000) + 3_600_000
        for idx, (acct_id, email) in enumerate(
            [("sub-ws-1", "first@acme.com"), ("sub-ws-2", "second@acme.com")]
        ):
            upsert_plugin_account(
                GOOGLE_WORKSPACE_AUTH_PROVIDER,
                {
                    "account_id": acct_id,
                    "email": email,
                    "bundles": ["gmail_read_draft"],
                    "scopes": ["openid", "email", "https://www.googleapis.com/auth/gmail.readonly"],
                    "access": f"synthetic-ws-access-{idx}",
                    "refresh": f"synthetic-ws-refresh-{idx}",
                    "expires": future,
                },
                label=f"Acct{idx}",
                config_root=tmp_path,
                auth_store=store,
            )
        refs = [r.data[REF_FIELD] for r in store.list_credentials(GOOGLE_WORKSPACE_AUTH_PROVIDER)]
    finally:
        store.close()

    # M5: empty and whitespace-only --account MUST return 2 and delete nothing.
    for blank in ("", "   ", "\t\n"):
        args_blank = parser.parse_args(
            ["plugins", "disconnect", "google-workspace", "--account", blank]
        )
        assert plugins_cli.main(args_blank, config_root=tmp_path) == 2
        err = capsys.readouterr().err
        assert "--account" in err
        assert len(list_accounts("google-workspace", config_root=tmp_path)) == 2
        for ref in refs:
            assert provider_secret_value(ref, base=tmp_path) is not None

    # m3: damaged SQLite auth.db produces a clean error (exit 1), never a raw traceback.
    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    (broken_dir / "auth.db").write_bytes(b"not a valid sqlite database header")
    assert plugins_cli.main(parser.parse_args(["plugins", "accounts"]), config_root=broken_dir) == 1
    assert "Error:" in capsys.readouterr().err
    assert (
        plugins_cli.main(
            parser.parse_args(["plugins", "disconnect", "google-workspace", "--all"]),
            config_root=broken_dir,
        )
        == 1
    )
    assert "Error:" in capsys.readouterr().err

    # m3: SecretStoreError during disconnect exits 1 cleanly.
    from local_operator.plugins import accounts as plugins_accounts

    def _boom(*_args: Any, **_kwargs: Any) -> bool:
        raise SecretCorrupt("corrupted local secret store")

    monkeypatch.setattr(plugins_accounts, "disconnect_account", _boom)
    assert (
        plugins_cli.main(
            parser.parse_args(["plugins", "disconnect", "google-workspace", "--all"]),
            config_root=tmp_path,
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "Error:" in err and "corrupted local secret store" in err


@pytest.mark.asyncio
async def test_tui_google_consent_card_fits_80x24_and_reviews_when_clipped_at_60x20() -> None:
    """D2 + D3: 80x24 fits untruncated with clean title; 60x20 requires ApprovalDetailScreen."""
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.approval import ApprovalPrompt
    from local_operator.tui.widgets.community_post_view import ApprovalDetailScreen
    from tests.unit.tui.test_app_pilot import _factory
    from tests.unit.tui.test_approvals_ux import GatedSession, _boot, _wait_prompt
    from tests.unit.tui.test_community_post_card import _settle

    disclosure = build_google_consent_disclosure(None)

    # 1) At 80x24, default disclosure fits completely untruncated with clean sentence-case title.
    session_80 = GatedSession()
    app_80 = OperatorApp(lambda: _factory(session_80))
    async with app_80.run_test(size=(80, 24)) as pilot:
        await _boot(pilot, app_80)
        pending = asyncio.create_task(
            app_80.request_tool_approval(GOOGLE_WORKSPACE_CONSENT_GATE, disclosure)
        )
        await _wait_prompt(pilot, app_80)
        card = app_80.query(ApprovalPrompt).first()
        rendered = "\n".join(card.render_lines_for_test())
        assert "Allow google workspace data access?" not in rendered
        assert "Connect Google Workspace?" in rendered
        assert "email & basic profile" in rendered
        assert "Limited Use" in rendered
        assert "revoke anytime" in rendered
        assert GOOGLE_WORKSPACE_PRIVACY_POLICY_URL in rendered
        assert not getattr(card, "_post_cut", False)
        assert not card._detail_unread()
        assert "y. Allow" in rendered
        await pilot.press("y")
        await _settle(pilot)
        assert await asyncio.wait_for(pending, 3) is True

    # 2) At 60x20, clipped disclosure routes y and ctrl+e through ApprovalDetailScreen before Allow.
    for trigger in ("y", "ctrl+e"):
        session_60 = GatedSession()
        app_60 = OperatorApp(lambda: _factory(session_60))
        async with app_60.run_test(size=(60, 20)) as pilot:
            await _boot(pilot, app_60)
            pending = asyncio.create_task(
                app_60.request_tool_approval(GOOGLE_WORKSPACE_CONSENT_GATE, disclosure)
            )
            await _wait_prompt(pilot, app_60)
            card = app_60.query(ApprovalPrompt).first()
            rendered = "\n".join(card.render_lines_for_test())
            assert getattr(card, "_post_cut", False) is True
            assert card._detail_unread() is True
            assert "Show more" in rendered
            await pilot.press(trigger)
            await _settle(pilot)
            assert not pending.done()
            assert isinstance(app_60.screen, ApprovalDetailScreen)
            visible_lines = [strip.text for strip in app_60.screen._compositor.render_strips()]
            visible = "\n".join(visible_lines)
            unwrapped = "".join(line.strip() for line in visible_lines)
            assert GOOGLE_WORKSPACE_PRIVACY_POLICY_URL in unwrapped
            assert "Limited Use" in visible
            await pilot.press("escape")
            await _settle(pilot)
            assert not isinstance(app_60.screen, ApprovalDetailScreen)
            assert card._detail_unread() is False
            await pilot.press("y")
            await _settle(pilot)
            assert await asyncio.wait_for(pending, 3) is True


# ---------------------------------------------------------------------------
# 7. Least-privilege calendar_readonly Google Workspace bundle
# ---------------------------------------------------------------------------


def test_calendar_readonly_bundle_expansion_inference_and_disclosures() -> None:
    assert GOOGLE_DEFAULT_BUNDLES == ("gmail_read_draft",)

    bundles, scopes = expand_scopes("google-workspace", ["gmail_read_draft", "calendar_readonly"])
    assert bundles == ["gmail_read_draft", "calendar_readonly"]
    assert set(scopes) == {
        *GOOGLE_BASE_SCOPES,
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.compose",
        "https://www.googleapis.com/auth/calendar.readonly",
    }
    assert "https://www.googleapis.com/auth/calendar.events" not in scopes
    assert "https://www.googleapis.com/auth/calendar" not in scopes
    assert "https://www.googleapis.com/auth/gmail.send" not in scopes

    # infer_bundles_from_scopes: read-only only vs read+write / full calendar without duplication.
    assert infer_bundles_from_scopes(
        "google-workspace",
        ["openid", "email", "https://www.googleapis.com/auth/calendar.readonly"],
    ) == ["calendar_readonly"]
    assert infer_bundles_from_scopes(
        "google-workspace",
        [
            "openid",
            "email",
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/gmail.compose",
            "https://www.googleapis.com/auth/calendar.readonly",
        ],
    ) == ["gmail_read_draft", "calendar_readonly"]
    assert infer_bundles_from_scopes(
        "google-workspace",
        [
            "https://www.googleapis.com/auth/calendar.readonly",
            "https://www.googleapis.com/auth/calendar.events",
        ],
    ) == ["calendar"]
    assert infer_bundles_from_scopes(
        "google-workspace",
        ["https://www.googleapis.com/auth/calendar"],
    ) == ["calendar"]
    assert infer_bundles_from_scopes(
        "google-workspace",
        [
            "https://www.googleapis.com/auth/calendar.readonly",
            "https://www.googleapis.com/auth/calendar",
        ],
    ) == ["calendar"]

    # In-app consent disclosure recognizes calendar_readonly cleanly without snake_case jargon.
    disclosure = build_google_consent_disclosure(["gmail_read_draft", "calendar_readonly"])
    assert "read Gmail & save drafts" in disclosure
    assert "read Google Calendar events" in disclosure
    assert "read & manage Calendar" not in disclosure
    assert "calendar_readonly" not in disclosure
    assert "calendar readonly" not in disclosure

    # Combining calendar_readonly + calendar collapses cleanly to full Calendar wording.
    combined_disclosure = build_google_consent_disclosure(
        ["gmail_read_draft", "calendar_readonly", "calendar"]
    )
    assert "read & manage Calendar" in combined_disclosure
    assert "read Google Calendar events" not in combined_disclosure
    assert "calendar_readonly" not in combined_disclosure

    # /launch HTML disclosure renders read-only scope only and clean service badge.
    page = render_google_launch_disclosure_html(
        ["gmail_read_draft", "calendar_readonly"],
        csrf_token="tok-cal-ro",
    ).decode("utf-8")
    assert "Gmail &amp; Calendar" in page
    assert "Read Google Calendar events" in page
    assert "https://www.googleapis.com/auth/<wbr>calendar.readonly" in page
    assert "calendar.events" not in page
    assert "Manage Google Calendar events" not in page
    assert "calendar_readonly" not in page
    assert "calendar readonly" not in page
    assert 'value="tok-cal-ro"' in page


@pytest.mark.asyncio
async def test_plugins_tool_and_onboarding_calendar_readonly_validation(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from local_operator.plugins import onboarding
    from local_operator.tools.plugins_tool import PluginsParams

    parsed = PluginsParams.model_validate(
        {
            "op": "connect",
            "plugin": "google-workspace",
            "optional_bundles": ["calendar_readonly"],
        }
    )
    assert parsed.optional_bundles == ["calendar_readonly"]

    with pytest.raises(ValidationError):
        PluginsParams.model_validate(
            {
                "op": "connect",
                "plugin": "google-workspace",
                "optional_bundles": ["calendar_write"],
            }
        )

    listed = {
        row["plugin"]: row
        for row in onboarding.list_native_plugins(tmp_path, lambda _p, _e: "available")
    }
    gw_opts = listed["google-workspace"]["optional_bundles"]
    assert "calendar_readonly" in gw_opts
    assert gw_opts.index("calendar_readonly") < gw_opts.index("calendar")
    assert "calendar_readonly" not in listed["microsoft-365"]["optional_bundles"]

    # Microsoft 365 rejects Google-only calendar_readonly bundle.
    ms_invalid = await onboarding.setup_native_plugin(
        "microsoft-365",
        operation="connect",
        config_root=tmp_path,
        inspect_mcp=lambda _p, _e: "available",
        optional_bundles=["calendar_readonly"],
    )
    assert ms_invalid["state"] == "invalid_request"

    # Full Google Calendar grant satisfies calendar_readonly without false missing_bundles.
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        future = int(time.time() * 1000) + 3_600_000
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-full-cal",
                "email": "fullcal@acme.com",
                "bundles": ["gmail_read_draft", "calendar"],
                "scopes": [
                    "openid",
                    "email",
                    "https://www.googleapis.com/auth/gmail.readonly",
                    "https://www.googleapis.com/auth/gmail.compose",
                    "https://www.googleapis.com/auth/calendar.readonly",
                    "https://www.googleapis.com/auth/calendar.events",
                ],
                "access": "synthetic-fullcal-access",
                "refresh": "synthetic-fullcal-refresh",
                "expires": future,
            },
            config_root=tmp_path,
            auth_store=store,
        )
    finally:
        store.close()

    satisfied = await onboarding.setup_native_plugin(
        "google-workspace",
        operation="connect",
        config_root=tmp_path,
        inspect_mcp=lambda _p, _e: "mounted",
        optional_bundles=["calendar_readonly"],
    )
    assert satisfied["state"] == "connected"
    assert satisfied["missing_bundles"] == []

    # Conversely, a read-only Calendar grant still reports full calendar as missing.
    ro_root = tmp_path / "ro-only"
    ro_root.mkdir()
    ro_store = AuthStore(ro_root / "auth.db", config_dir=ro_root)
    try:
        upsert_plugin_account(
            GOOGLE_WORKSPACE_AUTH_PROVIDER,
            {
                "account_id": "sub-ro-cal",
                "email": "rocal@acme.com",
                "bundles": ["gmail_read_draft", "calendar_readonly"],
                "scopes": [
                    "openid",
                    "email",
                    "https://www.googleapis.com/auth/gmail.readonly",
                    "https://www.googleapis.com/auth/gmail.compose",
                    "https://www.googleapis.com/auth/calendar.readonly",
                ],
                "access": "synthetic-rocal-access",
                "refresh": "synthetic-rocal-refresh",
                "expires": int(time.time() * 1000) + 3_600_000,
            },
            config_root=ro_root,
            auth_store=ro_store,
        )
    finally:
        ro_store.close()

    missing_write = await onboarding.setup_native_plugin(
        "google-workspace",
        operation="connect",
        config_root=ro_root,
        inspect_mcp=lambda _p, _e: "mounted",
        optional_bundles=["calendar"],
    )
    assert missing_write["state"] == "connected"
    assert missing_write["missing_bundles"] == ["calendar"]


@pytest.mark.asyncio
async def test_agent_session_connect_google_calendar_readonly_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.classification.plugin_setup import requested_plugin_setup
    from local_operator.plugins import oauth as plugins_oauth
    from local_operator.tools import plugins_tool

    assert requested_plugin_setup("Connect my Gmail with calendar_readonly")[
        "google-workspace"
    ].bundles == frozenset({"calendar_readonly"})
    assert requested_plugin_setup("Connect my Gmail with read-only calendar")[
        "google-workspace"
    ].bundles == frozenset({"calendar_readonly"})
    assert requested_plugin_setup("Connect my Outlook with read-only calendar") == {}

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv(plugins_oauth.OAUTH_BROKER_URL_ENV, _BROKER)
    monkeypatch.delenv(GOOGLE_OAUTH_CLIENT_ID_ENV, raising=False)
    monkeypatch.delenv(GOOGLE_OAUTH_CLIENT_SECRET_ENV, raising=False)
    monkeypatch.setattr(plugins_tool, "_browser_on_this_host", lambda: True)
    clear_oauth_caches()

    seen_gates: list[tuple[str, str]] = []

    async def approve_and_record(tool_name: str, description: str) -> bool:
        seen_gates.append((tool_name, description))
        return True

    fake = Provider(GOOGLE)
    fake.install(monkeypatch)
    async with owner_session(tmp_path, approval=approve_and_record) as (
        session,
        script,
        _manager,
        _hooks,
    ):
        # Negative control: owner asked for read-only calendar; widening to write bundle is refused.
        script.calls.append(
            (
                "plugins",
                {"op": "connect", "plugin": GOOGLE, "optional_bundles": ["calendar"]},
            )
        )
        await session.prompt("Connect my Gmail with read-only calendar", input_surface="tui")
        assert script.details()["state"] == "not_authorized"
        assert not fake.browser_urls

        # Real path: calendar_readonly requests gmail_read_draft + calendar.readonly only.
        script.calls.append(
            (
                "plugins",
                {"op": "connect", "plugin": GOOGLE, "optional_bundles": ["calendar_readonly"]},
            )
        )
        await session.prompt("Connect my Gmail with read-only calendar", input_surface="tui")
        details = script.details()
        assert details["state"] == "connected", script.result().text
        assert details["missing_bundles"] == []
        consent_card = next(
            desc for name, desc in seen_gates if name == GOOGLE_WORKSPACE_CONSENT_GATE
        )
        assert "read Google Calendar events" in consent_card
        assert "read & manage Calendar" not in consent_card
        requested_scopes = set(fake.params["scope"].split())
        assert requested_scopes == {
            *GOOGLE_BASE_SCOPES,
            "https://www.googleapis.com/auth/gmail.readonly",
            "https://www.googleapis.com/auth/gmail.compose",
            "https://www.googleapis.com/auth/calendar.readonly",
        }
        assert "https://www.googleapis.com/auth/calendar.events" not in requested_scopes
        accounts = list_accounts(GOOGLE, config_root=tmp_path / "config")
        assert len(accounts) == 1
        assert accounts[0].bundles == ["gmail_read_draft", "calendar_readonly"]
