"""Regression tests for Slice S4a: Radient org-enforced MFA hooks & guidance."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from local_operator.clients._http import APIError
from local_operator.providers.auth_cli import (
    format_logins,
    org_mfa_cli_guidance,
    run_login,
)
from local_operator.providers.auth_store import (
    GRANT_DEAD_AT_KEY,
    GRANT_DEAD_ORG_NAME_KEY,
    GRANT_DEAD_REASON_KEY,
    AuthStore,
    CredentialInvalidError,
)
from local_operator.providers.clients import ProviderError, raise_for_status
from local_operator.providers.failover import (
    _dead_grant_error,
    dead_grant_context,
    org_mfa_guidance,
    sign_in_required_text,
)
from local_operator.providers.oauth import radient
from local_operator.providers.oauth.callback_server import (
    ORG_NAME_MAX_CHARS,
    REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
    REAUTH_REASON_MFA_REAUTH_REQUIRED,
    REAUTH_REASON_SESSION_POLICY,
    CallbackFlowOptions,
    InvalidGrantError,
    LoginCallbacks,
    LoginDeniedError,
    LoginError,
    OAuthCallbackFlow,
    ReauthRequiredError,
    is_reauth_policy_response,
    parse_reauth_subtype,
    raise_for_refresh_failure,
    sanitize_org_name,
)
from local_operator.providers.registry import get_provider_definition
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.providers.usage_cache import report_from_dict, report_to_dict
from local_operator.remote_compute import client as rc_client
from local_operator.remote_compute import errors as rc_errors
from local_operator.server.routes import auth as auth_route
from local_operator.server.routes import (
    desktop_radient,
    desktop_remote_compute,
    desktop_team_bridge,
)
from local_operator.server.utils import desktop_auth, desktop_guard
from local_operator.team_bridge import cli as bridge_cli
from local_operator.team_bridge import client as bridge_client
from local_operator.team_bridge import integrations as bridge_integrations
from local_operator.tui.provider_state import mfa_reauth_banner, org_mfa_tui_guidance
from local_operator.tui.widgets.usage_panel import (
    _account_status_note,
    _fit_status_note,
)
from local_operator.tunnels.errors import LoginRequired
from local_operator.vault_agent import cli as vault_cli
from local_operator.vault_agent import resolve as vault_resolve

# ---------------------------------------------------------------------------
# 1. Refresh error subtype classification, org_name sanitization & AuthStore
# ---------------------------------------------------------------------------


def test_parse_reauth_subtype_separates_rapt_and_radient_org_mfa() -> None:
    rapt_body = json.dumps({"error": "invalid_grant", "error_subtype": "invalid_rapt"})
    assert parse_reauth_subtype(rapt_body) == (REAUTH_REASON_SESSION_POLICY, None)
    assert is_reauth_policy_response(rapt_body) is True

    enroll_body = json.dumps(
        {
            "error": "invalid_grant",
            "error_subtype": "mfa_enrollment_required",
            "org_name": "Acme Corp",
        }
    )
    assert parse_reauth_subtype(enroll_body) == (
        REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
        "Acme Corp",
    )
    # RAPT-only compatibility wrapper must not claim session_policy for org MFA.
    assert is_reauth_policy_response(enroll_body) is False

    reauth_body = json.dumps(
        {
            "error": "invalid_grant",
            "error_subtype": "mfa_reauth_required",
            "details": {"org_name": "Beta LLC"},
        }
    )
    assert parse_reauth_subtype(reauth_body) == (
        REAUTH_REASON_MFA_REAUTH_REQUIRED,
        "Beta LLC",
    )

    generic_body = json.dumps(
        {"error": "invalid_grant", "error_subtype": "mfa_enrollment_required"}
    )
    assert parse_reauth_subtype(generic_body) == (REAUTH_REASON_MFA_ENROLLMENT_REQUIRED, None)

    plain_invalid_grant = json.dumps({"error": "invalid_grant"})
    assert parse_reauth_subtype(plain_invalid_grant) is None

    non_grant = json.dumps({"error": "server_error", "error_subtype": "mfa_enrollment_required"})
    assert parse_reauth_subtype(non_grant) is None


def test_sanitize_org_name_strips_ansi_controls_bidi_and_caps_80() -> None:
    # 7-bit CSI, BiDi override/isolate, C0 controls, C1 control (\x85), newlines/tabs.
    dirty = "\x1b[31mAcme\x1b[0m\u202e \x00\x07\x85 Corp\n\tInc\u2066"
    assert sanitize_org_name(dirty) == "Acme Corp Inc"
    # 8-bit CSI (\x9b31m) sequence is also stripped completely.
    assert sanitize_org_name("\x9b31mAcme\x9b0m Corp") == "Acme Corp"
    long_name = "A" * 120
    cleaned = sanitize_org_name(long_name)
    assert cleaned is not None and len(cleaned) == ORG_NAME_MAX_CHARS
    assert sanitize_org_name("\x1b[31m\u202e\x00   \n") is None
    assert sanitize_org_name(None) is None


def test_raise_for_refresh_failure_guards_transient_and_carries_instance_attrs() -> None:
    body = json.dumps(
        {
            "error": "invalid_grant",
            "error_subtype": "mfa_enrollment_required",
            "org_name": "\x1b[31mAcme Corp\x1b[0m",
        }
    )
    with pytest.raises(ReauthRequiredError) as exc_info:
        raise_for_refresh_failure("Radient", 400, body)
    assert exc_info.value.reason == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED
    assert exc_info.value.org_name == "Acme Corp"

    # Transient 5xx and 429 must never raise ReauthRequiredError / InvalidGrantError.
    for status in (429, 500, 503):
        with pytest.raises(LoginError) as transient:
            raise_for_refresh_failure("Radient", status, body)
        assert not isinstance(transient.value, InvalidGrantError)


@pytest.mark.asyncio
async def test_auth_store_persists_and_clears_grant_dead_org_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "old-at",
                "refresh": "old-rt",
                "expires": int(time.time() * 1000) - 60_000,
                "email": "user@acme.test",
            },
        )

        async def _refresh_mfa_required(_creds: dict[str, Any]) -> dict[str, Any]:
            raise ReauthRequiredError(
                "Radient refresh failed: org MFA required",
                reason=REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
                org_name="\x1b[31mAcme\u202e Corp\x1b[0m",
            )

        monkeypatch.setattr(store, "_refresh_fn", lambda _p: _refresh_mfa_required)
        with pytest.raises(CredentialInvalidError):
            await store._ensure_oauth_fresh(row)

        assert store.grant_is_dead(row.id) is True
        assert store.grant_dead_reason(row.id) == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED
        assert store.grant_dead_org_name(row.id) == "Acme Corp"
        stored = store.get_credential(row.id)
        assert stored is not None
        assert stored.data[GRANT_DEAD_REASON_KEY] == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED
        assert stored.data[GRANT_DEAD_ORG_NAME_KEY] == "Acme Corp"

        # list_oauth_accesses carries dead reason + org_name on access.raw.
        accesses = await store.list_oauth_accesses("radient")
        assert len(accesses) == 1
        assert accesses[0].credential_invalid is True
        raw0 = accesses[0].raw
        assert raw0 is not None
        assert raw0[GRANT_DEAD_REASON_KEY] == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED
        assert raw0[GRANT_DEAD_ORG_NAME_KEY] == "Acme Corp"

        # Re-login (even if seeded from old row data) clears dead reason & org_name.
        seeded = dict(stored.data)
        seeded["access"] = "new-at"
        seeded["refresh"] = "new-rt"
        seeded["expires"] = int(time.time() * 1000) + 3_600_000
        rel = store.upsert_credential("radient", seeded)
        assert store.grant_is_dead(rel.id) is False
        assert store.grant_dead_reason(rel.id) is None
        assert store.grant_dead_org_name(rel.id) is None
        fresh = store.get_credential(rel.id)
        assert fresh is not None
        assert GRANT_DEAD_AT_KEY not in fresh.data
        assert GRANT_DEAD_REASON_KEY not in fresh.data
        assert GRANT_DEAD_ORG_NAME_KEY not in fresh.data
    finally:
        store.close()


@pytest.mark.asyncio
async def test_list_oauth_accesses_populates_reason_and_org_on_first_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First live failure inside list_oauth_accesses must re-read row.data so
    UsageReport immediately captures grant_dead_reason and grant_dead_org_name."""
    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "old-at",
                "refresh": "old-rt",
                "expires": int(time.time() * 1000) - 60_000,
                "email": "user@acme.test",
            },
        )

        async def _fail_reauth(_creds: dict[str, Any]) -> dict[str, Any]:
            raise ReauthRequiredError(
                "Radient refresh failed",
                reason=REAUTH_REASON_MFA_REAUTH_REQUIRED,
                org_name="Acme Corp",
            )

        monkeypatch.setattr(store, "_refresh_fn", lambda _p: _fail_reauth)
        accesses = await store.list_oauth_accesses("radient")
        assert len(accesses) == 1
        assert accesses[0].credential_invalid is True
        raw0 = accesses[0].raw
        assert raw0 is not None
        assert raw0[GRANT_DEAD_REASON_KEY] == REAUTH_REASON_MFA_REAUTH_REQUIRED
        assert raw0[GRANT_DEAD_ORG_NAME_KEY] == "Acme Corp"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Proportional refresh skew, 600s callback timeout & LoginDeniedError
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proportional_refresh_skew_and_600s_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert radient.RADIENT_OAUTH_TIMEOUT_SECONDS == 600.0
    assert radient.RADIENT_OAUTH_TIMEOUT_SECONDS < desktop_auth.LOGIN_TIMEOUT_S

    assert radient._refresh_skew_ms(3_600_000) == 300_000
    assert radient._refresh_skew_ms(600_000) == 150_000
    assert radient._refresh_skew_ms(240_000) == 60_000
    assert radient._refresh_skew_ms(1_000) == 250
    assert radient._refresh_skew_ms(0) == 0

    fixed_now = 1_700_000_000.0
    monkeypatch.setattr(radient.time, "time", lambda: fixed_now)

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"access_token": "short-at", "refresh_token": "short-rt", "expires_in": 240},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        refreshed = await radient.refresh_radient_token(
            {"refresh": "old-rt", "access": "old-at"}, http_client=client
        )
    # 240s - (240s // 4 = 60s) = 180s in the future (no refresh loop!).
    assert refreshed["expires"] == int(fixed_now * 1000) + 180_000


@pytest.mark.asyncio
async def test_callback_server_raises_typed_login_denied_and_guards_state() -> None:
    class _Flow(OAuthCallbackFlow):
        async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
            return f"https://example.test/auth?state={state}&redirect_uri={redirect_uri}"

        async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
            return {"type": "oauth", "access": code}

    async def _run_case(send_state: str | None) -> tuple[httpx.Response, Exception]:
        auth_url_ready: asyncio.Future[str] = asyncio.get_running_loop().create_future()

        def _on_url(url: str, *, instructions: str | None = None) -> None:
            _ = instructions
            if not auth_url_ready.done():
                auth_url_ready.set_result(url)

        flow = _Flow(
            CallbackFlowOptions(preferred_port=0, timeout_seconds=5.0),
            LoginCallbacks(on_auth_url=_on_url),
            open_browser=lambda _u: None,
        )
        run_task = asyncio.create_task(flow.run())
        try:
            auth_url = await asyncio.wait_for(auth_url_ready, timeout=5.0)
            query = parse_qs(urlsplit(auth_url).query)
            redirect, state = query["redirect_uri"][0], query["state"][0]
            params = {
                "error": "access_denied",
                "state": state if send_state is None else send_state,
            }
            async with httpx.AsyncClient(timeout=5.0) as http:
                resp = await http.get(redirect, params=params, headers={"Connection": "close"})
            try:
                await asyncio.wait_for(run_task, timeout=5.0)
            except Exception as exc:  # noqa: BLE001 - returning the raised error for inspection
                return resp, exc
            raise AssertionError("expected flow.run() to raise on access_denied")
        finally:
            if not run_task.done():
                run_task.cancel()
                with suppress(BaseException):
                    await run_task
            await flow._stop_server()

    # Case 1: valid state + error=access_denied -> typed LoginDeniedError.
    resp1, exc1 = await _run_case(None)
    assert resp1.status_code == 200
    assert isinstance(exc1, LoginDeniedError)

    # Case 2: mismatched state + error=access_denied -> plain LoginError, not LoginDeniedError.
    resp2, exc2 = await _run_case("wrong-state")
    assert resp2.status_code == 200
    assert isinstance(exc2, LoginError)
    assert not isinstance(exc2, LoginDeniedError)
    assert "state mismatch" in str(exc2).lower()


def test_auth_cli_login_denied_prints_neutral_cancel_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        from local_operator.providers import auth_cli

        async def _denied(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise LoginDeniedError("access_denied")

        real_def = get_provider_definition("radient")
        assert real_def is not None
        patched_def = dataclasses.replace(real_def, login=_denied)
        monkeypatch.setattr(auth_cli, "get_provider_definition", lambda _pid: patched_def)
        rc = run_login("radient", tmp_path, store)
        out = capsys.readouterr().out
        assert rc == 1
        assert "Sign-in was canceled in your browser. Start again when you are ready." in out
        assert "Login failed" not in out
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. CLI login-status, Failover, Usage, and TUI exact RFC §8.4 copy
# ---------------------------------------------------------------------------


def test_cli_status_failover_and_tui_copy_match_rfc_8_4(tmp_path: Path) -> None:
    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "at",
                "refresh": "rt",
                "expires": int(time.time() * 1000) + 3_600_000,
                "email": "user@acme.test",
            },
        )
        store._mark_grant_dead(
            row.id,
            rejected_refresh_token="rt",
            reason=REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
            org_name="Acme Corp",
        )
        lines = format_logins(store)
        joined = "\n".join(lines)
        assert "sign-in required (set up two-step verification)" in joined

        dead, reason, org_name = dead_grant_context(store, "radient")
        assert (dead, reason, org_name) == (
            True,
            REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
            "Acme Corp",
        )
        err = _dead_grant_error(store, "radient")
        assert err is not None and err.kind == "auth"
        assert err.message == (
            "Acme Corp requires two-step verification, so your Radient sign-in can't be "
            "renewed automatically. Sign in again to set up an authenticator app: "
            "/login radient in the app, or lop login radient in a terminal."
        )
        assert sign_in_required_text(
            "radient", REAUTH_REASON_MFA_ENROLLMENT_REQUIRED, locale="en"
        ) == (
            "Your organization requires two-step verification, so your Radient sign-in can't "
            "be renewed automatically. Sign in again to set up an authenticator app: "
            "/login radient in the app, or lop login radient in a terminal."
        )

        # Reauth required variant
        store._mark_grant_dead(
            row.id,
            rejected_refresh_token="rt",
            reason=REAUTH_REASON_MFA_REAUTH_REQUIRED,
            org_name="Acme Corp",
        )
        assert "sign-in required (verify two-step)" in "\n".join(format_logins(store))
        assert sign_in_required_text(
            "radient", REAUTH_REASON_MFA_REAUTH_REQUIRED, locale="en", org_name="Acme Corp"
        ) == (
            "Acme Corp requires a Radient sign-in verified with two-step verification, so "
            "this session can't be renewed automatically. Sign in again with your "
            "authenticator code: /login radient in the app, or lop login radient in a terminal."
        )
        assert sign_in_required_text("radient", REAUTH_REASON_MFA_REAUTH_REQUIRED, locale="en") == (
            "Your organization requires a Radient sign-in verified with two-step "
            "verification, so this session can't be renewed automatically. Sign in again "
            "with your authenticator code: /login radient in the app, or lop login radient "
            "in a terminal."
        )

        # TUI banner MUST instruct `/login radient` and NEVER `lop login radient`.
        for r, org, expected in [
            (
                REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
                "Acme Corp",
                "Acme Corp requires two-step verification. "
                "Run /login radient to set it up and sign in.",
            ),
            (
                REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
                None,
                "Your organization requires two-step verification. "
                "Run /login radient to set it up and sign in.",
            ),
            (
                REAUTH_REASON_MFA_REAUTH_REQUIRED,
                "Acme Corp",
                "Acme Corp requires a verified sign-in. Run /login radient to sign in with a code.",
            ),
            (
                REAUTH_REASON_MFA_REAUTH_REQUIRED,
                None,
                "Your organization requires a verified sign-in. "
                "Run /login radient to sign in with a code.",
            ),
        ]:
            banner = mfa_reauth_banner(r, org, locale="en", display=True)
            assert banner is not None
            assert banner == expected
            assert "/login radient" in banner
            assert "lop login radient" not in banner

        # Model picker footer (_reauth_status) uses concise ` — ` clause (never lop login radient).
        from local_operator.providers.controller import REAUTH_REQUIRED_STATUS
        from local_operator.tui.app import _reauth_status

        footer = _reauth_status({"radient": REAUTH_REQUIRED_STATUS}, auth_store=store)
        assert footer == "sign-in required (verify two-step) — /login radient"
        assert "lop login radient" not in footer
    finally:
        store.close()


def test_usage_report_roundtrip_and_usage_panel_narrow_fit() -> None:
    now_ms = 2 * 86_400_000
    report = UsageReport(
        provider="radient",
        fetched_at=now_ms - 7_200_000,
        limits=[
            UsageLimit(
                id="radient:credits",
                label="Credits",
                amount=UsageAmount(used=5.0, limit=10.0, unit="usd"),
            )
        ],
        credential_invalid=True,
        grant_dead_reason=REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
        grant_dead_org_name="Acme Corp",
    )
    rebuilt = report_from_dict(report_to_dict(report))
    assert rebuilt is not None
    assert rebuilt.grant_dead_reason == REAUTH_REASON_MFA_ENROLLMENT_REQUIRED
    assert rebuilt.grant_dead_org_name == "Acme Corp"

    note = _account_status_note(rebuilt, now_ms)
    assert note.startswith(
        "Acme Corp requires two-step verification. Run /login radient to set it up and sign in."
    )
    assert "lop login radient" not in note
    # Medium width sheds org-name prefix and keeps full action sentence.
    assert _fit_status_note(note, 50) == "Run /login radient to set it up and sign in."
    # Narrow 32-col panel budget (~25 cells): preserves runnable `/login radient` without clipping.
    assert _fit_status_note(note, 25) == "/login radient"


@pytest.mark.asyncio
async def test_fallback_notice_carries_tui_code_and_renders_slash_command(
    tmp_path: Path,
) -> None:
    from local_operator.model.configure import SessionStreamFn
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.events import NoticePosted

    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "at",
                "refresh": "rt",
                "expires": int(time.time() * 1000) + 3_600_000,
                "email": "user@acme.test",
            },
        )
        store._mark_grant_dead(
            row.id,
            rejected_refresh_token="rt",
            reason=REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
            org_name="Acme Corp",
        )
        captured: list[tuple[str, str, str, dict[str, Any]]] = []

        async def _handler(
            text: str,
            kind: str = "warning",
            *,
            code: str = "",
            params: dict[str, Any] | None = None,
        ) -> None:
            captured.append((text, kind, code, dict(params or {})))

        stream_fn = SessionStreamFn.__new__(SessionStreamFn)
        stream_fn._primary_selector = "radient/auto"
        stream_fn._auth_store = store
        stream_fn._notice_handler = _handler
        stream_fn._last_quota_state = {}
        await stream_fn._announce_sign_in_required()
        assert len(captured) == 1
        text, kind, code, params = captured[0]
        assert kind == "warning"
        assert "Acme Corp requires two-step verification" in text
        assert code == "tui.provider_state.mfa_enrollment_required"
        assert params == {"org_name": "Acme Corp"}

        # TUI on_notice_posted renders the TUI banner (NO `lop login radient`) on splash/transcript.
        expected_tui = (
            "Acme Corp requires two-step verification. Run /login radient to set it up and sign in."
        )
        splash_calls: list[tuple[str, str | None]] = []
        blocks: list[Any] = []
        app = OperatorApp.__new__(OperatorApp)
        app._welcome_visible = True
        app._welcome_pending = False

        def _fake_announce(text: str, kind: Any, *, headline: str | None = None) -> None:
            _ = kind
            splash_calls.append((text, headline))

        def _fake_append(
            block: Any, *, ends_empty_state: bool = True, pin_tail: bool = False
        ) -> None:
            _ = (ends_empty_state, pin_tail)
            blocks.append(block)

        app._announce_on_splash = _fake_announce
        app._append_block = _fake_append
        app.on_notice_posted(NoticePosted(text, "warning", code=code, params=params))
        assert len(splash_calls) == 1
        assert splash_calls[0][0] == expected_tui
        assert splash_calls[0][1] == "sign-in required (set up two-step verification)"
        assert "lop login radient" not in splash_calls[0][0]

        app._welcome_visible = False
        app.on_notice_posted(NoticePosted(text, "warning", code=code, params=params))
        assert len(blocks) == 1
        assert blocks[0]._text == expected_tui
        assert blocks[0]._wrap_atoms == ("/login radient",)
        assert "lop login radient" not in blocks[0]._text
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Non-tunnel /v1/auth/status fallback (tunnels/report.py untouched)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_account_status_non_tunnel_fallback_and_tunnel_enrichment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "at",
                "refresh": "rt",
                "expires": int(time.time() * 1000) + 3_600_000,
                "email": "user@acme.test",
            },
        )
        store._mark_grant_dead(
            row.id,
            rejected_refresh_token="rt",
            reason=REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
            org_name="Acme Corp",
        )
        host = cast(Any, SimpleNamespace(store=store))
        request = cast(
            Any, SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(executors=None)))
        )

        # Non-tunnel case: local_payload returns configured=False, login.state=unknown, remedy=None.
        async def _no_tunnel(*, reachable: bool = False) -> dict[str, Any]:
            assert reachable is False
            return {
                "configured": False,
                "login": {"credential_id": None, "state": "unknown"},
                "remedy": None,
            }

        from local_operator.tunnels import report as tunnel_report

        monkeypatch.setattr(tunnel_report, "local_payload", _no_tunnel)
        resp = await auth_route.account_status(request=request, host=host)
        result = resp.result
        assert isinstance(result, dict)
        assert result["tunnel_remedy"] is None
        assert result["accounts"][0]["state"] == "sign_in_required"
        assert result["radient_login"] == {
            "credential_id": row.id,
            "state": "login_required",
            "reason": REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
            "org_name": "Acme Corp",
        }

        # Tunnel-configured case: enriches existing login_required with reason + org_name.
        async def _tunnel_dead(*, reachable: bool = False) -> dict[str, Any]:
            return {
                "configured": True,
                "login": {"credential_id": row.id, "state": "login_required"},
                "remedy": {"kind": "sign_in"},
            }

        monkeypatch.setattr(tunnel_report, "local_payload", _tunnel_dead)
        resp2 = await auth_route.account_status(request=request, host=host)
        result2 = resp2.result
        assert isinstance(result2, dict)
        assert result2["radient_login"] == {
            "credential_id": row.id,
            "state": "login_required",
            "reason": REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
            "org_name": "Acme Corp",
        }
        assert result2["tunnel_remedy"] == {"kind": "sign_in"}

        # Live sibling beside dead row suppresses non-tunnel login_required fallback.
        store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "live-at",
                "refresh": "live-rt",
                "expires": int(time.time() * 1000) + 3_600_000,
                "email": "second@acme.test",
            },
        )
        monkeypatch.setattr(tunnel_report, "local_payload", _no_tunnel)
        resp3 = await auth_route.account_status(request=request, host=host)
        result3 = resp3.result
        assert isinstance(result3, dict)
        assert result3["radient_login"] == {"credential_id": None, "state": "unknown"}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Hybrid 403 org_mfa_* guidance across ALL Radient clients
# ---------------------------------------------------------------------------


def test_hybrid_403_clients_billing_bridge_guard_vault_desktop_cli_tunnels_rc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 5a. Inference / Billing (providers/clients.py)
    req = httpx.Request("POST", "https://api.radienthq.com/v1/chat/completions")
    resp = httpx.Response(
        403,
        request=req,
        json={
            "code": "org_mfa_enrollment_required",
            "error": "raw server text",
            "details": {"org_name": "\x1b[31mAcme Corp\x1b[0m"},
        },
    )
    with pytest.raises(ProviderError) as pe:
        raise_for_status(resp, provider="radient")
    assert pe.value.auth_error is True
    assert pe.value.retryable is False
    assert pe.value.error_code == "org_mfa_enrollment_required"
    assert "/login radient" in str(pe.value) and "lop login radient" in str(pe.value)
    assert "Acme Corp" in str(pe.value) and "\x1b[" not in str(pe.value)

    # 5b. Team Bridge client, integrations, CLI, and Desktop route
    bridge_resp = httpx.Response(
        403,
        json={
            "code": "org_mfa_reauth_required",
            "error": "raw",
            "details": {"org_name": "Acme\x1b[31m Corp"},
        },
    )
    refusal = bridge_client._refusal(bridge_resp)
    assert refusal.code == "org_mfa_reauth_required"
    assert refusal.details == {"org_name": "Acme Corp"}
    assert "/login radient" in refusal.message and "lop login radient" in refusal.message

    mapped = bridge_integrations.map_refusal(refusal)
    assert mapped.state == "sign_in_required"
    assert mapped.code == "org_mfa_reauth_required"
    assert "Acme Corp" in str(mapped)

    desktop_detail = desktop_team_bridge._refusal_detail(refusal)
    assert desktop_detail["code"] == "org_mfa_reauth_required"
    assert "Sign in to Radient" in desktop_detail["message"]
    assert "/login radient" not in desktop_detail["message"]
    assert "lop login radient" not in desktop_detail["message"]

    monkeypatch.setattr(bridge_cli, "_run", lambda _args: (_ for _ in ()).throw(refusal))
    assert bridge_cli.main(argparse.Namespace()) == 1
    cli_out = capsys.readouterr().out
    assert "lop login radient" in cli_out and "/login radient" not in cli_out

    # 5c. Radient Guard (Desktop + TUI)
    from local_operator.guard.reports import GuardReportRefused

    g_err = GuardReportRefused(
        "org_mfa_enrollment_required",
        org_mfa_guidance("org_mfa_enrollment_required", org_name="Acme Corp", surface="wire"),
        org_name="Acme Corp",
    )
    g_desktop = desktop_guard._engine(g_err)
    assert g_desktop.status == 403
    assert g_desktop.code == "org_mfa_enrollment_required"
    assert "Sign in to Radient" in g_desktop.message
    assert "/login radient" not in g_desktop.message

    g_tui = org_mfa_tui_guidance("org_mfa_enrollment_required", org_name="Acme Corp")
    assert (
        g_tui
        == "Acme Corp requires two-step verification. Run /login radient to set it up and sign in."
    )
    assert "lop login radient" not in g_tui

    # 5d. Radient Vault (resolve + cli)
    api_err = APIError(
        "forbidden",
        status_code=403,
        code="org_mfa_enrollment_required",
        details={"org_name": "Acme Corp"},
    )
    v_refusal = vault_resolve.refusal_for(tmp_path, api_err)
    assert v_refusal.code == "org_mfa_enrollment_required"
    assert "/login radient" in str(v_refusal) and "Acme Corp" in str(v_refusal)

    gate = SimpleNamespace(tenant_id="org_1", tenant_name="Acme Corp")
    v_cli = vault_cli._terminal_poll_error(api_err, gate)
    assert v_cli is not None and "lop login radient" in v_cli and "/login radient" not in v_cli

    # 5e. CLI org error formatting
    from local_operator.cli import _hub_cause

    hub_line = _hub_cause(api_err)
    assert "lop login radient" in hub_line and "[org_mfa_enrollment_required]" in hub_line

    # 5f. Remote Compute client + Desktop route
    rc_resp = httpx.Response(
        403,
        json={
            "code": "org_mfa_reauth_required",
            "error": "raw",
            "details": {"org_name": "Acme Corp"},
        },
    )
    rc_err = rc_client._failed(rc_resp)
    assert isinstance(rc_err, LoginRequired)
    assert rc_err.code == "org_mfa_reauth_required"
    assert rc_err.org_name == "Acme Corp"
    assert "lop login radient" in str(rc_err)
    assert not isinstance(rc_err, rc_errors.PreviewNotEnabled)

    rc_desktop = desktop_remote_compute.refusal_from(rc_err)
    assert rc_desktop.status == 403
    assert rc_desktop.code == "org_mfa_reauth_required"
    assert "Sign in to Radient" in rc_desktop.message
    assert "/login radient" not in rc_desktop.message
    assert "lop login radient" not in rc_desktop.message

    rc_stepup = desktop_remote_compute._stepup_refusal(rc_err)
    assert rc_stepup.status == 403
    assert rc_stepup.code == "org_mfa_reauth_required"
    assert "Sign in to Radient" in rc_stepup.message


@pytest.mark.asyncio
async def test_desktop_radient_proxy_and_tunnels_api_map_403_org_mfa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Desktop Radient proxy maps 403 org_mfa_* on billing/non-org ops too!
    class _FakeResp:
        status_code = 403

        async def aiter_bytes(self):
            yield json.dumps(
                {
                    "code": "org_mfa_enrollment_required",
                    "error": "raw",
                    "details": {"org_name": "Acme Corp"},
                }
            ).encode("utf-8")

    exc = await desktop_radient._upstream_refusal_for("billing.summary", _FakeResp(), "tok")
    assert exc.status_code == 403
    detail: Any = exc.detail
    assert isinstance(detail, dict)
    assert detail["code"] == "org_mfa_enrollment_required"
    assert detail["details"]["org_name"] == "Acme Corp"
    assert "Sign in to Radient" in detail["text"]
    assert "/login radient" not in detail["text"]
    assert "lop login radient" not in detail["text"]

    # Tunnels API raises LoginRequired without reflecting raw server prose.
    from local_operator.tunnels import api as tunnels_api
    from local_operator.tunnels.api import RadientTunnels

    db_path = tmp_path / "tunnels-auth.db"
    store = AuthStore(db_path=db_path)
    try:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "live-access-token",
                "refresh": "live-refresh-token",
                "expires": int(time.time() * 1000) + 3_600_000,
                "email": "user@acme.test",
            },
        )
    finally:
        store.close()
    monkeypatch.setattr(tunnels_api, "AuthStore", lambda: AuthStore(db_path=db_path))

    secret_prose = "Bearer secret-token-should-never-appear"

    def _tunnel_403(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "code": "org_mfa_reauth_required",
                "error": secret_prose,
                "details": {"org_name": "Acme Corp"},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_tunnel_403)) as http:
        api = RadientTunnels(selected=row.id, client=http)
        with pytest.raises(LoginRequired) as tunnel_err:
            await api.request("GET", "/status")
    assert tunnel_err.value.code == "org_mfa_reauth_required"
    assert tunnel_err.value.org_name == "Acme Corp"
    assert "lop login radient" in str(tunnel_err.value)
    assert secret_prose not in str(tunnel_err.value)
    assert org_mfa_cli_guidance("org_mfa_reauth_required", org_name="Acme Corp") == str(
        tunnel_err.value
    )


def test_vault_eligibility_403_org_mfa_reports_signed_out_not_not_eligible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.vault_agent import eligibility as vault_elig

    fake_client = SimpleNamespace(
        base_url="https://api.radienthq.com",
        bearer_headers=lambda: {"Authorization": "Bearer tok"},
        _credential_values=lambda: ["tok"],
    )
    monkeypatch.setattr(
        "local_operator.hub_org.eligibility.person_client",
        lambda _root, _base=None: (fake_client, "acct_1"),
    )
    monkeypatch.setattr(
        "local_operator.hub_org.eligibility.eligible_orgs",
        lambda _root, **_kw: [
            SimpleNamespace(tenant_id="org_1", tenant_name="Acme Corp", entitled=True)
        ],
    )
    monkeypatch.setattr(
        vault_elig,
        "_owner",
        lambda _root: SimpleNamespace(tenant_id="org_1", endpoint_id="bep_1234"),
    )

    class _FakeVaultClient:
        @classmethod
        def for_person(cls, _c: Any) -> "_FakeVaultClient":
            return cls()

        def status(self, _tenant: str) -> dict[str, Any]:
            raise APIError(
                "org mfa required",
                status_code=403,
                code="org_mfa_enrollment_required",
                details={"org_name": "Acme Corp"},
            )

    monkeypatch.setattr("local_operator.vault_agent.client.VaultClient", _FakeVaultClient)
    obs = vault_elig.refresh(tmp_path, boundary="explicit")
    assert obs.state == "signed_out"
    assert obs.tenant_id == "org_1"
    raw_cache = json.loads(
        (vault_elig.vault_dir(tmp_path) / vault_elig.ELIGIBILITY_NAME).read_text()
    )
    assert "closed_by" not in raw_cache


def test_usage_panel_mfa_note_fitting_and_bidi_across_locales() -> None:
    """i18n-auditor regression: _fit_status_note operates on RAW copy before Urdu
    bidi isolation, splits on localized terminators (en/zh-CN/hi/ur), extracts
    strictly ASCII ``/login radient`` on narrow cards, and emits balanced RLI/LRI/PDI
    isolates only after fitting."""
    from rich.cells import cell_len

    from local_operator.i18n import text as i18n_text
    from local_operator.tui.widgets.usage_panel import (
        _isolate_status_note,
        build_usage_body,
    )

    now_ms = 2 * 86_400_000
    enroll_report = UsageReport(
        provider="radient",
        fetched_at=now_ms - 7_200_000,
        limits=[
            UsageLimit(
                id="radient:credits",
                label="Credits",
                amount=UsageAmount(used=5.0, limit=10.0, unit="usd"),
            )
        ],
        credential_invalid=True,
        grant_dead_reason=REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
        grant_dead_org_name="Acme Corp",
    )
    reauth_report = UsageReport(
        provider="radient",
        fetched_at=now_ms - 7_200_000,
        limits=[
            UsageLimit(
                id="radient:credits",
                label="Credits",
                amount=UsageAmount(used=5.0, limit=10.0, unit="usd"),
            )
        ],
        credential_invalid=True,
        grant_dead_reason=REAUTH_REASON_MFA_REAUTH_REQUIRED,
        grant_dead_org_name="Acme Corp",
    )

    def _assert_balanced_isolates(text: str) -> None:
        opens = text.count("\u2066") + text.count("\u2067")
        closes = text.count("\u2069")
        assert opens == closes, f"unbalanced bidi isolates in {text!r}"

    previous_locale = i18n_text.active_locale()
    try:
        for locale in ("en", "ur", "zh-CN", "hi"):
            i18n_text.set_active_locale(locale)
            for report in (enroll_report, reauth_report):
                raw_note = _account_status_note(report, now_ms)
                # Raw status note must carry ZERO bidi isolate controls prior to fitting.
                assert "\u2066" not in raw_note
                assert "\u2067" not in raw_note
                assert "\u2069" not in raw_note

                # Narrow card (25 cells): strictly bare ASCII "/login radient", no CJK bleed.
                narrow = _fit_status_note(raw_note, 25)
                assert narrow == "/login radient"
                narrow_isolated = _isolate_status_note(narrow, locale=locale)
                assert narrow_isolated == "/login radient"
                _assert_balanced_isolates(narrow_isolated)

                # Wide card (120 cells): retains full localized banner and balanced isolates.
                wide = _fit_status_note(raw_note, 120)
                assert cell_len(wide) <= 120
                assert "Acme Corp" in wide
                assert "/login radient" in wide
                wide_isolated = _isolate_status_note(wide, locale=locale)
                _assert_balanced_isolates(wide_isolated)
                if locale == "ur":
                    assert wide_isolated.startswith("\u2067")
                    assert wide_isolated.endswith("\u2069")
                    assert "\u2066/login radient\u2069" in wide_isolated
                else:
                    assert wide_isolated == wide

                # Medium card (60 cells): balanced isolates and localized action sentence
                # where it fits within 60 cells (en, zh-CN, hi, and ur reauth).
                medium = _fit_status_note(raw_note, 60)
                assert cell_len(medium) <= 60
                assert "/login radient" in medium
                if locale in ("en", "zh-CN", "hi") or (locale == "ur" and report is reauth_report):
                    assert medium != "/login radient"
                    assert "Acme Corp" not in medium
                medium_isolated = _isolate_status_note(medium, locale=locale)
                _assert_balanced_isolates(medium_isolated)
                if locale == "ur" and medium != "/login radient":
                    assert "\u2066/login radient\u2069" in medium_isolated

        # End-to-end rendered usage panel in Urdu at widths 25, 60, and 120:
        # every rendered line must have strictly balanced bidi isolates.
        i18n_text.set_active_locale("ur")
        for panel_width in (25, 60, 120):
            body = build_usage_body([enroll_report, reauth_report], panel_width, now_ms)
            assert any("/login radient" in line.plain for line in body.lines)
            for line in body.lines:
                _assert_balanced_isolates(line.plain)
    finally:
        i18n_text.set_active_locale(previous_locale)


# ---------------------------------------------------------------------------
# 6. Wave 1 remediation regression tests (M1..M6, D-1..D-6)
# ---------------------------------------------------------------------------


def _assert_line_isolates_balanced(line: str) -> None:
    depth = 0
    for ch in line:
        if ch in ("\u2066", "\u2067"):
            depth += 1
        elif ch == "\u2069":
            depth -= 1
            assert depth >= 0, f"unmatched PDI in {line!r}"
    assert depth == 0, f"unclosed isolate (depth={depth}) in {line!r}"


@pytest.mark.asyncio
async def test_m1_callback_server_state_validation_edge_cases() -> None:
    """M1: non-ASCII state, empty state=, omitted state, and mismatched state with
    attacker error_description must all be handled safely without TypeError,
    spoofed LoginDeniedError, or attacker text reflection."""

    class _Flow(OAuthCallbackFlow):
        async def generate_auth_url(self, state: str, redirect_uri: str) -> str:
            return f"https://example.test/auth?state={state}&redirect_uri={redirect_uri}"

        async def exchange_token(self, code: str, state: str, redirect_uri: str) -> dict[str, Any]:
            return {"type": "oauth", "access": code}

    async def _run_raw(query_string: str) -> tuple[httpx.Response, Exception]:
        auth_url_ready: asyncio.Future[str] = asyncio.get_running_loop().create_future()

        def _on_url(url: str, *, instructions: str | None = None) -> None:
            _ = instructions
            if not auth_url_ready.done():
                auth_url_ready.set_result(url)

        flow = _Flow(
            CallbackFlowOptions(preferred_port=0, timeout_seconds=5.0),
            LoginCallbacks(on_auth_url=_on_url),
            open_browser=lambda _u: None,
        )
        run_task = asyncio.create_task(flow.run())
        try:
            auth_url = await asyncio.wait_for(auth_url_ready, timeout=5.0)
            query = parse_qs(urlsplit(auth_url).query)
            redirect = query["redirect_uri"][0]
            async with httpx.AsyncClient(timeout=5.0) as http:
                resp = await http.get(f"{redirect}?{query_string}", headers={"Connection": "close"})
            try:
                await asyncio.wait_for(run_task, timeout=5.0)
            except Exception as exc:  # noqa: BLE001
                return resp, exc
            raise AssertionError("expected flow.run() to raise")
        finally:
            if not run_task.done():
                run_task.cancel()
                with suppress(BaseException):
                    await run_task
            await flow._stop_server()

    # Non-ASCII state (%C3%A9): must NOT raise TypeError in compare_digest; rejects mismatch.
    resp_non_ascii, exc_non_ascii = await _run_raw(
        "error=access_denied&state=%C3%A9&error_description=ATTACKER_TEXT"
    )
    assert resp_non_ascii.status_code == 200
    assert isinstance(exc_non_ascii, LoginError)
    assert not isinstance(exc_non_ascii, LoginDeniedError)
    assert "state mismatch" in str(exc_non_ascii).lower()
    assert "ATTACKER_TEXT" not in resp_non_ascii.text

    # Empty state=: must be detected as present-and-mismatched (not dropped!).
    resp_empty, exc_empty = await _run_raw(
        "error=access_denied&state=&error_description=ATTACKER_EMPTY"
    )
    assert resp_empty.status_code == 200
    assert isinstance(exc_empty, LoginError)
    assert not isinstance(exc_empty, LoginDeniedError)
    assert "state mismatch" in str(exc_empty).lower()
    assert "ATTACKER_EMPTY" not in resp_empty.text

    # Omitted state + access_denied: plain LoginError (NOT LoginDeniedError).
    resp_omitted, exc_omitted = await _run_raw("error=access_denied")
    assert resp_omitted.status_code == 200
    assert isinstance(exc_omitted, LoginError)
    assert not isinstance(exc_omitted, LoginDeniedError)


def test_m2_guard_consent_op_surfaces_desktop_org_mfa_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2: guard/consent_op.apply maps org_mfa_* AcceptOutcome to Desktop guidance."""
    from local_operator.guard import consent as guard_consent
    from local_operator.guard import consent_op
    from local_operator.network import approvals as A
    from local_operator.network.types import MeshRefusal

    fake_record: dict[str, Any] = {
        "op": consent_op.OP,
        "tenant": "org_1",
        "collection_rev": 1,
        "digest": "sha256:abc",
    }
    monkeypatch.setattr(A, "_load_raw", lambda _aid, _root: fake_record)
    monkeypatch.setattr(consent_op, "expected", lambda _rec: {"tenant": "org_1"})

    class _FakeHost:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def accept_signed(self, *_args: Any, **_kwargs: Any) -> guard_consent.AcceptOutcome:
            return guard_consent.AcceptOutcome(
                "failed", "org_mfa_enrollment_required", org_name="Acme Corp"
            )

    monkeypatch.setattr(guard_consent, "GuardConsentHost", _FakeHost)
    with pytest.raises(MeshRefusal) as exc_info:
        consent_op.apply("appr_1", {"tenant": "org_1"}, tmp_path)
    assert exc_info.value.code == "org_mfa_enrollment_required"
    assert "Acme Corp" in str(exc_info.value)
    assert "Sign in to Radient" in str(exc_info.value)
    assert "Try again from this card" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_m3_d4_tui_login_flow_handles_login_denied_calmly() -> None:
    """M3 / D-4: OperatorApp._login_flow catches LoginDeniedError as calm info notice."""
    from local_operator.i18n import text as i18n_text
    from local_operator.tui.app import OperatorApp

    previous_locale = i18n_text.active_locale()
    try:
        for locale in ("en", "ur"):
            i18n_text.set_active_locale(locale)
            blocks: list[Any] = []
            app = OperatorApp.__new__(OperatorApp)
            app._login_lock = None
            app._login_signal = None
            app._exit_hint = None
            app._last_interrupt_at = 0.0
            app._welcome_visible = False
            app._welcome_pending = False

            def _fake_append(
                block: Any, *, ends_empty_state: bool = True, pin_tail: bool = False
            ) -> None:
                _ = (ends_empty_state, pin_tail)
                blocks.append(block)

            app._append_block = _fake_append

            async def _denied(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
                raise LoginDeniedError("access_denied")

            app._providers = cast(
                Any,
                SimpleNamespace(
                    set_login_callbacks=lambda _cb: None,
                    provider=lambda _pid: SimpleNamespace(
                        id="radient",
                        name="Radient",
                        local_setup=False,
                        callback_port=54545,
                    ),
                    login=_denied,
                ),
            )
            await app._login_flow("radient")
            assert len(blocks) == 1
            assert blocks[0].notice_kind == "info"
            if locale == "en":
                assert (
                    blocks[0]._text
                    == "Sign-in was canceled in your browser. Start again when you are ready."
                )
                assert "login failed" not in blocks[0]._text.lower()
            else:
                assert blocks[0]._display_rows is not None
                for row in blocks[0]._display_rows(blocks[0]._text, 60) or []:
                    _assert_line_isolates_balanced(row)
    finally:
        i18n_text.set_active_locale(previous_locale)


@pytest.mark.asyncio
async def test_m4_radient_refresh_guards_non_finite_and_overflow_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4: non-finite/overflow expires_in values fall back cleanly to 3600s."""
    fixed_now = 1_700_000_000.0
    monkeypatch.setattr(radient.time, "time", lambda: fixed_now)

    for bad_value in ("nan", "inf", "-inf", "1e400"):

        def _handler(_request: httpx.Request, v: str = bad_value) -> httpx.Response:
            return httpx.Response(
                200,
                json={"access_token": "at", "refresh_token": "rt", "expires_in": v},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            refreshed = await radient.refresh_radient_token(
                {"refresh": "old-rt", "access": "old-at"}, http_client=client
            )
        # Fallback 3600s minus 300s skew = 3300s in the future.
        assert refreshed["expires"] == int(fixed_now * 1000) + 3_300_000


@pytest.mark.asyncio
async def test_m5_notice_handler_checks_both_code_and_params_and_forwards_headline(
    tmp_path: Path,
) -> None:
    """M5: _notice inspects BOTH code and params so a handler accepting only code
    never raises TypeError, while full handlers receive code, params, and headline."""
    from local_operator.model.configure import SessionStreamFn

    store = AuthStore(db_path=tmp_path / "auth.db")
    try:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "at",
                "refresh": "rt",
                "expires": int(time.time() * 1000) + 3_600_000,
                "email": "user@acme.test",
            },
        )
        store._mark_grant_dead(
            row.id,
            rejected_refresh_token="rt",
            reason=REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
            org_name="Acme Corp",
        )

        # Handler that accepts `code` ONLY (no `params`) must fall back to 2-arg call cleanly.
        code_only_calls: list[tuple[str, str]] = []

        async def _code_only(text: str, kind: str = "warning", *, code: str = "") -> None:
            _ = code
            code_only_calls.append((text, kind))

        sf1 = SessionStreamFn.__new__(SessionStreamFn)
        sf1._primary_selector = "radient/auto"
        sf1._auth_store = store
        sf1._notice_handler = cast(Any, _code_only)
        sf1._last_quota_state = {}
        await sf1._announce_sign_in_required()
        assert len(code_only_calls) == 1

        # Full handler receives code, params, AND short localized headline.
        full_calls: list[tuple[str, str, str, dict[str, Any], str]] = []

        async def _full(
            text: str,
            kind: str = "warning",
            *,
            code: str = "",
            params: dict[str, Any] | None = None,
            headline: str = "",
        ) -> None:
            full_calls.append((text, kind, code, dict(params or {}), headline))

        sf2 = SessionStreamFn.__new__(SessionStreamFn)
        sf2._primary_selector = "radient/auto"
        sf2._auth_store = store
        sf2._notice_handler = cast(Any, _full)
        sf2._last_quota_state = {}
        await sf2._announce_sign_in_required()
        assert len(full_calls) == 1
        assert full_calls[0][2] == "tui.provider_state.mfa_enrollment_required"
        assert full_calls[0][3] == {"org_name": "Acme Corp"}
        assert full_calls[0][4] == "sign-in required (set up two-step verification)"
    finally:
        store.close()


def test_d1_model_picker_footer_preserves_login_radient_across_widths_and_locales(
    tmp_path: Path,
) -> None:
    """D-1: ModelPicker footer NEVER drops or clips `/login radient` on scrollable
    (n=20) or short (n=3) lists at pw=56, 76, 116 across en/ur/zh-CN/hi."""
    from rich.cells import cell_len

    from local_operator.i18n import text as i18n_text
    from local_operator.model.ranking import ModelRow
    from local_operator.providers.controller import REAUTH_REQUIRED_STATUS
    from local_operator.tui.app import _reauth_status, _status_line
    from local_operator.tui.widgets.model_picker import ModelPicker

    store = AuthStore(db_path=tmp_path / "auth.db")
    previous_locale = i18n_text.active_locale()
    try:
        row = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "access": "at",
                "refresh": "rt",
                "expires": int(time.time() * 1000) + 3_600_000,
                "email": "user@acme.test",
            },
        )
        store._mark_grant_dead(
            row.id,
            rejected_refresh_token="rt",
            reason=REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
            org_name="Acme Corp",
        )
        statuses = {"radient": REAUTH_REQUIRED_STATUS}
        hidden_note = "225 hidden — /login <provider> · /model --all shows"

        for locale in ("en", "ur", "zh-CN", "hi"):
            i18n_text.set_active_locale(locale)
            clause = _reauth_status(statuses, auth_store=store)
            assert "/login radient" in clause
            assert "lop login radient" not in clause
            for n_rows in (3, 20):
                model_rows = [
                    ModelRow(
                        provider="radient",
                        model_id=f"model-{i}",
                        label=f"Model {i}",
                        context_window=128_000,
                    )
                    for i in range(n_rows)
                ]
                picker = ModelPicker(lambda _r: None)
                picker.set_rows(model_rows, status=_status_line(clause, hidden_note))
                picker.open("")
                for pw in (56, 76, 116):
                    footer_rows = [r.plain for r in picker._footer_rows(pw)]
                    assert any("/login radient" in r for r in footer_rows), (
                        locale,
                        n_rows,
                        pw,
                        footer_rows,
                    )
                    for fr in footer_rows:
                        assert cell_len(fr) <= pw, (locale, pw, fr)
                        _assert_line_isolates_balanced(fr)
    finally:
        i18n_text.set_active_locale(previous_locale)
        store.close()


def test_d2_d3_splash_and_transcript_wrap_and_balance_isolates() -> None:
    """D-2 & D-3: splash wraps wide `/login radient` notices atomically, centers
    wide notice independently without slamming status+hints flush-left, and
    NoticeBlock preserves `/login radient` atom + balanced Urdu isolates per row."""
    from rich.cells import cell_len

    from local_operator.i18n import text as i18n_text
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.events import NoticePosted
    from local_operator.tui.provider_state import mfa_reauth_banner
    from local_operator.tui.widgets.welcome import WelcomeInfo, build_welcome_lines

    previous_locale = i18n_text.active_locale()
    try:
        for locale in ("en", "ur", "zh-CN", "hi"):
            i18n_text.set_active_locale(locale)
            raw_banner = mfa_reauth_banner(
                REAUTH_REASON_MFA_ENROLLMENT_REQUIRED, "Acme Corp", locale=locale, display=False
            )
            assert raw_banner is not None

            # D-2: splash rendering across 60x20, 80x24, 120x30, 150x40
            for width, height in ((60, 20), (80, 24), (120, 30), (150, 40)):
                info = WelcomeInfo(
                    version="0.30.0",
                    model_label="radient/auto",
                    cwd="/tmp/proj",
                    notice=raw_banner,
                    notice_kind="warning",
                )
                lines = build_welcome_lines(info, width, height)
                plains = [line.plain for line in lines]
                assert any("/login radient" in line for line in plains), (locale, width, plains)
                for line in plains:
                    assert cell_len(line) <= width, (locale, width, line)
                    _assert_line_isolates_balanced(line)
                # At roomy 120 cols, wide notice must not slam the status block flush-left.
                if width >= 120:
                    cwd_line = next(line for line in plains if "/tmp/proj" in line)
                    leading_spaces = len(cwd_line) - len(cwd_line.lstrip(" "))
                    assert leading_spaces > 20, (locale, width, cwd_line)

            # D-2: splash-visible on_notice_posted passes raw body + short localized headline
            # (never slicing pre-isolated Urdu via body[:35]).
            splash_calls: list[tuple[str, str, str]] = []
            splash_app = OperatorApp.__new__(OperatorApp)
            splash_app._welcome_visible = True
            splash_app._welcome_pending = False

            def _cap_splash(
                text: str, kind: Any = "warning", *, headline: str | None = None
            ) -> None:
                splash_calls.append((text, str(kind), headline or ""))

            splash_app._announce_on_splash = _cap_splash
            splash_app.on_notice_posted(
                NoticePosted(
                    raw_banner,
                    "warning",
                    code="tui.provider_state.mfa_enrollment_required",
                    params={"org_name": "Acme Corp"},
                )
            )
            assert len(splash_calls) == 1
            splash_body, splash_kind, splash_headline = splash_calls[0]
            assert splash_kind == "warning"
            assert "\u2067" not in splash_body and "\u2069" not in splash_body
            assert splash_headline
            assert "\u2067" not in splash_headline and "\u2069" not in splash_headline
            assert "/login radient" in splash_body

            # D-3: transcript NoticeBlock via on_notice_posted wraps cleanly per row
            blocks: list[Any] = []
            app = OperatorApp.__new__(OperatorApp)
            app._welcome_visible = False
            app._welcome_pending = False

            def _cap(block: Any, *, ends_empty_state: bool = True, pin_tail: bool = False) -> None:
                _ = (ends_empty_state, pin_tail)
                blocks.append(block)

            app._append_block = _cap
            app.on_notice_posted(
                NoticePosted(
                    raw_banner,
                    "warning",
                    code="tui.provider_state.mfa_enrollment_required",
                    params={"org_name": "Acme Corp"},
                )
            )
            assert len(blocks) == 1
            block = blocks[0]
            assert block._wrap_atoms == ("/login radient",)
            for col_w in (40, 60, 100):
                block.set_fold_hint(col_w)
                rendered = block._build()
                rendered_lines = rendered.plain.splitlines()
                assert any("/login radient" in row for row in rendered_lines), (
                    locale,
                    col_w,
                    rendered_lines,
                )
                for row in rendered_lines:
                    _assert_line_isolates_balanced(row)
    finally:
        i18n_text.set_active_locale(previous_locale)


def test_d5_d6_m6_hostile_org_names_and_usage_panel_intermediate_rung() -> None:
    """D-5, D-6, M6: hostile org names (`Evil/login radient`, `Evil /login fake Corp`,
    `Acme — West`) never crash Urdu rendering, never spoof `/login fake`, never split
    inside `org_name`, and emit the self-contained intermediate localized rung."""
    from local_operator.i18n import text as i18n_text
    from local_operator.tui.widgets.usage_panel import (
        _isolate_status_note,
        build_usage_body,
    )

    now_ms = 2 * 86_400_000
    previous_locale = i18n_text.active_locale()
    try:
        for locale in ("en", "ur", "zh-CN", "hi"):
            i18n_text.set_active_locale(locale)

            # D-5a: hostile glued `/login radient` inside org_name must NOT crash Urdu isolation.
            banner = mfa_reauth_banner(
                REAUTH_REASON_MFA_ENROLLMENT_REQUIRED,
                "Evil/login radient",
                locale=locale,
                display=True,
            )
            assert banner is not None
            _assert_line_isolates_balanced(banner)
            if locale == "ur":
                assert "\u2066/login radient\u2069" in banner

            # D-5b: hostile `/login fake` inside org_name must NEVER spoof `/login fake`.
            spoof_report = UsageReport(
                provider="radient",
                fetched_at=now_ms - 7_200_000,
                limits=[
                    UsageLimit(
                        id="radient:credits",
                        label="Credits",
                        amount=UsageAmount(used=1.0, limit=10.0, unit="usd"),
                    )
                ],
                credential_invalid=True,
                grant_dead_reason=REAUTH_REASON_MFA_REAUTH_REQUIRED,
                grant_dead_org_name="Evil /login fake Corp",
            )
            raw_spoof = _account_status_note(spoof_report, now_ms)
            narrow_spoof = _fit_status_note(raw_spoof, 25, provider="radient")
            assert narrow_spoof == "/login radient"
            assert "/login fake" not in narrow_spoof
            iso_spoof = _isolate_status_note(raw_spoof, locale=locale, provider="radient")
            _assert_line_isolates_balanced(iso_spoof)

            # M6: `" — "` inside org_name must NOT hijack the multi-sentence org-MFA branch.
            dash_report = UsageReport(
                provider="radient",
                fetched_at=now_ms - 7_200_000,
                limits=[],
                credential_invalid=True,
                grant_dead_reason=REAUTH_REASON_MFA_REAUTH_REQUIRED,
                grant_dead_org_name="Acme — West",
            )
            raw_dash = _account_status_note(dash_report, now_ms)
            fitted_dash = _fit_status_note(raw_dash, 25, provider="radient")
            assert fitted_dash == "/login radient"

        # D-6: intermediate self-contained localized rung appears in build_usage_body
        # before stepping down to bare `/login radient` at narrow width.
        i18n_text.set_active_locale("en")
        reauth_report = UsageReport(
            provider="radient",
            fetched_at=now_ms - 7_200_000,
            limits=[],
            credential_invalid=True,
            grant_dead_reason=REAUTH_REASON_MFA_REAUTH_REQUIRED,
            grant_dead_org_name="Acme Corp",
        )
        # At width 60 (budget 58), full 81-cell note doesn't fit, so self-contained
        # `"sign-in required (verify two-step) — /login radient"` (51 cells) wins!
        body_mid = build_usage_body([reauth_report], 60, now_ms)
        assert any(
            "sign-in required (verify two-step) — /login radient" in line.plain
            for line in body_mid.lines
        ), [line.plain for line in body_mid.lines]
        body_narrow = build_usage_body([reauth_report], 27, now_ms)
        assert any(line.plain.strip() == "/login radient" for line in body_narrow.lines), [
            line.plain for line in body_narrow.lines
        ]
    finally:
        i18n_text.set_active_locale(previous_locale)
