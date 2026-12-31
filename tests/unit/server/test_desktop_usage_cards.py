"""``GET /v1/desktop/usage`` -- every account's card carries its newest reading.

WHY THIS EXISTS
---------------
The desktop panel keys each card on ``provider:identity`` and ages it against
the report it is handed. With two Anthropic logins, the routing preflight kept
a fresh per-account row for the second one while the panel's own provider-set
row stayed an hour old, and the route returned only the latter: the card read
"Last known 1h ago" however often the user asked providers. This drives the
REAL route over a REAL ``ProviderController``, ``AuthStore`` and usage cache
(all on a temp HOME, synthetic logins, no network) and checks the row the
desktop receives for that account.
"""

from __future__ import annotations

import time

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.controller import ProviderController
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.providers.usage_cache import UsageCacheStore, account_preflight_key
from local_operator.server.routes import auth, desktop_catalogues
from local_operator.server.utils.desktop_auth import DesktopAuth

TOKEN = "desktop-usage-cards-test-token"
HOUR_MS = 3_600_000

pytestmark = pytest.mark.asyncio


def _report(percent: float, fetched_at: int, identity: str | None, ref: str | None) -> UsageReport:
    return UsageReport(
        provider="anthropic",
        fetched_at=fetched_at,
        identity=identity,
        credential_ref=ref,
        limits=[
            UsageLimit(
                id="anthropic:7d",
                label="7 day",
                amount=UsageAmount(
                    used=percent, limit=100.0, used_fraction=percent / 100, unit="percent"
                ),
                window="7 day",
                shared=True,
            )
        ],
    )


@pytest_asyncio.fixture
async def desktop(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    store = AuthStore(tmp_path / "auth.db")
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    rows = [
        store.upsert_credential(
            "anthropic",
            {
                "access": f"access-{name}",
                "refresh": f"refresh-{name}",
                "expires": 10**15,
                "email": f"{name}@example.com",
                "account_id": f"acct-{name}",
            },
        )
        for name in ("a", "b")
    ]
    monkeypatch.setattr(
        DesktopAuth,
        "controller",
        lambda self: ProviderController(store, login_callbacks=None, usage_cache=cache),
    )
    app = FastAPI()
    app.include_router(auth.router)
    app.include_router(desktop_catalogues.router)
    app.state.config_manager = ConfigManager(tmp_path)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, store, cache, rows
    if getattr(app.state, "desktop_auth", None):
        await app.state.desktop_auth.close()
    cache.close()
    store.close()


async def test_the_cached_route_returns_the_second_accounts_preflight_reading(desktop) -> None:
    client, store, cache, rows = desktop
    controller = ProviderController(store, login_callbacks=None, usage_cache=cache)
    refs = [ProviderController._credential_ref(row) for row in rows]
    now = int(time.time() * 1000)
    cache.set(
        controller._usage_cache_key("anthropic"),
        "anthropic",
        [
            _report(0.0, now - HOUR_MS, "a@example.com", refs[0]),
            _report(63.0, now - HOUR_MS, "b@example.com", refs[1]),
        ],
        expires_at_ms=now - 1,
    )
    # The preflight's untagged row for B, as written before the source fix.
    cache.set(
        account_preflight_key("anthropic", "b@example.com"),
        "anthropic",
        [_report(70.0, now, None, None)],
        expires_at_ms=now + 60_000,
    )

    response = await client.get("/v1/desktop/usage", params={"provider": "anthropic"})

    assert response.status_code == 200, response.text
    by_id = {row["identity"]: row for row in response.json()["result"]["reports"]}
    assert set(by_id) == {"a@example.com", "b@example.com"}
    b = by_id["b@example.com"]
    assert (b["fetched_at"], b["credential_ref"]) == (now, refs[1])
    assert b["limits"][0]["amount"]["used"] == 70.0
    a = by_id["a@example.com"]
    assert (a["fetched_at"], a["credential_ref"]) == (now - HOUR_MS, refs[0])


@pytest.mark.parametrize("scenario", ["dead_grant", "missing_card"])
async def test_the_cached_route_fills_only_data_and_derives_a_missing_cards_ref(
    desktop, scenario
) -> None:
    """Round-1 QA B18 and Q1 over the real route and real ``AuthStore``.

    ``dead_grant``: B's card carries the re-login verdict with its last
    success's ``fetched_at``; an untagged pf 200 from between that success and
    the grant's death must not clear it. ``missing_card``: the set row has no
    card for B, and the legacy untagged pf row still yields a card whose ref
    is B's stored row's, so its reset chip has a login to spend on.
    """
    client, store, cache, rows = desktop
    controller = ProviderController(store, login_callbacks=None, usage_cache=cache)
    refs = [ProviderController._credential_ref(row) for row in rows]
    now = int(time.time() * 1000)
    set_row = [_report(0.0, now - HOUR_MS, "a@example.com", refs[0])]
    if scenario == "dead_grant":
        dead = _report(63.0, now - 2 * HOUR_MS, "b@example.com", refs[1])
        dead.credential_invalid = True
        set_row.append(dead)
    cache.set(controller._usage_cache_key("anthropic"), "anthropic", set_row, expires_at_ms=now - 1)
    cache.set(
        account_preflight_key("anthropic", "b@example.com"),
        "anthropic",
        [_report(70.0, now - HOUR_MS, None, None)],
        expires_at_ms=now + 60_000,
    )

    response = await client.get("/v1/desktop/usage", params={"provider": "anthropic"})

    assert response.status_code == 200, response.text
    by_id = {row["identity"]: row for row in response.json()["result"]["reports"]}
    b = by_id["b@example.com"]
    if scenario == "dead_grant":
        assert (b["state"], b["fetched_at"]) == ("reauth_required", now - 2 * HOUR_MS)
        assert b["limits"][0]["amount"]["used"] == 63.0
    else:
        assert (b["credential_ref"], b["fetched_at"]) == (refs[1], now - HOUR_MS)
        assert b["limits"][0]["amount"]["used"] == 70.0


async def test_openrouter_two_oauth_accounts_render_distinct_cards_over_real_route(
    tmp_path, monkeypatch
) -> None:
    """Multi-login OpenRouter usage cards keep per-user identity and balances."""
    from local_operator.i18n.keys import providers_openrouter as k
    from local_operator.i18n.messages import render_resolved

    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    store = AuthStore(tmp_path / "auth.db")
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    rows = [
        store.upsert_credential(
            "openrouter",
            {
                "type": "oauth",
                "access": "sk-or-v1-" + letter * 64,
                "expires": None,
                "account_id": f"user_{name}",
            },
        )
        for name, letter in (("a", "a"), ("b", "b"))
    ]
    monkeypatch.setattr(
        DesktopAuth,
        "controller",
        lambda self: ProviderController(store, login_callbacks=None, usage_cache=cache),
    )
    app = FastAPI()
    app.include_router(desktop_catalogues.router)
    app.state.config_manager = ConfigManager(tmp_path)
    controller = ProviderController(store, login_callbacks=None, usage_cache=cache)
    now = int(time.time() * 1000)

    def _or_report(user_id: str, remaining: float) -> UsageReport:
        unavailable = render_resolved(k.usage_credits_unavailable())
        return UsageReport(
            provider="openrouter",
            fetched_at=now,
            identity=user_id,
            limits=[
                UsageLimit(
                    id="openrouter:balance",
                    label="Credits balance",
                    amount=UsageAmount(
                        used=100.0 - remaining,
                        limit=100.0,
                        remaining=remaining,
                        unit="usd",
                    ),
                    window="lifetime",
                    detail=f"${remaining:.2f} available",
                ),
                UsageLimit(
                    id="openrouter:spend",
                    label="Spend (no limit set)",
                    amount=UsageAmount(used=5.0, unit="usd"),
                    window="lifetime",
                    detail="$1.00 today · $2.00 this week · $5.00 this month",
                ),
            ],
            notes=unavailable if user_id == "user_b" else None,
        )

    try:
        cache.set(
            controller._usage_cache_key("openrouter"),
            "openrouter",
            [_or_report("user_a", 90.0), _or_report("user_b", 40.0)],
            expires_at_ms=now + 60_000,
        )
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            response = await client.get("/v1/desktop/usage", params={"provider": "openrouter"})
        assert response.status_code == 200, response.text
        reports = response.json()["result"]["reports"]
        by_id = {row["identity"]: row for row in reports}
        assert set(by_id) == {"user_a", "user_b"}
        assert by_id["user_a"]["limits"][0]["amount"]["remaining"] == pytest.approx(90.0)
        assert by_id["user_b"]["limits"][0]["amount"]["remaining"] == pytest.approx(40.0)
        assert by_id["user_b"]["limits"][1]["detail"].startswith("$1.00 today")
        # Allowlisted local partial-failure note survives desktop projection.
        assert by_id["user_b"]["notes"] == render_resolved(k.usage_credits_unavailable())
        assert by_id["user_a"]["notes"] is None
        # Pasting via the flavour never creates a second openrouter-key namespace.
        assert all(not r["provider"].startswith("openrouter-key") for r in reports)
        _ = rows
    finally:
        cache.close()
        store.close()


@pytest.mark.parametrize("weekly_reset_hours", [2, 120])
async def test_desktop_usage_route_carries_inline_runout_only_on_risk_windows(
    desktop, weekly_reset_hours: int
) -> None:
    """Real /v1/desktop/usage route over real SQLite samples, cache and controller.

    Seeds real quota observations through ``attach_quota_runout`` (writing to the
    isolated tmp ``spend_history.db`` under ``LOCAL_OPERATOR_CONFIG_DIR``), caches the
    resulting report and verifies the desktop payload carries typed run-out fields
    ONLY on the genuinely pre-reset-risk window, without leaking ``credential_ref``
    inside the estimate or altering non-risk limits' amounts/resets.
    """
    from local_operator.providers.quota_runout import attach_quota_runout

    client, store, cache, rows = desktop
    controller = ProviderController(store, login_callbacks=None, usage_cache=cache)
    ref = ProviderController._credential_ref(rows[0])
    now = int(time.time() * 1000)
    reset_5h = now + 3 * HOUR_MS
    # At 20pp/hour the remaining 60% lasts three hours. Both sides of that
    # deadline must agree through the cache and the desktop serializer.
    reset_7d = now + weekly_reset_hours * HOUR_MS
    out = None
    for k in range(1, 25):
        t = now - (24 - k) * 5 * 60_000
        u5 = k * (0.85 / 24.0)
        u7 = k * (0.40 / 24.0)
        rep = UsageReport(
            provider="anthropic",
            fetched_at=t,
            identity="a@example.com",
            credential_ref=ref,
            limits=[
                UsageLimit(
                    id="anthropic:5h",
                    label="5 hour",
                    amount=UsageAmount(used_fraction=u5, unit="percent"),
                    window="5 hour",
                    resets_at_ms=reset_5h,
                    shared=True,
                ),
                UsageLimit(
                    id="anthropic:7d",
                    label="7 day",
                    amount=UsageAmount(used_fraction=u7, unit="percent"),
                    window="7 day",
                    resets_at_ms=reset_7d,
                    shared=True,
                ),
            ],
        )
        out = attach_quota_runout([rep], now_ms=t, record_samples=True)[0]
    assert out is not None
    assert out.limits[0].quota_runout is not None and out.limits[0].quota_runout.surface
    weekly = out.limits[1].quota_runout
    assert weekly is not None and weekly.eta_seconds == pytest.approx(3 * 3600)
    assert weekly.surface is (weekly_reset_hours > 3)
    assert weekly.will_exhaust_before_reset is (weekly_reset_hours > 3)

    cache.set(
        controller._usage_cache_key("anthropic"),
        "anthropic",
        [out],
        expires_at_ms=now + 5 * 60_000,
    )
    response = await client.get(
        "/v1/desktop/usage",
        params={"provider": "anthropic", "live": "false", "refresh": "false"},
    )
    assert response.status_code == 200, response.text
    reports = response.json()["result"]["reports"]
    assert len(reports) == 1
    limits = {row["id"]: row for row in reports[0]["limits"]}
    ro5 = limits["anthropic:5h"]["quota_runout"]
    assert ro5 is not None and ro5["surface"] is True and ro5["will_exhaust_before_reset"] is True
    assert ro5["window_key"] == "5h" and ro5["runout_at_ms"] > now
    assert (
        ro5["time_until_reset_seconds"] is not None
        and ro5["eta_seconds"] < ro5["time_until_reset_seconds"]
    )
    assert "credential_ref" not in ro5 and "oauth" not in str(ro5)
    ro7 = limits["anthropic:7d"].get("quota_runout")
    if weekly_reset_hours > 3:
        assert (
            ro7 is not None and ro7["surface"] is True and ro7["will_exhaust_before_reset"] is True
        )
        assert ro7["eta_seconds"] == pytest.approx(3 * 3600, abs=10)
        assert "credential_ref" not in ro7 and "oauth" not in str(ro7)
    else:
        assert ro7 is None or ro7["surface"] is False
    assert limits["anthropic:7d"]["amount"]["used_fraction"] == pytest.approx(0.40)
