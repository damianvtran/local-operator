"""OpenRouter credits, key budget, effective budget, and consumption reporting.

Every upstream response is mocked through ``httpx.MockTransport``; the fixture
transport hard-fails any request that leaves ``https://openrouter.ai`` so a
gateway/``OPENROUTER_API_BASE`` override can never receive an OpenRouter bearer.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest

from local_operator.i18n.keys import providers_openrouter as k
from local_operator.i18n.messages import render_resolved
from local_operator.providers.auth_store import AuthStore, credential_identity
from local_operator.providers.controller import ProviderController
from local_operator.providers.usage import (
    UsageLimit,
    UsageReport,
    fetch_openrouter,
    fetch_usage,
    passive_usage_note,
    usage_health,
    usage_kinds,
    usage_report_state,
)
from local_operator.providers.usage_cache import (
    UsageCacheStore,
    report_from_dict,
    report_to_dict,
)

KEY_OAUTH = "sk-or-v1-" + "b" * 64
KEY_PASTED = "sk-or-v1-" + "c" * 64


def _client(
    key_resp: Any,
    credits_resp: Any = (200, {"data": {"total_credits": 100.0, "total_usage": 25.0}}),
    *,
    calls: list[httpx.Request] | None = None,
) -> httpx.AsyncClient:
    def respond(spec: Any, request: httpx.Request) -> httpx.Response:
        if callable(spec):
            produced = spec(request)
            assert isinstance(produced, httpx.Response)
            return produced
        if isinstance(spec, Exception):
            raise spec
        if isinstance(spec, tuple):
            status, body = spec
            if isinstance(body, (bytes, str)):
                return httpx.Response(status, content=body)
            return httpx.Response(status, json=body)
        return httpx.Response(200, json=spec)

    def handler(request: httpx.Request) -> httpx.Response:
        # Security invariant: billing endpoints NEVER follow custom chat base URLs.
        assert request.url.scheme == "https"
        assert request.url.host == "openrouter.ai"
        if calls is not None:
            calls.append(request)
        if request.url.path == "/api/v1/key":
            return respond(key_resp, request)
        if request.url.path == "/api/v1/credits":
            return respond(credits_resp, request)
        raise AssertionError(f"unexpected request path: {request.url.path}")

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _key_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "usage": 12.5,
        "usage_daily": 1.25,
        "usage_weekly": 4.5,
        "usage_monthly": 9.75,
        "limit": None,
        "limit_remaining": None,
        "limit_reset": None,
        "is_free_tier": False,
    }
    data.update(overrides)
    return {"data": data}


def _by_id(report: UsageReport) -> dict[str, UsageLimit]:
    return {limit.id: limit for limit in report.limits}


def _assert_all_numbers_finite(report: UsageReport) -> None:
    for limit in report.limits:
        for value in (limit.amount.used, limit.amount.limit, limit.amount.remaining):
            if value is not None:
                assert isinstance(value, float) and math.isfinite(value)


# ---------------------------------------------------------------------------
# Dispatch and routing security
# ---------------------------------------------------------------------------


def test_usage_kinds_openrouter_supports_both_oauth_and_api_key() -> None:
    assert usage_kinds("openrouter") == (True, True)


@pytest.mark.asyncio
async def test_dispatch_prefers_oauth_access_token_and_pins_official_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_BASE", "https://gateway.internal.example/v1")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://gateway2.internal.example/v1")
    calls: list[httpx.Request] = []
    async with _client(_key_data(), calls=calls) as client:
        report = await fetch_usage(
            client,
            "openrouter",
            api_key=KEY_PASTED,
            access_token=KEY_OAUTH,
        )
    assert report is not None and report.provider == "openrouter"
    assert calls, "expected concurrent /key and /credits calls"
    assert {c.url.path for c in calls} == {"/api/v1/key", "/api/v1/credits"}
    for request in calls:
        assert request.headers["authorization"] == f"Bearer {KEY_OAUTH}"


@pytest.mark.asyncio
async def test_dispatch_api_key_slot_resolves_bearer() -> None:
    seen_auth: list[str] = []

    def check(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers["authorization"])
        return httpx.Response(200, json=_key_data())

    async with _client(check) as client:
        report = await fetch_usage(client, "openrouter", api_key=KEY_PASTED)
    assert report is not None
    assert seen_auth == [f"Bearer {KEY_PASTED}"]


@pytest.mark.asyncio
async def test_provider_controller_per_account_passes_oauth_access_and_sets_identity(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        row_a = store.upsert_credential(
            "openrouter",
            {"type": "oauth", "access": KEY_OAUTH, "expires": None, "account_id": "user_aaa"},
        )
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        from local_operator.providers.auth_store import OAuthAccess

        access = OAuthAccess(
            access_token=KEY_OAUTH,
            credential_id=row_a.id,
            account_id="user_aaa",
            kind="oauth",
            raw={"type": "oauth", "access": KEY_OAUTH, "expires": None, "account_id": "user_aaa"},
        )
        captured: list[dict[str, Any]] = []

        async def fake_fetch_usage(client: Any, provider: str, **kwargs: Any) -> UsageReport | None:
            captured.append({"provider": provider, **kwargs})
            # Drive the real fetcher through our transport to prove end-to-end.
            async with _client(_key_data()) as inner:
                return await fetch_openrouter(
                    inner, kwargs.get("access_token") or kwargs["api_key"]
                )

        import local_operator.providers.controller as controller_mod

        monkeypatch.setattr(controller_mod, "fetch_usage", fake_fetch_usage)
        controller = ProviderController(store, login_callbacks=None)
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
        try:
            report = await controller._fetch_one(client, "openrouter", access=access)
        finally:
            await client.aclose()

        assert report is not None
        assert captured[0]["access_token"] == KEY_OAUTH
        assert report.identity == "user_aaa"
        assert credential_identity(row_a) == "user_aaa"

        # Pasted `openrouter-key` row (stored as api_key under "openrouter") -> api_key route.
        row_p = store.upsert_credential(
            "openrouter",
            {"type": "api_key", "key": KEY_PASTED, "source": "login"},
        )
        # Use the real usage dispatcher against MockTransport for these probes.
        monkeypatch.setattr(controller_mod, "fetch_usage", fetch_usage)
        seen_bearers: list[str] = []

        def mock_handler(req: httpx.Request) -> httpx.Response:
            seen_bearers.append(req.headers.get("authorization", ""))
            return httpx.Response(
                200,
                json=(
                    _key_data()
                    if req.url.path == "/api/v1/key"
                    else {"data": {"total_credits": 200.0, "total_usage": 50.0}}
                ),
            )

        api_access = OAuthAccess(
            access_token=KEY_PASTED,
            credential_id=row_p.id,
            kind="api_key",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as mock_client:
            report_p = await controller._fetch_one(mock_client, "openrouter", access=api_access)
        assert report_p is not None
        assert _by_id(report_p)["openrouter:balance"].amount.remaining == pytest.approx(150.0)
        assert seen_bearers and set(seen_bearers) == {f"Bearer {KEY_PASTED}"}

        # An OAuth access record stamps the account's identity and uses its token.
        oauth_access = OAuthAccess(
            access_token=KEY_OAUTH,
            credential_id=row_a.id,
            kind="oauth",
            account_id="user_o",
        )
        seen_bearers.clear()
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as mock_client:
            report_o = await controller._fetch_one(mock_client, "openrouter", access=oauth_access)
        assert report_o is not None and report_o.identity == "user_o"
        assert seen_bearers and set(seen_bearers) == {f"Bearer {KEY_OAUTH}"}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Credits balance, grants, budgets, and consumption semantics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unlimited_key_with_account_balance_and_consumption_detail() -> None:
    async with _client(
        _key_data(limit=None, usage=12.5, usage_daily=1.25, usage_weekly=4.5, usage_monthly=9.75),
        (200, {"data": {"total_credits": 100.5, "total_usage": 25.75}}),
    ) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None and report.notes is None
    rows = _by_id(report)

    balance = rows["openrouter:balance"]
    assert balance.label == "Credits balance"
    assert balance.window == "lifetime"
    assert balance.amount.used == pytest.approx(25.75)
    assert balance.amount.limit == pytest.approx(100.5)
    assert balance.amount.remaining == pytest.approx(74.75)
    assert balance.amount.unit == "usd"
    assert balance.detail == "$74.75 available"
    assert balance.effective_status() == "ok"

    spend = rows["openrouter:spend"]
    assert spend.label == render_resolved(k.usage_key_spend())
    assert spend.amount.used == pytest.approx(12.5)
    assert spend.amount.limit is None
    assert spend.amount.remaining is None
    assert spend.amount.fraction() is None
    assert spend.detail == "$1.25 today · $4.50 this week · $9.75 this month"

    # Healthy positive credits -> usable by preflight/quota health and report state.
    assert usage_report_state(report) == "available"
    assert usage_health(report, "anthropic/claude-opus-5.5").state == "healthy"
    assert passive_usage_note(report) in ("", None)


@pytest.mark.asyncio
async def test_grants_remainder_surfaces_without_double_counting_into_balance() -> None:
    async with _client(
        _key_data(),
        (
            200,
            {
                "data": {
                    "total_credits": 100.0,
                    "total_usage": 40.0,
                    "grant_credits": 50.0,
                    "grant_usage": 20.0,
                }
            },
        ),
    ) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None and report.notes is None
    balance = _by_id(report)["openrouter:balance"]
    # total_credits/total_usage already include grant pools in OpenRouter's
    # account ledger; adding grant_credits on top would double-count ($90 vs $60).
    assert balance.amount.remaining == pytest.approx(60.0)
    assert balance.amount.limit == pytest.approx(100.0)
    assert balance.detail is not None
    assert "$60.00 available" in balance.detail
    assert "$30.00 grant credit left" in balance.detail
    assert "$90.00" not in balance.detail


@pytest.mark.asyncio
async def test_total_credits_zero_free_only_and_zero_paid_balance_no_division_by_zero() -> None:
    # Free-only tier with $0 purchased pool and $0 usage: clean free-tier note, no $0 meter.
    async with _client(
        _key_data(is_free_tier=True, usage=0.0),
        (200, {"data": {"total_credits": 0, "total_usage": 0}}),
    ) as client:
        free_report = await fetch_openrouter(client, KEY_OAUTH)
    assert free_report is not None and free_report.notes
    assert "free" in free_report.notes.lower()
    assert "openrouter:balance" not in _by_id(free_report)
    _assert_all_numbers_finite(free_report)

    # Free-only tier with live grant credits: show grant headroom, never claim $0.
    async with _client(
        _key_data(is_free_tier=True),
        (
            200,
            {
                "data": {
                    "total_credits": 0,
                    "total_usage": 0,
                    "grant_credits": 5.0,
                    "grant_usage": 1.5,
                }
            },
        ),
    ) as c2:
        grant_report = await fetch_openrouter(c2, KEY_OAUTH)
    assert grant_report is not None
    gbal = _by_id(grant_report)["openrouter:balance"]
    assert gbal.amount.remaining == pytest.approx(3.5)
    assert gbal.amount.fraction() is None
    assert usage_health(grant_report, "m").state != "depleted"

    # Non-free tier with $0 purchased pool, no grants: explicit 0 remaining, no
    # `limit=0` denominator (`limit` stays None, explicit `used_fraction=1.0`),
    # and `usage_health` recognizes definitive exhaustion even beside other meters.
    async with _client(
        _key_data(is_free_tier=False),
        (200, {"data": {"total_credits": 0, "total_usage": 2.5}}),
    ) as c3:
        empty_report = await fetch_openrouter(c3, KEY_OAUTH)
    assert empty_report is not None and empty_report.notes is None
    ebal = _by_id(empty_report)["openrouter:balance"]
    assert ebal.amount.remaining == 0.0
    assert ebal.amount.limit is None
    assert ebal.amount.fraction() == 1.0
    assert ebal.effective_status() == "exhausted"
    assert usage_health(empty_report, "m").state == "depleted"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limit_reset,expected_window",
    [
        ("daily", "daily"),
        ("weekly", "weekly"),
        ("monthly", "monthly"),
        ("lifetime", "lifetime"),
        (None, "lifetime"),
    ],
)
async def test_key_limit_uses_limit_remaining_not_lifetime_usage(
    limit_reset: str | None, expected_window: str
) -> None:
    # Lifetime `usage` is $80 on a $50 weekly cap — using `usage` would claim >100%!
    async with _client(
        _key_data(
            usage=80.0, usage_weekly=12.0, limit=50.0, limit_remaining=38.0, limit_reset=limit_reset
        )
    ) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None and report.notes is None
    cap = _by_id(report)["openrouter:credits"]
    assert cap.label == "Key limit"
    assert cap.window == expected_window
    assert cap.amount.used == pytest.approx(12.0)  # 50 - 38, NOT 80 and not 12-weekly fallback
    assert cap.amount.limit == pytest.approx(50.0)
    assert cap.amount.remaining == pytest.approx(38.0)
    assert cap.amount.fraction() == pytest.approx(0.24)


@pytest.mark.asyncio
async def test_key_limit_without_limit_remaining_falls_back_to_window_usage() -> None:
    # With limit_remaining absent on a weekly cap, consumption comes from
    # `usage_weekly` (12.0) rather than lifetime `usage` (80.0).
    async with _client(
        _key_data(
            usage=80.0,
            usage_weekly=12.0,
            limit=50.0,
            limit_remaining=None,
            limit_reset="weekly",
        )
    ) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None
    cap = _by_id(report)["openrouter:credits"]
    assert cap.amount.used == pytest.approx(12.0)

    # Lifetime reset with limit_remaining omitted still falls back to `usage`.
    async with _client(
        _key_data(usage=80.0, limit=100.0, limit_remaining=None, limit_reset="lifetime")
    ) as client2:
        r_life = await fetch_openrouter(client2, KEY_OAUTH)
    assert r_life is not None
    assert _by_id(r_life)["openrouter:credits"].amount.used == pytest.approx(80.0)


@pytest.mark.asyncio
async def test_workspace_budget_gate_can_bind_before_account_credits_and_exhausts() -> None:
    resets_iso = "2099-10-12T00:00:00.000Z"
    expected_ms = int(datetime(2099, 10, 12, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    eb = {
        "scope": "workspace",
        "limit_usd": 50.0,
        "spend_usd": 32.5,
        "remaining_usd": 17.5,
        "reset_interval": "weekly",
        "resets_at": resets_iso,
    }
    async with _client(
        _key_data(limit=100.0, limit_remaining=90.0, limit_reset="monthly", effective_budget=eb),
        (200, {"data": {"total_credits": 1000.0, "total_usage": 100.0}}),
    ) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None
    rows = _by_id(report)
    gate = rows["openrouter:effective-budget"]
    assert gate.label == "Workspace budget"
    assert gate.amount.used == pytest.approx(32.5)
    assert gate.amount.limit == pytest.approx(50.0)
    assert gate.amount.remaining == pytest.approx(17.5)
    assert gate.window == "weekly"
    assert gate.resets_at_ms == expected_ms
    assert gate.shared is True
    # Key limit row still present alongside the tighter workspace gate.
    assert "openrouter:credits" in rows

    # Now exhaust the workspace budget ($0 left) while account still has $900 credit:
    # users must see the budget gate AND preflight/usage_health must gate requests.
    eb_exhausted = dict(eb, spend_usd=50.0, remaining_usd=0.0)
    async with _client(
        _key_data(effective_budget=eb_exhausted),
        (200, {"data": {"total_credits": 1000.0, "total_usage": 100.0}}),
    ) as c2:
        r2 = await fetch_openrouter(c2, KEY_OAUTH)
    assert r2 is not None
    gate2 = _by_id(r2)["openrouter:effective-budget"]
    assert gate2.amount.remaining == 0.0
    assert gate2.effective_status() == "exhausted"
    assert usage_health(r2, "m").state == "depleted"

    # Zero-dollar budget with limit_usd == 0 also blocks cleanly.
    async with _client(
        _key_data(effective_budget={"scope": "api_key", "limit_usd": 0.0, "remaining_usd": 0.0})
    ) as c3:
        r3 = await fetch_openrouter(c3, KEY_OAUTH)
    assert r3 is not None
    assert _by_id(r3)["openrouter:effective-budget"].label == "Key guardrail budget"
    assert usage_health(r3, "m").state == "depleted"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope,label",
    [
        ("workspace", "Workspace budget"),
        ("member", "Member budget"),
        ("workspace_default_member", "Member budget"),
        ("api_key", "Key guardrail budget"),
        ("some_future_scope", "Budget"),
    ],
)
async def test_effective_budget_scope_labels(scope: str, label: str) -> None:
    eb = {"scope": scope, "limit_usd": 20.0, "spend_usd": 5.0, "remaining_usd": 15.0}
    async with _client(_key_data(effective_budget=eb)) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None
    assert _by_id(report)["openrouter:effective-budget"].label == label


@pytest.mark.asyncio
async def test_key_limit_scope_effective_budget_not_duplicated_and_supplies_reset() -> None:
    eb = {
        "scope": "key_limit",
        "limit_usd": 40.0,
        "spend_usd": 10.0,
        "remaining_usd": 30.0,
        "reset_interval": "monthly",
        "resets_at": "2099-11-01T00:00:00Z",
    }
    async with _client(
        _key_data(limit=40.0, limit_remaining=30.0, limit_reset=None, effective_budget=eb)
    ) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None
    assert "openrouter:effective-budget" not in _by_id(report)
    cap = _by_id(report)["openrouter:credits"]
    assert cap.window == "monthly"
    assert cap.resets_at_ms is not None


# ---------------------------------------------------------------------------
# Partial-failure honesty and cache preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credits_fail",
    [
        (403, {"error": {"message": "Only management keys can perform this operation"}}),
        (401, {"error": {"message": "Unauthorized"}}),
        (500, {"error": {"message": "Internal"}}),
        httpx.ConnectError("offline"),
        httpx.ReadTimeout("slow"),
        (200, b"<html>bad gateway</html>"),
        {"data": {}},  # missing total_credits/total_usage -> never fake $0
    ],
)
async def test_credits_failure_reports_key_spend_and_honest_note_never_zero(
    credits_fail: Any,
) -> None:
    async with _client(
        _key_data(usage=15.5, usage_daily=2.0, usage_weekly=5.0, usage_monthly=10.0, limit=None),
        credits_fail,
    ) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None
    rows = _by_id(report)
    assert "openrouter:balance" not in rows
    assert rows["openrouter:spend"].amount.used == pytest.approx(15.5)
    assert rows["openrouter:spend"].detail == "$2.00 today · $5.00 this week · $10.00 this month"
    expected_note = render_resolved(k.usage_credits_unavailable())
    assert report.notes == expected_note
    assert passive_usage_note(report) == expected_note
    assert usage_report_state(report) == "available"
    # An informational spend row with no cap never gates a healthy chat.
    assert usage_health(report, "m").state in ("unknown", "healthy")


@pytest.mark.asyncio
async def test_credits_failure_with_key_limit_still_shows_limit_and_note() -> None:
    async with _client(
        _key_data(limit=100.0, limit_remaining=40.0, limit_reset="monthly"),
        (403, {"error": {"message": "forbidden"}}),
    ) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None and report.notes
    rows = _by_id(report)
    assert "openrouter:balance" not in rows
    assert rows["openrouter:credits"].amount.remaining == pytest.approx(40.0)
    # Never synthesize a $0 remaining balance row on /credits failure.
    assert all(lim.amount.remaining != 0.0 for lim in report.limits)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_failure",
    [
        (401, {"error": {"message": "User not found."}}),
        (403, {"error": {"message": "Forbidden"}}),
        (500, {"error": {"message": "Upstream"}}),
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("no network"),
        (200, b"not-json"),
        {"data": None},
        {},
    ],
)
async def test_key_failure_returns_none_and_cache_preserves_last_good(
    key_failure: Any, tmp_path
) -> None:
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    key = "test-openrouter-cache"
    now = int(time.time() * 1000)
    try:
        async with _client(
            _key_data(),
            (200, {"data": {"total_credits": 100.5, "total_usage": 25.75}}),
        ) as good_client:
            good = await fetch_openrouter(good_client, KEY_OAUTH)
        assert good is not None
        cache.set(key, "openrouter", [good], expires_at_ms=now + 60_000)

        async with _client(key_failure, (200, {"data": {"total_credits": 999}})) as bad_client:
            failed = await fetch_openrouter(bad_client, KEY_OAUTH)
        assert failed is None

        last_good = cache.write_failure(key, "openrouter")
        assert last_good is not None
        restored = _by_id(last_good[0])["openrouter:balance"]
        assert restored.amount.remaining == pytest.approx(74.75)
        assert restored.detail == "$74.75 available"
    finally:
        cache.close()


@pytest.mark.asyncio
async def test_report_wire_roundtrip_preserves_openrouter_fields_and_identities() -> None:
    async with _client(
        _key_data(limit=50.0, limit_remaining=38.0, limit_reset="weekly"),
        (200, {"data": {"total_credits": 100.0, "total_usage": 40.0}}),
    ) as client:
        r1 = await fetch_openrouter(client, KEY_OAUTH)
    assert r1 is not None
    r1.identity = "user_one"
    r1.credential_ref = "ref-a"
    r1.notes = "note"

    restored = report_from_dict(report_to_dict(r1))
    assert restored is not None
    assert restored.provider == "openrouter"
    assert restored.identity == "user_one"
    assert restored.credential_ref == "ref-a"
    assert restored.notes == "note"
    assert [limit.id for limit in restored.limits] == [limit.id for limit in r1.limits]
    for orig, rt in zip(r1.limits, restored.limits):
        assert rt.detail == orig.detail
        assert rt.window == orig.window
        assert rt.resets_at_ms == orig.resets_at_ms
        assert rt.amount.used == orig.amount.used
        assert rt.amount.limit == orig.amount.limit
        assert rt.amount.remaining == orig.amount.remaining


@pytest.mark.asyncio
async def test_bool_nan_inf_and_negative_inputs_never_fabricate_or_crash() -> None:
    raw_key = (
        b'{"data": {"usage": NaN, "usage_daily": Infinity, "usage_weekly": true, '
        b'"limit": -10, "limit_remaining": -5, "effective_budget": {"scope": "workspace", '
        b'"limit_usd": NaN, "remaining_usd": true}}}'
    )
    raw_credits = b'{"data": {"total_credits": true, "total_usage": 1.0, "grant_credits": NaN}}'
    async with _client((200, raw_key), (200, raw_credits)) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None
    _assert_all_numbers_finite(report)
    rows = _by_id(report)
    assert "openrouter:balance" not in rows
    assert "openrouter:effective-budget" not in rows
    assert "openrouter:credits" not in rows
    assert report.notes == render_resolved(k.usage_credits_unavailable())
    assert rows["openrouter:spend"].amount.used == 0.0

    raw_nan_rem = (
        b'{"data": {"usage": 12.5, "usage_weekly": 7.0, "limit": 50.0, '
        b'"limit_remaining": NaN, "limit_reset": "weekly"}}'
    )
    async with _client((200, raw_nan_rem)) as c2:
        r2 = await fetch_openrouter(c2, KEY_OAUTH)
    assert r2 is not None
    _assert_all_numbers_finite(r2)
    cap = _by_id(r2)["openrouter:credits"]
    assert cap.amount.used == pytest.approx(7.0)


@pytest.mark.asyncio
async def test_zero_credit_balance_not_masked_by_unused_key_limit() -> None:
    """A $0 account wallet blocks even when a key's own cap still has headroom."""
    async with _client(
        _key_data(limit=50.0, limit_remaining=50.0, limit_reset="monthly"),
        (200, {"data": {"total_credits": 0.0, "total_usage": 0.0}}),
    ) as client:
        report = await fetch_openrouter(client, KEY_OAUTH)
    assert report is not None
    assert _by_id(report)["openrouter:balance"].effective_status() == "exhausted"
    assert usage_health(report, "openrouter/test-model").state == "depleted"
