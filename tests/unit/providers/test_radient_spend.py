"""Radient key spend, OAuth account spend series, and run-rate isolation tests."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

from local_operator.clients.radient_attribution import radient_client_headers
from local_operator.providers.spend_run_rate import SpendRunRate
from local_operator.providers.usage import (
    UsageAmount,
    UsageLimit,
    UsageReport,
    fetch_radient_balance,
    fetch_radient_spend,
    fetch_usage,
    phone_usage_label,
    usage_health,
)
from local_operator.providers.usage_cache import report_from_dict, report_to_dict
from local_operator.tui.widgets.usage_panel import binding_limit, collect_stats

T_REF = datetime(2026, 12, 26, 15, 30, tzinfo=timezone.utc)
T0 = int(T_REF.timestamp() * 1000)
FIXTURE_RAD_A = "test-rad-key-" + "d" * 24
FIXTURE_RAD_B = "test-rad-zero-" + "e" * 24


def _series_payload(
    *,
    scope: str = "api_key",
    hourly_cost: float = 5.0,
    currency: str = "USD",
    n_buckets: int = 840,
    as_of: datetime = T_REF,
) -> dict[str, Any]:
    # Align buckets to UTC hour containing `as_of`, oldest first.
    last_start = as_of.replace(minute=0, second=0, microsecond=0)
    first_start = last_start - timedelta(hours=n_buckets - 1)
    # /me/spend/series reports the current incomplete bucket's total_cost as
    # spend-to-date (elapsed portion of the hour), not projected full-hour cost.
    elapsed_h = (as_of - last_start).total_seconds() / 3600.0
    buckets = []
    for i in range(n_buckets):
        ts = first_start + timedelta(hours=i)
        is_partial = i == n_buckets - 1
        cost = hourly_cost * elapsed_h if is_partial else hourly_cost
        buckets.append(
            {
                "timestamp": ts.isoformat().replace("+00:00", "Z"),
                "date": ts.date().isoformat(),
                "total_cost": cost,
                "total_requests": 3 if cost > 0 else 0,
                "complete": not is_partial,
            }
        )
    total = hourly_cost * n_buckets
    return {
        "msg": "Spend series retrieved",
        "result": {
            "scope": scope,
            "currency": currency,
            "rollup": "hourly",
            "window": {
                "start": first_start.isoformat().replace("+00:00", "Z"),
                "end": (last_start + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
                "as_of": as_of.isoformat().replace("+00:00", "Z"),
            },
            "totals": {"total_cost": total, "total_requests": 2520, "active_buckets": n_buckets},
            "buckets": buckets,
        },
    }


def _client(
    *,
    series_spec: Any = None,
    calls: list[httpx.Request] | None = None,
    balance: float | None = 42.5,
    billing_mode: Any = None,
    credits_status: int = 200,
) -> httpx.AsyncClient:
    if series_spec is None:
        series_spec = (200, _series_payload())

    def respond(spec: Any, request: httpx.Request) -> httpx.Response:
        if isinstance(spec, Exception):
            raise spec
        status, body = spec
        return httpx.Response(status, json=body)

    def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(request)
        # Security invariant: never follow a redirect or call any other host.
        assert request.url.host == "api.radienthq.com"
        assert request.headers.get("authorization", "").startswith("Bearer ")
        for hk, hv in radient_client_headers().items():
            assert request.headers.get(hk) == hv
        if request.url.path == "/v1/me":
            return httpx.Response(
                200, json={"result": {"account": {"tenant_id": "t_123", "id": "acct-1"}}}
            )
        if request.url.path == "/v1/tenants/t_123/billing/credits":
            if credits_status != 200:
                return httpx.Response(credits_status, json={"msg": "credits down"})
            credits: dict[str, Any] = {}
            if balance is not None:
                credits["balance"] = balance
            if billing_mode is not None:
                credits["billing_mode"] = billing_mode
            return httpx.Response(200, json={"result": credits})
        if request.url.path == "/v1/me/spend/series":
            assert request.url.params.get("rollup") == "hourly"
            assert request.url.params.get("hours") == "840"
            return respond(series_spec, request)
        raise AssertionError(f"unexpected path {request.url.path}")

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_radient_api_key_spend_row_and_key_scope_run_rate() -> None:
    calls: list[httpx.Request] = []
    async with _client(calls=calls) as client:
        report = await fetch_usage(client, "radient", api_key=FIXTURE_RAD_A)
    assert report is not None and report.provider == "radient"
    assert len(calls) == 1 and calls[0].url.path == "/v1/me/spend/series"
    assert report.limits[0].id == "radient:key-spend"
    assert report.limits[0].label == "Key spend"
    assert report.limits[0].amount.used is not None and report.limits[0].amount.used > 0
    assert report.limits[0].amount.unit == "usd"
    # Unbounded spend row must NOT paint exhausted red: fraction() is None.
    assert report.limits[0].amount.fraction() is None
    assert report.limits[0].effective_status() != "exhausted"
    assert report.limits[0].window == "30d"
    assert report.limits[0].amount.fraction() is None
    detail = report.limits[0].detail
    assert "last 30d" in detail and "last 24h" in detail and "last 7d" in detail and "$" in detail
    assert detail.index("last 24h") < detail.index("last 7d") < detail.index("last 30d")
    assert report.spend_run_rate is not None
    assert report.spend_run_rate.scope == "key"
    assert report.spend_run_rate.basis == "radient_spend_series"
    assert math.isclose(report.spend_run_rate.daily_usd, 120.0, rel_tol=0.01)
    assert math.isclose(report.spend_run_rate.monthly_usd, report.spend_run_rate.daily_usd * 30.0)
    assert report.spend_run_rate.as_of_ms == T0


@pytest.mark.asyncio
async def test_radient_oauth_shows_balance_plus_own_user_spend_not_org() -> None:
    payload = _series_payload(scope="account")
    payload["result"]["totals"]["team_cost"] = 999_999.0  # org context never used
    payload["result"]["totals"]["own_cost"] = payload["result"]["totals"]["total_cost"]
    async with _client(series_spec=(200, payload)) as client:
        report = await fetch_radient_balance(client, "jwt-oauth-token")
    assert report is not None
    ids = [lim.id for lim in report.limits]
    assert ids == ["radient:balance", "radient:user-spend"]
    assert report.limits[0].label == "Credit balance (USD)"
    assert report.limits[0].amount.remaining == 42.5
    assert report.limits[1].label == "Your spend"
    assert report.spend_run_rate is not None
    assert report.spend_run_rate.scope == "account"
    assert math.isclose(report.spend_run_rate.daily_usd, 120.0, rel_tol=0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec",
    [
        (404, {"msg": "not found"}),
        (403, {"msg": "forbidden"}),
        (500, {"msg": "boom"}),
        (302, {"msg": "redirect"}),  # follow_redirects=False -> treated as non-200
        httpx.ReadTimeout("timed out"),
        (200, _series_payload(scope="account", currency="EUR")),  # non-USD
        (200, _series_payload(scope="org")),  # org scope NEVER accepted for OAuth user row
        (200, {"result": {"scope": "account", "currency": "USD", "buckets": "not-a-list"}}),
    ],
)
async def test_radient_oauth_series_failure_keeps_balance_row_cleanly(spec: Any) -> None:
    async with _client(series_spec=spec) as client:
        report = await fetch_radient_balance(client, "jwt-token")
    assert report is not None
    assert [lim.id for lim in report.limits] == ["radient:balance"]
    assert report.limits[0].amount.remaining == 42.5
    assert report.spend_run_rate is None
    assert report.usage_unavailable is False


@pytest.mark.asyncio
async def test_radient_oauth_never_adds_user_spend_when_scope_is_api_key() -> None:
    async with _client(series_spec=(200, _series_payload(scope="api_key"))) as client:
        report = await fetch_radient_balance(client, "jwt-token")
    assert report is not None
    assert [lim.id for lim in report.limits] == ["radient:balance"]
    assert report.spend_run_rate is None


@pytest.mark.asyncio
async def test_radient_api_key_non_200_returns_none() -> None:
    for code in (401, 403, 404, 500):
        async with _client(series_spec=(code, {"msg": "no"})) as client:
            assert await fetch_usage(client, "radient", api_key="fixture-x") is None
            assert await fetch_radient_spend(client, "fixture-x") is None


@pytest.mark.asyncio
async def test_fetch_radient_spend_scope_matched_row_id_and_label() -> None:
    # MINOR-1: fetch_radient_spend invoked with an account-scoped response must
    # never paint "Key spend" next to an account-scope run-rate hint.
    account_payload = _series_payload(scope="account")
    async with _client(series_spec=(200, account_payload)) as client:
        report = await fetch_radient_spend(client, "jwt-or-token-resolved-at-account")
    assert report is not None
    assert [lim.id for lim in report.limits] == ["radient:user-spend"]
    assert report.limits[0].label == "Your spend"
    assert report.limits[0].label != "Key spend"
    assert report.limits[0].window == "30d"
    detail = report.limits[0].detail
    assert "last 30d" in detail
    assert detail.index("last 24h") < detail.index("last 7d") < detail.index("last 30d")
    assert report.spend_run_rate is not None
    assert report.spend_run_rate.scope == "account"

    key_payload = _series_payload(scope="api_key")
    async with _client(series_spec=(200, key_payload)) as client:
        key_report = await fetch_radient_spend(client, FIXTURE_RAD_A)
    assert key_report is not None
    assert [lim.id for lim in key_report.limits] == ["radient:key-spend"]
    assert key_report.limits[0].label == "Key spend"
    assert key_report.limits[0].window == "30d"
    assert key_report.spend_run_rate is not None
    assert key_report.spend_run_rate.scope == "key"


@pytest.mark.asyncio
async def test_radient_zero_spend_series_yields_honest_zero_run_rate() -> None:
    async with _client(series_spec=(200, _series_payload(hourly_cost=0.0))) as client:
        report = await fetch_radient_spend(client, FIXTURE_RAD_B)
    assert report is not None
    assert report.spend_run_rate is not None
    assert report.spend_run_rate.daily_usd == 0.0
    assert report.spend_run_rate.monthly_usd == 0.0
    assert report.limits[0].amount.used == 0.0


def test_phone_usage_label_allowlists_radient_local_labels_only() -> None:
    report = UsageReport(provider="radient", limits=[])
    for label in (
        "Credit balance (USD)",
        "Key spend",
        "Your spend",
        "Radient — metered (billed monthly)",
        "Radient — complimentary",
    ):
        lim = UsageLimit(id="radient:user-spend", label=label, amount=UsageAmount(used=1.0))
        assert phone_usage_label(report, lim) == label
    evil = UsageLimit(
        id="radient:key-spend", label="Org acct-999 secret", amount=UsageAmount(used=1.0)
    )
    assert phone_usage_label(report, evil) is None
    assert phone_usage_label(UsageReport(provider="openai", limits=[]), evil) is None


# ---------------------------------------------------------------------------
# Billing mode: postpaid / comp tenants read healthy without a balance row
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "label"),
    [
        ("postpaid", "Radient — metered (billed monthly)"),
        ("comp", "Radient — complimentary"),
    ],
)
async def test_radient_unlimited_balance_row_shape_and_healthy_verdict(
    mode: str, label: str
) -> None:
    async with _client(
        series_spec=(200, _series_payload(scope="account")), billing_mode=mode
    ) as client:
        report = await fetch_radient_balance(client, "jwt-oauth-token")
    assert report is not None
    # The USD balance row is dropped; the spend row is kept exactly as today.
    assert [lim.id for lim in report.limits] == ["radient:unlimited", "radient:user-spend"]
    row = report.limits[0]
    assert row.label == label
    assert row.paid_fallback is True
    assert row.available is True
    assert row.unlimited is True
    assert row.tier == ""
    assert row.shared is True
    assert row.amount.fraction() is None
    assert row.amount.remaining is None
    assert row.paid_usable() is True
    assert usage_health(report, "gpt-5").state == "healthy"
    assert report.limits[1].label == "Your spend"
    assert report.spend_run_rate is not None
    # The cached path round-trips the unlimited row unchanged.
    cached = report_from_dict(report_to_dict(report))
    assert cached is not None
    assert usage_health(cached, "gpt-5").state == "healthy"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["prepaid", "POSTPAID", "Compa", "enterprise", True, 3, ["comp"]])
async def test_radient_unknown_or_prepaid_mode_keeps_the_prepaid_balance_row(mode: Any) -> None:
    """Fail-safe: only the exact unlimited modes bypass the balance row."""
    async with _client(billing_mode=mode) as client:
        report = await fetch_radient_balance(client, "jwt-oauth-token")
    assert report is not None
    assert report.limits[0].id == "radient:balance"
    assert report.limits[0].label == "Credit balance (USD)"
    assert report.limits[0].amount.remaining == 42.5
    assert report.limits[0].unlimited is False
    assert report.limits[0].paid_fallback is False


@pytest.mark.asyncio
async def test_radient_unlimited_keeps_the_unlimited_row_when_the_spend_series_fails() -> None:
    async with _client(series_spec=(500, {"msg": "boom"}), billing_mode="postpaid") as client:
        report = await fetch_radient_balance(client, "jwt-oauth-token")
    assert report is not None
    assert [lim.id for lim in report.limits] == ["radient:unlimited"]
    assert report.spend_run_rate is None
    assert usage_health(report, "gpt-5").state == "healthy"


@pytest.mark.asyncio
async def test_radient_prepaid_without_a_readable_balance_returns_none() -> None:
    async with _client(credits_status=500) as client:
        assert await fetch_radient_balance(client, "jwt-oauth-token") is None
    async with _client(balance=None) as client:
        assert await fetch_radient_balance(client, "jwt-oauth-token") is None
    # An unlimited tenant needs no balance figure: the mode alone is a report.
    async with _client(balance=None, billing_mode="comp") as client:
        report = await fetch_radient_balance(client, "jwt-oauth-token")
    assert report is not None
    assert [lim.id for lim in report.limits] == ["radient:unlimited"]
    assert usage_health(report, "gpt-5").state == "healthy"


def test_spend_run_rate_and_rows_never_change_usage_health_or_binding() -> None:
    base = UsageReport(
        provider="radient",
        limits=[
            UsageLimit(
                id="radient:balance",
                label="Credit balance (USD)",
                amount=UsageAmount(remaining=42.5),
                status="ok",
                shared=True,
            )
        ],
    )
    rt_report = report_from_dict(
        report_to_dict(
            UsageReport(
                provider="radient",
                spend_run_rate=SpendRunRate(
                    80.0, 2400.0, "account", "radient_spend_series", 10.0, T0
                ),
            )
        )
    )
    assert rt_report is not None
    enriched = UsageReport(
        provider="radient",
        limits=[
            base.limits[0],
            UsageLimit(
                id="radient:user-spend",
                label="Your spend",
                amount=UsageAmount(used=1200.0, unit="usd"),
                window="lifetime",
                detail="$5.00 last 24h · $35.00 last 7d",
            ),
        ],
        spend_run_rate=rt_report.spend_run_rate,
    )
    assert usage_health(base, "gpt-5").state == usage_health(enriched, "gpt-5").state
    assert (
        usage_health(base, "gpt-5").remaining_fraction
        == usage_health(enriched, "gpt-5").remaining_fraction
    )
    assert binding_limit(base) == binding_limit(enriched)
    # Spend rows with status="unknown" and a number are counted the same way
    # OpenRouter's informational "Key spend" row is (one reported number, never
    # an exhausted/warning window), and spend_run_rate itself adds nothing.
    with_rate = report_from_dict({**report_to_dict(enriched)})
    without_rate = UsageReport(provider="radient", limits=list(enriched.limits))
    assert collect_stats([with_rate]) == collect_stats([without_rate])
