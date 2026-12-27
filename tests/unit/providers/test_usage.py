"""Unit tests for the provider usage-quota fetchers and the ProviderController.

The fetchers are tested against canned HTTP responses (httpx MockTransport) so
the parsing contract is pinned without any live network. ``fetch_usage`` and
``usage_supported`` are the public dispatch surface; each provider's parser is
exercised through it.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from local_operator.providers.usage import (
    ResetConsumeResult,
    UsageAmount,
    UsageLimit,
    UsageReport,
    consume_openai_reset_credit,
    fetch_usage,
    usage_health,
    usage_supported,
)


def _client_for(payload, status: int = 200) -> httpx.AsyncClient:
    """An httpx async client that returns a canned JSON body."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _recording_client(payload, status: int = 200) -> tuple[httpx.AsyncClient, list[str]]:
    """``(client, urls)`` — the same canned body, plus every URL it was asked for.

    The URL is the contract for a region-derived endpoint: the parsed body looks
    identical whichever host answered it.
    """
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), urls


def _capture_client(payload, status: int = 200) -> tuple[httpx.AsyncClient, list[httpx.Request]]:
    """``(client, requests)`` — a canned body plus every request it was sent.

    POSTs are inspected for their METHOD, URL, headers and body, because those
    are the whole contract of the consume endpoint: the body it sends is a
    spend request, so a field added or dropped there is not cosmetic.
    """
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "patch,spend,expected",
    [
        ({}, {"reached": False, "individual_limit": None}, "healthy"),
        ({"has_credits": False}, {"reached": False}, "depleted"),
        ({"has_credits": False, "unlimited": True}, {"reached": False}, "depleted"),
        ({"has_credits": "true"}, {"reached": False}, "depleted"),
        ({"unlimited": "false"}, {"reached": False}, "depleted"),
        ({"overage_limit_reached": None}, {"reached": False}, "depleted"),
        ({"unlimited": True, "overage_limit_reached": True}, {"reached": False}, "depleted"),
        ({"overage_limit_reached": True}, {"reached": False}, "depleted"),
        ({}, {"reached": True}, "depleted"),
        ({}, None, "depleted"),
        ({}, {}, "depleted"),
        ({}, {"reached": "false"}, "depleted"),
        ({"balance": "0"}, {"reached": False}, "depleted"),
        ({"balance": "bad"}, {"reached": False}, "depleted"),
        ({"balance": "NaN"}, {"reached": False}, "depleted"),
        ({"balance": True}, {"reached": False}, "depleted"),
        ({"unlimited": True, "balance": "0"}, {"reached": False}, "healthy"),
    ],
)
async def test_openai_payable_credits_health(patch, spend, expected, monkeypatch) -> None:
    monkeypatch.setenv("LOP_LANG", "en")
    # Exact sanitized WHAM shape relayed from Aida's read-only live probe.
    payload = {
        "rate_limit": {
            "allowed": False,
            "limit_reached": True,
            "primary_window": {"used_percent": 100, "limit_window_seconds": 18000},
        },
        "credits": {
            "has_credits": True,
            "unlimited": False,
            "overage_limit_reached": False,
            "balance": "61899.9587700000",
            "approx_local_messages": [100],
            "approx_cloud_messages": [200],
            **patch,
        },
        "spend_control": spend,
        "rate_limit_reset_credits": {"available_count": 0, "applicable_available_count": 0},
    }
    async with _client_for(payload) as client:
        report = await fetch_usage(client, "openai", access_token="synthetic-oauth")
    assert report is not None
    health = usage_health(report, "gpt-5.3-codex", reserve_percent=99)
    assert health.state == expected
    if expected == "healthy":
        assert health.remaining_fraction is None
        credit = next(row for row in report.limits if row.id == "openai:credits")
        assert credit.amount.unit == "credits"
        assert credit.amount.limit is None and credit.amount.used is None
        assert credit.amount.fraction() is None
        assert credit.amount.remaining == pytest.approx(float(payload["credits"]["balance"]))
        # Single-element lists are point estimates; unlimited suppresses counts.
        if payload["credits"]["unlimited"]:
            assert credit.detail == "" and credit.detail_hint == ""
        else:
            assert credit.detail == "~100 local messages · ~200 cloud tasks"
            assert "extra credits" in credit.detail_hint


async def _openai_credit_row(monkeypatch, credits_patch: dict[str, Any]):
    monkeypatch.setenv("LOP_LANG", "en")
    payload = {
        "rate_limit": {
            "allowed": False,
            "limit_reached": True,
            "primary_window": {"used_percent": 100, "limit_window_seconds": 18000},
        },
        "credits": {
            "has_credits": True,
            "unlimited": False,
            "overage_limit_reached": False,
            "balance": "62500",
            **credits_patch,
        },
        "spend_control": {"reached": False, "individual_limit": None},
        "rate_limit_reset_credits": {"available_count": 0, "applicable_available_count": 0},
    }
    async with _client_for(payload) as client:
        report = await fetch_usage(client, "openai", access_token="synthetic-oauth")
    assert report is not None
    credit = next(row for row in report.limits if row.id == "openai:credits")
    return credit, report


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credits_patch,expected_detail,expect_hint,expected_health",
    [
        # Zero capacity conveys nothing: the operator's "0/0" case vanishes.
        (
            {"balance": "0", "approx_local_messages": [0, 0], "approx_cloud_messages": [0, 0]},
            "",
            False,
            "depleted",
        ),
        ({"approx_local_messages": [0], "approx_cloud_messages": [0]}, "", False, "healthy"),
        # A zero bound in only ONE scope suppresses just that scope's estimate.
        (
            {"approx_local_messages": [0, 0], "approx_cloud_messages": [1200, 3000]},
            "~1,200–3,000 cloud tasks",
            True,
            "healthy",
        ),
        (
            {"approx_local_messages": [0], "approx_cloud_messages": [1200, 3000]},
            "~1,200–3,000 cloud tasks",
            True,
            "healthy",
        ),
        # Single-element [count] lists (existing probe shape) use point keys.
        (
            {"approx_local_messages": [100], "approx_cloud_messages": [200]},
            "~100 local messages · ~200 cloud tasks",
            True,
            "healthy",
        ),
        # Real WHAM fixture: [low, high] min–max message-buying range, not used/limit.
        (
            {"approx_local_messages": [15625, 81250], "approx_cloud_messages": [1200, 3000]},
            "~15,625–81,250 local messages · ~1,200–3,000 cloud tasks",
            True,
            "healthy",
        ),
        # Equal endpoints collapse to a point estimate (no dash); reversed sort ascending.
        (
            {"approx_local_messages": [50, 50], "approx_cloud_messages": [7, 7]},
            "~50 local messages · ~7 cloud tasks",
            True,
            "healthy",
        ),
        (
            {"approx_local_messages": [81250, 15625], "approx_cloud_messages": [3000, 1200]},
            "~15,625–81,250 local messages · ~1,200–3,000 cloud tasks",
            True,
            "healthy",
        ),
        # Unlimited-credit accounts never show message-count estimates.
        (
            {
                "unlimited": True,
                "approx_local_messages": [15625, 81250],
                "approx_cloud_messages": [1200, 3000],
            },
            "",
            False,
            "healthy",
        ),
        # Malformed / hostile wire shapes never leak into display text.
        (
            {"approx_local_messages": [True, 5], "approx_cloud_messages": ["100", 200]},
            "",
            False,
            "healthy",
        ),
        (
            {"approx_local_messages": [10.5, 20], "approx_cloud_messages": [-1, 5]},
            "",
            False,
            "healthy",
        ),
        (
            {"approx_local_messages": [10, 20, 30], "approx_cloud_messages": "1200"},
            "",
            False,
            "healthy",
        ),
        (
            {"approx_local_messages": [10, 20, 30], "approx_cloud_messages": None},
            "",
            False,
            "healthy",
        ),
        ({}, "", False, "healthy"),
    ],
)
async def test_openai_credit_estimates_detail_and_hint(
    monkeypatch, credits_patch, expected_detail, expect_hint, expected_health
) -> None:
    credit, report = await _openai_credit_row(monkeypatch, credits_patch)
    assert credit.detail == expected_detail
    assert (credit.detail_hint != "") is expect_hint
    if expect_hint:
        assert "extra credits" in credit.detail_hint
        assert "Codex" in credit.detail_hint
    assert "/" not in credit.detail

    # Display copy/hint never changes routing, eligibility or quota health.
    assert credit.amount.unit == "credits"
    assert credit.amount.remaining == pytest.approx(
        62500.0 if "balance" not in credits_patch else float(credits_patch["balance"])
    )
    assert credit.paid_fallback is True
    assert credit.available is True
    assert credit.unlimited is (credits_patch.get("unlimited", False) is True)
    assert usage_health(report, "gpt-5.3-codex", reserve_percent=99).state == expected_health


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "plan_used,paid_used,expected",
    [(25, 100, "healthy"), (100, 25, "healthy"), (100, 95, "reserve"), (100, 100, "depleted")],
)
async def test_anthropic_plan_or_paid_headroom(plan_used, paid_used, expected) -> None:
    payload = {
        "five_hour": {"utilization": plan_used},
        "spend": {
            "enabled": True,
            "used": {"amount_minor": paid_used * 100, "exponent": 2, "currency": "USD"},
            "limit": {"amount_minor": 10000, "exponent": 2, "currency": "USD"},
        },
    }
    async with _client_for(payload) as client:
        report = await fetch_usage(client, "anthropic", access_token="synthetic-oauth")
    assert report is not None
    assert usage_health(report, "claude-opus-5").state == expected


@pytest.mark.parametrize("supersedes,expected", [(False, "depleted"), (True, "healthy")])
def test_paid_scope_retains_model_caps(supersedes, expected) -> None:
    report = UsageReport(
        provider="openai",
        limits=[
            UsageLimit("plan", "Plan", UsageAmount(used_fraction=1), shared=True),
            UsageLimit("spark", "Spark", UsageAmount(used_fraction=1), tier="spark"),
            UsageLimit(
                "paid",
                "Credits",
                UsageAmount(remaining=10, unit="credits"),
                paid_fallback=True,
                available=True,
                supersedes_tiers=supersedes,
            ),
        ],
    )
    assert usage_health(report, "gpt-spark").state == expected
    assert usage_health(report, "gpt-codex").state == "healthy"


@pytest.mark.parametrize("section", ["spend", "extra_usage"])
@pytest.mark.parametrize("cap,expected", [(None, "healthy"), (-1, "depleted"), ("bad", "depleted")])
@pytest.mark.asyncio
async def test_anthropic_uncapped_requires_explicit_null(section, cap, expected) -> None:
    if section == "spend":
        meter = {
            "enabled": True,
            "used": {"amount_minor": 100, "exponent": 2, "currency": "USD"},
            "limit": cap,
        }
    else:
        meter = {"is_enabled": True, "used_credits": 1, "monthly_limit": cap}
    async with _client_for({"five_hour": {"utilization": 100}, section: meter}) as client:
        report = await fetch_usage(client, "anthropic", access_token="synthetic")
    assert report is not None
    assert usage_health(report, "claude-opus").state == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "plan,paid,expected", [(100, 10, "healthy"), (25, 100, "healthy"), (100, 100, "depleted")]
)
async def test_xai_on_demand_is_alternative(plan, paid, expected) -> None:
    async with _client_for(
        {
            "config": {
                "creditUsagePercent": plan,
                "onDemandCap": {"val": 100},
                "onDemandUsed": {"val": paid},
            }
        }
    ) as client:
        report = await fetch_usage(client, "xai", access_token="synthetic")
    assert report is not None
    assert usage_health(report, "grok-4").state == expected


@pytest.mark.asyncio
async def test_xai_monthly_response_owns_its_on_demand_meter() -> None:
    def handler(request):
        config: dict[str, Any] = {"isUnifiedBillingUser": True}
        if not request.url.query:
            config.update(
                monthlyLimit={"val": 100},
                used={"val": 100},
                onDemandCap={"val": 100},
                onDemandUsed={"val": 10},
            )
        return httpx.Response(200, json={"config": config})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await fetch_usage(client, "xai", access_token="synthetic")
    assert report is not None
    assert usage_health(report, "grok-4").state == "healthy"


@pytest.mark.asyncio
async def test_anthropic_legacy_extra_usage_converts_both_minor_amounts() -> None:
    async with _client_for(
        {
            "five_hour": {"utilization": 100},
            "extra_usage": {
                "is_enabled": True,
                "used_credits": 1250,
                "monthly_limit": 10000,
                "decimal_places": 2,
            },
        }
    ) as client:
        report = await fetch_usage(client, "anthropic", access_token="synthetic")
    assert report is not None
    paid = next(limit for limit in report.limits if limit.paid_fallback)
    assert paid.amount.used == 12.5 and paid.amount.limit == 100
    assert usage_health(report, "claude-opus").state == "healthy"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meter",
    [
        {"is_enabled": True, "used_credits": True, "monthly_limit": None},
        {"is_enabled": True, "used_credits": 1, "monthly_limit": True},
        {"is_enabled": True, "used_credits": -1, "monthly_limit": None},
        {"is_enabled": True, "used_credits": 1, "monthly_limit": None, "decimal_places": 309},
    ],
)
async def test_anthropic_malformed_paid_meter_does_not_unlock(meter) -> None:
    async with _client_for({"five_hour": {"utilization": 100}, "extra_usage": meter}) as client:
        report = await fetch_usage(client, "anthropic", access_token="synthetic")
    assert report is not None
    assert usage_health(report, "claude-opus").state == "depleted"


def test_num_never_yields_a_value_that_crashes_downstream() -> None:
    """``_num`` is the single coercion boundary all nine fetchers share, so its
    contract is what keeps "a quota fetcher never raises" true for fields nobody
    has thought of yet.

    Pinned at this level rather than only through one provider because the
    guarantee is module-wide: a caller is entitled to assume anything `_num`
    returns can be compared, formatted, and passed to ``int()``. ``json.loads``
    accepts bare ``NaN``/``Infinity``, and an integer literal can exceed float
    range (``10**400`` parses, then raises ``OverflowError`` on conversion) —
    all of which must become ``None`` rather than a value that detonates later.
    """
    from local_operator.providers.usage import _num

    # Unusable inputs become None...
    for bad in (
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        -(10**400),
        "abc",
        "",
        None,
        [],
        {},
        object(),
    ):
        assert _num(bad) is None, bad

    # ...and everything returned survives the operations callers perform on it:
    # `int()` (which is what raised before), formatting, and comparison. NaN
    # would pass an `int()` check by raising, so the finiteness is asserted
    # directly rather than implied by an always-true comparison.
    for good, expected in (
        (0, 0.0),
        (-5, -5.0),
        (3.14, 3.14),
        ("42", 42.0),
        ("3.5", 3.5),
        (1787009983644, 1787009983644.0),
        (10**15, 1e15),
    ):
        value = _num(good)
        assert value == expected
        assert math.isfinite(value)  # type: ignore[arg-type]
        assert isinstance(int(value), int)  # type: ignore[arg-type]

    assert _num(None, 7.0) == 7.0


def test_usage_health_shared_window_reaches_reserve() -> None:
    report = UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:7d",
                label="7 day",
                amount=UsageAmount(used_fraction=0.95),
                shared=True,
                resets_at_ms=20_000,
            )
        ],
    )
    health = usage_health(report, "claude-opus-5", reserve_percent=10, now_ms=10_000)
    assert health.state == "reserve"
    assert health.scope == "account"
    assert health.remaining_fraction == pytest.approx(0.05)
    assert health.reset_after_ms == 10_000


def test_usage_health_exact_zero_balance_is_depleted_without_a_total() -> None:
    """An absolute zero is exhaustion even when percentage is unknowable.

    Moonshot/Kimi's API-key endpoint reports only ``available_balance``. A
    positive balance remains unknown because no denominator exists, but exact
    zero must let fallback selection skip the empty provider (review F3)."""
    zero = UsageReport(
        provider="kimi",
        limits=[
            UsageLimit(
                id="kimi:balance",
                label="Balance (USD)",
                amount=UsageAmount(remaining=0.0, unit="usd"),
                window="lifetime",
            )
        ],
    )
    positive = UsageReport(
        provider="kimi",
        limits=[
            UsageLimit(
                id="kimi:balance",
                label="Balance (USD)",
                amount=UsageAmount(remaining=10.0, unit="usd"),
                window="lifetime",
            )
        ],
    )

    mixed = UsageReport(
        provider="deepseek",
        limits=[
            UsageLimit(
                id="deepseek:balance:usd",
                label="Balance (USD)",
                amount=UsageAmount(remaining=0.0, unit="usd"),
                window="lifetime",
            ),
            UsageLimit(
                id="deepseek:balance:cny",
                label="Balance (CNY)",
                amount=UsageAmount(remaining=10.0, unit="unknown"),
                window="lifetime",
            ),
        ],
    )

    health = usage_health(zero, "k3")
    assert health.state == "depleted"
    assert health.scope == "account"
    assert health.remaining_fraction == 0.0
    assert usage_health(positive, "k3").state == "unknown"
    assert usage_health(mixed, "deepseek-chat").state == "unknown"


def test_balance_only_branch_verdicts_survive_the_f9_cleanup() -> None:
    """The exact-zero-vs-unknown boundary is deliberate; pin every side of it.

    Review F9/F10 dropped a redundant ``remaining is not None`` guard and a
    bare alias from this branch. The semantics around them are NOT redundant:
    F3 says a positive balance stays unknown (no denominator to divide by) and
    F6 says one empty wallet beside a funded one stays unknown too. This
    enumerates the branch's inputs so a future readability pass cannot quietly
    move the boundary — negative balances count as non-positive (a debt is not
    headroom), a row with no ``remaining`` at all is not a balance row, and the
    depleted verdict's derived fields come from the zeroed rows.
    """

    def _balance(remaining: float | None, *, shared: bool = True, tier: str = "") -> UsageLimit:
        return UsageLimit(
            id=f"p:balance:{remaining}:{tier}",
            label=f"Balance {remaining}",
            amount=UsageAmount(remaining=remaining, unit="usd"),
            window="lifetime",
            shared=shared,
            tier=tier,
            resets_at_ms=20_000,
        )

    def _health(*limits: UsageLimit, model: str = "deepseek-chat"):
        return usage_health(
            UsageReport(provider="deepseek", limits=list(limits)),
            model,
            reserve_percent=10,
            now_ms=10_000,
        )

    # No balance row at all (nothing measurable, nothing to zero out).
    assert _health().state == "unknown"
    assert _health(_balance(None)).state == "unknown"
    # Every balance zeroed: definitive exhaustion despite the missing total.
    assert _health(_balance(0.0)).state == "depleted"
    assert _health(_balance(0.0), _balance(0.0)).state == "depleted"
    # A negative balance is not headroom, so it does not rescue the account.
    assert _health(_balance(-5.0)).state == "depleted"
    assert _health(_balance(0.0), _balance(-5.0)).state == "depleted"
    # Any positive balance anywhere keeps the whole report unknown (F3/F6).
    assert _health(_balance(10.0)).state == "unknown"
    assert _health(_balance(0.0), _balance(10.0)).state == "unknown"
    assert _health(_balance(-5.0), _balance(10.0)).state == "unknown"
    # A row with no ``remaining`` is not a balance row: it neither zeroes the
    # account nor rescues it, so the zeroed rows beside it still decide.
    assert _health(_balance(0.0), _balance(None)).state == "depleted"
    assert _health(_balance(10.0), _balance(None)).state == "unknown"

    # The depleted verdict's derived fields are built from the zeroed rows.
    depleted = _health(_balance(0.0), _balance(0.0))
    assert depleted.remaining_fraction == 0.0
    assert depleted.scope == "account"
    assert depleted.reset_after_ms == 10_000
    assert depleted.binding_labels == ("Balance 0.0", "Balance 0.0")

    # Tier-only zeroed rows bind ONE model family, not the account.
    tier_only = _health(_balance(0.0, shared=False, tier="fable"), model="claude-fable-5")
    assert tier_only.state == "depleted"
    assert tier_only.scope == "model"
    assert tier_only.binding_families == ("fable",)


def test_usage_health_depleted_reset_ignores_windows_merely_in_reserve() -> None:
    """The depleted horizon counts only fully-spent windows.

    ``reset_after_ms`` on a depleted verdict feeds a credential block of that
    length, so it must answer "when is the SPENT window back". Computing it
    over every binding window let a seven-day window sitting at 91 % stretch a
    two-hour 5h-window block out to five days — a days-long outage written
    against an account that was usable again the same afternoon."""
    report = UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used_fraction=1.0),
                shared=True,
                resets_at_ms=2 * 3_600_000,
            ),
            UsageLimit(
                id="anthropic:7d",
                label="7 day",
                amount=UsageAmount(used_fraction=0.91),
                shared=True,
                resets_at_ms=5 * 86_400_000,
            ),
        ],
    )
    health = usage_health(report, "claude-opus-5", reserve_percent=10, now_ms=0)
    assert health.state == "depleted"
    assert health.scope == "account"
    assert health.reset_after_ms == 2 * 3_600_000


def test_usage_health_depleted_reset_keys_to_soonest_spent_window() -> None:
    """With SEVERAL fully-spent windows the block keys to the earliest reset.

    A depleted account is usable again the moment ANY spent binding window
    reopens (a request needs only one window with headroom), so the honest
    "try again at" is the SOONEST reset among the fully-spent windows, not the
    latest. Keying to the latest (the old ``max``) pinned a two-hour block to
    the 7-day window's five-day reset. This is the new-behaviour twin of
    ``test_usage_health_depleted_reset_ignores_windows_merely_in_reserve``:
    that test keeps passing because its 7d window sits at 91% (not spent), so
    its depleted horizon has one member and min==max; here BOTH windows are
    spent, so the direction is observable."""
    report = UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:5h",
                label="5 hour",
                amount=UsageAmount(used_fraction=1.0),
                shared=True,
                resets_at_ms=2 * 3_600_000,
            ),
            UsageLimit(
                id="anthropic:7d",
                label="7 day",
                amount=UsageAmount(used_fraction=1.0),
                shared=True,
                resets_at_ms=5 * 86_400_000,
            ),
        ],
    )
    health = usage_health(report, "claude-opus-5", reserve_percent=10, now_ms=0)
    assert health.state == "depleted"
    # The SOONEST reset (5-hour window), not the weekly.
    assert health.reset_after_ms == 2 * 3_600_000


def test_usage_health_balance_only_depleted_keys_to_soonest() -> None:
    """The balance-only (Kimi/DeepSeek) depleted path keys to the soonest reset.

    Two zeroed balance windows with different resets: the account reopens at
    the earliest of them, so ``reset_after_ms`` is the sooner reset. Covers the
    ``max``->``min`` change on the balance-only branch, which is always a
    depleted verdict."""
    report = UsageReport(
        provider="deepseek",
        limits=[
            UsageLimit(
                id="deepseek:usd",
                label="USD",
                amount=UsageAmount(remaining=0.0, unit="usd"),
                shared=True,
                resets_at_ms=3 * 3_600_000,
            ),
            UsageLimit(
                id="deepseek:cny",
                label="CNY",
                amount=UsageAmount(remaining=0.0, unit="cny"),
                shared=True,
                resets_at_ms=9 * 3_600_000,
            ),
        ],
    )
    health = usage_health(report, "deepseek-chat", reserve_percent=10, now_ms=0)
    assert health.state == "depleted"
    # The SOONEST reset (3-hour window), not the 9-hour one.
    assert health.reset_after_ms == 3 * 3_600_000


def test_usage_health_ignores_unrelated_model_tier() -> None:
    report = UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:sonnet",
                label="Sonnet",
                amount=UsageAmount(used_fraction=1.0),
                tier="sonnet",
            ),
            UsageLimit(
                id="anthropic:shared",
                label="Shared",
                amount=UsageAmount(used_fraction=0.2),
                shared=True,
            ),
        ],
    )
    assert usage_health(report, "claude-opus-5").state == "healthy"


def test_usage_health_enabled_extra_credit_supersedes_included_plan() -> None:
    report = UsageReport(
        provider="anthropic",
        limits=[
            UsageLimit(
                id="anthropic:7d",
                label="7 day",
                amount=UsageAmount(used_fraction=1.0),
                shared=True,
            ),
            UsageLimit(
                id="anthropic:extra",
                label="Extra usage",
                amount=UsageAmount(used=25, limit=100),
                paid_fallback=True,
                available=True,
                supersedes_tiers=True,
            ),
        ],
    )
    health = usage_health(report, "claude-opus-5")
    assert health.state == "healthy"
    assert health.remaining_fraction == pytest.approx(0.75)


@pytest.mark.asyncio
async def test_openrouter_credits_parse() -> None:
    payload = {"data": {"usage": 12.5, "limit": 100.0, "is_free_tier": False}}
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "openrouter", api_key="sk-or-test")
    assert report is not None
    by_id = {limit.id: limit for limit in report.limits}
    limit = by_id["openrouter:credits"]
    assert limit.amount.used == pytest.approx(12.5)
    assert limit.amount.limit == pytest.approx(100.0)
    assert limit.amount.fraction() == pytest.approx(0.125)
    assert limit.effective_status() == "ok"
    assert by_id["openrouter:spend"].amount.used == pytest.approx(12.5)


@pytest.mark.asyncio
async def test_openrouter_free_tier_has_no_budget() -> None:
    payload = {"data": {"usage": 0.0, "limit": 0.0, "is_free_tier": True}}
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "openrouter", api_key="sk-or-test")
    assert report is not None
    assert report.limits == []  # no fabricated 0/0 budget
    assert report.notes is not None and "free" in report.notes


@pytest.mark.asyncio
async def test_openrouter_no_limit_reports_spend_only() -> None:
    payload = {"data": {"usage": 519.7, "limit": 0.0, "is_free_tier": False}}
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "openrouter", api_key="sk-or-test")
    assert report is not None
    limit = report.limits[0]
    assert limit.amount.used == pytest.approx(519.7)
    assert limit.amount.limit is None
    assert limit.amount.fraction() is None  # no limit -> unmeasurable
    assert limit.effective_status() == "unknown"


@pytest.mark.asyncio
async def test_kimi_api_key_reaches_the_balance_endpoint_the_key_belongs_to() -> None:
    """The widest gap this module had: the registry stores `KIMI_API_KEY` while the
    only Kimi fetcher wanted an OAuth token, so an API-key user was told Kimi
    reports quota and got an empty table forever.

    And the host has to be the one the key is FOR. Moonshot mainland
    (`api.moonshot.cn`) and international (`api.moonshot.ai`) are separate
    platforms with separate accounts and separate keys, so a balance call to the
    other region 401s on the only key the user can hold — reinstating the empty
    table this fetcher exists to remove. The registry configures `kimi` for
    `https://api.moonshot.cn/v1`, so that is where the request must go.
    """
    payload = {
        "data": {"available_balance": 70.0, "voucher_balance": 20.0, "cash_balance": 50.0},
    }
    client, urls = _recording_client(payload)
    async with client:
        report = await fetch_usage(client, "kimi", api_key="sk-moonshot")
    assert urls == ["https://api.moonshot.cn/v1/users/me/balance"]
    assert report is not None
    limit = report.limits[0]
    assert limit.id == "kimi:balance"
    assert limit.amount.remaining == pytest.approx(70.0)
    # A mainland balance is CNY. `usd` here would overstate it ~7x, so the unit is
    # left unlabelled and the currency rides in the label, as DeepSeek does.
    assert limit.amount.unit == "unknown"
    assert limit.label == "Balance (CNY)"
    assert report.notes == "voucher ¥20.00 + cash ¥50.00"


@pytest.mark.asyncio
async def test_the_international_moonshot_region_reports_dollars() -> None:
    """Same payload, same parser, different platform: `api.moonshot.ai` accounts
    are billed in USD and the response carries no currency field, so the host is
    the only thing that says which."""
    from local_operator.providers.usage import fetch_moonshot_balance

    payload = {
        "data": {"available_balance": 12.5, "voucher_balance": 2.5, "cash_balance": 10.0},
    }
    client, urls = _recording_client(payload)
    async with client:
        report = await fetch_moonshot_balance(
            client, "sk-moonshot", base_url="https://api.moonshot.ai/v1"
        )
    assert urls == ["https://api.moonshot.ai/v1/users/me/balance"]
    assert report is not None
    limit = report.limits[0]
    assert limit.amount.unit == "usd"
    assert limit.label == "Balance (USD)"
    assert report.notes == "voucher $2.50 + cash $10.00"


def test_the_balance_endpoint_follows_the_configured_base_url() -> None:
    """Not a hardcoded host: change the provider's base_url and the balance call
    follows it, because the key that reaches the chat API is the key that reaches
    the balance."""
    from local_operator.providers.usage import moonshot_balance_target

    assert moonshot_balance_target("https://api.moonshot.cn/v1") == (
        "https://api.moonshot.cn/v1/users/me/balance",
        "unknown",
        "¥",
    )
    assert moonshot_balance_target("https://api.moonshot.ai/v1/") == (
        "https://api.moonshot.ai/v1/users/me/balance",
        "usd",
        "$",
    )
    # Default = whatever the registry configures, which is the mainland host.
    from local_operator.providers.registry import get_provider_definition

    configured = get_provider_definition("kimi")
    assert configured is not None and configured.base_url is not None
    assert moonshot_balance_target()[0].startswith(configured.base_url)


@pytest.mark.asyncio
async def test_an_oauth_token_still_wins_where_both_routes_exist() -> None:
    """For a provider with both, the OAuth route reports the SUBSCRIPTION the user
    is actually spending; the balance a subscription user never draws down is the
    less useful answer."""
    payload = {"data": {"limits": [{"name": "coding", "used": 1, "limit": 10}]}}
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "kimi", api_key="sk-moonshot", access_token="tok")
    assert report is not None
    assert all(lim.id != "kimi:balance" for lim in report.limits), report.limits


@pytest.mark.asyncio
async def test_deepseek_reports_a_balance_per_currency() -> None:
    """A CNY balance rendered as USD would be wrong by roughly a factor of seven,
    so the currency is part of the id and only USD claims the dollar unit."""
    payload = {
        "is_available": True,
        "balance_infos": [
            {"currency": "CNY", "total_balance": "70.00"},
            {"currency": "USD", "total_balance": "9.85"},
        ],
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    ids = [lim.id for lim in report.limits]
    assert ids == ["deepseek:balance:cny", "deepseek:balance:usd"]
    units = {lim.id: lim.amount.unit for lim in report.limits}
    assert units["deepseek:balance:cny"] == "unknown"
    assert units["deepseek:balance:usd"] == "usd"


#: The SHAPE is DeepSeek's documented `/user/balance` schema and matches the
#: live endpoint; the AMOUNTS are synthetic round numbers. The real figures are
#: the operator's private account balance and are deliberately not committed.
_DEEPSEEK_BALANCE_BODY = {
    "is_available": True,
    "balance_infos": [
        {
            "currency": "CNY",
            "total_balance": "863.00",
            "granted_balance": "63.00",
            "topped_up_balance": "800.00",
        },
        {
            "currency": "USD",
            "total_balance": "120.00",
            "granted_balance": "20.00",
            "topped_up_balance": "100.00",
        },
    ],
}


@pytest.mark.asyncio
async def test_deepseek_carries_the_granted_paid_split_per_currency() -> None:
    """Granted credit EXPIRES, so a total alone overstates durable balance. The
    currency rides on each number because the amount itself is deliberately
    unitless for anything but USD."""
    client = _client_for(_DEEPSEEK_BALANCE_BODY)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    details = {lim.id: lim.detail for lim in report.limits}
    assert details["deepseek:balance:usd"] == "100.00 USD paid · 20.00 USD granted"
    assert details["deepseek:balance:cny"] == "800.00 CNY paid · 63.00 CNY granted"


@pytest.mark.asyncio
async def test_deepseek_reports_no_split_when_the_body_carries_none() -> None:
    """An empty detail renders no line at all, rather than an empty scaffold."""
    payload = {
        "is_available": True,
        "balance_infos": [{"currency": "USD", "total_balance": "5.00"}],
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    assert [lim.detail for lim in report.limits] == [""]


@pytest.mark.asyncio
async def test_deepseek_states_a_status_rather_than_leaving_it_derived() -> None:
    """A balance-only amount has no denominator, so ``UsageAmount.status()`` can
    only ever say ``unknown`` — which drew a reported number as one we do not
    have and tallied it in the footer as "not reported"."""
    client = _client_for(_DEEPSEEK_BALANCE_BODY)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    assert {lim.effective_status() for lim in report.limits} == {"ok"}


@pytest.mark.asyncio
async def test_a_zeroed_deepseek_wallet_is_exhausted_not_unknown() -> None:
    """Zero is definitive: the wallet cannot pay for the next request."""
    payload = {
        "is_available": True,
        "balance_infos": [{"currency": "USD", "total_balance": "0.00"}],
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    assert [lim.effective_status() for lim in report.limits] == ["exhausted"]


@pytest.mark.asyncio
async def test_an_unavailable_deepseek_account_exhausts_every_funded_row() -> None:
    """``is_available: false`` means the account cannot serve requests, so a row
    with money in it is still not spendable."""
    payload = {
        "is_available": False,
        "balance_infos": [{"currency": "USD", "total_balance": "120.00"}],
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    assert [lim.effective_status() for lim in report.limits] == ["exhausted"]


@pytest.mark.asyncio
async def test_an_absent_availability_flag_still_counts_as_available() -> None:
    """Only a JSON ``false`` is evidence of suspension. Coercing a missing key
    would paint a healthy account red on any schema change."""
    payload = {"balance_infos": [{"currency": "USD", "total_balance": "120.00"}]}
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    assert [lim.effective_status() for lim in report.limits] == ["ok"]
    assert report.notes is None


@pytest.mark.parametrize("flag", [None, 0, ""])
@pytest.mark.asyncio
async def test_a_falsy_but_non_false_flag_never_suspends_the_account(flag) -> None:
    """Only the documented boolean suspends. This is a deliberate CHANGE from the
    old truthiness test, which read ``null``, ``0`` and ``""`` as unavailable —
    so a schema change that started sending one of them reddened every row of a
    healthy account. Fail-open on those three, and the row's status still comes
    from the total rather than from the flag alone."""
    payload = {
        "is_available": flag,
        "balance_infos": [{"currency": "USD", "total_balance": "120.00"}],
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    assert report.notes is None
    assert [lim.effective_status() for lim in report.limits] == ["ok"]


@pytest.mark.asyncio
async def test_one_unparsable_deepseek_balance_does_not_drop_the_others() -> None:
    """A garbage row is skipped; the currencies that parsed still report."""
    payload = {
        "is_available": True,
        "balance_infos": [
            {"currency": "CNY", "total_balance": "not-a-number"},
            {"currency": "USD"},
            {"currency": "EUR", "total_balance": "7.50"},
        ],
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    assert [lim.id for lim in report.limits] == ["deepseek:balance:eur"]


@pytest.mark.asyncio
async def test_deepseek_keeps_the_vendors_currency_order() -> None:
    """The peer tools disagree with each other about which currency to prefer
    (one takes the first entry, one hard-prefers USD), which is evidence there
    is no right answer — so the vendor's own order is the tiebreak."""
    client = _client_for(_DEEPSEEK_BALANCE_BODY)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    assert [lim.id for lim in report.limits] == [
        "deepseek:balance:cny",
        "deepseek:balance:usd",
    ]


#: A REAL Z.AI coding-plan quota body, captured from
#: `GET https://api.z.ai/api/monitor/usage/quota/limit` on 2026-08-17. Pinned
#: verbatim because the shape is the whole contract here: the TOKENS_LIMIT rows
#: carry ONLY a percentage (no absolute counts), and TIME_LIMIT inverts the
#: obvious reading of its fields — `usage` is the limit, `currentValue` the
#: amount consumed. An invented payload would have hidden both.
_ZAI_QUOTA_PAYLOAD: dict[str, Any] = {
    "code": 200,
    "msg": "Operation successful",
    "data": {
        "limits": [
            {
                "type": "TOKENS_LIMIT",
                "unit": 3,
                "number": 5,
                "percentage": 12,
                "nextResetTime": 1787009983644,
            },
            {
                "type": "TOKENS_LIMIT",
                "unit": 6,
                "number": 1,
                "percentage": 42,
                "nextResetTime": 1787542072998,
            },
            {
                "type": "TIME_LIMIT",
                "unit": 5,
                "number": 1,
                "usage": 4000,
                "currentValue": 0,
                "remaining": 4000,
                "percentage": 0,
                "nextResetTime": 1789615672998,
                "usageDetails": [
                    {"modelCode": "search-prime", "usage": 0},
                    {"modelCode": "web-reader", "usage": 0},
                    {"modelCode": "zread", "usage": 0},
                ],
            },
        ],
        "level": "max",
    },
    "success": True,
}


@pytest.mark.asyncio
async def test_zai_reports_token_and_feature_windows() -> None:
    """The coding plan quotes token windows as a bare percentage, so the report is
    built from the fraction rather than inventing token counts to display."""
    client = _client_for(_ZAI_QUOTA_PAYLOAD)
    async with client:
        report = await fetch_usage(client, "zai", api_key="zai-key")
    assert report is not None
    ids = [lim.id for lim in report.limits]
    assert ids == ["zai:tokens:5hour", "zai:tokens:1week", "zai:features:zread:1month"]

    five_hour = report.limits[0]
    assert five_hour.amount.fraction() == pytest.approx(0.12)
    # No absolute counts in the payload, so the renderer is told to speak percent.
    assert five_hour.amount.unit == "percent"
    assert five_hour.amount.used is None
    assert five_hour.shared is True
    assert five_hour.resets_at_ms == 1787009983644
    assert report.notes == "coding plan: max"


@pytest.mark.asyncio
async def test_zai_zread_bucket_is_a_tier_not_the_account_cap() -> None:
    """Exhausting the search/web-reader/zread bucket stops those tools, not the
    plan, so it must not be rendered as the umbrella limit that gates every
    request."""
    client = _client_for(_ZAI_QUOTA_PAYLOAD)
    async with client:
        report = await fetch_usage(client, "zai", api_key="zai-key")
    assert report is not None
    zread = report.limits[-1]
    assert zread.tier == "zread"
    assert zread.shared is False
    # TIME_LIMIT inverts the field names: `usage` is the limit, not the usage.
    assert zread.amount.limit == 4000
    assert zread.amount.used == 0
    assert zread.amount.unit == "requests"


@pytest.mark.asyncio
async def test_zai_hostile_window_fields_do_not_raise() -> None:
    """A quota fetcher must never raise: the caller drops a ``None`` report, but
    an exception escapes to the UI.

    ``json.loads`` accepts bare ``NaN``/``Infinity``, and ``int()`` rejects both
    (ValueError / OverflowError) — so a vendor could crash the usage panel with
    a field that is only ever read to build a LABEL. A quoted ``"unit"`` must
    also still resolve its window name rather than silently degrading.
    """
    # Served as RAW BYTES, not through the JSON-encoding helper: `json.dumps`
    # refuses to emit NaN/Infinity, so round-tripping the payload would destroy
    # the very values under test. This is what the vendor can actually put on
    # the wire — `json.loads` parses both without complaint.
    body = b"""
        {"success": true, "code": 200, "data": {"limits": [
            {"type": "TOKENS_LIMIT", "unit": NaN, "number": 5, "percentage": 10},
            {"type": "TOKENS_LIMIT", "unit": Infinity, "number": NaN, "percentage": 20},
            {"type": "TOKENS_LIMIT", "unit": "3", "number": "5", "percentage": 30}
        ]}}
        """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(client, "zai", api_key="zai-key")
    assert report is not None
    # Unmappable units degrade to the generic label; a quoted unit still maps.
    # Only TWO rows survive: both unmappable rows generate the id
    # `zai:tokens:quota`, and the dedupe keeps the first rather than rendering
    # two identical panel rows.
    labels = [lim.label for lim in report.limits]
    assert labels == ["Token quota (quota)", "Token quota (5 hour)"]
    assert [lim.id for lim in report.limits] == ["zai:tokens:quota", "zai:tokens:5hour"]


@pytest.mark.asyncio
async def test_zai_never_raises_on_any_hostile_numeric_field() -> None:
    """The never-raise contract, enforced over the whole cross-product.

    A previous round fixed the two call sites a review happened to quote and
    left the defect class open: `nextResetTime` still crashed on Infinity, and
    an oversized integer (``10**400`` parses, then raises ``OverflowError`` on
    `float()`) took out every numeric field at once. Testing one field with one
    bad value is what let that through, so this walks every field with every
    hostile value rather than trusting a spot check.
    """
    nasty: list[Any] = [
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        -(10**400),
        -1,
        "3",
        "abc",
        "",
        None,
        True,
        [],
        {},
    ]
    fields = ["unit", "number", "percentage", "usage", "currentValue", "remaining", "nextResetTime"]
    for row_type in ("TOKENS_LIMIT", "TIME_LIMIT"):
        for field in fields:
            for value in nasty:
                row: dict[str, Any] = {
                    "type": row_type,
                    "unit": 3,
                    "number": 1,
                    "percentage": 10,
                    field: value,
                }
                payload = {"success": True, "data": {"limits": [row]}}
                # `allow_nan=True` + raw bytes: the strict encoder in
                # `_client_for` refuses NaN/Infinity, which would quietly drop
                # the values this test exists to exercise.
                body = json.dumps(payload, allow_nan=True, default=str).encode()

                def handler(request: httpx.Request, _body: bytes = body) -> httpx.Response:
                    return httpx.Response(
                        200, content=_body, headers={"content-type": "application/json"}
                    )

                client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
                async with client:
                    # The assertion is that this line returns at all.
                    await fetch_usage(client, "zai", api_key="k")

    # The ENVELOPE shapes, not just the leaf values. The numeric sweep above
    # feeds well-formed containers, so the `isinstance` guards on `data`, on
    # `limits`, and on each row were load-bearing with nothing standing over
    # them: dropping the `data`-is-a-dict or the row-is-a-dict check turns a
    # hostile body into an AttributeError rather than a dropped report, and no
    # test noticed.
    for envelope in (
        {"success": True, "data": "nope"},
        {"success": True, "data": [1, 2]},
        {"success": True, "data": None},
        {"success": True, "data": {"limits": "nope"}},
        {"success": True, "data": {"limits": None}},
        {"success": True, "data": {"limits": ["nope", 3, None]}},
        {"success": True, "data": {}},
    ):
        client = _client_for(envelope)
        async with client:
            assert await fetch_usage(client, "zai", api_key="k") is None, envelope


@pytest.mark.asyncio
async def test_zai_feature_bucket_is_the_breakdown_with_no_chat_model() -> None:
    """The classification must survive Z.AI changing its own feature codes.

    Every positive test is a maintenance dependency on a vendor enum: requiring
    all known codes breaks on a rename, and requiring a SUBSET of them breaks on
    a rename *and* on an addition. Both fail toward ``shared=True``, which
    `usage_health` applies to every model — so a user with most of their token
    quota intact is told the account is depleted because the vendor shipped a
    new tool. The cases below are therefore mostly about codes this code has
    never seen; the live shape is the easy one.
    """

    async def classify(codes: list[str]) -> UsageLimit:
        payload = {
            "success": True,
            "data": {
                "limits": [
                    {
                        "type": "TIME_LIMIT",
                        "unit": 5,
                        "number": 1,
                        "usage": 100,
                        "currentValue": 1,
                        "usageDetails": [{"modelCode": c, "usage": 0} for c in codes],
                    }
                ]
            },
        }
        client = _client_for(payload)
        async with client:
            report = await fetch_usage(client, "zai", api_key="k")
        assert report is not None
        return report.limits[0]

    # The live shape today.
    assert (await classify(["search-prime", "web-reader", "zread"])).tier == "zread"
    # The bucket shrinks to one feature.
    assert (await classify(["zread"])).tier == "zread"
    # Z.AI ADDS a tool code we have never seen. A subset-of-known test fails
    # here and marks the row shared; this must stay a tier.
    added = await classify(["search-prime", "web-reader", "zread", "deep-research"])
    assert added.tier == "zread"
    assert added.shared is False
    # Z.AI RENAMES every feature code. Still no chat model, so still a tier.
    renamed = await classify(["search-prime-v2", "web-reader-v2", "zread-v2"])
    assert renamed.tier == "zread"
    assert renamed.shared is False

    # An account-wide cap whose breakdown mentions a feature alongside real chat
    # models is NOT the feature bucket, and must stay shared or the health check
    # that should gate the account skips it.
    mixed = await classify(["glm-5.3", "zread"])
    assert mixed.tier == ""
    assert mixed.shared is True
    # A cap denominated in a model that does not exist yet: the shape test has
    # to catch it, because the registry cannot.
    future = await classify(["glm-6.0", "zread"])
    assert future.tier == ""
    assert future.shared is True
    # Chat models only, and no breakdown at all: both the plain request cap.
    assert (await classify(["glm-5.3", "glm-4.6"])).shared is True
    # Vendor strings are not identifiers we mint, so a capitalised or padded
    # model id is still a model id — a classification that turned on case would
    # silently demote a real account cap to a tier.
    assert (await classify(["GLM-5.3", "zread"])).shared is True
    assert (await classify([" glm-5.3 ", "zread"])).shared is True
    plain = await classify([])
    assert plain.tier == ""
    assert plain.shared is True


@pytest.mark.asyncio
async def test_zai_labels_fit_the_usage_panel_label_column() -> None:
    """A label the panel cannot render is a window the user can never read.

    The panel caps its label column at a third of its content width, and the
    panel itself is capped at ``PANEL_MAX_WIDTH``, so the ceiling is a constant
    ``(104 - 4) // 3 = 33`` cells no matter how wide the terminal is. `Zread
    feature quota (1 month)` needed 31 and used to truncate mid-parenthesis at
    EVERY width when the ceiling was 24, leaving the only row on the panel
    whose reset period was unavailable. Pinned here rather than in the TUI
    tests because the label is written in this module.
    """
    from rich.cells import cell_len

    from local_operator.tui.widgets.usage_panel import (
        PANEL_MAX_WIDTH,
        PANEL_PADDING_CELLS,
        TIER_INDENT,
    )

    cap = max(12, (PANEL_MAX_WIDTH - PANEL_PADDING_CELLS) // 3)
    client = _client_for(_ZAI_QUOTA_PAYLOAD)
    async with client:
        report = await fetch_usage(client, "zai", api_key="zai-key")
    assert report is not None
    for limit in report.limits:
        width = cell_len(limit.label) + (len(TIER_INDENT) if limit.tier else 0)
        assert width <= cap, f"{limit.label!r} needs {width} cells, panel caps at {cap}"


@pytest.mark.asyncio
async def test_zai_business_failure_on_a_200_is_not_a_report() -> None:
    """The envelope reports business-level failure with an HTTP 200, so a
    successful transport is not by itself a usable quota reading.

    The payload deliberately carries a FULL, well-formed ``data.limits`` block
    that would parse into real rows if it were trusted. An unsuccessful body
    with no ``data`` key would bail at the later structural guard instead, so
    the test would pass with the envelope check deleted and prove nothing.
    """
    client = _client_for(
        {
            "code": 401,
            "msg": "unauthorized",
            "success": False,
            "data": _ZAI_QUOTA_PAYLOAD["data"],
        }
    )
    async with client:
        report = await fetch_usage(client, "zai", api_key="bad")
    assert report is None


@pytest.mark.asyncio
async def test_an_unavailable_deepseek_account_says_so() -> None:
    """A zero balance and a suspended account look identical in the numbers."""
    payload = {"is_available": False, "balance_infos": [{"currency": "USD", "total_balance": 0.0}]}
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "deepseek", api_key="sk-ds")
    assert report is not None
    assert report.notes == "account not available for requests"


#: A verbatim ``/api/oauth/usage`` body, captured from the live endpoint on
#: 2026-08-08 with a real Claude subscription token (200 OK). Trimmed only of
#: the dozen always-null internal codename buckets it also carries.
#:
#: The shape is the whole point of pinning it. The previous fixture was written
#: by hand against ``{"used": ..., "limit": ...}`` keys that this endpoint has
#: NEVER sent — it reports ``utilization`` as a percent — so the parser and its
#: test agreed with each other and disagreed with Anthropic, and `/usage` said
#: "no usage data" for an account whose weekly window was at 100%.
ANTHROPIC_USAGE_BODY = {
    "five_hour": {"utilization": 2.0, "resets_at": "2026-08-08T20:19:59.196141+00:00"},
    "seven_day": {"utilization": 100.0, "resets_at": "2026-08-12T03:59:59.196163+00:00"},
    "seven_day_opus": None,
    "seven_day_sonnet": None,
    "limits": [
        {
            "kind": "session",
            "percent": 2,
            "resets_at": "2026-08-08T20:19:59.196141+00:00",
            "scope": None,
            "is_active": False,
        },
        {
            "kind": "weekly_all",
            "percent": 100,
            "resets_at": "2026-08-12T03:59:59.196163+00:00",
            "scope": None,
            "is_active": True,
        },
        {
            "kind": "weekly_scoped",
            "percent": 0,
            "resets_at": None,
            "scope": {"model": {"id": None, "display_name": "Fable"}},
            "is_active": False,
        },
    ],
    "extra_usage": {
        "is_enabled": False,
        "monthly_limit": 20000,
        "used_credits": 0.0,
        "currency": "USD",
        "decimal_places": 2,
        "disabled_reason": "out_of_credits",
    },
    "spend": {
        "used": {"amount_minor": 0, "currency": "USD", "exponent": 2},
        "limit": {"amount_minor": 20000, "currency": "USD", "exponent": 2},
        "enabled": False,
        "disabled_reason": "out_of_credits",
    },
}


@pytest.mark.asyncio
async def test_anthropic_oauth_reads_utilization_not_used_limit() -> None:
    """The regression: a 200 with full data rendered an empty table.

    Anthropic reports each window as a ``utilization`` PERCENT. The fetcher
    looked for ``used``/``limit``, found neither, skipped every bucket and
    returned None — indistinguishable, at the `/usage` surface, from a provider
    with no endpoint at all.
    """
    client = _client_for(ANTHROPIC_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    by_id = {limit.id: limit for limit in report.limits}
    assert by_id["anthropic:5h"].amount.fraction() == pytest.approx(0.02)
    assert by_id["anthropic:7d"].amount.fraction() == pytest.approx(1.0)
    assert by_id["anthropic:7d"].effective_status() == "exhausted"


@pytest.mark.asyncio
async def test_anthropic_reads_model_scoped_weekly_caps_from_limits_array() -> None:
    """As of mid-2026 the legacy per-model buckets are permanently null and the
    scoped caps arrive only as ``weekly_scoped`` entries naming the family in
    ``scope.model.display_name``. Reading the legacy keys alone lost them all."""
    client = _client_for(ANTHROPIC_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    fable = next(limit for limit in report.limits if limit.tier == "fable")
    assert fable.label == "7 day (Fable)"
    assert fable.amount.fraction() == pytest.approx(0.0)
    # A per-model cap is NOT account-wide: a 100% Fable row must not read as an
    # account that can no longer serve any request.
    assert fable.shared is False
    assert next(lim for lim in report.limits if lim.id == "anthropic:7d").shared is True


@pytest.mark.asyncio
async def test_anthropic_does_not_list_each_window_twice() -> None:
    """``limits[]`` repeats ``five_hour``/``seven_day`` as ``session``/
    ``weekly_all``. Reading both unconditionally listed every window twice."""
    client = _client_for(ANTHROPIC_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    ids = [limit.id for limit in report.limits]
    assert len(ids) == len(set(ids)), ids
    assert ids == ["anthropic:5h", "anthropic:7d", "anthropic:7d:fable"]


@pytest.mark.asyncio
async def test_anthropic_falls_back_to_the_generic_limits_array() -> None:
    """The named buckets are the primary source; the generic array is the
    fallback for an account that only gets the newer shape."""
    payload = {
        "five_hour": None,
        "seven_day": None,
        "limits": [
            {"kind": "session", "percent": 40, "resets_at": None},
            {"kind": "weekly_all", "percent": 12, "resets_at": None},
        ],
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    by_id = {limit.id: limit for limit in report.limits}
    assert by_id["anthropic:5h"].amount.fraction() == pytest.approx(0.4)
    assert by_id["anthropic:7d"].amount.fraction() == pytest.approx(0.12)


@pytest.mark.asyncio
async def test_anthropic_parses_the_reset_timestamp_into_a_countdown() -> None:
    """The panel renders "resets in 3h24m", which needs a number rather than the
    vendor's ISO string."""
    client = _client_for(ANTHROPIC_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    five_hour = next(limit for limit in report.limits if limit.id == "anthropic:5h")
    assert five_hour.resets_at_ms == 1786220399196
    # One hour before the reset, the countdown is an hour — not the raw epoch.
    assert five_hour.resets_in_ms(1786220399196 - 3_600_000) == 3_600_000
    # A window that already rolled over reports nothing rather than a negative.
    assert five_hour.resets_in_ms(1786220399196 + 1) is None


@pytest.mark.asyncio
async def test_anthropic_reports_a_disabled_credit_meter_as_a_note() -> None:
    """A disabled extra-usage meter is a $0.00/$200.00 row that reads as spare
    headroom the account cannot draw on. Naming the reason is what tells a user
    at 100% weekly whether waiting is their only option."""
    client = _client_for(ANTHROPIC_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    assert [limit for limit in report.limits if limit.id == "anthropic:extra"] == []
    assert report.notes == "extra usage disabled — out of credits"


@pytest.mark.asyncio
async def test_anthropic_reports_an_enabled_credit_meter_as_a_limit() -> None:
    """Enabled, it is real spendable headroom and belongs in the table — in
    dollars, decoded from the minor units the endpoint quotes."""
    payload = {
        "five_hour": {"utilization": 10.0, "resets_at": None},
        "spend": {
            "used": {"amount_minor": 1250, "currency": "USD", "exponent": 2},
            "limit": {"amount_minor": 20000, "currency": "USD", "exponent": 2},
            "enabled": True,
        },
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    extra = next(limit for limit in report.limits if limit.id == "anthropic:extra")
    assert extra.amount.used == pytest.approx(12.50)
    assert extra.amount.limit == pytest.approx(200.00)
    assert extra.amount.unit == "usd"
    assert report.notes is None


@pytest.mark.asyncio
async def test_anthropic_drops_a_bucket_that_reported_no_number() -> None:
    """A ``resets_at``-only bucket is not zero usage: rendering it as an empty
    bar claims nothing has been spent when nothing was said."""
    payload = {
        "five_hour": {"resets_at": "2026-08-08T20:19:59+00:00"},
        "seven_day": {"utilization": 5.0, "resets_at": None},
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    assert [limit.id for limit in report.limits] == ["anthropic:7d"]


def _verified_ultra_body(*, five_hour: Any = "idle", session: bool = True) -> dict[str, Any]:
    """A verified-Ultra ``/api/oauth/usage`` body, synthetic values on the live shape.

    Measured 2026-10-30 on verified Ultra accounts after Anthropic removed their
    five-hour window (support.claude.com/en/articles/17728952): the server did
    NOT drop the key — ``five_hour`` is a 0.0 bucket with every other field
    null, and ``limits[]`` still opens with an inactive 0%/no-reset
    ``session`` entry. ``five_hour="idle"`` reproduces that; pass ``None`` for
    an explicit null, or ``"absent"`` to omit the key.
    """
    body: dict[str, Any] = {
        "seven_day": {"utilization": 100.0, "resets_at": "2027-01-15T08:00:00+00:00"},
        "limits": [
            {
                "kind": "weekly_all",
                "group": "g",
                "percent": 100,
                "severity": "critical",
                "resets_at": "2027-01-15T08:00:00+00:00",
                "scope": None,
                "is_active": True,
            },
            {
                "kind": "weekly_scoped",
                "group": "g",
                "percent": 3,
                "severity": "normal",
                "resets_at": "2027-01-15T08:00:00+00:00",
                "scope": {"model": {"display_name": "Fable"}},
                "is_active": False,
            },
        ],
    }
    if session:
        body["limits"].insert(
            0,
            {
                "kind": "session",
                "group": "g",
                "percent": 0,
                "severity": "normal",
                "resets_at": None,
                "scope": None,
                "is_active": False,
            },
        )
    if five_hour == "idle":
        body["five_hour"] = {
            "utilization": 0.0,
            "resets_at": None,
            "limit_dollars": None,
            "used_dollars": None,
            "remaining_dollars": None,
            "locked_reason": None,
        }
    elif five_hour != "absent":
        body["five_hour"] = five_hour
    return body


async def _anthropic_ids(payload: dict[str, Any]) -> list[str]:
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    return [limit.id for limit in report.limits]


@pytest.mark.asyncio
async def test_anthropic_verified_ultra_idle_bucket_is_not_a_five_hour_row() -> None:
    """The live verified-Ultra shape: an idle bucket AND an idle ``session``
    entry. Rendering either as "5 hour 0%" shows a window the account does not
    have — and the fallback must not resurrect what the bucket check dropped."""
    assert await _anthropic_ids(_verified_ultra_body()) == ["anthropic:7d", "anthropic:7d:fable"]


@pytest.mark.asyncio
@pytest.mark.parametrize("five_hour", [None, "absent"])
async def test_anthropic_null_or_absent_five_hour_gives_no_row(five_hour: Any) -> None:
    """``five_hour: null`` with no ``session`` entry, and no key at all, are
    both "no window" — locked so a future fallback cannot invent one."""
    body = _verified_ultra_body(five_hour=five_hour, session=False)
    assert await _anthropic_ids(body) == ["anthropic:7d", "anthropic:7d:fable"]


@pytest.mark.asyncio
async def test_anthropic_a_running_five_hour_window_is_still_reported() -> None:
    """Unverified Ultra and Max keep a real window (16% with a reset, measured
    live on the one account that still had one). The idle filter must not
    touch it — from the bucket, or from the ``session`` fallback alone."""
    reset = "2026-10-30T20:00:00+00:00"
    from_bucket = _verified_ultra_body(five_hour={"utilization": 16.0, "resets_at": reset})
    from_bucket["limits"][0].update(percent=16, resets_at=reset, is_active=False)
    client = _client_for(from_bucket)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    five = next(limit for limit in report.limits if limit.id == "anthropic:5h")
    assert five.amount.fraction() == pytest.approx(0.16)
    assert five.resets_at_ms is not None

    from_session = _verified_ultra_body(five_hour=None)
    from_session["limits"][0].update(percent=16, resets_at=reset)
    client = _client_for(from_session)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is not None
    five = next(limit for limit in report.limits if limit.id == "anthropic:5h")
    assert five.amount.fraction() == pytest.approx(0.16)
    assert five.resets_at_ms is not None


@pytest.mark.asyncio
async def test_anthropic_non_zero_five_hour_without_a_reset_is_kept() -> None:
    """Only zero-AND-no-reset is idle: non-zero utilization is real usage even
    when the endpoint omits the reset."""
    body = _verified_ultra_body(five_hour={"utilization": 10.0, "resets_at": None})
    ids = await _anthropic_ids(body)
    assert ids[0] == "anthropic:5h"


@pytest.mark.asyncio
async def test_anthropic_idle_five_hour_as_the_only_window_gives_no_report() -> None:
    """Pins the documented edge consequence: with the idle bucket and idle
    ``session`` entry as the ONLY data, nothing measurable remains, so the
    fetcher returns no report (``/usage`` unavailable, policy ``unknown``)
    instead of a "5 hour 0%" row that proves no headroom."""
    body = _verified_ultra_body()
    del body["seven_day"]
    body["limits"] = [entry for entry in body["limits"] if entry["kind"] == "session"]
    client = _client_for(body)
    async with client:
        report = await fetch_usage(client, "anthropic", access_token="tok")
    assert report is None


#: A real ``/backend-api/wham/usage`` body for a ChatGPT Pro account, matching
#: the live response verified on 2026-08-08 (windows nested under ``rate_limit``,
#: per-model caps under ``additional_rate_limits``).
#:
#: The previous fixture invented top-level ``primary``/``secondary`` keys with a
#: ``window_minutes`` field, none of which this endpoint sends.
OPENAI_USAGE_BODY = {
    "plan_type": "pro",
    "rate_limit": {
        "allowed": True,
        "limit_reached": False,
        "primary_window": {
            "used_percent": 4,
            "limit_window_seconds": 17940,
            "reset_at": 2_000_000_000,
        },
        "secondary_window": {
            "used_percent": 1,
            "limit_window_seconds": 604_740,
            "reset_at": 2_000_500_000,
        },
    },
    "additional_rate_limits": [
        {
            "limit_name": "GPT-5.3-Codex-Spark",
            "metered_feature": "codex_bengalfox",
            "rate_limit": {
                "primary_window": {
                    "used_percent": 17,
                    "limit_window_seconds": 18000,
                    "reset_at": 2_000_001_000,
                }
            },
        }
    ],
}


@pytest.mark.asyncio
async def test_openai_reads_windows_nested_under_rate_limit() -> None:
    """The regression: the windows live under ``rate_limit`` as
    ``primary_window``/``secondary_window``. Reading top-level ``primary`` found
    nothing, so a logged-in ChatGPT Pro account reported no usage at all."""
    client = _client_for(OPENAI_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "openai", access_token="tok")
    assert report is not None
    by_id = {limit.id: limit for limit in report.limits}
    assert by_id["openai:primary"].amount.fraction() == pytest.approx(0.04)
    assert by_id["openai:secondary"].amount.fraction() == pytest.approx(0.01)
    # The window is quoted as a DURATION in seconds, not a name: 17940s is the
    # five hour window a minute short, and 604740s the seven day one.
    assert by_id["openai:primary"].window == "5 hour"
    assert by_id["openai:secondary"].window == "7 day"
    assert report.notes == "plan: pro"


@pytest.mark.asyncio
async def test_openai_reports_per_model_caps_as_tier_rows() -> None:
    """``additional_rate_limits`` carries the Spark cap. It gates one model, so
    it must not read as an account-wide window the way the plan windows do."""
    client = _client_for(OPENAI_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "openai", access_token="tok")
    assert report is not None
    spark = next(limit for limit in report.limits if limit.tier == "spark")
    assert spark.amount.fraction() == pytest.approx(0.17)
    assert spark.label == "5 hour (GPT-5.3-Codex-Spark)"
    assert spark.shared is False
    assert next(lim for lim in report.limits if lim.id == "openai:primary").shared is True


@pytest.mark.asyncio
async def test_openai_accepts_both_reset_encodings() -> None:
    """``reset_at`` arrives in seconds or milliseconds, and some windows send a
    relative ``reset_after_seconds`` instead. A countdown read off the wrong one
    is out by a factor of a thousand."""
    payload = {
        "rate_limit": {
            "primary_window": {"used_percent": 5, "reset_at": 2_000_000_000},
            "secondary_window": {"used_percent": 5, "reset_after_seconds": 3600},
        }
    }
    client = _client_for(payload)
    async with client:
        report = await fetch_usage(client, "openai", access_token="tok")
    assert report is not None
    by_id = {limit.id: limit for limit in report.limits}
    assert by_id["openai:primary"].resets_at_ms == 2_000_000_000_000
    relative = by_id["openai:secondary"].resets_at_ms
    assert relative is not None
    # Roughly an hour out, allowing for the clock read inside the fetcher.
    assert 3_500_000 <= relative - time.time() * 1000 <= 3_600_000


#: A ``rate_limit_reset_credits`` block as the live payload carries it. The
#: ``applicable_available_count`` is present on the wire but deliberately not
#: read: the account-wide count is what the panel offers to spend.
OPENAI_RESET_CREDITS_BLOCK = {"available_count": 2, "applicable_available_count": 2}


def _openai_body_with_resets(block: object) -> dict[str, Any]:
    body: dict[str, Any] = {"rate_limit": {"primary_window": {"used_percent": 5}}}
    if block is not None:
        body["rate_limit_reset_credits"] = block
    return body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block,expected",
    [
        (OPENAI_RESET_CREDITS_BLOCK, 2),
        ({"available_count": 0}, 0),
        # Missing key, missing block, and every untrustworthy spelling of the
        # same field. ``None`` is not "zero credits" -- it is "this payload
        # did not report the product", and the two drive different UI.
        ({"applicable_available_count": 2}, None),
        (None, None),
        ({"available_count": "2"}, None),
        ({"available_count": 2.0}, None),
        ({"available_count": True}, None),
        ({"available_count": -1}, None),
    ],
)
async def test_openai_reads_usage_reset_credits(block, expected) -> None:
    client = _client_for(_openai_body_with_resets(block))
    async with client:
        report = await fetch_usage(client, "openai", access_token="tok")
    assert report is not None
    assert report.resets_available == expected


def test_anthropic_reports_no_reset_credit_product() -> None:
    """Anthropic has no reset-credit product; the field must stay ``None``
    rather than defaulting to a zero that a surface would render as "none left"."""
    assert UsageReport(provider="anthropic").resets_available is None


@pytest.mark.asyncio
async def test_openai_reset_credits_are_not_quota() -> None:
    """A reset credit clears a spent window; it is not headroom. Counting it as
    quota would report an exhausted plan as serviceable."""
    body = {
        "rate_limit": {"primary_window": {"used_percent": 100}},
        "rate_limit_reset_credits": {"available_count": 3},
    }
    client = _client_for(body)
    async with client:
        report = await fetch_usage(client, "openai", access_token="tok")
    assert report is not None
    assert report.resets_available == 3
    assert usage_health(report, "gpt-5.3-codex").state == "depleted"


@pytest.mark.asyncio
async def test_openai_reset_consume_sends_the_documented_contract() -> None:
    """Method, URL, headers and body exactly as the reference implementation
    sends them: the same auth headers as the usage GET, and a body carrying only
    the opaque redeem id (so the server picks the credit)."""
    client, requests = _capture_client({"code": "reset", "windows_reset": 2})
    async with client:
        result = await consume_openai_reset_credit(
            client, "synthetic-token", account_id="acct-1", redeem_request_id="r-1"
        )
    assert result == ResetConsumeResult(outcome="reset", windows_reset=2)
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == (
        "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/consume"
    )
    assert request.headers["Authorization"] == "Bearer synthetic-token"
    assert request.headers["ChatGPT-Account-Id"] == "acct-1"
    assert json.loads(request.content) == {"redeem_request_id": "r-1"}


@pytest.mark.asyncio
async def test_openai_reset_consume_omits_the_account_header_without_an_id() -> None:
    client, requests = _capture_client({"code": "reset", "windows_reset": 1})
    async with client:
        await consume_openai_reset_credit(client, "tok", account_id=None, redeem_request_id="r-1")
    (request,) = requests
    assert "ChatGPT-Account-Id" not in request.headers


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["reset", "nothing_to_reset", "no_credit", "already_redeemed"])
async def test_openai_reset_consume_maps_every_documented_code(code) -> None:
    client = _client_for({"code": code, "windows_reset": 1})
    async with client:
        result = await consume_openai_reset_credit(
            client, "tok", account_id=None, redeem_request_id="r-1"
        )
    assert result.outcome == code
    assert result.windows_reset == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("windows", [None, "2", 2.0, True, -1])
async def test_openai_reset_consume_never_reports_an_untrustworthy_window_count(
    windows,
) -> None:
    payload = {"code": "reset"} if windows is None else {"code": "reset", "windows_reset": windows}
    client = _client_for(payload)
    async with client:
        result = await consume_openai_reset_credit(
            client, "tok", account_id=None, redeem_request_id="r-1"
        )
    assert result.outcome == "reset"
    assert result.windows_reset == 0


@pytest.mark.asyncio
async def test_openai_reset_consume_reports_an_unknown_code_as_failed() -> None:
    """Guessing at a new code is how ``no_credit`` would read as ``reset`` and
    tell the user a window was cleared when none was."""
    client = _client_for({"code": "partial_reset", "windows_reset": 1})
    async with client:
        result = await consume_openai_reset_credit(
            client, "tok", account_id=None, redeem_request_id="r-1"
        )
    assert result.outcome == "failed"
    assert "partial_reset" in result.detail


@pytest.mark.asyncio
async def test_openai_reset_consume_reports_a_non_200_as_failed() -> None:
    client = _client_for({"detail": "boom"}, status=500)
    async with client:
        result = await consume_openai_reset_credit(
            client, "tok", account_id=None, redeem_request_id="r-1"
        )
    assert result.outcome == "failed"
    assert result.detail == "HTTP 500"


@pytest.mark.asyncio
async def test_openai_reset_consume_never_raises_on_a_transport_error() -> None:
    """The caller sits behind a confirmation dialog: an exception here would
    leave it unable to say whether the credit was spent."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await consume_openai_reset_credit(
            client, "tok", account_id=None, redeem_request_id="r-1"
        )
    assert result.outcome == "failed"
    assert result.detail == "ConnectError"


@pytest.mark.asyncio
async def test_openai_reset_consume_reports_an_unparseable_body_as_failed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>proxy</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await consume_openai_reset_credit(
            client, "tok", account_id=None, redeem_request_id="r-1"
        )
    assert result.outcome == "failed"
    assert result.detail == "unparseable response"


#: A real ``/coding/v1/usages`` body. The plan total is at ``usage``; each window
#: splits its numbers across ``detail`` and its length across ``window``, and
#: every number is a STRING.
KIMI_USAGE_BODY = {
    "usage": {
        "limit": "100",
        "used": "28",
        "remaining": "72",
        "resetTime": "2026-07-21T07:43:35.355947Z",
    },
    "limits": [
        {
            "window": {"duration": 300, "timeUnit": "TIME_UNIT_MINUTE"},
            "detail": {
                "limit": "100",
                "remaining": "100",
                "resetTime": "2026-07-18T05:43:35.355947Z",
            },
        }
    ],
}


@pytest.mark.asyncio
async def test_kimi_oauth_usage_enforces_the_real_device_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """An enforcing endpoint 401s if ANY of the six device headers is absent."""
    from local_operator.providers.oauth.kimi import kimi_common_headers

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    expected = kimi_common_headers()
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.headers.get("Authorization") != "Bearer tok" or any(
            request.headers.get(name) != value for name, value in expected.items()
        ):
            return httpx.Response(401, json={"error": "device identity required"})
        return httpx.Response(200, json=KIMI_USAGE_BODY)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None, "the enforcing endpoint rejected the outgoing request"
    assert len(captured) == 1
    assert {name for name in expected if name.startswith("X-Msh-")} == {
        "X-Msh-Platform",
        "X-Msh-Version",
        "X-Msh-Device-Name",
        "X-Msh-Device-Model",
        "X-Msh-Os-Version",
        "X-Msh-Device-Id",
    }
    assert captured[0].headers["X-Msh-Device-Id"] == expected["X-Msh-Device-Id"]
    assert captured[0].headers["User-Agent"] == "KimiCLI/1.0.0"


@pytest.mark.asyncio
async def test_kimi_oauth_reads_the_top_level_usage_and_limits() -> None:
    """The regression: the rows are at the top level, not under a ``data``
    envelope, so the fetcher returned None before parsing anything."""
    client = _client_for(KIMI_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    by_id = {limit.id: limit for limit in report.limits}
    assert by_id["kimi:total"].label == "Total quota"
    assert by_id["kimi:total"].amount.fraction() == pytest.approx(0.28)
    # 300 minutes is the plan's "5h" window; `300m limit` is the same number
    # said in a way no Kimi user would recognise.
    assert by_id["kimi:0"].label == "5h limit"


@pytest.mark.asyncio
async def test_kimi_derives_used_from_limit_and_remaining() -> None:
    """The 5h window arrives as ``{"limit": "100", "remaining": "100"}`` with no
    ``used``. Requiring ``used`` dropped the row entirely."""
    client = _client_for(KIMI_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    five_hour = next(limit for limit in report.limits if limit.id == "kimi:0")
    assert five_hour.amount.used == pytest.approx(0.0)
    assert five_hour.amount.fraction() == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_kimi_takes_the_window_reset_from_the_limit_detail() -> None:
    """Kimi puts ``resetTime`` on the detail while ``window`` carries only the
    duration, so a window-only read left the 5h row with no countdown."""
    client = _client_for(KIMI_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    by_id = {limit.id: limit for limit in report.limits}
    assert by_id["kimi:0"].resets_at_ms == 1_784_353_415_355
    assert by_id["kimi:total"].resets_at_ms == 1_784_619_815_355


#: The 2026-10-24 live ``/coding/v1/usages`` body, redacted: no account id, no
#: token, no booster wallet. ``limits[]`` carries the 300-minute window with
#: absolute counts; ``usages`` repeats that window as a ratio (the two disagree
#: on a real account — 1/100 against 0.95% — and the Kimi website matches
#: ``limits[]``) and adds the membership's monthly pool as a ratio.
KIMI_LIVE_USAGE_BODY: dict[str, Any] = {
    "limits": [
        {
            "window": {"duration": 300, "timeUnit": "TIME_UNIT_MINUTE"},
            "detail": {
                "limit": "100",
                "used": "1",
                "remaining": "99",
                "resetTime": "2026-10-24T23:09:33Z",
            },
        }
    ],
    "usages": {
        "limit_5h": {"used_ratio": 0.0095, "reset_time": "2026-10-24T23:09:33Z"},
        "limit_month_total": {"used_ratio": 0.0006, "reset_time": "2026-11-25T00:00:00Z"},
        # The Code slice INSIDE the shared pool, not a second allowance.
        "limit_month_code": {"used_ratio": 0.0006, "reset_time": "2026-11-25T00:00:00Z"},
    },
}


@pytest.mark.asyncio
async def test_kimi_live_shape_reports_the_monthly_pool_and_no_duplicate_5h() -> None:
    """The monthly rows only exist in the plural ``usages`` object, and its
    ``limit_5h`` is the same window ``limits[]`` already reports — ignoring the
    map's 5h entry is what stops the popup showing it twice."""
    client = _client_for(KIMI_LIVE_USAGE_BODY)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    assert [limit.id for limit in report.limits] == ["kimi:0", "kimi:monthly-total"]
    by_id = {limit.id: limit for limit in report.limits}
    five_hour = by_id["kimi:0"]
    assert five_hour.amount.fraction() == pytest.approx(0.01)
    assert five_hour.resets_at_ms == 1_792_883_373_000
    monthly = by_id["kimi:monthly-total"]
    assert monthly.label == "Monthly total"
    assert monthly.window == "monthly"
    assert monthly.shared is True
    assert monthly.amount.fraction() == pytest.approx(0.0006)
    assert monthly.resets_at_ms == 1_795_564_800_000


@pytest.mark.asyncio
async def test_kimi_never_renders_the_code_slice_as_its_own_quota() -> None:
    """``limit_month_code`` is a breakdown of ``limit_month_total``; a second
    row would either double-count it or claim a quota the plan does not have.
    A Code number that differs from the total must not change the total."""
    body = {
        "usages": {
            "limit_month_total": {"used_ratio": 0.2, "reset_time": "2026-11-25T00:00:00Z"},
            "limit_month_code": {"used_ratio": 0.9, "reset_time": "2026-11-25T00:00:00Z"},
        }
    }
    client = _client_for(body)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    assert [limit.id for limit in report.limits] == ["kimi:monthly-total"]
    assert report.limits[0].amount.fraction() == pytest.approx(0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "label"),
    [("limit_week_total", "Weekly total"), ("limit_7d", "Weekly limit")],
)
async def test_kimi_renders_a_legacy_weekly_ratio_as_weekly(key: str, label: str) -> None:
    """New plans have no weekly window, but legacy plans still report one and
    it must not vanish: the key is the only name the body gives it."""
    body = {"usages": {key: {"used_ratio": 0.15, "reset_time": "2026-11-01T00:00:00Z"}}}
    client = _client_for(body)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    assert [limit.label for limit in report.limits] == [label]
    assert report.limits[0].window == "weekly"
    assert report.limits[0].amount.fraction() == pytest.approx(0.15)
    assert report.limits[0].resets_at_ms == 1_793_491_200_000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry",
    [
        "not-a-dict",
        {},
        {"used_ratio": "bad"},
        {"used_ratio": True},
        {"used_ratio": 1.5},
        {"used_ratio": -0.2},
        {"used_ratio": float("nan")},
        {"used_ratio": float("inf")},
    ],
)
async def test_kimi_ratio_entries_that_do_not_describe_a_window_are_skipped(entry) -> None:
    """Schema drift is skipped, never clamped into a fabricated 0% or 100%."""
    # A raw body rather than ``json=``: httpx refuses to encode NaN/Infinity,
    # and those are exactly the non-finite readings this test must feed.
    body = json.dumps({"usages": {"limit_week_total": entry}})
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"content-type": "application/json"}
        )
    )
    async with httpx.AsyncClient(transport=transport) as client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is None or report.limits == []


@pytest.mark.asyncio
async def test_kimi_ratio_spellings_and_data_envelope_are_tolerated() -> None:
    """The endpoint mixes snake_case and camelCase across nesting levels; the
    envelope tolerance is the existing contract, pinned here for the new map."""
    body = {
        "data": {
            "usages": {
                "limit_week_total": {
                    "usedRatio": 0.2,
                    "resetTime": "2026-11-01T00:00:00Z",
                }
            }
        }
    }
    client = _client_for(body)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    assert report.limits[0].label == "Weekly total"
    assert report.limits[0].amount.fraction() == pytest.approx(0.2)
    assert report.limits[0].resets_at_ms == 1_793_491_200_000


@pytest.mark.asyncio
async def test_kimi_dedupes_the_same_window_quoted_in_different_units() -> None:
    """``limits[]`` can quote the 5h window in seconds where ``usages`` calls it
    ``limit_5h``. Label equality misses that; the period does not."""
    body = {
        "limits": [
            {
                "window": {"duration": 18000, "timeUnit": "TIME_UNIT_SECOND"},
                "detail": {
                    "limit": "100",
                    "used": "1",
                    "remaining": "99",
                    "resetTime": "2026-10-24T23:09:33Z",
                },
            }
        ],
        "usages": {"limit_5h": {"used_ratio": 0.0095}},
    }
    client = _client_for(body)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    assert [limit.id for limit in report.limits] == ["kimi:0"]


@pytest.mark.asyncio
async def test_kimi_dedupes_a_custom_named_limit_against_a_ratio_window() -> None:
    """A ``limits[]`` row with a ``name`` but no window object is still the same
    5h window; its final label is what the ratio label must collide with."""
    body = {
        "limits": [
            {
                "name": "5h limit",
                "detail": {"limit": "100", "used": "1", "remaining": "99"},
            }
        ],
        "usages": {"limit_5h": {"used_ratio": 0.0095}},
    }
    client = _client_for(body)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    assert [limit.id for limit in report.limits] == ["kimi:0"]


@pytest.mark.asyncio
async def test_kimi_monthly_ratio_is_suppressed_by_a_30_day_absolute_window() -> None:
    """The monthly pool arriving as an absolute 30-day window and as
    ``limit_month_total`` is one pool, not two."""
    body = {
        "limits": [
            {
                "window": {"duration": 30, "timeUnit": "TIME_UNIT_DAY"},
                "detail": {"limit": "100", "used": "1", "remaining": "99"},
            }
        ],
        "usages": {
            "limit_month_total": {"used_ratio": 0.01},
            "limit_month_code": {"used_ratio": 0.01},
        },
    }
    client = _client_for(body)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    assert [limit.id for limit in report.limits] == ["kimi:0"]


@pytest.mark.asyncio
async def test_kimi_weekly_window_reported_in_both_shapes_renders_once() -> None:
    """A legacy plan can report its 7-day window both ways; the absolute row is
    the one to keep, and the generic ratio path must not add a second."""
    body = {
        "limits": [
            {
                "window": {"duration": 7, "timeUnit": "TIME_UNIT_DAY"},
                "detail": {"limit": "100", "used": "15", "remaining": "85"},
            }
        ],
        "usages": {"limit_week_total": {"used_ratio": 0.15}},
    }
    client = _client_for(body)
    async with client:
        report = await fetch_usage(client, "kimi", access_token="tok")
    assert report is not None
    assert [limit.id for limit in report.limits] == ["kimi:0"]


#: The legacy SuperGrok weekly billing shape (``?format=credits``). Amounts are
#: WRAPPED objects, which is what the old bare-number read lost.
XAI_WEEKLY_BODY = {
    "config": {
        "currentPeriod": {
            "start": "2026-08-01T00:00:00Z",
            "end": "2026-08-08T00:00:00Z",
            "type": "PERIOD_TYPE_WEEK",
        },
        "creditUsagePercent": 42,
        "productUsage": [{"product": "GrokBuild", "usagePercent": 10}],
        "onDemandCap": {"val": 100},
        "onDemandUsed": {"val": 25},
    }
}

#: The unified-billing monthly shape, served on the BARE billing URL.
XAI_MONTHLY_BODY = {
    "config": {
        "billingPeriodStart": "2026-08-01T00:00:00Z",
        "billingPeriodEnd": "2026-09-01T00:00:00Z",
        "monthlyLimit": {"val": 300},
        "used": {"val": 120},
    }
}


@pytest.mark.asyncio
async def test_xai_weekly_credits_and_per_product_rows() -> None:
    """A per-product row is a tier row: spending Grok Build does not stop the
    rest of the subscription."""
    client = _client_for(XAI_WEEKLY_BODY)
    async with client:
        report = await fetch_usage(client, "xai", access_token="tok")
    assert report is not None
    by_id = {limit.id: limit for limit in report.limits}
    assert by_id["xai:credits:1w"].amount.fraction() == pytest.approx(0.42)
    assert by_id["xai:credits:1w"].shared is True
    product = by_id["xai:product:grokbuild:1w"]
    assert product.amount.fraction() == pytest.approx(0.10)
    assert product.tier == "grokbuild"
    assert product.shared is False
    assert by_id["xai:credits:1w"].resets_at_ms == 1_786_147_200_000


@pytest.mark.asyncio
async def test_xai_unwraps_the_val_object_its_amounts_arrive_in() -> None:
    """The regression: ``monthlyLimit``/``used`` are ``{"val": N}``. Read as bare
    numbers they coerced to None, so a unified-billing account rendered a label
    with no numbers — a row that looks like a working feature and says nothing."""
    client = _client_for(XAI_MONTHLY_BODY)
    async with client:
        report = await fetch_usage(client, "xai", access_token="tok")
    assert report is not None
    monthly = next(limit for limit in report.limits if limit.id == "xai:included:1mo")
    assert monthly.amount.used == pytest.approx(120.0)
    assert monthly.amount.limit == pytest.approx(300.0)
    assert monthly.amount.fraction() == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_xai_reports_the_on_demand_cap_that_backs_an_empty_plan() -> None:
    """Whether on-demand headroom exists is the difference between "wait for the
    reset" and "keep working", so it is a row rather than a footnote."""
    client = _client_for(XAI_WEEKLY_BODY)
    async with client:
        report = await fetch_usage(client, "xai", access_token="tok")
    assert report is not None
    on_demand = next(limit for limit in report.limits if limit.id == "xai:on-demand")
    assert on_demand.amount.fraction() == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_xai_falls_back_to_the_monthly_url_for_a_unified_account() -> None:
    """xAI serves two shapes on one endpoint: the credits URL answers with no
    weekly percentage for a unified account, and the monthly quota is only on the
    bare URL. Probing one alone leaves half the accounts with an empty report."""
    bodies = {"credits": {"config": {"isUnifiedBillingUser": True}}, "bare": XAI_MONTHLY_BODY}
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        key = "credits" if "format=credits" in str(request.url) else "bare"
        return httpx.Response(200, json=bodies[key])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(client, "xai", access_token="tok")
    assert report is not None
    assert any("format=credits" in url for url in urls)
    assert any("format=credits" not in url for url in urls)
    assert [limit.id for limit in report.limits] == ["xai:included:1mo"]


@pytest.mark.asyncio
async def test_xai_asks_once_when_the_weekly_shape_answers() -> None:
    """The common case stays one request: a second probe per `/usage` is a
    round trip spent to learn nothing."""
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, json=XAI_WEEKLY_BODY)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(client, "xai", access_token="tok")
    assert report is not None
    assert len(urls) == 1, urls


#: Verbatim production bodies captured 2026-08-18 from a live SuperGrok account
#: on unified billing whose plan is NOT metered against a numeric cap: the
#: credits URL answers with no ``creditUsagePercent`` at all, and the bare URL
#: reports ``monthlyLimit: 0`` while ``used`` keeps counting. Every window
#: parser rejected both shapes, the report collapsed to None, and xai was the
#: one logged-in provider missing from the usage view — the regression these
#: fixtures pin.
XAI_UNIFIED_CREDITS_BODY = {
    "config": {
        "currentPeriod": {
            "type": "USAGE_PERIOD_TYPE_WEEKLY",
            "start": "2026-08-16T10:03:37.905824+00:00",
            "end": "2026-08-23T10:03:37.905824+00:00",
        },
        "onDemandCap": {"val": 0},
        "onDemandUsed": {"val": 0},
        "isUnifiedBillingUser": True,
        "prepaidBalance": {"val": 0},
        "billingPeriodStart": "2026-08-16T10:03:37.905824+00:00",
        "billingPeriodEnd": "2026-08-23T10:03:37.905824+00:00",
    }
}
XAI_UNIFIED_MONTHLY_BODY = {
    "config": {
        "monthlyLimit": {"val": 0},
        "used": {"val": 443},
        "onDemandCap": {"val": 0},
        "billingPeriodStart": "2026-08-01T00:00:00+00:00",
        "billingPeriodEnd": "2026-09-01T00:00:00+00:00",
    }
}


@pytest.mark.asyncio
async def test_xai_uncapped_unified_account_still_reports_its_spend() -> None:
    """The regression: an answering account vanished from the panel.

    A unified-billing plan with no metered cap answers ``monthlyLimit: 0`` with
    a live ``used`` counter. Requiring a positive cap dropped the row, nothing
    else survived, and ``fetch_xai_oauth`` returned None — which the panel
    cannot tell apart from a missing credential."""
    bodies = {"credits": XAI_UNIFIED_CREDITS_BODY, "bare": XAI_UNIFIED_MONTHLY_BODY}

    def handler(request: httpx.Request) -> httpx.Response:
        key = "credits" if "format=credits" in str(request.url) else "bare"
        return httpx.Response(200, json=bodies[key])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(client, "xai", access_token="tok")
    assert report is not None
    row = next(limit for limit in report.limits if limit.id == "xai:usage:1mo")
    assert row.amount.used == pytest.approx(443.0)
    # No cap means no denominator: the row must stay unmeasurable rather than
    # invent a fraction, so quota health keeps answering "unknown".
    assert row.amount.fraction() is None
    assert row.shared is True
    assert report.notes is not None and "unified billing" in report.notes


@pytest.mark.asyncio
async def test_xai_uncapped_note_survives_a_credits_url_failure() -> None:
    """Partial failure: the credits URL 401s but the bare monthly URL answers.

    The bare body carries ``isUnifiedBillingUser`` too, so the unified signal
    must be derived from the *effective* config after both URLs are tried. A
    version that read the flag only from the credits config left this row
    unmeasurable with ``notes=None`` — a dotted bar with no reason, exactly the
    rendering-defect outcome the note exists to prevent."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "format=credits" in str(request.url):
            return httpx.Response(401, json={})
        # The bare monthly body must self-identify as unified for the note to
        # fire, mirroring what production returns on this URL.
        body = {"config": {**XAI_UNIFIED_MONTHLY_BODY["config"], "isUnifiedBillingUser": True}}
        return httpx.Response(200, json=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(client, "xai", access_token="tok")
    assert report is not None
    row = next(limit for limit in report.limits if limit.id == "xai:usage:1mo")
    assert row.amount.used == pytest.approx(443.0)
    assert row.amount.fraction() is None
    assert report.notes == "unified billing — spend is reported without a metered cap"


@pytest.mark.asyncio
async def test_xai_answered_but_empty_shape_reports_a_note_not_none() -> None:
    """An endpoint that ANSWERS with nothing renderable is still an account.

    Only a transport failure or dead token may collapse to None; a well-formed
    config with no numbers keeps the provider block on screen with a note, so
    the user reads "nothing to meter" instead of suspecting their login."""
    empty = {"config": {"isUnifiedBillingUser": True}}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=empty)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(client, "xai", access_token="tok")
    assert report is not None
    assert report.limits == []
    assert report.notes == "unified billing — no metered windows reported"


@pytest.mark.asyncio
async def test_xai_transport_failure_still_returns_none() -> None:
    """The None path must survive the empty-report change: a 401 on both URLs
    is a credential problem, and reporting it as an empty account block would
    hide exactly the failure the user needs to act on."""
    client = _client_for({}, status=401)
    async with client:
        report = await fetch_usage(client, "xai", access_token="dead")
    assert report is None


@pytest.mark.asyncio
async def test_oauth_provider_without_token_returns_none() -> None:
    # OAuth-only provider with no access token -> None (no report).
    client = _client_for({})
    async with client:
        report = await fetch_usage(client, "anthropic", api_key="sk-key")
    assert report is None


@pytest.mark.asyncio
async def test_unknown_provider_returns_none() -> None:
    client = _client_for({})
    async with client:
        report = await fetch_usage(client, "nonsense", api_key="k")
    assert report is None


def test_usage_supported() -> None:
    assert usage_supported("openrouter") is True
    assert usage_supported("deepseek") is True
    assert usage_supported("nonsense") is False
    # `zai` previously had a working fetcher and no ProviderDefinition, so no code
    # path could ever supply its credential. It is supported now because the
    # registry entry, the credential path and the fetcher landed together.
    assert usage_supported("zai") is True


def test_usage_kinds_distinguishes_no_endpoint_from_no_credential() -> None:
    """Those look identical in an empty table, and only the second is actionable."""
    from local_operator.providers.usage import usage_kinds

    assert usage_kinds("anthropic") == (True, True)  # OAuth quota + local metered API-key spend
    assert usage_kinds("openai") == (True, True)
    assert usage_kinds("xai") == (True, True)
    assert usage_kinds("openrouter") == (True, True)  # OAuth-minted key and API key share route
    assert usage_kinds("kimi") == (True, True)  # both routes
    assert usage_kinds("google") == (False, True)  # AI Studio metered ledger spend, no OAuth route
    assert usage_kinds("google-vertex") == (
        False,
        True,
    )  # metered cloud spend, no OAuth quota route
    assert usage_kinds("google-ai-ultra") == (True, False)  # passive subscription observation only
    assert usage_kinds("ollama") == (False, False)  # self-hosted local: never metered


def test_the_advertised_set_is_the_dispatch_table() -> None:
    """`USAGE_PROVIDERS` is the set that gates the UI, so a hand-maintained copy of
    the dispatch table drifting one way silently unreaches a provider with a
    working fetcher and the other way advertises one no fetcher serves. Derived,
    it cannot drift.

    (`OAUTH_USAGE_PROVIDERS` was deleted rather than derived: the question it
    answered — "OAuth-only?" — is `usage_kinds`, which is what the one caller
    already calls.)
    """
    from local_operator.providers import usage as usage_mod

    assert usage_mod.USAGE_PROVIDERS == frozenset(usage_mod._FETCHERS)
    assert usage_mod.PASSIVE_USAGE_PROVIDERS <= usage_mod.USAGE_PROVIDERS
    # Muse and Google AI Ultra join the live fetchers with passive observation
    # routes: without dispatch entries, signed-in accounts disappear from
    # usage_kinds and every usage surface.
    assert {
        "radient",
        "openrouter",
        "deepseek",
        "kimi",
        "anthropic",
        "openai",
        "xai",
        "google",
        "google-vertex",
        "bedrock",
        "mistral",
        "together",
    } <= usage_mod.USAGE_PROVIDERS
    assert "ollama" not in usage_mod.USAGE_PROVIDERS
    assert not hasattr(usage_mod, "OAUTH_USAGE_PROVIDERS")


@pytest.mark.asyncio
async def test_google_ai_ultra_passive_observation_dispatches_without_http() -> None:
    """Google AI Ultra registers an OAuth passive route and never probes the network."""
    from local_operator.providers.usage import google_ai_ultra_usage_report, usage_kinds

    assert usage_kinds("google-ai-ultra") == (True, False)

    now = int(time.time() * 1000)
    creds: dict[str, Any] = {
        "allowance_observation": {
            "observed_at": now - 1_000,
            "resets_at": now + 3_600_000,
        }
    }

    def forbid_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected HTTP request: {request.method} {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(forbid_network)) as client:
        with_token = await fetch_usage(
            client,
            "google-ai-ultra",
            access_token="synthetic-oauth",
            oauth_creds=creds,
        )
        without_token = await fetch_usage(
            client,
            "google-ai-ultra",
            oauth_creds=creds,
        )
        unknown_report = await fetch_usage(
            client,
            "google-ai-ultra",
            access_token="synthetic-oauth",
        )
        api_key_only = await fetch_usage(
            client,
            "google-ai-ultra",
            api_key="not-an-oauth-login",
        )

    expected = google_ai_ultra_usage_report(creds)
    assert with_token == expected
    assert without_token == expected
    assert with_token is not None
    assert with_token.provider == "google-ai-ultra"
    assert len(with_token.limits) == 1
    assert with_token.limits[0].id == "google-ai-ultra:monthly"
    assert unknown_report == google_ai_ultra_usage_report({})
    assert api_key_only is None


@pytest.mark.asyncio
async def test_failure_is_not_a_crash() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={})

    client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    async with client:
        report = await fetch_usage(client, "openrouter", api_key="k")
    assert report is None


def test_usage_amount_fraction_precedence() -> None:
    # Explicit used_fraction wins over derived used/limit.
    a = UsageAmount(used=50, limit=100, used_fraction=0.25)
    assert a.fraction() == pytest.approx(0.25)
    # Derive from used/limit when no explicit fraction.
    b = UsageAmount(used=25, limit=100)
    assert b.fraction() == pytest.approx(0.25)
    # Derive from used+remaining when limit absent.
    c = UsageAmount(used=10, remaining=90)
    assert c.fraction() == pytest.approx(0.1)
    # Nothing measurable -> None.
    assert UsageAmount(used=10).fraction() is None


def test_usage_amount_status_thresholds() -> None:
    assert UsageAmount(used_fraction=0.5).status() == "ok"
    assert UsageAmount(used_fraction=0.9).status() == "warning"
    assert UsageAmount(used_fraction=1.0).status() == "exhausted"
    assert UsageAmount().status() == "unknown"


def test_usage_limit_effective_status_defaults_to_amount() -> None:
    limit = UsageLimit(id="x", label="x", amount=UsageAmount(used_fraction=0.95))
    assert limit.effective_status() == "warning"
    explicit = UsageLimit(id="y", label="y", amount=UsageAmount(), status="ok")
    assert explicit.effective_status() == "ok"


# ---------------------------------------------------------------------------
# QwenCloud Token Plan (alibaba-token-plan): management-OAuth BSS gateway.
# ---------------------------------------------------------------------------


def _qwencloud_client(
    responses_by_action: dict[str, dict[str, Any]], requests: list[httpx.Request] | None = None
) -> httpx.AsyncClient:
    """Route official-gateway posts by their ``action``."""

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        body = json.loads(request.content) if request.content else {}
        canned = responses_by_action.get(str(body.get("action")), {"code": "200", "data": {}})
        return httpx.Response(200, json=canned)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _qwencloud_fr_rows(commodity: str) -> dict[str, Any]:
    if commodity == "sfm_tokenplanpersonal_dp_intl":
        return {
            "code": "200",
            "data": {
                "Data": [
                    {
                        "Status": {"Code": "valid"},
                        "InitCapacityBaseValue": 10_000,
                        "CurrCapacityBaseValue": 2_500,
                        "EndTime": 1_800_100_000_000,
                        "TemplateName": "Token Plan Individual Standard",
                    }
                ]
            },
        }
    if commodity == "sfm_tokenplanteamsaddon_dp_intl":
        return {
            "code": "200",
            "data": {"Data": [{"Status": "valid", "CurrCapacityBaseValue": 20_000}]},
        }
    return {"code": "200", "data": {"Data": []}}


def _qwencloud_console_client(
    payload: dict[str, Any],
    requests: list[httpx.Request] | None = None,
    status: int = 200,
) -> httpx.AsyncClient:
    """Canned console-gateway responses, recording the full request objects.

    The existing helpers cannot serve these tests. ``_client_for`` (:31)
    discards the request entirely and ``_recording_client`` (:40) keeps only
    ``str(request.url)``, but the console contract lives in the BODY and the
    HEADERS -- the form encoding, the nested ``params`` JSON and the single
    cookie -- so the whole ``httpx.Request`` has to survive. ``_qwencloud_client``
    (:1567) does read the body, but as ``json.loads(request.content)``, and
    this gateway takes ``application/x-www-form-urlencoded``, so it raises
    before it can route anything. Decoding is ``_console_form``'s job.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _console_form(request: httpx.Request) -> dict[str, Any]:
    """The decoded form body, with ``params`` parsed back out of its JSON string.

    ``keep_blank_values`` is load-bearing, not defensive: the fetcher sends
    ``sec_token`` as an empty string (the gateway echoes it and never
    validates it), and ``parse_qs`` DROPS blank values by default. Without
    this flag the helper silently hides a key the request really carries, so
    an assertion on the body's key set fails against a correct fetcher.
    """
    form = {k: v[0] for k, v in parse_qs(request.content.decode(), keep_blank_values=True).items()}
    if "params" in form:
        form["params"] = json.loads(form["params"])
    return form


#: Verbatim production body captured 2026-09-11 from a live personal Token
#: Plan account (requestIds redacted; every other field, including all 15
#: digits of the fraction, is as captured). `per1WeekPercentage` is a
#: FRACTION USED (0.2405 == 24.05%
#: used, 75.95% remaining), not a 0-100 percentage, and `per1WeekResetTime`
#: is epoch MILLISECONDS. Reading either the way the sibling fields elsewhere
#: in this module read is the regression this body pins.
QWENCLOUD_CONSOLE_BODY = {
    "code": "200",
    "data": {
        "DataV2": {
            "ret": ["SUCCESS::接口调用成功"],
            "data": {
                "msg": "Success.",
                "code": "SUCCESS",
                "data": {
                    "per1WeekResetTime": 1789746540000,
                    "per1WeekPercentage": 0.240515384368425,
                },
                "requestId": "captured-request-id",
                "success": True,
            },
        },
        "success": True,
        "httpStatus": 200,
        "errorCode": "",
        "api": "zeldaHttp.apikeyMgr./tokenplan/personal/api/v2/usage",
        "errorMsg": "",
    },
    "httpStatusCode": "200",
    "requestId": "captured-request-id",
    "successResponse": True,
}


def _console_body_with_outer_success(value: Any, present: bool = True) -> dict[str, Any]:
    """The captured body with ONLY the outer ``data.success`` flag altered.

    Everything below it stays valid and populated, which is the whole point:
    a body that also loses its ``DataV2`` is rejected by the isinstance guard
    one line later, so it would pass this test no matter what the outer check
    did. Only a fully-populated body can prove the outer check is what
    rejected it.
    """
    body = json.loads(json.dumps(QWENCLOUD_CONSOLE_BODY))
    if present:
        body["data"]["success"] = value
    else:
        del body["data"]["success"]
    return body


#: The same endpoint with an expired or absent session cookie, captured the
#: same day: HTTP **200** carrying a FAILURE. `code` is still "200" and
#: `successResponse` is still true -- only `data.success` is false. (The
#: capture was truncated before `successResponse`, so that one field is
#: asserted rather than captured; it is inert, since the parser rejects on
#: `data.success` long before reading it.) A
#: status-code check, or the sibling BSS helper's `payload["code"] != "200"`
#: check, both read this as data and report a fabricated window.
QWENCLOUD_CONSOLE_NOT_LOGGED_IN = {
    "code": "200",
    "data": {
        "success": False,
        "httpStatus": 200,
        "errorCode": "BailianGateway.Login.NotLogined",
        "api": "zeldaHttp.apikeyMgr./tokenplan/personal/api/v2/usage",
        "errorMsg": "BailianGateway.Login.NotLogined",
    },
    "httpStatusCode": "200",
    "requestId": "captured-request-id",
    "successResponse": True,
}


@pytest.mark.asyncio
async def test_qwencloud_token_plan_personal_window_and_packs() -> None:
    """The personal commodity is the 7-day credit window; add-on instances are
    Credit Packs outside every window. QwenCloud documents no 5-hour Token Plan
    window, so none may appear even though the console gateway has one."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        if body.get("action") == "QuerySubscriptionGray":
            return httpx.Response(200, json={"code": "200", "data": {"IsGray": False}})
        if body.get("action") == "DescribeFrInstances":
            return httpx.Response(200, json=_qwencloud_fr_rows(body["params"]["CommodityCode"]))
        return httpx.Response(200, json={"code": "200", "data": {}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(
            client,
            "alibaba-token-plan",
            access_token="sk-sp-wire-key",
            oauth_creds={"access": "mgmt-token"},
        )

    assert report is not None
    assert report.provider == "alibaba-token-plan"
    assert [(limit.id, limit.label) for limit in report.limits] == [
        ("credits-7d", "7 Day Credits"),
        ("credits-packs", "Credit Packs"),
    ]
    window = report.limits[0]
    assert window.amount.used == 7_500
    assert window.amount.limit == 10_000
    assert window.amount.remaining == 2_500
    assert window.resets_at_ms == 1_800_100_000_000
    assert window.shared is True
    assert report.limits[1].amount.remaining == 20_000
    assert report.limits[1].paid_usable()
    window.amount.used_fraction = 1.0
    assert usage_health(report, "qwen-coder").state == "healthy"
    assert usage_health(report, "qwen-coder").remaining_fraction is None

    # Every gateway call carries the MANAGEMENT token, not the wire key.
    assert len(requests) == 4  # gray + addon + teams + personal
    for request in requests:
        assert request.url == "https://cli.qwencloud.com/data/v2/api.json"
        assert request.headers["Authorization"] == "Bearer mgmt-token"
    gray_body = json.loads(requests[0].content)
    assert gray_body == {
        "product": "BssOpenAPI-V3",
        "action": "QuerySubscriptionGray",
        "region": "ap-southeast-1",
        "params": {},
    }
    personal_bodies = [
        json.loads(request.content)
        for request in requests
        if json.loads(request.content)["action"] == "DescribeFrInstances"
        and json.loads(request.content)["params"]["CommodityCode"]
        == "sfm_tokenplanpersonal_dp_intl"
    ]
    assert personal_bodies[0]["params"] == {
        "Group": "tokenPlan",
        "CommodityCode": "sfm_tokenplanpersonal_dp_intl",
        "PageNum": "1",
        "PageSize": "10",
    }


@pytest.mark.asyncio
async def test_qwencloud_token_plan_team_seat_summary_is_monthly() -> None:
    """Seat-migrated (gray) accounts answer through GetSeatSubscriptionSummary."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("action") == "QuerySubscriptionGray":
            return httpx.Response(200, json={"code": "200", "data": {"IsGray": True}})
        if body.get("action") == "GetSeatSubscriptionSummary":
            return httpx.Response(
                200,
                json={
                    "code": "200",
                    "data": {
                        "Data": {
                            "SubscriptionGroupList": [
                                {"EquityList": [{"TotalValue": "25000", "SurplusValue": "10000"}]}
                            ],
                            "EndTime": 1_800_200_000_000,
                            "PlanName": "Token Plan Team Pro",
                        }
                    },
                },
            )
        return httpx.Response(200, json={"code": "200", "data": {"Data": []}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(
            client,
            "alibaba-token-plan",
            access_token="sk-sp-wire-key",
            oauth_creds={"access": "mgmt-token"},
        )

    assert report is not None
    assert [(limit.id, limit.amount.used, limit.amount.limit) for limit in report.limits] == [
        ("credits-monthly", 15_000.0, 25_000.0)
    ]
    assert report.limits[0].resets_at_ms == 1_800_200_000_000


@pytest.mark.asyncio
async def test_qwencloud_token_plan_needs_the_management_token_from_the_raw_row() -> None:
    """``access_token`` is the wire-mapped sk-sp key; without the raw row's
    ``access`` there is nothing valid to authenticate with, and no request may
    leave the process."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"code": "200", "data": {}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(
            client, "alibaba-token-plan", access_token="sk-sp-wire-key", oauth_creds=None
        )
    assert report is None
    assert requests == []


@pytest.mark.asyncio
async def test_qwencloud_token_plan_fails_closed_on_console_need_login() -> None:
    """A dead management token gets code "ConsoleNeedLogin" inside HTTP 200."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"code": "ConsoleNeedLogin", "message": "You need to log in."}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(
            client,
            "alibaba-token-plan",
            access_token="sk-sp-wire-key",
            oauth_creds={"access": "expired-mgmt"},
        )
    assert report is None


@pytest.mark.asyncio
async def test_qwencloud_console_reports_the_personal_seven_day_window() -> None:
    """The console gateway is the only route that sees a personal Token Plan:
    for this account BSS answers IsGray true with an empty seat summary and
    zero instances on every commodity, so the 7-day window exists nowhere
    else. The vendor sends a FRACTION used; the panel needs a percentage."""
    requests: list[httpx.Request] = []
    client = _qwencloud_console_client(QWENCLOUD_CONSOLE_BODY, requests)
    async with client:
        report = await fetch_usage(
            client,
            "alibaba-token-plan",
            extra_creds={"ticket": "fake-console-ticket"},
        )

    assert report is not None
    assert report.provider == "alibaba-token-plan"
    assert [(limit.id, limit.label) for limit in report.limits] == [("credits-7d", "7 Day Credits")]
    window = report.limits[0]
    assert window.amount.used == pytest.approx(24.0515384368425)
    assert window.amount.limit == 100.0
    assert window.amount.remaining == pytest.approx(75.9484615631575)
    assert window.amount.unit == "percent"
    assert window.amount.fraction() == pytest.approx(0.240515384368425)
    assert window.resets_at_ms == 1_789_746_540_000
    assert window.window == "7d"
    assert window.shared is True


@pytest.mark.asyncio
async def test_qwencloud_console_sends_one_form_post_with_only_the_ticket() -> None:
    """The request shape IS the contract here: the gateway takes a form body
    with the real call nested as a JSON string, and authenticates on exactly
    one cookie. A JSON post is rejected, and a second credential riding along
    would widen what a read-only usage probe spends."""
    requests: list[httpx.Request] = []
    client = _qwencloud_console_client(QWENCLOUD_CONSOLE_BODY, requests)
    async with client:
        report = await fetch_usage(
            client,
            "alibaba-token-plan",
            extra_creds={"ticket": "fake-console-ticket"},
        )

    assert report is not None
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://cs-data.qwencloud.com/data/api.json"
    assert request.headers["content-type"].startswith("application/x-www-form-urlencoded")
    form = _console_form(request)
    # The blank `sec_token` is part of the body and must survive decoding; see
    # `_console_form` on why the default `parse_qs` would hide it here.
    assert set(form) == {"product", "action", "region", "sec_token", "params"}
    assert form["product"] == "sfm_bailian"
    assert form["action"] == "IntlBroadScopeAspnGateway"
    assert form["region"] == "ap-southeast-1"
    assert form["sec_token"] == ""
    assert form["params"]["Api"] == ("zeldaHttp.apikeyMgr./tokenplan/personal/api/v2/usage")
    assert form["params"]["V"] == "1.0"
    assert form["params"]["Data"]["cornerstoneParam"]["productCode"] == "p_efm"
    # One cookie, and it is the only credential on the request. No Bearer:
    # the management token is refused by this host outright.
    assert request.headers["cookie"] == "login_qwencloud_ticket=fake-console-ticket"
    assert "authorization" not in request.headers
    # The gateway is a browser endpoint and checks these against its CORS
    # rules; they are part of the request shape, not decoration.
    assert request.headers["origin"] == "https://home.qwencloud.com"
    assert request.headers["referer"] == (
        "https://home.qwencloud.com/analytics/token-plan/individual"
    )
    # No synthesized user-agent: httpx's own default is what goes out, and
    # faking a browser string here would be a claim the fetcher cannot back.
    assert "chrome" not in request.headers.get("user-agent", "").lower()


@pytest.mark.asyncio
async def test_qwencloud_console_does_not_persist_the_cookie_on_the_shared_client() -> None:
    """The client is owned by the CALLER and reused across every provider in
    one `/usage` refresh. A full-account console session cookie left in its
    jar would ride along on the next provider's request, so the ticket is
    passed per-request and the jar must come back empty.

    Two ways of sending it are ruled out, and the empty jar only catches one.
    `client.cookies.set(...)` populates the jar, so the assert below fails.
    Per-request `cookies=` does NOT reach the jar under httpx 0.28 -- it
    raises `DeprecationWarning` instead (and is dropped outright in 1.x), so
    the jar assert alone would pass on it. CI runs bare `pytest` with no
    `filterwarnings` configured, which is why the warning is promoted to an
    error HERE rather than left to a `-W` flag someone has to remember.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        client = _qwencloud_console_client(QWENCLOUD_CONSOLE_BODY)
        async with client:
            report = await fetch_usage(
                client,
                "alibaba-token-plan",
                extra_creds={"ticket": "fake-console-ticket"},
            )
            assert report is not None
            assert dict(client.cookies) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["alibaba-token-plan", "alibaba-token-plan-oauth"])
async def test_qwencloud_console_reaches_both_spellings_of_the_provider(provider) -> None:
    """`alibaba-token-plan-oauth` is a login FLAVOUR of `alibaba-token-plan`,
    not a second provider: `credential_provider_id` maps it onto the base id
    and the console ticket is stored once, under that base id. Both spellings
    are live keys in `_FETCHERS`, so a console route gated on the bare
    literal would silently stop reporting for anyone who signed in via OAuth
    -- and nothing else in the suite would catch it.
    """
    requests: list[httpx.Request] = []
    client = _qwencloud_console_client(QWENCLOUD_CONSOLE_BODY, requests)
    async with client:
        report = await fetch_usage(client, provider, extra_creds={"ticket": "fake-console-ticket"})

    assert report is not None
    assert len(requests) == 1
    assert "cs-data.qwencloud.com" in str(requests[0].url)
    assert [limit.id for limit in report.limits] == ["credits-7d"]
    assert report.limits[0].amount.used == pytest.approx(24.0515384368425)
    # The report is filed under the id the credential is STORED under, which is
    # the base id for either spelling -- one account, not two half-filled ones.
    assert report.provider == "alibaba-token-plan"


@pytest.mark.asyncio
async def test_qwencloud_console_fails_closed_on_a_two_hundred_carrying_not_logined() -> None:
    """An expired session cookie answers HTTP 200 with `code: "200"` and
    `successResponse: true` -- only `data.success`, the OUTER of the two
    success flags (the source's `outer`, not the one inside `DataV2`). Both
    the status check every sibling fetcher makes and `_qwencloud_bss_call`'s
    `payload["code"] != "200"` check pass on this body, so a parser built to
    either pattern reports a fabricated window from a dead credential."""
    client = _qwencloud_console_client(QWENCLOUD_CONSOLE_NOT_LOGGED_IN)
    async with client:
        report = await fetch_usage(
            client,
            "alibaba-token-plan",
            extra_creds={"ticket": "fake-console-ticket"},
        )
    assert report is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_creds",
    [None, {}, {"ticket": ""}, {"project_id": "qwencloud-console:personal"}],
)
async def test_qwencloud_console_without_a_ticket_sends_nothing(extra_creds) -> None:
    """No stored cookie means no request leaves the process -- not a request
    that fails. A probe fired with an empty credential would be answered with
    NotLogined, which is indistinguishable from an expired one and costs a
    round trip to learn nothing."""
    requests: list[httpx.Request] = []
    client = _qwencloud_console_client(QWENCLOUD_CONSOLE_BODY, requests)
    async with client:
        report = await fetch_usage(client, "alibaba-token-plan", extra_creds=extra_creds)
    assert report is None
    assert requests == []


@pytest.mark.asyncio
async def test_qwencloud_console_ignores_the_other_stored_row_fields() -> None:
    """The stored console row carries bookkeeping the CLI writes beside the
    ticket (`project_id`, `captured_at`). The fetcher reads `ticket` and
    nothing else, so a row growing a field never changes the request."""
    requests: list[httpx.Request] = []
    client = _qwencloud_console_client(QWENCLOUD_CONSOLE_BODY, requests)
    async with client:
        report = await fetch_usage(
            client,
            "alibaba-token-plan",
            extra_creds={
                "ticket": "fake-console-ticket",
                "project_id": "qwencloud-console:personal",
                "captured_at": 1_789_000_000_000,
            },
        )

    assert report is not None
    assert len(requests) == 1
    form = _console_form(requests[0])
    assert "project_id" not in form
    assert "captured_at" not in form
    assert requests[0].headers["cookie"] == "login_qwencloud_ticket=fake-console-ticket"


@pytest.mark.asyncio
async def test_qwencloud_console_falls_through_to_bss_and_never_doubles_the_window() -> None:
    """Console first, BSS only when console returns None. Both routes build a
    `credits-7d` limit, so they are safe only because they are mutually
    exclusive per fetch: a fall-through that ran both would append the same id
    twice and the panel would render one window as two."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "cs-data" in str(request.url):
            # A teams account: the personal endpoint has nothing to report.
            return httpx.Response(200, json=QWENCLOUD_CONSOLE_NOT_LOGGED_IN)
        body = json.loads(request.content)
        if body.get("action") == "QuerySubscriptionGray":
            return httpx.Response(200, json={"code": "200", "data": {"IsGray": False}})
        if body.get("action") == "DescribeFrInstances":
            return httpx.Response(200, json=_qwencloud_fr_rows(body["params"]["CommodityCode"]))
        return httpx.Response(200, json={"code": "200", "data": {}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(
            client,
            "alibaba-token-plan",
            access_token="sk-sp-wire-key",
            oauth_creds={"access": "mgmt-token"},
            extra_creds={"ticket": "fake-console-ticket"},
        )

    assert report is not None
    ids = [limit.id for limit in report.limits]
    assert ids == ["credits-7d", "credits-packs"]
    assert len(ids) == len(set(ids))
    # The console host was tried FIRST, then the BSS gateway answered.
    assert "cs-data.qwencloud.com" in seen[0]
    assert any("cli.qwencloud.com" in url for url in seen[1:])


@pytest.mark.asyncio
async def test_qwencloud_console_wins_over_bss_when_both_could_answer() -> None:
    """Ordering is not arbitrary: `fetch_usage` returns on the first route it can
    attempt, with no fall-through between the OAuth and API-key pair. For the
    account shape this exists to serve -- IsGray true, empty seat summary,
    TotalCount 0 on every commodity -- BSS answers None (`_qwencloud_credits_limit`
    bails on total == 0, so `limits` stays empty and the fetcher's
    `... if limits else None` fires), so BSS first would end the fetch there and
    this route would never run. Console-first with a None fall-through is what
    makes the personal 7-day window reachable at all, and the same fall-through
    keeps a teams account -- where the personal endpoint is absent or zero -- on
    BSS's monthly window."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "cs-data" in str(request.url):
            return httpx.Response(200, json=QWENCLOUD_CONSOLE_BODY)
        return httpx.Response(200, json={"code": "200", "data": {"IsGray": True}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(
            client,
            "alibaba-token-plan",
            access_token="sk-sp-wire-key",
            oauth_creds={"access": "mgmt-token"},
            extra_creds={"ticket": "fake-console-ticket"},
        )

    assert report is not None
    assert [limit.id for limit in report.limits] == ["credits-7d"]
    assert report.limits[0].amount.unit == "percent"
    # Only the console host was asked; BSS never ran.
    assert all("cs-data" in url for url in seen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"code": "200"},
        {"code": "200", "data": {"success": True}},
        {"code": "200", "data": {"success": True, "DataV2": {}}},
        {"code": "200", "data": {"success": True, "DataV2": {"data": {"success": False}}}},
        # Truthy but not `True`. Only the INNER case is actually pinned here:
        # the outer one below has an empty inner `data`, so it returns None
        # whatever the outer check does. The outer envelope is pinned on its
        # own, with every deeper level populated, in
        # `test_qwencloud_console_fails_closed_on_the_outer_envelope_alone`.
        {"code": "200", "data": {"success": 1, "DataV2": {"data": {"success": True, "data": {}}}}},
        {
            "code": "200",
            "data": {
                "success": True,
                "DataV2": {"data": {"success": "true", "data": {"per1WeekPercentage": 0.5}}},
            },
        },
        # Every envelope right, the number missing.
        {
            "code": "200",
            "data": {"success": True, "DataV2": {"data": {"success": True, "data": {}}}},
        },
        # Every envelope right, the number unparseable.
        {
            "code": "200",
            "data": {
                "success": True,
                "DataV2": {
                    "data": {"success": True, "data": {"per1WeekPercentage": "not-a-number"}}
                },
            },
        },
    ],
)
async def test_qwencloud_console_fails_closed_on_a_partial_envelope(body) -> None:
    """Four nested envelopes with `data` at three levels and `success` at two.
    Any of them missing means the answer is not the one asked for, and a
    report built from a partial parse is worse than no report: it renders as
    a real number."""
    client = _qwencloud_console_client(body)
    async with client:
        report = await fetch_usage(
            client, "alibaba-token-plan", extra_creds={"ticket": "fake-console-ticket"}
        )
    assert report is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "body"),
    [
        ("false", _console_body_with_outer_success(False)),
        ("absent", _console_body_with_outer_success(None, present=False)),
        ("truthy-int", _console_body_with_outer_success(1)),
        ("truthy-str", _console_body_with_outer_success("true")),
    ],
)
async def test_qwencloud_console_fails_closed_on_the_outer_envelope_alone(label, body) -> None:
    """The OUTER ``data.success`` must reject on its own, with every deeper
    envelope intact and the number present.

    This is the degraded answer the partial-envelope cases cannot reach: those
    bodies also lack a populated ``DataV2``, so the isinstance guard one line
    later rejects them whatever the outer check does -- they pass for an
    unrelated reason. A gateway answering with a POPULATED ``DataV2`` and
    ``data.success: false`` renders 24% from a failed call otherwise.

    The truthy cases pin the ``is True`` identity specifically: a ``== True``
    read admits ``1``, a bare truthiness read admits both ``1`` and
    ``"true"``, and replacing the check with the sibling BSS helper's
    ``payload["code"] != "200"`` admits all of them -- that last one being the
    exact trap named in ``QWENCLOUD_CONSOLE_NOT_LOGGED_IN``'s own comment.
    """
    client = _qwencloud_console_client(body)
    async with client:
        report = await fetch_usage(
            client, "alibaba-token-plan", extra_creds={"ticket": "fake-console-ticket"}
        )
    assert report is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", [0, -5, None, "not-a-number", ""])
async def test_qwencloud_console_drops_an_unusable_reset_time(reset) -> None:
    """A reset time is a countdown the panel renders: 0, negative or garbage
    would render as 1970 or a negative duration. The window itself is still
    real, so the row survives with no countdown rather than being dropped."""
    body = json.loads(json.dumps(QWENCLOUD_CONSOLE_BODY))
    body["data"]["DataV2"]["data"]["data"]["per1WeekResetTime"] = reset
    client = _qwencloud_console_client(body)
    async with client:
        report = await fetch_usage(
            client, "alibaba-token-plan", extra_creds={"ticket": "fake-console-ticket"}
        )

    assert report is not None
    assert report.limits[0].resets_at_ms is None
    assert report.limits[0].amount.used == pytest.approx(24.0515384368425)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fraction", "used", "remaining"),
    [(0.0, 0.0, 100.0), (1.0, 100.0, 0.0), (1.5, 100.0, 0.0), (-0.3, 0.0, 100.0)],
)
async def test_qwencloud_console_clamps_the_fraction_into_a_percentage(
    fraction, used, remaining
) -> None:
    """The vendor fraction is unvalidated input. Outside 0..1 it would render
    a bar past full or a negative remainder, and `remaining` is derived from
    the clamped value so the pair can never disagree."""
    body = json.loads(json.dumps(QWENCLOUD_CONSOLE_BODY))
    body["data"]["DataV2"]["data"]["data"]["per1WeekPercentage"] = fraction
    client = _qwencloud_console_client(body)
    async with client:
        report = await fetch_usage(
            client, "alibaba-token-plan", extra_creds={"ticket": "fake-console-ticket"}
        )

    assert report is not None
    amount = report.limits[0].amount
    assert amount.used == pytest.approx(used)
    assert amount.remaining == pytest.approx(remaining)
    # `fraction()` is Optional by contract; a clamped window is always
    # measurable, so None here would itself be the regression.
    clamped = amount.fraction()
    assert clamped is not None
    assert 0.0 <= clamped <= 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "body"),
    [
        ("a JSON list", [1, 2, 3]),
        ("a JSON string", "not-an-object"),
        ("a JSON number", 42),
        ("JSON null", None),
    ],
)
async def test_qwencloud_console_survives_a_non_object_json_body(label, body) -> None:
    """A body that parses as valid JSON but is not an object.

    `payload.get(...)` is an AttributeError on every one of these, and
    `_run_fetcher` has no try/except around this fetcher, so the exception
    would escape `fetch_usage` and take the whole `/usage` table down with
    it -- not just this provider's row.
    """
    client = _qwencloud_console_client(body)
    async with client:
        report = await fetch_usage(
            client, "alibaba-token-plan", extra_creds={"ticket": "fake-console-ticket"}
        )
    assert report is None


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [b"<html>502 Bad Gateway</html>", b"{truncated", b""])
async def test_qwencloud_console_survives_a_body_that_is_not_json(content) -> None:
    """A proxy or captive portal answers HTTP 200 with HTML, and a connection
    cut mid-response leaves truncated JSON. `response.json()` raises
    `ValueError` on both; an empty body must not be parsed at all."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with client:
        report = await fetch_usage(
            client, "alibaba-token-plan", extra_creds={"ticket": "fake-console-ticket"}
        )
    assert report is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "body"),
    [
        ("DataV2 is a list", {"code": "200", "data": {"success": True, "DataV2": []}}),
        (
            "DataV2.data is a string",
            {"code": "200", "data": {"success": True, "DataV2": {"data": "nope"}}},
        ),
        (
            "the usage payload is a list",
            {
                "code": "200",
                "data": {
                    "success": True,
                    "DataV2": {"data": {"success": True, "data": [{"per1WeekPercentage": 0.5}]}},
                },
            },
        ),
    ],
)
async def test_qwencloud_console_survives_wrong_types_at_every_nesting_level(label, body) -> None:
    """Each nested level is reached with `.get` on whatever the level above
    returned, so a non-dict anywhere is an AttributeError rather than a miss.
    The isinstance guards are what make these a None instead of a crash."""
    client = _qwencloud_console_client(body)
    async with client:
        report = await fetch_usage(
            client, "alibaba-token-plan", extra_creds={"ticket": "fake-console-ticket"}
        )
    assert report is None


@pytest.mark.asyncio
async def test_extra_creds_does_not_change_any_other_provider() -> None:
    """The keyword is additive: a ticket in hand must not alter a route that
    has nothing to do with QwenCloud.

    This is a regression pin, not a hypothetical. Gated on the ticket alone,
    the console route ran for EVERY provider, and because the parse succeeds
    for a live ticket it returned a report labelled `alibaba-token-plan`
    before the real fetcher was ever called -- so this provider's slot
    silently received QwenCloud's 7-day window, and a full-account console
    session cookie was spent on an unrelated host.
    """
    requests: list[httpx.Request] = []
    # The captured console body, NOT a stub: ungated, the console parse has to
    # SUCCEED for the corruption to happen, and a body that fails to parse
    # falls through to the real fetcher and hides the defect. openrouter's own
    # parser reads `data.limit`/`data.usage`, which this body lacks, so a
    # report coming back at all already means the console route answered.
    client = _qwencloud_console_client(QWENCLOUD_CONSOLE_BODY, requests)
    async with client:
        report = await fetch_usage(
            client,
            "openrouter",
            api_key="fake-key",
            extra_creds={"ticket": "fake-console-ticket"},
        )
    assert report is not None
    # The LABEL is asserted first, and the order is deliberate. Ungated, the
    # console route short-circuits before openrouter is contacted at all, so
    # this provider's slot receives QwenCloud's 7-day window outright -- the
    # data corruption, which is the worse half of the defect. Asserting the
    # absent round trip first would fail there and this line would never run.
    assert report.provider == "openrouter"
    assert all("cs-data" not in str(request.url) for request in requests)


@pytest.mark.asyncio
async def test_qwencloud_console_never_raises() -> None:
    """ "A quota fetcher never raises" is a module-wide contract: `/usage`
    renders a table, and one provider's dead endpoint must not take it down."""

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host")

    client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    async with client:
        assert (
            await fetch_usage(
                client, "alibaba-token-plan", extra_creds={"ticket": "fake-console-ticket"}
            )
            is None
        )

    # A non-200 carrying a body that WOULD parse cleanly. A 502 whose body is
    # already junk is rejected by the parse whatever the status check does, so
    # only a valid body can prove the status is what rejected it -- and a
    # gateway that returns stale cached data with an error status is exactly
    # the case where the difference shows.
    for status in (400, 403, 500, 502):
        client = _qwencloud_console_client(QWENCLOUD_CONSOLE_BODY, status=status)
        async with client:
            assert (
                await fetch_usage(
                    client, "alibaba-token-plan", extra_creds={"ticket": "fake-console-ticket"}
                )
                is None
            ), f"HTTP {status} carrying a valid body must still be refused"


class TestZaiSignInReportsUsage:
    """`/provider` advertised Z.AI usage and then showed nothing to anyone who
    signed in rather than pasting a key.

    The browser sign-in ends by minting an ordinary durable coding-plan key and
    stores it in `access`, so the OAuth slot wants the SAME fetcher the api-key
    slot uses -- an empty OAuth slot made `fetch_usage` return None.
    """

    def test_both_credential_kinds_route_to_the_quota_fetcher(self) -> None:
        from local_operator.providers.usage import _FETCHERS

        assert _FETCHERS["zai"] == ("zai-quota", "zai-quota")
        # The login flavour resolves too: it is a separate provider id.
        assert _FETCHERS["zai-oauth"] == ("zai-quota", "zai-quota")

    def test_a_signed_in_account_is_reported_as_capable_of_usage(self) -> None:
        """`usage_kinds` returns BOOLEANS, so this asserts truth, not presence.

        An `is not None` check here would pass for a provider with no quota
        route at all -- `(False, False)` is two non-None values -- which is
        exactly the state this test exists to rule out. The negative control
        below is what makes the positive one mean something.
        """
        from local_operator.providers.usage import usage_kinds

        oauth_kind, api_key_kind = usage_kinds("zai")
        assert oauth_kind is True, "a signed-in Z.AI account reports no usage"
        assert api_key_kind is True
        assert usage_kinds("zai-oauth") == (True, True)

        # The control: a provider with no quota endpoint answers False/False on
        # the same instrument, so the assertions above can distinguish the two.
        assert usage_kinds("ollama") == (False, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("balance", [12.34, 0, -0.5, "2.50"])
async def test_radient_usage_resolves_authenticated_tenant_without_tunnel_billing(balance):
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers["authorization"] == "Bearer selected-login"
        assert request.url.host == "api.radienthq.com"
        if request.url.path == "/v1/me":
            return httpx.Response(200, json={"result": {"account": {"tenant_id": "tenant-123"}}})
        if request.url.path == "/v1/me/spend/series":
            # Best-effort own-spend series: unavailable here leaves balance alone.
            return httpx.Response(404, json={"msg": "not deployed"})
        assert request.url.path == "/v1/tenants/tenant-123/billing/credits"
        return httpx.Response(200, json={"result": {"balance": balance}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        report = await fetch_usage(
            client, "radient", access_token="selected-login", api_key="ignored"
        )
    assert report is not None and report.provider == "radient"
    assert report.limits[0].amount.remaining == float(balance)
    assert report.limits[0].amount.limit is None
    assert report.limits[0].effective_status() == ("ok" if float(balance) > 0 else "exhausted")
    assert [lim.id for lim in report.limits] == ["radient:balance"]
    assert len(requests) == 3
    assert {r.url.path for r in requests} == {
        "/v1/me",
        "/v1/tenants/tenant-123/billing/credits",
        "/v1/me/spend/series",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("balance", [None, True, False, "bad", "NaN", "Infinity", {}, []])
async def test_radient_usage_never_treats_invalid_credit_as_available(balance):
    def handler(request):
        body = (
            {"account": {"tenant_id": "tenant-123"}}
            if request.url.path == "/v1/me"
            else {"balance": balance}
        )
        return httpx.Response(200, json={"result": body})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await fetch_usage(client, "radient", access_token="selected-login") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,body", [(401, {}), (200, {"result": {"account": {"tenant_id": "../other"}}}), (200, [])]
)
async def test_radient_invalid_account_does_not_probe_another_tenant(status, body):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await fetch_usage(client, "radient", access_token="selected-login") is None
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_radient_balance_does_not_follow_redirects_or_use_plain_api_keys():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(302, headers={"location": "https://unrelated.invalid"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=True
    ) as client:
        # Plain API keys now have their own route (`/me/spend/series` ONLY — never
        # OAuth `/me` or tenant billing) and must never follow a redirect.
        assert await fetch_usage(client, "radient", api_key="not-an-oauth-login") is None
        assert len(requests) == 1
        assert requests[0].url.path == "/v1/me/spend/series"
        assert requests[0].headers["authorization"] == "Bearer not-an-oauth-login"
        # OAuth tokens resolve /me first and likewise never follow redirects.
        assert await fetch_usage(client, "radient", access_token="selected-login") is None
    assert len(requests) == 2
    assert requests[1].url.path == "/v1/me"
    assert all(r.url.host == "api.radienthq.com" for r in requests)
