"""Cache, controller, desktop API and phone projection wire tests for spend run rates."""

from __future__ import annotations

import time
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.config import ConfigManager
from local_operator.mobile.daemon import _phone_usage_projection
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.controller import ProviderController
from local_operator.providers.spend_run_rate import SpendRunRate
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.providers.usage_cache import (
    UsageCacheStore,
    account_preflight_key,
    report_from_dict,
    report_to_dict,
)
from local_operator.server.routes import auth, desktop_catalogues
from local_operator.server.utils.desktop_auth import DesktopAuth

TOKEN = "spend-run-rate-desktop-test-token"


def _rate() -> SpendRunRate:
    return SpendRunRate(
        daily_usd=14.25,
        monthly_usd=427.5,
        scope="key",
        basis="openrouter_counter",
        sample_days=4.5,
        as_of_ms=1_790_000_000_000,
    )


def _report(fetched_at: int | None = None, rr: SpendRunRate | None = None) -> UsageReport:
    return UsageReport(
        provider="radient",
        fetched_at=fetched_at if fetched_at is not None else 1_790_000_000_000,
        limits=[
            UsageLimit(
                id="radient:balance",
                label="Credit balance (USD)",
                amount=UsageAmount(remaining=50.0, unit="usd"),
                window="lifetime",
                status="ok",
                shared=True,
            ),
            UsageLimit(
                id="radient:key-spend",
                label="Key spend",
                amount=UsageAmount(used=123.45, unit="usd"),
                window="30d",
                detail="$4.50 last 24h · $30.10 last 7d · $45.00 last 30d",
            ),
        ],
        spend_run_rate=rr,
    )


def test_cache_dict_roundtrip_preserves_spend_run_rate_and_detail() -> None:
    r = _report(rr=_rate())
    d = report_to_dict(r)
    assert d["spend_run_rate"] == {
        "daily_usd": 14.25,
        "monthly_usd": 427.5,
        "scope": "key",
        "basis": "openrouter_counter",
        "sample_days": 4.5,
        "as_of_ms": 1_790_000_000_000,
    }
    back = report_from_dict(d)
    assert back is not None
    assert back.spend_run_rate == _rate()
    assert back.limits[1].window == "30d"
    assert back.limits[1].detail == "$4.50 last 24h · $30.10 last 7d · $45.00 last 30d"


@pytest.mark.parametrize(
    "bad_rate",
    [
        {
            "daily_usd": -1.0,
            "monthly_usd": 0.0,
            "scope": "key",
            "basis": "b",
            "sample_days": 1,
            "as_of_ms": 1,
        },
        {
            "daily_usd": float("nan"),
            "monthly_usd": 0.0,
            "scope": "key",
            "basis": "b",
            "sample_days": 1,
            "as_of_ms": 1,
        },
        {
            "daily_usd": float("inf"),
            "monthly_usd": 0.0,
            "scope": "key",
            "basis": "b",
            "sample_days": 1,
            "as_of_ms": 1,
        },
        {
            "daily_usd": True,
            "monthly_usd": 30.0,
            "scope": "key",
            "basis": "b",
            "sample_days": 1,
            "as_of_ms": 1,
        },
        {
            "daily_usd": 1.0,
            "monthly_usd": 30.0,
            "scope": "org",
            "basis": "b",
            "sample_days": 1,
            "as_of_ms": 1,
        },
        {"daily_usd": 1.0, "monthly_usd": 30.0, "scope": "key"},
        "not-a-dict",
    ],
)
def test_cache_dict_ignores_malformed_spend_run_rate_but_keeps_report(bad_rate: Any) -> None:
    d = report_to_dict(_report(rr=_rate()))
    d["spend_run_rate"] = bad_rate
    back = report_from_dict(d)
    assert back is not None
    assert back.spend_run_rate is None


def test_sqlite_usage_cache_store_roundtrip(tmp_path) -> None:
    store = UsageCacheStore(tmp_path / "usage_cache.db")
    try:
        r = _report(rr=_rate())
        store.set("radient:fp", "radient", [r], expires_at_ms=int(time.time() * 1000) + 60_000)
        got = store.get("radient:fp")
        assert got is not None and len(got) == 1
        assert got[0].spend_run_rate == _rate()
    finally:
        store.close()


@pytest.mark.asyncio
async def test_controller_preflight_merge_preserves_spend_run_rate(tmp_path) -> None:
    store = AuthStore(tmp_path / "auth.db")
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    try:
        store.upsert_credential(
            "radient",
            {
                "access": "radient-oauth-token",
                "refresh": "refresh-token",
                "expires": 10**15,
                "email": "owner@example.com",
                "account_id": "acct-owner",
            },
        )
        controller = ProviderController(store, login_callbacks=None, usage_cache=cache)
        now = int(time.time() * 1000)
        card = UsageReport(
            provider="radient",
            fetched_at=now - 3600_000,
            identity="owner@example.com",
            limits=[_report().limits[0]],
            spend_run_rate=None,
        )
        reading = UsageReport(
            provider="radient",
            fetched_at=now,
            limits=list(_report().limits),
            spend_run_rate=_rate(),
        )
        cache.set(
            account_preflight_key("radient", "owner@example.com"),
            "radient",
            [reading],
            expires_at_ms=now + 60_000,
        )
        merged = controller._with_preflight_readings("radient", [card], cache)
        assert len(merged) == 1
        assert merged[0].fetched_at == now
        assert merged[0].spend_run_rate == _rate()
        assert merged[0].limits[1].detail == "$4.50 last 24h · $30.10 last 7d · $45.00 last 30d"
        controller.close()
    finally:
        cache.close()
        store.close()


@pytest.mark.asyncio
async def test_desktop_usage_route_emits_spend_run_rate_and_limit_detail(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    store = AuthStore(tmp_path / "auth.db")
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    store.upsert_credential(
        "radient",
        {
            "access": "radient-oauth-token",
            "refresh": "refresh-token",
            "expires": 10**15,
            "email": "owner@example.com",
            "account_id": "acct-owner",
        },
    )
    monkeypatch.setattr(
        DesktopAuth,
        "controller",
        lambda self: ProviderController(store, login_callbacks=None, usage_cache=cache),
    )
    app = FastAPI()
    app.include_router(auth.router)
    app.include_router(desktop_catalogues.router)
    app.state.config_manager = ConfigManager(tmp_path)

    try:
        controller = ProviderController(store, login_callbacks=None, usage_cache=cache)
        now = int(time.time() * 1000)
        r = _report(fetched_at=now, rr=_rate())
        cache.set(
            controller._usage_cache_key("radient"),
            "radient",
            [r],
            expires_at_ms=now + 60_000,
        )
        controller.close()

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {TOKEN}"},
        ) as client:
            resp = await client.get("/v1/desktop/usage", params={"provider": "radient"})
            assert resp.status_code == 200, resp.text
            body = resp.json()
            data = body.get("result", body)
            rows = data["reports"]
            assert len(rows) == 1
            srr = rows[0]["spend_run_rate"]
            assert srr == {
                "daily_usd": 14.25,
                "monthly_usd": 427.5,
                "scope": "key",
                "basis": "openrouter_counter",
                "sample_days": 4.5,
                "as_of_ms": 1_790_000_000_000,
            }
            assert rows[0]["limits"][1]["window"] == "30d"
            assert rows[0]["limits"][1]["detail"] == (
                "$4.50 last 24h · $30.10 last 7d · $45.00 last 30d"
            )
            assert "last 30d" in rows[0]["limits"][1]["detail"]
            assert rows[0]["limits"][1]["label"] == "Key spend"

            # Pure live projection helper produces the exact same shape.
            live = desktop_catalogues._usage_result(
                [_report(fetched_at=now, rr=_rate())], live=True
            )
            assert live["reports"][0]["spend_run_rate"] == srr
    finally:
        if getattr(app.state, "desktop_auth", None):
            await app.state.desktop_auth.close()
        cache.close()
        store.close()


def test_phone_projection_emits_run_rate_and_radient_label_and_detail() -> None:
    reports = [
        _report(
            rr=SpendRunRate(14.25, 427.5, "key", "radient_spend_series", 4.5, 1_790_000_000_000)
        )
    ]
    out = _phone_usage_projection(reports)
    assert len(out) == 1
    row = out[0]
    assert row["spend_run_rate"] == {"daily_usd": 14.25, "monthly_usd": 427.5, "scope": "key"}
    assert row["limits"][1]["label"] == "Key spend"
    assert row["limits"][0]["label"] == "Credit balance (USD)"
    # Non-empty detail is projected generically (period truthfulness on phone) and
    # rows without a detail string project None.
    assert row["limits"][1]["detail"] == "$4.50 last 24h · $30.10 last 7d · $45.00 last 30d"
    assert row["limits"][0]["detail"] is None
    # Stable non-localized limit ids are projected for anchor matching on phone.
    assert row["limits"][0]["id"] == "radient:balance"
    assert row["limits"][1]["id"] == "radient:key-spend"

    reports[0].limits.append(
        UsageLimit(
            id="vendor:any-row",
            label="Custom",
            amount=UsageAmount(used=1.0, unit="usd"),
            detail="   ",
        )
    )
    extra = _phone_usage_projection(reports)[0]["limits"][2]
    assert extra["detail"] is None
    assert extra["id"] == "vendor:any-row"

    # Invalid run-rate figures (NaN / negative) are nulled, never emitted.
    for bad in (
        SpendRunRate(float("nan"), 10.0, "key", "b", 1.0, 1),
        SpendRunRate(10.0, -1.0, "key", "b", 1.0, 1),
        SpendRunRate(10.0, 20.0, "org", "b", 1.0, 1),
    ):
        bad_row = _phone_usage_projection([_report(rr=bad)])[0]
        assert bad_row["spend_run_rate"] is None
