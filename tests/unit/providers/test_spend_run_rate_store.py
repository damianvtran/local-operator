"""SQLite spend-history store robustness and balance/counter fetcher integration."""

from __future__ import annotations

import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest

from local_operator.providers.spend_run_rate import (
    HOUR_MS,
    balance_drawdown_run_rate,
    default_spend_history_path,
    openrouter_run_rate,
)
from local_operator.providers.usage import fetch_deepseek_balance, fetch_openrouter

T0 = int(datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
# Synthetic fixture strings built at runtime without vendor token prefixes.
FIXTURE_OR_FIRST = "fixture-or-" + "a" * 24
FIXTURE_OR_SECOND = "fixture-or-" + "b" * 24
FIXTURE_OR_NO_DAILY = "fixture-or-nd-" + "c" * 24
FIXTURE_OR_NO_USAGE = "fixture-or-nu-" + "d" * 24


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path))


def test_config_dir_env_is_honoured(tmp_path, monkeypatch) -> None:
    custom = tmp_path / "custom-cfg"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(custom))
    assert default_spend_history_path() == custom / "spend_history.db"
    rr = openrouter_run_rate("fixture-alpha", T0, 100.0, 1.0, 5.0, 20.0)
    assert (custom / "spend_history.db").exists()
    # Established key with month window anchor has >=24h span on poll #1; without
    # window sums a single poll has no span and is withheld.
    assert rr is not None and rr.daily_usd >= 0
    assert openrouter_run_rate("fixture-beta", T0, 100.0, None, None, None) is None


def test_corrupt_db_file_returns_none_without_raising(tmp_path, monkeypatch) -> None:
    cfg = tmp_path / "corrupt"
    cfg.mkdir()
    (cfg / "spend_history.db").write_bytes(b"this is not a sqlite database at all\xff\xfe")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    assert openrouter_run_rate("fixture-x", T0, 10.0, 1.0, 5.0, 10.0) is None
    assert balance_drawdown_run_rate("deepseek", "fixture-x", T0, 100.0) is None


def test_locked_db_returns_none_quickly_with_small_timeout(tmp_path) -> None:
    db = tmp_path / "spend_history.db"
    openrouter_run_rate("fixture-x", T0, 100.0, 1.0, 5.0, 20.0, db_path=db)  # create schema
    blocker = sqlite3.connect(str(db), isolation_level=None, timeout=1.0)
    try:
        blocker.execute("PRAGMA journal_mode=DELETE")
        blocker.execute("BEGIN EXCLUSIVE")
        blocker.execute("CREATE TABLE IF NOT EXISTS hold_lock (x INTEGER)")
        t0 = time.perf_counter()
        rr = openrouter_run_rate(
            "fixture-x", T0 + HOUR_MS, 110.0, 2.0, 6.0, 21.0, db_path=db, db_timeout=0.05
        )
        elapsed = time.perf_counter() - t0
        assert rr is None
        assert elapsed < 2.0, f"lock wait took {elapsed:.2f}s"
    finally:
        blocker.rollback()
        blocker.close()


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses chmod")
def test_unwritable_config_dir_returns_none_without_raising(tmp_path, monkeypatch) -> None:
    ro = tmp_path / "readonly"
    ro.mkdir()
    ro.chmod(0o555)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(ro))
    try:
        assert openrouter_run_rate("fixture-x", T0, 100.0, 1.0, 5.0, 20.0) is None
        assert balance_drawdown_run_rate("deepseek", "fixture-x", T0, 50.0) is None
    finally:
        ro.chmod(0o755)


def test_series_key_isolation_between_two_keys() -> None:
    # Key A accumulates 5 days of rich history; key B polls once at the end.
    for h in range(120):
        openrouter_run_rate(
            "fixture-series-a", T0 - (120 - h) * HOUR_MS, 500.0 + 5.0 * h, 1.0, 25.0, 100.0
        )
    rr_a = openrouter_run_rate(
        "fixture-series-a", T0 + HOUR_MS, 500.0 + 5.0 * 121, 5.0, 25.0, 105.0
    )
    # Key B supplies NO window sums: if its series_key collided with key A it
    # would inherit key A's midnight/Monday/month anchors and return a rate.
    rr_b = openrouter_run_rate("fixture-series-b", T0 + HOUR_MS, 5.0, None, None, None)
    assert rr_a is not None and rr_b is None  # key B has no anchors of its own


def test_pruning_keeps_rows_bounded_and_preserves_recent_and_window_anchors() -> None:
    from local_operator.providers.spend_run_rate import (
        _open_history_db,
        _prune_anchors,
        series_key_hash,
    )

    db = default_spend_history_path()
    skey = series_key_hash("openrouter", "fixture-x")
    start = T0 - 13 * 24 * HOUR_MS  # includes rows older than 12d retention
    rows: list[tuple[str, int, float, str]] = []
    for t in range(start, T0, 60_000):  # 1-minute cadence over 13 days = 18,720 rows
        kind = "window" if t % (24 * HOUR_MS) == 0 else "poll"
        rows.append((skey, t, float(t % 1000), kind))

    conn = _open_history_db(db, 5.0)
    try:
        conn.executemany(
            "INSERT OR IGNORE INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
            " VALUES (?, ?, ?, ?)",
            rows,
        )
        _prune_anchors(conn, skey, T0)
        conn.commit()

        kept = conn.execute(
            "SELECT anchor_t_ms, kind FROM anchors WHERE series_key = ? ORDER BY anchor_t_ms",
            (skey,),
        ).fetchall()
        assert 0 < len(kept) < 3000, len(kept)
        assert min(r[0] for r in kept) >= T0 - 12 * 24 * HOUR_MS
        # Every recent (<24h) row is retained unthinned.
        recent = [r for r in kept if r[0] >= T0 - 24 * HOUR_MS]
        expected_recent = [r for r in rows if r[1] >= T0 - 24 * HOUR_MS]
        assert len(recent) == len(expected_recent)
        # Retained window anchors older than 24h survive thinning.
        old_windows = [r for r in kept if r[1] == "window" and r[0] < T0 - 24 * HOUR_MS]
        assert len(old_windows) >= 10
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Fetcher integration (httpx.MockTransport)
# ---------------------------------------------------------------------------


def _or_client(key_data: dict[str, Any]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/key":
            return httpx.Response(200, json={"data": key_data})
        if request.url.path == "/api/v1/credits":
            return httpx.Response(200, json={"data": {"total_credits": 100.0, "total_usage": 50.0}})
        raise AssertionError(f"unexpected path {request.url.path}")

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_openrouter_fetcher_attaches_run_rate_on_first_poll_for_established_key() -> None:
    # Saturday 15:00 UTC -> Monday window anchor (Dec 21) gives >24h span immediately.
    fixed_ms = int(datetime(2026, 12, 26, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    key_data = {
        "usage": 500.0,
        "usage_daily": 50.0,
        "usage_weekly": 200.0,
        "usage_monthly": 600.0,
        "limit": None,
    }
    # Pin only this module's report clock via a scoped patch on usage.time.time.
    from local_operator.providers import usage as usage_mod

    orig = usage_mod.time.time
    usage_mod.time.time = lambda: fixed_ms / 1000.0
    try:
        async with _or_client(key_data) as client:
            r1 = await fetch_openrouter(client, FIXTURE_OR_FIRST)
    finally:
        usage_mod.time.time = orig

    assert r1 is not None
    assert r1.spend_run_rate is not None
    rr = r1.spend_run_rate
    assert rr.scope == "key" and rr.basis == "openrouter_counter"
    assert math.isfinite(rr.daily_usd) and rr.daily_usd >= 0
    assert rr.as_of_ms == r1.fetched_at
    # Weekend daily pace ~ $50/day (or $28.6/day over week); sanity-bounded positive.
    assert 1.0 < rr.daily_usd < 200.0

    # Multi-poll continuation advances the run rate smoothly.
    fixed2 = fixed_ms + 2 * HOUR_MS
    usage_mod.time.time = lambda: fixed2 / 1000.0
    try:
        async with _or_client(
            {**key_data, "usage": 510.0, "usage_daily": 60.0, "usage_weekly": 210.0}
        ) as client:
            r2 = await fetch_openrouter(client, FIXTURE_OR_SECOND)
    finally:
        usage_mod.time.time = orig
    assert r2 is not None and r2.spend_run_rate is not None


@pytest.mark.asyncio
async def test_openrouter_missing_window_fields_and_missing_usage_are_safe() -> None:
    fixed_ms = int(datetime(2026, 12, 26, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    from local_operator.providers import usage as usage_mod

    orig = usage_mod.time.time
    usage_mod.time.time = lambda: fixed_ms / 1000.0
    try:
        # usage present, usage_daily missing -> skips daily window anchor, uses Monday anchor.
        async with _or_client(
            {"usage": 300.0, "usage_weekly": 100.0, "usage_monthly": 200.0}
        ) as client:
            r1 = await fetch_openrouter(client, FIXTURE_OR_NO_DAILY)
        assert r1 is not None
        assert r1.spend_run_rate is not None

        # usage missing entirely -> no counter anchor invented, run rate withheld.
        async with _or_client({"usage_daily": 5.0}) as client:
            r2 = await fetch_openrouter(client, FIXTURE_OR_NO_USAGE)
        assert r2 is not None
        assert r2.spend_run_rate is None
    finally:
        usage_mod.time.time = orig


@pytest.mark.asyncio
async def test_deepseek_usd_drawdown_two_polls_produces_run_rate_and_cny_never_does() -> None:
    from local_operator.providers import usage as usage_mod

    balances = [
        {"currency": "USD", "total_balance": "1000.00"},
        {"currency": "CNY", "total_balance": "500.00"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"].startswith("Bearer ")
        return httpx.Response(200, json={"is_available": True, "balance_infos": balances})

    t1 = T0 / 1000.0
    orig = usage_mod.time.time
    try:
        usage_mod.time.time = lambda: t1
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            r1 = await fetch_deepseek_balance(client, "fixture-xx")
        assert r1 is not None and r1.spend_run_rate is None  # one sample: no span

        # 25 hours later: USD dropped $120 -> true rate = 120 / 25 * 24 = $115.2/day.
        balances[0]["total_balance"] = "880.00"
        usage_mod.time.time = lambda: t1 + 25 * 3600
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            r2 = await fetch_deepseek_balance(client, "fixture-xx")
        assert r2 is not None and r2.spend_run_rate is not None
        assert (
            r2.spend_run_rate.scope == "account" and r2.spend_run_rate.basis == "balance_drawdown"
        )
        assert math.isclose(r2.spend_run_rate.daily_usd, 115.2, rel_tol=0.01)
    finally:
        usage_mod.time.time = orig

    # CNY-only account: no USD row -> never gets a dollar run rate.
    cny_only = [{"currency": "CNY", "total_balance": "400.00"}]

    def cny_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"is_available": True, "balance_infos": cny_only})

    usage_mod.time.time = lambda: t1 + 50 * 3600
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(cny_handler)) as client:
            r3 = await fetch_deepseek_balance(client, "fixture-xxxxxxxxxxx")
        assert r3 is not None and r3.spend_run_rate is None
    finally:
        usage_mod.time.time = orig


@pytest.mark.asyncio
async def test_moonshot_cny_host_balance_never_gets_usd_run_rate(monkeypatch) -> None:
    from local_operator.providers import usage as usage_mod
    from local_operator.providers.usage import fetch_moonshot_balance

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.moonshot.cn"
        return httpx.Response(200, json={"data": {"available_balance": 700.0}})

    orig = usage_mod.time.time
    try:
        for dt_h in (0, 25):
            usage_mod.time.time = lambda dh=dt_h: T0 / 1000.0 + dh * 3600
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                r = await fetch_moonshot_balance(
                    client, "fixture-xxxxx", base_url="https://api.moonshot.cn/v1"
                )
            assert r is not None
            assert r.spend_run_rate is None
    finally:
        usage_mod.time.time = orig
