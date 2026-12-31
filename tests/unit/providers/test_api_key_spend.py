"""Tests for generic API-key metered ledger spend and run rates (``api_key_spend``)."""

from __future__ import annotations

import asyncio
import dataclasses
import math
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from local_operator.analytics.model import CallSnapshot
from local_operator.analytics.store import AnalyticsStore
from local_operator.model.configure import cost_for_usage, resolve_model_info_paint
from local_operator.providers import usage as usage_mod
from local_operator.providers.api_key_spend import (
    canonical_storage_provider,
    ledger_provider_slugs,
    read_metered_ledger_spend,
)
from local_operator.providers.quota_notice import evaluate_quota_notice
from local_operator.providers.radient_recovery import RecoveryFacts, VerificationFacts
from local_operator.providers.spend_run_rate import HOUR_MS, UTC_DAY_MS, SpendRunRate
from local_operator.providers.usage import (
    UsageAmount,
    UsageLimit,
    UsageReport,
    fetch_metered_api_key_report,
    phone_usage_label,
    usage_health,
)
from local_operator.providers.usage_cache import report_from_dict, report_to_dict
from local_operator.server.routes.desktop_catalogues import UsageReports, _usage_result
from local_operator.session.channel_spend import BASIS_BILLED, BASIS_SUBSCRIPTION
from local_operator.tui.widgets.usage_panel import binding_limit, collect_stats

T_REF = (1_790_000_000_000 // HOUR_MS) * HOUR_MS


@pytest.fixture()
def ledger_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated config/HOME and an injectable ``analytics.db`` path for fetchers."""
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cfg))
    db_path = tmp_path / "analytics.db"
    monkeypatch.setattr("local_operator.analytics.store.default_db_path", lambda: db_path)
    return db_path


def _write_calls(
    db_path: Path,
    rows: list[dict[str, Any]],
    *,
    unprice_by_tokens: bool = False,
) -> None:
    """Insert realistic rows through the real ``AnalyticsStore`` writer schema.

    ``priced=True`` records the exact ``cost_micro``/``cost_known`` we specify;
    when ``unprice_by_tokens`` is True we then clear ``cost_known`` on those rows
    to simulate legacy token-only ledger rows priced by model rates at read time.
    """
    snaps: list[CallSnapshot] = []
    for r in rows:
        snaps.append(
            CallSnapshot(
                ts_ms=int(r["ts_ms"]),
                session_id="test-session",
                provider=str(r["provider"]),
                model_id=str(r.get("model_id", "gpt-4o")),
                input_tokens=int(r.get("input_tokens", 0)),
                reasoning_tokens=0,
                context_tokens=int(r.get("input_tokens", 0)),
                output_tokens=int(r.get("output_tokens", 0)),
                cache_read_tokens=int(r.get("cache_read_tokens", 0)),
                cache_write_tokens=int(r.get("cache_write_tokens", 0)),
                cost_micro=int(r.get("cost_micro", 0)),
                cost_known=bool(r.get("cost_known", True)),
                priced=True,
                billing_basis=str(r.get("billing_basis", BASIS_BILLED)),
                cost_source="provider_reported",
                account_ref=r.get("account_ref"),
            )
        )
    store = AnalyticsStore(db_path=db_path)
    try:
        assert store.record_batch(snaps) == len(snaps)
    finally:
        store.close()
    if unprice_by_tokens:
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("UPDATE calls SET cost_known = 0, cost_micro = 0")
            conn.commit()
        finally:
            conn.close()


def _steady_billed_rows(
    provider: str,
    t_ref_ms: int,
    *,
    hours: int = 48,
    hourly_usd: float = 4.0,
    billing_basis: str = BASIS_BILLED,
    account_ref: str | None = None,
) -> list[dict[str, Any]]:
    micro = int(round(hourly_usd * 1_000_000))
    # Offset 1 minute inside each hour bucket so ms-level clock jitter between
    # building fixtures and calling ``fetch_usage`` never crosses an edge.
    end_hour = (t_ref_ms // HOUR_MS) * HOUR_MS
    return [
        {
            "ts_ms": end_hour - (hours - h) * HOUR_MS + 60_000,
            "provider": provider,
            "model_id": "gpt-4o",
            "cost_micro": micro,
            "cost_known": True,
            "billing_basis": billing_basis,
            **({"account_ref": account_ref} if account_ref is not None else {}),
        }
        for h in range(hours)
    ]


# ---------------------------------------------------------------------------
# Metered ledger kernel & filters
# ---------------------------------------------------------------------------


def test_openai_billed_spend_excludes_subscription_and_matches_exact_windows(
    tmp_path: Path,
) -> None:
    db = tmp_path / "analytics.db"
    steady_rows = _steady_billed_rows("openai", T_REF, hours=48, hourly_usd=4.0)
    sub_rows = [
        {
            "ts_ms": T_REF - (48 - h) * HOUR_MS + 120_000,
            "provider": "openai",
            "cost_micro": 500_000_000,
            "cost_known": True,
            "billing_basis": BASIS_SUBSCRIPTION,
        }
        for h in range(48)
    ]
    # Clean steady-only dataset isolates true vs est run rate from boundary probes.
    db_steady = tmp_path / "steady.db"
    _write_calls(db_steady, steady_rows)
    steady = read_metered_ledger_spend(("openai",), T_REF, db_path=db_steady)
    assert steady is not None and steady.run_rate is not None
    true_daily = 96.0  # 48 hourly buckets x $4/h = $4/h = $96/day true steady rate
    est_daily = steady.run_rate.daily_usd
    assert math.isclose(
        est_daily, true_daily, rel_tol=0.05
    ), f"true daily={true_daily}, est daily={est_daily}"
    assert math.isclose(steady.run_rate.monthly_usd, true_daily * 30.0, rel_tol=0.05)
    assert (
        steady.last_24h_usd == 96.0 and steady.last_7d_usd == 192.0 and steady.last_30d_usd == 192.0
    )

    # Exact half-open boundary probes (all $1.00 each). Full DB ALSO carries huge
    # subscription_api_equivalent rows ($500/hr) that must NEVER count as cash.
    boundary_cases = [
        T_REF - UTC_DAY_MS - 1,  # just outside 24h, inside 7d/30d
        T_REF - UTC_DAY_MS,  # exactly 24h boundary -> INCLUDED in 24h
        T_REF - 7 * UTC_DAY_MS - 1,  # outside 7d, inside 30d
        T_REF - 7 * UTC_DAY_MS,  # exactly 7d boundary -> INCLUDED in 7d
        T_REF - 30 * UTC_DAY_MS - 1,  # outside 30d (35d window) -> excluded from 30d
        T_REF - 1,  # last ms before t_ref -> INCLUDED in 24h
        T_REF,  # t_ref itself -> EXCLUDED everywhere (half-open)
    ]
    rows = steady_rows + sub_rows
    for ts in boundary_cases:
        rows.append(
            {
                "ts_ms": ts,
                "provider": "openai",
                "cost_micro": 1_000_000,
                "cost_known": True,
                "billing_basis": BASIS_BILLED,
            }
        )
    _write_calls(db, rows)

    got = read_metered_ledger_spend(("openai",), T_REF, db_path=db)
    assert got is not None

    def expect_usd(window_ms: int) -> float:
        micro = sum(
            r["cost_micro"]
            for r in rows
            if r["billing_basis"] == BASIS_BILLED and T_REF - window_ms <= r["ts_ms"] < T_REF
        )
        return micro / 1_000_000.0

    assert math.isclose(got.last_24h_usd, expect_usd(UTC_DAY_MS), abs_tol=1e-9)
    assert math.isclose(got.last_7d_usd, expect_usd(7 * UTC_DAY_MS), abs_tol=1e-9)
    assert math.isclose(got.last_30d_usd, expect_usd(30 * UTC_DAY_MS), abs_tol=1e-9)
    assert math.isclose(got.last_24h_usd, 98.0, abs_tol=1e-9)
    assert got.first_activity_ms == min(
        r["ts_ms"] for r in rows if r["billing_basis"] == BASIS_BILLED
    )
    assert got.segments[0][0] == (got.first_activity_ms // HOUR_MS) * HOUR_MS
    assert got.segments[-1][1] == float(T_REF)
    assert all(b > a and u >= 0.0 for a, b, u in got.segments)


def test_half_open_boundaries_exact_on_clean_db(tmp_path: Path) -> None:
    db = tmp_path / "analytics.db"
    ts_list = [
        (T_REF - UTC_DAY_MS - 1, 2),  # 7d & 30d only
        (T_REF - UTC_DAY_MS, 3),  # 24h + 7d + 30d
        (T_REF - 7 * UTC_DAY_MS - 1, 5),  # 30d only
        (T_REF - 7 * UTC_DAY_MS, 7),  # 7d + 30d
        (T_REF - 30 * UTC_DAY_MS, 11),  # 30d only (boundary inclusive)
        (T_REF - 30 * UTC_DAY_MS - 1, 13),  # 35d window only -> not in any summary window
        (T_REF - 1, 17),  # all three
        (T_REF, 19),  # excluded everywhere
    ]
    _write_calls(
        db,
        [
            {
                "ts_ms": ts,
                "provider": "mistral",
                "cost_micro": usd * 1_000_000,
                "billing_basis": BASIS_BILLED,
            }
            for ts, usd in ts_list
        ],
    )
    got = read_metered_ledger_spend(("mistral",), T_REF, db_path=db)
    assert got is not None
    assert math.isclose(got.last_24h_usd, 20.0, abs_tol=1e-12)
    assert math.isclose(got.last_7d_usd, 29.0, abs_tol=1e-12)
    assert math.isclose(got.last_30d_usd, 45.0, abs_tol=1e-12)


@pytest.mark.parametrize(
    ("provider", "oauth_basis_rows", "expect_included"),
    [
        ("anthropic", True, True),
        ("xai", True, True),
        ("bedrock", False, True),
        ("together", False, True),
    ],
)
def test_metered_filter_per_provider_billing_pool(
    tmp_path: Path, provider: str, oauth_basis_rows: bool, expect_included: bool
) -> None:
    db = tmp_path / f"{provider}.db"
    rows = _steady_billed_rows(provider, T_REF, hours=30, hourly_usd=2.0)
    if oauth_basis_rows:
        # OAuth calls for the SAME vendor carry the same canonical provider slug
        # (`xai`, `anthropic`) and are separated ONLY by billing_basis.
        sub_rows = _steady_billed_rows(
            provider, T_REF, hours=30, hourly_usd=99.0, billing_basis=BASIS_SUBSCRIPTION
        )
        rows.extend(sub_rows)
    # Also login-flavour rows (`xai-oauth`) must never leak into `xai` key spend.
    rows.extend(
        _steady_billed_rows("xai-oauth", T_REF, hours=30, hourly_usd=77.0)
        if provider == "xai"
        else []
    )
    _write_calls(db, rows)
    got = read_metered_ledger_spend(ledger_provider_slugs(provider), T_REF, db_path=db)
    assert got is not None
    expected_24h = min(24, 30) * 2.0
    assert math.isclose(got.last_24h_usd, expected_24h, rel_tol=1e-9)
    assert got.run_rate is not None
    assert 45.0 <= got.run_rate.daily_usd <= 52.0  # true $48/day, never $99/hr sub rows


def test_google_ai_studio_vertex_and_ai_ultra_never_cross_contaminate(tmp_path: Path) -> None:
    db = tmp_path / "analytics.db"
    rows = []
    rows.extend(_steady_billed_rows("google", T_REF, hours=30, hourly_usd=1.0))
    rows.extend(_steady_billed_rows("google-vertex", T_REF, hours=30, hourly_usd=10.0))
    rows.extend(_steady_billed_rows("google-ai-ultra", T_REF, hours=30, hourly_usd=100.0))
    _write_calls(db, rows)

    studio = read_metered_ledger_spend(ledger_provider_slugs("google"), T_REF, db_path=db)
    vertex = read_metered_ledger_spend(ledger_provider_slugs("google-vertex"), T_REF, db_path=db)
    assert studio is not None and vertex is not None
    assert math.isclose(studio.last_24h_usd, 24.0, abs_tol=1e-9)
    assert math.isclose(vertex.last_24h_usd, 240.0, abs_tol=1e-9)
    assert canonical_storage_provider("google-vertex-key") == "google-vertex"
    assert canonical_storage_provider("google-vertex-sa") == "google-vertex"
    assert "google-vertex" not in ledger_provider_slugs("google")
    assert "google-ai-ultra" not in ledger_provider_slugs("google")
    assert "google" not in ledger_provider_slugs("google-vertex")


def test_local_billing_providers_never_counted(tmp_path: Path) -> None:
    db = tmp_path / "analytics.db"
    _write_calls(
        db,
        _steady_billed_rows("ollama", T_REF, hours=30, hourly_usd=5.0)
        + _steady_billed_rows("vllm", T_REF, hours=30, hourly_usd=5.0),
    )
    assert read_metered_ledger_spend(("ollama",), T_REF, db_path=db) is None
    assert read_metered_ledger_spend(("ollama", "vllm"), T_REF, db_path=db) is None
    assert read_metered_ledger_spend(("ollama", "openai"), T_REF, db_path=db) is None


def test_small_sample_withholds_rate_but_shows_spend_and_empty_gives_none(tmp_path: Path) -> None:
    db = tmp_path / "analytics.db"
    # 30 minutes of burst ($500 in 30 minutes): run rate withheld, spend shown.
    rows = [
        {
            "ts_ms": T_REF - 25 * 60_000 + i * 5 * 60_000,
            "provider": "openai",
            "cost_micro": 100_000_000,
            "cost_known": True,
            "billing_basis": BASIS_BILLED,
        }
        for i in range(5)
    ]
    _write_calls(db, rows)
    got = read_metered_ledger_spend(("openai",), T_REF, db_path=db)
    assert got is not None
    assert got.run_rate is None
    assert math.isclose(got.last_24h_usd, 500.0, abs_tol=1e-9)
    assert math.isclose(got.last_7d_usd, 500.0, abs_tol=1e-9)
    assert math.isclose(got.last_30d_usd, 500.0, abs_tol=1e-9)

    # Zero calls in 35 days -> None (never a $0.00 card).
    assert read_metered_ledger_spend(("anthropic",), T_REF, db_path=db) is None

    # Only $0.00 cost_known calls -> no qualifying metered spend -> None.
    db_zero = tmp_path / "zero.db"
    _write_calls(
        db_zero,
        [
            {
                "ts_ms": T_REF - HOUR_MS,
                "provider": "mistral",
                "cost_micro": 0,
                "billing_basis": BASIS_BILLED,
            }
        ],
    )
    assert read_metered_ledger_spend(("mistral",), T_REF, db_path=db_zero) is None


def test_idle_gaps_densified_from_first_activity_only(tmp_path: Path) -> None:
    db = tmp_path / "analytics.db"
    # 5 hours of spend, 10 hours idle gap, 30 hours of spend -> span > 24h, gaps are 0.0.
    rows = []
    for h in range(45):
        if 5 <= h < 15:
            continue  # 10-hour unobserved/idle gap — ledger has NO rows here
        rows.append(
            {
                "ts_ms": T_REF - (45 - h) * HOUR_MS,
                "provider": "together",
                "cost_micro": 2_000_000,
                "billing_basis": BASIS_BILLED,
            }
        )
    _write_calls(db, rows)
    got = read_metered_ledger_spend(("together",), T_REF, db_path=db)
    assert got is not None
    first_hour = (rows[0]["ts_ms"] // HOUR_MS) * HOUR_MS
    assert got.segments[0][0] == float(first_hour)
    expected_hours = int((T_REF - first_hour) / HOUR_MS)
    assert len(got.segments) == expected_hours
    # Hour right after first active hour (index 5) is a densified $0.0 segment.
    assert got.segments[5][2] == 0.0
    # No synthesized segments before first activity hour.
    assert got.segments[0][2] == 2.0
    assert got.run_rate is not None and got.run_rate.daily_usd >= 0.0


def test_missing_corrupt_and_locked_db_return_none_readonly(tmp_path: Path) -> None:
    missing = tmp_path / "never-created.db"
    assert read_metered_ledger_spend(("openai",), T_REF, db_path=missing) is None
    assert not missing.exists(), "reader must never create analytics.db"

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"not a sqlite database at all" * 50)
    assert read_metered_ledger_spend(("openai",), T_REF, db_path=corrupt) is None

    # Real DB bytes unchanged by read-only query, and concurrent write lock does not raise.
    db = tmp_path / "real.db"
    _write_calls(db, _steady_billed_rows("openai", T_REF, hours=26, hourly_usd=1.0))
    before = db.read_bytes()
    got = read_metered_ledger_spend(("openai",), T_REF, db_path=db)
    assert got is not None
    assert db.read_bytes() == before

    writer = sqlite3.connect(db, isolation_level=None, timeout=1)
    try:
        writer.execute("BEGIN IMMEDIATE")
        assert read_metered_ledger_spend(("openai",), T_REF, db_path=db) is not None
        writer.execute("ROLLBACK")
    finally:
        writer.close()


def test_zai_plan_labelled_rows_only_priced_with_explicit_payg_opt_in(tmp_path: Path) -> None:
    db = tmp_path / "zai.db"
    info, _ = resolve_model_info_paint("zai", "glm-4.6")
    # 30 hourly token-only calls on glm-4.6 (100k in, 20k out each).
    rows = []
    expected_call_usd = cost_for_usage(
        "zai", info, {"input_tokens": 100_000, "output_tokens": 20_000}
    )
    for h in range(30):
        rows.append(
            {
                "ts_ms": T_REF - (30 - h) * HOUR_MS,
                "provider": "zai",
                "model_id": "glm-4.6",
                "input_tokens": 100_000,
                "output_tokens": 20_000,
                "cost_micro": int(round(expected_call_usd * 1_000_000)),
                "cost_known": False,
                "billing_basis": BASIS_SUBSCRIPTION,
            }
        )
    _write_calls(db, rows, unprice_by_tokens=True)

    # Default: plan-labelled rows are NOT counted as cash burn.
    assert read_metered_ledger_spend(("zai",), T_REF, db_path=db) is None

    # Opt-in for verified PAYG key prices tokens via published model rates.
    got = read_metered_ledger_spend(("zai",), T_REF, db_path=db, allow_plan_label_for_priced=True)
    assert got is not None
    expected_24h = 24 * round(expected_call_usd * 1_000_000) / 1_000_000.0
    assert math.isclose(
        got.last_24h_usd, expected_24h, rel_tol=1e-4
    ), f"expected {expected_24h}, got {got.last_24h_usd}"
    assert got.run_rate is not None
    true_daily = 24 * expected_call_usd
    assert math.isclose(got.run_rate.daily_usd, true_daily, rel_tol=0.05)

    # Safety: plan opt-in on non-zai slugs never admits subscription rows.
    db2 = tmp_path / "openai-sub.db"
    _write_calls(
        db2,
        _steady_billed_rows(
            "openai", T_REF, hours=30, hourly_usd=50.0, billing_basis=BASIS_SUBSCRIPTION
        ),
    )
    assert (
        read_metered_ledger_spend(("openai",), T_REF, db_path=db2, allow_plan_label_for_priced=True)
        is None
    )


def test_zai_fetch_report_coding_plan_vs_payg(tmp_path: Path) -> None:
    db = tmp_path / "zai.db"
    _write_calls(
        db,
        [
            {
                "ts_ms": T_REF - (30 - h) * HOUR_MS,
                "provider": "zai",
                "model_id": "glm-4.6",
                "input_tokens": 100_000,
                "output_tokens": 20_000,
                "cost_micro": 100_000,
                "cost_known": False,
                "billing_basis": BASIS_SUBSCRIPTION,
                "account_ref": "ref-zai-payg",
            }
            for h in range(30)
        ],
        unprice_by_tokens=True,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        # Coding-plan key: non-empty coding-plan windows.
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "limits": [{"type": "TOKENS_LIMIT", "percentage": 35.0, "unit": 3, "number": 5}]
                },
            },
        )

    async def run_coding_plan() -> UsageReport | None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_metered_api_key_report(
                "zai", client=client, secret="test-key", account_ref="ref-zai-payg", t_ref_ms=T_REF
            )

    # Patch default_db_path for fetch_metered_api_key_report's internal helper.
    import local_operator.analytics.store as astore

    orig = astore.default_db_path
    astore.default_db_path = lambda: db  # type: ignore[assignment]
    try:
        plan_rep = asyncio.run(run_coding_plan())
        assert plan_rep is not None
        ids = [lim.id for lim in plan_rep.limits]
        assert "zai:key-spend" not in ids  # subscription allowance is not metered cash spend
        assert plan_rep.spend_run_rate is None

        # Pay-as-you-go probe (empty limits list -> fetch_zai_quota returns None).
        def payg_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"success": True, "data": {"limits": []}})

        async def run_payg() -> UsageReport | None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(payg_handler)) as client:
                return await fetch_metered_api_key_report(
                    "zai",
                    client=client,
                    secret="test-key",
                    account_ref="ref-zai-payg",
                    t_ref_ms=T_REF,
                )

        payg_rep = asyncio.run(run_payg())
        assert payg_rep is not None
        assert [lim.id for lim in payg_rep.limits] == ["zai:key-spend"]
        assert payg_rep.spend_run_rate is not None and payg_rep.spend_run_rate.basis == "api_ledger"
    finally:
        astore.default_db_path = orig  # type: ignore[assignment]


def _zai_key_auth_store(rows: list[Any]) -> Any:
    """Build a ``_FakeKeyAuthStore`` holding Z.AI (``provider='zai'``) rows."""
    for row in rows:
        row.provider = "zai"
    return _FakeKeyAuthStore(rows)


@pytest.mark.asyncio
async def test_fetch_usage_zai_unstored_coding_plan_returns_native_quota_not_ledger_pool(
    ledger_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A coding-plan key absent from AuthStore still gets live plan windows.

    Ledger `account_ref` identity gates only *local ledger spend*, never the
    live coding-plan quota HTTP API; another key's `billed`/plan ledger rows
    must never leak into the plan report or be priced as cash burn.
    """
    import local_operator.providers.auth_store as auth_mod

    now_ms = int(time.time() * 1000)
    _write_calls(
        ledger_env,
        _steady_billed_rows(
            "zai",
            now_ms,
            hours=48,
            hourly_usd=50.0,
            billing_basis=BASIS_BILLED,
            account_ref="ref-other-zai-key",
        )
        + _steady_billed_rows(
            "zai",
            now_ms,
            hours=48,
            hourly_usd=80.0,
            billing_basis=BASIS_SUBSCRIPTION,
            account_ref="ref-other-zai-key",
        )
        + _steady_billed_rows(
            "zai",
            now_ms,
            hours=48,
            hourly_usd=100.0,
            billing_basis=BASIS_BILLED,
            account_ref=None,
        ),
    )
    # AuthStore holds a DIFFERENT Z.AI key, so storage_id='zai' has stored rows
    # yet our coding-plan secret still matches none of them.
    store = _zai_key_auth_store(
        [_stored_api_key_row(21, "zai-stored-other-key", "ref-other-zai-key")]
    )
    monkeypatch.setattr(auth_mod, "shared_auth_store", lambda *a, **k: store)

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        assert request.headers.get("authorization") == "Bearer zai-unstored-plan-key"
        return httpx.Response(
            200,
            json={
                "code": 200,
                "success": True,
                "data": {
                    "level": "max",
                    "limits": [
                        {
                            "type": "TOKENS_LIMIT",
                            "unit": 3,
                            "number": 5,
                            "percentage": 35,
                            "nextResetTime": 1787009983644,
                        },
                        {
                            "type": "TOKENS_LIMIT",
                            "unit": 6,
                            "number": 1,
                            "percentage": 60,
                            "nextResetTime": 1787542072998,
                        },
                        {
                            "type": "TIME_LIMIT",
                            "unit": 5,
                            "number": 1,
                            "usage": 4000,
                            "currentValue": 40,
                            "remaining": 3960,
                            "percentage": 1,
                            "nextResetTime": 1789615672998,
                            "usageDetails": [
                                {"modelCode": "search-prime", "usage": 0},
                                {"modelCode": "web-reader", "usage": 0},
                                {"modelCode": "zread", "usage": 40},
                            ],
                        },
                    ],
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rep = await usage_mod.fetch_usage(client, "zai", api_key="zai-unstored-plan-key")

    assert seen_urls == [usage_mod.ZAI_QUOTA_URL]
    assert rep is not None
    assert rep.provider == "zai"
    assert rep.notes == "coding plan: max"
    assert [lim.id for lim in rep.limits] == [
        "zai:tokens:5hour",
        "zai:tokens:1week",
        "zai:features:zread:1month",
    ]
    assert rep.limits[0].amount.fraction() == pytest.approx(0.35)
    assert rep.limits[1].amount.fraction() == pytest.approx(0.60)
    # Never priced subscription burn and never another key's ledger pool sum.
    assert rep.spend_run_rate is None
    assert "zai:key-spend" not in [lim.id for lim in rep.limits]


@pytest.mark.asyncio
async def test_fetch_usage_zai_payg_key_falls_back_to_per_key_billed_ledger_spend(
    ledger_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the plan probe finds no plan, per-key ledger spend still renders.

    Z.AI PAYG keys share the coding-plan key format: ``fetch_zai_quota`` returns
    ``None`` (empty windows), and only then does the report fall through to
    ``allow_plan_label_for_priced=True`` metered ledger spend scoped to this
    verified key's ``account_ref`` (never another key's or NULL-ref rows).
    """
    import local_operator.providers.auth_store as auth_mod

    now_ms = int(time.time() * 1000)
    _write_calls(
        ledger_env,
        _steady_billed_rows(
            "zai",
            now_ms,
            hours=48,
            hourly_usd=2.0,
            billing_basis=BASIS_BILLED,
            account_ref="ref-zai-payg",
        )
        + _steady_billed_rows(
            "zai",
            now_ms,
            hours=48,
            hourly_usd=40.0,
            billing_basis=BASIS_BILLED,
            account_ref="ref-other-zai-key",
        )
        + _steady_billed_rows(
            "zai",
            now_ms,
            hours=48,
            hourly_usd=100.0,
            billing_basis=BASIS_BILLED,
            account_ref=None,
        ),
    )
    store = _zai_key_auth_store(
        [
            _stored_api_key_row(31, "zai-payg-key", "ref-zai-payg"),
            _stored_api_key_row(32, "zai-stored-other-key", "ref-other-zai-key"),
        ]
    )
    monkeypatch.setattr(auth_mod, "shared_auth_store", lambda *a, **k: store)

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        # No coding-plan windows -> fetch_zai_quota returns None.
        return httpx.Response(200, json={"code": 200, "success": True, "data": {"limits": []}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rep = await usage_mod.fetch_usage(client, "zai", api_key="zai-payg-key")

    assert seen_urls == [usage_mod.ZAI_QUOTA_URL]
    assert rep is not None
    assert rep.provider == "zai"
    assert [lim.id for lim in rep.limits] == ["zai:key-spend"]
    assert rep.limits[0].label == "API key spend"
    assert rep.spend_run_rate is not None
    assert rep.spend_run_rate.scope == "key"
    assert rep.spend_run_rate.basis == "api_ledger"
    # Only this key's $2/h ($48/day, $96 over 48h), never $40/h other key or $100/h NULL.
    assert math.isclose(rep.spend_run_rate.daily_usd, 48.0, rel_tol=0.05)
    assert math.isclose(rep.limits[0].amount.used or 0.0, 96.0, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# fetch_usage integration: native primary, OAuth complement, anti-poisoning
# ---------------------------------------------------------------------------


def _oauth_client(status: int = 200, payload: dict[str, Any] | None = None) -> httpx.AsyncClient:
    body = (
        payload
        if payload is not None
        else {
            "plan_type": "plus",
            "credits": {
                "balance": 25.0,
                "has_credits": False,
                "unlimited": False,
                "overage_limit_reached": False,
            },
            "spend_control": {"reached": False},
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if status != 200:
            return httpx.Response(status, json={"error": "rate limited"})
        return httpx.Response(200, json=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_fetch_usage_openai_pure_api_key_reports_ledger_spend(ledger_env: Path) -> None:
    now_ms = int(time.time() * 1000)
    _write_calls(
        ledger_env,
        _steady_billed_rows("openai", now_ms, hours=30, hourly_usd=3.0, account_ref="ref-key-a"),
    )
    async with httpx.AsyncClient() as client:
        rep = await usage_mod.fetch_usage(
            client,
            "openai",
            api_key=os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-test-key"),
            account_ref="ref-key-a",
        )
    assert rep is not None and rep.provider == "openai"
    assert [lim.id for lim in rep.limits] == ["openai:key-spend"]
    row = rep.limits[0]
    assert row.label == "API key spend"
    assert (
        row.amount.used_fraction is None
        and row.amount.limit is None
        and row.amount.remaining is None
    )
    assert "last 24h" in row.detail and "last 7d" in row.detail and "last 30d" in row.detail
    assert row.detail_hint
    assert rep.spend_run_rate is not None
    assert rep.spend_run_rate.scope == "key" and rep.spend_run_rate.basis == "api_ledger"


@pytest.mark.asyncio
async def test_fetch_usage_openai_oauth_only_never_gets_api_key_spend(ledger_env: Path) -> None:
    now_ms = int(time.time() * 1000)
    _write_calls(
        ledger_env,
        _steady_billed_rows(
            "openai", now_ms, hours=48, hourly_usd=500.0, billing_basis=BASIS_SUBSCRIPTION
        ),
    )
    async with _oauth_client() as client:
        rep = await usage_mod.fetch_usage(
            client,
            "openai",
            access_token=os.environ.get("LOP_TEST_FIXTURE_TOKEN", "fixture-test-token"),
        )
    assert rep is not None
    ids = [lim.id for lim in rep.limits]
    assert "openai:key-spend" not in ids
    assert "openai:credits" in ids  # native OAuth limits preserved
    assert rep.spend_run_rate is None


@pytest.mark.asyncio
async def test_fetch_usage_oauth_plus_api_key_spend_augments_and_dedupes(ledger_env: Path) -> None:
    now_ms = int(time.time() * 1000)
    _write_calls(
        ledger_env,
        _steady_billed_rows("openai", now_ms, hours=30, hourly_usd=4.0, account_ref="ref-key-a"),
    )
    async with _oauth_client() as client:
        rep = await usage_mod.fetch_usage(
            client,
            "openai",
            access_token=os.environ.get("LOP_TEST_FIXTURE_TOKEN", "fixture-test-token"),
            account_ref="ref-key-a",
        )
        assert rep is not None
        ids = [lim.id for lim in rep.limits]
        assert "openai:credits" in ids and "openai:key-spend" in ids
        assert rep.spend_run_rate is not None and rep.spend_run_rate.scope == "key"
        # Idempotent augmentation: never appends a duplicate row or overwrites rate.
        same = await usage_mod._augment_oauth_report_with_api_key_spend(
            rep, "openai", account_ref="ref-key-a"
        )
        assert sum(1 for lim in same.limits if lim.id == "openai:key-spend") == 1
        # Native non-None spend_run_rate is never overwritten.
        native_rate = SpendRunRate(1.0, 30.0, "account", "native", 2.0, rep.fetched_at)
        rep.spend_run_rate = native_rate
        again = await usage_mod._augment_oauth_report_with_api_key_spend(
            rep, "openai", account_ref="ref-key-a"
        )
        assert again.spend_run_rate == native_rate
        # Unscoped OAuth augmentation must NOT attach an unfiltered pool ledger sum.
        plain = UsageReport(provider="openai", limits=[], fetched_at=now_ms)
        plain_after = await usage_mod._augment_oauth_report_with_api_key_spend(plain, "openai")
        assert plain_after.spend_run_rate is None and plain_after.limits == []


@pytest.mark.asyncio
async def test_fetch_usage_openrouter_and_deepseek_native_never_overwritten(
    ledger_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_ms = int(time.time() * 1000)
    _write_calls(
        ledger_env,
        _steady_billed_rows("openrouter", now_ms, hours=30, hourly_usd=50.0)
        + _steady_billed_rows("deepseek", now_ms, hours=30, hourly_usd=50.0),
    )

    native_or = UsageReport(
        provider="openrouter",
        limits=[
            UsageLimit(
                id="openrouter:spend",
                label="Key spend",
                amount=UsageAmount(used=9187.0, unit="usd"),
            )
        ],
        spend_run_rate=SpendRunRate(412.18, 12365.4, "key", "openrouter_counter", 5.0, now_ms),
    )

    async def fake_or(client: httpx.AsyncClient, secret: str) -> UsageReport:
        return native_or

    async def fake_ds(client: httpx.AsyncClient, secret: str) -> UsageReport:
        return UsageReport(
            provider="deepseek",
            limits=[
                UsageLimit(
                    id="deepseek:balance:usd",
                    label="Balance (USD)",
                    amount=UsageAmount(remaining=50.0, unit="usd"),
                )
            ],
        )

    monkeypatch.setattr(usage_mod, "fetch_openrouter", fake_or)
    monkeypatch.setattr(usage_mod, "fetch_deepseek_balance", fake_ds)
    async with httpx.AsyncClient() as client:
        or_rep = await usage_mod.fetch_usage(
            client, "openrouter", api_key=os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-test-key")
        )
        ds_rep = await usage_mod.fetch_usage(
            client, "deepseek", api_key=os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-test-key")
        )
    assert (
        or_rep is not None
        and or_rep.spend_run_rate is not None
        and or_rep.spend_run_rate.basis == "openrouter_counter"
    )
    assert or_rep is native_or
    assert "openrouter:key-spend" not in [lim.id for lim in or_rep.limits]
    assert ds_rep is not None
    assert "deepseek:key-spend" not in [lim.id for lim in ds_rep.limits]
    assert ds_rep.spend_run_rate is None


@pytest.mark.asyncio
async def test_fetch_usage_oauth_failure_with_access_token_returns_none_anti_poison(
    ledger_env: Path,
) -> None:
    now_ms = int(time.time() * 1000)
    _write_calls(ledger_env, _steady_billed_rows("openai", now_ms, hours=30, hourly_usd=8.0))
    async with _oauth_client(status=429) as client:
        rep = await usage_mod.fetch_usage(
            client,
            "openai",
            access_token=os.environ.get("LOP_TEST_FIXTURE_TOKEN", "fixture-test-token"),
        )
    assert rep is None, "ledger-only report must never overwrite last-good OAuth cache"


@pytest.mark.asyncio
async def test_fetch_usage_generic_metered_providers_and_vertex_access_token(
    ledger_env: Path,
) -> None:
    now_ms = int(time.time() * 1000)
    rows = []
    for prov in ("mistral", "together", "bedrock", "groq"):
        rows.extend(
            _steady_billed_rows(prov, now_ms, hours=28, hourly_usd=2.0, account_ref=f"ref-{prov}")
        )
    rows.extend(
        _steady_billed_rows(
            "google-vertex", now_ms, hours=28, hourly_usd=5.0, account_ref="ref-google-vertex"
        )
    )
    _write_calls(ledger_env, rows)

    async with httpx.AsyncClient() as client:
        for prov in ("mistral", "together", "bedrock", "groq"):
            rep = await usage_mod.fetch_usage(
                client, prov, api_key=f"key-for-{prov}", account_id=f"ref-{prov}"
            )
            assert rep is not None, prov
            assert [lim.id for lim in rep.limits] == [f"{prov}:key-spend"]
            assert rep.spend_run_rate is not None and rep.spend_run_rate.basis == "api_ledger"

        # Vertex OAuth/SA tokens arrive as access_token with oauth_kind=None:
        # metered cloud billing still works on them.
        vrep = await usage_mod.fetch_usage(
            client,
            "google-vertex",
            access_token=os.environ.get("LOP_TEST_FIXTURE_TOKEN", "fixture-test-token"),
            account_id="ref-google-vertex",
        )
        assert vrep is not None
        assert [lim.id for lim in vrep.limits] == ["google-vertex:key-spend"]

        # Google AI Studio stays distinct from Vertex.
        g_rep = await usage_mod.fetch_usage(
            client, "google", api_key=os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-test-key")
        )
        assert g_rep is None or "google:key-spend" in [lim.id for lim in g_rep.limits]
        assert g_rep is None  # no `google` rows written -> None, never $0.00 card

        # Local providers never report metered cloud spend.
        l_rep = await usage_mod.fetch_usage(
            client, "ollama", api_key=os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-test-key")
        )
        assert l_rep is None


def test_key_spend_rows_never_affect_health_binding_or_quota_notice() -> None:
    now_ms = int(time.time() * 1000)
    exhausted = UsageReport(
        provider="openai",
        fetched_at=now_ms,
        limits=[
            UsageLimit(
                id="openai:5h",
                label="5 hour",
                amount=UsageAmount(used=100.0, limit=100.0, remaining=0.0, unit="percent"),
                window="5h",
                shared=True,
            )
        ],
    )
    spend_row = UsageLimit(
        id="openai:key-spend",
        label="API key spend",
        amount=UsageAmount(used=99999.0, unit="usd"),
        window="30d",
        detail="$1 last 24h",
        detail_hint="hint",
    )
    augmented = dataclasses.replace(exhausted, limits=[*exhausted.limits, spend_row])
    assert usage_health(exhausted, "gpt-5", now_ms=now_ms) == usage_health(
        augmented, "gpt-5", now_ms=now_ms
    )
    assert binding_limit(exhausted) == binding_limit(augmented)
    assert collect_stats([exhausted]).exhausted == collect_stats([augmented]).exhausted
    assert collect_stats([exhausted]).warning == collect_stats([augmented]).warning
    assert spend_row.paid_usable() is False

    # Quota notice unaffected by key-spend rows; api_key_present never silences non-plan splits.
    v_base = evaluate_quota_notice(
        provider="openai", model="gpt-5", reports=[exhausted], api_key_present=False, now_ms=now_ms
    )
    v_aug = evaluate_quota_notice(
        provider="openai",
        model="gpt-5",
        reports=[augmented],
        expected_identities=["acct1"],
        api_key_present=True,
        now_ms=now_ms,
    )
    assert v_base.state == v_aug.state


@pytest.mark.parametrize("provider", ["radient", "openai", "anthropic"])
def test_blocker1_dual_credential_oauth_depletion_not_silenced(provider: str) -> None:
    now_ms = int(time.time() * 1000)
    rep = UsageReport(
        provider=provider,
        fetched_at=now_ms,
        identity="acct1",
        limits=[
            UsageLimit(
                id=f"{provider}:balance",
                label="Credit balance",
                amount=UsageAmount(remaining=0.0, unit="usd"),
                window="lifetime",
                status="exhausted",
            )
        ],
    )
    verdict = evaluate_quota_notice(
        provider=provider,
        model=f"{provider}/model",
        reports=[rep],
        expected_identities=["acct1"],
        api_key_present=True,
        now_ms=now_ms,
        radient_facts=RecoveryFacts(signed_in=True) if provider == "radient" else None,
    )
    assert verdict.state == "depleted", (provider, verdict.state)


def test_blocker1_radient_unverified_keeps_resend_with_api_key_present() -> None:
    now_ms = int(time.time() * 1000)
    rep = UsageReport(
        provider="radient",
        fetched_at=now_ms,
        identity="acct1",
        limits=[
            UsageLimit(
                id="radient:balance",
                label="Credit balance (USD)",
                amount=UsageAmount(remaining=0.0, unit="usd"),
                window="lifetime",
                status="exhausted",
            )
        ],
    )
    verdict = evaluate_quota_notice(
        provider="radient",
        model="radient/auto",
        reports=[rep],
        expected_identities=["acct1"],
        api_key_present=True,
        now_ms=now_ms,
        radient_facts=RecoveryFacts(
            signed_in=True,
            verification=VerificationFacts(email_verified=False, signup_grant="expired"),
        ),
        resend_available=True,
    )
    assert verdict.state == "unverified"
    assert "resend_verification" in [a.id for a in verdict.actions]


def test_generic_label_allowlists_and_serialization_roundtrips(ledger_env: Path) -> None:
    from local_operator.i18n.keys import providers_openai as ko
    from local_operator.i18n.keys import relay_shell as krs
    from local_operator.i18n.messages import render_resolved

    extra_label = render_resolved(ko.usage_extra_credits())
    api_label = render_resolved(krs.usage_api_key_spend())
    assert extra_label == "Extra credits"
    assert api_label == "API key spend"

    credits = UsageLimit(
        id="openai:credits",
        label=extra_label,
        amount=UsageAmount(remaining=12.0, unit="credits"),
        detail="~40 local messages",
        detail_hint="Rough estimate hint",
    )
    spend = UsageLimit(
        id="openai:key-spend",
        label=api_label,
        amount=UsageAmount(used=42.5, unit="usd"),
        window="30d",
        detail="$1 last 24h · $2 last 7d · $42.50 last 30d",
        detail_hint=render_resolved(krs.usage_api_key_spend_hint()),
    )
    report = UsageReport(
        provider="openai", limits=[credits, spend], fetched_at=int(time.time() * 1000)
    )

    # phone_usage_label allowlist: exact local strings pass, untrusted never do.
    assert phone_usage_label(report, credits) == extra_label
    assert phone_usage_label(report, spend) == api_label
    evil_credits = dataclasses.replace(credits, label="Upstream workspace secret")
    evil_spend = dataclasses.replace(spend, label="Upstream workspace secret")
    assert phone_usage_label(report, evil_credits) is None
    assert phone_usage_label(report, evil_spend) is None
    wrong_id = dataclasses.replace(credits, id="openai:other")
    assert phone_usage_label(report, wrong_id) is None

    # asdict -> report_from_dict round-trip preserves label, detail and detail_hint.
    for lim in (credits, spend):
        restored = report_from_dict(dataclasses.asdict(report))
        assert restored is not None
        r_lim = next(x for x in restored.limits if x.id == lim.id)
        assert (
            r_lim.label == lim.label
            and r_lim.detail == lim.detail
            and r_lim.detail_hint == lim.detail_hint
        )

    # report_to_dict / report_from_dict + desktop UsageReports model_dump round-trip.
    via_cache = report_from_dict(report_to_dict(report))
    assert via_cache is not None
    assert via_cache.limits[0].detail_hint == credits.detail_hint
    assert via_cache.limits[1].detail_hint == spend.detail_hint

    wire = UsageReports(**_usage_result([report], live=True)).model_dump()
    assert wire["reports"][0]["limits"][1]["label"] == api_label
    assert wire["reports"][0]["limits"][1]["detail_hint"] == spend.detail_hint
    rebuilt = report_from_dict(wire["reports"][0])
    assert rebuilt is not None
    assert phone_usage_label(rebuilt, rebuilt.limits[1]) == api_label


def test_fetch_openai_oauth_emits_localized_extra_credits_label() -> None:
    payload = {
        "plan_type": "plus",
        "credits": {
            "balance": 26.4,
            "has_credits": True,
            "unlimited": False,
            "overage_limit_reached": False,
            "approx_local_messages": [1240, 3890],
            "approx_cloud_messages": [310, 970],
        },
        "spend_control": {"reached": False},
    }

    async def run() -> UsageReport | None:
        async with _oauth_client(payload=payload) as client:
            return await usage_mod.fetch_openai_oauth(client, "tok")

    rep = asyncio.run(run())
    assert rep is not None
    row = next(lim for lim in rep.limits if lim.id == "openai:credits")
    assert row.label == "Extra credits"
    assert "~1,240–3,890" in row.detail and row.detail_hint
    assert phone_usage_label(rep, row) == "Extra credits"


@pytest.mark.parametrize(
    "provider,model",
    [("radient", "radient/auto"), ("openai", "gpt-5"), ("anthropic", "claude-sonnet-4")],
)
def test_dual_route_api_key_present_never_silences_oauth_depleted(
    provider: str, model: str
) -> None:
    from local_operator.providers.quota_notice import evaluate_quota_notice
    from local_operator.providers.radient_recovery import (
        RecoveryFacts,
        VerificationFacts,
    )

    now_ms = int(time.time() * 1000)
    exhausted = UsageReport(
        provider=provider,
        limits=[
            UsageLimit(
                id=f"{provider}:5h",
                label="5 hour",
                amount=UsageAmount(used=100.0, limit=100.0, used_fraction=1.0, unit="percent"),
                window="5h",
                status="exhausted",
            )
        ],
    )
    facts = (
        RecoveryFacts(signed_in=True, verification=VerificationFacts(email_verified=True))
        if provider == "radient"
        else None
    )
    verdict = evaluate_quota_notice(
        provider=provider,
        model=model,
        reports=[exhausted],
        now_ms=now_ms,
        api_key_present=True,
        radient_facts=facts,
    )
    assert verdict.state == "depleted", (provider, verdict.state)


def test_radient_api_key_present_unverified_keeps_resend_action() -> None:
    from local_operator.providers.quota_notice import evaluate_quota_notice
    from local_operator.providers.radient_recovery import (
        RecoveryFacts,
        VerificationFacts,
    )

    verdict = evaluate_quota_notice(
        provider="radient",
        model="radient/auto",
        reports=[
            UsageReport(
                provider="radient",
                limits=[
                    UsageLimit(
                        id="radient:balance",
                        label="Credit balance (USD)",
                        amount=UsageAmount(remaining=0.0),
                        window="lifetime",
                        shared=True,
                    )
                ],
            )
        ],
        now_ms=int(time.time() * 1000),
        api_key_present=True,
        radient_facts=RecoveryFacts(
            signed_in=True,
            verification=VerificationFacts(signup_grant="pending", email_verified=False),
        ),
        resend_available=True,
    )
    assert verdict.state == "unverified", verdict.state
    assert "resend_verification" in [a.id for a in verdict.actions]


# ---------------------------------------------------------------------------
# MAJOR 2 regressions: multi-key ledger scoping by verified per-key identity
# ---------------------------------------------------------------------------


class _FakeKeyAuthStore:
    """Minimal AuthStore surface used by ``resolve_metered_key_scope``."""

    def __init__(self, rows: list[Any], *, shared_ref: str | None = None) -> None:
        self._rows = rows
        self._shared_ref = shared_ref

    def list_credentials(self, provider: str | None = None) -> list[Any]:
        return [r for r in self._rows if provider is None or r.provider == provider]

    def _row_matches_key(self, row: Any, api_key: str) -> bool:
        return row.data.get("key") == api_key

    def _account_ref_for_row(self, row: Any) -> str | None:
        if self._shared_ref is not None:
            return self._shared_ref
        return row.data.get("_ref")


def _stored_api_key_row(row_id: int, secret: str, ref: str | None, account_id: str | None = None):
    from types import SimpleNamespace

    return SimpleNamespace(
        id=row_id,
        provider="openai",
        credential_type="api_key",
        data={"key": secret, "_ref": ref, **({"account_id": account_id} if account_id else {})},
    )


@pytest.mark.asyncio
async def test_metered_oauth_uses_only_served_vertex_account(ledger_env, monkeypatch) -> None:
    from local_operator.providers import auth_store, controller
    from local_operator.providers.usage_cache import UsageCacheStore

    now = int(time.time() * 1000)
    provider = "google-vertex"
    rows = _steady_billed_rows(provider, now, hours=48, hourly_usd=1, account_ref="a")
    for row in rows[-4:]:
        row["cost_micro"] = 5_000_000
    rows.extend(_steady_billed_rows(provider, now, hourly_usd=99, account_ref="b"))
    rows.extend(
        _steady_billed_rows(
            provider,
            now,
            hourly_usd=99,
            account_ref="a",
            billing_basis=BASIS_SUBSCRIPTION,
        )
    )
    _write_calls(ledger_env, rows)
    credentials = [_stored_api_key_row(i, "", ref) for i, ref in enumerate(("a", "b"), 1)]
    for credential in credentials:
        credential.provider = provider
        credential.credential_type = "oauth"
    store = _FakeKeyAuthStore(credentials)
    monkeypatch.setattr(auth_store, "shared_auth_store", lambda: store)
    cache = UsageCacheStore(ledger_env.parent / "usage.db")
    ctrl = controller.ProviderController(cast(Any, store), login_callbacks=None, usage_cache=cache)
    access = auth_store.OAuthAccess(access_token="fixture", credential_id=1, account_ref="a")
    try:
        async with httpx.AsyncClient() as client:
            report = await ctrl._fetch_one(client, provider, access=access)
            assert report is not None
            assert report.limits[0].id == "google-vertex:user-spend"
            assert report.limits[0].amount.used == 64.0
            assert report.spend_run_rate is not None
            assert report.spend_run_rate.scope == "account"
            assert 60 < report.spend_run_rate.daily_usd < 120
            credentials[1].data["_ref"] = "a"
            assert await ctrl._fetch_one(client, provider, access=access) is None
    finally:
        cache.close()


def test_ledger_steady_rate_across_partial_hour_phases(ledger_env: Path) -> None:
    rows = _steady_billed_rows("openai", T_REF, hours=48, hourly_usd=2.0)
    _write_calls(ledger_env, rows)
    for minute in range(60):
        now = T_REF + minute * 60_000
        ledger = read_metered_ledger_spend(("openai",), now, db_path=ledger_env)
        assert ledger is not None and ledger.run_rate is not None
        assert ledger.run_rate.as_of_ms == now
        assert ledger.run_rate.daily_usd == pytest.approx(48.0, rel=0.05), minute


def _seed_two_keys_plus_null(ledger_env: Path, now_ms: int) -> None:
    _write_calls(
        ledger_env,
        _steady_billed_rows("openai", now_ms, hours=48, hourly_usd=2.0, account_ref="acctref_key_A")
        + _steady_billed_rows(
            "openai", now_ms, hours=48, hourly_usd=40.0, account_ref="acctref_key_B"
        )
        + _steady_billed_rows("openai", now_ms, hours=48, hourly_usd=100.0, account_ref=None),
    )


@pytest.mark.asyncio
async def test_multi_key_account_id_and_explicit_ref_isolate_single_key(
    ledger_env: Path,
) -> None:
    """(a) Key A ($2/h) must show $48/day, never the $1008/day pool sum of A+B."""
    now_ms = int(time.time() * 1000)
    _seed_two_keys_plus_null(ledger_env, now_ms)

    async with httpx.AsyncClient() as client:
        a_rep = await usage_mod.fetch_usage(
            client, "openai", api_key="sk-key-A", account_id="acctref_key_A"
        )
        b_rep = await usage_mod.fetch_usage(
            client, "openai", api_key="sk-key-B", account_id="acctref_key_B"
        )
        a_direct = await fetch_metered_api_key_report(
            "openai", account_id="acctref_key_A", secret="sk-key-A", t_ref_ms=now_ms
        )
    for rep in (a_rep, a_direct):
        assert rep is not None
        assert [lim.id for lim in rep.limits] == ["openai:key-spend"]
        assert rep.limits[0].label == "API key spend"
        assert rep.spend_run_rate is not None and rep.spend_run_rate.scope == "key"
        assert math.isclose(rep.spend_run_rate.daily_usd, 48.0, rel_tol=0.05)
        # A 30d sum = 48h * $2 = $96 (not $2016 A+B sum and not including NULL $100/h rows).
        assert math.isclose(rep.limits[0].amount.used or 0.0, 96.0, abs_tol=1e-6)
        assert "$1,008" not in rep.limits[0].detail and "$960" not in rep.limits[0].detail
    assert b_rep is not None and b_rep.spend_run_rate is not None
    assert math.isclose(b_rep.spend_run_rate.daily_usd, 960.0, rel_tol=0.05)
    assert b_rep.spend_run_rate.scope == "key"
    assert math.isclose(b_rep.limits[0].amount.used or 0.0, 1920.0, abs_tol=1e-6)


@pytest.mark.asyncio
async def test_secret_resolves_stored_per_key_account_ref_and_ignores_null_and_other_key(
    ledger_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Secret resolves stored key row ref; NULL/other keys never summed."""
    now_ms = int(time.time() * 1000)
    _seed_two_keys_plus_null(ledger_env, now_ms)
    store = _FakeKeyAuthStore(
        [
            _stored_api_key_row(11, "sk-key-A", "acctref_key_A"),
            _stored_api_key_row(12, "sk-key-B", "acctref_key_B"),
        ]
    )
    import local_operator.providers.auth_store as auth_mod

    monkeypatch.setattr(auth_mod, "shared_auth_store", lambda *a, **k: store)

    async with httpx.AsyncClient():
        # account_id deliberately points at B: secret's stored row identity must win.
        a_only_secret = await fetch_metered_api_key_report(
            "openai", secret="sk-key-A", t_ref_ms=now_ms
        )
        b_only_secret = await fetch_metered_api_key_report(
            "openai", secret="sk-key-B", t_ref_ms=now_ms
        )
    assert a_only_secret is not None and a_only_secret.spend_run_rate is not None
    assert math.isclose(a_only_secret.spend_run_rate.daily_usd, 48.0, rel_tol=0.05)
    # NULL $100/h ($2400/day) and B $40/h ($960/day) are excluded from A's totals.
    assert (
        "$960" not in a_only_secret.limits[0].detail
        and "$1,008" not in a_only_secret.limits[0].detail
    )
    assert b_only_secret is not None and b_only_secret.spend_run_rate is not None
    assert math.isclose(b_only_secret.spend_run_rate.daily_usd, 960.0, rel_tol=0.05)

    # Vendor account_id on ONE stored row resolves that key's row ref too.
    store._rows = [
        _stored_api_key_row(11, "sk-key-A", "acctref_key_A", account_id="org-one-key"),
        _stored_api_key_row(12, "sk-key-B", "acctref_key_B", account_id="org-other"),
    ]
    by_vendor_acct = await fetch_metered_api_key_report(
        "openai", account_id="org-one-key", secret="", t_ref_ms=now_ms
    )
    assert by_vendor_acct is not None and by_vendor_acct.spend_run_rate is not None
    assert math.isclose(by_vendor_acct.spend_run_rate.daily_usd, 48.0, rel_tol=0.05)


@pytest.mark.asyncio
async def test_unattributed_and_nonmatching_identity_never_produce_scope_key(
    ledger_env: Path,
) -> None:
    """(b) ``account_ref=None`` / other-key rows never sum into a ``scope='key'`` figure."""
    now_ms = int(time.time() * 1000)
    _seed_two_keys_plus_null(ledger_env, now_ms)

    # No identity supplied (env/override key not in AuthStore): suppress, never pool sum as key.
    unscoped = await fetch_metered_api_key_report("openai", secret="env-unstored", t_ref_ms=now_ms)
    assert unscoped is None
    direct_ledger = read_metered_ledger_spend(
        ("openai",), now_ms, db_path=ledger_env, account_ref="nonexistent-ref", scope="key"
    )
    assert direct_ledger is None

    # Explicit key A ref present, but ledger holds ONLY NULL-ref rows -> None (no NULL fallback).
    db_null_only = ledger_env.parent / "null_only.db"
    _write_calls(db_null_only, _steady_billed_rows("openai", now_ms, hours=48, hourly_usd=5.0))
    only_null = await fetch_metered_api_key_report(
        "openai", account_ref="refA", t_ref_ms=now_ms, db_path=db_null_only
    )
    assert only_null is None


@pytest.mark.asyncio
async def test_shared_account_ref_across_multiple_keys_never_claims_scope_key(
    ledger_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(c) ``account_ref`` shared by multiple keys must not be labelled ``scope='key'``."""
    now_ms = int(time.time() * 1000)
    _write_calls(
        ledger_env,
        _steady_billed_rows("openai", now_ms, hours=48, hourly_usd=2.0, account_ref="shared-ref")
        + _steady_billed_rows(
            "openai", now_ms, hours=48, hourly_usd=40.0, account_ref="shared-ref"
        ),
    )
    store = _FakeKeyAuthStore(
        [
            _stored_api_key_row(11, "sk-key-A", "shared-ref"),
            _stored_api_key_row(12, "sk-key-B", "shared-ref"),
        ],
        shared_ref="shared-ref",
    )
    import local_operator.providers.auth_store as auth_mod

    monkeypatch.setattr(auth_mod, "shared_auth_store", lambda *a, **k: store)

    via_secret = await fetch_metered_api_key_report("openai", secret="sk-key-A", t_ref_ms=now_ms)
    via_explicit = await fetch_metered_api_key_report(
        "openai", account_ref="shared-ref", t_ref_ms=now_ms
    )
    assert via_secret is None and via_explicit is None

    # Vendor account_id shared by two stored keys is likewise never a single-key claim.
    store2 = _FakeKeyAuthStore(
        [
            _stored_api_key_row(11, "sk-key-A", "refA", account_id="org-shared"),
            _stored_api_key_row(12, "sk-key-B", "refB", account_id="org-shared"),
        ]
    )
    monkeypatch.setattr(auth_mod, "shared_auth_store", lambda *a, **k: store2)
    via_vendor_acct = await fetch_metered_api_key_report(
        "openai", account_id="org-shared", t_ref_ms=now_ms
    )
    assert via_vendor_acct is None


@pytest.mark.asyncio
async def test_oauth_subscription_rows_and_native_key_spend_untouched(
    ledger_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(d) No run rate on subscription rows; native key spend never clobbered."""
    now_ms = int(time.time() * 1000)
    _write_calls(
        ledger_env,
        _steady_billed_rows(
            "openai",
            now_ms,
            hours=48,
            hourly_usd=500.0,
            billing_basis=BASIS_SUBSCRIPTION,
            account_ref="acctref_key_A",
        ),
    )
    sub_only = await fetch_metered_api_key_report(
        "openai", account_ref="acctref_key_A", secret="sk-key-A", t_ref_ms=now_ms
    )
    assert sub_only is None

    # Native OpenRouter API-key report keeps exact native scope/counter and is never clobbered.
    native_or = UsageReport(
        provider="openrouter",
        fetched_at=now_ms,
        limits=[
            UsageLimit(
                id="openrouter:spend",
                label="Key spend",
                amount=UsageAmount(used=9187.69, unit="usd"),
            )
        ],
        spend_run_rate=SpendRunRate(412.18, 12365.4, "key", "openrouter_counter", 5.0, now_ms),
    )

    async def fake_or(client: httpx.AsyncClient, secret: str) -> UsageReport:
        return native_or

    monkeypatch.setattr(usage_mod, "fetch_openrouter", fake_or)
    async with httpx.AsyncClient() as client:
        got = await usage_mod.fetch_usage(
            client, "openrouter", api_key="sk-or-key", account_ref="acctref_key_A"
        )
    assert got is native_or
    assert got is not None
    assert got.spend_run_rate is not None and got.spend_run_rate.basis == "openrouter_counter"
    assert [lim.id for lim in got.limits] == ["openrouter:spend"]


# ---------------------------------------------------------------------------
# Controller ``_fetch_one`` -> ``fetch_usage`` ``account_ref`` call contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_one_omits_account_ref_kwarg_when_unresolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-PR ``fetch_usage`` stubs (no ``account_ref`` param) are never broken.

    ``_fetch_provider`` catches per-account exceptions into empty results, so an
    unconditional ``account_ref=None`` kwarg used to raise TypeError inside the
    stubs and surface as silent ``[]`` usage rather than a visible failure.
    """
    from types import SimpleNamespace

    from local_operator.providers import controller as controller_mod
    from local_operator.providers.auth_store import OAuthAccess
    from local_operator.providers.usage_cache import UsageCacheStore

    calls: list[dict[str, Any]] = []

    async def strict_fetch(
        client: httpx.AsyncClient,
        provider: str,
        *,
        api_key: str | None,
        access_token: str | None,
        account_id: str | None,
        oauth_creds: dict[str, Any] | None = None,
        extra_creds: dict[str, Any] | None = None,
    ) -> UsageReport:
        calls.append(
            {
                "api_key": api_key,
                "access_token": access_token,
                "account_id": account_id,
                "oauth_creds": oauth_creds,
                "extra_creds": extra_creds,
            }
        )
        return UsageReport(provider=provider, limits=[])

    class _EnvStore:
        async def get_api_key(self, provider: str) -> str | None:
            return "sk-env-key"

    monkeypatch.setattr(controller_mod, "fetch_usage", strict_fetch)
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    ctrl = controller_mod.ProviderController(
        cast(Any, _EnvStore()), login_callbacks=None, usage_cache=cache
    )
    try:
        async with httpx.AsyncClient() as client:
            # 1. access=None (API-key cascade / env route).
            r1 = await ctrl._fetch_one(client, "openrouter", access=None)
            # 2. OAuth row carrying its own account_ref (must NOT leak into key spend).
            r2 = await ctrl._fetch_one(
                client,
                "openrouter",
                access=OAuthAccess(
                    access_token="oauth-tok",
                    credential_id=1,
                    kind="oauth",
                    account_id="acct-1",
                    account_ref="oauth-row-ref",
                ),
            )
            # 3. Non-OAuth access with account_ref=None.
            r3 = await ctrl._fetch_one(
                client,
                "openrouter",
                access=OAuthAccess(
                    access_token="sk-api", credential_id=2, kind="api_key", account_ref=None
                ),
            )
            # 4. Non-OAuth test double lacking the account_ref attribute entirely.
            r4 = await ctrl._fetch_one(
                client,
                "openrouter",
                access=cast(
                    Any,
                    SimpleNamespace(kind="api_key", access_token="sk-ns", account_id=None),
                ),
            )
    finally:
        cache.close()

    assert all(r is not None for r in (r1, r2, r3, r4))
    assert len(calls) == 4
    pre_pr_keys = {
        "api_key",
        "access_token",
        "account_id",
        "oauth_creds",
        "extra_creds",
    }
    for call in calls:
        assert set(call) == pre_pr_keys
        assert "account_ref" not in call
    assert calls[0]["api_key"] == "sk-env-key"
    assert calls[1]["access_token"] == "oauth-tok" and calls[1]["api_key"] is None
    assert calls[2]["api_key"] == "sk-api"
    assert calls[3]["api_key"] == "sk-ns"


@pytest.mark.asyncio
async def test_fetch_one_forwards_resolved_api_key_account_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real non-None stored API-key ``account_ref`` reaches ``fetch_usage``."""
    from local_operator.providers import controller as controller_mod
    from local_operator.providers.auth_store import OAuthAccess
    from local_operator.providers.usage_cache import UsageCacheStore

    calls: list[dict[str, Any]] = []

    async def recording_fetch(
        client: httpx.AsyncClient,
        provider: str,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        account_id: str | None = None,
        oauth_creds: dict[str, Any] | None = None,
        extra_creds: dict[str, Any] | None = None,
        account_ref: str | None = None,
    ) -> UsageReport:
        calls.append(dict(locals()))
        return UsageReport(provider=provider, limits=[])

    monkeypatch.setattr(controller_mod, "fetch_usage", recording_fetch)
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    ctrl = controller_mod.ProviderController(
        cast(Any, object()), login_callbacks=None, usage_cache=cache
    )
    try:
        async with httpx.AsyncClient() as client:
            for key_secret, ref, cred_id in (
                ("sk-key-A", "acctref_key_A", 11),
                ("sk-key-B", "acctref_key_B", 12),
            ):
                rep = await ctrl._fetch_one(
                    client,
                    "openai",
                    access=OAuthAccess(
                        access_token=key_secret,
                        credential_id=cred_id,
                        kind="api_key",
                        account_ref=ref,
                    ),
                )
                assert rep is not None
    finally:
        cache.close()

    assert [(c["api_key"], c["account_ref"]) for c in calls] == [
        ("sk-key-A", "acctref_key_A"),
        ("sk-key-B", "acctref_key_B"),
    ]


@pytest.mark.asyncio
async def test_fetch_one_real_fetch_usage_isolates_multi_key_ledger_spend(
    ledger_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end ``_fetch_one`` -> real ``fetch_usage``: Key A never sees Key B.

    Covers both threading modes: explicit ``access.account_ref`` on a stored
    API-key access, and the ``access=None`` route (``account_ref`` omitted from
    kwargs) where ``fetch_usage`` resolves the per-key ref from ``secret``.
    """
    import local_operator.providers.auth_store as auth_mod
    from local_operator.providers import controller as controller_mod
    from local_operator.providers.auth_store import OAuthAccess
    from local_operator.providers.usage_cache import UsageCacheStore

    now_ms = int(time.time() * 1000)
    _seed_two_keys_plus_null(ledger_env, now_ms)
    store = _FakeKeyAuthStore(
        [
            _stored_api_key_row(11, "sk-key-A", "acctref_key_A"),
            _stored_api_key_row(12, "sk-key-B", "acctref_key_B"),
        ]
    )
    monkeypatch.setattr(auth_mod, "shared_auth_store", lambda *a, **k: store)

    class _CascadeStore:
        async def get_api_key(self, provider: str) -> str | None:
            return "sk-key-B"

    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    ctrl = controller_mod.ProviderController(
        cast(Any, _CascadeStore()), login_callbacks=None, usage_cache=cache
    )
    try:
        async with httpx.AsyncClient() as client:
            rep_a = await ctrl._fetch_one(
                client,
                "openai",
                access=OAuthAccess(
                    access_token="sk-key-A",
                    credential_id=11,
                    kind="api_key",
                    account_ref="acctref_key_A",
                ),
            )
            # Same key resolved via secret on the access=None route needs a store
            # returning Key A's secret rather than Key B's.
            rep_a_cascade = await ctrl._fetch_one(
                client,
                "openai",
                access=OAuthAccess(
                    access_token="sk-key-A",
                    credential_id=11,
                    kind="api_key",
                    account_ref=None,
                ),
            )
            rep_b_default_route = await ctrl._fetch_one(client, "openai", access=None)
    finally:
        cache.close()

    assert rep_a is not None and rep_a.spend_run_rate is not None
    assert rep_a.spend_run_rate.scope == "key"
    assert math.isclose(rep_a.spend_run_rate.daily_usd, 48.0, rel_tol=0.05)

    assert rep_a_cascade is not None and rep_a_cascade.spend_run_rate is not None
    assert rep_a_cascade.spend_run_rate.scope == "key"
    assert math.isclose(rep_a_cascade.spend_run_rate.daily_usd, 48.0, rel_tol=0.05)

    assert rep_b_default_route is not None and rep_b_default_route.spend_run_rate is not None
    assert rep_b_default_route.spend_run_rate.scope == "key"
    assert math.isclose(rep_b_default_route.spend_run_rate.daily_usd, 960.0, rel_tol=0.05)


# ---------------------------------------------------------------------------
# Native balance-only API-key routes (DeepSeek, Moonshot/Kimi) + ledger run rate
# ---------------------------------------------------------------------------


def _seed_balance_api_key_store(
    provider: str,
    secret: str,
    ledger_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, str]:
    """Real ``AuthStore`` holding ONLY one ``api_key`` row, shared for scope lookup."""
    import local_operator.providers.auth_store as auth_mod
    from local_operator.providers.auth_store import AuthStore

    cfg_dir = Path(os.environ["LOCAL_OPERATOR_CONFIG_DIR"])
    store = AuthStore(db_path=ledger_env.parent / f"auth-{provider}.db", config_dir=cfg_dir)
    row = store.upsert_credential(provider, {"type": "api_key", "key": secret})
    ref = store._account_ref_for_row(row)
    assert isinstance(ref, str) and ref
    monkeypatch.setattr(auth_mod, "shared_auth_store", lambda *a, **k: store)
    return store, ref


def _patch_controller_transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    """Give ``ProviderController.fetch_usage``'s own ``AsyncClient`` a mock transport."""
    from types import SimpleNamespace

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "local_operator.providers.controller.httpx",
        SimpleNamespace(AsyncClient=lambda: httpx.AsyncClient(transport=transport)),
    )


def _assert_target_key_spend(
    rep: UsageReport | None,
    storage_id: str,
    expected_30d_usd: float,
    expected_daily_usd: float,
    ledger_env: Path,
    ref: str,
) -> None:
    assert rep is not None
    row_id = f"{storage_id}:key-spend"
    ids = [lim.id for lim in rep.limits]
    assert ids.count(row_id) == 1
    spend_row = next(lim for lim in rep.limits if lim.id == row_id)
    assert spend_row.label == "API key spend"
    assert spend_row.amount.used == pytest.approx(expected_30d_usd, abs=1e-6)
    rate = rep.spend_run_rate
    assert rate is not None
    assert rate.scope == "key" and rate.basis == "api_ledger"
    assert math.isclose(rate.daily_usd, expected_daily_usd, rel_tol=0.1)
    expected = read_metered_ledger_spend(
        (storage_id,), rep.fetched_at, db_path=ledger_env, account_ref=(ref,), scope="key"
    )
    assert expected is not None and expected.run_rate is not None
    assert math.isclose(rate.daily_usd, expected.run_rate.daily_usd, rel_tol=1e-9)
    assert math.isclose(rate.monthly_usd, expected.run_rate.monthly_usd, rel_tol=1e-9)


@pytest.mark.asyncio
async def test_fetch_usage_deepseek_balance_route_attaches_per_key_spend(
    ledger_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.providers import controller as controller_mod
    from local_operator.providers.usage_cache import UsageCacheStore

    now_ms = int(time.time() * 1000)
    secret = os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-deepseek-balance-key")
    store, ref = _seed_balance_api_key_store("deepseek", secret, ledger_env, monkeypatch)
    _write_calls(
        ledger_env,
        _steady_billed_rows("deepseek", now_ms, hours=96, hourly_usd=2.5, account_ref=ref)
        + _steady_billed_rows(
            "deepseek", now_ms, hours=96, hourly_usd=40.0, account_ref="other-key"
        )
        + _steady_billed_rows("deepseek", now_ms, hours=96, hourly_usd=100.0, account_ref=None)
        + _steady_billed_rows(
            "deepseek",
            now_ms,
            hours=96,
            hourly_usd=70.0,
            billing_basis=BASIS_SUBSCRIPTION,
            account_ref=ref,
        ),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL(usage_mod.DEEPSEEK_BALANCE_URL)
        return httpx.Response(
            200,
            json={
                "is_available": True,
                "balance_infos": [
                    {
                        "currency": "USD",
                        "total_balance": "250.50",
                        "granted_balance": "0.50",
                        "topped_up_balance": "250.00",
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    _patch_controller_transport(monkeypatch, handler)
    cache = UsageCacheStore(tmp_path / "usage_cache_deepseek.db")
    try:
        async with httpx.AsyncClient(transport=transport) as client:
            rep = await usage_mod.fetch_usage(client, "deepseek", api_key=secret)
        assert rep is not None and rep.provider == "deepseek"
        ids = [lim.id for lim in rep.limits]
        assert "deepseek:balance:usd" in ids
        bal = next(lim for lim in rep.limits if lim.id == "deepseek:balance:usd")
        assert bal.label == "Balance (USD)" and bal.amount.remaining == 250.5
        _assert_target_key_spend(rep, "deepseek", 240.0, 60.0, ledger_env, ref)

        # Exact TUI /usage and desktop path: real ProviderController on real AuthStore
        # holding ONLY that api_key row (no OAuth identity).
        ctrl = controller_mod.ProviderController(
            cast(Any, store), login_callbacks=None, usage_cache=cache
        )
        reports = await ctrl.fetch_usage(["deepseek"], force_refresh=True)
        assert len(reports) == 1 and reports[0].provider == "deepseek"
        cids = [lim.id for lim in reports[0].limits]
        assert "deepseek:balance:usd" in cids
        _assert_target_key_spend(reports[0], "deepseek", 240.0, 60.0, ledger_env, ref)
    finally:
        cache.close()
        store.close()


@pytest.mark.asyncio
async def test_fetch_usage_kimi_balance_route_attaches_per_key_spend(
    ledger_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.providers import controller as controller_mod
    from local_operator.providers.usage_cache import UsageCacheStore

    # Production analytics stamps calls.provider = credential_provider_id("kimi") == "kimi",
    # which equals canonical_storage_provider("kimi") and report.provider on moonshot-balance.
    assert canonical_storage_provider("kimi") == "kimi"
    assert usage_mod._FETCHERS["kimi"][1] == "moonshot-balance"

    now_ms = int(time.time() * 1000)
    secret = os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-kimi-balance-key")
    store, ref = _seed_balance_api_key_store("kimi", secret, ledger_env, monkeypatch)
    _write_calls(
        ledger_env,
        _steady_billed_rows("kimi", now_ms, hours=96, hourly_usd=1.5, account_ref=ref)
        + _steady_billed_rows(
            "kimi", now_ms, hours=96, hourly_usd=50.0, account_ref="other-kimi-key"
        )
        + _steady_billed_rows("kimi", now_ms, hours=96, hourly_usd=80.0, account_ref=None),
    )

    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        assert request.url.path.endswith("/users/me/balance")
        return httpx.Response(
            200,
            json={
                "data": {"available_balance": 88.0, "voucher_balance": 8.0, "cash_balance": 80.0}
            },
        )

    transport = httpx.MockTransport(handler)
    _patch_controller_transport(monkeypatch, handler)
    cache = UsageCacheStore(tmp_path / "usage_cache_kimi.db")
    try:
        async with httpx.AsyncClient(transport=transport) as client:
            rep = await usage_mod.fetch_usage(client, "kimi", api_key=secret)
        assert rep is not None and rep.provider == "kimi"
        ids = [lim.id for lim in rep.limits]
        assert "kimi:balance" in ids
        bal = next(lim for lim in rep.limits if lim.id == "kimi:balance")
        assert bal.amount.remaining == 88.0
        _assert_target_key_spend(rep, "kimi", 144.0, 36.0, ledger_env, ref)

        ctrl = controller_mod.ProviderController(
            cast(Any, store), login_callbacks=None, usage_cache=cache
        )
        reports = await ctrl.fetch_usage(["kimi"], force_refresh=True)
        assert len(reports) == 1 and reports[0].provider == "kimi"
        assert "kimi:balance" in [lim.id for lim in reports[0].limits]
        _assert_target_key_spend(reports[0], "kimi", 144.0, 36.0, ledger_env, ref)
        assert seen_hosts and all(host == "api.moonshot.cn" for host in seen_hosts)
    finally:
        cache.close()
        store.close()


@pytest.mark.asyncio
async def test_fetch_usage_deepseek_balance_without_per_key_spend_unchanged(
    ledger_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_ms = int(time.time() * 1000)
    secret = os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-deepseek-empty-ledger-key")
    store, ref = _seed_balance_api_key_store("deepseek", secret, ledger_env, monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "is_available": True,
                "balance_infos": [{"currency": "USD", "total_balance": "42.00"}],
            },
        )

    transport = httpx.MockTransport(handler)
    try:
        async with httpx.AsyncClient(transport=transport) as client:
            # 1. No ledger DB / zero rows at all -> native balance only.
            rep_empty = await usage_mod.fetch_usage(client, "deepseek", api_key=secret)

            # 2. Subscription-only rows for this key plus decoy billed rows for other/NULL ref.
            _write_calls(
                ledger_env,
                _steady_billed_rows(
                    "deepseek",
                    now_ms,
                    hours=48,
                    hourly_usd=9.0,
                    billing_basis=BASIS_SUBSCRIPTION,
                    account_ref=ref,
                )
                + _steady_billed_rows(
                    "deepseek", now_ms, hours=48, hourly_usd=40.0, account_ref="other-key"
                )
                + _steady_billed_rows(
                    "deepseek", now_ms, hours=48, hourly_usd=100.0, account_ref=None
                ),
            )
            rep_other_and_null = await usage_mod.fetch_usage(client, "deepseek", api_key=secret)
            rep_explicit_ref = await usage_mod.fetch_usage(
                client, "deepseek", api_key=secret, account_ref=ref
            )

            # 3. Unstored (env) key with only other-key/NULL billed rows: never sum pool as key.
            rep_unstored = await usage_mod.fetch_usage(
                client, "deepseek", api_key="fixture-unstored-env-key"
            )

        for rep in (rep_empty, rep_other_and_null, rep_explicit_ref, rep_unstored):
            assert rep is not None and rep.provider == "deepseek"
            assert [lim.id for lim in rep.limits] == ["deepseek:balance:usd"]
            assert rep.limits[0].label == "Balance (USD)"
            assert rep.spend_run_rate is None
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["deepseek", "kimi"])
@pytest.mark.parametrize("status", [401, 500])
async def test_fetch_usage_balance_only_native_failure_returns_none_anti_poison(
    provider: str,
    status: int,
    ledger_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.providers import controller as controller_mod
    from local_operator.providers.usage_cache import UsageCacheStore

    now_ms = int(time.time() * 1000)
    secret = os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-native-fail-key")
    store, ref = _seed_balance_api_key_store(provider, secret, ledger_env, monkeypatch)
    _write_calls(
        ledger_env,
        _steady_billed_rows(provider, now_ms, hours=96, hourly_usd=5.0, account_ref=ref),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": "native endpoint failure"})

    _patch_controller_transport(monkeypatch, handler)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert await usage_mod.fetch_usage(client, provider, api_key=secret) is None

        # End-to-end anti-poisoning: ledger has real spend for this key, but native
        # failure must never write a ledger-only report into UsageCacheStore.
        cache = UsageCacheStore(tmp_path / f"usage_cache_fail_{provider}_{status}.db")
        try:
            ctrl = controller_mod.ProviderController(
                cast(Any, store), login_callbacks=None, usage_cache=cache
            )
            assert await ctrl.fetch_usage([provider], force_refresh=True) == []
        finally:
            cache.close()
    finally:
        store.close()


@pytest.mark.asyncio
async def test_balance_only_augment_keeps_native_rate_and_openrouter_untouched(
    ledger_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_ms = int(time.time() * 1000)
    secret = os.environ.get("LOP_TEST_FIXTURE_KEY", "fixture-native-rate-key")
    store, ref = _seed_balance_api_key_store("deepseek", secret, ledger_env, monkeypatch)
    _write_calls(
        ledger_env,
        _steady_billed_rows("deepseek", now_ms, hours=48, hourly_usd=3.0, account_ref=ref)
        + _steady_billed_rows("openrouter", now_ms, hours=48, hourly_usd=9.0, account_ref=ref),
    )
    try:
        native_rate = SpendRunRate(1.25, 37.5, "key", "balance_drawdown", 5.0, now_ms)
        report = UsageReport(
            provider="deepseek",
            fetched_at=now_ms,
            limits=[
                UsageLimit(
                    id="deepseek:balance:usd",
                    label="Balance (USD)",
                    amount=UsageAmount(remaining=50.0, unit="usd"),
                )
            ],
            spend_run_rate=native_rate,
        )
        # Unrelated account_id never overrides explicit account_ref (or secret).
        out = await usage_mod._augment_oauth_report_with_api_key_spend(
            report,
            "deepseek",
            t_ref_ms=now_ms,
            account_ref=ref,
            account_id="unrelated-account-id",
            secret=secret,
        )
        assert out.spend_run_rate is native_rate
        assert [lim.id for lim in out.limits].count("deepseek:key-spend") == 1
        # Second augmentation is idempotent and still leaves native rate intact.
        again = await usage_mod._augment_oauth_report_with_api_key_spend(
            out, "deepseek", t_ref_ms=now_ms, secret=secret
        )
        assert again.spend_run_rate is native_rate
        assert [lim.id for lim in again.limits].count("deepseek:key-spend") == 1

        from local_operator.providers.api_key_spend import resolve_metered_key_scope

        refs, scope = resolve_metered_key_scope(
            "deepseek", secret=secret, account_id="unrelated-account-id"
        )
        assert refs == (ref,) and scope == "key"

        # OpenRouter API-key route keeps native spend & counter run rate without
        # appending a duplicate local-ledger API key spend row.
        native_or = UsageReport(
            provider="openrouter",
            fetched_at=now_ms,
            limits=[
                UsageLimit(
                    id="openrouter:spend",
                    label="Key spend",
                    amount=UsageAmount(used=9187.0, unit="usd"),
                )
            ],
            spend_run_rate=SpendRunRate(412.18, 12365.4, "key", "openrouter_counter", 5.0, now_ms),
        )

        async def fake_or(client: httpx.AsyncClient, key: str) -> UsageReport:
            return native_or

        monkeypatch.setattr(usage_mod, "fetch_openrouter", fake_or)
        async with httpx.AsyncClient() as client:
            or_rep = await usage_mod.fetch_usage(
                client, "openrouter", api_key=secret, account_ref=ref
            )
        assert or_rep is not None and or_rep is native_or
        assert [lim.id for lim in or_rep.limits] == ["openrouter:spend"]
        assert or_rep.spend_run_rate is not None
        assert or_rep.spend_run_rate.basis == "openrouter_counter"
    finally:
        store.close()
