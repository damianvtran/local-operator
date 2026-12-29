"""Regression & parity tests for Phase 2 Workstream A (provider usage & analytics
hourly metered-spend rollup under heavy load).

Covers:
1. Bit-exact parity between ``metered_spend_hourly`` fast path, unmigrated SQL
   aggregate fallback, and the reference raw ``calls`` scan across billed rows,
   ``cost_micro == 0`` rows, unpriced ``cost_known == 0`` rows, Z.AI
   ``allow_plan_label_for_priced``, ``account_ref`` NULL/blank/non-null filters,
   mid-hour ``prune()`` boundaries, and live tail ``id > watermark_id`` rows.
2. Mixed-fleet safety: ``record`` / ``record_batch`` never touch
   ``metered_spend_hourly``; bounded incremental ``sweep_metered_spend_hourly``
   advances ``watermark_id`` atomically in batches.
3. ``EXPLAIN QUERY PLAN`` guarantees: interior rollup uses
   ``idx_metered_spend_hourly_prov_hour``, 1-hour boundary slices use
   ``idx_calls_ts``, and small live tails use the primary-key range scan.
4. Read-only guarantee and live short-TTL memo invalidation.
5. ``ProviderController`` parallel per-account fetch (concurrency + order +
   single console attempt) and ``fetch_usage`` single-flight coalescing
   (including ``force_refresh=True`` isolation and leader-cancel recovery).
6. ``GET /v1/desktop/usage`` off-loop execution on ``executors.interactive``
   and non-blocking background rollup warmup on ``executors.background``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from local_operator.analytics.model import CallSnapshot
from local_operator.analytics.recorder import AnalyticsRecorder
from local_operator.analytics.store import AnalyticsStore
from local_operator.config import ConfigManager
from local_operator.providers import api_key_spend
from local_operator.providers.api_key_spend import (
    BASIS_API_LEDGER,
    LEDGER_LOOKBACK_MS,
    RUN_RATE_MIN_SPAN_H,
    MeteredLedgerSpend,
    _clear_ledger_spend_memo,
    _token_priced_micro,
    read_metered_ledger_spend,
)
from local_operator.providers.auth_store import AuthStore, OAuthAccess
from local_operator.providers.controller import ProviderController
from local_operator.providers.registry import LOCAL_BILLING_PROVIDER_IDS
from local_operator.providers.spend_run_rate import (
    HOUR_MS,
    UTC_DAY_MS,
    SpendRunRate,
    estimate_spend_run_rate,
)
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.providers.usage_cache import UsageCacheStore
from local_operator.server.routes import auth, desktop_catalogues
from local_operator.server.utils.desktop_auth import DesktopAuth
from local_operator.server.utils.executors import ServerExecutors
from local_operator.session.channel_spend import BASIS_BILLED, BASIS_SUBSCRIPTION

# Fixed historical timestamps (hour-aligned and mid-hour) far from wall clock so
# the live short-TTL memo never interferes with deterministic parity checks.
T_REF_ALIGNED = (1_790_000_000_000 // HOUR_MS) * HOUR_MS
T_REF_MID_HOUR = T_REF_ALIGNED + 23 * 60_000 + 17_456


def _reference_raw_read(
    db_path: Path,
    provider_slugs: list[str],
    t_ref_ms: int,
    *,
    allow_plan_label_for_priced: bool = False,
    account_ref: str | list[str] | None = None,
    scope: str = "key",
) -> MeteredLedgerSpend | None:
    """Reference implementation matching the original full raw ``calls`` scan."""
    refs = (
        [
            r.strip()
            for r in ([account_ref] if isinstance(account_ref, str) else account_ref)
            if r.strip()
        ]
        if account_ref is not None
        else []
    )
    slugs = [
        s.strip().lower()
        for s in provider_slugs
        if s.strip().lower() not in LOCAL_BILLING_PROVIDER_IDS
    ]
    t_ref_int = int(t_ref_ms)
    t_ref_f = float(t_ref_int)
    lo_ms = t_ref_int - LEDGER_LOOKBACK_MS
    allow_zai = allow_plan_label_for_priced and all(s in ("zai", "zai-oauth") for s in slugs)

    placeholders = ", ".join("?" for _ in slugs)
    basis_sql = "AND billing_basis IN (?, ?)" if allow_zai else "AND billing_basis = ?"
    basis_params = [BASIS_BILLED, BASIS_SUBSCRIPTION] if allow_zai else [BASIS_BILLED]
    ref_sql = ""
    ref_params: list[Any] = []
    if refs:
        ref_sql = (
            f" AND COALESCE(NULLIF(TRIM(account_ref), ''), '') IN ({', '.join('?' for _ in refs)})"
        )
        ref_params = list(refs)

    sql = (
        "SELECT provider, model_id, ts_ms, cost_micro, cost_known, billing_basis, "
        "input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, "
        "cache_write_1h_tokens, openai_service_tier, openai_long_context "
        "FROM calls WHERE ts_ms >= ? AND ts_ms < ? "
        f"AND LOWER(TRIM(provider)) IN ({placeholders}) "
        f"{basis_sql}{ref_sql}"
    )
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute(sql, [lo_ms, t_ref_int, *slugs, *basis_params, *ref_params]).fetchall()
    finally:
        conn.close()

    info_cache: dict[tuple[str, str], Any] = {}
    events: list[tuple[int, int]] = []
    for row in rows:
        prov = str(row[0] or "").strip().lower()
        if prov in LOCAL_BILLING_PROVIDER_IDS:
            continue
        ts_ms = row[2]
        if isinstance(ts_ms, bool) or not isinstance(ts_ms, int):
            continue
        if ts_ms < lo_ms or ts_ms >= t_ref_int:
            continue
        basis = row[5]
        cost_micro = row[3]
        cost_known = row[4]
        micro: int | None = None
        if (
            basis == BASIS_BILLED
            and cost_known == 1
            and isinstance(cost_micro, int)
            and cost_micro >= 0
        ):
            micro = int(cost_micro)
        elif basis == BASIS_BILLED or (allow_zai and basis == BASIS_SUBSCRIPTION):
            model_id = str(row[1] or "")
            if model_id:
                micro = _token_priced_micro(prov, model_id, row, info_cache)
            if (
                micro is None
                and basis == BASIS_BILLED
                and isinstance(cost_micro, int)
                and cost_micro >= 0
                and cost_known == 1
            ):
                micro = int(cost_micro)
        if micro is None or micro < 0:
            continue
        events.append((int(ts_ms), int(micro)))

    total_micro = sum(m for _ts, m in events)
    if not events or total_micro <= 0:
        return None
    last_24h = sum(m for ts, m in events if t_ref_int - UTC_DAY_MS <= ts < t_ref_int)
    last_7d = sum(m for ts, m in events if t_ref_int - 7 * UTC_DAY_MS <= ts < t_ref_int)
    last_30d = sum(m for ts, m in events if t_ref_int - 30 * UTC_DAY_MS <= ts < t_ref_int)
    first_activity_ms = min(ts for ts, _m in events)
    hour_micro: dict[int, int] = {}
    for ts, m in events:
        h = (ts // HOUR_MS) * HOUR_MS
        hour_micro[h] = hour_micro.get(h, 0) + m
    segs: list[tuple[float, float, float]] = []
    cur = (first_activity_ms // HOUR_MS) * HOUR_MS
    while cur < t_ref_f:
        seg_end = min(float(cur + HOUR_MS), t_ref_f)
        if seg_end <= float(cur):
            break
        segs.append((float(cur), seg_end, hour_micro.get(cur, 0) / 1_000_000.0))
        cur += HOUR_MS
    est = estimate_spend_run_rate(segs, t_ref_f, birth_censor=False, min_span_h=RUN_RATE_MIN_SPAN_H)
    run_rate = (
        SpendRunRate(
            daily_usd=est["daily_usd"],
            monthly_usd=est["monthly_usd"],
            scope=scope,
            basis=BASIS_API_LEDGER,
            sample_days=est["sample_days"],
            as_of_ms=t_ref_int,
        )
        if est is not None
        else None
    )
    return MeteredLedgerSpend(
        last_24h_usd=last_24h / 1_000_000.0,
        last_7d_usd=last_7d / 1_000_000.0,
        last_30d_usd=last_30d / 1_000_000.0,
        segments=segs,
        first_activity_ms=first_activity_ms,
        total_usd=total_micro / 1_000_000.0,
        run_rate=run_rate,
    )


def _insert_call(
    conn: sqlite3.Connection,
    *,
    ts_ms: int,
    provider: str = "openai",
    model_id: str = "gpt-4o",
    cost_micro: int | None = 1_000_000,
    cost_known: int | None = 1,
    billing_basis: str = BASIS_BILLED,
    account_ref: str | None = None,
    input_tokens: int = 1000,
    output_tokens: int = 500,
) -> None:
    conn.execute(
        """
        INSERT INTO calls (
            ts_ms, session_id, provider, model_id, ok,
            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
            reasoning_tokens, context_tokens, cost_micro, cost_known,
            cache_write_1h_tokens, openai_long_context, openai_service_tier,
            billing_basis, account_ref
        ) VALUES (?, 's1', ?, ?, 1, ?, ?, 0, 0, 0, 0, ?, ?, 0, 0, NULL, ?, ?)
        """,
        (
            ts_ms,
            provider,
            model_id,
            input_tokens,
            output_tokens,
            0 if cost_micro is None else cost_micro,
            0 if cost_known is None else cost_known,
            billing_basis,
            account_ref,
        ),
    )


def _record_snapshot(
    store: AnalyticsStore,
    *,
    ts_ms: int,
    session_id: str = "s1",
    provider: str = "openai",
    model_id: str = "gpt-4o",
    cost_micro: int = 1_000_000,
    cost_known: bool = True,
    billing_basis: str = BASIS_BILLED,
    account_ref: str | None = None,
    input_tokens: int = 500,
    output_tokens: int = 200,
) -> None:
    store.record_batch(
        [
            CallSnapshot(
                ts_ms=ts_ms,
                session_id=session_id,
                provider=provider,
                model_id=model_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=0,
                cache_write_tokens=0,
                reasoning_tokens=0,
                context_tokens=input_tokens,
                ok=True,
                cost_micro=cost_micro,
                cost_known=cost_known,
                priced=True,
                billing_basis=billing_basis,
                account_ref=account_ref,
            )
        ]
    )


def _assert_bit_exact(
    actual: MeteredLedgerSpend | None, expected: MeteredLedgerSpend | None
) -> None:
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    assert actual.last_24h_usd == expected.last_24h_usd
    assert actual.last_7d_usd == expected.last_7d_usd
    assert actual.last_30d_usd == expected.last_30d_usd
    assert actual.total_usd == expected.total_usd
    assert actual.first_activity_ms == expected.first_activity_ms
    assert actual.segments == expected.segments
    assert actual.run_rate == expected.run_rate


@pytest.mark.parametrize("t_ref", [T_REF_ALIGNED, T_REF_MID_HOUR])
def test_rollup_and_cold_fallback_are_bit_exact_with_raw_scan(tmp_path: Path, t_ref: int) -> None:
    """Bit-exact parity across billed, $0 priced, unpriced token-fallback, Z.AI
    subscription PAYG, account_ref NULL/blank/non-null, local providers, and
    window boundary edges — for both cold fallback and swept hourly rollup."""
    db_path = tmp_path / "analytics.db"
    store = AnalyticsStore(db_path, retention_days=40)
    # Initialize schema cleanly via store, then populate mixed realistic rows.
    assert store.sweep_metered_spend_hourly() == 0

    conn = sqlite3.connect(str(db_path))
    try:
        # 1. Earliest qualifying row is a $0 priced billed row (must anchor first_activity_ms!).
        _insert_call(
            conn,
            ts_ms=t_ref - 32 * UTC_DAY_MS + 11_111,
            provider="openai",
            cost_micro=0,
            cost_known=1,
            account_ref="key:a",
        )
        # 2. Normal priced billed rows across interior hours + every window boundary.
        offsets_ms = [
            -35 * UTC_DAY_MS - 1,  # strictly outside lookback
            -35 * UTC_DAY_MS,  # exact 35d edge (inside)
            -30 * UTC_DAY_MS - 5_000,  # just outside 30d (same or prev hour)
            -30 * UTC_DAY_MS + 5_000,  # just inside 30d
            -20 * UTC_DAY_MS + 123_456,  # interior 30d
            -7 * UTC_DAY_MS - 3_000,  # just outside 7d
            -7 * UTC_DAY_MS + 3_000,  # just inside 7d
            -3 * UTC_DAY_MS + 400_000,  # interior 7d
            -UTC_DAY_MS - 2_000,  # just outside 24h
            -UTC_DAY_MS + 2_000,  # just inside 24h
            -5 * HOUR_MS + 90_000,  # interior 24h
            -30_000,  # inside hi_hr (or just before t_ref)
            0,  # exact t_ref (excluded: half-open [lo, t_ref))
        ]
        for i, delta in enumerate(offsets_ms):
            ref = ("key:a", "key:b", None, "")[i % 4]
            _insert_call(
                conn,
                ts_ms=t_ref + delta,
                provider="openai",
                cost_micro=(i + 1) * 250_000,
                cost_known=1,
                account_ref=ref,
            )
        # 3. Unpriced billed rows (cost_known=0) in interior hours:
        #    one priceable via gpt-4o token rates, one unknown model (must skip).
        _insert_call(
            conn,
            ts_ms=t_ref - 10 * UTC_DAY_MS + 15_000,
            provider="openai",
            model_id="gpt-4o",
            cost_micro=0,
            cost_known=0,
            account_ref="key:b",
            input_tokens=100_000,
            output_tokens=20_000,
        )
        _insert_call(
            conn,
            ts_ms=t_ref - 10 * UTC_DAY_MS + 5_000,
            provider="openai",
            model_id="nonexistent-unpriceable-model-xyz",
            cost_micro=0,
            cost_known=0,
            account_ref="key:b",
            input_tokens=50_000,
            output_tokens=10_000,
        )
        # Also a priced key:a call in the SAME hour as key:b's unpriced call.
        _insert_call(
            conn,
            ts_ms=t_ref - 10 * UTC_DAY_MS + 25_000,
            provider="openai",
            cost_micro=777_000,
            cost_known=1,
            account_ref="key:a",
        )
        # 4. Subscription rows on openai (must NEVER affect billed queries).
        _insert_call(
            conn,
            ts_ms=t_ref - 2 * UTC_DAY_MS + 1_000,
            provider="openai",
            model_id="gpt-4o",
            cost_micro=99_000_000,
            cost_known=1,
            billing_basis=BASIS_SUBSCRIPTION,
            account_ref="oauth:1",
        )
        # 5. Local provider row (must NEVER enter rollup or spend).
        _insert_call(
            conn,
            ts_ms=t_ref - 2 * HOUR_MS,
            provider="ollama",
            cost_micro=50_000_000,
            cost_known=1,
        )
        # 6. Z.AI mixed billed + subscription_api_equivalent rows (PAYG vs plan).
        _insert_call(
            conn,
            ts_ms=t_ref - 4 * UTC_DAY_MS + 10_000,
            provider="zai",
            model_id="glm-4.5",
            cost_micro=400_000,
            cost_known=1,
            billing_basis=BASIS_BILLED,
            account_ref="key:zai",
        )
        _insert_call(
            conn,
            ts_ms=t_ref - 4 * UTC_DAY_MS + 20_000,
            provider="zai",
            model_id="glm-4.5",
            cost_micro=88_888_888,  # plan catalogue; PAYG must use token pricing
            cost_known=1,
            billing_basis=BASIS_SUBSCRIPTION,
            account_ref="key:zai",
            input_tokens=200_000,
            output_tokens=50_000,
        )
        _insert_call(
            conn,
            ts_ms=t_ref - 2 * HOUR_MS + 5_000,
            provider="zai",
            model_id="glm-4.5",
            cost_micro=77_777_777,
            cost_known=1,
            billing_basis=BASIS_SUBSCRIPTION,
            account_ref="key:zai",
            input_tokens=100_000,
            output_tokens=25_000,
        )
        conn.commit()
    finally:
        conn.close()

    queries: list[tuple[list[str], bool, str | list[str] | None, str]] = [
        (["openai"], False, None, "account"),
        (["openai"], False, "key:a", "key"),
        (["openai"], False, "key:b", "key"),
        (["openai"], False, ["key:a", "key:b"], "account"),
        (["zai"], False, "key:zai", "key"),
        (["zai"], True, "key:zai", "key"),
        (["zai"], True, None, "account"),
        (["ollama"], False, None, "account"),
    ]

    # Phase A: Cold / unmigrated fallback (watermark_id == 0).
    for slugs, allow_zai, ref, scope in queries:
        expected = _reference_raw_read(
            db_path,
            slugs,
            t_ref,
            allow_plan_label_for_priced=allow_zai,
            account_ref=ref,
            scope=scope,
        )
        cold = read_metered_ledger_spend(
            slugs,
            t_ref,
            db_path=db_path,
            allow_plan_label_for_priced=allow_zai,
            account_ref=ref,
            scope=scope,
        )
        _assert_bit_exact(cold, expected)

    # Phase B: Multi-batch incremental sweep (small batch_rows to test looping).
    swept_1 = store.sweep_metered_spend_hourly(batch_rows=5, max_batches=2)
    assert swept_1 > 0
    # Mid-sweep parity (some rows in rollup, remaining in live tail id > watermark!).
    for slugs, allow_zai, ref, scope in queries:
        expected = _reference_raw_read(
            db_path,
            slugs,
            t_ref,
            allow_plan_label_for_priced=allow_zai,
            account_ref=ref,
            scope=scope,
        )
        partial = read_metered_ledger_spend(
            slugs,
            t_ref,
            db_path=db_path,
            allow_plan_label_for_priced=allow_zai,
            account_ref=ref,
            scope=scope,
        )
        _assert_bit_exact(partial, expected)

    # Finish sweeping remaining batches.
    swept_2 = store.sweep_metered_spend_hourly(batch_rows=5, max_batches=20)
    assert swept_2 > 0
    # Already caught up -> 0 rows swept.
    assert store.sweep_metered_spend_hourly(batch_rows=5, max_batches=20) == 0

    # Verify local provider never entered metered_spend_hourly.
    verify_conn = sqlite3.connect(str(db_path))
    try:
        local_rows = verify_conn.execute(
            "SELECT COUNT(*) FROM metered_spend_hourly WHERE provider = 'ollama'"
        ).fetchone()[0]
        assert local_rows == 0
    finally:
        verify_conn.close()

    # Phase C: Fully swept rollup parity.
    for slugs, allow_zai, ref, scope in queries:
        expected = _reference_raw_read(
            db_path,
            slugs,
            t_ref,
            allow_plan_label_for_priced=allow_zai,
            account_ref=ref,
            scope=scope,
        )
        fast = read_metered_ledger_spend(
            slugs,
            t_ref,
            db_path=db_path,
            allow_plan_label_for_priced=allow_zai,
            account_ref=ref,
            scope=scope,
        )
        _assert_bit_exact(fast, expected)

    # Phase D: Mixed-fleet live append (record_batch() + raw SQL insert must NOT
    # touch metered_spend_hourly, and reads must include the live tail bit-exactly).
    with contextlib.closing(sqlite3.connect(str(db_path))) as wm_conn:
        wm_before = wm_conn.execute(
            "SELECT value FROM metered_spend_meta WHERE key = 'watermark_id'"
        ).fetchone()[0]
    _record_snapshot(
        store,
        ts_ms=t_ref - 3 * HOUR_MS + 42_000,
        session_id="s-live",
        provider="openai",
        model_id="gpt-4o",
        cost_micro=1_234_567,
        cost_known=True,
        billing_basis=BASIS_BILLED,
        account_ref="key:a",
    )
    with contextlib.closing(sqlite3.connect(str(db_path))) as wm_conn:
        wm_after = wm_conn.execute(
            "SELECT value FROM metered_spend_meta WHERE key = 'watermark_id'"
        ).fetchone()[0]
    assert wm_after == wm_before  # record_batch() never mutates rollup/watermark!

    for slugs, allow_zai, ref, scope in queries:
        expected = _reference_raw_read(
            db_path,
            slugs,
            t_ref,
            allow_plan_label_for_priced=allow_zai,
            account_ref=ref,
            scope=scope,
        )
        with_tail = read_metered_ledger_spend(
            slugs,
            t_ref,
            db_path=db_path,
            allow_plan_label_for_priced=allow_zai,
            account_ref=ref,
            scope=scope,
        )
        _assert_bit_exact(with_tail, expected)

    store.close()


def test_mid_hour_prune_parity_never_overcounts(tmp_path: Path) -> None:
    """When ``prune()`` cuts inside an hour, ``pruned_through_hour_ms`` forces
    readers to fall back to ``calls`` for that partial hour — zero overcount."""
    db_path = tmp_path / "analytics.db"
    store = AnalyticsStore(db_path, retention_days=10)
    assert store.sweep_metered_spend_hourly() == 0

    t_ref = T_REF_ALIGNED
    # Cutoff will be t_ref - 10d + 30 min (strictly inside an hour!).
    prune_now = t_ref + 30 * 60_000
    cutoff_ms = prune_now - 10 * UTC_DAY_MS
    cut_hour = (cutoff_ms // HOUR_MS) * HOUR_MS
    assert cutoff_ms == cut_hour + 30 * 60_000

    conn = sqlite3.connect(str(db_path))
    try:
        # Hour strictly before cut_hour (will be completely deleted).
        _insert_call(
            conn, ts_ms=cut_hour - HOUR_MS + 5_000, cost_micro=9_000_000, account_ref="key:p"
        )
        # First half of cut_hour (BEFORE cutoff -> deleted by prune!).
        _insert_call(conn, ts_ms=cut_hour + 10 * 60_000, cost_micro=5_000_000, account_ref="key:p")
        # Second half of cut_hour (AFTER cutoff -> survives prune!).
        _insert_call(conn, ts_ms=cut_hour + 45 * 60_000, cost_micro=2_000_000, account_ref="key:p")
        # Interior hours strictly after cut_hour (served from rollup).
        _insert_call(
            conn, ts_ms=t_ref - 4 * UTC_DAY_MS + 1_000, cost_micro=3_000_000, account_ref="key:p"
        )
        _insert_call(
            conn, ts_ms=t_ref - 2 * HOUR_MS + 1_000, cost_micro=1_000_000, account_ref="key:p"
        )
        conn.commit()
    finally:
        conn.close()

    # Sweep BEFORE prune so metered_spend_hourly holds the full pre-prune 7_000_000 in cut_hour!
    assert store.sweep_metered_spend_hourly() == 5

    removed = store.prune(now_ms=prune_now)
    assert removed == 2

    check_conn = sqlite3.connect(str(db_path))
    try:
        pruned_meta = check_conn.execute(
            "SELECT value FROM metered_spend_meta WHERE key = 'pruned_through_hour_ms'"
        ).fetchone()
        assert pruned_meta is not None
        assert int(pruned_meta[0]) == cut_hour
        old_buckets = check_conn.execute(
            "SELECT COUNT(*) FROM metered_spend_hourly WHERE hour_ms < ?", (cut_hour,)
        ).fetchone()[0]
        assert old_buckets == 0
    finally:
        check_conn.close()

    expected = _reference_raw_read(db_path, ["openai"], t_ref, account_ref="key:p")
    actual = read_metered_ledger_spend(["openai"], t_ref, db_path=db_path, account_ref="key:p")
    _assert_bit_exact(actual, expected)
    assert actual is not None
    # Exactly 2.0 + 3.0 + 1.0 = $6.00 (never $11.00 from stale pre-prune cut_hour!).
    assert actual.total_usd == pytest.approx(6.0)
    assert actual.first_activity_ms == cut_hour + 45 * 60_000
    store.close()


def test_explain_query_plans_use_expected_indexes(tmp_path: Path) -> None:
    """Verify SQLite query plans for rollup, boundary slice, and live tail avoid
    full table / full-provider scans."""
    db_path = tmp_path / "analytics.db"
    store = AnalyticsStore(db_path)
    _record_snapshot(
        store,
        ts_ms=T_REF_ALIGNED - 2 * HOUR_MS,
        provider="deepseek",
        model_id="deepseek-chat",
        cost_micro=100_000,
    )
    assert store.sweep_metered_spend_hourly() == 1
    store.close()

    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rollup_plan = " | ".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT hour_ms, SUM(cost_micro), SUM(priced_calls), "
                "SUM(unpriced_calls), MIN(min_ts_ms) "
                "FROM metered_spend_hourly "
                "WHERE provider IN (?) AND hour_ms > ? AND hour_ms < ? "
                "AND billing_basis = ? GROUP BY hour_ms",
                ("deepseek", T_REF_ALIGNED - 30 * UTC_DAY_MS, T_REF_ALIGNED, BASIS_BILLED),
            ).fetchall()
        )
        assert "idx_metered_spend_hourly_prov_hour" in rollup_plan or "PRIMARY KEY" in rollup_plan
        assert "SCAN metered_spend_hourly" not in rollup_plan

        boundary_plan = " | ".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT provider, ts_ms FROM calls "
                "WHERE ts_ms >= ? AND ts_ms < ? AND +id <= ? "
                "AND LOWER(TRIM(provider)) IN (?) AND billing_basis = ? "
                "AND COALESCE(NULLIF(TRIM(account_ref), ''), '') IN (?)",
                (T_REF_ALIGNED - HOUR_MS, T_REF_ALIGNED, 1, "deepseek", BASIS_BILLED, "k1"),
            ).fetchall()
        )
        assert "idx_calls_ts" in boundary_plan
        assert "idx_calls_provider" not in boundary_plan

        tail_plan = " | ".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT provider, ts_ms FROM calls "
                "WHERE id > ? AND +ts_ms >= ? AND +ts_ms < ? "
                "AND LOWER(TRIM(provider)) IN (?) AND billing_basis = ? "
                "AND COALESCE(NULLIF(TRIM(account_ref), ''), '') IN (?)",
                (
                    1,
                    T_REF_ALIGNED - LEDGER_LOOKBACK_MS,
                    T_REF_ALIGNED,
                    "deepseek",
                    BASIS_BILLED,
                    "k1",
                ),
            ).fetchall()
        )
        assert "PRIMARY KEY" in tail_plan or "rowid>?" in tail_plan
        assert "idx_calls_provider" not in tail_plan
        assert "idx_calls_ts" not in tail_plan
    finally:
        conn.close()


def test_concurrent_sweep_and_prune_mid_read_never_double_counts_or_tears_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``BEGIN`` read transaction pins a single MVCC WAL snapshot across
    ``metered_spend_meta``, ``metered_spend_hourly``, and ``calls`` so
    concurrent ``sweep_metered_spend_hourly()`` never double-counts ``(W1, W2]``
    and concurrent ``prune()`` never tears the prune boundary mid-read."""
    _clear_ledger_spend_memo()

    # Case A: Concurrent sweep commits (W1=1, W2=2] right after meta is read.
    db_path = tmp_path / "concurrent_sweep.db"
    writer = AnalyticsStore(db_path, retention_days=40)
    t_ref = int(time.time() * 1000)
    _record_snapshot(
        writer,
        ts_ms=t_ref - 48 * HOUR_MS,
        provider="openai",
        cost_micro=1_000_000,
        account_ref="key:c",
    )
    assert writer.sweep_metered_spend_hourly() == 1
    # Unswept tail row (id=2) in an interior hour.
    _record_snapshot(
        writer,
        ts_ms=t_ref - 36 * HOUR_MS,
        provider="openai",
        cost_micro=5_000_000,
        account_ref="key:c",
    )

    real_read_rollup = api_key_spend._read_via_hourly_rollup
    swept_mid_read = False

    def sweep_mid_read_hook(*args: Any, **kwargs: Any) -> None:
        nonlocal swept_mid_read
        if not swept_mid_read:
            swept_mid_read = True
            assert kwargs["watermark_id"] == 1
            # Commit id=2 into metered_spend_hourly on a separate connection
            # while the reader holds its pinned WAL snapshot.
            assert writer.sweep_metered_spend_hourly() == 1
        return real_read_rollup(*args, **kwargs)

    monkeypatch.setattr(api_key_spend, "_read_via_hourly_rollup", sweep_mid_read_hook)
    # Without BEGIN snapshot pinning, id=2 ($5) would appear in BOTH the newly
    # swept rollup AND the id > 1 tail, returning $11.00 instead of $6.00!
    res = read_metered_ledger_spend(["openai"], t_ref, db_path=db_path, account_ref="key:c")
    assert swept_mid_read
    assert res is not None
    assert res.total_usd == pytest.approx(6.0)

    # Next live read after a new write must see updated DB/WAL stat (never stuck
    # on pre-sweep memo) and include the new $2.00 call cleanly -> $8.00.
    monkeypatch.setattr(api_key_spend, "_read_via_hourly_rollup", real_read_rollup)
    _record_snapshot(
        writer,
        ts_ms=t_ref - 2 * HOUR_MS,
        provider="openai",
        cost_micro=2_000_000,
        account_ref="key:c",
    )
    after_write = read_metered_ledger_spend(["openai"], t_ref, db_path=db_path, account_ref="key:c")
    assert after_write is not None
    assert after_write.total_usd == pytest.approx(8.0)
    writer.close()

    # Case B: Concurrent mid-hour prune runs right after meta is read.
    prune_db = tmp_path / "concurrent_prune.db"
    prune_writer = AnalyticsStore(prune_db, retention_days=10)
    prune_ref = T_REF_ALIGNED
    prune_now = prune_ref + 30 * 60_000
    cutoff_ms = prune_now - 10 * UTC_DAY_MS
    cut_hour = (cutoff_ms // HOUR_MS) * HOUR_MS

    _record_snapshot(
        prune_writer,
        ts_ms=cut_hour + 10 * 60_000,  # deleted by prune
        provider="openai",
        cost_micro=5_000_000,
        account_ref="key:cp",
    )
    _record_snapshot(
        prune_writer,
        ts_ms=cut_hour + 45 * 60_000,  # survives prune
        provider="openai",
        cost_micro=2_000_000,
        account_ref="key:cp",
    )
    _record_snapshot(
        prune_writer,
        ts_ms=prune_ref - 4 * UTC_DAY_MS + 1_000,
        provider="openai",
        cost_micro=3_000_000,
        account_ref="key:cp",
    )
    assert prune_writer.sweep_metered_spend_hourly() == 3

    pruned_mid_read = False

    def prune_mid_read_hook(*args: Any, **kwargs: Any) -> None:
        nonlocal pruned_mid_read
        if not pruned_mid_read:
            pruned_mid_read = True
            assert kwargs["pruned_through_hour_ms"] == -1
            assert prune_writer.prune(now_ms=prune_now) == 1
        return real_read_rollup(*args, **kwargs)

    monkeypatch.setattr(api_key_spend, "_read_via_hourly_rollup", prune_mid_read_hook)
    in_flight = read_metered_ledger_spend(
        ["openai"], prune_ref, db_path=prune_db, account_ref="key:cp"
    )
    assert pruned_mid_read
    assert in_flight is not None
    # Pinned pre-prune snapshot is self-consistent ($5 + $2 + $3 = $10).
    assert in_flight.total_usd == pytest.approx(10.0)
    assert in_flight.first_activity_ms == cut_hour + 10 * 60_000

    # Immediate follow-up read observes the post-prune snapshot ($2 + $3 = $5).
    monkeypatch.setattr(api_key_spend, "_read_via_hourly_rollup", real_read_rollup)
    post_prune = read_metered_ledger_spend(
        ["openai"], prune_ref, db_path=prune_db, account_ref="key:cp"
    )
    assert post_prune is not None
    assert post_prune.total_usd == pytest.approx(5.0)
    assert post_prune.first_activity_ms == cut_hour + 45 * 60_000
    prune_writer.close()


def test_mixed_case_and_padded_provider_and_account_ref_parity(tmp_path: Path) -> None:
    """Mixed-case/padded ``provider`` (``" OpenAI "``) and ``account_ref``
    (``" k1 "``) produce bit-exact parity across unswept cold reads, swept
    rollup reads, 24h/7d/30d boundary slices, unpriced-hour ``narrow_sql``
    fallbacks, and ``id > watermark_id`` live-tail reads."""
    db_path = tmp_path / "norm_parity.db"
    store = AnalyticsStore(db_path, retention_days=40)
    assert store.sweep_metered_spend_hourly() == 0

    t_ref = T_REF_MID_HOUR
    interior_ts = t_ref - 3 * UTC_DAY_MS + 10_000
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        # Interior hour ($2.00)
        _insert_call(
            conn,
            ts_ms=interior_ts,
            provider=" OpenAI ",
            cost_micro=2_000_000,
            cost_known=1,
            account_ref=" k1 ",
        )
        # 24h boundary hour ($3.00 inside 24h window)
        _insert_call(
            conn,
            ts_ms=t_ref - UTC_DAY_MS + 5_000,
            provider="OpenAI",
            cost_micro=3_000_000,
            cost_known=1,
            account_ref=" k1 ",
        )
        # 7d boundary hour ($4.00 inside 7d window)
        _insert_call(
            conn,
            ts_ms=t_ref - 7 * UTC_DAY_MS + 5_000,
            provider="OPENAI",
            cost_micro=4_000_000,
            cost_known=1,
            account_ref="k1 ",
        )
        # 30d boundary hour ($5.00 inside 30d window)
        _insert_call(
            conn,
            ts_ms=t_ref - 30 * UTC_DAY_MS + 5_000,
            provider=" openai",
            cost_micro=5_000_000,
            cost_known=1,
            account_ref=" k1",
        )
        # Other/blank/NULL account_refs that MUST NOT match account_ref="k1"
        _insert_call(
            conn,
            ts_ms=t_ref - 2 * UTC_DAY_MS,
            provider="OpenAI",
            cost_micro=9_000_000,
            cost_known=1,
            account_ref=" k2 ",
        )
        _insert_call(
            conn,
            ts_ms=t_ref - 2 * UTC_DAY_MS + 1_000,
            provider="OpenAI",
            cost_micro=7_000_000,
            cost_known=1,
            account_ref="   ",
        )
        _insert_call(
            conn,
            ts_ms=t_ref - 2 * UTC_DAY_MS + 2_000,
            provider="OpenAI",
            cost_micro=6_000_000,
            cost_known=1,
            account_ref=None,
        )
        conn.commit()

    def _assert_all_filters_match() -> None:
        for ref_arg in ("k1", " k1 ", [" k1 "], None):
            expected = _reference_raw_read(db_path, ["openai"], t_ref, account_ref=ref_arg)
            actual = read_metered_ledger_spend(
                ["openai"], t_ref, db_path=db_path, account_ref=ref_arg
            )
            _assert_bit_exact(actual, expected)

    # Stage 1: Unswept cold SQL-aggregate path.
    _assert_all_filters_match()
    s1 = read_metered_ledger_spend(["openai"], t_ref, db_path=db_path, account_ref="k1")
    assert s1 is not None
    assert s1.total_usd == pytest.approx(14.0)
    assert s1.last_24h_usd == pytest.approx(3.0)
    assert s1.last_7d_usd == pytest.approx(9.0)
    assert s1.last_30d_usd == pytest.approx(14.0)

    # Stage 2: Swept hourly rollup path (interior from rollup + 24h/7d/30d from narrow_sql).
    assert store.sweep_metered_spend_hourly() == 7
    _assert_all_filters_match()
    s2 = read_metered_ledger_spend(["openai"], t_ref, db_path=db_path, account_ref="k1")
    _assert_bit_exact(s2, s1)

    # Stage 3: Add 1 unpriced call into the $2.00 interior hour and sweep so
    # that hour triggers ``narrow_sql`` fallback — must NOT drop the $2.00 call!
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        _insert_call(
            conn,
            ts_ms=interior_ts + 20_000,
            provider=" OpenAI ",
            model_id="gpt-4o",
            cost_micro=0,
            cost_known=0,
            account_ref=" k1 ",
            input_tokens=100_000,
            output_tokens=20_000,
        )
        conn.commit()
    assert store.sweep_metered_spend_hourly() == 1
    _assert_all_filters_match()
    s3 = read_metered_ledger_spend(["openai"], t_ref, db_path=db_path, account_ref="k1")
    assert s3 is not None and s3.total_usd > 14.0

    # Stage 4: Add 1 unswept live-tail row (id > watermark_id) with mixed-case
    # provider & padded account_ref — must appear identically via ``tail_sql``.
    with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
        _insert_call(
            conn,
            ts_ms=t_ref - 4 * HOUR_MS,
            provider=" OPENAI ",
            cost_micro=1_500_000,
            cost_known=1,
            account_ref=" k1 ",
        )
        conn.commit()
    _assert_all_filters_match()
    s4 = read_metered_ledger_spend(["openai"], t_ref, db_path=db_path, account_ref="k1")
    assert s4 is not None
    assert s4.total_usd == pytest.approx(s3.total_usd + 1.5)
    assert s4.last_24h_usd == pytest.approx(s3.last_24h_usd + 1.5)
    store.close()


def test_read_metered_ledger_spend_is_strictly_readonly_and_live_memo_invalidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reader never creates/mutates analytics.db; live wall-clock reads hit the
    short-TTL memo and invalidate immediately on DB writes."""
    _clear_ledger_spend_memo()
    missing = tmp_path / "does_not_exist.db"
    assert read_metered_ledger_spend(["openai"], time.time() * 1000, db_path=missing) is None
    assert not missing.exists()

    db_path = tmp_path / "analytics.db"
    store = AnalyticsStore(db_path)
    now_ms = int(time.time() * 1000)
    _record_snapshot(
        store,
        ts_ms=now_ms - 2 * HOUR_MS,
        provider="openai",
        model_id="gpt-4o",
        cost_micro=2_000_000,
    )
    assert store.sweep_metered_spend_hourly() == 1

    # First live read populates memo; second call with same DB stat hits memo
    # without opening SQLite again.
    first = read_metered_ledger_spend(["openai"], now_ms, db_path=db_path)
    assert first is not None and first.total_usd == pytest.approx(2.0)

    connect_calls = 0
    real_connect = sqlite3.connect

    def counting_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        nonlocal connect_calls
        connect_calls += 1
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(api_key_spend.sqlite3, "connect", counting_connect)
    second = read_metered_ledger_spend(["openai"], now_ms, db_path=db_path)
    assert second is not None and second.total_usd == pytest.approx(2.0)
    assert connect_calls == 0

    # Mutating DB changes stat signature (main DB or -wal) -> memo misses and
    # reflects the new call immediately.
    _record_snapshot(
        store,
        ts_ms=now_ms - HOUR_MS,
        provider="openai",
        model_id="gpt-4o",
        cost_micro=3_000_000,
    )
    third = read_metered_ledger_spend(["openai"], now_ms, db_path=db_path)
    assert third is not None and third.total_usd == pytest.approx(5.0)
    assert connect_calls == 1

    # Read-only DB file still reads cleanly without writes.
    store.close()
    os.chmod(db_path, 0o444)
    try:
        _clear_ledger_spend_memo()
        ro_res = read_metered_ledger_spend(["openai"], now_ms, db_path=db_path)
        assert ro_res is not None and ro_res.total_usd == pytest.approx(5.0)
    finally:
        os.chmod(db_path, 0o600)


def test_recorder_sweep_invokes_metered_spend_hourly_rollup(tmp_path: Path) -> None:
    """``AnalyticsRecorder._sweep()`` runs ``sweep_metered_spend_hourly`` under
    the elected maintenance pass."""
    db_path = tmp_path / "analytics.db"
    store = AnalyticsStore(db_path)
    _record_snapshot(
        store,
        ts_ms=int(time.time() * 1000) - HOUR_MS,
        provider="deepseek",
        model_id="deepseek-chat",
        cost_micro=500_000,
    )
    recorder = AnalyticsRecorder(store=store)
    try:
        assert recorder._sweep() is True
    finally:
        recorder.close()

    conn = sqlite3.connect(str(db_path))
    try:
        wm = conn.execute(
            "SELECT value FROM metered_spend_meta WHERE key = 'watermark_id'"
        ).fetchone()
        assert wm is not None and int(wm[0]) == 1
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_controller_parallel_account_fetch_preserves_order_and_single_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_fetch_provider`` fetches multiple OAuth accounts concurrently under
    semaphore, preserves exact ``expected`` order, and attempts console creds
    at most once across missing-bearer identities."""
    store = AuthStore(tmp_path / "auth.db")
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    try:
        emails = [f"u{i}@example.com" for i in range(4)]
        for i, email in enumerate(emails):
            store.upsert_credential(
                "anthropic",
                {
                    "access": f"tok-{i}",
                    "refresh": f"ref-{i}",
                    "expires": 10**15,
                    "email": email,
                    "account_id": f"acct-{i}",
                },
            )
        controller = ProviderController(store, login_callbacks=None, usage_cache=cache)

        active = 0
        peak = 0
        all_started = asyncio.Event()
        started = 0

        async def fake_fetch_one(
            _client: Any,
            provider: str,
            *,
            access: OAuthAccess | None,
            extra_creds: dict[str, Any] | None = None,
        ) -> UsageReport:
            nonlocal active, peak, started
            active += 1
            peak = max(peak, active)
            started += 1
            if started >= 4:
                all_started.set()
            await asyncio.wait_for(all_started.wait(), timeout=2.0)
            # Complete in reverse order to prove output still follows ``expected``.
            idx = emails.index(str(access.email)) if access and access.email else 0
            await asyncio.sleep((3 - idx) * 0.01)
            active -= 1
            return UsageReport(
                provider=provider,
                fetched_at=int(time.time() * 1000),
                identity=access.email if access else None,
                limits=[
                    UsageLimit(
                        id=f"{provider}:7d",
                        label="7 day",
                        amount=UsageAmount(used=float(idx * 10), limit=100.0, unit="percent"),
                    )
                ],
            )

        monkeypatch.setattr(controller, "_fetch_one", fake_fetch_one)
        import httpx

        async with httpx.AsyncClient() as client:
            reports = await controller._fetch_provider(client, "anthropic", force_refresh=True)

        assert peak == 4
        assert [r.identity for r in reports] == emails

        # Now verify single console attempt when multiple identities have no bearer.
        console_calls = 0

        async def no_accesses(_provider: str) -> list[OAuthAccess]:
            return []

        async def fake_console(_provider: str) -> tuple[dict[str, Any] | None, str | None]:
            nonlocal console_calls
            console_calls += 1
            return None, "unlock secret store"

        monkeypatch.setattr(store, "list_oauth_accesses", no_accesses)
        monkeypatch.setattr(controller, "_qwencloud_console_creds", fake_console)
        async with httpx.AsyncClient() as client:
            degraded = await controller._fetch_provider(client, "anthropic", force_refresh=True)
        assert console_calls == 1
        assert len(degraded) >= 1
    finally:
        cache.close()
        store.close()


@pytest.mark.asyncio
async def test_controller_fetch_usage_single_flight_and_force_refresh_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent identical ``fetch_usage`` calls coalesce; ``force_refresh=True``
    never coalesces onto ``force_refresh=False``; leader cancel lets joiner retry."""
    store = AuthStore(tmp_path / "auth.db")
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    try:
        c1 = ProviderController(store, login_callbacks=None, usage_cache=cache)
        c2 = ProviderController(store, login_callbacks=None, usage_cache=cache)

        gate = asyncio.Event()
        calls: list[tuple[tuple[str, ...], bool]] = []

        async def fake_run(
            self: ProviderController, targets: list[str], *, force_refresh: bool
        ) -> list[UsageReport]:
            calls.append((tuple(targets), force_refresh))
            if not force_refresh:
                await gate.wait()
            return [
                UsageReport(
                    provider=targets[0],
                    fetched_at=int(time.time() * 1000),
                    identity="forced" if force_refresh else "cached",
                )
            ]

        monkeypatch.setattr(ProviderController, "_run_fetch_usage", fake_run)

        t1 = asyncio.create_task(c1.fetch_usage(["openai"], force_refresh=False))
        await asyncio.sleep(0)
        t2 = asyncio.create_task(c2.fetch_usage(["openai"], force_refresh=False))
        # force_refresh=True must NOT wait on or coalesce onto force_refresh=False!
        forced = await asyncio.wait_for(c2.fetch_usage(["openai"], force_refresh=True), timeout=1.0)
        assert [r.identity for r in forced] == ["forced"]

        gate.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert [r.identity for r in r1] == ["cached"]
        assert [r.identity for r in r2] == ["cached"]
        # Exactly 1 non-forced run + 1 forced run (not 2 non-forced runs!).
        assert calls == [(("openai",), False), (("openai",), True)]

        # Leader cancellation: joiner recovers cleanly by starting a fresh flight.
        calls.clear()
        first_started = asyncio.Event()
        block_first = asyncio.Event()

        async def cancel_aware_run(
            self: ProviderController, targets: list[str], *, force_refresh: bool
        ) -> list[UsageReport]:
            calls.append((tuple(targets), force_refresh))
            if len(calls) == 1:
                first_started.set()
                await block_first.wait()
            return [UsageReport(provider=targets[0], fetched_at=1, identity="recovered")]

        monkeypatch.setattr(ProviderController, "_run_fetch_usage", cancel_aware_run)
        leader = asyncio.create_task(c1.fetch_usage(["anthropic"], force_refresh=False))
        await first_started.wait()
        joiner = asyncio.create_task(c2.fetch_usage(["anthropic"], force_refresh=False))
        await asyncio.sleep(0)
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        recovered = await asyncio.wait_for(joiner, timeout=2.0)
        assert [r.identity for r in recovered] == ["recovered"]
        assert len(calls) == 2
    finally:
        cache.close()
        store.close()


@pytest.mark.asyncio
async def test_desktop_usage_route_offloads_and_triggers_background_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /v1/desktop/usage`` runs sync controller work off the event loop
    and schedules a non-blocking background ``metered_spend_hourly`` sweep when
    ``live=True`` and ``analytics.db`` lags."""
    token = "usage-heavy-load-test-token"
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", token)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))

    # Create an analytics.db with an unswept call so the live route triggers
    # background rollup warmup.
    analytics_db = tmp_path / "analytics.db"
    a_store = AnalyticsStore(analytics_db)
    _record_snapshot(
        a_store,
        ts_ms=int(time.time() * 1000) - HOUR_MS,
        provider="openai",
        model_id="gpt-4o",
        cost_micro=1_000_000,
    )
    a_store.close()

    loop_thread_id = threading.get_ident()
    observed_threads: dict[str, int] = {}

    @dataclass
    class _SpyController:
        _persisted_usage_only: bool = False
        closed: int = 0

        def provider(self, provider_id: str) -> object | None:
            return object() if provider_id == "openai" else None

        def cached_usage_reports(self, provider: str | None = None) -> list[UsageReport]:
            observed_threads["cached"] = threading.get_ident()
            return [UsageReport(provider="openai", fetched_at=int(time.time() * 1000))]

        def usage_reportable_providers(self) -> list[str]:
            observed_threads["reportable"] = threading.get_ident()
            return ["openai"]

        def _dedupe_targets(self, targets: list[str]) -> list[str]:
            return list(targets)

        async def fetch_usage(
            self, providers: list[str] | None = None, *, force_refresh: bool = False
        ) -> list[UsageReport]:
            return [UsageReport(provider="openai", fetched_at=int(time.time() * 1000))]

        def close(self) -> None:
            self.closed += 1

    monkeypatch.setattr(DesktopAuth, "controller", lambda self: _SpyController())

    executors = ServerExecutors(interactive_workers=2, background_workers=2)
    app = FastAPI()
    app.state.executors = executors
    app.state.config_manager = ConfigManager(tmp_path)
    app.include_router(auth.router)
    app.include_router(desktop_catalogues.router)

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://localhost",
            headers={"Authorization": f"Bearer {token}"},
        ) as client:
            resp_cached = await client.get("/v1/desktop/usage")
            assert resp_cached.status_code == 200, resp_cached.text
            assert observed_threads["cached"] != loop_thread_id

            resp_live = await client.get("/v1/desktop/usage", params={"live": "true"})
            assert resp_live.status_code == 200, resp_live.text
            assert observed_threads["reportable"] != loop_thread_id

        # Wait briefly for the non-blocking background sweep to advance watermark_id.
        deadline = time.monotonic() + 5.0
        watermark = 0
        while time.monotonic() < deadline:
            conn = sqlite3.connect(str(analytics_db))
            try:
                row = conn.execute(
                    "SELECT value FROM metered_spend_meta WHERE key = 'watermark_id'"
                ).fetchone()
                if row is not None and int(row[0]) >= 1:
                    watermark = int(row[0])
                    break
            finally:
                conn.close()
            await asyncio.sleep(0.05)
        assert watermark == 1
    finally:
        if getattr(app.state, "desktop_auth", None):
            await app.state.desktop_auth.close()
        executors.shutdown(wait=True, cancel_futures=False)
