"""Wave 1 remediation regressions for spend run-rate gaps, stale dips, and windows.

Covers:
- MAJOR-1 unobserved machine-off gaps vs observed idle, sample_days and staleness.
- MAJOR-2 stale vendor `/key` dips never wiping history; corroborated resets only.
- MAJOR-3 Radient 30d headline truthfulness (window, detail, strict summary window).
- MINOR-2 scoped/indexed pruning, DDL once per DB path, bounded thinning cadence.
- MINOR-3 non-future Radient t_ref fallback and no double proration on partial hours.
- MINOR-4 sparse Radient buckets decaying identically to dense zero-filled buckets.
- NIT-1 no `$0.00/day` flash for a brand-new key with zero lifetime spend.
"""

from __future__ import annotations

import math
import os
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pytest

from local_operator.providers import spend_run_rate as srr
from local_operator.providers import usage as usage_mod
from local_operator.providers.spend_run_rate import (
    HOUR_MS,
    STALE_H,
    UTC_DAY_MS,
    balance_drawdown_run_rate,
    consecutive_anchor_segments,
    estimate_spend_run_rate,
    openrouter_run_rate,
    radient_series_run_rate,
    radient_spend_summary,
    series_key_hash,
)
from local_operator.providers.usage import (
    _or_usd,
    _radient_series_t_ref_ms,
    _radient_spend_row_and_rate,
    usage_health,
)

T_R = int(datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path))


def _seed_or_anchors(
    db: Path, key: str, points: Sequence[tuple[float, float]], kind: str = "poll"
) -> None:
    conn = srr._open_history_db(db, 5.0)
    try:
        skey = series_key_hash("openrouter", key)
        conn.executemany(
            "INSERT OR IGNORE INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
            " VALUES (?, ?, ?, ?)",
            [(skey, int(t), float(c), kind) for t, c in points],
        )
        conn.commit()
    finally:
        conn.close()


def _seed_balances(db: Path, provider: str, secret: str, rows: list[tuple[float, float]]) -> None:
    conn = srr._open_history_db(db, 5.0)
    try:
        skey = series_key_hash(provider, "balance_usd", secret)
        conn.executemany(
            "INSERT OR REPLACE INTO balances (series_key, t_ms, bal_usd) VALUES (?, ?, ?)",
            [(skey, int(t), float(b)) for t, b in rows],
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# MAJOR-1: machine-off blackouts vs observed idle, sample_days, staleness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("source", ["openrouter", "balance"])
@pytest.mark.parametrize("gap_days", [2, 5])
def test_machine_off_gaps_reopen_near_prebreak_and_recover(
    tmp_path, source: str, gap_days: int
) -> None:
    db = tmp_path / f"{source}-{gap_days}d.db"
    t_gap = T_R
    # 11 days of steady $5/h sampled every 30 min before shutdown.
    pre_offsets = [t_gap - (264 - 0.5 * k) * HOUR_MS for k in range(528)]
    if source == "openrouter":
        _seed_or_anchors(
            db,
            f"moff-{source}-{gap_days}",
            [(t, 500.0 + 5.0 * (t - pre_offsets[0]) / HOUR_MS) for t in pre_offsets],
        )
        cum_gap = 500.0 + 5.0 * (pre_offsets[-1] - pre_offsets[0]) / HOUR_MS
    else:
        _seed_balances(
            db,
            "deepseek",
            f"moff-bal-{gap_days}",
            [(t, 5000.0 - 5.0 * (t - pre_offsets[0]) / HOUR_MS) for t in pre_offsets],
        )
        cum_gap = 5000.0 - 5.0 * (pre_offsets[-1] - pre_offsets[0]) / HOUR_MS

    t_reopen = t_gap + gap_days * UTC_DAY_MS
    daily_at: dict[str, float | None] = {}

    # Reopen poll #1 plus 48h of resumed $5/h work polled every 15 min.
    for m in range(0, 48 * 60 + 1, 15):
        tt = t_reopen + m * 60_000
        delta_spend = (m / 60.0) * 5.0
        if source == "openrouter":
            rr = openrouter_run_rate(
                f"moff-{source}-{gap_days}", tt, cum_gap + delta_spend, None, None, None, db_path=db
            )
        else:
            rr = balance_drawdown_run_rate(
                "deepseek", f"moff-bal-{gap_days}", tt, cum_gap - delta_spend, db_path=db
            )
        if rr is not None:
            assert math.isfinite(rr.daily_usd) and rr.daily_usd >= 0.0
        if m in (0, 24 * 60, 48 * 60):
            daily_at[f"+{m // 60}h"] = None if rr is None else rr.daily_usd

    assert daily_at["+0h"] is not None, "reopen poll #1 must be finite, not an outage"
    assert abs(daily_at["+0h"] - 120.0) / 120.0 <= 0.20, daily_at
    assert daily_at["+24h"] is not None and abs(daily_at["+24h"] - 120.0) / 120.0 <= 0.05, daily_at
    assert daily_at["+48h"] is not None and abs(daily_at["+48h"] - 120.0) / 120.0 <= 0.03, daily_at


@pytest.mark.parametrize("source", ["openrouter", "balance"])
def test_machine_off_gap_with_cross_gap_spend_does_not_spike(tmp_path, source: str) -> None:
    db = tmp_path / f"spendgap-{source}.db"
    t_gap = T_R
    n = 528
    ts_list = [t_gap - (264 - 0.5 * k) * HOUR_MS for k in range(n)]
    if source == "openrouter":
        _seed_or_anchors(
            db, f"sg-{source}", [(t, 1000.0 + 5.0 * (t - ts_list[0]) / HOUR_MS) for t in ts_list]
        )
        base_c = 1000.0 + 5.0 * (ts_list[-1] - ts_list[0]) / HOUR_MS
    else:
        _seed_balances(
            db,
            "deepseek",
            f"sg-bal-{source}",
            [(t, 8000.0 - 5.0 * (t - ts_list[0]) / HOUR_MS) for t in ts_list],
        )
        base_c = 8000.0 - 5.0 * (ts_list[-1] - ts_list[0]) / HOUR_MS

    # Other device spent $20/day during the 5-day machine-off ($100 over 120h).
    gap_spend = 100.0
    t_reopen = t_gap + 5 * UTC_DAY_MS
    vals = []
    for h in (0, 6, 24, 48):
        dt = h * 5.0
        if source == "openrouter":
            rr = openrouter_run_rate(
                f"sg-{source}",
                t_reopen + h * HOUR_MS,
                base_c + gap_spend + dt,
                None,
                None,
                None,
                db_path=db,
            )
        else:
            rr = balance_drawdown_run_rate(
                "deepseek",
                f"sg-bal-{source}",
                t_reopen + h * HOUR_MS,
                base_c - gap_spend - dt,
                db_path=db,
            )
        assert rr is not None and math.isfinite(rr.daily_usd) and rr.daily_usd >= 0.0
        assert rr.daily_usd <= 144.0  # never a rebound spike above pre-break band
        vals.append(rr.daily_usd)


def test_advancing_t_ref_zero_new_observations_sample_days_and_staleness(tmp_path) -> None:
    # Pure estimator with explicit observed windows and last_obs_ms.
    t_gap = T_R
    segs = [(t_gap - (240 - h) * HOUR_MS, t_gap - (239 - h) * HOUR_MS, 5.0) for h in range(240)]
    obs_w = [(a, b) for a, b, _ in segs]

    prev_sd = None
    for h in (0, 1, 6, 12):
        est = estimate_spend_run_rate(
            segs,
            t_gap + h * HOUR_MS,
            birth_censor=False,
            min_span_h=24.0,
            obs_windows=obs_w,
            last_obs_ms=t_gap,
            stale_after_h=STALE_H,
        )
        assert est is not None, f"must not be stale at +{h}h"
        if prev_sd is not None:
            assert est["sample_days"] <= prev_sd + 1e-9, "sample_days must not inflate"
        prev_sd = est["sample_days"]

    for h in (STALE_H + 0.5, 24, 48, 120, 168):
        est = estimate_spend_run_rate(
            segs,
            t_gap + h * HOUR_MS,
            birth_censor=False,
            min_span_h=24.0,
            obs_windows=obs_w,
            last_obs_ms=t_gap,
            stale_after_h=STALE_H,
        )
        assert est is None, f"pure silence at +{h}h must return None, never pin $120 forever"

    # Read-only evaluation of stored SQLite anchors as t_ref advances without new polls.
    db = tmp_path / "adv.db"
    pts = [(t_gap - (264 - h) * HOUR_MS, 500.0 + h * 5.0) for h in range(265)]
    _seed_or_anchors(db, "adv-key", pts)
    conn = srr._open_history_db(db, 5.0)
    try:
        rows = {
            int(r[0]): (float(r[1]), str(r[2]))
            for r in conn.execute(
                "SELECT anchor_t_ms, cum_usd, kind FROM anchors WHERE series_key = ?",
                (series_key_hash("openrouter", "adv-key"),),
            ).fetchall()
        }
    finally:
        conn.close()
    sds = []
    for h in (0, 4, 8, 12):
        rr = srr._openrouter_estimate_from_rows(rows, t_gap + h * HOUR_MS, last_obs_ms=t_gap)
        assert rr is not None
        sds.append(rr.sample_days)
    # Never increases while t_ref advances with zero new observations (may shrink
    # slightly only as oldest hours slide out of the 11-day lookback window).
    assert all(s_next <= s_prev + 1e-9 for s_prev, s_next in zip(sds, sds[1:])), sds
    for h in (13, 24, 72, 168):
        assert (
            srr._openrouter_estimate_from_rows(rows, t_gap + h * HOUR_MS, last_obs_ms=t_gap) is None
        )


def test_observed_idle_5min_polls_decay_smoothly_toward_zero(tmp_path) -> None:
    db = tmp_path / "idle.db"
    t_gap = T_R
    pts = [(t_gap - (264 - h) * HOUR_MS, 500.0 + h * 5.0) for h in range(265)]
    _seed_or_anchors(db, "idle-key", pts)
    cum_idle = 500.0 + 264 * 5.0

    hourly = {}
    for m in range(5, 48 * 60 + 1, 5):
        rr = openrouter_run_rate(
            "idle-key", t_gap + m * 60_000, cum_idle, None, None, None, db_path=db
        )
        assert rr is not None and rr.daily_usd >= 0.0
        if m % 60 == 0 and (m // 60) in (1, 6, 12, 24, 48):
            hourly[m // 60] = rr.daily_usd

    assert 105.0 < hourly[1] < 110.0  # first idle hour is limited to half pace
    assert hourly[48] < hourly[24] < hourly[12] < hourly[6] < hourly[1]
    assert 10.0 < hourly[48] < 13.0  # only the 30% multi-day baseline remains

    # Full 10-day taper with contiguous 5-min observed $0 segments converges to exact $0.
    idle_segs = [
        (t_gap + k * 5 * 60_000, t_gap + (k + 1) * 5 * 60_000, 0.0) for k in range(240 * 12)
    ]
    pre_segs = [(a, b, 5.0 * (b - a) / HOUR_MS) for a, b in pts]
    all_segs = pre_segs + idle_segs
    est_240 = estimate_spend_run_rate(all_segs, t_gap + 240 * HOUR_MS, birth_censor=False)
    assert est_240 is not None and est_240["daily_usd"] == 0.0

    # Balance drawdown with regular 5-min polls and zero balance change also decays.
    bdb = tmp_path / "bal_idle.db"
    _seed_balances(
        bdb, "deepseek", "bal-idle", [(t, 5000.0 - (t - pts[0][0]) / HOUR_MS * 5.0) for t, _ in pts]
    )
    bal_end = 5000.0 - (pts[-1][0] - pts[0][0]) / HOUR_MS * 5.0
    vals = []
    for h in range(0, 25, 2):
        rr = balance_drawdown_run_rate(
            "deepseek", "bal-idle", t_gap + h * HOUR_MS, bal_end, db_path=bdb
        )
        if h == 0:
            continue
        assert rr is not None and rr.daily_usd >= 0.0
        vals.append(rr.daily_usd)
    assert vals[-1] < vals[0] < 120.0


# ---------------------------------------------------------------------------
# MAJOR-2: stale vendor dips vs corroborated counter resets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,cadence_min,dip_offset_min,dip_drop_usd,extra_lag_polls",
    [
        ("A_30m_single_25usd_dip", 30, 30, 25.0, 0),
        ("B_5m_single_5usd_dip", 5, 15, 5.0, 0),
        ("B2_5m_burst_lag_reads", 5, 15, 5.0, 6),
    ],
)
def test_stale_vendor_dips_never_none_and_within_5pct(
    tmp_path,
    label: str,
    cadence_min: int,
    dip_offset_min: int,
    dip_drop_usd: float,
    extra_lag_polls: int,
) -> None:
    db = tmp_path / f"{label}.db"

    def cum_true(t):
        return 5000.0 + (t - T_R) / HOUR_MS * 5.0  # $5/h -> $120/day

    step_ms = cadence_min * 60_000
    n_back = int(11 * 24 * 60 / cadence_min)
    seed_pts = [(T_R - (k + 1) * step_ms, cum_true(T_R - (k + 1) * step_ms)) for k in range(n_back)]
    _seed_or_anchors(db, f"stale-{label}", seed_pts)

    values = []
    none_count = 0
    for tt in range(T_R, T_R + 50 * HOUR_MS, step_ms):
        if tt == T_R + dip_offset_min * 60_000:
            u = cum_true(tt - dip_drop_usd / 5.0 * HOUR_MS)
        elif (
            extra_lag_polls
            and T_R + dip_offset_min * 60_000
            < tt
            <= T_R + (dip_offset_min + extra_lag_polls * cadence_min) * 60_000
        ):
            # Consecutive vendor lag: counter advances at $5/h but stays $5 behind true.
            u = cum_true(tt) - dip_drop_usd
        else:
            u = cum_true(tt)
        rr = openrouter_run_rate(f"stale-{label}", tt, u, None, None, None, db_path=db)
        if rr is None:
            none_count += 1
        else:
            values.append(rr.daily_usd)

    assert none_count == 0, f"{label}: {none_count} None estimates during/after dip"
    assert values and min(values) >= 114.0 and max(values) <= 126.0, (
        label,
        min(values) if values else None,
        max(values) if values else None,
    )


def test_read_path_filters_persisted_dip_and_bridges_exact_net_delta(tmp_path) -> None:
    t0 = T_R
    pts = [(t0 + h * HOUR_MS, 500.0 + h * 5.0) for h in range(96)]
    # Replace point at index 40 with a stale read $25 below its true cumulative.
    dip_idx = 40
    dirty = list(pts)
    dirty[dip_idx] = (pts[dip_idx][0], pts[dip_idx][1] - 25.0)
    segs, _ic = consecutive_anchor_segments(dirty)
    assert all(u >= 0 for _, _, u in segs)
    # Bridging segment across the skipped dip spans good neighbors [pts[39], pts[41]]
    # with exact net delta pts[41].cum - pts[39].cum.
    bridge = [s for s in segs if s[0] == pts[dip_idx - 1][0] and s[1] == pts[dip_idx + 1][0]]
    assert len(bridge) == 1
    assert math.isclose(bridge[0][2], pts[dip_idx + 1][1] - pts[dip_idx - 1][1], abs_tol=1e-9)

    # Read-only estimate from dirty persisted rows stays near $120/day, never wipes history.
    clean_map = {t: (c, "poll") for t, c in dirty}
    rr = srr._openrouter_estimate_from_rows(clean_map, pts[-1][0] + HOUR_MS)
    assert rr is not None and abs(rr.daily_usd - 120.0) / 120.0 <= 0.05


def test_corroborated_counter_reset_starts_fresh_monotonic_run_without_negative(tmp_path) -> None:
    db = tmp_path / "reset.db"
    key = "reset-key"
    t0 = T_R - 6 * HOUR_MS
    # Pre-reset steady $5/h reaching $995 one hour before t0 (t0 itself not seeded).
    base_c = 1000.0
    seed = [(t0 - (100 - h) * HOUR_MS, base_c - (100 - h) * 5.0) for h in range(100)]
    _seed_or_anchors(db, key, seed)

    # True reset to $0 with corroborating window sums also reset to zero scale.
    out = []
    for dh in range(0, 49):
        tt = t0 + dh * HOUR_MS
        cum = dh * 5.0
        win = cum  # all window sums equal post-reset spend (windows started before t0)
        rr = openrouter_run_rate(key, tt, cum, win, win, win, db_path=db)
        out.append((dh, rr))
        if rr is not None:
            assert math.isfinite(rr.daily_usd) and rr.daily_usd >= 0.0, (dh, rr)

    # With birth_censor at reset initial_cum=0, first positive segment starts at t0,
    # so post-reset observed span reaches 24h at reset+24h and tracks $120/day.
    tail = [rr.daily_usd for dh, rr in out if dh >= 25 and rr is not None]
    assert tail, [(dh, None if rr is None else rr.daily_usd) for dh, rr in out]
    assert all(abs(d - 120.0) / 120.0 <= 0.01 for d in tail), tail

    # Pure builder true reset still starts fresh run with initial_cum == 0 and u >= 0.
    h = HOUR_MS
    pure_pts = [(t0 + i * h, 25.0 * i) for i in range(21)] + [
        (t0 + (21 + j) * h, 5.0 * j) for j in range(11)
    ]
    segs, ic = consecutive_anchor_segments(pure_pts)
    assert ic == 0.0 and all(u >= 0 for _, _, u in segs)


def test_brand_new_zero_key_no_zero_flash_until_sufficiency(tmp_path) -> None:
    db = tmp_path / "nb.db"
    key = "brand-new-zero"
    t_birth = int(datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    seen = {}
    for m in list(range(0, 26 * 60, 5)):
        tt = t_birth + m * 60_000
        cum = (m / 60.0) * (5.0 / 24.0)

        def cum_at(tb):
            return max(0.0, (min(tb, tt) - t_birth) / HOUR_MS) * (5.0 / 24.0)

        from local_operator.providers.spend_run_rate import (
            monday_ms,
            month_start_ms,
            utc_midnight_ms,
        )

        ud = cum - cum_at(utc_midnight_ms(tt))
        uw = cum - cum_at(monday_ms(tt))
        um = cum - cum_at(month_start_ms(tt))
        rr = openrouter_run_rate(key, tt, cum, ud, uw, um, db_path=db)
        h = m / 60.0
        if h in (0.0, 1.0, 12.0, 23.0) or (23.5 < h < 24.2):
            seen[round(h, 3)] = None if rr is None else round(rr.daily_usd, 4)
    assert seen[0.0] is None  # poll #0 with cum == 0 never flashes $0.00/day
    assert seen[1.0] is None and seen[12.0] is None
    non_null_h = [k for k, v in seen.items() if v is not None]
    assert non_null_h and min(non_null_h) >= 23.9
    for k in non_null_h:
        assert abs(seen[k] - 5.0) < 0.1


# ---------------------------------------------------------------------------
# MINOR-2: scoped/indexed pruning, DDL caching, thinning cadence
# ---------------------------------------------------------------------------


def test_prune_scoped_by_series_key_and_query_plan_uses_index(tmp_path) -> None:
    db = tmp_path / "prune.db"
    skey_a = series_key_hash("openrouter", "series-a")
    skey_b = series_key_hash("openrouter", "series-b")
    conn = srr._open_history_db(db, 5.0)
    try:
        # Series B is 48h forward-skewed relative to A.
        a_old = [(skey_a, int(T_R - 13 * UTC_DAY_MS + k * HOUR_MS), 1.0, "poll") for k in range(48)]
        a_mid = [
            (skey_a, int(T_R - 11.5 * UTC_DAY_MS + k * HOUR_MS), 1.0, "poll") for k in range(48)
        ]
        b_rows = [
            (skey_b, int(T_R + 48 * HOUR_MS + k * HOUR_MS), 2.0, "poll") for k in range(-600, 48)
        ]
        conn.executemany(
            "INSERT OR IGNORE INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
            " VALUES (?,?,?,?)",
            a_old + a_mid + b_rows,
        )
        b_bal = [(skey_b, int(T_R + 48 * HOUR_MS + k * HOUR_MS), 50.0) for k in range(-600, 48)]
        a_bal = [(skey_a, int(T_R - 11.5 * UTC_DAY_MS + k * HOUR_MS), 50.0) for k in range(48)]
        conn.executemany(
            "INSERT OR REPLACE INTO balances (series_key, t_ms, bal_usd) VALUES (?,?,?)",
            b_bal + a_bal,
        )

        # Prune A at T_R: B's rows (48h ahead and older B rows alike) must all survive.
        srr._prune_anchors(conn, skey_a, T_R)
        srr._prune_balances(conn, skey_a, T_R)
        b_anchor_left = conn.execute(
            "SELECT COUNT(*) FROM anchors WHERE series_key = ?", (skey_b,)
        ).fetchone()[0]
        b_bal_left = conn.execute(
            "SELECT COUNT(*) FROM balances WHERE series_key = ?", (skey_b,)
        ).fetchone()[0]
        assert b_anchor_left == len(b_rows)
        assert b_bal_left == len(b_bal)

        # Prune B with forward-skewed clock: A's surviving rows must not be deleted
        # at all by B's much larger (48h ahead) cutoff.
        a_before = conn.execute(
            "SELECT COUNT(*) FROM anchors WHERE series_key = ?", (skey_a,)
        ).fetchone()[0]
        srr._prune_anchors(conn, skey_b, T_R + 48 * HOUR_MS)
        srr._prune_balances(conn, skey_b, T_R + 48 * HOUR_MS)
        a_after = conn.execute(
            "SELECT COUNT(*) FROM anchors WHERE series_key = ?", (skey_a,)
        ).fetchone()[0]
        assert a_before > 0 and a_after == a_before

        # EXPLAIN QUERY PLAN uses index SEARCH, never full SCAN.
        for q, args in (
            (
                "EXPLAIN QUERY PLAN DELETE FROM anchors WHERE series_key = ? AND anchor_t_ms < ?",
                (skey_a, 1),
            ),
            (
                "EXPLAIN QUERY PLAN DELETE FROM balances WHERE series_key = ? AND t_ms < ?",
                (skey_a, 1),
            ),
        ):
            plan = [r[3] for r in conn.execute(q, args).fetchall()]
            joined = " ".join(plan)
            assert "SEARCH" in joined and "USING INDEX" in joined, plan
            assert not joined.startswith("SCAN"), plan
        conn.commit()
    finally:
        conn.close()

    # 12-day retention still enforced on EVERY poll (even within the 1h thin cadence).
    db2 = tmp_path / "ret.db"
    _seed_or_anchors(
        db2, "ret-key", [(T_R - 13 * UTC_DAY_MS, 10.0), (T_R - 12 * UTC_DAY_MS - HOUR_MS, 20.0)]
    )
    openrouter_run_rate("ret-key", T_R, 100.0, None, None, None, db_path=db2)
    # Insert an expired row directly between polls 5 minutes apart.
    _seed_or_anchors(db2, "ret-key", [(T_R - 13 * UTC_DAY_MS + HOUR_MS, 11.0)])
    openrouter_run_rate("ret-key", T_R + 5 * 60_000, 100.5, None, None, None, db_path=db2)
    c2 = sqlite3.connect(str(db2))
    try:
        remaining_min = c2.execute(
            "SELECT MIN(anchor_t_ms) FROM anchors WHERE series_key = ?",
            (series_key_hash("openrouter", "ret-key"),),
        ).fetchone()[0]
        assert remaining_min >= T_R + 5 * 60_000 - 12 * UTC_DAY_MS
    finally:
        c2.close()


def test_schema_ddl_once_per_db_path_and_recreate(tmp_path, monkeypatch) -> None:
    calls = {"ddl": 0}
    real_connect = sqlite3.connect

    class CountingConn(sqlite3.Connection):
        def executescript(self, script):
            calls["ddl"] += 1
            return super().executescript(script)

    def traced_connect(*args, **kwargs):
        kwargs["factory"] = CountingConn
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(srr.sqlite3, "connect", traced_connect)
    db = tmp_path / "a" / "spend.db"
    for _ in range(4):
        c = srr._open_history_db(db, 5.0)
        c.close()
    assert calls["ddl"] == 1, calls

    # Deleting and recreating the DB file at the same path re-runs DDL (inode guard).
    for suffix in ("", "-wal", "-shm"):
        f = Path(str(db) + suffix)
        if f.exists():
            f.unlink()
    c = srr._open_history_db(db, 5.0)
    try:
        c.execute(
            "INSERT INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
            " VALUES ('s', 1, 1.0, 'poll')"
        )
        assert c.execute("SELECT COUNT(*) FROM anchors").fetchone()[0] == 1
    finally:
        c.close()
    assert calls["ddl"] == 2, calls

    # Fresh tmp_path DB paths initialize independently.
    db2 = tmp_path / "b" / "spend.db"
    c2 = srr._open_history_db(db2, 5.0)
    c2.close()
    assert calls["ddl"] == 3


def test_schema_cache_guard_rechecks_tables_on_inode_reuse(tmp_path, monkeypatch) -> None:
    """Reused (st_dev, st_ino) on an empty recreated DB must not skip DDL.

    Linux tmpfs/overlayfs can hand a brand-new file the exact inode of a deleted
    DB. Simulate that on any OS by pre-populating ``_INITIALIZED_DBS`` with the
    new file's real ``(st_dev, st_ino)`` while the file itself has no tables.
    """
    db = tmp_path / "reused" / "spend.db"
    first = srr._open_history_db(db, 5.0)
    first.close()

    for suffix in ("", "-wal", "-shm"):
        f = Path(str(db) + suffix)
        if f.exists():
            f.unlink()
    raw = sqlite3.connect(str(db))
    raw.close()
    st = os.stat(db)
    resolved = os.path.abspath(str(db))
    # Pretend the cache already initialized THIS exact (device, inode).
    srr._INITIALIZED_DBS[resolved] = (st.st_dev, st.st_ino)

    calls = {"ddl": 0}
    real_connect = sqlite3.connect

    class CountingConn(sqlite3.Connection):
        def executescript(self, script):
            calls["ddl"] += 1
            return super().executescript(script)

    def traced_connect(*args, **kwargs):
        kwargs["factory"] = CountingConn
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(srr.sqlite3, "connect", traced_connect)
    conn = srr._open_history_db(db, 5.0)
    try:
        assert calls["ddl"] == 1, calls
        conn.execute(
            "INSERT INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
            " VALUES ('s', 1, 1.0, 'poll')"
        )
        conn.execute("INSERT INTO balances (series_key, t_ms, bal_usd) VALUES ('s', 1, 2.0)")
        assert conn.execute("SELECT COUNT(*) FROM anchors").fetchone()[0] == 1
        expected_tables = {
            part.strip().split()[0]
            for part in srr.SCHEMA_SQL.split("CREATE TABLE IF NOT EXISTS")[1:]
        }
        assert expected_tables
        found = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert expected_tables <= found
    finally:
        conn.close()

    # Once repaired, subsequent opens hit the cache without re-running DDL.
    again = srr._open_history_db(db, 5.0)
    again.close()
    assert calls["ddl"] == 1, calls


def test_thin_points_runs_on_bounded_cadence_not_every_poll(tmp_path) -> None:
    db = tmp_path / "thin.db"
    key = "thin-key"
    srr._LAST_THIN_MS.clear()
    # Old non-window rows (26h..30h old) at 5-min spacing get thinned on first poll.
    t0 = T_R
    old_dense = [(t0 - 30 * HOUR_MS + k * 5 * 60_000, float(k)) for k in range(49)]
    _seed_or_anchors(db, key, old_dense)
    openrouter_run_rate(key, t0, 500.0, None, None, None, db_path=db)
    skey = series_key_hash("openrouter", key)
    c = sqlite3.connect(str(db))
    try:
        after_first = c.execute(
            "SELECT COUNT(*) FROM anchors WHERE series_key = ? AND anchor_t_ms < ?",
            (skey, t0 - 25 * HOUR_MS),
        ).fetchone()[0]
        assert after_first < len(old_dense)  # thinned on first poll

        # Inject another dense old batch + an expired >12d row, then poll 5 min later:
        # thinning is NOT due again (<1h), but 12-day retention DELETE still runs.
        batch2 = [(t0 - 40 * HOUR_MS + k * 5 * 60_000, float(k)) for k in range(13)]
        conn = srr._open_history_db(db, 5.0)
        try:
            conn.executemany(
                "INSERT OR IGNORE INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
                " VALUES (?,?,?,'poll')",
                [(skey, int(t), v) for t, v in batch2] + [(skey, int(t0 - 13 * UTC_DAY_MS), 0.0)],
            )
            conn.commit()
        finally:
            conn.close()

        openrouter_run_rate(key, t0 + 5 * 60_000, 500.5, None, None, None, db_path=db)
        after_second = c.execute(
            "SELECT COUNT(*) FROM anchors WHERE series_key = ?"
            " AND anchor_t_ms >= ? AND anchor_t_ms <= ?",
            (skey, int(t0 - 40 * HOUR_MS), int(t0 - 40 * HOUR_MS + 60 * 60_000)),
        ).fetchone()[0]
        assert after_second == len(batch2), "thin_points should not re-run within 1h cadence"
        expired_left = c.execute(
            "SELECT COUNT(*) FROM anchors WHERE series_key = ? AND anchor_t_ms < ?",
            (skey, int(t0 + 5 * 60_000 - 12 * UTC_DAY_MS)),
        ).fetchone()[0]
        assert expired_left == 0, "12-day retention prune must still run on every poll"
    finally:
        c.close()


# ---------------------------------------------------------------------------
# MAJOR-3 & MINOR-3/4: Radient windows, t_ref fallback, partial hours, sparse idle
# ---------------------------------------------------------------------------


def _rad_buckets(as_of_min: int, partial_real: bool = True, idle_h: int | None = None):
    last_h_start = int(datetime(2026, 12, 26, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t_ref = last_h_start + as_of_min * 60_000
    dense = []
    for i in range(840):
        ts = last_h_start - (839 - i) * HOUR_MS
        if idle_h is not None:
            cost = 0.0 if ts >= last_h_start - (idle_h - 1) * HOUR_MS else 5.0
            complete = True
        else:
            is_last = i == 839
            cost = (5.0 * (as_of_min / 60.0)) if (is_last and partial_real) else 5.0
            complete = not is_last
        dense.append(
            {
                "timestamp": datetime.fromtimestamp(ts / 1000, timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
                "total_cost": cost,
                "complete": complete,
            }
        )
    return dense, t_ref, last_h_start


def test_radient_t_ref_fallback_never_future_dated(monkeypatch) -> None:
    b12, asof12, last_h_start = _rad_buckets(12)

    def iso(ms: float) -> str:
        return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z")

    local_now_ms = asof12  # realistic local clock at 12 min into the hour
    monkeypatch.setattr(usage_mod.time, "time", lambda: local_now_ms / 1000.0)

    for payload in (
        {"window": {"end": iso(last_h_start + HOUR_MS)}},
        {"window": {}},
        {},
    ):
        t_ref = _radient_series_t_ref_ms(payload, b12)
        assert t_ref is not None and t_ref <= local_now_ms, (payload, t_ref, local_now_ms)
        assert t_ref == local_now_ms  # no +48 min jump ahead of 12-min elapsed hour
        rr = radient_series_run_rate(b12, t_ref, scope="key")
        assert rr is not None and rr.as_of_ms <= local_now_ms
        assert abs(rr.daily_usd - 120.0) / 120.0 <= 0.005


@pytest.mark.parametrize("elapsed_min", [3, 12, 30, 59])
def test_radient_partial_hours_no_double_proration(elapsed_min: int) -> None:
    b, t_ref, _ = _rad_buckets(elapsed_min, partial_real=True)
    rr = radient_series_run_rate(b, t_ref, scope="key")
    assert rr is not None
    assert abs(rr.daily_usd - 120.0) / 120.0 <= 0.005, (elapsed_min, rr.daily_usd)


@pytest.mark.parametrize("charge", [0.0, 5.0])
def test_radient_open_hour_batch_timing_does_not_set_pace(charge: float) -> None:
    buckets, _, start = _rad_buckets(0)
    buckets[-1]["total_cost"] = charge
    for minute in range(1, 60):
        rate = radient_series_run_rate(buckets, start + minute * 60_000, scope="key")
        assert rate is not None
        assert rate.daily_usd == pytest.approx(120, rel=0.02), minute


def test_radient_spend_summary_strict_30d_and_no_35d_fallback() -> None:
    t_ref = T_R

    def iso(ms: float) -> str:
        return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z")

    # Only days -34..-31 have spend: trailing 30d window is empty -> 0.0, never 35d sum.
    old_only = [
        {"timestamp": iso(t_ref - d * UTC_DAY_MS), "total_cost": 10.0} for d in range(31, 35)
    ]
    l30, l24, l7 = radient_spend_summary(old_only, t_ref)
    assert (l30, l24, l7) == (0.0, 0.0, 0.0)

    # Half-open [t_ref - 30d, t_ref): exact lower bound included, exact t_ref excluded.
    boundary = [
        {"timestamp": iso(t_ref - 30 * UTC_DAY_MS), "total_cost": 3.0},
        {"timestamp": iso(t_ref), "total_cost": 99.0},
        {"timestamp": iso(t_ref - 24 * HOUR_MS), "total_cost": 2.0},
        {"timestamp": iso(t_ref - 7 * UTC_DAY_MS), "total_cost": 1.0},
    ]
    l30, l24, l7 = radient_spend_summary(boundary, t_ref)
    # Lower bounds inclusive ([t_ref - N, t_ref)), so -24h (2.0) and -7d (1.0) are both
    # inside 7d, and only -24h is inside 24h; the 99.0 bucket at t_ref is excluded from all.
    assert l30 == 6.0 and l24 == 2.0 and l7 == 3.0


@pytest.mark.asyncio
async def test_radient_row_window_and_period_detail_on_wire_and_health() -> None:
    b, t_ref, _ = _rad_buckets(30)
    pair = await _radient_spend_row_and_rate(
        {
            "buckets": b,
            "window": {"as_of": datetime.fromtimestamp(t_ref / 1000, timezone.utc).isoformat()},
        },
        row_id="radient:key-spend",
        label="Key spend",
        run_scope="key",
    )
    assert pair is not None
    row, run_rate = pair
    last_30d, last_24h, last_7d = radient_spend_summary(b, t_ref)
    assert row.window == "30d"
    assert row.amount.used == pytest.approx(last_30d)
    assert row.amount.fraction() is None
    assert row.detail == (
        f"{_or_usd(last_24h)} last 24h · "
        f"{_or_usd(last_7d)} last 7d · {_or_usd(last_30d)} last 30d"
    )
    assert run_rate is not None and abs(run_rate.daily_usd - 120.0) / 120.0 <= 0.005

    # Desktop wire serialization (dataclasses.asdict via report_to_dict) carries 30d + detail.
    from local_operator.providers.usage import UsageReport
    from local_operator.providers.usage_cache import report_to_dict

    wire = report_to_dict(UsageReport(provider="radient", limits=[row], spend_run_rate=run_rate))
    assert wire["limits"][0]["window"] == "30d"
    assert "last 30d" in wire["limits"][0]["detail"]
    base = UsageReport(provider="radient", limits=[])
    with_row = UsageReport(provider="radient", limits=[row])
    assert usage_health(base, "m").state == usage_health(with_row, "m").state


@pytest.mark.parametrize("old, new", [(1.0, 5.0), (5.0, 1.0)])
def test_live_rate_tracks_sustained_changes_across_spend_sources(old, new) -> None:
    buckets, end, _ = _rad_buckets(0)
    buckets = buckets[-169:-1]
    for bucket in buckets:
        bucket["total_cost"] = old
    for bucket in buckets[-4:]:
        bucket["total_cost"] = new
    radient = radient_series_run_rate(buckets, end, scope="account")
    cumulative = 1000.0
    counter = wallet = None
    for i in range(len(buckets) + 1):
        now = end - (len(buckets) - i) * HOUR_MS
        if i:
            cumulative += buckets[i - 1]["total_cost"]
        counter = openrouter_run_rate("fixture", now, cumulative, None, None, None)
        wallet = balance_drawdown_run_rate("fixture", "wallet", now, 5000 - cumulative)
    for rate in (radient, counter, wallet):
        assert rate is not None
        assert 0.70 < (rate.daily_usd / 24 - old) / (new - old) < 0.85
        assert rate.monthly_usd == pytest.approx(30 * rate.daily_usd)


def test_live_rate_damps_one_off_spike_and_rounding() -> None:
    buckets, end, _ = _rad_buckets(0)
    buckets = buckets[:-1]
    for amounts in ((5, 5, 5, 50), (4.9, 5.1, 4.9, 5.1)):
        for bucket, amount in zip(buckets[-4:], amounts, strict=True):
            bucket["total_cost"] = amount
        rate = radient_series_run_rate(buckets, end, scope="key")
        assert rate is not None
        assert rate.daily_usd == pytest.approx(120, rel=0.16 if amounts[-1] == 50 else 0.01)


def test_radient_sparse_buckets_match_dense_idle_and_no_prebirth_synthesis() -> None:
    for idle_h in (48, 120):
        dense, t_end, _ = _rad_buckets(0, idle_h=idle_h)
        t_ref_ms = int(datetime(2026, 12, 26, 16, 0, tzinfo=timezone.utc).timestamp() * 1000)
        sparse = [b for b in dense if b["total_cost"] > 0.0]
        d = radient_series_run_rate(dense, t_ref_ms, scope="account")
        s = radient_series_run_rate(sparse, t_ref_ms, scope="account")
        assert d is not None and s is not None
        assert abs(d.daily_usd - s.daily_usd) < 1e-9, (idle_h, d.daily_usd, s.daily_usd)
        # The trailing four observed hours are all idle: only the 30%
        # multi-day component contributes its prior $38.1 / $12.5 per day.
        expected_approx = 0.30 * (38.1 if idle_h == 48 else 12.5)
        assert abs(d.daily_usd - expected_approx) < 1.0, (idle_h, d.daily_usd)

    # Never synthesize buckets BEFORE the first returned bucket: a payload starting
    # only 10h before t_ref stays 10h of span and withholds below min_span_h=24h.
    last_h = int(datetime(2026, 12, 26, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    short_t_ref = last_h + 1 * HOUR_MS
    ten_buckets = []
    for i in range(10):
        ts = last_h - (9 - i) * HOUR_MS
        ten_buckets.append(
            {
                "timestamp": datetime.fromtimestamp(ts / 1000, timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
                "total_cost": 5.0,
            }
        )
    assert radient_series_run_rate(ten_buckets, short_t_ref, scope="key") is None
