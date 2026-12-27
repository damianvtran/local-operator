"""History, sawtooth, blackout, top-up and reset backtests for spend run rates."""

from __future__ import annotations

import math
import random
from datetime import datetime, timezone

import pytest

from local_operator.providers.spend_run_rate import (
    HOUR_MS,
    UTC_DAY_MS,
    balance_drawdown_run_rate,
    consecutive_anchor_segments,
    estimate_spend_run_rate,
    openrouter_run_rate,
    utc_midnight_ms,
)

# A Saturday afternoon: neither Monday nor month-1, so Monday/month window
# anchors are several days back on the very first poll.
T_SAT_NOON = int(datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path))


def _window_sums(cum_at, t_ms: int) -> tuple[float, float, float]:
    d0 = utc_midnight_ms(t_ms)
    # Monday 00:00 UTC and month start derived via helper functions under test.
    from local_operator.providers.spend_run_rate import monday_ms, month_start_ms

    w0 = monday_ms(t_ms)
    m0 = month_start_ms(t_ms)
    c_now = cum_at(t_ms)
    return c_now - cum_at(d0), c_now - cum_at(w0), c_now - cum_at(m0)


def _grid_cum(rate_fn, start_ms: int, end_ms: int, seed_cum: float = 1000.0):
    """Exact O(1) piecewise-linear cumulative integral of ``rate_fn`` on a 1-min grid.

    Integrates from 35 days before ``start_ms`` so every UTC midnight, Monday
    and month-1 window boundary queried by ``_window_sums`` lies INSIDE the
    grid (never clamped to ``seed_cum``, which would fabricate phantom $0 hours).
    """
    import bisect

    step = 60_000
    lo = start_ms - 35 * 24 * HOUR_MS
    grid_t = [lo]
    grid_c = [seed_cum]
    acc = 0.0
    cur = lo
    while cur < end_ms:
        nxt = min(cur + step, end_ms)
        acc += rate_fn((cur + nxt) / 2) * ((nxt - cur) / HOUR_MS)
        grid_t.append(nxt)
        grid_c.append(seed_cum + acc)
        cur = nxt

    def cum_at(t_ms: float) -> float:
        if t_ms <= grid_t[0]:
            return seed_cum
        if t_ms >= grid_t[-1]:
            return grid_c[-1]
        idx = bisect.bisect_right(grid_t, t_ms) - 1
        base_t, base_c = grid_t[idx], grid_c[idx]
        frac = (t_ms - base_t) / step
        return base_c + (grid_c[idx + 1] - base_c) * frac

    return cum_at


def _sim_counter_key(
    secret: str,
    start_ms: int,
    end_ms: int,
    rate_fn,
    *,
    step_ms: int = HOUR_MS,
    seed_cum: float = 1000.0,
):
    """Poll OpenRouter counter on a fixed cadence from exact integrated window sums."""
    cum_at = _grid_cum(rate_fn, start_ms, end_ms, seed_cum)
    out = []
    t = start_ms
    while t <= end_ms:
        ud, uw, um = _window_sums(cum_at, t)
        rr = openrouter_run_rate(secret, t, cum_at(t), ud, uw, um)
        out.append((t, rr))
        t += step_ms
    return out


def test_steady_flat_history_tracks_120_per_day() -> None:
    hours = 5 * 24
    out = _sim_counter_key(
        "fixturegolf",
        T_SAT_NOON - hours * HOUR_MS,
        T_SAT_NOON,
        lambda _t: 5.0,
    )
    non_null = [rr for _, rr in out if rr is not None]
    assert non_null
    assert non_null[-1].scope == "key"
    assert non_null[-1].basis == "openrouter_counter"
    assert math.isclose(non_null[-1].daily_usd, 120.0, rel_tol=0.01)


def test_sawtooth_bounds_across_midnight_monday_and_month_start() -> None:
    # Flat $120/day stays within 1% across all three calendar boundaries.
    for label, boundary_dt in (
        ("midnight", datetime(2026, 12, 27, 0, 0, tzinfo=timezone.utc)),
        ("monday", datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)),
        ("month1", datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc)),
    ):
        b_ms = int(boundary_dt.timestamp() * 1000)
        start_ref = b_ms - 6 * 24 * HOUR_MS
        cum_lin = _grid_cum(lambda _t: 5.0, start_ref, b_ms + HOUR_MS)
        # Hourly polls up to 23:00, then exact polls at 23:55 and 00:05 in time order.
        _sim_counter_key(
            f"fixturehotel{label}", start_ref, b_ms - HOUR_MS, lambda _t: 5.0, step_ms=HOUR_MS
        )
        t_2355, t_0005 = b_ms - 5 * 60_000, b_ms + 5 * 60_000
        readings = {}
        for tt in (t_2355, t_0005):
            cc = cum_lin(tt)
            ud, uw, um = _window_sums(cum_lin, tt)
            readings[tt] = openrouter_run_rate(f"fixturehotel{label}", tt, cc, ud, uw, um)
        r_2355 = readings[t_2355]
        r_0005 = readings[t_0005]
        assert r_2355 is not None and r_0005 is not None, label
        assert abs(r_0005.daily_usd - r_2355.daily_usd) / r_2355.daily_usd < 0.01, (
            label,
            r_2355,
            r_0005,
        )
        assert math.isclose(r_0005.daily_usd, 120.0, rel_tol=0.01)


def test_diurnal_boundary_step_is_far_smaller_than_naive_daily_extrapolation() -> None:
    b_ms = int(datetime(2026, 12, 27, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

    def diurnal_rate(t_ms: float) -> float:
        # $5 burst at 00:01 batch run, $0.5/h overnight, $9.5/h daytime.
        dt = datetime.fromtimestamp(t_ms / 1000, timezone.utc)
        mins = dt.hour * 60 + dt.minute
        if mins < 1:
            return 300.0  # $5 over the first minute
        if mins < 8 * 60:
            return 0.5
        return 9.5

    start_ref = b_ms - 5 * 24 * HOUR_MS
    cum_d = _grid_cum(diurnal_rate, start_ref, b_ms + HOUR_MS)
    _sim_counter_key("fixtureecho", start_ref, b_ms - HOUR_MS, diurnal_rate, step_ms=HOUR_MS)
    t_2355, t_0005 = b_ms - 5 * 60_000, b_ms + 5 * 60_000
    rr_map = {}
    for tt in (t_2355, t_0005):
        cc = cum_d(tt)
        ud, uw, um = _window_sums(cum_d, tt)
        rr_map[tt] = openrouter_run_rate("fixtureecho", tt, cc, ud, uw, um)
    r_2355 = rr_map[t_2355]
    r_0005 = rr_map[t_0005]
    assert r_2355 is not None and r_0005 is not None
    ours_step = abs(r_0005.daily_usd - r_2355.daily_usd) / r_2355.daily_usd
    assert ours_step < 0.05, f"ours step {ours_step:.4f}"

    # Naive usage_daily scaled by 24/elapsed_hours jumps from ~$155/day to $1,440/day at 00:05.
    naive_2355 = (r_2355 and 155.0) or 155.0
    naive_0005 = 5.0 * 24.0 / (5.0 / 60.0)  # $5 in 5 minutes -> $1,440/day
    naive_step = abs(naive_0005 - naive_2355) / naive_2355
    assert naive_step > 1.0
    assert ours_step < naive_step / 10


@pytest.mark.parametrize("kind", ["step_up", "step_down", "ramp_up", "bursty_agent"])
def test_regime_histories_stay_finite_non_negative_and_bounded(kind: str) -> None:
    rng = random.Random(42)

    def rate_fn(t_ms: float) -> float:
        hrs = (t_ms - T_SAT_NOON) / HOUR_MS
        if kind == "step_up":
            return 2.0 if hrs < -48 else 12.0
        if kind == "step_down":
            return 12.0 if hrs < -48 else 2.0
        if kind == "ramp_up":
            return max(0.5, 1.0 + hrs * 0.15)
        return max(0.0, 6.0 + rng.uniform(-5.5, 18.0) * (1 if int(hrs * 2) % 3 == 0 else 0.2))

    out = _sim_counter_key(
        "fixturefoxtrot" + kind, T_SAT_NOON - 8 * 24 * HOUR_MS, T_SAT_NOON, rate_fn
    )
    for _, rr in out:
        if rr is not None:
            assert math.isfinite(rr.daily_usd) and rr.daily_usd >= 0
            assert math.isfinite(rr.monthly_usd) and rr.monthly_usd >= 0


def test_vacation_break_decays_smoothly_and_recovers_without_explosion() -> None:
    # Established counter: 10 days at $5/h, 6-day observed $0 vacation, then $5/h again.
    t0 = T_SAT_NOON - 16 * 24 * HOUR_MS
    vac_start = t0 + 10 * 24 * HOUR_MS
    vac_end = vac_start + 6 * 24 * HOUR_MS
    t_end = vac_end + 5 * 24 * HOUR_MS

    out = _sim_counter_key(
        "fixturedelta",
        t0,
        t_end,
        lambda t: 0.0 if vac_start <= t < vac_end else 5.0,
        step_ms=6 * HOUR_MS,
        seed_cum=5000.0,
    )
    before = [rr.daily_usd for t, rr in out if rr and t < vac_start - 24 * HOUR_MS][-1]
    during = [rr.daily_usd for t, rr in out if rr and vac_start + 3 * 24 * HOUR_MS <= t <= vac_end]
    after_end = [rr.daily_usd for t, rr in out if rr and t == t_end]
    assert before and during and after_end
    # Observed $0 intervals pull the estimate down steadily rather than holding stale burn.
    assert max(during) < before and during[-1] < during[0]
    assert during[-1] < 0.35 * before
    assert after_end[0] >= 0 and after_end[0] < 1.5 * before


def test_cold_start_withholding_and_brand_new_burst_protection(tmp_path) -> None:
    # Brand-new counter starting at $0 and spending $5/h from birth: None before 24h.
    t_birth = T_SAT_NOON - 30 * HOUR_MS
    segs = []
    rr: dict[str, float] | None = None
    for h in range(30):
        segs.append((t_birth + h * HOUR_MS, t_birth + (h + 1) * HOUR_MS, 5.0))
        rr = estimate_spend_run_rate(
            segs, t_birth + (h + 1) * HOUR_MS, birth_censor=True, min_span_h=24.0, initial_cum=0.0
        )
        if h + 1 < 24:
            assert rr is None, f"unexpectedly produced estimate at age {h + 1}h: {rr}"
    assert rr is not None  # at age 24h+ (30 segments => age 30h? loop ends at h=29 => 30h)

    # Explicit age 23h vs 25h check:
    assert (
        estimate_spend_run_rate(
            segs[:23], t_birth + 23 * HOUR_MS, birth_censor=True, min_span_h=24.0, initial_cum=0.0
        )
        is None
    )
    assert (
        estimate_spend_run_rate(
            segs[:25], t_birth + 25 * HOUR_MS, birth_censor=True, min_span_h=24.0, initial_cum=0.0
        )
        is not None
    )

    # Brand-new OpenRouter key whose first 2h burst is $50 ($600/day extrapolated = $18,000/mo!):
    # first poll at t0 shows usage=0, second 2h later shows usage=50 -> withheld (span 2h < 24h).
    key = "fixturealpha"
    # NIT-1: a brand-new key at poll #0 (cum == 0) withholds rather than flashing $0.00/day.
    rr_zero = openrouter_run_rate(key, t_birth, 0.0, 0.0, 0.0, 0.0)
    assert rr_zero is None
    rr_burst = openrouter_run_rate(key, t_birth + 2 * HOUR_MS, 50.0, 50.0, 50.0, 50.0)
    assert rr_burst is None

    # Established key (initial_cum=500) with sparse anchors over 4 days:
    # handled per span and horizon coverage.
    pts = [(t_birth + k * 12 * HOUR_MS, 500.0 + k * 60.0) for k in range(8)]
    segs_est, initial_cum = consecutive_anchor_segments(pts)
    est = estimate_spend_run_rate(
        segs_est, pts[-1][0], birth_censor=True, min_span_h=24.0, initial_cum=initial_cum
    )
    assert est is not None and est["daily_usd"] > 0


@pytest.mark.parametrize("gap_h", [2, 12, 24, 72])
def test_observation_blackouts_are_omitted_not_treated_as_zero(gap_h: int) -> None:
    # Steady $5/h everywhere EXCEPT an omitted blackout interval ending 30h ago.
    t_end = T_SAT_NOON
    blackout_b = t_end - 30 * HOUR_MS
    blackout_a = blackout_b - gap_h * HOUR_MS
    segs = []
    t = t_end - 12 * UTC_DAY_MS
    step = HOUR_MS
    while t < t_end:
        b = min(t + step, t_end)
        # Split around [blackout_a, blackout_b) so NO segment covers unknown blackout hours.
        parts = [(t, min(b, blackout_a)), (max(t, blackout_b), b)]
        for a, bb in parts:
            if bb > a:
                segs.append((a, bb, 5.0 * ((bb - a) / HOUR_MS)))
        t = b
    est = estimate_spend_run_rate(segs, t_end, birth_censor=False, min_span_h=24.0)
    assert est is not None, f"blackout {gap_h}h starved all horizons"
    assert math.isclose(est["daily_usd"], 120.0, rel_tol=0.05), (gap_h, est)


def test_balance_drawdown_with_frequent_topups_grants_and_gaps(tmp_path) -> None:
    rng = random.Random(7)
    provider, secret = "deepseek", "fixturecharlie"
    t = T_SAT_NOON - 9 * 24 * HOUR_MS
    bal = 50_000.0
    ape_errors: list[float] = []
    last_est_at = None
    while t < T_SAT_NOON:
        dt_h = rng.choice([1.0, 2.0, 3.0, 4.0])
        if rng.random() < 0.08:
            dt_h = rng.choice([6.0, 9.0, 12.0])  # observation gap (no balance polls)
        t_next = min(t + dt_h * HOUR_MS, T_SAT_NOON)
        elapsed_h = (t_next - t) / HOUR_MS
        spend = 5.0 * elapsed_h  # true $120/day = $5/h
        bal -= spend
        if rng.random() < 0.22:
            # Top-up or grant: $200-$1000 >> interval spend ($5-$60), so net balance rises.
            bal += rng.uniform(200.0, 1000.0)
        t = t_next
        rr = balance_drawdown_run_rate(provider, secret, t, bal)
        if rr is not None:
            assert rr.scope == "account" and rr.basis == "balance_drawdown"
            assert rr.daily_usd >= 0
            if t - (last_est_at or 0) >= 6 * HOUR_MS:
                ape_errors.append(abs(rr.daily_usd - 120.0) / 120.0)
                last_est_at = t
    assert len(ape_errors) > 10
    mean_ape = sum(ape_errors) / len(ape_errors)
    assert mean_ape < 0.05, f"mean APE {mean_ape:.4f}"


def test_counter_reset_mid_window_uses_last_monotonic_run(tmp_path) -> None:
    # Pure builder: cumulative climbs to $500, drops to $0 (reset), grows to $50.
    h = HOUR_MS
    t0 = T_SAT_NOON - 30 * h
    pts = [(t0 + i * h, 500.0 / 20 * i) for i in range(21)] + [
        (t0 + (21 + j) * h, 5.0 * j) for j in range(11)
    ]
    segs, initial_cum = consecutive_anchor_segments(pts)
    assert initial_cum == 0.0  # reset point, not $25 from pre-reset history
    assert all(u >= 0 for _, _, u in segs)

    # End-to-end through OpenRouter SQLite persistence:
    key = "fixturebravo"
    rr = None
    for i in range(40):
        t = t0 + i * h
        cum = 25.0 * i if i < 20 else 12.0 * (i - 19)
        rr = openrouter_run_rate(key, t, cum, None, None, None)
        if i >= 25 and rr is not None:
            assert math.isfinite(rr.daily_usd) and rr.daily_usd >= 0
