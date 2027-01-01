"""Stage 2 quota burn / run-out ETA: unit tests, store tests and deterministic POC backtests.

All simulation tests are deterministic (fixed seeds, explicit ``now_ms`` injection,
zero wall-clock sleeps) and never touch a real user database. The simulator drives
throttled sample storage identically to :func:`attach_quota_runout` (45s / 2pp rules),
models vendor realities (integer-percent reporting, step-function quota chunks,
reset-timestamp jitter, offline gaps with or without continued burn, vendor glitches,
5h resets inside a 7-day week, sliding/unknown reset times) and compares estimates
against exact cumulative-consumption ground truth for run-out before the current
window's reset. A compact per-scenario summary table is printed in pytest's terminal
summary (``-s`` not required).
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import sqlite3
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from local_operator.mobile.daemon import _phone_usage_projection
from local_operator.providers import quota_runout as qr
from local_operator.providers.quota_runout import (
    DAY_MS,
    HOUR_MS,
    MAX_ESTIMATE_AGE_MS,
    MIN_MS,
    SAMPLE_JUMP_RATIO,
    SAMPLE_MIN_INTERVAL_MS,
    QuotaRunoutEstimate,
    attach_quota_runout,
    classify_limit_window,
    estimate_quota_runout,
    refresh_cached_estimates,
    select_representative_limits,
    valid_quota_runout,
)
from local_operator.providers.spend_run_rate import (
    _open_history_db,
    default_spend_history_path,
)
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.providers.usage_cache import (
    UsageCacheStore,
    account_preflight_key,
    leased_account_usage,
    report_from_dict,
    report_to_dict,
)

T0 = 1_800_000_000_000  # fixed epoch base (2027-01-15), never wall clock


def _lin(rate_per_hour: float) -> Callable[[float], float]:
    """Cumulative used fraction after ``e_ms`` inside an instance at constant rate."""
    return lambda e_ms: (e_ms / HOUR_MS) * rate_per_hour


def _pulse(active_ms: float, period_ms: float, total_per_cycle: float) -> Callable[[float], float]:
    """Periodic duty cycle: linear burn during ``active_ms``, flat for the rest of ``period_ms``."""
    per_ms = total_per_cycle / active_ms

    def cum(e_ms: float) -> float:
        e = max(0.0, e_ms)
        full = int(e // period_ms)
        rem = e - full * period_ms
        return full * total_per_cycle + min(rem, active_ms) * per_ms

    return cum


def _late_start_cum(idle_ms: float, burn_h: float) -> Callable[[float], float]:
    def cum(e_ms: float) -> float:
        active_ms = max(0.0, e_ms - idle_ms)
        return active_ms / (burn_h * HOUR_MS)

    return cum


class _ThrottleSimStore:
    """In-memory mirror of ``_persist_samples``'s exact 45s / 2pp write-throttle rule."""

    def __init__(
        self,
        *,
        min_interval_ms: int = SAMPLE_MIN_INTERVAL_MS,
        jump_ratio: float = SAMPLE_JUMP_RATIO,
    ):
        self.tables: dict[str, list[tuple[int, float, int]]] = {}
        self.min_interval_ms = min_interval_ms
        self.jump_ratio = jump_ratio
        self.attempted = 0

    def write(self, key: str, t_ms: int, y: float, resets_at_ms: float | None) -> bool:
        self.attempted += 1
        rb = int(round(resets_at_ms)) if (resets_at_ms is not None and resets_at_ms > 0) else 0
        rows = self.tables.setdefault(key, [])
        # Per-series throttle on latest stored row (PK (window_key, observed_at_ms));
        # sliding resets_ms must never bypass or fragment the interval gate.
        if rows:
            lt, ly, _lrb = rows[-1]
            if t_ms <= lt:
                return False
            if (t_ms - lt) < self.min_interval_ms and abs(y - ly) < self.jump_ratio:
                return False
        rows.append((t_ms, y, rb))
        return True

    def read(
        self, key: str, now_ms: int, resets_at_ms: float | None, duration_ms: float | None
    ) -> list[tuple[float, float]]:
        lookback = duration_ms if (duration_ms is not None and duration_ms > 0) else 7 * DAY_MS
        t_lo = max(
            now_ms - qr.QUOTA_RETENTION_MS, now_ms - min(lookback * 1.5, qr.QUOTA_RETENTION_MS)
        )
        t_hi = now_ms
        out: list[tuple[float, float]] = []
        for t, y, _r in self.tables.get(key, ()):
            if t_lo <= t <= t_hi:
                out.append((float(t), y))
        out.sort(key=lambda pt: pt[0])
        return out

    def row_count(self, prefix: str = "") -> int:
        return sum(len(v) for k, v in self.tables.items() if k.startswith(prefix))


@dataclass
class SimPoint:
    t: int
    u_true: float
    raw_y: float
    est: QuotaRunoutEstimate | None
    inst_start: int
    cur_reset: float | None
    t_reach_100: float
    true_runs_out: bool
    true_remaining_s: float
    db_rows: int


def _ground_truth_reach(
    cum: Callable[[float], float], inst_start: float, cap_ms: float = 90 * DAY_MS
) -> float:
    """Exact time from epoch when cumulative consumption reaches 100% of the instance budget."""
    horizon = min(cap_ms, 30 * 24 * HOUR_MS * 4)
    step = 5 * MIN_MS
    prev_e = 0.0
    e = step
    while e <= horizon:
        if cum(e) >= 1.0:
            lo, hi = prev_e, e
            for _ in range(28):
                mid = (lo + hi) / 2.0
                if cum(mid) < 1.0:
                    lo = mid
                else:
                    hi = mid
            return inst_start + (lo + hi) / 2.0
        prev_e = e
        e += step
    return float("inf")


def simulate(
    seed: int,
    cum: Callable[[float], float],
    *,
    window_ms: float,
    kind: str,
    dur_ms: float,
    poll_s: float = 300,
    missing_resets: bool = False,
    offline_intervals: Any = (),
    noise_pp: float = 0.0,
    integer_pct: bool = True,
    step_jitter_s: float = 0.0,
    clock_jitter_s: float = 0.0,
    shuffle_inputs: bool = False,
    duplicates_per_poll: int = 1,
    extra_accounts: int = 0,
    reset_ms_wobble_s: int = 0,
    window_duration_override: float | None = None,
    reset_at_offset_ms: float | None = None,
    manual_resets: tuple[float, ...] = (),
    glitch_points: dict[int, float] | None = None,
    store: _ThrottleSimStore | None = None,
) -> list[SimPoint]:
    rng = random.Random(seed)
    st = store or _ThrottleSimStore()
    first_reset = (T0 + window_ms) if reset_at_offset_ms is None else (T0 + reset_at_offset_ms)
    sched = sorted(
        set([first_reset + k * window_ms for k in range(-3, 80)] + [T0 + m for m in manual_resets])
    )
    out: list[SimPoint] = []
    prev_flag = False

    n_polls = int(dur_ms // (poll_s * 1000)) + 1
    for idx in range(n_polls):
        base_t = T0 + idx * poll_s * 1000
        rel = base_t - T0
        if rel >= dur_ms:
            break
        if any(a <= rel < b for a, b in offline_intervals):
            continue
        tj = base_t
        if step_jitter_s:
            tj += rng.uniform(-step_jitter_s, step_jitter_s) * 1000.0
        if clock_jitter_s:
            tj += rng.uniform(-clock_jitter_s, clock_jitter_s) * 1000.0
        tj = int(tj)
        past = [r for r in sched if r <= tj]
        future = [r for r in sched if r > tj]
        inst_start = past[-1] if past else (sched[0] - window_ms)
        cur_reset = future[0] if future else (inst_start + window_ms)
        # Only scheduled periodic reset times are true resets (manual_resets define custom
        # schedules)
        if manual_resets:
            all_mr = sorted([T0 + m for m in manual_resets])
            past_mr = [r for r in all_mr if r <= tj]
            fut_mr = [r for r in all_mr if r > tj]
            inst_start = past_mr[-1] if past_mr else (T0 - 30 * DAY_MS)
            cur_reset = fut_mr[0] if fut_mr else float("inf")

        e_in_inst = tj - inst_start
        u_true = min(1.0, max(0.0, cum(e_in_inst)))
        u_obs = u_true
        if noise_pp:
            u_obs += rng.gauss(0.0, noise_pp / 100.0)
        u_obs = min(1.05, max(0.0, u_obs))
        if integer_pct:
            u_obs = round(min(max(u_obs, 0.0), 1.0), 2)
        if glitch_points and idx in glitch_points:
            u_obs = min(1.05, max(0.0, u_obs + glitch_points[idx]))
            if integer_pct:
                u_obs = round(min(max(u_obs, 0.0), 1.0), 2)

        wobble = (
            rng.uniform(-reset_ms_wobble_s, reset_ms_wobble_s) * 1000.0
            if reset_ms_wobble_s
            else 0.0
        )
        resets_val = (
            None if missing_resets else (cur_reset + wobble if math.isfinite(cur_reset) else None)
        )
        d_param = window_duration_override if window_duration_override is not None else window_ms

        for dup in range(duplicates_per_poll):
            st.write(
                f"acct-0|{kind}",
                tj + dup * 10,
                u_obs,
                resets_val if resets_val is not None else 0.0,
            )
        for a in range(1, extra_accounts + 1):
            # Idle secondary accounts (used rises 0.5% per hour at most) must never mix with acct-0
            idle_y = round(min(0.05, e_in_inst / (200 * HOUR_MS)), 2)
            st.write(f"acct-{a}|{kind}", tj, idle_y, resets_val if resets_val is not None else 0.0)

        samples = st.read(
            "acct-0|" + kind, tj, resets_val if resets_val is not None else 0.0, d_param
        )
        if shuffle_inputs:
            rng.shuffle(samples)
        est = estimate_quota_runout(
            samples,
            now_ms=tj,
            used_ratio=u_obs,
            resets_at_ms=resets_val,
            window_duration_ms=d_param,
            kind=kind,
            previously_flagged=prev_flag,
        )
        if est is not None and not est.depleted:
            prev_flag = est.will_exhaust_before_reset
        else:
            prev_flag = False

        t_reach_100 = _ground_truth_reach(cum, inst_start)
        win_end = cur_reset if math.isfinite(cur_reset) else float("inf")
        runs_out = t_reach_100 < win_end
        true_rem_s = max(0.0, (t_reach_100 - tj) / 1000.0) if math.isfinite(t_reach_100) else 1e12
        out.append(
            SimPoint(
                t=tj,
                u_true=u_true,
                raw_y=u_obs,
                est=est,
                inst_start=int(inst_start),
                cur_reset=cur_reset if math.isfinite(cur_reset) else None,
                t_reach_100=t_reach_100,
                true_runs_out=runs_out,
                true_remaining_s=true_rem_s,
                db_rows=st.row_count("acct-0|"),
            )
        )
    return out


# --- Scenario result accumulator for the printed backtest table
# ------------------------------------

_BACKTEST_ROWS: list[dict[str, Any]] = []


def _summarize(
    name: str,
    out: list[SimPoint],
    *,
    warm_ms: float = 0.0,
    extra: str = "",
) -> dict[str, Any]:
    nd = [o for o in out if o.est is not None and not o.est.depleted]
    fm = (nd[0].t - out[0].t) / MIN_MS if nd and out else None
    # Eligible truth-positive rows: true run-out before current reset, >30 min away from both
    # events, past warm-up (never grade extrapolation before warm-up gate).
    tp_el = [
        o
        for o in nd
        if o.t - out[0].t >= warm_ms
        and o.true_runs_out
        and o.true_remaining_s > 30 * 60
        and ((o.cur_reset - o.t) > 30 * MIN_MS if o.cur_reset is not None else True)
    ]
    # Handle unknown-reset rows (no o.cur_reset): grade truth when t_reach_100 - t > 30m
    if not any(o.cur_reset is not None for o in out):
        tp_el = [
            o
            for o in nd
            if o.t - out[0].t >= warm_ms and o.true_runs_out and o.true_remaining_s > 30 * 60
        ]
    errs = [
        abs(o.est.eta_seconds - o.true_remaining_s) / max(1.0, o.true_remaining_s)
        for o in tp_el
        if o.est is not None and o.est.eta_seconds is not None
    ]
    med_e = statistics.median(errs) if errs else None
    p90_e = sorted(errs)[min(len(errs) - 1, int(len(errs) * 0.9))] if errs else None
    will_ex = sum(1 for o in nd if o.est and o.est.will_exhaust_before_reset)
    surf = sum(1 for o in nd if o.est and o.est.surface)
    tp_recall_n = sum(1 for o in tp_el if o.est and o.est.will_exhaust_before_reset)
    row = dict(
        name=name,
        n_est=len(nd),
        first_min=round(fm) if fm is not None else None,
        med_rel_err=med_e,
        p90_rel_err=p90_e,
        will_ex=will_ex,
        surf=surf,
        tp_recall=f"{tp_recall_n}/{len(tp_el)}",
        extra=extra,
    )
    _BACKTEST_ROWS.append(row)
    return {
        "row": row,
        "tp_recall_n": tp_recall_n,
        "tp_el": tp_el,
        "med_e": med_e,
        "p90_e": p90_e,
        "nd": nd,
    }


# --- 1. Classifier & dedup tests ------------------------------------------------


def _limit(
    lid: str,
    *,
    window: str = "5 hour",
    label: str = "5 hour",
    unit: str = "percent",
    used: float | None = 0.4,
    shared: bool = True,
    tier: str = "",
    resets_ms: int | None = None,
    paid: bool = False,
    unlimited: bool = False,
) -> UsageLimit:
    return UsageLimit(
        id=lid,
        label=label,
        amount=UsageAmount(used_fraction=used, unit=unit),
        window=window,
        resets_at_ms=resets_ms,
        shared=shared,
        tier=tier,
        paid_fallback=paid,
        unlimited=unlimited,
    )


def test_classifier_real_subscription_shapes() -> None:
    now = T0 + HOUR_MS
    shapes = [
        (_limit("anthropic:5h", window="5 hour"), "5h", "5h", 5 * HOUR_MS),
        (_limit("anthropic:7d", window="7 day", label="7 day"), "weekly", "weekly", 7 * DAY_MS),
        (_limit("codex:5h", window="5h", label="5h limit"), "5h", "5h", 5 * HOUR_MS),
        (_limit("codex:weekly", window="7d", label="Weekly"), "weekly", "weekly", 7 * DAY_MS),
        (_limit("kimi:0", window="5h limit", label="5h limit"), "5h", "5h", 5 * HOUR_MS),
        (
            _limit("kimi:monthly-total", window="monthly", label="Monthly total"),
            "monthly",
            "monthly",
            30 * DAY_MS,
        ),
        (_limit("kimi:x", window="30d", label="30d"), "monthly", "monthly", 30 * DAY_MS),
        (_limit("zai:tokens:5hour", window="5 hour", unit="tokens"), "5h", "5h", 5 * HOUR_MS),
        (_limit("zai:tokens:7day", window="7 day", unit="tokens"), "weekly", "weekly", 7 * DAY_MS),
        (_limit("xai:credits:1w", window="weekly", label="Weekly"), "weekly", "weekly", 7 * DAY_MS),
        # Structured id fallback even when window is generic/rolling
        (_limit("meta:5h", window="rolling", label="rolling cap"), "5h", "5h", 5 * HOUR_MS),
        (_limit("vendor:window", window="rolling", label="5 hour"), "5h", "5h", 5 * HOUR_MS),
        (_limit("vendor:7h", window="rolling", label="7 hour"), "other", "dur:420m", 7 * HOUR_MS),
    ]
    for lim, kind, group, dur in shapes:
        if lim.id == "meta:5h":
            # 'meta:5h' id token carries 5h
            pass
        info = classify_limit_window(lim, now_ms=now)
        assert info is not None, lim
        assert info.kind == kind and info.group_key == group, (lim.id, info)
        if dur is not None:
            assert info.duration_ms == dur, (lim.id, info)


def test_classifier_excludes_non_subscription_and_subcaps() -> None:
    now = T0
    for lim in [
        _limit("openrouter:credits", window="lifetime", unit="usd"),
        _limit("radient:user-spend", window="monthly", unit="usd"),
        _limit("anthropic:extra", window="1 month", unit="usd", paid=True),
        _limit("x:unlim", window="5 hour", unlimited=True),
        _limit("anthropic:7d:opus", window="7 day", tier="opus"),
        _limit("openrouter:key", window="weekly", unit="usd"),
        _limit("openrouter:spend", window="monthly", unit="percent"),
        _limit("none", window="5 hour", used=None),
    ]:
        assert classify_limit_window(lim, now_ms=now) is None, lim.id


def test_representative_dedup_prefers_umbrella_and_stable_id() -> None:
    # Anthropic umbrella weekly vs more-burned Opus/Sonnet weekly caps; 5h percent pool vs 5h
    # requests pool.
    rep = UsageReport(
        provider="anthropic",
        limits=[
            _limit("anthropic:7d:opus", window="7 day", tier="opus", used=0.95),
            _limit("anthropic:7d", window="7 day", shared=True, used=0.42),
            _limit("req:5h", window="5 hour", unit="requests", shared=False, used=0.99),
            _limit("tok:5h", window="5 hour", unit="tokens", shared=True, used=0.55),
        ],
    )
    picked = select_representative_limits(rep, now_ms=T0)
    ids = [lim.id for lim, _ in picked]
    assert "anthropic:7d" in ids and "anthropic:7d:opus" not in ids
    assert "req:5h" not in ids
    assert len(ids) == len(set(ids))
    # Order stability: even if 5h pool crosses used% of another, same representative id stays.
    rep.limits = [
        _limit("a:pool", window="5 hour", unit="percent", used=0.3, shared=False),
        _limit("b:pool", window="5 hour", unit="percent", used=0.9, shared=False),
    ]
    p1 = [lim.id for lim, _ in select_representative_limits(rep, now_ms=T0)]
    rep.limits[0] = _limit("a:pool", window="5 hour", unit="percent", used=0.95, shared=False)
    rep.limits[1] = _limit("b:pool", window="5 hour", unit="percent", used=0.1, shared=False)
    p2 = [lim.id for lim, _ in select_representative_limits(rep, now_ms=T0)]
    assert p1 == p2 == ["a:pool"]


# --- 2. Typed serialization & cache round-trips
# ----------------------------------------------------


def test_estimate_serialization_and_validation() -> None:
    s = [(T0 + i * 10 * MIN_MS, 0.05 + i * 0.03) for i in range(1, 20)]
    est = estimate_quota_runout(
        s,
        now_ms=s[-1][0],
        used_ratio=s[-1][1],
        resets_at_ms=s[-1][0] + 4 * HOUR_MS,
        window_duration_ms=5 * HOUR_MS,
        kind="5h",
    )
    assert est is not None and est.will_exhaust_before_reset and est.surface
    assert est.window_key == "5h" and est.kind == "5h"
    assert valid_quota_runout(est.to_dict()) == est
    assert QuotaRunoutEstimate.from_dict(json.loads(json.dumps(est.to_dict()))) == est
    # Old payloads lacking quota_runout decode cleanly to None on UsageLimit.
    lim = _limit("anthropic:5h")
    lim.quota_runout = est
    rep = UsageReport(provider="anthropic", limits=[lim], fetched_at=s[-1][0])
    wire = report_to_dict(rep)
    assert wire["limits"][0]["quota_runout"]["surface"] is True
    assert "credential_ref" not in wire["limits"][0]["quota_runout"]
    decoded = report_from_dict(wire)
    assert decoded is not None and decoded.limits[0].quota_runout == est
    wire["limits"][0].pop("quota_runout")
    legacy = report_from_dict(wire)
    assert legacy is not None and legacy.limits[0].quota_runout is None

    base = est.to_dict()
    for bad in [
        {**base, "burn_per_hour": float("nan")},
        {**base, "burn_per_hour": -0.1},
        {**base, "will_exhaust_before_reset": 1},
        {**base, "used_ratio": "0.5"},
        {**base, "kind": "yearly"},
        {**base, "surface": True, "runout_at_ms": None},
        {**base, "depleted": True, "eta_seconds": 100},
        {**base, "as_of_ms": True},
        "not-a-dict",
        42,
    ]:
        assert valid_quota_runout(bad) is None, bad
    assert valid_quota_runout(None) is None


def test_usage_cache_store_roundtrip_persists_quota_runout(tmp_path: Path) -> None:
    db = tmp_path / "usage_cache.db"
    store = UsageCacheStore(db_path=db)
    s = [(T0 + i * 10 * MIN_MS, 0.05 + i * 0.03) for i in range(1, 20)]
    est = estimate_quota_runout(
        s,
        now_ms=T0 + 190 * MIN_MS,
        used_ratio=0.62,
        resets_at_ms=T0 + 200 * MIN_MS,
        window_duration_ms=5 * HOUR_MS,
        kind="5h",
    )
    assert est is not None
    lim = _limit("anthropic:5h", resets_ms=T0 + 200 * MIN_MS)
    lim.quota_runout = est
    rep = UsageReport(provider="anthropic", limits=[lim], fetched_at=T0 + 190 * MIN_MS)
    try:
        store.set("anthropic:all", "anthropic", [rep], expires_at_ms=T0 + 300 * MIN_MS)
        got = store.get("anthropic:all")
        assert got and got[0].limits[0].quota_runout is not None
        assert got[0].limits[0].quota_runout.window_key == "5h"
    finally:
        store.close()


# --- 3. SQLite sample store tests: throttle, dedup, pruning, index, isolation ---------------------


def test_sample_write_throttling_and_jump_bypass(tmp_path: Path) -> None:
    db = tmp_path / "spend_history.db"
    store_key = "k1|5h"
    r_at = T0 + 5 * HOUR_MS
    # First point writes
    assert qr._persist_samples([(store_key, r_at, T0, 0.10)], now_ms=T0, db_path=db) == 1
    # 15s later with tiny change (<2pp): throttled (dropped)
    assert (
        qr._persist_samples([(store_key, r_at, T0 + 15_000, 0.105)], now_ms=T0 + 15_000, db_path=db)
        == 0
    )
    # Duplicate exact timestamp never inserted
    assert qr._persist_samples([(store_key, r_at, T0, 0.12)], now_ms=T0 + 16_000, db_path=db) == 0
    # Out-of-order older sample never inserted on hot write path
    assert (
        qr._persist_samples([(store_key, r_at, T0 - 1000, 0.09)], now_ms=T0 + 17_000, db_path=db)
        == 0
    )
    # 15s later with >=2pp jump: written immediately despite <45s interval
    assert (
        qr._persist_samples([(store_key, r_at, T0 + 20_000, 0.13)], now_ms=T0 + 20_000, db_path=db)
        == 1
    )
    # 30s later, small change (<2pp) -> still throttled (<45s since last write at +20s)
    assert (
        qr._persist_samples([(store_key, r_at, T0 + 50_000, 0.135)], now_ms=T0 + 50_000, db_path=db)
        == 0
    )
    # >=45s since last write (now +66s > +20s + 45s): written
    assert (
        qr._persist_samples([(store_key, r_at, T0 + 66_000, 0.136)], now_ms=T0 + 66_000, db_path=db)
        == 1
    )
    # Relative-reset vendor wobble of +/-20s maps into the SAME instance bucket, not a new one
    assert (
        qr._persist_samples(
            [(store_key, r_at + 20_000, T0 + 70_000, 0.137)], now_ms=T0 + 70_000, db_path=db
        )
        == 0
    )

    conn = sqlite3.connect(str(db))
    n = conn.execute(
        "SELECT COUNT(*) FROM quota_samples WHERE window_key = ?", (store_key,)
    ).fetchone()[0]
    plan = conn.execute(
        "EXPLAIN QUERY PLAN SELECT observed_at_ms, used_ratio, resets_ms FROM quota_samples "
        "WHERE window_key = ? AND observed_at_ms BETWEEN ? AND ? ORDER BY observed_at_ms ASC",
        (store_key, T0, T0 + HOUR_MS),
    ).fetchall()
    conn.close()
    assert n == 3
    plan_text = " ".join(str(r) for r in plan)
    assert "SEARCH" in plan_text and "SCAN quota_samples" not in plan_text, plan
    assert "USE TEMP B-TREE" not in plan_text, plan


def test_retention_and_expired_instance_pruning(tmp_path: Path) -> None:
    db = tmp_path / "spend_history.db"
    store_key = "k-prune|5h"
    old_t = T0 - qr.QUOTA_RETENTION_MS - 2 * DAY_MS
    expired_reset = T0 - qr.STALE_INSTANCE_GRACE_MS - 2 * HOUR_MS
    # Seed old rows directly under distinct historical reset buckets
    _persist = qr._persist_samples
    # Insert old buckets (resets_at_ms in past -> bucket 0; use distinct past reset via direct
    # insert)
    conn = _open_history_db(db, 1.0)
    with conn:
        conn.executemany(
            "INSERT INTO quota_samples (window_key, resets_ms, observed_at_ms, used_ratio) "
            "VALUES (?, ?, ?, ?)",
            [
                (store_key, T0 - 10 * HOUR_MS, old_t, 0.5),
                (store_key, expired_reset, T0 - 30 * HOUR_MS, 0.8),
                (store_key, T0 + 2 * HOUR_MS, T0 - 2 * HOUR_MS, 0.2),
            ],
        )
    conn.close()
    qr._LAST_MAINTENANCE.clear()
    _persist([(store_key, T0 + 5 * HOUR_MS, T0, 0.25)], now_ms=T0, db_path=db)
    conn = sqlite3.connect(str(db))
    rows = conn.execute(
        "SELECT resets_ms, observed_at_ms FROM quota_samples WHERE window_key = ?", (store_key,)
    ).fetchall()
    conn.close()
    assert (T0 - 10 * HOUR_MS, old_t) not in rows
    assert all(r[0] != expired_reset for r in rows)
    assert any(abs(r[0] - (T0 + 5 * HOUR_MS)) < 1 for r in rows)
    # Unrelated window untouched
    other = "k-other|5h"
    conn = sqlite3.connect(str(db))
    with conn:
        conn.execute(
            "INSERT INTO quota_samples VALUES (?, ?, ?, ?)", (other, T0 - 10 * HOUR_MS, old_t, 0.4)
        )
    conn.close()
    qr._LAST_MAINTENANCE.clear()
    _persist([(store_key, T0 + 5 * HOUR_MS, T0 + 100_000, 0.30)], now_ms=T0 + 100_000, db_path=db)
    conn = sqlite3.connect(str(db))
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM quota_samples WHERE window_key = ?", (other,)
        ).fetchone()[0]
        == 1
    )
    conn.close()


def test_first_persist_runs_maintenance_even_when_monotonic_below_interval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Regression: time.monotonic() is boot uptime, so a missing _LAST_MAINTENANCE["t"]
    # defaulted to 0.0 skipped initial pruning on hosts booted <10min ago.
    db = tmp_path / "spend_history.db"
    store_key = "openai|5h|test-window"
    old_t = T0 - qr.QUOTA_RETENTION_MS - 2 * DAY_MS
    old_reset = T0 - 10 * HOUR_MS
    conn = _open_history_db(db, 1.0)
    with conn:
        conn.executemany(
            "INSERT INTO quota_samples (window_key, resets_ms, observed_at_ms, used_ratio) "
            "VALUES (?, ?, ?, ?)",
            [
                (store_key, old_reset, old_t, 0.5),
                (store_key, T0 + 2 * HOUR_MS, T0 - 2 * HOUR_MS, 0.2),
            ],
        )
    conn.close()
    qr._LAST_MAINTENANCE.clear()
    now_s = 120.0
    monkeypatch.setattr(qr.time, "monotonic", lambda: now_s)
    try:
        assert (
            qr._persist_samples([(store_key, T0 + 5 * HOUR_MS, T0, 0.25)], now_ms=T0, db_path=db)
            == 1
        )
        conn = sqlite3.connect(str(db))
        rows = conn.execute(
            "SELECT resets_ms, observed_at_ms FROM quota_samples WHERE window_key = ?",
            (store_key,),
        ).fetchall()
        assert (old_reset, old_t) not in rows
        assert (T0 + 2 * HOUR_MS, T0 - 2 * HOUR_MS) in rows
        assert (T0 + 5 * HOUR_MS, T0) in rows
        # Seed another expired row after the first run to detect an unwanted second maintenance.
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO quota_samples "
                "(window_key, resets_ms, observed_at_ms, used_ratio) "
                "VALUES (?, ?, ?, ?)",
                (store_key, old_reset, old_t, 0.5),
            )
        conn.close()

        now_s = 120.0 + 100.0
        assert (
            qr._persist_samples(
                [(store_key, T0 + 5 * HOUR_MS, T0 + 100_000, 0.30)],
                now_ms=T0 + 100_000,
                db_path=db,
            )
            == 1
        )
        conn = sqlite3.connect(str(db))
        rows_after = conn.execute(
            "SELECT resets_ms, observed_at_ms FROM quota_samples WHERE window_key = ?",
            (store_key,),
        ).fetchall()
        conn.close()
        assert (old_reset, old_t) in rows_after
        assert (T0 + 5 * HOUR_MS, T0) in rows_after
        assert (T0 + 5 * HOUR_MS, T0 + 100_000) in rows_after
    finally:
        qr._LAST_MAINTENANCE.clear()


def test_history_db_shared_with_spend_run_rate_and_fail_open(tmp_path: Path) -> None:
    db = tmp_path / "spend_history.db"
    # Pre-existing anchors/balances schema created by spend_run_rate opener
    conn = _open_history_db(db, 1.0)
    with conn:
        conn.execute(
            "INSERT INTO balances (series_key, t_ms, bal_usd) VALUES (?, ?, ?)",
            ("series1", T0, 12.5),
        )
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    conn.close()
    assert {"anchors", "balances", "quota_samples"} <= tables

    # attach_quota_runout writes into same DB without disturbing balances
    s_now = T0
    lim = _limit("anthropic:5h", resets_ms=T0 + 5 * HOUR_MS, used=0.5)
    rep = UsageReport(provider="anthropic", limits=[lim], fetched_at=s_now, credential_ref="cred-A")
    out = attach_quota_runout([rep], now_ms=s_now, db_path=db)
    assert out[0] is not None
    conn = sqlite3.connect(str(db))
    assert (
        conn.execute("SELECT bal_usd FROM balances WHERE series_key = 'series1'").fetchone()[0]
        == 12.5
    )
    conn.close()

    # Unwritable / broken DB path fails open cleanly and never raises or breaks fetch
    bad_db = tmp_path / "not_a_dir" / "file"
    bad_db.parent.write_text("plain file, not directory")
    out_bad = attach_quota_runout([rep], now_ms=s_now + 60_000, db_path=bad_db)
    assert len(out_bad) == 1  # fail-open returns reports intact
    # Default history path honours LOCAL_OPERATOR_CONFIG_DIR, never real HOME
    assert default_spend_history_path().name == "spend_history.db"


def test_multi_account_isolation_in_sqlite_and_no_credential_leak(tmp_path: Path) -> None:
    db = tmp_path / "spend_history.db"
    now0 = T0
    # Two OAuth accounts on the SAME provider (anthropic): A burning fast (3h to empty), B idle.
    final_a: UsageReport | None = None
    final_b: UsageReport | None = None
    for k in range(0, 45):
        now = now0 + k * 5 * MIN_MS
        ua = min(0.99, k * 5 * MIN_MS / (3.0 * HOUR_MS))
        ub = 0.02 + 0.0002 * k
        lim_a = _limit("anthropic:5h", resets_ms=now0 + 5 * HOUR_MS, used=ua)
        lim_b = _limit("anthropic:5h", resets_ms=now0 + 5 * HOUR_MS, used=ub)
        ra = UsageReport(
            provider="anthropic", limits=[lim_a], fetched_at=now, credential_ref="oauth-acct-A-ref"
        )
        rb = UsageReport(
            provider="anthropic", limits=[lim_b], fetched_at=now, credential_ref="oauth-acct-B-ref"
        )
        ra_out, rb_out = attach_quota_runout([ra, rb], now_ms=now, db_path=db)
        if k == 44:
            final_a, final_b = ra_out, rb_out

    assert final_a is not None and final_b is not None
    assert (
        final_a.limits[0].quota_runout is not None
        and final_a.limits[0].quota_runout.will_exhaust_before_reset
    )
    b_est = final_b.limits[0].quota_runout
    assert b_est is None or (not b_est.will_exhaust_before_reset and not b_est.surface)

    conn = sqlite3.connect(str(db))
    keys = [r[0] for r in conn.execute("SELECT DISTINCT window_key FROM quota_samples").fetchall()]
    conn.close()
    assert len(keys) == 2, keys
    assert all("oauth-acct-A" not in k and "oauth-acct-B" not in k for k in keys)
    # Phone projection never leaks raw credential_ref inside quota_runout or serializes PII scope
    # keys
    lim = final_a.limits[0]
    proj = _phone_usage_projection([final_a])[0]
    qjson = json.dumps(proj["limits"][0]["quota_runout"])
    assert "oauth-acct-A" not in qjson and lim.quota_runout is not None
    assert proj["limits"][0]["quota_runout"]["window_key"] == "5h"


# --- 4. Pure estimator edge cases & cached refresh rules
# -------------------------------------------


def test_weekly_quantized_refresh_inside_confidence_ramp() -> None:
    samples = [(T0 - h * HOUR_MS, 0.04) for h in range(48, 0, -1)]
    previous: float | None = None
    for minute in range(0, 721, 5):
        now = T0 + minute * MIN_MS
        used = round(0.04 + 0.025 * minute / 60, 2)
        samples.append((now, used))
        # Check every bucket phase once the recent window is fully active.
        if minute < 300:
            continue
        est = estimate_quota_runout(
            samples,
            now_ms=now,
            used_ratio=used,
            window_duration_ms=7 * DAY_MS,
            resets_at_ms=T0 + 110 * HOUR_MS,
        )
        assert est is not None and est.surface and est.eta_seconds is not None
        if previous is not None:
            assert est.eta_seconds == pytest.approx(previous, rel=0.05), minute
        previous = est.eta_seconds


def test_weekly_quantized_refresh_keeps_hourly_session_continuous() -> None:
    samples = [(T0 - h * HOUR_MS, 0.0) for h in (28, 18, 9)]
    samples.extend(
        (T0 - m * MIN_MS, u) for m, u in ((150, 0.06), (115, 0.09), (75, 0.12), (58, 0.14))
    )
    # Five-minute refreshes move bucket medians across the one-hour mark.
    for minute in range(0, 181, 5):
        now = T0 + minute * MIN_MS
        used = round(0.18 + 0.05 * minute / 60, 2)
        samples.append((now, used))
        est = estimate_quota_runout(
            samples,
            now_ms=now,
            used_ratio=used,
            window_duration_ms=7 * DAY_MS,
            resets_at_ms=T0 + 160 * HOUR_MS,
            anchor_instance_to_reset=False,
        )
        assert est is not None and est.surface
        assert est.burn_per_hour == pytest.approx(0.05, rel=0.15)


def test_weekly_acceleration_after_idle_and_cache_countdown() -> None:
    # A rolling reset during idle can leave zero rows many hours before
    # first use. Neither those nor the old diurnal slope describe this session.
    samples = [(T0 - h * HOUR_MS, 0.0) for h in (30, 26, 20, 16, 9)]
    samples.extend(
        (T0 - m * MIN_MS, u)
        for m, u in ((150, 0.06), (110, 0.09), (75, 0.12), (45, 0.14), (0, 0.18))
    )
    reset = T0 + 160 * HOUR_MS
    est = estimate_quota_runout(
        samples,
        now_ms=T0,
        used_ratio=0.18,
        window_duration_ms=7 * DAY_MS,
        resets_at_ms=reset,
        anchor_instance_to_reset=False,
    )
    assert est is not None and est.surface
    assert est.burn_per_hour == pytest.approx(0.12 / 2.5)
    assert est.eta_seconds == pytest.approx(0.82 / 0.048 * 3600)
    lim = _limit("openai:7d", resets_ms=reset, window="7 day", label="7 day", used=0.18)
    lim.quota_runout = est
    report = UsageReport(provider="openai", limits=[lim], fetched_at=T0)
    cached = refresh_cached_estimates([report], now_ms=T0 + MIN_MS)[0].limits[0].quota_runout
    assert cached is not None and cached.surface
    assert est.eta_seconds is not None
    assert cached.eta_seconds == pytest.approx(est.eta_seconds - 60)


@pytest.mark.parametrize(
    "levels",
    [
        [0.04, 0.08, 0.12],  # sparse
        [0.04, 0.04, 0.15, 0.15, 0.15],  # one jump, then idle
        [0.04, 0.09, 0.14, 0.14, 0.14],  # stalled after a sprint
        [0.04, 0.08, 0.12, 0.16, 0.01, 0.05],  # reset
    ],
)
def test_weekly_recent_burn_requires_sustained_evidence(levels: list[float]) -> None:
    samples = [(T0 + i * 30 * MIN_MS, u) for i, u in enumerate(levels)]
    assert (
        estimate_quota_runout(
            samples,
            now_ms=samples[-1][0],
            used_ratio=levels[-1],
            resets_at_ms=T0 + 7 * DAY_MS,
            window_duration_ms=7 * DAY_MS,
        )
        is None
    )


def test_signal_gates_suppress_small_sample_and_plateau() -> None:
    base: dict[str, Any] = dict(
        now_ms=T0 + 120 * MIN_MS,
        resets_at_ms=T0 + 5 * HOUR_MS,
        window_duration_ms=5 * HOUR_MS,
        kind="5h",
    )
    # 1 point
    assert (
        estimate_quota_runout(
            [(T0, 0.05)],
            now_ms=T0,
            used_ratio=0.05,
            resets_at_ms=T0 + 5 * HOUR_MS,
            window_duration_ms=5 * HOUR_MS,
        )
        is None
    )
    # 2 points 1h apart
    s2 = [(T0, 0.1), (T0 + HOUR_MS, 0.5)]
    assert estimate_quota_runout(s2, used_ratio=0.5, **base) is None
    # Tiny total consumed (0.2% -> 1.8% < 3%)
    s_tiny = [
        (T0 + i * 30 * MIN_MS, 0.002 + i * 0.004) for i in range(5)
    ]  # 0.2% -> 1.8% (<3% gate)
    assert estimate_quota_runout(s_tiny, used_ratio=s_tiny[-1][1], **base) is None
    # Large span but delta < 3pp (0.3% -> 2.2% and 40% plateau +-0.4pp noise)
    rng = random.Random(42)
    plateau = [(T0 + i * 10 * MIN_MS, 0.4 + rng.gauss(0, 0.004)) for i in range(13)]
    assert estimate_quota_runout(plateau, used_ratio=plateau[-1][1], **base) is None
    flat_tiny = [(T0 + i * 20 * MIN_MS, 0.004 + i * 0.003) for i in range(7)]
    assert estimate_quota_runout(flat_tiny, used_ratio=flat_tiny[-1][1], **base) is None


def test_sawtooth_reset_never_crosses_boundary_or_negative() -> None:
    # 80% used in old instance, then reset to 3% -> brand new instance with too few new points ->
    # None or conservative, never negative.
    pts = [(T0 + i * 15 * MIN_MS, 0.20 + i * 0.05) for i in range(13)]  # 0.2 -> 0.8 peak
    pts += [
        (T0 + 13 * 15 * MIN_MS, 0.03),
        (T0 + 14 * 15 * MIN_MS, 0.03),
        (T0 + 15 * 15 * MIN_MS, 0.031),
    ]
    est = estimate_quota_runout(
        pts,
        now_ms=T0 + 15 * 15 * MIN_MS,
        used_ratio=0.031,
        resets_at_ms=T0 + 8 * HOUR_MS,
        window_duration_ms=5 * HOUR_MS,
        kind="5h",
    )
    assert est is None or (est.burn_per_hour >= 0.0 and not est.will_exhaust_before_reset)


def test_depleted_stale_future_and_unknown_reset_semantics() -> None:
    s = [(T0 + i * 15 * MIN_MS, min(1.0, i * 0.06)) for i in range(1, 18)]
    dep = estimate_quota_runout(
        s,
        now_ms=s[-1][0],
        used_ratio=1.0,
        resets_at_ms=s[-1][0] + HOUR_MS,
        window_duration_ms=5 * HOUR_MS,
        kind="5h",
    )
    assert dep is not None and dep.depleted and not dep.surface and dep.eta_seconds is None

    # Stale samples 3h old on a 5h window -> suppressed
    stale = [(T0 + i * 10 * MIN_MS, 0.05 + i * 0.015) for i in range(1, 20)]
    assert (
        estimate_quota_runout(
            stale,
            now_ms=stale[-1][0] + 3 * HOUR_MS,
            used_ratio=stale[-1][1],
            resets_at_ms=T0 + 8 * HOUR_MS,
            window_duration_ms=5 * HOUR_MS,
            kind="5h",
        )
        is None
    )

    # Missing resets_ms: never claims before-reset even on explosive burn
    fast = [(T0 + i * 10 * MIN_MS, 0.05 + i * 0.08) for i in range(1, 12)]
    e_nr = estimate_quota_runout(
        fast,
        now_ms=fast[-1][0],
        used_ratio=fast[-1][1],
        resets_at_ms=None,
        window_duration_ms=5 * HOUR_MS,
        kind="5h",
    )
    assert e_nr is not None and e_nr.eta_seconds is not None
    assert (
        e_nr.will_exhaust_before_reset is False
        and e_nr.surface is False
        and e_nr.time_until_reset_seconds is None
    )


def test_refresh_cached_estimates_clock_and_reset_invariants() -> None:
    now0 = T0 + 10 * HOUR_MS
    lim = _limit("anthropic:5h", resets_ms=now0 + 2 * HOUR_MS, used=0.8)
    est = estimate_quota_runout(
        [(now0 - i * 5 * MIN_MS, 0.8 - i * 0.02) for i in range(1, 15)][::-1],
        now_ms=now0,
        used_ratio=0.8,
        resets_at_ms=now0 + 2 * HOUR_MS,
        window_duration_ms=5 * HOUR_MS,
        kind="5h",
    )
    assert est is not None and est.surface
    lim.quota_runout = est
    rep = UsageReport(provider="anthropic", limits=[lim], fetched_at=now0)
    r1 = refresh_cached_estimates([rep], now_ms=now0 + 10 * MIN_MS)[0].limits[0].quota_runout
    r2 = refresh_cached_estimates([rep], now_ms=now0 + 20 * MIN_MS)[0].limits[0].quota_runout
    assert r1 is not None and r2 is not None
    assert (
        r1.runout_at_ms == r2.runout_at_ms == est.runout_at_ms
    )  # never recompute burn from cache!
    assert (
        r2.eta_seconds is not None
        and r1.eta_seconds is not None
        and r2.eta_seconds < r1.eta_seconds
    )
    assert r2.time_until_reset_seconds == (now0 + 2 * HOUR_MS - (now0 + 20 * MIN_MS)) / 1000.0

    # After window reset time passes: never keep claiming before-reset
    r_after_reset = (
        refresh_cached_estimates([rep], now_ms=now0 + 2 * HOUR_MS + 1_000)[0].limits[0].quota_runout
    )
    assert r_after_reset is not None and not r_after_reset.will_exhaust_before_reset
    assert not r_after_reset.surface and r_after_reset.time_until_reset_seconds is None

    # Stale cached estimate -> suppressed
    r_stale = (
        refresh_cached_estimates([rep], now_ms=now0 + MAX_ESTIMATE_AGE_MS + 1)[0]
        .limits[0]
        .quota_runout
    )
    assert r_stale is None or not r_stale.surface

    # Unavailable / credential_invalid report -> suppressed
    rep.usage_unavailable = True
    r_unavail = refresh_cached_estimates([rep], now_ms=now0 + 5 * MIN_MS)[0].limits[0].quota_runout
    assert r_unavail is not None and not r_unavail.surface


# --- 5. Deterministic POC backtest scenario families (>= 25)
# ---------------------------------------


W5 = 5 * HOUR_MS
W7 = 7 * DAY_MS
W30 = 30 * DAY_MS


def test_poc_01_weekly_day3_clean() -> None:
    out = simulate(
        1,
        _lin(1 / 72.0),
        window_ms=W7,
        kind="weekly",
        dur_ms=3.1 * DAY_MS,
        poll_s=600,
        integer_pct=False,
    )
    s = _summarize("01 weekly day3 clean", out, warm_ms=4 * HOUR_MS)
    assert s["med_e"] <= 0.05 and s["p90_e"] <= 0.10
    assert s["tp_recall_n"] / max(1, len(s["tp_el"])) >= 0.95
    # Non-risk windows on weekly never run out: zero negative slopes
    assert all(o.est.burn_per_hour > 0 for o in s["nd"])


def test_poc_02_weekly_day3_noise_int_wobble() -> None:
    out = simulate(
        2,
        _lin(1 / 72.0),
        window_ms=W7,
        kind="weekly",
        dur_ms=3.1 * DAY_MS,
        poll_s=600,
        noise_pp=0.6,
        step_jitter_s=45,
        reset_ms_wobble_s=25,
    )
    s = _summarize("02 weekly day3 noise+int% wobble", out, warm_ms=4 * HOUR_MS)
    assert s["med_e"] <= 0.20 and s["p90_e"] <= 0.25
    assert s["tp_recall_n"] / max(1, len(s["tp_el"])) >= 0.90


def test_poc_03_5h_linear_3_5h() -> None:
    out = simulate(
        3, _lin(1 / 3.5), window_ms=W5, kind="5h", dur_ms=3.6 * HOUR_MS, poll_s=120, noise_pp=0.3
    )
    s = _summarize("03 5h linear exhaust 3.5h", out, warm_ms=30 * MIN_MS)
    assert s["med_e"] <= 0.05
    assert s["tp_recall_n"] / max(1, len(s["tp_el"])) >= 0.95


def test_poc_04_5h_staircase_3_5h() -> None:
    p35 = _pulse(15 * MIN_MS, 20 * MIN_MS, 0.25 / 2.625)
    out = simulate(4, p35, window_ms=W5, kind="5h", dur_ms=3.6 * HOUR_MS, poll_s=120, noise_pp=0.3)
    s = _summarize("04 5h staircase exhaust ~3.5h", out, warm_ms=30 * MIN_MS)
    assert s["med_e"] <= 0.15
    assert s["tp_recall_n"] / max(1, len(s["tp_el"])) >= 0.90


def test_poc_05_5h_exhaust_6h_must_not_flag() -> None:
    out = simulate(
        5, _lin(1 / 6.0), window_ms=W5, kind="5h", dur_ms=5 * HOUR_MS, poll_s=120, noise_pp=0.4
    )
    s = _summarize("05 5h exhaust 6h (resets first)", out)
    assert s["row"]["will_ex"] == 0 and s["row"]["surf"] == 0


def test_poc_06_weekly_14d_slow_must_not_flag() -> None:
    out = simulate(
        6,
        _lin(1 / (14 * 24)),
        window_ms=W7,
        kind="weekly",
        dur_ms=7 * DAY_MS,
        poll_s=1800,
        noise_pp=0.2,
    )
    s = _summarize("06 weekly 14d slow (resets first)", out)
    assert s["row"]["surf"] == 0 and s["row"]["will_ex"] == 0


@pytest.mark.parametrize("pct", [45, 60, 80])
def test_poc_07_weekly_duty_cycle_no_onscreen_fp(pct: int) -> None:
    out = simulate(
        70 + pct,
        _pulse(8 * HOUR_MS, 24 * HOUR_MS, pct / 700.0),
        window_ms=W7,
        kind="weekly",
        dur_ms=7 * DAY_MS,
        poll_s=1800,
        noise_pp=0.2,
    )
    s = _summarize(f"07 weekly daily {pct}%/wk cycle", out)
    assert s["row"]["surf"] == 0  # zero on-screen text on sub-100% weekly duty cycles


def test_poc_08_weekly_day8_burn_no_onscreen_fp() -> None:
    out = simulate(
        8,
        _lin(1 / (8 * 24)),
        window_ms=W7,
        kind="weekly",
        dur_ms=7 * DAY_MS,
        poll_s=600,
        noise_pp=0.3,
    )
    s = _summarize("08 weekly day8 burn (no FP)", out)
    assert s["row"]["surf"] == 0 and s["row"]["will_ex"] / max(1, s["row"]["n_est"]) < 0.01


def test_poc_09_weekly_day1_emergency_burnout() -> None:
    out = simulate(
        74,
        _lin(1 / 20.0),
        window_ms=W7,
        kind="weekly",
        dur_ms=22 * HOUR_MS,
        poll_s=600,
        noise_pp=0.2,
    )
    s = _summarize("09 weekly day1 emergency (exh 20h)", out, warm_ms=4 * HOUR_MS)
    surf_recall = sum(
        1
        for o in s["nd"]
        if o.est.surface
        and o.t - out[0].t >= 4 * HOUR_MS
        and o.true_runs_out
        and o.true_remaining_s > 30 * 60
    )
    tp_count = sum(
        1
        for o in s["nd"]
        if o.t - out[0].t >= 4 * HOUR_MS and o.true_runs_out and o.true_remaining_s > 30 * 60
    )
    assert surf_recall / max(1, tp_count) >= 0.95
    assert s["med_e"] is not None and s["med_e"] <= 0.05


def test_poc_10_bursty_weekly_long_idle_gaps() -> None:
    p_wk = _pulse(8 * HOUR_MS, 24 * HOUR_MS, 8.0 / 24.0)  # 33%/day -> true run-out ~day 3
    out = simulate(
        7,
        p_wk,
        window_ms=W7,
        kind="weekly",
        dur_ms=3.3 * DAY_MS,
        poll_s=600,
        noise_pp=0.3,
        offline_intervals=[(26 * HOUR_MS, 31 * HOUR_MS), (45 * HOUR_MS, 52 * HOUR_MS)],
    )
    s = _summarize("10 weekly bursts + 5-7h offline gaps", out, warm_ms=12 * HOUR_MS, extra="")
    abs_h = (
        statistics.median(
            [abs(o.est.eta_seconds - o.true_remaining_s) / HOUR_MS for o in s["tp_el"] if o.est]
        )
        if s["tp_el"]
        else None
    )
    _BACKTEST_ROWS[-1]["extra"] = f"med_abs_err={abs_h:.1f}h" if abs_h is not None else ""
    assert all(o.est.eta_seconds > 0 for o in s["nd"])
    assert s["tp_recall_n"] / max(1, len(s["tp_el"])) >= 0.85


def test_poc_11_5h_burn_across_1h_offline_gap() -> None:
    out = simulate(
        9,
        _lin(1 / 3.5),
        window_ms=W5,
        kind="5h",
        dur_ms=3.5 * HOUR_MS,
        poll_s=120,
        offline_intervals=[(1.0 * HOUR_MS, 2.0 * HOUR_MS)],
        noise_pp=0.3,
    )
    s = _summarize("11 5h burn across 1h offline gap", out, warm_ms=30 * MIN_MS)
    assert s["med_e"] is not None and s["med_e"] <= 0.15
    assert s["tp_recall_n"] / max(1, len(s["tp_el"])) >= 0.85


def test_poc_12_5h_idle_2_5h_then_sudden_burst() -> None:
    late = _late_start_cum(2.5 * HOUR_MS, 2.0)
    out = simulate(
        41, late, window_ms=W5, kind="5h", dur_ms=4.6 * HOUR_MS, poll_s=180, noise_pp=0.3
    )
    pre_fp = sum(1 for o in out if o.t < T0 + 2.5 * HOUR_MS and o.est and o.est.surface)
    post = [
        o
        for o in out
        if o.est
        and not o.est.depleted
        and o.t - T0 >= 2.5 * HOUR_MS + 40 * MIN_MS
        and o.true_remaining_s > 15 * 60
    ]
    post_hit = sum(1 for o in post if o.est and o.est.will_exhaust_before_reset)
    errs = [
        abs(o.est.eta_seconds - o.true_remaining_s) / o.true_remaining_s
        for o in post
        if o.est is not None and o.est.eta_seconds is not None
    ]
    med_post = statistics.median(errs) if errs else None
    _summarize(
        "12 5h idle 2.5h then burst exh 4.5h",
        out,
        extra=f"preFP={pre_fp} post_medE={med_post and round(med_post * 100, 1)}%",
    )
    assert pre_fp == 0
    assert post and post_hit / len(post) >= 0.8


def test_poc_13_sawtooth_16_repeated_5h_resets() -> None:
    # 16 reset boundaries every 5h; even instances slow (1/14h -> 35% peak), odd instances heavy
    # (1/3.2h -> exhausts at 3.2h < 5h reset).
    resets = tuple(HOUR_MS * 5 + k * W5 for k in range(17))
    rng = random.Random(8)
    st = _ThrottleSimStore()
    prev_flag = False
    post25_est = 0
    neg_burn = 0
    slow_will_ex = 0
    slow_cnt = 0
    heavy_errs: list[float] = []
    heavy_flags = 0
    heavy_n = 0
    for t in range(int(T0), int(T0 + 16 * W5), int(3 * MIN_MS)):
        all_r = [T0 + r for r in resets if r <= t]
        inst_start = all_r[-1] if all_r else (T0 - W5)
        cur_reset = T0 + next((r for r in resets if T0 + r > t), 17 * W5)
        # Determine cycle index cleanly from elapsed hours since T0-5h
        cyc = int(((t - T0) // W5))  # 0..15 inside our 16 windows starting at T0
        inst_start = T0 + cyc * W5
        cur_reset = inst_start + W5
        e = t - inst_start
        rate = (1 / 3.2) if (cyc % 2 == 1) else (1 / 14.0)
        y = min(1.0, rate * (e / HOUR_MS))
        obs = round(min(1.0, max(0.0, y + rng.gauss(0, 0.003))), 2)
        st.write("saw|5h", t, obs, cur_reset)
        samp = st.read("saw|5h", t, cur_reset, W5)
        est = estimate_quota_runout(
            samp,
            now_ms=t,
            used_ratio=obs,
            resets_at_ms=cur_reset,
            window_duration_ms=W5,
            kind="5h",
            previously_flagged=prev_flag,
        )
        prev_flag = (
            bool(est.will_exhaust_before_reset) if (est is not None and not est.depleted) else False
        )
        in_min = e / MIN_MS
        if in_min < 25 and est is not None:
            post25_est += 1
        if est is not None and est.burn_per_hour < 0:
            neg_burn += 1
        if est is not None and not est.depleted and rate == (1 / 14.0) and in_min >= 50:
            slow_cnt += 1
            if est.will_exhaust_before_reset:
                slow_will_ex += 1
        if est is not None and not est.depleted and rate == (1 / 3.2) and in_min >= 50 and y < 0.95:
            heavy_n += 1
            if est.eta_seconds is not None:
                heavy_errs.append(
                    abs(est.eta_seconds - (1.0 - y) / rate * 3600.0) / ((1.0 - y) / rate * 3600.0)
                )
            if est.will_exhaust_before_reset:
                heavy_flags += 1
    med_heavy = statistics.median(heavy_errs) if heavy_errs else None
    _BACKTEST_ROWS.append(
        dict(
            name="13 sawtooth 16x alternating 5h resets",
            n_est=post25_est + heavy_n,
            first_min=None,
            med_rel_err=med_heavy,
            p90_rel_err=None,
            will_ex=heavy_flags,
            surf=slow_will_ex,
            tp_recall=f"{heavy_flags}/{heavy_n}",
            extra=f"post25={post25_est} neg={neg_burn} slowFP={slow_will_ex}/{slow_cnt}",
        )
    )
    assert post25_est == 0 and neg_burn == 0
    assert slow_will_ex == 0
    assert med_heavy is not None and med_heavy <= 0.05
    assert heavy_n > 0 and heavy_flags / heavy_n >= 0.9


def test_poc_14_vendor_upward_spikes_and_downward_dips() -> None:
    clean = _lin(0.12)  # 12%/h on 5h window -> exhausts in 8.3h, NEVER before 5h reset
    up = simulate(
        51,
        clean,
        window_ms=W5,
        kind="5h",
        dur_ms=4.9 * HOUR_MS,
        poll_s=300,
        noise_pp=0.3,
        glitch_points={20: 0.30, 41: 0.35},
    )
    dn = simulate(
        52,
        clean,
        window_ms=W5,
        kind="5h",
        dur_ms=4.9 * HOUR_MS,
        poll_s=300,
        noise_pp=0.3,
        glitch_points={35: -0.20, 52: -0.20},
    )
    up_fp = sum(1 for o in up if o.est and o.est.will_exhaust_before_reset)
    up_n = sum(1 for o in up if o.est)
    su = _summarize("14a vendor +30pp spikes (no FP)", up, extra=f"will_ex FP {up_fp}/{up_n}")
    sd = _summarize("14b vendor -20pp dips (no FP)", dn)
    assert su["row"]["will_ex"] <= 3
    assert sd["row"]["will_ex"] <= 3
    assert su["row"]["surf"] <= 3 and sd["row"]["surf"] <= 3


def test_poc_15_fast_polls_and_10x_duplicates_real_sqlite(tmp_path: Path) -> None:
    db = tmp_path / "spend_history.db"
    reset_at = T0 + W5
    count_reports = 0
    last_out = None
    # Poll every 30s for 2h, submitting 10 identical duplicate reports per poll in one batch
    for k in range(1, 241):
        now = T0 + k * 30_000
        u = (now - T0) / (3.5 * HOUR_MS)
        reps = [
            UsageReport(
                provider="anthropic",
                limits=[_limit("anthropic:5h", resets_ms=reset_at, used=u)],
                fetched_at=now,
                credential_ref="acct-fast-poll",
            )
            for _ in range(10)
        ]
        last_out = attach_quota_runout(reps, now_ms=now, db_path=db)[0]
        count_reports += 10
    conn = sqlite3.connect(str(db))
    rows = conn.execute("SELECT COUNT(*) FROM quota_samples").fetchone()[0]
    conn.close()
    # 240 polls * 10 duplicates = 2400 observations -> 45s throttle must store <= 160 rows!
    assert rows <= 165, (rows, count_reports)
    assert last_out is not None and last_out.limits[0].quota_runout is not None
    est = last_out.limits[0].quota_runout
    assert est.will_exhaust_before_reset
    true_rem_s = (1.0 - (2 * HOUR_MS) / (3.5 * HOUR_MS)) / (1 / 3.5) * 3600.0
    assert est.eta_seconds is not None
    rel_err = abs(est.eta_seconds - true_rem_s) / true_rem_s
    _BACKTEST_ROWS.append(
        dict(
            name="15 15-30s polls x10 duplicates (SQLite)",
            n_est=rows,
            first_min=None,
            med_rel_err=rel_err,
            p90_rel_err=None,
            will_ex=1,
            surf=int(est.surface),
            tp_recall="1/1",
            extra=f"db_rows={rows} vs {count_reports} polls",
        )
    )
    assert rel_err <= 0.05


def test_poc_16_missing_resets_ms_semantics() -> None:
    a = simulate(
        15,
        _lin(1 / 3.5),
        window_ms=W5,
        kind="5h",
        dur_ms=3.2 * HOUR_MS,
        poll_s=300,
        missing_resets=True,
        noise_pp=0.4,
    )
    sa = _summarize("16a missing resets 5h heavy", a, warm_ms=20 * MIN_MS)
    b = simulate(
        14,
        _lin(1 / 72.0),
        window_ms=W7,
        kind="weekly",
        dur_ms=3 * DAY_MS,
        poll_s=600,
        missing_resets=True,
        noise_pp=0.4,
    )
    sb = _summarize("16b missing resets weekly heavy", b, warm_ms=4 * HOUR_MS)
    c = simulate(
        16,
        _lin(1 / (20 * 24.0)),
        window_ms=W7,
        kind="weekly",
        dur_ms=5 * DAY_MS,
        poll_s=600,
        missing_resets=True,
        noise_pp=0.3,
    )
    sc = _summarize("16c missing resets weekly slow", c)
    for o in a + b + c:
        if o.est is not None:
            assert (
                o.est.will_exhaust_before_reset is False
            )  # NEVER claim before reset without a reset time
            assert o.est.time_until_reset_seconds is None
    assert (
        sa["row"]["surf"] == 0
    )  # 5h window without reset: non-committal ETA kept structured, not painted
    assert sa["med_e"] is not None and sa["med_e"] <= 0.10
    assert (
        sb["row"]["surf"] == sb["row"]["n_est"] and sb["row"]["surf"] > 100
    )  # long-window non-committal hint
    assert sb["med_e"] is not None and sb["med_e"] <= 0.10
    assert sc["row"]["surf"] == 0


def test_poc_17_unknown_duration_known_reset() -> None:
    # window_duration_ms=None, resets_at_ms known (day 10), run-out day 3 -> monotonic fit + known
    # reset works
    simulate(
        14,
        _lin(1 / (3 * 24)),
        window_ms=W30,
        kind="other",
        dur_ms=3.2 * DAY_MS,
        poll_s=900,
        noise_pp=0.4,
        window_duration_override=None,
    )
    # window_duration_override=None in simulate defaults to window_ms (W30); pass explicit
    # window_ms W30 but call estimator directly for None:
    st = _ThrottleSimStore()
    errs = []
    hits = n_el = 0
    for i in range(1, 360):
        t = T0 + i * 15 * MIN_MS
        u = min(1.0, (t - T0) / (3 * DAY_MS)) + random.Random(i).gauss(0, 0.004)
        u = round(min(max(u, 0.0), 1.0), 2)
        st.write(
            "unk|other", t, u, 0
        )  # instance bucket 0 in test store only for reads? Use explicit resets below
        # Write with known reset bucket so read finds them:
        st.tables["unk|other"].pop()  # replace cleanly via explicit write API
        st.write("unk|other", t, u, T0 + 10 * DAY_MS)
        est = estimate_quota_runout(
            st.read("unk|other", t, T0 + 10 * DAY_MS, None),
            now_ms=t,
            used_ratio=u,
            resets_at_ms=T0 + 10 * DAY_MS,
            window_duration_ms=None,
            kind="other",
        )
        t_true_rem_s = max(0.0, (T0 + 3 * DAY_MS - t) / 1000.0)
        if est is not None and not est.depleted and i * 15 >= 240:
            if t_true_rem_s > 1800 and (T0 + 10 * DAY_MS - t) > 1800:
                n_el += 1
                if est.eta_seconds is not None:
                    errs.append(abs(est.eta_seconds - t_true_rem_s) / t_true_rem_s)
                if est.will_exhaust_before_reset:
                    hits += 1
    med = statistics.median(errs) if errs else None
    _BACKTEST_ROWS.append(
        dict(
            name="17 unknown duration, known reset day10",
            n_est=len(errs),
            first_min=None,
            med_rel_err=med,
            p90_rel_err=None,
            will_ex=hits,
            surf=hits,
            tp_recall=f"{hits}/{n_el}",
            extra="window_duration_ms=None",
        )
    )
    assert med is not None and med <= 0.12
    assert n_el > 0 and hits / n_el >= 0.85


def test_poc_18_clock_jitter_shuffle_and_out_of_order() -> None:
    out = simulate(
        17,
        _lin(1 / 3.5),
        window_ms=W5,
        kind="5h",
        dur_ms=3.5 * HOUR_MS,
        poll_s=120,
        clock_jitter_s=75,
        step_jitter_s=45,
        shuffle_inputs=True,
        noise_pp=0.4,
    )
    s = _summarize("18 clock jitter +-75s, shuffled inputs", out, warm_ms=30 * MIN_MS)
    assert s["med_e"] is not None and s["med_e"] <= 0.08
    assert s["tp_recall_n"] / max(1, len(s["tp_el"])) >= 0.85


def test_poc_19_boundary_oscillation_knife_edge_anti_flap() -> None:
    flips_per_run = []
    for sd in range(30):
        out = simulate(
            200 + sd,
            _lin(1 / 5.0),
            window_ms=W5,
            kind="5h",
            dur_ms=4.5 * HOUR_MS,
            poll_s=180,
            noise_pp=0.8,
            step_jitter_s=30,
        )
        flags = [bool(o.est.will_exhaust_before_reset) for o in out if o.est and not o.est.depleted]
        flips = sum(1 for a, b in zip(flags, flags[1:]) if a != b)
        flips_per_run.append(flips)
    avg_flips = statistics.mean(flips_per_run)
    max_flips = max(flips_per_run)
    _BACKTEST_ROWS.append(
        dict(
            name="19 boundary t_ex==t_reset (30 seeds)",
            n_est=30,
            first_min=None,
            med_rel_err=None,
            p90_rel_err=None,
            will_ex=0,
            surf=0,
            tp_recall="-",
            extra=f"flips avg={avg_flips:.2f} max={max_flips}",
        )
    )
    assert avg_flips <= 2.0 and max_flips <= 10


@pytest.mark.parametrize(
    "th_hours,expect_flagged", [(4.4, True), (4.5, True), (5.3, False), (5.5, False)]
)
def test_poc_20_boundary_both_sides_of_margin(th_hours: float, expect_flagged: bool) -> None:
    out = simulate(
        300,
        _lin(1 / th_hours),
        window_ms=W5,
        kind="5h",
        dur_ms=5 * HOUR_MS,
        poll_s=180,
        noise_pp=0.4,
    )
    nd = [o for o in out if o.est and not o.est.depleted and o.t - T0 > 1.5 * HOUR_MS]
    frac = sum(1 for o in nd if o.est and o.est.will_exhaust_before_reset) / max(1, len(nd))
    if expect_flagged:
        assert frac >= 0.98
    else:
        assert frac == 0.0


def test_poc_21_monthly_and_long_horizon() -> None:
    a = simulate(
        21,
        _lin(1 / (12 * 24)),
        window_ms=W30,
        kind="monthly",
        dur_ms=12.5 * DAY_MS,
        poll_s=3600,
        noise_pp=0.3,
    )
    sa = _summarize("21a monthly 30d exhaust day 12", a, warm_ms=14 * HOUR_MS)
    b = simulate(
        22,
        _lin(1 / (60 * 24)),
        window_ms=W30,
        kind="monthly",
        dur_ms=20 * DAY_MS,
        poll_s=3600,
        noise_pp=0.2,
    )
    sb = _summarize("21b monthly 30d slow 60d (no FP)", b)
    assert sa["med_e"] is not None and sa["med_e"] <= 0.15
    assert sa["tp_recall_n"] / max(1, len(sa["tp_el"])) >= 0.90
    assert sb["row"]["surf"] == 0


def test_poc_22_multi_account_isolation_backtest() -> None:
    st = _ThrottleSimStore()
    # Run heavy acct-0 alongside 3 idle accounts inside the simulator; verify only acct-0
    # estimates heavy risk.
    out = simulate(
        23,
        _lin(1 / 3.5),
        window_ms=W5,
        kind="5h",
        dur_ms=3.2 * HOUR_MS,
        poll_s=120,
        extra_accounts=3,
        noise_pp=0.3,
        store=st,
    )
    s = _summarize("22 multi-account heavy A + 3 idle accounts", out, warm_ms=30 * MIN_MS)
    # Compute idle account estimates from their isolated store rows to prove they never flag:
    idle_flags = 0
    for a in (1, 2, 3):
        for t_ms in range(T0, T0 + int(3 * HOUR_MS), 10 * MIN_MS):
            samp = st.read(f"acct-{a}|5h", t_ms, T0 + W5, W5)
            u_last = samp[-1][1] if samp else 0.0
            e = estimate_quota_runout(
                samp,
                now_ms=t_ms,
                used_ratio=u_last,
                resets_at_ms=T0 + W5,
                window_duration_ms=W5,
                kind="5h",
            )
            if e is not None and (e.will_exhaust_before_reset or e.surface):
                idle_flags += 1
    assert idle_flags == 0
    assert s["tp_recall_n"] / max(1, len(s["tp_el"])) >= 0.9


def test_poc_23_sawtooth_ripple_does_not_corrupt_weekly() -> None:
    # Continuous weekly burn (exhaust day 2.5) underneath 33 separate 5h sawtooth resets happening
    # on another window.
    out = simulate(
        10,
        _lin(1 / 60.0),
        window_ms=W7,
        kind="weekly",
        dur_ms=2.7 * DAY_MS,
        poll_s=600,
        noise_pp=0.3,
    )
    s = _summarize("23 weekly burn across 33 unseen 5h ripples", out, warm_ms=4 * HOUR_MS)
    assert s["med_e"] is not None and s["med_e"] <= 0.06
    assert s["tp_recall_n"] / max(1, len(s["tp_el"])) >= 0.95


def test_poc_24_window_end_clamped_runout_payload_fields() -> None:
    # Structured payload completeness: runout_at_ms == now + eta_seconds*1000, reset fields
    # consistent.
    out = simulate(
        31, _lin(1 / 3.5), window_ms=W5, kind="5h", dur_ms=3 * HOUR_MS, poll_s=120, noise_pp=0.3
    )
    ests = [o.est for o in out if o.est is not None and not o.est.depleted]
    assert len(ests) > 40
    for o in out:
        e = o.est
        if e is None or e.depleted:
            continue
        assert e.runout_at_ms is not None and e.eta_seconds is not None
        assert abs(e.runout_at_ms - (o.t + e.eta_seconds * 1000.0)) <= 1000
        assert e.time_until_reset_seconds is not None and e.time_until_reset_seconds > 0
        if e.will_exhaust_before_reset:
            assert e.eta_seconds < e.time_until_reset_seconds


# --- 6. End-to-end multi-window report behavior (primary hint precedence, non-risk untouched)
# -------


def test_multi_window_primary_hint_precedence_and_nonrisk_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "spend_history.db"
    now0 = T0
    out_last = None
    for k in range(1, 40):
        now = now0 + k * 5 * MIN_MS
        # 5h exhausts in ~3h, weekly ALSO burns fast (exhaust day 3) -> both estimate; primary
        # picks soonest run-out.
        u5 = (k * 5 * MIN_MS) / (3 * HOUR_MS)
        u7 = (k * 5 * MIN_MS) / (72 * HOUR_MS)
        # 3rd slow 14d window never surfaces
        u_slow = (k * 5 * MIN_MS) / (14 * 24 * HOUR_MS)
        lims = [
            _limit("anthropic:7d", window="7 day", label="7 day", used=u7, resets_ms=now0 + W7),
            _limit(
                "anthropic:5h",
                window="5 hour",
                label="5 hour",
                used=min(1.0, u5),
                resets_ms=now0 + W5,
            ),
            _limit(
                "extra:14d",
                window="14 day",
                label="14 day",
                used=u_slow,
                resets_ms=now0 + 14 * DAY_MS,
            ),
        ]
        rep = UsageReport(provider="anthropic", limits=lims, fetched_at=now, credential_ref="c1")
        out_last = attach_quota_runout([rep], now_ms=now, db_path=db)[0]
    assert out_last is not None
    by_id = {lim.id: lim for lim in out_last.limits}
    primaries = [
        lim.id
        for lim in out_last.limits
        if lim.quota_runout is not None and lim.quota_runout.primary
    ]
    surfacing = [
        lim.id
        for lim in out_last.limits
        if lim.quota_runout is not None and lim.quota_runout.surface
    ]
    assert len(primaries) <= 1
    # Slow 14d non-risk limit has either None or surface=False -> renderer adds zero text
    slow_est = by_id["extra:14d"].quota_runout
    assert slow_est is None or not slow_est.surface
    # Non-representative model-specific sub-cap is never even given an estimate
    subcap = _limit(
        "anthropic:7d:sonnet", window="7 day", tier="sonnet", used=0.99, resets_ms=now0 + W7
    )
    rep2 = UsageReport(
        provider="anthropic", limits=[subcap], fetched_at=now0 + 40 * MIN_MS, credential_ref="c1"
    )
    out2 = attach_quota_runout([rep2], now_ms=now0 + 40 * MIN_MS, db_path=db)[0]
    assert out2.limits[0].quota_runout is None
    assert surfacing == sorted(surfacing)  # deterministic


def test_phone_projection_suppresses_unavailable_report_surface(tmp_path: Path) -> None:
    now = T0
    est = QuotaRunoutEstimate(
        window_key="5h",
        kind="5h",
        used_ratio=0.8,
        burn_per_hour=0.3,
        eta_seconds=2400.0,
        runout_at_ms=now + 2_400_000,
        time_until_reset_seconds=3600.0,
        will_exhaust_before_reset=True,
        depleted=False,
        surface=True,
        as_of_ms=now,
        samples_used=10,
        primary=True,
    )
    lim = _limit("anthropic:5h", resets_ms=now + 3_600_000, used=0.8)
    lim.quota_runout = est
    rep = UsageReport(provider="anthropic", limits=[lim], fetched_at=now)
    proj_ok = _phone_usage_projection([rep])[0]
    assert proj_ok["limits"][0]["quota_runout"]["surface"] is True
    rep.usage_unavailable = True
    proj_bad = _phone_usage_projection([rep])[0]
    assert proj_bad["limits"][0]["quota_runout"]["surface"] is False
    assert proj_bad["limits"][0]["quota_runout"]["will_exhaust_before_reset"] is False


@pytest.mark.asyncio
async def test_controller_refresh_provider_usage_and_preflight_hooks(tmp_path, monkeypatch) -> None:
    """Exercise real ProviderController._refresh_provider_usage -> cache -> cached_usage_reports
    and leased_account_usage preflight attach, with timestamps on real wall-clock base so
    controller's internal ``time.time()`` now_ms and report.fetched_at stay aligned."""
    import httpx

    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.controller import ProviderController

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    store = AuthStore(tmp_path / "auth.db")
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    ctrl = ProviderController(store, login_callbacks=None, usage_cache=cache)

    base = int(__import__("time").time() * 1000)
    reset_5h = base + 3 * HOUR_MS  # fixed reset for the current 5h instance

    def _mk(acct: str, u: float, fetched_ms: int) -> UsageReport:
        lim = UsageLimit(
            id=f"anthropic:{acct}:5h",
            label="5 hour",
            amount=UsageAmount(used_fraction=u, unit="percent"),
            window="5 hour",
            resets_at_ms=reset_5h,
            shared=True,
        )
        return UsageReport(
            provider="anthropic",
            limits=[lim],
            fetched_at=fetched_ms,
            credential_ref=f"cred-{acct}",
            identity=f"{acct}@example.invalid",
        )

    seen_fetch_kwargs: list[dict[str, Any]] = []

    async def fake_fetch(_client, _provider, **kwargs):
        seen_fetch_kwargs.append(kwargs)
        # Read current simulated step from nonlocal list holding step index
        t = step_ts[-1]
        elapsed_h = (t - (base - 120 * MIN_MS)) / HOUR_MS
        return [
            _mk("A", min(1.0, elapsed_h / 3.5), t),
            _mk("B", min(1.0, elapsed_h / 48.0), t),
        ]

    step_ts: list[int] = []
    monkeypatch.setattr(ctrl, "_fetch_provider", fake_fetch)

    try:
        async with httpx.AsyncClient() as http_client:
            for step in range(0, 25):
                step_ts.append(base - (24 - step) * 5 * MIN_MS)
                await ctrl._refresh_provider_usage(
                    http_client,
                    "anthropic",
                    ctrl._usage_cache_key("anthropic"),
                    cache,
                    True,
                )

        db_file = tmp_path / "spend_history.db"
        assert db_file.is_file()
        conn = sqlite3.connect(str(db_file))
        n_rows = conn.execute("SELECT COUNT(*) FROM quota_samples").fetchone()[0]
        n_keys = conn.execute("SELECT COUNT(DISTINCT window_key) FROM quota_samples").fetchone()[0]
        conn.close()
        assert n_rows == 50 and n_keys == 2  # 25 polls x 2 isolated account windows, no dedup loss

        cached = ctrl.cached_usage_reports(provider="anthropic")
        assert len(cached) == 2
        by_ref = {r.credential_ref: r for r in cached}
        est_a = by_ref["cred-A"].limits[0].quota_runout
        est_b = by_ref["cred-B"].limits[0].quota_runout
        assert est_a is not None and est_a.will_exhaust_before_reset and est_a.surface
        assert est_b is None or not est_b.will_exhaust_before_reset
        assert seen_fetch_kwargs and all("account_ref" not in kw for kw in seen_fetch_kwargs)

        # leased_account_usage preflight path attaches and caches per credential_ref
        pf_store = UsageCacheStore(tmp_path / "pf_cache.db")
        try:
            pf_base = int(__import__("time").time() * 1000)

            def pf_mk(u: float, t: int) -> UsageReport:
                return UsageReport(
                    provider="anthropic",
                    limits=[
                        UsageLimit(
                            id="anthropic:5h",
                            label="5 hour",
                            amount=UsageAmount(used_fraction=u, unit="percent"),
                            window="5 hour",
                            resets_at_ms=reset_5h,
                            shared=True,
                        )
                    ],
                    fetched_at=t,
                    credential_ref="cred-P",
                    identity="p@example.invalid",
                )

            for step in range(0, 25):
                t = pf_base - (24 - step) * 5 * MIN_MS
                u = ((t - (pf_base - 120 * MIN_MS)) / HOUR_MS) / 3.5
                attach_quota_runout(
                    [pf_mk(u, t)], now_ms=t, record_samples=True, account_ref="cred-P"
                )

            async def pf_fetch_consistent():
                return pf_mk(((pf_base - (pf_base - 120 * MIN_MS)) / HOUR_MS) / 3.5, pf_base)

            pf_rep = await leased_account_usage(
                pf_store,
                key=account_preflight_key("anthropic", "acct-p"),
                provider="anthropic",
                fetch=pf_fetch_consistent,
                identity="p@example.invalid",
                credential_ref="cred-P",
            )
            assert pf_rep is not None and pf_rep.credential_ref == "cred-P"
            assert pf_rep.limits[0].quota_runout is not None
            assert pf_rep.limits[0].quota_runout.will_exhaust_before_reset
        finally:
            pf_store.close()
    finally:
        cache.close()
        store.close()


# --- Wave 1 review remediation regressions ------------------------------------


def _pk_cols(db: Path) -> tuple[str, ...]:
    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute("PRAGMA table_info(quota_samples)").fetchall()
        return tuple(str(r[1]) for r in sorted((r for r in rows if r[5]), key=lambda r: r[5]))
    finally:
        conn.close()


def test_quota_samples_new_pk_migration_and_old_shape_recreate(tmp_path: Path) -> None:
    from local_operator.providers import spend_run_rate as srr

    # 1. Pre-existing origin/main DB with ONLY anchors + balances and real rows.
    db = tmp_path / "legacy_only.db"
    raw = sqlite3.connect(str(db))
    with raw:
        raw.executescript(
            "CREATE TABLE anchors (series_key TEXT NOT NULL, anchor_t_ms INTEGER NOT NULL, "
            "cum_usd REAL NOT NULL, kind TEXT NOT NULL, PRIMARY KEY (series_key, anchor_t_ms));"
            "CREATE TABLE balances (series_key TEXT NOT NULL, t_ms INTEGER NOT NULL, "
            "bal_usd REAL NOT NULL, PRIMARY KEY (series_key, t_ms));"
        )
        raw.execute("INSERT INTO anchors VALUES ('s1', ?, 12.5, 'settle')", (T0 - HOUR_MS,))
        raw.execute("INSERT INTO balances VALUES ('s1', ?, 99.25)", (T0 - HOUR_MS,))
    raw.close()
    srr._INITIALIZED_DBS.clear()

    now0 = T0
    out: list[UsageReport] = []
    for k in range(40):
        t = now0 + k * 5 * MIN_MS
        lim = _limit("anthropic:5h", resets_ms=now0 + 5 * HOUR_MS, used=0.10 + k * 0.015)
        rep = UsageReport(
            provider="anthropic", limits=[lim], fetched_at=t, credential_ref="cred-mig"
        )
        out = attach_quota_runout([rep], now_ms=t, db_path=db)
    assert out[0].limits[0].quota_runout is not None
    assert _pk_cols(db) == ("window_key", "observed_at_ms")

    # 2. Dev DB carrying the unshipped branch's OLD PK shape must recreate ONLY quota_samples.
    db_old = tmp_path / "old_branch_shape.db"
    raw = sqlite3.connect(str(db_old))
    with raw:
        raw.executescript(
            "CREATE TABLE anchors (series_key TEXT NOT NULL, anchor_t_ms INTEGER NOT NULL, "
            "cum_usd REAL NOT NULL, kind TEXT NOT NULL, PRIMARY KEY (series_key, anchor_t_ms));"
            "CREATE TABLE balances (series_key TEXT NOT NULL, t_ms INTEGER NOT NULL, "
            "bal_usd REAL NOT NULL, PRIMARY KEY (series_key, t_ms));"
            "CREATE TABLE quota_samples (window_key TEXT NOT NULL, resets_ms INTEGER NOT NULL, "
            "observed_at_ms INTEGER NOT NULL, used_ratio REAL NOT NULL, "
            "PRIMARY KEY (window_key, resets_ms, observed_at_ms));"
        )
        raw.execute("INSERT INTO anchors VALUES ('s1', ?, 7.5, 'settle')", (T0,))
        raw.execute("INSERT INTO balances VALUES ('s1', ?, 42.0)", (T0,))
        raw.execute("INSERT INTO quota_samples VALUES ('old|5h', ?, ?, 0.5)", (T0 + HOUR_MS, T0))
    raw.close()
    assert _pk_cols(db_old) == ("window_key", "resets_ms", "observed_at_ms")
    srr._INITIALIZED_DBS.clear()

    lim = _limit("anthropic:5h", resets_ms=T0 + 5 * HOUR_MS, used=0.2)
    rep = UsageReport(provider="anthropic", limits=[lim], fetched_at=T0, credential_ref="cred-mig2")
    attach_quota_runout([rep], now_ms=T0, db_path=db_old)

    assert _pk_cols(db_old) == ("window_key", "observed_at_ms")
    conn = sqlite3.connect(str(db_old))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert (
            conn.execute("SELECT cum_usd FROM anchors WHERE series_key='s1'").fetchone()[0] == 7.5
        )
        assert (
            conn.execute("SELECT bal_usd FROM balances WHERE series_key='s1'").fetchone()[0] == 42.0
        )
        # Stale pre-migration cache rows cleared; only the new poll's series present.
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM quota_samples WHERE window_key = 'old|5h'"
            ).fetchone()[0]
            == 0
        )
        assert conn.execute("SELECT COUNT(*) FROM quota_samples").fetchone()[0] >= 1
    finally:
        conn.close()


def test_all_quota_sql_statements_use_pk_index_without_temp_btree(tmp_path: Path) -> None:
    db = tmp_path / "plan.db"
    _persist = qr._persist_samples
    assert _persist([("wk|5h", T0 + 5 * HOUR_MS, T0, 0.1)], now_ms=T0, db_path=db) == 1
    store_key = "wk|5h"
    stmts: list[tuple[str, tuple[Any, ...]]] = [
        (
            "SELECT observed_at_ms, used_ratio FROM quota_samples WHERE window_key = ? "
            "ORDER BY observed_at_ms DESC LIMIT 1",
            (store_key,),
        ),
        (
            "SELECT observed_at_ms, used_ratio, resets_ms FROM quota_samples "
            "WHERE window_key = ? AND observed_at_ms BETWEEN ? AND ? ORDER BY observed_at_ms ASC",
            (store_key, T0 - HOUR_MS, T0 + HOUR_MS),
        ),
        (
            "DELETE FROM quota_samples WHERE window_key = ? AND "
            "(observed_at_ms < ? OR (resets_ms > 0 AND resets_ms < ?))",
            (store_key, T0 - qr.QUOTA_RETENTION_MS, T0 - qr.STALE_INSTANCE_GRACE_MS),
        ),
        (
            "DELETE FROM quota_samples WHERE window_key = ? "
            "AND observed_at_ms < COALESCE(("
            "SELECT observed_at_ms FROM quota_samples WHERE window_key = ? "
            "ORDER BY observed_at_ms DESC LIMIT 1 OFFSET ?"
            "), 0)",
            (store_key, store_key, qr.MAX_ROWS_PER_WINDOW),
        ),
    ]
    conn = sqlite3.connect(str(db))
    try:
        for sql, params in stmts:
            plan = conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
            plan_text = " ".join(str(r) for r in plan)
            assert "SEARCH" in plan_text, (sql, plan)
            assert "SCAN" not in plan_text, (sql, plan)
            assert "TEMP B-TREE" not in plan_text, (sql, plan)
    finally:
        conn.close()


def test_attach_opens_one_sqlite_connection_per_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "single_conn.db"
    real_open = qr._open_quota_db
    opens: list[int] = []

    def counting_open(db_path: Path | None = None) -> sqlite3.Connection:
        opens.append(1)
        return real_open(db_path if db_path is not None else db)

    monkeypatch.setattr(qr, "_open_quota_db", counting_open)
    reports = [
        UsageReport(
            provider="anthropic",
            limits=[
                _limit("anthropic:5h", window="5 hour", label="5 hour", resets_ms=T0 + 5 * HOUR_MS),
                _limit("anthropic:7d", window="7 day", label="7 day", resets_ms=T0 + 7 * DAY_MS),
            ],
            fetched_at=T0,
            credential_ref=f"cred-{i}",
        )
        for i in range(3)
    ]
    out = attach_quota_runout(reports, now_ms=T0, record_samples=True, db_path=db)
    assert len(out) == 3
    assert len(opens) == 1, f"expected 1 shared SQLite connection, got {len(opens)}"


def test_attach_real_sqlite_sliding_and_drifting_resets_match_fixed(tmp_path: Path) -> None:
    """MAJOR 2: k=1 ('now + 5h') and k=1/3 drift get non-None estimates near parity with fixed."""

    def run_case(mode: str) -> tuple[int, int]:
        db = tmp_path / f"sliding_{mode}.db"
        n_est = 0
        n_surf = 0
        prev_reports: list[UsageReport] | None = None
        for k in range(181):  # 3h @ 1-minute polls
            now = T0 + k * MIN_MS
            u = min(0.98, 0.0045 * k)  # 0.45pp/min strong burn
            if mode == "fixed":
                r_ms: float | None = T0 + 5 * HOUR_MS
            elif mode == "sliding_k1":
                r_ms = now + 5 * HOUR_MS  # r(t) = C + 1*t
            else:
                r_ms = (T0 + 5 * HOUR_MS) + (1.0 / 3.0) * (now - T0)  # k = 1/3 drift
            lim = _limit(
                "anthropic:5h", window="5 hour", label="5 hour", used=u, resets_ms=int(r_ms)
            )
            assert lim.quota_runout is None
            rep = UsageReport(
                provider="anthropic", limits=[lim], fetched_at=now, credential_ref="cred-slide"
            )
            out = attach_quota_runout(
                [rep], now_ms=now, record_samples=True, db_path=db, previous_reports=prev_reports
            )
            prev_reports = out
            est = out[0].limits[0].quota_runout
            if est is not None:
                n_est += 1
                if est.surface:
                    n_surf += 1
        conn = sqlite3.connect(str(db))
        try:
            n_keys = conn.execute(
                "SELECT COUNT(DISTINCT window_key) FROM quota_samples"
            ).fetchone()[0]
            n_rows = conn.execute("SELECT COUNT(*) FROM quota_samples").fetchone()[0]
        finally:
            conn.close()
        assert n_keys == 1  # one stable group_key series; samples never fragmented
        assert n_rows >= 175
        return n_est, n_surf

    n_fixed, surf_fixed = run_case("fixed")
    n_k1, surf_k1 = run_case("sliding_k1")
    n_k13, surf_k13 = run_case("drift_k13")
    assert n_fixed > 130, f"fixed case too few estimates: {n_fixed}"
    assert n_k1 >= max(100, int(0.85 * n_fixed)), (n_k1, n_fixed)
    assert n_k13 >= max(100, int(0.85 * n_fixed)), (n_k13, n_fixed)
    # Strong burn before reset must also produce surfacing estimates on rolling windows.
    assert surf_k1 > 60 and surf_k13 > 60, (surf_fixed, surf_k1, surf_k13)


@pytest.mark.parametrize("prior_known", [True, False])
def test_fixed_reset_excludes_prior_window_even_without_epoch(prior_known: bool) -> None:
    reset = T0 + 160.25 * HOUR_MS
    opened = reset - 7 * DAY_MS
    rows = [(T0 - 24.25 * HOUR_MS, 0.0, opened if prior_known else 0.0)]
    rows.extend(
        (T0 - age * HOUR_MS, used, reset)
        for age, used in ((7.75, 0.0), (4, 0.03), (2, 0.10), (0, 0.17))
    )
    samples, anchor = qr.segment_quota_samples(rows, T0)
    assert anchor
    est = estimate_quota_runout(
        samples,
        now_ms=T0,
        used_ratio=0.17,
        window_duration_ms=7 * DAY_MS,
        resets_at_ms=reset,
        anchor_instance_to_reset=anchor,
    )
    assert est is not None and est.surface and est.eta_seconds is not None
    assert est.eta_seconds / 3600 == pytest.approx(0.83 * 7.75 / 0.17)


def test_fixed_reset_does_not_borrow_samples_during_warmup() -> None:
    reset = T0 + 166 * HOUR_MS
    rows = [
        (T0 - 24 * HOUR_MS, 0.0, 0),
        (T0 - 2 * HOUR_MS, 0.0, reset),
        (T0 - HOUR_MS, 0.04, reset),
        (T0, 0.08, reset),
    ]
    samples, anchor = qr.segment_quota_samples(rows, T0)
    assert anchor
    assert (
        estimate_quota_runout(
            samples,
            now_ms=T0,
            used_ratio=0.08,
            window_duration_ms=7 * DAY_MS,
            resets_at_ms=reset,
            anchor_instance_to_reset=anchor,
        )
        is None
    )


def test_segment_quota_samples_splits_reset_epoch_jump_not_sliding_gap() -> None:
    # Sliding r(t) = t + 5h with a 2h offline gap: stays ONE segment and is marked sliding.
    rows: list[tuple[float, float, float]] = []
    for m in range(0, 60):
        t = T0 + m * MIN_MS
        rows.append((t, 0.1 + m * 0.004, t + 5 * HOUR_MS))
    for m in range(180, 240):  # after a 2h observation gap
        t = T0 + m * MIN_MS
        rows.append((t, 0.3 + (m - 180) * 0.004, t + 5 * HOUR_MS))
    seg, anchor = qr.segment_quota_samples(rows, T0 + 240 * MIN_MS)
    assert not anchor  # sliding reset clock -> do not anchor instance to resets_at_ms - dur
    assert len(seg) == len(rows)

    # Fixed target epoch jumps by a full 5h period at real reset: old instance dropped.
    fixed_rows: list[tuple[float, float, float]] = []
    for m in range(0, 120, 5):
        fixed_rows.append((T0 + m * MIN_MS, 0.1 + m * 0.005, T0 + 5 * HOUR_MS))
    for m in range(120, 240, 5):
        fixed_rows.append((T0 + m * MIN_MS, 0.05 + (m - 120) * 0.005, T0 + 10 * HOUR_MS))
    seg2, anchor2 = qr.segment_quota_samples(fixed_rows, T0 + 240 * MIN_MS)
    assert anchor2 and len(seg2) == len(fixed_rows) // 2
    assert seg2[0][0] >= T0 + 120 * MIN_MS and seg2[0][1] < 0.1
    assert anchor2  # fixed epoch target anchors instance
    assert seg2 and min(t for t, _ in seg2) >= T0 + 120 * MIN_MS


def test_group_key_and_window_key_invariant_to_used_ratio(tmp_path: Path) -> None:
    db = tmp_path / "kimi_u_sweep.db"
    groups: set[str] = set()
    kinds: set[str] = set()
    durs: set[float | None] = set()
    est_keys: set[str] = set()
    prev: list[UsageReport] | None = None
    for i, u in enumerate([0.0, 0.01, 0.03, 0.05, 0.051, 0.06, 0.1, 0.2, 0.35, 0.5]):
        now = T0 + i * 5 * MIN_MS
        lim = _limit(
            "kimi:total",
            window="plan",
            label="Total quota",
            used=u,
            resets_ms=int(now + 4.8 * HOUR_MS),
        )
        info = classify_limit_window(lim, now_ms=now)
        assert info is not None
        groups.add(info.group_key)
        kinds.add(info.kind)
        durs.add(info.duration_ms)
        rep = UsageReport(provider="kimi", limits=[lim], fetched_at=now, credential_ref="kimi-cred")
        out = attach_quota_runout([rep], now_ms=now, db_path=db, previous_reports=prev)
        prev = out
        est = out[0].limits[0].quota_runout
        if est is not None:
            est_keys.add(est.window_key)
    assert len(groups) == 1 and groups == {"limit:kimi:total"}
    assert len(kinds) == 1 and len(durs) == 1 and durs == {None}
    assert len(est_keys) <= 1
    conn = sqlite3.connect(str(db))
    try:
        assert (
            conn.execute("SELECT COUNT(DISTINCT window_key) FROM quota_samples").fetchone()[0] == 1
        )
        assert conn.execute("SELECT COUNT(*) FROM quota_samples").fetchone()[0] == 10
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_live_controller_schmitt_latch_holds_knife_edge_without_manual_prev_kwarg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR 3: real ProviderController._refresh_provider_usage with fresh quota_runout=None.

    Proves prior estimates are threaded from cache into attach (spy sees
    previously_flagged=True on live polls) and Schmitt hysteresis holds with <=1
    latch transition (0 off-flips once entered) on monotonic +/-30% modulated burn.
    """
    import httpx

    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.controller import ProviderController

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    store = AuthStore(tmp_path / "auth.db")
    cache = UsageCacheStore(tmp_path / "usage_cache.db")
    ctrl = ProviderController(store, login_callbacks=None, usage_cache=cache)

    clock = [T0]
    monkeypatch.setattr(time, "time", lambda: clock[0] / 1000.0)
    u_box = [0.44]
    seen_prev_flags: list[bool] = []
    real_est = qr.estimate_quota_runout

    def spy_est(samples: Any, **kwargs: Any) -> Any:
        seen_prev_flags.append(bool(kwargs.get("previously_flagged", False)))
        return real_est(samples, **kwargs)

    monkeypatch.setattr(qr, "estimate_quota_runout", spy_est)

    async def fake_fetch(_client: Any, _provider: str, **_kwargs: Any) -> list[UsageReport]:
        lim = UsageLimit(
            id="anthropic:5h",
            label="5 hour",
            amount=UsageAmount(used_fraction=min(0.999, u_box[0]), unit="percent"),
            window="5 hour",
            resets_at_ms=T0 + 5 * HOUR_MS,
            shared=True,
        )
        assert lim.quota_runout is None  # fresh fetcher shape, never pre-attached
        return [
            UsageReport(
                provider="anthropic",
                limits=[lim],
                fetched_at=clock[0],
                credential_ref="cred-knife",
            )
        ]

    monkeypatch.setattr(ctrl, "_fetch_provider", fake_fetch)
    surfaces: list[bool] = []
    try:
        async with httpx.AsyncClient() as client:
            for k in range(181):
                hours = k / 60.0
                period_h = 35.0 / 60.0
                rate_h = 0.168
                u_val = (
                    0.44
                    + rate_h * hours
                    + rate_h
                    * 0.3
                    * (period_h / (2 * math.pi))
                    * (1 - math.cos(2 * math.pi * k / 35.0))
                )
                u_box[0] = min(0.999, u_val)
                clock[0] = T0 + k * MIN_MS
                out = await ctrl._refresh_provider_usage(
                    client, "anthropic", "test:key:knife", cache, True
                )
                est = out[0].limits[0].quota_runout
                surfaces.append(bool(est and est.surface))
    finally:
        cache.close()

    flips = sum(1 for a, b in zip(surfaces, surfaces[1:]) if a != b)
    off_flips = sum(1 for a, b in zip(surfaces, surfaces[1:]) if a and not b)
    assert (
        seen_prev_flags.count(True) > 100
    ), f"latch never inherited on live polls: {seen_prev_flags.count(True)}"
    assert flips <= 1 and off_flips == 0, (flips, off_flips, sum(surfaces))
    assert sum(surfaces) >= 140


def test_latch_inheritance_requires_same_reset_epoch_and_no_util_drop() -> None:
    now = T0 + 60 * MIN_MS
    base_est = estimate_quota_runout(
        [(now - i * 5 * MIN_MS, 0.6 - i * 0.01) for i in range(1, 15)][::-1],
        now_ms=now - MIN_MS,
        used_ratio=0.65,
        resets_at_ms=T0 + 3 * HOUR_MS,
        window_duration_ms=5 * HOUR_MS,
        kind="5h",
    )
    assert base_est is not None
    prev_flagged = replace(
        base_est,
        will_exhaust_before_reset=True,
        surface=True,
        as_of_ms=now - MIN_MS,
        time_until_reset_seconds=(T0 + 3 * HOUR_MS - (now - MIN_MS)) / 1000.0,
    )
    # Same window reset epoch (small wobble) -> inherits.
    lim_same = _limit("anthropic:5h", used=0.66, resets_ms=int(T0 + 3 * HOUR_MS + 20_000))
    assert qr._inherited_latch(prev_flagged, lim_same, now, 0.66, 5 * HOUR_MS)

    # Real window reset: reset epoch jumped ~one period despite tiny (<5pp) u change -> no inherit.
    lim_new_win = _limit("anthropic:5h", used=0.64, resets_ms=int(now + 5 * HOUR_MS - 10 * MIN_MS))
    assert not qr._inherited_latch(prev_flagged, lim_new_win, now, 0.64, 5 * HOUR_MS)

    # Unknown-reset (both None): persistent segment only -> refuses >=5pp utilization drop.
    prev_unk = replace(prev_flagged, time_until_reset_seconds=None)
    lim_unk = _limit("anthropic:5h", used=0.62, resets_ms=None)
    assert qr._inherited_latch(prev_unk, lim_unk, now, 0.62, None)
    lim_unk_dropped = _limit("anthropic:5h", used=0.58, resets_ms=None)
    assert not qr._inherited_latch(prev_unk, lim_unk_dropped, now, 0.58, None)


def _seeded_linear_attach(
    tmp_path: Path,
    *,
    tag: str,
    lid: str,
    window: str,
    label: str,
    kind: str,
    dur_ms: float,
    u_now: float,
    t_ex_target_h: float,
    resets_at_ms: int | None,
    span_h: float,
) -> tuple[list[UsageReport], int, float]:
    db = tmp_path / f"seed_{tag}.db"
    now = T0 + 200 * HOUR_MS
    slope_per_ms = ((1.0 - u_now) / t_ex_target_h) / HOUR_MS
    lim = UsageLimit(
        id=lid,
        label=label,
        amount=UsageAmount(used_fraction=u_now, unit="percent"),
        window=window,
        resets_at_ms=resets_at_ms,
        shared=True,
    )
    info = classify_limit_window(lim, now_ms=now)
    assert info is not None
    store_key = qr._store_window_key("cred-seed", info.group_key)
    items: list[tuple[str, float, int, float]] = []
    n = int(span_h * 6)
    for i in range(n + 1):
        t = now - int(span_h * HOUR_MS) + int(i * 10 * MIN_MS)
        if t > now:
            break
        u = u_now - slope_per_ms * (now - t)
        r = float(resets_at_ms) if resets_at_ms is not None else 0.0
        items.append((store_key, r, t, u))
    qr._LAST_MAINTENANCE.clear()
    assert qr._persist_samples(items, now_ms=now, db_path=db) == len(items)
    rep = UsageReport(
        provider="anthropic", limits=[lim], fetched_at=now, credential_ref="cred-seed"
    )
    out = attach_quota_runout([rep], now_ms=now, db_path=db)
    est = out[0].limits[0].quota_runout
    assert est is not None and est.kind == kind
    return out, now, slope_per_ms


def test_refresh_cached_estimates_pure_reprojection_never_clobbers_surface(tmp_path: Path) -> None:
    """MAJOR 4: exact 3 reviewer mismatch scenarios + generic non-True->True invariant."""
    # Case 1: weekly 6h morning sprint t_ex~60h, t_reset=162h -> attach surface=False, will_ex=True.
    c1, now1, _ = _seeded_linear_attach(
        tmp_path,
        tag="other_c1",
        lid="anthropic:7d",
        window="7 day",
        label="7 day",
        kind="weekly",
        dur_ms=7 * DAY_MS,
        u_now=0.40,
        t_ex_target_h=60.0,
        resets_at_ms=T0 + 200 * HOUR_MS + 162 * HOUR_MS,
        span_h=6.0,
    )
    e1 = c1[0].limits[0].quota_runout
    assert e1 is not None and not e1.surface and e1.will_exhaust_before_reset
    r1 = refresh_cached_estimates(c1, now_ms=now1)[0].limits[0].quota_runout
    assert r1 is not None and not r1.surface and r1.will_exhaust_before_reset

    # Case 2: unknown-reset weekly dur=7d t_ex~11.18d -> attach surface=False (7d cap).
    c2, now2, _ = _seeded_linear_attach(
        tmp_path,
        tag="weekly",
        lid="anthropic:7d",
        window="7 day",
        label="7 day",
        kind="weekly",
        dur_ms=7 * DAY_MS,
        u_now=0.50,
        t_ex_target_h=11.18 * 24,
        resets_at_ms=None,
        span_h=26.0,
    )
    e2 = c2[0].limits[0].quota_runout
    assert e2 is not None and e2.eta_seconds is not None and not e2.surface
    assert 8 * 86_400 < e2.eta_seconds < 14 * 86_400
    r2 = refresh_cached_estimates(c2, now_ms=now2)[0].limits[0].quota_runout
    assert r2 is not None and not r2.surface

    # Case 3: unknown-reset kind='other' dur=30d t_ex~11.18d -> surface=True (14d cap, dur>=24h).
    now3 = T0 + 300 * HOUR_MS
    slope3 = (1.0 - 0.30) / (11.18 * 24.0)  # fraction per hour
    s3 = [
        (now3 - int((52 - i * 0.25) * HOUR_MS), 0.30 - slope3 * (52 - i * 0.25))
        for i in range(int(52 * 4) + 1)
    ]
    e3_est = estimate_quota_runout(
        s3,
        now_ms=now3,
        used_ratio=0.30,
        window_key=str("other"),
        kind="other",
        resets_at_ms=None,
        window_duration_ms=30 * DAY_MS,
    )
    assert e3_est is not None and e3_est.surface and e3_est.kind == "other"
    assert e3_est.eta_seconds is not None and 10 * 86_400 < e3_est.eta_seconds < 12 * 86_400
    lim3 = _limit("vendor:custom-pool", window="rolling", label="custom pool", resets_ms=None)
    lim3.quota_runout = e3_est
    c3 = [
        UsageReport(
            provider="anthropic", limits=[lim3], fetched_at=now3, credential_ref="cred-seed"
        )
    ]
    r3 = refresh_cached_estimates(c3, now_ms=now3)[0].limits[0].quota_runout
    assert r3 is not None and r3.surface and r3.kind == "other"

    # Generic invariant over stored estimates of every surface/kind/cap shape:
    for src in (c1, c2, c3):
        for dt_ms in (0, 5 * MIN_MS, MAX_ESTIMATE_AGE_MS + 1):
            refreshed = refresh_cached_estimates(src, now_ms=now1 + dt_ms)
            got = refreshed[0].limits[0].quota_runout
            orig = src[0].limits[0].quota_runout
            assert got is not None and orig is not None
            assert int(got.surface) <= int(orig.surface)


def test_refresh_cached_estimates_kind_other_unknown_cap_and_invariant() -> None:
    """Long custom kind='other' window (22d, dur>=24h) unknown-reset cap stays 14d on refresh."""
    # 22d duration classifies as kind='other' via 'dur:...m' (outside 25..35d monthly band).
    now = T0 + 100 * HOUR_MS
    lim = UsageLimit(
        id="vendor:22d-pool",
        label="custom pool",
        amount=UsageAmount(used_fraction=0.30, unit="percent"),
        window="rolling",
        resets_at_ms=None,
        shared=True,
    )
    # Give it a structured 22d duration via window token:
    lim.window = "22 day"
    info = classify_limit_window(lim, now_ms=now)
    assert info is not None and info.kind == "other" and info.duration_ms == 22 * DAY_MS

    # Stored surface=True estimate (t_ex 11.18d < min(14d, 22d)=14d cap) survives refresh.
    t_ex_s = 11.18 * 86400.0
    base = QuotaRunoutEstimate(
        window_key=info.group_key,
        kind=info.kind,
        used_ratio=0.30,
        burn_per_hour=(0.70 / t_ex_s) * 3600.0,
        eta_seconds=t_ex_s,
        runout_at_ms=int(now + t_ex_s * 1000),
        time_until_reset_seconds=None,
        will_exhaust_before_reset=False,
        depleted=False,
        surface=True,
        as_of_ms=now,
        samples_used=50,
    )
    lim.quota_runout = base
    rep = UsageReport(provider="x", limits=[lim], fetched_at=now)
    r_same = refresh_cached_estimates([rep], now_ms=now)[0].limits[0].quota_runout
    assert (
        r_same is not None and r_same.surface is True and r_same.will_exhaust_before_reset is False
    )
    r_later = refresh_cached_estimates([rep], now_ms=now + 10 * MIN_MS)[0].limits[0].quota_runout
    assert r_later is not None and r_later.surface is True

    # Generic invariant: refreshed surface never exceeds stored surface.
    for surf_val in (True, False):
        stored = replace(base, surface=surf_val, will_exhaust_before_reset=False)
        lim.quota_runout = stored
        for dt in (0, 60_000, MAX_ESTIMATE_AGE_MS - 60_000, MAX_ESTIMATE_AGE_MS + 1):
            got = refresh_cached_estimates([rep], now_ms=now + dt)[0].limits[0].quota_runout
            assert got is not None and int(got.surface) <= int(surf_val)


@pytest.mark.asyncio
async def test_leased_account_usage_attach_fail_open_all_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR 1: attach raising never escapes leased_account_usage (preflight_usage has no Try)."""
    from local_operator.providers import usage_cache as uc

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated quota attach failure")

    monkeypatch.setattr(uc, "attach_quota_runout", boom)

    def fresh_report() -> UsageReport:
        return UsageReport(
            provider="anthropic",
            limits=[_limit("anthropic:5h", resets_ms=T0 + HOUR_MS, used=0.4)],
            fetched_at=int(time.time() * 1000),
        )

    async def fetch() -> UsageReport:
        return fresh_report()

    # Branch 1: store is None
    r1 = await leased_account_usage(None, "k1", "anthropic", fetch, credential_ref="c1")
    assert r1 is not None and r1.credential_ref == "c1"

    # Branch 2: contended lease with no stale row -> fetches and attaches
    store = UsageCacheStore(tmp_path / "uc_fail.db")
    try:
        monkeypatch.setattr(store, "try_lease", lambda _k: False)
        r2 = await leased_account_usage(store, "k2", "anthropic", fetch, credential_ref="c2")
        assert r2 is not None and r2.credential_ref == "c2"
    finally:
        store.close()

    # Branch 3: free lease (normal path) -> caches report and returns it without raising
    store3 = UsageCacheStore(tmp_path / "uc_fail3.db")
    try:
        r3 = await leased_account_usage(store3, "k3", "anthropic", fetch, credential_ref="c3")
        assert r3 is not None and r3.credential_ref == "c3"
        assert store3.get("k3", include_expired=True) is not None
    finally:
        store3.close()

    # Also verify prior cached reports are threaded on live leased_account_usage polls
    # when attach works (free-lease branch reads cache BEFORE overwriting it).
    captured_prev: list[Any] = []
    real_attach = uc.attach_quota_runout

    def spy_attach(reports: Any, **kwargs: Any) -> Any:
        captured_prev.append(kwargs.get("previous_reports"))
        return real_attach(reports, **kwargs)

    monkeypatch.setattr(uc, "attach_quota_runout", spy_attach)
    store4 = UsageCacheStore(tmp_path / "uc_prev.db")
    try:
        await leased_account_usage(store4, "k4", "anthropic", fetch, credential_ref="c4")
        await leased_account_usage(store4, "k4", "anthropic", fetch, credential_ref="c4")
    finally:
        store4.close()
    assert len(captured_prev) == 2
    assert captured_prev[1] and captured_prev[1][0].limits[0] is not None
    # asyncio imported at module top for pytest-asyncio event loop sanity
    assert asyncio is not None
