"""Golden-vector parity and robustness tests for the canonical run-rate estimator."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from local_operator.providers.spend_run_rate import (
    HOUR_MS,
    MONTH_DAYS,
    UTC_DAY_MS,
    SpendRunRate,
    estimate_spend_run_rate,
    monday_ms,
    month_start_ms,
    utc_midnight_ms,
    valid_spend_run_rate,
)

FIXTURE = Path(__file__).parent / "fixtures" / "spend_run_rate_golden.json"
VECTORS = json.loads(FIXTURE.read_text(encoding="utf-8"))["vectors"]

assert len(VECTORS) == 35, f"expected 35 golden vectors, found {len(VECTORS)}"
assert FIXTURE.stat().st_size < 400_000


@pytest.mark.parametrize("vector", VECTORS, ids=lambda v: v["name"])
def test_golden_vector_parity(vector: dict[str, Any]) -> None:
    got = estimate_spend_run_rate(vector["segments"], vector["t_ref"], **vector["options"])
    expected = vector["expected"]
    if expected is None:
        assert got is None
        return
    assert got is not None, f"{vector['name']} unexpectedly withheld"
    for key in ("daily_usd", "monthly_usd", "sample_days"):
        assert math.isclose(got[key], expected[key], rel_tol=1e-9, abs_tol=1e-9), (
            vector["name"],
            key,
            got[key],
            expected[key],
        )
    assert math.isclose(got["monthly_usd"], got["daily_usd"] * MONTH_DAYS, rel_tol=1e-12)


def test_all_zero_48h_returns_honest_zero() -> None:
    t0 = 1_790_000_000_000
    segs = [(t0 + h * HOUR_MS, t0 + (h + 1) * HOUR_MS, 0.0) for h in range(48)]
    got = estimate_spend_run_rate(segs, t0 + 48 * HOUR_MS, birth_censor=False, min_span_h=24.0)
    assert got == {"daily_usd": 0.0, "monthly_usd": 0.0, "sample_days": 2.0}


def test_malformed_inputs_never_raise_and_are_ignored() -> None:
    t0 = 1_790_000_000_000
    t_ref = t0 + 48 * HOUR_MS
    good = [(t0 + h * HOUR_MS, t0 + (h + 1) * HOUR_MS, 5.0) for h in range(48)]
    garbage_items = [
        None,
        42,
        "not-a-segment",
        (1, 2),  # wrong arity
        (1, 2, 3, 4),  # wrong arity
        {"a": 1, "b": 2, "u": 3},
        (True, t0 + HOUR_MS, 5.0),  # bool start
        (t0, False, 5.0),  # bool end
        (t0, t0 + HOUR_MS, True),  # bool spend
        (t0, t0 + HOUR_MS, float("nan")),
        (t0, t0 + HOUR_MS, float("inf")),
        (float("nan"), t0 + HOUR_MS, 5.0),
        (t0, float("-inf"), 5.0),
        (t0, t0 + HOUR_MS, -3.0),  # negative spend
        (t0, t0, 5.0),  # zero duration
        (t0 + HOUR_MS, t0, 5.0),  # reversed
        ("0", "3600000", "5"),
        None,
    ]
    baseline = estimate_spend_run_rate(good, t_ref, birth_censor=False)
    mixed = estimate_spend_run_rate(
        [*garbage_items, *good, *reversed(good)], t_ref, birth_censor=False
    )
    assert baseline is not None and mixed is not None
    assert math.isclose(mixed["daily_usd"], baseline["daily_usd"], rel_tol=1e-9)

    for bad_ref in (None, True, False, "abc", float("nan"), float("inf"), -float("inf")):
        assert estimate_spend_run_rate(good, bad_ref) is None
    assert estimate_spend_run_rate(None, t_ref) is None
    assert estimate_spend_run_rate([], t_ref) is None
    assert estimate_spend_run_rate(garbage_items, t_ref) is None


def test_generator_segments_and_overlaps_are_supported_without_double_count() -> None:
    t0 = 1_790_000_000_000
    t_ref = t0 + 48 * HOUR_MS
    non_overlap = [(t0, t0 + 24 * HOUR_MS, 120.0), (t0 + 24 * HOUR_MS, t_ref, 120.0)]
    # All pieces share the same $5/h density; overlap trim must remove double-count.
    overlapping = [
        (t0, t0 + 24 * HOUR_MS, 120.0),
        (t0 + 12 * HOUR_MS, t0 + 36 * HOUR_MS, 120.0),
        (t0 + 24 * HOUR_MS, t_ref, 120.0),
    ]
    r1 = estimate_spend_run_rate(iter(non_overlap), t_ref, birth_censor=False)
    r2 = estimate_spend_run_rate((s for s in overlapping), t_ref, birth_censor=False)
    assert r1 is not None and r2 is not None
    assert math.isclose(r1["daily_usd"], 120.0, rel_tol=1e-9)
    assert math.isclose(r2["daily_usd"], 120.0, rel_tol=1e-9)


def test_sufficiency_span_and_coverage_floor() -> None:
    t0 = 1_790_000_000_000
    # 23h of steady spend is withheld at min_span_h=24 even with birth_censor=False.
    segs = [(t0 + h * HOUR_MS, t0 + (h + 1) * HOUR_MS, 5.0) for h in range(23)]
    assert (
        estimate_spend_run_rate(segs, t0 + 23 * HOUR_MS, birth_censor=False, min_span_h=24.0)
        is None
    )
    segs24 = [*segs, (t0 + 23 * HOUR_MS, t0 + 24 * HOUR_MS, 5.0)]
    assert (
        estimate_spend_run_rate(segs24, t0 + 24 * HOUR_MS, birth_censor=False, min_span_h=24.0)
        is not None
    )

    # Tiny isolated island of spend whose kernel coverage is <= COV_FLOOR is withheld.
    tiny = [(t_ref := t0 + 48 * HOUR_MS, t_ref + HOUR_MS, 5.0)]
    # Everything outside 11d lookback is clipped away -> no segments.
    assert estimate_spend_run_rate(tiny, t_ref + 12 * UTC_DAY_MS) is None


def test_time_boundary_helpers_match_utc_datetime() -> None:
    samples = [
        datetime(1970, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 26, 14, 37, 12, tzinfo=timezone.utc),  # Saturday
        datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc),  # Monday midnight
        datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc),  # month 1st
        datetime(2027, 3, 1, 23, 59, 59, tzinfo=timezone.utc),
    ]
    for dt in samples:
        t_ms = int(dt.timestamp() * 1000) + 123
        d0 = utc_midnight_ms(t_ms)
        assert datetime.fromtimestamp(d0 / 1000, timezone.utc) == dt.replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        w0 = monday_ms(t_ms)
        wdt = datetime.fromtimestamp(w0 / 1000, timezone.utc)
        assert wdt.weekday() == 0 and wdt.hour == 0 and wdt.minute == 0 and wdt.second == 0
        assert w0 == d0 - dt.weekday() * UTC_DAY_MS
        m0 = month_start_ms(t_ms)
        mdt = datetime.fromtimestamp(m0 / 1000, timezone.utc)
        assert (mdt.year, mdt.month, mdt.day, mdt.hour) == (dt.year, dt.month, 1, 0)


def test_spend_run_rate_wire_roundtrip_and_validation() -> None:
    rr = SpendRunRate(
        daily_usd=12.5,
        monthly_usd=375.0,
        scope="key",
        basis="openrouter_counter",
        sample_days=3.25,
        as_of_ms=1_790_000_000_000,
    )
    d = rr.to_dict()
    assert set(d) == {"daily_usd", "monthly_usd", "scope", "basis", "sample_days", "as_of_ms"}
    assert SpendRunRate.from_dict(d) == rr
    assert valid_spend_run_rate(rr) == rr
    assert valid_spend_run_rate(d) == rr

    for bad in (
        None,
        "rate",
        {},
        {**d, "daily_usd": float("nan")},
        {**d, "daily_usd": float("inf")},
        {**d, "daily_usd": -0.01},
        {**d, "monthly_usd": -1},
        {**d, "daily_usd": True},
        {**d, "monthly_usd": False},
        {**d, "sample_days": "3"},
        {**d, "as_of_ms": None},
        {**d, "scope": "org"},
        {**d, "scope": 123},
        {**d, "basis": None},
    ):
        assert SpendRunRate.from_dict(bad) is None
        assert valid_spend_run_rate(bad) is None


def test_estimator_throughput_on_2400_segments() -> None:
    import statistics

    t0 = 1_790_000_000_000
    # 2,400 segments over 10 days (~6 min each) at ~$5/h average.
    dt = (10 * 24 * HOUR_MS) / 2400
    segs = [(t0 + i * dt, t0 + (i + 1) * dt, 5.0 * (dt / HOUR_MS)) for i in range(2400)]
    t_ref = t0 + 10 * 24 * HOUR_MS
    estimate_spend_run_rate(segs, t_ref, birth_censor=False)  # warm-up
    # Median of single runs is robust to OS scheduler preemption spikes on a
    # shared CI host while still catching any superlinear algorithm regression.
    samples_ms = []
    for _ in range(15):
        start = time.perf_counter()
        out = estimate_spend_run_rate(segs, t_ref, birth_censor=False)
        assert out is not None
        samples_ms.append((time.perf_counter() - start) * 1000.0)
    median_ms = statistics.median(samples_ms)
    assert median_ms < 50.0, f"median estimate took {median_ms:.2f}ms (budget 50ms)"
