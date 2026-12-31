"""Backend spend run-rate estimation, persistence, and typed wire payload.

Why a dedicated module rather than limits on ``UsageReport``: estimated dollar
run rates are *informational velocity*, never a quota window. Keeping them on
``UsageReport.spend_run_rate`` (and out of ``report.limits``) guarantees routing,
failover, ``usage_health``, ``binding_limit`` and meter tallies never treat a
high burn rate as an exhausted allowance.

Estimator model (``estimate_spend_run_rate``):
- Input is an iterable of ``(a_ms, b_ms, usd)`` intervals where ``usd`` was spent
  uniformly over ``[a_ms, b_ms)``. **Unknown time is omitted, never zero-filled**:
  observation blackouts and balance top-up intervals are simply absent so their
  hours are excluded from the denominator (``obs_h``) instead of diluting the
  rate with fake $0 hours. Real observed idle intervals (polls or hourly buckets
  that genuinely saw $0 spend) ARE passed as ``(a, b, 0.0)`` so vacations and
  quiet stretches pull the run rate down smoothly rather than latching old spend.
- Three trapezoid kernel horizons blend short and medium memory without the
  sawtooth a calendar-day ``usage_daily * 24 / hours_today`` meter suffers at UTC
  midnight, Monday 00:00 UTC and month-1 00:00 UTC:
  ``day (12h, 36h)``, ``d3 (36h, 84h)``, ``d7 (96h, 240h)`` with blend weights
  ``{day: 0.35, d3: 0.30, d7: 0.35}``. Each horizon's blend weight is scaled by
  its observed coverage fraction ``cov = w_obs / w_all`` (dropped when
  ``cov <= COV_FLOOR = 0.10``), and bins are 15 minutes over an 11-day lookback
  (covering the 240h taper plus margin).
- With continuous fine-grained observations, blend the baseline with the
  trimmed current pace (see ``_live_daily_rate``). Explicit kernel weights
  request only the named horizons.
- Monthly figures use a fixed ``MONTH_DAYS = 30.0`` (never calendar-month length,
  which would make monthly run rate jump by 3-10% on the 1st of a 31-day month).
- Sufficiency is strict: ``span_h >= min_span_h`` and total effective horizon
  weight ``wsum > 1e-9``. With ``birth_censor=True`` and ``initial_cum`` at or near
  zero (a brand-new key/wallet), observation starts at the first non-trivial
  positive-spend segment rather than hours of leading zero padding that could
  otherwise make a 2-hour burst look like a 24-hour history. Default
  ``t_obs_start`` is ``merged[0][0]`` — never the lookback floor — so a 2-hour-old
  history has a 2-hour span and is withheld below 24h.
"""

from __future__ import annotations

import bisect
import hashlib
import logging
import math
import os
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

logger = logging.getLogger(__name__)

UTC_DAY_MS = 86_400_000
HOUR_MS = 3_600_000
BIN_MS = 15 * 60_000
BIN_H = BIN_MS / HOUR_MS  # 0.25 hours
LOOKBACK_MS = 11 * UTC_DAY_MS  # 264 h — covers longest taper (240 h) plus margin
MONTH_DAYS = 30.0
DEFAULT_WEIGHTS: dict[str, float] = {"day": 0.35, "d3": 0.30, "d7": 0.35}
HORIZONS_H: dict[str, tuple[float, float]] = {
    "fast": (2.0, 14.0),
    "day": (12.0, 36.0),
    "d3": (36.0, 84.0),
    "d7": (96.0, 240.0),
    "d14": (192.0, 480.0),
}
COV_FLOOR = 0.10

#: SQLite retention and thinning bounds. Twelve days covers the 11-day estimator
#: lookback plus margin; 30-minute thinning past 24h keeps any one series well
#: under 3,000 rows without discarding window-boundary anchors or recent detail.
HISTORY_RETENTION_MS = 12 * UTC_DAY_MS
THIN_AGE_MS = UTC_DAY_MS
THIN_INTERVAL_MS = 30 * 60_000
MAX_ROWS_PER_SERIES = 2500

#: Negligible float noise floor for cumulative USD counters ($0.01). A single vendor
#: `/key` read lagging by cents/dollars is routine upstream caching, not a counter reset.
ANCHOR_EPS_USD = 0.01

#: Poll-to-poll intervals up to this length are observed (their net counter delta IS
#: known from exact endpoint readings, including $0 idle). Longer intervals with zero
#: net change are unobserved client blackouts (lid closed / machine off) and are omitted
#: from both spend and observed-hour coverage rather than diluting velocity with fake
#: $0 hours. 6 h sits above normal 5–30 min CLI polling and keeps 6 h-cadence vacation
#: backtests observed.
GAP_H = 6.0
#: With no observation for longer than this, prior velocity is stale -> withhold (None).
STALE_H = 12.0
#: A counter dip that returns to the pre-drop level within this window is transient
#: vendor cache lag, never a lifetime counter reset.
DIP_RECOVERY_H = 6.0
#: Corroboration needed on the write path to accept a non-window-confirmed reset:
#: at least 3 deep-drop polls spanning >= 1 h without recovering to the old scale.
RESET_MIN_SUSPECT_POLLS = 3
RESET_MIN_SUSTAIN_MS = HOUR_MS
RESET_DROP_FRAC = 0.5
SUSPECT_KIND = "suspect"

# Per-process guards so SQLite schema DDL and Python thinning do not re-run on every
# poll. DDL identity is (device, inode) plus a sqlite_master table check, because
# tmpfs/overlayfs can reuse a deleted DB's inode for a brand-new empty file;
# thinning is scoped per (resolved DB path, series_key).
_SCHEMA_LOCK = threading.Lock()
_INITIALIZED_DBS: dict[str, tuple[int, int]] = {}
_THIN_LOCK = threading.Lock()
_LAST_THIN_MS: dict[tuple[str, str], float] = {}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS anchors (
  series_key TEXT NOT NULL,
  anchor_t_ms INTEGER NOT NULL,
  cum_usd REAL NOT NULL,
  kind TEXT NOT NULL,
  PRIMARY KEY (series_key, anchor_t_ms)
);
CREATE TABLE IF NOT EXISTS balances (
  series_key TEXT NOT NULL,
  t_ms INTEGER NOT NULL,
  bal_usd REAL NOT NULL,
  PRIMARY KEY (series_key, t_ms)
);
CREATE TABLE IF NOT EXISTS quota_samples (
  window_key TEXT NOT NULL,
  resets_ms INTEGER NOT NULL,
  observed_at_ms INTEGER NOT NULL,
  used_ratio REAL NOT NULL,
  PRIMARY KEY (window_key, observed_at_ms)
);
"""

#: ``quota_samples`` (Stage 2 subscription burn) shares this history DB so operators
#: keep one store and one ``PRAGMA user_version`` gate. Its PRIMARY KEY IS the
#: covering btree for ``(window_key, observed_at_ms)`` range reads in chronological
#: order — ``resets_ms`` is a stored attribute, never a filter band, because rolling
#: vendors report a relative ``now + reset_in`` epoch that slides every poll.
#: Every table created by ``SCHEMA_SQL`` (keep in sync when adding tables there).
_SCHEMA_TABLES: tuple[str, ...] = ("anchors", "balances", "quota_samples")
_QUOTA_SAMPLES_PK_COLS = ("window_key", "observed_at_ms")


def _has_history_schema(conn: sqlite3.Connection) -> bool:
    """True when this open connection already has every ``SCHEMA_SQL`` table."""
    placeholders = ",".join("?" for _ in _SCHEMA_TABLES)
    try:
        found = {
            row[0]
            for row in conn.execute(
                f"SELECT name FROM sqlite_master WHERE type='table' "
                f"AND name IN ({placeholders})",
                _SCHEMA_TABLES,
            )
        }
    except sqlite3.OperationalError:
        # Unreadable/empty schema header: fall back to idempotent DDL.
        return False
    return found == set(_SCHEMA_TABLES)


def _quota_samples_pk_ok(conn: sqlite3.Connection) -> bool:
    """True when ``quota_samples`` is absent or has the ``(window_key, observed_at_ms)`` PK."""
    try:
        rows = conn.execute("PRAGMA table_info(quota_samples)").fetchall()
    except sqlite3.OperationalError:
        return False
    if not rows:
        return True
    pk_cols = tuple(str(r[1]) for r in sorted((r for r in rows if r[5]), key=lambda r: r[5]))
    return pk_cols == _QUOTA_SAMPLES_PK_COLS


def valid_spend_run_rate(raw: Any) -> SpendRunRate | None:
    """Validate a ``SpendRunRate`` or its JSON dict into a clean instance, else None.

    Shared by surfaces that render or forward run rates: rejects bools, NaN,
    infinities and negative dollar rates so no surface paints garbage numbers.
    """
    if isinstance(raw, SpendRunRate):
        d: Any = raw.to_dict()
    elif isinstance(raw, dict):
        d = raw
    else:
        return None
    try:
        return SpendRunRate.from_dict(d)
    except Exception:  # noqa: BLE001
        return None


def _kernel_avg(h1: float, h2: float, x0: float, y0: float) -> float:
    """Exact integral of trapezoid ``K(x)`` over ``[x0, y0]`` (age hours before ``t_ref``)."""
    if y0 <= x0 or y0 <= 0 or x0 >= h2:
        return 0.0

    def K(x: float) -> float:
        if x <= h1:
            return 1.0
        if x >= h2:
            return 0.0
        return (h2 - x) / (h2 - h1)

    # K is piecewise linear on [0, h1] and [h1, h2]; split at h1 so the trapezoid
    # rule is exact rather than approximate.
    if x0 < h1 < y0:
        left = (h1 - x0) * 1.0
        right = (y0 - h1) * (1.0 + K(y0)) * 0.5
        return left + right
    return (y0 - x0) * (K(x0) + K(y0)) * 0.5


def _live_daily_rate(
    segments: Sequence[tuple[float, float, float]], t_ref: float, baseline: float
) -> float:
    """Blend in the middle two hours of the last four, ranked by USD/hour.

    Aggregate at the native hourly resolution before trimming so a single
    expensive call or batched charge cannot set the pace. Weight by elapsed
    time: a partial hour enters gradually, not as a full hour at midnight.
    """
    start = t_ref - 4 * HOUR_MS
    end = t_ref
    hours: dict[int, tuple[float, float]] = {}
    for a, b, usd in reversed(segments):
        # Missing time (including top-ups) and coarse counter deltas don't
        # establish a live trend. Retain the coverage-aware baseline instead.
        if b < end or b - a > 1.5 * HOUR_MS:
            return baseline
        cursor = max(start, a)
        while cursor < b:
            hour = int(cursor // HOUR_MS)
            stop = min(b, (hour + 1) * HOUR_MS)
            cost, span = hours.get(hour, (0.0, 0.0))
            hours[hour] = cost + usd * ((stop - cursor) / (b - a)), span + (stop - cursor)
            cursor = stop
        end = a
        if end <= start:
            break
    if end > start:
        return baseline

    rates = sorted((cost * HOUR_MS / span, span / HOUR_MS) for cost, span in hours.values())
    elapsed = middle_usd = 0.0
    for rate, span in rates:
        overlap = min(elapsed + span, 3.0) - max(elapsed, 1.0)
        middle_usd += rate * max(0.0, overlap)
        elapsed += span
    # Let a partial hour move the estimate immediately, but clamp its
    # influence until corroborated: even a 10x outlier can shift the live
    # component by at most 50% / 4 when the other three hours are steady.
    center = middle_usd / 2.0
    live_usd = sum(min(1.5 * center, max(0.5 * center, rate)) * span for rate, span in rates)
    return 0.30 * baseline + 0.70 * (live_usd * 24.0 / 4.0)


def estimate_spend_run_rate(
    segments: Iterable[Any] | None,
    t_ref: Any,
    *,
    weights: Mapping[str, float] | None = None,
    birth_censor: bool = True,
    min_span_h: float = 24.0,
    initial_cum: float | None = None,
    obs_windows: Iterable[Any] | None = None,
    last_obs_ms: Any = None,
    stale_after_h: float | None = None,
) -> dict[str, float] | None:
    """Return ``{daily_usd, monthly_usd, sample_days}`` or ``None`` when insufficient.

    Pure function of ``segments`` and ``t_ref`` (epoch ms) — never reads SQLite,
    analytics.db, wall-clock time, or global state. Malformed entries (NaN, inf,
    booleans, negatives, non-3-tuples, ``None``) are skipped, never raised on.

    Optional coverage parameters (defaults reproduce the original golden behavior):
    - ``obs_windows``: explicit ``(a_ms, b_ms)`` observed-time intervals when spend
      segments also carry cross-gap mass that is not observed hourly support. When
      given, ``obs_h`` and ``span_h``/``sample_days`` come from ``obs_windows``
      overlap (never wall-clock ``t_ref - first_anchor``), so advancing ``t_ref``
      with no new observations never inflates ``sample_days``.
    - ``last_obs_ms`` + ``stale_after_h``: withhold (``None``) when ``t_ref`` is more
      than ``stale_after_h`` hours past ``last_obs_ms`` (pure trailing silence).
    """
    if (
        t_ref is None
        or isinstance(t_ref, bool)
        or not isinstance(t_ref, (int, float))
        or not math.isfinite(t_ref)
    ):
        return None
    t_ref = float(t_ref)
    if stale_after_h is not None:
        stale_h_f = _finite_float(stale_after_h)
        last_obs_f = _finite_float(last_obs_ms)
        if (
            stale_h_f is not None
            and stale_h_f >= 0.0
            and last_obs_f is not None
            and (t_ref - last_obs_f) > stale_h_f * HOUR_MS
        ):
            return None
    lo_lim = t_ref - LOOKBACK_MS
    use_live = weights is None
    weights = weights or DEFAULT_WEIGHTS

    merged_in: list[tuple[float, float, float]] = []
    if segments is None or isinstance(segments, (str, bytes, dict)):
        return None
    try:
        iterator = iter(segments)
    except TypeError:
        return None
    for item in iterator:
        try:
            a, b, u = item
        except Exception:  # noqa: BLE001 — foreign element shapes are skipped
            continue
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in (a, b, u)
        ):
            continue
        if b <= a or u < 0:
            continue
        a2, b2 = max(a, lo_lim), min(b, t_ref)
        if b2 <= a2:
            continue
        u2 = u * ((b2 - a2) / (b - a)) if (a2 != a or b2 != b) else u
        merged_in.append((float(a2), float(b2), float(u2)))
    if not merged_in:
        return None
    merged_in.sort(key=lambda s: (s[0], s[1]))

    # Defensive overlap trim: double-counting mass on overlapping intervals
    # would inflate the numerator without adding observed hours.
    merged: list[tuple[float, float, float]] = []
    last_end: float | None = None
    for a, b, u in merged_in:
        if last_end is not None and a < last_end:
            if b <= last_end:
                continue
            u = u * ((b - last_end) / (b - a))
            a = last_end
        merged.append((a, b, u))
        last_end = b

    t_obs_start = merged[0][0]
    can_censor = birth_censor and (initial_cum is None or initial_cum <= 1e-9)
    if can_censor:
        for a, b, u in merged:
            if u > 1e-6:
                t_obs_start = a
                break

    n_bins = int(math.ceil(LOOKBACK_MS / BIN_MS))  # 1056
    base_bin = int(lo_lim // BIN_MS)
    spend = [0.0] * n_bins  # USD in bin k within [t_obs_start, t_ref]
    obs_h = [0.0] * n_bins  # observed hours in bin k within [t_obs_start, t_ref]

    obs_m: list[tuple[float, float]] = []
    if obs_windows is None:
        span_h = (t_ref - t_obs_start) / HOUR_MS
        if span_h < min_span_h or span_h <= 0:
            return None
        for a, b, u in merged:
            if b <= t_obs_start:
                continue
            a_eff = max(a, t_obs_start)
            dur = b - a
            k0 = max(0, int(a // BIN_MS) - base_bin)
            k1 = min(n_bins - 1, int((b - 1e-9) // BIN_MS) - base_bin)
            for k in range(k0, k1 + 1):
                bs = (base_bin + k) * BIN_MS
                ov = min(b, bs + BIN_MS) - max(a, bs)
                if ov > 0:
                    spend[k] += u * (ov / dur)
                olo = max(a_eff, bs)
                ohi = min(b, bs + BIN_MS)
                if ohi > olo:
                    v = obs_h[k] + (ohi - olo) / HOUR_MS
                    obs_h[k] = v if v < BIN_H else BIN_H
    else:
        if isinstance(obs_windows, (str, bytes, dict)):
            return None
        try:
            obs_iter = iter(obs_windows)
        except TypeError:
            return None
        obs_in: list[tuple[float, float]] = []
        for item in obs_iter:
            try:
                oa, ob = item
            except Exception:  # noqa: BLE001 — foreign window shapes skipped
                continue
            if any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (oa, ob)
            ):
                continue
            oa_c, ob_c = max(float(oa), t_obs_start), min(float(ob), t_ref)
            if ob_c > oa_c:
                obs_in.append((oa_c, ob_c))
        obs_in.sort()
        for oa, ob in obs_in:
            if obs_m and oa <= obs_m[-1][1]:
                obs_m[-1] = (obs_m[-1][0], max(obs_m[-1][1], ob))
            else:
                obs_m.append((oa, ob))
        # Observed coverage hours, not wall-clock span: empty blackouts and silent
        # tail time after the last observation never inflate sufficiency or sample_days.
        span_h = sum(ob - oa for oa, ob in obs_m) / HOUR_MS
        if span_h < min_span_h or span_h <= 0:
            return None
        for a, b, u in merged:
            dur = b - a
            k0 = max(0, int(a // BIN_MS) - base_bin)
            k1 = min(n_bins - 1, int((b - 1e-9) // BIN_MS) - base_bin)
            for k in range(k0, k1 + 1):
                bs = (base_bin + k) * BIN_MS
                ov = min(b, bs + BIN_MS) - max(a, bs)
                if ov > 0:
                    spend[k] += u * (ov / dur)
        for oa, ob in obs_m:
            k0 = max(0, int(oa // BIN_MS) - base_bin)
            k1 = min(n_bins - 1, int((ob - 1e-9) // BIN_MS) - base_bin)
            for k in range(k0, k1 + 1):
                bs = (base_bin + k) * BIN_MS
                olo = max(oa, bs)
                ohi = min(ob, bs + BIN_MS)
                if ohi > olo:
                    v = obs_h[k] + (ohi - olo) / HOUR_MS
                    obs_h[k] = v if v < BIN_H else BIN_H

    num = wsum = 0.0
    for hn, bw in weights.items():
        if not isinstance(bw, (int, float)) or isinstance(bw, bool) or not math.isfinite(bw):
            continue
        if bw <= 0 or hn not in HORIZONS_H:
            continue
        h1, h2 = HORIZONS_H[hn]
        w_all = w_obs = usd_w = 0.0
        for k in range(n_bins):
            bs_edge = lo_lim + k * BIN_MS
            be_edge = bs_edge + BIN_MS
            # Bin age span before t_ref (clipped to [0, h2]).
            x0 = max(0.0, (t_ref - be_edge) / HOUR_MS)
            y0 = min(h2, (t_ref - bs_edge) / HOUR_MS)
            if y0 <= x0:
                continue
            kh = _kernel_avg(h1, h2, x0, y0)
            w_all += kh
            oh = obs_h[k]
            if oh > 0.0:
                wk = kh * (oh / BIN_H)
                w_obs += wk
                # Average USD per observed hour inside this bin, weighted by
                # this bin's observed share of the horizon's kernel weight.
                usd_w += (spend[k] / oh) * wk
        if w_all <= 0 or w_obs <= 0:
            continue
        rate_day = (usd_w / w_obs) * 24.0
        cov = min(1.0, w_obs / w_all)
        q = 0.0 if cov <= COV_FLOOR else cov
        if q <= 0.0:
            continue
        num += bw * q * rate_day
        wsum += bw * q
    if wsum <= 1e-9:
        return None
    daily = num / wsum
    if use_live and (
        obs_windows is None
        or (obs_m and obs_m[-1][0] <= t_ref - 4 * HOUR_MS and obs_m[-1][1] == t_ref)
    ):
        # An open billing bucket may still be waiting for its first charge.
        # Keep its exact mass in the baseline, but use completed buckets for
        # the short trend. Counter polls instead observe actual elapsed time.
        live_end = t_ref
        # Identify hourly grids from the segments themselves, so raw scans and
        # rollups with identical support cannot disagree about the open hour.
        last_start, last_end, _ = merged[-1]
        if (
            obs_windows is None
            and last_end == t_ref
            and last_end - last_start < HOUR_MS
            and len(merged) >= 5
            and all(
                a == last_start - i * HOUR_MS and b - a == HOUR_MS
                for i, (a, b, _) in enumerate(reversed(merged[-5:-1]), 1)
            )
        ):
            live_end = last_start
            merged.pop()
        daily = _live_daily_rate(merged, live_end, daily)
    if not math.isfinite(daily) or daily < 0.0:
        return None
    return {
        "daily_usd": daily,
        "monthly_usd": daily * MONTH_DAYS,
        "sample_days": span_h / 24.0,
    }


def _finite_float(value: Any) -> float | None:
    """Non-bool finite float or ``None`` (booleans are never dollars or ms)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except (OverflowError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _non_negative_float(value: Any) -> float | None:
    out = _finite_float(value)
    return out if out is not None and out >= 0.0 else None


@dataclass(frozen=True)
class SpendRunRate:
    """Estimated spend velocity on a user's OWN key/account spend, in USD.

    ``scope`` is ``"key"`` for single-API-key spend or ``"account"`` for the
    signed-in user's own wallet/account spend (never total organization spend).
    ``basis`` is an opaque provenance tag (``"openrouter_counter"``,
    ``"radient_spend_series"``, ``"balance_drawdown"``) for diagnostics/UI copy,
    never parsed as user-facing text.
    """

    daily_usd: float
    monthly_usd: float
    scope: str
    basis: str
    sample_days: float
    as_of_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "daily_usd": self.daily_usd,
            "monthly_usd": self.monthly_usd,
            "scope": self.scope,
            "basis": self.basis,
            "sample_days": self.sample_days,
            "as_of_ms": self.as_of_ms,
        }

    @classmethod
    def from_dict(cls, data: Any) -> SpendRunRate | None:
        return coerce_spend_run_rate(data)


def coerce_spend_run_rate(value: Any) -> SpendRunRate | None:
    """Validate a ``SpendRunRate`` or JSON dict into a clean instance, or ``None``.

    Rejects booleans, NaN/inf, negative rates/durations, and unknown scopes so a
    corrupt cache row or foreign payload never paints ``$nan`` or ``$-5.00``.
    """
    if value is None:
        return None
    if isinstance(value, SpendRunRate):
        getter = lambda k: getattr(value, k)  # noqa: E731
    elif isinstance(value, Mapping):
        getter = value.get
    else:
        return None
    daily = _non_negative_float(getter("daily_usd"))
    monthly = _non_negative_float(getter("monthly_usd"))
    sample_days = _non_negative_float(getter("sample_days"))
    as_of = _non_negative_float(getter("as_of_ms"))
    scope = getter("scope")
    basis = getter("basis")
    if daily is None or monthly is None or sample_days is None or as_of is None:
        return None
    if scope not in ("key", "account") or not isinstance(basis, str) or not basis:
        return None
    return SpendRunRate(
        daily_usd=daily,
        monthly_usd=monthly,
        scope=scope,
        basis=basis,
        sample_days=sample_days,
        as_of_ms=int(as_of),
    )


# ---------------------------------------------------------------------------
# Window-boundary clock helpers (all UTC)
# ---------------------------------------------------------------------------


def utc_midnight_ms(t_ms: int | float) -> int:
    """00:00 UTC on the UTC calendar day containing ``t_ms`` (epoch ms)."""
    return int(math.floor(t_ms / UTC_DAY_MS) * UTC_DAY_MS)


def monday_ms(t_ms: int | float) -> int:
    """ISO Monday 00:00 UTC on or before ``t_ms`` (epoch ms).

    ``1970-01-01`` was a Thursday: with Monday=0..Sunday=6 its weekday index is
    3, hence ``(epoch_day + 3) % 7``.
    """
    d0 = utc_midnight_ms(t_ms)
    epoch_day = d0 // UTC_DAY_MS
    wd = (epoch_day + 3) % 7
    return d0 - wd * UTC_DAY_MS


def month_start_ms(t_ms: int | float) -> int:
    """First day of the UTC calendar month containing ``t_ms`` at 00:00:00.000."""
    dt = datetime.fromtimestamp(t_ms / 1000.0, timezone.utc)
    start = dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return int(start.timestamp() * 1000)


def parse_iso_ms(value: Any) -> int | None:
    """RFC3339/ISO-8601 timestamp string to epoch ms, or ``None`` on garbage."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return int(parsed.timestamp() * 1000)
    except (ValueError, OverflowError):
        return None


def series_key_hash(*parts: str) -> str:
    """Stable non-PII SHA-256 hex identifier for a series (never raw token)."""
    material = "\x00".join(parts).encode("utf-8", "replace")
    return hashlib.sha256(material).hexdigest()


# ---------------------------------------------------------------------------
# Tiny dedicated SQLite store (spend_history.db under config_dir())
# ---------------------------------------------------------------------------


def default_spend_history_path() -> Path:
    """``spend_history.db`` in lop's config dir (honours ``LOCAL_OPERATOR_CONFIG_DIR``)."""
    from local_operator.paths import config_dir

    return config_dir() / "spend_history.db"


def _open_history_db(path: Path | None, timeout_s: float) -> sqlite3.Connection:
    db_file = path if path is not None else default_spend_history_path()
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file), timeout=timeout_s)
    try:
        busy_ms = max(1, int(timeout_s * 1000))
        conn.execute(f"PRAGMA busy_timeout={busy_ms}")
        conn.execute("PRAGMA journal_mode=WAL")
        # Same durability contract as `usage_cache.db`: best-effort derived state
        # that is rebuilt from upstream on the next poll, so NORMAL avoids an fsync
        # per short-lived transaction without sacrificing WAL atomicity.
        conn.execute("PRAGMA synchronous=NORMAL")
        resolved = os.path.abspath(str(db_file))
        with _SCHEMA_LOCK:
            st = os.stat(resolved) if os.path.exists(resolved) else None
            ident = (st.st_dev, st.st_ino) if st is not None else None
            cached = ident is not None and _INITIALIZED_DBS.get(resolved) == ident
            if not (cached and _has_history_schema(conn)):
                # Pre-release branch builds briefly created ``quota_samples`` with
                # ``resets_ms`` inside the PK. ``CREATE IF NOT EXISTS`` cannot alter
                # a PK in place, so recreate ONLY that disposable sample cache when
                # its PK shape is wrong; ``anchors``/``balances`` are never touched.
                if not _quota_samples_pk_ok(conn):
                    with conn:
                        conn.execute("DROP TABLE IF EXISTS quota_samples")
                # SCHEMA_SQL uses CREATE TABLE IF NOT EXISTS, so re-running it is safe.
                conn.executescript(SCHEMA_SQL)
                st_after = os.stat(resolved)
                _INITIALIZED_DBS[resolved] = (st_after.st_dev, st_after.st_ino)
    except BaseException:
        # Close immediately on corrupt/locked open so failed polls never leak fds.
        conn.close()
        raise
    return conn


def _thin_points(
    points: list[tuple[int, str]],
    now_ms: int,
) -> set[int]:
    """Timestamps to KEEP when thinning one series older than 24h.

    Always keeps the earliest retained point (preserves initial cumulative and
    observation span), every ``window`` boundary anchor, and every point from the
    last 24h. Older non-window points are kept at >= 30-minute spacing, with a
    hard cap at ``MAX_ROWS_PER_SERIES`` (< 3,000).
    """
    if not points:
        return set()
    recent_cut = now_ms - THIN_AGE_MS
    keep: set[int] = set()
    last_thinned_t: int | None = None
    first_t = points[0][0]
    for t, kind in points:
        if kind == "window" or t >= recent_cut or t == first_t:
            keep.add(t)
        elif last_thinned_t is None or t - last_thinned_t >= THIN_INTERVAL_MS:
            keep.add(t)
            last_thinned_t = t
    if len(keep) > MAX_ROWS_PER_SERIES:
        # Prefer shedding oldest non-window rows; keep the newest MAX rows plus
        # window anchors so recency and exact boundaries survive.
        mandatory = {t for t, kind in points if kind == "window"}
        optional = sorted(keep - mandatory, reverse=True)
        allowed_optional = max(0, MAX_ROWS_PER_SERIES - len(mandatory))
        keep = mandatory | set(optional[:allowed_optional])
        if not keep and points:
            keep = {points[-1][0]}
    return keep


def _should_thin_series(db_path: Path | None, series_key: str, now_ms: int, row_count: int) -> bool:
    """Run Python thinning at most hourly per (DB, series), or past the row high-water mark.

    Retention deletion itself still runs on EVERY poll; this only gates the O(rows)
    Python pass. Uses the series clock ``now_ms`` so simulated-time backtests advance
    the cadence deterministically.
    """
    key = (
        os.path.abspath(str(db_path)) if db_path is not None else str(default_spend_history_path()),
        series_key,
    )
    with _THIN_LOCK:
        last = _LAST_THIN_MS.get(key)
        due = last is None or now_ms - last >= HOUR_MS or now_ms < last
        if due or row_count > MAX_ROWS_PER_SERIES:
            _LAST_THIN_MS[key] = now_ms
            return True
        return False


def _prune_anchors(
    conn: sqlite3.Connection, series_key: str, now_ms: int, *, thin: bool = True
) -> None:
    cutoff = now_ms - HISTORY_RETENTION_MS
    conn.execute(
        "DELETE FROM anchors WHERE series_key = ? AND anchor_t_ms < ?", (series_key, cutoff)
    )
    if not thin:
        return
    rows = conn.execute(
        "SELECT anchor_t_ms, kind FROM anchors WHERE series_key = ? ORDER BY anchor_t_ms ASC",
        (series_key,),
    ).fetchall()
    points = [(int(r[0]), str(r[1])) for r in rows]
    keep = _thin_points(points, now_ms)
    doomed = [t for t, _ in points if t not in keep]
    for start in range(0, len(doomed), 500):
        chunk = doomed[start : start + 500]
        placeholders = ",".join("?" for _ in chunk)
        conn.execute(
            f"DELETE FROM anchors WHERE series_key = ? AND anchor_t_ms IN ({placeholders})",
            (series_key, *chunk),
        )


def _prune_balances(
    conn: sqlite3.Connection, series_key: str, now_ms: int, *, thin: bool = True
) -> None:
    cutoff = now_ms - HISTORY_RETENTION_MS
    conn.execute("DELETE FROM balances WHERE series_key = ? AND t_ms < ?", (series_key, cutoff))
    if not thin:
        return
    rows = conn.execute(
        "SELECT t_ms, 'balance' FROM balances WHERE series_key = ? ORDER BY t_ms ASC",
        (series_key,),
    ).fetchall()
    points = [(int(r[0]), str(r[1])) for r in rows]
    keep = _thin_points(points, now_ms)
    doomed = [t for t, _ in points if t not in keep]
    for start in range(0, len(doomed), 500):
        chunk = doomed[start : start + 500]
        placeholders = ",".join("?" for _ in chunk)
        conn.execute(
            f"DELETE FROM balances WHERE series_key = ? AND t_ms IN ({placeholders})",
            (series_key, *chunk),
        )


# ---------------------------------------------------------------------------
# Provider history builders
# ---------------------------------------------------------------------------


def _clean_anchor_run(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Filter ``(t, cum)`` points to a monotonic run without transient stale-read dips.

    Why: OpenRouter `/key` responses are cached upstream, so an isolated poll can
    report a cumulative counter from an hour or more earlier before the next poll
    returns to the true curve. Treating every tiny non-monotonic point as a full
    lifetime reset erased days of clean history for ~24h.

    Rules (general, never keyed to test values):
    - Points within ``ANCHOR_EPS_USD`` of the running clean value are kept.
    - A drop episode that recovers to the pre-drop level within ``DIP_RECOVERY_H``
      hours is transient lag: skip the dip/lag points and bridge from the last
      good anchor to the recovering good anchor. Segment builders then take the
      exact net delta between those good endpoints, conserving mass with no
      invented negative spend.
    - A drop with no recovery within ``DIP_RECOVERY_H`` (and at least
      ``DIP_RECOVERY_H`` of subsequent observations below the prior peak) is a
      confirmed non-recovering reset: start a fresh monotonic run at that point.
    - A drop near the tail without enough subsequent observations to confirm
      non-recovery (and without window-sum corroboration on the write path) is
      held out of ``clean`` rather than wiping history or appending negative
      segments.
    """
    clean_in: list[tuple[float, float]] = []
    seen_t: set[float] = set()
    for t_raw, c_raw in sorted(points, key=lambda p: p[0]):
        if not (math.isfinite(t_raw) and math.isfinite(c_raw)) or t_raw in seen_t:
            continue
        seen_t.add(t_raw)
        clean_in.append((float(t_raw), float(c_raw)))
    if not clean_in:
        return []

    clean: list[tuple[float, float]] = []
    n = len(clean_in)
    recovery_horizon_ms = DIP_RECOVERY_H * HOUR_MS
    for i in range(n):
        t, c = clean_in[i]
        if not clean or c >= clean[-1][1] - ANCHOR_EPS_USD:
            clean.append((t, c))
            continue
        peak_c = clean[-1][1]
        recovery_t: float | None = None
        for j in range(i, n):
            if clean_in[j][1] >= peak_c - ANCHOR_EPS_USD:
                recovery_t = clean_in[j][0]
                break
        if recovery_t is not None and (recovery_t - t) <= recovery_horizon_ms:
            continue
        unrecovered_ms = (recovery_t if recovery_t is not None else clean_in[-1][0]) - t
        if unrecovered_ms >= recovery_horizon_ms:
            clean = [(t, c)]
        # Otherwise keep skipping below-peak points until recovery or confirmation.
    return clean


def consecutive_anchor_segments(
    points: Sequence[tuple[float, float]],
) -> tuple[list[tuple[float, float, float]], float]:
    """Build ``(a, b, usd)`` deltas from the last clean monotonic run of ``(t, cum)``.

    Transient dips that recover within ``DIP_RECOVERY_H`` are skipped so their
    neighbors bridge with exact net delta ``c_next - c_prev`` over ``t_next - t_prev``;
    a confirmed non-recovering reset starts a fresh run at the reset anchor so
    pre-reset and post-reset scales are never subtracted across one another and
    no segment ever carries negative spend. Returns ``(segments, initial_cum)``.
    """
    run = _clean_anchor_run(points)
    if not run:
        return [], 0.0
    segs = [
        (run[j - 1][0], run[j][0], max(0.0, run[j][1] - run[j - 1][1]))
        for j in range(1, len(run))
        if run[j][0] > run[j - 1][0]
    ]
    return segs, run[0][1]


def _reset_corroborated_by_windows(
    u_now: float, last_c: float, windows: Iterable[tuple[int, float | None]]
) -> bool:
    """True when same-payload window sums independently place ``u_now`` on a reset scale.

    After a real lifetime counter reset to ~0, spend accrued since window start
    (``usage_daily``/``usage_weekly``/``usage_monthly``) is ONLY post-reset spend, so
    implied cumulative-at-window-start anchors ``u_now - u_win`` collapse near zero
    relative to the prior counter ``last_c``. A stale ``usage`` read paired with fresh
    window sums leaves ``ca`` near pre-reset cumulative levels and fails this check.
    """
    cas: list[float] = []
    for _wb, u_win in windows:
        if u_win is None:
            continue
        if u_win < 0.0 or u_win > u_now + ANCHOR_EPS_USD:
            return False
        cas.append(max(0.0, u_now - u_win))
    if not cas:
        return False
    ceiling = max(1.0, 0.05 * last_c)
    return all(ca <= ceiling for ca in cas)


def _counter_segments_and_windows(
    run: list[tuple[float, float]],
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float]], float]:
    """Split a clean monotonic ``(t, cum)`` run into spend segments and observed windows.

    Intervals observed at normal poll cadence (``<= GAP_H``) are observed whether
    their delta is positive or zero (observed idle decays toward $0). Longer gaps
    with net counter growth carry exact endpoint net spend mass (spread uniformly
    over the gap so density is smooth and non-negative) and count as observed
    endpoint-bounded intervals. Longer gaps with negligible counter change are
    unobserved client blackouts: omitted from BOTH spend and ``obs_windows`` so
    they neither dilute velocity with fake $0 hours nor inflate ``sample_days``.
    """
    segs: list[tuple[float, float, float]] = []
    obs_windows: list[tuple[float, float]] = []
    for j in range(1, len(run)):
        ta, ca = run[j - 1]
        tb, cb = run[j]
        if tb <= ta:
            continue
        delta = cb - ca
        if (tb - ta) <= GAP_H * HOUR_MS or delta > ANCHOR_EPS_USD:
            segs.append((ta, tb, max(0.0, delta)))
            obs_windows.append((ta, tb))
    initial_cum = run[0][1] if run else 0.0
    return segs, obs_windows, initial_cum


def _openrouter_estimate_from_rows(
    clean_rows: Mapping[int, tuple[float, str]],
    t_ref: float,
    *,
    last_obs_ms: float | None = None,
) -> SpendRunRate | None:
    """Estimate OpenRouter run rate from clean stored anchors at reference time ``t_ref``."""
    run_t_c = _clean_anchor_run([(t, v[0]) for t, v in clean_rows.items()])
    segs, obs_windows, initial_cum = _counter_segments_and_windows(run_t_c)
    if last_obs_ms is None:
        poll_ts = [t for t, (_c, kind) in clean_rows.items() if kind == "poll"]
        last_obs_ms = float(max(poll_ts)) if poll_ts else None
    est = estimate_spend_run_rate(
        segs,
        t_ref,
        birth_censor=True,
        min_span_h=24.0,
        initial_cum=initial_cum,
        obs_windows=obs_windows,
        last_obs_ms=last_obs_ms,
        stale_after_h=STALE_H,
    )
    if est is None:
        return None
    return SpendRunRate(
        daily_usd=est["daily_usd"],
        monthly_usd=est["monthly_usd"],
        scope="key",
        basis="openrouter_counter",
        sample_days=est["sample_days"],
        as_of_ms=int(t_ref),
    )


def openrouter_run_rate(
    secret: str,
    t_ms: int | float,
    usage: Any,
    usage_daily: Any,
    usage_weekly: Any,
    usage_monthly: Any,
    *,
    db_path: Path | None = None,
    db_timeout: float = 5.0,
) -> SpendRunRate | None:
    """Persist OpenRouter key counter/window anchors and estimate key run rate.

    ``/api/v1/key`` exposes lifetime ``usage`` plus UTC ``usage_daily``,
    ``usage_weekly`` (Monday 00:00 UTC) and ``usage_monthly`` sums — exact
    cumulative anchors at today's midnight, this week's Monday and this month's
    1st via ``usage - usage_<window>``. Persisting those window anchors with
    ``INSERT OR IGNORE`` keeps them across polls and across rollovers.

    Stale vendor reads: ``series_key`` is bound to ``secret`` so key rotation gets a
    fresh series. A single poll regressing below the last accepted poll anchor is
    never trusted as a lifetime reset without corroboration — either same-payload
    window sums collapsing to post-reset scale or sustained deep-drop polls across
    multiple samples. Uncorroborated regressed polls are recorded only as non-anchor
    ``kind='suspect'`` metadata (removed once a poll recovers) so monotonic anchors
    and the returned estimate stay intact and finite. Confirmed resets clear the old
    counter epoch for this series so post-reset estimation starts cleanly.
    Never raises on storage failure.
    """
    t_f = _finite_float(t_ms)
    u_now = _non_negative_float(usage)
    if not isinstance(secret, str) or not secret or t_f is None or u_now is None:
        return None
    t_int = int(t_f)
    skey = series_key_hash("openrouter", secret)

    try:
        conn = _open_history_db(db_path, db_timeout)
        try:
            lo_ms = t_int - HISTORY_RETENTION_MS
            rows_all = conn.execute(
                "SELECT anchor_t_ms, cum_usd, kind FROM anchors"
                " WHERE series_key = ? AND anchor_t_ms >= ? AND anchor_t_ms <= ?"
                " ORDER BY anchor_t_ms ASC",
                (skey, lo_ms, t_int),
            ).fetchall()
            clean_existing: dict[int, tuple[float, str]] = {}
            suspect_rows: list[tuple[int, float]] = []
            for r_t, r_c, r_kind in rows_all:
                kind = str(r_kind)
                if kind == SUSPECT_KIND:
                    suspect_rows.append((int(r_t), float(r_c)))
                elif kind in ("poll", "window"):
                    clean_existing[int(r_t)] = (float(r_c), kind)

            poll_points = sorted(
                (t, v[0]) for t, v in clean_existing.items() if v[1] == "poll" and t < t_int
            )
            last_poll_c = poll_points[-1][1] if poll_points else None
            prior_clean_run = _clean_anchor_run([(t, v[0]) for t, v in clean_existing.items()])
            run_last_c = prior_clean_run[-1][1] if prior_clean_run else last_poll_c
            already_poll_at_t = t_int in clean_existing and clean_existing[t_int][1] == "poll"

            raw_windows = (
                (utc_midnight_ms(t_int), _non_negative_float(usage_daily)),
                (monday_ms(t_int), _non_negative_float(usage_weekly)),
                (month_start_ms(t_int), _non_negative_float(usage_monthly)),
            )

            regresses = (
                not already_poll_at_t
                and last_poll_c is not None
                and u_now < last_poll_c - ANCHOR_EPS_USD
            )
            confirmed_reset = False
            insert_suspect = False
            if regresses and last_poll_c is not None:
                base_c = run_last_c if run_last_c is not None else last_poll_c
                if _reset_corroborated_by_windows(u_now, base_c, raw_windows):
                    confirmed_reset = True
                elif u_now <= RESET_DROP_FRAC * base_c:
                    prior_deep_ts = [
                        ts
                        for ts, cs in suspect_rows
                        if cs <= RESET_DROP_FRAC * base_c
                        and ts < t_int
                        and (t_int - ts) <= HISTORY_RETENTION_MS
                    ]
                    all_ts = [*prior_deep_ts, t_int]
                    if (
                        len(all_ts) >= RESET_MIN_SUSPECT_POLLS
                        and (max(all_ts) - min(all_ts)) >= RESET_MIN_SUSTAIN_MS
                    ):
                        confirmed_reset = True
                if not confirmed_reset:
                    insert_suspect = True

            if confirmed_reset:
                # New counter epoch: pre-reset cumulative anchors belong to a wiped
                # counter scale, so drop only THIS series' old anchors (indexed by
                # series_key) and start clean at the corroborated reset observation.
                conn.execute("DELETE FROM anchors WHERE series_key = ?", (skey,))
                clean_existing.clear()
                conn.execute(
                    "INSERT OR IGNORE INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
                    " VALUES (?, ?, ?, 'poll')",
                    (skey, t_int, u_now),
                )
                clean_existing[t_int] = (u_now, "poll")
            elif insert_suspect:
                # Non-anchor metadata only: never pollutes monotonic poll anchors.
                conn.execute(
                    "INSERT OR REPLACE INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
                    " VALUES (?, ?, ?, ?)",
                    (skey, t_int, u_now, SUSPECT_KIND),
                )
            else:
                if suspect_rows:
                    # A poll recovered to the prior trajectory (or is not below it):
                    # pending dip candidates are disproved as resets.
                    conn.execute(
                        "DELETE FROM anchors WHERE series_key = ? AND kind = ?",
                        (skey, SUSPECT_KIND),
                    )
                # OR IGNORE: two concurrent readers of the same instant never fight,
                # and a stored exact anchor at this ms is never overwritten.
                conn.execute(
                    "INSERT OR IGNORE INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
                    " VALUES (?, ?, ?, 'poll')",
                    (skey, t_int, u_now),
                )
                if not already_poll_at_t:
                    clean_existing[t_int] = (u_now, "poll")

            if not insert_suspect:
                # Window anchors are derived from this payload's usage; never derive
                # them from a suspect (stale) usage counter.
                existing: dict[int, float] = {t: v[0] for t, v in clean_existing.items()}
                known = sorted(
                    list({t: c for t, c in existing.items() if t != t_int}.items())
                    + [(t_int, u_now)]
                )
                # Sort by boundary timestamp so coincident boundaries (e.g. Monday
                # that is also month-1) resolve deterministically.
                candidates: list[tuple[int, float]] = []
                for wb, u_win in raw_windows:
                    if u_win is None or wb >= t_int:
                        continue
                    ca = u_now - u_win
                    if ca < -ANCHOR_EPS_USD:
                        continue
                    candidates.append((wb, max(0.0, ca)))
                candidates.sort(key=lambda item: item[0])

                for wb, ca in candidates:
                    if wb in existing:
                        # A previously persisted anchor at this boundary is exact
                        # history; never rewrite it with today's lagging sum.
                        continue
                    times = [pt[0] for pt in known]
                    pos = bisect.bisect_left(times, wb)
                    prev_cum = known[pos - 1][1] if pos > 0 else None
                    next_cum = known[pos][1] if pos < len(known) else None
                    # Late-lagging vendor window sums must never inject a backwards
                    # jump against anchors already known on either side.
                    if prev_cum is not None and ca < prev_cum - ANCHOR_EPS_USD:
                        continue
                    if next_cum is not None and ca > next_cum + ANCHOR_EPS_USD:
                        continue
                    conn.execute(
                        "INSERT OR IGNORE INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
                        " VALUES (?, ?, ?, 'window')",
                        (skey, wb, ca),
                    )
                    existing[wb] = ca
                    clean_existing[wb] = (ca, "window")
                    known.insert(pos, (wb, ca))

            thin = _should_thin_series(db_path, skey, t_int, len(clean_existing))
            _prune_anchors(conn, skey, t_int, thin=thin)
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 — persistence must never break usage reporting
        logger.debug("openrouter spend run-rate store unavailable: %s", type(exc).__name__)
        return None

    # No $0.00/day flash for a brand-new key with zero lifetime spend: withhold until
    # real positive spend is observed and passes observed-span sufficiency.
    if u_now <= 0.0:
        run_t_c = _clean_anchor_run([(t, v[0]) for t, v in clean_existing.items()])
        if not any(cb - ca > ANCHOR_EPS_USD for (_, ca), (_, cb) in zip(run_t_c, run_t_c[1:])):
            return None

    # At reopen we just observed the vendor at t_f, so the reference is fresh; stored
    # history read at a later t_ref without new polls uses _openrouter_estimate_from_rows.
    return _openrouter_estimate_from_rows(clean_existing, t_f, last_obs_ms=t_f)


def balance_drawdown_run_rate(
    provider: str,
    secret: str,
    t_ms: int | float,
    bal_usd: Any,
    *,
    db_path: Path | None = None,
    db_timeout: float = 5.0,
) -> SpendRunRate | None:
    """Record a USD wallet balance sample and estimate spend from drawdowns.

    Between two observations ``b_prev -> b_cur``:
    - ``drop = b_prev - b_cur >= -1e-9``: known net spend ``max(0, drop)`` over
      ``[t_prev, t_cur]`` (including real idle intervals where ``drop == 0``).
    - ``drop < -1e-9``: balance ROSE — a top-up or grant happened inside the
      interval, so net spend inside it is UNKNOWN. The interval is OMITTED from
      ``segments`` (never treated as $0 and never negative); coverage-weighted
      horizons normalize only over observed hours.
    Scope is ``"account"`` because the USD wallet belongs to the account rather
    than one API key. Never raises on storage failure.
    """
    t_f = _finite_float(t_ms)
    bal = _non_negative_float(bal_usd)
    if not isinstance(provider, str) or not provider or not isinstance(secret, str):
        return None
    if t_f is None or bal is None:
        return None
    t_int = int(t_f)
    skey = series_key_hash(provider, "balance_usd", secret)

    lo_ms = t_int - HISTORY_RETENTION_MS
    try:
        conn = _open_history_db(db_path, db_timeout)
        try:
            bal_map = {
                int(r[0]): float(r[1])
                for r in conn.execute(
                    "SELECT t_ms, bal_usd FROM balances"
                    " WHERE series_key = ? AND t_ms >= ? AND t_ms <= ?",
                    (skey, lo_ms, t_int),
                ).fetchall()
            }
            conn.execute(
                "INSERT OR REPLACE INTO balances (series_key, t_ms, bal_usd) VALUES (?, ?, ?)",
                (skey, t_int, bal),
            )
            bal_map[t_int] = bal
            thin = _should_thin_series(db_path, skey, t_int, len(bal_map))
            _prune_balances(conn, skey, t_int, thin=thin)
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 — persistence must never break usage reporting
        logger.debug("balance drawdown store unavailable: %s", type(exc).__name__)
        return None

    samples = [(float(t), bal_map[t]) for t in sorted(bal_map)]
    segs: list[tuple[float, float, float]] = []
    obs_windows: list[tuple[float, float]] = []
    for idx in range(1, len(samples)):
        t_prev, b_prev = samples[idx - 1]
        t_cur, b_cur = samples[idx]
        if t_cur <= t_prev:
            continue
        drop = b_prev - b_cur
        # Balance increase: top-up/grant interval omitted from both spend and
        # observed coverage as unknown net spend. Long zero-change gaps are client
        # blackouts omitted from coverage; short zero-change polls are observed idle.
        if drop >= -1e-9 and ((t_cur - t_prev) <= GAP_H * HOUR_MS or drop > ANCHOR_EPS_USD):
            segs.append((t_prev, t_cur, max(0.0, drop)))
            obs_windows.append((t_prev, t_cur))
    est = estimate_spend_run_rate(
        segs,
        t_f,
        birth_censor=False,
        min_span_h=24.0,
        obs_windows=obs_windows,
        last_obs_ms=samples[-1][0] if samples else None,
        stale_after_h=STALE_H,
    )
    if est is None:
        return None
    return SpendRunRate(
        daily_usd=est["daily_usd"],
        monthly_usd=est["monthly_usd"],
        scope="account",
        basis="balance_drawdown",
        sample_days=est["sample_days"],
        as_of_ms=t_int,
    )


def _bucket_spend_points(buckets: Any) -> list[tuple[int, float]]:
    """Validated ``(bucket_start_ms, total_cost_usd)`` pairs from hourly buckets."""
    if not isinstance(buckets, list):
        return []
    out: list[tuple[int, float]] = []
    for item in buckets:
        if not isinstance(item, dict):
            continue
        ts = parse_iso_ms(item.get("timestamp"))
        cost = _non_negative_float(item.get("total_cost"))
        if ts is None or cost is None:
            continue
        out.append((ts, cost))
    return out


def radient_spend_summary(buckets: Any, t_ref_ms: int) -> tuple[float, float, float]:
    """Return ``(last_30d_usd, last_24h_usd, last_7d_usd)`` from hourly buckets.

    All three windows use the SAME half-open trailing convention ``[t_ref - N, t_ref)``
    (N = 30 days, 24 hours, 7 days) so boundary buckets are never counted twice and a
    partial current hour is never double-counted. The 30-day headline is ALWAYS the
    trailing 30-day window — never the full 35-day fetch as a fallback when 30d is empty.
    """
    pts = _bucket_spend_points(buckets)
    last_30d = sum(c for ts, c in pts if t_ref_ms - 30 * UTC_DAY_MS <= ts < t_ref_ms)
    last_24h = sum(c for ts, c in pts if t_ref_ms - 24 * HOUR_MS <= ts < t_ref_ms)
    last_7d = sum(c for ts, c in pts if t_ref_ms - 7 * UTC_DAY_MS <= ts < t_ref_ms)
    return last_30d, last_24h, last_7d


def radient_series_run_rate(
    buckets: Any,
    t_ref_ms: int | float,
    *,
    scope: str,
) -> SpendRunRate | None:
    """Estimate run rate from hourly ``/me/spend/series`` buckets.

    Every bucket is server-observed spend. Missing hour buckets between the first
    returned bucket and ``t_ref_ms`` are densified with ``0.0`` spend so a sparse
    server payload behaves identically to zero-filled buckets during idle stretches;
    hours before the first returned bucket are NEVER synthesized (so pre-birth hours
    never fake ``min_span_h`` sufficiency).

    The current partial bucket has ``total_cost`` equal to spend-to-date, so its
    segment end is clipped directly to ``min(ts + 1h, t_ref_ms)`` while keeping
    ``cost`` unprorated: ``estimate_spend_run_rate`` then sees ``b <= t_ref`` and
    never prorates partial dollars a second time.
    """
    if scope not in ("key", "account"):
        return None
    t_f = _finite_float(t_ref_ms)
    if t_f is None:
        return None
    pts = _bucket_spend_points(buckets)
    if not pts:
        return None
    cost_by_ts: dict[int, float] = {}
    for ts, cost in sorted(pts, key=lambda item: item[0]):
        cost_by_ts.setdefault(ts, cost)
    first_ts = min(cost_by_ts)
    # Hour-aligned grid from the first bucket start up to (not including) t_ref_ms,
    # union any explicit bucket timestamps so irregular vendor grids never drop mass.
    hours: set[int] = {ts for ts in cost_by_ts if first_ts <= ts < t_f}
    cur = first_ts
    while cur < t_f:
        hours.add(cur)
        cur += HOUR_MS
    segs: list[tuple[float, float, float]] = []
    for ts in sorted(hours):
        if ts >= t_f:
            continue
        seg_end = min(float(ts + HOUR_MS), t_f)
        if seg_end <= ts:
            continue
        segs.append((float(ts), seg_end, cost_by_ts.get(ts, 0.0)))
    est = estimate_spend_run_rate(segs, t_f, birth_censor=False, min_span_h=24.0)
    if est is None:
        return None
    return SpendRunRate(
        daily_usd=est["daily_usd"],
        monthly_usd=est["monthly_usd"],
        scope=scope,
        basis="radient_spend_series",
        sample_days=est["sample_days"],
        as_of_ms=int(t_f),
    )
