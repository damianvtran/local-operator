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
import sqlite3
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

ANCHOR_EPS_USD = 1e-6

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
"""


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


def estimate_spend_run_rate(
    segments: Iterable[Any] | None,
    t_ref: Any,
    *,
    weights: Mapping[str, float] | None = None,
    birth_censor: bool = True,
    min_span_h: float = 24.0,
    initial_cum: float | None = None,
) -> dict[str, float] | None:
    """Return ``{daily_usd, monthly_usd, sample_days}`` or ``None`` when insufficient.

    Pure function of ``segments`` and ``t_ref`` (epoch ms) — never reads SQLite,
    analytics.db, wall-clock time, or global state. Malformed entries (NaN, inf,
    booleans, negatives, non-3-tuples, ``None``) are skipped, never raised on.
    """
    if (
        t_ref is None
        or isinstance(t_ref, bool)
        or not isinstance(t_ref, (int, float))
        or not math.isfinite(t_ref)
    ):
        return None
    t_ref = float(t_ref)
    lo_lim = t_ref - LOOKBACK_MS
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

    span_h = (t_ref - t_obs_start) / HOUR_MS
    if span_h < min_span_h or span_h <= 0:
        return None

    n_bins = int(math.ceil(LOOKBACK_MS / BIN_MS))  # 1056
    base_bin = int(lo_lim // BIN_MS)
    spend = [0.0] * n_bins  # USD in bin k within [t_obs_start, t_ref]
    obs_h = [0.0] * n_bins  # observed hours in bin k within [t_obs_start, t_ref]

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
        conn.executescript(SCHEMA_SQL)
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


def _prune_anchors(conn: sqlite3.Connection, series_key: str, now_ms: int) -> None:
    cutoff = now_ms - HISTORY_RETENTION_MS
    conn.execute("DELETE FROM anchors WHERE anchor_t_ms < ?", (cutoff,))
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


def _prune_balances(conn: sqlite3.Connection, series_key: str, now_ms: int) -> None:
    cutoff = now_ms - HISTORY_RETENTION_MS
    conn.execute("DELETE FROM balances WHERE t_ms < ?", (cutoff,))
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


def consecutive_anchor_segments(
    points: list[tuple[float, float]],
) -> tuple[list[tuple[float, float, float]], float]:
    """Build ``(a, b, usd)`` deltas from the last monotonic run of ``(t, cum)``.

    A counter reset (cumulative dropping below a prior anchor by more than
    ``ANCHOR_EPS_USD``) starts a fresh run at the reset anchor so pre-reset and
    post-reset scales are never subtracted across one another and no segment
    ever carries negative spend. Returns ``(segments, initial_cum)``.
    """
    pts = [(float(t), float(c)) for t, c in points]
    start = 0
    for i in range(1, len(pts)):
        if pts[i][1] < pts[i - 1][1] - ANCHOR_EPS_USD:
            start = i
    run = pts[start:]
    if not run:
        return [], 0.0
    segs = [
        (run[j - 1][0], run[j][0], max(0.0, run[j][1] - run[j - 1][1]))
        for j in range(1, len(run))
        if run[j][0] > run[j - 1][0]
    ]
    return segs, run[0][1]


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
    ``INSERT OR IGNORE`` keeps them across polls and across rollovers, so
    consecutive-anchor deltas have a >=24h span on the first poll of an
    established key (outside a boundary's first 24h) and never reset their
    denominator to 24h on a timer. Never raises on storage failure.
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
            # OR IGNORE: two concurrent readers of the same instant never fight,
            # and a stored exact anchor at this ms is never overwritten.
            conn.execute(
                "INSERT OR IGNORE INTO anchors (series_key, anchor_t_ms, cum_usd, kind)"
                " VALUES (?, ?, ?, 'poll')",
                (skey, t_int, u_now),
            )
            lo_ms = t_int - HISTORY_RETENTION_MS
            existing: dict[int, float] = {
                int(r[0]): float(r[1])
                for r in conn.execute(
                    "SELECT anchor_t_ms, cum_usd FROM anchors"
                    " WHERE series_key = ? AND anchor_t_ms >= ? AND anchor_t_ms <= ?",
                    (skey, lo_ms, t_int),
                ).fetchall()
            }
            # Current poll value is authoritative for the successor bound at t_int.
            known = sorted(
                list({t: c for t, c in existing.items() if t != t_int}.items()) + [(t_int, u_now)]
            )

            raw_windows = (
                (utc_midnight_ms(t_int), _non_negative_float(usage_daily)),
                (monday_ms(t_int), _non_negative_float(usage_weekly)),
                (month_start_ms(t_int), _non_negative_float(usage_monthly)),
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
                known.insert(pos, (wb, ca))

            _prune_anchors(conn, skey, t_int)
            rows = conn.execute(
                "SELECT anchor_t_ms, cum_usd FROM anchors"
                " WHERE series_key = ? AND anchor_t_ms >= ? AND anchor_t_ms <= ?"
                " ORDER BY anchor_t_ms ASC",
                (skey, lo_ms, t_int),
            ).fetchall()
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 — persistence must never break usage reporting
        logger.debug("openrouter spend run-rate store unavailable: %s", type(exc).__name__)
        return None

    pts = [(float(r[0]), float(r[1])) for r in rows]
    segs, initial_cum = consecutive_anchor_segments(pts)
    est = estimate_spend_run_rate(
        segs,
        t_f,
        birth_censor=True,
        min_span_h=24.0,
        initial_cum=initial_cum,
    )
    if est is None:
        return None
    return SpendRunRate(
        daily_usd=est["daily_usd"],
        monthly_usd=est["monthly_usd"],
        scope="key",
        basis="openrouter_counter",
        sample_days=est["sample_days"],
        as_of_ms=t_int,
    )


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

    try:
        conn = _open_history_db(db_path, db_timeout)
        try:
            conn.execute(
                "INSERT OR REPLACE INTO balances (series_key, t_ms, bal_usd) VALUES (?, ?, ?)",
                (skey, t_int, bal),
            )
            _prune_balances(conn, skey, t_int)
            rows = conn.execute(
                "SELECT t_ms, bal_usd FROM balances"
                " WHERE series_key = ? AND t_ms >= ? AND t_ms <= ? ORDER BY t_ms ASC",
                (skey, t_int - HISTORY_RETENTION_MS, t_int),
            ).fetchall()
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 — persistence must never break usage reporting
        logger.debug("balance drawdown store unavailable: %s", type(exc).__name__)
        return None

    samples = [(float(r[0]), float(r[1])) for r in rows]
    segs: list[tuple[float, float, float]] = []
    for idx in range(1, len(samples)):
        t_prev, b_prev = samples[idx - 1]
        t_cur, b_cur = samples[idx]
        if t_cur <= t_prev:
            continue
        drop = b_prev - b_cur
        if drop >= -1e-9:
            segs.append((t_prev, t_cur, max(0.0, drop)))
        # Balance increase: top-up/grant interval omitted as unknown.
    est = estimate_spend_run_rate(segs, t_f, birth_censor=False, min_span_h=24.0)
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
    """Return ``(last_30d_usd, last_24h_usd, last_7d_usd)`` from hourly buckets."""
    pts = _bucket_spend_points(buckets)
    in_window = [(ts, c) for ts, c in pts if t_ref_ms - 30 * UTC_DAY_MS <= ts <= t_ref_ms]
    source_30d = in_window if in_window else pts
    used_30d = sum(c for _, c in source_30d)
    last_24h = sum(c for ts, c in pts if t_ref_ms - 24 * HOUR_MS <= ts < t_ref_ms)
    last_7d = sum(c for ts, c in pts if t_ref_ms - 7 * UTC_DAY_MS <= ts < t_ref_ms)
    return used_30d, last_24h, last_7d


def radient_series_run_rate(
    buckets: Any,
    t_ref_ms: int | float,
    *,
    scope: str,
) -> SpendRunRate | None:
    """Estimate run rate from dense hourly ``/me/spend/series`` buckets.

    Every valid bucket is an OBSERVED interval ``(ts, ts + 1h, total_cost)`` —
    including $0 buckets, because a dense zero-filled spend series observed zero
    spend in those hours. ``estimate_spend_run_rate`` clips ``b`` to ``t_ref``
    (``window.as_of``) and prorates ``usd`` by the elapsed fraction of the current
    partial hour, so neither future minutes nor unobserved tail time enter the
    denominator as fake $0.
    """
    if scope not in ("key", "account"):
        return None
    t_f = _finite_float(t_ref_ms)
    if t_f is None:
        return None
    pts = _bucket_spend_points(buckets)
    if not pts:
        return None
    segs = [(float(ts), float(ts + HOUR_MS), cost) for ts, cost in pts]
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
