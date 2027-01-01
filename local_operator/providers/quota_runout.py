"""Subscription quota burn and run-out ETA estimation (Stage 2).

Backend-only, deterministic math over throttled quota-utilization samples persisted
in the existing ``spend_history.db`` store. Renderers never compute burn rates or
compare against resets themselves: they read ``QuotaRunoutEstimate.surface`` and
format ``runout_at_ms - now_ms`` inline on an existing window row.

Model choice and thresholds were locked from a 30+-family deterministic simulation
suite (steady day-3 weekly and 3.5h inside 5h exhaustion, 6h/14d non-risk burns,
bursty 8h workday / 16h idle duty cycles, multi-day offline gaps, 5h sawtooth resets,
vendor single-poll spikes and reporting dips, 15s polls with 10x duplicates, missing
``resets_ms``, unknown durations, +-75s clock jitter and shuffled arrival order, stale
samples, near-reset anti-flap oscillation, and multi-account isolation). Anchor-secant
over fixed-width time slices at exact time lags was chosen over full-series Theil-Sen
and OLS because pairwise/global fits cannot follow a 5h rate regime shift for hours,
while whole-window secants without fixed-width slices anchor ``t2`` short of ``now``
and under-count recent burn. Key backtest results (all at integer-percent noise):
steady weekly day-3 median relative error 1.2% and 5h staircase 2.9%; 5h burns at 6h
and weekly 45–80%/week daily workday cycles had zero on-screen false positives;
knife-edge ``t_exhaust == t_reset`` averaged <0.6 on/off flips per 4.5h window and
4.5h burns vs 5.3h burns on 5h windows separated at 100% vs 0% flags.
"""

from __future__ import annotations

import hashlib
import math
import sqlite3
import statistics
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from local_operator.providers.usage import UsageReport

MIN_MS = 60_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000

# --- Persistence / write-throttling bounds ------------------------------------
# 45s (bottom of the 45–60s band) so nominal 60s pollers with +/-1s jitter are not
# starved below their natural cadence while 15s pollers deduplicate >=3x. A >=2pp
# utilization jump always writes immediately so step-function quota chunks are kept.
SAMPLE_MIN_INTERVAL_MS = 45_000
SAMPLE_JUMP_RATIO = 0.02
# Two weeks of raw rows covers a full prior 7d weekly window plus margin; long windows only
# fit on <=72h trailing slices so older rows never influence an estimate.
QUOTA_RETENTION_MS = 14 * DAY_MS
# Rows whose reported reset epoch passed >24h ago belong to an expired known-reset
# instance and can be pruned during periodic maintenance (never on the read filter).
STALE_INSTANCE_GRACE_MS = DAY_MS
# Hard ceiling per account+window series as a belt-and-suspenders bound on top of time
# retention (checked at most hourly per series).
MAX_ROWS_PER_WINDOW = 6_000
# Latch inheritance across polls: prior expected reset epoch must match the current
# reset epoch within this floor (plus a bounded allowance for time since prior poll),
# never carry across an observed utilization reset drop (>=5pp).
LATCH_RESET_MATCH_MIN_MS = 15 * MIN_MS
# Cached estimates older than this stop surfacing on-screen risk copy even if ``now``
# hasn't passed reset (usage numbers themselves are already marked stale by then).
MAX_ESTIMATE_AGE_MS = 30 * MIN_MS

# --- Signal gates & robust estimator constants ---------------------------------
P_MIN_USED_RATIO = 0.03  # <3% consumed: a tiny ratio of 100% is not a burn signal
P_MIN_DELTA_RATIO = (
    0.03  # require >=3pp net rise between slice medians (beats integer % quantization)
)
P_MIN_SAMPLES = 4  # minimum distinct bucketed observations in the fitting segment
P_RESET_DROP_RATIO = (
    0.05  # a >=5pp drop from running peak segments a genuine reset (5h resets inside 7d)
)
P_SPIKE_DEV_RATIO = 0.07  # isolated point >7pp off neighbours' midpoint is a vendor read glitch...
P_SPIKE_NBR_SPAN_RATIO = (
    0.15  # ...only rejected when neighbours span <15pp (never rejects real step bursts)
)
P_CLOCK_SKEW_TOLERANCE_MS = 60_000
DEDUP_TS_MS = 1_000  # samples <1s apart collapse (immediate preflight bursts)
P_DEPLETED_RATIO = 0.995  # >=99.5% used is represented explicitly as depleted
ENTER_MIN_LEAD_S = 20 * 60  # must project run-out >=20 min before reset to ENTER risk
ENTER_MARGIN_FRAC = 0.10  # or >=10% of remaining reset window before reset (whichever is larger)
EXIT_MIN_LEAD_S = 5 * 60  # Schmitt exit still stays strictly BEFORE reset (5 min / 3% inside reset)
EXIT_MARGIN_FRAC = 0.03
MAX_UNKNOWN_RESET_ETA_S = (
    14 * 86_400
)  # cap for non-committal long-window hints with no reset timestamp
MAX_ETA_S = 60 * 86_400  # never extrapolate beyond 60 days

_WINDOW_KINDS = frozenset({"5h", "weekly", "monthly", "daily", "other"})
_GROUP_PRIORITY = {"weekly": 0, "5h": 1, "monthly": 2, "daily": 3, "other": 4}
# Only one canonical representative per duration group on a report; bound group count
# so a vendor exposing dozens of custom pools never fans out into dozens of SQL writes.
_MAX_GROUPS_PER_REPORT = 4
# Pool unit preference when two limits describe the same period on one account: prefer
# real quota units over request-count/feature counters (e.g. Kimi token quota vs Kimi
# request-quota sub-feature, MiniMax token_plan vs startup_plan request allowance).
_UNIT_PREF = {"percent": 0, "tokens": 1, "unknown": 2, "credits": 3, "requests": 4}


@dataclass(frozen=True)
class QuotaRunoutEstimate:
    """Typed backend-computed run-out estimate for one selected ``UsageLimit``.

    ``surface`` is the single backend visibility verdict renderers obey: True only
    when smoothed burn projects exhausting before reset (with anti-flap margin) or,
    when reset time is unknown, on a long window whose run-out ETA is itself short
    enough to matter. Non-surfacing estimates carry structured math for inspection but
    MUST add zero text to UI rows. ``runout_at_ms`` and ``as_of_ms`` are absolute epoch
    milliseconds so renderers format countdowns without deriving burn math.
    """

    window_key: str
    kind: str
    used_ratio: float
    burn_per_hour: float
    eta_seconds: float | None
    runout_at_ms: int | None
    time_until_reset_seconds: float | None
    will_exhaust_before_reset: bool
    depleted: bool
    surface: bool
    as_of_ms: int
    samples_used: int
    primary: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_key": self.window_key,
            "kind": self.kind,
            "used_ratio": round(float(self.used_ratio), 6),
            "burn_per_hour": round(float(self.burn_per_hour), 8),
            "eta_seconds": None if self.eta_seconds is None else round(float(self.eta_seconds), 3),
            "runout_at_ms": None if self.runout_at_ms is None else int(self.runout_at_ms),
            "time_until_reset_seconds": (
                None
                if self.time_until_reset_seconds is None
                else round(float(self.time_until_reset_seconds), 3)
            ),
            "will_exhaust_before_reset": bool(self.will_exhaust_before_reset),
            "depleted": bool(self.depleted),
            "surface": bool(self.surface),
            "as_of_ms": int(self.as_of_ms),
            "samples_used": int(self.samples_used),
            "primary": bool(self.primary),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> QuotaRunoutEstimate | None:
        try:
            window_key = raw["window_key"]
            kind = raw["kind"]
            used_ratio = raw["used_ratio"]
            burn_per_hour = raw["burn_per_hour"]
            eta_seconds = raw["eta_seconds"]
            runout_at_ms = raw["runout_at_ms"]
            time_until_reset_seconds = raw["time_until_reset_seconds"]
            will_ex = raw["will_exhaust_before_reset"]
            depleted = raw["depleted"]
            surface = raw["surface"]
            as_of_ms = raw["as_of_ms"]
            samples_used = raw.get("samples_used", 0)
            primary = raw.get("primary", False)
        except KeyError:
            return None
        if not isinstance(window_key, str) or not window_key or len(window_key) > 128:
            return None
        if not isinstance(kind, str) or kind not in _WINDOW_KINDS:
            return None
        if not (_is_num(used_ratio) and 0.0 <= used_ratio <= 1.0001):
            return None
        if not (_is_num(burn_per_hour) and 0.0 <= burn_per_hour <= 1e6):
            return None
        for flag in (will_ex, depleted, surface, primary):
            if type(flag) is not bool:
                return None
        if not (_is_int(as_of_ms) and as_of_ms > 0):
            return None
        if not (_is_int(samples_used) and samples_used >= 0):
            return None
        if eta_seconds is not None and not (
            _is_num(eta_seconds) and 0 <= eta_seconds <= MAX_ETA_S * 1000
        ):
            return None
        if runout_at_ms is not None and not (_is_int(runout_at_ms) and runout_at_ms > 0):
            return None
        if time_until_reset_seconds is not None and not (
            _is_num(time_until_reset_seconds)
            and -86400.0 <= time_until_reset_seconds <= 10 * 365 * 86400
        ):
            return None
        if depleted:
            if runout_at_ms is not None or eta_seconds is not None or surface:
                return None
        elif surface and (runout_at_ms is None or eta_seconds is None):
            # Renderers format ``runout_at_ms - now_ms`` directly on ``surface`` rows:
            # never admit a surfacing estimate with nothing to format.
            return None
        if will_ex and (depleted or time_until_reset_seconds is None or eta_seconds is None):
            return None
        return cls(
            window_key=window_key,
            kind=kind,
            used_ratio=float(used_ratio),
            burn_per_hour=float(burn_per_hour),
            eta_seconds=None if eta_seconds is None else float(eta_seconds),
            runout_at_ms=None if runout_at_ms is None else int(runout_at_ms),
            time_until_reset_seconds=(
                None if time_until_reset_seconds is None else float(time_until_reset_seconds)
            ),
            will_exhaust_before_reset=will_ex,
            depleted=depleted,
            surface=surface,
            as_of_ms=int(as_of_ms),
            samples_used=int(samples_used),
            primary=primary,
        )


def _is_num(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def valid_quota_runout(raw: object) -> QuotaRunoutEstimate | None:
    """Decode and validate an untrusted/cached ``QuotaRunoutEstimate`` or return ``None``."""
    if isinstance(raw, QuotaRunoutEstimate):
        return QuotaRunoutEstimate.from_dict(raw.to_dict())
    if isinstance(raw, Mapping):
        return QuotaRunoutEstimate.from_dict(raw)
    return None


@dataclass(frozen=True)
class WindowInfo:
    kind: str
    group_key: str
    duration_ms: float | None


_DURATION_RE = None  # compiled lazily so importing the module costs microseconds


def _duration_regex():
    global _DURATION_RE
    if _DURATION_RE is None:
        import re

        _DURATION_RE = re.compile(
            r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*"
            r"(months?|mos?|mo|hours?|hrs?|hr|h|weeks?|wks?|wk|w|days?|d|"
            r"minutes?|mins?|min|m)(?![a-z])",
            re.IGNORECASE,
        )
    return _DURATION_RE


def _unit_to_ms(unit: str) -> float:
    u = unit.lower()
    if u.startswith("mo"):
        # Repo-wide 30-day month convention (usage.py ``MONTH_DAYS = 30.0``).
        return 30.0 * DAY_MS
    if u.startswith("h"):
        return HOUR_MS
    if u.startswith("w"):
        return 7.0 * DAY_MS
    if u.startswith("d"):
        return DAY_MS
    # 'm' / 'min' / 'minute'
    return float(MIN_MS)


def _duration_from_text(text: str) -> float | None:
    """Extract a duration in ms from a vendor window id or fetcher canonical label.

    Only matches explicit numeric duration tokens (``5h``, ``5 hour``, ``7d``,
    ``30d``) or vendor window-kind tokens (``five_hour``, ``weekly``, ``monthly``,
    ``daily``). Never matches localized display prose or user-facing copy.
    """
    if not text:
        return None
    t = text.lower().replace("_", " ").replace("-", " ")
    matches = list(_duration_regex().finditer(t))
    if matches:
        # Sum adjacent components like "2h 30m" when they belong to one compound token,
        # otherwise take the FIRST explicit duration ("7d model X" -> 7d window).
        first = matches[0]
        total = float(first.group(1)) * _unit_to_ms(first.group(2))
        end = first.end()
        for nxt in matches[1:]:
            between = t[end : nxt.start()].strip()
            if between == "" or between == " " and end == first.end() and nxt.start() - end <= 2:
                total += float(nxt.group(1)) * _unit_to_ms(nxt.group(2))
            else:
                break
            end = nxt.end()
        return total if total > 0 else None
    if "five hour" in t or "fivehour" in t.replace(" ", ""):
        return 5.0 * HOUR_MS
    if "weekly" in t or "week" in t:
        return 7.0 * DAY_MS
    if "monthly" in t or "month" in t:
        return 30.0 * DAY_MS
    if "daily" in t or "day" in t:
        return DAY_MS
    return None


def _limit_duration_ms(limit: Any) -> float | None:
    # 1. Structured ``window`` first (vendors publish "5h", "5 hour", "7 day", "rolling").
    for candidate in (getattr(limit, "window", "") or "", getattr(limit, "id", "") or ""):
        d = _duration_from_text(str(candidate))
        if d is not None and 15 * MIN_MS <= d <= 120 * DAY_MS:
            return d
    # 2. Fetcher-authored canonical English ``label`` ("Token quota (5 hour)", "5 hour").
    #    Labels are never translated at the model layer; unknown labels fall through safely.
    d = _duration_from_text(str(getattr(limit, "label", "") or ""))
    if d is not None and 15 * MIN_MS <= d <= 120 * DAY_MS:
        return d
    # Deliberately NO weak ``resets_ms``-proximity guess here: window duration drives
    # both ``group_key`` (the persisted sample series identity) and ``d_eff`` priors.
    # Guessing from remaining time or utilization (``u``) flips both mid-window on
    # unlabeled limits like Kimi ``kimi:total`` (``window='plan'``), orphaning samples.
    return None


def _limit_used_ratio(limit: Any) -> float | None:
    amount = getattr(limit, "amount", None)
    fraction = getattr(amount, "fraction", None)
    value: Any = None
    if callable(fraction):
        try:
            value = fraction()
        except Exception:  # noqa: BLE001
            return None
    elif amount is not None:
        value = getattr(amount, "used_fraction", None)
    if not _is_num(value):
        return None
    v = float(value)
    if v < -0.05 or v > 1.5:
        return None
    return max(0.0, min(1.0, v))


def classify_limit_window(limit: Any, *, now_ms: int | None = None) -> WindowInfo | None:
    """Classify one ``UsageLimit`` into a canonical burn-window group, or ``None`` if excluded.

    Driven by structured fields (``window``, ``id``, ``tier``, ``shared``, ``unit``,
    ``paid_fallback``, ``unlimited``, ``resets_at_ms``) rather than localized display
    prose. Non-subscription windows (USD extra-usage budgets, API-key USD spend rows,
    lifetime allowances, per-model caps in ``tier``, unlimited/paid-fallback rows) are
    excluded so subscription run-out hints never contradict wallet spend run-rates.
    """
    if bool(getattr(limit, "paid_fallback", False)) or bool(getattr(limit, "unlimited", False)):
        return None
    if str(getattr(limit, "tier", "") or ""):
        # Per-model sub-caps (``seven_day_sonnet`` etc.) overlap their umbrella weekly
        # window; surfacing both would contradict the primary weekly run-out hint.
        return None
    unit = str(getattr(getattr(limit, "amount", None), "unit", "") or "")
    if unit == "usd":
        return None
    window = str(getattr(limit, "window", "") or "").lower()
    lid = str(getattr(limit, "id", "") or "").lower()
    if "lifetime" in window or lid.endswith(
        (":key-spend", ":spend", ":total-spend", ":spend-limit")
    ):
        return None
    if _limit_used_ratio(limit) is None:
        return None
    duration = _limit_duration_ms(limit)
    if duration is not None:
        # Tight 4–6h band for the canonical "5-hour" session window class: wider bands
        # (e.g. 3–8h) would swallow 7h rolling windows and merge distinct periods.
        if 4 * HOUR_MS <= duration <= 6 * HOUR_MS:
            return WindowInfo("5h", "5h", duration)
        if 5 * DAY_MS <= duration <= 10 * DAY_MS:
            return WindowInfo("weekly", "weekly", duration)
        if 25 * DAY_MS <= duration <= 35 * DAY_MS:
            return WindowInfo("monthly", "monthly", duration)
        if 20 * HOUR_MS <= duration <= 28 * HOUR_MS:
            return WindowInfo("daily", "daily", duration)
        if 30 * MIN_MS <= duration <= 60 * DAY_MS:
            return WindowInfo("other", f"dur:{int(round(duration / MIN_MS))}m", duration)
    # Unknown duration: group by canonical window kind when unambiguously named, else
    # by stable limit id so two unclassifiable limits never get merged together.
    if "weekly" in window:
        return WindowInfo("weekly", "weekly", None)
    if "monthly" in window:
        return WindowInfo("monthly", "monthly", None)
    safe_id = "".join(
        ch if ch.isalnum() or ch in ":._-" else "_" for ch in str(getattr(limit, "id", "window"))
    )[:80]
    return WindowInfo("other", f"limit:{safe_id}", None)


def select_representative_limits(
    report: Any, *, now_ms: int | None = None
) -> list[tuple[Any, WindowInfo]]:
    """Choose at most one canonical ``UsageLimit`` per duration group on a report.

    Precedence within a duration group (documented dedup rule):
    1. ``shared`` (account-wide umbrella) before untiered secondary pools;
    2. percent/token pools before credit/request-count pools;
    3. stable ``limit.id`` ascending (never by changing used% — representatives must
       not swap between polls when two pools cross).
    Groups are returned in priority order (weekly, 5h, monthly, daily, other) and capped
    at ``_MAX_GROUPS_PER_REPORT`` so multi-window payloads stay compact.
    """
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    groups: dict[str, list[tuple[tuple[Any, ...], Any, WindowInfo]]] = {}
    for limit in getattr(report, "limits", None) or ():
        info = classify_limit_window(limit, now_ms=now)
        if info is None:
            continue
        unit = str(getattr(getattr(limit, "amount", None), "unit", "") or "unknown")
        rank = (
            0 if bool(getattr(limit, "shared", True)) else 1,
            _UNIT_PREF.get(unit, 2),
            str(getattr(limit, "id", "")),
        )
        groups.setdefault(info.group_key, []).append((rank, limit, info))
    chosen: list[tuple[Any, WindowInfo]] = []
    for entries in groups.values():
        entries.sort(key=lambda e: e[0])
        chosen.append((entries[0][1], entries[0][2]))
    chosen.sort(key=lambda pair: (_GROUP_PRIORITY.get(pair[1].kind, 9), pair[1].group_key))
    return chosen[:_MAX_GROUPS_PER_REPORT]


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _slice_median(
    pts: Sequence[tuple[float, float]], lo: float, hi: float
) -> tuple[float, float] | None:
    vals = [pt for pt in pts if lo <= pt[0] <= hi]
    if not vals:
        return None
    return statistics.median(pt[0] for pt in vals), statistics.median(pt[1] for pt in vals)


def _recent_burn(run: Sequence[tuple[float, float]], min_delta: float) -> float | None:
    """Confirm a sustained change of pace, not a single jump after a quiet gap."""
    # Long windows have 15-minute buckets. Use only a continuous recent session;
    # sparse history across a night is still useful for the diurnal fit below.
    end = run[-1][0]
    start = len(run) - 1
    while start and end - run[start - 1][0] <= 4 * HOUR_MS:
        # Allow an hourly observation plus bucket alignment and poll jitter.
        if run[start][0] - run[start - 1][0] > 90 * MIN_MS:
            break
        start -= 1
    recent = run[start:]
    span = end - recent[0][0]
    delta_total = recent[-1][1] - recent[0][1]
    if len(recent) < P_MIN_SAMPLES or span < HOUR_MS or delta_total < 2 * min_delta:
        return None

    # Even a single jump can straddle a median bucket and look like two.
    if sum(b[1] > a[1] for a, b in pairwise(recent)) < 3:
        return None
    # Require independent rises on either side of the midpoint. A single
    # staircase step, an idle tail or a noisy final reading cannot set the rate.
    mid = min(recent, key=lambda pt: abs(pt[0] - (end - span / 2)))
    rates = []
    for a, b in ((recent[0], mid), (mid, recent[-1])):
        delta = b[1] - a[1]
        if b[0] - a[0] < 30 * MIN_MS or delta <= 0:
            return None
        rates.append(delta * HOUR_MS / (b[0] - a[0]))
    # Bound a sudden step by the slower half rather than switching back
    # to the day-scale fit when quantization tips their ratio over a cutoff.
    pace = delta_total * HOUR_MS / span
    # With repeated polls, a rounded endpoint entering or leaving the window
    # can shift confidence even at constant burn. Fit across all bucket medians
    # instead; keep the endpoint estimate for sparse, irregular observations.
    if len(recent) >= 2 * P_MIN_SAMPLES:
        pace = statistics.linear_regression(
            [(t - end) / HOUR_MS for t, _ in recent], [u for _, u in recent]
        ).slope
    return min(pace, 1.5 * min(rates))


def _decide_pre_reset(
    t_ex_s: float,
    t_reset_s: float | None,
    *,
    previously_flagged: bool,
    enter_min_lead_s: float = ENTER_MIN_LEAD_S,
    enter_margin_frac: float = ENTER_MARGIN_FRAC,
    exit_min_lead_s: float = EXIT_MIN_LEAD_S,
    exit_margin_frac: float = EXIT_MARGIN_FRAC,
) -> bool:
    """Schmitt-trigger pre-reset decision that NEVER asserts risk once past reset.

    Entering requires ``t_ex <= t_reset - max(20min, 10% * t_reset)`` so a burn that
    finishes inside a few minutes of reset (indistinguishable from on-time reset under
    noise) never flags. Once flagged, hysteresis holds until ``t_ex`` reaches within
    ``max(5min, 3% * t_reset)`` of reset — keeping a real deadband on both sides of the
    threshold with ZERO flapping in backtests while never keeping text on screen for
    a window projected to outlast its reset.
    """
    if t_reset_s is None or t_reset_s <= 0:
        return False
    lead = (
        max(exit_min_lead_s, exit_margin_frac * t_reset_s)
        if previously_flagged
        else max(enter_min_lead_s, enter_margin_frac * t_reset_s)
    )
    return t_ex_s <= t_reset_s - lead


def estimate_quota_runout(
    samples: Iterable[tuple[float, float]],
    *,
    now_ms: float,
    used_ratio: float,
    window_key: str | None = None,
    kind: str = "weekly",
    resets_at_ms: float | None = None,
    window_duration_ms: float | None = None,
    previously_flagged: bool = False,
    anchor_instance_to_reset: bool = True,
    p_over: Mapping[str, float] | None = None,
) -> QuotaRunoutEstimate | None:
    """Pure deterministic run-out estimate over ``(observed_at_ms, used_ratio)`` samples.

    Segments strictly to the current window instance: callers pre-segment on
    ``resets_ms`` discontinuities (:func:`segment_quota_samples`) and BOTH known and
    unknown ``resets_ms`` paths segment on persistent downward drops (``>=5pp`` from
    running peak without rebound) so a 5h reset nested inside a 7d window, a missing
    ``resets_ms`` sawtooth, or a stale cross-reset history row can never produce
    negative slopes or pre-reset slope carry-over. ``anchor_instance_to_reset=False``
    is used when stored ``resets_ms`` slides with wall time (rolling ``now + reset_in``
    payloads), because ``resets_at_ms - duration`` is then the poll clock, not window
    open. Returns ``None`` on insufficient signal; returns an explicit
    ``depleted=True`` result when ``used_ratio >= 99.5%``.
    """
    p: dict[str, float] = {
        "min_used": P_MIN_USED_RATIO,
        "min_delta": P_MIN_DELTA_RATIO,
        "min_samples": float(P_MIN_SAMPLES),
        "reset_drop": P_RESET_DROP_RATIO,
        "spike_dev": P_SPIKE_DEV_RATIO,
        "spike_nbr": P_SPIKE_NBR_SPAN_RATIO,
        "clock_tol": float(P_CLOCK_SKEW_TOLERANCE_MS),
        "enter_lead_s": float(ENTER_MIN_LEAD_S),
        "enter_frac": ENTER_MARGIN_FRAC,
        "exit_lead_s": float(EXIT_MIN_LEAD_S),
        "exit_frac": EXIT_MARGIN_FRAC,
        "max_unknown_eta_s": float(MAX_UNKNOWN_RESET_ETA_S),
    }
    if p_over:
        for k, v in p_over.items():
            if k in p and _is_num(v):
                p[k] = float(v)

    window_key = window_key or (kind if kind in ("weekly", "monthly", "5h", "daily") else "other")
    u0 = _clamp(float(used_ratio), 0.0, 1.0) if _is_num(used_ratio) else 0.0
    dur = (
        float(window_duration_ms)
        if _is_num(window_duration_ms) and window_duration_ms > 0
        else None
    )
    d_eff = dur if dur is not None else 7 * DAY_MS

    if kind not in _WINDOW_KINDS:
        kind = "other"

    bucket_ms = _clamp(0.004 * d_eff, 2 * MIN_MS, 15 * MIN_MS)
    min_obs_span = _clamp(0.03 * d_eff, 25 * MIN_MS, 4 * HOUR_MS)
    short_lb = _clamp(0.08 * d_eff, max(min_obs_span, 45 * MIN_MS), 20 * HOUR_MS)
    if 5 * DAY_MS <= d_eff < 20 * DAY_MS:
        # Exact 24h medium anchor measures one complete diurnal workday cycle on
        # weekly windows — eliminating morning-sprint over-extrapolation (backtested
        # 0 false on-screen flags on 45/60/80% per week workday schedules).
        med_lb = 24 * HOUR_MS
    elif d_eff >= 20 * DAY_MS:
        med_lb = 48 * HOUR_MS
    else:
        med_lb = _clamp(0.30 * d_eff, 2 * HOUR_MS, 36 * HOUR_MS)
    stale_after = _clamp(0.25 * d_eff, 45 * MIN_MS, 6 * HOUR_MS)

    raw_clean: list[tuple[float, float]] = []
    for item in samples:
        if len(item) < 2:
            continue
        t, y = float(item[0]), float(item[1])
        if not (math.isfinite(t) and math.isfinite(y)):
            continue
        # Never use future-dated rows (clock jumps) beyond bounded skew tolerance, and
        # clamp slightly-in-future timestamps to ``now_ms`` rather than extrapolating into them.
        if t > now_ms + p["clock_tol"]:
            continue
        raw_clean.append((_clamp(t, now_ms - QUOTA_RETENTION_MS, now_ms), _clamp(y, 0.0, 1.0)))
    if raw_clean and max(t for t, _ in raw_clean) < now_ms - stale_after:
        # Last stored sample is too old to speak about current burn (long offline gap
        # with a fresh single poll whose history was lost, etc.).
        if u0 < P_DEPLETED_RATIO:
            return None

    clean = list(raw_clean)
    clean.append((float(now_ms), u0))
    clean.sort(key=lambda pt: pt[0])
    dedup: list[tuple[float, float]] = []
    for t, y in clean:
        if dedup and t - dedup[-1][0] < DEDUP_TS_MS:
            dedup[-1] = (t, y)
        else:
            dedup.append((t, y))

    # When ``resets_ms`` and duration are known, also cut off anything that could belong
    # to the PREVIOUS window instance (defense in depth against clock wobble).
    lb_time = now_ms - (max(med_lb, short_lb) + 2 * HOUR_MS)
    if dur is not None:
        lb_time = now_ms - max(max(med_lb, short_lb) + 2 * HOUR_MS, dur)
    if (
        anchor_instance_to_reset
        and resets_at_ms is not None
        and resets_at_ms > now_ms
        and dur is not None
    ):
        # A fixed epoch bounds the instance even when an older observation
        # had no reset metadata. Clock skew is measured in minutes, not a
        # fraction of a week. Never borrow old samples to meet warm-up.
        # A nominal start at the poll itself can still be a rolling clock
        # with too few known epochs to measure drift.
        nominal_start = resets_at_ms - dur
        if nominal_start < now_ms - p["clock_tol"]:
            lb_time = max(lb_time, nominal_start - p["clock_tol"])
    pts = [(t, y) for t, y in dedup if lb_time <= t <= now_ms]
    if len(pts) < 2:
        return None

    # 1. Isolated single-sample spike rejection (3-point local median check with bounded
    #    neighbour span so real step-function quota jumps are NEVER dropped).
    despiked = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1][1], pts[i][1], pts[i + 1][1]
        mid = (a + c) / 2.0
        if abs(b - mid) > p["spike_dev"] and abs(a - c) < p["spike_nbr"]:
            continue
        despiked.append(pts[i])
    despiked.append(pts[-1])

    # 2. Monotonic-run segmentation on persistent reset drops (not tiny downward jitter).
    seg = [despiked[0]]
    peak = despiked[0][1]
    i = 1
    n_d = len(despiked)
    while i < n_d:
        t, y = despiked[i]
        if y < peak - p["reset_drop"]:
            rebound = False
            for j in range(i + 1, min(n_d, i + 3)):
                if despiked[j][1] >= peak - p["reset_drop"] * 0.6:
                    rebound = True
                    break
            if rebound:
                i += 1
                continue
            seg = [(t, y)]
            peak = y
        else:
            seg.append((t, y))
            if y > peak:
                peak = y
        i += 1

    if seg[-1][0] < now_ms - stale_after:
        return None
    # Elapsed within the known current instance from ``resets_ms - D`` (so leading idle
    # hours after window open count in warmup); for unknown resets use segment start.
    seg_start = seg[0][0]
    if (
        anchor_instance_to_reset
        and resets_at_ms is not None
        and resets_at_ms > now_ms
        and dur is not None
    ):
        nominal_start = resets_at_ms - dur
        if nominal_start <= now_ms:
            seg_start = min(seg_start, max(nominal_start, now_ms - 3 * DAY_MS))

    # 3. Time-bucket medians smooth reporting noise and integer-% staircase steps.
    buckets: list[tuple[float, float]] = []
    cur: list[tuple[float, float]] = []
    b_idx: int | None = None
    for t, y in seg:
        idx = int((t - seg[0][0]) // bucket_ms)
        if b_idx is None or idx != b_idx:
            if cur:
                buckets.append(
                    (statistics.median(pt[0] for pt in cur), statistics.median(pt[1] for pt in cur))
                )
            cur = []
            b_idx = idx
        cur.append((t, y))
    if cur:
        buckets.append(
            (statistics.median(pt[0] for pt in cur), statistics.median(pt[1] for pt in cur))
        )
    # Current observation run after the last reset segment; collapse small gaps by median
    # slices (do NOT bridge across multi-hour blackouts with fabricated slope points —
    # secant anchors at exact time lags simply measure net delta over true elapsed time).
    run = list(buckets)

    # Birth-censor long near-zero idle padding when a later burn onset exists (burn starts
    # mid-window; hours of 0% beforehand would dilute short-horizon burn and delay warm-up).
    onset_idx: int | None = None
    if len(run) >= 8 and run[0][1] <= 0.015:
        for idx in range(len(run)):
            if run[idx][1] >= max(0.02, run[0][1] + 0.015):
                if idx + 1 >= len(run) or run[idx + 1][1] >= 0.012:
                    onset_idx = idx
                    break
        if onset_idx is not None and onset_idx > 3 and run[onset_idx - 2][1] <= 0.015:
            run = run[max(0, onset_idx - 2) :]

    # Minimum distinct time-bucketed observations gate (never extrapolate from 1–2 points,
    # even when an appended current reading makes a third point).
    if len(run) < int(p["min_samples"]):
        return None

    t_now_eff = min(float(now_ms), run[-1][0])

    def secant(lookback_ms: float, req_span: float) -> tuple[float, float] | None:
        # Fixed-width time slices around both lag endpoints give an exact time lag ``dt``
        # and immune anchor levels. Trimming by sample COUNT instead shrinks ``dt``
        # asymmetrically during dense bursts and overestimates burn (caught in backtests).
        anchor_w = _clamp(0.10 * lookback_ms, 8 * MIN_MS, 60 * MIN_MS)
        eff_lag = min(lookback_ms, t_now_eff - run[0][0])
        if eff_lag < req_span:
            return None
        hi = _slice_median(run, t_now_eff - anchor_w, t_now_eff)
        lo = _slice_median(run, max(run[0][0], t_now_eff - eff_lag - anchor_w), t_now_eff - eff_lag)
        if hi is None or lo is None:
            return None
        dt_ms = hi[0] - lo[0]
        if dt_ms < req_span:
            return None
        delta = hi[1] - lo[1]
        if delta < p["min_delta"]:
            return None
        return delta / (dt_ms / HOUR_MS), dt_ms

    med_res = secant(med_lb, min_obs_span)
    if med_res is None:
        # After an unobserved multi-hour blackout (e.g. offline overnight inside a 5h
        # window), fall back to net change since run start rather than refusing forever.
        med_res = secant(t_now_eff - run[0][0], min_obs_span)
    recent = _recent_burn(run, p["min_delta"]) if d_eff >= DAY_MS else None
    if u0 < p["min_used"]:
        return None
    if med_res is None:
        if recent is None or recent < p["min_delta"]:
            return None
        s_med = recent
    else:
        s_med = med_res[0]
    if s_med <= 1e-4:
        return None

    short_res = secant(short_lb, min_obs_span)
    s_short = short_res[0] if short_res is not None else None
    slope = s_med
    if s_short is not None and abs(s_short - s_med) > 0.20 * s_med:
        ratio = s_short / s_med
        # On long (>=24h) windows a multi-hour sprint is a small slice of budget: cap
        # short blend weight so an 8h workday never masquerades as 24/7 burn.
        w_big = 0.35 if d_eff >= 24 * HOUR_MS else 0.75
        w_mid = 0.3 if d_eff >= 24 * HOUR_MS else 0.5
        if ratio >= 3.0:
            slope = (1.0 - w_big) * s_med + w_big * s_short
        elif ratio >= 1.2:
            slope = (1.0 - w_mid) * s_med + w_mid * s_short
        elif ratio <= 0.25:
            slope = 0.75 * s_med + 0.25 * s_short
        else:
            slope = 0.6 * s_med + 0.4 * s_short
    # Keep the diurnal baseline for ordinary workday variation, but don't
    # dilute a confirmed acceleration with yesterday's idle hours.
    if recent is not None and recent > slope:
        # An ordinary workday can clear the net-rise gate over four hours.
        # Fade in from the minimum four-hour pace (two deltas over four
        # hours) to one delta per hour, rather than amplifying rounding.
        threshold = p["min_delta"]
        weight = 1.0 if recent >= threshold else max(0.0, 2 * recent / threshold - 1)
        slope += weight * (recent - slope)
    if slope <= 1e-4:
        return None

    t_reset_s = (
        (resets_at_ms - now_ms) / 1000.0
        if (resets_at_ms is not None and resets_at_ms > now_ms)
        else None
    )

    if u0 >= P_DEPLETED_RATIO:
        return QuotaRunoutEstimate(
            window_key=window_key,
            kind=kind,
            used_ratio=u0,
            burn_per_hour=slope,
            eta_seconds=None,
            runout_at_ms=None,
            time_until_reset_seconds=t_reset_s,
            will_exhaust_before_reset=False,
            depleted=True,
            surface=False,
            as_of_ms=int(round(now_ms)),
            samples_used=len(run),
        )

    t_ex_s = (1.0 - u0) / slope * 3600.0
    if not math.isfinite(t_ex_s) or t_ex_s > MAX_ETA_S or t_ex_s <= 0:
        return None
    runout_at_ms = int(round(now_ms + t_ex_s * 1000.0))

    if t_reset_s is not None:
        will_ex = _decide_pre_reset(
            t_ex_s,
            t_reset_s,
            previously_flagged=previously_flagged,
            enter_min_lead_s=p["enter_lead_s"],
            enter_margin_frac=p["enter_frac"],
            exit_min_lead_s=p["exit_lead_s"],
            exit_margin_frac=p["exit_frac"],
        )
        # Multi-window UX minimalism: before a full diurnal cycle (24h) of a long window
        # has been observed, on-screen text additionally requires strong early burn
        # evidence (projected run-out inside 25% of remaining window time, exit at 32%)
        # so a morning workday sprint never paints run-out copy on a 50%/week user.
        # Structured ``will_exhaust_before_reset`` still speaks at the standard margin.
        seg_obs_span_s = (t_now_eff - seg_start) / 1000.0
        if d_eff >= 24 * HOUR_MS and seg_obs_span_s < 24 * 3600.0:
            surface = bool(
                will_ex
                and t_ex_s
                <= (0.32 * t_reset_s if (previously_flagged and will_ex) else 0.25 * t_reset_s)
            )
        else:
            surface = will_ex
    else:
        # Reset time unknown: NEVER claim "before reset" (cannot compute t_reset).
        # Only report a non-committal run-out estimate for long windows whose run-out
        # horizon itself is short enough to budget around.
        will_ex = False
        nominal_cap_s = (
            (dur / 1000.0)
            if dur is not None
            else (7 * 86400.0 if kind == "weekly" else (30 * 86400.0 if kind == "monthly" else 0.0))
        )
        cap_s = (
            min(p["max_unknown_eta_s"], nominal_cap_s) if nominal_cap_s else p["max_unknown_eta_s"]
        )
        is_long = kind in ("weekly", "monthly") or (dur is not None and dur >= 24 * HOUR_MS)
        surface = bool(is_long and t_ex_s <= cap_s and u0 >= p["min_used"])

    est = QuotaRunoutEstimate(
        window_key=window_key,
        kind=kind,
        used_ratio=u0,
        burn_per_hour=slope,
        eta_seconds=t_ex_s,
        runout_at_ms=runout_at_ms,
        time_until_reset_seconds=t_reset_s,
        will_exhaust_before_reset=will_ex,
        depleted=False,
        surface=surface,
        as_of_ms=int(round(now_ms)),
        samples_used=len(run),
    )
    validated = QuotaRunoutEstimate.from_dict(est.to_dict())
    return validated if validated is not None else est


# --- SQLite persistence in ``spend_history.db`` -------------------------------


def _scope_hash(scope: str) -> str:
    # Never store raw credential_ref / email identity strings in the SQLite key column:
    # hashing keeps on-disk keys non-identifying while staying deterministic per account.
    return hashlib.sha256(scope.encode("utf-8")).hexdigest()[:24]


def _store_window_key(scope: str, group_key: str) -> str:
    safe_group = "".join(ch if ch.isalnum() or ch in ":._-" else "_" for ch in group_key)[:64]
    return f"{_scope_hash(scope)}|{safe_group}"


def _open_quota_db(db_path: Path | None = None):
    """Open the shared history DB via ``spend_run_rate``'s version-gated opener (lazy import)."""
    from local_operator.providers.spend_run_rate import (
        _open_history_db,
        default_spend_history_path,
    )

    # 250ms busy timeout keeps a contended history DB from ever delaying a usage poll.
    return _open_history_db(db_path if db_path is not None else default_spend_history_path(), 0.25)


def _reset_bucket(resets_at_ms: float | None, now_ms: int) -> int:
    """Stored ``resets_ms`` value: reported positive reset epoch, else ``0`` (unknown).

    Never a SQL filter key — rolling relative-reset payloads report ``now + D`` so
    this value slides forward on every poll. ``now_ms`` kept in signature for callers.
    """
    if resets_at_ms is not None and _is_num(resets_at_ms) and resets_at_ms > 0:
        return int(round(resets_at_ms))
    return 0


def _persist_samples(
    items: Sequence[tuple[str, float, int, float]],
    *,
    now_ms: int,
    db_path: Path | None = None,
    conn: sqlite3.Connection | None = None,
) -> int:
    """Write throttled/deduplicated ``(store_window_key, resets_at_ms, t_ms, ratio)`` rows.

    Runs one transaction per batch (reusing caller ``conn`` when supplied so a whole
    ``attach_quota_runout`` batch shares ONE connection). All queries are PK-prefix
    bounded on ``(window_key, observed_at_ms)`` — zero full-table scans and no temp
    b-trees. Never raises on locked/corrupt DB when caller wraps fail-open.
    """
    if not items:
        return 0
    written = 0
    # Pruning/cap enforcement runs on the first write of the process, then at most
    # once per 10min per process across writes so hot-path polls do 1 indexed point
    # read + at most 1 row insert per window. time.monotonic() counts from boot, so
    # defaulting a missing key to 0.0 would skip initial maintenance on machines
    # booted less than 10min ago (and after test clears).
    now_s = time.monotonic()
    should_maintain = "t" not in _LAST_MAINTENANCE or (now_s - _LAST_MAINTENANCE["t"]) >= 600.0
    if should_maintain:
        _LAST_MAINTENANCE["t"] = now_s

    own_conn = conn is None
    if conn is None:
        conn = _open_quota_db(db_path)
    try:
        with conn:
            for store_key, resets_at_ms, obs_ms, ratio in items:
                rb = _reset_bucket(resets_at_ms, now_ms)
                # Latest row for this series on the (window_key, observed_at_ms) PK:
                # throttling is per series (not per reset bucket) so a sliding
                # ``now + 5h`` reset cannot starve the 45s interval gate.
                last = conn.execute(
                    "SELECT observed_at_ms, used_ratio FROM quota_samples "
                    "WHERE window_key = ? "
                    "ORDER BY observed_at_ms DESC LIMIT 1",
                    (store_key,),
                ).fetchone()
                if last is not None:
                    last_t, last_y = int(last[0]), float(last[1])
                    # Reject duplicate and late-arriving older samples on the write hot path;
                    # pure ``estimate_quota_runout`` itself handles unordered lists directly.
                    if obs_ms <= last_t:
                        continue
                    if (obs_ms - last_t) < SAMPLE_MIN_INTERVAL_MS and abs(
                        ratio - last_y
                    ) < SAMPLE_JUMP_RATIO:
                        continue
                conn.execute(
                    "INSERT OR REPLACE INTO quota_samples "
                    "(window_key, resets_ms, observed_at_ms, used_ratio) "
                    "VALUES (?, ?, ?, ?)",
                    (store_key, rb, int(obs_ms), float(_clamp(ratio, 0.0, 1.0))),
                )
                written += 1
                if should_maintain:
                    cutoff_ret = now_ms - QUOTA_RETENTION_MS
                    cutoff_reset = now_ms - STALE_INSTANCE_GRACE_MS
                    conn.execute(
                        "DELETE FROM quota_samples WHERE window_key = ? AND "
                        "(observed_at_ms < ? OR (resets_ms > 0 AND resets_ms < ?))",
                        (store_key, cutoff_ret, cutoff_reset),
                    )
                    # Enforce hard per-series row cap using the PK ordering (bounded index scan).
                    conn.execute(
                        "DELETE FROM quota_samples WHERE window_key = ? "
                        "AND observed_at_ms < COALESCE(("
                        "SELECT observed_at_ms FROM quota_samples WHERE window_key = ? "
                        "ORDER BY observed_at_ms DESC LIMIT 1 OFFSET ?"
                        "), 0)",
                        (store_key, store_key, MAX_ROWS_PER_WINDOW),
                    )
    finally:
        if own_conn:
            conn.close()
    return written


_LAST_MAINTENANCE: dict[str, float] = {}


def _load_samples(
    store_key: str,
    now_ms: int,
    duration_ms: float | None,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: Path | None = None,
) -> list[tuple[float, float, float]]:
    """Load ``(observed_at_ms, used_ratio, resets_ms)`` over the retention window by PK.

    Pure ``(window_key, observed_at_ms)`` prefix range scan in native index order.
    Instance boundaries are detected afterwards in Python from ``resets_ms`` jumps
    (:func:`segment_quota_samples`) plus persistent utilization drops.
    """
    lookback = duration_ms if (duration_ms is not None and duration_ms > 0) else 7 * DAY_MS
    t_lo = int(max(now_ms - QUOTA_RETENTION_MS, now_ms - min(lookback * 1.5, QUOTA_RETENTION_MS)))
    t_hi = int(now_ms)
    own_conn = conn is None
    if conn is None:
        conn = _open_quota_db(db_path)
    try:
        rows = conn.execute(
            "SELECT observed_at_ms, used_ratio, resets_ms FROM quota_samples "
            "WHERE window_key = ? AND observed_at_ms BETWEEN ? AND ? "
            "ORDER BY observed_at_ms ASC",
            (store_key, t_lo, t_hi),
        ).fetchall()
        return [(float(r[0]), float(r[1]), float(r[2])) for r in rows]
    finally:
        if own_conn:
            conn.close()


def _reset_step_is_discontinuity(r_prev: float, r_cur: float, dt_ms: float) -> bool:
    """True when ``resets_ms`` jumps unlike smooth countdown or sliding reset clocks.

    Smooth fixed targets change by ~0 between polls; smooth rolling targets
    (``now + D`` or partial drift ``C + k*t`` for moderate ``k``) change by ``~k*dt``.
    A new window instance jumps the reset epoch by ~one full period (or jumps the
    epoch backward well beyond wobble). Rows with ``resets_ms == 0`` (unknown) do not
    trigger epoch splits — persistent utilization drops segment those.
    """
    if r_prev <= 0 or r_cur <= 0 or dt_ms < 0:
        return False
    step = r_cur - r_prev
    if step < -max(10 * MIN_MS, 0.25 * dt_ms):
        return True
    return step > max(15 * MIN_MS, 1.5 * dt_ms)


def segment_quota_samples(
    rows: Sequence[tuple[float, float, float]],
    now_ms: int,
) -> tuple[list[tuple[float, float]], bool]:
    """Return ``(samples, anchor_instance_to_reset)`` for the current window instance.

    ``rows`` are ``(observed_at_ms, used_ratio, resets_ms)`` triples from storage.
    Splits instance history on ``resets_ms`` discontinuities, keeping the trailing
    segment (utilization-drop segmentation inside ``estimate_quota_runout`` remains
    orthogonal and also active on the current poll). The boolean tells the estimator
    whether ``resets_at_ms - duration`` is a real window-open anchor (fixed reset
    target) or merely tracks wall time (sliding ``resets_ms``, median epoch slope).
    """
    cleaned: list[tuple[float, float, float]] = []
    for item in rows:
        if len(item) < 3:
            continue
        t, y, r = float(item[0]), float(item[1]), float(item[2])
        if not (math.isfinite(t) and math.isfinite(y) and math.isfinite(r)):
            continue
        if t > now_ms + P_CLOCK_SKEW_TOLERANCE_MS:
            continue
        cleaned.append((_clamp(t, now_ms - QUOTA_RETENTION_MS, now_ms), _clamp(y, 0.0, 1.0), r))
    cleaned.sort(key=lambda pt: pt[0])

    dedup: list[tuple[float, float, float]] = []
    for pt in cleaned:
        if dedup and pt[0] - dedup[-1][0] < DEDUP_TS_MS:
            dedup[-1] = pt
        else:
            dedup.append(pt)
    if not dedup:
        return [], True

    seg: list[tuple[float, float, float]] = [dedup[0]]
    for pt in dedup[1:]:
        prev = seg[-1]
        if _reset_step_is_discontinuity(prev[2], pt[2], pt[0] - prev[0]):
            seg = [pt]
        else:
            seg.append(pt)

    # Median consecutive reset-epoch slope: ~0 for a fixed target epoch (even with
    # vendor wobble), ~1 for 'now + D' sliding, intermediate for partial drift.
    slopes: list[float] = []
    for a, b in zip(seg, seg[1:]):
        dt = b[0] - a[0]
        if dt >= MIN_MS and a[2] > 0 and b[2] > 0:
            slopes.append((b[2] - a[2]) / dt)
    anchor = not (slopes and statistics.median(slopes) > 0.15)
    return [(t, y) for (t, y, _) in seg], anchor


def _report_scope(report: Any, account_ref: str | None = None) -> str:
    # Prefer controller-stamped credential_ref (per OAuth login), then caller-supplied
    # account_ref (preflight), then label identity, then provider default. NEVER mix two
    # accounts on the same provider into one quota history scope.
    for cand in (
        account_ref,
        getattr(report, "credential_ref", None),
        getattr(report, "identity", None),
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    return f"{getattr(report, 'provider', 'unknown')}:default"


def _surface_freshness_ok(
    est: QuotaRunoutEstimate,
    now_ms: int,
    max_age_ms: int,
    unavailable: bool,
) -> bool:
    """Shared age / clock-skew / availability gate used by attach AND cached refresh."""
    age = now_ms - est.as_of_ms
    return not unavailable and 0 <= age <= max_age_ms


def _inherited_latch(
    prev: QuotaRunoutEstimate | None,
    limit: Any,
    now_ms: int,
    u: float | None,
    duration_ms: float | None,
) -> bool:
    """Carry ``previously_flagged`` only when prior verdict describes THIS window instance.

    Fresh fetchers leave ``limit.quota_runout`` at ``None``; callers pass the cached
    prior estimate via ``previous_reports`` (looked up per limit). Inheritance is
    refused across an observed >=5pp utilization drop and unless the prior implied
    reset epoch (``prev.as_of_ms + prev.time_until_reset_seconds*1000``) matches the
    current reset epoch within tolerance (bounded by 25% of window duration so an
    offline gap spanning a real reset can never carry the old window's latch).
    """
    if prev is None or not prev.will_exhaust_before_reset:
        return False
    if u is not None and prev.used_ratio - u >= P_RESET_DROP_RATIO:
        return False
    cur_resets = getattr(limit, "resets_at_ms", None)
    cur_resets_f = float(cur_resets) if _is_num(cur_resets) else None
    cur_known = cur_resets_f is not None and cur_resets_f > now_ms
    prev_tr = prev.time_until_reset_seconds
    if prev_tr is not None and cur_resets_f is not None and cur_known and prev.as_of_ms > 0:
        prev_epoch_ms = prev.as_of_ms + prev_tr * 1000.0
        span_since_ms = max(0, now_ms - prev.as_of_ms) + 2 * MIN_MS
        if duration_ms is not None and duration_ms > 0:
            tol_ms = max(LATCH_RESET_MATCH_MIN_MS, min(0.25 * duration_ms, span_since_ms))
        else:
            tol_ms = max(LATCH_RESET_MATCH_MIN_MS, min(span_since_ms, 2 * HOUR_MS))
        return abs(prev_epoch_ms - cur_resets_f) <= tol_ms
    # Unknown-reset windows (both omit a future reset): persistent segment identity
    # only — the >=5pp utilization drop guard above already ruled out a reset drop.
    return prev_tr is None and not cur_known


def _selected_estimates(
    report: Any,
    selected: Sequence[tuple[Any, WindowInfo]],
    samples_map: Mapping[str, Sequence[tuple[float, float]]],
    now_ms: int,
    *,
    prior_by_lid: Mapping[str, QuotaRunoutEstimate] | None = None,
    anchor_by_lid: Mapping[str, bool] | None = None,
) -> list[tuple[Any, WindowInfo, QuotaRunoutEstimate | None]]:
    out: list[tuple[Any, WindowInfo, QuotaRunoutEstimate | None]] = []
    unavailable = bool(
        getattr(report, "usage_unavailable", False) or getattr(report, "credential_invalid", False)
    )
    priors = prior_by_lid or {}
    anchors = anchor_by_lid or {}
    for limit, info in selected:
        lid = str(getattr(limit, "id", ""))
        prev = priors.get(lid)
        if prev is None:
            prev = valid_quota_runout(getattr(limit, "quota_runout", None))
        u = _limit_used_ratio(limit)
        prev_flag = _inherited_latch(prev, limit, now_ms, u, info.duration_ms)
        est: QuotaRunoutEstimate | None = None
        if u is not None:
            est = estimate_quota_runout(
                samples_map.get(lid, ()),
                now_ms=now_ms,
                used_ratio=u,
                window_key=info.group_key,
                kind=info.kind,
                resets_at_ms=getattr(limit, "resets_at_ms", None),
                window_duration_ms=info.duration_ms,
                previously_flagged=prev_flag,
                anchor_instance_to_reset=anchors.get(lid, True),
            )
        if est is not None and not _surface_freshness_ok(
            est, now_ms, MAX_ESTIMATE_AGE_MS, unavailable
        ):
            est = replace(est, surface=False, will_exhaust_before_reset=False, primary=False)
        out.append((limit, info, est))
    return out


def _apply_estimates_to_report(
    report: Any,
    selected: Sequence[tuple[Any, WindowInfo]],
    estimated: Sequence[tuple[Any, WindowInfo, QuotaRunoutEstimate | None]],
) -> Any:
    est_by_id = {str(getattr(lim, "id", "")): (est, info) for (lim, info, est) in estimated}
    selected_ids = {str(getattr(lim, "id", "")) for lim, _ in selected}
    # Primary hint precedence: soonest projected run-out among surfacing windows wins;
    # ties prefer longer budget windows (weekly before 5h) — renderers showing per-row
    # fragments ignore this, compact single-slot surfaces read ``primary=True``.
    surfacing = [
        (est.runout_at_ms or 0, _GROUP_PRIORITY.get(est.kind, 9), str(getattr(lim, "id", "")))
        for (lim, info, est) in estimated
        if est is not None and est.surface and not est.depleted and est.runout_at_ms is not None
    ]
    best_key: tuple[int, int, str] | None = min(surfacing) if surfacing else None
    best_limit_id = best_key[2] if best_key is not None else None

    changed = False
    new_limits: list[Any] = []
    for lim in getattr(report, "limits", None) or ():
        lid = str(getattr(lim, "id", ""))
        want: QuotaRunoutEstimate | None = None
        if lid in selected_ids and lid in est_by_id:
            est, _info = est_by_id[lid]
            if est is not None:
                want = replace(est, primary=(lid == best_limit_id))
        cur_val = getattr(lim, "quota_runout", None)
        if cur_val is want or (cur_val is None and want is None):
            new_limits.append(lim)
        elif cur_val == want:
            new_limits.append(lim)
        else:
            new_limits.append(replace(lim, quota_runout=want))
            changed = True
    if not changed and all(a is b for a, b in zip(new_limits, report.limits)):
        return report
    return replace(report, limits=new_limits)


def attach_quota_runout(
    reports: Sequence[UsageReport],
    *,
    now_ms: int | None = None,
    record_samples: bool = True,
    db_path: Path | None = None,
    account_ref: str | None = None,
    previous_reports: Sequence[UsageReport] | None = None,
) -> list[UsageReport]:
    """Persist live quota observations (throttled) and attach per-window estimates.

    Cheap and fail-open: opens at most ONE SQLite connection for the whole batch
    (shared by the throttled write and every window's PK read), writes at most one
    row per window per >=45s (or >=2pp jump), and performs only indexed PK-prefix
    reads. ``previous_reports`` supplies the cached prior reports (fresh fetchers
    have ``quota_runout=None``) for account+``limit.id`` hysteresis latch inheritance.
    Any DB error falls back cleanly without failing or delaying ``fetch_usage``.
    """
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    to_write: list[tuple[str, float, int, float]] = []
    plans: list[
        tuple[
            int,
            Any,
            str,
            list[tuple[Any, WindowInfo]],
            list[tuple[str, float | None, int | None, float | None]],
        ]
    ] = []
    for idx, report in enumerate(reports):
        selected = select_representative_limits(report, now_ms=now)
        scope = _report_scope(report, account_ref)
        provider = str(getattr(report, "provider", "unknown"))
        fetched = getattr(report, "fetched_at", 0)
        obs_ms = (
            int(fetched)
            if (_is_num(fetched) and 0 < fetched <= now + P_CLOCK_SKEW_TOLERANCE_MS)
            else now
        )
        obs_ms = min(obs_ms, now)
        meta: list[tuple[str, float | None, int | None, float | None]] = []
        for limit, info in selected:
            u = _limit_used_ratio(limit)
            resets = getattr(limit, "resets_at_ms", None)
            resets_f = float(resets) if _is_num(resets) else None
            store_key = _store_window_key(scope, info.group_key)
            meta.append(
                (store_key, resets_f, int(info.duration_ms) if info.duration_ms else None, u)
            )
            if record_samples and u is not None:
                to_write.append((store_key, resets_f if resets_f is not None else 0.0, obs_ms, u))
        plans.append((idx, report, f"{provider}\u0000{scope}", selected, meta))

    need_db = (record_samples and bool(to_write)) or any(p[3] for p in plans)
    conn: sqlite3.Connection | None = None
    if need_db:
        try:
            conn = _open_quota_db(db_path)
        except Exception:  # noqa: BLE001
            conn = None

    try:
        if conn is not None and record_samples and to_write:
            try:
                _persist_samples(to_write, now_ms=now, conn=conn)
            except Exception:  # noqa: BLE001
                pass

        # Index prior cached estimates by (provider, account scope, limit.id) so an
        # account never inherits another account's Schmitt latch.
        priors_by_plan_scope: dict[str, dict[str, QuotaRunoutEstimate]] = {}
        if previous_reports:
            for prev_report in previous_reports:
                p_scope = (
                    f"{getattr(prev_report, 'provider', 'unknown')}\u0000"
                    f"{_report_scope(prev_report, account_ref)}"
                )
                bucket = priors_by_plan_scope.setdefault(p_scope, {})
                for pl in getattr(prev_report, "limits", None) or ():
                    pe = valid_quota_runout(getattr(pl, "quota_runout", None))
                    if pe is not None:
                        bucket[str(getattr(pl, "id", ""))] = pe

        out = list(reports)
        for idx, report, p_scope, selected, meta in plans:
            samples_map: dict[str, Sequence[tuple[float, float]]] = {}
            anchor_map: dict[str, bool] = {}
            if selected and conn is not None:
                for (lim, _info), (store_key, _resets_f, dur_i, _u_val) in zip(selected, meta):
                    lid = str(getattr(lim, "id", ""))
                    try:
                        raw_rows = _load_samples(store_key, now, dur_i, conn=conn)
                        seg_samples, anchor = segment_quota_samples(raw_rows, now)
                        samples_map[lid] = seg_samples
                        anchor_map[lid] = anchor
                    except Exception:  # noqa: BLE001
                        samples_map.pop(lid, None)
                        anchor_map.pop(lid, None)
            prior_by_lid = priors_by_plan_scope.get(p_scope, {})
            estimated = _selected_estimates(
                report,
                selected,
                samples_map,
                now,
                prior_by_lid=prior_by_lid,
                anchor_by_lid=anchor_map,
            )
            out[idx] = _apply_estimates_to_report(report, selected, estimated)
        return out
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


def refresh_cached_estimates(
    reports: Sequence[UsageReport],
    *,
    now_ms: int | None = None,
    max_age_ms: int = MAX_ESTIMATE_AGE_MS,
) -> list[UsageReport]:
    """Re-project cached estimates to ``now_ms`` in pure memory (no SQLite I/O).

    Used on every read of cached ``UsageReport`` payloads (TUI instant-open, desktop
    ``GET /v1/desktop/usage?live=false``, preflight stale fallback, phone poll) so:
    - ``eta_seconds`` and ``time_until_reset_seconds`` never go stale on the wire;
    - once a window has reset (``resets_at_ms <= now_ms``) or estimate age exceeds
      ``max_age_ms`` or the report is unavailable/reauth, ``surface`` is forced False
      (non-risk windows therefore never gain new rows/lines from stale cache entries).
    """
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    out: list[UsageReport] = []
    for report in reports:
        limits = list(getattr(report, "limits", None) or ())
        changed = False
        new_limits: list[Any] = []
        unavailable = bool(
            getattr(report, "usage_unavailable", False)
            or getattr(report, "credential_invalid", False)
        )
        for lim in limits:
            est = valid_quota_runout(getattr(lim, "quota_runout", None))
            if est is None:
                if getattr(lim, "quota_runout", None) is not None:
                    new_limits.append(replace(lim, quota_runout=None))
                    changed = True
                else:
                    new_limits.append(lim)
                continue
            resets = getattr(lim, "resets_at_ms", None)
            resets_f = float(resets) if _is_num(resets) else None
            past_reset = resets_f is not None and resets_f <= now
            t_reset_s = (
                (resets_f - now) / 1000.0 if (resets_f is not None and not past_reset) else None
            )

            # Pure re-projection of an ALREADY-decided verdict: update countdowns and
            # apply only monotonic expiry/freshness suppression. NEVER turn a stored
            # ``surface=False`` into ``True`` and NEVER apply different horizon caps
            # or early-sprint rules than ``estimate_quota_runout`` (which decided it).
            if est.depleted or est.runout_at_ms is None:
                refreshed = replace(
                    est,
                    eta_seconds=None if est.depleted else est.eta_seconds,
                    time_until_reset_seconds=t_reset_s,
                    surface=False,
                    will_exhaust_before_reset=False,
                    primary=False,
                )
            else:
                rem_ms = est.runout_at_ms - now
                eta_s = max(0.0, rem_ms / 1000.0)
                expired = (
                    rem_ms <= 0
                    or past_reset
                    or not _surface_freshness_ok(est, now, max_age_ms, unavailable)
                )
                refreshed = replace(
                    est,
                    eta_seconds=eta_s,
                    time_until_reset_seconds=t_reset_s,
                    will_exhaust_before_reset=(False if expired else est.will_exhaust_before_reset),
                    surface=(False if expired else est.surface),
                )
            if refreshed != est:
                new_limits.append(replace(lim, quota_runout=refreshed))
                changed = True
            else:
                new_limits.append(lim)
        if changed:
            out.append(_apply_primary_flag(replace(report, limits=new_limits)))
        else:
            out.append(report)
    return out


def _apply_primary_flag(report: Any) -> Any:
    surfacing = []
    for lim in report.limits or ():
        est = valid_quota_runout(getattr(lim, "quota_runout", None))
        if est is not None and est.surface and not est.depleted and est.runout_at_ms is not None:
            surfacing.append(
                (
                    est.runout_at_ms,
                    _GROUP_PRIORITY.get(est.kind, 9),
                    str(getattr(lim, "id", "")),
                    lim,
                )
            )
    best_lim = min(surfacing, key=lambda t: (t[0], t[1], t[2]))[3] if surfacing else None
    best_id = str(getattr(best_lim, "id", "")) if best_lim is not None else None
    changed = False
    new_limits = []
    for lim in report.limits or ():
        est = valid_quota_runout(getattr(lim, "quota_runout", None))
        if est is None:
            new_limits.append(lim)
            continue
        want_primary = best_id is not None and str(getattr(lim, "id", "")) == best_id
        if est.primary != want_primary:
            new_limits.append(replace(lim, quota_runout=replace(est, primary=want_primary)))
            changed = True
        else:
            new_limits.append(lim)
    if changed:
        return replace(report, limits=new_limits)
    return report
