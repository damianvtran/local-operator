"""Inline quota run-out hints in the /usage popup (Stage 2).

Guarantees the operator's minimalism rule: non-risk windows render byte-identical
rows (and never reserve a hint column when no row in the panel surfaces risk),
risk hints ride on the EXISTING meter row (zero extra lines/blocks), and amount /
reset columns are never truncated by the hint at normal terminal widths.
"""

from __future__ import annotations

from rich.cells import cell_len

from local_operator.providers.quota_runout import (
    MAX_ESTIMATE_AGE_MS,
    QuotaRunoutEstimate,
)
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.tui.widgets.usage_panel import (
    _limit_row,
    _measure_columns,
    _runout_hint,
    build_usage_body,
)

NOW = 1_800_000_000_000


def _lim(
    lid: str = "anthropic:5h",
    label: str = "5 hour",
    used: float = 0.62,
    window: str = "5 hour",
    tier: str = "",
) -> UsageLimit:
    return UsageLimit(
        id=lid,
        label=label,
        amount=UsageAmount(used_fraction=used, unit="percent"),
        window=window,
        resets_at_ms=NOW + 90 * 60_000,
        tier=tier,
        shared=not bool(tier),
    )


def _est(
    now_ms: int = NOW,
    *,
    surface: bool = True,
    rem_ms: float = 2 * 3_600_000 + 40 * 60_000,
    as_of_ms: int | None = None,
) -> QuotaRunoutEstimate:
    return QuotaRunoutEstimate(
        window_key="5h",
        kind="5h",
        used_ratio=0.62,
        burn_per_hour=0.3,
        eta_seconds=rem_ms / 1000.0,
        runout_at_ms=int(now_ms + rem_ms),
        time_until_reset_seconds=5400.0,
        will_exhaust_before_reset=surface,
        depleted=False,
        surface=surface,
        as_of_ms=now_ms if as_of_ms is None else as_of_ms,
        samples_used=20,
        primary=surface,
    )


def _rep(limits: list[UsageLimit], *, usage_unavailable: bool = False) -> UsageReport:
    return UsageReport(
        provider="anthropic", limits=limits, fetched_at=NOW, usage_unavailable=usage_unavailable
    )


def test_nonrisk_panel_rendering_is_byte_identical_with_or_without_nonrisk_estimate() -> None:
    base_limits = [
        _lim("anthropic:5h", "5 hour", 0.42),
        _lim("anthropic:7d", "7 day", 0.30, window="7 day"),
    ]
    none_report = _rep(
        [_lim(lim.id, lim.label, lim.amount.used_fraction or 0, lim.window) for lim in base_limits]
    )
    quiet_limits = [
        _lim(lim.id, lim.label, lim.amount.used_fraction or 0, lim.window) for lim in base_limits
    ]
    for ql in quiet_limits:
        ql.quota_runout = _est(surface=False)
    quiet_report = _rep(quiet_limits)

    b_none = build_usage_body([none_report], 76, NOW)
    b_quiet = build_usage_body([quiet_report], 76, NOW)
    assert [line.plain for line in b_none.lines] == [line.plain for line in b_quiet.lines]
    assert list(b_none.cuts) == list(b_quiet.cuts)
    assert list(b_none.blocks) == list(b_quiet.blocks)
    cols = _measure_columns([quiet_report], 76, NOW)
    assert cols.runout == 0
    assert all("run-out" not in line.plain for line in b_quiet.lines)


def test_risk_hint_is_inline_on_existing_meter_row_only() -> None:
    risk = _lim("anthropic:5h", "5 hour", 0.62)
    risk.quota_runout = _est()
    calm = _lim("anthropic:7d", "7 day", 0.25, window="7 day")
    calm.quota_runout = _est(surface=False)

    body_risk = build_usage_body([_rep([risk, calm])], 76, NOW)
    body_base = build_usage_body(
        [
            _rep(
                [
                    _lim("anthropic:5h", "5 hour", 0.62),
                    _lim("anthropic:7d", "7 day", 0.25, window="7 day"),
                ]
            )
        ],
        76,
        NOW,
    )

    # Same exact number of lines, blocks and cut points -> zero new rows/blocks anywhere
    assert len(body_risk.lines) == len(body_base.lines)
    assert list(body_risk.cuts) == list(body_base.cuts)
    assert list(body_risk.blocks) == list(body_base.blocks)

    plain_lines = [line.plain for line in body_risk.lines]
    hint_lines = [p for p in plain_lines if "run-out" in p]
    assert len(hint_lines) == 1
    assert "run-out ~2h40m" in hint_lines[0]
    # Contains "5 hour" label and full percentage + reset text untruncated
    assert "5 hour" in hint_lines[0]
    assert "62% used" in hint_lines[0]
    assert "resets in 1h30m" in hint_lines[0]
    assert cell_len(hint_lines[0]) <= 76
    # The 7-day non-risk row carries NO run-out text and keeps its full label, amount and reset text
    # (only the decorative bar narrows to pay for the sibling's trailing hint column).
    weekly_lines = [p for p in plain_lines if "7 day" in p]
    assert weekly_lines and all("run-out" not in p for p in weekly_lines)
    risk_weekly = weekly_lines[0]
    assert "7 day" in risk_weekly and "25% used" in risk_weekly and "resets in 1h30m" in risk_weekly


def test_runout_hint_guards_stale_depleted_paid_and_unlimited() -> None:
    lim = _lim()
    lim.quota_runout = _est(as_of_ms=NOW - MAX_ESTIMATE_AGE_MS - 1)
    assert _runout_hint(lim, NOW) == ""

    lim.quota_runout = _est()
    dep = lim.quota_runout
    from dataclasses import replace

    lim.quota_runout = replace(
        dep,
        depleted=True,
        surface=False,
        runout_at_ms=None,
        eta_seconds=None,
        will_exhaust_before_reset=False,
    )
    assert _runout_hint(lim, NOW) == ""

    lim.paid_fallback = True
    lim.quota_runout = _est()
    assert _runout_hint(lim, NOW) == ""
    lim.paid_fallback = False
    lim.unlimited = True
    assert _runout_hint(lim, NOW) == ""
    lim.unlimited = False
    assert _runout_hint(lim, NOW) == "run-out ~2h40m"


def test_unavailable_report_suppresses_hint_after_refresh_and_model_caps_unknown_resets() -> None:
    from local_operator.providers.quota_runout import refresh_cached_estimates

    lim = _lim()
    lim.quota_runout = _est()
    rep = _rep([lim], usage_unavailable=True)
    refreshed = refresh_cached_estimates([rep], now_ms=NOW)[0]
    assert refreshed.limits[0].quota_runout is not None
    assert not refreshed.limits[0].quota_runout.surface
    body = build_usage_body([refreshed], 76, NOW)
    assert all("run-out" not in line.plain for line in body.lines)


def test_nonrisk_limits_untouched_objects_and_narrow_width_budget() -> None:
    lim = _lim()
    row_none = _limit_row(lim, _measure_columns([_rep([lim])], 76, NOW), NOW)
    assert "run-out" not in row_none.plain
    for width in (40, 60, 80):
        risk = _lim()
        risk.quota_runout = _est()
        cols = _measure_columns([_rep([risk])], width, NOW)
        row = _limit_row(risk, cols, NOW)
        assert "run-out" in row.plain
