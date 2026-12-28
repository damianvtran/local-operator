"""Inline quota run-out hints in the /usage popup (Stage 2).

Guarantees the operator's minimalism rule and Wave 1 geometry contract:
- non-risk panels render byte-identical to pre-PR base and reserve zero hint cells;
- run-out is last to appear and first to yield: drawn ONLY out of ``base.bar`` surplus
  above ``BAR_MIN_CELLS``, never touching label, numbers, reset or ``reset_prefix``;
- zero extra lines/blocks on meter rows and no overlapping/right-edge drift.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from rich.cells import cell_len

from local_operator.providers.quota_runout import (
    MAX_ESTIMATE_AGE_MS,
    QuotaRunoutEstimate,
    refresh_cached_estimates,
)
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.tui.widgets import usage_panel as up
from local_operator.tui.widgets.usage_panel import (
    BAR_MAX_CELLS,
    BAR_MIN_CELLS,
    TIER_INDENT,
    _Columns,
    _display_amount,
    _limit_row,
    _measure_columns,
    _runout_hint,
    build_usage_body,
    format_amount,
    format_countdown,
)
from tests.unit.tui.test_usage_panel import _panel_app

NOW = 1_800_000_000_000


def _lim(
    lid: str = "anthropic:5h",
    label: str = "5 hour",
    used: float | None = 0.62,
    window: str = "5 hour",
    tier: str = "",
    *,
    resets_ms: int | None = None,
    amount: UsageAmount | None = None,
    provider_unit: str = "percent",
) -> UsageLimit:
    return UsageLimit(
        id=lid,
        label=label,
        amount=(
            amount if amount is not None else UsageAmount(used_fraction=used, unit=provider_unit)
        ),
        window=window,
        resets_at_ms=(NOW + 90 * 60_000) if resets_ms is None else resets_ms,
        tier=tier,
        shared=not bool(tier),
    )


def _est(
    now_ms: int = NOW,
    *,
    surface: bool = True,
    rem_ms: float = 2 * 3_600_000 + 40 * 60_000,
    kind: str = "5h",
    as_of_ms: int | None = None,
) -> QuotaRunoutEstimate:
    return QuotaRunoutEstimate(
        window_key=kind,
        kind=kind,
        used_ratio=0.62,
        burn_per_hour=0.3,
        eta_seconds=rem_ms / 1000.0 if surface else rem_ms / 1000.0,
        runout_at_ms=int(now_ms + rem_ms),
        time_until_reset_seconds=5400.0,
        will_exhaust_before_reset=surface,
        depleted=False,
        surface=surface,
        as_of_ms=now_ms if as_of_ms is None else as_of_ms,
        samples_used=20,
        primary=surface,
    )


def _rep(
    limits: list[UsageLimit],
    *,
    provider: str = "anthropic",
    usage_unavailable: bool = False,
) -> UsageReport:
    return UsageReport(
        provider=provider, limits=limits, fetched_at=NOW, usage_unavailable=usage_unavailable
    )


def _risky(lim: UsageLimit, rem_ms: float, kind: str) -> UsageLimit:
    lim.quota_runout = _est(surface=True, rem_ms=rem_ms, kind=kind)
    return lim


def _scenarios() -> dict[str, list[UsageReport]]:
    return {
        "risk_5h_only": [
            _rep(
                [
                    _risky(
                        _lim("anthropic:5h", "5 hour", 0.68, resets_ms=NOW + 102 * 60_000),
                        65 * 60_000,
                        "5h",
                    ),
                    _lim("anthropic:7d", "7 day", 0.30, "7 day", resets_ms=NOW + 4 * 86_400_000),
                ]
            )
        ],
        "risk_multi": [
            _rep(
                [
                    _risky(_lim("anthropic:5h", "5 hour", 0.68), 65 * 60_000, "5h"),
                    _lim("anthropic:7d", "7 day", 0.30, "7 day"),
                ]
            ),
            _rep(
                [
                    _risky(
                        _lim(
                            "openai:weekly", "7 day", 0.74, "7 day", resets_ms=NOW + 6 * 86_400_000
                        ),
                        (2 * 24 + 4) * 3_600_000,
                        "weekly",
                    )
                ],
                provider="openai",
            ),
            _rep(
                [
                    _risky(
                        _lim(
                            "kimi:monthly-total",
                            "Monthly total",
                            0.72,
                            "30d",
                            resets_ms=NOW + 23 * 86_400_000,
                        ),
                        (12 * 24 + 18) * 3_600_000,
                        "monthly",
                    )
                ],
                provider="kimi",
            ),
        ],
        "apikey_plus_sub": [
            _rep(
                [
                    _lim(
                        "openrouter:balance",
                        "Balance",
                        amount=UsageAmount(remaining=41.28, unit="usd"),
                        window="",
                        resets_ms=None,
                    ),
                ],
                provider="openrouter",
            ),
            _rep([_risky(_lim("anthropic:5h", "5 hour", 0.74), 65 * 60_000, "5h")]),
        ],
        "long_labels": [
            _rep(
                [
                    _risky(_lim("a:5h", "Kontingent Fünf Stunden", 0.72), 80 * 60_000, "5h"),
                    _lim("a:7d", "الحد الأسبوعي الإجمالي", 0.55, "7 day"),
                ]
            )
        ],
        "stress": [
            _rep(
                [
                    _lim(
                        "z:tok5",
                        "5 hour",
                        amount=UsageAmount(used=123456, limit=135000, unit="tokens"),
                        window="5h",
                    ),
                    _lim(
                        "z:req7",
                        "7 day",
                        amount=UsageAmount(used=1234, limit=1460, unit="requests"),
                        window="7d",
                    ),
                    _lim("z:pct1", "<1%", 0.004, "5h"),
                    _lim("z:pct100", "100%", 1.0, "5h"),
                    _risky(
                        _lim(
                            "z:mon", "Monthly total", 0.62, "30d", resets_ms=NOW + 20 * 86_400_000
                        ),
                        (12 * 24 + 18) * 3_600_000,
                        "monthly",
                    ),
                ],
                provider="zai",
            )
        ],
        "long_amt": [
            _rep(
                [
                    _lim(
                        "z:tok5",
                        "5 hour",
                        amount=UsageAmount(used=123456, limit=135000, unit="tokens"),
                        window="5h",
                    ),
                    _risky(
                        _lim(
                            "z:mon", "Monthly total", 0.55, "30d", resets_ms=NOW + 25 * 86_400_000
                        ),
                        (4 * 24 + 4) * 3_600_000,
                        "monthly",
                    ),
                ],
                provider="zai",
            )
        ],
    }


def _base_columns(reports: list[UsageReport], width: int, now_ms: float) -> _Columns:
    """Exact pre-PR (origin/main 9a1576e) ``_measure_columns`` math (runout=0)."""
    limits = [limit for report in reports for limit in report.limits]
    label_cells = [
        cell_len(limit.label) + (len(TIER_INDENT) if limit.tier else 0) for limit in limits
    ]
    numbers_cells = [
        cell_len(format_amount(_display_amount(limit)) or "not reported") for limit in limits
    ]
    reset_cells = [cell_len(format_countdown(limit.resets_in_ms(now_ms))) for limit in limits]
    capped = min(max(label_cells, default=0), max(12, width // 3))
    numbers = max(numbers_cells, default=0)
    longest_reset = max(reset_cells, default=0)

    def composed(label: int, prefix: str) -> tuple[int, int]:
        reset = (len(prefix) + longest_reset) if longest_reset else 0
        fixed = 2 + label + 2 + numbers + (2 + reset if reset else 0)
        return reset, fixed

    label, reset_prefix, reset = capped, up._RESET_PREFIX, 0
    for prefix in up._RESET_PREFIXES:
        candidate_reset, fixed = composed(capped, prefix)
        if fixed <= width:
            reset_prefix, reset = prefix, candidate_reset
            break
    else:
        reset_prefix = up._RESET_PREFIXES[-1]
        reset, fixed = composed(0, reset_prefix)
        label = max(1, min(capped, width - fixed))
        if fixed + label > width:
            reset_prefix, reset = "", 0
            label = max(1, min(capped, width - (2 + 2 + numbers)))

    fixed = 2 + label + 2 + numbers + (2 + reset if reset else 0)
    bar = max(0, min(BAR_MAX_CELLS, width - fixed - 2))
    return _Columns(label=label, numbers=numbers, reset=reset, bar=bar, reset_prefix=reset_prefix)


def _row_right_edge(cols: _Columns) -> int:
    total = 2 + cols.label
    if cols.bar:
        total += 2 + cols.bar
    total += 2 + cols.numbers
    if cols.reset:
        total += 2 + cols.reset
    if cols.runout:
        total += 2 + cols.runout
    return total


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

    for width in (40, 60, 76, 100, 129):
        b_none = build_usage_body([none_report], width, NOW)
        b_quiet = build_usage_body([quiet_report], width, NOW)
        assert [line.plain for line in b_none.lines] == [line.plain for line in b_quiet.lines]
        assert list(b_none.cuts) == list(b_quiet.cuts)
        assert list(b_none.blocks) == list(b_quiet.blocks)
        cols = _measure_columns([quiet_report], width, NOW)
        assert cols == _base_columns([quiet_report], width, NOW)
        assert cols.runout == 0


@pytest.mark.asyncio
async def test_nonrisk_render_lines_for_test_unchanged_at_operator_widths() -> None:
    limits = [
        _lim("anthropic:5h", "5 hour", 0.42, resets_ms=NOW + 102 * 60_000),
        _lim("anthropic:7d", "7 day", 0.30, "7 day", resets_ms=NOW + 4 * 86_400_000 + 2 * 60_000),
    ]
    quiet = [replace(lim, quota_runout=_est(surface=False)) for lim in limits]
    for term_w in (60, 72, 80, 100, 120):
        async with _panel_app(size=(term_w, 30)) as panel:
            panel.set_clock(NOW)
            panel.show_reports([_rep(limits)], now_ms=NOW)
            rows_none = panel.render_lines_for_test()
            panel.show_reports([_rep(quiet)], now_ms=NOW)
            rows_quiet = panel.render_lines_for_test()
        assert rows_none == rows_quiet
        assert all("out in" not in r and "run-out" not in r for r in rows_none)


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

    assert len(body_risk.lines) == len(body_base.lines)
    assert list(body_risk.cuts) == list(body_base.cuts)
    assert list(body_risk.blocks) == list(body_base.blocks)

    plain_lines = [line.plain for line in body_risk.lines]
    hint_lines = [p for p in plain_lines if "out in ~" in p]
    assert len(hint_lines) == 1
    assert "out in ~2h40m" in hint_lines[0]
    assert "5 hour" in hint_lines[0]
    assert "62%" in hint_lines[0]
    assert "resets in 1h30m" in hint_lines[0]
    assert cell_len(hint_lines[0]) <= 76
    weekly_lines = [p for p in plain_lines if "7 day" in p]
    assert weekly_lines and all("out in ~" not in p for p in weekly_lines)
    risk_weekly = weekly_lines[0]
    assert "7 day" in risk_weekly and "25%" in risk_weekly and "resets in 1h30m" in risk_weekly


def test_tui_geometry_invariants_across_full_width_sweep() -> None:
    """Manager acceptance (a)-(d) on every scenario and every terminal width 40..140."""
    scenarios = _scenarios()
    for name, reports in scenarios.items():
        base_runout_state: list[int] = []
        base_bars: list[int] = []
        for term_w in range(40, 141):
            body_w = max(1, term_w - 11)
            base = _base_columns(reports, body_w, NOW)
            cols = _measure_columns(reports, body_w, NOW)
            limits = [lim for rep in reports for lim in rep.limits]

            # (a) bar floor or exact base baseline.
            if cols.runout > 0:
                assert cols.bar >= BAR_MIN_CELLS, (name, term_w, cols)
            else:
                assert cols == base, (name, term_w, cols, base)
                assert cols.bar == base.bar

            # (b) label / reset_prefix / numbers / reset NEVER degraded vs base.
            assert cols.label == base.label, (name, term_w)
            assert cols.reset_prefix == base.reset_prefix, (name, term_w)
            assert cols.numbers == base.numbers and cols.reset == base.reset, (name, term_w)

            # (d) all meter rows have identical right edges and zero overlaps.
            rows = [_limit_row(lim, cols, NOW) for lim in limits]
            rights = {cell_len(r.plain) for r in rows}
            assert rights == {_row_right_edge(cols)}, (name, term_w, rights)
            base_rights = {cell_len(_limit_row(lim, base, NOW).plain) for lim in limits}
            assert rights == base_rights, (name, term_w, rights, base_rights)
            # Segment intervals [start, end) must be disjoint with 2-cell gaps.
            intervals = [(0, 2), (2, 2 + cols.label)]
            cursor = 2 + cols.label
            if cols.bar:
                intervals.append((cursor + 2, cursor + 2 + cols.bar))
                cursor += 2 + cols.bar
            intervals.append((cursor + 2, cursor + 2 + cols.numbers))
            cursor += 2 + cols.numbers
            if cols.reset:
                intervals.append((cursor + 2, cursor + 2 + cols.reset))
                cursor += 2 + cols.reset
            if cols.runout:
                intervals.append((cursor + 2, cursor + 2 + cols.runout))
            overlaps = sum(1 for a, b in zip(intervals, intervals[1:]) if a[1] > b[0])
            assert overlaps == 0, (name, term_w, intervals)
            if cols.runout > 0 and base.reset_prefix == "resets in ":
                for r, lim in zip(rows, limits):
                    cd = format_countdown(lim.resets_in_ms(NOW))
                    if cd:
                        assert f"resets in {cd}" in r.plain, (name, term_w, r.plain)

            # (c) track regimes to prove runout never flickers off once base.bar grows,
            # and bar never drops below base / oscillates inside a regime.
            base_runout_state.append(cols.runout)
            base_bars.append(cols.bar)

        # Once hints appear they never vanish again at a wider terminal (no 4->0->1->0).
        seen_hint = False
        for ro in base_runout_state:
            if ro > 0:
                seen_hint = True
            elif seen_hint:
                raise AssertionError(f"{name}: runout flickered off on wider terminal")


def test_bar_and_hint_monotonicity_within_regimes() -> None:
    for name, reports in _scenarios().items():
        prev_ro_bars: list[int] = []
        prev_base_bars: list[int] = []
        last_ro: int | None = None
        for term_w in range(40, 141):
            body_w = max(1, term_w - 11)
            base = _base_columns(reports, body_w, NOW)
            cols = _measure_columns(reports, body_w, NOW)
            if last_ro is not None and (cols.runout > 0) == (last_ro > 0):
                if cols.runout > 0:
                    # Uniform constant cost within hint-on regime -> non-decreasing
                    # wherever base.bar itself is non-decreasing.
                    if base.bar >= prev_base_bars[-1]:
                        assert cols.bar >= prev_ro_bars[-1], (name, term_w)
                else:
                    assert cols.bar == base.bar
            prev_ro_bars.append(cols.bar)
            prev_base_bars.append(base.bar)
            last_ro = cols.runout


def test_runout_hint_guards_stale_depleted_paid_and_unlimited() -> None:
    lim = _lim()
    lim.quota_runout = _est(as_of_ms=NOW - MAX_ESTIMATE_AGE_MS - 1)
    assert _runout_hint(lim, NOW) == ""

    lim.quota_runout = _est()
    dep = lim.quota_runout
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
    assert _runout_hint(lim, NOW) == "out in ~2h40m"


def test_unavailable_report_suppresses_hint_after_refresh() -> None:
    lim = _lim()
    lim.quota_runout = _est()
    rep = _rep([lim], usage_unavailable=True)
    refreshed = refresh_cached_estimates([rep], now_ms=NOW)[0]
    assert refreshed.limits[0].quota_runout is not None
    assert not refreshed.limits[0].quota_runout.surface
    body = build_usage_body([refreshed], 76, NOW)
    assert all("out in ~" not in line.plain for line in body.lines)


def test_nonrisk_limits_untouched_objects_and_narrow_width_budget() -> None:
    lim = _lim()
    row_none = _limit_row(lim, _measure_columns([_rep([lim])], 76, NOW), NOW)
    assert "out in ~" not in row_none.plain
    for width in (40, 60, 80, 100, 120):
        risk = _lim()
        risk.quota_runout = _est()
        reports = [_rep([risk])]
        base = _base_columns(reports, width, NOW)
        cols = _measure_columns(reports, width, NOW)
        row = _limit_row(risk, cols, NOW)
        if cols.runout:
            assert "out in ~" in row.plain and cols.bar >= BAR_MIN_CELLS
        else:
            assert row.plain == _limit_row(risk, base, NOW).plain
