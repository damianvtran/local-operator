"""TUI usage panel rendering of run rates and Radient spend detail rows."""

from __future__ import annotations

from contextlib import asynccontextmanager

import pytest
from rich.cells import cell_len
from textual.app import App, ComposeResult
from textual.containers import Container

from local_operator.providers.spend_run_rate import SpendRunRate
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.tui.widgets.usage_panel import (
    UsagePanel,
    binding_limit,
    build_usage_body,
    collect_stats,
)


class _Host(App[None]):
    def compose(self) -> ComposeResult:
        with Container(id="usage-host"):
            yield UsagePanel()


@asynccontextmanager
async def _panel_app(size: tuple[int, int] = (80, 24)):
    app = _Host()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        yield app.query_one(UsagePanel)


def _report(rr: SpendRunRate | None = None, provider: str = "radient") -> UsageReport:
    return UsageReport(
        provider=provider,
        fetched_at=1_790_000_000_000,
        limits=[
            UsageLimit(
                id=f"{provider}:balance",
                label="Credit balance (USD)" if provider == "radient" else "Balance (USD)",
                amount=UsageAmount(remaining=42.5, unit="usd"),
                window="lifetime",
                status="ok",
            ),
            UsageLimit(
                id="radient:key-spend" if provider == "radient" else f"{provider}:spend",
                label="Key spend" if provider == "radient" else "Key spend",
                amount=UsageAmount(used=123.45, unit="usd"),
                window="30d" if provider == "radient" else "lifetime",
                detail=(
                    "$45.00 last 30 days · $4.50 last 24h · $30.10 last 7 days"
                    if provider == "radient"
                    else "$4.50 last 24h · $30.10 last 7 days"
                ),
            ),
        ],
        spend_run_rate=rr,
    )


def test_tui_renders_run_rate_rows_and_radient_detail_when_populated() -> None:
    rr = SpendRunRate(14.25, 427.5, "key", "radient_spend_series", 5.0, 1_790_000_000_000)
    body = build_usage_body([_report(rr)], width=80, now_ms=1_790_000_000_000)
    texts = [line.plain for line in body.lines]
    joined = "\n".join(texts)
    assert "Daily run rate" in joined and "14.25 USD/day" in joined, texts
    assert "Monthly run rate" in joined and "427.50 USD/mo" in joined, texts
    assert "Estimated from recent spend on this API key." in joined
    # Radient `limit.detail` is mapped into body.details and painted in a full window.
    assert "$45.00 last 30 days · $4.50 last 24h · $30.10 last 7 days" in joined
    detail_lines = [t for i, t in enumerate(texts) if i in body.details]
    assert any("last 30 days" in t and "last 24h" in t for t in detail_lines)
    assert any("Estimated from recent spend on this API key." in t for t in detail_lines)


def test_tui_omits_run_rate_when_absent_or_non_finite_or_negative() -> None:
    for rr in (
        None,
        SpendRunRate(float("nan"), 10.0, "key", "b", 1.0, 1),
        SpendRunRate(10.0, float("inf"), "key", "b", 1.0, 1),
        SpendRunRate(-1.0, 10.0, "key", "b", 1.0, 1),
        SpendRunRate(True, 10.0, "key", "b", 1.0, 1),  # type: ignore[arg-type]
    ):
        body = build_usage_body([_report(rr)], width=80, now_ms=1_790_000_000_000)
        texts = [line.plain for line in body.lines]
        assert not any("Daily run rate" in t for t in texts), texts
        assert not any("Monthly run rate" in t for t in texts), texts


def test_run_rate_rows_never_contribute_to_meter_stats_or_binding() -> None:
    base = _report(None)
    with_rr = _report(
        SpendRunRate(500.0, 15_000.0, "account", "balance_drawdown", 5.0, 1_790_000_000_000)
    )
    assert collect_stats([base]) == collect_stats([with_rr])
    assert binding_limit(base) == binding_limit(with_rr)
    assert collect_stats([base]).exhausted == 0
    assert collect_stats([base]).warning == 0


def test_account_and_balance_scope_hints_render() -> None:
    b1 = build_usage_body(
        [
            _report(
                SpendRunRate(20.0, 600.0, "account", "radient_spend_series", 5.0, 1),
                provider="radient",
            )
        ],
        width=80,
        now_ms=1_790_000_000_000,
    )
    assert "Estimated from your own recent usage, not total organization spend." in "\n".join(
        t.plain for t in b1.lines
    )
    b2 = build_usage_body(
        [
            _report(
                SpendRunRate(20.0, 600.0, "account", "balance_drawdown", 5.0, 1),
                provider="deepseek",
            )
        ],
        width=80,
        now_ms=1_790_000_000_000,
    )
    assert "Estimated from recent account spend." in "\n".join(t.plain for t in b2.lines)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(40, 24), (40, 18), (24, 16), (80, 24)])
async def test_narrow_width_and_overflow_scroll_keep_run_rates_reachable(
    size: tuple[int, int],
) -> None:
    rr = SpendRunRate(1234.56, 37036.8, "key", "openrouter_counter", 6.0, 1_790_000_000_000)
    async with _panel_app(size=size) as panel:
        # Put many limits above so the block overflows the viewport budget.
        base = _report(rr, provider="openrouter")
        extra = [
            UsageLimit(
                id=f"extra-{i}",
                label=f"Window {i}",
                amount=UsageAmount(used=10.0, limit=100.0, unit="percent"),
                window="5h",
            )
            for i in range(8)
        ]
        base.limits = [*extra, *base.limits]
        panel.show_reports([base], now_ms=1_790_000_000_000)
        content_width = panel._content_width()

        # Top view: never overflows horizontally, never crashes.
        top_rows = panel.render_lines_for_test()
        assert max(cell_len(r) for r in top_rows) <= content_width, (size, top_rows)

        # Walk the scroll range: run-rate rows are content rows and must be
        # reachable by scrolling (no clipping past the viewport or scrollbar).
        seen = []
        for off in range(0, len(base.limits) + 30):
            panel._offset = off
            rows = panel.render_lines_for_test()
            assert max(cell_len(r) for r in rows) <= content_width, (size, off, rows)
            seen.extend(rows)
        joined = "\n".join(seen)
        if size[0] >= 60:
            assert "Daily run rate" in joined and "Monthly run rate" in joined, (size, joined)
        # Label-first truncation protects the dollar figures: with explicit `/day`
        # and `/mo` suffixes on 5-digit amounts, a 40-col terminal ellipsizes the
        # label slightly before ever clipping cents or the velocity suffix.
        assert "37036.80 USD/mo" in joined and "1234.56 USD/day" in joined, (size, joined)


@pytest.mark.asyncio
async def test_usage_health_identical_with_and_without_spend_run_rate() -> None:
    from local_operator.providers.usage import usage_health

    a = _report(None, provider="radient")
    b = _report(
        SpendRunRate(120.0, 3600.0, "account", "radient_spend_series", 7.0, 1), provider="radient"
    )
    assert usage_health(a, "gpt-x").state == usage_health(b, "gpt-x").state


def test_openrouter_spend_detail_and_velocity_suffixes_fit_width_budgets() -> None:
    rr = SpendRunRate(14.25, 427.5, "key", "openrouter_counter", 4.5, 1_790_000_000_000)
    rep = _report(rr, provider="openrouter")
    # Real producer detail shape after explicit cumulative-spend wording.
    rep.limits[1].detail = "$1.25 spent today · $4.50 spent this week · $9.75 spent this month"
    for width in (40, 60, 80, 120):
        body = build_usage_body([rep], width=width, now_ms=1_790_000_000_000)
        assert max(cell_len(line.plain) for line in body.lines) <= width, width
        joined = "\n".join(line.plain for line in body.lines)
        if width >= 60:
            assert "14.25 USD/day" in joined and "427.50 USD/mo" in joined, joined
        if width >= 80:
            assert "spent today" in joined and "spent this month" in joined, joined
