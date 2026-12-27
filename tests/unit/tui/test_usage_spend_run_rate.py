"""TUI usage panel rendering of run rates and Radient spend detail rows."""

from __future__ import annotations

from contextlib import asynccontextmanager

import pytest
from rich.cells import cell_len
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.widgets import Static

from local_operator.providers.spend_run_rate import SpendRunRate
from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
from local_operator.tui import theme as theme_mod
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
                    "$4.50 last 24h · $30.10 last 7d · $45.00 last 30d"
                    if provider == "radient"
                    else "$1.25 today · $4.50 this week · $9.75 this month"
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
    # Compact 1-row lane at width 80: Daily label + both /day and /mo figures.
    lane_rows = [(i, t) for i, t in enumerate(texts) if "USD/day" in t]
    assert len(lane_rows) == 1, texts
    idx, lane = lane_rows[0]
    assert "Daily run rate" in lane and "14.25 USD/day" in lane and "427.50 USD/mo" in lane
    assert "Monthly run rate" not in joined
    # No visible scope hint row anywhere.
    assert "Estimated from" not in joined
    # Radient `limit.detail` is still mapped into body.details and painted whole.
    detail_text = "$4.50 last 24h · $30.10 last 7d · $45.00 last 30d"
    detail_indices = [i for i, t in enumerate(texts) if detail_text in t]
    assert len(detail_indices) == 1 and detail_indices[0] in body.details
    # Attached directly after the anchor detail row, never a detail itself, always a cut.
    assert idx == detail_indices[0] + 1
    assert idx not in body.details
    assert idx + 1 in body.cuts
    meter_pos = next(i for i, t in enumerate(texts) if "Key spend" in t)
    assert meter_pos < detail_indices[0] < idx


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


def _openrouter_report(rr: SpendRunRate | None) -> UsageReport:
    return UsageReport(
        provider="openrouter",
        fetched_at=1_790_000_000_000,
        limits=[
            UsageLimit(
                id="openrouter:balance",
                label="Credits balance",
                amount=UsageAmount(remaining=1250.82, unit="usd"),
                window="lifetime",
                detail="$100.50 purchased",
            ),
            UsageLimit(
                id="openrouter:spend",
                label="Key spend",
                amount=UsageAmount(used=9187.69, unit="usd"),
                window="lifetime",
                detail="$382.94 today · $1097.60 this week · $2176.01 this month",
            ),
            UsageLimit(
                id="openrouter:total-spend",
                label="Total spend",
                amount=UsageAmount(used=42399.18, unit="usd"),
                window="lifetime",
            ),
        ],
        spend_run_rate=rr,
    )


def test_run_rate_anchors_to_key_spend_detail_before_total_spend() -> None:
    rr = SpendRunRate(412.18, 12365.40, "key", "openrouter_counter", 5.0, 1_790_000_000_000)
    body = build_usage_body([_openrouter_report(rr)], width=75, now_ms=1_790_000_000_000)
    texts = [line.plain for line in body.lines]
    key_idx = next(i for i, t in enumerate(texts) if "Key spend" in t)
    detail_idx = key_idx + 1
    total_idx = next(i for i, t in enumerate(texts) if "Total spend" in t)
    assert "$382.94 today · $1097.60 this week · $2176.01 this month" in texts[detail_idx]
    assert detail_idx in body.details
    # Run rate sits immediately after Key spend's detail, before Total spend,
    # with NO leading blank line and NO visible scope hint.
    lane_idx = detail_idx + 1
    assert "Daily run rate" in texts[lane_idx]
    assert "412.18 USD/day" in texts[lane_idx] and "12365.40 USD/mo" in texts[lane_idx]
    assert lane_idx < total_idx
    assert texts[lane_idx].strip()
    assert sum("USD/day" in t for t in texts) == 1
    assert lane_idx not in body.details and lane_idx + 1 in body.cuts
    assert "Estimated from" not in "\n".join(texts)
    assert all(i != lane_idx for i in body.details)


def test_account_and_balance_fallback_placement_without_visible_scope_hints() -> None:
    # Radient OAuth account scope: attaches under Your spend detail.
    acct_rr = SpendRunRate(20.0, 600.0, "account", "radient_spend_series", 5.0, 1)
    acct_report = UsageReport(
        provider="radient",
        fetched_at=1_790_000_000_000,
        limits=[
            UsageLimit(
                id="radient:user-spend",
                label="Your spend",
                amount=UsageAmount(used=600.0, unit="usd"),
                window="30d",
                detail="$20.00 last 24h · $140.00 last 7d · $600.00 last 30d",
            ),
            UsageLimit(
                id="radient:balance",
                label="Credit balance (USD)",
                amount=UsageAmount(remaining=100.0, unit="usd"),
            ),
        ],
        spend_run_rate=acct_rr,
    )
    b1 = build_usage_body([acct_report], width=75, now_ms=1_790_000_000_000)
    t1 = [t.plain for t in b1.lines]
    your_idx = next(i for i, t in enumerate(t1) if "Your spend" in t)
    assert "Your spend" in t1[your_idx] and "$20.00 last 24h" in t1[your_idx + 1]
    assert "Daily run rate" in t1[your_idx + 2] and "20.00 USD/day" in t1[your_idx + 2]
    assert "Estimated from" not in "\n".join(t1)
    assert sum("USD/day" in t for t in t1) == 1

    # DeepSeek balance drawdown: no user-spend row -> first limit with detail.
    b2 = build_usage_body(
        [
            UsageReport(
                provider="deepseek",
                fetched_at=1_790_000_000_000,
                limits=[
                    UsageLimit(
                        id="deepseek:balance:usd",
                        label="Balance (USD)",
                        amount=UsageAmount(remaining=50.0, unit="usd"),
                        detail="100.00 USD paid · 20.00 USD granted",
                    ),
                ],
                spend_run_rate=SpendRunRate(3.0, 90.0, "account", "balance_drawdown", 5.0, 1),
            )
        ],
        width=75,
        now_ms=1_790_000_000_000,
    )
    t2 = [t.plain for t in b2.lines]
    bal_idx = next(i for i, t in enumerate(t2) if "Balance (USD)" in t)
    assert "100.00 USD paid" in t2[bal_idx + 1]
    assert "Daily run rate" in t2[bal_idx + 2] and "3.00 USD/day" in t2[bal_idx + 2]
    assert "Estimated from" not in "\n".join(t2)

    # No anchor row matches (custom limit ids, key scope): fallback ONCE after rows.
    b3 = build_usage_body(
        [
            UsageReport(
                provider="custom",
                fetched_at=1_790_000_000_000,
                limits=[
                    UsageLimit(
                        id="custom:quota",
                        label="Quota",
                        amount=UsageAmount(used=1.0, limit=10.0, unit="usd"),
                    )
                ],
                spend_run_rate=SpendRunRate(20.0, 600.0, "key", "openrouter_counter", 5.0, 1),
            )
        ],
        width=80,
        now_ms=1_790_000_000_000,
    )
    t3 = [t.plain for t in b3.lines]
    lane_rows = [(i, t) for i, t in enumerate(t3) if "USD/day" in t]
    assert len(lane_rows) == 1, t3
    idx3, lane3 = lane_rows[0]
    assert "20.00 USD/day" in lane3 and "600.00 USD/mo" in lane3
    assert t3[idx3 - 1].strip(), "fallback run rate must not follow a blank line"
    assert "Estimated from" not in "\n".join(t3)


def test_run_rate_compact_widths_75_55_and_two_row_fallback_35() -> None:
    rr = SpendRunRate(412.18, 12365.40, "key", "openrouter_counter", 5.0, 1_790_000_000_000)
    for width in (75, 55):
        body = build_usage_body([_openrouter_report(rr)], width=width, now_ms=1_790_000_000_000)
        texts = [line.plain for line in body.lines]
        lanes = [(i, t) for i, t in enumerate(texts) if "USD/day" in t]
        assert len(lanes) == 1, (width, texts)
        idx, lane = lanes[0]
        assert "Daily run rate" in lane and "412.18 USD/day" in lane and "12365.40 USD/mo" in lane
        assert "…" not in lane and cell_len(lane.rstrip()) <= width
        assert idx + 1 in body.cuts and idx not in body.details
        # Detail is NOT truncated at 38 (or meter-ink) cells; all $ figures intact.
        # (57 indented cells fit whole at compose width 75; at 55 only the final
        # word's tail ellipsizes, never a dollar figure.)
        detail = next(lines for lines in body.lines if "$382.94 today" in lines.plain)
        assert cell_len(detail.plain.rstrip()) <= width
        assert cell_len(detail.plain.rstrip()) > 38, (width, detail.plain)
        for figure in ("$382.94", "$1097.60", "$2176.01"):
            assert figure in detail.plain, (width, detail.plain)
        if width == 75:
            assert (
                detail.plain.rstrip()
                == ("  $382.94 today · $1097.60 this week · $2176.01 this month")
                and "…" not in detail.plain
            )
        assert "Estimated from" not in "\n".join(texts)

    narrow = build_usage_body([_openrouter_report(rr)], width=35, now_ms=1_790_000_000_000)
    ntexts = [line.plain for line in narrow.lines]
    day_rows = [(i, t) for i, t in enumerate(ntexts) if "USD/day" in t]
    mo_rows = [(i, t) for i, t in enumerate(ntexts) if "USD/mo" in t]
    assert len(day_rows) == 1 and len(mo_rows) == 1, ntexts
    di, day_row = day_rows[0]
    mi, mo_row = mo_rows[0]
    assert mi == di + 1, "fallback emits two adjacent rows"
    assert "Daily run rate" in day_row and "412.18 USD/day" in day_row
    assert "Monthly run rate" in mo_row and "12365.40 USD/mo" in mo_row
    # Full figures and full labels survive unellipsized at width 35.
    assert "…" not in day_row and "…" not in mo_row
    assert cell_len(day_row.rstrip()) <= 35
    assert cell_len(mo_row.rstrip()) <= 35
    assert di not in narrow.details and mi not in narrow.details
    # Narrow 2-row lane is atomic with its anchor meter: single closing cut after
    # both lane rows, never a cut between meter and lane or inside the lane.
    assert di + 1 not in narrow.cuts and mi + 1 in narrow.cuts
    assert "Estimated from" not in "\n".join(ntexts)


def test_long_fr_label_ellipsizes_before_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    import local_operator.tui.widgets.usage_panel as up

    real_t = up._t

    def fake_t(msg: object) -> str:
        key = getattr(msg, "code", "")
        if key == "tui.usage.daily_run_rate":
            return "Rythme de dépense quotidien"
        if key == "tui.usage.monthly_run_rate":
            return "Rythme de dépense mensuel"
        return real_t(msg)  # type: ignore[arg-type]

    monkeypatch.setattr(up, "_t", fake_t)
    rr = SpendRunRate(412.18, 12365.40, "key", "openrouter_counter", 5.0, 1)
    body = build_usage_body([_openrouter_report(rr)], width=35, now_ms=1)
    texts = [line.plain for line in body.lines]
    day = next(t for t in texts if "USD/day" in t)
    mo = next(t for t in texts if "USD/mo" in t)
    assert "…" in day and "…" in mo
    assert "412.18 USD/day" in day and "12365.40 USD/mo" in mo
    assert day.index("…") < day.index("412.18 USD/day")
    assert mo.index("…") < mo.index("12365.40 USD/mo")
    assert max(cell_len(t) for t in texts) <= 35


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
            # 1-row compact lane carries Daily label and both figures together.
            assert any(
                "Daily run rate" in r and "1234.56 USD/day" in r and "37036.80 USD/mo" in r
                for r in seen
            ), (size, seen)
        elif size[0] == 40:
            # Outer 40 -> body compose width ~29 -> 2-row fallback with
            # label-first ellipsis and complete figures on separate rows.
            assert any("Daily run r" in r and "1234.56 USD/day" in r for r in seen), seen
            assert any("Monthly run" in r and "37036.80 USD/mo" in r for r in seen), seen
        # Label-first truncation protects the dollar figures at every width.
        assert "37036.80 USD/mo" in joined and "1234.56 USD/day" in joined, (size, joined)
        assert "Estimated from" not in joined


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
    # Original producer wording restored so shipped translations stay valid.
    rep.limits[1].detail = "$1.25 today · $4.50 this week · $9.75 this month"
    for width in (40, 55, 60, 75, 80, 120):
        body = build_usage_body([rep], width=width, now_ms=1_790_000_000_000)
        assert max(cell_len(line.plain) for line in body.lines) <= width, width
        joined = "\n".join(line.plain for line in body.lines)
        if width >= 55:
            assert any(
                "14.25 USD/day" in line.plain and "427.50 USD/mo" in line.plain
                for line in body.lines
            ), joined
        if width >= 55:
            assert "$1.25 today · $4.50 this week · $9.75 this month" in joined
        assert "spent today" not in joined
        assert "Estimated from" not in joined


@pytest.mark.asyncio
async def test_panel_compose_width_75_detail_untruncated_end_to_end() -> None:
    rr = SpendRunRate(412.18, 12365.40, "key", "openrouter_counter", 5.0, 1_790_000_000_000)
    rep = _openrouter_report(rr)
    async with _panel_app(size=(80, 30)) as panel:
        panel.show_reports([rep], now_ms=1_790_000_000_000)
        w = panel._body_content_width()
        # Panel auto-hugs content (w=71 here); compose width 75 is also covered
        # directly via build_usage_body(width=75) above. Both keep detail whole.
        assert w >= 55, w
        rows = panel.render_lines_for_test()
        assert any(
            "$382.94 today · $1097.60 this week · $2176.01 this month" in r and "…" not in r
            for r in rows
        ), rows
        assert any(
            "Daily run rate" in r and "412.18 USD/day" in r and "12365.40 USD/mo" in r for r in rows
        ), rows


# ---------------------------------------------------------------------------
# Designer remediation D1 / D2 / D6 / D7 regressions
# ---------------------------------------------------------------------------


def _d1_d2_reports(fr: bool = False) -> list[UsageReport]:
    import time

    now_ms = int(time.time() * 1000)
    rr_key = SpendRunRate(14.25, 427.50, "key", "openrouter_counter", 5.0, now_ms)
    rr_ledger = SpendRunRate(8.5, 255.0, "key", "api_ledger", 6.0, now_ms)
    rr_acct = SpendRunRate(20.0, 600.0, "account", "radient_spend_series", 10.0, now_ms)
    est_detail = (
        "Environ 120–180 messages locaux · Environ 40–60 messages cloud"
        if fr
        else "~120–180 local messages · ~40–60 cloud messages"
    )
    key_label = "Clé API spend (clé)" if fr else "API key spend"
    or_rep = _openrouter_report(rr_key)
    or_rep.fetched_at = now_ms
    return [
        or_rep,
        UsageReport(
            provider="radient",
            fetched_at=now_ms,
            limits=[
                UsageLimit(
                    id="radient:balance",
                    label="Credit balance (USD)",
                    amount=UsageAmount(remaining=42.5, unit="usd"),
                    window="lifetime",
                    status="ok",
                ),
                UsageLimit(
                    id="radient:key-spend",
                    label="Key spend",
                    amount=UsageAmount(used=123.45, unit="usd"),
                    window="30d",
                    detail="$4.50 last 24h · $30.10 last 7d · $45.00 last 30d",
                ),
            ],
            spend_run_rate=None,
        ),
        UsageReport(
            provider="radient",
            fetched_at=now_ms,
            limits=[
                UsageLimit(
                    id="radient:user-spend",
                    label="Your spend",
                    amount=UsageAmount(used=1200.0, unit="usd"),
                    window="lifetime",
                    detail="$50.00 last 24h · $350.00 last 7d · $1500.00 last 30d",
                ),
            ],
            spend_run_rate=rr_acct,
        ),
        UsageReport(
            provider="openai",
            fetched_at=now_ms,
            limits=[
                UsageLimit(
                    id="openai:credits",
                    label="Extra credits",
                    amount=UsageAmount(remaining=62500.0, unit="credits"),
                    window="lifetime",
                    status="unknown",
                    detail=est_detail,
                ),
            ],
        ),
        UsageReport(
            provider="google",
            fetched_at=now_ms,
            limits=[
                UsageLimit(
                    id="google:key-spend",
                    label=key_label,
                    amount=UsageAmount(used=31.0, unit="usd"),
                    window="lifetime",
                    status="unknown",
                    detail="$2.00 last 24h · $14.00 last 7d · $31.00 last 30d",
                ),
            ],
            spend_run_rate=rr_ledger,
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size,fr",
    [
        ((80, 30), False),
        ((64, 28), False),
        ((120, 36), False),
        ((64, 28), True),
    ],
)
async def test_d1_d2_details_reachable_and_anchor_never_detached(
    size: tuple[int, int], fr: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pin D1 (details reachable across scroll, never crowded out by blanks)
    and D2 (run-rate lane never leads a window slice without its anchor meter)."""
    import local_operator.tui.widgets.usage_panel as up

    if fr:
        real_t = up._t

        def fake_t(msg: object) -> str:
            code = getattr(msg, "code", "")
            if code == "tui.usage.daily_run_rate":
                return "Rythme quotidien estimé"
            if code == "tui.usage.monthly_run_rate":
                return "Rythme mensuel estimé"
            return real_t(msg)  # type: ignore[arg-type]

        monkeypatch.setattr(up, "_t", fake_t)

    reports = _d1_d2_reports(fr=fr)
    expected_details = [
        "$382.94 today · $1097.60 this week · $2176.01 this month",
        "$4.50 last 24h · $30.10 last 7d · $45.00 last 30d",
        "$50.00 last 24h · $350.00 last 7d · $1500.00 last 30d",
        (
            "Environ 120–180 messages locaux · Environ 40–60 messages cloud"
            if fr
            else "~120–180 local messages · ~40–60 cloud messages"
        ),
        "$2.00 last 24h · $14.00 last 7d · $31.00 last 30d",
    ]

    async with _panel_app(size=size) as panel:
        panel.show_reports(reports)
        panel._offset = 0
        panel._repaint()
        max_off = panel._max_offset()

        # D1: on compact viewports, every detail reachable at some scroll offset.
        # When budget fits all informative rows it must be visible on FIRST paint.
        seen_texts: list[str] = []
        initial_body = panel._body()
        panel._offset = 0
        panel._repaint()
        _init_win, _ = panel._window_rows(initial_body, panel._body_budget())
        assert any(
            i in initial_body.details for i in panel._window_content_rows
        ), f"D1 regression: initial paint at {size} painted 0 details"
        for off in range(max_off + 1):
            panel._offset = off
            panel._repaint()
            body = panel._body()
            window, _ = panel._window_rows(body, panel._body_budget())
            seen_texts.extend(line.plain for line in window)
            # D2: for every body line index chosen into this window (including any
            # painted details), a lane row must NEVER be the first informative row
            # of its block in the window without its preceding anchor meter/detail.
            chosen_body = panel._window_content_rows
            chosen_set = set(chosen_body)
            for idx in chosen_body:
                if idx in body.lanes:
                    prev = idx - 1
                    while prev >= 0 and (
                        prev in body.lanes
                        or prev in body.details
                        or not body.lines[prev].plain.strip()
                    ):
                        prev -= 1
                    prev_txt = body.lines[prev].plain if prev >= 0 else None
                    assert prev in chosen_set, (
                        f"lane {idx} detached at off {off}: "
                        f"{body.lines[idx].plain!r} vs prev {prev_txt!r}"
                    )

        joined = "\n".join(seen_texts)
        for detail in expected_details:
            needle = detail.split(" · ")[0]
            assert (
                needle in joined
            ), f"detail {detail!r} unreachable across offsets (max_off={max_off}):\n{joined}"


def test_d2_generic_key_spend_anchor_and_d6_indent() -> None:
    now_ms = 1_790_000_000_000
    rr = SpendRunRate(8.5, 255.0, "key", "api_ledger", 6.0, now_ms)
    detail = "$2.00 last 24h · $14.00 last 7d · $31.00 last 30d"
    for provider in ("openai", "google", "google-vertex", "mistral"):
        body = build_usage_body(
            [
                UsageReport(
                    provider=provider,
                    limits=[
                        UsageLimit(
                            id=f"{provider}:key-spend",
                            label="API key spend",
                            amount=UsageAmount(used=31.0, unit="usd"),
                            window="lifetime",
                            status="unknown",
                            detail=detail,
                        )
                    ],
                    spend_run_rate=rr,
                )
            ],
            width=64,
            now_ms=now_ms,
        )
        texts = [line.plain for line in body.lines]
        m = next(i for i, t in enumerate(texts) if "API key spend" in t)
        d = next(i for i, t in enumerate(texts) if "$2.00 last 24h" in t)
        lane = next(i for i, t in enumerate(texts) if "8.50 USD/day" in t)
        assert m < d < lane == d + 1
        # D6: TIER_INDENT two-space alignment on lane row, aligned with detail above.
        assert texts[lane].startswith("  ") and not texts[lane].startswith("   ")
        assert texts[d].startswith("  ") and texts[lane][2:].lstrip().startswith("Daily run rate")
        # D2: only ONE cut after the lane — never between meter/detail and lane.
        assert d not in body.cuts and m not in body.cuts and (lane + 1) in body.cuts
        assert lane in body.lanes

    # D7: 64-col detail trims whole trailing segment at ` · ` boundary when needed.
    long_detail = (
        "$382.94 last 24h today · $1097.60 last 7d this week · $2176.01 last 30d this month"
    )
    body64 = build_usage_body(
        [
            UsageReport(
                provider="openrouter",
                limits=[
                    UsageLimit(
                        id="openrouter:spend",
                        label="Key spend",
                        amount=UsageAmount(used=9187.69, unit="usd"),
                        detail=long_detail,
                    )
                ],
            )
        ],
        width=64,
        now_ms=now_ms,
    )
    drow = next(line.plain for line in body64.lines if "382.94" in line.plain)
    assert cell_len(drow.rstrip()) <= 64
    assert drow.rstrip().endswith("…")
    # Segment boundary respected: never cuts inside "this month".
    assert "this m…" not in drow and "this we…" not in drow


# ---------------------------------------------------------------------------
# MAJOR 1 (D1 incomplete) regressions: informative detail reachability, fairness,
# zero blank spacer competition, and atomic run-rate/meter windowing
# ---------------------------------------------------------------------------


class _CssDockApp(App[None]):
    """CSS-mounted ``UsagePanel`` above a docked composer bar (real layout path)."""

    def __init__(self, dock_height: int = 1) -> None:
        super().__init__()
        # Assign on the class because Textual declares ``App.CSS`` as a ClassVar;
        # instance-level assignment raises pyright's reportAttributeAccessIssue.
        type(self).CSS = f"""
        #usage-host {{ height: auto; max-height: 100%; }}
        #fake-dock {{
            dock: bottom;
            height: {dock_height};
            background: $lo-sunken;
            color: $lo-ink-muted;
        }}
        Screen {{ background: $lo-sunken; }}
        """

    def get_css_variables(self) -> dict[str, str]:
        m = theme_mod.tcss_variable_map(theme_mod.current_theme())
        m.setdefault("lo-ink-muted", theme_mod.semantic_color("muted"))
        m.setdefault("lo-ink", theme_mod.semantic_color("fg"))
        m.setdefault("lo-ink-dim", theme_mod.semantic_color("dim"))
        return {**m, **super().get_css_variables()}

    def compose(self) -> ComposeResult:
        with Container(id="usage-host"):
            yield UsagePanel()
        yield Static("❯ Ask anything", id="fake-dock")


def _major1_fixtures(locale: str, now_ms: int) -> dict[str, list[UsageReport]]:
    """Reviewer 3-report, designer 4-report (same money), and 2-row narrow lanes."""
    rr_or = SpendRunRate(412.18, 12365.40, "key", "openrouter_counter", 5.0, now_ms)
    rr_acct = SpendRunRate(44.29, 1328.75, "account", "radient_spend_series", 5.0, now_ms)
    or_rep = UsageReport(
        provider="openrouter",
        fetched_at=now_ms,
        limits=[
            UsageLimit(
                id="openrouter:balance",
                label="Credits balance",
                amount=UsageAmount(remaining=1250.82, unit="usd"),
                window="lifetime",
                detail="$100.50 purchased",
            ),
            UsageLimit(
                id="openrouter:spend",
                label="Key spend",
                amount=UsageAmount(used=9187.69, unit="usd"),
                window="lifetime",
                detail=(
                    "$382.94 aujourd’hui · $1097.60 cette semaine · $2176.01 ce mois-ci"
                    if locale == "fr"
                    else "$382.94 today · $1097.60 this week · $2176.01 this month"
                ),
            ),
            UsageLimit(
                id="openrouter:total-spend",
                label="Total spend",
                amount=UsageAmount(used=42399.18, unit="usd"),
                window="lifetime",
            ),
        ],
        spend_run_rate=rr_or,
    )
    rad_oauth = UsageReport(
        provider="radient",
        fetched_at=now_ms,
        limits=[
            UsageLimit(
                id="radient:balance",
                label="Credit balance (USD)",
                amount=UsageAmount(remaining=150.0, unit="usd"),
                window="lifetime",
            ),
            UsageLimit(
                id="radient:user-spend",
                label="Your spend",
                amount=UsageAmount(used=1328.75, unit="usd"),
                window="30d",
                detail="$44.29 last 24h · $304.80 last 7d · $1328.75 last 30d",
            ),
        ],
        spend_run_rate=rr_acct,
    )
    openai_funded = UsageReport(
        provider="openai",
        fetched_at=now_ms,
        limits=[
            UsageLimit(
                id="openai:5h",
                label="5 hour",
                amount=UsageAmount(used_fraction=0.22, unit="percent"),
                window="5h",
            ),
            UsageLimit(
                id="openai:7d",
                label="7 day",
                amount=UsageAmount(used_fraction=0.41, unit="percent"),
                window="7d",
            ),
            UsageLimit(
                id="openai:credits",
                label="Extra credits",
                amount=UsageAmount(remaining=26.4, unit="credits"),
                window="lifetime",
                detail=(
                    "~1 240–3 890 messages locaux · ~310–970 tâches cloud"
                    if locale == "fr"
                    else "~1,240–3,890 local messages · ~310–970 cloud tasks"
                ),
                detail_hint="hint",
            ),
        ],
    )
    rev3 = [or_rep, rad_oauth, openai_funded]

    rad_key = UsageReport(
        provider="radient",
        fetched_at=now_ms,
        limits=[
            UsageLimit(
                id="radient:key-spend",
                label="Key spend",
                amount=UsageAmount(used=123.45, unit="usd"),
                window="30d",
                detail="$4.50 last 24h · $30.10 last 7d · $45.00 last 30d",
            ),
        ],
    )
    # Designer 4-report: OpenRouter key spend ($382.94 today…), Radient key spend,
    # Radient OAuth account detail, and OpenAI funded estimate.
    des4 = [or_rep, rad_key, rad_oauth, openai_funded]

    from dataclasses import replace

    rr_hi = SpendRunRate(12345.67, 370370.10, "key", "openrouter_counter", 5.0, now_ms)
    rr_hi_acct = SpendRunRate(23456.78, 703703.40, "account", "radient_spend_series", 5.0, now_ms)
    rev3_2row = [
        replace(or_rep, spend_run_rate=rr_hi),
        replace(rad_oauth, spend_run_rate=rr_hi_acct),
        openai_funded,
    ]
    return {"rev3": rev3, "des4": des4, "rev3_2row": rev3_2row}


@pytest.mark.asyncio
@pytest.mark.parametrize("fixture_name", ["rev3", "des4", "rev3_2row"])
@pytest.mark.parametrize("size", [(80, 30), (64, 28), (120, 36)])
@pytest.mark.parametrize("locale", ["en", "fr"])
async def test_d1_detail_groups_reachable_fairly_and_d2_never_detaches(
    fixture_name: str,
    size: tuple[int, int],
    locale: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every non-truncated detail on every present meter is reached across 0..max_offset
    while 0 run-rate detachment, 0 detail orphans, 0 over-budget and 0 blank-ahead-of-detail
    violations hold at every integer offset on a CSS-mounted ``UsagePanel``."""
    import time

    import local_operator.tui.widgets.usage_panel as up
    from local_operator.i18n.text import set_active_locale

    set_active_locale(locale)
    monkeypatch.setattr(up, "is_dark_theme", lambda: True, raising=False)
    now_ms = int(time.time() * 1000)
    reports = _major1_fixtures(locale, now_ms)[fixture_name]
    try:
        app = _CssDockApp(dock_height=1)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            panel = app.query_one(UsagePanel)
            panel.set_clock(now_ms)
            panel.show_reports(reports, now_ms=now_ms)
            await pilot.pause()

            budget = panel._body_budget()
            body = panel._body()
            width = panel._body_content_width()
            max_off = panel._max_offset()

            non_trunc_details = [
                (d, body.lines[d].plain.rstrip())
                for d in sorted(body.details)
                if body.lines[d].plain.strip() and not body.lines[d].plain.rstrip().endswith("…")
            ]
            assert non_trunc_details, (fixture_name, size, locale, "expected non-truncated details")

            # Specific named details from each brief fixture that fit width must be present
            # in the body's detail inventory and (if non-truncated) reached below.
            required_nontrunc_substrings = ["last 24h"]
            if fixture_name in ("rev3", "rev3_2row"):
                required_nontrunc_substrings.append(
                    "messages locaux" if locale == "fr" else "local messages"
                )
            else:
                required_nontrunc_substrings.append("$4.50 last 24h")
            # ``today`` detail is 66 cells wide: whole at 80x30/120x36, legitimately
            # segment-truncated at 64x28 (whose non-truncated details are asserted below).
            today_token = "aujourd’hui" if locale == "fr" else "today"
            assert any(today_token in body.lines[d].plain for d in body.details)
            if size[0] >= 80:
                required_nontrunc_substrings.append(today_token)
            # Specific named details from each brief fixture that fit width must
            # exist non-truncated in the body's detail inventory (and are checked
            # for reachability over 0..max_offset below).
            for sub in required_nontrunc_substrings:
                assert any(
                    sub in body.lines[d].plain and not body.lines[d].plain.rstrip().endswith("…")
                    for d in body.details
                ), (sub, [body.lines[d].plain for d in body.details])

            seen_offsets: dict[int, set[int]] = {d: set() for d, _ in non_trunc_details}
            seen_render: set[int] = set()

            # Real key scrolling must stay inside [0, max_offset] without exceptions.
            panel.focus()
            await pilot.press("end", "up", "pagedown", "home", "down", "down")
            assert 0 <= panel._offset <= panel._max_offset()

            for off in range(max_off + 1):
                panel._offset = off
                panel._repaint()
                window, _ = panel._window_rows(body, budget)
                comp = panel.render_lines_for_test()
                _ = panel._compose_rows()
                painted = list(panel._window_content_rows)
                assert [body.lines[i].plain for i in painted] == [w.plain for w in window]
                assert len(painted) <= budget, (off, len(painted), budget)
                pset = set(painted)

                # No decorative blank spacers when details are still unpainted and
                # window has informative units: air never consumes room ahead of details.
                assert all(
                    body.lines[i].plain.strip() for i in painted
                ), f"blank row painted at off {off}: {[body.lines[i].plain for i in painted]}"

                first_row, _ = panel._body_region(budget)
                comp_body = comp[first_row : first_row + len(painted)]
                for d, plain in non_trunc_details:
                    if any(row_s[:width].rstrip() == plain for row_s in comp_body):
                        seen_render.add(d)

                for pos, bidx in enumerate(painted):
                    if bidx in body.details:
                        assert (
                            pos > 0 and painted[pos - 1] == bidx - 1
                        ), f"orphan detail {bidx} at off {off}: {painted}"
                        if bidx in seen_offsets:
                            seen_offsets[bidx].add(off)

                # D2: every painted run-rate lane has its exact anchor meter above it in
                # this window, with ONLY its own detail/lane rows between them.
                for lane in body.lanes:
                    if lane not in pset:
                        continue
                    assert painted.index(lane) > 0, (off, "lane painted as first window row")
                    meter = lane - 1
                    while meter >= 0 and (
                        meter in body.lanes
                        or meter in body.details
                        or not body.lines[meter].plain.strip()
                    ):
                        meter -= 1
                    assert (
                        meter >= 0 and meter in pset
                    ), f"detached lane {lane} at off {off}: meter {meter} not in {painted}"
                    assert painted.index(meter) < painted.index(lane)
                    between = [p for p in painted if meter < p < lane]
                    assert all(
                        b in body.details or b in body.lanes for b in between
                    ), f"foreign row between meter {meter} and lane {lane}: {between}"

            assert not panel.region.overlaps(app.query_one("#fake-dock").region)
            # Every non-truncated detail string is reachable at >=1 offset (both in
            # body window indices and in the actually rendered panel rows).
            missing = [d for d, _ in non_trunc_details if not seen_offsets[d]]
            missing_render = [d for d, _ in non_trunc_details if d not in seen_render]
            assert not missing and not missing_render, (
                f"unreachable non-truncated details ({fixture_name} {size} {locale}): "
                f"body={missing} render={missing_render}"
            )
            # Every present detail group is reachable at >=1 offset as well.
            seen_all_details: set[int] = set()
            for off in range(max_off + 1):
                rows_idx, _ = panel._window_indices(body, budget, off)
                seen_all_details.update(i for i in rows_idx if i in body.details)
            assert set(body.details) <= seen_all_details, (body.details, sorted(seen_all_details))
            # max_offset must never be 0 when a detail group would be unreachable at offset 0.
            win0, _ = panel._window_rows(body, budget)
            win0_idxs, _ = panel._window_indices(body, budget, 0)
            win0_details = set(win0_idxs) & set(body.details)
            if max_off == 0:
                assert all(d in win0_details for d, _ in non_trunc_details)
    finally:
        set_active_locale("en")
