"""The `/usage` popup — rendering, scrolling, and the numbers it must state.

The rows are a pure function of ``(reports, width, now)``, so almost everything
here runs without an app. The three tests carried over from the old transcript
table (a remaining-only balance, unit labels, a fraction-only window) are the
regressions that surface still has to pass: the popup replaced the renderer, so
it inherits the renderer's contract.
"""

from __future__ import annotations

import re
from contextlib import asynccontextmanager

import pytest
from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Container

from local_operator.providers.usage import (
    USAGE_PROVIDERS,
    ResetConsumeResult,
    UsageAmount,
    UsageLimit,
    UsageReport,
)
from local_operator.tui import theme as theme_mod
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.editor import Editor
from local_operator.tui.widgets.usage_panel import (
    BAR_UNKNOWN,
    MARK_KNOWN,
    MARK_UNKNOWN,
    PANEL_MAX_WIDTH,
    PANEL_MIN_WIDTH,
    PANEL_PADDING_ROWS,
    PANEL_WIDTH_MARGIN,
    RESET_CHOOSE_MAX,
    UsageDismissed,
    UsagePanel,
    UsageRefreshRequested,
    UsageResetRequested,
    _account_status_note,
    _fit_status_note,
    binding_limit,
    build_usage_body,
    collect_stats,
    format_age,
    format_amount,
    format_countdown,
    reset_candidates,
    usage_bar,
)

# The boot app's fake session, reused rather than re-declared: the frame tests
# below need the REAL app (the lightweight host declares no CSS_PATH, so the
# card's padding and fill — half of what "centred" means — are not in its
# frames), and what they need from a session is only that one starts.
from tests.unit.tui.test_app_pilot import FakeSession, _factory

#: A wide-enough panel that nothing truncates, so a failure is about content.
WIDTH = 76


def _lines(
    reports, width: int = WIDTH, now: float = 0.0, header_ms: float | None = None
) -> list[str]:
    return [line.plain for line in build_usage_body(reports, width, now, header_ms).lines]


def _report(*limits, provider: str = "anthropic", notes: str | None = None, identity=None):
    return UsageReport(provider=provider, limits=list(limits), notes=notes, identity=identity)


def _percent(limit_id: str, label: str, percent: float, **kwargs) -> UsageLimit:
    return UsageLimit(
        id=limit_id,
        label=label,
        amount=UsageAmount(
            used=percent,
            limit=100.0,
            remaining=100.0 - percent,
            used_fraction=percent / 100.0,
            unit="percent",
        ),
        **kwargs,
    )


# -- inherited renderer contract -------------------------------------------
def test_a_remaining_only_balance_renders_its_number() -> None:
    """Both account-balance fetchers report `remaining` with no `used` — neither
    vendor gives a limit to derive spend from. A renderer that printed a value
    only when `used` was set left a row labelled "Balance" that never said how
    much, and for DeepSeek no digit anywhere on screen."""
    lines = _lines(
        [
            _report(
                UsageLimit(
                    id="kimi:balance",
                    label="Balance (USD)",
                    amount=UsageAmount(remaining=12.5, unit="usd"),
                    window="lifetime",
                ),
                provider="kimi",
                notes="voucher $2.50 + cash $10.00",
            ),
            _report(
                UsageLimit(
                    id="deepseek:balance:cny",
                    label="Balance (CNY)",
                    # No UNIT_LABELS entry for CNY: the number must still print,
                    # just without a currency it did not earn.
                    amount=UsageAmount(remaining=70.0, unit="unknown"),
                    window="lifetime",
                ),
                provider="deepseek",
            ),
        ]
    )
    joined = "\n".join(lines)
    assert "12.50 USD left" in joined, lines
    assert "70 left" in joined, lines
    assert "voucher $2.50 + cash $10.00" in joined, lines


def _balance(limit_id: str, label: str, remaining: float, **kwargs) -> UsageLimit:
    """A balance-only row: a `remaining` with no denominator to derive from."""
    return UsageLimit(
        id=limit_id,
        label=label,
        amount=UsageAmount(remaining=remaining, unit="usd"),
        window="lifetime",
        **kwargs,
    )


def test_a_statused_balance_row_is_drawn_as_a_number_we_have() -> None:
    """The mark said "not reported" for a balance the endpoint had just
    reported: a balance-only amount has no fraction BY CONSTRUCTION, so keying
    the mark on the fraction could only ever draw it hollow."""
    lines = _lines([_report(_balance("deepseek:balance:usd", "Balance (USD)", 120.0, status="ok"))])
    row = next(line for line in lines if "Balance (USD)" in line)
    assert row.startswith(f"{MARK_KNOWN} "), row
    # The BAR stays dotted: a proportion genuinely is unknown here.
    assert BAR_UNKNOWN in row, row


def test_a_row_with_no_status_at_all_is_still_drawn_as_unknown() -> None:
    """The mark keys on knowledge, not on having a row: a provider that reports
    neither a fraction nor a status has told us nothing."""
    lines = _lines([_report(UsageLimit(id="a:?", label="Mystery", amount=UsageAmount(unit="usd")))])
    row = next(line for line in lines if "Mystery" in line)
    assert row.startswith(f"{MARK_UNKNOWN} "), row


def test_the_footer_does_not_call_a_reported_balance_unreported() -> None:
    """`2 not reported` for two balances the panel is printing was the footer
    contradicting the rows directly above it."""
    stats = collect_stats(
        [
            _report(
                _balance("deepseek:balance:cny", "Balance (CNY)", 863.0, status="ok"),
                _balance("deepseek:balance:usd", "Balance (USD)", 120.0, status="ok"),
                provider="deepseek",
            )
        ]
    )
    assert stats.unknown == 0
    assert stats.describe() == "2 windows"


def test_an_exhausted_balance_reads_as_exhausted_in_the_tally() -> None:
    """A dead account and a funded one must not tally alike."""
    stats = collect_stats(
        [
            _report(
                _balance("deepseek:balance:usd", "Balance (USD)", 0.0, status="exhausted"),
                provider="deepseek",
            )
        ]
    )
    assert (stats.exhausted, stats.unknown) == (1, 0)
    assert stats.describe() == "1 window · 1 exhausted"


def test_a_limit_detail_renders_directly_under_its_own_row() -> None:
    """The split is an annotation on one meter, so it has to sit against that
    meter rather than at the end of the block."""
    lines = _lines(
        [
            _report(
                _balance(
                    "deepseek:balance:usd",
                    "Balance (USD)",
                    120.0,
                    status="ok",
                    detail="100.00 USD paid · 20.00 USD granted",
                ),
                _balance("deepseek:balance:cny", "Balance (CNY)", 863.0, status="ok"),
                provider="deepseek",
            )
        ]
    )
    index = next(i for i, line in enumerate(lines) if "Balance (USD)" in line)
    assert lines[index + 1].strip() == "100.00 USD paid · 20.00 USD granted", lines
    # And the row without a split gets no line of its own.
    assert lines[index + 2].lstrip().startswith(MARK_KNOWN), lines


def _detail_shapes() -> list[tuple[str, list[UsageReport], float, float | None]]:
    """The shapes whose windows have to hold the annotation contract.

    One per way a detail can land in a block: on every meter, on the last meter
    only (the trailing row is the pair — the frame QA reproduced), on the first
    only (the frame Q2 is about: a wasted row of allowance with no meter lost),
    on a single-currency block, on a dead account, in a block that has to keep a
    staleness note ahead of its meters, and in a report with a sibling provider
    below it so a window can end at a block boundary.
    """
    funded = _report(
        _balance(
            "deepseek:balance:cny",
            "Balance (CNY)",
            863.0,
            status="ok",
            detail="800.00 CNY paid · 63.00 CNY granted",
        ),
        _balance(
            "deepseek:balance:usd",
            "Balance (USD)",
            120.0,
            status="ok",
            detail="100.00 USD paid · 20.00 USD granted",
        ),
        provider="deepseek",
    )
    one_currency = _report(
        _balance(
            "deepseek:balance:usd",
            "Balance (USD)",
            120.0,
            status="ok",
            detail="100.00 USD paid · 20.00 USD granted",
        ),
        provider="deepseek",
    )
    split_last = _report(
        _balance("deepseek:balance:cny", "Balance (CNY)", 863.0, status="ok"),
        _balance("deepseek:balance:eur", "Balance (EUR)", 42.0, status="ok"),
        _balance(
            "deepseek:balance:usd",
            "Balance (USD)",
            120.0,
            status="ok",
            detail="100.00 USD paid · 20.00 USD granted",
        ),
        provider="deepseek",
    )
    split_first = _report(
        _balance(
            "deepseek:balance:usd",
            "Balance (USD)",
            120.0,
            status="ok",
            detail="100.00 USD paid · 20.00 USD granted",
        ),
        _balance("deepseek:balance:eur", "Balance (EUR)", 42.0, status="ok"),
        provider="deepseek",
    )
    dead = _report(
        _balance(
            "deepseek:balance:usd",
            "Balance (USD)",
            0.0,
            status="exhausted",
            detail="0.00 USD paid · 0.00 USD granted",
        ),
        provider="deepseek",
    )
    stale = _report(
        _balance(
            "deepseek:balance:usd",
            "Balance (USD)",
            120.0,
            status="ok",
            detail="100.00 USD paid · 20.00 USD granted",
        ),
        provider="deepseek",
        identity="me@example.com",
    )
    # 10 minutes behind a `just now` header: past the TTL*1.25 threshold, so the
    # block renders a note above its meters and the note has to survive the same
    # compaction the meters do.
    stale.fetched_at = 1
    sibling = [
        funded,
        _report(_percent("anthropic:7d", "7 day", 41.0, shared=True), provider="anthropic"),
    ]
    return [
        ("funded", [funded], 0.0, None),
        ("one-currency", [one_currency], 0.0, None),
        ("split-last", [split_last], 0.0, None),
        ("split-first", [split_first], 0.0, None),
        ("dead", [dead], 0.0, None),
        ("stale", [stale], 600_000.0, 600_000.0),
        ("siblings", sibling, 0.0, None),
    ]


def _row_indices(body, window) -> list[int]:
    """Which of ``body``'s rows a window paints, by identity.

    The window hands back the body's own ``Text`` objects, so identity — not
    equality — is what says which row it is: two rows can legitimately carry the
    same characters.
    """
    where = {id(line): index for index, line in enumerate(body.lines)}
    return [where[id(row)] for row in window]


def test_the_annotation_never_costs_a_meter_at_any_budget_or_offset() -> None:
    """The window contract, swept over EVERY budget and EVERY offset.

    A detail is droppable decoration attached to the meter above it. Two rules
    must hold in every window, and the first version of this change (a meter and
    its detail as one indivisible cut unit) broke the second in a way a
    one-offset test could not see: with ``budget == 2`` the pair did not fit, so
    the loop kept *nothing* and 100x18 painted a provider heading with no
    numbers under it where the base tree painted one.

    * no window paints a detail whose meter is not in the SAME window — not as
      its first row, not at any scroll offset, not under compaction;
    * the meters win every tie: at the same budget and the same position, the
      window paints every detail-free row the tree without annotations painted
      (and so never fewer rows than it used, or a row of the allowance would be
      going to a split while a meter went unshown).

    The bare body is the tree those rules were written against: derived from the
    same rows with the details taken out, so the comparison needs no second
    checkout and no invented baseline.
    """
    panel = UsagePanel()
    for name, reports, now, header in _detail_shapes():
        body = build_usage_body(reports, WIDTH, now, header)
        bare = body.skeleton()
        assert body.details, f"{name}: the shape must carry an annotation to prove anything"
        for budget in range(1, len(body.lines) + 3):
            for offset in range(len(body.lines) + 1):
                panel._offset = offset
                window, _ = panel._window_rows(body, budget)
                rows = _row_indices(body, window)
                for index in rows:
                    if index in body.details:
                        assert index - 1 in rows, (
                            name,
                            budget,
                            offset,
                            [body.lines[shown].plain for shown in rows],
                        )
                # Same budget, same content position — the bare tree is the floor.
                panel._offset = body.content_at(offset)
                bare_window, _ = panel._window_rows(bare, budget)
                bare_rows = _row_indices(bare, bare_window)
                assert [body.content_at(index) for index in rows if index not in body.details] == (
                    bare_rows
                ), (name, budget, offset)
                assert len(rows) >= len(bare_rows), (name, budget, offset)


def test_a_budget_that_holds_a_meter_shows_it() -> None:
    """Q1/Q2 by witness: the metric the frames were measured on.

    QA's frame is `budget == 2` with the split on the trailing balance and
    ``showing 6 of 6`` over an empty block. The second half of the finding is
    that ``budget == 4`` painted the same three rows as ``budget == 3``, one row
    of allowance going nowhere. Both are arithmetic, so both are asserted as
    numbers: every budget up to the block's own height paints a heading plus one
    row per meter that fits, and never fewer rows than the last budget did.
    """
    panel = UsagePanel()
    reports = _detail_shapes()[2][1]  # split-last: heading, blank, 3 balances
    body = build_usage_body(reports, WIDTH, 0.0)
    painted: list[int] = []
    for budget in range(2, 6):
        panel._offset = body.blocks[0][0]
        window, _ = panel._window_rows(body, budget)
        rows = [row.plain for row in window]
        painted.append(len(rows))
        assert any("Balance" in row for row in rows), (budget, rows)
    # From budget 2 up, the allowance buys a meter at every step: 3 and 4 must not
    # be the same three rows, and 4 spends its spare row on the last meter.
    # (Budget 1 paints the heading alone, which the base tree did too.)
    assert painted == [2, 3, 4, 5], painted
    # And the annotation is not lost to the fix: given a card that fits the whole
    # block, every informative row is painted, the split included. Decorative
    # spacer air never spends budget ahead of a detail (D1).
    panel._offset = body.blocks[0][0]
    full, _ = panel._window_rows(body, len(body.lines))
    assert _row_indices(body, full) == [
        i for i in range(len(body.lines)) if body.lines[i].plain.strip()
    ], [row.plain for row in full]


def _scrolling_reports() -> list[UsageReport]:
    """The funded block plus enough providers below it that the card scrolls.

    Reaching the clamp is the point: the R1 frame came from scrolling INTO the
    deepseek block, which only happens when there is somewhere below it to go.
    """
    return [
        _detail_shapes()[0][1][0],
        *(
            _report(_percent(f"a{index}:7d", "7 day", 41.0, shared=True), provider=f"p-{index}")
            for index in range(6)
        ),
    ]


def _width_reports() -> list[UsageReport]:
    """The funded block plus the percentage window that squeezes its bar.

    This is the shape D3 was measured on: the sibling's countdown and percentage
    take the measured columns, so at 60 columns the balance rows collapse to a
    single bar dot and their right edge — where the NUMBER ends — stops well
    inside the card, leaving the row's tail as padding.
    """
    return [
        _detail_shapes()[0][1][0],
        _report(
            _percent("anthropic:7d", "7 day", 41.0, shared=True, resets_at_ms=96 * 3600_000),
            provider="anthropic",
            identity="me@example.com",
        ),
    ]


def test_an_annotation_stays_within_body_width_without_meter_ink_cap() -> None:
    """Detail rows cap to the card's full body width, never meter ink rstrip.

    Measuring against `meter.plain.rstrip()` sliced spend dollar figures
    mid-number on rows whose bar/countdown cells are empty. A detail still
    lives directly under its meter in `body.details` (droppable decoration),
    never exceeds `width`, ellipsizes overflow with a visible marker on narrow
    cards, and uses AA-contrast `muted` ink rather than low-contrast `dim`.
    """
    from rich.style import Style

    from local_operator.tui import theme as theme_mod

    muted_color = Style(color=theme_mod.semantic_color("muted")).color
    for width in (120, 100, 89, 80, 74, 69, 49, 40):
        body = build_usage_body(_width_reports(), width, 0.0)
        lines = body.lines
        for full in (
            "800.00 CNY paid · 63.00 CNY granted",
            "100.00 USD paid · 20.00 USD granted",
        ):
            detail_idx = next(i for i, line in enumerate(lines) if full[:12] in line.plain)
            detail = lines[detail_idx]
            assert cell_len(detail.plain.rstrip()) <= width, (width, detail.plain)
            assert detail_idx in body.details
            assert "Balance (" in lines[detail_idx - 1].plain
            assert isinstance(detail.style, Style) and detail.style.color == muted_color
            # Full body width fits the complete detail (34-35 indented cells)
            # even where the meter's own ink stops well before it.
            assert detail.plain.rstrip() == f"  {full}", (width, detail.plain)

    narrow = build_usage_body(_width_reports(), 24, 0.0).lines
    row = next(line for line in narrow if "CNY paid" in line.plain)
    assert row.plain.rstrip().endswith("…"), row.plain
    assert cell_len(row.plain.rstrip()) <= 24, row.plain


def test_amounts_print_the_unit_label_not_the_raw_key() -> None:
    """`UNIT_LABELS` exists so a row reads `519.86 USD` / `30%` rather than
    `519.86 usd` / `30 percent`."""
    lines = _lines(
        [
            _report(
                UsageLimit(
                    id="openrouter:spend",
                    label="Spend (no limit set)",
                    amount=UsageAmount(used=519.855, unit="usd"),
                    window="lifetime",
                ),
                _percent("x:pct", "Session", 30.0, window="5 hour"),
                provider="openrouter",
            )
        ]
    )
    joined = "\n".join(lines)
    assert "519.86 USD" in joined, lines
    assert "30%" in joined, lines
    assert "usd" not in joined and "percent" not in joined, lines


def test_a_percent_row_keeps_a_sub_one_percent_reading_visible() -> None:
    """Kimi's monthly pool reads 0.06% used on a real account. Rounding that to
    ``0%`` says nothing has been consumed on a window that has started; the
    reading stays honest without spending cells on a whole percentage."""
    assert format_amount(UsageAmount(used=0.06, limit=100.0, unit="percent")) == "<1%"
    assert format_amount(UsageAmount(used=0.95, limit=100.0, unit="percent")) == "<1%"
    assert format_amount(UsageAmount(used=1.0, limit=100.0, unit="percent")) == "1%"
    assert format_amount(UsageAmount(used=0.0, limit=100.0, unit="percent")) == "0%"
    assert format_amount(UsageAmount(used_fraction=0.0006, unit="percent")) == "<1% used"


def _live_kimi_report() -> UsageReport:
    """The two rows the redacted live body produces: absolute 5h and monthly."""
    return _report(
        UsageLimit(
            id="kimi:0",
            label="5h limit",
            amount=UsageAmount(used=1.0, limit=100.0, remaining=99.0, unit="unknown"),
            window="5h limit",
            resets_at_ms=1_792_883_373_000,
            shared=True,
        ),
        UsageLimit(
            id="kimi:monthly-total",
            label="Monthly total",
            amount=UsageAmount(
                used=0.06,
                remaining=99.94,
                used_fraction=0.0006,
                unit="percent",
            ),
            window="monthly",
            resets_at_ms=1_795_564_800_000,
            shared=True,
        ),
        provider="kimi",
    )


def test_a_sub_one_percent_binding_window_is_not_shown_as_zero() -> None:
    """The headline asks the same question as the rows and must not answer it
    with a different number: a 0.06% monthly pool binding over a 0% 5h window
    printed ``Monthly total 0%`` above a row that said ``<1%``."""
    report = _report(
        _percent("kimi:0", "5h limit", 0.0, window="5h limit", shared=True),
        UsageLimit(
            id="kimi:monthly-total",
            label="Monthly total",
            amount=UsageAmount(
                used=0.06,
                remaining=99.94,
                used_fraction=0.0006,
                unit="percent",
            ),
            window="monthly",
            shared=True,
        ),
        provider="kimi",
    )
    header = _lines([report])[0]
    assert "Monthly total <1%" in header, header
    assert "Monthly total 0%" not in header, header


@pytest.mark.parametrize("width", range(24, 111))
def test_rows_never_compose_wider_than_the_body(width: int) -> None:
    """A 41-cell row on a 40-cell body wraps mid-countdown and pushes the footer
    off the card. Widths down to 24 keep the whole row inside the body."""
    long_label = _report(
        UsageLimit(
            id="kimi:long",
            label="An extremely long provider window label that cannot fit",
            amount=UsageAmount(
                used=42.0,
                limit=100.0,
                remaining=58.0,
                used_fraction=0.42,
                unit="percent",
            ),
            window="monthly",
            shared=True,
        ),
        provider="kimi",
    )
    for report in (_live_kimi_report(), long_label):
        lines = _lines([report], width=width)
        assert max(cell_len(line) for line in lines) <= width, (width, lines)


@pytest.mark.asyncio
async def test_a_narrow_pilot_frame_keeps_the_footer_under_the_kimi_rows() -> None:
    """The 40x24 body is 31 cells. Both live rows and the recovery keys must fit
    rather than wrapping the countdown and clipping the footer."""
    async with _panel_app(size=(40, 24)) as panel:
        panel.show_reports([_live_kimi_report()])
        rows = panel.render_lines_for_test()
        content_width = panel._content_width()
    assert max(cell_len(row) for row in rows) <= content_width, rows
    assert "r refresh" in rows[-1] and "esc close" in rows[-1], rows


def test_the_live_kimi_rows_render_beside_each_other_with_countdowns() -> None:
    """The two rows the live body produces: the absolute 5h window and the
    percent-only monthly pool. Both are legible, both count down, and a new
    plan shows no weekly row."""
    now_ms = 1_792_880_000_000
    lines = _lines([_live_kimi_report()], now=now_ms)
    joined = "\n".join(lines)
    assert "5h limit" in joined and "1 / 100" in joined, lines
    assert "Monthly total" in joined and "<1%" in joined, lines
    assert "weekly" not in joined.lower(), lines
    # The header names a countdown too; only the two ROWS must each have one.
    assert (
        sum(1 for line in lines if line.startswith(MARK_KNOWN) and "resets in" in line) == 2
    ), lines


def test_a_fraction_only_window_still_states_its_percentage() -> None:
    """A bar shows the proportion and cannot be read off precisely, so the
    number is stated too."""
    lines = _lines(
        [
            _report(
                UsageLimit(
                    id="openai:primary",
                    label="Primary",
                    amount=UsageAmount(used_fraction=0.4, unit="percent"),
                    window="5 hour",
                ),
                provider="openai",
            )
        ]
    )
    assert any("40% used" in line for line in lines), lines


def test_a_money_row_states_the_cap_it_is_drawn_against() -> None:
    """`$12.00` is meaningless without the limit; a percentage already carries
    its own denominator, so only real units get the pair."""
    assert (
        format_amount(UsageAmount(used=12.0, limit=200.0, unit="usd")) == "12.00 USD / 200.00 USD"
    )
    assert format_amount(UsageAmount(used=100.0, limit=100.0, unit="percent")) == "100%"


# -- the popup's own behaviour ---------------------------------------------
def test_the_provider_header_names_the_window_that_binds() -> None:
    """The question a usage view is opened to answer is "can I keep working".
    `omp` lists every window at equal weight and leaves it to be found."""
    report = _report(
        _percent("anthropic:5h", "5 hour", 2.0, window="5 hour", shared=True),
        _percent("anthropic:7d", "7 day", 100.0, window="7 day", shared=True),
    )
    header = _lines([report])[0]
    assert "anthropic" in header
    assert "7 day 100%" in header, header


def test_an_exhausted_tier_row_never_outranks_a_shared_window() -> None:
    """A per-model cap at 100% stops one model family; a shared window at 80% is
    what throttles every request. Calling the tier row binding would tell a user
    to stop working when they only needed to switch model."""
    report = _report(
        _percent("anthropic:7d", "7 day", 80.0, shared=True),
        _percent("anthropic:7d:fable", "7 day (Fable)", 100.0, tier="fable"),
    )
    binding = binding_limit(report)
    assert binding is not None
    assert binding.id == "anthropic:7d"


def test_a_tier_row_is_indented_under_the_windows_it_is_subordinate_to() -> None:
    """Account-wide and per-model caps rendered identically is how a 100% Fable
    cap reads as a dead account."""
    lines = _lines(
        [
            _report(
                _percent("anthropic:7d", "7 day", 50.0, shared=True),
                _percent("anthropic:7d:fable", "7 day (Fable)", 0.0, tier="fable"),
            )
        ]
    )
    # The limit ROWS, not the provider header (which also names the binding
    # window): every row starts with the status mark.
    rows = [line for line in lines if line.startswith(("●", "○"))]
    shared_row = next(line for line in rows if "Fable" not in line)
    tier_row = next(line for line in rows if "Fable" in line)
    assert tier_row.index("7 day") > shared_row.index("7 day"), (shared_row, tier_row)


def test_a_window_that_reported_nothing_is_dots_not_an_empty_bar() -> None:
    """An empty bar says "you have used none of it", which is a claim. None was
    made."""
    assert usage_bar(None, 8) == BAR_UNKNOWN * 8
    assert set(usage_bar(0.0, 8)) == {"░"}


def test_a_barely_used_window_still_fills_a_cell() -> None:
    """Rounding 1% of a 24-cell bar to zero draws an empty bar for an account
    that HAS started spending."""
    assert usage_bar(0.01, 24).startswith("█")
    # And the converse: only a genuinely full window fills the last cell, so
    # 99.6% cannot be misread as exhausted.
    assert usage_bar(0.996, 24).endswith("░")
    assert set(usage_bar(1.0, 24)) == {"█"}


def test_the_countdown_says_two_units_at_most() -> None:
    """`3d11h47m` answers "wait or switch model" no better than `3d11h`, and
    costs the width the reset column has to fit in."""
    assert format_countdown(3 * 86_400_000 + 11 * 3_600_000 + 47 * 60_000) == "3d11h"
    assert format_countdown(3 * 3_600_000 + 24 * 60_000) == "3h24m"
    assert format_countdown(45 * 60_000) == "45m"
    assert format_countdown(0) == ""
    assert format_countdown(None) == ""


def test_a_row_states_how_long_until_its_window_rolls_over() -> None:
    limit = _percent("anthropic:5h", "5 hour", 2.0, window="5 hour", shared=True)
    limit.resets_at_ms = 3 * 3_600_000
    lines = _lines([_report(limit)], now=0.0)
    assert any("resets in 3h" in line for line in lines), lines


def test_a_window_that_already_reset_shows_no_countdown() -> None:
    """A negative countdown is worse than none: it reports a deadline that has
    already passed as though it were still ahead."""
    limit = _percent("anthropic:5h", "5 hour", 2.0, shared=True)
    limit.resets_at_ms = 1_000
    lines = _lines([_report(limit)], now=2_000.0)
    assert not any("resets in" in line for line in lines), lines


def test_the_stats_line_counts_windows_rather_than_providers() -> None:
    """One provider with an exhausted weekly cap and three healthy ones is a
    different situation from four providers each at 90%, and a provider count
    cannot tell them apart."""
    stats = collect_stats(
        [
            _report(
                _percent("a:5h", "5 hour", 2.0, shared=True),
                _percent("a:7d", "7 day", 100.0, shared=True),
                _percent("a:7d:x", "7 day (X)", 92.0, tier="x"),
                UsageLimit(id="a:?", label="Unknown", amount=UsageAmount(unit="unknown")),
            )
        ]
    )
    assert stats.windows == 4
    assert stats.exhausted == 1
    assert stats.warning == 1
    assert stats.unknown == 1
    assert stats.describe() == "4 windows · 1 exhausted · 1 near limit · 1 not reported"


def test_columns_line_up_across_providers() -> None:
    """Measured over every row rather than per provider, so the whole panel
    reads as one table instead of two that happen to be stacked."""
    lines = _lines(
        [
            _report(_percent("a:5h", "5 hour", 10.0, shared=True), provider="anthropic"),
            _report(
                _percent("o:primary", "A much longer window name", 20.0, shared=True),
                provider="openai",
            ),
        ]
    )
    bars = [line.index("█") for line in lines if "█" in line]
    assert len(bars) == 2 and bars[0] == bars[1], lines


def test_a_provider_with_no_windows_says_so_rather_than_rendering_blank() -> None:
    lines = _lines([_report(provider="kimi")])
    assert any("no windows reported" in line for line in lines), lines


def test_a_narrow_panel_drops_the_bar_before_the_numbers() -> None:
    """The bar is the only element that can shrink without losing information —
    a percentage is exact and a countdown is words."""
    lines = _lines([_report(_percent("a:5h", "5 hour", 42.0, shared=True))], width=34)
    row = next(line for line in lines if "5 hour" in line and line.startswith("●"))
    assert "42%" in row, row
    assert len(row) <= 34, row


# -- scrolling and chrome (needs a mounted panel for the screen geometry) ----
class _PanelHost(App[None]):
    """The panel alone, in a host that mirrors the app's (a hugging container).

    Not the full ``OperatorApp``: the scroll budget is a function of the screen
    size and nothing else here, and booting a session to test paging would make
    these tests slow for no extra coverage.

    It does record ``UsageResetRequested`` — the panel cannot perform the spend
    itself, so the message is the observable half of every reset state test.
    """

    def __init__(self) -> None:
        super().__init__()
        self.reset_requests: list[UsageResetRequested] = []
        #: Every `r`, so a panel test can prove the key actually refetches
        #: rather than only dismissing the receipt that named it.
        self.refresh_requests: list[UsageRefreshRequested] = []
        #: Every Escape that CLOSED the card, rather than only its band (R13).
        self.dismissals: list[UsageDismissed] = []

    def compose(self) -> ComposeResult:
        with Container(id="usage-host"):
            yield UsagePanel()

    def on_usage_reset_requested(self, message: UsageResetRequested) -> None:
        message.stop()
        self.reset_requests.append(message)

    def on_usage_refresh_requested(self, message: UsageRefreshRequested) -> None:
        message.stop()
        self.refresh_requests.append(message)

    def on_usage_dismissed(self, message: UsageDismissed) -> None:
        message.stop()
        self.dismissals.append(message)


@asynccontextmanager
async def _panel_app(size: tuple[int, int] = (80, 24)):
    app = _PanelHost()
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        yield app.query_one(UsagePanel)


def _many_reports(count: int = 12):
    """More rows than any terminal in the tests can show at once."""
    return [
        _report(
            _percent(f"p{index}:5h", "5 hour", 10.0, shared=True),
            _percent(f"p{index}:7d", "7 day", 20.0, shared=True),
            provider=f"provider-{index}",
        )
        for index in range(count)
    ]


def _wide_reports(count: int = 12):
    """Reports whose composed rows FILL the rightmost columns — long labels,
    reset countdowns, and long identities, unlike ``_many_reports``' short
    blank-tailed rows.

    This is the fixture M1's regression turns on: the content-aware pad can only
    be exercised by rows that actually put a character in cols ``w-1``/``w-2``,
    which the short-label fixture never does. Anthropic/OpenAI reports carry both
    a countdown and an identity, so this is the realistic shape, not a corner.
    """
    return [
        _report(
            _percent(
                f"p{index}:5h",
                "5-hour session window",
                95.0,
                resets_at_ms=5 * 3600 * 1000,
            ),
            _percent(
                f"p{index}:7d",
                "7-day rolling window",
                60.0,
                resets_at_ms=48 * 3600 * 1000,
            ),
            provider=f"provider-with-a-long-name-{index}",
            identity=f"someone-with-a-long-email-{index}@example.com",
        )
        for index in range(count)
    ]


@pytest.mark.asyncio
async def test_a_long_report_scrolls_instead_of_being_truncated() -> None:
    """A quota view that hid the provider you were looking for would send the
    user back to the CLI, which is the whole reason the popup exists."""
    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        first = panel.render_lines_for_test()
        panel.action_scroll_page(1)
        second = panel.render_lines_for_test()
    assert panel.view_offset > 0
    assert first != second


@pytest.mark.asyncio
async def test_scrolling_clamps_at_both_ends_rather_than_wrapping() -> None:
    """A Down that silently returns to the top of a long report looks like the
    panel reset itself — the same rule the model picker's paging follows."""
    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        panel.action_scroll_rows(-5)
        assert panel.view_offset == 0
        panel.action_scroll_end()
        bottom = panel.view_offset
        assert bottom > 0
        panel.action_scroll_rows(5)
        assert panel.view_offset == bottom
        panel.action_scroll_home()
        assert panel.view_offset == 0


@pytest.mark.asyncio
async def test_show_reports_keeps_the_reader_where_they_were() -> None:
    """A refresh replaces numbers the user is already reading; snapping their
    place is jostling, not a new open. `_repaint` still clamps if the new body
    is shorter than the offset they held."""
    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        panel.action_scroll_page(1)
        offset = panel.view_offset
        assert offset > 0
        panel.show_reports(_many_reports())
        assert panel.view_offset == offset
        panel.show_reports([_report(_percent("a:5h", "5 hour", 5.0, shared=True))])
        assert panel.view_offset == 0


@pytest.mark.asyncio
async def test_the_title_and_hints_stay_pinned_while_the_body_scrolls() -> None:
    """A user scrolling a long report must never lose the way out."""
    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        top = panel.render_lines_for_test()
        panel.action_scroll_page(1)
        bottom = panel.render_lines_for_test()
    assert top[0].startswith("Usage")
    assert bottom[0].startswith("Usage")
    assert "esc close" in top[-1] and "esc close" in bottom[-1]


@pytest.mark.asyncio
async def test_the_scroll_position_is_reported_only_when_there_is_overflow() -> None:
    """A "1 of 1" on a report that fits is noise; its absence is the signal that
    nothing is hidden."""
    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        scrolled = "\n".join(panel.render_lines_for_test())
        panel.show_reports([_report(_percent("a:5h", "5 hour", 5.0, shared=True))])
        short = "\n".join(panel.render_lines_for_test())
    assert " of " in scrolled
    assert " of " not in short
    # The scroll hint follows the same rule: a key that does nothing teaches the
    # user to distrust the others.
    assert "↑↓ scroll" in scrolled
    assert "↑↓ scroll" not in short


@pytest.mark.asyncio
async def test_a_skipped_hint_never_leaves_a_leading_separator() -> None:
    """The hint row's separators ride the PREVIOUS segment, so when the
    scroll hint is skipped (nothing to scroll) on a row with no stat prefix,
    the first visible hint does not start with a dangling ``·``."""
    async with _panel_app() as panel:
        panel.show_reports([])  # empty: no stat prefix, so row.plain is empty
        hint_line = panel.render_lines_for_test()[-1]
    assert not hint_line.lstrip().startswith("·"), hint_line
    assert hint_line == "r refresh · esc close"
    # And the separator still joins hints when scroll IS offered. The stats
    # tally joins the first hint with the SAME " · " glyph as the hints join
    # each other (a consistent join, never a leading one) — pinned here so a
    # regression that reintroduces a leading "·" or drops the join is caught.
    async with _panel_app() as panel:
        panel.show_reports(_many_reports())  # scrollable → ↑↓ offered
        scrolled = panel.render_lines_for_test()[-1]
    assert " ↑↓ scroll · r refresh · esc close" in scrolled
    assert not scrolled.lstrip().startswith("·"), scrolled
    # Populated-but-fits (no scroll) also joins stats to the first hint.
    async with _panel_app() as panel:
        panel.show_reports([_report(_percent("a:5h", "5 hour", 5.0, shared=True))])
        fits = panel.render_lines_for_test()[-1]
    assert " · r refresh · esc close" in fits
    assert not fits.lstrip().startswith("·"), fits


@pytest.mark.asyncio
async def test_an_empty_result_names_both_reasons_it_could_be_empty() -> None:
    """ "No endpoint" and "an endpoint you cannot reach" look identical in an
    empty panel, and only the second is something the user can act on.

    The exact wording is pinned and not just its two keywords, because several
    documents quote this string as the symptom an expired QwenCloud console
    ticket produces. Rewording it here would silently invalidate all of them,
    and the string they replaced it with once already — ``no windows reported``,
    which needs a report object this provider can never produce. The quoting
    sites are deliberately NOT enumerated here: a list of them went stale the
    same round it was written, when a sixth site was added elsewhere. Find them
    with ``git grep -n "no quota endpoint"`` instead, which also catches the
    sites that wrap the string across two lines. Both subjects are pinned
    because the scoped one is what ``/usage <provider>`` renders and it differs.

    The exact-match arms run wide: at 80 columns ``truncate_cells`` clips the
    message to ``…or no credential for…``, so a narrow panel would fail the
    assertion for a reason that is not a wording change. The keyword arms stay
    at the default width, where the truncation still leaves both keywords.
    """
    async with _panel_app() as panel:
        panel.show_reports([])
        text = "\n".join(panel.render_lines_for_test())
    assert "no quota endpoint" in text
    assert "no credential" in text

    unscoped = "no provider reports no usage — no quota endpoint, or no credential for one"
    scoped = "alibaba-token-plan reports no usage — no quota endpoint, or no credential for one"
    async with _panel_app(size=(110, 24)) as panel:
        panel.show_reports([])
        assert unscoped in "\n".join(panel.render_lines_for_test())
        # The scoped form, which is the one a user actually sees from
        # `/usage alibaba-token-plan`: `start_fetch(target)` sets the subject
        # that replaces "no provider", and `show_reports` keeps it.
        panel.start_fetch("alibaba-token-plan")
        panel.show_reports([])
        assert scoped in "\n".join(panel.render_lines_for_test())


@pytest.mark.asyncio
async def test_the_panel_says_it_is_fetching_before_the_first_result() -> None:
    """The fetch crosses the network once per logged-in provider; a command with
    no visible effect for two seconds reads as one that did not run."""
    async with _panel_app() as panel:
        panel.start_fetch("")
        assert "fetching…" in "\n".join(panel.render_lines_for_test())


@pytest.mark.asyncio
async def test_the_card_reserves_its_padding_rows_so_nothing_is_clipped() -> None:
    """The widget pins its own height, and Textual sizes border-box: pinning
    the ROW COUNT alone would hand the gutter the last two rows and cut the
    hint row off the bottom of the card. The pinned height is therefore the
    rows PLUS the padding.

    The resulting CONTENT box is asserted against the real stylesheet in
    ``test_app_pilot`` — this host deliberately loads no CSS, so the padding
    it must survive only exists there.
    """
    async with _panel_app() as panel:
        panel.show_reports([_report(_percent("a:5h", "5 hour", 5.0, shared=True))])
        rows = panel.render_lines_for_test()
        assert panel.styles.height is not None
        assert panel.styles.height.value == len(rows) + PANEL_PADDING_ROWS


@pytest.mark.asyncio
async def test_a_report_block_separates_its_heading_from_its_meters() -> None:
    """Heading → (note) → blank → meters. Without the blank, the identity
    line, the account note and the first meter render as three equal rows and
    the block reads as an undifferentiated wall."""
    lines = _lines(
        [
            _report(
                _percent("a:5h", "5 hour", 5.0, shared=True),
                notes="extra usage disabled",
            )
        ]
    )
    assert lines[0].startswith("anthropic")
    assert lines[1].strip() == "extra usage disabled"
    assert lines[2] == ""  # the breathing row
    assert "5 hour" in lines[3]


def test_an_unavailable_account_keeps_its_identity_and_last_known_numbers() -> None:
    """A maxed-out probe must not drop the block — the login is still real."""
    report = _report(
        _percent("a:5h", "5 hour", 72.0, shared=True),
        identity="damian@gominerva.com",
    )
    report.usage_unavailable = True
    report.consecutive_failures = 5
    report.fetched_at = 0
    lines = _lines([report], now=60_000)
    assert any("damian@gominerva.com" in line for line in lines)
    assert any("usage unavailable" in line for line in lines)
    assert any("72%" in line for line in lines)


def test_unavailable_with_last_known_meters_keeps_binding_on_the_heading() -> None:
    """Heading stays identity + binding; the new fact lives only on the note.

    Putting ``usage unavailable`` on both rows duplicates the status and
    clips the binding window on the designed 72-col card. Gominerva's
    last-known hierarchy is the model: heading is the window, note is
    the honesty. With no meters the heading may still say unavailable.
    """
    now = 40 * 60_000
    with_meters = _report(
        _percent("c:7d", "7 day", 33.0, shared=True, resets_at_ms=now + 60 * 3600 * 1000),
        identity="damian@pergamonhq.com",
    )
    with_meters.usage_unavailable = True
    with_meters.consecutive_failures = 5
    with_meters.fetched_at = 1  # any past stamp; age is now - fetched_at
    heading, note, *_rest = _lines([with_meters], width=72, now=now)
    assert "damian@pergamonhq.com" in heading
    assert "7 day 33%" in heading
    assert "usage unavailable" not in heading
    assert "…" not in heading
    assert "usage unavailable" in note
    assert "last known" in note

    no_meters = _report(identity="new@example.com")
    no_meters.usage_unavailable = True
    no_meters.consecutive_failures = 5
    no_heading = _lines([no_meters])[0]
    assert "usage unavailable" in no_heading


def test_a_dead_grant_names_the_remedy_instead_of_an_age() -> None:
    """The reported defect's frame: `kimi cred:8 · usage unavailable — last
    known 2d ago`, which implies the numbers return on their own when the only
    fix is signing in again. A dead grant is the one failure state with an
    action attached, so the note states the action.
    """
    report = _report(
        _percent("k:5h", "5h limit", 100.0, shared=True),
        provider="kimi",
        identity="cred:8",
    )
    report.credential_invalid = True
    report.fetched_at = 1
    lines = _lines([report], now=2 * 86_400_000)
    joined = "\n".join(lines)

    assert "sign-in expired — /login kimi" in joined, joined
    # The wait-it-out copy must be gone: it is the misleading half.
    assert "usage unavailable" not in joined, joined
    assert "last known" not in joined, joined
    # The login is still real, so its last numbers stay on the card.
    assert "cred:8" in joined
    assert any("100%" in line for line in lines)


def test_the_dead_grant_note_is_generic_across_providers() -> None:
    """Nothing about this is kimi-specific — every OAuth provider can hit it."""
    for provider in ("anthropic", "openai", "xai", "zai"):
        report = _report(provider=provider, identity="me@example.com")
        report.credential_invalid = True
        joined = "\n".join(_lines([report]))
        assert f"/login {provider}" in joined, joined


def test_a_dead_grant_keeps_the_command_runnable_on_a_narrow_card() -> None:
    """The provider name is the actionable half, so it is what survives.

    `sign-in expired — /login anthropic` gains nothing from the generic
    shortener (both halves are already minimal), and right-truncation would
    print `/login anthro…` — a command that fails if typed as shown.
    """
    report = _report(provider="anthropic", identity="me@example.com")
    report.credential_invalid = True

    narrow = next(line for line in _lines([report], width=24) if "login" in line)
    wide = next(line for line in _lines([report], width=76) if "login" in line)

    assert "…" not in narrow, narrow
    assert "/login anthropic" in narrow, narrow
    assert wide.strip() == "sign-in expired — /login anthropic", wide


@pytest.mark.parametrize("provider", sorted(USAGE_PROVIDERS))
@pytest.mark.parametrize("width", [32, 40, 48, 72])
def test_the_provider_id_is_never_what_the_ellipsis_eats(provider: str, width: int) -> None:
    """Design D1, over EVERY usage provider at the narrow widths.

    The previous test used `anthropic`, whose 16-cell tail fits comfortably at
    every width, so it passed without ever reaching the last-resort rung. The
    longest real id, `alibaba-token-plan-oauth`, needs 31 cells for
    `/login <id>` against a 25-cell budget at the 32-col `PANEL_MIN_WIDTH`
    floor. A truncated command is worse than none: it still looks like an
    instruction and then fails. So either the command survives WHOLE, or the
    note falls back to the state alone (D6, below) — never to a clipped id.
    """
    report = _report(
        _percent("a:5h", "5 hour", 50.0, shared=True), provider=provider, identity="acct"
    )
    report.credential_invalid = True
    report.fetched_at = 1

    # The NOTE row is asserted directly rather than picked out of the rendered
    # block: the heading also carries the provider id and is allowed to
    # truncate, being a label rather than a command.
    # `width - 2` is the note's real budget: `build_usage_body` indents it by
    # two cells before fitting it (see the call at the `account_note` branch).
    budget = width - 2
    note = _fit_status_note(_account_status_note(report, 2 * 86_400_000), budget)
    assert "…" not in note, note
    assert cell_len(note) <= budget, note
    # Either the whole command — typeable as printed — or the bare state.
    assert note == "sign-in expired" or f"/login {provider}" in note, note


def test_the_last_rung_keeps_the_state_not_the_id() -> None:
    """Design D6 on #618: what survives at the floor is what no other row says.

    The bare-id rung rendered a verbatim copy of the heading directly above
    it, in the attention colour, on the row the user reads for the remedy —
    and said nothing: no state, no verb. The id IS recoverable from the
    heading; the state is not, so the state is what the last rung keeps.
    Reach: one provider (`alibaba-token-plan-oauth`) at 32–41 cols; every
    shorter id still gets `/login <id>` at the floor.
    """
    report = _report(
        _percent("a:5h", "5 hour", 50.0, shared=True),
        provider="alibaba-token-plan-oauth",
        identity="acct",
    )
    report.credential_invalid = True
    report.fetched_at = 1
    note = _account_status_note(report, 2 * 86_400_000)

    assert _fit_status_note(note, 25) == "sign-in expired"
    # The state fits the `PANEL_MIN_WIDTH` floor's real note budget (the card
    # loses `PANEL_WIDTH_MARGIN` to the screen and the note is indented two)
    # with room to spare, so no width a user can reach produces an ellipsis.
    assert cell_len("sign-in expired") <= PANEL_MIN_WIDTH - PANEL_WIDTH_MARGIN - 2
    assert "alibaba-token-plan-oauth" not in _fit_status_note(note, 30)
    # One cell wider than the command needs (`/login alibaba-token-plan-oauth`
    # is 31 cells) and the command is back — the rung is only ever reached
    # where the command genuinely cannot fit.
    assert _fit_status_note(note, 31) == "/login alibaba-token-plan-oauth"

    # And on the rendered card at the floor, the note row is no longer a
    # duplicate of the heading above it.
    rows = _lines([report], width=32, now=2 * 86_400_000)
    heading = rows[0].strip()
    note_row = next(row for row in rows[1:] if row.strip()).strip()
    assert heading.startswith("alibaba-token-plan-oauth"), heading
    assert note_row == "sign-in expired", note_row


def test_a_dead_grant_states_the_vintage_of_the_meters_below_it() -> None:
    """Design D2: the block keeps rendering last-known meters, and the title
    says `just now`, so without an age a two-day-old 100% reads as current —
    the unmarked stale meter this note exists to prevent."""
    report = _report(
        _percent("k:5h", "5h limit", 100.0, shared=True), provider="kimi", identity="cred:8"
    )
    report.credential_invalid = True
    report.fetched_at = 1

    note = next(line for line in _lines([report], width=76, now=3 * 86_400_000) if "login" in line)
    assert note.strip() == "sign-in expired — /login kimi · numbers 2d ago", note

    # With no meters there is no vintage to state, so the age is omitted.
    bare = _report(provider="kimi", identity="cred:8")
    bare.credential_invalid = True
    bare_note = next(line for line in _lines([bare], width=76) if "login" in line)
    assert bare_note.strip() == "sign-in expired — /login kimi", bare_note


def test_the_age_is_shed_before_the_command_on_a_narrow_card() -> None:
    """D1 and D2 together: the age qualifies meters that are still on screen,
    while the command is the only actionable thing on the row."""
    report = _report(
        _percent("k:5h", "5h limit", 100.0, shared=True), provider="kimi", identity="cred:8"
    )
    report.credential_invalid = True
    report.fetched_at = 1
    now = 3 * 86_400_000

    wide = next(line for line in _lines([report], width=76, now=now) if "login" in line)
    narrow = next(line for line in _lines([report], width=40, now=now) if "login" in line)

    assert "numbers 2d ago" in wide
    assert "numbers" not in narrow, narrow
    assert "/login kimi" in narrow, narrow


def test_a_dead_grant_does_not_repeat_itself_on_the_heading() -> None:
    """With no meters the heading may say a probe failed — but not here, where
    the note already states the condition AND the remedy in the same cells."""
    report = _report(provider="kimi", identity="cred:8")
    report.credential_invalid = True
    report.usage_unavailable = True
    heading, note, *_rest = _lines([report], width=72)

    assert "usage unavailable" not in heading, heading
    assert "/login kimi" in note, note


def test_a_stale_account_keeps_its_numbers_and_says_last_known() -> None:
    """A row the title does not speak for keeps its numbers and states its age.

    Adjusted for the display-honesty invariant: a failure streak alone no
    longer triggers the note — only a row materially behind the title's stamp
    (``behind_header``) or an unavailable one does. This row is placed behind a
    ``just now`` header by more than the TTL*1.25 threshold so the note fires
    for the right reason: the title genuinely does not describe it.
    """
    now = 10 * 60_000
    report = _report(
        _percent("a:7d", "7 day", 40.0, shared=True),
        identity="damian@radienthq.com",
    )
    report.consecutive_failures = 2
    # A non-zero stamp: ``behind_header`` requires ``fetched_at`` to be truthy,
    # and the age is rendered from it. The row sits 10 min behind a ``just now``
    # header, past the TTL*1.25 (~6.25 min) threshold.
    report.fetched_at = 1
    lines = _lines([report], now=now, header_ms=now)
    assert any("damian@radienthq.com" in line for line in lines)
    assert any("last known" in line for line in lines)
    assert any("40%" in line for line in lines)


def test_an_exhausted_200_is_not_labelled_unavailable() -> None:
    """100% weekly from a live 200 is quota, not a fetch failure."""
    report = _report(
        _percent("a:7d", "7 day", 100.0, shared=True),
        identity="damianvtran@gmail.com",
    )
    lines = _lines([report])
    joined = "\n".join(lines)
    assert "damianvtran@gmail.com" in joined
    assert "100%" in joined
    assert "usage unavailable" not in joined
    assert "last known" not in joined


@pytest.mark.asyncio
async def test_the_footer_is_separated_from_the_last_meter() -> None:
    """The tally/keys footer is chrome. Flush against the last meter it reads
    as one more row of the report."""
    async with _panel_app() as panel:
        panel.show_reports([_report(_percent("a:5h", "5 hour", 5.0, shared=True))])
        rows = panel.render_lines_for_test()
    assert rows[-1].startswith("1 window")  # the footer
    assert rows[-2] == ""  # the quiet row above it


#: The position marker, matched as a whole row. It is the first row of the
#: card's bottom meta, so the tests below find the end of the report by finding
#: it (and fall back to the key hints when there is nothing to scroll).
_MARKER = re.compile(r"^showing \d+ of \d+$")


def _report_rows(rows: list[str]) -> list[str]:
    """The report's own rows: the rule to the last row that says something.

    The quiet ground above the meta is not part of the report — it is the
    card's bottom margin, and how much of it there is depends on where the
    block boundary fell.
    """
    meta = next((index for index, row in enumerate(rows) if _MARKER.match(row)), len(rows) - 1)
    report = rows[2:meta]
    while report and not report[-1]:
        report.pop()
    return report


@pytest.mark.asyncio
async def test_the_card_ends_on_quiet_ground_then_its_meta_in_both_states() -> None:
    """One grammar for the bottom of the card, scrolled or not.

    The position and the key hints are the same KIND of row — statements about
    the list rather than entries in it — so they travel together at the bottom
    with the quiet ground above the pair, and the scrolled card differs from the
    one that fits by exactly one meta row. Pinned because the two other
    arrangements are both reachable by one plausible edit and both read wrong:
    the counter under the spacer glues it to the keys with the gap in the middle
    of the chrome, and a card whose slack lands between the counter and the keys
    punches a hole through the meta that reads as a failure to render.
    """
    async with _panel_app() as panel:
        panel.show_reports([_report(_percent("a:5h", "5 hour", 5.0, shared=True))])
        fits = panel.render_lines_for_test()
        panel.show_reports(_many_reports())
        scrolled = panel.render_lines_for_test()

    assert fits[-2] == "", fits
    assert _MARKER.match(scrolled[-2]), scrolled
    assert scrolled[-3] == "", scrolled
    assert _report_rows(scrolled)[-1].strip(), scrolled


@pytest.mark.asyncio
async def test_no_window_ends_on_a_provider_heading_with_no_meters_under_it() -> None:
    """A block boundary is where the window stops, at every scroll position.

    A budget that cut wherever it ran out left ``provider-2  ·  7 day 20%`` as the
    last row of the report with nothing under it — a provider announced and then
    no numbers, which is the one thing the card exists to state. Verified at 80x24
    because that is the size where the budget (12 rows) lands mid-block.

    The card's HEIGHT is pinned across the sweep in the same pass: the rows the
    boundary gives back become quiet ground above the meta rather than a shorter
    card, because a card that changed height per keystroke would walk up and down
    the screen while being read (it is centred on its own height).
    """
    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        panel.action_scroll_home()
        heights: set[int] = set()
        offsets = 0
        while True:
            rows = panel.render_lines_for_test()
            report = _report_rows(rows)
            heights.add(len(rows))
            offsets += 1
            assert report, (panel.view_offset, rows)
            assert not report[-1].startswith("provider-"), (panel.view_offset, rows)
            before = panel.view_offset
            panel.action_scroll_rows(1)
            if panel.view_offset == before:
                break

    assert offsets > 10, "premise: this size scrolls far enough to cut mid-block"
    assert heights == {max(heights)}, f"the card changed height while scrolling: {heights}"


class _Wheel:
    """The only thing the scroll handlers use from a Textual event."""

    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


@pytest.mark.asyncio
async def test_the_mouse_wheel_scrolls_the_report_and_clamps() -> None:
    """The card is read, not picked from, so the wheel moves the WINDOW. It
    clamps at both ends for the same reason the keys do: a quota list has a
    top and a bottom that mean something."""
    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        assert panel.view_offset == 0
        panel.on_mouse_scroll_down(_Wheel())
        assert panel.view_offset == 1
        for _ in range(500):
            panel.on_mouse_scroll_down(_Wheel())
        bottom = panel.view_offset
        assert bottom > 1
        panel.on_mouse_scroll_down(_Wheel())
        assert panel.view_offset == bottom  # clamped, never wrapped
        for _ in range(500):
            panel.on_mouse_scroll_up(_Wheel())
        assert panel.view_offset == 0


@pytest.mark.asyncio
async def test_the_wheel_is_stopped_so_the_transcript_behind_stays_put() -> None:
    """The card floats over the conversation; an un-stopped wheel would move
    both surfaces for one gesture."""
    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        down, up = _Wheel(), _Wheel()
        panel.on_mouse_scroll_down(down)
        panel.on_mouse_scroll_up(up)
    assert down.stopped and up.stopped


# -- the draggable scrollbar -------------------------------------------------
# The test host loads no CSS, so the panel's gutter is zero (padding lives only
# in the real stylesheet) and content coordinates equal widget coordinates —
# `get_content_offset_capture` subtracts a zero gutter. The bar therefore lands
# at content column ``_body_content_width()`` and content rows counted from the
# title at row 0, which is exactly what the widget's own hit-test derives.
def _mouse(cls, x: int, y: int):
    """A synthesized Textual mouse event at widget coordinates ``(x, y)``."""
    return cls(
        widget=None,
        x=x,
        y=y,
        delta_x=0,
        delta_y=0,
        button=1,
        shift=False,
        meta=False,
        ctrl=False,
    )


def _bar_column(panel: UsagePanel) -> int:
    """The reserved gutter column the scrollbar paints into."""
    return panel._body_content_width()


def _bar_glyphs(panel: UsagePanel) -> str:
    """The rightmost cell of every composed row — the scrollbar column's glyphs.

    Read off the composed strings rather than the paint so the assertion is
    about what a reader sees in that column, track and thumb together.
    """
    from local_operator.tui.widgets.usage_panel import SCROLLBAR_THUMB, SCROLLBAR_TRACK

    column = _bar_column(panel)
    glyphs = ""
    for row in panel.render_lines_for_test():
        if len(row) > column and row[column] in (SCROLLBAR_TRACK, SCROLLBAR_THUMB):
            glyphs += row[column]
    return glyphs


@pytest.mark.asyncio
async def test_the_scrollbar_is_absent_until_the_body_actually_scrolls() -> None:
    """A bar on a report that fits is the same lie a "1 of 1" position is: it
    offers a drag that does nothing. The gutter is still reserved (numbers must
    not reflow — see the reflow test), but no track or thumb is drawn."""
    from local_operator.tui.widgets.usage_panel import SCROLLBAR_THUMB, SCROLLBAR_TRACK

    async with _panel_app() as panel:
        panel.show_reports([_report(_percent("a:5h", "5 hour", 5.0, shared=True))])
        assert _bar_glyphs(panel) == ""  # not scrollable → no bar
        panel.show_reports(_many_reports())
        glyphs = _bar_glyphs(panel)
    assert SCROLLBAR_THUMB in glyphs  # a proportional thumb
    assert SCROLLBAR_TRACK in glyphs  # over a longer track


@pytest.mark.asyncio
async def test_dragging_the_thumb_moves_the_offset_with_the_pointer() -> None:
    """A grab on the thumb then a drag down the track increases the offset
    monotonically and reaches the very bottom at the track's foot — the whole
    point of a draggable bar. Release ends the drag without moving the offset."""
    from textual import events

    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        budget = panel._body_budget()
        total = len(panel._body().lines)
        first_row, count = panel._body_region(budget)
        thumb_top, _ = panel._scrollbar_thumb(total, budget)
        column = _bar_column(panel)

        panel.on_mouse_down(_mouse(events.MouseDown, column, first_row + thumb_top))
        assert panel._dragging

        offsets = []
        for y in range(first_row, first_row + count):
            panel.on_mouse_move(_mouse(events.MouseMove, column, y))
            offsets.append(panel.view_offset)

        panel.on_mouse_up(_mouse(events.MouseUp, column, first_row + count - 1))

    assert offsets == sorted(offsets)  # monotonic non-decreasing with pointer y
    assert offsets[0] == 0 and offsets[-1] == panel._max_offset()  # top → bottom
    assert not panel._dragging  # released


@pytest.mark.asyncio
async def test_clicking_the_track_below_the_thumb_scrolls_down() -> None:
    """A click on the bare track past the thumb jumps toward that position, the
    page-style affordance every scrollbar offers alongside the drag."""
    from textual import events

    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        assert panel.view_offset == 0
        budget = panel._body_budget()
        total = len(panel._body().lines)
        first_row, count = panel._body_region(budget)
        thumb_top, thumb_len = panel._scrollbar_thumb(total, budget)
        column = _bar_column(panel)
        # A row on the track below the thumb, still inside the viewport.
        target = min(count - 1, thumb_top + thumb_len + 2)
        panel.on_mouse_down(_mouse(events.MouseDown, column, first_row + target))
        moved = panel.view_offset
        panel.on_mouse_up(_mouse(events.MouseUp, column, first_row + target))
    assert moved > 0


@pytest.mark.asyncio
async def test_the_scrollbar_gutter_never_reflows_the_number_columns() -> None:
    """Requirement 1: the report's right-aligned numbers land at the same
    column whether the bar is present (scrolled) or absent (fits), because the
    gutter is reserved in both states rather than stolen from the numbers when
    the bar appears."""

    def meter(rows: list[str]) -> str:
        # The meter row (leading ●), not the header, whose binding summary also
        # prints a percent — the meter is the row with the right-aligned column.
        return next(row for row in rows if row.startswith("●") and "10%" in row)

    async with _panel_app() as panel:
        panel.show_reports(_many_reports())
        scrolled = meter(panel.render_lines_for_test())
        panel.show_reports([_report(_percent("a:5h", "5 hour", 10.0, shared=True))])
        fits = meter(panel.render_lines_for_test())
    assert scrolled.index("10%") == fits.index("10%"), (scrolled, fits)


# -- the grab must not leave a selection armed (needs the REAL app) ----------
# The lightweight ``_PanelHost`` above is deliberately NOT used here: the bug is
# in the interaction between the panel's grab and ``Screen._forward_event``,
# which arms a text selection on the MouseDown before the panel's handler runs
# because the panel is a selectable ``Static``. That machinery only exists on a
# real ``Screen``, so these tests drive the full ``OperatorApp`` (as
# ``test_app_pilot`` does) and push events through ``screen._forward_event`` —
# the same path a real mouse press takes — rather than calling the panel's
# handler directly, which would skip the selection-arming under test.
def _bar_screen_x(panel: UsagePanel) -> int:
    """The absolute screen column the scrollbar paints into.

    Composed from the panel's region plus its live gutter plus the body content
    width, never hardcoded: the card is positioned by an offset inside a hugging
    host inside the screen inset, and its padding differs between the real
    stylesheet and the test host.
    """
    return panel.region.x + panel.styles.gutter.left + panel._body_content_width()


def _body_screen_y0(panel: UsagePanel) -> int:
    """Absolute screen row of composed body row 0 (the title cell)."""
    return panel.region.y + panel.styles.gutter.top


def _screen_mouse(cls, x: int, y: int):
    """A Textual mouse event carrying SCREEN coordinates, for ``_forward_event``.

    ``x``/``y`` and ``screen_x``/``screen_y`` are equal here because the event is
    fed to the screen, which translates to widget-relative coordinates itself.
    """
    return cls(
        widget=None,
        x=x,
        y=y,
        delta_x=0,
        delta_y=0,
        button=1,
        shift=False,
        meta=False,
        ctrl=False,
        screen_x=x,
        screen_y=y,
    )


async def _grab_via_screen(panel: UsagePanel, app: OperatorApp, pilot, dx: int):
    """Press ``dx`` cells from the bar's screen x (on the thumb row) via the
    screen, drag to the track's foot, and return the observed grab/selection
    state plus whether the offset advanced.

    Each event is followed by ``pilot.pause()`` because ``_forward_event`` POSTS
    the mouse event to the panel's message pump — ``on_mouse_down`` runs on the
    next pump cycle, not synchronously — so a check before the pause would read
    the pre-handler state and spuriously fail.
    """
    from textual import events

    panel.set_view_offset(0)
    app.screen.clear_selection()
    panel._dragging = False

    budget = panel._body_budget()
    total = len(panel._body().lines)
    first_row, count = panel._body_region(budget)
    thumb_top, _ = panel._scrollbar_thumb(total, budget)
    sx = _bar_screen_x(panel) + dx
    sy = _body_screen_y0(panel) + first_row + thumb_top

    app.screen._forward_event(_screen_mouse(events.MouseDown, sx, sy))
    await pilot.pause()
    dragging = panel._dragging
    captured = app.mouse_captured
    off0 = panel.view_offset

    # Drag to the track's foot; the base move handler would extend a leaked
    # selection here, which is exactly what must NOT happen.
    app.screen._forward_event(
        _screen_mouse(events.MouseMove, sx, _body_screen_y0(panel) + first_row + count - 1)
    )
    await pilot.pause()
    off1 = panel.view_offset
    selecting = app.screen._selecting
    selections = dict(app.screen.selections)

    app.screen._forward_event(_screen_mouse(events.MouseUp, sx, sy))
    await pilot.pause()
    return dragging, captured, off0, off1, selecting, selections


@pytest.mark.asyncio
@pytest.mark.parametrize("dx", [0, -1, -2])
async def test_a_scrollbar_grab_never_leaks_a_selection(dx: int) -> None:
    """The reported bug: pressing on (dx=0) or just left of (dx=-1,-2) the bar
    must grab the thumb and scroll, WITHOUT the base screen arming a text
    selection that its move handler then extends into the messy highlight.

    Driven through the real screen so the selection-arming that caused the bug
    actually runs; the near-miss cases (dx<0) also exercise the forgiving pad.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_many_reports())
        await pilot.pause()

        dragging, captured, off0, off1, selecting, selections = await _grab_via_screen(
            panel, app, pilot, dx
        )

    assert dragging, dx  # the panel took the grab
    assert captured is panel, (dx, captured)  # and captured the mouse
    assert not selecting, (dx, selecting)  # no selection in flight
    assert selections == {}, (dx, selections)  # nothing selected
    assert off1 > off0, (dx, off0, off1)  # the drag actually scrolled


def _pad_rows(panel: UsagePanel) -> tuple[int | None, int | None, str]:
    """``(a body row whose pad cells hold CONTENT, a row whose pad is BLANK, the
    content row's tail)`` for the current window, or ``None`` where absent.

    Reads the same composed window rows the painter overlays the bar onto, so a
    test can aim a press at a row that provably fills cols ``w-1``/``w-2`` rather
    than trusting a fixture to do so — the exact gap M1/m1 flag.
    """
    from local_operator.tui.widgets.usage_panel import SCROLLBAR_GRAB_PAD

    budget = panel._body_budget()
    window, _ = panel._window_rows(panel._body(), budget)
    bar = panel._body_content_width()
    content = blank = None
    tail = ""
    for row, line in enumerate(window):
        cells = line.plain[bar - SCROLLBAR_GRAB_PAD : bar]
        if cells.strip():
            if content is None:
                content, tail = row, cells
        elif blank is None:
            blank = row
    return content, blank, tail


@pytest.mark.asyncio
async def test_the_pad_is_content_aware_over_the_unsafe_geometry() -> None:
    """M1: this panel composes rows flush to the bar with NO empty gutter, so the
    pad columns can hold real data. A near-miss must grab only over a BLANK tail;
    over a row that fills those columns it must fall through and select, so the
    forgiveness never steals a visible character.

    Uses ``_wide_reports`` (long labels + reset countdowns + identities) so the
    unsafe geometry actually exists, and ASSERTS a row with content in the pad
    band is present — the fixture cannot silently regress to blank tails.
    """
    from textual import events

    from local_operator.tui.widgets.usage_panel import SCROLLBAR_GRAB_PAD

    # A narrow terminal packs the meters flush to the bar (M1 reproduced at 40-44
    # cols); the wide fixture keeps content there at any width.
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(44, 20)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_wide_reports())
        await pilot.pause()

        content_row, blank_row, tail = _pad_rows(panel)
        # The fixture MUST exercise the unsafe geometry or the test is vacuous.
        assert content_row is not None, "fixture has no content in the pad band"
        assert tail.strip(), tail

        first_row, _ = panel._body_region(panel._body_budget())
        bar_x = _bar_screen_x(panel)
        y0 = _body_screen_y0(panel)

        async def press(sx: int, sy: int) -> tuple[bool, bool]:
            panel.set_view_offset(0)
            app.screen.clear_selection()
            panel._dragging = False
            app.screen._forward_event(_screen_mouse(events.MouseDown, sx, sy))
            await pilot.pause()
            grabbed = panel._dragging
            armed = app.screen._select_state is not None
            app.screen._forward_event(_screen_mouse(events.MouseUp, sx, sy))
            await pilot.pause()
            return grabbed, armed

        # Near-miss (both pad cells) over a CONTENT row: no grab, selection arms —
        # the visible character is NOT stolen.
        for dx in (-1, -SCROLLBAR_GRAB_PAD):
            grabbed, armed = await press(bar_x + dx, y0 + first_row + content_row)
            assert not grabbed, (dx, "grabbed over content")
            assert armed, (dx, "content press did not arm a selection")

        # The EXACT bar column always grabs, even on a content row.
        grabbed, armed = await press(bar_x, y0 + first_row + content_row)
        assert grabbed and not armed

        # Near-miss over a BLANK tail: forgiveness still works — grab, no select.
        if blank_row is not None:
            for dx in (-1, -SCROLLBAR_GRAB_PAD):
                grabbed, armed = await press(bar_x + dx, y0 + first_row + blank_row)
                assert grabbed, (dx, "blank-tail near-miss did not grab")
                assert not armed, (dx, "blank-tail grab armed a selection")


@pytest.mark.asyncio
async def test_a_content_click_left_of_the_pad_still_selects() -> None:
    """The pad is a narrow band: a press ``SCROLLBAR_GRAB_PAD + 1`` cells left of
    the bar is ordinary content and must still arm a selection, so widening the
    grab target cannot swallow a real text drag.

    Driven with ``_wide_reports`` so cols at and left of the boundary actually
    hold content (m1: the short-label fixture left them blank, making the
    boundary assertion vacuous). Asserts the pressed cell is non-blank first.
    """
    from textual import events

    from local_operator.tui.widgets.usage_panel import SCROLLBAR_GRAB_PAD

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(44, 20)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_wide_reports())
        await pilot.pause()

        content_row, _, _ = _pad_rows(panel)
        assert content_row is not None, "fixture has no content in the pad band"

        panel.set_view_offset(0)
        app.screen.clear_selection()
        first_row, _ = panel._body_region(panel._body_budget())
        window, _ = panel._window_rows(panel._body(), panel._body_budget())
        bar = panel._body_content_width()
        col = bar - (SCROLLBAR_GRAB_PAD + 1)
        # The boundary is only meaningful if the pressed cell holds a character.
        assert window[content_row].plain[col : col + 1].strip(), "boundary cell is blank"
        sx = _bar_screen_x(panel) - (SCROLLBAR_GRAB_PAD + 1)
        sy = _body_screen_y0(panel) + first_row + content_row
        app.screen._forward_event(_screen_mouse(events.MouseDown, sx, sy))
        await pilot.pause()
        grabbed = panel._dragging
        armed = app.screen._select_state is not None
        app.screen._forward_event(_screen_mouse(events.MouseUp, sx, sy))
        await pilot.pause()

    assert not grabbed  # the panel did NOT treat content as a grab
    assert armed  # the base screen armed a selection, as for any content press


@pytest.mark.asyncio
async def test_a_press_on_a_non_scrollable_panel_is_not_a_grab() -> None:
    """A report that fits reserves the gutter but paints no bar; a press in the
    gutter column must fall through to the base handler (no grab, no capture),
    the same non-affordance the "bar absent until it scrolls" test asserts."""
    from textual import events

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports([_report(_percent("a:5h", "5 hour", 5.0, shared=True))])
        await pilot.pause()

        first_row, _ = panel._body_region(panel._body_budget())
        sx = _bar_screen_x(panel)
        sy = _body_screen_y0(panel) + first_row
        app.screen._forward_event(_screen_mouse(events.MouseDown, sx, sy))
        await pilot.pause()
        grabbed = panel._dragging
        captured = app.mouse_captured
        app.screen._forward_event(_screen_mouse(events.MouseUp, sx, sy))
        await pilot.pause()

    assert not grabbed
    assert captured is not panel


# -- the card ON the screen (the real app, so the fill is in the frame) -------
def _painted_span(app: OperatorApp, row: int, fill: str) -> tuple[int, int, int]:
    """``(cells left of the card, cells right of it, its painted width)``.

    Measured off the composed strip rather than off ``panel.region``: the card is
    positioned by an offset inside a hugging host inside the screen's own inset,
    and a region compared against the wrong one of those three boxes is how the
    card was reported as off-centre when the paint is symmetric. The fill is the
    card's own background, which is what a reader sees the edges of.
    """
    strip = app.screen._compositor.render_strips()[row]
    column = first = last = 0
    for segment in strip:
        colour = segment.style.bgcolor if segment.style else None
        if colour is not None and colour.triplet is not None and colour.triplet.hex == fill:
            first = first or column
            last = column + len(segment.text) - 1
        column += len(segment.text)
    return first, column - 1 - last, last - first + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (121, 40), (100, 30), (101, 30), (80, 24), (81, 24)])
async def test_the_card_is_centred_on_the_terminal_at_odd_and_even_widths(
    size: tuple[int, int],
) -> None:
    """Equal ground either side of the card, to the cell the parity allows.

    The centring is arithmetic in the widget (the host hugs the card, so
    ``align: center middle`` is not available), and arithmetic against the
    screen's CONTENT box while the card is painted inside the screen's inset —
    two boxes that differ by the inset on each side. They cancel only because the
    inset is symmetric, which is an assumption worth a frame test rather than a
    comment: this reads the painted edges, so it fails for a real off-centre card
    however the widget arrived at its offset.
    """
    width, _ = size
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.display = True
        panel.show_reports(_many_reports())
        for _ in range(4):
            await pilot.pause()
        fill = app.get_css_variables()["lo-overlay"]
        card = panel.region
        left, right, painted = _painted_span(app, card.y + 2, fill)

    assert painted == card.width, (painted, card)
    slack = width - painted
    assert (left, right) == (slack // 2, slack - slack // 2), (left, right, painted)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (100, 30), (120, 24), (80, 24), (80, 16), (80, 14)])
async def test_a_scrolled_card_never_covers_the_input_prompt(
    size: tuple[int, int],
) -> None:
    """D19 was visible only after the card had enough data to scroll.

    Drive the REAL app and compare the painted widgets' absolute regions. The
    old screen-centred placement overlapped the editor by two rows even though
    the body budget was correct; at 80x24 its footer rendered as
    ``❯  24 windows · ↑↓ scroll`` on the prompt's own row.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.display = True
        panel.show_reports(_many_reports())
        for _ in range(4):
            await pilot.pause()
        editor = app.query_one(Editor)

    assert not panel.region.overlaps(editor.region), (size, panel.region, editor.region)
    assert panel.region.bottom <= editor.region.y


@pytest.mark.asyncio
async def test_narrow_error_and_empty_states_keep_their_retry_and_close_receipts() -> None:
    """Provider prose is unbounded; at 50x20 it must lose its tail rather than
    wrap through or clip the footer actions that recover and close the panel."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(50, 20)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_error("provider failed: " + "network timeout " * 20)
        for _ in range(3):
            await pilot.pause()
        error_rows = panel.render_lines_for_test()
        assert all(cell_len(row) <= panel._content_width() for row in error_rows)
        assert "r refresh" in error_rows[-1] and "esc close" in error_rows[-1]
        assert not panel.region.overlaps(app.query_one(Editor).region)

        panel.show_reports([])
        for _ in range(3):
            await pilot.pause()
        empty_rows = panel.render_lines_for_test()
        assert all(cell_len(row) <= panel._content_width() for row in empty_rows)
        assert "r refresh" in empty_rows[-1] and "esc close" in empty_rows[-1]
        painted = "\n".join(strip.text for strip in app.screen._compositor.render_strips())

    assert "r refresh" in painted and "esc close" in painted, painted


@pytest.mark.asyncio
async def test_compact_usage_keeps_provider_identity_and_operational_actions() -> None:
    """At End on 50x20, decorative air must yield before the provider heading
    for the final meters and the refresh/close actions."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(50, 20)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_many_reports())
        panel.action_scroll_end()
        for _ in range(3):
            await pilot.pause()
        rows = panel.render_lines_for_test()
        painted = "\n".join(strip.text for strip in app.screen._compositor.render_strips())

    assert any("provider-11" in row for row in rows), rows
    assert any("5 hour" in row for row in rows), rows
    assert any("7 day" in row for row in rows), rows
    assert all(cell_len(row) <= panel._content_width() for row in rows)
    assert "r refresh" in rows[-1] and "esc close" in rows[-1], rows[-1]
    assert "provider-11" in painted, painted


@pytest.mark.asyncio
async def test_open_usage_reflows_when_the_bottom_band_grows(monkeypatch) -> None:
    """A dock mutation does not resize an overlay, so the app must explicitly
    re-measure an already-open tall card after todos appear."""
    from local_operator.tui.widgets import todo_panel as todo_panel_module

    # ``todo_items`` now returns PHASES (``{"name", "items"}``), not a flat item
    # list — the panel was made phase-aware. This test only needs the band to
    # grow when todos appear, so the stub wraps its items in one implicit phase,
    # matching what a flat ``init`` produces (design §3.2). Returning bare item
    # dicts here would parse as zero-item phases and the band would never grow,
    # which is the shape mismatch that surfaced as ``assert 13 < 13``.
    todos: list[dict[str, str]] = []
    monkeypatch.setattr(
        todo_panel_module,
        "todo_items",
        lambda _session_id: (
            [{"name": todo_panel_module._IMPLICIT_PHASE, "items": list(todos)}] if todos else []
        ),
    )
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_many_reports())
        for _ in range(4):
            await pilot.pause()
        editor = app.query_one(Editor)
        before = panel.region
        assert not before.overlaps(editor.region)

        todos.extend({"text": f"new live todo {index}", "status": "pending"} for index in range(5))
        app._refresh_band()
        for _ in range(6):
            await pilot.pause()
        after = panel.region
        editor_region = editor.region

    assert after.height < before.height, (before, after)
    assert not after.overlaps(editor_region), (after, editor_region)
    assert after.bottom <= editor_region.y


@pytest.mark.asyncio
async def test_a_scrolled_footer_keeps_the_affordance_over_the_tally() -> None:
    """When both cannot fit, the way OUT beats the summary of what is hidden.

    The tally describes what the report contains; ``↑↓ scroll`` is the only
    thing on screen saying the remainder is reachable at all. Dropping the
    affordance and keeping the tally leaves a footer that reports a total the
    reader has no stated way to get to.

    Multi-account reports are what made this bite rather than theorise: the
    body grew from 16 rows to 23, so the hidden remainder at a normal terminal
    height became whole providers instead of a short tail.
    """
    # 56 cells fits both; 52 is the first width at which one must go.
    async with _panel_app(size=(56, 20)) as panel:
        panel.show_reports(_many_reports())
        both = panel.render_lines_for_test()[-1]
    assert "windows" in both and "↑↓ scroll" in both, both

    async with _panel_app(size=(52, 20)) as panel:
        panel.show_reports(_many_reports())
        footer = panel.render_lines_for_test()[-1]

    assert "↑↓ scroll" in footer, footer
    assert "esc close" in footer, footer
    # The tally is what yields, not the way out.
    assert "windows" not in footer, footer


# -- cached-first open --------------------------------------------------------
@pytest.mark.asyncio
async def test_show_cached_paints_the_reports_with_their_age_and_a_refreshing_mark() -> None:
    """When the shared cache already holds a row, `/usage` must not say
    "fetching…" and hide an answer that is on hand — it paints the reports at
    once, states their age, and marks that a refresh is running behind them."""
    import time as _time

    async with _panel_app() as panel:
        panel.start_fetch("")
        fetched_ms = _time.time() * 1000 - 120_000  # 2 minutes old
        panel.show_cached(
            [_report(_percent("a:5h", "5 hour", 5.0, shared=True))], now_ms=fetched_ms
        )
        text = "\n".join(panel.render_lines_for_test())
        assert "fetching…" not in text
        assert "refreshing…" in text
        assert "2m ago" in text
        assert "anthropic" in text


@pytest.mark.asyncio
async def test_show_reports_clears_the_refreshing_mark() -> None:
    """The fetch's result replaces the cached view; the `refreshing…` mark goes."""
    import time as _time

    async with _panel_app() as panel:
        panel.start_fetch("")
        panel.show_cached(
            [_report(_percent("a:5h", "5 hour", 5.0, shared=True))],
            now_ms=_time.time() * 1000,
        )
        panel.show_reports([_report(_percent("a:5h", "5 hour", 50.0, shared=True))])
        text = "\n".join(panel.render_lines_for_test())
        assert "refreshing…" not in text
        assert "50%" in text


@pytest.mark.asyncio
async def test_settle_refresh_keeps_the_cached_numbers_when_the_fetch_fails() -> None:
    """A failed refresh must not blank the panel: the cached numbers stay, the
    `refreshing…` mark goes, and the age in the title already says how stale
    they are."""
    import time as _time

    async with _panel_app() as panel:
        panel.start_fetch("")
        panel.show_cached(
            [_report(_percent("a:5h", "5 hour", 5.0, shared=True))],
            now_ms=_time.time() * 1000,
        )
        panel.settle_refresh()
        text = "\n".join(panel.render_lines_for_test())
        assert "refreshing…" not in text
        assert "anthropic" in text
        assert "5%" in text


@pytest.mark.asyncio
async def test_a_cold_open_still_says_fetching() -> None:
    """With nothing cached the panel shows its loading state — the cached-first
    path must not accidentally render an empty report set."""
    async with _panel_app() as panel:
        panel.start_fetch("")
        assert "fetching…" in "\n".join(panel.render_lines_for_test())


@pytest.mark.asyncio
async def test_a_failed_refresh_says_so_instead_of_just_dropping_the_mark() -> None:
    """`r` came back empty-handed: the numbers stay, and a pinned note says the
    refresh failed — the mark silently vanishing is not an answer to a key the
    user just pressed."""
    import time as _time

    async with _panel_app() as panel:
        panel.start_fetch("")
        panel.show_cached(
            [_report(_percent("a:5h", "5 hour", 5.0, shared=True))],
            now_ms=_time.time() * 1000,
        )
        panel.settle_refresh(failed=True)
        text = "\n".join(panel.render_lines_for_test())
        assert "refresh failed — showing last known numbers" in text
        assert "refreshing…" not in text
        assert "5 hour" in text  # the numbers survived


@pytest.mark.asyncio
async def test_the_title_row_truncates_instead_of_wrapping() -> None:
    """The title gained suffixes (target, age, refreshing…) that can outrun a
    narrow card. An untruncated Text WRAPS — an extra visual row the pinned
    height never counted, which clipped the footer (and its `r refresh`
    receipt) off the card exactly in the stale/narrow state where the refresh
    key matters most."""
    import time as _time

    async with _panel_app(size=(36, 24)) as panel:
        panel.start_fetch("openrouter")
        panel.show_cached(
            [_report(_percent("a:5h", "5 hour", 5.0, shared=True), provider="openrouter")],
            now_ms=_time.time() * 1000 - 12 * 3600_000,  # "12h ago"
        )
        title = panel._compose_rows()[0]
        assert cell_len(title.plain) <= panel.panel_width(), title.plain


@pytest.mark.asyncio
async def test_panel_width_caps_on_a_laptop_and_holds_on_eighty_cols() -> None:
    """Extra terminal width used to be thrown away at 76, so a laptop /usage
    card sat as a skinny column with short bars. The cap is a measure (104),
    not a fraction: 80-col stays ``80 - margin``, a 140-col laptop grows to
    the cap rather than filling the sheet."""
    async with _panel_app(size=(80, 24)) as panel:
        assert panel.panel_width() == 80 - PANEL_WIDTH_MARGIN
        assert panel.panel_width() == 76
    async with _panel_app(size=(140, 34)) as panel:
        assert panel.panel_width() == PANEL_MAX_WIDTH
        assert panel.panel_width() == 104


# -- header freshness vs per-account staleness -------------------------------
#
# Reported against v0.44.38: the title read `2h ago` while five of six accounts
# had been refreshed under two minutes earlier, and `r` did not move it. The
# header took the OLDEST `fetched_at`, so a single account sitting in its
# per-account backoff pinned the age of the whole set — and because a forced
# re-probe that misses again keeps the previous report object (and its old
# stamp), no number of refreshes could unstick it. These tests hold the two
# halves of the contract that replaced it: the title states when the set was
# last confirmed, and the individual staleness stays on the account it belongs
# to.


def _ink(style) -> str:  # noqa: ANN001 — Style | str, as Rich hands it back
    """Hex of a span's foreground, matching ``test_band_panels._ink``."""
    resolved = Style.parse(style) if isinstance(style, str) else style
    assert resolved.color is not None and resolved.color.triplet is not None
    return resolved.color.triplet.hex.lower()


def _aged(report, fetched_at: float):
    """A report stamped at ``fetched_at``, since ``_report`` builds live ones."""
    report.fetched_at = int(fetched_at)
    return report


def test_one_stuck_account_does_not_pin_the_header_to_its_age() -> None:
    """The bug, at the helper the title is computed from.

    Five accounts confirmed 1.8 minutes ago and one serving 169-minute-old
    last-good: the header must describe the confirmation, not the straggler.
    """
    now = 200 * 60_000.0
    fresh = [
        _aged(
            _report(_percent(f"a:5h:{index}", "5 hour", 20.0, shared=True), identity=f"a{index}@x"),
            now - 1.8 * 60_000,
        )
        for index in range(5)
    ]
    stuck = _aged(
        _report(
            _percent("kimi:7d", "7 day", 64.0, shared=True),
            provider="kimi",
            identity="cred:8",
        ),
        now - 169 * 60_000,
    )
    stuck.consecutive_failures = 1

    fetched_ms = OperatorApp._usage_data_fetched_ms([*fresh, stuck])

    assert fetched_ms == max(report.fetched_at for report in fresh)
    # What the title actually renders, not just the millisecond arithmetic.
    assert format_age(now - fetched_ms) == "1m ago"


def test_the_stuck_account_still_carries_its_own_last_known_note() -> None:
    """The header got less specific, so the per-account honesty must not.

    A fresh title next to a silently stale row would be a worse lie than the
    one this change removes; the note is what keeps the individual age visible.
    """
    now = 200 * 60_000.0
    fresh = _aged(
        _report(_percent("a:5h", "5 hour", 20.0, shared=True), identity="a@x"),
        now - 1.8 * 60_000,
    )
    stuck = _aged(
        _report(
            _percent("kimi:7d", "7 day", 64.0, shared=True),
            provider="kimi",
            identity="cred:8",
        ),
        now - 169 * 60_000,
    )
    stuck.consecutive_failures = 1

    reports = [fresh, stuck]
    header_ms = OperatorApp._usage_data_fetched_ms(reports)
    lines = _lines(reports, now=now, header_ms=header_ms)
    title_age = format_age(now - header_ms)

    assert title_age == "1m ago"
    assert any("last known 2h ago" in line for line in lines), lines
    # The healthy account is not labelled by its neighbour's failure.
    assert sum("last known" in line for line in lines) == 1, lines


def test_a_wholly_stale_set_still_reports_its_real_age() -> None:
    """Freshness measured from the newest stamp is not freshness invented.

    With nothing refreshed there is no recent confirmation to report, so the
    title must still say how old the numbers are rather than ``just now``.
    """
    now = 200 * 60_000.0
    stale = [
        _aged(
            _report(_percent(f"a:5h:{index}", "5 hour", 20.0, shared=True), identity=f"a{index}@x"),
            now - (150 + index) * 60_000,
        )
        for index in range(3)
    ]

    fetched_ms = OperatorApp._usage_data_fetched_ms(stale)

    assert fetched_ms == max(report.fetched_at for report in stale)
    assert format_age(now - fetched_ms) == "2h ago"


def test_reports_without_a_usable_stamp_fall_back_to_the_wall_clock() -> None:
    """The cold path: no stamp anywhere means "as of now", not an epoch age."""
    import time as _time

    unstamped = [_aged(_report(_percent("a:5h", "5 hour", 20.0, shared=True)), 0)]

    assert OperatorApp._usage_data_fetched_ms([]) == pytest.approx(_time.time() * 1000, abs=5_000)
    assert OperatorApp._usage_data_fetched_ms(unstamped) == pytest.approx(
        _time.time() * 1000, abs=5_000
    )


# -- what the header stops speaking for must say so itself --------------------
#
# Round 1 review (R1/R2) and design review (D1/D2/D3). Taking the newest stamp
# makes the title a statement about the SET, which is only honest while every
# block the title does not describe is marked. These pin the three ways that
# marking was reachable-but-absent: a stale row with no failure streak, a
# synthetic stamp from a probe that never succeeded, and a layout free to
# discard the note while keeping the meter it qualifies.


def test_a_silently_stale_row_is_marked_even_with_no_failure_streak() -> None:
    """R1: the note's trigger is "the title does not speak for this row".

    An expired cache row round-trips through ``include_expired=True`` with
    ``consecutive_failures == 0`` and ``usage_unavailable`` false, and the
    lease-loser branch returns the stale payload verbatim. Keyed on the
    counters alone, such a row renders completely unmarked beside a fresh
    sibling under a ``just now`` header — stale numbers with nothing on screen
    saying so.
    """
    now = 200 * 60_000.0
    fresh = _aged(
        _report(_percent("a:5h", "5 hour", 20.0, shared=True), identity="a@x"),
        now - 20_000,
    )
    silent = _aged(
        _report(
            _percent("kimi:5h", "5 hour", 64.0, shared=True),
            provider="kimi",
            identity="cred:8",
        ),
        now - 180 * 60_000,
    )
    # The distinguishing fact: no failure counters are set on this row at all.
    assert silent.consecutive_failures == 0
    assert silent.usage_unavailable is False

    reports = [fresh, silent]
    header_ms = OperatorApp._usage_data_fetched_ms(reports)
    lines = _lines(reports, now=now, header_ms=header_ms)

    assert format_age(now - header_ms) == "just now"
    assert any("last known 3h ago" in line for line in lines), lines
    # And the fresh sibling is still not labelled.
    assert sum("last known" in line for line in lines) == 1, lines


def test_a_row_level_with_the_header_is_not_marked_stale() -> None:
    """The other side of R1: the mark must mean something.

    A REALISTIC round, not a synthetic one. ``_fetch_provider`` probes accounts
    sequentially with a 10s per-request timeout, so the stamps within a single
    successful round spread by ``10s x (accounts - 1)`` — twelve accounts on one
    provider span nearly two minutes. Pinned with millisecond offsets this test
    passed while an eight-account round self-reported ``2 stale`` with every
    account succeeding, which is what let that case through.
    """
    now = 200 * 60_000.0
    reports = [
        _aged(
            _report(_percent(f"a:5h:{index}", "5 hour", 20.0, shared=True), identity=f"a{index}@x"),
            now - 1.8 * 60_000 - index * 10_000,  # one round, 10s apart, all successful
        )
        for index in range(12)
    ]
    header_ms = OperatorApp._usage_data_fetched_ms(reports)

    assert not any("last known" in line for line in _lines(reports, now=now, header_ms=header_ms))


def test_a_row_inside_its_cache_lifetime_is_not_marked_stale() -> None:
    """D7: the panel renders CACHED data, so minutes-old is not degraded.

    A row lives ``USAGE_REPORT_TTL_MS`` (5 min, jittered ±25%) and the warmer
    only refreshes the active provider, so an idle provider's row is supposed to
    be minutes old. Thresholded at ``format_age``'s one-minute resolution
    instead, a completely healthy panel reported ``5 stale`` and dimmed five
    healthy dots on most opens — false, and it burns the signal that makes a
    genuinely stuck account stand out.
    """
    from local_operator.providers.usage_cache import USAGE_REPORT_TTL_MS

    now = 200 * 60_000.0
    active = _aged(
        _report(_percent("k:5h", "5 hour", 30.0, shared=True), provider="kimi", identity="cred:8"),
        now,
    )
    # Idle behind the TTL: healthy, zero counters, simply not re-probed yet.
    idle = [
        _aged(
            _report(_percent(f"a:5h:{index}", "5 hour", 20.0, shared=True), identity=f"a{index}@x"),
            now - USAGE_REPORT_TTL_MS,
        )
        for index in range(5)
    ]
    reports = [*idle, active]
    header_ms = OperatorApp._usage_data_fetched_ms(reports)

    assert not any("last known" in line for line in _lines(reports, now=now, header_ms=header_ms))

    # Past the cache's own contract it IS stale, so the guard still has teeth.
    beyond = [_aged(report, now - USAGE_REPORT_TTL_MS * 1.25 - 1) for report in idle]
    marked = _lines([*beyond, active], now=now, header_ms=header_ms)
    assert sum("last known" in line for line in marked) == 5, marked


@pytest.mark.asyncio
async def test_a_post_force_miss_on_a_fresh_row_is_not_stale() -> None:
    """The reported frame: title ``just now · 5 stale`` over rows reading
    ``last known just now``.

    Pressing ``r`` during a rate-limit storm zeroes every streak and re-probes
    all accounts in one burst. A 429 in that burst lands in
    ``_mark_account_failure`` with ``failures=1`` while KEEPING the previous
    round's seconds-old ``fetched_at``. The numbers were confirmed seconds ago;
    one missed probe does not change what they say or when they were confirmed,
    so the title's age still describes the row. Under the old predicate the
    failure streak alone fired the note and the title's stale count, rendering
    the self-contradictory ``last known just now`` beside a ``just now`` header.
    """
    now = 200 * 60_000.0
    # A sibling confirmed seconds ago: the title's stamp comes from this one.
    sibling = _aged(
        _report(_percent("a:5h", "5 hour", 12.0, shared=True), identity="newest@x"),
        now - 5_000,
    )
    # The reported row: numbers confirmed 10s ago, then ONE probe missed in the
    # forced burst. `_mark_account_failure` keeps the previous report object, so
    # it keeps that 10-second-old stamp and acquires failures=1.
    missed = _aged(
        _report(_percent("a:7d", "7 day", 74.0, shared=True), identity="me@x"),
        now - 10_000,
    )
    missed.consecutive_failures = 1

    reports = [sibling, missed]
    header_ms = OperatorApp._usage_data_fetched_ms(reports)
    assert format_age(now - header_ms) == "just now"

    # No note anywhere, and specifically never `last known just now`.
    lines = _lines(reports, now=now, header_ms=header_ms)
    assert not any("last known" in line for line in lines), lines
    assert not any("last known just now" in line for line in lines), lines

    async with _panel_app() as panel:
        panel.set_clock(now)
        panel.show_reports(reports, now_ms=header_ms)
        assert panel._flagged_account_counts() == (0, 0)
        title = panel.render_lines_for_test()[0]
    assert "stale" not in title, title


def test_a_failed_probe_stamp_never_becomes_the_header() -> None:
    """R2: ``max`` must count confirmations, not the clock reading of a miss.

    ``_mark_account_failure`` stamps a never-successful account's stub with
    ``now_ms`` — the moment the probe FAILED — on a report carrying no limits.
    Counted, it lets the title read ``just now`` sourced from an account that
    has never once reported a number, which one new login during an outage is
    enough to trigger.
    """
    now = 200 * 60_000.0
    last_good = [
        _aged(
            _report(_percent(f"a:5h:{index}", "5 hour", 20.0, shared=True), identity=f"a{index}@x"),
            now - 125 * 60_000,
        )
        for index in range(3)
    ]
    for report in last_good:
        report.consecutive_failures = 2

    stub = _report(provider="kimi", identity="cred:9")  # no limits: never succeeded
    stub.fetched_at = int(now)  # the time of the FAILED probe
    stub.consecutive_failures = 1

    honest = OperatorApp._usage_data_fetched_ms(last_good)
    with_stub = OperatorApp._usage_data_fetched_ms([*last_good, stub])

    assert format_age(now - honest) == "2h ago"
    # The stub must not move the header off the true age of the real numbers.
    assert with_stub == honest, format_age(now - with_stub)


def test_a_confirmed_account_outranks_a_last_good_one_of_the_same_age() -> None:
    """The confirmation filter is about provenance, not recency.

    A last-good report keeps the stamp of its last SUCCESS, which is a real
    reading but not a new one. When anything was actually confirmed, that is
    what the title reports.
    """
    now = 200 * 60_000.0
    confirmed = _aged(
        _report(_percent("a:5h", "5 hour", 20.0, shared=True), identity="a@x"),
        now - 30 * 60_000,
    )
    newer_but_failing = _aged(
        _report(_percent("k:5h", "5 hour", 64.0, shared=True), provider="kimi", identity="cred:8"),
        now - 10 * 60_000,
    )
    newer_but_failing.consecutive_failures = 1

    fetched_ms = OperatorApp._usage_data_fetched_ms([confirmed, newer_but_failing])

    assert fetched_ms == confirmed.fetched_at
    assert format_age(now - fetched_ms) == "30m ago"


def test_the_stale_note_survives_compaction_with_the_meters_it_qualifies() -> None:
    """D1: a short pane may not keep the stale meter and drop its warning.

    ``_window_rows`` compacts an over-tall block to the heading plus the rows
    whose index is a cut point. Before this, the account note was not one, so a
    short pane rendered a 169-minute-old meter with no staleness note anywhere
    on screen, under a title reading ``1m ago``.
    """
    now = 200 * 60_000.0
    stuck = _aged(
        _report(
            _percent("kimi:7d", "7 day", 64.0, shared=True),
            provider="kimi",
            identity="cred:8",
        ),
        now - 169 * 60_000,
    )
    stuck.consecutive_failures = 1

    body = build_usage_body([stuck], WIDTH, now, now - 1.8 * 60_000)
    note_index = next(index for index, line in enumerate(body.lines) if "last known" in line.plain)

    # The cut set is what `_window_rows` retains; the note has to be in it.
    assert note_index + 1 in body.cuts, sorted(body.cuts)


def test_a_degraded_account_is_marked_without_reading_the_note() -> None:
    """D2: the block's highest-contrast elements must not say "healthy".

    A stale account kept the same success-green status dot as a live one, so
    the only thing marking it was a dim sentence in the panel's decoration
    colour. The mark drops to the dim ramp instead; the bar keeps its quota
    tint, because the fill still measures what it measures.
    """
    now = 200 * 60_000.0
    healthy = _aged(
        _report(_percent("a:5h", "5 hour", 20.0, shared=True), identity="a@x"),
        now - 1.8 * 60_000,
    )
    stuck = _aged(
        _report(_percent("k:5h", "5 hour", 64.0, shared=True), provider="kimi", identity="cred:8"),
        now - 169 * 60_000,
    )
    stuck.consecutive_failures = 1

    body = build_usage_body([healthy, stuck], WIDTH, now, healthy.fetched_at)
    meters = [line for line in body.lines if "5 hour" in line.plain and "●" in line.plain]
    healthy_mark, stale_mark = (_ink(line.spans[0].style) for line in meters)

    assert healthy_mark != stale_mark
    assert stale_mark == theme_mod.semantic_color("dim").lower()
    # The note itself is promoted off the decoration ramp (D2).
    note = next(line for line in body.lines if "last known" in line.plain)
    assert _ink(note.style) == theme_mod.semantic_color("warning").lower()


@pytest.mark.asyncio
async def test_the_title_names_how_many_accounts_it_does_not_speak_for() -> None:
    """D3: a bare age never said WHAT was that age.

    The suffix is pinned chrome, so unlike the per-account note it cannot be
    scrolled past or dropped by the row budget — which is what makes a short
    pane honest even when the block's own note is off screen.
    """
    now = 200 * 60_000.0
    fresh = _aged(
        _report(_percent("a:5h", "5 hour", 20.0, shared=True), identity="a@x"),
        now - 1.8 * 60_000,
    )
    stuck = _aged(
        _report(_percent("k:5h", "5 hour", 64.0, shared=True), provider="kimi", identity="cred:8"),
        now - 169 * 60_000,
    )
    stuck.consecutive_failures = 1

    async with _panel_app() as panel:
        panel.set_clock(now)
        panel.show_reports([fresh, stuck], now_ms=fresh.fetched_at)
        title = panel.render_lines_for_test()[0]
        # A healthy set says nothing extra — the suffix is an exception report.
        panel.show_reports([fresh], now_ms=fresh.fetched_at)
        healthy_title = panel.render_lines_for_test()[0]

    assert "1m ago" in title and "1 stale" in title, title
    assert "stale" not in healthy_title, healthy_title


@pytest.mark.asyncio
async def test_the_title_does_not_call_an_expired_sign_in_stale() -> None:
    """Design D3: the title is the most-read row, and the two states ask for
    opposite things — wait, versus act. Counting a dead grant as `stale` puts
    back the category error the block note exists to correct, for any user who
    reads only the top line.
    """
    now = 200 * 60_000.0
    fresh = _aged(
        _report(_percent("a:5h", "5 hour", 20.0, shared=True), identity="a@x"),
        now - 1.8 * 60_000,
    )
    dead = _aged(
        _report(_percent("k:5h", "5 hour", 64.0, shared=True), provider="kimi", identity="cred:8"),
        now - 169 * 60_000,
    )
    dead.credential_invalid = True
    stale = _aged(
        _report(_percent("o:5h", "5 hour", 30.0, shared=True), provider="openai", identity="o@x"),
        now - 169 * 60_000,
    )
    stale.consecutive_failures = 1

    async with _panel_app() as panel:
        panel.set_clock(now)
        panel.show_reports([fresh, dead], now_ms=fresh.fetched_at)
        dead_title = panel.render_lines_for_test()[0]
        panel.show_reports([fresh, dead, stale], now_ms=fresh.fetched_at)
        mixed_title = panel.render_lines_for_test()[0]

    assert "1 sign-in expired" in dead_title, dead_title
    assert "stale" not in dead_title, dead_title
    # A mixed set keeps both tallies: they are different instructions.
    assert "1 stale" in mixed_title and "1 sign-in expired" in mixed_title, mixed_title


@pytest.mark.asyncio
@pytest.mark.parametrize("cols", [40, 48, 56, 100])
async def test_a_mixed_title_yields_the_stale_count_before_the_expired_one(cols: int) -> None:
    """Design D7 on #618: the title truncates from the right, so whichever
    tally is appended last is the one the ellipsis eats. With `stale` first,
    a mixed set below 56 cols read `1 stale ·…` — the reader concluded the
    panel would catch up on its own, which is the D3 category error restored
    at exactly the widths where the title is all they get. The actionable
    count is stated first; the passive one yields.
    """
    now = 200 * 60_000.0
    fresh = _aged(
        _report(_percent("a:5h", "5 hour", 20.0, shared=True), identity="a@x"),
        now - 1.8 * 60_000,
    )
    dead = _aged(
        _report(_percent("k:5h", "5 hour", 64.0, shared=True), identity="dead@x"),
        now - 169 * 60_000,
    )
    dead.credential_invalid = True
    stale = _aged(
        _report(_percent("o:5h", "5 hour", 30.0, shared=True), identity="stuck@x"),
        now - 169 * 60_000,
    )
    stale.consecutive_failures = 1

    async with _panel_app(size=(cols, 36)) as panel:
        panel.set_clock(now)
        panel.start_fetch("anthropic")
        panel.show_reports([fresh, stale, dead], now_ms=fresh.fetched_at)
        title = panel.render_lines_for_test()[0]

    # The actionable clause leads at every width. At 40 it clips to
    # `1 sign-in expi…`, which cannot be misread as staleness; `stale` only
    # reaches the screen once the expired count is on it whole.
    assert "1 sign-in" in title, title
    assert "stale" not in title or "1 sign-in expired" in title, title
    if "1 stale" in title:
        assert title.index("1 sign-in expired") < title.index("1 stale"), title
    if cols >= 56:
        assert "1 sign-in expired" in title and "1 stale" in title, title
    if cols >= 100:
        assert "…" not in title, title


def test_the_unavailable_note_keeps_its_age_on_a_narrow_card() -> None:
    """D4: shorten the note under pressure rather than clipping its age.

    ``usage unavailable — last known 2h ago`` is 37 cells and truncates from
    the right, so a narrow card kept the label and dropped the age — the half
    a reader can act on.
    """
    now = 200 * 60_000.0
    report = _aged(
        _report(_percent("k:7d", "7 day", 64.0, shared=True), provider="kimi", identity="cred:8"),
        now - 120 * 60_000,
    )
    report.usage_unavailable = True
    report.consecutive_failures = 5

    narrow = next(line for line in _lines([report], width=30, now=now) if "unavailable" in line)
    wide = next(line for line in _lines([report], width=76, now=now) if "unavailable" in line)

    assert "2h ago" in narrow, narrow
    assert "…" not in narrow, narrow
    # The full sentence is still preferred wherever it fits.
    assert wide.strip() == "usage unavailable — last known 2h ago", wide


def test_a_latched_row_with_fresh_numbers_says_unavailable_without_an_age() -> None:
    """``usage unavailable — last known just now`` is unreachable by construction.

    A latched account whose numbers were confirmed seconds ago renders the bare
    state: the age would be ``just now``, which is what the title already says,
    so appending it produced the self-contradictory note this panel was reported
    for. Once the numbers age past the formatter's minute the vintage is
    information again and the suffix grows back.
    """
    now = 200 * 60_000.0
    # Sub-minute-old numbers: age renders `just now`, so no suffix.
    fresh_latched = _aged(
        _report(_percent("k:7d", "7 day", 64.0, shared=True), provider="kimi", identity="cred:8"),
        now - 30_000,
    )
    fresh_latched.usage_unavailable = True
    fresh_latched.consecutive_failures = 5
    lines = _lines([fresh_latched], now=now)
    note = next(line for line in lines if "unavailable" in line)
    assert note.strip() == "usage unavailable", note
    assert "last known" not in note, note
    assert not any("last known just now" in line for line in lines), lines

    # Past a minute the suffix grows back.
    aged_latched = _aged(
        _report(_percent("k:7d", "7 day", 64.0, shared=True), provider="kimi", identity="cred:8"),
        now - 90_000,
    )
    aged_latched.usage_unavailable = True
    aged_latched.consecutive_failures = 5
    aged_lines = _lines([aged_latched], now=now)
    aged_note = next(line for line in aged_lines if "unavailable" in line)
    assert "usage unavailable — last known 1m ago" in aged_note, aged_note


def test_the_note_survives_compaction_ahead_of_the_meters_it_qualifies() -> None:
    """Q5/D6: being a cut point only made the note ELIGIBLE.

    ``_window_rows`` kept ``data[-(budget - 1):]`` — the tail — and the note is
    ``data[0]``, so it was always the first row dropped. A short pane therefore
    rendered a 169-minute-old meter with nothing on the card saying so, which is
    the frame this panel was reported for.
    """
    now = 200 * 60_000.0
    stuck = _aged(
        _report(
            _percent("k:7d", "7 day", 64.0, shared=True),
            _percent("k:5h", "5 hour", 20.0, shared=True),
            provider="kimi",
            identity="cred:8",
        ),
        now - 169 * 60_000,
    )
    stuck.consecutive_failures = 1

    body = build_usage_body([stuck], WIDTH, now, now - 1.8 * 60_000)
    start, end = body.blocks[0]

    class _Offset(UsagePanel):
        pass

    panel = _Offset()
    panel._offset = start
    # Budget 2 is the tightest compaction that still shows a row beside the
    # heading — the exact case the tail slice used to spend on a meter.
    rows, _ = panel._window_rows(body, 2)
    assert any("last known" in row.plain for row in rows), [r.plain for r in rows]
    # And with room for both, the meter comes back alongside it.
    rows, _ = panel._window_rows(body, 3)
    text = "\n".join(row.plain for row in rows)
    assert "last known" in text and "%" in text, text


@pytest.mark.asyncio
async def test_a_scoped_panel_keeps_the_stale_count_over_the_provider_name() -> None:
    """D6/Q5: the title truncates from the right, so order decides who survives.

    ``/usage anthropic`` spends 11 cells on the target before the age and the
    suffix, so on a 40-column split pane `· N stale` was clipped to `· 1…` and
    the pinned-chrome guarantee that closed D1 did not hold on this path. The
    target is what the user just typed and every block header repeats it; the
    stale count is the thing they did not know, so the target yields.
    """
    now = 200 * 60_000.0
    fresh = _aged(
        _report(_percent("a:5h", "5 hour", 20.0, shared=True), identity="a@x"),
        now - 1.8 * 60_000,
    )
    stuck = _aged(
        _report(_percent("a:7d", "7 day", 64.0, shared=True), identity="stuck@x"),
        now - 169 * 60_000,
    )
    stuck.consecutive_failures = 1

    async with _panel_app(size=(40, 18)) as panel:
        panel.set_clock(now)
        panel.start_fetch("anthropic")
        panel.show_reports([fresh, stuck], now_ms=fresh.fetched_at)
        narrow = panel.render_lines_for_test()[0]

    async with _panel_app(size=(100, 30)) as panel:
        panel.set_clock(now)
        panel.start_fetch("anthropic")
        panel.show_reports([fresh, stuck], now_ms=fresh.fetched_at)
        wide = panel.render_lines_for_test()[0]

    assert "1 stale" in narrow and "…" not in narrow, narrow
    # Where both fit, the target is still shown — it is only dropped under
    # pressure, not removed from the design.
    assert "anthropic" in wide and "1 stale" in wide, wide


def _single_currency_split() -> list[UsageReport]:
    """One balance carrying a split — the smallest body an annotation can grow."""
    return [
        _report(
            _balance(
                "deepseek:balance:usd",
                "Balance (USD)",
                120.0,
                status="ok",
                detail="100.00 USD paid · 20.00 USD granted",
            ),
            provider="deepseek",
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 34), (100, 19), (100, 18), (80, 14), (60, 12)])
async def test_the_scroll_chrome_is_keyed_to_the_meters_not_the_annotations(size) -> None:
    """The scroll chrome is a statement about the NUMBERS.

    An annotation is decoration the window may drop, so a card whose meters all
    fit is not a scrolled card — and must not raise a marker, a bar or an
    `↑↓ scroll` hint that cannot move, which is chrome the detail-free tree did
    not have and which the hint's own rule (a key that does nothing teaches the
    user to distrust the others) exists to prevent.
    """
    async with _panel_app(size=size) as panel:
        panel.show_reports(_single_currency_split())
        body = panel._body()
        framed = "\n".join(panel.render_lines_for_test())
    chrome = "showing" in framed or "↑↓" in framed
    assert chrome == (len(body.skeleton().lines) > panel._body_budget()), (size, framed)
    assert ("█" in framed) == chrome, (size, framed)


@pytest.mark.asyncio
async def test_the_scrolled_panel_never_leads_with_an_annotation() -> None:
    """R1 by witness, on the REAL panel and its real budget.

    Three `Down` presses used to put the CNY split directly above the USD meter —
    a credit split read as belonging to the balance under it. `_max_offset` and
    the window both measure over the meters now, so this walks every offset the
    clamp actually reaches at a size that cuts mid-block and asserts, per frame,
    that the first row is not an annotation and that no annotation is painted
    without the meter directly above it.
    """
    async with _panel_app(size=(100, 22)) as panel:
        panel.show_reports(_scrolling_reports())
        body = panel._body()
        assert body.details, "premise: the deepseek block carries annotations"
        frames = 0
        while True:
            frames += 1
            window, _ = panel._window_rows(body, panel._body_budget())
            rows = _row_indices(body, window)
            assert rows and rows[0] not in body.details, (
                panel.view_offset,
                [body.lines[index].plain for index in rows],
            )
            assert any(index not in body.details for index in rows), panel.view_offset
            for index in rows:
                if index in body.details:
                    assert index - 1 in rows, (panel.view_offset, index)
            before = panel.view_offset
            panel.action_scroll_rows(1)
            if panel.view_offset == before:
                break
    assert frames > 8, f"premise: this size scrolls far enough to cut mid-block ({frames})"


@pytest.mark.parametrize("stale", [False, True])
def test_muse_source_survives_compaction_with_its_meters(stale) -> None:
    from local_operator.providers.usage import (
        META_MUSE_PASSIVE_NOTE,
        META_MUSE_STALE_NOTE,
    )

    now = 200 * 60_000
    report = _report(
        _percent("meta-muse:window", "5 hour", 31, shared=True),
        _percent("meta-muse:weekly", "7 day", 12, shared=True),
        provider="meta-muse",
    )
    report.fetched_at = now - (120 * 60_000 if stale else 0)
    report.notes = META_MUSE_STALE_NOTE if stale else META_MUSE_PASSIVE_NOTE
    if stale:
        report.limits = []
    body = build_usage_body([report], 48, now, now)
    panel = UsagePanel()
    panel._offset = 0
    rows, _ = panel._window_rows(body, 4)
    text = "\n".join(row.plain for row in rows)
    if stale:
        assert "Unknown (2h ago)" in text and "r won't query Muse" in text
        assert "31%" not in text and "12%" not in text
    else:
        assert "Response (just now)" in text and "r won't query Muse" in text
        assert "31%" in text and "12%" in text
        source = next(row for row in body.lines if "Response (just now)" in row.plain)
        assert source.style == Style(color=theme_mod.semantic_color("fg"))


def test_unknown_muse_explanation_survives_compaction_without_inventing_numbers() -> None:
    from local_operator.providers.usage import META_MUSE_NO_OBSERVATION_NOTE

    report = UsageReport(provider="meta-muse", fetched_at=0, notes=META_MUSE_NO_OBSERVATION_NOTE)
    body = build_usage_body([report], 48, 200 * 60_000)
    panel = UsagePanel()
    panel._offset = 0
    rows, _ = panel._window_rows(body, 2)
    text = "\n".join(row.plain for row in rows)
    assert "Unknown; r won't query Muse" in text
    assert "%" not in text
    assert body.notes
    assert rows[1].style == Style(color=theme_mod.semantic_color("fg"))


@pytest.mark.asyncio
async def test_open_ultra_panel_turns_unknown_at_the_provider_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.providers.usage import google_ai_ultra_usage_report

    reset = 1_700_000_000_000
    monkeypatch.setattr("time.time", lambda: (reset - 1) / 1000)
    ultra = google_ai_ultra_usage_report(
        {
            "allowance_observation": {"observed_at": reset - 50_000, "resets_at": reset},
        }
    )
    other = _report(_percent("other:window", "5 hour", 45, resets_at_ms=reset))
    app = _PanelHost()
    async with app.run_test(size=(100, 30)) as pilot:
        panel = app.query_one(UsagePanel)
        panel.set_clock(reset - 1)
        panel.show_reports([ultra, other])
        panel._refresh_passive_clock()
        await pilot.pause()
        before = panel.content
        assert isinstance(before, Text) and "100% used" in before.plain
        assert "resets in 1m" in before.plain
        assert "2 windows · 1 exhausted" in before.plain

        panel.set_clock(reset)
        panel._refresh_passive_clock()
        await pilot.pause()
        after = panel.content
        assert isinstance(after, Text) and "100%" not in after.plain
        assert "Google does not provide a remaining allowance" in after.plain
        assert "45%" in after.plain and "1 window" in after.plain
        assert "exhausted" not in after.plain

        panel.set_clock(reset + 1)
        panel._refresh_passive_clock()
        assert panel.content is after  # No churn once the same verdict is gone.
        assert not app.refresh_requests
    assert ultra.limits[0].resets_at_ms == reset  # Shared cache is untouched.


def test_other_provider_notes_remain_decorative() -> None:
    report = UsageReport(provider="deepseek", notes="nonessential endpoint detail")
    body = build_usage_body([report], 48, 200 * 60_000)
    assert not body.notes
    source = next(row for row in body.lines if "nonessential" in row.plain)
    assert source.style == Style(color=theme_mod.semantic_color("dim"))


def test_paid_wallet_keeps_actual_amount_and_explicit_spend_eligibility():
    from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
    from local_operator.tui.widgets.usage_panel import build_usage_body

    plan = UsageLimit(
        id="plan",
        label="Included",
        shared=True,
        amount=UsageAmount(used_fraction=1, unit="percent"),
    )
    wallet = UsageLimit(
        id="wallet",
        label="Credits",
        paid_fallback=True,
        available=True,
        amount=UsageAmount(remaining=123.5, unit="credits"),
    )
    report = UsageReport(provider="openai", limits=[plan, wallet])
    lines = build_usage_body([report], width=100, now_ms=0, header_ms=0).lines
    rendered = "\n".join(line.plain for line in lines)
    assert "credits will continue" in rendered
    assert "123.5 credits left" in rendered
    wallet.available = False
    rendered = "\n".join(
        line.plain for line in build_usage_body([report], width=100, now_ms=0, header_ms=0).lines
    )
    assert "Spend unavailable" in rendered
    assert "123.5 credits left" in rendered
    assert "credits will continue" not in rendered


def test_paid_family_exhaustion_does_not_claim_shared_plan_exhausted():
    from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
    from local_operator.tui.widgets.usage_panel import build_usage_body

    shared = UsageLimit(
        id="plan",
        label="Included",
        shared=True,
        amount=UsageAmount(used_fraction=0.2, unit="percent"),
    )
    family = UsageLimit(
        id="family", label="Opus", tier="opus", amount=UsageAmount(used_fraction=1, unit="percent")
    )
    wallet = UsageLimit(
        id="paid",
        label="Credits",
        paid_fallback=True,
        available=True,
        amount=UsageAmount(remaining=25, unit="credits"),
    )
    report = UsageReport(provider="anthropic", limits=[shared, family, wallet])
    rendered = "\n".join(line.plain for line in build_usage_body([report], 100, 0, 0).lines)
    assert "included quota used" not in rendered
    assert "credits will continue" not in rendered
    assert "model-family caps still apply" in rendered
    shared.shared = False
    shared.amount.used_fraction = 1
    rendered = "\n".join(line.plain for line in build_usage_body([report], 100, 0, 0).lines)
    assert "credits will continue" not in rendered


def test_paid_notes_do_not_displace_meters_in_short_compaction():
    from rich.style import Style

    from local_operator.providers.usage import UsageAmount, UsageLimit, UsageReport
    from local_operator.tui import theme as theme_mod
    from local_operator.tui.widgets.usage_panel import UsagePanel, build_usage_body

    plan = UsageLimit(
        id="plan",
        label="Included",
        shared=True,
        amount=UsageAmount(used_fraction=1, unit="percent"),
    )
    wallet = UsageLimit(
        id="wallet",
        label="Credits",
        paid_fallback=True,
        available=True,
        amount=UsageAmount(remaining=123.5, unit="credits"),
    )
    body = build_usage_body([UsageReport(provider="openai", limits=[plan, wallet])], 52, 0, 0)
    note = next(row for row in body.lines if "credits will continue" in row.plain)
    assert note.style == Style(color=theme_mod.semantic_color("fg"))
    assert not body.notes
    panel = UsagePanel()
    rows, _ = panel._window_rows(body, 3)
    assert any("Included" in row.plain for row in rows)
    assert any("123.5" in row.plain for row in rows)
    assert collect_stats([UsageReport(provider="openai", limits=[wallet])]).describe() == (
        "1 window · 1 reported balance"
    )


# -- usage resets ----------------------------------------------------------
# The backend already reads the vendor's reset-credit count and can spend one;
# everything below is the panel half. The two properties worth stating up front:
# the chip is the ONLY idle-state change (same rows, same widths), and the band
# that spends a credit comes out of the body's budget rather than out of the
# card's surroundings, so a keypress never grows the card over the prompt.
def _reset_report(identity, resets, *, provider="openai", percent=4.0):
    """One openai-shaped account: a heading, a 5-hour window, a credit count."""
    return UsageReport(
        provider=provider,
        identity=identity,
        resets_available=resets,
        limits=[
            UsageLimit(
                id=f"{provider}:5h",
                label="5 hour",
                amount=UsageAmount(
                    used=percent,
                    limit=100.0,
                    remaining=100.0 - percent,
                    used_fraction=percent / 100.0,
                    unit="percent",
                ),
                window="5 hour",
                shared=True,
            )
        ],
    )


def _reset_reports(accounts=2, extra=5):
    """Candidates in body order, then filler blocks long enough to scroll.

    Body order is the contract the digit keys rely on: `1` must name the account
    whose heading is highest on the card.
    """
    reports = [
        _reset_report(f"account{index}@example.com", 2, provider=f"openai-{index}")
        for index in range(accounts)
    ]
    reports.extend(_many_reports(extra))
    return reports


def test_a_heading_without_a_spendable_credit_offers_no_affordance() -> None:
    """``None`` is "no such product / not reported" and ``0`` is "none left".
    Neither is a button: a key that spends nothing is the dead receipt the
    footer's shed order exists to avoid."""
    for resets in (None, 0):
        header = _lines([_reset_report("d@example.com", resets)])[0]
        assert "reset" not in header, (resets, header)


def test_a_heading_the_confirmation_cannot_name_offers_no_affordance() -> None:
    """The request is resolved BY the identity the report carries, and the
    confirmation names that account. An account the panel cannot name is one the
    user cannot confirm, so it must not be offered at all."""
    for identity in (None, "", "   "):
        header = _lines([_reset_report(identity, 2)])[0]
        assert "reset" not in header, (identity, header)


def test_the_heading_states_the_reset_count_beside_the_binding_window() -> None:
    """The chip rides the account's own row, after the window that binds — the
    question the row already answers."""
    header = _lines([_reset_report("d@example.com", 2)])[0]
    assert header.startswith("openai  d@example.com"), header
    assert "5 hour 4%" in header, header
    assert header.index("5 hour 4%") < header.index("[2 resets]"), header
    assert "[1 reset]" in _lines([_reset_report("d@example.com", 1)])[0]


def test_the_chip_costs_no_row() -> None:
    """The chip is text appended to a row that already exists; the report below
    it must not move."""
    plain = _lines([_reset_report("d@example.com", None)])
    badged = _lines([_reset_report("d@example.com", 2)])
    assert len(plain) == len(badged), (plain, badged)


@pytest.mark.parametrize("width", [32, 60, 104])
def test_a_reset_chip_never_composes_wider_than_the_body(width: int) -> None:
    """The heading is truncated AFTER composition, so a chip that does not fit
    is ellipsised with the rest of the tail — never wrapped onto a row the
    pinned height did not count."""
    report = _reset_report("a-very-long-account-identity@somewhere.example", 12)
    lines = _lines([report], width=width)
    assert max(cell_len(line) for line in lines) <= width, (width, lines)


@pytest.mark.asyncio
async def test_the_footer_offers_x_only_when_an_account_holds_a_reset() -> None:
    """The hint is a receipt for a key that would otherwise be invisible, and it
    appears only when pressing it could open something."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_many_reports(4))
        without = panel.render_lines_for_test()[-1]
        panel.show_reports(_reset_reports(accounts=2, extra=2))
        with_reset = panel.render_lines_for_test()[-1]
    assert "x reset" not in without, without
    assert "r refresh" in with_reset and "x reset" in with_reset, with_reset
    assert with_reset.index("r refresh") < with_reset.index("x reset"), with_reset


@pytest.mark.asyncio
async def test_the_reset_hint_is_shed_before_refresh() -> None:
    """A narrow footer keeps the remedies: refresh repairs a failed probe, while
    the reset is still reachable from the badge above."""
    async with _panel_app(size=(32, 24)) as panel:
        panel.show_reports(_reset_reports(accounts=2, extra=2))
        row = panel.render_lines_for_test()[-1]
    assert "r refresh" in row and "esc close" in row, row
    assert "x reset" not in row, row


@pytest.mark.parametrize("size", [(120, 30), (80, 24), (60, 20)])
@pytest.mark.asyncio
async def test_the_reset_band_never_changes_the_cards_height(size) -> None:
    """The "doesn't displace anything" acceptance check, in the same shape the
    pinned-height tests use: every state composes the SAME number of rows at the
    same screen size. The band comes out of the body budget, so the card's frame
    never moves while the user answers a question."""
    async with _panel_app(size=size) as panel:
        panel.show_reports(_reset_reports(accounts=2, extra=5))
        heights: dict[str, int] = {}
        panel.action_reset()
        assert panel._reset_state == "choose"
        heights["choose"] = len(panel.render_lines_for_test())
        panel.action_select_reset(1)
        assert panel._reset_state == "confirm"
        heights["confirm"] = len(panel.render_lines_for_test())
        panel.action_confirm_reset()
        assert panel._reset_state == "busy"
        heights["busy"] = len(panel.render_lines_for_test())
        panel.show_reset_result(ResetConsumeResult(outcome="reset", windows_reset=2))
        heights["result"] = len(panel.render_lines_for_test())
        panel.cancel_reset()
        heights["idle"] = len(panel.render_lines_for_test())
        # Premise: this body really does overflow every budget, otherwise the
        # comparison would be about a short report rather than about the band.
        assert len(panel._body().lines) > panel._body_budget()
    assert len(set(heights.values())) == 1, heights


@pytest.mark.asyncio
async def test_the_confirm_band_names_the_account_and_its_cost() -> None:
    """A reset cannot be refunded, so the consequence and the account are on the
    band before the key that spends it."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.action_reset()
        assert panel._reset_state == "confirm"
        rows = panel.render_lines_for_test()
    band = "\n".join(rows[-4:])
    assert "Reset usage for account0@example.com?" in band, band
    assert "Uses 1 of 2 reset credits" in band, band
    assert "enter reset" in band and "esc cancel" in band, band


@pytest.mark.asyncio
async def test_the_choose_band_lists_nine_and_states_the_remainder() -> None:
    """Every digit key the keyboard has is one account (U15); a tenth account is
    stated rather than silently unselectable, and the band's keys live in the
    footer so they cost the list no row."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=12, extra=0))
        panel.action_reset()
        assert panel._reset_state == "choose"
        assert len(panel._reset_choices) == RESET_CHOOSE_MAX
        assert panel._reset_overflow == 3
        rows = panel.render_lines_for_test()
    band = "\n".join(rows[-12:])
    assert "12 accounts can reset" in band, band
    assert "…and" in band, band
    # The keys are the FOOTER's job while a band is up (D4/U5): one line claims
    # each key, so `esc cancel` cannot sit one row above an `esc close`.
    assert rows[-1] == "esc cancel · 1-9 choose", rows[-1]
    assert "esc close" not in "\n".join(rows), rows


def test_x_with_one_candidate_asks_for_confirmation_directly() -> None:
    """One account needs no choice: the band's first question can be the real
    one ("reset THIS account?")."""
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=1, extra=2)
    panel.action_reset()
    assert panel._reset_state == "confirm"
    assert panel._reset_account is not None
    assert panel._reset_account.identity == "account0@example.com"


def test_x_with_no_candidate_is_a_no_op() -> None:
    """No candidate, no band: the footer never offered the key, so reaching this
    means the reports moved under the keypress and a strip explaining its own
    absence would displace rows to say nothing."""
    panel = UsagePanel()
    panel._reports = _many_reports(2)
    panel.action_reset()
    assert panel._reset_state is None


def test_x_while_the_band_is_up_returns_to_idle() -> None:
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=3, extra=2)
    panel.action_reset()
    assert panel._reset_state == "choose"
    panel.action_reset()
    assert panel._reset_state is None


def test_a_digit_selects_the_account_it_numbers() -> None:
    """Body order, not registry order: `2` is the second heading on the card."""
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=3, extra=1)
    panel.action_reset()
    panel.action_select_reset(2)
    assert panel._reset_state == "confirm"
    assert panel._reset_account is not None
    assert panel._reset_account.identity == "account1@example.com"


def test_a_digit_outside_the_band_does_nothing() -> None:
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=2, extra=1)
    panel.action_reset()
    panel.action_select_reset(4)
    assert panel._reset_state == "choose"


def test_busy_ignores_every_panel_action_but_escape() -> None:
    """The request is already on the wire, so the panel's own actions are inert
    and a second press must not mint a second id.

    ``esc`` is the exception (R3): refusing it left a card where nothing at all
    worked and the only recovery was quitting the app. Leaving the band changes
    nothing about the spend, and the pending id survives so a retry is the same
    request.
    """
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=1, extra=1)
    panel.action_reset()
    panel.action_confirm_reset()
    assert panel._reset_state == "busy"
    panel.action_refresh()
    panel.action_scroll_rows(1)
    panel.action_scroll_home()
    panel.action_select_reset(1)
    panel.action_confirm_reset()
    panel.action_reset()
    assert panel._reset_state == "busy"
    assert len(panel._pending_redeem) == 1
    pending = dict(panel._pending_redeem)
    panel.action_dismiss()
    assert panel._reset_state is None
    # Escape left the band, not the card, and the id that makes a retry
    # idempotent is untouched.
    assert panel._pending_redeem == pending


def test_any_key_dismisses_the_result_band_without_scrolling() -> None:
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=1, extra=3)
    panel.show_reset_result(ResetConsumeResult(outcome="reset", windows_reset=1))
    assert panel._reset_state == "result"
    panel.action_scroll_rows(-1)
    assert panel._reset_state is None


@pytest.mark.asyncio
async def test_confirm_emits_a_request_carrying_a_uuid4_id() -> None:
    """The panel mints the idempotency id because the ATTEMPT is its own: one
    id per attempt, carried in the message, repeated by a retry."""
    import uuid

    app = _PanelHost()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.action_reset()
        panel.action_confirm_reset()
        await pilot.pause()
        assert panel._reset_state == "busy"
        assert len(app.reset_requests) == 1
        message = app.reset_requests[0]
    assert message.provider == "openai-0"
    assert message.identity == "account0@example.com"
    assert str(uuid.UUID(message.redeem_request_id)) == message.redeem_request_id


@pytest.mark.asyncio
async def test_a_failed_reset_reuses_its_id_and_a_definitive_one_clears_it() -> None:
    """``failed`` means the credit's fate is unknown, so the retry must repeat
    the SAME request — the vendor then answers ``already_redeemed`` instead of
    charging a second credit. Only a definitive outcome retires the id."""
    app = _PanelHost()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_reset_reports(accounts=1, extra=1))

        panel.action_reset()
        panel.action_confirm_reset()
        await pilot.pause()
        first = app.reset_requests[-1].redeem_request_id
        panel.show_reset_result(
            ResetConsumeResult(outcome="failed"), identity="account0@example.com"
        )
        assert panel._reset_state == "result"
        assert panel._pending_redeem == {"account0@example.com": first}

        panel.cancel_reset()
        panel.action_reset()
        panel.action_confirm_reset()
        await pilot.pause()
        assert app.reset_requests[-1].redeem_request_id == first

        panel.show_reset_result(
            ResetConsumeResult(outcome="already_redeemed"), identity="account0@example.com"
        )
        assert panel._pending_redeem == {}

        panel.cancel_reset()
        panel.action_reset()
        panel.action_confirm_reset()
        await pilot.pause()
        assert app.reset_requests[-1].redeem_request_id != first


@pytest.mark.asyncio
async def test_escape_cancels_the_band_without_closing_the_card() -> None:
    app = _PanelHost()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_reset_reports(accounts=2, extra=2))
        panel.action_reset()
        assert panel._reset_state == "choose"
        panel.action_dismiss()
        assert panel._reset_state is None
        assert panel.is_open
        panel.action_dismiss()
        assert not panel.is_open


@pytest.mark.parametrize(
    ("outcome", "windows", "copy"),
    [
        ("reset", 2, "Reset applied for account0@example.com — 2 windows cleared"),
        ("reset", 1, "Reset applied for account0@example.com — 1 window cleared"),
        # `=0` is a legitimate success whose window list was empty: "0 windows
        # cleared" next to "uses 1 of 2 credits" read as a wasted spend (R6/U7).
        ("reset", 0, "Reset applied for account0@example.com — no window needed clearing"),
        ("nothing_to_reset", 0, "No window is at its limit — nothing to reset"),
        ("no_credit", 0, "No reset credits left for account0@example.com"),
        ("already_redeemed", 0, "That reset for account0@example.com was already applied"),
        ("failed", 0, "Reset not confirmed for account0@example.com"),
    ],
)
@pytest.mark.asyncio
async def test_each_outcome_states_its_own_truth(outcome, windows, copy) -> None:
    """Every receipt NAMES the account it is about, and ``failed`` is the one that
    must not overclaim: it says the reset could not be confirmed and points at the
    key that fetches the truth, rather than implying the credit survived."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.show_reset_result(
            ResetConsumeResult(outcome=outcome, windows_reset=windows),
            identity="account0@example.com",
        )
        rows = "\n".join(panel.render_lines_for_test())
    assert panel._reset_state == "result"
    assert copy in rows, rows
    if outcome == "failed":
        assert "press r to re-check" in rows, rows


@pytest.mark.asyncio
async def test_a_confirmed_reset_runs_once_and_forces_one_refresh() -> None:
    """The real path, through real keystrokes on the REAL app: ``x`` opens the
    confirmation, ``esc`` leaves it without closing the card, ``enter`` spends
    the credit exactly once, and the answer is confirmed by the same forced
    fetch ``r`` performs rather than by repainting the pre-spend cache row."""
    from tests.unit.tui.test_app_pilot import (
        FakeProviderController,
        FakeSession,
        _factory,
        _run_usage_command,
    )

    calls: list[tuple[str, str, str]] = []

    class _ResetController(FakeProviderController):
        async def consume_usage_reset(
            self, provider, identity, redeem_request_id, credential_ref=None
        ):
            calls.append((provider, identity, redeem_request_id))
            return ResetConsumeResult(outcome="reset", windows_reset=2)

    ctrl = _ResetController()
    ctrl.usage_reports = _reset_reports(accounts=1, extra=2)
    app = OperatorApp(lambda: _factory(FakeSession()), provider_controller=ctrl)
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await _run_usage_command(pilot, app)
        panel = app.query_one(UsagePanel)
        before = len(ctrl.usage_calls)

        await pilot.press("x")
        await pilot.pause()
        assert panel._reset_state == "confirm", panel.render_lines_for_test()

        await pilot.press("escape")
        await pilot.pause()
        assert panel._reset_state is None
        assert panel.is_open and panel.has_reports

        await pilot.press("x")
        await pilot.pause()
        await pilot.press("enter")
        for _ in range(10):
            await pilot.pause()
        rows = "\n".join(panel.render_lines_for_test())
        assert panel.is_open
        assert len(calls) == 1, calls
        assert len(ctrl.usage_calls) == before + 1, ctrl.usage_calls
    assert "Reset applied for account0@example.com — 2 windows cleared" in rows, rows


def test_a_short_card_degrades_the_choose_band_rather_than_growing(monkeypatch) -> None:
    """The ladder from the design contract: candidate rows go down to one, the
    remainder row survives them (D5/U2), and the keys live in the footer. The
    title still states how many accounts CAN reset -- a card that lists fewer is
    short, not wrong -- and only the listed prefix is addressable, so a digit
    never names an account the band did not show."""
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=3, extra=0)
    panel.action_reset()
    assert panel._reset_state == "choose"
    monkeypatch.setattr(panel, "_band_room", lambda: 3)
    rows = [row.plain for row in panel._reset_band_rows()]
    assert rows[0] == "3 accounts can reset", rows
    assert rows[1].startswith("1. account0@example.com"), rows
    assert len(rows) == 3, rows
    # The remainder row survives (D5/U2): the title counts three, so the band
    # must account for the two it cannot list. The keys are in the footer.
    assert rows[-1] == "…and 2 more", rows
    assert panel._band_key_row().plain == "esc cancel · 1 choose", panel._band_key_row().plain
    listed, _ = panel._reset_choose_plan()
    assert [candidate.identity for candidate in listed] == ["account0@example.com"]
    panel.action_select_reset(2)
    assert panel._reset_state == "choose"


def test_a_late_result_timer_cannot_clear_a_band_opened_after_it() -> None:
    """The result band clears itself after six seconds, but a timer armed on one
    card must not reach into a band the reader opened afterwards — the window is
    exactly the one where somebody dismisses a result and presses `x` again."""
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=1, extra=1)
    panel.show_reset_result(ResetConsumeResult(outcome="reset", windows_reset=1))
    panel.cancel_reset()
    panel.action_reset()
    assert panel._reset_state == "confirm"
    panel._reset_result_expired()
    assert panel._reset_state == "confirm"


# -- review round 1: the band's footer takeover, its renderability floor, its
# -- click target, and what a refresh landing under it must do -----------------
def test_the_footer_is_the_bands_key_line_and_nothing_else() -> None:
    """D4/U5: one line claims each key.

    The panel's own receipts contradicted the band one row above it (`esc close`
    next to `esc cancel`), and `x reset` there *cancelled* the reset question
    instead of opening one. The band's keys move into the footer row the card
    already reserves, so the takeover costs no height.
    """
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=2, extra=1)
    assert "esc close" in panel._hint_row(False).plain

    panel.action_reset()
    assert panel._reset_state == "choose"
    assert panel._hint_row(False).plain == "esc cancel · 1-2 choose"

    panel.action_select_reset(1)
    assert panel._reset_state == "confirm"
    assert panel._hint_row(False).plain == "esc cancel · enter reset"
    assert "x reset" not in panel._hint_row(False).plain

    panel.action_confirm_reset()
    assert panel._reset_state == "busy"
    # The band's own row carries the in-flight sentence; a second copy here is
    # the duplication the takeover exists to remove.
    assert panel._hint_row(False).plain == ""

    panel.show_reset_result(ResetConsumeResult(outcome="reset", windows_reset=1), identity="a")
    assert panel._hint_row(False).plain == "esc dismiss"

    panel.show_reset_result(ResetConsumeResult(outcome="failed"), identity="a")
    assert panel._hint_row(False).plain == "esc dismiss · r re-check"


def test_escape_leaves_the_busy_band_and_keeps_the_pending_id() -> None:
    """R3: a band the card painted must be dismissable whatever state it is in.

    Refusing `esc` from `busy` left every key inert and only quitting the app
    recovered it; the request is already on the wire either way, and the id --
    which is what makes a retry safe -- is not the band's to forget.
    """
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=1, extra=1)
    panel.action_reset()
    panel.action_confirm_reset()
    pending = dict(panel._pending_redeem)
    assert panel._reset_state == "busy"
    assert pending

    panel.cancel_reset()

    assert panel._reset_state is None
    assert panel._pending_redeem == pending


def test_a_band_that_cannot_paint_its_rows_is_not_armed(monkeypatch) -> None:
    """R4/U1: an irreversible spend must never be one `enter` away from a card
    that looks idle."""
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=1, extra=1)
    monkeypatch.setattr(panel, "_band_room", lambda: 1)

    panel.action_reset()

    assert panel._reset_state is None
    panel.action_confirm_reset()
    assert panel._reset_state is None


def test_confirm_refuses_when_the_question_is_no_longer_painted(monkeypatch) -> None:
    """A resize between the question and the key that answers it is the realistic
    route: the state stays `confirm` while the band loses its rows."""
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=1, extra=1)
    panel.action_reset()
    assert panel._reset_state == "confirm"
    monkeypatch.setattr(panel, "_band_room", lambda: 0)

    panel.action_confirm_reset()

    assert panel._reset_state is None


@pytest.mark.asyncio
async def test_a_resize_repaint_cancels_a_band_it_took_the_rows_from(monkeypatch) -> None:
    """The guard lives in `_repaint`, so EVERY path that re-measures -- resize,
    sync_layout, a taller dock -- drops the question instead of painting a
    partial one."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.action_reset()
        assert panel._reset_state == "confirm"
        assert panel._reset_band_rows()
        monkeypatch.setattr(panel, "_band_room", lambda: 0)
        panel._repaint()
    assert panel._reset_state is None


@pytest.mark.asyncio
async def test_the_footer_never_advertises_a_reset_the_card_cannot_ask_about(monkeypatch) -> None:
    """F: `x` is only advertised when pressing it would show the question."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=2, extra=2))
        assert "x reset" in panel.render_lines_for_test()[-1]
        monkeypatch.setattr(panel, "_band_room", lambda: 0)
        row = panel.render_lines_for_test()[-1]
    assert "x reset" not in row, row


@pytest.mark.parametrize("cols", [80, 120])
@pytest.mark.parametrize("rows", list(range(12, 26)))
@pytest.mark.asyncio
async def test_every_height_either_shows_the_band_or_spends_nothing(cols, rows) -> None:
    """The UX height scan (12-25 rows at both widths): `x` may arm a question
    only where the card can paint it, so `enter` can never emit a spend for a
    confirmation that is not on screen -- and no height silently swallows the
    band while leaving `enter` live."""
    app = _PanelHost()
    async with app.run_test(size=(cols, rows)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_reset_reports(accounts=2, extra=3))
        await pilot.pause()
        panel.action_reset()
        painted = panel._reset_band_rows()
        if panel._reset_state is None:
            assert painted == [], (cols, rows, painted)
            assert "x reset" not in panel.render_lines_for_test()[-1]
        else:
            assert painted, (cols, rows, panel._reset_state)
            # A painted band states the account it would spend on.
            assert any("reset" in row for row in (r.plain for r in painted)), (cols, rows)
        panel.action_confirm_reset()
        for _ in range(3):
            await pilot.pause()
        if app.reset_requests:
            # Whatever was emitted came from a question that was on screen.
            assert painted, (cols, rows)


@pytest.mark.asyncio
async def test_a_narrow_choose_band_accounts_for_every_account_it_counts(monkeypatch) -> None:
    """D5/U2: at 60x20 the real app measures three band rows, and the band then
    said "5 accounts can reset", listed ONE, and accounted for the other four
    nowhere -- digits 2-5 were inert and nothing said why. The remainder row now
    outranks another candidate row, and the footer numbers exactly what is
    listed, so the band never claims an account it does not account for."""
    async with _panel_app(size=(60, 20)) as panel:
        panel.show_reports(_reset_reports(accounts=5, extra=0))
        panel.action_reset()
        assert panel._reset_state == "choose"
        monkeypatch.setattr(panel, "_band_room", lambda: 3)
        rows = [row.plain for row in panel._reset_band_rows()]
        shown, more = panel._reset_choose_plan()
        assert rows[0] == "5 accounts can reset", rows
        assert rows[-1] == "…and 4 more", rows
        assert len(rows) == 3, rows
        assert len(shown) == 1
        assert more == 4
        assert panel._band_key_row().plain == "esc cancel · 1 choose"
        # Every listed index selects the account it numbers; every unlisted one
        # is inert rather than selecting something the band never showed.
        panel.action_select_reset(1)
        assert panel._reset_state == "confirm"
        assert panel._reset_account is not None
        assert panel._reset_account.identity == shown[0].identity
        panel.cancel_reset()
        for index in (2, 3, 4, 5):
            # `x` toggles: with the band already up it cancels, so each probe
            # opens it fresh (that is the keyboard contract, not a workaround).
            panel.cancel_reset()
            panel.action_reset()
            assert panel._reset_state == "choose"
            panel.action_select_reset(index)
            assert panel._reset_state == "choose", index


@pytest.mark.asyncio
async def test_a_refresh_that_removes_the_credit_withdraws_the_question() -> None:
    """U4: the confirmation said "Uses 1 of 2 reset credits" while the heading
    beneath it had lost its chip, and `enter` spent against an intent the panel
    already knew was stale."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.action_reset()
        assert panel._reset_state == "confirm"
        panel.show_reports([_reset_report("account0@example.com", 0)] + _many_reports(2))
        rows = "\n".join(panel.render_lines_for_test())
    assert panel._reset_state == "result"
    assert "Reset credits changed for account0@example.com — nothing was spent" in rows, rows


@pytest.mark.asyncio
async def test_a_refresh_that_keeps_the_credit_updates_the_question() -> None:
    """The other half of U4: the band must not keep stating a count the heading
    contradicts, so a surviving candidate is re-resolved with its new count."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.action_reset()
        panel.show_reports([_reset_report("account0@example.com", 1)] + _many_reports(2))
        band = "\n".join(row.plain for row in panel._reset_band_rows())
    assert panel._reset_state == "confirm"
    assert "Uses your last reset credit" in band, band
    assert "Uses 1 of 2 reset credits" not in band, band


@pytest.mark.asyncio
async def test_a_refresh_that_only_stamps_a_ref_keeps_the_question() -> None:
    """R10: a report decoded from a cache row written before ``credential_ref``
    existed resolves by its LABEL; the refetch re-keys the same account by its
    ref. The credits did not move, so withdrawing the band with "credits
    changed -- nothing was spent" told the reader something untrue. The count,
    not the key, is what a change to a credit is."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports([_reset_report("me@corp.com", 2)] + _many_reports(2))
        panel.action_reset()
        panel.action_select_reset(1)
        assert panel._reset_state == "confirm"
        assert panel._reset_account is not None
        assert panel._reset_account.key == "me@corp.com"
        stamped = _reset_report("me@corp.com", 2)
        stamped.credential_ref = "row-a"
        panel.show_reports([stamped] + _many_reports(2))
        band = "\n".join(row.plain for row in panel._reset_band_rows())
        # The band is still the question, now resolving by the new ref.
        assert panel._reset_state == "confirm"
        assert "nothing was spent" not in band, band
        assert panel._reset_account is not None
        assert panel._reset_account.key == "row-a"
        # The row vanishing still withdraws the question: the fallback adopts a
        # surviving account, it does not keep one alive.
        panel.show_reports([_reset_report("me@corp.com", 0)] + _many_reports(2))
    assert panel._reset_state == "result"
    assert "credits changed" in "\n".join(panel.render_lines_for_test())


@pytest.mark.asyncio
async def test_a_refresh_mid_choose_band_withdraws_it_too() -> None:
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=2, extra=2))
        panel.action_reset()
        assert panel._reset_state == "choose"
        panel.show_reports([_reset_report("account1@example.com", 2)] + _many_reports(2))
    assert panel._reset_state == "result"


@pytest.mark.asyncio
async def test_r_refetches_without_erasing_an_unknown_outcome_receipt() -> None:
    """D3/U3 + U10: the failure copy names `r`, so the first press must refetch --
    but the receipt, which is the only record that a credit may have gone, stays
    until the refresh actually LANDS. Cancelling here replaced it with the
    generic "refresh failed" note when the re-check itself failed."""
    app = _PanelHost()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.show_reset_result(ResetConsumeResult(outcome="failed"), identity="a")
        await pilot.press("r")
        await pilot.pause()
        assert panel._reset_state == "result"
        assert panel._reset_failed is True
        # A refresh that arrives is the truth the receipt was waiting for.
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        assert panel._reset_state is None
    assert len(app.refresh_requests) == 1


@pytest.mark.asyncio
async def test_r_still_drops_a_definitive_receipt_immediately() -> None:
    """Only the UNKNOWN outcome needs the refresh's permission: a spent or
    refused receipt has nothing left to remember."""
    app = _PanelHost()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.show_reset_result(ResetConsumeResult(outcome="reset", windows_reset=1), identity="a")
        await pilot.press("r")
        await pilot.pause()
    assert panel._reset_state is None
    assert len(app.refresh_requests) == 1


@pytest.mark.asyncio
async def test_an_unknown_outcome_outlives_its_timer_and_clears_on_a_refresh() -> None:
    """D8/U9: the `failed` receipt is the only record of a possible spend, so it
    does not self-erase six seconds later -- a SUCCESSFUL refresh is what tells
    the truth it was waiting for."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.show_reset_result(
            ResetConsumeResult(outcome="failed"), identity="account0@example.com"
        )
        assert panel._reset_failed is True
        # No timer was ARMED for it, which is the guarantee: nothing in the card
        # can make an unknown outcome disappear on its own.
        assert panel._reset_timer is None
        assert panel._reset_state == "result"
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        assert panel._reset_state is None
        # A definitive outcome keeps its six-second courtesy timer.
        panel.show_reset_result(
            ResetConsumeResult(outcome="reset", windows_reset=1), identity="account0@example.com"
        )
        assert panel._reset_timer is not None


def test_two_logins_sharing_a_label_get_distinct_ids_and_a_numbered_question() -> None:
    """R2 at the surface: two reports carrying one label are two accounts. The
    chooser lists both, the pending id is filed per credential ref (so a retry
    cannot repeat the wrong account's request), and the confirmation says WHICH
    of the two it would spend on."""
    first = _reset_report("me@corp.com", 2)
    first.credential_ref = "acct-1"
    second = _reset_report("me@corp.com", 2)
    second.credential_ref = "acct-2"

    panel = UsagePanel()
    panel._reports = [first, second]
    panel.action_reset()
    assert panel._reset_state == "choose"

    panel.action_select_reset(2)
    assert panel._reset_state == "confirm"
    assert panel._reset_account is not None
    assert panel._reset_account.key == "acct-2"
    assert panel._reset_title(panel._reset_account) == ("Reset usage for me@corp.com · account 2?")

    panel.action_confirm_reset()
    assert panel._reset_state == "busy"
    assert set(panel._pending_redeem) == {"acct-2"}, panel._pending_redeem
    assert panel._reset_account is not None
    assert panel._reset_account.key == "acct-2"


def test_a_report_without_a_ref_falls_back_to_its_label() -> None:
    """Old cache rows carry no ref, so the label is the only handle -- and the
    controller refuses rather than guessing when it names two logins."""
    legacy = _reset_report("me@corp.com", 2)
    panel = UsagePanel()
    panel._reports = [legacy]
    panel.action_reset()
    assert panel._reset_state == "confirm"
    assert panel._reset_account is not None
    assert panel._reset_account.key == "me@corp.com"
    assert panel._reset_title(panel._reset_account) == "Reset usage for me@corp.com?"


@pytest.mark.asyncio
async def test_a_click_on_the_chip_asks_about_that_account() -> None:
    """D1: the accent chip is a real target, not a second number. It opens THAT
    account's confirmation directly -- the click already named it."""
    app = _PanelHost()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_reset_reports(accounts=2, extra=2))
        await pilot.pause()
        hits = [hit for hit in panel._chip_hits if hit[3] == "account1@example.com"]
        assert hits, panel._chip_hits
        row, start, end, _key = hits[0]
        await pilot.click(UsagePanel, offset=(start + 1, row))
        await pilot.pause()
        assert panel._reset_state == "confirm", panel.render_lines_for_test()
        assert panel._reset_account is not None
        assert panel._reset_account.identity == "account1@example.com"
        # A press elsewhere in the card is not a chip.
        panel.cancel_reset()
        await pilot.click(UsagePanel, offset=(0, 0))
        await pilot.pause()
        assert panel._reset_state is None


def test_the_chip_sheds_its_noun_rather_than_being_cut_in_half() -> None:
    """D6/U6: `[2…` states neither the number nor the noun. The heading yields
    its cells instead, and past that the chip is absent rather than partial."""
    long_identity = "damian.tran.with.a.long.alias@gominerva.com"
    # 20 cells: the noun no longer fits beside a heading worth reading, so the
    # datum keeps its place and the label goes.
    at_20 = _lines([_reset_report(long_identity, 2)], width=20)[0]
    assert at_20.endswith("[2]"), at_20
    # 15: not even the datum fits beside that heading, so the chip is absent
    # rather than cut.
    at_15 = _lines([_reset_report(long_identity, 2)], width=15)
    assert "[" not in at_15[0], at_15[0]
    assert max(cell_len(line) for line in at_15) <= 15, at_15
    # Wide enough, the noun survives.
    wide = _lines([_reset_report("d@example.com", 2)], width=60)[0]
    assert wide.endswith("[2 resets]"), wide


# -- wave 3: QA round 1 (Q1, Q3, R7, R8) and the carried minors ---------------


def test_two_logins_sharing_an_email_each_keep_their_own_spend_target() -> None:
    """Q1: the panel's half of the fix. Two reports behind one label, each with
    its OWN ref, stay two spendable accounts -- and the refs differ, so neither
    chip can spend on the row the other one names."""
    first = _reset_report("twin@example.com", 1)
    first.credential_ref = "row-a"
    second = _reset_report("twin@example.com", 4)
    second.credential_ref = "row-b"
    panel = UsagePanel()
    panel._reports = [first, second]

    keys = [candidate.key for candidate in reset_candidates(panel._reports)]
    assert keys == ["row-a", "row-b"], keys
    lines = _lines([first, second])
    assert "[1 reset]" in lines[0], lines[0]
    assert "[4 resets]" in lines[4], lines


def test_a_ref_shared_by_two_rows_offers_neither_a_chip_nor_x() -> None:
    """Q1's backstop: a ref that names more than one row cannot aim a spend at
    the row whose numbers are shown, so the report is a plain count. Two chips
    spending on one login is the defect; no chip at all is the safe answer."""
    first = _reset_report("twin@example.com", 1)
    first.credential_ref = "row-a"
    second = _reset_report("twin@example.com", 4)
    second.credential_ref = "row-a"
    panel = UsagePanel()
    panel._reports = [first, second]

    assert reset_candidates(panel._reports) == []
    rows = panel.render_lines_for_test()
    assert "resets]" not in "\n".join(rows), rows
    assert "x reset" not in rows[-1], rows[-1]
    panel.action_reset()
    assert panel._reset_state is None


def test_a_refusal_that_never_reached_the_wire_says_nothing_was_spent() -> None:
    """Q3: a refusal decided before the request was built is not an unknown
    outcome. Its receipt says the certain thing, and it is NOT the persistent
    one -- there is no credit whose fate needs watching."""
    panel = UsagePanel()
    panel._reset_state = "busy"
    panel.show_reset_result(
        ResetConsumeResult(outcome="failed", detail="ambiguous login", refused=True),
        identity="twin@example.com",
    )

    band = " ".join(row.plain for row in panel._reset_band_rows())
    assert "nothing was spent" in band, band
    assert "press r" not in band, band
    # Not the persistent receipt: this one may self-expire like any definitive
    # outcome (the timer is armed on mount, see show_reset_result).
    assert panel._reset_failed is False
    # And the key line offers only the dismissal: nothing to re-check.
    assert "re-check" not in panel._band_key_row().plain


def test_an_unknown_outcome_keeps_the_copy_that_implies_a_possible_spend() -> None:
    """Q3's other half: a transport refusal DID reach the wire, so it keeps the
    unknown-outcome sentence and the persistence that goes with it."""
    panel = UsagePanel()
    panel.show_reset_result(
        ResetConsumeResult(outcome="failed", detail="HTTP 500"), identity="me@example.com"
    )
    band = " ".join(row.plain for row in panel._reset_band_rows())
    assert "press r" in band, band
    assert "nothing was spent" not in band, band
    assert panel._reset_failed is True


def test_only_esc_dismisses_the_unknown_outcome_receipt() -> None:
    """U11: `↓` is the natural next key when the receipt says to check your
    limits, and it used to erase the only record of a possible spend. Scrolling
    now happens UNDER the receipt; `x` and the digits leave it alone too."""
    panel = UsagePanel()
    panel._reports = _reset_reports(accounts=1, extra=3)
    panel.show_reset_result(ResetConsumeResult(outcome="failed"), identity="account0@x")
    assert panel._reset_state == "result"

    panel.action_scroll_rows(1)
    assert panel._reset_state == "result"
    panel.action_reset()
    assert panel._reset_state == "result"
    panel.action_select_reset(1)
    assert panel._reset_state == "result"
    panel.action_confirm_reset()
    assert panel._reset_state == "result"

    panel.action_dismiss()
    assert panel._reset_state is None


@pytest.mark.asyncio
async def test_a_resize_keeps_the_unknown_outcome_receipt(monkeypatch) -> None:
    """R8: `_repaint` cancels a band a shrink has taken the rows from -- but a
    receipt is not a question. Erasing the record of a possible spend because
    the terminal got shorter is the one loss the user cannot undo."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.show_reset_result(ResetConsumeResult(outcome="failed"), identity="a@x")
        monkeypatch.setattr(panel, "_band_room", lambda: 0)
        panel._repaint()
    assert panel._reset_state == "result"
    assert panel._reset_failed is True


@pytest.mark.asyncio
async def test_escaping_busy_keeps_an_in_flight_marker_and_refuses_a_second_spend() -> None:
    """U12: after `esc` from busy the request is still on the wire. The card
    says so in one quiet row, withholds `x` -- and re-arming cannot send the
    same spend twice (a second `exclusive` worker would cancel the first)."""
    app = _PanelHost()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.action_reset()
        panel.action_confirm_reset()
        await pilot.pause()
        assert panel._reset_state == "busy"

        await pilot.press("escape")
        await pilot.pause()
        assert panel._reset_state is None
        # Still only the band left: a card with band room is not closed by Esc.
        assert app.dismissals == []
        rows = panel.render_lines_for_test()
        assert "Resetting usage for account0@example.com" in "\n".join(rows), rows
        assert "x reset" not in rows[-1], rows[-1]

        panel.action_reset()
        panel.action_confirm_reset()
        await pilot.pause()
        assert panel._reset_state is None
        assert len(app.reset_requests) == 1

        # The outcome lands: the marker goes, and the card is ordinary again.
        panel.show_reset_result(
            ResetConsumeResult(outcome="reset", windows_reset=1), identity="a@x"
        )
        rows = panel.render_lines_for_test()
        assert "Resetting usage for" not in "\n".join(rows), rows
        assert panel._reset_inflight is None


@pytest.mark.asyncio
async def test_escaping_a_band_that_cannot_paint_closes_the_card(monkeypatch) -> None:
    """R13: with no band room, `busy` swallows every other key while nothing is
    painted. Esc already left the band (R3) -- but on a card that shows no band,
    leaving a thing nobody can see is indistinguishable from a dead key, so it
    closes the card instead. (With room, Esc still only leaves the band: see
    ``test_escaping_busy_keeps_an_in_flight_marker_and_refuses_a_second_spend``.)
    """
    app = _PanelHost()
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.action_reset()
        panel.action_confirm_reset()
        await pilot.pause()
        assert panel._reset_state == "busy"
        monkeypatch.setattr(panel, "_band_room", lambda: 0)
        panel._repaint()
        await pilot.pause()
        # The state a resize leaves behind: still `busy`, nothing painted.
        assert panel._reset_state == "busy"
        assert panel._reset_band_rows() == []
        await pilot.press("escape")
        await pilot.pause()
    assert len(app.dismissals) == 1
    assert panel._reset_state is None


@pytest.mark.asyncio
async def test_below_the_band_floor_the_chip_is_not_drawn(monkeypatch) -> None:
    """U13: the footer already withheld `x` here, leaving the chip as the one
    control styled as clickable that did nothing. Both now go together."""
    async with _panel_app(size=(120, 30)) as panel:
        panel.show_reports(_reset_reports(accounts=2, extra=2))
        assert "[2 resets]" in "\n".join(panel.render_lines_for_test())
        monkeypatch.setattr(panel, "_band_room", lambda: 1)
        rows = panel.render_lines_for_test()
    assert "resets]" not in "\n".join(rows), rows
    assert "x reset" not in rows[-1], rows[-1]


@pytest.mark.asyncio
async def test_the_band_key_line_is_not_painted_as_decoration() -> None:
    """D13: while a band is up its key line IS the recovery path (the receipt's
    `press r to re-check` is ellipsised away at 60 cols). `faint` verbs measured
    1.49:1 -- decoration weight for the one instruction a spend depends on."""
    async with _panel_app(size=(60, 20)) as panel:
        panel.show_reports(_reset_reports(accounts=1, extra=2))
        panel.show_reset_result(ResetConsumeResult(outcome="failed"), identity="a@x")
        row = panel._band_key_row()
    faint = _ink(Style(color=theme_mod.semantic_color("faint")))
    for span in row.spans:
        text = row.plain[span.start : span.end]
        if not text.strip(" ·"):  # the separators are punctuation, not verbs
            continue
        assert _ink(span.style) != faint, text
    assert row.plain


@pytest.mark.parametrize("width", [60, 70, 80])
def test_the_reset_chip_never_spends_the_binding_window(width: int) -> None:
    """D12: the heading exists to answer "which window binds". A chip that only
    fits by truncating the row takes that number instead of the noun -- so the
    short `[N]` spelling is preferred whenever the long one would truncate."""
    header = _lines([_reset_report("account0@example.com", 2)], width=width)[0]
    assert "5 hour 4%" in header, header
    assert "[" in header, header  # a chip is still offered at every width here


def test_a_retry_reuses_the_id_filed_under_the_label_once_the_ref_appears() -> None:
    """R7: the first attempt came from a cache row that carried no ref, so its
    id was filed under the email link. The refetch added the ref; the retry must
    find that id and MOVE it, or the vendor sees a second id -- a second credit."""
    report = _reset_report("me@corp.com", 2)
    panel = UsagePanel()
    panel._reports = [report]

    panel.action_reset()
    panel.action_confirm_reset()
    first_id = panel._pending_redeem["me@corp.com"]
    panel.show_reset_result(ResetConsumeResult(outcome="failed"), identity="me@corp.com")
    panel.cancel_reset()

    # The refetch under the same panel adds the ref. The numbers are unchanged,
    # so the unknown outcome clears on the landed refresh.
    report.credential_ref = "acct-1"
    panel.show_reports([report])
    assert panel._reset_state is None

    panel.action_reset()
    assert panel._reset_account is not None
    assert panel._reset_account.key == "acct-1"
    panel.action_confirm_reset()

    assert panel._pending_redeem == {"acct-1": first_id}, panel._pending_redeem


def test_a_new_attempt_on_a_different_ref_still_mints_a_fresh_id() -> None:
    """R7's other direction: the fallback is keyed on the identity, so it must
    not hand one login's id to a different login that happens to share the email."""
    first = _reset_report("me@corp.com", 2)
    first.credential_ref = "acct-1"
    second = _reset_report("me@corp.com", 2)
    second.credential_ref = "acct-2"
    panel = UsagePanel()
    panel._reports = [first, second]

    panel.action_reset()
    panel.action_select_reset(1)
    panel.action_confirm_reset()
    first_id = panel._pending_redeem["acct-1"]
    panel.show_reset_result(ResetConsumeResult(outcome="failed"), identity="me@corp.com")
    panel.cancel_reset()

    panel.action_reset()
    panel.action_select_reset(2)
    panel.action_confirm_reset()
    assert panel._pending_redeem["acct-2"] != first_id
    assert panel._pending_redeem["acct-1"] == first_id


# -- short-viewport reachability (OpenRouter paid meters + details) ----------


def _openrouter_paid_report(meter_count: int = 3) -> UsageReport:
    """A paid OpenRouter block whose balance is first and splits sit underneath.

    `meter_count == 5` adds `Key limit` and `Workspace budget` so the oversized
    block holds five meters — more than a (56, 20) panel's three-row body can
    show at once.
    """
    limits = [
        UsageLimit(
            id="openrouter:balance",
            label="Credits balance",
            amount=UsageAmount(remaining=1816.60, unit="usd"),
            window="lifetime",
            status="ok",
            detail="1,000.00 USD purchased · 816.60 USD granted",
        ),
    ]
    if meter_count >= 5:
        limits.append(
            UsageLimit(
                id="openrouter:credits",
                label="Key limit",
                amount=UsageAmount(used=33.40, limit=100.0, remaining=66.60, unit="usd"),
                window="monthly",
            )
        )
    limits.extend(
        [
            UsageLimit(
                id="openrouter:spend",
                label="Key spend",
                amount=UsageAmount(used=33.40, unit="usd"),
                window="lifetime",
                detail="1.00 USD daily · 5.00 USD weekly · 33.40 USD monthly",
            ),
            UsageLimit(
                id="openrouter:total-spend",
                label="Total spend",
                amount=UsageAmount(used=33.40, unit="usd"),
                window="lifetime",
            ),
        ]
    )
    if meter_count >= 5:
        limits.append(
            UsageLimit(
                id="openrouter:effective-budget",
                label="Workspace budget",
                amount=UsageAmount(used=10.0, limit=50.0, remaining=40.0, unit="usd"),
                window="monthly",
            )
        )
    return UsageReport(provider="openrouter", limits=limits)


def _check_openrouter_frame(
    panel: UsagePanel,
    expected_rows: list[str],
    all_limit_ids: list[str],
) -> set[str]:
    """Assert one painted frame obeys detail, chrome and footer contracts.

    Returns the ids of report meters visible in this frame. `expected_rows` are
    each meter's full rendered text in `limits` order, so label-column ellipsis
    on narrow cards cannot confuse two meters with different values.
    """
    budget = panel._body_budget()
    body = panel._body()
    lines = panel.render_lines_for_test()
    first_row, _ = panel._body_region(budget)
    # `_window_content_rows` was just set by `_compose_rows` inside
    # `render_lines_for_test`, so its indices match `lines[first_row:]`.
    window_rows = list(panel._window_content_rows)
    assert lines[0].startswith("Usage"), lines
    assert "esc close" in lines[-1], lines[-1]
    assert len(window_rows) <= budget, (window_rows, budget)

    painted_window = lines[first_row : first_row + len(window_rows)]
    assert len(painted_window) == len(window_rows)
    for pos, painted in enumerate(painted_window):
        bidx = window_rows[pos]
        assert body.lines[bidx].plain.rstrip() in painted, (painted, body.lines[bidx].plain)
        if bidx in body.details:
            assert pos > 0 and window_rows[pos - 1] == bidx - 1, (
                panel.view_offset,
                bidx,
                window_rows,
                painted_window,
            )

    meter_ids = [limit.id for limit in panel._reports[0].limits]
    visible_ids = {
        meter_ids[i] for i, text in enumerate(expected_rows) if any(text in row for row in lines)
    }
    # Overflow is real scrollability: skeleton meters fitting in ``budget`` does
    # NOT mean the report is unscrollable when attached details still overflow
    # (D1). When ``max_offset == 0`` all meters and all details are on screen.
    overflow = panel._max_offset() > 0
    if not overflow:
        assert len(body.skeleton().lines) <= budget or not body.details
        painted_details = {i for i in window_rows if i in body.details}
        assert painted_details == set(body.details), (painted_details, body.details)
    position_rows = [row for row in lines if _MARKER.match(row)]
    if overflow:
        # Scroll is possible AND indicated whenever meters overflow.
        assert "↑↓ scroll" in lines[-1], lines[-1]
        assert len(position_rows) == 1, lines
        match = re.match(r"^showing (\d+) of (\d+)$", position_rows[0])
        assert match is not None, position_rows
        shown_end, total = int(match.group(1)), int(match.group(2))
        assert total == len(body.lines), (shown_end, total)
        if panel.view_offset == 0 and visible_ids != set(all_limit_ids):
            # At the top with meters still below, never claim all rows shown.
            assert shown_end < total, position_rows
    else:
        assert position_rows == [], lines
        assert "↑↓ scroll" not in lines[-1], lines[-1]
        assert visible_ids == set(all_limit_ids), (visible_ids, all_limit_ids)
    return visible_ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "meter_count"),
    [
        ((56, 20), 3),
        ((60, 20), 3),
        ((80, 23), 3),
        ((50, 20), 3),
        ((80, 23), 5),
        ((56, 20), 5),
        ((60, 20), 5),
    ],
)
async def test_short_viewport_shows_balance_first_and_reaches_every_openrouter_meter(
    size: tuple[int, int], meter_count: int
) -> None:
    """Short viewports must never trap an oversized OpenRouter block on its tail.

    Initial open shows `Credits balance` under its heading; Home → repeated Down
    (`action_scroll_rows(1)` and the real `down` key), PageDown and End together
    reach every meter, End clamps at `_max_offset()` and Home returns to offset 0
    with the balance back on screen. No frame strands a detail or lies in its
    footer, and the card never overlaps the editor dock.
    """
    now_ms = 1_700_000_000_000.0
    report = _openrouter_paid_report(meter_count)
    all_ids = [limit.id for limit in report.limits]
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        panel = app.query_one(UsagePanel)
        panel.set_clock(now_ms)
        panel.show_reports([report], now_ms=now_ms)
        panel.focus()
        for _ in range(3):
            await pilot.pause()

        body = panel._body()
        meter_lines = [
            line.plain.rstrip()
            for line in body.lines
            if line.plain.startswith((f"{MARK_KNOWN} ", f"{MARK_UNKNOWN} "))
        ]
        assert len(meter_lines) == len(all_ids)
        expected_rows = meter_lines
        budget = panel._body_budget()
        editor = app.query_one(Editor)

        def assert_dock_clear() -> None:
            assert not panel.region.overlaps(editor.region), (size, panel.region, editor.region)
            assert panel.region.bottom <= editor.region.y, (size, panel.region, editor.region)

        # 1. Initial open: heading + leading meters (Credits balance) at offset 0.
        assert panel.view_offset == 0
        init_rows = panel.render_lines_for_test()
        assert any("openrouter" in row for row in init_rows[: budget + 3]), init_rows
        if size != (50, 20):
            assert any("Credits balance" in row for row in init_rows), init_rows
        visible_init = _check_openrouter_frame(panel, expected_rows, all_ids)
        assert all_ids[0] in visible_init
        assert_dock_clear()
        painted_screen = "\n".join(strip.text for strip in app.screen._compositor.render_strips())
        assert "openrouter" in painted_screen, painted_screen

        # 2. Home -> repeated action_scroll_rows(1): monotonic, clamped, all meters.
        panel.action_scroll_home()
        await pilot.pause()
        assert panel.view_offset == 0
        offsets = [panel.view_offset]
        seen_action: set[str] = set()
        max_off = panel._max_offset()
        for _ in range(len(body.lines) + 10):
            seen_action.update(_check_openrouter_frame(panel, expected_rows, all_ids))
            before = panel.view_offset
            panel.action_scroll_rows(1)
            await pilot.pause()
            offsets.append(panel.view_offset)
            assert panel.view_offset >= before, (before, panel.view_offset)
            assert 0 <= panel.view_offset <= max_off
            if panel.view_offset == before:
                break
        assert offsets == sorted(offsets)
        assert offsets[-1] == max_off == panel._max_offset()
        assert seen_action == set(all_ids), (size, meter_count, seen_action, all_ids)
        if max_off > 0:
            assert len(set(offsets)) > 1

        # 3. End / Down stay clamped at the bottom and show the block's last meter.
        panel.action_scroll_end()
        await pilot.pause()
        assert panel.view_offset == panel._max_offset()
        bottom = panel.view_offset
        bottom_visible = _check_openrouter_frame(panel, expected_rows, all_ids)
        assert all_ids[-1] in bottom_visible, (bottom_visible, all_ids)
        thumb_total = panel._scrolling_rows(panel._body())
        foot_top, foot_len = panel._scrollbar_thumb(thumb_total, budget)
        assert foot_top + foot_len <= budget
        assert panel._offset_from_thumb_top(foot_top, thumb_total, budget) == bottom
        assert_dock_clear()
        for _ in range(4):
            panel.action_scroll_rows(1)
            assert panel.view_offset == bottom
        assert_dock_clear()

        # 4. Home restores offset 0 and the balance.
        panel.action_scroll_home()
        await pilot.pause()
        assert panel.view_offset == 0
        home_visible = _check_openrouter_frame(panel, expected_rows, all_ids)
        assert all_ids[0] in home_visible
        if size != (50, 20):
            assert any("Credits balance" in row for row in panel.render_lines_for_test())

        # 5. Keyboard path on the focused panel: down, End, Down, Home, PageDown.
        panel.focus()
        await pilot.pause()
        assert app.focused is panel
        await pilot.press("home")
        assert panel.view_offset == 0
        await pilot.press("down")
        await pilot.pause()
        if max_off > 0:
            assert 0 < panel.view_offset <= max_off
        seen_keys: set[str] = set()
        for _ in range(len(body.lines) + 10):
            seen_keys.update(_check_openrouter_frame(panel, expected_rows, all_ids))
            before = panel.view_offset
            await pilot.press("down")
            await pilot.pause()
            assert panel.view_offset >= before
            if panel.view_offset == before:
                break
        assert seen_keys == set(all_ids), (size, meter_count, seen_keys)
        await pilot.press("end")
        await pilot.pause()
        assert panel.view_offset == max_off
        for _ in range(3):
            await pilot.press("end")
            await pilot.press("down")
            await pilot.pause()
            assert panel.view_offset == max_off
        await pilot.press("home")
        await pilot.pause()
        assert panel.view_offset == 0
        seen_page: set[str] = set()
        for _ in range(len(body.lines) + 10):
            seen_page.update(_check_openrouter_frame(panel, expected_rows, all_ids))
            before = panel.view_offset
            await pilot.press("pagedown")
            await pilot.pause()
            assert panel.view_offset >= before
            if panel.view_offset == before:
                break
        assert seen_page == set(all_ids), (size, meter_count, seen_page)
        assert_dock_clear()
