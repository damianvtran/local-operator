"""Status band — segment formats, the one-row guarantee, and overflow order.

The band carries nine things the owner asked to see on a terminal that fits
maybe six of them, so two properties are load-bearing and both are asserted
here rather than eyeballed:

- **It is exactly one row at every width.** A band that wraps pushes the
  editor off screen.
- **It sheds segments in a decided order.** Truncation would clip whichever
  segment happened to be last; the ladder drops whole segments, cheapest
  loss first, and these tests pin WHICH one goes at each step.
"""

from __future__ import annotations

import math
import re
from typing import Any, NotRequired, TypedDict, cast

import pytest
from rich.cells import cell_len
from rich.style import Style
from textual.widgets import Static

from local_operator.compaction.thresholds import CompactionSettings, should_compact
from local_operator.tui import theme as theme_mod
from local_operator.tui.widgets.status_line import (
    _DROP_LADDER,
    _DROP_LADDER_ESTIMATE,
    _DROP_LADDER_QUIET,
    _DROP_LADDER_QUIET_ESTIMATE,
    _DROP_LADDER_QUIET_ESTIMATE_PARKED,
    _DROP_LADDER_QUIET_PARKED,
    _MIN_GROUP_GAP,
    _SEP_RIGHT,
    _SPINNER_FRAMES,
    _UNBOUNDED_RUNGS,
    AGENT_PROFILE_CELLS,
    ICON_AGENT_PROFILE,
    ICON_AGENTS,
    ICON_APPROVALS,
    ICON_CONTEXT,
    ICON_COST,
    ICON_CWD,
    ICON_DURATION,
    ICON_JOBS,
    ICON_LAST_RATE,
    ICON_MCP,
    ICON_MODEL,
    ICON_SAVER,
    ICON_TEAM,
    ICON_TUNNEL,
    NAME_CELLS,
    NAME_CELLS_FLOOR,
    McpStatus,
    StatusLine,
    _model_for_park,
    context_semantic_color,
    drop_ladder,
    format_agents,
    format_context_usage,
    format_cost,
    format_cwd,
    format_duration,
    format_mcp,
    format_model_label,
    format_tunnel,
    format_window,
    mcp_semantic,
    truncate_name,
)


class FakeDock:
    """The three things StatusLine asks of its widget (width, paint, timer).

    A real ``Static`` needs a running app before ``set_interval`` works, and
    these tests drive the streaming transitions that arm the spinner.
    """

    def __init__(self, width: int = 80) -> None:
        self.width = width
        self.painted = None
        #: The ``layout`` flag of the last paint. The band must never ask for
        #: a layout pass — its box is fixed by the sheet and the default would
        #: reflow the whole screen on every spinner frame.
        self.layout: bool = True
        self.intervals: list[tuple[float, object]] = []

    @property
    def size(self):  # noqa: ANN201 - mirrors textual's geometry duck type
        return type("Size", (), {"width": self.width})()

    def update(self, content=None, *, layout: bool = True) -> None:  # noqa: ANN001
        """Mirrors ``Static.update`` parameter for parameter.

        Not ``**kwargs``: a double that swallows anything stops standing for
        the thing it is named after, which is how this one missed ``layout``.
        """
        self.painted = content
        self.layout = layout

    def set_interval(self, interval: float, callback):  # noqa: ANN001, ANN201
        self.intervals.append((interval, callback))
        return type("Timer", (), {"stop": lambda self: None})()


def _dock(width: int = 80) -> Static:
    """FakeDock where StatusLine's declared ``Static`` is asked for."""
    return cast(Static, FakeDock(width))


class FakeClock:
    """A monotonic clock the test advances by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _full_band(width: int = 200) -> tuple[StatusLine, FakeClock]:
    """A band with EVERY segment populated — the worst case for one-row."""
    clock = FakeClock()
    status = StatusLine(_dock(width), clock=clock)
    status.update(
        model_label="openrouter/moonshotai/kimi-k2-thinking",
        effort="high",
        cwd="/Users/tester/work/local-operator",
        context_tokens=496_000,
        context_window=1_000_000,
        subagents=3,
        cost="$12.40",
        conversation_name="Status band enrichment",
    )
    # U2 note: the active-agent/team segments are DELIBERATELY not populated in
    # this shared fixture. They widen the worst case, and the many geometric
    # sweep tests below (name-flex, eviction floors) are calibrated to the
    # pre-U2 segment set; recalibrating all of them to carry two always-on
    # segments would be a broad, error-prone change to tests that are not about
    # U2. The identity segments are instead driven explicitly where they are
    # under test: the ladder-ORDER test sets them so their shed position is
    # pinned, and the dedicated U2 tests cover their rendering, cap, and live
    # attach/detach.
    status._active_seconds = 2461.0  # 41m1s
    return status, clock


# -- segment formats ---------------------------------------------------------


def test_context_usage_is_percent_over_abbreviated_window() -> None:
    assert format_context_usage(496_000, 1_000_000) == "49.6%/1M"
    assert format_context_usage(100_000, 200_000) == "50.0%/200k"
    assert format_context_usage(1_000, 128_000) == "0.8%/128k"


def test_context_usage_without_a_window_reports_raw_tokens() -> None:
    """No denominator means no percentage.

    The unknown reads as ``—``, the same glyph unknown cost (``$—``) and a
    credential-less provider already use, so one row never spells "unknown"
    two different ways.
    """
    assert format_context_usage(12_400, 0) == "12.4k/—"
    assert format_context_usage(900, -1) == "900/—"


def test_context_usage_is_empty_before_any_tokens_are_spent() -> None:
    assert format_context_usage(0, 1_000_000) == ""


def test_window_abbreviation_drops_a_trailing_zero_decimal() -> None:
    assert format_window(1_000_000) == "1M"
    assert format_window(1_500_000) == "1.5M"
    assert format_window(200_000) == "200k"
    assert format_window(128_000) == "128k"
    assert format_window(512) == "512"


def test_duration_drops_units_that_stop_carrying_information() -> None:
    assert format_duration(0) == "0s"
    assert format_duration(9) == "9s"
    assert format_duration(59.9) == "59s"
    assert format_duration(60) == "1m"
    assert format_duration(2461) == "41m1s"
    assert format_duration(3600) == "1h"
    assert format_duration(3725) == "1h2m"


def test_duration_switches_to_days_and_stays_six_cells_wide() -> None:
    """Callers RESERVE cells for this string, so its width is part of its
    contract — ``WorkingBlock._CLOCK_COL`` sizes a row against it rather than
    measuring what comes back.

    It used to end at ``{h}h{m}m`` with an unbounded hours field, so ``100h30m``
    was seven cells and pushed that row over the terminal (review round 15).
    A days branch is also simply the better reading at that magnitude, and the
    ``100d+`` cap is what makes the bound hold by construction instead of holding
    until someone finds a bigger number.
    """
    assert format_duration(86_400) == "1d"
    assert format_duration(86_400 + 3600 * 5) == "1d5h"
    assert format_duration(362_400) == "4d4h"
    assert format_duration(86_400 * 99 + 3600 * 23) == "99d23h"
    assert format_duration(86_400 * 100) == "100d+"
    assert format_duration(86_400 * 100_000) == "100d+"

    # The whole contract in one line: no input produces a seventh cell. Cover
    # every unit transition boundary explicitly plus a prime-strided sweep past
    # 100 days so every branch and cap is verified without 90k redundant calls.
    boundaries = (
        0,
        1,
        59,
        60,
        61,
        3_599,
        3_600,
        3_601,
        86_399,
        86_400,
        86_401,
        86_400 * 99 + 3_600 * 23,
        86_400 * 100 - 1,
        86_400 * 100,
        86_400 * 100 + 1,
    )
    assert max(cell_len(format_duration(s)) for s in boundaries) == 6
    assert max(cell_len(format_duration(s)) for s in range(0, 8_700_000, 997)) == 6
    # Negative and fractional inputs are not special-cased anywhere; they must
    # not be able to slip a wider string past the bound either.
    assert cell_len(format_duration(-1)) <= 6
    assert cell_len(format_duration(59.9)) <= 6


def test_agents_segment_is_empty_at_zero_and_pluralises() -> None:
    assert format_agents(0) == ""
    assert format_agents(-1) == ""
    assert format_agents(1) == "1 agent"
    assert format_agents(4) == "4 agents"


def test_cwd_is_home_relative_then_basename() -> None:
    from pathlib import Path

    inside = str(Path.home() / "work" / "local-operator")
    assert format_cwd(inside, short=False) == "~/work/local-operator"
    assert format_cwd(inside, short=True) == "local-operator"
    # Outside the home tree the absolute path is already the short form.
    assert format_cwd("/opt/thing", short=False) == "/opt/thing"
    assert format_cwd("/opt/thing", short=True) == "thing"


def test_an_unnamed_model_sheds_only_its_provider_prefixes() -> None:
    """The behaviour every model had before display names, and the one an
    aggregator id nobody has curated still gets: no name exists, so the selector
    is the honest rendering and ``short`` keeps its last path segment."""
    assert format_model_label("openrouter/moonshotai/kimi-k2", short=False) == (
        "openrouter/moonshotai/kimi-k2"
    )
    assert format_model_label("openrouter/moonshotai/kimi-k2", short=True) == "kimi-k2"
    assert format_model_label("ollama", short=True) == "ollama"


def test_a_named_model_renders_its_name_instead_of_its_selector() -> None:
    """The headline of the change, measured: 23 cells of selector become 13 of
    name, which is what makes room for the effort segment beside it."""
    assert format_model_label("anthropic/claude-opus-5", short=False) == "Claude Opus 5"
    assert cell_len("Claude Opus 5") < cell_len("anthropic/claude-opus-5")


def test_a_listing_name_reaches_the_band_for_a_model_no_registry_row_covers() -> None:
    """``name`` is the route by which a model the registry has not been taught
    about is named at all — the registry provably lags a direct provider's
    releases, and that is the case ``ModelSpec.display_name`` exists for."""
    assert (
        format_model_label("anthropic/claude-opus-6", short=False, name="Claude Opus 6")
        == "Claude Opus 6"
    )


def test_the_unknown_placeholder_does_not_reach_the_band() -> None:
    """The word the shared fallback is named, not a model. A nameless listing
    used to keep it and paint it on the band for every unshipped id."""
    assert format_model_label("xai/grok-4.20", short=False, name="Unknown") == "xai/grok-4.20"
    assert format_model_label("xai/grok-4.20", short=True, name="Unknown") == "grok-4.20"


def test_a_resold_model_keeps_its_selector_however_the_reseller_names_it() -> None:
    """Both shipped aggregators list the same models under the same names — 398 of
    ~400 in their real cached catalogues — so a reseller's name cannot say which
    route is answering, and the route is what differs in price and quota."""
    for provider in ("openrouter", "radient"):
        selector = f"{provider}/moonshotai/kimi-k2"
        assert (
            format_model_label(selector, short=False, name="MoonshotAI: Kimi K2 0711") == selector
        )


def test_the_band_refuses_a_name_another_model_already_answers_to() -> None:
    """A band printing a shared name could not say which model was replying, so
    the segment stays wide instead. Constructed rather than taken from the
    registry: the one shipped duplicate was a data defect and has been fixed, and
    a live listing renaming a model onto a sibling's name is how this reaches a
    user now."""
    borrowed = "Claude Opus 5"  # owned by anthropic/claude-opus-5
    assert format_model_label("openai/some-proxy-id", short=False, name=borrowed) == (
        "openai/some-proxy-id"
    )


def test_the_bands_name_is_the_string_the_picker_offered() -> None:
    """One model, one name.

    Crosses the real boundary rather than comparing the band to itself: the
    picker paints ``CatalogueEntry.label``, so the assertion reads that label off
    ``ProviderController.static_catalogue()`` and compares it to what this segment
    renders. Computing both sides from ``naming.model_label`` would have stayed
    green if either controller call site were changed to ``.compact``, which is
    precisely the disagreement the test is named for.
    """
    from local_operator.providers.controller import ProviderController

    # `static_catalogue` DOES read the store: it asks `usable_providers()` which
    # providers are connected, to annotate each row. Passing `None` used to
    # "work" only because that read raised `AttributeError` into a catch-all
    # that reported it as an unreadable store -- the same swallow that let a
    # cross-thread `ProgrammingError` masquerade as a designed degradation and
    # label every model connected (D18). With the catch narrowed to real store
    # failures, the None surfaces, so this supplies an empty store instead.
    #
    # An empty one is right for what is under test: the assertion is about the
    # LABEL each row carries, which no credential affects.
    class _NoCredentials:
        def list_credentials(self, provider=None, include_disabled=False):
            return []

    entries = ProviderController(auth_store=cast(Any, _NoCredentials())).static_catalogue()
    checked = 0
    for entry in entries:
        if entry.provider != "anthropic":
            continue
        band = format_model_label(entry.selector, short=False, name=entry.label)
        assert band == entry.label, f"{entry.selector}: band {band!r} != picker {entry.label!r}"
        checked += 1
    assert checked, "no anthropic rows in the static catalogue"


def test_cost_keeps_its_precision_ladder() -> None:
    assert format_cost(0.0021) == "$0.0021"
    assert format_cost(0.125) == "$0.125"
    assert format_cost(12.4) == "$12.40"


# -- the one-row guarantee ---------------------------------------------------


def test_band_is_one_row_at_every_width_with_all_segments_populated() -> None:
    """The regression this whole slice risks: nine segments wrapping to two
    rows on a narrow terminal, which pushes the editor off screen."""
    status, _clock = _full_band()
    for width in (20, 40, 60, 80, 120, 200):
        row = status.render_text(width)
        assert "\n" not in row.plain, width
        assert cell_len(row.plain) <= width, (width, row.plain)


def test_band_is_one_row_while_streaming_too() -> None:
    """The spinner is appended after the ladder has already fitted the row."""
    status, _clock = _full_band()
    status._streaming = True
    for width in (20, 40, 60, 80, 120, 200):
        row = status.render_text(width)
        assert "\n" not in row.plain, width
        assert cell_len(row.plain) <= width, (width, row.plain)


def test_the_model_segment_survives_a_terminal_far_too_narrow() -> None:
    """At any width the band still names the model, led by its icon.

    There is no brand glyph any more: `π` is omp's mark, not local-operator's,
    and a logo is the one thing on a status band that never tells the operator
    anything. The model icon leads instead, which is information.
    """
    status, _clock = _full_band()
    row = status.render_text(10)
    assert row.plain.startswith(ICON_MODEL)
    assert cell_len(row.plain) <= 10


# -- overflow priority -------------------------------------------------------


def test_the_session_name_outlives_the_counters_it_used_to_precede(monkeypatch) -> None:
    """The name is now the band's TRAILING segment, and it earns its place.

    It used to be the first rung on the ladder, on the reasoning that "the name
    is a label the user typed and already knows". Both halves of that stopped
    being true: the name is generated (or excerpted from the opening prompt),
    and it is the field an operator reads this corner for when four sessions are
    tiled — which is exactly when the terminal is narrow. So it now outlives the
    re-derivable duration and the two counters, and sheds only once nothing but
    live figures is left.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    status, _clock = _full_band()
    assert "Status band enrichment" in status.render_text(200).plain

    # Walk down to the first width that sheds it rather than computing it from
    # the 200-cell row. That row is PADDED to the full width (the right group is
    # edge-aligned), so its length is 200 whatever the content measures and
    # `len(row) - 1` says nothing about when the band overflows. The stub is
    # what is probed for: the ladder shortens the name before it drops it.
    for width in range(200, 4, -1):
        tight = status.render_text(width).plain
        if "Status band enric" not in tight:
            break
    else:  # pragma: no cover - the band always sheds something by width 5
        raise AssertionError("no width shed the conversation name")

    # The counters and the duration are already gone by the time the name is:
    # they are cheap to lose, and this band has stopped shedding the one field
    # that says which conversation it belongs to in order to keep them.
    assert "3 agents" not in tight
    assert "41m1s" not in tight
    # The live figures an operator acts on do outlive it, which is the half of
    # the old contract that was right.
    assert "49.6%/1M" in tight
    assert "$12.40" in tight

    # And there is a real band of widths where the name survives and the
    # counters do not — the whole point of the reorder, not just its rung order.
    kept = [
        width
        for width in range(60, 201)
        if "Status band enric" in status.render_text(width).plain
        and "3 agents" not in status.render_text(width).plain
    ]
    assert kept, "the name never outlived the subagent counter"


def test_segments_disappear_in_the_declared_ladder_order(monkeypatch) -> None:
    """Walk the width down and record the order segments leave the band.

    Asserted as a SEQUENCE rather than per-width thresholds: the thresholds
    move whenever a label's length changes, but the order is the contract.

    HOME is pinned because the cwd segment abbreviates through
    ``Path.home()``: under the suite's HOME isolation the fixture's
    ``/Users/tester/...`` path is outside the home tree and renders absolute,
    so the ``~/work/local-operator`` probe below would never match and the
    segment would look like it had been dropped at the very first width.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    status, _clock = _full_band()
    # U2: drive the two static-identity segments explicitly here (they are kept
    # out of the shared fixture — see `_full_band`) so their shed order is
    # pinned against the rest of the ladder.
    status.update(team="release-team", agent_profile="auditor")
    probes = {
        "subagents": "3 agents",
        "duration": "41m1s",
        "name-full": "Status band enrichment",
        "name-short": "Status band enric",
        "cost": "$12.40",
        "context": "49.6%/1M",
        "effort": "high",
        # U2: the two static-identity segments. Their names are chosen not to
        # collide with any other probe's needle ("auditor"/"release-team" appear
        # nowhere else on the band).
        "team": "release-team",
        "agent": "auditor",
        "cwd-full": "~/work/local-operator",
        "cwd-short": "local-operator",
        "model-full": "openrouter/moonshotai/kimi-k2-thinking",
        "model-short": "kimi-k2-thinking",
    }
    # Nothing may be missing before the walk starts, or its absence would be
    # recorded as a drop at width 200 and silently head the observed order.
    widest = status.render_text(200).plain
    assert [key for key, needle in probes.items() if needle not in widest] == []

    present = {key: True for key in probes}
    order: list[str] = []
    for width in range(200, 4, -1):
        plain = status.render_text(width).plain
        for key, needle in probes.items():
            if present[key] and needle not in plain:
                present[key] = False
                order.append(key)

    assert order == [
        "duration",  # re-derivable from the transcript
        "subagents",  # a counter, but not re-derivable without scrolling
        # Shortened to a stub, not dropped: the widest rung, so the cut recovers
        # more than any drop below it, and a stub still names the session.
        "name-full",
        "cwd-full",  # shortened to its basename, not dropped
        "model-full",  # shortened to the bare model id, not dropped
        "effort",  # a static setting: it does not change while they watch
        # U2: the two static-identity settings shed AFTER effort (kept longer)
        # because each names a persona/roster the user just deliberately
        # attached — higher-information than the effort word. team before agent:
        # the roster is the broader context and the profile is "who is replying
        # here", so the profile is the last static setting to go.
        "team",
        "agent",
        # Only now does the name go — one rung later than it used to sit in
        # ENTIRETY, and after everything above it has already been spent.
        "name-short",
        "cost",
        # The shortened cwd goes BEFORE the context number. By this rung it is a
        # basename — ~7 cells of "where am I" against ~9 cells of "how close is
        # compaction" — and the second is what predicts the operator's next move.
        "cwd-short",
        "context",  # the last number standing beside the model
        # The model label is never DROPPED; it survives to width 17, where the
        # irreducible-row path truncates it to `kimi-k2-t…` rather than leaving
        # a bare glyph on an empty strip.
        "model-short",
    ]


def test_shortening_keeps_the_segment_rather_than_dropping_it() -> None:
    """The two shorten steps are why cost and context survive as long as they
    do — assert the shortened forms actually appear, not just that the long
    forms vanished."""
    status, _clock = _full_band()
    row = status.render_text(60).plain
    assert "local-operator" in row
    assert "~/work/local-operator" not in row
    assert "kimi-k2-thinking" in row
    assert "openrouter/moonshotai/" not in row


# -- U2: active agent / team segments ----------------------------------------


def test_the_active_agent_and_team_segments_paint_with_their_glyphs() -> None:
    """Both static-identity segments render `icon name` on a wide band."""
    status, _clock = _full_band()
    status.update(team="release-team", agent_profile="auditor")
    row = status.render_text(200).plain
    assert f"{ICON_TEAM} release-team" in row
    assert f"{ICON_AGENT_PROFILE} auditor" in row


def test_the_identity_segments_are_absent_until_attached() -> None:
    """An unattached session shows neither segment, so its fit is unchanged.

    The two rungs are inert when their setting is unset: they occupy no cells,
    which is what keeps a session that never ran /agent or /team rendering
    exactly as it did before U2.
    """
    clock = FakeClock()
    status = StatusLine(_dock(200), clock=clock)
    status.update(model_label="test/model", cwd="/tmp", conversation_name="x")
    row = status.render_text(200).plain
    assert ICON_TEAM not in row
    assert ICON_AGENT_PROFILE not in row


def test_the_identity_segments_appear_and_clear_live() -> None:
    """attach -> re-attach -> detach flows through update() the way the app
    drives it: "" clears the segment, a new name replaces it."""
    clock = FakeClock()
    status = StatusLine(_dock(200), clock=clock)
    status.update(model_label="test/model", cwd="/tmp", conversation_name="x")

    status.update(agent_profile="auditor", team="release-team")
    row = status.render_text(200).plain
    assert f"{ICON_AGENT_PROFILE} auditor" in row
    assert f"{ICON_TEAM} release-team" in row

    # Re-attach a different profile: the segment changes, it does not stack.
    status.update(agent_profile="reviewer")
    row = status.render_text(200).plain
    assert "reviewer" in row
    assert "auditor" not in row

    # Detach both with the "" the app pushes on /agent clear and team detach.
    status.update(agent_profile="", team="")
    row = status.render_text(200).plain
    assert ICON_AGENT_PROFILE not in row
    assert ICON_TEAM not in row


def test_a_long_identity_name_is_capped_not_unbounded() -> None:
    """The name is a BOUNDED rung: a pathological profile name is truncated to
    :data:`AGENT_PROFILE_CELLS` rather than pushing the model label off the row.
    """
    clock = FakeClock()
    status = StatusLine(_dock(200), clock=clock)
    long_name = "x" * 80
    status.update(
        model_label="test/model",
        cwd="/tmp",
        conversation_name="x",
        agent_profile=long_name,
    )
    row = status.render_text(200).plain
    # The full 80-char name never reaches the band; the cap bounds the ink.
    assert long_name not in row
    assert "x" * AGENT_PROFILE_CELLS not in row  # truncation eats an ellipsis cell
    assert ICON_AGENT_PROFILE in row


def test_the_identity_rungs_are_bounded_and_present_in_every_ladder() -> None:
    """team/agent are on every ladder variant and neither is an unbounded rung.

    Being bounded is what lets them sit ahead of the numbers without risking the
    self-defeating tail cwd is barred from: a capped name always fits its floor.
    """
    for ladder in (
        _DROP_LADDER,
        _DROP_LADDER_QUIET,
        _DROP_LADDER_ESTIMATE,
        _DROP_LADDER_QUIET_ESTIMATE,
    ):
        assert "team" in ladder
        assert "agent" in ladder
        assert "team" not in _UNBOUNDED_RUNGS
        assert "agent" not in _UNBOUNDED_RUNGS
        # team sheds before agent (broader context goes first), and both shed
        # before the numbers an operator acts on.
        assert ladder.index("team") < ladder.index("agent")
        assert ladder.index("agent") < ladder.index("context")
        assert ladder.index("effort") < ladder.index("team")


# -- update() contract -------------------------------------------------------


def test_none_leaves_a_segment_unchanged() -> None:
    status, _clock = _full_band()
    status.update(cost=None, conversation_name=None, subagents=None)
    row = status.render_text(200).plain
    assert "$12.40" in row
    assert "Status band enrichment" in row
    assert "3 agents" in row


def test_zero_subagents_hides_the_segment_rather_than_showing_a_zero() -> None:
    status, _clock = _full_band()
    status.update(subagents=0)
    assert "agent" not in status.render_text(200).plain


def test_an_unknown_cost_renders_as_the_explicit_dash() -> None:
    """D20: the turn billed tokens but pricing is unknown. Absence would read
    as "free", which is the wrong lie."""
    status, _clock = _full_band()
    status.update(cost="$—")
    assert "$—" in status.render_text(200).plain


def test_an_empty_name_clears_the_segment() -> None:
    status, _clock = _full_band()
    status.update(conversation_name="")
    assert "Status band enrichment" not in status.render_text(200).plain


# -- duration is ACTIVE time -------------------------------------------------


def test_duration_accumulates_only_while_streaming() -> None:
    clock = FakeClock()
    status = StatusLine(_dock(200), clock=clock)
    status.update(model_label="p/m")

    status.update(streaming=True)
    clock.advance(30)
    status.update(streaming=False)
    clock.advance(3600)  # idle: a session left open has not been working
    status.update(streaming=True)
    clock.advance(45)
    status.update(streaming=False)

    assert "1m15s" in status.render_text(200).plain


def test_duration_ticks_live_during_a_turn() -> None:
    clock = FakeClock()
    status = StatusLine(_dock(200), clock=clock)
    status.update(streaming=True)
    clock.advance(9)
    assert "9s" in status.render_text(200).plain


def test_a_redundant_streaming_false_cannot_bank_the_same_interval_twice() -> None:
    """The prompt worker's ``finally`` repeats ``streaming=False`` after
    agent_end already sent it; double-banking would inflate every duration."""
    clock = FakeClock()
    status = StatusLine(_dock(200), clock=clock)
    status.update(streaming=True)
    clock.advance(10)
    status.update(streaming=False)
    clock.advance(10)
    status.update(streaming=False)
    assert "10s" in status.render_text(200).plain


def test_no_duration_segment_before_anything_has_run() -> None:
    clock = FakeClock()
    status = StatusLine(_dock(200), clock=clock)
    status.update(model_label="p/m", cwd="/tmp")
    assert "0s" not in status.render_text(200).plain


# -- accent budget and group seam --------------------------------------------


def _fills(row) -> dict[str, str]:
    """``{segment text: hex fill}`` for every styled span in a rendered row."""
    out: dict[str, str] = {}
    for span in row.spans:
        color = span.style.color if hasattr(span.style, "color") else None
        if color is not None and color.triplet is not None:
            out[row.plain[span.start : span.end]] = color.triplet.hex.lower()
    return out


def _to_lab(hex_color: str) -> tuple[float, float, float]:
    """sRGB hex → CIE L*a*b* (D65), the input CIEDE2000 needs."""
    value = hex_color.lstrip("#")
    rgb = [int(value[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    r, g, b = linear
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 216 / 24389 else (841 / 108) * t + 4 / 29

    fx, fy, fz = f(x), f(y), f(z)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def _delta_e_2000(first: str, second: str) -> float:
    """CIEDE2000 between two hex colours.

    The metric this codebase states its colour decisions in ("dE 3.06 is
    imperceptible", "the healthy lamp was 5.08 from the accent"), computed here
    so a colour assertion can defend the PERCEPTUAL gap rather than a palette
    name — a third green added to the ramp would slip past a name check.
    """
    l1, a1, b1 = _to_lab(first)
    l2, a2, b2 = _to_lab(second)
    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    c_bar = (c1 + c2) / 2
    g = 0.5 * (1 - math.sqrt(c_bar**7 / (c_bar**7 + 25**7))) if c_bar else 0.0
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360 if (a1p or b1) else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360 if (a2p or b2) else 0.0

    d_lp = l2 - l1
    d_cp = c2p - c1p
    if c1p * c2p == 0:
        d_hp = 0.0
    elif abs(h2p - h1p) <= 180:
        d_hp = h2p - h1p
    else:
        d_hp = h2p - h1p - 360 if h2p > h1p else h2p - h1p + 360
    d_hp = 2 * math.sqrt(c1p * c2p) * math.sin(math.radians(d_hp) / 2)

    l_bar = (l1 + l2) / 2
    c_barp = (c1p + c2p) / 2
    if c1p * c2p == 0:
        h_barp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        h_barp = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        h_barp = (h1p + h2p + 360) / 2
    else:
        h_barp = (h1p + h2p - 360) / 2

    t = (
        1
        - 0.17 * math.cos(math.radians(h_barp - 30))
        + 0.24 * math.cos(math.radians(2 * h_barp))
        + 0.32 * math.cos(math.radians(3 * h_barp + 6))
        - 0.20 * math.cos(math.radians(4 * h_barp - 63))
    )
    s_l = 1 + (0.015 * (l_bar - 50) ** 2) / math.sqrt(20 + (l_bar - 50) ** 2)
    s_c = 1 + 0.045 * c_barp
    s_h = 1 + 0.015 * c_barp * t
    r_t = (
        -2
        * math.sqrt(c_barp**7 / (c_barp**7 + 25**7))
        * math.sin(math.radians(60 * math.exp(-(((h_barp - 275) / 25) ** 2))))
    )
    return math.sqrt(
        (d_lp / s_l) ** 2
        + (d_cp / s_c) ** 2
        + (d_hp / s_h) ** 2
        + r_t * (d_cp / s_c) * (d_hp / s_h)
    )


def test_the_accent_marks_a_live_turn_not_the_brand_glyph() -> None:
    """The accent budget's whole point is that seeing green MEANS something.

    Painting the always-on brand glyph accent and the streaming spinner dim made
    the band render identically whether the agent was working or idle — the one
    row an operator glances at for liveness — while the tool card and the working
    line both put their running signal in accent.
    """
    accent = theme_mod.semantic_color("accent").lower()

    status, _clock = _full_band()
    idle = _fills(status.render_text(200))
    assert accent not in idle.values(), f"idle band must spend no accent: {idle}"

    status.update(streaming=True)
    live = _fills(status.render_text(200))
    greens = [text for text, hex_ in live.items() if hex_ == accent]
    assert greens, "a streaming band must show its running indicator in accent"
    # …and that green is the spinner, not the brand glyph.
    assert all(ICON_MODEL not in text for text in greens), greens


def test_the_two_groups_never_crowd_closer_than_their_own_separator() -> None:
    """`_compose` pads with `max(_MIN_GROUP_GAP, …)`, and the FIT TEST reserves
    the same gap. Testing only the composed length let a row 'fit' with the
    groups one cell apart — tighter than the 3-cell ` · ` inside each group — so
    a filesystem path abutted a percentage and the left/right architecture the
    band is built on dissolved into one run. Reachable by dragging a window one
    cell at ordinary widths.
    """
    status, _clock = _full_band()
    for width in range(200, 20, -1):
        plain = status.render_text(width).plain.rstrip()
        # The widest internal run of spaces IS the group seam.
        gaps = [len(m.group(0)) for m in re.finditer(r" {2,}", plain)]
        if not gaps:
            # Everything shed down to a single group; nothing to separate.
            continue
        assert max(gaps) >= _MIN_GROUP_GAP, f"width {width}: seam {max(gaps)} < {_MIN_GROUP_GAP}"


def test_the_connection_row_never_asks_for_more_cells_than_the_band(monkeypatch) -> None:
    """D1 on #1040: the connection row reserved a literal 3 for the group seam.

    ``_compose`` pads with ``max(_MIN_GROUP_GAP, …)`` — 4 cells — while this row
    cut the name to ``width - left - 3``, the width of the ` · ` separator that
    lives INSIDE a group. So the row it asked for came out exactly one cell
    wider than its own box, and Textual word-wraps the overflow: the last word
    of the conversation name moved onto a row the 1-row band cannot show, and
    the name painted short with no ellipsis. At the operator's own width
    (100x30, sidebar docked, band content 62) the failed row asked 63 and
    painted 55, and the name read ``Fix``.

    Pinned as ARITHMETIC rather than as pixels: the ask (``render_text``) must
    fit the budget, because a row that fits is never wrapped. The glyph-on
    variant is the one that tipped over — it spends the two cells the
    animation-off row does not — so both are swept, at the three widths the app
    actually docks a sidebar at as well as across the whole narrow range.

    Design round 1 on #1048 then found that the FIRST cut — an ellipsis-truncate
    of the ``Text`` — left a detached mark, because ``Text.truncate`` does not
    rstrip: at 80x24 the name painted as ``Fix sidebar reconnect …``. The row
    takes ``truncate_name`` now, the same word-boundary cut the ladder's own
    title uses, and the second half of this test is the property that bought:
    the mark only ever sits against the word it cut.
    """
    failed = "Saved · Reconnect failed · Select again to retry"
    connecting = "Saved · Connecting…"
    name = "Fix sidebar reconnect on session switch"
    # 62 is the band's own ``content_region`` at 100x30 with the sidebar
    # docked — the operator's worst case, because the tighter budget sits at the
    # WIDER terminal; 75 at 80x24, where the sidebar is an overlay and the band
    # keeps its width; 55 at 60x20, the narrowest a sidebar is docked at.
    measured = (62, 75, 55)

    for glyph in (True, False):
        if glyph:
            monkeypatch.delenv("LOCAL_OPERATOR_NO_SHIMMER", raising=False)
        else:
            # The suite's autouse fixture already pins this; re-stating it keeps
            # the pair explicit and survives that fixture moving.
            monkeypatch.setenv("LOCAL_OPERATOR_NO_SHIMMER", "1")
        for connection in (connecting, failed):
            status = StatusLine(_dock(200))
            status.update(connection=connection, conversation_name=name)
            status.set_connecting(glyph)
            status._spinner_index = 2

            for width in (*measured, *range(10, 101)):
                row = status.render_text(width).plain
                cells = cell_len(row)
                assert cells <= width, (
                    f"width {width}, glyph={glyph}, {connection!r}: the row asks "
                    f"{cells} cells, so Textual wraps the overflow onto a row the "
                    f"1-row band cannot show and the name paints short: {row!r}"
                )
                # The name is the row's right group, and it starts after the
                # seam (the widest run of spaces). A cut mark left floating —
                # `Fix sidebar reconnect …` — reads as a rendering fault rather
                # than as a cut, which is what the design round rejected. Only
                # asserted when there IS a right group: with the name dropped the
                # row is the left group alone, and that group's own cut is not
                # this row's name arithmetic.
                seams = [m for m in re.finditer(r" {2,}", row)]
                if not seams:
                    continue
                name_area = row[seams[-1].end() :]
                assert not name_area.endswith(" …"), (
                    f"width {width}, glyph={glyph}, {connection!r}: the ellipsis is "
                    f"detached from the name it cuts: {row!r}"
                )

            for width in measured:
                row = status.render_text(width).plain
                # The name is what this row exists to spend, and an ELISION is
                # the honest outcome — a name the user can see is there and was
                # cut, where the wrap hid the tail while the row still read as
                # complete. So the row ends in either the whole name or a
                # visible ellipsis run, never in nothing.
                assert row.endswith("…") or row.endswith(name), f"width {width}: {row!r}"
                # …separated from the left group by the real group seam, never
                # the 3-cell separator that belongs inside a group. ANCHORED on
                # ink at both ends (review NIT-2): an unanchored run would also
                # pass on a trailing pad, and this test is about the seam.
                assert re.search(rf"\S {{{_MIN_GROUP_GAP},}}\S", row), f"width {width}: {row!r}"

    # The operator's own frame, verbatim: 100x30 with the sidebar docked leaves
    # the band a 62-cell content box, and the failed row is the one whose name
    # read `Fix`. Stated as the exact elision so a later change cannot quietly
    # return to a name that is wrapped away rather than cut. 75 is the design
    # round's other named budget — 80x24, where the sidebar is an overlay and
    # the band keeps its width — and it is pinned because that is the frame the
    # detached mark was measured on.
    for glyph, width, expected in (
        (True, 62, "Fix sid…"),
        (False, 62, "Fix sideb…"),
        (False, 75, "Fix sidebar reconnect…"),
    ):
        if glyph:
            monkeypatch.delenv("LOCAL_OPERATOR_NO_SHIMMER", raising=False)
        else:
            monkeypatch.setenv("LOCAL_OPERATOR_NO_SHIMMER", "1")
        status = StatusLine(_dock(200))
        status.update(connection=failed, conversation_name=name)
        status.set_connecting(glyph)
        status._spinner_index = 2
        row = status.render_text(width).plain
        assert cell_len(row) == width, f"glyph={glyph}: the row must fill its box: {row!r}"
        assert row.endswith(expected), f"glyph={glyph} width={width}: {row!r}"

    # No name, no right group: with nothing to align there is no seam to
    # reserve, and ``_compose`` emits no filler at all. Asserted so a later
    # change cannot start charging the gap against a row that has no group to
    # separate it from.
    nameless = StatusLine(_dock(200))
    nameless.update(connection=failed, conversation_name="")
    for width in measured:
        row = nameless.render_text(width).plain
        assert cell_len(row) == cell_len(failed), f"width {width}: {row!r}"
        assert "  " not in row, f"width {width}: a filler was emitted: {row!r}"


def test_the_connection_row_survives_a_non_positive_budget() -> None:
    """REVIEW MINOR-1 on #1048: three rows passed a non-positive cap to truncate.

    ``left.truncate(max(0, width))`` looks defensive but is the opposite: on
    pinned rich 15.0.0 ``Text.truncate`` at a non-positive width does NOT empty
    the text — ``truncate(0)`` keeps the cell count and swaps the tail for an
    ellipsis, and ``truncate(-n)`` keeps ``cell_len - n`` cells (39 in, 38 out at
    -1 and 34 at -5) — so a zero-width row would paint nearly 40 cells past a box
    it was told was 0 wide. The connection row's left group and the irreducible
    tail's two ``tail.truncate`` calls all had the same hole, so the guard sits
    once at the top of ``_render`` rather than at each site. Unreachable today
    only because ``refresh`` clamps to ``max(self._dock.size.width, 10)``; the row
    should not depend on a caller's arithmetic for its own bound, and that clamp
    is one line away from moving.
    """
    # A connection row and a plain one, because the two reach different
    # builders below the guard: the connection branch, and the ladder-then-tail
    # path every other band state takes.
    rows = [StatusLine(_dock(200))]
    rows[0].update(connection="Saved · Reconnect failed · Select again to retry")
    rows[0].update(conversation_name="Fix sidebar reconnect on session switch")
    plain = StatusLine(_dock(200))
    plain.update(
        model_label="openrouter/moonshotai/kimi-k2-thinking",
        effort="high",
        cwd="/Users/tester/work/local-operator",
        context_tokens=496_000,
        context_window=1_000_000,
        conversation_name="Status band enrichment",
    )
    rows.append(plain)

    for index, status in enumerate(rows):
        for width in (0, -1, -5):
            row = status.render_text(width)
            assert cell_len(row.plain) == 0, (
                f"row {index}, width {width}: a row that was given no cells still "
                f"inked {cell_len(row.plain)}: {row.plain!r}"
            )


def test_a_terminal_too_narrow_for_anything_still_names_the_model() -> None:
    """The ladder's old final rung DROPPED the model, leaving a bare glyph on an
    empty tinted strip — which reads as broken rather than compressed, and
    discards the answer to the only question the band still had room for. The
    label is truncated instead: `kimi-k2-t…` still says who is replying.
    """
    status, _clock = _full_band()
    for width in (30, 20, 17, 12, 8):
        plain = status.render_text(width).plain.rstrip()
        assert cell_len(plain) <= width
        body = plain.replace(ICON_MODEL, "").strip()
        assert body, f"width {width} rendered an empty band: {plain!r}"
        # Some recognisable part of the model id survives, not just the ellipsis.
        assert body.strip("…").strip(), f"width {width} kept only an ellipsis: {plain!r}"


# -- MCP segment -------------------------------------------------------------


def test_mcp_segment_counts_connected_servers_and_never_pluralises() -> None:
    """The count is SERVERS, and ``MCP`` is an initialism, not a noun."""
    assert format_mcp(McpStatus(configured=3, connected=3)) == "3 MCP"
    assert format_mcp(McpStatus(configured=1, connected=1)) == "1 MCP"
    # Configured but nothing up yet — a real state, and it renders.
    assert format_mcp(McpStatus(configured=2, connected=0)) == "0 MCP"


def test_mcp_segment_disappears_when_no_servers_are_configured() -> None:
    """``⊙ 0 MCP`` on a machine with no ``.mcp.json`` is seven cells asserting
    the absence of a feature the user never asked for. The segment appearing at
    all is part of the signal."""
    assert format_mcp(McpStatus()) == ""
    status = StatusLine(_dock(200))
    status.update(model_label="test/model", mcp=McpStatus())
    assert ICON_MCP not in status.render_text(200).plain


def test_mcp_glyph_is_a_single_cell_like_every_other_segment_icon() -> None:
    """The band's layout is measured arithmetic. A two-cell glyph would drift
    the right group's edge by a column on terminals that render it wide, which
    is why the reference's ``⊙`` was measured rather than assumed."""
    assert cell_len(ICON_MCP) == 1


def test_the_mcp_lamp_is_an_alarm_or_nothing() -> None:
    """A PARTIAL failure is the dangerous outcome: a healthy-looking count of 2
    on a machine where the third server died reads as "all good", and the user
    then spends the turn wondering why the agent cannot reach those tools.

    Healthy takes the NEUTRAL ramp, not a second green. `success` #57c785 is
    5.08 dE2000 from the accent #38c96a — this file's own comments reject 3.06
    as imperceptible — and the accent is the band's "a turn is live". `muted`
    against `dim` is 16.66 dE2000 apart, so the three states still read.
    """
    assert mcp_semantic(McpStatus(configured=3, connected=2, failed=True)) == "danger"
    assert mcp_semantic(McpStatus(configured=3, connected=3)) == "muted"
    # Configured, nothing up, nothing failed: the startup gate's normal state on
    # every launch, so it takes the dimmest step of the ramp.
    assert mcp_semantic(McpStatus(configured=3, connected=0)) == "dim"
    # Discovery itself failed: an alarm, and the only state with no count.
    assert mcp_semantic(McpStatus(discovery_failed=True)) == "danger"


def test_a_healthy_mcp_count_puts_no_second_green_on_a_streaming_band() -> None:
    """The accent means ONE thing on this row: a turn is live. Measured on the
    rendered row rather than on the rule, because the defect was two single-cell
    green glyphs ten cells apart — `⊙` in `success` at column 47 and the spinner
    in `accent` at 57 — which no assertion about the rule alone would catch.

    dE2000 between the two was 5.08, so this asserts the accent family appears
    on exactly ONE span and no other span carries a near neighbour of it.
    """
    status, _clock = _full_band()
    status.update(mcp=McpStatus(configured=2, connected=2), streaming=True)
    row = status.render_text(200)
    fills = _fills(row)
    accent = theme_mod.semantic_color("accent").lower()
    accented = [text for text, fill in fills.items() if fill == accent]
    assert len(accented) == 1, f"accent spent on {accented!r}"
    assert accented[0] in _SPINNER_FRAMES
    # No near neighbour of the accent anywhere else on the row (dE2000 < 10 is
    # the same-colour band at one cell; the old `success` lamp measured 5.08).
    for text, fill in fills.items():
        if text == accented[0]:
            continue
        assert _delta_e_2000(fill, accent) >= 10.0, f"{text!r} {fill} is a second green"


def test_a_discovery_failure_keeps_the_alarm_without_inventing_a_count() -> None:
    """`configured == 0` means two different things: a machine with no
    ``.mcp.json`` (stay away) and one whose config could not be read at all. The
    second renders the bare initialism — every count would be a fiction, and
    ``0 MCP`` in particular would claim the machine asked for nothing."""
    assert format_mcp(McpStatus(discovery_failed=True)) == "MCP"
    status = StatusLine(_dock(200))
    status.update(model_label="test/model", mcp=McpStatus(discovery_failed=True))
    row = status.render_text(200)
    assert f"{ICON_MCP} MCP" in row.plain
    assert _fills(row)[f"{ICON_MCP} "] == theme_mod.semantic_color("danger").lower()


def test_only_the_mcp_glyph_carries_the_state_colour() -> None:
    """Tinting ``2 MCP`` danger reads as "the number 2 is wrong". The glyph is
    the status lamp; the count beside it stays plain foreground."""
    status = StatusLine(_dock(200))
    status.update(model_label="test/model", mcp=McpStatus(configured=3, connected=2, failed=True))
    fills = _fills(status.render_text(200))
    danger = theme_mod.semantic_color("danger").lower()
    fg = theme_mod.semantic_color("fg").lower()
    assert fills[f"{ICON_MCP} "] == danger
    assert fills["2 MCP"] == fg


def test_an_ALARMING_mcp_segment_outlives_every_other_droppable_segment() -> None:
    """It is the reference's ``flexShrink={0}`` indicator, and the ladder's last
    rung WHEN IT IS AN ALARM. Two reasons, both asserted here by outcome: it is
    the cheapest segment in the band to keep, and its failure branch is the only
    alarm the band can raise — a cramped terminal is exactly where hiding it
    would make a user conclude the tools were never configured.
    """
    status, _clock = _full_band()
    status.update(mcp=McpStatus(configured=3, connected=2, failed=True))
    # Walk down until the MCP count goes, and record what is still standing.
    last_seen = None
    for width in range(200, 4, -1):
        plain = status.render_text(width).plain
        if "2 MCP" not in plain:
            break
        last_seen = plain
    assert last_seen is not None
    # At its final width every other droppable segment is already gone.
    for gone in ("49.6%/1M", "$12.40", "high", "3 agents", "41m1s"):
        assert gone not in last_seen, f"{gone} outlived the MCP segment: {last_seen!r}"


def test_a_healthy_mcp_count_sheds_before_the_cwd_and_the_model_label() -> None:
    """The rung's place is earned by the ALARM, not by the segment.

    Unconditional last place meant a count nobody has to act on outranked "where
    am I": at 40 cells the band read `◆ model › ⊙ 2 MCP` where the same terminal
    with no MCP configured showed `◆ test/model › ⌂ local-operator`. A courtesy
    sheds like one — just ahead of the cwd, and the two SHORTEN steps still come
    before it because they keep a segment instead of dropping one.
    """
    status = StatusLine(_dock(40))
    status.update(model_label="test/model", cwd="/Users/tester/work/local-operator")

    # Swept rather than pinned to one width: the invariant is an ORDER, and a
    # single width only ever samples one rung of it.
    status.update(mcp=McpStatus(configured=2, connected=2))
    for width in range(60, 9, -1):
        row = status.render_text(width).plain
        if ICON_MCP in row:
            # A healthy count never outlives the working directory.
            assert ICON_CWD in row, f"width {width}: mcp outlived the cwd: {row!r}"

    # The alarm does outlive both, which is the rung's whole justification.
    status.update(mcp=McpStatus(configured=2, connected=1, failed=True))
    alarm_alone = [
        width
        for width in range(60, 9, -1)
        if f"{ICON_MCP} 1 MCP" in status.render_text(width).plain
        and ICON_CWD not in status.render_text(width).plain
    ]
    assert alarm_alone, "a danger count must survive a width the cwd cannot"


def test_a_parked_connector_outlives_every_reading_and_sheds_before_the_other_alarms() -> None:
    """D4: where the parked rung sits, and why a toast could not do this job.

    The park lands within seconds of the connector dying — by definition a moment
    the operator is not looking at the terminal, which is the whole point of a
    tunnel — and it stands for hours. So the rung has to outlive everything the
    next glance can re-derive (a duration, a title, a cost) and it sheds before
    `fork`, `mcp` and `approvals`, all three of which are things a user sitting in
    front of the screen can still act on.
    """
    for ladder in (
        _DROP_LADDER,
        _DROP_LADDER_QUIET,
        _DROP_LADDER_ESTIMATE,
        _DROP_LADDER_QUIET_ESTIMATE,
    ):
        assert ladder.index("cwd") < ladder.index("tunnel"), ladder
        assert ladder.index("tunnel") < ladder.index("fork"), ladder
    # Bounded — a glyph and a fixed word — so it is a legal tail neighbour.
    assert "tunnel" not in _UNBOUNDED_RUNGS
    assert cell_len(f"{ICON_TUNNEL} {format_tunnel(True)}") <= 24


def test_the_parked_rung_is_an_alarm_that_appears_and_clears_live() -> None:
    """The segment itself: present only while parked, and withdrawn when not.

    Nothing about it is stateful on the band's side — the app pushes the fact
    from the same local read the notice uses (see `_poll_tunnel_park`) — which is
    why this drives `update` the way the app does rather than reaching into the
    state file from a widget.
    """
    status, _clock = _full_band()
    assert format_tunnel(False) == ""
    assert "remote access off" not in status.render_text(200).plain

    status.update(tunnel_parked=True)
    row = status.render_text(200).plain
    assert f"{ICON_TUNNEL} remote access off" in row
    # The glyph carries the alarm, the words stay neutral: tinting the words
    # would read as "these words are wrong", which is the same rule the MCP lamp
    # follows one segment over.
    danger = theme_mod.semantic_color("danger")
    spans = [str(span.style) for span in status.render_text(200).spans]
    assert any(danger in span for span in spans), spans

    # …and a recovery withdraws it, the same way the park's own file does.
    status.update(tunnel_parked=False)
    assert "remote access off" not in status.render_text(200).plain


def test_the_parked_rung_survives_a_width_that_sheds_the_readings() -> None:
    """The rendered consequence of the rung's place, at widths a user has.

    A full band at 100 cells has to be able to lose the counters and keep this —
    the person it exists for is reading a terminal they are not in front of, so
    "it survives where the duration did not" is the property, not the rung order.
    """
    status, _clock = _full_band()
    status.update(tunnel_parked=True)
    kept = [
        width
        for width in range(100, 39, -1)
        if "remote access off" in status.render_text(width).plain
    ]
    assert kept, "the alarm is gone at every width down to 40 cells"
    # One row at every width, parked or not: the band never wraps.
    for width in (40, 60, 80, 100, 200):
        assert len(status.render_text(width).plain.splitlines()) == 1, width


def test_a_parked_alarm_is_never_shed_even_where_the_model_label_goes() -> None:
    """A standing alarm outranks a non-alarm (review round 2, D10).

    The model label is outside every ladder, so the walk could not shed it —
    right against the readings, wrong against the park: the alarm went and
    `◆ kimi-k2-thinking` stayed, and the parked row said nothing at all about
    remote access (measured on the round-2 head: a 27-cell band rendered
    `◆ model`). The label is the concession now, and the property is asserted
    over every width rather than at one: a width at which the alarm is missing is
    the defect.
    """
    status, _clock = _full_band()
    status.update(tunnel_parked=True)
    for width in range(200, 3, -1):
        row = status.render_text(width).plain
        assert cell_len(row) <= width, (width, row)
        assert len(row.splitlines()) == 1, (width, row)
        if width >= 19:
            # Above the alarm's own width it is there WHOLE, wherever the walk
            # chose to place it in the left group.
            assert "remote access off" in row, (width, row)
        else:
            # Below it, the irreducible tail starts with the cropped alarm —
            # never with the model label, which is what the tail used to emit.
            assert row.startswith(ICON_TUNNEL), (width, row)
    # ...and the assertion above is not passing by never showing the label: both
    # fit at a width a user has, and a truncated label is still a label.
    assert f"{ICON_MODEL} " in status.render_text(200).plain
    assert f"{ICON_MODEL} " in status.render_text(48).plain
    # The knee, FOUND rather than derived, because the label's own length moves
    # it (29 cells is the pair's floor for the shortest spelling of `◆ model`; this
    # fixture's is longer). The property is the step across that width: above it
    # both fit, below it the label is what goes and the alarm is what remains —
    # which is the inversion this finding is about, asserted as an adjacency
    # rather than as a magic number.
    knee = min(
        width for width in range(200, 4, -1) if ICON_MODEL in status.render_text(width).plain
    )
    assert "remote access off" in status.render_text(knee).plain
    below = status.render_text(knee - 1).plain
    assert "remote access off" in below, below
    assert ICON_MODEL not in below, below


def test_the_park_takes_the_model_labels_slot_and_leaves_the_ladder() -> None:
    """The parked variants: the alarm is OUT of the ladder, the label is IN it.

    Both halves are one change and each is load-bearing. An alarm that is still a
    rung can be shed — that was D10. A label that is not a rung can never be shed
    — that was the inversion D10 filed. So `tunnel` is gone from the parked
    variants and `model` sits exactly where it was: after every reading, before
    the alarm group, which is the position the original rung-order argument had
    already picked.
    """
    for base in (
        _DROP_LADDER,
        _DROP_LADDER_QUIET,
        _DROP_LADDER_ESTIMATE,
        _DROP_LADDER_QUIET_ESTIMATE,
    ):
        assert "model" not in base, base
        parked = _model_for_park(base)
        assert "tunnel" not in parked, parked
        # Same rungs, one substitution, in the same order.
        assert parked == tuple("model" if rung == "tunnel" else rung for rung in base), parked
        # The alarm group still ends the ladder, so a parked variant cannot end
        # on an unbounded rung either.
        assert parked[-1] == "approvals", parked
    # The selector hands those variants out on the park flag alone, and leaves
    # every unparked ladder byte-identical.
    mcp = McpStatus(configured=2, connected=2)
    assert drop_ladder(mcp, parked=True) is _DROP_LADDER_QUIET_PARKED
    assert drop_ladder(mcp) is _DROP_LADDER_QUIET
    assert drop_ladder(mcp, context_estimated=True, parked=True) is (
        _DROP_LADDER_QUIET_ESTIMATE_PARKED
    )
    assert "tunnel" not in drop_ladder(mcp, parked=True)


def test_the_quiet_ladder_moves_mcp_and_the_alarm_is_last_either_way() -> None:
    """One ordering, two positions for one rung — not two hand-maintained
    ladders that can drift apart on the next reordering.

    Last place goes to the narrowest BOUNDED rung, and an alarm outranks a
    reading. `approvals` is now both: a bare `!` at one cell against `⊙ 3 MCP`'s
    seven. So it is authored last and every promotion leaves it there, which is
    what deleted the repair helper this test used to be about — that helper
    existed only because the segment then spelled out `! auto-approve always`
    and was the WIDEST rung in the band.
    """
    assert drop_ladder(McpStatus(configured=2, connected=1, failed=True)) is _DROP_LADDER
    assert drop_ladder(McpStatus(configured=2, connected=2)) is _DROP_LADDER_QUIET
    assert drop_ladder(McpStatus()) is _DROP_LADDER_QUIET
    assert _DROP_LADDER[-1] == "approvals"
    assert _DROP_LADDER[-2] == "mcp", "the danger count still outlives every reading"
    # A pending fork is a transient STATE, not a figure, so it outlives every
    # reading and sheds only ahead of the two remaining alarms. Bounded, so it
    # is a legal neighbour of the tail under `_UNBOUNDED_RUNGS`.
    assert _DROP_LADDER.index("fork") == _DROP_LADDER.index("mcp") - 1
    assert "fork" not in _UNBOUNDED_RUNGS
    assert _DROP_LADDER_QUIET.index("mcp") == _DROP_LADDER_QUIET.index("cwd") - 1
    # Promoting mcp cannot dislodge the alarm, because the alarm was never
    # sitting behind it.
    assert _DROP_LADDER_QUIET[-1] == "approvals"
    assert _DROP_LADDER_QUIET.index("context") < _DROP_LADDER_QUIET.index("approvals")
    # Same rungs in both ladders: the reorder moves things, it never drops one.
    assert sorted(_DROP_LADDER) == sorted(_DROP_LADDER_QUIET)


def test_an_estimated_context_sheds_before_the_working_directory() -> None:
    """The ladder ranks by what a segment is worth NOW, not by its slot.

    ``cwd`` sits ahead of ``context`` because the context number "predicts the
    operator's next action". That is true of a number the model reported and
    false of the boot estimate: before any turn nothing has been spent and
    nothing is near compaction, while "where am I" is if anything MORE useful
    in a session that has just opened.
    """
    for ladder in (
        drop_ladder(McpStatus(configured=2, connected=1, failed=True), context_estimated=True),
        drop_ladder(McpStatus(), context_estimated=True),
    ):
        assert ladder.index("context") < ladder.index("cwd")
    # Exact readings keep the documented order.
    for ladder in (
        drop_ladder(McpStatus(configured=2, connected=1, failed=True)),
        drop_ladder(McpStatus()),
    ):
        assert ladder.index("cwd") < ladder.index("context")
    # A reorder moves rungs; it never adds or drops one.
    assert sorted(drop_ladder(McpStatus(), context_estimated=True)) == sorted(_DROP_LADDER_QUIET)
    assert sorted(
        drop_ladder(McpStatus(configured=1, failed=True), context_estimated=True)
    ) == sorted(_DROP_LADDER)


def test_a_narrow_band_keeps_the_cwd_over_a_pre_turn_estimate(monkeypatch) -> None:
    """The rendered consequence, not just the rung order.

    Measured before the fix: between 40 and 48 cells an estimated reading
    evicted the working directory entirely, so a session that had just opened
    in the wrong directory rendered `◆ kimi-k2-thinking     ▦ 49.6%/1M` and
    never said where it was — trading the fact a user checks at boot for a
    number that cannot yet mean anything.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    status, _clock = _full_band()

    def narrowest_showing_cwd() -> int:
        widths = [w for w in range(30, 70) if ICON_CWD in status.render_text(w).plain]
        assert widths, "the cwd must survive somewhere in this range"
        return min(widths)

    status.update(context_is_estimate=False)
    exact_floor = narrowest_showing_cwd()
    status.update(context_is_estimate=True)
    estimate_floor = narrowest_showing_cwd()

    # The path survives materially narrower once the reading is only a guess:
    # 37 vs 51 cells as measured, i.e. the whole 40-48 band the review flagged.
    assert estimate_floor < exact_floor
    for width in range(estimate_floor, exact_floor):
        rendered = status.render_text(width).plain
        assert ICON_CWD in rendered, f"width {width} lost the cwd"
        assert "49.6%" not in rendered, f"width {width} kept the estimate over the cwd"


def test_the_last_surviving_rung_is_always_bounded() -> None:
    """What the tail rule actually protects, checked on all four variants.

    The render walk is monotone: it sheds down the ladder until the row fits
    and can never put a segment back. So whatever sits last has to be something
    that RELIABLY fits — and ``cwd`` does not, because it is as wide as the
    user's path.

    Ending on ``cwd`` is not merely suboptimal, it is self-defeating: the band
    sheds the armed ``! auto-approve`` alarm to make room for a path that then
    does not fit either, and paints neither. Measured on the quiet estimate
    ladder with a 24-character basename, that cost the alarm across 34-46 cells
    and paid for it with up to 29 blank ones.

    ``approvals`` takes last place in every variant now: it is a bare ``!``, so
    it is both the narrowest bounded rung and an alarm, which is the whole rule.
    It used to be the WIDEST rung (``! auto-approve always``, up to 20 cells) and
    was authored first for that reason, which is what made a repair helper
    necessary to keep promotions from stranding it at the end.
    """
    variants = {
        "full": _DROP_LADDER,
        "quiet": _DROP_LADDER_QUIET,
        "full+estimate": _DROP_LADDER_ESTIMATE,
        "quiet+estimate": _DROP_LADDER_QUIET_ESTIMATE,
    }
    for name, ladder in variants.items():
        assert ladder[-1] not in _UNBOUNDED_RUNGS, f"{name} ends on an unbounded rung"
        # A promotion reorders; it never adds or loses a rung.
        assert sorted(ladder) == sorted(_DROP_LADDER), f"{name} changed the rung set"

    # One position, all four variants: nothing needs repairing any more.
    assert _DROP_LADDER[-1] == "approvals"
    assert _DROP_LADDER_QUIET[-1] == "approvals"
    assert _DROP_LADDER_ESTIMATE[-1] == "approvals"
    assert _DROP_LADDER_QUIET_ESTIMATE[-1] == "approvals"
    assert _DROP_LADDER_QUIET_ESTIMATE.index("context") < _DROP_LADDER_QUIET_ESTIMATE.index(
        "cwd"
    ), "D21: a pre-turn estimate still sheds before the working directory"


def test_an_armed_alarm_outlives_a_path_that_would_not_have_fitted() -> None:
    """The rendered consequence of the rule above, at the widths it cost.

    Before: the walk shed ``approvals`` to keep an unbounded ``cwd`` that then
    failed to fit, so a session with the approval gate DISARMED painted no
    indication of it — a regression against main, where the same terminal keeps
    the alarm because a band with no estimate uses the quiet ladder.

    The alarm is a bare ``!`` now rather than ``! auto-approve``, which is why
    this probes the glyph as the band's last cell: the word is gone, the warning
    is not, and it is the ONE thing in the UI that says the gate is disarmed for
    longer than a scroll (a saved ``tool_approval_mode: auto`` is adopted at boot
    with no notice at all).
    """
    status, _clock = _full_band()
    status.update(
        cwd="/Users/tester/work/customer-identity-service",
        context_is_estimate=True,
        approvals_auto=True,
        mcp=McpStatus(configured=2, connected=2),
    )
    armed = [w for w in range(36, 52) if status.render_text(w).plain.rstrip().endswith("! auto")]
    assert armed, "the disarmed-gate alarm vanished at every narrow width"
    for width in armed:
        assert ICON_CWD not in status.render_text(width).plain

    # And it costs nothing in the common case: with the gate armed the rung
    # paints nothing, so the path still gets the width.
    status.update(approvals_auto=False)
    assert ICON_CWD in status.render_text(50).plain


# -- the trailing segment: the session name ----------------------------------


def test_the_session_name_is_the_bands_last_segment() -> None:
    """The slot the approval mode used to own.

    Asked for directly: "instead of auto approve indicator at the bottom right,
    let's change that to show the session name which is more valuable than
    showing the approval status". The right group is edge-aligned, so "last
    segment" means the last non-blank run in the row.
    """
    status, _clock = _full_band()
    status.update(conversation_name="Add todo guardrails", approvals_auto=False)
    assert status.render_text(200).plain.rstrip().endswith("Add todo guardrails")


def test_the_alarm_sits_beside_the_name_rather_than_replacing_it() -> None:
    """Both, in a fixed order — the name last, the one-cell alarm before it.

    The alarm is not removed, because nothing else in the UI says the gate is
    disarmed for longer than a scroll: `/approvals` answers on demand, the
    notice that latched the mode scrolls away, and a saved
    ``tool_approval_mode: auto`` is adopted at boot with no notice at all. What
    it loses is the prose — `auto` and `always` are one glyph now.
    """
    status, _clock = _full_band()
    status.update(
        conversation_name="Add todo guardrails", approvals_auto=True, approvals_always=True
    )
    row = status.render_text(200).plain.rstrip()
    assert row.endswith("Add todo guardrails")
    assert "auto-approve" not in row, "the alarm's prose was crowding out the name"
    assert "always" not in row
    # The glyph, immediately before the name and after its seam.
    assert re.search(r"! auto +‹ Add todo guardrails$", row)


def test_an_unnamed_session_leaves_the_trailing_slot_to_whatever_is_left() -> None:
    """What the segment shows BEFORE a name exists — the decision, pinned.

    The band never invents a label here. It carries no name until the first
    substantive message, at which point the opener names it (see
    ``local_operator.session.naming.provisional_title``), so this state lasts
    seconds rather than the minutes it used to. Meanwhile the trailing slot is
    simply the next segment along, and NO segment changes meaning: `!` always
    means the gate is disarmed, and the duration is always the duration. The
    working directory is not substituted, because the band already carries it in
    the identity group on the left — the terminal TITLE is the surface with
    nothing else to fall back on, and that one does substitute the cwd.
    """
    status, _clock = _full_band()
    status.update(conversation_name="", approvals_auto=True)
    assert status.render_text(200).plain.rstrip().endswith("! auto")
    status.update(approvals_auto=False)
    assert status.render_text(200).plain.rstrip().endswith("41m1s")


def test_a_long_name_is_truncated_rather_than_crowding_the_left_group() -> None:
    """The name is model-generated: it has no natural bound, and the band is a
    fixed two-row box, so an uncapped segment would evict the identity group
    instead of wrapping."""
    status, _clock = _full_band()
    status.update(conversation_name="x" * 200, approvals_auto=False)
    row = status.render_text(200).plain
    # `truncate_cells` spends one of the cells on the ellipsis, so the segment
    # measures NAME_CELLS in total rather than NAME_CELLS plus a marker.
    assert "x" * (NAME_CELLS - 1) + "…" in row
    assert "x" * NAME_CELLS not in row
    # The left group is intact at a width where an uncapped name would have
    # pushed the model label off the row entirely.
    assert ICON_MODEL in row


def test_a_late_arriving_name_repaints_the_segment() -> None:
    """Auto-naming lands asynchronously and a rename can land at any time; both
    reach the band through the same ``update`` call, so neither needs a
    restart."""
    status, _clock = _full_band()
    status.update(conversation_name="", approvals_auto=False)
    assert "Fix the login flow" not in status.render_text(200).plain
    status.update(conversation_name="Fix the login flow")
    assert status.render_text(200).plain.rstrip().endswith("Fix the login flow")
    status.update(conversation_name="Something the user typed")
    assert status.render_text(200).plain.rstrip().endswith("Something the user typed")


def test_the_name_never_takes_the_accent() -> None:
    """The accent budget is spent on "what the turn is on" (``local_operator.tcss``
    enumerates every site). A session's name is metadata, so it takes the same
    secondary ink as the numbers beside it."""
    status, _clock = _full_band()
    status.update(conversation_name="Add todo guardrails", approvals_auto=False)
    rendered = status.render_text(200)
    accent = theme_mod.semantic_color("accent")
    muted = theme_mod.semantic_color("muted")
    spans = [
        span
        for span in rendered.spans
        if "Add todo guardrails" in rendered.plain[span.start : span.end]
    ]
    assert spans, "the name was not painted as its own span"
    for span in spans:
        style = span.style
        colour = getattr(style, "color", None)
        assert colour is not None
        assert colour.name != accent, "the session name took the accent"
        assert colour.name == muted


class _LadderState(TypedDict):
    """One ladder variant's inputs. Typed because ``mcp`` is the only key whose
    value is not a bool, and a bare ``dict`` widens both to ``object``.
    """

    mcp: McpStatus
    estimated: NotRequired[bool]


#: Every ladder variant, by the state that selects it. The eviction defect below
#: existed in all four, so a sweep that only drove the default one would have
#: missed three quarters of it.
_LADDER_STATES: dict[str, _LadderState] = {
    "healthy-mcp/exact": {"mcp": McpStatus(configured=3, connected=3)},
    "failed-mcp/exact": {"mcp": McpStatus(configured=3, connected=1, failed=True)},
    "healthy-mcp/estimated": {"mcp": McpStatus(configured=3, connected=3), "estimated": True},
    "failed-mcp/estimated": {
        "mcp": McpStatus(configured=3, connected=1, failed=True),
        "estimated": True,
    },
}

#: Names of the three lengths a real session wears in one conversation: the
#: opener excerpt (40+ cells), the generated title, and a re-title. Two of the
#: three arrive with no user input at all.
_NAMES = (
    "The /resume picker shows (unnamed session) for image openers",
    "Fix unnamed sessions from image openers",
    "Bulk export the invoice columns",
    "Fix boot",
)


def _swept_band(state: _LadderState, *, alarm: bool) -> StatusLine:
    """A fully populated band in one ladder variant, ready to render at width."""
    status, _clock = _full_band()
    status.update(
        jobs=1,
        mcp=state["mcp"],
        approvals_auto=alarm,
        context_tokens=496_000,
        context_window=1_000_000,
    )
    status._context_is_estimate = bool(state.get("estimated"))
    return status


def _name_ink(row: str, width: int) -> int:
    """Cells the trailing name segment actually INKS on the row.

    The segment is unpadded — the name spends only the cells its truncated text
    measures and the inter-group filler absorbs whatever a short title frees —
    so the ink runs from the cell after the title's own seam to the band's
    right edge. Measured to ``width`` rather than to ``len(row)`` because the
    row is laid out to exactly ``width``: the title is the group's last segment
    and its final cell is the band's edge, so the edge is where the ink ends.
    """
    seam = f" {_SEP_RIGHT} "
    return width - row.rindex(seam) - len(seam)


def test_naming_a_session_never_costs_a_segment_for_nothing(monkeypatch) -> None:
    """Every concession the band makes for a name buys a name. All widths.

    The defect this pins was the opposite: between 83 and 94 columns (79-90 with
    the alarm disarmed, and in all four ladder variants) naming a session removed
    `▴ high` AND showed no name in exchange, so the band got strictly worse the
    moment the session earned a title — 7 cells of a setting the user chose by
    keystroke spent, 9 cells of hole added, nothing bought.

    The cause was the walk, not the rung order: it sheds monotonically, so the
    duration, the counters and the effort segment it gave up on the way to
    keeping the name stayed given up when the name was dropped two rungs later.
    ``_fit`` re-walks with the name off the table instead.

    So the contract has two halves, and both are asserted at every width in every
    variant. Where the name is DROPPED the band is exactly the band it would have
    been unnamed — no segment is missing. Where the name is SHOWN a segment may
    have been traded for it (that trade is the ladder's, and its order is
    asserted by ``test_segments_disappear_in_the_declared_ladder_order``), but at
    least a floor's worth of name has to be on the row in return.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    widths = range(30, 181)
    for label, state in _LADDER_STATES.items():
        for alarm in (True, False):
            status = _swept_band(state, alarm=alarm)
            # Hoist `status.update()` OUTSIDE the width sweep so each name
            # triggers 1 update instead of 151 discarded width-80 refreshes.
            status.update(conversation_name="")
            bare_by_width: dict[int, set[str]] = {}
            for width in widths:
                status.render_text(width)
                bare_by_width[width] = set(status._dropped)
            for name in _NAMES:
                status.update(conversation_name=name)
                for width in widths:
                    row = status.render_text(width).plain
                    where = f"{label} alarm={alarm} width={width}"
                    lost = set(status._dropped) - bare_by_width[width] - {"name"}
                    if status.is_showing("name"):
                        # The GRANT is what the concessions bought, and the ink
                        # can legitimately run under it twice over: `Fix boot`
                        # inks 8 cells inside an 18-cell grant because that is
                        # the whole title, and a word-boundary cut spends up to
                        # a third of the cap on reading well (`truncate_name`'s
                        # bound). So a shown name is the complete title, or at
                        # least two thirds of a floor's worth of it.
                        ink = _name_ink(row, width)
                        assert ink >= NAME_CELLS_FLOOR * 2 // 3 or row.endswith(
                            name
                        ), f"{where}: {sorted(lost)} spent for a {ink}-cell name"
                    else:
                        assert (
                            not lost
                        ), f"{where}: the name was dropped and {sorted(lost)} went with it"


def test_the_layout_is_a_function_of_the_titles_ink_not_its_content(monkeypatch) -> None:
    """Two titles of equal measure get byte-identical layout — only the text differs.

    The name is inked unpadded now (see :data:`NAME_CELLS` on the reversal), so
    the row's columns legitimately move with the title's LENGTH — the fixed
    columns were the old reserved box's purchase, paid for with a permanent
    blank run this change removes. What must survive the reversal is that the
    length is all a title can move: the walk measures cells and never reads
    the string, so a re-title to a same-measure name (the equality this test
    constructs: same word boundaries, same cell count, so the same cut at
    every cap) changes not one column, and any two titles differ in layout
    only as far as their measures differ. A violation would mean the band's
    layout depends on the title's CONTENT, which is the door back to a row
    that reshuffles for reasons a reader cannot see.

    The pair share word-boundary structure on purpose — `truncate_name` cuts
    on words, so equal structure is what makes their ink equal at every cap.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    pairs = (
        ("Fix the login flow", "Add the audit sync"),
        ("Bulk export the invoice columns", "Auto import the payment receipts"[:31]),
        ("a", "z"),
    )
    widths = range(30, 181)
    for label, state in _LADDER_STATES.items():
        status = _swept_band(state, alarm=True)
        for first, second in pairs:
            # Hoist `status.update()` outside the width sweep so each title
            # triggers 1 update instead of 151 discarded width-80 refreshes.
            status.update(conversation_name=first)
            first_rows = [
                (width, status.render_text(width).plain, status.is_showing("name"))
                for width in widths
            ]
            status.update(conversation_name=second)
            for width, row_a, shown_a in first_rows:
                row_b = status.render_text(width).plain
                shown_b = status.is_showing("name")
                where = f"{label} width={width} pair=({first!r}, {second!r})"
                assert shown_a == shown_b, f"{where}: one title survived, the other did not"
                if not shown_a:
                    assert row_a == row_b, f"{where}: unnamed rows differ"
                    continue
                ink = _name_ink(row_a, width)
                assert ink == _name_ink(row_b, width), f"{where}: the ink moved"
                assert (
                    row_a[: len(row_a) - ink] == row_b[: len(row_b) - ink]
                ), f"{where}: the layout depends on the title's content"


def test_the_name_takes_every_cell_the_row_can_spare(monkeypatch) -> None:
    """The segment is elastic between its floor and its cap, not one or the other.

    Two fixed widths meant up to 20 cells sat idle beside an 18-cell stub — a
    130-column terminal showed `Add todo guardrai…` next to an 18-cell hole with
    32 cells available, and the excerpt-to-title upgrade this feature exists for
    was invisible below 138 columns because both strings were cut to the same
    stub. So the test is not "the name is 18 or 40": it is that the gap closes to
    the seam and the box grows with the terminal.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    name = "Add todo guardrails to the operator loop"
    status = _swept_band(_LADDER_STATES["healthy-mcp/exact"], alarm=True)
    status.update(conversation_name=name)
    inks = []
    for width in range(100, 181):
        row = status.render_text(width).plain
        ink = _name_ink(row, width)
        inks.append(ink)
        # While the title is still hungry (cut short), the layout may not idle:
        # every run wider than the group gap has to be cells the title could
        # not have used. The name is unpadded and cut on a word boundary, so
        # the one legitimate excess is the word-cut remainder — the cells
        # between the cut title's ink and the cap the walk granted it, which
        # `truncate_name` bounds at a third of the cap. Anything past that is a
        # hole the old fixed-widths defect would have left.
        head = row[: len(row) - ink]
        longest_gap = max((len(run) for run in re.findall(r" {2,}", head)), default=0)
        assert (
            row.endswith(name) or longest_gap <= _MIN_GROUP_GAP + NAME_CELLS // 3
        ), f"width={width}: {longest_gap} cells idle beside a {ink}-cell name"
    # The segment is elastic: the ink grows with the terminal, reaching the
    # whole title (this one measures exactly NAME_CELLS) at the wide end and
    # never dropping under the floor's word-cut worst case at the narrow end.
    assert max(inks) == cell_len(name) == NAME_CELLS
    assert min(inks) >= NAME_CELLS_FLOOR * 2 // 3
    # More than the two widths the old constant pair allowed.
    assert len(set(inks)) > 5, f"the name still has only {sorted(set(inks))} widths"


def test_the_row_is_flush_to_the_bands_right_edge_at_every_title_length(monkeypatch) -> None:
    """The title's last inked cell IS the band's right edge — no dead tail.

    The name is emitted unpadded (see :data:`NAME_CELLS` on the reversal from
    the reserved box), so this holds by construction rather than by a slack
    payout: the row's trailing segment is the title's own ink, cut to the cap
    the walk granted it. Both halves are asserted because either alone passes
    on a shape this exists to reject — `row == row.rstrip()` is satisfied by a
    row that stops short of the edge, and `cell_len(row) == width` is satisfied
    by a row whose last cells are padding blanks.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    for label, state in _LADDER_STATES.items():
        status = _swept_band(state, alarm=True)
        for width in (100, 120, 160):
            for name in ("a", "short", "Bulk export the invoice columns"):
                status.update(conversation_name=name)
                row = status.render_text(width).plain
                if not status.is_showing("name"):
                    continue
                where = f"{label} width={width} name={name!r}"
                assert (
                    row == row.rstrip()
                ), f"{where}: {len(row) - len(row.rstrip())} dead cells at the band's edge"
                assert (
                    cell_len(row) == width
                ), f"{where}: the row stops {width - cell_len(row)} cells short of the edge"
                # The ink really is the title's, not a coincidence of
                # truncation. `truncate_name` is not a fixed point — a title
                # word-cut at a 20-cell cap inks 16 cells, and re-cutting the
                # original at 16 lands on an earlier word — so the assertion is
                # on the tail's shape: the whole title, or a prefix of it
                # ending in the ellipsis.
                tail = row[len(row) - _name_ink(row, width) :]
                assert tail == name or (
                    tail.endswith("…") and name.startswith(tail[:-1].rstrip())
                ), where


def test_the_titles_seam_stays_tight_against_the_title(monkeypatch) -> None:
    """The `‹` introduces the name and has to touch it (design review D1).

    Under the unpadded design this holds by construction — the title is the
    seam's immediate neighbour because nothing is painted between them — but it
    is pinned anyway, because both historical arrangements of the old reserve
    broke one half of it: `ljust` + `rstrip` kept the seam tight and ended the
    row early, and `rjust` reached the edge while orphaning the chevron behind
    a run of blanks that read as a segment that failed to render. Asserting
    the pair pins the one arrangement that does both.

    The third assertion is the one that falsifies the RESERVED design itself
    (review round 1, M1): paying the box's slack out on the seam's LEFT kept
    the seam tight and the row flush — both checks above passed against the
    very code this PR removes — while parking the dead run between the alarm
    and the chevron. So the cells left of the title's seam must end on ink:
    the seam's own leading space is the only blank allowed to touch them.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    for label, state in _LADDER_STATES.items():
        status = _swept_band(state, alarm=True)
        for width in (100, 120, 160):
            for name in ("a", "short", "Bulk export the invoice columns"):
                status.update(conversation_name=name)
                row = status.render_text(width).plain
                if not status.is_showing("name"):
                    continue
                where = f"{label} width={width} name={name!r}"
                seam = f" {_SEP_RIGHT} "
                tail = row[row.rindex(seam) + len(seam) :]
                assert tail and not tail.startswith(" "), f"{where}: the seam was orphaned"
                # Both halves together, because either alone is satisfied by a
                # shape this test exists to reject: `ljust` + `rstrip` also
                # leaves the seam tight (it just ends the row early), and
                # `rjust` also reaches the edge (it just orphans the seam). Only
                # asserting the pair pins the one arrangement that does both,
                # and without this the test passed against the code it replaced
                # (F2).
                assert (
                    cell_len(row) == width
                ), f"{where}: the seam is tight but the row stops short of the edge"
                # The discriminating half (M1): everything left of the title's
                # seam ends on ink. The old reserved box painted its unused
                # cells exactly here — a blank run between the alarm and the
                # `‹` — and both assertions above were satisfied by it. The
                # inter-group filler lives further left and is bounded by the
                # groups' own separators, so a trailing blank run here can only
                # be a reintroduced name reserve.
                head = row[: row.rindex(seam)]
                assert head == head.rstrip(), (
                    f"{where}: {len(head) - len(head.rstrip())} dead cells "
                    f"between the right group and the title's seam"
                )


def test_a_double_width_title_never_overflows_the_band(monkeypatch) -> None:
    """The band is ONE row, in cells — including for CJK and Hangul titles.

    Every cut and every fit test on this row must count CELLS (``cell_len``),
    never characters. Counting characters — as a ``str.rjust`` padding of the
    name once did — emits a row wider than the band for a title of
    double-width glyphs: 592 rows over their width across the ladder variants,
    worst case 11 cells. Rich drops the over-wide segment rather than clipping
    it, so the effect was a CJK-named conversation resuming with no name on
    the band at all — this feature's own failure, reintroduced for non-Latin
    titles (review round 1, F1).
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    titles = (
        "修复恢复时的会话标题",
        "セッションのタイトルを復元する",
        "세션 제목 복원하기",
        "修复登录重定向循环的问题并添加测试用例以防止回归",
    )
    for label, state in _LADDER_STATES.items():
        for alarm in (True, False):
            status = _swept_band(state, alarm=alarm)
            for name in titles:
                status.update(conversation_name=name)
                for width in range(60, 181):
                    row = status.render_text(width).plain
                    assert cell_len(row) <= width, (
                        f"{label} alarm={alarm} width={width} name={name!r}: "
                        f"the row is {cell_len(row)} cells wide"
                    )
                    if not status.is_showing("name"):
                        # No name means no reserved box to fill, so the row is
                        # whatever the surviving segments are — only the
                        # overflow half of the contract applies here.
                        continue
                    # EQUAL, not merely `<=`. Both halves of the cell/character
                    # mismatch are failures and only one of them is an overflow:
                    # padding a double-width title by CHARACTERS overshoots the
                    # box, and a row that then strips the excess lands SHORT of
                    # the edge instead of over it (268 short rows measured that
                    # way). Asserting the row is exactly its width catches the
                    # mismatch in whichever direction it manifests — `<=` alone
                    # passed against the very code this pins (F2).
                    assert cell_len(row) == width, (
                        f"{label} alarm={alarm} width={width} name={name!r}: "
                        f"the row is {cell_len(row)} cells wide, not {width}"
                    )


def test_the_row_is_flush_even_when_the_name_is_the_only_segment(monkeypatch) -> None:
    """The name is not always preceded by a sibling, and the row must still be flush.

    A freshly-opened session has no counters, no context reading, no cost and no
    duration — ``format_jobs(0)``, ``format_agents(0)`` and
    ``format_context_usage(0, …)`` all return "" and the duration is suppressed
    at zero — so the title is the WHOLE right group and lands at index 0 of the
    join loop. The inter-group filler in ``_compose`` is what carries the row
    to the band's edge here (the unpadded title cannot), so this pins the
    sparse shape where a filler bug would surface first — the very first band
    a user sees (review round 1, F1).

    This is the sparse band on purpose. Every other band test populates the row.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    for width in (80, 100, 120, 160):
        for name in ("a", "Short", "Reduce agent RAM usage", "A much longer title than that"):
            dock = _dock(width)
            status = StatusLine(dock)
            status.update(
                model_label="anthropic/claude-opus-4",
                cwd="/Users/tester/work/local-operator",
                conversation_name=name,
            )
            row = status.render_text(width).plain
            if not status.is_showing("name"):
                continue
            assert (
                cell_len(row) == width
            ), f"width={width} name={name!r}: the row stops {width - cell_len(row)} cells short"


def test_the_bands_cut_lands_on_a_word_like_the_excerpt_it_was_handed() -> None:
    """``provisional_title`` cuts on a word boundary on purpose — "so it reads as
    a quotation rather than as a string that ran out of buffer" — and the band
    used to re-cut the same string mid-word one call later, throwing that away.

    The floor case is the exception the rule needs: at an 18-cell cap a word cut
    would leave `Add todo…`, which distinguishes two tiled sessions less well
    than the mid-word cut does. So the boundary is taken only while it costs
    less than a third of the cap.
    """
    excerpt = "The /resume picker shows (unnamed session) for image openers"
    assert truncate_name(excerpt, 40) == "The /resume picker shows (unnamed…"
    assert truncate_name(excerpt, 24) == "The /resume picker…"
    assert truncate_name("Add todo guardrails to the operator loop", 22) == "Add todo guardrails…"
    # Below the tolerance the cut stays where the cells are.
    assert truncate_name("Add todo guardrails to the operator loop", 18) == "Add todo guardrai…"
    # A name that fits is untouched, and a single unbroken token cannot be
    # word-cut at all.
    assert truncate_name("Fix boot", 40) == "Fix boot"
    assert truncate_name("x" * 60, 40) == "x" * 39 + "…"


def test_the_alarm_is_not_the_same_ink_as_the_cost_figure() -> None:
    """One cell of glyph means the INK is the whole signal, and in `warning` it
    was the identical hue to `◈ $73.92` three cells away (both `#e0b04b`), so the
    band's only alarm read as another figure. `danger` is the band's alarm ink —
    the `⊙` lamp already takes it when MCP discovery fails — and it stays legible
    on both ramps: 6.62:1 dark, 4.94:1 on the paper ramp.
    """
    status, _clock = _full_band()
    status.update(conversation_name="Add todo guardrails", approvals_auto=True)
    for ramp in ("dark", "light"):
        theme_mod.set_theme(ramp)
        try:
            rendered = status.render_text(200)
            inks = {
                rendered.plain[span.start : span.end].strip(): getattr(span.style, "color", None)
                for span in rendered.spans
            }
            alarm, cost = inks[f"{ICON_APPROVALS} auto"], inks["$12.40"]
            assert alarm is not None and cost is not None
            assert alarm.name == theme_mod.semantic_color("danger"), ramp
            assert cost.name == theme_mod.semantic_color("warning"), ramp
            assert alarm.name != cost.name, f"{ramp}: the alarm and the cost are one ink"
        finally:
            theme_mod.set_theme("dark")


# -- repaint vs reflow -------------------------------------------------------


def test_the_band_never_asks_for_a_layout_pass() -> None:
    """The band's box is fixed by the sheet (``#status-band { height: 2 }``)
    and docked, so nothing it paints can move anything.

    Textual's ``Static.update`` reflows the WHOLE screen by default, and this
    runs on the 12.5 Hz spinner for the length of every turn. Measured A/B on a
    161-block transcript: 9.6% of a core with the default against 7.2% without
    it — about a quarter of the turn's idle burn, spent to animate one glyph.
    """
    dock = FakeDock(80)
    status = StatusLine(cast(Static, dock))

    status.update(model_label="openrouter/moonshotai/kimi-k2-thinking", cwd="/tmp")
    assert dock.layout is False

    # And on every later repaint, including the spinner's own.
    dock.layout = True
    status.update(streaming=True)
    assert dock.layout is False
    dock.layout = True
    status._advance_spinner()
    assert dock.layout is False


def test_the_band_still_paints_what_it_was_told() -> None:
    """The guard above is only safe while the content still lands: a repaint
    that skips the layout must not also skip the paint."""
    dock = FakeDock(200)
    status = StatusLine(cast(Static, dock))

    status.update(cost="$12.40")

    assert dock.painted is not None
    assert "$12.40" in dock.painted.plain


def test_every_segment_icon_stays_in_the_block_the_terminal_font_covers() -> None:
    """Segment icons live in Geometric Shapes (U+25xx), and that is a fix.

    `ICON_JOBS` was `⊞` (U+229E SQUARED PLUS, Mathematical Operators) and
    rendered as TOFU — an empty replacement box — in a real terminal, while
    every U+25xx glyph on the same row painted correctly. That is what makes
    this a property of the BLOCK rather than of one unlucky codepoint: fonts
    that cover Geometric Shapes routinely stop short of Mathematical Operators.

    This is asserted here because **no other check in the repo can see it**.
    `cell_len` returns 1 for tofu exactly as it does for a real glyph, so the
    band's width arithmetic stays correct and every layout test keeps passing
    while the icon is invisible to the user. An SVG export embeds the character
    rather than the rendered shape, so it cannot see it either. The only
    instruments are a human looking at a terminal, and this rule.

    `ICON_MCP` is deliberately EXCLUDED and left in U+22xx: it has not been
    observed broken, so it is recorded as a known risk at its definition rather
    than swapped on suspicion. If it is ever reported as an empty box, the fix
    is to move it into U+25xx and add it to this test.

    `ICON_APPROVALS` is excluded because it is plain ASCII `!`, and `ICON_CWD`
    because `⌂` (U+2302) predates the band and has been on screen in every
    release since without a report.
    """
    icons = {
        "ICON_MODEL": ICON_MODEL,
        "ICON_AGENTS": ICON_AGENTS,
        "ICON_JOBS": ICON_JOBS,
        "ICON_CONTEXT": ICON_CONTEXT,
        "ICON_COST": ICON_COST,
        "ICON_DURATION": ICON_DURATION,
    }
    for name, glyph in icons.items():
        assert len(glyph) == 1, f"{name} is not a single codepoint: {glyph!r}"
        point = ord(glyph)
        assert 0x2500 <= point <= 0x25FF, (
            f"{name} is U+{point:04X}, outside Geometric Shapes (U+25xx). "
            "cell_len cannot detect tofu, so a glyph outside this block has to "
            "be confirmed in a real terminal before it ships."
        )
        # The width rule the band's arithmetic depends on, checked on the same
        # pass: a two-cell glyph would drift the right group's edge by a column.
        assert cell_len(glyph) == 1, f"{name} is not one cell wide"

    # The jobs and context icons sit side by side in the right group, so they
    # have to be tellable apart at a glance and not merely unequal as strings.
    assert ICON_JOBS != ICON_CONTEXT


# ---------------------------------------------------------------------------
# The context reading's colour ramp
# ---------------------------------------------------------------------------


def test_the_context_colour_warms_as_the_context_fills() -> None:
    """Blue below 200k, purple above it, red above 500k.

    The reading is the one number in the band whose colour carries
    information: a session heading for compaction should be visible without
    being read. This is the ABSOLUTE half of the ramp, which is what keeps a
    very large window legible; an unknown window (0) isolates it, since the
    proportional half needs a denominator.
    """
    assert context_semantic_color(0, 0) == "signal"
    assert context_semantic_color(199_999, 0) == "signal"
    assert context_semantic_color(200_001, 0) == "label"
    assert context_semantic_color(499_999, 0) == "label"
    assert context_semantic_color(500_001, 0) == "danger"


def test_a_reading_exactly_on_a_boundary_keeps_the_calmer_colour() -> None:
    """Strictly greater-than on both ladders, so a context parked on a
    boundary does not flicker between two hues as the estimate wobbles by a
    token."""
    assert context_semantic_color(200_000, 0) == "signal"
    assert context_semantic_color(500_000, 0) == "label"
    # The proportional ladder on its own boundaries, isolated by a 200k window
    # where the absolute rungs are unreachable and cannot mask the result:
    # 55% is 110,000 and 80% is 160,000.
    assert context_semantic_color(110_000, 200_000) == "signal"
    assert context_semantic_color(110_001, 200_000) == "label"
    assert context_semantic_color(160_000, 200_000) == "label"
    assert context_semantic_color(160_001, 200_000) == "danger"


def test_a_small_window_still_reaches_the_warm_rungs() -> None:
    """D1: the absolute rungs are unreachable on most models.

    70% of the registry's windowed models are 200k or smaller, so an
    absolute-only ramp left them calm blue at 100% full with compaction
    already overdue. The proportional half is what fires there.
    """
    assert context_semantic_color(100_000, 200_000) == "signal"
    assert context_semantic_color(150_000, 200_000) == "label"
    assert context_semantic_color(199_000, 200_000) == "danger"
    assert context_semantic_color(200_000, 200_000) == "danger"


def test_the_reading_is_never_calm_while_compaction_is_due_at_the_default_trigger() -> None:
    """The property the ramp exists for, asserted against the REAL trigger.

    Colour meaning "how full am I" is only honest if a calm reading implies
    no pass is due. Checked against ``should_compact`` itself rather than
    against the ramp's own thresholds, so the two cannot drift apart.

    Scoped to the DEFAULT ``CompactionSettings`` on purpose, and named for it,
    because the ramp's fractions are constants while the trigger is user
    config: someone who sets ``threshold_percent`` below 0.55, or a
    ``threshold_tokens``/explicit ``reserve_tokens`` that resolves lower than
    the proportional rung, moves the trigger under the ramp and gets a calm
    reading while a pass is due. That degrades to the pre-change appearance
    rather than to a wrong one, and banding on the resolved trigger would
    mean plumbing ``resolve_threshold_tokens`` into the band. The claim is
    narrowed to what is actually verified rather than left sounding absolute.
    """
    settings = CompactionSettings()
    for window in (131_072, 200_000, 1_000_000):
        for numerator in range(1, 21):
            tokens = int(window * numerator / 20)
            if should_compact(tokens, window, settings):
                assert context_semantic_color(tokens, window) != "signal", (
                    f"{tokens:,}/{window:,} is past its compaction trigger "
                    "but still paints the calm base colour"
                )


def test_the_band_paints_the_context_segment_in_its_band_colour() -> None:
    """The ramp reaches the rendered row, not just the helper.

    Asserted on a 1M window at each band, because the window is exactly what
    the colour must NOT depend on — 300k of 1M is only 30% full and still
    warrants the warmer hue, since re-sending 300k tokens is expensive
    whatever the window.
    """
    for tokens, semantic in ((120_000, "signal"), (300_000, "label"), (700_000, "danger")):
        status = StatusLine(_dock(200))
        status.update(model_label="test/model", context_tokens=tokens, context_window=1_000_000)
        row = status.render_text(200)
        reading = format_context_usage(tokens, 1_000_000)
        assert reading in row.plain
        fills = _fills(row)
        painted = {text: fill for text, fill in fills.items() if reading in text}
        assert painted, f"the context segment was not painted for {tokens}"
        expected = theme_mod.semantic_color(semantic).lower()
        assert set(painted.values()) == {
            expected
        }, f"{tokens} tokens should paint {semantic} ({expected}), got {painted}"


def test_the_three_context_bands_are_visually_distinct() -> None:
    """A ramp nobody can tell apart is not a ramp. The three hues must be
    separated in both themes, since the palette differs between them."""
    for theme in ("dark", "light"):
        hexes = [theme_mod.semantic_color(name, theme) for name in ("signal", "label", "danger")]
        assert len(set(hexes)) == 3, f"{theme} reuses a hue across the context bands"


def test_the_warm_rungs_carry_weight_as_well_as_hue() -> None:
    """D3: hue alone cannot carry this signal.

    `signal` and `label` are ~35 dE apart in normal vision and 1.7 under
    deuteranopia, so for the commonest colour-vision deficiency the middle
    rung would not exist at all. Weight is orthogonal to hue and costs no
    cells. The base rung stays regular, so warm is the marked state.
    """
    weights: dict[int, bool] = {}
    for tokens in (120_000, 300_000, 700_000):
        status = StatusLine(_dock(200))
        status.update(model_label="test/model", context_tokens=tokens, context_window=1_000_000)
        row = status.render_text(200)
        reading = format_context_usage(tokens, 1_000_000)
        # ``Span.style`` is ``str | Style``; only the Style spans carry the
        # paint, and narrowing keeps this honest rather than casting.
        bolds = {
            span.style.bold
            for span in row.spans
            if isinstance(span.style, Style)
            and span.style.color is not None
            and reading in row.plain[span.start : span.end]
        }
        assert len(bolds) == 1, f"the reading was painted inconsistently at {tokens}"
        weights[tokens] = bool(bolds.pop())
    assert weights[120_000] is False, "the calm rung must not be bold"
    assert weights[300_000] is True, "the purple rung needs a non-colour carrier"
    assert weights[700_000] is True, "the red rung needs a non-colour carrier"


def test_weight_tracks_attention_across_every_red_in_the_band() -> None:
    """D6: three segments may take red, and weight must not invert them.

    The context reading is bold on its warm rungs as a colour-vision carrier.
    Left alone, that made the one red the band calls self-correcting heavier
    than the `⊙` MCP lamp, which is the state where the agent is genuinely
    missing tools — the salience the alarm colour exists to protect. Worst on
    a narrow terminal, where the drop ladder sheds what sits between them.
    """
    status = StatusLine(_dock(200))
    status.update(
        model_label="test/model",
        context_tokens=700_000,
        context_window=1_000_000,
        mcp=McpStatus(configured=3, connected=2, failed=True),
    )
    row = status.render_text(200)
    danger = theme_mod.semantic_color("danger").lower()

    reds = {
        row.plain[span.start : span.end]: span.style.bold
        for span in row.spans
        if isinstance(span.style, Style)
        and span.style.color is not None
        and span.style.color.triplet is not None
        and span.style.color.triplet.hex.lower() == danger
    }
    assert reds, "expected the row to carry red marks"
    assert all(reds.values()), (
        f"a red mark is unweighted while another is bold, which inverts the "
        f"band's attention order: {reds}"
    )


def test_the_last_rate_segment_is_bare_and_sheds_before_cost() -> None:
    """The band's rate is the SECOND non-live reading, and it reads unlabelled.

    The segment carried the word ``last`` because a bare ``41 tok/s`` beside a
    live context reading reads as this turn's speed, and this figure is the last
    COMPLETED call's. The operator asked for the label gone (2026-09-27) for
    compactness — the distinction did not stop mattering, it stopped being worth
    four cells of a fixed one-row band — so the glyph is the retrospective mark
    now. It sheds immediately before ``cost``: both are figures that are not live
    readings of this turn, and between them the rate is strictly more
    re-derivable (one scalar about a call that has ended, also on ``/analytics``
    and ``/session``; cost is cumulative money that exists only here). It must
    never cost ``context`` a cell.
    """
    for ladder in (
        _DROP_LADDER,
        _DROP_LADDER_QUIET,
        _DROP_LADDER_ESTIMATE,
        _DROP_LADDER_QUIET_ESTIMATE,
    ):
        assert "last-rate" in ladder, ladder
        assert ladder.index("name") < ladder.index("last-rate") < ladder.index("cost")
        assert ladder.index("last-rate") < ladder.index("context")

    # Present when the last call measured a window, and BARE: the reading keeps
    # its glyph and loses every cell of the word the old label spent.
    clock = FakeClock()
    line = StatusLine(_dock(200), clock=clock)
    line.update(model_label="test/model", cwd="/tmp", last_rate="41 tok/s")
    rendered = line.render_text(200).plain
    assert f"{ICON_LAST_RATE} 41 tok/s" in rendered
    assert "last" not in rendered

    # ABSENT, not ``—``, when nothing was measured: the band's own precedent for
    # an inapplicable reading (an unpriced cost, a zero elapsed duration), and a
    # dash in a numeric slot reads as a broken reading rather than as an unknown.
    empty = StatusLine(_dock(200), clock=FakeClock())
    empty.update(model_label="test/model", cwd="/tmp")
    rendered = empty.render_text(200).plain
    # The GLYPH, not the substring: a model label or a conversation title may
    # contain the word `last`, which would make a substring check pass for the
    # wrong reason (review round 1).
    assert ICON_LAST_RATE not in rendered and "—" not in rendered


# -- composer widget visibility (``display.composer.*``) ---------------------


#: config suffix -> ``(ladder id, the segment's ink on a populated band, glyph)``.
#: The ladder ids are the LADDER's names, not the keys': ``rate`` reads
#: ``last-rate`` (which names the reading, not the label the segment lost).
_COMPOSER_SEGMENTS: tuple[tuple[str, str, str, str], ...] = (
    ("model", "model", "kimi-k2-thinking", ICON_MODEL),
    ("cwd", "cwd", "/Users/tester/work/local-operator", ICON_CWD),
    ("context", "context", "49.6%/1M", ICON_CONTEXT),
    ("rate", "last-rate", "41 tok/s", ICON_LAST_RATE),
    ("cost", "cost", "$12.40", ICON_COST),
    ("duration", "duration", "41m1s", ICON_DURATION),
)


def _populated_band() -> StatusLine:
    """The shared fixture with a rate, so every composer segment has its ink."""
    status, _clock = _full_band()
    status.update(last_rate="41 tok/s")
    return status


def _set_composer_flags(monkeypatch, tmp_path, **flags: bool) -> None:
    """Write ``display.composer.*`` through the real facade, as the page does.

    The facade is the point: it drops the display cache, which is what lets a
    band built right after the write read the new value.
    """
    from local_operator import settings_io
    from local_operator.config import ConfigManager

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    manager = ConfigManager(tmp_path)
    for name, value in flags.items():
        settings_io.write_setting(manager, settings_io.BY_KEY[f"display.composer.{name}"], value)


@pytest.mark.parametrize(
    ("name", "ladder_id", "marker", "glyph"),
    _COMPOSER_SEGMENTS,
    ids=[row[0] for row in _COMPOSER_SEGMENTS],
)
def test_a_hidden_composer_segment_is_absent_while_siblings_stay(
    name, ladder_id, marker, glyph, monkeypatch, tmp_path
) -> None:
    """``display.composer.<name> = false`` on a spare-width band (2026-09-27).

    ABSENT means absent: neither the segment's ink nor its glyph appears (no
    blank, no ``—``), every sibling keeps both, ``is_showing`` reports the
    hidden segment off — the receipt ``action_cycle_effort`` and friends read —
    and the row is still exactly the one row the band's box allows.
    """
    _set_composer_flags(monkeypatch, tmp_path, **{name: False})
    status = _populated_band()
    row = status.render_text(200)
    plain = row.plain

    assert marker not in plain, "hidden means absent, not blank"
    assert glyph not in plain, "the glyph goes with the segment it marks"

    for other_name, other_id, other_marker, other_glyph in _COMPOSER_SEGMENTS:
        if other_name == name:
            continue
        assert other_marker in plain, other_marker
        assert other_glyph in plain, other_glyph
        assert status.is_showing(other_id) is True, other_id

    assert status.is_showing(ladder_id) is False
    assert cell_len(plain) == 200, "the band is still exactly its one row"


@pytest.mark.parametrize(
    ("name", "ladder_id", "marker", "glyph"),
    _COMPOSER_SEGMENTS,
    ids=[row[0] for row in _COMPOSER_SEGMENTS],
)
def test_a_hidden_composer_segment_never_paints_at_any_width(
    name, ladder_id, marker, glyph, monkeypatch, tmp_path
) -> None:
    """The gate rides the walk, not one width's arithmetic.

    Swept from the irreducible tail up to a wide band, with a turn streaming
    (the state that repaints the band at 12.5 Hz): a hidden segment's glyph
    never appears on any resulting row. This is the sweep the per-width
    arithmetic cannot fail silently — e.g. the tail path, which re-admits the
    model label after every ladder rung has shed it.
    """
    _set_composer_flags(monkeypatch, tmp_path, **{name: False})
    for width in (8, 12, 16, 20, 30, 47, 60, 80, 120, 200):
        status = _populated_band()
        status.update(streaming=True)
        painted = status.render_text(width).plain
        assert glyph not in painted, (width, painted)


def test_a_hidden_segment_frees_its_cells_for_a_shed_sibling(monkeypatch, tmp_path) -> None:
    """The forced drop spends no width in the FIT — proven by a sibling.

    Measured at 65-70 columns on the populated fixture: the fit sheds the rate
    first among the numbers, so at 65 columns with every key at its default the
    row carries ``cost`` and not the rate. Hiding ``cost`` frees its cells and
    the SAME 65 columns now carry the rate. If the hidden set ever stopped
    being unioned into the walk's starting ``dropped`` — say, by hiding the
    segment only at the paint site — the cost would still vanish and nothing
    would come back, which is the defect this pins.
    """
    _set_composer_flags(monkeypatch, tmp_path)
    base = _populated_band()
    base.render_text(65)
    assert base.is_showing("cost") is True
    assert base.is_showing("last-rate") is False

    _set_composer_flags(monkeypatch, tmp_path, cost=False)
    hidden = _populated_band()
    row = hidden.render_text(65)
    assert "$12.40" not in row.plain
    assert hidden.is_showing("cost") is False
    assert "41 tok/s" in row.plain, "the freed cells hand the rate back"
    assert hidden.is_showing("last-rate") is True


def test_a_hidden_model_leaves_the_irreducible_row_too(monkeypatch, tmp_path) -> None:
    """The last-resort row below every ladder rung is not a loophole.

    At 20 columns a populated band overflows every rung and falls to the
    irreducible row, which re-admits the model label by design (D7). A hidden
    ``display.composer.model`` must leave that row too, or the flag's meaning
    would change under the user when they narrow their terminal.
    """
    _set_composer_flags(monkeypatch, tmp_path)
    shown, _clock = _full_band()
    assert ICON_MODEL in shown.render_text(20).plain

    _set_composer_flags(monkeypatch, tmp_path, model=False)
    hidden, _clock = _full_band()
    assert ICON_MODEL not in hidden.render_text(20).plain


@pytest.mark.parametrize("width", (10, 12, 14, 16, 18))
def test_a_hidden_segment_reads_hidden_off_the_tail_row(width, monkeypatch, tmp_path) -> None:
    """The irreducible row is a shipped row too (review round 1, MINOR).

    A parked session (remote access off) at 10-18 columns overflows every
    ladder rung — the alarm cannot be shed — so ``refresh()`` paints the TAIL
    row. ``_dropped`` is recorded when a row ships, and this path used to
    record nothing, so ``is_showing`` answered from the constructor's seed: a
    hidden ``model`` reported SHOWN off a row that painted the park alarm and
    nothing else. The forced set is now unioned in on that path; the mirror
    case (a label the tail RE-admits while ``_dropped`` still reports it
    dropped) stays as the pre-existing class the round left alone.
    """
    _set_composer_flags(monkeypatch, tmp_path, model=False)
    status = StatusLine(_dock(width), clock=FakeClock())
    status.update(model_label="test/model", cwd="/tmp", tunnel_parked=True)
    painted = status.render_text(width).plain
    assert ICON_TUNNEL in painted, painted
    assert ICON_MODEL not in painted, painted
    assert status.is_showing("model") is False


# --------------------------------------------------------------------------
# The liveness row (tui/liveness.py): present IFF the reader is not LIVE.
# --------------------------------------------------------------------------


def test_the_connection_row_is_absent_exactly_when_the_reader_is_live(monkeypatch) -> None:
    """The designer's checkable form, at the widget that paints it.

    `LIVE` renders NOTHING — a live claim is up to a budget stale by
    construction, so painting one would re-introduce the fresh confident-wrong
    statement the reader exists to remove. Every other state takes the row.
    """
    from local_operator.tui.liveness import LIVENESS_TEXT, OwnerLiveness, liveness_text

    monkeypatch.setenv("LOCAL_OPERATOR_NO_SHIMMER", "1")
    name = "a conversation whose name is long enough to be clipped at 62 cells"
    for state in OwnerLiveness:
        text = liveness_text(state, now=1_000_000.0, verified_at=1_000_000.0 - 240.0)
        status = StatusLine(_dock(62))
        status.update(connection=text, conversation_name=name)

        plain = status.render_text(62).plain
        present = name in plain or any(head in plain for head in (text.split(" · ")[0],) if head)
        assert present is (
            state is not OwnerLiveness.LIVE
        ), f"{state}: connection={text!r} painted {plain!r}"
        if state is OwnerLiveness.LIVE:
            assert text == LIVENESS_TEXT[OwnerLiveness.LIVE] == ""


def test_a_stale_row_is_muted_without_a_spinner_and_coming_keeps_the_glyph(monkeypatch) -> None:
    """Designer §5: the words carry the state, and no glyph means "silence".

    `STALE` is provisional, so it takes the row's muted register — `danger` stays
    the latch's terminal verdict — and it gets NO spinner, because a spinner
    claims something is arriving while STALE means nothing is. `COMING` is the
    opposite case and keeps the glyph the connect path already drives.
    """
    from local_operator.tui.liveness import LIVENESS_TEXT, OwnerLiveness, liveness_text

    monkeypatch.setenv("LOCAL_OPERATOR_NO_SHIMMER", "1")
    stale = liveness_text(OwnerLiveness.STALE, now=1_000_000.0, verified_at=1_000_000.0 - 240.0)
    assert stale == "Not answering · 4m"

    quiet = StatusLine(_dock(62))
    quiet.update(connection=stale, connection_muted=True)
    quiet.set_connecting(False)
    muted = quiet.render_text(62)

    loud = StatusLine(_dock(62))
    loud.update(connection="Saved · Reconnect failed · Select again to retry")
    loud.set_connecting(False)
    loud_plain = loud.render_text(62).plain

    # The STALE word survives at the designer's bound, and the row asks for no
    # more cells than it has (the band is one row and cannot wrap).
    assert "Not answering" in muted.plain
    assert cell_len(muted.plain) <= 62
    assert "Not answering" not in loud_plain

    # COMING is the opposite case and keeps the glyph the connect path drives.
    coming = StatusLine(_dock(62))
    coming.update(connection=LIVENESS_TEXT[OwnerLiveness.COMING], connection_muted=False)
    coming.set_connecting(True)
    coming._spinner_index = 2
    assert LIVENESS_TEXT[OwnerLiveness.COMING].rstrip("…") in coming.render_text(62).plain


def test_the_composed_fork_and_liveness_row_fits_and_keeps_the_age_last(monkeypatch) -> None:
    """The composition, at the sizes the reviewer measured.

    `forking · esc` and `Not answering · 4m` are COMPLEMENTARY: one says what you
    can still do, the other says why the window will not arrive. Composed they
    measured 35 of the band's 62 cells, so this is a choice rather than a
    constraint -- but composing must not move the AGE out of final position, or a
    narrow terminal starts truncating a word instead of a duration.
    """
    from local_operator.tui.liveness import OwnerLiveness, liveness_text
    from local_operator.tui.widgets.status_line import FORK_PENDING_TEXT

    monkeypatch.setenv("LOCAL_OPERATOR_NO_SHIMMER", "1")
    name = "Fix sidebar reconnect on session switch"
    composed = (
        f"{FORK_PENDING_TEXT} · "
        f"{liveness_text(OwnerLiveness.STALE, now=1_000_000.0, verified_at=1_000_000.0 - 240.0)}"
    )
    assert composed == "forking · esc · Not answering · 4m", composed

    for width in (120, 77, 62, 40):
        status = StatusLine(_dock(width))
        status.update(connection=composed, connection_muted=True, conversation_name=name)
        status.set_connecting(False)
        row = status.render_text(width).plain

        assert cell_len(row) <= width, (width, row)
        # Both facts survive at every width, and in that order.
        assert "forking" in row and "Not answering" in row, (width, row)
        assert row.index("forking") < row.index("Not answering"), (width, row)
        # THE AGE IS LAST: whatever the ellipsis eats, it is never the age while
        # the head is intact.
        if "Not answering" in row and "4m" not in row:
            assert row.rstrip().endswith(("\u2026", "…", "reconnec…")), (width, row)


# -- the operator's status command segment ----------------------------------


def test_the_custom_segment_paints_unadorned_and_clears_on_empty() -> None:
    """The script's own text, no band icon in front (scripts bring their own
    glyphs), and "" removes it — the runner sends "" on failure."""
    status, _clock = _full_band()
    status.update(custom="quota 42%")
    row = status.render_text(200).plain
    # Leftmost of the figures, nothing between the seam and the script's text.
    assert f"quota 42% {_SEP_RIGHT} {ICON_CONTEXT} 49.6%/1M" in row
    status.update(custom="")
    assert "quota" not in status.render_text(200).plain


def test_the_custom_segment_is_inert_when_unset() -> None:
    """No command configured: the band is byte-identical to before the rung."""
    status, _clock = _full_band()
    rows = {width: status.render_text(width).plain for width in range(200, 20, -7)}
    status.update(custom="")
    assert {width: status.render_text(width).plain for width in rows} == rows


def test_the_custom_segment_outlives_title_and_cost_but_not_context(
    monkeypatch,
) -> None:
    """Order: after the conversation name and cost, before the context reading.

    The operator configured this reading on purpose, so it outranks a title,
    the static settings and the re-derivable figures; the context reading
    still outranks it because it predicts compaction in THIS session.
    """
    monkeypatch.setenv("HOME", "/Users/tester")
    status, _clock = _full_band()
    status.update(custom="acct 42%")
    gone: dict[str, int] = {}
    probes = {
        "name": "Status band enric",
        "custom": "acct 42%",
        "cost": "$12.40",
        "context": "49.6%/1M",
    }
    for width in range(200, 4, -1):
        plain = status.render_text(width).plain
        for key, needle in probes.items():
            if key not in gone and needle not in plain:
                gone[key] = width
    assert gone["name"] > gone["cost"] > gone["custom"] > gone["context"], gone


def test_a_long_custom_reading_shortens_before_it_drops(monkeypatch) -> None:
    """All-or-nothing left a 41-cell hole at 80 columns (design round 1, T-1).

    Wherever the reading is painted it is whole or cut with an ellipsis, never
    below the floor; and wherever cwd survives but the reading is gone, the
    blank run between the groups is too narrow to have held the floor plus its
    seam, so no width drops it while there was room for it.
    """
    from local_operator.tui.widgets.status_line import CUSTOM_CELLS_FLOOR

    monkeypatch.setenv("HOME", "/Users/tester")
    from local_operator.tui.status_command import MAX_CELLS

    reading = "acct 5h 42% · 7d 18% · resets in 13h 12m"
    assert cell_len(reading) == MAX_CELLS
    status, _clock = _full_band()
    status.update(custom=reading)
    assert reading in status.render_text(140).plain
    seen_cut = False
    for width in range(140, 40, -1):
        plain = status.render_text(width).plain
        assert cell_len(plain) <= width
        if "local-operator" not in plain:
            continue
        if "acct" not in plain:
            hole = max(len(run) for run in re.findall(r" {2,}", plain))
            room = hole - _MIN_GROUP_GAP
            assert room < CUSTOM_CELLS_FLOOR + 3, f"dropped with {room} spare at {width}: {plain!r}"
            continue
        if reading not in plain:
            seen_cut = True
            shown = plain[plain.index("acct") :].split(f" {_SEP_RIGHT}")[0]
            assert shown.endswith("…") and cell_len(shown) >= CUSTOM_CELLS_FLOOR, shown
    assert seen_cut, "no width exercised the shortened form"


def test_a_stale_reading_takes_the_last_known_ink() -> None:
    """A held line (the script just failed) must not read as a fresh one."""
    status, _clock = _full_band()
    status.update(custom="acct 42%")

    def style_of(needle: str) -> Style:
        text = status.render_text(200)
        start = text.plain.index(needle)
        style = next(span.style for span in text.spans if span.start <= start < span.end)
        assert isinstance(style, Style)
        return style

    fresh = style_of("acct 42%")
    status.update(custom_stale=True)
    stale = style_of("acct 42%")
    assert fresh != stale
    assert stale == Style(color=theme_mod.semantic_color("muted"), italic=True)
    assert fresh.color == stale.color and not fresh.italic


def test_the_custom_rung_is_in_every_ladder_and_bounded() -> None:
    for ladder in (
        _DROP_LADDER,
        _DROP_LADDER_QUIET,
        _DROP_LADDER_ESTIMATE,
        _DROP_LADDER_QUIET_ESTIMATE,
    ):
        assert "custom" in ladder
        assert ladder.index("shorten-custom") == ladder.index("custom") - 1
    assert "custom" not in _UNBOUNDED_RUNGS
    assert _DROP_LADDER.index("cost") < _DROP_LADDER.index("custom") < _DROP_LADDER.index("cwd")


def test_command_facts_are_what_the_band_shows() -> None:
    status, _clock = _full_band()
    facts = status.command_facts()
    assert facts["model_label"] == "openrouter/moonshotai/kimi-k2-thinking"
    assert facts["context_tokens"] == 496_000
    assert facts["context_window"] == 1_000_000
    assert facts["cost"] == "$12.40"


# ---------------------------------------------------------------------------
# Saver segment — presence IS the message (design round 2, D1/D2/D3)
# ---------------------------------------------------------------------------


def _saver_band(width: int, value: str) -> StatusLine:
    status = StatusLine(_dock(width), clock=FakeClock())
    status.update(model_label="openai/gpt-5.4", cwd="/Users/tester/work", saver=value)
    return status


def _band_text(status: StatusLine, width: int) -> str:
    return status.render_text(width).plain


def test_saver_off_paints_nothing_at_all() -> None:
    """Off is ABSENT, not reserved (D1).

    The shipped round-1 band painted ``ICON_SAVER`` with an empty value in every
    session for every user — a dim smudge that told a reader nothing, and the
    only segment in the band that painted without a reading. Every other
    segment is gated on a non-empty value; this pins Saver to the same rule.
    """
    off = _saver_band(120, "")
    text = _band_text(off, 120)
    assert ICON_SAVER not in text
    assert "saver" not in text


def test_saver_on_paints_its_word_and_the_mark() -> None:
    text = _band_text(_saver_band(120, "saver"), 120)
    assert ICON_SAVER in text and "saver" in text


def test_the_saver_mark_is_not_the_read_tool_icon() -> None:
    """Design D3: ``≡`` is ``PLAIN_TOOL_ICONS["read"]`` on the same screen."""
    from local_operator.tui.glyphs import PLAIN_TOOL_ICONS

    assert ICON_SAVER not in PLAIN_TOOL_ICONS.values()


def test_the_band_is_one_row_at_every_width_in_both_states() -> None:
    for width in (80, 100, 120, 140):
        for value in ("", "saver"):
            row = _saver_band(width, value).render_text(width).plain
            assert "\n" not in row, (width, value)


def test_saver_sheds_beside_fast_not_under_duration() -> None:
    """Design D2: the old rung lost the indicator at 80 columns while `fast` stayed."""
    ladder = _DROP_LADDER
    assert ladder.index("saver") > ladder.index("fast")
    assert ladder.index("saver") - ladder.index("fast") == 1


# -- the completion gate's caption -------------------------------------------


def test_the_band_says_verifying_while_the_completion_gate_runs() -> None:
    """``working`` is the generic live word; inside the host's check the band
    names WHAT it is doing. Shimmer off, so the caption is spelled out."""
    status = StatusLine(_dock(200))
    status.update(streaming=True)
    assert status._activity_caption() == "working"
    status.update(verifying=True)
    assert status._activity_caption() == "verifying"
    assert status._verifying is True
    status.update(verifying=False)
    assert status._activity_caption() == "working"
