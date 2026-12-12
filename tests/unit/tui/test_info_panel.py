"""``/info``'s rendered screen: useful before the worker, honest afterwards.

Assertions are over ``render_lines_for_test()`` — the plain strings a user
actually reads — rather than over the ``Text`` objects, following
``UsagePanel``/``SessionPickerScreen``'s existing test helpers. The pilot tests
at the bottom drive the REAL ``OperatorApp`` (the one that loads
``local_operator.tcss``), because a lightweight host declares no ``CSS_PATH``
and could not show a stylesheet problem at all.
"""

from __future__ import annotations

import re
import time
from dataclasses import replace
from typing import Any

import pytest
from textual.binding import Binding

from local_operator.info.collect import LiveState, collect_live
from local_operator.info.model import (
    UNKNOWN,
    AgentsInfo,
    EnvInfo,
    InfoSnapshot,
    InstallInfo,
    ProcessInfo,
    SessionLine,
    SessionsInfo,
    SubagentLine,
)
from local_operator.session.runtime.types import (
    BUILD_DRAIN_PROGRESS_S,
    LEAVING_FOR_BUILD,
    LEAVING_FOR_BUILD_OVERDUE,
    LEAVING_ON_SIGNAL,
    SIGNAL_DRAIN_S,
    bound_text,
)
from local_operator.tui.widgets.info_panel import (
    INFO_COPY_KEY,
    InfoScreen,
    build_info_report,
)
from tests.unit.tui.test_app_pilot import FakeSession, _factory
from tests.unit.tui.test_slash_echo import _boot, _submit


def _live(**overrides: object) -> LiveState:
    base: dict[str, Any] = dict(
        session_id="a3f9c21b7e40",
        conversation_name="Investigate request latency",
        model_label="anthropic/claude-opus-5",
        kind="tui",
        theme="dusk",
        terminal_size=(100, 30),
        approval_mode="ask",
    )
    base.update(overrides)
    return LiveState(**base)


def _snapshot(**overrides: object) -> InfoSnapshot:
    base: dict[str, Any] = dict(
        install=InstallInfo(
            version="0.51.6",
            kind="uv-tool",
            prefix="/opt/uv/tools/local-operator",
            executable="/opt/uv/tools/local-operator/bin/python",
            python_version="3.12.13",
            python_implementation="CPython",
            platform="macOS-26.6.2-arm64",
            machine="arm64",
            latest_known="0.51.6",
            latest_age_s=1800.0,
        ),
        process=ProcessInfo(
            pid=4243,
            session_id="a3f9c21b7e40",
            conversation_name="Investigate request latency",
            cwd="/tmp/work",
            model_label="anthropic/claude-opus-5",
            config_dir="/tmp/cfg",
            cache_dir="/tmp/cache",
            agent_home="/tmp/home",
            log_dir="/tmp/logs",
            control_port=51234,
            protocol=5,
            uptime_s=840.0,
            kind="tui",
        ),
        sessions=SessionsInfo(
            lines=(
                SessionLine(
                    pid=4243,
                    kind="tui",
                    state="live",
                    session_id="a3f9c21b7e40",
                    conversation_name="Investigate request latency",
                    cwd="/tmp/work",
                    model_label="anthropic/claude-opus-5",
                    uptime_s=840.0,
                    rss_bytes=190_000_000,
                    is_self=True,
                ),
            ),
            total=1,
            live=1,
        ),
        agents=AgentsInfo(profiles=20, teams=3),
        env=EnvInfo(theme="dusk", term="xterm-256color", terminal_size=(100, 30), guides=2),
        captured_at=time.time(),
    )
    base.update(overrides)
    return InfoSnapshot(**base)


def _binding_keys() -> set[str]:
    """Declared keys, however each BINDINGS entry is spelled.

    Textual accepts both ``Binding`` objects and bare tuples in a ``BINDINGS``
    list, so reading ``.key`` off every entry is only correct by accident of
    what this class happens to use today.
    """
    keys: set[str] = set()
    for binding in InfoScreen.BINDINGS:
        keys.add(binding.key if isinstance(binding, Binding) else binding[0])
    return keys


def _lines(snapshot: InfoSnapshot | None, live: LiveState | None = None, width: int = 83):
    return build_info_report(snapshot, live or _live(), width).plain.split("\n")


def _text(snapshot: InfoSnapshot | None, live: LiveState | None = None, width: int = 83) -> str:
    return "\n".join(_lines(snapshot, live, width))


def test_a_draining_session_says_so_instead_of_busy() -> None:
    """UX round 2, U8: the drain must reach the surface the operator is typing in.

    ``SessionLine.leaving`` was populated by this PR and rendered nowhere, so
    ``/info`` printed an ordinary ``busy`` beside a session that had already
    been signalled — while ``lop sessions`` and the refresh receipt said
    otherwise about the same runtime. That is the invisibility U1/U2 removed,
    surviving on the one fleet surface a user reads WITHOUT leaving the app.

    Asserted on the rendered strings, and asserted as a REPLACEMENT rather than
    an addition: the phrase already says the runtime is working, so printing
    ``busy`` beside it would be two facts where there is one.

    The phrase is placed before the facts this section sheds, so it is the
    SECOND-TO-LAST item to go on a narrow frame — pinned here at a width where
    the memory figure and the uptime are already gone.
    """
    line = SessionLine(
        pid=4244,
        kind="daemon",
        state="live",
        session_id="b1f2c3d4e5f6",
        conversation_name="uxtuidrain",
        model_label="test/mock",
        uptime_s=10.0,
        rss_bytes=125_000_000,
        # A draining runtime IS busy. Both fields set is the real shape, not a
        # contrived one — the record publishes exactly this pair.
        busy=True,
        leaving=LEAVING_ON_SIGNAL,
    )
    snapshot = _snapshot(sessions=SessionsInfo(lines=(line,), total=1, live=1))

    wide = _text(snapshot)
    assert LEAVING_ON_SIGNAL in wide, wide
    assert "busy" not in wide, wide

    narrow = _text(snapshot, width=70)
    assert LEAVING_ON_SIGNAL in narrow, narrow

    # And an ordinary busy session is untouched: no phrase, and the word it has
    # always carried.
    ordinary = _text(
        _snapshot(sessions=SessionsInfo(lines=(replace(line, leaving=""),), total=1, live=1))
    )
    assert "busy" in ordinary, ordinary
    assert "signalled" not in ordinary, ordinary


def test_a_held_runtime_that_is_STILL_BEATING_says_so_too() -> None:
    """D6 (round 2): the held word must not be gated on the state word's branch.

    A held runtime whose heartbeat is FRESH classifies ``live``, and that is the PROGRESS
    leg's own shape rather than a contrived state: the loop that re-arms the timer is the
    loop that publishes the record's beat. The first version appended the held clause
    inside the ``state != "live"`` arm, so this row rendered identically to the healthy
    one beside it — same glyph, same ink, counted ``live`` in the header — while
    ``lop sessions`` named the state and the remedy for the same record.
    """
    from local_operator.tui.widgets.info_panel import HELD_STATE_WORD

    beating = SessionLine(
        pid=4243,
        state="live",
        session_id="b1f2c3d4e5f6",
        conversation_name="heldandbeating",
        model_label="test/mock",
        uptime_s=5.0,
        rss_bytes=125_000_000,
        busy=True,
        stall_held=True,
    )
    text = _text(_snapshot(sessions=SessionsInfo(lines=(beating,), total=1, live=1)))
    assert HELD_STATE_WORD in text, f"a held runtime with a fresh beat renders as healthy: {text}"

    # The LIVENESS FENCE (D8) is asserted where it lives — the collector, which is the
    # only layer that knows a pid's state; the panel renders whatever the line carries,
    # so a cell here could only test its own fixture.


def test_a_held_runtime_says_so_beside_its_state() -> None:
    """D1: the panel is where a stalled-but-alive runtime has to be visible.

    Rendered through the real builder at full width and at the narrow width, because
    the meta ladder sheds from the right: the held clause sits immediately before the
    state word so it survives the shed, and it is what separates "not answering"
    (which reads as "still settling") from a row whose bound has already fired and
    will not resolve without a person.
    """
    from local_operator.tui.widgets.info_panel import HELD_STATE_WORD

    held = SessionLine(
        pid=4242,
        state="wedged",
        session_id="a1b2c3d4e5f6",
        conversation_name="heldsession",
        model_label="test/mock",
        uptime_s=10.0,
        rss_bytes=125_000_000,
        stall_held=True,
    )
    snapshot = _snapshot(sessions=SessionsInfo(lines=(held,), total=1, live=0, wedged=1))

    wide = _text(snapshot)
    assert HELD_STATE_WORD in wide, wide
    assert "not answering" in wide, wide

    narrow = _text(snapshot, width=70)
    assert HELD_STATE_WORD in narrow, (
        "the held clause must survive the shed: it is the one fact that changes what "
        f"the reader may do next, and it is gone at 70 columns: {narrow}"
    )

    # And a runtime that is merely not answering keeps the word it has always had.
    ordinary = _text(
        _snapshot(
            sessions=SessionsInfo(
                lines=(replace(held, stall_held=False),), total=1, live=0, wedged=1
            )
        )
    )
    assert HELD_STATE_WORD not in ordinary, ordinary
    assert "not answering" in ordinary, ordinary


# -- the loading frame --------------------------------------------------------


def test_loading_frame_is_already_useful() -> None:
    """Invariant #15: the live half paints before the ~900 ms probe returns.

    This is what makes push-screen-then-fill correct rather than merely fast:
    the frame the user gets immediately already answers "which session am I in
    and on what model".
    """
    body = _text(None)
    assert "checking…" in body
    assert "a3f9c21b7e40" in body
    assert "anthropic/claude-opus-5" in body
    # Every section header is present from frame one; a missing section reads as
    # a rendering bug rather than as a pending read.
    for header in ("Install", "This session", "Agents and subagents", "Environment"):
        assert header in body


def test_all_default_snapshot_renders_without_raising() -> None:
    """Invariant #17: an all-defaults snapshot is a screen, not a traceback."""
    body = _text(InfoSnapshot())
    assert "Install" in body and "Environment" in body
    assert "unavailable" in body


# -- the populated frame ------------------------------------------------------


def test_populated_frame_carries_the_identifying_facts() -> None:
    body = _text(_snapshot())
    assert "0.51.6" in body
    assert "uv tool" in body or "uv-tool" in body
    assert "Install path" in body
    assert "1 live · 1 total" in body
    assert "this session" in body


def test_the_self_row_says_so() -> None:
    """A one-row list otherwise raises "is that me, or someone else?"."""
    assert "this session" in _text(_snapshot())


def test_config_and_cache_directories_are_shown_side_by_side() -> None:
    """The divergence AGENTS.md documents is only visible if both are drawn."""
    body = _text(_snapshot())
    assert "Config dir" in body and "Cache dir" in body


def test_the_version_row_never_claims_up_to_date_from_an_unknown() -> None:
    """Three distinct states, never collapsed into two."""
    unknown = _snapshot(
        install=InstallInfo(version="0.51.6", kind="pip", latest_known=None, latest_age_s=None)
    )
    assert "never checked" in _text(unknown)

    stale = _snapshot(
        install=InstallInfo(
            version="0.51.6", kind="pip", latest_known="0.51.6", latest_age_s=9 * 60 * 60
        )
    )
    assert "stale" in _text(stale)


def test_an_available_update_renders_the_remedy_whole() -> None:
    """``— /update`` is dropped WHOLE when it does not fit: ``/upd…`` is an
    instruction nobody can follow."""
    behind = _snapshot(
        install=InstallInfo(
            version="0.51.6", kind="uv-tool", latest_known="0.52.0", behind=True, latest_age_s=60.0
        )
    )
    wide = _text(behind, width=120)
    assert "latest is v0.52.0 — /update" in wide

    narrow = _text(behind, width=40)
    assert "/upd…" not in narrow
    assert "v0.52.0" in narrow


@pytest.mark.parametrize("locale", ["en", "fr", "zh-CN", "ur"])
@pytest.mark.parametrize("compact", [False, True])
def test_update_status_copy_follows_live_locale_and_cell_width(locale: str, compact: bool) -> None:
    """Exercise the actual behind-install row, including a live language move.

    Fit is measured before bidi projection: CJK cells are not code points, and
    cropping a projected Urdu isolate would leave the terminal direction open.
    """
    from rich.cells import cell_len

    from local_operator.i18n.keys import tui_welcome
    from local_operator.i18n.text import active_locale, set_active_locale, tr_record
    from local_operator.tui.i18n_status import localized_display
    from local_operator.tui.widgets.info_panel import (
        _Body,
        _install_section,
        semantic_style,
    )
    from local_operator.tui.widgets.transcript import NOTICE_GLYPHS

    version = "0.52.0"
    snapshot = _snapshot(install=InstallInfo(version="0.51.6", latest_known=version, behind=True))
    original = active_locale()
    resolve = tr_record("tui.welcome")
    prefix = f"  {NOTICE_GLYPHS['warning']} "
    try:
        # Reuse the snapshot and module across locale changes, rather than
        # constructing an isolated translator that cannot expose stale copy.
        for language in ("en", locale, "en"):
            set_active_locale(language)
            assert active_locale() == language
            full = resolve(tui_welcome.status_update(version=version))
            short = resolve(tui_welcome.status_update_short(version=version))
            width = cell_len(prefix + full.text) - (1 if compact else 0)
            expected = short if compact else full
            assert cell_len(prefix + short.text) <= width
            body = _Body(width)
            _install_section(body, snapshot, False)
            row = next(line for line in body.lines if line.plain.startswith(prefix))
            painted = localized_display(
                expected.text,
                source_locale=expected.source_locale,
                technical_literals=(version, "/update"),
            ).plain
            assert row.plain == prefix + painted, (language, compact, width)
            assert any(
                span.start == 0
                and span.end == len(row.plain)
                and span.style == semantic_style("warning")
                for span in row.spans
            )
            assert version in row.plain
            assert ("/update" in row.plain) is (not compact)
    finally:
        set_active_locale(original)


# -- the subagent tree --------------------------------------------------------


def test_tree_renders_nested_labels_indented_by_depth() -> None:
    """Invariant #16, and the ``└``-only alphabet §5.2 specifies."""
    agents = AgentsInfo(
        running=2,
        max_depth=2,
        tree=(
            SubagentLine(job_id="j1", label="reviewer", status="running", depth=0),
            SubagentLine(job_id="j2", label="scout", status="running", depth=1),
            SubagentLine(job_id="j3", label="coder", status="completed", depth=2),
        ),
    )
    lines = _lines(_snapshot(agents=agents))
    # Rendered labels are launch-normalized natural forms (#5163): the raw
    # ``reviewer``/``scout``/``coder`` slugs render capitalized.
    reviewer = next(line for line in lines if "Reviewer" in line)
    scout = next(line for line in lines if "Scout" in line)
    coder = next(line for line in lines if "Coder" in line)

    assert reviewer.index("Reviewer") < scout.index("Scout") < coder.index("Coder")
    assert "└" in scout and "└" in coder
    # No ├ and no │ continuation runs, at any depth: that is a match to how
    # /analytics and /session already draw their trees.
    assert "├" not in "\n".join(lines)
    assert "│" not in "\n".join(lines)


def test_tree_depth_overflow_is_summarised_not_indented_off_the_card() -> None:
    agents = AgentsInfo(
        running=1,
        max_depth=5,
        deeper=3,
        tree=(SubagentLine(job_id="j1", label="reviewer", status="running", depth=0),),
    )
    assert "+3 deeper" in _text(_snapshot(agents=agents))


def test_empty_tree_reads_as_a_fact_not_as_a_broken_screen() -> None:
    """Invariant: the header is present, the meta is a WORD, the body explains."""
    body = _text(_snapshot(agents=AgentsInfo(profiles=20, teams=3)))
    assert "Agents and subagents" in body
    assert "none running" in body
    assert "0 running" not in body  # a zero in a count column reads as a failure
    assert "No subagents have been launched in this session." in body


def test_the_tree_section_states_the_cross_session_boundary() -> None:
    """Invariant #19: a tree on screen must not read as a fleet-wide view."""
    agents = AgentsInfo(
        running=1, tree=(SubagentLine(job_id="j", label="reviewer", status="running"),)
    )
    body = _text(_snapshot(agents=agents))
    assert "only this session's is visible" in body


def test_settled_is_labelled_as_retained() -> None:
    """A count that silently under-reports must say what it counts."""
    agents = AgentsInfo(running=1, queued=0, settled=4)
    assert "settled (retained)" in _text(_snapshot(agents=agents), width=120)


def test_at_capacity_is_surfaced() -> None:
    agents = AgentsInfo(running=4, max_running=4, at_capacity=True)
    assert "at capacity" in _text(_snapshot(agents=agents), width=120)


# -- degraded states ----------------------------------------------------------


def test_an_unavailable_section_replaces_its_header() -> None:
    """``/session``'s proven ``Ledger unavailable`` shape."""
    body = _text(_snapshot(sessions=SessionsInfo(available=False)))
    assert "Sessions unavailable" in body
    assert "Could not scan the session registry" in body


def test_degraded_probes_are_named_with_their_reason() -> None:
    snapshot = _snapshot(degraded=(("env.browser", "OSError: no such file"),))
    body = _text(snapshot)
    assert "Could not read" in body
    assert "env.browser" in body
    assert "OSError" in body


def test_a_field_that_could_not_be_read_says_unavailable_not_blank() -> None:
    body = _text(_snapshot(install=InstallInfo()))
    assert "unavailable" in body
    # Never these: a missing row is worse than an unavailable one, because the
    # reader cannot tell whether the field does not apply or the screen broke.
    assert "None" not in body
    assert "N/A" not in body


def test_mcp_settling_says_connecting_and_not_a_failure_tally() -> None:
    """Invariant #18: naming a server failed mid-handshake makes a false bug."""
    env = EnvInfo(mcp_configured=3, mcp_connected=1, mcp_failed=2, mcp_settling=True)
    body = _text(_snapshot(env=env), width=120)
    assert "still connecting" in body
    assert "2 failed" not in body


def test_settled_mcp_failures_are_named_with_their_message() -> None:
    env = EnvInfo(
        mcp_configured=2,
        mcp_connected=1,
        mcp_failed=1,
        mcp_settling=False,
        mcp_failures=(("github", "command not found: gh"),),
    )
    body = _text(_snapshot(env=env), width=120)
    assert "1 failed" in body
    assert "github: command not found: gh" in body


def test_build_skew_across_live_sessions_is_called_out() -> None:
    sessions = SessionsInfo(
        lines=(SessionLine(pid=1, state="live", conversation_name="a"),),
        total=1,
        live=1,
        build_skew=True,
    )
    assert "more than one build" in _text(_snapshot(sessions=sessions))


# -- width behaviour ----------------------------------------------------------


@pytest.mark.parametrize("width", [38, 50, 65, 83, 128, 160])
def test_no_line_exceeds_the_card_at_any_width(width: int) -> None:
    """The acceptance criterion for the layout: nothing overflows the card.

    A row that overflows folds onto a second unindented line, which reads as a
    separate record — the fault every shed rule on these screens exists to
    avoid.
    """
    from rich.cells import cell_len

    for line in _lines(_snapshot(), width=width):
        assert cell_len(line) <= max(38, width), repr(line)


@pytest.mark.parametrize("width", [60, 65, 70, 83, 100, 128])
def test_a_session_rows_meta_never_crops_mid_item(width: int) -> None:
    """The acceptance criterion for §3.4, and a real defect found by a frame.

    A session meta is a ``·``-joined list, so a plain crop lands MID-ITEM: at 65
    cells the self row ended ``… · b``, half of ``busy``. That is the ``8.8k
    thin`` fault the existing ``/session`` screen has, and the whole reason
    ``/info`` uses a shed ladder rather than a truncate. Dropping a whole item
    is legible; half of one is not.
    """
    sessions = SessionsInfo(
        lines=(
            SessionLine(
                pid=4243,
                state="live",
                kind="tui",
                conversation_name="Investigate request latency",
                uptime_s=840.0,
                rss_bytes=190_000_000,
                busy=True,
                is_self=True,
            ),
        ),
        total=1,
        live=1,
    )
    row = next(
        line for line in _lines(_snapshot(sessions=sessions), width=width) if "Investigate" in line
    )
    tail = row.rstrip()
    # Every rendered item is complete: no trailing separator, and no partial
    # word after the last one.
    assert not tail.endswith("·")
    for fragment in ("this session", "228 MB", "190 MB", "busy", "14m"):
        # A fragment either appears whole or not at all — never a prefix of it.
        for cut in range(1, len(fragment)):
            partial = fragment[:cut]
            if tail.endswith(" " + partial) or tail.endswith("· " + partial):
                raise AssertionError(f"{fragment!r} cropped to {partial!r} at width {width}")


def test_narrow_frames_shed_notes_rather_than_cropping_them_mid_word() -> None:
    """The existing ``/session`` screen crops ``8.8k thin`` at 80 columns.

    ``/info`` must not inherit that: below ``_NOTE_MIN`` a plain note is shed
    whole and a laddered note falls to its shortest rung.
    """
    narrow = _text(_snapshot(), width=45)
    assert "non-editable; `lop-update` rebuilds it" not in narrow
    # The FACT survives at every width even when its qualifier does not.
    assert "0.51.6" in narrow


# -- the screen ---------------------------------------------------------------


def test_screen_render_lines_for_test_matches_the_builder() -> None:
    screen = InfoScreen(_live(), _snapshot())
    assert any("0.51.6" in line for line in screen.render_lines_for_test())


def test_copy_key_is_the_shared_constant_not_a_second_literal() -> None:
    """One gesture for "copy this surface out" across the app."""
    from local_operator.tui.widgets.aside_panel import ASIDE_COPY_KEY

    assert INFO_COPY_KEY == ASIDE_COPY_KEY == "ctrl+r"
    assert INFO_COPY_KEY in _binding_keys()


def test_screen_has_no_metric_toggle() -> None:
    """``/info`` has nothing to plot, so ``t`` must not be advertised or bound."""
    assert "t" not in _binding_keys()


# -- pilot: the real app ------------------------------------------------------


@pytest.mark.asyncio
async def test_slash_info_opens_and_closes_the_screen() -> None:
    """Invariant #20, on the real ``OperatorApp`` and through the real editor."""
    from local_operator.tui.app import OperatorApp

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _submit(pilot, app, "/info")
        screen = app.screen
        assert isinstance(screen, InfoScreen)

        # The frame is useful BEFORE the worker lands.
        assert any("Install" in line for line in screen.render_lines_for_test())

        await app.workers.wait_for_complete()
        await pilot.pause()
        assert screen.snapshot is not None

        await pilot.press("escape")
        await pilot.pause()
        assert type(app.screen).__name__ != "InfoScreen"


@pytest.mark.asyncio
async def test_slash_info_with_an_argument_is_refused_without_a_screen() -> None:
    """The ``_cmd_analytics``/``_cmd_session`` rejection rule: nothing ran, so
    the boot composition must survive it."""
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.transcript import NoticeBlock, TranscriptView

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _submit(pilot, app, "/info extra")
        assert type(app.screen).__name__ != "InfoScreen"
        notices = [
            block._text
            for block in app.query_one(TranscriptView).blocks()
            if isinstance(block, NoticeBlock)
        ]
        assert any("takes no arguments" in text for text in notices)


@pytest.mark.asyncio
async def test_the_screen_does_not_make_the_app_screen_scrollable() -> None:
    """Design acceptance #6: the BODY scrolls, the screen does not.

    A screen-level scrollbar costs two cells of width and reflows the transcript
    behind the overlay — a pre-existing fault a previous round found this way.
    """
    from local_operator.tui.app import OperatorApp

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _submit(pilot, app, "/info")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.screen.virtual_size == app.screen.size


@pytest.mark.asyncio
async def test_two_consecutive_settled_frames_are_identical() -> None:
    """Design acceptance #5: no post-paint reflow and no animation.

    A first frame that differs from the settled frame is motion the user sees,
    and it would make two screenshots of one state disagree.
    """
    from local_operator.tui.app import OperatorApp

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _submit(pilot, app, "/info")
        await app.workers.wait_for_complete()
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, InfoScreen)
        first = screen.render_lines_for_test()
        await pilot.pause()
        await pilot.pause()
        assert screen.render_lines_for_test() == first


@pytest.mark.asyncio
async def test_copy_puts_the_redacted_export_on_the_clipboard() -> None:
    from pathlib import Path

    from local_operator.tui.app import OperatorApp

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _submit(pilot, app, "/info")
        await app.workers.wait_for_complete()
        await pilot.pause()

        copied: list[str] = []
        app.copy_to_clipboard = lambda text: copied.append(text)  # type: ignore[method-assign]
        await pilot.press(INFO_COPY_KEY)
        await pilot.pause()

        assert copied, "ctrl+r must write to the clipboard, not silently no-op"
        payload = copied[0]
        assert "local-operator" in payload
        assert "## Install" in payload
        assert str(Path.home()) not in payload


@pytest.mark.asyncio
async def test_live_capture_reads_the_session_subagent_graph() -> None:
    """The tree comes from the LIVE capture, so it is on the first frame."""

    class _Node:
        job_id = "j1"
        label = "reviewer"
        parent_job_id = None
        status = "running"
        agent_role = "reviewer"
        effort = ""
        session_id = None
        live = True

    class _Comms:
        def nodes(self):
            return [_Node()]

    session = FakeSession()
    session.subagent_comms = _Comms()  # type: ignore[attr-defined]
    live = collect_live(session, theme="dusk", size=(100, 30))
    assert live.running == 1
    assert [node.label for node in live.tree] == ["reviewer"]
    assert "Reviewer" in _text(None, live)


# -- the resolved import path -------------------------------------------------


def test_a_matching_import_path_is_shown_without_a_warning() -> None:
    healthy = _snapshot(
        install=InstallInfo(
            version="0.51.6",
            kind="uv-tool",
            prefix="/opt/uv/tools/local-operator",
            import_path="/opt/uv/tools/local-operator/lib/python3.12/"
            "site-packages/local_operator",
            import_path_foreign=False,
        )
    )
    body = _text(healthy, width=120)
    assert "Running code" in body
    assert "shadowing" not in body
    assert "not under the install path" not in body


def test_a_shadowed_install_is_flagged_as_a_warning_not_an_unavailable() -> None:
    """The ``launch.py:287`` trap made visible.

    ``/reload`` does not fix it and every other field on the screen still
    describes the install, so this must be loud rather than dim: the reader is
    being told that the code executing is not the code they think it is.
    """
    shadowed = _snapshot(
        install=InstallInfo(
            version="0.51.6",
            kind="uv-tool",
            prefix="/opt/uv/tools/local-operator",
            import_path="/Users/x/repos/local-operator/local_operator",
            import_path_foreign=True,
        )
    )
    body = _text(shadowed, width=120)
    assert "not under the install path" in body
    assert "shadowing the install" in body
    # Not treated as a failed read: nothing failed, and calling it unavailable
    # would understate a state the user has to act on.
    assert "Running code           unavailable" not in body


def test_an_editable_checkout_is_named_as_expected_rather_than_alarming() -> None:
    """The one legitimate divergence: an editable install IS the checkout."""
    editable = _snapshot(
        install=InstallInfo(
            version="0.51.6",
            kind="editable",
            prefix="/Users/x/repos/local-operator/.venv",
            import_path="/Users/x/repos/local-operator/local_operator",
            import_path_foreign=True,
        )
    )
    body = _text(editable, width=120)
    assert "expected for an editable checkout" in body
    assert "shadowing" not in body


# -- inherited invariant: an absent measurement is never a measured zero ------


def test_an_absent_measurement_is_never_rendered_as_a_measured_zero() -> None:
    """``/session``'s standing invariant, inherited explicitly.

    ``session_panel``'s ``_timing_rows`` / ``_gauge_row`` / ``_group_rows`` all
    encode one rule — "an absent sample is not a fast one" — and it is exactly
    as load-bearing here, because most of this screen's fields are read from
    subsystems that legitimately answer "I do not know":

    * a cached-only PyPI read on a COLD cache is ``None``, and must say
      ``unknown``; printing "latest" from it tells a user on a broken network
      they are up to date;
    * an unreadable ``.lop-source`` is ``None``, and must not become an empty
      source line that reads as a PyPI wheel;
    * an unmeasurable build age is ``None``, and must not render as ``0s ago``,
      which claims the install was written this second.

    The failure mode this guards is a PLAUSIBLE wrong answer, which is worse
    than a visible gap: a reader cannot tell a real zero from a failed read.
    """
    unknown = _snapshot(
        install=InstallInfo(
            version="0.51.6",
            kind="uv-tool",
            latest_known=None,
            latest_age_s=None,
            build_age_s=None,
            is_git_snapshot=True,
            source_ref="",
        )
    )
    body = _text(unknown, width=120)

    assert "never checked" in body
    # None of the zero-shaped spellings of "we did not measure it".
    for forbidden in ("0s ago", "checked 0s ago", "0m ago", "latest · checked"):
        assert forbidden not in body, forbidden
    # The build-age row is OMITTED rather than rendered as a zero age, and the
    # source row still names the snapshot without inventing a ref.
    assert "Built" not in body
    assert "git snapshot" in body
    assert "@ " not in body  # no empty ref stub


def test_a_zero_that_was_actually_measured_still_renders() -> None:
    """The invariant is about ABSENCE, not about suppressing real zeros.

    A machine with genuinely no MCP servers configured, or a genuinely fresh
    build, must still say so — otherwise the rule above would turn into a second
    way of hiding facts.
    """
    measured = _snapshot(
        install=InstallInfo(version="0.51.6", kind="pip", build_age_s=0.0),
        env=EnvInfo(mcp_configured=0),
    )
    body = _text(measured, width=120)
    assert "Built" in body
    assert "none configured" in body


def test_unknown_uptime_is_not_rendered_as_zero_elapsed() -> None:
    unknown = _snapshot(process=_snapshot().process.__class__(session_id="x", uptime_s=None))
    assert "0s ago" not in _text(unknown, width=120)


def test_the_shadowed_row_explains_why_a_passive_row_earns_its_space() -> None:
    """The failure is SILENT and TOTAL, so the row has to say so.

    Confirmed live rather than hypothesised: several sessions on this machine
    run with a cwd inside a checkout of this repo, and
    ``session/runtime/launch.py`` spawns with ``-m`` and no ``cwd=``.
    """
    shadowed = _snapshot(
        install=InstallInfo(
            version="0.51.6",
            kind="uv-tool",
            prefix="/opt/uv/tools/local-operator",
            import_path="/Users/x/repos/local-operator/local_operator",
            import_path_foreign=True,
        )
    )
    body = _text(shadowed, width=120)
    assert "Nothing will error" in body
    assert "/reload does not" in body


def test_an_editable_checkout_gets_no_alarm_row() -> None:
    """The benign divergence keeps its explanatory note and loses the warning."""
    editable = _snapshot(
        install=InstallInfo(
            version="0.51.6",
            kind="editable",
            prefix="/Users/x/repos/local-operator/.venv",
            import_path="/Users/x/repos/local-operator/local_operator",
            import_path_foreign=True,
        )
    )
    body = _text(editable, width=120)
    assert "expected for an editable checkout" in body
    assert "not under the install path above" not in body
    assert "Nothing will error" not in body


class _StubApp:
    """The app surface these actions touch. Not an `OperatorApp`.

    The pilot tests below drive the real app; these three assert a decision the
    action makes before it reaches the app, so a stub keeps them fast and makes
    the assertion about the action rather than about the frame.
    """

    def __init__(
        self,
        refreshes: list[object],
        notices: list[tuple[str, str]] | None = None,
    ) -> None:
        self._refreshes = refreshes
        self._notices = notices if notices is not None else []

    def refresh_info_screen(self, screen: object) -> None:
        self._refreshes.append(screen)

    def _system_notice(self, message: str, kind: str = "info") -> None:
        self._notices.append((message, kind))

    def bell(self) -> None:
        pass

    def _put_on_clipboard(self, text: str, owner: object | None = None) -> None:
        pass


def test_currency_is_never_claimed_from_an_unreadable_installed_version() -> None:
    """M3: the unknown moved to the INSTALLED side and the lie came back.

    `is_behind("", latest)` is False by design, so a failed version probe beside
    a cached NEWER release reported currency on both surfaces. The three-state
    rule is about not collapsing "unknown" into "up to date" — it does not
    matter which half of the comparison is the unknown one, and both halves fail
    together on a broken install, which is the state /info is opened in.
    """
    from local_operator.info.render import build_export

    broken = _snapshot(
        install=InstallInfo(version="", kind="uv-tool", latest_known="0.52.0", latest_age_s=60.0)
    )
    body = _text(broken, width=120)
    export = build_export(broken)

    assert "unknown" in body
    assert "unknown" in export
    for surface, name in ((body, "screen"), (export, "export")):
        assert "latest ·" not in surface, name
        assert "up to date" not in surface, name


@pytest.mark.asyncio
async def test_refresh_returns_worker_filled_fields_to_the_loading_state() -> None:
    """U2: `r` must acknowledge within a frame, not after the ~4 s probe.

    Driven through the real app and the real binding: `Screen.app` is a
    read-only property, so this cannot be asserted against a stub, and the
    keypress is the thing under test anyway.
    """
    from local_operator.tui.app import OperatorApp

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await _submit(pilot, app, "/info")
        screen = app.screen
        assert isinstance(screen, InfoScreen)
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert screen.snapshot is not None

        # STRUCTURAL, not a race. The first version of this test pressed `r`
        # and asserted `snapshot is None` on the next line; `pilot.press`
        # awaits, so on a fast runner the worker had already published and CI
        # went red on a green tree. The property under test is "the repaint
        # happens BEFORE the handler is invoked", which is an ordering fact —
        # so observe the ordering directly rather than trying to sample a
        # window whose width is the machine's to decide (AGENTS.md: wait on the
        # event, never on the clock).
        observed: list[object] = []
        original = app.refresh_info_screen

        def _record(target: InfoScreen) -> None:
            observed.append(target.snapshot)
            original(target)

        app.refresh_info_screen = _record  # type: ignore[assignment,method-assign]
        try:
            await pilot.press("r")
        finally:
            app.refresh_info_screen = original  # type: ignore[assignment,method-assign]

        assert observed == [None], "the screen must be back to `checking…` before the re-probe"

        await app.workers.wait_for_complete()
        await pilot.pause()
        assert screen.snapshot is not None, "and refill when the probe returns"


@pytest.mark.asyncio
async def test_copying_before_the_probe_lands_says_so_rather_than_only_belling() -> None:
    """U3: on a terminal with the bell off, the refusal was completely silent."""
    from local_operator.tui.app import OperatorApp

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await _submit(pilot, app, "/info")
        screen = app.screen
        assert isinstance(screen, InfoScreen)
        screen.snapshot = None  # the loading window, deterministically

        copied: list[str] = []
        app.copy_to_clipboard = lambda text: copied.append(text)  # type: ignore[assignment]
        notices: list[str] = []
        original = app._system_notice

        def _record(message: str, kind: str = "info") -> None:
            notices.append(message)

        app._system_notice = _record  # type: ignore[assignment,method-assign]
        try:
            await pilot.press("ctrl+r")
            await pilot.pause()
        finally:
            app._system_notice = original  # type: ignore[assignment,misc]

        assert not copied, "nothing to copy yet"
        assert notices, "a silent refusal lets the user paste stale clipboard content"
        assert "again" in notices[0]


def test_the_shadow_label_sheds_whole_phrases_at_narrow_widths() -> None:
    """U5: `! not und…` at 45 cells communicated nothing at all."""
    shadowed = _snapshot(
        install=InstallInfo(
            version="0.51.6",
            kind="uv-tool",
            prefix="/opt/uv/tools/local-operator",
            import_path="/Users/x/repos/local-operator/local_operator",
            import_path_foreign=True,
        )
    )
    for width in (38, 45, 55, 65, 70, 83, 120):
        lines = _lines(shadowed, width=width)
        row = next((line for line in lines if line.lstrip().startswith("!")), "")
        # D1: the row must be PRESENT at every width down to the narrow floor.
        # It previously vanished at card 65 — the width this screen is specified
        # against — because the label was sized against the widest meta rung it
        # would never be shown beside, leaving amber ink as the only carrier for
        # the most consequential thing /info reports. `colour is never the only
        # carrier` is the design rule; under NO_COLOR or a monochrome paste into
        # an issue, the warning was simply invisible.
        assert row, f"the warning row vanished at card {width}"
        # And whatever survives is a WHOLE phrase, never a fragment (U5).
        assert "…" not in row, f"cropped mid-phrase at {width}: {row!r}"
        assert "not" in row and ("install path" in row or "installed tree" in row), row
        body = "\n".join(lines)
        assert "Nothing will error" in body, f"the consequence vanished at {width}"


def test_the_terminal_row_says_checking_rather_than_unavailable_while_loading() -> None:
    """U6: `—` means "we looked and could not tell" everywhere else here."""
    loading = _text(None, width=100)
    terminal_row = next(line for line in loading.split("\n") if "Terminal" in line)
    assert "checking…" in terminal_row
    assert "—" not in terminal_row


def test_the_unavailable_sessions_advice_names_the_key_that_helps() -> None:
    """U7: `r` re-runs these probes and is advertised two rows below."""
    body = _text(_snapshot(sessions=SessionsInfo(available=False)), width=100)
    assert "Press r to try again" in body
    assert "Close and reopen" not in body


def test_the_credentials_note_never_crops_a_key_name_mid_token() -> None:
    """D6/D3: the middle rung COUNTS the overflow; it never truncates a name.

    The rung used to be `truncate_cells(keys, 30)`, which rendered
    `ANTHROPIC_API_KEY, OPENAI_API…` at the reference width — a crop wearing a
    ladder's clothing, and the `8.8k thin` mid-token defect the spec forbids
    inheriting. A half-printed key cannot be told from `OPENAI_API_KEY_2` or a
    typo, which is exactly the ambiguity this row exists to resolve.

    Pinned because the designer mutation-tested the fix and found it UNDEFENDED:
    restoring `truncate_cells` brought `OPENAI_API…` back with 115 tests green.
    A fix nobody can break loudly is one the next ladder edit breaks silently,
    and this file is where that edit will happen.
    """
    keys = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "RADIENT_API_KEY")
    lines = _lines(_snapshot(env=EnvInfo(credential_keys=keys)), width=83)
    rows = [line for line in lines if "Credentials" in line]
    assert rows, "the Credentials row is missing entirely"
    row = rows[0]

    # The positive form: the middle rung is the name plus a COUNT.
    assert "ANTHROPIC_API_KEY +2 more" in row, row
    # And the negative form, which is what actually catches a re-crop: no key
    # name is ever followed by the ellipsis.
    assert not re.search(r"[A-Z0-9_]{3,}…", row), f"key name cropped mid-token: {row!r}"


def test_the_depth_fold_row_is_a_section_summary_not_a_child_row() -> None:
    """D6/D2: `+N deeper` hangs off nothing, so it carries no connector.

    It counts nodes below the cap ANYWHERE in the tree. Rendered at the cap's
    child indent with a `└`, it sat under whatever row happened to be last — a
    depth-0 node in the reported frame — and claimed hidden children that node
    does not have. A connector to nothing is worse than no connector.

    Pinned for the same reason as the credentials rung: the designer restored
    the misparented form and the whole suite stayed green.
    """
    tree = (
        SubagentLine(job_id="a", label="reviewer", status="running", depth=0),
        SubagentLine(job_id="b", label="scout", status="running", depth=1),
    )
    lines = _lines(_snapshot(agents=AgentsInfo(tree=tree, running=2, deeper=2)), width=150)
    rows = [line for line in lines if "deeper" in line]
    assert rows, "the fold row is missing entirely"
    row = rows[0]

    assert "└" not in row, f"the fold must not claim a parent: {row!r}"
    # Base indent — the same two cells every top-level row in the section uses,
    # not the cap's child indent.
    assert len(row) - len(row.lstrip()) == 2, f"fold is not at base indent: {row!r}"


# -- the fleet tally ----------------------------------------------------------


def _unwrapped(text: str) -> str:
    """One line, so a phrase assertion is not defeated by ``note``'s wrapping.

    ``_Body.note`` wraps at the body width and re-indents every continuation, so
    a sentence under test is routinely split mid-phrase at a width the test did
    not choose.
    """
    return " ".join(text.split())


def _fleet_sessions(**overrides: Any) -> SessionsInfo:
    base: dict[str, Any] = dict(
        lines=(),
        total=3,
        live=3,
        busy=2,
        subagents_reporting=3,
        subagents_unreported=0,
        fleet_subagents_running=5,
        fleet_subagents_queued=1,
        fleet_session_trajectories=2,
        fleet_trajectories=7,
    )
    base.update(overrides)
    return SessionsInfo(**base)


def test_the_header_answers_the_fleet_question_not_this_session_only() -> None:
    """The operator's actual question, on the header line.

    The section used to say "none running" on a host with a dozen busy windows,
    because the only number it had was this session's tree.
    """
    text = _text(_snapshot(sessions=_fleet_sessions(), agents=AgentsInfo(running=1)))
    assert "3 runtimes · 7 trajectories" in text
    assert "7 total" in text
    assert "2 sessions + 5 subagents" in text


def test_the_first_frame_shows_this_session_and_says_the_fleet_is_still_checking() -> None:
    """The tree is live (first frame); the fleet comes from the ~900 ms worker.

    So the header must not print a fleet number it does not have yet. It reuses
    ``checking…`` — the screen's ONE loading word — rather than a zero it would
    then revise upward, which is the flash this rule exists to prevent.
    """
    text = _text(None, _live(running=2))
    assert "this session: 2 running · fleet checking…" in text
    assert "7 trajectories" not in text


def test_a_quiet_fleet_says_none_running_rather_than_zero() -> None:
    """A zero in a count column reads as a failed probe; a word does not."""
    text = _text(
        _snapshot(
            sessions=_fleet_sessions(
                busy=0,
                fleet_subagents_running=0,
                fleet_session_trajectories=0,
                fleet_trajectories=0,
            ),
            agents=AgentsInfo(),
        )
    )
    assert "3 runtimes · none running" in text


def test_the_lower_bound_caveat_appears_only_when_a_session_did_not_report() -> None:
    """A permanent disclaimer is wallpaper; a conditional one is information.

    "lower bound" is the load-bearing phrase: it distinguishes "2 sessions could
    not report" from "2 sessions have no subagents" without making the reader
    cross-reference the degraded block.
    """
    mixed = _text(
        _snapshot(sessions=_fleet_sessions(subagents_unreported=2), agents=AgentsInfo(running=1))
    )
    assert "2 sessions run an older build" in mixed
    assert "lower bound" in mixed

    clean = _text(_snapshot(sessions=_fleet_sessions(), agents=AgentsInfo(running=1)))
    assert "lower bound" not in clean


def test_a_wedged_session_is_named_as_possibly_stale() -> None:
    """Its counts are real but as of its last heartbeat, and the screen says so
    rather than presenting them as current.

    The WORD changed with the copy: "wedged" invited a diagnosis the evidence
    does not support (a stale beat is authored by the runtime's own event loop),
    so the sentence says what was measured. See ``render.not_answering_clause``.
    """
    text = _text(_snapshot(sessions=_fleet_sessions(wedged=1), agents=AgentsInfo()))
    assert "1 session is not answering" in text
    assert "last heartbeat" in text


def _quiet_owner_sessions() -> SessionsInfo:
    """One quiet owner beside one working session, for the wording tests below."""
    return SessionsInfo(
        lines=(
            SessionLine(
                pid=4242,
                state="wedged",
                kind="daemon",
                conversation_name="Quiet owner",
                uptime_s=900.0,
                heartbeat_age_s=243.0,
                busy=True,
                rss_bytes=190_000_000,
            ),
            SessionLine(
                pid=4243,
                state="live",
                kind="tui",
                conversation_name="Working session",
                uptime_s=120.0,
                heartbeat_age_s=3.0,
                busy=True,
            ),
        ),
        total=2,
        live=1,
        wedged=1,
        busy=2,
    )


def test_the_quiet_owner_caveat_names_the_ladders_first_rung_and_prices_force() -> None:
    """D3, as an assertion: the rung that ACTS leads, and force is priced.

    The remedy used to be the forced stop alone, and on this state that is the
    wrong default twice over. ``control._identity_by_record`` re-reads a
    record only while its beat is inside ``HEARTBEAT_TIMEOUT_S``, so on a
    record ``classify`` has already called ``wedged`` the flag can turn no
    refusal into a stop; the rung that acts here is the PLAIN one, whose
    start-time proof ``_identity_by_start_time`` admits precisely because the
    beat has lapsed. Measured on this head's own ladder: a wedged shape (beat
    56 s stale, socket silent) -> ``lop stop --pid N`` -> ``method=sigkill``,
    while a still-beating silent owner -> plain refused, ``--force`` ->
    ``method=sigkill``; and ``_identity_by_record`` on a 120 s-stale record
    refuses on its own age gate.

    So the sentence names the in-app path that reaches the same ladder, and it
    says what forcing costs — the process is signal-stopped and its in-flight
    turn goes with it — leaving that a deliberate choice rather than the
    default advice. The measurement travels with it, because "not answering"
    without the age is a bare verdict and a stale beat does not establish what
    caused it.
    """
    body = _unwrapped(_text(_snapshot(sessions=_quiet_owner_sessions()), width=120))
    assert "1 session is not answering" in body
    assert "last runtime heartbeat 4m ago" in body
    assert "(pid 4242)" in body
    assert "'lop stop --pid 4242' asks it to stop" in body
    assert "'/stop 4242' from this screen does the same" in body
    assert "'lop stop --pid 4242 --force' signal-stops the process" in body
    assert "discarding its in-flight turn" in body
    # The old promise, gone in both directions: no claim that the graceful stop
    # is available and no claim that the owner will recover.
    assert "ends it" not in body


def _two_quiet_owners() -> SessionsInfo:
    """Two not-answering rows, so the multi-row remedy branch is reachable."""
    one = _quiet_owner_sessions()
    return SessionsInfo(
        lines=one.lines
        + (
            SessionLine(
                pid=4244,
                state="wedged",
                kind="daemon",
                conversation_name="Second quiet owner",
                uptime_s=800.0,
                heartbeat_age_s=200.0,
                rss_bytes=1_000,
            ),
        ),
        total=3,
        live=1,
        wedged=2,
        busy=2,
    )


def test_a_multi_row_clause_hands_over_a_remedy_that_fits_every_pid_it_lists() -> None:
    """N2 — up to three pids listed, one command named for an arbitrary one.

    The count is the HEADER's number and the pids are the ROWS': a snapshot
    whose two disagree must not have the caveat contradict the line it sits
    under, so the lead count follows ``sessions.wedged`` while the age and the
    pids follow the rows.
    """
    body = _unwrapped(_text(_snapshot(sessions=_two_quiet_owners()), width=140))
    assert "2 sessions are not answering" in body
    assert "(pid 4242, 4244)" in body
    assert "'lop stop --pid N', once per pid above" in body
    # No arbitrary single pid: the old sentence handed the reader 4242 while
    # three pids stood on the screen.
    assert "'lop stop --pid 4242'" not in body

    mismatched = SessionsInfo(lines=_two_quiet_owners().lines, total=4, live=1, wedged=3, busy=2)
    text = _unwrapped(_text(_snapshot(sessions=mismatched), width=140))
    # The header says 3, so the caveat says 3 and accounts for the pid it has
    # no row for — rather than reading as a second, smaller problem.
    assert "3 not answering" in text
    assert "3 sessions are not answering" in text
    assert "and 1 more" in text


def test_the_export_prints_the_measured_age_beside_the_state_token() -> None:
    """The export is read on its own, inside a bug report.

    ``[wedged]`` with no age beside it is the bare verdict the sentences here
    exist to replace, and a pasted export has no screen to cross-reference.
    """
    from local_operator.info.render import build_export

    export = build_export(_snapshot(sessions=_quiet_owner_sessions()))
    assert "1 live · 1 not answering · 2 total" in export
    row = next(line for line in export.split("\n") if "Quiet owner" in line)
    assert "[wedged]" in row, row
    assert "last heartbeat 4m ago" in row, row


def _usage_visible_sessions() -> SessionsInfo:
    """A wedged row beside a live one with usage available.

    The wedged row's figure is production's ``—``: ``collect_sessions`` samples
    usage for LIVE pids only, so a row that stopped reporting has no memory
    measurement behind it at all.
    """
    return SessionsInfo(
        lines=(
            SessionLine(
                pid=4242,
                state="wedged",
                kind="daemon",
                conversation_name="Quiet owner",
                uptime_s=900.0,
                heartbeat_age_s=243.0,
                busy=True,
            ),
            SessionLine(
                pid=4243,
                state="live",
                kind="tui",
                conversation_name="Working session",
                uptime_s=120.0,
                heartbeat_age_s=3.0,
                busy=True,
                rss_bytes=190_000_000,
            ),
        ),
        total=2,
        live=1,
        wedged=1,
        busy=2,
    )


def test_the_degraded_row_ends_on_the_facts_it_exists_for() -> None:
    """D4, as an assertion: the meta run sheds the pre-silence flag and an
    unmeasured figure rather than ending on them.

    ``busy`` is the record's activity flag from BEFORE the beat stopped, so a
    row whose whole purpose is to remove unqualified progress must not end by
    asserting activity; and ``—`` is a memory figure usage sampling never took
    for a pid that stopped reporting. Both leave the candidate list entirely,
    which is what makes the run end on the state and the measured age.
    """
    lines = _lines(_snapshot(sessions=_usage_visible_sessions()), width=110)
    quiet = next(line for line in lines if "Quiet owner" in line)
    working = next(line for line in lines if "Working session" in line)
    assert "busy" not in quiet, quiet
    assert UNKNOWN not in quiet, quiet
    assert quiet.rstrip().endswith("not answering · last heartbeat 4m ago · 15m"), quiet
    # The live row keeps both: this is a shed on the one row that cannot
    # support them, not a change to the run every row prints.
    assert "busy" in working, working
    assert "181 MB" in working, working


@pytest.mark.parametrize("width", [60, 70])
def test_a_narrow_frame_keeps_the_qualifier_on_the_row_it_qualifies(width: int) -> None:
    """D1's narrow-width half, driven through the real render.

    The header's meta is shed from the right, so by 60 columns ``1 not
    answering`` is gone from the top of the section — which is fine, and is why
    the ROW carries the same fact again. What must not happen is the row going
    quiet: a reader on a narrow terminal has to see that this session is not
    answering, ahead of the uptime and the memory figure they can do without.

    This is the row the whole visual change is about: it used to draw the same
    ``✗`` in the same ``danger`` ink as a session whose last turn failed.
    """
    from local_operator.tui.widgets.session_picker import WEDGED_MARKER

    rows = [
        line
        for line in _lines(_snapshot(sessions=_quiet_owner_sessions()), width=width)
        if "Quiet" in line
    ]
    assert len(rows) == 1, rows
    assert "not answering" in rows[0], rows[0]
    assert "last heartbeat 4m ago" in rows[0], rows[0]
    # Symbolic, not a literal: this row's glyph is ``WEDGED_MARKER``, which moved
    # off ``✗`` precisely because a stale beat is not a failed turn, so pinning
    # the character here is what let the two states share one mark.
    assert WEDGED_MARKER in rows[0], rows[0]
    # The jargon is gone from the row: the state token survives only where a
    # machine reads it (the export's brackets and the JSON), never as the word
    # a person is given for what they are looking at.
    assert "wedged" not in rows[0], rows[0]


@pytest.mark.parametrize("width", [56, 40])
def test_below_the_note_floor_the_words_survive_even_though_the_age_does_not(
    width: int,
) -> None:
    """D1's narrow half at the width the floor actually bites.

    56 cells is the body width a 70-column terminal leaves this card, and
    ``_NOTE_MIN`` sheds EVERY meta below 60 — so the row degraded to a bare
    state glyph beside a truncated name, which is the unqualified state D1
    rejected.
    The words are the irreducible fact and now have their own rung; the age and
    the memory figure are the optional details and are still shed.
    """
    rows = [
        line
        for line in _lines(_snapshot(sessions=_quiet_owner_sessions()), width=width)
        if "Quiet" in line
    ]
    assert len(rows) == 1, rows
    assert "not answering" in rows[0], rows[0]
    assert "last heartbeat" not in rows[0], rows[0]
    assert "181 MB" not in rows[0], rows[0]


@pytest.mark.parametrize("width", [56, 40])
def test_below_the_note_floor_a_draining_row_keeps_its_own_words(width: int) -> None:
    """U10: the drain is legible at the width the ladder is shed at.

    Below ``_NOTE_MIN`` every meta is shed and only ``short_meta`` survives, and
    a leaving row had none — so on the narrow shelf the state that changes what
    the operator may safely do next rendered as a bare ``● <name>``, while a
    wedged row next to it kept "not answering". The compact form carries the
    bound where the phrase has one, so the narrow reader is told both that it is
    leaving and what ends the wait — silence for the bound — and it is derived
    from the same ``SIGNAL_DRAIN_S`` the long phrase spells out.
    """

    def row(phrase: str) -> str:
        line = SessionLine(
            pid=4245,
            kind="daemon",
            state="live",
            session_id="c1d2e3f4a5b6",
            conversation_name="uxnarrow01",
            model_label="test/mock",
            uptime_s=2.0,
            rss_bytes=125_000_000,
            busy=True,
            leaving=phrase,
        )
        snapshot = _snapshot(sessions=SessionsInfo(lines=(line,), total=1, live=1))
        rows = [text for text in _lines(snapshot, width=width) if "uxnarrow" in text]
        assert len(rows) == 1, rows
        return rows[0]

    signalled = row(LEAVING_ON_SIGNAL)
    assert f"leaving (silent {bound_text(SIGNAL_DRAIN_S)})" in signalled, signalled

    # The build trigger names no bound and gets none: the phrase promises none,
    # so the compact form must not invent one.
    build = row(LEAVING_FOR_BUILD)
    assert "leaving for build" in build, build
    assert "min" not in build, build

    # The BOUNDED handover names one, and it is the whole point of its shelf form:
    # this row is the state whose consequence the reader has to act on at the
    # narrowest width, where the fleet column and the wide rung have both shed the
    # phrase (design round 1, D2).
    overdue = row(LEAVING_FOR_BUILD_OVERDUE)
    assert f"no movement {bound_text(BUILD_DRAIN_PROGRESS_S)}" in overdue, overdue


def test_a_bounded_handover_keeps_its_words_at_eighty_columns() -> None:
    """D2, as an assertion: this row used to lose EVERY word at 80 columns.

    Above ``_NOTE_MIN`` the row is drawn from the meta ladder, widest rung first,
    and the phrase has to fit the card on its own before any of the optional
    figures are considered. The bounded handover's phrase was wider than the budget
    at card 65 — the ordinary build drain's 48 cells fitted and its 54 did not — so
    the ladder shed it ENTIRELY and the row rendered as ``● overdue…`` beside a
    working session that still showed its own phrase. The phrase now measures the
    same 51 cells the signal one does, which is exactly the budget at this width.
    """
    line = SessionLine(
        pid=4245,
        kind="daemon",
        state="live",
        session_id="a1b2c3d4e5f6",
        conversation_name="overdue01",
        model_label="test/mock",
        uptime_s=2.0,
        rss_bytes=125_000_000,
        busy=True,
        leaving=LEAVING_FOR_BUILD_OVERDUE,
    )
    snapshot = _snapshot(sessions=SessionsInfo(lines=(line,), total=1, live=1))
    # Filtered on the PHRASE, not the name: at this width the label rung negotiates
    # the name down to ``overdue…`` while the meta keeps its words, which is exactly
    # the trade this test is about.
    rows = [text for text in _lines(snapshot, width=65) if LEAVING_FOR_BUILD_OVERDUE in text]
    assert len(rows) == 1, rows
    assert bound_text(BUILD_DRAIN_PROGRESS_S) in rows[0], rows[0]
    # And the words are not borrowed from another trigger: the row says which
    # departure it is and why, in this trigger's own sentence.
    assert "no movement" in rows[0], rows[0]


def test_an_unreadable_roster_renders_unknown_not_a_denial() -> None:
    """THE REGRESSION, as an assertion.

    "No subagents have been launched in this session" is a statement of FACT. It
    must not appear when the roster could not be read — that is the fabricated
    zero a follower window used to show on a host full of subagents.
    """
    text = _text(
        _snapshot(sessions=_fleet_sessions(), agents=AgentsInfo(roster_unread=True)),
        _live(roster_unread=True),
    )
    assert "No subagents have been launched" not in text
    assert "could not be read" in text
    assert "could not read the roster" in text


def test_a_genuinely_empty_session_still_says_so() -> None:
    """The honest empty state must survive: a fresh session has no subagents and
    the screen should say that plainly rather than hedging."""
    text = _text(_snapshot(sessions=_fleet_sessions(), agents=AgentsInfo()))
    assert "No subagents have been launched in this session." in text


def test_the_closing_note_promises_counts_only_when_someone_else_reported() -> None:
    """The note claims knowledge of other windows, so it must be true.

    On an all-older fleet nobody reported, and the older wording — other
    sessions report busy/pending and memory — is still exactly right.
    """
    tree = (SubagentLine(job_id="j1", label="reviewer", status="running"),)
    known = _text(
        _snapshot(
            sessions=_fleet_sessions(),
            agents=AgentsInfo(tree=tree, running=1, cross_session_known=True),
        )
    )
    assert "Other sessions report counts." in _unwrapped(known)

    unknown = _text(
        _snapshot(
            sessions=_fleet_sessions(subagents_unreported=3, subagents_reporting=0),
            agents=AgentsInfo(tree=tree, running=1, cross_session_known=False),
        )
    )
    assert "busy, pending and memory" in _unwrapped(unknown)


def test_the_header_short_form_keeps_both_halves_of_the_answer() -> None:
    """Below ``_NOTE_MIN`` the header abbreviates rather than dropping a half.

    The operator's question is explicitly two-part — how many runtimes AND how
    many trajectories — so shedding the denominator leaves the count
    unanchored: N trajectories across how many processes? Abbreviating is what
    makes keeping both affordable at a narrow width (design round 1, D4).
    """
    text = _text(
        _snapshot(sessions=_fleet_sessions(), agents=AgentsInfo(running=1)),
        width=52,
    )
    assert "3rt · 7tj" in text
    assert "3 runtimes · 7 trajectories" not in text, "the long form must have shed"


def test_an_unmeasured_fleet_never_renders_as_a_measured_zero() -> None:
    """D1/D2 — the section contradicting itself in this host's default state.

    When NO runtime reported, every term of ``fleet_trajectories`` is unknown,
    but the falsy total used to render through the measured branch: the header
    printed ``none running`` and the row ``0 total — 0 sessions + 0 subagents``
    while the same frame drew this session's running children four rows below.
    ``none running`` is a word chosen precisely because it asserts more
    confidently than a bare ``0`` — so it must not be spent on a number nobody
    measured. The record layer honours "None is not 0"; the header must too.
    """
    sessions = _fleet_sessions(
        live=4,
        busy=0,
        subagents_reporting=0,
        subagents_unreported=4,
        fleet_subagents_running=0,
        fleet_session_trajectories=0,
        fleet_trajectories=0,
    )
    text = _text(
        _snapshot(
            sessions=sessions,
            agents=AgentsInfo(
                running=3,
                queued=1,
                tree=(SubagentLine(job_id="j1", label="reviewer", status="running"),),
            ),
        )
    )
    assert "none running" not in text, "nothing was measured, so nothing may be asserted"
    assert "0 total" not in text
    assert "0 sessions + 0 subagents" not in text
    assert f"4 runtimes · trajectories {UNKNOWN}" in text
    assert "4 of 4 runtimes did not report" in _unwrapped(text)
    # And the tree it would have contradicted is still drawn (rendered
    # natural label, per #5163 launch normalization).
    assert "Reviewer" in text


def test_a_partially_reported_fleet_hedges_the_figure_itself() -> None:
    """The caveat is twelve rows and a page-turn from the header at 100x30, so
    the hedge rides the number rather than waiting for the note (D2)."""
    text = _text(
        _snapshot(
            sessions=_fleet_sessions(subagents_unreported=2),
            agents=AgentsInfo(running=1),
        )
    )
    assert "≥7 trajectories" in text, "the header figure carries its own floor marker"
    assert "≥7 total" in text
    # The caveat still states the denominator; the marker does not replace it.
    assert "lower bound" in _unwrapped(text)


def test_none_running_survives_only_when_every_runtime_reported_zero() -> None:
    """The one state where the word is earned: it is then a measurement."""
    text = _text(
        _snapshot(
            sessions=_fleet_sessions(
                busy=0,
                subagents_reporting=3,
                subagents_unreported=0,
                fleet_subagents_running=0,
                fleet_session_trajectories=0,
                fleet_trajectories=0,
            ),
            agents=AgentsInfo(),
        )
    )
    assert "none running" in text
    assert UNKNOWN not in text.split("Agents and subagents")[1].split("Environment")[0]


@pytest.mark.parametrize("width", list(range(50, 101)))
def test_no_row_in_the_section_is_clipped_mid_word(width: int) -> None:
    """D3 — ``· depth N`` arrived with no rung in the shed ladder.

    The value column is padded and then hard-cropped, so a value that outgrows
    a narrow frame loses characters mid-word: at 64 columns the row ended on
    the bare label ``depth`` with no number, at 60/62 on ``de``/``dept``. A
    label promising a value that is not there reads as a broken field, which is
    a regression against the pre-fleet row — shorter, but always complete.
    """
    text = _text(
        _snapshot(
            sessions=_fleet_sessions(),
            agents=AgentsInfo(running=3, queued=1, settled=7, max_depth=2),
        ),
        width=width,
    )
    section = text.split("Agents and subagents")[1].split("Environment")[0]
    for line in section.split("\n"):
        stripped = line.rstrip()
        assert not stripped.endswith("·"), f"{width}: dangling separator: {stripped!r}"
        for fragment in ("depth", "de", "dept", "runnin", "queue"):
            assert not stripped.endswith(fragment), f"{width}: clipped: {stripped!r}"


def test_counts_are_pluralised() -> None:
    """D5 — ``1 runtimes · 1 trajectories`` is what every fresh install saw."""
    text = _text(
        _snapshot(
            sessions=_fleet_sessions(
                total=1,
                live=1,
                busy=1,
                subagents_reporting=1,
                fleet_subagents_running=0,
                fleet_session_trajectories=1,
                fleet_trajectories=1,
            ),
            agents=AgentsInfo(),
        )
    )
    assert "1 runtime · 1 trajectory" in text
    assert "1 session + 0 subagents" in text
    assert "1 runtimes" not in text and "1 trajectories" not in text


def test_the_caveats_agree_with_themselves_in_the_singular() -> None:
    """D6/D7 — the singular branches switched number mid-sentence."""
    older = _unwrapped(
        _text(
            _snapshot(
                sessions=_fleet_sessions(subagents_unreported=1), agents=AgentsInfo(running=1)
            )
        )
    )
    assert "1 session runs an older build and does not report" in older
    assert "do not report" not in older

    wedged = _unwrapped(
        _text(_snapshot(sessions=_fleet_sessions(wedged=1), agents=AgentsInfo(running=1)))
    )
    assert "1 session is not answering; its counts are as of its last heartbeat" in wedged
    assert "their counts" not in wedged


def test_the_export_discloses_wedged_staleness_like_the_panel() -> None:
    """Q2 — the panel has said this since the counts landed; the export did not.

    The fleet totals deliberately include wedged runtimes (a quiet pid can still
    have children working), so their contribution is as of their last heartbeat.
    The export is the artifact that outlives the screen and lands in an issue,
    which makes an undisclosed stale number harder to challenge there than
    anywhere else.
    """
    from local_operator.info.render import build_export

    export = build_export(
        _snapshot(sessions=_fleet_sessions(live=4, wedged=2), agents=AgentsInfo(running=1))
    )
    assert "2 sessions are not answering; their counts are as of their last heartbeat" in export

    single = build_export(
        _snapshot(sessions=_fleet_sessions(live=5, wedged=1), agents=AgentsInfo(running=1))
    )
    assert "1 session is not answering; its counts are as of its last heartbeat" in single

    # Conditional, not standing: with nothing wedged the CAVEAT is absent,
    # though the runtimes row still reports "· 0 wedged" as a breakdown.
    quiet = build_export(_snapshot(sessions=_fleet_sessions(), agents=AgentsInfo(running=1)))
    assert "last heartbeat" not in quiet


def test_the_exports_lower_bound_caveat_inflects_like_the_panels() -> None:
    """Q3 — the export read "1 sessions run ... and do not report".

    Pasted verbatim into an issue, an uninflected count reads as a template
    nobody finished rather than as a measurement.
    """
    from local_operator.info.render import build_export

    single = build_export(
        _snapshot(sessions=_fleet_sessions(subagents_unreported=1), agents=AgentsInfo(running=1))
    )
    assert "1 session runs an older build and does not report subagents" in single

    plural = build_export(
        _snapshot(sessions=_fleet_sessions(subagents_unreported=3), agents=AgentsInfo(running=1))
    )
    assert "3 sessions run an older build and do not report subagents" in plural


def test_queued_work_is_never_rendered_as_nothing_in_flight() -> None:
    """D11: ``fleet_trajectories`` excludes queued, so the total is honestly 0.

    A parked child spends nothing, which is why it is not a trajectory — but a
    header reading ``none running`` above a tree of ``queued`` rows is the
    screen contradicting a picture the same frame is drawing. The word is
    reserved for the state where nothing is running AND nothing is waiting.
    """
    sessions = SessionsInfo(
        available=True,
        total=5,
        live=5,
        subagents_reporting=5,
        fleet_subagents_running=0,
        fleet_subagents_queued=3,
        fleet_trajectories=0,
    )
    text = _text(_snapshot(sessions=sessions))
    assert "none running · 3 queued" in text
    header = [line for line in text.split("\n") if "Agents and subagents" in line][0]
    assert not header.rstrip().endswith("none running")


def test_the_queued_clause_survives_every_width_it_is_needed_at() -> None:
    """The narrow rungs matter more than the wide one.

    At ``0 total`` the addends are ``0 sessions + 0 subagents`` — three zeros
    whose only informative companion is the queued count, so a ladder that shed
    ``queued`` FIRST restored the contradiction on exactly the frames too small
    to show anything else.
    """
    sessions = SessionsInfo(
        available=True,
        total=5,
        live=5,
        subagents_reporting=5,
        fleet_subagents_running=0,
        fleet_subagents_queued=3,
        fleet_trajectories=0,
    )
    snapshot = _snapshot(sessions=sessions)
    for width in range(50, 121):
        row = [line for line in _lines(snapshot, width=width) if "Trajectories" in line][0]
        assert "3 queued" in row or "3q" in row, (width, row)

    # Below 50 the note column cannot fit even ``3q`` plus its separator, so
    # the fact has to live in the header's short form instead. A 60-column
    # terminal renders a 47-cell card, which is exactly this case: a captured
    # frame at that size is what showed the row alone was not enough.
    for width in range(38, 50):
        header = [line for line in _lines(snapshot, width=width) if "Agents and subagents" in line][
            0
        ]
        assert "3q" in header, (width, header)


@pytest.mark.parametrize(
    ("runtimes", "queued"),
    [
        (5, 3),
        # Two- and three-digit counts: this header's short form is the FIRST
        # whose width grows with its digits, and pinning a single-digit fixture
        # is exactly why the original guard could not see it overflow. A
        # fleet-wide queued sum is not bounded by ``max_running``, so a host
        # with several sessions past capacity reaches double digits normally.
        (5, 12),
        (5, 120),
        (12, 1),
        (12, 12),
        (99, 999),
    ],
)
def test_no_line_overflows_at_any_width_with_the_longest_meta(runtimes: int, queued: int) -> None:
    """The header shed is a fit check, not only a width floor.

    ``_NOTE_MIN`` was calibrated against the metas that existed when it was
    written; ``5 runtimes · none running · 3 queued`` is one cell longer and
    overflowed at exactly 60 columns while passing the floor.

    The container FOLDS rather than crops, so an overflowing header renders as
    a second line at column 0 — the card's left margin visibly broken, which is
    the "one record reads as two" fault these screens exist to remove.
    """
    from rich.cells import cell_len

    sessions = SessionsInfo(
        available=True,
        total=runtimes,
        live=runtimes,
        subagents_reporting=runtimes,
        fleet_subagents_running=0,
        fleet_subagents_queued=queued,
        fleet_trajectories=0,
    )
    snapshot = _snapshot(sessions=sessions)
    for width in range(38, 161):
        for line in _lines(snapshot, width=width):
            assert cell_len(line) <= max(38, width), (width, repr(line))


def test_the_queued_header_keeps_both_counts_when_it_sheds() -> None:
    """D14's shed must drop a RESTATEMENT, never a measured number.

    ``0r`` is inferable from a queued-only header; the queued count is not
    inferable from anything. So the narrow rung sheds ``0r`` and keeps both
    figures rather than truncating one of them away.
    """
    sessions = SessionsInfo(
        available=True,
        total=12,
        live=12,
        subagents_reporting=12,
        fleet_subagents_running=0,
        fleet_subagents_queued=12,
        fleet_trajectories=0,
    )
    snapshot = _snapshot(sessions=sessions)
    header = [line for line in _lines(snapshot, width=38) if "Agents and subagents" in line][0]
    assert "12rt" in header and "12q" in header, header


def test_the_loading_header_keeps_its_hedge_at_every_width() -> None:
    """D15: a number about to be revised upward must not render as settled.

    The fleet half arrives ~900 ms after the live half, and the bare short form
    dropped ``fleet checking…`` entirely below 66 cells — showing ``0 running``
    as though the probe had finished.
    """
    for width in range(38, 161):
        header = [line for line in _lines(None, width=width) if "Agents and subagents" in line][0]
        assert "checking…" in header or "fleet …" in header, (width, header)


def test_the_export_refuses_a_total_on_the_same_terms_as_the_panel() -> None:
    """Q5: the two guards drifted, and the export is the copy that gets pasted.

    When some runtimes reported and everything they reported was zero, the
    panel refused to name a number while the export asserted ``>=0 total — 0
    sessions + 0 subagents``.
    """
    from local_operator.info.render import build_export

    sessions = SessionsInfo(
        available=True,
        total=2,
        live=2,
        subagents_reporting=1,
        subagents_unreported=1,
        fleet_trajectories=0,
    )
    export = build_export(_snapshot(sessions=sessions))
    assert "1 of 2 runtimes did not report" in export
    assert ">=0 total" not in export


def test_the_exports_addends_inflect_like_the_panels() -> None:
    """Q6/D12: ``1 sessions + 1 subagents`` is the state a fresh install is in."""
    from local_operator.info.render import build_export

    sessions = SessionsInfo(
        available=True,
        total=1,
        live=1,
        subagents_reporting=1,
        fleet_session_trajectories=1,
        fleet_subagents_running=1,
        fleet_trajectories=2,
    )
    export = build_export(_snapshot(sessions=sessions))
    assert "1 session + 1 subagent" in export
    assert "1 sessions + 1 subagents" not in export


def test_the_export_states_both_caveats_as_one_parenthetical() -> None:
    """Reviewer NIT: two stacked apologies read as boilerplate and get skipped.

    Both clauses qualify the same total, and both must still be present — the
    packaging changes, not the disclosure.
    """
    from local_operator.info.render import build_export

    sessions = SessionsInfo(
        available=True,
        total=3,
        live=2,
        wedged=1,
        subagents_reporting=1,
        subagents_unreported=1,
        fleet_session_trajectories=1,
        fleet_subagents_running=2,
        fleet_trajectories=3,
    )
    export = build_export(_snapshot(sessions=sessions))
    caveats = [line for line in export.split("\n") if "lower bound" in line]
    assert len(caveats) == 1, caveats
    assert "1 session runs an older build" in caveats[0]
    assert "1 session is not answering; its counts" in caveats[0]
