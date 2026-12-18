"""Sidebar identity, urgency, geometry and existing composer interactions."""

from __future__ import annotations

import asyncio
import itertools
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from rich.cells import cell_len
from textual.widgets import Tooltip

from local_operator.resume import SessionRow
from local_operator.tui import theme as theme_mod
from local_operator.tui.app import OperatorApp
from local_operator.tui.session_catalog import (
    CatalogEntry,
    SidebarSettings,
    rank_entries,
)
from local_operator.tui.widgets.editor import Editor
from local_operator.tui.widgets.session_sidebar import (
    _ROW_MARK_COLUMN,
    _ROW_PREFIX_CELLS,
    APP_SCREEN_INSET,
    PIN_CELL_WIDTH,
    PIN_HOVER,
    PIN_MARK,
    SIDEBAR_GUTTER,
    SIDEBAR_MAIN_COMFORT_WIDTH,
    SIDEBAR_MAIN_MIN_WIDTH,
    SIDEBAR_MAX_WIDTH,
    SIDEBAR_SPINNER_INTERVAL_S,
    SIDEBAR_WIDTH,
    SessionSidebar,
    sidebar_content_width,
)
from tests.unit.tui.test_app_pilot import FakeSession, _factory


@pytest.fixture(autouse=True)
def isolated_sidebar(tmp_path, monkeypatch):
    # Headless apps must never rename the caller's real multiplexer workspace.
    for key in tuple(os.environ):
        if key.startswith("CMUX_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("LOCAL_OPERATOR_NO_NOTIFICATIONS", "1")
    monkeypatch.setenv("LOCAL_OPERATOR_NO_TERMINAL_TITLE", "1")
    monkeypatch.setattr(OperatorApp, "_check_for_update", lambda self: None)


def _quiesce_sidebar_refresh(app: OperatorApp) -> None:
    """Stop both catalog-refresh paths that opening the sidebar starts.

    Every pilot test that hands the list its OWN rows needs this, or the real
    catalog lands on top of them mid-test. `ctrl+b` starts two refreshes, and
    closing one and missing the other is a mistake this file has now made twice
    (code review rounds 2 and 3):

    * ``app._sidebar_timer`` — the 2 s poll, resumed by ``_set_sidebar_open``.
    * the ONE-SHOT worker ``_set_sidebar_open`` launches on the very next line.
      Its ``set_entries`` is gated only on ``_sidebar_refresh_generation``, so
      bumping the counter is what retires a read already in flight; there is no
      worker handle to cancel.

    The observed failure is a test that looks a row up by name raising when the
    empty catalog replaces its rows. The two geometry tests here call it as
    well, but as PROPHYLAXIS rather than against a demonstrated failure: what
    they assert (the docked width, the conversation lane, ``virtual_size``) is a
    pure function of terminal width and does not move with the row count — tested
    directly, by landing 300 rows at this exact point with the quiesce disabled,
    which changed neither assertion in 15 samples (code review round 5).

    Kept at those sites anyway, and stated rather than quietly dropped: a
    catalog arriving mid-assertion is a variable the test does not control, and
    the next person to add a row-reading assertion there should not have to
    rediscover why the other two tests needed it.

    **The bump retires the CURRENT read, not future ones** — ``_refresh_sidebar``
    bumps the counter itself on entry, so anything that starts a refresh AFTER
    this call (a second ``ctrl+b``, a re-open, an explicit ``_refresh_sidebar()``)
    wins the gate and repaints. Call this after the last thing that could start
    one.
    """
    assert app._sidebar_timer is not None
    app._sidebar_timer.pause()
    app._sidebar_refresh_generation += 1


async def _await_first_attach(app: OperatorApp, pilot) -> None:
    """Pause until boot has bound the session, then return.

    ``app._session`` is bound by the ``session`` boot worker, not by
    ``run_test``'s entry: the app paints first and awaits the factory in a
    worker (``OperatorApp.on_mount`` -> ``_boot_session``). A test that goes on
    to read or patch ``type(app._session)`` after ONE ``pilot.pause()`` is
    therefore racing that worker. On a cold first boot of a fresh process under
    fleet load (CI shard ``test (3.12, 2)``; load 87-140 locally) the bind took
    up to 17 pauses (~8.5 s) — ``test_a_hop_the_pool_starts_late_is_refused_
    rather_than_fenced`` failed with ``app._session`` still ``None`` — while
    every later boot in the same process binds in one, which is why it passes
    alone and in warm runs.

    The helper is general, not specific to that test: every test in this file
    whose assertions depend on the bound session — its id (a ranking or
    sidebar row that must show ``sess``) or the session object (patching
    ``type(app._session)``, or a premise that the create attached over it) —
    takes it in place of the first bare ``pilot.pause()``, or reproduces the
    same late bind on a cold shard with a different symptom.

    There is no handle to await: the worker is created inline in ``on_mount`` and
    the app publishes no "session attached" event, so this polls the state the
    test depends on, bounded by pause COUNT (a turn count survives contention a
    wall-clock budget does not — AGENTS.md "Wait on the event, never on the
    clock") and ending in a loud assert so a boot that never binds fails as
    that, not as an ``AttributeError`` on ``None`` three lines later. Same shape
    as ``test_app_pilot._await_session`` and ``test_band_panels``'s wait, which
    this file's neighbours already use for the same race.
    """
    for _ in range(200):
        await pilot.pause()
        if app._session is not None:
            return
    raise AssertionError("boot never attached the session (app._session is still None)")


def test_urgency_ranking_keeps_gates_independent_of_acknowledgement():
    rows = [
        CatalogEntry(SessionRow("recent", 100, "Recent", created_at=100)),
        CatalogEntry(SessionRow("active", 50, "Working", live_state="busy")),
        CatalogEntry(SessionRow("done", 10, "Completed", created_at=10), unseen=True),
        CatalogEntry(SessionRow("ask", 1, "Question", pending="ask"), unseen=True),
    ]
    assert [row.id for row in rank_entries(rows)] == ["ask", "done", "active", "recent"]
    acknowledged = [replace(row, unseen=False) for row in rows]
    assert [row.id for row in rank_entries(acknowledged)] == ["ask", "active", "recent", "done"]
    assert [
        row.id for row in rank_entries([CatalogEntry(SessionRow(id, 0, id)) for id in ("b", "a")])
    ] == ["a", "b"]


@pytest.mark.parametrize(
    "values",
    [{}, {"tui": None}, {"tui": {"sidebar_visible": "false", "sidebar_position": "bottom"}}],
)
def test_sidebar_settings_fail_to_safe_defaults(values):
    assert SidebarSettings.from_values(values) == SidebarSettings()


def test_sidebar_settings_use_nested_registry_paths():
    assert SidebarSettings.from_values(
        {"tui": {"sidebar_visible": True, "sidebar_position": "right"}}
    ) == SidebarSettings(True, "right")


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (100, 30), (150, 40)])
@pytest.mark.parametrize("position", ["left", "right"])
async def test_toggle_preserves_draft_and_full_width_when_hidden(size, position):
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        editor = app.query_one(Editor)
        editor.text = "Keep my unsubmitted draft"
        before = editor.region.width
        with patch.object(app, "_overlay_live_state", return_value=[]) as read:
            # A hidden sidebar has no catalog I/O, including manual poll calls.
            app._refresh_sidebar()
            read.assert_not_called()
            app._sidebar_settings = SidebarSettings(False, position)
            await pilot.press("ctrl+b")
            await pilot.pause()
            assert app._session_sidebar.display
            assert editor.text == "Keep my unsubmitted draft"
            if size[0] == 80:
                assert editor.region.width == before
                assert app._session_sidebar.region.bottom <= app.query_one("#input-dock").region.y
            else:
                assert app.query_one("#session-conversation").size.width >= 60
            await pilot.press("ctrl+b")
            await pilot.pause()
            assert not app._session_sidebar.display
            assert editor.region.width == before
            assert app.screen.virtual_size == app.screen.size
            assert not app.screen.show_vertical_scrollbar


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (100, 30), (150, 40)])
@pytest.mark.parametrize("position", ["left", "right"])
async def test_gutter_faces_the_conversation_at_either_position(size, position):
    """The gap belongs on the edge facing the transcript, and must swap sides.

    The list's age column previously sat one cell from the transcript's first
    character, which read as one crowded block rather than two regions. The
    separation is only worth anything on the side the conversation is on, so a
    hardcoded edge would fix the left dock and leave the right one tight.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        app._sidebar_settings = SidebarSettings(False, position)
        await pilot.press("ctrl+b")
        await pilot.pause()
        sidebar = app._session_sidebar
        outer, content = sidebar.region, sidebar.content_region
        leading = content.x - outer.x
        trailing = outer.right - content.right
        gutter, edge = (trailing, leading) if position == "left" else (leading, trailing)
        assert gutter == SIDEBAR_GUTTER, f"{position}: conversation-facing gap is {gutter}"
        assert edge == 1, f"{position}: outer edge should keep the 1-cell inset, got {edge}"
        # Whitespace has to come from the width, not from the title column: at
        # 28 cells titles already ellipsize, so paying for the gap out of the
        # content would spend the one thing the list exists to show.
        assert content.width >= 28
        if size[0] > 80:
            assert app.query_one("#session-conversation").size.width >= SIDEBAR_MAIN_MIN_WIDTH


async def _focus_settled(pilot, sidebar) -> None:
    """Focus the list and WAIT until it has actually landed.

    ``Widget.focus()`` defers the real work through ``App.call_later``, so a
    single ``pilot.pause()`` after it is a coin toss. That matters here
    because ``render`` gates the cursor mark and its ``tint-select`` ground on
    ``has_focus``: a frame captured before focus arrives is missing a ``›``
    and a background colour that the next frame has. Any test comparing two
    painted frames from two app instances will then fail intermittently, and
    it CLUSTERS, so a handful of consecutive passes proves nothing.
    """
    sidebar.focus()
    for _ in range(20):
        await pilot.pause()
        if sidebar.has_focus:
            return
    raise AssertionError("sidebar never took focus")


def _row_ground(sidebar, needle: str) -> str:
    """The painted ground of the row carrying ``needle``, read from its STRIP.

    ``render().split("\\n")`` loses the row's base style (``append_text``
    carries spans, not the base), so a test that read there would assert
    nothing about the frame; ``render_line`` is what the compositor paints.
    Returns the row's first backgrounded cell as a lower-case hex.
    """
    for y in range(sidebar.size.height):
        strip = sidebar.render_line(y)
        if needle in strip.text:
            for segment in strip:
                bg = segment.style.bgcolor if segment.style else None
                if bg is not None:
                    return bg.triplet.hex.lower()
    raise AssertionError(f"no painted strip carries {needle!r}")


def _hover_entries(ids: tuple[str, ...] = ("alpha", "sess", "gamma")) -> list[CatalogEntry]:
    now = time.time()
    return [
        CatalogEntry(
            SessionRow(
                sid, now - 60 * (index + 1), f"Session {sid}", created_at=now - 60 * (index + 1)
            )
        )
        for index, sid in enumerate(ids)
    ]


@pytest.mark.asyncio
async def test_tooltip_survives_in_row_movement_and_the_catalog_poll():
    """The description stays up while the pointer is on the row, observed on
    the screen's real ``Tooltip.display`` — not on the widget attribute.

    Round 4 (M1) found the previous guard vacuous: it asserted
    ``sidebar.tooltip``, which the parent also kept stable, so it passed on
    the very commit it claimed to test. Two distinct mechanisms hid the
    description and both are covered here:

    - ``Screen._handle_mouse_move`` hides a showing tooltip on ANY move over
      the owning widget, before the widget sees the event, and re-arms
      nothing. One cell of jitter dropped it and resting did not bring it
      back. The widget now restores it on an in-row move.
    - The 2 s catalog poll's ``set_entries`` blanked the widget attribute
      under a perfectly still pointer. It now re-resolves instead.

    The hovered row is the LAST one so the tooltip's own footprint never
    covers a row the pointer moves to (it did, and made the previous probe
    read the tooltip widget instead of the list).
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30), tooltips=True) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        # Quiesce BOTH catalog reads ``ctrl+b`` starts — pausing the poll
        # alone leaves the one-shot worker free to replace these rows with the
        # real (empty) catalog when it lands late under load (observed here:
        # the row lookup below raised ``IndexError`` in 1 of 11 loaded runs).
        _quiesce_sidebar_refresh(app)
        sidebar = app._session_sidebar
        sidebar.set_entries(_hover_entries(tuple(f"s{i}" for i in range(1, 7))))
        await pilot.pause()
        tooltip = app.screen.get_child_by_type(Tooltip)
        # By identity, not a literal y: the Active/Previous headers occupy
        # lines that hold no session, so a hardcoded row number would land on
        # a header and never change the hovered identity at all.
        entry_rows = [y for y in range(1, sidebar.size.height) if sidebar._entry_at(y) is not None]
        last_row, first_row = entry_rows[-1], entry_rows[0]

        await pilot.hover("#session-sidebar", offset=(8, last_row))
        await asyncio.sleep(float(app.TOOLTIP_DELAY) + 0.2)
        await pilot.pause()
        assert tooltip.display, "description never appeared after the delay"
        shown_for = str(tooltip.render())

        for x in (9, 10, 11):
            await pilot.hover("#session-sidebar", offset=(x, last_row))
            await pilot.pause()
            assert tooltip.display, f"in-row move to x={x} dropped the description"
        await asyncio.sleep(0.3)
        await pilot.pause()
        assert tooltip.display, "description did not stay up while resting after a move"

        sidebar.set_entries(list(sidebar.entries))
        await pilot.pause()
        assert tooltip.display, "the catalog poll blanked a resting description"
        assert str(tooltip.render()) == shown_for

        # A different row is a fresh arrival: the description shows only once
        # the delay has passed since the row change — and then it is THAT
        # row's description, never the previous row's. The old shape asserted
        # `not tooltip.display` after one `pause()`, a bet that the beat
        # between the row change and the assertion stays inside
        # `TOOLTIP_DELAY`. Under load it does not: the row change's own
        # one-shot (`SessionSidebar.on_mouse_move`) fires first, the NEW
        # description comes up — correct — and the assertion read it as the
        # old one popping. Measured at the assertion under an induced beat:
        # hover on the new row, `_tooltip_due()` true, 1.30 s since the
        # change; CI reded here twice (runs 36534374152 / 36543147986). Wait
        # for the change itself, then discriminate on content and on the
        # product's own delay gate — never on how long `pause()` took.
        expected_row = sidebar._entry_at(first_row)
        assert expected_row is not None
        assert (
            expected_row.id != sidebar._hover_id
        ), "the target row must differ from the hovered one"
        await pilot.hover("#session-sidebar", offset=(8, first_row))
        for _ in range(20):
            if sidebar._hover_id == expected_row.id:
                break
            await pilot.pause()
        assert (
            sidebar._hover_id == expected_row.id
        ), f"the hover never moved to the new row (still {sidebar._hover_id!r})"
        if tooltip.display:
            # The delay may already have elapsed under load — the new
            # description up at the first look is then correct. The OLD one
            # never is, and neither is a show before the product's own gate
            # says the delay has elapsed.
            assert (
                str(tooltip.render()) != shown_for
            ), "a row change must not pop the old description"
            assert (
                sidebar._tooltip_due()
            ), "a row change showed a description before its delay elapsed"
        await asyncio.sleep(float(app.TOOLTIP_DELAY) + 0.2)
        await pilot.pause()
        assert tooltip.display and str(tooltip.render()) != shown_for


@pytest.mark.asyncio
async def test_hover_reresolves_when_a_refresh_reorders_under_the_pointer():
    """A reorder must relabel the row the pointer is actually over.

    The ranking moves rows beneath a stationary pointer, so an identity
    remembered from the last mouse event would light and describe whichever
    session slid into that slot.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30), tooltips=True) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert app._sidebar_timer is not None
        app._sidebar_timer.pause()
        sidebar = app._session_sidebar
        sidebar.set_entries(_hover_entries(("a", "b", "c")))
        first_row = next(
            y for y in range(1, sidebar.size.height) if sidebar._entry_at(y) is not None
        )
        await pilot.hover("#session-sidebar", offset=(8, first_row))
        sidebar.set_entries(_hover_entries(("c", "b", "a")))
        await pilot.pause()
        under_pointer = sidebar._entry_at(first_row)
        assert under_pointer is not None
        assert sidebar._hover_id == under_pointer.id
        assert under_pointer.row.name in str(sidebar.tooltip or "")


@pytest.mark.asyncio
async def test_a_wedged_rows_tooltip_carries_the_remedy_and_an_error_rows_does_not():
    """Two owners on one tooltip: the backend says the state, the client the remedy.

    ``session/catalog.py`` owns what the state SAYS — "Not answering · process
    alive (last heartbeat 4m ago)" is also the app's ``status.label``, and a
    renderer that re-authored it would put two spellings of one fact on two
    surfaces. What this surface adds is the clause only it can name, because the
    affordance is its own: a terminal user has ``lop stop``, and a wedged session
    is one to STOP rather than reopen.

    The ``error`` row is the reopen case, so the pairing matters as much as the
    presence: the clause must not travel to a row whose remedy is different.
    """
    from local_operator.session.catalog import wedged_status

    # The English bytes of the keyed remedy clause (tui.session_sidebar.tooltip.
    # status_wedged around the literal `lop stop` command token).
    WEDGED_REMEDY = "lop stop if it stays silent"

    now = time.time()
    wedged = CatalogEntry(SessionRow("quiet0000001", now, "Quiet owner", live_state="wedged"))
    failed = CatalogEntry(
        SessionRow("failed000001", now, "Failed turn"), unseen=True, completion_kind="error"
    )
    assert wedged.status == wedged_status()
    assert failed.status == "Unseen error"

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30), tooltips=True) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert app._sidebar_timer is not None
        app._sidebar_timer.pause()
        app._sidebar_refresh_generation += 1
        sidebar = app._session_sidebar
        sidebar.set_entries([wedged, failed])
        await pilot.pause()

        def _row_y(entry_id: str) -> int:
            return next(
                y
                for y in range(1, sidebar.size.height)
                if (entry := sidebar._entry_at(y)) is not None and entry.id == entry_id
            )

        await pilot.hover("#session-sidebar", offset=(8, _row_y(wedged.id)))
        await pilot.pause()
        lines = str(sidebar.tooltip or "").splitlines()
        assert len(lines) == 3, lines
        assert wedged_status() in lines[1], lines
        assert lines[1].endswith(WEDGED_REMEDY), lines

        await pilot.hover("#session-sidebar", offset=(8, _row_y(failed.id)))
        await pilot.pause()
        other = str(sidebar.tooltip or "")
        assert "Unseen error" in other, other
        assert WEDGED_REMEDY not in other, other


@pytest.mark.asyncio
@pytest.mark.parametrize("position", ["left", "right"])
async def test_switch_session_attaches_from_the_composer_and_wraps(position):
    """The shortcut ATTACHES, keeps the caret, and wraps at both ends.

    Distinct from F9's focus-then-arrow flow: this is the one-press form for
    moving between live conversations. Wrapping follows the convention that a
    discrete deliberate press wraps while wheel and page movement clamp.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        attached: list[str] = []
        app._sidebar_settings = SidebarSettings(False, position)
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert app._sidebar_timer is not None
        app._sidebar_timer.pause()
        # Opening the list started a REAL catalog read off-loop; under a slow
        # thread it lands after the fixture below and replaces it with the
        # isolated config's empty catalog, so the shortcut has nothing to
        # switch to (CI job 129767804111: "attached []"). Pausing the timer
        # stops only FUTURE polls; bumping the generation is the app's own
        # contract for retiring the in-flight one (`_refresh_sidebar` drops a
        # result whose generation is stale), same as `prepare()` in
        # test_sidebar_repaint.py.
        app._sidebar_refresh_generation += 1
        sidebar = app._session_sidebar
        sidebar.set_entries(_hover_entries())
        editor = app.query_one(Editor)
        editor.text = "keep my draft"
        editor.focus()
        await pilot.pause()
        order = [entry.id for entry in sidebar.entries]

        def settle(session_id: str) -> None:
            # Stands in for a whole navigation: the real ``select`` prepares,
            # commits, and then clears the in-flight intent. Each case below
            # then starts from a settled app, which is what moving
            # ``session_id`` by hand is pretending happened.
            attached.append(session_id)
            app._sidebar_navigation.intent_id = ""

        with patch.object(app._sidebar_navigation, "select", side_effect=settle):
            for start, key, expected in (
                (order[1], "ctrl+shift+down", order[2]),
                (order[1], "ctrl+shift+up", order[0]),
                (order[0], "ctrl+shift+up", order[-1]),
                (order[-1], "ctrl+shift+down", order[0]),
            ):
                # The action reads the ATTACHED session, which a real attach
                # would have moved; the list's own cursor is not the source of
                # truth for "where am I".
                with patch.object(
                    type(app._session), "session_id", property(lambda _s, v=start: v)
                ):
                    attached.clear()
                    await pilot.press(key)
                    await pilot.pause()
                    assert attached == [expected], f"{start} + {key} attached {attached}"
        # The composer must keep both the focus and the unsent draft.
        assert app.focused is editor
        assert editor.text == "keep my draft"


@pytest.mark.asyncio
async def test_closed_list_switch_reads_a_fresh_ranking():
    """A switch with the drawer closed must not step over a stale snapshot.

    The catalog is polled only while the list is open, and closing it keeps
    the last entries. Round 4 (M2/Q8/U6) created four sessions with the list
    closed and the shortcut never called the loader — it branched on
    "entries empty", and they were not. The branch is now on visibility.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert app._sidebar_timer is not None
        app._sidebar_timer.pause()
        app._session_sidebar.set_entries(_hover_entries(("sess", "old")))
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert not app._session_sidebar.display
        attached: list[str] = []
        fresh = _hover_entries(("sess", "new1", "new2", "old"))
        with (
            patch.object(app._sidebar_navigation, "select", side_effect=attached.append),
            patch("local_operator.tui.session_catalog.load_catalog", return_value=fresh) as load,
        ):
            await pilot.press("ctrl+shift+down")
            await asyncio.sleep(0.15)
            await pilot.pause()
        assert load.called, "a closed list must read the catalog before stepping"
        assert attached == ["new1"], f"stepped over the stale ranking: {attached}"
        assert [entry.id for entry in app._session_sidebar.entries][:2] == ["sess", "new1"]


@pytest.mark.asyncio
async def test_switch_burst_in_one_event_batch_steps_once_per_press():
    """A HELD key is many Key events in one batch, and each must hop.

    The shape matters and the earlier regression test had the wrong one.
    ``pilot.press(k, k)`` drains the event loop between keys, so the posted
    ``Selected`` message dispatches and ``select`` sets ``requested_id``
    before the next press reads it — that shape passed while the user's did
    not (round 5, U7). Auto-repeat delivers the events back-to-back with NO
    drain, so the origin has to be published synchronously by the action
    itself. These events are posted straight at the driver, without the
    ``wait_for_idle`` ``press`` inserts, to reproduce that exactly.
    """
    from textual import events

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        await pilot.press("ctrl+b")
        await pilot.pause()
        # Pausing the poll alone leaves the open-time ONE-SHOT catalog worker
        # in flight; if it lands on top of these rows the presses compute their
        # target from the real (empty) list and this burst steps once, not three
        # times. Quiescing retires that read as well (the failing witness: CI
        # shard 3.13/4, `AssertionError: ['c']`).
        _quiesce_sidebar_refresh(app)
        app._session_sidebar.set_entries(_hover_entries(("a", "sess", "c", "d")))
        hops: list[str] = []

        def select(session_id: str) -> None:
            hops.append(session_id)
            app._sidebar_navigation.requested_id = session_id

        driver = app._driver
        assert driver is not None
        with patch.object(app._sidebar_navigation, "select", side_effect=select):
            for _ in range(3):
                event = events.Key("ctrl+shift+down", None)
                event.set_sender(app)
                driver.send_message(event)
            await pilot.pause()
            await pilot.pause()
        app._sidebar_navigation.requested_id = ""
        app._sidebar_navigation.intent_id = ""
        assert hops == ["c", "d", "a"], hops


@pytest.mark.asyncio
async def test_switch_burst_with_a_drain_between_presses_still_steps_once_each():
    """The separated shape keeps working — intent is set on both paths."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        await pilot.press("ctrl+b")
        await pilot.pause()
        # Same reason as the batched twin above: the drain between presses is
        # exactly the window a late catalog landing needs to overwrite the rows.
        _quiesce_sidebar_refresh(app)
        app._session_sidebar.set_entries(_hover_entries(("a", "sess", "c", "d")))
        hops: list[str] = []

        def select(session_id: str) -> None:
            hops.append(session_id)
            app._sidebar_navigation.requested_id = session_id

        with patch.object(app._sidebar_navigation, "select", side_effect=select):
            for _ in range(3):
                await pilot.press("ctrl+shift+down")
            await pilot.pause()
        app._sidebar_navigation.requested_id = ""
        app._sidebar_navigation.intent_id = ""
        assert hops == ["c", "d", "a"], hops


@pytest.mark.asyncio
async def test_switch_does_not_fire_under_a_pushed_modal():
    """A priority binding must not switch the conversation beneath a picker.

    ``priority=True`` is what lets the shortcut work while the composer holds
    focus; the cost is that it also fires through a pushed screen unless the
    action itself checks (round 4, MINOR-2).
    """
    from local_operator.tui.widgets.session_picker import SessionPickerScreen

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert app._sidebar_timer is not None
        app._sidebar_timer.pause()
        app._session_sidebar.set_entries(_hover_entries())
        attached: list[str] = []
        with patch.object(app._sidebar_navigation, "select", side_effect=attached.append):
            app.push_screen(SessionPickerScreen([], time.time()))
            await pilot.pause()
            await pilot.press("ctrl+shift+down")
            await pilot.pause()
        assert attached == []


@pytest.mark.asyncio
async def test_list_window_current_cursor_and_footer_are_independent():
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        # The boot adoption re-publishes ``current_id`` on its own edge
        # (``_adopt_session`` -> ``set_current('sess')``); on a loaded shard the
        # bind lands after this cell's manual write below and clobbers it. Wait
        # for the bind first so the write cannot race it (main run 38970728658:
        # ``assert 'sess' == 'current'``).
        await _await_first_attach(app, pilot)
        sidebar = app._session_sidebar
        sidebar.current_id = "current"
        entries = [CatalogEntry(SessionRow("current", 1, "Current conversation"))]
        entries.extend(
            CatalogEntry(SessionRow(str(i), i + 2, "語言 long name " * 8)) for i in range(100)
        )
        sidebar.set_open(True)
        sidebar.set_entries(entries)
        await pilot.pause()
        sidebar.focus()
        await pilot.pause()  # ``Widget.focus()`` lands a cycle later
        assert sidebar.has_focus, "premise: the list holds the keyboard"
        sidebar.action_edge(False)
        assert sidebar.cursor_id != "current"
        assert sidebar.current_id == "current"
        assert len(sidebar.visible_entries) <= sidebar.page_size
        lines = sidebar.render().plain.splitlines()
        assert len(lines) <= sidebar.size.height
        assert all(cell_len(line) <= sidebar.size.width for line in lines)
        # Focused AND paginated, at the 29-cell floor: the footer keeps the exit
        # hint, and it keeps the pin teach beside it (issue #1357 slice 2a
        # re-ranked the focused ladder; #1944 moved the pin onto `ctrl+k` and,
        # with no chip on the frame, the rung is 23 cells). This assertion used
        # to read `1–{page}/101 · esc return`; with `ctrl+k pin` a candidate at
        # this width the POSITION is the fact that yields — it is recoverable by
        # scrolling — and the exit must never be the fact that yields, whatever
        # else is on the rung (design round D4: the counter may never be the
        # reason the exit hint disappears; here the counter is the one that
        # gave way).
        assert lines[-1].strip() == "esc return · ctrl+k pin", lines[-1]
        assert all(cell_len(line) <= sidebar.size.width for line in lines)
        # Unfocused and paginated: the position plus the way INTO the keyboard
        # mode (U1). The counter used to leave a full list naming the entry
        # nowhere — a whole-frame search for `f9`/`focus` found nothing at
        # 120x40 or 70x24, so the only route in was advertised solely by the
        # copy the counter had displaced. `ctrl+b hide` is what gives way when
        # both do not fit, so the assertion is the rule rather than one string.
        sidebar.blur()
        await pilot.pause()
        assert not sidebar.has_focus, "premise: the list no longer holds the keyboard"
        unfocused_footer = sidebar.render().plain.splitlines()[-1]
        assert unfocused_footer.startswith(f"1–{sidebar.page_size}/101"), unfocused_footer
        assert (
            "f9 focus" in unfocused_footer
        ), "a full list names no way into the list's keyboard mode (U1)"
        assert all(cell_len(line) <= sidebar.size.width for line in lines)
        sidebar.show_error("read failed")
        assert sidebar.entries
        assert sidebar.render().plain.splitlines()[-1] == "Refresh failed"


@pytest.mark.asyncio
async def test_focus_shortcut_preserves_draft_and_returns_to_editor():
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        editor = app._editor()
        editor.load_text("draft")
        await pilot.press("f9")
        assert app._session_sidebar.display
        assert app._session_sidebar.has_focus
        assert editor.text == "draft"
        await pilot.press("f9", "x")
        assert app.focused is editor
        assert "x" in editor.text
        assert app._session_sidebar.display


@pytest.mark.asyncio
async def test_loading_keeps_sidebar_chrome_without_textual_loading_overlay():
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = app._session_sidebar
        sidebar.set_open(True)
        sidebar.entries = ()
        sidebar._catalog_loading = True
        await pilot.pause()
        assert sidebar.loading is False
        text = sidebar.render().plain
        assert "Sessions" in text
        assert "Loading conversations" in text
        assert "f9 focus" in text


@pytest.mark.asyncio
async def test_sidebar_escape_restores_settings_and_current_narrow_selection_closes(monkeypatch):
    app = OperatorApp(lambda: _factory(FakeSession()))
    monkeypatch.setattr(app, "_refresh_sidebar", lambda: None)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.action_toggle_sidebar()
        app._cmd_settings(app._notice)
        await pilot.pause()
        settings_focus = app.focused
        assert settings_focus is not None and settings_focus is not app._editor()
        # Entered the list the way its own footer names (f9). The premise is the
        # keyboard route, not the pointer: a press also enters this state now
        # (issue #1357 click-to-focus), but this test's subject is the f9 entry
        # whose Escape must restore the surface the list replaced.
        app.action_focus_sidebar()
        await pilot.pause()
        assert app._session_sidebar.has_focus, "premise: f9 focused the list"
        await pilot.press("escape")
        assert app.focused is settings_focus
        app._close_settings_view()
        await pilot.resize_terminal(80, 24)
        app.action_toggle_sidebar()
        app._session_sidebar.set_entries([CatalogEntry(SessionRow("sess", 1, "Current"))])
        await pilot.pause()
        sidebar = app._session_sidebar
        row_y = next(y for y in range(1, sidebar.size.height) if sidebar._entry_at(y) is not None)
        await pilot.click("#session-sidebar", offset=(4, row_y))
        assert not app._session_sidebar.display


@pytest.mark.asyncio
async def test_speculative_prepare_does_not_ensure_bound_on_a_cold_owner():
    """P1-d: prewarm must not engage a runtime. A cold speculative prepare
    raises instead of calling ``_ensure_bound`` — that is how speculation
    stays look-only.
    """
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from local_operator.session.attached import AttachedSession
    from local_operator.tui.session_interaction import SessionInteraction

    bound = AsyncMock()
    remote = MagicMock(spec=AttachedSession)
    # STATED, not inherited from the spec. ``owns_runtime`` is a property, and
    # ``spec=`` only constrains which names exist — it does not run them, so a
    # spec'd mock auto-fabricates a truthy ``Mock`` for it and therefore claims
    # to OWN its runtime, which is the exact opposite of the viewer this stands
    # in for. That was invisible while the sidebar tested ``isinstance(...,
    # AttachedSession)`` (a spec'd mock passes that) and became visible the moment
    # it started asking the declared predicate. The fake must answer the
    # question the production object answers.
    remote.owns_runtime = False
    remote.outcome_is_synchronous = False
    remote.runtime_locality = "this-machine"
    remote.session_id = "other"
    remote.is_cold = True
    remote._ensure_bound = bound
    remote.frontend_state = SimpleNamespace(pending_gate=None)
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        source = SessionInteraction(remote)
        app._sidebar_sources["other"] = source

        async def lease(session_id, *, speculative=False):
            source.preparations += 1
            return source

        app._lease_sidebar_source = lease  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="no longer ready"):
            await app._prepare_sidebar_session("other", speculative=True)
        bound.assert_not_awaited()


@pytest.mark.asyncio
async def test_requested_row_is_distinguishable_from_the_keyboard_cursor():
    """The frame must say WHICH row is opening when the two are not the same.

    Requested and cursor shared both signals — `tint-select` and `›` — so
    rendering the mirror case (cursor on one row, requested on another) and
    its swap produced identical frames: the display could not answer "which
    one is opening" (round 5, D6). Reachable from real bindings: focus the
    list, then ctrl+shift+down, or press down before the switch commits.
    """
    from textual.geometry import Region

    async def grid(cursor: str, requested: str) -> list[str]:
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+b")
            await pilot.pause()
            # Both catalog-refresh paths that OPENING the list starts have to be
            # quiet before this test hands the list its own rows: the 2 s timer,
            # AND the one-shot `_refresh_sidebar()` worker `_set_sidebar_open`
            # launches beside it. That worker's in-flight read returns the EMPTY
            # isolated store and lands whenever its thread finishes — QA round 1
            # measured 1 red in 90 head runs as `RuntimeError: coroutine raised
            # StopIteration` out of `row_line`'s `next(...)`, and it reproduces on
            # demand when that read is held until the rows below are set.
            # `_quiesce_sidebar_refresh` is this file's helper for exactly that
            # (see its docstring); the eight sibling tests that hand the list
            # their own rows already call it.
            _quiesce_sidebar_refresh(app)
            sidebar = app._session_sidebar
            sidebar.set_entries(_hover_entries(("alpha", "sess", "gamma")))
            sidebar.cursor_id = cursor
            sidebar.requested_id = requested
            sidebar.refresh()
            # Focus LAST, with no await between its check and the read below.
            # `has_focus` gates the cursor mark, and focus can move after the
            # first `_focus_settled` returned — seen once in 30 captures, where
            # the frame was then served from a cache painted while focused and
            # the mark survived by luck rather than by construction. Once this
            # helper has checked, the read is the very next statement and nothing
            # can yield in between, so focus cannot move under it.
            await _focus_settled(pilot, sidebar)
            lines = sidebar.render_lines(Region(0, 0, sidebar.size.width, sidebar.size.height))
            return ["".join(segment.text for segment in line) for line in lines]

    straight = await grid("alpha", "gamma")
    mirrored = await grid("gamma", "alpha")
    assert straight != mirrored, "requested and cursor render identically"

    def row_line(lines: list[str], title: str) -> str:
        """The row carrying `title`, or a failure that NAMES the frame.

        A bare `next(...)` over a frame without the row raises `StopIteration`
        inside this coroutine, which Python re-raises as `RuntimeError: coroutine
        raised StopIteration` — a trace with no line and no frame in it. That is
        how the catalog-landing defect above presented (QA round 1), so the
        lookup now says what it actually saw.
        """
        line = next((row for row in lines if title in row), None)
        if line is None:
            raise AssertionError(f"{title!r} is not in the frame: {lines}")
        return line

    def caret(line: str) -> str:
        """The CURSOR-PREFIX slot — the source's own name for this cell.

        Not the mark column: `row_state_mark` owns the cell at `line[5]` in this
        arrangement (see `SessionSidebar.render`), which is precisely the column
        this test stopped reading.

        `line[1 + PIN_CELL_WIDTH]` is that slot here because the docked list's
        LEFT padding is one cell (`padding: 0 3 0 1` in `local_operator.tcss`)
        and the row opens with the two-cell pin cell (issue #1357 slice 2a), so
        content column 0 lands on `line[1]` and the caret sits at content column
        `PIN_CELL_WIDTH`. `_sync_sidebar_layout` swaps in the gutter when the
        list is docked right (`padding: (0, 1, 0, gutter)`, gutter 3), where the
        caret would sit two cells further right: a right-docked run then fails
        loudly above rather than quietly reading a padding cell here.
        """
        return line[1 + PIN_CELL_WIDTH]

    # The CARET SLOT, not a fixed prefix. The cell beside the caret is the row's
    # own MARK COLUMN, and it carries state that legitimately moves with time:
    # the requested row's spinner starts at `REQUESTED_SPINNER_DELAY_S` (0.15 s
    # after the request), a busy row animates its own frame, an unread completion
    # has a glyph. Reading that column into the caret assertion made this a bet on
    # how long the capture took — it is CI's shard-2 failure, and it reproduces
    # here: a 30-capture probe read ` » ⣻ Session gamma` with the caret present
    # and the spinner beside it, and the glyph sat on the row in 2 of 20 further
    # captures (holding the frame until the row spun reddened the old assertion
    # every time). The caret itself was never the thing that went missing — 0
    # misses in 80 captured frames — and the spinner does not displace it (it
    # takes the mark column, the caret keeps its slot), so there is no paint
    # defect to fix: the assertion was naming a column that is not part of the
    # caret's identity.
    assert caret(row_line(straight, "Session alpha")) == "›"
    assert caret(row_line(straight, "Session gamma")) == "»"
    assert caret(row_line(straight, "Session sess")) == " "
    assert caret(row_line(mirrored, "Session alpha")) == "»"
    assert caret(row_line(mirrored, "Session gamma")) == "›"
    assert caret(row_line(mirrored, "Session sess")) == " "

    # And nothing reflows: whatever the caret and the mark column hold, the title
    # starts in the same column on every row of both frames — the layout claim
    # the old prefix made about the two rows it happened to name.
    markers = ("Session alpha", "Session sess", "Session gamma")
    columns = {
        row_line(frame, title).index(title) for frame in (straight, mirrored) for title in markers
    }
    # One padding cell plus the row prefix (pin cell, caret, locality, mark).
    assert columns == {1 + _ROW_PREFIX_CELLS}, columns


@pytest.mark.asyncio
async def test_closing_the_sidebar_drains_leased_sources_but_keeps_local_work():
    """Open/close cycles must not accumulate live viewers (the freeze).

    `_sidebar_presentations` is LRU-bounded and drained on close, but
    `_sidebar_sources` was neither: the close path walked the presentations it
    had just emptied, so a prewarmed viewer that never became visible was
    never visited by any path. Measured at 25 cycles: 50 leaked sources, 0
    dispose calls. Each one keeps a socket and a frontend subscription alive,
    and every owner delta then costs a deep state copy per leak (~1.2ms), so
    the cost grows with time-open until the UI stops responding.

    Both directions are asserted. Draining owner-turn retention is safe — the
    viewer is a read-only projection and cannot stop the owner's turn — but
    draining LOCAL retention would kill a live worker or lose an unsent gate
    answer, so a source with local work must survive the close. That second
    assertion is the guard against over-fixing.
    """
    from unittest.mock import MagicMock

    from local_operator.session.attached import AttachedSession
    from local_operator.tui.session_interaction import SessionInteraction

    disposed: list[str] = []
    unsubscribed: list[str] = []

    def lease(app, session_id: str, *, kind: str) -> SessionInteraction:
        remote = MagicMock(spec=AttachedSession)
        # See the note in ``test_speculative_prepare_does_not_ensure_bound_on_a
        # _cold_owner``: a spec'd mock fabricates a TRUTHY ``owns_runtime``, so
        # without this the drain treats every leased viewer as an owner and
        # skips it — which is the leak this test exists to catch, reported as a
        # failure of the fix rather than of the fake.
        remote.owns_runtime = False
        remote.outcome_is_synchronous = False
        remote.runtime_locality = "this-machine"
        remote.session_id = session_id
        remote.is_cold = False
        remote.has_pending_gate_reply = False
        remote.is_streaming = kind == "owner-busy"

        async def _dispose() -> None:
            disposed.append(session_id)

        remote.dispose = MagicMock(side_effect=_dispose)
        source = SessionInteraction(remote)
        # approve_all + owner streaming is the `auto_work` clause: what a
        # prewarmed viewer of a busy background agent looks like.
        source.draft.approve_all = True
        if kind == "local-work":
            # A turn WE submitted over that socket and are still awaiting.
            source.active_workers = 1
        source.unsubscribe_frontend = lambda: unsubscribed.append(session_id)
        source.controller = MagicMock()
        app._sidebar_sources[session_id] = source
        app._interactions[id(remote)] = source
        app._event_sources[source.controller] = source
        return source

    cycles = 8
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 40)) as pilot:
        await _await_first_attach(app, pilot)
        current = str(getattr(app._session, "session_id", ""))
        keep = lease(app, "local-work", kind="local-work")

        for cycle in range(cycles):
            app.action_toggle_sidebar()
            await pilot.pause()
            lease(app, f"ownerbusy{cycle}", kind="owner-busy")
            lease(app, f"idle{cycle}", kind="idle")
            await pilot.pause()
            app.action_toggle_sidebar()
            await pilot.pause()
            await pilot.pause()

        leftover = set(app._sidebar_sources) - {current}
        assert leftover == {"local-work"}, f"leaked {sorted(leftover - {'local-work'})}"
        # Every leased viewer released its socket AND its subscription; the
        # count does not climb with cycles.
        assert len(disposed) == cycles * 2, disposed
        assert len(unsubscribed) == cycles * 2, unsubscribed
        # The over-fix guard: local in-flight work was never touched.
        assert "local-work" not in disposed
        assert not keep.retired


def _mixed_entries() -> list[CatalogEntry]:
    """Two ACTIVE rows (rank tier <=2) and two PREVIOUS (tier 3).

    Deliberately reaches Active WITHOUT ``live_state="busy"``: a busy row
    animates, and a test that compares frames from two app instances then
    compares two spinner PHASES. That made the `auto_links` frame-equality
    guard flaky under ``-n0`` (fail/fail/pass, the diff a single glyph) while
    passing under xdist — a broken instrument in front of the one test that
    closes the `auto_links=False` risk. `pending` and `unseen` are tiers 0 and
    1, so the section split is still exercised with a still frame.
    """
    now = 1_700_000_000.0
    return [
        CatalogEntry(SessionRow("act1", now - 60, "Needs you", pending="approval")),
        CatalogEntry(SessionRow("act2", now - 120, "Has news"), True, "completed"),
        CatalogEntry(SessionRow("old1", now - 9000, "Old one")),
        CatalogEntry(SessionRow("old2", now - 99000, "Old two")),
    ]


@pytest.mark.asyncio
async def test_hover_repaints_the_widget_at_most_once_per_move():
    """Textual re-renders a widget inline on every pointer move to hunt links.

    `Screen._forward_event` calls `get_style_at` BEFORE dispatch, which forces
    `_render_content` whenever the widget is dirty — 0.039ms clean against
    1.975ms dirty. Two callers dirtied it per event: our own hover refresh and
    Textual's `watch_hover_style`, which fires for every widget under the
    pointer anywhere in the app and admits in its own comment that it repaints
    "even when there are no links". With `auto_links = False` only ours
    remains.
    """
    from textual import events

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert app._sidebar_timer is not None
        app._sidebar_timer.pause()
        sidebar = app._session_sidebar
        sidebar.set_entries(_hover_entries(("a", "b", "c")))
        await pilot.pause()

        renders = 0
        original = sidebar._render_content

        def counted() -> None:
            nonlocal renders
            renders += 1
            original()

        sidebar._render_content = counted  # type: ignore[method-assign]
        moves = 6
        for step in range(moves):
            event = events.MouseMove(
                sidebar,
                x=5,
                y=1 + (step % 3),
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
                screen_x=sidebar.region.x + 5,
                screen_y=sidebar.region.y + 1 + (step % 3),
                style=None,
            )
            app.screen._forward_event(event)
            await pilot.pause()
        assert renders <= moves, f"{renders} repaints for {moves} moves"


@pytest.mark.asyncio
async def test_disabling_auto_links_leaves_the_painted_frame_identical():
    """The one real risk of `auto_links = False`, closed by measurement.

    It would silently kill hover highlighting IF this list ever rendered a
    link. It renders none — rows are `Text` spans carrying colour and bold
    only — so the painted output must be identical either way, in text AND in
    style. If a link is ever added here this test is what fails.
    """
    from textual.geometry import Region

    async def frame(auto_links: bool) -> list[tuple[str, str]]:
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+b")
            await pilot.pause()
            # QUIESCE BOTH refresh paths, not just the timer. `ctrl+b` also
            # launches a ONE-SHOT catalog read whose `set_entries` is gated only
            # on `_sidebar_refresh_generation`; pausing the timer alone left
            # that read free to land the real (here: empty) catalog ON TOP of
            # `_mixed_entries()` under fleet load, so the row lookup below found
            # no entry on any row and `next(...)` raised `StopIteration` inside
            # this coroutine — which PEP 479 turns into `RuntimeError: coroutine
            # raised StopIteration` (CI shard 2, run 38662369900). That is the
            # failure class this file's own helper docstring names; the bump is
            # what retires the read already in flight.
            _quiesce_sidebar_refresh(app)
            sidebar = app._session_sidebar
            sidebar.auto_links = auto_links
            sidebar.set_entries(_mixed_entries())
            # Deliberately NOT focused. `render` gates the cursor mark and its
            # tinted ground on `has_focus`, and `focus()` lands through
            # `call_later`, so a focused frame here is a race that fails ~half
            # the time on the identical diff (`'  '` vs `'› '`, `#14110c` vs
            # `#16221a`). Focus has nothing to do with whether the list
            # renders a LINK, which is the only question this guard asks, so
            # the stable frame is the honest instrument rather than a weaker
            # one. The frame IS captured under hover, which is the state a
            # link would be highlighted in at all — that is what keeps this
            # able to fail if a link is ever rendered here.
            await pilot.pause()
            # A LOUD assertion, not a bare `next(...)`: the lookup below is a
            # premise (the list painted rows to hover), and when it is false the
            # bare form reports it as `RuntimeError: coroutine raised
            # StopIteration` — a PEP 479 wrapper that names neither the sidebar
            # nor the missing rows. This says what happened.
            entry_rows = [
                y for y in range(1, sidebar.size.height) if sidebar._entry_at(y) is not None
            ]
            assert entry_rows, "the sidebar painted no entry rows to hover"
            first_row = entry_rows[0]
            sidebar._set_hover(first_row)
            await pilot.pause()
            painted: list[tuple[str, str]] = []
            for line in sidebar.render_lines(Region(0, 0, sidebar.size.width, sidebar.size.height)):
                for segment in line:
                    painted.append((segment.text, str(segment.style)))
            return painted

    with_links = await frame(True)
    without = await frame(False)
    assert without == with_links
    # And the premise holds: nothing in the frame carries a link.
    assert not any("link" in style for _text, style in without)


@pytest.mark.asyncio
async def test_the_spinner_does_not_tick_while_blurred_or_closed():
    """Every other animated surface rates through `animation_focused`; this
    list was the only one that did not, so a blurred window kept repainting
    every visible row for a terminal nobody was looking at."""
    from local_operator.tui.animation import (
        BLURRED_SPINNER_INTERVAL_S,
        reset_animation_focus,
    )

    app = OperatorApp(lambda: _factory(FakeSession()))
    try:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            sidebar = app._session_sidebar
            # Closed: no ticks regardless of busy rows. A BUSY fixture is
            # required here — `_mixed_entries` is deliberately still, because
            # the frame-equality guard cannot compare two spinner phases.
            busy = [
                CatalogEntry(SessionRow("b1", 1_700_000_000.0, "Working", live_state="busy")),
                CatalogEntry(SessionRow("o1", 1_699_000_000.0, "Old one")),
            ]
            sidebar.set_entries(busy)
            await pilot.pause()
            assert sidebar._timer is not None
            assert sidebar._timer._active.is_set() is False

            await pilot.press("ctrl+b")
            await pilot.pause()
            sidebar.set_entries(busy)
            await pilot.pause()
            # Open with a busy row: running, at the list's own slower cadence.
            assert sidebar._timer is not None
            assert sidebar._timer._active.is_set() is True
            assert sidebar._spinner_rate == SIDEBAR_SPINNER_INTERVAL_S

            app._set_animation_focused(False)
            await pilot.pause()
            assert sidebar._spinner_rate == BLURRED_SPINNER_INTERVAL_S
    finally:
        reset_animation_focus()


@pytest.mark.asyncio
async def test_navigation_crosses_a_section_header_without_stalling():
    """Headers are rendered rows, never entries — the keyboard never sees one.

    `action_move` indexes `entries` and `_switch_session_from` traverses it
    while the list is CLOSED, so a header in that tuple would let
    ctrl+shift+down "switch" to a header and desync open-from-closed
    navigation. Keeping the split presentational is what makes crossing a
    boundary an ordinary step.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        sidebar = app._session_sidebar
        _quiesce_sidebar_refresh(app)
        sidebar.set_entries(_mixed_entries())
        await _focus_settled(pilot, sidebar)
        # The frame really does carry both headers.
        # Two headings, each owning the blank beneath it, plus the blank that
        # separates the second heading from the group above.
        assert sidebar._header_lines() == 5
        sidebar.cursor_id = "act1"

        walked: list[str] = []
        for _ in range(3):
            await pilot.press("down")
            await pilot.pause()
            walked.append(sidebar.cursor_id)
        # act2 is the last ACTIVE row and old1 the first PREVIOUS one: the
        # boundary costs no extra press and never parks on a header.
        assert walked == ["act2", "old1", "old2"], walked
        assert all(step in {entry.id for entry in sidebar.entries} for step in walked)


@pytest.mark.asyncio
@pytest.mark.parametrize("timer_only", [False, True], ids=["real-helper", "timer-only-control"])
async def test_navigation_retires_the_real_opening_catalog(monkeypatch, timer_only):
    """Drive the ORIGINAL navigation test with its opening read landing late.

    The timer-only control must fail that function's existing walked assertion,
    not an independent reimplementation of navigation. The real helper case is
    deliberately red until that function actually calls the helper. Hold only
    the real disk read's return; the app, collect, worker and key delivery remain
    real. Worker completion, rather than a sleep, orders the destructive read
    before the first Down and proves that generation rejection is the repair.
    """
    import inspect

    from textual.pilot import Pilot

    from local_operator.tui import session_catalog

    original = test_navigation_crosses_a_section_header_without_stalling
    original_load = session_catalog.load_catalog
    original_run_worker = OperatorApp.run_worker
    original_press = Pilot.press
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    thread_finished = asyncio.Event()
    release = threading.Event()
    load_started = threading.Event()
    workers = []
    apps = []
    generations = []
    down_ids = []
    load_calls = []
    settled = False

    def held_load(*args, **kwargs):
        # Delegate against the autouse fixture's real empty catalog; returning
        # a canned [] would bypass the collect path this regression guards.
        load_started.set()
        try:
            rows = original_load(*args, **kwargs)
            load_calls.append(rows)
            loop.call_soon_threadsafe(entered.set)
            release.wait()
            assert rows == [], rows
            return rows
        except Exception:
            # A broken fixture/read must fail through worker.wait(), not leave
            # the UI waiting forever for an event only a successful read sets.
            loop.call_soon_threadsafe(entered.set)
            raise
        finally:
            loop.call_soon_threadsafe(thread_finished.set)

    def capture_worker(self, *args, **kwargs):
        worker = original_run_worker(self, *args, **kwargs)
        if kwargs.get("group") == "sidebar-catalog":
            apps.append(self)
            workers.append(worker)
            generations.append(self._sidebar_refresh_generation)
        return worker

    def pause_timer_only(app):
        assert app._sidebar_timer is not None
        app._sidebar_timer.pause()

    async def ordered_press(self, *keys, **kwargs):
        nonlocal settled
        if keys == ("down",) and not settled:
            await entered.wait()
            assert len(workers) == 1
            app = apps[0]
            assert app._sidebar_refresh_again is False
            before = app._sidebar_refresh_generation
            assert app._session_sidebar.cursor_id == "act1"
            assert {entry.id for entry in app._session_sidebar.entries} == {
                "act1",
                "act2",
                "old1",
                "old2",
            }
            release.set()
            await workers[0].wait()
            assert app._sidebar_refresh_generation == before
            assert app._sidebar_refresh_pending is False
            assert app._sidebar_refresh_again is False
            assert len(workers) == len(load_calls) == 1
            # Record whether the ORIGINAL function invalidated its opening read.
            # Do not assert repair here: baseline must reach its own assertion.
            settled = True
        result = await original_press(self, *keys, **kwargs)
        if keys == ("ctrl+b",):
            await entered.wait()
            assert len(workers) == 1
        elif keys == ("down",):
            down_ids.append(apps[0]._session_sidebar.cursor_id)
        return result

    monkeypatch.setattr(session_catalog, "load_catalog", held_load)
    monkeypatch.setattr(OperatorApp, "run_worker", capture_worker)
    monkeypatch.setattr(Pilot, "press", ordered_press)
    if timer_only:
        monkeypatch.setitem(globals(), "_quiesce_sidebar_refresh", pause_timer_only)

    # Pytest assertion rewriting changes exception text. Tie the negative
    # control to the original code object AND exact existing assertion line,
    # plus the actual cursor IDs, rather than accepting any AssertionError.
    source, first_line = inspect.getsourcelines(original)
    walked_line = first_line + next(
        index
        for index, line in enumerate(source)
        if line.strip().startswith('assert walked == ["act2", "old1", "old2"]')
    )
    try:
        if timer_only:
            with pytest.raises(AssertionError) as failure:
                await original()
            frames = []
            traceback = failure.value.__traceback__
            while traceback is not None:
                frames.append((traceback.tb_frame.f_code, traceback.tb_lineno))
                traceback = traceback.tb_next
            assert frames[-1] == (original.__code__, walked_line)
            assert down_ids == ["", "", ""]
            assert str(failure.value).startswith("['', '', '']")
            assert apps[0]._sidebar_refresh_generation == generations[0]
        else:
            await original()
            assert down_ids == ["act2", "old1", "old2"]
            assert apps[0]._sidebar_refresh_generation == generations[0] + 1
        assert settled
        assert len(workers) == len(load_calls) == 1
        assert apps[0]._sidebar_refresh_again is False
    finally:
        # Unblock collect even when setup/assertions fail; wait for the captured
        # workers so neither the executor thread nor a catalog task leaks out.
        release.set()
        if load_started.is_set():
            await thread_finished.wait()
        for worker in workers:
            # App teardown can cancel a worker on an earlier setup failure;
            # cancellation is already reaped, not a second failure to mask it.
            if not worker.is_cancelled:
                await worker.wait()


@pytest.mark.asyncio
async def test_an_empty_section_draws_no_header():
    """All-idle shows only "Previous"; a store of live rows only "Active"."""
    from textual.geometry import Region

    async def headers(entries: list[CatalogEntry]) -> list[str]:
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+b")
            await pilot.pause()
            assert app._sidebar_timer is not None
            app._sidebar_timer.pause()
            sidebar = app._session_sidebar
            sidebar.set_entries(entries)
            await pilot.pause()
            lines = [
                "".join(segment.text for segment in line)
                for line in sidebar.render_lines(
                    Region(0, 0, sidebar.size.width, sidebar.size.height)
                )
            ]
            return [
                line.strip() for line in lines if line.strip() in {"Needs you", "Running", "Older"}
            ]

    now = 1_700_000_000.0
    only_previous = [
        CatalogEntry(SessionRow(f"o{i}", now - 9000 * (i + 1), f"Old {i}")) for i in range(3)
    ]
    only_active = [
        CatalogEntry(SessionRow(f"a{i}", now - 60 * (i + 1), f"Live {i}", live_state="busy"))
        for i in range(3)
    ]
    assert await headers(only_previous) == ["Older"]
    assert await headers(only_active) == ["Running"]
    assert await headers(_mixed_entries()) == ["Needs you", "Older"]


@pytest.mark.asyncio
async def test_rows_are_independent_so_a_row_scoped_repaint_is_sound():
    """Row-scoped hover refresh assumes one row's paint never affects another.

    If that ever stops holding, repainting the two rows whose ground changed
    would leave a third stale — so the assumption is asserted, not trusted.
    """
    from textual.geometry import Region

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        assert app._sidebar_timer is not None
        app._sidebar_timer.pause()
        sidebar = app._session_sidebar
        sidebar.set_entries(_mixed_entries())
        await pilot.pause()

        def painted() -> list[str]:
            return [
                "".join(segment.text for segment in line)
                for line in sidebar.render_lines(
                    Region(0, 0, sidebar.size.width, sidebar.size.height)
                )
            ]

        before = painted()
        sidebar._set_hover(2)
        after = painted()
        differing = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
        # Hovering one row changes that row's line and nothing else.
        assert len(differing) <= 1, differing


@pytest.mark.asyncio
async def test_the_outer_title_yields_to_section_headers_but_survives_quiet_states():
    """One title, not two — and never a frame that opens on bare body copy.

    The panel title and the group headings painted identically (same `muted`,
    same weight, same indent, adjacent lines), so the list opened by saying
    "Sessions" twice with no rendered cue which was which — 2 of 13 usable
    lines at 80x24. The headings now do the title's job when they are there.

    But the quiet states have nothing to head: without the title, loading,
    empty and error would open straight into body copy. Conditioning on "any
    header row exists" gets that for free, since an empty list emits none.
    """
    from textual.geometry import Region

    async def first_lines(setup) -> list[str]:
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+b")
            await pilot.pause()
            assert app._sidebar_timer is not None
            app._sidebar_timer.pause()
            sidebar = app._session_sidebar
            setup(sidebar)
            if sidebar._timer is not None:
                sidebar._timer.pause()
            await pilot.pause()
            return [
                "".join(segment.text for segment in line).strip()
                for line in sidebar.render_lines(
                    Region(0, 0, sidebar.size.width, sidebar.size.height)
                )
            ]

    populated = await first_lines(lambda sidebar: sidebar.set_entries(_mixed_entries()))
    assert populated[0] == "Needs you"
    assert "Sessions" not in populated[:1] or populated[0] != "Sessions"
    # The word appears only inside the two headings, never on its own line.
    assert not any(line == "Sessions" for line in populated)

    # Each heading owns the padding BENEATH it, and the second is separated
    # from the group above: "header, gap, rows" reads as a group starting.
    assert populated[1] == ""
    previous = populated.index("Older")
    assert populated[previous - 1] == "", "the second heading collides with the group above"
    assert populated[previous + 1] == "", "the heading does not own its padding"

    for setup in (
        lambda sidebar: sidebar.set_entries([]),
        lambda sidebar: sidebar.show_error("Could not load conversations"),
        lambda sidebar: None,  # loading: never received a catalog
    ):
        quiet = await first_lines(setup)
        assert quiet[0] == "Sessions", quiet[:2]


# ---------------------------------------------------------------------------
# Responsive width
#
# The list is the one surface whose whole job is "recognise your own
# conversation", and at the fixed base width it could not do it: the reported
# frame ellipsized eleven of twelve titles, several of them before the word
# that told them apart from the row above. These pin the growth rule and, more
# importantly, the two ways widening a docked panel usually goes wrong — eating
# the conversation, and regressing narrow terminals.
# ---------------------------------------------------------------------------


def test_a_narrow_terminal_is_left_exactly_as_it_was():
    """Growth must be unable to regress the sizes that already worked.

    Everything at or below the comfort threshold resolves to the base width, so
    the layout, the overlay switch and every existing geometry test describe the
    same app they did before.
    """
    threshold = APP_SCREEN_INSET + SIDEBAR_WIDTH + SIDEBAR_GUTTER + SIDEBAR_MAIN_COMFORT_WIDTH
    for width in (60, 80, 100, threshold - 1, threshold):
        assert sidebar_content_width(width) == SIDEBAR_WIDTH, width


def test_growth_spends_only_surplus_and_stops_at_the_cap():
    """One column of terminal buys at most one column of list, up to the cap."""
    threshold = APP_SCREEN_INSET + SIDEBAR_WIDTH + SIDEBAR_GUTTER + SIDEBAR_MAIN_COMFORT_WIDTH
    assert sidebar_content_width(threshold + 1) == SIDEBAR_WIDTH + 1
    assert sidebar_content_width(threshold + 5) == SIDEBAR_WIDTH + 5
    assert sidebar_content_width(threshold + 500) == SIDEBAR_MAX_WIDTH
    # Monotonic: dragging a window wider never narrows the list.
    widths = [sidebar_content_width(w) for w in range(40, 400)]
    assert widths == sorted(widths)


def test_the_conversation_never_pays_for_the_list_getting_wider():
    """The structural invariant, as arithmetic over the whole width range.

    At every terminal width, whatever the sidebar and its gutter take must
    leave the main lane at least its comfort width. Checked across the range
    rather than at the two sizes a screenshot happens to use.

    The app's own outer inset is part of the sum. Leaving it out is what made
    the documented guarantee wrong by two cells (code review round 1, M1) while
    this test still passed — arithmetic that models the layout inaccurately
    proves only that the arithmetic is self-consistent, which is why the
    companion test below measures the REAL widget instead.
    """
    for width in range(40, 400):
        content = sidebar_content_width(width)
        if content == SIDEBAR_WIDTH:
            continue  # not growing: the pre-existing floors govern
        lane = width - APP_SCREEN_INSET - (content + SIDEBAR_GUTTER)
        assert lane >= SIDEBAR_MAIN_COMFORT_WIDTH, (width, lane)


@pytest.mark.asyncio
async def test_the_measured_conversation_lane_matches_the_documented_guarantee():
    """The same invariant, MEASURED, across the sizes where growth is active.

    The arithmetic test above cannot catch a wrong model of the layout, and did
    not: it agreed with a helper that ignored the app's inset, so the lane sat
    at 78 cells while the constant promised 80 (M1). This drives the real app
    and reads the real widget at every width across the growth band and past
    the cap, which is the only assertion that can fail when the model drifts
    from the layout again.

    Sampled every third column rather than every column: each size boots a
    Textual app, and the property is continuous in width, so the sampling
    catches a systematic error without making the file's runtime unreasonable
    on a loaded machine.
    """
    threshold = APP_SCREEN_INSET + SIDEBAR_WIDTH + SIDEBAR_GUTTER + SIDEBAR_MAIN_COMFORT_WIDTH
    for width in range(threshold, threshold + 40, 3):
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=(width, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+b")
            await pilot.pause()
            _quiesce_sidebar_refresh(app)
            lane = app.query_one("#session-conversation").size.width
            assert lane >= SIDEBAR_MAIN_COMFORT_WIDTH, (width, lane)
            assert app.screen.virtual_size == app.screen.size, width
            assert not app.screen.show_vertical_scrollbar, width


@pytest.mark.asyncio
async def test_a_wide_terminal_actually_shows_more_of_the_title():
    """The user-visible payoff, measured on the RENDERED rows.

    The arithmetic above proves the budget; this proves the budget reaches the
    text. A long title is rendered at a base-width terminal and a wide one, and
    the wide frame must carry strictly more of it — otherwise the extra cells
    went to padding somewhere and the report would be unfixed.
    """
    name = "Article-search-svc schema review and rollout plan"
    entries = [
        CatalogEntry(SessionRow(id="aaaaaaaaaaa1", mtime=time.time(), name=name, live_state="idle"))
    ]

    async def rendered(size) -> str:
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+b")
            await pilot.pause()
            _quiesce_sidebar_refresh(app)
            sidebar = app._session_sidebar
            sidebar.set_entries(entries)
            if sidebar._timer is not None:
                sidebar._timer.pause()
            await pilot.pause()
            from textual.geometry import Region

            lines = [
                "".join(segment.text for segment in line)
                for line in sidebar.render_lines(
                    Region(0, 0, sidebar.size.width, sidebar.size.height)
                )
            ]
            return next(line for line in lines if "Article" in line)

    narrow = await rendered((100, 30))
    wide = await rendered((160, 40))

    def visible_title(line: str) -> str:
        # Everything up to the ellipsis is what the user can actually read,
        # minus the leading chrome (cursor cells and the state glyph) which is
        # fixed-width and not part of the title budget under test.
        text = line.split("…")[0]
        return text[text.index("Article") :].strip() if "Article" in text else text.strip()

    narrow_title, wide_title = visible_title(narrow), visible_title(wide)
    assert len(wide_title) > len(narrow_title), (narrow, wide)
    # Numbers, not just "more": the base width shows about 20 cells of title
    # and the cap about 38, so the gain is worth the change rather than
    # cosmetic. Asserted as a floor so a future tweak to the chrome does not
    # fail the test for being one cell off.
    assert len(narrow_title) < 25, narrow_title
    assert len(wide_title) >= 35, wide_title
    # A title that FITS the grown budget is shown outright, with no ellipsis:
    # the previous frame ellipsized even short names.
    short = "Article-search-svc schema review"
    assert len(short) <= len(wide_title)
    assert wide_title.startswith(short), wide_title


@pytest.mark.asyncio
async def test_the_grown_list_still_leaves_the_conversation_its_lane():
    """The same invariant, through the real layout rather than the helper."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(200, 40)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        _quiesce_sidebar_refresh(app)
        sidebar = app._session_sidebar
        assert sidebar.content_region.width > SIDEBAR_WIDTH - SIDEBAR_GUTTER
        assert app.query_one("#session-conversation").size.width >= SIDEBAR_MAIN_COMFORT_WIDTH
        # A wider list must not introduce a scrollbar or a reflow.
        assert app.screen.virtual_size == app.screen.size
        assert not app.screen.show_vertical_scrollbar


def test_the_tooltip_never_names_a_different_state_from_the_glyph():
    """Description and marker are two renderings of one precedence.

    The glyph is a single character, so the description is where a user finds
    out what it meant; the two disagreeing is worse than either being terse.
    When wakes were promoted above presence in ``row_state_mark``, a status map
    keyed only on ``live_state`` would have gone on saying "Ready" beside a
    wake glyph.
    """
    from local_operator.tui.widgets.session_picker import (
        ATTACHED_MARKER,
        DELEGATING_MARKER,
        IDLE_MARKER,
        NEEDS_YOU_MARKER,
        WAKE_MARKER,
        row_state_mark,
    )

    now = time.time()
    armed = CatalogEntry(SessionRow("wake00000001", now, "armed", live_state="idle", wakes=2))
    assert row_state_mark(armed.row, 0)[0] == WAKE_MARKER
    assert armed.status == "Scheduled (2 wakes)"

    single = CatalogEntry(SessionRow("wake00000002", now, "one", live_state="idle", wakes=1))
    assert single.status == "Scheduled (1 wake)", "the count must not be pluralised at 1"

    # A dormant wake does not win the glyph on a LIVE row, so it must not win
    # the words there either.
    dormant = CatalogEntry(
        SessionRow("dorm00000001", now, "stopped", live_state="idle", wakes=1, wakes_dormant=True)
    )
    assert row_state_mark(dormant.row, 0)[0] == IDLE_MARKER
    assert dormant.status == "Ready"

    # ...but on a COLD row it IS the glyph, so it must be the words (D1).
    cold_dormant = CatalogEntry(
        SessionRow("dorm00000002", now, "cold+stopped", wakes=1, wakes_dormant=True)
    )
    assert row_state_mark(cold_dormant.row, 0)[0] == WAKE_MARKER
    assert cold_dormant.status == "Stopped (1 wake dormant)"

    # Presence outranks an armed wake: "a terminal is watching this" answers
    # "where am I?", which bare residency does not (D2).
    watched = CatalogEntry(
        SessionRow("att000000001", now, "watched", live_state="attached", wakes=2)
    )
    assert row_state_mark(watched.row, 0)[0] == ATTACHED_MARKER
    assert watched.status == "Open"

    # And the states above wakes are unchanged.
    busy = CatalogEntry(SessionRow("busy00000001", now, "working", live_state="busy", wakes=4))
    assert busy.status == "Working"
    gate = CatalogEntry(
        SessionRow("gate00000001", now, "waiting", live_state="idle", pending="approval", wakes=4)
    )
    assert gate.status == "Approval needed"

    # A parent that owns running children. The mark says the state; the WORDS are
    # the only place the count can appear, because the column is one cell and the
    # ladder is its contract — so this is the pairing that has to hold, and the
    # sentence the desktop row's ``title`` and the phone's chip are built from.
    delegating = CatalogEntry(
        SessionRow("deg000000001", now, "parent", live_state="idle", subagents_running=2)
    )
    assert row_state_mark(delegating.row, 0)[0] == DELEGATING_MARKER
    assert delegating.status == "2 subagents running"

    # ...and it must not steal the glyph from the two rows above it: an attached
    # session ("where am I?") or a parked gate (a person is blocked). Masking
    # either would be a worse bug than the one this state fixes.
    watching = CatalogEntry(
        SessionRow("att000000002", now, "watched", live_state="attached", subagents_running=2)
    )
    assert row_state_mark(watching.row, 0)[0] == ATTACHED_MARKER
    assert watching.status == "Open"

    blocked = CatalogEntry(
        SessionRow(
            "gate00000002",
            now,
            "blocked",
            live_state="idle",
            pending="ask",
            subagents_running=3,
        )
    )
    assert row_state_mark(blocked.row, 0)[0] == NEEDS_YOU_MARKER
    assert blocked.status == "Answer needed"


def test_no_reachable_row_state_pairs_a_glyph_with_the_wrong_words():
    """The invariant itself, over EVERY reachable combination.

    The two round-1 design findings were both a glyph and its description
    disagreeing in a state no frame happened to cover: a cold row with a
    stopped schedule drew the wake mark while the tooltip said "Recent" (D1),
    and the individual glyph and status assertions above each passed. Testing
    the pairing one hand-picked row at a time is what let that through, so this
    enumerates the product of every live state, wake count and dormancy and
    asserts the two renderings agree by construction.

    THE TWO SUBAGENT COUNTS ARE A FIFTH AND SIXTH DIMENSION, added with the
    ``delegating`` rung. They are exactly the kind of state this table exists
    for: the glyph now depends on a fact the words spell into a COUNT, so a
    pairing no hand-picked row covers is the way this mark goes wrong —
    ``⇉`` beside "Ready" if the two ladders ever diverge, or beside the
    wake's "Scheduled" if the new rung is inserted one position too low. Each
    count is enumerated at ``None`` (never reported), ``0`` and ``2``, which
    are the three answers that can disagree: absent, nothing running, and
    work running. The product is now 675.

    ``unseen`` is a seventh dimension and is covered SEPARATELY, below,
    rather than folded in here (code review round 1, M2). It short-circuits
    ``status`` ahead of every branch this function enumerates, and the sidebar
    likewise overrides the glyph for an unseen row — so the pair that actually
    reaches a user is neither the one ``row_state_mark`` returns nor the one
    this table describes. Enumerating it here would assert a pairing no surface
    renders; the companion test drives the real render path instead.
    """
    from local_operator.session.catalog import wedged_status
    from local_operator.tui.terminal_title import SPINNER_FRAMES
    from local_operator.tui.widgets.session_picker import (
        ATTACHED_MARKER,
        DELEGATING_MARKER,
        IDLE_MARKER,
        NEEDS_YOU_MARKER,
        WAKE_MARKER,
        WEDGED_MARKER,
        row_state_mark,
    )

    #: Which descriptions may accompany each glyph. A status not listed for the
    #: glyph a row drew is a contradiction the user would have to resolve.
    ALLOWED = {
        NEEDS_YOU_MARKER: {"Approval needed", "Answer needed"},
        WEDGED_MARKER: {wedged_status()},
        ATTACHED_MARKER: {"Open"},
        # The sentences ``catalog.delegating_label`` builds for the counts
        # enumerated below. ``2 subagents running`` is a PREFIX of the two-count
        # form, which is what the matcher uses; ``queued``-only is a different
        # sentence and has to be listed.
        DELEGATING_MARKER: {"2 subagents running", "2 subagents queued"},
        IDLE_MARKER: {"Ready"},
        WAKE_MARKER: {"Scheduled", "Stopped"},
        "": {"Recent"},
    }
    now = time.time()
    checked = 0
    for state in ("", "idle", "attached", "busy", "wedged"):
        for pending in (None, "approval", "ask"):
            for wakes, dormant in ((0, False), (1, False), (3, False), (1, True), (2, True)):
                for running in (None, 0, 2):
                    for queued in (None, 0, 2):
                        row = SessionRow(
                            "x" * 12,
                            now,
                            "a conversation",
                            live_state=state,
                            pending=pending,
                            wakes=wakes,
                            wakes_dormant=dormant,
                            subagents_running=running,
                            subagents_queued=queued,
                        )
                        glyph = row_state_mark(row, 0)[0]
                        status = CatalogEntry(row).status
                        if glyph in SPINNER_FRAMES:
                            assert status == "Working", (state, pending, wakes, dormant, status)
                        else:
                            allowed = ALLOWED[glyph]
                            assert any(status.startswith(prefix) for prefix in allowed), (
                                f"glyph {glyph!r} paired with {status!r} "
                                f"(state={state!r} pending={pending!r} wakes={wakes} "
                                f"dormant={dormant} running={running} queued={queued})"
                            )
                        checked += 1
    assert checked == 675, checked


def test_the_delegating_marker_is_one_cell() -> None:
    """One cell, verified rather than assumed — the column's contract.

    ``STATE_COL_CELLS`` reserves glyph plus separator, so a two-cell glyph eats
    the separator and the name starts flush against it. That is not hypothetical:
    ``WAKE_MARKER``'s first spelling was a two-cell emoji and rendered
    ``⏰Morning standup notes`` against every other row's spaced name, seen in a
    frame and in no test. ``⇉`` is a NEW codepoint in this column, so its width is
    checked by ``cell_len`` here and by a rendered frame in the PR's evidence.
    """
    from local_operator.tui.widgets.session_picker import (
        DELEGATING_MARKER,
        STATE_COL_CELLS,
    )

    assert cell_len(DELEGATING_MARKER) == 1
    assert STATE_COL_CELLS == 2, "glyph plus separator; the marker must fit the first"


def test_a_delegating_row_pairs_the_arrow_with_the_count_it_owns() -> None:
    """The pairing, asserted where a user reads it: the glyph and the tooltip.

    The mark carries no count (one cell, one ladder), so the count reaches the
    user through ``status`` — the same sentence the desktop row's ``title`` and
    the phone's chip are built from. A row whose mark says "work is running"
    while its words say "Ready" is the failure this pins.
    """
    from local_operator.tui.widgets.session_picker import (
        DELEGATING_MARKER,
        IDLE_MARKER,
        row_state_mark,
    )

    now = time.time()
    running = CatalogEntry(
        SessionRow("run000000001", now, "parent", live_state="idle", subagents_running=2)
    )
    assert row_state_mark(running.row, 0) == (DELEGATING_MARKER, "accent")
    assert running.status == "2 subagents running"

    # Parked with nothing running is the state that used to read as idle.
    parked = CatalogEntry(
        SessionRow(
            "park00000001",
            now,
            "parent",
            live_state="idle",
            subagents_running=0,
            subagents_queued=2,
        )
    )
    assert row_state_mark(parked.row, 0) == (DELEGATING_MARKER, "accent")
    assert parked.status == "2 subagents queued"

    # And the two counts together, which is the sentence with the addend.
    both = CatalogEntry(
        SessionRow(
            "both00000001",
            now,
            "parent",
            live_state="idle",
            subagents_running=1,
            subagents_queued=1,
        )
    )
    assert both.status == "1 subagent running · 1 queued"

    # An unreported count is not the state: the row is simply idle.
    unknown = CatalogEntry(SessionRow("unk000000001", now, "parent", live_state="idle"))
    assert row_state_mark(unknown.row, 0)[0] == IDLE_MARKER
    assert unknown.status == "Ready"


@pytest.mark.asyncio
async def test_a_delegating_row_owns_the_mark_column_without_moving_the_title():
    """The arrow in a RENDERED row, and the layout claim beside it.

    Two things a call to ``row_state_mark`` cannot show. First, that the mark
    actually reaches the painted row: the widget draws its own prefixes to the
    left of that column (the caret, the pin) and substitutes a completion mark
    over the state mark, so the helper's answer is not by itself the cell a user
    reads — the same reason the ``unseen`` pairing test below is a pilot. Second,
    that a ONE-CELL arrow does not reflow the name: ``WAKE_MARKER``'s first
    spelling (a two-cell emoji) ate the separator and started the title flush
    against the glyph, which was caught in a rendered frame and in no test.

    The assertion is RELATIVE — the title's own index in two rows with different
    marks — because the absolute start column depends on the sidebar's docked
    padding, which another test already pins.
    """
    from local_operator.tui.widgets.session_picker import DELEGATING_MARKER, IDLE_MARKER

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        now = time.time()
        entries = [
            CatalogEntry(
                SessionRow(
                    "parent000001",
                    now,
                    "Delegating parent",
                    live_state="idle",
                    subagents_running=2,
                )
            ),
            CatalogEntry(SessionRow("quiet0000002", now - 1, "Quiet neighbour", live_state="idle")),
        ]
        sidebar = await _sidebar_with(pilot, app, entries)
        lines = sidebar.render().plain.splitlines()
        parent = next(line for line in lines if "Delegating parent" in line)
        quiet = next(line for line in lines if "Quiet neighbour" in line)
        # The mark column is the cell two to the left of the name: glyph, then
        # its separator.
        assert parent[parent.index("Delegating parent") - 2] == DELEGATING_MARKER
        assert quiet[quiet.index("Quiet neighbour") - 2] == IDLE_MARKER
        assert parent.index("Delegating parent") == quiet.index("Quiet neighbour")
        # And the words behind the glyph, on the real widget: the tooltip the
        # user hovers is `CatalogEntry.status`, the same sentence the desktop
        # row's `title` carries.
        tooltip = sidebar._describe(entries[0])
        assert tooltip is not None and "2 subagents running" in tooltip


@pytest.mark.asyncio
async def test_an_unseen_row_pairs_its_completion_mark_with_completion_words():
    """The ``unseen`` dimension, asserted on the RENDERED row.

    Raised as M2 in code review round 1: `CatalogEntry.status` returns "Unseen
    completion" ahead of every state branch, so pairing it with
    ``row_state_mark``'s answer would show `◷` beside those words. That pairing
    never reaches a user — the sidebar substitutes its own mark for an
    unseen row — but the only thing establishing that is the render, so the
    render is what this test reads.

    Written as a pilot test rather than as a call to ``row_state_mark`` for
    exactly that reason: the helper's answer is not what is painted here, and a
    unit-level assertion would describe a surface that does not exist.

    The row here is ``idle`` with a wake armed, which is the case M2 named AND
    is now also the case where the mark still WINS. The states where live
    activity outranks it (``busy``, ``wedged``) are enumerated by
    ``test_no_reachable_unseen_row_pairs_a_glyph_with_the_wrong_words`` below,
    which walks the whole product rather than these three hand-picked rows.
    """
    from textual.geometry import Region

    now = time.time()
    cases = [
        ("complete", "✓", "Unseen completion"),
        ("error", "✗", "Unseen error"),
        # `⊘`, not `✗`: an interruption is unfinished work, not a failure.
        ("interrupted", "⊘", "Unseen interruption"),
        # The retire-for-build arm normalizes to the interruption treatment on
        # the sidebar too (2026-09-29): "complete" would claim the cut turn
        # finished and "error" would wear the failure framing the arm exists
        # to remove — the rail's ``transcript_index`` makes the same call. The
        # label gains the cause (design round 2, D3): "Interrupted" alone
        # means the OPERATOR stopped it, and a build drain has no operator act
        # behind it.
        ("retired", "⊘", "Unseen interruption — retired for an update"),
    ]
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        _quiesce_sidebar_refresh(app)
        sidebar = app._session_sidebar
        for kind, glyph, words in cases:
            # An ARMED WAKE on the row is the case M2 names: without the
            # override this row would draw the wake glyph beside "Unseen …".
            entry = CatalogEntry(
                SessionRow("u" * 12, now, f"unseen {kind}", live_state="idle", wakes=2),
                human_token="direct" if kind == "complete" else "",
                unseen=True,
                completion_kind=kind,
            )
            sidebar.set_entries([entry])
            if sidebar._timer is not None:
                sidebar._timer.pause()
            await pilot.pause()
            painted = [
                "".join(segment.text for segment in line)
                for line in sidebar.render_lines(
                    Region(0, 0, sidebar.size.width, sidebar.size.height)
                )
            ]
            row = next(line for line in painted if f"unseen {kind}" in line)
            assert glyph in row, (kind, row)
            assert entry.status == words, (kind, entry.status)
            # The wake glyph must NOT be what a user sees on an unseen row.
            assert "◷" not in row, (kind, row)


@pytest.mark.asyncio
async def test_a_busy_row_keeps_its_spinner_while_a_completion_is_unacknowledged():
    """The operator's reported bug, as a test: a resumed session drew ``✗``.

    ``unseen`` is a LEVEL, not an edge — it stays true from the moment a turn
    completes until somebody READS that session, and resuming a session does
    not acknowledge it (``AttentionStore`` clears it only when
    ``receipts.acknowledged`` catches up to ``completions.sequence``). The
    sidebar's unseen override sat unconditionally above the live-state mark,
    so a session the operator had already resumed — actively streaming, its
    runtime publishing ``busy`` — kept painting the mark from its PREVIOUS
    turn over its own spinner. Seven such rows read as a screen of failures
    while every one of them was working.

    The row is asserted as still-unseen, because the fix is a precedence
    change and not an acknowledgement: the completion is still unread, and
    the moment the turn finishes the mark must come back.
    """
    from textual.geometry import Region

    from local_operator.tui.terminal_title import SPINNER_FRAMES

    now = time.time()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        _quiesce_sidebar_refresh(app)
        sidebar = app._session_sidebar
        for kind in ("complete", "error", "interrupted"):
            entry = CatalogEntry(
                SessionRow("b" * 12, now, f"resumed {kind}", live_state="busy"),
                unseen=True,
                completion_kind=kind,
            )
            sidebar.set_entries([entry])
            if sidebar._timer is not None:
                sidebar._timer.stop()
                sidebar._timer = None
            sidebar._frame = 2
            sidebar.refresh()
            await pilot.pause()
            painted = [
                "".join(segment.text for segment in line)
                for line in sidebar.render_lines(
                    Region(0, 0, sidebar.size.width, sidebar.size.height)
                )
            ]
            row = next(line for line in painted if f"resumed {kind}" in line)
            assert SPINNER_FRAMES[2] in row, (kind, row)
            # None of the completion marks may survive on a working row.
            for stale in ("✓", "✗", "⊘"):
                assert stale not in row, (kind, stale, row)
            assert entry.status == "Working", (kind, entry.status)
            # The completion is still UNREAD — this is precedence, not a receipt.
            assert entry.unseen, kind


@pytest.mark.asyncio
async def test_an_interrupted_row_draws_its_own_glyph_and_not_the_error_mark():
    """``✗`` is errors only; an interruption is not a failure.

    The operator's store held 526 ``complete`` and 41 ``interrupted`` rows and
    ZERO ``error`` rows, so before this every ``✗`` ever rendered in the
    sidebar was an interruption wearing the failure glyph.
    """
    from textual.geometry import Region

    now = time.time()
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        _quiesce_sidebar_refresh(app)
        sidebar = app._session_sidebar
        painted_by_kind = {}
        for kind in ("complete", "error", "interrupted"):
            entry = CatalogEntry(
                SessionRow("c" * 12, now, f"idle {kind}", live_state="idle"),
                human_token="direct" if kind == "complete" else "",
                unseen=True,
                completion_kind=kind,
            )
            sidebar.set_entries([entry])
            if sidebar._timer is not None:
                sidebar._timer.pause()
            await pilot.pause()
            painted = [
                "".join(segment.text for segment in line)
                for line in sidebar.render_lines(
                    Region(0, 0, sidebar.size.width, sidebar.size.height)
                )
            ]
            painted_by_kind[kind] = next(line for line in painted if f"idle {kind}" in line)
        assert "⊘" in painted_by_kind["interrupted"], painted_by_kind["interrupted"]
        assert "✗" not in painted_by_kind["interrupted"], painted_by_kind["interrupted"]
        assert "✗" in painted_by_kind["error"], painted_by_kind["error"]
        assert "⊘" not in painted_by_kind["error"], painted_by_kind["error"]
        assert "✓" in painted_by_kind["complete"], painted_by_kind["complete"]


@pytest.mark.asyncio
async def test_no_reachable_unseen_row_pairs_a_glyph_with_the_wrong_words():
    """The ``unseen`` product, exhaustively, on the RENDERED row.

    The sibling ``test_no_reachable_row_state_pairs_a_glyph_with_the_wrong_words``
    excludes ``unseen`` on the grounds that it short-circuits ``status`` ahead
    of every branch that function enumerates. That reasoning was sound and the
    exclusion still cost us the reported bug: with the fourth dimension tested
    only through three hand-picked rows, "unseen AND busy" — the combination
    the operator actually hit, on seven rows at once — was covered by nothing.

    So this is the same exhaustive treatment applied to the dimension that was
    left out, driven through the real render because the sidebar's override is
    the only place the pairing becomes real.
    """
    from textual.geometry import Region

    from local_operator.session.catalog import wedged_status
    from local_operator.tui.terminal_title import SPINNER_FRAMES
    from local_operator.tui.widgets.session_picker import WEDGED_MARKER

    #: Which words may accompany each glyph on an unseen row. ``✗`` carries
    #: ``Unseen error`` ONLY, and the wedged state carries its own glyph:
    #: before this, ``✗`` was listed for both, which is the contradiction the
    #: pairing check exists to catch — a wedged row wore the failure mark.
    ALLOWED = {
        "✓": {"Unseen completion"},
        "✗": {"Unseen error"},
        "⊘": {"Unseen interruption", "Unseen interruption — retired for an update"},
        WEDGED_MARKER: {wedged_status()},
        "!": {"Approval needed", "Answer needed"},
    }
    now = time.time()
    app = OperatorApp(lambda: _factory(FakeSession()))
    checked = 0
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        _quiesce_sidebar_refresh(app)
        sidebar = app._session_sidebar
        for kind in ("complete", "error", "interrupted"):
            for state in ("", "idle", "attached", "busy", "wedged"):
                for pending in (None, "approval", "ask"):
                    for wakes, dormant in ((0, False), (2, False), (1, True)):
                        entry = CatalogEntry(
                            SessionRow(
                                "d" * 12,
                                now,
                                "pairing probe",
                                live_state=state,
                                pending=pending,
                                wakes=wakes,
                                wakes_dormant=dormant,
                            ),
                            unseen=True,
                            completion_kind=kind,
                            human_token="direct" if kind == "complete" else "",
                        )
                        sidebar.set_entries([entry])
                        if sidebar._timer is not None:
                            sidebar._timer.stop()
                            sidebar._timer = None
                        sidebar._frame = 2
                        sidebar.refresh()
                        await pilot.pause()
                        painted = [
                            "".join(segment.text for segment in line)
                            for line in sidebar.render_lines(
                                Region(0, 0, sidebar.size.width, sidebar.size.height)
                            )
                        ]
                        row = next(line for line in painted if "pairing probe" in line)
                        status = entry.status
                        case = (kind, state, pending, wakes, dormant, row, status)
                        glyph = next((g for g in ALLOWED if g in row), "")
                        if SPINNER_FRAMES[2] in row:
                            # Working outranks the mark, and says so.
                            assert status == "Working", case
                            assert not glyph, case
                        else:
                            assert glyph, case
                            assert status in ALLOWED[glyph], case
                        checked += 1
    # 3 kinds x 5 states x 3 gates x 3 wake shapes.
    assert checked == 135, checked


# --- notification-click routing (PR #750, round 1 remediation) ---------------
#
# These drive `OperatorApp.viewer_resume_session` — the method a notification
# click reaches over the viewer endpoint — against the REAL app rather than a
# double, because the findings they guard are both about the app-side path the
# double cannot have: which switch route runs (D1) and what "displayed" means
# when the target cannot open (D2).


def _call_from_viewer_thread(app: OperatorApp, session_id: str) -> "Future[str]":
    """Invoke the click's entry point the way the endpoint does: off the app's
    thread, on its own PERSISTENT loop.

    Calling it from Textual's thread is refused by contract
    (``call_from_thread`` raises), so faking that would exercise a path that
    does not exist.

    THE LOOP IS NOT ``asyncio.run``, and that is load-bearing rather than
    stylistic. ``asyncio.run`` calls ``shutdown_default_executor`` on the way
    out, which JOINS any worker thread still blocked in ``to_thread`` — so a
    timeout that fired correctly at 0.5 s did not return to the caller until the
    stranded worker finished 30 s later, and the wedge test below read that as
    an unbounded hop. Measured in isolation: ``wait_for`` fired at 0.50 s,
    ``asyncio.run`` returned at 30.02 s. ``ViewerServer`` runs its loop with
    ``run_until_complete`` on a long-lived thread and never tears it down per
    call, so the harness matches production and the test measures the bound
    rather than the teardown.
    """
    pool = ThreadPoolExecutor(max_workers=1)
    loop = asyncio.new_event_loop()

    def run() -> str:
        try:
            return loop.run_until_complete(app.viewer_resume_session(session_id))
        finally:
            # Deliberately NOT `shutdown_default_executor`; see above.
            loop.close()

    future = pool.submit(run)
    pool.shutdown(wait=False)
    return future


@pytest.mark.asyncio
async def test_a_notification_click_switches_by_the_sidebars_own_route():
    """D1: the click must not answer a gate the user parked in the session it
    leaves.

    ``/resume`` reloads through ``_deny_queued_approvals``, so routing the click
    that way silently answered "no" to a pending approval in the OUTGOING
    session and rendered no receipt — a click about session B spending session
    A's decision. ``docs/SESSION_SIDEBAR.md`` forbids it of a switch in as many
    words, and ``viewer_resume_session``'s own docstring claimed to inherit that
    invariant while taking the other path.

    Asserted structurally, on WHICH route runs: the sidebar navigation is the
    one that suspends gates (``_suspend_sidebar_gates``) rather than denying
    them, so "the click starts a sidebar navigation and runs no /resume" is the
    property, and it cannot drift the way a re-derived gate assertion could.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        selected: list[str] = []
        commands: list[str] = []

        def settle(session_id: str):
            selected.append(session_id)
            done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            done.set_result(None)
            task = asyncio.ensure_future(asyncio.sleep(0))
            # Pretend the navigation landed: the ack is resolved against what
            # is on screen, so the identity has to move for a success.
            app._adopted_session_id = session_id
            return task

        with (
            patch.object(app, "_select_sidebar_session", side_effect=settle),
            patch.object(app, "_run_slash_command", side_effect=commands.append),
            patch.object(type(app._session), "session_id", property(lambda _s: "target-session")),
        ):
            future = _call_from_viewer_thread(app, "target-session")
            for _ in range(200):
                if future.done():
                    break
                await pilot.pause()
                await asyncio.sleep(0.01)
            detail = future.result(timeout=5)

        assert detail == "displayed target-session"
        assert selected == ["target-session"], "the click must use the sidebar's navigation"
        assert commands == [], (
            "no slash command may run: /resume denies the outgoing session's "
            "parked approval, which a switch must never do"
        )


@pytest.mark.asyncio
async def test_a_click_on_a_session_that_cannot_open_does_not_claim_success():
    """D2: the ack means DISPLAYED, not dispatched.

    ``open_session`` skips its spawn fallback on this ack, so reporting success
    for a session that failed to open cost the user both outcomes — no new
    window AND the conversation they were reading. ``SessionNavigation`` reports
    failure through its ``failed`` callback and completes its task NORMALLY, so
    the task's own outcome is not the answer; what is on screen is.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)

        def settle(session_id: str):
            # The navigation runs and finishes; the binding never moves, which
            # is exactly what a failed boot looks like from here.
            return asyncio.ensure_future(asyncio.sleep(0))

        with (
            patch.object(app, "_select_sidebar_session", side_effect=settle),
            patch.object(
                type(app._session), "session_id", property(lambda _s: "still-the-old-one")
            ),
        ):
            future = _call_from_viewer_thread(app, "cannot-open")
            for _ in range(200):
                if future.done():
                    break
                await pilot.pause()
                await asyncio.sleep(0.01)
            with pytest.raises(Exception) as excinfo:
                future.result(timeout=5)

        assert "cannot-open" in str(excinfo.value), (
            "a failed switch must raise so the ack is an error frame and the "
            "click falls through to its spawn fallback"
        )


@pytest.mark.asyncio
async def test_a_blocking_app_hop_does_not_outlast_the_click_bound():
    """MAJOR-2: the hop into Textual is bounded, and now really is.

    ``App.call_from_thread`` ends in a bare ``future.result()`` — it blocks its
    caller with no timeout of its own — so a ``wait_for`` placed AFTER it never
    applied to the hazard the docstring named, and an app wedged in a nested
    pump ran 30 s against a 12 s outer bound. The blocking enqueue is inside the
    bound now, via ``to_thread``.

    **THE HAZARD IS SIMULATED IN ``call_from_thread`` ITSELF, not by wedging the
    app's loop, and that is not a shortcut.** A first version of this test
    blocked Textual's loop with ``call_later`` — but the pilot's own coroutine
    runs ON that loop, so the test body could not advance until the block
    expired either. It measured its own suspension (32 s per run) rather than
    the bound, and would have reported success for the wrong reason. Patching
    the blocking call reproduces exactly the property under test — an enqueue
    that never returns — while leaving the loop able to run the assertions.
    """
    from local_operator.session.runtime.viewers import VIEWER_RESUME_TIMEOUT_S

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entered = threading.Event()
        released = threading.Event()

        def never_returns(callback, *args, **kwargs):
            # What a wedged app does to its caller: the callback is enqueued and
            # nothing ever services it.
            entered.set()
            released.wait(timeout=30)

        try:
            with (
                patch.object(type(app), "call_from_thread", never_returns),
                patch("local_operator.session.runtime.viewers.VIEWER_RESUME_TIMEOUT_S", 0.5),
            ):
                started = time.monotonic()
                future = _call_from_viewer_thread(app, "anything")
                with pytest.raises(asyncio.TimeoutError):
                    # Generous relative to the 0.5 s bound and far below the
                    # 30 s block, so the two outcomes are unambiguous.
                    await asyncio.to_thread(future.result, 10)
                elapsed = time.monotonic() - started
        finally:
            released.set()

        assert entered.is_set(), "precondition: the blocking hop must have been entered"
        assert elapsed < 5.0, (
            f"the bound did not apply to the blocking hop: gave up after "
            f"{elapsed:.1f}s against a 0.5s bound (the real one is "
            f"{VIEWER_RESUME_TIMEOUT_S}s)"
        )


@pytest.mark.asyncio
async def test_the_real_hosts_focus_call_runs_off_the_serving_loop():
    """MAJOR-1/Q2: the property asserted against the METHOD THAT SHIPS.

    ``tests/unit/session/test_viewer_routing.py`` guards this shape too, but
    through a double — so it proves the contract is expressible, not that
    ``OperatorApp.viewer_focus_window`` honours it. Deleting the ``to_thread``
    hop in ``app.py`` leaves that test green (verified). This one is the guard
    that goes red for it, which is what both review streams asked for: this is
    the method whose blocking ``subprocess.run`` would freeze the TUI, and the
    frozen-loop class is invisible to a Python-level probe once it happens.

    ``activate_window`` is patched to report its thread rather than to touch the
    window server: the question is WHERE it ran, and a real OS call would make
    this test depend on a macOS window server that CI does not have.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ran_on: list[int] = []

        def fake_activate() -> bool:
            ran_on.append(threading.get_ident())
            return True

        with patch("local_operator.tui.window_focus.activate_window", fake_activate):
            handler_thread: list[int] = []

            async def call() -> str:
                handler_thread.append(threading.get_ident())
                return await app.viewer_focus_window()

            loop = asyncio.new_event_loop()
            try:
                detail = await asyncio.to_thread(loop.run_until_complete, call())
            finally:
                loop.close()

        assert detail == "activated"
        assert ran_on, "precondition: the activation must actually have been attempted"
        assert handler_thread, "precondition: the host coroutine must have run"
        # PRECONDITION: the coroutine ran on its own loop thread, not Textual's
        # — otherwise "different from the handler" says nothing about the loop
        # this endpoint has to keep serving.
        assert handler_thread[0] != threading.get_ident()
        assert ran_on[0] != handler_thread[0], (
            "the OS call ran on the loop serving the click; a slow window "
            "server would stall the endpoint and the click would fall back to "
            "spawning the very window this feature removes"
        )


async def _pump_until(pilot, predicate, *, what: str, turns: int = 2000) -> None:
    """Pump Textual until ``predicate`` holds, then return immediately.

    Bounded by TURNS rather than by a wall-clock budget: per-test durations here
    vary by orders of magnitude under xdist contention, and a fixed drain both
    flakes and taxes every run with time the work did not need. The deadline is
    a backstop against a wedge, never the assertion — see AGENTS.md, "Wait on
    the event, never on the clock".
    """
    for _ in range(turns):
        if predicate():
            return
        await pilot.pause()
        await asyncio.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.mark.asyncio
async def test_a_switch_that_overruns_the_bound_cannot_also_commit():
    """Q3: never both — a click causes a switch or a spawn, never one of each.

    The derived bounds fixed the CLIENT giving up first; they did not stop the
    APP from committing behind the endpoint's back. ``wait_for`` cancels the
    waiter, not the navigation, so a switch slower than
    ``VIEWER_RESUME_TIMEOUT_S`` still landed on screen after the endpoint had
    answered failure — ``deliver_click`` reported ``switched=False``,
    ``resume_click.open_session`` spawned a window, and the session switched
    underneath it. QA measured the threshold move rather than close: clean at
    9.8 s, both outcomes at 10.2 s and every value above.

    THE ASSERTION IS THE CONJUNCTION, not the timeout. A test that only checked
    "the endpoint raised" passes with the defect fully present — that is the
    whole shape of this bug. So this checks what the CALLER would do with the
    answer against what is actually on screen: a raise means the caller spawns,
    so the binding must not have moved; a success means it does not spawn, so
    the binding must have. Either is correct; only the pair is the defect.

    The navigation is slowed inside ``prepare`` — where a cold transcript's real
    seconds go — so the commit is genuinely still ahead of it when the bound
    expires, rather than being suppressed before it starts.
    """
    from local_operator.session.runtime import viewers

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        committed: list[str] = []

        async def slow_prepare(session_id: str, *args, **kwargs):
            # Comfortably longer than the patched bound, so the endpoint gives
            # up while the switch is genuinely still in flight. Both are scaled
            # down together: what is under test is the ORDER of the bound, the
            # fence and the commit, which is scale-free.
            await asyncio.sleep(1.0)
            return session_id

        def commit(session_id: str, prepared, generation: int):
            # What a real commit does that matters here: move the binding.
            committed.append(session_id)
            app._adopted_session_id = session_id
            return None

        navigation = app._sidebar_navigation
        with (
            patch.object(navigation, "_prepare", slow_prepare),
            patch.object(navigation, "_commit", commit),
            patch.object(navigation, "_release", lambda prepared: asyncio.sleep(0)),
            patch.object(viewers, "VIEWER_RESUME_TIMEOUT_S", 0.3),
            patch.object(viewers, "VIEWER_ABANDON_SETTLE_S", 2.5),
            patch.object(
                type(app._session),
                "session_id",
                property(lambda _s: committed[-1] if committed else "origin"),
            ),
        ):
            future = _call_from_viewer_thread(app, "target-session")
            await _pump_until(pilot, future.done, what="the endpoint to answer")
            try:
                detail = future.result(timeout=5)
                switched = True
            except (TimeoutError, RuntimeError):
                # NARROW ON PURPOSE. The endpoint answers failure with exactly
                # these two -- the bound expiring, or "could not display" -- so
                # catching `Exception` here would file a genuine defect in the
                # click path (an AttributeError in `apply`, say) as a perfectly
                # ordinary spawn, and the assertion below would pass while the
                # thing it guards was broken.
                detail = ""
                switched = False

            # The defect commits AFTER the endpoint has answered, so answering
            # is not the end of it: settle the navigation itself before reading
            # what landed, or a late commit is simply missed.
            task = navigation._task
            await _pump_until(
                pilot,
                lambda: task is None or task.done(),
                what="the navigation to settle",
            )

        landed = "target-session" in committed
        spawn_would_run = not switched
        assert not (landed and spawn_would_run), (
            "DOUBLE ACTION: the switch committed at "
            f"{committed!r} while the endpoint answered failure, so the click "
            "delivers a session switch AND a duplicate window — the exact "
            "outcome this feature exists to prevent"
        )
        assert switched == landed, (
            f"the ack must describe what happened: switched={switched} "
            f"detail={detail!r} committed={committed!r}"
        )


@pytest.mark.asyncio
async def test_abandoning_an_overrun_click_leaves_the_outgoing_session_whole():
    """Q3, the other half: the cure must not be worse than the disease.

    Cancelling mid-switch was the stated reason for NOT adding cancellation in
    round 2 — a half-swapped app is worse than a duplicate window. This asserts
    the outcome rather than the reasoning.

    THE PREPARATION HERE REFUSES TO BE CANCELLED, deliberately. That models the
    case the endpoint's own docstring concedes — enqueued work that cannot be
    recalled — and it is what makes this a test of the FENCE rather than of
    ``task.cancel()``. If the guarantee rested on cancellation being delivered
    in time it would be a race; it rests instead on the generation bump, which
    is synchronous, and on ``SessionNavigation`` running no await between its
    final generation check and ``_commit``. So the un-cancellable navigation
    below runs to completion and STILL cannot commit, and its preparation is
    released through the same path a user's own cancel uses.
    """
    from local_operator.session.runtime import viewers

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        app._editor().load_text("half-typed thought")
        await pilot.pause()
        released: list[str] = []
        committed: list[str] = []
        prepared_fully: list[str] = []

        async def stubborn_prepare(session_id: str, *args, **kwargs):
            # Work that outlives its cancellation, as a blocking enqueue does.
            inner = asyncio.ensure_future(asyncio.sleep(1.0))
            while not inner.done():
                try:
                    await asyncio.shield(inner)
                except asyncio.CancelledError:
                    pass
            prepared_fully.append(session_id)
            return session_id

        async def release(prepared) -> None:
            released.append(prepared)

        navigation = app._sidebar_navigation
        with (
            patch.object(navigation, "_prepare", stubborn_prepare),
            patch.object(navigation, "_commit", lambda *a: committed.append(a[0])),
            patch.object(navigation, "_release", release),
            patch.object(viewers, "VIEWER_RESUME_TIMEOUT_S", 0.3),
            patch.object(viewers, "VIEWER_ABANDON_SETTLE_S", 2.5),
        ):
            future = _call_from_viewer_thread(app, "target-session")
            await _pump_until(pilot, future.done, what="the endpoint to answer")
            with pytest.raises(Exception):
                future.result(timeout=5)
            # The un-cancellable preparation must be allowed to FINISH: the
            # property is that it cannot commit even then.
            task = navigation._task
            await _pump_until(
                pilot,
                lambda: bool(prepared_fully) and (task is None or task.done()),
                what="the stubborn preparation to run to completion",
            )

        assert prepared_fully == ["target-session"], (
            "precondition: the preparation must have survived cancellation and "
            "run to completion, or this proves nothing about the fence"
        )
        assert committed == [], (
            "the fence must stop a completed preparation from committing after "
            "the endpoint answered failure"
        )
        assert released == [
            "target-session"
        ], f"the fenced preparation must be released, not leaked: {released!r}"
        # The outgoing conversation is untouched: still bound, still typed in.
        assert app._session is not None
        assert (
            app._editor().text == "half-typed thought"
        ), "the draft the user was holding must survive an abandoned click"
        assert navigation.requested_id == "", "the navigation boundary must be released"
        assert not [t for t in navigation._tasks if not t.done()], "no navigation task may leak"


@pytest.mark.asyncio
async def test_a_click_the_app_services_late_cannot_start_a_switch_at_all():
    """MAJOR-3: the give-up must bind the app that is merely SLOW, not only the
    one that is wedged.

    The `not started` branch used to raise on the premise that an expired bound
    with no recorded navigation meant none could exist — true for an app that
    NEVER services the enqueue, false for one that services it LATE. The
    endpoint's own docstring concedes the second case: a timeout strands the
    worker until Textual gets to the callback, which cannot be recalled. When
    that worker finally ran it started a real navigation behind an endpoint that
    had already answered failure, so the caller had spawned its window and the
    session then switched underneath it — a switch AND a duplicate window, the
    exact pair this feature removes, reached through the sibling branch of the
    one Q3 closed.

    NOTHING ON THE CLICK PATH IS PATCHED HERE, and that is the point. Textual's
    loop is simply blocked past the bound, which on a box running 8-17 sessions
    at load 150+ is the ordinary state rather than an exotic one. A probe that
    patched `call_from_thread` to be slow would prove only that the patch works.

    The guarantee is a REFUSAL rather than a check: the endpoint publishes that
    it has given up before it hops, and `apply` reads that on Textual's thread
    before it can create anything. A check would race the creation it is trying
    to catch, since the two run on different threads; a refusal is ordered by
    the same thread that would do the work.
    """
    from local_operator.session.runtime import viewers

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        committed: list[str] = []

        async def prepare(session_id: str, *args, **kwargs):
            return session_id

        def commit(session_id: str, prepared, generation: int):
            committed.append(session_id)
            app._adopted_session_id = session_id
            return None

        navigation = app._sidebar_navigation
        with (
            patch.object(navigation, "_prepare", prepare),
            patch.object(navigation, "_commit", commit),
            patch.object(navigation, "_release", lambda prepared: asyncio.sleep(0)),
            patch.object(viewers, "VIEWER_RESUME_TIMEOUT_S", 0.3),
            patch.object(viewers, "VIEWER_ABANDON_SETTLE_S", 2.5),
            patch.object(
                type(app._session),
                "session_id",
                property(lambda _s: committed[-1] if committed else "origin"),
            ),
        ):
            future = _call_from_viewer_thread(app, "target-session")
            # Block Textual's own thread past the bound with no pump at all, so
            # the enqueue is not serviced until after the endpoint has given up.
            # A sleep on this thread IS the condition under test.
            time.sleep(0.9)

            await _pump_until(pilot, future.done, what="the endpoint to answer")
            try:
                detail = future.result(timeout=5)
                switched = True
            except (TimeoutError, RuntimeError):
                # NARROW ON PURPOSE. The endpoint answers failure with exactly
                # these two -- the bound expiring, or "could not display" -- so
                # catching `Exception` here would file a genuine defect in the
                # click path (an AttributeError in `apply`, say) as a perfectly
                # ordinary spawn, and the assertion below would pass while the
                # thing it guards was broken.
                detail = ""
                switched = False

            # The stranded hop is still pending. Servicing it is the whole
            # hazard, so pump well past it rather than stopping at the answer.
            for _ in range(400):
                await pilot.pause()
                await asyncio.sleep(0.005)
                task = navigation._task
                if committed and (task is None or task.done()):
                    break

        landed = "target-session" in committed
        spawn_would_run = not switched
        assert not (landed and spawn_would_run), (
            "DOUBLE ACTION via a LATE-serviced hop: the switch committed at "
            f"{committed!r} while the endpoint answered failure, so the click "
            "delivers a session switch AND a duplicate window"
        )
        assert switched == landed, (
            f"the ack must describe what happened: switched={switched} "
            f"detail={detail!r} committed={committed!r}"
        )


@pytest.mark.asyncio
async def test_an_abandoned_click_cannot_cancel_the_switch_the_user_began():
    """MINOR-7: `abandon` is scoped to ONE task, and the scoping is load-bearing.

    `cancel()` stops whatever navigation is current, which is right for a user
    changing their mind and catastrophic for a click giving up on itself: by the
    time an overrunning click abandons, the current navigation may be the USER'S,
    started meanwhile from the sidebar. Cancelling that loses a switch they asked
    for and commits nothing — worse than the duplicate window being fixed.

    THE INTERLEAVING IS CONSTRUCTED, NOT RACED. Wall-clock racing cannot reach
    it reliably: measured, the click's abandon fires ~13 ms before the user's
    select, so the ordering under test simply does not occur on its own. Driving
    the user's select from inside the click's own preparation makes the hazardous
    order the only one this test can produce, which is what lets it hold the
    guard down. Mutating the scoping check out (`if self._task is not task or
    task.done(): return False` → `pass`) turns this red; it left the rest of the
    suite green, which is why the guard needed a test of its own.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        committed: list[str] = []
        navigation = app._sidebar_navigation
        started_user: list["asyncio.Task[None]"] = []
        user_may_finish = asyncio.Event()

        async def prepare(session_id: str, *args, **kwargs):
            if session_id == "click-session":
                # The user reaches the sidebar while the click is still
                # preparing, so THEIR navigation is the current one when the
                # click below gives up. This is the ordering the guard exists
                # for, made deterministic rather than waited for.
                if not started_user:
                    started_user.append(navigation.select("user-session"))
                await asyncio.sleep(1.0)
                return session_id
            # The user's own preparation is held OPEN across the abandon, so
            # their navigation is genuinely in flight when the click gives up.
            # Letting it commit first would make an unscoped abandon look
            # harmless: the damage is to a switch still being prepared.
            await user_may_finish.wait()
            return session_id

        def commit(session_id: str, prepared, generation: int):
            committed.append(session_id)
            return None

        with (
            patch.object(navigation, "_prepare", prepare),
            patch.object(navigation, "_commit", commit),
            patch.object(navigation, "_release", lambda prepared: asyncio.sleep(0)),
        ):
            click_task = navigation.select("click-session")
            await _pump_until(pilot, lambda: bool(started_user), what="the user's own switch")

            user_task = started_user[0]
            # Exactly what the endpoint's timeout does, on Textual's thread,
            # while the user's switch is still preparing.
            stopped = navigation.abandon(click_task)
            user_may_finish.set()
            await _pump_until(pilot, lambda: user_task.done(), what="the user's switch to settle")

        # The CONSEQUENCE first: an unscoped abandon does not merely return the
        # wrong value, it cancels the user's switch and commits nothing, which
        # is a worse outcome than the duplicate window this feature removes.
        assert committed == ["user-session"], (
            "the switch the USER began must still commit after an overrunning "
            f"click gave up: committed={committed!r}"
        )
        assert user_task.cancelled() is False, (
            "the user's switch must not be cancelled by a click abandoning "
            "its own overrun request"
        )
        assert stopped is False, (
            "abandon must refuse a task that is no longer the current "
            "navigation: the click's own switch was superseded by the user's"
        )


@pytest.mark.asyncio
async def test_a_hop_the_pool_starts_late_is_refused_rather_than_fenced():
    """MAJOR-3, the ordering the abandon hop alone cannot cover.

    The endpoint has two mechanisms and they carry DIFFERENT orderings, which is
    why both exist. Normally `apply` is enqueued first and Textual services it
    first, so by the time the timeout hops back there is a real navigation and
    the fence stops it — that is
    ``test_a_click_the_app_services_late_cannot_start_a_switch_at_all``.

    This is the other order. When the endpoint's first ``to_thread`` cannot even
    start — a saturated pool on a box already running 8-17 sessions — the
    abandon callback is serviced BEFORE `apply` is. The fence then has nothing
    to fence: `started` is empty because no navigation exists yet, and one is
    created afterwards, behind an endpoint that has already answered failure.

    Only the refusal covers this, and it is why the give-up is published as a
    decision rather than performed as a check. Proven by mutation: removing the
    refusal while KEEPING the symmetric hop leaves this red
    (``committed=['target-session']`` against ``switched=False``) while the
    sibling test above stays green, so neither mechanism is a decoration.

    Only the enqueue is delayed; nothing on the click path is patched.
    """
    from local_operator.session.runtime import viewers

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        committed: list[str] = []

        async def prepare(session_id: str, *args, **kwargs):
            return session_id

        def commit(session_id: str, prepared, generation: int):
            committed.append(session_id)
            app._adopted_session_id = session_id
            return None

        navigation = app._sidebar_navigation
        real_call_from_thread = app.call_from_thread
        serviced: list[str] = []

        def late_pool(fn, *args, **kwargs):
            serviced.append(getattr(fn, "__name__", "?"))
            if getattr(fn, "__name__", "") == "apply":
                # The pool cannot start this worker until after the bound has
                # expired and the abandon hop has run. The delay is on the
                # ENQUEUE, not on the navigation.
                time.sleep(0.8)
            return real_call_from_thread(fn, *args, **kwargs)

        with (
            patch.object(navigation, "_prepare", prepare),
            patch.object(navigation, "_commit", commit),
            patch.object(navigation, "_release", lambda prepared: asyncio.sleep(0)),
            patch.object(viewers, "VIEWER_RESUME_TIMEOUT_S", 0.3),
            patch.object(viewers, "VIEWER_ABANDON_SETTLE_S", 2.5),
            patch.object(app, "call_from_thread", late_pool),
            patch.object(
                type(app._session),
                "session_id",
                property(lambda _s: committed[-1] if committed else "origin"),
            ),
        ):
            future = _call_from_viewer_thread(app, "target-session")
            await _pump_until(pilot, future.done, what="the endpoint to answer")
            try:
                detail = future.result(timeout=5)
                switched = True
            except (TimeoutError, RuntimeError):
                # NARROW ON PURPOSE. The endpoint answers failure with exactly
                # these two -- the bound expiring, or "could not display" -- so
                # catching `Exception` here would file a genuine defect in the
                # click path (an AttributeError in `apply`, say) as a perfectly
                # ordinary spawn, and the assertion below would pass while the
                # thing it guards was broken.
                detail = ""
                switched = False

            for _ in range(600):
                await pilot.pause()
                await asyncio.sleep(0.005)
                task = navigation._task
                if committed and (task is None or task.done()):
                    break

        landed = "target-session" in committed
        assert not (landed and not switched), (
            "DOUBLE ACTION via a hop the pool started late: the switch "
            f"committed at {committed!r} while the endpoint answered failure"
        )
        assert switched == landed, (
            f"the ack must describe what happened: switched={switched} "
            f"detail={detail!r} committed={committed!r}"
        )


@pytest.mark.asyncio
async def test_a_click_superseded_by_a_click_for_the_same_session_does_not_spawn():
    """Q4: two clicks on the SAME session must not yield a switch and a spawn.

    ``SessionNavigation.select`` bumps the generation and cancels the current
    navigation — correct for a user changing their mind, and it means a second
    click inside the preparation window retires the first. The first click was
    then truthfully told "not displayed" (its successor had not committed yet)
    and fell through to its spawn, so the app switched to the session a window
    had just been opened for. The fence never ran here: neither click exceeded
    its bound, so this is a different path from the overrun cases above.

    The question a click actually asks is "is the user going to end up here",
    so a navigation retired for heading to the SAME place is followed rather
    than reported on. A different target is untouched — that click really is
    about a session that is not being displayed, and it should still spawn.
    """
    from local_operator.session.runtime import viewers

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        committed: list[str] = []

        async def prepare(session_id: str, *args, **kwargs):
            # Long enough that the second click lands while the first is still
            # preparing, which is the window this defect lives in.
            await asyncio.sleep(0.5)
            return session_id

        def commit(session_id: str, prepared, generation: int):
            committed.append(session_id)
            app._adopted_session_id = session_id
            return None

        navigation = app._sidebar_navigation
        with (
            patch.object(navigation, "_prepare", prepare),
            patch.object(navigation, "_commit", commit),
            patch.object(navigation, "_release", lambda prepared: asyncio.sleep(0)),
            patch.object(viewers, "VIEWER_RESUME_TIMEOUT_S", 5.0),
            patch.object(viewers, "VIEWER_ABANDON_SETTLE_S", 2.5),
            patch.object(
                type(app._session),
                "session_id",
                property(lambda _s: committed[-1] if committed else "origin"),
            ),
        ):
            first = _call_from_viewer_thread(app, "target-session")
            # A few turns, not a sleep: the second click must arrive while the
            # first is preparing, and the preparation is what bounds that.
            for _ in range(3):
                await pilot.pause()
                await asyncio.sleep(0.005)
            second = _call_from_viewer_thread(app, "target-session")

            await _pump_until(
                pilot,
                lambda: first.done() and second.done(),
                what="both clicks to answer",
            )
            outcomes = []
            for future in (first, second):
                try:
                    future.result(timeout=5)
                    outcomes.append("switch")
                except (TimeoutError, RuntimeError):
                    # Narrow for the same reason as the tests above: only these
                    # two mean "the click spawns", and an unexpected error
                    # recorded as a spawn would let this pass vacuously.
                    outcomes.append("spawn")

        # THE INVARIANT IS AGREEMENT, NOT A COUNT. Whether the second click
        # lands inside the first's preparation or after it has committed is a
        # scheduling outcome this test cannot pin under contention — and both
        # are correct. What must never happen is a click reporting failure, and
        # so spawning a window, for a session that is on screen.
        assert "spawn" not in outcomes, (
            "a click superseded by another click for the SAME session must not "
            f"spawn a window the successor then switches underneath: {outcomes}"
        )
        assert committed and set(committed) == {"target-session"}, (
            "every switch that landed must be the session the clicks asked " f"for: {committed!r}"
        )


@pytest.mark.asyncio
async def test_a_speculatively_leased_source_is_parked_and_stays_subscribed():
    """The N-way fan-in guard, at the seam that creates the attachments.

    `_prewarm_sidebar` leases a real, subscribed source for every live session
    the sidebar can see. Those sources are speculative: nothing they receive is
    painted until the user clicks one, and at 12 streaming sessions delivering
    them anyway cost ~229 discarded events/s and +9 points of a core -- work
    whose result is thrown away. It is NOT a keystroke-latency fix; see
    `EventController.set_parked` for the measurements that retired that claim.

    Two halves, and BOTH are load-bearing:

    * the controller must be PARKED, so per-token traffic is declined; and
    * it must still be SUBSCRIBED, because `AttachedSession._emit_or_buffer`
      buffers rather than drops when no handler is registered -- an
      unsubscribed parked source silently accumulates its owner's entire
      stream (measured: 8,169 events across 12 sources in 25 s) and dumps it
      in one drain at commit, landing on the click this whole cache exists to
      make fast.
    """
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from local_operator.session.attached import AttachedSession

    remote = MagicMock(spec=AttachedSession)
    # ``owns_runtime`` is a property: ``spec=`` constrains which names exist but
    # does not run them, so a spec'd mock auto-fabricates a TRUTHY ``Mock`` —
    # the exact opposite of the viewer this stands in for. Same pattern as
    # the two sibling tests above (line 596/700).
    remote.owns_runtime = False
    remote.session_id = "spec"
    remote.is_cold = False
    remote.frontend_state = SimpleNamespace(pending_gate=None)
    handlers: list[object] = []
    remote.subscribe = lambda handler: handlers.append(handler) or (lambda: None)

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        async def connect(*_args, **_kwargs):
            return remote

        with (
            patch("local_operator.session.attached.AttachedSession.connect", side_effect=connect),
            patch(
                "local_operator.mobile.attach_client.find_runtime_record",
                return_value=(SimpleNamespace(pid=1), SimpleNamespace()),
            ),
        ):
            source = await app._lease_sidebar_source("spec", speculative=True)

        assert source.controller is not None
        assert source.controller.parked, "a speculative lease must not paint deltas"
        assert handlers, "a parked source must stay subscribed or its owner's stream buffers"


@pytest.mark.asyncio
async def test_a_sidebar_row_names_the_rung_when_the_ladder_had_to_escalate():
    """Design round 1, D1 on the sidebar: the tooltip is where the budget is.

    The row's own description cell carries the deliberate WORD (``⊘`` and
    ``Unseen interruption``), and the sentence lives in the tooltip — which WRAPS,
    measured: error rows already render 36×5 and 36×6. So a rung-3 kill and a
    rung-1 request were byte-identical here for no reason of space, and the
    operator could not tell "my /stop worked" from "my /stop needed a SIGKILL"
    anywhere they look. Only the escalated rung appends, and a plain request
    keeps the exact words it had before this change.

    Read from the RENDERED row as well as from ``status``, following the pair
    above: the glyph and the words are one surface, and the point of the fix is
    what a user sees, not what the property returns.
    """
    from textual.geometry import Region

    from local_operator.incidents import (
        DELIBERATE_CUT_OFF_CAUSE,
        render_cut_off_reason,
        render_stop_attribution,
    )

    def stop(rung: str, command: str) -> str:
        return render_cut_off_reason(
            DELIBERATE_CUT_OFF_CAUSE,
            detail=render_stop_attribution(rung=rung, command=command, killer_pid=40609),
        )

    now = time.time()
    cases = [
        ("sigkill", "/stop --all", "Unseen interruption — killed by /stop --all"),
        ("sigterm", "/stop", "Unseen interruption — stopped with a signal by /stop"),
        # Rung 1 is the plain request: the word already says it, so nothing is
        # appended and the row is byte-identical to before this change.
        ("socket", "/stop", "Unseen interruption"),
    ]
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+b")
        await pilot.pause()
        _quiesce_sidebar_refresh(app)
        sidebar = app._session_sidebar
        for rung, command, words in cases:
            entry = CatalogEntry(
                SessionRow("r" * 12, now, f"stopped {rung}", live_state="idle"),
                unseen=True,
                completion_kind="interrupted",
                completion_reason=stop(rung, command),
            )
            sidebar.set_entries([entry])
            if sidebar._timer is not None:
                sidebar._timer.pause()
            await pilot.pause()
            painted = [
                "".join(segment.text for segment in line)
                for line in sidebar.render_lines(
                    Region(0, 0, sidebar.size.width, sidebar.size.height)
                )
            ]
            row = next(line for line in painted if f"stopped {rung}" in line)
            assert "⊘" in row, (rung, row)
            assert "✗" not in row, (rung, row)
            assert entry.status == words, (rung, entry.status)


def test_a_quiet_owner_reads_as_not_answering_with_its_measured_age() -> None:
    """The sidebar's words for a stale beat: what was measured, and no more.

    A stale beat is real evidence that the owner is not answering, so the row
    must stay degraded — the reported fault was never that this state was
    visible. What the beat cannot support is a verdict on the PROCESS: it is
    written by the runtime's own event loop, so a long turn produces it on a
    session that is demonstrably working (105.8 s and 205.8 s measured against
    the 45 s timeout). "Not responding" asserted one anyway. This string is
    also the desktop catalogue's ``status.label``, so it travels to the app
    unchanged; the age is printed beside the state so the reader is given the
    measurement the sentence is made of rather than a bare adjective.
    """
    from local_operator.session.catalog import wedged_status
    from local_operator.tui.widgets.session_picker import WEDGED_MARKER, row_state_mark

    row = SessionRow(
        "q" * 12,
        time.time(),
        "quiet owner",
        live_state="wedged",
        heartbeat_age_s=243.0,
    )
    status = CatalogEntry(row).status
    assert status == f"{wedged_status()} (last heartbeat 4m ago)"
    assert "responding" not in status

    # No measurement (a cold render, a hand-built row): the state survives and
    # the number is absent rather than invented.
    bare = SessionRow("q" * 12, time.time(), "quiet owner", live_state="wedged")
    assert CatalogEntry(bare).status == wedged_status()

    # And the words still pair with the glyph the row draws: the whole point of
    # the wording change is that this state stays distinguishable from ordinary
    # progress, not that it is softened out of sight.
    assert row_state_mark(row, 0)[0] == WEDGED_MARKER


def test_decorate_rows_carries_the_age_the_registry_measured(tmp_path) -> None:
    """The tooltip's number comes from ``registry.classify``, not a second
    subtraction in the catalog.

    Two implementations of one quantity are free to disagree about a clock step
    or a future-dated stamp, and the surface that would be believed is the one
    in front of the user. The classifier is therefore the only place the age is
    computed, and this asserts the value reaches the row the sidebar paints.
    """
    import json

    from local_operator.session.catalog import decorate_rows
    from local_operator.session.runtime import registry
    from local_operator.session.runtime.types import SessionRecord

    record = SessionRecord(
        pid=os.getpid(),
        kind="daemon",
        session_id="quiet0000001",
        conversation_name="quiet owner",
        cwd="/tmp",
        model_label="m",
        control_port=0,
        control_key="k",
    )
    record.heartbeat_at = time.time() - 243
    directory = registry.ensure_run_dir(tmp_path)
    # Written directly: ``publish`` stamps a fresh heartbeat by design, and a
    # quiet owner is exactly one whose beat stopped arriving.
    (directory / f"{record.pid}.json").write_text(json.dumps(record.to_json()))

    rows = decorate_rows(tmp_path, [SessionRow("quiet0000001", time.time(), "quiet owner")])
    assert [row.live_state for row in rows] == ["wedged"]
    age = rows[0].heartbeat_age_s
    assert age is not None and 242 <= age <= 246, age


# -- pins, the subagent layer and the four-way sectioning ---------------------
#
# The seam these exercise (``CatalogEntry.subagent``/``agent``/``label``,
# ``sub_title``) is the session layer's; this file only ever reads it.


def _sub(sid: str, *, label: str = "", agent: str = "", **kwargs) -> CatalogEntry:
    """A hidden-population row, as ``load_catalog(include_subagents=True)`` yields it."""
    now = time.time()
    return CatalogEntry(
        SessionRow(sid, kwargs.pop("mtime", now), kwargs.pop("name", f"Session {sid}")),
        subagent=True,
        label=label,
        agent=agent,
        **kwargs,
    )


def _plain(sid: str, *, active: bool = False, name: str = "") -> CatalogEntry:
    now = time.time()
    return CatalogEntry(
        SessionRow(sid, now, name or f"Session {sid}", live_state="busy" if active else "")
    )


def _section_of_line(lines: list[str], needle: str) -> str:
    """The heading above the first line containing ``needle``.

    Reads the rendered frame rather than ``_display_rows`` so the assertion is
    about what the user sees, which is the thing the sectioning rule is about.
    """
    headings = {
        "Needs you",
        "★ Pinned",
        "Unread",
        "Running",
        "Today",
        "Yesterday",
        "This week",
        "Older",
        "⌥ Subagent Runs",
    }
    current = ""
    for line in lines:
        stripped = line.strip()
        if stripped in headings:
            current = stripped
        elif needle in line:
            return current
    raise AssertionError(f"{needle!r} not in any section:\n" + "\n".join(lines))


async def _sidebar_with(pilot, app, entries, *, pins=(), show_subagents=False, total=0):
    sidebar = app._session_sidebar
    sidebar.set_open(True)
    if app._sidebar_timer is not None:
        app._sidebar_timer.pause()
    app._sidebar_refresh_generation += 1
    sidebar.show_subagents = show_subagents
    sidebar.set_pins(pins)
    sidebar.set_subagent_total(total)
    sidebar.set_entries(entries)
    await pilot.pause()
    return sidebar


def _chip_span(sidebar: Any) -> tuple[int, int]:
    """The painted footer's chip, as ``(start, end)`` content columns.

    Read from the FRAME rather than through any helper the hit-test itself
    uses: the assertions below are about the cells a user can see and press,
    so they must not be able to agree with a bug in the code that computes
    them.
    """
    footer = sidebar.render().plain.splitlines()[-1]
    match = re.search(r"⌥(?:1k\+|\d+)$", footer)
    assert match is not None, f"no chip on the painted footer: {footer!r}"
    return match.start(), match.end()


async def _footer_gesture(
    pilot: Any,
    app: Any,
    sidebar: Any,
    kinds: tuple[type, ...],
    x: int,
    y: int,
    button: int = 1,
) -> None:
    """Deliver pilot-shaped mouse events at a REGION-RELATIVE ``(x, y)``.

    FOR THE FULL-HEIGHT (DOCKED) SIDEBAR THE PILOT CANNOT REACH THE FOOTER.
    ``pilot.hover``/``pilot.click`` refuse any target outside
    ``screen.size.region`` — a region that starts at the screen's ORIGIN — and
    the app's one-cell screen inset leaves the docked sidebar's footer (the
    widget's last content line) exactly one row below that region. The chip is
    therefore unreachable through the pilot there even though a real terminal
    clicks it fine; the overlay drawer is height-clamped above the input
    dock, so its footer sits INSIDE the region and the plain pilot does reach
    it. The seam is used uniformly anyway: these are the same events pilot
    builds and the same delivery it performs (``app.mouse_position`` +
    ``screen._forward_event``, pilot.py ``_post_mouse_events``); only the
    bounds pre-check is skipped — a pre-check the terminal never makes.
    """
    from textual import events
    from textual.geometry import Offset

    x_abs = sidebar.region.x + x
    y_abs = sidebar.region.y + y
    app.mouse_position = Offset(x_abs, y_abs)
    for kind in kinds:
        kwargs: dict[str, Any] = {"chain": 1} if kind is events.Click else {}
        event = kind(
            widget=sidebar,
            x=x_abs,
            y=y_abs,
            delta_x=0,
            delta_y=0,
            button=0 if kind is events.MouseMove else button,
            shift=False,
            meta=False,
            ctrl=False,
            screen_x=x_abs,
            screen_y=y_abs,
            **kwargs,
        )
        app.screen._forward_event(event)
        await pilot.pause()


async def _click_footer_cell(pilot: Any, app: Any, sidebar: Any, column: int) -> None:
    """A full press→release→click on a footer CONTENT column of the sidebar.

    The column is translated through the widget's LEFT padding — the same
    resolution the hit-test must do — so a placement whose gutter sits
    on the left (the right dock) clicks the cell it names.
    """
    from textual import events

    x = int(sidebar.styles.padding.left) + column
    y = sidebar.size.height - 1
    await _footer_gesture(
        pilot, app, sidebar, (events.MouseDown, events.MouseUp, events.Click), x, y
    )


@pytest.mark.asyncio
async def test_a_pinned_row_leaves_its_old_section():
    """A pin LIFTS a row out of the tier it ranked into; it never reorders the
    catalog. ``rank_entries`` is the partition the mobile relay shares."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain("keep", active=True), _plain("pinme", active=True), _plain("old")]
        sidebar = await _sidebar_with(pilot, app, entries, pins=("pinme",))
        lines = sidebar.render().plain.splitlines()
        assert _section_of_line(lines, "Session pinme") == "★ Pinned"
        assert _section_of_line(lines, "Session keep") == "Running"
        # The axis and keyboard order reflect the lift, the picker ranking doesn't.
        assert [entry.id for entry in sidebar.entries] == ["pinme", "keep", "old"]
        assert [entry.id for entry in rank_entries(entries)] == ["keep", "pinme", "old"]


@pytest.mark.asyncio
async def test_a_pinned_subagent_shows_with_the_layer_off():
    """Pinned outranks subagent, so an explicitly pinned agent run stays
    reachable even when the ⌥ layer is collapsed."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain("mine", active=True), _sub("run1", label="ship it", agent="coder")]
        sidebar = await _sidebar_with(
            pilot, app, entries, pins=("run1",), show_subagents=False, total=12
        )
        lines = sidebar.render().plain.splitlines()
        assert _section_of_line(lines, "ship it") == "★ Pinned"
        assert not any("⌥ Subagent Runs" in line for line in lines)


@pytest.mark.asyncio
async def test_a_subagent_row_never_lands_in_active():
    """THE SECTIONING REGRESSION GUARD.

    `CatalogEntry.active` is `pending or unseen or live_state`, and the
    attention store keys on conversation identity — so it answers True for
    subagent ids too (45% of them carry an unseen receipt). Sectioning on
    `active` alone therefore ranks agent runs above the user's own work. This
    is the exact shape that breaks: subagent AND unseen.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        noisy = _sub("run1", label="audit", agent="reviewer", unseen=True)
        assert noisy.active, "fixture must carry the shape the guard is about"
        entries = [_plain("mine", active=True), noisy]
        sidebar = await _sidebar_with(pilot, app, entries, show_subagents=True)
        lines = sidebar.render().plain.splitlines()
        assert _section_of_line(lines, "audit") == "⌥ Subagent Runs"
        assert _section_of_line(lines, "Session mine") == "Running"


@pytest.mark.asyncio
async def test_the_four_sections_are_contiguous():
    """Sections are blocks, not a scatter: the display sort is stable on the
    section key so the catalog's order survives INSIDE each one."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        entries = [
            _plain("a1", active=True),
            _sub("s1", label="one", agent="scout"),
            _plain("p1"),
            _plain("pin1", active=True),
            _plain("a2", active=True),
            _sub("s2", label="two", agent="qa"),
            _plain("p2"),
            _plain("pin2"),
        ]
        sidebar = await _sidebar_with(
            pilot, app, entries, pins=("pin1", "pin2"), show_subagents=True
        )
        rows = sidebar._display_rows()
        sections = [sidebar._section_of(entry) for _kind, entry in rows if entry is not None]
        assert sections == sorted(sections), f"sections interleaved: {sections}"
        # Pinned, running, today and subagents each form exactly one run.
        assert [key for key, _ in itertools.groupby(sections)] == [1, 3, 4, 8]
        # Stable within a section: pin1 ranked before pin2 and stays there.
        pinned = [
            entry.id for _k, entry in rows if entry is not None and entry.id.startswith("pin")
        ]
        assert pinned == ["pin1", "pin2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("height", [20, 30, 40])
async def test_page_size_accounts_for_four_headers(height):
    """Four headings cost more chrome than two, and `page_size` must shrink by
    exactly that or the frame overflows its own height."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, height)) as pilot:
        await pilot.pause()
        entries = (
            [_plain(f"p{i}") for i in range(6)]
            + [_plain(f"a{i}", active=True) for i in range(6)]
            + [_sub(f"s{i}", label=f"run {i}", agent="coder") for i in range(6)]
        )
        sidebar = await _sidebar_with(
            pilot, app, entries, pins=("p0", "p1"), show_subagents=True, total=99
        )
        lines = sidebar.render().plain.splitlines()
        assert len(lines) <= sidebar.size.height
        assert len(sidebar.visible_entries) <= sidebar.page_size
        assert all(cell_len(line) <= sidebar.size.width for line in lines)


@pytest.mark.asyncio
async def test_a_subagent_row_draws_its_label_and_role():
    """A sub row is identified by what it was delegated to do, not by the name
    the runtime generated for it, and carries ⌥ where a state glyph would be."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entry = _sub("run1", label="fix the poll", agent="coder", name="untitled-7")
        sidebar = await _sidebar_with(pilot, app, [entry], show_subagents=True)
        lines = sidebar.render().plain.splitlines()
        row = next(line for line in lines if "fix the poll" in line)
        assert "coder" in row
        assert "untitled-7" not in row
        # The prefix is the two-cell pin cell, then the caret and locality
        # cells; the mark keeps its own column — the same cell `_advance_spinner`
        # patches.
        assert row[_ROW_MARK_COLUMN] == "⌥"


@pytest.mark.asyncio
async def test_a_subagent_row_with_only_a_role_degrades():
    """No label: the role alone, with no stray separator left behind."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entry = _sub("run1", label="", agent="reviewer")
        sidebar = await _sidebar_with(pilot, app, [entry], show_subagents=True)
        row = next(line for line in sidebar.render().plain.splitlines() if "reviewer" in line)
        assert "·" not in row


@pytest.mark.asyncio
async def test_the_footer_chip_carries_the_hidden_count():
    """The count of what the layer is hiding rides the EXISTING footer line."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)], total=438)
        footer = sidebar.render().plain.splitlines()[-1]
        assert footer.endswith("· ⌥438")
        assert cell_len(footer) <= sidebar.size.width


@pytest.mark.asyncio
async def test_the_footer_chip_caps_at_1k():
    """An unbounded counter would grow the footer without limit; the cap is
    what makes its width deterministic.

    The cap is ``1k+`` above 999 rather than a three-digit overflow because the
    one cell it saves is binding at the 29-cell content width, where
    ``f9 focus · ctrl+b hide · ⌥1k+`` is exactly 29 and survives while the
    three-digit form makes 30 and costs ``ctrl+b hide`` whole (design round 4,
    §R4.4). Asserted at 120×30, which is 34 cells of list: unpaged the footer
    is ``f9 focus · ctrl+b hide · ⌥1k+``, 29 cells in 34, uncropped.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)], total=1520)
        footer = sidebar.render().plain.splitlines()[-1]
        assert "⌥1k+" in footer
        assert cell_len(footer) <= sidebar.size.width


@pytest.mark.asyncio
async def test_an_overflowing_chip_crops_rather_than_breaking_the_frame():
    """The chip never loses its tail: a fact drops WHOLE or not at all.

    Under the fitted ladder (design round 4, §R4.3) every chip-carrying
    candidate is itself fit-tested, so when the full form does not fit it is
    ``ctrl+b hide`` that yields entire — never a mid-word crop of the count.
    What this test still pins is the frame contract underneath that: the footer
    stays ONE line whatever it carries, because a wrapped footer would silently
    eat a session row.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain(f"a{i}", active=True) for i in range(20)]
        sidebar = await _sidebar_with(pilot, app, entries, total=0)
        baseline_rows = len(sidebar.render().plain.splitlines())
        sidebar.set_subagent_total(1520)
        await pilot.pause()
        lines = sidebar.render().plain.splitlines()
        assert len(lines) == baseline_rows, "the chip wrapped and cost a row"
        assert cell_len(lines[-1]) <= sidebar.size.width
        assert "⌥" in lines[-1], "the counter vanished entirely instead of cropping"


@pytest.mark.asyncio
async def test_no_chip_without_a_hidden_population():
    """Nothing hidden, nothing said: byte-identical to the footer before this
    change, which is what keeps the existing footer assertions honest."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)], total=0)
        footer = sidebar.render().plain.splitlines()[-1]
        assert "⌥" not in footer
        assert footer.strip() == "f9 focus · ctrl+b hide"


@pytest.mark.asyncio
async def test_the_footer_is_one_line():
    """The chip costs no session row. A second footer line would cost one at
    every terminal height, permanently."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain(f"a{i}", active=True) for i in range(20)]
        sidebar = await _sidebar_with(pilot, app, entries, total=0)
        without = sidebar.page_size
        without_lines = len(sidebar.render().plain.splitlines())
        sidebar.set_subagent_total(438)
        await pilot.pause()
        assert sidebar.page_size == without
        assert len(sidebar.render().plain.splitlines()) == without_lines


@pytest.mark.asyncio
async def test_the_paint_state_notices_a_pin():
    """Sectioning and chip inputs do NOT live in `entries`, so `_paint_state`
    has to carry them or a toggle paints nothing."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True), _plain("b")])
        before = sidebar._paint_state()
        sidebar.set_pins(("a",))
        after_pin = sidebar._paint_state()
        assert after_pin != before
        sidebar.show_subagents = True
        after_layer = sidebar._paint_state()
        assert after_layer != after_pin
        sidebar.set_subagent_total(7)
        assert sidebar._paint_state() != after_layer


@pytest.mark.asyncio
async def test_an_unchanged_poll_does_not_repaint():
    """The setters run on every 2 s poll. An unconditional refresh here would
    re-ink the list forever in every open terminal."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)], pins=("a",))
        state = sidebar._paint_state()
        with patch.object(sidebar, "refresh") as refresh:
            sidebar.set_pins(("a",))
            sidebar.set_subagent_total(0)
            assert not refresh.called, "an unchanged poll forced a repaint"
        assert sidebar._paint_state() == state


@pytest.mark.asyncio
async def test_ctrl_a_toggles_the_layer_only_when_focused():
    """`ctrl+a` is SIDEBAR-scoped on purpose: it is also the composer's
    line-start (`keymap.COMPOSER_KEYS`). In F9 mode the sidebar owns the focus
    chain; with the Editor focused the caret must win."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_sub("s1", label="one", agent="scout")])
        posted: list[object] = []

        def note_refresh(*_args, **_kwargs):
            posted.append("refresh")

        app._refresh_sidebar = note_refresh  # type: ignore[method-assign]
        await _focus_settled(pilot, sidebar)
        assert sidebar.show_subagents is False
        await pilot.press("ctrl+a")
        await pilot.pause()
        assert sidebar.show_subagents is True
        assert posted, "the toggle must ask the app to re-poll with the flag"

        editor = app.query_one(Editor)
        editor.focus()
        for _ in range(20):
            await pilot.pause()
            if editor.has_focus:
                break
        editor.text = "hello world"
        editor.cursor_location = (0, 5)
        was = sidebar.show_subagents
        await pilot.press("ctrl+a")
        await pilot.pause()
        assert sidebar.show_subagents is was, "ctrl+a reached the sidebar past the composer"
        assert editor.cursor_location == (0, 0), "ctrl+a must still be the caret's line-start"


@pytest.mark.asyncio
async def test_ctrl_o_jumps_to_the_first_subagent_row():
    """The layer can sit below the fold; the jump is how it is reachable
    without paging. A no-op when there is nothing to jump to."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain("a1", active=True), _plain("p1"), _sub("s1", label="one", agent="qa")]
        sidebar = await _sidebar_with(pilot, app, entries, show_subagents=True)
        await _focus_settled(pilot, sidebar)
        sidebar.cursor_id = "a1"
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert sidebar.cursor_id == "s1"

        # With no subagent row to reach, the chord is a genuine no-op — the
        # layer state is not a reason to refuse, but an empty layer is.
        plain_only = [entry for entry in entries if not entry.subagent]
        sidebar.set_entries(plain_only)
        sidebar.cursor_id = "a1"
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert sidebar.cursor_id == "a1", "there is no subagent row to jump to"


@pytest.mark.asyncio
async def test_one_ctrl_o_lands_the_jump_when_the_rows_arrive_later(monkeypatch):
    """D13: from a layer-OFF sidebar, ONE press must reveal AND land.

    The chord cannot land its own jump here. `load_catalog` filters the hidden
    population at the load site, so with the layer off those rows are not in
    `entries` when the action runs — they arrive with the re-poll the chord
    posts. Two things broke:

    1. the action looked for a subagent row once, before that poll, and
       nothing retried; and
    2. `set_entries` then actively UNDID the attempt — the chord leaves
       `cursor_id` empty, so the membership-safe re-adopt branch (QA D3)
       restored the pre-chord row.

    Both were invisible to a test that pressed the chord with the layer
    already on, which is why this one drives the layer-off path and delivers
    the rows the way the app does: a second `set_entries`.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sub = _sub("s1", label="one", agent="qa")
        # What the catalog yields with the layer OFF: the hidden row filtered
        # out at the load site. Handing it in anyway would let the chord land
        # its jump synchronously and test nothing.
        layer_off = [_plain("a1", active=True), _plain("p1")]
        sidebar = await _sidebar_with(pilot, app, layer_off, show_subagents=False)
        await _focus_settled(pilot, sidebar)
        # The chord's message makes the app re-poll the real (empty) tmp
        # catalog, which would replace the fixture rows mid-test. The re-poll
        # is covered elsewhere; this test is about what the ARMED jump does
        # with the delivery, which it performs by hand below.
        app._refresh_sidebar = lambda: None  # type: ignore[method-assign]
        sidebar.cursor_id = "a1"

        # Same standing constraint as
        # `test_a_landed_jump_still_leaves_the_cursor_on_a_real_row` below: the
        # arm happens INSIDE the press dispatch and the landing runs a beat
        # later — here past a `pause` as well, so the gap is strictly larger —
        # against a 1.0 s production window. That is a bet on load, not on this
        # test's subject (D13: reveal AND land, and the re-adopt must not undo
        # it). Pin the window generous for this cell ONLY; the deadline keeps
        # its deterministic coverage in
        # `test_an_armed_jump_does_not_fire_on_an_unrelated_later_poll`.
        monkeypatch.setattr(
            "local_operator.tui.widgets.session_sidebar.PENDING_SUBAGENT_JUMP_S",
            60.0,
        )
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert sidebar.show_subagents is True, "ctrl+o did not reveal the hidden layer"

        # The re-poll the chord asked for, now returning the population the
        # layer asked to see.
        sidebar.set_entries(layer_off + [sub])
        await pilot.pause()

        assert sidebar.cursor_id == "s1", (
            "one ctrl+o revealed the layer but never landed the jump: cursor is "
            f"{sidebar.cursor_id!r}, not the first subagent row 's1'. The rows arrive "
            "with the app's re-poll, after the action has already given up — and the "
            "re-adopt branch in set_entries then restores the pre-chord row over the "
            "empty cursor the chord left."
        )
        # And it landed on the FIRST press: a second is a no-op, not the thing
        # that does the work.
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert sidebar.cursor_id == "s1", "the second press moved the cursor"


@pytest.mark.asyncio
async def test_an_armed_jump_does_not_fire_on_an_unrelated_later_poll():
    """The intent is time-bounded, so a run starting later cannot yank the cursor.

    `ctrl+o` against a store with no subagent runs arms nothing that outlives
    the reveal by more than `PENDING_SUBAGENT_JUMP_S`. Without the bound, the
    poll that first carries a delegated run — minutes later, while the user is
    reading some other row — would move the cursor with no keystroke behind it.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        layer_off = [_plain("a1", active=True), _plain("p1")]
        sidebar = await _sidebar_with(pilot, app, layer_off, show_subagents=False)
        await _focus_settled(pilot, sidebar)
        app._refresh_sidebar = lambda: None  # type: ignore[method-assign]
        sidebar.cursor_id = "p1"

        # Imported here rather than at module scope so this file still COLLECTS
        # against a build without the fix: the discriminating test above must
        # be able to fail on its assertion, which is where the cause is named.
        from local_operator.tui.widgets.session_sidebar import PENDING_SUBAGENT_JUMP_S

        await pilot.press("ctrl+o")
        await pilot.pause()
        # The layer came back with nothing in it: the store had no runs.
        sidebar.set_entries(layer_off)
        await pilot.pause()
        assert sidebar.cursor_id == "p1", "an empty layer must leave the cursor alone"

        # Now the window closes, and only then does a run appear. Advanced by
        # moving the DEADLINE into the past rather than by sleeping, so the
        # test neither takes a second nor races the clock.
        sidebar._pending_jump_until -= PENDING_SUBAGENT_JUMP_S + 1.0
        sidebar.set_entries(layer_off + [_sub("s1", label="late", agent="scout")])
        await pilot.pause()
        assert sidebar.cursor_id == "p1", (
            "a stale jump intent fired on an unrelated later poll and moved the cursor to "
            f"{sidebar.cursor_id!r} with no keystroke behind it"
        )


@pytest.mark.asyncio
async def test_ctrl_o_is_a_no_op_once_the_cursor_is_already_in_the_layer():
    """Pressing it again where it already landed must change nothing.

    Both the cursor and the scroll offset: a no-op that re-reveals is still a
    no-op to the user, but one that re-arms the pending intent would leave a
    live deadline behind for the next poll to act on.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain("a1", active=True), _sub("s1", label="one", agent="qa")]
        sidebar = await _sidebar_with(pilot, app, entries, show_subagents=True)
        await _focus_settled(pilot, sidebar)
        sidebar.cursor_id = "s1"
        before = (sidebar.cursor_id, sidebar._offset, sidebar.show_subagents)

        await pilot.press("ctrl+o")
        await pilot.pause()

        assert (sidebar.cursor_id, sidebar._offset, sidebar.show_subagents) == before
        assert (
            not sidebar._pending_jump_until
        ), "a no-op press left a jump armed; the next catalog poll would act on it"


@pytest.mark.asyncio
async def test_a_layer_already_on_arms_nothing_when_there_is_no_row():
    """With the layer ON, absent rows mean an empty store, not a pending poll.

    Nothing is inbound to wait for, so arming here would hand the cursor to
    whichever future poll first carries a subagent row.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain("a1", active=True), _plain("p1")]
        sidebar = await _sidebar_with(pilot, app, entries, show_subagents=True)
        await _focus_settled(pilot, sidebar)
        sidebar.cursor_id = "a1"

        await pilot.press("ctrl+o")
        await pilot.pause()
        assert not sidebar._pending_jump_until, "armed a jump with no re-poll inbound"

        sidebar.set_entries(entries + [_sub("s1", label="later", agent="scout")])
        await pilot.pause()
        assert (
            sidebar.cursor_id == "a1"
        ), "a press against an already-open empty layer moved the cursor on a later poll"


@pytest.mark.asyncio
async def test_a_landed_jump_still_leaves_the_cursor_on_a_real_row(monkeypatch):
    """QA D3's guarantee must survive the jump landing before the re-adopt.

    `_land_pending_jump` runs FIRST so the re-adopt sees the landed cursor and
    correctly does nothing. That ordering must not create the defect the
    re-adopt exists to prevent: `cursor_id` naming a row not in `entries`,
    where `_cursor_index()` falls back to 0 and paints a caret on row 0 while
    ENTER is swallowed by `action_select`'s membership guard.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        layer_off = [_plain("a1", active=True), _plain("p1")]
        sidebar = await _sidebar_with(pilot, app, layer_off, show_subagents=False)
        await _focus_settled(pilot, sidebar)
        app._refresh_sidebar = lambda: None  # type: ignore[method-assign]
        # The attached session is NOT a catalog row — the shape that made the
        # old blind adoption produce a dangling id.
        sidebar.current_id = "sess-not-in-list"
        sidebar.cursor_id = "a1"

        # The chord ARMS the jump inside its own dispatch — `pilot.press`
        # returns only after Textual's idle/animator/screen waits, so the arm
        # happens mid-press and the beat that follows it (the press tail, then
        # the statements below) is a beat this cell cannot remove and does not
        # control. Against the production 1.0 s window that beat is a bet on
        # load and it loses one: measured at ~1.04–1.12 s under CI-shaped load
        # (QA round 1: 3 failures in 39 runs, the CI text `the jump did not
        # land`). This cell's subject is the LANDING (a real row, a consistent
        # caret), so its window is pinned generous for this cell ONLY. Both
        # reads resolve the module global at call time, so the one patch
        # reaches the arm (`action_jump_to_subagents`) and the expiry check
        # (`_land_pending_jump`) alike; production keeps its 1.0 s. The
        # deadline branch keeps deterministic coverage in
        # `test_an_armed_jump_does_not_fire_on_an_unrelated_later_poll`, which
        # moves the deadline into the past by hand, with no sleep.
        monkeypatch.setattr(
            "local_operator.tui.widgets.session_sidebar.PENDING_SUBAGENT_JUMP_S",
            60.0,
        )
        await pilot.press("ctrl+o")
        assert sidebar._pending_jump_until > 0.0, "the chord did not arm the jump"
        sidebar.set_entries(layer_off + [_sub("s1", label="one", agent="qa")])
        await pilot.pause()

        assert sidebar.cursor_id == "s1", "the jump did not land"
        ids = {entry.id for entry in sidebar.entries}
        assert sidebar.cursor_id in ids, f"cursor {sidebar.cursor_id!r} is not a row in the list"
        # The caret the user sees and `cursor_id` must be the same row — the
        # disagreement is what made the D3 defect silent.
        assert sidebar.entries[sidebar._cursor_index()].id == sidebar.cursor_id
        assert sidebar.cursor_id and any(
            entry.id == sidebar.cursor_id for entry in sidebar.entries
        ), "action_select's membership guard would swallow ENTER"


@pytest.mark.asyncio
@pytest.mark.parametrize("height", [20, 30, 40])
async def test_a_click_lands_on_the_row_it_looks_like(height):
    """THE SILENT-DESTRUCTIVE GUARD.

    `page_size`, `_header_lines`, `_display_rows` and `_entry_at` share one
    geometry. Move one without the others and `_entry_at` resolves a click to
    a different session than the one painted on that line — which switches the
    user's conversation with no error and no way to notice. Asserted across
    EVERY painted row with all four sections drawn, not one sampled row.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, height)) as pilot:
        await pilot.pause()
        # Enough rows that a pinned one falls outside the window at the short
        # heights, so the `+N more pinned` chrome row is in the frame under
        # test too — it must hit-test to None like any other chrome.
        entries = (
            [_plain(f"pin{i}", active=True) for i in range(2)]
            + [_plain(f"a{i}", active=True) for i in range(3)]
            + [_plain(f"p{i}") for i in range(12)]
            + [_sub(f"s{i}", label=f"run {i}", agent="coder") for i in range(3)]
        )
        sidebar = await _sidebar_with(
            pilot, app, entries, pins=("pin0", "pin1", "p11"), show_subagents=True, total=40
        )
        lines = sidebar.render().plain.splitlines()
        rows = sidebar._display_rows()
        title = 0 if sidebar._draws_section_headers(rows) else 1
        painted = 0
        for y, (_kind, entry) in enumerate(rows, title):
            hit = sidebar._entry_at(y)
            if entry is None:
                assert hit is None, f"y={y} is chrome but resolved to {hit and hit.id}"
                continue
            assert hit is not None and hit.id == entry.id, (
                f"y={y} paints {entry.id!r} but a click there resolves " f"{hit and hit.id!r}"
            )
            name = entry.sub_title if entry.subagent else entry.row.name
            assert name.split(" · ")[0] in lines[y], f"y={y} does not paint {entry.id!r}"
            painted += 1
        assert painted, "no entry rows were drawn"
        overflow = [y for y, (kind, _e) in enumerate(rows, title) if kind == "note:pinned-overflow"]
        for y in overflow:
            assert sidebar._entry_at(y) is None, f"+N more pinned at y={y} is a click target"


# -- amendment round 1: column ownership, honest chrome, cursor safety --------


@pytest.mark.asyncio
async def test_a_pinned_row_keeps_its_urgency_glyph():
    """D1: pinning must not hide "this needs you".

    `row_state_mark` ranks by URGENCY — needs-you outranks everything, because
    a person is blocked. The user pins the sessions they care about most, so a
    pin that ate the state glyph made exactly those sessions the only ones that
    could not say they were blocked, broken or finished.

    `★` is the DURABLE fact (it does not change while the user looks at it) and
    the state glyph is the volatile, time-critical one, so `★` is the one that
    moves: issue #1357 slice 2a gave it its own leading cell pair and left the
    urgency ladder's column (`_ROW_MARK_COLUMN`) entirely alone.
    """
    from local_operator.tui.widgets.session_picker import row_state_mark

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        now = time.time()
        entry = CatalogEntry(SessionRow("needsyou", now, "Needs you", pending="approval"))
        sidebar = await _sidebar_with(pilot, app, [entry], pins=("needsyou",))
        row = next(
            line
            for line in sidebar.render().plain.splitlines()
            if "Needs you" in line and line.strip() != "Needs you"
        )
        expected, _ink = row_state_mark(entry.row, sidebar._frame)
        assert expected == "!", "fixture must be a needs-you row"
        assert row[_ROW_MARK_COLUMN] == "!", f"the urgency glyph left its column: {row!r}"
        assert row[0] == "★", f"column 0 is not the pin slot: {row!r}"


@pytest.mark.asyncio
async def test_a_pinned_busy_row_still_spins():
    """D1's other half: the flicker fix must not cost the spinner.

    The first cut skipped pinned rows in `_advance_spinner` because `★` lived
    in the cell the tick patches. With the pin in its own cell (columns 0-1)
    that conflict is gone, so a pinned busy row animates like any other — and
    the pin mark is left alone by a tick that only ever touches the mark
    column.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        now = time.time()
        entry = CatalogEntry(SessionRow("busy", now, "Working", live_state="busy"))
        sidebar = await _sidebar_with(pilot, app, [entry], pins=("busy",))
        seen = set()
        for _ in range(2):
            sidebar._advance_spinner()
            await pilot.pause()
            row = next(line for line in sidebar.render().plain.splitlines() if "Working" in line)
            seen.add(row[_ROW_MARK_COLUMN])
            assert row[0] == "★", f"the tick disturbed the pin slot: {row!r}"
        assert len(seen) == 2, f"the mark column did not animate across two ticks: {seen}"


@pytest.mark.asyncio
async def test_the_pin_cell_is_blank_at_rest_and_outlines_under_the_pointer():
    """The unpinned affordance is pointer-revealed, not painted on every row.

    Issue #1357 slice 2a: an unpinned row has no durable fact to paint, so the
    resting frame stays blank and the outline appears on the same hover event
    that paints the row's `overlay` ground — the pointer that can act on the
    cell is the pointer that sees it, and a list nobody is pointing at carries
    no column of empty stars.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30), tooltips=True) as pilot:
        await pilot.pause()
        entries = [_plain("mine", name="Session mine"), _plain("other", name="Session other")]
        sidebar = await _sidebar_with(pilot, app, entries)
        resting = sidebar.render().plain
        assert all(
            line[:PIN_CELL_WIDTH] == "  " for line in resting.splitlines() if "Session " in line
        ), resting
        y = next(i for i, line in enumerate(resting.splitlines()) if "Session mine" in line)
        await pilot.hover("#session-sidebar", offset=(8, y))
        await pilot.pause()
        hovered = sidebar.render().plain.splitlines()
        mine = next(line for line in hovered if "Session mine" in line)
        other = next(line for line in hovered if "Session other" in line)
        assert mine[:PIN_CELL_WIDTH] == f"{PIN_HOVER} ", repr(mine)
        assert other[:PIN_CELL_WIDTH] == "  ", repr(other)


@pytest.mark.asyncio
async def test_a_pinned_row_shows_the_solid_mark_with_the_caret_beside_it():
    """`★` rides its own cell on every frame; the caret no longer displaces it.

    The shared cursor-prefix cell could show either `›` or `★` — never both —
    so the one row the user was deciding about could lose its pin. The
    dedicated cell makes both facts paintable at once, which this asserts with
    the cursor sitting on the pinned row (the state the old slot could not
    draw).
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain("mine", name="Session mine"), _plain("other", name="Session other")]
        sidebar = await _sidebar_with(pilot, app, entries, pins=("mine",))
        sidebar.focus()
        sidebar.cursor_id = "mine"
        await pilot.pause()
        assert sidebar.has_focus, "premise: the list holds the keyboard"
        row = next(line for line in sidebar.render().plain.splitlines() if "Session mine" in line)
        assert row[:PIN_CELL_WIDTH] == f"{PIN_MARK} ", repr(row)
        assert row[PIN_CELL_WIDTH] == "›", f"the caret left its cell: {row!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize("height", [30, 40])
async def test_the_pinned_header_never_overclaims(height):
    """D2: a `★ Pinned` heading over rows that are not all there is.

    Pinned rows are NOT hoisted into the window — that stays deferred — so at a
    short height a pinned row can rank below the page. The heading then claims
    to be the pinned set while showing part of it. One honest chrome row says
    how many are missing rather than silently under-reporting.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, height)) as pilot:
        await pilot.pause()
        entries = (
            [_plain(f"a{i}", active=True) for i in range(6)]
            + [_plain(f"p{i}") for i in range(12)]
            + [_sub(f"s{i}", label=f"run {i}", agent="coder") for i in range(3)]
        )
        sidebar = await _sidebar_with(
            pilot, app, entries, pins=("a3", "s2"), show_subagents=True, total=40
        )
        rows = sidebar._display_rows()
        rendered = {entry.id for _kind, entry in rows if entry is not None}
        missing = [pid for pid in sidebar._pins if pid not in rendered]
        lines = sidebar.render().plain.splitlines()
        note = [line for line in lines if "more pinned" in line]
        if missing:
            assert note, f"{len(missing)} pinned row(s) off-window and no note: {missing}"
            assert f"+{len(missing)} more pinned" in note[0], note[0]

            # POSITION, not just presence: the note belongs to the ★ Pinned
            # section, so it sits immediately after the last pinned ENTRY and
            # before anything that opens the next section. Matching on the
            # first non-pinned entry put it under `Active Sessions` — headers
            # carry `entry=None`, so the search walked straight past one — and
            # a note reading "+1 more pinned" under that heading says the
            # opposite of what it means.
            index = next(i for i, (kind, _e) in enumerate(rows) if kind == "note:pinned-overflow")
            before = rows[index - 1]
            assert (
                before[1] is not None and sidebar._section_of(before[1]) == 0
            ), f"the note follows {before[0]!r}, not the last pinned entry"
            assert not any(
                kind.startswith("header:") for kind, _e in rows[:index] if kind != "header:pinned"
            ), "the note sits after a later section's header"
        else:
            assert not note, f"nothing is missing but the note rendered: {note}"
        assert len(lines) <= sidebar.size.height
        assert all(cell_len(line) <= sidebar.size.width for line in lines)


# -- scrolling: the window's edges are the frame's edges ----------------------
#
# The operator report these pin (2026-09-29): remote sessions "disappear when
# scrolling down ... among previous sessions", and pinned rows "don't handle
# very cleanly" while scrolling. Both were the window and the frame sliding
# over two different orders, plus a page move that trusted the page size to be
# constant; these four cells hold the three fixes at the seam.


def _aged(sid: str, *, active: bool = False, age: float = 0.0) -> CatalogEntry:
    """A row with a real birth, so rank order and age order cannot tie."""
    born = time.time() - age
    return CatalogEntry(
        SessionRow(
            sid,
            born,
            f"Session {sid}",
            live_state="busy" if active else "",
            created_at=born,
        )
    )


def _remote_entry(sid: str, *, age: float = 0.0, device: str = "pixel-8") -> CatalogEntry:
    """A peer's session as the catalogue lists it: remote and reachable."""
    born = time.time() - age
    return CatalogEntry(
        SessionRow(
            sid,
            born,
            f"Session {sid}",
            created_at=born,
            locality="remote",
            owner_device=f"d_{device}",
            owner_device_name=device,
            reachable=True,
        )
    )


def _scroll_catalog() -> list[CatalogEntry]:
    """The operator-shaped list the report was against: remote rows interleaved
    among `previous` by birth, cold rows below them, and one subagent row —
    a list deep enough that the window has to slide while remote rows sit where
    the report had them."""
    rows: list[CatalogEntry] = [_aged(f"act{i}", active=True, age=60.0 * (i + 1)) for i in range(4)]
    age = 1000.0
    for i in range(18):
        if i % 3 == 2:
            rows.append(_remote_entry(f"peer{i}", age=age))
        else:
            rows.append(_aged(f"old{i}", age=age))
        age += 45.0
    rows += [_aged(f"cold{i}", age=3000.0 + i * 60) for i in range(6)]
    rows += [_sub("run1", label="section the sidebar", agent="coder")]
    return rows


def _wheel(widget: Any, *, down: bool = True) -> Any:
    """One notch of wheel, as the driver delivers it (the peer file's shape)."""
    from textual import events

    kind = events.MouseScrollDown if down else events.MouseScrollUp
    return kind(
        widget=widget,
        x=1,
        y=1,
        delta_x=0,
        delta_y=1 if down else -1,
        button=0,
        shift=False,
        meta=False,
        ctrl=False,
    )


@pytest.mark.asyncio
async def test_a_page_walk_shows_every_row():
    """Paging down must SHOW every row — the operator report's skip, pinned.

    A pagedown sweep from the top used to paint its frames but skip rows:
    `action_page` moved the cursor by one page and `_reveal` then walked the
    offset past rows the move never showed whenever the page size shrank across
    the move — and it shrinks exactly when a window takes in another peer
    section's chrome. Measured pre-fix: a sweep never painted four remote rows
    (a fixture of this shape) and, with a deep pinned row, never painted the
    pinned row. The frame jumped over them, which is what "remote sessions
    disappear when scrolling down" was.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 20)) as pilot:
        await pilot.pause()
        entries = _scroll_catalog()
        sidebar = await _sidebar_with(pilot, app, entries, pins=("act1", "old16"))
        await _focus_settled(pilot, sidebar)
        covered: set[str] = set()
        windows: list[tuple[int, int]] = []
        for _ in range(len(entries) + 2):
            covered.update(entry.id for entry in sidebar.visible_entries)
            windows.append((sidebar._offset, sidebar._offset + len(sidebar.visible_entries) - 1))
            before = (sidebar._offset, sidebar.cursor_id)
            await pilot.press("pagedown")
            await pilot.pause()
            if (sidebar._offset, sidebar.cursor_id) == before:
                break
        all_ids = {entry.id for entry in entries}
        assert covered == all_ids, f"rows never painted: {sorted(all_ids - covered)}"
        # No gap between consecutive windows: a page starts on the row after
        # the previous page's end, or earlier (overlap is allowed).
        for (lo, hi), (lo_next, _hi_next) in zip(windows, windows[1:]):
            assert lo_next <= hi + 1, f"a page gap: {lo}..{hi} then {lo_next}.."
        assert "old16" in covered, "premise: the deep pinned row must be on some page"


@pytest.mark.asyncio
async def test_a_page_move_advances_the_viewport_the_wheel_left():
    """A page key moves the PAGE; it must not snap back to the parked cursor.

    The wheel moves the viewport and deliberately leaves the cursor behind
    (`_reveal`'s contract: keys that ACT on the cursor show it first). Paging
    by moving the CURSOR made the first page key teleport the viewport back to
    that parked cursor — one press dropped every remote row the user was
    looking at. A page key starts from the viewport instead.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 20)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, _scroll_catalog())
        for _ in range(4):
            sidebar.post_message(_wheel(sidebar))
            await pilot.pause()
        scrolled = sidebar._offset
        assert scrolled > 0, "premise: the wheel must have moved the viewport"
        await _focus_settled(pilot, sidebar)
        page = sidebar.page_size
        await pilot.press("pagedown")
        await pilot.pause()
        assert (
            scrolled < sidebar._offset <= scrolled + page
        ), f"pagedown did not advance the viewport: {scrolled} -> {sidebar._offset}"
        assert sidebar.cursor_id in {entry.id for entry in sidebar.visible_entries}
        page = sidebar.page_size
        here = sidebar._offset
        await pilot.press("pageup")
        await pilot.pause()
        assert (
            here - page <= sidebar._offset < here
        ), f"pageup jumped: {here} -> {sidebar._offset} (page {page})"
        assert sidebar.cursor_id in {entry.id for entry in sidebar.visible_entries}


def _landing_catalog() -> list[CatalogEntry]:
    """The UX round-1 (U1) fixture shape: 58 rows whose sweep ends on a REMAINDER.

    4 active, 40 remote rows interleaved among `previous` by birth across two
    devices (`peer26` among them, pinned), a 12-row cold tail, 2 subagent runs.
    The pagedown sweep's last window used to be the 2-row stub (56..57) at
    100x30 — a full-height list painting two rows and ~22 blanks beneath, at
    the exact moment the user pages to the end.
    """
    rows: list[CatalogEntry] = [_aged(f"act{i}", active=True, age=60.0 * (i + 1)) for i in range(4)]
    age = 1000.0
    for i in range(40):
        if i == 26:
            rows.append(_remote_entry("peer26", age=age, device="macbook"))
        elif i % 5 == 2:
            rows.append(_remote_entry(f"peer{i}", age=age))
        elif i % 10 == 6:
            rows.append(_remote_entry(f"peer{i}", age=age, device="macbook"))
        else:
            rows.append(_aged(f"old{i:02d}", age=age))
        age += 45.0
    rows += [_aged(f"cold{i:02d}", age=3000.0 + i * 60) for i in range(12)]
    rows += [
        _sub("run1", label="section the sidebar", agent="coder"),
        _sub("run2", label="audit the poll cost", agent="reviewer"),
    ]
    return rows


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(100, 30), (100, 20)])
async def test_a_page_walk_to_the_end_settles_on_the_bottom_window(size):
    """UX round 1 (U1): the sweep's last landing is the BOTTOM window, not a stub.

    A landing that reaches the tail settled on the remainder below it — 2 of
    58 rows at 100x30, painted into a full-height list with everything below
    blank. It settles bottom-aligned now, on the window the wheel clamp comes
    to rest on, and a further press is a no-op. The equality with the wheel is
    the discriminator: the old stub was also "bottom-aligned" against its own
    two-row page, so only another path's landing tells the windows apart.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        entries = _landing_catalog()
        sidebar = await _sidebar_with(
            pilot, app, entries, pins=("act1", "peer26"), show_subagents=True, total=2
        )
        await _focus_settled(pilot, sidebar)
        all_ids = {entry.id for entry in entries}
        covered: set[str] = set()
        windows: list[tuple[int, int]] = []
        for _ in range(len(entries) + 2):
            covered.update(entry.id for entry in sidebar.visible_entries)
            windows.append((sidebar._offset, sidebar._offset + len(sidebar.visible_entries) - 1))
            before = (sidebar._offset, sidebar.cursor_id)
            await pilot.press("pagedown")
            await pilot.pause()
            if (sidebar._offset, sidebar.cursor_id) == before:
                break
        settled = sidebar._offset
        assert covered == all_ids, f"rows never painted: {sorted(all_ids - covered)}"
        for (lo, hi), (lo_next, _hi_next) in zip(windows, windows[1:]):
            assert lo_next <= hi + 1, f"a page gap: {lo}..{hi} then {lo_next}.."
        assert settled + sidebar.page_size == len(entries), (
            f"the sweep settled at {settled} with page {sidebar.page_size}, not"
            f" bottom-aligned on {len(entries)} rows"
        )
        # ... and it is the window the wheel clamp settles on — the reference
        # the UX round named. `End` is its own mechanism (the smallest offset
        # at or after its guess that shows the last row, which can be a
        # narrower window than the earliest carrying one): it must land
        # carrying the tail too, but not necessarily on the same row.
        sidebar._offset = 0
        sidebar.refresh()
        await pilot.pause()
        await pilot.press("end")
        await pilot.pause()
        assert sidebar._offset + sidebar.page_size >= len(
            entries
        ), f"End left the tail off the page: {sidebar._offset} + {sidebar.page_size}"
        sidebar._offset = 0
        sidebar.refresh()
        await pilot.pause()
        for _ in range(len(entries) + 4):
            sidebar.post_message(_wheel(sidebar))
            await pilot.pause()
        assert (
            sidebar._offset == settled
        ), f"the wheel clamp lands at {sidebar._offset}; the page sweep at {settled}"
        assert sidebar.cursor_id in {entry.id for entry in sidebar.visible_entries}


@pytest.mark.asyncio
async def test_the_pageup_walk_from_the_bottom_window_stays_gapless():
    """The mirror of U1 (UX round 1): stepping up off the bottom window.

    The up-walk holds the same doctrine as down — overlap allowed, a gap never:
    every window reaches at least the row above the previous window's start,
    every row is painted somewhere on the way, and the walk tops out on row 0
    with the cursor riding the page after every press.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = _landing_catalog()
        sidebar = await _sidebar_with(
            pilot, app, entries, pins=("act1", "peer26"), show_subagents=True, total=2
        )
        await _focus_settled(pilot, sidebar)
        # Land the bottom the way the sweep does.
        for _ in range(len(entries) + 2):
            before = (sidebar._offset, sidebar.cursor_id)
            await pilot.press("pagedown")
            await pilot.pause()
            if (sidebar._offset, sidebar.cursor_id) == before:
                break
        all_ids = {entry.id for entry in entries}
        covered: set[str] = set()
        windows: list[tuple[int, int]] = []
        for _ in range(len(entries) + 2):
            covered.update(entry.id for entry in sidebar.visible_entries)
            windows.append((sidebar._offset, sidebar._offset + len(sidebar.visible_entries) - 1))
            before = (sidebar._offset, sidebar.cursor_id)
            await pilot.press("pageup")
            await pilot.pause()
            if (sidebar._offset, sidebar.cursor_id) == before:
                break
            assert sidebar.cursor_id in {
                entry.id for entry in sidebar.visible_entries
            }, f"the cursor left the page on the way up at {sidebar._offset}"
        assert sidebar._offset == 0, f"the walk topped out at {sidebar._offset}, not row 0"
        assert covered == all_ids, f"rows never painted on the way up: {sorted(all_ids - covered)}"
        for (lo, hi), (lo_next, hi_next) in zip(windows, windows[1:]):
            assert lo_next <= hi + 1, f"a page gap on the way up: {lo}..{hi} then {lo_next}.."
            assert (
                hi_next >= lo - 1
            ), f"a window that stepped over the row above it: {lo}..{hi} then {lo_next}..{hi_next}"


@pytest.mark.asyncio
@pytest.mark.parametrize("height", [30, 20])
async def test_no_scrolled_frame_overruns_the_lists_height(height):
    """The `+N more pinned` note's charge must follow its paint, at every offset.

    A window past the pinned block paints the note but used to be charged for
    it only when it also carried a pinned row: `page_size` reserved one line
    too few, the frame painted height + 1 lines, and the compositor cropped the
    bottom line — the footer. Asserted over EVERY offset, because the defect
    lived in exactly the frames a single capture misses.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, height)) as pilot:
        await pilot.pause()
        entries = _scroll_catalog()
        sidebar = await _sidebar_with(pilot, app, entries, pins=("act1", "old16"))
        for offset in range(len(entries)):
            sidebar._offset = offset
            sidebar.refresh()
            lines = sidebar.render().plain.splitlines()
            assert len(lines) <= sidebar.size.height, (
                f"offset {offset}: {len(lines)} lines for a " f"{sidebar.size.height}-row list"
            )
        # Charge/paint parity on the exact state the overrun came from: pinned
        # rows exist, none of them is on this page, and the note IS painted.
        sidebar._offset = 2
        sidebar.refresh()
        window = sidebar.visible_entries
        rows = sidebar._display_rows()
        shown = {entry for _kind, entry in rows if entry is not None}
        missing = [pid for pid in sidebar._pins if pid not in shown]
        note = [kind for kind, _e in rows if kind == "note:pinned-overflow"]
        assert bool(missing) == bool(note), (missing, note)
        chrome_painted = sum(1 for kind, _e in rows if kind != "entry")
        assert chrome_painted == sidebar._chrome_for(window), (
            f"the frame spends {chrome_painted} chrome rows on a window charged "
            f"{sidebar._chrome_for(window)}"
        )


@pytest.mark.asyncio
async def test_remote_rows_scroll_out_of_the_top_not_the_middle():
    """Remote rows must scroll in place — the operator report's second half.

    "they disappear when scrolling down ... make sure that remote sessions are
    properly handled in the scrolling among previous sessions". The window used
    to slide over the RANK order while the frame painted the PRESENTED order,
    so a remote row left the frame from the MIDDLE of its section while the
    rows below it stayed (measured pre-fix: five mid-frame disappearances in a
    ten-notch wheel walk; none under the presented axis). A row may now leave
    only from an edge of the frame.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 20)) as pilot:
        await pilot.pause()
        entries = _scroll_catalog()
        sidebar = await _sidebar_with(pilot, app, entries)
        ranks = [sidebar._section_of(entry) for entry in sidebar.entries]
        assert ranks == sorted(ranks), f"the scroll axis is not grouped: {ranks}"
        # The REMOTE rows are ORDINARY rows now (the peer axis retired): this
        # fixture's remote rows are cold, so they rank with `previous` and
        # interleave by birth like every other cold row — which is the list the
        # operator described when he filed the report ("... among previous
        # sessions"), and now the list the frame paints.
        peer_ranks = {
            sidebar._section_of(entry) for entry in sidebar.entries if entry.row.is_remote
        }
        assert peer_ranks and peer_ranks <= {
            4,
            5,
        }, f"remote rows left the local date axis: {peer_ranks}"
        assert sidebar._section_of(sidebar.entries[-1]) == 8, "the axis does not end at subagents"

        previous_display = [
            entry.id for _kind, entry in sidebar._display_rows() if entry is not None
        ]
        for _ in range(len(entries) + 2):
            sidebar.post_message(_wheel(sidebar))
            await pilot.pause()
            display = [entry.id for _kind, entry in sidebar._display_rows() if entry is not None]
            if display == previous_display:
                break
            gone = [(i, eid) for i, eid in enumerate(previous_display) if eid not in display]
            kept = [i for i, eid in enumerate(previous_display) if eid in display]
            if not kept:
                break
            for position, eid in gone:
                above = [i for i in kept if i < position]
                below = [i for i in kept if i > position]
                assert not (above and below), (
                    f"{eid!r} left the frame from the middle (row {position}): "
                    f"{len(above)} rows above it and {len(below)} below stayed"
                )
            previous_display = display


@pytest.mark.asyncio
async def test_a_cursor_never_dangles_after_a_layer_drop():
    """QA D3: `set_entries` adopted `current_id` without checking membership.

    Pre-existing, but `ctrl+a` turns it from "a row aged out of the page" into
    a routine keystroke that drops up to 40 rows at once. A dangling cursor
    renders on row 0 while `cursor_id` says otherwise, and ENTER is swallowed
    by `action_select`'s membership guard — the keystroke does nothing at all.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sub = _sub("s1", label="one", agent="scout")
        withlayer = [_plain("a1", active=True), sub]
        sidebar = await _sidebar_with(pilot, app, withlayer, show_subagents=True)
        # The attached session is NOT itself a catalog row — the shape that
        # makes the old fallback produce a dangling id.
        sidebar.current_id = "sess-not-in-list"
        sidebar.cursor_id = "s1"

        sidebar.set_entries([entry for entry in withlayer if not entry.subagent])
        await pilot.pause()
        assert sidebar.cursor_id in {
            entry.id for entry in sidebar.entries
        }, f"cursor {sidebar.cursor_id!r} is not a row in the list"

        # ENTER's own precondition, asserted directly: `action_select` refuses
        # unless `cursor_id` names a row it can find, so a cursor that passes
        # this is a cursor ENTER will act on. Checked rather than driving the
        # real handler, which attaches a session and is not what this test is
        # about.
        assert sidebar.cursor_id and any(
            entry.id == sidebar.cursor_id for entry in sidebar.entries
        ), "action_select's membership guard would swallow ENTER"


@pytest.mark.asyncio
async def test_a_truncated_sub_row_never_ends_on_a_separator():
    """D4: `label ·…` reads as a rendering fault, not as an ellipsis."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entry = _sub("s1", label="section the sidebar", agent="coder")
        sidebar = await _sidebar_with(pilot, app, [entry], show_subagents=True)
        row = next(line for line in sidebar.render().plain.splitlines() if "section the" in line)
        assert "·…" not in row and "· …" not in row, f"dangling separator: {row!r}"
        assert "…" in row, "the title is genuinely cut, so it must still say so"


@pytest.mark.asyncio
async def test_the_section_chrome_cost_is_the_accepted_one():
    """The chrome budget is `len(tiers) * 2 + (len(tiers) - 1)`, ACCEPTED.

    Round 1's design finding proposed collapsing "doubled" separators to buy
    back three lines. There are no doubled separators: the blank belongs
    BENEATH each heading, so a section ends on its last entry row and dropping
    the leading blank puts the next heading flush against it — the collision
    `_display_rows` documents and two tests defend by name. The finding was
    withdrawn and the cost accepted as MINOR, documented in
    `docs/SESSION_SIDEBAR.md` rather than engineered away
    (`~/workspace/DESIGN-sidebar-r1-D3-ruling.md`).

    Pinned here so the number is a decision on the record rather than
    something the next round re-derives and re-litigates.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        three = [_plain("pin1", active=True), _plain("a1", active=True), _plain("p1")]
        sidebar = await _sidebar_with(pilot, app, three, pins=("pin1",))
        assert sidebar._header_lines() == 8, "three sections must cost 8 chrome lines"

        four = three + [_sub("s1", label="one", agent="coder")]
        sidebar.set_entries(four)
        sidebar.show_subagents = True
        await pilot.pause()
        assert sidebar._header_lines() == 11, "four sections must cost 11 chrome lines"


@pytest.mark.asyncio
async def test_the_footer_ladder_keeps_an_exact_fit_at_the_29_cell_floor():
    """Capping the overflow at `1k+` buys `ctrl+b hide` back at 29 cells.

    This is the D9/D13 proof and the reason the cap is not revertable. At 29
    cells of content `f9 focus · ctrl+b hide · ⌥1k+` is EXACTLY 29 and every
    fact survives; spelled with a three-digit overflow the same candidate is 30,
    fails the fit test and the ladder drops `ctrl+b hide` whole. The second
    assertion is the discriminating half: it goes red on a revert rather than
    merely shortening a string (design round 4, §R4.3/§R4.4).
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)], total=1520)
        assert not sidebar.has_focus, "premise: the list does not hold the keyboard"
        assert len(sidebar.entries) <= sidebar.page_size, "premise: the list must not page"
        footer = sidebar.render().plain.splitlines()[-1]
        assert footer.strip() == "f9 focus · ctrl+b hide · ⌥1k+", footer
        assert cell_len(footer.strip()) == 29, cell_len(footer.strip())
        assert "ctrl+b hide" in footer, f"the cap cost a hint: {footer!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "total", "expected"),
    [
        # Below the rung's floor the chip outranks the pin, and #1944 moved
        # that floor from 27 to 30 cells (`esc return · ctrl+k pin · ⌥1k+`).
        # At 24 and 28 list cells the 30-cell rung does not fit...
        ((30, 30), 1520, "esc return · ⌥1k+"),
        ((34, 30), 1520, "esc return · ⌥1k+"),
        # ...but the floor tracks the CHIP's width: with a two-cell `⌥4` the
        # rung fits exactly at 28 (a 34-column terminal) —
        # `esc return · ctrl+k pin · ⌥4` is 28 — which is the same
        # candidate/floor arithmetic the old `f10` rung used, shifted by the
        # chord's +3.
        ((34, 30), 4, "esc return · ctrl+k pin · ⌥4"),
        # With the four-cell `1k+` chip the rung's first width is 30 list
        # cells — `esc return · ctrl+k pin · ⌥1k+` is exactly 30 — which the
        # sidebar's comfort reserve first allows at a 116-column terminal (it
        # holds 29 cells from ~35 up to 115 columns, then gains one cell per
        # column past the reserve). At 100–115 columns with a `1k+` chip the
        # pin therefore yields to the chip's own rung; the `?`/`/keys` legend
        # (issue #1944) is where that width still finds the pin taught.
        ((116, 30), 1520, "esc return · ctrl+k pin · ⌥1k+"),
    ],
)
async def test_the_focused_pin_rung_has_a_floor_and_the_chip_outranks_it_below(
    size, total, expected
) -> None:
    """The pin rung yields to the chip under its floor (review MINOR 2, +3'd).

    Review round 1 measured what the comment denied: at 30 columns of
    terminal (24 of list width) the focused ladder is `esc return · ⌥1k+` —
    no pin — and the pin rung first renders at its own cell count (review
    round 2 corrected this docstring's "28 / 34"; #1944 re-measured every
    case for the `ctrl+k` rerank, moving the `1k+` floor from 27 to 30 and
    recording the chip-dependent floors above). The chip outranks the pin
    below the floor because the chip counts a population nothing else on the
    frame can see.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)], total=total)
        await _focus_settled(pilot, sidebar)
        assert sidebar.has_focus, "premise: the list holds the keyboard"
        footer = sidebar.render().plain.splitlines()[-1].strip()
        assert footer == expected, f"{size}: {footer!r}"


@pytest.mark.asyncio
async def test_the_focus_class_tints_the_panel_and_steps_the_cursor_row_up() -> None:
    """The `:focus` cue, asserted where the user reads it — on the frame.

    Review round 1's MAJOR: the PR body claimed "focus-class toggling
    (unfocused -> focused -> unfocused, incl. the cursor-row step-up)" and no
    test in the tree read either half. Two facts, three reads, one toggle:
    the widget's resolved background comes from `SessionSidebar:focus` in the
    stylesheet, and the cursor row's own strip proves the step-up is painted,
    not merely declared. Off focus the cursor paints no tint at all (it has
    always been focused-only, and the cursor persists invisibly) — the row
    tint was the ONLY cue before this slice, so the pair this asserts is:
    focused panel+tint-select-hi against unfocused panel bg with an
    untinted row.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain("mine", name="Session mine"), _plain("other", name="Session other")]
        sidebar = await _sidebar_with(pilot, app, entries)
        sidebar.cursor_id = "mine"
        await pilot.pause()

        def panel() -> str:
            background = sidebar.styles.background
            assert background is not None, "the widget resolved no background"
            return background.hex.lower()

        assert not sidebar.has_focus, "premise: the list does not hold the keyboard"
        assert panel() == theme_mod.semantic_color("bg"), f"unfocused panel {panel()}"
        assert _row_ground(sidebar, "Session mine") == theme_mod.semantic_color(
            "bg"
        ), "the cursor row paints a tint while the list is unfocused"

        await _focus_settled(pilot, sidebar)
        assert panel() == theme_mod.semantic_color("tint-select"), f"focused panel {panel()}"
        assert _row_ground(sidebar, "Session mine") == theme_mod.semantic_color(
            "tint-select-hi"
        ), "the cursor row did not step up under the focused panel"

        app.query_one(Editor).focus()
        for _ in range(20):
            await pilot.pause()
            if not sidebar.has_focus:
                break
        assert not sidebar.has_focus, "premise: focus left the list"
        assert panel() == theme_mod.semantic_color("bg"), f"panel did not revert: {panel()}"
        assert _row_ground(sidebar, "Session mine") == theme_mod.semantic_color(
            "bg"
        ), "the cursor row did not fall back with the panel"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "expected"),
    [
        # At content 29 the `1k+`-chip pin rung (30 cells) joins the position
        # as a fact that cannot fit, so the remainder is the chip's own rung...
        ((100, 30), "esc return · ⌥1k+"),
        # ...while one cell of width more shows the pin rung with the position
        # still yielded: the position yields BEFORE the pin wherever both are
        # candidates (#1944's +3 moved the pin's own floor to 30 cells; the
        # `1k+` chip first fits it at a 116-column terminal).
        ((116, 30), "esc return · ctrl+k pin · ⌥1k+"),
    ],
)
async def test_a_deep_page_yields_the_position_and_never_the_lead_or_chip(size, expected) -> None:
    """The position yields here; the pin yields too when its rung is over.

    On the last page of 152 entries the position is 11 cells, so every
    position-carrying candidate is over 29 and the ladder must fall past the
    position — recoverable by scrolling, while pinning is taught nowhere else
    on THIS frame. What it must NOT do is crop: a fact drops whole or not at
    all (design round 4, §R4.3; the pin rung was added by issue #1357 slice
    2a, moved to `ctrl+k` by #1944, and the floors below it are asserted by
    the width-parametrised test above — review round 1, MINOR 2).
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        entries = [_plain(f"a{i}", active=True) for i in range(152)]
        sidebar = await _sidebar_with(pilot, app, entries, total=1520)
        sidebar.focus()
        await pilot.pause()
        assert sidebar.has_focus, "premise: the list holds the keyboard"
        assert len(sidebar.entries) > sidebar.page_size, "premise: the list must page"
        sidebar._offset = len(entries) - sidebar.page_size
        await pilot.pause()
        last = min(len(sidebar.entries), sidebar._offset + sidebar.page_size)
        position = f"{sidebar._offset + 1}–{last}/{len(sidebar.entries)}"
        context = f"page_size={sidebar.page_size} position={position!r}"
        footer = sidebar.render().plain.splitlines()[-1]
        assert footer.strip() == expected, f"{footer!r} ({context})"
        assert "…" not in footer, f"a fact was cropped instead of yielding: {footer!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "total", "expected"),
    [
        # No chip: the rung is 23 cells and shows at the 29-cell floor.
        ((100, 30), 0, "esc return · ctrl+k pin"),
        # The `1k+` chip costs four cells, so at 29 content cells the 30-cell
        # rung is exactly one over and the chip's own rung remains (see the
        # floor test above; #1944 moved the pin's first width from 27 to 30).
        ((100, 30), 1520, "esc return · ⌥1k+"),
        # At 150 columns the layer rung rides the same string intact —
        # `ctrl+a ⌥` is a candidate that drops WHOLE below this width, never an
        # append whose tail gets cropped (design round 4, §R4.3).
        ((150, 40), 1520, "esc return · ctrl+k pin · ctrl+a ⌥ · ⌥1k+"),
    ],
)
async def test_the_focused_ladder_teaches_pin_at_the_floor_and_the_layer_when_it_fits(
    size, total, expected
):
    """Issue #1357 slice 2a's two rungs, at the widths that decide them.

    At the 29-cell floor the pin rung fits where the position does not, and it
    is the keyboard's one in-product teacher for pinning — #1944 moved its
    chord to `ctrl+k` and its cell count to 23 (no chip) / 28 (`⌥4`) / 30
    (`⌥1k+`), which is why the `1k+` row above documents the one band (100–115
    columns) where the rung is out of reach and the `?`/`/keys` legend is the
    teacher instead. At 150 columns the layer toggle rides the same string
    intact. The floors below the pin are asserted by the width-parametrised
    test above (review round 1, MINOR 2; re-measured for #1944).
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)], total=total)
        assert len(sidebar.entries) <= sidebar.page_size, "premise: the list must not page"
        sidebar.focus()
        await pilot.pause()
        assert sidebar.has_focus, "premise: the list holds the keyboard"
        footer = sidebar.render().plain.splitlines()[-1]
        assert footer.strip() == expected, f"{footer!r} (width={sidebar.size.width})"
        assert "…" not in footer, f"a fact was cropped instead of yielding: {footer!r}"


@pytest.mark.asyncio
async def test_the_focused_footer_teaches_the_pin_with_no_subagent_runs():
    """No hidden population, no layer hint: `ctrl+a ⌥` is gated on the chip.

    The chord that flips the ⌥ layer is taught only when there is a layer to
    flip — the same "nothing hidden, nothing said" rule the chip itself keeps
    — so a store with no subagent runs keeps the focused footer to the two
    facts that always apply: the way out and the pin.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)], total=0)
        sidebar.focus()
        await pilot.pause()
        assert sidebar.has_focus, "premise: the list holds the keyboard"
        footer = sidebar.render().plain.splitlines()[-1]
        assert footer.strip() == "esc return · ctrl+k pin", footer


@pytest.mark.asyncio
async def test_at_the_24_cell_floor_the_position_yields_and_the_chip_survives():
    """The 24-cell trade, and the red->green proof for the ladder.

    The blind append this replaces painted `1–10/21 · f9 focus · ⌥4…` here —
    the chip cropped MID-WORD, which is main's own D4/U1 defect class
    reintroduced by our chip. Under the ladder the position yields instead and
    the chip lands intact. The expectation holds whether or not the list pages
    at this height: paged, candidate ② is over 24 and falls to ③; unpaged,
    candidate Ⓐ is over 24 and falls to Ⓑ — and ③ and Ⓑ are the same string
    (design round 4, §R4.4).
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(30, 30)) as pilot:
        await pilot.pause()
        entries = [_plain(f"a{i}", active=True) for i in range(21)]
        sidebar = await _sidebar_with(pilot, app, entries, total=1520)
        assert not sidebar.has_focus, "premise: the list does not hold the keyboard"
        context = f"width={sidebar.size.width} page_size={sidebar.page_size}"
        footer = sidebar.render().plain.splitlines()[-1]
        assert footer.strip() == "f9 focus · ⌥1k+", f"{footer!r} ({context})"
        assert "…" not in footer, f"the chip cropped instead of the position yielding: {footer!r}"


@pytest.mark.asyncio
async def test_a_click_on_the_footer_chip_toggles_the_layer_without_f9():
    """Issue #1357 principle 5: the hidden count is a real pointer control.

    No F9 first, and no keyboard movement for it: the press runs the SAME
    per-session flip the chord runs (message + app re-poll), moves no cursor
    and posts nothing else — a press meant for the count can never open,
    switch or pin a row.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        entries = [_plain("a", active=True), _sub("run1", label="one", agent="scout")]
        sidebar = await _sidebar_with(pilot, app, entries, total=4)
        assert not sidebar.has_focus, "premise: the click must work unfocused"
        repolls: list[str] = []
        app._refresh_sidebar = lambda: repolls.append("refresh")  # type: ignore[method-assign]
        first, _end = _chip_span(sidebar)
        with patch.object(sidebar, "post_message", wraps=sidebar.post_message) as sent:
            await _click_footer_cell(pilot, app, sidebar, first)
            await pilot.pause()
        messages = [
            call.args[0]
            for call in sent.call_args_list
            # Textual forwards the mouse INPUT events through this same seam
            # (and posts pump callbacks through it too); keep the widget's own
            # message traffic, which is what this assertion is about.
            if type(call.args[0]).__qualname__.startswith("SessionSidebar.")
        ]
        assert [type(message).__name__ for message in messages] == [
            "SubagentLayerToggled"
        ], messages
        assert isinstance(messages[0], SessionSidebar.SubagentLayerToggled)
        assert messages[0].show_subagents is True
        assert sidebar.show_subagents is True, "the chip press did not flip the layer"
        assert repolls, "the flip must ask the app to re-poll with the flag"
        assert sidebar.cursor_id == "a", "the press moved the cursor"
        assert sidebar.requested_id == "", "the press asked to open a row"
        assert not sidebar.has_focus, "the press took the keyboard"

        await _click_footer_cell(pilot, app, sidebar, first)
        await pilot.pause()
        assert sidebar.show_subagents is False, "a second press must flip it back"
        assert sidebar.cursor_id == "a"


@pytest.mark.asyncio
async def test_a_press_on_footer_cells_outside_the_chip_is_inert():
    """Only the chip's own cells toggle; neighbouring footer cells stay no-ops.

    A footer press has always done nothing, and that must stay true one cell
    off the chip and of a footer that paints NO chip — "nothing hidden,
    nothing said" cuts both ways: nothing is pressable either.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True), _sub("r1")], total=4)
        repolls: list[str] = []
        app._refresh_sidebar = lambda: repolls.append("refresh")  # type: ignore[method-assign]
        # Re-read the span before EVERY press, because a press on a non-chip
        # footer cell MOVES THE KEYBOARD TO THE PANEL (click-to-focus, #1357):
        # the footer then repaints in the FOCUSED ladder and the chip's cells
        # move with it — a column computed from the resting frame lands inside
        # the focused chip the moment the two ladders disagree about it. They
        # do since #1944 (+3 for `ctrl+k pin`: the focused chip sits one cell
        # further right than the resting one at this width), and they did at
        # other widths at other times; the assertion is about "cells that are
        # not the chip NOW", so it reads the chip NOW.
        for pick in ("left", "start", "end"):
            first, end = _chip_span(sidebar)
            column = {"left": first - 1, "start": 0, "end": end}[pick]
            await _click_footer_cell(pilot, app, sidebar, column)
            await pilot.pause()
            assert sidebar.show_subagents is False, f"column {column} flipped the layer"
            assert sidebar.cursor_id == "a", f"column {column} moved the cursor"

        sidebar.set_subagent_total(0)
        await pilot.pause()
        footer = sidebar.render().plain.splitlines()[-1]
        assert "⌥" not in footer, f"premise: no chip should be painted: {footer!r}"
        await _click_footer_cell(pilot, app, sidebar, len(footer) - 1)
        await pilot.pause()
        assert sidebar.show_subagents is False, "a chip-less footer flipped the layer"
        assert not repolls


@pytest.mark.asyncio
async def test_a_chip_press_interrupted_by_a_close_is_cancelled():
    """A press in flight when the list closes must not stay primed.

    The pin cell is protected by its row id being cleared with the close; the
    chip has no row id, so the flag itself is cleared — otherwise the next
    press anywhere (even dead space, whose own press records nothing) would
    inherit the interrupted gesture and flip the layer on a click that never
    touched the chip.
    """
    from textual import events

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)], total=4)
        app._refresh_sidebar = lambda: None  # type: ignore[method-assign]
        first, _end = _chip_span(sidebar)
        x = int(sidebar.styles.padding.left) + first
        y = sidebar.size.height - 1
        await _footer_gesture(pilot, app, sidebar, (events.MouseDown,), x, y)
        assert sidebar._pressed_chip, "premise: the press is armed"
        sidebar.set_open(False)
        assert sidebar._pressed_chip is False, "the interrupted press stayed primed"
        sidebar.set_open(True)
        await pilot.pause()
        # A click on the footer's dead space must not inherit the gesture.
        await _click_footer_cell(pilot, app, sidebar, 0)
        await pilot.pause()
        assert sidebar.show_subagents is False


@pytest.mark.asyncio
async def test_the_chip_press_works_while_the_list_is_focused():
    """The pointer route is an ADDITION to the chord, never a replacement.

    With the list focused (F9 mode) the same press flips the same flag, and
    the keyboard does not move: the chip's cells are exempt from the
    click-to-focus walk (the reconciliation with that slice), so the chord and
    the pointer stay independent ways to the same flip. That exemption is what
    keeps this true now — the retired `FOCUS_ON_CLICK = False` no longer does,
    since a row or dead-space press does take the keyboard.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True), _sub("r1")], total=4)
        await _focus_settled(pilot, sidebar)
        assert sidebar.has_focus, "premise: the list holds the keyboard"
        app._refresh_sidebar = lambda: None  # type: ignore[method-assign]
        first, _end = _chip_span(sidebar)
        await _click_footer_cell(pilot, app, sidebar, first)
        await pilot.pause()
        assert sidebar.show_subagents is True
        assert sidebar.has_focus, "the chip press handed the keyboard away"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "position", "expected_left_pad", "overlay"),
    [
        ((120, 40), "left", 1, False),
        ((120, 40), "right", SIDEBAR_GUTTER, False),
        ((80, 24), "left", 1, True),
        ((30, 30), "left", 1, True),
    ],
)
async def test_the_chip_press_resolves_the_same_cells_in_every_placement(
    size, position, expected_left_pad, overlay
):
    """One hit-test, three placements: it resolves the LEFT padding.

    The gutter swaps sides with the dock, so the left pad is 1 docked left and
    ``SIDEBAR_GUTTER`` docked right; the overlay drawer keeps the base pad.
    A hit-test hardcoding either one misses the chip in the other placement by
    exactly the gutter — this test aims the press with the widget's OWN
    resolved pad at the chip read off the frame, so it cannot pass that way.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        app._sidebar_settings = SidebarSettings(False, position)
        await pilot.press("ctrl+b")
        await pilot.pause()
        sidebar = app._session_sidebar
        if app._sidebar_timer is not None:
            app._sidebar_timer.pause()
        app._sidebar_refresh_generation += 1
        sidebar.set_subagent_total(4)
        sidebar.set_entries([_plain("a", active=True)])
        await pilot.pause()
        workspace = app.query_one("#session-workspace")
        assert workspace.has_class("sidebar-overlay") is overlay, "premise: placement"
        assert int(sidebar.styles.padding.left) == expected_left_pad, "premise: pad"
        app._refresh_sidebar = lambda: None  # type: ignore[method-assign]
        first, _end = _chip_span(sidebar)
        await _click_footer_cell(pilot, app, sidebar, first)
        await pilot.pause()
        assert sidebar.show_subagents is True, "the chip press missed"


@pytest.mark.asyncio
async def test_neither_the_chord_nor_the_chip_press_writes_the_setting():
    """The documented discipline, held for BOTH routes: no config write.

    `docs/SESSION_SIDEBAR.md` (The ⌥ subagent layer): `Ctrl+A` never writes
    `tui.sidebar_show_subagents` because a write fans out through the config
    watcher to every running `lop` process. The chip press runs the same flip
    and is held to the same rule — asserted against the one writer every
    settings path funnels through (`settings_io.write_setting`) and the one
    writer `ConfigManager` has (`set_config_value`).
    """
    from local_operator.config import ConfigManager

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True), _sub("r1")], total=4)
        app._refresh_sidebar = lambda: None  # type: ignore[method-assign]
        with (
            patch("local_operator.settings_io.write_setting") as write,
            patch.object(ConfigManager, "set_config_value") as store,
        ):
            await _focus_settled(pilot, sidebar)
            await pilot.press("ctrl+a")
            await pilot.pause()
            assert sidebar.show_subagents is True, "premise: the chord flipped it"
            first, _end = _chip_span(sidebar)
            await _click_footer_cell(pilot, app, sidebar, first)
            await pilot.pause()
            assert sidebar.show_subagents is False, "premise: the chip flipped it back"
        write.assert_not_called()
        store.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("size", "total"), [((100, 30), 4), ((30, 30), 1520)])
async def test_the_chip_hover_underlines_only_the_chip_and_changes_no_text(size, total):
    """The affordance is a STYLE on the chip's cells — never swapped text.

    The count keeps every glyph (a hover must not steal the number) and the
    resting line and the hovered line are byte-identical as TEXT: the ladder
    never moves, so the fit arithmetic cannot be disturbed by a pointer. Only
    the chip's span gains the underline; moving off the chip drops it.
    """
    from textual import events

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a")], total=total)
        resting = sidebar.render()
        first, end = _chip_span(sidebar)
        chip = resting.plain.splitlines()[-1][first:end]
        pad = int(sidebar.styles.padding.left)
        await _footer_gesture(
            pilot, app, sidebar, (events.MouseMove,), pad + first, sidebar.size.height - 1, button=0
        )
        hovered = sidebar.render()
        assert hovered.plain == resting.plain, "the hover changed the text"
        underlined = [
            span for span in hovered.spans if getattr(span.style, "underline", None) is True
        ]
        assert len(underlined) == 1, f"expected exactly the chip underlined: {hovered.spans!r}"
        span = underlined[0]
        start = hovered.plain.rfind(chip)
        assert (span.start, span.end) == (start, start + len(chip)), span

        await _footer_gesture(
            pilot, app, sidebar, (events.MouseMove,), pad, sidebar.size.height - 2, button=0
        )
        after = sidebar.render()
        assert after.plain == resting.plain
        assert not [
            s for s in after.spans if getattr(s.style, "underline", None) is True
        ], "the underline followed the pointer off the chip"


@pytest.mark.asyncio
async def test_a_flip_that_lands_mid_poll_is_served_when_the_poll_completes(monkeypatch):
    """UX round 1, U2: a press must not wait out the poll it collided with.

    The in-flight poll read the store BEFORE the flip, so its answer cannot
    carry the layer's rows; without the re-arm the ask was swallowed by the
    `_sidebar_refresh_pending` guard and the rows waited for the 2 s timer.
    Here the poll is parked mid-read, the press lands, and the completion
    must serve the ask on its own — the timer stays paused throughout, so
    the second read can only have come from the re-arm.
    """
    from local_operator.tui import session_catalog

    entered = threading.Event()
    release = threading.Event()
    reads: list[bool] = []

    def parked_load(
        root,
        *,
        include_subagents=False,
        include_temporary=False,
        pinned_hidden_ids=(),
        pinned_off_page=(),
    ):
        reads.append(include_subagents)
        entered.set()
        release.wait(timeout=15)
        rows = [_plain("mine")]
        if include_subagents:
            rows.append(_sub("run1", label="ship it", agent="coder"))
        return rows

    monkeypatch.setattr(session_catalog, "load_catalog", parked_load)
    monkeypatch.setattr(session_catalog, "subagent_population", lambda root: 1)

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("mine")], show_subagents=False, total=4)
        base = app._sidebar_refresh_generation
        app._refresh_sidebar()
        assert app._sidebar_refresh_pending is True
        await _pump_until(pilot, entered.is_set, what="the parked catalog read")
        assert reads == [False], "premise: the parked poll read before the flip"

        first, _end = _chip_span(sidebar)
        await _click_footer_cell(pilot, app, sidebar, first)
        await pilot.pause()
        assert sidebar.show_subagents is True, "premise: the press flipped the layer"
        assert app._sidebar_refresh_again is True, "the dropped ask was not remembered"
        assert app._sidebar_refresh_generation == base + 1, "a poll started while one was in flight"

        release.set()
        await _pump_until(
            pilot,
            lambda: app._sidebar_refresh_generation >= base + 2
            and not app._sidebar_refresh_pending,
            what="the re-armed poll",
        )
        assert reads == [False, True], "the re-run did not re-read with the flip applied"
        assert "⌥ Subagent Runs" in sidebar.render().plain, "the flip's rows never arrived"
        # The re-arm serves ONE read — it settles rather than polling on.
        for _ in range(30):
            await pilot.pause()
        assert app._sidebar_refresh_generation == base + 2
        assert reads == [False, True]


@pytest.mark.asyncio
async def test_a_dropped_routine_poll_stays_dropped():
    """The re-arm is scoped to the toggle; routine asks must not stack up.

    If a dropped poll re-armed itself, a catalog slower than the 2 s timer
    would run back-to-back with no gap between a completion and the next
    read; only the layer flip's ask is remembered (see
    `_sidebar_refresh_again`).
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await _sidebar_with(pilot, app, [_plain("a")], total=4)
        app._sidebar_refresh_pending = True
        try:
            base = app._sidebar_refresh_generation
            app._refresh_sidebar()
            assert app._sidebar_refresh_generation == base, "a poll started while one was in flight"
            assert app._sidebar_refresh_again is False
        finally:
            app._sidebar_refresh_pending = False


@pytest.mark.asyncio
async def test_the_hover_text_names_who_opened_an_agent_opened_row():
    """Design round 1, D2: the row is width-bound, so its opener rides the hover text.

    `opened by <role>` when the marker names one, the certain `agent-opened` when
    it does not (the desktop flyout's vocabulary, #448), and nothing added for the
    operator's own row, which keeps its three lines exactly.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        now = time.time()
        named: dict[str, str | None] = {
            "agent": "coder",
            "label": "1428 review",
            "session": "req000000001",
        }
        unknown: dict[str, str | None] = {"agent": None, "label": None, "session": None}
        entries = [
            CatalogEntry(SessionRow("ws0000000001", now, "Fan-out audit", opened_by=named)),
            CatalogEntry(SessionRow("ws0000000002", now - 1, "Harden secrets", opened_by=unknown)),
            CatalogEntry(SessionRow("own000000001", now - 2, "My own work")),
        ]
        sidebar = await _sidebar_with(pilot, app, entries)
        described = [(sidebar._describe(entry) or "").splitlines() for entry in entries]
    assert described[0][2:] == ["opened by coder", "ws0000000001"]
    assert described[1][2:] == ["agent-opened", "ws0000000002"]
    assert len(described[2]) == 3 and described[2][2] == "own000000001"
    assert not any("opened" in line for line in described[2])


# ---------------------------------------------------------------------------
# ARRIVING at a session shows its row
# ---------------------------------------------------------------------------


#: The session the peer mints in the cell below. It is the id the CLI's own
#: receipt names (``lop network sessions --peer … --create`` prints
#: ``session: <id>``), so it is the session the surface OPENS rather than one the
#: test invents for the arrival.
MINTED_PEER_SESSION = "9f2ac1e0b7d2"


class _PeerViewer(FakeSession):
    """What ``open_remote_viewer`` returns: a viewer whose owner is ANOTHER device.

    Subclassed rather than patched onto ``FakeSession.session_id``, because the
    id is the entire subject of the cell below — the list has to scroll to the row
    for THIS session — and a property patched after the arrival would make the
    assertion about a different fact from the one the reveal acted on.
    """

    def __init__(self, session_id: str) -> None:
        super().__init__()
        self._peer_session_id = session_id

    @property
    def session_id(self) -> str:
        return self._peer_session_id


def _cold_rows(count: int = 40) -> list[CatalogEntry]:
    """A cold list long enough to page, newest first, so the input IS the order.

    ``created_at`` is given explicitly, and that is load-bearing rather than
    decorative: it is the ranking's third term, and its default of ``0.0`` makes
    every row in this file a TIE, which the id then breaks — a tie is how the
    arriving row ended up ranked FIRST here (``9`` sorts before ``a``) and the
    cell passed on an unrevealed list until the premise below caught it.
    """
    now = time.time()
    return [
        CatalogEntry(
            SessionRow(
                f"a{index:02d}", now - index, f"Session a{index:02d}", created_at=now - index
            )
        )
        for index in range(count)
    ]


#: How old the peer's session is, in the fixture below. A cold list is ordered by
#: birth (``CatalogEntry.rank``'s third term), so the arriving row must be OLDER
#: than every local row or the list would file it first — where it is on the page
#: before anything reveals it, and the cell below would be green on both trees.
_PEER_ROW_AGE_S = 10_000.0


def _peer_row(session_id: str) -> SessionRow:
    """A peer's session as this device's catalogue lists it: remote and reachable."""
    born = time.time() - _PEER_ROW_AGE_S
    return SessionRow(
        session_id,
        born,
        f"Session {session_id}",
        created_at=born,
        locality="remote",
        owner_device="d_peer",
        owner_device_name="pixel-8",
        reachable=True,
    )


def _caret_line(sidebar: Any, needle: str) -> str:
    """The painted line carrying ``needle`` — read off the RENDERED frame.

    The page arithmetic below (`visible_entries`, `_offset`) says where the window
    is; this says the frame agrees, which is what "the caret is drawn on it"
    means. `render()` wants the widget's own width, hence the widget argument.
    """
    for line in sidebar.render().plain.splitlines():
        if needle in line:
            return line
    raise AssertionError(f"{needle!r} is not on the frame at all")


@pytest.mark.asyncio
async def test_creating_a_remote_session_reveals_the_row_it_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``/new remote <peer>`` attaches to the session it created AND shows it.

    THE GAP THIS PINS (found by the lane that re-shot the sidebar evidence, on
    branch ``feat/mesh-network``): ``_reveal`` ran only from the sidebar's own
    navigation actions, so every OTHER way of arriving at a session left the list
    where it was — and `/new remote`, the headline flow, is the one that mints a
    session and stands in it inside a single keystroke. On a populated store the
    row the pane says the user is in sat below the fold, which is the defect by
    any reading: the app attached them to a session and did not show it.

    WHAT IS DRIVEN, and what is stubbed, named rather than implied: the gesture is
    `/new remote damian-mbp` through its real handler, and the arrival is the real
    one — `_open_session_or_refuse` → `_open_remote_session` →
    `_adopt_built_viewer` → `_adopt_session`. Only the three network boundaries are
    stubbed: the CLI subprocess (`run_network`), the relay's row read
    (`remote_row_for`) and the viewer construction (`open_remote_viewer`), which
    are exactly the seams the mesh tests already stub because they need a live
    relay. The list's rows are seeded through ``_sidebar_with`` — the same fixture
    every other geometry cell in this file uses — because a unit test's store is
    empty and the point here is the ARRIVAL, not the producer.
    """
    from local_operator.network.peers import KnownPeer
    from local_operator.session import remote_open
    from local_operator.tui import app as app_mod
    from local_operator.tui.network_cli import NetworkRun

    monkeypatch.setattr(
        "local_operator.network.peers.resolve_peer",
        lambda target, root=None: (
            [KnownPeer(device_id="d_aaaa", name="damian-mbp", role="admin")]
            if target in ("damian-mbp", "d_aaaa")
            else []
        ),
    )
    monkeypatch.setattr(
        app_mod,
        "run_network",
        lambda args, **kwargs: NetworkRun(
            tuple(args),
            0,
            stdout=f"session: {MINTED_PEER_SESSION}\ncreated on damian-mbp\nprompt admitted\n",
        ),
    )
    monkeypatch.setattr(remote_open, "remote_row_for", lambda sid, root: _peer_row(sid))

    async def open_viewer(session_id: str, **kwargs: Any) -> Any:
        return _PeerViewer(session_id)

    monkeypatch.setattr(remote_open, "open_remote_viewer", open_viewer)

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await _await_first_attach(app, pilot)
        entries = [*_cold_rows(), CatalogEntry(_peer_row(MINTED_PEER_SESSION))]
        sidebar = await _sidebar_with(pilot, app, entries)
        sidebar.focus()
        await pilot.pause()
        assert sidebar.has_focus, "premise: the caret is only painted on a focused list"

        target = next(entry for entry in sidebar.entries if entry.id == MINTED_PEER_SESSION)
        index = sidebar.entries.index(target)
        # PREMISE, asserted rather than assumed: without it a list that fits its
        # whole order on one page would pass on an unrevealed row, and the cell
        # would be green on both trees.
        assert index >= sidebar.page_size, (
            f"premise: the arriving row must start below the fold "
            f"(index={index} page_size={sidebar.page_size} entries={len(sidebar.entries)})"
        )
        assert target.id not in {
            entry.id for entry in sidebar.visible_entries
        }, "premise: the arriving row must not already be on the drawn page"
        assert sidebar.cursor_id != MINTED_PEER_SESSION, "premise: the caret starts elsewhere"

        app._run_slash_command("/new remote damian-mbp")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert (
            app._adopted_session_id == MINTED_PEER_SESSION
        ), "premise: the create must have attached this terminal to the peer's session"
        context = (
            f"offset={sidebar._offset} page_size={sidebar.page_size} "
            f"index={index} entries={len(sidebar.entries)}"
        )
        page = {entry.id for entry in sidebar.visible_entries}
        assert (
            MINTED_PEER_SESSION in page
        ), f"the session the app attached to is not on the drawn page ({context})"
        assert (
            sidebar.cursor_id == MINTED_PEER_SESSION
        ), f"the caret is not on the session the app attached to ({context})"
        line = _caret_line(sidebar, f"Session {MINTED_PEER_SESSION}")
        assert line[PIN_CELL_WIDTH] == "›", f"the caret is not painted on that row: {line!r}"


@pytest.mark.asyncio
async def test_an_arrival_the_list_cannot_carry_yet_is_revealed_when_the_row_lands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An arrival before its row exists lands on the poll that delivers it.

    ``/new remote`` mints the session on the peer INSIDE the keystroke, so the
    list's snapshot — a 2 s poll, not a live view — cannot contain the row the app
    has just adopted. A reveal that only fires when the row is already in
    ``entries`` is therefore correct on a warm list and silently does nothing at
    the exact moment it matters; this is the arm that closes that, mirroring
    ``ctrl+o``'s (``_land_pending_jump``), which the sidebar already had for the
    same reason.

    The deadline is asserted too: past it the intent is dropped, so a row that
    appears long after the user has moved on cannot yank the caret. That bound is
    the arm's whole reason for existing, and it is asserted by shifting it rather
    than by sleeping on it.
    """
    from local_operator.tui.widgets import session_sidebar as sidebar_mod

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = app._session_sidebar
        sidebar.set_open(True)
        if app._sidebar_timer is not None:
            app._sidebar_timer.pause()
        app._sidebar_refresh_generation += 1
        sidebar.set_entries(_cold_rows())
        await pilot.pause()
        before = sidebar.cursor_id

        # The arrival, the way the app makes it, with the row not yet in the list.
        sidebar.set_current(MINTED_PEER_SESSION)
        assert sidebar.cursor_id == before, "the caret cannot move to a row the list lacks"

        # The poll that carries the row: `_refresh_sidebar.refresh`'s own call.
        sidebar.set_entries([*_cold_rows(), CatalogEntry(_peer_row(MINTED_PEER_SESSION))])
        assert sidebar.cursor_id == MINTED_PEER_SESSION, "the arriving row was never revealed"
        page = {entry.id for entry in sidebar.visible_entries}
        assert MINTED_PEER_SESSION in page, (
            f"the row landed off the page (offset={sidebar._offset} "
            f"page_size={sidebar.page_size} entries={len(sidebar.entries)})"
        )

        # …and the same arm, past its deadline, does nothing.
        sidebar.set_entries(_cold_rows())
        sidebar.set_current("b-not-in-the-list")
        monkeypatch.setattr(sidebar_mod, "PENDING_ARRIVAL_REVEAL_S", 0.0)
        sidebar.set_current("")
        sidebar.set_current(MINTED_PEER_SESSION)
        sidebar.set_entries([*_cold_rows(), CatalogEntry(_peer_row(MINTED_PEER_SESSION))])
        assert (
            sidebar.cursor_id != MINTED_PEER_SESSION
        ), "an expired arm still revealed a row that arrived after it"


# -- round 2: the fleet door's keyboard route, its floors and its affordance ---


@pytest.mark.asyncio
async def test_the_fleet_note_survives_the_80x24_footer():
    """U3: at 80x24 an unfocused sidebar kept `ctrl+b hide` and dropped the count.

    29 content cells, where `f9 focus · ctrl+b hide · asks: 4` is 32 — so the
    ladder used to fall all the way to a note-less rung and the ONLY fleet
    surface on the frame was gone, one rung up from the operator's own report
    ("if I wasn't at my desk I wouldn't have been able to see you had a
    question").
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)])
        sidebar.set_asks_total(4)
        await pilot.pause()
        painted, _span = sidebar._footer_line(sidebar_content_width(29))
        assert sidebar._asks_note() == "asks: 4"
        assert "asks: 4" in painted
        # The hint it displaces is the one that gives way — the count is
        # discovered from nowhere else, `ctrl+b hide` is discovered by pressing.
        assert "ctrl+b hide" not in painted
        assert painted == "f9 focus · asks: 4"

    # ...and at a real content width the whole ladder still fits, note included,
    # with the keyboard route taught beside the pin (F9 mode only, like every
    # other chord on this line).
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)])
        sidebar.set_asks_total(4)
        sidebar.focus()
        await pilot.pause()
        painted = sidebar._footer_line(63)[0]
        assert painted.endswith("asks: 4")
        assert "ctrl+f asks" in painted
        # At 21 cells the key hint and the pin both yield, and the NOTE — the
        # only fleet surface here — is what survives with the lead.
        assert sidebar._footer_line(21)[0] == "esc return · asks: 4"


@pytest.mark.asyncio
async def test_the_footer_teaches_the_fleet_door_key_only_while_it_has_one():
    """U2: the keyboard route is taught beside `ctrl+k pin`, and only with a note.

    A hint for a door the frame does not carry would be the drift this footer's
    ladder exists to prevent.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(130, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)])
        sidebar.focus()
        await pilot.pause()
        assert "ctrl+f asks" not in sidebar._footer_line(200)[0]
        sidebar.set_asks_total(2)
        await pilot.pause()
        painted = sidebar._footer_line(200)[0]
        assert "ctrl+k pin" in painted and "ctrl+f asks" in painted
        sidebar.set_asks_total(0)
        await pilot.pause()
        assert "ctrl+f asks" not in sidebar._footer_line(200)[0]


@pytest.mark.asyncio
async def test_ctrl_f_asks_for_the_fleet_list_from_the_sidebar():
    """U2: the fleet scope had no keyboard route at all before this."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(130, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)])
        sidebar.focus()
        await pilot.pause()
        called: list[int] = []
        app.action_open_fleet_asks = lambda: called.append(1)  # type: ignore[method-assign]
        await pilot.press("ctrl+f")
        await pilot.pause()
        # THE WHOLE ROUTE: the chord reaches the sidebar's own binding (not the
        # app's `fork_aside` shadow), which posts the message the app's handler
        # turns into the one door action.
        assert called == [1]


@pytest.mark.asyncio
async def test_the_fleet_note_lights_under_the_pointer():
    """U11: the one mouse-only control on that line had no affordance at all."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(130, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)])
        sidebar.set_asks_total(4)
        await pilot.pause()
        # The span and the hit test are read from the SAME fitted line the paint
        # uses, so this is the internal-consistency claim: the target cannot
        # drift from the cells that were drawn.
        painted, _chip = sidebar._footer_line(sidebar.size.width)
        span = sidebar._asks_span_in(painted)
        assert span is not None and painted[span[0] : span[1]] == "asks: 4"
        y = sidebar.size.height - 1
        # Events arrive relative to the OUTER box; the span is in the content box.
        pad = int(sidebar.styles.padding.left)
        assert sidebar._set_asks_hover(span[0] + pad, y) is True
        assert sidebar._asks_hover is True
        # One cell past the note, and on a row, the affordance goes off again.
        # `_set_asks_hover` reports whether the state CHANGED, so the second
        # call is True-as-in-changed and the state is what says it is off.
        assert sidebar._set_asks_hover(span[1] + pad, y) is True
        assert sidebar._asks_hover is False
        assert sidebar._set_asks_hover(2, 0) is False


@pytest.mark.asyncio
async def test_switching_sources_carries_the_skill_ink_flag_with_the_aside():
    """M2: the two composer affordances travel together on the sidebar path.

    ``_restore_sidebar_aside`` returned ``set_allows_shell`` alone, so switching
    to a source with NO parked aside left skill expansion off in the main chat
    (a real ``$research`` got no ink until an aside was opened and closed), and
    switching to a source WITH one left expansion on inside the card, where the
    submit never expands. Both directions are exercised through the park/restore
    pair the session switch runs.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(130, 30)) as pilot:
        await pilot.pause()
        editor = app.query_one(Editor)
        panel = app._open_aside()
        await pilot.pause()
        assert panel is not None and panel.is_open, "premise: the aside opened"
        assert editor._allows_skill_expansion is False, "premise: the aside borrows the composer"
        assert editor._allows_shell is False, "premise: so does bang-mode"

        # A stand-in for the source the switch parks: only the aside fields
        # this path reads, so the test cannot drift with the rest of the model.
        outgoing: Any = SimpleNamespace(
            draft=SimpleNamespace(aside=None, shell_mode=False),
            aside_open=True,
            aside_generation=0,
        )
        app._park_sidebar_aside(outgoing)
        await pilot.pause()
        parked = outgoing.draft.aside
        assert parked is not None and not panel.is_open, "premise: the switch parked the aside"

        plain: Any = SimpleNamespace(
            draft=SimpleNamespace(aside=None, shell_mode=False),
            aside_open=False,
            aside_generation=0,
        )
        app._restore_sidebar_aside(plain)
        await pilot.pause()
        assert editor._allows_skill_expansion is True, "main chat must ink a `$name` again"
        assert editor._allows_shell is True

        parked_source: Any = SimpleNamespace(
            draft=SimpleNamespace(aside=parked, shell_mode=False),
            aside_open=False,
            aside_generation=parked.generation,
        )
        app._restore_sidebar_aside(parked_source)
        await pilot.pause()
        assert editor._allows_skill_expansion is False, "an aside question never expands"
        assert editor._allows_shell is False


@pytest.mark.asyncio
async def test_ctrl_f_folds_an_open_aside_even_with_the_sidebar_focused():
    """F15: the shadow costs the aside's own advertised fold, so it is declined.

    The aside's copy says ``ctrl+f`` folds it, and with the sidebar focused this
    binding outranks the app's ``fork_aside`` — so the advertised fold was
    unreachable until the user left the sidebar. ``check_action`` declines the
    action in exactly that state, which is Textual's own fall-through: the
    binding chain skips to the app's, i.e. the behaviour the aside promises.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(130, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)])
        sidebar.focus()
        await pilot.pause()
        assert sidebar.check_action("fleet_asks", ()) is True
        panel = app._open_aside()
        await pilot.pause()
        assert panel is not None and panel.is_open
        sidebar.focus()
        await pilot.pause()
        assert sidebar.check_action("fleet_asks", ()) is None
        # ...and the KEY reaches the app's fold rather than this widget's door.
        door: list[int] = []
        fold: list[int] = []
        app.action_open_fleet_asks = lambda: door.append(1)  # type: ignore[method-assign]
        app.action_fork_aside = lambda: fold.append(1)  # type: ignore[method-assign]
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert door == [] and fold == [1]


@pytest.mark.asyncio
async def test_the_ask_chord_is_taught_at_the_width_the_door_uses():
    """U13: the teacher needed 46 cells and this footer saturates at 43.

    Measured by the UX round: the rung never rendered at ANY width — 100 through
    400 columns all render a 43-cell content width — so the chord U2 added was
    taught nowhere, and ``/help``'s only ``ctrl+f`` line names the aside fold
    (the opposite meaning where this door lives). The ladder now ranks the
    chord's own rung above the pin's, which has a second teacher.

    Asserted against the RENDERED footer rather than a hypothetical width, so a
    future ladder edit that re-buries the chord fails here.
    """
    # The exact painted line at each of the two widths that matter, so a future
    # ladder edit that re-buries the chord (or re-orders it behind the pin)
    # fails here rather than in a frame. 130 columns is the saturated content
    # width (43 cells, reached from ~120); 100 columns is the door's own path
    # and the sidebar's 29-cell floor, where the rung loses its object — the
    # note beside it supplies the object.
    for size, expected in (
        ((130, 30), "esc return · ctrl+f asks · asks: 4"),
        ((100, 30), "esc return · ctrl+f · asks: 4"),
    ):
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)])
            sidebar.set_asks_total(4)
            sidebar.focus()
            await pilot.pause()
            footer = sidebar.render().plain.splitlines()[-1]
            assert "ctrl+f" in footer, (size, footer)
            assert footer == expected, (size, footer, expected)


@pytest.mark.asyncio
async def test_the_ask_mark_paints_the_derived_ink():
    """D12: the panel's marker moved off raw `accent`; the sidebar's did not.

    On the light ramp the cursor row's focused ground (`tint-select-hi`) puts raw
    `accent` at 3.96:1 — under the repo's own 4.0 state floor — and across the
    registry 14 of 54 ramps are under it, two under 3:1. The derived `chip-live`
    family is the repo's remedy (the panel already paints it), and this pins the
    SIDEBAR's use of it; `test_palette_contrast` pins the ground.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a")])
        sidebar.set_asking({"a": 2})
        await pilot.pause()
        entry = sidebar.entries[0]
        from local_operator.tui.widgets.ask_queue import ASK_MARKER

        assert sidebar._asking_mark(entry) == (ASK_MARKER, "chip-warning")


def test_sidebar_footer_bindings_do_not_shadow_app_bindings() -> None:
    """No sidebar binding may shadow an app-level binding (round-2 D10).

    A focused-widget binding outranks the app's for the same key, so a sidebar
    chord on a key the app already owns silently takes that key away — the exact
    bug round 2 found: `ctrl+n` was bound here for the hub door while
    `app.py` materialises a `Binding(action.default, ...)` for every app-scoped
    `KEY_ACTIONS` entry, and `keymap.new_session` defaults to `ctrl+n`. The
    earlier comment claimed `ctrl+n` was "unbound at app level (audited)"; that
    was FALSE, and this test is the assertion the comment should have been.

    The two DELIBERATE shadows are allow-listed with their reasons, so a third
    one cannot appear unnoticed — the collision set is computed from the live
    app bindings (including the remappable keymap defaults and the footer-led
    keys), never a hand-maintained list.
    """
    from textual.binding import Binding

    from local_operator.keymap import KEY_ACTIONS
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.hub_links_panel import HubLinksPanel
    from local_operator.tui.widgets.session_sidebar import SessionSidebar

    app_keys: set[str] = set()
    for binding in OperatorApp.BINDINGS:
        # Textual's BINDINGS union also admits tuple spellings; the app's own
        # list is materialised as ``Binding`` objects, asserted so a regression
        # that reintroduces a bare tuple fails HERE rather than skipping a key.
        assert isinstance(binding, Binding)
        app_keys.add(str(binding.key))
    # The remappable defaults are materialised as bindings, but assert them
    # explicitly too so a refactor that stops materialising one still fails here.
    keymap_defaults = {action.default for action in KEY_ACTIONS if action.scope == "app"}
    assert keymap_defaults <= app_keys, keymap_defaults - app_keys

    #: key -> why this chord may shadow the app binding. Each is a documented,
    #: reviewed decision, not an accident.
    allowed_shadows = {
        # The sidebar owns the exit while it holds the keyboard; the app's
        # `escape` is deliberately outranked in F9 mode (design round 1).
        "escape": "the focused sidebar/card owns its own exit",
        # U2/U13: the fleet door's keyboard route, taught on the footer rung and
        # safe because the aside's `fork_aside` is declined in exactly this state
        # (see `check_action` below, review round 2 F15).
        "ctrl+f": "fleet door; check_action declines it while an aside is open",
        # The overlay cards share the `/usage` convention: a focused card's own
        # `r` refresh. The app's `r` IS bound (`subagent_root`, app.py:4601) and
        # this shadow is deliberate and reviewed: while a card holds focus the
        # root-navigation key is outranked, exactly as `/usage`'s own card does.
        "r": "focused overlay card refreshes itself; app `r` is subagent_root (deliberate)",
    }

    def check(widget: type) -> None:
        def _key(binding: object) -> str:
            key = getattr(binding, "key", None)
            return str(key) if key is not None else str(binding[0])  # type: ignore[index]

        def _action(binding: object) -> str:
            action = getattr(binding, "action", None)
            return str(action) if action is not None else str(binding[1])  # type: ignore[index]

        shadows = {
            _key(binding): _action(binding)
            for binding in widget.BINDINGS
            if _key(binding) in app_keys
        }
        unexpected = {k: a for k, a in shadows.items() if k not in allowed_shadows}
        assert not unexpected, (
            f"{widget.__name__} bindings shadow app bindings without a documented "
            f"reason: {unexpected}"
        )
        # A REMAPPABLE app key must never be shadowed: that is the exact D10 bug
        # (`ctrl+n` silently took the user's new-session hotkey), so it is
        # asserted directly rather than left to the allowlist. The ONE documented
        # exception is `ctrl+f`: it became `keymap.fork_aside`'s default when the
        # app-level rows were exposed, and the sidebar's fleet door already
        # carries it under a reviewed reason whose guard (`check_action` declines
        # `fork_aside` while the aside is open) is what makes the shadow safe —
        # so the allowlist still has to name it, and nothing else gets in.
        taken = (keymap_defaults & set(shadows)) - set(allowed_shadows)
        assert not taken, f"{widget.__name__} shadows remappable keymap keys: {taken}"

    check(SessionSidebar)
    check(HubLinksPanel)


@pytest.mark.asyncio
async def test_the_hub_door_answers_press_and_hover_at_100_columns() -> None:
    """D2 (pre-release batch): the door exists AND is interactive at 100x30.

    The ladder now lets `hub: N` outlive `ctrl+b hide` at the sidebar's
    29-cell floor (the default 100-column layout), so the door is on screen
    without a wider terminal. This pins the painted note plus its two pointer
    affordances: a hover underlines exactly the note's cells, and a press
    posts the open request (spied at the app level).

    ORDER MATTERS: the press moves the keyboard into the panel (click-to-focus),
    and the FOCUSED ladder at 29 cells does not carry the note — so the hover
    assertions run first, on the resting frame, and the press reads the note's
    cells from the same frame.
    """

    from textual import events

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        # A STILL active row. ``_plain(..., active=True)`` sets
        # ``live_state="busy"``, whose braille spinner advances every
        # ``SIDEBAR_SPINNER_INTERVAL_S`` (0.15 s); the two renders this test
        # compares (``resting`` before the hover, ``hovered`` after it) then
        # straddle a tick and differ by one glyph (⣾→⣽) — a phase flake the
        # 2026-10-15 CI witness caught, not a hover defect. ``pending`` is
        # tier 0, so the row stays in Active Sessions with the same id, name
        # and one-cell mark column, and its needs-you mark (``!``) is static:
        # the frames are comparable and the assertion stays about the hover.
        # The same deanimation ``_mixed_entries`` above documents, for the
        # same reason.
        still_active = CatalogEntry(SessionRow("a", time.time(), "Session a", pending="ask"))
        sidebar = await _sidebar_with(pilot, app, [still_active])
        sidebar.set_hub_total(3)
        await pilot.pause()
        resting = sidebar.render()
        footer = resting.plain.splitlines()[-1]
        match = re.search(r"hub: \d+", footer)
        assert match is not None, f"the door must be painted at 100 columns: {footer!r}"
        assert "ctrl+b hide" not in footer, f"the hint yields to the door: {footer!r}"
        first, end = match.start(), match.end()
        pad = int(sidebar.styles.padding.left)

        note = footer[first:end]
        await _footer_gesture(
            pilot,
            app,
            sidebar,
            (events.MouseMove,),
            pad + first,
            sidebar.size.height - 1,
            button=0,
        )
        hovered = sidebar.render()
        assert hovered.plain == resting.plain, "the hover must not move the ladder"
        underlined = [
            span for span in hovered.spans if getattr(span.style, "underline", None) is True
        ]
        assert len(underlined) == 1, f"expected exactly the door underlined: {hovered.spans!r}"
        span = underlined[0]
        start = hovered.plain.rfind(note)
        assert (span.start, span.end) == (start, start + len(note)), span

        opened: list[str] = []
        app.action_hub_links = lambda: opened.append("hub")  # type: ignore[method-assign]
        await _footer_gesture(
            pilot,
            app,
            sidebar,
            (events.MouseDown, events.MouseUp, events.Click),
            pad + first,
            sidebar.size.height - 1,
        )
        await pilot.pause()
        assert opened == ["hub"], "the door press must open the hub links surface"


def test_background_work_keeps_its_mark_on_a_draining_parent():
    """The live report's row (2026-11-07): draining for the build, one child running.

    ``delegating`` is suppressed by ``leaving`` so the code can never say
    "delegating" beside "Leaving…", but the WORK is real — the drain waits for
    it — so the glyph is the background rung ``⇉``, distinct from the busy
    spinner and from every completion mark. The section is Active.
    """
    from local_operator.session.runtime.types import LEAVING_FOR_BUILD
    from local_operator.tui.widgets.session_picker import (
        COMPLETION_MARKERS,
        DELEGATING_MARKER,
        IDLE_MARKER,
        SPINNER_FRAMES,
        row_state_mark,
    )

    now = time.time()
    draining = CatalogEntry(
        SessionRow(
            "drain0000001",
            now,
            "parent",
            live_state="idle",
            leaving=LEAVING_FOR_BUILD,
            subagents_running=1,
        )
    )
    assert draining.status_code == "idle"
    assert row_state_mark(draining.row, 0) == (DELEGATING_MARKER, "accent")
    assert DELEGATING_MARKER not in SPINNER_FRAMES
    assert DELEGATING_MARKER not in {glyph for glyph, _ink in COMPLETION_MARKERS.values()}
    # The last child ends: the ordinary idle mark, no residue.
    done = draining.row._replace(subagents_running=0)
    assert row_state_mark(done, 0)[0] == IDLE_MARKER


@pytest.mark.asyncio
async def test_background_work_outranks_an_unread_completion_mark_in_the_sidebar(monkeypatch):
    """Present work beats the last outcome: an unread ``complete`` parent with a
    running child paints ``⇉`` and files under Active; when the child ends the
    completion mark returns (the receipt was never acknowledged)."""
    from local_operator.tui.widgets.session_picker import (
        COMPLETION_MARKERS,
        DELEGATING_MARKER,
    )

    now = time.time()
    working = CatalogEntry(
        SessionRow("done00000001", now, "parent", live_state="idle", subagents_running=1),
        unseen=True,
        completion_kind="complete",
    )
    assert working.shows_completion_mark and working.status_code == "complete"
    app = OperatorApp(lambda: _factory(FakeSession()))
    monkeypatch.setattr(app, "_refresh_sidebar", lambda: None)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = app._session_sidebar
        sidebar.set_open(True)
        sidebar.entries = (working,)
        await pilot.pause()
        assert sidebar._section_of(working) == 3
        assert DELEGATING_MARKER in sidebar.render().plain
        finished = CatalogEntry(
            working.row._replace(subagents_running=0),
            unseen=True,
            human_token="direct",
            completion_kind="complete",
        )
        sidebar.entries = (finished,)
        await pilot.pause()
        plain = sidebar.render().plain
        assert DELEGATING_MARKER not in plain
        assert COMPLETION_MARKERS["complete"][0] in plain


@pytest.mark.asyncio
async def test_background_work_on_an_attached_unread_parent_paints_the_work_mark(monkeypatch):
    """Review round 1, R1: the completion mark stands aside for running work,
    and on an ATTACHED parent the ladder's ``○`` used to win the fall-through —
    a glyph saying neither "finished" nor "work running". The work rung wins."""
    from local_operator.tui.widgets.session_picker import (
        ATTACHED_MARKER,
        COMPLETION_MARKERS,
        DELEGATING_MARKER,
        row_state_mark,
    )

    now = time.time()
    working = CatalogEntry(
        SessionRow("attd00000001", now, "parent", live_state="attached", subagents_running=1),
        unseen=True,
        completion_kind="complete",
    )
    assert working.shows_completion_mark
    # The ladder alone still says "attached": the override is the sidebar's.
    assert row_state_mark(working.row, 0)[0] == ATTACHED_MARKER
    app = OperatorApp(lambda: _factory(FakeSession()))
    monkeypatch.setattr(app, "_refresh_sidebar", lambda: None)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = app._session_sidebar
        sidebar.set_open(True)
        sidebar.entries = (working,)
        await pilot.pause()
        plain = sidebar.render().plain
        assert DELEGATING_MARKER in plain
        assert ATTACHED_MARKER not in plain
        finished = CatalogEntry(
            working.row._replace(subagents_running=0),
            unseen=True,
            human_token="direct",
            completion_kind="complete",
        )
        sidebar.entries = (finished,)
        await pilot.pause()
        plain = sidebar.render().plain
        assert DELEGATING_MARKER not in plain
        assert COMPLETION_MARKERS["complete"][0] in plain


@pytest.mark.asyncio
async def test_the_paged_footer_head_names_the_live_focus_key() -> None:
    """Q1: the paged ladder's `head_plain` rung is composed from `lead`.

    `lead` was the one branch that skipped substitution (the focused/unfocused
    candidates were substituted after composition, but `head_plain` is
    `f"{position} · {lead}"` built later), so after remapping `focus_sidebar`
    the paged footer still advertised `f9 focus`. Substituting `lead` at its
    definition covers every rung, including this one.
    """
    entries = [_plain(str(index)) for index in range(120)]
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, entries, total=4)
        footer = sidebar.render().plain.splitlines()[-1]
        assert "f9 focus" in footer, footer
        assert "1–" in footer or "120" in footer, footer

        app._apply_keymap({"keymap.focus_sidebar": "f11"}, announce=False)
        await pilot.pause()
        painted = sidebar.render().plain.splitlines()[-1]
        assert "f11 focus" in painted, painted
        assert "f9 focus" not in painted, painted


def _swap_keymap() -> dict[str, str]:
    return {"keymap.toggle_sidebar": "f9", "keymap.focus_sidebar": "ctrl+b"}


@pytest.mark.asyncio
async def test_the_footer_survives_swaps_chains_and_pins_in_one_pass() -> None:
    """M1: the lead was live-substituted and then substituted AGAIN inside the
    composed rungs, so a swap came back unchanged and a chain was rewritten
    twice. These are the reviewer's three repros on one mounted footer, plus the
    paged ladder and its chip variant — every rung the sidebar can pick.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, [_plain("a", active=True)])
        footer = sidebar.render().plain.splitlines()[-1]
        assert "f9 focus" in footer and "ctrl+b hide" in footer, footer

        # Swap: each key must follow its OWN action to the other's old spelling.
        app._apply_keymap(_swap_keymap(), announce=False)
        await pilot.pause()
        swapped = sidebar.render().plain.splitlines()[-1]
        assert "ctrl+b focus" in swapped and "f9 hide" in swapped, swapped

        # Chain: a live value that is another shipped chord is not rewritten.
        app._apply_keymap(
            {"keymap.focus_sidebar": "ctrl+t", "keymap.toggle_todos": "f12"},
            announce=False,
        )
        await pilot.pause()
        chained = sidebar.render().plain.splitlines()[-1]
        assert "ctrl+t focus" in chained, chained
        assert "f12" not in chained, "the inserted chord was rewritten a second time"

        # Pin: `pin` is built from `lead`, so it must not double-apply either.
        app._apply_keymap(
            {"keymap.toggle_pin": "ctrl+x", "keymap.focus_sidebar": "f10"},
            announce=False,
        )
        await pilot.pause()
        pinned = sidebar.render().plain.splitlines()[-1]
        assert "f10 focus" in pinned, pinned
        assert "ctrl+x" not in pinned, "this rung has no pin, so it must not appear"


@pytest.mark.asyncio
async def test_the_paged_footer_head_substitutes_the_lead_exactly_once() -> None:
    """The paged ladder (120 rows) with the subagent chip on every rung.

    `head_plain` and `head_hide` are composed AFTER the lead, so they were the
    rungs the round-1 fix covered; this pins that the single pass over the final
    candidates still reaches them once the chip and the position are in play.
    """
    entries = [_plain(str(index)) for index in range(120)]
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(110, 30)) as pilot:
        await pilot.pause()
        sidebar = await _sidebar_with(pilot, app, entries, total=4)
        footer = sidebar.render().plain.splitlines()[-1]
        assert "f9 focus" in footer, footer

        app._apply_keymap(_swap_keymap(), announce=False)
        await pilot.pause()
        swapped = sidebar.render().plain.splitlines()[-1]
        assert "ctrl+b focus" in swapped, swapped
        assert "f9 focus" not in swapped, swapped


def test_sidebar_calendar_priority_and_independent_facts():
    from datetime import date, datetime
    from datetime import time as clock
    from datetime import timedelta

    from local_operator.session.catalog import entry_for

    now = datetime.combine(date.today(), clock(12))

    def row(sid, days=0, *, human=0, **fields):
        stamp = (now - timedelta(days=days)).timestamp()
        return entry_for(
            SessionRow(sid, stamp, sid, **fields),
            {
                "unseen": True,
                "completion_token": "cron",
                "kind": "complete",
                "human_unread": (
                    {"completion_token": "human", "at_ms": human, "anchor_id": "reply"}
                    if human
                    else None
                ),
            },
        )

    sidebar = SessionSidebar()
    sidebar.set_pins(["pin2", "pin1"])
    sidebar.set_asking({"asks": 3, "pin1": 1})
    sidebar.set_attention_times({"asks": 150}, {"notify": 200})
    entries = [
        row("pin1"),
        row("pin2", 30, human=5, live_state="busy"),
        row("today", live_state="idle"),
        row("yesterday", 1),
        row("week", 6),
        row("older", 7),
        row("busy", human=90, live_state="busy"),
        row("gate", pending="approval"),
        row("child", jobs_running=1),
        row("notify", 20),
        row("asks", 14, pending="ask", pending_queued=True),
        row("reply", human=100),
        row("second", 20, human=300),
    ]
    sidebar.set_entries(entries)
    assert [e.id for e in sidebar.entries] == [
        "gate",
        "asks",
        "pin1",
        "pin2",
        "second",
        "notify",
        "reply",
        "busy",
        "child",
        "today",
        "yesterday",
        "week",
        "older",
    ]
    assert [name for name, e in sidebar._display_rows() if name.startswith("header:")] == [
        "header:needs_you",
        "header:pinned",
        "header:unread",
        "header:running",
        "header:today",
        "header:yesterday",
        "header:week",
        "header:older",
    ]
    sidebar.set_entries([*entries[:-1], row("second", 0, human=300)])
    assert [e.id for e in sidebar.entries[:3]] == ["gate", "asks", "pin1"]
    assert [e.id for e in sidebar.entries[4:7]] == ["second", "notify", "reply"]
    sidebar.set_asking({})
    # Clearing asks drops pin1 back into Pinned and settles asks into Older.
    assert sidebar._section_key(next(e for e in sidebar.entries if e.id == "pin1"))[1] == "pinned"
    settled = next(e for e in sidebar.entries if e.id == "asks")
    assert sidebar._section_key(settled)[1] == "older"
    assert sidebar._asking_mark(settled) is None


@pytest.mark.asyncio
async def test_open_asks_move_running_rows_without_changing_the_work_or_reply_marks():
    from local_operator.tui.terminal_title import SPINNER_FRAMES
    from local_operator.tui.widgets.ask_queue import ASK_MARKER

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(110, 35)) as pilot:
        await pilot.pause()
        busy = _plain("busy", active=True, name="Working")
        gate = CatalogEntry(SessionRow("gate", 1, "Decision", pending="approval"))
        reply = replace(_plain("reply", name="New reply"), human_token="direct", human_at_ms=900)
        sidebar = await _sidebar_with(pilot, app, [busy, reply, gate])
        sidebar.set_attention_times({"busy": 200, "gate": 300}, {})

        for count in (0, 2, 1, 0):
            sidebar.set_asking({"busy": count, "gate": 1})
            lines = sidebar.render().plain.splitlines()
            expected = ["gate", "busy", "reply"] if count else ["gate", "reply", "busy"]
            assert [e.id for e in sidebar.entries] == expected
            assert _section_of_line(lines, "Working") == ("Needs you" if count else "Running")
            assert _section_of_line(lines, "Decision") == "Needs you"
            assert _section_of_line(lines, "New reply") == "Unread"
            working = next(line for line in lines if "Working" in line)
            assert working[_ROW_MARK_COLUMN] in SPINNER_FRAMES
            if count:
                assert f"{count}{ASK_MARKER}" in working
            else:
                assert ASK_MARKER not in working
            assert any("! Decision" in line for line in lines)
            assert any("New reply •" in line for line in lines)


@pytest.mark.asyncio
async def test_ambient_success_never_paints_a_tick_or_displaces_a_retained_failure():
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        now = time.time()
        ambient = CatalogEntry(
            SessionRow("auto", now, "Ambient"), unseen=True, completion_kind="complete"
        )
        error = CatalogEntry(
            SessionRow("failed", now, "Direct failure"),
            unseen=True,
            completion_kind="complete",
            human_kind="error",
            human_token="retained",
            human_at_ms=100,
        )
        busy = CatalogEntry(
            SessionRow("busy", now, "Busy", live_state="busy"),
            unseen=True,
            completion_kind="complete",
            human_kind="error",
            human_token="retained",
            human_at_ms=100,
        )
        sidebar = await _sidebar_with(pilot, app, [ambient, error, busy], pins=("auto",))
        lines = sidebar.render().plain.splitlines()
        assert "✓" not in "".join(lines)
        assert "•" not in next(line for line in lines if "Ambient" in line)
        assert "✗" in next(line for line in lines if "Direct failure" in line)
        assert "•" in next(line for line in lines if "Busy" in line)
        assert "Unseen error" in (sidebar._describe(error) or "")
        assert "Unseen completion" not in (sidebar._describe(ambient) or "")


@pytest.mark.asyncio
async def test_needs_you_four_lanes_pinned_elevation_and_marks():
    """All four Needs-you lanes order by (lane, -event_ms, id), elevate pinned rows
    while keeping `★` in Col 0-1, keep passive unread pinned rows in Pinned,
    and render `▴` (Col 4 or trailing when busy) in `chip-warning`."""
    from local_operator.tui.terminal_title import SPINNER_FRAMES
    from local_operator.tui.widgets.ask_queue import ASK_MARKER
    from local_operator.tui.widgets.session_picker import (
        HIGH_NOTIFY_MARKER,
        WEDGED_MARKER,
    )

    assert cell_len(HIGH_NOTIFY_MARKER) == 1

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        now = time.time()
        gate = CatalogEntry(SessionRow("gate1", now - 600, "Gate row", pending="approval"))
        ask_pinned = CatalogEntry(SessionRow("askpin", now - 500, "Pinned ask"))
        urgent_idle = CatalogEntry(SessionRow("urg1", now - 400, "Urgent idle"))
        urgent_busy = CatalogEntry(SessionRow("urg2", now - 300, "Urgent busy", live_state="busy"))
        wedged = CatalogEntry(SessionRow("wedg1", now - 200, "Wedged row", live_state="wedged"))
        err_row = CatalogEntry(
            SessionRow("err1", now - 100, "Error row"),
            unseen=True,
            completion_kind="error",
            human_token="tok-err",
            human_kind="error",
            human_at_ms=500,
        )
        pinned_passive = CatalogEntry(
            SessionRow("pinpass", now - 50, "Pinned passive"),
            unseen=True,
            completion_kind="complete",
            human_token="tok-ok",
            human_kind="complete",
            human_at_ms=600,
        )
        passive_unread = CatalogEntry(
            SessionRow("unr1", now - 40, "Passive reply"),
            unseen=True,
            completion_kind="complete",
            human_token="tok-u",
            human_kind="complete",
            human_at_ms=700,
        )
        sidebar = await _sidebar_with(
            pilot,
            app,
            [
                passive_unread,
                pinned_passive,
                err_row,
                wedged,
                urgent_busy,
                urgent_idle,
                ask_pinned,
                gate,
            ],
            pins=("askpin", "pinpass"),
        )
        sidebar.set_asking({"askpin": 2})
        sidebar.set_attention_times(
            {"askpin": 400},
            {"urg1": 900, "urg2": 800},
            {"urg1": 900, "urg2": 800},
        )
        await pilot.pause()

        # Order: Lane 0 (gate1), Lane 1 (askpin), Lane 2 (urg1 @ 900, urg2 @ 800),
        # Lane 3 (err1), then Pinned (pinpass), Unread (unr1), Running (wedg1).
        ids = [e.id for e in sidebar.entries]
        assert ids == ["gate1", "askpin", "urg1", "urg2", "err1", "pinpass", "unr1", "wedg1"]

        rendered = sidebar.render()
        lines = rendered.plain.splitlines()
        assert lines[0].strip() == "Needs you"
        # `Needs you` heading uses the same muted style as other section headers (no count).
        from local_operator.tui import theme as theme_mod

        first_line_spans = [
            span for span in rendered.spans if span.start < len(lines[0]) and span.end > 0
        ]
        assert first_line_spans
        assert all(span.style == theme_mod.semantic_color("muted") for span in first_line_spans)
        assert _section_of_line(lines, "Gate row") == "Needs you"
        assert _section_of_line(lines, "Pinned ask") == "Needs you"
        assert _section_of_line(lines, "Urgent idle") == "Needs you"
        assert _section_of_line(lines, "Urgent busy") == "Needs you"
        assert _section_of_line(lines, "Error row") == "Needs you"
        assert _section_of_line(lines, "Pinned passive") == "★ Pinned"
        assert _section_of_line(lines, "Passive reply") == "Unread"
        assert _section_of_line(lines, "Wedged row") == "Running"
        wedged_line = next(line for line in lines if "Wedged row" in line)
        assert wedged_line[_ROW_MARK_COLUMN] == WEDGED_MARKER

        # Elevated pinned row keeps ★ in Col 0 and `?2` in Needs you.
        pin_ask_line = next(line for line in lines if "Pinned ask" in line)
        assert pin_ask_line[0] == PIN_MARK
        assert pin_ask_line[_ROW_MARK_COLUMN] == ASK_MARKER
        # Idle urgent row places ▴ in Col 4; busy urgent row keeps spinner in Col 4 + trailing ▴.
        urg_idle_line = next(line for line in lines if "Urgent idle" in line)
        assert urg_idle_line[_ROW_MARK_COLUMN] == HIGH_NOTIFY_MARKER
        urg_busy_line = next(line for line in lines if "Urgent busy" in line)
        assert urg_busy_line[_ROW_MARK_COLUMN] in SPINNER_FRAMES
        assert f" {HIGH_NOTIFY_MARKER}" in urg_busy_line

        # Clearing ask drops askpin back to ★ Pinned.
        sidebar.set_asking({})
        await pilot.pause()
        lines_after = sidebar.render().plain.splitlines()
        assert lines_after[0].strip() == "Needs you"
        assert _section_of_line(lines_after, "Pinned ask") == "★ Pinned"


@pytest.mark.asyncio
async def test_needs_you_header_narrow_truncation_and_age_shedding_and_pinned_overflow():
    """Needs-you heading truncates cleanly on narrow widths without a count,
    drops age before shedding Needs-you marks when `title_width < 10`, and
    places pinned overflow directly after Pinned (`_RANK_PINNED = 1`), never
    under Needs you."""
    from local_operator.tui.widgets.session_picker import HIGH_NOTIFY_MARKER

    app = OperatorApp(lambda: _factory(FakeSession()))
    # Height=18 lets Needs you + some Pinned rows fit while overflowing remaining pins.
    async with app.run_test(size=(80, 18)) as pilot:
        await pilot.pause()
        now = time.time()
        entries = [
            CatalogEntry(
                SessionRow("gate0", now - 120, "Very long urgent title", live_state="busy")
            ),
            *(CatalogEntry(SessionRow(f"p{i}", now - 300 - i, f"Pinned {i}")) for i in range(10)),
        ]
        sidebar = await _sidebar_with(pilot, app, entries, pins=[f"p{i}" for i in range(10)])
        sidebar.set_attention_times({}, {"gate0": 1000}, {"gate0": 1000})
        await pilot.pause()

        # Pinned overflow note sits AFTER pinned entries, never inside Needs you.
        display = sidebar._display_rows()
        overflow_idx = next(
            i for i, (kind, _e) in enumerate(display) if kind == "note:pinned-overflow"
        )
        pinned_header_idx = next(
            i for i, (kind, _e) in enumerate(display) if kind == "header:pinned"
        )
        assert overflow_idx > pinned_header_idx

        # Narrow width (6 cols): Needs-you heading truncates cleanly with `…` (no count);
        # at width=28 age would normally render, but title_width < 10 drops age on Needs you.
        from textual.geometry import Size

        with patch.object(SessionSidebar, "size", property(lambda _self: Size(6, 18))):
            narrow_lines = sidebar.render().plain.splitlines()
        assert narrow_lines[0].startswith("Needs"), repr(narrow_lines[0])
        assert "…" in narrow_lines[0], repr(narrow_lines[0])
        assert "·" not in narrow_lines[0], repr(narrow_lines[0])
        assert cell_len(narrow_lines[0]) == 6

        sidebar.set_asking({"gate0": 2})
        with patch.object(SessionSidebar, "size", property(lambda _self: Size(28, 18))):
            tight_lines = sidebar.render().plain.splitlines()
        row = next(line for line in tight_lines if "Very" in line)
        assert HIGH_NOTIFY_MARKER in row
        assert "2?" in row
        assert "2m" not in row, repr(row)


@pytest.mark.asyncio
async def test_unreachable_remote_rows_stay_out_of_needs_you_while_reachable_elevate():
    """Unreachable remote rows cannot be acted on and stay out of `Needs you`
    (matching Mobile Web `session-sections.ts`), while reachable remote rows
    with blocking gates or queued asks still elevate."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        now = time.time()
        dead_gate = CatalogEntry(
            SessionRow(
                "r-dead-gate",
                now - 100,
                "Dead remote gate",
                pending="approval",
                locality="remote",
                owner_device="dev-a",
                owner_device_name="mac-a",
                reachable=False,
            )
        )
        dead_ask = CatalogEntry(
            SessionRow(
                "r-dead-ask",
                now - 90,
                "Dead remote ask",
                pending_queued=True,
                locality="remote",
                owner_device="dev-a",
                owner_device_name="mac-a",
                reachable=False,
            )
        )
        dead_wedged = CatalogEntry(
            SessionRow(
                "r-dead-wedged",
                now - 80,
                "Dead remote wedged",
                live_state="wedged",
                locality="remote",
                owner_device="dev-a",
                owner_device_name="mac-a",
                reachable=False,
            )
        )
        live_gate = CatalogEntry(
            SessionRow(
                "r-live-gate",
                now - 70,
                "Live remote gate",
                pending="approval",
                locality="remote",
                owner_device="dev-b",
                owner_device_name="mac-b",
                reachable=True,
            )
        )
        live_ask = CatalogEntry(
            SessionRow(
                "r-live-ask",
                now - 60,
                "Live remote ask",
                pending_queued=True,
                locality="remote",
                owner_device="dev-b",
                owner_device_name="mac-b",
                reachable=True,
            )
        )
        sidebar = await _sidebar_with(
            pilot,
            app,
            [dead_gate, dead_ask, dead_wedged, live_gate, live_ask],
        )
        await pilot.pause()

        lines = sidebar.render().plain.splitlines()
        assert lines[0].strip() == "Needs you"
        assert _section_of_line(lines, "Live remote gate") == "Needs you"
        assert _section_of_line(lines, "Live remote ask") == "Needs you"
        assert _section_of_line(lines, "Dead remote gate") != "Needs you"
        assert _section_of_line(lines, "Dead remote ask") != "Needs you"
        assert _section_of_line(lines, "Dead remote wedged") != "Needs you"


@pytest.mark.asyncio
async def test_needs_you_pushing_all_pinned_off_page_inserts_blank_above_pinned_overflow():
    """When `Needs you` fills the page and pushes all `★ Pinned` rows off-page,
    a blank separator sits between the last `Needs you` row and
    `note:pinned-overflow`, and height accounting never clips the footer."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(80, 16)) as pilot:
        await pilot.pause()
        now = time.time()
        entries = [
            *(
                CatalogEntry(SessionRow(f"g{i}", now - 100 - i, f"Gate {i}", pending="approval"))
                for i in range(8)
            ),
            *(CatalogEntry(SessionRow(f"p{i}", now - 300 - i, f"Pinned {i}")) for i in range(3)),
        ]
        sidebar = await _sidebar_with(pilot, app, entries, pins=["p0", "p1", "p2"])
        await pilot.pause()

        display = sidebar._display_rows()
        assert not any(kind == "header:pinned" for kind, _e in display)
        overflow_idx = next(
            i for i, (kind, _e) in enumerate(display) if kind == "note:pinned-overflow"
        )
        assert overflow_idx >= 2
        assert display[overflow_idx - 1][0] == "blank"
        assert display[overflow_idx - 2][0] == "entry"

        rendered_lines = sidebar.render().plain.splitlines()
        assert len(rendered_lines) <= sidebar.size.height
        assert "+3 more pinned" in rendered_lines[-2] or any(
            "+3 more pinned" in line for line in rendered_lines
        )


@pytest.mark.asyncio
async def test_wedged_sessions_stay_in_running_or_pinned_not_needs_you():
    """Wedged runtimes (stale health check) stay in `Running` (unpinned) or
    `★ Pinned` (pinned) with their `≈` mark even with a stale unread error or
    stale pending gate, while an independent open queued ask still enters
    `Needs you` Lane 1."""
    from local_operator.tui.widgets.session_picker import WEDGED_MARKER

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        now = time.time()
        unpinned_wedged = CatalogEntry(
            SessionRow("w-run", now - 400, "Unpinned wedged", live_state="wedged")
        )
        pinned_wedged = CatalogEntry(
            SessionRow("w-pin", now - 300, "Pinned wedged", live_state="wedged")
        )
        wedged_err = CatalogEntry(
            SessionRow("w-err", now - 200, "Wedged with error", live_state="wedged"),
            unseen=True,
            completion_kind="error",
            human_token="tok-w-err",
            human_kind="error",
            human_at_ms=900,
        )
        wedged_gate = CatalogEntry(
            SessionRow(
                "w-gate",
                now - 150,
                "Wedged with gate",
                live_state="wedged",
                pending="approval",
            )
        )
        wedged_ask = CatalogEntry(
            SessionRow("w-ask", now - 100, "Wedged with ask", live_state="wedged")
        )
        sidebar = await _sidebar_with(
            pilot,
            app,
            [unpinned_wedged, pinned_wedged, wedged_err, wedged_gate, wedged_ask],
            pins=("w-pin",),
        )
        sidebar.set_asking({"w-ask": 2})
        sidebar.set_attention_times({"w-ask": 500}, {}, {})
        await pilot.pause()

        lines = sidebar.render().plain.splitlines()
        assert lines[0].strip() == "Needs you"
        assert _section_of_line(lines, "Wedged with ask") == "Needs you"
        assert _section_of_line(lines, "Pinned wedged") == "★ Pinned"
        assert _section_of_line(lines, "Unpinned wedged") == "Running"
        assert _section_of_line(lines, "Wedged with error") == "Running"
        assert _section_of_line(lines, "Wedged with gate") == "Running"

        assert sidebar._needs_you_lane(unpinned_wedged) is None
        assert sidebar._needs_you_lane(pinned_wedged) is None
        assert sidebar._needs_you_lane(wedged_err) is None
        assert sidebar._needs_you_lane(wedged_gate) is None
        assert sidebar._needs_you_lane(wedged_ask) == 1

        # All wedged rows preserve their `≈` mark; pinned wedged keeps `★`.
        for title in ("Unpinned wedged", "Pinned wedged", "Wedged with error", "Wedged with gate"):
            line = next(row for row in lines if title in row)
            assert line[_ROW_MARK_COLUMN] == WEDGED_MARKER, repr(line)
        pin_line = next(row for row in lines if "Pinned wedged" in row)
        assert pin_line[0] == PIN_MARK
        ask_line = next(row for row in lines if "Wedged with ask" in row)
        assert ask_line[_ROW_MARK_COLUMN] == WEDGED_MARKER
        assert "2?" in ask_line
