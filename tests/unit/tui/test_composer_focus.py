"""The composer is where the keyboard lives: every dock cell hands focus back.

Two things are guarded here, and they are the two halves of one report — "when
you click on a tool call and click back to the text input it doesn't appear
focused in style".

The first is the dead frame. Textual routes a click to focus by walking UP from
the widget under the pointer (``Screen.get_focusable_widget_at``,
``screen.py:709-712``); ``#input-dock`` and ``#input-shell`` were plain
containers, so the walk ran off the top and returned ``None`` — and Textual does
NOT blur on that path, it only does that for ``NoWidget``. The click vanished
without a trace. Measured at 120x40 settled, dock and shell both
``Region(x=1, y=34, w=118, h=5)`` with the editor body at
``Region(x=4, y=35, w=114, h=1)``: clicking ``x = dock.region.x + 2`` on EVERY
dock row left focus on the ToolCard. Rows that focused the editor: none. The
chevron — the app's own "you are focused" affordance — was itself a dead cell,
so the user clicked the exact glyph that means "focused" and got nothing.

The second is :meth:`OperatorApp._focus_is_claimed`, the predicate the later
focus work is built on. It answers "does some surface have a legitimate claim on
the keyboard", and every state below is opened through its REAL path rather than
by setting the attribute — a predicate tested against hand-set attributes is a
test of the attributes.

THE COORDINATE RULE, and it is not optional: every click offset is derived from
``shell.region``/``editor.region`` AT TEST TIME. Boot and settled layouts differ
(boot dock ``Region(x=1, y=29, w=118, h=10)`` against settled
``Region(x=1, y=34, w=118, h=5)``), so a hardcoded coordinate is wrong in one of
them. And ``Pilot.click`` bounds-checks against ``screen.size.region``, not
``screen.region`` (``pilot.py:440-443``) — at 120x40 those are
``Region(0,0,118,38)`` and ``Region(0,0,120,40)``. The shell's own
``region.bottom`` is 39, so its bottom two rows raise ``OutOfBounds`` at every
size checked (120x40, 100x30, 80x24). There is deliberately no "bottom pad"
click site below.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest
from textual import events
from textual.app import ComposeResult
from textual.screen import ModalScreen
from textual.widgets import Static
from textual.widgets.text_area import Selection

from local_operator.config import ConfigManager
from local_operator.paths import config_dir
from local_operator.resume import SessionRow
from local_operator.session.catalog import CatalogEntry
from local_operator.tui.app import COMPOSER_FOCUSED_CLASS, OperatorApp
from local_operator.tui.widgets.editor import Editor
from local_operator.tui.widgets.session_sidebar import PIN_CELL_WIDTH
from local_operator.tui.widgets.tool_card import ToolCard
from local_operator.tui.widgets.welcome import WelcomeView

from .conftest import caret_cells, composer_cells
from .test_app_pilot import FakeSession, _factory


class _Overlay(ModalScreen[None]):
    """Stands in for whatever modal route pushed a Screen over the composer."""

    def compose(self) -> ComposeResult:
        yield Static("on top")


def _app(**kwargs: Any) -> OperatorApp:
    return OperatorApp(lambda: _factory(FakeSession()), **kwargs)


async def _boot(pilot: Any, app: OperatorApp) -> None:
    """Pause until the session is attached — the app is not usable before that."""
    for _ in range(40):
        await pilot.pause()
        if app._session is not None:
            return


async def _settle_boot(pilot: Any, ticks: int = 24) -> None:
    """Pause until the BOOT composition stops moving.

    Copied in shape from ``test_boot_layout._settle``: the splash's poll timer
    lands the model label a fraction of a second in and the block can change
    height with it, so a fixed pause count races the geometry this file derives
    every click from.
    """
    welcome = pilot.app.query_one(WelcomeView)
    dock = pilot.app.query_one("#input-dock")
    previous: tuple[bool, Any] | None = None
    for _ in range(ticks):
        await pilot.pause()
        current = (dock.has_class("-boot-gap"), dock.styles.padding.bottom)
        if welcome._timer is None and current == previous:
            break
        previous = current
    await pilot.pause()


async def _settled_with_a_card(pilot: Any, app: OperatorApp) -> ToolCard:
    """The SETTLED layout with one tool card in the ledger, and the card focused.

    Appending a block dismisses the splash, which is what puts the dock in the
    full-width settled geometry the report describes. The card is the thing that
    took focus off the composer in the user's session.
    """
    await _boot(pilot, app)
    app.query_one(Editor).focus()
    await pilot.pause()
    app._append_block(ToolCard("t1", "bash", {"command": "ls"}))
    await pilot.pause()
    await pilot.pause()
    card = next(iter(app.query(ToolCard).results()))
    card.focus()
    await pilot.pause()
    assert app.focused is card, "premise: the card holds focus before the click"
    return card


def _clamped(app: OperatorApp, offset: tuple[int, int]) -> tuple[int, int]:
    """Keep a derived offset inside what ``Pilot.click`` will accept.

    ``screen.size.region`` is two cells smaller per axis than ``screen.region``,
    and the shell's last rows fall in that gap.
    """
    x, y = offset
    bounds = app.screen.size.region
    return (min(x, bounds.width - 1), min(y, bounds.height - 1))


@pytest.mark.asyncio
async def test_clicking_the_shell_padding_returns_focus_to_the_composer() -> None:
    """The reported defect, in one click: padding is part of the input.

    Fails on ``origin/main`` — the click is swallowed and focus stays on the
    card. This is the fail-first guard for the whole slice.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        card = await _settled_with_a_card(pilot, app)
        dock = app.query_one("#input-dock")
        shell = app.query_one("#input-shell")
        editor = app.query_one(Editor)

        await pilot.click(
            offset=_clamped(app, (shell.region.x + shell.region.width // 2, shell.region.y))
        )
        await pilot.pause()

        assert app.focused is editor, f"the click landed on nothing: {app.focused!r}"
        assert app.focused is not card
        assert dock.has_class(COMPOSER_FOCUSED_CLASS), "the chevron is still dark"


#: The four dock cells a user can actually reach with a mouse, named. The bottom
#: pad is absent on purpose: it is out of ``Pilot.click``'s bounds at every size
#: (see the module docstring), not because it is expected to be dead.
DEAD_CELLS = [
    ("top-pad", lambda r: (r.x + r.width // 2, r.y)),
    ("left-of-chevron", lambda r: (r.x, r.y + 1)),
    ("chevron", lambda r: (r.x + 1, r.y + 1)),
    ("band-row", lambda r: (r.x + 5, r.y + 2)),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("name,site", DEAD_CELLS, ids=[n for n, _ in DEAD_CELLS])
async def test_every_dead_cell_of_the_dock_returns_focus(name: str, site: Any) -> None:
    """All four reachable dock cells, not just the padding.

    The chevron case is the one the user reported: the affordance that says
    "focused" has to be clickable, and it was a dead cell.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _settled_with_a_card(pilot, app)
        dock = app.query_one("#input-dock")
        editor = app.query_one(Editor)

        # Re-derived here rather than hoisted: focusing the card can move the
        # layout, and a stale region is a hardcoded coordinate by another name.
        await pilot.click(offset=_clamped(app, site(app.query_one("#input-shell").region)))
        await pilot.pause()

        assert app.focused is editor, f"{name} is still dead: {app.focused!r}"
        assert dock.has_class(COMPOSER_FOCUSED_CLASS)


@pytest.mark.asyncio
async def test_a_dock_click_does_not_move_the_caret() -> None:
    """Focus comes back; the caret stays where the user left it.

    A click on padding means "put me back in the input", not "put the caret at
    this coordinate" — there is no document position a padding cell maps to, and
    guessing one would cost the user the place they were editing.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one(Editor)
        editor.focus()
        await pilot.pause()
        editor.load_text("hello world")
        editor.selection = Selection((0, 5), (0, 5))
        await pilot.pause()
        before = caret_cells(composer_cells(app))

        await _settled_with_a_card(pilot, app)
        shell = app.query_one("#input-shell")
        await pilot.click(
            offset=_clamped(app, (shell.region.x + shell.region.width // 2, shell.region.y))
        )
        await pilot.pause()

        assert app.focused is editor
        assert editor.text == "hello world", "the draft did not survive the click"
        assert editor.selection == Selection((0, 5), (0, 5))
        # And the frame agrees: the caret is drawn on the same cell it was.
        assert caret_cells(composer_cells(app)) == before


@pytest.mark.asyncio
async def test_a_dock_click_is_refused_while_the_composer_is_read_only() -> None:
    """The subagent page's whole argument is that the dock is not where you are.

    ``_set_composer_read_only`` drops ``can_focus`` so nothing lands a caret in
    a field that refuses every key; the handler guards on it, so the click is a
    no-op rather than a caret on an inert field.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        card = await _settled_with_a_card(pilot, app)
        editor = app.query_one(Editor)
        app._set_composer_read_only(True)
        await pilot.pause()
        assert not editor.can_focus, "premise: read-only drops can_focus"

        shell = app.query_one("#input-shell")
        await pilot.click(
            offset=_clamped(app, (shell.region.x + shell.region.width // 2, shell.region.y))
        )
        await pilot.pause()

        assert app.focused is card, f"the click stole focus onto an inert field: {app.focused!r}"
        assert not editor.can_focus


@pytest.mark.asyncio
async def test_clicking_the_editor_body_still_places_the_caret() -> None:
    """The forwarding handler must not steal the editor's own mouse work.

    ``Click`` bubbles, so this handler runs AFTER ``Editor._on_mouse_down``/
    ``_on_click`` (``editor.py:4391/4438``) for a body click. It finds
    ``has_focus`` already true and does nothing — which is why it must not call
    ``event.stop()`` either.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _settled_with_a_card(pilot, app)
        editor = app.query_one(Editor)
        editor.focus()
        await pilot.pause()
        editor.load_text("hello world")
        await pilot.pause()

        # `content_region`, not `region`: the TextArea reserves a gutter cell, so
        # document column N sits at `content_region.x + N` and deriving from
        # `region.x` lands one column left of where the assertion says.
        body = editor.content_region
        await pilot.click(offset=_clamped(app, (body.x + 3, body.y)))
        await pilot.pause()

        assert app.focused is editor
        assert editor.selection == Selection((0, 3), (0, 3)), "the click did not place the caret"


# -- `_focus_is_claimed` ----------------------------------------------------


async def _claim_nothing(pilot: Any, app: OperatorApp) -> None:
    """The negative: a resting app with the composer focused claims nothing."""
    app.query_one(Editor).focus()
    await pilot.pause()


async def _claim_approval(pilot: Any, app: OperatorApp) -> None:
    app.run_worker(app.request_tool_approval("bash", "rm -rf /"), thread=False)
    for _ in range(6):
        await pilot.pause()
    assert app._approval is not None, "premise: the approval card is up"


async def _claim_ask(pilot: Any, app: OperatorApp) -> None:
    from local_operator.harness.types import AskOption, AskQuestion

    question = AskQuestion(
        id="stale",
        question="What should happen to the stale rows?",
        options=[
            AskOption(label="Drop them", description="nothing reads the column"),
            AskOption(label="Backfill", description="slower, keeps history"),
        ],
    )
    # Run as a worker rather than a bare task: a local `create_task` handle goes
    # out of scope when this opener returns and the loop may collect the task
    # out from under the picker.
    app.run_worker(app.request_user_choice([question]), thread=False)
    for _ in range(6):
        await pilot.pause()
    assert app._ask_screen is not None, "premise: the ask picker is up"


async def _claim_aside(pilot: Any, app: OperatorApp) -> None:
    """Bare ``/btw`` through the real command dispatch — it opens an empty card."""
    editor = app.query_one(Editor)
    editor.focus()
    await pilot.pause()
    editor.load_text("/btw")
    await pilot.press("enter")
    for _ in range(4):
        await pilot.pause()
    assert app._aside_is_open(), "premise: the aside card is open"


async def _claim_subagent_view(pilot: Any, app: OperatorApp) -> None:
    from .test_band_panels import _fake_jobs, _Job

    # The page resolves the job out of the session's manager, so the ledger has
    # to hold one; `test_app_pilot`'s stub manager has no `get`. Opened through
    # `_open_subagent_view`, which is the callback the band row itself uses
    # (`test_band_panels.py:916`).
    jobs = _fake_jobs(_Job("sub-1", "audit the ingest path"))
    app._session.jobs = jobs  # type: ignore[union-attr]
    app._refresh_band()
    await pilot.pause()
    app._open_subagent_view("sub-1")
    await pilot.pause()
    assert app._subagent_view is not None


async def _claim_org_chart(pilot: Any, app: OperatorApp) -> None:
    app._run_slash_command("/team chart org")
    for _ in range(4):
        await pilot.pause()
    assert app._org_chart_view is not None


async def _claim_settings(pilot: Any, app: OperatorApp) -> None:
    app._open_settings_view()
    for _ in range(4):
        await pilot.pause()
    assert app._settings_view is not None


async def _claim_sidebar(pilot: Any, app: OperatorApp) -> None:
    await pilot.press("f9")
    await pilot.pause()
    assert app._session_sidebar.has_focus, "premise: f9 focused the sidebar"


async def _claim_pushed_screen(pilot: Any, app: OperatorApp) -> None:
    app.push_screen(_Overlay())
    for _ in range(3):
        await pilot.pause()
    assert len(app.screen_stack) > 1


async def _claim_read_only(pilot: Any, app: OperatorApp) -> None:
    app._set_composer_read_only(True)
    await pilot.pause()
    assert not app.query_one(Editor).can_focus


#: Every claimant in the design's Q3 table, plus the negative. Each is opened
#: through the route a user takes, never by assigning the attribute the
#: predicate reads — that would be a test of the assignment.
#:
#: TWO of them answer ``False``, for different reasons. ``resting`` is the
#: negative. ``sidebar-focused`` is the SOFT claim (design round D2): the focused
#: list needs no key to stay usable, so a gesture landing on the composer's own
#: chrome may take the keyboard back from it — while every other claim here
#: would lose keys it needs (a live prompt's answer keys, a pushed screen's, a
#: full-page mode's, and a read-only composer's, which has no caret to type
#: into at all).
CLAIMANTS = [
    ("resting", _claim_nothing, False),
    ("approval", _claim_approval, True),
    ("ask-picker", _claim_ask, True),
    ("aside", _claim_aside, True),
    ("subagent-view", _claim_subagent_view, True),
    ("org-chart", _claim_org_chart, True),
    ("settings", _claim_settings, True),
    ("sidebar-focused-soft", _claim_sidebar, False),
    ("pushed-screen", _claim_pushed_screen, True),
    ("read-only", _claim_read_only, True),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("name,opener,expected", CLAIMANTS, ids=[n for n, _, _ in CLAIMANTS])
async def test_focus_is_claimed_covers_every_overlay(
    name: str, opener: Any, expected: bool, tmp_path: Path
) -> None:
    if name == "approval":
        # A pending card claims focus; an auto-resolved approval cannot.
        ConfigManager(config_dir()).set_config_value("tool_approval_mode", "ask")
    session = FakeSession()
    # `/team chart` resolves against the registry the session carries; the other
    # cases ignore it.
    session.team_registry = _chart_registry()  # type: ignore[attr-defined]
    app = OperatorApp(lambda: _factory(session), provider_controller=_controller(tmp_path))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        assert app._focus_is_claimed() is False, "premise: nothing claims focus on a fresh app"

        await opener(pilot, app)

        assert app._focus_is_claimed() is expected, f"{name} answered wrong"


_ACTIVE_CLEANUP_STACK: contextlib.ExitStack | None = None


@pytest.fixture(autouse=True)
def _close_open_controllers() -> Any:
    global _ACTIVE_CLEANUP_STACK
    with contextlib.ExitStack() as stack:
        previous = _ACTIVE_CLEANUP_STACK
        _ACTIVE_CLEANUP_STACK = stack
        try:
            yield
        finally:
            _ACTIVE_CLEANUP_STACK = previous


def _controller(tmp_path: Path) -> Any:
    """The REAL ProviderController over a throwaway store, as the login tests use."""
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.controller import ProviderController

    auth_store = AuthStore(tmp_path / "auth.db")
    if _ACTIVE_CLEANUP_STACK is not None:
        _ACTIVE_CLEANUP_STACK.callback(auth_store.close)
    try:
        controller = ProviderController(auth_store)
    except Exception:
        if _ACTIVE_CLEANUP_STACK is None:
            auth_store.close()
        raise
    if _ACTIVE_CLEANUP_STACK is not None:
        _ACTIVE_CLEANUP_STACK.callback(controller.close)
    return controller


def _chart_registry() -> Any:
    from local_operator.teams import TeamEditFields, TeamMember

    from .test_team_chart import _registry

    return _registry(
        TeamEditFields(name="org", manager="manager", members=[TeamMember(role="coder")])
    )


@pytest.mark.asyncio
async def test_focus_is_claimed_by_a_live_key_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The login paste prompt, driven through the real ``/login`` flow.

    Separated from the table above because it needs the real provider registry
    and a controller over a throwaway store — a stub standing in for either end
    would be a test of the stub, and this prompt is the one surface where
    stealing focus put an API key into the transcript in plain text.
    """
    from .test_login_key_prompt import _LoginSession, _run_login

    monkeypatch.setattr("webbrowser.open", lambda *a, **k: True)
    session = _LoginSession()
    app = OperatorApp(lambda: _factory(session), provider_controller=_controller(tmp_path))
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        assert app._focus_is_claimed() is False

        await _run_login(pilot, app, "alibaba")
        assert app._key_prompt is not None, "premise: the key prompt is up"

        assert app._focus_is_claimed() is True


@pytest.mark.asyncio
async def test_the_boot_layout_gutter_returns_focus() -> None:
    """The first frame a new user sees has a dead gutter, and it is the widest one.

    On boot the shell is clamped to a centred card (``local_operator.tcss:1078``)
    and the dock spans full width behind it, so every cell of the 18-column
    gutter either side hits ``#input-dock`` directly. Measured at 120x40 on boot:
    dock ``Region(x=1, y=29, w=118, h=10)``, shell ``Region(x=19, y=29, w=82,
    h=5)``.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        await _settle_boot(pilot)
        dock = app.query_one("#input-dock")
        shell = app.query_one("#input-shell")
        editor = app.query_one(Editor)
        assert shell.region.width < dock.region.width, "premise: this IS the boot layout"

        # Inside the dock and outside the card: a cell that exists only here.
        gutter = (dock.region.x + 2, shell.region.y + 2)
        assert not shell.region.contains(*gutter)
        app.query_one("#transcript").focus()
        await pilot.pause()

        await pilot.click(offset=_clamped(app, gutter))
        await pilot.pause()

        assert app.focused is editor, f"the boot gutter is dead: {app.focused!r}"
        assert dock.has_class(COMPOSER_FOCUSED_CLASS)


# -- Esc comes home ---------------------------------------------------------
#
# `action_stop` is the app's one "get me out of here" key, and its docstring is
# explicit that Esc means one thing wherever focus happens to be. Landing back
# in the composer is the rest of that promise: measured before this change, Esc
# from a focused ToolCard left `focused=ToolCard` with `_focus_is_claimed()`
# False — the key that means "stop" left the user stranded in the ledger with
# no way back to the input except the mouse.
#
# The restoration has TWO call sites in `action_stop` and both are tested
# separately below, because the idle path and the live-turn path leave the
# method through different returns and a single test would pass with half the
# fix missing.


def _session_of(app: OperatorApp) -> FakeSession:
    """The attached session, narrowed to the fake these tests actually install.

    ``OperatorApp._session`` is typed ``SessionProtocol | None``, and the two
    attributes these tests read — ``aborts`` and ``streaming`` — are the
    FAKE's recording surface, not part of that protocol. Reading them off the
    protocol type is three pyright errors (``reportAttributeAccessIssue``),
    which is how this file first reached CI red while passing locally in a
    venv with no pyright installed.

    Narrowed once, here, rather than with an inline ``type: ignore`` at each
    call site: every app in this module is built by ``_app()`` from a
    ``FakeSession``, so the cast states a fact the module guarantees instead
    of suppressing a warning six times. ``assert isinstance`` rather than
    ``cast`` so a future factory change fails loudly at the premise rather
    than silently mistyping the rest of the test.
    """
    session = app._session
    assert session is not None, "premise: the session is attached"
    assert isinstance(
        session, FakeSession
    ), f"premise: these tests install a FakeSession, got {type(session).__name__}"
    return session


def _aborts(app: OperatorApp) -> list[str]:
    """The abort reasons the session recorded, for "Esc did not stop the turn"."""
    return _session_of(app).aborts


@pytest.mark.asyncio
async def test_esc_returns_focus_to_the_composer_from_a_tool_card() -> None:
    """The idle path: nothing running, so Esc leaves at the nothing-to-stop return.

    This is the reported defect and the fail-first test for the slice. The case
    measures ``pending=False streaming=False children=0``, so it exits partway
    down ``action_stop`` and never reaches the end of the method — a
    restoration placed only at the tail does not fix it.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        card = await _settled_with_a_card(pilot, app)
        editor = app.query_one(Editor)
        assert app._focus_is_claimed() is False, "premise: nothing legitimately holds the keys"

        await pilot.press("escape")
        await pilot.pause()

        assert app.focused is editor, f"Esc left the user on {type(app.focused).__name__}"
        assert app.focused is not card
        assert app.query_one("#input-dock").has_class(COMPOSER_FOCUSED_CLASS)


@pytest.mark.asyncio
async def test_esc_returns_focus_to_the_composer_after_aborting_a_shell_command() -> None:
    """The bang-mode abort is the same idle path and must come home the same way.

    ``_abort_shell_command`` sits INSIDE the ``if not (pending or streaming or
    children)`` block, one line above the sibling return the slice already
    fixed, and returns on its own when there was a command to stop. So the
    exact case it covers — a ``!`` command in flight, the user reading a tool
    card, one press of Esc — left focus on the card while its sibling two lines
    down restored it.

    Measured before the fix, with a real ``! sleep 30`` in flight and the abort
    branch traced: ``premise focused=ToolCard claimed=False`` ->
    ``_abort_shell_command->True`` -> ``after escape focused=ToolCard``. No
    other branch consumed the press.

    The command is driven through the real keyboard path (``!`` then the text
    then Enter, as ``test_app_pilot`` does) rather than by assigning
    ``_shell_signal``: a restoration tested against hand-set attributes is a
    test of the attributes.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one(Editor)
        editor.focus()
        await pilot.press("!")
        for key in "sleep 30":
            await pilot.press("space" if key == " " else key)
        await pilot.press("enter")
        for _ in range(200):
            await pilot.pause()
            if app._shell_card is not None:
                break
        assert app._shell_card is not None, "premise: a bang-mode command is in flight"

        card = next(iter(app.query(ToolCard).results()))
        card.focus()
        await pilot.pause()
        assert app.focused is card, "premise: the card holds focus before the press"
        assert app._focus_is_claimed() is False, "premise: nothing legitimately holds the keys"
        # Held across the press: `execute_bash` clears `_shell_signal` when it
        # reaps the process, so reading the attribute afterwards races the
        # teardown and answers None on a run that aborted correctly.
        signal = app._shell_signal
        assert signal is not None, "premise: the in-flight command has a signal"

        await pilot.press("escape")
        await pilot.pause()

        assert app.focused is editor, f"Esc left the user on {type(app.focused).__name__}"
        # The abort still happened: coming home is in addition to Esc's
        # meaning, never instead of it.
        assert signal.aborted, "Esc focused and forgot to abort"


@pytest.mark.asyncio
async def test_esc_returns_focus_to_the_composer_during_a_live_turn() -> None:
    """The live-turn path: Esc stops the turn AND comes home.

    Separated from the idle case deliberately. A live turn runs past the
    nothing-to-stop return to the end of ``action_stop``, so this exercises the
    second call site; the two are not interchangeable.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        card = await _settled_with_a_card(pilot, app)
        editor = app.query_one(Editor)
        session = _session_of(app)
        session.streaming = True
        await pilot.pause()
        assert session.is_streaming, "premise: a turn is running"

        await pilot.press("escape")
        await pilot.pause()

        assert app.focused is editor, f"Esc left the user on {type(app.focused).__name__}"
        assert app.focused is not card
        # The stop still happened: coming home is in addition to Esc's meaning,
        # never instead of it.
        assert session.aborts, "Esc stopped focusing and forgot to stop the turn"


@pytest.mark.asyncio
async def test_esc_does_not_steal_focus_from_a_live_prompt(tmp_path: Path) -> None:
    """THE critical negative: a prompt that legitimately holds focus keeps it.

    A multi-select approval is answered by Space and Enter, which the composer
    would swallow, so ``_prompt_wants_the_keyboard`` pulls focus to the card on
    purpose. If Esc's restoration took that focus back, the one question the
    routed keys cannot reach would become unanswerable.

    This is the test that says the restoration is guarded rather than
    unconditional; ``_focus_is_claimed`` is the mechanism and weakening it to
    make something else pass is the failure mode the design exists to avoid.
    """
    from local_operator.harness.types import AskOption, AskQuestion

    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        # MULTI-SELECT specifically, and it has to be this rather than an
        # approval: an approval advertises `y`/`n`/`A`, which the composer
        # routes, so it does not need the caret and does not take it
        # (`_prompt_wants_the_keyboard` measured False for one). A multi-select
        # is answered by Space and Enter, which the composer would swallow, so
        # it is the one surface that pulls focus on purpose — and therefore the
        # only one that can be robbed of it.
        question = AskQuestion(
            id="rows",
            question="Which rows should be dropped?",
            options=[
                AskOption(label="Stale", description="nothing reads them"),
                AskOption(label="Orphaned", description="no parent row"),
            ],
            multi=True,
        )
        app.run_worker(app.request_user_choice([question]), thread=False)
        for _ in range(6):
            await pilot.pause()
        picker = app._ask_screen
        assert picker is not None, "premise: the picker is up"
        assert app._prompt_wants_the_keyboard(
            picker
        ), "premise: a multi-select has no routed keys, so it holds the caret"
        before = app.focused
        assert not isinstance(before, Editor), "premise: the picker took focus, not the composer"

        await pilot.press("escape")
        await pilot.pause()

        # Esc settles the picker (`esc skip`) and returns BEFORE the stop
        # ladder, so the restoration never runs; what matters is that it was
        # the picker's own branch that consumed the key, not a focus grab.
        assert picker.settled, "the picker's own `esc skip` did not consume the press"
        assert not _aborts(app), "Esc aborted the turn instead of skipping"


async def _a_live_multi_select(pilot: Any, app: OperatorApp) -> Any:
    """A live ``multi=True`` question, parked in ``#prompt-host`` and holding focus.

    Multi-select specifically, for the reason
    ``test_esc_does_not_steal_focus_from_a_live_prompt`` gives: an approval
    advertises routed keys and does not need the caret, so a multi-select is
    the only surface that pulls focus on purpose and therefore the only one
    that can be robbed of it.
    """
    from local_operator.harness.types import AskOption, AskQuestion

    question = AskQuestion(
        id="rows",
        question="Which rows should be dropped?",
        options=[
            AskOption(label="Stale", description="nothing reads them"),
            AskOption(label="Orphaned", description="no parent row"),
        ],
        multi=True,
    )
    app.run_worker(app.request_user_choice([question]), thread=False)
    for _ in range(8):
        await pilot.pause()
    picker = app._ask_screen
    assert picker is not None, "premise: the picker is up"
    assert app._focus_is_claimed(), "premise: the predicate says the keyboard is claimed"
    assert not isinstance(app.focused, Editor), "premise: the picker took focus, not the composer"
    return picker


@pytest.mark.asyncio
async def test_a_dock_click_does_not_steal_focus_from_a_live_prompt() -> None:
    """THE click-shaped negative: a question the dock hosts keeps its keyboard.

    Every other negative in this file is keyboard-driven, which is exactly why
    the click route shipped unguarded — the predicate existed and no click path
    consulted it. ``#prompt-host`` is a CHILD of ``#input-dock`` (``app.py``,
    ``compose``), so a ``Click`` on the question BUBBLES into the dock's
    handler. ``ApprovalPrompt.on_click`` calls ``event.stop()``
    (``approval.py``) and is safe; ``AskPicker.on_click`` returns WITHOUT
    stopping when ``_index_at`` misses a row (``ask_picker.py``), so the picker
    alone is exposed and only on the cells that are not option rows.

    Measured before the guard at 120x40, clicking every row of
    ``Region(x=1, y=16, w=118, h=15)``: rows 0-4 and 11-14 — the question text,
    the borders and the footer — left ``focused=Editor``, and the following
    ``space`` landed in the composer (``editor.text == ' '``) with the question
    still unsettled. Nine of fifteen rows took the answer key away from the
    thing being answered.

    The click sites are derived from ``host.region`` at test time, per the
    module's coordinate rule: the prompt host's geometry depends on the
    question's own height and is not a constant.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        picker = await _a_live_multi_select(pilot, app)
        editor = app.query_one(Editor)
        host = app.query_one("#prompt-host")

        # The three non-row cells a reader actually clicks, named and derived.
        # Row 0 is the card's top border, row 1 the question text, and the last
        # row its footer — none of them map to an option, so none of them are
        # stopped by the picker's own handler.
        region = host.region
        sites = [
            ("the top border", (region.x + region.width // 2, region.y)),
            ("the question text", (region.x + 3, region.y + 1)),
            ("the footer", (region.x + 3, region.y + region.height - 1)),
        ]
        for name, site in sites:
            picker.focus()
            await pilot.pause()
            await pilot.click(offset=_clamped(app, site))
            await pilot.pause()

            assert (
                app.focused is not editor
            ), f"clicking {name} of a live question moved the keyboard to the composer"
            assert not picker.settled, f"clicking {name} answered the question"

        # And the consequence the user feels: the answer key still reaches the
        # question rather than the buffer. Asserting on the KEY and not only on
        # `app.focused` is deliberate — focus is the mechanism, "space toggles
        # the row instead of typing a space" is the behaviour being protected.
        picker.focus()
        await pilot.pause()
        await pilot.click(offset=_clamped(app, (region.x + 3, region.y + 1)))
        await pilot.pause()
        await pilot.press("space")
        await pilot.pause()

        assert editor.text == "", f"the answer key landed in the composer: {editor.text!r}"


@pytest.mark.asyncio
async def test_typing_at_the_transcript_does_not_steal_focus_from_a_live_prompt() -> None:
    """The fourth door: a printable key pressed while the TRANSCRIPT holds focus.

    ``TranscriptView.on_key`` forwards a printable key to the composer and
    focuses it, so the user never learns the transcript had focus. That is
    right when nothing else wants the keyboard and wrong while a live question
    does: it moves focus AND replays the key into the buffer, so the keystroke
    lands somewhere the user was not looking.

    Guarded through the same shared helper as the other three routes. Measured
    with a live ``multi=True`` picker and the transcript container focused:
    with ``can_focus`` alone the ``x`` gave ``focused=Editor`` and
    ``editor.text == 'x'``; with the shared guard, focus stays on the
    transcript and the buffer stays empty.

    This is the one door QA's file does not cover, which is why it is asserted
    here rather than left to the gate.
    """
    from local_operator.tui.widgets.transcript import TranscriptView

    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        picker = await _a_live_multi_select(pilot, app)
        editor = app.query_one(Editor)

        view = app.query_one(TranscriptView)
        view.focus()
        await pilot.pause()
        assert app.focused is view, "premise: the transcript container holds focus"
        assert app._focus_is_claimed() is True, "premise: the live picker claims the keyboard"

        await pilot.press("x")
        for _ in range(3):
            await pilot.pause()

        assert app.focused is not editor, "a printable key moved the keyboard to the composer"
        assert editor.text == "", f"the key landed in the composer: {editor.text!r}"
        assert not picker.settled, "the question was answered by a stray key"


@pytest.mark.asyncio
async def test_a_dock_click_still_focuses_the_composer_with_no_prompt_up() -> None:
    """The guard must not cost the MR its own fix.

    The negative above is only worth having if the positive still holds: with
    nothing claiming the keyboard, a click on the dock is still "focus me".
    This is the same gesture as
    ``test_clicking_the_shell_padding_returns_focus_to_the_composer``, asserted
    after the guard so a predicate that answered ``True`` too eagerly fails
    here rather than silently reinstating the dead frame.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        card = await _settled_with_a_card(pilot, app)
        editor = app.query_one(Editor)
        dock = app.query_one("#input-dock")
        assert app._focus_is_claimed() is False, "premise: nothing claims the keyboard"

        shell = app.query_one("#input-shell")
        await pilot.click(
            offset=_clamped(app, (shell.region.x + shell.region.width // 2, shell.region.y))
        )
        await pilot.pause()

        assert app.focused is editor, f"the guard killed the fix: {app.focused!r}"
        assert app.focused is not card
        assert dock.has_class(COMPOSER_FOCUSED_CLASS), "the chevron is still dark"


@pytest.mark.asyncio
async def test_the_sidebars_own_escape_still_owns_the_key() -> None:
    """The sidebar leaves on its OWN binding, and the restoration must not change that.

    ``SessionSidebar`` binds ``escape`` to ``leave``
    (``session_sidebar.py:185``), which returns to the composer itself, so the
    key never reaches ``action_stop`` at all. Measured identically before and
    after this change: focus goes ``SessionSidebar`` -> ``Editor`` either way.

    Written as "the sidebar's binding consumed it" rather than "focus ended on
    the composer", because the composer is where BOTH the sidebar's own exit
    and a wrongly-unguarded restoration would land — an assertion on the
    landing place alone would pass whichever mechanism ran, and would quietly
    stop testing the sidebar the day the binding was removed. The guard itself
    is pinned by the multi-select above, where the two outcomes differ.

    The focused list does NOT claim the keyboard (design round D2, which made
    its claim SOFT), so the premise below asserts that instead of the old
    ``True``. Nothing about this key changes with it: the binding is found
    before any restoration route is consulted.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        await pilot.press("f9")
        await pilot.pause()
        sidebar = app._session_sidebar
        assert sidebar.has_focus, "premise: f9 focused the sidebar"
        assert app._focus_is_claimed() is False, (
            "premise: the focused list's claim is SOFT (design round D2) — it "
            "needs no key to stay usable, so it refuses no composer route"
        )

        await pilot.press("escape")
        await pilot.pause()

        assert not sidebar.has_focus, "the sidebar's own `escape` binding did not fire"
        assert app.focused is app.query_one(Editor)
        # The sidebar's exit is not a stop: the key was consumed on the way.
        assert not _aborts(app), "Esc aborted the turn on the way out of the sidebar"


#: Every overlay, with the real route in and the real route out. Closing is
#: driven through the app's own close method rather than a key, so the assertion
#: is about the close PATH and not about which key happens to reach it.
CLOSE_PATHS = [
    ("aside", _claim_aside, "_close_aside"),
    ("subagent-view", _claim_subagent_view, "_close_subagent_view"),
    ("org-chart", _claim_org_chart, "_close_org_chart_view"),
    ("settings", _claim_settings, "_close_settings_view"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("name,opener,closer", CLOSE_PATHS, ids=[n for n, _, _ in CLOSE_PATHS])
async def test_closing_each_overlay_lands_on_the_composer(
    name: str, opener: Any, closer: str, tmp_path: Path
) -> None:
    """Every mode hands the keyboard back when it goes away."""
    session = FakeSession()
    session.team_registry = _chart_registry()  # type: ignore[attr-defined]
    app = OperatorApp(lambda: _factory(session), provider_controller=_controller(tmp_path))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one(Editor)

        await opener(pilot, app)
        assert app._focus_is_claimed() is True, f"premise: {name} is open"

        assert getattr(app, closer)() is True, f"{name} reported it was not open"
        for _ in range(4):
            await pilot.pause()

        assert app.focused is editor, f"{name} closed onto {type(app.focused).__name__}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,opener,closer,attr",
    [
        ("org-chart", _claim_org_chart, "_close_org_chart_view", "_org_chart_focus_restore"),
        ("settings", _claim_settings, "_close_settings_view", "_settings_focus_restore"),
    ],
    ids=["org-chart", "settings"],
)
async def test_closing_an_overlay_whose_restore_target_is_gone_lands_on_the_composer(
    name: str, opener: Any, closer: str, attr: str, tmp_path: Path
) -> None:
    """The stale-restore hole, and it was a real one rather than a theoretical one.

    Both paths restored with ``(restore or self._editor()).focus()`` inside a
    ``try/except Exception: pass``. Neither guard fired for a widget that was
    REMOVED while the mode was up: it is not ``None``, so ``or`` does not
    reach the editor, and ``.focus()`` on a detached widget is a silent NO-OP
    rather than a raise, so the ``except`` caught nothing. Measured on a stale
    card: ``is_attached=False display=False``, ``.focus()`` raised nothing and
    left focus exactly where it was.

    That silence is why this test is written against the restore target rather
    than against an exception — a test asserting "no raise" passes either way
    and guards nothing.
    """
    session = FakeSession()
    session.team_registry = _chart_registry()  # type: ignore[attr-defined]
    app = OperatorApp(lambda: _factory(session), provider_controller=_controller(tmp_path))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one(Editor)
        app._append_block(ToolCard("t1", "bash", {"command": "ls"}))
        await pilot.pause()
        card = next(iter(app.query(ToolCard).results()))
        card.focus()
        await pilot.pause()

        await opener(pilot, app)
        # The mode is up and the card is what it would restore to. Set through
        # the attribute the close path actually reads, then take the widget away
        # underneath it — the state a `/clear` or a session swap produces.
        setattr(app, attr, card)
        card.remove()
        await pilot.pause()
        assert not card.is_attached, "premise: the restore target is stale"

        assert getattr(app, closer)() is True
        for _ in range(4):
            await pilot.pause()

        assert app.focused is editor, (
            f"{name} restored to a detached widget and left focus on "
            f"{type(app.focused).__name__}"
        )


@pytest.mark.asyncio
async def test_esc_still_closes_each_overlay_before_it_means_stop() -> None:
    """Regression guard on the ladder's ordering: the restoration did not jump the queue.

    Each of these surfaces advertises Esc as its own exit, so the FIRST press
    must be consumed by the surface and not by the stop below it. The
    restoration is placed after every one of these branches for exactly this
    reason.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)

        # The aside: its footer says `esc close`, and it is holding the user's
        # main draft hostage until the key is honoured.
        await _claim_aside(pilot, app)
        await pilot.press("escape")
        for _ in range(4):
            await pilot.pause()
        assert not app._aside_is_open(), "the aside did not take the first press"
        assert not _aborts(app), "Esc aborted the turn while the aside was up"

        # The subagent page: leaving is the one thing its own hint promises.
        await _claim_subagent_view(pilot, app)
        await pilot.press("escape")
        for _ in range(4):
            await pilot.pause()
        assert app._subagent_view is None, "the subagent page did not take the first press"
        assert not _aborts(app), "Esc aborted the turn while the page was up"

        # The ask picker: `esc skip` is a real answer to a question the agent
        # asked, not an abort of the turn.
        await _claim_ask(pilot, app)
        await pilot.press("escape")
        for _ in range(4):
            await pilot.pause()
        assert app._ask_screen is None or app._ask_screen.settled, "the picker ignored esc"
        assert not _aborts(app), "Esc aborted the turn instead of skipping"


@pytest.mark.asyncio
async def test_the_composer_is_focused_after_any_ordinary_gesture() -> None:
    """The cross-slice integration test: click anywhere sane and the composer has the keys.

    Slice A made the dock's dead cells clickable, Slice B made the transcript
    hand focus back, and this slice made Esc come home. They meet at exactly one
    place — a click on blank transcript — and the point of this test is that the
    three compose into one rule rather than three special cases.

    A focused row is the deliberate exception: clicking a card focuses it, which
    is what click-to-expand is for. Everything else lands on the composer.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        card = await _settled_with_a_card(pilot, app)
        editor = app.query_one(Editor)
        dock = app.query_one("#input-dock")

        def home(gesture: str) -> None:
            assert app.focused is editor, f"after {gesture}: {type(app.focused).__name__}"
            assert dock.has_class(COMPOSER_FOCUSED_CLASS), f"after {gesture}: chevron dark"

        # 1. A click on the card focuses it — the one place focus legitimately
        # leaves the composer, and the premise for every gesture below.
        await pilot.click(card)
        await pilot.pause()
        assert app.focused is card, "premise: clicking a row focuses it"

        # 2. Tab from the row comes back (Slice B).
        await pilot.press("tab")
        await pilot.pause()
        home("tab from a row")

        # 3. The dock padding (Slice A).
        card.focus()
        await pilot.pause()
        shell = app.query_one("#input-shell")
        await pilot.click(
            offset=_clamped(app, (shell.region.x + shell.region.width // 2, shell.region.y))
        )
        await pilot.pause()
        home("a click on the dock padding")

        # 4. The chevron — the affordance that means "focused" (Slice A).
        card.focus()
        await pilot.pause()
        await pilot.click(
            offset=_clamped(
                app,
                (
                    app.query_one("#input-shell").region.x + 1,
                    app.query_one("#input-shell").region.y + 1,
                ),
            )
        )
        await pilot.pause()
        home("a click on the chevron")

        # 5. Esc from a focused row (this slice).
        card.focus()
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        home("escape from a focused row")


# -- an off-frame pointer event never parks the keyboard on nothing ----------
#
# U1, reported as "a click anywhere stops typed text reaching the composer" and
# measured down to its real trigger: not the click, not the encoding, but a
# POINTER EVENT AT A CELL OUTSIDE THE APP'S FRAME. Textual's
# `Screen._forward_event` clears focus for any pointer event with nothing under
# it (`textual/screen.py:1929-1931`) and then forwards nothing, `get_widget_at`
# having already raised — so no handler in this codebase ever saw the event.
# The app was left with `focused=None`: the draft stayed painted, the chevron
# merely dimmed, and every later keystroke was discarded in silence until the
# user clicked back into the composer or pressed Esc.
#
# WHY THE EVENT IS POSTED TO THE SCREEN rather than driven through the pilot: an
# out-of-frame coordinate is precisely what `Pilot._post_mouse_events` rejects
# (`OutOfBounds` against `screen.size.region`, `pilot.py:440-443`), which is why
# the reporter's gesture could not be reproduced by ANY in-frame click site.
# `Screen._forward_event` is the production path either way — `App.on_event`'s
# mouse branch is a bare call to it — so posting the event exercises the same
# code without the pilot's own bounds check. Same shape, and the same reason, as
# `test_transcript_scrollbar_grab.py` (its target column is the frame's last).
#
# Two trigger classes, because the wheel is the one an ordinary hand emits:
# measured pre-fix, `MouseDown`, `MouseScrollDown` and a synthesised SGR click at
# an out-of-frame column all cleared focus, while every in-frame cell tested left
# the composer focused.

#: Column 215 of a 200-wide frame — inside no widget and outside the grid. This
#: is the coordinate the pair of X10 reports in the original report decodes to.
OFF_FRAME = (215, 44)


def _off_frame_event(cls: type[events.MouseEvent], x: int, y: int) -> events.MouseEvent:
    """A pointer event at a cell that is in no widget, as the driver delivers it.

    ``widget`` is ``None`` and the coordinate is set both as the cell and as the
    screen offset, exactly as `Screen._forward_event` receives it from a real
    terminal and from `Pilot._post_mouse_events`.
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_cls", [events.MouseDown, events.MouseScrollDown], ids=["press", "wheel"]
)
async def test_off_frame_pointer_event_leaves_the_composer_focused(
    event_cls: type[events.MouseEvent],
) -> None:
    """The defect: the app must not be left with no widget holding the keyboard.

    BOTH halves are asserted, and the second is the one that matters. The whole
    failure is silent — no exception, no dropped event, just a keystroke that
    goes nowhere — so "a focused widget remains" alone would pass on a repair
    that put the keyboard somewhere else that swallows text. The typed character
    is the assertion that it landed somewhere usable.
    """
    app = _app()
    async with app.run_test(size=(200, 50)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one(Editor)
        editor.focus()
        await pilot.pause()
        await pilot.press("A")
        await pilot.pause()
        assert editor.text == "A", "premise: the composer takes typed text"

        app.screen._forward_event(_off_frame_event(event_cls, *OFF_FRAME))
        for _ in range(3):
            await pilot.pause()

        assert app._focus_is_claimed() is False, "premise: nothing claims the keyboard"
        assert app.focused is not None, "the off-frame event left the app with no focused widget"
        assert app.focused is editor, f"focus landed on {type(app.focused).__name__}"

        await pilot.press("B")
        await pilot.pause()
        assert editor.text == "AB", "the keystroke after the event never reached the composer"


#: The claims an off-frame event can meet while the app is still ON the default
#: screen, with the real route IN and the real route OUT for each. The release
#: route is what makes these tests discriminate instead of restating the code: a
#: test that only asserts "the composer did not take the keyboard" passes on a
#: tree with no repair at all, which is exactly what it did on the base commit
#: (agent review round 1, R-4).
async def _release_aside(pilot: Any, app: OperatorApp) -> None:
    assert app._close_aside() is True, "premise: the aside was open"


async def _release_settings(pilot: Any, app: OperatorApp) -> None:
    assert app._close_settings_view() is True, "premise: the settings page was open"


async def _release_read_only(pilot: Any, app: OperatorApp) -> None:
    app._set_composer_read_only(False)
    await pilot.pause()


CLAIMED_AT_THE_COMPOSER = [
    ("aside", _claim_aside, _release_aside),
    ("settings", _claim_settings, _release_settings),
    ("read-only", _claim_read_only, _release_read_only),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,opener,releaser",
    CLAIMED_AT_THE_COMPOSER,
    ids=[n for n, _, _ in CLAIMED_AT_THE_COMPOSER],
)
async def test_the_restoration_refuses_while_a_surface_claims_the_keyboard(
    name: str, opener: Any, releaser: Any, tmp_path: Path
) -> None:
    """A claim is the only thing refusing, and the second half proves it.

    Every claim is opened and closed through the route a user takes, never by
    assigning the attribute the predicate reads. The refusal is asserted as
    "the composer did NOT take the keyboard", which is a fact about the state —
    so the test also RELEASES the claim and fires the same event again, where the
    composer must now take it. Without that half, a tree with no repair passes
    the first half for free (R-4).
    """
    session = FakeSession()
    session.team_registry = _chart_registry()  # type: ignore[attr-defined]
    app = OperatorApp(lambda: _factory(session), provider_controller=_controller(tmp_path))
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one(Editor)

        await opener(pilot, app)
        assert app._focus_is_claimed() is True, f"premise: {name} claims the keyboard"

        app.screen._forward_event(_off_frame_event(events.MouseDown, *OFF_FRAME))
        for _ in range(3):
            await pilot.pause()
        assert app.focused is not editor, f"{name}: the composer took the keyboard"
        assert not editor.has_focus, f"{name}: the composer ended up focused"

        await releaser(pilot, app)
        for _ in range(3):
            await pilot.pause()
        assert app._focus_is_claimed() is False, f"premise: {name}'s claim was released"

        app.screen._forward_event(_off_frame_event(events.MouseDown, *OFF_FRAME))
        for _ in range(3):
            await pilot.pause()
        assert (
            app.focused is editor
        ), f"{name}: with the claim released the pointer path stopped restoring the keyboard"
        await pilot.press("Z")
        await pilot.pause()
        assert editor.text == "Z", f"{name}: the key after the released claim was lost"


@pytest.mark.asyncio
async def test_a_pushed_screen_keeps_the_off_frame_event_from_the_composer() -> None:
    """A modal overlay: the composer must not take the keyboard behind it.

    The event is forwarded by the OVERLAY screen — a plain ``Screen``, not this
    one — so what answers here is Textual's own screen routing rather than the
    restoration, and that is exactly why the case is worth pinning: it fails if
    the restoration is ever moved somewhere that does not respect a pushed
    screen, which is the shape a "just fix it globally" follow-up would take.

    The second half is the discriminating one (R-4): pop the overlay and the
    same event must restore the composer, which a tree with no repair cannot do.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one(Editor)
        await _claim_pushed_screen(pilot, app)

        app.screen._forward_event(_off_frame_event(events.MouseDown, *OFF_FRAME))
        for _ in range(3):
            await pilot.pause()

        assert app._focus_is_claimed() is True, "premise: the pushed screen claims the keyboard"
        assert app.focused is not editor, "the composer took the keyboard behind a modal"
        # Not `editor.has_focus`: a widget's `has_focus` is a reactive that a
        # pushed screen need not clear, so it is the wrong instrument for "does
        # this widget hold the keyboard". What the user can observe is where the
        # next key goes.
        await pilot.press("B")
        await pilot.pause()
        assert editor.text == "", "a keystroke behind a modal reached the composer"

        app.pop_screen()
        for _ in range(4):
            await pilot.pause()
        app.screen._forward_event(_off_frame_event(events.MouseDown, *OFF_FRAME))
        for _ in range(3):
            await pilot.pause()
        assert app.focused is editor, "the pointer path stopped restoring after the modal closed"


@pytest.mark.asyncio
async def test_the_repair_stands_down_while_the_terminal_is_unfocused() -> None:
    """The one un-focus the repair must not override — and it costs nothing (R-5).

    Textual parks focus when the terminal itself loses it and stashes the widget
    to restore on the next key (``App._watch_app_focus``, which this app
    overrides and documents). An off-frame event arriving while parked must
    leave focus parked — and the keystroke after the return must still land,
    because what Textual stashed is what it restores. The first half is the
    control that makes this a regression test: on a tree with no repair the
    un-parked case never restores, so the premise fails there (R-4's shape).
    """
    app = _app()
    async with app.run_test(size=(200, 50)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one(Editor)
        editor.focus()
        await pilot.pause()

        app.screen._forward_event(_off_frame_event(events.MouseDown, *OFF_FRAME))
        for _ in range(3):
            await pilot.pause()
        assert app.focused is editor, "premise: with the app focused the repair hands it back"

        app.app_focus = False
        for _ in range(3):
            await pilot.pause()
        assert app.focused is None, "premise: Textual's blur park cleared focus"

        app.screen._forward_event(_off_frame_event(events.MouseDown, *OFF_FRAME))
        for _ in range(3):
            await pilot.pause()
        assert app.focused is None, "the repair overrode the parked focus"

        app.app_focus = True
        for _ in range(5):
            await pilot.pause()
        await pilot.press("Z")
        await pilot.pause()
        assert editor.text == "Z", "the parked composer was not restored by Textual"


@pytest.mark.asyncio
async def test_a_deliberate_un_focus_is_not_repaired() -> None:
    """The gate is the CAUSE, not the state — the two shipped tests, pinned here.

    ``App.set_focus(None)`` is how the app and Textual deliberately clear the
    keyboard, and it is what
    ``test_app_pilot.py::test_the_focused_composer_shows_a_caret_and_the_blurred_one_shows_none``
    (a blurred composer paints no caret, which is the half that makes a caret
    mean anything) and
    ``test_transcript_selection.py::test_a_blurred_composer_still_paints_the_copy_it_is_deferring_to``
    (the Ctrl+C deferral follows the paint, not the focus) pin. Both went red in
    CI when this repair fired on every transition to ``focused=None`` (QA round
    1, Q1). Asserted here as well, so a future widening of the gate fails beside
    the rule it breaks rather than only in those two files.
    """
    app = _app()
    async with app.run_test(size=(200, 50)) as pilot:
        await _boot(pilot, app)
        editor = app.query_one(Editor)
        editor.focus()
        await pilot.pause()

        app.set_focus(None)
        for _ in range(3):
            await pilot.pause()

        assert app.focused is None, "the repair resurrected a deliberately cleared focus"
        assert not editor.has_focus


def _catalog(*session_ids: str) -> list[Any]:
    """List entries newest-first, one per id, as the app's refresh builds them."""
    return [
        CatalogEntry(SessionRow(sid, 1_000.0 - index, f"Conversation {sid}", live_state="idle"))
        for index, sid in enumerate(session_ids)
    ]


async def _open_list(pilot: Any, app: OperatorApp, *session_ids: str) -> Any:
    """The list OPEN and populated, with the composer still holding the keyboard.

    The app's own catalog refresh is paused first: it rebuilds ``entries`` from
    the session store on a timer, and the pilot's ``FakeSession`` does not put
    the two rows these tests click on into it. Pausing the timer is what keeps
    the SEEDED list in place for the length of the gesture — the same mechanism
    the design round's probe used.
    """
    sidebar = app._session_sidebar
    app._set_sidebar_open(True)
    for _ in range(8):
        await pilot.pause()
    refresh = app._sidebar_timer
    if refresh is not None:
        refresh.pause()
    spinner = sidebar._timer
    if spinner is not None:
        spinner.pause()
    sidebar.current_id = session_ids[0]
    sidebar.cursor_id = session_ids[0]
    sidebar.set_entries(_catalog(*session_ids))
    for _ in range(4):
        await pilot.pause()
    assert sidebar.display, "premise: the list is on the frame"
    assert not sidebar.has_focus, "premise: opening it did not move the keyboard"
    return sidebar


@pytest.mark.asyncio
async def test_a_click_on_the_list_moves_the_keyboard() -> None:
    """T1/T3: the panel's dead space and its rows alike hand it the keyboard.

    REVERSED BY DESIGN (issue #1357 decision, `### lopdev — design decision:
    click-to-focus`). This test used to pin D1 — "a click on the list does not
    move the keyboard". The old rule's safety property moved to the widget:
    ``SessionSidebar.on_key``/``on_paste`` hand the first printable character
    (or paste) to the composer, so the list can never swallow text — which is
    what lets a press act like every other press on the panel. A row gives the
    list the keyboard AND still moves its cursor; dead space gives it the
    keyboard without acting on anything.

    The keystrokes at the end are the typing-home guard: after a row press the
    list owns the keyboard, and the next character must still be typed into the
    composer (T12/G1) rather than swallowed or recalled as composer history.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        sidebar = await _open_list(pilot, app, "sess-a", "sess-b")
        editor = app.query_one(Editor)
        editor.focus()
        await pilot.pause()
        await pilot.press("A")
        await pilot.pause()
        assert editor.text == "A", "premise: the composer takes typed text"

        # The dead space below the rows: the list takes the keyboard and
        # nothing else happens (T3). Derived from the region, not hardcoded:
        # the panel's height depends on the terminal.
        await pilot.click(offset=(sidebar.region.x + 5, sidebar.region.bottom - 3))
        for _ in range(3):
            await pilot.pause()
        assert (
            app.focused is sidebar
        ), f"the panel's dead space left the keyboard on {app.focused!r}"

        # A row: the click still acts on it … and one cell past the pin cell,
        # which toggles a pin instead (issue #1357 slice 2a).
        rows = {entry.id: y for y, entry in _visible_rows(app, sidebar)}
        assert "sess-b" in rows, "premise: the second session has a painted row"
        await pilot.click(offset=(sidebar.region.x + PIN_CELL_WIDTH + 1, rows["sess-b"]))
        for _ in range(4):
            await pilot.pause()
        assert sidebar.cursor_id == "sess-b", "the row click no longer acts on the list"
        # … and the press is what focused the list.
        assert app.focused is sidebar, f"a row click left the keyboard on {app.focused!r}"

        # Typing-home: the next character is typed, not swallowed.
        await pilot.press("B")
        await pilot.pause()
        assert editor.text == "AB", "the key after a list click never reached the composer"
        assert editor.has_focus


@pytest.mark.asyncio
async def test_a_click_on_the_switched_session_leaves_the_keyboard_on_the_list() -> None:
    """T1 for the SWITCHING branch — measured here as the design round asked.

    REVERSED BY DESIGN (issue #1357 decision): this test used to pin "the
    switch click ends with the keyboard in the composer". Under T1 a docked row
    press gives the list the keyboard and the press's own handling must not
    take it back, so the switch branch — which never moved focus either way —
    now starts with the keyboard on the list, and the next key is typing-home
    rather than composer history (the F2 symptom, inverted).

    What this pins is the PRESS-TIME outcome. The switch's ARRIVAL placement is
    a separate lifecycle step, untouched by this slice: when the prepared
    conversation commits, `_commit_sidebar_session` places focus in the new
    frame (the composer, or the transcript when the draft's focus says so)
    exactly as it does for the keyboard route (F9 then Enter) — measured with
    the real prepare/commit pair while the list held the keyboard, and stated
    on the PR. See `test_sidebar_click_focus.py` for the gesture-level suite.

    The switch itself is stubbed — a real binding needs a runtime socket, and it
    is not what this test is about — while the GESTURE and the handler it reaches
    are the app's real ones. The stub records the id so the test cannot pass
    vacuously by taking the attached-row branch instead.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        sidebar = await _open_list(pilot, app, "sess-a", "sess-b")
        editor = app.query_one(Editor)
        editor.focus()
        await pilot.pause()

        started: list[str] = []
        real_select = app._sidebar_navigation.select

        def _record(session_id: str) -> Any:
            started.append(session_id)
            return None

        app._sidebar_navigation.select = _record  # type: ignore[method-assign]
        try:
            # The row of the OTHER conversation: the switch branch. One cell
            # past the pin cell, which toggles a pin instead (#1357 slice 2a).
            rows = {entry.id: y for y, entry in _visible_rows(app, sidebar)}
            assert "sess-b" in rows, "premise: the other session has a painted row"
            await pilot.click(offset=(sidebar.region.x + PIN_CELL_WIDTH + 1, rows["sess-b"]))
            for _ in range(6):
                await pilot.pause()
        finally:
            app._sidebar_navigation.select = real_select  # type: ignore[method-assign]

        assert started, "premise: the click did not take the switch branch"
        assert app.focused is sidebar, f"the switch left the keyboard on {app.focused!r}"
        assert not editor.has_focus, "the switch must not hand the composer the keys back"
        await pilot.press("C")
        await pilot.pause()
        assert editor.text == "C", "the key after a switch click never reached the composer"
        assert editor.has_focus, "typing-home did not give the composer the keyboard"


def _visible_rows(app: OperatorApp, sidebar: Any) -> list[tuple[int, Any]]:
    """``(0-based screen y, entry)`` for every painted row of the list.

    Read from the widget's own geometry rather than assumed, so a layout change
    moves the test with it instead of silently clicking the wrong row. The y is
    the pilot's own coordinate — the panel's origin plus the widget-local row.
    """
    origin = sidebar.region.y
    return [
        (origin + y, entry)
        for y in range(sidebar.size.height)
        if (entry := sidebar._entry_at(y)) is not None
    ]
