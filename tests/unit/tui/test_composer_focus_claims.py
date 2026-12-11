"""The CLICK and TAB focus paths must be guarded the way the Esc path is.

QA regression suite for the composer-focus change. Each test here FAILS on
``fix/composer-focus-default`` and PASSES on ``origin/main``, which is the
property that makes it a regression test rather than a restatement of the code.

WHAT THIS COVERS THAT THE SHIPPED SUITE DOES NOT. ``test_composer_focus.py``
tests ``_focus_is_claimed()`` as a PREDICATE
(``test_focus_is_claimed_covers_every_overlay``) and tests the one caller that
consults it — ``_return_focus_to_composer``, on the Esc path
(``test_esc_does_not_steal_focus_from_a_live_prompt``). The change adds THREE
more focus routes, and none of them calls the predicate:

* ``ComposerDock.on_click``      (app.py) — checks only ``editor.can_focus``
* ``TranscriptBlock.action_focus_composer`` (transcript.py) — same
* ``TranscriptView.on_click``    (transcript.py) — same

``can_focus`` is a weaker guard than ``_focus_is_claimed()``: it is False only
while the composer is READ-ONLY (the subagent page, the login prompt). It is
True while an approval, an ask picker, the aside, or the focused sidebar owns
the keyboard — so those four surfaces are unprotected on the click and Tab
routes.

WHAT CHANGED FOR THE SIDEBAR AFTERWARDS (design round D1/D2, then issue #1357).
The list is not one of the surfaces that must keep the keyboard: its claim in
``_focus_is_claimed()`` is SOFT, so the composer's own chrome may take the
keyboard back from it — the test below that used to assert the opposite pins
that rule. The PRESS rule itself has since been revised by the click-to-focus
decision: a press on the list does move the keyboard to it, and the
anti-swallow safety moved to the widget (``SessionSidebar.on_key`` hands the
first printable character — or a paste — to the composer), so a press no longer
has to leave focus alone to keep typed text from vanishing. The live-prompt,
pushed-screen, full-page-mode and read-only cases are unchanged and still
refuse, now including the press route itself (``focus_on_click``).

WHY THE DOCK CLICK REACHES A LIVE PROMPT AT ALL. ``#prompt-host`` is mounted
INSIDE ``#input-dock`` (app.py, ``compose``), so the approval card and the ask
picker are DESCENDANTS of the container whose ``on_click`` now grabs focus.
``Click`` bubbles, and the handler deliberately does not call ``event.stop()``,
so a click on the card's own padding — the gesture a user makes to read the
question — arrives at ``ComposerDock.on_click`` and takes the keyboard away
from the thing being clicked.

Measured at 120x40, approval card up, clicking ``prompt-host.region + (1, 1)``:
origin/main left ``ApprovalPrompt`` focused; this branch left ``Editor``
focused with the approval still unanswered.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest

from local_operator.config import ConfigManager
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.editor import Editor
from local_operator.tui.widgets.tool_card import ToolCard

from .test_app_pilot import FakeSession, _factory


def _app(**kwargs: Any) -> OperatorApp:
    return OperatorApp(lambda: _factory(FakeSession()), **kwargs)


@pytest.fixture
def ask_approvals(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # These focus cases start with a live card; fresh Auto need not show one.
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    ConfigManager(tmp_path).set_config_value("tool_approval_mode", "ask")


async def _boot(pilot: Any, app: OperatorApp) -> None:
    """Pause until the session is attached — the app is not usable before that."""
    for _ in range(40):
        await pilot.pause()
        if app._session is not None:
            return


def _clamped(app: OperatorApp, offset: tuple[int, int]) -> tuple[int, int]:
    """Keep a derived offset inside what ``Pilot.click`` will accept.

    ``screen.size.region`` is two cells smaller per axis than ``screen.region``
    (``pilot.py:440-443``), and the dock's last rows fall in that gap.
    """
    x, y = offset
    bounds = app.screen.size.region
    return (min(max(x, 0), bounds.width - 1), min(max(y, 0), bounds.height - 1))


def _dock_pad(app: OperatorApp) -> tuple[int, int]:
    """A dead dock cell — column 2 of the shell's top row.

    Derived at call time rather than hardcoded: the boot and settled layouts put
    the shell at different origins, so a literal coordinate is wrong in one of
    them.
    """
    shell = app.query_one("#input-shell")
    return _clamped(app, (shell.region.x + 2, shell.region.y))


async def _a_card(pilot: Any, app: OperatorApp) -> ToolCard:
    """One tool card in the ledger — the row that took focus in the report."""
    app._append_block(ToolCard("t1", "bash", {"command": "ls"}))
    await pilot.pause()
    await pilot.pause()
    return next(iter(app.query(ToolCard).results()))


async def _a_multi_select(pilot: Any, app: OperatorApp) -> Any:
    """A live multi-select ask picker: the one question routed keys cannot reach.

    MULTI-SELECT specifically, for the reason
    ``test_esc_does_not_steal_focus_from_a_live_prompt`` records: an approval
    advertises ``y``/``n``/``A``, which the composer routes, so it does not need
    the caret. A multi-select is answered by Space and Enter, which the composer
    would swallow, so ``_prompt_wants_the_keyboard`` pulls focus to the card on
    purpose — and it is therefore the only surface that can be robbed of it.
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
    # A worker rather than a bare `create_task`: a local handle goes out of
    # scope when this helper returns and the loop may collect the task out from
    # under the picker.
    app.run_worker(app.request_user_choice([question]), thread=False)
    for _ in range(8):
        await pilot.pause()
    picker = app._ask_screen
    assert picker is not None, "premise: the picker is up"
    return picker


@pytest.mark.asyncio
@pytest.mark.usefixtures("ask_approvals")
async def test_a_dock_click_does_not_steal_focus_from_a_live_approval() -> None:
    """THE blocker: clicking the dock while a destructive approval is up.

    The approval is mounted inside the dock, so this is not an exotic gesture —
    it is a user clicking near or on the question they are being asked, which is
    exactly where their eyes and pointer already are.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        app.run_worker(
            app.request_tool_approval("bash", "rm -rf /Users/me/project/data"), thread=False
        )
        for _ in range(8):
            await pilot.pause()
        prompt = app._approval
        assert prompt is not None, "premise: the approval card is up"
        assert app._focus_is_claimed(), "premise: the predicate says the keyboard is claimed"

        await pilot.click(offset=_dock_pad(app))
        for _ in range(3):
            await pilot.pause()

        assert not app.query_one(Editor).has_focus, (
            "a dock click took the keyboard off a live approval; the composer now "
            "holds the caret while an unanswered `rm -rf` waits behind it"
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("ask_approvals")
async def test_clicking_the_approval_card_itself_leaves_it_focused() -> None:
    """The gesture is "read the question", and it must not disarm the question."""
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        app.run_worker(app.request_tool_approval("bash", "rm -rf /"), thread=False)
        for _ in range(8):
            await pilot.pause()
        prompt = app._approval
        assert prompt is not None, "premise: the approval card is up"

        host = app.query_one("#prompt-host")
        await pilot.click(offset=_clamped(app, (host.region.x + 1, host.region.y + 1)))
        for _ in range(3):
            await pilot.pause()

        assert not app.query_one(
            Editor
        ).has_focus, "clicking ON the approval card moved focus to the composer"


@pytest.mark.asyncio
async def test_a_dock_click_leaves_a_multi_select_answerable() -> None:
    """The consequence, not just the focus location.

    After the theft the card's advertised answer keys go to the composer:
    ``space`` types a space into the buffer and ``enter`` SUBMITS it. The
    question stays unsettled with the tool still waiting, and the user's only
    remaining route is a gesture nothing advertises.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        picker = await _a_multi_select(pilot, app)
        editor = app.query_one(Editor)
        editor.focus()
        await pilot.pause()
        # Tab is the documented explicit handover for this card.
        await pilot.press("tab")
        for _ in range(3):
            await pilot.pause()
        assert not editor.has_focus, "premise: Tab handed the keyboard to the picker"

        await pilot.click(offset=_dock_pad(app))
        for _ in range(3):
            await pilot.pause()
        await pilot.press("space")
        await pilot.pause()
        await pilot.press("enter")
        for _ in range(4):
            await pilot.pause()

        assert picker.settled, (
            "the multi-select never settled: a dock click took the keyboard back "
            "and its Space/Enter answers were typed into the composer instead"
        )


@pytest.mark.asyncio
async def test_a_dock_click_returns_the_keyboard_from_the_lists_soft_claim() -> None:
    """The F9 list's claim is SOFT: the composer's own chrome may take the keyboard.

    REVERSED BY DESIGN (design round D2), and this test was the one pinning the
    old rule — "a dock click does not steal focus from the sidebar". The rule
    was wrong in the direction that hurts: measured on the design round's
    frames, a click on the dock's padding cells — the chevron cell included —
    changed 0 cells while the list held the keyboard, and the next key was still
    discarded, recreating for the list exactly the dead zone
    ``ComposerDock``'s docstring records removing for the ToolCard.

    A claim belongs in ``_focus_is_claimed`` only if taking the keyboard would
    destroy keys the claimant needs. This list answers arrows/enter with its own
    bindings while it has focus and needs no key to stay usable, so it is not
    one of those; a live prompt, a pushed screen, a full-page mode and a
    read-only composer all are, and the tests above/below keep them refusing.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        await _a_card(pilot, app)
        app._session_sidebar.focus()
        for _ in range(3):
            await pilot.pause()
        assert app._session_sidebar.has_focus, "premise: the sidebar holds focus"
        assert app._focus_is_claimed() is False, "premise: the list's claim is SOFT"

        await pilot.click(offset=_dock_pad(app))
        for _ in range(3):
            await pilot.pause()

        editor = app.query_one(Editor)
        assert app.focused is editor, "the composer's own chrome did not take the keyboard back"
        await pilot.press("Z")
        await pilot.pause()
        assert editor.text == "Z", "the key after the dock click never reached the composer"


@pytest.mark.asyncio
async def test_tab_from_a_row_does_not_steal_focus_from_a_live_prompt() -> None:
    """The Tab route is guarded by ``can_focus`` alone, which a live prompt passes.

    ``KeyPromptBlock`` and ``ApprovalBlock`` both descend from
    ``TranscriptBlock``, so both inherit the new unconditional ``tab`` binding —
    a prompt row now has a one-press exit that hands the keyboard away from the
    question it is asking.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        card = await _a_card(pilot, app)
        picker = await _a_multi_select(pilot, app)
        assert picker is not None

        card.focus()
        await pilot.pause()
        await pilot.press("tab")
        for _ in range(3):
            await pilot.pause()

        assert not app.query_one(Editor).has_focus, (
            "Tab from a transcript row took the keyboard while a multi-select "
            "was live, making its Space/Enter answers unreachable"
        )


@pytest.mark.asyncio
async def test_a_blank_transcript_click_does_not_steal_focus_from_a_live_prompt() -> None:
    """The third unguarded route: ``TranscriptView.on_click``.

    Two claims, not one. ``editor.has_focus is False`` alone passed even before
    this route was guarded, because Textual's own ``MouseDown`` handling (see
    :meth:`TranscriptView.focus_on_click`) moved focus to ``TranscriptView``
    itself rather than to the composer — the picker's OWN focus was still
    stolen, just not handed to the field the old assertion checked. The
    stronger claim (``app.focused is picker``) is the one the report is
    actually about: the question must still be answerable, which means the
    ask picker, not merely "not the composer", holds the keyboard.
    """
    from local_operator.tui.widgets.transcript import TranscriptView

    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        await _a_card(pilot, app)
        picker = await _a_multi_select(pilot, app)
        assert picker is not None
        editor = app.query_one(Editor)
        assert not editor.has_focus, "premise: the picker holds the keyboard"

        view = app.query_one(TranscriptView)
        site = _clamped(app, (view.region.right - 3, view.region.y + view.region.height - 2))
        await pilot.click(offset=site)
        for _ in range(3):
            await pilot.pause()

        assert (
            not editor.has_focus
        ), "a click on blank transcript took the keyboard off a live multi-select"
        assert app.focused is picker, (
            f"a click on blank transcript moved focus to {type(app.focused).__name__} "
            "instead of leaving it on the multi-select picker"
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("ask_approvals")
async def test_a_transcript_row_click_does_not_steal_focus_from_a_live_prompt() -> None:
    """The MouseDown focus-walk, not just ``on_click``.

    A click on a row with no document position of its own (``UserBlock``,
    ``AssistantBlock``) never reaches a row's ``on_click`` at all before this
    fix — Textual's ``get_focusable_widget_at`` walks up from the widget under
    the pointer on ``MouseDown``, finds no focusable ancestor short of
    ``TranscriptView``, and calls ``set_focus`` on it directly, one step
    before any handler in this codebase gets to run. A live approval sits
    behind the SAME dock the transcript is nowhere near, so this is not a
    contrived gesture: "click the conversation to see what led to this" is
    the ordinary thing a user does while deciding how to answer a prompt.
    """
    from local_operator.tui.widgets.transcript import TranscriptView, UserBlock

    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        app._append_block(UserBlock("run the migration"))
        await pilot.pause()
        app.run_worker(
            app.request_tool_approval("bash", "rm -rf /Users/me/project/data"), thread=False
        )
        for _ in range(8):
            await pilot.pause()
        prompt = app._approval
        assert prompt is not None, "premise: the approval card is up"
        assert app.focused is prompt, "premise: the approval holds the keyboard"

        view = app.query_one(TranscriptView)
        block = view.blocks()[-1]
        assert isinstance(block, UserBlock) and block.can_focus is False
        site = _clamped(app, (block.region.x + 2, block.region.y))
        await pilot.click(offset=site)
        for _ in range(3):
            await pilot.pause()

        assert app.focused is prompt, (
            f"clicking a plain conversation row moved focus to "
            f"{type(app.focused).__name__}, off a live unanswered `rm -rf`"
        )


@pytest.mark.asyncio
async def test_a_dock_click_does_not_steal_focus_from_the_login_key_prompt(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The surface where stealing focus puts an API key into the transcript.

    ``test_focus_is_claimed_by_a_live_key_prompt`` asserts the PREDICATE answers
    True here, and its docstring names this as "the one surface where stealing
    focus put an API key into the transcript in plain text". The click route
    never asks the predicate, so the protection does not reach this gesture.

    The composer is NOT read-only while this prompt is up — measured
    ``can_focus=True read_only=False`` — so the ``can_focus`` guard that the
    click path does use passes straight through. After the click, the key the
    user types goes into the composer's buffer UNMASKED, where the key prompt
    would have masked it.
    """
    from local_operator.providers.auth_store import AuthStore
    from local_operator.providers.controller import ProviderController

    from .test_login_key_prompt import _LoginSession, _run_login

    monkeypatch.setattr("webbrowser.open", lambda *a, **k: True)
    with contextlib.ExitStack() as stack:
        auth_store = AuthStore(tmp_path / "auth.db")
        stack.callback(auth_store.close)
        controller = ProviderController(auth_store)
        stack.callback(controller.close)
        app = OperatorApp(
            lambda: _factory(_LoginSession()),
            provider_controller=controller,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            await _run_login(pilot, app, "alibaba")
            assert app._key_prompt is not None, "premise: the key prompt is up"

            await pilot.click(offset=_dock_pad(app))
            for _ in range(3):
                await pilot.pause()

            assert not app.query_one(Editor).has_focus, (
                "a dock click took the keyboard off the login key prompt; the key the "
                "user types next lands unmasked in the composer buffer"
            )


# WITHDRAWN: `test_a_key_in_flight_does_not_land_where_a_click_moved_focus`.
#
# It asserted that a `space` following a dock click must not reach the composer,
# and it was wrong — kept as a note because the way it was wrong is instructive.
#
# It contradicted `test_composer_focus.py:128`
# (`test_clicking_the_shell_padding_returns_focus_to_the_composer`), which
# asserts that the IDENTICAL gesture MUST focus the Editor. That test encodes
# the user's actual bug report and is the fail-first guard for this MR. Both
# cannot hold, and the one encoding the reported defect wins.
#
# The diagnosis error is visible in the evidence the withdrawn test itself
# quoted: on origin/main the card expanded and the buffer stayed `'draft'`.
# That is not correct focus ordering — it is the click being SWALLOWED by the
# dead frame this MR removes. The card expanded because it never lost focus.
# The test passed on main for the same reason the bug exists on main, so
# pinning it would have pinned the defect.
#
# There was also no race: `await pilot.click(...)` settles `set_focus(Editor)`
# fully before `pilot.press("space")` runs, with or without an intervening
# `pause()`. A user who clicks the input and then presses space should get a
# space in the input; that is the feature, not corruption.
#
# The design's "focus must never move under a key already in flight" rule is
# about focus moving with NO user gesture behind it — a turn ending, a timer,
# a condition going true while the user sits still. A click IS the user's
# gesture, so the rule does not reach that case. The test below is what that
# rule actually asks for.


@pytest.mark.asyncio
async def test_the_guard_holds_when_both_events_land_in_one_drain() -> None:
    """The guard must survive a click and a key delivered without an intervening settle.

    This is the in-flight shape the design's rule genuinely asks for, and it
    differs from the withdrawn test above in the one way that matters: a live
    claimant exists, so ``_focus_is_claimed()`` is True and the correct outcome
    is "focus does not move" REGARDLESS of ordering. There is no competing
    assertion here — no test wants a dock click to focus the composer while a
    multi-select is unanswered.

    What it protects against: a guard that is correct when the predicate is
    evaluated on a settled frame, but is bypassed when the click handler runs
    against state that has not caught up. Both events go into the same drain
    with no ``pause()`` between them, in both orders.
    """
    app = _app()
    async with app.run_test(size=(120, 40)) as pilot:
        await _boot(pilot, app)
        await _a_card(pilot, app)
        picker = await _a_multi_select(pilot, app)
        editor = app.query_one(Editor)
        assert not editor.has_focus, "premise: the picker holds the keyboard"

        # Click then key, no settle between.
        await pilot.click(offset=_dock_pad(app))
        await pilot.press("space")
        for _ in range(4):
            await pilot.pause()
        assert not editor.has_focus, (
            "a dock click in the same drain as a keypress took the keyboard off "
            "a live multi-select"
        )
        assert editor.text == "", (
            f"the multi-select's `space` answer was typed into the composer: " f"{editor.text!r}"
        )

        # And the reverse order, which exercises the other interleaving.
        await pilot.press("space")
        await pilot.click(offset=_dock_pad(app))
        for _ in range(4):
            await pilot.pause()
        assert not editor.has_focus, (
            "a keypress in the same drain as a dock click took the keyboard off "
            "a live multi-select"
        )
        assert (
            not picker.settled or picker.is_attached
        ), "the picker was settled by keys it never received"
