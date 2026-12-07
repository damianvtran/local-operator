"""Inline ghost text in the composer — the Tab invariant and its gates.

The whole feature rests on ONE promise: **the dimmed cells the user sees are
exactly the characters Tab commits**, i.e. ``buffer + ghost == buffer after
Tab``. Everything here exists to hold that promise against the shape of the
completion code, which does not naturally have it — every completion site
replaces a SPAN (``text[:start] + name + text[end:]``), and a span replacement
only looks like an append when the row happens to extend what was typed. For a
FUZZY match it rewrites characters already on screen (``/lg`` + Tab yields
``/login ``), so no ghost can honestly describe it and the correct ghost is
none at all.

The cases are driven through ``run_test`` with REAL key presses rather than by
calling the completion methods, because that is the only way the span
arithmetic is exercised end to end: a unit-level assertion about
``completion_for`` would agree with itself while the widget did something else
with the caret. The pilot runs the real ``OperatorApp``, so the picker rows
come from the shipped ``SLASH_COMMANDS`` registry rather than a fixture that
could drift from it.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from textual.widgets.text_area import Selection

from local_operator.tui.app import OperatorApp
from local_operator.tui.autocomplete import ArgumentChoice
from local_operator.tui.widgets.editor import Editor
from tests.unit.tui.test_app_pilot import (
    FakeMcpManager,
    FakeSession,
    McpSession,
    _factory,
)


def _oauth_configs() -> dict[str, Any]:
    """Two OAuth servers, which is what makes the ``/mcp`` compound rows exist.

    ``_mcp_argument_choices`` offers server rows as compound ``login notion``
    names because the matcher compares against the WHOLE argument. That shape
    is the hardest completion in the app to predict from the list alone, and is
    the case the feature was asked for.
    """
    from local_operator.mcp.config import MCPAuthConfig, MCPHttpServerConfig

    return {
        "linear": MCPHttpServerConfig(
            url="https://mcp.linear.app/mcp", auth=MCPAuthConfig(type="oauth")
        ),
        "notion": MCPHttpServerConfig(
            url="https://mcp.notion.com/mcp", auth=MCPAuthConfig(type="oauth")
        ),
    }


def _mcp_app() -> OperatorApp:
    from local_operator.session.mcp_status import McpStartupOutcome

    configs = _oauth_configs()
    manager = FakeMcpManager(["linear", "notion"], ["linear"])
    manager._configs = configs
    session = McpSession(manager=manager, startup=McpStartupOutcome())
    return OperatorApp(lambda: _factory(session))


async def _settle(pilot: Any, times: int = 3) -> None:
    # Under the dirty-aware fast pilot pause in `conftest.py`, 2–3 passes
    # deterministically flush queued picker syncs and compositor repaints.
    turns = min(times, 3) if times > 3 else times
    for _ in range(turns):
        await pilot.pause()


async def _type(pilot: Any, keys: str) -> None:
    """Type ``keys`` one press at a time, settling between each.

    Per-key settling matters: the argument rows are filled by the app answering
    a posted message, so a burst of presses can outrun the list the ghost is
    derived from.
    """
    for char in keys:
        await pilot.press("space" if char == " " else char)
        await _settle(pilot, 2)


#: ``(seed, typed, expected_ghost)``. ``seed`` is set on the buffer first (the
#: faithful shortcut for "the user already got here"), then ``typed`` goes in
#: as real presses. An expected ghost of ``""`` is the honest-refusal case, not
#: an absent assertion — it is what makes a fuzzy or case-mismatched row show
#: nothing rather than a lie.
GHOST_CASES = [
    # Command WORD, prefix match: the ghost carries the trailing space, because
    # `/mc` + Tab yields `/mcp ` WITH it. Invisible on screen and deliberately
    # asserted, since dropping it would break the invariant silently.
    ("", "/mc", "p "),
    ("", "/te", "am "),
    # Enum-tail ARGUMENT: no trailing space, matching `_complete_argument`'s
    # rule that the space would terminate the argument and close the list.
    ("/mcp ", "lo", "gin"),
    # `l` alone is deliberately NOT pinned to a literal. It is the one row in
    # this table whose answer depends on which verbs `/mcp` offers rather than
    # on the completion arithmetic: it was `ogin` when the verb set was
    # login/logout/reauth, and becomes `ist` the moment a `list` verb is added
    # (#377), which sorts ahead of it. Both branches were green in isolation, so
    # neither CI run saw the crossing — a frozen literal here is a merge
    # conflict waiting in a file nobody expects one in.
    #
    # `None` means "derive the expectation from the highlighted row", which is
    # what this test is actually about: the ghost must equal the remainder of
    # whatever row Tab would take. That keeps the case honest under any verb set.
    ("/mcp ", "l", None),
    # The COMPOUND `/mcp` row the issue is about. Reached through `/mcp login `
    # because that is the route on which the app fills the server rows.
    ("/mcp login ", "n", "otion"),
    ("/mcp login ", "l", "inear"),
    # FUZZY: `/lg` + Tab rewrites the span to a completion (`/login `, or
    # `/highlights ` — the tied top row registration order picks), which is not
    # `/lg` plus anything.
    # A span rewrite cannot be described by characters appended at the caret,
    # so the only honest ghost is none.
    ("", "/lg", ""),
    ("/mcp ", "lgn", ""),
    # CASE: `/MCP lo` + Tab inserts the registry's own casing, so a
    # case-INSENSITIVE startswith would pass here and then paint characters Tab
    # does not produce. Pinned so the check is never "helpfully" relaxed.
    ("", "/MC", ""),
    ("/mcp ", "LO", ""),
    ("", "/Te", ""),
]


@pytest.mark.asyncio
async def test_tab_commits_exactly_the_ghost() -> None:
    """THE invariant: ``buffer + ghost == buffer after Tab``, or no ghost.

    Sweeps all 11 ``GHOST_CASES`` inside ONE mounted ``_mcp_app()`` (resetting
    the editor buffer and picker between cases) instead of 11 separate cold
    app boots, preserving every assertion in both directions.
    """
    app = _mcp_app()
    configs = _oauth_configs()
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 3)
        editor = app.query_one(Editor)
        editor.focus()
        with patch("local_operator.mcp.config.load_all_mcp_configs", return_value=(configs, {})):
            for seed, typed, expected in GHOST_CASES:
                # Reset editor + picker cleanly before each case.
                editor.text = ""
                editor.suggestion = ""
                editor._sync_picker()
                await _settle(pilot, 2)
                editor.focus()

                if seed:
                    editor.text = seed
                    editor.move_cursor(editor._end_of_buffer())
                    editor._sync_picker()
                    await _settle(pilot, 3)
                await _type(pilot, typed)
                await _settle(pilot, 3)

                before = editor.text
                ghost = editor.suggestion
                case_expected = expected
                if case_expected is None:
                    # Registry-dependent row: the expectation IS the highlighted
                    # row's remainder, so the case survives a change to the verb
                    # set while still asserting the ghost describes the accept target.
                    row = editor.picker.highlighted_name()
                    assert row is not None, f"{before!r}: no row highlighted to predict from"
                    case_expected = row[len(before.rpartition(" ")[2]) :]
                assert ghost == case_expected, f"{before!r}: ghost {ghost!r} != {case_expected!r}"

                await pilot.press("tab")
                await _settle(pilot, 3)
                after = editor.text

                if ghost:
                    assert before + ghost == after, (
                        f"invariant broken: {before!r} + {ghost!r} != {after!r} — the dimmed "
                        "cells are not the characters Tab committed"
                    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "typed",
    ["review this /team ", "fix the bug /agent cod"],
)
async def test_an_inline_name_command_shows_no_ghost(typed: str) -> None:
    """The reassembly path previews nothing, because it is not an append.

    ``/team`` and ``/agent`` are NAME+message commands, and when a draft
    survives outside the command token, accepting a row does not just fill the
    span — ``_complete_name_argument`` moves the whole ``/<cmd> <name>``
    construct to the FRONT of the buffer with the draft as its message. The
    ghost previewed only the span replacement, so ``review this /team `` showed
    a dimmed ``chart `` and Tab produced ``/team chart review this`` (review
    round 1, B1).

    ``completion_for`` now models both edits, so the predicted buffer is a
    reordering rather than an append and ``ghost_for``'s ``startswith`` rule
    withholds the preview on its own. Asserted through real keys, and the
    invariant is re-checked here rather than assumed: whatever the ghost says,
    it must still describe Tab.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, typed)
        await _settle(pilot, 10)
        before = editor.text
        ghost = editor.suggestion
        await pilot.press("tab")
        await _settle(pilot, 10)
        after = editor.text

    assert ghost == "", f"the reassembly path previewed {ghost!r}, which Tab does not append"
    # Tab still reassembles — the fix is to the prediction, not to the edit.
    assert after != before and after.startswith(("/team ", "/agent ")), after


@pytest.mark.asyncio
async def test_the_width_gate_rejects_the_exact_boundary() -> None:
    """At ``col + len(ghost) == width`` the ghost must be refused, not admitted.

    Sweeps all four exact boundary cases inside ONE mounted ``OperatorApp`` via
    ``pilot.resize_terminal`` instead of 4 separate cold boots.
    """
    cases = (
        # `/analytic` (9 cells) + ghost `s ` (2) needs 11 free cells.
        ("/analytic", 20, "s "),  # 12 available: room to spare
        ("/analytic", 19, ""),  # 11 available: EXACTLY the boundary
        ("/mc", 14, "p "),  # 6 available
        ("/mc", 13, ""),  # 5 available: EXACTLY the boundary
    )
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(20, 20)) as pilot:
        await _settle(pilot, 3)
        editor = app.query_one(Editor)
        for typed, width, expected in cases:
            if app.size.width != width:
                await pilot.resize_terminal(width, 20)
                await _settle(pilot, 2)
            assert app.size.width == width
            editor.text = ""
            editor.suggestion = ""
            editor._sync_picker()
            editor.focus()
            await _settle(pilot, 2)
            await _type(pilot, typed)
            await _settle(pilot, 3)
            ghost = editor.suggestion
            with_ghost = editor.render_line(0).cell_length
            editor.suggestion = ""
            await _settle(pilot, 2)
            without_ghost = editor.render_line(0).cell_length

            assert ghost == expected, f"w={width}: ghost {ghost!r} != {expected!r}"
            # The point of the gate, asserted directly: a ghost never widens the row.
            assert with_ghost == without_ghost, (
                f"w={width}: the ghost pushed the strip from {without_ghost} to "
                f"{with_ghost} cells — it overran the content box"
            )


@pytest.mark.asyncio
async def test_the_ghost_is_dropped_when_it_would_not_fit() -> None:
    """Gate 2: a ghost wider than the row is withheld, not cropped."""
    ghosts = {}
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 3)
        editor = app.query_one(Editor)
        for width in (100, 18):
            if app.size.width != width:
                await pilot.resize_terminal(width, 24)
                await _settle(pilot, 2)
            assert app.size.width == width
            editor.text = ""
            editor.suggestion = ""
            editor._sync_picker()
            editor.focus()
            await _settle(pilot, 2)
            await _type(pilot, "/analytic")
            await _settle(pilot, 3)
            ghosts[width] = (editor.text, editor.suggestion)

    assert ghosts[100] == ("/analytic", "s "), ghosts[100]
    # 18 columns leaves 10 text cells, so `/analytic` (9) plus `s ` cannot fit.
    assert ghosts[18] == ("/analytic", ""), ghosts[18]


@pytest.mark.asyncio
async def test_right_arrow_does_not_accept_the_ghost() -> None:
    """``→`` stays a pure caret key.

    ``TextArea.action_cursor_right`` inserts ``suggestion`` natively (the
    fish/zsh-autosuggest convention). This widget overrides that: Tab is the
    single accept key the invariant is stated over, and issue #370 wants
    ``alt+←/→``/``cmd+←/→`` as caret motion in this same composer — a ``→``
    that sometimes types five characters would make that family of chords mean
    two different things depending on whether a list is open.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, "/mc")
        await _settle(pilot, 8)
        assert editor.suggestion == "p ", editor.suggestion

        await pilot.press("right")
        await _settle(pilot, 8)
        assert editor.text == "/mc", f"→ accepted the ghost: {editor.text!r}"


@pytest.mark.asyncio
async def test_moving_the_caret_clears_the_ghost() -> None:
    """Gate 1: a ghost is only ever rendered with the caret at the line end.

    The ghost adds cells the DOCUMENT does not have, while ``_slash_cells`` and
    ``_marker_cells`` compute their x-ranges from document columns — so a ghost
    left standing after the caret moves back into the word renders mid-word.
    Verified by rendering the actual strip, not just reading the reactive:
    driving the widget with the gate bypassed paints row 0 as ``/p mc``.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, "/mc")
        await _settle(pilot, 8)
        assert editor.suggestion == "p "
        assert editor.render_line(0).text.startswith("/mcp"), editor.render_line(0).text

        await pilot.press("left")
        await _settle(pilot, 8)
        assert editor.suggestion == "", "a ghost survived a caret move"
        assert editor.render_line(0).text.startswith("/mc "), editor.render_line(0).text


@pytest.mark.asyncio
async def test_gate_one_alone_withholds_a_mid_caret_ghost() -> None:
    """Gate 1's OWN contribution, isolated from ``watch_selection``.

    ``test_moving_the_caret_clears_the_ghost`` presses ``left``, which fires
    ``watch_selection`` — and that clears the ghost independently, so the
    assertion passes whether or not gate 1 exists. Deleting the gate left the
    whole suite green (review round 1, M1), which is the worst kind of gap:
    the docstring warns a future editor not to relax the gate, and nothing
    held them to it.

    This asks :meth:`_ghost_completion` directly with the caret parked
    mid-buffer, which is the one question the gate answers by itself. The state
    is reachable rather than synthetic: brute-forcing the pure functions finds
    34 caret-mid combinations that yield a real ghost.

    Typed as ``/mc`` rather than the fully typed ``/mcp``: gate 4 withholds a
    whitespace-only ghost, so a complete command no longer establishes the
    "a ghost IS on offer here" precondition this isolation depends on. A
    partial word keeps the precondition real and leaves gate 1 the only gate
    that can produce the second assertion.

    Verified to FAIL with the gate removed (it returns ``'p '``, painting a
    ghost mid-word) and pass with it present.
    """
    app = _mcp_app()
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, "/mc")
        await _settle(pilot, 8)
        # The list is open on `mcp`, so a ghost is genuinely on offer here.
        assert editor.picker.highlighted_name() == "mcp"
        assert editor._ghost_completion() == "p ", "precondition: caret at end still ghosts"

        # Park the caret INSIDE the word without going through a key press, so
        # `watch_selection`'s own clearing cannot be what produces the result.
        editor.selection = Selection((0, 2), (0, 2))
        assert editor._ghost_completion() == "", (
            "gate 1 admitted a ghost with the caret mid-word — it would render "
            "between the typed characters (`/p mc`)"
        )


@pytest.mark.asyncio
async def test_enter_completes_to_the_same_text_as_tab() -> None:
    """Enter's COMPLETING path is byte-identical to Tab's.

    Both keys deliberately insert the same completion so a row can never mean
    two different commands depending on the key, and the ghost is stated over
    Tab — so if Enter's completion diverged, the ghost would be a lie for
    whichever key the user actually pressed. Only the completing cases are
    compared: an UNAMBIGUOUS Enter runs the command instead, and an ambiguous
    Enter on the command WORD takes the common-prefix path
    (``_extend_to_common_prefix``), which is not a row completion and is
    deliberately never ghosted.
    """
    configs = _oauth_configs()
    results = {}
    for key in ("tab", "enter"):
        app = _mcp_app()
        async with app.run_test(size=(100, 24)) as pilot:
            await _settle(pilot, 6)
            editor = app.query_one(Editor)
            editor.focus()
            with patch(
                "local_operator.mcp.config.load_all_mcp_configs", return_value=(configs, {})
            ):
                editor.text = "/mcp login "
                editor.move_cursor(editor._end_of_buffer())
                editor._sync_picker()
                await _settle(pilot, 10)
                await _type(pilot, "n")
                await _settle(pilot, 10)
                ghost = editor.suggestion
                await pilot.press(key)
                await _settle(pilot, 10)
                results[key] = (ghost, editor.text)

    assert results["tab"] == results["enter"] == ("otion", "/mcp login notion"), results


@pytest.mark.asyncio
async def test_a_multiline_draft_shows_no_ghost() -> None:
    """Gate 3: single-line buffers only.

    The wrap machinery the suggestion is injected around is per-line, and a
    multi-line draft is not a state the command lists are live in anyway — so
    the gate costs nothing and removes a whole class of misplacement.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        editor.text = "draft line\n/mc"
        editor.move_cursor(editor._end_of_buffer())
        editor._sync_picker()
        await _settle(pilot, 8)
        assert editor.suggestion == "", editor.suggestion


@pytest.mark.asyncio
@pytest.mark.parametrize("typed,downs", [("/", 1), ("/", 2), ("/lo", 1), ("/lo", 2)])
async def test_arrowing_the_command_list_moves_the_ghost_with_it(typed: str, downs: int) -> None:
    """The ghost follows the ACCEPT TARGET, including in COMMAND mode.

    The ghost used to ride ``on_highlight``, which reports only ARGUMENT rows —
    so in COMMAND mode nothing reported during an arrow press and the only sync
    was the one at the top of ``_on_key``, which runs BEFORE ``picker.move()``.
    The preview sat one row behind: `/` then `down` showed `help ` and Tab
    inserted `/exit ` (review round 1, U1).

    Parametrised over both lists and two depths because the defect persisted for
    every subsequent arrow, so a single-press test could have passed on an
    off-by-one that merely shifted.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, typed)
        for _ in range(downs):
            await pilot.press("down")
            await _settle(pilot, 6)
        highlighted = editor.picker.highlighted_name()
        before = editor.text
        ghost = editor.suggestion
        await pilot.press("tab")
        await _settle(pilot, 10)
        after = editor.text

    assert ghost, "arrowing a list left no preview at all"
    assert before + ghost == after, (
        f"after {downs} down press(es) the ghost promised {(before + ghost)!r} "
        f"but Tab inserted {after!r} (highlighted row was {highlighted!r})"
    )


@pytest.mark.asyncio
async def test_hovering_the_list_does_not_repaint_the_ghost() -> None:
    """The ghost follows the KEYBOARD selection, never the pointer.

    ``_report_highlight`` deliberately prefers the hover — correct for the row
    grounds, wrong for a prediction about a key. Resting the pointer over the
    third row previewed `/mcp reauth` while Tab still inserted `/mcp login`,
    and no keystroke existed to correct it (review round 1, U2).
    """
    app = _mcp_app()
    configs = _oauth_configs()
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        with patch("local_operator.mcp.config.load_all_mcp_configs", return_value=(configs, {})):
            await _type(pilot, "/mcp ")
            await _settle(pilot, 10)
            keyboard_ghost = editor.suggestion
            for row in range(3):
                await pilot.hover(editor.picker, offset=(2, row))
                await _settle(pilot, 6)
                assert editor.suggestion == keyboard_ghost, (
                    f"hovering row {row} repainted the ghost to {editor.suggestion!r}; "
                    "Tab acts on the keyboard selection, so the preview must too"
                )
            before = editor.text
            ghost = editor.suggestion
            await pilot.press("tab")
            await _settle(pilot, 10)
            after = editor.text

    assert before + ghost == after, f"{(before + ghost)!r} != {after!r}"


@pytest.mark.asyncio
async def test_escape_clears_the_ghost_with_the_list() -> None:
    """Dismissing the list retires the preview it was explaining.

    Escape hid the rows but left the dimmed cells painted, and Tab with no open
    picker is a literal tab: the screen promised `/mcp ` and the buffer became
    `/mc ` (review round 1, U3). The ghost must not outlive its own legend.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, "/mc")
        await _settle(pilot, 8)
        assert editor.suggestion == "p ", "precondition: a ghost is showing"

        await pilot.press("escape")
        await _settle(pilot, 8)

        assert editor.picker.is_open() is False
        assert editor.suggestion == "", "the ghost outlived the list Escape dismissed"


@pytest.mark.asyncio
async def test_resizing_re_checks_the_width_gate() -> None:
    """Gate 2's answer depends on the width, so a resize has to re-ask it.

    Nothing re-derived the ghost on resize: one admitted at 100 columns stayed
    painted when the terminal was narrowed to 13, where it overran and cropped
    the user's own text — the exact failure the gate exists to prevent. The
    inverse was equally wrong: a ghost correctly withheld at a narrow width did
    not return on widening until another character was typed (review round 1,
    U4).
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, "/us")
        await _settle(pilot, 8)
        assert editor.suggestion == "age ", editor.suggestion

        await pilot.resize_terminal(13, 20)
        await _settle(pilot, 10)
        assert editor.suggestion == "", "a ghost survived a narrowing that made it overrun"

        await pilot.resize_terminal(100, 24)
        await _settle(pilot, 10)
        assert editor.suggestion == "age ", "the ghost did not come back when the room did"


@pytest.mark.asyncio
async def test_a_bare_slash_predicts_nothing_until_a_row_is_chosen() -> None:
    """`/` alone has no query to extend, so it previews nothing.

    A bare slash offers the whole registry in registration order; ghosting row
    one names the top of an unfiltered list rather than completing anything the
    user typed, so the feature's first frame was a coin flip (review round 1,
    U7). One typed character makes the prediction real, and an explicit arrow
    is a deliberate choice the preview should report — the same
    ``chosen_by_hand`` signal the ambiguity gate trusts to let Enter send.
    """
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, "/")
        await _settle(pilot, 8)
        assert editor.picker.suggestions(), "precondition: the list is showing rows"
        assert editor.suggestion == "", "a bare / guessed at the top row"

        await _type(pilot, "h")
        await _settle(pilot, 8)
        assert editor.suggestion == "elp ", "a typed character must resume predicting"


@pytest.mark.asyncio
async def test_a_notice_replacing_the_rows_retires_the_ghost() -> None:
    """A list that swaps its rows for a notice must not leave a ghost behind.

    ``CommandPicker._apply`` keeps the surface up when an argument list comes
    back empty but carries a notice ("credential store unreadable…"), and that
    branch was the one exit that returned without reporting — so the rows
    vanished while the composer went on promising a row that no longer existed,
    and Tab inserted a literal tab against it (UX review round 2, U9).

    The control below is what makes this a test of the NOTICE path rather than
    of emptiness: the same empty fill without a notice already retired the
    ghost, because it falls through to ``_close()``, which reports.
    """
    for notice, expect_display in (("credential store unreadable", True), ("", False)):
        app = OperatorApp(lambda: _factory(FakeSession()))
        async with app.run_test(size=(100, 24)) as pilot:
            await _settle(pilot, 6)
            editor = app.query_one(Editor)
            editor.focus()
            editor.text = "/mcp "
            editor.move_cursor(editor._end_of_buffer())
            editor._sync_picker()
            await _settle(pilot, 8)
            editor.picker.set_choices(
                [
                    ArgumentChoice("login", ""),
                    ArgumentChoice("logout", "", alert=True),
                    ArgumentChoice("reauth", ""),
                ]
            )
            await _settle(pilot, 6)
            assert editor.suggestion == "login", "precondition: a ghost is showing"

            # The app re-answers the OPEN list with nothing to offer.
            if notice:
                editor.picker.set_notice(notice)
            editor.picker.set_choices([])
            await _settle(pilot, 8)

            assert editor.picker.display is expect_display, notice
            assert (
                editor.suggestion == ""
            ), f"notice={notice!r}: the ghost outlived the rows it described"
            assert "login" not in editor.render_line(0).text


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["login", "logout", "reauth"])
async def test_typing_into_the_mcp_server_slot_opens_its_rows(verb: str) -> None:
    """The verb→server transition must post a refresh, so typing reaches the rows.

    ``_sync_picker`` keyed the ``/mcp`` refresh on the first TOKEN only, so
    ``login`` and ``login `` were the same state — and the terminating space is
    exactly where ``_mcp_argument_choices`` flips from the verb rows to that
    verb's server rows. No refresh was posted across the one transition that
    changes the answer, leaving the server rows unreachable by typing: an empty,
    unopened picker on every entry path (#377 review round 2).

    Driven with REAL key presses. Every existing test of this surface uses
    ``_set_editor_line``, which calls ``_sync_picker()`` directly and so cannot
    observe a missing message — which is why the defect survived a suite that
    covers these rows.
    """
    from local_operator.session.mcp_status import McpStartupOutcome

    configs = _oauth_configs()
    manager = FakeMcpManager(["linear", "notion"], ["linear"])
    manager._configs = configs
    app = OperatorApp(lambda: _factory(McpSession(manager=manager, startup=McpStartupOutcome())))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        with (
            patch("local_operator.mcp.config.load_all_mcp_configs", return_value=(configs, {})),
            # `/mcp logout` offers only servers that actually hold a credential
            # (the `/logout` rule), so both have to be staged for the three
            # verbs to be comparable.
            patch(
                "local_operator.mcp.auth.mcp_logged_out_servers",
                return_value={
                    "https://mcp.linear.app/mcp",
                    "https://mcp.notion.com/mcp",
                },
            ),
        ):
            await _type(pilot, f"/mcp {verb} ")
            await _settle(pilot, 12)
            rows = [name for name, _ in editor.picker.suggestions()]

    assert editor.picker.is_open(), f"/mcp {verb} left the picker closed"
    assert rows == [f"{verb} linear", f"{verb} notion"], rows


async def _painted_cells(pilot: Any, editor: Editor) -> list[tuple[int, str, Any]]:
    """``(column, character, style)`` for every painted cell of the buffer row.

    The COLUMN is what these tests are about — where the caret block lands
    relative to the typed text — and a strip's ``cell_length`` cannot show it,
    because the composer pads the row out to its box width. Walking the
    segments is the only way to name the cell.
    """
    await _settle(pilot, 4)
    cells: list[tuple[int, str, Any]] = []
    column = 0
    for seg in editor.render_line(0)._segments:
        for char in seg.text:
            cells.append((column, char, seg.style))
            column += 1
    return cells


def _is_cursor(style: Any, cursor_style: Any) -> bool:
    """A cell painted with the caret's ground, whatever ink is inside it.

    Matched on BACKGROUND alone on purpose: the ghost's head keeps the cursor
    background and swaps its foreground back to the suggestion colour, so a
    whole-style comparison would stop recognising the caret exactly where these
    tests need to find it.
    """
    return style is not None and style.bgcolor == cursor_style.bgcolor


def _is_ghost(style: Any, ghost_style: Any) -> bool:
    """A cell painted in the suggestion's ink, under the block or beside it."""
    return style is not None and style.color == ghost_style.color


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "typed,ghost,ghost_head",
    [
        # Multi-character ghosts on the command word.
        ("/mc", "p ", "p"),
        ("/analytic", "s ", "s"),
        # An ARGUMENT-slot ghost, which reaches the caret through a different
        # completion path (`_complete_argument`) and must land identically.
        ("/mcp lo", "gin", "g"),
    ],
)
async def test_the_caret_block_sits_at_the_insertion_point_on_the_ghost_head(
    typed: str, ghost: str, ghost_head: str
) -> None:
    """The caret stays at the TRUE insertion point: the ghost's first cell.

    #378 moved the block one cell LEFT, onto the last typed character, so a
    one-character ghost would not be swallowed by it. Users read a block ON a
    committed character as the overwrite / vi-normal-mode idiom — "the next
    keystroke replaces this" — even though the text was committed and the caret
    belonged after it; and the SAME command typed mid-draft (no ghost, so no
    displacement) put the caret after the text, so the composer contradicted
    itself between two states of one command.

    Every surveyed autosuggestion keeps the caret where the ghost starts: fish,
    zsh-autosuggestions (``CURSOR == $#BUFFER``), prompt_toolkit's
    ``AppendAutoSuggestion``, and Textual's own ``Input.render_line``, which
    applies the cursor style on top of the first suggestion cell. The rule
    pinned here is that one: block at column ``len(typed)``, on the ghost's
    head, with the rest of the ghost dim beside it.

    Asserted on the RENDERED SEGMENTS rather than on a screenshot, because both
    halves are colour-and-column assignments. A displaced caret puts the cursor
    ground at ``len(typed) - 1`` and fails the first assertion.
    """
    app = _mcp_app()
    configs = _oauth_configs()
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        with patch("local_operator.mcp.config.load_all_mcp_configs", return_value=(configs, {})):
            await _type(pilot, typed)
            await _settle(pilot, 10)
            assert editor.suggestion == ghost, editor.suggestion

            cursor_style = editor.get_component_rich_style("text-area--cursor")
            ghost_style = editor.get_component_rich_style("text-area--suggestion")
            cells = await _painted_cells(pilot, editor)

    # The caret cell: the INSERTION POINT, which is the ghost's first character.
    caret = [(col, char) for col, char, style in cells if _is_cursor(style, cursor_style)]
    assert caret == [(len(typed), ghost_head)], (
        f"the caret block should sit at column {len(typed)} on the ghost's "
        f"{ghost_head!r}, not at {caret!r} — the #378 displacement is back"
    )

    # And EVERY ghost cell, the one under the block included, carries the
    # suggestion foreground: the caret must not make the previewed head read as
    # committed text (it was painted in the cursor's own 13.76:1 ink before).
    ghost_cols = [col for col, _char, style in cells if _is_ghost(style, ghost_style)]
    assert ghost_cols == list(range(len(typed), len(typed) + len(ghost))), (
        f"the ghost should own columns {len(typed)}..{len(typed) + len(ghost) - 1} "
        f"in suggestion ink, got {ghost_cols!r}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "typed",
    [
        # `CompletionMode.COMMAND`: the command word itself is fully typed.
        "/resume",
        "/mcp",
        "/analytics",
        # `CompletionMode.NAME_ARGUMENT`, the SECOND path that reaches gate 4.
        # `completion_for` appends `suffix = " "` for this mode (see
        # `command_picker.py`), so a fully typed team/agent name produces the
        # same `' '` ghost. The gate lives in `_ghost_completion`, downstream of
        # the mode split, so it covers both paths BY CONSTRUCTION — which is
        # exactly why this case is pinned: a future refactor that moved the gate
        # to the mode side would still pass every COMMAND case above while
        # silently reintroducing the whitespace ghost here (agent review round
        # 1, N1).
        "/team chart",
        "/agent coder",
    ],
)
async def test_a_whitespace_only_completion_shows_no_ghost_but_tab_still_inserts_it(
    typed: str,
) -> None:
    """Gate 4: a fully typed command previews nothing, and Tab is unchanged.

    Every command's completion ends in a trailing space, so a fully typed
    command has the single-character ghost ``' '`` — the state every user
    passes through on the way to Enter. It draws zero dim pixels, so with the
    caret at the insertion point the frame is a block on a blank cell one past
    the text: identical to the composer with no ghost at all. Painting it
    communicates nothing, and the attempt to make it visible is what motivated
    #378's caret displacement and the overwrite misreading that followed.

    The SECOND assertion is the load-bearing one. The feature's invariant is
    ``buffer + ghost == buffer after Tab``, and withholding a PREVIEW must not
    become a change to the EDIT: Tab still commits the trailing space here,
    exactly as it did when that space was previewed. A gate implemented in
    ``ghost_for`` or in the completion helpers would break this.
    """
    app = _mcp_app()
    configs = _oauth_configs()
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        with patch("local_operator.mcp.config.load_all_mcp_configs", return_value=(configs, {})):
            await _type(pilot, typed)
            await _settle(pilot, 10)
            ghost = editor.suggestion
            cursor_style = editor.get_component_rich_style("text-area--cursor")
            cells = await _painted_cells(pilot, editor)
            caret = [(col, char) for col, char, style in cells if _is_cursor(style, cursor_style)]

            await pilot.press("tab")
            await _settle(pilot, 10)
            after = editor.text

    assert ghost == "", f"{typed!r} previewed {ghost!r}, which paints no visible cell"
    # The caret is where it would be with no ghost at all: one cell past the
    # text, on a blank. Nothing is lost by withholding the preview.
    assert caret == [(len(typed), " ")], caret
    # Tab is untouched: the space is still committed.
    assert after == typed + " ", (
        f"withholding the PREVIEW changed the EDIT: Tab produced {after!r}, " f"not {typed + ' '!r}"
    )


@pytest.mark.asyncio
async def test_a_live_selection_withholds_the_ghost() -> None:
    """The SELECTION half of gate 1, isolated from ``watch_selection``.

    A ghost is an insertion at a caret, and a live range means Tab's edit is
    not that — so the preview would describe an edit the key will not make.
    ``shift+left`` clears the ghost through ``watch_selection`` regardless, so
    relaxing this clause left the suite green (agent review round 2, N2), the
    same shape as round 1's M1 one clause over.

    Reachable: with the anchor earlier and the selection END at the buffer end,
    the caret-offset half of the gate passes and only this clause refuses.

    Typed as ``/mc`` rather than the fully typed ``/mcp``: gate 4 withholds a
    whitespace-only ghost, so a complete command no longer establishes the
    "a ghost IS on offer here" precondition this isolation depends on.
    """
    app = _mcp_app()
    configs = _oauth_configs()
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        with patch("local_operator.mcp.config.load_all_mcp_configs", return_value=(configs, {})):
            await _type(pilot, "/mc")
            await _settle(pilot, 10)
            assert editor._ghost_completion() == "p ", "precondition: caret at end ghosts"

            # Anchor earlier, END still at the buffer end: the caret half of
            # gate 1 passes, so only the selection clause can refuse.
            editor.selection = Selection((0, 1), (0, 3))
            assert editor._caret_offset() == len(editor.text), "the caret half must still pass"
            assert editor._ghost_completion() == "", (
                "a live selection admitted a ghost — Tab would replace the range, "
                "not append at a caret"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chord,ends_at_buffer_end",
    [
        # Every encoding #375 supports, in both directions. `alt+*` is the macOS
        # chord, `ctrl+*` the Linux/Windows one; both reach the same action.
        ("alt+left", False),
        ("alt+right", True),
        ("ctrl+left", False),
        ("ctrl+right", True),
        # Shift variants select rather than move, so they leave a live range.
        ("alt+shift+left", False),
        ("alt+shift+right", True),
    ],
)
async def test_word_wise_caret_chords_never_accept_the_ghost(
    chord: str, ends_at_buffer_end: bool
) -> None:
    """Word-wise movement moves the caret and never inserts the preview.

    A NEW interaction: #375 landed ``option+←/→`` word-wise caret movement (the
    ``alt``/``ctrl`` encodings and their Shift variants) into the same composer
    this PR paints a ghost in, and the ghost sits AT the caret. Neither PR could
    have tested the crossing, so it is pinned here.

    The contract is the one plain ``→`` already has (see
    :func:`test_right_arrow_does_not_accept_the_ghost`): these are caret keys,
    and Tab remains the single accept key the invariant is stated over. The
    buffer must be untouched by every one of them.

    The ghost's own gates then decide whether a preview survives the move: it is
    withheld once the caret leaves the end of the buffer (gate 1) or a Shift
    variant opens a selection (gate 1's selection clause), and re-derived when a
    move lands back at the end — which is why the expectation is a function of
    where the chord finishes rather than a constant.
    """
    typed = "fix the parser /mc"
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, typed)
        await _settle(pilot, 8)
        assert editor.suggestion == "p ", "precondition: a ghost is showing"

        await pilot.press(chord)
        await _settle(pilot, 8)

        assert editor.text == typed, f"{chord} mutated the buffer: {editor.text!r}"
        selection_open = editor.selection.start != editor.selection.end
        if ends_at_buffer_end and not selection_open:
            assert editor.suggestion == "p ", f"{chord} lost a ghost that is still true"
        else:
            assert editor.suggestion == "", f"{chord} left a ghost away from the caret"


@pytest.mark.asyncio
async def test_the_escape_prefixed_word_chord_does_not_accept_the_ghost() -> None:
    """The Esc-prefixed encoding of the same chord, which parses as TWO events.

    Terminals in "Esc+" mode send ``option+→`` as ``\\x1b`` then ``\\x1b[C``, so
    the widget sees ``escape`` followed by ``right``. #375 coalesces those into
    word movement; this asserts the composer's ghost survives that path the same
    way — the buffer is untouched, and the preview is retired because the escape
    dismissed the list it described (the U3 rule).
    """
    typed = "fix the parser /mc"
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 24)) as pilot:
        await _settle(pilot, 6)
        editor = app.query_one(Editor)
        editor.focus()
        await _type(pilot, typed)
        await _settle(pilot, 8)
        assert editor.suggestion == "p "

        await pilot.press("escape")
        await pilot.press("right")
        await _settle(pilot, 10)

        assert editor.text == typed, f"the chord mutated the buffer: {editor.text!r}"
        assert editor.suggestion == "", "a ghost outlived the list escape dismissed"
