"""``/links``: which URL reaches the browser, and what the card shows.

The command exists because the gesture users reach for cannot reach the app.
Textual claims the mouse at startup, and a terminal reporting mouse events to an
application does not run its own click-to-open — so the OSC-8 hyperlink the
transcript paints is correct on screen and unclickable (Ghostty's shift+click
bypass is the terminal's own and is documented as undetectable by the program).
These tests therefore drive the typed command, which is the route that works on
every terminal, and assert the two halves a plausible implementation gets wrong
in opposite directions:

* the URL that reaches the opener must be the WHOLE one, never the truncated
  string the card paints. A row that opens what it displays looks right and opens
  the wrong thing.
* the refusals must SPEAK. An openable-looking row that silently does nothing
  reads as a broken command, which is the whole defect being fixed.

The opener is a spy in every test — a browser launched from the suite would be a
side effect on the developer's machine — and the spy is installed on
``local_operator.mcp.auth``, the module the app imports it from.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from textual import events

from local_operator.tui import theme as theme_mod
from local_operator.tui.app import OperatorApp
from local_operator.tui.events import (
    AssistantDelta,
    AssistantMessageEnd,
    AssistantMessageStart,
)
from local_operator.tui.link_targets import LinkTarget, build_link_targets
from local_operator.tui.widgets.assistant import AssistantBlock
from local_operator.tui.widgets.editor import Editor
from local_operator.tui.widgets.link_picker import LinkPickerScreen
from local_operator.tui.widgets.transcript import NoticeBlock, TranscriptView, UserBlock
from tests.unit.mcp.browser_launch_recorder import record_launches
from tests.unit.tui.conftest import painted_row
from tests.unit.tui.test_app_pilot import FakeSession, _factory

#: A message holding every shape the extractor must find: a markdown link, a
#: bare URL that Rich marks as nothing at all, and an explicit autolink.
ANSWER = (
    "Read [the docs](https://example.com/docs) or the raw one "
    "https://bare.test/x and the autolink <https://auto.test/y>.\n"
)


class _Opener:
    """A spy standing in for the browser, recording what it was handed."""

    def __init__(self, *, ok: bool = True) -> None:
        self.urls: list[str] = []
        self._ok = ok

    async def __call__(self, url: str) -> bool:
        self.urls.append(url)
        return self._ok


def _spy(opener: _Opener):
    return patch("local_operator.mcp.auth.open_browser_quietly", opener)


def _answer(text: str, *, finalized: bool = True) -> AssistantBlock:
    block = AssistantBlock()
    block.update_text(text)
    if finalized:
        block.finalize_text()
    return block


def _targets(*urls: str) -> list[LinkTarget]:
    return [LinkTarget(url=url, sender="agent", rank=index + 1) for index, url in enumerate(urls)]


async def _boot(pilot, app: OperatorApp) -> None:
    """Settle until the session exists, so ``/links`` is not answered by the
    no-session path while the test reads like it tested the real one."""
    for _ in range(40):
        await pilot.pause()
        if app._session is not None:
            return


async def _stream(pilot, app: OperatorApp, text: str) -> None:
    """Paint one agent message through the real event path."""
    app.post_message(AssistantMessageStart())
    await pilot.pause()
    app.post_message(AssistantDelta(text))
    await pilot.pause()
    app.post_message(AssistantMessageEnd(text))
    await pilot.pause()
    await pilot.pause()


async def _submit(pilot, app: OperatorApp, text: str) -> None:
    """Type a line into the real editor and press Enter."""
    editor = app.query_one(Editor)
    editor.text = text
    await pilot.pause()
    if editor._picker.is_open():
        await pilot.press("escape")
        await pilot.pause()
    await pilot.press("enter")
    await pilot.pause()
    await pilot.pause()


def _body_region(screen: LinkPickerScreen):
    """The card body's screen region — the origin every row offset is measured
    from. Named because ``_body`` is typed optional and ``region`` is not."""
    body = screen._body
    assert body is not None
    return body.region


def _card_cells(
    app: OperatorApp, screen: LinkPickerScreen
) -> list[tuple[int, str, str | None, str | None]]:
    """(row, text, fg hex, bg hex) for every segment painted inside the card.

    Sliced by the body's own region and read from the compositor strips, the
    shape `conftest.composer_cells` documents: the card's own ``Text`` is what
    the code intended, and these are the cells the terminal was SENT. That is
    the difference the ink findings turn on — a `Style` on a span nobody reads
    looks identical to a correct one — and the ROW is carried so a finding
    about one row (the hover ground) can be told from one about the card.
    """
    region = _body_region(screen)
    strips = list(app.screen._compositor.render_strips())
    cells: list[tuple[int, str, str | None, str | None]] = []
    for y in range(region.y, min(region.bottom, len(strips))):
        for segment in strips[y]._segments:
            style = segment.style
            fg = style.color.get_truecolor().hex.lower() if style and style.color else None
            bg = style.bgcolor.get_truecolor().hex.lower() if style and style.bgcolor else None
            cells.append((y, segment.text, fg, bg))
    return cells


def _wheel(screen: LinkPickerScreen, down: bool):
    """A real wheel notch aimed at the card, the shape `test_copy_picker_mouse`
    posts: the event carries the body as its widget and screen coordinates over
    it, so it reaches the screen through the normal dispatch path."""
    kind = events.MouseScrollDown if down else events.MouseScrollUp
    region = _body_region(screen)
    return kind(
        widget=screen._body,
        x=0,
        y=0,
        delta_x=0,
        delta_y=1 if down else -1,
        button=0,
        shift=False,
        meta=False,
        ctrl=False,
        screen_x=region.x + 2,
        screen_y=region.y + 2,
    )


def _picker(app: OperatorApp) -> LinkPickerScreen | None:
    """The open picker, or ``None`` — never an ``isinstance`` assert at the
    call site, so a test expecting NO picker reads as plainly as one that does."""
    screen = app.screen
    return screen if isinstance(screen, LinkPickerScreen) else None


def _real_app():
    return OperatorApp(lambda: _factory(FakeSession()))


async def _open_picker(app: OperatorApp, targets: list[LinkTarget], pilot) -> LinkPickerScreen:
    """Push the card directly — for the geometry tests, which are about the card
    and not about which links the transcript yields."""
    screen = LinkPickerScreen(targets)
    app.push_screen(screen)
    await pilot.pause()
    await pilot.pause()
    return screen


# --- the card ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_card_lists_the_urls_in_order_under_a_title_and_footer() -> None:
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        screen = await _open_picker(app, _targets("https://a.test/1", "https://b.test/2"), pilot)
        lines = screen.render_lines_for_test()
        assert lines[0].startswith("Open a link")
        assert "https://a.test/1" in lines[2]
        assert "https://b.test/2" in lines[3]
        # The sibling cards' three clauses, in the sibling cards' order.
        assert lines[-1].startswith("↑↓ move · enter open · esc cancel"), lines[-1]


@pytest.mark.asyncio
async def test_arrows_wrap_because_the_card_is_an_overlay() -> None:
    """AGENTS.md's rule, and the reason is the one recorded there: a deliberate
    arrow press on a short list over a screen the user has not left is a shortcut
    to a row already visible. ``/move`` and ``/settings`` clamp because their list
    is the whole page."""
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        screen = await _open_picker(app, _targets("https://a.test/1", "https://b.test/2"), pilot)
        await pilot.press("up")
        assert screen._selected == 1, "up from the first row wraps to the last"
        await pilot.press("down")
        assert screen._selected == 0, "down from the last row wraps to the first"


@pytest.mark.asyncio
async def test_a_page_clamps_where_an_arrow_wraps() -> None:
    """A page is a scroll gesture: wrapping it reads as the list resetting."""
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        targets = _targets(*[f"https://a.test/{n}" for n in range(3)])
        screen = await _open_picker(app, targets, pilot)
        await pilot.press("pagedown")
        assert screen._selected == 2
        await pilot.press("pagedown")
        assert screen._selected == 2, "a second page at the end must not wrap"


@pytest.mark.asyncio
async def test_a_long_list_windows_and_says_so() -> None:
    """The card must not grow past its box: twelve rows plus chrome at a 14-row
    terminal is a card with its footer clipped off the bottom, which is the one
    thing it must never do."""
    app = _real_app()
    urls = [f"https://a.test/{n}" for n in range(20)]
    async with app.run_test(size=(80, 14)) as pilot:
        screen = await _open_picker(app, _targets(*urls), pilot)
        lines = screen.render_lines_for_test()
        assert len(lines) <= 14 - 2, f"card overflowed its box: {len(lines)} rows"
        assert lines[-1].startswith("↑↓"), "the footer must survive at the bottom"
        assert any(line.startswith("showing ") for line in lines)


@pytest.mark.asyncio
async def test_a_windowed_card_keeps_the_cursor_on_screen() -> None:
    app = _real_app()
    urls = [f"https://a.test/{n:02d}" for n in range(20)]
    async with app.run_test(size=(80, 14)) as pilot:
        screen = await _open_picker(app, _targets(*urls), pilot)
        for _ in range(19):
            await pilot.press("down")
        visible = screen.render_lines_for_test()
        assert any("https://a.test/19" in line and line.startswith("❯") for line in visible)


@pytest.mark.asyncio
async def test_a_terminal_too_small_draws_the_notice_instead_of_an_empty_card() -> None:
    """A dimmed screen with nothing on it reads as a crash; the notice says why
    and keeps ``esc`` on screen."""
    app = _real_app()
    async with app.run_test(size=(30, 8)) as pilot:
        targets = _targets(*[f"https://a.test/{n}" for n in range(5)])
        screen = await _open_picker(app, targets, pilot)
        assert screen.render_lines_for_test() == []
        notice = screen.query_one("#link-picker-too-small")
        assert notice.display is True


@pytest.mark.asyncio
async def test_escape_closes_the_card_without_opening_anything() -> None:
    opener = _Opener()
    app = _real_app()
    with _spy(opener):
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            await _stream(pilot, app, ANSWER)
            await _submit(pilot, app, "/links")
            assert _picker(app) is not None
            await pilot.press("escape")
            await pilot.pause()
            await pilot.pause()
            # Read INSIDE the pilot: a stopped app has no screen stack to ask.
            assert _picker(app) is None
    assert opener.urls == []


@pytest.mark.asyncio
async def test_a_click_opens_the_row_it_landed_on() -> None:
    """The gesture that DOES work under mouse capture.

    The terminal's own click-to-open is suppressed while the app reports mouse
    events, but the app receives the click — so a click on a ROW (not on the
    URL's cells, which would depend on where in the string the pointer landed)
    is a working route to the same outcome.
    """
    opener = _Opener()
    app = _real_app()
    with _spy(opener):
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            await _stream(pilot, app, ANSWER)
            await _submit(pilot, app, "/links")
            screen = _picker(app)
            assert screen is not None
            # `Pilot.click` without a selector takes SCREEN coordinates, so the
            # offset has to be the body's own origin plus the row — a bare (4, y)
            # lands on the backdrop to the card's left and hits nothing.
            region = _body_region(screen)
            await pilot.click(offset=(region.x + 4, region.y + 3))  # title, rule, then row 1
            await pilot.pause()
            await pilot.pause()
    assert opener.urls == ["https://bare.test/x"], opener.urls


@pytest.mark.asyncio
async def test_a_hovered_row_changes_the_frame_and_raises_the_hand() -> None:
    """The mouse affordance, in both halves the design round asked for.

    The card answers a CLICK by handing a URL to the browser, and a click needs
    no pointer shape and no highlight to work — so the whole affordance is the
    hover ground and the hand, which is `copy_picker`'s argument for treating
    those two as the entire mouse story on a picker. On this card both were
    absent: `styles.pointer` stayed ``default`` and the moved-pointer frame was
    byte-identical to the resting one (design round 1, D3).

    Asserted as a DIFFERENCE between two frames rather than as an attribute, so
    a highlight that is painted and then overpainted — or painted in the same
    colour as the rest of the row — still fails. The pointer is read from
    ``screen._pointer_shape`` (the shape the terminal was told) rather than from
    the inline style, which is `test_pointer_shapes`' rule.
    """
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        screen = await _open_picker(
            app, _targets("https://one.test/a", "https://two.test/b"), pilot
        )
        resting = _card_cells(app, screen)
        assert screen._hovered is None
        assert app.screen._pointer_shape == "default"

        # Row 1: the body's origin, past the title and the rule.
        region = _body_region(screen)
        landed = await pilot.hover(screen._body, offset=(4, 3))
        assert landed, "hover missed the card"
        await pilot.pause()

        assert screen._hovered == 1, "the highlight lands on the row under the pointer"
        assert screen._selected == 0, "hovering must not move the selection"
        assert app.screen._pointer_shape == "pointer", "a clickable row gets the hand"
        hovered = _card_cells(app, screen)
        assert hovered != resting, "the moved-pointer frame must DIFFER from the resting one"
        # The difference is on that row's GROUND, and it is the ground the
        # sibling cards use: `raised`, not the selection's `tint-select`.
        raised = theme_mod.semantic_color("raised").lower()
        changed = [cell for cell in hovered if cell not in resting]
        assert changed, "the highlight must be visible in the painted cells"
        assert {row for row, _, _, _ in changed} == {region.y + 3}, changed
        assert all(bg == raised for _, _, _, bg in changed), changed
        assert "two.test/b" in "".join(text for _, text, _, _ in changed), changed

        # Leaving the card gives the hand and the highlight back: a shape that
        # never resets is a cursor the user stops trusting.
        await pilot.hover(app._transcript_view(), offset=(5, 0))
        await pilot.pause()
        assert screen._hovered is None
        assert app.screen._pointer_shape == "default"
        assert _card_cells(app, screen) == resting, "the resting frame comes back"


@pytest.mark.asyncio
async def test_the_cards_own_words_are_legible_on_its_own_ground() -> None:
    """The footer's glosses, the counter's words and every row's sender are
    `dim`, the step `session_picker` took on this same `$lo-overlay` ground.

    `faint` on #302a20 measures 1.49:1 — written down twice in this repo as the
    reason a sibling card moved off it — so at `faint` the two words telling a
    user how to act and how to leave were among the faintest pixels on the card
    (design round 1, D2). The ` · ` separators stay `faint`: meta separators are
    what that token is for.
    """
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        screen = await _open_picker(
            app, _targets(*[f"https://a.test/{n}" for n in range(24)]), pilot
        )
        cells = _card_cells(app, screen)
        dim = theme_mod.semantic_color("dim").lower()
        faint = theme_mod.semantic_color("faint").lower()

        # The words whose ink changed: the footer's three glosses, the
        # counter's two, and every row's sender. The counter's NUMBERS were
        # already `dim` and are not asserted here — only the words that moved.
        words = {"move", "open", "cancel", "agent", "showing", "of"}
        seen = set()
        for _, text, fg, _ in cells:
            if text.strip() in words:
                seen.add(text.strip())
                assert fg == dim, f"{text.strip()!r} is painted {fg}, not `dim` on the card"
        # Guard the guard: the words must actually be on the painted frame, or
        # the loop above passes by finding nothing.
        assert seen == words, seen
        separators = [fg for _, text, fg, _ in cells if text == " · "]
        assert separators, "the footer's separators are painted"
        assert set(separators) == {faint}, separators


@pytest.mark.asyncio
async def test_a_narrow_terminal_gets_the_notice_that_fits() -> None:
    """The too-small notice clips its own way out, so the narrow form is used.

    The long form needs 35 content cells; at 30x8 the clipped rendering was
    `terminal too small for` — the command named and ` · esc`, the only thing a
    user can do from there, gone. `copy_picker` keeps `TOO_SMALL_NOTICE_SHORT`
    for exactly this case and picks on the width the screen resolved (design
    round 1, D1).
    """
    for size, expected in (
        ((30, 8), "too small · esc"),
        ((38, 8), "terminal too small for /links · esc"),
    ):
        app = _real_app()
        async with app.run_test(size=size) as pilot:
            screen = await _open_picker(app, _targets("https://a.test/x"), pilot)
            assert not screen.is_drawable(), size
            notice = screen.query_one("#link-picker-too-small")
            assert notice.display is True
            # Stripped: the notice is centred in the content box, and it is
            # the CLIP at 30x8 that this test is about — a clipped frame sheds
            # both ends of the string, not just the tail.
            assert painted_row(app, notice).strip() == expected, size


@pytest.mark.asyncio
async def test_enter_on_a_later_row_opens_that_row() -> None:
    """The cursor IS the selection model, so the second row has to open the
    second URL. A suite that only ever presses Enter on row 0 would not notice
    `action_choose` reading the wrong index."""
    opener = _Opener()
    app = _real_app()
    with _spy(opener):
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            await _stream(pilot, app, ANSWER)
            await _submit(pilot, app, "/links")
            await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
    assert opener.urls == ["https://bare.test/x"], opener.urls


@pytest.mark.asyncio
async def test_the_wheel_moves_one_row_and_clamps_at_both_ends() -> None:
    """CLAMPED where the arrows wrap, and the difference is AGENTS.md's: a
    scroll gesture that teleported to the other end of the list reads as the
    list resetting itself. `move_picker`'s wheel makes the same choice."""
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        targets = _targets(*[f"https://a.test/{n}" for n in range(3)])
        screen = await _open_picker(app, targets, pilot)
        await app.on_event(_wheel(screen, down=False))
        await pilot.pause()
        assert screen._selected == 0, "a notch up at the top must not wrap"
        for _ in range(3):
            await app.on_event(_wheel(screen, down=True))
            await pilot.pause()
        assert screen._selected == 2, "one notch moves one row, to the last one"
        # The notch that distinguishes a clamp from a wrap, and the reason this
        # test counts rather than loops: wrapping here would land on 0.
        await app.on_event(_wheel(screen, down=True))
        await pilot.pause()
        assert screen._selected == 2, "a notch down at the end must not wrap"


@pytest.mark.asyncio
async def test_a_parenthesised_link_paints_one_row_and_opens_whole() -> None:
    """MAJOR-1 as the user met it: the extraction used to yield two entries for
    one link — the truncated target first, because both patterns matched at the
    same offset and the truncated one came from the markdown pattern — so the
    card painted two rows and the cursor sat on the broken one."""
    url = "https://en.wikipedia.org/wiki/Foo_(bar)"
    opener = _Opener()
    app = _real_app()
    with _spy(opener):
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            await _stream(pilot, app, f"See [Foo (bar)]({url}) for the case.")
            await _submit(pilot, app, "/links")
            screen = _picker(app)
            assert screen is not None
            assert len(screen._targets) == 1, [t.url for t in screen._targets]
            painted = screen.render_lines_for_test()
            assert f"❯ {url}" in painted[2], painted[2]
            await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
    assert opener.urls == [url], opener.urls


# --- the command ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_picker_opens_on_the_newest_message_first_url() -> None:
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _stream(pilot, app, "old https://old.test/a")
        await _stream(pilot, app, ANSWER)
        await _submit(pilot, app, "/links")
        screen = _picker(app)
        assert screen is not None
        assert screen._selected == 0
        lines = screen.render_lines_for_test()
        assert "❯ https://example.com/docs" in lines[2]


@pytest.mark.asyncio
async def test_a_bare_url_is_openable_end_to_end() -> None:
    """The requirement that decides the whole extraction layer: a plain URL in
    prose has no Rich link span at all, so it can only be found in the source."""
    opener = _Opener()
    app = _real_app()
    with _spy(opener):
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            await _stream(pilot, app, "deployed at https://bare.test/x today")
            await _submit(pilot, app, "/links")
            await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
    assert opener.urls == ["https://bare.test/x"]


@pytest.mark.asyncio
async def test_the_whole_url_reaches_the_opener_even_when_the_row_is_cut() -> None:
    """A row that opens what it DISPLAYS looks right and opens the wrong thing."""
    long_url = "https://example.com/" + "a" * 120
    opener = _Opener()
    app = _real_app()
    with _spy(opener):
        async with app.run_test(size=(60, 20)) as pilot:
            await _boot(pilot, app)
            await _stream(pilot, app, f"the report is at {long_url} today")
            await _submit(pilot, app, "/links")
            screen = _picker(app)
            assert screen is not None
            painted = screen.render_lines_for_test()[2]
            assert long_url not in painted, "the row was not cut, so this proves nothing"
            assert long_url[:20] in painted, "the head of the url is what the row keeps"
            await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
    assert opener.urls == [long_url]


@pytest.mark.asyncio
async def test_a_user_prompt_and_a_tool_notice_are_treated_differently() -> None:
    """A URL the user pasted is a link they were reading; one a tool card
    printed is not."""
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        transcript = app.query_one(TranscriptView)
        app._append_block(UserBlock("look at https://pasted.test/x", fold_width=80))
        app._append_block(NoticeBlock("curl https://tool.test/y failed", fold_width=80))
        await pilot.pause()
        targets = build_link_targets(transcript.blocks())
    assert [t.url for t in targets] == ["https://pasted.test/x"]


@pytest.mark.asyncio
async def test_no_links_says_so_rather_than_no_opping() -> None:
    """Two sentences for two states: a typed command that opens nothing and says
    nothing reads as broken."""
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _stream(pilot, app, "no addresses in here")
        await _submit(pilot, app, "/links")
        assert _picker(app) is None
        text = _notice_text(app)
    assert "no links" in text


@pytest.mark.asyncio
async def test_links_still_arriving_says_the_first_answer_is_coming() -> None:
    """The same two-case rule ``/copy`` records: telling a user to wait for
    something that is not coming, or to stop waiting for something that is,
    are different failures with different fixes."""
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        app.post_message(AssistantMessageStart())
        await pilot.pause()
        app.post_message(AssistantDelta("still writing https://half.test/x"))
        await pilot.pause()
        await _submit(pilot, app, "/links")
        assert _picker(app) is None
        text = _notice_text(app)
    assert "still coming" in text


@pytest.mark.asyncio
async def test_links_writes_no_user_row() -> None:
    """Nothing here reaches the model, so a row would be a keystroke log."""
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        await _stream(pilot, app, ANSWER)
        await _submit(pilot, app, "/links")
        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()
        blocks = app.query_one(TranscriptView).blocks()
    assert not any(isinstance(block, UserBlock) for block in blocks)


@pytest.mark.asyncio
async def test_the_opener_is_told_when_there_is_no_browser() -> None:
    """The one failure the user can work around, so the receipt names the URL."""
    opener = _Opener(ok=False)
    app = _real_app()
    with _spy(opener):
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            await _stream(pilot, app, ANSWER)
            await _submit(pilot, app, "/links")
            await pilot.press("enter")
            await pilot.pause()
            await pilot.pause()
            text = _notice_text(app)
    assert opener.urls == ["https://example.com/docs"], "the opener was still tried"
    assert "no browser" in text
    assert "https://example.com/docs" in text


@pytest.mark.asyncio
async def test_a_non_http_target_never_reaches_the_opener() -> None:
    """The guard at the BOUNDARY, not only at extraction.

    ``_open_link`` is the single place in the app that hands a string to a
    browser, so it re-checks the scheme rather than trusting the list it was
    given — a route added later that does not go through the extractor must not
    be able to skip the rule.
    """
    opener = _Opener()
    said: list[tuple[str, str]] = []
    app = _real_app()
    with _spy(opener):
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            await app._open_link(
                LinkTarget(url="file:///etc/passwd", sender="agent", rank=1),
                lambda body, kind="info": said.append((body, kind)),
            )
            await pilot.pause()
    assert opener.urls == []
    assert any("only http and https" in text for text, _ in said), said


@pytest.mark.asyncio
async def test_a_plain_http_link_still_opens_through_the_real_launcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-loopback ``http://`` link opens: the MCP URL policy is not the TUI's.

    ``is_openable`` deliberately admits ANY http(s) host, and ``_open_link`` then
    hands the URL to ``open_browser_quietly``. A URL policy added inside that
    shared helper for MCP authorization launches refused this link and the app
    misreported it as ``no browser available``. Every other test in this file
    replaces ``open_browser_quietly`` with a spy, which is why none of them could
    see a refusal living inside it. This one keeps the launcher real and fakes
    only the two operating-system side effects, on BOTH arms: a TUI always
    silences the console (the child-process arm), and the in-process arm is what
    a headless caller gets.
    """
    url = "http://example.com/docs"
    app = _real_app()
    async with app.run_test(size=(100, 30)) as pilot:
        await _boot(pilot, app)
        recorder = record_launches(monkeypatch)
        for silenced, arm in ((True, "child process"), (False, "in-process")):
            recorder.silenced = silenced
            before = len(recorder.launches)
            said: list[tuple[str, str]] = []
            await app._open_link(
                LinkTarget(url=url, sender="agent", rank=1),
                lambda body, kind="info": said.append((body, kind)),
            )
            assert recorder.launches[before:] == [url], f"{arm} arm did not launch the link"
            assert said == [(f"opening {url}", "info")], f"{arm} arm misreported: {said}"


def _notice_text(app: OperatorApp) -> str:
    """Every notice row's text, joined — what the user reads after a command."""
    return "\n".join(
        block.text()
        for block in app.query_one(TranscriptView).blocks()
        if isinstance(block, NoticeBlock)
    )
