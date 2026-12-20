"""Keyboard-only native member disclosure against synthetic accounts at 80 columns."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from textual.app import App
from textual.widgets import Button

from local_operator.guard import optional_consent as opt
from local_operator.i18n.text import active_locale, set_active_locale
from local_operator.tui.widgets import guard_view as view
from tests.unit.guard import test_guard_choices as choices

root = choices.root
fixture_server = choices.fixture_server
_staged_key = choices._staged_key
rig = choices.rig


class Host(App[None]):
    CSS_PATH = str(Path(view.__file__).parents[1] / "local_operator.tcss")

    def __init__(self, path: Path, *, capable: bool = True) -> None:
        super().__init__()
        self.clock = 100.0
        self.guard = view.GuardScreen(path, can_answer=capable, clock=lambda: self.clock)

    def get_css_variables(self) -> dict[str, str]:
        from local_operator.tui.theme import tcss_variable_map

        return {**super().get_css_variables(), **tcss_variable_map()}

    def on_mount(self) -> None:
        self.push_screen(self.guard)


def _capture(app, locale, item, state):
    # A reviewer can retain the actual Textual paint without calling an external browser.
    folder = os.environ.get("GUARD_TEST_FRAMES")
    if folder:
        frame = app.screen._compositor.render_strips()
        (Path(folder) / f"{locale}-{item}-{state}.txt").write_text(
            "\n".join(strip.text for strip in frame)
        )


LOCALES = ["en", "es", "fr", "hi", "ru", "ur", "vi", "zh-CN"]


def _visible_focus(app, key):
    focused = app.focused
    assert isinstance(focused, Button) and focused.id == key
    rows = app.screen._compositor.render_strips()
    assert 0 <= focused.region.y < len(rows)
    # IDs and widget geometry alone miss an action clipped by its parent.
    assert "> " + str(focused.label) in rows[focused.region.y].text
    assert sum(row.text.strip().startswith("> ") for row in rows) == 1


def _first_detail(app, card):
    body = app.screen.query_one("#guard-body")
    text = app.screen.query_one("#guard-detail-start")
    assert body.region.y <= text.region.y < body.region.bottom
    row = app.screen._compositor.render_strips()[text.region.y].text.strip()
    assert row.startswith(card.details[:20]), (row, card.details)
    assert any("PgUp / PgDn" in r.text for r in app.screen._compositor.render_strips())


@pytest.mark.parametrize("locale", LOCALES)
@pytest.mark.asyncio
async def test_keyboard_native_card_flow(rig, locale, monkeypatch):
    optin, srv = rig
    old = active_locale()
    monkeypatch.setattr(view, "_device_name", lambda: "Design-Laptop")
    set_active_locale(locale)
    try:
        assert active_locale() == locale
        app = Host(optin.root)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            for item in (opt.SAFETY, opt.AI):
                card = app.guard._disclosure
                assert card and card.locale == locale and app.guard._row.item == item
                assert not app.screen.query("#guard-hints")
                assert getattr(app.focused, "id", None) == "guard-no"
                assert "Acme Team" in card.identity and "Design-Laptop" in card.identity
                if item == opt.AI:
                    assert "OpenRouter" in card.summary and "InferenceNet" in card.summary
                    assert "DeepSeek V4.1 Flash 1214" in card.summary
                buttons = list(app.screen.query("#guard-buttons Button"))
                assert len(buttons) == 3 and all(not b.disabled for b in buttons)
                assert all(
                    0 <= b.region.x < b.region.right <= 80 and b.region.bottom <= 24
                    for b in buttons
                )
                assert all(
                    left.region.bottom <= right.region.y
                    for left, right in zip(buttons, buttons[1:])
                )
                # A clipped privacy summary is not a reviewed disclosure. The
                # full text (not just the controls) must fit before Details.
                paint = "".join(s.text for s in app.screen._compositor.render_strips())

                def normalize(text: str) -> str:
                    return "".join(text.split())

                assert normalize(card.summary) in normalize(paint)
                _visible_focus(app, "guard-no")
                _capture(app, locale, item, "closed")
                app.clock += 1
                await pilot.press("tab", "enter")
                await pilot.pause()
                assert app.guard._expanded and getattr(app.focused, "id", None) == "guard-details"
                assert card.details in app.guard._body() and card.how_to_stop in app.guard._body()
                _visible_focus(app, "guard-details")
                _first_detail(app, card)
                _capture(app, locale, item, "details")
                app.clock += 1
                await pilot.press("tab")
                assert getattr(app.focused, "id", None) == "guard-yes"
                _visible_focus(app, "guard-yes")
                _capture(app, locale, item, "allow")
                await pilot.press("enter")
                await pilot.pause()
                assert item in srv.held
            assert app.guard._mode == "overview" and len(app.guard._receipts) == 2
            assert app.screen.query_one("#guard-hints").has_class("gap-above")
            assert not app.screen.query("#guard-stop-safety")
            assert len(app.screen.query("#guard-withdraw-0-work_safety_signals")) == 1
            stop = app.screen.query_one("#guard-withdraw-0-advisory_processor", Button)
            app.clock += 1
            stop.focus()
            await pilot.press("enter")
            await pilot.pause()
            # The stop opens its confirmation card first (design round 3, D2).
            assert app.guard._mode == "optional_stop" and opt.AI in srv.held
            app.clock += 1
            await pilot.press("tab", "enter")
            await pilot.pause()
            assert opt.AI not in srv.held and opt.SAFETY in srv.held
    finally:
        set_active_locale(old)


@pytest.mark.parametrize("locale", LOCALES)
@pytest.mark.asyncio
async def test_skip_then_expand_page_and_shrink(rig, locale, monkeypatch):
    optin, srv = rig
    old = active_locale()
    set_active_locale(locale)
    monkeypatch.setattr(view, "_device_name", lambda: "Design-Laptop")
    try:
        app = Host(optin.root)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.clock += 1
            await pilot.press("enter")
            await pilot.pause()
            assert app.guard._row.item == opt.AI and not app.guard._receipts
            card = app.guard._disclosure
            app.clock += 1
            await pilot.press("tab", "enter")
            await pilot.pause()
            _first_detail(app, card)
            _visible_focus(app, "guard-details")
            _capture(app, locale, opt.AI, "after-skip")
            body = app.screen.query_one("#guard-body")
            before = body.scroll_y
            await pilot.press("pagedown")
            await pilot.pause()
            assert body.scroll_y > before
            await pilot.press("end")
            await pilot.pause()
            assert body.scroll_y == body.max_scroll_y
            _capture(app, locale, opt.AI, "stop")
            await pilot.press("tab")
            _visible_focus(app, "guard-yes")
            await pilot.resize_terminal(40, 12)
            await pilot.pause()
            assert app.screen.query_one("#guard-yes", Button).disabled
            _capture(app, locale, opt.AI, "clipped-expanded")
            assert not any("PgUp" in r.text for r in app.screen._compositor.render_strips())
            _visible_focus(app, "guard-no")
            await pilot.press("tab")
            _visible_focus(app, "guard-details")
            app.clock += 1
            await pilot.press("enter")
            await pilot.pause()
            assert not app.guard._expanded
            assert app.screen.query_one("#guard-yes", Button).disabled
            _capture(app, locale, opt.AI, "clipped-closed")
            _visible_focus(app, "guard-details")
            await pilot.press("shift+tab")
            _visible_focus(app, "guard-no")
            await pilot.press("escape")
            assert optin.settings(choices.TENANT).prompt.item == opt.AI
            assert not srv.held and len(srv.grants) == 1
    finally:
        set_active_locale(old)


@pytest.mark.parametrize("theme", ["dark", "light", "mono"])
@pytest.mark.asyncio
async def test_visible_choice_cursor_both_directions(rig, theme, monkeypatch):
    from local_operator.tui.theme import current_theme, set_theme

    optin, srv = rig
    old = current_theme()
    if theme == "mono":
        monkeypatch.setenv("NO_COLOR", "1")
    else:
        set_theme(theme)
    try:
        app = Host(optin.root)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            for n, key in enumerate(
                ("guard-no", "guard-details", "guard-yes", "guard-details", "guard-no")
            ):
                if n:
                    await pilot.press("tab" if n <= 2 else "shift+tab")
                _visible_focus(app, key)
                _capture(app, theme, key, f"cursor-{n}")
            await pilot.press("escape")
            assert not srv.held
    finally:
        set_theme(old)


@pytest.mark.asyncio
async def test_short_screen_cannot_commit_a_clipped_card(rig):
    optin, srv = rig
    app = Host(optin.root)
    async with app.run_test(size=(40, 12)) as pilot:
        await pilot.pause()
        assert app.screen.query_one("#guard-yes", Button).disabled
        await pilot.press("escape")
        assert not srv.held


@pytest.mark.asyncio
async def test_typeahead_escape_and_non_human_no_grant(rig):
    optin, srv = rig
    for capable in (True, False):
        app = Host(optin.root, capable=capable)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            assert bool(app.screen.query("#guard-yes")) == capable
            if capable:
                app.screen.query_one("#guard-yes", Button).press()
                await pilot.pause()
                assert app.guard._row.item == opt.SAFETY
            await pilot.press("escape")
            assert not srv.held
    app = Host(optin.root)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        for item in (opt.SAFETY, opt.AI):
            assert app.guard._row.item == item and getattr(app.focused, "id", None) == "guard-no"
            app.clock += 1
            await pilot.press("enter")
            await pilot.pause()
        assert not srv.held and len(srv.grants) == 1
        app.clock += 1
        app.screen.query_one("#guard-review-0", Button).focus()
        await pilot.press("enter")
        await pilot.pause()
        assert app.guard._row.item == opt.SAFETY and getattr(app.focused, "id", None) == "guard-no"


def _shown(app, key):
    """A control painted on screen with its complete label, not just mounted."""
    button = app.screen.query_one(f"#{key}", Button)
    rows = app.screen._compositor.render_strips()
    r = button.region
    assert r.height >= 1 and 0 <= r.y and r.bottom <= len(rows), (key, r)
    assert r.right <= app.size.width, (key, r)
    # A narrow button may legitimately wrap onto a second row. Check the
    # whole label in its painted rows, including text below the first line.
    painted = "".join(rows[y].text for y in range(r.y, r.bottom))
    assert "".join(str(button.label).split()) in "".join(painted.split()), (key, painted)
    if button.compact and button.has_focus:
        assert painted.strip().startswith("> "), (key, painted)


async def _open(app, pilot, key):
    app.clock += 1
    app.screen.query_one(f"#{key}", Button).focus()
    await pilot.press("enter")
    await pilot.pause()


SAFETY_STOP, AI_STOP = "guard-withdraw-0-work_safety_signals", "guard-withdraw-0-advisory_processor"


@pytest.mark.parametrize("locale", LOCALES)
@pytest.mark.asyncio
async def test_overview_pins_typed_stops_and_confirms_them(rig, locale, monkeypatch):
    """Design round 3: D1 (stops and status on first paint) and D2 (confirmed stops)."""
    optin, srv = rig
    old = active_locale()
    set_active_locale(locale)
    monkeypatch.setattr(view, "_device_name", lambda: "Design-Laptop")
    try:
        app = Host(optin.root)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            for item in (opt.SAFETY, opt.AI):
                await _open(app, pilot, "guard-yes")
                assert item in srv.held
            assert app.guard._mode == "overview"
            for key in ("guard-close", "guard-stop", SAFETY_STOP, AI_STOP):
                _shown(app, key)
            paint = "".join(s.text for s in app.screen._compositor.render_strips())
            (state,) = app.guard._states
            assert "".join(view.indicator_text(state).split()) in "".join(paint.split())
            for receipt in app.guard._receipts:
                assert "".join(receipt.split()) in "".join(paint.split())
            _capture(app, locale, "overview", "80x24")
            held, grants = dict(srv.held), len(srv.grants)
            # One Enter opens the card with focus on Keep; Escape and Keep grant
            # and remove nothing, for both typed stops.
            for key, cancel in ((SAFETY_STOP, "escape"), (AI_STOP, "enter")):
                await _open(app, pilot, key)
                assert app.guard._mode == "optional_stop" and srv.held == held
                assert "Acme Team" in app.guard._title() + "".join(app.guard._body())
                assert getattr(app.focused, "id", None) == "guard-no"
                for control in ("guard-no", "guard-yes"):
                    _shown(app, control)
                assert app.screen.query_one("#guard-yes").has_class("guard-danger")
                _capture(app, locale, key, "confirm")
                app.clock += 1
                await pilot.press(cancel)
                await pilot.pause()
                assert app.guard._mode == "overview" and srv.held == held
                assert len(srv.grants) == grants
            await pilot.resize_terminal(40, 12)
            await pilot.pause()
            for key in ("guard-close", "guard-stop", SAFETY_STOP, AI_STOP):
                _shown(app, key)
            await _open(app, pilot, AI_STOP)
            _shown(app, "guard-no")
            await pilot.press("tab")
            _shown(app, "guard-yes")
            assert getattr(app.focused, "id", None) == "guard-yes"
            app.clock += 1
            await pilot.press("enter")
            await pilot.pause()
            assert set(srv.held) == {opt.SAFETY} and len(srv.grants) == grants + 1
            assert app.guard._mode == "overview" and not app.screen.query(f"#{AI_STOP}")
            _shown(app, "guard-review-0")
            # Tab through one focus cycle (including the scrollable body).
            footer = {b.id for b in app.screen.query("#guard-buttons Button")}
            assert {"guard-review-0", SAFETY_STOP} <= footer
            seen = set()
            for _ in range(len(footer) + 1):
                focused = app.focused
                if isinstance(focused, Button):
                    _shown(app, focused.id)
                    seen.add(focused.id)
                await pilot.press("tab")
            assert seen == footer
            _capture(app, locale, "overview", "40x12")
            await _open(app, pilot, SAFETY_STOP)
            assert getattr(app.focused, "id", None) == "guard-no"
            for control in ("guard-no", "guard-yes"):
                _shown(app, control)
            _capture(app, locale, SAFETY_STOP, "40x12")
            await pilot.press("escape")
            await pilot.resize_terminal(80, 24)
            await pilot.pause()
            _shown(app, "guard-review-0")
    finally:
        set_active_locale(old)


@pytest.mark.asyncio
async def test_ai_allowed_without_safety_claims_no_running_review(rig, monkeypatch):
    """D4: AI needs both choices; skipping safety must not yield "AI review is on"."""
    optin, srv = rig
    monkeypatch.setattr(view, "_device_name", lambda: "Design-Laptop")
    app = Host(optin.root)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _open(app, pilot, "guard-no")
        assert app.guard._row.item == opt.AI
        await _open(app, pilot, "guard-yes")
        assert set(srv.held) == {opt.AI} and app.guard._mode == "overview"
        assert optin.settings(choices.TENANT).authority is None
        on = view._t(view._keys.optional_ai_on(org="Acme Team", device="Design-Laptop"))
        assert on not in app.guard._body() and not app.guard._receipts
        assert not app.guard._message  # Saved, not failed.


@pytest.mark.asyncio
async def test_confirming_safety_stop_clears_stale_ai_receipt(rig, monkeypatch):
    optin, srv = rig
    monkeypatch.setattr(view, "_device_name", lambda: "Design-Laptop")
    app = Host(optin.root)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _open(app, pilot, "guard-yes")
        await _open(app, pilot, "guard-yes")
        assert len(app.guard._receipts) == 2
        await pilot.resize_terminal(40, 12)
        await pilot.pause()
        for key in ("guard-close", "guard-stop", SAFETY_STOP, AI_STOP):
            _shown(app, key)
        await _open(app, pilot, SAFETY_STOP)
        assert set(srv.held) == {opt.AI, opt.SAFETY}
        await _open(app, pilot, "guard-yes")
        assert set(srv.held) == {opt.AI} and optin.settings(choices.TENANT).authority is None
        off = view._t(view._keys.optional_safety_off(org="Acme Team", device="Design-Laptop"))
        assert app.guard._receipts == [off]
        _shown(app, AI_STOP)
        _shown(app, "guard-review-0")
