"""Settings asks BEFORE a change first turns Keenable on (PR #4832, round 3, M1).

Pinned on the REAL ``OperatorApp`` (so ``local_operator.tcss`` applies): the whole
disclosure is shown in a card before anything is saved; Cancel / Esc leave the
config byte-identical; Confirm saves; the card's text and buttons stay reachable at
80 and 60 columns.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from textual.content import Content
from textual.widgets import Button, Static

from local_operator import settings_io
from local_operator.config import ConfigManager
from local_operator.i18n.text import set_active_locale
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.keenable_confirm import KeenableConfirmScreen
from local_operator.tui.widgets.settings_view import SettingsView
from local_operator.web_search.providers import KEENABLE_SELECTION_NOTICE
from local_operator.web_search.service import load_search_settings, save_search_settings
from tests.unit.tui.test_app_pilot import FakeSession, _factory
from tests.unit.tui.test_settings_view import _select


@pytest.fixture(autouse=True)
def _scratch_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    from local_operator.tui.settings import settings_reload

    settings_reload()
    set_active_locale("en")
    yield tmp_path
    set_active_locale("en")


def _config_bytes(tmp_path: Path) -> bytes | None:
    path = tmp_path / "config.yml"
    return path.read_bytes() if path.exists() else None


def _providers(tmp_path: Path) -> list[str]:
    return [str(provider) for provider in load_search_settings(ConfigManager(tmp_path)).providers]


async def _edit_providers(app: OperatorApp, pilot: Any, text: str) -> SettingsView:
    app._open_settings_view()
    view = app.query_one(SettingsView)
    await pilot.pause()
    _select(view, "web_search.providers")
    view.action_activate()
    await pilot.pause()
    assert view.editing_key == "web_search.providers"
    view._buffer = text
    view._commit_edit()
    await pilot.pause()
    return view


def _card_text(screen: KeenableConfirmScreen) -> str:
    return str(screen.query_one("#keenable-confirm-text", Static).render())


@pytest.mark.asyncio
async def test_the_card_shows_the_whole_disclosure_before_anything_is_saved(tmp_path) -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        before = _config_bytes(tmp_path)
        view = await _edit_providers(app, pilot, "duckduckgo, keenable")
        assert isinstance(app.screen, KeenableConfirmScreen)
        assert _card_text(app.screen) == KEENABLE_SELECTION_NOTICE
        for clause in (
            "logs it and the returned results",
            "secrets or personal data",
            "billed",
            "local-operator search disable keenable",
            "/search disable keenable",
        ):
            assert clause in _card_text(app.screen)
        # Nothing is saved while the card is up, and the editor is still open.
        assert _config_bytes(tmp_path) == before
        assert view.editing_key == "web_search.providers"
        # Focus starts on Cancel: Enter alone never opts in.
        assert app.screen.focused is not None and app.screen.focused.id == "keenable-confirm-no"


@pytest.mark.asyncio
async def test_cancel_and_escape_leave_settings_byte_identical(tmp_path) -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        before = _config_bytes(tmp_path)
        view = await _edit_providers(app, pilot, "duckduckgo, keenable")
        await pilot.click("#keenable-confirm-no")
        await pilot.pause()
        assert not isinstance(app.screen, KeenableConfirmScreen)
        assert _config_bytes(tmp_path) == before
        assert view._notice == "Cancelled. No settings were changed."
        assert "keenable" not in _providers(tmp_path)

        view._commit_edit()
        await pilot.pause()
        assert isinstance(app.screen, KeenableConfirmScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, KeenableConfirmScreen)
        assert _config_bytes(tmp_path) == before


@pytest.mark.asyncio
async def test_confirm_saves_the_change_and_closes_the_editor(tmp_path) -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        view = await _edit_providers(app, pilot, "duckduckgo, keenable")
        await pilot.click("#keenable-confirm-yes")
        await pilot.pause()
        assert not isinstance(app.screen, KeenableConfirmScreen)
        assert _providers(tmp_path) == ["duckduckgo", "keenable"]
        assert view.editing_key is None


@pytest.mark.asyncio
async def test_a_non_activating_edit_shows_no_card(tmp_path) -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        view = await _edit_providers(app, pilot, "brave, duckduckgo")
        assert not isinstance(app.screen, KeenableConfirmScreen)
        assert _providers(tmp_path) == ["brave", "duckduckgo"]
        assert view.editing_key is None


@pytest.mark.asyncio
async def test_reset_that_would_activate_asks_first(tmp_path) -> None:
    manager = ConfigManager(tmp_path)
    settings = load_search_settings(manager)
    settings.providers = ["duckduckgo", "keenable"]
    settings.excluded_providers = ["keenable"]
    save_search_settings(manager, settings)
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        app._open_settings_view()
        view = app.query_one(SettingsView)
        await pilot.pause()
        _select(view, "web_search.excluded_providers")
        before = _config_bytes(tmp_path)
        view.action_reset()
        await pilot.pause()
        assert isinstance(app.screen, KeenableConfirmScreen)
        assert _config_bytes(tmp_path) == before

        await pilot.press("escape")
        await pilot.pause()
        assert _config_bytes(tmp_path) == before
        view.action_reset()
        await pilot.pause()
        await pilot.click("#keenable-confirm-yes")
        await pilot.pause()
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == []


@pytest.mark.asyncio
async def test_a_sibling_change_during_the_card_asks_again_for_the_fresh_state(tmp_path) -> None:
    """The prediction said 'activates' and the operator confirmed. Meanwhile the state
    moved so the recheck under the lock disagrees in the OTHER direction: the write
    still lands once, and nothing is saved without a card for an activation."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        manager = ConfigManager(tmp_path)
        settings = load_search_settings(manager)
        settings.excluded_providers = ["keenable"]
        save_search_settings(manager, settings)
        # The page predicts NO activation (keenable is excluded) ...
        app._open_settings_view()
        view = app.query_one(SettingsView)
        await pilot.pause()
        _select(view, "web_search.providers")
        view.action_activate()
        await pilot.pause()
        view._buffer = "duckduckgo, keenable"
        # ... then a sibling clears the exclusion before the commit.
        settings_io.write_setting(
            ConfigManager(tmp_path), settings_io.BY_KEY["web_search.excluded_providers"], []
        )
        view._commit_edit()
        await pilot.pause()
        assert isinstance(app.screen, KeenableConfirmScreen)
        assert "keenable" not in _providers(tmp_path)


@pytest.mark.asyncio
async def test_state_that_changes_after_the_card_is_shown_brings_the_card_back(tmp_path) -> None:
    """The card is on screen; the stored state moves; the operator presses Confirm.

    That yes was for the state the card described, so nothing is saved and the card
    is shown again for the state now on disk. Only a second Confirm saves."""
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        view = await _edit_providers(app, pilot, "duckduckgo, keenable")
        first = app.screen
        assert isinstance(first, KeenableConfirmScreen)
        # Another process changes the exclusions while the first card is open.
        settings_io.write_setting(
            ConfigManager(tmp_path), settings_io.BY_KEY["web_search.excluded_providers"], ["brave"]
        )
        await pilot.click("#keenable-confirm-yes")
        await pilot.pause()
        assert isinstance(app.screen, KeenableConfirmScreen)
        assert app.screen is not first
        assert "keenable" not in _providers(tmp_path)
        assert load_search_settings(ConfigManager(tmp_path)).excluded_providers == ["brave"]

        await pilot.click("#keenable-confirm-yes")
        await pilot.pause()
        assert not isinstance(app.screen, KeenableConfirmScreen)
        assert _providers(tmp_path) == ["duckduckgo", "keenable"]
        assert view.editing_key is None


@pytest.mark.asyncio
async def test_a_stale_confirm_can_be_cancelled_and_stores_nothing(tmp_path) -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        await _edit_providers(app, pilot, "duckduckgo, keenable")
        settings_io.write_setting(
            ConfigManager(tmp_path), settings_io.BY_KEY["web_search.excluded_providers"], ["brave"]
        )
        await pilot.click("#keenable-confirm-yes")
        await pilot.pause()
        before = _config_bytes(tmp_path)
        await pilot.click("#keenable-confirm-no")
        await pilot.pause()
        assert not isinstance(app.screen, KeenableConfirmScreen)
        assert _config_bytes(tmp_path) == before
        assert "keenable" not in _providers(tmp_path)


def _rendered_rows(screen: KeenableConfirmScreen, width: int) -> list[str]:
    """The disclosure as the card wraps it at its real inner width."""
    inner = screen.query_one("#keenable-confirm-text", Static).size.width
    return [str(line) for line in Content(screen.body_text()).wrap(max(1, inner))]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (60, 24), (48, 20)])
async def test_the_card_stays_complete_and_operable_when_narrow(tmp_path, size) -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        await _edit_providers(app, pilot, "duckduckgo, keenable")
        screen = app.screen
        assert isinstance(screen, KeenableConfirmScreen)
        await pilot.pause()
        width, height = size
        # The card fits the screen and BOTH buttons are fully on it.
        for button_id in ("keenable-confirm-yes", "keenable-confirm-no"):
            region = screen.query_one(f"#{button_id}", Button).region
            assert region.right <= width and region.bottom <= height, (button_id, region, size)
            assert region.width > 0 and region.height > 0
        # Nothing is cut: the wrapped rows, joined, are the whole notice (the body
        # scrolls when the screen is short, it never clips).
        rows = _rendered_rows(screen, width)
        # (compared without whitespace: a URL longer than the card folds mid-word)
        assert "".join("".join(rows).split()) == "".join(KEENABLE_SELECTION_NOTICE.split())
        body = screen.query_one("#keenable-confirm-body")
        assert body.region.right <= width
        assert body.virtual_size.height >= len(rows)


@pytest.mark.asyncio
async def test_a_short_terminal_scrolls_the_disclosure_by_keyboard(tmp_path) -> None:
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()
        await _edit_providers(app, pilot, "duckduckgo, keenable")
        screen = app.screen
        assert isinstance(screen, KeenableConfirmScreen)
        body = screen.query_one("#keenable-confirm-body")
        assert body.max_scroll_y > 0  # the 60x24 card cannot show it all at once
        for _ in range(4):
            await pilot.press("pagedown")
            await pilot.pause()
        assert (
            body.scroll_y == body.max_scroll_y
        )  # the last clause (how to turn it off) is reachable
        await pilot.press("pageup")
        await pilot.pause()
        assert body.scroll_y < body.max_scroll_y
        # Focus never left the safe default.
        assert screen.focused is not None and screen.focused.id == "keenable-confirm-no"
