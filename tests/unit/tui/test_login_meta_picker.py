"""``/login meta`` reaches the pay-as-you-go ``meta`` provider, not Muse Code.

Wave-1 review M-1: ``meta-muse`` carries the search alias ``meta``, which scored
the same as the new provider's exact id, and the tie fell to list order --
subscriptions first. The picker's highlighted row is what Enter completes to,
so ``/login meta`` + Enter + Enter started the Muse Code device login. These
pilots TYPE the command into a real ``OperatorApp`` (so the picker opens and
decides, as it does for a user) over the real registry and provider controller;
only the login flow itself is replaced by a recorder, so no network is touched.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from local_operator.tui.app import OperatorApp
from local_operator.tui.autocomplete import ArgumentChoice, match_choices
from tests.unit.tui.test_app_pilot import _factory
from tests.unit.tui.test_login_key_prompt import (
    _boot,
    _controller,
    _LoginSession,
    _notices,
    _PromptHost,
    _rendered,
    _track_controllers,
)


async def _type_and_submit(pilot, text: str) -> None:
    for char in text:
        await pilot.press({" ": "space", "/": "slash"}.get(char, char))
    await pilot.pause()
    # The keystrokes the review reproduced the defect with (Enter, Enter). An
    # id typed IN FULL is unambiguous, so the FIRST Enter already completes and
    # runs it (the editor's picker Enter rule, D16); only an ambiguous prefix
    # needs the second. In a real flow that second Enter lands on the empty
    # paste-key prompt and cancels it; here ``_login_flow`` is a recorder, so it
    # lands nowhere and the assertion reads only which provider was started.
    await pilot.press("enter")
    await pilot.pause()
    await pilot.press("enter")


async def _login_via_picker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, typed: str
) -> tuple[list[str], list[str]]:
    started: list[str] = []

    async def record(self: OperatorApp, provider: str) -> None:
        started.append(provider)

    monkeypatch.setattr(OperatorApp, "_login_flow", record)
    with _track_controllers():
        controller = _controller(tmp_path)
        app = OperatorApp(lambda: _factory(_LoginSession()), provider_controller=controller)
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            await _type_and_submit(pilot, typed)
            for _ in range(40):
                await pilot.pause()
                await asyncio.sleep(0.01)
                if started:
                    break
            notices = _notices(app)
    return started, notices


@pytest.mark.asyncio
async def test_login_meta_through_the_picker_reaches_the_meta_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, notices = await _login_via_picker(tmp_path, monkeypatch, "/login meta")
    assert started == ["meta"], notices
    assert any("connecting Meta Model API…" in note for note in notices), notices
    assert not any("Muse Code" in note for note in notices), notices


@pytest.mark.asyncio
async def test_login_meta_muse_still_reaches_muse_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, notices = await _login_via_picker(tmp_path, monkeypatch, "/login meta-muse")
    assert started == ["meta-muse"], notices
    assert any("connecting Muse Code…" in note for note in notices), notices


@pytest.mark.asyncio
async def test_login_muse_still_finds_muse_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, notices = await _login_via_picker(tmp_path, monkeypatch, "/login muse")
    assert started == ["meta-muse"], notices
    assert any("connecting Muse Code…" in note for note in notices), notices


def test_an_exact_name_outranks_an_exact_alias_whatever_the_list_order() -> None:
    """The general rule, independent of the Meta rows.

    The alias-holder is listed FIRST, as subscriptions are in the login list,
    so list order alone would pick it.
    """
    aliased = ArgumentChoice("meta-muse", "Muse Code", aliases=("muse", "meta"))
    exact = ArgumentChoice("meta", "Meta Model API", aliases=("ember",))
    assert [name for name, _ in match_choices("meta", [aliased, exact])] == ["meta", "meta-muse"]
    # Case-insensitive, like the scorer.
    assert match_choices("META", [aliased, exact])[0][0] == "meta"
    # The alias still FINDS its choice when no name is typed exactly.
    assert [name for name, _ in match_choices("muse", [aliased, exact])] == ["meta-muse"]
    # Equal non-exact scores keep list order (the tier is otherwise flat).
    first = ArgumentChoice("alpha-one", "A1")
    second = ArgumentChoice("alpha-two", "A2")
    assert [name for name, _ in match_choices("alpha", [first, second])] == [
        "alpha-one",
        "alpha-two",
    ]


@pytest.mark.asyncio
async def test_a_product_named_api_is_not_asked_for_an_api_api_key() -> None:
    """Wave-1 review n-1: ``Paste your Meta Model API API key``."""
    app = _PromptHost()
    async with app.run_test(size=(100, 20)) as pilot:
        block = await app.open_prompt("Meta Model API")
        await pilot.pause()
        text = _rendered(block)
        assert "Paste your Meta Model API key" in text
        assert "API API" not in text
        # Every other provider keeps the full noun.
        other = await app.open_prompt("Alibaba Cloud")
        await pilot.pause()
        assert "Paste your Alibaba Cloud API key" in _rendered(other)


@pytest.mark.asyncio
async def test_first_run_login_picker_exposes_openrouter_and_kimi_code_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real OperatorApp login choices over an empty store (first-run parity)."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("KIMI_API_KEY", raising=False)
    with _track_controllers():
        controller = _controller(tmp_path)
        app = OperatorApp(lambda: _factory(_LoginSession()), provider_controller=controller)
        async with app.run_test(size=(100, 30)) as pilot:
            await _boot(pilot, app)
            choices = app._login_choices()
    names = {c.name for c in choices}
    assert "openrouter" in names and "openrouter-key" in names

    or_matches = [name for name, _ in match_choices("open router", choices)]
    assert or_matches[0] == "openrouter"
    assert "openrouter-key" in or_matches
    assert match_choices("openrouter", choices)[0][0] == "openrouter"
    assert match_choices("kimi code", choices)[0][0] == "kimi"
    assert match_choices("kimi-code", choices)[0][0] == "kimi"

    # Typing `/login openrouter` + Enter launches OpenRouter's browser OAuth flow
    # (`openrouter`), never its API-key paste flavour (`openrouter-key`).
    started, notices = await _login_via_picker(tmp_path, monkeypatch, "/login openrouter")
    assert started == ["openrouter"], notices
