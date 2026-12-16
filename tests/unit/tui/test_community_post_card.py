"""The agent-post approval card never approves text the owner has not seen whole (R1-5).

Driven through the REAL ``OperatorApp`` and the gate it installs on the
session, the way a ``community_post`` tool call reaches it: the card keeps the
audience and "shown as your own post" rows above the text, ``y`` on a cut card
opens the whole post (``CommunityPostScreen``: pinned header, scrolling text)
instead of approving, and only once that screen has been scrolled to its end
does ``y`` allow. Rendered frames: ``scripts/community_shot.py post-card-*``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from rich.text import Text
from textual.widgets import Static

from local_operator.community.agent_ops import post_card
from local_operator.harness.approval import COMMUNITY_POST_GATE, MUSIC_UPLOAD_GATE
from local_operator.harness.bridge_egress import bridge_card_notice
from local_operator.paths import CONFIG_DIR_ENV
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets.approval import ApprovalPrompt
from local_operator.tui.widgets.community_post_view import CommunityPostScreen
from tests.unit.tui.test_app_pilot import _factory
from tests.unit.tui.test_approvals_ux import GatedSession, _boot, _gate, _wait_prompt

LONG = "\n".join(f"Step {i}: " + "run the doctor and paste what it says. " * 4 for i in range(20))


@pytest.fixture(autouse=True)
def config_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    return tmp_path


def _card_text(text: str) -> str:
    return post_card(community="LOC", channel="#help", text=text, tainted=False)


async def _settle(pilot, rounds: int = 4) -> None:
    for _ in range(rounds):
        await pilot.pause()


@pytest.mark.asyncio
async def test_paid_upload_all_affirmative_routes_require_the_whole_consent() -> None:
    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(60, 20)) as pilot:
        await _boot(pilot, app)
        app._set_approve_all(False)
        gate = _gate(session)
        terms = "Upload “" + "long/path/" * 80 + "”?\nFee and rights\nSHA-256: immutable"
        pending = asyncio.ensure_future(gate(MUSIC_UPLOAD_GATE, terms, bridge_latched=True))
        await _wait_prompt(pilot, app)
        card = app.query(ApprovalPrompt).first()
        lines = "\n".join(card.render_lines_for_test())
        assert "expand" in lines and "Deny" in lines and "SHA-256" not in lines
        assert card.question.question == f"{bridge_card_notice(session)}\n{terms}"
        for route in ("enter", "click", "y", "composer", "host"):
            if route == "click":
                await pilot.click(card._body, offset=(2, card._line_rows.index(0)))
            elif route == "composer":
                card.answer_from_key("y")
            elif route == "host":
                card.resolve(True)
            else:
                await pilot.press(route)
            await _settle(pilot)
            viewer = app.screen
            assert isinstance(viewer, CommunityPostScreen) and not viewer.read_to_end
            # Assert on the renderable, not the detail view's storage format.
            assert not viewer.query("#post-view-head")
            body = viewer.query_one("#post-view-body", Static).content
            assert isinstance(body, Text) and body.plain == card.question.question
            await pilot.press("y", "enter")
            assert not pending.done()
            if route == "host":
                await pilot.press("end")
                await _settle(pilot)
                assert viewer.read_to_end
            await pilot.press("escape")
            await _settle(pilot)
            assert not pending.done()
        assert "Allow" in "\n".join(card.render_lines_for_test())
        await pilot.press("enter")
        assert await asyncio.wait_for(pending, 3) is True


@pytest.mark.asyncio
async def test_clipped_upload_can_always_be_denied_immediately() -> None:
    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await _boot(pilot, app)
        app._set_approve_all(False)
        pending = asyncio.ensure_future(_gate(session)(MUSIC_UPLOAD_GATE, LONG))
        await _wait_prompt(pilot, app)
        await pilot.press("n")
        assert await asyncio.wait_for(pending, 3) is False


@pytest.mark.asyncio
async def test_upload_follows_live_auto_without_mounting_or_notifying(monkeypatch) -> None:
    from unittest.mock import Mock

    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await _boot(pilot, app)
        gate = _gate(session)
        pending_notice = Mock()
        monkeypatch.setattr(app, "_notify_mobile_approval_pending", pending_notice)
        # A fresh implicit default without a foreground witness cannot send,
        # and cannot substitute a fallback card. An explicit grant can send.
        app._set_approve_all(True, scope="global", implicit=True)
        assert not await asyncio.wait_for(gate(MUSIC_UPLOAD_GATE, LONG), 3)
        app._set_approve_all(True)
        assert await asyncio.wait_for(gate(MUSIC_UPLOAD_GATE, LONG), 3)
        pending_notice.assert_not_called()
        assert not app.query(ApprovalPrompt)

        app._set_approve_all(False)
        pending = asyncio.ensure_future(gate(MUSIC_UPLOAD_GATE, LONG))
        await _wait_prompt(pilot, app)
        card = app.query_one(ApprovalPrompt)
        assert card.answer_keys() == {"y", "n"}
        await pilot.press("y")
        assert isinstance(app.screen, CommunityPostScreen) and not pending.done()
        app._set_approve_all(True)
        assert await asyncio.wait_for(pending, 3)
        await _settle(pilot)
        assert not isinstance(app.screen, CommunityPostScreen)
        assert not app.query(ApprovalPrompt) and card.answer is None
        pending_notice.assert_called_once_with(card)
        app._deny_queued_approvals()
        assert not await gate(MUSIC_UPLOAD_GATE, LONG)
        pending_notice.assert_called_once()


@pytest.mark.asyncio
async def test_short_post_on_a_roomy_card_allows_in_one_key() -> None:
    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(110, 34)) as pilot:
        await _boot(pilot, app)
        pending = asyncio.ensure_future(_gate(session)(COMMUNITY_POST_GATE, _card_text("hi all")))
        await _wait_prompt(pilot, app)
        card = app.query(ApprovalPrompt).first()
        assert not card._detail_unread()
        await pilot.press("y")
        assert await asyncio.wait_for(pending, 3) is True


@pytest.mark.asyncio
async def test_cut_post_needs_reading_to_the_end_before_allow() -> None:
    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await _boot(pilot, app)
        pending = asyncio.ensure_future(_gate(session)(COMMUNITY_POST_GATE, _card_text(LONG)))
        await _wait_prompt(pilot, app)
        card = app.query(ApprovalPrompt).first()
        lines = "\n".join(card.render_lines_for_test())
        assert "Audience" in lines and "Shown as your own post" in lines
        assert "Deny" in lines, "the answers stay on the card"
        # Design review D2: the header-only card says the post is hidden and
        # what y does, instead of a bare "…" and an "Allow" it will not give.
        assert "… v reads the post" in lines
        assert "Read the post, then allow" in lines

        await pilot.press("y")
        await _settle(pilot)
        assert not pending.done(), "y on an unread cut post must not approve"
        viewer = app.screen
        assert isinstance(viewer, CommunityPostScreen) and not viewer.read_to_end
        await pilot.press("y")  # a habitual second press does nothing here
        await _settle(pilot, 2)
        assert not pending.done()

        await pilot.press("escape")  # back without reading: still unread
        await _settle(pilot)
        assert not isinstance(app.screen, CommunityPostScreen)
        await pilot.press("y")
        await _settle(pilot)
        assert not pending.done() and isinstance(app.screen, CommunityPostScreen)

        await pilot.press("end")
        await _settle(pilot)
        assert app.screen.read_to_end  # type: ignore[attr-defined]
        await pilot.press("escape")
        await _settle(pilot)
        relabelled = "\n".join(card.render_lines_for_test())
        assert "Read the post, then allow" not in relabelled and "Allow" in relabelled
        await pilot.press("y")
        assert await asyncio.wait_for(pending, 3) is True


@pytest.mark.asyncio
async def test_deny_stays_one_key_on_an_unread_post() -> None:
    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(80, 24)) as pilot:
        await _boot(pilot, app)
        pending = asyncio.ensure_future(_gate(session)(COMMUNITY_POST_GATE, _card_text(LONG)))
        await _wait_prompt(pilot, app)
        await pilot.press("n")
        assert await asyncio.wait_for(pending, 3) is False


@pytest.mark.asyncio
async def test_roomy_card_names_the_hidden_rows_and_the_key() -> None:
    session = GatedSession()
    app = OperatorApp(lambda: _factory(session))
    async with app.run_test(size=(110, 34)) as pilot:
        await _boot(pilot, app)
        pending = asyncio.ensure_future(_gate(session)(COMMUNITY_POST_GATE, _card_text(LONG)))
        await _wait_prompt(pilot, app)
        card = app.query(ApprovalPrompt).first()
        assert card._detail_unread()
        assert any("v reads it all" in row for row in card.render_lines_for_test())
        await pilot.press("v")
        await _settle(pilot)
        assert isinstance(app.screen, CommunityPostScreen)
        await pilot.press("escape")
        await _settle(pilot)
        await pilot.press("n")
        assert await asyncio.wait_for(pending, 3) is False
