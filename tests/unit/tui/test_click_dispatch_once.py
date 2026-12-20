"""One click, one effect — through the real app, on every transcript block chain.

Textual runs EVERY ``on_click`` defined along a widget's MRO, most-derived
first, and only ``event.prevent_default()`` ends that walk
(``MessagePump._get_dispatch_methods``; ``event.stop()`` only ends the bubble
to the parent). A subclass handler that ALSO called ``super().on_click`` ran the
inherited handler once per level a second time. Measured on the real app before
the fix (design round 2, D8 on PR #5533):

* the bridge card's "Open in Radient console" link opened 3 times per click at
  80 and 120 columns (``TeamBridgeBlock`` -> ``ExpandableActionBlock`` ->
  ``TranscriptBlock``, each also reached by the walk);
* a click on the bridge card's header toggled it twice — a visible no-op, the
  card could not be collapsed or opened by mouse;
* a click on its "show more" row toggled the clamp AND collapsed the card;
* any link on an ``ExpandableActionBlock`` row opened twice.

Every assertion counts calls at the boundary (the browser opener, the toggle)
rather than the end state, because an even number of toggles is
indistinguishable from none by state alone. The opener is the same recorder
``tests/unit/tui/test_link_click.py`` installs on ``local_operator.mcp.auth``,
and the open runs in a worker, so each click is followed by a counted poll of
frames (no clock).
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from contextlib import asynccontextmanager
from typing import Any

import pytest
from rich.style import Style
from rich.text import Text

import local_operator.mcp.auth as auth_mod
from local_operator.team_bridge import types as bridge_types
from local_operator.tui.app import OperatorApp
from local_operator.tui.widgets import transcript as transcript_mod
from local_operator.tui.widgets.transcript import (
    ExpandableActionBlock,
    PeerMessageBlock,
    TeamBridgeBlock,
    TranscriptBlock,
)
from tests.unit.tui.test_app_pilot import FakeSession, _factory

VAULT = "vlt_" + "1" * 24
ITEM = "vit_" + "2" * 24
ROW_URL = "https://example.com/runbooks/rotate"


class _LinkedPeerRow(PeerMessageBlock):
    """A plain expandable row that paints one link, with no ``on_click`` of its own.

    No shipped ``ExpandableActionBlock`` besides the bridge card paints a link
    today (peer bodies render with ``hyperlinks=False``), but the two-level
    chain ``ExpandableActionBlock`` -> ``TranscriptBlock`` is the one every
    future linked row inherits, so it is exercised directly.
    """

    def _build_content(self, width: int) -> Text:
        row = super()._build_content(width)
        row.append("\n  ")
        row.append("the runbook", style=Style(underline=True, link=ROW_URL))
        return row


@asynccontextmanager
async def _app(monkeypatch, width: int):
    """The real app at ``width`` columns, the opener recorder and a toggle counter."""
    opened: list[str] = []

    async def _open(url: str) -> bool:
        opened.append(url)
        return True

    monkeypatch.setattr(auth_mod, "open_browser_quietly", _open)
    toggles: list[ExpandableActionBlock] = []
    real_toggle = ExpandableActionBlock.toggle_expanded

    def _counting_toggle(self: ExpandableActionBlock) -> bool:
        toggles.append(self)
        return real_toggle(self)

    monkeypatch.setattr(ExpandableActionBlock, "toggle_expanded", _counting_toggle)
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(width, 50)) as pilot:
        await pilot.pause()
        yield app, pilot, opened, toggles


async def _mount(app: Any, pilot: Any, block: TranscriptBlock) -> None:
    app._append_block(block)
    for _ in range(4):
        await pilot.pause()


async def _click(pilot: Any, block: TranscriptBlock, offset: tuple[int, int], opened=None) -> None:
    """Click, then give the open worker its frames (40, as test_link_click does).

    The poll does NOT stop at the first recorded open: the defect was extra
    opens after the first, so the full budget is always spent before counting.
    """
    await pilot.click(block, offset=offset)
    for _ in range(40 if opened is not None else 4):
        await pilot.pause()


def _cell_of(block: TranscriptBlock, url: str) -> tuple[int, int]:
    """The first widget cell whose resolved style links to ``url``.

    Found through ``link_at`` — the same resolution the click route runs — so
    the click lands on a painted link cell, never on a guessed offset.
    """
    for y in range(block.size.height):
        for x in range(block.size.width):
            if block.link_at(x, y) == url:
                return x, y
    raise AssertionError(f"{url!r} is not painted under any cell of {block!r}")


def _open_bridge_card(body: str = "hi", **kwargs: Any) -> TeamBridgeBlock:
    block = TeamBridgeBlock(
        "see the pill", {"name": "Ola"}, body_loader=lambda **_k: None, **kwargs
    )
    block._expanded = True
    block.set_class(True, block.EXPANDED_CLASS)
    block.apply_card_body(
        {
            "v": 1,
            "items": [{"message_id": "bcmsg_abc123", "state": "admitted", "body": body}],
            "more": 0,
        }
    )
    return block


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [80, 120])
async def test_bridge_card_console_link_opens_exactly_once(monkeypatch, width: int) -> None:
    """D8: one click on the pill link was three browser tabs."""
    pill = bridge_types.VaultItemPill(VAULT, ITEM)
    async with _app(monkeypatch, width) as (app, pilot, opened, toggles):
        card = _open_bridge_card(vault_items=(pill,))
        await _mount(app, pilot, card)
        # At both widths the clickable text is "Open in Radient console" (the
        # bare URL only fits beside the label from ~118 body columns).
        x, y = _cell_of(card, pill.console_url())
        await _click(pilot, card, (x, y), opened)
        assert opened == [pill.console_url()]
        # The link click is the link's, not also the row's expand/collapse.
        assert toggles == [] and card._expanded


@pytest.mark.asyncio
async def test_bridge_card_header_click_toggles_exactly_once(monkeypatch) -> None:
    """Two toggles per click left the card where it was: it could not be closed."""
    async with _app(monkeypatch, 100) as (app, pilot, opened, toggles):
        card = _open_bridge_card()
        await _mount(app, pilot, card)
        await _click(pilot, card, (4, 0))
        assert toggles == [card] and not card._expanded
        await _click(pilot, card, (4, 0))
        assert toggles == [card, card] and card._expanded
        assert opened == []


@pytest.mark.asyncio
async def test_bridge_card_show_more_click_keeps_the_card_open(monkeypatch) -> None:
    """The show-more row expands the clamp only; it used to collapse the card too."""
    async with _app(monkeypatch, 100) as (app, pilot, opened, toggles):
        card = _open_bridge_card(body="\n".join(f"line {i}" for i in range(30)))
        await _mount(app, pilot, card)
        row = card._show_more_row
        assert row > 0 and not card._body_show_all
        await _click(pilot, card, (6, row))
        assert card._body_show_all
        assert toggles == [] and card._expanded


@pytest.mark.asyncio
async def test_expandable_row_click_toggles_exactly_once(monkeypatch) -> None:
    """The plain two-level chain: one click, one expand; the next, one collapse."""
    async with _app(monkeypatch, 100) as (app, pilot, opened, toggles):
        row = PeerMessageBlock("a short note from a peer", {"name": "Ola"}, fold_width=100)
        await _mount(app, pilot, row)
        assert not row._expanded
        await _click(pilot, row, (4, 0))
        assert toggles == [row] and row._expanded
        await _click(pilot, row, (4, 0))
        assert toggles == [row, row] and not row._expanded


@pytest.mark.asyncio
async def test_a_link_on_an_expandable_row_opens_exactly_once(monkeypatch) -> None:
    """``ExpandableActionBlock`` -> ``TranscriptBlock``: was two opens per click."""
    async with _app(monkeypatch, 100) as (app, pilot, opened, toggles):
        row = _LinkedPeerRow("a short note from a peer", {"name": "Ola"}, fold_width=100)
        await _mount(app, pilot, row)
        # Opened the way a user opens it, so the link line is inside the row's
        # laid-out height (a collapsed peer row is exactly its summary line).
        await _click(pilot, row, (4, 0))
        assert toggles == [row] and row._expanded
        await _click(pilot, row, _cell_of(row, ROW_URL), opened)
        assert opened == [ROW_URL]
        # The link's click, not also the row's: still one toggle, still open.
        assert toggles == [row] and row._expanded


def _transcript_block_classes() -> set[type]:
    # Importing the app imports every module that defines a transcript block.
    seen: set[type] = set()
    pending = [TranscriptBlock]
    while pending:
        cls = pending.pop()
        for sub in cls.__subclasses__():
            if sub not in seen:
                seen.add(sub)
                pending.append(sub)
    return seen


def test_no_transcript_block_click_handler_re_dispatches_to_its_base() -> None:
    """The structural half: Textual already walks the MRO, so ``super()`` doubles.

    A source check rather than one behavioural test per block, because the
    defect is a calling pattern and a new block can reintroduce it on a path no
    behavioural test here clicks.
    """
    assert transcript_mod.TeamBridgeBlock in _transcript_block_classes()
    offenders = sorted(
        f"{cls.__module__}.{cls.__qualname__}"
        for cls in _transcript_block_classes() | {TranscriptBlock}
        if "on_click" in cls.__dict__ and _calls_super_on_click(cls.__dict__["on_click"])
    )
    assert offenders == []


def _calls_super_on_click(handler: Any) -> bool:
    """``super().on_click(...)`` as CODE, so a comment explaining the rule is not a hit."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(handler)))
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "on_click"
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Name)
        and node.func.value.func.id == "super"
        for node in ast.walk(tree)
    )


def test_the_super_call_detector_can_fire() -> None:
    """The structural test above is only as good as its detector; prove it bites."""

    class _Offender:
        def on_click(self, event: Any) -> None:
            # super().on_click(event) in a comment is not a call
            super().on_click(event)  # type: ignore[misc]

    class _Clean:
        def on_click(self, event: Any) -> None:
            """Never ``super().on_click(event)`` here."""

    assert _calls_super_on_click(_Offender.on_click)
    assert not _calls_super_on_click(_Clean.on_click)
