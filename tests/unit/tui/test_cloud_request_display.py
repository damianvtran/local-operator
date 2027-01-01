"""Mounted TUI layout regressions for consent wording and explicit revision."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from textual.app import App, ComposeResult

from local_operator.harness.types import AskQuestion
from local_operator.remote_compute.cloud_client import CloudStreamEvent
from local_operator.remote_compute.cloud_tiers import CLOUD_BRAND
from local_operator.server.utils.cloud_facade import CloudSessionFacade
from local_operator.server.utils.cloud_request_view import CloudRequestView
from local_operator.tui.cloud_requests import queue_summary, terminal_rows
from local_operator.tui.widgets.ask_picker import AskPickerScreen
from local_operator.tui.widgets.ask_queue import AskBar, AskQueueList, ask_rows
from tests.unit.server.test_cloud_owner_requests import (
    SID,
    approval_item,
    ask_item,
    page,
)


class _Dock(App[None]):
    CSS = "Screen {padding: 0 1;} AskBar {margin: 0 1; width: 1fr; height: 1;}"

    def compose(self) -> ComposeResult:
        yield AskBar()


@pytest.mark.asyncio
async def test_whole_disclosure_outbids_shortcuts_and_never_promises_an_answer():
    # Load source fixtures, not the active locale. Coverage includes catalogues
    # awaiting their independent audit without activating a held language.
    base = Path(__file__).parents[3] / "local_operator/i18n/catalogues"
    catalogues = [json.loads(p.read_text()) for p in base.glob("*/tui.cloud_requests.json")]
    assert catalogues
    app = _Dock()
    async with app.run_test(size=(60, 24)) as pilot:
        bar = app.query_one(AskBar)
        bar.set_state(count=1, expanded=False)
        for cols in (60, 80, 32):
            await pilot.resize_terminal(cols, 24)
            await pilot.pause()
            assert bar.size.width == cols - 4
            for catalogue in catalogues:
                for suffix in ("receipt.delivering", "card.legacy", "card.original"):
                    text = catalogue["tui.cloud_requests." + suffix]
                    bar.set_state(count=1, expanded=False, summary=text)
                    line = bar.render().plain
                    assert "click to answer" not in line
                    assert text in line or (cols == 32 and CLOUD_BRAND in line)
                    assert "…" not in line
        view = CloudRequestView(SID)
        gate = approval_item()["gate"]
        view.legacy(
            {
                "pending_gates": [gate, dict(gate, request_id="0000111122223333")],
                "pending_gates_total": 2,
                "asks_open": 0,
                "asks": [],
            }
        )
        rows = terminal_rows(view)
        assert all(row.read_only and not row.urgent for row in rows)
        for cols in (60, 80):
            await pilot.resize_terminal(cols, 24)
            await pilot.pause()
            bar.set_state(count=2, expanded=False, summary=queue_summary(view, rows))
            assert "Older runner" in bar.render().plain
            assert "click to answer" not in bar.render().plain
        protected = dict(approval_item(), actions=[], reason="requires_original_device")
        view.apply(page(protected, ask_item()))
        rows = terminal_rows(view)
        bar.set_state(count=2, expanded=False, summary=queue_summary(view, rows))
        assert "click to view" in bar.render().plain and "Waiting: 2" in bar.render().plain


def _unavailable() -> dict[str, object]:
    item = dict[str, object](
        approval_item(),
        id="r_lost",
        actions=[],
        state="unavailable",
        reason="requires_original_device",
    )
    item.pop("binding")
    return item


@pytest.mark.parametrize("availability", ["legacy", "live"])
def test_unavailable_receipt_is_history_without_authority(availability):
    from local_operator.tui.widgets.ask_queue import settled_chip

    view = CloudRequestView(SID)
    item = _unavailable()
    view.apply(dict(page(item), availability=availability, asks_open=0, pending_count=0))
    rows = terminal_rows(view)
    (row,) = rows
    assert row.settled and row.read_only and not row.urgent
    assert not (row.can_decline or row.can_dismiss or row.can_revise or row.answerable)
    assert view.waiting == 0 and not view.store.state.pending_gates
    assert "unavailable" in settled_chip(row)[0] and "unavailable" in queue_summary(view, rows)
    assert row.card_title == row.receipt_label == settled_chip(row)[0]
    item_id = item["id"]
    assert isinstance(item_id, str)
    assert not view.cards[item_id].offer.actions
    blocking = dict[str, object](approval_item(), id="r_question", kind="blocking_ask", actions=[])
    gate = blocking["gate"]
    assert isinstance(gate, dict)
    gate["kind"] = "ask"
    view.apply(
        dict(
            page(approval_item(), ask_item(), blocking, item),
            availability=availability,
            pending_count=2,
            set_revision="mixed",
        )
    )
    rows = terminal_rows(view)
    assert len(rows) == 4 and sum(r.settled for r in rows) == 1 and view.waiting == 3


def test_only_a_cloud_facade_supplies_the_live_request_view():
    from types import SimpleNamespace

    from local_operator.tui.app import _cloud_request_view

    client: Any = object()
    facade = CloudSessionFacade(SID, client=client)
    assert _cloud_request_view(facade) is facade.cloud_requests
    # A local/attached session, even one with matching attributes and id,
    # cannot supply bindings or an alternate answer channel by duck typing.
    lookalike = SimpleNamespace(session_id=facade.session_id, cloud_requests=facade.cloud_requests)
    assert _cloud_request_view(lookalike) is None
    assert _cloud_request_view(None) is None


@pytest.mark.asyncio
async def test_second_page_draft_survives_transcript_and_unavailable_opens_read_only(monkeypatch):
    from local_operator.tui import ask_open_policy
    from local_operator.tui.app import OperatorApp
    from tests.unit.tui.conftest import await_booted
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    monkeypatch.setattr(ask_open_policy, "AUTO_OPEN", False)
    calls = []
    prefix = dict(page(approval_item()), complete=False, total=2, next_cursor="tail")
    question = ask_item()
    question["ask"]["questions"][0]["options"].append({"label": "List"})

    class Owner:
        async def stream(self, sid, *, cursor=None):
            yield CloudStreamEvent(
                "snapshot", {"session_id": sid, "version": 1, "epoch": "e1", "requests_v1": prefix}
            )
            await asyncio.Event().wait()

        async def list_requests(self, sid, *, cursor=None):
            calls.append(cursor)
            return prefix if not cursor else dict(page(question), total=2)

    owner: Any = Owner()
    facade = CloudSessionFacade(SID, client=owner, summary={"session_id": SID, "status": "running"})
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(112, 32)) as pilot:
        await await_booted(app, pilot)
        await app._adopt_built_viewer(facade)
        await pilot.pause()
        await pilot.pause()
        tail = next(r for r in app._ask_rows if r.head_question == "Which format?")
        app._expand_asks(ask_id=tail.ask_id)
        await pilot.pause()
        await pilot.press("3", "h", "i")
        picker = app._ask_card
        assert picker and picker.state.typed == "hi"
        before = list(calls)
        facade._handle_stream_event(CloudStreamEvent("projection", {"requests_v1": dict(prefix)}))
        await pilot.pause()
        assert app._ask_card is picker and picker.state.typed == "hi" and calls == before
        await pilot.press("escape")
        terminal = dict(page(_unavailable()), set_revision="terminal", pending_count=0, asks_open=0)
        facade._handle_stream_event(CloudStreamEvent("projection", {"requests_v1": terminal}))
        await pilot.pause()
        bar = app.query_one(AskBar)
        assert bar.display and bar.count == 0 and "unavailable" in bar.render().plain
        await pilot.press("f4")
        listing = app.query_one(AskQueueList)
        assert "unavailable" in listing.render().plain and "enter view" in listing.render().plain
        await pilot.press("enter")
        assert app._ask_card and app._ask_card.read_only
        await pilot.press("d", "x", "1", "enter")
        assert facade.cloud_requests.waiting == 0 and calls == before
        await facade.dispose()


@pytest.mark.asyncio
async def test_edit_has_no_default_even_after_resize():
    chosen = []
    question = AskQuestion.model_validate(
        {
            "id": "format",
            "question": "Which format?",
            "recommended": 0,
            "options": [{"label": "Table"}, {"label": "List"}],
        }
    )

    class Picker(App[None]):
        def compose(self) -> ComposeResult:
            yield AskPickerScreen(
                [question],
                chosen.append,
                require_selection=True,
                persistent_title=True,
                title="Edit reply",
            )

    async with Picker().run_test(size=(60, 20)) as pilot:
        await pilot.press("enter")
        await pilot.resize_terminal(80, 24)
        await pilot.press("enter")
        assert not chosen
        await pilot.press("2", "enter")
        assert chosen == [{"format": ["List"]}]


@pytest.mark.asyncio
async def test_hover_does_not_move_the_target_out_from_under_a_click():
    view = CloudRequestView(SID)
    gates = [dict(approval_item(), id=f"g{n}") for n in range(5)]
    view.apply(dict(page(*gates, ask_item()), pending_count=5))
    rows = terminal_rows(view)
    picked = []

    class Queue(App[None]):
        CSS = "AskQueueList {padding: 1 1; height: auto;}"

        def compose(self) -> ComposeResult:
            yield AskQueueList(rows)

        def on_ask_queue_list_picked(self, event: AskQueueList.Picked):
            picked.append(event.ask_id)

    async with Queue().run_test(size=(60, 20)) as pilot:
        listing = pilot.app.query_one(AskQueueList)
        assert listing.region.y >= 0 and listing.region.height <= 7
        await pilot.hover(listing, offset=(8, 5))
        await pilot.pause()
        await pilot.click(listing, offset=(8, 5))
        assert picked == [rows[3].ask_id]


@pytest.mark.asyncio
async def test_resize_refits_only_the_apps_toast_when_a_framework_toast_is_mounted(monkeypatch):
    from textual.notifications import Notification
    from textual.widgets._toast import Toast as FrameworkToast

    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.toast import Toast
    from tests.unit.tui.conftest import await_booted
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(80, 24)) as pilot:
        await await_booted(app, pilot)
        notice = app.query_one(Toast)
        notice.show("Receipt", duration_ms=30000)
        foreign = FrameworkToast(Notification(message="Saved screenshot", timeout=100))
        await app.screen.mount(foreign)
        await pilot.pause()
        calls = []
        refit = notice.refit

        def observed_refit():
            calls.append(notice)
            refit()

        monkeypatch.setattr(notice, "refit", observed_refit)
        app._sync_overlay_layout(force=True)
        assert calls == [notice] and foreign.is_mounted and foreign.display


@pytest.mark.asyncio
async def test_live_toast_keeps_its_negation_after_viewport_shrink():
    from local_operator.tui.app import OperatorApp
    from local_operator.tui.widgets.toast import Toast
    from tests.unit.tui.conftest import await_booted
    from tests.unit.tui.test_app_pilot import FakeSession, _factory

    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(80, 24)) as pilot:
        await await_booted(app, pilot)
        text = "Radient Cloud · Answered · delivering · not approval"
        notice = app.query_one(Toast)
        notice.show(text, duration_ms=30000)
        await pilot.pause()
        await pilot.resize_terminal(60, 24)
        await pilot.pause()
        assert notice.region.right <= 59
        assert any(text in row.text for row in app.screen._compositor.render_strips())


def test_multiline_summary_keeps_one_line_per_row_and_full_question():
    rows = ask_rows([{"ask_id": "a-1234", "questions": [{"question": "bash\ncheck\nsecond"}]}])
    assert rows[0].head_question == "bash check second"
    assert rows[0].questions[0]["question"] == "bash\ncheck\nsecond"
    assert AskQueueList(rows, now_ms=0)._line_owners(56) == [("row", 0)]
