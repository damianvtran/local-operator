"""Cloud owner projection: ordinary legacy asks, partial sets and answer provenance."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from local_operator.remote_compute import cloud_request_wire as wire
from local_operator.remote_compute.cloud_client import CloudStreamEvent
from local_operator.server.utils.cloud_facade import CloudSessionFacade
from local_operator.server.utils.cloud_request_view import CloudRequestView
from local_operator.tui.cloud_requests import (
    picker_action,
    queue_summary,
    request_outcome,
    terminal_rows,
)
from tests.unit.server.test_cloud_owner_requests import SID, approval_item, ask_item, page, receipt


def test_legacy_independent_gate_survives_questions_and_exact_zeros():
    view = CloudRequestView(SID)
    gate = dict(approval_item()["gate"], kind="ask")
    view.legacy({"pending": gate, "pending_count": 1, "asks": [ask_item()["ask"]], "asks_open": 1})
    assert [card.item["kind"] for card in view.cards.values()] == ["blocking_ask", "ask"]
    view.legacy({"asks_open": 0})
    assert len(view.cards) == 1 and view.waiting == 1
    view.legacy({"pending_count": 0})
    assert not view.cards and view.waiting == 0
    view.legacy(
        {"pending": dict(gate, request_id="a-1234.0"), "asks": [ask_item()["ask"]], "asks_open": 1}
    )
    assert [card.item["kind"] for card in view.cards.values()] == ["ask"]
    view.legacy({"pending": gate, "asks": [], "asks_open": 0})
    assert [card.item["kind"] for card in view.cards.values()] == ["blocking_ask"]
    view.legacy({"pending_gates_total": 0})
    assert not view.cards


def test_partial_view_does_not_count_omitted_context_or_forget_authoritative_totals():
    view = CloudRequestView(SID)
    view.apply(page(approval_item(), ask_item()))
    view.apply(dict(page(ask_item()), set_revision="s31", total=4, complete=False, pending_count=3))
    assert view.partial and view.waiting == 4
    rows = terminal_rows(view)
    assert len(rows) == 2 and sum(r.answerable for r in rows) == 1
    assert not view.store.state.pending_gates
    assert "4" in queue_summary(view, rows)
    view.apply(dict(page(ask_item()), set_revision="s31", complete=True, pending_count=0))
    assert len(view.cards) == 1 and not view.partial


def test_revisable_is_delivering_not_open_and_ordinary_response_cannot_revise():
    view = CloudRequestView(SID)
    item = ask_item()
    item.update(state="answered", actions=[{"action": "ask_revise", "proof": "none"}])
    item["ask"].update(status="answered", delivered=False)
    view.apply(dict(page(item), asks_open=0, pending_count=0))
    (row,) = terminal_rows(view)
    assert row.can_revise and not row.answerable and row.delivering and view.waiting == 0
    card = next(iter(view.cards.values()))
    assert picker_action(card, {"format": ["Table"]}) == (
        "ask_respond",
        {"answers": {"format": ["Table"]}},
    )
    with pytest.raises(wire.RemoteComputeError):
        card.body("ask_respond", {"answers": {"format": ["Table"]}})
    results = [
        request_outcome(receipt=receipt(action=a))["notice"]
        for a in ("ask_respond", "ask_decline", "ask_dismiss", "deny")
    ]
    assert len(set(results)) == 4
    assert "not approval" in results[0] and "declined" in results[1]
    assert "Not confirmed" in request_outcome(error=wire.refusal(504))["error"]


@pytest.mark.asyncio
async def test_projection_first_page_completes_when_initial_read_is_pending():
    calls = []
    entered = asyncio.Event()

    class Owner:
        async def list_requests(self, sid, *, cursor=None):
            calls.append(cursor)
            if cursor is None:
                entered.set()
                await asyncio.Event().wait()
            return dict(page(ask_item()), total=2)

    client: Any = Owner()
    viewer = CloudSessionFacade(SID, client=client)
    try:
        viewer._refresh_requests_soon()
        await entered.wait()
        snapshot = dict(page(approval_item()), complete=False, total=2, next_cursor="remaining")
        viewer._handle_stream_event(CloudStreamEvent("projection", {"requests_v1": snapshot}))
        assert viewer._request_read is not None
        await viewer._request_read
        assert calls == [None, "remaining"]
        assert list(viewer.cloud_requests.cards) == ["r_gate1", "r_ask1"]
        assert not viewer.cloud_requests.partial
    finally:
        await viewer.dispose()
