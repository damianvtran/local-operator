"""Exercise the authenticated viewer's queue, not a local gate callback."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest

from local_operator.asks import policy
from local_operator.remote_compute import cloud_request_wire as wire
from local_operator.remote_compute.cloud_client import CloudStreamEvent
from local_operator.server.utils.cloud_facade import CloudSessionFacade
from local_operator.tui import ask_open_policy
from local_operator.tui.app import OperatorApp
from local_operator.tui.cloud_requests import terminal_rows
from local_operator.tui.widgets.ask_queue import AskBar
from tests.unit.server.test_cloud_owner_requests import (
    SID,
    approval_item,
    ask_item,
    page,
    receipt,
)
from tests.unit.tui.conftest import await_booted
from tests.unit.tui.test_app_pilot import FakeSession, _factory

pytestmark = pytest.mark.asyncio


class _Owner:
    def __init__(self):
        question = ask_item()
        question["ask"]["questions"][0]["options"].append({"label": "List"})
        self.page = page(question, approval_item())
        self.sent = []
        self.reads = []
        self.lost = False

    async def stream(self, sid, *, cursor=None):
        yield CloudStreamEvent(
            "snapshot", {"session_id": sid, "epoch": "e1", "version": 1, "requests_v1": self.page}
        )
        await asyncio.Event().wait()

    async def list_requests(self, sid, *, cursor=None):
        return self.page

    async def answer_request(self, sid, rid, body, *, offer):
        assert sid == SID
        self.sent.append((rid, body))
        self.page = page(*(item for item in self.page["items"] if item["id"] != rid))
        self.page["set_revision"] = "s31"
        if self.lost:
            raise wire.refusal(504)
        return receipt(id=rid, action=body["action"], attempt_id=body["attempt_id"])

    async def get_request(self, sid, rid, *, attempt_id=None):
        self.reads.append((sid, rid, attempt_id))
        return {"receipt": receipt(attempt_id=attempt_id)}


def _viewer(owner):
    return CloudSessionFacade(
        SID, client=cast(Any, owner), summary={"session_id": SID, "status": "running"}
    )


async def test_live_app_shows_parallel_gate_and_answers_once(monkeypatch):
    monkeypatch.setattr(policy, "NONBLOCKING_ASK", True)
    monkeypatch.setattr(ask_open_policy, "AUTO_OPEN", False)
    owner = _Owner()
    facade = _viewer(owner)
    app = OperatorApp(lambda: _factory(FakeSession()))
    async with app.run_test(size=(120, 32)) as pilot:
        await await_booted(app, pilot)
        await app._adopt_built_viewer(facade)
        await pilot.pause()
        await pilot.pause()
        assert "2 questions waiting" in app.query_one(AskBar).render().plain
        assert not owner.sent
        app._expand_asks()
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert app._ask_card is not None
        await pilot.press("1", "enter")
        await pilot.pause()
        assert len(owner.sent) == 1
        rid, body = owner.sent[0]
        assert rid == "r_ask1" and body["input"] == {"answers": {"format": ["Table"]}}
        assert body["action"] == "ask_respond" and "by" not in body
        assert [r.head_question for r in app._ask_rows] == ["bash · workspace checks"]
        assert app._ask_rows[0].questions[0]["question"] == "bash · workspace checks"
        assert not app._ask_rows[0].can_decline
        await pilot.press("escape")
        assert len(owner.sent) == 1


async def test_legacy_mirror_is_visible_never_callable_and_sparse_status_preserves_it():
    owner = _Owner()
    facade = _viewer(owner)
    projection = {
        "pending": {"request_id": "a-1234.0", "kind": "ask", "title": "Mirror"},
        "asks": [ask_item()["ask"]],
        "asks_open": 1,
        "pending_count": 0,
    }
    facade._handle_stream_event(CloudStreamEvent("projection", {"projection": projection}))
    facade._handle_stream_event(CloudStreamEvent("session_status", {"status": "running"}))
    rows = terminal_rows(facade.cloud_requests)
    assert len(rows) == 1 and rows[0].read_only and facade.frontend_state.asks_open == 1
    facade._handle_stream_event(
        CloudStreamEvent("projection", {"projection": {"pending": approval_item()["gate"]}})
    )
    assert len(terminal_rows(facade.cloud_requests)) == 2
    assert not owner.sent
    await facade.dispose()


async def test_stale_card_and_lost_receipt_do_not_retry():
    owner = _Owner()
    owner.lost = True
    viewer = _viewer(owner)
    await viewer.refresh_requests()
    card, gate = terminal_rows(viewer.cloud_requests)
    viewer._handle_stream_event(CloudStreamEvent("session_status", {"status": "running"}))
    result = await viewer.respond_ask(card.ask_id, {"format": ["Table"]}, by="desktop")
    assert result["ok"] and not result["receipt"]["answer_proof"]["counted"]
    assert owner.reads == [(SID, "r_ask1", owner.sent[0][1]["attempt_id"])]
    assert not (await viewer.respond_ask(card.ask_id, {"format": ["List"]}))["ok"]
    viewer.cloud_requests.invalidate()
    assert not (await viewer.respond_ask(gate.ask_id, {gate.ask_id: ["deny"]}))["ok"]
    await viewer.dispose()
    assert len(owner.sent) == 1 and not viewer.cloud_requests.cards


async def test_blocking_and_lapsed_gestures_and_protected_rows():
    owner = _Owner()
    viewer = _viewer(owner)
    gate = approval_item()
    gate.update(
        kind="blocking_ask",
        detail_complete=True,
        actions=[{"action": "ask_answer", "proof": "none"}],
    )
    gate["gate"].update(kind="ask", question_index=2, options=[{"label": "A"}, {"label": "B"}])
    lapsed = ask_item()
    lapsed.update(state="timed_out")
    lapsed["ask"].update(status="timed_out", delivered=True)
    secret = ask_item()
    secret.update(id="protected")
    secret["ask"]["questions"][0]["secret"] = True
    owner.page = page(gate, lapsed, secret)
    await viewer.refresh_requests()
    row, old, protected = terminal_rows(viewer.cloud_requests)
    assert protected.read_only and not protected.can_decline
    assert old.lapsed and old.can_dismiss
    await viewer.respond_ask(row.ask_id, {row.ask_id: ["B"]})
    await viewer.dismiss_ask(old.ask_id)
    assert [(b["action"], b["input"]) for _, b in owner.sent] == [
        ("ask_answer", {"question_index": 2, "value": "B"}),
        ("ask_dismiss", {}),
    ]
    await viewer.dispose()
