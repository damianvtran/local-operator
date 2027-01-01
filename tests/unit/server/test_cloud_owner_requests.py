"""Real Desktop dependencies + HTTP client, with a synthetic owner-only upstream."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_operator.remote_compute.cloud_client import CloudComputeClient
from local_operator.server import desktop
from local_operator.server.routes import desktop_cloud_sessions as bff
from local_operator.server.utils import cloud_facade as cf
from local_operator.server.utils.cloud_request_offers import DisplayedRequests

SID = "11111111111111111111111111111111"
BASE = f"/v1/desktop/cloud-sessions/{SID}/requests"
UPSTREAM = f"/v1/remote-compute/cloud/sessions/{SID}/requests"
ATTEMPT = "30000000-0000-4000-8000-000000000001"


def ask_item():
    return {
        "id": "r_ask1",
        "kind": "ask",
        "origin": "self",
        "revision": "q2",
        "binding": "b_ask1",
        "state": "open",
        "detail_complete": True,
        "actions": [
            {"action": a, "proof": "none"} for a in ("ask_respond", "ask_decline", "ask_dismiss")
        ],
        "ask": {
            "ask_id": "a-1234",
            "status": "open",
            "delivered": False,
            "questions": [
                {
                    "id": "format",
                    "question": "Which format?",
                    "secret": False,
                    "options": [{"label": "Table", "description": "One row per item"}],
                }
            ],
        },
    }


def approval_item():
    return {
        "id": "r_gate1",
        "kind": "approval",
        "origin": "self",
        "revision": "g4",
        "binding": "b_gate1",
        "state": "pending",
        "detail_complete": False,
        "reason": "authority_unavailable",
        "actions": [{"action": "deny", "proof": "none"}],
        "gate": {
            "request_id": "1111222233334444",
            "kind": "approval",
            "title": "bash",
            "detail": "workspace checks",
            "person_only": False,
            "bridge_latched": False,
        },
    }


def page(*items):
    return {
        "schema": "requests_v1",
        "session_id": SID,
        "generation": 3,
        "set_revision": "s30",
        "trust_revision": None,
        "availability": "live",
        "complete": True,
        "capabilities": [
            "read",
            "deny",
            "ask_answer",
            "ask_respond",
            "ask_revise",
            "ask_decline",
            "ask_dismiss",
        ],
        "items": list(items),
        "total": len(items),
        "pending_count": 1,
        "asks_open": 1,
    }


def answer(**changes):
    return {
        "binding": "b_ask1",
        "revision": "q2",
        "action": "ask_respond",
        "input": {"answers": {"format": ["Table"]}},
        "attempt_id": ATTEMPT,
        **changes,
    }


def receipt(**changes):
    return {
        "id": "r_ask1",
        "attempt_id": ATTEMPT,
        "action": "ask_respond",
        "status": "settled",
        "revision": "q3",
        "state": "answered",
        "delivered": False,
        "answer_proof": {"counted": False, "surface": "remote", "reason": "unsigned"},
        **changes,
    }


@pytest.fixture
def owner(monkeypatch):
    host = SimpleNamespace(
        login=cf.CloudLogin(1, "test-owner", "first", "https://api.invalid"),
        page=page(approval_item(), ask_item()),
        replies=[],
        requests=[],
        next_login=None,
        during_request=None,
    )
    monkeypatch.setenv(desktop.TOKEN_ENV, "synthetic-desktop")
    monkeypatch.setenv(desktop.ORIGINS_ENV, "https://desktop.invalid")
    monkeypatch.setattr(bff, "cloud_login", lambda: host.login)
    monkeypatch.setattr(cf, "cloud_login", lambda: host.login)
    monkeypatch.setattr(bff, "_displayed", DisplayedRequests())
    monkeypatch.setattr(bff, "cloud_listing_cache", lambda: cache)
    cache = cf.CloudListingCache()

    async def synthetic_login(self):
        if host.next_login:
            host.login = host.next_login
        return {"Authorization": "Bearer owner-fixture"}

    def upstream(req):
        host.requests.append(req)
        assert req.headers["authorization"] == "Bearer owner-fixture"
        if host.during_request:
            host.login = host.during_request
        if req.url.path.endswith("/stream"):
            frame = {"type": "projection", "session_id": SID, "requests_v1": host.page}
            return httpx.Response(200, text=f"event: projection\ndata: {json.dumps(frame)}\n\n")
        assert "cookie" not in req.headers
        if req.url.path == UPSTREAM:
            return httpx.Response(200, json=host.page)
        if req.url.path == UPSTREAM.removesuffix("/requests"):
            return httpx.Response(200, json={"session_id": SID})
        assert host.replies, f"unexpected {req.method} {req.url.path}"
        result = host.replies.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def make_client(login):
        return CloudComputeClient(
            httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
            base_url=login.api_url,
            login_guard=login.require_current,
        )

    monkeypatch.setattr(CloudComputeClient, "_headers", synthetic_login)
    monkeypatch.setattr(cf.CloudLogin, "client", make_client)
    app = FastAPI()
    app.include_router(bff.router)
    with TestClient(app, headers={"Authorization": "Bearer synthetic-desktop"}) as client:
        host.client = client
        yield host


def test_owner_ask_then_sibling_denial_and_exact_receipt(owner):
    tc = owner.client
    assert tc.get(BASE, headers={"Authorization": "invalid"}).status_code == 401
    assert tc.get(BASE, headers={"Origin": "https://different.invalid"}).status_code == 403
    assert owner.requests == []
    listing = tc.get(BASE)
    assert listing.json() == owner.page
    assert listing.headers["cache-control"] == "no-store"
    owner.replies.append(httpx.Response(200, json=receipt()))
    res = tc.post(BASE + "/r_ask1/answer", json=answer())
    assert (res.status_code, res.json()) == (200, receipt())
    denied = {
        "id": "r_gate1",
        "attempt_id": ATTEMPT,
        "action": "deny",
        "status": "settled",
        "revision": "g5",
        "state": "denied",
    }
    owner.replies.append(httpx.Response(200, json=denied))
    body = answer(binding="b_gate1", revision="g4", action="deny", input={})
    assert tc.post(BASE + "/r_gate1/answer", json=body).json() == denied
    assert tc.post(BASE + "/r_gate1/answer", json=body).status_code == 409
    assert [(r.method, r.url.path) for r in owner.requests] == [
        ("GET", UPSTREAM),
        ("POST", UPSTREAM + "/r_ask1/answer"),
        ("POST", UPSTREAM + "/r_gate1/answer"),
    ]
    assert json.loads(owner.requests[1].content) == answer()
    assert json.loads(owner.requests[2].content) == body


def test_sse_supports_owner_actions_and_http_receipt_reconciliation(owner):
    tc = owner.client
    stream = tc.get(BASE.removesuffix("/requests") + "/stream")
    assert stream.status_code == 200 and '"requests_v1"' in stream.text
    # TestClient consumes this finite SSE stream through disconnect. Its
    # projection is no longer actionable until the owner reads again.
    assert tc.post(BASE + "/r_ask1/answer", json=answer()).status_code == 409
    assert tc.get(BASE).json() == owner.page
    owner.replies.append(httpx.Response(202, json=receipt(status="accepted")))
    result = tc.post(BASE + "/r_ask1/answer", json=answer())
    assert result.status_code == 202 and result.json()["status"] == "accepted"
    detail = {
        k: owner.page[k]
        for k in (
            "schema",
            "session_id",
            "generation",
            "set_revision",
            "trust_revision",
            "availability",
        )
    }
    detail.update(item=ask_item(), receipt=receipt())
    owner.replies.append(httpx.Response(200, json=detail))
    check = tc.get(BASE + "/r_ask1", params={"attempt_id": ATTEMPT})
    assert check.json() == detail
    assert dict(owner.requests[-1].url.params) == {"attempt_id": ATTEMPT}


def test_mixed_disallowed_and_duplicate_fields_never_reach_owner(owner):
    tc = owner.client
    assert tc.get(BASE).status_code == 200
    for data in (
        answer(remember=False),
        answer(by="terminal"),
        answer(input={"answers": {"another": []}}),
        answer(input={"answers": {"format": [1]}}),
        answer(attempt_id="not-a-uuid"),
        answer(action="ask_answer", input={"value": "yes", "question_index": True}),
        answer(action="ask_dismiss", input={}),
        answer(action="ask_decline", input=None),
    ):
        assert tc.post(BASE + "/r_ask1/answer", json=data).status_code == 400
    for raw in (
        json.dumps(answer()).replace('["Table"]', '["Table"], "format": ["second"]'),
        json.dumps(answer()) + "{}",
        '{"a":NaN}',
        b"\xff",
    ):
        result = tc.post(
            BASE + "/r_ask1/answer", content=raw, headers={"Content-Type": "application/json"}
        )
        assert result.status_code == 400
    assert (
        tc.post(BASE + "/r_ask1/answer", json=answer(action="approve_once", input={})).status_code
        == 403
    )
    assert tc.post(BASE + "/r_ask1/answer", json=answer(binding="wrong")).status_code == 409
    assert tc.post(BASE + "/r_ask1/answer", json=answer(binding="x" * 65536)).status_code == 413
    assert tc.get(BASE + "?cursor=a&cursor=b").status_code == 400
    assert tc.get(BASE + "/%72_ask1").status_code == 400
    assert len(owner.requests) == 1


@pytest.mark.parametrize(
    "failure", ["timeout", "redirect", "malformed", "counted", "wrong_attempt", "conflict"]
)
def test_answer_failure_never_replays_or_echoes(owner, failure):
    assert owner.client.get(BASE).status_code == 200
    owner.replies.append(
        {
            "timeout": httpx.ReadTimeout("private"),
            "redirect": httpx.Response(302, headers={"Location": "https://elsewhere.invalid"}),
            "malformed": httpx.Response(200, json={"ok": True, "body": "private"}),
            "counted": httpx.Response(
                200,
                json=receipt(
                    answer_proof={"counted": True, "surface": "desktop", "reason": "private"}
                ),
            ),
            "wrong_attempt": httpx.Response(200, json=receipt(attempt_id="private")),
            "conflict": httpx.Response(409, json={"code": "request_stale", "error": "private"}),
        }[failure]
    )
    res = owner.client.post(BASE + "/r_ask1/answer", json=answer())
    assert res.status_code == (409 if failure == "conflict" else 504)
    assert res.json()["error"]["code"] == (
        "request_stale" if failure == "conflict" else "request_unconfirmed"
    )
    assert "private" not in res.text and len(owner.requests) == 2


@pytest.mark.parametrize("when", ["before", "refresh", "reply"])
def test_same_row_relogin_cannot_inherit_a_displayed_request(owner, when):
    assert owner.client.get(BASE).status_code == 200
    fresh = cf.CloudLogin(1, "test-owner", "second", "https://api.invalid")
    if when == "before":
        owner.login = fresh
    elif when == "refresh":
        owner.next_login = fresh
    else:
        owner.during_request = fresh
        owner.replies.append(httpx.Response(200, json=receipt()))
    result = owner.client.post(BASE + "/r_ask1/answer", json=answer())
    assert result.status_code == 401 and "q3" not in result.text
    assert len(owner.requests) == (2 if when == "reply" else 1)


def test_no_protected_signer_means_no_positive_offer_or_downgrade(owner):
    item = approval_item()
    item.update(detail_complete=True, disclosure={"command": "pwd", "scope": "once"})
    item["actions"].append({"action": "approve_once", "proof": "approve"})
    ask = ask_item()
    ask["actions"] = [{"action": "ask_respond", "proof": "answer"}]
    owner.page = page(item, ask)
    owner.page["capabilities"].append("approve_once")
    owner.page["trust_revision"] = "42"
    result = owner.client.get(BASE).json()
    assert result["items"][0]["actions"] == [{"action": "deny", "proof": "none"}]
    assert result["items"][1]["actions"] == []
    positive = answer(binding="b_gate1", revision="g4", action="approve_once", input={})
    for suffix, body in (("r_gate1/challenge", positive), ("r_ask1/answer", answer())):
        assert owner.client.post(f"{BASE}/{suffix}", json=body).status_code in (409, 422)
    assert len(owner.requests) == 1


@pytest.mark.parametrize("protected", ["secret", "human_required", "site", "bridge"])
def test_protected_questions_never_enable_ordinary_input(owner, protected):
    owner.page["items"][1]["ask"]["questions"][0][protected] = True
    assert owner.client.get(BASE).json()["items"][1]["actions"] == []
    assert owner.client.post(BASE + "/r_ask1/answer", json=answer()).status_code == 409
    assert len(owner.requests) == 1


def test_live_detail_has_no_authority_after_legacy_transition(owner):
    assert owner.client.get(BASE).status_code == 200
    owner.page.update(availability="legacy", complete=False)
    result = owner.client.get(BASE).json()
    assert all(i["actions"] == [] for i in result["items"])
    assert owner.client.post(BASE + "/r_ask1/answer", json=answer()).status_code == 409
    assert len(owner.requests) == 2
