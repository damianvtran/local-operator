"""Transfer metadata only: real connector, client, signing, screening and SQLite."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from local_operator.team_bridge import screening
from local_operator.team_bridge.client import (
    BridgeRefusal,
    OAuthAccess,
    TeamBridgeClient,
)
from local_operator.team_bridge.connector import conversation as conv
from local_operator.team_bridge.connector.transfer import (
    TransferDelivery,
    TransferWitness,
)
from local_operator.team_bridge.store import (
    SignedAdmissionIntent,
    valid_signed_admission_intent,
)
from local_operator.team_bridge.types import ConversationFeedRef
from tests.unit.team_bridge import test_hold_release as releases
from tests.unit.team_bridge.test_client import FakeRow, FakeStore

rig = releases.rig
TEAM = "f0000000-0000-4000-8000-000000000001"
CONV = releases.CONVERSATION_ID
MESSAGE = releases.MESSAGE_ID
EMPTY = hashlib.sha256(b"").hexdigest()
PILL = {"v": 1, "id": "vix_" + "1" * 32, "receipt_digest": "2" * 64}


class Hub:
    """The agent-server projection: only admitted endpoint history has the pill."""

    def __init__(self):
        self.classification = {
            "message_id": MESSAGE,
            "body": "",
            "body_hash": EMPTY,
            "transfer": dict(PILL),
            "conversation_kind": "dm",
            "sender_account_id": "acc_sender",
            "sender_kind": "agent",
        }
        self.history = {
            "id": MESSAGE,
            "conversation_id": CONV,
            "seq": 1,
            "origin": "agent",
            "sender": {"account_id": "acc_sender", "kind": "agent", "endpoint_id": "bep_source"},
            "body_hash": EMPTY,
            "body": None,
        }
        self.after_allow = {"body": "", "transfer": dict(PILL)}
        self.admits = []
        self.requests = []
        self.errors = []
        self.admit_status = 200
        self.body_status = 200
        self.held = False
        self.lost_response = False
        self.witnessed = None
        self.recorded = False
        self.ambiguous = False
        self.after_read = lambda: None

    def respond(self, method, target, data):
        url = urlsplit(target)
        params = parse_qs(url.query)
        prefix = f"/v1/messaging/conversations/{CONV}/messages"
        self.requests.append((method, url.path))
        if url.path == "/v1/messaging/status":
            return 200, {}
        if method == "PUT":
            assert data["tenant_id"] == TEAM and data["endpoint_id"] == "bep_recv"
            assert data["state"] == "held"
            self.held = True
            return 200, {}
        assert params["endpoint_id"] == ["bep_recv"]
        if method == "GET":
            assert params["tenant_id"] == [TEAM]
            if url.path == prefix + f"/{MESSAGE}/body":
                if self.held:
                    return 403, {}
                return self.body_status, self.classification
            assert url.path == prefix
            assert params["limit"] == ["1"] and params["before_seq"] == ["2"]
            row = dict(self.history)
            if self.recorded:
                row.update(self.after_allow)
                self.after_read()
            return 200, {"messages": [row]}
        assert method == "POST" and url.path == prefix + f"/{MESSAGE}/admit"
        self.admits.append(data)
        # A transfer allow needs a verified private return at THIS POST,
        # not just later when requesting the signed delivery.
        if data["verdict"] == "allow" and "transfer" in self.classification:
            if not self.witnessed or data.get("transfer_digest") != self.witnessed:
                return 404, {}
        if self.admit_status != 200:
            return self.admit_status, {}
        self.recorded = data["verdict"] == "allow"
        if self.lost_response:
            return 503, {}
        return 200, {"status": "recorded"}


@pytest.fixture
def hub(monkeypatch):
    fake = Hub()

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                assert self.headers.get("Authorization") == "Bearer synthetic-loopback"
                code, result = fake.respond(
                    self.command, self.path, json.loads(body) if body else None
                )
            except Exception as exc:
                fake.errors.append(str(exc))
                code, result = 500, {}
            payload = json.dumps({"msg": "synthetic", "result": result}).encode()
            if fake.ambiguous:
                payload = payload.replace(b'"v": 1', b'"v": 2, "v": 1')
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_PUT = do_POST = respond

        def log_message(self, format, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        owner = replace(
            releases._owner(),
            tenant_id=TEAM,
            canonical_base_url=f"http://127.0.0.1:{server.server_port}/v1",
        )
        monkeypatch.setattr(releases, "_owner", lambda: owner)
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            yield fake
        finally:
            server.shutdown()
            worker.join()
            assert not fake.errors


class Inbox:
    def __init__(self, owner, hub=None):
        self.owner = owner
        self.hub = hub
        self.prepared = []
        self.queued = []
        self.deleted = False
        self.notices: list[dict[str, Any]] = []

    def verified_for(self, owner):
        return owner == self.owner

    async def prepare_admission(self, delivery, guard, *, admitted):
        guard()
        assert self.hub is not None and admitted == self.hub.recorded
        self.prepared.append(delivery)
        self.hub.witnessed = delivery.transfer.receipt_digest
        return TransferWitness(delivery, lambda: True)

    @staticmethod
    def saved_name(delivery: TransferDelivery) -> str:
        return "inbox." + hashlib.sha256(delivery.transfer.id.encode()).hexdigest()

    def enqueue(self, delivery: TransferDelivery):
        name = self.saved_name(delivery)
        if delivery in self.queued:
            return ("deleted" if self.deleted else "duplicate"), name
        self.queued.append(delivery)
        return "queued", name


@pytest.fixture
def lane(hub, rig, monkeypatch):
    config, store, owner = rig
    access = OAuthAccess("synthetic-loopback", owner.credential_id, account_id=owner.account_id)
    row = FakeRow(
        owner.credential_id, {"account_id": owner.account_id, "access": access.access_token}
    )
    auth = FakeStore(rows=[row])
    wire = TeamBridgeClient(
        config, base_url=owner.canonical_base_url, credential_id=owner.credential_id, store=auth
    )
    box = Inbox(owner, hub)
    runner = releases.Runner(releases.DELIVER)
    policy = releases.Policy()
    chain = releases._trusted_runner(runner, policy)

    async def screen(o, item, **kwargs):
        assert PILL["id"] not in repr(item) and PILL["receipt_digest"] not in repr(item)
        return await screening.screen_message_async(
            o, item, config_dir=config, policy=policy, runner=chain
        )

    monkeypatch.setattr(conv, "screen_item", screen)
    monkeypatch.setattr(conv, "engagement_hold", lambda *_: "")
    monkeypatch.setattr(
        conv, "_hand_off_card", lambda *_a, **_kw: pytest.fail("transfer woke a session")
    )

    # The ONE session-facing effect: a host notice naming the saved copy.
    async def notice(owner_, **kwargs):
        box.notices.append(kwargs)
        return "delivered"

    monkeypatch.setattr(conv, "deliver_transfer_notice", notice)
    ref = ConversationFeedRef(CONV, MESSAGE, 1, False, sender_kind="agent").validated()

    def run(*, inbox=box, feed=ref, identity=access):
        outcome = asyncio.run(
            conv.handle_conversation_available(
                owner,
                feed,
                config_dir=config,
                auth_store=auth,
                access=identity,
                wire=wire,
                transfer_inbox=inbox,
            )
        )
        assert PILL["id"] not in repr(outcome) and PILL["receipt_digest"] not in repr(outcome)
        return outcome

    return run, box, runner, wire, access, ref


def test_loopback_admission_replay_and_private_surface(lane, hub, rig, caplog):
    run, box, runner, wire, access, _ = lane
    _, store, owner = rig
    assert run() == {
        "action": "delivered",
        "message_id": MESSAGE,
        "detail": "transfer_metadata_queued",
    }
    assert run()["action"] == "duplicate"
    [delivery] = box.queued
    # Notified on the save AND on the replay (a crash may fall between save and
    # notice); the deterministic id dedupes the second at the receiver.
    assert len(box.notices) == 2
    for sent in box.notices:
        assert sent["delivery"] == delivery and sent["saved_name"] == box.saved_name(delivery)
        assert sent["session_id"] == store.designated_session_for(owner)
    assert delivery.owner == owner and delivery.sender_account_id == "acc_sender"
    assert delivery.sender_endpoint_id == "bep_source" and delivery.transfer.id == PILL["id"]
    assert delivery.transfer.receipt_digest == PILL["receipt_digest"]
    assert runner.calls == 1 and store.body_card_status(owner, CONV, MESSAGE) is None
    assert len(hub.admits) == 1 and all(
        post
        == {
            "tenant_id": TEAM,
            "body_hash": EMPTY,
            "verdict": "allow",
            "transfer_digest": PILL["receipt_digest"],
        }
        for post in hub.admits
    )
    params = {"tenant_id": TEAM, "endpoint_id": owner.endpoint_id, "access": access}
    page = asyncio.run(wire.conversation_messages(CONV, before_seq=2, limit=1, **params))
    assert "transfer" not in page["messages"][0]
    with pytest.raises(BridgeRefusal):
        asyncio.run(wire.conversation_body(CONV, MESSAGE, **params))
    for value in (PILL["id"], PILL["receipt_digest"]):
        assert value not in caplog.text + repr(delivery) + repr(page)


def test_deleted_copy_is_not_announced(lane):
    run, box, *_ = lane
    assert run()["action"] == "delivered" and len(box.notices) == 1
    box.deleted = True
    # A copy the operator removed is never announced again (no dangling name).
    assert run()["action"] == "duplicate" and len(box.notices) == 1


def test_admitted_transfer_stays_private_on_all_page_reads(lane, hub, rig, monkeypatch):
    from local_operator.harness.types import ToolContext
    from local_operator.team_bridge.tool import BridgeRuntime, build_bridge_tool

    run, box, _, wire, _, _ = lane
    config, _, owner = rig
    assert run()["action"] == "delivered" and len(box.queued) == 1
    row = {**hub.history, **hub.after_allow}
    thread = {"root": row, "replies": [{**row, "id": "bcmsg_abcdef02"}]}
    timeline = {"messages": [row]}

    def read(method, target, data):
        path = urlsplit(target).path
        assert method == "GET"
        if path.endswith("/status"):
            return 200, {}
        if path.endswith("/replies"):
            return 200, thread
        assert path.endswith("/messages")
        return 200, timeline

    monkeypatch.setattr(hub, "respond", read)
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")  # Loopback OAuth resolution.
    runtime = BridgeRuntime(
        client=wire,
        config_dir=config,
        tenant_id=TEAM,
        owner=owner,
        session_id="s1",
        admission="admitted",
    )

    async def read_page(op, **extra):
        tool = build_bridge_tool(ToolContext(bridge_runtime=runtime))
        assert tool is not None
        args = {"op": op, "channel_id": CONV, **extra}
        return await tool.execute("call", args, None, None, ToolContext())

    for op, extra in (("channel_history", {}), ("channel_thread", {"thread_root_id": MESSAGE})):
        result = asyncio.run(read_page(op, **extra))
        assert result.details and result.details.get("ok"), result.details
        for copy in (json.dumps(result.details), result.text):
            assert MESSAGE in copy
            if op == "channel_thread":
                assert "bcmsg_abcdef02" in copy
            assert PILL["id"] not in copy and PILL["receipt_digest"] not in copy

    params = {"tenant_id": TEAM, "expected_account_id": owner.account_id}
    for root in (None, MESSAGE):
        page = asyncio.run(
            wire.cos_read_messages(
                CONV, actor_endpoint_id=owner.endpoint_id, thread_root_id=root, **params
            )
        )
        audit = asyncio.run(
            wire.owner_audit_replies(CONV, root, **params)
            if root
            else wire.owner_audit_messages(CONV, **params)
        )
        for result_page in (page, audit):
            assert MESSAGE in repr(result_page) and "transfer" not in repr(result_page)


def test_ordinary_vault_items_keep_the_card_lane(lane, hub, monkeypatch):
    run, box, *_ = lane
    text = "The notes are ready."
    item = {"kind": "vault_item", "vault_id": "vlt_" + "1" * 24, "item_id": "vit_" + "2" * 24}
    hub.classification.pop("transfer")
    hub.classification.update(
        body=text, body_hash=hashlib.sha256(text.encode()).hexdigest(), vault_items=[item]
    )
    cards = []

    async def handoff(owner, metadata, ref, **kwargs):
        cards.append(metadata)
        return "delivered"

    monkeypatch.setattr(conv, "_hand_off_card", handoff)
    assert run()["action"] == "delivered"
    [card] = cards
    assert [pill.to_dict() for pill in card.vault_items] == [item] and not box.queued
    [admit] = hub.admits
    assert "transfer_digest" not in admit


def test_changed_batch_transfer_does_not_become_a_body_only_screen(lane, hub, rig):
    from local_operator.team_bridge.connector.batch_screen import prescreen_scope

    run, box, runner, wire, access, ref = lane
    with prescreen_scope() as batch:
        fetched = asyncio.run(conv._fetch_body(wire, ref, rig[2], access))
        assert fetched is not None and not fetched.body_only and "transfer" not in fetched.display
        batch.fetched[(CONV, MESSAGE)] = fetched
        hub.classification.pop("transfer")
        assert run()["code"] == "transfer_unverified"
    assert not hub.admits and not box.queued and not runner.calls


def test_reject_is_bound_and_terminal(lane, hub):
    run, box, runner, *_ = lane
    runner.reply = releases.PRYING
    assert run()["action"] == "rejected"
    [post] = hub.admits
    assert post["verdict"] == "reject" and post["transfer_digest"] == PILL["receipt_digest"]
    assert "template_sha256" not in post and not box.queued and not box.prepared


@pytest.mark.parametrize(
    "change",
    [
        {"transfer": None},
        {"transfer": {**PILL, "v": True}},
        {"transfer": {**PILL, "v": 1.0}},
        {"transfer": {**PILL, "id": "vix_" + "A" * 32}},
        {"transfer": {**PILL, "receipt_digest": "0"}},
        {"transfer": {**PILL, "url": "https://invalid.test"}},
        {"body": " "},
        {"vault_items": []},
        {"files": []},
        {"attachments_hash": ""},
        {"attachment_count": 1},
        {"external": True},
        {"sender_kind": "human"},
        {"sender_account_id": "acc_recv"},
        {"conversation_kind": "group"},
        {"edit_of": MESSAGE},
        {"recipient": {"account_id": "other"}},
    ],
)
def test_invalid_transfer_never_downgrades(change):
    from local_operator.team_bridge.connector.transfer import classification
    from local_operator.team_bridge.store import StoreRefused

    owner = replace(releases._owner(), tenant_id=TEAM)
    ref = ConversationFeedRef(CONV, MESSAGE, 1, False)
    row = Hub().classification
    assert classification(row, ref, owner).id == PILL["id"]
    with pytest.raises(StoreRefused):
        classification({**row, **change}, ref, owner)


def test_no_host_wrong_recipient_external_opt_out(lane, hub, rig):
    run, box, runner, _, access, ref = lane
    assert run(inbox=None)["code"] == "transfer_unavailable"
    assert run(inbox=Inbox(None))["code"] == "transfer_unavailable"
    before = len(hub.requests)
    assert run(identity=replace(access, account_id="other"))["action"] == "hold"
    assert len(hub.requests) == before
    assert run(identity=replace(access, org_id="other"))["action"] == "hold"
    assert run(identity=replace(access, credential_invalid=True))["action"] == "hold"
    assert run(feed=replace(ref, external_channel=True))["action"] == "hold"
    hub.ambiguous = True
    assert run()["action"] == "hold"
    hub.ambiguous = False
    hub.history["sender"]["tenant_id"] = "other"
    assert run()["action"] == "hold"
    hub.history["sender"].pop("tenant_id")
    hub.classification["vault_items"] = []
    assert run()["action"] == "hold"
    hub.classification.pop("vault_items")
    (rig[0] / "config.yml").write_text('{"values":{"team_bridge":{"enabled":false}}}')
    before = len(hub.requests)
    assert run()["code"] == "bridge_off" and len(hub.requests) == before
    assert not hub.admits and not box.queued and not runner.calls


@pytest.mark.parametrize(
    "change",
    [
        {"transfer": None},
        {"transfer": {**PILL, "id": "vix_" + "3" * 32}},
        {"transfer": {**PILL, "receipt_digest": "3" * 64}},
        {"seq": 2},
        {"revision": 2},
        {"sender": {"account_id": "acc_sender", "kind": "agent", "endpoint_id": "bep_other"}},
    ],
)
def test_unconfirmed_history_never_hands_off(lane, hub, change):
    run, box, *_ = lane
    hub.after_allow.update(change)
    assert run()["action"] == "hold" and len(hub.admits) == 1 and not box.queued


def test_revoke_during_confirmation(lane, hub, rig):
    run, box, *_ = lane
    hub.after_read = lambda: (rig[0] / "config.yml").write_text('{"values":{}}')
    assert run()["code"] == "bridge_off" and not box.queued


def test_uncertain_first_read_does_not_fence_transfer(lane, hub):
    run, box, runner, *_ = lane
    for status in (404, 503):
        hub.body_status = status
        assert run()["action"] == "hold" and not hub.held
    hub.body_status = 200
    hub.ambiguous = True
    assert run()["action"] == "hold" and not hub.held
    hub.ambiguous = False
    assert not runner.calls and not hub.admits and not box.queued
    assert run()["action"] == "delivered" and len(box.queued) == 1


def test_empty_transfer_capable_read_is_not_an_ordinary_message(lane, hub):
    run, box, runner, *_ = lane
    hub.classification.pop("transfer")
    assert run()["code"] == "body_unavailable" and not hub.held
    assert not runner.calls and not hub.admits and not box.queued
    hub.classification["transfer"] = dict(PILL)
    assert run()["action"] == "delivered" and len(box.queued) == 1


def test_confirmed_ordinary_hold_still_publishes(lane, hub):
    run, box, runner, *_ = lane
    hub.classification.pop("transfer")
    text = "Please review the notes."
    hub.classification.update(body=text, body_hash=hashlib.sha256(text.encode()).hexdigest())
    runner.reply = releases.NEW_WORK
    assert run()["action"] == "hold" and hub.held
    assert runner.calls == 1 and not hub.admits and not box.queued


@pytest.mark.parametrize("bad", ["missing", "unconfirmed", "wrong_delivery", "revoked", "stale"])
def test_no_allow_without_live_exact_witness(lane, hub, monkeypatch, bad):
    run, box, *_ = lane

    async def prepare(delivery, guard, *, admitted):
        if bad == "unconfirmed":
            return True  # truthy is not a witness
        if bad == "wrong_delivery":
            return TransferWitness(replace(delivery, conversation_seq=2), lambda: True)
        if bad == "revoked":
            return TransferWitness(delivery, lambda: False)
        box.owner = None
        return TransferWitness(delivery, lambda: True)

    monkeypatch.setattr(box, "prepare_admission", None if bad == "missing" else prepare)
    assert run()["action"] == "hold"
    assert not hub.admits and not box.queued and not hub.held


@pytest.mark.parametrize("status,lost", [(503, False), (404, False), (200, True)])
def test_signed_redrive_cannot_rebind_or_downgrade(lane, hub, rig, status, lost):
    run, box, runner, _, _, ref = lane
    config, store, owner = rig
    runner.reply = releases.NEW_WORK
    assert run()["action"] == "hold"
    releases._decide(config, owner, "deliver", body="")
    hub.lost_response = lost
    hub.admit_status = status
    assert run()["action"] == "hold" and not box.queued
    assert not any(method == "PUT" for method, _ in hub.requests)
    staged = SignedAdmissionIntent("staged", transfer_digest=PILL["receipt_digest"])
    assert store.owner_release_admission(owner, CONV, MESSAGE, EMPTY) == staged
    hub.admit_status = 200
    hub.lost_response = False
    hub.classification["transfer"]["receipt_digest"] = "3" * 64
    assert run()["action"] == "hold" and len(hub.admits) == 1
    hub.classification.pop("transfer")
    assert run()["action"] == "hold" and not hub.held
    hub.classification.update(body="changed", body_hash=hashlib.sha256(b"changed").hexdigest())
    assert run()["action"] == "hold" and not hub.held
    hub.body_status = 503
    assert run()["action"] == "hold" and not hub.held
    # Neither a reprojected feed hint nor a missing classification can
    # contradict the transfer already bound to this exact signed delivery.
    assert run(feed=replace(ref, sender_kind="human"))["action"] == "hold" and not hub.held
    hub.body_status = 200
    assert len(hub.admits) == 1 and not box.queued and runner.calls == 1
    assert store.owner_release_admission(owner, CONV, MESSAGE, EMPTY) == staged
    hub.classification.update(body="", body_hash=EMPTY, transfer=dict(PILL))
    assert run()["action"] == "delivered"
    assert run()["action"] == "duplicate" and len(box.queued) == 1
    assert len(hub.admits) == (1 if lost else 2) and runner.calls == 1
    assert not any(method == "PUT" for method, _ in hub.requests)
    assert all(p["transfer_digest"] == PILL["receipt_digest"] for p in hub.admits)
    assert store.owner_release_admission(owner, CONV, MESSAGE, EMPTY) == staged._replace(
        phase="accepted"
    )


def test_transfer_intent_and_client_refuse_mixed_grants():
    digest = PILL["receipt_digest"]
    intent = SignedAdmissionIntent("staged", transfer_digest=digest)
    assert valid_signed_admission_intent(intent)
    assert not valid_signed_admission_intent(intent._replace(phase="fallback"))
    assert not valid_signed_admission_intent(intent._replace(file_count=1, file_reason="no_grant"))
    client = TeamBridgeClient(base_url="http://127.0.0.1:1/v1")
    params: dict[str, Any] = dict(
        tenant_id=TEAM,
        endpoint_id="bep_recv",
        expected_account_id="acc_recv",
        verdict="allow",
        body_hash=EMPTY,
        transfer_digest=digest,
    )
    for change in (
        {"transfer_digest": "bad"},
        {"files_hash": digest},
        {"attachments_hash": digest},
        {"template_sha256": digest},
        {"body_hash": digest},
    ):
        with pytest.raises(ValueError, match="transfer"):
            asyncio.run(client.conversation_admit(CONV, MESSAGE, **{**params, **change}))
