"""Real durable connector, signed challenge/response, broker, redactor and encrypted store."""

from __future__ import annotations

import json
import secrets
import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import httpx
import pytest

from local_operator.secrets import inbox as journal
from local_operator.secrets import keys
from local_operator.secrets.broker import SecretBroker
from local_operator.secrets.session import register_variable_store_session
from local_operator.secrets.store import SecretStore
from local_operator.team_bridge import pull, screening
from local_operator.team_bridge.client import OAuthAccess
from local_operator.team_bridge.connector import conversation, loop
from local_operator.team_bridge.types import ConversationFeedRef
from local_operator.variables import VariableStore
from local_operator.vault_agent import (
    crypto,
    inbox,
    transfer_client,
    transfer_wire,
    trust,
)
from local_operator.vault_agent.transfer_client import Device
from local_operator.vault_agent.transfer_receiver import TransferHost
from local_operator.vault_agent.transfer_wire import Route, require
from tests.unit.team_bridge import test_hold_release as releases
from tests.unit.team_bridge import test_transfer_delivery as projection
from tests.unit.team_bridge.test_client import FakeRow, FakeStore

from .test_transfer import B64, NOW, RAW, D, H, Relay, Y, _body, _key, _signed

pytestmark = [
    pytest.mark.allow_secret_broker,
    pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Unix broker"),
]
rig = releases.rig


@pytest.fixture
def enrolled(monkeypatch):
    owner = replace(releases._owner(), tenant_id=projection.TEAM)
    monkeypatch.setattr(releases, "_owner", lambda: owner)


class Endpoint:
    host: TransferHost

    def __init__(self, root, owner, monkeypatch):
        # Keep the process and broker clocks real; only the signed fixture's
        # validity windows run at the synthetic Authority time.
        import time

        clock = time.time
        r = self.r = Relay(monkeypatch, root / "sender")
        monkeypatch.setattr(time, "time", clock)
        for module in (transfer_client, transfer_wire, trust):
            monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: NOW))
        self.hub = projection.Hub()
        r.source = replace(r.source, team=owner.tenant_id, account="acc_sender", bep="bep_source")
        r.target = replace(
            r.target, team=owner.tenant_id, account=owner.account_id, bep=owner.endpoint_id
        )
        r.op = "vio_" + "1" * 32
        self.route = Route(
            r.source.team,
            r.source.account,
            r.source.bep,
            r.target.team,
            r.target.account,
            r.target.bep,
            "dm",
            projection.CONV,
            projection.MESSAGE,
            "ref_a",
        )
        r.answer("prepare", asdict(self.route))
        r.pending = _signed(
            r.share, "pending", *r.trust, H(r.ticket), secrets.token_bytes(32), r.id, r.op, r.expiry
        )
        r.commit = _signed(
            r.bridge,
            "commit",
            "synthetic",
            "bridge",
            H(r.ticket),
            H(r.pending),
            r.id,
            r.op,
            *asdict(self.route).values(),
            7,
            NOW,
            r.expiry,
        )
        r.published = _signed(
            r.share,
            "published",
            *r.trust,
            H(r.ticket),
            H(r.pending),
            H(r.commit),
            r.id,
            r.op,
            7,
            r.expiry,
        )
        self.admit = _signed(
            r.bridge,
            "admit",
            "synthetic",
            "bridge",
            H(r.commit),
            H(r.pending),
            r.id,
            r.op,
            *asdict(self.route).values(),
            7,
            "allow",
            NOW,
            r.expiry,
        )
        self.pill = {"v": 1, "id": r.id, "receipt_digest": H(r.pending).hex()}
        self.hub.classification["transfer"] = self.hub.after_allow["transfer"] = self.pill
        login = secrets.token_bytes(32)
        pending = "vip_" + "b" * 32
        activated = _signed(
            _key(r.fa.endpoint_seed),
            "activated",
            *r.trust[:-1],
            "kid_endpoint_01",
            login,
            pending,
            *asdict(r.target).values(),
        )
        self.suppressed = False
        self.device = Device(
            owner,
            activated,
            login,
            pending,
            r.recipient.public_key().public_bytes_raw(),
            lambda: require(not self.suppressed),
            r.recipient.sign,
        )
        self.row = FakeRow(
            owner.credential_id, {"account_id": owner.account_id, "access": secrets.token_urlsafe()}
        )
        self.auth = FakeStore(rows=[self.row])
        self.attempts: list[bytes] = []
        self.saves = 0
        self.fault = ""
        self.paths: list[str] = []

    async def http(self, req):
        path = req.url.path
        self.paths.append(path)
        r = self.r
        data = json.loads(req.content or b"{}")
        if path.startswith("/v1/messaging/"):
            code, result = self.hub.respond(req.method, str(req.url), data)
            return httpx.Response(code, json={"msg": "synthetic", "result": result})
        if path == "/v1/vaults/agent/bootstrap":
            return httpx.Response(200, json=r.fa.make_bootstrap())
        headers = {"cache-control": "no-store"}
        if path.endswith("/bridge/delivery"):
            assert self.hub.recorded
            assert data == {
                "team": r.target.team,
                "device_id": r.target.device_id,
                "conversation_id": projection.CONV,
                "message_id": projection.MESSAGE,
            }
            return httpx.Response(
                200,
                headers=headers,
                json={
                    "ticket": B64(r.ticket),
                    "pending": B64(r.pending),
                    "commit": B64(r.commit),
                    "published": B64(r.published),
                    "admit": B64(self.admit),
                },
            )
        verb = path.rsplit("/", 1)[1]
        assert path == "/v1/vaults/transfers/v1/resolve/" + verb
        actor = r.target
        assert (data["team"], data["device_id"]) == (actor.team, actor.device_id)
        if verb == "challenge":
            self.request = RAW(data["request_digest"])
            fields = [data["verb"], actor.team, actor.device_id, r.op, self.request]
            ask = _body("ask", "synthetic", *fields, NOW)
            r.recipient.public_key().verify(RAW(data["sig"]), D("sign/ask") + Y(H(ask)))
            self.challenge = _signed(
                r.resolve,
                "challenge",
                *r.resolve_trust,
                *fields,
                "vin_" + secrets.token_hex(16),
                NOW + 60,
            )
            if self.fault == "suppressed":
                self.suppressed = True
            return httpx.Response(
                200, headers=headers, json={"ok": True, "record": B64(self.challenge)}
            )
        assert self.challenge == RAW(data["challenge"])
        proof = _body("proof", H(self.challenge), self.request)
        r.recipient.public_key().verify(RAW(data["sig"]), D("sign/proof") + Y(H(proof)))
        if verb == "claim":
            claim = data["claim_id"]
            rk = RAW(data["rk"])
            assert self.request == H(
                _body(
                    "request/claim",
                    actor.team,
                    actor.device_id,
                    r.ticket,
                    r.pending,
                    r.commit,
                    r.published,
                    self.admit,
                    claim,
                    rk,
                )
            )
            self.attempts.append(self.request)
            if len(self.attempts) == 1:
                hashes = [H(raw) for raw in (r.ticket, r.pending, r.commit, self.admit)]
                self.release_id = "vir_" + "7" * 32
                self.claim = claim
                info = _body("hpke/return", *hashes, claim, self.release_id, H(rk))
                self.sealed = crypto.hpke_seal(r.secret.encode(), rk, info=info)
                self.released = _signed(
                    r.resolve,
                    "released",
                    *r.resolve_trust,
                    *hashes,
                    r.id,
                    r.op,
                    claim,
                    self.release_id,
                    H(rk),
                    H(self.sealed),
                    r.expiry,
                )
            if self.fault == "lost":
                raise httpx.ReadError("ambiguous claim")
            if self.fault == "account":
                self.row.data["account_id"] = "changed"
            sealed = self.sealed
            if self.fault == "tampered":
                sealed = sealed[:-1] + bytes([sealed[-1] ^ 1])
            return httpx.Response(
                200,
                headers=headers,
                json={"ok": True, "record": B64(self.released), "sealed": B64(sealed)},
            )
        assert verb == "saved" and RAW(data["released"]) == self.released
        assert self.request == H(_body("request/saved", actor.team, actor.device_id, self.released))
        self.saves += 1
        saved = _signed(
            r.resolve,
            "saved",
            *r.resolve_trust,
            H(self.released),
            r.id,
            r.op,
            self.claim,
            self.release_id,
        )
        if self.fault == "bad_ack":
            saved = saved[:-1] + bytes([saved[-1] ^ 1])
        return httpx.Response(200, headers=headers, json={"ok": True, "record": B64(saved)})


@pytest.fixture
def lane(enrolled, rig, monkeypatch):
    root, bridge, owner = rig
    endpoint = Endpoint(root, owner, monkeypatch)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport,
        "handle_async_request",
        lambda transport, request: endpoint.http(request),
    )
    runner = releases.Runner(releases.DELIVER)
    policy = releases.Policy()
    chain = releases._trusted_runner(runner, policy)

    async def screen(o, item, **kwargs):
        assert endpoint.r.id not in repr(item) and endpoint.pill["receipt_digest"] not in repr(item)
        return await screening.screen_message_async(
            o, item, config_dir=root, policy=policy, runner=chain
        )

    async def idle(*args, **kwargs):
        return None

    monkeypatch.setattr(conversation, "screen_item", screen)
    monkeypatch.setattr(conversation, "engagement_hold", lambda *_: "")
    monkeypatch.setattr(conversation, "_hand_off_card", lambda *a, **kw: pytest.fail("woke model"))
    monkeypatch.setattr(pull, "events", idle)
    monkeypatch.setattr(loop, "prescreen_conversation_refs", idle)
    master = secrets.token_bytes(32)
    store = SecretStore(master, root)
    store.initialize()
    keys.write_private_file(keys.key_path(root), master)
    broker = SecretBroker(root, key_provider=lambda: keys.load_master_key(root), idle_shutdown_s=0)
    broker.start()
    try:
        variables = VariableStore(env={})
        registration = register_variable_store_session(
            SimpleNamespace(variables=variables), session_id="s1", base=root
        )
        assert registration is not None
        endpoint.host = TransferHost(endpoint.device, registration)
        ref = ConversationFeedRef(
            projection.CONV, projection.MESSAGE, 1, False, sender_kind="agent"
        )
        access = OAuthAccess(
            endpoint.row.data["access"], owner.credential_id, account_id=owner.account_id
        )

        async def run(*, retry=False):
            if retry:
                assert bridge.make_message_hold_due(owner, ref.message_id) == 1
            else:
                bridge.record_feed_batch(
                    owner, loop.feed_seq(1), [ref.encode()], resync_required=False
                )
            result = await loop.run_iteration(
                owner,
                config_dir=root,
                auth_store=endpoint.auth,
                access=access,
                transfer_host=endpoint.host,
            )
            assert endpoint.r.secret not in repr(result) and endpoint.r.id not in repr(result)
            assert endpoint.pill["receipt_digest"] not in repr(result)
            return result["retries"]["outcomes"][0] if retry else result["handled"][0]

        try:
            yield endpoint, store, variables, run
        finally:
            registration.close()
    finally:
        broker.stop(timeout=5)


@pytest.mark.asyncio
async def test_real_receiver_and_duplicate(lane, caplog):
    endpoint, store, variables, run = lane
    assert (await run())["action"] == "delivered"
    assert (await run())["action"] == "duplicate"
    [record] = store.list()
    assert record.name.startswith("inbox.") and not record.description
    assert secrets.compare_digest(store.get(record.name), endpoint.r.secret.encode())
    assert endpoint.r.secret in variables.redaction_values()
    assert endpoint.r.secret not in caplog.text and endpoint.r.id not in caplog.text
    assert endpoint.r.secret.encode() not in store.path.read_bytes()
    assert len(endpoint.attempts) == endpoint.saves == 1
    assert not any(path.endswith("/used") for path in endpoint.paths)
    assert store.verify_audit()[0]
    with store._write_transaction() as db:
        [claim] = journal._claims(db, store._master_key).values()
        assert not claim.key and not claim.admit


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["lost", "account", "bad_ack", "interrupted", "tampered"])
async def test_recover_exact_claim_or_publish_only(lane, fault, monkeypatch):
    endpoint, store, _, run = lane
    endpoint.fault = fault
    with monkeypatch.context() as m:
        if fault == "interrupted":

            def interrupt(*args):
                raise OSError("interrupted receipt commit")

            m.setattr(journal, "_change", interrupt)
        assert (await run())["action"] == "hold"
    assert len(endpoint.attempts) == 1
    assert len(store.list()) == int(fault == "bad_ack")
    assert endpoint.saves == int(fault == "bad_ack")
    if fault == "lost":
        # Change the master key between attempts. A fresh client must recover
        # the original return binding, not offer the Authority a new one.
        root = endpoint.host.registration._base
        new = secrets.token_bytes(32)
        keys.stage_master_key(root, new)
        store.rotate(new)
        keys.replace_master_key(root, new)
    endpoint.row.data["account_id"] = endpoint.device.owner.account_id
    endpoint.fault = ""
    assert (await run(retry=True))["action"] in ("delivered", "duplicate")
    assert len(store.list()) == 1 and len(set(endpoint.attempts)) == 1
    assert (len(endpoint.attempts), endpoint.saves) == ((1, 2) if fault == "bad_ack" else (2, 1))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "suppressed",
        "bad_signature",
        "wrong_device",
        "registration",
        "pin",
        "wrong_sender",
        "account",
    ],
)
async def test_no_claim_without_authority(lane, fault, monkeypatch):
    endpoint, store, _, run = lane
    endpoint.fault = fault
    if fault == "bad_signature":
        endpoint.admit = endpoint.admit[:-1] + bytes([endpoint.admit[-1] ^ 1])
    elif fault == "wrong_device":
        endpoint.host = replace(
            endpoint.host, device=replace(endpoint.device, public_key=endpoint.r.fa.dev_pk)
        )
    elif fault == "registration":
        endpoint.host.registration.close()
    elif fault == "pin":
        monkeypatch.setattr(transfer_wire, "BRIDGE_PIN", None)
    elif fault == "wrong_sender":
        endpoint.hub.history["sender"]["endpoint_id"] = "bep_other"
    elif fault == "account":
        endpoint.row.data["account_id"] = "other"
    assert (await run())["action"] == "hold"
    assert not endpoint.attempts and not store.list() and not endpoint.saves


@pytest.mark.asyncio
async def test_name_already_owned_never_claims(lane):
    endpoint, store, _, run = lane
    r = endpoint.r
    name = inbox.binding_for(
        "synthetic", r.target.team, r.target.principal, r.id, bytes(32)
    )._name()
    old = secrets.token_bytes(32)
    store.set(name, old)
    assert (await run())["action"] == "hold"
    assert not endpoint.attempts and not endpoint.saves
    assert secrets.compare_digest(store.get(name), old)
