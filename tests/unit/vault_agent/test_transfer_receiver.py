"""Real durable connector, signed challenge/response, broker, redactor and encrypted store."""

from __future__ import annotations

import asyncio
import base64
import json
import secrets
import socket
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import asdict, replace
from functools import partial
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from local_operator.secrets import inbox as journal
from local_operator.secrets import keys
from local_operator.secrets.broker import SecretBroker
from local_operator.secrets.errors import IncompatibleStore, SecretCorrupt
from local_operator.secrets.session import register_variable_store_session
from local_operator.secrets.store import SecretStore
from local_operator.team_bridge import pull, screening
from local_operator.team_bridge.client import OAuthAccess
from local_operator.team_bridge.connector import conversation, loop
from local_operator.team_bridge.connector.transfer import TransferDelivery, TransferRef
from local_operator.team_bridge.types import ConversationFeedRef
from local_operator.variables import VariableStore
from local_operator.vault_agent import (
    crypto,
    inbox,
    transfer_client,
    transfer_screen,
    transfer_tls,
    transfer_wire,
    trust,
)
from local_operator.vault_agent.transfer_client import Device
from local_operator.vault_agent.transfer_receiver import TransferHost
from local_operator.vault_agent.transfer_tls import ScreenChannel, issue
from local_operator.vault_agent.transfer_wire import Route, require
from tests.unit.team_bridge import test_hold_release as releases
from tests.unit.team_bridge import test_transfer_delivery as projection
from tests.unit.team_bridge.test_client import FakeRow, FakeStore

from . import test_transfer
from .test_transfer import B64, NOW, RAW, D, H, Relay, Y, _body, _key, _signed
from .test_transfer_screen import _ca, _cert, _server

pytestmark = [
    pytest.mark.allow_secret_broker,
    pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Unix broker"),
]
rig = releases.rig


@pytest.fixture
def enrolled(monkeypatch):
    owner = replace(releases._owner(), tenant_id=projection.TEAM)
    monkeypatch.setattr(releases, "_owner", lambda: owner)


def _compact(value):
    return json.dumps(value, separators=(",", ":")).encode()


class Endpoint:
    host: TransferHost
    runner: releases.Runner

    def __init__(self, root, owner, monkeypatch):
        # Keep the process and broker clocks real; only the signed fixture's
        # validity windows run at the synthetic Authority time.
        clock = time.time
        r = self.r = Relay(monkeypatch, root / "sender")
        monkeypatch.setattr(time, "time", clock)
        self.now = NOW
        for module in (transfer_client, transfer_wire, transfer_screen, trust):
            monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: self.now))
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
            1,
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
            1,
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
            1,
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
            transfer_screen.Witness(self.sign),
        )
        self.row = FakeRow(
            owner.credential_id, {"account_id": owner.account_id, "access": secrets.token_urlsafe()}
        )
        self.auth = FakeStore(rows=[self.row])
        self.attempts: list[bytes] = []
        self.saves = 0
        self.fault = ""
        self.paths: list[str] = []

        self.expires_at = NOW + 300
        self.nonce = "vin_" + secrets.token_hex(16)
        self.returns: list[bytes] = []
        self.signed = self.delivery_signatures = 0
        self.leaf_digest = H(b"synthetic test leaf").hex()
        self.committed = False
        monkeypatch.setattr(
            transfer_tls, "PRIVATE_TRUST", transfer_tls.PrivateTrust("synthetic", b"", b"", b"")
        )
        monkeypatch.setattr(transfer_tls, "issue", self.issue)
        monkeypatch.setattr(transfer_tls, "ScreenChannel", lambda *args: self)

    def issue(self, trust, verb, raw, check):
        check()
        self.paths.append("/v1/bridge-delivery/device/" + verb)
        data = json.loads(raw)
        assert data["device_id"] == self.r.target.device_id
        if verb == "challenge":
            result = dict(ok=True, nonce="vdc_" + "a" * 32, issued_at=NOW, expires_at=NOW + 60)
        else:
            assert verb == "enroll" and data["device_signature"] and data["tls_signature"]
            result = dict(ok=True, certificate=B64(b"test"), expires_at=self.expires_at)
        return json.dumps(result, separators=(",", ":")).encode()

    def sign(self, data):
        if data.startswith(D("sign/screen")):
            self.signed += 1
        if data.startswith(D("sign/classification-delivered")):
            self.delivery_signatures += 1
            if self.fault == "bad_receipt_signer":
                return self.r.sender.sign(data)
            if self.fault == "stop_at_sign":
                self.suppressed = True
        return self.r.recipient.sign(data)

    def observation(self) -> dict[str, Any]:
        # Independent Go acknowledgement layout (deviceprojection, #811).
        actor = self.r.target
        return dict(
            Deployment="synthetic",
            Generation=5,
            Position=2,
            Previous=H(b"previous").hex(),
            Kind="fetch",
            At=NOW,
            Recipient=dict(
                Team=actor.team, Account=actor.account, BEP=actor.bep, Membership="member2"
            ),
            Device=actor.device_id,
            Session=H(b"native").hex(),
            Leaf=self.leaf_digest,
            Activation=H(self.device.activated).hex(),
            Original=H(b"original").hex(),
            Nonce=secrets.token_hex(32),
            Message=projection.MESSAGE,
            Transfer=self.r.id,
            Receipt=H(self.r.pending).hex(),
            ResponsePill=H(_compact(self.pill)).hex(),
            Sequence=1,
            Revision=1,
            DeliveredAt=NOW,
            HTTPStatus=200,
            Signature=None,
        )

    def apply(self, observation, signed):
        proof = base64.b64decode(signed["Signature"], validate=True)
        expected = {**observation, "Signature": base64.b64encode(proof).decode()}
        assert _compact(signed) == _compact(expected)
        self.r.recipient.public_key().verify(
            proof, D("sign/classification-delivered") + Y(H(_compact(observation)))
        )
        assert not self.committed
        self.committed = True

    def deliver(self, lookup, pill, acknowledge, check):
        check()
        assert pill == _compact(self.pill)
        if not self.committed:
            observation = self.observation()
            signed = acknowledge(_compact(observation))
            check()
            self.apply(observation, json.loads(signed))

    def post(self, verb, raw, check):
        check()
        r, actor = self.r, self.r.target
        self.paths.append("/v1/bridge-delivery/screen/" + verb)
        data = json.loads(raw)
        if verb == "fetch":
            assert self.committed and not self.returns
            assert data == {
                "team": actor.team,
                "message_id": projection.MESSAGE,
                "id": r.id,
                "receipt_digest": H(r.pending).hex(),
            }
            result = dict(
                ok=True,
                ticket=B64(r.ticket),
                pending=B64(r.pending),
                commit=B64(r.commit),
                published=B64(r.published),
                nonce=self.nonce,
                fetched_at=NOW,
                expires_at=NOW + 120,
            )
            if self.fault == "expired_screen":
                result["expires_at"] = NOW
            if self.fault == "changed_screen":
                result["published"] = B64(r.published + b"x")
            if self.fault == "changed_account":
                self.row.data["account_id"] = "different"
            if self.fault == "stopped_device":
                self.suppressed = True
            return json.dumps(result, separators=(",", ":")).encode()
        assert verb == "return"
        assert list(data) == [
            "team",
            "operation_id",
            "message_id",
            "nonce",
            "decision",
            "signature",
        ]
        sig = RAW(data.pop("signature"))
        assert data == dict(
            team=actor.team,
            operation_id=r.op,
            message_id=projection.MESSAGE,
            nonce=self.nonce,
            decision="allow",
        )
        body = _body(
            "screen",
            "synthetic",
            H(r.ticket),
            H(r.pending),
            H(r.commit),
            H(r.published),
            r.id,
            r.op,
            *asdict(self.route).values(),
            1,
            actor.device_id,
            actor.key_thumbprint,
            self.nonce,
            NOW,
            "allow",
            NOW + 120,
        )
        r.recipient.public_key().verify(sig, D("sign/screen") + Y(H(body)))
        self.returns.append(raw)
        if self.fault == "lost_screen":
            raise OSError
        if self.fault == "deny_screen":
            return b'{"ok":false}'
        self.hub.witnessed = self.pill["receipt_digest"]
        return b'{"ok":true}'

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
            assert self.hub.recorded and self.returns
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
            ask = _body("ask", "synthetic", *fields, self.now)
            r.recipient.public_key().verify(RAW(data["sig"]), D("sign/ask") + Y(H(ask)))
            self.challenge = _signed(
                r.resolve,
                "challenge",
                *r.resolve_trust[:-2],
                self.now,
                r.resolve_trust[-1],
                *fields,
                "vin_" + secrets.token_hex(16),
                self.now + 60,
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
    runner = endpoint.runner = releases.Runner(releases.DELIVER)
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
    notices: list[dict[str, Any]] = []

    async def notice(owner_, **kwargs):
        notices.append(kwargs)
        return "delivered"

    monkeypatch.setattr(conversation, "deliver_transfer_notice", notice)
    setattr(endpoint, "notices", notices)  # the lane's one session-facing effect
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


def test_closed_acknowledgement(enrolled, rig, monkeypatch):
    root, _, owner = rig
    endpoint = Endpoint(root, owner, monkeypatch)
    actor = endpoint.r.target
    hint = TransferDelivery(
        owner,
        "acc_sender",
        "bep_source",
        projection.CONV,
        projection.MESSAGE,
        1,
        TransferRef(endpoint.r.id, endpoint.pill["receipt_digest"]),
    )
    observed = endpoint.observation()

    def rebuild(raw):
        return transfer_screen._classification(
            raw,
            endpoint.device,
            actor,
            hint,
            "synthetic",
            endpoint.leaf_digest,
            _compact(endpoint.pill),
            NOW,
        )

    valid = _compact(observed)
    assert _compact(rebuild(valid)) == valid
    for bad in (
        valid + b"\n",
        valid.replace(b'"Signature":null', b'"Signature":null,"Signature":null'),
        _compact(dict(reversed(observed.items()))),
        _compact({**observed, "Other": "unknown"}),
        _compact({**observed, "Recipient": {**observed["Recipient"], "Membership": "not a ref"}}),
        _compact({**observed, "Recipient": {**observed["Recipient"], "Account": "other"}}),
        _compact(
            {**observed, "Recipient": {**observed["Recipient"], "Team": test_transfer.TENANT_V2}}
        ),
    ):
        with pytest.raises((ValueError, transfer_wire.TransferError)):
            rebuild(bad)
    for field, wrong in dict(
        Deployment="other",
        Generation=True,
        Position=2**63,
        Previous="z" * 64,
        Kind="activate",
        At=NOW + 1,
        Device=endpoint.r.source.device_id,
        Session=endpoint.device.login_digest.hex(),
        Leaf=H(b"other").hex(),
        Activation=H(b"other").hex(),
        Original="0" * 64,
        Nonce="0" * 64,
        Message="other",
        Transfer="vix_" + "d" * 32,
        Receipt=H(b"other").hex(),
        ResponsePill=H(b"other").hex(),
        Sequence=True,
        Revision=1.0,
        DeliveredAt=NOW - 1,
        HTTPStatus=201,
        Signature="",
    ).items():
        with pytest.raises(transfer_wire.TransferError):
            rebuild(_compact({**observed, field: wrong}))


@pytest.fixture
def paired_clock(monkeypatch):
    # The TLS libraries use wall time. Put the synthetic signed records on the
    # same clock without patching the process, broker or certificate validation.
    epoch = int(time.time())
    monkeypatch.setattr(test_transfer, "NOW", epoch)
    monkeypatch.setattr(sys.modules[__name__], "NOW", epoch)


@pytest.fixture
def paired(paired_clock, lane, tmp_path, monkeypatch):
    """Loopback-only issuer and registered TLS 1.3 screen for the real connector."""
    endpoint, *_ = lane
    actor = endpoint.r.target
    fa = endpoint.r.fa
    for name in ("make_krl", "make_floor"):
        monkeypatch.setattr(fa, name, partial(getattr(fa, name), issued_at=NOW - 60))
    for name in ("make_cert", "make_beacon"):
        monkeypatch.setattr(fa, name, partial(getattr(fa, name), not_before=NOW - 60))
    monkeypatch.setattr(
        fa,
        "make_bootstrap",
        partial(fa.make_bootstrap, valid_until=NOW + 3600, beacon_valid_until=NOW + 600),
    )
    client_ca, issuer_ca, screen_ca = _ca(), _ca(), _ca()
    leaf = connection = observation = nonce = None

    def respond(path, data, peer, handler):
        nonlocal leaf, connection, observation, nonce
        phases = handler.headers.get_all("X-Radient-Classification", [])
        if path.startswith("/v1/bridge-delivery/device/"):
            assert peer is None and not phases
            endpoint.paths.append(path)
            assert data["team"] == actor.team and data["device_id"] == actor.device_id
            public = RAW(data["tls_public_key"])
            if path.endswith("/challenge"):
                nonce = "vdc_" + secrets.token_hex(16)
                return 200, dict(ok=True, nonce=nonce, issued_at=NOW, expires_at=NOW + 60)
            assert path.endswith("/enroll") and nonce and data["nonce"] == nonce
            body = transfer_screen._enrollment_body(
                "synthetic", actor, public, nonce, NOW, NOW + 60
            )
            endpoint.r.recipient.public_key().verify(
                RAW(data["device_signature"]), D("sign/device-enroll") + Y(H(body))
            )
            key = Ed25519PublicKey.from_public_bytes(public)
            key.verify(RAW(data["tls_signature"]), D("sign/device-tls") + Y(H(body)))
            certificate = _cert(key, client_ca[1], parent=client_ca[0])
            leaf = certificate.public_bytes(ser.Encoding.DER)
            endpoint.leaf_digest = H(leaf).hex()
            return 200, dict(
                ok=True,
                certificate=B64(leaf),
                expires_at=int(certificate.not_valid_after_utc.timestamp()),
            )

        assert peer and peer == leaf
        if not phases:
            assert endpoint.committed and path in (
                "/v1/bridge-delivery/screen/fetch",
                "/v1/bridge-delivery/screen/return",
            )
            return 200, json.loads(
                endpoint.post(path.rsplit("/", 1)[-1], _compact(data), lambda: None)
            )
        [phase] = phases
        assert path == "/v1/bridge-delivery/screen/fetch"
        endpoint.paths.append(path + "/" + phase)
        if phase == "deliver-v1":
            assert list(data) == ["team", "message_id", "id", "receipt_digest"]
            assert data == dict(
                team=actor.team,
                message_id=projection.MESSAGE,
                id=endpoint.r.id,
                receipt_digest=H(endpoint.r.pending).hex(),
            )
            if endpoint.fault == "wrong_pill":
                return 200, dict(ok=True, pill={**endpoint.pill, "receipt_digest": "f" * 64})
            if endpoint.committed:
                return 200, dict(ok=True, committed=True)
            connection = handler.connection
            return 200, dict(ok=True, pill=endpoint.pill)
        assert handler.connection is connection
        if phase == "ready-v1":
            assert data == {} and observation is None
            observation = endpoint.observation()
            if endpoint.fault == "wrong_device":
                observation["Device"] = endpoint.r.source.device_id
            if endpoint.fault == "changed_session":
                endpoint.host.registration.close()
            if endpoint.fault == "changed_account":
                endpoint.row.data["account_id"] = "different"
            if endpoint.fault == "expired_session":
                endpoint.now = NOW + 3600
            return 200, observation
        assert phase == "ack-v1" and observation and not endpoint.hub.admits
        if endpoint.fault == "unconfirmed":
            return 200, dict(ok=True, pending=True)
        endpoint.apply(observation, data)
        if endpoint.fault == "lost_receipt":
            handler.close_connection = True
            return None
        return 200, dict(ok=True)

    connect = socket.create_connection
    issuer, screen = transfer_tls._ISSUER, transfer_tls._SCREEN
    with (
        _server(tmp_path, issuer, issuer_ca, None, respond) as issuing,
        _server(tmp_path, screen, screen_ca, client_ca[0], respond) as receiving,
    ):
        targets = {(issuer, 443): issuing[0], (screen, 443): receiving[0]}
        monkeypatch.setattr(
            socket, "create_connection", lambda addr, **kw: connect(targets[addr], **kw)
        )
        pins = transfer_tls.PrivateTrust(
            "synthetic", issuing[1], receiving[1], client_ca[0].public_bytes(ser.Encoding.DER)
        )
        monkeypatch.setattr(transfer_tls, "PRIVATE_TRUST", pins)
        monkeypatch.setattr(transfer_tls, "ScreenChannel", ScreenChannel)
        monkeypatch.setattr(transfer_tls, "issue", issue)
        yield lane


@pytest.mark.asyncio
async def test_real_receiver_and_duplicate(paired, caplog):
    endpoint, store, variables, run = paired
    assert (await run())["action"] == "delivered", endpoint.paths
    assert (await run())["action"] == "duplicate"
    assert [
        p.rsplit("/", 1)[-1] for p in endpoint.paths if not p.endswith(("/bootstrap", "/status"))
    ] == [
        "body",
        "messages",
        "challenge",
        "enroll",
        "deliver-v1",
        "ready-v1",
        "ack-v1",
        "fetch",
        "return",
        "admit",
        "messages",
        "delivery",
        "challenge",
        "claim",
        "challenge",
        "saved",
        "body",
        "messages",
        "messages",
        "delivery",
    ]
    assert endpoint.delivery_signatures == endpoint.signed == len(endpoint.hub.admits) == 1
    [record] = store.list()
    assert record.name.startswith("inbox.") and not record.description
    # The notice names EXACTLY the stored copy, on the save and on the replay.
    notices = getattr(endpoint, "notices")
    assert [n["saved_name"] for n in notices] == [record.name, record.name]
    for private in (endpoint.r.secret, endpoint.leaf_digest, endpoint.pill["receipt_digest"]):
        assert private not in repr(notices) and private not in caplog.text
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
@pytest.mark.parametrize(
    "fault,last,signatures",
    [
        ("wrong_pill", "deliver-v1", 0),
        ("wrong_device", "ready-v1", 0),
        ("changed_session", "ready-v1", 0),
        ("changed_account", "ready-v1", 0),
        ("expired_session", "ready-v1", 0),
        ("stop_at_sign", "ready-v1", 1),
        ("bad_receipt_signer", "ready-v1", 1),
        ("unconfirmed", "ack-v1", 1),
        ("lost_receipt", "ack-v1", 1),
    ],
)
async def test_receipt_fences_fetch_and_redrive(paired, fault, last, signatures, caplog):
    endpoint, store, _, run = paired
    endpoint.fault = fault
    assert (await run())["action"] == "hold"
    assert endpoint.paths[-1].endswith(last), endpoint.paths
    assert endpoint.delivery_signatures == signatures
    assert not endpoint.signed and not endpoint.hub.admits and not store.list()
    assert not endpoint.attempts and not endpoint.returns
    assert endpoint.r.secret not in caplog.text and endpoint.leaf_digest not in caplog.text
    if fault == "lost_receipt":
        endpoint.fault = ""
        assert (await run(retry=True))["action"] == "delivered"
        assert sum(p.endswith("deliver-v1") for p in endpoint.paths) == 2
        assert sum(p.endswith("ack-v1") for p in endpoint.paths) == 1
        assert endpoint.delivery_signatures == endpoint.saves == len(store.list()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "expired_screen",
        "changed_screen",
        "changed_account",
        "stopped_device",
        "deny_screen",
        "no_pin",
        "no_witness",
    ],
)
async def test_no_admission_before_verified_witness(lane, monkeypatch, fault):
    endpoint, store, _, run = lane
    endpoint.fault = fault
    if fault == "no_pin":
        monkeypatch.setattr(transfer_tls, "PRIVATE_TRUST", None)
    elif fault == "no_witness":
        endpoint.host = replace(endpoint.host, device=replace(endpoint.device, witness=None))
    assert (await run())["action"] == "hold"
    assert not endpoint.hub.admits
    assert endpoint.signed == len(endpoint.returns) == int(fault == "deny_screen")
    assert not any(p.endswith("/bridge/delivery") for p in endpoint.paths)
    assert not endpoint.attempts and not store.list()


@pytest.mark.asyncio
async def test_lost_screen_return_restarts_without_resigning(lane):
    endpoint, store, _, run = lane
    endpoint.fault = "lost_screen"
    assert (await run())["action"] == "hold"
    assert endpoint.signed == len(endpoint.returns) == 1 and not store.list()
    assert not endpoint.hub.admits
    assert not any(p.endswith("/bridge/delivery") for p in endpoint.paths)
    endpoint.fault = ""
    device = replace(endpoint.device, witness=transfer_screen.Witness(endpoint.sign))
    endpoint.host = replace(endpoint.host, device=device)
    assert (await run(retry=True))["action"] == "delivered"
    assert endpoint.delivery_signatures == endpoint.signed == 1 and len(endpoint.returns) == 2
    assert endpoint.returns[0] == endpoint.returns[1]
    assert endpoint.paths.count("/v1/bridge-delivery/screen/fetch") == 1
    assert len(store.list()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("failure", ["before_commit", "lost_response"])
async def test_witness_precedes_allow_and_survives_admit_failure(lane, rig, signed, failure):
    endpoint, store, _, run = lane
    root, bridge, owner = rig
    if signed:
        endpoint.runner.reply = releases.NEW_WORK
        assert (await run())["action"] == "hold"
        assert not endpoint.signed and not endpoint.hub.admits and not endpoint.returns
        releases._decide(root, owner, "deliver", body="")
        # Interrupt the signed flow before it can issue its first POST. The
        # first allow below must therefore come from signed recovery itself.
        endpoint.fault = "lost_screen"
        assert (await run(retry=True))["action"] == "hold"
        assert not endpoint.hub.admits and endpoint.signed == 1
        endpoint.fault = ""
    endpoint.hub.lost_response = failure == "lost_response"
    endpoint.hub.admit_status = 200 if endpoint.hub.lost_response else 404
    assert (await run(retry=signed))["action"] == "hold"
    assert len(endpoint.hub.admits) == endpoint.signed == 1
    assert endpoint.hub.witnessed == endpoint.pill["receipt_digest"]
    assert not endpoint.attempts and not store.list()
    with store._write_transaction() as db:
        [entry] = journal._claims(db, store._master_key).values()
        assert entry.witness == b"" and entry.screen_context and not entry.key
        assert entry.screen_expires_at == NOW + 120
    if signed:
        intent = bridge.owner_release_admission(
            owner, projection.CONV, projection.MESSAGE, projection.EMPTY
        )
        assert intent.phase == "staged" and intent.transfer_digest == endpoint.hub.witnessed
    endpoint.host = replace(
        endpoint.host,
        device=replace(endpoint.device, witness=transfer_screen.Witness(endpoint.sign)),
    )
    endpoint.hub.admit_status = 200
    endpoint.hub.lost_response = False
    if failure == "lost_response":
        # The admitted projection, not a new allow, recovers an attached proof.
        endpoint.now = NOW + 120
    assert (await run(retry=True))["action"] == "delivered"
    assert endpoint.runner.calls == endpoint.signed == len(set(endpoint.returns)) == 1
    assert len(endpoint.hub.admits) == (1 if failure == "lost_response" else 2)
    assert len(store.list()) == len(endpoint.attempts) == endpoint.saves == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("boundary", ["first", "refresh", "resend", "restart"])
@pytest.mark.parametrize("offset", [119, 120])
async def test_witness_deadline_at_allow_dispatch(lane, rig, monkeypatch, signed, boundary, offset):
    from local_operator.team_bridge import screening_observation as obs

    endpoint, store, _, run = lane
    root, _, owner = rig
    if signed:
        endpoint.runner.reply = releases.NEW_WORK
        assert (await run())["action"] == "hold"
        releases._decide(root, owner, "deliver", body="")

    # Let the real client initiate each attempt. A rejected stale POST is
    # already too late, so count attempts at the transport, not only successes.
    offsets = []
    http, refresh, ack = (
        endpoint.http,
        endpoint.auth.ensure_oauth_fresh_or_raise,
        journal._ack_screen,
    )

    def after_ack(*args, **kwargs):
        ack(*args, **kwargs)
        if boundary == "first":
            endpoint.now += offset

    async def after_refresh(*args, **kwargs):
        result = await refresh(*args, **kwargs)
        if kwargs["force"]:
            endpoint.now += offset
        return result

    async def transport(req):
        if req.url.path.endswith("/admit"):
            offsets.append(endpoint.now - NOW)
            if len(offsets) == 1:
                if boundary == "refresh":
                    return httpx.Response(401)
                if boundary == "resend":
                    assert obs.WIRE_KEY in json.loads(req.content)
                    endpoint.now += offset
                    return httpx.Response(400, json={"msg": "unsupported"})
                if boundary == "restart":
                    return httpx.Response(404, json={"msg": "unavailable"})
        return await http(req)

    if boundary == "resend":
        monkeypatch.setattr(obs, "hub_accepts", lambda _: True)
        monkeypatch.setattr(obs, "_REFUSED_UNTIL", {})
    monkeypatch.setattr(endpoint, "http", transport)
    monkeypatch.setattr(endpoint.auth, "ensure_oauth_fresh_or_raise", after_refresh)
    monkeypatch.setattr(journal, "_ack_screen", after_ack)
    result = await run(retry=signed)
    if boundary == "restart":
        assert result["action"] == "hold" and offsets == [0]
        new = secrets.token_bytes(32)
        keys.stage_master_key(root, new)
        store.rotate(new)
        keys.replace_master_key(root, new)
        store = SecretStore(keys.load_master_key(root), root)
        device = replace(endpoint.device, witness=transfer_screen.Witness(endpoint.sign))
        endpoint.host = TransferHost(device, endpoint.host.registration)
        endpoint.now += offset
        result = await run(retry=True)
    assert endpoint.now == NOW + offset
    assert offsets == ([] if boundary == "first" else [0]) + ([offset] if offset < 120 else [])
    assert endpoint.signed == len(endpoint.returns) == 1
    assert result["action"] == ("delivered" if offset < 120 else "hold")
    assert len(endpoint.attempts) == endpoint.saves == len(store.list()) == int(offset < 120)


@pytest.mark.asyncio
@pytest.mark.parametrize("admitted", [False, True])
async def test_legacy_ack_without_deadline_never_authorizes_a_new_post(lane, admitted):
    endpoint, store, _, run = lane
    endpoint.hub.admit_status = 200 if admitted else 404
    endpoint.hub.lost_response = admitted
    assert (await run())["action"] == "hold"
    # Re-seal the old context-only format under the real audit anchor. It is
    # evidence for recovery only, not a reason to fetch or sign a replacement.
    with store._write_transaction() as db:
        claims = journal._claims(db, store._master_key)
        [claim] = claims.values()
        assert claim.screen_context and claim.screen_expires_at == NOW + 120
        claims[claim.index] = replace(claim, admit=journal._SCREEN_ACK + claim.screen_context)
        journal._write_claims(db, store._master_key, claims)
    endpoint.hub.admit_status = 200
    endpoint.hub.lost_response = False
    assert (await run(retry=True))["action"] == ("delivered" if admitted else "hold")
    assert len(endpoint.hub.admits) == endpoint.signed == len(endpoint.returns) == 1
    assert len(endpoint.attempts) == endpoint.saves == len(store.list()) == int(admitted)
    assert store.verify_audit()[0]


@pytest.mark.asyncio
async def test_ack_never_authorizes_another_activation(lane):
    endpoint, store, _, run = lane
    endpoint.hub.admit_status = 404
    assert (await run())["action"] == "hold"
    assert endpoint.signed == len(endpoint.hub.admits) == 1
    # Same account, endpoint and key, but a genuinely different login.
    r = endpoint.r
    login = secrets.token_bytes(32)
    activated = _signed(
        _key(r.fa.endpoint_seed),
        "activated",
        *r.trust[:-1],
        "kid_endpoint_01",
        login,
        endpoint.device.pending_id,
        *asdict(r.target).values(),
    )
    device = replace(endpoint.device, activated=activated, login_digest=login)
    endpoint.host = replace(endpoint.host, device=device)
    endpoint.hub.admit_status = 200
    assert (await run(retry=True))["action"] == "hold"
    assert endpoint.signed == len(endpoint.hub.admits) == 1
    assert not endpoint.attempts and not store.list()


@pytest.mark.asyncio
async def test_signed_release_disabled_during_private_fetch(lane, rig, monkeypatch):
    endpoint, store, _, run = lane
    root, _, owner = rig
    endpoint.runner.reply = releases.NEW_WORK
    assert (await run())["action"] == "hold"
    releases._decide(root, owner, "deliver", body="")
    post = endpoint.post

    def disable(verb, raw, check):
        result = post(verb, raw, check)
        releases._setting(root, False)
        return result

    monkeypatch.setattr(endpoint, "post", disable)
    assert (await run(retry=True))["action"] == "hold"
    assert endpoint.paths[-1].endswith("/screen/fetch")
    assert not endpoint.signed and not endpoint.hub.admits and not store.list()


@pytest.mark.asyncio
async def test_reject_never_requests_device_witness(lane):
    endpoint, store, _, run = lane
    endpoint.runner.reply = releases.PRYING
    assert (await run())["action"] == "rejected"
    [reject] = endpoint.hub.admits
    assert reject["verdict"] == "reject" and not endpoint.signed and not store.list()
    assert not any("/bridge-delivery/" in p for p in endpoint.paths)


@pytest.mark.asyncio
async def test_committed_history_still_needs_witness_and_matching_delivery(lane):
    endpoint, store, _, run = lane
    endpoint.hub.recorded = True
    endpoint.admit = endpoint.admit[:-1] + bytes([endpoint.admit[-1] ^ 1])
    assert (await run())["action"] == "hold"
    assert not endpoint.hub.admits and endpoint.signed == len(endpoint.returns) == 1
    assert endpoint.paths[-1].endswith("/bridge/delivery")
    assert not endpoint.attempts and not store.list()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["fetch", "return", "refresh"])
async def test_withdrawn_policy_fences_witness_and_allow_retry(lane, rig, monkeypatch, boundary):
    endpoint, store, _, run = lane
    _, bridge, owner = rig
    post, http = endpoint.post, endpoint.http
    revoked = []

    def revoke():
        policy = bridge.current_screening_policy(owner)
        epoch = bridge.publish_screening_policy(
            owner,
            version=policy["version"],
            template_sha256=policy["template_sha256"],
            default_model=policy["default_model"],
            revision=policy["revision"] + "-changed",
            expected_epoch=policy["epoch"],
        )
        revoked.append(epoch > policy["epoch"])

    def private(verb, raw, check):
        result = post(verb, raw, check)
        if verb == boundary:
            revoke()
        return result

    async def public(req):
        if boundary == "refresh" and req.url.path.endswith("/admit"):
            revoke()
            return httpx.Response(401)
        return await http(req)

    monkeypatch.setattr(endpoint, "post", private)
    monkeypatch.setattr(endpoint, "http", public)
    assert (await run())["action"] == "hold"
    assert revoked == [True] and not endpoint.hub.admits and not endpoint.attempts
    assert endpoint.signed == int(boundary != "fetch") and not store.list()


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
@pytest.mark.parametrize("withdraw", ["device", "account", "org", "designation"])
async def test_authority_lost_while_save_waits_for_writer(lane, rig, monkeypatch, withdraw):
    endpoint, store, variables, run = lane
    _, bridge, owner = rig
    event_loop = asyncio.get_running_loop()
    waiting = event_loop.create_future()
    original = SecretStore._open

    def observe(self, *, for_write):
        connection = original(self, for_write=for_write)
        if (
            for_write
            and self.path == store.path
            and endpoint.r.secret in variables.redaction_values()
        ):
            # Only the save opens the DB after redaction. Start a competing
            # write before SQLite tries to take that transaction's lock.
            blocker.execute("BEGIN IMMEDIATE")

            def trace(sql):
                if sql == "BEGIN IMMEDIATE":
                    event_loop.call_soon_threadsafe(waiting.set_result, None)

            connection.set_trace_callback(trace)
        return connection

    with closing(sqlite3.connect(store.path, check_same_thread=False)) as blocker:
        with monkeypatch.context() as patch:
            patch.setattr(SecretStore, "_open", observe)
            task = asyncio.create_task(run())
            await asyncio.wait((task, waiting), return_when=asyncio.FIRST_COMPLETED)
        assert waiting.done() and blocker.in_transaction
        assert blocker.execute("SELECT count(*) FROM secrets").fetchone() == (0,)
        if withdraw == "device":
            endpoint.suppressed = True
        elif withdraw == "designation":
            bridge.update_designated_session(owner, None)
        else:
            endpoint.row.data[withdraw + "_id"] = "changed"
        blocker.rollback()
        assert (await task)["action"] == "hold"
    assert len(endpoint.attempts) == 1 and not endpoint.saves
    assert not store.list() and store.verify_audit()[0]
    assert not {"set", "inbox_save"} & {a.event for a in store.audit_entries()}
    with store._write_transaction() as db:
        assert not journal._read(db, store._master_key)
        [claim] = journal._claims(db, store._master_key).values()
        assert claim.key and claim.admit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary", ["bootstrap", "screen", "admit", "challenge", "claim", "before_saved", "saved"]
)
@pytest.mark.parametrize("withdraw", ["registration", "org"])
async def test_no_dispatch_after_authority_change(lane, monkeypatch, boundary, withdraw):
    endpoint, store, _, run = lane
    screen = conversation.screen_item
    http = endpoint.http
    changed = False

    def revoke():
        nonlocal changed
        changed = True
        if withdraw == "registration":
            endpoint.host.registration.close()
        else:
            endpoint.row.data["org_id"] = "other"

    async def after_screen(*args, **kwargs):
        result = await screen(*args, **kwargs)
        if boundary == "screen":
            revoke()
        return result

    async def after_response(req):
        result = await http(req)
        if req.url.path.endswith("/" + boundary) or (
            boundary == "before_saved"
            and req.url.path.endswith("/challenge")
            and json.loads(req.content)["verb"] == "saved"
        ):
            revoke()
        return result

    monkeypatch.setattr(conversation, "screen_item", after_screen)
    monkeypatch.setattr(endpoint, "http", after_response)
    result = await run()
    assert changed and result["action"] == "hold"
    if boundary in ("bootstrap", "screen"):
        assert not endpoint.hub.admits
    if boundary in ("bootstrap", "screen", "admit"):
        assert not any(path.endswith("/bridge/delivery") for path in endpoint.paths)
    committed = boundary in ("before_saved", "saved")
    assert len(endpoint.attempts) == int(boundary == "claim" or committed)
    assert endpoint.saves == int(boundary == "saved")
    assert len(store.list()) == int(committed)
    if committed:
        # An authenticated ack cannot retire the proof after a withdrawal.
        with store._write_transaction() as db:
            [entry] = journal._read(db, store._master_key).values()
            assert entry.released


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["bootstrap", "admit"])
async def test_foreign_refresh_snapshot_never_dispatched(lane, monkeypatch, verb):
    endpoint, store, _, run = lane
    refresh = endpoint.auth.ensure_oauth_fresh_or_raise
    http = endpoint.http
    rejected = []

    async def expire(req):
        if req.url.path.endswith("/" + verb):
            rejected.append(verb)
            return httpx.Response(401)
        return await http(req)

    async def switched(*args, **kwargs):
        snapshot = await refresh(*args, **kwargs)
        # The live row still matches by dispatch time. Only the snapshot
        # returned with this forced refresh belongs to the other tenant.
        if kwargs["force"]:
            snapshot["org_id"] = "other"
        return snapshot

    monkeypatch.setattr(endpoint, "http", expire)
    monkeypatch.setattr(endpoint.auth, "ensure_oauth_fresh_or_raise", switched)
    assert (await run())["action"] == "hold"
    assert rejected == [verb] and any(force for _, force in endpoint.auth.refresh_calls)
    assert not endpoint.attempts and not endpoint.saves and not store.list()


@pytest.mark.asyncio
async def test_first_pending_claim_fences_a_rotator_already_open_on_v2(lane, monkeypatch):
    from local_operator.secrets import store as store_module

    endpoint, store, _, run = lane
    with store._write_transaction() as db:
        store_module._enable_inbox_schema(db)
    with closing(store._open(for_write=True)) as old:
        assert old.execute("SELECT v FROM meta WHERE k='schema_version'").fetchone() == (b"2",)
        endpoint.fault = "lost"
        assert (await run())["action"] == "hold"
        assert len(endpoint.attempts) == 1 and not store.list()
        # v0.127.9 checks schema on open, then only reseals receipts. Replay
        # its writes even if it satisfied the old receipt fence.
        with pytest.raises(sqlite3.IntegrityError, match="inbox"), old:
            old.execute("BEGIN IMMEDIATE")
            store_module._write_meta_int(old, "inbox_rotation", 2)
            store_module._write_meta_int(old, "key_generation", 2)
        with pytest.raises(sqlite3.IntegrityError, match="inbox"), old:
            store_module._write_meta_int(old, "schema_version", 2)
    with monkeypatch.context() as patch:
        patch.setattr(store_module, "SCHEMA_VERSION", 2)
        with pytest.raises(IncompatibleStore):
            store.rotate(secrets.token_bytes(32))
    assert store.key_generation() == 1 and store.verify_audit()[0]
    endpoint.fault = ""
    assert (await run(retry=True))["action"] == "delivered"
    assert len(set(endpoint.attempts)) == len(store.list()) == endpoint.saves == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["delete", "rollback"])
async def test_damaged_queue_cannot_mint_a_second_claim(lane, damage):
    endpoint, store, _, run = lane
    previous = None
    if damage == "rollback":
        # A valid but older seal omits the ambiguous request just as surely
        # as deleting the queue. Keep the independent witness intact.
        previous_claim = journal._Claim(*(secrets.token_bytes(32) for _ in range(7)))
        journal._enqueue(store, previous_claim, guard=lambda: None)
        with store._write_transaction() as db:
            previous = db.execute("SELECT v FROM meta WHERE k='inbox_claims_v1'").fetchone()
    endpoint.fault = "lost"
    assert (await run())["action"] == "hold" and len(endpoint.attempts) == 1
    with store._write_transaction() as db:
        if damage == "delete":
            db.execute("DELETE FROM meta WHERE k='inbox_claims_v1'")
        else:
            assert previous is not None
            db.execute("UPDATE meta SET v=? WHERE k='inbox_claims_v1'", previous)
    endpoint.fault = ""
    assert (await run(retry=True))["action"] == "hold"
    assert len(endpoint.attempts) == 1 and not endpoint.saves and not store.list()
    with store._write_transaction() as db, pytest.raises(SecretCorrupt):
        journal._claims(db, store._master_key)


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


@pytest.mark.asyncio
async def test_deleted_copy_replays_without_a_notice(lane):
    endpoint, store, _variables, run = lane
    assert (await run())["action"] == "delivered"
    [record] = store.list()
    store.delete(record.name)
    # The receipt pins the name; once the operator removed the copy a replay
    # must not invite the agent to use a name that no longer exists.
    assert (await run())["action"] == "duplicate"
    assert [n["saved_name"] for n in getattr(endpoint, "notices")] == [record.name]
