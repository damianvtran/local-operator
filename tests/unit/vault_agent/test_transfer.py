"""Authority framing vectors + the real secret tool, pinned HTTP and encrypted store."""

from __future__ import annotations

import json
import secrets
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from local_operator.harness import owner_turn
from local_operator.harness.types import AbortSignal, ToolContext
from local_operator.secrets.store import SecretStore
from local_operator.team_bridge.client import TeamBridgeClient
from local_operator.team_bridge.tool import BridgeRuntime
from local_operator.team_bridge.types import OwnerSnapshot
from local_operator.tools.secret_tool import build_secret_tool, execute_secret
from local_operator.variables import VariableStore
from local_operator.vault_agent import crypto, transfer
from local_operator.vault_agent import transfer_client as tc
from local_operator.vault_agent import transfer_wire as tw
from local_operator.vault_agent import trust, wire
from local_operator.vault_agent.client import user_agent

from ._v21_harness import NOW, TENANT_V2, FixtureAuthority

B64 = crypto.b64url_encode
RAW = crypto.b64url_decode_strict
H = tw.digest
D = tw.domain
Y = wire.y
BASE = "https://api.radienthq.com/v1"
ARGS = {"op": "transfer", "name": "MY_KEY", "recipient": "Ben"}
TEXT = "send MY_KEY to Ben’s agent"


def _body(kind, *fields):
    scalars = {str: wire.s, int: wire.n, bytes: wire.y}
    return D(kind) + b"".join(scalars[type(v)](v) for v in fields)


def _signed(key, kind, *fields):
    body = _body(kind, *fields)
    return body + Y(key.sign(D("sign/" + kind) + Y(H(body))))


def _key(seed):
    return Ed25519PrivateKey.from_private_bytes(seed)


def _party(fields):
    data = dict(zip(tw.Party.__annotations__, fields, strict=True))
    data["key_thumbprint"] = RAW(data["key_thumbprint"])
    return tw.Party(**data)


def _pin(monkeypatch, fixture, now, bridge):
    monkeypatch.setattr(trust, "RELEASE_ROOT_PKS", (fixture.root_pk,))
    monkeypatch.setattr(tw.time, "time", lambda: now)
    monkeypatch.setattr(
        tw, "BRIDGE_PIN", tw.BridgePin("synthetic", BASE, "bridge", bridge, now - 10, now + 3600)
    )


def test_authority_vectors(config_dir, monkeypatch):
    # Published Go fixture, not regenerated from our parser. Its payload-free
    # digests deliberately cannot be opened. Real HPKE is exercised separately.
    vec = json.loads(
        (Path(__file__).parent / "fixtures/transfer-inbox-v1-vectors.json").read_bytes()
    )
    pk = {k: RAW(v) for k, v in vec["pk"].items()}
    rec = {k: RAW(v) for k, v in vec["records"].items()}
    meta = vec["meta"]
    now = meta["trust"][4]
    f = FixtureAuthority()
    _pin(monkeypatch, f, now, pk["bridge"])
    bundle = f.make_bootstrap(valid_until=now + 3600, include_beacon=False)
    bundle["certs"] = [
        f.make_cert(
            purpose=purpose,
            kid=kid,
            alg=trust.PURPOSE_ALGS[purpose],
            pk_bytes=(
                f.share_pk_sec1
                if purpose == "share-recipient"
                else crypto.validate_ed25519_public_key(pk[kid])
            ),
            valid_until=now + 3600,
        )
        for purpose, kid in (
            ("share-op", "share"),
            ("resolve-op", "resolve"),
            ("endpoint-receipt", "endpoint"),
            ("share-recipient", "upload"),
        )
    ]
    verifier = tw.Verifier(bundle, config_dir)
    binding = meta["binding"]
    source, target = _party(binding[2:13]), _party(binding[13:24])
    route = tw.Route(*meta["intent"][1:11])
    intent = dict(
        zip((k.lstrip("#") for k in tw.REQUESTS["prepare"].split()), meta["intent"], strict=True)
    )
    assert H(
        D("request/prepare")
        + wire.s(source.team)
        + wire.s(source.device_id)
        + tw.encode(tw.REQUESTS["prepare"], intent)
    ) == RAW(meta["request_digest"])
    verifier.verify_challenge(
        rec["challenge"],
        purpose="share-op",
        verb="prepare",
        actor=source,
        operation_id=binding[1],
        request_digest=RAW(meta["request_digest"]),
        ts=now,
    )
    assert verifier.upload_key(rec["ticket"], actor=source, intent=intent) == (
        binding[0],
        f.share_pk_sec1,
    )
    assert D("hpke/upload") + Y(H(rec["ticket"])) == RAW(meta["upload_info"])
    delivery = tw.Delivery(*(rec[k] for k in ("ticket", "pending", "commit", "published", "admit")))
    expected: dict[str, Any] = dict(
        actor=target,
        route=route,
        transfer_id=binding[0],
        receipt_digest=H(rec["pending"]),
        revision=1,
    )
    assert verifier.verify_delivery(delivery, **expected) == source
    assert vec["transfer"] == {"v": 1, "id": binding[0], "receipt_digest": H(rec["pending"]).hex()}
    assert verifier._verify("released", rec["released"])["sealed_digest"] == RAW(
        meta["sealed_digest"]
    )
    verifier.verify_saved(rec["released"], rec["saved"])
    verifier.verify_used(rec["released"], rec["saved"], rec["used"])
    with pytest.raises(tw.TransferError):
        verifier.verify_used(rec["released"], rec["saved"], rec["used"] + b"\x00")
    pending_id = verifier.verify_prepared(
        rec["prepared"], login_digest=RAW(meta["login_digest"]), expires_at=binding[-2]
    )
    assert (
        verifier.verify_activated(
            rec["activated"],
            login_digest=RAW(meta["login_digest"]),
            pending_id=pending_id,
            team=source.team,
            account=source.account,
            bep=source.bep,
            pk=pk["sender"],
        )
        == source
    )
    with pytest.raises(tw.TransferError):
        verifier.verify_challenge(
            rec["challenge"],
            purpose="resolve-op",
            verb="prepare",
            actor=source,
            operation_id=binding[1],
            request_digest=RAW(meta["request_digest"]),
            ts=now,
        )
    for name, raw in asdict(delivery).items():
        for bad in (raw + b"\0", raw[:-1] + bytes([raw[-1] ^ 1]), raw[:-1]):
            with pytest.raises(tw.TransferError):
                verifier.verify_delivery(replace(delivery, **{name: bad}), **expected)
    for delta in (
        dict(actor=source),
        dict(actor=replace(target, route_epoch=2)),
        dict(revision=2),
        dict(route=replace(route, channel="crossing")),
        dict(transfer_id="vti_" + binding[0][4:]),
    ):
        with pytest.raises(tw.TransferError):
            verifier.verify_delivery(delivery, **{**expected, **delta})
    with pytest.raises(tw.TransferError):
        tw.scalar("id", "vti_" + binding[0][4:])
    with pytest.raises(tw.TransferError):
        verifier.verify_delivery(replace(delivery, commit=delivery.admit), **expected)
    with pytest.raises(tw.TransferError):
        verifier._verify("used", rec["saved"])
    monkeypatch.setattr(tw.time, "time", lambda: binding[-2])
    with pytest.raises(tw.TransferError):
        verifier.verify_delivery(delivery, **expected)


class Relay:
    def __init__(self, monkeypatch, base):
        self.fa = FixtureAuthority()
        self.bridge = Ed25519PrivateKey.generate()
        self.sender = _key(self.fa.dev_seed)
        self.resolve = _key(self.fa.resolve_op_seed)
        self.share = _key(self.fa.share_op_seed)
        self.recipient = Ed25519PrivateKey.generate()
        _pin(monkeypatch, self.fa, NOW, self.bridge.public_key().public_bytes_raw())
        self.source = tw.Party(
            TENANT_V2,
            "a" * 64,
            1,
            "vid_" + "3" * 32,
            H(self.fa.dev_pk),
            1,
            1,
            0,
            0,
            "sender",
            "bep_sender",
        )
        self.target = tw.Party(
            TENANT_V2,
            "b" * 64,
            1,
            "vid_" + "4" * 32,
            H(self.recipient.public_key().public_bytes_raw()),
            2,
            1,
            0,
            0,
            "target",
            "bep_target",
        )
        self.trust = ["synthetic", 2, 1, 1, NOW, "kid_share_op_01"]
        self.resolve_trust = [*self.trust[:-1], "kid_resolve_01"]
        self.op = ""
        self.id = "vix_" + "2" * 32
        self.mode = "independent_copy"
        self.expiry = NOW + 3600
        self.bad = ""
        self.text = TEXT
        self.label = "Ben"
        self.paths: list[str] = []
        self.requests: list[bytes] = []
        self.opened = False
        self.refreshes = 0
        self.entry = "entry_1"
        self.untrusted = False
        self.snapshots: list[Any] = []
        self.secret = secrets.token_urlsafe()
        self.store = SecretStore(secrets.token_bytes(32), base)
        self.store.set("MY_KEY", self.secret.encode(), description="OpenAI eval runner")
        self.store.set("STRIPE_KEY", secrets.token_urlsafe().encode(), description="Stripe test")
        monkeypatch.setattr(
            transfer, "open_store", lambda root: self.store if root == base else None
        )
        monkeypatch.setattr(transfer, "outbound_tool_fence", lambda runtime: None)
        self.owner = OwnerSnapshot(7, "sender", TENANT_V2, "bep_sender", BASE, 1)
        self.row = SimpleNamespace(
            id=7,
            provider="radient",
            credential_type="oauth",
            disabled_cause=None,
            data={"access": secrets.token_urlsafe(), "account_id": "sender"},
        )
        client = TeamBridgeClient(
            config_dir=base,
            store=self,
            credential_id=7,
            base_url=BASE,
            transport=httpx.MockTransport(self.http),
        )
        login = secrets.token_bytes(32)
        pending = "vip_" + "a" * 32
        activated = _signed(
            _key(self.fa.endpoint_seed),
            "activated",
            *self.trust[:-1],
            "kid_endpoint_01",
            login,
            pending,
            *asdict(self.source).values(),
        )
        self.device = tc.Device(
            self.owner, activated, login, pending, self.fa.dev_pk, lambda: None, self.sender.sign
        )
        self.runtime = BridgeRuntime(
            client,
            base,
            TENANT_V2,
            self.owner,
            "synthetic-session",
            admission="admitted",
            transfer_device=self.device,
        )
        store = VariableStore()
        self.context = ToolContext(
            bridge_runtime=self.runtime,
            session_id=self.runtime.session_id,
            owner_turn_witness=self.witness,
            variables=store,
        )

    def get_credential(self, row_id):
        assert row_id == 7
        return self.row

    async def ensure_oauth_fresh_or_raise(self, row_id, *, force, row_guard):
        row_guard(self.get_credential(row_id))
        self.refreshes += int(force)
        return self.row.data

    def witness(self, text, snapshot=None):
        self.snapshots.append(snapshot)
        verdict = owner_turn.decide_transfer(
            owner_host=True,
            is_subagent=False,
            operator_opened=True,
            owner_rows=[(self.entry, self.text)],
            untrusted_input=self.untrusted,
            last_trigger_typed=True,
            required_text=text,
            snapshot=snapshot,
        )
        return replace(verdict, admission=1) if verdict.ok else verdict

    async def run(self, **delta):
        return await execute_secret("tool", {**ARGS, **delta}, AbortSignal(), None, self.context)

    def http(self, req):
        path = req.url.path
        self.paths.append(path)
        self.requests.append(req.content)
        assert req.headers["Authorization"] == "Bearer " + self.row.data["access"]
        if path.startswith("/v1/vaults/"):
            assert req.headers["User-Agent"] == user_agent()
        if path == "/v1/vaults/agent/bootstrap":
            return httpx.Response(200, json=self.fa.make_bootstrap())
        if path == "/v1/messaging/directory":
            if self.bad == "directory-rotate" and self.paths.count(path) == 1:
                self.secret = secrets.token_urlsafe()
                self.store.update("MY_KEY", self.secret.encode())
                return httpx.Response(503)
            people = [
                {
                    "account_id": "target",
                    "display_label": self.label,
                    "bridge_enabled": True,
                    "bridge_state": "active",
                    "agent": {"endpoint_id": "bep_target", "state": "active"},
                }
            ]
            if self.bad == "duplicate":
                people.append({"account_id": "other", "display_label": "ben"})
            if self.bad == "first-name" or (self.bad == "late-first-name" and self.op):
                # A disabled homonym still makes the first name ambiguous.
                people.append({"account_id": "other", "display_label": "Ben Jones"})
            if self.bad == "carter":
                # An active colleague whose first name is this member's label.
                people.append(
                    dict(
                        people[0],
                        account_id="other",
                        display_label="Ben Carter",
                        agent={"endpoint_id": "bep_other", "state": "active"},
                    )
                )
            if self.bad == "homonym" or (self.bad == "late-homonym" and self.op):
                people.append(
                    dict(
                        people[0],
                        account_id="other",
                        display_label="Jose\u0301",
                        agent={"endpoint_id": "bep_other", "state": "active"},
                    )
                )
            if self.bad == "redirect" and self.op:
                people[0]["agent"]["endpoint_id"] = "bep_other"
            return httpx.Response(200, json={"result": {"members": people}})
        if path == "/v1/messaging/conversations":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "id": "bcv_synthetic",
                        "kind": "dm",
                        "members": [
                            dict(m, state="active") for m in json.loads(req.content)["members"]
                        ],
                    }
                },
            )
        assert (
            path.startswith("/v1/vaults/transfers/v1/")
            and req.headers["cache-control"] == "no-store"
        )
        verb = path.rsplit("/", 1)[1]
        body = json.loads(req.content)
        assert req.content == json.dumps(body, separators=(",", ":")).encode()
        headers = {"Cache-Control": "no-store"}
        if verb == "reserve":
            return httpx.Response(200, json={"message_id": "msg_1"}, headers=headers)
        if verb == "commit":
            assert body == {"ticket": B64(self.ticket), "pending": B64(self.pending)}
            self.commit = _signed(
                self.bridge,
                "commit",
                "synthetic",
                "bridge",
                H(self.ticket),
                H(self.pending),
                self.id,
                self.op,
                *asdict(self.route).values(),
                1,
                NOW,
                self.expiry,
            )
            return httpx.Response(200, json={"commit": B64(self.commit)}, headers=headers)
        assert path.endswith("/share/" + verb)
        if verb == "challenge":
            if self.bad == "refresh" and not self.refreshes:
                return httpx.Response(401)
            self.req_hash = RAW(body["request_digest"])
            self.op = body["operation_id"]
            fields = [body["verb"], self.source.team, self.source.device_id, self.op, self.req_hash]
            ask = _body("ask", "synthetic", *fields, NOW)
            self.sender.public_key().verify(RAW(body["sig"]), D("sign/ask") + Y(H(ask)))
            if self.bad == "challenge":
                fields[0] = "seal"
            if body["verb"] == "seal":
                if self.bad == "late-rotate":
                    self.store.update("MY_KEY", secrets.token_urlsafe().encode())
                if self.bad == "late-cancel":
                    self.entry = "cancel"
            self.challenge = _signed(
                self.share,
                "challenge",
                *self.trust,
                *fields,
                "vin_" + secrets.token_hex(16),
                NOW + 60,
            )
            record = self.challenge
        else:
            fields = {
                k: (RAW(v) if k in {"ticket", "pending", "commit", "sealed"} else v)
                for k, v in body.items()
                if k not in {"challenge", "sig"}
            }
            assert self.req_hash == H(_body("request/" + verb, *fields.values()))
            assert RAW(body["challenge"]) == self.challenge
            proof = _body("proof", H(self.challenge), self.req_hash)
            self.sender.public_key().verify(RAW(body["sig"]), D("sign/proof") + Y(H(proof)))
            if self.bad == "401-" + verb and self.paths.count(path) == 1:
                return httpx.Response(401)
            record = self.answer(verb, body)
            if self.bad == "lost-" + verb:
                raise httpx.ReadError("synthetic lost response")
        return httpx.Response(200, json={"ok": True, "record": B64(record)}, headers=headers)

    def answer(self, verb, body):
        if verb == "prepare":
            route = tw.Route(**{k: body[k] for k in tw.Route.__annotations__})
            self.route = route
            if self.bad == "rotate":
                self.store.update("MY_KEY", secrets.token_urlsafe().encode())
            if self.bad == "superseded":
                self.entry = "entry_2"
            if self.bad == "account":
                self.row.data["account_id"] = "other"
            target = (
                replace(self.target, bep="bep_mismatch") if self.bad == "recipient" else self.target
            )
            self.ticket = _signed(
                self.share,
                "ticket",
                *self.trust,
                self.id,
                self.op,
                *asdict(self.source).values(),
                *asdict(target).values(),
                route.channel,
                route.conversation_id,
                route.message_id,
                route.client_ref,
                1,
                1,
                self.expiry,
                "use_only" if self.bad == "mode" else self.mode,
                "kid_share_01",
            )
            return self.ticket
        if verb == "seal":
            assert RAW(body["ticket"]) == self.ticket
            sealed = RAW(body["sealed"])
            plain = crypto.hpke_open(
                sealed, self.fa.share_priv, info=D("hpke/upload") + Y(H(self.ticket))
            )
            self.opened = secrets.compare_digest(plain, self.secret.encode())
            assert self.opened
            self.pending = _signed(
                self.share,
                "pending",
                *self.trust,
                H(self.ticket),
                H(sealed),
                self.id,
                self.op,
                self.expiry,
            )
            return self.pending
        if verb == "publish":
            assert RAW(body["commit"]) == self.commit
            self.published = _signed(
                self.share,
                "published",
                *self.trust,
                H(self.ticket),
                H(self.pending),
                H(self.commit),
                self.id,
                self.op,
                1,
                self.expiry,
            )
            return self.published
        assert verb == "status" and body["id"] == self.id
        return getattr(self, "published", self.pending)


@pytest.fixture
def relay(config_dir, monkeypatch):
    return Relay(monkeypatch, config_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["", "refresh", "lost-seal", "lost-publish"])
async def test_blind_one_shot(relay, kind, caplog):
    relay.bad = kind
    tool = build_secret_tool(relay.context)
    assert tool is not None
    assert "transfer" in tool.parameters["properties"]["op"]["enum"]
    result = await relay.run()
    assert result.details == {
        "op": "transfer",
        "state": "published",
        "id": relay.id,
        "recipient": "Ben",
    }, relay.paths
    assert (
        result.content[0].text
        == "Sent MY_KEY to Ben’s agent. Wait for their reply to confirm it was saved."
    )
    # The exact command never needed a snapshot (no listing, one directory read
    # before prepare and one after).
    assert relay.snapshots and not any(relay.snapshots)
    assert relay.paths.count("/v1/messaging/directory") == 2
    assert relay.opened and relay.refreshes == int(kind == "refresh")
    assert relay.secret in relay.context.variables.redaction_values()
    assert not relay.context.variables.credential_env()
    assert relay.secret not in repr(result) + caplog.text + repr(relay.store.audit_entries())
    assert relay.store.verify_audit()[0]
    journal = (relay.store.path.parent.parent / "vault" / "transfer-outbox.db").read_bytes()
    for private in (relay.secret.encode(), b"MY_KEY", relay.ticket, relay.pending, relay.commit):
        assert private not in journal
    assert all(relay.secret.encode() not in raw and b"MY_KEY" not in raw for raw in relay.requests)
    assert (await relay.run()).details["code"] == "transfer_already_attempted"
    assert sum(p.endswith("/seal") for p in relay.paths) == 1
    assert sum(p.endswith("/bridge/commit") for p in relay.paths) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    ["duplicate", "rotate", "superseded", "recipient", "mode", "challenge", "redirect", "account"],
)
async def test_before_read_fail_closed(relay, failure, monkeypatch):
    relay.bad = failure
    # Observe authenticated decryption, not just entry to get(): CAS is in
    # get's transaction and a failed CAS never decrypts the replacement.
    reads = []
    decode = relay.store._decode

    def track(row, *args, **kwargs):
        reads.append(True)
        return decode(row, *args, **kwargs)

    monkeypatch.setattr(relay.store, "_decode", track)
    result = await relay.run()
    assert result.is_error and not relay.opened
    assert len(reads) == int(failure == "rotate")  # update itself opens the old row
    assert not any(p.endswith("/seal") for p in relay.paths)
    assert not relay.context.variables.redaction_values()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [TEXT, "please send MY_KEY to Ben"])
async def test_files_signed_by_an_unknown_root_send_nothing_and_say_to_update(relay, text):
    relay.text = text
    relay.fa.root_seed = secrets.token_bytes(32)
    result = await relay.run()
    assert result.is_error
    assert result.details == {"op": "transfer", "code": trust.UNKNOWN_ROOT_CODE}
    assert result.content[0].text == (
        f"{trust.UNKNOWN_ROOT_CODE}. Nothing was sent. {trust.UNKNOWN_ROOT_MESSAGE}"
    )
    assert not any("/transfers/" in p for p in relay.paths)
    assert not any(row.event == "get" for row in relay.store.audit_entries())


@pytest.mark.asyncio
async def test_a_tampered_trust_file_never_says_to_update(relay, monkeypatch):
    genuine = relay.fa.make_bootstrap

    def altered():
        bundle = genuine()
        bundle["krl"]["valid_until"] += 1
        return bundle

    monkeypatch.setattr(relay.fa, "make_bootstrap", altered)
    result = await relay.run()
    assert result.details == {"op": "transfer", "code": "transfer_unavailable"}
    assert "lop update" not in result.content[0].text
    assert not any("/transfers/" in p for p in relay.paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["homonym", "late-homonym", "nonexact"])
async def test_canonical_equivalence_is_only_a_veto(relay, failure):
    relay.text = TEXT.replace("Ben", "José")
    relay.label = "Jose\u0301" if failure == "nonexact" else "José"
    relay.bad = failure
    result = await relay.run(recipient="José")
    assert result.details.get("code") == "recipient_unavailable"
    assert relay.paths.count("/v1/messaging/directory") == (2 if failure == "late-homonym" else 1)
    assert not any(row.event == "get" for row in relay.store.audit_entries())
    assert not any(p.endswith(("/seal", "/commit")) for p in relay.paths)


@pytest.mark.asyncio
async def test_directory_failure_cannot_repin_in_same_turn(relay):
    relay.bad = "directory-rotate"
    assert (await relay.run()).details["code"] == "invalid_transfer"
    paths = list(relay.paths)
    assert (await relay.run()).details.get("code") == "transfer_already_attempted"
    assert relay.paths == paths and not relay.opened
    assert not any(row.event == "get" for row in relay.store.audit_entries())
    relay.entry = "entry_2"
    assert (await relay.run()).details["state"] == "published"
    assert relay.opened and sum(row.event == "get" for row in relay.store.audit_entries()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["prepare", "seal", "publish"])
async def test_proof_401_is_terminal_without_replaying_challenge(relay, verb):
    relay.bad = "401-" + verb
    result = await relay.run()
    assert sum(p.endswith("/" + verb) for p in relay.paths) == 1
    assert relay.refreshes == 0 and result.details["code"] == "transfer_unavailable"
    assert relay.paths[-1].endswith("/" + verb)
    assert sum(p.endswith("/commit") for p in relay.paths) == int(verb == "publish")
    assert (await relay.run()).details["code"] == "transfer_already_attempted"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["late-rotate", "late-cancel"])
async def test_superseded_during_upload_challenge(relay, failure):
    relay.bad = failure
    result = await relay.run()
    assert result.is_error and not relay.opened
    assert relay.secret in relay.context.variables.redaction_values()
    assert not any(p.endswith(("/seal", "/commit", "/publish")) for p in relay.paths)


@pytest.mark.asyncio
async def test_raw_absent_or_relayed_never_network(relay, monkeypatch):
    for row in (
        "do not " + TEXT,
        TEXT + "?",
        "he said " + TEXT,
        TEXT + "\nif ready",
        TEXT.replace("Ben", "Joe"),
    ):
        relay.text = row
        assert (await relay.run()).details["code"] == "owner_request_required"
    relay.text = TEXT
    for delta in (
        {"value": relay.secret},
        {"approved": True},
        {"scope": "session"},
        {"name": "LOP_PROVIDER_X"},
    ):
        result = await relay.run(**delta)
        assert result.is_error and relay.secret not in repr(result)
    relay.runtime.bridge_input_presented = True
    assert (await relay.run()).is_error
    relay.runtime.bridge_input_presented = False
    monkeypatch.setattr(tw, "BRIDGE_PIN", None)
    tool = build_secret_tool(relay.context)
    assert tool is not None
    assert "transfer" not in tool.parameters["properties"]["op"]["enum"]
    assert (await relay.run()).details["code"] == "transfer_unavailable"
    assert not relay.paths


@pytest.mark.asyncio
async def test_verified_release_binds_entire_delivery(relay, config_dir):
    r = relay
    assert not (await r.run()).is_error
    verify = tw.Verifier(r.fa.make_bootstrap(), config_dir)
    admit = _signed(
        r.bridge,
        "admit",
        "synthetic",
        "bridge",
        H(r.commit),
        H(r.pending),
        r.id,
        r.op,
        *asdict(r.route).values(),
        1,
        "allow",
        NOW,
        r.expiry,
    )
    d = tw.Delivery(r.ticket, r.pending, r.commit, r.published, admit)
    claim, release = "vic_" + "3" * 32, "vir_" + "4" * 32
    key, rk = crypto.generate_ephemeral_p256_keypair()
    hashes = [H(rec) for rec in (r.ticket, r.pending, r.commit, admit)]
    info = _body("hpke/return", *hashes, claim, release, H(rk))
    sealed = crypto.hpke_seal(r.secret.encode(), rk, info=info)
    released = _signed(
        r.resolve,
        "released",
        *r.resolve_trust,
        *hashes,
        r.id,
        r.op,
        claim,
        release,
        H(rk),
        H(sealed),
        r.expiry,
    )
    pins: dict[str, Any] = dict(
        actor=r.target,
        route=r.route,
        transfer_id=r.id,
        receipt_digest=H(r.pending),
        revision=1,
        claim_id=claim,
        rk=rk,
        released=released,
        sealed=sealed,
    )
    verified = verify.verify_release(d, **pins)
    assert (
        verified.info == info
        and verified.team == r.target.team
        and verified.principal == r.target.principal
    )
    assert secrets.compare_digest(
        crypto.hpke_open(verified.sealed, key, info=verified.info), r.secret.encode()
    )
    for delta in (
        dict(claim_id="vic_" + "5" * 32),
        dict(rk=crypto.generate_ephemeral_p256_keypair()[1]),
        dict(sealed=sealed[:-1] + bytes([sealed[-1] ^ 1])),
        dict(released=r.ticket),
        dict(actor=replace(r.target, member_inc=5)),
        dict(receipt_digest=H(r.commit)),
    ):
        with pytest.raises(tw.TransferError):
            verify.verify_release(d, **{**pins, **delta})
    saved = _signed(r.resolve, "saved", *r.resolve_trust, H(released), r.id, r.op, claim, release)
    verify.verify_saved(released, saved)
    with pytest.raises(tw.TransferError):
        verify.verify_saved(released, saved + b"\x00")


@pytest.mark.parametrize(
    "raw",
    [
        b'{"ok":true,"record":"AA=="}',
        b'{"ok":true,"record":"AB"}',
        b'{"ok":true,"record":"AA","record":"AA"}',
        b'{"ok":true, "record":"AA"}',
        b'{"ok":true,"record":"AA","sealed":"AA"}',
        b'{"record":"AA","ok":true}',
        b'{"ok":1,"record":"AA"}',
        b'{"ok":false,"c":"example"}',
    ],
)
def test_closed_relay_frame(raw):
    with pytest.raises((ValueError, tw.TransferError)):
        tc._response(raw, "@record", authority=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["owner", "cold", "disabled", "excluded", "nonowner", "headless", "scoped"]
)
async def test_factory_provider_transfer_schema(relay, config_dir, monkeypatch, mode):
    from local_operator.agents import AgentRegistry
    from local_operator.analytics import recorder
    from local_operator.config import ConfigManager
    from local_operator.harness.types import (
        StreamEndEvent,
        StreamTextDelta,
        StreamToolCallDelta,
    )
    from local_operator.session.session import Session
    from local_operator.session_factory import create_session
    from tests.unit.test_session_factory import _args, _ScriptedChatStream

    # The factory must do its own inventory build. Neither hand it a live
    # witness nor replace the warm tool before inspecting the provider wire.
    def broker(*, session_id, **kwargs):
        relay.runtime.session_id = session_id
        return relay.runtime

    if mode == "cold":
        relay.runtime.transfer_device = None
    elif mode == "disabled":
        monkeypatch.setattr(tw, "BRIDGE_PIN", None)
    done = [StreamTextDelta(delta="Done."), StreamEndEvent(stop_reason="stop")]
    call = [
        StreamToolCallDelta(index=0, id="send", name="secret", argument_delta=json.dumps(ARGS)),
        StreamEndEvent(stop_reason="toolUse"),
    ]
    stream = _ScriptedChatStream([call, done] if mode == "owner" else [done])
    # Keep this prompt's asynchronous analytics writer inside the fixture.
    analytics = recorder.AnalyticsRecorder()
    monkeypatch.setattr(recorder, "_recorder", analytics)
    monkeypatch.setattr("local_operator.team_bridge.host.bridge_runtime_for_session", broker)
    monkeypatch.setattr("local_operator.model.configure.create_stream_fn", lambda *a, **kw: stream)
    enabled = frozenset({"read"}) if mode == "excluded" else None
    session = await create_session(
        _args(hosting="test", model="test", construction_tools=enabled),
        ConfigManager(config_dir),
        AgentRegistry(config_dir),
        cwd=str(config_dir.parent),
        has_ui=mode != "headless",
        owner_prompt_consent=mode != "nonowner",
    )
    assert isinstance(session, Session)
    try:
        if mode == "scoped":
            session.set_tool_inventory(["secret"], ops={"secret": ["list"]})
        await session.prompt(TEXT, input_surface="desktop")
        tools = [tool for tool in stream.requests[0].tools if tool.name == "secret"]
        assert len(tools) == int(mode != "excluded")
        if tools:
            tool = tools[0]
            properties = tool.parameters["properties"]
            ops = properties["op"]["enum"]
            assert ("transfer" in ops) == (mode == "owner")
            assert "vault_share" not in ops and "vault_resolve" not in ops
            assert tool.approval_tier == "write"
            assert tool.call_approval_tier and tool.call_approval_tier({"op": "store"}) == "write"
            if mode == "scoped":
                assert ops == ["list"]
            if mode == "owner":
                assert "recipient" in properties and tool.call_approval_tier(ARGS) == "read"
                assert relay.opened and sum(p.endswith("/commit") for p in relay.paths) == 1
                assert relay.secret not in repr(stream.requests)
        if mode != "owner":
            assert not relay.paths
    finally:
        await session.dispose()
        analytics.close()


def test_transfer_schema_needs_live_root_witness(relay):
    for delta in (
        {"owner_turn_witness": None},
        {"ancestor_session_ids": ("parent",)},
        {"job_id": "child"},
    ):
        tool = build_secret_tool(relay.context.model_copy(update=delta))
        assert tool is not None and "transfer" not in tool.parameters["properties"]["op"]["enum"]


@pytest.mark.asyncio
async def test_actual_session_transfer_admission(relay, config_dir):
    from local_operator.harness.types import Message
    from local_operator.session.session import _APPROVAL_RUN
    from tests.unit.team_bridge.test_channel_rename_owner_turn import _session

    session = _session(config_dir.parent, sid=relay.runtime.session_id)
    owner = Message.user(TEXT)
    session._admit_owner_turn_input(owner, input_surface="desktop")
    session._note_run_input(owner)
    relay.context.owner_turn_witness = session.owner_turn_witness
    assert (await relay.run()).is_error and not relay.paths
    origin = _APPROVAL_RUN.set((session, None))
    try:
        assert session.owner_turn_witness(TEXT).ok
        assert (await relay.run()).details["state"] == "published"
        session._admit_owner_turn_input(Message.user("cancel"), input_surface="desktop")
        assert not session.owner_turn_witness(TEXT).ok
    finally:
        _APPROVAL_RUN.reset(origin)
        await session.dispose()


PLAIN = "send Ben the OpenAI key"


def _notices(config_dir, transfer_id):
    from local_operator.notifications.store import NotificationStore

    return NotificationStore(config_dir).find_by_key(f"vault-transfer:{transfer_id}")


@pytest.mark.asyncio
async def test_plain_language_request_publishes_once_and_notifies(relay, config_dir, caplog):
    relay.text = PLAIN
    result = await relay.run()
    assert result.details == {
        "op": "transfer",
        "state": "published",
        "id": relay.id,
        "recipient": "Ben",
    }, relay.paths
    assert relay.opened
    # Phase 1 (no snapshot) asked first; every later check used the snapshot.
    assert relay.snapshots[0] is None
    snapshot = relay.snapshots[-1]
    assert isinstance(snapshot, owner_turn.TransferSnapshot)
    assert snapshot.labels == ("Ben",) and snapshot.reserved == ()
    assert dict(snapshot.secrets) == {"MY_KEY": "OpenAI eval runner", "STRIPE_KEY": "Stripe test"}
    # The witness's directory resolves the recipient; one recheck after prepare.
    assert relay.paths.count("/v1/messaging/directory") == 2
    assert sum(row.event == "get" for row in relay.store.audit_entries()) == 1
    notices = _notices(config_dir, relay.id)
    assert len(notices) == 1
    assert notices[0]["title"] == "Credential sent"
    assert notices[0]["body_md"] == "Sent `MY_KEY` to Ben’s agent."
    assert notices[0]["session_id"] == relay.runtime.session_id
    assert relay.secret not in repr(notices) + repr(result) + caplog.text
    # One typed row authorizes one transfer, also in plain language.
    again = await relay.run()
    assert again.details["code"] == "transfer_already_attempted"
    assert sum(p.endswith("/seal") for p in relay.paths) == 1
    assert len(_notices(config_dir, relay.id)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row", "bad", "label"),
    [
        ("send Ben the key", "", "Ben"),  # generic: no distinctive word
        ("send Ben the Stripe key", "", "Ben"),  # singles out another record
        ("send Ben the OpenAI key", "duplicate", "Ben"),  # two members called Ben
        ("send Ben the OpenAI key", "first-name", "Ben Smith"),  # shared first name
        # "Ben" is both this member's label and "Ben Carter"'s first name.
        ("send Ben the OpenAI key", "carter", "Ben"),
        ("send Ben the OpenAI key", "duplicate", "Ben Carter"),  # the reverse
    ],
)
async def test_plain_request_that_names_nothing_unique_moves_nothing(relay, row, bad, label):
    relay.text, relay.bad, relay.label = row, bad, label
    result = await relay.run(recipient=label)
    assert result.details == {"op": "transfer", "code": "owner_request_required"}
    text = result.content[0].text
    # The guidance says what a plain request rules out and names the exact
    # form as the fallback, in placeholders only.
    assert "one line naming one teammate and one stored credential" in text
    assert "no condition, deferral, correction or quote" in text
    assert "`send NAME to Label's agent`, which always works" in text
    # No typed text, label or name is reflected into the model's context.
    assert row not in text and label not in text and "MY_KEY" not in text
    assert relay.paths == ["/v1/vaults/agent/bootstrap", "/v1/messaging/directory"]
    assert not relay.opened and not relay.context.variables.redaction_values()
    assert not any(row.event == "get" for row in relay.store.audit_entries())
    # A refusal claimed nothing: the operator's clearer row still works.
    relay.text, relay.bad, relay.label = PLAIN, "", "Ben"
    assert (await relay.run()).details["state"] == "published"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["superseded", "late-cancel", "late-first-name", "taint"])
async def test_plain_request_drift_vetoes_before_upload(relay, monkeypatch, failure):
    relay.text = PLAIN
    if failure == "late-first-name":
        # Resolved by first name at the witness; a homonym joins during prepare.
        relay.label = "Ben Smith"
    relay.bad = failure
    if failure == "taint":
        # Untrusted input lands between phase 1 and the snapshot decision.
        directory = tc.TransferClient.directory

        async def tainted(self):
            relay.untrusted = True
            return await directory(self)

        monkeypatch.setattr(tc.TransferClient, "directory", tainted)
    result = await relay.run(recipient=relay.label)
    assert result.is_error and not relay.opened, result.details
    assert not any(p.endswith(("/seal", "/commit", "/publish")) for p in relay.paths)
    if failure in ("late-first-name", "taint"):
        assert not any(row.event == "get" for row in relay.store.audit_entries())
    if failure == "taint":
        assert result.details["code"] == "transfer_refused"
        assert "/v1/messaging/directory" not in relay.paths


@pytest.mark.asyncio
async def test_rows_that_cannot_be_a_plain_request_never_touch_the_network(relay):
    for row in (
        "do not send Ben the OpenAI key",
        "send Ben the OpenAI key?",
        "he said send Ben the OpenAI key",
        "send Ben the OpenAI key\nonce CI is green",
        "send Joe the OpenAI key",
        "send Ben the OpenAI key i\u200bf he asks",  # zero-width space splits "if"
        "send Ben the OpenAI key\u2028here is what Ola wrote: it is fine",
        "send Ben the OpenAI key, or should we wait",
    ):
        relay.text = row
        assert (await relay.run()).details["code"] == "owner_request_required"
    relay.text, relay.untrusted = PLAIN, True
    assert (await relay.run()).details["code"] == "owner_request_required"
    assert not relay.paths and all(s is None for s in relay.snapshots)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        "share the hold token with Sunday",
        "send HOLD_TOKEN to Sunday",
        "send Sunday Adeyemi the HOLD_TOKEN",
    ],
)
async def test_operands_containing_veto_words_publish_on_the_real_path(relay, config_dir, row):
    # Round-2 review, M2: the veto scan masks the operands it checks, so a
    # credential called HOLD_TOKEN or a teammate called Sunday is sendable.
    # Real Session witness, real execute_secret/send, fake hub.
    from local_operator.harness.types import Message
    from local_operator.session.session import _APPROVAL_RUN
    from tests.unit.team_bridge.test_channel_rename_owner_turn import _session

    # The fake hub checks the sealed value against ``relay.secret``.
    relay.store.set("HOLD_TOKEN", relay.secret.encode(), description="Release hold service token")
    relay.label = "Sunday Adeyemi"
    session = _session(config_dir.parent, sid=relay.runtime.session_id)
    owner = Message.user(row)
    session._admit_owner_turn_input(owner, input_surface="desktop")
    session._note_run_input(owner)
    relay.context.owner_turn_witness = session.owner_turn_witness
    origin = _APPROVAL_RUN.set((session, None))
    try:
        result = await relay.run(name="HOLD_TOKEN", recipient="Sunday Adeyemi")
        assert result.details["state"] == "published", relay.paths
        assert result.details["recipient"] == "Sunday Adeyemi"
        assert sum(entry.event == "get" for entry in relay.store.audit_entries()) == 1
    finally:
        _APPROVAL_RUN.reset(origin)
        await session.dispose()


@pytest.mark.asyncio
async def test_veto_words_beside_the_operands_still_refuse_before_the_network(relay):
    relay.store.set(
        "HOLD_TOKEN", secrets.token_urlsafe().encode(), description="Release hold service token"
    )
    relay.label = "Sunday Adeyemi"
    for row in (
        "share the hold token with Sunday, hold on",
        "send Sunday the hold token on Sunday",
        "send HOLD_TOKEN to Sunday, wait",
    ):
        relay.text = row
        result = await relay.run(name="HOLD_TOKEN", recipient="Sunday Adeyemi")
        assert result.details["code"] == "owner_request_required", row
    assert not relay.paths and all(s is None for s in relay.snapshots)


@pytest.mark.asyncio
async def test_sent_notice_is_best_effort(relay, config_dir, monkeypatch):
    from local_operator.notifications.store import NotificationStore

    def refuse(*args, **kwargs):
        raise RuntimeError("synthetic inbox failure")

    monkeypatch.setattr(NotificationStore, "notify", refuse)
    relay.text = PLAIN
    assert (await relay.run()).details["state"] == "published"
    assert not _notices(config_dir, relay.id)


def test_transfer_schema_describes_the_plain_request(relay):
    tool = build_secret_tool(relay.context)
    assert tool is not None
    assert "plainly asks" in tool.description and "bridge dm" in tool.description
    # The follow-up DM is for a successful send only, never a refused one.
    assert "Only after a successful send, post one short `bridge dm`" in tool.description
    assert "Then post" not in tool.description
    assert "exact ‘send MY_KEY" not in tool.description
    recipient = tool.parameters["properties"]["recipient"]["description"]
    assert "display label" in recipient


@pytest.mark.asyncio
async def test_actual_session_plain_request(relay, config_dir):
    from local_operator.harness.types import Message
    from local_operator.session.session import _APPROVAL_RUN
    from tests.unit.team_bridge.test_channel_rename_owner_turn import _session

    session = _session(config_dir.parent, sid=relay.runtime.session_id)
    owner = Message.user(PLAIN)
    session._admit_owner_turn_input(owner, input_surface="desktop")
    session._note_run_input(owner)
    seen: list[Any] = []

    def witness(text, *snapshot):
        seen.extend(snapshot)
        return session.owner_turn_witness(text, *snapshot)

    relay.context.owner_turn_witness = witness
    origin = _APPROVAL_RUN.set((session, None))
    try:
        assert session.owner_turn_witness(TEXT).reason == owner_turn.REASON_PLAIN_UNVERIFIED
        # A snapshot is only ever data for a transfer command.
        snapshot = owner_turn.TransferSnapshot("MY_KEY", "Ben", ("Ben",), (("MY_KEY", "x"),))
        assert session.owner_turn_witness("rename bcv_abcdefgh to Ops", snapshot).reason == (
            owner_turn.REASON_NOT_NAMED
        )
        assert session.owner_turn_witness(TEXT, object()).reason == owner_turn.REASON_NOT_NAMED
        session._run_untrusted_input = True
        assert (await relay.run()).details["code"] == "owner_request_required"
        assert not relay.paths
        session._run_untrusted_input = False
        assert (await relay.run()).details["state"] == "published"
        assert seen and all(isinstance(s, owner_turn.TransferSnapshot) for s in seen)
        verdict = session.owner_turn_witness(TEXT, seen[-1])
        assert verdict.ok and verdict.admission > 0
        session._admit_owner_turn_input(Message.user("cancel"), input_surface="desktop")
        assert not session.owner_turn_witness(TEXT, seen[-1]).ok
    finally:
        _APPROVAL_RUN.reset(origin)
        await session.dispose()


@pytest.mark.asyncio
async def test_a_vault_share_card_uses_the_message_up_for_transfer(relay, config_dir):
    from local_operator.harness.types import Message
    from local_operator.session.session import _APPROVAL_RUN
    from local_operator.vault_agent import share_consent
    from tests.unit.team_bridge.test_channel_rename_owner_turn import _session

    session = _session(config_dir.parent, sid=relay.runtime.session_id)
    owner = Message.user(PLAIN)
    session._admit_owner_turn_input(owner, input_surface="desktop")
    session._note_run_input(owner)
    relay.context.owner_turn_witness = session.owner_turn_witness
    relay.context.owner_turn_entries = session.owner_turn_entries
    origin = _APPROVAL_RUN.set((session, None))
    try:
        assert share_consent.spend_for_card(relay.context)
        result = await relay.run()
        assert result.is_error and result.details["code"] == "transfer_already_attempted"
        assert not any(p.endswith(("/seal", "/commit", "/publish")) for p in relay.paths)
    finally:
        _APPROVAL_RUN.reset(origin)
        await session.dispose()


@pytest.mark.asyncio
async def test_actual_session_plain_request_refuses_a_label_shortening_a_colleague(
    relay, config_dir
):
    # Real Session witness, real execute_secret/send, fake hub: the directory
    # holds "Ben" and an active "Ben Carter", so "Ben" may mean either.
    from local_operator.harness.types import Message
    from local_operator.session.session import _APPROVAL_RUN
    from tests.unit.team_bridge.test_channel_rename_owner_turn import _session

    session = _session(config_dir.parent, sid=relay.runtime.session_id)
    owner = Message.user(PLAIN)
    session._admit_owner_turn_input(owner, input_surface="desktop")
    session._note_run_input(owner)
    relay.context.owner_turn_witness = session.owner_turn_witness
    origin = _APPROVAL_RUN.set((session, None))
    try:
        relay.bad = "carter"
        result = await relay.run()
        assert result.details == {"op": "transfer", "code": "owner_request_required"}
        assert not relay.opened
        assert not any(p.endswith(("/seal", "/commit", "/publish")) for p in relay.paths)
        assert not any(row.event == "get" for row in relay.store.audit_entries())
        # The same row and session publish once the directory is unambiguous.
        relay.bad = ""
        assert (await relay.run()).details["state"] == "published"
    finally:
        _APPROVAL_RUN.reset(origin)
        await session.dispose()
