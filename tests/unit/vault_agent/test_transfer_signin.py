"""Real Radient flow and encrypted host keys; synthetic issuer and private port only."""

from __future__ import annotations

import base64
import hashlib
import json
import pickle
import re
import secrets
import time
import urllib.parse
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from local_operator.harness.types import AbortSignal
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.oauth import radient
from local_operator.providers.oauth.callback_server import LoginCallbacks, LoginError
from local_operator.secrets.runtime import SecretsMapping
from local_operator.team_bridge.types import OwnerSnapshot
from local_operator.vault_agent import eligibility, keys, transfer_wire, trust, wire
from local_operator.vault_agent.transfer_client import Device
from local_operator.vault_agent.transfer_signin import (
    LiveRoute,
    ProtectedChild,
    ProtectedPairing,
    TransferContinuation,
    TransferSignIn,
)

from ._v21_harness import NOW, FixtureAuthority
from .test_native_grants import _commit, _grant
from .test_transfer import BASE, _pin, _signed
from .test_v21_blind_share_resolve_and_op_status import _setup_gen2_device

_REDIRECT = "http://localhost:54549/callback"
_FIRST = ProtectedChild(
    "11111111-1111-1111-1111-111111111111", "a" * 64, "native-account", "bep_A:1"
)
_SECOND = ProtectedChild(
    "22222222-2222-2222-2222-222222222222", "b" * 64, "native-account", "bep_B:2"
)
_PUBLIC_FIELDS = {
    "client_id",
    "redirect_uri",
    "response_type",
    "scope",
    "state",
    "code_challenge",
    "code_challenge_method",
}


def _h(raw: bytes) -> bytes:
    return hashlib.sha256(raw).digest()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _signed_fields(raw: bytes, kind: str, schema: str, pk_index: int | bytes) -> list[Any]:
    """Independent decoder/verifier per Authority TRANSFER-INBOX-V1, not the signer."""
    values: list[Any] = []
    rest = raw
    for tag in "S" + schema + "B":
        assert rest[0] == {"S": 1, "N": 2, "B": 4}[tag]
        if tag == "N":
            values.append(int.from_bytes(rest[1:9], "big"))
            rest = rest[9:]
        else:
            length = int.from_bytes(rest[1:5], "big")
            value, rest = rest[5 : length + 5], rest[length + 5 :]
            values.append(value.decode("ascii") if tag == "S" else value)
    assert not rest
    assert values.pop(0) == "radient-vault-inbox-v1/" + kind
    signature = values.pop()
    assert len(signature) == 64
    public = values[pk_index] if isinstance(pk_index, int) else pk_index
    domain = b"radient-vault-inbox-v1/sign/" + kind.encode("ascii")
    message = b"\x01" + len(domain).to_bytes(4, "big") + domain + b"\x04\0\0\0\x20" + _h(raw[:-69])
    Ed25519PublicKey.from_public_bytes(public).verify(signature, message)
    return values


class SyntheticPort:
    def __init__(self, root: Path, mode: str) -> None:
        self.root = root
        self.mode = mode
        self.events: list[str] = []
        self.activation: Activation | None = None
        self.results: list[TransferContinuation] = []
        self.query: dict[str, str] = {}
        self.signal = AbortSignal()
        self.code = secrets.token_hex(24)
        self.session = secrets.token_hex(32)
        self.witness: tuple[bytes, str] | None = None
        self.redeemed: tuple[bytes, bytes] | None = None
        self.exchange = b""
        self.install = b""
        self.code_digest = b""
        self.commitment = b""
        self.signin = TransferSignIn(root, "synthetic", self)

    async def register(self, signed_install: bytes) -> bytes | None:
        self.events.append("register")
        self.install = signed_install
        if self.mode == "unavailable":
            raise OSError(self.session)
        return bytes(32) if self.mode == "bad-ack" else _h(signed_install)

    async def paired(self, install_digest: bytes, code_digest: bytes) -> ProtectedPairing | None:
        self.events.append("paired")
        self.commitment, self.code_digest = install_digest, code_digest
        if self.mode == "non-team" or self.redeemed != (install_digest, code_digest):
            return None
        self.redeemed = None
        if self.mode == "lost":
            raise OSError(self.session)
        if self.mode == "stop-resume":
            eligibility.set_local_stop(self.root, True)
            eligibility.set_local_stop(self.root, False)
        if self.mode == "abort":
            self.signal.abort()
        if self.mode == "replace-key":
            keys.delete_seed(self.signin._install_slot, self.root)
            keys.load_or_create_seed(self.signin._install_slot, self.root)
        pair = ProtectedPairing(
            install_digest,
            code_digest,
            self.exchange,
            (_FIRST, _SECOND),
            int(time.time() * 1000) + 60_000,
        )
        return {
            "other-child": replace(pair, children=(_FIRST, replace(_SECOND, account="other"))),
            "wrong-install": replace(pair, install_digest=bytes(32)),
            "wrong-code": replace(pair, code_digest=bytes(32)),
            "no-receipt": replace(pair, exchange_digest=b""),
            "lookup-as-receipt": replace(pair, exchange_digest=code_digest),
            "expired": replace(pair, expires_at_ms=int(time.time() * 1000)),
            "extended": replace(pair, expires_at_ms=int(time.time() * 1000) + 900_000),
            "empty": replace(pair, children=()),
            "duplicate": replace(pair, children=(_FIRST, replace(_FIRST, bep="bep_other"))),
            "unsorted": replace(pair, children=(_SECOND, _FIRST)),
            "principal": replace(pair, children=(_FIRST, replace(_SECOND, principal="label"))),
            "route": replace(pair, children=(_FIRST, replace(_SECOND, bep="vep_foreign"))),
            "team": replace(pair, children=(_FIRST, replace(_SECOND, team="tenant"))),
        }.get(self.mode, pair)

    def on_paired(self, continuation: TransferContinuation) -> Activation | None:
        self.events.append("handoff")
        self.results.append(continuation)
        return self.activation

    def _navigate(self, url: str, **_: Any) -> None:
        self.events.append("navigate")
        pairs = urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query)
        self.query = dict(pairs)
        assert len(self.query) == len(pairs)
        # Only the synthetic private provider transaction can issue a witness.
        # SAML/SSO may still mint an ordinary, perfectly valid OAuth session.
        provider = {"sso": "saml", "microsoft": "microsoft"}.get(self.mode, "google")
        if "inbox_commitment" in self.query and provider in ("google", "microsoft"):
            fields = _signed_fields(self.install, "install", "SSSBBBBN", 6)
            assert self.query["inbox_commitment"] == _b64(_h(self.install))
            challenge = "other" if self.mode == "wrong-s256" else _b64(fields[4])
            self.witness = (_h(self.install), challenge)
        if self.mode == "stop":
            eligibility.set_local_stop(self.root, True)

    def _callback(self) -> str:
        if self.mode == "bare":
            return self.code
        state = "different" if self.mode == "wrong-state" else self.query["state"]
        return self.code + "#" + state

    def _provider(self, request: httpx.Request) -> httpx.Response:
        assert not request.url.query
        if request.method == "POST":
            self.events.append("token")
            assert str(request.url) == "https://api.radienthq.com/v1/auth/oauth/token"
            body = json.loads(request.content)
            verifier = body.pop("code_verifier")
            assert _b64(_h(verifier.encode("ascii"))) == self.query["code_challenge"]
            assert body == {
                "client_id": "lop",
                "code": self.code,
                "redirect_uri": _REDIRECT,
                "grant_type": "authorization_code",
            }
            if self.mode != "failed" and self.witness == (
                _h(self.install),
                self.query["code_challenge"],
            ):
                self.redeemed = (_h(self.install), _h(body["code"].encode()))
                self.exchange = _h(secrets.token_bytes(32))
            # Untrusted fields must not opt in, supply the receipt or select a Team.
            return httpx.Response(
                403 if self.mode == "failed" else 200,
                json={"access_token": self.session, "inbox": {"team": "other", "eligible": True}},
            )
        self.events.append("me")
        assert str(request.url) == "https://api.radienthq.com/v1/me"
        assert request.headers["Authorization"] == "Bearer " + self.session
        account = "switched" if self.mode == "switched" else "native-account"
        return httpx.Response(
            401 if self.mode == "failed-me" else 200,
            json={"result": {"identity": {"account_id": account}, "account": {"id": account}}},
        )

    async def login(self, store: AuthStore | None = None) -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(self._provider)) as client:
            flow = radient.RadientOAuthFlow(
                LoginCallbacks(on_auth_url=self._navigate, on_manual_code_input=self._callback),
                http_client=client,
                manual_input_only=True,
                signal=self.signal,
                transfer_signin=None if self.mode == "ordinary" else self.signin,
            )
            try:
                result = await flow.run()
                if store is not None:
                    assert not self.activation or not self.activation.devices
                    return store.complete_radient_login(result).data
                return radient.consume_verified_login(result)
            finally:
                assert flow._verifier is None and flow._pending is None


class Activation:
    """Synthetic Console at the private port; real released-root verification logic."""

    def __init__(self, port: SyntheticPort, monkeypatch: pytest.MonkeyPatch):
        self.port = port
        self.fa = FixtureAuthority()
        self.endpoint = Ed25519PrivateKey.from_private_bytes(self.fa.endpoint_seed)
        bridge = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
        _pin(monkeypatch, self.fa, NOW, bridge)
        self.trust = ("synthetic", 2, 1, 1, NOW, "kid_endpoint_01")
        self.devices: tuple[Device, ...] = ()
        self.local = tuple(
            OwnerSnapshot(1, c.account, c.team, c.bep, BASE, 1) for c in (_FIRST, _SECOND)
        )
        self.routes: tuple[LiveRoute, ...] = tuple(LiveRoute(c, 3, 4) for c in (_FIRST, _SECOND))
        self.prepared: tuple[bytes, ...] = ()
        self.activated: tuple[bytes, ...] = ()
        self.replay: tuple[bytes, ...] = ()
        self.fault = ""

    async def bootstrap(self) -> dict[str, Any]:
        self.port.events.append("bootstrap")
        bundle = self.fa.make_bootstrap()
        if self.fault == "no-cert":
            bundle["certs"] = [c for c in bundle["certs"] if c["purpose"] != "endpoint-receipt"]
        return bundle

    def current(self) -> tuple[LiveRoute, ...]:
        return self.routes

    def owners(self) -> tuple[OwnerSnapshot, ...]:
        return self.local

    async def prepare(self) -> tuple[bytes, ...]:
        self.port.events.append("prepare")
        (result,) = self.port.results
        self.prepared = tuple(
            _signed(
                self.endpoint,
                "prepared",
                *self.trust,
                "vip_" + str(i) * 32,
                _h(item.signed_login),
                NOW + 30,
            )
            for i, item in enumerate(result.children)
        )
        if self.fault == "lost-prepare":
            raise OSError(self.port.session)
        if self.fault == "wrong-prepare":
            return self.prepared[::-1]
        if self.fault == "expired":
            return (
                _signed(
                    self.endpoint,
                    "prepared",
                    *self.trust,
                    "vip_" + "0" * 32,
                    _h(result.children[0].signed_login),
                    NOW,
                ),
                self.prepared[1],
            )
        if self.fault == "bad-prepare":
            return (*self.prepared[:1], self.prepared[1] + b"!")
        if self.fault == "changed-route":
            self.routes = (replace(self.routes[0], route_epoch=5), self.routes[1])
        if self.fault == "stop-resume":
            eligibility.set_local_stop(self.port.root, True)
            eligibility.set_local_stop(self.port.root, False)
        return self.prepared

    async def activate(self, signatures: tuple[bytes, ...], verifier: bytes) -> tuple[bytes, ...]:
        self.port.events.append("activate")
        (result,) = self.port.results
        install = _signed_fields(result.signed_install, "install", "SSSBBBBN", 6)
        assert _h(verifier) == install[4]
        responses = []
        for i, (item, prepared, sig) in enumerate(
            zip(result.children, self.prepared, signatures, strict=True)
        ):
            pk = _signed_fields(item.signed_child, "child", "BSSSBN", install[6])[4]
            body = wire.s("radient-vault-inbox-v1/activate") + b"".join(
                wire.y(field) for field in (_h(prepared), _h(verifier), self.port.exchange)
            )
            _signed_fields(body + wire.y(sig), "activate", "BBB", pk)
            c = item.binding
            if self.fault == "principal" and i:
                c = replace(c, principal="c" * 64)
            if self.fault == "device-key" and i:
                pk = install[6]
            responses.append(
                _signed(
                    self.endpoint,
                    "activated",
                    *self.trust,
                    _h(item.signed_login),
                    "vip_" + str(i) * 32,
                    c.team,
                    c.principal,
                    3,
                    "vid_" + str(i) * 32,
                    _h(pk),
                    1,
                    5 if self.fault == "route" else 4,
                    0,
                    0,
                    c.account,
                    c.bep,
                )
            )
        self.activated = tuple(responses)
        if self.fault == "lost-activation":
            raise OSError(self.port.session)
        if self.fault == "partial":
            return self.activated[:1]
        if self.fault == "bad-activation":
            return (responses[0], responses[1][:-1] + bytes([responses[1][-1] ^ 1]))
        if self.fault == "switched":
            self.local = (self.local[0], replace(self.local[1], account_id="other"))
        if self.fault == "opt-out":
            eligibility.set_local_stop(self.port.root, True)
        if self.fault == "lost-session":
            self.routes = ()
        if self.fault == "rollback":
            trust.check_and_advance_hwm(self.port.root, floor_serial=2)
        return self.replay or self.activated

    def publish(self, devices: tuple[Device, ...]) -> bool:
        self.port.events.append("publish")
        self.devices = devices
        if self.fault == "lost-publish":
            raise OSError(self.port.session)
        if self.fault == "cancel-publish":
            self.port.signal.abort()
        if self.fault == "stop-publish":
            eligibility.set_local_stop(self.port.root, True)
            eligibility.set_local_stop(self.port.root, False)
        return self.fault != "unconfirmed"


@pytest.fixture
def store(config_dir: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(AuthStore, "_rearm_parked_tunnel_login", lambda *args, **kwargs: None)
    monkeypatch.setattr(AuthStore, "_org_hub_boundary", lambda *args, **kwargs: None)
    auth = AuthStore(db_path=config_dir / "auth.db", config_dir=config_dir)
    yield auth
    auth.close()


@pytest.mark.asyncio
async def test_activated_devices_are_host_only(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, store: AuthStore
) -> None:
    port = SyntheticPort(config_dir, "google")
    port.activation = activation = Activation(port, monkeypatch)
    credentials = await port.login(store)
    assert port.events[-4:] == ["bootstrap", "prepare", "activate", "publish"]
    assert tuple(d.owner for d in activation.devices) == activation.owners()
    for device in activation.devices:
        device.check_current()
        message = transfer_wire.signing_message("ask", secrets.token_bytes(32))
        Ed25519PublicKey.from_public_bytes(device.public_key).verify(device.sign(message), message)
    assert not any("transfer" in k or "inbox" in k for k in credentials)
    assert not list(SecretsMapping(config_dir))
    assert not (eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME).exists()
    assert not (eligibility.vault_dir(config_dir) / eligibility.ENROLLMENT_NAME).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault, last",
    [
        ("no-pin", "handoff"),
        ("no-root", "handoff"),
        ("other-api", "handoff"),
        ("no-cert", "bootstrap"),
        ("lost-prepare", "prepare"),
        ("wrong-prepare", "prepare"),
        ("bad-prepare", "prepare"),
        ("expired", "prepare"),
        ("changed-route", "prepare"),
        ("stop-resume", "prepare"),
        ("lost-activation", "activate"),
        ("bad-activation", "activate"),
        ("partial", "activate"),
        ("principal", "activate"),
        ("device-key", "activate"),
        ("route", "activate"),
        ("switched", "activate"),
        ("opt-out", "activate"),
        ("lost-session", "activate"),
        ("rollback", "activate"),
        ("lost-publish", "publish"),
        ("unconfirmed", "publish"),
        ("cancel-publish", "publish"),
        ("stop-publish", "publish"),
    ],
)
async def test_no_partial_or_retried_activation(
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    store: AuthStore,
    fault: str,
    last: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    port = SyntheticPort(config_dir, "google")
    port.activation = activation = Activation(port, monkeypatch)
    activation.fault = fault
    if fault == "no-pin":
        monkeypatch.setattr(transfer_wire, "BRIDGE_PIN", None)
    if fault == "no-root":
        monkeypatch.setattr(trust, "RELEASE_ROOT_PK", None)
    if fault == "other-api":
        pin = transfer_wire.BRIDGE_PIN
        assert pin is not None
        monkeypatch.setattr(
            transfer_wire, "BRIDGE_PIN", replace(pin, api_base="https://other.invalid")
        )
    caplog.set_level("DEBUG", logger=radient.__name__)
    assert (await port.login(store))["account_id"] == "native-account"
    order = [
        "register",
        "navigate",
        "token",
        "me",
        "paired",
        "handoff",
        "bootstrap",
        "prepare",
        "activate",
        "publish",
    ]
    assert port.events == order[: order.index(last) + 1]
    assert port.session not in caplog.text and port.code not in caplog.text
    assert bool(activation.devices) == (last == "publish")
    for device in activation.devices:
        with pytest.raises(transfer_wire.TransferError):
            device.check_current()


@pytest.mark.asyncio
async def test_prior_stop_and_disconnect_survive_grant_changes(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, store: AuthStore
) -> None:
    # A pre-upgrade device has a grant CAS and a stop but no lifecycle counter.
    root = eligibility.vault_dir(config_dir)
    eligibility._write_json(root / eligibility._GRANT_REVISION_NAME, {"revision": 7})
    eligibility._write_json(root / eligibility.LOCAL_STOP_NAME, {"stopped": True})
    stopped = SyntheticPort(config_dir, "google")
    await stopped.login()
    assert not stopped.install and not (config_dir / "secrets").exists()
    eligibility.set_local_stop(config_dir, False)
    port = SyntheticPort(config_dir, "google")
    port.activation = activation = Activation(port, monkeypatch)
    await port.login(store)
    device = activation.devices[0]
    revision = port.signin._revision()
    assert revision is not None and revision > 0
    eligibility.set_local_stop(config_dir, False)  # already resumed
    assert eligibility.clear_grant(config_dir)
    assert port.signin._revision() == revision
    device.check_current()
    assert eligibility.clear_device_access(config_dir) == 3
    assert port.signin._revision() == revision + 1
    with pytest.raises(transfer_wire.TransferError):
        device.check_current()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name", [eligibility._GRANT_REVISION_NAME, eligibility._DEVICE_REVISION_NAME]
)
async def test_unknown_revision_cannot_skip_a_requested_stop(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, store: AuthStore, name: str
) -> None:
    port = SyntheticPort(config_dir, "google")
    port.activation = activation = Activation(port, monkeypatch)
    await port.login(store)
    damaged = eligibility.vault_dir(config_dir) / name
    damaged.write_bytes(b'{"schema":1,"revision":')
    with pytest.raises(OSError):
        eligibility.set_local_stop(config_dir, True)
    assert eligibility.is_locally_stopped(config_dir)
    with pytest.raises(OSError):
        eligibility.set_local_stop(config_dir, False)
    assert eligibility.is_locally_stopped(config_dir)
    with pytest.raises(transfer_wire.TransferError):
        activation.devices[0].sign(transfer_wire.signing_message("proof", b"test"))


@pytest.mark.asyncio
async def test_stop_resume_on_final_live_read_withholds_signature(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, store: AuthStore
) -> None:
    port = SyntheticPort(config_dir, "google")
    port.activation = activation = Activation(port, monkeypatch)
    await port.login(store)
    reads = 0

    def current() -> tuple[LiveRoute, ...]:
        nonlocal reads
        reads += 1
        if reads == 2:  # host revalidation after the broker signed
            eligibility.set_local_stop(config_dir, True)
            eligibility.set_local_stop(config_dir, False)
        return activation.routes

    monkeypatch.setattr(activation, "current", current)
    with pytest.raises(transfer_wire.TransferError):
        activation.devices[0].sign(transfer_wire.signing_message("proof", b"test"))
    assert reads == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["write", "enroll", "sync", "clear", "during-login"])
async def test_ordinary_vault_updates_leave_transfer_devices_live(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, store: AuthStore, mutation: str
) -> None:
    port = SyntheticPort(config_dir, "google")
    port.activation = activation = Activation(port, monkeypatch)
    # Existing ordinary state predates the transfer attempt. No grant cache
    # counter, including a nonzero legacy one, is authority to revoke it.
    gate = _setup_gen2_device(config_dir, monkeypatch, activation.fa)
    grant = _grant(gate, 7, NOW + 3600)
    before = eligibility.grant_cache_revision(config_dir)
    assert before > 0
    if mutation == "during-login":
        monkeypatch.setattr(
            store, "_org_hub_boundary", lambda _: eligibility.write_grant(config_dir, grant)
        )
    await port.login(store)
    if mutation == "write":
        eligibility.write_grant(config_dir, grant)
    elif mutation == "enroll":
        enrollment = eligibility.read_enrollment(config_dir)
        assert enrollment is not None
        eligibility.write_enrollment(config_dir, enrollment)
    elif mutation == "sync":
        assert _commit(config_dir, gate, activation.fa, [grant], now=NOW) == [grant]
    elif mutation == "clear":
        assert eligibility.clear_grant(config_dir)
        eligibility.clear_enrollment(config_dir)
    assert eligibility.grant_cache_revision(config_dir) > before
    assert len(activation.devices) == 2
    for device in activation.devices:
        device.check_current()
        message = transfer_wire.signing_message("proof", b"current")
        Ed25519PublicKey.from_public_bytes(device.public_key).verify(device.sign(message), message)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "sign-out",
        "relogin",
        "switch",
        "hub",
        "route",
        "owner",
        "stop",
        "key",
        "disconnect",
        "dead",
        "moved",
        "wiped",
    ],
)
async def test_stale_device_cannot_sign(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, store: AuthStore, change: str
) -> None:
    port = SyntheticPort(config_dir, "microsoft")
    port.activation = activation = Activation(port, monkeypatch)
    credentials = await port.login(store)
    device = activation.devices[0]
    device.check_current()
    with pytest.raises(transfer_wire.TransferError):
        device.sign(transfer_wire.signing_message("activate", b"replay"))
    if change == "sign-out":
        store.delete_credential(device.owner.credential_id)
    elif change == "relogin":
        store.upsert_credential("radient", credentials)
    elif change == "disconnect":
        assert eligibility.clear_device_access(config_dir) == 3
    elif change in ("dead", "moved", "wiped"):
        db = config_dir / "auth.db"
        before = AuthStore.native_oauth_inventory(db)
        row = device.owner.credential_id
        if change == "dead":
            assert store._mark_grant_dead(row, rejected_refresh_token=None)
        elif change == "moved":
            assert store.mark_family_moved(row)
        else:
            assert store.wipe_delegated_material(row)
        # Other reconcilers still need to see the retired row.
        assert before and AuthStore.native_oauth_inventory(db) == before
    elif change in ("switch", "hub"):

        def mutate(data: dict[str, Any]) -> bool:
            if change == "switch":
                data["account_id"] = "other"
            else:
                data["api_endpoint"] = "https://other.invalid"
            return True

        assert store.update_credential_payload(device.owner.credential_id, mutate)
    elif change == "route":
        activation.routes = (replace(activation.routes[0], member_inc=4), activation.routes[1])
    elif change == "owner":
        activation.local = tuple(replace(o, enrollment_generation=2) for o in activation.local)
    elif change == "stop":
        eligibility.set_local_stop(config_dir, True)
        eligibility.set_local_stop(config_dir, False)
    else:
        assert keys.delete_seed(port.signin._install_slot, config_dir)
    with pytest.raises(transfer_wire.TransferError):
        device.check_current()
    with pytest.raises(transfer_wire.TransferError):
        device.sign(transfer_wire.signing_message("proof", b"test"))


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["unpersisted", "cancelled", "disabled", "expired", "raced"])
async def test_no_device_without_this_exact_credential_commit(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, store: AuthStore, reason: str
) -> None:
    port = SyntheticPort(config_dir, "google")
    port.activation = activation = Activation(port, monkeypatch)
    async with httpx.AsyncClient(transport=httpx.MockTransport(port._provider)) as client:
        flow = radient.RadientOAuthFlow(
            http_client=client, transfer_signin=port.signin, signal=port.signal
        )
        port._navigate(await flow.generate_auth_url("once", _REDIRECT))
        result = await flow.exchange_token(port.code, "once", _REDIRECT)
    assert port.events[-1] == "activate" and not activation.devices
    if reason == "unpersisted":
        radient.consume_verified_login(result)
    elif reason == "cancelled":
        port.signal.abort()
        with pytest.raises(LoginError):
            store.complete_radient_login(result)
    else:
        if reason == "disabled":
            row = store.upsert_credential("radient", dict(result))
            store.disable_credential(row.id, "operator")
        elif reason == "expired":
            # Authority may shorten the prepare deadline within the login window.
            monkeypatch.setattr(time, "time", lambda: NOW + 30)
        elif reason == "raced":
            # Same row and payload, different incarnation before host publication.
            monkeypatch.setattr(
                store,
                "_org_hub_boundary",
                lambda _: store.upsert_credential("radient", dict(result)),
            )
        store.complete_radient_login(result)
    with pytest.raises(LoginError, match="already consumed"):
        store.complete_radient_login(result)
    assert not activation.devices and port.events.count("activate") == 1


@pytest.mark.asyncio
async def test_activation_replay_from_previous_login(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, store: AuthStore
) -> None:
    previous = SyntheticPort(config_dir, "microsoft")
    previous.activation = first = Activation(previous, monkeypatch)
    await previous.login(store)
    assert len(first.devices) == 2
    port = SyntheticPort(config_dir, "microsoft")
    port.activation = second = Activation(port, monkeypatch)
    second.replay = first.activated
    await port.login(store)
    assert port.events[-1] == "activate" and not second.devices
    assert first.activated != second.activated and len(second.activated) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["google", "microsoft"])
async def test_protected_transfer_transcript(config_dir: Path, provider: str) -> None:
    port = SyntheticPort(config_dir, provider)
    credentials = await port.login()
    assert port.events == ["register", "navigate", "token", "me", "paired", "handoff"]
    assert set(port.query) == _PUBLIC_FIELDS | {"inbox_commitment"}
    assert port.query["inbox_commitment"] == _b64(_h(port.install))
    assert port.query["code_challenge_method"] == "S256"
    assert port.query["redirect_uri"] == _REDIRECT
    assert port.query["client_id"] == "lop"
    assert port.code_digest == _h(port.code.encode()) and port.commitment == _h(port.install)
    assert credentials["account_id"] == "native-account" and "inbox" not in credentials
    assert not any("transfer" in k or "commitment" in k for k in credentials)
    (result,) = port.results
    assert result.pairing.exchange_digest == port.exchange and port.redeemed is None
    assert result.signed_install == port.install
    fields = _signed_fields(result.signed_install, "install", "SSSBBBBN", 6)
    deployment, login, client, redirect, s256, nonce, install_pk, expiry = fields
    assert deployment == "synthetic" and re.fullmatch(r"vil_[a-f0-9]{32}", login)
    assert client == "lop" and redirect == _h(_REDIRECT.encode())
    assert _b64(s256) == port.query["code_challenge"] and len(nonce) == 32 and any(nonce)
    assert tuple(c.binding for c in result.children) == (_FIRST, _SECOND)
    public_keys = {install_pk}
    for item in result.children:
        binding = item.binding
        child = _signed_fields(item.signed_child, "child", "BSSSBN", install_pk)
        assert child[:4] == [_h(port.install), binding.team, binding.account, binding.bep]
        assert time.time() < child[5] == result.pairing.expires_at_ms // 1000 <= expiry
        public_keys.add(child[4])
        assert _signed_fields(item.signed_login, "login", "B", child[4]) == [_h(item.signed_child)]
    assert len(public_keys) == 3
    with pytest.raises(TypeError):
        pickle.dumps(result)
    assert not list(SecretsMapping(config_dir))
    assert not (eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME).exists()
    assert not (eligibility.vault_dir(config_dir) / eligibility.ENROLLMENT_NAME).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["ordinary", "stopped", "bad-ack", "unavailable"])
async def test_no_protected_start(
    config_dir: Path, mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG", logger=radient.__name__)
    if mode == "stopped":
        eligibility.set_local_stop(config_dir, True)
    port = SyntheticPort(config_dir, mode)
    assert (await port.login())["account_id"] == "native-account"
    assert set(port.query) == _PUBLIC_FIELDS
    assert not port.results and "paired" not in port.events
    assert port.session not in caplog.text and port.code not in caplog.text
    if mode in ("ordinary", "stopped"):
        assert not port.install and not (config_dir / "secrets").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "failed",
        "failed-me",
        "switched",
        "sso",
        "non-team",
        "lost",
        "stop",
        "stop-resume",
        "replace-key",
        "abort",
        "bare",
        "wrong-state",
        "wrong-install",
        "wrong-code",
        "wrong-s256",
        "no-receipt",
        "lookup-as-receipt",
        "expired",
        "extended",
        "empty",
        "duplicate",
        "unsorted",
        "principal",
        "route",
        "team",
        "other-child",
    ],
)
async def test_failed_or_unpaired_login_never_signs_children(config_dir: Path, mode: str) -> None:
    port = SyntheticPort(config_dir, mode)
    if mode in ("failed", "failed-me", "abort"):
        with pytest.raises(LoginError):
            await port.login()
    else:
        credentials = await port.login()
        assert credentials["account_id"] == ("switched" if mode == "switched" else "native-account")
    assert "inbox_commitment" in port.query and not port.results
    before_pairing = {"failed", "failed-me", "stop", "bare", "wrong-state"}
    assert ("paired" in port.events) == (mode not in before_pairing)
    if mode == "sso":
        assert port.witness is None and not port.exchange
    assert not (eligibility.vault_dir(config_dir) / eligibility.GRANT_NAME).exists()


@pytest.mark.asyncio
async def test_fresh_attempt_consumes_once_and_reuses_only_scoped_keys(config_dir: Path) -> None:
    port = SyntheticPort(config_dir, "google")
    async with httpx.AsyncClient(transport=httpx.MockTransport(port._provider)) as client:
        flow = radient.RadientOAuthFlow(http_client=client, transfer_signin=port.signin)
        for state in ("first", "second"):
            port.code = secrets.token_hex(24)
            port._navigate(await flow.generate_auth_url(state, _REDIRECT))
            await flow.exchange_token(port.code, state, _REDIRECT)
            with pytest.raises(LoginError, match="PKCE"):
                await flow.exchange_token(port.code, state, _REDIRECT)
    first, second = port.results
    old = _signed_fields(first.signed_install, "install", "SSSBBBBN", 6)
    new = _signed_fields(second.signed_install, "install", "SSSBBBBN", 6)
    assert all(old[i] != new[i] for i in (1, 4, 5))  # login ID, S256, nonce
    assert old[6] == new[6]
    for a, b in zip(first.children, second.children, strict=True):
        previous = _signed_fields(a.signed_child, "child", "BSSSBN", old[6])
        current = _signed_fields(b.signed_child, "child", "BSSSBN", new[6])
        assert previous[4] == current[4] and a.signed_login != b.signed_login


@pytest.mark.asyncio
@pytest.mark.parametrize("override", ["CLIENT_ID", "AUTHORIZE_URL", "TOKEN_URL", "redirect"])
async def test_no_override_or_port_fallback(
    config_dir: Path, override: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    port = SyntheticPort(config_dir, "google")
    redirect = _REDIRECT
    if override == "redirect":
        redirect = "http://localhost:54550/callback"
    else:
        monkeypatch.setattr(radient, override, "https://other.invalid/")
    flow = radient.RadientOAuthFlow(transfer_signin=port.signin)
    assert "inbox_commitment" not in await flow.generate_auth_url("state", redirect)
    assert not port.events and not (config_dir / "secrets").exists()


@pytest.mark.asyncio
async def test_six_hundred_second_radient_timeout_preserves_inbox_commitment(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slice S4a: raising RADIENT_OAUTH_TIMEOUT_SECONDS to 600s for inline MFA
    enrollment must carry through to the signed install commitment lifetime so
    transfer sign-in succeeds past the old 300s mark while still rejecting any
    pairing that extends past the 600s cap."""
    clock = [1_700_000_000.0]
    monkeypatch.setattr(radient.time, "time", lambda: clock[0])
    monkeypatch.setattr("local_operator.vault_agent.transfer_signin.time.time", lambda: clock[0])

    assert radient.RADIENT_OAUTH_TIMEOUT_SECONDS == 600.0
    port = SyntheticPort(config_dir, "google")
    async with httpx.AsyncClient(transport=httpx.MockTransport(port._provider)) as client:
        flow = radient.RadientOAuthFlow(http_client=client, transfer_signin=port.signin)
        assert flow.options.timeout_seconds == 600.0
        state = "mfa-600s-state"
        port._navigate(await flow.generate_auth_url(state, _REDIRECT))
        fields = _signed_fields(port.install, "install", "SSSBBBBN", 6)
        # Signed install commitment expiry is anchored to the 600s flow window.
        assert fields[7] == int(clock[0] + 600.0)
        # Advance 450s (past the former 300s timeout, inside the new 600s cap):
        # completion must still succeed cleanly and sign children.
        clock[0] += 450.0
        await flow.exchange_token(port.code, state, _REDIRECT)
    assert len(port.results) == 1
    assert port.results[0].signed_install == port.install
    assert len(port.results[0].children) == 2
