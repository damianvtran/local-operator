"""Unit tests for Transfer Inbox v1 HTTP runtime, custody persistence, and host wiring."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import secrets
import stat
import sys
import urllib.parse
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from local_operator.config import ConfigManager
from local_operator.providers.auth_store import AuthStore
from local_operator.providers.oauth import radient
from local_operator.providers.oauth.callback_server import LoginCallbacks
from local_operator.secrets import keys as secret_keys
from local_operator.secrets.broker import SecretBroker
from local_operator.secrets.store import SecretStore
from local_operator.team_bridge import host as bridge_host
from local_operator.team_bridge.settings import record_local_enabled
from local_operator.team_bridge.store import OwnerReceipt
from local_operator.team_bridge.store import Store as BridgeStore
from local_operator.team_bridge.types import OwnerSnapshot
from local_operator.vault_agent import (
    crypto,
    eligibility,
    keys,
    transfer_runtime,
    transfer_wire,
    trust,
    wire,
)
from local_operator.vault_agent.transfer_client import Device
from local_operator.vault_agent.transfer_receiver import TransferHost
from local_operator.vault_agent.transfer_signin import NATIVE_REDIRECT, ProtectedChild

from ._v21_harness import NOW, FixtureAuthority
from .test_transfer import BASE, _signed
from .test_transfer_signin import _signed_fields

_CONSOLE_BASE = "https://console.radienthq.com"
_TEAM_A = "11111111-1111-1111-1111-111111111111"
_TEAM_B = "22222222-2222-2222-2222-222222222222"
_CHILD_A = ProtectedChild(_TEAM_A, "a" * 64, "acct_native_1", "bep_alpha_1")
_CHILD_B = ProtectedChild(_TEAM_B, "b" * 64, "acct_native_1", "bep_beta_2")


def _h(raw: bytes) -> bytes:
    return hashlib.sha256(raw).digest()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _raw(text: str) -> bytes:
    return crypto.b64url_decode_strict(text)


def _pin_prod_with_fixture(
    monkeypatch: pytest.MonkeyPatch, fa: FixtureAuthority, now: int
) -> transfer_wire.BridgePin:
    """Keep production deployment/KID/api_base while pinning FixtureAuthority root & clock."""
    prod_pin = transfer_wire.BRIDGE_PIN
    assert prod_pin is not None
    pin = replace(prod_pin, not_before=now - 10, valid_until=now + 7200)
    monkeypatch.setattr(trust, "RELEASE_ROOT_PK", fa.root_pk)
    monkeypatch.setattr(transfer_wire, "BRIDGE_PIN", pin)
    monkeypatch.setattr(transfer_wire.time, "time", lambda: now)
    monkeypatch.setattr(transfer_runtime.time, "time", lambda: now)
    monkeypatch.setattr(trust.time, "time", lambda: now)
    monkeypatch.setattr(radient.time, "time", lambda: now)
    from local_operator.vault_agent import transfer_signin

    monkeypatch.setattr(transfer_signin.time, "time", lambda: now)
    return pin


class FakeWireServer:
    """In-process mock of agent-server + user-console verifying every wire byte."""

    def __init__(
        self,
        fa: FixtureAuthority,
        *,
        now: int = NOW,
        deployment: str = "radient-prod",
        children: tuple[ProtectedChild, ...] = (_CHILD_A, _CHILD_B),
        fault: str = "",
        member_inc: int = 1,
        route_epoch: int = 1,
    ) -> None:
        self.fa = fa
        self.now = now
        self.deployment = deployment
        self.children = children
        self.fault = fault
        self.member_inc = member_inc
        self.route_epoch = route_epoch
        self.endpoint_key = Ed25519PrivateKey.from_private_bytes(fa.endpoint_seed)
        self.trust_fields = (deployment, 2, 1, 1, now, "kid_endpoint_01")

        self.code = secrets.token_hex(24)
        self.access_token = "rad-native-jwt-" + secrets.token_hex(16)
        self.refresh_token = "rad-native-refresh-" + secrets.token_hex(16)
        self.exchange_digest = _h(secrets.token_bytes(32))

        self.events: list[str] = []
        self.query: dict[str, str] = {}
        self.register_auth_header: str | None = None
        self.signed_install: bytes = b""
        self.install_pk: bytes = b""
        self.commitment: bytes = b""
        self.s256: bytes = b""
        self.deliver_body: dict[str, Any] = {}
        self.prepare_body: dict[str, Any] = {}
        self.activate_body: dict[str, Any] = {}
        self.prepared_records: list[bytes] = []
        self.verifier_bytes: bytes = b""

    def on_auth_url(self, url: str, **_: Any) -> None:
        self.events.append("navigate")
        pairs = urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query)
        self.query = dict(pairs)
        assert len(self.query) == len(pairs)

    def on_manual_code(self) -> str:
        return f"{self.code}#{self.query['state']}"

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        method = request.method
        if method == "POST" and url == f"{BASE}/vaults/transfers/v1/device/register":
            return self._handle_register(request)
        if method == "POST" and url == f"{BASE}/auth/oauth/token":
            return self._handle_token(request)
        if method == "GET" and url == f"{BASE}/me":
            return self._handle_me(request)
        if method == "POST" and url == f"{BASE}/vaults/transfers/v1/device/paired":
            return self._handle_paired(request)
        if method == "GET" and url == f"{BASE}/messaging/status":
            return self._handle_status(request)
        if method == "GET" and url == f"{BASE}/vaults/agent/bootstrap":
            return self._handle_bootstrap(request)
        if method == "POST" and url == f"{BASE}/vaults/transfers/v1/device/deliver":
            return self._handle_deliver(request)
        if method == "POST" and url == f"{_CONSOLE_BASE}/api/vault/transfers/inbox-prepare":
            return self._handle_inbox_prepare(request)
        if method == "POST" and url == f"{_CONSOLE_BASE}/api/vault/transfers/inbox-activate":
            return self._handle_inbox_activate(request)
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    def _handle_register(self, request: httpx.Request) -> httpx.Response:
        self.events.append("register")
        self.register_auth_header = request.headers.get("Authorization")
        if self.fault == "register-404":
            return httpx.Response(404, json={"error": "not_found"})
        if self.fault == "register-503":
            return httpx.Response(503, json={"error": "dark"})
        if self.fault == "register-302":
            return httpx.Response(302, headers={"Location": "https://evil.invalid/register"})
        if self.fault == "register-network":
            raise httpx.ConnectError("refused")

        body = json.loads(request.content)
        assert set(body) == {"install_b64"}
        raw_install = _raw(body["install_b64"])
        fields = _signed_fields(raw_install, "install", "SSSBBBBN", 6)
        assert fields[0] == self.deployment
        assert fields[2] == "lop"
        assert fields[3] == _h(NATIVE_REDIRECT.encode("ascii"))
        self.signed_install = raw_install
        self.s256 = fields[4]
        self.install_pk = fields[6]
        self.commitment = _h(raw_install)

        returned_commit = (
            bytes(32) if self.fault == "register-wrong-commitment" else self.commitment
        )
        return httpx.Response(
            200,
            json={
                "commitment": _b64(returned_commit),
                "expires_at_ms": (self.now + 300) * 1000,
            },
        )

    def _handle_token(self, request: httpx.Request) -> httpx.Response:
        self.events.append("token")
        body = json.loads(request.content)
        verifier = body["code_verifier"]
        self.verifier_bytes = verifier.encode("ascii")
        assert _b64(_h(self.verifier_bytes)) == self.query["code_challenge"]
        assert body["code"] == self.code
        assert body["client_id"] == "lop"
        assert body["redirect_uri"] == NATIVE_REDIRECT
        return httpx.Response(
            200,
            json={
                "access_token": self.access_token,
                "refresh_token": self.refresh_token,
                "token_type": "Bearer",
                "expires_in": 3600,
            },
        )

    def _handle_me(self, request: httpx.Request) -> httpx.Response:
        self.events.append("me")
        assert request.headers["Authorization"] == f"Bearer {self.access_token}"
        account = self.children[0].account
        return httpx.Response(
            200,
            json={"result": {"identity": {"account_id": account}, "account": {"id": account}}},
        )

    def _handle_paired(self, request: httpx.Request) -> httpx.Response:
        self.events.append("paired")
        assert request.headers["Authorization"] == f"Bearer {self.access_token}"
        if self.fault == "paired-503":
            return httpx.Response(503, json={"error": "dark"})
        if self.fault == "paired-302":
            return httpx.Response(302, headers={"Location": "https://evil.invalid/paired"})

        body = json.loads(request.content)
        assert set(body) == {"commitment", "code_digest", "ts", "sig"}
        commitment = _raw(body["commitment"])
        code_digest = _raw(body["code_digest"])
        ts = body["ts"]
        sig = _raw(body["sig"])
        assert commitment == self.commitment
        assert code_digest == _h(self.code.encode("utf-8"))
        assert isinstance(ts, int) and ts > 0
        # Verify exact RFC 8032 Ed25519 signature over domain("paired") + y(c) + y(cd) + n(ts).
        sign_body = (
            transfer_wire.domain("paired") + wire.y(commitment) + wire.y(code_digest) + wire.n(ts)
        )
        msg = transfer_wire.signing_message("paired", sign_body)
        Ed25519PublicKey.from_public_bytes(self.install_pk).verify(sig, msg)

        children_wire = [
            {
                "team": c.team,
                "account": c.account,
                "bep": c.bep,
                "principal": c.principal,
            }
            for c in self.children
        ]
        if self.fault == "paired-unsorted":
            children_wire = list(reversed(children_wire))
        return httpx.Response(
            200,
            json={
                "exchange_digest": _b64(self.exchange_digest),
                "children": children_wire,
                "expires_at_ms": (self.now + 120) * 1000,
            },
        )

    def _handle_status(self, request: httpx.Request) -> httpx.Response:
        self.events.append("status")
        assert request.headers["Authorization"] == f"Bearer {self.access_token}"
        if self.fault == "status-missing-team":
            tenants = []
        else:
            tenants = [
                {
                    "tenant_id": c.team,
                    "tenant_name": f"Team {i}",
                    "eligible": self.fault != "status-ineligible",
                    "endpoint": {
                        "id": c.bep,
                        "label": "Agent",
                        "state": "paused" if self.fault == "status-paused" else "active",
                        "route_epoch": self.route_epoch,
                    },
                    "member_inc": self.member_inc,
                }
                for i, c in enumerate(self.children)
            ]
        return httpx.Response(200, json={"msg": "ok", "result": {"tenants": tenants}})

    def _handle_bootstrap(self, request: httpx.Request) -> httpx.Response:
        self.events.append("bootstrap")
        assert request.headers["Authorization"] == f"Bearer {self.access_token}"
        return httpx.Response(200, json=self.fa.make_bootstrap())

    def _handle_deliver(self, request: httpx.Request) -> httpx.Response:
        self.events.append("deliver")
        assert request.headers["Authorization"] == f"Bearer {self.access_token}"
        if self.fault == "deliver-503":
            return httpx.Response(503, json={"error": "dark"})
        if self.fault == "deliver-302":
            return httpx.Response(302, headers={"Location": "https://evil.invalid/deliver"})

        body = json.loads(request.content)
        self.deliver_body = body
        assert set(body) == {
            "commitment",
            "code_digest",
            "exchange_digest",
            "children",
            "until_ms",
            "live_sig",
            "ts",
            "sig",
        }
        commitment = _raw(body["commitment"])
        code_digest = _raw(body["code_digest"])
        exchange_digest = _raw(body["exchange_digest"])
        until_ms = body["until_ms"]
        live_sig = _raw(body["live_sig"])
        ts = body["ts"]
        sig = _raw(body["sig"])
        assert commitment == self.commitment
        assert code_digest == _h(self.code.encode("utf-8"))
        assert exchange_digest == self.exchange_digest
        assert until_ms == (self.now + 120) * 1000

        # Independently verify BOTH children_hash + deliver sig AND signed_set + live_sig.
        ch_buf = bytearray()
        login_digests: list[bytes] = []
        assert len(body["children"]) == len(self.children)
        for item, expected in zip(body["children"], self.children, strict=True):
            assert set(item) == {
                "team",
                "account",
                "bep",
                "principal",
                "pk",
                "expires_at",
                "child_sig",
                "sig",
            }
            assert (item["team"], item["account"], item["bep"], item["principal"]) == (
                expected.team,
                expected.account,
                expected.bep,
                expected.principal,
            )
            pk = _raw(item["pk"])
            exp = item["expires_at"]
            child_sig = _raw(item["child_sig"])
            login_sig = _raw(item["sig"])
            assert exp <= until_ms // 1000

            child_body = (
                wire.s("radient-vault-inbox-v1/child")
                + wire.y(commitment)
                + wire.s(item["team"])
                + wire.s(item["account"])
                + wire.s(item["bep"])
                + wire.y(pk)
                + wire.n(exp)
            )
            Ed25519PublicKey.from_public_bytes(self.install_pk).verify(
                child_sig, transfer_wire.signing_message("child", child_body)
            )
            child_digest = _h(child_body + wire.y(child_sig))
            login_body = wire.s("radient-vault-inbox-v1/login") + wire.y(child_digest)
            Ed25519PublicKey.from_public_bytes(pk).verify(
                login_sig, transfer_wire.signing_message("login", login_body)
            )
            login_digests.append(_h(login_body + wire.y(login_sig)))

            ch_buf += (
                wire.s(item["team"])
                + wire.s(item["account"])
                + wire.s(item["bep"])
                + wire.s(item["principal"])
                + wire.y(pk)
                + wire.n(exp)
                + wire.y(child_sig)
                + wire.y(login_sig)
            )

        children_hash = _h(bytes(ch_buf))
        deliver_body = (
            transfer_wire.domain("deliver")
            + wire.y(commitment)
            + wire.y(code_digest)
            + wire.y(exchange_digest)
            + wire.y(children_hash)
            + wire.n(ts)
        )
        Ed25519PublicKey.from_public_bytes(self.install_pk).verify(
            sig, transfer_wire.signing_message("deliver", deliver_body)
        )

        signed_set = _h(b"".join(wire.y(d) for d in login_digests))
        live_body = (
            wire.s("radient-vault-inbox-v1/live")
            + wire.s(self.deployment)
            + wire.s("consume")
            + wire.y(commitment)
            + wire.y(code_digest)
            + wire.y(exchange_digest)
            + wire.y(signed_set)
            + wire.n(until_ms)
        )
        live_msg = wire.s("radient-vault-inbox-v1/sign/live") + wire.y(_h(live_body))
        Ed25519PublicKey.from_public_bytes(self.install_pk).verify(live_sig, live_msg)

        return httpx.Response(200, json={"ok": True, "expires_at_ms": until_ms})

    def _handle_inbox_prepare(self, request: httpx.Request) -> httpx.Response:
        self.events.append("inbox-prepare")
        assert request.headers["Authorization"] == f"Bearer {self.access_token}"
        if self.fault == "prepare-503":
            return httpx.Response(503, json={"error": "dark"})

        body = json.loads(request.content)
        self.prepare_body = body
        assert set(body) == {"commitment", "frames"}
        assert _raw(body["commitment"]) == self.commitment
        frames = body["frames"]
        assert len(frames) == len(self.children)
        expected_frame_keys = [
            "deployment",
            "login_id",
            "client_id",
            "redirect_digest",
            "s256",
            "nonce",
            "install_pk",
            "install_expires_at",
            "install_sig",
            "team",
            "account",
            "bep",
            "pk",
            "expires_at",
            "child_sig",
            "sig",
        ]
        self.prepared_records = []
        for i, (frame, child) in enumerate(zip(frames, self.children, strict=True)):
            assert list(frame.keys()) == expected_frame_keys
            assert frame["deployment"] == self.deployment
            assert frame["client_id"] == "lop"
            assert _raw(frame["redirect_digest"]) == _h(NATIVE_REDIRECT.encode("ascii"))
            assert _raw(frame["s256"]) == self.s256
            assert _raw(frame["install_pk"]) == self.install_pk
            assert (frame["team"], frame["account"], frame["bep"]) == (
                child.team,
                child.account,
                child.bep,
            )
            child_body = (
                wire.s("radient-vault-inbox-v1/child")
                + wire.y(self.commitment)
                + wire.s(child.team)
                + wire.s(child.account)
                + wire.s(child.bep)
                + wire.y(_raw(frame["pk"]))
                + wire.n(frame["expires_at"])
            )
            child_digest = _h(child_body + wire.y(_raw(frame["child_sig"])))
            login_body = wire.s("radient-vault-inbox-v1/login") + wire.y(child_digest)
            login_digest = _h(login_body + wire.y(_raw(frame["sig"])))
            rec = _signed(
                self.endpoint_key,
                "prepared",
                *self.trust_fields,
                "vip_" + f"{i:032x}",
                login_digest,
                self.now + 60,
            )
            if self.fault == "prepare-tampered-sig" and i == 0:
                rec = rec[:-1] + bytes([rec[-1] ^ 0xFF])
            self.prepared_records.append(rec)
        return httpx.Response(200, json={"prepared": [_b64(r) for r in self.prepared_records]})

    def _handle_inbox_activate(self, request: httpx.Request) -> httpx.Response:
        self.events.append("inbox-activate")
        assert request.headers["Authorization"] == f"Bearer {self.access_token}"
        if self.fault == "activate-503":
            return httpx.Response(503, json={"error": "dark"})

        body = json.loads(request.content)
        self.activate_body = body
        assert set(body) == {"frames"}
        frames = body["frames"]
        assert len(frames) == len(self.children)
        activated_records: list[bytes] = []
        for i, (frame, prepared_raw, prep_req, child) in enumerate(
            zip(
                frames,
                self.prepared_records,
                self.prepare_body["frames"],
                self.children,
                strict=True,
            )
        ):
            assert set(frame) == {"prepared", "verifier", "exchange_digest", "sig"}
            assert _raw(frame["prepared"]) == prepared_raw
            verifier = _raw(frame["verifier"])
            assert verifier == self.verifier_bytes
            assert _h(verifier) == self.s256
            assert _raw(frame["exchange_digest"]) == self.exchange_digest
            sig = _raw(frame["sig"])
            pk = _raw(prep_req["pk"])

            activate_body = (
                transfer_wire.domain("activate")
                + wire.y(_h(prepared_raw))
                + wire.y(_h(verifier))
                + wire.y(self.exchange_digest)
            )
            Ed25519PublicKey.from_public_bytes(pk).verify(
                sig, transfer_wire.signing_message("activate", activate_body)
            )
            child_body = (
                wire.s("radient-vault-inbox-v1/child")
                + wire.y(self.commitment)
                + wire.s(child.team)
                + wire.s(child.account)
                + wire.s(child.bep)
                + wire.y(pk)
                + wire.n(prep_req["expires_at"])
            )
            login_body = wire.s("radient-vault-inbox-v1/login") + wire.y(
                _h(child_body + wire.y(_raw(prep_req["child_sig"])))
            )
            login_digest = _h(login_body + wire.y(_raw(prep_req["sig"])))
            rec = _signed(
                self.endpoint_key,
                "activated",
                *self.trust_fields,
                login_digest,
                "vip_" + f"{i:032x}",
                child.team,
                child.principal,
                self.member_inc,
                "vid_" + f"{i:032x}",
                _h(pk),
                1,
                self.route_epoch,
                0,
                0,
                child.account,
                child.bep,
            )
            if self.fault == "activate-tampered-sig" and i == 1:
                rec = rec[:-1] + bytes([rec[-1] ^ 0xFF])
            activated_records.append(rec)
        return httpx.Response(200, json={"activated": [_b64(r) for r in activated_records]})


@pytest.fixture
def auth_store(config_dir: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(AuthStore, "_rearm_parked_tunnel_login", lambda *a, **kw: None)
    monkeypatch.setattr(AuthStore, "_org_hub_boundary", lambda *a, **kw: None)
    store = AuthStore(db_path=config_dir / "auth.db", config_dir=config_dir)
    yield store
    transfer_runtime.clear_transfer_devices(config_dir)
    store.close()


def test_production_bridge_pin_matches_frozen_contract() -> None:
    pin = transfer_wire.BRIDGE_PIN
    assert pin is not None
    assert pin.deployment == "radient-prod"
    assert pin.api_base == "https://api.radienthq.com/v1"
    assert pin.kid == "bridge-delivery-verifier-2026-12-v1"
    assert pin.pk == crypto.b64url_decode_strict("UOOKkl0fuKlxk5iwIQCO9_ZxOSs3Mf4ywobelLhRiRQ")
    assert len(pin.pk) == 32
    crypto.validate_ed25519_public_key(pin.pk)
    assert pin.pk != trust.RELEASE_ROOT_PK
    assert pin.not_before == 1797696000
    assert pin.valid_until == 1804291200


@pytest.mark.asyncio
async def test_full_http_wire_contract_login_publish_and_cold_reload(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)
    server = FakeWireServer(fa, member_inc=2, route_epoch=3)
    published_events: list[tuple[Device, ...]] = []
    unsub = transfer_runtime.register_transfer_device_listener(config_dir, published_events.append)
    caplog.set_level("DEBUG")
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(server.handler)) as client:
            result = await radient.login_radient(
                LoginCallbacks(
                    on_auth_url=server.on_auth_url,
                    on_manual_code_input=server.on_manual_code,
                ),
                http_client=client,
                manual_input_only=True,
                config_dir=config_dir,
            )

        assert server.events == [
            "register",
            "navigate",
            "token",
            "me",
            "paired",
            "status",
            "bootstrap",
            "deliver",
            "inbox-prepare",
            "inbox-activate",
        ]
        assert server.register_auth_header is None  # Path 2: no pre-existing token
        assert server.query["inbox_commitment"] == _b64(server.commitment)

        # Invariant: NEVER published before complete_radient_login invokes transfer_commit.
        state_file = transfer_runtime.transfer_devices_path(config_dir)
        assert not state_file.exists()
        assert not published_events

        written = auth_store.complete_radient_login(result)
        assert written.data["account_id"] == _CHILD_A.account
        assert state_file.exists()
        assert len(published_events) == 1
        assert len(published_events[0]) == 2

        # Strict 0600 file permissions and zero secrets/tokens/verifiers on disk or in logs.
        file_mode = stat.S_IMODE(state_file.lstat().st_mode)
        dir_mode = stat.S_IMODE(state_file.parent.lstat().st_mode)
        assert file_mode == 0o600
        assert dir_mode == 0o700
        raw_disk = state_file.read_text(encoding="utf-8")
        assert server.access_token not in raw_disk
        assert server.refresh_token not in raw_disk
        assert server.verifier_bytes.decode("ascii") not in raw_disk
        assert server.access_token not in caplog.text
        assert server.verifier_bytes.decode("ascii") not in caplog.text

        # Live devices work in-process AND after cold reload (evicting in-memory cache).
        owner_a = OwnerSnapshot(written.id, _CHILD_A.account, _CHILD_A.team, _CHILD_A.bep, BASE, 1)
        owner_b = OwnerSnapshot(written.id, _CHILD_B.account, _CHILD_B.team, _CHILD_B.bep, BASE, 1)
        live_a = transfer_runtime.load_transfer_device(config_dir, owner_a)
        assert live_a is not None
        live_a.check_current()

        with transfer_runtime._REGISTRY_LOCK:
            transfer_runtime._LIVE_DEVICES.clear()

        for owner in (owner_a, owner_b):
            reloaded = transfer_runtime.load_transfer_device(config_dir, owner)
            assert reloaded is not None
            reloaded.check_current()
            for kind in ("ask", "proof"):
                msg = transfer_wire.signing_message(kind, secrets.token_bytes(32))
                sig = reloaded.sign(msg)
                Ed25519PublicKey.from_public_bytes(reloaded.public_key).verify(sig, msg)
            for forbidden in ("activate", "install", "login", "child", "deliver", "paired"):
                with pytest.raises(transfer_wire.TransferError):
                    reloaded.sign(transfer_wire.signing_message(forbidden, secrets.token_bytes(32)))
    finally:
        unsub()


@pytest.mark.asyncio
async def test_register_attaches_existing_bearer_for_path1_fast_path(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)
    # Seed an active unexpired native Radient OAuth token for Path 1.
    auth_store.upsert_credential(
        "radient",
        {
            "type": "oauth",
            "account_id": _CHILD_A.account,
            "api_endpoint": BASE,
            "access": "existing-radient-jwt",
            "refresh": "existing-refresh",
            "expires": (NOW + 3600) * 1000,
        },
    )
    server = FakeWireServer(fa)
    async with httpx.AsyncClient(transport=httpx.MockTransport(server.handler)) as client:
        result = await radient.login_radient(
            LoginCallbacks(
                on_auth_url=server.on_auth_url,
                on_manual_code_input=server.on_manual_code,
            ),
            http_client=client,
            manual_input_only=True,
            config_dir=config_dir,
        )
    assert server.register_auth_header == "Bearer existing-radient-jwt"
    written = auth_store.complete_radient_login(result)
    owner_a = OwnerSnapshot(written.id, _CHILD_A.account, _CHILD_A.team, _CHILD_A.bep, BASE, 1)
    assert transfer_runtime.load_transfer_device(config_dir, owner_a) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault, expected_commitment",
    [
        ("register-404", False),
        ("register-503", False),
        ("register-302", False),
        ("register-network", False),
        ("register-wrong-commitment", False),
        ("paired-503", True),
        ("paired-302", True),
        ("paired-unsorted", True),
        ("status-missing-team", True),
        ("status-ineligible", True),
        ("status-paused", True),
        ("deliver-503", True),
        ("deliver-302", True),
        ("prepare-503", True),
        ("prepare-tampered-sig", True),
        ("activate-503", True),
        ("activate-tampered-sig", True),
    ],
)
async def test_dark_or_tampered_backchannel_falls_back_gracefully_without_publishing(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    expected_commitment: bool,
) -> None:
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)
    server = FakeWireServer(fa, fault=fault)
    async with httpx.AsyncClient(transport=httpx.MockTransport(server.handler)) as client:
        result = await radient.login_radient(
            LoginCallbacks(
                on_auth_url=server.on_auth_url,
                on_manual_code_input=server.on_manual_code,
            ),
            http_client=client,
            manual_input_only=True,
            config_dir=config_dir,
        )
    # Ordinary Radient OAuth login MUST still succeed cleanly.
    written = auth_store.complete_radient_login(result)
    assert written.data["account_id"] == _CHILD_A.account
    assert ("inbox_commitment" in server.query) is expected_commitment
    assert not transfer_runtime.transfer_devices_path(config_dir).exists()
    owner_a = OwnerSnapshot(written.id, _CHILD_A.account, _CHILD_A.team, _CHILD_A.bep, BASE, 1)
    assert transfer_runtime.load_transfer_device(config_dir, owner_a) is None
    if fault.startswith("status-"):
        assert "deliver" not in server.events
        assert "inbox-prepare" not in server.events
        assert "inbox-activate" not in server.events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "logout",
        "relogin-incarnation",
        "account-switch",
        "hub-change",
        "grant-dead",
        "local-stop",
        "disconnect",
        "missing-team-seed",
        "tampered-file",
        "tampered-activated-bytes",
    ],
)
async def test_load_transfer_device_fails_closed_and_wipes_stale_state(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)
    server = FakeWireServer(fa)
    async with httpx.AsyncClient(transport=httpx.MockTransport(server.handler)) as client:
        result = await radient.login_radient(
            LoginCallbacks(
                on_auth_url=server.on_auth_url,
                on_manual_code_input=server.on_manual_code,
            ),
            http_client=client,
            manual_input_only=True,
            config_dir=config_dir,
        )
    written = auth_store.complete_radient_login(result)
    owner = OwnerSnapshot(written.id, _CHILD_A.account, _CHILD_A.team, _CHILD_A.bep, BASE, 1)
    state_file = transfer_runtime.transfer_devices_path(config_dir)
    assert state_file.exists()

    # Load from disk cleanly before applying invalidation.
    with transfer_runtime._REGISTRY_LOCK:
        transfer_runtime._LIVE_DEVICES.clear()
    device = transfer_runtime.load_transfer_device(config_dir, owner)
    assert device is not None
    device.check_current()

    if change == "logout":
        auth_store.delete_credential(written.id)
    elif change == "relogin-incarnation":
        auth_store.upsert_credential("radient", dict(written.data))
    elif change == "account-switch":
        auth_store.update_credential_payload(
            written.id, lambda d: (d.__setitem__("account_id", "acct_other"), True)[1]
        )
    elif change == "hub-change":
        auth_store.update_credential_payload(
            written.id, lambda d: (d.__setitem__("api_endpoint", "https://other.invalid"), True)[1]
        )
    elif change == "grant-dead":
        auth_store._mark_grant_dead(written.id, rejected_refresh_token=None)
    elif change == "local-stop":
        eligibility.set_local_stop(config_dir, True)
        eligibility.set_local_stop(config_dir, False)
    elif change == "disconnect":
        eligibility.clear_device_access(config_dir)
    elif change == "missing-team-seed":
        slot = transfer_runtime.team_slot_for(server.install_pk, _CHILD_A)
        assert keys.delete_seed(slot, config_dir)
    elif change == "tampered-file":
        state_file.write_text("{corrupt", encoding="utf-8")
    elif change == "tampered-activated-bytes":
        payload = json.loads(state_file.read_text(encoding="utf-8"))
        raw_act = _raw(payload["devices"][0]["activated"])
        payload["devices"][0]["activated"] = _b64(raw_act[:-1] + b"\x00\x01")
        state_file.write_text(json.dumps(payload), encoding="utf-8")

    # Both the already-loaded Device and a fresh load_transfer_device must fail closed.
    if change not in ("tampered-file", "tampered-activated-bytes"):
        with pytest.raises(transfer_wire.TransferError):
            device.check_current()
        with pytest.raises(transfer_wire.TransferError):
            device.sign(transfer_wire.signing_message("ask", secrets.token_bytes(32)))

    assert transfer_runtime.load_transfer_device(config_dir, owner) is None
    assert not state_file.exists()


@pytest.mark.asyncio
async def test_bridge_runtime_for_session_attaches_and_drops_transfer_device(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)
    server = FakeWireServer(fa, children=(_CHILD_A,))

    # First enroll Team Bridge locally on credential row 1 (same account/team/bep).
    seed_row = auth_store.upsert_credential(
        "radient",
        {
            "type": "oauth",
            "account_id": _CHILD_A.account,
            "api_endpoint": BASE,
            "access": "pre-login-jwt",
            "refresh": "pre-login-refresh",
            "expires": (NOW + 3600) * 1000,
        },
    )
    bridge_store = BridgeStore(config_dir)
    owner = OwnerSnapshot(
        credential_id=seed_row.id,
        account_id=_CHILD_A.account,
        tenant_id=_CHILD_A.team,
        endpoint_id=_CHILD_A.bep,
        canonical_base_url=BASE,
        enrollment_generation=1,
    )
    bridge_store.commit_enrollment(
        owner,
        OwnerReceipt(consent_version="bridge-consent-v3", consent_ref="ref-1"),
        cos_session_id="sess_1",
    )
    record_local_enabled(config_dir, True)
    cfg = ConfigManager(config_dir)

    # Before transfer sign-in, bridge runtime has no transfer_device.
    rt_before = bridge_host.bridge_runtime_for_session(config_manager=cfg, session_id="sess_1")
    assert rt_before is not None
    assert rt_before.transfer_device is None

    # Complete protected Radient login -> publishes row-bound transfer device.
    async with httpx.AsyncClient(transport=httpx.MockTransport(server.handler)) as client:
        result = await radient.login_radient(
            LoginCallbacks(
                on_auth_url=server.on_auth_url,
                on_manual_code_input=server.on_manual_code,
            ),
            http_client=client,
            manual_input_only=True,
            config_dir=config_dir,
        )
    written = auth_store.complete_radient_login(result)
    assert written.id == seed_row.id

    with transfer_runtime._REGISTRY_LOCK:
        transfer_runtime._LIVE_DEVICES.clear()

    rt_after = bridge_host.bridge_runtime_for_session(config_manager=cfg, session_id="sess_1")
    assert rt_after is not None
    assert isinstance(rt_after.transfer_device, Device)
    assert rt_after.transfer_device.owner == owner
    rt_after.transfer_device.check_current()

    # Logout invalidates transfer_device on subsequent runtime builds and wipes file.
    auth_store.delete_credential(written.id)
    rt_logged_out = bridge_host.bridge_runtime_for_session(config_manager=cfg, session_id="sess_1")
    assert rt_logged_out is not None
    assert rt_logged_out.transfer_device is None
    assert not transfer_runtime.transfer_devices_path(config_dir).exists()


@pytest.mark.allow_secret_broker
@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Unix broker")
@pytest.mark.asyncio
async def test_connector_wires_transfer_host_when_verified_device_exists(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from local_operator.team_bridge.connector import __main__ as connector_main
    from local_operator.team_bridge.connector import identity_publisher
    from local_operator.team_bridge.connector import loop as loop_mod

    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)
    server = FakeWireServer(fa, children=(_CHILD_A,))

    # Start a real isolated SecretBroker under config_dir.
    master = secrets.token_bytes(32)
    sec_store = SecretStore(master, config_dir)
    sec_store.initialize()
    secret_keys.write_private_file(secret_keys.key_path(config_dir), master)
    broker = SecretBroker(
        config_dir,
        key_provider=lambda: secret_keys.load_master_key(config_dir),
        idle_shutdown_s=0,
    )
    broker.start()
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(server.handler)) as client:
            result = await radient.login_radient(
                LoginCallbacks(
                    on_auth_url=server.on_auth_url,
                    on_manual_code_input=server.on_manual_code,
                ),
                http_client=client,
                manual_input_only=True,
                config_dir=config_dir,
            )
        written = auth_store.complete_radient_login(result)

        bridge_store = BridgeStore(config_dir)
        owner = OwnerSnapshot(
            credential_id=written.id,
            account_id=_CHILD_A.account,
            tenant_id=_CHILD_A.team,
            endpoint_id=_CHILD_A.bep,
            canonical_base_url=BASE,
            enrollment_generation=1,
        )
        bridge_store.commit_enrollment(
            owner,
            OwnerReceipt(consent_version="bridge-consent-v3", consent_ref="ref-2"),
            cos_session_id="sess_cos_1",
        )

        # 1. Verify ManagedTransferHost builds, reuses, and closes cleanly.
        managed = transfer_runtime.ManagedTransferHost(config_dir, owner)
        try:
            host_one = managed.current()
            assert isinstance(host_one, TransferHost)
            assert host_one.device.owner == owner
            assert host_one.registration._session_id == "sess_cos_1"
            assert managed.current() is host_one
        finally:
            managed.close()

        # 2. Verify connector/__main__._main_async passes TransferHost to loop.run_forever.
        captured_hosts: list[TransferHost | None] = []

        async def fake_run_forever(cur_owner: Any, **kw: Any) -> Any:
            captured_hosts.append(kw.get("transfer_host"))
            return None

        async def fake_identity_run(*args: Any, **kwargs: Any) -> None:
            await asyncio.Event().wait()

        monkeypatch.setattr(loop_mod, "run_forever", fake_run_forever)
        monkeypatch.setattr(identity_publisher, "run", fake_identity_run)
        monkeypatch.setattr(connector_main, "_configure_logging", lambda root: None)
        monkeypatch.setattr(connector_main, "_activate_operator_locale", lambda root: None)

        args = Namespace(
            config_dir=str(config_dir),
            base_url=BASE,
            credential_id=None,
            account_id=None,
            tenant_id=None,
            endpoint_id=None,
        )
        rc = await connector_main._main_async(args, stop=asyncio.Event())
        assert rc == 0
        assert len(captured_hosts) == 1
        assert isinstance(captured_hosts[0], TransferHost)
        assert captured_hosts[0].device.owner == owner
        assert captured_hosts[0].registration._session_id == "sess_cos_1"
        # Managed registration must have been closed when _main_async exited.
        assert captured_hosts[0].registration._stopping.is_set()
    finally:
        broker.stop(timeout=5)
