"""Unit tests for Transfer Inbox v1 HTTP runtime, custody persistence, and host wiring."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import secrets
import stat
import sys
import threading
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
from local_operator.vault_agent.client import user_agent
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
    monkeypatch.setattr(trust, "RELEASE_ROOT_PKS", (fa.root_pk,))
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
        include_status_epochs: bool = False,
    ) -> None:
        self.fa = fa
        self.now = now
        self.deployment = deployment
        self.children = children
        self.fault = fault
        self.member_inc = member_inc
        self.route_epoch = route_epoch
        self.include_status_epochs = include_status_epochs
        self.endpoint_key = Ed25519PrivateKey.from_private_bytes(fa.endpoint_seed)
        self.trust_fields = (deployment, 2, 1, 1, now, "kid_endpoint_01")

        self.code = secrets.token_hex(24)
        self.access_token = "rad-native-jwt-" + secrets.token_hex(16)
        self.refresh_token = "rad-native-refresh-" + secrets.token_hex(16)
        self.exchange_digest = _h(secrets.token_bytes(32))

        self.events: list[str] = []
        self.query: dict[str, str] = {}
        self.register_auth_header: str | None = None
        self.register_auth_headers: list[str | None] = []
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
        if url.startswith(f"{BASE}/vaults/"):
            assert request.headers["User-Agent"] == user_agent()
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
        auth_header = request.headers.get("Authorization")
        self.register_auth_header = auth_header
        self.register_auth_headers.append(auth_header)
        if self.fault == "register-401-if-auth" and auth_header is not None:
            return httpx.Response(401, json={"error": "invalid_session"})
        if self.fault == "register-403-if-auth" and auth_header is not None:
            return httpx.Response(403, json={"error": "ineligible_provider"})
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
            tenants = []
            for i, c in enumerate(self.children):
                endpoint: dict[str, Any] = {
                    "id": c.bep,
                    "label": "Agent",
                    "state": "paused" if self.fault == "status-paused" else "active",
                }
                tenant_row: dict[str, Any] = {
                    "tenant_id": c.team,
                    "tenant_name": f"Team {i}",
                    "eligible": self.fault != "status-ineligible",
                    "endpoint": endpoint,
                }
                if self.include_status_epochs:
                    endpoint["route_epoch"] = self.route_epoch
                    tenant_row["member_inc"] = self.member_inc
                tenants.append(tenant_row)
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
    assert pin.pk not in trust.RELEASE_ROOT_PKS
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
    # Match real agent-server BridgeStatusResponse (no synthetic member_inc/route_epoch).
    server = FakeWireServer(fa)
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
        assert live_a.witness is not None
        for kind in ("device-enroll", "device-tls", "classification-delivered", "screen"):
            with pytest.raises(transfer_wire.TransferError):
                live_a.sign(transfer_wire.signing_message(kind, secrets.token_bytes(32)))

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
            assert reloaded.witness is not None
            for forbidden in (
                "activate",
                "install",
                "login",
                "child",
                "deliver",
                "paired",
                "device-enroll",
                "device-tls",
                "classification-delivered",
                "screen",
            ):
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

        # 2. Verify connector/__main__._main_async does NOT eagerly construct a
        # static TransferHost — it passes transfer_host=None so loop.run_forever's
        # ManagedTransferHost dynamically owns refresh & teardown.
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
        assert captured_hosts == [None]
    finally:
        broker.stop(timeout=5)


@pytest.mark.allow_secret_broker
@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Unix broker")
@pytest.mark.asyncio
async def test_connector_loop_rotates_transfer_host_on_designation_relogin_and_logout(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA-5 regression: ManagedTransferHost runs off-loop and rotates without restart."""
    from local_operator.team_bridge.connector import loop as loop_mod

    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)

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
        # Login #1 -> commit enrollment on sess_1.
        server1 = FakeWireServer(fa, children=(_CHILD_A,))
        async with httpx.AsyncClient(transport=httpx.MockTransport(server1.handler)) as client:
            res1 = await radient.login_radient(
                LoginCallbacks(
                    on_auth_url=server1.on_auth_url,
                    on_manual_code_input=server1.on_manual_code,
                ),
                http_client=client,
                manual_input_only=True,
                config_dir=config_dir,
            )
        written1 = auth_store.complete_radient_login(res1)

        bridge_store = BridgeStore(config_dir)
        owner = OwnerSnapshot(
            credential_id=written1.id,
            account_id=_CHILD_A.account,
            tenant_id=_CHILD_A.team,
            endpoint_id=_CHILD_A.bep,
            canonical_base_url=BASE,
            enrollment_generation=1,
        )
        bridge_store.commit_enrollment(
            owner,
            OwnerReceipt(consent_version="bridge-consent-v3", consent_ref="ref-qa5"),
            cos_session_id="sess_1",
        )

        # Track that ManagedTransferHost.current executes off the asyncio loop thread.
        loop_thread = threading.current_thread()
        current_threads: list[threading.Thread] = []
        orig_current = transfer_runtime.ManagedTransferHost.current

        def tracked_current(self_host: transfer_runtime.ManagedTransferHost) -> TransferHost | None:
            current_threads.append(threading.current_thread())
            return orig_current(self_host)

        monkeypatch.setattr(transfer_runtime.ManagedTransferHost, "current", tracked_current)
        monkeypatch.setattr(loop_mod, "MIN_ITERATION_S", 0.0)
        monkeypatch.setattr(loop_mod, "REISSUE_DELAY_S", 0.0)

        stop = asyncio.Event()
        seen_hosts: list[TransferHost | None] = []
        server2 = FakeWireServer(fa, children=(_CHILD_A,))
        iteration_count = 0

        async def fake_access_provider() -> Any:
            return object()

        async def fake_run_iteration(cur_owner: Any, **kw: Any) -> dict[str, Any]:
            nonlocal iteration_count
            iteration_count += 1
            host = kw.get("transfer_host")
            seen_hosts.append(host)
            if iteration_count == 1:
                assert isinstance(host, TransferHost)
                assert host.registration._session_id == "sess_1"
                host.device.check_current()
                # Change designated session while connector keeps running.
                bridge_store.update_designated_session(owner, "sess_2")
            elif iteration_count == 2:
                assert isinstance(host, TransferHost)
                assert host.registration._session_id == "sess_2"
                host.device.check_current()
                # Same-account re-login (same credential_id, new login_incarnation & key).
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(server2.handler)
                ) as client2:
                    res2 = await radient.login_radient(
                        LoginCallbacks(
                            on_auth_url=server2.on_auth_url,
                            on_manual_code_input=server2.on_manual_code,
                        ),
                        http_client=client2,
                        manual_input_only=True,
                        config_dir=config_dir,
                    )
                written2 = auth_store.complete_radient_login(res2)
                assert written2.id == written1.id
            elif iteration_count == 3:
                assert isinstance(host, TransferHost)
                assert host.registration._session_id == "sess_2"
                host.device.check_current()
                # Logout -> next iteration must tear down TransferHost cleanly.
                auth_store.delete_credential(written1.id)
            else:
                assert host is None
                stop.set()
            return {"reissued": False}

        monkeypatch.setattr(loop_mod, "run_iteration", fake_run_iteration)

        rc = await loop_mod.run_forever(
            owner,
            config_dir=config_dir,
            auth_store=auth_store,
            access_provider=fake_access_provider,
            owner_source=lambda: owner,
            stop=stop,
        )
        assert rc is None
        assert len(seen_hosts) == 4
        h1, h2, h3, h4 = seen_hosts
        assert isinstance(h1, TransferHost)
        assert isinstance(h2, TransferHost)
        assert isinstance(h3, TransferHost)
        assert h4 is None
        # Each rotation built a fresh TransferHost and closed the previous registration.
        assert h1 is not h2 and h2 is not h3
        assert h1.registration._stopping.is_set()
        assert h2.registration._stopping.is_set()
        assert h3.registration._stopping.is_set()
        # Same-account re-login rotated to Login #2's distinct login_digest and invalidated h2.
        assert h3.device.login_digest != h2.device.login_digest
        assert h3.device.activated != h2.device.activated
        with pytest.raises(transfer_wire.TransferError):
            h2.device.check_current()
        # Every ManagedTransferHost.current() ran off the asyncio event loop thread.
        assert len(current_threads) == 4
        assert all(t is not loop_thread for t in current_threads)
    finally:
        broker.stop(timeout=5)


@pytest.mark.asyncio
async def test_stale_load_and_active_devices_never_clobber_newer_login_cas(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA-2 (BLOCKER-2 + MINOR-2) regression: racing stale checks keep Login #2 intact."""
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)

    # Complete Login #1.
    server1 = FakeWireServer(fa, children=(_CHILD_A,))
    async with httpx.AsyncClient(transport=httpx.MockTransport(server1.handler)) as client1:
        res1 = await radient.login_radient(
            LoginCallbacks(
                on_auth_url=server1.on_auth_url,
                on_manual_code_input=server1.on_manual_code,
            ),
            http_client=client1,
            manual_input_only=True,
            config_dir=config_dir,
        )
    written1 = auth_store.complete_radient_login(res1)
    owner = OwnerSnapshot(written1.id, _CHILD_A.account, _CHILD_A.team, _CHILD_A.bep, BASE, 1)
    state_file = transfer_runtime.transfer_devices_path(config_dir)
    login1_raw = state_file.read_bytes()
    login1_data = json.loads(login1_raw.decode("utf-8"))
    login1_inc = login1_data["login_incarnation"]
    login1_rev = login1_data["device_revision"]
    with transfer_runtime._REGISTRY_LOCK:
        login1_live_entry = transfer_runtime._LIVE_DEVICES[config_dir.resolve()]

    # Prepare Login #2 before simulating the TOCTOU race.
    server2 = FakeWireServer(fa, children=(_CHILD_A,))
    async with httpx.AsyncClient(transport=httpx.MockTransport(server2.handler)) as client2:
        res2 = await radient.login_radient(
            LoginCallbacks(
                on_auth_url=server2.on_auth_url,
                on_manual_code_input=server2.on_manual_code,
            ),
            http_client=client2,
            manual_input_only=True,
            config_dir=config_dir,
        )

    # Evict live cache so stale Process A reads Login #1 from disk, then Login #2
    # commits right before Process A reaches _lookup_live_native_row.
    with transfer_runtime._REGISTRY_LOCK:
        transfer_runtime._LIVE_DEVICES.clear()

    orig_lookup = transfer_runtime._lookup_live_native_row
    raced = False

    def racing_lookup(*args: Any, **kwargs: Any) -> tuple[int, str] | None:
        nonlocal raced
        if not raced and kwargs.get("incarnation") == login1_inc:
            raced = True
            auth_store.complete_radient_login(res2)
        return orig_lookup(*args, **kwargs)

    monkeypatch.setattr(transfer_runtime, "_lookup_live_native_row", racing_lookup)

    stale_result = transfer_runtime.load_transfer_device(config_dir, owner)
    assert raced is True
    assert stale_result is None

    # Login #2's transfer_devices.json AND _LIVE_DEVICES entry MUST survive 100% intact.
    assert state_file.exists()
    login2_data = json.loads(state_file.read_text(encoding="utf-8"))
    assert login2_data["login_incarnation"] != login1_inc
    with transfer_runtime._REGISTRY_LOCK:
        login2_live = transfer_runtime._LIVE_DEVICES.get(config_dir.resolve())
    assert login2_live is not None
    assert login2_live.login_incarnation == login2_data["login_incarnation"]

    # MINOR-2 check: calling _wipe_if_same_binding with Login #1's binding MUST NOT
    # pop Login #2's live entry or unlink Login #2's file.
    transfer_runtime._wipe_if_same_binding(
        config_dir,
        written1.id,
        login1_inc,
        expected_revision=login1_rev,
    )
    assert state_file.exists()
    with transfer_runtime._REGISTRY_LOCK:
        assert transfer_runtime._LIVE_DEVICES.get(config_dir.resolve()) is login2_live

    # Stale active_transfer_devices racing a newer Login #2 must also keep Login #2 intact.
    with transfer_runtime._REGISTRY_LOCK:
        transfer_runtime._LIVE_DEVICES[config_dir.resolve()] = login1_live_entry
    assert transfer_runtime.active_transfer_devices(config_dir) == ()
    assert state_file.exists()
    assert json.loads(state_file.read_text(encoding="utf-8"))["login_incarnation"] == (
        login2_data["login_incarnation"]
    )

    # Fresh cold reload with Login #2 succeeds and signs cleanly.
    monkeypatch.setattr(transfer_runtime, "_lookup_live_native_row", orig_lookup)
    reloaded = transfer_runtime.load_transfer_device(config_dir, owner)
    assert reloaded is not None
    reloaded.check_current()


@pytest.mark.asyncio
async def test_publish_refuses_when_prepared_record_expired_at_boundary(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MINOR-2 (post-publish fence): publish() re-checks prepared expiry before writing disk."""
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)
    server = FakeWireServer(fa, children=(_CHILD_A,))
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
    # Advance clock past the prepared record's 60s expiry right before commit/publish.
    expired_now = NOW + 61
    monkeypatch.setattr(transfer_runtime.time, "time", lambda: expired_now)
    monkeypatch.setattr(transfer_wire.time, "time", lambda: expired_now)

    auth_store.complete_radient_login(result)
    assert not transfer_runtime.transfer_devices_path(config_dir).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["register-401-if-auth", "register-403-if-auth"])
async def test_register_falls_back_to_anonymous_path2_on_401_or_403(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """QA-3 (MAJOR-2) regression: 401/403 on Path 1 retries once anonymously (Path 2)."""
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)
    auth_store.upsert_credential(
        "radient",
        {
            "type": "oauth",
            "account_id": _CHILD_A.account,
            "api_endpoint": BASE,
            "access": "stale-or-password-jwt",
            "refresh": "stale-refresh",
            "expires": (NOW + 3600) * 1000,
        },
    )
    server = FakeWireServer(fa, children=(_CHILD_A,), fault=fault)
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
    assert server.register_auth_headers == ["Bearer stale-or-password-jwt", None]
    assert server.query["inbox_commitment"] == _b64(server.commitment)
    written = auth_store.complete_radient_login(result)
    owner = OwnerSnapshot(written.id, _CHILD_A.account, _CHILD_A.team, _CHILD_A.bep, BASE, 1)
    device = transfer_runtime.load_transfer_device(config_dir, owner)
    assert device is not None
    device.check_current()


@pytest.mark.asyncio
async def test_logout_relogin_under_running_loop_heals_pin_and_publishes_transfer_device(
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QA-6 (MAJOR-3) regression: logout -> same-account re-login heals pin before commit."""
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)

    # Point default_db_path to config_dir so complete_radient_login takes the real
    # verified_login=True + async run_in_executor(_rearm_off_thread) path.
    monkeypatch.setattr(
        "local_operator.providers.auth_store.default_db_path",
        lambda: config_dir / "auth.db",
    )
    monkeypatch.setattr(AuthStore, "_org_hub_boundary", lambda *a, **kw: None)

    # Hold the background executor's _rearm_off_thread until AFTER complete_radient_login
    # returns so the race (transfer_commit running BEFORE async heal completes) is deterministic.
    release_bg_heal = threading.Event()
    bg_heal_done = threading.Event()
    orig_rearm = AuthStore._rearm_off_thread

    def delayed_rearm(*args: Any, **kwargs: Any) -> None:
        try:
            release_bg_heal.wait(timeout=5.0)
            orig_rearm(*args, **kwargs)
        finally:
            bg_heal_done.set()

    monkeypatch.setattr(AuthStore, "_rearm_off_thread", staticmethod(delayed_rearm))

    store = AuthStore(db_path=config_dir / "auth.db", config_dir=config_dir)
    try:
        # 1. Seed initial login (row 1) and Team Bridge enrollment pinned to row 1.
        row1 = store.upsert_credential(
            "radient",
            {
                "type": "oauth",
                "account_id": _CHILD_A.account,
                "api_endpoint": BASE,
                "access": "row1-jwt",
                "refresh": "row1-refresh",
                "expires": (NOW + 3600) * 1000,
            },
        )
        bridge_store = BridgeStore(config_dir)
        owner1 = OwnerSnapshot(
            credential_id=row1.id,
            account_id=_CHILD_A.account,
            tenant_id=_CHILD_A.team,
            endpoint_id=_CHILD_A.bep,
            canonical_base_url=BASE,
            enrollment_generation=1,
        )
        bridge_store.commit_enrollment(
            owner1,
            OwnerReceipt(consent_version="bridge-consent-v3", consent_ref="ref-qa6"),
            cos_session_id="sess_qa6",
        )

        # 2. User logs out (deletes row 1), then signs back into the SAME account under
        #    this active asyncio event loop.
        store.delete_credential(row1.id)
        server = FakeWireServer(fa, children=(_CHILD_A,))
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

        written2 = store.complete_radient_login(result)
        assert written2.id != row1.id

        # Synchronously healed to (written2.id, gen=2) and published immediately.
        healed = bridge_store.active_owner_readonly()
        assert healed is not None
        assert healed.credential_id == written2.id
        assert healed.enrollment_generation == 2
        assert transfer_runtime.transfer_devices_path(config_dir).exists()

        # Let the delayed background executor heal run -> must be an idempotent no-op.
        release_bg_heal.set()
        assert await asyncio.to_thread(bg_heal_done.wait, 5.0)
        assert bridge_store.active_owner_readonly() == healed

        # Cold reload with the healed OwnerSnapshot succeeds and signs cleanly.
        with transfer_runtime._REGISTRY_LOCK:
            transfer_runtime._LIVE_DEVICES.clear()
        device = transfer_runtime.load_transfer_device(config_dir, healed)
        assert device is not None
        device.check_current()
    finally:
        release_bg_heal.set()
        transfer_runtime.clear_transfer_devices(config_dir)
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", ["different-account", "different-base", "local-stop"])
async def test_owners_refuses_heal_for_different_account_base_or_local_stop(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    """MAJOR-3 negative controls: never heal across accounts, bases, or local stop."""
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)

    enrolled_account = "acct_other_99" if mismatch == "different-account" else _CHILD_A.account
    enrolled_base = "https://other-hub.invalid/v1" if mismatch == "different-base" else BASE

    row1 = auth_store.upsert_credential(
        "radient",
        {
            "type": "oauth",
            "account_id": enrolled_account,
            "api_endpoint": enrolled_base,
            "access": "old-jwt",
            "refresh": "old-refresh",
            "expires": (NOW + 3600) * 1000,
        },
    )
    bridge_store = BridgeStore(config_dir)
    owner1 = OwnerSnapshot(
        credential_id=row1.id,
        account_id=enrolled_account,
        tenant_id=_CHILD_A.team,
        endpoint_id=_CHILD_A.bep,
        canonical_base_url=enrolled_base,
        enrollment_generation=1,
    )
    bridge_store.commit_enrollment(
        owner1,
        OwnerReceipt(consent_version="bridge-consent-v3", consent_ref="ref-neg"),
        cos_session_id="sess_neg",
    )
    auth_store.delete_credential(row1.id)

    server = FakeWireServer(fa, children=(_CHILD_A,))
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
    if mismatch == "local-stop":
        eligibility.set_local_stop(config_dir, True)
    auth_store.complete_radient_login(result)

    # Pin MUST remain untouched and transfer_devices.json MUST NOT be published.
    assert bridge_store.active_owner_readonly() == owner1
    assert not transfer_runtime.transfer_devices_path(config_dir).exists()


@pytest.mark.asyncio
async def test_real_messaging_status_schema_omits_epochs_and_fails_closed_on_rejoined_member(
    config_dir: Path,
    auth_store: AuthStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MINOR-1 (QA-4): real BridgeStatusResponse omits epochs; member_inc=2 fails closed."""
    fa = FixtureAuthority()
    _pin_prod_with_fixture(monkeypatch, fa, NOW)
    # Real agent-server /messaging/status omits member_inc/route_epoch, while Authority
    # signs member_inc=2 for a rejoined Team member -> _Activated.verify() must fail closed.
    server = FakeWireServer(
        fa,
        children=(_CHILD_A,),
        member_inc=2,
        include_status_epochs=False,
    )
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
    assert written.data["account_id"] == _CHILD_A.account
    assert not transfer_runtime.transfer_devices_path(config_dir).exists()
