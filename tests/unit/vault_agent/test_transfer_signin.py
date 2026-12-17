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
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from local_operator.harness.types import AbortSignal
from local_operator.providers.oauth import radient
from local_operator.providers.oauth.callback_server import LoginCallbacks, LoginError
from local_operator.secrets.runtime import SecretsMapping
from local_operator.vault_agent import eligibility, keys
from local_operator.vault_agent.transfer_signin import (
    ProtectedChild,
    ProtectedPairing,
    TransferContinuation,
    TransferSignIn,
)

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

    def on_paired(self, continuation: TransferContinuation) -> None:
        self.events.append("handoff")
        self.results.append(continuation)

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

    async def login(self) -> dict[str, Any]:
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
                return radient.consume_verified_login(result)
            finally:
                assert flow._verifier is None and flow._pending is None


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
