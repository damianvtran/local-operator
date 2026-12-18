"""Transfer Inbox v1: the native side of one fresh, protected Radient login.

Only a host with a pinned deployment and an authenticated private backchannel
can opt in. Nothing here can discover one from app config, a provider response,
a Bridge owner, or a Vault grant. No runtime installs a backchannel yet.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Never, Protocol

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from local_operator.vault_agent import eligibility, keys, wire

NATIVE_CLIENT = "lop"
NATIVE_REDIRECT = "http://localhost:54549/callback"
_DOMAIN = "radient-vault-inbox-v1/"


def _hash(raw: bytes) -> bytes:
    return hashlib.sha256(raw).digest()


def _signed(key: Ed25519PrivateKey, kind: str, fields: bytes) -> bytes:
    # TRANSFER-INBOX-V1: every digest covers the complete preceding signed
    # record, including B(sig). The signature itself covers the *body* hash.
    body = wire.s(_DOMAIN + kind) + fields
    message = wire.s(_DOMAIN + "sign/" + kind) + wire.y(_hash(body))
    return body + wire.y(key.sign(message))


def _installation(key: Ed25519PrivateKey, deployment: str, s256: bytes, expires_at: int) -> bytes:
    return _signed(
        key,
        "install",
        wire.s(deployment)
        + wire.s("vil_" + secrets.token_hex(16))
        + wire.s(NATIVE_CLIENT)
        + wire.y(_hash(NATIVE_REDIRECT.encode("ascii")))
        + wire.y(s256)
        + wire.y(secrets.token_bytes(32))
        + wire.y(key.public_key().public_bytes_raw())
        + wire.n(expires_at),
    )


@dataclass(frozen=True, repr=False)
class ProtectedChild:
    team: str
    principal: str
    account: str
    bep: str

    def valid_for(self, account_id: str) -> bool:
        return (
            self.account == account_id
            and re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", self.team) is not None
            and re.fullmatch(r"[0-9a-f]{64}", self.principal) is not None
            and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", self.account) is not None
            and re.fullmatch(r"bep_[A-Za-z0-9_.:-]{1,124}", self.bep) is not None
        )


@dataclass(frozen=True, repr=False)
class ProtectedPairing:
    """Private, authenticated result, not a shape accepted from OAuth or Bridge.

    The first two digests bind the authenticated response to its request.
    The remaining fields match agent-server NativeTransferCompletion. Every
    returned child must match /me; that is a veto, never a source for a child.
    """

    install_digest: bytes
    code_digest: bytes
    exchange_digest: bytes
    children: tuple[ProtectedChild, ...]
    expires_at_ms: int


@dataclass(frozen=True, repr=False)
class SignedChild:
    binding: ProtectedChild
    signed_child: bytes
    signed_login: bytes


@dataclass(frozen=True, repr=False)
class TransferContinuation:
    """In-flow input to a future protected prepare step. Not device authority.

    Never persist or replay. Activation is deliberately absent. It additionally
    requires verification of a signed prepared receipt for this exact login
    against current pinned Authority trust, and atomic consumption of the
    original evidence ONCE for this immutable set. Recheck live session,
    membership, route and suppression for every single-use child; no additions.
    """

    pairing: ProtectedPairing
    signed_install: bytes
    children: tuple[SignedChild, ...]

    def __reduce__(self) -> Never:
        raise TypeError("Transfer continuations cannot be serialized")


class TransferBackchannel(Protocol):
    """Private host port. Unavailable, ambiguous or unverified means no result.

    register authenticates this installation and reserves its exact signed
    bytes *before* provider start; acknowledge with SHA-256 of those bytes.
    paired uses only lookup digests, never as proof. It must independently
    authenticate this installation and live native session, the original
    pre-code Console pairing and first factor, fresh Google/Microsoft witness
    (never SSO or a pre-existing session), account and original sid,
    successful persisted code exchange, registered client,
    redirect and S256, current membership/route and non-suppression. Its
    exchange_digest is SHA-256 of a distinct, protected, random 32-byte
    one-use receipt. Return the complete, immutable eligible set sorted by
    Team (one route per Team) with the earliest exclusive deadline. Never
    return the receipt, a bearer or a standing handle.
    """

    async def register(self, signed_install: bytes) -> bytes | None: ...

    async def paired(
        self, install_digest: bytes, code_digest: bytes
    ) -> ProtectedPairing | None: ...

    def on_paired(self, continuation: TransferContinuation) -> None:
        """Host-only synchronous handoff within the exchange, never a grant."""
        ...


@dataclass(frozen=True, repr=False)
class _PendingInstall:
    signed: bytes
    public_key: bytes
    s256: bytes
    expires_at: int
    revision: int

    @property
    def commitment(self) -> str:
        return wire.b64url(_hash(self.signed))

    def accepts(self, pair: ProtectedPairing, code_digest: bytes, account_id: str) -> bool:
        return (
            type(pair) is ProtectedPairing
            and type(pair.install_digest) is bytes
            and type(pair.code_digest) is bytes
            and pair.install_digest == _hash(self.signed)
            and pair.code_digest == code_digest
            and type(pair.exchange_digest) is bytes
            and len(pair.exchange_digest) == 32
            and pair.exchange_digest not in (bytes(32), code_digest, pair.install_digest, self.s256)
            and type(pair.children) is tuple
            and bool(pair.children)
            and all(type(c) is ProtectedChild and c.valid_for(account_id) for c in pair.children)
            and [child.team for child in pair.children] == sorted({c.team for c in pair.children})
            and type(pair.expires_at_ms) is int
            and pair.expires_at_ms <= self.expires_at * 1000
            and time.time() < pair.expires_at_ms // 1000
        )


@dataclass(frozen=True, repr=False)
class TransferSignIn:
    """Injected by the native host only. No discovery or runtime default."""

    config_dir: Path
    deployment: str
    backchannel: TransferBackchannel

    @property
    def _install_slot(self) -> str:
        # Reuse encrypted, agent-inaccessible key custody and disconnect
        # cleanup, not any ordinary bep_/vep_/vei_ signer or grant.
        return "inbox_install_" + _hash(wire.s(self.deployment)).hex()

    def _revision(self) -> int | None:
        # A stop followed by resume during the browser hop still invalidates
        # this login. Use the existing stop/disconnect revision, not a new flag.
        with eligibility._grant_lock(self.config_dir):
            if eligibility.is_locally_stopped(self.config_dir):
                return None
            return eligibility._read_grant_revision(self.config_dir)

    def _install(self, s256: bytes, expires_at: int) -> _PendingInstall | None:
        # Don't even create a signer lock in a stopped installation. Recheck
        # under the lock as well, before opening the encrypted store.
        if eligibility.is_locally_stopped(self.config_dir):
            return None
        with eligibility._signer_lifecycle_lock(self.config_dir):
            revision = self._revision()
            if revision is None:
                return None
            seed, _ = keys.load_or_create_seed(self._install_slot, self.config_dir)
            key = Ed25519PrivateKey.from_private_bytes(seed)
            return _PendingInstall(
                _installation(key, self.deployment, s256, expires_at),
                key.public_key().public_bytes_raw(),
                s256,
                expires_at,
                revision,
            )

    async def _begin(
        self, s256: bytes, expires_at: int, current: Callable[[], bool]
    ) -> _PendingInstall | None:
        if (
            self.backchannel is None
            or not self.config_dir.is_absolute()
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", self.deployment)
            or not current()
        ):
            return None
        pending = await asyncio.to_thread(self._install, s256, expires_at)
        if (
            pending is None
            or await asyncio.to_thread(self._revision) != pending.revision
            or not current()
            or time.time() >= expires_at
        ):
            return None
        ack = await self.backchannel.register(pending.signed)
        if (
            type(ack) is not bytes
            or ack != _hash(pending.signed)
            or await asyncio.to_thread(self._revision) != pending.revision
            or not current()
            or time.time() >= expires_at
        ):
            return None
        return pending

    def _sign_children(
        self, pending: _PendingInstall, pair: ProtectedPairing
    ) -> TransferContinuation | None:
        with eligibility._signer_lifecycle_lock(self.config_dir):
            if self._revision() != pending.revision:
                return None
            # Never recreate a lost or replaced signer across the browser hop.
            seed = keys.load_seed(self._install_slot, self.config_dir)
            if seed is None or keys.public_key_from_seed(seed) != pending.public_key:
                return None
            install_key = Ed25519PrivateKey.from_private_bytes(seed)
            public_keys = {pending.public_key}
            children = []
            for binding in pair.children:
                route = wire.s(binding.team) + wire.s(binding.account) + wire.s(binding.bep)
                slot = _hash(wire.y(pending.public_key) + wire.s(binding.principal) + route)
                team_seed, _ = keys.load_or_create_seed("inbox_team_" + slot.hex(), self.config_dir)
                team_key = Ed25519PrivateKey.from_private_bytes(team_seed)
                pk = team_key.public_key().public_bytes_raw()
                if pk in public_keys:
                    return None
                public_keys.add(pk)
                child = _signed(
                    install_key,
                    "child",
                    wire.y(pair.install_digest)
                    + route
                    + wire.y(pk)
                    + wire.n(pair.expires_at_ms // 1000),
                )
                login = _signed(team_key, "login", wire.y(_hash(child)))
                children.append(SignedChild(binding, child, login))
            return TransferContinuation(pair, pending.signed, tuple(children))

    async def _finish(
        self,
        pending: _PendingInstall,
        code_digest: bytes,
        account_id: str,
        current: Callable[[], bool],
    ) -> None:
        if (
            await asyncio.to_thread(self._revision) != pending.revision
            or not current()
            or time.time() >= pending.expires_at
        ):
            return
        pair = await self.backchannel.paired(_hash(pending.signed), code_digest)
        if pair is None or not current() or not pending.accepts(pair, code_digest, account_id):
            return
        result = await asyncio.to_thread(self._sign_children, pending, pair)
        if (
            result is not None
            and await asyncio.to_thread(self._revision) == pending.revision
            and current()
            and time.time() < pair.expires_at_ms // 1000
        ):
            self.backchannel.on_paired(result)
