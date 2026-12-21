"""Transfer Inbox v1: the native side of one fresh, protected Radient login.

Only a host with a pinned deployment and an authenticated private backchannel
can opt in. Nothing here can discover one from app config, a provider response,
a Bridge owner, or a Vault grant. No runtime installs a backchannel yet.
"""

from __future__ import annotations

import asyncio
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Never, Protocol

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from local_operator.env import DEFAULT_RADIENT_API_BASE_URL
from local_operator.team_bridge.types import OwnerSnapshot
from local_operator.vault_agent import eligibility, keys, transfer_wire, trust, wire
from local_operator.vault_agent.transfer_client import Device
from local_operator.vault_agent.transfer_screen import Witness
from local_operator.vault_agent.transfer_wire import (
    Verifier,
    digest,
    domain,
    require,
    signing_message,
)

NATIVE_CLIENT = "lop"
NATIVE_REDIRECT = "http://localhost:54549/callback"


def _signed(key: Ed25519PrivateKey, kind: str, fields: bytes) -> bytes:
    # TRANSFER-INBOX-V1: every digest covers the complete preceding signed
    # record, including B(sig). The signature itself covers the *body* hash.
    body = domain(kind) + fields
    return body + wire.y(key.sign(signing_message(kind, body)))


def _installation(key: Ed25519PrivateKey, deployment: str, s256: bytes, expires_at: int) -> bytes:
    return _signed(
        key,
        "install",
        wire.s(deployment)
        + wire.s("vil_" + secrets.token_hex(16))
        + wire.s(NATIVE_CLIENT)
        + wire.y(digest(NATIVE_REDIRECT.encode("ascii")))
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
    public_key: bytes


@dataclass(frozen=True, repr=False)
class TransferContinuation:
    """In-flow input to protected prepare. Never persist, replay or use as a grant."""

    pairing: ProtectedPairing
    signed_install: bytes
    children: tuple[SignedChild, ...]

    def __reduce__(self) -> Never:
        raise TypeError("Transfer continuations cannot be serialized")


@dataclass(frozen=True, repr=False)
class LiveRoute:
    binding: ProtectedChild
    member_inc: int
    route_epoch: int


class ActivationPort(Protocol):
    """One private Console transaction bound to this exact continuation.

    current must independently recheck the original login/session incarnation,
    eligible set, membership, route and continuous non-suppression. No lookup
    from Bridge, labels or a cached grant. Unknown or changed means unavailable.
    prepare must atomically consume the original evidence ONCE for that entire
    set before obtaining the ordered endpoint receipts. Only Console can submit
    activate, once per child under the same live fences. Its verifier is the
    already-redeemed PKCE input, never a credential to retain, log or replay.
    No retries, partial results, retained continuations or deferred activation.
    """

    def current(self) -> tuple[LiveRoute, ...] | None: ...

    async def bootstrap(self) -> Mapping[str, Any]: ...

    async def prepare(self) -> tuple[bytes, ...] | None: ...

    async def activate(
        self, signatures: tuple[bytes, ...], verifier: bytes
    ) -> tuple[bytes, ...] | None: ...

    def owners(self) -> tuple[OwnerSnapshot, ...] | None:
        """Live local owners after credential commit; veto only, never enrolment."""
        ...

    def publish(self, devices: tuple[Device, ...]) -> bool:
        """Atomically stage the whole set in host memory; acknowledge with True.

        Devices remain inert until this returns True AND the credential commit
        completes its final checks. Never call check_current, sign or construct
        a TransferClient inside publish; failed handoffs never become usable.
        """
        ...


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

    def on_paired(self, continuation: TransferContinuation) -> ActivationPort | None:
        """Bind the private port synchronously; no consumption or dispatch yet."""
        ...


@dataclass(frozen=True, repr=False)
class _PendingInstall:
    signed: bytes
    public_key: bytes
    s256: bytes
    expires_at: int
    revision: int

    def team_slot(self, binding: ProtectedChild) -> str:
        route = wire.s(binding.team) + wire.s(binding.account) + wire.s(binding.bep)
        slot = digest(wire.y(self.public_key) + wire.s(binding.principal) + route)
        return "inbox_team_" + slot.hex()

    @property
    def commitment(self) -> str:
        return wire.b64url(digest(self.signed))

    def accepts(self, pair: ProtectedPairing, code_digest: bytes, account_id: str) -> bool:
        return (
            type(pair) is ProtectedPairing
            and type(pair.install_digest) is bytes
            and type(pair.code_digest) is bytes
            and pair.install_digest == digest(self.signed)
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
        return "inbox_install_" + digest(wire.s(self.deployment)).hex()

    def _revision(self) -> int | None:
        # A stop followed by resume during the browser hop still invalidates
        # this login. Grant refreshes are unrelated to the device lifecycle.
        with eligibility._grant_lock(self.config_dir):
            if eligibility.is_locally_stopped(self.config_dir):
                return None
            return eligibility._read_device_revision(self.config_dir)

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
            or ack != digest(pending.signed)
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
                team_seed, _ = keys.load_or_create_seed(pending.team_slot(binding), self.config_dir)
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
                login = _signed(team_key, "login", wire.y(digest(child)))
                children.append(SignedChild(binding, child, login, pk))
            return TransferContinuation(pair, pending.signed, tuple(children))

    async def _finish(
        self,
        pending: _PendingInstall,
        code_digest: bytes,
        pkce: bytes,
        account_id: str,
        current: Callable[[], bool],
    ) -> Callable[[int, str], None] | None:
        if (
            await asyncio.to_thread(self._revision) != pending.revision
            or not current()
            or time.time() >= pending.expires_at
        ):
            return
        pair = await self.backchannel.paired(digest(pending.signed), code_digest)
        if pair is None or not current() or not pending.accepts(pair, code_digest, account_id):
            return
        result = await asyncio.to_thread(self._sign_children, pending, pair)
        if (
            result is not None
            and await asyncio.to_thread(self._revision) == pending.revision
            and current()
            and time.time() < pair.expires_at_ms // 1000
        ):
            port = self.backchannel.on_paired(result)
            if port is not None:
                return await self._activate(pending, result, pkce, current, port)
        return None

    async def _activate(
        self,
        pending: _PendingInstall,
        result: TransferContinuation,
        pkce: bytes,
        current: Callable[[], bool],
        port: ActivationPort,
    ) -> Callable[[int, str], None] | None:
        pin = transfer_wire.BRIDGE_PIN
        if pin is None or trust.RELEASE_ROOT_PK is None:
            return None
        require(pin.deployment == self.deployment and pin.api_base == DEFAULT_RADIENT_API_BASE_URL)
        require(re.fullmatch(rb"[A-Za-z0-9._~-]{43,128}", pkce) is not None)
        require(digest(pkce) == pending.s256)
        pair = result.pairing
        expiry = pair.expires_at_ms // 1000
        routes = port.current()
        if routes is None:
            return None
        require(type(routes) is tuple and tuple(r.binding for r in routes) == pair.children)
        for route in routes:
            require(type(route) is LiveRoute and type(route.binding) is ProtectedChild)
            for epoch in (route.member_inc, route.route_epoch):
                require(type(epoch) is int and 0 < epoch < 2**53)

        def check(revision: int | None) -> None:
            require(revision == pending.revision and current() and time.time() < expiry)
            _check_pin(pin)

        async def check_attempt() -> None:
            require(port.current() == routes)
            check(await asyncio.to_thread(self._revision))

        # Grant and trust HWM file locks may wait. Keep those waits inside
        # the exchange timeout, never on the event loop or around host I/O.
        await check_attempt()
        bundle = await port.bootstrap()
        verifier = await asyncio.to_thread(Verifier, bundle, self.config_dir)
        require(verifier.pin == pin)
        await asyncio.to_thread(verifier.check_login_trust)
        await check_attempt()
        prepared = await port.prepare()
        if prepared is None:
            return None
        require(type(prepared) is tuple and len(prepared) == len(routes))
        logins = tuple(digest(c.signed_login) for c in result.children)
        signers = tuple(
            _TeamKey(
                self.config_dir,
                pending.revision,
                self._install_slot,
                pending.public_key,
                pending.team_slot(c.binding),
                c.public_key,
            )
            for c in result.children
        )

        def verify_prepared() -> tuple[str, ...]:
            ids = tuple(
                verifier.verify_prepared(raw, login_digest=login, expires_at=expiry)
                for raw, login in zip(prepared, logins, strict=True)
            )
            require(len(set(ids)) == len(ids))
            return ids

        # No partial dispatch. Verify the entire ordered set before signing
        # anything; a shorter Authority deadline still wins after local I/O.
        await check_attempt()
        ids = await asyncio.to_thread(verify_prepared)

        def signatures() -> tuple[bytes, ...]:
            return tuple(
                signer.check_and_sign(
                    signing_message(
                        "activate",
                        domain("activate")
                        + wire.y(digest(raw))
                        + wire.y(pending.s256)
                        + wire.y(pair.exchange_digest),
                    )
                )
                for signer, raw in zip(signers, prepared, strict=True)
            )

        proofs = await asyncio.to_thread(signatures)
        await asyncio.to_thread(verify_prepared)
        await check_attempt()
        activated = await port.activate(proofs, pkce)
        if activated is None:
            return None
        require(type(activated) is tuple and len(activated) == len(routes))
        await asyncio.to_thread(verify_prepared)
        await check_attempt()
        records = tuple(
            _Activated(verifier, signer, route, login, pid, raw)
            for signer, route, login, pid, raw in zip(
                signers, routes, logins, ids, activated, strict=True
            )
        )
        device_ids = await asyncio.to_thread(lambda: {r.verify().device_id for r in records})
        require(len(device_ids) == len(records))

        def commit(row: int, incarnation: str) -> None:
            # Never attach a device to an old login just because /me agrees.
            # Only the consuming credential write can supply this incarnation.
            owners = port.owners()
            if owners is None:
                return
            require(type(owners) is tuple and len(owners) == len(records))
            session = _Session(port, routes, owners, row, incarnation)
            devices = tuple(
                record.device(session, owner) for record, owner in zip(records, owners, strict=True)
            )
            verify_prepared()
            session.check(self.config_dir, pair.children[0].account)
            check(self._revision())
            # The handoff itself may fail or lose the login. Leaked partial
            # callbacks stay inert unless the complete set was acknowledged.
            require(port.publish(devices) is True)
            session.check(self.config_dir, pair.children[0].account)
            verify_prepared()
            check(self._revision())
            session.published = True

        return commit


def _check_pin(pin: transfer_wire.BridgePin) -> None:
    require(trust.RELEASE_ROOT_PK is not None and transfer_wire.BRIDGE_PIN == pin)
    require(pin.not_before <= time.time() < pin.valid_until)


@dataclass(frozen=True, repr=False)
class _TeamKey:
    base: Path
    revision: int
    install_slot: str
    install_pk: bytes
    slot: str
    pk: bytes

    def check_lifecycle_locked(self) -> None:
        require(not eligibility.is_locally_stopped(self.base))
        require(eligibility._read_device_revision(self.base) == self.revision)

    def check_and_sign(self, message: bytes | None = None) -> bytes:
        # The host gets a checked operation, not a retained seed. A disconnect,
        # stop/resume or lost signer cannot be repaired under a live device.
        with eligibility._signer_lifecycle_lock(self.base), eligibility._grant_lock(self.base):
            self.check_lifecycle_locked()
            install = keys.load_seed(self.install_slot, self.base)
            require(install is not None and keys.public_key_from_seed(install) == self.install_pk)
            seed = keys.load_seed(self.slot, self.base)
            if seed is None or keys.public_key_from_seed(seed) != self.pk:
                raise transfer_wire.TransferError("transfer_unavailable")
            if message is None:
                return b""  # Availability check only; never sign a probe.
            return Ed25519PrivateKey.from_private_bytes(seed).sign(message)


@dataclass(repr=False)
class _Session:
    port: ActivationPort
    routes: tuple[LiveRoute, ...]
    owners: tuple[OwnerSnapshot, ...]
    row: int
    incarnation: str
    published: bool = False

    def check(self, base: Path, account: str) -> None:
        from local_operator.providers.auth_store import AuthStore

        require(self.port.current() == self.routes and self.port.owners() == self.owners)
        # Read only enabled native rows, including the login incarnation (not
        # updated_at, which also changes on refresh). No token or fallback row.
        rows = AuthStore.native_oauth_inventory(
            base / "auth.db", api_endpoint=DEFAULT_RADIENT_API_BASE_URL, exclude_retired=True
        )
        require(
            rows is not None
            and any(
                (provider, row, incarnation, subject, mesh, kind)
                == ("radient", self.row, self.incarnation, account, None, "oauth")
                for provider, row, incarnation, subject, _, _, mesh, kind in rows
            )
        )


@dataclass(frozen=True, repr=False)
class _Activated:
    verifier: Verifier
    key: _TeamKey
    route: LiveRoute
    login: bytes
    pending_id: str
    raw: bytes

    def verify(self) -> transfer_wire.Party:
        _check_pin(self.verifier.pin)
        c = self.route.binding
        party = self.verifier.verify_activated(
            self.raw,
            login_digest=self.login,
            pending_id=self.pending_id,
            team=c.team,
            account=c.account,
            bep=c.bep,
            pk=self.key.pk,
        )
        require(
            (party.principal, party.member_inc, party.route_epoch, party.device_epoch)
            == (c.principal, self.route.member_inc, self.route.route_epoch, 1)
        )
        return party

    def device(self, session: _Session, owner: OwnerSnapshot) -> Device:
        c = self.route.binding
        require(
            type(owner) is OwnerSnapshot
            and owner.validated()
            == OwnerSnapshot(
                session.row,
                c.account,
                c.team,
                c.bep,
                self.verifier.pin.api_base,
                owner.enrollment_generation,
            )
        )

        def checked(message: bytes | None = None) -> bytes:
            self.verify()
            session.check(self.key.base, c.account)
            signature = self.key.check_and_sign(message)
            if message is not None:
                # Signer custody may have waited on a broker or lock. Don't
                # release the proof to a changed login even in the same process.
                session.check(self.key.base, c.account)
                # The host check itself may overlap a stop/resume. Do not
                # hold the grant lock across callbacks; sample again after.
                with eligibility._grant_lock(self.key.base):
                    self.key.check_lifecycle_locked()
            return signature

        def check_current() -> None:
            require(session.published)
            checked()

        def sign(message: bytes) -> bytes:
            # Never turn an activated device into a reusable login signer.
            require(
                session.published
                and type(message) is bytes
                and any(
                    message == domain("sign/" + kind) + wire.y(message[-32:])
                    for kind in ("ask", "proof")
                )
            )
            return checked(message)

        checked()
        return Device(
            owner,
            self.raw,
            self.login,
            self.pending_id,
            self.key.pk,
            check_current,
            sign,
            Witness(checked),
        )
