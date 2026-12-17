"""Blind host-only consumer of an already authorized Transfer Inbox v1 release.

No transport, tool, automatic invocation or default verifier. Callers must own
an active runtime registration and the independently verified claim context.
Only the pinned transfer client may implement ``verify``/``publish``; neither a
Bridge message nor a model-provided digest is verification. No caller passes
plaintext, a local name, a description, or a destination for decrypted bytes.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Awaitable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol
from uuid import UUID

from cryptography.hazmat.primitives.asymmetric import ec

from local_operator.secrets import access
from local_operator.secrets import inbox as journal
from local_operator.secrets.errors import SecretCorrupt, SecretExists
from local_operator.secrets.inbox import ReceiptBinding, ReceiptState
from local_operator.secrets.session import SessionRegistration
from local_operator.vault_agent import crypto, wire

_DOMAIN = "radient-vault-inbox-v1/"


class VerifiedRelease(Protocol):
    """Immutable output of the full signed-chain and current-device verifier."""

    @property
    def deployment(self) -> str: ...
    @property
    def team(self) -> str: ...
    @property
    def principal(self) -> str: ...
    @property
    def transfer_id(self) -> str: ...
    @property
    def claim_id(self) -> str: ...
    @property
    def release_id(self) -> str: ...
    @property
    def mode(self) -> str: ...
    @property
    def ticket_digest(self) -> bytes: ...
    @property
    def receipt_digest(self) -> bytes: ...
    @property
    def commit_digest(self) -> bytes: ...
    @property
    def admit_digest(self) -> bytes: ...
    @property
    def rk_digest(self) -> bytes: ...
    @property
    def sealed_digest(self) -> bytes: ...
    @property
    def released(self) -> bytes: ...
    @property
    def sealed(self) -> bytes: ...


class VerifiedSaved(Protocol):
    """Authority-signed saved record, checked by the same trusted client."""

    @property
    def release_digest(self) -> bytes: ...


def _hash(raw: bytes) -> bytes:
    return hashlib.sha256(raw).digest()


def recipient_digest(deployment: str, team: str, principal: str) -> bytes:
    """Stable across login, device and membership epochs; never an email."""
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", deployment)
        or str(UUID(team)) != team
        or not re.fullmatch(r"[0-9a-f]{64}", principal)
    ):
        raise ValueError("invalid_inbox_recipient")
    return _hash(
        wire.s(_DOMAIN + "local/recipient") + wire.s(deployment) + wire.s(team) + wire.s(principal)
    )


def binding_for(
    deployment: str, team: str, principal: str, transfer_id: str, release_digest: bytes
) -> ReceiptBinding:
    """From authenticated local queue context, never from message text or a tool."""
    if not re.fullmatch(r"vix_[0-9a-f]{32}", transfer_id):
        raise ValueError("invalid_inbox_transfer")
    return ReceiptBinding(
        recipient_digest(deployment, team, principal),
        _hash(wire.s(_DOMAIN + "local/transfer") + wire.s(transfer_id)),
        release_digest,  # H(exact signed D("released") record), also bound by saved.
    )


def _return_info(release: VerifiedRelease) -> bytes:
    # Use the signed record digests, never a re-serialization of their bodies.
    digests = (
        release.ticket_digest,
        release.receipt_digest,
        release.commit_digest,
        release.admit_digest,
    )
    if any(type(d) is not bytes or len(d) != 32 for d in (*digests, release.rk_digest)):
        raise ValueError("invalid_release")
    return (
        wire.s(_DOMAIN + "hpke/return")
        + b"".join(wire.y(d) for d in digests)
        + wire.s(release.claim_id)
        + wire.s(release.release_id)
        + wire.y(release.rk_digest)
    )


def _open(
    release: VerifiedRelease, expected: ReceiptBinding, key: ec.EllipticCurvePrivateKey
) -> bytes:
    """Verify the actual opening inputs against the authenticated transcript."""
    if (
        release.mode != "independent_copy"
        or not re.fullmatch(r"vic_[0-9a-f]{32}", release.claim_id)
        or not re.fullmatch(r"vir_[0-9a-f]{32}", release.release_id)
        or type(release.released) is not bytes
        or not release.released
        or type(release.sealed) is not bytes
        or not 1 <= len(release.sealed) - crypto.HPKE_OVERHEAD_BYTES <= wire.MAX_SECRET_VALUE_BYTES
        or binding_for(
            release.deployment,
            release.team,
            release.principal,
            release.transfer_id,
            _hash(release.released),
        )
        != expected
    ):
        raise ValueError("invalid_release")
    rk = _hash(crypto.p256_public_key_bytes(key.public_key()))
    if (
        rk != release.rk_digest
        or type(release.sealed_digest) is not bytes
        or _hash(release.sealed) != release.sealed_digest
    ):
        raise ValueError("invalid_release")
    return crypto.hpke_open(release.sealed, key, info=_return_info(release))


@dataclass(frozen=True)
class Preflight:
    state: ReceiptState
    pending: tuple[ReceiptBinding, ...] = field(default=(), repr=False)


def preflight(base: Path, registration: SessionRegistration | None, recipient: bytes) -> Preflight:
    """Required before claim; surface pending publications without opening a copy."""
    if type(recipient) is not bytes or len(recipient) != 32:
        return Preflight(ReceiptState.INVALID)
    try:
        store, _ = access._inbox_store(base, registration)
        return Preflight(ReceiptState.READY, journal.pending(store, recipient))
    except SecretCorrupt:
        return Preflight(ReceiptState.CORRUPT)
    except Exception:  # No exception detail from the broker/store crosses this seam.
        return Preflight(ReceiptState.WAITING)


def recover(
    base: Path, registration: SessionRegistration | None, expected: ReceiptBinding
) -> ReceiptState:
    """Reconcile a trusted queue entry after losing the reply and return key."""
    try:
        store, _ = access._inbox_store(base, registration)
        return journal.recover(store, expected) or ReceiptState.ABSENT
    except SecretExists:
        return ReceiptState.CONFLICT
    except SecretCorrupt:
        return ReceiptState.CORRUPT
    except Exception:
        return ReceiptState.WAITING


def receive(
    base: Path,
    registration: SessionRegistration | None,
    expected: ReceiptBinding,
    *,
    verify: Callable[[], VerifiedRelease],
    return_key: ec.EllipticCurvePrivateKey,
    guard: Callable[[], None] | None = None,
) -> ReceiptState:
    """Recover first, then verify before HPKE. A retry never means overwrite."""
    try:
        store, sink = access._inbox_store(base, registration)
        previous = journal.recover(store, expected)
        if previous is not None:
            return previous
        try:
            release = verify()
        except Exception:
            return ReceiptState.INVALID
        # A verifier may block. Don't retain a stale unlock or a redactor for
        # a different session across that boundary.
        store, current = access._inbox_store(base, registration)
        if registration is None or current is not sink:
            return ReceiptState.WAITING
        try:
            if guard is not None:
                guard()
            value = _open(release, expected, return_key)
        except Exception:
            return ReceiptState.INVALID
        text = value.decode("utf-8", errors="replace")
        if not text.strip():
            # No redactor can register an empty spelling. Retrying a signed
            # release with the same bytes can never repair this payload.
            return ReceiptState.INVALID
        # HPKE may have yielded to a replacement session. Pin the §6 sink
        # through the local commit, never over verification or a broker call.
        with registration._inbox_redactor(base) as live:
            if live is not sink:
                return ReceiptState.WAITING
            # False can also mean already registered; never promote to env.
            sink.register_redaction(text)
            if text.strip() not in sink.redaction_values():
                return ReceiptState.WAITING
            return journal._save(store, expected, release.released, value, guard=guard)
    except SecretExists:
        return ReceiptState.CONFLICT
    except SecretCorrupt:
        return ReceiptState.CORRUPT
    except Exception:  # No traces, exception chains or partial results containing bytes.
        return ReceiptState.WAITING


async def publish_saved_async(
    base: Path,
    registration: SessionRegistration,
    expected: ReceiptBinding,
    *,
    publish: Callable[[bytes], Awaitable[VerifiedSaved]],
    guard: Callable[[], None],
) -> ReceiptState:
    """Never hold a store lock or carry an unlock over an asynchronous publication."""

    def proof_for_publication() -> bytes:
        store, _ = access._inbox_store(base, registration)
        return journal._for_publication(store, expected)

    try:
        proof = await asyncio.to_thread(proof_for_publication)
        if not proof:
            return ReceiptState.PUBLISHED
        try:
            ack = await publish(proof)
        except Exception:
            return ReceiptState.RETRY

        # Re-read the same durable proof and revalidate registration before
        # recording the ack. An interrupted await leaves publication pending.
        def checked(current: bytes) -> VerifiedSaved:
            if current != proof:
                raise ValueError("changed_release")
            return ack

        return await asyncio.to_thread(
            publish_saved, base, registration, expected, publish=checked, guard=guard
        )
    except SecretExists:
        return ReceiptState.CONFLICT
    except SecretCorrupt:
        return ReceiptState.CORRUPT
    except Exception:
        return ReceiptState.WAITING


def publish_saved(
    base: Path,
    registration: SessionRegistration | None,
    expected: ReceiptBinding,
    *,
    publish: Callable[[bytes], VerifiedSaved],
    guard: Callable[[], None] | None = None,
) -> ReceiptState:
    """Only for the pinned host publisher; transport failure leaves work queued.

    The exact signed release is input to Authority's saved operation. It must
    never be returned to the model, or confused with a successful use.
    """
    try:
        store, _ = access._inbox_store(base, registration)
        proof = journal._for_publication(store, expected)
        if proof:
            try:
                ack = publish(proof)
                if type(ack.release_digest) is not bytes or ack.release_digest != expected.release:
                    return ReceiptState.CONFLICT
            except Exception:
                return ReceiptState.RETRY
            store, sink = access._inbox_store(base, registration)
            if registration is None:
                return ReceiptState.WAITING
            # Match the save's lock order and pin the redactor through the
            # commit, not across the publication RPC.
            with registration._inbox_redactor(base) as live:
                if live is not sink:
                    return ReceiptState.WAITING
                journal._acknowledge(store, expected, guard=guard)
        return ReceiptState.PUBLISHED
    except SecretExists:
        return ReceiptState.CONFLICT
    except SecretCorrupt:
        return ReceiptState.CORRUPT
    except Exception:  # Do not expose broker or SQLite diagnostics.
        return ReceiptState.WAITING
