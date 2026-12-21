"""Local bookkeeping for independent copies; not a network or authorization API.

The sealed manifest lives in the same SQLite database as the ordinary agent
rows. It contains a permanent fixed-size tombstone per save, plus the signed
release only while publication of ``saved`` is outstanding. Binding its AEAD
to the latest receipt audit entry detects a missing or rolled-back manifest,
including after the operator has deleted the copy. As with the store audit,
this cannot defend against rollback of the entire database.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
import time
import uuid
from collections.abc import Callable
from dataclasses import astuple, dataclass, replace
from enum import Enum

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from local_operator.secrets import audit
from local_operator.secrets.crypto import NONCE_BYTES, _hkdf, name_index
from local_operator.secrets.errors import SecretCorrupt, SecretExists
from local_operator.secrets.store import (
    _CLAIM_SCHEMA_VERSION,
    _RECORD_COLUMNS,
    SecretStore,
    _enable_claim_schema,
    _enable_inbox_schema,
    _read_meta_int,
    _write_meta_blob,
)

_DOMAIN = b"local-operator/secret-store/inbox-receipts/v1"
_META = "inbox_receipts_v1"
_LAST_ANCHOR = (
    "SELECT hash FROM audit WHERE event IN ('inbox_save','inbox_ack') "
    "ORDER BY rowid DESC LIMIT 1"
)
# Three digests, store-generated UUID, length of optional outbox payload.
_HEADER = struct.Struct(">32s32s32s16sI")


@dataclass(frozen=True, repr=False)
class ReceiptBinding:
    """Host-only digests. Neither a grant nor a substitute for signed evidence."""

    recipient: bytes
    transfer: bytes
    release: bytes

    def __post_init__(self) -> None:
        for part in (self.recipient, self.transfer, self.release):
            if type(part) is not bytes or len(part) != 32:
                raise ValueError("invalid_receipt_binding")

    @property
    def key(self) -> tuple[bytes, bytes]:
        # Exclude release: a changed claim for the same transfer is a conflict,
        # not a second delivery. Never derive this from the value or a label.
        return self.recipient, self.transfer

    def _name(self) -> str:
        # Not a shell identifier, an option, or a reserved namespace. The
        # separator and hex alphabet cannot carry sender-controlled copy.
        return "inbox." + hashlib.sha256(_DOMAIN + b"/name" + b"".join(self.key)).hexdigest()


class ReceiptState(Enum):
    READY = "ready"
    ABSENT = "not_saved"
    RETRY = "publication_pending"
    PUBLISHED = "saved_published"
    SAVED = "saved"
    ALREADY_SAVED = "already_saved"
    DELETED = "deleted"
    CONFLICT = "conflict"
    INVALID = "invalid_release"
    CORRUPT = "corrupt_store"
    WAITING = "waiting_for_store"


@dataclass(frozen=True, repr=False)
class _Entry:
    binding: ReceiptBinding
    record_id: str
    # Empty only after the exact save has been acknowledged. No value, key,
    # or value fingerprint belongs in this journal, even when encrypted.
    released: bytes


_Ledger = dict[tuple[bytes, bytes], _Entry]


def _read(db: sqlite3.Connection, master: bytes) -> _Ledger:
    row = db.execute("SELECT v FROM meta WHERE k = ?", (_META,)).fetchone()
    last = db.execute(_LAST_ANCHOR).fetchone()
    if row is None and last is None:
        return {}
    if row is None or last is None or type(row[0]) is not bytes or type(last[0]) is not bytes:
        raise SecretCorrupt("invalid_receipt_ledger")
    try:
        raw = row[0]
        data = AESGCM(_hkdf(master, _DOMAIN)).decrypt(
            raw[:NONCE_BYTES], raw[NONCE_BYTES:], _DOMAIN + last[0]
        )
        ledger: _Ledger = {}
        offset = 0
        while offset < len(data):
            recipient, transfer, release, identity, length = _HEADER.unpack_from(data, offset)
            offset += _HEADER.size
            binding = ReceiptBinding(recipient, transfer, release)
            proof = data[offset : offset + length]
            if length != len(proof) or (proof and hashlib.sha256(proof).digest() != release):
                raise ValueError
            if binding.key in ledger:
                raise ValueError
            ledger[binding.key] = _Entry(binding, str(uuid.UUID(bytes=identity)), proof)
            offset += length
        if not ledger:
            raise ValueError
        return ledger
    except (InvalidTag, ValueError, struct.error):
        raise SecretCorrupt("invalid_receipt_ledger") from None


def _write(db: sqlite3.Connection, master: bytes, ledger: _Ledger, anchor: bytes) -> None:
    data = bytearray()
    for entry in ledger.values():
        data.extend(
            _HEADER.pack(
                *entry.binding.key,
                entry.binding.release,
                uuid.UUID(entry.record_id).bytes,
                len(entry.released),
            )
        )
        data.extend(entry.released)
    nonce = os.urandom(NONCE_BYTES)
    sealed = AESGCM(_hkdf(master, _DOMAIN)).encrypt(nonce, bytes(data), _DOMAIN + anchor)
    _enable_inbox_schema(db)
    _write_meta_blob(db, _META, nonce + sealed)


# A claim can be irrevocable before its HTTP reply is received. Keep only the
# retry material here, never in the Bridge DB or in a retrievable secret row.
# A separately domain-separated seal lets the receipt format stay unchanged.
# A pending screen occupies the same sealed, rotation-safe slot, before there
# is a claim key. Preserve the seven-field format: old readers will fail
# closed on a missing key, but can still re-seal the journal during rekey.
_SCREEN = b"inbox-screen-v1\0"
_SCREEN_ACK = b"inbox-screen-ack-v1\0"
_SCREEN_ACK_FIELDS = struct.Struct(">32sQ")  # context digest, exclusive Unix deadline
_CLAIMS = "inbox_claims_v1"
_CLAIM_DOMAIN = b"local-operator/secret-store/inbox-claims/v1"
_LAST_CLAIM_ANCHOR = "SELECT hash FROM audit WHERE event='inbox_claims' ORDER BY rowid DESC LIMIT 1"


@dataclass(frozen=True, repr=False)
class _Claim:
    recipient: bytes
    transfer: bytes
    message: bytes
    binding: bytes
    nonce: bytes
    key: bytes
    admit: bytes

    @property
    def index(self) -> tuple[bytes, bytes]:
        return self.recipient, self.transfer

    @property
    def screen_context(self) -> bytes | None:
        # Once the challenge is erased the complete record binding cannot be
        # recomputed until delivery. Keep a separate digest of the local route
        # and activation so a retry can check them BEFORE another allow POST.
        if not self.key and not self.nonce and self.admit.startswith(_SCREEN_ACK):
            payload = self.admit[len(_SCREEN_ACK) :]
            if len(payload) not in (32, _SCREEN_ACK_FIELDS.size):
                raise SecretCorrupt("invalid_screen_ack")
            return payload[:32]
        return None

    @property
    def screen_expires_at(self) -> int | None:
        # A legacy context-only ACK may recover an already admitted delivery,
        # but cannot establish freshness for another write. Never reset its TTL.
        if self.screen_context is None:
            return None
        payload = self.admit[len(_SCREEN_ACK) :]
        if len(payload) == 32:
            return None
        return _SCREEN_ACK_FIELDS.unpack(payload)[1]

    @property
    def witness(self) -> bytes | None:
        if self.screen_context is not None:
            return b""
        if not self.key and not self.nonce and self.admit.startswith(_SCREEN):
            # Empty payload means the exact return was acknowledged.
            return self.admit[len(_SCREEN) :]
        return None


_Claims = dict[tuple[bytes, bytes], _Claim]


def _claims(db: sqlite3.Connection, master: bytes) -> _Claims:
    row = db.execute("SELECT v FROM meta WHERE k = ?", (_CLAIMS,)).fetchone()
    last = db.execute(_LAST_CLAIM_ANCHOR).fetchone()
    # Only a store that never reserved a return key can have an empty queue.
    # A missing or stale seal must not authorize another irrevocable claim.
    if (
        row is None
        and last is None
        and _read_meta_int(db, "schema_version", 1) < _CLAIM_SCHEMA_VERSION
    ):
        return {}
    if row is None or last is None or type(row[0]) is not bytes or type(last[0]) is not bytes:
        raise SecretCorrupt("invalid_inbox_claims")
    try:
        raw = row[0]
        data = AESGCM(_hkdf(master, _CLAIM_DOMAIN)).decrypt(
            raw[:NONCE_BYTES], raw[NONCE_BYTES:], _CLAIM_DOMAIN + last[0]
        )
        claims: _Claims = {}
        for fields in json.loads(data):
            claim = _Claim(*(bytes.fromhex(f) for f in fields))
            if claim.index in claims:
                raise ValueError
            claims[claim.index] = claim
        if not claims:
            raise ValueError
        return claims
    except (InvalidTag, ValueError, TypeError):
        raise SecretCorrupt("invalid_inbox_claims") from None


def _write_claims(db: sqlite3.Connection, master: bytes, claims: _Claims) -> None:
    data = json.dumps([[f.hex() for f in astuple(c)] for c in claims.values()]).encode()
    nonce = os.urandom(NONCE_BYTES)
    # Witness every version (including a re-seal), without logging a route,
    # claim identifier, receipt, or fingerprint of the return key.
    anchor = audit.append(db, event="inbox_claims", ts=time.time(), outcome="ok", pid=os.getpid())
    sealed = AESGCM(_hkdf(master, _CLAIM_DOMAIN)).encrypt(nonce, data, _CLAIM_DOMAIN + anchor)
    _enable_claim_schema(db)
    _write_meta_blob(db, _CLAIMS, nonce + sealed)


def _screen_entry(store: SecretStore, index: tuple[bytes, bytes]) -> _Claim | None:
    with store._write_transaction() as db:
        return _claims(db, store._master_key).get(index)


def _stage_screen(
    store: SecretStore,
    index: tuple[bytes, bytes],
    message: bytes,
    binding: bytes,
    witness: bytes,
    guard: Callable[[], None],
) -> _Claim:
    """Durably bind the exact signed return before its first network attempt."""
    if not witness:
        raise ValueError("missing_witness")
    candidate = _Claim(*index, message, binding, b"", b"", _SCREEN + witness)
    with store._write_transaction() as db:
        master = store._master_key
        claims = _claims(db, master)
        if candidate == claims.get(index):
            return candidate
        ledger = _read(db, master)
        if index in claims or index in ledger or any(c.message == message for c in claims.values()):
            raise SecretExists("inbox_route_conflict")
        _recover(db, store, ledger, ReceiptBinding(*index, bytes(32)))
        claims[index] = candidate
        _write_claims(db, master, claims)
        guard()
        return candidate


def _ack_screen(
    store: SecretStore,
    pending: _Claim,
    context: bytes,
    expires_at: int,
    guard: Callable[[], None],
) -> None:
    if len(context) != 32 or type(expires_at) is not int or not 0 < expires_at < 2**53:
        raise ValueError("invalid_screen_ack")
    ack = _SCREEN_ACK + _SCREEN_ACK_FIELDS.pack(context, expires_at)
    with store._write_transaction() as db:
        claims = _claims(db, store._master_key)
        if not pending.witness or claims.get(pending.index) != pending:
            raise SecretExists("inbox_route_conflict")
        claims[pending.index] = replace(pending, admit=ack)
        _write_claims(db, store._master_key, claims)
        guard()


def _enqueue(
    store: SecretStore, candidate: _Claim, *, guard: Callable[[], None]
) -> _Claim | ReceiptBinding:
    """First writer pins the return key. The connector owns the durable feed ref."""
    with store._write_transaction() as db:
        master = store._master_key
        ledger = _read(db, master)
        claims = _claims(db, master)
        # A local name conflict is already knowable before Authority's
        # irrevocable claim. _save rechecks under the insert transaction.
        if candidate.index not in ledger:
            _recover(db, store, ledger, ReceiptBinding(*candidate.index, bytes(32)))
        previous = claims.get(candidate.index)
        if previous is not None:
            if previous.message != candidate.message or previous.binding != candidate.binding:
                raise SecretExists("inbox_route_conflict")
            if entry := ledger.get(candidate.index):
                return entry.binding
            if previous.witness == b"":
                # Only the acknowledged stage may transition to a claim. The
                # receiver has reverified the admission against its binding.
                claims[candidate.index] = candidate
                _write_claims(db, master, claims)
                guard()
                return candidate
            if not previous.key:
                raise SecretCorrupt("missing_inbox_receipt")
            return previous
        if candidate.index in ledger or any(
            c.message == candidate.message for c in claims.values()
        ):
            raise SecretExists("inbox_route_conflict")
        claims[candidate.index] = candidate
        _write_claims(db, master, claims)
        guard()
        return candidate


def rotate_receipts(db: sqlite3.Connection, old: bytes, new: bytes) -> None:
    """Preserve the journal under rekey; never initialize over a damaged seal."""
    try:
        claims = _claims(db, old)
    except SecretCorrupt:
        # As with damaged receipts, never replace a corrupt claim queue with
        # an empty one or prevent emergency rekey of healthy records.
        claims = {}
    if claims:
        _write_claims(db, new, claims)
    try:
        ledger = _read(db, old)
    except SecretCorrupt:
        # As for damaged secret rows, leave the unreadable ciphertext in
        # place (inbox stays closed); it must not prevent emergency rotation.
        return
    if ledger:
        anchor = db.execute(_LAST_ANCHOR).fetchone()[0]
        _write(db, new, ledger, anchor)


def _change(db: sqlite3.Connection, store: SecretStore, ledger: _Ledger, entry: _Entry) -> None:
    ledger[entry.binding.key] = entry
    anchor = audit.append(
        db,
        event="inbox_save" if entry.released else "inbox_ack",
        ts=time.time(),
        outcome="ok",
        secret_id=entry.record_id,
        pid=os.getpid(),
    )
    _write(db, store._master_key, ledger, anchor)


def _recover(
    db: sqlite3.Connection, store: SecretStore, ledger: _Ledger, binding: ReceiptBinding
) -> ReceiptState | None:
    entry = ledger.get(binding.key)
    if entry is None:
        if db.execute(
            "SELECT 1 FROM secrets WHERE name_index = ?",
            (name_index(store._master_key, binding._name()),),
        ).fetchone():
            raise SecretExists("inbox_name_collision")
        return None
    if entry.binding != binding:
        raise SecretExists("inbox_release_conflict")
    # Recover by authenticated record identity, not merely by a name which
    # might have been reused after local deletion. Never recreate a lost row.
    row = db.execute(
        f"SELECT {_RECORD_COLUMNS} FROM secrets WHERE id = ?", (entry.record_id,)
    ).fetchone()
    if row is None:
        if db.execute(
            "SELECT 1 FROM audit WHERE event = 'delete' AND secret_id = ? AND outcome = 'ok'",
            (entry.record_id,),
        ).fetchone():
            return ReceiptState.DELETED
        raise SecretCorrupt("missing_inbox_copy")
    record, _ = store._decode(row)
    if record.name != binding._name() or record.kind != "string":
        raise SecretCorrupt("invalid_inbox_copy")
    return ReceiptState.ALREADY_SAVED


def recover(store: SecretStore, binding: ReceiptBinding) -> ReceiptState | None:
    with store._write_transaction() as db:
        return _recover(db, store, _read(db, store._master_key), binding)


def _save(
    store: SecretStore,
    binding: ReceiptBinding,
    released: bytes,
    value: bytes,
    *,
    guard: Callable[[], None] | None,
) -> ReceiptState:
    """Called only after signature verification, HPKE open and local redaction."""
    if not released or hashlib.sha256(released).digest() != binding.release:
        raise ValueError("invalid_release")
    with store._write_transaction() as db:
        ledger = _read(db, store._master_key)
        # Preflight cannot exclude a competing importer. Decide under the
        # writer lock, and keep the insert, its audit and the outbox atomic.
        prior = _recover(db, store, ledger, binding)
        if prior is not None:
            return prior
        record = store._insert(binding._name(), value, description="", role="agent", transaction=db)
        _change(db, store, ledger, _Entry(binding, record.record_id, released))
        claims = _claims(db, store._master_key)
        if claim := claims.get(binding.key):
            # The receipt is now the recovery witness. Retire the return key in
            # the same commit, even if the caller never sees this result.
            claims[binding.key] = replace(claim, key=b"", nonce=b"", admit=b"")
            _write_claims(db, store._master_key, claims)
        # BEGIN IMMEDIATE may have waited behind another writer. Check last,
        # so withdrawal rolls back the copy, audit, outbox and key retirement.
        if guard is not None:
            guard()
    return ReceiptState.SAVED


def pending(store: SecretStore, recipient: bytes) -> tuple[ReceiptBinding, ...]:
    """List only work references, never the signed material needed to submit it."""
    with store._write_transaction() as db:
        ledger = _read(db, store._master_key)
        return tuple(
            e.binding for e in ledger.values() if e.released and e.binding.recipient == recipient
        )


def _for_publication(store: SecretStore, binding: ReceiptBinding) -> bytes:
    """Host-to-host only; don't hold the SQL writer lock over the network."""
    with store._write_transaction() as db:
        ledger = _read(db, store._master_key)
        if _recover(db, store, ledger, binding) is None:
            raise SecretExists("inbox_release_conflict")
        return ledger[binding.key].released


def _acknowledge(
    store: SecretStore, binding: ReceiptBinding, *, guard: Callable[[], None] | None
) -> None:
    """Only the authenticated publication path may retire the exact outbox entry."""
    with store._write_transaction() as db:
        ledger = _read(db, store._master_key)
        entry = ledger.get(binding.key)
        if entry is None or entry.binding != binding:
            raise SecretExists("inbox_release_conflict")
        if entry.released:
            _change(db, store, ledger, _Entry(binding, entry.record_id, b""))
            if guard is not None:
                guard()
