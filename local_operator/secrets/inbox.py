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
import os
import sqlite3
import struct
import time
import uuid
from dataclasses import dataclass
from enum import Enum

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from local_operator.secrets import audit
from local_operator.secrets.crypto import NONCE_BYTES, _hkdf, name_index
from local_operator.secrets.errors import SecretCorrupt, SecretExists
from local_operator.secrets.store import (
    _RECORD_COLUMNS,
    SecretStore,
    _enable_inbox_schema,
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


def rotate_receipts(db: sqlite3.Connection, old: bytes, new: bytes) -> None:
    """Preserve the journal under rekey; never initialize over a damaged seal."""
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
    store: SecretStore, binding: ReceiptBinding, released: bytes, value: bytes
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


def _acknowledge(store: SecretStore, binding: ReceiptBinding) -> None:
    """Only the authenticated publication path may retire the exact outbox entry."""
    with store._write_transaction() as db:
        ledger = _read(db, store._master_key)
        entry = ledger.get(binding.key)
        if entry is None or entry.binding != binding:
            raise SecretExists("inbox_release_conflict")
        if entry.released:
            _change(db, store, ledger, _Entry(binding, entry.record_id, b""))
