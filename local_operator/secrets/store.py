"""The SQLite-backed secret store (design §4).

SQLite in WAL mode rather than one file per secret, and the reason is measured
rather than stylistic: the operator runs ~10 lop sessions at once, so the store
needs a concurrency protocol, and SQLite already has one that works. The design
spike put 10 concurrent readers doing 60 decrypts each against a live writer at
21 ms with zero errors; per-file storage would have meant inventing a lock
protocol here. ``tests/unit/secrets/test_concurrency.py`` re-runs that shape.

Names and descriptions are stored ENCRYPTED, not just values. A store listing
``MINERVA_PROD_DB_PASSWORD`` in the clear tells an attacker where to go next,
so the only plaintext-searchable column is the blind index — an HMAC of the
normalised name under a key derived from the master key. That is why ``list``
needs the key: enumerating which secrets exist is itself privileged.

This module knows nothing about *how* the master key was obtained. It is handed
one. That is the seam the broker PR slides into: today
:func:`local_operator.secrets.access.open_store` reads the key file directly,
and it will instead ask the broker, with this layer unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from local_operator.secrets import audit
from local_operator.secrets.crypto import (
    RECORD_FORMAT_VERSION,
    RecordMetadata,
    key_fingerprint,
    name_index,
    open_record,
    seal,
    validate_name,
    value_fingerprint,
)
from local_operator.secrets.errors import (
    IncompatibleStore,
    InvalidSecretName,
    SecretChanged,
    SecretCorrupt,
    SecretExists,
    SecretNotFound,
    SecretStoreError,
    StaleKeyEpoch,
)
from local_operator.secrets.inspect import InspectReport, inspect_bytes
from local_operator.secrets.keys import (
    FILE_MODE,
    check_mode,
    ensure_secrets_dir,
    replace_master_key,
    store_path,
)

#: Layout version of the tables themselves. A runtime that finds a HIGHER value
#: refuses to write and refuses to read records whose format it does not know
#: (§13): version skew is routine here because the operator updates the runtime
#: while sessions are live, and a downward migration would be unrecoverable.
# Promote only on first use, in the same transaction as the new seal.
# A v2 rotator knows about receipts, but not the pending claim return keys.
_BASE_SCHEMA_VERSION = 1
_RECEIPT_SCHEMA_VERSION = 2
_CLAIM_SCHEMA_VERSION = 3
SCHEMA_VERSION = _CLAIM_SCHEMA_VERSION

#: Valid values of the ``kind`` column. ``file`` marks a secret whose plaintext
#: is a file's contents — materialised to a private temporary path for the
#: duration of one command by ``lop secret file`` (design §7).
#:
#: Deliberately NOT extended with a provider/agent marker: ``kind`` is bound
#: into the record's authenticated data (``crypto.py`` AAD), so a new value is a
#: new format for every writer that must produce it, while provenance is already
#: unambiguous from the NAME (see :data:`PROVIDER_SECRET_PREFIX`). ``kind`` stays
#: about the SHAPE of the plaintext, which is what ``lop secret file`` acts on.
KINDS = ("string", "file")

#: Reserved name prefix for rows a PROVIDER owns (a built-in API key the harness
#: manages), as opposed to a secret the operator or an agent stored.
#:
#: Why a naming rule rather than a schema column: ``name_index`` is UNIQUE, so at
#: most one row exists per name, and two disjoint name-sets therefore cannot
#: shadow each other. EVERY agent-class verb refuses the prefix and every
#: provider-class verb requires it (:func:`_validate_role` applies to set, update,
#: get, describe and delete alike), so "an agent secret can hold a provider name"
#: is structurally impossible rather than merely discouraged — and, equally, an
#: agent surface cannot inspect or DESTROY a provider row it could not have made.
#: The boundary matters because a shadowed provider key would silently
#: authenticate against an attacker-supplied value.
PROVIDER_SECRET_PREFIX = "LOP_PROVIDER_"

#: Valid values of the ``role`` parameter on the store's write and value-read
#: verbs. Not stored: the name prefix IS the provenance (see above), so this
#: carries a caller's CLAIM about which namespace it is writing into and is
#: checked against the name before anything is sealed.
ROLES = ("agent", "provider", "delegation")

#: Reserved name prefix for the Radient Vault DELEGATION SEED: the Ed25519 private
#: key that lets this machine's agent prove a person granted it access to vaults
#: (``local_operator/vault_agent``; agent-server ``docs/VAULT.md`` §4, "keeps the
#: private key ... in the harness's local encrypted secret store, in a namespace
#: no agent-class read can reach").
#:
#: Same mechanism as :data:`PROVIDER_SECRET_PREFIX`, and for a sharper reason: a
#: model that could read this seed could sign agent proofs from anywhere for as
#: long as the grant lives. So EVERY agent-class and provider-class verb refuses
#: the prefix, and a delegation-class verb refuses every name outside it.
#:
#: WHAT THIS STOPS, AND WHAT IT DOES NOT. It stops the well-behaved verbs:
#: ``lop secret get`` and the ``secret`` tool are agent-class, and the list,
#: mesh-offer and MCP-adoption surfaces filter the prefix. It is NOT isolation.
#: The role is a caller CLAIM made inside the operator's own user boundary: a
#: same-uid process (the model's shell included) can read ``master.key`` in
#: keyfile mode or claim ``role="delegation"`` to the broker. The response to a
#: suspected compromise is revoking the grant in the console (Agent access).
DELEGATION_SECRET_PREFIX = "LOP_VAULT_DELEGATION_"

#: Descriptions are operator-written labels shown by ``list``; the ceiling only
#: has to keep a pathological paste from bloating every record.
MAX_DESCRIPTION_LENGTH = 1024

#: ``meta`` key holding the fingerprint of the master key the store is sealed
#: under. This is the store's KEY EPOCH, and it exists because ``BEGIN
#: IMMEDIATE`` serialises statements but not key epochs: a session that loaded
#: the key before a rotation would otherwise commit a record sealed under the
#: old key and indexed under the old index key, unreachable and undecryptable
#: forever, while reporting success. Every write compares its own key against
#: this row inside its own transaction and fails closed on a mismatch.
#:
#: Absent on a store created before this row existed. That case is treated as
#: "epoch unknown", not as a mismatch, and the next write backfills it —
#: refusing to write to a pre-existing store would be a worse failure than the
#: race this guards.
KEY_FINGERPRINT_KEY = "key_fingerprint"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v BLOB);
CREATE TABLE IF NOT EXISTS secrets(
  id             TEXT PRIMARY KEY,
  name_index     BLOB NOT NULL UNIQUE,
  key_generation INTEGER NOT NULL,
  format_version INTEGER NOT NULL,
  nonce          BLOB NOT NULL,
  ciphertext     BLOB NOT NULL,
  kind           TEXT NOT NULL,
  created_at     REAL NOT NULL,
  updated_at     REAL NOT NULL,
  last_used_at   REAL
);
CREATE TABLE IF NOT EXISTS audit(
  ts REAL NOT NULL, event TEXT NOT NULL, secret_id TEXT,
  session_id TEXT, pid INTEGER, exe TEXT, outcome TEXT,
  prev_hash BLOB, hash BLOB
);
"""

_RECORD_COLUMNS = (
    "id, name_index, key_generation, format_version, nonce, ciphertext, kind,"
    " created_at, updated_at, last_used_at"
)


def provider_secret_name(env_key: str) -> str:
    """The store name a PROVIDER-owned row for ``env_key`` lives under.

    Pure, so both the writers (a login persisting an API key) and the readers
    (a resolution leg looking one up) derive the identical name and cannot
    disagree about where a provider key lives.
    """
    key = env_key.strip()
    if not key:
        raise InvalidSecretName("a provider secret name needs a non-empty env key")
    return PROVIDER_SECRET_PREFIX + key


def is_provider_secret_name(name: str) -> bool:
    """Whether ``name`` is in the provider-owned namespace.

    The ONE predicate for the rule: every check (writes, reads, the display
    class ``list`` prints) calls this rather than spelling the prefix again, so
    a change to the reserved prefix cannot leave one surface behind.
    """
    return name.strip().startswith(PROVIDER_SECRET_PREFIX)


def is_delegation_secret_name(name: str) -> bool:
    """Whether ``name`` is in the Vault delegation-seed namespace.

    The ONE predicate for :data:`DELEGATION_SECRET_PREFIX`, for the reason
    :func:`is_provider_secret_name` is the one predicate for its prefix.
    """
    return name.strip().startswith(DELEGATION_SECRET_PREFIX)


def is_reserved_secret_name(name: str) -> bool:
    """Whether ``name`` is any harness-owned row an agent surface must not see.

    For FILTERS (the ``secret`` tool's list, mesh credential offers, MCP env
    adoption): a name an agent or a peer is never shown is a name it cannot name
    back into a verb. The verbs themselves are guarded by :func:`_validate_role`.
    """
    return is_provider_secret_name(name) or is_delegation_secret_name(name)


def secret_class(name: str) -> str:
    """A human-facing class for ``name``, for DISPLAY only — never stored.

    Derived from the name rather than read from a column so the two can never
    disagree: the record's stored ``kind`` says what SHAPE the plaintext is
    (``string``/``file``) and is authenticated data that predates this rule,
    so provenance lives in the name alone (design §3).
    """
    if is_provider_secret_name(name):
        return "provider"
    if is_delegation_secret_name(name):
        return "delegation"
    return "secret"


def _validate_role(name: str, role: str) -> None:
    """Refuse a write, a value read, a metadata read or a delete whose name does
    not match its namespace.

    Called on the CANONICAL name (after :func:`crypto.validate_name`), so a name
    with leading whitespace cannot slip past the prefix test and then be
    normalised into the reserved namespace. "Refuse" covers every verb that can
    touch a record: the boundary is only a boundary if it holds on the WRITE of a
    value, the READ of one, the read of a row's METADATA, and the irreversible
    DELETE of it.
    """
    if role not in ROLES:
        raise InvalidSecretName(f"role must be one of {', '.join(ROLES)}; got {role!r}.")
    if role == "delegation" or is_delegation_secret_name(name):
        # THE DELEGATION NAMESPACE IS CLOSED IN BOTH DIRECTIONS: only a
        # delegation-class caller may touch it, and that caller may touch
        # nothing else (so a bug in the vault code cannot read a provider key or
        # an agent secret through its elevated role either).
        if role != "delegation" or not is_delegation_secret_name(name):
            raise InvalidSecretName(
                f"The {DELEGATION_SECRET_PREFIX} prefix is reserved for the Radient Vault "
                f"delegation key, which only `lop vault` may create, read, describe or "
                f"delete; name {name!r} is not allowed here."
            )
        return
    reserved = is_provider_secret_name(name)
    if role == "provider" and not reserved:
        raise InvalidSecretName(
            f"A provider secret must be named {PROVIDER_SECRET_PREFIX}<ENV_KEY> "
            f"(use `provider_secret_name`); got {name!r}."
        )
    if role == "agent" and reserved:
        raise InvalidSecretName(
            f"The {PROVIDER_SECRET_PREFIX} prefix is reserved for provider-owned rows, and "
            f"agent surfaces may not create, read, describe or delete one; name "
            f"{name!r} is not allowed here."
        )


@dataclass(frozen=True)
class SecretRecord:
    """A decrypted record, minus the value.

    Returned by ``list`` and ``describe``. The value is a separate call
    precisely so that no listing path can print one by accident: there is no
    field here to print.
    """

    record_id: str
    name: str
    description: str
    kind: str
    key_generation: int
    created_at: float
    updated_at: float
    last_used_at: float | None
    origin: dict[str, Any] | None = None


@dataclass(frozen=True, repr=False)
class SecretRevision:
    """Host-only CAS pin; the random record nonce changes on every reseal."""

    path: Path
    record_id: str
    key_generation: int
    nonce: bytes
    kind: str


@dataclass(frozen=True)
class SecretDeleteTarget:
    """Host-held identity of one approved record version, never its value."""

    name: str
    record_id: str
    nonce: bytes


def _connect(path: Path) -> sqlite3.Connection:
    """Open the database with the pragmas this store depends on.

    ``journal_mode=WAL`` is what lets ~10 sessions read while one writes.
    ``synchronous=FULL`` because this store is small and written rarely, so
    durability is worth more than write throughput — a secret that reports
    "stored" and is gone after a power cut is the worst outcome available.
    ``busy_timeout`` covers the brief writer-lock contention concurrent
    sessions do still produce; without it a racing writer gets an immediate
    ``database is locked`` instead of waiting the few milliseconds needed.

    ``isolation_level=None`` turns off the driver's implicit transaction
    management so the explicit ``BEGIN IMMEDIATE`` blocks below mean what they
    say — sqlite3's default would otherwise open its own transaction on the
    first DML statement and leave the read that preceded it outside.
    """
    connection = sqlite3.connect(path, timeout=10.0, isolation_level=None)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA busy_timeout=10000")
    return connection


def _enable_inbox_schema(connection: sqlite3.Connection) -> None:
    """Fence legacy rotators in the transaction that first seals a receipt."""
    if _read_meta_int(connection, "schema_version", _BASE_SCHEMA_VERSION) != _BASE_SCHEMA_VERSION:
        return
    _write_meta_int(connection, "schema_version", _RECEIPT_SCHEMA_VERSION)
    # _open checks the version BEFORE taking the writer lock. An old rotate
    # may already be past that check when we promote. Require the journal's
    # rotation step before advancing the generation, even with no secret rows
    # left. RAISE(ABORT) lets the old writer roll back its whole transaction.
    # v1 always uses INSERT ... ON CONFLICT, even on re-initialization. Guard
    # the insert so a missing generation row cannot defeat the fence, and a
    # late initializer cannot reset the schema. executescript would COMMIT.
    connection.execute(
        "CREATE TRIGGER inbox_rotation_guard BEFORE INSERT ON meta "
        "WHEN (NEW.k = 'key_generation' AND NEW.v IS NOT "
        "    (SELECT v FROM meta WHERE k = 'inbox_rotation')) "
        "OR (NEW.k = 'schema_version' AND CAST(NEW.v AS INTEGER) = 1) "
        "BEGIN SELECT RAISE(ABORT, 'inbox receipts require a newer runtime'); END"
    )


def _enable_claim_schema(connection: sqlite3.Connection) -> None:
    _enable_inbox_schema(connection)
    if (
        _read_meta_int(connection, "schema_version", _BASE_SCHEMA_VERSION)
        != _RECEIPT_SCHEMA_VERSION
    ):
        return
    _write_meta_int(connection, "schema_version", _CLAIM_SCHEMA_VERSION)
    # A v2 connection already past _open can satisfy the receipt fence. Require
    # a distinct generation witness even when the first claim has no copy yet.
    connection.execute(
        "CREATE TRIGGER inbox_claim_rotation_guard BEFORE INSERT ON meta "
        "WHEN (NEW.k = 'key_generation' AND NEW.v IS NOT "
        "    (SELECT v FROM meta WHERE k = 'inbox_claim_rotation')) "
        "OR (NEW.k = 'schema_version' AND CAST(NEW.v AS INTEGER) < 3) "
        "BEGIN SELECT RAISE(ABORT, 'inbox claims require a newer runtime'); END"
    )


def _read_meta_int(connection: sqlite3.Connection, key: str, default: int) -> int:
    """Read an integer ``meta`` row, refusing a corrupted one cleanly.

    The conversion is guarded because ``meta.v`` is a BLOB column that SQLite
    will happily hold TEXT or NULL in: a hand-corrupted row made ``bytes()`` or
    ``int()`` raise something that is not a :class:`SecretStoreError`, which
    escaped the CLI's one-line error contract and printed a 29-line traceback
    into a command routinely run inside ``$( )``. The value is unusable either
    way; the only question is whether the operator gets a sentence or a stack.
    """
    row = connection.execute("SELECT v FROM meta WHERE k = ?", (key,)).fetchone()
    if row is None or row[0] is None:
        return default
    try:
        return int(bytes(row[0]).decode("ascii"))
    except (TypeError, ValueError, UnicodeDecodeError) as exc:
        raise IncompatibleStore(
            f"This secret store's {key!r} metadata is not a number ({row[0]!r}). "
            "The store's metadata is damaged; it cannot be read safely."
        ) from exc


def _read_meta_blob(connection: sqlite3.Connection, key: str) -> bytes | None:
    row = connection.execute("SELECT v FROM meta WHERE k = ?", (key,)).fetchone()
    if row is None or row[0] is None:
        return None
    return bytes(row[0])


def _write_meta_blob(connection: sqlite3.Connection, key: str, value: bytes) -> None:
    connection.execute(
        "INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
        (key, value),
    )


def _write_meta_int(connection: sqlite3.Connection, key: str, value: int) -> None:
    connection.execute(
        "INSERT INTO meta(k, v) VALUES(?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
        (key, str(value).encode("ascii")),
    )


#: Columns that make up a credential's content. ``last_used_at`` is left out on
#: purpose: every :meth:`SecretStore.get` commits a read-touch update to it (and
#: an audit row), so including it would make a read look like a write.
_CREDENTIAL_STAMP_SQL = (
    "SELECT id, name_index, key_generation, format_version, nonce, ciphertext, kind,"
    " created_at, updated_at FROM secrets ORDER BY id"
)


def credential_content_stamp(path: Path) -> tuple[str, tuple[int, int] | None] | None:
    """Cheap fingerprint of the credential rows a cache needs to notice changing.

    Filesystem stamps cannot answer this store's write question. The store runs
    in WAL mode, where the database header's change counter (offset 24) is a
    rollback-journal field that never moves on commit, and a retrieval commits
    its own ``last_used_at``/audit writes, so mtimes move on reads as well as
    writes. Instead this hashes the credential rows themselves — ids, sealed
    payloads and metadata, nothing decrypted, nothing named returned — with
    ``last_used_at`` and the audit table excluded, so storing, updating,
    deleting or rotating a secret moves the digest while a read-touch does not.

    The main file is read ``immutable`` so the probe creates no ``-wal``/``-shm``
    sidecars in the secrets directory. A commit that is still only in a live
    writer's WAL is invisible to that read, so the ``-wal`` sidecar's stat is
    folded in: it moves on every commit (append or reset) and differs again when
    the file checkpoints and disappears.

    Returns ``None`` when no store exists. Raises on an unreadable or damaged
    file; callers treat any exception as "state unknown" and re-resolve.
    """
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    connection = sqlite3.connect(path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        for row in connection.execute(_CREDENTIAL_STAMP_SQL):
            for value in row:
                if isinstance(value, (bytes, bytearray, memoryview)):
                    blob = bytes(value)
                elif value is None:
                    blob = b"\x00none"
                else:
                    blob = repr(value).encode("utf-8", "surrogatepass")
                digest.update(len(blob).to_bytes(8, "big"))
                digest.update(blob)
    finally:
        connection.close()
    wal = path.with_name(path.name + "-wal")
    try:
        wal_stat = wal.stat()
        wal_marker: tuple[int, int] | None = (wal_stat.st_mtime_ns, wal_stat.st_size)
    except OSError:
        wal_marker = None
    return (digest.hexdigest(), wal_marker)


#: Bounds for the mesh-copy ``origin`` marker. Small on purpose: it names a
#: source (a device, a key, a generation), never material, and the copy engine
#: is its only writer. Bounding here as well as at the writer keeps a
#: pathological marker from bloating every enumeration of the store.
_ORIGIN_MAX_FIELDS = 16
_ORIGIN_MAX_VALUE = 512

#: The sentinel :meth:`SecretStore.update` uses for "keep the marker the record
#: already carries" — distinct from an explicit ``None``, which CLEARS it.
_ORIGIN_KEEP = object()


def _validate_origin(origin: Any) -> dict[str, Any] | None:
    """The bounded marker to seal, or ``None``. Refuses anything else loudly.

    Refusing (rather than dropping) because this is a WRITE path: a caller that
    tried to store provenance of a shape the store cannot bound has a bug that
    would otherwise surface much later as a missing wipe.
    """
    if origin is None:
        return None
    if not isinstance(origin, dict) or len(origin) > _ORIGIN_MAX_FIELDS:
        raise SecretStoreError(
            "the origin marker must be a small object (at most "
            f"{_ORIGIN_MAX_FIELDS} fields) or absent"
        )
    bounded: dict[str, Any] = {}
    for key, value in origin.items():
        if not isinstance(key, str) or not key or len(key) > 64:
            raise SecretStoreError("origin keys are short strings")
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            # Strings, integers and floats: the JSON primitives the marker is
            # made of (timestamps are floats — the class-4 marker carries one).
            # A nested object would need a bound this store does not want, so
            # it is refused LOUDLY rather than stored unbounded.
            raise SecretStoreError("origin values are strings, integers or floats")
        if isinstance(value, str) and len(value) > _ORIGIN_MAX_VALUE:
            raise SecretStoreError("an origin value is longer than this store carries")
        bounded[key] = value
    return bounded


def _payload(
    name: str,
    description: str,
    value: bytes,
    origin: dict[str, Any] | None = None,
) -> bytes:
    """The plaintext sealed inside the ciphertext.

    JSON with the value hex-encoded rather than raw bytes: a value may be
    arbitrary binary (a service-account key, a DER certificate) and JSON cannot
    carry those. Hex over base64 only because it round-trips with no padding
    mode to get wrong; the 2x size cost is paid on a store measured in
    kilobytes.

    The name is in here as well as in the blind index because the index is
    one-way — this is the only copy of the label that can be read back for
    ``list``, and being inside the AEAD is what authenticates it.

    ``origin`` (the mesh-copy marker) is an ADDITIVE field: absent on every
    locally-created record, and a runtime old enough to predate the copy slice
    simply ignores it on read. The one accepted loss is that such a runtime's
    ``update``/``rotate`` would re-seal without it — accepted because that
    runtime also cannot create a mesh copy, and clearing a marker it could
    never have written is the safe direction (the row reads as local again).
    """
    body: dict[str, Any] = {
        "name": name,
        "description": description,
        "value": value.hex(),
    }
    if origin is not None:
        body["origin"] = origin
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def recorded_key_fingerprint(base: Path | None = None) -> bytes | None:
    """The fingerprint of the key the store on disk is currently sealed under.

    Read without a key, because the caller of this function is deciding WHICH
    key to use — it is how an interrupted rotation is detected and completed
    (see :func:`local_operator.secrets.access.resolve_master_key`). Returns
    ``None`` when there is no store, no fingerprint row (a store predating the
    row), or a damaged one: every one of those means "cannot tell", and the
    caller falls back to the installed key rather than guessing.
    """
    path = store_path(base)
    if not path.exists():
        return None
    try:
        with closing(_connect(path)) as connection:
            return _read_meta_blob(connection, KEY_FINGERPRINT_KEY)
    except sqlite3.DatabaseError:
        return None


def install_master_key_if_current(key: bytes, base: Path | None = None) -> bool:
    """Install ``key`` as ``master.key`` ONLY if the store is still sealed under it.

    A compare-and-swap, and the reason it exists is that installing
    unconditionally destroys the store. ``rotate`` is stage → COMMIT → install,
    and the epoch guard inside the re-seal transaction serialises the COMMITs —
    but it said nothing about the installs that follow them, which ran outside
    any transaction. So a rotator that committed EARLIER could install its now
    superseded key LATER::

        A: COMMIT  -> db sealed under Ka
        B: COMMIT  -> db sealed under Kb   (legitimate; B adopted Ka first)
        B: install Kb, discard staged Kb   (correct)
        A: install Ka, discard staged Ka   (last writer wins -- Ka is STALE)

    Final state: the database needs Kb, ``master.key`` holds Ka, and both staged
    copies are gone, so Kb exists NOWHERE. Every secret is unrecoverable and
    both processes exit 0 printing ``rotated N secret(s)``. Reproduced
    deterministically 3/3 with two real ``lop secret rotate`` processes and no
    crash anywhere, and 7/8 from ordinary contention between four of them.
    :func:`local_operator.secrets.access.resolve_master_key` cannot repair it:
    it adopts a STAGED key matching the database, and the matching one was
    legitimately discarded by the rotation that installed it.

    **The fix is to make commit-and-install atomic with respect to other
    rotators by putting the install under the database's OWN write lock.**
    ``BEGIN IMMEDIATE`` here takes the same lock the re-seal transaction takes,
    so an install and a competing COMMIT cannot interleave: either this call
    finishes first and the competitor's later COMMIT+install lands on top of it,
    or the competitor commits first and the fingerprint read below no longer
    matches, and this install is REFUSED instead of clobbering.

    Chosen over an exclusive rotation lock held across commit and install, for
    three reasons. It adds no new lock primitive, so there is no second lock to
    order against SQLite's and therefore no deadlock to reason about. It is not
    an ``flock``, so it cannot reproduce #401 — a thread parked in ``flock()``
    blocks a sibling's ``close()`` of that descriptor on macOS, whereas SQLite
    contention is bounded by ``busy_timeout`` and raises rather than hangs. And
    it fails CLOSED by construction: a lock that cannot be taken tempts a
    degrade-to-unlocked path, which here would be exactly the unguarded install
    that loses the store.

    Ordinary writes are NOT serialised behind rotation by this. They already
    contend for the same write lock for their own transactions; this adds one
    short read-only transaction per rotation, not a lock that spans one.

    **The install stays AFTER the COMMIT and is deliberately not folded into the
    re-seal transaction.** Writing ``master.key`` before that COMMIT would leave
    a crash window where the database is still under the OLD key while the new
    one is installed and the old one is gone — the R2 invariant (at every
    instant, a key that opens the store exists on disk) inverted. With the
    ordering kept, R2 holds under concurrency too: before this call the staged
    key is the copy that opens the committed database; after ``os.replace``
    ``master.key`` is; a crash between them leaves the staged file for
    ``resolve_master_key`` to adopt; and a refusal leaves the winner's install
    untouched, so the key on disk is the one the database is sealed under at
    every instant. Re-proven with four SIGKILLs landing inside this function
    while three rotators contended: 0 stores left unopenable.

    Returns ``True`` when the key was installed, ``False`` when another rotation
    superseded it. Nothing is unlinked on either path: this function is reached
    both by a rotator installing its OWN staged key and by
    :func:`local_operator.secrets.access.resolve_master_key` completing somebody
    ELSE's interrupted rotation, and only the owner is entitled to discard a
    staged file (see
    :func:`local_operator.secrets.keys.discard_staged_master_key` — removing
    another rotation's staged key is the loss that check exists to prevent).
    The rotator therefore does its own discard on a refusal.

    A store with no database or no fingerprint row cannot be superseded by
    anything, so the install proceeds unconditionally; that is the same
    "cannot tell, do not guess" fallback :func:`recorded_key_fingerprint` uses.
    """
    return install_key_of_record_if_current(key, base, lambda: replace_master_key(base, key))


def install_key_of_record_if_current(
    key: bytes, base: Path | None, install: Callable[[], None]
) -> bool:
    """The compare-and-swap above, over whichever file IS the key of record.

    Both at-rest tiers need the identical guard and differ only in what
    installing MEANS — ``master.key`` in the keyfile tier,
    ``master.key.wrapped`` in the hardened one — so the guard lives here once
    and the tier supplies ``install``. Not having it in both places is what
    produced QA Q10's concurrency exposure: the hardened rotation path had no
    compare-and-swap at all, and every argument in
    :func:`install_master_key_if_current`'s docstring about a superseded
    rotation clobbering the winner's key applies to it word for word.

    ``install`` runs INSIDE the write lock this transaction holds, so it must
    do nothing but move the key into place — no prompting, no database access,
    no work that could block, since every other writer waits behind it.
    """
    path = store_path(base)
    if not path.exists():
        install()
        return True

    with closing(_connect(path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            recorded = _read_meta_blob(connection, KEY_FINGERPRINT_KEY)
            if recorded is not None and recorded != key_fingerprint(key):
                # Superseded. Refusing is what keeps the winner's key installed.
                return False
            install()
            return True
        finally:
            # Read-only throughout: the transaction exists solely to hold the
            # write lock across the fingerprint check and the file install.
            connection.execute("ROLLBACK")


class SecretStore:
    """Read/write access to the encrypted store, given a master key.

    Not a long-lived object: each public method opens a connection, does its
    work in one transaction and closes it. Ten sessions each holding an open
    handle for their whole lifetime would keep WAL readers pinned and stop the
    checkpointer from ever truncating the log, for no benefit — these
    operations are milliseconds and rare.
    """

    def __init__(self, master_key: bytes, base: Path | None = None) -> None:
        self._master_key = master_key
        self._path = store_path(base)
        self._base = base

    @property
    def path(self) -> Path:
        """The database file this instance talks to."""
        return self._path

    # -- lifecycle ---------------------------------------------------------

    def initialize(self) -> None:
        """Create the database and its tables, 0600 inside a 0700 directory.

        The explicit ``chmod`` after creation is load-bearing: SQLite creates
        its file honouring the process umask, so a session running under
        ``umask 000`` would otherwise leave a world-readable database. The
        ``-wal`` and ``-shm`` sidecars get the same treatment — they carry the
        same ciphertext, and a private database with a world-readable WAL is
        not private.
        """
        ensure_secrets_dir(self._base)
        with closing(_connect(self._path)) as connection:
            connection.executescript(_SCHEMA)
            if _read_meta_int(connection, "schema_version", 0) == 0:
                _write_meta_int(connection, "schema_version", _BASE_SCHEMA_VERSION)
            if _read_meta_int(connection, "key_generation", 0) == 0:
                _write_meta_int(connection, "key_generation", 1)
            if _read_meta_blob(connection, KEY_FINGERPRINT_KEY) is None:
                _write_meta_blob(connection, KEY_FINGERPRINT_KEY, key_fingerprint(self._master_key))
        self._restrict_modes()

    def exists(self) -> bool:
        """Whether a store has been created yet."""
        return self._path.exists()

    def _restrict_modes(self) -> None:
        """Tighten the mode on the database and its WAL sidecars.

        ``FileNotFoundError`` is caught rather than pre-checked because the
        ``-wal`` and ``-shm`` files are TRANSIENT: SQLite creates and removes
        them as connections come and go, so an ``exists()`` test followed by a
        ``chmod`` is a race the broker made reachable — it opens the store from
        its own process to append audit rows, concurrently with the session
        that is writing. Observed as an intermittent ``FileNotFoundError`` on
        ``store.db-wal`` during a full-suite run. A file that vanished needs no
        mode applied, so the correct handling is to move on rather than to
        widen the pre-check, which cannot close the window.
        """
        for candidate in (
            self._path,
            self._path.with_name(self._path.name + "-wal"),
            self._path.with_name(self._path.name + "-shm"),
        ):
            # The exists()/chmod pair is a TOCTOU on the sidecars, not on the
            # database: SQLite unlinks `-wal` and `-shm` when the last
            # connection closes, so a concurrent session can remove one inside
            # this gap and fail an operation that was otherwise fine (observed
            # once naturally in ~200 rotation-heavy concurrent runs). A file
            # that no longer exists carries no ciphertext and needs no mode, so
            # the disappearance is the desired end state rather than an error.
            # Only FileNotFoundError is suppressed; a permission failure on a
            # file that IS there still raises, because that one leaves real
            # ciphertext at a mode this function promised to remove.
            with contextlib.suppress(FileNotFoundError):
                if candidate.exists():
                    os.chmod(candidate, FILE_MODE)

    def _open(self, *, for_write: bool) -> sqlite3.Connection:
        """Open an existing store, refusing an incompatible or exposed one."""
        if not self._path.exists():
            raise SecretStoreError(
                f"No secret store found at {self._path}. "
                "Create one by storing a secret: lop secret set NAME"
            )
        check_mode(self._path)
        connection = _connect(self._path)
        found = _read_meta_int(connection, "schema_version", _BASE_SCHEMA_VERSION)
        if not _BASE_SCHEMA_VERSION <= found <= SCHEMA_VERSION:
            connection.close()
            # Both directions are refused, but only the newer one is expected:
            # the operator updates the runtime under live sessions, so an older
            # runtime meeting a newer store is routine (§13) and must never
            # migrate it downward.
            direction = "newer" if found > SCHEMA_VERSION else "older"
            action = (
                "upgrade this runtime (lop update)"
                if found > SCHEMA_VERSION
                else "the store predates this runtime's schema and has no migration"
            )
            raise IncompatibleStore(
                f"This secret store uses schema version {found}; this runtime speaks "
                f"{SCHEMA_VERSION}. It was written by a {direction} local-operator — {action}."
            )
        return connection

    def key_generation(self) -> int:
        """The generation new records are sealed under."""
        with closing(self._open(for_write=False)) as connection:
            return _read_meta_int(connection, "key_generation", 1)

    def _guard_key_epoch(self, connection: sqlite3.Connection) -> None:
        """Refuse a write whose key is no longer the store's key.

        MUST be called inside the caller's ``BEGIN IMMEDIATE`` transaction, not
        before it. That is the entire protection: ``BEGIN IMMEDIATE`` takes the
        write lock, so a ``rotate`` cannot land between this check and the
        INSERT that follows it. Checking outside the transaction would restore
        the race it exists to close.

        The failure this prevents is not hypothetical. A session that loaded
        the master key before another session's ``rotate`` would seal its
        record under the superseded key and index it under the superseded index
        key, then COMMIT and report "stored". The row is then unreachable by
        name (the index does not match) and undecryptable (the key is gone) —
        and because it is undecryptable, it also poisons every enumeration that
        touches it. Refusing the write costs one retry with a fresh key.

        A store with no fingerprint row predates this guard; it is backfilled
        rather than refused, because breaking every existing store would be a
        worse outcome than the race.
        """
        recorded = _read_meta_blob(connection, KEY_FINGERPRINT_KEY)
        mine = key_fingerprint(self._master_key)
        if recorded is None:
            _write_meta_blob(connection, KEY_FINGERPRINT_KEY, mine)
            return
        if recorded != mine:
            raise StaleKeyEpoch(
                "This store's master key was rotated by another session after this one "
                "loaded it, so this write was refused rather than being sealed under a "
                "key that no longer exists. Re-run the command; it will pick up the "
                "current key."
            )

    # -- record helpers ----------------------------------------------------

    def _decode(
        self, row: Sequence[Any], master_key: bytes | None = None
    ) -> tuple[SecretRecord, bytes]:
        """Authenticate and decode one row into ``(record, value)``.

        The AAD is rebuilt from the row's own COLUMNS — never from anything
        inside the ciphertext, which would be circular (see
        :func:`crypto.build_aad`). So every column an attacker with database
        write access can edit is an AEAD input, and editing one makes the tag
        check fail rather than relabelling a record that still decrypts.

        The re-derived blind index check at the end closes the remaining gap:
        the name inside the ciphertext and the ``name_index`` column are two
        copies of the same fact, and this is where they are made to agree.
        """
        key = self._master_key if master_key is None else master_key
        record_id = str(row[0])
        stored_index = bytes(row[1])
        key_generation = int(row[2])
        format_version = int(row[3])
        if format_version > RECORD_FORMAT_VERSION:
            raise IncompatibleStore(
                f"Secret record {record_id} uses record format {format_version}; this runtime "
                f"understands {RECORD_FORMAT_VERSION}. It was written by a newer "
                "local-operator — upgrade this runtime (lop update) to read it."
            )
        kind = str(row[6])
        metadata = RecordMetadata(
            record_id=record_id,
            name_index=stored_index,
            kind=kind,
            key_generation=key_generation,
            format_version=format_version,
        )
        plaintext = open_record(key, metadata, bytes(row[4]), bytes(row[5]))
        payload = json.loads(plaintext.decode("utf-8"))

        # The sealed name must still hash to the column the row was found by.
        # Belt and braces over the AAD: it means an attacker cannot construct
        # any row whose two copies of the name disagree, even with the key.
        if name_index(key, payload["name"]) != stored_index:
            raise SecretCorrupt(
                f"Secret record {record_id} is inconsistent: its sealed name does not match "
                "its lookup index. Refusing to return a value."
            )
        origin = payload.get("origin")
        record = SecretRecord(
            record_id=record_id,
            name=payload["name"],
            description=payload["description"],
            kind=kind,
            key_generation=key_generation,
            created_at=float(row[7]),
            updated_at=float(row[8]),
            last_used_at=None if row[9] is None else float(row[9]),
            # Tolerantly read: the marker was authenticated inside the payload,
            # so a non-object here is a bug or damage, and dropping it to None
            # keeps one bad field from poisoning every enumeration — the same
            # safe direction the missing-field case lands in.
            origin=dict(origin) if isinstance(origin, dict) else None,
        )
        return record, bytes.fromhex(payload["value"])

    def _row_for(self, connection: sqlite3.Connection, name: str) -> Sequence[Any]:
        index = name_index(self._master_key, validate_name(name))
        row = connection.execute(
            f"SELECT {_RECORD_COLUMNS} FROM secrets WHERE name_index = ?", (index,)
        ).fetchone()
        if row is None:
            raise SecretNotFound(f"No secret named {name!r} in this store.")
        return row

    # -- verbs -------------------------------------------------------------

    def set(
        self,
        name: str,
        value: bytes,
        *,
        description: str = "",
        kind: str = "string",
        role: str = "agent",
        session_id: str | None = None,
        origin: dict[str, Any] | None = None,
    ) -> SecretRecord:
        """Store a NEW secret. Refuses to overwrite an existing name.

        Overwriting is ``update``'s job and is spelled differently on purpose:
        the previous value is retained nowhere, so a ``set`` that silently
        replaced a live credential because of a mistyped name would be
        unrecoverable.

        ``role`` names the namespace this write claims (see
        :data:`PROVIDER_SECRET_PREFIX`); it defaults to ``"agent"`` because
        that is the namespace every ordinary caller — an operator at the CLI,
        an agent through the tool — is in, so the reserved prefix is refused
        by default rather than only when someone remembers to ask.
        """
        return self._insert(
            name,
            value,
            description=description,
            kind=kind,
            role=role,
            session_id=session_id,
            origin=origin,
        )

    def set_together(
        self, entries: Sequence[tuple[str, bytes, str]], *, session_id: str | None = None
    ) -> None:
        """Create several NEW agent records ``(name, value, description)``, or none.

        For values that only make sense as a set (a key and its username). One
        transaction, so a name taken by another process between the caller's
        check and this write leaves no half-saved pair behind. Each entry keeps
        ``set``'s rules: it never overwrites and never enters a reserved namespace.
        """
        self.initialize()
        with self._write_transaction() as connection:
            for name, value, description in entries:
                self._insert(
                    name,
                    value,
                    description=description,
                    role="agent",
                    session_id=session_id,
                    transaction=connection,
                )

    @contextlib.contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize the create and any associated local bookkeeping with rotation."""
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._guard_key_epoch(connection)
                yield connection
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
        self._restrict_modes()

    def _insert(
        self,
        name: str,
        value: bytes,
        *,
        description: str,
        role: str,
        kind: str = "string",
        session_id: str | None = None,
        origin: dict[str, Any] | None = None,
        before_commit: Callable[[str], None] | None = None,
        transaction: sqlite3.Connection | None = None,
    ) -> SecretRecord:
        canonical = validate_name(name)
        _validate_role(canonical, role)
        description = _validate_description(description)
        bounded_origin = _validate_origin(origin)
        if kind not in KINDS:
            raise InvalidSecretName(f"kind must be one of {', '.join(KINDS)}; got {kind!r}.")
        # Never run initialize() (executescript) inside an inbox save: it
        # belongs to the caller's already epoch-guarded writer transaction.
        if transaction is None:
            self.initialize()
        now = time.time()
        record_id = str(uuid.uuid4())
        index = name_index(self._master_key, canonical)
        with (
            self._write_transaction()
            if transaction is None
            else contextlib.nullcontext(transaction)
        ) as connection:
            generation = _read_meta_int(connection, "key_generation", 1)
            if connection.execute(
                "SELECT 1 FROM secrets WHERE name_index = ?", (index,)
            ).fetchone():
                raise SecretExists(
                    f"A secret named {canonical!r} already exists. "
                    "Use `lop secret update` to change its value."
                )
            metadata = RecordMetadata(
                record_id=record_id,
                name_index=index,
                kind=kind,
                key_generation=generation,
            )
            nonce, ciphertext = seal(
                self._master_key,
                metadata,
                _payload(canonical, description, value, origin=bounded_origin),
            )
            connection.execute(
                f"INSERT INTO secrets({_RECORD_COLUMNS})"
                " VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    record_id,
                    index,
                    generation,
                    RECORD_FORMAT_VERSION,
                    nonce,
                    ciphertext,
                    kind,
                    now,
                    now,
                ),
            )
            audit.append(
                connection,
                event="set",
                ts=now,
                outcome="ok",
                secret_id=record_id,
                session_id=session_id,
                pid=os.getpid(),
            )
            # A staging caller needs the store-minted ID before COMMIT can
            # take effect, not from a return that might fail after COMMIT.
            if before_commit is not None:
                before_commit(record_id)
        return SecretRecord(
            record_id=record_id,
            name=canonical,
            description=description,
            kind=kind,
            key_generation=generation,
            created_at=now,
            updated_at=now,
            last_used_at=None,
            origin=bounded_origin,
        )

    def update(
        self,
        name: str,
        value: bytes,
        *,
        description: str | None = None,
        role: str = "agent",
        session_id: str | None = None,
        origin: dict[str, Any] | None | object = _ORIGIN_KEEP,
    ) -> SecretRecord:
        """Re-seal an existing secret with a new value under a FRESH nonce.

        The nonce comes from :func:`crypto.seal`, which generates one per call.
        An update that reused the record's stored nonce under the same key
        would leak the XOR of the old and new values and the authentication
        key — the classic GCM misuse, and the reason no call site here is given
        the opportunity to supply a nonce.

        ``role`` is checked against the name exactly as ``set`` checks it, so a
        value cannot be RE-SEALED into the other namespace even if a caller
        knows a name it could not have created.

        ``origin`` defaults to KEEPING the record's existing marker, because
        the ordinary update is a value change of the same secret — a mesh copy
        that is updated by the copy engine passes a fresh marker instead, and
        an explicit ``None`` is how a marker is cleared (an update is a full
        re-seal, so nothing else could preserve it).
        """
        canonical = validate_name(name)
        _validate_role(canonical, role)
        now = time.time()
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._guard_key_epoch(connection)
                existing, _ = self._decode(self._row_for(connection, canonical))
                new_description = (
                    existing.description
                    if description is None
                    else _validate_description(description)
                )
                if origin is _ORIGIN_KEEP:
                    new_origin = existing.origin
                else:
                    new_origin = _validate_origin(origin)
                metadata = RecordMetadata(
                    record_id=existing.record_id,
                    name_index=name_index(self._master_key, canonical),
                    kind=existing.kind,
                    key_generation=existing.key_generation,
                )
                nonce, ciphertext = seal(
                    self._master_key,
                    metadata,
                    _payload(canonical, new_description, value, origin=new_origin),
                )
                connection.execute(
                    "UPDATE secrets SET nonce = ?, ciphertext = ?, updated_at = ? WHERE id = ?",
                    (nonce, ciphertext, now, existing.record_id),
                )
                audit.append(
                    connection,
                    event="update",
                    ts=now,
                    outcome="ok",
                    secret_id=existing.record_id,
                    session_id=session_id,
                    pid=os.getpid(),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        self._restrict_modes()
        return SecretRecord(
            record_id=existing.record_id,
            name=canonical,
            description=new_description,
            kind=existing.kind,
            key_generation=existing.key_generation,
            created_at=existing.created_at,
            updated_at=now,
            last_used_at=existing.last_used_at,
            origin=new_origin,
        )

    def _revision(self, row: Sequence[Any]) -> SecretRevision:
        return SecretRevision(self.path, str(row[0]), int(row[2]), bytes(row[4]), str(row[6]))

    def revision(self, name: str) -> SecretRevision:
        """Pin an agent record WITHOUT opening it while a recipient is verified.

        The pin can veto a read, never authorize one. The later audited read
        still authenticates the ciphertext and its name, kind and generation.
        """
        canonical = validate_name(name)
        _validate_role(canonical, "agent")
        with closing(self._open(for_write=False)) as connection:
            return self._revision(self._row_for(connection, canonical))

    def get(
        self,
        name: str,
        *,
        role: str = "agent",
        session_id: str | None = None,
        expected_revision: SecretRevision | None = None,
    ) -> bytes:
        """Return the exact stored bytes, or raise.

        ``last_used_at`` and the audit row are written on the way out, which is
        why a read verb takes a write connection: a retrieval that leaves no
        trace is the one an attacker most wants.

        **``role`` re-asserts the namespace rule on the READ path, and that is
        the half that actually contains a value.** The write check stops an
        agent from ever CREATING a ``LOP_PROVIDER_*`` row, but the value a
        hostile caller wants is the one that already exists, so an unrestricted
        read would hand a provider key to the very caller the prefix was meant
        to keep it from. An agent-context reader (the CLI's ``get``, the eval
        ``secrets`` mapping, the ``secret_ref`` resolver — every one of them the
        default) therefore refuses the reserved namespace exactly as a write
        does; only a provider-context reader, which passes ``role="provider"``,
        can be served one. The same check protects ``update``, so a provider row
        cannot be re-sealed or shadowed through the ordinary surface either.
        """
        canonical = validate_name(name)
        _validate_role(canonical, role)
        now = time.time()
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = self._row_for(connection, canonical)
                if expected_revision is not None and self._revision(row) != expected_revision:
                    raise SecretChanged("The saved credential changed while awaiting approval.")
                record, value = self._decode(row)
                connection.execute(
                    "UPDATE secrets SET last_used_at = ? WHERE id = ?", (now, record.record_id)
                )
                audit.append(
                    connection,
                    event="get",
                    ts=now,
                    outcome="ok",
                    secret_id=record.record_id,
                    session_id=session_id,
                    pid=os.getpid(),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        return value

    def read_for_copy(self, name: str, *, role: str = "agent") -> tuple[SecretRecord, bytes]:
        """Open a record for the COPY path: value plus metadata, NO ``last_used`` touch.

        WHY A THIRD READER EXISTS. :meth:`get` writes ``last_used_at`` and an
        audit row on every call, deliberately — a retrieval that leaves no
        trace is the one an attacker most wants. But the credential copy
        engine reads a value on EVERY sync tick, purely to recompute the
        digest it announces; routed through :meth:`get` that would fabricate
        "last used" every minute and turn the audit log into tick noise — a
        trace that means nothing buries the ones that mean something. The copy
        path's own serve is audited by the engine's audit record
        (``credential.copy``), and the announce read is not a use.

        Everything else matches :meth:`get`: the same namespace check (a copy
        can never touch a ``LOP_PROVIDER_*`` row), the same authenticated
        decode, the same refusal shapes.
        """
        canonical = validate_name(name)
        _validate_role(canonical, role)
        with closing(self._open(for_write=False)) as connection:
            return self._decode(self._row_for(connection, canonical))

    def describe(self, name: str, *, role: str = "agent") -> SecretRecord:
        """Metadata for one secret. Never returns the value.

        ``role`` re-asserts the namespace rule on the METADATA path for the
        same reason :meth:`get` does on the value path: an agent surface that
        could describe a ``LOP_PROVIDER_*`` row would learn which provider keys
        exist (name, kind, timestamps) even though it could not read their
        values — provenance an agent has no business enumerating. Provider-side
        callers pass ``role="provider"``.
        """
        canonical = validate_name(name)
        _validate_role(canonical, role)
        with closing(self._open(for_write=False)) as connection:
            record, _ = self._decode(self._row_for(connection, canonical))
        return record

    def describe_identity(
        self,
        name: str,
        *,
        with_length: bool = True,
        with_fingerprint: bool = True,
        role: str = "agent",
        session_id: str | None = None,
    ) -> tuple[SecretRecord, int, str]:
        """Metadata, the value's byte length, and its stable fingerprint.

        The inspection surface that answers "which secret is this?" without
        answering "what is it?". Three properties make that true, and all three
        are load-bearing:

        * **The value never leaves this method.** Only its length and a keyed,
          truncated digest are returned; no flag anywhere turns either back
          into bytes.
        * **The fingerprint is keyed, not a bare hash.** See
          :func:`~local_operator.secrets.crypto.value_fingerprint` for why a
          plain digest of a secret is a search rather than an identity.
        * **Nothing about it is stored.** No column, no meta row: the digest is
          computed on demand from the same ciphertext :meth:`describe` already
          decrypts, so a stolen store carries no value-derived artifact to
          brute-force, and adding this needed no schema migration.

        **This is a decrypting call, and saying otherwise would be the easy
        lie.** The name and description live inside the ciphertext
        (:func:`_payload`), so ``describe`` has always opened the record to
        answer at all. What changes here is only that the plaintext is *used* —
        for two derived fields — rather than discarded, which is why it appends
        its own audit row instead of looking like a metadata read.

        **The two fields are requested separately, and the audit says which.**
        ``with_length``/``with_fingerprint`` are the caller's flags, and the row
        is labelled from them — ``length``, ``fingerprint`` or
        ``length+fingerprint`` — because an operator asking "who fingerprinted
        this value?" must not be shown a run that only asked for its size. The
        digest is not even computed when only the length was asked for.

        A plain ``describe`` (no field requested) does not come here at all: it
        reads no value field, writes no row, and behaves exactly as it did
        before.

        ``last_used_at`` is deliberately NOT moved. It answers "when was this
        value last handed to a consumer", and an identity hands it to nobody;
        bumping it here would make an identity check look like a use in the one
        field an operator watches for unexpected access.
        """
        fields = [
            label
            for label, wanted in (("length", with_length), ("fingerprint", with_fingerprint))
            if wanted
        ]
        if not fields:
            raise ValueError("describe_identity needs at least one of length/fingerprint")
        canonical = validate_name(name)
        _validate_role(canonical, role)
        now = time.time()
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                record, value = self._decode(self._row_for(connection, canonical))
                audit.append(
                    connection,
                    event="describe",
                    ts=now,
                    outcome="+".join(fields),
                    secret_id=record.record_id,
                    session_id=session_id,
                    pid=os.getpid(),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        fingerprint = value_fingerprint(self._master_key, value) if with_fingerprint else ""
        return record, len(value), fingerprint

    def inspect_value(
        self,
        name: str,
        *,
        fmt: str = "auto",
        with_fingerprint: bool = False,
        role: str = "agent",
        session_id: str | None = None,
    ) -> tuple[SecretRecord, InspectReport, str]:
        """Inspect a stored secret's structure without exposing raw bytes.

        Follows the same security invariants as :meth:`describe_identity`:

        * Enforces ``_validate_role`` so ``LOP_PROVIDER_*`` secrets are refused
          under the default ``role="agent"``.
        * Decrypts inside this method, computes the value-free
          :class:`InspectReport` and optional keyed fingerprint, and never
          returns raw plaintext bytes to callers.
        * Appends an ``inspect`` audit row (``shape`` or ``shape+fingerprint``)
          without moving ``last_used_at``, because inspecting structure does not
          hand the value to a consumer.
        """
        canonical = validate_name(name)
        _validate_role(canonical, role)
        now = time.time()
        outcome = "shape+fingerprint" if with_fingerprint else "shape"
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                record, value = self._decode(self._row_for(connection, canonical))
                audit.append(
                    connection,
                    event="inspect",
                    ts=now,
                    outcome=outcome,
                    secret_id=record.record_id,
                    session_id=session_id,
                    pid=os.getpid(),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        report = inspect_bytes(value, fmt=fmt)
        fingerprint = value_fingerprint(self._master_key, value) if with_fingerprint else ""
        return record, report, fingerprint

    def note_reveal(self, name: str, *, role: str = "agent", session_id: str | None = None) -> None:
        """Append the audit row for a reveal whose bytes are about to be printed.

        The value does NOT come from here. It is fetched by
        ``handlers._reveal`` through
        :func:`~local_operator.secrets.access.retrieve_secret` — the
        ANNOUNCEMENT seam — so the owning session has registered it for
        redaction, and the retrieval-tier gate has applied, before any byte
        exists. This method only records that a reveal happened, which is why it
        writes an audit row and nothing else: no second decrypt, no
        ``last_used_at`` bump (the retrieval already made it a *use*), and no
        copy of :meth:`get`'s transaction body to drift out of step with it.

        **Audited as ``reveal``/``tty``, distinct from the retrieval that fed
        it.** A permitted reveal therefore leaves TWO rows, and that is the
        honest shape rather than a duplicate: the retrieval row says the value
        was fetched (and carries the session id when the broker announced it),
        while this one says the bytes were printed at a terminal. ``lop secret
        audit`` can answer "was a value fetched?" and "was one revealed?"
        separately, and neither row pretends the other did not happen.

        The record ID is resolved from the ROW (the blind index finds it) rather
        than by decrypting: a value read to write a row about a value read is a
        cost with no purpose, and it would make this method's own audit entry
        indistinguishable in kind from the retrieval's.

        ``role`` re-asserts the namespace rule, because a reveal is a VALUE
        read: a reveal of a ``LOP_PROVIDER_*`` row would hand a provider
        credential to the same surface the prefix exists to keep out of it.
        """
        canonical = validate_name(name)
        _validate_role(canonical, role)
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                secret_id = str(self._row_for(connection, canonical)[0])
                audit.append(
                    connection,
                    event="reveal",
                    ts=time.time(),
                    outcome="tty",
                    secret_id=secret_id,
                    session_id=session_id,
                    pid=os.getpid(),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise

    def note_reveal_refusal(self, *, outcome: str, session_id: str | None = None) -> None:
        """Append the audit row for a reveal this process REFUSED.

        No value is read and no record is resolved — a refusal is precisely the
        case where the store was not consulted for bytes — so ``secret_id`` is
        left NULL. Recording the targeted NAME instead is not possible by
        design: names are blind-indexed, and resolving one would be a decrypt of
        that record's payload, i.e. a value read in the very path whose purpose
        is that no value was read. The name is in the command line the operator
        can see, and this row's job is "a reveal attempt happened, from this
        pid, and was denied".

        ``outcome`` is the caller's because the two refusals mean different
        things and the operator's question about them differs: ``refused`` is
        "nobody could be asked" — the shape an agent's non-interactive call
        takes — while ``cancelled`` is a human at a terminal declining the
        prompt they were shown.
        """
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                audit.append(
                    connection,
                    event="reveal",
                    ts=time.time(),
                    outcome=outcome,
                    session_id=session_id,
                    pid=os.getpid(),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise

    def list(self) -> list[SecretRecord]:
        """Every readable record's metadata, name-sorted. Never returns values.

        Damaged records are REPORTED, not propagated. This used to raise on the
        first record that failed to authenticate, on the reasoning that the
        operator must learn about corruption the first time they look. The
        reasoning was right and the mechanism was wrong: raising means one bad
        row takes down ``list``, ``status`` and every subsequent ``rotate``,
        so the operator learns that something is broken and simultaneously
        loses every tool for finding out what, including access to the
        untouched secrets sitting beside it. Enumeration is the surface an
        operator reaches for *when* the store is damaged; it is the one path
        that must keep working.

        So a record that will not open is surfaced through
        :meth:`damaged_records` and through ``list``'s and ``status``'s output
        rather than by making the store unusable, and :meth:`delete_record_id`
        gives the operator a way to remove it.
        """
        return self._enumerate()[0]

    def damaged_records(self) -> list[str]:
        """Record ids present in the store that cannot be authenticated.

        Empty in every healthy store. A non-empty result means tampering, disk
        damage, or a record sealed under a key that no longer exists — the last
        of which is what a pre-guard concurrent rotation used to produce.
        """
        return self._enumerate()[1]

    def _enumerate(self) -> tuple[list[SecretRecord], list[str]]:
        """Split every row into the records that open and the ids that do not.

        One pass, so ``list`` and ``status`` cannot disagree about which rows
        are unreadable. Only :class:`SecretCorrupt` and
        :class:`IncompatibleStore` are caught per row: those mean "this record
        could not be read", which is precisely the condition to report and step
        over. The two are NOT the same fault (round-3 review, M2): a
        ``SecretCorrupt`` row is genuine damage (a lost key, an altered byte),
        while an ``IncompatibleStore`` row is intact and merely needs a newer
        runtime — ``_warn_damaged`` names both remedies, because they differ. A
        failure to read the store at all still propagates.
        """
        with closing(self._open(for_write=False)) as connection:
            rows = connection.execute(f"SELECT {_RECORD_COLUMNS} FROM secrets").fetchall()
        records: list[SecretRecord] = []
        damaged: list[str] = []
        for row in rows:
            try:
                records.append(self._decode(row)[0])
            except (SecretCorrupt, IncompatibleStore):
                damaged.append(str(row[0]))
        return sorted(records, key=lambda record: record.name), sorted(damaged)

    def delete_record_id(
        self,
        record_id: str,
        *,
        role: str = "agent",
        session_id: str | None = None,
    ) -> bool:
        """Remove a row by its id, decoding only enough to enforce the boundary.

        The repair path for a damaged record. :meth:`delete` looks a row up by
        blind index and decodes it, so it cannot touch a record whose name is
        unreadable — the operator was left with a row that broke enumeration
        and that no command could remove. This deletes by primary key, which
        needs no key material for the row itself.

        ``role`` re-asserts the namespace rule: the sealed name is decoded (when
        it can be) before the delete, so an agent surface can no more remove a
        ``LOP_PROVIDER_*`` row by id than by name. A row that will not open
        (``SecretCorrupt``, i.e. genuine damage) carries no readable identity and
        so is permitted; a row that merely needs a NEWER runtime
        (``IncompatibleStore``) is intact and is refused rather than destroyed.

        Returns whether a row was removed. Still audited, and still guarded by
        the key epoch: removing a record is a write.
        """
        now = time.time()
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._guard_key_epoch(connection)
                # THE BOUNDARY HOLDS ON THIS VERB TOO (round-2 review, R2). A row
                # removed by primary key bypassed the name-keyed check `delete`
                # applies, and `list --json` hands out ids — so the agent surface
                # could destroy a `LOP_PROVIDER_*` credential without ever naming
                # it. The row is DECODED here (the name is sealed in its ciphertext)
                # so the same `_validate_role` predicate governs this path.
                #
                # A DAMAGED row is permitted: its name cannot be read, it carries
                # no provider identity to protect, and it is already unusable —
                # refusing it would break the repair path this verb exists for.
                #
                # ONLY ``SecretCorrupt`` COUNTS AS DAMAGED HERE, and the round-3
                # review (R3-1) is why this is narrower than ``_enumerate``'s catch:
                # ``IncompatibleStore`` is the RECORD-FORMAT skew (§13), raised at
                # ``_decode``'s version check BEFORE the ciphertext is touched, so
                # such a row is fully intact — its name and value both open on a
                # runtime that understands them, and its remedy is ``lop update``,
                # not deletion. Catching it here would let this verb irreversibly
                # destroy a valid credential (measured: the same row is refused by
                # ``delete(name)`` yet was deleted by ``delete_record_id``), which is
                # the exact loss the namespace boundary exists to prevent. A row that
                # cannot be DECODED is therefore refused rather than deleted blind.
                row = connection.execute(
                    f"SELECT {_RECORD_COLUMNS} FROM secrets WHERE id = ?", (record_id,)
                ).fetchone()
                if row is None:
                    connection.execute("COMMIT")
                    return False
                try:
                    decoded_name = self._decode(row)[0].name
                except SecretCorrupt:
                    decoded_name = None
                if decoded_name is not None:
                    _validate_role(decoded_name, role)
                cursor = connection.execute("DELETE FROM secrets WHERE id = ?", (record_id,))
                removed = cursor.rowcount > 0
                if removed:
                    audit.append(
                        connection,
                        event="delete",
                        ts=now,
                        outcome="ok",
                        secret_id=record_id,
                        session_id=session_id,
                        pid=os.getpid(),
                    )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        return removed

    def _delete_staged_delegation(self, name: str, record_id: str, value: bytes) -> None:
        """Erase only our exact staged signer; rotation changes its seal, not its identity."""
        canonical = validate_name(name)
        _validate_role(canonical, "delegation")
        index = name_index(self._master_key, canonical)
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._guard_key_epoch(connection)
                row = connection.execute(
                    f"SELECT {_RECORD_COLUMNS} FROM secrets WHERE id = ? AND name_index = ?",
                    (record_id, index),
                ).fetchone()
                if row is not None:
                    record, saved = self._decode(row)
                    # The ID excludes delete/recreate. The sealed name and
                    # value also exclude a replacement of the same record.
                    if record.name == canonical and hmac.compare_digest(saved, value):
                        connection.execute("DELETE FROM secrets WHERE id = ?", (record_id,))
                        audit.append(
                            connection,
                            event="delete",
                            ts=time.time(),
                            outcome="ok",
                            secret_id=record_id,
                            pid=os.getpid(),
                        )
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def prepare_delete(self, name: str) -> SecretDeleteTarget:
        """Pin the canonical name to the exact version about to be shown for approval."""
        canonical = validate_name(name)
        _validate_role(canonical, "agent")
        with closing(self._open(for_write=False)) as connection:
            row = self._row_for(connection, canonical)
            record, _ = self._decode(row)
            return SecretDeleteTarget(record.name, record.record_id, bytes(row[4]))

    def delete(
        self,
        name: str,
        *,
        role: str = "agent",
        session_id: str | None = None,
        expected: SecretDeleteTarget | None = None,
    ) -> SecretRecord:
        """Remove a secret, returning what was removed.

        With ``expected``, check the approved identity and update revision under
        the same write lock as the DELETE. Re-reading outside this transaction
        would leave a race where another session could replace the credential.

        ``role`` re-asserts the namespace rule here too, and this is the
        destructive half of the boundary: a delete is unrecoverable (the
        previous value is retained nowhere), so an agent surface that could
        delete a ``LOP_PROVIDER_*`` row could silently remove the credential a
        provider authenticates with — a denial-of-service the prefix check on
        the write path alone does not close. Provider-side callers pass
        ``role="provider"``.
        """
        canonical = validate_name(name)
        _validate_role(canonical, role)
        now = time.time()
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._guard_key_epoch(connection)
                row = self._row_for(connection, canonical)
                record, _ = self._decode(row)
                # Re-sealing uses a fresh nonce, including a same-name update
                # at the same clock tick. Retrieval does not change the nonce.
                if (
                    expected is not None
                    and SecretDeleteTarget(record.name, record.record_id, bytes(row[4])) != expected
                ):
                    raise SecretChanged("The saved credential changed while awaiting approval.")
                connection.execute("DELETE FROM secrets WHERE id = ?", (record.record_id,))
                audit.append(
                    connection,
                    event="delete",
                    ts=now,
                    outcome="ok",
                    secret_id=record.record_id,
                    session_id=session_id,
                    pid=os.getpid(),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        return record

    def rotate(self, new_master_key: bytes, *, session_id: str | None = None) -> int:
        """Re-seal every record under ``new_master_key``; returns the count.

        One transaction, not record by record. The blind index is keyed from
        the master key, so a half-rotated store would carry some indexes under
        the old key and some under the new, and no single key could look every
        record up — a different failure from the per-record ``key_generation``
        the design describes, which keeps old ciphertexts readable and does
        work here: each record is opened under its OWN generation before being
        re-sealed under the next one.

        **The caller must have STAGED the new key on disk before calling this**
        (:func:`local_operator.secrets.keys.stage_master_key`), and installs it
        as ``master.key`` after this returns. That ordering is load-bearing and
        the reverse of what an earlier version of this docstring claimed: by
        the time this method commits, the database is re-sealed under
        ``new_master_key``, and the old key opens NOTHING. A crash in the
        window between this COMMIT and the install is survivable only because
        the staged file already holds the new key —
        :func:`local_operator.secrets.access.resolve_master_key` matches it
        against the fingerprint written below and finishes the install. Commit
        first with the key only in memory and an ordinary power cut during a
        rotate loses every secret in the store, unrecoverably.
        """
        now = time.time()
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                # The rotator itself must still be holding the store's current
                # key: two concurrent rotations would otherwise each re-seal
                # from a different starting point and the loser's key would be
                # the one on disk.
                self._guard_key_epoch(connection)
                generation = _read_meta_int(connection, "key_generation", 1) + 1
                rows = connection.execute(f"SELECT {_RECORD_COLUMNS} FROM secrets").fetchall()
                moved = 0
                for row in rows:
                    try:
                        record, value = self._decode(row)
                    except (SecretCorrupt, IncompatibleStore):
                        # A record this key cannot open cannot be re-sealed
                        # under the next one either, and refusing to rotate
                        # until it is gone would mean a single damaged row
                        # blocks the operator's response to a suspected key
                        # compromise — the moment rotation matters most. It is
                        # left exactly as it is, still visible through
                        # `damaged_records()` and still removable by id, and
                        # the count returned reflects what actually moved.
                        continue
                    index = name_index(new_master_key, record.name)
                    metadata = RecordMetadata(
                        record_id=record.record_id,
                        name_index=index,
                        kind=record.kind,
                        key_generation=generation,
                    )
                    nonce, ciphertext = seal(
                        new_master_key,
                        metadata,
                        _payload(
                            record.name,
                            record.description,
                            value,
                            origin=record.origin,
                        ),
                    )
                    connection.execute(
                        "UPDATE secrets SET name_index = ?, key_generation = ?, nonce = ?,"
                        " ciphertext = ?, format_version = ? WHERE id = ?",
                        (
                            index,
                            generation,
                            nonce,
                            ciphertext,
                            RECORD_FORMAT_VERSION,
                            record.record_id,
                        ),
                    )
                    moved += 1
                # Receipt tombstones must outlive both rotation and local
                # deletion. Their seal moves in the same epoch as the copies.
                from local_operator.secrets.inbox import rotate_receipts

                rotate_receipts(connection, self._master_key, new_master_key)
                schema = _read_meta_int(connection, "schema_version", _BASE_SCHEMA_VERSION)
                if schema >= _RECEIPT_SCHEMA_VERSION:
                    _write_meta_int(connection, "inbox_rotation", generation)
                if schema >= _CLAIM_SCHEMA_VERSION:
                    _write_meta_int(connection, "inbox_claim_rotation", generation)
                _write_meta_int(connection, "key_generation", generation)
                # The epoch moves in the SAME transaction as the re-seal, so
                # the fingerprint on disk always describes the key the
                # ciphertexts are actually under — including for a process that
                # crashes immediately after this COMMIT, which is how
                # `resolve_master_key` recognises the staged key as the right
                # one.
                _write_meta_blob(connection, KEY_FINGERPRINT_KEY, key_fingerprint(new_master_key))
                audit.append(
                    connection,
                    event="rotate",
                    ts=now,
                    outcome="ok",
                    session_id=session_id,
                    pid=os.getpid(),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        self._master_key = new_master_key
        return moved

    def record_broker_event(
        self,
        *,
        event: str,
        outcome: str,
        pid: int | None = None,
        exe: str | None = None,
        session_id: str | None = None,
        secret_id: str | None = None,
    ) -> None:
        """Append a broker decision to the chain (design §12).

        The broker is the only component that knows the peer's pid and
        executable path, so authorization outcomes — including DENIALS, which
        are the entries an operator most wants after an incident — can only be
        recorded from there. Kept separate from the verb methods because it
        describes an access decision rather than a change to a record: nothing
        here touches the ``secrets`` table.
        """
        if not self.exists():
            return
        with closing(self._open(for_write=True)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                audit.append(
                    connection,
                    event=event,
                    ts=time.time(),
                    outcome=outcome,
                    secret_id=secret_id,
                    session_id=session_id,
                    pid=pid,
                    exe=exe,
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise

    def audit_entries(self, limit: int | None = None) -> list[audit.AuditEntry]:
        """Recent audit entries, oldest first."""
        with closing(self._open(for_write=False)) as connection:
            return audit.entries(connection, limit=limit)

    def verify_audit(self) -> tuple[bool, int | None, str]:
        """Walk the audit hash chain; see :func:`audit.verify`."""
        with closing(self._open(for_write=False)) as connection:
            return audit.verify(connection)

    def rotate_audit_checkpoint(
        self,
        *,
        now: float | None = None,
        hot_retention_days: int = audit.AUDIT_HOT_RETENTION_DAYS,
        archive_retention_days: int = audit.AUDIT_ARCHIVE_RETENTION_DAYS,
        min_rows: int = audit.AUDIT_ROTATE_MIN_ROWS,
        min_db_bytes: int = audit.AUDIT_ROTATE_MIN_DB_BYTES,
        vacuum_min_freelist_bytes: int = audit.AUDIT_VACUUM_MIN_FREELIST_BYTES,
        vacuum_min_freelist_ratio: float = audit.AUDIT_VACUUM_MIN_FREELIST_RATIO,
        vacuum_min_free_disk_bytes: int = audit.AUDIT_VACUUM_MIN_FREE_DISK_BYTES,
    ) -> audit.AuditRotationResult:
        """Archive and prune old audit rows behind a cryptographic checkpoint anchor."""
        with closing(self._open(for_write=True)) as connection:
            return audit.rotate_checkpoint(
                connection,
                self._path.parent,
                db_path=self._path,
                now=now,
                hot_retention_days=hot_retention_days,
                archive_retention_days=archive_retention_days,
                min_rows=min_rows,
                min_db_bytes=min_db_bytes,
                vacuum_min_freelist_bytes=vacuum_min_freelist_bytes,
                vacuum_min_freelist_ratio=vacuum_min_freelist_ratio,
                vacuum_min_free_disk_bytes=vacuum_min_free_disk_bytes,
            )


def _validate_description(description: str) -> str:
    """Reject a description that would break the record or the listing.

    Newlines are refused because ``list`` prints one record per line and a
    description carrying one would forge a second row; the length ceiling keeps
    a pathological paste out of every future re-seal of that record.
    """
    if "\n" in description or "\r" in description:
        raise InvalidSecretName("Secret description cannot contain newlines.")
    if len(description) > MAX_DESCRIPTION_LENGTH:
        raise InvalidSecretName(
            f"Secret description is {len(description)} characters; "
            f"the maximum is {MAX_DESCRIPTION_LENGTH}."
        )
    return description


__all__ = [
    "KINDS",
    "MAX_DESCRIPTION_LENGTH",
    "SCHEMA_VERSION",
    "SecretRecord",
    "SecretStore",
]
