"""The credential sync engine: generations, acks, and the copy path (design S3).

WHAT THIS IS (``mesh-consent-provisioning.md`` §5 and §9.2's S3 row). A credential
shared to an approved device is a COPY that must stay current while life goes on:
rotate a value here and the copy there converges within about a minute, with no
human on either side. Three pieces, one machine:

* **generations** — an owner-side, per-``(network, key)`` monotonic counter,
  bumped when the owner's stored value changes. Change detection diffs reads the
  tree already does (``updated_at`` per row plus a digest of the value) and is
  persisted in ``credentials/<network_id>/sync.json`` beside the placement
  documents (§5.2; the store-write hook can replace the diff later without a wire
  change — Q6).
* **the ack ledger** — owner-side ``{device: {key: {gen, digest, at}}}``: what
  each holder has confirmed it HOLDS. It is what makes staleness visible to the
  owner (``lop network credentials`` and ``doctor`` render it) and the whole of
  what an ack does: recording one never blocks anything (§5.5b).
* **the wire** — three new kinds ON THE EXISTING ``net_broker`` op, never a new
  op (``mesh-credentials.md`` §7.10: the transport authorises per op, so four ops
  for one authority would be four capability rows to keep identical):

  - ``announce`` (owner -> member): ``{kind, key, gen, digest, value_state}`` for
    a key whose generation moved since this member's last ack. Tiny, idempotent,
    RECOMPUTED on the next contact — a missed announce is not replayed (§5.1).
  - ``copy`` (member -> owner): the member asks for ``key`` naming the
    generation it holds; the owner answers with the value plus
    ``{gen, digest, provenance}`` inside the link's already-authenticated
    records (§5.1, §5.3: push the announcement, PULL the payload).
  - ``ack`` (member -> owner): ``{kind, key, gen, digest}`` — what the member
    holds NOW, so the owner can record it and stop announcing.

THE CARRIER IS THE DEFINITIONS SYNCER'S TICK (``definitions.add_tick_step`` —
read ``mcpdefs.mesh_tick_step``, the first tenant, before touching this). The
step runs after each member's definitions push, INSIDE the ``mesh-definitions``
thread and its floors (a 15 s tick, a 60 s floor to one reachable member), so
this slice starts no thread, invents no second retry policy, and its latency
budget is §5.3's ≈75 s p95 to a reachable member. The step is NON-BLOCKING per
member by construction: it enqueues onto the broker's event loop and returns;
the exchange runs there (``_BrokerLoop``'s executor, so nothing blocks the
loop).

THE NON-STALL PROPERTIES (§5.4), each pinned by a test:
1. use never awaits sync — nothing on a use path calls into this module;
2. sync never awaits a busy member and a busy member never defers — the tick
   step enqueues, and the member schedules its own pull off the responder
   thread, so a member under load is exactly the member that keeps syncing;
3. applying a copy is atomic per key — one ``upsert_credential`` write, visible
   in full or not at all, and the superseded row is swept AFTER it (insert
   first, delete second: a reader sees the old value or the new one, never
   neither).

WHAT COPIES, AND WHAT EACH SELECTION LAYER DOES. Copies flow for keys whose
class is copy-eligible (``COPY_KINDS``: the static classes — class 4's
``api-key-static`` and class 2's ``store-secret``, the encrypted store) AND
where the member is an ACTIVE HOLDER — the same authorisation the broker reads,
never a parallel one (§8.3: ``copy_requires_active_holder``). On top of that,
S4's selection POLICY (§4.2) decides which class-2 keys are SHARED BY DEFAULT:
the union of the ``ref:<NAME>`` names the pushed bundles declare
(:func:`needs_names`) and the keys the operator marked ``sync``; keys marked
``local-only`` never cross at all; everything else the device holds is OFFERED
— visible on the join list, not copied — and the card's reduce step trims the
served set (§1.1's pairing path). The receiving side re-seals class-2 copies
under its OWN key with a provenance marker, and wipe notices (announces with
``value_state: absent``) delete by that marker. The listing's freshness check
at use stays S5's, per the S3 PR's handoff note.

THE RESET EDGE, HANDLED RATHER THAN PAPERED OVER. If the owner's sync state is
lost, its counters restart BELOW what a member holds. The monotonically safe
convergence (§5.2's rule, kept absolute: a member applies only a generation
strictly greater than the one it holds) has two digest-driven paths: equal
digests ADOPT the owner's counter — no value moves, so a rollback is impossible
— and different digests pull, where the owner serves ``max(current, held + 1)``
so the member can move forward. Evidence moves counters; nothing moves a VALUE
backward. (Detected rather than assumed: see the ``reset`` cells in
``tests/unit/network/test_credentials_sync.py``.)

Stdlib only at import: the relay imports the credentials package at
construction, and the heavy reaches (``providers.auth_store``) happen inside the
functions that need them, exactly as ``credentials/__init__.py`` states.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping

from local_operator.network.credentials.types import (
    SECRET_KIND,
    BrokerError,
    is_secret_key,
    peer_int,
    secret_name_from_key,
)

if TYPE_CHECKING:
    from local_operator.network.relay import RelayServer

logger = logging.getLogger("local_operator.network.credentials.sync")

#: The state document's schema, its name beside the placement files, and the lock
#: file beside it — the placement module's layout, one directory over.
SYNC_SCHEMA = 1
SYNC_FILENAME = "sync.json"
SYNC_LOCK_FILENAME = ".sync.lock"

#: Generations are peer-carried integers, so they are validated like every other
#: number a frame carries (``types.peer_int``, whose ceiling is 2**53).
GEN_CEILING = 2**53

#: The adoption bound for a member-supplied ``held`` (review round 1, R1): an
#: owner only ADOPTS a wire generation that still leaves this much room below
#: :data:`GEN_CEILING`, because every later change must bump PAST the number
#: adopted. A frame (or a corrupt row) naming the ceiling would freeze the
#: key's generation: bumps clamp at the ceiling and a member AT the ceiling
#: drops every reply (``served <= held``), a permanent liveness break for one
#: key from one frame. 2**20 is deliberately vast next to any real change count
#: (a counter that reached a million is already absurd) and tiny next to the
#: ceiling, so the bound refuses nonsense without ever touching an honest
#: device.
GEN_ADOPT_HEADROOM = 2**20

#: The highest generation this engine will ADOPT FROM THE WIRE, and the line
#: above which its own loaded rows are treated as corruption: rows at or above
#: it are dropped at load (the load docstring's ``unreadable falls back to a
#: fresh one`` rule), and a ``copy`` frame asking to continue from one is
#: refused by name instead of adopted.
GEN_SAFE_MAX = GEN_CEILING - GEN_ADOPT_HEADROOM

#: Bounded work per exchange (§5.1: "one bounded unit"): at most this many keys
#: are announced to one member in one tick, so a large copy-set cannot turn a
#: tick into a burst.
ANNOUNCE_CAP = 8

#: Wire timeouts. The announce is a few dozen bytes, so it gets the definitions
#: push's own order of magnitude; the copy carries a payload and gets more room,
#: still well under the owner-side ``net_broker`` deadline (75 s) whose slow-op
#: worker answers it.
ANNOUNCE_TIMEOUT_S = 10.0
COPY_TIMEOUT_S = 30.0

#: The member-removal ending exchange's bounds (review round 1, Q1; re-sized
#: after review round 2, F1). One bounded dial, then bounded frames, and every
#: give-up is REPORTED. The sizes are not free choices:
#:
#: - ``REMOVAL_FRAME_TIMEOUT_S`` matches the tick's ``ANNOUNCE_TIMEOUT_S``
#:   because the member work is the SAME local delete: under load the member's
#:   store open alone measured 5.02 s, so the original 3 s bound returned
#:   ``None`` at exactly 3.00 s while the member finished the delete ~2 s
#:   later — the confirmed arm of the removal was unreachable exactly when the
#:   fleet needed it, and the row stayed open forever (F1, 6/6 under load).
#: - ``REMOVAL_TOTAL_BUDGET_S`` bounds the WHOLE frame loop, so the relay's
#:   answer (and the CLI's wait) stays bounded even when every frame burns its
#:   full bound; the loop CLAMPS each frame's wait by the remaining budget
#:   (review round 3, F2), so it can never outrun this number. Rows the budget
#:   never reaches were NOT sent, which is why they count as not-confirmed
#:   rather than timed-out.
#: - The CLI's ``net_member_rm`` call passes ``timeout=REMOVAL_CLI_TIMEOUT_S``,
#:   which must exceed probe + budget — the loop's true envelope, now that the
#:   clamp exists — or the CLI would fall back to the local write while the
#:   relay is still mid-exchange (the double-write the allow_no_answer comment
#:   warns about). test_wipe_notice.py pins the inequality.
REMOVAL_PROBE_TIMEOUT_S = 3.0
REMOVAL_FRAME_TIMEOUT_S = ANNOUNCE_TIMEOUT_S
REMOVAL_TOTAL_BUDGET_S = 25.0
REMOVAL_CLI_TIMEOUT_S = 35.0

#: ``value_state`` on an announce/copy: whether the owner holds a value for the
#: key. ``absent`` is the WIPE NOTICE (§5.5c, §4.3): the member deletes its
#: copy by provenance and acks the deletion — the one ending the copy path has
#: short of rotation, and the shape that makes a delete "just another announce
#: recomputed on the next contact" (offline members get it on reconnect, never
#: a queued frame that can be lost).
VALUE_STATE_PRESENT = "present"
VALUE_STATE_ABSENT = "absent"

#: The selection marks of §4.2, owner-side and per (network, key), kept in the
#: sync document beside the generations they serve. ``sync`` — the operator's
#: standing "send this to approved nodes" mark, joined to every approved
#: device's copy-set by default. ``local-only`` — never crosses; the one mark a
#: candidate list must not soften, so the offer drops such keys ENTIRELY rather
#: than offering them off-by-default, and the serve paths refuse a grant that
#: raced the mark (§4.2's kill switch, enforced where the value would move).
MARK_SYNC = "sync"
MARK_LOCAL_ONLY = "local-only"
MARKS: frozenset[str] = frozenset({MARK_SYNC, MARK_LOCAL_ONLY})

#: The classes whose values are COPIED, by the §2.1 mechanism mapping ("classes
#: 2/4 = copy; 3/5(+6b) = broker; 1/6 = refuse"). ``api-key-static`` is class 4;
#: ``store-secret`` is class 2 — the encrypted ``lop secret`` store, re-sealed
#: under the receiving device's own key on arrival (§8.2's copy invariant).
#: Device-bound providers are excluded by NAME, not by this table: the placement
#: write refuses them at the door (``placement.refuse_device_bound``).
COPY_KINDS: frozenset[str] = frozenset({"api-key-static", SECRET_KIND})

#: A sanity bound on a class-2 copy's hex-encoded material as it arrives on the
#: wire. The store itself does not bound value length; a frame carrying megabytes
#: of "material" is already absurd, and the bound turns it into a dropped reply
#: rather than a multi-megabyte SQLite write behind one JSON parse.
_SECRET_HEX_MAX = 2 * 1024 * 1024

#: The provenance marker a received copy carries in its store row's data. It is
#: what makes the replace-sweep findable WITHOUT the sync state (a lost sidecar
#: must not accumulate rows), and it is the minimal form of §4.2 bound 4's
#: "origin/owner_device field or sidecar index on the receiving side" that S4's
#: wipe-by-provenance will read.
MESH_ORIGIN_KEY = "mesh_origin"

#: Durability markers a copy must NOT carry: they describe a LOCAL interaction
#: (a pending refresh POST, a provider refusal) that has no meaning on the
#: receiving device, and carrying them would poison the receiver's failover.
#: Spelled here rather than imported from ``providers.auth_store`` for the
#: package's stdlib-at-import rule; ``test_credentials_sync`` asserts the spellings
#: against the owning module so a rename fails a test, not production.
_TRANSIENT_MARKERS = ("grant_dead_at", "refresh_send_unconfirmed")

_DIGEST_PREFIX = "sha256:"
_DIGEST_HEX_LENGTH = 64


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def copies_by_class(kind: str) -> bool:
    """Whether credentials of ``kind`` are copied to holders, or broker-only.

    ONE table, because §4.2's mechanism mapping is one decision and a second
    copy of it is how a class silently gains or loses a copy path.
    """
    return kind in COPY_KINDS


def fingerprint(value: Any) -> str:
    """``sha256:<hex>`` over the canonical JSON of a copy's value payload.

    Canonical (sorted keys, tight separators) so both sides compute the SAME
    digest from the same payload across a JSON round trip — the digest is the
    announce's "is this the value you hold" test and the copy reply's integrity
    check, and both would be fooled by key order. ``""`` for a payload that
    cannot be canonicalised, which every caller treats as "no value": a digest
    that cannot be computed must not read as "unchanged".
    """
    try:
        canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        return ""
    return _DIGEST_PREFIX + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _bounded_digest(value: Any) -> str:
    """A digest a PEER sent, or ``""`` — the boundary every carried digest gets."""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text.startswith(_DIGEST_PREFIX):
        return ""
    hex_part = text[len(_DIGEST_PREFIX) :]
    if len(hex_part) != _DIGEST_HEX_LENGTH:
        return ""
    if any(character not in "0123456789abcdef" for character in hex_part):
        return ""
    return text


def _bounded_key(value: Any) -> str:
    """A placement key a state file or frame carried, or ``""``."""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    return text if 0 < len(text) <= 200 else ""


def _copyable_payload(data: Any) -> dict[str, Any] | None:
    """The copy-able projection of a store row's ``data``, or ``None``.

    ONE normalisation for both sides, so the owner's digest and the member's
    recomputation cannot disagree: transient markers and any origin marker the
    owner's own row happens to carry are dropped, the class type is stated, and
    a payload without a usable ``key`` is not copyable at all.
    """
    if not isinstance(data, dict):
        return None
    secret = data.get("key")
    if not isinstance(secret, str) or not secret:
        return None
    payload = {
        name: value
        for name, value in data.items()
        if name not in _TRANSIENT_MARKERS and name != MESH_ORIGIN_KEY
    }
    payload["type"] = "api_key"
    return payload


def read_copy_value(
    store: Any, key: str, entry: Any, *, root: Path | None = None
) -> dict[str, Any] | None:
    """``{"value", "digest", "updated_at"}`` for ``key``, or ``None``.

    TWO CLASSES, ONE SHAPE. A ``store-secret`` key (class 2) reads the key's
    record from THIS device's encrypted store through
    :func:`_read_secret_value` — a read that must not create the store (the
    provider-role namespace is refused on that store's own surface, so a name
    that cannot be copied cannot be keyed here either). An ``api-key-static``
    key reads the auth store:

    THE ROW PICK IS THE NEWEST ENABLED ROW of the key's class, and the direction
    is deliberate. ``AuthStore`` lets one provider hold several rows ("each key
    is its own row"), and the resolver rotates among them per session; a copy
    mirrors ONE value, so the engine must say which. The newest row is the
    operator's LATEST answer for the key — a re-login writes a new row, and a
    rotation pool's newest member is the one most recently proven alive — so
    "paste a new key" propagates without a second mechanism, where a first-row
    pick would pin every copy to the OLDEST row and go stale silently.
    """
    if str(entry.kind) == SECRET_KIND:
        return _read_secret_value(key, root)
    if str(entry.kind) != "api-key-static":
        return None
    provider = str(entry.provider or key)
    try:
        rows = store.list_credentials(provider)
    except Exception:  # noqa: BLE001 — an unreadable store holds nothing to copy
        logger.debug("credentials sync: value read failed for %s", key, exc_info=True)
        return None
    for row in reversed(rows):
        if str(getattr(row, "credential_type", "")) != "api_key":
            continue
        payload = _copyable_payload(getattr(row, "data", None))
        if payload is None:
            continue
        digest = fingerprint(payload)
        if not digest:
            continue
        return {
            "value": payload,
            "digest": digest,
            "updated_at": int(getattr(row, "updated_at", 0) or 0),
        }
    return None


def _secret_copy_payload(name: str, description: str, value: bytes) -> dict[str, Any]:
    """The copy-able projection of a class-2 record — ONE normalisation, both ends.

    The value is hex-encoded for the same reason the store's own payload is: a
    secret may be arbitrary binary, and hex round-trips with no padding mode to
    get wrong. The NAME rides inside the payload so the member can refuse a
    reply that does not name the key it asked for — defence in depth under the
    digest pin, never instead of it.
    """
    return {
        "type": SECRET_KIND,
        "name": name,
        "value": value.hex(),
        "description": description,
    }


def _read_secret_value(key: str, root: Path | None) -> dict[str, Any] | None:
    """The class-2 half of :func:`read_copy_value`, opened through the secrets seam.

    The store is opened WITHOUT ``create``: an announce read must never be the
    reason a secret store appears on a device, and a device with no store holds
    nothing to copy. The value comes from ``read_for_copy`` — a value read that
    does NOT touch ``last_used_at`` or the audit chain, because this runs on
    every sync tick purely to recompute a digest (see that method's docstring).
    """
    try:
        name = secret_name_from_key(key)
    except ValueError:
        return None
    from local_operator.network.credentials.forge.workers import is_worker_secret

    if is_worker_secret(name, root):
        # The one place a stored secret's value is read for another device, so this holds
        # for any caller that did not ask ``mark_for`` first.
        return None
    try:
        from local_operator.secrets import access

        store = access.open_store(root)
    except Exception:  # noqa: BLE001 — no store, no readable store: nothing to copy
        logger.debug("credentials sync: secret store for %s unavailable", key, exc_info=True)
        return None
    try:
        try:
            record, value = store.read_for_copy(name)
        except Exception:  # noqa: BLE001 — an absent or damaged record holds nothing
            logger.debug("credentials sync: secret read for %s failed", key, exc_info=True)
            return None
        payload = _secret_copy_payload(name, str(record.description or ""), value)
        digest = fingerprint(payload)
        if not digest:
            return None
        return {
            "value": payload,
            "digest": digest,
            "updated_at": int(getattr(record, "updated_at", 0) or 0),
        }
    finally:
        _close_quietly(store)


def _copied_token(meta: Mapping[str, Any]) -> bytes:
    """The secret's own bytes inside a class-2 copy payload (:func:`_secret_copy_payload`)."""
    return bytes.fromhex(str((meta.get("value") or {}).get("value") or ""))


def _oauth_scan(meta: Mapping[str, Any]) -> str:
    """:func:`github.oauth_token_scan` of the secret's value and description: both travel."""
    from local_operator.network.credentials.github import oauth_token_scan

    described = str((meta.get("value") or {}).get("description") or "").encode("utf-8", "replace")
    return oauth_token_scan(_copied_token(meta)) or oauth_token_scan(described)


def secret_oauth_scan(key: str, root: Path | None) -> str:
    """Why the copy refuses ``key``'s stored secret whatever its name, or ``""`` (share verb)."""
    meta = _read_secret_value(key, root) if is_secret_key(key) else None
    return _oauth_scan(meta) if meta is not None else ""


def _token_ruled_out(key: str, meta: Mapping[str, Any], root: Path | None) -> str:
    """Why this secret is known not to be copyable, without a call; ``""`` otherwise.

    For every secret, whether a GitHub OAuth token (what a ``gh`` login holds) is in it, or
    could not be ruled out; for a token-limited store secret also :func:`github.copy_ruled_out`,
    and the GitHub App key is never copyable at all.
    """
    from local_operator.network.credentials import github as github_mod

    if not is_secret_key(key):
        return ""
    if github_mod.is_app_secret_key(key):
        return github_mod.CODE_APP_NOT_SHAREABLE
    if _oauth_scan(meta):
        return "not_limited"
    if not github_mod.is_limited_token_secret_key(key):
        return ""
    return github_mod.copy_ruled_out(key, _copied_token(meta), root)


def _network_record(root: Path | None, network_id: str) -> Any:
    from local_operator.network import store as network_store

    for record in network_store.list_networks(root):
        if str(record.network_id) == network_id:
            return record
    return None


def _member_is_active(root: Path | None, network_id: str, device_id: str) -> bool:
    """Whether ``device_id`` is an ACTIVE member — the §8.1/§8.3 withholding rule.

    A copy is withheld from a non-active (removed, left, never-active) member
    however the request reached the handler: the epoch-secret rule extended to
    copies. The transport already refuses most of the ways such a request could
    arrive, and this is the check that does not depend on the transport's
    configuration to stay true.
    """
    if not device_id:
        return False
    record = _network_record(root, network_id)
    if record is None:
        return False
    member = record.member(device_id)
    return member is not None and bool(getattr(member, "active", False))


def _authenticated_sender(link: Any, frame: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """``(device, error_detail)``: WHO sent this, from the transport, never the frame.

    The member-side twin of ``MeshCredentialBroker._caller``'s rule: the
    handshake's ``link.device_id`` is the identity, the frame's ``from_device``
    is an assertion kept so a mismatch is refused by name. It is the member side,
    so the refusal is a plain error detail (no ``_refuse`` audit — nothing was
    lent, and an announce is a message about state, not a request for material).
    """
    authenticated = str(getattr(link, "device_id", "") or "")
    claimed = str(frame.get("from_device") or "")
    if not authenticated:
        return "", {
            "kind": "error",
            "code": "identity_mismatch",
            "key": "",
            "message": "this frame arrived on a link with no authenticated device; "
            "nothing was changed",
        }
    if claimed and claimed != authenticated:
        return authenticated, {
            "kind": "error",
            "code": "identity_mismatch",
            "key": "",
            "message": f"this frame named {claimed} as its sender but arrived from "
            f"{authenticated}; nothing was changed",
        }
    return authenticated, None


# ---------------------------------------------------------------------------
# The state document
# ---------------------------------------------------------------------------


def sync_path(network_id: str, root: Path | None = None) -> Path:
    """The state document's path. NEVER CREATES anything (placement's discipline)."""
    from local_operator.network.credentials import placement as placement_mod

    return placement_mod.credentials_root(root) / network_id / SYNC_FILENAME


@contextmanager
def _sync_lock(target: Path, *, root: Path) -> Iterator[None]:
    """The placement document's two-level lock, for the sync document.

    In-process RLock first, then the cross-process flock beside the file, because
    the two writers here are the same two the placement lock exists for: the
    relay's syncer thread and a CLI process (``lop network credentials`` only
    reads, but a future repair verb will write). Reusing ``placement``'s
    primitives rather than restating them keeps ONE wait bound and ONE refusal
    sentence for "another writer is changing credential state on this device".
    """
    from local_operator.network import store as network_store
    from local_operator.network.credentials import placement as placement_mod

    with network_store._write_lock(target):
        with placement_mod._cross_process_lock(target.parent / SYNC_LOCK_FILENAME, root=root):
            yield


class SyncState:
    """One network's sync document: generations, acks, and the applied map.

    NOTHING HERE IS MATERIAL. Generations and digests are fingerprints and
    counters; the ack ledger is who-holds-what-how-fresh; the applied map names a
    store ROW ID (class 4) or RECORD ID (class 2), never a value; the marks are
    the operator's two selection words. The one secret-shaped thing this module
    must never write down is the value itself, and it never does: the value
    travels on the authenticated link and lands in this device's own credential
    storage — for a class-4 copy, the same 0600 ``auth.db`` row a local login
    writes; a class-2 copy is re-sealed into ``secrets/`` under THIS device's
    own master key (design §8.2), which the S4 copy path now implements.
    """

    def __init__(self, network_id: str, *, root: Path | None = None) -> None:
        # Keep the placement dependency local, as in sync_path/save: importing
        # it elsewhere does not bind this constructor's function namespace.
        from local_operator.network.credentials import placement as placement_mod

        self.network_id = network_id
        self.root = placement_mod._config_root(root)
        #: ``{key: {"gen": int, "digest": str, "updated_at": int}}`` — owner side.
        self.generations: dict[str, dict[str, Any]] = {}
        #: ``{device_id: {key: {"gen", "digest", "at"[, "wiped": True]}}}``.
        #: A ``wiped: True`` row is an ENDING, not a copy: the member confirmed
        #: deleting by provenance, and nothing is owed that member for the key
        #: until a re-share re-announces it.
        self.acks: dict[str, dict[str, dict[str, Any]]] = {}
        #: ``{device_id: {key: {"gen", "digest", "at"}}}`` — copies SENT, not yet
        #: acknowledged. THE INVARIANT: ``owner_copy`` writes this row durably
        #: BEFORE any ``copy``/``in_sync`` answer leaves this device, because the
        #: member may store the value and lose its ack (a held reply, a link that
        #: died after the apply), and a removal derived from ``acks`` alone then
        #: owed that member nothing while it held a mesh-origin credential.
        #:
        #: A SEPARATE LEDGER, NOT A FAKED ACK, because the two claims differ:
        #: an ack row says what the member HOLDS and gates announces
        #: (``_ack_matches``); a dispatch row says only what was SENT. It never
        #: satisfies ``_ack_matches`` (reconcile keeps running until the real ack
        #: lands), it is settled only by an ack recorded at or past its
        #: generation, and a removal ending treats it as an open copy whose
        #: receipt says the delivery was never acknowledged.
        self.dispatched: dict[str, dict[str, dict[str, Any]]] = {}
        #: Local copy-instance CAS tokens, never sent to a peer. Credential byte
        #: generations can stay equal across wipe/re-copy, so an ending must also
        #: distinguish which dispatch/ACK instance existed before its request.
        self.copy_versions: dict[str, dict[str, dict[str, Any]]] = {}
        #: ``{key: {"gen", "digest", "owner_device", "row_id", "record_id", "at"}}``.
        self.applied: dict[str, dict[str, Any]] = {}
        #: ``{key: {"mark": str, "set_at": float}}`` — the §4.2 selection marks,
        #: owner-side, per (network, key). Kept here rather than in a second
        #: document because the serve paths that must read a mark (announce,
        #: copy, wipe) already hold THIS document's lock; a second registry for
        #: one policy would be a second writer to keep in step with this one.
        self.marks: dict[str, dict[str, Any]] = {}
        self._dirty = False

    # -- persistence ---------------------------------------------------------

    @property
    def path(self) -> Path:
        return sync_path(self.network_id, self.root)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": SYNC_SCHEMA,
            "network_id": self.network_id,
            "written_by": "",
            "written_at": time.time(),
            "generations": {key: dict(row) for key, row in sorted(self.generations.items())},
            "acks": {
                device: {key: dict(row) for key, row in sorted(by_key.items())}
                for device, by_key in sorted(self.acks.items())
            },
            "dispatched": {
                device: {key: dict(row) for key, row in sorted(by_key.items())}
                for device, by_key in sorted(self.dispatched.items())
                if by_key
            },
            "copy_versions": {
                device: {key: dict(row) for key, row in sorted(by_key.items())}
                for device, by_key in sorted(self.copy_versions.items())
                if by_key
            },
            "applied": {key: dict(row) for key, row in sorted(self.applied.items())},
            "marks": {key: dict(row) for key, row in sorted(self.marks.items())},
        }

    def save(self) -> Path:
        """Write the document, when something changed. The one writer.

        THE CALLER'S LOCK IS THE LOCK. ``mutate`` holds the two-level lock across
        the whole read-modify-write (the same shape ``PlacementDocument.save``
        has), so this method takes only the in-process ``_write_lock`` the staged
        write itself uses. It must NOT re-take the flock: the first draft did,
        and on macOS that self-deadlocks — flock locks belong to the open file
        DESCRIPTION, so a second ``open`` of the same lock file by the same
        process conflicts with the first and the nested acquire times out as
        "busy" (measured on this suite). A standalone writer goes through
        ``mutate``.
        """
        from local_operator.network import store as network_store
        from local_operator.network.credentials import placement as placement_mod

        if not self._dirty:
            return self.path
        placement_mod._ensure_private_dir(self.path.parent, root=self.root)
        return network_store._write_private_json(self.path, self.to_json())

    @classmethod
    def load(cls, network_id: str, root: Path | None = None) -> "SyncState":
        """Read the document, or an empty one. Never raises for a missing file.

        A corrupt row is DROPPED, not repaired: a generation that cannot be read
        falls back to a fresh one (the diff recomputes), a lost ack re-announces,
        a lost applied re-pulls. Every degraded path is the safe direction —
        more traffic, never a wrong apply — which is why dropping is honest here
        where the placement document instead refuses everything.
        """
        state = cls(network_id, root=root)
        try:
            raw = state.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return state
        try:
            payload = json.loads(raw)
        except ValueError:
            return state
        if not isinstance(payload, dict):
            return state
        generations = payload.get("generations")
        if isinstance(generations, dict):
            for key, row in generations.items():
                name = _bounded_key(key)
                if not name or not isinstance(row, dict):
                    continue
                gen = peer_int(row.get("gen"), maximum=GEN_CEILING)
                digest = _bounded_digest(row.get("digest"))
                # A row AT OR ABOVE the adoption bound is corruption, not a
                # counter: dropped like an unreadable one (review round 1,
                # R1's corrupt-state path), so it cannot pin the key.
                if gen <= 0 or gen >= GEN_SAFE_MAX:
                    continue
                state.generations[name] = {
                    "gen": gen,
                    "digest": digest,
                    "updated_at": peer_int(row.get("updated_at"), maximum=GEN_CEILING),
                }
        acks = payload.get("acks")
        if isinstance(acks, dict):
            for device, by_key in acks.items():
                device_id = str(device or "")
                if not device_id or not isinstance(by_key, dict):
                    continue
                for key, row in by_key.items():
                    name = _bounded_key(key)
                    if not name or not isinstance(row, dict):
                        continue
                    gen = peer_int(row.get("gen"), maximum=GEN_CEILING)
                    # Same corruption rule as the generations loop above.
                    if gen <= 0 or gen >= GEN_SAFE_MAX:
                        continue
                    state.acks.setdefault(device_id, {})[name] = {
                        "gen": gen,
                        "digest": _bounded_digest(row.get("digest")),
                        "at": peer_int(row.get("at"), maximum=GEN_CEILING),
                        **({"wiped": True} if row.get("wiped") is True else {}),
                    }
        dispatched = payload.get("dispatched")
        if isinstance(dispatched, dict):
            for device, by_key in dispatched.items():
                device_id = str(device or "")
                if not device_id or not isinstance(by_key, dict):
                    continue
                for key, row in by_key.items():
                    name = _bounded_key(key)
                    if not name or not isinstance(row, dict):
                        continue
                    gen = peer_int(row.get("gen"), maximum=GEN_CEILING)
                    digest = _bounded_digest(row.get("digest"))
                    # Same corruption rule as acks. Dropping a dispatch row is the
                    # one degraded path here that is NOT the safe direction (a
                    # removal could then miss that copy), so only a row that
                    # cannot be a real dispatch is dropped.
                    if gen <= 0 or gen >= GEN_SAFE_MAX or not digest:
                        continue
                    state.dispatched.setdefault(device_id, {})[name] = {
                        "gen": gen,
                        "digest": digest,
                        "at": peer_int(row.get("at"), maximum=GEN_CEILING),
                    }
        versions = payload.get("copy_versions")
        if isinstance(versions, dict):
            for device, by_key in versions.items():
                device_id = str(device or "")
                if not device_id or not isinstance(by_key, dict):
                    continue
                for key, row in by_key.items():
                    name = _bounded_key(key)
                    if not name or not isinstance(row, dict):
                        continue
                    revision = row.get("revision")
                    identity = row.get("identity")
                    if (
                        not isinstance(revision, int)
                        or isinstance(revision, bool)
                        or revision <= 0
                        or not isinstance(identity, str)
                        or len(identity) != 32
                        or any(char not in "0123456789abcdef" for char in identity)
                    ):
                        continue
                    if (
                        state.ack_for(device_id, name) is not None
                        or state.dispatch_for(device_id, name) is not None
                    ):
                        state.copy_versions.setdefault(device_id, {})[name] = {
                            "revision": revision,
                            "identity": identity,
                        }
        applied = payload.get("applied")
        if isinstance(applied, dict):
            for key, row in applied.items():
                name = _bounded_key(key)
                if not name or not isinstance(row, dict):
                    continue
                gen = peer_int(row.get("gen"), maximum=GEN_CEILING)
                # Same corruption rule: a dropped ``applied`` row makes this
                # device re-pull the key, which is the healing half of R1's
                # corrupt-member-state path.
                if gen <= 0 or gen >= GEN_SAFE_MAX:
                    continue
                state.applied[name] = {
                    "gen": gen,
                    "digest": _bounded_digest(row.get("digest")),
                    "owner_device": str(row.get("owner_device") or ""),
                    "row_id": peer_int(row.get("row_id"), maximum=GEN_CEILING),
                    # Class 2's record id is a string (the store's primary key),
                    # and it rides beside the int so one sidecar serves both
                    # classes. Bounded like every other carried string; the
                    # wipe does not TRUST it (it scans by provenance) — it is
                    # the fast path and the audit trail.
                    "record_id": str(row.get("record_id") or "")[:128],
                    "at": peer_int(row.get("at"), maximum=GEN_CEILING),
                }
        marks = payload.get("marks")
        if isinstance(marks, dict):
            for key, row in marks.items():
                name = _bounded_key(key)
                if not name or not isinstance(row, dict):
                    continue
                mark = str(row.get("mark") or "")
                if mark not in MARKS:
                    # An unknown mark is dropped toward the SAFE direction: an
                    # unmarked key is offered, never synced (§4.2's default is
                    # the needs-list, so dropping a `sync` mark copies LESS).
                    continue
                state.marks[name] = {
                    "mark": mark,
                    "set_at": peer_int(row.get("set_at"), maximum=GEN_CEILING),
                }
        state._dirty = False
        return state

    # -- owner-side accessors ------------------------------------------------

    def generation(self, key: str) -> dict[str, Any] | None:
        return self.generations.get(key)

    def record_generation(self, key: str, gen: int, digest: str, updated_at: int) -> None:
        self.generations[key] = {"gen": int(gen), "digest": digest, "updated_at": int(updated_at)}
        self._dirty = True

    def ack_for(self, device: str, key: str) -> dict[str, Any] | None:
        return (self.acks.get(device) or {}).get(key)

    # -- selection marks (§4.2) ----------------------------------------------

    def mark_for(self, key: str) -> str:
        """The operator's mark for ``key``: ``sync``/``local-only``/``""``.

        A forge worker's secret is local-only whatever was recorded. Answering here is what
        makes every reader of the mark withhold it, and turns a copy made before the worker
        was configured into a wipe.
        """
        from local_operator.network.credentials.forge.workers import worker_secret_state

        if worker_secret_state(key, self.root):
            return MARK_LOCAL_ONLY
        row = self.marks.get(key)
        return str(row.get("mark") or "") if isinstance(row, dict) else ""

    def record_mark(self, key: str, mark: str | None) -> None:
        """Set or clear one mark. ``None``/``""`` clears; anything else must be one of ``MARKS``."""
        if not mark:
            if self.marks.pop(key, None) is not None:
                self._dirty = True
            return
        if mark not in MARKS:
            raise ValueError(f"mark must be one of {', '.join(sorted(MARKS))} or absent")
        self.marks[key] = {"mark": mark, "set_at": time.time()}
        self._dirty = True

    def clear_applied(self, key: str) -> None:
        """Forget what this device held for ``key`` (the wipe's sidecar half).

        Safe by construction: a missing ``applied`` row only makes the next
        announce pull again, and the next contact re-announces anything still
        served — the same heal a dropped row gets at load.
        """
        if self.applied.pop(key, None) is not None:
            self._dirty = True

    def record_ack(
        self, device: str, key: str, *, gen: int, digest: str, at: float, wiped: bool = False
    ) -> None:
        """Record what a member holds — or, with ``wiped``, that it holds NOTHING.

        A late ack for an older generation is normally a reordering, not news —
        keeping it would regress the ledger and buy a pointless announce round.
        The exception (review round 1, Q-2) is the counter-reset edge: after the
        owner's generation row is lost, the member adopts the fresh counter DOWN
        to the number the owner now serves and acks it, and THAT ack carries the
        same digest as the row it supersedes. Refusing it (the old rule) left the
        ledger reading ``stale (gen 4 of 1)`` forever and re-announced every
        cycle; an equal digest is proof no value moved, so the ledger follows the
        member down. A lower gen with a DIFFERENT digest is still refused: that
        one can only be a reorder from before a value change, and the announce
        gate converges it.

        ``wiped`` is the wipe-ack form: the member deleted by provenance and is
        confirming the ENDING. It obeys the same monotonic rule (a late wipe-ack
        for an older generation must not overwrite a newer live copy that a
        re-share put back), and it is the only form allowed to REPLACE a live
        row: nothing is owed a member whose ledger says wiped until a re-share
        re-announces the key.
        """
        by_key = self.acks.setdefault(device, {})
        existing = by_key.get(key)
        if existing is not None and int(existing.get("gen") or 0) > int(gen):
            if str(existing.get("digest") or "") != str(digest or ""):
                return
        row: dict[str, Any] = {"gen": int(gen), "digest": digest, "at": float(at)}
        if wiped:
            row["wiped"] = True
        self._advance_copy_version(device, key)
        by_key[key] = row
        self._dirty = True
        # An ack recorded NOW, at or past what was sent, settles the dispatch: the
        # member confirmed holding it (or confirmed deleting it). An older ack
        # does not — the newer copy it was sent is still unconfirmed.
        sent = (self.dispatched.get(device) or {}).get(key)
        if sent is not None and int(gen) >= int(sent.get("gen") or 0):
            self._drop_dispatch(device, key)

    def dispatch_for(self, device: str, key: str) -> dict[str, Any] | None:
        return (self.dispatched.get(device) or {}).get(key)

    def record_dispatch(self, device: str, key: str, *, gen: int, digest: str, at: float) -> None:
        """Record that a copy of ``key`` at ``gen`` was SENT to ``device``.

        Never regresses: a lower generation (a reordered or legacy re-serve) keeps
        the higher row, because the higher copy is the one a removal must end.
        """
        by_key = self.dispatched.setdefault(device, {})
        existing = by_key.get(key)
        if existing is not None and int(existing.get("gen") or 0) > int(gen):
            return
        self._advance_copy_version(device, key)
        by_key[key] = {"gen": int(gen), "digest": str(digest or ""), "at": float(at)}
        self._dirty = True

    def copy_version(self, device: str, key: str) -> tuple[int, str] | None:
        """Read the copy token; only locked wipe planning initializes legacy metadata."""
        if self.ack_for(device, key) is None and self.dispatch_for(device, key) is None:
            return None
        row = (self.copy_versions.get(device) or {}).get(key)
        return (int(row["revision"]), str(row["identity"])) if row else None

    def _advance_copy_version(self, device: str, key: str) -> None:
        import uuid

        row = (self.copy_versions.get(device) or {}).get(key) or {}
        # One accepted local state transition, not a new bearer generation. The
        # nonce prevents ABA after lost metadata/counter reset; no wall clock is
        # used for identity or ordering, even if two sends have identical bytes.
        self.copy_versions.setdefault(device, {})[key] = {
            "revision": int(row.get("revision") or 0) + 1,
            "identity": uuid.uuid4().hex,
        }
        self._dirty = True

    def prepare_ending(self, device: str, key: str) -> tuple[int, str] | None:
        """Bind a planned wipe under mutate's lock; upgrade legacy rows once.

        Planning and snapshotting must be ONE transaction, before dialing or an
        earlier frame can let a re-copy race in. Old ledgers need an identity at
        that point, not a permanent inability to confirm deletion. Merely
        planning again must not change it; any accepted copy/ACK still does.
        """
        acked = self.ack_for(device, key)
        if self.dispatch_for(device, key) is None and (acked is None or acked.get("wiped")):
            return None
        if self.copy_version(device, key) is None:
            self._advance_copy_version(device, key)
        return self.copy_version(device, key)

    def record_ending(
        self,
        device: str,
        key: str,
        *,
        gen: int,
        digest: str,
        expected: tuple[int, str] | None,
    ) -> None:
        """Settle only the instance bound to the request, never an unbound ACK.

        The caller holds mutate's lock. None means no request correlation, not
        permission to guess using generation/digest or to snapshot at receipt.
        """
        if not self.ending_is_current(device, key, expected):
            return
        if self.ack_for(device, key) is not None or self.dispatch_for(device, key) is not None:
            self.record_ack(device, key, gen=gen, digest=digest, at=time.time(), wiped=True)

    def ending_is_current(self, device: str, key: str, expected: tuple[int, str] | None) -> bool:
        """The caller holds mutate's cross-process lock while testing/settling."""
        return expected is not None and self.copy_version(device, key) == expected

    def _drop_dispatch(self, device: str, key: str) -> None:
        by_key = self.dispatched.get(device)
        if by_key and by_key.pop(key, None) is not None:
            if not by_key:
                self.dispatched.pop(device, None)
            self._dirty = True

    def open_copies(self, device: str) -> list[dict[str, Any]]:
        """Every copy ``device`` may hold that no ending has confirmed, in key order.

        The union of live (un-``wiped``) ack rows and unsettled dispatch rows,
        each at the HIGHER of the two generations (the newest copy is the one to
        end). ``unacknowledged`` marks a copy known only from the dispatch side:
        sent, never confirmed held — so a receipt must not call it a confirmed
        copy, and must not call it absent either.
        """
        acked = self.acks.get(device) or {}
        sent = self.dispatched.get(device) or {}
        rows: list[dict[str, Any]] = []
        for key in sorted(set(acked) | set(sent)):
            live = acked.get(key)
            if not isinstance(live, dict) or live.get("wiped"):
                live = None
            dispatch = sent.get(key)
            best = live
            if dispatch is not None and (
                best is None or int(dispatch.get("gen") or 0) > int(best.get("gen") or 0)
            ):
                best = dispatch
            if best is None:
                continue
            gen = int(best.get("gen") or 0)
            digest = str(best.get("digest") or "")
            if gen <= 0 or not digest:
                continue
            rows.append(
                {
                    "key": key,
                    "gen": gen,
                    "digest": digest,
                    "unacknowledged": best is dispatch,
                }
            )
        return rows

    # -- member-side accessors ----------------------------------------------

    def applied_for(self, key: str) -> dict[str, Any] | None:
        return self.applied.get(key)

    def record_applied(
        self,
        key: str,
        *,
        gen: int,
        digest: str,
        owner_device: str,
        row_id: int,
        at: float,
        record_id: str = "",
    ) -> None:
        self.applied[key] = {
            "gen": int(gen),
            "digest": digest,
            "owner_device": owner_device,
            "row_id": int(row_id),
            "record_id": str(record_id or "")[:128],
            "at": float(at),
        }
        self._dirty = True


@contextmanager
def mutate(network_id: str, root: Path | None = None) -> Iterator[SyncState]:
    """Read-modify-write the state under its lock (``placement.mutate``'s shape).

    Network I/O NEVER happens inside this block: every caller computes under the
    lock, saves, and dials after — the non-stall property (§5.4) would not
    survive a peer's link deadline being held across this document's lock.
    """
    from local_operator.network.credentials import placement as placement_mod

    root = placement_mod._config_root(root)
    path = sync_path(network_id, root)
    with _sync_lock(path, root=root):
        state = SyncState.load(network_id, root=root)
        yield state
        state.save()


def needs_names(root: Path | None = None) -> frozenset[str]:
    """The secret names this device's pushed bundles declare — "the keys to set".

    Read through ``mcpdefs.state_rows``, the design's own pointer (§4.2), so the
    copy-set default and the push cannot disagree about which references exist:
    every ``ref:<NAME>`` an MCP server row declares is a name the approved node
    will need to run that row. A device with no MCP rows reports the empty set,
    and a document that cannot be read is the empty set too — the CLOSED
    direction, because a wrong needs-list would copy MORE, never less.
    """
    try:
        from local_operator.network import mcpdefs

        if root is None:
            from local_operator.paths import config_dir

            root = config_dir()
        rows = mcpdefs.state_rows(root)
    except Exception:  # noqa: BLE001 — unreadable is empty, the safe direction
        logger.debug("credentials sync: needs-list read failed", exc_info=True)
        return frozenset()
    names: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        for ref in row.get("refs") or []:
            if isinstance(ref, Mapping):
                ref_id = str(ref.get("id") or "")
                if ref_id:
                    names.add(ref_id)
    return frozenset(names)


def secret_mark_default(mark: str, name: str, needs: frozenset[str]) -> bool:
    """§4.2's default for one class-2 key: ``sync`` marks win, else the needs-list.

    The three postures, in the operator's own vocabulary: ``sync`` — joins every
    approved device's copy-set; ``local-only`` — never crosses (callers drop it
    before defaults apply; this answers False for completeness); unmarked — in
    the set exactly when the pushed bundles declare it. "Everything else is
    offered, not copied" is the caller's half: the key still appears on the
    join list, with ``share`` false, and only the reduce step or a mark changes
    that.
    """
    if mark == MARK_SYNC:
        return True
    if mark == MARK_LOCAL_ONLY:
        return False
    return name in needs


def _ensure_generation(state: SyncState, key: str, meta: Mapping[str, Any]) -> int:
    """The current generation for ``key``, bumped when the value moved.

    The change signal is BOTH halves of what the design names: the row's
    ``updated_at`` (the cheap metadata read §5.2 describes) and the value digest
    (which sees a same-millisecond rewrite the stamp cannot). A metadata-only
    touch therefore announces once and converges without a transfer — the
    member's digest comparison adopts the counter (§ reset edge above).
    """
    digest = str(meta.get("digest") or "")
    updated_at = int(meta.get("updated_at") or 0)
    row = state.generation(key)
    if row is None:
        state.record_generation(key, 1, digest, updated_at)
        return 1
    if str(row.get("digest") or "") != digest or int(row.get("updated_at") or 0) != updated_at:
        bumped = int(row.get("gen") or 1) + 1
        if bumped > GEN_CEILING:
            bumped = GEN_CEILING
        state.record_generation(key, bumped, digest, updated_at)
        return bumped
    return int(row.get("gen") or 1)


def _ack_matches(acked: Mapping[str, Any] | None, gen: int, digest: str) -> bool:
    """Whether this member's ack already names exactly this generation+value.

    A WIPED row never matches: it says the member holds NOTHING, so the same
    generation+digest arriving after a re-share must announce and pull again —
    matching it would leave the re-shared copy silently undelivered forever.
    """
    if not isinstance(acked, Mapping) or acked.get("wiped") is True:
        return False
    return int(acked.get("gen") or 0) == int(gen) and str(acked.get("digest") or "") == digest


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

_SYNC_ATTR = "_mesh_credential_sync"
_SYNC_CREATE_LOCK = threading.Lock()


class SyncEngine:
    """One relay's sync machinery: the owner exchange and the member pulls.

    Built lazily per relay (``sync_for_relay``) and shared by the tick step, the
    relay's peer handler, and the broker's dispatch — one object, so the
    per-member in-flight guards are one set and two overlapping ticks cannot
    double-announce.
    """

    def __init__(
        self,
        server: Any,
        *,
        root: Path | None = None,
        self_device: str = "",
        self_device_name: str = "",
        audit: Any = None,
        auth_store_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._server = server
        self._root = root
        self._self_device = self_device
        self._self_device_name = self_device_name
        self._audit = audit
        #: A test seam, like the broker's ``github_minter``: the cross-root cells
        #: hand the member's store in explicitly, because ``AuthStore`` derives
        #: its database from the ambient config root and a unit cell often runs
        #: both devices in one process. Production leaves it ``None``.
        self._auth_store_factory = auth_store_factory
        self._loop: Any = None
        #: Terminal once ``close`` runs: a cadence step that lands after the
        #: relay's stop hook must not start a fresh loop over a quiet device.
        self._closed = False
        self._guard = threading.Lock()
        self._inflight_members: set[str] = set()
        self._pulling: set[tuple[str, str]] = set()

    # -- lazy pieces ---------------------------------------------------------

    def _broker_loop(self) -> Any:
        with self._guard:
            if self._closed:
                raise RuntimeError("this relay's credential sync engine is closed")
            if self._loop is None:
                from local_operator.network.credentials.owner import _BrokerLoop

                self._loop = _BrokerLoop(self._self_device[-8:] or "sync")
            return self._loop

    def close(self) -> None:
        """Stop and join this engine's loop — a no-op when it never started one.

        The engine is created lazily (``sync_for_relay``) and starts its loop only
        when an exchange or a pull is first scheduled, so ``server.stop()`` on a
        device that never synced must not warn or create anything. ``_closed`` is
        still latched: a step that lands after the stop hook cannot resurrect the
        loop (the same reason ``_BrokerLoop`` latches its own closed flag).

        The loop object is RETAINED after close, not dropped: it holds the
        survivor handle and warning latch a second ``close`` needs for the
        idempotence ``_BrokerLoop.close`` already provides.
        """
        with self._guard:
            self._closed = True
            loop = self._loop
        if loop is None:
            return
        loop.close()

    def _store(self) -> Any:
        if self._auth_store_factory is not None:
            return self._auth_store_factory()
        from local_operator.providers.auth_store import AuthStore

        return AuthStore(config_dir=self._root)

    def _placement(self) -> Any:
        """This device's placement document, re-read per use (F2's discipline).

        Never cached: a share that arrives after the relay started, or a revoke
        made by a CLI process, must be seen by the very next exchange.
        """
        from local_operator.network.credentials import placement as placement_mod

        return placement_mod.PlacementDocument.resolve(self._root, self_device=self._self_device)

    def _audit_row(self, event: str, *, network_id: str = "", **fields: Any) -> None:
        """One audit record, best effort (the broker's own discipline).

        ``actor`` and ``network_id`` ride the row the way the owner's
        ``credential.copy`` sets them: a member-side row that leaves ``actor``
        at the dataclass default ``"self"`` reads as actor-less on the one
        surface an incident review reads (review round 1, N2).
        """
        if self._audit is None:
            return
        try:
            from local_operator.network.audit import AuditEvent

            self._audit.record(
                AuditEvent(
                    event=event,
                    network_id=network_id,
                    epoch=None,
                    actor=self._self_device,
                    actor_name=self._self_device_name,
                    actor_kind="device",
                    **fields,
                )
            )
        except Exception:  # noqa: BLE001 — a log that cannot be written is not a refusal
            pass

    # -- the owner side: announce --------------------------------------------

    def enqueue_owner_exchange(self, device_id: str) -> str:
        """Schedule one announce exchange for ``device_id``. NEVER blocks.

        The cheap gate runs synchronously (a placement read: does this device own
        ANY copy-eligible key this member holds?); the store reads and the dial
        run on the broker's loop. The per-member in-flight guard is what keeps a
        slow exchange from stacking behind the syncer's own floors — "no new
        floors" means the definitions cadence bounds this, and this bounds it
        again per member so a 30 s exchange cannot overlap the next tick.
        """
        if not device_id:
            return "in_sync"
        document = self._placement()
        if document is None:
            return "in_sync"
        owned = [
            key
            for key in document.keys_owned_by(self._self_device)
            if copies_by_class(str(document.entry(key).kind))
            and document.entry(key).is_holder(device_id)
        ]
        if not owned:
            # THE ENDING HALF OF THE GATE (§5.5c): a member whose grants were
            # all revoked still owes its wipes, and the owned-keys check above
            # would skip exactly that member. Read-only and small; the precise
            # answer is computed under the state lock in ``_pending_announces``.
            if not self._has_pending_wipes(document, device_id):
                return "in_sync"
        with self._guard:
            if device_id in self._inflight_members:
                return "in_flight"
            self._inflight_members.add(device_id)
        future = asyncio.run_coroutine_threadsafe(
            self._exchange_async(device_id), self._broker_loop().loop()
        )
        future.add_done_callback(lambda done: self._exchange_done(device_id, done))
        return "scheduled"

    async def _exchange_async(self, device_id: str) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._exchange_blocking, device_id)

    def _exchange_done(self, device_id: str, future: Any) -> None:
        with self._guard:
            self._inflight_members.discard(device_id)
        try:
            future.result()
        except Exception:  # noqa: BLE001 — a cadence step logs, never raises
            logger.debug("credentials sync: exchange for %s failed", device_id, exc_info=True)

    # -- the member side: placement convergence on the cadence ---------------

    def enqueue_placement_pull(self, device_id: str) -> str:
        """Schedule a bounded pull of the copies ``device_id`` owns HERE.

        THE CONVERGENCE HALF OF THE DESIGN'S §4, and the reason it rides the
        definitions tick: after a share lands, a member that only pulls on an
        explicit CLI invocation stays behind until somebody remembers to run it.
        One in-flight token per OWNER (not per key) bounds the work at one round
        trip per key per tick, and the tick's own 60 s member floor bounds the
        rest.

        ``in_sync`` is the honest answer when this device holds nothing that
        ``device_id`` owns — the step calls this for every member, and a member
        with no share must cost nothing.
        """
        if not device_id or device_id == self._self_device:
            return "in_sync"
        document = self._placement()
        if document is None:
            return "in_sync"
        keys: list[str] = []
        for key in document.keys_owned_by(device_id):
            entry = document.entry(key)
            if entry is None or not entry.is_holder(self._self_device):
                continue
            if copies_by_class(str(entry.kind)):
                keys.append(key)
        if not keys:
            return "in_sync"
        token = ("placement", device_id)
        with self._guard:
            if token in self._pulling:
                return "in_flight"
            self._pulling.add(token)
        future = asyncio.run_coroutine_threadsafe(
            self._pull_placement_async(device_id, keys), self._broker_loop().loop()
        )
        future.add_done_callback(lambda done: self._pull_done(token, done))
        return "scheduled"

    async def _pull_placement_async(self, owner: str, keys: list[str]) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._pull_placement_blocking, owner, keys)

    def _pull_placement_blocking(self, owner: str, keys: list[str]) -> None:
        """Pull each key serially: one owner, one dial, one key at a time.

        Serial rather than concurrent on purpose: these are copies of a handful of
        secrets from ONE peer, the links are shared, and a burst of concurrent
        requests against one relay is the load shape the copy bounds exist to
        avoid.
        """
        for key in keys:
            try:
                if self._holds_current_copy(owner, key):
                    # THE STEADY STATE COSTS NOTHING ON THE WIRE. This pull exists
                    # for a key the member does NOT hold yet (a share granted since
                    # the last pull); a value change on a key it already holds is
                    # the owner's ANNOUNCE to deliver. Before this guard every tick
                    # re-requested every held key with an empty announced digest,
                    # which can never match the held one, so the owner re-served
                    # each key as ``held + 1`` — measured on the live mesh as 5,491
                    # ``credential.copy`` rows a day for five unchanged values, a
                    # generation bump per key per 15 s tick, and (through the
                    # re-applied row's new id) one account-change notice per tick
                    # in every session on the member.
                    continue
                self._pull_blocking(owner, key, announced_gen=0, announced_digest="")
            except Exception:  # noqa: BLE001 — one key never aborts the rest
                logger.debug("credentials sync: placement pull %s failed", key, exc_info=True)

    def _holds_current_copy(self, owner: str, key: str) -> bool:
        """Whether this device already holds ``owner``'s copy of ``key``, locally.

        TWO HALVES, BOTH REQUIRED: the ``applied`` ledger names a copy from THIS
        owner with a digest, AND the copy is still in this device's own store
        (found by its origin marker, the same way the sweep and the wipe find
        it). The ledger alone is not enough — an operator who deleted the copy
        by hand would otherwise never be re-served, because the owner's ack row
        already says "synced" and it will not announce again. Any doubt (no
        ledger row, an unopenable store) answers ``False``, which costs one
        pull — the pre-guard behaviour — never a missed copy.
        """
        document = self._placement()
        if document is None:
            return False
        entry = document.entry(key)
        if entry is None:
            return False
        held = SyncState.load(document.network_id, root=self._root).applied_for(key)
        if not held or str(held.get("owner_device") or "") != owner:
            return False
        if not str(held.get("digest") or ""):
            return False
        return self._copy_present(owner, key, entry)

    def _copy_present(self, owner: str, key: str, entry: Any) -> bool:
        """Whether a copy of ``key`` from ``owner`` is in this device's store.

        Read-only, and it never creates a store: the class-2 half checks the
        store file first, exactly as the wipe does, because a presence probe
        must not be the reason a secret store appears.
        """
        if str(entry.kind) == SECRET_KIND:
            try:
                from local_operator.secrets.keys import store_path

                if not store_path(self._root).exists():
                    return False
                from local_operator.secrets import access

                store = access.open_store(self._root)
            except Exception:  # noqa: BLE001 — cannot tell: pull rather than guess
                return False
            try:
                record = store.describe(secret_name_from_key(key))
                origin = getattr(record, "origin", None)
                return (
                    isinstance(origin, dict)
                    and str(origin.get("key") or "") == key
                    and str(origin.get("owner_device") or "") == owner
                )
            except Exception:  # noqa: BLE001 — an absent record is "not held"
                return False
            finally:
                _close_quietly(store)
        try:
            store = self._store()
        except Exception:  # noqa: BLE001 — cannot tell: pull rather than guess
            return False
        try:
            for row in store.list_credentials(str(entry.provider or key), include_disabled=True):
                origin = getattr(row, "data", {}).get(MESH_ORIGIN_KEY)
                if (
                    isinstance(origin, dict)
                    and str(origin.get("key") or "") == key
                    and str(origin.get("owner_device") or "") == owner
                ):
                    return True
            return False
        except Exception:  # noqa: BLE001 — cannot tell: pull rather than guess
            return False
        finally:
            _close_quietly(store)

    def _exchange_blocking(self, device_id: str) -> None:
        endings: dict[str, tuple[int, str] | None] = {}
        network_id, announces = self._pending_announces(device_id, endings=endings)
        if not announces:
            return
        link = self._server._ensure_link(device_id)  # noqa: SLF001 — the one dial seam
        if link is None:
            # Catch-up, never invalidate (§5.5a): the next contact recomputes.
            return
        for item in announces:
            frame = {
                "op": "net_broker",
                "kind": "announce",
                "network_id": network_id,
                "from_device": self._self_device,
                "from_device_name": self._self_device_name,
                "req": self._server._next_relay_req(),  # noqa: SLF001 — the relay's own counter
                **item,
            }
            # Local-only sidecar of the list, never spread into the wire frame.
            expected = endings.get(str(item.get("key") or ""))
            try:
                reply = link.request(frame, timeout=ANNOUNCE_TIMEOUT_S)
            except Exception:  # noqa: BLE001 — one member's link is that member's problem
                logger.debug("credentials sync: announce to %s failed", device_id, exc_info=True)
                return
            detail = reply.get("detail") if isinstance(reply, dict) else None
            if not isinstance(detail, dict) or str(detail.get("kind") or "") == "error":
                # A refusal is an answer, not a flap: leave it to the next tick,
                # whose floors the syncer already owns.
                logger.debug("credentials sync: announce to %s answered %s", device_id, detail)
                return
            if str(item.get("value_state") or "") == VALUE_STATE_ABSENT:
                self._record_wipe_reply(network_id, device_id, item, detail, expected=expected)

    def _record_wipe_reply(
        self,
        network_id: str,
        device_id: str,
        item: Mapping[str, Any],
        detail: Mapping[str, Any],
        *,
        expected: tuple[int, str] | None,
    ) -> None:
        """Record a wipe the member CONFIRMED on the announce's own reply.

        WHY THE REPLY IS THE ACK. An un-approved member cannot open a frame to
        its owner — the transport gates ``net_broker`` on the sender's
        ``broker_credential`` capability, which a deactivated member row no
        longer carries — so the one channel left is the ANSWER to the request
        this owner dialled, and the member answers it AFTER deleting. A reply
        that does not claim the wipe (a local delete that failed, an older
        build) is left to the next tick, which recomputes the notice.
        """
        if str(detail.get("action") or "") != "wiped":
            return
        key = _bounded_key(item.get("key"))
        gen = peer_int(item.get("gen"), maximum=GEN_CEILING)
        digest = _bounded_digest(item.get("digest"))
        if not key or gen <= 0 or not digest:
            return
        try:
            with mutate(network_id, self._root) as state:
                # The reply ends the instance that existed BEFORE this request,
                # not a re-copy sent/applied while its answer was in flight.
                state.record_ending(device_id, key, gen=gen, digest=digest, expected=expected)
        except Exception:  # noqa: BLE001 — a lost confirmation is retried next tick
            logger.debug("credentials sync: wipe confirmation for %s lost", key, exc_info=True)

    def _pending_announces(
        self, device_id: str, *, endings: dict[str, tuple[int, str] | None] | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        """The frames this member is owed, computed under the lock.

        TWO KINDS, AND THE ENDINGS GO FIRST — BUT ONLY THEIR OWN KEY'S FLOW.
        A WIPE notice (``value_state`` ``absent``) is owed for every ledger row
        that is not already ``wiped`` and whose key this owner will no longer
        serve that member — unshared, value deleted, marked ``local-only``, or
        the member stopped being active (§5.5c: the ending reaches a removed
        member, where a copy would be withheld; a wipe is bounded by the marker
        it deletes, never by the grant it outlives). Positive announces ride
        the SAME pass for every other key — owned here, copy-eligible, held by
        this member, value readable, not ``local-only``, and the member's ack
        does not already name this generation+digest — because one shared cap
        with a wipes-only return starved every other key's updates indefinitely
        for any member that cannot confirm a wipe (a pre-S4 build answers
        receipt-only; review round 1, M2). Each kind carries its OWN cap, so a
        member owing more wipes than one exchange carries still gets its
        positives on the same tick, and a wipe is never buried: the wipes lead
        the frame list.
        """
        document = self._placement()
        if document is None:
            return "", []
        network_id = str(document.network_id)
        active = _member_is_active(self._root, network_id, device_id)
        with mutate(network_id, self._root) as state:
            wipes = self._pending_wipes(document, state, device_id, active=active, endings=endings)
            if not active:
                return network_id, wipes
            announces: list[dict[str, Any]] = list(wipes)
            wiped_keys = {str(frame.get("key") or "") for frame in wipes}
            positives = 0
            for key in document.keys_owned_by(self._self_device):
                if key in wiped_keys:
                    continue
                entry = document.entry(key)
                if not copies_by_class(str(entry.kind)) or not entry.is_holder(device_id):
                    continue
                if state.mark_for(key) == MARK_LOCAL_ONLY:
                    # THE KILL SWITCH, enforced where the value would move: a
                    # grant that raced the mark (or predates it) cannot copy,
                    # and the ledger row it left behind turns into a wipe.
                    continue
                meta = self._read_value(key, entry)
                # A token GitHub last rejected is not offered again until a check of it
                # succeeds. Its earlier copies stay: it may only have expired.
                if meta is None or _token_ruled_out(key, meta, self._root):
                    continue
                gen = _ensure_generation(state, key, meta)
                digest = str(meta.get("digest") or "")
                if not digest or _ack_matches(state.ack_for(device_id, key), gen, digest):
                    continue
                announces.append(
                    {
                        "key": key,
                        "gen": gen,
                        "digest": digest,
                        "value_state": VALUE_STATE_PRESENT,
                    }
                )
                positives += 1
                if positives >= ANNOUNCE_CAP:
                    break
            return network_id, announces

    def _pending_wipes(
        self,
        document: Any,
        state: SyncState,
        device_id: str,
        *,
        active: bool,
        endings: dict[str, tuple[int, str] | None] | None = None,
    ) -> list[dict[str, Any]]:
        """The wipe frames owed to ``device_id``, in key order, capped.

        A ledger row is owed a wipe unless this owner would still SERVE the key
        to this member right now: still owned here, still copy-eligible, still
        held, value readable, not marked ``local-only``. The serveability check
        costs one store read per candidate key, bounded by the ledger and only
        for keys the positive path is not already serving.
        """
        # A lost delivery ACK does not end the owner's duty to wipe a copy it
        # sent. Use the same conservative union as member removal, without ever
        # letting a dispatch count as an ACK or bypass the serveability guard.
        from local_operator.network.credentials.forge.workers import worker_secret_state

        wipes: list[dict[str, Any]] = []
        for row in state.open_copies(device_id):
            key = str(row["key"])
            digest = str(row.get("digest") or "")
            gen = int(row.get("gen") or 0)
            if gen <= 0 or not digest:
                continue
            if active:
                entry = document.entry(key)
                if (
                    entry is not None
                    and str(entry.owner_device) == self._self_device
                    and copies_by_class(str(entry.kind))
                    and entry.is_holder(device_id)
                    and state.mark_for(key) != MARK_LOCAL_ONLY
                    # Settings too damaged to say which secrets are a worker's stop new
                    # copies (``_read_value`` is empty then), but end none that are out.
                    and (
                        worker_secret_state(key, self._root) is None
                        or self._read_value(key, entry) is not None
                    )
                ):
                    continue
            expected = state.prepare_ending(device_id, key)
            if endings is not None:
                endings[key] = expected
            wipes.append(
                {"key": key, "gen": gen, "digest": digest, "value_state": VALUE_STATE_ABSENT}
            )
            if len(wipes) >= ANNOUNCE_CAP:
                break
        return wipes

    def _has_pending_wipes(self, document: Any, device_id: str) -> bool:
        """Cheap gate half: does this member's ledger owe an ENDING (§5.5c)?

        A live, un-wiped ACK row, not arbitrary metadata or a dispatch-only
        row, is this gate's ending candidate. This is reached when the owned-keys check found
        nothing to SERVE; the precise per-key decision runs under the state lock
        in ``_pending_wipes``. A state that cannot be read answers no: an
        unreadable document must not spin a dial per member per tick.
        """
        try:
            state = SyncState.load(str(document.network_id), root=self._root)
        except Exception:  # noqa: BLE001 — unreadable state: nothing owed
            return False
        return bool(state.open_copies(device_id))

    def deliver_removal_endings(self, device_id: str) -> dict[str, int]:
        """The endings a MEMBER REMOVAL owes, delivered while it is still contactable.

        WHY THIS EXISTS (review round 1, Q1). The definitions tick never runs for
        a member that stopped being ``active`` — that is the whole point of the
        tombstone — so ``member rm`` is the LAST moment an owner exchange with
        this device is possible at all, and the measured removal path left every
        copied store secret usable on the removed device with no wipe attempt and
        no sentence. This is that path's own bounded exchange, run by
        ``_ctl_member_rm`` BEFORE the tombstone is written (afterwards
        ``_ensure_link_with_reason`` refuses the dial BY DESIGN — a tombstoned
        member is never contacted again).

        EVERY un-``wiped`` ledger row is an ending here, whatever the key's
        serveability: the member's whole membership ends, so the generic
        ``_pending_wipes`` serveability check — which excludes keys still served —
        would wrongly skip exactly the copies a removal must end. The frames are
        the same per-key ``absent`` announces the tick carries, sent once, now.

        Bounded: one dial (probe-bounded), then at most ``ANNOUNCE_CAP`` frames
        inside ``REMOVAL_TOTAL_BUDGET_S``; every give-up is REPORTED, in two
        classes because they mean different things (review round 2, F1):
        ``timed_out`` — an attempt whose answer did not arrive inside the frame
        bound, where the member may still be completing the delete — counts
        separately from the rows never contacted (no link, error answer, or
        budget spent), because for a removed member there is no next contact to
        reconcile either fact. The caller turns ``copies``/``wiped``/
        ``timed_out`` into the removal receipt's ending sentences — the open
        state is visible rather than silent (§2.3's discipline), and the
        TIMEOUT wording is not the unreachable wording.

        THE LEDGER ROW LEFT OPEN MEANS "NOT CONFIRMED", NEVER "still there":
        after a removal nothing will ever contact this member again, so the row
        can only record what an answer proved; a timed-out exchange may already
        have ended the copy on the member. The receipt carries which flavour
        this was; the ledger deliberately does not guess.
        """
        from local_operator.network.credentials import placement as placement_mod

        document = self._placement()
        if document is None or not device_id:
            return {"copies": 0, "wiped": 0, "timed_out": 0, "unacknowledged": 0}
        network_id = str(document.network_id)
        endings: dict[str, tuple[int, str] | None] = {}
        # ACKed and merely dispatched copies both remain owed an ending; a lost
        # delivery ACK cannot remove that duty or turn dispatch into confirmation.
        # Build the whole list AND its local identities in one transaction. A
        # dial or an earlier send may race a re-copy; neither may rebind a wipe
        # already planned. Legacy identities are durable before any frame leaves.
        # Use mutate's exact lock/load/save transaction, but catch only the
        # load itself. A lock/setup refusal is not an unreadable ledger: zero
        # would let member removal strand copies without their final ending.
        root = placement_mod._config_root(self._root)
        with _sync_lock(sync_path(network_id, root), root=root):
            try:
                state = SyncState.load(network_id, root=root)
            except Exception:  # noqa: BLE001 — only the unreadable-ledger early receipt
                return {"copies": 0, "wiped": 0, "timed_out": 0, "unacknowledged": 0}
            open_rows = state.open_copies(device_id)
            unacknowledged = sum(1 for row in open_rows if row["unacknowledged"])
            pending: list[dict[str, Any]] = [
                {
                    "key": row["key"],
                    "gen": row["gen"],
                    "digest": row["digest"],
                    "value_state": VALUE_STATE_ABSENT,
                }
                for row in open_rows
            ]
            for item in pending[:ANNOUNCE_CAP]:
                key = str(item["key"])
                endings[key] = state.prepare_ending(device_id, key)
            state.save()
        if not pending:
            return {"copies": 0, "wiped": 0, "timed_out": 0, "unacknowledged": 0}
        link, _reason = self._server._ensure_link_with_reason(  # noqa: SLF001 — the one dial seam
            device_id, probe_timeout_s=REMOVAL_PROBE_TIMEOUT_S
        )
        if link is None:
            return {
                "copies": len(pending),
                "wiped": 0,
                "timed_out": 0,
                "unacknowledged": unacknowledged,
            }
        confirmed = 0
        timed_out = 0
        attempted = 0
        deadline = time.monotonic() + REMOVAL_TOTAL_BUDGET_S
        for item in pending[:ANNOUNCE_CAP]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # NOT ATTEMPTED, so NOT timed-out: these rows keep the
                # "could NOT be confirmed" meaning — nothing was ever sent.
                logger.debug(
                    "credentials sync: removal ending budget spent for %s; "
                    "%d row(s) not attempted",
                    device_id,
                    len(pending[:ANNOUNCE_CAP]) - attempted,
                )
                break
            frame = {
                "op": "net_broker",
                "kind": "announce",
                "network_id": network_id,
                "from_device": self._self_device,
                "from_device_name": self._self_device_name,
                "req": self._server._next_relay_req(),  # noqa: SLF001 — the relay's own counter
                **item,
            }
            attempted += 1
            # THE WAIT IS CLAMPED BY THE BUDGET (review round 3, F2): checking
            # the budget only BEFORE a frame left the loop's true envelope at
            # budget + one full frame (25 + 10 = 35 s, and 38 s with the
            # probe) — one frame bound past the caller's wait, i.e. a window
            # where the CLI would fall back to the local write mid-exchange.
            # Clamping means the loop can never outrun REMOVAL_TOTAL_BUDGET_S,
            # so the envelope is probe + budget and the caller's wait covers it
            # by construction (pinned in test_wipe_notice.py).
            expected = endings.get(str(item.get("key") or ""))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            wait_s = min(REMOVAL_FRAME_TIMEOUT_S, remaining)
            try:
                reply = link.request(frame, timeout=wait_s)
            except Exception:  # noqa: BLE001 — the link itself is failing; stop the run
                # NOT the timed-out class: the measured give-up is ``None`` below
                # (the wait expiring), while an exception here is the send/wait
                # machinery failing and the rest of the frames would ride the same
                # broken link. The rows left unattempted stay "could NOT be
                # confirmed" — nothing was proven sent — and the ordering keeps a
                # programming-error raise from silently counting as a soft timeout.
                logger.debug(
                    "credentials sync: removal ending for %s failed on the link",
                    item.get("key"),
                    exc_info=True,
                )
                break
            if reply is None:
                # THE GIVE-UP THAT IS NOT SILENT (F1): ``request`` returns None
                # when its wait expires (or the send failed), and in the measured
                # shape the member was still deleting — so this counts in the
                # may-still-complete class the receipt renders.
                logger.debug(
                    "credentials sync: removal ending for %s timed out (bound %ss)",
                    item.get("key"),
                    REMOVAL_FRAME_TIMEOUT_S,
                )
                timed_out += 1
                continue
            detail = reply.get("detail") if isinstance(reply, dict) else None
            if not isinstance(detail, dict) or str(detail.get("kind") or "") == "error":
                logger.debug(
                    "credentials sync: removal ending for %s answered %s",
                    item.get("key"),
                    detail,
                )
                continue
            if str(detail.get("action") or "") == "wiped":
                self._record_wipe_reply(network_id, device_id, item, detail, expected=expected)
                confirmed += 1
        # THE LEDGER IS THE COUNT, not the replies: ``_record_wipe_reply`` swallows
        # a lost write, and the receipt must say what the ledger will show a reader.
        try:
            after = SyncState.load(network_id, root=self._root)
            still_open = after.open_copies(device_id)
            wiped = max(0, len(pending) - len(still_open))
            unacknowledged = sum(1 for row in still_open if row["unacknowledged"])
        except Exception:  # noqa: BLE001 — the reply count is the best datum left
            wiped = confirmed
        return {
            "copies": len(pending),
            "wiped": wiped,
            "timed_out": timed_out,
            "unacknowledged": unacknowledged,
        }

    def _read_value(self, key: str, entry: Any) -> dict[str, Any] | None:
        """Read the owner's value for a copy, via the owner's own store.

        The store object is opened per read and closed in ``finally``: the
        syncer thread is long-lived and must not leak a SQLite handle per tick.
        """
        from local_operator.network.credentials import github as github_mod

        if github_mod.is_app_secret_key(key):
            # The GitHub App key stays on this device: never announced, and an
            # earlier copy is owed a wipe on the next pass.
            return None
        try:
            store = self._store()
        except Exception:  # noqa: BLE001 — an unopenable store holds nothing
            return None
        try:
            meta = read_copy_value(store, key, entry, root=self._root)
        finally:
            _close_quietly(store)
        # A GitHub token known not to be limited has no copyable value, so it is not
        # announced and a copy delivered earlier is owed a wipe, exactly as for a key
        # marked local-only.
        if meta is not None and _token_ruled_out(key, meta, self._root) == "not_limited":
            return None
        return meta

    # -- the member side: announce in, apply, ack out ------------------------

    def on_announce(self, link: Any, frame: Mapping[str, Any]) -> dict[str, Any]:
        """Serve an ``announce`` (member side). Validates, schedules, replies.

        THE PULL IS NOT DONE HERE. This runs on the member's slow-op worker:
        scheduling the pull on the broker's loop and answering "noted" keeps a
        busy member from ever missing its own sync (§5.4 property 2), and a pull
        lost to a crash is recomputed on the next contact (§5.1) — nothing here
        is a queue that can be lost.
        """
        by, refusal = _authenticated_sender(link, frame)
        if refusal is not None:
            return refusal
        key = _bounded_key(frame.get("key"))
        gen = peer_int(frame.get("gen"), maximum=GEN_CEILING)
        digest = _bounded_digest(frame.get("digest"))
        value_state = str(frame.get("value_state") or VALUE_STATE_PRESENT)
        if not key or gen <= 0 or not digest:
            return _sync_error(
                "malformed_announce",
                key,
                "the announcement carried no usable key, generation or digest; "
                "nothing was pulled",
            )
        if gen >= GEN_SAFE_MAX:
            # An owner at the adoption bound cannot be followed (review round
            # 1, R1's member-side belt): adopting its number would pin THIS
            # device the moment the owner runs out of headroom.
            return _sync_error(
                "generation_out_of_range",
                key,
                "the announced generation is outside the range this device serves; "
                "nothing was pulled",
            )
        document = self._placement()
        if document is None:
            return _sync_error(
                "unknown_key",
                key,
                "this device holds no sharing list, so the announcement names nothing "
                "here; nothing was pulled",
            )
        entry = document.entry(key)
        if value_state == VALUE_STATE_ABSENT:
            # THE WIPE NOTICE (§5.5c, §4.3 as-built), handled BEFORE the holder
            # checks because it must be handleable AFTER the grant is gone —
            # that is the whole point of a wipe. The ownership check still
            # gates it when an entry exists (a device cannot order a patch on
            # what it does not own here); when no entry exists (a removed
            # member whose placement is gone), the deletion is bounded instead
            # BY THE MARKER: only records whose provenance names the
            # authenticated sender are ever touched.
            if entry is not None and str(entry.owner_device) != by:
                return _sync_error(
                    "not_owner",
                    key,
                    f"the wipe notice for {key!r} arrived from a device that does "
                    "not own it on this device; nothing was deleted",
                )
            return self._wipe_now(by, key, gen, digest)
        if value_state != VALUE_STATE_PRESENT:
            return _sync_error(
                "malformed_announce",
                key,
                "the announcement carried an unknown value_state; nothing was pulled",
            )
        if entry is None:
            return _sync_error(
                "unknown_key",
                key,
                f"this device's sharing list has no entry for {key!r}; nothing was pulled",
            )
        if str(entry.owner_device) != by:
            return _sync_error(
                "not_owner",
                key,
                f"the announcement for {key!r} arrived from a device that does not own "
                "it on this device; nothing was pulled",
            )
        if not entry.is_holder(self._self_device):
            return _sync_error(
                "not_a_holder",
                key,
                f"this device does not hold {key!r} in this network; nothing was pulled",
            )
        if not copies_by_class(str(entry.kind)):
            return _sync_error(
                "not_copyable",
                key,
                f"{key!r} is not a copy-eligible credential; it stays on the brokering "
                "path and nothing was pulled",
            )
        self._schedule_pull(by, key, gen, digest)
        return {"kind": "ack", "key": key, "action": "noted"}

    def _schedule_pull(self, owner: str, key: str, gen: int, digest: str) -> None:
        token = (owner, key)
        with self._guard:
            if token in self._pulling:
                return
            self._pulling.add(token)
        future = asyncio.run_coroutine_threadsafe(
            self._pull_async(owner, key, gen, digest), self._broker_loop().loop()
        )
        future.add_done_callback(lambda done: self._pull_done(token, done))

    async def _pull_async(self, owner: str, key: str, gen: int, digest: str) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._pull_blocking, owner, key, gen, digest)

    def _pull_done(self, token: tuple[str, str], future: Any) -> None:
        with self._guard:
            self._pulling.discard(token)
        try:
            future.result()
        except Exception:  # noqa: BLE001 — a pull logs, never surfaces into a turn
            logger.debug("credentials sync: pull %s failed", token, exc_info=True)

    def pull_now(self, key: str) -> dict[str, Any]:
        """Pull ONE key from its owner, now, and report the bounded outcome.

        The member repair path's primitive: it is exactly the cadence pull
        (``_pull_blocking`` with a zero announcement, which recomputes from the
        owner's current generation), plus an answer a caller can print. No value
        crosses this boundary — only ``{ok, state, code}``, all three of which are
        safe in ``--json`` by construction.

        A REVOKED OR MISSING PLACEMENT IS AN ANSWER, NOT A RETRY. The caller runs
        this once per key per invocation; the owner's own generation/ack ledger is
        what makes a repeat harmless, and nothing here loops.
        """
        from local_operator.network.credentials import mcp_state

        document = self._placement()
        if document is None:
            return {"ok": False, "state": "unknown", "code": "no_placement"}
        entry = document.entry(key)
        if entry is None or not entry.is_holder(self._self_device):
            return {"ok": False, "state": "revoked", "code": "not_a_holder"}
        owner = str(entry.owner_device)
        if not owner or owner == self._self_device:
            # Nothing to pull: the value is already the local store's own row.
            return {"ok": False, "state": "synced", "code": "local_owner"}
        if not copies_by_class(str(entry.kind)):
            # Broker-only keys (OAuth) are validated by a grant borrow, never copied.
            return {"ok": False, "state": "unavailable", "code": "not_copyable"}
        outcome = self._pull_blocking(owner, key, announced_gen=0, announced_digest="")
        owner_name = str(entry.owner_device_name or "")
        if outcome in ("applied", "in_sync"):
            mcp_state.record(
                document.network_id,
                key,
                state="synced",
                owner_device=owner,
                owner_name=owner_name,
                root=self._root,
            )
            return {"ok": True, "state": "synced", "code": ""}
        if outcome == "offline":
            mcp_state.record(
                document.network_id,
                key,
                state="unavailable",
                code="owner_offline",
                owner_device=owner,
                owner_name=owner_name,
                root=self._root,
            )
            return {"ok": False, "state": "unavailable", "code": "owner_offline"}
        if outcome.startswith("refused:"):
            code = outcome.split(":", 1)[1]
            state = mcp_state.state_for_code(code) or "unavailable"
            mcp_state.record(
                document.network_id,
                key,
                state=state,
                code=code,
                owner_device=owner,
                owner_name=owner_name,
                root=self._root,
            )
            return {"ok": False, "state": state, "code": code}
        return {"ok": False, "state": "unknown", "code": "no_answer"}

    def _wipe_now(self, owner: str, key: str, gen: int, digest: str) -> dict[str, Any]:
        """Delete this device's copies for ``key``, INLINE, and answer the notice.

        BY PROVENANCE, NEVER BY TRUST IN THE FRAME: only rows whose marker names
        the AUTHENTICATED sender (``origin.owner_device == owner``) and this key
        are touched — a wipe can never reach records another owner wrote, and the
        scan stays findable even when the ``applied`` sidecar was lost, the same
        property the apply-sweep keeps from the other side.

        WHY INLINE, when the pull is scheduled off this worker: the confirmation
        must ride THIS reply. An un-approved member cannot open a frame — its
        ``broker_credential`` capability went with the grant — so a wipe-ack sent
        as a fresh request is refused at the owner's door (measured), and the
        answer to the request the owner dialled is the only channel left. The
        work is local and bounded (two store scans, no dial, no transfer), so the
        §5.4 property that matters here — never a reader thread, never a wait on
        the network — holds; only the delete of a few rows runs here.
        """
        removed_auth = self._wipe_auth_copies(owner, key)
        removed_secrets = self._wipe_secret_copies(owner, key)
        if removed_auth is None or removed_secrets is None:
            # A scan that could not run proves nothing: answer receipt-only and
            # let the owner's next contact recompute the notice.
            return {"kind": "ack", "key": key, "action": "noted"}
        document = self._placement()
        network_id = str(document.network_id) if document is not None else ""
        if network_id:
            with mutate(network_id, self._root) as state:
                state.clear_applied(key)
            # THE ENDING IS A REVOKE, so the status surface must say so rather than
            # read as "never synced". The owner told this device its copy is gone;
            # the remedy is a new share, not a login on either side.
            from local_operator.network.credentials import mcp_state

            mcp_state.record(
                network_id,
                key,
                state="revoked",
                code="copy_revoked",
                owner_device=owner,
                root=self._root,
            )
        self._audit_row(
            "credential.copy_wiped",
            network_id=network_id,
            subject=owner,
            detail={
                "credential_key": key,
                "act": self._self_device,
                "sub": owner,
                "rows": removed_auth + removed_secrets,
            },
        )
        return {
            "kind": "ack",
            "key": key,
            "action": "wiped",
            "gen": gen,
            "digest": digest,
            "value_state": VALUE_STATE_ABSENT,
        }

    def _wipe_auth_copies(self, owner: str, key: str) -> int | None:
        """Delete this device's class-4 copies of ``key`` from ``owner``.

        ``None`` means the scan itself could not run (an unopenable store), and
        the caller must not claim a wipe on it; ``0`` means it ran and found
        nothing, which IS a wipe (nothing held is the ending asked for).
        """
        try:
            store = self._store()
        except Exception:  # noqa: BLE001 — an unopenable store proves nothing
            return None
        removed = 0
        try:
            for row in store.list_credentials(None, include_disabled=True):
                origin = getattr(row, "data", {}).get(MESH_ORIGIN_KEY)
                if not isinstance(origin, dict):
                    continue
                if str(origin.get("key") or "") != key:
                    continue
                if str(origin.get("owner_device") or "") != owner:
                    continue
                try:
                    store.delete_credential(int(getattr(row, "id", 0) or 0))
                    removed += 1
                except Exception:  # noqa: BLE001 — one row must not stop the rest
                    logger.debug("credentials sync: wipe of an auth row failed", exc_info=True)
            return removed
        except Exception:  # noqa: BLE001 — a failed scan claims nothing
            logger.debug("credentials sync: auth wipe scan failed", exc_info=True)
            return None
        finally:
            _close_quietly(store)

    def _wipe_secret_copies(self, owner: str, key: str) -> int | None:
        """Delete this device's class-2 copies of ``key`` from ``owner``.

        Same ``None`` contract as the class-4 half. A device with NO secret
        store answers 0 without opening one: it holds nothing, and a read must
        not be the reason a store appears (the announce reader's own rule).
        """
        try:
            from local_operator.secrets.keys import store_path

            if not store_path(self._root).exists():
                return 0
        except Exception:  # noqa: BLE001 — cannot tell: claim nothing
            return None
        try:
            from local_operator.secrets import access

            store = access.open_store(self._root)
        except Exception:  # noqa: BLE001 — no store openable: claim nothing
            return None
        removed = 0
        try:
            for record in store.list():
                origin = getattr(record, "origin", None)
                if not isinstance(origin, dict):
                    continue
                if str(origin.get("key") or "") != key:
                    continue
                if str(origin.get("owner_device") or "") != owner:
                    continue
                try:
                    store.delete(record.name)
                    removed += 1
                except Exception:  # noqa: BLE001 — one row must not stop the rest
                    logger.debug("credentials sync: wipe of a secret failed", exc_info=True)
            return removed
        except Exception:  # noqa: BLE001 — a failed scan claims nothing
            logger.debug("credentials sync: secret wipe scan failed", exc_info=True)
            return None
        finally:
            _close_quietly(store)

    def _pull_blocking(
        self, owner: str, key: str, announced_gen: int, announced_digest: str
    ) -> str:
        """One key's pull/apply/ack, off every responder thread.

        Returns a bounded outcome word, not a sentence: the cadence callers ignore
        it, and the explicit repair path (``pull_now``) needs to tell "we already
        hold this value" apart from "the owner refused" without inventing a
        second implementation of the same pull. Words: ``applied``, ``in_sync``,
        ``offline``, ``refused:<code>``, or ``""`` for a frame this build could
        not use (the next contact recomputes it).
        """
        document = self._placement()
        if document is None:
            return ""
        entry = document.entry(key)
        if (
            entry is None
            or str(entry.owner_device) != owner
            or not entry.is_holder(self._self_device)
            or not copies_by_class(str(entry.kind))
        ):
            return "refused:not_a_holder"
        state = SyncState.load(document.network_id, root=self._root)
        held = state.applied_for(key)
        if held is not None and str(held.get("owner_device") or "") != owner:
            # A DIFFERENT owner's copy of the same key name: not this entry's
            # history. (Two owners for one key cannot happen in one placement
            # document; this guards a rotated owner row mid-flight.)
            held = None
        held_gen = int(held.get("gen") or 0) if held else 0
        held_digest = str(held.get("digest") or "") if held else ""
        if held_digest and held_digest == announced_digest:
            # THE SAME VALUE: adopt the owner's counter (up OR down — the digest
            # proves no value moves) and confirm. This is the reset edge's cheap
            # path and the ordinary "metadata-only touch" path at once.
            self._adopt_counter(document.network_id, key, owner, announced_gen, announced_digest)
            return "in_sync"
        if held_digest and not self._copy_present(owner, key, entry):
            # The ledger names a copy the store no longer has (deleted by hand,
            # a lost store): claim nothing, so the owner serves the value again
            # rather than confirming bytes this device cannot produce.
            held_digest = ""
        link = self._server._ensure_link(owner)  # noqa: SLF001 — the one dial seam
        if link is None:
            return "offline"
        frame = {
            "op": "net_broker",
            "kind": "copy",
            "network_id": document.network_id,
            "from_device": self._self_device,
            "from_device_name": self._self_device_name,
            "req": self._server._next_relay_req(),  # noqa: SLF001
            "key": key,
            "gen": announced_gen,
            "held": held_gen,
            # ADDITIVE, and the owner's "adopt, don't re-serve" signal: an owner
            # whose current digest equals this answers ``in_sync`` with no value
            # and no generation bump. An older owner ignores the field and serves
            # as before; the member's apply then adopts an equal digest in place.
            "held_digest": held_digest,
        }
        try:
            reply = link.request(frame, timeout=COPY_TIMEOUT_S)
        except Exception:  # noqa: BLE001 — recomputed on the next contact
            logger.debug("credentials sync: copy request for %s failed", key, exc_info=True)
            return "offline"
        detail = reply.get("detail") if isinstance(reply, dict) else None
        return self.apply_copy_reply(
            key, detail, owner=owner, held_gen=held_gen, held_digest=held_digest
        )

    def apply_copy_reply(
        self,
        key: str,
        detail: Any,
        *,
        owner: str,
        held_gen: int = 0,
        held_digest: str = "",
    ) -> str:
        """Validate and apply one ``net_broker kind=copy`` reply.

        THE ONE APPLY PATH. The scheduled pull (``_pull_blocking``) and the
        CLI's direct fallback (``MeshCredentialClient.pull_copy_sync``) both end
        here, so a value applied by a ``--repair`` and one applied by the tick
        go through the same digest check, the same monotonicity rule, the same
        provenance write, the same ack and the same evidence row. A second copy
        of this sequence is how the two diverge on the day one of them is fixed.

        Returns the same bounded outcome words ``_pull_blocking`` documents.
        """
        from local_operator.network.credentials import mcp_state

        document = self._placement()
        if document is None:
            return ""
        entry = document.entry(key)
        if entry is None or str(entry.owner_device) != owner:
            return "refused:not_a_holder"
        from local_operator.network.credentials import github as github_mod

        if github_mod.is_app_secret_key(key):
            return f"refused:{github_mod.CODE_APP_NOT_SHAREABLE}"
        if (
            isinstance(detail, dict)
            and str(detail.get("kind") or "") == "in_sync"
            and held_digest
            and _bounded_digest(detail.get("digest")) == held_digest
        ):
            # THE OWNER CONFIRMED THE HELD VALUE (``owner_copy``'s adopt arm): no
            # bytes crossed, so nothing is written to the store — only the
            # counter is adopted, exactly as an equal-digest announce adopts it.
            served = peer_int(detail.get("gen"), maximum=GEN_CEILING)
            if 0 < served < GEN_SAFE_MAX:
                self._adopt_counter(document.network_id, key, owner, served, held_digest)
            return "in_sync"
        if not isinstance(detail, dict) or str(detail.get("kind") or "") != "copy":
            logger.debug("credentials sync: copy for %s answered %s", key, detail)
            code = str(detail.get("code") or "") if isinstance(detail, dict) else ""
            return f"refused:{code or 'unknown'}"
        if _bounded_key(detail.get("key")) != key:
            return ""
        value = detail.get("value")
        reply_digest = _bounded_digest(detail.get("digest"))
        if not isinstance(value, dict) or not reply_digest:
            return ""
        if fingerprint(value) != reply_digest:
            # INTEGRITY: the bytes do not match the digest that pins them. The
            # link is authenticated, so this is a build bug or a corrupted
            # payload — either way, nothing is written and the row says why.
            self._audit_row(
                "credential.copy_refused",
                network_id=document.network_id,
                subject=owner,
                detail={
                    "credential_key": key,
                    "act": self._self_device,
                    "sub": owner,
                    "reason": "digest_mismatch",
                },
            )
            return ""
        if str(detail.get("value_state") or VALUE_STATE_PRESENT) != VALUE_STATE_PRESENT:
            return ""
        served = peer_int(detail.get("gen"), maximum=GEN_CEILING)
        if served >= GEN_SAFE_MAX:
            # AN OWNER AT THE BOUND CANNOT BE FOLLOWED (review round 1, R1's
            # member-side belt): applying its number would pin this device, so
            # the reply is dropped whole.
            logger.debug(
                "credentials sync: %s served an out-of-range generation for %s", owner, key
            )
            return ""
        if served <= held_gen:
            # NEVER A VALUE ROLLBACK (§5.2's monotonicity rule): a generation at
            # or below what this device holds is dropped however it arrived.
            return "in_sync"
        if held_digest and reply_digest == held_digest:
            # THE SAME BYTES, RE-SERVED (an owner build without the adopt arm).
            # ``held_digest`` is only ever passed once the copy is proven
            # present in the store (``_pull_blocking``), so adopting is safe:
            # adopt the counter and keep the row this device already holds.
            # Re-writing it would insert a new row and sweep the old one, and
            # the new row id reads to every session's binding recorder as a
            # different credential — the per-tick notice the live mesh showed.
            self._adopt_counter(document.network_id, key, owner, served, reply_digest)
            return "in_sync"
        provenance = detail.get("provenance")
        if not isinstance(provenance, Mapping):
            provenance = None
        applied = self._apply_value(key, entry, value, owner, served, provenance=provenance)
        if applied is None:
            # NOTHING WAS WRITTEN, SO NOTHING IS HELD: a failed apply must not
            # be recorded or acked — the owner would stop announcing a value
            # this device never received, and the member would sit silently
            # behind (§5.1's recompute-on-contact is the repair, but only if
            # the ack was never sent).
            return "refused:apply_failed"
        row_id, record_id = applied
        with mutate(document.network_id, self._root) as editable:
            editable.record_applied(
                key,
                gen=served,
                digest=reply_digest,
                owner_device=owner,
                row_id=row_id,
                record_id=record_id,
                at=time.time(),
            )
        self._audit_row(
            "credential.copy_applied",
            network_id=document.network_id,
            subject=owner,
            detail={"credential_key": key, "act": self._self_device, "sub": owner, "gen": served},
        )
        self._send_ack(document.network_id, owner, key, served, reply_digest)
        # A SUCCESSFUL COPY APPLY IS A SYNCED STATE: it is the one durable proof
        # this device has that the key resolves here, and it replaces an older
        # expired/unauthorized/revoked row that the new value just disproved.
        mcp_state.record(
            document.network_id,
            key,
            state="synced",
            owner_device=owner,
            owner_name=str(entry.owner_device_name or ""),
            root=self._root,
        )
        return "applied"

    def _apply_value(
        self,
        key: str,
        entry: Any,
        value: Mapping[str, Any],
        owner: str,
        gen: int,
        *,
        provenance: Mapping[str, Any] | None = None,
    ) -> tuple[int, str] | None:
        """Write a received copy into THIS device's own store.

        Returns ``(row_id, record_id)`` — the class-4 row's integer id or the
        class-2 record's string id, one slot each — or ``None`` when nothing
        was written. ``None`` is load-bearing at the caller: a failed apply
        must not be recorded or acked as held, or the owner stops announcing a
        value this device never received; a not-applied pull is recomputed on
        the next contact (§5.1: nothing here is a queue that can be lost).

        ORDER, AND WHY: the new value is upserted FIRST and any superseded row
        is swept after, so a reader racing the apply sees the old value or the
        new one — never neither (§5.4 property 3). The sweep — and the wipe —
        find previous copies by the ORIGIN MARKER, not by the sidecar alone, so
        a lost sync document cannot accumulate rows on the member.

        CLASS 4 (``api-key-static``): the received payload IS a row's ``data``
        (the origin marker rides in it), so the write is the store's ordinary
        credential upsert — the same 0600 row a local login writes.

        CLASS 2 (``store-secret``): the value is re-sealed into THIS device's
        own encrypted store under ITS OWN master key, with the provenance
        marker inside the sealed payload — never the owner's key, never a
        plaintext file (§8.2's copy invariant). An existing record under the
        name is UPDATED: the default copy-set is the needs-list — keys the node
        is missing — so colliding with a LOCAL value is the operator's
        deliberate force-add, and "this device's value for this key" is what
        was asked for; refusing instead would leave a key the owner keeps
        announcing permanently un-acked.
        """
        if str(entry.kind) == SECRET_KIND:
            return self._apply_secret_value(key, value, owner, gen, provenance)
        if str(entry.kind) != "api-key-static":
            return None
        store = self._store()
        try:
            provider = str(entry.provider or key)
            payload = _copyable_payload(value)
            if payload is None:
                return None
            payload[MESH_ORIGIN_KEY] = {
                "owner_device": owner,
                "key": key,
                "gen": int(gen),
                "applied_at": time.time(),
            }
            new_row = store.upsert_credential(provider, payload)
            new_id = int(getattr(new_row, "id", 0) or 0)
            for row in store.list_credentials(provider, include_disabled=True):
                if int(getattr(row, "id", 0) or 0) == new_id:
                    continue
                origin = getattr(row, "data", {}).get(MESH_ORIGIN_KEY)
                if not isinstance(origin, dict):
                    continue
                if str(origin.get("key") or "") != key:
                    continue
                if str(origin.get("owner_device") or "") != owner:
                    continue
                try:
                    store.delete_credential(int(row.id))
                except Exception:  # noqa: BLE001 — a failed sweep must not fail the apply
                    logger.debug("credentials sync: sweep of row %s failed", row.id, exc_info=True)
            return new_id, ""
        except Exception:  # noqa: BLE001 — a failed apply is retried on the next contact
            logger.debug("credentials sync: apply for %s failed", key, exc_info=True)
            return None
        finally:
            _close_quietly(store)

    def _apply_secret_value(
        self,
        key: str,
        value: Mapping[str, Any],
        owner: str,
        gen: int,
        provenance: Mapping[str, Any] | None,
    ) -> tuple[int, str] | None:
        """The class-2 half of :func:`_apply_value`: re-seal into ``secrets/``.

        The store is opened WITH ``create``: unlike the owner's announce read
        (which must never be the reason a store appears), this call exists
        because a copy is arriving for exactly this device, and refusing to
        create the store would make the first copy of a node's life
        unappliable forever. What is NOT created is any derivation of the value
        outside the sealed store: the bytes go from the link into ``secrets/``
        in one write, under this device's own master key.
        """
        try:
            name = secret_name_from_key(key)
        except ValueError:
            return None
        from local_operator.network.credentials import github as github_mod

        if github_mod.is_app_secret_key(key):
            return None
        if str(value.get("name") or "") != name:
            # The payload must name the key it claims to be: defence in depth
            # under the digest pin — a reply mis-addressed at either end is
            # dropped whole rather than written under the wrong name.
            return None
        raw = value.get("value")
        if not isinstance(raw, str) or not raw or len(raw) > _SECRET_HEX_MAX:
            return None
        try:
            material = bytes.fromhex(raw)
        except ValueError:
            return None
        description = str(value.get("description") or "")
        origin: dict[str, Any] = {
            "owner_device": owner,
            "key": key,
            "gen": int(gen),
            "applied_at": time.time(),
        }
        owner_name = str((provenance or {}).get("owner_device_name") or "")
        if owner_name:
            origin["owner_device_name"] = owner_name
        try:
            from local_operator.secrets import access
            from local_operator.secrets.errors import SecretNotFound, SecretStoreError

            store = access.open_store(self._root, create=True)
        except Exception:  # noqa: BLE001 — no store openable: nothing is written
            logger.debug("credentials sync: secret store for apply failed", exc_info=True)
            return None
        try:
            try:
                store.describe(name)
                exists = True
            except SecretNotFound:
                exists = False
            except SecretStoreError:
                # NO STORE ON DISK YET is not an error for a WRITE path: the first
                # copy of a node's life is exactly this state, and the ``set``
                # below is what creates the store. Any OTHER read failure (a
                # damaged row, key trouble) re-raises — a blind ``set`` over an
                # unreadable record would destroy what it cannot read.
                from local_operator.secrets.keys import store_path

                if store_path(self._root).exists():
                    raise
                exists = False
            if exists:
                record = store.update(name, material, origin=origin)
            else:
                record = store.set(name, material, description=description, origin=origin)
            return 0, str(getattr(record, "record_id", "") or "")
        except Exception:  # noqa: BLE001 — a failed apply is retried on the next contact
            logger.debug("credentials sync: secret apply for %s failed", key, exc_info=True)
            return None
        finally:
            _close_quietly(store)

    def _adopt_counter(self, network_id: str, key: str, owner: str, gen: int, digest: str) -> None:
        """Move the held copy's counter to ``gen`` and ack it — no value moves.

        THE ONE ADOPT, shared by the three paths that prove equal bytes (an
        equal-digest announce, the owner's ``in_sync`` copy answer, and a
        re-served copy whose digest matches what is held). Up OR down: the
        digest is the proof no value rolls back, which is the reset edge's
        rule. The held ``row_id``/``record_id`` are carried forward untouched,
        because the store row they name is the one still serving.
        """
        with mutate(network_id, self._root) as editable:
            held = editable.applied_for(key) or {}
            if int(held.get("gen") or 0) != int(gen) or str(held.get("digest") or "") != digest:
                editable.record_applied(
                    key,
                    gen=gen,
                    digest=digest,
                    owner_device=owner,
                    row_id=int(held.get("row_id") or 0),
                    record_id=str(held.get("record_id") or ""),
                    at=time.time(),
                )
        self._send_ack(network_id, owner, key, gen, digest)

    def _send_ack(self, network_id: str, owner: str, key: str, gen: int, digest: str) -> None:
        """Tell the owner what this device holds now. Best effort, never blocking."""
        if gen <= 0 or not digest:
            return
        if self._server is None:
            # The CLI's direct fallback has a client dialer but no relay server:
            # the value is applied and recorded, and the owner's ledger closes on
            # its next announce (the recompute-on-contact rule, §5.1).
            return
        link = self._server._ensure_link(owner)  # noqa: SLF001 — the one dial seam
        if link is None:
            return
        frame = {
            "op": "net_broker",
            "kind": "ack",
            "network_id": network_id,
            "from_device": self._self_device,
            "from_device_name": self._self_device_name,
            "req": self._server._next_relay_req(),  # noqa: SLF001
            "key": key,
            "gen": gen,
            "digest": digest,
        }
        try:
            link.request(frame, timeout=ANNOUNCE_TIMEOUT_S)
        except Exception:  # noqa: BLE001 — the next announce recomputes the need
            logger.debug("credentials sync: ack for %s failed", key, exc_info=True)


def sync_for_relay(server: Any) -> SyncEngine | None:
    """The engine for ``server``, built on first need and kept — or ``None``.

    ``None`` when the relay has no identity or no root: nothing can be synced
    from a device that does not know who it is, and the member-side announce
    handler answers such a frame with its own error rather than crashing a
    reader.
    """
    if server is None:
        return None
    root = getattr(server, "root", None)
    identity = getattr(server, "identity", None)
    self_device = str(getattr(identity, "device_id", "") or "")
    if root is None or not self_device:
        return None
    with _SYNC_CREATE_LOCK:
        # THE STOP CHECK IS INSIDE THE LOCK THE HOOK TAKES (review round 1, R1-1).
        # Outside it, an accessor that passed just before ``_stop`` was set could
        # still build and stash after ``stop_engine_for_relay`` read the stash; the
        # step's in-flight exchange then started a loop on a relay that can never
        # restart. Same shape as ``ensure_syncer``/``stop_syncer`` under
        # ``_syncer_lock``.
        stop = getattr(server, "_stop", None)
        if stop is not None and stop.is_set():
            return None
        engine = getattr(server, _SYNC_ATTR, None)
        if engine is not None:
            return engine
        engine = SyncEngine(
            server,
            root=root,
            self_device=self_device,
            self_device_name=str(getattr(identity, "name", "") or ""),
            audit=getattr(server, "audit", None),
        )
        try:
            setattr(server, _SYNC_ATTR, engine)
        except Exception:  # noqa: BLE001 — a server that refuses attributes pays a rebuild
            pass
        return engine


def stop_engine_for_relay(server: Any) -> None:
    """Close the sync engine this relay created, if it created one (``on_stop``).

    READ THE STASH, never call ``sync_for_relay``: that accessor builds on first
    need, and a relay that never synced has no loop to stop — building one during
    teardown would be the leak this hook exists to prevent. The stash is kept
    after the close for the broker's reason: the closed engine refuses to restart,
    so a step arriving late reaches it rather than a fresh one.
    """
    with _SYNC_CREATE_LOCK:
        # SAME LOCK AS THE ACCESSOR (R1-1): a build that passed its ``_stop`` check
        # cannot land after this read. The close is outside the lock because it
        # joins a thread, and a wedged loop must not serialise late requests here.
        engine = getattr(server, _SYNC_ATTR, None)
    if engine is None:
        return
    engine.close()


# ---------------------------------------------------------------------------
# The tick step (registered on the definitions syncer)
# ---------------------------------------------------------------------------


def credentials_sync_step(step_server: "RelayServer", device_id: str) -> str | None:
    """One member's credential sync, run INSIDE the mesh-definitions tick.

    Registered with ``definitions.add_tick_step`` (declare the registration in
    ``credentials.install``), so this cadence rides the existing thread and its
    floors — 15 s tick, 60 s to a reachable member, failures retried next tick —
    exactly as ``mcpdefs.mesh_tick_step`` does, and for the same reason: a
    second thread for a shared question is the seam comment's own argument
    against itself. The capability check is the same one every sibling cadence
    makes (``net_broker`` requires ``broker_credential``): a member that cannot
    hold the op is skipped with a named outcome and NO wire traffic.
    """
    server = step_server
    # THE OWNER'S ASKING CHANNEL RIDES THIS TICK (owner-relogin design §3.4): a
    # credential this device lends that only a fresh sign-in HERE can repair becomes
    # one inbox item for this operator. FIRST, and independent of which member this
    # call is for, because the item is about this device's own logins; per call it
    # costs one ``stat`` of the audit file while nothing relevant changed (see
    # ``repair_inbox``), and it never raises into the tick. Never on the borrow
    # path: a borrow must not gain a SQLite write that can fail.
    from local_operator.network.credentials import repair_inbox

    repair_inbox.tick(server)
    document_engine = sync_for_relay(server)
    if document_engine is None:
        return None
    from local_operator.network import definitions

    blocked = definitions.unholdable_capability(server, device_id, "net_broker")
    if blocked:
        return _pull_past_stale_self_view(server, document_engine, device_id, blocked)
    exchange = document_engine.enqueue_owner_exchange(device_id)
    # THE MEMBER HALF RIDES THE SAME TICK (design §4). The owner exchange is about
    # what THIS device lends; a member also needs the copies the peer OWNS and has
    # shared with it, and without this the only convergence trigger was somebody
    # running the CLI. ``in_sync`` covers "this device holds nothing of that
    # peer's", so a member with no share pays a placement read and no dial.
    # THE PLACEMENT DOCUMENT ITSELF RIDES THE TICK (review M2). The copy pull
    # below can only follow entries this device already knows about; a share
    # GRANTED since the last pull leaves no entry here, so without this the
    # newly granted key stays invisible for ever on the cadence path — the
    # member would wait for somebody to run the CLI, which is the exact defect
    # this slice exists to remove. ONE peer, one bounded dial, on the tick's own
    # 15/60 s floor: no tight loop is possible.
    #
    # AND A PEER THAT ANSWERED "NO" IS PARKED HERE TOO (mesh perf matrix, A→B
    # placement pulls): a member that owns nothing has no broker, so its
    # ``net_broker`` answers every pull with the by-name ``not_implemented``
    # refusal (``owner.relay_handler``). This step's answer is discarded by the
    # tick's independent-step loop, so nothing ever parked it and the pull was
    # refused once per tick for as long as the membership existed. The park is
    # the stale-self-view branch's own, re-armed the same ways: a new relay
    # instance or build behind the link (a peer that gained the capability by
    # updating restarted to do it), or the peer's share push / served document.
    _pull_placement_unless_parked(server, device_id, park_codes=_POLICY_PULL_REFUSALS)
    pulled = document_engine.enqueue_placement_pull(device_id)
    # The exchange's own word stays the tick's answer whenever it did anything:
    # existing callers (and the wipe/removal tests) branch on it, and both jobs
    # have already been scheduled by here. The pull reports itself only when the
    # owner exchange had nothing to do, which is the member-only device's shape.
    return pulled if exchange == "in_sync" else exchange


#: ``server`` attribute holding ``{owner_device: monotonic deadline}``: owners whose
#: last answer to this device's placement pull was a refusal. Per relay, in memory:
#: a restart re-asks once, which is the same bound as the deadline itself.
_OWNER_REFUSED_ATTR = "_credential_owner_refused_until"


def _live_owner_instance(server: Any, device_id: str) -> str:
    """The relay INSTANCE (and build) behind a live link to ``device_id``, or ``""``.

    Never dials. The instance id is minted once per relay process and carried in the
    handshake (``PeerLink.instance_id``), so it changes when the owner's relay restarts
    and NOT when the same process is simply re-linked — which is the distinction the
    park needs. The handshake's build stamp (``PeerLink.peer_build``) is folded in so
    a park also names the build that refused: a ``not_implemented`` answer is a fact
    about one build, and an update is the usual way a peer gains the capability. (An
    update restarts the relay, so the instance already changes; the build makes the
    reason explicit rather than incidental.)
    """
    for link in list((getattr(server, "links", None) or {}).values()):
        if getattr(link, "device_id", "") == device_id and getattr(link, "alive", False):
            instance = str(getattr(link, "instance_id", "") or "")
            if not instance:
                return ""
            build = getattr(link, "peer_build", None) or {}
            if not isinstance(build, dict):
                return instance
            return "|".join(
                (instance, str(build.get("version") or ""), str(build.get("source_ref") or ""))
            )
    return ""


def _owner_refusals(server: Any) -> dict[str, tuple[float, str]]:
    parked = getattr(server, _OWNER_REFUSED_ATTR, None)
    if not isinstance(parked, dict):
        parked = {}
        setattr(server, _OWNER_REFUSED_ATTR, parked)
    return parked


def forget_owner_refusal(server: Any, owner: str) -> None:
    """Drop a parked refusal for ``owner``: it pushed a share or served its document."""
    if owner and server is not None:
        _owner_refusals(server).pop(owner, None)


def _pull_past_stale_self_view(server: Any, engine: Any, device_id: str, blocked: str) -> str:
    """The member half of the step for a device whose OWN record says it lacks ``blocked``.

    WHY THE SELF-VIEW IS NOT THE ANSWER HERE (mesh perf matrix: a ``--role drive``
    device never received a share, 5/5, >120 s). ``self_capabilities`` is fixed at
    admission (``cli`` join: ``self_row.capabilities``) and no wire op updates it — a
    device cannot change its own capabilities (``relay.set_member_capabilities``).
    But ``credential share`` (and onboarding's provision step) grant
    ``broker_credential`` on the OWNER's row for this device, and that row is what the
    owner's authoriser reads when this device's pull arrives. So the local view is
    stale by construction for exactly the devices a share targets, and skipping on it
    meant the pull that would have succeeded was never sent.

    SO THE OWNER DECIDES. The placement pull is attempted; the owner answers with its
    document or refuses at its chokepoint, as it always did for the manual pull. No
    authority is added here: the pull carries no credential, and every borrow is still
    authorised by the owner against its own row and its own placement document.

    THE COST STAYS BOUNDED (the Q-R1-3 lesson behind the original skip: a timer that
    asks a question the peer always refuses wrote 240 refusal rows an hour). An owner
    that REFUSED is parked for ``definitions.REFUSED_MIN_INTERVAL_S`` (30 min), so an
    unshared member costs one audited refusal per owner per half hour. The fast path
    for a new share is the owner's push (``share_push``), which clears the park; the
    parked re-ask is only the backstop for a push this device missed while offline.

    The owner EXCHANGE (what this device lends) keeps the self-view skip: it is not
    what the share defect is about, and its answer is reported unchanged.
    """
    skip = f"skipped:no_{blocked}"
    result = _pull_placement_unless_parked(server, device_id, park_codes=None)
    if result is None:
        return skip
    return engine.enqueue_placement_pull(device_id)


#: The refusal codes that park the UNBLOCKED branch's placement pull: a capability
#: or authorisation answer, which does not change between ticks. Everything else an
#: owner can answer codelessly on the same instance is transient — a full slow-op
#: pool (``relay._dispatch_slow``), an op past its deadline — and main retried those
#: on the next 15 s tick; parking them for 30 min was a regression (review round 1,
#: m1). The stale-self-view branch keeps parking every refusal (``park_codes=None``):
#: its refusal IS the authoriser's codeless answer, and #3561 parks exactly that.
_POLICY_PULL_REFUSALS: frozenset[str] = frozenset({"not_implemented", "not_authorised"})


def _pull_placement_unless_parked(
    server: Any, device_id: str, *, park_codes: frozenset[str] | None
) -> dict[str, Any] | None:
    """Pull ``device_id``'s placement document unless its last answer was a refusal.

    Returns the pull's reply when the peer was asked and did NOT refuse, else
    ``None`` (parked, refused, or no answer). Shared by both branches of
    :func:`credentials_sync_step` so the one park has one policy; ``park_codes``
    narrows which refusals park (``None``: every refusal), and a refusal outside it is
    simply asked again on the next tick.
    """
    from local_operator.network import definitions

    parked = _owner_refusals(server)
    now = time.monotonic()
    held = parked.get(device_id)
    # THE PARK BELONGS TO ONE OWNER RELAY INSTANCE (QA round 1 Q1, round 2 Q3). A
    # restarted owner relay has forgotten the share pushes it still owed this device
    # (``share_push`` keeps them in memory), so its earlier refusal is no evidence any
    # more and the park ends on the first sync that sees the new instance — that is the
    # owner-restart case, measured at ~1814 s before Q1. A merely REPLACED link to the
    # same instance is not evidence of anything: ending the park on it cost one audited
    # owner refusal per link drop (16 in 300 s on a flapping link, Q3), and a share that
    # instance owed is re-sent by the owner itself (``share_push.retry_step``). A
    # missing link is not evidence either: re-asking would dial an undisturbed owner.
    if held is not None and held[0] > now:
        current = _live_owner_instance(server, device_id)
        if not current or current == held[1]:
            return None
        parked.pop(device_id, None)
    try:
        from local_operator.network.credentials.client import MeshCredentialClient

        client = MeshCredentialClient.for_relay(server)
        result = client.pull_placement(only_device=device_id) if client is not None else None
    except Exception:  # noqa: BLE001 — a cadence reports; it never raises into the tick
        logger.debug("credentials sync: placement pull for %s failed", device_id, exc_info=True)
        return None
    if not isinstance(result, dict):
        return None
    if device_id in (result.get("refused_by") or ()):
        code = str((result.get("refused_codes") or {}).get(device_id) or "")
        if park_codes is not None and code not in park_codes:
            return None
        parked[device_id] = (
            now + definitions.REFUSED_MIN_INTERVAL_S,
            _live_owner_instance(server, device_id),
        )
        return None
    parked.pop(device_id, None)
    return result


def install() -> None:
    """Register this slice's cadence on the definitions syncer's ONE seam.

    Idempotent by identity (``definitions.add_tick_step``), and that is
    load-bearing rather than tidy: ``install`` runs at relay CONSTRUCTION and
    the suite builds hundreds of relays that never tick. Called from
    ``credentials.install``, so the step exists exactly where the ops do.
    """
    from local_operator.network import definitions

    # INDEPENDENT OF net_definitions, DELIBERATELY (measured on cloud-node-1).
    # ``credentials_sync_step`` was registered as an ordinary sibling, so the
    # dispatcher ran it only AFTER the ``net_definitions`` capability gate — and
    # ``net_definitions`` maps to ``admin``. A member on the ``drive`` role (the
    # live node's row: ``drive broker_credential list move prompt slash steer
    # stop view``) therefore never ran the credential cadence at all: the
    # definitions arrived through the on-demand push while every adopted secret
    # sat at ``not yet synced (gen 1)`` forever. The step's own gate is
    # ``net_broker``/``broker_credential`` and stays — credentials have never
    # required definitions authority, and the two capabilities are independent.
    setattr(credentials_sync_step, "independent_cadence", True)
    definitions.add_tick_step(credentials_sync_step)


# ---------------------------------------------------------------------------
# Owner-side handlers (called from the broker's dispatch)
# ---------------------------------------------------------------------------


def _sync_error(code: str, key: str, message: str) -> dict[str, Any]:
    return {"kind": "error", "code": code, "key": key, "message": message}


def _holds_allowed_token(broker: Any, key: str, entry: Any, held_digest: str) -> bool:
    """Whether the member already has exactly this token and nothing rules it out.

    Such an ask is answered ``in_sync`` and moves no value, so GitHub is not asked: an
    outage there must not make a working copy read as unavailable.
    """
    if not held_digest:
        return False
    try:
        meta = read_copy_value(broker._auth_store_instance(), key, entry, root=broker.root)
    except Exception:  # noqa: BLE001 — unreadable: the ordinary path answers by name
        return False
    return (
        meta is not None
        and meta.get("digest") == held_digest
        and not _token_ruled_out(key, meta, broker.root)
    )


def owner_copy(broker: Any, link: Any, frame: Mapping[str, Any]) -> dict[str, Any]:
    """Serve a ``copy`` request (member -> owner). Returns a ``detail`` object.

    THE AUTHORISATION IS THE BROKER'S OWN CHECK, not a parallel one (§8.3:
    ``copy_requires_active_holder``): the entry exists, it is owned HERE, and
    the sender is a HOLDER — plus the one belt the copy path adds, that the
    holder is an ACTIVE member, so a removed member is withheld a copy however
    the frame reached the handler.

    The served generation is ``max(current, held + 1)``: normally the current
    generation, which is strictly greater than the member's held one; after an
    owner-side state loss (the member is AHEAD of our counter), the member's own
    number + 1, adopted into the document so both sides converge forward. A
    member never applies at or below what it holds, so this is the one shape
    that lets a reset heal without any value ever moving backward.
    """
    key = _bounded_key(frame.get("key"))
    if not key:
        return BrokerError(
            code="malformed_frame", message="the copy request named no key"
        ).to_detail()
    by, refused = broker._caller(link, frame, key, key)
    if refused is not None:
        return refused
    requested = peer_int(frame.get("gen"), maximum=GEN_CEILING)
    held = peer_int(frame.get("held"), maximum=GEN_CEILING)
    # Optional on the wire (older members omit it): what the member says it
    # holds, by digest. Only ever used to WITHHOLD a copy and a bump, never to
    # grant anything, so a forged one costs the forger its own copy.
    held_digest = _bounded_digest(frame.get("held_digest"))
    if held >= GEN_SAFE_MAX:
        # THE ADOPTION BOUND (review round 1, R1): adopting ``held + 1`` at the
        # ceiling would freeze this key's generation forever — bumps clamp and
        # the member drops every reply. A number this high is a forgery or a
        # corrupt member state, never an honest counter, so it is refused by
        # name and NOTHING is recorded from it. (The member heals itself: its
        # own load drops the corrupt row and it re-pulls from zero.)
        return broker._refuse(
            link,
            key,
            key,
            by,
            "generation_out_of_range",
            "the generation this request asked to continue from is not one this "
            "device will adopt; nothing was copied",
        )
    entry = broker._entry(key)  # noqa: SLF001 — the broker's own document read
    if (
        entry is None
        or str(entry.owner_device) != str(broker.self_device)
        or not entry.is_holder(by)
    ):
        return broker._refuse(
            link,
            key,
            key,
            by,
            "not_a_holder",
            f"this device does not own {key!r} for that member; nothing was copied",
        )
    if not copies_by_class(str(entry.kind)):
        return broker._refuse(
            link,
            key,
            key,
            by,
            "not_copyable",
            f"{key!r} is not a copy-eligible credential; it stays on the brokering "
            "path and nothing was copied",
        )
    if not _member_is_active(broker.root, broker.network_id, by):
        return broker._refuse(
            link,
            key,
            key,
            by,
            "member_not_active",
            f"{by} is not an active member of this network; nothing was copied",
        )
    with mutate(str(broker.network_id), broker.root) as state:
        if state.mark_for(key) == MARK_LOCAL_ONLY:
            # §4.2's kill switch, enforced where the value would move: the mark
            # can land after a grant was written, and a grant must not outrun
            # it. The ledger row this leave behind turns into a wipe on the
            # next pass, so an already-held copy ends too.
            return broker._refuse(
                link,
                key,
                key,
                by,
                "local_only",
                f"{key!r} is marked local-only on this device, so it never crosses; "
                "nothing was copied",
            )
    # THE GITHUB TOKEN'S CHECK, for every copy there is: this handler is the only place
    # a secret's value leaves for another device, so a row shared before this rule
    # existed meets it too. Asked HERE because the guard below allows no network I/O;
    # the value it reads is then compared with the one checked.
    from local_operator.network.credentials import github as github_mod

    if github_mod.is_app_secret_key(key):
        code, why = github_mod.app_key_refusal()
        return broker._refuse(link, key, key, by, code, why)

    checked_token: bytes | None = None
    if github_mod.is_limited_token_secret_key(key) and not _holds_allowed_token(
        broker, key, entry, held_digest
    ):
        try:
            checked_token = github_mod.check_token_copy(
                key,
                broker.root,
                minter=broker._github_minter,  # noqa: SLF001 — one API client
                check=broker._github_source.confirm,  # noqa: SLF001 — and one check at a time
            )
        except github_mod.GithubTokenError as exc:
            if exc.kind != "absent":  # an absent one is the ``no_value`` answer below
                step = github_mod.limited_token_step(
                    github_mod.SOURCE_TOKEN, name=secret_name_from_key(key)
                )
                return broker._refuse(
                    link,
                    key,
                    key,
                    by,
                    github_mod.token_refusal_code(exc.kind),
                    f"{exc} {step}",
                )
    # Copy is also an owner serve. Keep the current deny check and local
    # extraction under the same bounded consent lock; no rotating OAuth enters
    # this path and no refresh/network I/O belongs inside this guard.
    from local_operator.network.credentials import consent
    from local_operator.network.types import MeshRefusal

    try:
        with consent.serving_guard(
            str(broker.network_id), str(broker.self_device), by, key, {}, broker.root
        ):
            meta = None
            try:
                meta = read_copy_value(broker._auth_store_instance(), key, entry, root=broker.root)
            except Exception:  # noqa: BLE001 — an unreadable store holds nothing to copy
                logger.debug("credentials sync: owner read for %s failed", key, exc_info=True)
            if meta is None:
                return broker._refuse(
                    link,
                    key,
                    key,
                    by,
                    "no_value",
                    f"this device has no copyable value for {key!r} right now; nothing was copied",
                )
            scan = _oauth_scan(meta) if is_secret_key(key) else ""
            if scan:
                code, why = github_mod.oauth_copy_refusal(secret_name_from_key(key), scan)
                return broker._refuse(link, key, key, by, code, why)
            digest = str(meta.get("digest") or "")
            if (
                github_mod.is_limited_token_secret_key(key)
                and _copied_token(meta).strip() != checked_token
                and not (held_digest and held_digest == digest)
            ):
                return broker._refuse(
                    link,
                    key,
                    key,
                    by,
                    github_mod.CODE_TOKEN_UNVERIFIED,
                    f"{key!r} changed while it was being checked; nothing was copied",
                )
            legacy_equal = False
            if "held_digest" not in frame and held > 0:
                # A MEMBER BUILD THAT PREDATES THE FIELD (the live cloud-node-1
                # ran 0.84.5): its own ACK for exactly the generation it says it
                # holds is the held-digest evidence instead. Such a member
                # cannot read an ``in_sync`` answer (its apply calls anything
                # but ``copy`` a refusal, and its ``--repair`` would record the
                # key unavailable), so it is still SERVED — but at the current
                # generation, never ``held + 1``: its own monotonicity rule then
                # drops the reply before applying (``served <= held``), so no row
                # is rewritten and no generation moves. A frame that CARRIES the
                # field — even empty, which a current member sends when its copy
                # is gone from its store — is taken at its word.
                with mutate(str(broker.network_id), broker.root) as state:
                    acked = state.ack_for(by, key)
                legacy_equal = (
                    isinstance(acked, Mapping)
                    and acked.get("wiped") is not True
                    and int(acked.get("gen") or 0) == held
                    and _bounded_digest(acked.get("digest")) == digest
                )
            if held_digest and held_digest == digest:
                # ADOPT, DON'T RE-SERVE. The member already holds these exact
                # bytes, so nothing is copied, nothing is audited as a copy, and
                # the generation does NOT move: ``_served_generation`` would
                # answer ``held + 1`` whenever the member's counter is at or
                # past ours, which is exactly the steady state, and a bump per
                # request was the live mesh's 1,099 generations for five
                # unchanged values. The member adopts our counter (up or down)
                # the way an equal-digest announce already makes it adopt.
                with mutate(str(broker.network_id), broker.root) as state:
                    current = _ensure_generation(state, key, meta)
                    # The member says it holds these bytes: a removal must end them
                    # even if its ack for this generation never arrives.
                    state.record_dispatch(by, key, gen=current, digest=digest, at=time.time())
                return {"kind": "in_sync", "key": key, "gen": current, "digest": digest}
            if legacy_equal:
                with mutate(str(broker.network_id), broker.root) as state:
                    served = _ensure_generation(state, key, meta)
            else:
                served = _served_generation(
                    broker.root, broker.network_id, key, meta, requested=requested, held=held
                )
            # DURABLE BEFORE THE VALUE LEAVES (see ``SyncState.dispatched``). A write
            # that fails raises here, so no copy is answered without its record.
            with mutate(str(broker.network_id), broker.root) as state:
                state.record_dispatch(by, key, gen=served, digest=digest, at=time.time())
            broker._audit(
                "credential.copy",
                actor=broker.self_device,
                subject=by,
                detail={
                    "credential_key": key,
                    "act": broker.self_device,
                    "sub": by,
                    "gen": served,
                },
            )
            return {
                "kind": "copy",
                "key": key,
                "gen": served,
                "digest": str(meta.get("digest") or ""),
                "value_state": VALUE_STATE_PRESENT,
                "value": meta.get("value"),
                "provenance": {
                    "owner_device": broker.self_device,
                    "owner_device_name": broker.self_device_name,
                },
            }

    except MeshRefusal as exc:
        return broker._refuse(link, key, key, by, exc.code, str(exc))


def _served_generation(
    root: Path | None,
    network_id: str,
    key: str,
    meta: Mapping[str, Any],
    *,
    requested: int,
    held: int,
) -> int:
    """The generation a copy reply carries, persisted so the ledger can converge.

    ``requested`` names the generation the member saw announced; ``held`` is
    what the member said it holds. The rule (module docstring's reset edge):
    serve the current generation when it is strictly ahead of ``held``, else
    adopt ``held + 1`` — evidence of the member's number moving the counter
    FORWARD, never backward, and never a value change by itself.
    """
    del requested  # Named for the wire's sake; `held` is the strictly safer term.
    with mutate(network_id, root) as state:
        current = _ensure_generation(state, key, meta)
        served = current if current > held else held + 1
        if served > GEN_CEILING:
            served = GEN_CEILING
        if served != current:
            state.record_generation(
                key, served, str(meta.get("digest") or ""), int(meta.get("updated_at") or 0)
            )
        return served


def owner_ack(broker: Any, link: Any, frame: Mapping[str, Any]) -> dict[str, Any]:
    """Record an ``ack`` (member -> owner). Idempotent; never blocks anything.

    TWO ACKS ARRIVE HERE, under DIFFERENT authority. A PRESENT ack claims a
    held copy: only a current holder of a key this device owns is recorded —
    the ledger's job is not to collect assertions. An ABSENT ack claims a
    WIPE (§5.5c), possibly after the grant was removed. It carries no request
    correlation: a generation/digest also names a same-byte re-copy, so even
    a known ledger row cannot turn that claim into a confirmed ending. It is
    receipt-only; the bound announce reply is the channel that can settle it.
    """
    key = _bounded_key(frame.get("key"))
    if not key:
        return BrokerError(code="malformed_frame", message="the ack named no key").to_detail()
    by, refused = broker._caller(link, frame, key, key)
    if refused is not None:
        return refused
    gen = peer_int(frame.get("gen"), maximum=GEN_CEILING)
    digest = _bounded_digest(frame.get("digest"))
    value_state = str(frame.get("value_state") or VALUE_STATE_PRESENT)
    entry = broker._entry(key)  # noqa: SLF001 — the broker's own document read
    owned_here = entry is not None and str(entry.owner_device) == str(broker.self_device)
    if value_state == VALUE_STATE_ABSENT:
        if owned_here and gen > 0 and digest:
            with mutate(broker.network_id, broker.root) as state:
                if state.ack_for(by, key) is not None or state.dispatch_for(by, key) is not None:
                    # A standalone ACK has no correlation to our wipe request.
                    # Equal bytes/generation cannot identify its copy instance;
                    # never substitute the current identity at receipt time.
                    # The request's own reply supplies the bound proof instead.
                    state.record_ending(by, key, gen=gen, digest=digest, expected=None)
        return {"kind": "ack", "key": key, "action": "recorded"}
    if value_state != VALUE_STATE_PRESENT:
        return BrokerError(
            code="malformed_frame", message="the ack carried an unknown value_state"
        ).to_detail()
    if owned_here and entry is not None and entry.is_holder(by):
        if gen > 0 and digest:
            with mutate(broker.network_id, broker.root) as state:
                state.record_ack(by, key, gen=gen, digest=digest, at=time.time())
    return {"kind": "ack", "key": key, "action": "recorded"}


def member_announce(server: Any, link: Any, frame: Mapping[str, Any]) -> dict[str, Any]:
    """Serve an ``announce`` (owner -> member). The member-side entry point.

    Reached from TWO places, because a holder may or may not own keys itself:
    ``relay_handler``'s pre-broker branch (a device that owns nothing serves no
    ``net_broker`` — but it can still be a HOLDER, and the announce is addressed
    to exactly that device) and ``MeshCredentialBroker.on_broker`` (a device
    that owns something runs both roles on one handler).
    """
    engine = sync_for_relay(server)
    if engine is None:
        return _sync_error(
            "unavailable",
            "",
            "this relay has no identity to sync credentials with; nothing was pulled",
        )
    return engine.on_announce(link, frame)


# ---------------------------------------------------------------------------
# The staleness surface (shared by `lop network credentials` and `doctor`)
# ---------------------------------------------------------------------------


def sync_segment(*, acked: Mapping[str, Any] | None, current: Mapping[str, Any] | None) -> str:
    """One member's copy state, in the vocabulary §5.2 fixes.

    ``synced (gen 7)`` / ``stale (gen 6 of 7, last acked 14:02)`` — the two forms
    the design names, plus ``not yet synced (gen 7)`` for a holder that has
    never acked (a fresh share, before its first pull). ``""`` when there is no
    generation to speak of: the segment is ABSENT, never "failed", for a member
    whose copy relationship has no state yet (the rollout segment's own rule).
    """
    if not isinstance(current, Mapping):
        return ""
    gen = peer_int(current.get("gen"), maximum=GEN_CEILING)
    if gen <= 0:
        return ""
    if acked is not None and acked.get("wiped") is True:
        # THE ENDING FORM (§4.3 as-built): what this member holds now is
        # nothing, confirmed by its own delete-ack. It outranks the counter
        # comparison — nothing is stale when nothing is held — and a re-share
        # clears it back to the ordinary forms by announcing again.
        return f"wiped (gen {gen})"
    if acked is None:
        return f"not yet synced (gen {gen})"
    acked_gen = peer_int(acked.get("gen"), maximum=GEN_CEILING)
    if acked_gen == gen and str(acked.get("digest") or "") == str(current.get("digest") or ""):
        return f"synced (gen {gen})"
    at = peer_int(acked.get("at"), maximum=GEN_CEILING)
    stamp = time.strftime("%H:%M", time.localtime(at)) if at else ""
    tail = f", last acked {stamp}" if stamp else ""
    return f"stale (gen {acked_gen} of {gen}{tail})"


def sync_checks(record: Any, *, root: Path | None = None) -> list[dict[str, Any]]:
    """The ``credential_sync`` check rows for ONE network (doctor's derivation).

    One row per (copy-eligible owned key, active holder) that has a generation —
    read from the state document only, so a doctor run never dials, never reads
    a store, and never mutates. ``ok`` is the segment's own answer: synced rows
    pass; stale/pending rows FAIL with a remedy that says the true thing — this
    self-heals on the member's next contact, and NOTHING is blocked meanwhile
    (§5.5b: staleness never blocks a session).
    """
    from local_operator.network.credentials import placement as placement_mod

    state = SyncState.load(str(record.network_id), root=root)
    document = placement_mod.PlacementDocument.load(
        str(record.network_id), root=root, self_device=str(record.self_device_id)
    )
    rows: list[dict[str, Any]] = []
    for key in document.keys_owned_by(str(record.self_device_id)):
        entry = document.entry(key)
        if entry is None:
            continue
        if not copies_by_class(str(entry.kind)):
            continue
        current = state.generation(key)
        if current is None:
            continue
        for holder in entry.holders:
            if str(holder.device) == str(record.self_device_id):
                continue
            member = record.member(str(holder.device))
            if member is None or not bool(getattr(member, "active", False)):
                continue
            name = str(getattr(member, "name", "") or "")
            acked = state.ack_for(str(holder.device), key)
            if isinstance(acked, Mapping) and acked.get("wiped") is True:
                # A confirmed ending owes nothing: the row would read "wiped"
                # and pass, which is noise, not a check. A re-share re-announces
                # and the row returns on its own.
                continue
            segment = sync_segment(acked=acked, current=current)
            if not segment:
                continue
            synced = segment.startswith("synced")
            row: dict[str, Any] = {
                "check": "credential_sync",
                "network_id": str(record.network_id),
                "credential_name": key,
                "device_id": str(holder.device),
                "device_name": name,
                "ok": synced,
                "detail": segment,
            }
            if not synced:
                row["remedies"] = [
                    f"{name or holder.device} pulls the current value on its next "
                    "contact; nothing is blocked meanwhile"
                ]
            rows.append(row)
    return rows


def _close_quietly(store: Any) -> None:
    try:
        store.close()
    except Exception:  # noqa: BLE001 — a failed close must not fail the work it followed
        pass
