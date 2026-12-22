"""The approval store: one durable, signed, single-use onboarding request per file.

WHAT THIS IS FOR (remote-onboarding design note §2, revision 3). An agent that
wants to onboard a remote device needs ONE gesture from the operator, made
remotely, answerable from the operator's own surfaces, and durable enough to
survive a daemon restart between the gesture and its execution. That is a
RECORD, not a live gate: ``<config>/network/approvals/<approval_id>.json``,
beside the mesh store's other durable objects and written with its conventions
(``network/store.py``: staged temp file, 0600, ``os.replace``). The parked CARD
stays a live gate (an in-process future in the runtime that owns the session);
this module is only ever the durable half.

FOUR CONTRACTS ARE FROZEN HERE, and each one names its shape so a later slice
cannot re-invent it:

* **F1, idempotency.** A ``request_id`` (minted by the requesting surface) is
  bound to ``request_digest = "sha256:" + sha256(jcs(immutable_request))``.
  Same id + same digest returns the existing record verbatim; same id +
  different digest refuses ``approval_request_conflict`` and writes nothing;
  a re-request after a terminal state returns that terminal record unchanged;
  a retry or a new target is a NEW ``request_id``. The 30-day prune leaves a
  TOMBSTONE in ``index.jsonl``, and re-minting a tombstoned id refuses
  ``approval_request_conflict`` for 180 days.
* **F2, the transition matrix.** :data:`_ALLOWED_TRANSITIONS` is the ONE table;
  every writer routes through :func:`_require_transition`, so "only the frozen
  matrix transitions; anything else fails closed" is a property of the data
  rather than of five call sites remembering.
* **F3, cross-process write discipline.** Three-plus processes read-modify-
  write these records (CLI, the desktop daemon's routes, the runner), so every
  mutation holds a per-record kernel lock across the read AND the write
  (:func:`_record_lock`) — ``store.py``'s own lock is in-process only. The
  decision is WRITE-ONCE (a second decision refuses ``approval_decision_conflict``),
  receipt appends never touch ``state``/``signature``, and the store is
  DEVICE-LOCAL: never synced, never copied by a move.
* **F4, the signed payload.** ``signed_payload`` composes the canonical,
  domain-separated, length-prefixed message the decision signature covers
  (domain tag beside the module's other tags in ``operator/verify.py``); the
  decision write verifies it against the LOCAL operator key, and
  :func:`verify_for_run` re-derives the digest and re-verifies before every
  step of an execution.

TWO KINDS RIDE ONE MACHINERY. ``device_onboard`` carries a ``device`` block
(host, user, transport, host-key fingerprint); ``local_authority`` bootstraps
operator authority on the reader's OWN machine and carries a ``machine`` block
instead, ``credential_ref: null`` and the receipt vocabulary
``proposed → consent → generated → installed → verified``. Badge, gesture,
receipts fold and retention are identical; only the steps and the consent
channel differ — which is what a kind is for.

STDLIB-ONLY, AND PROVEN SO. The badge is a cold directory scan by design and
the module is importable from surfaces that must not carry the harness;
``tests/unit/test_import_graph.py`` pins the property in a fresh interpreter.
The operator module (crypto, anchors) and the audit writer are imported
FUNCTION-LOCALLY: a listing must not pay for ``cryptography``, and nothing here
may raise through an audit write.

READS FOLD, WRITERS MATERIALIZE. ``expired`` is a PURE FOLD of
``(state, expires_at, now)``: a reader presents it the moment the window has
passed, and the first WRITER to observe it materializes the transition under
the lock (the asks-store discipline). No timer process exists, and the
retention sweep materializes it for records nothing else touches.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from secrets import token_bytes
from typing import Any, Callable, Iterator, Mapping

from local_operator.atomic_files import is_link
from local_operator.network import enrollment
from local_operator.network.identity import network_root
from local_operator.network.types import MeshRefusal
from local_operator.network.wire import canonical_json, crockford

#: The record schema this module writes and reads. Bumped only with a migration.
SCHEMA = 1

APPROVALS_DIRNAME = "approvals"
INDEX_FILENAME = "index.jsonl"

#: The kinds this build MINTS. An OPEN enum: a record with another kind parses (the fold
#: helpers are kind-agnostic) but nothing here creates one.
KIND_DEVICE_ONBOARD = "device_onboard"
KIND_LOCAL_AUTHORITY = "local_authority"
#: A phone asking to become a signer of this computer (``operator/pair_op.py``). Filed by
#: the phone through the relay, decided on the desktop's typed card, applied by issuing the
#: device certificate. Its own kind rather than ``device_onboard``: it carries a device
#: block but installs nothing over SSH and runs no steps, and the two must not be reachable
#: from each other's runner or card text.
KIND_PROFILE_SAVE = "profile_save"
KIND_OPERATOR_DEVICE_PAIR = "operator_device_pair"
#: Dormant owner-local file authority: neither credential consent nor enrollment.
#: Its provider enforces authenticated incoming-key provenance and installed
#: presence at every mutation boundary; no existing generic signer can mint it.
KIND_FILE_DEVICE_APPROVAL = "file_device_approval"
#: A member's Radient Guard sharing consent (Guard RFC v0.9 §5.2.2, ``guard/consent_op.py``):
#: a host-level decision about THIS computer, so it carries a ``machine`` block. Accepted only
#: through the typed ``/approve-operation`` path; the generic approvers refuse it.
KIND_GUARD_CONSENT = "guard_consent"
KINDS: tuple[str, ...] = (
    KIND_DEVICE_ONBOARD,
    KIND_LOCAL_AUTHORITY,
    KIND_PROFILE_SAVE,
    enrollment.KIND,
    KIND_OPERATOR_DEVICE_PAIR,
    KIND_FILE_DEVICE_APPROVAL,
    KIND_GUARD_CONSENT,
)

#: The envelope block each kind files, and therefore the block ``request_digest`` binds in
#: place of the other. ONE table (S4a-pair-op): the sibling blocks REPLACE each other
#: (§2.2), and a kind added to ``KINDS`` without a row here is a ``KeyError`` at filing
#: rather than a silently machine-less or device-less record.
_SUBJECT_BLOCKS: dict[str, str] = {
    KIND_DEVICE_ONBOARD: "device",
    enrollment.KIND: "device",
    KIND_OPERATOR_DEVICE_PAIR: "device",
    KIND_LOCAL_AUTHORITY: "machine",
    # A profile save names a LOCAL target (row id, name, scope), not a device.
    KIND_PROFILE_SAVE: "machine",
    KIND_FILE_DEVICE_APPROVAL: "machine",
    KIND_GUARD_CONSENT: "machine",
}

STATE_REQUESTED = "requested"
STATE_APPROVED = "approved"
STATE_CONNECTING = "connecting"
STATE_CONNECTED = "connected"
STATE_DENIED = "denied"
STATE_EXPIRED = "expired"
#: The REQUESTER's own settle for an un-actioned request (drill finding,
#: 2026-10-04: a lane's redundant card had no honest end-state — ``deny`` writes
#: "the operator said no" over a decision he never made, ``failed`` claims a run
#: that never happened, and waiting the window out leaves a pending card in
#: front of him). Requester-initiated, no operator involvement: categorically
#: NOT ``denied``, and rendered as self-settled by its requester.
STATE_WITHDRAWN = "withdrawn"
STATE_FAILED = "failed"
STATES: tuple[str, ...] = (
    STATE_REQUESTED,
    STATE_APPROVED,
    STATE_CONNECTING,
    STATE_CONNECTED,
    STATE_DENIED,
    STATE_EXPIRED,
    STATE_WITHDRAWN,
    STATE_FAILED,
)

#: Terminal states (§2.4): never re-openable, never re-runnable — ``withdrawn``
#: joins them (the requester's settle is final, not a pause). ``failed`` is
#: deliberately NOT one — it is retry-eligible until the window closes.
TERMINAL_STATES = frozenset({STATE_CONNECTED, STATE_DENIED, STATE_EXPIRED, STATE_WITHDRAWN})

#: The frozen matrix's rows and nothing else: from-state → the states a writer
#: may move it to. Each caller additionally checks its own guard (signature,
#: receipts, expiry) and its own sentence; this table is only WHICH moves exist.
_ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    # create-if-absent, digest-bound (§2.2): the record IS the requested state.
    # ``withdrawn`` rides this row: the requester's own settle, available ONLY while
    # the request is un-actioned (once answered, run or settled, the normal
    # paths own it).
    STATE_REQUESTED: frozenset({STATE_APPROVED, STATE_DENIED, STATE_EXPIRED, STATE_WITHDRAWN}),
    # deny allowed while NO receipt exists (nothing ran yet); the runner opens
    # ``connecting`` on its first credentialed step.
    STATE_APPROVED: frozenset({STATE_CONNECTING, STATE_DENIED, STATE_EXPIRED}),
    # MID-RUN DENY (frozen revision, slice (a) remediation): the operator may deny
    # while ``connecting``. The deny WRITE lands (write-once, first decision wins)
    # and the RUNNER observes it at its next step check and stops, the receipts
    # recording where — the one write that cannot take an executed step back.
    STATE_CONNECTING: frozenset({STATE_CONNECTED, STATE_FAILED, STATE_DENIED, STATE_EXPIRED}),
    # RETRY re-enters execution on the SAME record with a new run_id; a window
    # that passes with no retry expires; a failed-but-retryable request the
    # operator no longer wants is ABANDONED (denied, write-once, never reset).
    STATE_FAILED: frozenset({STATE_CONNECTING, STATE_DENIED, STATE_EXPIRED}),
}

#: One use, one window: 60 minutes by default (§2.1). The invite's own TTL is
#: the pairing's limit; this is the approval's.
DEFAULT_EXPIRY_S = 60 * 60.0

#: How long a ``connecting`` record's run may stay silent before a NEW run may
#: supersede it (drill finding, 2026-10-04: a runner killed mid-flight wedged a
#: card in ``connecting`` with no recovery verb — the store refused every retry,
#: and only the dying runner writes ``failed``).
#:
#: THE DERIVATION, precisely: a live runner appends a receipt at every step
#: boundary, and the longest any single step may legally take is bounded by the
#: runner's own step timeout (``onboard.STEP_TIMEOUTS``, whose largest value is
#: 900 s for ``install``), so a live run can never leave a longer gap than that
#: between two receipts. Silence past this bound therefore means no step is in
#: flight: 900 + 300 s of slack for the appends themselves. Both facts are
#: pinned by a test (``test_approvals_store`` asserts the bound exceeds the
#: runner's largest step timeout) so the constant and the runner's timeouts
#: cannot drift apart silently.
STALE_RUN_AFTER_S = 1200.0

#: Retention (§2.4): terminal records pruned after 30 days; the tombstone row
#: (which guards the id) survives 180.
TERMINAL_PRUNE_AGE_S = 30 * 24 * 60 * 60.0
TOMBSTONE_PRUNE_AGE_S = 180 * 24 * 60 * 60.0

#: The frozen receipt vocabulary for the local bootstrap (§2.2, sibling kind).
#: ``device_onboard``'s steps come from the runner's own sequence (§3.3) and are
#: not frozen here.
LOCAL_AUTHORITY_STEPS: tuple[str, ...] = (
    "proposed",
    "consent",
    "generated",
    "installed",
    "verified",
)

#: The signed payload's domain tag lives in ``operator/verify.py`` beside every
#: other tag ("so every tag lives in one module"); imported function-locally by
#: :func:`signed_payload` to keep this module stdlib-only at import time. The
#: literal is repeated in ``operator.verify.APPROVAL_DOMAIN`` and a test pins the
#: two equal, which is what keeps the framing honest across the import seam.
APPROVAL_DOMAIN_LITERAL = b"lop-approval-v1\x00"


# ---------------------------------------------------------------------------
# Layout. Pure resolvers; ensure_* twins create (the store.py discipline)
# ---------------------------------------------------------------------------


def approvals_dir(root: Path | None = None, *, enrollment_only: bool = False) -> Path:
    """``<config>/network/approvals`` — the path, never created by a reader.

    A listing over a directory that is not there answers "nothing pending",
    which is the truth on a fresh install; writers use
    :func:`ensure_approvals_dir`.
    """
    dirname = enrollment.DIRECTORY_NAME if enrollment_only else APPROVALS_DIRNAME
    path = network_root(root) / dirname
    if enrollment_only:
        enrollment.require(
            not is_link(path) and not is_link(path.parent),
            "Enrollment authority requires its own non-symlink namespace",
        )
    return path


def ensure_approvals_dir(root: Path | None = None, *, enrollment_only: bool = False) -> Path:
    """``<config>/network/approvals``, created 0700 down the chain — WRITERS ONLY."""
    from local_operator.network.identity import ensure_network_root

    ensure_network_root(root)
    path = approvals_dir(root, enrollment_only=enrollment_only)
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _namespace(approval_id: str, *, request_lock: bool = False) -> bool:
    """Prefixes are authority namespaces, never arbitrary path components.

    Legacy IDs retain their existing spelling (including synthetic safe IDs in
    callers); new IDs have the closed Crockford grammar from the freeze.
    """
    import re

    if approval_id.startswith("apn_"):
        enrollment.require(enrollment.ID.fullmatch(approval_id) is not None)
        return True
    prefix = "req_" if request_lock and approval_id.startswith("req_") else "ap_"
    _require(
        re.fullmatch(prefix + r"[A-Za-z0-9_-]+", approval_id) is not None,
        "approval id must be a device-local, path-safe identifier",
    )
    return False


def record_path(approval_id: str, root: Path | None = None) -> Path:
    return approvals_dir(root, enrollment_only=_namespace(approval_id)) / f"{approval_id}.json"


def lock_path(
    approval_id: str, root: Path | None = None, *, enrollment_only: bool | None = None
) -> Path:
    """The per-record flock target. One name per record, and the NAME is stable
    across processes — that is the whole mechanism (two opens of one file are
    two lock holders only if the path, and so the inode, agrees)."""
    # Request-ID locks need an explicit namespace; record locks derive it from ID.
    selected = (
        _namespace(approval_id, request_lock=True) if enrollment_only is None else enrollment_only
    )
    _namespace(approval_id, request_lock=True)
    return approvals_dir(root, enrollment_only=selected) / f"{approval_id}.lock"


def index_path(root: Path | None = None, *, enrollment_only: bool = False) -> Path:
    """The append-only tombstone index. Rows outlive the records they guard."""
    return approvals_dir(root, enrollment_only=enrollment_only) / INDEX_FILENAME


# ---------------------------------------------------------------------------
# Ids
# ---------------------------------------------------------------------------


def new_approval_id() -> str:
    """``ap_<crockford(8 bytes)>`` — 64 random bits, human-safe alphabet."""
    return f"ap_{crockford(token_bytes(8))}"


#: A filing session id as typed factories stamp it into a digest-bound ``requested_by``:
#: 12 lowercase hex (``projects.is_session_id``'s shape) or nothing. Pinned because
#: those cards bind ``requested_by`` without displaying it field by field, so it may
#: carry no free bytes; anything else files as the legacy ``""``. Attribution only.
_FILING_SESSION_CHARS = frozenset("0123456789abcdef")


def filing_session(value: object) -> str:
    """``value`` if it is shaped like a session id, else ``""`` (unattributed)."""
    if isinstance(value, str) and len(value) == 12 and set(value) <= _FILING_SESSION_CHARS:
        return value
    return ""


def new_request_id() -> str:
    """``req_<crockford(8 bytes)>`` — minted by the REQUESTING surface (§2.2)."""
    return f"req_{crockford(token_bytes(8))}"


def new_run_id() -> str:
    """``run_<crockford(8 bytes)>`` — one per execution attempt.

    A retry re-enters the SAME record with a NEW run id (§2.4), so the receipts
    of an earlier attempt stay readable as their own run rather than being
    attributed to the retry.
    """
    return f"run_{crockford(token_bytes(8))}"


# ---------------------------------------------------------------------------
# Locking and atomic writes (F3)
# ---------------------------------------------------------------------------


@contextmanager
def _exclusive_lock(target: Path) -> Iterator[int]:
    """Wait for one sidecar across processes, even when the data file is replaced."""
    from local_operator.procstate import O_BINARY
    from local_operator.wakes import lock as wake_lock

    fd = os.open(target, os.O_RDWR | os.O_CREAT | O_BINARY, 0o600)
    try:
        if os.name == "nt":
            # Share the audit writer's byte-zero protocol. The CRT's LK_LOCK
            # gives up after ten attempts; preserve flock's blocking contract
            # by waiting only on contention, propagating all other failures.
            while not wake_lock._try_lock(fd):
                time.sleep(wake_lock._LOCK_RETRY_SLEEP_S)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield fd
        finally:
            wake_lock._unlock(fd)
    finally:
        os.close(fd)


@contextmanager
def _record_lock(
    approval_id: str, root: Path | None = None, *, enrollment_only: bool | None = None
) -> Iterator[None]:
    """Hold this record's lock file across a read-modify-write.

    WHY A CROSS-PROCESS LOCK AT ALL (F3): ``store.py``'s lock serialises threads
    of ONE process, and this store has three-plus writers (CLI approve/deny,
    the desktop daemon's routes, the runner's step transitions) whose whole job
    is to edit one record under a decision that must win exactly once. The
    kernel lock is taken BEFORE the read, so the record a body edits cannot
    predate a write it never saw — the ``store.mutate`` argument, one level down.
    """
    selected = (
        _namespace(approval_id, request_lock=True) if enrollment_only is None else enrollment_only
    )
    ensure_approvals_dir(root, enrollment_only=selected)
    target = lock_path(approval_id, root, enrollment_only=selected)
    with _exclusive_lock(target):
        yield


def _write_record(record: Mapping[str, Any], root: Path | None = None) -> Path:
    """Stage + 0600 + ``os.replace``, through the network store's ONE writer.

    The staging name, the mode and the replace are ``store._write_private_json``
    (the established in-package call — ``credentials/state.py`` and
    ``credentials/placement.py`` do the same), so this store adds the
    cross-process flock rather than a second write path to keep in step.
    """
    from local_operator.network import store

    if record.get("kind") == KIND_FILE_DEVICE_APPROVAL:
        from local_operator.network.file_device_approval import require_write

        require_write(record, root)
    selected = _namespace(str(record["approval_id"]))
    ensure_approvals_dir(root, enrollment_only=selected)
    payload = enrollment.encode(record) if selected else dict(record)
    if not selected and record.get("kind") == enrollment.KIND:
        raise MeshRefusal(enrollment.CONFIRMATION, enrollment.REMEDY)
    return store._write_private_json(record_path(str(record["approval_id"]), root), payload)


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# The record: immutable fields, digest, folds
# ---------------------------------------------------------------------------


def _immutable_request(record: Mapping[str, Any]) -> dict[str, Any]:
    """The fields the request digest binds (§2.2, F1).

    Exactly ``{kind, requested_by, device|machine, what, credential_ref,
    created_at, expires_at}``: the subject block :data:`_SUBJECT_BLOCKS` names for this
    kind (one table, so the digest and the filing validation cannot disagree about which
    block a kind carries). Everything else — state, receipts, the signature, the id itself —
    is mutable or informational and deliberately outside the digest.
    """
    block_key = _SUBJECT_BLOCKS.get(str(record.get("kind") or ""), "device")
    return {
        "kind": record.get("kind"),
        "requested_by": record.get("requested_by"),
        block_key: record.get(block_key),
        "what": record.get("what"),
        "credential_ref": record.get("credential_ref"),
        "created_at": record.get("created_at"),
        "expires_at": record.get("expires_at"),
    }


def request_digest(record: Mapping[str, Any]) -> str:
    """``sha256:<hex>`` over the canonical JSON of the immutable request (F1).

    ``canonical_json`` is the mesh transcript's one serialisation (sorted keys,
    tight separators, UTF-8), so two implementations that disagree about
    nothing produce the same bytes — the property the whole idempotency rule
    rests on.
    """
    if enrollment.restricted(record):
        return enrollment.commitment(record)
    payload = canonical_json(_immutable_request(record))
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _digest_adopting_window(
    candidate: Mapping[str, Any],
    existing: Mapping[str, Any],
) -> str:
    """The candidate's digest rebuilt on the RECORD's own window — the retry rule.

    QA round 1, Q1: the mint surfaces re-derive their window
    (``created_at = now``, ``expires_at = created_at + window``) on every
    invocation — the CLI passes its own computed pair, so a byte-identical
    retry is impossible — and the F1 promise, "a surface that retries its own
    command gets its first record back", was unreachable through it. Resolution
    (the reviewer's second option, chosen for its simplicity): the WINDOW IS NOT
    PART OF THE IDEMPOTENCY INTENT. On a request-id hit the comparison adopts the
    STORED window (rebuilding the digest on it) after every other immutable has
    been compared; a matching intent returns the first record, and the window
    stays moored to the first acceptance of the id — a caller that needs a
    different window files a NEW request id, which is the same rule a changed
    host follows.
    """
    rebuilt = dict(candidate)
    if enrollment.restricted(existing):
        rebuilt["approval_id"] = existing["approval_id"]
    rebuilt["created_at"] = existing.get("created_at", rebuilt.get("created_at"))
    rebuilt["expires_at"] = existing.get("expires_at", rebuilt.get("expires_at"))
    return request_digest(rebuilt)


def is_terminal(state: str) -> bool:
    return state in TERMINAL_STATES


def presented(record: Mapping[str, Any], now: float | None = None) -> dict[str, Any]:
    """The record as a READER sees it: ``expired`` folds in without a write.

    A pure function of ``(state, expires_at, now)`` — the asks-store discipline.
    A terminal state is never re-folded (''a deny is never reset and an expiry
    is never extended''), and a missing/zero ``expires_at`` cannot expire.
    """
    view = dict(record)
    moment = time.time() if now is None else now
    expires_at = view.get("expires_at")
    if (
        isinstance(expires_at, (int, float))
        and expires_at > 0
        and view.get("state") not in TERMINAL_STATES
        and moment >= float(expires_at)
        and not expiry_deferred(view, moment)
    ):
        view["state"] = STATE_EXPIRED
    return view


def approval_snapshot(
    root: Path | None,
    *,
    cached: tuple[Any, Any, float, str | None] | None = None,
    now: float | None = None,
) -> tuple[tuple[Any, ...], bool, float, str | None]:
    """``(fingerprint, pending, next_expiry, pair_request)``: the cheap "anything to answer?".

    Moved here from ``DesktopFeed._approval_snapshot`` (pairing design v2 §2.3) so the
    desktop feed and the TUI share one fingerprint. ``fingerprint`` is the two approval
    directories' ``(inode, mtime_ns)``: every record write is a staged rename into one
    of them, so an unchanged fingerprint before ``next_expiry`` means nothing to
    recompute and ``cached`` (the caller's previous answer) is returned as is.

    ``pending``: any record ``requested``. ``pair_request``: the approval id of the one
    LIVE ``pair_phone`` record (one live request is the filing rule), from ``requested``
    through the run, so a pairing card stays up while its own signature is in flight.
    Reads presentation-free state only (``list_records`` folds expiry, no secret).
    """
    directories = [approvals_dir(root), approvals_dir(root, enrollment_only=True)]
    token: list[Any] = []
    for directory in directories:
        try:
            stat = directory.stat()
            token.append((stat.st_ino, stat.st_mtime_ns))
        except FileNotFoundError:
            token.append(None)
    fingerprint = tuple(token)
    moment = time.time() if now is None else now
    if (
        cached is not None
        and fingerprint == cached[0]
        and cached[1] is not None
        and (cached[2] == 0 or moment < cached[2])
    ):
        return fingerprint, bool(cached[1]), float(cached[2]), cached[3]
    records = list_records(root=root, now=moment)
    requested = [record for record in records if record.get("state") == STATE_REQUESTED]
    live_pairs = [
        record
        for record in records
        if record.get("kind") == KIND_OPERATOR_DEVICE_PAIR
        and record.get("state") not in TERMINAL_STATES
    ]
    expirations: list[float] = []
    for record in [*requested, *live_pairs]:
        expires_at = record.get("expires_at")
        if isinstance(expires_at, (int, float)) and expires_at > moment:
            expirations.append(float(expires_at))
        elif expiry_deferred(record, moment):
            # A DEFERRED card (past ``expires_at``, still live) dies with NO write, so
            # the fingerprint cannot tell this cache it changed (round-1 R1). Its own
            # deferral end is the recheck deadline; ``moment`` itself forces a
            # recompute on the next tick for a run whose end is not a number.
            expirations.append(deferral_end(record, moment))
    pair_request = str(live_pairs[0].get("approval_id") or "") or None if live_pairs else None
    return fingerprint, bool(requested), min(expirations, default=0.0), pair_request


def deferral_end(record: Mapping[str, Any], moment: float) -> float:
    """When a record :func:`expiry_deferred` exempts at ``moment`` stops being exempt.

    Each bound is the one :func:`expiry_deferred` itself tests, so no new number:

    * ``requested`` -- the op's ``decision_deadline`` (the decision plus the signer's
      ``SIGN_TIMEOUT_SECONDS``);
    * ``approved`` -- ``decided_at + STALE_RUN_AFTER_S``;
    * ``connecting`` -- ``moment``: the exemption ends when the run's lease pid dies
      (:func:`run_is_stale`), which has no clock instant. Returning ``moment`` makes
      the snapshot's cache expire on its next read, i.e. it is not cached at all while
      such a run is live -- bounded by the run, which is one admin prompt.

    Callers only use the value when :func:`expiry_deferred` returned ``True``.
    """
    state = str(record.get("state") or "")
    if state == STATE_REQUESTED:
        from local_operator.network import approval_ops

        operation = approval_ops.for_kind(str(record.get("kind") or ""))
        deadline_of = getattr(operation, "decision_deadline", None)
        deadline = deadline_of(record) if deadline_of is not None else None
        return float(deadline) if isinstance(deadline, (int, float)) else moment
    if state == STATE_APPROVED:
        decided = record.get("decided_at")
        if isinstance(decided, (int, float)):
            return float(decided) + STALE_RUN_AFTER_S
    return moment


def expiry_deferred(record: Mapping[str, Any], moment: float) -> bool:
    """Whether a live record past ``expires_at`` is NOT folded to ``expired`` yet.

    Pairing design v2 §2.1 (U11): for an op registered with ``expiry_scope="decision"``
    (only ``pair_phone``) the window bounds the person's DECISION, not a run that
    decision started. ``expires_at`` itself is never mutated, so "an expiry is never
    extended" stays literally true; what changes is which live states the fold may
    take, and every exemption is bounded by a number the engine already had:

    * ``requested`` -- only inside the op's own signing gap (``decision_pending``):
      the code/confirm receipt was written inside the window and the signer's
      presence timeout has not run out since. Without this a Touch ID prompt that
      straddles the window would lose the card to the fold mid-gesture;
    * ``approved`` -- decided inside the window and silent for no longer than
      :data:`STALE_RUN_AFTER_S` (the run starts immediately after the decision, so
      a record still ``approved`` past that bound has no runner);
    * ``connecting`` -- decided inside the window and the run is not stale
      (:func:`run_is_stale`: the lease's pid is alive). A stale run is NOT deferred;
      the writer fold settles it ``failed`` rather than ``expired``
      (:func:`_materialize_expiry`).

    ``failed`` past the window still folds to ``expired`` ("Try again" is offered only
    while the window is open), and every other op keeps the whole-window rule.
    """
    state = str(record.get("state") or "")
    if state not in (STATE_REQUESTED, STATE_APPROVED, STATE_CONNECTING):
        return False
    from local_operator.network import approval_ops

    kind = str(record.get("kind") or "")
    if approval_ops.expiry_scope(kind) != approval_ops.EXPIRY_SCOPE_DECISION:
        return False
    expires_at = record.get("expires_at")
    if not isinstance(expires_at, (int, float)):
        return False
    if state == STATE_REQUESTED:
        operation = approval_ops.for_kind(kind)
        pending = getattr(operation, "decision_pending", None)
        return bool(pending is not None and pending(record, moment))
    decided = record.get("decided_at")
    if not isinstance(decided, (int, float)) or float(decided) >= float(expires_at):
        return False
    if state == STATE_APPROVED:
        return moment - float(decided) <= STALE_RUN_AFTER_S
    return not run_is_stale(record, now=moment)


def _load_raw(approval_id: str, root: Path | None = None) -> dict[str, Any]:
    """The file's own content, unfolded. Raises ``unknown_approval`` when absent.

    A record that fails to parse is ALSO unknown: this store is device-local and
    its writer always writes a whole staged file, so a torn read here means
    somebody edited the file by hand — and answering "no such approval" is the
    fail-closed direction (a corrupt record must not be re-interpreted as a
    valid authority).
    """
    path = record_path(approval_id, root)
    if _namespace(approval_id):
        enrollment.require(not is_link(path), "Enrollment authority may not be a file alias")
    data = _read_json(path)
    if data is not None and _namespace(approval_id):
        return enrollment.decode(data, approval_id)
    if isinstance(data, dict) and data.get("kind") == enrollment.KIND:
        raise MeshRefusal(enrollment.CONFIRMATION, enrollment.REMEDY)
    if not isinstance(data, dict) or data.get("approval_id") != approval_id:
        # Design round 1, D5: a pointer, not a command — this sentence travels
        # verbatim to the desktop route's ``{code, message}``, where "type this
        # verb" is not an action the reader can take.
        raise MeshRefusal(
            "unknown_approval",
            f"no approval {approval_id!r} on this device — it may already have been "
            "answered, denied or expired; the approvals list on this device shows what "
            "is here",
        )
    return data


def badge_row(record: Mapping[str, Any]) -> dict[str, Any]:
    """One record in the FROZEN list/badge shape (§3.5), shared by every surface.

    The frozen key spells the where-block ``device`` for ``device_onboard``; a
    ``local_authority`` record carries ITS block under ``machine`` — the kind is
    the difference a reader keys on, rather than a renamed key hiding which
    machine the block is about. One builder, so the CLI and the desktop route
    cannot drift into two spellings of the same read.
    """
    row: dict[str, Any] = {
        "approval_id": record.get("approval_id"),
        "state": record.get("state"),
        "what": record.get("what") or {},
        "requested_by": record.get("requested_by") or {},
        # The requester's own settle, once one happened (design review round 1,
        # D2 — decision: fix the shared row): a panel over this read must be
        # able to name the withdrawer, or the card is the bare word `withdrawn`.
        "withdrawn_by": record.get("withdrawn_by"),
        "expires_at": record.get("expires_at"),
    }
    row["machine" if "machine" in record else "device"] = (
        record.get("machine") or record.get("device") or {}
    )
    if record.get("kind") == enrollment.KIND:
        row.update(
            summary="Network enrollment only; account logins are not shared",
            can_approve_here=False,
            approve_remedy=enrollment.REMEDY,
            typed_approval={
                "action": "approve-network-enrollment",
                "authority_version": 1,
                "scope": "network_only",
                "request_digest": record["request_digest"],
            },
        )
    return row


def load_record(
    approval_id: str, *, root: Path | None = None, now: float | None = None
) -> dict[str, Any]:
    """The folded view of one record. Never creates anything, never writes."""
    return presented(_load_raw(approval_id, root), now)


#: Kinds that live in this store for legacy reasons but are NOT mesh decisions.
#: Account profile proposals moved to ``local_operator.profile_proposals``
#: (reviewed in Agents, not Mesh): older runtimes may still file
#: ``profile_save`` records here until they restart, and those records are
#: imported from disk by ``profile_proposals.import_legacy`` — so every mesh
#: listing (desktop Mesh tray, event-feed badge, ``lop network approvals``, the
#: phone pairing budget) hides them at the source rather than per reader.
# The file provider has no reviewed UI yet. Keep its private dormant cards out
# of generic Mesh listings/badges; registration must not expose a new interaction.
NON_MESH_KINDS: frozenset[str] = frozenset({KIND_PROFILE_SAVE, KIND_FILE_DEVICE_APPROVAL})


def list_records(
    *,
    root: Path | None = None,
    now: float | None = None,
    exclude_kinds: frozenset[str] = NON_MESH_KINDS,
) -> list[dict[str, Any]]:
    """Every record, folded, oldest first. The cold scan the badge is built on.

    A missing directory answers ``[]`` (the ``store.networks_dir`` rule: a
    reader must not be the reason ``network/`` appears). Unreadable files are
    skipped rather than fatal — a listing is how a person finds out something is
    wrong, so it must be the last surface to break.

    ``exclude_kinds`` defaults to :data:`NON_MESH_KINDS`; a caller that truly
    needs every kind passes ``frozenset()``.
    """
    directory = approvals_dir(root)
    records: list[dict[str, Any]] = []
    for path in sorted(directory.glob("ap_*.json")):
        data = _read_json(path)
        if isinstance(data, dict) and isinstance(data.get("approval_id"), str):
            if data.get("kind") in exclude_kinds:
                continue
            if data.get("kind") == KIND_GUARD_CONSENT:
                from local_operator.guard import consent_op

                try:
                    consent_op.require_current(data, root)
                except MeshRefusal:
                    continue
            records.append(presented(data, now))
    for path in sorted(approvals_dir(root, enrollment_only=True).glob("apn_*.json")):
        try:
            records.append(presented(_load_raw(path.stem, root), now))
        except MeshRefusal:
            continue
    records.sort(key=lambda row: float(row.get("created_at") or 0.0))
    return records


def _find_by_request_id(
    request_id: str, root: Path | None = None, *, enrollment_only: bool = False
) -> dict[str, Any] | None:
    """The live record for a request id, or ``None`` — the idempotency lookup.

    A scan, not an index: the directory is small by design (the flat-store
    discipline, §2.3) and only CREATE pays it.
    """
    directory = approvals_dir(root, enrollment_only=enrollment_only)
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob("apn_*.json" if enrollment_only else "ap_*.json")):
        data = _read_json(path)
        logical = data.get("record") if enrollment_only and isinstance(data, dict) else data
        if isinstance(logical, dict) and logical.get("request_id") == request_id:
            return _load_raw(path.stem, root) if enrollment_only else logical
    return None


# ---------------------------------------------------------------------------
# The tombstone index
# ---------------------------------------------------------------------------


@contextmanager
def _index_flock(root: Path | None = None, *, enrollment_only: bool = False) -> Iterator[int]:
    """flock the tombstone index's ONE lock file, as the index's only lock.

    Every read-modify-write of the index must be born under this flock. The
    appends (one per prune) were; the sweep's ageing REWRITE was not until
    agent review round 1 (F3): its read could miss an append that landed
    before its staged replace, and the rewrite silently dropped that tombstone
    — a race the new boot seat widens, because sweeps now run at relay start
    as well as at create. Callers re-read INSIDE the lock; that is the point
    of holding it across the read, not just the write.
    """
    ensure_approvals_dir(root, enrollment_only=enrollment_only)
    lock = index_path(root, enrollment_only=enrollment_only).with_name(f".{INDEX_FILENAME}.lock")
    with _exclusive_lock(lock) as fd:
        yield fd


def _append_index_row(
    row: Mapping[str, Any], root: Path | None = None, *, enrollment_only: bool = False
) -> None:
    """Append one tombstone row under the index's own flock, ``O_APPEND``.

    The index has MANY writers (every prune) and one reader (create's
    tombstone guard), so it gets the same discipline the ask log does: a whole
    line per write, appended at the end, torn lines skipped by the reader.
    """
    target = index_path(root, enrollment_only=enrollment_only)
    line = json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n"
    with _index_flock(root, enrollment_only=enrollment_only):
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(line)


def read_index(root: Path | None = None, *, enrollment_only: bool = False) -> list[dict[str, Any]]:
    """Every parseable tombstone row. A missing index answers ``[]``."""
    path = index_path(root, enrollment_only=enrollment_only)
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            rows.append(data)
    return rows


def _tombstone_for(
    request_id: str,
    root: Path | None = None,
    *,
    now: float | None = None,
    enrollment_only: bool = False,
) -> dict[str, Any] | None:
    """A tombstone guarding ``request_id``, or ``None`` once it has aged out.

    The 180-day rule is the caller's of :func:`_tombstone_for` rather than a
    separate sweep: a row older than :data:`TOMBSTONE_PRUNE_AGE_S` reads as
    absent (the id may be re-minted), and :func:`sweep` is what physically drops
    it. Both agree because both compare against the same constant.
    """
    moment = time.time() if now is None else now
    for row in read_index(root, enrollment_only=enrollment_only):
        if row.get("request_id") != request_id:
            continue
        pruned_at = row.get("pruned_at")
        if (
            isinstance(pruned_at, (int, float))
            and moment - float(pruned_at) < TOMBSTONE_PRUNE_AGE_S
        ):
            return row
    return None


# ---------------------------------------------------------------------------
# Creating a request (F1)
# ---------------------------------------------------------------------------

_SURFACE_LIMIT = 32


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MeshRefusal("approval_invalid", message)


def _pair_filing_guard(record: Mapping[str, Any], root: Path | None) -> None:
    """The ``operator_device_pair`` filing guard, imported LAZILY on purpose.

    This store is stdlib-only at import (the relay and the CLI load it without the operator
    package), so the operator module is reached only when a pairing record is actually
    filed. It raises the op's own refusal, so filing and the card speak the same words.
    """
    from local_operator.operator import pair_op

    pair_op.require_filing_shape(record, root)


#: Per-kind validators run INSIDE ``create_request``, before the record is written.
#: A kind absent here files with the envelope checks alone (its payload is validated by
#: whichever op signs it); a kind present is refused here rather than at the signer.
def _file_filing_guard(record: Mapping[str, Any], root: Path | None) -> None:
    # Keep the legacy approval store import-light. The new kind alone reaches
    # its closed listener/native-account/presence provenance validator.
    from local_operator.network.file_device_approval import require_filing_shape

    require_filing_shape(record, root)


_FILING_GUARDS: dict[str, Any] = {
    KIND_OPERATOR_DEVICE_PAIR: _pair_filing_guard,
    KIND_FILE_DEVICE_APPROVAL: _file_filing_guard,
}


def create_request(
    *,
    kind: str,
    request_id: str,
    requested_by: Mapping[str, Any],
    what: Mapping[str, Any],
    credential_ref: Mapping[str, Any] | None,
    device: Mapping[str, Any] | None = None,
    machine: Mapping[str, Any] | None = None,
    created_at: float | None = None,
    expires_at: float | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Create the record, or answer the one this request id already made.

    THE IDEMPOTENCY RULES, exactly as frozen (§2.2), with the retry rule QA
    round 1 (Q1) pinned down: the lookup is by ``request_id``; a hit with the
    SAME digest returns the existing record verbatim (no merge, no state change
    — including a terminal state, so a re-request never resets a deny or an
    expiry); a hit whose immutables match apart from the WINDOW returns the
    first record too — the window is moored to the first acceptance of the id,
    so a retry cannot shift it (see ``_digest_adopting_window``); any OTHER
    difference refuses ``approval_request_conflict`` and writes nothing; a
    tombstoned id refuses the same way for 180 days. This function is NOT authority-increasing: it
    creates a REQUEST, and approve still needs the operator's signature (deny
    stays ordinary — §2.4).

    The digest is computed BEFORE the approval id is minted (the id is not part
    of the immutable request), so a surface that retries its own command gets
    its first record back — including a surface that re-derives its window per
    call, which is every shipped mint's shape.
    """
    _require(kind in KINDS, f"unknown approval kind {kind!r}; known: {', '.join(KINDS)}")
    _require(
        isinstance(request_id, str) and request_id.startswith("req_"),
        "the request id is minted by the requesting surface as 'req_<crockford>'",
    )
    _require(isinstance(requested_by, Mapping), "requested_by must be an object")
    _require(isinstance(what, Mapping), "what must be an object")
    surface = str(requested_by.get("surface") or "")
    _require(0 < len(surface) <= _SURFACE_LIMIT, "requested_by.surface must name the surface")
    restricted = kind == enrollment.KIND
    block_key = _SUBJECT_BLOCKS[kind]
    block, other = (device, machine) if block_key == "device" else (machine, device)
    _require(isinstance(block, Mapping), f"a {kind} request needs a {block_key} block")
    _require(
        other is None,
        f"{kind} carries a {block_key} block, not a "
        f"{'machine' if block_key == 'device' else 'device'} block",
    )

    moment = time.time()
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "approval_id": "",  # minted below, after the digest
        "kind": kind,
        "request_id": request_id,
        "requested_by": dict(requested_by),
        "what": dict(what),
        "credential_ref": dict(credential_ref) if isinstance(credential_ref, Mapping) else None,
        "state": STATE_REQUESTED,
        "created_at": float(created_at if created_at is not None else moment),
        "decided_at": 0.0,
        "expires_at": 0.0,  # filled below: explicit value, or the default window
        "signature": None,
        "receipts": [],
        "audit": ["onboard_requested"],
    }
    if expires_at is not None:
        record["expires_at"] = float(expires_at)
    else:
        record["expires_at"] = record["created_at"] + DEFAULT_EXPIRY_S
    if block_key == "device":
        record["device"] = dict(device or {})
    else:
        record["machine"] = dict(machine or {})
    if restricted:
        record["authority_version"] = enrollment.VERSION
    else:
        # FILING GUARD (S4a-pair-op): a kind whose payload can be refused at filing is
        # refused there, not at the signer -- a record this build cannot describe must not
        # become a card a person is asked about.
        guard = _FILING_GUARDS.get(kind)
        if guard is not None:
            guard(record, root)
        record["request_digest"] = request_digest(record)

    # The create target's lock is keyed on the REQUEST id: the approval id does
    # not exist yet, and two concurrent creates of the same id must not both
    # mint one (the digest lookup is the thing being serialised).
    with _record_lock(request_id, root, enrollment_only=restricted):
        existing = _find_by_request_id(request_id, root, enrollment_only=restricted)
        if existing is not None:
            if not restricted and existing.get("request_digest") == record["request_digest"]:
                return presented(existing, moment)
            if existing.get("request_digest") == _digest_adopting_window(record, existing):
                return presented(existing, moment)
            raise MeshRefusal(
                "approval_request_conflict",
                f"request {request_id} already exists with a different payload; "
                "a changed request is a NEW request id",
            )
        tomb = _tombstone_for(request_id, root, now=moment, enrollment_only=restricted)
        if tomb is not None:
            raise MeshRefusal(
                "approval_request_conflict",
                f"request {request_id} was already used and pruned "
                f"({tomb.get('terminal_state', 'terminal')}); re-minting a spent id is refused",
            )
        for _ in range(5):
            approval_id = ("apn_" + crockford(token_bytes(8))) if restricted else new_approval_id()
            if not record_path(approval_id, root).exists():
                break
        else:  # pragma: no cover — 64 random bits, five collisions is not a real case
            raise MeshRefusal("approval_invalid", "could not mint a free approval id")
        record["approval_id"] = approval_id
        if restricted:
            record["request_digest"] = request_digest(record)
        _write_record(record, root)
    # RETENTION RIDES CREATION (§2.4): the sweep has no timer process, so the
    # one writer every approval flow passes through is where untouched records
    # get their due expiry materialized and 30-day terminals pruned. Best-effort
    # — retention must never be the reason a request cannot be filed.
    try:
        # A request's housekeeping stays in its own authority namespace.
        # Explicit sweep() still services both with this same implementation.
        _sweep_namespace(root=root, enrollment_only=kind == enrollment.KIND)
    except Exception:  # noqa: BLE001 — see above; the record is already written
        pass
    _audit(
        "onboard_requested",
        actor="self",
        subject=record["approval_id"],
        root=root,
        detail={
            "kind": kind,
            "request_id": request_id,
            "surface": surface,
        },
    )
    return presented(record, moment)


# ---------------------------------------------------------------------------
# Signature contract (F4)
# ---------------------------------------------------------------------------


def _lp(value: str) -> bytes:
    """4-byte big-endian length + UTF-8 — ``operator/verify._lp``'s exact framing.

    Kept local so this module imports without the operator tree; the equality is
    not left to trust: a test signs through :func:`signed_payload` with a real
    key and verifies through ``operator.verify.verify_signature``, so a drift in
    this framer fails a test rather than shipping a second protocol.
    """
    raw = value.encode("utf-8", "surrogatepass")
    return len(raw).to_bytes(4, "big") + raw


def decided_at_text(value: float) -> str:
    """UTC epoch seconds as ``"%.6f"`` — the ONE textual form of ``decided_at``.

    The signature covers the TEXT, so the signer and every later verifier must
    render the same float the same way; rounding a timestamp is how a valid
    signature goes unexplained.
    """
    return f"{float(value):.6f}"


def signed_payload(
    *,
    kind: str,
    request_id: str,
    request_digest: str,
    decision: str,
    decided_at: float,
) -> bytes:
    """The canonical decision message (§2.4, F4). THE one builder.

    ``b"lop-approval-v1\\x00" || _lp(kind) || _lp(request_id) ||
    _lp(request_digest) || _lp(decision) || _lp(decided_at_text(decided_at))``

    A NEW versioned domain beside ``lop-operator-v1``/``lop-operator-device-v1``
    (both in ``operator/verify.py``), so a signature from any other protocol can
    never be replayed here, and the request digest binds every immutable field —
    including ``expires_at``, which is what makes an extension of the window
    detectable.
    """
    from local_operator.operator.verify import APPROVAL_DOMAIN

    if APPROVAL_DOMAIN != APPROVAL_DOMAIN_LITERAL:  # pragma: no cover — a drift guard
        raise MeshRefusal("approval_invalid", "the approval domain tag drifted between modules")
    domain = enrollment.DECISION_DOMAIN if kind == enrollment.KIND else APPROVAL_DOMAIN
    if kind == KIND_FILE_DEVICE_APPROVAL:
        from local_operator.network.file_device_approval import DECISION_DOMAIN

        domain = DECISION_DOMAIN
    return (
        domain
        + _lp(str(kind))
        + _lp(str(request_id))
        + _lp(str(request_digest))
        + _lp(str(decision))
        + _lp(decided_at_text(decided_at))
    )


#: The refusal every surface raises when this machine holds no operator key to
#: sign with. USER-VISIBLE COPY: it names the product action (the local setup,
#: §3.7) and no terminal command (§2.9).
NO_SIGNING_SURFACE_SENTENCE = (
    "approving needs the operator key's consent, and operator authority is not set "
    "up on this machine yet — ask Local Operator to set up operator authority for this "
    "machine (one approval and one admin password prompt), then approve again"
)


def sign_decision(
    *,
    kind: str,
    request_id: str,
    request_digest: str,
    decided_at: float,
    decision: str = "approve",
    config_root: Path | None = None,
) -> str:
    """Sign one approval decision with the LOCAL operator key. This call PROMPTS.

    THE `lop operator sign` PATH, not a second one: the same signer resolution
    (the anchor names the backend), the same ``sign_message`` over the canonical
    payload, the same gesture where the host offers one. Every surface that
    answers a card — the CLI verb and the desktop route today — goes through
    here, so "who may approve" has one implementation to audit.

    A host with no usable key refuses BEFORE any prompt with
    :data:`NO_SIGNING_SURFACE_SENTENCE`; a gesture that failed or timed out
    carries the backend's own reason. Both are ``approval_signing_unavailable``
    because the surface's next move depends on "could not sign", not on which
    of the two it was.
    """
    message = signed_payload(
        kind=kind,
        request_id=request_id,
        request_digest=request_digest,
        decision=decision,
        decided_at=decided_at,
    )
    from local_operator.operator.keychain import KeyBackendError
    from local_operator.operator.sign import (
        load_signer,
        resolve_backend_name,
        sign_message,
    )
    from local_operator.paths import config_dir

    # ``config_root`` lets a typed desktop route sign with the key of the profile it SERVES
    # rather than the process default; those routes also refuse a backend whose root is not
    # the ambient one (``enrollment.bound_profile``), so the two cannot name different keys.
    root = config_root if config_root is not None else config_dir()
    if kind == KIND_FILE_DEVICE_APPROVAL:
        from local_operator.network.file_device_approval import require_signing

        require_signing(request_id, request_digest, root)
    signer = None
    try:
        signer = load_signer(config_root=root, backend_name=resolve_backend_name(root))
    except KeyBackendError:
        signer = None
    from local_operator.network.credentials.approval_copy import KEY_DID_NOT_SIGN

    if signer is None:
        # "Not set up" only when it is TRUE (UX U4): with an operator anchor installed,
        # authority IS set up and the key simply could not be loaded (an unreadable or moved
        # key file), so the setup advice would send the operator into setup again.
        raise MeshRefusal(
            "approval_signing_unavailable",
            KEY_DID_NOT_SIGN if _anchor_installed() else NO_SIGNING_SURFACE_SENTENCE,
        )
    try:
        signature = sign_message(signer, message, timeout=None).sig
        if kind == KIND_FILE_DEVICE_APPROVAL:
            # A successful gesture does not excuse a changed account/key/link or
            # installed anchor while the prompt was open. No disk lock is held.
            from local_operator.network.file_device_approval import (
                _refuse,
                prepare_current,
                require_current,
            )

            current = _find_by_request_id(request_id, root)
            if current is None or current.get("request_digest") != request_digest:
                raise _refuse("file_approval_intent_changed")
            prepare_current(current, root)
            require_current(current, root)
        return signature
    except KeyBackendError as exc:
        # The key exists and did not sign (a dismissed prompt). No exception text in the
        # sentence: it can carry paths and OS jargon (UX U4).
        raise MeshRefusal("approval_signing_unavailable", KEY_DID_NOT_SIGN) from exc
    finally:
        signer.close()


def _anchor_installed() -> bool:
    """Whether this machine has an operator anchor installed (pinned or merely present)."""
    try:
        from local_operator.operator.trust import load_anchor

        return bool(load_anchor().exists)
    except Exception:  # noqa: BLE001 - unreadable reads as "not set up", today's sentence
        return False


#: The EXACT key set of a record's ``what.anchor`` block: the provenance trio
#: :func:`local_anchor_trio` returns (minus the public point). ONE definition for every
#: typed op that mints or validates an anchor (#3087 review r1, R1-1): the anchor is inside
#: ``request_digest``, so an op that accepted a fourth key would have it signed unseen.
ANCHOR_KEYS = frozenset({"key_id", "spki_fp", "statement_digest"})


def local_anchor_trio(root: Path | None = None) -> dict[str, Any] | None:
    """``{key_id, spki_fp, statement_digest, spki}`` from the LOCAL operator store.

    The provenance trio of §2.5/§2.6 plus the public point. ONE source and ONE
    derivation (F5): :func:`local_operator.operator.trust.load_local_anchor`
    reads the store in one trust order (the installed, usable anchor first; else
    the STAGED statement — the bootstrap artifact between ``init`` and the
    privileged install, and what that install consumes), and
    :func:`local_operator.operator.trust.anchor_trio` builds the values, whose
    ``spki_fp`` is ``local_operator.operator.verify.spki_fp`` — the value
    ``lop operator anchor export`` prints as "the value to compare". Mint,
    approve, :func:`verify_for_run` and the onboarding runner all read through
    those two functions, so the card a human approves and the statement a runner
    plants cannot disagree about which file, or which truncation, they mean.
    ``None`` when neither statement exists: there is nothing to plant or to
    verify against. The staged read resolves against ``root`` (the ambient
    config dir when omitted), so a caller acting on an explicit store root reads
    THAT root's statement.
    """
    from local_operator.operator.trust import anchor_trio, load_local_anchor

    anchor = load_local_anchor(root)
    if anchor is None:
        return None
    return {**anchor_trio(anchor), "spki": anchor.spki}


def _verify_decision_signature(
    record: Mapping[str, Any],
    *,
    decision: str,
    decided_at: float,
    signature_hex: str,
    spki: bytes,
) -> None:
    """Verify a decision signature or refuse ``approval_signature_invalid``."""
    from local_operator.operator.verify import verify_signature

    try:
        signature = bytes.fromhex(str(signature_hex))
    except ValueError:
        signature = b""
    message = signed_payload(
        kind=str(record.get("kind")),
        request_id=str(record.get("request_id")),
        request_digest=str(record.get("request_digest")),
        decision=decision,
        decided_at=decided_at,
    )
    if not verify_signature(spki=spki, message=message, signature=signature):
        raise MeshRefusal(
            "approval_signature_invalid",
            "the decision signature did not verify against this machine's operator key; "
            "nothing was written",
        )


# ---------------------------------------------------------------------------
# Transitions (F2) — the ONE gate every writer routes through
# ---------------------------------------------------------------------------


def _require_transition(record: Mapping[str, Any], target: str) -> None:
    """Fail closed unless ``state → target`` is a frozen matrix row.

    Every mutation calls this FIRST (after materializing a due expiry), so "only
    §2.4's matrix transitions; anything else fails closed" cannot be forgotten
    at one of the writers.
    """
    state = str(record.get("state") or "")
    allowed = _ALLOWED_TRANSITIONS.get(state, frozenset())
    if target not in allowed:
        raise MeshRefusal(
            "approval_decision_conflict",
            f"an approval in state {state!r} cannot become {target!r}; the first decision wins",
        )


def _materialize_expiry(record: dict[str, Any], now: float, root: Path | None) -> bool:
    """A WRITER's view of the fold: if the window has passed, land ``expired``.

    Returns True when it changed the record (and wrote it). Only writers call
    this — readers fold without writing (:func:`presented`). The change is a
    matrix row (any live state → ``expired``), audited as ``onboard_expired``.
    """
    expires_at = record.get("expires_at")
    if (
        not isinstance(expires_at, (int, float))
        or expires_at <= 0
        or record.get("state") in TERMINAL_STATES
        or now < float(expires_at)
        or expiry_deferred(record, now)
    ):
        return False
    if _settle_stale_decided_run(record, now, root):
        # The stale run settles ``failed``, NOT ``expired`` (§2.1): what ended it was a
        # runner that died, and rollout watch counts exactly these (§11). This pass
        # writes only that edge; ``failed`` past the window folds to ``expired`` for
        # readers (``presented``) and at the next writer, so "Try again" is still only
        # offered while the window is open. True, like an expiry: every caller that
        # checks this result must stop exactly as it would on ``expired`` (``begin_run``
        # in particular must not take ``failed -> connecting`` past the window).
        return True
    _require_transition(record, STATE_EXPIRED)
    record["state"] = STATE_EXPIRED
    record["decided_at"] = float(now)
    record["audit"].append("onboard_expired")
    _write_record(record, root)
    _audit(
        "onboard_expired",
        actor="self",
        subject=str(record.get("approval_id")),
        root=root,
        detail={"kind": str(record.get("kind"))},
    )
    return True


def _settle_stale_decided_run(record: dict[str, Any], now: float, root: Path | None) -> bool:
    """A decision-scoped record whose run went stale past its window settles ``failed``.

    Pairing design v2 §2.1: a stale run is a run that stopped (its pid is gone), not
    a window that ran out, so its record says ``failed`` with a ``stale`` receipt
    before the fold may expire it. Mutates ``record`` in place; the caller writes.
    Only ``connecting`` records of a ``decision``-scope op whose decision landed
    inside the window qualify; everything else is the ordinary fold.
    """
    if str(record.get("state")) != STATE_CONNECTING:
        return False
    from local_operator.network import approval_ops

    kind = str(record.get("kind") or "")
    if approval_ops.expiry_scope(kind) != approval_ops.EXPIRY_SCOPE_DECISION:
        return False
    decided = record.get("decided_at")
    expires_at = record.get("expires_at")
    if not isinstance(decided, (int, float)) or not isinstance(expires_at, (int, float)):
        return False
    if float(decided) >= float(expires_at) or not run_is_stale(record, now=now):
        return False
    _require_transition(record, STATE_FAILED)
    run = _active_run(record) or {}
    record["state"] = STATE_FAILED
    record.setdefault("receipts", []).append(
        {
            "run_id": str(run.get("run_id") or ""),
            "step": "stale",
            "at": float(now),
            "ok": False,
            "detail": "the run stopped reporting before it finished; nothing else ran",
            "digest": "",
        }
    )
    record.setdefault("audit", []).append("onboard_run_stale")
    _write_record(record, root)
    _audit(
        "onboard_run_stale",
        actor="self",
        subject=str(record.get("approval_id")),
        root=root,
        detail={"kind": kind},
    )
    return True


def _record_decision(
    approval_id: str,
    *,
    decision: str,
    decided_at: float | None,
    signature_hex: str | None,
    root: Path | None,
    expected_digest: str | None = None,
    changed: MeshRefusal | None = None,
) -> dict[str, Any]:
    """The shared spine of approve/deny: guards, signature, write-once, audit.

    ``expected_digest`` re-checks, under the record lock, the digest a typed surface
    displayed and validated BEFORE its prompt (no lock spans the OS prompt). ``changed``
    is that surface's own refusal for a mismatch; the enrollment card's is the default.
    """
    lock = _record_lock(approval_id, root)
    if (
        decision == "approve"
        and _load_raw(approval_id, root).get("kind") == KIND_FILE_DEVICE_APPROVAL
    ):
        # The new kind alone performs local-control preflight BEFORE acquiring
        # a mutation lock. Its inner guards do only local immutable/CAS reads.
        from local_operator.network.file_device_approval import decision_lock

        lock = decision_lock(approval_id, root)
    with lock:
        record = _load_raw(approval_id, root)
        # RECOMPUTED, not only the stored field (agent review #3002 round 1, R1): an edit to
        # ``what`` inside the prompt window that leaves the ``request_digest`` field alone
        # matched the field and had a decision written onto a record nobody reviewed.
        if expected_digest is not None and (
            record.get("request_digest") != expected_digest
            or request_digest(record) != expected_digest
        ):
            raise changed or MeshRefusal("network_enrollment_snapshot_changed", enrollment.REMEDY)
        moment = time.time()
        if _materialize_expiry(record, moment, root):
            raise MeshRefusal(
                "approval_expired",
                "this approval's window has passed; it cannot be answered — "
                "file a new request to try again",
            )
        state = str(record.get("state"))
        target = STATE_APPROVED if decision == "approve" else STATE_DENIED

        if state in TERMINAL_STATES:
            if state == STATE_EXPIRED:
                raise MeshRefusal(
                    "approval_expired",
                    "this approval's window has passed; it cannot be answered — "
                    "file a new request to try again",
                )
            if state == STATE_WITHDRAWN:
                # NOT "the first decision wins": no operator decision ever
                # existed — the requester settled this one, and a refusal must
                # not render a withdrawal as a declined request.
                raise MeshRefusal(
                    "approval_decision_conflict",
                    "this request was withdrawn by its requester; the operator "
                    "was never asked and there is nothing to answer — a renewed "
                    "intent is a new request",
                )
            if state == STATE_CONNECTED and decision == "deny":
                raise MeshRefusal(
                    "approval_already_connected",
                    "this approval is already connected; denying it now would not undo "
                    "anything — remove the device instead if that is the intent",
                )
            raise MeshRefusal(
                "approval_decision_conflict",
                f"this approval was already decided ({state}); the first decision wins, "
                "and a retry is a new request",
            )
        if decision == "approve" and record.get("kind") == KIND_GUARD_CONSENT:
            # A login can change while the OS confirmation is open.
            from local_operator.guard import consent_op

            consent_op.require_current(record, root)
        if decision == "deny" and str(record.get("kind")) == KIND_GUARD_CONSENT:
            # THE PER-KIND DENY GUARD: a Guard card is never denied beside a grant that is in
            # flight or landed (L2d S-1). Checked here, under the record lock, so no surface
            # can write "denied" over a live consent however it got to the store.
            from local_operator.guard import consent_op

            consent_op.require_deny_safe(record, root)
        if decision == "deny" and state == STATE_CONNECTING:
            # MID-RUN DENY: the write lands (write-once) and the RUNNER stops at
            # its next step check (``verify_for_run`` refuses a denied record). A
            # receipt lands with the decision so the record itself shows where the
            # deny arrived — the steps already executed stay, above it.
            run_id = ""
            for prior in reversed(record.get("receipts") or []):
                if isinstance(prior, Mapping) and prior.get("run_id"):
                    run_id = str(prior["run_id"])
                    break
            record.setdefault("receipts", []).append(
                {
                    "run_id": run_id,
                    "step": "deny",
                    "at": float(decided_at if decided_at is not None else moment),
                    "ok": True,
                    "detail": "the operator denied this while it was running; the runner "
                    "stops at its next step check",
                    "digest": "",
                }
            )
        _require_transition(record, target)
        if decision == "approve":
            # THE PER-KIND DECISION GUARD (S4a-pair-op). A pairing is the one decision that
            # issues a STANDING signer, and its first lock is a code the person transcribed
            # from the phone. ``check_ack`` runs that check BEFORE the caller reaches its
            # signer; this is the write-side half of the same rule, so a signature obtained
            # any other way -- a future route, a script, a surface that grows an approve
            # button -- is never RECORDED. ``approval_ops`` already refuses this kind on both
            # generic approvers, which is what keeps those surfaces from signing at all.
            if str(record.get("kind")) == KIND_OPERATOR_DEVICE_PAIR:
                from local_operator.operator import pair_op

                pair_op.require_acked(record)
            if str(record.get("kind")) == KIND_FILE_DEVICE_APPROVAL:
                from local_operator.network.file_device_approval import require_current

                # Local checks only under this record lock: canonical /me ran
                # before the prompt and is checked again before state activation.
                require_current(record, root)

        decided = float(decided_at if decided_at is not None else moment)
        signature: dict[str, Any] | None = None
        if decision == "approve":
            trio = local_anchor_trio(root)
            if trio is None:
                raise MeshRefusal(
                    "approval_anchor_unavailable",
                    "this machine has no operator key to verify an approval against; "
                    "ask Local Operator to set up operator authority here first",
                )
            anchor = record.get("what")
            anchor = anchor.get("anchor") if isinstance(anchor, Mapping) else None
            if not isinstance(anchor, Mapping):
                # FAIL CLOSED (R1-5 / QA Q2): every shipped mint records the trio
                # and the card's "matches your operator key" presumes it, so a
                # record WITHOUT provenance has nothing to compare — there is no
                # way to say the decision matches the request it claims to answer.
                # Refusing here points the same direction as a mismatch; approving
                # anyway was the one branch that skipped the comparison entirely.
                raise MeshRefusal(
                    "approval_anchor_missing",
                    "this request carries no operator-key provenance, so a decision cannot "
                    "be checked against it; nothing was written",
                )
            mismatched = [
                field_name
                for field_name in ("key_id", "spki_fp", "statement_digest")
                if str(anchor.get(field_name) or "") != str(trio[field_name])
            ]
            if mismatched:
                # THE REMEDY IS REFILE for both shapes this catches (F5 review,
                # Q1): a genuine rotation and a card filed under the retired
                # 12-hex fingerprint both leave the request naming a statement
                # this machine does not hold, and re-filing records the current
                # one. The clause names the mismatched fields in the same product
                # words the runner's refusal uses (``TRIO_LABELS``).
                from local_operator.operator.trust import TRIO_LABELS

                labels = ", ".join(
                    TRIO_LABELS.get(field_name, field_name) for field_name in mismatched
                )
                raise MeshRefusal(
                    "approval_anchor_mismatch",
                    "this request was filed for an operator key that does not match "
                    f"the one this machine holds ({labels}) — refile the request "
                    "against the current key; nothing was written",
                )
            if not signature_hex:
                raise MeshRefusal(
                    "approval_signature_invalid",
                    "approving needs the operator's signature; this surface supplied none",
                )
            _verify_decision_signature(
                record,
                decision="approve",
                decided_at=decided,
                signature_hex=signature_hex,
                spki=trio["spki"],
            )
            signature = {
                "by": f"operator:{trio['key_id']}",
                "alg": "ES256",
                "sig": str(signature_hex),
                "key_id": str(trio["key_id"]),
                "cert": None,
            }
        elif signature_hex:
            # A signed DENY is accepted when a surface offers one (the payload
            # format carries ``deny`` too); it is never REQUIRED, because a deny
            # settles in the safe direction and must keep working from every
            # surface (§2.4).
            trio = local_anchor_trio(root)
            if trio is not None:
                _verify_decision_signature(
                    record,
                    decision="deny",
                    decided_at=decided,
                    signature_hex=signature_hex,
                    spki=trio["spki"],
                )
                signature = {
                    "by": f"operator:{trio['key_id']}",
                    "alg": "ES256",
                    "sig": str(signature_hex),
                    "key_id": str(trio["key_id"]),
                    "cert": None,
                }

        record["state"] = target
        record["decided_at"] = decided
        record["signature"] = signature
        record["audit"].append(f"onboard_{'approved' if decision == 'approve' else 'denied'}")
        _write_record(record, root)
        if decision == "approve" and signature is not None:
            # The audit carries WHICH public key the authorisation named (public
            # fingerprints only — never material): an incident review of "what
            # could be installed from this decision" starts here.
            planted = record.get("what")
            planted = planted.get("anchor") if isinstance(planted, Mapping) else None
            audit_detail: dict[str, Any] = {
                "kind": str(record.get("kind")),
                "key_id": str(signature.get("key_id") or ""),
                "spki_fp": (
                    str((planted or {}).get("spki_fp") or "")
                    if isinstance(planted, Mapping)
                    else ""
                ),
            }
        else:
            audit_detail = {"kind": str(record.get("kind"))}
        _audit(
            f"onboard_{'approved' if decision == 'approve' else 'denied'}",
            actor="self",
            subject=approval_id,
            root=root,
            detail=audit_detail,
        )
        if decision == "approve" and str(record.get("kind")) == KIND_OPERATOR_DEVICE_PAIR:
            # The pairing's own row beside the store's generic one: WHICH device was made a
            # signer, under which key, and at what assurance (``presence`` proves a person
            # signed; ``file_only`` does not). ``operator/pair_op.py`` owns the vocabulary.
            from local_operator.operator import pair_op

            pair_op.audit_signed(record, approval_id, root)
        return presented(record, moment)


def approve(
    approval_id: str,
    *,
    signature_hex: str,
    decided_at: float,
    root: Path | None = None,
) -> dict[str, Any]:
    """``requested → approved``: the operator's gesture, verified before the write.

    The signature is over :func:`signed_payload` with ``decision="approve"`` and
    the SAME ``decided_at`` the caller is about to store — it is verified
    against the local operator key BEFORE the file is touched
    (``approval_signature_invalid``), and the anchor provenance is re-derived
    and compared first (``approval_anchor_mismatch``). Write-once: any state
    that has already been decided refuses (``approval_decision_conflict``).
    """
    if approval_id.startswith("apn_"):
        raise MeshRefusal(enrollment.CONFIRMATION, enrollment.REMEDY)
    return _record_decision(
        approval_id,
        decision="approve",
        decided_at=decided_at,
        signature_hex=signature_hex,
        root=root,
    )


def deny(
    approval_id: str,
    *,
    decided_at: float | None = None,
    signature_hex: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """``requested|approved|connecting|failed → denied``: ordinary, write-once, safe direction.

    Allowed from ``requested`` and from ``approved`` any time before the runner's
    next step check; from ``connecting`` (the deny write lands and the RUNNER
    observes it and stops at its next step check, the receipts showing where);
    and from ``failed`` (an operator abandoning a failed-but-retryable request).
    Refused after ``connected`` (``approval_already_connected``) and on any
    already-decided record (``approval_decision_conflict``).
    """
    return _record_decision(
        approval_id,
        decision="deny",
        decided_at=decided_at,
        signature_hex=signature_hex,
        root=root,
    )


#: The identity keys every filing surface writes into ``requested_by`` and a
#: withdrawer must present back. Compared as strings with a missing key
#: normalizing to empty, so a surface that could not mint a device id files and
#: withdraws with the same shape. This is the whole of "the requester" a
#: device-local store can honestly check — the store is same-uid by design.
_REQUESTER_KEYS = ("surface", "session_id", "device_id")


def _same_requester(record: Mapping[str, Any], presented: Mapping[str, Any]) -> bool:
    filed = record.get("requested_by")
    filed = filed if isinstance(filed, Mapping) else {}
    return all(
        str(filed.get(key) or "") == str(presented.get(key) or "") for key in _REQUESTER_KEYS
    )


def withdraw(
    approval_id: str,
    *,
    requested_by: Mapping[str, Any],
    root: Path | None = None,
    _check_record: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """``requested → withdrawn``: the requester settles its OWN un-actioned request.

    THE HONEST PRIMITIVE (drill finding, 2026-10-04): a lane that files a
    redundant card has no truthful end-state in the older vocabulary — ``deny``
    puts "the operator said no" over a decision he never made, ``mark_failed``
    claims a run that never happened, and waiting the window out leaves the
    pending card in front of the operator for up to an hour. Withdrawal is the
    requester's own settle: no operator involvement, no signature, ONE write
    under the record's flock, the record's own trail naming the requester as the
    withdrawer ("filed by X, withdrawn by X"), and a mesh-audit row beside it.

    WRITE-ONCE AND NARROW: allowed only from ``requested`` — after any answer,
    run or settlement the normal paths own it (approve/deny, retry, expiry) —
    and only from the requester: ``requested_by`` must supply the record's own
    identity keys, which is the whole of "the requester" this device-local
    store can honestly check. A non-requester's withdrawal refuses and writes
    nothing.
    """
    _require(isinstance(requested_by, Mapping), "requested_by must be an object")
    with _record_lock(approval_id, root):
        record = _load_raw(approval_id, root)
        # A linked queue may need to verify the precise outgoing request, not
        # just the requester. Check its immutable snapshot before any write.
        if _check_record is not None:
            _check_record(record)
        moment = time.time()
        # Both arrivals of a lapsed window answer ALIKE (review round 1, NIT-2):
        # the fold this call materializes, and one a prior writer (the filing
        # sweep, any later writer) already landed — exactly as deny's two
        # equivalents do. Either way there is nothing left to withdraw.
        _materialize_expiry(record, moment, root)
        state = str(record.get("state"))
        if state == STATE_EXPIRED:
            raise MeshRefusal(
                "approval_expired",
                "this approval's window has passed — it has expired on its own, and "
                "there is nothing left to withdraw",
            )
        if state != STATE_REQUESTED:
            # Tailored so the refusal points at the path that DOES own the record
            # now rather than a bare "no": each state has exactly one.
            if state in (STATE_APPROVED, STATE_CONNECTING):
                tail = (
                    "if the run should not go on, the operator can deny it — the runner "
                    "stops at its next step check"
                )
            elif state == STATE_FAILED:
                tail = "a failed request can be retried until its window closes"
            elif state == STATE_CONNECTED:
                tail = (
                    "the device is already connected — remove the device instead if that "
                    "is the intent"
                )
            else:
                tail = "a settled record is never re-opened"
            raise MeshRefusal(
                "approval_withdraw_conflict",
                f"this approval is already {state}; a withdrawal only precedes an answer "
                f"— {tail}; nothing was written",
            )
        if not _same_requester(record, requested_by):
            filed = record.get("requested_by")
            filed = filed if isinstance(filed, Mapping) else {}
            who = " ".join(
                str(part) for part in (filed.get("surface"), filed.get("session_id")) if part
            )
            raise MeshRefusal(
                "approval_requester_mismatch",
                "only the requester can withdraw this request"
                + (f" (filed by {who})" if who else "")
                + "; this call did not supply that requester's identity, and nothing "
                "was written",
            )
        _require_transition(record, STATE_WITHDRAWN)
        record["state"] = STATE_WITHDRAWN
        # ``decided_at`` is the settle moment — the field the sweep ages a
        # terminal record from, exactly as for a materialized expiry. No
        # signature rides this transition, ever: nothing here claims an operator
        # gesture. ``withdrawn_by`` mirrors the VERIFIED requester block, so the
        # record's own trail reads "filed by X, withdrawn by X" without a reader
        # re-deriving the rule.
        record["decided_at"] = float(moment)
        withdrawn_by = dict(record.get("requested_by") or {})
        record["withdrawn_by"] = withdrawn_by
        record["audit"].append("onboard_withdrawn")
        _write_record(record, root)
        _audit(
            "onboard_withdrawn",
            actor="self",
            subject=approval_id,
            root=root,
            detail={
                "kind": str(record.get("kind")),
                "surface": str(withdrawn_by.get("surface") or ""),
                "session_id": str(withdrawn_by.get("session_id") or ""),
            },
        )
        return presented(record, moment)


# ---------------------------------------------------------------------------
# The runner's half: run ids, receipts, terminal transitions
# ---------------------------------------------------------------------------


def _active_run(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """The run block ``begin_run`` writes, or ``None`` on a pre-lease record.

    Additive and mutable, like ``receipts``: the frozen immutable request is
    what ``request_digest`` covers, so a record written by an older build loads
    with no ``run`` block at all and :func:`run_is_stale` falls back to the
    receipt-age bound for exactly those records.
    """
    run = record.get("run")
    return dict(run) if isinstance(run, Mapping) else None


def _newest_activity(record: Mapping[str, Any], run: Mapping[str, Any] | None) -> float:
    """The latest moment this record's run can be shown to have been alive.

    The lease's ``started_at`` or the newest receipt, whichever is later — so a
    run that has begun but not yet appended its first receipt (the invite step
    runs on ``begin_run``'s own edge) is still timed from its start, not from
    the request's creation.
    """
    moments: list[float] = []
    if run is not None:
        started = run.get("started_at")
        if isinstance(started, (int, float)):
            moments.append(float(started))
    receipts = record.get("receipts")
    if isinstance(receipts, list) and receipts:
        last = receipts[-1]
        if isinstance(last, Mapping) and isinstance(last.get("at"), (int, float)):
            moments.append(float(last["at"]))
    return max(moments) if moments else 0.0


def run_is_stale(record: Mapping[str, Any], *, now: float | None = None) -> bool:
    """Whether a ``connecting`` record's run may be superseded by a NEW run.

    THE SEMANTICS, pinned here because ``begin_run`` and the CLI's run gate both
    must answer with one voice:

    * a record that is not ``connecting`` is never "stale" — every other state
      already refuses or re-enters on its own rules;
    * a run whose lease names a pid that is STILL ALIVE is never stale. This is
      the double-entry guard: a live runner cannot be overtaken, whatever the
      clock says (``procstate.pid_alive`` fails closed — any doubt answers
      alive — which is the direction this check wants);
    * a run whose lease names a pid that is gone is stale NOW: the process that
      owned it exited, so nothing it started can still be mid-flight;
    * a RECORD WITH NO LEASE — written before the ``run`` block existed — falls
      back to the receipt-age bound (:data:`STALE_RUN_AFTER_S`): a live runner
      can never leave a longer gap than its own largest step timeout, so
      silence past the bound means no step is in flight. That fallback is the
      one place where liveness is inferred from silence instead of a pid, and
      it is a FALLBACK by design: every record this build writes carries the
      lease, so the inference only ever applies to pre-upgrade stragglers.
    """
    if str(record.get("state")) != STATE_CONNECTING:
        return False
    moment = time.time() if now is None else now
    run = _active_run(record)
    pid = run.get("pid") if run is not None else None
    if isinstance(pid, int) and pid > 0:
        from local_operator import procstate

        return not procstate.pid_alive(pid)
    newest = _newest_activity(record, run)
    if newest <= 0.0:
        # No lease AND no receipt: nothing dates the run at all, so nothing can
        # prove it dead. Fail closed — the card stays put and its window still
        # resolves it; guessing would risk double-running a live first step.
        return False
    return moment - newest > STALE_RUN_AFTER_S


def begin_run(
    approval_id: str, *, run_id: str, runner_pid: int | None = None, root: Path | None = None
) -> dict[str, Any]:
    """``approved|failed → connecting``, or supersede a run that stopped reporting.

    A retry is the SAME record with a NEW ``run_id`` (§2.4); the receipts of
    earlier runs stay, so the record reads as a history rather than a reset.

    A ``connecting`` record whose run lease is stale (drill finding,
    2026-10-04; :func:`run_is_stale` owns the definition) is superseded FIRST,
    through the matrix's own two edges — ``connecting → failed`` with a
    ``step=superseded`` receipt that names the stopped run, then ``failed →
    connecting`` for this one — and writes the record exactly ONCE, so no
    reader ever observes the intermediate state. The supersede receipt states
    the fact ("the run stopped reporting; superseded") and never invents a
    step failure: nothing here knows which step, if any, the dead run was
    running.

    Every successful call writes the run LEASE — ``{run_id, pid, started_at}`` —
    which is what makes the next staleness question answerable from a pid
    rather than from silence. ``runner_pid`` is the calling runner's own pid;
    ``None`` is legal (a store-level caller with no process identity) and falls
    back to the receipt-age rule next time.
    """
    _require(bool(str(run_id)), "a run needs a run id")
    with _record_lock(approval_id, root):
        record = _load_raw(approval_id, root)
        moment = time.time()
        if _materialize_expiry(record, moment, root):
            raise MeshRefusal(
                "approval_expired",
                "this approval's window has passed and it cannot run; file a new request",
            )
        state = str(record.get("state"))
        if state == STATE_CONNECTING:
            if not run_is_stale(record, now=moment):
                run = _active_run(record) or {}
                holder = str(run.get("run_id") or "") or "an earlier run"
                raise MeshRefusal(
                    "approval_run_in_flight",
                    f"this approval already has a run in flight ({holder}); a second "
                    "runner would double-execute it. Wait for it to finish, or retry "
                    "once it has stopped reporting.",
                )
            _require_transition(record, STATE_FAILED)
            stopped = _active_run(record) or {}
            record["state"] = STATE_FAILED
            record.setdefault("receipts", []).append(
                {
                    "run_id": str(stopped.get("run_id") or ""),
                    # NOT a step name: ``step``'s other values are the runner's
                    # eight steps, and round 1 read "aborted" + ok=False at a
                    # glance as one of them failing (D5). "superseded" cannot
                    # be confused for a step and states what actually happened.
                    "step": "superseded",
                    "at": moment,
                    "ok": False,
                    "detail": (
                        "the run was superseded: it stopped reporting and a new run "
                        "replaced it; this receipt records the supersede itself — no "
                        "step result is recorded here"
                    ),
                    "digest": "",
                }
            )
            record["audit"].append("onboard_superseded")
            _audit(
                "onboard_superseded",
                actor="self",
                subject=approval_id,
                root=root,
                detail={
                    "kind": str(record.get("kind")),
                    "run_id": str(stopped.get("run_id") or ""),
                },
            )
            state = STATE_FAILED
        if state not in (STATE_APPROVED, STATE_FAILED):
            raise MeshRefusal(
                "approval_not_runnable",
                f"this approval is {state!r} and cannot run; "
                + (
                    "it still needs the operator's approval"
                    if state == STATE_REQUESTED
                    else "a terminal record is never re-runnable"
                ),
            )
        _require_transition(record, STATE_CONNECTING)
        record["state"] = STATE_CONNECTING
        record["run"] = {
            "run_id": str(run_id),
            "pid": int(runner_pid) if isinstance(runner_pid, int) and runner_pid > 0 else None,
            "started_at": moment,
        }
        _write_record(record, root)
        return presented(record, moment)


def append_receipt(
    approval_id: str,
    *,
    run_id: str,
    step: str,
    ok: bool,
    detail: str = "",
    digest: str = "",
    at: float | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Append one step receipt while a run is in flight.

    A receipt NEVER touches ``state``/``signature`` (F3) and is refused on a
    record that is not ``connecting`` — in particular on a decided record, with
    one exception baked into the design: the runner's own in-flight path, which
    is exactly what ``connecting`` is. ``detail`` is the step's fixed-vocabulary
    observation, never credential material.
    """
    _require(bool(str(step)), "a receipt needs a step name")
    with _record_lock(approval_id, root):
        return _append_receipt_locked(
            approval_id,
            run_id=run_id,
            step=step,
            detail=detail,
            root=root,
            ok=ok,
            digest=digest,
            at=at,
        )


def _append_receipt_locked(
    approval_id: str,
    *,
    run_id: str,
    step: str,
    ok: bool,
    detail: str = "",
    digest: str = "",
    at: float | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Append one step receipt while a run is in flight.

    A receipt NEVER touches ``state``/``signature`` (F3) and is refused on a
    record that is not ``connecting`` — in particular on a decided record, with
    one exception baked into the design: the runner's own in-flight path, which
    is exactly what ``connecting`` is. ``detail`` is the step's fixed-vocabulary
    observation, never credential material.
    """
    _require(bool(str(step)), "a receipt needs a step name")
    record = _load_raw(approval_id, root)
    if str(record.get("state")) != STATE_CONNECTING:
        raise MeshRefusal(
            "approval_receipt_refused",
            f"a receipt can only land while this approval is running "
            f"(it is {record.get('state')!r})",
        )
    record.setdefault("receipts", []).append(
        {
            "run_id": str(run_id),
            "step": str(step),
            "at": float(at if at is not None else time.time()),
            "ok": bool(ok),
            "detail": str(detail)[:400],
            "digest": str(digest),
        }
    )
    _write_record(record, root)
    return presented(record)


def mark_failed(
    approval_id: str,
    *,
    run_id: str,
    step: str,
    detail: str = "",
    root: Path | None = None,
    enrollment_failure: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``connecting → failed``: a step failed; the receipt names it.

    ``failed`` is retry-eligible until the window closes (``begin_run``
    re-enters with a new run id) — which is why the failure receipt is written
    in the same locked mutation as the state.
    """
    with _record_lock(approval_id, root):
        record = _load_raw(approval_id, root)
        _require_transition(record, STATE_FAILED)
        record["state"] = STATE_FAILED
        record.setdefault("receipts", []).append(
            {
                "run_id": str(run_id),
                "step": str(step),
                "at": time.time(),
                "ok": False,
                "detail": str(detail)[:400],
                "digest": "",
            }
        )
        if enrollment_failure is not None:
            record["receipts"][-1]["data"] = enrollment.failure_report(
                record, enrollment_failure, root=root
            )
        record["audit"].append("onboard_failed")
        _write_record(record, root)
        _audit(
            "onboard_failed",
            actor="self",
            subject=approval_id,
            root=root,
            detail={"kind": str(record.get("kind")), "step": str(step)},
        )
        return presented(record)


def append_stopped_receipt(
    approval_id: str,
    *,
    run_id: str,
    step: str,
    detail: str = "",
    root: Path | None = None,
) -> dict[str, Any] | None:
    """The failed receipt for a run a mid-run DENY stopped; the state stays ``denied``.

    WHY A SEPARATE WRITER: ``connecting → denied`` is a matrix row whose receipt
    promises "the runner stops at its next step check", and the runner that stops
    must leave a receipt saying so. ``append_receipt`` refuses every record that is
    not ``connecting`` and ``mark_failed`` refuses ``denied → failed`` (the deny is
    final), so neither can write it. This writer is narrow on purpose: it lands
    ONLY on a ``denied`` record, never touches ``state``/``signature`` (F3), and
    answers ``None`` without writing when the record is in any other state, since
    that record belongs to whichever writer moved it (agent review round 4, n1:
    this used to live in ``operator/pair_op.py``, reaching into the store's
    private helpers with no audit line).
    """
    _require(bool(str(step)), "a receipt needs a step name")
    with _record_lock(approval_id, root):
        record = _load_raw(approval_id, root)
        if str(record.get("state")) != STATE_DENIED:
            return None
        record.setdefault("receipts", []).append(
            {
                "run_id": str(run_id),
                "step": str(step),
                "at": time.time(),
                "ok": False,
                "detail": str(detail)[:400],
                "digest": "",
            }
        )
        _write_record(record, root)
        # The run DID fail, so the existing event is the true one; the record's own
        # ``audit`` fold is left alone because its last entry, ``onboard_denied``, is
        # the record's state and must stay so.
        _audit(
            "onboard_failed",
            actor="self",
            subject=approval_id,
            root=root,
            detail={"kind": str(record.get("kind")), "step": str(step), "run_id": str(run_id)},
        )
        return presented(record)


def mark_connected(
    approval_id: str,
    *,
    run_id: str,
    step: str = "verify",
    detail: str = "",
    root: Path | None = None,
    enrollment_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``connecting → connected``: every step verified. TERMINAL.

    The record is never re-openable and never re-runnable after this (§2.2's
    single-use definition); the final receipt lands in the same mutation.
    """
    with _record_lock(approval_id, root):
        return _mark_connected_locked(
            approval_id,
            run_id=run_id,
            step=step,
            detail=detail,
            root=root,
            **({"enrollment_report": enrollment_report} if enrollment_report is not None else {}),
        )


def _mark_connected_locked(
    approval_id: str,
    *,
    run_id: str,
    step: str = "verify",
    detail: str = "",
    root: Path | None = None,
    enrollment_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``connecting → connected``: every step verified. TERMINAL.

    The record is never re-openable and never re-runnable after this (§2.2's
    single-use definition); the final receipt lands in the same mutation.
    """
    record = _load_raw(approval_id, root)
    _require_transition(record, STATE_CONNECTED)
    record["state"] = STATE_CONNECTED
    record.setdefault("receipts", []).append(
        {
            "run_id": str(run_id),
            "step": str(step),
            "at": time.time(),
            "ok": True,
            "detail": str(detail)[:400],
            "digest": "",
        }
    )
    if enrollment_report is not None:
        enrollment.require(record.get("kind") == enrollment.KIND)
        record["receipts"][-1]["data"] = enrollment.public_report(enrollment_report)
    record["audit"].append("onboard_connected")
    _write_record(record, root)
    _audit(
        "onboard_connected",
        actor="self",
        subject=approval_id,
        root=root,
        detail={"kind": str(record.get("kind"))},
    )
    return presented(record)


# ---------------------------------------------------------------------------
# Verification for the runner (F4, point 2)
# ---------------------------------------------------------------------------


def verify_for_run(approval_id: str, *, root: Path | None = None) -> dict[str, Any]:
    """Re-check a record before a step: the decision, then digest, then signature.

    THE ENFORCEMENT TOKEN CLAIM (§2.5) against a same-uid file: a launderer who
    edits the immutable fields changes the re-derived digest and is refused
    ``approval_record_tampered``; one who edits anything else cannot mint a new
    signature, so the re-verification fails. Returns the folded record when it
    holds; raises the typed refusal otherwise — the caller records a failed
    receipt naming the check and refuses to run.

    FIRST, the operator's DECISION: a deny that landed while the run was in
    flight refuses ``approval_denied`` here, which is the runner's stop signal
    between steps.
    """
    record = _load_raw(approval_id, root)
    # THE RUNNER'S DECISION CHECK (frozen revision, slice (a) remediation): a
    # deny may land mid-run, and the runner must observe it BEFORE every step.
    # ``denied`` is reachable from ``connecting`` now, so a step loop that calls
    # this between steps stops here rather than executing past the operator's
    # decision; the receipts on the record show where it stopped.
    if str(record.get("state")) == STATE_DENIED:
        raise MeshRefusal(
            "approval_denied",
            "this approval was denied while it was running; the runner stops here — "
            "no further step is executed",
        )
    derived = request_digest(record)
    if derived != str(record.get("request_digest") or ""):
        raise MeshRefusal(
            "approval_record_tampered",
            "this approval's request no longer matches the digest it was signed over; "
            "it will not be executed — file a new request",
        )
    signature = record.get("signature")
    if not isinstance(signature, Mapping) or not signature.get("sig"):
        raise MeshRefusal(
            "approval_record_tampered",
            "this approval carries no decision signature; it will not be executed",
        )
    trio = local_anchor_trio(root)
    if trio is None:
        raise MeshRefusal(
            "approval_anchor_unavailable",
            "this machine has no operator key to re-verify the approval against; "
            "ask Local Operator to set up operator authority here first",
        )
    message = signed_payload(
        kind=str(record.get("kind")),
        request_id=str(record.get("request_id")),
        request_digest=str(record.get("request_digest")),
        decision="approve",
        decided_at=float(record.get("decided_at") or 0.0),
    )
    from local_operator.operator.verify import verify_signature

    try:
        raw_sig = bytes.fromhex(str(signature.get("sig")))
    except ValueError:
        raw_sig = b""
    if not verify_signature(spki=trio["spki"], message=message, signature=raw_sig):
        raise MeshRefusal(
            "approval_record_tampered",
            "the decision signature no longer verifies against this machine's operator "
            "key; the approval will not be executed — file a new request",
        )
    if record.get("kind") == KIND_FILE_DEVICE_APPROVAL:
        from local_operator.network.file_device_approval import require_current

        require_current(record, root)
    return presented(record)


# ---------------------------------------------------------------------------
# Retention: the sweep (§2.4)
# ---------------------------------------------------------------------------


def _terminal_at(record: Mapping[str, Any]) -> float:
    """When a terminal record BECAME terminal, best-effort.

    ``decided_at`` for a decision or an expiry; otherwise the newest receipt
    (``connected`` is written with its final receipt in one mutation); otherwise
    ``created_at``. The fallback can only over-report age by the record's own
    lifetime, and the sweep's only use for it is a 30-day threshold.
    """
    decided = float(record.get("decided_at") or 0.0)
    if decided > 0:
        return decided
    receipts = record.get("receipts")
    if isinstance(receipts, list) and receipts:
        last = receipts[-1]
        if isinstance(last, Mapping) and isinstance(last.get("at"), (int, float)):
            return float(last["at"])
    return float(record.get("created_at") or 0.0)


def sweep(*, root: Path | None = None, now: float | None = None) -> dict[str, int]:
    """One state machine/retention rule over two isolated authority namespaces."""
    rows = [_sweep_namespace(root=root, now=now, enrollment_only=ns) for ns in (False, True)]
    return {key: sum(row[key] for row in rows) for key in rows[0]}


def _sweep_namespace(
    *, root: Path | None = None, now: float | None = None, enrollment_only: bool = False
) -> dict[str, int]:
    """Materialize due expiries, prune 30-day-terminal records, age tombstones.

    NO TIMER PROCESS EXISTS by design (§2.4): this runs opportunistically from
    writer paths (create, below) and once at relay start (``relay.RelayServer.
    _sweep_approvals_once``, the 2026-10-07 seat) — a device that stops
    onboarding stops touching the create path, so terminal records would
    otherwise sit past their window until a request that may never come. The
    counts it returns are for the caller's audit line. Best-effort by
    construction: a record another writer holds is serialized behind its own
    short flock (this pass waits for that transaction rather than failing on
    it — the lock is a blocking one), and a record whose guard refuses is
    skipped rather than failing the pass.
    """
    moment = time.time() if now is None else now
    materialized = pruned = 0
    tombstones = 0
    directory = approvals_dir(root, enrollment_only=enrollment_only)
    # The operator-binding proofs in use (manager decision M1, 2026-11-15): the
    # newest signed onboarding decision per network is what this device presents
    # to its nodes as "the operator's device" (``network.operator_binding``).
    # Pruning it would silently turn every node in that network back to "shown
    # on this node only" until the next onboarding, so it is exempt from the
    # 30-day terminal prune; older decisions still go. Computed BEFORE the loop:
    # it reads records without their locks, and the loop holds one lock at a time.
    binding_ids: frozenset[str] = frozenset()
    if directory.is_dir():
        try:
            from local_operator.network.operator_binding import retained_approval_ids

            binding_ids = retained_approval_ids(root)
        except Exception:  # noqa: BLE001 — a failed read keeps nothing extra, prunes as before
            binding_ids = frozenset()
    if directory.is_dir():
        for path in sorted(directory.glob("apn_*.json" if enrollment_only else "ap_*.json")):
            data = _read_json(path)
            if enrollment_only:
                approval_id = path.stem
            elif isinstance(data, dict) and isinstance(data.get("approval_id"), str):
                approval_id = data["approval_id"]
            else:
                continue
            try:
                with _record_lock(approval_id, root):
                    record = _load_raw(approval_id, root)
                    if _materialize_expiry(record, moment, root):
                        materialized += 1
                    # Executed scoped permission is durable authority, not an
                    # onboarding-window lease. Keep its signed immutable intent
                    # and execution proof for the owner-local scope reference;
                    # ordinary terminal requests retain the existing prune rule.
                    what = record.get("what")
                    permission_source = (
                        isinstance(what, dict)
                        and isinstance(what.get("credential_inheritance"), dict)
                        and any(
                            receipt.get("step") == "credential_inheritance"
                            and receipt.get("ok") is True
                            and receipt.get("digest") == record.get("request_digest")
                            and str(receipt.get("detail", "")).startswith(
                                "EXECUTED: scoped permission prepared"
                            )
                            for receipt in record.get("receipts", [])
                        )
                    )
                    if (
                        not permission_source
                        and approval_id not in binding_ids
                        and record.get("state") in TERMINAL_STATES
                        and (moment - _terminal_at(record) >= TERMINAL_PRUNE_AGE_S)
                    ):
                        _append_index_row(
                            {
                                "request_id": record.get("request_id"),
                                "request_digest": record.get("request_digest"),
                                "terminal_state": record.get("state"),
                                "pruned_at": moment,
                            },
                            root,
                            enrollment_only=enrollment_only,
                        )
                        os.unlink(record_path(approval_id, root))
                        pruned += 1
                    else:
                        continue
                # Windows cannot unlink an open sidecar. Only after the record
                # has been pruned and its lock released is cleanup possible.
                try:
                    os.unlink(lock_path(approval_id, root))
                except OSError:
                    pass
            except MeshRefusal:
                continue
        # Tombstones age out at 180 days: rewrite the index without them. The
        # rewrite is atomic (staged replace), so a crash leaves the old index
        # whole. RE-READ UNDER THE FLOCK: an append that landed between an
        # unlocked read and this replace would be dropped by the rewrite — the
        # race agent review round 1 flagged as F3, widened by the second sweep
        # trigger (relay start as well as create).
        with _index_flock(root, enrollment_only=enrollment_only):
            rows = read_index(root, enrollment_only=enrollment_only)
            fresh = [
                row
                for row in rows
                if isinstance(row.get("pruned_at"), (int, float))
                and moment - float(row["pruned_at"]) < TOMBSTONE_PRUNE_AGE_S
            ]
            if len(fresh) != len(rows):
                from local_operator.network import store

                text = "".join(
                    json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in fresh
                )
                store._write_private_text(index_path(root, enrollment_only=enrollment_only), text)
            tombstones = len(fresh)
    return {"materialized": materialized, "pruned": pruned, "tombstones": tombstones}


# ---------------------------------------------------------------------------
# Audit (best-effort; never raises)
# ---------------------------------------------------------------------------


def _audit(
    event: str,
    *,
    actor: str,
    subject: str,
    root: Path | None,
    detail: Mapping[str, Any] | None = None,
) -> None:
    """One mesh-audit event for a transition. Never raises.

    The audit log's own contract is "a lost record is worse than a dropped key"
    — and its writer already reports its own failures. A store mutation must not
    fail because an audit write did.
    """
    try:
        from local_operator.network.audit import AuditEvent, AuditLog

        log = AuditLog.from_config(root)
        try:
            log.record(
                AuditEvent(
                    event=event,
                    actor=actor,
                    subject=subject,
                    detail=dict(detail or {}),
                )
            )
        finally:
            log.close()
    except Exception:  # noqa: BLE001 — the mutation already landed; never raise here
        pass


def enrollment_snapshot(
    approval_id: str,
    *,
    authority_version: int,
    scope: str,
    digest: str,
    root: Path | None = None,
) -> dict[str, Any]:
    """Validate a displayed new-format snapshot BEFORE any presence/signing call.

    Typed acknowledgment prevents an ordinary older UI's generic Approve from
    obtaining a new-format signature. It is not proof of rendered pixels, nor a
    defense against arbitrary same-UID code. No lock spans the OS prompt.
    """
    enrollment.bound_profile(root)
    enrollment.require(
        approval_id.startswith("apn_")
        and type(authority_version) is int
        and authority_version == 1
        and scope == "network_only"
    )
    record = _load_raw(approval_id, root)
    if record.get("state") != STATE_REQUESTED:
        raise MeshRefusal(
            "approval_decision_conflict", "This enrollment card is no longer awaiting approval"
        )
    if time.time() >= record["expires_at"]:
        raise MeshRefusal(
            "approval_expired", "This enrollment window expired; review a new request"
        )
    if digest != record["request_digest"]:
        raise MeshRefusal("network_enrollment_snapshot_changed", enrollment.REMEDY)
    trio = local_anchor_trio(root)
    if trio is None or any(
        record["what"]["anchor"][key] != trio[key]
        for key in ("key_id", "spki_fp", "statement_digest")
    ):
        raise MeshRefusal(
            "approval_anchor_mismatch",
            "Review a new enrollment card against this device's current operator key",
        )
    return record


def approve_network_enrollment(
    approval_id: str,
    *,
    authority_version: int,
    scope: str,
    digest: str,
    root: Path | None = None,
) -> dict[str, Any]:
    """The SAME presence signer over one validated snapshot; recheck at write."""
    record = enrollment_snapshot(
        approval_id, authority_version=authority_version, scope=scope, digest=digest, root=root
    )
    decided_at = time.time()
    signature = sign_decision(
        kind=record["kind"],
        request_id=record["request_id"],
        request_digest=record["request_digest"],
        decided_at=decided_at,
    )
    return _record_decision(
        approval_id,
        decision="approve",
        decided_at=decided_at,
        signature_hex=signature,
        root=root,
        expected_digest=digest,
    )
