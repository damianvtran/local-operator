"""The team-bridge metadata store: one small stdlib SQLite database (H2).

WHAT THIS IS. Local operational metadata for the H2 primitives: the committed
owner, sync checkpoints, delivery refs, write-once ack intents and claim
leases. It is deliberately NOT a session store, NOT a message cache, and NOT
a wake/admission source. The contract (§13.9) permits operational metadata
outside the session stores and forbids a body cache; the H2 handoff's privacy
list is enforced here by SCHEMA + WHITELIST: there is no column for a body,
excerpt, summary, sender name/email, model reason, token or raw error.

WHY SQLITE. The alternative (one JSON document + lock + fsync) needs a
whole-document rewrite to keep refs + checkpoint + ack intent + claim CAS
consistent; SQLite transactions are the smaller correctness mechanism, and it
is an existing dependency-free pattern in this codebase
(``providers/auth_store.py``). Every mutation runs inside ONE transaction;
the connection uses an explicit bounded busy timeout and refuses to run
unlocked on contention.

FAIL-CLOSED LAW. Missing, corrupt, or unsupported-schema state means **no
authority**: :func:`Store.active_owner` returns ``None`` and the caller does
not proceed — it never re-enrolls from a generic preference. Every mutation
checks the live generation inside the same transaction, so a result that
returns after :meth:`Store.invalidate` cannot commit under the new run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Iterable, Iterator, Mapping, NamedTuple, Sequence

from local_operator.team_bridge.settings import (
    DEFAULT_TEAM_BRIDGE_SCREENING_AMBIENT_BUDGET_PER_HOUR,
    DEFAULT_TEAM_BRIDGE_SCREENING_BUDGET_PER_HOUR,
    DEFAULT_TEAM_BRIDGE_SCREENING_SENDER_BUDGET_PER_HOUR,
    DEFAULT_TEAM_BRIDGE_SCREENING_UNADDRESSED_BUDGET_PER_HOUR,
    ScreeningBudget,
)
from local_operator.team_bridge.types import (
    ACK_TARGETS,
    RECEIPT_ACK_TARGETS,
    SCREENING_CATEGORIES,
    AckTarget,
    FeedSeq,
    InboxCursor,
    MessageRef,
    OwnerSnapshot,
    ScreeningReceipt,
    TeamBridgeTypeError,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ACK_PENDING",
    "ACK_CONFIRMED",
    "ACK_CONFLICT",
    "CONNECTOR_CLAIM_TOKEN_PREFIX",
    "HARD_SECURITY_CATEGORIES",
    "SCHEMA_VERSION",
    "SCREENING_FAILURE_CLASSES",
    "Store",
    "StoreRefused",
    "TRUST_CAUTION_DISCARD_7D_S",
    "TRUST_CAUTION_DISCARD_24H_S",
    "TRUST_CAUTION_HARD_REJECT_WINDOW_S",
    "TRUST_WINDOW_S",
    "state_db_path",
]

#: Hard-security rejection categories that trigger the ``caution`` trust tier
#: within :data:`TRUST_CAUTION_HARD_REJECT_WINDOW_S` and count toward the
#: 90-day reject-rate gate. ``social_engineering`` and ``new_work_request``
#: automatic rejects are deliberately excluded so false-positive loops cannot
#: lock a legitimate teammate into ``caution``.
HARD_SECURITY_CATEGORIES = frozenset(
    {"prompt_injection", "personal_info_request", "malicious_link", "harassment"}
)
#: Rolling trust-ledger evaluation window (90 days).
TRUST_WINDOW_S = 90 * 86400.0
#: Hard-security reject window triggering ``caution`` (72 hours).
TRUST_CAUTION_HARD_REJECT_WINDOW_S = 72 * 3600.0
#: Single owner-signed Discard window triggering ``caution`` (24 hours).
TRUST_CAUTION_DISCARD_24H_S = 24 * 3600.0
#: Repeated (>= 2) owner-signed Discard window triggering ``caution`` (7 days).
TRUST_CAUTION_DISCARD_7D_S = 7 * 86400.0
_TRUST_TIERS = frozenset({"established", "active", "new", "caution", "untrusted"})
_PROMPT_ADDRESSED_VALUES = frozenset({"direct", "thread", "everyone", "ambient"})
_TRUST_LEDGER_BACKFILL_META_KEY = "trust_ledger_backfill_v10"
#: ``(index name, table and columns)`` for the per-message lookups that
#: :meth:`Store.compute_sender_trust_tier` and its one-time backfill make once
#: PER RECEIPT, keyed on ``(owner_key, message_id)``.
#:
#: WHY THEY EXIST. Neither table had an index that reached ``message_id``: the
#: reservation primary key puts ``conversation_id`` in between, so each lookup
#: walked every reservation of the owner, and the attempts ledger had nothing
#: usable, so each lookup scanned the whole table. That made one tier
#: computation (receipts x table size), 24-35 s on a 71 MB store with 30,058
#: attempts, on the connector's single event-loop thread and once per screened
#: message. A backlog then never finished and no agent wake was delivered for
#: hours. ``at`` is the third attempts column because those lookups take the
#: newest row (``ORDER BY at DESC LIMIT 1``), which the index then answers
#: without a sort.
#:
#: The names are fixed: at least one live store already carries exactly these.
_TRUST_LOOKUP_INDEXES = (
    ("body_reservations_message", "body_reservations (owner_key, message_id)"),
    (
        "idx_screening_attempts_owner_message_at",
        "screening_attempts (owner_key, message_id, at)",
    ),
    (
        "idx_screening_receipts_owner_verdict_created",
        "screening_receipts (owner_key, verdict, created_at)",
    ),
    (
        "idx_work_scope_content",
        "work_scope_decisions "
        "(owner_key, creator_generation, body_sha256, envelope_digest, created_at)",
    ),
    (
        "idx_work_scope_model_hold",
        "work_scope_decisions (owner_key, sender_digest, hold_code, eligible, created_at)",
    ),
    (
        "idx_owner_releases_owner_outcome",
        "owner_releases (owner_key, outcome)",
    ),
)

_VERIFIED_INODES_LOCK = threading.Lock()
_VERIFIED_INODES_MAXSIZE = 32
_VERIFIED_WAL_INODES: OrderedDict[tuple[str, int, int], bool] = OrderedDict()
_VERIFIED_INIT_INODES: OrderedDict[
    tuple[str, int, int], tuple[int, tuple[tuple[str, str], ...]]
] = OrderedDict()


def _verified_wal_get(key: tuple[str, int, int]) -> bool:
    with _VERIFIED_INODES_LOCK:
        hit = _VERIFIED_WAL_INODES.get(key, False)
        if hit:
            _VERIFIED_WAL_INODES.move_to_end(key)
        return hit


def _verified_wal_set(key: tuple[str, int, int]) -> None:
    with _VERIFIED_INODES_LOCK:
        _VERIFIED_WAL_INODES[key] = True
        _VERIFIED_WAL_INODES.move_to_end(key)
        while len(_VERIFIED_WAL_INODES) > _VERIFIED_INODES_MAXSIZE:
            _VERIFIED_WAL_INODES.popitem(last=False)


def _verified_init_get(
    key: tuple[str, int, int],
) -> tuple[int, tuple[tuple[str, str], ...]] | None:
    with _VERIFIED_INODES_LOCK:
        value = _VERIFIED_INIT_INODES.get(key)
        if value is not None:
            _VERIFIED_INIT_INODES.move_to_end(key)
        return value


def _verified_init_set(
    key: tuple[str, int, int],
    schema_version: int,
    trust_indexes: tuple[tuple[str, str], ...],
) -> None:
    if schema_version <= 0:
        return
    with _VERIFIED_INODES_LOCK:
        _VERIFIED_INIT_INODES[key] = (schema_version, trust_indexes)
        _VERIFIED_INIT_INODES.move_to_end(key)
        while len(_VERIFIED_INIT_INODES) > _VERIFIED_INODES_MAXSIZE:
            _VERIFIED_INIT_INODES.popitem(last=False)


def _verified_inode_discard(key: tuple[str, int, int]) -> None:
    with _VERIFIED_INODES_LOCK:
        _VERIFIED_WAL_INODES.pop(key, None)
        _VERIFIED_INIT_INODES.pop(key, None)


SCHEMA_VERSION = 8
# V7 changes durable key contents, not the table layout. V8 adds the
# contentless BODY reservation table. Older structural upgrades still
# validate/build the v6 floor before the atomic key migration.
_LAYOUT_VERSION = 6

#: Every table a stamped-V3 database must carry. A stamped store missing any
#: of these is DAMAGED and refuses: re-running DDL is NOT repair — it
#: silently recreates an empty ``screening_attempts`` and resets known spend
#: (H3-Q4's fail-open quota reproduction). The refusal happens pre-DDL.
_V3_TABLES = frozenset(
    {
        "schema_meta",
        "enrollments",
        "ack_intents",
        "claims",
        "deliveries",
        "feed_refs",
        "sync",
        "screening_attempts",
        "screening_receipts",
        "screening_holds",
        "screening_policy",
        "screening_breaker",
    }
)
#: The closed screening-category set, from the ONE cycle-free definition in
#: :mod:`....types`. The pipeline and the persisted-proof validator share it, so
#: a new category cannot be accepted on write and rejected on replay. Unknown
#: strings are damaged proof, never re-emitted.
_CLOSED_CATEGORIES = frozenset(SCREENING_CATEGORIES)

#: The V4 addition: the schedule table is NEW in V4 — a stamped-V3 store
#: legitimately lacks it (R5: an own R4-era V3 backup was declared sound and
#: then raised OperationalError on the first cycle), so V3 upgrades
#: additively and only V4+ requires it.
_V4_ADDED = frozenset({"screening_schedule"})

#: A V2 (H2-era) store migrates ADDITIVELY: only the screening tables are
#: created and the stamp advances; every existing row survives.
_FLOORS_SCHEMA = """
CREATE TABLE IF NOT EXISTS text_floors (
    owner_key TEXT NOT NULL,
    hub TEXT NOT NULL,
    kind TEXT NOT NULL,
    version TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (owner_key, hub, kind)
);
"""

_V2_ADDED = frozenset(
    {
        "screening_attempts",
        "screening_receipts",
        "screening_holds",
        "screening_policy",
        "screening_breaker",
    }
)
#: Column floors for the screening tables: an earlier unreleased V3 (no
#: binding/policy columns) is indistinguishable from damage — both refuse.
_V3_COLUMNS = {
    "screening_attempts": frozenset(
        {
            "attempt_id",
            "kind",
            "account_scope",
            "owner_key",
            "message_id",
            "fingerprint",
            "at",
            "committed_message_id",
        }
    ),
    "screening_receipts": frozenset(
        {
            "owner_key",
            "message_id",
            "body_sha256",
            "template_sha256",
            "prompt_version",
            "model",
            "verdict",
            "categories",
            "envelope_digest",
            "admission_revision",
            "policy_epoch",
            "creator_generation",
            "created_at",
        }
    ),
    "screening_holds": frozenset(
        {"owner_key", "message_id", "hold_code", "retry_at", "created_at"}
    ),
    "screening_policy": frozenset(
        {
            "owner_key",
            "version",
            "template_sha256",
            "default_model",
            "revision",
            "epoch",
            "accepted_at",
        }
    ),
    "screening_breaker": frozenset({"account_scope", "failures", "open_until", "updated_at"}),
}

#: Every claim a connector spine mints starts with this (``connector:<uuid>``);
#: a session's ``ack working`` claim (team_bridge.tool) never does. The loop
#: reads the distinction through :meth:`Store.claim_status` to tell "a
#: connector died holding this mid-handoff" (re-drive after the lease) from
#: "a session already has this message" (never re-deliver).
CONNECTOR_CLAIM_TOKEN_PREFIX = "connector:"

#: Ack intent lifecycle: exactly one of these states, no others.
ACK_PENDING = "pending"
ACK_CONFIRMED = "confirmed"
ACK_CONFLICT = "conflict"

#: A contention bound, not a retry loop: SQLite waits up to this long for a
#: writer lock, then refuses. Callers are one-shot primitives (H4 owns any
#: scheduling), so waiting forever would stall a turn.
_BUSY_TIMEOUT_MS = 5_000


class StoreRefused(RuntimeError):
    """A store mutation refused. ``code`` is a stable machine-readable tag.

    ``cause`` is an optional CLOSED sub-tag for a ``policy_stale`` authority
    refusal (``scheduler.AUTHORITY_CAUSES``): the connector needs to tell "the hub
    says messaging is unavailable" (it ages into the owner's review) from "only
    the owner can fix this" (sign in, consent, eligibility — never a Deliver)
    without reading the prose ``message``. Empty means unclassified.
    """

    def __init__(self, code: str, message: str = "", *, cause: str = "") -> None:
        super().__init__(message or code)
        self.code = code
        self.cause = cause


#: ``StoreRefused.cause`` values for a ``policy_stale`` AUTHORITY refusal (PR #4212,
#: Q1). ``hub_unavailable``: the hub's status says messaging is not available —
#: nobody local can fix it, so the hold ages into the owner's review like a
#: provider outage. The other three are the OWNER's to fix and never become a
#: Deliver item: ``sign_in`` (no usable / not the enrolled sign-in), ``consent``
#: (no current consent receipt), ``ineligible`` (organization or endpoint not
#: eligible/active). Anything else stays an unclassified ``policy_stale``.
AUTHORITY_CAUSE_HUB_UNAVAILABLE = "hub_unavailable"
AUTHORITY_CAUSE_SIGN_IN = "sign_in"
AUTHORITY_CAUSE_CONSENT = "consent"
AUTHORITY_CAUSE_INELIGIBLE = "ineligible"
#: No screening chain resolved at all (round 2, S-8 / Q2): no evaluated screener
#: is configured or credentialed. Like the three above it is the OWNER's to fix
#: ("configure a screener"), so it never becomes a Deliver item — it used to be
#: tagged ``hub_unavailable``, which mislabelled it and handed out an
#: unscreened Deliver for what is the owner's own configuration.
AUTHORITY_CAUSE_NO_SCREENER = "no_screener"

#: The two independent ageing clocks a held message can run (round 2, R2-1).
#: ``review``: time held under a code that may age into the unscreened owner
#: review (screening outage). ``owner_action``: time held because the OWNER must
#: act (sign in, consent, eligibility, configure a screener). Kept apart so the
#: hours a message waited on the owner are never charged as screening delay.
HOLD_CLOCK_REVIEW = "review"
HOLD_CLOCK_OWNER_ACTION = "owner_action"

#: Bounded automatic re-screen of an unscreened ``screening_failed`` hold: at
#: most TWO automatic model dispatches per message EVER (slot 1 on first wake,
#: slot 2 at least ``SCREENING_AUTO_RESCREEN_GAP_S`` later), durable in
#: ``screening_hold_clocks`` across restarts so a backlog never hot-loops.
SCREENING_AUTO_RESCREEN_GAP_S = 600.0
HOLD_CLOCK_AUTO_RESCREEN_1 = "screening_auto_rescreen_1"
HOLD_CLOCK_AUTO_RESCREEN_2 = "screening_auto_rescreen_2"


def channel_name_key(name: str) -> str:
    """The comparison form of a room name: trimmed, ``str.lower()``-folded.

    The ONE definition shared by the channel-alias table and the tool's name
    lookup (``tool._room_name_key`` builds on it); see there for why simple
    lowering rather than ``casefold``.
    """

    return name.strip().lower()


def state_db_path(config_dir: Path) -> Path:
    """The one database path: ``<config_dir>/team_bridge/state.sqlite3``."""

    return Path(config_dir) / "team_bridge" / "state.sqlite3"


#: The ``owner_releases.outcome`` of a signed Discard settled on THIS machine
#: only (:meth:`Store.record_owner_release_local_terminal`): the hub could not
#: confirm the message, or the connector could never apply the Discard (a
#: write-once conflict; ``hold_release.LOCAL_DISCARD_HOLD_CODES``), so nothing
#: was posted, delivered or sent to anyone. The audit row's ``reason`` says
#: which. A sibling of the connector's ``admitted``/``rejected``, deliberately
#: named so it can never be read as a hub or sender outcome.
OWNER_RELEASE_LOCAL_TERMINAL = "discarded_local_unconfirmed"

#: The same-account credential heal's audit receipt (``team_bridge.heal``): one
#: row per re-point, old row -> new row, which enrollment, which trigger, when.
#: Ids, the account id and a trigger word only — no token, no name.
_CREDENTIAL_HEALS_DDL = (
    "CREATE TABLE IF NOT EXISTS credential_heals ("
    "owner_key TEXT NOT NULL, old_credential_id INTEGER NOT NULL, "
    "new_credential_id INTEGER NOT NULL, enrollment_generation INTEGER NOT NULL, "
    "account_id TEXT NOT NULL, trigger TEXT NOT NULL, at REAL NOT NULL, "
    "PRIMARY KEY (owner_key, at))"
)

_CORE_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS enrollments (
    owner_key TEXT PRIMARY KEY,
    credential_id INTEGER NOT NULL,
    account_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    endpoint_id TEXT NOT NULL,
    canonical_base_url TEXT NOT NULL,
    enrollment_generation INTEGER NOT NULL,
    consent_version TEXT,
    consent_ref TEXT,
    designated_session TEXT,
    state TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sync (
    owner_key TEXT PRIMARY KEY,
    feed_seq INTEGER NOT NULL DEFAULT 0,
    pending_resync INTEGER NOT NULL DEFAULT 0,
    inbox_checkpoint TEXT,
    walk_generation INTEGER NOT NULL DEFAULT 0,
    walk_terminal INTEGER NOT NULL DEFAULT 0,
    last_observed_at REAL
);
CREATE TABLE IF NOT EXISTS deliveries (
    owner_key TEXT NOT NULL,
    message_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    seq INTEGER,
    msg_type TEXT,
    origin TEXT,
    sender_account_id TEXT,
    sender_endpoint_id TEXT,
    recipient_account_id TEXT,
    recipient_endpoint_id TEXT,
    body_hash TEXT,
    delivery_state TEXT,
    state_at TEXT,
    request_state TEXT,
    request_expires_at TEXT,
    request_ref TEXT,
    pending_reconciliation INTEGER NOT NULL DEFAULT 0,
    local_hold_code TEXT,
    retry_at REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    blocked_reviewed INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (owner_key, message_id)
);
CREATE TABLE IF NOT EXISTS ack_intents (
    intent_id TEXT PRIMARY KEY,
    owner_key TEXT NOT NULL,
    message_id TEXT NOT NULL,
    target TEXT NOT NULL,
    client_ref TEXT NOT NULL,
    verdict TEXT,
    model TEXT,
    prompt_version TEXT,
    template_sha256 TEXT,
    body_sha256 TEXT,
    categories TEXT,
    state TEXT NOT NULL,
    error_code TEXT,
    retry_after REAL,
    created_at REAL NOT NULL,
    creator_generation INTEGER,
    envelope_digest TEXT,
    UNIQUE (owner_key, message_id, target)
);
CREATE TABLE IF NOT EXISTS feed_refs (
    owner_key TEXT NOT NULL,
    ref TEXT NOT NULL,
    seq INTEGER NOT NULL,
    PRIMARY KEY (owner_key, ref)
);
CREATE TABLE IF NOT EXISTS claims (
    owner_key TEXT NOT NULL,
    message_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    token TEXT NOT NULL,
    generation INTEGER NOT NULL,
    expires_at REAL NOT NULL,
    state TEXT NOT NULL,
    PRIMARY KEY (owner_key, message_id)
);
"""
_SCREENING_SCHEMA = """
-- -- H3 screening: budget ledger, receipts, holds, policy epoch, breaker ----
-- The attempts ledger counts TWO independent buckets per account ('logical'
-- screenings and actual 'http' inference dispatches, one ceiling each — the
-- live value is ``team_bridge.screening.*``, see
-- ``local_operator.team_bridge.settings.ScreeningBudget``): the
-- conservative physical counter exists because one logical screening can
-- reach up to three wire attempts (auth re-resolve + fast resend), and both
-- must be reserved durably BEFORE their I/O.
CREATE TABLE IF NOT EXISTS screening_attempts (
    attempt_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    account_scope TEXT NOT NULL,
    owner_key TEXT NOT NULL,
    message_id TEXT,
    fingerprint TEXT,
    at REAL NOT NULL,
    committed_message_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_screening_attempts_scope_kind_at
    ON screening_attempts (account_scope, kind, at);
CREATE TABLE IF NOT EXISTS screening_receipts (
    owner_key TEXT NOT NULL,
    message_id TEXT NOT NULL,
    body_sha256 TEXT NOT NULL,
    template_sha256 TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model TEXT NOT NULL,
    verdict TEXT NOT NULL,
    categories TEXT NOT NULL,
    envelope_digest TEXT NOT NULL,
    admission_revision TEXT NOT NULL,
    policy_epoch INTEGER NOT NULL,
    creator_generation INTEGER NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (owner_key, message_id)
);
CREATE TABLE IF NOT EXISTS screening_holds (
    owner_key TEXT NOT NULL,
    message_id TEXT NOT NULL,
    hold_code TEXT NOT NULL,
    retry_at REAL,
    created_at REAL NOT NULL,
    failure_class TEXT,
    PRIMARY KEY (owner_key, message_id)
);
CREATE TABLE IF NOT EXISTS screening_schedule (
    owner_key TEXT PRIMARY KEY,
    last_sender TEXT,
    lease_holder TEXT,
    lease_expires REAL
);
-- The model-ANSWER cache: a content-addressed HOLD, keyed exactly as the
-- verdict cache is (receipts are keyed per message, so a hold kept there would
-- occupy the write-once receipt slot for that message and block a later
-- admission under a republished template). A retry schedule re-screens the same
-- body, and a stochastic screener draws a DIFFERENT answer on a re-draw, so the
-- answer of a hold has to be readable without spending a second dispatch. Only
-- a MODEL answer is ever written here; a route failure never is (a provider
-- outage must recover through the retry schedule).
--
-- ONE row per key tuple, and the row is REPLACEABLE exactly when a read would
-- refuse to serve it (a different epoch, creator generation or engine
-- version). Keeping an unservable row was a silent way to disable the cache:
-- a policy rollback or an epoch bump left the old row in place, the insert
-- could not overwrite it, and every later pass re-drew the body forever.
CREATE TABLE IF NOT EXISTS screening_answer_holds (
    owner_key TEXT NOT NULL,
    body_sha256 TEXT NOT NULL,
    template_sha256 TEXT NOT NULL,
    model TEXT NOT NULL,
    admission_revision TEXT NOT NULL,
    envelope_digest TEXT NOT NULL,
    hold_code TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    -- The screening ENGINE version: a code stamp for the parser, the token
    -- ceiling and the prompt renderer (``client.SCREENING_ENGINE_VERSION``).
    -- It is part of what a cached answer is valid UNDER — a code fix that
    -- clears a miscoded artefact (a parser that mistook trailing spaces for a
    -- cut reply) must invalidate the artefact it produced, and no republish is
    -- involved in that kind of fix.
    engine_version TEXT NOT NULL DEFAULT '',
    rendered_template_sha256 TEXT NOT NULL DEFAULT '',
    prompt_sender_kind TEXT NOT NULL DEFAULT '',
    prompt_context_digest TEXT NOT NULL DEFAULT '',
    prompt_trust_tier TEXT NOT NULL DEFAULT '',
    -- The closed failure class the receiver status shows for this hold
    -- (``stream_refused`` for an answered refusal). Without it a replay would
    -- have to re-derive a class from a failure it no longer has.
    failure_class TEXT,
    policy_epoch INTEGER NOT NULL,
    creator_generation INTEGER NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (
        owner_key,
        body_sha256,
        template_sha256,
        model,
        admission_revision,
        envelope_digest,
        prompt_sender_kind,
        prompt_context_digest
    )
);
-- How many passes in a row EVERY screening hop answered unusably for one
-- message (``Store.note_unusable_screening_pass``). Keyed by message id and
-- separate from ``screening_holds`` because the conversation loop deletes the
-- screener's bare hold row every tick (QA round 2, Q4); terminal outcomes clear
-- it. Not in ``_V3_TABLES``: a store without it is simply one with no counts.
CREATE TABLE IF NOT EXISTS screening_unusable_passes (
    owner_key TEXT NOT NULL,
    message_id TEXT NOT NULL,
    passes INTEGER NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (owner_key, message_id)
);
CREATE TABLE IF NOT EXISTS screening_policy (
    owner_key TEXT PRIMARY KEY,
    version TEXT NOT NULL,
    template_sha256 TEXT NOT NULL,
    default_model TEXT,
    revision TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    accepted_at REAL NOT NULL,
    approved_serving TEXT
);
CREATE TABLE IF NOT EXISTS screening_breaker (
    account_scope TEXT PRIMARY KEY,
    failures INTEGER NOT NULL,
    open_until REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_failure_class TEXT
);
"""
_PRODUCER_SCHEMA = """
CREATE TABLE IF NOT EXISTS screened_request_deliveries (
    delivery_ref TEXT PRIMARY KEY,
    owner_key TEXT NOT NULL,
    message_id TEXT NOT NULL,
    native_generation INTEGER NOT NULL,
    scope_version TEXT NOT NULL,
    base_url TEXT NOT NULL,
    account_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    endpoint_id TEXT NOT NULL,
    credential_id INTEGER NOT NULL,
    designated_session_id TEXT NOT NULL,
    consent_version TEXT NOT NULL,
    consent_ref TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    message_kind TEXT NOT NULL,
    request_state TEXT NOT NULL,
    request_expires_at TEXT NOT NULL,
    request_ref TEXT NOT NULL,
    sender_account_id TEXT NOT NULL,
    sender_endpoint_id TEXT NOT NULL,
    recipient_account_id TEXT NOT NULL,
    recipient_endpoint_id TEXT NOT NULL,
    body_sha256 TEXT NOT NULL,
    template_sha256 TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model TEXT NOT NULL,
    verdict TEXT NOT NULL,
    categories_digest TEXT NOT NULL,
    envelope_digest TEXT NOT NULL,
    admission_revision TEXT NOT NULL,
    policy_epoch INTEGER NOT NULL,
    creator_generation INTEGER NOT NULL,
    claim_hash TEXT NOT NULL,
    claim_session_id TEXT NOT NULL,
    claim_generation INTEGER NOT NULL,
    claim_expires_at REAL NOT NULL,
    display_digest TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    phase TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE (owner_key, message_id)
);
"""

#: Column floors for the producer envelope: an unreleased-era store without
#: the table (or a row missing a binding column) is DAMAGE, never a quiet
#: backfill — the receiver would otherwise mint scope from current fields.
_PRODUCER_COLUMNS = frozenset(
    {
        "delivery_ref",
        "owner_key",
        "message_id",
        "native_generation",
        "scope_version",
        "base_url",
        "account_id",
        "tenant_id",
        "endpoint_id",
        "credential_id",
        "designated_session_id",
        "consent_version",
        "consent_ref",
        "thread_id",
        "message_kind",
        "request_state",
        "request_expires_at",
        "request_ref",
        "sender_account_id",
        "sender_endpoint_id",
        "recipient_account_id",
        "recipient_endpoint_id",
        "body_sha256",
        "template_sha256",
        "prompt_version",
        "model",
        "verdict",
        "categories_digest",
        "envelope_digest",
        "admission_revision",
        "policy_epoch",
        "creator_generation",
        "claim_hash",
        "claim_session_id",
        "claim_generation",
        "claim_expires_at",
        "display_digest",
        "fingerprint",
        "phase",
        "created_at",
    }
)

#: The handoff phase lattice: written ``prepared`` before the server ack,
#: advanced ONLY on confirmed facts (a confirmed read ack, then a completed
#: local handoff) — an uncertain ack PARKS in ``prepared``/``handoff_started``
#: rather than ever claiming a delivery that was not observed.
_DELIVERY_PHASE_ORDER = ("prepared", "handoff_started", "delivered")
_DELIVERY_PHASES = frozenset({*_DELIVERY_PHASE_ORDER, "fenced"})

#: Per-STATEMENT producer DDL for MIGRATION paths: ``executescript`` issues an
#: implicit COMMIT before running, which would split a migration transaction
#: (DDL committed separately from the version stamp). Migrations execute these
#: statements individually inside the SAME transaction as the stamp, so a kill
#: mid-migration rolls back to the old version and re-migrates on next open.
_PRODUCER_DDL_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS screened_request_deliveries ("
    "delivery_ref TEXT PRIMARY KEY, owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
    "native_generation INTEGER NOT NULL, scope_version TEXT NOT NULL, base_url TEXT NOT NULL, "
    "account_id TEXT NOT NULL, tenant_id TEXT NOT NULL, endpoint_id TEXT NOT NULL, "
    "credential_id INTEGER NOT NULL, designated_session_id TEXT NOT NULL, "
    "consent_version TEXT NOT NULL, consent_ref TEXT NOT NULL, thread_id TEXT NOT NULL, "
    "message_kind TEXT NOT NULL, request_state TEXT NOT NULL, request_expires_at TEXT NOT NULL, "
    "request_ref TEXT NOT NULL, sender_account_id TEXT NOT NULL, sender_endpoint_id TEXT NOT NULL, "
    "recipient_account_id TEXT NOT NULL, recipient_endpoint_id TEXT NOT NULL, "
    "body_sha256 TEXT NOT NULL, template_sha256 TEXT NOT NULL, prompt_version TEXT NOT NULL, "
    "model TEXT NOT NULL, verdict TEXT NOT NULL, categories_digest TEXT NOT NULL, "
    "envelope_digest TEXT NOT NULL, admission_revision TEXT NOT NULL, "
    "policy_epoch INTEGER NOT NULL, creator_generation INTEGER NOT NULL, "
    "claim_hash TEXT NOT NULL, claim_session_id TEXT NOT NULL, "
    "claim_generation INTEGER NOT NULL, claim_expires_at REAL NOT NULL, "
    "display_digest TEXT NOT NULL, "
    "fingerprint TEXT NOT NULL, phase TEXT NOT NULL, created_at REAL NOT NULL, "
    "UNIQUE (owner_key, message_id))",
)


_ANSWER_HOLD_PK_COLUMNS = frozenset(
    {
        "owner_key",
        "body_sha256",
        "template_sha256",
        "model",
        "admission_revision",
        "envelope_digest",
        "prompt_sender_kind",
        "prompt_context_digest",
    }
)

_SCREENING_HOLD_ADDED = (
    "CREATE TABLE IF NOT EXISTS screening_answer_holds ("
    "owner_key TEXT NOT NULL, body_sha256 TEXT NOT NULL, template_sha256 TEXT NOT NULL, "
    "model TEXT NOT NULL, admission_revision TEXT NOT NULL, envelope_digest TEXT NOT NULL, "
    "hold_code TEXT NOT NULL, prompt_version TEXT NOT NULL, failure_class TEXT, "
    "engine_version TEXT NOT NULL DEFAULT '', "
    "rendered_template_sha256 TEXT NOT NULL DEFAULT '', "
    "prompt_sender_kind TEXT NOT NULL DEFAULT '', "
    "prompt_context_digest TEXT NOT NULL DEFAULT '', "
    "prompt_trust_tier TEXT NOT NULL DEFAULT '', "
    "policy_epoch INTEGER NOT NULL, "
    "creator_generation INTEGER NOT NULL, created_at REAL NOT NULL, "
    "PRIMARY KEY (owner_key, body_sha256, template_sha256, model, "
    "admission_revision, envelope_digest, prompt_sender_kind, prompt_context_digest))",
)


def _rendered_template_matches(
    row_rendered: Any,
    *,
    expected_rendered_sha256: str | Collection[str] | None,
) -> bool:
    """Whether a stored receipt/hold's rendered prompt hash matches what this screen expects.

    S-20iv cache isolation: addressed-aware templates (v5/v6/v7), attachment templates
    (v3/v4), and the batch templates share the policy template hash (v2) on
    ``template_sha256``. Requiring exact non-empty membership in
    ``expected_rendered_sha256`` (never matching NULL/empty legacy rows, S-7) ensures
    switching prompts (v6 <-> v7 <-> v2) never replays another prompt's verdict or hold.

    * ``expected_rendered_sha256 is None``: caller did not ask to filter by rendered template.
    * ``str``: exact non-empty match (single-message screening).
    * ``Collection[str]``: exact non-empty match against any allowed hash (batch screening
      accepts BOTH the active batch template hash and the active single-message template hash
      so solo ``reject`` receipts and ``screening_answer_holds`` are honored inside batches
      without cross-hitting older prompt versions, S-1).
    """

    if expected_rendered_sha256 is None:
        return True
    actual = row_rendered if isinstance(row_rendered, str) else ""
    if not actual:
        return False
    if isinstance(expected_rendered_sha256, str):
        return actual == expected_rendered_sha256
    return actual in expected_rendered_sha256


def _prompt_sender_kind_matches(
    row_sender_kind: Any,
    *,
    expected_sender_kind: str | None,
) -> bool:
    """Whether a stored receipt/hold's v9 sender class matches what this screen expects.

    S-20iv cache isolation for ``bridge-screen-v9``: two byte-identical messages with
    the same ``envelope_digest`` (e.g., a member's human account and their agent sharing
    ``account_id`` and display name, or an integration vs unknown sender) can receive
    opposite verdicts under v9's ``Sender class`` rule while ``envelope_digest`` must
    stay byte-identical to v8/v7 for existing signed ``owner_releases``.

    * ``expected_sender_kind is None``: non-v9 screen (or caller did not filter).
    * ``str``: exact non-empty match; NULL/'' rows fail closed (cache miss).
    """

    if expected_sender_kind is None:
        return True
    actual = row_sender_kind if isinstance(row_sender_kind, str) else ""
    return bool(actual) and actual == expected_sender_kind


def _prompt_context_digest_matches(
    row_context_digest: Any,
    *,
    expected_context_digest: str | None,
) -> bool:
    """Whether a stored receipt/hold's v10 prompt context digest matches (Security S-7).

    Two byte-identical messages with the same ``envelope_digest`` and
    ``prompt_sender_kind`` can receive opposite verdicts when prior admitted
    context, continuity, or sender trust tier differs. Requiring an exact
    non-empty match whenever ``expected_context_digest`` is non-empty fails
    closed on legacy NULL/'' rows and prevents cross-context replay.

    * ``expected_context_digest is None`` or ``""``: pre-v10 caller (no filter).
    * non-empty ``str``: exact match required; NULL/'' rows fail closed (miss).
    """

    if not expected_context_digest:
        return True
    actual = row_context_digest if isinstance(row_context_digest, str) else ""
    return bool(actual) and actual == expected_context_digest


def _ensure_answer_hold_table(conn: sqlite3.Connection) -> None:
    """Create or migrate the answer cache on a store that predates the v10 PK.

    A stamped current-version store never re-runs schema DDL, so an existing
    operator database would otherwise reach the cache path with no table or
    with the pre-v10 6-column primary key. This is purely ADDITIVE and
    preserves every existing row inside the caller's ``BEGIN IMMEDIATE``
    transaction: extending the primary key to include
    ``(prompt_sender_kind, prompt_context_digest)`` guarantees distinct sender
    classes and prompt contexts for the same body never collide or overwrite
    each other (Security S-7). Because the new primary key is a strict superset
    of the old one, copying existing rows cannot raise a key conflict.
    """

    for statement in _SCREENING_HOLD_ADDED:
        conn.execute(statement)
    info = conn.execute("PRAGMA table_info(screening_answer_holds)").fetchall()
    columns = {str(row[1]) for row in info}
    pk_columns = {str(row[1]) for row in info if row[5]}
    required_cols = {
        "engine_version",
        "rendered_template_sha256",
        "prompt_sender_kind",
        "prompt_context_digest",
        "prompt_trust_tier",
    }
    if pk_columns == _ANSWER_HOLD_PK_COLUMNS and required_cols <= columns:
        return
    # Recreate cleanly inside the caller's write transaction so the primary key
    # includes (prompt_sender_kind, prompt_context_digest) while preserving
    # every existing row verbatim.
    conn.execute("DROP TABLE IF EXISTS screening_answer_holds_v10_new")
    conn.execute(
        "CREATE TABLE screening_answer_holds_v10_new ("
        "owner_key TEXT NOT NULL, body_sha256 TEXT NOT NULL, template_sha256 TEXT NOT NULL, "
        "model TEXT NOT NULL, admission_revision TEXT NOT NULL, envelope_digest TEXT NOT NULL, "
        "hold_code TEXT NOT NULL, prompt_version TEXT NOT NULL, failure_class TEXT, "
        "engine_version TEXT NOT NULL DEFAULT '', "
        "rendered_template_sha256 TEXT NOT NULL DEFAULT '', "
        "prompt_sender_kind TEXT NOT NULL DEFAULT '', "
        "prompt_context_digest TEXT NOT NULL DEFAULT '', "
        "prompt_trust_tier TEXT NOT NULL DEFAULT '', "
        "policy_epoch INTEGER NOT NULL, "
        "creator_generation INTEGER NOT NULL, created_at REAL NOT NULL, "
        "PRIMARY KEY (owner_key, body_sha256, template_sha256, model, "
        "admission_revision, envelope_digest, prompt_sender_kind, prompt_context_digest))"
    )
    select_exprs = (
        "owner_key",
        "body_sha256",
        "template_sha256",
        "model",
        "admission_revision",
        "envelope_digest",
        "hold_code",
        "prompt_version",
        "failure_class" if "failure_class" in columns else "NULL",
        "COALESCE(engine_version, '')" if "engine_version" in columns else "''",
        (
            "COALESCE(rendered_template_sha256, '')"
            if "rendered_template_sha256" in columns
            else "''"
        ),
        "COALESCE(prompt_sender_kind, '')" if "prompt_sender_kind" in columns else "''",
        "COALESCE(prompt_context_digest, '')" if "prompt_context_digest" in columns else "''",
        "COALESCE(prompt_trust_tier, '')" if "prompt_trust_tier" in columns else "''",
        "policy_epoch",
        "creator_generation",
        "created_at",
    )
    conn.execute(
        "INSERT INTO screening_answer_holds_v10_new ("
        "owner_key, body_sha256, template_sha256, model, admission_revision, "
        "envelope_digest, hold_code, prompt_version, failure_class, "
        "engine_version, rendered_template_sha256, prompt_sender_kind, "
        "prompt_context_digest, prompt_trust_tier, policy_epoch, "
        "creator_generation, created_at) "
        f"SELECT {', '.join(select_exprs)} FROM screening_answer_holds"
    )
    conn.execute("DROP TABLE screening_answer_holds")
    conn.execute("ALTER TABLE screening_answer_holds_v10_new RENAME TO screening_answer_holds")


#: The ``screening_receipts`` columns a history row copies VERBATIM, in one
#: fixed order shared by the DDL and the ``INSERT ... SELECT`` that fills it.
_RECEIPT_HISTORY_COPIED = (
    "body_sha256",
    "template_sha256",
    "prompt_version",
    "model",
    "verdict",
    "categories",
    "envelope_digest",
    "admission_revision",
    "policy_epoch",
    "creator_generation",
    "created_at",
    "rendered_template_sha256",
    "screener_preferred",
    "prompt_sender_kind",
    "sender_account_id",
    "conversation_id",
    "thread_root_id",
    "prompt_context_digest",
    "prompt_trust_tier",
    "prompt_addressed",
)

_RECEIPT_V10_ADDED_COLUMNS = (
    "sender_account_id",
    "conversation_id",
    "thread_root_id",
    "prompt_context_digest",
    "prompt_trust_tier",
    "prompt_addressed",
)

#: The closed set of reasons a receipt head may move (write-once fix, PR-2).
RECEIPT_SUPERSEDED_LIVE_ALLOW = "live_allow_supersedes_stale_allow"
RECEIPT_SUPERSEDED_OWNER_DELIVER = "owner_release_deliver"


def _ensure_receipt_history_table(conn: sqlite3.Connection) -> None:
    """Create the append-only ``screening_receipt_history`` on a store that predates it.

    WHY (write-once fix PR-2, diagnosis 2026-11-24). ``screening_receipts`` is
    write-once per message, but two transitions must be able to move its head:
    a STALE screener allow superseded by a fully-current preferred allow (the
    screening model failed over between two approved ids and the admission
    revision moved, so the old row can never satisfy the live fences again),
    and a screener allow agreed with by the owner's verified Deliver. Both are
    allow -> allow; a reject is never superseded. The audit promise "a
    receipt is never rewritten" is kept by copying the prior row here
    VERBATIM, inside the same write transaction, before the head moves.

    APPEND-ONLY BY CONSTRUCTION. Triggers abort any UPDATE or DELETE, and any
    INSERT naming a ``history_id`` that already exists. The INSERT one is
    needed because ``INSERT OR REPLACE`` / ``REPLACE INTO`` resolves the key
    conflict by an implicit delete that does NOT fire DELETE triggers
    (``recursive_triggers`` is off), so without it a REPLACE rewrote a row in
    place (PR #4533 round 1, S-1 / Q-1). The only shipped writer,
    :func:`_supersede_receipt`, never names a ``history_id``. Within SQL these
    are the statements that can change a row; removing a trigger takes a
    deliberate migration. They bind statements, not the file: anyone who can
    write the database file can still rewrite it.

    LIFETIME. No purge or re-enrolment sweep deletes ``screening_receipts``
    (re-enrolment invalidates receipts through ``creator_generation``). The one
    ``DELETE FROM screening_receipts`` is :meth:`Store.retire_unsent_fallback_allow`,
    a targeted retirement of a NON-preferred allow whose template is not the
    owner-release template, and only while no handoff exists. A head that has
    history was put there by a supersession, which writes only a
    ``screener_preferred = 1`` allow or the owner-release template, so that
    retirement can never delete a head with history and orphan its rows.

    ADDITIVE, NOT IN ``_V3_TABLES``. Registering it there would make every
    existing stamped store "damaged" (the V3 floor refuses before any DDL) and
    lock the operator out of their own state. Like the answer cache, it is
    created ``IF NOT EXISTS`` inside the caller's write transaction; a store
    without it simply has no supersession history yet. It holds no authority:
    nothing reads it to admit or refuse.
    """

    copied = ", ".join(
        f"{name} {kind}"
        for name, kind in zip(
            _RECEIPT_HISTORY_COPIED,
            (
                "TEXT NOT NULL",
                "TEXT NOT NULL",
                "TEXT NOT NULL",
                "TEXT NOT NULL",
                "TEXT NOT NULL",
                "TEXT NOT NULL",
                "TEXT NOT NULL",
                "TEXT NOT NULL",
                "INTEGER NOT NULL",
                "INTEGER NOT NULL",
                "REAL NOT NULL",
                "TEXT",
                "INTEGER",
                "TEXT",
                "TEXT",
                "TEXT",
                "TEXT",
                "TEXT",
                "TEXT",
                "TEXT",
            ),
        )
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS screening_receipt_history ("
        "history_id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
        f"{copied}, "
        "reason TEXT NOT NULL, attempt_id TEXT, "
        "new_model TEXT NOT NULL, new_template_sha256 TEXT NOT NULL, "
        "new_admission_revision TEXT NOT NULL, new_policy_epoch INTEGER NOT NULL, "
        "superseded_at REAL NOT NULL)"
    )
    # Pre-upgrade stores may already have ``screening_receipt_history`` without
    # ``prompt_sender_kind`` (v9) or the v10 trust/context columns; migrate
    # additively so ``INSERT ... SELECT`` keeps copying every receipt column
    # verbatim.
    history_cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(screening_receipt_history)").fetchall()
    }
    for col in ("prompt_sender_kind", *_RECEIPT_V10_ADDED_COLUMNS):
        if col not in history_cols:
            conn.execute(f"ALTER TABLE screening_receipt_history ADD COLUMN {col} TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_screening_receipt_history_message "
        "ON screening_receipt_history (owner_key, message_id)"
    )
    for verb in ("UPDATE", "DELETE"):
        conn.execute(
            f"CREATE TRIGGER IF NOT EXISTS screening_receipt_history_no_{verb.lower()} "
            f"BEFORE {verb} ON screening_receipt_history "
            "BEGIN SELECT RAISE(ABORT, 'screening_receipt_history is append-only'); END"
        )
    # ``IF NOT EXISTS`` on its own statement, so a table created by an earlier
    # head of this PR (UPDATE/DELETE triggers only) gains it on the next call.
    conn.execute(
        "CREATE TRIGGER IF NOT EXISTS screening_receipt_history_no_replace "
        "BEFORE INSERT ON screening_receipt_history "
        "WHEN NEW.history_id IS NOT NULL AND EXISTS ("
        "SELECT 1 FROM screening_receipt_history WHERE history_id = NEW.history_id) "
        "BEGIN SELECT RAISE(ABORT, 'screening_receipt_history is append-only'); END"
    )


def _supersede_receipt(
    conn: sqlite3.Connection,
    *,
    key: str,
    message_id: str,
    reason: str,
    attempt_id: str | None,
    head: Mapping[str, Any],
) -> None:
    """Copy the current head to history VERBATIM, then move the head to ``head``.

    The copy is an ``INSERT ... SELECT`` from the live row, so its bytes are
    the row's own (no Python round-trip can coerce a value). Caller holds the
    write transaction and has already decided the transition is allowed.
    """

    Store._ensure_receipt_rendered_template_column(conn)
    _ensure_receipt_history_table(conn)
    columns = ", ".join(_RECEIPT_HISTORY_COPIED)
    copied = conn.execute(
        f"INSERT INTO screening_receipt_history (owner_key, message_id, {columns}, "
        "reason, attempt_id, new_model, new_template_sha256, new_admission_revision, "
        "new_policy_epoch, superseded_at) "
        f"SELECT owner_key, message_id, {columns}, ?, ?, ?, ?, ?, ?, ? "
        "FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
        (
            reason,
            attempt_id,
            head["model"],
            head["template_sha256"],
            head["admission_revision"],
            int(head["policy_epoch"]),
            time.time(),
            key,
            message_id,
        ),
    ).rowcount
    if copied != 1:
        raise StoreRefused("state_unavailable", "receipt head vanished before supersession")
    assignments = ", ".join(f"{name} = ?" for name in _RECEIPT_HISTORY_COPIED)
    conn.execute(
        f"UPDATE screening_receipts SET {assignments} " "WHERE owner_key = ? AND message_id = ?",
        (
            *(head.get(name) for name in _RECEIPT_HISTORY_COPIED),
            key,
            message_id,
        ),
    )
    logger.info(
        "team bridge receipt superseded: row_ref=%s reason=%s",
        hashlib.sha256(str(message_id).encode("utf-8")).hexdigest()[:12],
        reason,
    )


def _ensure_aged_hold_table(conn: sqlite3.Connection) -> None:
    """Create the hold-clock stamps on a store that predates them (PR #4212, S-5).

    One row per (message, clock): WHEN it was first held under a code that may
    age on that clock (:data:`HOLD_CLOCK_REVIEW` — ``screening.AGED_REVIEW_CODES``;
    :data:`HOLD_CLOCK_OWNER_ACTION` — the owner-action causes). The hold row's own
    ``created_at`` is not that fact — it survives code changes, so a message
    parked for hours under ``bridge_off`` would convert on its first transient
    pass. Same additive, authority-free rule as :func:`_ensure_unusable_pass_table`:
    a lost row only restarts the clock, never admits anything.
    """

    conn.execute(
        "CREATE TABLE IF NOT EXISTS screening_hold_clocks ("
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, clock TEXT NOT NULL, "
        "first_at REAL NOT NULL, PRIMARY KEY (owner_key, message_id, clock))"
    )


def _ensure_last_success_table(conn: sqlite3.Connection) -> None:
    """Create the account's route-evidence stamps (PR #4212, S-6 / S-9).

    The breaker row is DELETED on success, so it cannot answer "did anything
    screen since this message's hold began?". One row per account scope:
    ``success_at`` — the last provider response to ANY screen or to the
    content-free route canary (drives ``_route_canary``'s freshness window and
    breaker reset, PR #5947); ``message_success_at`` — the last provider response
    to a REAL message dispatch (never a canary ping: a canary proves the canary
    prompt got an answer, not that a message screen succeeded); and
    ``canary_failed_at`` — the last time that canary ALSO failed after a
    message's whole chain did. An outage is corroborated only by a canary
    failure with no real message success since (``screening`` reads both):
    the canary carries no sender bytes, so a crafted message cannot fake it.
    Additive and authority-free: a lost row means "no evidence", which never
    corroborates an outage — the hold stays held (offered for owner Deliver via
    re-screen or Discard); nothing is delivered without a verdict or a signed
    release.
    """

    conn.execute(
        "CREATE TABLE IF NOT EXISTS screening_route_evidence ("
        "account_scope TEXT PRIMARY KEY, success_at REAL, canary_failed_at REAL, "
        "message_success_at REAL)"
    )
    columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_route_evidence)")}
    if "message_success_at" not in columns:
        # Additive and nullable: a pre-upgrade row reads NULL ("no real message
        # screen evidenced yet"), never treated as a success. Runs only on the
        # write path (``record_screening_success`` / ``record_canary_failure``),
        # never on a read-only connection.
        conn.execute("ALTER TABLE screening_route_evidence ADD COLUMN message_success_at REAL")


def _ensure_unusable_pass_table(conn: sqlite3.Connection) -> None:
    """Create the unusable-pass counter on a store that predates it (QA round 2, Q4).

    The same rule as :func:`_ensure_answer_hold_table`: a stamped current-version
    store never re-runs schema DDL, so the paths that touch the table create it
    (``IF NOT EXISTS``, inside the caller's write transaction). Purely additive and
    authority-free: a lost row costs at most a few more retry passes before a
    person is asked, never a verdict, budget or receipt.
    """

    conn.execute(
        "CREATE TABLE IF NOT EXISTS screening_unusable_passes ("
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, passes INTEGER NOT NULL, "
        "updated_at REAL NOT NULL, PRIMARY KEY (owner_key, message_id))"
    )


def _ensure_budget_episode_table(conn: sqlite3.Connection) -> None:
    """Create the budget-exhaustion episode table on a store that predates it.

    WHY. When the account's screening budget runs out the owner is told ONCE
    per episode (agent-server #294 security review, S-1) -- not once per held
    message, which in a flooded room would be dozens of identical items. An
    episode opens on the first account-wide refusal and closes on the next
    successful reservation; ``notified_at`` is claimed atomically so two
    connectors never both notify. Contentless: an account scope and two
    timestamps. Purely ADDITIVE (``IF NOT EXISTS``) like
    :func:`_ensure_answer_hold_table`: a lost row costs at most one repeated
    notification, never budget or authority.
    """

    conn.execute(
        "CREATE TABLE IF NOT EXISTS screening_budget_episodes ("
        "account_scope TEXT PRIMARY KEY, started_at REAL, notified_at REAL)"
    )


#: How long a teammate-reject row is kept (the rejections list's horizon).
TEAMMATE_REJECT_RETENTION_S = 7 * 24 * 3600.0


def _ensure_teammate_reject_table(conn: sqlite3.Connection) -> None:
    """Create ``screening_teammate_rejects`` on a store that predates it.

    WHY (operator report 2026-12-18). Screening rejected a teammate's chief of
    staff relaying an approval, and nobody found out: no inbox item, nothing in
    the holds list. Receipts cannot feed a list on their own: they do not say
    whether a sender was a teammate or an outsider, and they carry no display
    names. This table records exactly the rejects the owner is told about.

    CONTENT LAW. IDs, display names and closed values only (the coarse
    :func:`refusal_class`, never a category, reason or body). Rows older than
    :data:`TEAMMATE_REJECT_RETENTION_S` are pruned on every write. Purely
    ADDITIVE like :func:`_ensure_budget_episode_table`: a lost row costs one
    list entry, never authority (nothing here admits or releases anything).
    """

    conn.execute(
        "CREATE TABLE IF NOT EXISTS screening_teammate_rejects ("
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
        "conversation_id TEXT NOT NULL, conversation_name TEXT NOT NULL DEFAULT '', "
        "sender_account_id TEXT NOT NULL, sender_kind TEXT NOT NULL, "
        "sender_name TEXT NOT NULL DEFAULT '', refusal_class TEXT, "
        "rejected_at REAL NOT NULL, burst INTEGER NOT NULL, notified_at REAL, "
        "resend_to_name TEXT NOT NULL DEFAULT '', "
        "PRIMARY KEY (owner_key, message_id))"
    )
    # ``resend_to_name`` (review round 1, MAJOR-1) postdates the first build of
    # this table; add it additively to a table that build created.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_teammate_rejects)")}
    if "resend_to_name" not in columns:
        conn.execute(
            "ALTER TABLE screening_teammate_rejects "
            "ADD COLUMN resend_to_name TEXT NOT NULL DEFAULT ''"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_screening_teammate_rejects_burst "
        "ON screening_teammate_rejects (owner_key, sender_account_id, conversation_id, burst)"
    )


def _ensure_producer_table(conn: sqlite3.Connection) -> None:
    """Add the producer table on a MIGRATION without repairing partial ones.

    Absent ⇒ created empty (no legacy backfill — old stores stay
    non-authorizing); PRESENT ⇒ its full column floor is validated first:
    a partial/half-table is damage and refuses rather than being "fixed".
    """

    existing = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    if "screened_request_deliveries" in existing:
        columns = {r[1] for r in conn.execute("PRAGMA table_info(screened_request_deliveries)")}
        if not _PRODUCER_COLUMNS <= columns:
            raise StoreRefused(
                "schema_damaged",
                f"screened_request_deliveries lacks {sorted(_PRODUCER_COLUMNS - columns)}",
            )
        return
    for statement in _PRODUCER_DDL_STATEMENTS:
        conn.execute(statement)


_SCHEMA = _CORE_SCHEMA + _SCREENING_SCHEMA + _PRODUCER_SCHEMA


def _fingerprint_revision(fingerprint: str) -> str:
    """The admission revision embedded in a policy fingerprint string."""

    return fingerprint.split("|", 1)[0]


def _version_rank(version: str) -> tuple[int, str]:
    """Rank a template version for the monotonic floor: trailing digits first."""

    digits = "".join(ch for ch in version if ch.isdigit())
    return (int(digits) if digits else -1, version)


def _owner_frame_digest(owner: OwnerSnapshot) -> str:
    """Digest of the INITIATING owner frame (identity + gen), embedded in
    lease tokens so another live owner on the same account cannot borrow
    them (R7/Q15-6)."""

    material = (
        f"{owner.credential_id}|{owner.tenant_id}|{owner.endpoint_id}"
        f"|{owner.enrollment_generation}"
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _owner_frame_ok(turn: str, owner: OwnerSnapshot) -> bool:
    """The presented token must carry THIS caller's own frame digest."""

    return _turn_frame(turn) == _owner_frame_digest(owner)


def _turn_frame(turn: str) -> str:
    return turn.rsplit(":", 1)[-1] if ":" in turn else ""


#: Markers in the one available attempts column (R7/R8/Q3): at reservation
#: the row holds "proof:<canonical json>" (or the legacy packed fingerprint);
#: after the ONE legal bind it holds "job:<canonical digest>"; a second bind
#: must replay exactly.
_PROOF_FIELDS = (
    "owner",
    "body",
    "template",
    "version",
    "provider",
    "model",
    "approved",
    "envelope",
    "request",
    "display",
    "revision",
    "epoch",
    "message",
    "tenant",
    "logical",
)
_JOB_BOUND_PREFIX = "job:"
_PROOF_PREFIX = "proof:"


def _canonical_digest_from_fields(fields: list[Any]) -> str:
    """The ONE canonical digest encoder (stable order, compact separators).

    Both the job mint and the retained-registration re-derivation hash this
    exact list shape — one encoder, so the two sides can never drift into
    duplicate serializers (R12/F1).
    """

    payload = json.dumps(fields, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_proof_digest(registered: Any, attempt_id: Any, turn: Any) -> str | None:
    """Re-derive the canonical digest from a RETAINED registration record.

    The retained record carries the semantic fields but not the attempt id or
    the turn token (both are native/transaction context), so they are
    supplied from the actual row and the finishing transaction. Any altered
    field — model, provider, request, display, logical reference, approved
    edit that keeps membership — changes this derivation and so cannot equal
    the bound digest. Returns ``None`` when the record's owner namespace is
    unparseable (the caller refuses).
    """

    owner = registered.get("owner")
    if not isinstance(owner, str):
        return None
    parts = owner.split("|")
    if len(parts) != 6:
        return None
    credential_id_s, account_id, tenant_id, endpoint_id, hub_url, owner_generation_s = parts

    # The canonical digest is taken over NATIVE scalar types (the job mint
    # hashes ints for credential id and generation), while the retained
    # record stores the owner namespace joined as text — so re-coerce the
    # numeric parts back to their minted types here. A non-numeric part keeps
    # its string form, which then simply fails to equal the bound digest and
    # refuses, never silently matching a different shape.
    def _as_int(value: str) -> Any:
        try:
            return int(value)
        except ValueError:
            return value

    credential_id = _as_int(credential_id_s)
    generation = _as_int(owner_generation_s)
    return _canonical_digest_from_fields(
        [
            generation,
            credential_id,
            account_id,
            tenant_id,
            endpoint_id,
            hub_url,
            registered.get("message"),
            attempt_id,
            registered.get("body"),
            registered.get("template"),
            registered.get("version"),
            registered.get("provider"),
            registered.get("model"),
            list(registered.get("approved") or ()),
            registered.get("envelope"),
            registered.get("request"),
            registered.get("display"),
            registered.get("revision"),
            registered.get("epoch"),
            turn,
            # Provenance rides the derivation ONLY when an account was recorded:
            # an empty pair is byte-identical to the pre-provenance encoding, so
            # a proof registered by an older build keeps verifying instead of
            # reading as damage (the same rule AdmissionJob.digest states).
            *(
                [registered["sender_account_id"], registered.get("sender_kind", "")]
                if registered.get("sender_account_id")
                else []
            ),
            # Optional v10 prompt context + trust tier binding (Security S-7):
            # mirrors AdmissionJob.digest identically; omitted when both are empty.
            *(
                [
                    {
                        "prompt_context_digest": registered.get("prompt_context_digest") or "",
                        "prompt_trust_tier": registered.get("prompt_trust_tier") or "",
                    }
                ]
                if (registered.get("prompt_context_digest") or registered.get("prompt_trust_tier"))
                else []
            ),
        ]
    )


def _canonical_job_digest(job: Any) -> str:
    """Independently derive the canonical full-job digest from its FIELDS.

    R10/B: the caller's ``.digest`` attribute, the supplied fingerprint and
    any wrapper are NOT the derivation — QA bound a job that delegated every
    field but returned 64 zeros, and a digest-only check accepted it. The
    encoding is the same stable order AdmissionJob documents; deriving it
    here (metadata-only, no model imports) is what makes a forged digest
    impossible to bind, dispatch or receipt.
    """

    ctx_digest = getattr(job, "prompt_context_digest", "") or ""
    trust_tier = getattr(job, "prompt_trust_tier", "") or ""
    return _canonical_digest_from_fields(
        [
            getattr(job, "owner_generation", None),
            getattr(job, "credential_id", None),
            getattr(job, "account_id", None),
            getattr(job, "tenant_id", None),
            getattr(job, "endpoint_id", None),
            getattr(job, "hub_url", None),
            getattr(job, "message_id", None),
            getattr(job, "attempt_id", None),
            getattr(job, "body_sha256", None),
            getattr(job, "template_sha256", None),
            getattr(job, "template_version", None),
            getattr(job, "provider", None),
            getattr(job, "model", None),
            list(getattr(job, "approved", ()) or ()),
            getattr(job, "envelope_digest", None),
            getattr(job, "request_digest", None),
            getattr(job, "display_digest", None),
            getattr(job, "revision", None),
            getattr(job, "epoch", None),
            getattr(job, "turn", None),
            # Mirrors AdmissionJob.digest and the retained-proof derivation
            # above, on the same both-or-neither rule, so the three encoders
            # cannot drift apart.
            *(
                [job.sender_account_id, job.sender_kind]
                if getattr(job, "sender_account_id", "")
                else []
            ),
            *(
                [{"prompt_context_digest": ctx_digest, "prompt_trust_tier": trust_tier}]
                if (ctx_digest or trust_tier)
                else []
            ),
        ]
    )


def _decode_bound_proof(raw: Any) -> tuple[str, dict[str, Any]]:
    """Strictly decode ``job:<64hex>|proof:<json>``; anything else refuses.

    R10/B: ONE closed decoder for the retained registration, reused at every
    native boundary. Null/truncated/extra/typed-wrong proofs and the legacy
    ``job:<digest>`` form (no retained registration) are typed refusals, not
    keywords to be substring-matched.
    """

    if not isinstance(raw, str) or not raw.startswith(_JOB_BOUND_PREFIX):
        raise StoreRefused("proof_corrupt", "attempt row is not in bound form")
    body = raw[len(_JOB_BOUND_PREFIX) :]
    if "|" not in body:
        raise StoreRefused("unproved_attempt", "registration missing; reconcile only")
    digest, _, proof_raw = body.partition("|")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise StoreRefused("proof_corrupt", "bound digest is not a sha256 hex digest")
    if not proof_raw.startswith(_PROOF_PREFIX):
        raise StoreRefused("proof_corrupt", "registration marker missing")
    try:
        registered = json.loads(proof_raw[len(_PROOF_PREFIX) :])
    except (TypeError, ValueError) as error:
        raise StoreRefused("proof_corrupt", "registered input proof is unreadable") from error
    if not isinstance(registered, dict):
        raise StoreRefused("proof_corrupt", "registered input proof is not a mapping")
    fields = set(registered)
    # Operators upgrade mid-flight: a proof registered before provenance or v10
    # prompt context was carried has only ``_PROOF_FIELDS`` (or + provenance),
    # and must stay decodable. Anything else — an extra, a missing, or half a
    # pair — is damage.
    base_fields = set(_PROOF_FIELDS)
    prov_fields = {"sender_account_id", "sender_kind"}
    ctx_fields = {"prompt_context_digest", "prompt_trust_tier"}
    if fields not in (
        base_fields,
        base_fields | prov_fields,
        base_fields | ctx_fields,
        base_fields | prov_fields | ctx_fields,
    ):
        raise StoreRefused("proof_corrupt", "registered input proof has an unexpected field set")
    account = registered.get("sender_account_id", "")
    kind = registered.get("sender_kind", "")
    if (
        not isinstance(account, str)
        or not isinstance(kind, str)
        or kind not in ("", "human", "agent")
        or (kind and not account)
    ):
        # The registered identity is what the charge is re-derived from, so a
        # mistyped class, or a class naming no account, refuses here rather
        # than becoming an allowance. An ACCOUNT with no class is valid: it is
        # the sender, and its class is simply not stated (round 1 S-1/S-2 —
        # requiring the class here dropped the inbox lane's verified account).
        raise StoreRefused("proof_corrupt", "registered sender provenance is invalid")
    ctx_digest = registered.get("prompt_context_digest", "")
    trust_tier = registered.get("prompt_trust_tier", "")
    if (
        not isinstance(ctx_digest, str)
        or not isinstance(trust_tier, str)
        or (trust_tier and trust_tier not in _TRUST_TIERS)
    ):
        raise StoreRefused("proof_corrupt", "registered prompt context proof is invalid")
    for field in _PROOF_FIELDS:
        value = registered[field]
        if field == "approved":
            if (
                not isinstance(value, list)
                or not value
                or any(not isinstance(entry, str) or not entry for entry in value)
            ):
                raise StoreRefused("proof_corrupt", "approved map has an unsupported shape")
            continue
        if field == "epoch":
            if not isinstance(value, int) or isinstance(value, bool):
                raise StoreRefused("proof_corrupt", "epoch has an unsupported shape")
            continue
        if not isinstance(value, str) or not value:
            raise StoreRefused("proof_corrupt", f"{field} has an unsupported shape")
    return digest, registered


def _input_proof_mismatch(registered: Any, fingerprint: str, job: Any) -> str | None:
    """Compare a DispatchJob against the input proof registered at
    reservation (R8/Q3). The FIRST bind must match EVERY field the record
    pinned — a field mutated between reservation and bind refuses before any
    I/O instead of dispatching on the strength of a digest the caller could
    recompute. Returns None when the record matches (or when no job is
    supplied for the check, which the legacy packed form uses)."""

    if not isinstance(registered, dict):
        return "registered proof is not a mapping"
    if job is None:
        # A bind WITHOUT the job cannot certify anything (R9/Q3-5): the
        # registered record exists to be compared against a real job, and a
        # legacy no-job bind is exactly the bypass that dispatched before.
        return "a dispatch job is required to certify registered input"
    owner_expected = registered.get("owner")
    owner_actual = (
        f"{getattr(job, 'credential_id', None)}|{getattr(job, 'account_id', None)}|"
        f"{getattr(job, 'tenant_id', None)}|{getattr(job, 'endpoint_id', None)}|"
        f"{getattr(job, 'hub_url', None)}|{getattr(job, 'owner_generation', None)}"
    )
    if owner_expected != owner_actual:
        return "dispatch job owner namespace does not match the registered input proof"
    for key, attr in (
        ("body", "body_sha256"),
        ("envelope", "envelope_digest"),
        ("request", "request_digest"),
        ("display", "display_digest"),
    ):
        if registered.get(key) != getattr(job, attr, None):
            return f"dispatch job {key} does not match the registered input proof"
    field_checks = {
        "provider": getattr(job, "provider", None),
        "model": getattr(job, "model", None),
        "template": getattr(job, "template_sha256", None),
        "version": getattr(job, "template_version", None),
        "tenant": getattr(job, "tenant_id", None),
        "revision": getattr(job, "revision", None),
        "message": getattr(job, "message_id", None),
    }
    for key, value in field_checks.items():
        if registered.get(key) != value:
            return f"dispatch job {key} does not match the registered input proof"
    if list(registered.get("approved") or []) != sorted(getattr(job, "approved", ()) or ()):
        return "dispatch job approved map does not match the registered input proof"
    if registered.get("epoch") != int(getattr(job, "epoch", -1)):
        return "dispatch job epoch does not match the registered input proof"
    # THE provenance check: the sender the registration pinned is the sender the
    # dispatch states. A body that claims one sender and a job that would be
    # charged to another is exactly the allowance-laundering this refuses.
    for field in ("sender_account_id", "sender_kind"):
        if registered.get(field, "") != getattr(job, field, ""):
            return "dispatch sender attribution changed after registration"
    for field in ("prompt_context_digest", "prompt_trust_tier"):
        if (registered.get(field, "") or "") != (getattr(job, field, "") or ""):
            return f"dispatch {field} changed after registration"
    # NOTE: the registered "logical" value is the PACKED pre-job fingerprint;
    # the ``fingerprint`` argument is the job digest this bind CREATES. The
    # digest is the product of the bind, not an input to compare — comparing
    # them would refuse every legitimate first bind.
    return None


def _bound_digest(raw: Any) -> Any:
    """The canonical digest of a bound row.

    A bound value is ``job:<digest>|proof:<json>`` (R9/Q3-5): the ORIGINAL
    registration is retained beside the digest so later native checks can
    compare against it. Only the digest part participates in digest
    comparisons.
    """

    if isinstance(raw, str) and raw.startswith(_JOB_BOUND_PREFIX):
        body = raw[len(_JOB_BOUND_PREFIX) :]
        return body.split("|", 1)[0]
    return raw


def _decode_categories_text(raw: Any) -> list[str]:
    """Decode persisted categories JSON for COMPARISON or consumption.

    EMPTY SQL TEXT (or invalid JSON, or a non-list) is DAMAGED proof, not an
    empty tuple (R7/Q2): it was never written by this codebase, so nothing
    may silently coalesce it to [] and admit the row. Callers surface the
    typed refusal; only a valid JSON array — "[]" included — passes.
    """

    if not isinstance(raw, str) or raw.strip() == "":
        raise StoreRefused("proof_corrupt", "empty categories text")
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise StoreRefused("proof_corrupt", "categories decode failed") from error
    if not isinstance(decoded, list):
        raise StoreRefused("proof_corrupt", "categories not a list")
    return decoded


def _decode_intent_categories(raw: Any) -> list[str] | None:
    """A read intent's persisted categories, or ``None`` when unreadable.

    The READ slice compares an intent's tuple against a receipt's, and it must
    never turn "this text is not the array it claims to be" into "the tuples
    differ": an unreadable value is proof that cannot admit, which the caller
    spells with the same closed refusal a mismatch gets.
    """

    try:
        decoded = _decode_categories_text(raw)
    except StoreRefused:
        return None
    if not all(isinstance(item, str) for item in decoded):
        return None
    return decoded


def _owner_from_row(row: sqlite3.Row) -> OwnerSnapshot:
    """One committed enrollment row -> the owner snapshot the readers hand out.

    Extracted so every reader of ``enrollments`` — the writable ones and the
    read-only pair added for review R-1 — decodes the row the same way: two
    decoders is how the namespace a read side reports stops matching the
    namespace the write side committed.
    """

    return OwnerSnapshot(
        credential_id=int(row["credential_id"]),
        account_id=row["account_id"],
        tenant_id=row["tenant_id"],
        endpoint_id=row["endpoint_id"],
        canonical_base_url=row["canonical_base_url"],
        enrollment_generation=int(row["enrollment_generation"]),
    ).validated()


def _verified_sender(sender_account_id: Any, sender_kind: Any) -> str:
    """The verified sender id for physical attribution, or ``""`` (unattributed).

    The SAME classification the logical rows use (``_reserve_bucket``): the
    hub-stated sender ACCOUNT is the bucket key, with or without a stated
    class (an account whose class the lane does not state is still that
    sender — round 1 S-1/S-2 of the budget work). A class outside the closed
    ``human``/``agent`` set, or no account, is unattributed.
    """

    if (
        isinstance(sender_account_id, str)
        and sender_account_id
        and sender_kind
        in (
            "",
            "human",
            "agent",
        )
    ):
        return sender_account_id
    return ""


def _owner_key(owner: OwnerSnapshot) -> str:
    """The namespace key: hub origin + account + tenant + endpoint.

    JSON rather than a delimiter join: ids can contain any printable
    character, and a joined key would make two different owners collide on
    one crafted id (the handoff's composite-namespace requirement).
    """

    return json.dumps(
        [
            owner.canonical_base_url,
            owner.account_id,
            owner.tenant_id,
            owner.endpoint_id,
        ],
        separators=(",", ":"),
    )


#: Why a stored receipt is NOT authority (S-RSA-3). Two different facts, kept
#: apart because the callers act differently: a receipt minted under a policy or
#: generation that has since moved is a MISS (nothing may be concluded from it,
#: and the connector may screen again), while a row whose own metadata cannot be
#: read as the tuple it claims is DAMAGE (it must never be re-screened behind,
#: or shown to a reader, as if it were proof).
RECEIPT_STALE = "receipt_stale"
RECEIPT_CORRUPT = "proof_corrupt"


def _receipt_int(value: Any, default: int) -> int | None:
    """An INTEGER column's value as an int, or ``None`` when it is not one (R-3).

    SQLite types by AFFINITY rather than enforcement, so TEXT in an INTEGER
    column is legal STORAGE — and ``int()`` over stored proof then raises. This
    slice's refusal vocabulary is closed and the read route maps only typed
    refusals, so a raw ``ValueError`` would leave a read as an untyped 500;
    text that is not a number is DAMAGE and the caller spells it with
    :data:`RECEIPT_CORRUPT`.

    The ``or default`` is the history this function replaces (``int(x or -1)``):
    an absent or empty value means the column's own default, while a present
    non-numeric one is corruption rather than a number nobody wrote.
    """

    try:
        return int(value or default)
    except (TypeError, ValueError):
        return None


def policy_serving_models(policy: Mapping[str, Any]) -> frozenset[str]:
    """The model ids whose verdict the published policy accepts as its own.

    WHY: screening walks the operator's fallback chain (one isolated attempt
    per hop), so an allow can legitimately be served by a hop other than the
    published ``default_model``. Every receipt fence used to require
    ``receipt.model == default_model``, which turned a fallback hop's allow
    into ``receipt_stale`` / ``stale_proof`` / ``policy_drift`` downstream
    (PR #3194 review B1/S-3) after the hop had already been billed.

    ``approved_serving`` is the JSON list of ``[provider, model]`` pairs the
    trusted publisher wrote for the WHOLE chain; it is bound into the
    admission revision, so a chain edit advances revision and epoch. The
    fence compares MODEL ids because a receipt records only its model; the
    provider half was already enforced per hop by that hop's runner (the
    tuple check), before any receipt could exist.

    FAIL CLOSED, never wider: a legacy row (column absent or NULL) and a
    damaged value both mean ``{default_model}`` only — exactly the authority
    every row had before this column existed.
    """

    default = policy.get("default_model")
    models = {default} if isinstance(default, str) and default else set()
    raw = policy.get("approved_serving")
    if isinstance(raw, str) and raw:
        try:
            pairs = json.loads(raw)
        except ValueError:
            pairs = None
        if isinstance(pairs, list) and all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(part, str) and part for part in pair)
            for pair in pairs
        ):
            models.update(pair[1] for pair in pairs)
    return frozenset(models)


_POLICY_FIELDS = ("version", "template_sha256", "default_model", "revision", "epoch")


def serialize_serving(pairs: "Sequence[tuple[str, str]] | None") -> str | None:
    """The ONE stored form of ``approved_serving`` (publisher and republish check)."""

    return json.dumps(sorted([str(p), str(m)] for p, m in set(pairs))) if pairs else None


def _owner_release_sha256() -> str:
    from local_operator.team_bridge.hold_release import OWNER_RELEASE_SHA256

    return OWNER_RELEASE_SHA256


class SignedAdmissionIntent(NamedTuple):
    phase: str
    files_hash: str | None = None
    template_sha256: str | None = None
    file_count: int | None = None
    file_reason: str | None = None
    transfer_digest: str | None = None


def valid_signed_admission_intent(intent: SignedAdmissionIntent) -> bool:
    """One closed phase/payload check for stored and dispatched signed intents."""
    from .agent_file_reads import FILE_WITHHELD_CODES, FILES_MAX
    from .client import screening_file_grant_template_hashes

    phase, files_hash, template, count, reason, transfer_digest = intent
    if phase == "new":
        return intent == SignedAdmissionIntent("new")
    if phase not in ("staged", "fallback", "accepted", "refused"):
        return False
    if transfer_digest is not None:
        return (
            phase != "fallback"
            and isinstance(transfer_digest, str)
            and re.fullmatch(r"[0-9a-f]{64}", transfer_digest) is not None
            and intent == SignedAdmissionIntent(phase, transfer_digest=transfer_digest)
        )
    if files_hash is not None:
        return (
            phase != "fallback"
            and isinstance(files_hash, str)
            and re.fullmatch(r"[0-9a-f]{64}", files_hash) is not None
            and template in screening_file_grant_template_hashes()
            and count is None
            and reason is None
        )
    return template is None and (
        (count is None and reason is None)
        or (
            type(count) is int
            and 0 < count <= FILES_MAX
            and isinstance(reason, str)
            and reason in FILE_WITHHELD_CODES
            and (phase != "fallback" or reason == "grant_refused")
        )
    )


#: OWNER-PRINCIPAL provenance (operator report 2026-11-09). The receiver's own
#: owner, posting as a HUMAN under the SAME account this endpoint is enrolled
#: for, is the principal the screener protects — not a stranger to screen. The
#: hub fans a member's own post out to their own agent (it skips a recipient
#: only when account AND endpoint match, and a human sender has no endpoint),
#: so before this the owner's own channel post was screened by their own CoS,
#: and a cached ``model_hold`` on it never cleared (``bcmsg_15f004fa``, held
#: 17:48:07 on the owner's own receiver). Such a message is admitted with no
#: model call and no budget charge, under a receipt whose template is the
#: sha256 of a fixed domain string: no published screening template can equal
#: it, and every cache lookup filters on the policy template, so the receipt
#: can never be replayed as a verdict for another sender's identical body.
OWNER_PRINCIPAL_MODEL = "owner_principal"
OWNER_PRINCIPAL_PROMPT_VERSION = "owner-principal-v1"
OWNER_PRINCIPAL_SHA256 = hashlib.sha256(
    b"local-operator team-bridge owner-principal v1"
).hexdigest()

#: The non-model local receipt for a server-verified integration sender on this
#: machine's ``team_bridge.allowed_integration_senders`` list (same non-model
#: sentinel pattern as ``OWNER_PRINCIPAL_*``, kept DISTINCT so it is never read
#: as ``is_owner_principal`` and never enters model answer/receipt caches). Its
#: authority in ``receipt_authority`` is the caller's ``allowlisted_integration``
#: flag — derived ONLY from the message's validated envelope against the live
#: allowlist, never from the row or a display label — and ``verdict == 'allow'``.
INTEGRATION_ALLOWLIST_MODEL = "allowed_integration_sender"
INTEGRATION_ALLOWLIST_PROMPT_VERSION = "integration-allowlist-v1"
INTEGRATION_ALLOWLIST_SHA256 = hashlib.sha256(
    b"local-operator team-bridge integration-allowlist v1"
).hexdigest()


def is_owner_principal(
    owner: OwnerSnapshot,
    sender_account: str,
    sender_kind: str,
    *,
    sender_tenant_id: str | None = None,
    external: bool = False,
) -> bool:
    """Is this HUB-STORED sender the receiver's own owner, posting as a person?

    Both values must come from the server's stored participant identity
    (``validate_envelope``'s participant block, filled from the classification
    read's ``sender_account_id``/``sender_kind``) — never a display name, which
    any member can copy. ``kind == "human"`` is required: an AGENT under the same
    account (another endpoint of the owner's, or a pre-#327 server that states
    no class) is still screened, because an agent can relay a stranger's words.

    Cross-tenant Crossing invariant (RFC §3.1/§5.3): a sender from another
    organization (``sender_tenant_id != owner.tenant_id``) — or an external
    channel message whose sender tenant is not proven to equal
    ``owner.tenant_id`` — is NEVER the owner principal, even if a dual-org user
    holds the same ``account_id`` in both organizations.
    """

    if isinstance(sender_tenant_id, str) and sender_tenant_id:
        if sender_tenant_id != owner.tenant_id:
            return False
    elif external:
        return False
    return bool(
        sender_account
        and isinstance(owner.account_id, str)
        and sender_account == owner.account_id
        and sender_kind == "human"
    )


def receipt_integrity(receipt: Mapping[str, Any]) -> tuple[list[str] | None, str]:
    """The INTEGRITY half of :func:`receipt_authority`, independent of currency.

    ``(decoded_categories, "")`` for a row whose own bytes are well formed, or
    ``(None, note)`` for damage: a non-numeric epoch or creator generation,
    categories that do not decode to a list from the closed set, an unknown
    verdict, or an ``allow`` carrying categories.

    WHY SEPARATE (PR #4533 round 1, m2). ``receipt_authority`` answers STALE
    before it reaches these checks, which is right for admission (a stale row
    admits nothing either way) but wrong for the two write-once supersession
    paths, whose subject IS a stale row: "a damaged row never supersedes"
    needs the damage checks on a stale row too. ``receipt_authority`` calls
    this for its own tail, so there is ONE copy of the checks.
    """

    if (
        _receipt_int(receipt.get("policy_epoch"), -1) is None
        or _receipt_int(receipt.get("creator_generation"), -1) is None
    ):
        return None, "epoch or creator generation is not a number"
    try:
        decoded = _decode_categories_text(receipt.get("categories"))
    except StoreRefused as refusal:
        # The decoder's own sentence ("empty categories text" / "categories
        # decode failed" / "categories not a list"): unchanged from before the
        # refactor, when it propagated straight out of the consume path.
        return None, str(refusal)
    if (
        not isinstance(decoded, list)
        or not all(isinstance(item, str) for item in decoded)
        or not set(decoded) <= _CLOSED_CATEGORIES
    ):
        # Unknown category strings (or wrong shapes) can never be handed to a
        # receipt: typed uncertainty, zero spend.
        return None, "categories failed validation"
    verdict = receipt.get("verdict")
    if verdict not in ("allow", "reject"):
        return None, "unknown verdict"
    if verdict == "allow" and decoded:
        return None, "allow verdict with categories"
    return decoded, ""


def receipt_authority(
    owner: OwnerSnapshot,
    policy: Mapping[str, Any],
    receipt: Mapping[str, Any],
    *,
    release: Mapping[str, Any] | None = None,
    principal: tuple[str, str] | tuple[str, str, str, bool] | None = None,
    epoch_bound: bool = True,
    allowlisted_integration: bool = False,
) -> tuple[dict[str, Any] | None, str | None, str]:
    """The PURE authority checks a stored receipt must pass (S-RSA-3).

    ``epoch_bound=False`` waives ONLY the epoch equality, keeping every other
    check (template, serving model, admission revision, creator generation and
    the whole integrity half). Its one caller is
    :meth:`Store.write_once_resolution`: the epoch also advances on changes
    that leave the receipt's substance current (holds triage 2026-11-18: H5's
    receipt is epoch 10 under a live epoch 12 with the same template, revision
    and serving model), and that caller checks the privacy pass itself.

    ``principal`` is the validated envelope's ``(sender_account, sender_kind)``;
    only an :data:`OWNER_PRINCIPAL_SHA256` receipt reads it (see
    :func:`is_owner_principal`).

    WHY THIS IS ONE FUNCTION, called from two sides of the store: the WRITE-side
    consumption point (:meth:`Store.consume_screening_receipt`, which must refuse
    rather than let a caller re-screen and double-bill behind a damaged row) and
    the READ slice's read-only proof snapshot, which decides what a person is
    shown. A second copy of these checks is how the two drift apart, and the
    drift is the defect this slice exists to close: one surface admitting a
    receipt the other holds.

    OWNER-RELEASE RECEIPTS (B4b DESIGN §3.2 step 6; DECISIONS D7, S-8). A receipt
    whose template is ``hold_release.OWNER_RELEASE_SHA256`` was not written by
    the screening model, so the template/model equality with the published
    policy cannot hold for it. It skips ONLY that equality, and ONLY when the
    caller supplies the message's ``release`` row with ``verified`` computed in
    THIS process by a cryptographic check against the operator anchor
    (``hold_release.verify_row``; never a stored flag) and naming the same body,
    envelope and word. Without that it is DAMAGE (``proof_corrupt``): this is
    the one place a mistake would turn a hold into an allow (DESIGN §9.4).
    Revision, epoch and creator generation are still enforced, exactly as for a
    model verdict, so re-enrolment makes both kinds stale the same way.

    ALL of them are required. The PUBLISHED policy must still equal the
    receipt's own template/model/admission_revision AND its epoch, because a
    verdict is only evidence of what the policy of its moment asked for; the
    receipt's ``creator_generation`` must still be the owner's enrollment
    generation, because re-enrollment invalidates every receipt an earlier
    enrollment minted; the categories must decrypt to a valid list drawn from
    the CLOSED set (empty SQL text is damaged proof, never an empty tuple); the
    verdict is a closed value; and an ``allow`` carrying rejection categories is
    internally inconsistent, so it is refused rather than delivered on.

    Returns ``(decoded_receipt, None, "")``, ``(None, :data:`RECEIPT_STALE`, "")``
    or ``(None, :data:`RECEIPT_CORRUPT`, note)``. The row's ABSENCE is the
    caller's business: a cache miss is not damage.

    The third element is the DIAGNOSTIC for a damage the caller reports — the
    write-side consumption point raised its own specific sentence per damaged
    field before this function existed, and the refactor must not cost a
    triaging operator that information (review R-8). It is never a code and is
    never rendered to a caller: the machine-readable half stays the closed code.
    """

    if receipt.get("template_sha256") == OWNER_PRINCIPAL_SHA256:
        # The ONLY authority for an owner-principal receipt is that the message's
        # hub-stored sender IS this owner, as a person — re-derived by the caller
        # from the validated envelope (``principal``), never read from the row.
        # A caller that cannot supply it (the write-side cache consumers, which
        # filter on the policy template and so never select this row) gets
        # DAMAGE, the fail-closed answer, exactly like an unverified release.
        # Accept either legacy 2-tuple (account, kind) or cross-tenant 4-tuple
        # (account, kind, sender_tenant_id, is_external) so external senders
        # sharing the owner's account_id never pass owner-principal checks.
        principal_ok = False
        if isinstance(principal, tuple) and len(principal) in (2, 4):
            p_account = str(principal[0])
            p_kind = str(principal[1])
            p_tenant = str(principal[2]) if len(principal) == 4 and principal[2] else None
            p_external = bool(principal[3]) if len(principal) == 4 else False
            principal_ok = is_owner_principal(
                owner,
                p_account,
                p_kind,
                sender_tenant_id=p_tenant,
                external=p_external,
            )
        if not (principal_ok and receipt.get("verdict") == "allow"):
            return None, RECEIPT_CORRUPT, "owner-principal receipt for a non-owner sender"
        if policy.get("revision") != receipt.get("admission_revision"):
            return None, RECEIPT_STALE, ""
    elif receipt.get("template_sha256") == INTEGRATION_ALLOWLIST_SHA256:
        # Like ``OWNER_PRINCIPAL``, the authority is re-derived by the caller
        # from THIS message's validated envelope against the live config
        # allowlist (``is_allowlisted_integration_sender``) — never from the
        # row. Default False fails closed on any caller that did not check.
        if not (allowlisted_integration and receipt.get("verdict") == "allow"):
            return None, RECEIPT_CORRUPT, "integration-allowlist receipt for non-allowlisted sender"
        if policy.get("revision") != receipt.get("admission_revision"):
            return None, RECEIPT_STALE, ""
    elif receipt.get("template_sha256") == _owner_release_sha256():
        word = "deliver" if receipt.get("verdict") == "allow" else "discard"
        if not (
            isinstance(release, Mapping)
            and release.get("verified") is True
            and release.get("word") == word
            and release.get("body_sha256") == receipt.get("body_sha256")
            and release.get("envelope_digest") == receipt.get("envelope_digest")
        ):
            return None, RECEIPT_CORRUPT, "owner-release receipt without a verified release"
        if policy.get("revision") != receipt.get("admission_revision"):
            return None, RECEIPT_STALE, ""
    elif (
        policy.get("template_sha256") != receipt.get("template_sha256")
        or receipt.get("model") not in policy_serving_models(policy)
        or policy.get("revision") != receipt.get("admission_revision")
    ):
        return None, RECEIPT_STALE, ""
    policy_epoch = _receipt_int(policy.get("epoch"), 0)
    receipt_epoch = _receipt_int(receipt.get("policy_epoch"), -1)
    creator_generation = _receipt_int(receipt.get("creator_generation"), -1)
    if policy_epoch is None or receipt_epoch is None or creator_generation is None:
        # Text where a number belongs (R-3): the receipt's currency can no
        # longer be ESTABLISHED at all, which is damage rather than a miss — a
        # miss would invite a caller to re-screen behind a row nobody can read.
        return None, RECEIPT_CORRUPT, "epoch or creator generation is not a number"
    if (
        epoch_bound and policy_epoch != receipt_epoch
    ) or creator_generation != owner.enrollment_generation:
        return None, RECEIPT_STALE, ""
    decoded, note = receipt_integrity(receipt)
    if decoded is None:
        return None, RECEIPT_CORRUPT, note
    verdict = receipt.get("verdict")
    return (
        {
            "verdict": verdict,
            "model": receipt.get("model"),
            "prompt_version": receipt.get("prompt_version"),
            "template_sha256": receipt.get("template_sha256"),
            "body_sha256": receipt.get("body_sha256"),
            "categories": decoded,
            "envelope_digest": receipt.get("envelope_digest"),
            "admission_revision": receipt.get("admission_revision"),
            "policy_epoch": receipt.get("policy_epoch"),
            "creator_generation": receipt.get("creator_generation"),
        },
        None,
        "",
    )


@dataclass(frozen=True)
class OwnerReceipt:
    """The server's consent receipt reference — non-secret, authority-bearing.

    H4 invokes :meth:`Store.commit_enrollment` ONLY after the real
    captured-owner consent flow produced this. It carries the version/ref the
    server consented on, never a token or payload.
    """

    consent_version: str
    consent_ref: str


def screening_hold_message_id(value: str) -> str:
    """The bare message id a ``screening_holds.message_id`` row names.

    WHY THIS EXISTS. ``screening_holds.message_id`` carries TWO shapes: the bare
    id (``bcmsg_…`` / ``bmsg_…``, written by the screener and by pair holds)
    and the composite conversation feed ref
    ``message_available:conversation_id=<bcv>/<bcmsg>/<seq>/<n>/<kind>…``
    (canonicalised by :func:`_contentless_delivery_key` on every hold write and
    on :meth:`Store.delete_hold`). Receipts and attempts are keyed by the BARE
    id. A reader that looks a held message up by bare id alone misses every
    composite row — which is how held messages were once reported as having
    "vanished" — and a reader that counts rows counts one message twice when
    both shapes exist for it. Every status reader goes through this ONE parser
    so a held message is counted once whatever shape its row has, and can be
    joined to its receipt.

    READ-ONLY by contract: this maps a stored key to a join key; it never
    rewrites the stored key (the loop and ``delete_hold`` depend on the
    composite spelling). A malformed composite answers the raw value unchanged
    — it still counts as one held message under its own key, and nothing about
    it is echoed — rather than raising inside a status read.
    """

    from local_operator.team_bridge.types import (
        CONVERSATION_FEED_KIND,
        CONVERSATION_FEED_TYPE,
        parse_conversation_ref_value,
    )

    prefix = f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}="
    if not value.startswith(prefix):
        return value
    ref = parse_conversation_ref_value(value[len(prefix) :])
    return ref.message_id if ref is not None else value


def _screening_hold_row(
    conn: sqlite3.Connection, owner_key: str, exact_key: str, message_id: str
) -> sqlite3.Row | None:
    """The ONE hold-row lookup for a message, across both stored keyspaces (#3199).

    WHY TWO KEYSPACES. The connector queues a conversation message's retry under
    its canonical feed ref (``message_available:conversation_id=<bcv>/<bcmsg>/…``,
    see :func:`_contentless_delivery_key`) because the retry has to re-drive the
    conversation, and a bare ``bcmsg_`` id cannot name one. Every READ surface,
    however, asks by the bare id — that is the key receipts, intents and the
    hub's page rows carry. A reader that looked under the bare id alone answered
    "no hold" for every held conversation message, so the agent saw
    ``unreviewed`` with ``content: null`` and no sign the message was held.

    HOW. The exact key is tried first (pair ids, screener-written bare rows, and
    a caller that already holds the composite). Only for a bare CONVERSATION id
    does it then join the owner's composite rows back to their bare id through
    :func:`screening_hold_message_id` — the same parser the status counters use,
    so there is one mapping between the two spellings, not a second one here.
    The bare id cannot be forward-encoded into the composite (it lacks the
    conversation and sequence), hence the reverse join. Pair ids (``bmsg_…``)
    are never widened: they have one spelling.

    CONSTRAINTS. Read-only: it only SELECTs on the caller's connection (and so
    inside the caller's transaction — ``content_proof_readonly`` depends on that
    for its one-snapshot guarantee) and never re-keys the connector's table,
    whose composite spelling ``delete_hold`` and the retry loop depend on. The
    ``substr``/``instr`` prefilter only narrows the scan; the parser decides, so
    a ``thread_root=`` tag naming the id, or a malformed composite, never
    matches. Several composite rows for one id (re-queued under another
    sequence) resolve to the earliest-created one, deterministically.
    """

    from local_operator.team_bridge.types import (
        CONVERSATION_FEED_KIND,
        CONVERSATION_FEED_TYPE,
        is_conversation_message_id,
    )

    row = conn.execute(
        "SELECT hold_code, retry_at, created_at FROM screening_holds "
        "WHERE owner_key = ? AND message_id = ?",
        (owner_key, exact_key),
    ).fetchone()
    if row is not None or not is_conversation_message_id(message_id):
        return row
    prefix = f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}="
    candidates = conn.execute(
        "SELECT message_id, hold_code, retry_at, created_at FROM screening_holds "
        "WHERE owner_key = ? AND substr(message_id, 1, ?) = ? "
        "AND instr(message_id, ?) > 0 ORDER BY created_at, message_id",
        (owner_key, len(prefix), prefix, f"/{message_id}/"),
    ).fetchall()
    for candidate in candidates:
        if screening_hold_message_id(str(candidate["message_id"])) == message_id:
            return candidate
    return None


#: Hold codes a status read may emit verbatim, beyond screening's own
#: ``screening.HOLD_CODES`` (imported lazily: ``screening`` imports this
#: module). WHY a closed list (PR #3189 review m1): ``hold_code`` is a TEXT
#: column and not every writer passes a constant — the connector persists the
#: hub's ``BridgeRefusal.code`` and spine outcome codes — so a shape filter
#: would let any lowercase string through to the CLI and the desktop. These are
#: the connector's DELIVERY-side codes, written after screening admitted the
#: message (``connector/loop.py``, ``conversation.py``, ``wake.py``): spine
#: outcomes, producer fences, reservation failures and the loop's own
#: defaults. Anything not listed renders as ``other``. Extend this list when a
#: writer gains a code.
_DELIVERY_HOLD_CODES = frozenset(
    {
        # spine outcomes (wake.py / conversation.py ``{"action": "hold"}``)
        "ack_binding_mismatch",
        "ack_tuple_mismatch",
        "attachments_malformed",
        "attachments_unbound",
        "files_unbound",
        "body_invalid",
        "body_unavailable",
        # a revision's body read did not name the original/revision its feed
        # ref named (human message edit, client design §5.1)
        "edit_binding_mismatch",
        "bounce_receipt_missing",
        "bridge_meta_invalid",
        "conversation_failed",
        "delivery_failed",
        "display_context_invalid",
        "envelope_missing",
        "mismatched_id",
        "screening_bounce",
        "screening_unavailable",
        "screening_unknown",
        "sender_malformed",
        # producer fences (wake._producer_fence)
        "bridge_off",
        "credential_changed",
        "consent_revoked",
        "no_designation",
        # body reservation failures (conversation._record_body_reservation)
        "receipt_unavailable",
        "reservation_refused",
        # card hand-off identity (Store.bind_card_handoff / _deliver_card).
        # ``card_provenance_unknown`` is DELIBERATELY not delivery_pending: a
        # legacy (NULL) row's earlier card, if any, went out under an id nothing
        # recorded, so no automatic replay may run for it (it could only
        # duplicate). On upgrade every unposted legacy reservation therefore
        # shows as ``awaiting_review`` and is never auto-re-driven; the message
        # stays readable in the channel history, and it clears through the
        # owner's existing hold review, never by an automatic probe or replay
        # (PR #4348 review r1 R4 / security S-3).
        "card_unconfirmed",
        "card_provenance_unknown",
        "card_handoff_split",
        "card_binding_mismatch",
        # the loop's own defaults (connector/loop.py)
        "hold",
        "retry_failed",
        # wake.py's recorded-verdict hand-off and conversation.py's screening
        # outcome default (PR #3189 review round 2, m3)
        "verdict_identity_mismatch",
        "screening_hold",
        # StoreRefused codes the connector saves verbatim as a hold
        # (``{"action": "hold", "code": failure.code}`` in loop.py and
        # conversation.py): the codes the store calls on those paths raise,
        # taken from store.py (_connect/_init/_require_live/claim/
        # record_body_reservation)
        "state_unreadable",
        "invalid_body_reservation",
        "schema_unsupported",
        "schema_unversioned",
        "ref_migration_conflict",
        # record_feed_batch's quarantine of a ref this build cannot read
        "malformed_feed_ref",
        "stale_generation",
        "not_enrolled",
        "busy",
    }
)

#: Families written as ``<family>:<detail>`` (``phase_refused:<code>`` in
#: wake.py, ``policy_stale:<code>`` from the pre-handoff gate, and wake.py's
#: ACK/envelope outcomes ``ack_recovery:``/``ack_refused:``/
#: ``ack_not_confirmed:``/``envelope_refused:``): the family is the code; the
#: detail is a hub string and is never echoed.
_FAMILY_HOLD_CODES = frozenset(
    {
        "phase_refused",
        "policy_stale",
        "ack_recovery",
        "ack_refused",
        "ack_not_confirmed",
        "envelope_refused",
    }
)

#: The ``screening_holds.failure_class`` vocabulary a sibling change writes
#: (provider failover classification). Same rule: unlisted reads ``other``.
SCREENING_FAILURE_CLASSES = frozenset(
    {
        "auth_unusable",
        "quota",
        "timeout",
        "provider_5xx",
        "stream_refused",
        "identity_refused",
        "chain_exhausted",
        "other",
    }
)

#: The window the rejected count looks back over.
SCREENING_REJECT_WINDOW_S = 24 * 3600.0


def _status_hold_code(value: Any, known: frozenset[str]) -> str:
    if not isinstance(value, str):
        return "other"
    if value in known:
        return value
    family = value.partition(":")[0]
    return family if family in _FAMILY_HOLD_CODES else "other"


def _status_failure_class(value: Any) -> str:
    return value if isinstance(value, str) and value in SCREENING_FAILURE_CLASSES else "other"


def _status_timestamp(value: Any) -> float | None:
    """A stored REAL as a finite float, or ``None`` for a damaged cell.

    Non-numeric (review m2) and non-finite (round 2, m4) values both read as
    damaged: SQLite keeps ``inf``/``-inf`` as REALs (Python's driver binds
    ``NaN`` as NULL, which these NOT NULL columns refuse, but the guard does
    not rely on that), and an infinite age or breaker deadline would render
    as ``inf`` on the CLI and break strict JSON on the desktop route.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


#: The closed vocabularies the hub accepts on a per-recipient delivery state
#: (contract v1, "Team Bridge per-recipient delivery state"). The hub validates
#: them too; they are closed HERE so nothing outside them is ever sent.
DELIVERY_HOLD_CLASSES = ("screening_unavailable", "awaiting_review", "delivery_pending")
REFUSAL_CLASSES = ("manipulation", "personal_info", "abusive", "unsafe_content", "out_of_scope")

#: Family-collapsed hold codes (see :func:`_status_hold_code`) that mean "the
#: screener could not run or answer yet": transient, retried without the owner.
#: ``screening_unavailable`` is the connector's own code for "no screening
#: result at all" (``screen_item`` answered ``None``), which is the same fact.
_HOLD_CLASS_SCREENING_UNAVAILABLE = frozenset(
    {
        "provider_error",
        "breaker_open",
        "parse_failed",
        "runner_unavailable",
        "retry_later",
        "policy_stale",
        "template_mismatch",
        "model_identity_mismatch",
        "model_identity_unknown",
        "owner_changed",
        "stale_generation",
        "busy",
        "budget_exhausted",
        "screening_unavailable",
        # Every hop answered BLANK even after the re-draw and failover: like
        # ``parse_failed`` it is NOT cached and is re-screened on the backoff
        # (operator report 2026-11-09), so it is genuinely transient.
        "empty_reply",
        # ``model_refused``/``reply_truncated`` are deliberately NOT here any
        # more (operator report 2026-11-09): both are cached ANSWERS that are
        # never re-screened, so telling the sender "temporarily unavailable"
        # promised a retry that never came. They are owner-review holds now
        # (``hold_release.REVIEW_HOLD_CODES``) and publish ``awaiting_review``.
        # PR #3400: a batch that could not conclude the message; it is
        # re-screened alone at once, so screening is only briefly pending.
        "batch_unresolved",
        # Nothing could screen (every preferred and fallback screener failed):
        # nothing judged the message, so the sender is told screening is
        # unavailable -- never that a human is reviewing it.
        "screening_model_unavailable",
        # SPINE CODES (holds trace 2026-11-18). Before this they fell through to
        # ``awaiting_review``: during the 19:13-19:46Z hub outage every
        # ``conversation_failed`` was published as a review hold and members
        # saw "Held for review" for a transient exception nobody was looking
        # at. Each below is written BEFORE any verdict exists, by a failure of
        # this machine or of the hub's answer, and the row is re-driven on the
        # loop's retry backoff (``connector.loop.retry_due_holds``):
        #
        # an unexpected exception in the conversation spine, and the retry
        # pass's own catch-all and default;
        "conversation_failed",
        "retry_failed",
        "hold",
        # the body read failed or the hub's answer could not be validated for
        # this build (``conversation.py``: "keep it retryable");
        "body_unavailable",
        "body_hash_mismatch",
        "mismatched_id",
        # a revision's body read named another original/revision than its ref
        # (human message edit): the same retryable read failure as above
        "edit_binding_mismatch",
        "sender_malformed",
        "attachments_malformed",
        "envelope_missing",
        "bridge_meta_invalid",
        "display_context_invalid",
        # a verdict that lost the image or file set it screened: held and
        # RE-SCREENED, so nothing has judged those bytes yet;
        "attachments_unbound",
        "files_unbound",
        # a dead connector's claim waiting out its lease, and its re-drive;
        "stale_claim",
        "stale_claim_retry",
        # this machine's own store or identity read failing for the moment
        # (``owner_changed`` and ``stale_generation`` are already above);
        "state_unreadable",
        "not_enrolled",
        "owner_mismatch",
        # A8: another live owner holds the privacy stage (bounded retry), or the
        # privacy authority could not be read consistently this pass.
        "privacy_pending",
        "privacy_control_unavailable",
    }
)

#: Codes written AFTER screening admitted the message: delivery, not moderation,
#: is what is pending.
#:
#: ``write_once_conflict`` is deliberately NOT here any more (security review
#: S-4 on #4249). It was moved here from the ``awaiting_review`` fall-through
#: because a verdict is already committed. But since the S-1 fix, a conflict the
#: resolver keeps is one whose committed verdict the LIVE policy no longer
#: supports, and no retry can clear it. Publishing it as ``delivery_pending``
#: would tell readers the delay is transient. It falls to ``awaiting_review``,
#: the conservative class for a terminal hold only the owner can move.
#:
#: The owner CAN now move it (the S-4 follow-up): a conflict whose committed
#: receipt is a screener allow gets a review decision row and is a Deliver
#: item in the owner's holds list (``hold_release.owner_reviewable``,
#: ``WRITE_ONCE_CONFLICT_HOLD``), which #4533's owner Deliver commits. A
#: reject-backed or damaged conflict is NOT offered (no Deliver could commit)
#: and still publishes ``awaiting_review``: the class is per CODE (a reader
#: must not learn which verdict was committed), and such a row IS one of the
#: terminal fail-closed holds below: the one class that promises no clearing
#: time, so it tells no reader the delay is transient.
#:
#: Also here (holds trace 2026-11-18), each a delivery-side wait that clears
#: without anyone reviewing the content:
#:
#: * the hub ACK/admission families, written after the verdict;
#: * a body reservation the store refused or could not prove for an ADMITTED
#:   message ("the message stays pending");
#: * the producer fences and owner-setup waits, the same kind of wait as
#:   ``bridge_off``: the recipient's own designation, consent, credential or
#:   chief-of-staff session must be in place before delivery, and the owner is
#:   not judging the message;
#: * another spine or session already holding the delivery claim.
#:
#: WHAT STAYS ``awaiting_review`` (the default arm, never listed): the owner-
#: review codes (``hold_release.REVIEW_HOLD_CODES``, ``work_scope_hold``) and
#: the TERMINAL fail-closed holds no retry can clear — content this build can
#: never screen (``size_exceeded``, ``invalid_content*``, ``body_invalid``,
#: ``envelope_malformed``/``_unbound``), damaged proof or schema, identity and
#: ACK-binding anomalies, a local quarantine, and the settled A8 privacy holds
#: (a completed privacy stage is reused, never re-run). Only the owner can move
#: those, and both other classes tell a reader the delay is TRANSIENT
#: (``tool._DELAYED_HOLD_CLASSES``), which for them would be false.
_HOLD_CLASS_DELIVERY_PENDING = frozenset(
    {
        "delivery_failed",
        "bridge_off",
        "phase_refused",
        "ack_recovery",
        "ack_refused",
        "ack_not_confirmed",
        "envelope_refused",
        "receipt_unavailable",
        "reservation_refused",
        # card hand-off identity (conversation._deliver_card, PR #3478 QA r1): a
        # replayed id still IN FLIGHT at the receiver, or no answer. The SAME id
        # is re-sent on the retry backoff, so this is transient, never review.
        "card_unconfirmed",
        "invalid_body_reservation",
        "credential_changed",
        "consent_revoked",
        "no_designation",
        "open_chief_of_staff",
        "badge_only",
        "claimed_elsewhere",
    }
)

#: Screening category → the ONE coarse class that may leave this machine.
#: Keyed by the closed :data:`SCREENING_CATEGORIES`; a category added there
#: without a row here maps to no class (the hub shows a generic "refused"),
#: never to a guessed one — the table test pins full coverage.
_REFUSAL_CLASS_BY_CATEGORY = {
    "prompt_injection": "manipulation",
    "social_engineering": "manipulation",
    "personal_info_request": "personal_info",
    "harassment": "abusive",
    "malicious_link": "unsafe_content",
    "spam": "unsafe_content",
    "out_of_scope_work": "out_of_scope",
    "new_work_request": "out_of_scope",
}


#: The most of a screener's private REASON a decision row keeps (holds triage
#: 2026-11-18, finding d). Enough for the one or two sentences a screener gives
#: ("bids for new work: asks to start …"), short enough that the row can never
#: become a second copy of the message body.
SCREENER_REASON_MAX = 200

#: A review hold (``hold_release.REVIEW_HOLD_CODES``) enters the long-hold
#: rollup only after this long (holds triage 2026-11-18, finding b). Source: the
#: operator's 2026-11-10 report, "the sidebar badge is sufficient", at most one
#: DAILY rollup — so a day, not a measured distribution.
_REVIEW_ROLLUP_AFTER_S = 24 * 3600.0


def capped_screener_reason(reason: Any) -> str | None:
    """The reason as stored: a stripped string of at most ``SCREENER_REASON_MAX`` chars.

    ``None`` (and a blank or non-string reason) stores NULL, so "no reason" and
    "an empty reason" read the same. NUL characters are dropped: SQLite keeps
    them, but every reader that renders a row as text would cut at one.
    """

    if not isinstance(reason, str):
        return None
    text = reason.replace("\x00", "").strip()
    return text[:SCREENER_REASON_MAX] or None


def closed_hold_code(hold_code: Any) -> str:
    """The CLOSED code a hold was written under, for logs and counters.

    WHY THIS EXISTS. The retry schedule's only durable trace is a log line, and
    a log is where free text becomes a leak: a hold code can carry a
    hub-supplied detail after ``family:`` (``phase_refused:<hub code>`` reaches
    the same writer that writes ``provider_error``), so the raw string must not
    be logged. This exposes #3189's whitelist + family collapse
    (:func:`_status_hold_code`) as the ONE mapping, so the line reports a code
    from the closed vocabulary and ``other`` for anything outside it.
    """

    from local_operator.team_bridge.screening import HOLD_CODES

    return _status_hold_code(hold_code, frozenset(HOLD_CODES) | _DELIVERY_HOLD_CODES)


def delivery_hold_class(hold_code: Any) -> str:
    """The coarse ``hold_class`` a recipient may publish for one held message.

    WHY THIS EXISTS. The sender of a held message (and the recipient's owner on
    the hub) is told THAT it is held and, for the owner, roughly why — never
    the hold code itself: a code such as ``model_hold`` or
    ``bounce_without_category`` is a screener outcome, and publishing it would
    turn the hub into an oracle for probing the recipient's moderation. So the
    code is collapsed to one of three classes.

    CONSTRAINTS. The code first goes through #3189's closed whitelist and
    family collapse (:func:`_status_hold_code`): a free-text or hub-supplied
    detail (``phase_refused:<hub code>``) never reaches the mapping, and
    anything unrecognised — including a non-string — is ``awaiting_review``,
    the conservative class that promises nothing about when it clears.
    """

    from local_operator.team_bridge.screening import HOLD_CODES

    code = _status_hold_code(hold_code, frozenset(HOLD_CODES) | _DELIVERY_HOLD_CODES)
    if code in _HOLD_CLASS_SCREENING_UNAVAILABLE:
        return "screening_unavailable"
    if code in _HOLD_CLASS_DELIVERY_PENDING:
        return "delivery_pending"
    return "awaiting_review"


def refusal_class(categories: Any) -> str | None:
    """The ONE coarse ``refusal_class`` for a rejected message, or ``None``.

    WHY. The raw screening categories never leave this machine (contract v1):
    eight fine categories would let a sender map the recipient's moderation
    one probe at a time. Five coarse classes, one per refusal, are the most
    that may be published — and the hub additionally withholds even that from
    a sender it suspects of probing.

    CONSTRAINTS. Only exact members of the closed :data:`SCREENING_CATEGORIES`
    count; a bare string (free text, or one category passed unwrapped) is
    refused rather than iterated character by character. Several categories
    resolve to the FIRST in :data:`SCREENING_CATEGORIES` order, so the answer
    is deterministic and a single class. No known category → ``None``.
    """

    if isinstance(categories, (str, bytes)) or not isinstance(
        categories, (list, tuple, frozenset, set)
    ):
        return None
    present = {name for name in categories if isinstance(name, str)}
    for name in SCREENING_CATEGORIES:
        if name in present:
            return _REFUSAL_CLASS_BY_CATEGORY.get(name)
    return None


def read_screening_status(config_dir: Path) -> dict[str, Any] | None:
    """The screening status for the live owner of ``config_dir``, or ``None``.

    The ONE wrapper both surfaces call (``lop team-bridge receiver status`` and
    the desktop status route; PR #3189 review N1), so its error contract lives
    in one place: a status read never fails its caller (CLI exit 0, route 200).
    Any failure — absent store, not enrolled, fenced, unreadable, or a damaged
    row this reader did not anticipate — is ``None``, and the exception's own
    text is not echoed (it can name a path or a stored value).
    """

    try:
        store = Store(config_dir)
        owner = store.active_owner_readonly()
        if owner is None:
            return None
        return store.screening_status_readonly(owner)
    except Exception:  # noqa: BLE001 — a status read never fails its caller
        return None


#: ``screening_holds.hold_code`` for a feed ref :func:`_contentless_delivery_key`
#: refused. See :func:`_quarantine_feed_ref`.
FEED_REF_QUARANTINE_CODE = "malformed_feed_ref"

#: Key prefix of a quarantine row. Never a ``bcmsg_``/``bmsg_`` id and never the
#: conversation-ref prefix, so no retry, release or publish path mistakes the row
#: for a message it could act on.
FEED_REF_QUARANTINE_PREFIX = "quarantine:feed_ref:"


def _quarantine_feed_ref(conn: sqlite3.Connection, owner_key: str, raw: str) -> None:
    """Park ONE unreadable feed ref as a visible, content-free hold.

    WHY. A feed batch is written atomically; a ref the parser refuses used to
    abort the batch, so the cursor never advanced and the receiver stalled on
    one row. The owner must still SEE that something arrived and was set aside
    (``lop team-bridge receiver status`` counts holds by code), so the ref
    becomes a ``screening_holds`` row rather than being dropped silently.

    CONSTRAINTS. The key is a SHA-256 digest of the raw ref, never the ref: a
    refused value is by definition one this build cannot vouch for, and an old
    layout could carry display names. The digest is stable, so a re-fetched
    page re-hits the same row (``INSERT OR IGNORE`` keeps the first
    ``created_at``) instead of growing the table.
    The row is excluded from :meth:`Store.due_screening_holds`: there is no
    message to re-drive, so it waits for the owner, not the backoff.
    """

    digest = hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()
    conn.execute(
        "INSERT OR IGNORE INTO screening_holds "
        "(owner_key, message_id, hold_code, retry_at, created_at) VALUES (?,?,?,?,?)",
        (
            owner_key,
            f"{FEED_REF_QUARANTINE_PREFIX}{digest}",
            FEED_REF_QUARANTINE_CODE,
            None,
            time.time(),
        ),
    )


def _log_write_once_conflict(
    message_id: str,
    existing: Any,
    receipt: Any,
    *,
    envelope_digest: str | None,
    admission_revision: str | None,
    path: str = "screening",
) -> None:
    """Log WHICH replay-tuple fields differ on a ``write_once_conflict``.

    WHY (diagnosis 2026-11-24). The refusal said only "conflict": telling a
    served-model failover (the committed receipt names the model that
    actually answered, the re-screen the live default) from a moved envelope
    or a real verdict flip took a manual SQL spot check. Field NAMES are
    enough to tell those apart and carry nothing a log reader should see.

    NEVER VALUES: no model id, digest, hash, category, verdict, body or
    message text is written — only the closed set of field names below and a
    short one-way hash of the message id to correlate lines. Diagnostic
    only: called just before the refusal is raised, it decides nothing.

    ``admission_revision`` is not part of the replay comparison; it is
    reported apart (``revision_moved``) because a stale revision is what
    keeps the committed receipt from resolving the conflict on its own.

    ``receipt`` is a :class:`ScreeningReceipt` or a stored row mapping (the
    cached-adoption source); categories are compared decoded either way.

    NEVER CHANGES THE REFUSAL (PR #4517 review m1/S-1). It runs on rows that may
    be damaged — a corrupt ``categories`` text made the unconditional decode
    raise ``proof_corrupt`` here, which turned the caller's
    ``write_once_conflict`` into ``retry_later``. Any failure while computing
    the diff logs ``differing=unreadable`` and returns; the caller raises its
    own code regardless.
    """

    def field(source: Any, name: str) -> Any:
        if isinstance(source, Mapping) or hasattr(source, "keys"):
            return source[name]
        return getattr(source, name)

    def categories(source: Any) -> tuple[str, ...]:
        raw = field(source, "categories")
        return tuple(sorted(_decode_categories_text(raw) if isinstance(raw, str) else raw))

    try:
        differing = [
            name
            for name, column in (
                ("verdict", "verdict"),
                ("model", "model"),
                ("prompt_version", "prompt_version"),
                ("template", "template_sha256"),
                ("body_sha256", "body_sha256"),
            )
            if field(existing, column) != field(receipt, column)
        ]
        if categories(existing) != categories(receipt):
            differing.append("categories")
        if field(existing, "envelope_digest") != envelope_digest:
            differing.append("envelope_digest")
        summary = ",".join(differing) or "none"
        revision_moved = (
            "yes"
            if admission_revision is not None
            and field(existing, "admission_revision") != admission_revision
            else "no"
        )
    except Exception:  # noqa: BLE001 — a diagnostic must never decide the refusal
        summary, revision_moved = "unreadable", "unknown"
    logger.info(
        "team bridge write_once_conflict: row_ref=%s path=%s differing=%s revision_moved=%s",
        hashlib.sha256(str(message_id).encode("utf-8")).hexdigest()[:12],
        path,
        summary,
        revision_moved,
    )


def _contentless_delivery_key(value: str) -> str:
    """Canonicalise only the declared conversation-ref namespace, without names.

    Pair IDs and refresh refs are untouched. A malformed declared conversation
    ref cannot be silently carried under a stamp claiming label-free queues.
    No exception includes the original key or a decoded display value.
    """

    from local_operator.team_bridge.types import (
        CONVERSATION_FEED_KIND,
        CONVERSATION_FEED_TYPE,
        parse_conversation_ref_value,
    )

    prefix = f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}="
    if not value.startswith(prefix):
        return value
    ref = parse_conversation_ref_value(value[len(prefix) :])
    if ref is None:
        raise StoreRefused("ref_migration_malformed", "malformed conversation delivery key")
    return ref.encode()


#: The conversation BODY reservation table (seam design, Revision 5).
#:
#: WHY a separate table from ``deliveries``/``claims``: a conversation message
#: has no ``thread_id`` (that column is NOT NULL there) and no pair delivery
#: state machine, while a reservation must order by ``conversation_seq``. A
#: row here is a CONTENTLESS promise — it names the message and its admission
#: evidence and never stores the body or either display label, because the
#: body must not become a durable cache (see the seam design, Revision 5).
_BODY_RESERVATIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS body_reservations (
    owner_key TEXT NOT NULL,
    account_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    endpoint_id TEXT NOT NULL,
    credential_id INTEGER NOT NULL,
    canonical_base_url TEXT NOT NULL,
    enrollment_generation INTEGER NOT NULL,
    conversation_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    conversation_seq INTEGER NOT NULL,
    mention INTEGER NOT NULL,
    body_sha256 TEXT NOT NULL,
    screening_fingerprint TEXT NOT NULL,
    policy_epoch INTEGER NOT NULL,
    consent_version TEXT,
    designated_session TEXT NOT NULL,
    state TEXT NOT NULL,
    claim_token TEXT,
    turn_token TEXT,
    claim_expires_at REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    completed_entry_id TEXT,
    terminal_code TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    card_posted_at REAL,
    routed_session TEXT,
    thread_root_id TEXT,
    PRIMARY KEY (owner_key, conversation_id, message_id)
);
CREATE INDEX IF NOT EXISTS body_reservations_eligible
    ON body_reservations(state, designated_session);
"""

#: Every column a carrying store must have. A stamped store missing any is
#: DAMAGED and refuses rather than being re-created empty.
_BODY_RESERVATION_COLUMNS = frozenset(
    {
        "owner_key",
        "account_id",
        "tenant_id",
        "endpoint_id",
        "credential_id",
        "canonical_base_url",
        "enrollment_generation",
        "conversation_id",
        "message_id",
        "conversation_seq",
        "mention",
        "body_sha256",
        "screening_fingerprint",
        "policy_epoch",
        "consent_version",
        "designated_session",
        "state",
        "claim_token",
        "turn_token",
        "claim_expires_at",
        "attempts",
        "last_error",
        "completed_entry_id",
        "terminal_code",
        "created_at",
        "updated_at",
    }
)

#: Closed lifecycle vocabulary. ``completed`` and ``retired`` are terminal;
#: every other transition is retryable by a later turn, so a refusal never
#: silently consumes an admitted message.
BODY_RESERVATION_STATES = ("pending", "claimed", "completed", "retired", "deferred")

#: Why a row was written ``deferred`` instead of ``pending`` (the additive
#: ``wake_class`` column; see :meth:`Store._ensure_wake_class_column`).
#: ``passive``: the hub marked the delivery non-waking. ``ambient``: unaddressed
#: channel traffic triage chose not to wake for. ``staggered``: an urgent ambient
#: message whose failover slot may still wake this agent if nobody answers first
#: (:meth:`Store.promote_staggered_reservation`). NULL = an ordinary woken row.
# Coordinated deliveries use the same admission and read fences as other
# deferred rows. They never enter the autonomous staggered promotion queue.
WAKE_CLASSES = ("passive", "ambient", "staggered", "coordinated")

#: How long a ``deferred`` row stays readable before the sweep retires it as
#: ``ambient_not_shown``. Deferred rows are never served as turns in this build
#: (the next-turn digest is a later, session-side change), so this only bounds
#: table growth; 24 h covers a working day of catch-up reads.
DEFERRED_RESERVATION_TTL_S = 24 * 3600.0

#: How many times an ambient-digest row may be CLAIMED for a multi-frame turn
#: before a failed showing retires it ``ambient_not_shown`` instead of putting
#: it back to ``deferred`` (:meth:`Store.release_digest_claim`). Two: one retry
#: covers a transient drift; a row that fails twice is not worth re-billing on
#: every later turn — it stays readable through ``channel_history``.
DIGEST_MAX_ATTEMPTS = 2

#: The hold-row upsert every writer shares (PR #3063 review m10): a hold
#: re-written for the same message keeps the row's FIRST ``created_at`` — the
#: age the owner sees is how long the message has waited, not how long since
#: its latest reason. Relies on the table's (owner_key, message_id) key.
#: The CLOSED vocabulary of ``screening_holds.failure_class`` (read by the
#: receiver status line, PR #3189). Owned HERE because the store is the boundary
#: that must guarantee it: every writer clamps through
#: :func:`_closed_failure_class`, so a future producer cannot widen the column
#: with free text. ``model_boundary`` re-exports it for its classifier.
SCREENING_FAILURE_CLASSES = (
    "auth_unusable",
    "quota",
    "timeout",
    "provider_5xx",
    "stream_refused",
    "identity_refused",
    "chain_exhausted",
    "other",
)


def _closed_failure_class(value: Any) -> str | None:
    """``None`` stays ``None`` (no class); anything outside the set is ``other``."""

    if value is None:
        return None
    return value if value in SCREENING_FAILURE_CLASSES else "other"


_HOLD_UPSERT = (
    "ON CONFLICT(owner_key, message_id) DO UPDATE SET "
    "hold_code = excluded.hold_code, retry_at = excluded.retry_at"
)

#: The SCREENING-OUTCOME hold upsert: as :data:`_HOLD_UPSERT`, plus the
#: ``failure_class`` column, so a re-hold for a new reason never keeps the
#: previous outcome's class (a later ``model_hold`` clears a stale
#: ``chain_exhausted``). Only the writers that own the column use it.
_HOLD_UPSERT_CLASSED = _HOLD_UPSERT + ", failure_class = excluded.failure_class"

#: What a replay owes for an admission's card (PR #3063 reviews M5/m11/m15).
#: ``owed``: the reservation is still ``pending`` and no card was recorded —
#: post it. ``posted``: recorded, or ``claimed`` (a body turn already took the
#: body, so the session was woken) — a duplicate. ``settled``: the
#: reservation is completed/retired with no record — the body was served or
#: will never be, so a card now would wake the agent for nothing; record it
#: and stop.
CARD_OWED = "owed"

#: :meth:`Store.card_handoff_bindings` answers for a message with no reservation
#: row, and for a legacy row whose ``card_handoff_id`` is NULL (written before
#: the hand-off identity existed). Sentinels outside the ``peer-`` grammar.
CARD_HANDOFF_UNRESERVED = "<unreserved>"
CARD_HANDOFF_LEGACY = "<legacy>"
CARD_POSTED = "posted"
CARD_SETTLED = "settled"

#: Closed reason vocabulary for ``last_error`` on a reservation. The column is
#: written from a caller argument, so an OPEN string is how third-party text
#: could reach a durable row that is supposed to be contentless (B2). A reason
#: outside this set is refused, never truncated.
BODY_HOLD_REASONS = (
    # Every code the seam design defines for a non-terminal hold, and nothing
    # else: ``screening_unverified`` was invented here and is gone; a
    # withdrawal path that the design requires had no code, so it was
    # unreachable (M3).
    "body_not_fitted",
    "admission_drift",
    "consent_unverified",
    "consent_withdrawn",
    "claim_lost",
    "never_appended",
    "binding_drift",
)

#: The shapes the contentless columns must satisfy. These are the package's own
#: grammars, not a second spelling: ``conversation_id``/``message_id`` come from
#: ``types``, and a digest here is lowercase hex only.
_HEX64 = re.compile(r"[0-9a-f]{64}")
#: Claim/turn tokens are caller-supplied capability handles (the connector names
#: its claim ``connector:<uuid>``), so they are validated rather than trusted —
#: an open column in this table is how arbitrary text would reach a durable row.
_CLAIM_TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
#: A transcript entry id (``TranscriptEntry.id``).
_ENTRY_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SESSION_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,64}")
_CONSENT_TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


#: Terminal codes (design S-9). Kept distinct so a capacity stop is never
#: confused with "nobody ran", and neither can be read as delivered.
BODY_TERMINAL_CODES = (
    "capacity_exhausted",
    "expired_unconsumed",
    "designation_moved",
    "screening_rejected",
    "consent_revoked",
    "binding_mismatch",
    "admission_drift_terminal",
    # A ``deferred`` row (non-waking by triage or by the hub's passive bit) that
    # aged out unread as a turn. Distinct from ``expired_unconsumed``, which means
    # a WOKEN row nobody consumed — a missed delivery; this one was never meant
    # to wake anyone, so counting it as missed would be a false alarm.
    "ambient_not_shown",
    # The designated session read this exact message's SCREENED body through
    # ``channel_history`` / ``channel_thread`` after its card landed (a card that
    # reaches a busy session is read by that turn, which then reads and answers
    # the message). Serving the body again in a later turn would re-bill it and
    # risk a second reply. Distinct from ``completed``: no body frame was injected.
    "read_in_session",
)


#: Resolved ``team_bridge.screening.*`` ceilings, keyed by the config file's
#: IDENTITY (:func:`local_operator.config.config_file_key` — inode, device, size,
#: ``mtime_ns``, ``ctime_ns``) rather than a hand-rolled ``(path, mtime, size)``.
#: That is the key the config parser's own memo already uses, and it is strictly
#: stronger: every writer here replaces the file atomically, so a new inode
#: alone invalidates the entry, and an in-place rewrite that keeps the length
#: still moves ``ctime_ns`` (review round 1, R-3). Cached for the reason the
#: guardrail rule cache is (``guardrails/rules.py``): the connector constructs a
#: ``Store`` many times in one turn (~15 sites), and a parse per construction
#: would put config reading on the screening path to answer a question whose
#: answer changes only when the file does.
#:
#: AN EDIT NEEDS NO RESTART AND NO CODE CHANGE: the next construction stats the
#: file, the key changes and the ceilings are re-read, which is exactly what
#: ``/settings`` and ``lop config edit`` promise.
_SCREENING_BUDGET_CACHE: dict[tuple[int, ...], ScreeningBudget] = {}
_SCREENING_BUDGET_CACHE_MAX = 64

#: The clamp sets already warned about, so the line is emitted once per DISTINCT
#: correction rather than once per config-file version: a touch, a rewrite that
#: changes an unrelated key, or a process restart must not turn one real problem
#: into a warning per turn. Bounded like the cache above — a config can hold only
#: a handful of distinct corrections.
_SCREENING_BUDGET_CLAMPS_WARNED: set[tuple[tuple[str, int, int], ...]] = set()


def screening_budget_from_config(config_dir: Path) -> ScreeningBudget:
    """The LIVE rolling-hour screening ceilings this ``config_dir`` configures.

    WHY THE READ LIVES HERE and the parsing in ``team_bridge.settings``: that
    module is stdlib-only BY CONTRACT (the ``/settings`` registry stays off its
    import path, so tests import it cheaply) and the config reader is not. The
    per-field and per-nesting rules stay in one place (:class:`ScreeningBudget`);
    this function decides where the subtree is read from and what the read may
    log.

    THE READ MUST NOT MUTATE THE FILE (review round 1, S-1 / Q-2). The first
    version built a ``ConfigManager`` here, and its CONSTRUCTOR renames an
    unparseable ``config.yml`` to ``config.yml.bad.<stamp>`` and prints to
    stderr. That is right at startup and wrong from a receiver poll that can
    catch an editor's non-atomic save mid-write: the live config — and with it
    every setting, not just these four — would move aside from background work.
    The tree already ruled on this shape (:func:`local_operator.config
    .read_config_values`, ``cos_name``, ``client``), so the read goes through
    that reader: same parse, same memo, never writes, moves or reports.

    CLAMPED DOWN, NEVER UP, with one warning naming what is in force (review
    round 1, S-2 / Q-1). A hand edit that puts a tier above its parent is
    applied with that tier held down to the parent; the alternative — discarding
    the whole set and running the SHIPPED, larger one — turned the most likely
    tightening edit into a 10x RAISE behind a settings page still showing the
    tighter number. :meth:`ScreeningBudget.clamped` states the rule and returns
    what was held; the warning below names each key and its value in force.

    NEVER RAISES — a receiver that stopped on a mistyped number would stop
    screening altogether, strictly worse than screening at the shipped budget.
    An unreadable document therefore degrades to the shipped ceilings too, and
    the guard covers a non-``Path`` argument as well: the normalisation is
    INSIDE it (review round 1, S-7).
    """

    from local_operator.config import (
        CONFIG_FILE_NAME,
        config_file_key,
        read_config_values,
    )

    try:
        directory = Path(config_dir)
        key = config_file_key(directory / CONFIG_FILE_NAME)
        if key is None:
            # No config file at all (a first run, an isolated profile directory):
            # the shipped ceilings. Deliberately NOT cached — a file appearing on
            # the very next call must be seen.
            return ScreeningBudget()
        cached = _SCREENING_BUDGET_CACHE.get(key)
        if cached is not None:
            return cached
        values = read_config_values(directory)
        budget, clamped = (
            # Unreadable or torn right now: the shipped ceilings, which is what
            # an empty document answers too, so a mid-write read costs nothing.
            (ScreeningBudget(), ())
            if values is None
            else ScreeningBudget.read_from_document(values)
        )
    except Exception:  # noqa: BLE001 - the contract above is "never raises"
        return ScreeningBudget()
    if clamped:
        # ONE line per distinct correction: which key, what the file said, what
        # the receiver is doing instead, and the rule that forced the difference.
        signature = tuple((entry.leaf, entry.configured, entry.in_force) for entry in clamped)
        if signature not in _SCREENING_BUDGET_CLAMPS_WARNED:
            if len(_SCREENING_BUDGET_CLAMPS_WARNED) >= _SCREENING_BUDGET_CACHE_MAX:
                _SCREENING_BUDGET_CLAMPS_WARNED.clear()
            _SCREENING_BUDGET_CLAMPS_WARNED.add(signature)
            logger.warning(
                "team_bridge.screening: held the configured ceilings down to the "
                "ceilings they are carved out of (%s); in force: %d/%d/%d/%d",
                "; ".join(entry.describe() for entry in clamped),
                budget.account,
                budget.ambient,
                budget.unaddressed,
                budget.sender,
            )
    if len(_SCREENING_BUDGET_CACHE) >= _SCREENING_BUDGET_CACHE_MAX:
        _SCREENING_BUDGET_CACHE.clear()
    _SCREENING_BUDGET_CACHE[key] = budget
    return budget


class Store:
    """Transactional metadata access. Construct per operation, not long-lived."""

    def __init__(
        self, config_dir: Path, *, screening_budget: ScreeningBudget | None = None
    ) -> None:
        self._path = state_db_path(config_dir)
        # The LIVE ceilings, resolved once per construction. ``screening_budget``
        # is for a caller that already holds them (a test that wants a small,
        # fast window; a caller that reads config once for several stores); every
        # other construction gets the cached config read. The class attributes
        # below are the SHIPPED defaults, never the live value.
        self.screening_budget = (
            screening_budget
            if screening_budget is not None
            else screening_budget_from_config(config_dir)
        )

    @property
    def config_dir(self) -> Path:
        """The config directory THIS store was opened under.

        The named inverse of :func:`state_db_path` (NIT-3, PR #2378): the
        producer fence's fresh config read must self-evidently consult the
        SAME directory the store's state lives in — never a path spelled
        ``.parent.parent`` at the read site.
        """

        return self._path.parent.parent

    def _begin_write(self, conn: sqlite3.Connection) -> None:
        """Take the write lock BEFORE any read a generation fence depends on.

        Every mutating path runs its authority check and its writes inside ONE
        immediate transaction: a deferred read-then-write let another
        connection invalidate between the two (QA R2 H2-Q5/Q6), so a stale
        operation could still alter the new generation's rows. BEGIN IMMEDIATE
        serializes check+write; contention beyond the busy timeout is a typed
        refusal, never a silent retry."""

        if conn.in_transaction:
            # _init's fresh-schema stamp can leave an implicit DEFERRED
            # transaction open; it holds no user data (schema bootstrap only),
            # so committing it is safe and lets the authority check take the
            # write lock now rather than inheriting a deferred one.
            conn.commit()
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            raise StoreRefused("busy", str(error)) from error

    # -- connection / schema -------------------------------------------------

    def _inode_key(self) -> tuple[tuple[str, int, int] | None, bool]:
        """Return ``((realpath, st_dev, st_ino), st_size > 0)`` if the DB exists."""
        try:
            st = os.stat(self._path)
        except OSError:
            return None, False
        return (os.path.realpath(os.fspath(self._path)), st.st_dev, st.st_ino), st.st_size > 0

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        inode_key, non_empty = self._inode_key()
        if inode_key is not None and not non_empty:
            _verified_inode_discard(inode_key)
        wal_cached = inode_key is not None and non_empty and _verified_wal_get(inode_key)
        conn = sqlite3.connect(self._path, timeout=_BUSY_TIMEOUT_MS / 1000.0)
        try:
            try:
                conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
                if wal_cached:
                    # Touch the header page so corrupt/non-DB same-inode replacements
                    # still fail closed before yielding, without re-running WAL DDL.
                    conn.execute("PRAGMA schema_version").fetchone()
                else:
                    wal_row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
                    if wal_row is not None and str(wal_row[0]).lower() == "wal":
                        verified_key, verified_non_empty = self._inode_key()
                        if verified_key is not None and verified_non_empty:
                            _verified_wal_set(verified_key)
                conn.execute("PRAGMA synchronous = NORMAL")
                conn.execute("PRAGMA temp_store = MEMORY")
            except sqlite3.Error as error:
                if inode_key is not None:
                    _verified_inode_discard(inode_key)
                # A file that is not a database is NO AUTHORITY (fail-closed):
                # typed refusal, never a partial read or a fresh enrollment.
                raise StoreRefused("state_unreadable", str(error)) from error
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn
        finally:
            conn.close()

    def _init(self, conn: sqlite3.Connection) -> None:
        """Validate layout, then atomically remove legacy name-bearing keys.

        This runs on the store's existing write-capable entry points, never by
        mutating the operator's database from an external script. Read-only
        surfaces remain read-only. A v7 stamp certifies logical rows only: WAL,
        free pages, backups and transcripts are NOT claimed securely erased.
        """

        inode_key, non_empty = self._inode_key()
        if inode_key is not None and non_empty:
            cached = _verified_init_get(inode_key)
            if cached is not None:
                cached_schema_version, cached_indexes = cached
                if cached_indexes == _TRUST_LOOKUP_INDEXES:
                    try:
                        current_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                        if current_version == cached_schema_version and current_version > 0:
                            row = conn.execute(
                                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
                            ).fetchone()
                            if row is not None and row[0] == str(SCHEMA_VERSION):
                                return
                    except sqlite3.Error:
                        pass
                _verified_inode_discard(inode_key)

        self._init_layout(conn)
        version = conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()[0]
        if version == str(SCHEMA_VERSION):
            if self._ensure_trust_lookup_indexes(conn):
                verified_key, verified_non_empty = self._inode_key()
                if verified_key is not None and verified_non_empty:
                    schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                    if schema_version > 0:
                        _verified_wal_set(verified_key)
                        _verified_init_set(verified_key, schema_version, _TRUST_LOOKUP_INDEXES)
            return
        try:
            # Serialise the rekey and stamp. Existing legacy upgrades may
            # already hold the write transaction; never commit it underneath
            # them. HONEST LIMIT: `_ensure_body_reservations` runs
            # ``executescript``, which COMMITS the open transaction before its
            # own DDL, so a later stamp failure does not roll the table back.
            # What is guaranteed: a failed stamp leaves the store at the version
            # this open started from (v6 on the rekey path; v7 when a v7 store
            # crashed during the additive step), and the next open revalidates
            # the table and completes the stamp.
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            version = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()[0]
            if version == str(SCHEMA_VERSION):
                return  # another opener completed it before we got the lock
            if version != str(_LAYOUT_VERSION):
                raise StoreRefused("schema_unsupported", "unexpected ref migration source")
            self._migrate_conversation_ref_keys(conn)
            self._ensure_body_reservations(conn)
            conn.execute(
                "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'",
                (str(SCHEMA_VERSION),),
            )
        except sqlite3.Error as error:
            raise StoreRefused("state_unreadable", "conversation ref migration failed") from error
        if self._ensure_trust_lookup_indexes(conn):
            verified_key, verified_non_empty = self._inode_key()
            if verified_key is not None and verified_non_empty:
                schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                if schema_version > 0:
                    _verified_wal_set(verified_key)
                    _verified_init_set(verified_key, schema_version, _TRUST_LOOKUP_INDEXES)

    @staticmethod
    def _ensure_trust_lookup_indexes(conn: sqlite3.Connection) -> bool:
        """Create :data:`_TRUST_LOOKUP_INDEXES` on any store that lacks them.

        WHY HERE and not in the schema scripts: a store already stamped
        :data:`SCHEMA_VERSION` never re-runs those, so an index added there
        reaches fresh stores only, and the slow stores are the old ones. Every
        open path (fresh, migrated, current) ends in :meth:`_init`, so this is
        the single definition for all three, and it precedes the trust backfill,
        which makes the same lookups. An index changes no row and no column, so
        NO STAMP MOVES: an older ``lop`` sharing the file keeps opening it, and
        SQLite maintains the index for that build's writes too.

        Runs only after :meth:`_init_layout` validated the store, so core tables
        and every indexed column are known to exist; a damaged store has already
        refused with no DDL. Lazily created tables (``work_scope_decisions``,
        ``owner_releases``) are indexed here when already present and again in
        :meth:`_ensure_work_scope_tables` when first created. Steady state is
        one catalog read (or skipped on inode+schema_version memo hit) and no
        write lock.
        """

        rows = conn.execute(
            "SELECT type, name FROM sqlite_master WHERE type IN ('table', 'index')"
        ).fetchall()
        tables = {row[1] for row in rows if row[0] == "table"}
        present = {row[1] for row in rows if row[0] == "index"}
        for name, target in _TRUST_LOOKUP_INDEXES:
            if name in present:
                continue
            table_name = target.split("(", 1)[0].strip()
            if table_name not in tables:
                continue
            in_transaction = conn.in_transaction
            try:
                conn.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {target}")
            except sqlite3.OperationalError as error:
                if in_transaction:
                    # The fresh stamp or a migration is still uncommitted, and
                    # SQLite may have rolled it back with this statement.
                    raise StoreRefused("state_unreadable", "trust index DDL failed") from error
                # Another process holds the write lock, or the disk is full or
                # read-only. The index only makes answers faster, so an open
                # that worked before this build must not start refusing for want
                # of it; the next open tries again.
                logger.warning("team bridge index %s not created yet: %s", name, error)
                return False
        return True

    @staticmethod
    def _migrate_conversation_ref_keys(conn: sqlite3.Connection) -> None:
        """Rekey the two queues, preserving their owner and all non-key state.

        Only feed_refs.ref and screening_holds.message_id carry encoded
        conversation refs. Claims, attempts, receipts and ACKs use the bare
        message id; owner_key and sync cursors do not reference these keys.
        No other table or history is rewritten. Scan by rowid in bounded
        batches so updating indexed keys cannot skip the next legacy row.

        Each old seven-part key gets its own tagged SHA256 alias of its exact
        original UTF-8 spelling. Canonical rows stay canonical, and ALL old
        rows survive even when payloads match or their deadlines/reasons differ.
        The digest is name-derived operational identity, not anonymization or
        authority. A true target collision is refused atomically even when the
        payload matches: never collapse or replace a pending sibling.
        """

        for table, key_column in (
            ("feed_refs", "ref"),
            ("screening_holds", "message_id"),
        ):
            last_rowid: int | None = None
            while True:
                # SQLite allows explicitly assigned nonpositive rowids too.
                # The first page must not exclude those pending entries.
                where = "" if last_rowid is None else "WHERE rowid > ? "
                params = () if last_rowid is None else (last_rowid,)
                rows = conn.execute(
                    f"SELECT rowid AS migration_rowid, * FROM {table} "
                    f"{where}ORDER BY rowid LIMIT 128",
                    params,
                ).fetchall()
                if not rows:
                    break
                last_rowid = rows[-1]["migration_rowid"]
                for row in rows:
                    raw = row[key_column]
                    canonical = _contentless_delivery_key(raw)
                    if raw == canonical:
                        continue
                    other = conn.execute(
                        f"SELECT * FROM {table} WHERE owner_key = ? AND {key_column} = ?",
                        (row["owner_key"], canonical),
                    ).fetchone()
                    if other is not None:
                        raise StoreRefused(
                            "ref_migration_conflict", "conversation alias target already exists"
                        )
                    conn.execute(
                        f"UPDATE {table} SET {key_column} = ? WHERE rowid = ?",
                        (canonical, row["migration_rowid"]),
                    )

    @staticmethod
    def _validate_body_reservations(conn: sqlite3.Connection) -> None:
        """Refuse a table whose SHAPE cannot serve the claim protocol.

        Column NAMES are not enough: the CAS and the idempotent insert both
        depend on the composite PRIMARY KEY, so a column-complete table with
        the wrong key shape opened and stamped v8 happily, then failed at
        write time with a raw ``ON CONFLICT clause does not match any PRIMARY
        KEY or UNIQUE constraint`` (M1). Both the primary-key flags and a
        stray single-column UNIQUE are checked here.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(body_reservations)")}
        if not _BODY_RESERVATION_COLUMNS <= columns:
            raise StoreRefused(
                "schema_damaged",
                f"body_reservations lacks {sorted(_BODY_RESERVATION_COLUMNS - columns)}",
            )
        pk_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(body_reservations)") if row[5]
        }
        if pk_columns != {"owner_key", "conversation_id", "message_id"}:
            raise StoreRefused(
                "schema_damaged",
                f"body_reservations primary key is {sorted(pk_columns)}",
            )
        # A unique index may only be STRONGER than the primary key. The PK's
        # own autoindex has exactly the PK columns; anything narrower — a
        # single identity column, or UNIQUE(owner_key, conversation_id) — makes
        # a second legitimate row impossible and surfaces later as a raw
        # IntegrityError from a normal record call (M1 residual / M5). A unique
        # on a non-key column (body_sha256, state) is the same defect.
        required = {"owner_key", "conversation_id", "message_id"}
        for index in conn.execute("PRAGMA index_list(body_reservations)"):
            # PRAGMA index_list rows are (seq, name, unique, origin, partial):
            # the second flag is ORIGIN ("pk"/"u"/"c"), not uniqueness. Reading
            # the wrong slot made every index look unique and refused this
            # store's own non-unique eligibility index.
            if not index[2]:
                continue
            parts = {part[2] for part in conn.execute(f"PRAGMA index_info({index[1]})")}
            if not required <= parts:
                raise StoreRefused(
                    "schema_damaged",
                    f"body_reservations unique index {index[1]} covers {sorted(parts)}, "
                    "which cannot hold more than one row per message",
                )

    @staticmethod
    def _ensure_body_reservations(conn: sqlite3.Connection) -> None:
        """Create the reservation table additively, or validate a carrying one.

        ``IF NOT EXISTS`` keeps a store that already carries it untouched; an
        existing table is VALIDATED rather than silently accepted, because a
        half-built table is damage, not an upgrade. No row of any other table
        is read or written here.
        """

        existing = {row[1] for row in conn.execute("PRAGMA table_info(body_reservations)")}
        if existing:
            # A carrying table is VALIDATED BEFORE any DDL: the index statement
            # inside the script names `state`, so running it first raised a raw
            # sqlite3.OperationalError from a partial table instead of a typed
            # refusal (M1). A partial table is damage, never an upgrade.
            Store._validate_body_reservations(conn)
            return
        try:
            conn.executescript(_BODY_RESERVATIONS_SCHEMA)
        except sqlite3.Error as error:
            raise StoreRefused("state_unreadable", "body reservation DDL failed") from error

    def _init_layout(self, conn: sqlite3.Connection) -> None:
        """Validate BEFORE any DDL; refuse damage instead of repairing it.

        Order is the safety property (H3-Q4): read what the file IS, decide,
        and only then write. A stamped store missing required structures
        refuses loudly — never re-create a screening counter table empty,
        which would reset known spend to zero and fail open. Only a genuinely
        empty file gets the full schema; a known V2 (H2-era) store migrates
        ADDITIVELY, preserving every row; anything unknown refuses.
        """

        try:
            pre_existing = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            version = None
            if "schema_meta" in pre_existing:
                row = conn.execute(
                    "SELECT value FROM schema_meta WHERE key = 'schema_version'"
                ).fetchone()
                version = row["value"] if row is not None else None
        except sqlite3.Error as error:
            raise StoreRefused("state_unreadable", str(error)) from error

        if version is None:
            if pre_existing - {"schema_meta"}:
                raise StoreRefused(
                    "schema_unversioned",
                    "nonempty state.sqlite3 without a schema_version row; refusing authority",
                )
            try:
                conn.executescript(_SCHEMA)
                conn.executescript(_FLOORS_SCHEMA)
            except sqlite3.Error as error:
                raise StoreRefused("state_unreadable", str(error)) from error
            conn.executescript(_BODY_RESERVATIONS_SCHEMA)
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            return

        if version == "2":
            # Known H2-era layout: additive migration only. Every V2 table
            # must be present as V2 promised, then the screening tables are
            # added and the stamp advances. No existing row is touched, so
            # the H2 owner/generation/claims/ACK tuple/ref/state survive
            # byte-for-byte; a damaged V2 store refuses like a V3 one.
            missing = (_V3_TABLES - _V2_ADDED) - pre_existing
            if missing:
                raise StoreRefused("schema_damaged", f"v2 store missing {sorted(missing)}")
            try:
                conn.executescript(_SCREENING_SCHEMA)
                for _statement in _PRODUCER_DDL_STATEMENTS:
                    conn.execute(_statement)
                conn.executescript(_FLOORS_SCHEMA)
            except sqlite3.Error as error:
                raise StoreRefused("state_unreadable", str(error)) from error
            conn.execute(
                "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'",
                (str(_LAYOUT_VERSION),),
            )
            return

        if version == "3":
            # Known V3 (R4-era) layout: ADDITIVE upgrade only. Every V3 table
            # must be present exactly as V3 promised; the new schedule table
            # is created (IF NOT EXISTS, so an already-carrying store is
            # untouched) and the stamp advances. No existing row is touched —
            # receipts, policies, attempts and the H2 enrollment/claim/ACK
            # history survive byte-for-byte.
            missing = _V3_TABLES - pre_existing
            if missing:
                raise StoreRefused("schema_damaged", f"stamped-v3 store missing {sorted(missing)}")
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS screening_schedule ("
                    "owner_key TEXT PRIMARY KEY, last_sender TEXT, "
                    "lease_holder TEXT, lease_expires REAL)"
                )
                _ensure_producer_table(conn)
                conn.executescript(_FLOORS_SCHEMA)
            except sqlite3.Error as error:
                raise StoreRefused("state_unreadable", str(error)) from error
            conn.execute(
                "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'",
                (str(_LAYOUT_VERSION),),
            )
            return

        if version == "4":
            # Known V4 (R10-era) layout: ADDITIVE upgrade only — the
            # contentless accepted-text FLOORS table is created (IF NOT
            # EXISTS, so a carrying store is untouched) and the stamp
            # advances. Quotas, receipts, policies, attempts and the H2
            # enrollment/claim/ACK history survive byte-for-byte.
            missing = (_V3_TABLES | _V4_ADDED) - pre_existing
            if missing:
                raise StoreRefused("schema_damaged", f"stamped-v4 store missing {sorted(missing)}")
            schedule_columns = {r[1] for r in conn.execute("PRAGMA table_info(screening_schedule)")}
            if (
                not {"owner_key", "last_sender", "lease_holder", "lease_expires"}
                <= schedule_columns
            ):
                raise StoreRefused("schema_damaged", "screening_schedule lacks required columns")
            try:
                _ensure_producer_table(conn)
                conn.executescript(_FLOORS_SCHEMA)
            except sqlite3.Error as error:
                raise StoreRefused("state_unreadable", str(error)) from error
            conn.execute(
                "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'",
                (str(_LAYOUT_VERSION),),
            )
            return

        if version == "5":
            # S-11: the additive upgrade's validation, DDL and stamp must ride
            # ONE explicit transaction. ``with conn`` is a commit boundary,
            # NOT a begun transaction — without this BEGIN, per-statement DDL
            # can commit ahead of the stamp and a crash can leave a partial
            # v5-with-producer-table file. BEGIN IMMEDIATE here, BEFORE the
            # first validation read, closes that crash window; a mid-failure
            # rollback leaves the old schema, rows and version intact.
            if not conn.in_transaction:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                except sqlite3.Error as error:
                    raise StoreRefused("state_unreadable", str(error)) from error
            # KNOWN V5 (producer-era baseline): the ORIGINAL v5 floor is
            # validated FIRST (a v5 store never required the producer table),
            # then the additive migration adds it EMPTY (or validates an
            # already-present WIP table's full columns — never a silent
            # repair) and the stamp advances in the SAME transaction. Every
            # old enrollment/claim/ACK/quota/proof/text-floor row survives.
            missing = (_V3_TABLES | _V4_ADDED) - pre_existing
            if missing:
                raise StoreRefused("schema_damaged", f"stamped-v5 store missing {sorted(missing)}")
            for table, required in _V3_COLUMNS.items():
                columns = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
                if not required <= columns:
                    raise StoreRefused(
                        "schema_damaged", f"{table} lacks {sorted(required - columns)}"
                    )
            schedule_columns = {r[1] for r in conn.execute("PRAGMA table_info(screening_schedule)")}
            if (
                not {"owner_key", "last_sender", "lease_holder", "lease_expires"}
                <= schedule_columns
            ):
                raise StoreRefused("schema_damaged", "screening_schedule lacks required columns")
            floor_columns = {r[1] for r in conn.execute("PRAGMA table_info(text_floors)")}
            if not {"owner_key", "hub", "kind", "version", "sha256", "updated_at"} <= floor_columns:
                raise StoreRefused("schema_damaged", "text_floors lacks required columns")
            _ensure_producer_table(conn)
            conn.execute(
                "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'",
                (str(_LAYOUT_VERSION),),
            )
            return

        if version in (str(_LAYOUT_VERSION), "7", str(SCHEMA_VERSION)):
            # Stamped V5: VERIFY, never re-create. Missing tables or missing
            # binding/policy columns mean damage — refuse, no DDL at all.
            missing = (_V3_TABLES | _V4_ADDED) - pre_existing
            if missing:
                raise StoreRefused(
                    "schema_damaged", f"stamped-{version} store missing {sorted(missing)}"
                )
            for table, required in _V3_COLUMNS.items():
                columns = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
                if not required <= columns:
                    raise StoreRefused(
                        "schema_damaged", f"{table} lacks {sorted(required - columns)}"
                    )
            # Current-version integrity floor includes the V4 schedule table.
            schedule_columns = {r[1] for r in conn.execute("PRAGMA table_info(screening_schedule)")}
            if (
                not {"owner_key", "last_sender", "lease_holder", "lease_expires"}
                <= schedule_columns
            ):
                raise StoreRefused("schema_damaged", "screening_schedule lacks required columns")
            floor_columns = {r[1] for r in conn.execute("PRAGMA table_info(text_floors)")}
            if not {"owner_key", "hub", "kind", "version", "sha256", "updated_at"} <= floor_columns:
                raise StoreRefused("schema_damaged", "text_floors lacks required columns")
            if "screened_request_deliveries" not in pre_existing:
                raise StoreRefused(
                    "schema_damaged",
                    f"stamped-{version} store missing screened_request_deliveries",
                )
            producer_columns = {
                r[1] for r in conn.execute("PRAGMA table_info(screened_request_deliveries)")
            }
            if not _PRODUCER_COLUMNS <= producer_columns:
                missing = sorted(_PRODUCER_COLUMNS - producer_columns)
                raise StoreRefused(
                    "schema_damaged",
                    f"screened_request_deliveries lacks {missing}",
                )
            if version == str(_LAYOUT_VERSION):
                # A v6 store predates the reservation table by construction.
                # VERIFY the v6 floor and return: `_init` performs the name
                # rekey, then ensures the table and stamps v8 in one place.
                # Requiring v8 structure here made a genuine v6 store refuse as
                # "damaged" before it could ever be migrated (B1).
                return
            if version == "7":
                # V7 is fully verified above; the ONLY remaining step is
                # the additive reservation table (IF NOT EXISTS, so a
                # carrying store is untouched) plus the stamp, so a v7
                # store that crashed mid-upgrade simply retries.
                self._ensure_body_reservations(conn)
                conn.execute(
                    "UPDATE schema_meta SET value = ? WHERE key = 'schema_version'",
                    (str(SCHEMA_VERSION),),
                )
                return
            if "body_reservations" not in pre_existing:
                raise StoreRefused(
                    "schema_damaged",
                    f"stamped-{version} store missing body_reservations",
                )
            self._validate_body_reservations(conn)
            return

        raise StoreRefused(
            "schema_unsupported",
            f"state.sqlite3 schema {version!r} != {SCHEMA_VERSION}",
        )

    @staticmethod
    def _floor_key(owner: OwnerSnapshot) -> str:
        """The FLOOR version namespace: ACCOUNT + hub + kind (R11/3).

        Accepted text versions are global to the ACCOUNT's serving hub; the
        credential/tenant/endpoint/generation are authorization guards, not
        ways to reset them (a new organization must not accept an older
        served version the account already moved past). The consent RECEIPT
        stays exact-owner-specific.
        """

        return f"acct:{owner.account_id}"

    def _floor_row(self, conn: Any, owner: OwnerSnapshot, kind: str) -> tuple[str, str] | None:
        """Current floor value: account scope first, then the legacy
        owner-scoped row CONSERVATIVELY (known V5 metadata is reconciled, not
        erased; a carried legacy floor keeps authorising until advanced)."""

        row = conn.execute(
            "SELECT version, sha256 FROM text_floors WHERE owner_key = ? AND hub = ? AND kind = ?",
            (self._floor_key(owner), owner.canonical_base_url, kind),
        ).fetchone()
        if row is not None:
            return str(row["version"]), str(row["sha256"])
        legacy = conn.execute(
            "SELECT version, sha256 FROM text_floors WHERE owner_key = ? AND hub = ? AND kind = ?",
            (_owner_key(owner), owner.canonical_base_url, kind),
        ).fetchone()
        if legacy is not None:
            return str(legacy["version"]), str(legacy["sha256"])
        return None

    def advance_text_floors(self, owner: OwnerSnapshot, staged: list[tuple[str, str, str]]) -> None:
        """Advance accepted floors ATOMICALLY as one staged set (R11/3).

        ONE native transaction: live-owner/generation authorization, then for
        EVERY staged candidate re-read the CURRENT floor (account+hub+kind)
        and validate monotonic version + same-version immutable bytes. All
        floors advance ONLY when every candidate validates — a refused
        candidate (stale version, changed bytes, refused currency/raw origin
        upstream) leaves EVERY floor untouched, so nothing untrusted can be
        made durable. The compare and the write live INSIDE this transaction,
        not in a Python precheck a competing writer can invalidate.
        """

        from local_operator.team_bridge.client import version_number

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            resolved: list[tuple[str, str, str]] = []
            for kind, version, sha in staged:
                number = version_number(version)
                if number is None:
                    raise StoreRefused("policy_stale", f"{kind} version does not parse")
                prior = self._floor_row(conn, owner, kind)
                if prior is not None:
                    prior_number = version_number(prior[0])
                    if prior_number is None or number < prior_number:
                        raise StoreRefused("policy_stale", f"{kind} version moved backwards")
                    if number == prior_number and sha != prior[1]:
                        raise StoreRefused(
                            "policy_stale", f"{kind} bytes differ for an accepted version"
                        )
                resolved.append((kind, version, sha))
            for kind, version, sha in resolved:
                conn.execute(
                    "INSERT INTO text_floors (owner_key, hub, kind, version, sha256, updated_at) "
                    "VALUES (?,?,?,?,?,?) "
                    "ON CONFLICT(owner_key, hub, kind) DO UPDATE SET "
                    "version = excluded.version, sha256 = excluded.sha256, "
                    "updated_at = excluded.updated_at",
                    (
                        self._floor_key(owner),
                        owner.canonical_base_url,
                        kind,
                        version,
                        sha,
                        time.time(),
                    ),
                )

    def text_floor(self, owner: OwnerSnapshot, kind: str) -> tuple[str, str] | None:
        """The contentless accepted floor for one served-text kind.

        R10/C: the served guidance/consent texts are accepted through
        monotonic version + immutable bytes, and that floor must SURVIVE
        reads and restarts — a fresh in-memory accept set would forget it.
        Only version + digest are stored; never the text. Missing floors
        are None (the caller holds where no prior floor exists).
        """

        with self._connect() as conn:
            self._init(conn)
            return self._floor_row(conn, owner, kind)

    def set_text_floor(self, owner: OwnerSnapshot, kind: str, version: str, sha256: str) -> None:
        """Advance the contentless floor (same-version identical bytes is a
        no-op by construction). The database never sees served text."""

        self.advance_text_floors(owner, [(kind, version, sha256)])

    def owner_consent_receipt(self, owner: OwnerSnapshot) -> dict[str, str] | None:
        """The COMMITTED human consent receipt for the exact live owner.

        R9/Q3-2: this is the ONLY proof of acceptance — status
        ``consent.version``/``text`` are the CURRENT served shape, never an
        acceptance flag. Read from the existing enrollment columns under the
        native live/generation fence; missing, unreadable or stale rows
        return None (the caller holds — it never reconstructs consent from
        served text or auto-reconsents).
        """

        with self._connect() as conn:
            self._init(conn)
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            row = conn.execute(
                "SELECT consent_version, consent_ref FROM enrollments "
                "WHERE owner_key = ? AND enrollment_generation = ?",
                (_owner_key(owner), owner.enrollment_generation),
            ).fetchone()
            if row is None:
                return None
            version = row["consent_version"]
            ref = row["consent_ref"]
            if not isinstance(version, str) or not version:
                return None
            if not isinstance(ref, str) or not ref:
                return None
            return {"consent_version": version, "consent_ref": ref}

    def update_designated_session(self, owner: OwnerSnapshot, session_id: str | None) -> None:
        """Set or CLEAR the live owner's designated CoS session.

        WHY THIS EXISTS. The designation is the wake consent (§13.6), and the
        settings row that names it must keep working after enrollment: the
        default path commits the session once, and without this writer a later
        ``team_bridge.session`` edit (or clearing the row) never reached the
        native record — waking stayed frozen at the first commit and clearing
        the row did not withdraw consent (review round 2, M1). ``None`` (or an
        empty string) clears it, which is badge-only, never a fallback.

        THE FENCE. ``_require_live`` is the same exact owner/generation check
        every other mutation uses: a stale snapshot cannot rename another
        generation's wake destination. A cleared value is written as SQL NULL,
        so readers keep answering ``None`` for "no designation".
        """

        if session_id is not None:
            if not isinstance(session_id, str):
                raise StoreRefused("invalid_designation", "a designation is a string or None")
            session_id = session_id.strip() or None
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            conn.execute(
                "UPDATE enrollments SET designated_session = ? WHERE owner_key = ?",
                (session_id, _owner_key(owner)),
            )

    def designated_session_for(self, owner: OwnerSnapshot) -> str | None:
        """The designated CoS session id under the live-owner/generation fence.

        READ-ONLY accessor (H4) over the column H2's seam writes
        (``commit_enrollment(..., cos_session_id=...)``). The wake authority is
        the NATIVE enrollment record, never a generic settings preference: a
        preference with no committed enrollment reads ``None`` here, and a
        fenced or superseded generation reads ``None`` too, so a stale owner
        snapshot cannot name a wake destination. Empty/missing values are
        ``None`` (no destination — arrivals badge only, per §5.6).
        """

        with self._connect() as conn:
            self._init(conn)
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            row = conn.execute(
                "SELECT designated_session FROM enrollments "
                "WHERE owner_key = ? AND enrollment_generation = ?",
                (_owner_key(owner), owner.enrollment_generation),
            ).fetchone()
            if row is None:
                return None
            value = row["designated_session"]
            if not isinstance(value, str) or not value:
                return None
            return value

    def current_generation_is_live(self, owner: OwnerSnapshot) -> bool:
        """Public fence probe (R6/Q15): is THIS snapshot's enrollment
        generation still the live one? Used to pick the accurate typed hold
        (owner_changed vs retry_later) at renew/final fences."""
        with self._connect() as conn:
            self._init(conn)
            return self._live_generation(conn, owner) == owner.enrollment_generation

    def _live_generation(self, conn: sqlite3.Connection, owner: OwnerSnapshot) -> int | None:
        """The committed generation for this EXACT owner, or None."""

        row = conn.execute(
            "SELECT enrollment_generation FROM enrollments "
            "WHERE owner_key = ? AND credential_id = ? AND tenant_id = ? AND endpoint_id = ? "
            "AND state = 'committed'",
            (
                _owner_key(owner),
                owner.credential_id,
                owner.tenant_id,
                owner.endpoint_id,
            ),
        ).fetchone()
        return int(row["enrollment_generation"]) if row is not None else None

    def _require_live(self, conn: sqlite3.Connection, owner: OwnerSnapshot) -> None:
        live = self._live_generation(conn, owner)
        if live is None:
            raise StoreRefused("not_enrolled", "no committed enrollment for this exact owner")
        if live != owner.enrollment_generation:
            raise StoreRefused(
                "stale_generation",
                f"owner generation {owner.enrollment_generation} != live {live}",
            )

    # -- enrollment seam (H4 invokes; generic prefs never do) ----------------

    def active_owner(self, *, credential_id: int | None = None) -> OwnerSnapshot | None:
        """The committed owner, or None — never a fresh enrollment.

        A missing/corrupt/unsupported database reads as "no authority"; the
        caller must stop (the handoff's fail-closed law). ``credential_id``
        narrows to the EXACT pinned credential: a same-account re-login with a
        new credential row does not match until ``team_bridge.heal`` re-points
        the enrollment at it (provable same-account successor only; a login or
        the receiver's recheck triggers it). Anything it cannot prove still
        needs an explicit re-enrolment.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                query = "SELECT * FROM enrollments WHERE state = 'committed'" + (
                    " AND credential_id = ?" if credential_id is not None else ""
                )
                params = (credential_id,) if credential_id is not None else ()
                rows = conn.execute(query, params).fetchall()
                if len(rows) != 1:
                    # Zero rows is "not enrolled". MORE than one for a partial
                    # selector (the credential alone) is AMBIGUOUS: v1 commits
                    # one endpoint, but a future multi-namespace store must
                    # never be read through a guess — callers name the full
                    # namespace via resolve_owner instead (QA H2-Q5).
                    return None
                return _owner_from_row(rows[0])
        except StoreRefused:
            return None
        except sqlite3.Error:
            return None

    # -- READ-ONLY accessors (review R-1 / spec M-9) -------------------------
    #
    # WHY THESE EXIST APART FROM THE ONES ABOVE. Every reader above opens the
    # store through ``_connect`` (which ``mkdir``s the tree) and ``_init`` (full
    # DDL plus the additive migration). That is right for a writer and wrong for
    # a surface whose whole promise is that it only REPORTS state: a UI read must
    # not create the database it was asked about, because "this machine holds
    # nothing for you" and "a store we just made" are different facts, and the
    # second one is a write nobody asked for. Measured in review R-1: a GET with
    # nothing enrolled answered 409 and left a fresh ``team_bridge/state.sqlite3``
    # behind.
    #
    # So the readers below open an EXISTING file through SQLite's own read-only
    # URI — no mkdir, no DDL, no migration, no journal-mode pragma — and treat an
    # absent file as "nothing enrolled" rather than as something to create. A
    # file that exists but cannot be read is NOT authority: it refuses with
    # ``state_unreadable`` instead of being repaired, the same fail-closed law
    # ``_init`` follows.
    #
    # CONTRACT: the invariant they exist for is LOGICAL zero-write (spec M-10):
    # main-file bytes, schema version and rows unchanged, no new database created.
    # SQLite's own WAL side files are tolerated — a reader may need them, and they
    # are not this surface's write. That distinction is stated wherever the
    # contract is repeated (``content_proof_readonly``, the read route) rather
    # than summarised as "zero writes": the side files ARE filesystem changes,
    # and a claim a hash can contradict is worse than a narrower true one.

    _reader: sqlite3.Connection | None = None

    @classmethod
    @contextmanager
    def read_session(cls, config_dir: Path) -> Iterator["Store"]:
        """Share one read-only handle across a synchronous series of lookups.

        Always construct a private Store: no connection crosses requests or
        threads. No BEGIN: each completed SELECT still sees new commits on the
        next read, and no read lock is held while waiting for a signature.
        """
        store = cls(config_dir)
        with store._connect_readonly() as conn:
            store._reader = conn
            try:
                yield store
            finally:
                store._reader = None

    @contextmanager
    def _connect_readonly(self) -> Iterator[sqlite3.Connection | None]:
        """A read-only connection to an EXISTING store, or ``None`` when absent."""

        if self._reader is not None:
            yield self._reader
            return

        if not self._path.exists():
            # ``yield None``, not a bare ``return``: a contextmanager generator
            # that never yields raises instead of handing the caller its None.
            yield None
            return
        try:
            conn = sqlite3.connect(
                f"{self._path.absolute().as_uri()}?mode=ro",
                uri=True,
                timeout=_BUSY_TIMEOUT_MS / 1000.0,
            )
        except sqlite3.Error as error:
            raise StoreRefused("state_unreadable", str(error)) from error
        try:
            conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.row_factory = sqlite3.Row
            yield conn
        except sqlite3.Error as error:
            # Anything the CALLER's read hits is one fact to the surface: this
            # machine's store cannot be read. Never a partial answer.
            raise StoreRefused("state_unreadable", str(error)) from error
        finally:
            conn.close()

    def committed_owner_count(self) -> int:
        """How many committed enrollment rows exist (0 or 1 in a healthy store).

        WHY THIS EXISTS. ``active_owner()`` answers ``None`` for BOTH zero rows
        and an ambiguous store (two or more), and a writer cannot tell a fresh
        machine from a corrupted one from that answer. The explicit settings
        enable's local commit must refuse to ADD a row to an ambiguous store
        rather than guessing — a write path is exactly where "None means fresh"
        would turn ambiguity into a second owner.
        """

        with self._connect() as conn:
            self._init(conn)
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM enrollments WHERE state = 'committed'"
            ).fetchone()
            return int(row["n"]) if row is not None else 0

    def active_owner_readonly(self) -> OwnerSnapshot | None:
        """The committed owner WITHOUT creating or migrating the store (R-1).

        The same rule as :meth:`active_owner` — exactly one committed row, else
        None — over a read-only connection, so an absent file reads as
        "not enrolled" and, crucially, stays absent.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return None
            rows = conn.execute("SELECT * FROM enrollments WHERE state = 'committed'").fetchall()
            if len(rows) != 1:
                return None
            return _owner_from_row(rows[0])

    def owner_consent_receipt_readonly(self, owner: OwnerSnapshot) -> dict[str, str] | None:
        """The consent receipt for the EXACT live owner, read-only (R-1).

        The same fence and the same columns as :meth:`owner_consent_receipt`:
        the native live-owner/generation check, then the accepted version/ref.
        An absent store, a fenced owner or a half-written receipt is None.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return None
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            row = conn.execute(
                "SELECT consent_version, consent_ref FROM enrollments "
                "WHERE owner_key = ? AND enrollment_generation = ?",
                (_owner_key(owner), owner.enrollment_generation),
            ).fetchone()
            if row is None:
                return None
            version = row["consent_version"]
            ref = row["consent_ref"]
            if not isinstance(version, str) or not version:
                return None
            if not isinstance(ref, str) or not ref:
                return None
            return {"consent_version": version, "consent_ref": ref}

    def hold_count_readonly(self, owner: OwnerSnapshot, hold_code: str) -> int:
        """How many messages for this live owner wait under ``hold_code`` (read-only).

        A COUNT, never ids or content: the desktop status read uses it to tell
        the owner that Team Bridge messages are waiting for them to send their
        chief of staff a message (F8). Conversation (encoded-ref) and pair (bare pair id)
        holds both count; the screener's bare ``bcmsg_`` duplicates are
        excluded, so one message counts once. Fenced, absent or damaged reads
        answer 0.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return 0
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return 0
            # Conversation holds live under their encoded ref; PAIR holds under
            # the bare pair message id (review R1-3). The only rows excluded are
            # the screener's bare ``bcmsg_`` duplicates of a conversation hold,
            # which the loop retires — counting them would double one message.
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM screening_holds "
                "WHERE owner_key = ? AND hold_code = ? AND message_id NOT LIKE 'bcmsg\\_%' "
                "ESCAPE '\\'",
                (_owner_key(owner), hold_code),
            ).fetchone()
            return int(row["n"]) if row is not None else 0

    def screening_status_readonly(
        self, owner: OwnerSnapshot, *, now: float | None = None
    ) -> dict[str, Any] | None:
        """Held / breaker / rejected screening counts for this live owner (read-only).

        WHY THIS EXISTS. When screening parks a message (a hold) or moderates
        it ``reject``, the owner previously saw only silence: 46 messages sat in
        ``screening_holds`` for up to 90 minutes and four rejections left no
        signal anywhere. ``lop team-bridge receiver status`` and the desktop
        status read both render this one answer.

        CONTENT LAW. Counts, closed codes, categories, ages and timestamps
        only — never a body, a model reply, a reason or a sender label. The
        query selects no other column; hold codes and failure classes pass
        only through closed whitelists (``other`` otherwise) and categories
        only through the closed screening vocabulary (``unknown``). Read-only
        over an EXISTING store; never creates, migrates or writes.

        COUNTING. Every ``screening_holds`` row is a live durable retry, so
        every row counts (PR #3189 review M1). Rows are normalised by
        :func:`screening_hold_message_id` and counted once per bare message
        id; when one message has rows in both shapes the composite (canonical)
        row's code wins. A held message that ALREADY has a receipt was
        screened and admitted but not delivered (``delivery_failed``,
        ``bridge_off``, ``phase_refused``, a reservation failure, ...): it is
        reported in its own ``after_screening`` bucket rather than hidden.
        The ``deliveries`` table does not prove delivery for a conversation
        message (it carries pair deliveries only), so a hold is never
        discounted against it; a hold whose message was in fact delivered is
        retired by the loop's next re-drive. ``failure_class`` is read only
        when that column exists (a sibling change adds it); absent, the
        dominant class is ``None``.

        DAMAGED ROWS (review m2) are read defensively: a non-numeric
        ``created_at`` still counts the message but gives it no age, and a
        category that is not a string is ignored. Nothing here raises past
        :func:`read_screening_status`.

        ``None`` for an absent store or a fenced owner. Unreadable raises
        :class:`StoreRefused` like every ``_connect_readonly`` caller.
        """

        from local_operator.team_bridge.screening import HOLD_CODES

        known_codes = frozenset(HOLD_CODES) | _DELIVERY_HOLD_CODES
        at = time.time() if now is None else float(now)
        with self._connect_readonly() as conn:
            if conn is None:
                return None
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            key = _owner_key(owner)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_holds)")}
            failure_column = ", failure_class" if "failure_class" in columns else ""
            holds = conn.execute(
                f"SELECT message_id, hold_code, created_at{failure_column} "
                "FROM screening_holds WHERE owner_key = ?",
                (key,),
            ).fetchall()

            # Compute held bare message IDs FIRST so we never scan the entire
            # ``screening_receipts`` table when no messages are held, and when
            # holds exist we hit PRIMARY KEY (owner_key, message_id) for ONLY
            # those held bare IDs instead of loading every historical receipt.
            # One entry per bare message id: (canonical?, code, oldest created_at, class).
            held: dict[str, tuple[bool, str, float | None, str | None]] = {}
            for row in holds:
                stored = str(row["message_id"])
                bare = screening_hold_message_id(stored)
                canonical = bare != stored
                code = _status_hold_code(row["hold_code"], known_codes)
                created = _status_timestamp(row["created_at"])
                raw_class = row["failure_class"] if failure_column else None
                failure = _status_failure_class(raw_class) if raw_class is not None else None
                prior = held.get(bare)
                if prior is not None:
                    ages = [value for value in (created, prior[2]) if value is not None]
                    created = min(ages) if ages else None
                    if prior[0] and not canonical:
                        code, canonical = prior[1], True
                    failure = failure if failure is not None else prior[3]
                held[bare] = (canonical, code, created, failure)

            receipted: set[str] = set()
            if held:
                bare_ids = list(held)
                for start in range(0, len(bare_ids), 500):
                    chunk = bare_ids[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    receipted.update(
                        str(row["message_id"])
                        for row in conn.execute(
                            "SELECT message_id FROM screening_receipts "
                            f"WHERE owner_key = ? AND message_id IN ({placeholders})",
                            (key, *chunk),
                        )
                    )
            rejects = conn.execute(
                "SELECT categories FROM screening_receipts "
                "WHERE owner_key = ? AND verdict = 'reject' AND created_at >= ?",
                (key, at - SCREENING_REJECT_WINDOW_S),
            ).fetchall()
            breaker = conn.execute(
                "SELECT failures, open_until FROM screening_breaker WHERE account_scope = ?",
                (self._account_scope(owner),),
            ).fetchone()

        by_code: dict[str, int] = {}
        after_by_code: dict[str, int] = {}
        classes: dict[str, int] = {}
        for bare, (_canonical, code, _created, failure) in held.items():
            by_code[code] = by_code.get(code, 0) + 1
            if bare in receipted:
                after_by_code[code] = after_by_code.get(code, 0) + 1
            if failure is not None:
                classes[failure] = classes.get(failure, 0) + 1
        oldest = min((entry[2] for entry in held.values() if entry[2] is not None), default=None)
        # Highest count wins; a tie resolves alphabetically so the answer is stable.
        dominant = min(classes, key=lambda name: (-classes[name], name)) if classes else None

        by_category: dict[str, int] = {}
        for row in rejects:
            try:
                decoded = json.loads(row["categories"])
            except (TypeError, ValueError):
                decoded = None
            names = (
                [name for name in decoded if isinstance(name, str)]
                if isinstance(decoded, list)
                else []
            )
            for name in names or ["unknown"]:
                category = name if name in _CLOSED_CATEGORIES else "unknown"
                by_category[category] = by_category.get(category, 0) + 1

        failures = 0
        open_until = 0.0
        if breaker is not None:
            failures = int(_status_timestamp(breaker["failures"]) or 0)
            open_until = _status_timestamp(breaker["open_until"]) or 0.0

        def _ranked(counts: dict[str, int]) -> dict[str, int]:
            return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

        return {
            "held": {
                "count": len(held),
                "by_code": _ranked(by_code),
                "oldest_age_s": max(0.0, at - oldest) if oldest is not None else None,
                "dominant_failure_class": dominant,
                # Held AFTER an admitting receipt: screened, not yet delivered.
                # A subset of ``count``/``by_code``, never in addition to them.
                "after_screening": {
                    "count": sum(after_by_code.values()),
                    "by_code": _ranked(after_by_code),
                },
            },
            "breaker": {
                "state": "open" if open_until > at else "closed",
                "failures": failures,
                "open_until": open_until if open_until > 0 else None,
            },
            "rejected_24h": {
                "count": len(rejects),
                "by_category": _ranked(by_category),
            },
        }

    def hold_states_readonly(
        self, owner: OwnerSnapshot, message_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        """Which of ``message_ids`` are held here, as a coarse class and a start time.

        WHY THIS EXISTS. A history row for a message this endpoint never admitted
        reads ``body: null``, which an agent took for a blank message. The tool
        explains the null (``body_state``); a HELD message is the one case this
        machine can say more about, and only this table knows it.

        CONTENT LAW. Answers ``bare id -> {"hold_class", "created_at"}`` and
        nothing else: the raw hold code, retry time, failure class and anything
        else on the row stay here (:func:`delivery_hold_class` collapses the code
        exactly as the delivery-state publisher does). It never reads
        ``screening_receipts``; the one reject fact an agent may see, a bare
        ``rejected`` with no category, is :meth:`reject_states_readonly`'s
        separate answer. Read-only over an EXISTING store, under the same live-owner
        fence as :meth:`screening_status_readonly`; an absent store or a fenced
        owner answers ``{}``.

        KEYS. One SELECT, each row mapped through :func:`screening_hold_message_id`
        so the bare and composite spellings of a message both match; the earliest
        ``created_at`` wins when a message has both. A damaged ``created_at``
        (non-numeric, non-finite) still reports the hold, with the other row's
        time or ``None``.
        """

        wanted = {value for value in message_ids if isinstance(value, str)}
        if not wanted:
            return {}
        with self._connect_readonly() as conn:
            if conn is None:
                return {}
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return {}
            rows = conn.execute(
                "SELECT message_id, hold_code, created_at FROM screening_holds "
                "WHERE owner_key = ?",
                (_owner_key(owner),),
            ).fetchall()
        held: dict[str, dict[str, Any]] = {}
        for row in rows:
            bare = screening_hold_message_id(str(row["message_id"]))
            if bare not in wanted:
                continue
            created = _status_timestamp(row["created_at"])
            prior = held.get(bare)
            if prior is None:
                held[bare] = {
                    "hold_class": delivery_hold_class(row["hold_code"]),
                    "created_at": created,
                }
            elif created is not None and (
                prior["created_at"] is None or created < prior["created_at"]
            ):
                prior["created_at"] = created
                prior["hold_class"] = delivery_hold_class(row["hold_code"])
        return held

    def reject_states_readonly(
        self, owner: OwnerSnapshot, message_ids: Sequence[str], conversation_id: str
    ) -> set[str]:
        """Which of ``message_ids`` THIS machine's screener rejected in ``conversation_id``.

        WHY (operator report 2026-12-18). The hub never projects ``rejected`` to
        the recipient endpoint, so a message the owner's screening refused read
        ``not_admitted`` exactly like one that never arrived, and the chief of
        staff told its owner twice that a refused message "never arrived". The
        operator authorized (2026-12-18) deriving the bare ``rejected`` state
        locally; this is that one fact.

        TEAMMATES ONLY (review round 1, MINOR-2). A message counts only when it
        was recorded as a TEAMMATE's reject (``screening_teammate_rejects``,
        for this ``conversation_id``): an external, cross-tenant or integration
        sender's reject stays ``not_admitted``. Otherwise the chief of staff
        could tell an outside prober whether a message got through, undoing
        the hub's anti-oracle clamp. A teammate row is kept seven days
        (:data:`TEAMMATE_REJECT_RETENTION_S`); past that the row reads
        ``not_admitted`` again.

        CONTENT LAW. Answers bare message ids and nothing else: never the
        categories, the verdict reason, the template or the time. A message is
        counted only when its CURRENT receipt is a reject, that receipt names
        this ``conversation_id`` (a reject elsewhere never matches), it is not
        the owner's own Discard (``OWNER_RELEASE_SHA256``: a person's decision,
        not screening's), and no hold row stands for it (a releasable reject
        still waiting for the owner is ``held``, not refused). Read-only over
        an EXISTING store under the live-owner fence; an absent store, a fenced
        owner, a store whose receipts predate ``conversation_id`` or one with
        no teammate-reject table answers an empty set, so the row stays
        ``not_admitted``.
        """

        wanted = {value for value in message_ids if isinstance(value, str) and value}
        if not wanted or not isinstance(conversation_id, str) or not conversation_id:
            return set()
        with self._connect_readonly() as conn:
            if conn is None:
                return set()
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return set()
            columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_receipts)")}
            if "conversation_id" not in columns:
                return set()
            key = _owner_key(owner)
            ordered = sorted(wanted)
            rejected: set[str] = set()
            for start in range(0, len(ordered), 500):
                chunk = ordered[start : start + 500]
                try:
                    rows = conn.execute(
                        "SELECT r.message_id FROM screening_receipts r WHERE r.owner_key = ? "
                        "AND r.verdict = 'reject' AND r.conversation_id = ? "
                        "AND r.template_sha256 != ? "
                        f"AND r.message_id IN ({','.join('?' * len(chunk))}) "
                        "AND EXISTS (SELECT 1 FROM screening_teammate_rejects t "
                        "WHERE t.owner_key = r.owner_key AND t.message_id = r.message_id "
                        "AND t.conversation_id = r.conversation_id)",
                        (key, conversation_id, _owner_release_sha256(), *chunk),
                    ).fetchall()
                except sqlite3.OperationalError:
                    return set()  # no teammate reject was ever recorded here
                rejected.update(str(row["message_id"]) for row in rows)
            if not rejected:
                return set()
            held = {
                screening_hold_message_id(str(row["message_id"]))
                for row in conn.execute(
                    "SELECT message_id FROM screening_holds WHERE owner_key = ?", (key,)
                )
            }
        return rejected - held

    # -- teammate rejects (operator report 2026-12-18) -----------------------

    def latest_teammate_reject_burst(
        self, owner: OwnerSnapshot, sender_account_id: str, conversation_id: str
    ) -> int:
        """The newest burst number recorded for this sender in this conversation, else 0."""

        with self._connect_readonly() as conn:
            if conn is None:
                return 0
            try:
                row = conn.execute(
                    "SELECT MAX(burst) AS burst FROM screening_teammate_rejects "
                    "WHERE owner_key = ? AND sender_account_id = ? AND conversation_id = ?",
                    (_owner_key(owner), sender_account_id, conversation_id),
                ).fetchone()
            except sqlite3.OperationalError:
                return 0  # the table predates this build: no burst yet
        return int(row["burst"] or 0) if row is not None else 0

    def record_teammate_reject(
        self,
        owner: OwnerSnapshot,
        *,
        message_id: str,
        conversation_id: str,
        conversation_name: str,
        sender_account_id: str,
        sender_kind: str,
        sender_name: str,
        refusal_class: str | None,
        burst: int,
        now: float,
        resend_to_name: str = "",
    ) -> int | None:
        """Record one teammate reject; answer its burst's size, or ``None`` for a repeat.

        ``resend_to_name`` is the display name of the PERSON to ask to send it
        directly: the sender for a human, the member behind it for an agent
        (``""`` when the directory did not name them).

        Keyed on owner + message id: a redelivered reject of the same message
        (a retried drain, a second connector) answers ``None`` and counts once.
        Rows past :data:`TEAMMATE_REJECT_RETENTION_S` are pruned in the same
        write. A fenced owner records nothing (``None``).
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            _ensure_teammate_reject_table(conn)
            key = _owner_key(owner)
            conn.execute(
                "DELETE FROM screening_teammate_rejects WHERE rejected_at < ?",
                (float(now) - TEAMMATE_REJECT_RETENTION_S,),
            )
            inserted = conn.execute(
                "INSERT OR IGNORE INTO screening_teammate_rejects (owner_key, message_id, "
                "conversation_id, conversation_name, sender_account_id, sender_kind, "
                "sender_name, refusal_class, rejected_at, burst, resend_to_name) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    message_id,
                    conversation_id,
                    conversation_name,
                    sender_account_id,
                    sender_kind,
                    sender_name,
                    refusal_class,
                    float(now),
                    int(burst),
                    resend_to_name,
                ),
            ).rowcount
            if inserted != 1:
                return None
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM screening_teammate_rejects WHERE owner_key = ? "
                "AND sender_account_id = ? AND conversation_id = ? AND burst = ?",
                (key, sender_account_id, conversation_id, int(burst)),
            ).fetchone()
            return int(row["n"])

    def mark_teammate_reject_burst_notified(
        self,
        owner: OwnerSnapshot,
        sender_account_id: str,
        conversation_id: str,
        burst: int,
        *,
        now: float,
    ) -> None:
        """Stamp every row of one burst as carried by its own inbox item."""

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            _ensure_teammate_reject_table(conn)
            conn.execute(
                "UPDATE screening_teammate_rejects SET notified_at = COALESCE(notified_at, ?) "
                "WHERE owner_key = ? AND sender_account_id = ? AND conversation_id = ? "
                "AND burst = ?",
                (float(now), _owner_key(owner), sender_account_id, conversation_id, int(burst)),
            )

    def unnotified_teammate_rejects(self, owner: OwnerSnapshot, *, since: float = 0.0) -> int:
        """How many kept rejects since ``since`` no per-burst item carries.

        The overflow item's count: ``since`` is its generation's opening time,
        so a new "more" item never re-counts what a dismissed one carried.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return 0
            try:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM screening_teammate_rejects "
                    "WHERE owner_key = ? AND notified_at IS NULL AND rejected_at >= ?",
                    (_owner_key(owner), float(since)),
                ).fetchone()
            except sqlite3.OperationalError:
                return 0
        return int(row["n"]) if row is not None else 0

    def teammate_rejects_readonly(
        self, owner: OwnerSnapshot, *, since: float | None = None, now: float | None = None
    ) -> list[dict[str, Any]]:
        """The kept teammate rejects, newest first: what the list surfaces print.

        Read-only over an EXISTING store, under the live-owner fence (a fenced
        owner or an absent store or table answers ``[]``). Rows past the
        retention horizon are filtered here too, so a store nobody wrote to
        since never shows a stale row. ``resend_to_account_id`` is the
        sender's ACCOUNT: an agent sender's account is its member's
        (:func:`is_owner_principal`'s premise), so the person to ask to send it
        directly is that account as a human, whoever relayed it.
        ``resend_to_name`` is that person's display name (``""`` if unknown).
        """

        at = time.time() if now is None else float(now)
        floor = at - TEAMMATE_REJECT_RETENTION_S
        if since is not None:
            floor = max(floor, float(since))
        with self._connect_readonly() as conn:
            if conn is None:
                return []
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return []
            try:
                rows = conn.execute(
                    "SELECT message_id, conversation_id, conversation_name, sender_account_id, "
                    "sender_kind, sender_name, refusal_class, rejected_at, notified_at, "
                    "resend_to_name FROM screening_teammate_rejects "
                    "WHERE owner_key = ? AND rejected_at >= ? "
                    "ORDER BY rejected_at DESC, message_id",
                    (_owner_key(owner), floor),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [
            {
                "message_id": str(row["message_id"]),
                "conversation_id": str(row["conversation_id"]),
                "conversation_name": str(row["conversation_name"] or ""),
                "sender_account_id": str(row["sender_account_id"]),
                "sender_kind": str(row["sender_kind"]),
                "sender_name": str(row["sender_name"] or ""),
                "refusal_class": row["refusal_class"],
                "rejected_at": float(row["rejected_at"]),
                "notified": row["notified_at"] is not None,
                "resend_to_account_id": str(row["sender_account_id"]),
                "resend_to_name": str(row["resend_to_name"] or ""),
            }
            for row in rows
        ]

    def receiver_state_readonly(
        self, owner: OwnerSnapshot, message_ids: Sequence[str] = ()
    ) -> dict[str, Any] | None:
        """This machine's receiver state, or ``None`` when the store cannot answer.

        WHY THIS EXISTS. A null ``body`` is usually just LATE: the receiver runs
        only while the host is awake, so a lid-closed Mac admits bodies minutes
        or hours after the sender posted them. ``body_state`` carries the delay
        fact (``delay: transient``), and this is its one number — how long since
        the receiver was last active — so a reader can tell a sleeping machine
        from a content hold without being shown a code or a body.

        WHAT MAKES A DELAY TRUE. ``pending_admission`` is the subset of
        ``message_ids`` this machine holds a NON-TERMINAL ``body_reservations``
        row for (``pending``/``claimed``). A reservation exists only for a
        message the screener already ADMITTED, so it is positive evidence that
        the body is in flight HERE — the one fact a hold-less row may rest
        ``delay`` on. It never reads ``screening_receipts``: a reject is not
        derivable from this machine's point of view without disclosing
        moderation detail, so that stays unknowable here by design.

        THE THREE ANSWERS ARE DIFFERENT. ``None`` means this machine cannot say:
        no store yet, or a fenced/damaged one. A dict means it CAN, and
        ``last_active_at`` is ``None`` when no row exists yet (a fresh install
        that has not screened anything). Telling those apart is the point: a
        delay fact derived from a store that never answered would promise a
        retry this machine cannot make (the ``empty_reply`` lesson).

        NO HEARTBEAT EXISTS, and this adds none. The two rows that already mark a
        receiver doing its job are the newest screening attempt and the newest
        body reservation; the later of the two is the answer — TRAFFIC, not
        liveness, so a quiet channel reads old without meaning asleep.
        Read-only over an EXISTING store, under the same live-owner fence as
        :meth:`hold_states_readonly`.
        """

        wanted = sorted({value for value in message_ids if isinstance(value, str)})
        with self._connect_readonly() as conn:
            if conn is None:
                return None
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            try:
                screened = conn.execute(
                    "SELECT MAX(at) FROM screening_attempts WHERE owner_key = ?",
                    (_owner_key(owner),),
                ).fetchone()[0]
                reserved = conn.execute(
                    "SELECT MAX(updated_at) FROM body_reservations WHERE owner_key = ?",
                    (_owner_key(owner),),
                ).fetchone()[0]
                pending: set[str] = set()
                # Chunked: a page can carry more ids than SQLite takes binds for,
                # and this read must never fail a history page.
                for start in range(0, len(wanted), 400):
                    chunk = wanted[start : start + 400]
                    rows = conn.execute(
                        "SELECT DISTINCT message_id FROM body_reservations "
                        "WHERE owner_key = ? AND state IN ('pending', 'claimed') "
                        f"AND message_id IN ({','.join('?' * len(chunk))})",
                        (_owner_key(owner), *chunk),
                    ).fetchall()
                    pending.update(str(row[0]) for row in rows)
            except sqlite3.Error:
                return None
        newest = max(
            (
                value
                for value in (_status_timestamp(screened), _status_timestamp(reserved))
                if value is not None
            ),
            default=None,
        )
        return {"last_active_at": newest, "pending_admission": frozenset(pending)}

    def long_holds_readonly(
        self, owner: OwnerSnapshot, *, older_than_s: float, now: float | None = None
    ) -> dict[str, Any]:
        """How many CONVERSATION messages have been held longer than ``older_than_s``.

        WHY THIS EXISTS. A held message is silent to the person it is for; the
        long-hold alert (``hold_alert.py``) tells the owner once the oldest has
        waited past their threshold. Answers
        ``{"count"}`` and nothing else — no id, no code, no sender, no age (the
        alert's content must move only when the count does).

        WHAT COUNTS. Only conversation messages: the stored key is the composite
        feed ref of a ``bcmsg_`` id, or the bare ``bcmsg_`` id (the screener's own
        spelling). Pair ids (``bmsg_``) are not conversation messages. The two
        owner-action waits — ``open_chief_of_staff`` and ``bridge_off`` — are
        excluded because they have notices of their own and are not screening
        delay. A message counts ONCE across its spellings, by its earliest
        ``created_at``; a damaged ``created_at`` cell is skipped (an unknown age
        is not evidence of an old hold).

        Read-only over an EXISTING store under the live-owner fence, like
        :meth:`screening_status_readonly`: an absent store or fenced owner answers
        zero. ``now`` defaults to the wall clock.
        """

        from local_operator.team_bridge import hold_release as _hr
        from local_operator.team_bridge.engagement import HOLD_OPEN_CHIEF_OF_STAFF
        from local_operator.team_bridge.types import is_conversation_message_id

        empty: dict[str, Any] = {"count": 0}
        now_v = time.time() if now is None else float(now)
        cutoff = now_v - float(older_than_s)
        # A review hold with a decision row counts only once it is at least a
        # DAY old (or older than the owner's own threshold, if that is longer):
        # the operator's 2026-11-10
        # rule was "at most one daily rollup" for review holds, so a model_hold
        # flood does not move this count (and re-revision the alert) every few
        # minutes, while a review hold nobody has acted on still surfaces.
        #
        # QUANTIZED to a UTC day boundary (agent review m1 on #4249): a plain
        # 24 h age floor still moved the count once per held message, a day
        # after the flood, at the cadence it arrived. Holds created before the
        # start of YESTERDAY all enter together at midnight, so review holds
        # move this count (and revise the alert) at most once a day.
        day = _REVIEW_ROLLUP_AFTER_S
        review_cutoff = min(cutoff, math.floor((now_v - day) / day) * day)
        with self._connect_readonly() as conn:
            if conn is None:
                return empty
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return empty
            rows = conn.execute(
                "SELECT message_id, hold_code, created_at FROM screening_holds "
                "WHERE owner_key = ?",
                (_owner_key(owner),),
            ).fetchall()
            # B4b DESIGN §2.4: a work-scope hold has its OWN per-message notice,
            # so it leaves this count ONLY once that notice was actually
            # recorded (``notified_at``). A refused notice keeps it here, so no
            # held message can be invisible to both alerts.
            #
            # A REVIEW hold (``hold_release.REVIEW_HOLD_CODES``) STAYS in this
            # count (holds triage 2026-11-18, finding b), reversing the
            # 2026-11-10 exclusion. That exclusion assumed the decision row was
            # already visible as a Deliver/Discard item in a desktop holds list,
            # but no such list ships (the owner-audit view has no holds tab), and
            # a review hold gets no per-message notice either
            # (``hold_release`` then noticed only the work-scope class; a
            # person's review hold now gets one, an agent's stays badge-only,
            # and the count here is the net under both). Excluded
            # here, nine review holds sat for up to 18 days invisible to every
            # alert. The re-banner concern that drove the exclusion is bounded by
            # this rollup's own contract: it moves only when the COUNT of holds
            # older than ``older_than_s`` moves (and see ``review_cutoff``).
            #
            # ``notified_at`` exempts ONLY a work-scope hold. A review hold's
            # ``notified_at`` is the legacy per-message notice of 2026-11-09,
            # which ``hold_release.retire_review_notices`` has since DISMISSED
            # (setting ``cleared_at``, leaving ``notified_at``): measured on the
            # operator's store, the four oldest holds (11.6-18 days) carried it
            # and so stayed invisible even with the code exclusion removed.
            try:
                noticed = {
                    str(r["message_id"])
                    for r in conn.execute(
                        "SELECT message_id FROM work_scope_decisions WHERE owner_key = ? "
                        "AND notified_at IS NOT NULL AND hold_code = ?",
                        (_owner_key(owner), _hr.WORK_SCOPE_HOLD),
                    ).fetchall()
                }
                review_codes = sorted(_hr.REVIEW_HOLD_CODES)
                reviewed = {
                    str(r["message_id"])
                    for r in conn.execute(
                        "SELECT message_id FROM work_scope_decisions WHERE owner_key = ? "
                        "AND hold_code IN ({})".format(",".join("?" * len(review_codes))),
                        (_owner_key(owner), *review_codes),
                    ).fetchall()
                }
            except sqlite3.OperationalError:
                noticed = set()  # a store that predates B4b has no such notice
                reviewed = set()
            # PERSON-CLASS review holds (``hold_release.person_notice_class``: a
            # human sender's review hold) are the one review class with a
            # per-message notice of its own, so they follow the work-scope
            # contract above: a RECORDED notice leaves this count, and a hold
            # whose notice was refused, unrecorded, over the cap or overflowed
            # keeps ``notified_at`` NULL and counts at the owner's NORMAL
            # threshold, not the daily rollup. Its own ``try``: a store that has
            # not written since the upgrade has no ``sender_kind`` column (the
            # ALTER runs only on write paths), and folding this into the query
            # above would empty ``reviewed`` too and drop EVERY review hold to
            # the normal threshold in one burst. On error every row is non-person.
            person: set[str] = set()
            person_noticed: set[str] = set()
            try:
                person_codes = sorted(_hr.PERSON_NOTICE_HOLD_CODES)
                for r in conn.execute(
                    "SELECT message_id, notified_at FROM work_scope_decisions "
                    "WHERE owner_key = ? AND sender_kind = 'human' "
                    "AND hold_code IN ({})".format(",".join("?" * len(person_codes))),
                    (_owner_key(owner), *person_codes),
                ).fetchall():
                    person.add(str(r["message_id"]))
                    if r["notified_at"] is not None:
                        person_noticed.add(str(r["message_id"]))
            except sqlite3.OperationalError:
                person = set()
                person_noticed = set()
            noticed |= person_noticed
            # #4371 QA Q1: a hold whose owner release is SETTLED LOCALLY
            # (``OWNER_RELEASE_LOCAL_TERMINAL``) is something the person already
            # answered and nothing else will move, so alerting "long-held" for
            # it nags about a decision already taken. Keyed exactly as the
            # holds list keys ``actionable`` (``owner_releases`` by owner and
            # bare message id). Only that outcome leaves: a ``pending`` or
            # refused release keeps counting, since that hold has not settled.
            # Its own try so a store without the table (created lazily with the
            # first work-scope write) keeps the two exemptions read above.
            try:
                settled = {
                    str(r["message_id"])
                    for r in conn.execute(
                        "SELECT * FROM owner_releases WHERE owner_key = ? " "AND outcome = ?",
                        (_owner_key(owner), OWNER_RELEASE_LOCAL_TERMINAL),
                    ).fetchall()
                    if self._release_counts_as_settled(conn, dict(r), owner.enrollment_generation)
                }
            except sqlite3.OperationalError:
                settled = set()
        excluded = {HOLD_OPEN_CHIEF_OF_STAFF, "bridge_off"}
        held: dict[str, float] = {}
        for row in rows:
            if row["hold_code"] in excluded:
                continue
            bare = screening_hold_message_id(str(row["message_id"]))
            if bare in noticed or bare in settled:
                continue
            if not is_conversation_message_id(bare):
                continue
            created = _status_timestamp(row["created_at"])
            if created is None:
                continue
            if (
                bare in reviewed
                and bare not in person
                and row["hold_code"] in _hr.REVIEW_HOLD_CODES
            ):
                # Only a review hold WITH its decision row is delayed: with
                # ``review_held: false`` none is written, the hold has no exit
                # at all, and it keeps the ordinary threshold.
                #
                # Shift a review hold's age onto the review cutoff, so ONE
                # comparison below serves both classes and a message seen under
                # both spellings still counts once, by its earliest stamp.
                created += cutoff - review_cutoff
            prior = held.get(bare)
            if prior is None or created < prior:
                held[bare] = created
        return {"count": sum(1 for created in held.values() if created <= cutoff)}

    def designated_session_for_readonly(self, owner: OwnerSnapshot) -> str | None:
        """The designated CoS session id, read-only, under the same live fence.

        The read-only twin of :meth:`designated_session_for`, for a caller that
        must never create or migrate the store: the session runtime's peer gate
        asks it (``team_bridge.engagement``) from inside a refusal branch, and a
        session on a machine with no bridge store must leave none behind.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return None
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            row = conn.execute(
                "SELECT designated_session FROM enrollments "
                "WHERE owner_key = ? AND enrollment_generation = ?",
                (_owner_key(owner), owner.enrollment_generation),
            ).fetchone()
            if row is None:
                return None
            value = row["designated_session"]
            return value if isinstance(value, str) and value else None

    # -- conversation BODY reservations --------------------------------------
    #
    # Every method here is CONTENTLESS by construction: the table has no body
    # and no label column, so no call can persist third-party text even by
    # mistake. The reservation is a promise that one designated session owes
    # this message a body; the bytes are re-fetched and re-verified at the
    # turn that consumes it (see the seam design, Revision 5).

    @staticmethod
    def _reservation(row: Any) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    @staticmethod
    def _reservation_field(field: str, value: Any, pattern: Any) -> str:
        """Refuse rather than coerce an id or digest that is not in shape.

        WHY: this table is claimed to be contentless. The DDL guarantees no
        body column exists; this guard is the other half — a free-form string
        in an identity column can still carry arbitrary text, so every
        caller-supplied value is matched against a closed grammar first.
        """

        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise StoreRefused("invalid_body_reservation", field)
        return value

    def record_body_reservation(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        message_id: str,
        conversation_seq: int,
        mention: bool,
        body_sha256: str,
        screening_fingerprint: str,
        policy_epoch: int,
        consent_version: str | None,
        designated_session: str,
        now: float,
        routed_session: str | None = None,
        wake_class: str | None = None,
        thread_root_id: str | None = None,
    ) -> bool:
        """Record one admitted message. Idempotent by primary key.

        ``wake_class`` (one of :data:`WAKE_CLASSES`) writes the row ``deferred``:
        admitted and readable through the channel reads, but NOT a turn — no
        pending lookup selects it and its card status reads ``settled``. ``None``
        is the ordinary ``pending`` row. A replay never rewrites it either.

        Returns True only when THIS call created the row. The connector's own
        retry path may emit the same reservation again after a crash; a second
        insert must be a no-op rather than a duplicate promise.

        ``routed_session`` names the session the CONNECTOR decided should read
        this message instead of the designated one (``connector/routing.py``).
        Only the connector writes it; a value equal to the designation is
        stored as NULL, so "routed" always means "not the designated session".
        A replay never rewrites it (``DO NOTHING``): the first decision stands.

        ``thread_root_id`` records the parent thread root for a reply so the
        hydrated ``VERIFIED SOURCE`` header emits ``thread_root_id:`` and the
        3-segment ``cite: bridge://<cid>/<root>/<mid>`` URI. Validated against
        the closed ``bcmsg_`` grammar; a self-referential value equal to
        ``message_id`` is normalized to NULL (root message).
        """

        from local_operator.team_bridge.types import (
            CONVERSATION_ID_PATTERN,
            is_conversation_message_id,
        )

        if re.fullmatch(CONVERSATION_ID_PATTERN, conversation_id) is None:
            raise StoreRefused("invalid_body_reservation", "conversation_id")
        if not is_conversation_message_id(message_id):
            raise StoreRefused("invalid_body_reservation", "message_id")
        if thread_root_id is not None:
            if not is_conversation_message_id(thread_root_id):
                raise StoreRefused("invalid_body_reservation", "thread_root_id")
            if thread_root_id == message_id:
                thread_root_id = None
        self._reservation_field("body_sha256", body_sha256, _HEX64)
        self._reservation_field("screening_fingerprint", screening_fingerprint, _HEX64)
        self._reservation_field("designated_session", designated_session, _SESSION_TOKEN)
        if consent_version is not None:
            self._reservation_field("consent_version", consent_version, _CONSENT_TOKEN)
        if routed_session is not None:
            self._reservation_field("routed_session", routed_session, _SESSION_TOKEN)
            if routed_session == designated_session:
                routed_session = None
        if not isinstance(conversation_seq, int) or isinstance(conversation_seq, bool):
            raise StoreRefused("invalid_body_reservation", "conversation_seq")
        if conversation_seq < 1:
            raise StoreRefused("invalid_body_reservation", "conversation_seq")
        if wake_class is not None and wake_class not in WAKE_CLASSES:
            raise StoreRefused("invalid_body_reservation", "wake_class")

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_routed_session_column(conn)
            self._ensure_card_handoff_column(conn)
            self._ensure_wake_class_column(conn)
            self._ensure_thread_root_id_column(conn)
            # ``card_handoff_id = ''`` is the PROVENANCE mark: this row was
            # written by a build that binds a card identity before dispatch, so
            # an unbound value later means "no card attempted yet". A NULL can
            # only come from an older writer and is held as unknown (see
            # :meth:`card_handoff_bindings`).
            cursor = conn.execute(
                "INSERT INTO body_reservations (owner_key, account_id, tenant_id, "
                "endpoint_id, credential_id, canonical_base_url, enrollment_generation, "
                "conversation_id, message_id, conversation_seq, mention, body_sha256, "
                "screening_fingerprint, policy_epoch, consent_version, designated_session, "
                "state, created_at, updated_at, card_handoff_id, routed_session, "
                "wake_class, thread_root_id) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'',?,?,?) "
                "ON CONFLICT(owner_key, conversation_id, message_id) DO NOTHING",
                (
                    _owner_key(owner),
                    owner.account_id,
                    owner.tenant_id,
                    owner.endpoint_id,
                    owner.credential_id,
                    owner.canonical_base_url,
                    owner.enrollment_generation,
                    conversation_id,
                    message_id,
                    int(conversation_seq),
                    1 if mention else 0,
                    body_sha256,
                    screening_fingerprint,
                    int(policy_epoch),
                    consent_version,
                    designated_session,
                    "pending" if wake_class is None else "deferred",
                    float(now),
                    float(now),
                    routed_session,
                    wake_class,
                    thread_root_id,
                ),
            )
            return cursor.rowcount == 1

    def coordination_drained(self, owner: OwnerSnapshot) -> bool:
        """Registration promises the hub no queued or running legacy body turns.

        The single receiver also checks its in-memory coalescer. Unscreened
        feed refs are deliberately left alone. After registration they still
        pass through screening followed by a fresh routing check.
        """
        with self._connect_readonly() as conn:
            if conn is None or self._live_generation(conn, owner) != owner.enrollment_generation:
                return False
            return (
                conn.execute(
                    "SELECT 1 FROM body_reservations WHERE owner_key = ? "
                    "AND enrollment_generation = ? AND state IN ('pending', 'claimed') LIMIT 1",
                    (_owner_key(owner), owner.enrollment_generation),
                ).fetchone()
                is None
            )

    def defer_coordinated(self, owner: OwnerSnapshot, rooms: set[str]) -> None:
        """Fence buffered cards and pre-restart pending turns, including staggered ones.

        Never move a claimed turn under the running reader. The server also
        refuses unbound actions, including those from an older local process.
        """
        if not rooms:
            return
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_wake_class_column(conn)
            self._ensure_routed_session_column(conn)
            conn.executemany(
                "UPDATE body_reservations SET state='deferred', wake_class='coordinated', "
                "routed_session=NULL WHERE owner_key=? AND enrollment_generation=? "
                "AND conversation_id=? AND (state='pending' OR "
                "(state='deferred' AND wake_class!='coordinated'))",
                [(_owner_key(owner), owner.enrollment_generation, room) for room in rooms],
            )

    @staticmethod
    def _coordination_scope(owner: OwnerSnapshot, generation: str) -> tuple[str, int, str]:
        # Only a non-replayable equality check goes to disk. The server's
        # random nonce stays in memory and must come from the live receiver.
        if not re.fullmatch("[0-9a-f]{32}", generation):
            raise StoreRefused("invalid_registration")
        digest = hashlib.sha256(generation.encode("ascii")).hexdigest()
        return (_owner_key(owner), owner.enrollment_generation, digest)

    def start_coordination_claims(self, owner: OwnerSnapshot, generation: str) -> None:
        """Install the new registration before the receiver lends it to a session.

        A successful register transaction withdraws all prior native offers and
        claims. No other event, including an empty page, resets this ledger.
        """
        scope = self._coordination_scope(owner, generation)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS coordination_receiver ("
                "owner TEXT PRIMARY KEY, enrollment INTEGER NOT NULL, digest TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS coordination_claims ("
                "owner TEXT NOT NULL, enrollment INTEGER NOT NULL, digest TEXT NOT NULL, "
                "room TEXT NOT NULL, work TEXT NOT NULL, epoch INTEGER NOT NULL, "
                "PRIMARY KEY(owner,enrollment,digest,room,work,epoch))"
            )
            conn.execute(
                "DELETE FROM coordination_claims WHERE owner=? AND (enrollment!=? OR digest!=?)",
                scope,
            )
            conn.execute("INSERT OR REPLACE INTO coordination_receiver VALUES (?,?,?)", scope)

    def coordination_claims(
        self,
        owner: OwnerSnapshot,
        generation: str,
        room: str,
        *,
        acquire: tuple[str, int] | None = None,
        limit: int = 0,
        observed: bool = False,
        release: tuple[str, int] | None = None,
    ) -> set[tuple[str, int]]:
        """Atomically reserve before HTTP. Count both confirmed and uncertain holds.

        Never hold SQLite over the wire. Concurrent tool calls re-check capacity
        after taking the write lock. A late reply from a replaced receiver or an
        old work epoch cannot delete a successor's reservation. Only an observed
        live hold can reassert an existing reservation without a second accept.
        """
        from .responders.policy import _MAX_CONCURRENT_CLAIMS
        from .types import CONVERSATION_ID_PATTERN

        scope = self._coordination_scope(owner, generation)
        self._reservation_field("room", room, re.compile(CONVERSATION_ID_PATTERN))
        if acquire is not None and release is not None:
            raise StoreRefused("invalid_claim")
        key = acquire or release
        if key is not None:
            self._reservation_field("work", key[0], _HEX64)
            if type(key[1]) is not int or not 0 < key[1] < 2**63:
                raise StoreRefused("invalid_claim")
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            if not conn.execute(
                "SELECT 1 FROM coordination_receiver WHERE owner=? AND enrollment=? AND digest=?",
                scope,
            ).fetchone():
                raise StoreRefused("stale_registration")
            where = " WHERE owner=? AND enrollment=? AND digest=? AND room=?"
            params = (*scope, room)
            if release is not None:
                conn.execute(
                    "DELETE FROM coordination_claims" + where + " AND work=? AND epoch=?",
                    (*params, *release),
                )
            slots = {
                (row[0], row[1])
                for row in conn.execute(
                    "SELECT work,epoch FROM coordination_claims" + where + " LIMIT ?",
                    (*params, _MAX_CONCURRENT_CLAIMS + 1),
                )
            }
            if len(slots) > _MAX_CONCURRENT_CLAIMS:
                raise StoreRefused("claim_capacity")
            if acquire is not None and not (observed and acquire in slots):
                ceiling = _MAX_CONCURRENT_CLAIMS if observed else limit
                if not len(slots) < ceiling <= _MAX_CONCURRENT_CLAIMS or acquire in slots:
                    raise StoreRefused("claim_capacity")
                conn.execute(
                    "INSERT INTO coordination_claims VALUES (?,?,?,?,?,?)", (*params, *acquire)
                )
                slots.add(acquire)
            return slots

    def coordination_receipt(
        self,
        owner: OwnerSnapshot,
        session_id: str,
        delivery_id: str,
        *,
        record: bool = False,
        incident: tuple[str, str] | None = None,
    ) -> bool:
        """Deduplicate mailbox deliveries separately from the per-room alert budget.

        Advice and promotion have fresh delivery IDs on the same work. Recording
        them can never restart the clock or consume another incident slot.
        The local session and enrollment scope deliveries, while the incident
        budget belongs to the owner and room even across a receiver restart.
        """
        from .types import CONVERSATION_ID_PATTERN

        self._reservation_field("delivery_id", delivery_id, _HEX64)
        self._reservation_field("session", session_id, _SESSION_TOKEN)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS coordination_receipts ("
                "owner_key TEXT NOT NULL, generation INTEGER NOT NULL, session TEXT NOT NULL, "
                "delivery TEXT NOT NULL, incident INTEGER NOT NULL, created REAL NOT NULL, "
                "PRIMARY KEY(owner_key,generation,session,delivery))"
            )
            now = time.time()
            scope = (_owner_key(owner), owner.enrollment_generation, session_id)
            if record:
                conn.execute(
                    "DELETE FROM coordination_receipts WHERE created<?", (now - 30 * 86400,)
                )
                conn.execute(
                    "INSERT OR IGNORE INTO coordination_receipts VALUES (?,?,?,?,?,?)",
                    (*scope, delivery_id, int(incident is not None), now),
                )
                if incident:
                    room, work = incident
                    self._reservation_field("room", room, re.compile(CONVERSATION_ID_PATTERN))
                    self._reservation_field("work", work, _HEX64)
                    self._incident_table(conn)
                    conn.execute(
                        "DELETE FROM coordination_incidents WHERE created<?", (now - 30 * 86400,)
                    )
                    conn.execute(
                        "INSERT OR IGNORE INTO coordination_incidents VALUES (?,?,?,?)",
                        (scope[0], room, work, now),
                    )
            return (
                conn.execute(
                    "SELECT 1 FROM coordination_receipts WHERE owner_key=? AND generation=? "
                    "AND session=? AND delivery=?",
                    (*scope, delivery_id),
                ).fetchone()
                is not None
            )

    @staticmethod
    def _incident_table(conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS coordination_incidents ("
            "owner_key TEXT NOT NULL, room TEXT NOT NULL, work TEXT NOT NULL, "
            "created REAL NOT NULL, PRIMARY KEY(owner_key,room,work))"
        )

    def coordination_incident_count(self, owner: OwnerSnapshot, room: str, work: str) -> int:
        """Already counted alerts need no new budget. Live policy still applies."""
        with self._connect() as conn:
            self._init(conn)
            self._require_live(conn, owner)
            self._incident_table(conn)
            row = conn.execute(
                "SELECT MAX(work=?), SUM(created>?) FROM coordination_incidents "
                "WHERE owner_key=? AND room=?",
                (work, time.time() - 3600, _owner_key(owner), room),
            ).fetchone()
            return 0 if row[0] else int(row[1] or 0)

    def coordination_passive(
        self, owner: OwnerSnapshot, session: str, *, notice: tuple[str, str] | None = None
    ) -> list[tuple[str, str]]:
        """The designated session's last ten passive delivery references.

        A test has no source and a monitor may have no session history. Keep
        references here instead of engaging the session. The tool must re-fetch
        the exact delivery under live authority before showing even its room.
        """
        self._reservation_field("session", session, _SESSION_TOKEN)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS coordination_passive ("
                "owner_key TEXT NOT NULL, generation INTEGER NOT NULL, session TEXT NOT NULL, "
                "work TEXT NOT NULL, delivery TEXT NOT NULL, created REAL NOT NULL, "
                "PRIMARY KEY(owner_key,generation,session,delivery))"
            )
            scope = (_owner_key(owner), owner.enrollment_generation, session)
            now = time.time()
            conn.execute("DELETE FROM coordination_passive WHERE created<?", (now - 30 * 86400,))
            if notice:
                work, delivery = notice
                self._reservation_field("work", work, _HEX64)
                self._reservation_field("delivery", delivery, _HEX64)
                conn.execute(
                    "INSERT OR IGNORE INTO coordination_passive VALUES (?,?,?,?,?,?)",
                    (*scope, work, delivery, now),
                )
                conn.execute(
                    "DELETE FROM coordination_passive WHERE rowid IN ("
                    "SELECT rowid FROM coordination_passive WHERE owner_key=? AND generation=? "
                    "AND session=? ORDER BY created DESC, rowid DESC LIMIT -1 OFFSET 10)",
                    scope,
                )
            return [
                (row[0], row[1])
                for row in conn.execute(
                    "SELECT work,delivery FROM coordination_passive WHERE owner_key=? "
                    "AND generation=? AND session=? ORDER BY created DESC, rowid DESC LIMIT 10",
                    scope,
                )
            ]

    def promote_staggered_reservation(
        self, owner: OwnerSnapshot, *, conversation_id: str, message_id: str, now: float
    ) -> bool:
        """CAS one ``deferred``/``staggered`` row into an ordinary ``pending`` one.

        The urgent-failover wake (``connector/conversation.py``): a standby agent
        whose slot came due and found the message still unanswered takes it as a
        normal woken row. ``wake_class`` is cleared so the row is exactly what an
        immediate wake would have written (and the expired-claim arm, which skips
        classed rows, treats it as one). False when anything else moved it first.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_wake_class_column(conn)
            cursor = conn.execute(
                "UPDATE body_reservations SET state = 'pending', wake_class = NULL, "
                "updated_at = ? WHERE owner_key = ? AND conversation_id = ? "
                "AND message_id = ? AND state = 'deferred' AND wake_class = 'staggered' "
                "AND card_posted_at IS NULL",
                (float(now), _owner_key(owner), conversation_id, message_id),
            )
            return cursor.rowcount == 1

    def retire_deferred_reservations(
        self, owner: OwnerSnapshot, *, older_than: float, now: float | None = None
    ) -> int:
        """Retire ``deferred`` rows admitted at or before ``older_than``.

        Bounds the table: a deferred row is never served as a turn, so without a
        sweep it would sit forever. Read-first on a read-only handle, like
        :meth:`reclaim_routed`, so an idle connector never takes the write lock.
        """

        moment = time.time() if now is None else float(now)
        with self._connect_readonly() as probe:
            if probe is None:
                return 0
            due = probe.execute(
                "SELECT 1 FROM body_reservations WHERE owner_key = ? "
                "AND state = 'deferred' AND created_at <= ? LIMIT 1",
                (_owner_key(owner), float(older_than)),
            ).fetchone()
            if due is None:
                return 0
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            cursor = conn.execute(
                "UPDATE body_reservations SET state = 'retired', "
                "terminal_code = 'ambient_not_shown', updated_at = ? "
                "WHERE owner_key = ? AND state = 'deferred' AND created_at <= ?",
                (moment, _owner_key(owner), float(older_than)),
            )
            return int(cursor.rowcount)

    def reclaim_routed(
        self, owner: OwnerSnapshot, *, older_than: float, now: float | None = None
    ) -> int:
        """Hand routed rows nobody picked up back to the designated session.

        A routed session that dies, or never reads its inbox, would strand its
        message: the designated session is blind to a routed row by design. This
        clears ``routed_session`` — which makes the row the designated session's
        again — with a compare-and-set that holds only while the row is STILL
        unclaimed (``pending``, or a claim whose lease expired: the same
        eligibility the reader uses). A row a live turn has claimed is never
        touched, so a slow but alive routed session cannot lose a message it is
        mid-way through. Returns the number of rows handed back.

        There is no local re-card: a card replay needs a hub re-delivery, so the
        designated session finds the row on its next turn through the ordinary
        pending lookup.
        """

        moment = time.time() if now is None else float(now)
        # The loop calls this every minute: look first, with a read-only handle
        # that creates and migrates nothing, and take the write lock only when a
        # row is actually due. A store with no routed column has none.
        with self._connect_readonly() as probe:
            if probe is None or not self._has_routed_session_column(probe):
                return 0
            due = probe.execute(
                "SELECT 1 FROM body_reservations WHERE owner_key = ? "
                "AND routed_session IS NOT NULL AND created_at <= ? LIMIT 1",
                (_owner_key(owner), float(older_than)),
            ).fetchone()
            if due is None:
                return 0
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_routed_session_column(conn)
            cursor = conn.execute(
                "UPDATE body_reservations SET routed_session = NULL, updated_at = ? "
                "WHERE owner_key = ? AND enrollment_generation = ? "
                "AND routed_session IS NOT NULL AND created_at <= ? "
                "AND (state = 'pending' OR (state = 'claimed' "
                "AND claim_expires_at IS NOT NULL AND claim_expires_at < ?))",
                (
                    moment,
                    _owner_key(owner),
                    owner.enrollment_generation,
                    float(older_than),
                    moment,
                ),
            )
            return int(cursor.rowcount)

    def unroute_reservation(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        message_id: str,
        routed_session: str,
    ) -> bool:
        """Take ONE row back from ``routed_session`` while nobody has claimed it.

        The connector's own undo: it routed a message, then found just before
        the wake that the target was gone. Compare-and-set on both the named
        session and an unclaimed state, so it can never strip a row a live turn
        holds or one routed elsewhere in the meantime. True when the row is the
        designated session's again.
        """

        self._reservation_field("routed_session", routed_session, _SESSION_TOKEN)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_routed_session_column(conn)
            cursor = conn.execute(
                "UPDATE body_reservations SET routed_session = NULL, updated_at = ? "
                "WHERE owner_key = ? AND conversation_id = ? AND message_id = ? "
                "AND routed_session = ? AND state = 'pending'",
                (time.time(), _owner_key(owner), conversation_id, message_id, routed_session),
            )
            return cursor.rowcount == 1

    def body_reservation(
        self, owner: OwnerSnapshot, conversation_id: str, message_id: str
    ) -> dict[str, Any] | None:
        """The reservation row for one message, or None (never creates)."""

        with self._connect_readonly() as conn:
            if conn is None:
                return None
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            return self._reservation(
                conn.execute(
                    "SELECT * FROM body_reservations WHERE owner_key = ? "
                    "AND conversation_id = ? AND message_id = ?",
                    (_owner_key(owner), conversation_id, message_id),
                ).fetchone()
            )

    def admitted_inbound_reservation_readonly(
        self,
        owner: OwnerSnapshot,
        *,
        in_reply_to_message_id: str,
        designated_session: str,
        allow_read_in_session: bool = True,
    ) -> dict[str, str] | None:
        """Exact reply destination under one read snapshot; never create/migrate.

        The older LIMIT-1 conversation hint is guidance only. Authorization
        requires uniqueness BEFORE checking redundant reservation bindings, so
        a second damaged/stale candidate cannot silently select a destination.
        A completed turn or an in-session read consumes delivery, not admission.
        Every other retirement revokes this proof. At dispatch the caller can
        exclude read-settled rows without proven placement, under this SAME
        snapshot (a pending row can settle while the tool awaits hub I/O).
        No body, labels, or mutable delivery state escapes this lookup.
        """
        if not designated_session or owner.enrollment_generation <= 0:
            return None
        with self._connect_readonly() as conn:
            if conn is None:
                return None
            conn.execute("BEGIN")
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            enrollments = conn.execute(
                "SELECT designated_session, consent_version, consent_ref "
                "FROM enrollments WHERE state = 'committed'"
            ).fetchall()
            if len(enrollments) != 1:
                return None
            enrollment = enrollments[0]
            if not enrollment["consent_version"] or not enrollment["consent_ref"]:
                return None
            routed_column = (
                "routed_session"
                if self._has_routed_session_column(conn)
                else "NULL AS routed_session"
            )
            select = (
                "SELECT conversation_id, message_id, account_id, tenant_id, endpoint_id, "
                "credential_id, canonical_base_url, enrollment_generation, "
                f"designated_session, consent_version, state, terminal_code, {routed_column} "
                "FROM body_reservations "
                "WHERE owner_key = ? AND message_id = ? LIMIT 2"
            )
            rows = conn.execute(select, (_owner_key(owner), in_reply_to_message_id)).fetchall()
            if not rows:
                # HUMAN MESSAGE EDIT (client design §5.6): a revision id is never a
                # hub reply target, so the card tells the agent to answer the
                # ORIGINAL. That original may never have been admitted here (it was
                # held, then edited), so its NEWEST admitted revision's reservation
                # is the proof instead — under exactly the same bindings below.
                try:
                    revisions = conn.execute(
                        "SELECT message_id FROM edit_revisions WHERE owner_key = ? "
                        "AND edit_of = ? AND creator_generation = ? ORDER BY revision DESC",
                        (_owner_key(owner), in_reply_to_message_id, owner.enrollment_generation),
                    ).fetchall()
                except sqlite3.OperationalError:
                    revisions = []  # the additive table was never created: no edits
                for revision_row in revisions:
                    rows = conn.execute(
                        select, (_owner_key(owner), str(revision_row["message_id"]))
                    ).fetchall()
                    if rows:
                        break
            if len(rows) != 1:
                return None
            row = rows[0]
            # WHO MAY ANSWER A ROW. An ordinary row: the designated session, and
            # the row was reserved for that same designation. A ROUTED row: only
            # the session it was routed to, and only while the designation the
            # connector stamped on it is still the live one — a designation move
            # kills the row's authority exactly as it does for an ordinary row.
            # Never both: the designated session is blind to a routed row, so a
            # reply bound to it is refused like any unknown message id.
            routed = row["routed_session"]
            if routed:
                if routed != designated_session:
                    return None
                reserved_for = enrollment["designated_session"]
            else:
                if enrollment["designated_session"] != designated_session:
                    return None
                reserved_for = designated_session
            expected = {
                "account_id": owner.account_id,
                "tenant_id": owner.tenant_id,
                "endpoint_id": owner.endpoint_id,
                "credential_id": owner.credential_id,
                "canonical_base_url": owner.canonical_base_url,
                "enrollment_generation": owner.enrollment_generation,
                "designated_session": reserved_for,
                "consent_version": enrollment["consent_version"],
            }
            if any(row[key] != value for key, value in expected.items()):
                return None
            # ``deferred`` is admitted exactly like ``pending`` (screened, hub-
            # accepted, reserved for this session); triage only withheld the wake.
            # An agent that reads it in channel history may answer it, as it could
            # a passive reply before deferral existed.
            # A full read retires the follow-up turn to avoid a double wake, but
            # the reading session can still answer under the same live fences.
            if row["state"] == "retired":
                if not allow_read_in_session or row["terminal_code"] != "read_in_session":
                    return None
            elif row["state"] not in ("pending", "claimed", "completed", "deferred"):
                return None
            # The id ANSWERED is the one asked about: a revision's reservation
            # proves the original, and the reply must stay bound to the original.
            return {"conversation_id": row["conversation_id"], "message_id": in_reply_to_message_id}

    def previous_delivery_seq(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        before_seq: int,
        session_id: str,
    ) -> int | None:
        """The seq of the latest earlier message reserved for ``session_id`` here.

        Read-only and advisory: it feeds one card line ("N messages since your
        last delivery"), never a decision, so a store that cannot answer returns
        None and the line is simply absent. Scoped to this owner's live
        generation like every other read; no body, label or id escapes.
        """

        if not session_id or owner.enrollment_generation <= 0:
            return None
        try:
            with self._connect_readonly() as conn:
                if conn is None:
                    return None
                if self._live_generation(conn, owner) != owner.enrollment_generation:
                    return None
                # "Delivered to this session" is the SERVING session, the same
                # predicate the pending lookup uses: a row routed to another
                # session was never this one's delivery, and a row routed TO it
                # was. Old-shape files (no column) fall back to the designation.
                serving = (
                    "COALESCE(routed_session, designated_session)"
                    if self._has_routed_session_column(conn)
                    else "designated_session"
                )
                # A row triage DEFERRED (or the sweep later retired as never
                # shown) woke nobody, so it is not a delivery: counting it would
                # shrink the "N messages since your last delivery" line exactly
                # when it matters most, after ambient traffic was skipped.
                row = conn.execute(
                    "SELECT MAX(conversation_seq) FROM body_reservations "
                    "WHERE owner_key = ? AND conversation_id = ? AND conversation_seq < ? "
                    "AND state != 'deferred' "
                    "AND COALESCE(terminal_code, '') != 'ambient_not_shown' "
                    f"AND {serving} = ?",
                    (_owner_key(owner), conversation_id, before_seq, session_id),
                ).fetchone()
        except (StoreRefused, sqlite3.Error, OSError):
            return None
        return int(row[0]) if row is not None and row[0] is not None else None

    def conversation_of_reserved_message(self, owner: OwnerSnapshot, message_id: str) -> str | None:
        """The ``bcv_`` id an ADMITTED conversation message belongs to, or None.

        WHY: no hub route maps a ``bcmsg_`` id to its conversation (every
        conversation route needs the id in its path), so this reservation row is
        the only local answer. The bridge tool's ``reply`` refusal uses it to
        name the exact ``channel_post`` call. Read-only and generation-fenced
        like :meth:`body_reservation`; an absent store stays absent.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return None
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            row = conn.execute(
                "SELECT conversation_id FROM body_reservations WHERE owner_key = ? "
                "AND message_id = ? LIMIT 1",
                (_owner_key(owner), message_id),
            ).fetchone()
            return str(row["conversation_id"]) if row is not None else None

    @staticmethod
    def _ensure_card_posted_column(conn: sqlite3.Connection) -> None:
        """Add ``card_posted_at`` to a carrying table that predates it.

        ADDITIVE AND NULLABLE, so no schema stamp moves: an older binary
        reading this store never names the column, and a row from before it
        reads NULL — "no card recorded" — which re-posts a card at most once
        for an admission that was in flight across the upgrade. It is NOT in
        ``_BODY_RESERVATION_COLUMNS``: a table without it is not damaged.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(body_reservations)")}
        if "card_posted_at" not in columns:
            conn.execute("ALTER TABLE body_reservations ADD COLUMN card_posted_at REAL")

    @staticmethod
    def _ensure_wake_class_column(conn: sqlite3.Connection) -> None:
        """Add ``wake_class`` to a carrying table that predates it.

        WHY A NEW STATE PLUS A COLUMN (channel-wake triage, 2026-11-21): a row the
        connector chose NOT to wake for is written ``deferred``, a state no older
        binary selects — every older reader asks for ``pending`` or an expired
        ``claimed`` row — so a rollback or a mixed-version session can never drain
        a deferred row as a full turn (the leak the passive bit had: its rows sat
        ``pending`` and a session's follow-up re-arm served each one). The column
        records WHY (:data:`WAKE_CLASSES`). ADDITIVE AND NULLABLE, no schema stamp
        moves, NOT in ``_BODY_RESERVATION_COLUMNS`` — the same rule as
        :meth:`_ensure_card_posted_column`.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(body_reservations)")}
        if "wake_class" not in columns:
            conn.execute("ALTER TABLE body_reservations ADD COLUMN wake_class TEXT")

    @staticmethod
    def _has_wake_class_column(conn: sqlite3.Connection) -> bool:
        return any(
            row[1] == "wake_class" for row in conn.execute("PRAGMA table_info(body_reservations)")
        )

    @staticmethod
    def _ensure_card_handoff_column(conn: sqlite3.Connection) -> None:
        """Add ``card_handoff_id`` to a carrying table that predates it.

        WHY (PR #3478 QA r1): the card's peer message id is the ONLY thing the
        receiver can deduplicate a re-posted card on, and it used to be minted
        afresh per hand-off, so a failed posted-marker write followed by a replay
        produced a second card. The id is now bound to the row BEFORE dispatch
        and re-used by every replay; rows sharing one id are the exact
        membership of the card that carried it (a coalesced group's membership
        is persisted, never recomputed).

        Values: ``NULL`` = legacy row (written before this column; its earlier
        card, if any, went out under an id nothing recorded); ``''`` = bound to
        nothing yet; ``peer-<32 hex>`` = the hand-off identity. A REFERENCE
        only — no body, label or digest of content. ADDITIVE AND NULLABLE like
        :meth:`_ensure_card_posted_column`, so no schema stamp moves and an older
        binary never names it.

        ``card_handoff_card`` (PR #4348 r2: R5/S-4/Q2) is the WRITE-ONCE record
        of the card first sent under that id: its CONTENTLESS presentation
        metadata (ids, seq, closed-vocabulary kinds, flags, counts and the
        fixed-template withheld notes; never a body, never the conversation
        subject or a sender label, which the rebuild takes live — see
        ``conversation._card_record``). The table stays contentless (B1).
        It is written only in the same UPDATE that mints the id and never
        rewritten, so any later replay of the id — whichever subset of its
        members re-entered a flush — re-sends the identical card with the
        identical membership. NULL = bound before the record existed.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(body_reservations)")}
        if "card_handoff_id" not in columns:
            conn.execute("ALTER TABLE body_reservations ADD COLUMN card_handoff_id TEXT")
        if "card_handoff_card" not in columns:
            conn.execute("ALTER TABLE body_reservations ADD COLUMN card_handoff_card TEXT")

    @staticmethod
    def _ensure_routed_session_column(conn: sqlite3.Connection) -> None:
        """Add ``routed_session`` to a carrying table that predates it.

        ADDITIVE AND NULLABLE, with NO schema-version bump (same rule as
        :meth:`_ensure_card_posted_column`): NULL means "delivered to the
        designated session", which is what every earlier row and every earlier
        writer meant. NOT in ``_BODY_RESERVATION_COLUMNS``. A version bump was
        considered and rejected: the session-side readers open read-only and
        would not refuse, while a bump WOULD make an older connector refuse the
        store and block a rollback. Routing is instead gated on the receiving
        session advertising ``team-bridge-routed-inbox-v1``.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(body_reservations)")}
        if "routed_session" not in columns:
            conn.execute("ALTER TABLE body_reservations ADD COLUMN routed_session TEXT")

    @staticmethod
    def _has_routed_session_column(conn: sqlite3.Connection) -> bool:
        """Whether a (possibly old-shape) reservation table carries ``routed_session``.

        The read-only readers cannot ALTER, and an old-shape file read before
        any new writer touched it has no such column: they fall back to the
        designated-session-only predicate rather than failing on the name.
        """

        return any(
            row[1] == "routed_session"
            for row in conn.execute("PRAGMA table_info(body_reservations)")
        )

    @staticmethod
    def _ensure_thread_root_id_column(conn: sqlite3.Connection) -> None:
        """Add ``thread_root_id`` to a carrying table that predates it.

        ADDITIVE AND NULLABLE, with NO schema-version bump (same rule as
        :meth:`_ensure_routed_session_column` / :meth:`_ensure_wake_class_column`):
        NULL means "root message or thread root not recorded", matching every row
        written before this column existed. NOT in ``_BODY_RESERVATION_COLUMNS``
        so an existing v8 store validates cleanly, read-only readers never mutate
        the file, and the first writer adds the column idempotently.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(body_reservations)")}
        if "thread_root_id" not in columns:
            conn.execute("ALTER TABLE body_reservations ADD COLUMN thread_root_id TEXT")

    @staticmethod
    def _ensure_receipt_rendered_template_column(conn: sqlite3.Connection) -> None:
        """Add ``rendered_template_sha256`` to a ``screening_receipts`` that predates it.

        WHY (#3400 code round 1, m4). ``template_sha256`` on a receipt is the
        SERVED policy's hash: every fence (cache consumption, the proof
        snapshot, write-once replay) compares it with the published policy, so
        it cannot change. But a batch verdict was produced by the local batch
        prompt, and an image verdict by the v3 wrapper, so the row could not say
        which prompt the model actually read. This column records that, and only
        that: nothing fences on it, and the hub never sees it.

        Same additive, nullable, no-stamp rule as
        :meth:`_ensure_hold_failure_class_column`: an older binary never names
        it, and a pre-upgrade row reads NULL ("not recorded"). Not in
        ``_V3_COLUMNS``: its absence is not damage.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_receipts)")}
        if "rendered_template_sha256" not in columns:
            conn.execute("ALTER TABLE screening_receipts ADD COLUMN rendered_template_sha256 TEXT")
        # ``screener_preferred`` (operator directive 2026-11-04): whether the
        # model that answered is on ``SCREENING_EVALUATED_MODELS``. Same
        # additive, nullable, no-stamp rule; NULL (a pre-upgrade row) reads as
        # NOT preferred, so an old allow is never reused from the cache. Local
        # provenance only: the hub tuple is unchanged.
        if "screener_preferred" not in columns:
            conn.execute("ALTER TABLE screening_receipts ADD COLUMN screener_preferred INTEGER")
        # ``prompt_sender_kind`` (bridge-screen-v9 S-20iv): the closed sender
        # class rendered into the v9 prompt (``human|agent|integration|unknown``),
        # NULL for pre-v9 prompts. Same additive, nullable, no-stamp rule; lets
        # v9 cache lookups isolate sender classes without changing
        # ``envelope_digest`` (preserving signed ``owner_releases``).
        if "prompt_sender_kind" not in columns:
            conn.execute("ALTER TABLE screening_receipts ADD COLUMN prompt_sender_kind TEXT")
        # v10 trust ledger & context-digest cache isolation columns (Security S-7):
        # strictly contentless (verified server IDs, SHA-256 hex digest, closed enums).
        for col in _RECEIPT_V10_ADDED_COLUMNS:
            if col not in columns:
                conn.execute(f"ALTER TABLE screening_receipts ADD COLUMN {col} TEXT")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_screening_receipts_trust "
            "ON screening_receipts (owner_key, sender_account_id, prompt_sender_kind, created_at)"
        )

    @staticmethod
    def _backfill_receipt_trust_metadata(conn: sqlite3.Connection) -> None:
        """One-time contentless backfill of trust metadata onto existing receipts.

        Reads only verified server IDs, sender classes, and mention flags from
        ``screening_attempts`` and ``body_reservations`` — never bodies or
        display labels.
        """

        attempt_cols = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(screening_attempts)").fetchall()
        }
        if "sender_account_id" in attempt_cols:
            if "sender_kind" in attempt_cols:
                conn.execute(
                    "UPDATE screening_receipts SET "
                    "sender_account_id = COALESCE(sender_account_id, ("
                    "  SELECT a.sender_account_id FROM screening_attempts a "
                    "  WHERE a.owner_key = screening_receipts.owner_key "
                    "    AND a.message_id = screening_receipts.message_id "
                    "    AND a.sender_account_id IS NOT NULL "
                    "    AND a.sender_account_id != '' "
                    "  ORDER BY a.at DESC LIMIT 1"
                    ")), "
                    "prompt_sender_kind = COALESCE(prompt_sender_kind, ("
                    "  SELECT a.sender_kind FROM screening_attempts a "
                    "  WHERE a.owner_key = screening_receipts.owner_key "
                    "    AND a.message_id = screening_receipts.message_id "
                    "    AND a.sender_account_id IS NOT NULL "
                    "    AND a.sender_account_id != '' "
                    "    AND a.sender_kind IS NOT NULL "
                    "    AND a.sender_kind != '' "
                    "  ORDER BY a.at DESC LIMIT 1"
                    ")) "
                    "WHERE sender_account_id IS NULL OR prompt_sender_kind IS NULL"
                )
            else:
                conn.execute(
                    "UPDATE screening_receipts SET "
                    "sender_account_id = COALESCE(sender_account_id, ("
                    "  SELECT a.sender_account_id FROM screening_attempts a "
                    "  WHERE a.owner_key = screening_receipts.owner_key "
                    "    AND a.message_id = screening_receipts.message_id "
                    "    AND a.sender_account_id IS NOT NULL "
                    "    AND a.sender_account_id != '' "
                    "  ORDER BY a.at DESC LIMIT 1"
                    ")) "
                    "WHERE sender_account_id IS NULL"
                )

        res_cols = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(body_reservations)").fetchall()
        }
        if "conversation_id" in res_cols and "mention" in res_cols:
            # ``ORDER BY b.rowid`` is what makes the planner use
            # ``body_reservations_message`` here: the primary-key index covers a
            # bare ``conversation_id`` lookup, so without it SQLite prefers that
            # index and walks every reservation of the owner per receipt.
            conn.execute(
                "UPDATE screening_receipts SET "
                "conversation_id = COALESCE(conversation_id, ("
                "  SELECT b.conversation_id FROM body_reservations b "
                "  WHERE b.owner_key = screening_receipts.owner_key "
                "    AND b.message_id = screening_receipts.message_id "
                "  ORDER BY b.rowid LIMIT 1"
                ")), "
                "prompt_addressed = COALESCE(prompt_addressed, ("
                "  SELECT CASE WHEN b.mention = 1 THEN 'direct' ELSE 'ambient' END "
                "  FROM body_reservations b "
                "  WHERE b.owner_key = screening_receipts.owner_key "
                "    AND b.message_id = screening_receipts.message_id "
                "  LIMIT 1"
                ")) "
                "WHERE conversation_id IS NULL OR prompt_addressed IS NULL"
            )

    def _ensure_trust_ledger_ready(self, conn: sqlite3.Connection) -> None:
        """Run the one-time idempotent v10 receipt migration and backfill once.

        Guarded by ``schema_meta['trust_ledger_backfill_v10'] = '1'`` so steady-
        state opens pay one PK lookup and never rescan history.
        """

        done = conn.execute(
            "SELECT value FROM schema_meta WHERE key = ?",
            (_TRUST_LEDGER_BACKFILL_META_KEY,),
        ).fetchone()
        if done is not None and done[0] == "1":
            return
        started_tx = False
        if not conn.in_transaction:
            try:
                conn.execute("BEGIN IMMEDIATE")
                started_tx = True
            except sqlite3.OperationalError as error:
                raise StoreRefused("busy", str(error)) from error
        try:
            done = conn.execute(
                "SELECT value FROM schema_meta WHERE key = ?",
                (_TRUST_LEDGER_BACKFILL_META_KEY,),
            ).fetchone()
            if done is not None and done[0] == "1":
                if started_tx and conn.in_transaction:
                    conn.commit()
                return
            self._ensure_receipt_rendered_template_column(conn)
            self._backfill_receipt_trust_metadata(conn)
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, '1')",
                (_TRUST_LEDGER_BACKFILL_META_KEY,),
            )
            if started_tx and conn.in_transaction:
                conn.commit()
        except sqlite3.OperationalError as error:
            if started_tx and conn.in_transaction:
                conn.rollback()
            raise StoreRefused("busy", str(error)) from error
        except BaseException:
            if started_tx and conn.in_transaction:
                conn.rollback()
            raise

    @staticmethod
    def _ensure_policy_serving_column(conn: sqlite3.Connection) -> None:
        """Add ``approved_serving`` to a ``screening_policy`` that predates it.

        Same additive, nullable, no-stamp rule as
        :meth:`_ensure_hold_failure_class_column`: an older binary never names
        it, and a NULL reads as ``{default_model}`` only
        (:func:`policy_serving_models`), so a legacy row keeps exactly the
        authority it had. Not in ``_V3_COLUMNS``: its absence is not damage.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_policy)")}
        if "approved_serving" not in columns:
            conn.execute("ALTER TABLE screening_policy ADD COLUMN approved_serving TEXT")

    @staticmethod
    def _ensure_policy_privacy_column(conn: sqlite3.Connection) -> None:
        """Add ``privacy_generation`` (A8) to a ``screening_policy`` that predates it.

        Additive, ``NOT NULL DEFAULT 0`` (= privacy pass off), no schema stamp:
        the same rule as :meth:`_ensure_policy_serving_column`. A legacy row
        therefore reads as an OFF publication, which is exactly what it was.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_policy)")}
        if "privacy_generation" not in columns:
            conn.execute(
                "ALTER TABLE screening_policy "
                "ADD COLUMN privacy_generation INTEGER NOT NULL DEFAULT 0"
            )

    def note_unusable_screening_pass(self, owner: OwnerSnapshot, message_id: str) -> int:
        """Count one more pass on which EVERY hop answered unusably; return the total.

        WHY (code review round 1, R4). ``empty_reply``/``parse_failed`` are not
        answers, so they are not cached and the backoff re-screens them — but a
        body that reliably blanks every hop used to be re-drawn (2 draws x hops a
        pass) for as long as the retry ladder ran, with the sender told
        "temporarily unavailable" throughout. The pipeline turns the hold into a
        person's review once this count reaches its bound, which needs a count
        that survives a connector restart (the loop's ``_RETRY_ATTEMPTS`` is
        in-memory).

        WHY ITS OWN TABLE (QA round 2, Q4). The count first lived on the
        message's ``screening_holds`` row, but on the conversation lane that row
        is the screener's bare ``bcmsg_`` duplicate, which the loop deletes every
        tick once due (:meth:`retire_due_bare_conversation_holds`) before the
        lane's feed-ref row re-screens it — so every pass counted 1 and the bound
        was never reached. ``screening_unusable_passes`` is keyed by the message
        id alone and the retire never touches it; the receipt commits and
        :meth:`delete_hold` clear it (:meth:`_clear_unusable_passes`), so a
        delivered, admitted or discarded message leaves no count behind.

        Counts only while the caller's hold row exists (the pipeline writes it
        just before calling): ``0`` when the hold write itself was refused, which
        never converts anything. Additive (:func:`_ensure_unusable_pass_table`), not
        in ``_V3_TABLES``, so its absence is never damage.
        """

        keys = [message_id]
        try:
            canonical = _contentless_delivery_key(message_id)
        except Exception:  # noqa: BLE001 — a malformed ref keeps the raw key only
            canonical = message_id
        if canonical != message_id:
            keys.append(canonical)
        owner_key = _owner_key(owner)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            _ensure_unusable_pass_table(conn)
            total = 0
            for key in keys:
                held = conn.execute(
                    "SELECT 1 FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                    (owner_key, key),
                ).fetchone()
                if held is None:
                    continue
                conn.execute(
                    "INSERT INTO screening_unusable_passes "
                    "(owner_key, message_id, passes, updated_at) VALUES (?, ?, 1, ?) "
                    "ON CONFLICT (owner_key, message_id) DO UPDATE SET "
                    "passes = passes + 1, updated_at = excluded.updated_at",
                    (owner_key, key, time.time()),
                )
                row = conn.execute(
                    "SELECT passes FROM screening_unusable_passes "
                    "WHERE owner_key = ? AND message_id = ?",
                    (owner_key, key),
                ).fetchone()
                if row is not None:
                    total = max(total, int(row[0] or 0))
            return total

    @staticmethod
    def _clear_unusable_passes(conn: sqlite3.Connection, owner_key: str, message_id: str) -> None:
        """Drop a message's unusable-pass count once it reaches a terminal outcome.

        Called beside every terminal ``DELETE FROM screening_holds`` (receipt
        commits, owner releases, :meth:`delete_hold`) but deliberately NOT by
        :meth:`retire_due_bare_conversation_holds`: that retire is a per-tick
        de-duplication, not an outcome, and clearing there is exactly the Q4 bug.
        """

        _ensure_unusable_pass_table(conn)
        conn.execute(
            "DELETE FROM screening_unusable_passes WHERE owner_key = ? AND message_id = ?",
            (owner_key, message_id),
        )
        # The aged-hold stamp shares this lifecycle; it is keyed by the BARE id
        # (the screener's spelling), so a composite delete clears that too.
        _ensure_aged_hold_table(conn)
        try:
            bare = screening_hold_message_id(message_id)
        except Exception:  # noqa: BLE001 — a malformed key clears its raw spelling only
            bare = message_id
        conn.executemany(
            "DELETE FROM screening_hold_clocks WHERE owner_key = ? AND message_id = ?",
            [(owner_key, key) for key in {message_id, bare}],
        )

    @staticmethod
    def _ensure_hold_failure_class_column(conn: sqlite3.Connection) -> None:
        """Add ``failure_class`` to a ``screening_holds`` that predates it.

        WHY: a ``provider_error`` hold said nothing about WHICH failure parked
        the message (auth, quota, 5xx, an exhausted fallback chain), so the
        receiver status could not tell the operator what to fix. The column
        holds a closed class from ``model_boundary.SCREENING_FAILURE_CLASSES``
        — never provider prose. The receiver status (PR #3189) reads it by
        this exact name, only when present.

        ADDITIVE AND NULLABLE, so no schema stamp moves (the same rule as
        :meth:`_ensure_card_posted_column`): an older binary sharing this
        state file never names the column and keeps opening it, and every
        pre-upgrade row reads NULL — "class unknown". It is NOT in
        ``_V3_COLUMNS``: a table without it is not damaged.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_holds)")}
        if "failure_class" not in columns:
            conn.execute("ALTER TABLE screening_holds ADD COLUMN failure_class TEXT")

    @staticmethod
    def _ensure_hold_tier_column(conn: sqlite3.Connection) -> None:
        """Add ``tier`` to a ``screening_holds`` that predates it (PR #3400).

        WHY. The retry pass is bounded (``RETRY_BATCH_LIMIT`` rows a pass), and
        a refill can leave a backlog of hundreds of held messages; served
        oldest-first alone, a newer held DM waits behind the whole ambient
        backlog (#3400 code round 1, m3). The tier lets the pass serve a
        person's DM first. ADDITIVE AND NULLABLE (the rule of
        :meth:`_ensure_hold_failure_class_column`): a NULL row sorts last,
        oldest-first among itself, exactly the order it had before.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_holds)")}
        if "tier" not in columns:
            conn.execute("ALTER TABLE screening_holds ADD COLUMN tier INTEGER")
        # ``no_batch`` (#3400 round 2): the sticky retry-alone mark, see
        # :meth:`persist_hold`. Added the same additive, nullable way.
        if "no_batch" not in columns:
            conn.execute("ALTER TABLE screening_holds ADD COLUMN no_batch INTEGER")

    @staticmethod
    def _ensure_hold_parked_column(conn: sqlite3.Connection) -> None:
        """Add ``parked`` to a ``screening_holds`` table that predates it.

        WHY: locally terminal discards (``OWNER_RELEASE_LOCAL_TERMINAL``),
        permanent ``refused:body_hash_mismatch`` releases, expired hold-origin
        budget holds, and idle undecided owner-review holds should remain
        visible in the holds store/UI without being re-driven hourly against the
        hub. ``parked = 1`` excludes the row from :meth:`due_screening_holds`
        while keeping the row intact for history, list projection, and targeted
        unparking (:meth:`make_message_hold_due`). Additive with default ``0``,
        so no schema version bump is required.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_holds)")}
        if "parked" not in columns:
            conn.execute("ALTER TABLE screening_holds ADD COLUMN parked INTEGER NOT NULL DEFAULT 0")

    @staticmethod
    def _matching_hold_keys(conn: sqlite3.Connection, owner_key: str, message_id: str) -> list[str]:
        """Every stored ``screening_holds.message_id`` key naming the same message.

        Matches the exact key, the extracted bare id, and (for conversation
        messages) every composite feed-ref row whose parsed bare message id
        equals that bare id. Read-only on the caller's connection.
        """

        from local_operator.team_bridge.types import (
            CONVERSATION_FEED_KIND,
            CONVERSATION_FEED_TYPE,
            is_conversation_message_id,
        )

        bare = screening_hold_message_id(message_id)
        try:
            exact = _contentless_delivery_key(message_id)
        except StoreRefused:
            exact = message_id
        exact_candidates = tuple(dict.fromkeys((exact, message_id, bare)))
        found: list[str] = []
        seen: set[str] = set()
        for candidate in exact_candidates:
            row = conn.execute(
                "SELECT message_id FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                (owner_key, candidate),
            ).fetchone()
            if row is not None:
                stored = str(row["message_id"])
                if stored not in seen:
                    seen.add(stored)
                    found.append(stored)
        if is_conversation_message_id(bare):
            prefix = f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}="
            for row in conn.execute(
                "SELECT message_id FROM screening_holds "
                "WHERE owner_key = ? AND substr(message_id, 1, ?) = ? "
                "AND instr(message_id, ?) > 0 ORDER BY created_at, message_id",
                (owner_key, len(prefix), prefix, f"/{bare}/"),
            ).fetchall():
                stored = str(row["message_id"])
                if stored not in seen and screening_hold_message_id(stored) == bare:
                    seen.add(stored)
                    found.append(stored)
        return found

    def _park_holds_for_message_in_tx(
        self, conn: sqlite3.Connection, owner_key: str, bare_message_id: str
    ) -> int:
        """Park every bare and composite hold row for ``bare_message_id`` inside an open write."""

        self._ensure_hold_parked_column(conn)
        keys = self._matching_hold_keys(conn, owner_key, bare_message_id)
        parked = 0
        for stored in keys:
            cur = conn.execute(
                "UPDATE screening_holds SET parked = 1 WHERE owner_key = ? AND message_id = ?",
                (owner_key, stored),
            )
            parked += int(cur.rowcount or 0)
        return parked

    def _unpark_review_holds_on_epoch_advance(
        self, conn: sqlite3.Connection, owner: OwnerSnapshot, key: str, *, now: float
    ) -> None:
        """Unpark undecided review holds when policy_epoch advances so they re-screen.

        S-5: verifies ``owner_releases`` cryptographically (and corroborates
        ``owner_release_local_terminals`` for ``OWNER_RELEASE_LOCAL_TERMINAL``)
        so an unsigned/forged SQLite row cannot suppress unparking on epoch advance.
        """

        columns = {r[1] for r in conn.execute("PRAGMA table_info(screening_holds)")}
        if "parked" not in columns:
            return
        from local_operator.team_bridge.hold_release import REVIEW_HOLD_CODES

        codes = sorted(REVIEW_HOLD_CODES)
        placeholders = ",".join("?" * len(codes))
        rows = conn.execute(
            f"SELECT message_id FROM screening_holds WHERE owner_key = ? "
            f"AND COALESCE(parked, 0) = 1 AND hold_code IN ({placeholders})",
            (key, *codes),
        ).fetchall()
        if not rows:
            return
        has_terminals = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'owner_release_local_terminals'"
            ).fetchone()
            is not None
        )
        for held in rows:
            stored = str(held["message_id"])
            bare = screening_hold_message_id(stored)
            rel = self._verified_release(conn, key, bare)
            if (
                rel is not None
                and rel.get("verified") is True
                and int(rel.get("creator_generation") or -1) == int(owner.enrollment_generation)
            ):
                outcome = str(rel.get("outcome") or "")
                if outcome == "refused:body_hash_mismatch":
                    continue
                if (
                    outcome == OWNER_RELEASE_LOCAL_TERMINAL
                    and rel.get("word") == "discard"
                    and has_terminals
                ):
                    audit = conn.execute(
                        "SELECT outcome, creator_generation FROM owner_release_local_terminals "
                        "WHERE owner_key = ? AND message_id = ?",
                        (key, bare),
                    ).fetchone()
                    if (
                        audit is not None
                        and str(audit["outcome"] or "") == OWNER_RELEASE_LOCAL_TERMINAL
                        and int(audit["creator_generation"] or -1)
                        == int(owner.enrollment_generation)
                    ):
                        continue
            conn.execute(
                "UPDATE screening_holds SET parked = 0, retry_at = ? "
                "WHERE owner_key = ? AND message_id = ?",
                (float(now), key, stored),
            )

    @staticmethod
    def _breaker_has_class_column(conn: sqlite3.Connection) -> bool:
        """Whether this file's ``screening_breaker`` already has the column.

        A read-only probe: the open breaker is read on every screening cycle,
        so the write lock is taken only on the first touch after an upgrade.
        """

        return any(
            row[1] == "last_failure_class"
            for row in conn.execute("PRAGMA table_info(screening_breaker)")
        )

    @staticmethod
    def _ensure_breaker_class_column(conn: sqlite3.Connection) -> None:
        """Add ``last_failure_class`` to a ``screening_breaker`` that predates it.

        WHY: a ``breaker_open`` hold parks a message for a failure that is
        NOT its own, so the receiver status could say nothing about WHY the
        account is broken — the one fact the operator needs to fix it. The
        class of the failure that most recently advanced the breaker is kept
        here, in the SAME closed vocabulary as ``screening_holds.failure_class``
        (clamped by :func:`_closed_failure_class`), never provider prose.

        ADDITIVE AND NULLABLE, so no schema stamp moves (same rule as
        :meth:`_ensure_hold_failure_class_column`): an older binary sharing
        this state file never names it, and a pre-upgrade row reads NULL —
        "class unknown". Not in ``_V3_COLUMNS``: a table without it is not
        damaged.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_breaker)")}
        if "last_failure_class" not in columns:
            conn.execute("ALTER TABLE screening_breaker ADD COLUMN last_failure_class TEXT")

    def body_card_status(
        self, owner: OwnerSnapshot, conversation_id: str, message_id: str
    ) -> str | None:
        """What a replay owes for this admission's CARD, or ``None`` (no row).

        WHY ON THE RESERVATION (PR #3063 review M5): the reservation proves the
        hub admitted the message; only ``card_posted_at`` proves the session
        was woken for it — a fact about THIS admission's card, never inferred
        from some other row (a hold of any code once read as "card owed" and
        posted a second card). WHY THE STATE TOO (reviews m11/m15): an
        unrecorded card is owed only while the reservation is ``pending``; a
        ``claimed`` one was already taken by a body turn (:data:`CARD_POSTED`)
        and a completed or retired one answers :data:`CARD_SETTLED`.
        Live-owner fenced; a fenced
        owner reads ``None``.

        A READ THAT TAKES THE WRITE LOCK (review n6): the column is additive
        and may not exist yet on a store last opened by an older binary, so
        this runs the guarded ``ALTER`` under ``BEGIN IMMEDIATE`` first — the
        same serialised step :meth:`mark_body_card_posted` runs.
        """

        with self._connect() as conn:
            self._init(conn)
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            self._begin_write(conn)
            self._ensure_card_posted_column(conn)
            row = conn.execute(
                "SELECT state, card_posted_at FROM body_reservations WHERE owner_key = ? "
                "AND conversation_id = ? AND message_id = ?",
                (_owner_key(owner), conversation_id, message_id),
            ).fetchone()
            if row is None:
                return None
            if row["card_posted_at"] is not None:
                return CARD_POSTED
            # ``claimed`` (review m15): a body turn already took this body, so
            # the session was woken for it (a pre-upgrade card, or a mark
            # that failed). Only a ``pending`` reservation can still owe one.
            if row["state"] == "claimed":
                return CARD_POSTED
            # ``deferred`` (channel-wake triage) reads SETTLED on purpose: the
            # connector chose not to wake for it, so a replay or hold re-drive of
            # its ref must post no card either. A staggered failover wake goes
            # through :meth:`promote_staggered_reservation` first, which makes the
            # row ``pending`` (owed) before its card is handed off.
            return CARD_OWED if row["state"] == "pending" else CARD_SETTLED

    def card_handoff_bindings(
        self, owner: OwnerSnapshot, conversation_id: str, message_ids: list[str]
    ) -> dict[str, str | None]:
        """Each message's card hand-off binding, for partitioning one flush.

        Answers, per id: :data:`CARD_HANDOFF_UNRESERVED` (no row — e.g. the
        unadmitted recovery card, which has never had a reservation),
        :data:`CARD_HANDOFF_LEGACY` (NULL: provenance unknown), ``''`` (bound to
        nothing yet) or the bound ``peer-`` id. Live-owner fenced: a fenced
        owner reads every id as unreserved, so ``_deliver_card`` takes the
        historical minted-id path and :meth:`bind_card_handoff` never runs for
        it (PR #4348 security r1 S-2: this is NOT a refusal). That grants
        nothing new — base sent this card unconditionally, and the receiving
        session re-checks its own live owner fence (see ``wake.deliver_wake``) —
        it only means the identity guarantee does not cover a fenced owner.
        Takes the write lock for the guarded additive ``ALTER`` (as
        :meth:`body_card_status` does).
        """

        answer: dict[str, str | None] = {mid: CARD_HANDOFF_UNRESERVED for mid in message_ids}
        with self._connect() as conn:
            self._init(conn)
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return answer
            self._begin_write(conn)
            self._ensure_card_handoff_column(conn)
            for mid in message_ids:
                row = conn.execute(
                    "SELECT card_handoff_id FROM body_reservations WHERE owner_key = ? "
                    "AND conversation_id = ? AND message_id = ?",
                    (_owner_key(owner), conversation_id, mid),
                ).fetchone()
                if row is not None:
                    value = row["card_handoff_id"]
                    answer[mid] = CARD_HANDOFF_LEGACY if value is None else str(value)
        return answer

    def bind_card_handoff(
        self,
        owner: OwnerSnapshot,
        conversation_id: str,
        message_ids: list[str],
        *,
        designated_session: str,
        minted_id: str,
        card_record: str | None = None,
    ) -> tuple[str, bool]:
        """Bind ONE card's identity to its exact membership, before dispatch.

        Returns ``(handoff_id, replay)``. All rows unbound (``''``) → every row
        takes ``minted_id`` in this one transaction and ``replay`` is False. All
        rows already bound to the SAME id AND they are every still-owed row
        bound to it → that id, ``replay`` True; the membership is whatever rows
        carry it, so a replay can never re-label a different logical card. A
        STRICT SUBSET of an id's still-owed rows also replays that id, and the
        caller must WIDEN the card to the original one recorded at mint time
        (``card_record``, read back via :meth:`card_handoff_record`); no row is
        ever rebound to another id (see the comment in the body). Anything else
        REFUSES with a closed code and nothing is dispatched:

        * ``card_provenance_unknown`` — a legacy (NULL) row: its earlier card,
          if any, went out under an id nothing recorded, so a new id proves
          nothing and no automatic replay may run on its behalf; also a strict
          subset of an id whose original card was never recorded;
        * ``card_handoff_split`` — mixed bindings (the caller partitions first);
        * ``card_binding_mismatch`` — a row missing, not this owner's live
          credential/generation, not designated to ``designated_session``, no
          longer ``pending``, or already posted — or a still-owed SIBLING of a
          bound id that fails the same fence (widening may not carry it). The
          CURRENT bindings are checked here, at bind time, not trusted from
          when the card was buffered.

        ``minted_id`` must already be a valid ``peer-<32 hex>``; the store does
        not import the transport, so it enforces the same closed grammar itself.
        """

        if not message_ids or re.fullmatch(r"peer-[0-9a-f]{32}", minted_id or "") is None:
            raise StoreRefused("card_binding_mismatch", "handoff id")
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_card_posted_column(conn)
            self._ensure_card_handoff_column(conn)
            bound: set[str | None] = set()
            for mid in message_ids:
                row = conn.execute(
                    "SELECT credential_id, enrollment_generation, designated_session, state, "
                    "card_posted_at, card_handoff_id FROM body_reservations WHERE "
                    "owner_key = ? AND conversation_id = ? AND message_id = ?",
                    (_owner_key(owner), conversation_id, mid),
                ).fetchone()
                if (
                    row is None
                    or row["credential_id"] != owner.credential_id
                    or row["enrollment_generation"] != owner.enrollment_generation
                    or row["designated_session"] != designated_session
                    or row["state"] != "pending"
                    or row["card_posted_at"] is not None
                ):
                    raise StoreRefused("card_binding_mismatch")
                if row["card_handoff_id"] is None:
                    raise StoreRefused("card_provenance_unknown")
                bound.add(str(row["card_handoff_id"]))
            if len(bound) != 1:
                raise StoreRefused("card_handoff_split")
            (current,) = bound
            placeholders = ",".join("?" for _ in message_ids)
            if current:
                # WIDEN, NEVER SPLIT OR REKEY (PR #4348 r2: R5 / S-4 / Q2; r1:
                # R1/R2, S-1, Q1). The receiver dedups on the id alone and the
                # sender cannot know whether an earlier send under ``current``
                # committed (a refused posted marker, a kill between accept and
                # marker, a queued/timeout answer). Both earlier remedies failed
                # one side of that unknown: replaying the id for a subset could
                # commit it WITHOUT the omitted siblings (lost wake, r1), and
                # rekeying the subset to a fresh id re-sent members the first
                # card already carried (duplicate, r2). The only move that is
                # correct in BOTH worlds is to re-send the ORIGINAL card under
                # its ORIGINAL id with its ORIGINAL membership, whatever subset
                # re-entered this flush: committed -> the receiver answers
                # duplicate, truthfully covering every member; never committed
                # -> the first accept carries every member. The caller rebuilds
                # that card from the immutable ``card_handoff_card`` record
                # written when the id was minted (see
                # :meth:`card_handoff_record`), so it never waits for siblings
                # to re-buffer (a held group of 20 against a retry batch of 8
                # could otherwise never re-form) and never re-derives anything
                # from body content.
                #
                # Widening must not replay a member this owner no longer has
                # authority for: every still-pending, unposted row bound to the
                # id must pass the SAME current-authority fence the requested
                # rows just passed, or the whole card is refused (an honest
                # hold, nothing dispatched). Rows that left ``pending`` need no
                # card and do not block it; posted rows are already settled.
                siblings = conn.execute(
                    "SELECT message_id, credential_id, enrollment_generation, "
                    "designated_session, card_handoff_card FROM body_reservations "
                    "WHERE owner_key = ? AND conversation_id = ? AND card_handoff_id = ? "
                    "AND state = 'pending' AND card_posted_at IS NULL",
                    (_owner_key(owner), conversation_id, current),
                ).fetchall()
                for sib in siblings:
                    if (
                        sib["credential_id"] != owner.credential_id
                        or sib["enrollment_generation"] != owner.enrollment_generation
                        or sib["designated_session"] != designated_session
                    ):
                        raise StoreRefused("card_binding_mismatch")
                owed = {str(sib["message_id"]) for sib in siblings}
                records = {sib["card_handoff_card"] for sib in siblings}
                if not owed <= set(message_ids) and (len(records) != 1 or None in records):
                    # A strict subset whose original card cannot be rebuilt (a
                    # row bound before the record existed): neither replaying a
                    # narrower card nor minting a replacement is provably safe,
                    # so hold it visibly for the owner instead of guessing.
                    raise StoreRefused("card_provenance_unknown")
                return current, True
            conn.execute(
                "UPDATE body_reservations SET card_handoff_id = ?, card_handoff_card = ? "
                f"WHERE owner_key = ? AND conversation_id = ? AND message_id IN ({placeholders}) "
                "AND card_handoff_id = ''",
                (minted_id, card_record, _owner_key(owner), conversation_id, *message_ids),
            )
            return minted_id, False

    def card_handoff_record(
        self, owner: OwnerSnapshot, conversation_id: str, handoff_id: str
    ) -> str | None:
        """The immutable card recorded when ``handoff_id`` was minted, or None.

        Read AFTER :meth:`bind_card_handoff` answered ``replay`` (a separate
        read is safe: the record is written once, in the minting UPDATE, and no
        code path rewrites it). None when no row carries a record, or when rows
        bound to the id disagree \u2014 drift the caller must not paper over.
        Live-owner fenced like the bind itself.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_card_handoff_column(conn)
            values = {
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT card_handoff_card FROM body_reservations "
                    "WHERE owner_key = ? AND conversation_id = ? AND card_handoff_id = ?",
                    (_owner_key(owner), conversation_id, handoff_id),
                )
            }
        if len(values) != 1 or None in values:
            return None
        (value,) = values
        return str(value)

    def mark_body_card_posted(
        self, owner: OwnerSnapshot, conversation_id: str, message_id: str, *, now: float
    ) -> bool:
        """Record that this admission's card was handed off (set once).

        Written AFTER the hand-off returns: a stop or crash before it leaves
        the card owed (re-posted once on the replay — at-least-once, never a
        loss). Conditional on the column still being unset, so a replay never
        moves the original time. Live-owner fenced.

        NEVER on a ``deferred`` row (review r1 m1/n1): no card went out for it, and
        its card status already reads settled without the mark. Marking it used
        to break the urgent failover — a replay of a parked standby set the column
        and :meth:`promote_staggered_reservation` (which requires it unset) then
        refused, so the standby never woke — and it made ``card_posted_at`` claim a
        card the failover measurement would count.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_card_posted_column(conn)
            updated = conn.execute(
                "UPDATE body_reservations SET card_posted_at = ? WHERE owner_key = ? "
                "AND conversation_id = ? AND message_id = ? AND card_posted_at IS NULL "
                "AND state != 'deferred'",
                (float(now), _owner_key(owner), conversation_id, message_id),
            )
            return bool(updated.rowcount)

    def pending_body_reservation_for(
        self,
        owner: OwnerSnapshot,
        designated_session: str,
        *,
        now: float | None = None,
        selected: tuple[str, str] | None = None,
        exclude: frozenset[tuple[str, str]] = frozenset(),
        admitted_before: float | None = None,
        current_admission: bool = False,
    ) -> dict[str, Any] | None:
        """The OLDEST eligible row: :meth:`pending_body_reservations_for` LIMIT 1."""

        rows = self.pending_body_reservations_for(
            owner,
            designated_session,
            now=now,
            selected=selected,
            exclude=exclude,
            admitted_before=admitted_before,
            current_admission=current_admission,
            limit=1,
        )
        return rows[0] if rows else None

    def pending_body_reservations_for(
        self,
        owner: OwnerSnapshot,
        designated_session: str,
        *,
        now: float | None = None,
        selected: tuple[str, str] | None = None,
        exclude: frozenset[tuple[str, str]] = frozenset(),
        admitted_before: float | None = None,
        limit: int = 1,
        conversation_id: str | None = None,
        current_admission: bool = False,
    ) -> list[dict[str, Any]]:
        """The OLDEST pending reservations this session is designated to serve.

        ``limit``/``conversation_id`` exist for the multi-frame turn
        (``pending_turn.PendingTurnBatch``): its companions are the next woken
        rows of the PRIMARY's conversation, read through this same query so a
        companion is fenced exactly like a primary (owner, generation, serving
        session, live claims, deferred rows never selected).

        The single-row description below is unchanged for ``limit=1``:

        WHY read-only and never creating: this is the eligibility check the
        Session runs before it attaches a request transform. A check that
        could create or migrate the store would turn "is there anything to
        claim" into a write, and an absent store must mean no frame rather
        than a new file (the fail-closed law ``_connect_readonly`` enforces).

        THE BINDING IS THE ROW'S OWN, not merely the owner key's: a same-account
        re-login keeps the key and changes ``credential_id`` /
        ``enrollment_generation``, and ``active_owner`` treats that as a
        DIFFERENT owner. Matching only the key would serve the OLD generation's
        reservation under the new credential — claim, fetch and inject included
        (design S-3b).

        Oldest-first is FIFO: a message admitted earlier must not starve
        behind a newer one. A ``pending`` row qualifies, and so does a claim
        whose lease EXPIRED — otherwise a turn that died mid-flight would strand
        its message forever, and the CAS's reclaim arm could never be reached
        through this reader. A live claim belongs to another turn and is
        excluded; a completed or retired row owes nothing.

        Follow-up passes may exclude already-attempted identities and freeze an
        admission horizon, without rewriting a failed row's FIFO timestamp or
        losing its retry reason. Hydration names the selected identity through
        this SAME query so an explicit selection cannot bypass owner, session,
        generation or live-claim fencing.
        """

        moment = time.time() if now is None else float(now)
        filters: list[str] = []
        bindings: list[Any] = [
            _owner_key(owner),
            owner.credential_id,
            owner.enrollment_generation,
            designated_session,
            moment,
        ]
        if selected is not None:
            filters.append("AND conversation_id = ? AND message_id = ? ")
            bindings.extend(selected)
        if current_admission:
            # Discovery only, never a grant. A policy change can leave a long
            # prefix of retained rows. Skip them BEFORE the FIFO limit rather
            # than reopening the store and rebuilding a longer exclusion list
            # for each. The session still verifies the winner against live facts
            # and its trusted receipt, including under the turn lock.
            filters.append(
                "AND policy_epoch = (SELECT epoch FROM screening_policy p "
                "WHERE p.owner_key = body_reservations.owner_key) "
                "AND consent_version IS (SELECT e.consent_version FROM enrollments e "
                "WHERE e.owner_key = body_reservations.owner_key) "
                "AND EXISTS (SELECT 1 FROM screening_receipts r "
                "WHERE r.owner_key = body_reservations.owner_key "
                "AND r.message_id = body_reservations.message_id "
                "AND r.verdict = 'allow' AND r.body_sha256 = body_reservations.body_sha256) "
            )
        # Distinct loop names on purpose: binding ``conversation_id`` here once
        # rebound the parameter below, so ANY exclusion silently scoped the read
        # to the last excluded row's conversation and the drain skipped every
        # other conversation's rows (PR #4382 Q1).
        for excluded_conversation, excluded_message in sorted(exclude):
            filters.append("AND NOT (conversation_id = ? AND message_id = ?) ")
            bindings.extend((excluded_conversation, excluded_message))
        if admitted_before is not None:
            filters.append("AND created_at <= ? ")
            bindings.append(float(admitted_before))
        if conversation_id is not None:
            filters.append("AND conversation_id = ? ")
            bindings.append(conversation_id)
        bounded = max(1, int(limit))

        with self._connect_readonly() as conn:
            if conn is None:
                return []
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return []
            # THE ROW'S SERVING SESSION is the session it was routed to, else
            # the designated one. The designated session is therefore BLIND to a
            # routed row, which is the point: a message routed to the session
            # that asked must not also be served here. A routed row additionally
            # needs the live designation to still be the one it was stamped with
            # (a designation move kills it, as it kills an ordinary row), so a
            # stale routed row is not claimed only to drift on its first call.
            # An old-shape table (no column yet) is the designated-only predicate.
            # A CLASSED row (``wake_class`` set) is never selected through the
            # expired-claim arm: only a deferred row carries a class, and if a
            # later digest reader claims one and lets the lease lapse, that must
            # not turn it into a full turn here. Old-shape tables have no column.
            expired_arm = (
                "(state = 'claimed' AND claim_expires_at IS NOT NULL "
                "AND claim_expires_at < ?"
                + (" AND wake_class IS NULL" if self._has_wake_class_column(conn) else "")
                + ")"
            )
            if self._has_routed_session_column(conn):
                serving = (
                    "COALESCE(routed_session, designated_session) = ? "
                    "AND (routed_session IS NULL OR designated_session = "
                    "(SELECT designated_session FROM enrollments "
                    "WHERE owner_key = body_reservations.owner_key "
                    "AND enrollment_generation = body_reservations.enrollment_generation "
                    "AND state = 'committed')) "
                )
            else:
                serving = "designated_session = ? "
            # For a queue read, SQLite otherwise walks the owner's entire
            # history via the PK, including completed rows. Unary + disqualifies
            # that index term, letting both OR arms seek by state instead. It
            # also removes affinity: both the column and _owner_key are TEXT.
            # Preserve the direct PK seek for a selected identity.
            owner_column = "owner_key" if selected is not None else "+owner_key"
            return [
                dict(row)
                for row in conn.execute(
                    f"SELECT * FROM body_reservations WHERE {owner_column} = ? "
                    "AND credential_id = ? AND enrollment_generation = ? "
                    f"AND {serving}AND (state = 'pending' OR {expired_arm}) "
                    + "".join(filters)
                    + "ORDER BY created_at ASC, rowid ASC LIMIT ?",
                    [*bindings, bounded],
                ).fetchall()
            ]

    def deferred_body_reservations_for(
        self,
        owner: OwnerSnapshot,
        designated_session: str,
        *,
        limit: int,
        now: float | None = None,
        exclude: frozenset[tuple[str, str]] = frozenset(),
    ) -> list[dict[str, Any]]:
        """The NEWEST ambient-digest candidates this session could show.

        WHY a separate reader rather than a flag on the woken one: the two
        answer different questions with opposite orders. Woken rows are FIFO
        (oldest must not starve); a digest is "what has been said lately", so
        newest first, bounded by the caller.

        WHICH ROWS: ``deferred`` with ``wake_class`` ``passive`` or
        ``ambient`` — plus a digest claim whose lease EXPIRED (a turn died while
        showing it), which only this reader may re-offer: the woken reader's
        expired-claim arm skips classed rows so a digest row is never served as
        a full turn. ``staggered`` rows are EXCLUDED: one still owns a pending
        urgent-failover wake, and claiming it would make
        :meth:`promote_staggered_reservation` (``state = 'deferred'``) refuse,
        silently cancelling that wake.

        Same fencing as :meth:`pending_body_reservations_for`: read-only,
        owner/credential/generation-bound, and the row's serving session.
        """

        moment = time.time() if now is None else float(now)
        bindings: list[Any] = [
            _owner_key(owner),
            owner.credential_id,
            owner.enrollment_generation,
            designated_session,
            moment,
        ]
        filters: list[str] = []
        for excluded_conversation, excluded_message in sorted(exclude):
            filters.append("AND NOT (conversation_id = ? AND message_id = ?) ")
            bindings.extend((excluded_conversation, excluded_message))
        with self._connect_readonly() as conn:
            if conn is None or not self._has_wake_class_column(conn):
                return []
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return []
            serving = (
                "COALESCE(routed_session, designated_session) = ? "
                if self._has_routed_session_column(conn)
                else "designated_session = ? "
            )
            return [
                dict(row)
                for row in conn.execute(
                    # Same state-first queue lookup as pending_body_reservations_for.
                    "SELECT * FROM body_reservations WHERE +owner_key = ? "
                    "AND credential_id = ? AND enrollment_generation = ? "
                    f"AND {serving}AND wake_class IN ('passive', 'ambient') "
                    "AND (state = 'deferred' OR (state = 'claimed' "
                    "AND claim_expires_at IS NOT NULL AND claim_expires_at < ?)) "
                    + "".join(filters)
                    + "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                    [*bindings, max(0, int(limit))],
                ).fetchall()
            ]

    def claim_body_reservation(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        message_id: str,
        claim_token: str,
        turn_token: str,
        now: float,
        ttl: float,
    ) -> bool:
        """CAS ``pending`` (or an EXPIRED claim) into this turn's claim.

        One statement, so two consumers cannot both win: the reclaim arm is
        inside the same WHERE, which is what makes an abandoned claim
        recyclable without a separate sweep. False means someone else holds it
        and this turn must inject nothing.
        """

        self._reservation_field("claim_token", claim_token, _CLAIM_TOKEN)
        self._reservation_field("turn_token", turn_token, _CLAIM_TOKEN)

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_wake_class_column(conn)
            # Same expired-claim exclusion as ``pending_body_reservation_for``.
            cursor = conn.execute(
                "UPDATE body_reservations SET state = 'claimed', claim_token = ?, "
                "turn_token = ?, claim_expires_at = ?, attempts = attempts + 1, "
                "updated_at = ? WHERE owner_key = ? AND conversation_id = ? "
                "AND message_id = ? AND (state = 'pending' OR "
                "(state = 'claimed' AND claim_expires_at IS NOT NULL "
                "AND claim_expires_at < ? AND wake_class IS NULL))",
                (
                    claim_token,
                    turn_token,
                    float(now) + float(ttl),
                    float(now),
                    _owner_key(owner),
                    conversation_id,
                    message_id,
                    float(now),
                ),
            )
            return cursor.rowcount == 1

    def claim_digest_reservation(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        message_id: str,
        claim_token: str,
        turn_token: str,
        now: float,
        ttl: float,
    ) -> bool:
        """CAS one ambient-digest row (deferred, or an expired digest claim).

        ``wake_class`` is KEPT on the claimed row: that is what keeps the woken
        reader's expired-claim arm (and :meth:`claim_body_reservation`'s) from
        ever turning a digest row into a full turn, and what routes its
        release through :meth:`release_digest_claim` rather than to
        ``pending``. Renew/complete are the ordinary claim-guarded ones.
        """

        self._reservation_field("claim_token", claim_token, _CLAIM_TOKEN)
        self._reservation_field("turn_token", turn_token, _CLAIM_TOKEN)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_wake_class_column(conn)
            cursor = conn.execute(
                "UPDATE body_reservations SET state = 'claimed', claim_token = ?, "
                "turn_token = ?, claim_expires_at = ?, attempts = attempts + 1, "
                "updated_at = ? WHERE owner_key = ? AND conversation_id = ? "
                "AND message_id = ? AND wake_class IN ('passive', 'ambient') "
                "AND (state = 'deferred' OR (state = 'claimed' "
                "AND claim_expires_at IS NOT NULL AND claim_expires_at < ?))",
                (
                    claim_token,
                    turn_token,
                    float(now) + float(ttl),
                    float(now),
                    _owner_key(owner),
                    conversation_id,
                    message_id,
                    float(now),
                ),
            )
            return cursor.rowcount == 1

    def release_digest_claim(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        message_id: str,
        claim_token: str,
        reason: str,
        now: float,
        max_attempts: int = DIGEST_MAX_ATTEMPTS,
        count_attempt: bool = True,
    ) -> bool:
        """Return a digest claim to ``deferred`` — NEVER to ``pending``.

        :meth:`release_body_claim` writes ``pending``, which would turn an
        ambient post nobody was woken for into a full turn of its own (#4377
        review, adjacent note). After ``max_attempts`` claims the row is
        retired ``ambient_not_shown`` instead: a digest that keeps failing
        (capacity, drift) must not ride every later turn forever, and the post
        stays readable through ``channel_history``.

        ``count_attempt=False`` un-counts the claim: the row was claimed but
        then dropped for the digest's own bounds before any request carried it,
        which is not a failed showing and must not age it toward retirement.
        """

        self._reservation_field("claim_token", claim_token, _CLAIM_TOKEN)
        refund = 0 if count_attempt else 1
        if reason not in BODY_HOLD_REASONS:
            raise StoreRefused("invalid_body_reason", "reason")
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_wake_class_column(conn)
            cursor = conn.execute(
                "UPDATE body_reservations SET "
                "state = CASE WHEN attempts - ? >= ? THEN 'retired' ELSE 'deferred' END, "
                "terminal_code = CASE WHEN attempts - ? >= ? THEN 'ambient_not_shown' "
                "ELSE terminal_code END, attempts = MAX(0, attempts - ?), "
                "claim_token = NULL, turn_token = NULL, claim_expires_at = NULL, "
                "last_error = ?, updated_at = ? WHERE owner_key = ? "
                "AND conversation_id = ? AND message_id = ? AND state = 'claimed' "
                "AND claim_token = ? AND wake_class IS NOT NULL",
                (
                    refund,
                    int(max_attempts),
                    refund,
                    int(max_attempts),
                    refund,
                    reason,
                    float(now),
                    _owner_key(owner),
                    conversation_id,
                    message_id,
                    claim_token,
                ),
            )
            return cursor.rowcount == 1

    def renew_body_claim(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        message_id: str,
        claim_token: str,
        turn_token: str,
        now: float,
        ttl: float,
    ) -> bool:
        """Extend THIS turn's claim. False means the claim was lost."""

        self._reservation_field("claim_token", claim_token, _CLAIM_TOKEN)
        # ONE grammar, shared with claim: a token the store accepted must
        # also be renewable, or a colon-bearing connector token is written
        # and then never extendable (M4).
        self._reservation_field("turn_token", turn_token, _CLAIM_TOKEN)

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            cursor = conn.execute(
                "UPDATE body_reservations SET claim_expires_at = ?, updated_at = ?"
                "WHERE owner_key = ? AND conversation_id = ? AND message_id = ? "
                "AND state = 'claimed' AND claim_token = ? AND turn_token = ?",
                (
                    float(now) + float(ttl),
                    float(now),
                    _owner_key(owner),
                    conversation_id,
                    message_id,
                    claim_token,
                    turn_token,
                ),
            )
            return cursor.rowcount == 1

    def release_body_claim(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        message_id: str,
        claim_token: str,
        reason: str,
        now: float,
    ) -> bool:
        """Return a claim to ``pending`` with its reason recorded.

        Used for refusals that are NOT terminal (an unverified admission read,
        a capacity refusal). A lost token is a no-op: the row belongs to
        whoever holds it now.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._reservation_field("claim_token", claim_token, _CLAIM_TOKEN)
            if reason not in BODY_HOLD_REASONS:
                # Refuse, never truncate: a truncated free-form reason is still
                # third-party text in a durable row (B2).
                # The value itself is NOT echoed: it is caller text, and this path exists
                # precisely because caller text must not travel.
                raise StoreRefused("invalid_body_reason", "reason")
            cursor = conn.execute(
                "UPDATE body_reservations SET state = 'pending', claim_token = NULL, "
                "turn_token = NULL, claim_expires_at = NULL, last_error = ?, "
                "updated_at = ? WHERE owner_key = ? AND conversation_id = ? "
                "AND message_id = ? AND state = 'claimed' AND claim_token = ?",
                (
                    reason,
                    float(now),
                    _owner_key(owner),
                    conversation_id,
                    message_id,
                    claim_token,
                ),
            )
            return cursor.rowcount == 1

    def complete_body_reservation(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        message_id: str,
        claim_token: str,
        entry_id: str,
        now: float,
    ) -> bool:
        """Record durable completion, guarded by the claim token.

        Zero rows is NOT an error and NOT a completion: a turn that lost its
        claim must not write ``completed`` over a row another turn is serving.
        """

        self._reservation_field("claim_token", claim_token, _CLAIM_TOKEN)
        self._reservation_field("entry_id", entry_id, _ENTRY_ID)

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            # A completed row must not retain a live claim capability: the
            # tokens are cleared here, not left for a later reader to ignore.
            cursor = conn.execute(
                "UPDATE body_reservations SET state = 'completed', "
                "completed_entry_id = ?, terminal_code = NULL, last_error = NULL, "
                "claim_token = NULL, turn_token = NULL, claim_expires_at = NULL, "
                "updated_at = ? WHERE owner_key = ? AND conversation_id = ? "
                "AND message_id = ? AND state = 'claimed' AND claim_token = ?",
                (
                    entry_id,
                    float(now),
                    _owner_key(owner),
                    conversation_id,
                    message_id,
                    claim_token,
                ),
            )
            return cursor.rowcount == 1

    def retire_body_reservation(
        self,
        owner: OwnerSnapshot,
        *,
        conversation_id: str,
        message_id: str,
        terminal_code: str,
        now: float,
    ) -> bool:
        """End a reservation with a recorded reason. Never silent."""

        # Only settle_read_body_reservations verifies a read. This generic writer
        # can replace an earlier revocation, so it must never mint that proof.
        if terminal_code == "read_in_session" or terminal_code not in BODY_TERMINAL_CODES:
            raise StoreRefused("invalid_terminal_code", terminal_code)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            cursor = conn.execute(
                "UPDATE body_reservations SET state = 'retired', terminal_code = ?, "
                "claim_token = NULL, turn_token = NULL, claim_expires_at = NULL, "
                "updated_at = ? WHERE owner_key = ? AND conversation_id = ? "
                "AND message_id = ? AND state != 'completed'",
                (
                    terminal_code,
                    float(now),
                    _owner_key(owner),
                    conversation_id,
                    message_id,
                ),
            )
            return cursor.rowcount == 1

    def settle_read_body_reservations(
        self,
        owner: OwnerSnapshot,
        session_id: str,
        *,
        conversation_id: str,
        read_bodies: Mapping[str, str],
        now: float,
        already_read: set[str] | None = None,
    ) -> list[str]:
        """Retire reservations whose screened body ``session_id`` just read itself.

        INVARIANT: a session that already holds the screened body must not be
        handed it again in a second turn (that re-bills it and risks a double
        reply). ``read_bodies`` maps ``message_id`` -> sha256 of the body a read
        tool actually returned NON-NULL (the hub serves a body only for a message
        this endpoint admitted). Settled with ``read_in_session``, never silently
        and never as ``completed`` (no body frame was injected).

        WHAT THIS CAN NEVER DO, each by a predicate on the UPDATE itself:

        * it settles the EXACT ``(owner, conversation_id, message_id)`` rows named,
          for the live generation and credential, and only rows ``session_id``
          itself serves (routed session, else designated) — never another
          session's, never "everything up to seq N";
        * the returned body must hash to the reservation's own ``body_sha256``:
          the text the session read is the text screening admitted;
        * only after the card was handed off (``card_posted_at``): this never
          changes WHEN a card posts, it only stops a presented one being re-served;
        * only an unclaimed row (``pending``, or a claim whose lease EXPIRED — the
          reader's own eligibility). A live body turn's claim is untouched; it
          completes normally and this call is a no-op, and if this wins first the
          turn's claim finds nothing pending. ``deferred`` rows stay the digest's.

        Returns only newly settled ids. The read-only probe can also report
        exact re-reads via ``already_read``: a fresh runtime can recover the
        thread without rewriting the row, counting another settle or waking.
        """

        wanted = {mid: digest for mid, digest in read_bodies.items() if mid and digest}
        if not wanted:
            return []
        moment = float(now)

        def serving_predicate(conn: sqlite3.Connection) -> str:
            # An old-shape table (no routed column) is designated-only, exactly
            # like the eligibility reader.
            if self._has_routed_session_column(conn):
                return "COALESCE(routed_session, designated_session) = ? "
            return "designated_session = ? "

        def expired_arm(conn: sqlite3.Connection) -> str:
            return (
                "(state = 'claimed' AND claim_expires_at IS NOT NULL AND claim_expires_at < ?"
                + (" AND wake_class IS NULL" if self._has_wake_class_column(conn) else "")
                + ")"
            )

        def has_card_column(conn: sqlite3.Connection) -> bool:
            return any(
                row[1] == "card_posted_at"
                for row in conn.execute("PRAGMA table_info(body_reservations)")
            )

        select = (
            "SELECT state FROM body_reservations WHERE owner_key = ? AND credential_id = ? "
            "AND enrollment_generation = ? AND conversation_id = ? AND message_id = ? "
            "AND body_sha256 = ? AND card_posted_at IS NOT NULL AND {serving}"
            "AND (state = 'pending' OR {expired} "
            "OR (state = 'retired' AND terminal_code = 'read_in_session')) LIMIT 1"
        )
        with self._connect_readonly() as probe:
            if probe is None or not has_card_column(probe):
                return []
            if self._live_generation(probe, owner) != owner.enrollment_generation:
                return []
            probe_sql = select.format(serving=serving_predicate(probe), expired=expired_arm(probe))
            needs_write = False
            for message_id, digest in wanted.items():
                row = probe.execute(
                    probe_sql,
                    (
                        _owner_key(owner),
                        owner.credential_id,
                        owner.enrollment_generation,
                        conversation_id,
                        message_id,
                        digest,
                        session_id,
                        moment,
                    ),
                ).fetchone()
                if row is None:
                    continue
                if row["state"] == "retired":
                    if already_read is not None:
                        already_read.add(message_id)
                else:
                    needs_write = True
            if not needs_write:
                return []

        settled: list[str] = []
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            if not has_card_column(conn):
                return []
            update = (
                "UPDATE body_reservations SET state = 'retired', "
                "terminal_code = 'read_in_session', claim_token = NULL, "
                "turn_token = NULL, claim_expires_at = NULL, updated_at = ? "
                "WHERE owner_key = ? AND credential_id = ? AND enrollment_generation = ? "
                "AND conversation_id = ? AND message_id = ? AND body_sha256 = ? "
                "AND card_posted_at IS NOT NULL AND "
                + serving_predicate(conn)
                + "AND (state = 'pending' OR "
                + expired_arm(conn)
                + ")"
            )
            for message_id, digest in wanted.items():
                cursor = conn.execute(
                    update,
                    (
                        moment,
                        _owner_key(owner),
                        owner.credential_id,
                        owner.enrollment_generation,
                        conversation_id,
                        message_id,
                        digest,
                        session_id,
                        moment,
                    ),
                )
                if cursor.rowcount == 1:
                    settled.append(message_id)
        return settled

    def per_call_admission_state(
        self,
        owner: OwnerSnapshot,
        designated_session: str,
        *,
        reservation: tuple[str, str] | None = None,
    ) -> dict[str, Any] | None:
        """The four local facts one provider call must still satisfy.

        WHY one method: the individual accessors open their own connection
        each, so four calls per provider step would multiply the busy-handler
        wait. This reads them over ONE read-only connection, never creates the
        file (``_connect_readonly``), and never migrates.

        ``None`` means "could not verify" — an absent store, a fenced owner,
        no row. Callers treat it as drift and send the request without the
        frame; it is never evidence of withdrawal (design S-24).

        ``reservation`` is the ``(conversation_id, message_id)`` the caller holds
        a claim on. ``designation_matches`` is true when the caller IS the live
        designation, and ALSO when the row was routed to the caller while the
        live designation is still the one the connector stamped on it — the two
        facts the routed session's authority consists of. Without ``reservation``
        the answer is the designated-only one, exactly as before.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return None
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            row = conn.execute(
                "SELECT consent_version, designated_session FROM enrollments "
                "WHERE owner_key = ? AND enrollment_generation = ?",
                (_owner_key(owner), owner.enrollment_generation),
            ).fetchone()
            if row is None:
                return None
            live_designation = row["designated_session"]
            if not isinstance(live_designation, str) or not live_designation:
                return None
            policy = conn.execute(
                "SELECT epoch FROM screening_policy WHERE owner_key = ?",
                (_owner_key(owner),),
            ).fetchone()
            consent_version = row["consent_version"]
            matches = live_designation == designated_session
            if not matches and reservation is not None and self._has_routed_session_column(conn):
                routed = conn.execute(
                    "SELECT routed_session, designated_session FROM body_reservations "
                    "WHERE owner_key = ? AND conversation_id = ? AND message_id = ?",
                    (_owner_key(owner), reservation[0], reservation[1]),
                ).fetchone()
                matches = (
                    routed is not None
                    and routed["routed_session"] == designated_session
                    and routed["designated_session"] == live_designation
                )
            return {
                "owner_live": True,
                "designated_session": live_designation,
                "designation_matches": matches,
                "policy_epoch": int(policy["epoch"]) if policy is not None else None,
                "consent_version": (consent_version if isinstance(consent_version, str) else None),
            }

    def screening_hold_readonly(
        self, owner: OwnerSnapshot, message_id: str
    ) -> dict[str, Any] | None:
        """The durable hold row for one message, read-only (R-1).

        The same row :meth:`screening_hold` reads, minus the write. The caller
        renders ``hold_code``/``retry_at`` only; the screener's own reason has no
        column here and is never read.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return None
            # An older in-flight full key maps to its exact migrated alias,
            # never to the canonical sibling. Before migration, read the raw
            # key as-is; this surface must not create or upgrade the store.
            version = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            lookup = (
                _contentless_delivery_key(str(message_id))
                if version is not None and version[0] == str(SCHEMA_VERSION)
                else str(message_id)
            )
            row = _screening_hold_row(conn, _owner_key(owner), lookup, str(message_id))
            if row is None:
                return None
            return {
                "hold_code": row["hold_code"],
                "retry_at": row["retry_at"],
                "created_at": row["created_at"],
            }

    def content_proof_readonly(
        self, owner: OwnerSnapshot, message_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        """The native content-admission proof for these messages, ONE snapshot (S-RSA-3).

        WHY ONE READ TRANSACTION. Admission has to be decided over a single
        linearized moment: policy, receipt and the confirmed read intent read at
        three different times could be assembled into a decision no single
        moment authorized — the reviewer's own S-RSA-3 construction. So this
        opens ONE read-only connection, begins ONE deferred transaction and reads
        the owner's policy row plus the three per-message rows inside it. The
        DECISION stays pure (:func:`~local_operator.team_bridge.read_context.
        admit_read_content`); this method only fetches.

        ZERO WRITES, structurally: :meth:`_connect_readonly` never creates,
        migrates or repairs the store, and this transaction is read-only by
        construction. An ABSENT store answers every id with an entry whose fields
        are all ``None`` — "nothing enrolled" is not an error, and a reader must
        never be handed a database created to explain its own absence.

        The claim is the LOGICAL one of the read-only block above (M-10): no
        table row and no main-file byte changes, and no database is created.
        SQLite's own ``-wal``/``-shm`` SIDE FILES may appear when the store is in
        WAL mode — a reader of a WAL database needs them, they are not this
        slice's write, and a strict whole-tree hash therefore moves where the
        table digest does not (review Q-3). ``immutable=1`` would suppress them
        and is deliberately NOT used: it asserts that nobody writes this store at
        all, which is false for a database the connector owns, and SQLite
        documents the reads as undefined once that assertion breaks.

        The intent's persisted ``categories`` are DECODED here (a list on
        success, ``None`` when the stored text is not the array it must be): the
        caller compares tuples, and text that cannot be decoded is not a mismatch
        to explain — it is proof that cannot admit.
        """

        ids = [str(message_id) for message_id in message_ids]
        # Every requested id gets an ENTRY, always: the caller decides one row's
        # content, and "no proof" is a field being None rather than a missing key
        # it would have to distinguish from a bug.
        snapshot: dict[str, dict[str, Any]] = {
            message_id: {"policy": None, "receipt": None, "intent": None, "hold": None}
            for message_id in ids
        }
        with self._connect_readonly() as conn:
            if conn is None:
                return snapshot
            # DEFERRED, and deliberately: no writer can be blocked by a read,
            # while every SELECT below sees one consistent database image (a
            # writer that commits mid-snapshot would otherwise be half-visible).
            conn.execute("BEGIN")
            key = _owner_key(owner)
            # ``*`` rather than a column list: this read-only connection may
            # face a store that predates ``approved_serving`` (a reader never
            # ALTERs), and ``receipt_authority`` reads it with ``.get`` so an
            # absent column means ``{default_model}`` only.
            policy_row = conn.execute(
                "SELECT * FROM screening_policy WHERE owner_key = ?",
                (key,),
            ).fetchone()
            policy = dict(policy_row) if policy_row is not None else None
            for message_id in ids:
                receipt_row = conn.execute(
                    "SELECT * FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
                    (key, message_id),
                ).fetchone()
                intent_row = conn.execute(
                    "SELECT * FROM ack_intents WHERE owner_key = ? AND message_id = ? "
                    "AND target = 'read'",
                    (key, message_id),
                ).fetchone()
                # Same connection, same deferred transaction: a conversation
                # hold stored under its feed ref is part of this one snapshot.
                hold_row = _screening_hold_row(conn, key, message_id, message_id)
                if hold_row is not None:
                    hold_row = {
                        "hold_code": hold_row["hold_code"],
                        "retry_at": hold_row["retry_at"],
                        "created_at": hold_row["created_at"],
                    }
                intent = dict(intent_row) if intent_row is not None else None
                if intent is not None:
                    intent["categories"] = _decode_intent_categories(intent.get("categories"))
                snapshot[message_id] = {
                    "policy": policy,
                    "receipt": dict(receipt_row) if receipt_row is not None else None,
                    "intent": intent,
                    "hold": dict(hold_row) if hold_row is not None else None,
                    # B4b: read only for an owner-release receipt, and verified
                    # cryptographically here, in-process (never a stored flag).
                    "release": (
                        self._verified_release(conn, key, message_id)
                        if receipt_row is not None
                        and receipt_row["template_sha256"] == _owner_release_sha256()
                        else None
                    ),
                }
            return snapshot

    def resolve_owner(
        self,
        *,
        credential_id: int,
        account_id: str,
        tenant_id: str,
        endpoint_id: str,
        canonical_base_url: str | None = None,
    ) -> OwnerSnapshot | None:
        """EXACT full-namespace resolution — the multi-org-safe selector.

        Every field of the namespace is required (the base URL is compared
        when given): a caller that can name the whole namespace gets exactly
        the row it named, and partial-credential ambiguity stays with
        :meth:`active_owner`'s refusal. Dispatch guards use THIS selector, so
        a future multi-namespace store cannot dispatch through a lookup that
        guessed between tenants; other namespaces' rows are retained, never
        globalized away.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                rows = conn.execute(
                    "SELECT * FROM enrollments WHERE state = 'committed' "
                    "AND credential_id = ? AND account_id = ? AND tenant_id = ? "
                    "AND endpoint_id = ?",
                    (credential_id, account_id, tenant_id, endpoint_id),
                ).fetchall()
                if canonical_base_url is not None:
                    rows = [r for r in rows if r["canonical_base_url"] == canonical_base_url]
                if len(rows) != 1:
                    return None
                return _owner_from_row(rows[0])
        except StoreRefused:
            return None
        except sqlite3.Error:
            return None

    def commit_enrollment(
        self,
        owner: OwnerSnapshot,
        receipt: OwnerReceipt,
        *,
        cos_session_id: str | None = None,
        require_no_owner: bool = False,
        expected_credential_id: int | None = None,
        heal_trigger: str | None = None,
    ) -> None:
        """Atomically commit authority: exact owner + server consent receipt.

        This is H2's SEAM. H4 calls it only after the real captured-owner
        consent flow succeeded; a generic ``{enabled, session}`` preference
        has no path here, and a failed consent flow cannot produce a receipt.

        ``require_no_owner`` is the one-owner rule the settings commit needs,
        enforced INSIDE this transaction rather than by a caller that counts
        first and inserts afterwards. That caller-side shape was atomic only
        while both steps ran on the event loop; once the commit moved to a
        worker thread, two enables on a fresh store could both see zero owners
        and both insert — a two-row store answers ``active_owner() is None``
        forever, which is a dark bridge that never heals (review R2-2, measured
        3/40). Under ``BEGIN IMMEDIATE`` the count and the insert cannot
        interleave, and it closes the cross-process case too (a second `lop`
        process), which no in-process lock could have.

        ``expected_credential_id`` + ``heal_trigger`` are the SAME-ACCOUNT
        CREDENTIAL HEAL (``team_bridge.heal``): a sign-in to the same Radient
        account landed on a new credential row, and the committed pin still
        names the old one, so every bridge call answers "sign in" to someone
        who is. The heal is NOT a new consent — it moves which local row
        carries the same account's bearer — so everything authority-bearing is
        re-checked HERE, under the write lock, against the row being replaced:
        the committed row must still name ``expected_credential_id`` and the
        same account/tenant/endpoint/hub, and the receipt and designation the
        caller read must still be the stored ones. Any difference is
        ``owner_moved`` (a concurrent re-enrolment, a Turn-off, an edited
        designation) and nothing is written. The designation is carried
        because ``designated_session`` is written from ``cos_session_id``
        below and ``_reservation`` filters on it: a heal that dropped it would
        silently end wake delivery. The audit receipt row commits in the same
        transaction as the re-point, so neither exists without the other.
        """

        owner.validated()
        if (expected_credential_id is None) != (heal_trigger is None):
            raise StoreRefused("invalid_heal", "a heal names both the old pin and its trigger")
        if not receipt.consent_version.strip() or not receipt.consent_ref.strip():
            raise StoreRefused("invalid_receipt", "consent receipt must name version + ref")
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            if require_no_owner:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM enrollments WHERE state = 'committed'"
                ).fetchone()
                if row is not None and int(row["n"]) != 0:
                    # The message names the rule, not the caller: a different
                    # owner needs an explicit re-enrolment, and an AMBIGUOUS
                    # store must never receive a third row.
                    # NOT ``already_owned``: that is #3027's CLIENT outcome
                    # meaning "this machine holds THIS endpoint", and reusing
                    # the name at the store invites forwarding this refusal as
                    # that code, which would report another owner's row as ours
                    # (review R3 M1).
                    raise StoreRefused(
                        "owner_present",
                        "this machine already holds a committed owner",
                    )
            existing = conn.execute(
                "SELECT * FROM enrollments WHERE owner_key = ?",
                (_owner_key(owner),),
            ).fetchone()
            if expected_credential_id is not None and (
                existing is None
                or existing["state"] != "committed"
                or int(existing["credential_id"]) != expected_credential_id
                or existing["account_id"] != owner.account_id
                or existing["tenant_id"] != owner.tenant_id
                or existing["endpoint_id"] != owner.endpoint_id
                or existing["canonical_base_url"] != owner.canonical_base_url
                or existing["consent_version"] != receipt.consent_version
                or existing["consent_ref"] != receipt.consent_ref
                or existing["designated_session"] != cos_session_id
            ):
                raise StoreRefused("owner_moved", "the enrollment changed since the heal read it")
            if (
                existing is not None
                and existing["state"] == "committed"
                and int(existing["enrollment_generation"]) >= owner.enrollment_generation
            ):
                # Monotonic fence: a re-commit at or below the live generation
                # would silently roll authority backwards past invalidate()
                # (QA H2-Q5 / reviewer R3). Going backwards needs a deliberate
                # operator act outside this seam, not a stale caller.
                raise StoreRefused(
                    "stale_enrollment",
                    "a commit must carry a strictly greater generation than the live one",
                )
            conn.execute(
                "INSERT OR REPLACE INTO enrollments (owner_key, credential_id, account_id, "
                "tenant_id, endpoint_id, canonical_base_url, enrollment_generation, "
                "consent_version, consent_ref, designated_session, state) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,'committed')",
                (
                    _owner_key(owner),
                    owner.credential_id,
                    owner.account_id,
                    owner.tenant_id,
                    owner.endpoint_id,
                    owner.canonical_base_url,
                    owner.enrollment_generation,
                    receipt.consent_version,
                    receipt.consent_ref,
                    cos_session_id,
                ),
            )
            conn.execute("INSERT OR IGNORE INTO sync (owner_key) VALUES (?)", (_owner_key(owner),))
            if heal_trigger is not None and existing is not None:
                # Created here, not in ``_CORE_SCHEMA``: a stamped store never
                # re-runs that DDL (``_init_layout`` VERIFIES and returns), so a
                # table declared only there would exist on fresh stores alone —
                # exactly not the broken installs this receipt is for. Plain
                # ``execute`` keeps it inside this transaction (``executescript``
                # would commit it). Additive and optional — nothing verifies or
                # reads it on open — so no ``schema_version`` move.
                conn.execute(_CREDENTIAL_HEALS_DDL)
                conn.execute(
                    "INSERT INTO credential_heals (owner_key, old_credential_id, "
                    "new_credential_id, enrollment_generation, account_id, trigger, at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (
                        _owner_key(owner),
                        int(existing["credential_id"]),
                        owner.credential_id,
                        owner.enrollment_generation,
                        owner.account_id,
                        heal_trigger,
                        time.time(),
                    ),
                )
            # A generation bump makes every reservation bound to an older
            # credential/generation permanently unclaimable: ``owner_key`` is
            # unchanged across a same-account re-login, so nothing else will
            # ever match those rows. Retiring them HERE — at the one moment the
            # new generation becomes live, inside the same transaction — is what
            # stops them sitting ``pending`` with no live owner (S-3b).
            conn.execute(
                "UPDATE body_reservations SET state = 'retired', "
                "terminal_code = 'binding_mismatch', last_error = NULL, "
                "claim_token = NULL, turn_token = NULL, claim_expires_at = NULL, "
                "updated_at = ? WHERE owner_key = ? "
                "AND (credential_id != ? OR enrollment_generation != ?) "
                "AND state IN ('pending', 'claimed', 'deferred')",
                (
                    time.time(),
                    _owner_key(owner),
                    owner.credential_id,
                    owner.enrollment_generation,
                ),
            )
        # Display-only bodies belong to the namespace that received them. An
        # enrollment under any OTHER namespace (account switch, re-enrol on
        # another tenant/endpoint/hub) must not inherit them; the same owner's
        # re-commit (heal, generation bump) keeps its own. After the commit,
        # never inside it: the display store is a separate file and a failed
        # purge must not roll back authority.
        from .display_bodies import DisplayBodyStore

        DisplayBodyStore(self.config_dir).purge(keep_owner_key=_owner_key(owner))

    def invalidate(self, owner: OwnerSnapshot) -> int:
        """Fence pending results/claims and bump the generation. Returns it.

        Fences (marks ``pending_reconciliation``) rather than erases: an
        already-SENT remote mutation cannot be recalled, so its refs-only
        uncertain state stays under the OLD owner for explicit reconciliation.
        No approval/denial, no server history change, no sibling selection.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            new_generation = owner.enrollment_generation + 1
            conn.execute(
                "UPDATE enrollments SET enrollment_generation = ? WHERE owner_key = ?",
                (new_generation, _owner_key(owner)),
            )
            conn.execute(
                "UPDATE claims SET state = 'fenced' WHERE owner_key = ? AND state = 'held'",
                (_owner_key(owner),),
            )
            return new_generation

    # -- sync / inbox --------------------------------------------------------

    @staticmethod
    def _check_binding(owner: OwnerSnapshot, ref: MessageRef) -> None:
        """The item must be addressed to THIS owner before anything persists.

        The recipient endpoint is mandatory and exact; the account is compared
        when the server serves one. A missing or foreign binding refuses — an
        item addressed elsewhere is not this owner's delivery however the
        tenant reads (QA H2-Q1 / reviewer R4).
        """

        if ref.recipient_endpoint_id != owner.endpoint_id:
            raise StoreRefused(
                "wrong_recipient", "item recipient endpoint differs from (or is missing for) owner"
            )
        if ref.recipient_account_id is not None and ref.recipient_account_id != owner.account_id:
            raise StoreRefused("wrong_recipient", "item recipient account differs from owner")

    def merge_page(
        self, owner: OwnerSnapshot, refs: Sequence[MessageRef], cursor: InboxCursor | None
    ) -> None:
        """Persist a page's refs + checkpoint in ONE transaction.

        ``cursor`` is the server's NEXT cursor (``None`` = last page). Refs
        were already projected (no content); this method stores the whitelist
        columns only. A page that arrives after an invalidation is refused by
        the generation check. Each ref must bind to THIS owner (tenant,
        recipient endpoint, and recipient account when served): a foreign or
        unbound item refuses the whole page atomically — the caller may then
        retry under the new enrollment explicitly.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            for ref in refs:
                if ref.tenant_id != owner.tenant_id:
                    raise StoreRefused("wrong_tenant", "item tenant differs from owner")
                self._check_binding(owner, ref)
                conn.execute(
                    "INSERT OR REPLACE INTO deliveries (owner_key, message_id, thread_id, "
                    "tenant_id, seq, msg_type, origin, sender_account_id, sender_endpoint_id, "
                    "recipient_account_id, recipient_endpoint_id, body_hash, delivery_state, "
                    "state_at, request_state, request_expires_at, request_ref) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        _owner_key(owner),
                        ref.message_id,
                        ref.thread_id,
                        ref.tenant_id,
                        ref.seq,
                        ref.message_type,
                        ref.origin,
                        ref.sender_account_id,
                        ref.sender_endpoint_id,
                        ref.recipient_account_id,
                        ref.recipient_endpoint_id,
                        ref.body_hash,
                        ref.delivery_state,
                        ref.state_at,
                        ref.request_state,
                        ref.request_expires_at,
                        ref.request_ref,
                    ),
                )
            # walk_terminal records whether the LAST merged page was terminal:
            # finish_resync's witness, so an unfinished walk cannot be marked
            # complete (QA H2-Q3).
            conn.execute(
                "UPDATE sync SET inbox_checkpoint = ?, walk_terminal = ?, "
                "last_observed_at = ? WHERE owner_key = ?",
                (
                    None if cursor is None else str(cursor),
                    1 if cursor is None else 0,
                    time.time(),
                    _owner_key(owner),
                ),
            )

    def record_feed_batch(
        self,
        owner: OwnerSnapshot,
        cursor: FeedSeq,
        event_refs: Sequence[str],
        *,
        resync_required: bool,
    ) -> None:
        """Persist refs + feed cursor in one transaction. Distinct from inbox."""

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            current = conn.execute(
                "SELECT pending_resync FROM sync WHERE owner_key = ?", (_owner_key(owner),)
            ).fetchone()
            pending = int(current["pending_resync"]) if current is not None else 0
            for ref in event_refs:
                try:
                    canonical = _contentless_delivery_key(str(ref))
                except StoreRefused:
                    # ONE ref this build cannot read must never wedge the feed.
                    # The batch is atomic, so raising here used to roll back
                    # every good ref AND the cursor; the next poll re-fetched
                    # the same page and failed the same way, forever (operator
                    # report 2026-11-10: every inbound message stuck at
                    # ``not_admitted`` behind one 8-part ref). Quarantine the
                    # bad ref as a visible hold instead and let the rest commit.
                    _quarantine_feed_ref(conn, _owner_key(owner), str(ref))
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO feed_refs (owner_key, ref, seq) VALUES (?,?,?)",
                    (_owner_key(owner), canonical, int(cursor)),
                )
            if resync_required or pending:
                # A fresh cursor may be LOWER than the stored one (the server
                # resets on ttl/gap), so this is not a compare-max rule: once
                # resync is pending, the walk owns the cursor until finished.
                conn.execute(
                    "UPDATE sync SET pending_resync = 1, walk_terminal = 0, feed_seq = ? "
                    "WHERE owner_key = ?",
                    (int(cursor), _owner_key(owner)),
                )
            else:
                conn.execute(
                    "UPDATE sync SET feed_seq = ? WHERE owner_key = ?",
                    (int(cursor), _owner_key(owner)),
                )

    def seed_feed_cursor(self, owner: OwnerSnapshot, cursor: FeedSeq) -> bool:
        """Start a NEVER-POLLED store at the hub's current feed head (review R1-2).

        WHY. F2 sends the stored cursor as-is, 0 included, so a fresh endpoint's
        first message is never skipped. But an endpoint is one per (tenant,
        account) and survives disable, so a second machine, a reinstall or a
        wiped store against an endpoint that was ALREADY used also starts at 0
        — and would replay the hub's whole retained feed (up to 7 days),
        screening and waking every message again.

        HOW THE TWO CASES ARE TOLD APART: by asking the hub for its CURRENT
        head just BEFORE this machine's enable write
        (``TeamBridgeClient._pre_enable_head``, a no-cursor read). A brand-new
        endpoint does not exist yet, so there is no head and the cursor stays
        0 — its first message (seq 1) is delivered (F2). A re-used endpoint
        answers N, so this machine starts at N: what arrived earlier is in the
        inbox (the hub's source of truth), not replayed as wakes. Reading it
        BEFORE the write (review R2-1) means a message that lands after the
        enable always carries a seq above the seed and is never skipped.

        Applied ONLY while the row is still the untouched commit default
        (``feed_seq = 0``, no refs recorded): it never lowers or moves a cursor
        a poll has already advanced. Returns whether it applied.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            key = _owner_key(owner)
            if conn.execute(
                "SELECT 1 FROM feed_refs WHERE owner_key = ? LIMIT 1", (key,)
            ).fetchone():
                return False
            updated = conn.execute(
                "UPDATE sync SET feed_seq = ? WHERE owner_key = ? AND feed_seq = 0 "
                "AND pending_resync = 0",
                (int(cursor), key),
            ).rowcount
            return bool(updated)

    def finish_resync(self, owner: OwnerSnapshot, snapshot_checkpoint: InboxCursor) -> None:
        """Complete ONLY when a walk actually reached a terminal page.

        The witness: a resync is pending AND the LAST merged page was
        terminal (``walk_terminal``). The walk itself is H4's (it drives the
        pagination loop); H2 owns both the bookkeeping and this guard, so a
        caller that calls finish early — QA's secondary probe deliberately
        did — is REFUSED rather than silently recording an unfinished
        checkpoint. The baseline ``snapshot_checkpoint`` (captured before the
        walk) becomes the new resume point so arrivals during the walk are
        not skipped.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            row = conn.execute(
                "SELECT pending_resync, walk_terminal FROM sync WHERE owner_key = ?",
                (_owner_key(owner),),
            ).fetchone()
            if row is None or not int(row["pending_resync"]) or not int(row["walk_terminal"]):
                raise StoreRefused(
                    "walk_incomplete",
                    "resync may complete only after every page was merged through a terminal page",
                )
            conn.execute(
                "UPDATE sync SET pending_resync = 0, inbox_checkpoint = ?, "
                "walk_generation = walk_generation + 1, last_observed_at = ? "
                "WHERE owner_key = ?",
                (str(snapshot_checkpoint), time.time(), _owner_key(owner)),
            )

    def sync_state(self, owner: OwnerSnapshot) -> dict[str, Any]:
        """Read-only introspection of the sync row (no authority implied)."""

        with self._connect() as conn:
            self._init(conn)
            row = conn.execute(
                "SELECT * FROM sync WHERE owner_key = ?", (_owner_key(owner),)
            ).fetchone()
            if row is None:
                return {"feed_seq": 0, "pending_resync": False, "inbox_checkpoint": None}
            return {
                "feed_seq": int(row["feed_seq"]),
                "pending_resync": bool(row["pending_resync"]),
                "inbox_checkpoint": row["inbox_checkpoint"],
            }

    # -- ack intents ---------------------------------------------------------

    def record_ack_intent(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        target: AckTarget,
        receipt: ScreeningReceipt | None,
        client_ref: str,
        *,
        identity_digest: str | None = None,
    ) -> str:
        """Write-once ack intent, recorded BEFORE any dispatch.

        ``read`` requires an allow receipt and ``blocked`` a reject receipt
        (the server refuses ``read`` without a verdict; H2 records the local
        intent with the EXACT immutable tuple it will send, so a crash between
        intent and dispatch replays identically — never a re-screen).
        Re-recording the same (owner, message, target) with the same tuple is
        idempotent; a DIFFERENT tuple is refused as a write-once conflict.

        ``working``/``done`` (the receiving agent's own progress, posted by
        ``bridge(op="ack")``) take NO receipt and refuse one: the hub checks
        the allow verdict it stored at ``read``, so the intent is just the
        write-once (message, target, client_ref) row whose ref a crash replay
        must reuse. Their tuple columns stay NULL, which ``_intent_dict``
        reads back as ``receipt=None``.
        """

        if target not in ACK_TARGETS:
            raise StoreRefused("invalid_target", f"ack target {target!r}")
        if target not in RECEIPT_ACK_TARGETS:
            if receipt is not None:
                raise StoreRefused(
                    "receipt_not_allowed",
                    f"{target} carries no screening receipt; the hub checks its stored verdict",
                )
        elif receipt is None or receipt.verdict != ("allow" if target == "read" else "reject"):
            raise StoreRefused("receipt_required", f"{target} needs a matching screening receipt")
        try:
            # The FULL immutable tuple is validated before anything is
            # persisted: a malformed hash/model/prompt is not "evidence with
            # gaps", it is not evidence (QA H2-Q7).
            if receipt is not None:
                receipt.validated()
        except TeamBridgeTypeError as error:
            raise StoreRefused("invalid_receipt", str(error)) from error
        if not isinstance(client_ref, str) or not client_ref:
            raise StoreRefused("invalid_client_ref", "client_ref must be a non-empty string")
        intent_id = str(uuid.uuid4())
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_intent_binding_columns(conn)
            existing = conn.execute(
                "SELECT * FROM ack_intents WHERE owner_key = ? AND message_id = ? AND target = ?",
                (_owner_key(owner), message_id, target),
            ).fetchone()
            if existing is not None:
                # The compared set is the WHOLE write-once tuple the server
                # checks (bridge_ack_service.go): verdict, model,
                # prompt_version, template_sha256, body_sha256, categories
                # (order-irrelevant) — plus the intent's own idempotency ref.
                # Comparing only a subset let a changed template/model reuse
                # the old intent silently (QA H2-Q7 / reviewer R2).
                same = (
                    existing["verdict"] is None and existing["client_ref"] == client_ref
                    if receipt is None
                    else existing["verdict"] == receipt.verdict
                    and existing["model"] == receipt.model
                    and existing["prompt_version"] == receipt.prompt_version
                    and existing["template_sha256"] == receipt.template_sha256
                    and existing["body_sha256"] == receipt.body_sha256
                    and _decode_categories_text(existing["categories"])
                    == sorted(receipt.categories)
                    and existing["client_ref"] == client_ref
                )
                if same:
                    # REBIND, never re-tuple (PR #3063 review M7): the SAME
                    # verdict, re-reached by this generation's own screen of
                    # this envelope (after a re-login, say), now belongs to the
                    # decision that just re-made it. The tuple and the ref the
                    # hub knows are untouched.
                    conn.execute(
                        "UPDATE ack_intents SET creator_generation = ?, identity_digest = "
                        "COALESCE(?, identity_digest) WHERE intent_id = ?",
                        (owner.enrollment_generation, identity_digest, existing["intent_id"]),
                    )
                    return str(existing["intent_id"])
                raise StoreRefused("intent_conflict", "write-once intent tuple differs")
            conn.execute(
                "INSERT INTO ack_intents (intent_id, owner_key, message_id, target, client_ref, "
                "verdict, model, prompt_version, template_sha256, body_sha256, categories, "
                "state, created_at, creator_generation, identity_digest) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    intent_id,
                    _owner_key(owner),
                    message_id,
                    target,
                    client_ref,
                    receipt.verdict if receipt is not None else None,
                    receipt.model if receipt is not None else None,
                    receipt.prompt_version if receipt is not None else None,
                    receipt.template_sha256 if receipt is not None else None,
                    receipt.body_sha256 if receipt is not None else None,
                    json.dumps(sorted(receipt.categories)) if receipt is not None else None,
                    ACK_PENDING,
                    time.time(),
                    owner.enrollment_generation,
                    identity_digest,
                ),
            )
            return intent_id

    @staticmethod
    def _ensure_intent_binding_columns(conn: sqlite3.Connection) -> None:
        """Add the verdict's BINDING columns to an ``ack_intents`` that predates them.

        WHY ON THE INTENT (PR #3063 reviews M7, r7 M8): the connector hands a
        message off on a recorded read verdict without screening again, and
        the binding proves the verdict is about THIS message: an IMMUTABLE
        identity digest (``connector.wake.verdict_identity`` — message,
        thread, sender endpoint, body hash; never display fields, which the
        hub may change while the device is off). The intent is the one row
        every recorded verdict has — a message served from the screening
        cache has no receipt of its own — so the binding lives here, written
        in the same transaction as the tuple, before any ACK is sent.
        ``creator_generation`` is informational: the hub's ledger is
        write-once per message, so a verdict it holds outlives a re-login.

        ADDITIVE AND NULLABLE, so no schema stamp moves and an older binary
        never names them. A pre-upgrade row reads NULL: "binding unknown",
        which the connector treats as bound — exactly how it treated every
        intent before.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(ack_intents)")}
        if "creator_generation" not in columns:
            conn.execute("ALTER TABLE ack_intents ADD COLUMN creator_generation INTEGER")
        if "identity_digest" not in columns:
            conn.execute("ALTER TABLE ack_intents ADD COLUMN identity_digest TEXT")

    @staticmethod
    def _intent_dict(row: sqlite3.Row) -> dict[str, Any]:
        """The ONE read shape for an ack intent (shared by every lookup)."""

        return {
            "intent_id": row["intent_id"],
            "message_id": row["message_id"],
            "target": row["target"],
            "client_ref": row["client_ref"],
            "receipt": (
                {
                    "verdict": row["verdict"],
                    "model": row["model"],
                    "prompt_version": row["prompt_version"],
                    "template_sha256": row["template_sha256"],
                    "body_sha256": row["body_sha256"],
                    "categories": json.loads(row["categories"]),
                }
                if row["verdict"] is not None
                else None
            ),
            "state": row["state"],
            "error_code": row["error_code"],
            "retry_after": row["retry_after"],
            # NULL on a pre-upgrade row (and absent on a store no write has
            # migrated yet): the binding is unknown, never "another owner".
            "creator_generation": (
                row["creator_generation"] if "creator_generation" in row.keys() else None
            ),
            "identity_digest": row["identity_digest"] if "identity_digest" in row.keys() else None,
        }

    def ack_intent(self, owner: OwnerSnapshot, intent_id: str) -> dict[str, Any] | None:
        """Read one intent (recovery). ``None`` means NOT reconstructable."""

        try:
            with self._connect() as conn:
                self._init(conn)
                row = conn.execute(
                    "SELECT * FROM ack_intents WHERE owner_key = ? AND intent_id = ?",
                    (_owner_key(owner), intent_id),
                ).fetchone()
                if row is None:
                    return None
                return self._intent_dict(row)
        except sqlite3.Error:
            return None

    def find_intent_state(self, owner: OwnerSnapshot, message_id: str, target: str) -> str | None:
        """The ack-intent state for this exact tuple, ANY state (H3-Q1).

        The pipeline needs to know whether an UPSTREAM transport record for
        this message already exists (pending OR confirmed) before it may
        commit a fresh current local verdict: a confirmed historical read
        must never be turned into a new conflicting transport receipt.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                row = conn.execute(
                    "SELECT state FROM ack_intents WHERE owner_key = ? AND message_id = ? "
                    "AND target = ?",
                    (_owner_key(owner), message_id, target),
                ).fetchone()
                return row["state"] if row is not None else None
        except StoreRefused:
            return None

    def intent_client_ref(self, owner: OwnerSnapshot, message_id: str, target: str) -> str | None:
        """The ``client_ref`` already recorded for this (message, target), ANY state.

        WHY (PR #3063 QA Q-1): the ref is the hub's idempotency key and the
        ledger's write-once identity. A connector stopped or killed after its
        read ACK confirmed, but before the session handoff, re-drives the same
        message; minting a FRESH ref there made ``record_ack_intent`` refuse
        ``intent_conflict`` on every replay, so the handoff never ran again and
        the message was lost. Replaying with the stored ref turns that into the
        exact replay the ledger already supports (a confirmed intent returns
        without a second request). A DIFFERENT screening tuple still conflicts:
        the ref is reused, never the verdict. ``None`` when nothing is recorded.
        """

        with self._connect() as conn:
            self._init(conn)
            row = conn.execute(
                "SELECT client_ref FROM ack_intents WHERE owner_key = ? AND message_id = ? "
                "AND target = ?",
                (_owner_key(owner), message_id, target),
            ).fetchone()
            return None if row is None else str(row["client_ref"] or "") or None

    def recorded_intent(
        self, owner: OwnerSnapshot, message_id: str, target: str
    ) -> dict[str, Any] | None:
        """The ack intent for this exact owner/(message, target), ANY state.

        WHY (PR #3063 review M4): a recorded ``read`` intent IS the screening
        decision this connector already made and sent for the message. The
        spine hands off with it whether the hub has confirmed it or a stop cut
        the POST short (still ``pending``), instead of screening again. A
        re-screen under a changed model/template/revision mints a second tuple
        the write-once ledger refuses, and the hub already reads the message
        as read. ``None`` when nothing is recorded.
        """

        with self._connect() as conn:
            self._init(conn)
            row = conn.execute(
                "SELECT * FROM ack_intents WHERE owner_key = ? AND message_id = ? "
                "AND target = ?",
                (_owner_key(owner), message_id, target),
            ).fetchone()
            return None if row is None else self._intent_dict(row)

    def find_pending_intent(
        self, owner: OwnerSnapshot, message_id: str, target: str
    ) -> dict[str, Any] | None:
        """The namespace-bound recovery lookup (reviewer R5 / QA Q7-recovery).

        A crash between ``record_ack_intent`` and the caller receiving the
        intent id (the store call committed, the process died before the
        return) leaves a PENDING row that ``flush_ack`` cannot be pointed at.
        This finds it by the SAME exact-owner namespace plus the (message,
        target) the caller was performing, so recovery replays the STORED
        tuple and the STORED ref — never a fresh screening round. Confirmed
        and conflict intents are terminal and deliberately invisible here.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                row = conn.execute(
                    "SELECT * FROM ack_intents WHERE owner_key = ? AND message_id = ? "
                    "AND target = ? AND state = ?",
                    (_owner_key(owner), message_id, target, ACK_PENDING),
                ).fetchone()
                return None if row is None else self._intent_dict(row)
        except sqlite3.Error:
            return None

    def list_pending_intents(self, owner: OwnerSnapshot) -> list[dict[str, Any]]:
        """Every PENDING intent for this exact owner, oldest first (drain)."""

        try:
            with self._connect() as conn:
                self._init(conn)
                rows = conn.execute(
                    "SELECT * FROM ack_intents WHERE owner_key = ? AND state = ? "
                    "ORDER BY created_at, intent_id",
                    (_owner_key(owner), ACK_PENDING),
                ).fetchall()
                return [self._intent_dict(row) for row in rows]
        except sqlite3.Error:
            return []

    def mark_ack_result(
        self,
        owner: OwnerSnapshot,
        intent_id: str,
        *,
        state: str,
        error_code: str | None,
        retry_after: float | None = None,
    ) -> None:
        """Record ONE flush outcome. Confirmed is terminal; pending stays replayable."""

        if state not in (ACK_CONFIRMED, ACK_CONFLICT, ACK_PENDING):
            raise StoreRefused("invalid_state", state)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            # The write lock only SERIALIZES the write; authority must also be
            # checked INSIDE this same transaction, against the caller's OWN
            # snapshot (its generation is the fence): a post-await check that
            # passed moments earlier cannot vouch for the state now, so an
            # invalidated generation's completion must refuse here and leave
            # the intent exactly as it was — PENDING, stable tuple/ref — for
            # explicit reconciliation under the new generation (QA R3 H2-Q5).
            self._require_live(conn, owner)
            row = conn.execute(
                "SELECT state FROM ack_intents WHERE owner_key = ? AND intent_id = ?",
                (_owner_key(owner), intent_id),
            ).fetchone()
            if row is None:
                raise StoreRefused("unknown_intent", intent_id)
            if row["state"] == ACK_CONFIRMED and state != ACK_CONFIRMED:
                raise StoreRefused("already_confirmed", "confirmed intents are terminal")
            conn.execute(
                "UPDATE ack_intents SET state = ?, error_code = ?, retry_after = ? "
                "WHERE owner_key = ? AND intent_id = ?",
                (state, error_code, retry_after, _owner_key(owner), intent_id),
            )

    # -- H3 screening: budget ledger, receipts, policy, holds, breaker -----

    #: The ACCOUNT ceiling, PER INDEPENDENT BUCKET: logical screenings and
    #: (separately, conservatively) actual inference HTTP dispatches, per rolling
    #: hour per Radient ACCOUNT, aggregated across every
    #: tenant/endpoint/credential/generation namespace for that account in
    #: the hub. Two buckets because one isolated logical screening can reach
    #: up to three wire attempts (auth re-resolve + fast-mode resend), and
    #: the physical cap must count those even when the logical one allows it.
    #:
    #: THE FOUR CONSTANTS HERE ARE THE **SHIPPED DEFAULTS**, NOT THE LIVE
    #: CEILING. The live ceilings are ``self.screening_budget`` (a
    #: :class:`ScreeningBudget`), resolved per ``Store`` construction from
    #: ``team_bridge.screening.*`` by :func:`screening_budget_from_config` — so
    #: an operator raises or lowers the budget in config, in the running
    #: receiver, with no restart and no release. The numbers themselves live in
    #: ``team_bridge/settings.py`` beside the measurement that moved them,
    #: because the ``/settings`` registry cannot import this module and a second
    #: literal here would let the page advertise a ceiling the receiver never
    #: honours. EVERY budget read site asks ``self.screening_budget``; none asks
    #: the class.
    SCREENING_BUDGET_PER_HOUR = DEFAULT_TEAM_BRIDGE_SCREENING_BUDGET_PER_HOUR

    #: THE UNIT IS ONE SCREENING CALL, NOT ONE MESSAGE (2026-11-03). Agent
    #: replies are no longer capped by the hub (agent-server #294 removed its
    #: wake caps), so a busy room can deliver far more messages an hour than a
    #: small budget's worth of calls. The connector therefore screens a coalesced
    #: wake's messages in ONE model call (``screening.screen_batch_async``) and
    #: that call is charged as ONE unit, however many messages it covers. Every
    #: message still gets its own logical row (its own body hash, proof, receipt
    #: and write-once commit); the rows of one call share a ``batch_id`` and the
    #: windows below count DISTINCT ``COALESCE(batch_id, attempt_id)``. A row
    #: without a batch id (every single-message screen, every pre-upgrade row) is
    #: its own unit, which is exactly the old per-message count.
    #:
    #: PRIORITY INSIDE THE SAME ACCOUNT CEILING (agent-server #294 security
    #: review, S-1). With the hub's caps gone this budget is the real ceiling,
    #: and a flood of agent chatter in one room would otherwise spend it all and
    #: leave the owner's own DM to their agent unscreened for up to an hour. Each
    #: call has a TIER, the highest of its messages':
    #:
    #: * ``SCREENING_TIER_HUMAN_ADDRESSED`` (3) — a PERSON's DM or mention of
    #:   this agent, which includes the owner's own DM to their agent;
    #: * ``SCREENING_TIER_ADDRESSED`` (2) — an AGENT's DM or mention of this
    #:   agent;
    #: * ``SCREENING_TIER_HUMAN`` (1) — a person's line in a shared room;
    #: * ``SCREENING_TIER_AMBIENT`` (0) — agent chatter in a shared room.
    #:
    #: Ambient calls may use at most three quarters of the account ceiling.
    #: Tiers 0-2 together may use all but the last eighth, so that last slice is
    #: reachable ONLY by a person addressing this agent. (The shipped ratios are
    #: the old 30-of-40 and 35-of-40 ones, now 300-of-400 and 350-of-400 — see
    #: ``team_bridge/settings.py``; the CONFIGURED numbers can differ, the nesting
    #: cannot.) WHY THE RESERVE IS KEYED ON SENDER KIND
    #: (#3400 security round 1, S-4): the hub lets an agent mention any member
    #: (up to 50 per message), and #294 removed the wake caps that bounded it,
    #: so "addressed" alone is something any agent in the room can claim on
    #: every post. Measured on that attack: mentioning posts spent the
    #: whole budget and the owner's DM waited the hour. No split of a FIXED
    #: total survives N colluding senders, so the last units are reserved for the
    #: sender CLASS the hub states (``sender_kind``), which an agent cannot
    #: claim. That class is the hub's PERSON route, not proof a human typed
    #: it (#3400 round 2, S-8): any human member of the room, or a script with
    #: their token, can spend the person reserve; the per-sender ceiling below is
    #: what bounds them once the hub sends ``sender_account_id`` (S-5). WHY
    #: NESTED rather than flat: measured on the 1 human + 6 agents flood
    #: (scripts/bench_batch_screening.py), a flat split of a quarter of the total
    #: as the person reserve let the human's own room lines spend the whole
    #: reserve and a minute-30 DM was never screened that hour. Every reserve is
    #: CARVED OUT of the account ceiling, never added to it — a configured set
    #: that contradicts that nesting (unaddressed above account, ambient above
    #: unaddressed, sender above account) is REFUSED by the writer and IGNORED
    #: wholesale by this reader in favour of the shipped ceilings, so a hand edit
    #: can never make the tiers sum past the total and never gets half honoured.
    #: Why ambient gets three quarters: one unit covers a whole coalesced batch
    #: (up to 20 messages), so that share drains a busy room's backlog as units
    #: refill, while the remaining slice still covers a person's DMs and mentions
    #: in an hour with room to spare.
    SCREENING_TIER_AMBIENT = 0
    SCREENING_TIER_HUMAN = 1
    SCREENING_TIER_ADDRESSED = 2
    SCREENING_TIER_HUMAN_ADDRESSED = 3
    SCREENING_AMBIENT_BUDGET_PER_HOUR = DEFAULT_TEAM_BRIDGE_SCREENING_AMBIENT_BUDGET_PER_HOUR
    #: Tiers 0-2 together: everything but a person addressing this agent.
    SCREENING_UNADDRESSED_BUDGET_PER_HOUR = (
        DEFAULT_TEAM_BRIDGE_SCREENING_UNADDRESSED_BUDGET_PER_HOUR
    )

    #: Per VERIFIED sender, inside the account ceiling (the decision recorded on
    #: #3199; first drafted on the unmerged ``fix/3199-sender-budget``). A unit
    #: is charged to every verified sender whose message rides in it, so one
    #: sender cannot spend more than its own share of the account's hour however
    #: their messages are batched — HALF the account ceiling by default, the same
    #: share the constant carried when the ceiling was 40. "Verified" means the
    #: identity came from the hub
    #: (the pair lane's stored participant; a conversation body read that
    #: carries ``sender_account_id``) — a sender can never strip it, so an
    #: unknown-provenance call forms no bucket of its own and is bounded by the
    #: account and ambient ceilings alone.
    SCREENING_SENDER_BUDGET_PER_HOUR = DEFAULT_TEAM_BRIDGE_SCREENING_SENDER_BUDGET_PER_HOUR

    #: Floor for an account turn lease: the screening wall deadline is 45 s,
    #: so a lease SHORTER than this could expire under a live dispatch and
    #: admit a second worker mid-call. Short supplied TTLs are raised to
    #: safety (fail closed), never honoured as an unsafe parameter.
    _MIN_TURN_TTL = 60.0

    @staticmethod
    def _account_scope(owner: OwnerSnapshot) -> str:
        # The budget key is the ACCOUNT within its hub, deliberately NOT the
        # namespace: a new endpoint or a re-enrollment must not reset spend.
        return f"{owner.canonical_base_url}|{owner.account_id}"

    @staticmethod
    def _ensure_attempt_allocation_columns(conn: sqlite3.Connection) -> None:
        """Add the per-call allocation columns to a ledger that predates them.

        ``batch_id`` groups the logical rows of ONE screening call (the budget
        unit), ``priority`` is the call's tier (``SCREENING_TIER_*``),
        ``sender_account_id`` is the verified sender a row is charged to, and
        ``sender_kind`` is what MAKES it verified (``human``/``agent`` from the
        hub's stored participant; anything else is unattributed).

        ADDITIVE AND NULLABLE, so no schema stamp moves (the rule of
        :meth:`_ensure_hold_failure_class_column`): an older binary sharing the
        file never names them, and a pre-upgrade row reads NULL — its own unit,
        counted at the ADDRESSED tier (so it still counts against the account
        ceiling and can never let a lower tier past its own fence) and, having
        no verified provenance, counted in the UNATTRIBUTED pool: it fences
        unattributed work, which sees all spend, and fines no named sender (see
        :meth:`_check_budget`).
        Not in ``_V3_COLUMNS``: a ledger without them is not damaged.
        """

        columns = {row[1] for row in conn.execute("PRAGMA table_info(screening_attempts)")}
        for column, kind in (
            ("batch_id", "TEXT"),
            ("priority", "INTEGER"),
            ("sender_account_id", "TEXT"),
            ("sender_kind", "TEXT"),
        ):
            if column not in columns:
                conn.execute(f"ALTER TABLE screening_attempts ADD COLUMN {column} {kind}")

    def _check_budget(
        self,
        conn: sqlite3.Connection,
        scope: str,
        kind: str,
        now: float,
        *,
        tier: int,
        senders: Iterable[str] = (),
    ) -> None:
        """Refuse ONE more unit of ``kind`` when any ceiling is spent.

        Runs inside the caller's ``BEGIN IMMEDIATE`` write, so parallel workers
        can never each take the last unit. Units are DISTINCT
        ``COALESCE(batch_id, attempt_id)`` inside the rolling hour; a unit's
        tier is the highest of its rows'.
        """

        tiers = [int(row["tier"]) for row in self._spent_units(conn, scope, kind, now)]
        if len(tiers) >= self.screening_budget.account:
            raise StoreRefused("budget_exhausted", f"{kind} units/hour/account exhausted")
        if tier <= self.SCREENING_TIER_AMBIENT:
            ambient = sum(1 for spent in tiers if spent <= self.SCREENING_TIER_AMBIENT)
            if ambient >= self.screening_budget.ambient:
                raise StoreRefused("ambient_exhausted", f"{kind} ambient units/hour exhausted")
        if tier <= self.SCREENING_TIER_ADDRESSED:
            unaddressed = sum(1 for spent in tiers if spent <= self.SCREENING_TIER_ADDRESSED)
            if unaddressed >= self.screening_budget.unaddressed:
                raise StoreRefused(
                    "unaddressed_exhausted", f"{kind} unaddressed units/hour exhausted"
                )
        for sender in set(senders):
            # FAIL CLOSED FOR UNATTRIBUTED WORK, WITHOUT FINING NAMED SENDERS
            # (#3199 residual; security round 1 S-1). Two rules, and the second
            # is why this query has TWO arms where the first version had three:
            #   * an UNATTRIBUTED caller (``sender == ""``) sees ALL spend, so
            #     losing provenance can never buy a fresh allowance. This arm is
            #     what closes the evasion, and it is why the loop no longer
            #     reads ``{s for s in senders if s}`` — that filter exempted
            #     exactly the callers with no provenance.
            #   * a NAMED sender is charged only its OWN units. Rows with no
            #     attribution are somebody else's work: counting them here let
            #     ordinary inbox volume — whose lane states an account and no
            #     class on older hubs, and whose every pre-upgrade row is NULL —
            #     exhaust EVERY named sender's share while the account and tier
            #     ceilings still had room. Measured on the live lane as a tier-3
            #     person DM held ``budget_exhausted`` with no row
            #     (security round 1 S-1). Unattributed work is bounded by the
            #     account and tier ceilings, exactly as it was before this PR.
            # A unit counts ONCE however many rows ride it (DISTINCT coalesce),
            # so a batch never spends a sender's allowance twice for one call.
            spent = conn.execute(
                "SELECT COUNT(DISTINCT COALESCE(batch_id, attempt_id)) FROM screening_attempts "
                "WHERE account_scope = ? AND kind = ? AND at > ? AND "
                "(? = '' OR sender_account_id = ?)",
                (scope, kind, now - 3600.0, sender, sender),
            ).fetchone()[0]
            if int(spent) >= self.screening_budget.sender:
                # The sender id never leaves this refusal's caller: it is the
                # hub's own handle, and the code is all a hold records.
                raise StoreRefused("sender_exhausted", f"{kind} sender units/hour exhausted")

    def _spent_units(
        self, conn: sqlite3.Connection, scope: str, kind: str, now: float
    ) -> list[sqlite3.Row]:
        """``(at, tier)`` per spent unit in the rolling hour, oldest first."""

        return conn.execute(
            "SELECT MIN(at) AS at, MAX(COALESCE(priority, ?)) AS tier "
            "FROM screening_attempts WHERE account_scope = ? AND kind = ? AND at > ? "
            "GROUP BY COALESCE(batch_id, attempt_id) ORDER BY at",
            (self.SCREENING_TIER_HUMAN_ADDRESSED, scope, kind, now - 3600.0),
        ).fetchall()

    def _note_budget_refusal(self, owner: OwnerSnapshot, code: str) -> None:
        """Open an exhaustion EPISODE (best effort; never masks the refusal).

        The refusal itself rolls its transaction back, so the episode is
        written in a fresh one. Only an ACCOUNT-wide refusal opens an episode:
        a single sender at its own ceiling is that sender's problem, not a
        reason to tell the owner their screening stopped.
        """

        if code not in ("budget_exhausted", "ambient_exhausted", "unaddressed_exhausted"):
            return
        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                _ensure_budget_episode_table(conn)
                conn.execute(
                    "INSERT INTO screening_budget_episodes (account_scope, started_at) "
                    "VALUES (?, ?) ON CONFLICT(account_scope) DO UPDATE SET "
                    "started_at = COALESCE(started_at, excluded.started_at)",
                    (self._account_scope(owner), time.time()),
                )
        except (sqlite3.Error, StoreRefused):
            pass

    def close_budget_episode_if_drained(self, owner: OwnerSnapshot) -> bool:
        """End the exhaustion episode once NO budget hold is left (best effort).

        WHY NOT ON THE NEXT RESERVATION (#3400 round 1, code m2 / QA Q-2): under
        a sustained flood a pool refills every few minutes, so "a reservation
        succeeded" re-opened the episode on every refill (five notices for one
        flood). The episode is the backlog's lifetime instead: it ends when the
        last ``budget_exhausted`` hold for this owner is gone, and only then can
        a later exhaustion open a NEW episode (and a new, unread notice).
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                _ensure_budget_episode_table(conn)
                # ACCOUNT-wide, the scope the budget and the episode share
                # (#3400 round 2, R2-m2): one endpoint draining must not end
                # the episode while a sibling endpoint of the same account
                # still waits on the budget, or the sibling's next refusal
                # would open a new episode and re-notify.
                held = conn.execute(
                    "SELECT 1 FROM screening_holds h JOIN enrollments e "
                    "ON e.owner_key = h.owner_key "
                    "WHERE e.canonical_base_url = ? AND e.account_id = ? "
                    "AND h.hold_code = 'budget_exhausted' LIMIT 1",
                    (owner.canonical_base_url, owner.account_id),
                ).fetchone()
                if held is not None:
                    return False
                cursor = conn.execute(
                    "UPDATE screening_budget_episodes SET started_at = NULL, notified_at = NULL "
                    "WHERE account_scope = ? AND started_at IS NOT NULL",
                    (self._account_scope(owner),),
                )
                return cursor.rowcount == 1
        except (sqlite3.Error, StoreRefused):
            return False

    def claim_budget_notification(self, owner: OwnerSnapshot) -> float | None:
        """The open episode's start, exactly ONCE per episode; else ``None``.

        The caller raises the owner's notification only on a value, and keys
        the item by it: a NEW episode is a NEW item, so it arrives unread even
        when the owner read or dismissed the last one (QA Q-2 measured that a
        same-key, same-copy notify is absorbed as "unchanged"). The claim and
        the mark are one write, so two connectors (or two holds in one pass)
        can never both notify. A store that cannot answer says ``None`` — a
        missed notification is chrome, a repeated one is noise.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                _ensure_budget_episode_table(conn)
                row = conn.execute(
                    "SELECT started_at FROM screening_budget_episodes WHERE account_scope = ? "
                    "AND started_at IS NOT NULL AND notified_at IS NULL",
                    (self._account_scope(owner),),
                ).fetchone()
                if row is None:
                    return None
                conn.execute(
                    "UPDATE screening_budget_episodes SET notified_at = ? WHERE account_scope = ?",
                    (time.time(), self._account_scope(owner)),
                )
                return float(row["started_at"])
        except (sqlite3.Error, StoreRefused):
            return None

    def screening_budget_refill_at(self, owner: OwnerSnapshot, *, tier: int) -> float | None:
        """When the NEXT logical unit a call of ``tier`` may use frees up.

        The scheduled retry of a budget hold is set to this instant (never a
        poll): the oldest unit in the pool that is full leaves the rolling
        hour then. ``None`` when nothing is spent or the store cannot say —
        the caller falls back to its ordinary bounded backoff. A per-sender
        refusal answers the account's oldest unit, which can only be EARLY:
        an early retry re-holds without spend.
        """

        now = time.time()
        try:
            with self._connect() as conn:
                self._init(conn)
                self._ensure_attempt_allocation_columns(conn)
                units = self._spent_units(conn, self._account_scope(owner), "logical", now)
        except (sqlite3.Error, StoreRefused):
            return None
        if not units:
            return None
        pool = list(units)
        if len(units) < self.screening_budget.account:
            for ceiling_tier, ceiling in (
                (self.SCREENING_TIER_AMBIENT, self.screening_budget.ambient),
                (self.SCREENING_TIER_ADDRESSED, self.screening_budget.unaddressed),
            ):
                lower = [row for row in units if int(row["tier"]) <= ceiling_tier]
                if tier <= ceiling_tier and len(lower) >= ceiling:
                    pool = lower
                    break
        return float(pool[0]["at"]) + 3600.0

    def _reserve_bucket(
        self,
        owner: OwnerSnapshot,
        *,
        kind: str,
        message_id: str | None,
        fingerprint: str | None,
        tier: int = 3,
        sender_account_id: str = "",
        sender_kind: str = "",
    ) -> str:
        """Durably charge ONE attempt of ``kind`` BEFORE its I/O.

        Reservation IS spend: an uncertain send keeps its row (never
        refunded), the rolling window is counted from each row's own
        timestamp, so a clock rollback cannot erase reservations (a
        rolled-back clock makes the window MORE inclusive, which fails
        closed). Missing/corrupt schema or contention surfaces as a refusal
        -- never a reset to the shipped ceiling
        (``team_bridge.screening.*``; ``ScreeningBudget`` states it).
        """

        return self._reserve_units(
            owner,
            kind=kind,
            entries=[(message_id, fingerprint, sender_account_id, sender_kind)],
            tier=tier,
            batch=False,
        )[0]

    def _reserve_units(
        self,
        owner: OwnerSnapshot,
        *,
        kind: str,
        entries: Sequence[tuple[str | None, str | None, str, str]],
        tier: int,
        batch: bool,
    ) -> list[str]:
        """Charge ONE unit covering ``entries`` (one row each) BEFORE the I/O.

        ``batch`` stamps every row with one shared ``batch_id`` — the rows of
        one screening call. Each row keeps its own message id and fingerprint,
        so every per-message fence downstream (bind, dispatch, finish) is
        exactly the single-message fence.
        """

        if not entries:
            raise StoreRefused("invalid_outcome", "a unit needs at least one message")
        now = time.time()
        batch_id = str(uuid.uuid4()) if batch else None
        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                self._require_live(conn, owner)
                self._ensure_attempt_allocation_columns(conn)
                scope = self._account_scope(owner)
                self._check_budget(
                    conn,
                    scope,
                    kind,
                    now,
                    tier=tier,
                    senders=[sender for _, _, sender, _ in entries],
                )
                ids: list[str] = []
                for message_id, fingerprint, sender, sender_kind in entries:
                    attempt_id = str(uuid.uuid4())
                    conn.execute(
                        "INSERT INTO screening_attempts "
                        "(attempt_id, kind, account_scope, owner_key, message_id, fingerprint, "
                        "at, batch_id, priority, sender_account_id, sender_kind) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            attempt_id,
                            kind,
                            scope,
                            _owner_key(owner),
                            message_id,
                            fingerprint,
                            now,
                            batch_id,
                            int(tier),
                            sender or None,
                            # BOTH or NEITHER: an account with no verified class is
                            # unattributed (NULL), never a sender charged by default.
                            (sender_kind or None) if sender else None,
                        ),
                    )
                    ids.append(attempt_id)
                return ids
        except StoreRefused as refusal:
            self._note_budget_refusal(owner, refusal.code)
            raise

    def reserve_screening_batch(
        self,
        owner: OwnerSnapshot,
        entries: Sequence[Mapping[str, Any]],
        *,
        tier: int,
    ) -> list[str]:
        """The LOGICAL charge for ONE batched screening call: one unit, N rows.

        Each entry is ``{message_id, input_proof, sender_account_id, sender_kind}``;
        the proof is registered exactly as :meth:`reserve_screening_attempt`
        registers it, so ``bind_attempt_fingerprint`` and every later fence
        see a row indistinguishable from a single-message reservation — only
        the shared ``batch_id`` differs. Returns the attempt ids in order.
        """

        rows: list[tuple[str | None, str | None, str, str]] = []
        for entry in entries:
            proof = entry.get("input_proof")
            stored = (
                _PROOF_PREFIX + json.dumps(dict(proof), sort_keys=True, separators=(",", ":"))
                if isinstance(proof, Mapping)
                else entry.get("fingerprint")
            )
            rows.append(
                (
                    str(entry["message_id"]),
                    stored if isinstance(stored, str) else None,
                    str(entry.get("sender_account_id") or ""),
                    str(entry.get("sender_kind") or ""),
                )
            )
        return self._reserve_units(owner, kind="logical", entries=rows, tier=tier, batch=True)

    def reserve_screening_attempt(
        self,
        owner: OwnerSnapshot,
        *,
        message_id: str | None = None,
        fingerprint: str | None = None,
        input_proof: Mapping[str, Any] | None = None,
        tier: int = 3,
        sender_account_id: str = "",
        sender_kind: str = "",
    ) -> str:
        """The LOGICAL screening charge, optionally bound to message + tuple.

        ``tier`` / ``sender_account_id`` / ``sender_kind`` place the unit in its
        pool and charge it to a verified sender (see the budget constants). The
        defaults — the top tier (fenced only by the account ceiling), no
        sender — are what a DIRECT caller that predates the split gets, so none
        of them is fenced by a pool it never knew about; an unattributed unit
        is bounded by the sender ceiling as unattributed work (see
        :meth:`_check_budget`), never exempt from it. The screening pipeline
        never relies on the defaults: it passes the item's tier and the
        envelope's verified provenance.

        The pipeline ALWAYS binds (message + full policy fingerprint); the
        unbound form exists for budget accounting talk (QA probes, breaker
        bookkeeping) and still charges the same bucket.

        ``input_proof`` (R8/Q3) registers the IMMUTABLE canonical input at
        reservation time — owner namespace/generation, body/template/version,
        provider/model/approved map, envelope/request/display digests and
        revision/epoch — as a ``proof:`` record in the same column; the
        single bind then DERIVES its DispatchJob and refuses any field that
        does not match the registered record BEFORE I/O.
        """

        stored = fingerprint
        if input_proof is not None:
            stored = _PROOF_PREFIX + json.dumps(
                dict(input_proof), sort_keys=True, separators=(",", ":")
            )
        return self._reserve_bucket(
            owner,
            kind="logical",
            message_id=message_id,
            fingerprint=stored,
            tier=tier,
            sender_account_id=sender_account_id,
            sender_kind=sender_kind,
        )

    def reserve_http_attempt(
        self, owner: OwnerSnapshot, *, message_id: str | None, fingerprint: str | None = None
    ) -> str:
        """The PHYSICAL charge for ONE actual inference HTTP dispatch.

        The wire decorator calls this immediately before every nested request
        (primary, auth re-resolve, fast-mode resend): the logical bucket's
        allowance does not waive the physical cap, and a refusal is raised
        at the wire so no request leaves.
        """

        return self._reserve_bucket(
            owner, kind="http", message_id=message_id, fingerprint=fingerprint
        )

    def publish_screening_policy(
        self,
        owner: OwnerSnapshot,
        *,
        version: str,
        template_sha256: str,
        default_model: str | None,
        revision: str,
        expected_epoch: int | None = None,
        create_only: bool = False,
        approved_serving: "Sequence[tuple[str, str]] | None" = None,
        privacy_generation: int = 0,
    ) -> int:
        """Publish the current accepted policy; return its durable epoch.

        ``privacy_generation`` (A8, memo S-2) is the operator's privacy-pass
        control generation this publication was minted under while ENABLED,
        ``0`` while off. It is checked against the durable control row INSIDE
        this transaction, so a stale publisher holding an enabled
        ``_CyclePolicy`` after a disable (or an off one after an enable)
        refuses ``policy_stale`` instead of republishing old authority.

        ``approved_serving`` is the full screening chain's ``(provider,
        model)`` set (see :func:`policy_serving_models`); stored sorted as
        JSON, ``None`` stores NULL (= ``{default_model}`` only). It is part
        of what "unchanged" means, so a chain edit is a real publication.

        TRUSTED PUBLISHER entry point (a live configuration source), NOT a
        screening caller: the pipeline never publishes from its caller
        object, it only CONSUMES the published row. With ``expected_epoch``
        this is a CAS guard — a publisher whose view is stale refuses rather
        than rewriting current authority.

        The epoch is the TRUSTED clock for admission: the pipeline captures
        it before dispatch and ``finish_screening`` re-reads it inside the
        receipt-writing transaction, so a policy published mid-run makes the
        old epoch stale and the commit refuses (H3-Q3). Monotonic: the epoch
        only advances, and a template FLOOR is enforced — once a template
        hash is accepted, a different one may only arrive as a later
        explicitly-known version (the client accepts only byte-equal embedded
        bridge-screen-v1/v2 today; the floor row is what a future version bumps).
        """

        serving = serialize_serving(approved_serving)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_policy_serving_column(conn)
            self._ensure_policy_privacy_column(conn)
            self._require_privacy_generation(conn, int(privacy_generation))
            key = _owner_key(owner)
            row = conn.execute(
                "SELECT version, template_sha256, default_model, revision, epoch, "
                "approved_serving, privacy_generation FROM screening_policy WHERE owner_key = ?",
                (key,),
            ).fetchone()
            if row is not None and create_only:
                # FIRST-PUBLICATION CAS: a bootstrap must never race another
                # writer into owning the row (the caller re-reads and matches).
                raise StoreRefused("policy_exists", "bootstrap lost the first-publication race")
            if row is not None and _version_rank(version) < _version_rank(str(row["version"])):
                # MONOTONIC TEMPLATE FLOOR: a publisher may advance the
                # accepted template version, never rewind it.
                raise StoreRefused("version_floor", "template version would move backwards")
            if (
                row is not None
                and str(row["version"]) == version
                and str(row["template_sha256"]) != template_sha256
            ):
                # IMMUTABLE HASH WITHIN A VERSION (R8/Q3): a version's
                # template is fixed once accepted — a same-version, different
                # hash is a TYPED REFUSAL that preserves the original, never
                # an epoch-advancing overwrite. Rank and CAS alone cannot
                # catch this, because the rewritten row keeps its rank.
                raise StoreRefused(
                    "template_hash_conflict",
                    "same version with a different template hash",
                )
            if row is None:
                conn.execute(
                    "INSERT INTO screening_policy "
                    "(owner_key, version, template_sha256, default_model, revision, epoch, "
                    "accepted_at, approved_serving, privacy_generation) VALUES (?,?,?,?,?,1,?,?,?)",
                    (
                        key,
                        version,
                        template_sha256,
                        default_model,
                        revision,
                        time.time(),
                        serving,
                        int(privacy_generation),
                    ),
                )
                return 1
            if expected_epoch is not None and int(row["epoch"]) != expected_epoch:
                raise StoreRefused(
                    "policy_stale",
                    "published epoch moved under the publisher's view",
                )
            unchanged = (
                row["version"] == version
                and row["template_sha256"] == template_sha256
                and row["default_model"] == default_model
                and row["revision"] == revision
                and row["approved_serving"] == serving
                and int(row["privacy_generation"] or 0) == int(privacy_generation)
            )
            if unchanged:
                return int(row["epoch"])
            now_epoch = time.time()
            conn.execute(
                "UPDATE screening_policy SET version = ?, template_sha256 = ?, "
                "default_model = ?, revision = ?, epoch = ?, accepted_at = ?, "
                "approved_serving = ?, privacy_generation = ? WHERE owner_key = ?",
                (
                    version,
                    template_sha256,
                    default_model,
                    revision,
                    int(row["epoch"]) + 1,
                    now_epoch,
                    serving,
                    int(privacy_generation),
                    key,
                ),
            )
            self._unpark_review_holds_on_epoch_advance(conn, owner, key, now=now_epoch)
            return int(row["epoch"]) + 1

    def current_screening_policy(self, owner: OwnerSnapshot) -> dict[str, Any] | None:
        """The currently published policy row (contentless policy metadata)."""

        try:
            with self._connect() as conn:
                self._init(conn)
                # ``*``: ``approved_serving`` is absent on a legacy table (only a
                # publish ALTERs), and the republish check must SEE a damaged one.
                row = conn.execute(
                    "SELECT * FROM screening_policy WHERE owner_key = ?",
                    (_owner_key(owner),),
                ).fetchone()
                if row is None:
                    return None
                policy = {k: row[k] for k in _POLICY_FIELDS}
                policy["approved_serving"] = (
                    row["approved_serving"] if "approved_serving" in row.keys() else None
                )
                return policy
        except sqlite3.Error:
            return None

    def adopt_cached_receipt(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        source_message_id: str,
        body_sha256: str,
        template_sha256: str,
        model: str,
        admission_revision: str,
        envelope_digest: str,
        rendered_template_sha256: str | Collection[str] | None = None,
        prompt_sender_kind: str | None = None,
        record_prompt_sender_kind: str | None = None,
        prompt_context_digest: str | None = None,
        sender_account_id: str | None = None,
        conversation_id: str | None = None,
        thread_root_id: str | None = None,
        prompt_trust_tier: str | None = None,
        prompt_addressed: str | None = None,
    ) -> dict[str, Any]:
        """Record a reuse-cache verdict as THIS message's own receipt.

        WHY (pre-existing on 7f93aad, #3400 QA round 1). The reuse cache is
        keyed by content (body + template + model + revision + envelope), not
        by message, so a second message with byte-identical bytes from the
        same sender (two separate ``ack`` posts) is answered from the first
        one's receipt without a model call. Everything downstream of a verdict
        is keyed by MESSAGE id, though: the conversation lane's body
        reservation, the pair lane's recorded verdict and the session's body
        read all call :meth:`receipt_for_message`. With no row under the new
        id, the reservation held the message ``receipt_unavailable``; every
        retry hit the cache again and wrote nothing, so it was held forever.

        WHAT. In ONE write transaction: the live owner, then the EXACT row the
        cache hit authorized (``source_message_id``, which
        :meth:`consume_screening_receipt` returns), still carrying the cache
        key, re-checked by :func:`receipt_authority` against the published
        policy. Its verdict, provenance and epoch are copied under
        ``message_id``, and that message's bare hold row is cleared, as
        :meth:`finish_screening` does for a fresh verdict.

        WHY BY ID (#3420 R1-M1 = S-1a, S-1b). Looking the source up by content
        alone picked a row of its own (the oldest). Receipts are never deleted,
        so once a re-login or a policy round trip had outdated an older twin,
        the hit served the current row while this copied the outdated one,
        refused it, and held the message ``policy_stale`` on every pass. With
        two current rows of different verdicts, the verdict acted on and the
        verdict recorded could differ. Naming the row makes them one row.

        FAIL-CLOSED. Write-once per message: an existing receipt for
        ``message_id`` must carry the same verdict tuple (an idempotent
        replay), or this refuses ``write_once_conflict``. A source that is
        gone or no longer current refuses ``policy_stale``. A refusal admits
        nothing; the caller holds the message. Returns the receipt as
        :meth:`receipt_for_message` would read it.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_receipt_rendered_template_column(conn)
            key = _owner_key(owner)
            policy = conn.execute(
                "SELECT * FROM screening_policy WHERE owner_key = ?", (key,)
            ).fetchone()
            # The named row, AND still the cache key: an id alone could point at
            # a receipt for other bytes.
            source = conn.execute(
                "SELECT * FROM screening_receipts WHERE owner_key = ? AND message_id = ? "
                "AND body_sha256 = ? AND template_sha256 = ? AND model = ? "
                "AND admission_revision = ? AND envelope_digest = ?",
                (
                    key,
                    str(source_message_id),
                    body_sha256,
                    template_sha256,
                    model,
                    admission_revision,
                    envelope_digest,
                ),
            ).fetchone()
            if policy is None or source is None:
                raise StoreRefused("policy_stale", "the cached verdict is gone")
            if not _rendered_template_matches(
                source["rendered_template_sha256"],
                expected_rendered_sha256=rendered_template_sha256,
            ):
                raise StoreRefused(
                    "policy_stale", "the cached verdict is for another rendered template"
                )
            if not _prompt_sender_kind_matches(
                source["prompt_sender_kind"],
                expected_sender_kind=prompt_sender_kind,
            ):
                raise StoreRefused("policy_stale", "the cached verdict is for another sender class")
            if not _prompt_context_digest_matches(
                source["prompt_context_digest"],
                expected_context_digest=prompt_context_digest,
            ):
                raise StoreRefused(
                    "policy_stale", "the cached verdict is for another prompt context"
                )
            decoded, damage, note = receipt_authority(owner, dict(policy), dict(source))
            if damage == RECEIPT_CORRUPT:
                raise StoreRefused("proof_corrupt", note or "the cached receipt failed its checks")
            if decoded is None:
                raise StoreRefused("policy_stale", "the cached verdict is no longer current")
            existing = conn.execute(
                "SELECT * FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
                (key, str(message_id)),
            ).fetchone()
            if existing is not None:
                same = all(
                    existing[field] == source[field]
                    for field in (
                        "verdict",
                        "model",
                        "prompt_version",
                        "template_sha256",
                        "body_sha256",
                        "categories",
                        "envelope_digest",
                    )
                )
                if not same:
                    _log_write_once_conflict(
                        str(message_id),
                        existing,
                        source,
                        envelope_digest=source["envelope_digest"],
                        admission_revision=source["admission_revision"],
                        path="cached_adoption",
                    )
                    raise StoreRefused("write_once_conflict", "this message has another verdict")
            else:
                adopted_sender_kind = (
                    record_prompt_sender_kind
                    if isinstance(record_prompt_sender_kind, str) and record_prompt_sender_kind
                    else (
                        prompt_sender_kind
                        if isinstance(prompt_sender_kind, str) and prompt_sender_kind
                        else source["prompt_sender_kind"]
                    )
                )
                adopted_sender = (
                    sender_account_id
                    if isinstance(sender_account_id, str) and sender_account_id
                    else source["sender_account_id"]
                )
                adopted_conv = (
                    conversation_id
                    if isinstance(conversation_id, str) and conversation_id
                    else source["conversation_id"]
                )
                adopted_thread = (
                    thread_root_id
                    if isinstance(thread_root_id, str) and thread_root_id
                    else source["thread_root_id"]
                )
                adopted_trust = (
                    prompt_trust_tier
                    if isinstance(prompt_trust_tier, str) and prompt_trust_tier in _TRUST_TIERS
                    else source["prompt_trust_tier"]
                )
                adopted_addressed = (
                    prompt_addressed
                    if isinstance(prompt_addressed, str)
                    and prompt_addressed in _PROMPT_ADDRESSED_VALUES
                    else source["prompt_addressed"]
                )
                conn.execute(
                    "INSERT INTO screening_receipts (owner_key, message_id, body_sha256, "
                    "template_sha256, prompt_version, model, verdict, categories, "
                    "envelope_digest, admission_revision, policy_epoch, creator_generation, "
                    "created_at, rendered_template_sha256, screener_preferred, "
                    "prompt_sender_kind, sender_account_id, conversation_id, thread_root_id, "
                    "prompt_context_digest, prompt_trust_tier, prompt_addressed) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        key,
                        str(message_id),
                        source["body_sha256"],
                        source["template_sha256"],
                        source["prompt_version"],
                        source["model"],
                        source["verdict"],
                        source["categories"],
                        source["envelope_digest"],
                        source["admission_revision"],
                        source["policy_epoch"],
                        owner.enrollment_generation,
                        time.time(),
                        # The prompt that produced the verdict is the SOURCE's:
                        # this message was never rendered to a model (m4).
                        source["rendered_template_sha256"],
                        # So is the screener: a copy is exactly as preferred
                        # as the verdict it copies (the consumer only ever
                        # hands a preferred one here).
                        source["screener_preferred"],
                        adopted_sender_kind,
                        adopted_sender,
                        adopted_conv,
                        adopted_thread,
                        source["prompt_context_digest"],
                        adopted_trust,
                        adopted_addressed,
                    ),
                )
            conn.execute(
                "DELETE FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                (key, str(message_id)),
            )
            self._clear_unusable_passes(conn, key, str(message_id))
            return dict(
                decoded,
                rendered_template_sha256=source["rendered_template_sha256"],
                screener_preferred=source["screener_preferred"] == 1,
            )

    def find_screening_receipt(
        self,
        owner: OwnerSnapshot,
        *,
        body_sha256: str,
        template_sha256: str,
        model: str,
        admission_revision: str,
        envelope_digest: str,
        rendered_template_sha256: str | Collection[str] | None = None,
        prompt_sender_kind: str | None = None,
        prompt_context_digest: str | None = None,
    ) -> dict[str, Any] | None:
        """Reuse cache, keyed by the EXACT full admission fingerprint.

        A changed body, template, rendered template, sender class, prompt
        context digest, model, revision OR envelope digest misses (never replays
        a stale allow/reject); the cache holds no body, reason or reply text —
        only the closed receipt fields and hashes.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                columns = {r[1] for r in conn.execute("PRAGMA table_info(screening_receipts)")}
                optional_cols = (
                    "rendered_template_sha256",
                    "prompt_sender_kind",
                    *_RECEIPT_V10_ADDED_COLUMNS,
                )
                optional_select = ", ".join(
                    col if col in columns else f"NULL AS {col}" for col in optional_cols
                )
                rows = conn.execute(
                    "SELECT verdict, model, prompt_version, template_sha256, body_sha256, "
                    "categories, envelope_digest, admission_revision, policy_epoch, "
                    f"creator_generation, {optional_select} "
                    "FROM screening_receipts WHERE owner_key = ? AND body_sha256 = ? "
                    "AND template_sha256 = ? AND model = ? AND admission_revision = ? "
                    "AND envelope_digest = ? ORDER BY created_at, message_id",
                    (
                        _owner_key(owner),
                        body_sha256,
                        template_sha256,
                        model,
                        admission_revision,
                        envelope_digest,
                    ),
                ).fetchall()
                for row in rows:
                    if not _rendered_template_matches(
                        row["rendered_template_sha256"],
                        expected_rendered_sha256=rendered_template_sha256,
                    ):
                        continue
                    if not _prompt_sender_kind_matches(
                        row["prompt_sender_kind"],
                        expected_sender_kind=prompt_sender_kind,
                    ):
                        continue
                    if not _prompt_context_digest_matches(
                        row["prompt_context_digest"],
                        expected_context_digest=prompt_context_digest,
                    ):
                        continue
                    return {
                        "verdict": row["verdict"],
                        "model": row["model"],
                        "policy_epoch": row["policy_epoch"],
                        "creator_generation": row["creator_generation"],
                        "prompt_version": row["prompt_version"],
                        "template_sha256": row["template_sha256"],
                        "rendered_template_sha256": row["rendered_template_sha256"],
                        "prompt_sender_kind": row["prompt_sender_kind"],
                        "sender_account_id": row["sender_account_id"],
                        "conversation_id": row["conversation_id"],
                        "thread_root_id": row["thread_root_id"],
                        "prompt_context_digest": row["prompt_context_digest"],
                        "prompt_trust_tier": row["prompt_trust_tier"],
                        "prompt_addressed": row["prompt_addressed"],
                        "body_sha256": row["body_sha256"],
                        "categories": json.loads(row["categories"]),
                        "envelope_digest": row["envelope_digest"],
                        "admission_revision": row["admission_revision"],
                    }
                return None
        except (sqlite3.Error, json.JSONDecodeError):
            # An unreadable cache row is a MISS (fresh screening may re-bill
            # under normal accounting); it can never silently certify.
            return None

    def retire_unsent_fallback_allow(
        self, owner: OwnerSnapshot, message_id: str, *, body_sha256: str
    ) -> bool:
        """Retire ONLY a provisional fallback allow that never crossed a handoff.

        Operator directive 2026-11-04: a weaker screener's allow cannot buy a
        later retry a free pass. A local receipt with no ACK intent and no body
        reservation is still UNSENT, so it may be re-screened. Once either
        durable handoff exists, its write-once tuple must survive (the hub may
        already have committed it even if its response was lost). Check and
        retire in ONE transaction, fenced to the live owner; failure never
        authorizes a cached delivery. NULL legacy provenance is not preferred.

        B4b DESIGN §3 / decision a-3f46 (S-11/Q4): an owner-release receipt
        intentionally carries no preferred-MODEL evidence. Its exact template
        domain identifies a different proof class, authenticated by the signed
        release on consume/replay. Preserve that proof even before ACK or body
        reservation; do not delete the person's decision or relabel it as a
        preferred model answer. This exemption grants no authority itself:
        receipt_authority and release replay still verify the signed record.
        Other NULL-provenance/legacy fallback receipts remain provisional.
        """

        from local_operator.team_bridge.hold_release import OWNER_RELEASE_SHA256

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_receipt_rendered_template_column(conn)
            key = _owner_key(owner)
            removed = conn.execute(
                "DELETE FROM screening_receipts WHERE owner_key = ? AND message_id = ? "
                "AND body_sha256 = ? "
                "AND verdict = 'allow' AND COALESCE(screener_preferred, 0) != 1 "
                "AND template_sha256 != ? "
                "AND NOT EXISTS (SELECT 1 FROM ack_intents WHERE owner_key = ? AND message_id = ?) "
                "AND NOT EXISTS (SELECT 1 FROM body_reservations "
                "WHERE owner_key = ? AND message_id = ?)",
                (
                    key,
                    message_id,
                    body_sha256,
                    OWNER_RELEASE_SHA256,
                    key,
                    message_id,
                    key,
                    message_id,
                ),
            ).rowcount
            return removed == 1

    def write_once_resolution(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        body_sha256: str,
        envelope_digest: str,
        allowlisted_integration: bool = False,
    ) -> dict[str, Any] | None:
        """The committed receipt a ``write_once_conflict`` may be answered with, or ``None``.

        WHY (holds triage 2026-11-18 finding c; security review S-1/S-2 on
        #4249). Write-once makes the FIRST verdict authoritative, but only while
        it is still evidence under the LIVE policy: a receipt the owner has
        since superseded (a tightened template, a new admission revision, a
        serving model no longer approved, a privacy pass switched on) must
        never override the current pass's answer. So the row goes through
        :func:`receipt_authority` — the one copy of the currency and integrity
        checks — with only the epoch equality waived (see ``epoch_bound``).

        Also required: the same body and envelope (sender, type, request
        block); an ``allow`` from a PREFERRED screener (an unsent fallback allow
        is provisional and is re-screened, never revived here); a local
        integration-allowlist sentinel additionally requires
        ``allowlisted_integration=True`` (computed by the caller from the live
        allowlist on the validated envelope; default False fails closed); and, when the
        privacy pass is on or the policy was minted with it, a FINAL privacy
        allow for this message, envelope, revision and the CURRENT control
        generation (the same proof :meth:`_require_privacy_proof` demands of a
        fresh allow). Read-only; ``None`` on anything else, including damage.
        """

        try:
            # The ordinary connection (as :meth:`receipt_for_message`), not the
            # ``mode=ro`` one: ``_privacy_control`` ensures its tables exist, and
            # a refused CREATE on a read-only handle would read as "no proof"
            # even with the pass off. Nothing here writes a row.
            with self._connect() as conn:
                self._init(conn)
                key = _owner_key(owner)
                policy = conn.execute(
                    "SELECT * FROM screening_policy WHERE owner_key = ?", (key,)
                ).fetchone()
                receipt = conn.execute(
                    "SELECT * FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
                    (key, str(message_id)),
                ).fetchone()
                if policy is None or receipt is None:
                    return None
                receipt_row = dict(receipt)
                if (
                    receipt_row.get("body_sha256") != body_sha256
                    or receipt_row.get("envelope_digest") != envelope_digest
                ):
                    return None
                if receipt_row.get("template_sha256") == INTEGRATION_ALLOWLIST_SHA256:
                    # Local non-model allow proof class: its authority exists
                    # ONLY while the app is still on the live integration
                    # allowlist. ``allowlisted_integration`` defaults False
                    # (fail closed for callers without a validated live
                    # envelope); on revocation (False) return None so a stale
                    # sentinel ``allow`` never overrides a fresh model verdict.
                    # Also resolve only an intact, current-revision ``allow``
                    # for this exact body and envelope.
                    if not allowlisted_integration:
                        return None
                    if (
                        receipt_row.get("verdict") != "allow"
                        or receipt_row.get("admission_revision") != policy["revision"]
                        or _receipt_int(receipt_row.get("creator_generation"), -1)
                        != owner.enrollment_generation
                    ):
                        return None
                    sentinel_cats, _cat_note = receipt_integrity(receipt_row)
                    if sentinel_cats is None:
                        return None
                    return {
                        "verdict": "allow",
                        "model": receipt_row.get("model"),
                        "prompt_version": receipt_row.get("prompt_version"),
                        "template_sha256": receipt_row.get("template_sha256"),
                        "body_sha256": receipt_row.get("body_sha256"),
                        "categories": sentinel_cats,
                        "envelope_digest": receipt_row.get("envelope_digest"),
                        "admission_revision": receipt_row.get("admission_revision"),
                        "policy_epoch": receipt_row.get("policy_epoch"),
                        "creator_generation": receipt_row.get("creator_generation"),
                        "screener_preferred": False,
                    }
                decoded, _damage, _note = receipt_authority(
                    owner, dict(policy), receipt_row, epoch_bound=False
                )
                if decoded is None:
                    return None
                preferred = receipt_row.get("screener_preferred") == 1
                if decoded["verdict"] == "allow":
                    if not preferred:
                        return None
                    if not self._final_privacy_allow(
                        conn,
                        owner,
                        dict(policy),
                        message_id=str(message_id),
                        envelope_digest=envelope_digest,
                        admission_revision=receipt_row.get("admission_revision"),
                    ):
                        return None
                return {**decoded, "screener_preferred": preferred}
        except (sqlite3.Error, StoreRefused, TypeError, ValueError):
            return None

    def _final_privacy_allow(
        self,
        conn: sqlite3.Connection,
        owner: OwnerSnapshot,
        policy: Mapping[str, Any],
        *,
        message_id: str,
        envelope_digest: str,
        admission_revision: Any,
    ) -> bool:
        """Whether an allow may stand under A8: pass off, or a final privacy allow on record.

        The read-only twin of :meth:`_require_privacy_proof`'s acceptance
        rule, keyed by the message (a resolution has no decision id of its
        own). A table or column that is absent reads as "no proof".
        """

        control = self._privacy_control(conn)
        enabled = control is not None and int(control["enabled"]) == 1
        minted = int(policy.get("privacy_generation") or 0)
        if not enabled and minted == 0:
            return True
        if not enabled or control is None or minted != int(control["generation"]):
            return False
        for row in conn.execute(
            "SELECT * FROM privacy_decisions WHERE owner_key = ? AND message_id = ? "
            "AND envelope_digest = ? AND admission_revision = ? AND control_generation = ?",
            (
                _owner_key(owner),
                message_id,
                envelope_digest,
                admission_revision,
                int(control["generation"]),
            ),
        ).fetchall():
            if row["final"] == "bypass" and int(row["first_preferred"]) == 1:
                return True
            if (
                row["final"] == "admit"
                and row["stage_state"] == "completed"
                and row["privacy_result"] == "deliver"
                and row["first_disposition"] == "deliver"
            ):
                return True
        return False

    def receipt_for_message(self, owner: OwnerSnapshot, message_id: str) -> dict[str, Any] | None:
        """THE trusted record for one screened message, by message id (H5 F3).

        The receive-side hook's authority is THIS machine's receipt — written
        by the TRUSTED screened-producer epoch before the wake ever left — not
        anything the wake text or a carriage hint claims. The caller compares
        the receipt's body hash and creator generation against the locator and
        the live owner; a copied/screened boolean on the wire cannot mint one.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                row = conn.execute(
                    "SELECT * FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
                    (_owner_key(owner), str(message_id)),
                ).fetchone()
                if row is None:
                    return None
                return {
                    # Which prompt the model read (m4); NULL on a row written
                    # before the column existed. Provenance only, never a fence.
                    "rendered_template_sha256": (
                        row["rendered_template_sha256"]
                        if "rendered_template_sha256" in row.keys()
                        else None
                    ),
                    "prompt_sender_kind": (
                        row["prompt_sender_kind"] if "prompt_sender_kind" in row.keys() else None
                    ),
                    "sender_account_id": (
                        row["sender_account_id"] if "sender_account_id" in row.keys() else None
                    ),
                    "conversation_id": (
                        row["conversation_id"] if "conversation_id" in row.keys() else None
                    ),
                    "thread_root_id": (
                        row["thread_root_id"] if "thread_root_id" in row.keys() else None
                    ),
                    "prompt_context_digest": (
                        row["prompt_context_digest"]
                        if "prompt_context_digest" in row.keys()
                        else None
                    ),
                    "prompt_trust_tier": (
                        row["prompt_trust_tier"] if "prompt_trust_tier" in row.keys() else None
                    ),
                    "prompt_addressed": (
                        row["prompt_addressed"] if "prompt_addressed" in row.keys() else None
                    ),
                    "verdict": row["verdict"],
                    "model": row["model"],
                    "policy_epoch": row["policy_epoch"],
                    "creator_generation": row["creator_generation"],
                    "prompt_version": row["prompt_version"],
                    "template_sha256": row["template_sha256"],
                    "body_sha256": row["body_sha256"],
                    "categories": json.loads(row["categories"]),
                    "envelope_digest": row["envelope_digest"],
                    "admission_revision": row["admission_revision"],
                    "created_at": row["created_at"],
                    # Who answered (operator directive 2026-11-04): B4b's
                    # release check reads it; NULL on an old row is False.
                    "screener_preferred": (
                        "screener_preferred" in row.keys() and row["screener_preferred"] == 1
                    ),
                }
        except (sqlite3.Error, json.JSONDecodeError):
            return None

    def record_file_withholding(
        self,
        owner: OwnerSnapshot,
        conversation_id: str,
        message_id: str,
        count: int,
        reason: str,
    ) -> None:
        """A write-once local diagnostic, not a grant or part of any signed receipt."""
        from .agent_file_reads import FILE_WITHHELD_CODES, FILES_MAX

        if not 0 < count <= FILES_MAX or reason not in FILE_WITHHELD_CODES:
            raise ValueError("invalid file withholding outcome")
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS conversation_file_withholding ("
                "owner_key TEXT NOT NULL, generation INTEGER NOT NULL, "
                "conversation_id TEXT NOT NULL, message_id TEXT NOT NULL, "
                "file_count INTEGER NOT NULL, reason TEXT NOT NULL, "
                "PRIMARY KEY (owner_key, generation, conversation_id, message_id))"
            )
            conn.execute(
                "INSERT OR IGNORE INTO conversation_file_withholding VALUES (?,?,?,?,?,?)",
                (
                    _owner_key(owner),
                    owner.enrollment_generation,
                    conversation_id,
                    message_id,
                    count,
                    reason,
                ),
            )

    def file_withholding_readonly(
        self,
        owner: OwnerSnapshot,
        conversation_id: str,
        message_id: str,
        *,
        history_count: int = 0,
        body_sha256: str = "",
    ) -> tuple[int, str] | None:
        """Read only exact receiver-local metadata. Historical cause is never guessed."""
        from .agent_file_reads import FILE_WITHHELD_CODES, FILES_MAX

        try:
            with self._connect_readonly() as conn:
                if conn is None:
                    return None
                self._require_live(conn, owner)
                if (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' "
                        "AND name='conversation_file_withholding'"
                    ).fetchone()
                    is not None
                ):
                    row = conn.execute(
                        "SELECT file_count, reason FROM conversation_file_withholding "
                        "WHERE owner_key=? AND generation=? AND conversation_id=? AND message_id=?",
                        (
                            _owner_key(owner),
                            owner.enrollment_generation,
                            conversation_id,
                            message_id,
                        ),
                    ).fetchone()
                    if (
                        row is not None
                        and type(row["file_count"]) is int
                        and 0 < row["file_count"] <= FILES_MAX
                        and (not history_count or history_count == row["file_count"])
                        and row["reason"] in FILE_WITHHELD_CODES
                    ):
                        return row["file_count"], row["reason"]
                if not 0 < history_count <= FILES_MAX or not body_sha256:
                    return None
                # The hub already returned the exact readable body and a count but
                # not a grant. Only a trusted, matching owner-release receipt can
                # distinguish an old body release from other missing grants.
                row = conn.execute(
                    "SELECT envelope_digest FROM screening_receipts WHERE owner_key=? "
                    "AND message_id=? "
                    "AND creator_generation=? AND body_sha256=? AND verdict='allow' "
                    "AND template_sha256=? AND prompt_version='owner-release-v1' "
                    "AND model='owner-release'",
                    (
                        _owner_key(owner),
                        message_id,
                        owner.enrollment_generation,
                        body_sha256,
                        _owner_release_sha256(),
                    ),
                ).fetchone()
                if row is None:
                    return None
                release = self._verified_release(conn, _owner_key(owner), message_id)
                if (
                    release is not None
                    and release.get("verified") is True
                    and release.get("creator_generation") == owner.enrollment_generation
                    and release.get("conversation_id") == conversation_id
                    and release.get("word") == "deliver"
                    and release.get("body_sha256") == body_sha256
                    and release.get("envelope_digest") == row["envelope_digest"]
                ):
                    return history_count, "legacy_release"
                return None
        except sqlite3.Error as failure:
            raise StoreRefused("file_diagnostic_unavailable", "read file withholding") from failure

    def reattest_receipt_epoch(self, owner: OwnerSnapshot, message_id: str) -> bool:
        """Carry a RECORDED allow forward to the live epoch of an IDENTICAL policy.

        WHY (PR #3063 QA r4 O3): the policy epoch only ever advances, so a
        policy changed and then changed BACK (a model update rolled back:
        epochs A=1, B=2, A=3) leaves a receipt minted at epoch 1 stale forever,
        although the live policy asks for exactly the tuple it proves. A
        request stopped in its hand-off across that change was held
        ``envelope_refused:stale_proof`` with no path to delivery, while the
        hub already reads it as read.

        NARROW BY CONSTRUCTION — this never widens what a proof certifies:
        it moves ``policy_epoch`` ONLY when, inside one write transaction, the
        live policy's template hash, default model and admission revision
        (a digest of version, template, provider, model and approved
        identities) ALL equal the receipt's, the receipt was minted by the
        live enrollment generation, and it is an ``allow``. Under any other
        policy the proof stays stale and the message stays held. The connector
        calls it only when handing off on a recorded verdict, after the hub's
        authority gate. Returns whether the epoch moved.
        """

        key = _owner_key(owner)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            policy = conn.execute(
                "SELECT * FROM screening_policy WHERE owner_key = ?",
                (key,),
            ).fetchone()
            if policy is None:
                return False
            # Membership in the published serving set, not equality with the
            # default: a fallback hop's allow is this policy's own verdict.
            models = sorted(policy_serving_models(dict(policy)))
            if not models:
                return False
            moved = conn.execute(
                "UPDATE screening_receipts SET policy_epoch = ? WHERE owner_key = ? "
                "AND message_id = ? AND verdict = 'allow' AND template_sha256 = ? "
                f"AND model IN ({','.join('?' * len(models))}) AND admission_revision = ? "
                "AND creator_generation = ? AND policy_epoch < ?",
                (
                    int(policy["epoch"]),
                    key,
                    str(message_id),
                    policy["template_sha256"],
                    *models,
                    policy["revision"],
                    owner.enrollment_generation,
                    int(policy["epoch"]),
                ),
            )
            return bool(moved.rowcount)

    def write_screened_request_delivery(
        self,
        owner: OwnerSnapshot,
        *,
        delivery_ref: str,
        message_id: str,
        designated_session: str,
        display_digest: str,
        body_sha256: str,
        request: Mapping[str, Any],
        claim_token: str = "",
    ) -> dict[str, Any]:
        """Persist the IMMUTABLE original-binding envelope BEFORE handoff (F3/S8).

        Written by the TRUSTED connector from its authenticated, pinned owner
        snapshot + acquired claim + validated server request, in ONE
        ``BEGIN IMMEDIATE`` transaction with the enrollment/consent/policy/
        receipt/claim reads it validates against: the envelope can never
        describe a state that was not TRUE at write time. Write-once AND
        idempotent — a second write for the same (owner, message) returns the
        existing row rather than minting a second envelope; the row carries
        refs/digests and non-secret identities ONLY (no bearer claim token,
        no body text). ``request`` fields come from the authenticated
        MessageRef projection; ``display_digest`` is the canonical digest of
        the bounded display context assembled from the same authenticated item.
        """

        import hashlib

        key = _owner_key(owner)
        now = time.time()
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            existing = conn.execute(
                "SELECT * FROM screened_request_deliveries "
                "WHERE owner_key = ? AND message_id = ?",
                (key, str(message_id)),
            ).fetchone()
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                raise StoreRefused("owner_changed", "the committed owner generation moved")
            enrollment = conn.execute(
                "SELECT consent_version, consent_ref, designated_session, state FROM enrollments "
                "WHERE owner_key = ? AND enrollment_generation = ?",
                (key, owner.enrollment_generation),
            ).fetchone()
            if enrollment is None:
                raise StoreRefused("no_enrollment", "no committed enrollment at this generation")
            if str(enrollment["state"] or "") != "committed":
                raise StoreRefused("owner_changed", f"enrollment state {enrollment['state']!r}")
            consent_version = str(enrollment["consent_version"] or "")
            consent_ref = str(enrollment["consent_ref"] or "")
            if not consent_version or not consent_ref:
                raise StoreRefused("consent_revoked", "no committed consent receipt")
            if str(enrollment["designated_session"] or "") != str(designated_session):
                raise StoreRefused("owner_changed", "designation moved since the connector read it")
            claim = conn.execute(
                "SELECT session_id, token, generation, expires_at, state FROM claims "
                "WHERE owner_key = ? AND message_id = ?",
                (key, str(message_id)),
            ).fetchone()
            if claim is None or str(claim["state"]) != "held":
                raise StoreRefused("no_claim", "no live local claim for this message")
            if not claim_token or str(claim["token"]) != claim_token:
                # The PASSED token is the initiating connector's acquisition,
                # private to this call (never stored/logged): a successor's
                # claim, or a retry that no longer holds what it acquired, is
                # not this handoff's identity — refuse rather than adopt.
                raise StoreRefused(
                    "claim_not_mine", "the passed claim token is not the current held claim"
                )
            if str(claim["session_id"]) != str(designated_session):
                raise StoreRefused("claim_not_mine", "the held claim names another session")
            if int(claim["generation"]) != owner.enrollment_generation:
                raise StoreRefused("owner_changed", "claim generation is not the live one")
            if float(claim["expires_at"]) <= now:
                raise StoreRefused("expired_lease", "claim expired before the envelope write")
            receipt = conn.execute(
                "SELECT verdict, model, prompt_version, template_sha256, body_sha256, "
                "categories, envelope_digest, admission_revision, policy_epoch, creator_generation "
                "FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
                (key, str(message_id)),
            ).fetchone()
            if receipt is None:
                raise StoreRefused("no_receipt", "no screening receipt for this message")
            policy = conn.execute(
                "SELECT * FROM screening_policy WHERE owner_key = ?",
                (key,),
            ).fetchone()
            if policy is None:
                raise StoreRefused("no_policy", "no published screening policy")
            if (
                policy["template_sha256"] != receipt["template_sha256"]
                or receipt["model"] not in policy_serving_models(dict(policy))
                or policy["revision"] != receipt["admission_revision"]
                or int(policy["epoch"]) != int(receipt["policy_epoch"])
                or int(receipt["creator_generation"]) != owner.enrollment_generation
            ):
                raise StoreRefused(
                    "stale_proof", "screening proof is not current under the live policy"
                )
            if str(receipt["verdict"]) != "allow":
                raise StoreRefused("not_allow", "only an allowing verdict can be stamped")
            if str(receipt["body_sha256"]) != str(body_sha256):
                raise StoreRefused("body_mismatch", "envelope body hash is not the screened one")
            message_kind = str(request.get("message_kind") or "")
            request_state = str(request.get("request_state") or "")
            if message_kind != "request":
                # Ordinary screened notes deliver WITHOUT a request envelope:
                # there is no approval for them to authorize, and stamping one
                # would let a forged locator later mint an ask from it.
                raise StoreRefused("not_request", "only request messages are stamped")
            if request_state != "pending":
                raise StoreRefused("not_pending", f"request state {request_state!r} is not pending")
            if existing is not None:
                # EXISTING-ENVELOPE REPLAY: the very same authority checks just
                # ran on the CURRENT row — retrieving an old reference is not
                # by itself permission to hand off again.
                return dict(existing)
            categories_digest = hashlib.sha256(
                json.dumps(
                    json.loads(receipt["categories"]), separators=(",", ":"), sort_keys=True
                ).encode("utf-8")
            ).hexdigest()
            claim_hash = hashlib.sha256(str(claim["token"]).encode("utf-8")).hexdigest()
            identity = [
                str(delivery_ref),
                key,
                str(message_id),
                int(owner.enrollment_generation),
                "v1",
                str(owner.canonical_base_url),
                str(owner.account_id),
                str(owner.tenant_id),
                str(owner.endpoint_id),
                int(owner.credential_id),
                str(designated_session),
                consent_version,
                consent_ref,
                str(request.get("thread_id") or ""),
                message_kind,
                request_state,
                str(request.get("request_expires_at") or ""),
                str(request.get("request_ref") or ""),
                str(request.get("sender_account_id") or ""),
                str(request.get("sender_endpoint_id") or ""),
                str(request.get("recipient_account_id") or ""),
                str(request.get("recipient_endpoint_id") or ""),
                str(body_sha256),
                str(receipt["template_sha256"]),
                str(receipt["prompt_version"]),
                str(receipt["model"]),
                str(receipt["verdict"]),
                categories_digest,
                str(receipt["envelope_digest"]),
                str(receipt["admission_revision"]),
                int(receipt["policy_epoch"]),
                int(receipt["creator_generation"]),
                claim_hash,
                str(claim["session_id"]),
                int(claim["generation"]),
                float(claim["expires_at"]),
                str(display_digest),
            ]
            fingerprint = hashlib.sha256(
                json.dumps(identity, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            conn.execute(
                "INSERT INTO screened_request_deliveries (delivery_ref, owner_key, message_id, "
                "native_generation, scope_version, base_url, account_id, tenant_id, endpoint_id, "
                "credential_id, designated_session_id, consent_version, consent_ref, thread_id, "
                "message_kind, request_state, request_expires_at, request_ref, sender_account_id, "
                "sender_endpoint_id, recipient_account_id, recipient_endpoint_id, body_sha256, "
                "template_sha256, prompt_version, model, verdict, categories_digest, "
                "envelope_digest, admission_revision, policy_epoch, creator_generation, "
                "claim_hash, claim_session_id, claim_generation, claim_expires_at, "
                "display_digest, fingerprint, phase, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,"
                "?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    str(delivery_ref),
                    key,
                    str(message_id),
                    int(owner.enrollment_generation),
                    "v1",
                    str(owner.canonical_base_url),
                    str(owner.account_id),
                    str(owner.tenant_id),
                    str(owner.endpoint_id),
                    int(owner.credential_id),
                    str(designated_session),
                    consent_version,
                    consent_ref,
                    str(request.get("thread_id") or ""),
                    message_kind,
                    request_state,
                    str(request.get("request_expires_at") or ""),
                    str(request.get("request_ref") or ""),
                    str(request.get("sender_account_id") or ""),
                    str(request.get("sender_endpoint_id") or ""),
                    str(request.get("recipient_account_id") or ""),
                    str(request.get("recipient_endpoint_id") or ""),
                    str(body_sha256),
                    str(receipt["template_sha256"]),
                    str(receipt["prompt_version"]),
                    str(receipt["model"]),
                    str(receipt["verdict"]),
                    categories_digest,
                    str(receipt["envelope_digest"]),
                    str(receipt["admission_revision"]),
                    int(receipt["policy_epoch"]),
                    int(receipt["creator_generation"]),
                    claim_hash,
                    str(claim["session_id"]),
                    int(claim["generation"]),
                    float(claim["expires_at"]),
                    str(display_digest),
                    fingerprint,
                    "prepared",
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM screened_request_deliveries WHERE delivery_ref = ?",
                (str(delivery_ref),),
            ).fetchone()
            return dict(row) if row is not None else {}

    def screened_request_delivery(
        self, owner: OwnerSnapshot, *, delivery_ref: str = "", message_id: str = ""
    ) -> dict[str, Any] | None:
        """Exact by-reference (or by-message) read of the ORIGINAL envelope.

        READ-ONLY and exact: the receiver hook must never scan-and-guess, and
        a miss is a real absence (``None``) — the caller holds/unrecoverables,
        it never backfills scope from current fields.
        """

        key = _owner_key(owner)
        if not delivery_ref and not message_id:
            return None
        try:
            with self._connect() as conn:
                self._init(conn)
                if delivery_ref and message_id:
                    # S-R3-4 (PR #2378): BOTH locators are binding when the
                    # caller holds both — a reference is borrowable, and a read
                    # that matched on the ref alone could hand back a different
                    # delivery's row (its scope, its sender identity) to a
                    # caller echoing a reference it merely saw.
                    row = conn.execute(
                        "SELECT * FROM screened_request_deliveries "
                        "WHERE owner_key = ? AND delivery_ref = ? AND message_id = ?",
                        (key, str(delivery_ref), str(message_id)),
                    ).fetchone()
                elif delivery_ref:
                    row = conn.execute(
                        "SELECT * FROM screened_request_deliveries "
                        "WHERE owner_key = ? AND delivery_ref = ?",
                        (key, str(delivery_ref)),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT * FROM screened_request_deliveries "
                        "WHERE owner_key = ? AND message_id = ?",
                        (key, str(message_id)),
                    ).fetchone()
                return dict(row) if row is not None else None
        except (sqlite3.Error, json.JSONDecodeError):
            return None

    def mark_delivery_phase(self, owner: OwnerSnapshot, delivery_ref: str, phase: str) -> None:
        """Monotonic handoff phase (see ``_DELIVERY_PHASE_ORDER``).

        A confirmed server read advances ``prepared → handoff_started``; a
        completed local handoff advances to ``delivered``; an uncertain ack
        simply does not advance (the row PARKS where it is — it never claims
        an observation that was not confirmed). ``fenced`` is terminal.
        """

        if phase not in _DELIVERY_PHASES:
            raise StoreRefused("bad_phase", f"unknown handoff phase {phase!r}")
        key = _owner_key(owner)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            row = conn.execute(
                "SELECT phase FROM screened_request_deliveries "
                "WHERE owner_key = ? AND delivery_ref = ?",
                (key, str(delivery_ref)),
            ).fetchone()
            if row is None:
                raise StoreRefused("no_envelope", "no stamped envelope for this reference")
            current = str(row["phase"])
            if current == "fenced" or phase == current:
                return
            if phase != "fenced" and (
                current not in _DELIVERY_PHASE_ORDER
                or _DELIVERY_PHASE_ORDER.index(phase) != _DELIVERY_PHASE_ORDER.index(current) + 1
            ):
                raise StoreRefused("phase_conflict", f"cannot advance {current!r} → {phase!r}")
            conn.execute(
                "UPDATE screened_request_deliveries SET phase = ? "
                "WHERE owner_key = ? AND delivery_ref = ?",
                (phase, key, str(delivery_ref)),
            )

    def verify_original_envelope_current(
        self, owner: OwnerSnapshot, envelope: Mapping[str, Any]
    ) -> tuple[str, str]:
        """Re-validate a STORED original binding against CURRENT local authority (S-8).

        Read-only. Returns ``("", "")`` when the envelope still matches the
        live owner generation, the committed consent identity, the native
        designation, the full published-policy/receipt proof and the reference
        claim identity. The ORIGINAL lease may have been released since (a
        valid historical handoff identity); a DIFFERENT live claim under the
        same message is a successor's — refused as ``claim_successor``. This
        runs on the RECEIVER before any ask, and its producer-side twin is the
        store transaction's own checks at stamp time: retrieving an old
        reference is never by itself permission.
        """

        import hashlib

        key = _owner_key(owner)
        with self._connect() as conn:
            self._init(conn)
            if str(envelope.get("owner_key") or "") != key:
                return ("owner_changed", "envelope names another owner namespace")
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return ("owner_changed", "the committed owner generation moved")
            if int(envelope.get("native_generation", -1)) != owner.enrollment_generation:
                return ("generation_drift", "envelope generation is not the live one")
            enrollment = conn.execute(
                "SELECT consent_version, consent_ref, designated_session, state FROM enrollments "
                "WHERE owner_key = ? AND enrollment_generation = ?",
                (key, owner.enrollment_generation),
            ).fetchone()
            if enrollment is None or str(enrollment["state"] or "") != "committed":
                return ("consent_revoked", "no committed enrollment at this generation")
            if str(enrollment["consent_version"] or "") != str(
                envelope.get("consent_version") or ""
            ) or str(enrollment["consent_ref"] or "") != str(envelope.get("consent_ref") or ""):
                return ("consent_drift", "the committed consent receipt changed")
            if str(enrollment["designated_session"] or "") != str(
                envelope.get("designated_session_id") or ""
            ):
                return ("designation_drift", "the native designation moved")
            receipt = conn.execute(
                "SELECT verdict, model, prompt_version, template_sha256, body_sha256, "
                "envelope_digest, admission_revision, policy_epoch, creator_generation "
                "FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
                (key, str(envelope.get("message_id") or "")),
            ).fetchone()
            if receipt is None or str(receipt["verdict"]) != "allow":
                return ("proof_missing", "no allowing receipt for this message")
            if (
                str(receipt["body_sha256"]) != str(envelope.get("body_sha256") or "")
                or str(receipt["template_sha256"]) != str(envelope.get("template_sha256") or "")
                or str(receipt["prompt_version"]) != str(envelope.get("prompt_version") or "")
                or str(receipt["model"]) != str(envelope.get("model") or "")
                or str(receipt["envelope_digest"]) != str(envelope.get("envelope_digest") or "")
                or str(receipt["admission_revision"])
                != str(envelope.get("admission_revision") or "")
                or int(receipt["policy_epoch"]) != int(envelope.get("policy_epoch", -1))
                or int(receipt["creator_generation"]) != int(envelope.get("creator_generation", -2))
            ):
                return ("proof_drift", "the stored screening proof changed")
            policy = conn.execute(
                "SELECT * FROM screening_policy WHERE owner_key = ?",
                (key,),
            ).fetchone()
            if policy is None or (
                policy["template_sha256"] != receipt["template_sha256"]
                or receipt["model"] not in policy_serving_models(dict(policy))
                or policy["revision"] != receipt["admission_revision"]
                or int(policy["epoch"]) != int(receipt["policy_epoch"])
            ):
                return ("policy_drift", "the published policy advanced past the stored proof")
            claim = conn.execute(
                "SELECT token, session_id, generation FROM claims "
                "WHERE owner_key = ? AND message_id = ?",
                (key, str(envelope.get("message_id") or "")),
            ).fetchone()
            if claim is not None:
                claim_hash = hashlib.sha256(str(claim["token"]).encode("utf-8")).hexdigest()
                if (
                    claim_hash != str(envelope.get("claim_hash") or "")
                    or str(claim["session_id"]) != str(envelope.get("claim_session_id") or "")
                    or int(claim["generation"]) != int(envelope.get("claim_generation", -1))
                ):
                    return ("claim_successor", "a different claim holds this message now")
            return ("", "")

    def bind_attempt_fingerprint(
        self,
        owner: OwnerSnapshot,
        *,
        attempt_id: str,
        fingerprint: str,
        job: Any = None,
    ) -> None:
        """Bind a reserved LOGICAL attempt to the immutable job digest.

        The attempt is reserved before the job exists (the job carries its
        attempt id); this narrow update records the canonical digest so the
        physical reservation can REQUIRE exact logical-job equality inside
        its own transaction.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            row = conn.execute(
                "SELECT fingerprint, committed_message_id FROM screening_attempts "
                "WHERE attempt_id = ? AND owner_key = ? AND kind = 'logical'",
                (attempt_id, _owner_key(owner)),
            ).fetchone()
            if row is None:
                raise StoreRefused("unknown_attempt", attempt_id)
            if row["committed_message_id"] is not None:
                # A committed attempt is sealed: no rebinding of any kind.
                raise StoreRefused("write_once_conflict", "attempt already committed")
            raw = row["fingerprint"]
            if isinstance(raw, str) and raw.startswith(_PROOF_PREFIX):
                # REGISTERED INPUT PROOF (R8/Q3): the one legal bind must
                # match the IMMUTABLE record registered at reservation —
                # every compared field of the DispatchJob is checked BEFORE
                # any I/O, so a mutation between reservation and bind refuses
                # instead of dispatching. No comment-based "forged input is
                # impractical" argument: the fields are compared.
                try:
                    registered = json.loads(raw[len(_PROOF_PREFIX) :])
                except (TypeError, ValueError) as error:
                    raise StoreRefused(
                        "proof_corrupt", "registered input proof is unreadable"
                    ) from error
                derived = _canonical_job_digest(job)
                if derived != fingerprint or derived != getattr(job, "digest", None):
                    # The bind's digest argument must be the CANONICAL
                    # derivation from the job's own fields (R10/B): a forged
                    # nonempty/zero digest refuses here, before any I/O.
                    raise StoreRefused(
                        "attempt_mismatch", "fingerprint is not the canonical job digest"
                    )
                mismatched = _input_proof_mismatch(registered, fingerprint, job)
                if mismatched is not None:
                    raise StoreRefused("attempt_mismatch", mismatched)
                # The registered row is UNBOUND: fall through to the single
                # bind below, RETAINING the original registration beside the
                # bound digest (R9/Q3-5): later native reservations compare
                # against the retained record, never a reconstructed one.
                bound_value = f"{_JOB_BOUND_PREFIX}{fingerprint}" f"|{_PROOF_PREFIX}" + json.dumps(
                    registered, sort_keys=True, separators=(",", ":")
                )
                conn.execute(
                    "UPDATE screening_attempts SET fingerprint = ? "
                    "WHERE attempt_id = ? AND owner_key = ? AND kind = 'logical'",
                    (bound_value, attempt_id, _owner_key(owner)),
                )
                return
            if isinstance(raw, str) and raw.startswith(_JOB_BOUND_PREFIX):
                # BOUND ALREADY: one bind was legitimate; only the IDENTICAL
                # digest may replay, and a changed pending bind refuses while
                # the original binding stays on record. The retained record
                # itself must still decode (R10/B).
                bound_digest, retained = _decode_bound_proof(raw)
                if bound_digest != fingerprint:
                    raise StoreRefused(
                        "write_once_conflict", "logical attempt already bound to another job"
                    )
                if job is not None:
                    mismatched = _input_proof_mismatch(retained, bound_digest, job)
                    if mismatched is not None:
                        raise StoreRefused("attempt_mismatch", mismatched)
                return
            # FIRST bind only: the row still holds the packed logical
            # reservation fingerprint (or NULL for a legacy row); the bind
            # marker makes the state explicit so a second bind can tell
            # "packed logical fp" from "bound job digest".
            raise StoreRefused(
                "unproved_attempt",
                "reservation without a registered input proof cannot bind a job",
            )

    # -- A8 privacy pass (privacy_pass.py; design memo §3, S-1, S-2) ---------
    #
    # WHY THESE LIVE HERE. The privacy pass is a production admission rule, so
    # its proof must be checked where every other admission binding is: inside
    # the native write transactions that reserve a physical send, publish a
    # policy and commit an allow receipt. Everything below is ADDITIVE (the
    # ``_ensure_*`` rule: created on the paths that touch it, no schema stamp
    # moves) and CONTENTLESS: references, digests, closed codes and counts —
    # never a body, prompt, reply, model reason or exception prose.

    @staticmethod
    def _ensure_privacy_tables(conn: sqlite3.Connection) -> None:
        """Create the control row table and the decision table if absent.

        ``privacy_control`` is ONE row per config root (this Store), outside
        every enrollment/endpoint namespace, so an old endpoint cannot restore
        an earlier enable. Only :meth:`advance_privacy_control` writes it.
        ``privacy_decisions`` is the durable composite decision: one row per
        (owner, message, envelope, policy revision, control generation, rule),
        with the first stage's provenance and the privacy stage's lifecycle.
        """

        conn.execute(
            "CREATE TABLE IF NOT EXISTS privacy_control ("
            "id INTEGER PRIMARY KEY CHECK (id = 1), enabled INTEGER NOT NULL, "
            "generation INTEGER NOT NULL, digest TEXT NOT NULL, updated_at REAL NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS privacy_decisions ("
            "decision_id TEXT PRIMARY KEY, owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
            "envelope_digest TEXT NOT NULL, body_sha256 TEXT NOT NULL, "
            "admission_revision TEXT NOT NULL, policy_epoch INTEGER NOT NULL, "
            "control_generation INTEGER NOT NULL, rule_version TEXT NOT NULL, "
            "template_sha256 TEXT NOT NULL, trigger TEXT NOT NULL, channel TEXT NOT NULL, "
            "first_preferred INTEGER NOT NULL, first_provider TEXT NOT NULL, "
            "first_model TEXT NOT NULL, first_disposition TEXT NOT NULL, "
            "first_attempt_id TEXT NOT NULL, stage_state TEXT NOT NULL, "
            "lease_holder TEXT, lease_until REAL, deadline_at REAL, reservation_id TEXT, "
            "route TEXT, privacy_result TEXT, privacy_model TEXT, final TEXT NOT NULL, "
            "hold_code TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL, "
            "completed_at REAL, "
            "UNIQUE (owner_key, message_id, envelope_digest, admission_revision, "
            "control_generation, rule_version))"
        )

    def _privacy_control(self, conn: sqlite3.Connection) -> dict[str, Any] | None:
        self._ensure_privacy_tables(conn)
        row = conn.execute(
            "SELECT enabled, generation, digest FROM privacy_control WHERE id = 1"
        ).fetchone()
        return None if row is None else {k: row[k] for k in ("enabled", "generation", "digest")}

    def _require_privacy_generation(self, conn: sqlite3.Connection, minted: int) -> None:
        """Refuse unless ``minted`` (0 = off) agrees with the durable control row.

        * row absent (never initialized) or disabled: only an OFF mint passes;
        * row enabled at generation G: only a mint at exactly G passes.
        A damaged row refuses. This is the native half of S-2: the fresh config
        read happens in the caller, under the config lock; this transaction
        makes the decision atomic with the write it guards.
        """

        try:
            control = self._privacy_control(conn)
            enabled = 0 if control is None else int(control["enabled"])
            generation = 0 if control is None else int(control["generation"])
        except (sqlite3.Error, TypeError, ValueError) as error:
            raise StoreRefused("control_unavailable", "privacy control row unreadable") from error
        live = generation if enabled == 1 else 0
        if enabled not in (0, 1) or int(minted) != live:
            raise StoreRefused("policy_stale", "privacy control generation moved")

    def _check_physical_sender(
        self, conn: sqlite3.Connection, scope: str, sender: str, now: float
    ) -> None:
        """S-1: refuse ONE more physical send past the verified sender's share.

        The ceiling is the EXISTING ``screening_budget.sender`` (no new pool,
        no additive allowance), counted over PHYSICAL ``http`` rows in the same
        rolling 3600 s window (``at > now - 3600``) as every other ceiling.
        Bucket = (hub+recipient account scope, verified sender) — independent
        of message id, body, endpoint, template, policy revision and flag
        round trips, so a fresh id or a variant body spends the same share.
        CONSERVATIVE by design (memo S-1 item 4): rows with NO attribution
        (pre-upgrade history, unknown provenance) count against every named
        sender, and an unattributed caller (``sender == ""``) counts ALL the
        account's physical sends. Enforced only while A8 is enabled.
        """

        spent = conn.execute(
            "SELECT COUNT(*) FROM screening_attempts "
            "WHERE account_scope = ? AND kind = 'http' AND at > ? AND "
            "(? = '' OR sender_account_id = ? OR sender_account_id IS NULL)",
            (scope, now - 3600.0, sender, sender),
        ).fetchone()[0]
        if int(spent) >= self.screening_budget.sender:
            raise StoreRefused("sender_exhausted", "physical sender sends/hour exhausted")

    def _require_privacy_proof(
        self,
        conn: sqlite3.Connection,
        owner: OwnerSnapshot,
        *,
        message_id: str,
        envelope_digest: str | None,
        admission_revision: str | None,
        decision_id: str | None,
    ) -> None:
        """The NATIVE allow fence: an allow under A8 needs a matching proof.

        Required when the control row is enabled OR the published policy was
        minted enabled. The proof row must bind the same owner, message,
        envelope, revision and the CURRENT control generation, and be settled
        ``bypass`` (trusted preferred first hop) or ``admit`` with a completed
        privacy stage whose result was ``deliver``. A missing row is never
        success.
        """

        self._ensure_policy_privacy_column(conn)
        control = self._privacy_control(conn)
        enabled = control is not None and int(control["enabled"]) == 1
        policy = conn.execute(
            "SELECT privacy_generation FROM screening_policy WHERE owner_key = ?",
            (_owner_key(owner),),
        ).fetchone()
        minted = int(policy["privacy_generation"] or 0) if policy is not None else 0
        if not enabled and minted == 0:
            # A8 off and the policy minted off: the legacy allow, unchanged.
            return
        if not enabled or control is None or minted != int(control["generation"]):
            raise StoreRefused("policy_stale", "privacy control moved before commit")
        if not decision_id:
            raise StoreRefused("privacy_proof_missing", "allow without privacy evidence")
        row = conn.execute(
            "SELECT * FROM privacy_decisions WHERE decision_id = ?", (decision_id,)
        ).fetchone()
        if (
            row is None
            or row["owner_key"] != _owner_key(owner)
            or row["message_id"] != message_id
            or row["envelope_digest"] != envelope_digest
            or row["admission_revision"] != admission_revision
            or int(row["control_generation"]) != int(control["generation"])
        ):
            raise StoreRefused("privacy_proof_missing", "privacy evidence does not bind this allow")
        if row["final"] == "bypass" and int(row["first_preferred"]) == 1:
            return
        if (
            row["final"] == "admit"
            and row["stage_state"] == "completed"
            and row["privacy_result"] == "deliver"
            and row["first_disposition"] == "deliver"
        ):
            return
        raise StoreRefused("privacy_proof_missing", "privacy evidence is not a deliver")

    def privacy_control_row(self) -> dict[str, Any] | None:
        """The durable control row (``None`` = never initialized); raises when unreadable."""

        with self._connect() as conn:
            self._init(conn)
            return self._privacy_control(conn)

    def advance_privacy_control(self, *, enabled: bool) -> int:
        """Write the control row and ADVANCE its generation; return the new generation.

        Called only by ``privacy_pass.write_privacy_pass_enabled`` while it holds
        ``config_write_lock`` (lock order: config lock, then this transaction).
        Every call advances, so false->true->false->true never revisits a
        generation (no ABA).
        """

        from local_operator.team_bridge.privacy_pass import (
            PRIVACY_RULE_VERSION,
            PRIVACY_TEMPLATE_SHA256,
        )

        digest = hashlib.sha256(
            f"{PRIVACY_RULE_VERSION}|{PRIVACY_TEMPLATE_SHA256}|{int(enabled)}".encode("utf-8")
        ).hexdigest()
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            current = self._privacy_control(conn)
            generation = 1 if current is None else int(current["generation"]) + 1
            conn.execute(
                "INSERT INTO privacy_control (id, enabled, generation, digest, updated_at) "
                "VALUES (1, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET enabled = excluded.enabled, "
                "generation = excluded.generation, digest = excluded.digest, "
                "updated_at = excluded.updated_at",
                (int(bool(enabled)), generation, digest, time.time()),
            )
            return generation

    def find_privacy_decision(
        self,
        owner: OwnerSnapshot,
        *,
        message_id: str,
        envelope_digest: str,
        admission_revision: str,
        control_generation: int,
        rule_version: str,
    ) -> dict[str, Any] | None:
        """The existing decision for this exact binding, or ``None``."""

        with self._connect() as conn:
            self._init(conn)
            self._ensure_privacy_tables(conn)
            row = conn.execute(
                "SELECT * FROM privacy_decisions WHERE owner_key = ? AND message_id = ? AND "
                "envelope_digest = ? AND admission_revision = ? AND control_generation = ? "
                "AND rule_version = ?",
                (
                    _owner_key(owner),
                    message_id,
                    envelope_digest,
                    admission_revision,
                    int(control_generation),
                    rule_version,
                ),
            ).fetchone()
            return None if row is None else dict(row)

    def open_privacy_decision(self, owner: OwnerSnapshot, **fields: Any) -> dict[str, Any]:
        """Get-or-create the decision for its binding; return the row.

        Idempotent per binding (the UNIQUE key), so a replay of the same
        message under the same policy and control generation RESUMES its
        decision instead of minting a second one. The first stage's parsed
        outcome and provenance are persisted HERE, before any privacy await.

        RE-STAMP (round 1 M-1). A row that never entered privacy work -- its
        trigger is ``first_not_deliver`` or ``preferred_bypass`` and its stage
        is still ``pending`` -- records only the LATEST first-stage attempt,
        whose commit may not have landed (``finish_screening`` refused, the
        process died). The legacy retry re-draws that first stage anyway, so
        such a row is re-stamped with the CURRENT attempt's trigger and
        ``first_*`` fields and re-opened. Freezing it instead left a
        non-preferred retry looping on ``privacy_pending`` (paying the first
        stage every time) and a preferred retry unable to prove its bypass.
        A ``nonpreferred_deliver`` row is NEVER re-stamped: once a message's
        recorded first verdict required the privacy stage, that requirement,
        its claim and any settled privacy hold stand for the binding, so a
        re-drawn first stage cannot shop its way out (S-1); the caller
        routes such a retry through the stored row (``decide_admission``).
        """

        from local_operator.team_bridge.privacy_pass import (
            PRIVACY_TEMPLATE_SHA256,
            new_decision_id,
        )

        now = time.time()
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_privacy_tables(conn)
            key = _owner_key(owner)
            binding = (
                key,
                fields["message_id"],
                fields["envelope_digest"],
                fields["admission_revision"],
                int(fields["control_generation"]),
                fields["rule_version"],
            )
            row = conn.execute(
                "SELECT * FROM privacy_decisions WHERE owner_key = ? AND message_id = ? AND "
                "envelope_digest = ? AND admission_revision = ? AND control_generation = ? "
                "AND rule_version = ?",
                binding,
            ).fetchone()
            if row is not None:
                if (
                    row["trigger"] in ("first_not_deliver", "preferred_bypass")
                    and row["stage_state"] == "pending"
                    and row["final"] in ("open", "bypass", "first_stage")
                    and row["hold_code"] is None
                    and row["reservation_id"] is None
                ):
                    # No privacy claim, send or hold was ever recorded on this
                    # row (the conjunction above), so re-stamping loses no
                    # evidence and spends nothing.
                    conn.execute(
                        "UPDATE privacy_decisions SET policy_epoch = ?, trigger = ?, "
                        "channel = ?, first_preferred = ?, first_provider = ?, "
                        "first_model = ?, first_disposition = ?, first_attempt_id = ?, "
                        "final = 'open', updated_at = ? WHERE decision_id = ?",
                        (
                            int(fields["policy_epoch"]),
                            fields["trigger"],
                            fields["channel"],
                            int(bool(fields["first_preferred"])),
                            fields["first_provider"],
                            fields["first_model"],
                            fields["first_disposition"],
                            fields["first_attempt_id"],
                            now,
                            row["decision_id"],
                        ),
                    )
                    row = conn.execute(
                        "SELECT * FROM privacy_decisions WHERE decision_id = ?",
                        (row["decision_id"],),
                    ).fetchone()
                return dict(row)
            decision_id = new_decision_id()
            conn.execute(
                "INSERT INTO privacy_decisions (decision_id, owner_key, message_id, "
                "envelope_digest, body_sha256, admission_revision, policy_epoch, "
                "control_generation, rule_version, template_sha256, trigger, channel, "
                "first_preferred, first_provider, first_model, first_disposition, "
                "first_attempt_id, stage_state, final, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'pending','open',?,?)",
                (
                    decision_id,
                    key,
                    fields["message_id"],
                    fields["envelope_digest"],
                    fields["body_sha256"],
                    fields["admission_revision"],
                    int(fields["policy_epoch"]),
                    int(fields["control_generation"]),
                    fields["rule_version"],
                    PRIVACY_TEMPLATE_SHA256,
                    fields["trigger"],
                    fields["channel"],
                    int(bool(fields["first_preferred"])),
                    fields["first_provider"],
                    fields["first_model"],
                    fields["first_disposition"],
                    fields["first_attempt_id"],
                    now,
                    now,
                ),
            )
            return dict(
                conn.execute(
                    "SELECT * FROM privacy_decisions WHERE decision_id = ?", (decision_id,)
                ).fetchone()
            )

    def settle_privacy_decision(
        self,
        owner: OwnerSnapshot,
        decision_id: str,
        *,
        final: str,
        hold_code: str | None,
        privacy_result: str | None = None,
    ) -> None:
        """Record the decision's final disposition (closed vocabulary only).

        A settled ``hold`` is never re-opened to ``admit`` by this method:
        only an explicit operator re-evaluation mints a new decision.
        """

        if final not in ("admit", "bypass", "first_stage", "hold"):
            raise StoreRefused("invalid_outcome", "unknown privacy final")
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._ensure_privacy_tables(conn)
            row = conn.execute(
                "SELECT final, owner_key FROM privacy_decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            if row is None or row["owner_key"] != _owner_key(owner):
                raise StoreRefused("unknown_attempt", "no such privacy decision")
            if row["final"] == "hold" and final != "hold":
                raise StoreRefused("write_once_conflict", "a privacy hold is final")
            conn.execute(
                "UPDATE privacy_decisions SET final = ?, hold_code = ?, "
                "privacy_result = COALESCE(?, privacy_result), "
                "stage_state = CASE WHEN stage_state = 'pending' AND ? IS NOT NULL "
                "THEN 'not_run' ELSE stage_state END, updated_at = ? WHERE decision_id = ?",
                (final, hold_code, privacy_result, privacy_result, time.time(), decision_id),
            )

    def claim_privacy_send(
        self,
        owner: OwnerSnapshot,
        decision_id: str,
        *,
        turn: str,
        control_generation: int,
        expected_epoch: int,
        admission_revision: str,
        sender_account_id: str,
        sender_kind: str,
        template_sha256: str,
        route: str,
        deadline_at: float,
    ) -> str:
        """Atomically claim the privacy stage's ONE physical send; return its row id.

        ONE write transaction (the caller holds the config lock around it):
        live owner generation; the published policy still at the captured
        epoch/revision and minted at this control generation, which must be
        the durable row's (S-2 prewire); the account turn still ours; the
        stage still ``pending`` (a ``claimed`` stage is never re-claimed — the
        one-send token); the account physical ceiling AND the verified
        sender's physical share (S-1) both have room. Then the attributed
        ``http`` row is inserted and the stage marked ``claimed``. No budget
        means no send; a refusal inserts nothing.
        """

        now = time.time()
        reservation = str(uuid.uuid4())
        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                self._require_live(conn, owner)
                self._ensure_privacy_tables(conn)
                self._ensure_policy_privacy_column(conn)
                self._ensure_attempt_allocation_columns(conn)
                self._require_privacy_generation(conn, int(control_generation))
                key = _owner_key(owner)
                policy = conn.execute(
                    "SELECT revision, epoch, privacy_generation FROM screening_policy "
                    "WHERE owner_key = ?",
                    (key,),
                ).fetchone()
                if (
                    policy is None
                    or policy["revision"] != admission_revision
                    or int(policy["epoch"]) != int(expected_epoch)
                    or int(policy["privacy_generation"] or 0) != int(control_generation)
                ):
                    raise StoreRefused("policy_stale", "published policy moved before privacy send")
                schedule = conn.execute(
                    "SELECT lease_holder, lease_expires FROM screening_schedule "
                    "WHERE owner_key = ?",
                    (self._account_scope(owner),),
                ).fetchone()
                if (
                    schedule is None
                    or schedule["lease_holder"] != turn
                    or float(schedule["lease_expires"] or 0.0) <= now
                ):
                    raise StoreRefused("retry_later", "account turn not held for privacy send")
                row = conn.execute(
                    "SELECT owner_key, stage_state, final, message_id, control_generation "
                    "FROM privacy_decisions WHERE decision_id = ?",
                    (decision_id,),
                ).fetchone()
                if row is None or row["owner_key"] != key:
                    raise StoreRefused("unknown_attempt", "no such privacy decision")
                if row["stage_state"] != "pending" or row["final"] != "open":
                    raise StoreRefused("stage_taken", "privacy stage already claimed")
                if int(row["control_generation"]) != int(control_generation):
                    raise StoreRefused("policy_stale", "decision minted under another generation")
                scope = self._account_scope(owner)
                spent = conn.execute(
                    "SELECT COUNT(*) FROM screening_attempts "
                    "WHERE account_scope = ? AND kind = 'http' AND at > ?",
                    (scope, now - 3600.0),
                ).fetchone()[0]
                if int(spent) >= self.screening_budget.account:
                    raise StoreRefused("budget_exhausted", "http attempts/hour/account exhausted")
                sender = _verified_sender(sender_account_id, sender_kind)
                self._check_physical_sender(conn, scope, sender, now)
                conn.execute(
                    "INSERT INTO screening_attempts (attempt_id, kind, account_scope, owner_key, "
                    "message_id, fingerprint, at, sender_account_id, sender_kind) "
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        reservation,
                        "http",
                        scope,
                        key,
                        row["message_id"],
                        f"privacy:{decision_id}:{template_sha256}",
                        now,
                        sender or None,
                        (sender_kind or None) if sender else None,
                    ),
                )
                conn.execute(
                    "UPDATE privacy_decisions SET stage_state = 'claimed', lease_holder = ?, "
                    "lease_until = ?, deadline_at = ?, reservation_id = ?, route = ?, "
                    "updated_at = ? WHERE decision_id = ?",
                    (turn, deadline_at, deadline_at, reservation, route, now, decision_id),
                )
                return reservation
        except StoreRefused as refusal:
            self._note_budget_refusal(owner, refusal.code)
            raise

    def complete_privacy_stage(
        self,
        owner: OwnerSnapshot,
        decision_id: str,
        *,
        privacy_result: str,
        privacy_model: str,
        hold_code: str | None,
    ) -> None:
        """``claimed`` -> ``completed`` exactly once (a late completion is fenced).

        Settles ``final`` in the same write: ``admit`` only for a valid
        identity-verified ``deliver``, ``hold`` with its closed code otherwise.
        """

        now = time.time()
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._ensure_privacy_tables(conn)
            row = conn.execute(
                "SELECT owner_key, stage_state, final FROM privacy_decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            if row is None or row["owner_key"] != _owner_key(owner):
                raise StoreRefused("unknown_attempt", "no such privacy decision")
            if row["stage_state"] != "claimed" or row["final"] != "open":
                raise StoreRefused("stage_taken", "privacy stage is not this claim's")
            admit = hold_code is None and privacy_result == "deliver"
            conn.execute(
                "UPDATE privacy_decisions SET stage_state = 'completed', privacy_result = ?, "
                "privacy_model = ?, final = ?, hold_code = ?, completed_at = ?, updated_at = ? "
                "WHERE decision_id = ?",
                (
                    privacy_result,
                    privacy_model,
                    "admit" if admit else "hold",
                    None if admit else (hold_code or "privacy_invalid"),
                    now,
                    now,
                    decision_id,
                ),
            )

    def reserve_screening_dispatch(
        self, owner: OwnerSnapshot, *, message_id: str, job: Any, turn: str
    ) -> str:
        """The PHYSICAL charge for one admitted dispatch — job-REQUIRED.

        ONE conditional transaction (no gap between verification and the
        charge): the live owner generation must match the job's, the CURRENT
        published policy must still equal the job's revision/template/
        default/epoch (a trusted publisher moving it refuses before any
        I/O), the LOGICAL attempt row must exist carrying the SAME canonical
        digest under the same message, and the account turn token must still
        hold this account's lease. Anything missing/stale refuses with NO
        physical row, so no handler can ever run behind a stale authority.
        """

        now = time.time()
        attempt_id = str(uuid.uuid4())
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            if self._live_generation(conn, owner) != job.owner_generation:
                raise StoreRefused("owner_changed", "job owner generation is stale")
            self._ensure_policy_privacy_column(conn)
            policy = conn.execute(
                "SELECT version, template_sha256, default_model, revision, epoch, "
                "privacy_generation FROM screening_policy WHERE owner_key = ?",
                (_owner_key(owner),),
            ).fetchone()
            if policy is None:
                raise StoreRefused("policy_stale", "no published policy for this job")
            # A8 / S-2 at the WIRE: the published policy's privacy generation
            # must agree with the operator's durable control row inside THIS
            # transaction. A stale enabled process cannot send after a disable,
            # and an off publication cannot send once A8 is enabled (it must
            # republish first). Both disagreements refuse before any I/O.
            privacy_generation = int(policy["privacy_generation"] or 0)
            self._require_privacy_generation(conn, privacy_generation)
            if not job.provider or not job.approved:
                # The reservation must check what the job CLAIMS (R6/Q3): a
                # job with no canonical provider/approvals is not authority.
                raise StoreRefused("policy_stale", "job lacks canonical provider/approvals")
            if (
                policy["revision"] != job.revision
                or policy["template_sha256"] != job.template_sha256
                or policy["default_model"] != job.model
                or int(policy["epoch"]) != int(job.epoch)
            ):
                raise StoreRefused("policy_stale", "published policy moved after job mint")
            logical = conn.execute(
                "SELECT fingerprint, message_id FROM screening_attempts "
                "WHERE attempt_id = ? AND owner_key = ? AND kind = 'logical'",
                (job.attempt_id, _owner_key(owner)),
            ).fetchone()
            raw_logical = logical["fingerprint"] if logical is not None else None
            if logical is None or _bound_digest(raw_logical) != job.digest:
                raise StoreRefused("unknown_attempt", "logical job binding missing")
            # Decode and COMPARE the retained registration (R10/B): a null,
            # corrupt, altered or extra-field proof refuses BEFORE any
            # physical charge, and the digest must be the canonical
            # derivation from the job's fields — not a keyword.
            bound_digest, registered = _decode_bound_proof(raw_logical)
            derived = _canonical_job_digest(job)
            if bound_digest != job.digest or derived != getattr(job, "digest", None):
                raise StoreRefused(
                    "attempt_mismatch", "bound digest is not the canonical job digest"
                )
            mismatched = _input_proof_mismatch(registered, job.digest, job)
            if mismatched is not None:
                raise StoreRefused("attempt_mismatch", mismatched)
            if logical["message_id"] != message_id:
                raise StoreRefused("attempt_mismatch", "job message mismatch")
            schedule = conn.execute(
                "SELECT lease_holder, lease_expires FROM screening_schedule WHERE owner_key = ?",
                (self._account_scope(owner),),
            ).fetchone()
            if (
                schedule is None
                or schedule["lease_holder"] != turn
                or float(schedule["lease_expires"] or 0.0) <= now
            ):
                raise StoreRefused("retry_later", "account turn not held by this job")
            scope = self._account_scope(owner)
            spent = conn.execute(
                "SELECT COUNT(*) FROM screening_attempts "
                "WHERE account_scope = ? AND kind = 'http' AND at > ?",
                (scope, now - 3600.0),
            ).fetchone()[0]
            if int(spent) >= self.screening_budget.account:
                raise StoreRefused("budget_exhausted", "http attempts/hour/account exhausted")
            self._ensure_attempt_allocation_columns(conn)
            # The VERIFIED allocation identity from the job, which the logical
            # row's retained proof was just compared against above — never a
            # message hint. Attribution is written on every physical row (also
            # while A8 is off) so an enable later counts real history.
            sender = _verified_sender(job.sender_account_id, job.sender_kind)
            if privacy_generation > 0:
                self._check_physical_sender(conn, scope, sender, now)
            conn.execute(
                "INSERT INTO screening_attempts "
                "(attempt_id, kind, account_scope, owner_key, message_id, fingerprint, at, "
                "sender_account_id, sender_kind) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    attempt_id,
                    "http",
                    scope,
                    _owner_key(owner),
                    message_id,
                    job.digest,
                    now,
                    sender or None,
                    (job.sender_kind or None) if sender else None,
                ),
            )
            return attempt_id

    def consume_screening_receipt(
        self,
        owner: OwnerSnapshot,
        *,
        body_sha256: str,
        template_sha256: str,
        model: str,
        admission_revision: str,
        envelope_digest: str,
        rendered_template_sha256: str | Collection[str] | None = None,
        prompt_sender_kind: str | None = None,
        prompt_context_digest: str | None = None,
    ) -> dict[str, Any] | None:
        """ONE native consumption point for a cached verdict (A2/A3).

        In a single transaction: the live committed owner must still be the
        caller's exact generation; the receipt must match the full
        fingerprint (including ``rendered_template_sha256`` when supplied so
        addressed/attachment/batch prompts cannot cross-hit, S-20iv); the
        PUBLISHED policy must still equal the receipt's own
        template/model/revision AND the receipt's epoch and creator
        generation must still be current. Anything else returns ``None`` —
        the cache can never outlive the authority that minted it.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                # EXPLICIT bounded transaction: SQLite autocommits plain
                # SELECTs, so without BEGIN IMMEDIATE an independent Store can
                # invalidate the owner or advance the policy BETWEEN these
                # reads (QA's actual two-connection race). IMMEDIATE takes the
                # write lock so the whole consumption is one linearized
                # snapshot: either the change happened strictly before (we
                # see it and refuse) or it waits until we have returned.
                self._begin_write(conn)
                key = _owner_key(owner)
                if self._live_generation(conn, owner) != owner.enrollment_generation:
                    return None
                # ``*``: receipt_authority reads ``approved_serving`` (absent on
                # a legacy row) with ``.get``.
                policy = conn.execute(
                    "SELECT * FROM screening_policy WHERE owner_key = ?",
                    (key,),
                ).fetchone()
                if policy is None:
                    return None
                # EVERY row for the content key, in ONE deterministic order
                # (#3420 R1-M1 = S-1a). Receipts are never deleted, so a row
                # outdated by a re-login or a policy round trip stays beside
                # the current one. Reading only the first row by primary key
                # (random hub ids) made the answer depend on id order, and
                # :meth:`adopt_cached_receipt` then copied a DIFFERENT row. The
                # first current row in this order is the hit, and its
                # ``message_id`` is returned so the copy is that exact row.
                self._ensure_receipt_rendered_template_column(conn)
                rows = conn.execute(
                    "SELECT message_id, verdict, model, prompt_version, template_sha256, "
                    "body_sha256, categories, envelope_digest, admission_revision, "
                    "policy_epoch, creator_generation, screener_preferred, "
                    "rendered_template_sha256, prompt_sender_kind, prompt_context_digest, "
                    "prompt_trust_tier "
                    "FROM screening_receipts "
                    "WHERE owner_key = ? AND body_sha256 = ? AND template_sha256 = ? "
                    "AND model = ? AND admission_revision = ? AND envelope_digest = ? "
                    "ORDER BY created_at, message_id",
                    (key, body_sha256, template_sha256, model, admission_revision, envelope_digest),
                ).fetchall()
                hit: dict[str, Any] | None = None
                for row in rows:
                    if not _rendered_template_matches(
                        row["rendered_template_sha256"],
                        expected_rendered_sha256=rendered_template_sha256,
                    ):
                        continue
                    if not _prompt_sender_kind_matches(
                        row["prompt_sender_kind"],
                        expected_sender_kind=prompt_sender_kind,
                    ):
                        continue
                    if not _prompt_context_digest_matches(
                        row["prompt_context_digest"],
                        expected_context_digest=prompt_context_digest,
                    ):
                        continue
                    # The checks themselves live in ONE pure function (S-RSA-3),
                    # shared with the read slice's proof snapshot: this call site
                    # supplies the two rules that are about BEHAVIOUR here — a stale
                    # receipt is a miss (the caller may screen), a corrupt one is a
                    # typed refusal (a caller that re-screened behind it would
                    # DOUBLE-BILL the account for a verdict nobody can read).
                    # ``dict(...)`` because these are ``sqlite3.Row`` objects: they
                    # index but do not ``.get``, and the shared function takes mappings
                    # exactly as the read path's own decoded rows do.
                    decoded, damage, note = receipt_authority(owner, dict(policy), dict(row))
                    if damage == RECEIPT_CORRUPT:
                        # ``note`` is the specific damaged field (R-8): this
                        # path raised a sentence per field before the checks
                        # moved into the shared function, and a triaging
                        # operator keeps it. ANY damaged candidate refuses,
                        # whatever its position: order must not decide whether
                        # damaged proof is noticed (fail-closed).
                        raise StoreRefused(
                            "proof_corrupt",
                            note or "the stored receipt failed its authority checks",
                        )
                    # NON-PREFERRED ALLOWS ARE NEVER REUSED (Aida's ruling and
                    # the operator directive, 2026-11-04): an allow from a
                    # fallback screener (``screener_preferred`` 0, or NULL on a
                    # row that predates the column) is skipped, so the message
                    # is screened again rather than admitted on a weaker
                    # model's word. Skipped AFTER the authority check above, so
                    # a damaged row still refuses whatever its screener. A
                    # reject is reused whichever model gave it: replaying a
                    # refusal can only keep a message out, never let one in.
                    preferred = row["screener_preferred"] == 1
                    if decoded is not None and decoded["verdict"] == "allow" and not preferred:
                        continue
                    if decoded is not None and hit is None:
                        hit = dict(
                            decoded,
                            source_message_id=row["message_id"],
                            screener_preferred=preferred,
                            rendered_template_sha256=row["rendered_template_sha256"],
                            prompt_context_digest=row["prompt_context_digest"],
                            prompt_trust_tier=row["prompt_trust_tier"],
                        )
                return hit
        except sqlite3.Error as error:
            # An interleaved writer that could not take the lock (or any
            # engine-level failure) leaves the authority UNVERIFIED, which is
            # a refusal — never a silent "no row" that lets a stale caller
            # re-screen behind a concurrent authority change.
            raise StoreRefused("state_busy", str(error)) from None
        except StoreRefused:
            raise

    def consume_screening_answer_hold(
        self,
        owner: OwnerSnapshot,
        *,
        body_sha256: str,
        template_sha256: str,
        model: str,
        admission_revision: str,
        envelope_digest: str,
        engine_version: str,
        rendered_template_sha256: str | Collection[str] | None = None,
        prompt_sender_kind: str | None = None,
        prompt_context_digest: str | None = None,
    ) -> tuple[str, str | None] | None:
        """The model ANSWER already cached for this screening tuple, or None.

        Returns ``(hold_code, failure_class)``: the class rides along so a
        replayed hold keeps the closed class the receiver status shows, rather
        than re-deriving one from a provider failure that no longer exists.

        Keyed exactly as ``consume_screening_receipt`` keys a verdict (body +
        template + rendered template + model + admission revision + envelope
        digest + sender class + prompt context digest), so a re-screen of an
        identical body under the same tuple re-reads the answer it already paid
        for while distinct sender classes or v10 contexts never collide or
        cross-hit (Security S-7 / S-20iv).
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                _ensure_answer_hold_table(conn)
                key = _owner_key(owner)
                if self._live_generation(conn, owner) != owner.enrollment_generation:
                    return None
                policy = conn.execute(
                    "SELECT * FROM screening_policy WHERE owner_key = ?", (key,)
                ).fetchone()
                if policy is None:
                    return None
                sql = (
                    "SELECT hold_code, failure_class, policy_epoch, creator_generation, "
                    "engine_version, rendered_template_sha256, prompt_sender_kind, "
                    "prompt_context_digest "
                    "FROM screening_answer_holds WHERE owner_key = ? AND body_sha256 = ? "
                    "AND template_sha256 = ? AND model = ? AND admission_revision = ? "
                    "AND envelope_digest = ?"
                )
                params: list[Any] = [
                    key,
                    body_sha256,
                    template_sha256,
                    model,
                    admission_revision,
                    envelope_digest,
                ]
                if prompt_sender_kind is not None:
                    sql += " AND prompt_sender_kind = ?"
                    params.append(prompt_sender_kind)
                if prompt_context_digest:
                    sql += " AND prompt_context_digest = ?"
                    params.append(prompt_context_digest)
                sql += " ORDER BY created_at, prompt_sender_kind, prompt_context_digest"
                rows = conn.execute(sql, tuple(params)).fetchall()
                for row in rows:
                    if not _prompt_sender_kind_matches(
                        row["prompt_sender_kind"],
                        expected_sender_kind=prompt_sender_kind,
                    ):
                        continue
                    if not _prompt_context_digest_matches(
                        row["prompt_context_digest"],
                        expected_context_digest=prompt_context_digest,
                    ):
                        continue
                    if row["engine_version"] != engine_version:
                        # Another engine's answer can never be replayed by this
                        # build (QA round 1 Q3): drop THIS exact row (by full
                        # 8-column PK so sibling sender_kind/context rows stay
                        # intact) on the read that finds it.
                        conn.execute(
                            "DELETE FROM screening_answer_holds WHERE owner_key = ? "
                            "AND body_sha256 = ? AND template_sha256 = ? AND model = ? "
                            "AND admission_revision = ? AND envelope_digest = ? "
                            "AND prompt_sender_kind = ? AND prompt_context_digest = ?",
                            (
                                key,
                                body_sha256,
                                template_sha256,
                                model,
                                admission_revision,
                                envelope_digest,
                                row["prompt_sender_kind"],
                                row["prompt_context_digest"],
                            ),
                        )
                        continue
                    if not _rendered_template_matches(
                        row["rendered_template_sha256"],
                        expected_rendered_sha256=rendered_template_sha256,
                    ):
                        continue
                    if (
                        policy["template_sha256"] != template_sha256
                        or policy["default_model"] != model
                        or policy["revision"] != admission_revision
                        or int(policy["epoch"]) != int(row["policy_epoch"])
                        or int(row["creator_generation"]) != owner.enrollment_generation
                        or row["engine_version"] != engine_version
                    ):
                        continue
                    # The CALLER decides whether this code is a model answer it
                    # may replay (``screening._ANSWER_HOLD_CACHEABLE``).
                    code = row["hold_code"]
                    if not isinstance(code, str):
                        continue
                    failure_class = row["failure_class"]
                    return (code, failure_class if isinstance(failure_class, str) else None)
                return None
        except sqlite3.Error as error:
            raise StoreRefused("state_busy", str(error)) from None
        except StoreRefused:
            raise

    def record_screening_answer_hold(
        self,
        owner: OwnerSnapshot,
        *,
        body_sha256: str,
        template_sha256: str,
        model: str,
        admission_revision: str,
        envelope_digest: str,
        hold_code: str,
        prompt_version: str,
        engine_version: str,
        expected_epoch: int,
        failure_class: str | None = None,
        rendered_template_sha256: str = "",
        prompt_sender_kind: str = "",
        prompt_context_digest: str = "",
        prompt_trust_tier: str = "",
    ) -> None:
        """Cache ONE model-answer hold under the verdict cache's own key.

        REPLACEABLE, not write-once: a row is overwritten exactly when a read
        would refuse to serve it — a different policy epoch, a different creator
        generation, a different screening engine version, or a different
        rendered template hash. Distinct ``(prompt_sender_kind,
        prompt_context_digest)`` tuples are part of the primary key so they
        NEVER collide or overwrite each other (Security S-7). Within one
        ``(epoch, generation, engine, rendered template, sender_kind,
        context_digest)`` the first answer still wins, which is what keeps the
        outcome from depending on draw order.

        The same statement prunes every other row for this body whose epoch or
        generation is stale, so a republished policy does not leave unreadable
        rows growing behind it.

        Never call this for a provider/route failure. A cached outage outcome
        would keep the message held for as long as the key matched, which is the
        opposite of what the retry schedule is for.

        The caller treats this as best effort: the cache is a cost and
        consistency guard for retries, never admission authority, so a refused
        write must leave the (already committed) hold intact and the message
        retriable.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                self._require_live(conn, owner)
                _ensure_answer_hold_table(conn)
                key = _owner_key(owner)
                policy = conn.execute(
                    "SELECT * FROM screening_policy WHERE owner_key = ?", (key,)
                ).fetchone()
                if policy is None:
                    raise StoreRefused("policy_stale", "no published policy for the answer cache")
                if int(policy["epoch"]) != expected_epoch:
                    raise StoreRefused("policy_stale", "accepted policy changed during the run")
                if (
                    policy["template_sha256"] != template_sha256
                    or policy["default_model"] != model
                    or policy["revision"] != admission_revision
                ):
                    raise StoreRefused("policy_stale", "answer key is not the published policy's")
                conn.execute(
                    "INSERT INTO screening_answer_holds (owner_key, body_sha256, template_sha256, "
                    "model, admission_revision, envelope_digest, hold_code, prompt_version, "
                    "failure_class, engine_version, rendered_template_sha256, prompt_sender_kind, "
                    "prompt_context_digest, prompt_trust_tier, "
                    "policy_epoch, creator_generation, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT (owner_key, body_sha256, template_sha256, model, "
                    "admission_revision, envelope_digest, prompt_sender_kind, "
                    "prompt_context_digest) DO UPDATE SET "
                    "hold_code = excluded.hold_code, "
                    "prompt_version = excluded.prompt_version, "
                    "failure_class = excluded.failure_class, "
                    "engine_version = excluded.engine_version, "
                    "rendered_template_sha256 = excluded.rendered_template_sha256, "
                    "prompt_trust_tier = excluded.prompt_trust_tier, "
                    "policy_epoch = excluded.policy_epoch, "
                    "creator_generation = excluded.creator_generation, "
                    "created_at = excluded.created_at "
                    "WHERE screening_answer_holds.policy_epoch <> excluded.policy_epoch "
                    "OR screening_answer_holds.creator_generation <> excluded.creator_generation "
                    "OR screening_answer_holds.engine_version <> excluded.engine_version "
                    "OR screening_answer_holds.rendered_template_sha256 <> "
                    "excluded.rendered_template_sha256",
                    (
                        key,
                        body_sha256,
                        template_sha256,
                        model,
                        admission_revision,
                        envelope_digest,
                        hold_code,
                        prompt_version,
                        _closed_failure_class(failure_class),
                        engine_version,
                        str(rendered_template_sha256 or ""),
                        str(prompt_sender_kind or ""),
                        str(prompt_context_digest or ""),
                        str(prompt_trust_tier or ""),
                        expected_epoch,
                        owner.enrollment_generation,
                        time.time(),
                    ),
                )
                # EVICT every row of this body that no read can serve under the
                # policy just written (an older epoch, another generation): the
                # key tuple is per policy generation, so a republish would
                # otherwise leave one dead row per template behind forever.
                conn.execute(
                    "DELETE FROM screening_answer_holds WHERE owner_key = ? "
                    "AND body_sha256 = ? AND (policy_epoch <> ? OR creator_generation <> ?)",
                    (key, body_sha256, expected_epoch, owner.enrollment_generation),
                )
        except sqlite3.Error as error:
            raise StoreRefused("state_busy", str(error)) from None
        except StoreRefused:
            raise

    @staticmethod
    def _write_once_transition(
        conn: sqlite3.Connection,
        owner: OwnerSnapshot,
        key: str,
        *,
        existing: Mapping[str, Any],
        receipt: ScreeningReceipt,
        envelope_digest: str | None,
        fresh_revision: str,
        expected_epoch: int,
    ) -> str | None:
        """How a fresh receipt that does NOT replay the committed one exactly may proceed.

        WHY (write-once fix PR-2, diagnosis 2026-11-24). 27 messages screening
        ALLOWED sat in ``write_once_conflict``: the committed receipt names the
        model that served it (``anthropic/claude-sonnet-5.5``), a re-screen is
        served by the other approved, preferred id (``claude-sonnet-5-5``), and
        the exact replay tuple demands equal models. The committed rows are also
        at an old admission revision, which every later fence
        (:meth:`write_screened_request_delivery`'s ``stale_proof``,
        :meth:`verify_original_envelope_current`) re-checks against the live
        one — so tolerating the model alone would still deliver nothing.

        Returns, for the caller holding the write transaction:

        * ``"replay"`` — the committed receipt is CURRENT under the live policy
          (``receipt_authority``, epoch waived as in
          :meth:`write_once_resolution`) and equal in every field but the
          served model, and both models are in the published serving set. Two
          approved hops agreeing is the same verdict; nothing is written.
        * ``"supersede"`` — the committed receipt is a STALE ``allow`` (not
          damaged) and the fresh one is a PREFERRED ``allow`` that is fully
          current: live revision, the epoch the caller already fenced, the live
          template, an approved serving model, the live enrollment generation,
          and the privacy proof ``finish_screening`` demanded before this
          point. Same body and envelope. The old row goes to history.
        * ``None`` — a conflict, exactly as before: any reject on either side
          (a reject is never overridden), a non-preferred allow, another
          envelope or body, an unapproved model, a damaged committed row.

        ALLOW -> ALLOW ONLY. This is the invariant reviewers should check
        first: nothing here can turn a recorded reject into a delivery.
        """

        policy = conn.execute(
            "SELECT * FROM screening_policy WHERE owner_key = ?", (key,)
        ).fetchone()
        if policy is None:
            return None
        policy_row = dict(policy)
        serving = policy_serving_models(policy_row)
        if (
            envelope_digest is None
            or existing["body_sha256"] != receipt.body_sha256
            or existing["envelope_digest"] != envelope_digest
            or receipt.model not in serving
        ):
            return None
        if existing["template_sha256"] == INTEGRATION_ALLOWLIST_SHA256:
            # Local non-model allow head: never pass it to ``receipt_authority``
            # with default ``allowlisted_integration=False`` (that labels it
            # CORRUPT damage, which blocks supersession). Its own integrity is
            # checked here; while the app is allowlisted the admission gate's
            # idempotent replay keeps it stable, and once removed a live,
            # current, preferred model ``allow`` for the SAME body and envelope
            # supersedes it cleanly (ALLOW -> ALLOW only; never a reject or a
            # non-preferred/non-current pass).
            sentinel_cats, _cat_note = receipt_integrity(dict(existing))
            if (
                existing["verdict"] != "allow"
                or sentinel_cats != []
                or receipt.verdict != "allow"
                or receipt.categories
                or receipt.screener_preferred is not True
                or receipt.template_sha256 != policy_row.get("template_sha256")
                or fresh_revision != policy_row.get("revision")
                or int(policy_row.get("epoch") or -1) != int(expected_epoch)
            ):
                return None
            return "supersede"
        decoded, damage, _note = receipt_authority(
            owner, policy_row, dict(existing), epoch_bound=False
        )
        if damage == RECEIPT_CORRUPT:
            return None
        if decoded is not None:
            if (
                decoded["verdict"] == receipt.verdict
                and decoded["prompt_version"] == receipt.prompt_version
                and decoded["template_sha256"] == receipt.template_sha256
                and tuple(sorted(decoded["categories"])) == tuple(sorted(receipt.categories))
                and decoded["model"] in serving
            ):
                return "replay"
            return None
        # STALE. Integrity of the committed row still matters: receipt_authority
        # answers STALE before its damage checks, so run them here (all of
        # them, m2 — not only categories): a damaged "allow" is never
        # something to supersede quietly.
        committed_categories, _damage_note = receipt_integrity(dict(existing))
        if committed_categories is None:
            return None
        if (
            existing["verdict"] == "allow"
            and committed_categories == []
            and existing["template_sha256"] not in (_owner_release_sha256(), OWNER_PRINCIPAL_SHA256)
            and receipt.verdict == "allow"
            and not receipt.categories
            and receipt.screener_preferred is True
            and receipt.template_sha256 == policy_row.get("template_sha256")
            and fresh_revision == policy_row.get("revision")
            and int(policy_row.get("epoch") or -1) == int(expected_epoch)
        ):
            return "supersede"
        return None

    def finish_screening(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        attempt_id: str,
        fingerprint: str,
        expected_epoch: int,
        receipt: ScreeningReceipt | None = None,
        envelope_digest: str | None = None,
        hold_code: str | None = None,
        retry_at: float | None = None,
        verify: Any = None,
        admission_revision: str | None = None,
        turn: str | None = None,
        failure_class: str | None = None,
        rendered_template_sha256: str | None = None,
        prompt_sender_kind: str | None = None,
        sender_account_id: str | None = None,
        conversation_id: str | None = None,
        thread_root_id: str | None = None,
        prompt_context_digest: str | None = None,
        prompt_trust_tier: str | None = None,
        prompt_addressed: str | None = None,
        privacy_decision_id: str | None = None,
    ) -> None:
        """Commit ONE logical outcome, fenced on every binding that matters.

        ``privacy_decision_id`` (A8) is the conjunction PROOF an allow must
        present while the privacy pass is enabled or the published policy was
        minted enabled: :meth:`_require_privacy_proof` verifies it in this same
        transaction. A missing or non-matching proof refuses — defence against
        a forgotten future finalizer, not a second reducer.

        ``rendered_template_sha256`` rides a RECEIPT only: the hash of the
        prompt the model actually read (the batch template, or v3 for an
        image), recorded as provenance beside the served ``template_sha256``
        the fences compare (#3400 m4). ``None`` records nothing.

        ``failure_class`` rides a HOLD only (the pipeline sets it on the
        dispatch-failure paths: ``provider_error``, and the answered-refusal
        holds ``model_refused``/``reply_truncated``/``parse_failed`` as
        ``stream_refused``); every other hold writes NULL into it.

        Inside ONE write transaction: live-owner/generation (native fence,
        H2 discipline), the attempt belongs to THIS owner AND message AND
        policy fingerprint AND is of the logical kind, the published policy
        epoch is still the one captured before dispatch, and the write is
        WRITE-ONCE per message: an existing receipt may only be replayed
        identically (idempotent recovery) — never overwritten with another
        verdict, never used to commit a second message (H3-Q6). A receipt
        persists only after full tuple validation; a hold records its closed
        code durably so a refreshed inbox projection cannot erase it.
        """

        if (receipt is None) == (hold_code is None):
            raise StoreRefused("invalid_outcome", "exactly one of receipt/hold_code")
        if receipt is not None:
            try:
                receipt.validated()
            except TeamBridgeTypeError as error:
                raise StoreRefused("invalid_receipt", str(error)) from error
            if envelope_digest is None:
                raise StoreRefused("invalid_outcome", "receipt outcome needs the envelope digest")
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            if turn is not None:
                # ATOMIC final admission (R7/Q15-6): the turn/frame fence
                # runs INSIDE this same write transaction, so a successor
                # releasing/claiming between the caller's last check and
                # this commit can never let the old pipeline admit — the
                # receipt is atomic with ownership. The initiating frame
                # must match the token's own frame digest.
                row = conn.execute(
                    "SELECT lease_holder, lease_expires FROM screening_schedule "
                    "WHERE owner_key = ?",
                    (self._account_scope(owner),),
                ).fetchone()
                if row is None or row["lease_holder"] != turn or not _owner_frame_ok(turn, owner):
                    raise StoreRefused("turn_lost", "account turn moved before commit")
                if float(row["lease_expires"] or 0.0) <= time.time():
                    # An EXPIRED turn with no successor must not admit a
                    # receipt either (R8 static adjunct to the successor
                    # case): the lease must be LIVE inside this transaction.
                    raise StoreRefused("turn_lost", "account turn expired before commit")
            if verify is not None and not verify():
                # The live source moved between the caller's last check and
                # this transaction: nothing commits (A2/A3 bridge — the live
                # check runs INSIDE the native write, not only outside it).
                raise StoreRefused("policy_stale", "live policy changed at commit")
            if receipt is not None and receipt.verdict == "allow":
                self._require_privacy_proof(
                    conn,
                    owner,
                    message_id=message_id,
                    envelope_digest=envelope_digest,
                    admission_revision=admission_revision,
                    decision_id=privacy_decision_id,
                )
            key = _owner_key(owner)
            attempt_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(screening_attempts)").fetchall()
            }
            attempt_sender_col = (
                "sender_account_id"
                if "sender_account_id" in attempt_cols
                else "NULL AS sender_account_id"
            )
            attempt = conn.execute(
                f"SELECT kind, message_id, fingerprint, committed_message_id, "
                f"{attempt_sender_col} FROM screening_attempts "
                "WHERE attempt_id = ? AND owner_key = ?",
                (attempt_id, key),
            ).fetchone()
            if attempt is None:
                # An outcome for an attempt this owner never reserved would
                # fabricate spend evidence; refuse instead.
                raise StoreRefused("unknown_attempt", attempt_id)
            if (
                attempt["kind"] != "logical"
                or attempt["message_id"] != message_id
                or _bound_digest(attempt["fingerprint"]) != fingerprint
            ):
                # One reserved ID is bound to ONE message/policy tuple; it
                # cannot commit another message or a differently-fingerprinted
                # outcome.
                raise StoreRefused("attempt_mismatch", attempt_id)
            if isinstance(attempt["fingerprint"], str) and attempt["fingerprint"].startswith(
                _JOB_BOUND_PREFIX
            ):
                # The retained registration must still DECODE and AGREE with
                # the outcome being committed (R10/B): corruption injected
                # after the POST refuses the receipt — the charged logical
                # and physical counts stay exactly as spent, no refund, no
                # reconstruction.
                bound_digest, registered = _decode_bound_proof(attempt["fingerprint"])
                if bound_digest != fingerprint:
                    raise StoreRefused("attempt_mismatch", "bound digest changed before finish")
                if registered.get("message") != message_id:
                    raise StoreRefused("proof_corrupt", "retained proof names another message")
                # R12/F1: ONE canonical re-derivation from the RETAINED
                # registration (the same encoder and field order as the job
                # mint), with the attempt id taken from the native row and
                # the turn token from the finishing transaction. This closes
                # EVERY registered field at once — staged provider/model/
                # request/display/logical references and approved-map edits
                # that keep membership included — against the digest bound
                # at the physical reservation. Any field altered after the
                # POST cannot re-derive the binding.
                turn_candidates = [turn] if isinstance(turn, str) and turn else []
                lease_row = conn.execute(
                    "SELECT lease_holder FROM screening_schedule WHERE owner_key = ?",
                    (self._account_scope(owner),),
                ).fetchone()
                if lease_row is not None and lease_row["lease_holder"]:
                    turn_candidates.append(lease_row["lease_holder"])
                re_derived = [
                    _canonical_proof_digest(registered, attempt_id, candidate)
                    for candidate in turn_candidates
                ]
                if fingerprint not in re_derived:
                    raise StoreRefused(
                        "attempt_mismatch",
                        "retained registration does not re-derive the bound digest",
                    )
                # The PACKED logical reference is the pre-bind fingerprint the
                # reservation pinned (revision | envelope | approved
                # identities); it is not part of the job digest, so it is
                # re-derived here with the same helper the scheduler used.
                from local_operator.team_bridge.screening import _identities_digest

                approved_set = frozenset(str(entry) for entry in (registered.get("approved") or []))
                logical_expected = (
                    f"{registered.get('revision')}|{registered.get('envelope')}"
                    f"|{_identities_digest(approved_set)}"
                )
                if registered.get("logical") != logical_expected:
                    raise StoreRefused(
                        "proof_corrupt",
                        "retained logical reference does not re-derive",
                    )
                # FULL closed comparison against the NATIVE authority the
                # finish actually has (R11/1): owner namespace, tenant, the
                # served model/template/version the receipt carries, approval
                # agreement, revision and current policy epoch. Without this,
                # a valid closed record whose NON-body fields were altered
                # after the POST committed an allow receipt.
                owner_expected = (
                    f"{owner.credential_id}|{owner.account_id}|{owner.tenant_id}"
                    f"|{owner.endpoint_id}|{owner.canonical_base_url}"
                    f"|{owner.enrollment_generation}"
                )
                if registered.get("owner") != owner_expected:
                    raise StoreRefused(
                        "proof_corrupt", "retained proof owner does not match the finishing owner"
                    )
                if registered.get("tenant") != owner.tenant_id:
                    raise StoreRefused(
                        "proof_corrupt", "retained proof tenant does not match the finishing owner"
                    )
                if registered.get("epoch") != int(expected_epoch):
                    raise StoreRefused(
                        "policy_stale", "retained proof epoch is not the finishing epoch"
                    )
                if receipt is not None:
                    if registered.get("body") != receipt.body_sha256:
                        raise StoreRefused(
                            "proof_corrupt", "retained proof body does not match the receipt"
                        )
                    # (The served model is checked by APPROVED-MAP
                    # membership below, never by equality to the registered
                    # default: a legitimate resolver alias serves an
                    # approved identity that need not be the default string.)
                    if registered.get("template") != receipt.template_sha256:
                        raise StoreRefused(
                            "proof_corrupt",
                            "retained proof template does not match the verdict's template",
                        )
                    if registered.get("version") != receipt.prompt_version:
                        raise StoreRefused(
                            "proof_corrupt",
                            "retained proof version does not match the verdict's prompt version",
                        )
                    if receipt.model not in list(registered.get("approved") or []):
                        raise StoreRefused(
                            "proof_corrupt",
                            "the served model is not in the retained approved map",
                        )
                if (
                    receipt is not None
                    and envelope_digest is not None
                    and registered.get("envelope") != envelope_digest
                ):
                    raise StoreRefused(
                        "proof_corrupt", "retained proof envelope does not match the receipt"
                    )
                if (
                    admission_revision is not None
                    and registered.get("revision") != admission_revision
                ):
                    raise StoreRefused(
                        "proof_corrupt",
                        "retained proof revision is not the committed admission revision",
                    )
            policy_row = conn.execute(
                "SELECT epoch FROM screening_policy WHERE owner_key = ?", (key,)
            ).fetchone()
            if policy_row is None or int(policy_row["epoch"]) != expected_epoch:
                # A policy published after dispatch invalidates this proof.
                raise StoreRefused("policy_stale", "accepted policy changed during the run")
            if receipt is not None:
                self._ensure_receipt_rendered_template_column(conn)
                existing = conn.execute(
                    "SELECT * FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
                    (key, message_id),
                ).fetchone()
                fresh_revision = admission_revision or _fingerprint_revision(fingerprint)
                fresh_rendered = (
                    rendered_template_sha256
                    if isinstance(rendered_template_sha256, str)
                    and _HEX64.fullmatch(rendered_template_sha256)
                    else None
                )
                fresh_sender_kind = (
                    prompt_sender_kind
                    if isinstance(prompt_sender_kind, str) and prompt_sender_kind
                    else None
                )
                fresh_sender_account = (
                    sender_account_id
                    if isinstance(sender_account_id, str) and sender_account_id
                    else (
                        attempt["sender_account_id"]
                        if isinstance(attempt["sender_account_id"], str)
                        and attempt["sender_account_id"]
                        else None
                    )
                )
                fresh_conv_id = (
                    conversation_id
                    if isinstance(conversation_id, str) and conversation_id
                    else None
                )
                fresh_thread_root = (
                    thread_root_id if isinstance(thread_root_id, str) and thread_root_id else None
                )
                fresh_ctx_digest = (
                    prompt_context_digest
                    if isinstance(prompt_context_digest, str) and prompt_context_digest
                    else None
                )
                fresh_trust_tier = (
                    prompt_trust_tier
                    if isinstance(prompt_trust_tier, str) and prompt_trust_tier in _TRUST_TIERS
                    else None
                )
                fresh_addressed = (
                    prompt_addressed
                    if isinstance(prompt_addressed, str)
                    and prompt_addressed in _PROMPT_ADDRESSED_VALUES
                    else None
                )
                if existing is not None:
                    same = (
                        existing["verdict"] == receipt.verdict
                        and existing["model"] == receipt.model
                        and existing["prompt_version"] == receipt.prompt_version
                        and existing["template_sha256"] == receipt.template_sha256
                        and existing["body_sha256"] == receipt.body_sha256
                        and tuple(sorted(_decode_categories_text(existing["categories"])))
                        == tuple(sorted(receipt.categories))
                        and existing["envelope_digest"] == envelope_digest
                    )
                    # Classified even when the replay tuple matches: that tuple
                    # omits the admission revision, so an identical allow under
                    # a MOVED revision used to "replay" onto a row every later
                    # fence refuses as stale_proof. A damaged row that matches
                    # still replays exactly as before (``transition`` None).
                    transition = self._write_once_transition(
                        conn,
                        owner,
                        key,
                        existing=existing,
                        receipt=receipt,
                        envelope_digest=envelope_digest,
                        fresh_revision=fresh_revision,
                        expected_epoch=expected_epoch,
                    )
                    if transition == "supersede":
                        _supersede_receipt(
                            conn,
                            key=key,
                            message_id=message_id,
                            reason=RECEIPT_SUPERSEDED_LIVE_ALLOW,
                            attempt_id=attempt_id,
                            head={
                                "body_sha256": receipt.body_sha256,
                                "template_sha256": receipt.template_sha256,
                                "prompt_version": receipt.prompt_version,
                                "model": receipt.model,
                                "verdict": receipt.verdict,
                                "categories": json.dumps(sorted(receipt.categories)),
                                "envelope_digest": envelope_digest,
                                "admission_revision": fresh_revision,
                                "policy_epoch": expected_epoch,
                                "creator_generation": owner.enrollment_generation,
                                "created_at": time.time(),
                                "rendered_template_sha256": fresh_rendered,
                                "screener_preferred": 1,
                                "prompt_sender_kind": fresh_sender_kind,
                                "sender_account_id": fresh_sender_account,
                                "conversation_id": fresh_conv_id,
                                "thread_root_id": fresh_thread_root,
                                "prompt_context_digest": fresh_ctx_digest,
                                "prompt_trust_tier": fresh_trust_tier,
                                "prompt_addressed": fresh_addressed,
                            },
                        )
                    elif not same and transition != "replay":
                        # Write-once: a committed allow is never replaced by a
                        # reject (or any rewrite) through this path.
                        _log_write_once_conflict(
                            message_id,
                            existing,
                            receipt,
                            envelope_digest=envelope_digest,
                            admission_revision=admission_revision,
                        )
                        raise StoreRefused("write_once_conflict", message_id)
                else:
                    conn.execute(
                        "INSERT INTO screening_receipts (owner_key, message_id, body_sha256, "
                        "template_sha256, prompt_version, model, verdict, categories, "
                        "envelope_digest, admission_revision, policy_epoch, "
                        "creator_generation, created_at, rendered_template_sha256, "
                        "screener_preferred, prompt_sender_kind, sender_account_id, "
                        "conversation_id, thread_root_id, prompt_context_digest, "
                        "prompt_trust_tier, prompt_addressed) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            key,
                            message_id,
                            receipt.body_sha256,
                            receipt.template_sha256,
                            receipt.prompt_version,
                            receipt.model,
                            receipt.verdict,
                            json.dumps(sorted(receipt.categories)),
                            envelope_digest,
                            # The revision is an explicit parameter now: the
                            # canonical job digest is no longer a packed
                            # "revision|digest" string the old helper could
                            # parse (R5), and a receipt must store the
                            # snapshot's own revision so cache consumption
                            # matches on it.
                            fresh_revision,
                            expected_epoch,
                            owner.enrollment_generation,
                            time.time(),
                            fresh_rendered,
                            1 if receipt.screener_preferred is True else 0,
                            fresh_sender_kind,
                            fresh_sender_account,
                            fresh_conv_id,
                            fresh_thread_root,
                            fresh_ctx_digest,
                            fresh_trust_tier,
                            fresh_addressed,
                        ),
                    )
                conn.execute(
                    "UPDATE screening_attempts SET committed_message_id = ? "
                    "WHERE attempt_id = ?",
                    (message_id, attempt_id),
                )
                conn.execute(
                    "DELETE FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                    (key, message_id),
                )
                self._clear_unusable_passes(conn, key, message_id)
            else:
                # WRITE-ONCE per attempt (reviewer R7): once this attempt has
                # committed a receipt, a later hold for the same attempt is
                # refused — an attempt's outcome is exactly one thing.
                if attempt["committed_message_id"] is not None:
                    raise StoreRefused(
                        "write_once_conflict", "attempt already committed its outcome"
                    )
                # Upsert, never REPLACE (PR #3063 review m10): a re-drive held
                # again for a NEW reason must keep the row's ``created_at``,
                # or the owner-visible hold age resets on every pass.
                self._ensure_hold_failure_class_column(conn)
                conn.execute(
                    "INSERT INTO screening_holds (owner_key, message_id, hold_code, "
                    "retry_at, created_at, failure_class) VALUES (?,?,?,?,?,?) "
                    + _HOLD_UPSERT_CLASSED,
                    (
                        key,
                        message_id,
                        hold_code,
                        retry_at,
                        time.time(),
                        _closed_failure_class(failure_class),
                    ),
                )

    def screen_schedule(self, owner: OwnerSnapshot) -> dict[str, Any] | None:
        """The durable scheduling row (cursor + lease), or None when absent.

        Keyed by the ACCOUNT SCOPE (hub URL + account id) — the same key the
        aggregate budget uses. A credential, tenant or endpoint change must
        not create a second rotation/lease for the same Radient account
        (QA: two valid namespaces both owned a turn).
        """

        with self._connect() as conn:
            self._init(conn)
            row = conn.execute(
                "SELECT last_sender, lease_holder, lease_expires FROM screening_schedule "
                "WHERE owner_key = ?",
                (self._account_scope(owner),),
            ).fetchone()
            return dict(row) if row is not None else None

    def set_screen_cursor(self, owner: OwnerSnapshot, last_sender: str) -> None:
        """Persist the rotation cursor (metadata only, never message content)."""

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            conn.execute(
                "INSERT INTO screening_schedule (owner_key, last_sender) VALUES (?, ?) "
                "ON CONFLICT(owner_key) DO UPDATE SET last_sender = excluded.last_sender",
                (self._account_scope(owner), last_sender),
            )

    def claim_screen_turn(
        self, owner: OwnerSnapshot, *, holder_prefix: str, now: float, ttl: float
    ) -> str | None:
        """Conditional one-at-a-time lease (CAS); returns an UNFORGEABLE token.

        The minted token (never a reusable holder label) is what identifies
        THIS turn: release/renew compare the exact token, so a previous
        holder — even one sharing a process/worker label after re-enrollment
        or a nested acquisition — can never clear a successor's lease. The
        TTL is floored at ``_MIN_TURN_TTL`` so an admitted dispatch (bounded
        by the screening wall time) cannot outlive its own lease and let a
        second worker in mid-call; short TTLs fail CLOSED, not open.
        """

        ttl = max(ttl, self._MIN_TURN_TTL)
        # The token binds the INITIATING frame (credential/tenant/endpoint/
        # generation), not just hub/account (R7/Q15-6): release/renew/match
        # re-derive the caller's frame and compare it to the token's, so a
        # DIFFERENT but LIVE owner on the same account holding this exact
        # string still cannot borrow, release or renew the turn.
        token = f"{holder_prefix}:{uuid.uuid4()}:{_owner_frame_digest(owner)}"
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            row = conn.execute(
                "SELECT lease_holder, lease_expires FROM screening_schedule WHERE owner_key = ?",
                (self._account_scope(owner),),
            ).fetchone()
            if row is not None:
                held_by = row["lease_holder"]
                expires = float(row["lease_expires"] or 0.0)
                if held_by and expires > now:
                    return None
            conn.execute(
                "INSERT INTO screening_schedule (owner_key, lease_holder, lease_expires) "
                "VALUES (?, ?, ?) ON CONFLICT(owner_key) DO UPDATE SET "
                "lease_holder = excluded.lease_holder, lease_expires = excluded.lease_expires",
                (self._account_scope(owner), token, now + ttl),
            )
            return token

    def screen_turn_matches(self, owner: OwnerSnapshot, *, turn: str, now: float) -> bool:
        """Whether ``turn`` still holds this account's live lease."""

        with self._connect() as conn:
            self._init(conn)
            # Generation fence (R6/Q15): an OLD owner snapshot that kept a
            # successor's capability token must not be able to act on it —
            # only a snapshot whose enrollment generation is still LIVE may.
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return False
            # Initiating-frame fence (R7/Q15-6): the token must carry THIS
            # caller's own frame — a different live owner given the token
            # string cannot borrow it.
            if not _owner_frame_ok(turn, owner):
                return False
            row = conn.execute(
                "SELECT lease_holder, lease_expires FROM screening_schedule WHERE owner_key = ?",
                (self._account_scope(owner),),
            ).fetchone()
            if row is None or row["lease_holder"] != turn:
                return False
            return float(row["lease_expires"] or 0.0) > now

    def release_screen_turn(self, owner: OwnerSnapshot, *, turn: str) -> bool:
        """Conditional release: only the EXACT live token can clear the lease."""

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return False
            if not _owner_frame_ok(turn, owner):
                return False
            row = conn.execute(
                "SELECT lease_holder FROM screening_schedule WHERE owner_key = ?",
                (self._account_scope(owner),),
            ).fetchone()
            if row is None or row["lease_holder"] != turn:
                return False
            conn.execute(
                "UPDATE screening_schedule SET lease_holder = NULL, lease_expires = NULL "
                "WHERE owner_key = ?",
                (self._account_scope(owner),),
            )
            return True

    def renew_screen_turn(self, owner: OwnerSnapshot, *, turn: str, now: float, ttl: float) -> bool:
        """Extend the SAME turn's lease (never a different holder's)."""

        ttl = max(ttl, self._MIN_TURN_TTL)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return False
            if not _owner_frame_ok(turn, owner):
                return False
            row = conn.execute(
                "SELECT lease_holder FROM screening_schedule WHERE owner_key = ?",
                (self._account_scope(owner),),
            ).fetchone()
            if row is None or row["lease_holder"] != turn:
                return False
            conn.execute(
                "UPDATE screening_schedule SET lease_expires = ? WHERE owner_key = ?",
                (now + ttl, self._account_scope(owner)),
            )
            return True

    def schema_problem(self) -> str | None:
        """The refusal code of the CURRENT schema/state, or None when sound.

        ``resolve_owner`` (H2 discipline) reports a damaged or unknown store
        as NO AUTHORITY (None) rather than an error; callers that must name
        WHY nothing resolved (a durable hold reason, H3-Q8) ask this next.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
            return None
        except StoreRefused as failure:
            return failure.code
        except sqlite3.Error:
            return "state_unreadable"

    def persist_hold(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        hold_code: str,
        *,
        retry_at: float | None = None,
        keep_existing: bool = False,
        failure_class: str | None = None,
        tier: int | None = None,
        no_batch: bool = False,
    ) -> None:
        """Durably quarantine a VALID-LIVE-OWNER early refusal (H3-Q8).

        ``tier`` (``SCREENING_TIER_*``) is the message's budget tier when the
        writer knows it; :meth:`due_screening_holds` serves higher tiers first.
        A re-hold without one keeps the tier already on the row.

        ``no_batch`` marks a message that came out of a VOIDED batch (#3400
        round 2, R2-M1 = S-7): its retry is a single screen, never a batch.
        The mark is STICKY — a re-hold for any later code (a single screen
        refused for budget re-codes the row ``budget_exhausted``, which is
        otherwise batchable) keeps it — and only the row's deletion at a final
        verdict clears it. Without the stickiness, on a budget edge the same
        group was re-batched with its trigger on every refill, voided again,
        and never admitted. It also bounds the cost: a message voids at most
        ONE batch, since every retry after that screens it alone.

        ``failure_class`` is set only by the screening pipeline's
        ``provider_error`` fallback write; any other caller writes NULL.

        Early holds (no usable default, template floor mismatch, budget
        exhaustion) happen before any attempt row exists; their per-item
        reason must still survive an inbox refresh instead of disappearing.
        An invalid owner gets no fresh writes at all (this method refuses —
        a non-resolving namespace must not accumulate state).

        ``keep_existing`` writes only when no row exists for the message. The
        connector's stale-claim park uses it: a row already there is already
        a durable retry (possibly the live claimant's own hold, written after
        its release), and overwriting it with a park that later retires on
        that release would drop the message.
        """

        # An existing row keeps its ``created_at`` either way (PR #3063
        # review m10): ``keep_existing`` leaves it untouched; otherwise the
        # code and schedule move IN PLACE. INSERT OR REPLACE deleted and
        # re-inserted the row, so every re-hold reset the visible hold age.
        on_conflict = (
            "ON CONFLICT(owner_key, message_id) DO NOTHING"
            if keep_existing
            else _HOLD_UPSERT_CLASSED
        )
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_hold_failure_class_column(conn)
            self._ensure_hold_tier_column(conn)
            if not keep_existing:
                on_conflict += (
                    ", tier = COALESCE(excluded.tier, screening_holds.tier)"
                    ", no_batch = MAX(COALESCE(excluded.no_batch, 0), "
                    "COALESCE(screening_holds.no_batch, 0))"
                )
            conn.execute(
                "INSERT INTO screening_holds (owner_key, message_id, hold_code, "
                "retry_at, created_at, failure_class, tier, no_batch) "
                "VALUES (?,?,?,?,?,?,?,?) " + on_conflict,
                (
                    _owner_key(owner),
                    _contentless_delivery_key(message_id),
                    hold_code,
                    retry_at,
                    time.time(),
                    _closed_failure_class(failure_class),
                    tier if isinstance(tier, int) and not isinstance(tier, bool) else None,
                    1 if no_batch else None,
                ),
            )

    def screening_hold(self, owner: OwnerSnapshot, message_id: str) -> dict[str, Any] | None:
        """The durable hold row, if any (H4 surfaces it; H3 only writes it)."""

        try:
            with self._connect() as conn:
                self._init(conn)
                row = _screening_hold_row(
                    conn, _owner_key(owner), _contentless_delivery_key(message_id), message_id
                )
                if row is None:
                    return None
                return {
                    "hold_code": row["hold_code"],
                    "retry_at": row["retry_at"],
                    "created_at": row["created_at"],
                }
        except sqlite3.Error:
            return None

    def screening_hold_first_held_at(self, owner: OwnerSnapshot, message_id: str) -> float | None:
        """When this message was FIRST held, from the durable rows; ``None`` if unheld.

        WHY (operator report 2026-11-17). The screening-unavailable escalation
        (``screening._aged_review_hold``) needs a hold age that a connector
        restart cannot reset, so it must not come from the loop's in-memory
        ``_RETRY_ATTEMPTS``. ``created_at`` is that fact: every re-hold upserts IN
        PLACE and keeps it (``persist_hold``, PR #3063 m10).

        WHY THE MINIMUM ACROSS BOTH KEYSPACES. A held conversation message has
        two rows (:func:`_screening_hold_row`): the screener's bare ``bcmsg_``
        row, which :meth:`retire_due_bare_conversation_holds` deletes every tick
        once due — so its ``created_at`` restarts on every pass — and the
        connector's composite feed-ref row, which lives until a verdict. The
        earliest of them is the age the sender has actually waited. Read-only;
        a damaged store answers ``None`` (no escalation, the old behaviour).
        """

        from local_operator.team_bridge.types import (
            CONVERSATION_FEED_KIND,
            CONVERSATION_FEED_TYPE,
            is_conversation_message_id,
        )

        owner_key = _owner_key(owner)
        try:
            exact = _contentless_delivery_key(message_id)
        except StoreRefused:
            return None
        try:
            with self._connect() as conn:
                self._init(conn)
                stamps: list[float] = []
                row = conn.execute(
                    "SELECT created_at FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                    (owner_key, exact),
                ).fetchone()
                if row is not None and row["created_at"] is not None:
                    stamps.append(float(row["created_at"]))
                if is_conversation_message_id(message_id):
                    prefix = f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}="
                    for candidate in conn.execute(
                        "SELECT message_id, created_at FROM screening_holds "
                        "WHERE owner_key = ? AND substr(message_id, 1, ?) = ? "
                        "AND instr(message_id, ?) > 0",
                        (owner_key, len(prefix), prefix, f"/{message_id}/"),
                    ).fetchall():
                        if (
                            screening_hold_message_id(str(candidate["message_id"])) == message_id
                            and candidate["created_at"] is not None
                        ):
                            stamps.append(float(candidate["created_at"]))
        except sqlite3.Error:
            return None
        finite = [stamp for stamp in stamps if math.isfinite(stamp)]
        return min(finite) if finite else None

    def note_aged_hold(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        now: float,
        clock: str = HOLD_CLOCK_REVIEW,
    ) -> float | None:
        """Stamp (once) and return when this message entered a hold on ``clock``.

        PR #4212 S-5: the escalation clock starts at the first hold under a code
        that may age, not at the row's ``created_at``. Round 2 (R2-1): one stamp
        per clock, so owner-action time never counts as screening delay. Written
        only while a hold row for the message exists (``None`` otherwise, which
        never converts anything); the first stamp wins (``INSERT OR IGNORE``).
        Cleared with every terminal outcome by :meth:`_clear_unusable_passes`.
        """

        if self.screening_hold_first_held_at(owner, message_id) is None:
            return None
        owner_key = _owner_key(owner)
        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                self._require_live(conn, owner)
                _ensure_aged_hold_table(conn)
                conn.execute(
                    "INSERT OR IGNORE INTO screening_hold_clocks "
                    "(owner_key, message_id, clock, first_at) VALUES (?, ?, ?, ?)",
                    (owner_key, message_id, clock, float(now)),
                )
                row = conn.execute(
                    "SELECT first_at FROM screening_hold_clocks "
                    "WHERE owner_key = ? AND message_id = ? AND clock = ?",
                    (owner_key, message_id, clock),
                ).fetchone()
        except (sqlite3.Error, StoreRefused):
            return None
        if row is None:
            return None
        first = float(row["first_at"])
        return first if math.isfinite(first) else None

    def clear_hold_clock(self, owner: OwnerSnapshot, message_id: str, *, clock: str) -> None:
        """Drop ONE clock's stamp for a message (R2-1); best effort, never raises.

        Called on every owner-action pass for the REVIEW clock: while the owner
        must act, the screening-review clock does not run, so a message that
        waited hours for a sign-in starts its screening clock afresh afterwards.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                self._require_live(conn, owner)
                _ensure_aged_hold_table(conn)
                conn.execute(
                    "DELETE FROM screening_hold_clocks "
                    "WHERE owner_key = ? AND message_id = ? AND clock = ?",
                    (_owner_key(owner), message_id, clock),
                )
        except (sqlite3.Error, StoreRefused):
            return

    def screening_auto_rescreen_due(
        self, owner: OwnerSnapshot, message_id: str, *, now: float | None = None
    ) -> bool:
        """Read-only: is an automatic re-screen slot currently due for ``message_id``?

        Same due predicate as :meth:`claim_screening_auto_rescreen` WITHOUT
        inserting anything: slot 1 absent, OR (``now - slot1.first_at >=
        SCREENING_AUTO_RESCREEN_GAP_S`` and slot 2 absent). Keyed by the BARE
        ``message_id`` (``screening_hold_message_id``), matching ``note_aged_hold``
        and ``_clear_unusable_passes``'s bare-id clock cleanup.
        """

        bare = screening_hold_message_id(str(message_id))
        if not bare:
            return False
        when = time.time() if now is None else float(now)
        try:
            with self._connect_readonly() as conn:
                if conn is None:
                    return False
                exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'screening_hold_clocks'"
                ).fetchone()
                if exists is None:
                    # Table not created on this store yet: no slot was ever
                    # claimed, so slot 1 IS absent -> an auto-rescreen is due.
                    return True
                rows = conn.execute(
                    "SELECT clock, first_at FROM screening_hold_clocks "
                    "WHERE owner_key = ? AND message_id = ? AND clock IN (?, ?)",
                    (
                        _owner_key(owner),
                        bare,
                        HOLD_CLOCK_AUTO_RESCREEN_1,
                        HOLD_CLOCK_AUTO_RESCREEN_2,
                    ),
                ).fetchall()
        except sqlite3.Error:
            return False
        return self._auto_rescreen_due_rows(rows, when)

    @staticmethod
    def _auto_rescreen_due_rows(rows: Sequence[sqlite3.Row], now: float) -> bool:
        stamps: dict[str, float] = {}
        for row in rows:
            try:
                stamps[str(row["clock"])] = float(row["first_at"])
            except (TypeError, ValueError):
                return False  # unreadable stamp: fail closed, never hot-loop
        first = stamps.get(HOLD_CLOCK_AUTO_RESCREEN_1)
        if first is None:
            return True
        if not math.isfinite(first):
            return False
        if HOLD_CLOCK_AUTO_RESCREEN_2 in stamps:
            return False
        return now - first >= SCREENING_AUTO_RESCREEN_GAP_S

    def claim_screening_auto_rescreen(
        self, owner: OwnerSnapshot, message_id: str, *, now: float | None = None
    ) -> bool:
        """Atomically claim ONE of at most two automatic re-screen slots, or False.

        Single ``BEGIN IMMEDIATE`` transaction, live-owner fenced. Slot 1 is
        inserted (``first_at = now``) when absent; slot 2 is inserted only when
        absent AND ``now - slot1.first_at >= SCREENING_AUTO_RESCREEN_GAP_S``.
        At most two automatic dispatches per message lifetime, at least 10 min
        apart, durable across restarts. Busy/store refusal answers ``False``
        safely (never raises).
        """

        bare = screening_hold_message_id(str(message_id))
        if not bare:
            return False
        when = time.time() if now is None else float(now)
        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                self._require_live(conn, owner)
                _ensure_aged_hold_table(conn)
                rows = conn.execute(
                    "SELECT clock, first_at FROM screening_hold_clocks "
                    "WHERE owner_key = ? AND message_id = ? AND clock IN (?, ?)",
                    (
                        _owner_key(owner),
                        bare,
                        HOLD_CLOCK_AUTO_RESCREEN_1,
                        HOLD_CLOCK_AUTO_RESCREEN_2,
                    ),
                ).fetchall()
                if not self._auto_rescreen_due_rows(rows, when):
                    return False
                slot = (
                    HOLD_CLOCK_AUTO_RESCREEN_1
                    if HOLD_CLOCK_AUTO_RESCREEN_1 not in {str(r["clock"]) for r in rows}
                    else HOLD_CLOCK_AUTO_RESCREEN_2
                )
                conn.execute(
                    "INSERT INTO screening_hold_clocks "
                    "(owner_key, message_id, clock, first_at) VALUES (?, ?, ?, ?)",
                    (_owner_key(owner), bare, slot, when),
                )
                return True
        except (sqlite3.Error, StoreRefused):
            return False

    def screening_route_evidence(self, owner: OwnerSnapshot) -> dict[str, float | None]:
        """``success_at``, ``message_success_at``, ``canary_failed_at`` (read-only).

        Probes columns on the read-only handle so a store an older binary has
        not migrated yet still reports ``success_at``/``canary_failed_at`` (for
        ``_route_canary`` freshness) while ``message_success_at`` reads ``None``.
        """

        empty: dict[str, float | None] = {
            "success_at": None,
            "canary_failed_at": None,
            "message_success_at": None,
        }
        try:
            with self._connect_readonly() as conn:
                if conn is None:
                    return empty
                exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'screening_route_evidence'"
                ).fetchone()
                if exists is None:
                    return empty
                columns = {
                    r[1] for r in conn.execute("PRAGMA table_info(screening_route_evidence)")
                }
                extra = "message_success_at" if "message_success_at" in columns else "NULL"
                row = conn.execute(
                    f"SELECT success_at, canary_failed_at, {extra} "  # fixed literals only
                    "FROM screening_route_evidence WHERE account_scope = ?",
                    (self._account_scope(owner),),
                ).fetchone()
        except sqlite3.Error:
            return empty
        if row is None:
            return empty

        def _finite(value: Any) -> float | None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if math.isfinite(number) else None

        return {
            "success_at": _finite(row[0]),
            "canary_failed_at": _finite(row[1]),
            "message_success_at": _finite(row[2]),
        }

    def record_canary_failure(self, owner: OwnerSnapshot) -> None:
        """The content-free route canary failed too (S-9): outage evidence. Best effort."""

        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                self._require_live(conn, owner)
                _ensure_last_success_table(conn)
                conn.execute(
                    "INSERT INTO screening_route_evidence (account_scope, canary_failed_at) "
                    "VALUES (?, ?) ON CONFLICT(account_scope) "
                    "DO UPDATE SET canary_failed_at = excluded.canary_failed_at",
                    (self._account_scope(owner), time.time()),
                )
        except (sqlite3.Error, StoreRefused):
            return

    def drop_review_decision(self, owner: OwnerSnapshot, message_id: str) -> None:
        """Remove ONE message's review decision and its release row (round 3, Q3).

        Only for an UNSCREENED decision a re-screen just answered: the screener's
        own decision replaces it, so the owner's next Deliver is a screened
        decision instead of a dead button on a refused release. Never raises.
        """

        key = _owner_key(owner)
        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                self._require_live(conn, owner)
                self._ensure_work_scope_tables(conn)
                conn.execute(
                    "DELETE FROM work_scope_decisions WHERE owner_key = ? AND message_id = ?",
                    (key, message_id),
                )
                conn.execute(
                    "DELETE FROM owner_releases WHERE owner_key = ? AND message_id = ?",
                    (key, message_id),
                )
        except (sqlite3.Error, StoreRefused):
            return

    #: Bounded retries of the one-statement conditional drop under ``busy``.
    #: Each attempt already waits up to ``_BUSY_TIMEOUT_MS`` (2 s), so three
    #: bound the stall a screening pass can take here at about 6 s.
    _UNDECIDED_DROP_ATTEMPTS = 3

    def drop_undecided_review_decision(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        hold_code: str,
        require_verdict: str | None = None,
    ) -> bool:
        """Drop ONE message's review decision row only while the owner has given
        no word on it; return whether a row was dropped. Never raises.

        WHY (#4546 security review S-4). The conflict paths used to read
        ``owner_release(...) is None`` on one connection and then call
        ``drop_review_decision`` in a second transaction, which deletes the
        release row too. An owner Discard committed between the two was erased:
        the owner was told "Discarded", and the next current preferred allow
        delivered the message. Here the "undecided" test and the delete are ONE
        ``BEGIN IMMEDIATE`` statement (``NOT EXISTS`` over ``owner_releases``),
        so a concurrent Discard either commits first (nothing is dropped) or
        waits for this write. A Discard that waits was signed over the row
        this deletes, so its own write re-checks the CURRENT row
        (:meth:`_require_release_matches_decision`) and is refused
        ``snapshot_stale`` instead of recording a word for a row that no longer
        exists (#4570 security S-1). Between this delete and the caller's
        ``record_work_scope_decision`` there is briefly NO decision row; a
        Discard landing in that gap is refused for lack of one, which fails
        closed (the owner re-reads and decides the new row).

        BUSY (#4570 security S-2). Under write contention the statement is
        retried ``_UNDECIDED_DROP_ATTEMPTS`` times (each attempt already waits
        up to the store's busy timeout), then a content-free warning is logged
        and ``False`` returned. The caller cannot reschedule the hold sooner
        from inside the pass: the connector re-writes a ``write_once_conflict``
        hold a day out by its code after the pass returns. So the bounded
        retry is what keeps a Deliver-able row from outliving a current bounce,
        and the warning is what makes a residual failure visible.

        CONSTRAINTS: it never touches ``owner_releases`` — a signed word is
        never deleted on this path. Any release row for the message counts as
        decided, whatever its generation, because erring towards "decided" only
        leaves a stale row in place, while erring the other way loses a word.
        ``hold_code`` (and ``require_verdict`` when given) must still match
        inside the same statement, so a row another pass already replaced is
        left alone. The unscreened-rescreen drop (round 3, Q3) deliberately
        removes a refused release and keeps using ``drop_review_decision``.
        """

        key = _owner_key(owner)
        sql = (
            "DELETE FROM work_scope_decisions WHERE owner_key = ? AND message_id = ? "
            "AND hold_code = ? "
            "AND NOT EXISTS (SELECT 1 FROM owner_releases r "
            "WHERE r.owner_key = ? AND r.message_id = ?)"
        )
        params: list[Any] = [key, message_id, hold_code, key, message_id]
        if require_verdict is not None:
            sql += " AND screener_verdict = ?"
            params.append(require_verdict)
        for _attempt in range(self._UNDECIDED_DROP_ATTEMPTS):
            try:
                with self._connect() as conn:
                    self._init(conn)
                    self._begin_write(conn)
                    self._require_live(conn, owner)
                    self._ensure_work_scope_tables(conn)
                    return conn.execute(sql, params).rowcount > 0
            except StoreRefused as refused:
                if refused.code != "busy":
                    return False
            except sqlite3.OperationalError as error:
                if "locked" not in str(error) and "busy" not in str(error):
                    return False
            except sqlite3.Error:
                return False
        # Closed words only: no id, owner or content (DESIGN §2.2).
        logger.warning(
            "bridge: undecided review drop refused code=busy attempts=%d",
            self._UNDECIDED_DROP_ATTEMPTS,
        )
        return False

    def drop_stale_undecided_review_decision(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        current_epoch: int,
        current_template_sha256: str,
    ) -> bool:
        """Atomically drop a stale-epoch/template undecided ``REVIEW_HOLD_CODES`` row.

        Review MAJOR #2: when ``publish_screening_policy`` advances ``policy_epoch``
        (e.g., ``v6 -> v7``), parked review holds unpark and re-screen. If the new
        epoch holds again, the write-once ``work_scope_decisions`` row from the prior
        epoch would otherwise stay pinned at the old epoch/hold_code — preventing
        re-parking and hiding Deliver/Discard buttons when the hold code shifts.

        Preserves the same atomic ``BEGIN IMMEDIATE`` + ``NOT EXISTS (owner_releases)``
        invariant as :meth:`drop_undecided_review_decision`: a decided row is NEVER
        deleted, ``owner_releases`` is never touched, and ``WRITE_ONCE_CONFLICT_HOLD``
        keeps its own dedicated narrowing rules.
        """

        from local_operator.team_bridge.hold_release import (
            REVIEW_HOLD_CODES,
            WRITE_ONCE_CONFLICT_HOLD,
        )

        codes = sorted(REVIEW_HOLD_CODES - {WRITE_ONCE_CONFLICT_HOLD})
        if not codes:
            return False
        key = _owner_key(owner)
        placeholders = ",".join("?" * len(codes))
        sql = (
            "DELETE FROM work_scope_decisions WHERE owner_key = ? AND message_id = ? "
            f"AND hold_code IN ({placeholders}) "
            "AND (policy_epoch <> ? OR template_sha256 <> ?) "
            "AND NOT EXISTS (SELECT 1 FROM owner_releases r "
            "WHERE r.owner_key = ? AND r.message_id = ?)"
        )
        params: list[Any] = [
            key,
            message_id,
            *codes,
            int(current_epoch),
            current_template_sha256,
            key,
            message_id,
        ]
        for _attempt in range(self._UNDECIDED_DROP_ATTEMPTS):
            try:
                with self._connect() as conn:
                    self._init(conn)
                    self._begin_write(conn)
                    self._require_live(conn, owner)
                    self._ensure_work_scope_tables(conn)
                    return conn.execute(sql, params).rowcount > 0
            except StoreRefused as refused:
                if refused.code != "busy":
                    return False
            except sqlite3.OperationalError as error:
                if "locked" not in str(error) and "busy" not in str(error):
                    return False
            except sqlite3.Error:
                return False
        logger.warning(
            "bridge: stale review drop refused code=busy attempts=%d",
            self._UNDECIDED_DROP_ATTEMPTS,
        )
        return False

    def retire_due_bare_conversation_holds(self, owner: OwnerSnapshot, *, now: float) -> list[str]:
        """Collapse duplicate bare ``bcmsg_`` hold rows and retire due unparked ones.

        WHY (pre-existing on 7f93aad, #3400 QA round 1). Every held
        conversation message has TWO rows: the screening core's hold under the
        bare ``bcmsg_`` id it screened, and the connector's under the encoded
        feed ref, which is the only one that can re-drive the conversation.
        Retiring them before the bounded read gives every slot to a message
        that can move.

        HOLD-KEY DEDUPE. Whenever a sibling composite encoded-ref row exists
        for the same bare ``bcmsg_`` id, the bare duplicate is collapsed into
        the composite row(s) — preserving earliest ``created_at``, highest
        ``tier``, sticky ``no_batch = MAX(...)``, and ``parked = MAX(...)`` —
        and deleted regardless of ``retry_at``. A bare row with no sibling
        composite row is retired only when unparked and due (preserving parked
        bare-only holds for list projection). Live-owner fenced.
        """

        from local_operator.team_bridge.types import is_conversation_message_id

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_hold_tier_column(conn)
            self._ensure_hold_parked_column(conn)
            key = _owner_key(owner)
            rows = conn.execute(
                "SELECT message_id, retry_at, created_at, tier, no_batch, parked "
                "FROM screening_holds WHERE owner_key = ? "
                "AND message_id LIKE 'bcmsg\\_%' ESCAPE '\\'",
                (key,),
            ).fetchall()
            retired: list[str] = []
            for row in rows:
                bare = str(row["message_id"])
                if not is_conversation_message_id(bare):
                    continue
                siblings = [k for k in self._matching_hold_keys(conn, key, bare) if k != bare]
                if siblings:
                    bare_created = float(row["created_at"])
                    bare_tier = row["tier"]
                    bare_no_batch = 1 if row["no_batch"] else 0
                    bare_parked = 1 if row["parked"] else 0
                    for sibling in siblings:
                        conn.execute(
                            "UPDATE screening_holds SET "
                            "created_at = MIN(created_at, ?), "
                            "tier = CASE "
                            "WHEN tier IS NULL THEN ? "
                            "WHEN ? IS NULL THEN tier "
                            "ELSE MAX(tier, ?) END, "
                            "no_batch = MAX(COALESCE(no_batch, 0), ?), "
                            "parked = MAX(COALESCE(parked, 0), ?) "
                            "WHERE owner_key = ? AND message_id = ?",
                            (
                                bare_created,
                                bare_tier,
                                bare_tier,
                                bare_tier,
                                bare_no_batch,
                                bare_parked,
                                key,
                                sibling,
                            ),
                        )
                    retired.append(bare)
                elif not row["parked"] and (
                    row["retry_at"] is None or float(row["retry_at"]) <= float(now)
                ):
                    retired.append(bare)
            conn.executemany(
                "DELETE FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                [(key, message_id) for message_id in retired],
            )
            return retired

    def park_hold(self, owner: OwnerSnapshot, message_id: str) -> bool:
        """Mark ONE exact hold row parked so :meth:`due_screening_holds` skips it."""

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_hold_parked_column(conn)
            cur = conn.execute(
                "UPDATE screening_holds SET parked = 1 WHERE owner_key = ? AND message_id = ?",
                (_owner_key(owner), _contentless_delivery_key(message_id)),
            )
            return bool(cur.rowcount)

    def park_holds_for_message(self, owner: OwnerSnapshot, bare_message_id: str) -> int:
        """Park every bare and composite hold row naming ``bare_message_id``."""

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            return self._park_holds_for_message_in_tx(conn, _owner_key(owner), bare_message_id)

    def parked_screening_holds(self, owner: OwnerSnapshot) -> list[dict[str, Any]]:
        """Every currently parked hold row for the LIVE owner (read-only)."""

        try:
            with self._connect_readonly() as conn:
                if conn is None:
                    return []
                if self._live_generation(conn, owner) != owner.enrollment_generation:
                    return []
                columns = {r[1] for r in conn.execute("PRAGMA table_info(screening_holds)")}
                if "parked" not in columns:
                    return []
                rows = conn.execute(
                    "SELECT message_id, hold_code, retry_at, created_at FROM screening_holds "
                    "WHERE owner_key = ? AND COALESCE(parked, 0) = 1 "
                    "ORDER BY created_at, message_id",
                    (_owner_key(owner),),
                ).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error:
            return []

    def make_message_hold_due(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        conversation_id: str | None = None,
        now: float | None = None,
    ) -> int:
        """Unpark and bring due ONLY the bare & composite hold rows for ``message_id``.

        Called when the owner decides ONE hold (Deliver/Discard) or when one
        parked review hold must wake, instead of waking every other hold sharing
        the same ``hold_code``. Live-owner fenced.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_hold_parked_column(conn)
            return self._make_message_hold_due_in_tx(
                conn,
                _owner_key(owner),
                message_id,
                conversation_id,
                time.time() if now is None else float(now),
            )

    def _make_message_hold_due_in_tx(
        self,
        conn: sqlite3.Connection,
        key: str,
        message_id: str,
        conversation_id: str | None,
        when: float,
    ) -> int:
        """Target only this message's aliases inside an already fenced write."""
        from local_operator.team_bridge.types import (
            CONVERSATION_FEED_KIND,
            CONVERSATION_FEED_TYPE,
            parse_conversation_ref_value,
        )

        prefix = f"{CONVERSATION_FEED_TYPE}:{CONVERSATION_FEED_KIND}="
        keys = self._matching_hold_keys(conn, key, message_id)
        updated = 0
        for stored in keys:
            if conversation_id and stored.startswith(prefix):
                ref = parse_conversation_ref_value(stored[len(prefix) :])
                if ref is not None and ref.conversation_id != conversation_id:
                    continue
            cur = conn.execute(
                "UPDATE screening_holds SET parked = 0, retry_at = ? "
                "WHERE owner_key = ? AND message_id = ?",
                (when, key, stored),
            )
            updated += int(cur.rowcount or 0)
        return updated

    def delete_holds_for_message(self, owner: OwnerSnapshot, message_id: str) -> int:
        """Terminal clear: delete hold rows for ``message_id`` (bare + composite).

        For a pre-upgrade ``legacy_alias`` row, deletes only that exact alias
        key and any bare ``bcmsg_`` duplicate so canonical or sibling legacy
        alias rows are preserved.
        """

        exact = _contentless_delivery_key(message_id)
        bare = screening_hold_message_id(exact)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            key = _owner_key(owner)
            if "/legacy_alias=" in exact:
                keys = list(dict.fromkeys([exact, bare]))
            else:
                keys = self._matching_hold_keys(conn, key, exact)
            deleted = 0
            for stored in keys:
                cur = conn.execute(
                    "DELETE FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                    (key, stored),
                )
                deleted += int(cur.rowcount or 0)
            for counted in {message_id, exact, bare, *keys}:
                self._clear_unusable_passes(conn, key, counted)
            return deleted

    def due_screening_holds(
        self,
        owner: OwnerSnapshot,
        *,
        now: float,
        limit: int = 8,
        only_codes: Collection[str] | None = None,
        skip_codes: Collection[str] = (),
    ) -> list[dict[str, Any]]:
        """DUE quarantine rows for the connector's client-local retry (H4).

        §13.4's hold policy — "purely local quarantine, no server verdict,
        retry with backoff" — needs a consumer; this is the timing read for
        the smallest one. Local metadata only (never a server poll): a NULL
        ``retry_at`` (a hold written before any schedule existed) counts as
        due so it cannot be stranded. Parked rows (``parked = 1``) are excluded
        until explicitly unparked. Read under the live-owner fence; a fenced or
        missing owner reads empty. The retry pass retires the bare ``bcmsg_``
        duplicates first (:meth:`retire_due_bare_conversation_holds`), so the
        bounded read is spent on rows that can move.

        ``only_codes``/``skip_codes`` partition the schedule IN SQL, before the
        bound: the connector runs one pass for fresh work first and one for
        owner-review holds after it, and a `limit`-bounded read filtered in
        Python would let eight ordinary rows starve either pass. Codes match the
        row's stored code exactly (that is what “a hold class” is derived
        from); an empty ``only_codes`` is an empty partition, never "all".
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                if self._live_generation(conn, owner) != owner.enrollment_generation:
                    return []
                columns = {r[1] for r in conn.execute("PRAGMA table_info(screening_holds)")}
                # A read path never alters the table; a store without the
                # column simply has no tiers yet. (Never a bare integer here:
                # SQLite reads ``ORDER BY -1`` as a column index and errors.)
                # A NULL tier sorts LAST. Ranking it as agent-addressed (the
                # #3400 round-2 R2-m1 suggestion) was measured to slow the
                # backlog drain: the screening core's bare ``bcmsg_`` duplicate
                # rows carry no tier, and they then filled the bounded pass
                # ahead of real rows (bench hour 2: 2102 vs 1926 unscreened).
                # Every writer that knows a tier passes it — the pair lane
                # writes the addressed tier explicitly, including a re-drive
                # from a stale-claim park (R3-m1) — so NULL is only a legacy
                # or duplicate row.
                tier = "COALESCE(tier, -1) DESC, " if "tier" in columns else ""
                no_batch = "COALESCE(no_batch, 0)" if "no_batch" in columns else "0"
                parked_clause = "AND COALESCE(parked, 0) = 0 " if "parked" in columns else ""
                # A partition is applied HERE, not by the caller: the bound sits
                # on the result, so filtering afterwards would spend the pass on
                # rows the caller did not ask for.
                params: list[Any] = [_owner_key(owner), float(now)]
                partition = ""
                if only_codes is not None:
                    asked = sorted({str(code) for code in only_codes})
                    if not asked:
                        return []
                    partition += f" AND hold_code IN ({','.join('?' * len(asked))})"
                    params.extend(asked)
                if skip_codes:
                    skipped = sorted({str(code) for code in skip_codes})
                    partition += f" AND hold_code NOT IN ({','.join('?' * len(skipped))})"
                    params.extend(skipped)
                rows = conn.execute(
                    f"SELECT message_id, hold_code, retry_at, created_at, {no_batch} AS no_batch "
                    "FROM screening_holds "
                    "WHERE owner_key = ? AND (retry_at IS NULL OR retry_at <= ?) "
                    f"{parked_clause}"
                    # A quarantined feed ref has no message the retry could
                    # re-drive (its key is a digest, by design): it waits for
                    # the owner, never for the backoff.
                    f"AND hold_code != '{FEED_REF_QUARANTINE_CODE}' "
                    # HIGHEST TIER, THEN OLDEST, among the due rows (agent-server
                    # #294 S-1; #3400 m3): a refill makes a whole backlog due at
                    # once, and the bounded pass must serve a person's DM before
                    # ambient chatter, the longest-waiting first within a tier.
                    f"{partition}"
                    f"ORDER BY {tier}created_at, COALESCE(retry_at, created_at) LIMIT ?",
                    (*params, int(limit)),
                ).fetchall()
                return [
                    {
                        "message_id": row["message_id"],
                        "hold_code": row["hold_code"],
                        "retry_at": row["retry_at"],
                        "created_at": row["created_at"],
                        "no_batch": bool(row["no_batch"]),
                    }
                    for row in rows
                ]
        except sqlite3.Error:
            return []

    def delete_hold(self, owner: OwnerSnapshot, message_id: str) -> bool:
        """Clear ONE hold that reached a terminal outcome.

        The screening receipt commit already deletes the hold it owns; the
        conversation delivery lane keys its hold by the encoded feed ref
        (it must survive a restart to find the conversation again), so its
        terminal outcomes need this one explicit clear. Live-owner fenced and
        conditional on the row existing — a replay that already cleared it is
        not an error.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            deleted = conn.execute(
                "DELETE FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                (_owner_key(owner), _contentless_delivery_key(message_id)),
            )
            # Both spellings: the count is keyed by the id the screener saw.
            for counted in {message_id, _contentless_delivery_key(message_id)}:
                self._clear_unusable_passes(conn, _owner_key(owner), counted)
            return bool(deleted.rowcount)

    def make_holds_due(self, owner: OwnerSnapshot, hold_code: str, *, now: float) -> int:
        """Bring every NOT-YET-DUE hold with ``hold_code`` forward to ``now``.

        For a hold whose release is a LOCAL fact the caller has just observed
        (F8: the owner sent their chief of staff a message), so the message is
        re-driven on this pass instead of after the rest of its doubling
        backoff (up to an hour). Only rows already scheduled in the future
        move; nothing is created, and other codes are untouched. Live-owner
        fenced. Returns how many rows moved.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            updated = conn.execute(
                "UPDATE screening_holds SET retry_at = ? "
                "WHERE owner_key = ? AND hold_code = ? AND retry_at > ?",
                (float(now), _owner_key(owner), hold_code, float(now)),
            )
            return int(updated.rowcount)

    def advance_hold_retry(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        retry_at: float,
        hold_code: str | None = None,
    ) -> bool:
        """Re-schedule ONE still-held message's next attempt (H4 backoff).

        CONDITIONAL on the row still existing: a re-screen that succeeded
        commits its receipt and DELETES the hold, so re-scheduling here must
        never resurrect a quarantine for a delivered message (rowcount is the
        answer, not an assumption). Live-owner fenced.

        ``hold_code`` re-codes the row IN PLACE with the same UPDATE (PR #3063
        review m9): the owner sees how long the message has waited from
        ``created_at``, and re-coding through ``persist_hold``'s INSERT OR
        REPLACE reset that age on every flip of reason.
        """

        key = (_owner_key(owner), _contentless_delivery_key(message_id))
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            if hold_code:
                # A re-code to a DIFFERENT reason drops the old failure class:
                # the class describes the provider failure that parked the
                # row, and must never be reported against another reason.
                self._ensure_hold_failure_class_column(conn)
                updated = conn.execute(
                    "UPDATE screening_holds SET retry_at = ?, hold_code = ?, "
                    "failure_class = CASE WHEN hold_code = ? THEN failure_class ELSE NULL END "
                    "WHERE owner_key = ? AND message_id = ?",
                    (float(retry_at), str(hold_code), str(hold_code), *key),
                )
            else:
                updated = conn.execute(
                    "UPDATE screening_holds SET retry_at = ? "
                    "WHERE owner_key = ? AND message_id = ?",
                    (float(retry_at), *key),
                )
            return bool(updated.rowcount)

    #: Consecutive provider failures that open the account breaker, and the
    #: fixed finite backoff ladder (seconds) it walks per further failure.
    BREAKER_THRESHOLD = 3
    BREAKER_BACKOFF_S = (60.0, 120.0, 240.0, 480.0, 900.0)

    def record_screening_failure(
        self, owner: OwnerSnapshot, *, failure_class: str | None = None
    ) -> float:
        """One provider failure; open/advance the breaker, return ``retry_at``.

        Persisted so a restart cannot forget an open breaker, and FINITE so
        a broken route cannot park an account forever: the ladder stops at
        its last rung until a success resets it. ``failure_class`` is the
        closed class of THIS failure, kept on the breaker row so a later
        ``breaker_open`` hold can say what actually broke (the message it
        parks never met the provider itself).
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_breaker_class_column(conn)
            scope = self._account_scope(owner)
            row = conn.execute(
                "SELECT failures FROM screening_breaker WHERE account_scope = ?", (scope,)
            ).fetchone()
            failures = (int(row["failures"]) if row is not None else 0) + 1
            open_until = 0.0
            if failures >= self.BREAKER_THRESHOLD:
                rung = min(failures - self.BREAKER_THRESHOLD, len(self.BREAKER_BACKOFF_S) - 1)
                open_until = time.time() + self.BREAKER_BACKOFF_S[rung]
            conn.execute(
                "INSERT OR REPLACE INTO screening_breaker "
                "(account_scope, failures, open_until, updated_at, last_failure_class) "
                "VALUES (?,?,?,?,?)",
                (scope, failures, open_until, time.time(), _closed_failure_class(failure_class)),
            )
            return open_until

    def record_screening_success(self, owner: OwnerSnapshot, *, canary: bool = False) -> None:
        """A provider success clears the account breaker and stamps the success.

        ``canary=False`` (default, every real message dispatch response and
        answered stream refusal) stamps BOTH ``success_at`` and
        ``message_success_at``. ``canary=True`` (ONLY ``_route_canary``) stamps
        ONLY ``success_at`` — preserving the #5947 canary freshness window and
        breaker reset without claiming a message screen succeeded. The stamp
        (S-6) is what tells an outage from a message-specific failure: see
        :func:`_ensure_last_success_table`.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            scope = self._account_scope(owner)
            conn.execute("DELETE FROM screening_breaker WHERE account_scope = ?", (scope,))
            _ensure_last_success_table(conn)
            now = time.time()
            if canary:
                conn.execute(
                    "INSERT INTO screening_route_evidence (account_scope, success_at) "
                    "VALUES (?, ?) ON CONFLICT(account_scope) DO UPDATE SET "
                    "success_at = excluded.success_at",
                    (scope, now),
                )
            else:
                conn.execute(
                    "INSERT INTO screening_route_evidence "
                    "(account_scope, success_at, message_success_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(account_scope) DO UPDATE SET "
                    "success_at = excluded.success_at, "
                    "message_success_at = excluded.message_success_at",
                    (scope, now, now),
                )

    def screening_breaker_state(self, owner: OwnerSnapshot) -> dict[str, Any] | None:
        """Current breaker row (contentless: counts, timestamps, last class).

        ``last_failure_class`` is the closed class of the failure that most
        recently advanced the breaker, so a ``breaker_open`` hold can name
        what broke instead of only when it reopens.

        READ PATH IS LOCK-FREE (m1, PR #3212). This runs on every screening
        cycle, and taking the write lock here to run the first-touch ``ALTER``
        meant a contended store escaped ``_screen_core`` step 7 as
        ``StoreRefused("busy")`` instead of a hold -- a read refused by a
        schema upgrade it does not need. The column is therefore PROBED, never
        added: a file last written by an older binary answers with
        ``last_failure_class: None`` ("class unknown") while the breaker itself
        is still enforced, because a missing column must never turn into a
        None breaker — that would silently serve through an OPEN breaker. The
        ``ALTER`` happens on the WRITE path (:meth:`record_screening_failure`),
        which already holds the lock for it.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                columns = "failures, open_until, updated_at"
                if self._breaker_has_class_column(conn):
                    columns = f"{columns}, last_failure_class"
                # Fixed projection built from two literals; the only value is
                # the bound parameter. No caller text reaches the SQL.
                row = conn.execute(
                    f"SELECT {columns} FROM screening_breaker WHERE account_scope = ?",
                    (self._account_scope(owner),),
                ).fetchone()
                if row is None:
                    return None
                state = dict(row)
                # Pre-upgrade row: the breaker is real, only its class is unknown.
                state.setdefault("last_failure_class", None)
                return state
        except sqlite3.Error:
            return None

    # -- claims (CAS lease) --------------------------------------------------

    def claim_status(self, owner: OwnerSnapshot, message_id: str) -> dict[str, Any] | None:
        """The claim row's lifecycle facts for ``message_id`` — never its token.

        WHY (PR #3038 review R2-3): a connector killed mid-spine (launchd
        bootout, reboot) leaves its claim ``held`` until ``expires_at``; the
        restarted connector's spine is then refused ``claimed`` and used to
        consume the feed ref with no retry, so the message was never
        delivered. The loop needs three facts to schedule — not deliver — a
        durable retry: whether the row is still ``held`` (and until when),
        and whether its holder is a CONNECTOR spine (token minted with
        :data:`CONNECTOR_CLAIM_TOKEN_PREFIX`) rather than a session's own
        ``ack working`` claim (which proves the message already reached a
        session). The token itself is lease authority and stays private.
        Read-only; ``None`` only when no row exists. An unreadable store
        raises ``StoreRefused`` (``state_unreadable`` or whatever ``_connect``
        refuses with) rather than reading as "no claim": the loop would take
        a missing claim as "nothing holds this" and retire the retry
        (PR #3063 review m3), so callers must tell the two apart.
        """

        try:
            with self._connect() as conn:
                self._init(conn)
                row = conn.execute(
                    "SELECT token, state, expires_at FROM claims "
                    "WHERE owner_key = ? AND message_id = ?",
                    (_owner_key(owner), message_id),
                ).fetchone()
        except sqlite3.Error as error:
            raise StoreRefused("state_unreadable", "claim row unreadable") from error
        if row is None:
            return None
        return {
            "state": str(row["state"]),
            "expires_at": float(row["expires_at"]),
            "connector": str(row["token"]).startswith(CONNECTOR_CLAIM_TOKEN_PREFIX),
        }

    def claim(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        session_id: str,
        lease_token: str,
        expiry: float,
    ) -> None:
        """Compare-and-set: at most ONE live local claim per message.

        A live claim (state ``held`` and unexpired) refuses a second
        contender; an expired or fenced claim is replaceable but ONLY by a new
        token — a stale token never releases or renews a successor.
        """

        now = time.time()
        if expiry <= now:
            raise StoreRefused("expired_lease", "expiry must be in the future")
        with self._connect() as conn:
            self._init(conn)
            # BEGIN IMMEDIATE takes the write lock BEFORE the read: the
            # SELECT-then-write window QA's scheduler interleaved across two
            # connections (H2-Q6) cannot exist — the second contender waits
            # on the lock, then reads the winner's committed row.
            self._begin_write(conn)
            self._require_live(conn, owner)
            row = conn.execute(
                "SELECT * FROM claims WHERE owner_key = ? AND message_id = ?",
                (_owner_key(owner), message_id),
            ).fetchone()
            if row is not None and row["state"] == "held" and float(row["expires_at"]) > now:
                raise StoreRefused("claimed", "a live claim already holds this message")
            if row is not None and row["token"] == lease_token:
                # Reusing the predecessor's token would let a stale release
                # (same token) hit the successor; a replacement MUST present a
                # fresh token.
                raise StoreRefused(
                    "reused_claim_token", "an expired/released claim needs a NEW lease token"
                )
            conn.execute(
                "INSERT OR REPLACE INTO claims (owner_key, message_id, session_id, token, "
                "generation, expires_at, state) VALUES (?,?,?,?,?,?,'held')",
                (
                    _owner_key(owner),
                    message_id,
                    session_id,
                    lease_token,
                    owner.enrollment_generation,
                    expiry,
                ),
            )

    def renew_claim(
        self, owner: OwnerSnapshot, message_id: str, lease_token: str, expiry: float
    ) -> None:
        """Extend a LIVE claim only: expiry can never be resurrected.

        Refused for a claim that already expired (renewal would turn a dead
        lease back into authority — H2-Q6), for a token that is not the live
        holder, and for a claim minted under a fenced generation.
        """

        now = time.time()
        if expiry <= now:
            raise StoreRefused("expired_lease", "expiry must be in the future")
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            row = conn.execute(
                "SELECT * FROM claims WHERE owner_key = ? AND message_id = ?",
                (_owner_key(owner), message_id),
            ).fetchone()
            if row is None or row["token"] != lease_token or row["state"] != "held":
                raise StoreRefused("not_holder", "renew refused: token is not the live holder")
            if int(row["generation"]) != owner.enrollment_generation:
                raise StoreRefused("stale_generation", "claim was minted under a fenced generation")
            if float(row["expires_at"]) <= now:
                raise StoreRefused("expired_claim", "an expired claim cannot be renewed")
            # The UPDATE re-states the SAME fences: even if this transaction's
            # view were somehow raced by another writer (it cannot be, under
            # BEGIN IMMEDIATE), the row predicate — exact token, held state,
            # exact generation — is what gates the write (QA R2 H2-Q6).
            updated = conn.execute(
                "UPDATE claims SET expires_at = ? WHERE owner_key = ? AND message_id = ? "
                "AND token = ? AND state = 'held' AND generation = ?",
                (expiry, _owner_key(owner), message_id, lease_token, owner.enrollment_generation),
            )
            if updated.rowcount != 1:
                raise StoreRefused("not_holder", "renew refused: holder changed under the write")

    def release_claim(self, owner: OwnerSnapshot, message_id: str, lease_token: str) -> None:
        """Conditional release: only the LIVE holder's exact token may release.

        A fenced or already-released row is not the caller's to touch; a stale
        token never releases a successor (H2-Q6).
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            row = conn.execute(
                "SELECT token, state, generation FROM claims "
                "WHERE owner_key = ? AND message_id = ?",
                (_owner_key(owner), message_id),
            ).fetchone()
            if row is None:
                return
            if row["token"] != lease_token or row["state"] != "held":
                raise StoreRefused("not_holder", "release refused: token is not the live holder")
            if int(row["generation"]) != owner.enrollment_generation:
                raise StoreRefused("stale_generation", "claim was minted under a fenced generation")
            # Fenced conditional write (QA R2 H2-Q6): a successor's row cannot
            # match the old token+generation predicate, so a stale release can
            # never touch it even if evaluation were to interleave.
            updated = conn.execute(
                "UPDATE claims SET state = 'released' WHERE owner_key = ? AND message_id = ? "
                "AND token = ? AND state = 'held' AND generation = ?",
                (_owner_key(owner), message_id, lease_token, owner.enrollment_generation),
            )
            if updated.rowcount != 1:
                raise StoreRefused("not_holder", "release refused: holder changed under the write")

    def drain_feed_refs(self, owner: OwnerSnapshot, upto_seq: int) -> list[str]:
        """Refs durably recorded at or before ``upto_seq``, for the H4 drainer.

        Crash after commit replays nothing (refs are durable); crash BEFORE
        commit replays the feed batch — the same either way: a ref is acted on
        only after it is on disk here. Once handled, the caller DELETES the
        ref (:meth:`delete_feed_refs`), which is what makes consumption
        once-only across polls and restarts (TB-01).
        """

        with self._connect() as conn:
            self._init(conn)
            rows = conn.execute(
                "SELECT ref FROM feed_refs WHERE owner_key = ? AND seq <= ? ORDER BY seq, ref",
                (_owner_key(owner), int(upto_seq)),
            ).fetchall()
            return [row["ref"] for row in rows]

    def delete_feed_refs(self, owner: OwnerSnapshot, refs: Sequence[str]) -> int:
        """DELETE drained refs — once-only durable consumption (TB-01).

        The rows ARE the durable cursor: a ref is deleted only after its
        delivery outcome was handled, so a crash BEFORE the delete replays the
        batch (at-least-once; the receiver's own dedupe absorbs it) and any
        restart AFTER it consumes nothing. Live-owner fenced; bounded by the
        caller's drained list.
        """

        if not refs:
            return 0
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            key = _owner_key(owner)
            deleted = 0
            for ref in refs:
                try:
                    stored = _contentless_delivery_key(str(ref))
                except StoreRefused:
                    # A row an older writer stored before its shape stopped
                    # parsing: delete it by its exact stored spelling. Raising
                    # would roll back the whole drained batch and replay it
                    # forever (the same wedge ``record_feed_batch`` guards).
                    stored = str(ref)
                cur = conn.execute(
                    "DELETE FROM feed_refs WHERE owner_key = ? AND ref = ?",
                    (key, stored),
                )
                deleted += int(cur.rowcount or 0)
            return deleted

    def merge_refs(self, owner: OwnerSnapshot, refs: Sequence[MessageRef]) -> None:
        """Persist refs WITHOUT touching the inbox checkpoint (single reads).

        The same tenant + recipient binding checks as :meth:`merge_page`: a
        single-message read is not a loophole past the owner guard (QA H2-Q1).
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            for ref in refs:
                if ref.tenant_id != owner.tenant_id:
                    raise StoreRefused("wrong_tenant", "item tenant differs from owner")
                self._check_binding(owner, ref)
                conn.execute(
                    "INSERT OR REPLACE INTO deliveries (owner_key, message_id, thread_id, "
                    "tenant_id, seq, msg_type, origin, sender_account_id, sender_endpoint_id, "
                    "recipient_account_id, recipient_endpoint_id, body_hash, delivery_state, "
                    "state_at, request_state, request_expires_at, request_ref) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        _owner_key(owner),
                        ref.message_id,
                        ref.thread_id,
                        ref.tenant_id,
                        ref.seq,
                        ref.message_type,
                        ref.origin,
                        ref.sender_account_id,
                        ref.sender_endpoint_id,
                        ref.recipient_account_id,
                        ref.recipient_endpoint_id,
                        ref.body_hash,
                        ref.delivery_state,
                        ref.state_at,
                        ref.request_state,
                        ref.request_expires_at,
                        ref.request_ref,
                    ),
                )

    def reply_target(self, owner: OwnerSnapshot, message_id: str) -> dict[str, Any] | None:
        """Thread and sender ids of one delivery THIS owner received, or None.

        WHY: ``reply`` answers a received message, so its destination comes
        from the row :meth:`merge_page`/:meth:`merge_refs` wrote after the
        recipient binding check, never from the model's say-so. Owner-keyed,
        tenant-matched and generation-fenced, so a drifted runtime or another
        owner's row resolves nothing. Ids only: no label or body is stored or
        returned. Read-only: an absent store stays absent.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return None
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return None
            row = conn.execute(
                "SELECT thread_id, sender_account_id, sender_endpoint_id FROM deliveries "
                "WHERE owner_key = ? AND message_id = ? AND tenant_id = ?",
                (_owner_key(owner), message_id, owner.tenant_id),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_metadata(self, owner: OwnerSnapshot) -> list[dict[str, Any]]:
        """Whitelisted metadata rows for the egress-free consumers (H4 later).

        Deliberately excludes ack/intent contents and any body-adjacent field;
        the local ``blocked_reviewed`` attention marker is local-only and the
        server ``blocked`` state is never cleared by it.
        """

        with self._connect() as conn:
            self._init(conn)
            rows = conn.execute(
                "SELECT message_id, thread_id, tenant_id, seq, msg_type, origin, "
                "sender_account_id, sender_endpoint_id, recipient_account_id, "
                "recipient_endpoint_id, body_hash, delivery_state, state_at, "
                "request_state, request_expires_at, local_hold_code, attempts, "
                "blocked_reviewed, pending_reconciliation "
                "FROM deliveries WHERE owner_key = ?",
                (_owner_key(owner),),
            ).fetchall()
            return [dict(row) for row in rows]

    # -- channel rename aliases (tool._resolve_channel_name) ------------------
    #
    # WHY. When a hub channel is renamed (``aws-ai-build-day`` -> ``pergamon``)
    # agents keep addressing it by the old name and got a bare "not found". The
    # hub deliberately keeps NO rename history and no names in its audit, so
    # the only place an old name can be remembered is here, on the client,
    # from what this machine has already been shown: the tenant's open
    # conversation list, and only its TENANT-VISIBLE channels. (An inbound
    # message's display name is deliberately NOT a writer: the body read
    # carries no visibility, so it would make a private room's name durable
    # and turn the "renamed or closed" refusal into an existence oracle.)
    #
    # CONSTRAINTS.
    # * NAMES AND IDS ONLY. No body, sender, label or message id ever lands
    #   here; a row is "conversation X was called N between first_seen and
    #   last_seen". This is a deliberate, narrow exception to #2856 (durable
    #   refs carry no display labels): the label is kept in its own table,
    #   never in a ref or a queue key, and only for CHANNELS.
    # * ADVISORY, NEVER AUTHORITY. A row only proposes a candidate id; the
    #   tool re-checks that id against the LIVE list (open and tenant-visible)
    #   before using it, so a stale or private row can never redirect a post.
    # * TENANT-SCOPED. Every read and write names the tenant; an alias learnt
    #   under one tenant is never consulted for another.
    # * ADDITIVE (the ``_ensure_*`` rule, forward-only): created on first use
    #   under the caller's write lock, no schema stamp moves, and an older
    #   binary sharing the file simply never names the table. An absent table
    #   reads as "no aliases known" — the state every store had before.
    #
    # A rename is inferred, not told: the same id seen under a NEW name key
    # gets a new row whose ``first_seen`` is the first sighting of that name,
    # which is when this machine learnt of the rename (an approximation of
    # when it happened: the list is only read when a lookup runs).

    _CHANNEL_ALIAS_DDL = (
        "CREATE TABLE IF NOT EXISTS channel_aliases ("
        "tenant_id TEXT NOT NULL, conversation_id TEXT NOT NULL, "
        "name_key TEXT NOT NULL, display_name TEXT NOT NULL, "
        "first_seen REAL NOT NULL, last_seen REAL NOT NULL, "
        "PRIMARY KEY (tenant_id, conversation_id, name_key))",
        "CREATE INDEX IF NOT EXISTS channel_aliases_by_name "
        "ON channel_aliases (tenant_id, name_key)",
    )

    #: Bound on the rows one tenant's alias table returns to the near-match
    #: scan. Each row is a (channel, name) pair this machine has seen, so even a
    #: large organization with a rename history stays far below it; the bound
    #: exists so a pathological table cannot turn a lookup into a full scan.
    CHANNEL_ALIAS_SCAN_MAX = 2000

    @classmethod
    def _ensure_channel_alias_table(cls, conn: sqlite3.Connection) -> None:
        for statement in cls._CHANNEL_ALIAS_DDL:
            conn.execute(statement)

    def record_channel_names(
        self,
        tenant_id: str,
        sightings: Iterable[tuple[str, str]],
        *,
        now: float | None = None,
    ) -> int:
        """Remember ``(conversation_id, display_name)`` sightings of channels.

        The key is :func:`channel_name_key` of the name, computed HERE so the
        writer (the tool's tenant-visible listing) and the reader
        (``tool._room_name_key``) cannot drift apart.

        An existing (tenant, id, key) row only moves ``last_seen`` (and keeps
        the freshest spelling); a new key for a known id is the rename record.
        Returns the number of sightings written. Raises :class:`StoreRefused`
        like every writer; callers treat this as best-effort.
        """

        rows = [
            (tenant_id, cid, channel_name_key(display), display.strip())
            for cid, display in sightings
            if tenant_id and cid and isinstance(display, str) and channel_name_key(display)
        ]
        if not rows:
            return 0
        stamp = time.time() if now is None else now
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._ensure_channel_alias_table(conn)
            conn.executemany(
                "INSERT INTO channel_aliases "
                "(tenant_id, conversation_id, name_key, display_name, first_seen, last_seen) "
                "VALUES (?,?,?,?,?,?) "
                "ON CONFLICT (tenant_id, conversation_id, name_key) DO UPDATE SET "
                "display_name = excluded.display_name, "
                # A RETURN to an earlier name (b -> a -> b): another name of
                # this id was seen after this row's last sighting, so the
                # current run under this name starts now. Without the reset
                # ``first_seen`` would keep the FIRST run's stamp and the
                # rename would be dated before the old name was ever seen.
                # (SQLite evaluates every SET term against the OLD row.)
                "first_seen = CASE WHEN EXISTS (SELECT 1 FROM channel_aliases AS other "
                "WHERE other.tenant_id = excluded.tenant_id "
                "AND other.conversation_id = excluded.conversation_id "
                "AND other.name_key <> excluded.name_key "
                "AND other.last_seen > channel_aliases.last_seen) "
                "THEN excluded.first_seen ELSE first_seen END, "
                "last_seen = MAX(last_seen, excluded.last_seen)",
                [(*row, stamp, stamp) for row in rows],
            )
        return len(rows)

    def channel_alias_rows_readonly(
        self,
        tenant_id: str,
        *,
        name_key: str | None = None,
        conversation_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Alias rows of ONE tenant, read-only, newest ``last_seen`` first.

        ``name_key`` narrows to every row of every id that EVER held that name
        (the holders plus their other names, which the resolver needs to tell
        the most recent holder and date the rename), through the
        ``(tenant_id, name_key)`` index. That is the resolver's query on
        purpose: an old name stops being seen at the rename, so it is the
        OLDEST row by ``last_seen`` and the first a tenant-wide newest-first
        scan would drop past :data:`CHANNEL_ALIAS_SCAN_MAX`.
        ``conversation_id`` narrows to one id (the primary key's prefix).
        Neither: the bounded tenant-wide scan, for near-match suggestions only.

        Read-only on purpose: a name lookup must not create a store or the
        table. An absent file or table is "no aliases known", not an error.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return []
            present = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'channel_aliases'"
            ).fetchone()
            if present is None:
                return []
            where, args = "tenant_id = ?", [tenant_id]
            if name_key is not None:
                where += (
                    " AND conversation_id IN (SELECT conversation_id FROM channel_aliases "
                    "WHERE tenant_id = ? AND name_key = ?)"
                )
                args += [tenant_id, name_key]
            if conversation_id is not None:
                where += " AND conversation_id = ?"
                args.append(conversation_id)
            rows = conn.execute(
                "SELECT conversation_id, name_key, display_name, first_seen, last_seen "
                f"FROM channel_aliases WHERE {where} "
                "ORDER BY last_seen DESC LIMIT ?",
                (*args, self.CHANNEL_ALIAS_SCAN_MAX),
            ).fetchall()
            return [dict(row) for row in rows]

    # -- B4b owner release (hold_release.py; DESIGN §3.3, DECISIONS D4/D7) -----
    #
    # Two ADDITIVE tables, created on first use like the answer cache and the
    # budget episodes (``IF NOT EXISTS`` under the caller's write lock): an
    # older binary sharing this state file never names them, no schema stamp
    # moves, and an absent table reads as "no decision, no release" — the state
    # every message had before B4b. Neither stores a body, label or reason.
    #
    # ``work_scope_decisions``: the screener's decision for ONE converted hold,
    # written at decision time (D4: eligibility comes from the hop that ANSWERED
    # and is never recomputed from the session or default model later). Kept
    # apart from ``screening_holds`` because a receipt commit deletes the hold
    # row (S-7: the audit must survive the release), and the hold row's
    # composite key spellings are the connector's business.
    #
    # ``owner_releases``: the signed, write-once Deliver/Discard record.

    # Only new signed conversation allows get a row. A missing row on a
    # legacy receipt is UNKNOWN, not evidence that no POST was attempted.
    _OWNER_RELEASE_ADMISSIONS_DDL = (
        "CREATE TABLE IF NOT EXISTS owner_release_admissions ("
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, generation INTEGER NOT NULL, "
        "credential_id INTEGER NOT NULL, conversation_id TEXT NOT NULL, "
        "body_hash TEXT NOT NULL, envelope_digest TEXT NOT NULL, "
        "phase TEXT NOT NULL DEFAULT 'new' CHECK (phase IN "
        "('new','staged','fallback','accepted','refused')), files_hash TEXT, template_sha256 TEXT, "
        "file_count INTEGER, file_reason TEXT, transfer_digest TEXT, "
        "PRIMARY KEY (owner_key, message_id, generation))"
    )

    _WORK_SCOPE_DDL = (
        "CREATE TABLE IF NOT EXISTS work_scope_decisions ("
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
        "conversation_id TEXT NOT NULL DEFAULT '', "
        "body_sha256 TEXT NOT NULL, envelope_digest TEXT NOT NULL, "
        "hold_code TEXT NOT NULL, screener_provider TEXT NOT NULL, "
        "screener_model TEXT NOT NULL, template_sha256 TEXT NOT NULL, "
        "prompt_version TEXT NOT NULL, categories TEXT NOT NULL, "
        "policy_epoch INTEGER NOT NULL, creator_generation INTEGER NOT NULL, "
        "sender_digest TEXT NOT NULL DEFAULT '', eligible INTEGER NOT NULL, "
        "ineligible_reason TEXT, created_at REAL NOT NULL, "
        "notified_at REAL, cleared_at REAL, "
        "PRIMARY KEY (owner_key, message_id))",
        "CREATE TABLE IF NOT EXISTS owner_releases ("
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
        "conversation_id TEXT NOT NULL, body_sha256 TEXT NOT NULL, "
        "envelope_digest TEXT NOT NULL, hold_code TEXT NOT NULL, "
        "screener_provider TEXT NOT NULL, screener_model TEXT NOT NULL, "
        "template_sha256 TEXT NOT NULL, categories TEXT NOT NULL, "
        "word TEXT NOT NULL, decided_at REAL NOT NULL, account_id TEXT NOT NULL, "
        "key_id TEXT NOT NULL, signature TEXT NOT NULL, surface TEXT NOT NULL, "
        "creator_generation INTEGER NOT NULL, outcome TEXT NOT NULL, outcome_at REAL, "
        "PRIMARY KEY (owner_key, message_id))",
        # One proof for the entire frozen selection. Per-item rows contain only
        # a tagged reference; a v1 verifier cannot mistake it for a signature.
        "CREATE TABLE IF NOT EXISTS owner_release_batches ("
        "owner_key TEXT NOT NULL, creator_generation INTEGER NOT NULL, batch_id TEXT NOT NULL, "
        "batch_manifest TEXT NOT NULL, batch_signature TEXT NOT NULL, "
        "batch_window_cert TEXT NOT NULL DEFAULT '', "
        "PRIMARY KEY (owner_key, creator_generation, batch_id))",
        # The audit receipt of a LOCAL-ONLY terminal Discard
        # (:meth:`record_owner_release_local_terminal`), the ``credential_heals``
        # shape: one row per settled message saying which signed record was
        # settled, why it could only settle locally, the Deliver deadline that
        # made it eligible, and when. Ids, closed words and times only. Kept
        # beside ``owner_releases`` rather than as columns on it so the signed
        # row, its payload and ``release_matches_decision`` stay byte-identical.
        # HUMAN MESSAGE EDIT (client design §5.2). Each revision is its own
        # subject (the hub mints a ``bcmsg_`` revision id), so every receipt,
        # hold and release table above works per revision unchanged. These two
        # rows are the only edit-specific state, additive like the rest:
        #
        # ``edit_revisions``: which original a revision subject edits, written
        # when the connector first handles that revision. It is the ONLY way to
        # find an earlier revision of a message later (a rejected revision
        # leaves no hold row naming its original), so rev 3 can see that rev 2
        # was refused and keep the review the probe loop needs.
        #
        # ``edit_supersessions``: write-once — this subject's pending review (or
        # its local reject) was replaced by revision ``superseded_by``. The
        # subject's receipt, decision and release rows are NEVER modified; they
        # stay valid evidence for their own ``body_sha256``.
        "CREATE TABLE IF NOT EXISTS edit_revisions ("
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, edit_of TEXT NOT NULL, "
        "revision INTEGER NOT NULL, conversation_id TEXT NOT NULL, "
        "creator_generation INTEGER NOT NULL, at REAL NOT NULL, "
        "PRIMARY KEY (owner_key, message_id))",
        "CREATE TABLE IF NOT EXISTS edit_supersessions ("
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, superseded_by TEXT NOT NULL, "
        "revision INTEGER NOT NULL, prior_hold_code TEXT NOT NULL, "
        "creator_generation INTEGER NOT NULL, at REAL NOT NULL, "
        "PRIMARY KEY (owner_key, message_id))",
        "CREATE TABLE IF NOT EXISTS owner_release_local_terminals ("
        "owner_key TEXT NOT NULL, message_id TEXT NOT NULL, "
        "conversation_id TEXT NOT NULL, creator_generation INTEGER NOT NULL, "
        "outcome TEXT NOT NULL, reason TEXT NOT NULL, key_id TEXT NOT NULL, "
        "account_id TEXT NOT NULL, decided_at REAL NOT NULL, "
        "deliver_until REAL NOT NULL, at REAL NOT NULL, "
        "PRIMARY KEY (owner_key, message_id))",
    )

    #: Amendment 2 columns (S-1, m3), added by ``ALTER`` so a table an earlier
    #: build of this PR created keeps working. A row written before them reads
    #: ``screener_preferred = 0``: it can never be released (fail closed).
    _WORK_SCOPE_ADDED = (
        ("work_scope_decisions", "screener_verdict", "TEXT NOT NULL DEFAULT ''"),
        ("work_scope_decisions", "screener_hop", "INTEGER NOT NULL DEFAULT -1"),
        ("work_scope_decisions", "screener_preferred", "INTEGER NOT NULL DEFAULT 0"),
        # Holds triage 2026-11-18 (d): the screener's own REASON, capped at
        # :data:`SCREENER_REASON_MAX` characters, so a hold's calibration can be
        # audited after the fact (it lived only in ``ScreenResult``'s memory, so
        # every over-trigger diagnosis was inference). NULL on rows written
        # before it and on holds no model reason produced. OWNER-VISIBLE ONLY:
        # it is untrusted model text about untrusted teammate text, so it is
        # never logged, never put in a prompt, never published to the hub, and
        # it is NOT part of the signed release payload (``hold_release``).
        ("work_scope_decisions", "screener_reason", "TEXT"),
        # The hub-stated sender CLASS (``human`` | ``agent``) the envelope carried
        # when the decision was written; NULL on a legacy row and on an unknown
        # kind. It decides ONE thing: whether a review hold on a person's message
        # raises an owner notice (``hold_release.person_notice_class``). It is
        # deliberately NOT in ``hold_release._BOUND_FIELDS`` or
        # ``batch_decision_token``, so signed releases and batch manifests stay
        # byte-identical. Written at insert (and by the one-shot backfill, which
        # touches only never-notified rows); never updated afterwards.
        ("work_scope_decisions", "sender_kind", "TEXT"),
        # Closed v10 sender trust tier captured at decision write time for
        # owner audit/display only (never enters signed release payloads).
        ("work_scope_decisions", "trust_tier", "TEXT"),
        ("owner_releases", "screener_verdict", "TEXT NOT NULL DEFAULT ''"),
        ("owner_releases", "screener_hop", "INTEGER NOT NULL DEFAULT -1"),
        ("owner_releases", "screener_preferred", "INTEGER NOT NULL DEFAULT 0"),
        # Anchor-signed `WindowGrant` delegating a batch signature to the
        # non-presence presence-window key; '' means the main anchor key signed
        # `batch_signature` directly (legacy fixtures, window_s=0, file-only).
        ("owner_release_batches", "batch_window_cert", "TEXT NOT NULL DEFAULT ''"),
    )

    _WORK_SCOPE_INDEXES = (
        (
            "idx_work_scope_content",
            "work_scope_decisions "
            "(owner_key, creator_generation, body_sha256, envelope_digest, created_at)",
        ),
        (
            "idx_work_scope_model_hold",
            "work_scope_decisions (owner_key, sender_digest, hold_code, eligible, created_at)",
        ),
        (
            "idx_owner_releases_owner_outcome",
            "owner_releases (owner_key, outcome)",
        ),
    )

    @classmethod
    def _ensure_work_scope_tables(cls, conn: sqlite3.Connection) -> None:
        for statement in cls._WORK_SCOPE_DDL:
            conn.execute(statement)
        for table, column, decl in cls._WORK_SCOPE_ADDED:
            present = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            if column not in present:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        for name, target in cls._WORK_SCOPE_INDEXES:
            conn.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {target}")

    def record_work_scope_decision(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        conversation_id: str = "",
        body_sha256: str,
        envelope_digest: str,
        screener_provider: str,
        screener_model: str,
        template_sha256: str,
        prompt_version: str,
        categories: Sequence[str],
        policy_epoch: int,
        sender_digest: str,
        now: float,
        screener_verdict: str = "",
        screener_hop: int = -1,
        screener_preferred: bool = False,
        hold_code: str = "",
        screener_reason: str | None = None,
        sender_kind: str = "",
        trust_tier: str | None = None,
        eligible: bool | None = None,
        ineligible_reason: str | None = None,
        max_model_holds: int | None = None,
        model_hold_window_s: float | None = None,
    ) -> dict[str, Any]:
        """Write the decision row ONCE; a re-drive keeps the first (eligibility is fixed).

        ``sender_kind`` is the envelope's hub-stated class (``human`` | ``agent``);
        anything else is stored NULL. See the ``sender_kind`` column note.

        ``screener_reason`` is the model's private reason, stored capped at
        :data:`SCREENER_REASON_MAX` characters for the owner's audit only (see
        the ``screener_reason`` column note).

        THE SENDER BUDGET COUNTS ONLY ``work_scope_hold`` ROWS (holds triage
        2026-11-18, finding a). Review rows are always written ``eligible = 1``
        and spend no budget, but the count did not filter on the code, so a
        sender's ordinary ``model_hold`` rows used the budget up and the next
        genuine work-scope hold was written ineligible (H12: no buttons). The
        budget bounds probing of the CATEGORY-trusting class only.

        ``hold_code`` defaults to the work-scope class; a review code
        (``hold_release.REVIEW_HOLD_CODES``) is always eligible — see there for
        why it needs neither a preferred screener nor the sender budget.

        Eligibility is computed HERE, in the same write transaction as the
        per-sender budget count, so two passes cannot both spend the last unit.
        """

        from local_operator.team_bridge import hold_release as hr

        key = _owner_key(owner)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_work_scope_tables(conn)
            existing = conn.execute(
                "SELECT * FROM work_scope_decisions WHERE owner_key = ? AND message_id = ?",
                (key, message_id),
            ).fetchone()
            if existing is not None:
                return dict(existing)
            code = hold_code or hr.WORK_SCOPE_HOLD
            if code not in hr.RELEASABLE_HOLD_CODES:
                raise StoreRefused("invalid_decision", "hold code is not releasable")
            norm_sender_kind = sender_kind if sender_kind in ("human", "agent") else None
            reason: str | None = None
            if code in hr.REVIEW_HOLD_CODES:
                # Security S-10 / Review R-3 / Security S-6: enforce the
                # principal-scoped ``model_hold`` click-fatigue budget ATOMICALLY
                # inside this BEGIN IMMEDIATE transaction, counting ONLY
                # ``eligible = 1`` rows for ``(owner_key, sender_digest,
                # sender_kind)`` so concurrent passes cannot race past the cap
                # and human/agent principals sharing an account never starve
                # each other.
                if eligible is False:
                    reason = ineligible_reason or hr.INELIGIBLE_MODEL_HOLD_BUDGET
                elif code == "model_hold" and max_model_holds is not None:
                    window = (
                        hr.MODEL_HOLD_BUDGET_WINDOW_S
                        if model_hold_window_s is None
                        else max(0.0, float(model_hold_window_s))
                    )
                    if norm_sender_kind is None:
                        mh_spent = conn.execute(
                            "SELECT COUNT(*) FROM work_scope_decisions WHERE owner_key = ? "
                            "AND sender_digest = ? AND sender_kind IS NULL "
                            "AND hold_code = 'model_hold' AND eligible = 1 AND created_at > ?",
                            (key, sender_digest, float(now) - window),
                        ).fetchone()[0]
                    else:
                        mh_spent = conn.execute(
                            "SELECT COUNT(*) FROM work_scope_decisions WHERE owner_key = ? "
                            "AND sender_digest = ? AND sender_kind = ? "
                            "AND hold_code = 'model_hold' AND eligible = 1 AND created_at > ?",
                            (key, sender_digest, norm_sender_kind, float(now) - window),
                        ).fetchone()[0]
                    if int(mh_spent) >= max(0, int(max_model_holds)):
                        reason = ineligible_reason or hr.INELIGIBLE_MODEL_HOLD_BUDGET
            elif not screener_preferred:
                # Amendment 2: only trusted PREFERRED-stage provenance is releasable;
                # a later preferred Opus qualifies, an ordinary cascade Opus does not.
                reason = hr.INELIGIBLE_SCREENER
            else:
                spent = conn.execute(
                    "SELECT COUNT(*) FROM work_scope_decisions WHERE owner_key = ? "
                    "AND sender_digest = ? AND hold_code = ? AND eligible = 1 "
                    "AND created_at > ?",
                    (
                        key,
                        sender_digest,
                        hr.WORK_SCOPE_HOLD,
                        float(now) - hr.SENDER_BUDGET_WINDOW_S,
                    ),
                ).fetchone()[0]
                if int(spent) >= hr.SENDER_BUDGET:
                    reason = hr.INELIGIBLE_BUDGET
            conn.execute(
                "INSERT INTO work_scope_decisions (owner_key, message_id, conversation_id, "
                "body_sha256, "
                "envelope_digest, hold_code, screener_provider, screener_model, "
                "template_sha256, prompt_version, categories, policy_epoch, "
                "creator_generation, sender_digest, eligible, ineligible_reason, created_at, "
                "screener_verdict, screener_hop, screener_preferred, screener_reason, "
                "sender_kind, trust_tier) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    message_id,
                    conversation_id,
                    body_sha256,
                    envelope_digest,
                    code,
                    screener_provider,
                    screener_model,
                    template_sha256,
                    prompt_version,
                    json.dumps(sorted(categories)),
                    int(policy_epoch),
                    owner.enrollment_generation,
                    sender_digest,
                    0 if reason else 1,
                    reason,
                    float(now),
                    screener_verdict,
                    int(screener_hop),
                    1 if screener_preferred else 0,
                    capped_screener_reason(screener_reason),
                    norm_sender_kind,
                    (
                        trust_tier
                        if isinstance(trust_tier, str) and trust_tier in _TRUST_TIERS
                        else None
                    ),
                ),
            )
            row = conn.execute(
                "SELECT * FROM work_scope_decisions WHERE owner_key = ? AND message_id = ?",
                (key, message_id),
            ).fetchone()
            return dict(row)

    def _work_scope_rows(
        self, sql: str, params: tuple[Any, ...], *, release_proof: bool = False
    ) -> list[dict[str, Any]]:
        """Read-only over an EXISTING store; an absent table reads empty."""

        with self._connect_readonly() as conn:
            if conn is None:
                return []
            try:
                rows = [dict(row) for row in conn.execute(sql, params).fetchall()]
            except sqlite3.OperationalError:
                return []
            if release_proof:
                for row in rows:
                    self._attach_release_proof(conn, row)
            return rows

    def work_scope_decision(self, owner: OwnerSnapshot, message_id: str) -> dict[str, Any] | None:
        rows = self._work_scope_rows(
            "SELECT * FROM work_scope_decisions WHERE owner_key = ? AND message_id = ? "
            "AND creator_generation = ?",
            (_owner_key(owner), message_id, owner.enrollment_generation),
        )
        return rows[0] if rows else None

    def work_scope_decision_for_content(
        self,
        owner: OwnerSnapshot,
        *,
        body_sha256: str,
        envelope_digest: str,
        hold_code: str | None = None,
        policy_epoch: int | None = None,
        template_sha256: str | None = None,
    ) -> dict[str, Any] | None:
        """The source decision for this exact body + envelope under the live generation.

        Prefers the oldest row matching the current ``(hold_code, policy_epoch,
        template_sha256)`` when supplied (so an epoch-2 answer-cache hit copies
        the epoch-2 decision rather than a stale epoch-1 row, review MAJOR #2),
        falling back to the oldest matching row under the live generation.
        """

        if hold_code is not None and policy_epoch is not None and template_sha256 is not None:
            current = self._work_scope_rows(
                "SELECT * FROM work_scope_decisions WHERE owner_key = ? "
                "AND creator_generation = ? AND body_sha256 = ? AND envelope_digest = ? "
                "AND hold_code = ? AND policy_epoch = ? AND template_sha256 = ? "
                "ORDER BY created_at LIMIT 1",
                (
                    _owner_key(owner),
                    owner.enrollment_generation,
                    body_sha256,
                    envelope_digest,
                    hold_code,
                    int(policy_epoch),
                    template_sha256,
                ),
            )
            if current:
                return current[0]
        rows = self._work_scope_rows(
            "SELECT * FROM work_scope_decisions WHERE owner_key = ? AND creator_generation = ? "
            "AND body_sha256 = ? AND envelope_digest = ? ORDER BY created_at LIMIT 1",
            (_owner_key(owner), owner.enrollment_generation, body_sha256, envelope_digest),
        )
        return rows[0] if rows else None

    def work_scope_decisions(self, owner: OwnerSnapshot) -> list[dict[str, Any]]:
        return self._work_scope_rows(
            "SELECT * FROM work_scope_decisions WHERE owner_key = ? AND creator_generation = ? "
            "ORDER BY created_at",
            (_owner_key(owner), owner.enrollment_generation),
        )

    _UNSET_MODEL_HOLD_KIND: object = object()

    def recent_model_hold_count(
        self,
        owner: OwnerSnapshot,
        *,
        sender_digest: str,
        sender_kind: Any = _UNSET_MODEL_HOLD_KIND,
        window_s: float = 24 * 3600.0,
        now: float | None = None,
    ) -> int:
        """Count recent ``eligible = 1`` ``model_hold`` decisions for one principal.

        Read-only over an existing store; an absent table or store reads ``0``.
        Always filters ``eligible = 1`` so over-budget / unnotified rows never
        consume future budget (Review R-3). When ``sender_kind`` is supplied,
        scopes strictly to ``sender_kind = ?`` for ``human``/``agent`` and
        ``sender_kind IS NULL`` for unknown/integration/unattributed rows so
        principals sharing an ``account_id`` never starve each other (S-6).
        """

        stamp = time.time() if now is None else float(now)
        cutoff = stamp - max(0.0, float(window_s))
        owner_key = _owner_key(owner)
        digest_str = str(sender_digest or "")
        if sender_kind is self._UNSET_MODEL_HOLD_KIND:
            rows = self._work_scope_rows(
                "SELECT COUNT(*) AS n FROM work_scope_decisions "
                "WHERE owner_key = ? AND sender_digest = ? AND hold_code = 'model_hold' "
                "AND eligible = 1 AND created_at > ?",
                (owner_key, digest_str, cutoff),
            )
            return int(rows[0]["n"]) if rows else 0
        norm_kind = sender_kind if sender_kind in ("human", "agent") else None
        with self._connect_readonly() as conn:
            if conn is None:
                return 0
            try:
                cols = {
                    str(r[1])
                    for r in conn.execute("PRAGMA table_info(work_scope_decisions)").fetchall()
                }
                if not cols:
                    return 0
                if "sender_kind" not in cols:
                    row = conn.execute(
                        "SELECT COUNT(*) AS n FROM work_scope_decisions "
                        "WHERE owner_key = ? AND sender_digest = ? AND hold_code = 'model_hold' "
                        "AND eligible = 1 AND created_at > ?",
                        (owner_key, digest_str, cutoff),
                    ).fetchone()
                elif norm_kind is None:
                    row = conn.execute(
                        "SELECT COUNT(*) AS n FROM work_scope_decisions "
                        "WHERE owner_key = ? AND sender_digest = ? AND sender_kind IS NULL "
                        "AND hold_code = 'model_hold' AND eligible = 1 AND created_at > ?",
                        (owner_key, digest_str, cutoff),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT COUNT(*) AS n FROM work_scope_decisions "
                        "WHERE owner_key = ? AND sender_digest = ? AND sender_kind = ? "
                        "AND hold_code = 'model_hold' AND eligible = 1 AND created_at > ?",
                        (owner_key, digest_str, norm_kind, cutoff),
                    ).fetchone()
                return int(row["n"]) if row is not None else 0
            except sqlite3.OperationalError:
                return 0

    def compute_sender_trust_tier(
        self,
        owner: OwnerSnapshot,
        *,
        sender_account_id: str | None,
        prompt_sender_kind: str | None,
        now: float | None = None,
    ) -> str:
        """Compute deterministic principal-scoped trust tier for one sender.

        Keyed strictly on ``(owner_key, sender_account_id, prompt_sender_kind)``:
        ``human`` and ``agent`` principals sharing an ``account_id`` are NEVER
        pooled, and missing ``sender_account_id`` or sender classes outside
        ``{"human", "agent"}`` (integrations, unknown) ALWAYS fail closed to
        ``"untrusted"``.
        """

        if not isinstance(sender_account_id, str) or not sender_account_id.strip():
            return "untrusted"
        if prompt_sender_kind not in ("human", "agent"):
            return "untrusted"
        if not self._path.exists():
            return "new"

        from local_operator.team_bridge.hold_release import (
            sender_digest as _sender_digest,
        )

        stamp = time.time() if now is None else float(now)
        upper_bound = now is not None
        window_floor = stamp - TRUST_WINDOW_S
        hard_reject_floor = stamp - TRUST_CAUTION_HARD_REJECT_WINDOW_S
        discard_24h_floor = stamp - TRUST_CAUTION_DISCARD_24H_S
        discard_7d_floor = stamp - TRUST_CAUTION_DISCARD_7D_S
        key = _owner_key(owner)
        digest = _sender_digest(sender_account_id)

        try:
            with self._connect() as conn:
                self._init(conn)
                self._ensure_trust_ledger_ready(conn)
                receipt_cols = {
                    str(r[1])
                    for r in conn.execute("PRAGMA table_info(screening_receipts)").fetchall()
                }
                if (
                    "sender_account_id" not in receipt_cols
                    or "prompt_sender_kind" not in receipt_cols
                ):
                    return "new"
                addressed_col = (
                    "r.prompt_addressed"
                    if "prompt_addressed" in receipt_cols
                    else "NULL AS prompt_addressed"
                )
                tables = {
                    str(r[0])
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                if "body_reservations" in tables:
                    mention_subquery = (
                        "(SELECT MAX(b.mention) FROM body_reservations b "
                        "WHERE b.owner_key = r.owner_key AND b.message_id = r.message_id) "
                        "AS res_mention"
                    )
                else:
                    mention_subquery = "NULL AS res_mention"

                upper_sql = " AND r.created_at <= ?" if upper_bound else ""
                receipt_params: list[Any] = [
                    key,
                    sender_account_id,
                    prompt_sender_kind,
                    window_floor,
                ]
                if upper_bound:
                    receipt_params.append(stamp)
                rows = conn.execute(
                    f"SELECT r.verdict, r.categories, r.created_at, {addressed_col}, "
                    f"date(r.created_at, 'unixepoch') AS utc_day, {mention_subquery} "
                    "FROM screening_receipts r "
                    "WHERE r.owner_key = ? AND r.sender_account_id = ? "
                    f"AND r.prompt_sender_kind = ? AND r.created_at >= ?{upper_sql}",
                    tuple(receipt_params),
                ).fetchall()

                allows = 0
                allow_days: set[str] = set()
                non_ambient_allows = 0
                hard_sec_rejects = 0
                recent_hard_sec_reject = False

                for row in rows:
                    verdict = row["verdict"]
                    created_at = float(row["created_at"])
                    if verdict == "reject":
                        try:
                            cats = json.loads(row["categories"])
                        except (TypeError, ValueError):
                            cats = []
                        if isinstance(cats, list) and any(
                            isinstance(c, str) and c in HARD_SECURITY_CATEGORIES for c in cats
                        ):
                            hard_sec_rejects += 1
                            if created_at >= hard_reject_floor:
                                recent_hard_sec_reject = True
                    elif verdict == "allow":
                        allows += 1
                        utc_day = row["utc_day"]
                        if isinstance(utc_day, str) and utc_day:
                            allow_days.add(utc_day)
                        addressed = str(row["prompt_addressed"] or "")
                        if addressed in ("direct", "thread"):
                            non_ambient_allows += 1
                        elif addressed in ("ambient", "everyone"):
                            pass
                        else:
                            res_mention = row["res_mention"]
                            if res_mention is None or int(res_mention) == 1:
                                non_ambient_allows += 1

                if recent_hard_sec_reject:
                    return "caution"

                if "owner_releases" in tables and "work_scope_decisions" in tables:
                    ws_cols = {
                        str(r[1])
                        for r in conn.execute("PRAGMA table_info(work_scope_decisions)").fetchall()
                    }
                    attempt_cols = {
                        str(r[1])
                        for r in conn.execute("PRAGMA table_info(screening_attempts)").fetchall()
                    }
                    if "sender_kind" in ws_cols:
                        if "sender_kind" in attempt_cols:
                            kind_expr = (
                                "COALESCE(d.sender_kind, ("
                                "  SELECT a.sender_kind FROM screening_attempts a "
                                "  WHERE a.owner_key = r.owner_key "
                                "    AND a.message_id = r.message_id "
                                "    AND a.sender_kind IS NOT NULL "
                                "  ORDER BY a.at DESC LIMIT 1"
                                "))"
                            )
                        else:
                            kind_expr = "d.sender_kind"
                    elif "sender_kind" in attempt_cols:
                        kind_expr = (
                            "(SELECT a.sender_kind FROM screening_attempts a "
                            "WHERE a.owner_key = r.owner_key "
                            "  AND a.message_id = r.message_id "
                            "  AND a.sender_kind IS NOT NULL "
                            "ORDER BY a.at DESC LIMIT 1)"
                        )
                    else:
                        kind_expr = "NULL"

                    discard_upper_sql = " AND r.decided_at <= ?" if upper_bound else ""
                    discard_params: list[Any] = [
                        key,
                        digest,
                        prompt_sender_kind,
                        discard_7d_floor,
                    ]
                    if upper_bound:
                        discard_params.append(stamp)
                    discard_rows = conn.execute(
                        "SELECT r.decided_at FROM owner_releases r "
                        "JOIN work_scope_decisions d "
                        "  ON d.owner_key = r.owner_key AND d.message_id = r.message_id "
                        "WHERE r.owner_key = ? AND r.word = 'discard' "
                        "  AND COALESCE(r.outcome, '') NOT LIKE 'refused:%' "
                        "  AND d.sender_digest = ? "
                        f"  AND {kind_expr} = ? "
                        f"  AND r.decided_at >= ?{discard_upper_sql}",
                        tuple(discard_params),
                    ).fetchall()
                    discards_7d = len(discard_rows)
                    discards_24h = sum(
                        1 for dr in discard_rows if float(dr["decided_at"]) >= discard_24h_floor
                    )
                    if discards_24h >= 1 or discards_7d >= 2:
                        return "caution"

                reject_rate = hard_sec_rejects / max(1, allows + hard_sec_rejects)
                if (
                    allows >= 20
                    and len(allow_days) >= 7
                    and non_ambient_allows >= 5
                    and reject_rate < 0.05
                ):
                    return "established"
                if allows >= 5 and len(allow_days) >= 2 and reject_rate < 0.05:
                    return "active"
                return "new"
        except (sqlite3.Error, StoreRefused):
            # Fail closed on DB/lock error (Security S-2): never silently admit
            # an unverified sender into ``"new"`` / v10 batching when history
            # (72h hard-security rejects / owner discards) could not be read.
            return (
                "caution"
                if isinstance(sender_account_id, str)
                and sender_account_id.strip()
                and prompt_sender_kind in ("human", "agent")
                else "untrusted"
            )

    def _mark_work_scope(
        self, owner: OwnerSnapshot, message_id: str, assignments: str, stamps: tuple[float, ...]
    ) -> None:
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_work_scope_tables(conn)
            conn.execute(
                f"UPDATE work_scope_decisions SET {assignments} WHERE owner_key = ? "
                "AND message_id = ?",
                (*stamps, _owner_key(owner), message_id),
            )

    def mark_work_scope_notified(
        self, owner: OwnerSnapshot, message_id: str, *, now: float, standing: bool = True
    ) -> None:
        # A past notice suppresses the long-hold alert, but if it is gone or
        # dismissed it cannot use a standing slot. Commit both stamps together
        # without changing the hold or reopening an already cleared notice.
        stamp = float(now)
        assignments = "notified_at = COALESCE(notified_at, ?)"
        stamps = (stamp,)
        if not standing:
            assignments += ", cleared_at = COALESCE(cleared_at, ?)"
            stamps = (stamp, stamp)
        self._mark_work_scope(owner, message_id, assignments, stamps)

    def mark_work_scope_cleared(self, owner: OwnerSnapshot, message_id: str, *, now: float) -> None:
        self._mark_work_scope(owner, message_id, "cleared_at = ?", (float(now),))

    def standing_work_scope_notices(self, owner: OwnerSnapshot) -> int:
        rows = self._work_scope_rows(
            "SELECT COUNT(*) AS n FROM work_scope_decisions WHERE owner_key = ? "
            "AND notified_at IS NOT NULL AND cleared_at IS NULL",
            (_owner_key(owner),),
        )
        return int(rows[0]["n"]) if rows else 0

    def unnotified_work_scope_holds(self, owner: OwnerSnapshot) -> int:
        from local_operator.team_bridge.hold_release import (
            PERSON_NOTICE_HOLD_CODES,
            WORK_SCOPE_HOLD,
        )

        # Only a work-scope hold or a PERSON-CLASS review hold can be waiting for
        # a per-message notice. Any other review hold is badge-only and never
        # notified (operator report 2026-11-10), so counting it would inflate
        # the overflow's "N more" forever.
        person_codes = sorted(PERSON_NOTICE_HOLD_CODES)
        rows = self._work_scope_rows(
            "SELECT COUNT(*) AS n FROM work_scope_decisions WHERE owner_key = ? "
            "AND eligible = 1 AND notified_at IS NULL AND cleared_at IS NULL "
            "AND (hold_code = ? OR (sender_kind = 'human' AND hold_code IN ({})))".format(
                ",".join("?" * len(person_codes))
            ),
            (_owner_key(owner), WORK_SCOPE_HOLD, *person_codes),
        )
        if not rows:
            # No ``sender_kind`` column yet (a store that has not written since
            # the upgrade): the work-scope count alone, as before.
            rows = self._work_scope_rows(
                "SELECT COUNT(*) AS n FROM work_scope_decisions WHERE owner_key = ? "
                "AND eligible = 1 AND notified_at IS NULL AND cleared_at IS NULL "
                "AND hold_code = ?",
                (_owner_key(owner), WORK_SCOPE_HOLD),
            )
        return int(rows[0]["n"]) if rows else 0

    def backfill_review_sender_kind(self, owner: OwnerSnapshot) -> int:
        """Stamp ``sender_kind = 'human'`` on pre-upgrade review decisions with evidence.

        A review decision written before the column existed reads NULL, so the
        owner notice and the 60-minute alert would treat a person's existing
        hold as an unknown sender for ever. The only persisted copy of the class
        is the budget ledger's ``screening_attempts.sender_kind``, written when
        the message was screened. For each never-notified, uncleared, NULL-kind
        person-class candidate the NEWEST attempt row for its (bare) message id
        decides: ``human`` stamps it, anything else (or no row) leaves NULL.

        It touches ONLY ``notified_at IS NULL`` rows, which is what keeps
        ``hold_release.retire_review_notices``' invariant true (a review row with
        a recorded notice and ``human`` is always a new-class notice). The
        backfill itself raises no per-message notice: backfilling notices for
        old holds would recreate the 2026-11-10 burst, so these holds enter the
        keyed 60-minute alert. A later retry/re-screen pass may still raise one
        for a stamped hold, under the shared ``STANDING_NOTICE_CAP``. Best effort
        and idempotent; returns the rows stamped.
        """

        from local_operator.team_bridge.hold_release import PERSON_NOTICE_HOLD_CODES

        candidates = [
            str(row["message_id"])
            for row in self.work_scope_decisions(owner)
            if row["hold_code"] in PERSON_NOTICE_HOLD_CODES
            and not row.get("sender_kind")
            and row.get("notified_at") is None
            and row.get("cleared_at") is None
        ]
        if not candidates:
            return 0
        human: list[str] = []
        with self._connect_readonly() as conn:
            if conn is None:
                return 0
            try:
                for message_id in candidates:
                    newest = conn.execute(
                        "SELECT sender_kind FROM screening_attempts WHERE owner_key = ? "
                        "AND message_id = ? ORDER BY at DESC LIMIT 1",
                        (_owner_key(owner), message_id),
                    ).fetchone()
                    if newest is not None and newest["sender_kind"] == "human":
                        human.append(message_id)
            except sqlite3.OperationalError:
                return 0  # an attempts ledger without the column: no evidence
        if not human:
            return 0
        stamped = 0
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_work_scope_tables(conn)
            for message_id in human:
                stamped += conn.execute(
                    "UPDATE work_scope_decisions SET sender_kind = 'human' "
                    "WHERE owner_key = ? AND message_id = ? AND creator_generation = ? "
                    "AND sender_kind IS NULL AND notified_at IS NULL AND cleared_at IS NULL",
                    (_owner_key(owner), message_id, owner.enrollment_generation),
                ).rowcount
        return stamped

    def screening_hold_rows(self, owner: OwnerSnapshot) -> list[dict[str, Any]]:
        """Every hold row for the LIVE owner, read-only (the B4b holds list).

        Metadata only — stored key, code, creation time. An absent store or a
        fenced owner reads empty, and nothing is created.
        """

        with self._connect_readonly() as conn:
            if conn is None:
                return []
            if self._live_generation(conn, owner) != owner.enrollment_generation:
                return []
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT message_id, hold_code, created_at FROM screening_holds "
                    "WHERE owner_key = ?",
                    (_owner_key(owner),),
                ).fetchall()
            ]

    @staticmethod
    def _read_release_batch(
        conn: sqlite3.Connection, key: str, generation: int, batch_id: str
    ) -> dict[str, Any] | None:
        try:
            proof = conn.execute(
                "SELECT batch_manifest, batch_signature, batch_window_cert "
                "FROM owner_release_batches "
                "WHERE owner_key = ? AND creator_generation = ? AND batch_id = ?",
                (key, generation, batch_id),
            ).fetchone()
        except sqlite3.OperationalError:
            try:
                # A read-only connection against a store not yet migrated by a
                # writer still reads main-key proofs via the column default.
                proof = conn.execute(
                    "SELECT batch_manifest, batch_signature FROM owner_release_batches "
                    "WHERE owner_key = ? AND creator_generation = ? AND batch_id = ?",
                    (key, generation, batch_id),
                ).fetchone()
            except sqlite3.OperationalError:
                return None  # older stores have no table; marked rows still fail verification
            if proof is None:
                return None
            row = dict(proof)
            row["batch_window_cert"] = ""
            return row
        return dict(proof) if proof is not None else None

    def has_owner_release_batch(self, owner: OwnerSnapshot, batch_id: str) -> bool:
        """Whether an exact batch proof row is stored for this live generation."""

        with self._connect_readonly() as conn:
            return (
                conn is not None
                and self._read_release_batch(
                    conn, _owner_key(owner), owner.enrollment_generation, batch_id
                )
                is not None
            )

    @classmethod
    def _attach_release_proof(cls, conn: sqlite3.Connection, row: dict[str, Any]) -> None:
        from local_operator.team_bridge import hold_release as hr

        if hr.is_batch_release(row):
            row.update(
                cls._read_release_batch(
                    conn,
                    row["owner_key"],
                    row["creator_generation"],
                    row["signature"][len(hr.BATCH_REF_PREFIX) :],
                )
                or {}
            )

    def _release_counts_as_settled(
        self, conn: sqlite3.Connection, row: dict[str, Any], generation: int
    ) -> bool:
        from local_operator.team_bridge import hold_release as hr

        if not hr.is_batch_release(row):
            return True  # preserve v1 projection; batch claims must prove exact membership
        self._attach_release_proof(conn, row)
        return row["creator_generation"] == generation and hr.verify_row(
            row, hr.anchor_spki(self.config_dir)[0]
        )

    def _verified_release(
        self, conn: sqlite3.Connection, key: str, message_id: str
    ) -> dict[str, Any] | None:
        """The release row with ``verified`` computed NOW against the anchor (S-8)."""

        from local_operator.team_bridge import hold_release as hr

        try:
            row = conn.execute(
                "SELECT * FROM owner_releases WHERE owner_key = ? AND message_id = ?",
                (key, message_id),
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        if row is None:
            return None
        release = dict(row)
        self._attach_release_proof(conn, release)
        spki, _key_id = hr.anchor_spki(self.config_dir)
        release["verified"] = hr.verify_row(release, spki)
        return release

    def owner_release(self, owner: OwnerSnapshot, message_id: str) -> dict[str, Any] | None:
        """The release row for this message under the LIVE generation, or ``None``."""

        rows = self._work_scope_rows(
            "SELECT * FROM owner_releases WHERE owner_key = ? AND message_id = ? "
            "AND creator_generation = ?",
            (_owner_key(owner), message_id, owner.enrollment_generation),
            release_proof=True,
        )
        if not rows:
            return None
        row = rows[0]
        row["owner_key"] = _owner_key(owner)
        return row

    # -- human message edit (client design §5.2; tables in ``_WORK_SCOPE_DDL``) --

    def supersede_for_edit(
        self,
        owner: OwnerSnapshot,
        original_id: str,
        revision_id: str,
        revision: int,
        *,
        conversation_id: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Bind revision ``revision_id`` to ``original_id`` and supersede pending reviews.

        ONE write transaction. Starting from the original and every EARLIER
        revision this owner knows, a subject that sits in a review-class hold
        (``work_scope_hold`` or ``hold_release.REVIEW_HOLD_CODES``) or carries a
        local ``reject`` receipt gets a write-once ``edit_supersessions`` row; its
        hold rows (bare and composite) go, and any signed release still unconsumed
        for it reads ``refused:hold_superseded``. Its receipt, decision and
        release rows are never modified. A transient hold (screening could not
        run, delivery pending) is left alone: no person was deciding (the
        connector retires that original unscreened once this binding exists). A
        review the person already settled (a terminal ``owner_releases``
        outcome, e.g. a parked local Discard) keeps its rows and outcome and
        writes no supersession, but still forces the revision's review.

        Returns ``{"stale", "force_review", "superseded"}``. ``force_review`` is
        True when any subject in the chain is (or already was) superseded, so a
        re-drive of the revision keeps its forced review. ``stale`` is True for a
        revision a NEWER revision (or a supersession) already replaced: it must
        never be screened or delivered. The caller clears each superseded
        subject's owner notice after this commits (a different store).
        """

        from local_operator.team_bridge import hold_release as hr

        stamp = time.time() if now is None else float(now)
        key = _owner_key(owner)
        generation = int(owner.enrollment_generation)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_work_scope_tables(conn)
            bound = conn.execute(
                "SELECT edit_of, revision FROM edit_revisions WHERE owner_key = ? "
                "AND message_id = ?",
                (key, revision_id),
            ).fetchone()
            if bound is None:
                conn.execute(
                    "INSERT INTO edit_revisions (owner_key, message_id, edit_of, revision, "
                    "conversation_id, creator_generation, at) VALUES (?,?,?,?,?,?,?)",
                    (
                        key,
                        revision_id,
                        original_id,
                        int(revision),
                        conversation_id,
                        generation,
                        stamp,
                    ),
                )
            elif str(bound["edit_of"]) != original_id or int(bound["revision"]) != int(revision):
                # A revision id is never reused (hub §5): one naming another
                # original or number is damage, never a rebinding.
                raise StoreRefused("edit_binding_mismatch", "revision bound to another original")
            replaced = (
                conn.execute(
                    "SELECT 1 FROM edit_revisions WHERE owner_key = ? AND edit_of = ? "
                    "AND revision > ? AND creator_generation = ? LIMIT 1",
                    (key, original_id, int(revision), generation),
                ).fetchone()
                or conn.execute(
                    "SELECT 1 FROM edit_supersessions WHERE owner_key = ? AND message_id = ? "
                    "AND creator_generation = ?",
                    (key, revision_id, generation),
                ).fetchone()
            )
            if replaced is not None:
                return {
                    "stale": True,
                    "force_review": False,
                    "superseded": (),
                    "prior_subjects": (),
                }
            subjects = [original_id] + [
                str(row["message_id"])
                for row in conn.execute(
                    "SELECT message_id FROM edit_revisions WHERE owner_key = ? AND edit_of = ? "
                    "AND revision < ? AND creator_generation = ? ORDER BY revision",
                    (key, original_id, int(revision), generation),
                ).fetchall()
            ]
            force_review = False
            superseded: list[str] = []
            for subject in subjects:
                if conn.execute(
                    "SELECT 1 FROM edit_supersessions WHERE owner_key = ? AND message_id = ? "
                    "AND creator_generation = ?",
                    (key, subject, generation),
                ).fetchone():
                    force_review = True
                    continue
                hold_keys = self._matching_hold_keys(conn, key, subject)
                prior_code: str | None = None
                for stored in hold_keys:
                    held = conn.execute(
                        "SELECT hold_code FROM screening_holds WHERE owner_key = ? "
                        "AND message_id = ?",
                        (key, stored),
                    ).fetchone()
                    code = str(held["hold_code"]) if held is not None else ""
                    if code == hr.WORK_SCOPE_HOLD or code in hr.REVIEW_HOLD_CODES:
                        prior_code = code
                        break
                if prior_code is not None:
                    decided = conn.execute(
                        "SELECT 1 FROM owner_releases WHERE owner_key = ? AND message_id = ? "
                        "AND creator_generation = ? AND outcome != 'pending' "
                        "AND outcome NOT LIKE 'refused:%' LIMIT 1",
                        (key, subject, generation),
                    ).fetchone()
                    if decided is not None:
                        # The person already settled this review (a local Discard
                        # parks its hold rows and keeps them for the list and
                        # history views). Nothing is pending to supersede, so its
                        # rows and outcome stand; the edit still follows a message
                        # a person reviewed, so it keeps its forced review.
                        force_review = True
                        continue
                if prior_code is None:
                    receipt = conn.execute(
                        "SELECT verdict FROM screening_receipts WHERE owner_key = ? "
                        "AND message_id = ? AND creator_generation = ?",
                        (key, subject, generation),
                    ).fetchone()
                    if receipt is not None and receipt["verdict"] == "reject":
                        prior_code = "rejected"
                if prior_code is None:
                    continue
                conn.execute(
                    "INSERT INTO edit_supersessions (owner_key, message_id, superseded_by, "
                    "revision, prior_hold_code, creator_generation, at) VALUES (?,?,?,?,?,?,?)",
                    (key, subject, revision_id, int(revision), prior_code, generation, stamp),
                )
                for stored in hold_keys:
                    conn.execute(
                        "DELETE FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                        (key, stored),
                    )
                for counted in {subject, *hold_keys}:
                    self._clear_unusable_passes(conn, key, counted)
                # The same "unconsumed" rule as ``set_owner_release_outcome``: a
                # terminal outcome (and the local terminal Discard) stands.
                conn.execute(
                    "UPDATE owner_releases SET outcome = ?, outcome_at = ? WHERE owner_key = ? "
                    "AND message_id = ? AND (outcome = 'pending' OR outcome LIKE 'refused:%')",
                    (f"refused:{hr.HOLD_SUPERSEDED}", stamp, key, subject),
                )
                superseded.append(subject)
                force_review = True
            return {
                "stale": False,
                "force_review": force_review,
                "superseded": tuple(superseded),
                "prior_subjects": tuple(subjects),
            }

    def edit_supersession(self, owner: OwnerSnapshot, message_id: str) -> dict[str, Any] | None:
        """The write-once supersession of ``message_id`` under the live generation."""

        rows = self._work_scope_rows(
            "SELECT * FROM edit_supersessions WHERE owner_key = ? AND message_id = ? "
            "AND creator_generation = ?",
            (_owner_key(owner), message_id, owner.enrollment_generation),
        )
        return rows[0] if rows else None

    def edit_supersessions(self, owner: OwnerSnapshot) -> dict[str, dict[str, Any]]:
        """Every superseded subject under the live generation, by message id."""

        return {
            str(row["message_id"]): row
            for row in self._work_scope_rows(
                "SELECT * FROM edit_supersessions WHERE owner_key = ? AND creator_generation = ?",
                (_owner_key(owner), owner.enrollment_generation),
            )
        }

    def has_edit_revision_of(self, owner: OwnerSnapshot, original_id: str) -> bool:
        """True when any revision of ``original_id`` is on record under the live generation."""

        return bool(
            self._work_scope_rows(
                "SELECT 1 FROM edit_revisions WHERE owner_key = ? AND edit_of = ? "
                "AND creator_generation = ? LIMIT 1",
                (_owner_key(owner), original_id, owner.enrollment_generation),
            )
        )

    def edit_revision(self, owner: OwnerSnapshot, message_id: str) -> dict[str, Any] | None:
        """``{edit_of, revision, …}`` when ``message_id`` is a known revision subject."""

        rows = self._work_scope_rows(
            "SELECT * FROM edit_revisions WHERE owner_key = ? AND message_id = ? "
            "AND creator_generation = ?",
            (_owner_key(owner), message_id, owner.enrollment_generation),
        )
        return rows[0] if rows else None

    def owner_release_history(
        self, owner: OwnerSnapshot, *, limit: int, live_decision_ids: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        """Recent clicks for this exact live owner, even when the hold disappears.

        Connector settlement (including refusal) or a retry can retire the
        conversation-shaped hold without erasing the signed click. Skip pending
        clicks already presented by live items before LIMIT, so they neither
        duplicate those items nor crowd out history. Keep the enrollment fence
        inside the query so stale owner snapshots cannot read prior generations.
        """

        return self._work_scope_rows(
            "SELECT r.* FROM owner_releases r WHERE r.owner_key = ? "
            "AND r.creator_generation = ? AND (r.outcome IN ('admitted', 'rejected', ?) "
            "OR r.outcome GLOB 'refused:?*' OR (r.outcome = 'pending' "
            "AND r.message_id NOT IN (SELECT value FROM json_each(?)))) "
            "AND EXISTS (SELECT 1 FROM enrollments e WHERE e.owner_key = r.owner_key "
            "AND e.credential_id = ? AND e.tenant_id = ? AND e.endpoint_id = ? "
            "AND e.enrollment_generation = r.creator_generation AND e.state = 'committed') "
            "ORDER BY r.decided_at DESC, r.message_id LIMIT ?",
            (
                _owner_key(owner),
                owner.enrollment_generation,
                OWNER_RELEASE_LOCAL_TERMINAL,
                json.dumps(live_decision_ids),
                owner.credential_id,
                owner.tenant_id,
                owner.endpoint_id,
                limit,
            ),
            release_proof=True,
        )

    def record_owner_release(self, owner: OwnerSnapshot, row: Mapping[str, Any]) -> dict[str, Any]:
        """WRITE-ONCE per (owner, message). Same word again → the existing row;
        the other word → ``already_decided``. The caller verified the signature."""

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_work_scope_tables(conn)
            existing = self._existing_owner_release(conn, owner, row)
            if row.get("word") == "deliver":
                self._rearm_write_once_conflict(conn, _owner_key(owner), str(row["message_id"]))
            if existing is not None:
                return existing
            self._require_release_matches_decision(conn, owner, row)
            return self._insert_owner_release(conn, owner, row, outcome="pending", outcome_at=None)

    def record_owner_release_batch(
        self,
        owner: OwnerSnapshot,
        *,
        batch_id: str,
        manifest: str,
        signature: str,
        batch_window_cert: str,
        selected: Sequence[tuple[dict[str, Any], dict[str, Any], str, float, str | None]],
        policy_epoch: int,
    ) -> list[dict[str, Any]]:
        """Atomically seal ONE batch proof, every member release, and local audits.

        ``selected`` entries are ``(row, snapshot, stored_key, held_at, local_reason)``
        where ``row`` carries the signed ``decided_at``, ``key_id`` and the
        ``batch-v1:<batch_id>`` marker in ``signature``, and ``snapshot`` is the
        pre-sign ``work_scope_decisions`` dict. Every fence (live owner,
        screening epoch, exact decision snapshot, live hold row, review head,
        enabled settings, Deliver deadline, local audit uniqueness, and a full
        cryptographic ``hr.verify_row`` of the proof) is re-checked under ONE
        ``BEGIN IMMEDIATE`` write lock before anything is inserted. Any
        ``StoreRefused`` or SQLite error rolls back the ENTIRE transaction —
        zero partial batches, zero proofs without members. No signer, hub, or
        process probe runs inside this lock.

        Returns the committed ``owner_releases`` rows in ascending ``message_id``
        order. Exact committed retry is handled by the service BEFORE signing;
        any overlap reaching this fresh-commit writer is ``already_decided``.
        """

        from local_operator.team_bridge import hold_release as hr

        ordered = sorted(selected, key=lambda item: str(item[0]["message_id"]))
        try:
            entries = json.loads(manifest)
        except (ValueError, TypeError):
            raise StoreRefused("state_unavailable", "malformed batch manifest") from None
        if not isinstance(entries, list) or len(entries) != len(ordered) or not ordered:
            raise StoreRefused("state_unavailable", "batch manifest does not match member count")
        bindings: dict[str, str] = {}
        for entry in entries:
            if (
                not isinstance(entry, list)
                or len(entry) != 6
                or not isinstance(entry[0], str)
                or entry[0] in bindings
                or not isinstance(entry[2], str)
                or entry[2] not in ("body_sha256", "hold_receipt")
            ):
                raise StoreRefused("state_unavailable", "malformed batch manifest entry")
            bindings[entry[0]] = entry[2]
        if set(bindings) != {str(item[0]["message_id"]) for item in ordered}:
            raise StoreRefused("state_unavailable", "batch rows differ from signed selection")
        if not isinstance(batch_window_cert, str):
            raise StoreRefused("state_unavailable", "malformed batch window delegation")
        marker = hr.BATCH_REF_PREFIX + batch_id
        spki, _key_id = hr.anchor_spki(self.config_dir)
        if spki is None:
            raise StoreRefused("state_unavailable", "no operator anchor for batch release")
        key = _owner_key(owner)

        try:
            with self._connect() as conn:
                self._init(conn)
                self._begin_write(conn)
                self._require_live(conn, owner)
                self._ensure_work_scope_tables(conn)
                if (
                    self._read_release_batch(conn, key, owner.enrollment_generation, batch_id)
                    is not None
                ):
                    raise StoreRefused("already_decided", "the exact batch was already committed")
                policy = conn.execute(
                    "SELECT epoch FROM screening_policy WHERE owner_key = ?", (key,)
                ).fetchone()
                if policy is not None and int(policy["epoch"]) != int(policy_epoch):
                    raise StoreRefused("snapshot_stale", "screening policy changed while signing")
                now = time.time()
                for row, snapshot, stored_key, held_at, local_reason in ordered:
                    if row.get("signature") != marker or not isinstance(row.get("key_id"), str):
                        raise StoreRefused("state_unavailable", "member release lacks batch marker")
                    if self._existing_owner_release(conn, owner, row) is not None:
                        raise StoreRefused(
                            "already_decided", "the batch overlaps a committed release"
                        )
                    current = conn.execute(
                        "SELECT * FROM work_scope_decisions WHERE owner_key = ? AND message_id = ? "
                        "AND creator_generation = ?",
                        (key, row["message_id"], owner.enrollment_generation),
                    ).fetchone()
                    if current is None or dict(current) != snapshot:
                        raise StoreRefused(
                            "snapshot_stale", "a selected decision changed while signing"
                        )
                    if (
                        conn.execute(
                            "SELECT 1 FROM edit_supersessions WHERE owner_key = ? "
                            "AND message_id = ?",
                            (key, row["message_id"]),
                        ).fetchone()
                        is not None
                    ):
                        raise StoreRefused(
                            "hold_superseded", "a selected hold was superseded by an edit"
                        )
                    hold = _screening_hold_row(conn, key, stored_key, str(row["message_id"]))
                    if (
                        hold is None
                        or hold["hold_code"] != row["hold_code"]
                        or float(hold["created_at"]) != held_at
                    ):
                        raise StoreRefused(
                            "snapshot_stale", "a selected hold changed while signing"
                        )
                    proof_row = {
                        **row,
                        "batch_manifest": manifest,
                        "batch_signature": signature,
                        "batch_window_cert": batch_window_cert,
                    }
                    if not hr.release_matches_decision(proof_row, snapshot):
                        raise StoreRefused("snapshot_stale", "a selected release left its decision")
                    if not hr.enabled_for(self.config_dir, str(row["hold_code"])):
                        raise StoreRefused("hold_release_off", "a selected hold class was disabled")
                    deliver_until = float(snapshot["created_at"]) + hr.DELIVER_WINDOW_S
                    if row["word"] == "deliver":
                        if now > deliver_until:
                            raise StoreRefused(
                                "deliver_expired", "a selected hold expired while signing"
                            )
                        if hr.deliver_refused(snapshot):
                            raise StoreRefused(
                                "hold_not_releasable", "deliver refused for decision"
                            )
                    if (
                        bindings[str(row["message_id"])] == "hold_receipt"
                        and now > deliver_until
                        and not local_reason
                    ):
                        raise StoreRefused(
                            "snapshot_stale", "a selected receipt expired while signing"
                        )
                    if str(row["hold_code"]) == hr.WRITE_ONCE_CONFLICT_HOLD:
                        committed = conn.execute(
                            "SELECT * FROM screening_receipts WHERE owner_key = ? "
                            "AND message_id = ?",
                            (key, row["message_id"]),
                        ).fetchone()
                        if committed is None or not self._owner_deliver_could_supersede(
                            conn, owner, key, committed, body_sha256=str(row["body_sha256"])
                        ):
                            raise StoreRefused(
                                "snapshot_stale", "the review head changed while signing"
                            )
                    if (
                        local_reason
                        and conn.execute(
                            "SELECT 1 FROM owner_release_local_terminals "
                            "WHERE owner_key = ? AND message_id = ?",
                            (key, row["message_id"]),
                        ).fetchone()
                        is not None
                    ):
                        raise StoreRefused(
                            "state_unavailable", "local terminal audit already exists"
                        )
                    if not hr.verify_row(proof_row, spki):
                        raise StoreRefused("state_unavailable", "batch signature did not verify")

                conn.execute(
                    "INSERT INTO owner_release_batches (owner_key, creator_generation, batch_id, "
                    "batch_manifest, batch_signature, batch_window_cert) VALUES (?,?,?,?,?,?)",
                    (
                        key,
                        owner.enrollment_generation,
                        batch_id,
                        manifest,
                        signature,
                        batch_window_cert,
                    ),
                )
                self._ensure_hold_parked_column(conn)
                written: list[dict[str, Any]] = []
                for row, snapshot, _stored_key, _held_at, local_reason in ordered:
                    outcome = OWNER_RELEASE_LOCAL_TERMINAL if local_reason else "pending"
                    written.append(
                        self._insert_owner_release(
                            conn,
                            owner,
                            row,
                            outcome=outcome,
                            outcome_at=float(row["decided_at"]) if local_reason else None,
                        )
                    )
                    if local_reason is not None:
                        self._insert_local_terminal_audit(
                            conn,
                            owner,
                            row,
                            outcome=outcome,
                            reason=local_reason,
                            deliver_until=float(snapshot["created_at"]) + hr.DELIVER_WINDOW_S,
                            now=float(row["decided_at"]),
                        )
                        self._park_holds_for_message_in_tx(conn, key, str(row["message_id"]))
                    else:
                        if row["word"] == "deliver":
                            self._rearm_write_once_conflict(conn, key, str(row["message_id"]))
                        # Publish the receipt and its targeted wake together. A separate
                        # transaction per member both stalls the response and races a
                        # connector that has already consumed and re-parked the hold.
                        self._make_message_hold_due_in_tx(
                            conn, key, str(row["message_id"]), str(row["conversation_id"]), now
                        )
                return written
        except sqlite3.Error as error:
            # The `with self._connect()` block has already rolled back the whole
            # transaction on this exception; surface a typed store refusal for
            # ANY sqlite failure (IntegrityError, OperationalError/IOERR, etc.),
            # never a raw 500 after partial-looking writes. `StoreRefused` is a
            # RuntimeError, not sqlite3.Error, so domain refusals pass through.
            raise StoreRefused("state_unavailable", "batch write database error") from error

    @staticmethod
    def _require_release_matches_decision(
        conn: sqlite3.Connection, owner: OwnerSnapshot, row: Mapping[str, Any]
    ) -> None:
        """Refuse ``snapshot_stale`` unless the CURRENT decision row is the one signed.

        WHY (#4570 security S-1, the reverse race). The desktop route reads the
        decision row and signs over it OUTSIDE any transaction, and signing can
        prompt the operator for seconds. A connector re-drive can replace that
        row meanwhile (narrow an allow conflict to a Discard-only bounce, or
        swap a conflict for a ``model_hold``). Writing the release anyway told
        the owner "Discarded" for a row that no longer existed; the next pass
        refused the mismatched release and screened on, and a current allow
        delivered. Re-reading under this write lock makes sign-then-write a
        check-and-write: the route answers 409 ``snapshot_stale``, the renderer
        re-reads, and nothing false is reported. The match is the connector's
        own consume-time test (``hold_release.release_matches_decision``), so
        the two can never disagree about what "the same decision" means.
        """

        from local_operator.team_bridge import hold_release as hr

        decision = conn.execute(
            "SELECT * FROM work_scope_decisions WHERE owner_key = ? AND message_id = ? "
            "AND creator_generation = ?",
            (_owner_key(owner), row["message_id"], owner.enrollment_generation),
        ).fetchone()
        if decision is None or not hr.release_matches_decision(row, dict(decision)):
            raise StoreRefused("snapshot_stale", "the decision changed since it was signed")

    @staticmethod
    def _rearm_write_once_conflict(conn: sqlite3.Connection, key: str, message_id: str) -> None:
        """Make this message's ``write_once_conflict`` hold due NOW after an owner Deliver.

        WHY (PR #4517 review n2, write-once fix PR-2). That code is re-driven a
        fixed day out, and the connector's ``_hold_due`` deliberately ignores
        any caller ``retry_at`` for it (a restart must not pull the day back to
        a minute). An owner Deliver is exactly the event that can now commit
        (:meth:`_owner_deliver_supersedes`), so the person should not wait up
        to 24 h to see it go out. The re-arm writes the ROW's ``retry_at``,
        which is what ``due_screening_holds`` reads — not ``_hold_due``'s
        input — so that rule stays intact: if the commit still conflicts the
        re-hold is scheduled a day out again. Only this code is touched, and
        both spellings of the hold key (bare id and composite feed ref).
        """

        Store._ensure_hold_parked_column(conn)
        rows = conn.execute(
            "SELECT message_id FROM screening_holds WHERE owner_key = ? AND hold_code = ?",
            (key, "write_once_conflict"),
        ).fetchall()
        now = time.time()
        for held in rows:
            stored = str(held["message_id"])
            try:
                bare = screening_hold_message_id(stored)
            except Exception:  # noqa: BLE001 — a malformed key matches its raw spelling only
                bare = stored
            if message_id in (stored, bare):
                conn.execute(
                    "UPDATE screening_holds SET retry_at = ?, parked = 0 WHERE owner_key = ? "
                    "AND message_id = ? AND hold_code = ?",
                    (now, key, stored, "write_once_conflict"),
                )

    def record_owner_release_local_terminal(
        self,
        owner: OwnerSnapshot,
        row: Mapping[str, Any],
        *,
        outcome: str,
        reason: str,
        deliver_until: float,
        now: float,
    ) -> dict[str, Any]:
        """Write a signed Discard ALREADY SETTLED locally, plus its audit row, atomically.

        WHY (follow-on to PR #4358). A Discard the person signs with a hold
        receipt instead of a body hash (no body was presented, so no hub
        confirmation was obtained — the server does not verify why), past its
        Deliver window, is consumed by
        the connector only when the hub serves the envelope again; a message
        the hub no longer serves therefore sat ``pending`` forever. This
        records the person's decision as the terminal ``outcome`` (a LOCAL
        word — ``discarded_local_unconfirmed``) in the same transaction as the
        ``owner_release_local_terminals`` audit row, so there is never a
        settled row without its receipt or the reverse. Nothing here talks to
        the hub, delivers, or notifies a sender, and the outcome says only
        what THIS machine did.

        Write-once like :meth:`record_owner_release`: the same word again
        returns the existing row unchanged, the other word is
        ``already_decided``. The caller verified eligibility and signed.
        """

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_work_scope_tables(conn)
            existing = self._existing_owner_release(conn, owner, row)
            if existing is not None:
                return existing
            written = self._insert_owner_release(
                conn, owner, row, outcome=outcome, outcome_at=float(now)
            )
            # #4371 security review S-2: ``drop_review_decision`` deletes the
            # ``owner_releases`` row but never its audit row (audit rows are
            # never deleted), so a second local terminal for the same message
            # would collide on this table's primary key. That must be a typed
            # refusal the route maps to 409, never a raw IntegrityError (a 500).
            # Raising inside ``with conn`` rolls back the release row above
            # too, so a settled row never exists without its own receipt.
            try:
                self._insert_local_terminal_audit(
                    conn,
                    owner,
                    row,
                    outcome=outcome,
                    reason=reason,
                    deliver_until=deliver_until,
                    now=now,
                )
            except sqlite3.IntegrityError as error:
                raise StoreRefused(
                    "state_unavailable", "local terminal audit row already recorded"
                ) from error
            # #4570 security S-1: checked last so a duplicate audit row keeps
            # its own typed refusal; raising here still rolls back both rows.
            self._require_release_matches_decision(conn, owner, row)
            # Park matching bare & composite hold rows atomically so the
            # connector stops re-driving a locally terminal discard while
            # keeping the hold & release rows intact for list/history views.
            self._park_holds_for_message_in_tx(conn, _owner_key(owner), str(row["message_id"]))
            return written

    def _insert_local_terminal_audit(
        self,
        conn: sqlite3.Connection,
        owner: OwnerSnapshot,
        row: Mapping[str, Any],
        *,
        outcome: str,
        reason: str,
        deliver_until: float,
        now: float,
    ) -> None:
        conn.execute(
            "INSERT INTO owner_release_local_terminals (owner_key, message_id, "
            "conversation_id, creator_generation, outcome, reason, key_id, account_id, "
            "decided_at, deliver_until, at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                _owner_key(owner),
                row["message_id"],
                row["conversation_id"],
                owner.enrollment_generation,
                outcome[:64],
                reason[:64],
                row["key_id"],
                row["account_id"],
                float(row["decided_at"]),
                float(deliver_until),
                float(now),
            ),
        )

    def owner_release_local_terminal(
        self, owner: OwnerSnapshot, message_id: str
    ) -> dict[str, Any] | None:
        """The local-terminal audit row for this message, or ``None``."""

        rows = self._work_scope_rows(
            "SELECT * FROM owner_release_local_terminals WHERE owner_key = ? " "AND message_id = ?",
            (_owner_key(owner), message_id),
        )
        return rows[0] if rows else None

    def _existing_owner_release(
        self, conn: sqlite3.Connection, owner: OwnerSnapshot, row: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        existing = conn.execute(
            "SELECT * FROM owner_releases WHERE owner_key = ? AND message_id = ?",
            (_owner_key(owner), row["message_id"]),
        ).fetchone()
        if existing is None:
            return None
        if existing["word"] != row["word"]:
            raise StoreRefused("already_decided", "this hold was already decided")
        return dict(existing)

    def _insert_owner_release(
        self,
        conn: sqlite3.Connection,
        owner: OwnerSnapshot,
        row: Mapping[str, Any],
        *,
        outcome: str,
        outcome_at: float | None,
    ) -> dict[str, Any]:
        key = _owner_key(owner)
        columns = (
            "message_id", "conversation_id", "body_sha256", "envelope_digest",
            "hold_code", "screener_provider", "screener_model", "template_sha256",
            "categories", "word", "decided_at", "account_id", "key_id", "signature",
            "surface", "screener_verdict", "screener_hop", "screener_preferred",
        )  # fmt: skip
        conn.execute(
            "INSERT INTO owner_releases (owner_key, creator_generation, outcome, "
            "outcome_at, "
            + ", ".join(columns)
            + ") VALUES (?,?,?,?,"
            + ",".join("?" for _ in columns)
            + ")",
            (key, owner.enrollment_generation, outcome, outcome_at, *(row[c] for c in columns)),
        )
        return dict(
            conn.execute(
                "SELECT * FROM owner_releases WHERE owner_key = ? AND message_id = ?",
                (key, row["message_id"]),
            ).fetchone()
        )

    def set_owner_release_outcome(
        self, owner: OwnerSnapshot, message_id: str, outcome: str, *, now: float
    ) -> None:
        """``admitted`` | ``rejected`` | ``refused:<closed code>``; first terminal wins."""

        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            self._ensure_work_scope_tables(conn)
            conn.execute(
                # Only a non-final outcome moves: ``admitted``/``rejected`` are
                # terminal and a late replay must not rewrite them. The LOCAL
                # terminal (``record_owner_release_local_terminal``) is final
                # against every connector refusal too, and yields to exactly one
                # word: ``rejected``, the hub's own confirmation of that same
                # signed Discard if the hub ever serves the message again, so
                # the row never keeps claiming "unconfirmed" after it was.
                "UPDATE owner_releases SET outcome = ?, outcome_at = ? WHERE owner_key = ? "
                "AND message_id = ? AND (outcome = 'pending' OR outcome LIKE 'refused:%' "
                "OR (outcome = ? AND ? = 'rejected'))",
                (
                    outcome[:64],
                    float(now),
                    _owner_key(owner),
                    message_id,
                    OWNER_RELEASE_LOCAL_TERMINAL,
                    outcome[:64],
                ),
            )

    def _owner_deliver_supersedes(
        self,
        conn: sqlite3.Connection,
        owner: OwnerSnapshot,
        key: str,
        message_id: str,
        existing: Mapping[str, Any],
        receipt: ScreeningReceipt,
        envelope_digest: str,
    ) -> bool:
        """May the owner's Deliver move a committed SCREENER allow's head?

        WHY (write-once fix PR-2, Group B). An owner-release receipt carries
        :data:`hold_release.OWNER_RELEASE_SHA256` as its template, which no
        screener receipt can ever equal, so a Deliver on a message that already
        had a screener allow was refused ``write_once_conflict`` forever — the
        person agreed with the screener and still nothing went out.

        Allowed only when the two AGREE (allow -> allow, same body), the
        committed row is an ordinary screener allow (not an owner-principal or
        owner-release one) with readable empty categories, and the signed
        release is re-verified HERE, in this write transaction, against the
        operator anchor — never a stored flag. The committed envelope may
        differ (an old ref shape): the person approved the exact body and
        envelope this commit names, which is what the signature binds. A
        release that does not verify refuses ``proof_corrupt``: a row claiming
        to be the owner's decision without the owner's signature is damage.
        A reject on either side stays a conflict.
        """

        if not (
            receipt.verdict == "allow"
            and receipt.template_sha256 == _owner_release_sha256()
            and self._owner_deliver_could_supersede(
                conn, owner, key, existing, body_sha256=receipt.body_sha256
            )
        ):
            return False
        self._ensure_work_scope_tables(conn)
        release = self._verified_release(conn, key, message_id)
        if not (
            release is not None
            and release.get("verified") is True
            and release.get("word") == "deliver"
            and release.get("body_sha256") == receipt.body_sha256
            and release.get("envelope_digest") == envelope_digest
            and _receipt_int(release.get("creator_generation"), -1) == owner.enrollment_generation
        ):
            raise StoreRefused("proof_corrupt", "owner Deliver without a verified release")
        return True

    @staticmethod
    def _owner_deliver_could_supersede(
        conn: sqlite3.Connection,
        owner: OwnerSnapshot,
        key: str,
        existing: Mapping[str, Any],
        *,
        body_sha256: str,
    ) -> bool:
        """The committed-row half of :meth:`_owner_deliver_supersedes` (no release read).

        Shared with :meth:`write_once_conflict_deliverable`, which decides
        whether a ``write_once_conflict`` hold is offered for owner review at
        all, so "listed" and "a Deliver can commit" are ONE rule.
        """

        if not (
            existing["verdict"] == "allow"
            and existing["body_sha256"] == body_sha256
            and existing["template_sha256"] not in (_owner_release_sha256(), OWNER_PRINCIPAL_SHA256)
        ):
            return False
        # A DAMAGED committed row never supersedes (PR #4533 round 1, m2): the
        # same two checks the screener path makes (``_write_once_transition``):
        # ``receipt_authority`` (epoch waived) must not say CORRUPT, and, since
        # it answers STALE before its damage checks, ``receipt_integrity`` on
        # the row itself. Categories alone missed a malformed generation or
        # epoch. STALE is fine: the owner's verified Deliver is exactly what
        # replaces a stale allow.
        committed_categories, _damage_note = receipt_integrity(dict(existing))
        if committed_categories != []:
            return False
        if existing["template_sha256"] == INTEGRATION_ALLOWLIST_SHA256:
            # Intact local non-model allow head for these exact body bytes: a
            # verified owner Deliver (re-checked in ``_owner_deliver_supersedes``
            # in this same write transaction) may supersede it just like a stale
            # screener allow. Never call ``receipt_authority`` here with default
            # ``allowlisted_integration=False`` (that misreads the sentinel as
            # CORRUPT and would wedge ``write_once_conflict_deliverable``).
            return True
        policy = conn.execute(
            "SELECT * FROM screening_policy WHERE owner_key = ?", (key,)
        ).fetchone()
        if policy is None:
            return False
        _decoded, damage, _note = receipt_authority(
            owner, dict(policy), dict(existing), epoch_bound=False
        )
        return damage != RECEIPT_CORRUPT

    def write_once_conflict_deliverable(
        self, owner: OwnerSnapshot, message_id: str, *, body_sha256: str
    ) -> bool:
        """May an owner Deliver commit over this message's committed receipt?

        ``hold_release.owner_reviewable`` reads this to decide whether a
        ``write_once_conflict`` hold becomes an owner-review item: only a
        readable SCREENER allow for exactly ``body_sha256`` qualifies (the
        case :meth:`_owner_deliver_supersedes` lets a verified Deliver move).
        A reject, an owner-release or owner-principal head, a damaged row, a
        different body or no row at all answers ``False``. Read-only; any
        store error is ``False`` (fail closed: not offered).
        """

        key = _owner_key(owner)
        try:
            with self._connect() as conn:
                self._init(conn)
                existing = conn.execute(
                    "SELECT * FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
                    (key, str(message_id)),
                ).fetchone()
                if existing is None:
                    return False
                return self._owner_deliver_could_supersede(
                    conn, owner, key, existing, body_sha256=str(body_sha256)
                )
        except (sqlite3.Error, StoreRefused):
            return False

    def owner_release_admission(
        self,
        owner: OwnerSnapshot,
        conversation_id: str,
        message_id: str,
        body_hash: str,
        *,
        before: SignedAdmissionIntent | None = None,
        after: SignedAdmissionIntent | None = None,
    ) -> SignedAdmissionIntent | None:
        """Read or compare-and-set the content-free signed-Deliver POST journal."""
        with self._connect() as conn:
            self._init(conn)
            if after is not None:
                self._begin_write(conn)
            self._require_live(conn, owner)
            key = (_owner_key(owner), message_id, owner.enrollment_generation)
            # File authority comes from the detached screen under the same policy
            # epoch as the body commit. Do not replay a positive file grant after
            # that epoch moves; exact accepted bodies never need this journal.
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name='owner_release_admissions' AND type='table'"
            ).fetchone()
            # This optional journal predates transfers. Keep legacy reads read-only;
            # the first writer adds the nullable column under the same write lock.
            has_transfer = exists is not None and any(
                col[1] == "transfer_digest"
                for col in conn.execute("PRAGMA table_info(owner_release_admissions)")
            )
            if exists is not None and after is not None and not has_transfer:
                conn.execute("ALTER TABLE owner_release_admissions ADD COLUMN transfer_digest TEXT")
                has_transfer = True
            transfer = "a.transfer_digest" if has_transfer else "NULL"
            row = (
                conn.execute(
                    "SELECT a.phase, a.files_hash, a.template_sha256, a.file_count, a.file_reason, "
                    f"{transfer} "
                    "FROM owner_release_admissions a "
                    "JOIN screening_receipts r USING (owner_key, message_id) "
                    "LEFT JOIN screening_policy p ON p.owner_key=a.owner_key "
                    "WHERE a.owner_key=? AND a.message_id=? AND a.generation=? "
                    "AND a.credential_id=? AND a.conversation_id=? AND a.body_hash=? "
                    "AND a.envelope_digest=r.envelope_digest "
                    "AND a.generation=r.creator_generation AND a.body_hash=r.body_sha256 "
                    "AND r.verdict='allow' AND r.template_sha256=? "
                    f"AND ((a.files_hash IS NULL AND {transfer} IS NULL) "
                    "OR r.policy_epoch=p.epoch)",
                    (
                        *key,
                        owner.credential_id,
                        conversation_id,
                        body_hash,
                        _owner_release_sha256(),
                    ),
                ).fetchone()
                if exists is not None
                else None
            )
            actual = SignedAdmissionIntent(*row) if row is not None else None
            if actual is not None and not valid_signed_admission_intent(actual):
                actual = None  # malformed is unknown, never a never-dispatched marker
            if after is None:
                return actual
            if (
                actual is None
                or actual != before
                or not valid_signed_admission_intent(after)
                or (actual.phase != "new" and actual.transfer_digest != after.transfer_digest)
            ):
                raise StoreRefused("admission_unverified", "signed admission intent changed")
            conn.execute(
                "UPDATE owner_release_admissions SET phase=?, files_hash=?, template_sha256=?, "
                "file_count=?, file_reason=?, transfer_digest=? "
                "WHERE owner_key=? AND message_id=? AND generation=?",
                (*after, *key),
            )
            return after

    def commit_owner_release(
        self,
        owner: OwnerSnapshot,
        message_id: str,
        *,
        receipt: ScreeningReceipt,
        envelope_digest: str,
        expected_epoch: int,
        sender_account_id: str | None = None,
        conversation_id: str | None = None,
        thread_root_id: str | None = None,
        prompt_sender_kind: str | None = None,
        prompt_addressed: str | None = None,
    ) -> None:
        """Commit an owner-release receipt: ``finish_screening``'s fences, no attempt.

        Live owner and generation, the policy epoch captured before the
        consume, write-once per message. NOT the attempt check: a release spends
        no screening budget, so there is no reserved attempt to name (DESIGN
        §3.2 step 4). The receipt's template is ``OWNER_RELEASE_SHA256`` and its
        admission revision is the live policy's, so every downstream fence that
        reads the epoch and generation treats it exactly as a model verdict.
        Deletes the message's hold rows, as a receipt commit does.
        """

        try:
            receipt.validated()
        except TeamBridgeTypeError as error:
            raise StoreRefused("invalid_receipt", str(error)) from error
        key = _owner_key(owner)
        with self._connect() as conn:
            self._init(conn)
            self._begin_write(conn)
            self._require_live(conn, owner)
            policy = conn.execute(
                "SELECT epoch, revision FROM screening_policy WHERE owner_key = ?", (key,)
            ).fetchone()
            if policy is None or int(policy["epoch"]) != int(expected_epoch):
                raise StoreRefused("policy_stale", "accepted policy changed before the release")
            if receipt.template_sha256 == INTEGRATION_ALLOWLIST_SHA256:
                # Mid-pass TOCTOU linearization (Wave 1 M1): step 5b consumed
                # owner releases BEFORE the allowlist gate ran, but a signed
                # Discard can be committed between that read and this write.
                # Inside this ``BEGIN IMMEDIATE`` transaction the discard read
                # and the receipt/hold mutations below linearize against
                # ``holds.decide``. Scoped to the allowlist sentinel ONLY (owner
                # principal and signed-release callers keep prior semantics);
                # fail closed on ANY discard row, verified or not — step 5b on
                # the next pass verifies and settles its outcome.
                self._ensure_work_scope_tables(conn)
                discard = conn.execute(
                    "SELECT 1 FROM owner_releases WHERE owner_key = ? "
                    "AND message_id = ? AND word = 'discard' LIMIT 1",
                    (key, message_id),
                ).fetchone()
                if discard is not None:
                    raise StoreRefused(
                        "owner_discard", "owner discard signed before allowlist commit"
                    )
            self._ensure_receipt_rendered_template_column(conn)
            existing = conn.execute(
                "SELECT * FROM screening_receipts WHERE owner_key = ? AND message_id = ?",
                (key, message_id),
            ).fetchone()
            if existing is not None:
                if (
                    existing["verdict"] != receipt.verdict
                    or existing["template_sha256"] != receipt.template_sha256
                    or existing["body_sha256"] != receipt.body_sha256
                ):
                    if not self._owner_deliver_supersedes(
                        conn, owner, key, message_id, existing, receipt, envelope_digest
                    ):
                        _log_write_once_conflict(
                            message_id,
                            existing,
                            receipt,
                            envelope_digest=envelope_digest,
                            admission_revision=str(policy["revision"]),
                            path="owner_release",
                        )
                        raise StoreRefused("write_once_conflict", message_id)
                    _supersede_receipt(
                        conn,
                        key=key,
                        message_id=message_id,
                        reason=RECEIPT_SUPERSEDED_OWNER_DELIVER,
                        attempt_id=None,
                        head={
                            "body_sha256": receipt.body_sha256,
                            "template_sha256": receipt.template_sha256,
                            "prompt_version": receipt.prompt_version,
                            "model": receipt.model,
                            "verdict": receipt.verdict,
                            "categories": json.dumps(sorted(receipt.categories)),
                            "envelope_digest": envelope_digest,
                            "admission_revision": str(policy["revision"]),
                            "policy_epoch": int(expected_epoch),
                            "creator_generation": owner.enrollment_generation,
                            "created_at": time.time(),
                            # As a first-time owner-release INSERT writes them:
                            # no prompt was rendered and no model answered.
                            "rendered_template_sha256": None,
                            "screener_preferred": None,
                            "prompt_sender_kind": (
                                prompt_sender_kind
                                if isinstance(prompt_sender_kind, str) and prompt_sender_kind
                                else existing["prompt_sender_kind"]
                            ),
                            "sender_account_id": (
                                sender_account_id
                                if isinstance(sender_account_id, str) and sender_account_id
                                else existing["sender_account_id"]
                            ),
                            "conversation_id": (
                                conversation_id
                                if isinstance(conversation_id, str) and conversation_id
                                else existing["conversation_id"]
                            ),
                            "thread_root_id": (
                                thread_root_id
                                if isinstance(thread_root_id, str) and thread_root_id
                                else existing["thread_root_id"]
                            ),
                            "prompt_context_digest": None,
                            "prompt_trust_tier": None,
                            "prompt_addressed": (
                                prompt_addressed
                                if isinstance(prompt_addressed, str)
                                and prompt_addressed in _PROMPT_ADDRESSED_VALUES
                                else existing["prompt_addressed"]
                            ),
                        },
                    )
            else:
                conn.execute(
                    "INSERT INTO screening_receipts (owner_key, message_id, body_sha256, "
                    "template_sha256, prompt_version, model, verdict, categories, "
                    "envelope_digest, admission_revision, policy_epoch, "
                    "creator_generation, created_at, prompt_sender_kind, sender_account_id, "
                    "conversation_id, thread_root_id, prompt_addressed) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        key,
                        message_id,
                        receipt.body_sha256,
                        receipt.template_sha256,
                        receipt.prompt_version,
                        receipt.model,
                        receipt.verdict,
                        json.dumps(sorted(receipt.categories)),
                        envelope_digest,
                        str(policy["revision"]),
                        int(expected_epoch),
                        owner.enrollment_generation,
                        time.time(),
                        (
                            prompt_sender_kind
                            if isinstance(prompt_sender_kind, str) and prompt_sender_kind
                            else None
                        ),
                        (
                            sender_account_id
                            if isinstance(sender_account_id, str) and sender_account_id
                            else None
                        ),
                        (
                            conversation_id
                            if isinstance(conversation_id, str) and conversation_id
                            else None
                        ),
                        (
                            thread_root_id
                            if isinstance(thread_root_id, str) and thread_root_id
                            else None
                        ),
                        (
                            prompt_addressed
                            if isinstance(prompt_addressed, str)
                            and prompt_addressed in _PROMPT_ADDRESSED_VALUES
                            else None
                        ),
                    ),
                )
            if (
                receipt.verdict == "allow"
                and receipt.template_sha256 == _owner_release_sha256()
                and (existing is None or existing["template_sha256"] != receipt.template_sha256)
            ):
                # Atomic with the receipt, including supersession: the connector
                # can stop before there is any wire intent (e.g. during file screening).
                conn.execute(self._OWNER_RELEASE_ADMISSIONS_DDL)
                conn.execute(
                    "INSERT INTO owner_release_admissions "
                    "(owner_key, message_id, generation, credential_id, conversation_id, "
                    "body_hash, envelope_digest) "
                    "SELECT owner_key, message_id, creator_generation, ?, conversation_id, "
                    "body_sha256, envelope_digest FROM owner_releases "
                    "WHERE owner_key=? AND message_id=? AND creator_generation=? "
                    "AND word='deliver' AND conversation_id<>'' "
                    "AND body_sha256=? AND envelope_digest=?",
                    (
                        owner.credential_id,
                        key,
                        message_id,
                        owner.enrollment_generation,
                        receipt.body_sha256,
                        envelope_digest,
                    ),
                )
            conn.execute(
                "DELETE FROM screening_holds WHERE owner_key = ? AND message_id = ?",
                (key, message_id),
            )
            self._clear_unusable_passes(conn, key, message_id)
