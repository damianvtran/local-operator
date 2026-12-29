"""A member's Radient Guard consent on this install (Guard RFC v0.9 §5, slice L2a).

WHAT. The host half of the one-time, host-owned consent prompt:

* :class:`ConsentOffer` -- the server's ``consent_required`` answer, parsed
  strictly (§5.2.1);
* :class:`GuardConsentStore` -- the durable queue and the sticky state, one
  SQLite file at ``<config_dir>/guard/consent.sqlite3`` (§5.2.2, §5.2.6);
* :class:`GuardConsentHost` -- offer / decline / accept / revoke, plus the
  mirror of each pending prompt onto the desktop approvals plane as a
  ``guard_consent`` record (``guard/consent_op.py``);
* :func:`check_point` -- the admission-point status read, which runs ONLY for
  an account the client already knows is on Radient Team (or a Team trial).

THE MODEL CANNOT ANSWER IT (§5.2.4). An accept is authority-increasing, so
:meth:`GuardConsentHost.accept` asks :func:`harness.approval.admit_increasing`
and nothing else: the spawn-capability proof of the attached host surface, or
a verified operator/device signature (the desktop's ``/approve-operation``
path, which signs the digest-bound typed card before :meth:`accept_signed`
runs). There is no consent tool; a ``bridge_decide``, a peer ``send``, an MCP
result, a slash relay, ``--yolo`` and ``/approvals auto`` carry neither fact,
so each is refused here, recorded as a typed host refusal, and the prompt stays
pending with NOTHING sent. A deny and "Decide later" are ordinary.

ALL OR NOTHING (R2-m2). An accept grants exactly what the queued row offered:
the offered scopes on a first grant, the not-yet-declined added scopes on a
widening. No API here takes a scope subset.

ZERO-COST FOR NON-TEAM (§5.1). :func:`check_point` returns before any
network call, any file and any credential-store access unless
``hub_org.eligibility.eligible_orgs`` -- the local, zero-network record of the
account's Team memberships -- is non-empty. The store's constructor does no
I/O, and the install key is created only inside an admitted accept.

WIRE CONTRACT. The server half (agent-server slice A2) is not built yet. This
module codes against RFC §5.2/§6 and fixes the parts the RFC leaves open, so
A2 can pin them: the status read is ``GET /v1/guard/status?tenant=<id>``
answering ``{status, prompt?}``; the grant is ``POST /v1/guard/consents`` with
``{payload, signature, alg, key_id}`` where ``signature`` is Ed25519 over
:data:`SIGNING_DOMAIN` + canonical JSON of ``payload``; the revoke is
``POST /v1/guard/consents/revoke`` with ``{tenant}`` and the JWT only.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Protocol, cast

logger = logging.getLogger(__name__)

#: The ordinary store still creates/upgrades to generation 2 (``prompts.claim``).
#: Namespaced schemas require a trusted observation; generation 4 adds bound stops
#: without associating any previously saved stop with an epoch; generation 5 adds
#: independently keyed optional offers/withdrawals and live optional grant witnesses.
GUARD_CONSENT_SCHEMA_VERSION: Final = 2
_NAMESPACE_SCHEMA_WITHOUT_BOUND_STOPS: Final = 3
_NAMESPACE_SCHEMA_WITHOUT_OPTIONAL: Final = 4
_NAMESPACE_SCHEMA_VERSION: Final = 5
_SQLITE_MAX_INTEGER: Final = (1 << 63) - 1
_NAMESPACE_WRITER_UNAVAILABLE: Final = "guard_namespace_writer_unavailable"

#: Optional-capability negotiation tokens and scope identifiers (C4 RFC 433f0efb §2).
#: A status reader does not acquire processor capability just by having an install id.
#: Keep the safety-only contract for untyped callers and pending withdrawal retries.
OFFER_TEAM_ATTRIBUTION_V1: Final = "team_attribution_v1"
OFFER_WORK_SAFETY_V1: Final = "guard_work_safety_v1"
SCOPE_TEAM_ATTRIBUTION: Final = "team_attribution"
SCOPE_WORK_SAFETY: Final = "work_safety_signals"
SCOPE_ADVISORY_PROCESSOR: Final = "advisory_processor"
SUPPORTED_OPTIONAL_OFFERS: Final[tuple[str, ...]] = (
    OFFER_TEAM_ATTRIBUTION_V1,
    OFFER_WORK_SAFETY_V1,
)
TYPED_OPTIONAL_OFFERS: Final = (
    OFFER_WORK_SAFETY_V1,
    SCOPE_ADVISORY_PROCESSOR,
    "guard_ai_review_v1",
)
_OPTIONAL_ITEM_TO_KEY: Final[Mapping[str, str]] = {
    SCOPE_WORK_SAFETY: OFFER_WORK_SAFETY_V1,
    OFFER_WORK_SAFETY_V1: OFFER_WORK_SAFETY_V1,
}
_OPTIONAL_KEY_TO_ITEM: Final[Mapping[str, str]] = {
    OFFER_WORK_SAFETY_V1: SCOPE_WORK_SAFETY,
}
_OPTIONAL_GRANT_KEY_TO_SCOPE: Final[Mapping[str, str]] = {
    OFFER_WORK_SAFETY_V1: SCOPE_WORK_SAFETY,
    OFFER_TEAM_ATTRIBUTION_V1: SCOPE_TEAM_ATTRIBUTION,
    SCOPE_ADVISORY_PROCESSOR: SCOPE_ADVISORY_PROCESSOR,
}
_OPTIONAL_GRANT_GEN_RE: Final = re.compile(r"^[0-9a-f]{32}$")

#: The scopes the RFC defines (§15.4' C4). An offer naming another is refused:
#: a scope this build cannot describe to the member cannot be consented to.
SCOPES: Final = frozenset(
    {
        "decisions",
        "posture",
        "task_time",
        "review_cycles",
        "reports",
        "trace_detail",
        "admin_share",
    }
)
#: Scopes temporarily gated pending G2 backup retention measurement.
#: ``BACKUP_DAYS = 31`` is verified (2026-11-27 Atlas policy) and both
#: ``trace_detail`` and ``admin_share`` are now wired end-to-end under C4
#: work-only authority, so no RFC scope remains unmeasured.
UNMEASURED_SCOPES: Final = frozenset()
#: ``reason`` values (§5.2.1). ``widened`` is the only one that offers
#: ``added_scopes`` alone.
REASONS: Final = frozenset(
    {"new_org", "widened", "reactivated", "plan_gap", "new_device", "rejoined"}
)

#: Domain separation for the install-key signature over a grant payload.
SIGNING_DOMAIN: Final = b"radient-guard-consent-v1\x00"

#: How long one desktop mirror card stays open. The SQLite queue row has NO
#: expiry (§5.2.2); the mirror is re-filed under a fresh request id at the next
#: admission point after it lapses, so this bounds only how stale a desktop
#: card can look, not how long the member has to answer. Seven days covers a
#: member who opens the desktop once a week; it is not a measured bound and
#: nothing correctness-bearing depends on it.
MIRROR_WINDOW_S: Final = 7 * 24 * 3600.0

_BUSY_TIMEOUT_S: Final = 5.0

#: A ``committing`` claim older than this is a crashed commit, released back to
#: ``pending`` at the next admission point so the member can answer again. The
#: live path it must outlast is two key-store calls (``install_key._TIMEOUT_S``
#: = 10 s each) plus the grant request (``RadientClient._guard_call``
#: ``timeout=30`` per connect/read): ~50 s. Ten minutes is far above that; a
#: re-answer after a real crash is harmless because the server's partial-unique
#: consent index makes a second grant for the same rev a no-op.
CLAIM_LEASE_S: Final = 600.0

_TERMS_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}")

PROMPT_PENDING: Final = "pending"
#: An admitted accept CLAIMED the row and is signing/sending its grant. Only
#: one answer can hold the claim (``BEGIN IMMEDIATE`` + ``state='pending'``),
#: so a TUI accept racing a desktop apply cannot sign two grants (§5.2.3), and
#: a revoke that lands mid-flight finds the claim and wins (§5.4/§5.7d).
PROMPT_COMMITTING: Final = "committing"
PROMPT_ACCEPTED: Final = "accepted"
PROMPT_DECLINED: Final = "declined"
PROMPT_SUPERSEDED: Final = "superseded"

STICKY_DECLINED: Final = "declined"
STICKY_REVOKED: Final = "revoked"

#: Server codes that mean "a revoke landed first" (§5.2.5 revocation wins).
_STALE_REVOCATION_CODES: Final = frozenset({"guard_revocation_stale", "guard_consent_revoked"})


class GuardConsentRefused(Exception):
    """A consent operation was refused; nothing was granted or sent."""

    def __init__(self, code: str, message: str, *, org_name: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.org_name = org_name


def canonical_json(payload: Any) -> bytes:
    """Sorted keys, no whitespace, UTF-8 (``network.wire.canonical_json``'s rule)."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _digest(payload: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(payload)).hexdigest()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def base_terms_digest_v1(
    tenant: str,
    collection_rev: int,
    scopes: Sequence[str],
) -> str:
    """Canonical SHA-256 base terms digest matching Go ``TermsDigest`` (v1)."""

    return _digest(
        {
            "v": "radient-guard-terms-v1",
            "tenant": tenant,
            "collection_rev": int(collection_rev),
            "scopes": sorted(set(scopes)),
        }
    )


def team_attribution_terms_digest_v2(
    tenant: str,
    collection_rev: int,
    scopes: Sequence[str],
    base_gen: int,
    era: str,
) -> str:
    """Canonical SHA-256 digest matching Go ``TeamAttributionTermsDigest``."""

    return _digest(
        {
            "v": "radient-guard-terms-team-attribution-v2",
            "tenant": tenant,
            "collection_rev": int(collection_rev),
            "scopes": sorted(set(scopes)),
            "added": [SCOPE_TEAM_ATTRIBUTION],
            "era": era,
            "base_gen": int(base_gen),
        }
    )


def optional_terms_digest_work_safety(
    tenant: str,
    collection_rev: int,
    scopes: Sequence[str],
    base_gen: int,
    era: str,
) -> str:
    """Canonical SHA-256 terms digest matching Go ``OptionalTermsDigest(ScopeWorkSafety, ...)``."""

    fields = {
        "v": "radient-guard-terms-work-safety-v1",
        "tenant": tenant,
        "collection_rev": int(collection_rev),
        "scopes": sorted(set(scopes)),
        "added": SCOPE_WORK_SAFETY,
        "base_gen": int(base_gen),
        "era": era,
    }
    return _digest(fields)


def optional_withdraw_digest_work_safety(
    tenant: str,
    collection_rev: int,
    era: str,
    *,
    retired_consent_id: str = "",
    consent_gen: int = 0,
) -> str:
    """Canonical SHA-256 withdrawal digest matching Go ``OptionalWithdrawDigest``."""

    fields: dict[str, Any] = {
        "v": "withdraw-work-safety-v1",
        "tenant": tenant,
        "collection_rev": int(collection_rev),
        "removes": [SCOPE_WORK_SAFETY],
        "era": era,
    }
    if retired_consent_id:
        fields["consent_id"] = retired_consent_id
        fields["consent_gen"] = int(consent_gen)
    return _digest(fields)


_OPTIONAL_ALLOWED_WIRE_SCOPES: Final = SCOPES | {
    SCOPE_TEAM_ATTRIBUTION,
    SCOPE_WORK_SAFETY,
    SCOPE_ADVISORY_PROCESSOR,
}


@dataclass(frozen=True)
class OptionalCardDescriptor:
    """One independently keyed optional offer or withdrawal card (C4 RFC 433f0efb §2)."""

    card_key: str
    kind: str  # "offer" | "withdrawal"
    item: str
    tenant: str
    collection_rev: int
    revocation_gen: int
    scopes: tuple[str, ...]
    rendered_terms_digest: str
    era: str = ""
    base_gen: int = 0
    namespace_epoch: int | None = None
    account_binding: str | None = None

    @classmethod
    def from_wire(
        cls,
        data: Mapping[str, Any],
        *,
        card_key: str,
        kind: str,
        expected_tenant: str,
        expected_item: str,
        namespace_epoch: int,
    ) -> OptionalCardDescriptor:
        def bad(what: str) -> GuardConsentRefused:
            return GuardConsentRefused(
                "guard_optional_card_invalid", f"the optional Guard card has {what}"
            )

        if not isinstance(data, Mapping):
            raise bad("no body")
        if kind not in ("offer", "withdrawal"):
            raise bad("an unknown kind")
        item = data.get("item")
        tenant = data.get("tenant")
        rev = data.get("collection_rev")
        rev_gen = data.get("revocation_gen")
        terms = data.get("rendered_terms_digest")
        era = data.get("era", "")
        base_gen = data.get("base_gen", 0)
        if item != expected_item:
            raise bad("an unexpected item")
        if tenant != expected_tenant or not isinstance(tenant, str) or not 0 < len(tenant) <= 128:
            raise bad("a mismatched tenant")
        if type(rev) is not int or rev < 1:
            raise bad("a malformed collection_rev")
        if type(rev_gen) is not int or rev_gen < 0:
            raise bad("a malformed revocation_gen")
        if not isinstance(terms, str) or _TERMS_DIGEST.fullmatch(terms) is None:
            raise bad("a malformed terms digest")
        if not isinstance(era, str) or not 0 < len(era) <= 128:
            raise bad("a missing or malformed era")
        if type(base_gen) is not int or base_gen < 0:
            raise bad("a malformed base_gen")
        raw_scopes = data.get("scopes")
        if not isinstance(raw_scopes, list) or not raw_scopes:
            raise bad("no scopes")
        if any(
            not isinstance(s, str) or s not in _OPTIONAL_ALLOWED_WIRE_SCOPES for s in raw_scopes
        ) or len(set(raw_scopes)) != len(raw_scopes):
            raise bad("unknown or duplicate scopes")
        scopes = tuple(sorted(raw_scopes))
        if kind == "offer":
            if base_gen < 1:
                raise bad("a missing base_gen")
            if expected_item not in scopes or "trace_detail" not in scopes:
                raise bad("missing prerequisite or added scope")
            if expected_item == SCOPE_WORK_SAFETY:
                expected_digest = optional_terms_digest_work_safety(
                    tenant, rev, scopes, base_gen, era
                )
                if terms != expected_digest:
                    raise bad("a terms digest mismatch")
        else:
            if expected_item in scopes:
                raise bad("a withdrawal that still includes the removed scope")
            if expected_item == SCOPE_WORK_SAFETY:
                # Never allow an offer digest to masquerade as a withdrawal digest (S-2).
                offer_like = optional_terms_digest_work_safety(
                    tenant, rev, sorted(set(scopes) | {expected_item}), max(base_gen, 1), era
                )
                if terms == offer_like:
                    raise bad("an offer terms digest on a withdrawal card")
        return cls(
            card_key=card_key,
            kind=kind,
            item=expected_item,
            tenant=tenant,
            collection_rev=rev,
            revocation_gen=rev_gen,
            scopes=scopes,
            rendered_terms_digest=terms,
            era=era,
            base_gen=base_gen,
            namespace_epoch=namespace_epoch,
        )

    @property
    def local_digest(self) -> str:
        return _digest(
            {
                "card_key": self.card_key,
                "kind": self.kind,
                "account_binding": self.account_binding,
                "item": self.item,
                "tenant": self.tenant,
                "collection_rev": self.collection_rev,
                "revocation_gen": self.revocation_gen,
                "scopes": list(self.scopes),
                "rendered_terms_digest": self.rendered_terms_digest,
                "era": self.era,
                "base_gen": self.base_gen,
                "namespace_epoch": self.namespace_epoch,
            }
        )


# ---------------------------------------------------------------------------
# The offer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConsentOffer:
    """One ``consent_required`` answer (§5.2.1), validated before it is queued."""

    tenant: str
    org_display_name: str
    collection_rev: int
    revocation_gen: int
    scopes: tuple[str, ...]
    added_scopes: tuple[str, ...]
    rendered_terms_digest: str
    reason: str

    @classmethod
    def from_wire(cls, data: Mapping[str, Any]) -> ConsentOffer:
        def bad(what: str) -> GuardConsentRefused:
            return GuardConsentRefused("guard_offer_invalid", f"the Guard offer has {what}")

        if not isinstance(data, Mapping):
            raise bad("no body")
        tenant = data.get("tenant")
        name = data.get("org_display_name")
        rev = data.get("collection_rev")
        gen = data.get("revocation_gen")
        terms = data.get("rendered_terms_digest")
        reason = data.get("reason")
        if not isinstance(tenant, str) or not 0 < len(tenant) <= 128:
            raise bad("no tenant")
        if not isinstance(name, str) or not 0 < len(name) <= 256:
            raise bad("no organization name")
        # ``bool`` is an ``int`` subclass; a JSON ``true`` must not read as rev 1.
        for value in (rev, gen):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise bad("a malformed revision")
        if not isinstance(terms, str) or _TERMS_DIGEST.fullmatch(terms) is None:
            raise bad("a malformed terms digest")
        if reason not in REASONS:
            raise bad("an unknown reason")
        scopes = cls._scopes(data.get("scopes"), bad)
        added = cls._scopes(data.get("added_scopes") or [], bad)
        if not scopes:
            raise bad("no scopes")
        if set(scopes) & UNMEASURED_SCOPES:
            raise GuardConsentRefused(
                "guard_scope_unavailable",
                "the Guard offer asks for a scope this version cannot offer yet",
            )
        if not set(added) <= set(scopes):
            raise bad("added scopes outside the offered scopes")
        if reason == "widened" and not added:
            raise bad("a widening with nothing added")
        # ``rev``/``gen`` were checked to be non-negative ints above.
        return cls(tenant, name, cast(int, rev), cast(int, gen), scopes, added, terms, reason)

    @staticmethod
    def _scopes(value: Any, bad: Callable[[str], GuardConsentRefused]) -> tuple[str, ...]:
        if not isinstance(value, list) or any(not isinstance(s, str) for s in value):
            raise bad("a malformed scope list")
        if any(s not in SCOPES for s in value) or len(set(value)) != len(value):
            raise bad("an unknown or repeated scope")
        return tuple(sorted(value))


@dataclass(frozen=True)
class PromptRow:
    """One queued prompt, exactly as the member is asked about it."""

    tenant: str
    collection_rev: int
    revocation_gen: int
    org_display_name: str
    scopes: tuple[str, ...]
    #: What THIS prompt asks for: the offered scopes on a first grant, the
    #: added scopes minus any the member already declined on a widening.
    asked_scopes: tuple[str, ...]
    #: What an accept grants in total (sent as ``scopes`` in the signed body).
    grant_scopes: tuple[str, ...]
    terms_digest: str
    reason: str
    created_at: float
    state: str
    approval_id: str
    mirror_seq: int
    #: The token of the accept that holds this row's ``committing`` claim ("" =
    #: unclaimed). Not part of :meth:`immutable`: it says who is answering, not
    #: what the member was asked, so it never moves the digest.
    claim: str = ""
    #: Local prompt identity only, not a write precondition or part of the
    #: grant signature. A legacy prompt remains NULL, even after a baseline.
    namespace_epoch: int | None = None
    # Local-only: never send a login identifier to the approvals or grant API.
    account_binding: str | None = None

    @property
    def widening(self) -> bool:
        return self.reason == "widened"

    def immutable(self) -> dict[str, Any]:
        return {
            "tenant": self.tenant,
            "collection_rev": self.collection_rev,
            "revocation_gen": self.revocation_gen,
            "org_display_name": self.org_display_name,
            "scopes": list(self.scopes),
            "asked_scopes": list(self.asked_scopes),
            "grant_scopes": list(self.grant_scopes),
            "terms_digest": self.terms_digest,
            "reason": self.reason,
        }

    @property
    def digest(self) -> str:
        """The digest of the queued row: what a typed desktop card binds (§5.2.2)."""

        fields = self.immutable()
        if self.account_binding:
            fields["account_binding"] = self.account_binding
        if self.namespace_epoch is not None:
            # A restored namespace can repeat the same revision, terms and
            # revocation generation. An answer/card from before the reset must
            # not match the new prompt, even when those values all repeat.
            fields["namespace_epoch"] = self.namespace_epoch
        return _digest(fields)


# ---------------------------------------------------------------------------
# The durable store
# ---------------------------------------------------------------------------


def _prompt_account(root: Path, tenant: str, *, account_id: str | None = None) -> str | None:
    """Bind only this tenant's uninterrupted membership, not each checked_at."""
    from local_operator.hub_org import eligibility as el

    login = el.team_identity(root)
    if login is None or (account_id is not None and login.account != account_id):
        return None
    generation = dict(login.memberships).get(tenant)
    if generation is None:
        return None
    return _digest([login.base, login.account, login.row_id, login.created_at, tenant, generation])


def guard_consent_path(config_dir: Path | str) -> Path:
    return Path(config_dir) / "guard" / "consent.sqlite3"


_DDL: Final = (
    "CREATE TABLE prompts ("
    " tenant TEXT NOT NULL, collection_rev INTEGER NOT NULL,"
    " revocation_gen INTEGER NOT NULL, org_display_name TEXT NOT NULL,"
    " scopes TEXT NOT NULL, asked_scopes TEXT NOT NULL, grant_scopes TEXT NOT NULL,"
    " terms_digest TEXT NOT NULL, reason TEXT NOT NULL, created_at REAL NOT NULL,"
    " state TEXT NOT NULL, approval_id TEXT NOT NULL DEFAULT '',"
    " mirror_seq INTEGER NOT NULL DEFAULT 0, decided_at REAL, decided_via TEXT,"
    " claim TEXT, PRIMARY KEY (tenant, collection_rev))",
    "CREATE TABLE sticky (tenant TEXT PRIMARY KEY, state TEXT NOT NULL,"
    " origin TEXT NOT NULL, at REAL NOT NULL)",
    "CREATE TABLE declined_scopes (tenant TEXT NOT NULL, scope TEXT NOT NULL,"
    " at REAL NOT NULL, PRIMARY KEY (tenant, scope))",
    "CREATE TABLE consents (tenant TEXT PRIMARY KEY, collection_rev INTEGER NOT NULL,"
    " scopes TEXT NOT NULL, granted_at REAL NOT NULL, state TEXT NOT NULL)",
    "CREATE TABLE install (id INTEGER PRIMARY KEY CHECK (id = 1), install_id TEXT NOT NULL,"
    " enrolled INTEGER NOT NULL DEFAULT 0)",
    "CREATE TABLE notices (id INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL,"
    " kind TEXT NOT NULL, org_display_name TEXT NOT NULL, scopes TEXT NOT NULL,"
    " at REAL NOT NULL, shown INTEGER NOT NULL DEFAULT 0)",
    "CREATE TABLE refusals (id INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL,"
    " collection_rev INTEGER NOT NULL, source TEXT NOT NULL, code TEXT NOT NULL,"
    " at REAL NOT NULL)",
)

_NAMESPACE_DDL: Final = (
    "CREATE TABLE guard_namespace ("
    " id INTEGER PRIMARY KEY CHECK (id = 1),"
    " epoch INTEGER NOT NULL CHECK (typeof(epoch) = 'integer' AND epoch >= 1),"
    " reset_pending INTEGER NOT NULL CHECK (reset_pending IN (0, 1)))"
)
# An explicit stop can precede any local grant. Keep its action separate from
# consent evidence; legacy pending consents have no binding and are never stamped.
_BOUND_STOP_DDL: Final = (
    "CREATE TABLE guard_pending_revokes (tenant TEXT PRIMARY KEY NOT NULL,"
    " epoch INTEGER NOT NULL CHECK (typeof(epoch) = 'integer' AND epoch >= 1),"
    " action_id TEXT NOT NULL)"
)
# Schema v5: independently keyed optional offers/withdrawals, active optional grant
# witnesses (grant_gen per (tenant, namespace_epoch, grant_key)), and local decline/stop
# memory so "Keep current settings" and standalone withdrawals never nag again.
_OPTIONAL_DDL: Final = (
    "CREATE TABLE IF NOT EXISTS guard_optional_cards ("
    " tenant TEXT NOT NULL,"
    " namespace_epoch INTEGER NOT NULL"
    " CHECK (typeof(namespace_epoch) = 'integer' AND namespace_epoch >= 1),"
    " card_key TEXT NOT NULL,"
    " kind TEXT NOT NULL CHECK (kind IN ('offer', 'withdrawal')),"
    " item TEXT NOT NULL,"
    " collection_rev INTEGER NOT NULL,"
    " revocation_gen INTEGER NOT NULL,"
    " scopes TEXT NOT NULL,"
    " rendered_terms_digest TEXT NOT NULL,"
    " era TEXT NOT NULL DEFAULT '',"
    " base_gen INTEGER NOT NULL DEFAULT 0,"
    " updated_at REAL NOT NULL,"
    " account_binding TEXT, PRIMARY KEY (tenant, namespace_epoch, card_key, kind))",
    "CREATE TABLE IF NOT EXISTS guard_active_grants ("
    " tenant TEXT NOT NULL,"
    " namespace_epoch INTEGER NOT NULL"
    " CHECK (typeof(namespace_epoch) = 'integer' AND namespace_epoch >= 1),"
    " grant_key TEXT NOT NULL,"
    " grant_gen TEXT NOT NULL,"
    " updated_at REAL NOT NULL,"
    " PRIMARY KEY (tenant, namespace_epoch, grant_key))",
    "CREATE TABLE IF NOT EXISTS guard_optional_declined ("
    " tenant TEXT NOT NULL,"
    " namespace_epoch INTEGER NOT NULL"
    " CHECK (typeof(namespace_epoch) = 'integer' AND namespace_epoch >= 1),"
    " card_key TEXT NOT NULL,"
    " era TEXT NOT NULL DEFAULT '',"
    " terms_digest TEXT NOT NULL DEFAULT '',"
    " state TEXT NOT NULL CHECK (state IN ('declined', 'withdrawn', 'withdraw_pending')),"
    " was_active INTEGER NOT NULL DEFAULT 0,"
    " at REAL NOT NULL,"
    " PRIMARY KEY (tenant, namespace_epoch, card_key))",
)


@dataclass(frozen=True)
class _NamespaceState:
    epoch: int
    pending: bool


@dataclass(frozen=True)
class _BoundRevoke:
    epoch: int
    action_id: str


_VERIFIED_CONSENT_LOCK = threading.Lock()
_VERIFIED_CONSENT_MAXSIZE = 32
_VERIFIED_CONSENT_WRITE_INODES: OrderedDict[tuple[str, int, int], tuple[int, int]] = OrderedDict()
_VERIFIED_CONSENT_READ_INODES: OrderedDict[tuple[str, int, int], tuple[int, int]] = OrderedDict()


def _consent_memo_get(
    memo: OrderedDict[tuple[str, int, int], tuple[int, int]], key: tuple[str, int, int]
) -> tuple[int, int] | None:
    with _VERIFIED_CONSENT_LOCK:
        value = memo.get(key)
        if value is not None:
            memo.move_to_end(key)
        return value


def _consent_memo_set(
    memo: OrderedDict[tuple[str, int, int], tuple[int, int]],
    key: tuple[str, int, int],
    versions: tuple[int, int],
) -> None:
    if versions[0] <= 0:
        return
    with _VERIFIED_CONSENT_LOCK:
        memo[key] = versions
        memo.move_to_end(key)
        while len(memo) > _VERIFIED_CONSENT_MAXSIZE:
            memo.popitem(last=False)


def _consent_memo_discard(key: tuple[str, int, int]) -> None:
    with _VERIFIED_CONSENT_LOCK:
        _VERIFIED_CONSENT_WRITE_INODES.pop(key, None)
        _VERIFIED_CONSENT_READ_INODES.pop(key, None)


class GuardConsentStore:
    """The queue and the sticky state. Every method opens one short connection.

    Same house rules as ``guard/outbox.py``: construction does no I/O, the
    directory is 0700 and the file (plus WAL sidecars) 0600 on creation/setup,
    and a file with an unknown schema generation -- or one that is not SQLite
    at all -- is refused as damaged rather than re-created.
    """

    def __init__(self, config_dir: Path | str) -> None:
        self._path = guard_consent_path(config_dir)

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.is_file()

    def _inode_key(self) -> tuple[tuple[str, int, int] | None, bool]:
        try:
            st = os.stat(self._path)
        except OSError:
            return None, False
        return (os.path.realpath(os.fspath(self._path)), st.st_dev, st.st_ino), st.st_size > 0

    def _restrict_permissions(self) -> None:
        os.chmod(self._path.parent, 0o700)
        for suffix in ("", "-wal", "-shm"):
            side = self._path.with_name(self._path.name + suffix) if suffix else self._path
            try:
                if side.exists():
                    os.chmod(side, 0o600)
            except OSError:
                pass

    def connect_readonly(self) -> sqlite3.Connection | None:
        """Read-only URI connection over an EXISTING current store, or ``None`` if absent.

        Skips DDL, ``chmod``, and WAL mode switches on already-current stores.
        Legacy pre-migration stores delegate once to :meth:`connect` so upgrade
        paths remain transparent; damaged or unknown-version files fail closed
        without mutating the database.
        """
        if not self.exists():
            return None
        inode_key, non_empty = self._inode_key()
        if inode_key is None:
            return None
        if not non_empty:
            _consent_memo_discard(inode_key)
            return self.connect()
        conn = sqlite3.connect(
            f"{self._path.absolute().as_uri()}?mode=ro",
            uri=True,
            timeout=_BUSY_TIMEOUT_S,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout = {int(_BUSY_TIMEOUT_S * 1000)}")
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA temp_store = MEMORY")
            try:
                user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
            except sqlite3.DatabaseError as exc:
                _consent_memo_discard(inode_key)
                raise GuardConsentRefused(
                    "consent_store_damaged", "the Guard consent store is not a database"
                ) from exc

            cached = _consent_memo_get(_VERIFIED_CONSENT_READ_INODES, inode_key)
            if cached == (schema_version, user_version) and schema_version > 0:
                return conn

            if user_version in (
                0,
                1,
                _NAMESPACE_SCHEMA_WITHOUT_BOUND_STOPS,
                _NAMESPACE_SCHEMA_WITHOUT_OPTIONAL,
            ):
                _consent_memo_discard(inode_key)
                conn.close()
                return self.connect()
            if user_version not in (GUARD_CONSENT_SCHEMA_VERSION, _NAMESPACE_SCHEMA_VERSION):
                _consent_memo_discard(inode_key)
                raise GuardConsentRefused(
                    "consent_store_damaged",
                    "the Guard consent store has an unknown schema generation; refusing it",
                )

            def needs_binding(table: str) -> bool:
                return not any(
                    r[1] == "account_binding" for r in conn.execute(f"PRAGMA table_info({table})")
                )

            if needs_binding("prompts") or (
                user_version == _NAMESPACE_SCHEMA_VERSION and needs_binding("guard_optional_cards")
            ):
                _consent_memo_discard(inode_key)
                conn.close()
                return self.connect()
            if schema_version > 0:
                _consent_memo_set(
                    _VERIFIED_CONSENT_READ_INODES, inode_key, (schema_version, user_version)
                )
        except BaseException:
            conn.close()
            raise
        return conn

    def connect(self) -> sqlite3.Connection:
        inode_key, non_empty = self._inode_key()
        if inode_key is not None and not non_empty:
            _consent_memo_discard(inode_key)
        if inode_key is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(self._path.parent, 0o700)
        existed = inode_key is not None and non_empty
        conn = sqlite3.connect(self._path, timeout=_BUSY_TIMEOUT_S, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout = {int(_BUSY_TIMEOUT_S * 1000)}")
            conn.execute("PRAGMA temp_store = MEMORY")
            try:
                conn.execute("PRAGMA synchronous = NORMAL")
            except sqlite3.DatabaseError as exc:
                if inode_key is not None:
                    _consent_memo_discard(inode_key)
                raise GuardConsentRefused(
                    "consent_store_damaged", "the Guard consent store is not a database"
                ) from exc
            if existed and inode_key is not None:
                cached = _consent_memo_get(_VERIFIED_CONSENT_WRITE_INODES, inode_key)
                if cached is not None:
                    try:
                        schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                        user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                    except sqlite3.DatabaseError as exc:
                        _consent_memo_discard(inode_key)
                        raise GuardConsentRefused(
                            "consent_store_damaged", "the Guard consent store is not a database"
                        ) from exc
                    if cached == (schema_version, user_version) and schema_version > 0:
                        return conn
                    _consent_memo_discard(inode_key)

            self._restrict_permissions()
            try:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
            except sqlite3.DatabaseError as exc:
                raise GuardConsentRefused(
                    "consent_store_damaged", "the Guard consent store is not a database"
                ) from exc

            # Both the pre-epoch and epoch schemas can hold old prompts. Leave
            # those NULL (quarantined); only a fresh status can re-offer one.
            def needs_binding(table: str) -> bool:
                return not any(
                    r[1] == "account_binding" for r in conn.execute(f"PRAGMA table_info({table})")
                )

            if (
                version
                in (
                    0,
                    1,
                    _NAMESPACE_SCHEMA_WITHOUT_BOUND_STOPS,
                    _NAMESPACE_SCHEMA_WITHOUT_OPTIONAL,
                )
                or (
                    version in (GUARD_CONSENT_SCHEMA_VERSION, _NAMESPACE_SCHEMA_VERSION)
                    and needs_binding("prompts")
                )
                or (version == _NAMESPACE_SCHEMA_VERSION and needs_binding("guard_optional_cards"))
            ):
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    # Re-read under the write lock: another lop process may have
                    # initialized or upgraded the file while we waited (L2b R2-1).
                    before = version = conn.execute("PRAGMA user_version").fetchone()[0]
                    if version == 0 and not existed:
                        for statement in _DDL:
                            conn.execute(statement)
                        version = GUARD_CONSENT_SCHEMA_VERSION
                    elif version == 1:
                        conn.execute("ALTER TABLE prompts ADD COLUMN claim TEXT")
                        version = GUARD_CONSENT_SCHEMA_VERSION
                    elif version == _NAMESPACE_SCHEMA_WITHOUT_BOUND_STOPS:
                        conn.execute(_BOUND_STOP_DDL)
                        for statement in _OPTIONAL_DDL:
                            conn.execute(statement)
                        version = _NAMESPACE_SCHEMA_VERSION
                    elif version == _NAMESPACE_SCHEMA_WITHOUT_OPTIONAL:
                        for statement in _OPTIONAL_DDL:
                            conn.execute(statement)
                        version = _NAMESPACE_SCHEMA_VERSION
                    if version in (
                        GUARD_CONSENT_SCHEMA_VERSION,
                        _NAMESPACE_SCHEMA_VERSION,
                    ) and needs_binding("prompts"):
                        conn.execute("ALTER TABLE prompts ADD COLUMN account_binding TEXT")
                    if version == _NAMESPACE_SCHEMA_VERSION and needs_binding(
                        "guard_optional_cards"
                    ):
                        conn.execute(
                            "ALTER TABLE guard_optional_cards ADD COLUMN account_binding TEXT"
                        )
                    if version != before:
                        conn.execute(f"PRAGMA user_version = {version}")
                    conn.execute("COMMIT")
                except sqlite3.DatabaseError as exc:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise GuardConsentRefused(
                        "consent_store_damaged",
                        "the Guard consent store could not be migrated",
                    ) from exc
            if version not in (GUARD_CONSENT_SCHEMA_VERSION, _NAMESPACE_SCHEMA_VERSION):
                raise GuardConsentRefused(
                    "consent_store_damaged",
                    "the Guard consent store has an unknown schema generation; refusing it",
                )
            wal_ok = False
            try:
                wal_row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
                wal_ok = wal_row is not None and str(wal_row[0]).lower() == "wal"
            except sqlite3.OperationalError:
                wal_ok = False
            self._restrict_permissions()
            verified_key, verified_non_empty = self._inode_key()
            if verified_key is not None and verified_non_empty:
                schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
                if schema_version > 0:
                    _consent_memo_set(
                        _VERIFIED_CONSENT_READ_INODES, verified_key, (schema_version, int(version))
                    )
                    if wal_ok:
                        _consent_memo_set(
                            _VERIFIED_CONSENT_WRITE_INODES,
                            verified_key,
                            (schema_version, int(version)),
                        )
        except BaseException:
            if inode_key is not None:
                _consent_memo_discard(inode_key)
            conn.close()
            raise
        return conn

    @staticmethod
    def _namespace(conn: sqlite3.Connection) -> _NamespaceState | None:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version == GUARD_CONSENT_SCHEMA_VERSION:
            return None
        if version != _NAMESPACE_SCHEMA_VERSION:
            # A schema transition between connect() and BEGIN is not legacy permission.
            raise GuardConsentRefused("consent_store_damaged", "unknown Guard namespace schema")
        row = conn.execute(
            "SELECT epoch, reset_pending FROM guard_namespace WHERE id = 1"
        ).fetchone()
        if row is None or type(row[0]) is not int or row[0] < 1 or row[1] not in (0, 1):
            # The first observation and namespace schema commit together. A
            # namespaced store without a valid row cannot use the legacy writers.
            raise GuardConsentRefused("consent_store_damaged", "invalid Guard namespace state")
        return _NamespaceState(row[0], bool(row[1]))

    def _has_namespace(self) -> bool:
        conn = self.connect_readonly()
        if conn is None:
            return False
        try:
            return self._namespace(conn) is not None
        finally:
            conn.close()


def _row(row: sqlite3.Row) -> PromptRow:
    return PromptRow(
        tenant=row["tenant"],
        collection_rev=int(row["collection_rev"]),
        revocation_gen=int(row["revocation_gen"]),
        org_display_name=row["org_display_name"],
        scopes=tuple(json.loads(row["scopes"])),
        asked_scopes=tuple(json.loads(row["asked_scopes"])),
        grant_scopes=tuple(json.loads(row["grant_scopes"])),
        terms_digest=row["terms_digest"],
        reason=row["reason"],
        created_at=float(row["created_at"]),
        state=row["state"],
        approval_id=row["approval_id"],
        mirror_seq=int(row["mirror_seq"]),
        claim=str(row["claim"] or ""),
        account_binding=row["account_binding"],
        namespace_epoch=row["namespace_epoch"] if "namespace_epoch" in row.keys() else None,
    )


# ---------------------------------------------------------------------------
# The transport (the Radient client methods, or a test double)
# ---------------------------------------------------------------------------


class GuardTransport(Protocol):
    """The three Guard calls. ``RadientClient`` implements them (``clients/radient.py``)."""

    def guard_status(
        self,
        tenant_id: str,
        *,
        install_id: str | None = None,
        offers: Sequence[str] | None = None,
    ) -> dict[str, Any]: ...

    def guard_grant(self, envelope: Mapping[str, Any]) -> dict[str, Any]: ...

    def guard_revoke(
        self, tenant_id: str, *, namespace_epoch: int | None = None
    ) -> dict[str, Any]: ...


def _call_guard_status(
    transport: GuardTransport,
    tenant_id: str,
    *,
    install_id: str | None = None,
    offers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Call ``transport.guard_status`` passing ``offers=`` when the transport supports it."""

    if offers:
        try:
            sig = inspect.signature(transport.guard_status)
            accepts_offers = "offers" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_offers = False
        if accepts_offers:
            return transport.guard_status(tenant_id, install_id=install_id, offers=offers)
    return transport.guard_status(tenant_id, install_id=install_id)


@dataclass(frozen=True)
class _AuthenticatedNamespaceStatus:
    """Internal input, only from a successful authenticated Team status read.

    Both status adapters carry the tenant and the login witness captured
    before client selection. A bare epoch is only for local reset exercises.
    """

    epoch: object = None
    origin: tuple[str, str] | None = None

    def current(self, root: Path) -> bool:
        if self.origin is None:
            return True
        tenant, binding = self.origin
        return binding == _prompt_account(root, tenant)


@dataclass(frozen=True)
class _NamespaceAdmission:
    """A status answer that may queue an offer, not authority to grant or send."""

    epoch: int
    store: Path


@dataclass(frozen=True)
class OfferOutcome:
    """``queued`` | ``duplicate`` | ``suppressed_sticky`` | ``suppressed_declined_scopes``
    | ``superseded_by_newer`` | ``already_consented`` | ``namespace_unavailable``."""

    status: str
    row: PromptRow | None = None


@dataclass(frozen=True)
class AcceptOutcome:
    """``granted`` | ``refused`` (not admitted, or another answer holds the row;
    nothing sent) | ``failed`` (sent, refused by the server or unreachable; the row
    stays pending) | ``revoked_first`` (a Console or local revoke won the race) |
    ``revoked`` (:meth:`GuardConsentHost.revoke` settled under its wire contract)."""

    status: str
    code: str = ""
    org_name: str | None = None


# ---------------------------------------------------------------------------
# The host engine
# ---------------------------------------------------------------------------


def signed_grant(
    key: Any,
    row: PromptRow,
    install_id: str,
    now: float,
    *,
    enroll: bool = False,
    optional: bool = False,
) -> dict[str, Any]:
    """Only add-one/remove-one signs an epoch. Preserve the original wire."""
    from local_operator.guard import install_key

    public = install_key.public_raw(key)
    payload: dict[str, Any] = {
        "tenant": row.tenant,
        "collection_rev": row.collection_rev,
        "revocation_gen": row.revocation_gen,
        "scopes": list(row.grant_scopes),
        "terms_digest": row.terms_digest,
        "install_id": install_id,
        "nonce": secrets.token_hex(16),
        "ts": int(now),
    }
    if optional:
        if (
            enroll
            or type(row.namespace_epoch) is not int
            or row.namespace_epoch < 1
            or row.reason != "optional"
        ):
            raise GuardConsentRefused("guard_offer_invalid", "invalid optional Guard grant")
        payload["namespace_epoch"] = row.namespace_epoch
    elif enroll:
        payload["enroll"] = {"public_key": _b64(public)}
    return {
        "payload": payload,
        "alg": "Ed25519",
        "key_id": hashlib.sha256(public).hexdigest()[:32],
        "signature": _b64(key.sign(SIGNING_DOMAIN + canonical_json(payload))),
    }


class GuardConsentHost:
    """Offer, decline, accept and revoke for one config root."""

    def __init__(
        self,
        config_dir: Path | str,
        *,
        transport: GuardTransport | Callable[[], GuardTransport | None] | None = None,
        key_store: Any = None,
        clock: Callable[[], float] = time.time,
        mirror: bool = True,
    ) -> None:
        # No I/O here: a host built for a non-Team account leaves no file.
        self._config_dir = Path(config_dir)
        self._store = GuardConsentStore(config_dir)
        self._transport = transport
        self._key_store = key_store
        self._clock = clock
        self._mirror_enabled = mirror

    @property
    def store(self) -> GuardConsentStore:
        return self._store

    # -- namespace recovery (§16′ 5(d)/(e); not connected to check_point) -----

    def _observe_namespace(
        self, status: _AuthenticatedNamespaceStatus | None
    ) -> _NamespaceAdmission | None:
        """Accept only a valid baseline/current epoch; a higher one must finish cleanup first."""

        if not isinstance(status, _AuthenticatedNamespaceStatus):
            return None
        epoch = status.epoch
        if type(epoch) is not int or not 1 <= epoch <= _SQLITE_MAX_INTEGER:
            return None  # Before even opening a store or reaching a reset dependency.
        try:
            conn = self._store.connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                # Mirror filing can hold this reservation past a login change.
                # The pre-GET witness, not a fresh login, must own the write.
                if not status.current(self._config_dir):
                    return None
                state = self._store._namespace(conn)
                if state is None:
                    # Keep the ordinary v1→v2 path and its legacy rows intact.
                    # A baseline does not prove which epoch an old row belongs to.
                    conn.execute(_NAMESPACE_DDL)
                    conn.execute(_BOUND_STOP_DDL)
                    for statement in _OPTIONAL_DDL:
                        conn.execute(statement)
                    conn.execute("ALTER TABLE prompts ADD COLUMN namespace_epoch INTEGER")
                    conn.execute(
                        "INSERT INTO guard_namespace (id, epoch, reset_pending) VALUES (1, ?, 0)",
                        (epoch,),
                    )
                    conn.execute(f"PRAGMA user_version = {_NAMESPACE_SCHEMA_VERSION}")
                elif epoch < state.epoch:
                    return None
                elif epoch > state.epoch:
                    conn.execute(
                        "UPDATE guard_namespace SET epoch = ?, reset_pending = 1 WHERE id = 1",
                        (epoch,),
                    )
                    state = _NamespaceState(epoch, True)
                # The pending marker MUST survive a crash independently of any
                # cleanup write, including writes to the consent database itself.
                conn.execute("COMMIT")
            finally:
                conn.close()
            if state is not None and state.pending and not self._reconcile_namespace(status):
                return None
        except Exception:  # noqa: BLE001 -- neither a partial reset nor a damaged store can admit
            logger.warning("guard namespace observation could not be applied")
            return None
        return _NamespaceAdmission(epoch, self._store.path)

    def _retire_agent_reports(self, tenant: str | None = None) -> None:
        # Under the base writer lock, before a fresh choice could be admitted.
        # Never let damage in this independent store prevent a base Stop.
        try:
            from local_operator.guard.work_friction_consent import purge

            purge(self._config_dir, tenant)
        except Exception:  # noqa: BLE001
            logger.warning("Guard could not retire local agent report receipts")

    def _reconcile_namespace(self, status: _AuthenticatedNamespaceStatus) -> bool:
        from local_operator.guard.producers import GuardProducers

        if not status.current(self._config_dir):
            return False

        # S-5 lock order: never acquire ``handoff_lock`` while holding a
        # ``consent.sqlite3`` write transaction. ``reset_pending = 1`` is
        # already durably committed, so no uploader or Finish can promote
        # records while we purge v2 state and bump work-scope policy_gen first.
        try:
            from local_operator.guard.v2_queue import GuardV2Queue
            from local_operator.guard.work_runtime import discard_all_buffers
            from local_operator.guard.work_scope import WorkScopeStore

            discard_all_buffers(self._config_dir)
            GuardV2Queue(self._config_dir).purge()
            WorkScopeStore(self._config_dir).bump_all_policy_gens()
        except ImportError:
            pass

        conn = self._store.connect()
        try:
            # Serialize reconciliation across processes without holding a lock
            # through any HTTP, key-store, or handoff-lock operation.
            conn.execute("BEGIN IMMEDIATE")
            state = self._store._namespace(conn)
            if state is None or state.epoch != status.epoch or not status.current(self._config_dir):
                return False
            if not state.pending:
                return True
            denied = self._retire_namespace_mirrors(conn)
            # A mirror lock can also block. Leave a committed reset pending
            # for a current observer rather than deleting a successor's rows.
            if not status.current(self._config_dir):
                return False
            self._retire_agent_reports()
            GuardProducers(self._config_dir, install_sinks=False).namespace_reset()
            for row in denied:
                if row.widening:
                    conn.executemany(
                        "INSERT OR IGNORE INTO declined_scopes VALUES (?, ?, ?)",
                        [(row.tenant, scope, self._clock()) for scope in row.asked_scopes],
                    )
                else:
                    conn.execute(
                        "INSERT OR IGNORE INTO sticky VALUES (?, ?, 'local', ?)",
                        (row.tenant, STICKY_DECLINED, self._clock()),
                    )
            conn.execute(
                "INSERT OR IGNORE INTO sticky (tenant, state, origin, at)"
                " SELECT tenant, ?, 'local', ? FROM consents WHERE state = 'revoke_pending'",
                (STICKY_REVOKED, self._clock()),
            )
            # Quarantine undelivered actions, not server receipts. Bound stops
            # also keep their original epoch in guard_pending_revokes, even
            # without a prior consent row. They cannot replay or be re-stamped.
            conn.execute(
                "UPDATE consents SET state = 'revoke_reset_unverified'"
                " WHERE state = 'revoke_pending'"
            )
            conn.execute("DELETE FROM consents WHERE state IN ('live', 'device_revoked')")
            conn.execute("DELETE FROM prompts")
            self._forget_optional(conn)
            conn.execute("DELETE FROM notices WHERE shown = 0 AND kind IN ('grant', 'widen')")
            conn.execute("DELETE FROM guard_optional_cards")
            conn.execute("DELETE FROM guard_active_grants")
            conn.execute("DELETE FROM guard_optional_declined")
            # Keep the install identity/key but forget its old server enrolment.
            conn.execute("UPDATE install SET enrolled = 0 WHERE id = 1")
            conn.execute("UPDATE guard_namespace SET reset_pending = 0 WHERE id = 1")
            conn.execute("COMMIT")
        finally:
            # Closing an unfinished SQLite transaction rolls it back. The prior
            # committed pending marker survives; the other files are idempotent.
            conn.close()
        return True

    def _retire_namespace_mirrors(self, conn: sqlite3.Connection) -> list[PromptRow]:
        from local_operator.guard import consent_op

        denied: list[PromptRow] = []
        for found in conn.execute("SELECT * FROM prompts WHERE approval_id != ''").fetchall():
            row = _row(found)
            if (
                consent_op.retire_mirror(self._config_dir, row, reset_pending=True)
                and row.state == PROMPT_PENDING
            ):
                # Desktop may already have accepted a human deny that has not
                # folded into SQLite. Do not lose that local decision on reset.
                denied.append(row)
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='guard_optional'").fetchone():
            for card in conn.execute(
                "SELECT tenant, approval_id FROM guard_optional WHERE approval_id != ''"
            ):
                consent_op.retire_optional_reset(
                    self._config_dir, card["tenant"], card["approval_id"]
                )
        return denied

    def _offer_for_namespace(
        self, admission: _NamespaceAdmission | None, offer: ConsentOffer
    ) -> OfferOutcome:
        if admission is None:
            return OfferOutcome("namespace_unavailable")
        return self.offer(offer, _namespace=admission)

    # -- reads -------------------------------------------------------------

    def _current(self, row: PromptRow | OptionalCardDescriptor) -> bool:
        return bool(row.account_binding) and row.account_binding == _prompt_account(
            self._config_dir, row.tenant
        )

    def pending(self) -> list[PromptRow]:
        conn = self._store.connect_readonly()
        if conn is None:
            return []
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is not None and state.pending:
                return []
            rows = conn.execute(
                "SELECT * FROM prompts WHERE state = ? ORDER BY created_at", (PROMPT_PENDING,)
            ).fetchall()
            return [row for row in map(_row, rows) if self._current(row)]
        finally:
            conn.close()

    def prompt(self, tenant: str, collection_rev: int) -> PromptRow | None:
        conn = self._store.connect_readonly()
        if conn is None:
            return None
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is not None and state.pending:
                return None
            found = conn.execute(
                "SELECT * FROM prompts WHERE tenant = ? AND collection_rev = ?",
                (tenant, collection_rev),
            ).fetchone()
            row = _row(found) if found is not None else None
            return row if row is not None and self._current(row) else None
        finally:
            conn.close()

    def sticky(self, tenant: str) -> str | None:
        return self._scalar("SELECT state FROM sticky WHERE tenant = ?", (tenant,))

    def declined_scopes(self, tenant: str) -> set[str]:
        return set(self._column("SELECT scope FROM declined_scopes WHERE tenant = ?", (tenant,)))

    def consent(self, tenant: str) -> dict[str, Any] | None:
        conn = self._store.connect_readonly()
        if conn is None:
            return None
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is not None and state.pending:
                return None
            found = conn.execute("SELECT * FROM consents WHERE tenant = ?", (tenant,)).fetchone()
            if found is None:
                return None
            return {
                "tenant": found["tenant"],
                "collection_rev": int(found["collection_rev"]),
                "scopes": json.loads(found["scopes"]),
                "state": found["state"],
            }
        finally:
            conn.close()

    def notices(self, *, unshown_only: bool = True) -> list[dict[str, Any]]:
        """The receipt notices (§5.7c / §15.4' C3) for a surface to render."""

        conn = self._store.connect_readonly()
        if conn is None:
            return []
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is not None and state.pending:
                return []
            sql = "SELECT * FROM notices" + (" WHERE shown = 0" if unshown_only else "")
            return [
                {
                    "id": r["id"],
                    "tenant": r["tenant"],
                    "kind": r["kind"],
                    "org_display_name": r["org_display_name"],
                    "scopes": json.loads(r["scopes"]),
                    "at": r["at"],
                }
                for r in conn.execute(sql + " ORDER BY id").fetchall()
            ]
        finally:
            conn.close()

    def observed_namespace_epoch(self) -> int | None:
        """The cleanly observed namespace epoch (>= 1), else ``None``."""

        conn = self._store.connect_readonly()
        if conn is None:
            return None
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is None or state.pending:
                return None
            return state.epoch
        finally:
            conn.close()

    def namespace_reset_pending(self) -> bool:
        """True iff a namespace reset was observed and cleanup has not finished."""

        conn = self._store.connect_readonly()
        if conn is None:
            return False
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            return state is not None and state.pending
        finally:
            conn.close()

    def live_consents(self) -> list[dict[str, Any]]:
        """Consents in state ``live`` ONLY, with the revision the member was shown.

        Slice L3's producers and C4 work-only runtime run only for these.
        ``revoke_pending`` is a STOPPED state (carried precondition N-3): the
        member already asked to stop, so nothing more may be collected or sent
        while the revoke is undelivered. ``revocation_gen`` and
        ``namespace_epoch`` come from the accepted prompt row -- the values the
        grant signed -- because the ``consents`` row does not carry them.

        When a namespace epoch is observed, ONLY consents granted in the current
        clean epoch are returned (legacy un-epoched consents and any consent
        while ``reset_pending`` is set are excluded).
        """

        conn = self._store.connect_readonly()
        if conn is None:
            return []
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is not None and state.pending:
                return []
            if state is None:
                rows = conn.execute(
                    "SELECT c.tenant, c.collection_rev, c.scopes, c.granted_at,"
                    " p.revocation_gen, NULL AS namespace_epoch"
                    " FROM consents c JOIN prompts p"
                    " ON p.tenant = c.tenant AND p.collection_rev = c.collection_rev"
                    " WHERE c.state = 'live' ORDER BY c.tenant"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT c.tenant, c.collection_rev, c.scopes, c.granted_at,"
                    " p.revocation_gen, p.namespace_epoch"
                    " FROM consents c JOIN prompts p"
                    " ON p.tenant = c.tenant AND p.collection_rev = c.collection_rev"
                    " WHERE c.state = 'live' AND p.namespace_epoch = ? ORDER BY c.tenant",
                    (state.epoch,),
                ).fetchall()
            return [
                {
                    "tenant": r["tenant"],
                    "collection_rev": int(r["collection_rev"]),
                    "revocation_gen": int(r["revocation_gen"]),
                    "scopes": tuple(json.loads(r["scopes"])),
                    "granted_at": float(r["granted_at"]),
                    "namespace_epoch": (
                        int(r["namespace_epoch"]) if r["namespace_epoch"] is not None else None
                    ),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def enrolled_install_id(self) -> str | None:
        """This install's id once the server has enrolled its key, else ``None``. No writes."""

        conn = self._store.connect_readonly()
        if conn is None:
            return None
        try:
            found = conn.execute("SELECT install_id, enrolled FROM install WHERE id = 1").fetchone()
        finally:
            conn.close()
        if found is None or not found["enrolled"]:
            return None
        return str(found["install_id"])

    def install_id(self) -> str | None:
        """This install's id whether or not its key is enrolled, else ``None``. No writes.

        Sent on ``GET /v1/guard/status`` (agent-server A2 review m1): the RFC
        defines a prompt per (account, tenant, install), and without it the
        server cannot tell a ``new_device`` (a second computer, or this one
        after its key was removed) from an account that already consented.
        ``None`` before the first accept ever created the row, which is the
        server's per-account answer -- the fail-safe A2 documents.
        """

        conn = self._store.connect_readonly()
        if conn is None:
            return None
        try:
            found = conn.execute("SELECT install_id FROM install WHERE id = 1").fetchone()
        finally:
            conn.close()
        return None if found is None else str(found["install_id"])

    @staticmethod
    def _forget_optional(conn: sqlite3.Connection, tenant: str | None = None) -> list[str]:
        """Remove the collection lease with the base stop, retire mirrors after commit."""
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='guard_optional'").fetchone():
            return []
        target = " WHERE tenant=?" if tenant is not None else ""
        args = (tenant,) if tenant is not None else ()
        ids = [
            row[0] for row in conn.execute("SELECT approval_id FROM guard_optional" + target, args)
        ]
        conn.execute("DELETE FROM guard_optional" + target, args)
        return ids

    def observe_device_revoked(self, *, namespace_epoch: int | None = None) -> None:
        """The server refused this install's key as ``guard_device_revoked``.

        A device revoke (Console "remove computer", agent-server A2
        ``POST /v1/guard/devices/{id}/revoke``) kills the signing key for every
        org at once, and A2 refuses an ``enroll`` of that key forever, on any
        install id. So, in one transaction: every ``live`` consent becomes
        ``device_revoked`` (a STOPPED state the producers never read, and NOT
        sticky -- the member did not say stop, so the server's ``new_device``
        offer may queue a fresh prompt), and ``install.enrolled`` drops to 0.
        Then the dead key is deleted from the key store.

        THIS NEVER MINTS A KEY. The only place a key is created stays
        ``_commit_claimed``, inside an accept the member admitted; with the
        old key gone and ``enrolled = 0`` that accept creates a new key and
        sends ``enroll`` for it. A key-store delete that fails is harmless:
        ``enrolled = 0`` makes the next accept re-send the old key, A2 refuses
        it again, and this runs again -- never a silent re-enrolment.
        """

        from local_operator.guard import install_key

        if not self._store.exists():
            return
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            state = self._store._namespace(conn)
            expected = None if namespace_epoch is None else _NamespaceState(namespace_epoch, False)
            if state != expected:
                return  # A legacy or stale-epoch reply cannot retire a key for this namespace.
            found = conn.execute("SELECT install_id FROM install WHERE id = 1").fetchone()
            conn.execute("UPDATE install SET enrolled = 0 WHERE id = 1")
            conn.execute("UPDATE consents SET state = 'device_revoked' WHERE state = 'live'")
            self._retire_agent_reports()
            mirrors = self._forget_optional(conn)
            if state is not None:
                conn.execute("DELETE FROM guard_optional_cards")
                conn.execute("DELETE FROM guard_active_grants")
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        for mirror in mirrors:
            self._withdraw_card(mirror)
        if found is None:
            return
        self._strip_all_local_work_safety(self._config_dir)
        store = self._key_store or install_key.default_store(self._config_dir)
        try:
            store.delete(str(found["install_id"]))
        except Exception:  # noqa: BLE001 -- see the docstring: the refusal repeats safely
            logger.info("guard could not delete a removed install key; it is unusable anyway")
        logger.info("guard install key was removed on the server; sharing stopped")

    def observe_console_revoke(self, tenant: str, *, namespace_epoch: int | None = None) -> None:
        """An ingest refusal said a revoke landed first (Console or another surface).

        Same transition as a stale-``revocation_gen`` grant refusal (§5.2.6):
        consent ``revoked``, sticky ``revoked`` (origin console), a calm notice.
        """

        if not self._store.exists():
            return
        conn = self._store.connect()
        try:
            found = conn.execute(
                "SELECT * FROM prompts WHERE tenant = ? ORDER BY collection_rev DESC", (tenant,)
            ).fetchone()
        finally:
            conn.close()
        if found is not None:
            row = _row(found)
            if namespace_epoch is not None and row.namespace_epoch != namespace_epoch:
                return
            self._observe_console_revoke(row)

    def mark_notice_shown(self, notice_id: int) -> None:
        self._exec("UPDATE notices SET shown = 1 WHERE id = ?", (notice_id,))

    def refusals(self) -> list[dict[str, Any]]:
        conn = self._store.connect_readonly()
        if conn is None:
            return []
        try:
            return [dict(r) for r in conn.execute("SELECT * FROM refusals ORDER BY id")]
        finally:
            conn.close()

    def _scalar(self, sql: str, args: tuple[Any, ...]) -> Any:
        conn = self._store.connect_readonly()
        if conn is None:
            return None
        try:
            found = conn.execute(sql, args).fetchone()
            return found[0] if found is not None else None
        finally:
            conn.close()

    def _column(self, sql: str, args: tuple[Any, ...]) -> list[Any]:
        conn = self._store.connect_readonly()
        if conn is None:
            return []
        try:
            return [r[0] for r in conn.execute(sql, args).fetchall()]
        finally:
            conn.close()

    def _exec(self, sql: str, args: tuple[Any, ...]) -> None:
        conn = self._store.connect()
        try:
            conn.execute(sql, args)
        finally:
            conn.close()

    # -- offer -------------------------------------------------------------

    def offer(
        self,
        offer: ConsentOffer,
        *,
        _namespace: _NamespaceAdmission | None = None,
        _binding: str | None = None,
    ) -> OfferOutcome:
        """Queue ``offer`` durably unless the member's sticky answer suppresses it.

        One transaction (§5.2.2): the sticky checks, the per-scope widening
        suppression (U10), superseding older revisions and the insert see one
        state. The desktop mirror is filed after commit; a mirror failure never
        loses the queue row.

        SAME-REV RE-OFFERS (review round 1, MAJOR-1). Only an IDENTICAL pending
        row (or one an accept is committing) is a duplicate. A row at the same
        ``collection_rev`` that was declined, accepted then revoked, or
        superseded is REPLACED once the sticky state has been lifted -- that is
        "Share again" (§5.2.6, §5.4/C10, §5.9 "re-grant at the same rev
        succeeds") -- and so is a pending row whose server-side immutables
        changed (a new ``revocation_gen`` or terms digest), which the member
        would otherwise sign stale and see fail forever. The replacement takes
        the next ``mirror_seq`` so its desktop card is a new request, and the
        old card is withdrawn.
        """

        from local_operator.guard import consent_op

        def plan(
            binding: str, denied: list[PromptRow]
        ) -> OfferOutcome | tuple[int, tuple[str, ...], tuple[str, ...]]:
            # Classify before touching a mirror. A replay must not withdraw
            # the current card, even if another offer would supersede it.
            sticky = conn.execute(
                "SELECT state FROM sticky WHERE tenant = ?", (offer.tenant,)
            ).fetchone()
            if sticky is not None or any(not row.widening for row in denied):
                # §5.2.6: a decline or revoke is sticky until the member opens it
                # again (``share_again``). Nothing is queued, badged or noticed.
                return OfferOutcome("suppressed_sticky")
            newer = conn.execute(
                "SELECT 1 FROM prompts WHERE tenant = ? AND collection_rev > ?",
                (offer.tenant, offer.collection_rev),
            ).fetchone()
            if newer is not None:
                return OfferOutcome("superseded_by_newer")
            found = conn.execute(
                "SELECT * FROM prompts WHERE tenant = ? AND collection_rev = ?",
                (offer.tenant, offer.collection_rev),
            ).fetchone()
            existing = None if found is None else _row(found)
            if existing is not None and existing.state == PROMPT_COMMITTING:
                # An admitted accept is mid-flight for this rev; never yank it.
                return OfferOutcome(
                    "duplicate", existing if existing.account_binding == binding else None
                )
            if offer.reason == "widened":
                declined = {
                    r[0]
                    for r in conn.execute(
                        "SELECT scope FROM declined_scopes WHERE tenant = ?", (offer.tenant,)
                    )
                }
                declined.update(scope for row in denied for scope in row.asked_scopes)
                asked = tuple(s for s in offer.added_scopes if s not in declined)
                if not asked:
                    # U10: every added scope was already declined with "Keep
                    # current". No row, no badge, no notice; sharing continues.
                    return OfferOutcome("suppressed_declined_scopes")
                grant = tuple(s for s in offer.scopes if s not in declined)
            else:
                asked = offer.scopes
                grant = offer.scopes
            live = conn.execute(
                "SELECT collection_rev, scopes FROM consents WHERE tenant = ? AND state = 'live'",
                (offer.tenant,),
            ).fetchone()
            if (
                live is not None
                and int(live["collection_rev"]) >= offer.collection_rev
                and set(grant) <= set(json.loads(live["scopes"]))
            ):
                return OfferOutcome("already_consented")
            mirror_seq = 0
            if existing is not None:
                candidate = {
                    **existing.immutable(),
                    "revocation_gen": offer.revocation_gen,
                    "org_display_name": offer.org_display_name,
                    "scopes": list(offer.scopes),
                    "asked_scopes": list(asked),
                    "grant_scopes": list(grant),
                    "terms_digest": offer.rendered_terms_digest,
                    "reason": offer.reason,
                }
                if (
                    existing.state == PROMPT_PENDING
                    and existing.account_binding == binding
                    and existing.namespace_epoch == (_namespace.epoch if _namespace else None)
                    and candidate == existing.immutable()
                ):
                    return OfferOutcome("duplicate", existing)
                mirror_seq = existing.mirror_seq + 1
            return mirror_seq, asked, grant

        now = self._clock()
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            binding = _prompt_account(self._config_dir, offer.tenant)
            if not binding or (_binding is not None and binding != _binding):
                return OfferOutcome("account_unavailable")
            state = self._store._namespace(conn)
            expected = None if _namespace is None else _NamespaceState(_namespace.epoch, False)
            wrong_store = _namespace is not None and _namespace.store != self._store.path
            if state != expected or wrong_store:
                # Comparison at insertion, not just at status receipt: a second
                # observer may have advanced the high-water in the meantime.
                return OfferOutcome("namespace_unavailable")
            mirrors = self._pending_mirrors(conn, tenant=offer.tenant)
            denied = [row for row in mirrors if consent_op.recorded_denial(self._config_dir, row)]
            result = plan(binding, denied)
            if not isinstance(result, OfferOutcome):
                # BEGIN IMMEDIATE is only a reservation: a desktop writer may
                # read the old row under its record lock. Finish all record
                # arbitration before the first SQLite write, never after it.
                for row in mirrors:
                    if row not in denied and consent_op.retire_mirror(self._config_dir, row):
                        denied.append(row)
                if denied:
                    # A winning refusal can suppress the offer or narrow it.
                    result = plan(binding, denied)
            for row in denied:
                self._record_decline(conn, row, "desktop", now)
            if mirrors and binding != _prompt_account(self._config_dir, offer.tenant):
                conn.execute("COMMIT")
                return OfferOutcome("account_unavailable")
            if isinstance(result, OfferOutcome):
                conn.execute("COMMIT")
                return result
            mirror_seq, asked, grant = result
            if mirror_seq:
                conn.execute(
                    "DELETE FROM prompts WHERE tenant = ? AND collection_rev = ?",
                    (offer.tenant, offer.collection_rev),
                )
            conn.execute(
                "UPDATE prompts SET state = ? WHERE tenant = ? AND state = ?",
                (PROMPT_SUPERSEDED, offer.tenant, PROMPT_PENDING),
            )
            conn.execute(
                "INSERT INTO prompts (tenant, collection_rev, revocation_gen, org_display_name,"
                " scopes, asked_scopes, grant_scopes, terms_digest, reason, created_at, state,"
                " mirror_seq, account_binding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    offer.tenant,
                    offer.collection_rev,
                    offer.revocation_gen,
                    offer.org_display_name,
                    json.dumps(list(offer.scopes)),
                    json.dumps(list(asked)),
                    json.dumps(list(grant)),
                    offer.rendered_terms_digest,
                    offer.reason,
                    now,
                    PROMPT_PENDING,
                    mirror_seq,
                    binding,
                ),
            )
            if _namespace is not None:
                conn.execute(
                    "UPDATE prompts SET namespace_epoch = ?"
                    " WHERE tenant = ? AND collection_rev = ?",
                    (_namespace.epoch, offer.tenant, offer.collection_rev),
                )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        row = self.prompt(offer.tenant, offer.collection_rev)
        if row is None or row.account_binding != binding:
            return OfferOutcome("account_unavailable")
        if _namespace is not None and row.namespace_epoch != _namespace.epoch:
            return OfferOutcome("namespace_unavailable")
        row = self._mirror(row) or row
        return OfferOutcome("queued", row)

    # -- decline / later ---------------------------------------------------

    def decline(
        self, tenant: str, collection_rev: int, *, surface: str, expected_digest: str | None = None
    ) -> PromptRow:
        """The member said no. Ordinary (the safe direction); sticky (§5.2.6, U10).

        A first-grant decline is sticky for the whole org and clears any
        per-scope rows (the org-level state supersedes them). A widening's
        "Keep current" records one ``declined_scopes`` row per asked scope and
        keeps sharing what was already consented. Nothing is sent.
        """

        now = self._clock()
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            found = conn.execute(
                "SELECT * FROM prompts WHERE tenant = ? AND collection_rev = ? AND state = ?",
                (tenant, collection_rev, PROMPT_PENDING),
            ).fetchone()
            if found is None:
                conn.execute("ROLLBACK")
                raise GuardConsentRefused(
                    "guard_prompt_not_pending", "this Guard prompt is not waiting for an answer"
                )
            row = _row(found)
            if not self._current(row) or (
                expected_digest is not None and row.digest != expected_digest
            ):
                raise GuardConsentRefused(
                    "guard_prompt_changed",
                    "this Guard prompt changed after it was shown; nothing was shared",
                )
            self._record_decline(conn, row, surface, now)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        self._settle_mirror(row)
        return row

    @staticmethod
    def _record_decline(conn: sqlite3.Connection, row: PromptRow, surface: str, now: float) -> None:
        if row.widening:
            conn.executemany(
                "INSERT OR IGNORE INTO declined_scopes (tenant, scope, at) VALUES (?, ?, ?)",
                [(row.tenant, scope, now) for scope in row.asked_scopes],
            )
        else:
            conn.execute("DELETE FROM declined_scopes WHERE tenant = ?", (row.tenant,))
            conn.execute(
                "INSERT OR REPLACE INTO sticky (tenant, state, origin, at) VALUES (?, ?, ?, ?)",
                (row.tenant, STICKY_DECLINED, "local", now),
            )
        conn.execute(
            "UPDATE prompts SET state = ?, decided_at = ?, decided_via = ?"
            " WHERE tenant = ? AND collection_rev = ?",
            (PROMPT_DECLINED, now, surface[:32], row.tenant, row.collection_rev),
        )

    def share_again(self, tenant: str) -> None:
        """Settings / ``/guard`` "Share again": lift the org-level sticky state.

        The next admission point then queues the server's prompt (§5.2.6).
        """

        self._exec("DELETE FROM sticky WHERE tenant = ?", (tenant,))
        self._exec("DELETE FROM declined_scopes WHERE tenant = ?", (tenant,))
        if self._store._has_namespace():
            self._exec("DELETE FROM guard_optional_declined WHERE tenant = ?", (tenant,))

    def share_more(self, tenant: str) -> None:
        """Settings / ``/guard`` "Share more": forget the per-scope widening declines."""

        self._exec("DELETE FROM declined_scopes WHERE tenant = ?", (tenant,))

    # -- accept ------------------------------------------------------------

    def accept(
        self,
        tenant: str,
        collection_rev: int,
        *,
        capability: bool,
        signature: bool | None,
        source: str,
        expected_digest: str | None = None,
        after_claim: Callable[[], None] | None = None,
    ) -> AcceptOutcome:
        """Grant exactly the queued row, iff the answer is ADMITTED.

        ``expected_digest`` is the :attr:`PromptRow.digest` of the row the
        person was SHOWN. When given, the claim refuses (``guard_prompt_changed``)
        unless the row it claims still has that digest, checked inside the same
        ``BEGIN IMMEDIATE`` as the claim, so a same-rev replace by ``offer()``
        between "rendered" and "claimed" cannot sign terms nobody saw (L2a
        review round 2, MINOR-R2-2). Every host surface passes it.

        ``capability`` and ``signature`` are the two facts the runtime and the
        desktop plane already compute; :func:`admit_increasing` is the policy.
        A refusal writes a typed host refusal row, leaves the prompt pending
        and sends NOTHING -- the install key is not even looked up.

        Both facts are CALLER-ASSERTED: this method trusts the surface that
        computed them (the attached host TUI, or :meth:`accept_signed` after
        ``verify_for_run``). Same-user code that imports this module and passes
        ``capability=True`` itself admits itself; that is RFC residual (i), and
        the ``guard-credential`` guardrail refuses the obvious model spelling of
        it (defence in depth only).

        The row is CLAIMED (``pending`` -> ``committing``) before anything is
        signed, so exactly one answer can send a grant for it.

        ``after_claim`` is a re-check a surface that holds its OWN decision record runs once
        the claim is won and before anything is signed (L2d security round 2, S-5). It exists
        because that record can change between the surface's verification and this claim, and
        the claim is what makes a deny elsewhere refuse (``require_deny_safe``): only a check
        made AFTER the claim is ordered against a deny that passed before it. It raises
        :class:`GuardConsentRefused` to refuse; the claim is then handed back and nothing is
        sent. Any other error hands the claim back too (never a row stuck ``committing``).
        """

        from local_operator.harness.approval import admit_increasing

        if not admit_increasing(capability=capability, signature=signature):
            self._record_refusal(tenant, collection_rev, source, "guard_answer_not_admitted")
            return AcceptOutcome("refused", "guard_answer_not_admitted")
        row = self._claim(tenant, collection_rev, expected_digest)
        if row is None:
            return AcceptOutcome("refused", "guard_prompt_not_pending")
        if set(row.grant_scopes) & UNMEASURED_SCOPES:
            # A row queued before this build refused these scopes (C1): never
            # sign it; the member is asked again once the scope is offerable.
            self._release(row)
            return AcceptOutcome("refused", "guard_scope_unavailable")
        if after_claim is not None:
            try:
                after_claim()
            except BaseException:
                self._release(row)
                raise
        return self._commit(row, source=source)

    def _claim(
        self, tenant: str, collection_rev: int, expected_digest: str | None = None
    ) -> PromptRow | None:
        """Move ONE pending row to ``committing`` under a fresh claim token.

        The token (``prompts.claim``) is what the post-send step settles on: a
        claim the lease released and another answer re-claimed is no longer
        "mine", so a late grant can neither settle nor revoke it by mistake
        (L2a security round 2, S-6).
        """

        if not self._store.exists():
            return None
        token = secrets.token_hex(16)
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            state = self._store._namespace(conn)
            if state is not None and state.pending:
                return None
            pending = conn.execute(
                "SELECT * FROM prompts WHERE tenant = ? AND collection_rev = ? AND state = ?",
                (tenant, collection_rev, PROMPT_PENDING),
            ).fetchone()
            if pending is None:
                return None
            pending_row = _row(pending)
            if not self._current(pending_row):
                return None
            # An un-epoched legacy row cannot be claimed once a namespace epoch
            # is observed, and an epoch-bound row must match the current clean epoch.
            if state is None:
                if pending_row.namespace_epoch is not None:
                    return None
            elif pending_row.namespace_epoch != state.epoch:
                return None
            if expected_digest is not None and pending_row.digest != expected_digest:
                conn.execute("ROLLBACK")
                raise GuardConsentRefused(
                    "guard_prompt_changed",
                    "this Guard prompt changed after it was shown; nothing was shared",
                )
            claimed = conn.execute(
                "UPDATE prompts SET state = ?, decided_at = ?, claim = ? WHERE tenant = ? AND"
                " collection_rev = ? AND state = ?",
                (PROMPT_COMMITTING, self._clock(), token, tenant, collection_rev, PROMPT_PENDING),
            ).rowcount
            found = conn.execute(
                "SELECT * FROM prompts WHERE tenant = ? AND collection_rev = ?",
                (tenant, collection_rev),
            ).fetchone()
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return _row(found) if claimed == 1 and found is not None else None

    def _release(self, row: PromptRow) -> None:
        """Hand a failed claim back to ``pending``; a revoke that superseded it wins."""

        self._exec(
            "UPDATE prompts SET state = ?, decided_at = NULL, claim = NULL WHERE tenant = ? AND"
            " collection_rev = ? AND state = ? AND claim IS ?",
            (PROMPT_PENDING, row.tenant, row.collection_rev, PROMPT_COMMITTING, row.claim or None),
        )

    def _release_stale_claims(self) -> None:
        """A claim older than :data:`CLAIM_LEASE_S` is a crashed commit."""

        self._exec(
            "UPDATE prompts SET state = ?, decided_at = NULL, claim = NULL"
            " WHERE state = ? AND decided_at < ?",
            (PROMPT_PENDING, PROMPT_COMMITTING, self._clock() - CLAIM_LEASE_S),
        )

    def accept_signed(
        self, approval_id: str, expected: Mapping[str, Any], *, source: str = "desktop"
    ) -> AcceptOutcome:
        """The desktop typed op's apply: the card was signed through ``/approve-operation``.

        ``verify_for_run`` re-derives the record digest and re-verifies the
        operator signature against this machine's anchor; only a record that
        holds becomes ``signature=True``. A denied, unsigned or tampered card
        raises its own refusal and nothing is sent.

        ``source`` is the surface that relayed the member's yes (``desktop``, or ``mobile`` for
        the phone relay's Guard twin, which has the host sign): it is stored as the prompt's
        ``decided_via`` so every surface says where the answer came from. It never changes the
        admission, which is the verified signature alone.
        """

        from local_operator.network import approvals as A

        if self.namespace_reset_pending():
            return AcceptOutcome("refused", _NAMESPACE_WRITER_UNAVAILABLE)
        verified = A.verify_for_run(approval_id, root=self._config_dir)
        payload = (verified.get("what") or {}).get("guard_consent") or {}
        tenant = str(payload.get("tenant") or "")
        rev = payload.get("collection_rev")
        if payload.get("version") == 2:
            from . import consent_op
            from .optional_consent import OptionalConsent

            opt = OptionalConsent(self)
            shown = opt.settings(tenant).prompt
            if (
                source != "desktop"
                or not shown
                or shown.approval_id != approval_id
                or payload != consent_op._payload(shown)
                or expected.get("prompt_digest") != shown.digest
            ):
                return AcceptOutcome("refused", "guard_prompt_changed")
            return opt.answer(shown, yes=True, capability=False, signature=True, source=source)
        row = self.prompt(tenant, rev) if isinstance(rev, int) else None
        if (
            row is None
            or row.digest != payload.get("prompt_digest")
            or expected.get("prompt_digest") != row.digest
            or row.approval_id != approval_id
        ):
            raise GuardConsentRefused(
                "guard_prompt_changed",
                "this Guard card no longer matches the queued prompt; nothing was shared",
            )
        observed = self.observed_namespace_epoch()
        if observed is not None and row.namespace_epoch != observed:
            return AcceptOutcome("refused", _NAMESPACE_WRITER_UNAVAILABLE)
        if row.state == PROMPT_ACCEPTED:
            return AcceptOutcome("granted")
        return self.accept(
            tenant,
            row.collection_rev,
            capability=False,
            signature=True,
            source=source,
            expected_digest=row.digest,
            after_claim=lambda: self._require_card_not_denied(approval_id),
        )

    def _require_card_not_denied(self, approval_id: str) -> None:
        """Refuse a signed accept whose card was denied after ``verify_for_run`` read it.

        S-5, the residual S-1 left on the desktop plane: ``verify_for_run`` reads the card
        long before the claim, and a deny that lands in between sees the prompt still
        ``pending`` (so ``require_deny_safe`` lets it through) and writes ``denied``; the claim
        then succeeded and a grant was sent beside a "denied" card. Re-reading the card UNDER
        ITS RECORD LOCK after the claim orders this against that deny: a deny that already
        wrote is seen here, and one that has not yet checked the queue now sees ``committing``
        and refuses. Either way the card and the consent cannot disagree.
        """

        from local_operator.network import approvals as A

        with A._record_lock(approval_id, self._config_dir):
            state = A._load_raw(approval_id, self._config_dir).get("state")
        if state == A.STATE_DENIED:
            raise GuardConsentRefused(
                "approval_decision_conflict",
                "this Guard request was declined while it was being answered; "
                "nothing was shared",
            )

    def _record_refusal(self, tenant: str, rev: int, source: str, code: str) -> None:
        if not self._store.exists():
            # A refusal for a prompt that was never queued has nothing to annotate,
            # and must not create a store for a non-Team install.
            return
        self._exec(
            "INSERT INTO refusals (tenant, collection_rev, source, code, at)"
            " VALUES (?, ?, ?, ?, ?)",
            (tenant[:128], int(rev), source[:32], code, self._clock()),
        )

    def _install(self) -> tuple[str, bool]:
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            found = conn.execute("SELECT install_id, enrolled FROM install WHERE id = 1").fetchone()
            if found is None:
                install_id = uuid.uuid4().hex
                conn.execute(
                    "INSERT INTO install (id, install_id, enrolled) VALUES (1, ?, 0)",
                    (install_id,),
                )
                conn.execute("COMMIT")
                return install_id, False
            conn.execute("COMMIT")
            return found["install_id"], bool(found["enrolled"])
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _resolve_transport(self) -> GuardTransport | None:
        transport = self._transport
        if callable(transport) and not hasattr(transport, "guard_grant"):
            transport = transport()
        return transport  # type: ignore[return-value]

    def _commit(self, row: PromptRow, *, source: str) -> AcceptOutcome:
        """Enrol (lazily) + grant in ONE signed request (§5.2.5). Host-only.

        ``row`` is already claimed (``committing``); every outcome that
        recorded nothing hands the claim back.
        """

        try:
            outcome = self._commit_claimed(row, source=source)
        except BaseException:
            self._release(row)
            raise
        if outcome.status == "failed":
            # Nothing was recorded; the row is answerable again (unless a revoke
            # superseded the claim meanwhile -- ``_release`` keeps that).
            self._release(row)
        return outcome

    def _matches_row_namespace(self, row: PromptRow) -> bool:
        if not self._store.exists():
            return False
        conn = self._store.connect()
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            expected = (
                None if row.namespace_epoch is None else _NamespaceState(row.namespace_epoch, False)
            )
            return state == expected
        finally:
            conn.close()

    def _commit_claimed(self, row: PromptRow, *, source: str) -> AcceptOutcome:
        from local_operator.guard import install_key

        if not self._matches_row_namespace(row):
            return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
        transport = self._resolve_transport()
        if transport is None or not self._current(row):
            return AcceptOutcome("failed", "guard_signed_out")
        install_id, enrolled = self._install()
        store = self._key_store or install_key.default_store(self._config_dir)
        # THE ONLY PLACE A GUARD KEY IS CREATED: after admission, for a row the
        # member was shown (module docstring of install_key).
        try:
            key, created = install_key.get_or_create(
                store, install_id, lock_path=install_key.lock_file(self._config_dir)
            )
        except install_key.GuardKeyStoreError:
            # Nothing was sent; the row goes back to pending for the next answer.
            return AcceptOutcome("failed", "guard_key_store_unavailable")
        if not self._current(row):
            return AcceptOutcome("failed", "guard_signed_out")
        envelope = signed_grant(key, row, install_id, self._clock(), enroll=created or not enrolled)
        if not self._current(row):
            return AcceptOutcome("failed", "guard_signed_out")
        if not self._matches_row_namespace(row):
            return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
        try:
            transport.guard_grant(envelope)
        except Exception as exc:  # noqa: BLE001 -- classified; the row stays pending
            if not self._matches_row_namespace(row):
                return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
            code = str(getattr(exc, "code", "") or "guard_grant_failed")
            if code == "guard_device_revoked":
                # This key was removed on the server (A2 review m2): retire it.
                # The row goes back to pending, so the member's NEXT answer --
                # a fresh, admitted accept -- mints and enrols a new key. It is
                # deliberately not retried here with a new key: the member
                # answered under a computer that has since been removed.
                self.observe_device_revoked(namespace_epoch=row.namespace_epoch)
                logger.info("guard consent grant refused: this computer was removed")
                return AcceptOutcome("failed", code)
            if code in _STALE_REVOCATION_CODES:
                # §5.2.5/§5.2.6: a revoke landed first. Revocation wins. When it
                # was THIS install's own revoke (sticky ``revoked`` already set
                # while the grant was in flight) it is not relabelled Console.
                if self.sticky(row.tenant) == STICKY_REVOKED:
                    self._exec(
                        "UPDATE prompts SET state = ? WHERE tenant = ? AND collection_rev = ?"
                        " AND state = ? AND claim IS ?",
                        (
                            PROMPT_SUPERSEDED,
                            row.tenant,
                            row.collection_rev,
                            PROMPT_COMMITTING,
                            row.claim or None,
                        ),
                    )
                else:
                    self._observe_console_revoke(row)
                return AcceptOutcome("revoked_first", code)
            if getattr(exc, "status_code", None) == 403 and code in (
                "org_mfa_enrollment_required",
                "org_mfa_reauth_required",
            ):
                from local_operator.providers.oauth.callback_server import (
                    extract_org_mfa_org_name,
                )

                return AcceptOutcome(
                    "failed",
                    code,
                    org_name=extract_org_mfa_org_name(getattr(exc, "details", None)),
                )
            logger.info("guard consent grant failed (%s)", code)
            return AcceptOutcome("failed", code)
        now = self._clock()
        revoked_meanwhile = False
        settled_elsewhere = False
        notice_revoke = True
        expected_ns = (
            None if row.namespace_epoch is None else _NamespaceState(row.namespace_epoch, False)
        )
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if self._store._namespace(conn) != expected_ns:
                # A legacy or stale-epoch response racing a reset must not
                # recreate a consent, mark enrolment, or schedule a revoke.
                conn.close()
                return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
            # The server enrolled this key whatever happens next.
            conn.execute("UPDATE install SET enrolled = 1 WHERE id = 1")
            current = conn.execute(
                "SELECT state, claim FROM prompts WHERE tenant = ? AND collection_rev = ?",
                (row.tenant, row.collection_rev),
            ).fetchone()
            sticky = conn.execute(
                "SELECT state, at FROM sticky WHERE tenant = ?", (row.tenant,)
            ).fetchone()
            mine = (
                current is not None
                and current["state"] == PROMPT_COMMITTING
                and (current["claim"] or "") == row.claim
            )
            # Security round 1, S-1: a revoke that arrived while the grant was in
            # flight superseded the claim and set sticky ``revoked``. Revoke wins
            # (§5.4, §5.7d): the consent is recorded ``revoke_pending`` -- never
            # ``live`` -- the sticky state stays, and the revoke is re-sent below
            # because the first one may have reached the server before this grant.
            # L2a review round 2, MINOR-R2-1: ANY sticky state counts, not only
            # ``revoked`` -- an org-level "Don't share" on a newer row that landed
            # while this grant was in flight is the member's later answer, and
            # writing ``live`` (then deleting the sticky row) would erase it.
            # L2a security round 2, S-6: a row that is no longer under THIS
            # claim, with no sticky state and not superseded, was released by the
            # lease and answered (or is answerable) again -- another answer, not
            # a revoke. It is settled below without a revoke the member never gave.
            # L2b security round 2, S-9: a row DECLINED while this grant was in
            # flight (a lease-released widening answered "Keep current", which
            # writes ``declined_scopes`` and no sticky row) is also the member's
            # later answer. The server now holds scopes they declined, so it
            # takes the revoke-wins arm: share less than asked, never more, and
            # the revoke receipt tells them it stopped.
            revoked_meanwhile = (
                sticky is not None
                or current is None
                or current["state"] in (PROMPT_SUPERSEDED, PROMPT_DECLINED)
            )
            settled_elsewhere = not revoked_meanwhile and not mine
            if revoked_meanwhile and sticky is not None:
                # One revoke receipt per stop (L2a QA Q5): the member's own
                # revoke already wrote one if it reached the server.
                notice_revoke = (
                    conn.execute(
                        "SELECT 1 FROM notices WHERE tenant = ? AND kind = 'revoke' AND at >= ?",
                        (row.tenant, float(sticky["at"])),
                    ).fetchone()
                    is None
                )
            if settled_elsewhere:
                assert current is not None
                if current["state"] == PROMPT_PENDING:
                    # Released by the lease and not yet re-answered: this grant
                    # IS the member's answer and the server recorded it.
                    conn.execute(
                        "UPDATE prompts SET state = ?, claim = ? WHERE tenant = ?"
                        " AND collection_rev = ? AND state = ?",
                        (
                            PROMPT_COMMITTING,
                            row.claim,
                            row.tenant,
                            row.collection_rev,
                            PROMPT_PENDING,
                        ),
                    )
                    settled_elsewhere = False
                else:
                    # Accepted, or committing under another answer's claim:
                    # that answer records the outcome; nothing to undo here.
                    conn.execute("COMMIT")
            bound_revoke: _BoundRevoke | None = None
            if revoked_meanwhile:
                if row.namespace_epoch is not None:
                    bound_revoke = self._bind_revoke(conn, row.tenant, row.namespace_epoch)
                conn.execute(
                    "INSERT OR REPLACE INTO consents (tenant, collection_rev, scopes, granted_at,"
                    " state) VALUES (?, ?, ?, ?, 'revoke_pending')",
                    (row.tenant, row.collection_rev, json.dumps(list(row.grant_scopes)), now),
                )
                conn.execute(
                    "UPDATE prompts SET state = ? WHERE tenant = ? AND collection_rev = ?"
                    " AND state = ? AND claim IS ?",
                    (
                        PROMPT_SUPERSEDED,
                        row.tenant,
                        row.collection_rev,
                        PROMPT_COMMITTING,
                        row.claim or None,
                    ),
                )
                conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            conn.close()
            raise
        if settled_elsewhere:
            conn.close()
            return AcceptOutcome("granted")
        if revoked_meanwhile:
            conn.close()
            self._settle_mirror(row)
            self._send_revoke(
                row.tenant, row.org_display_name, now, notice=notice_revoke, bound=bound_revoke
            )
            return AcceptOutcome("revoked_first", "guard_revoked_locally")
        try:
            conn.execute(
                "UPDATE prompts SET state = ?, decided_at = ?, decided_via = ?, claim = NULL"
                " WHERE tenant = ? AND collection_rev = ? AND claim IS ?",
                (
                    PROMPT_ACCEPTED,
                    now,
                    source[:32],
                    row.tenant,
                    row.collection_rev,
                    row.claim or None,
                ),
            )
            conn.execute(
                "INSERT OR REPLACE INTO consents (tenant, collection_rev, scopes, granted_at,"
                " state) VALUES (?, ?, ?, ?, 'live')",
                (row.tenant, row.collection_rev, json.dumps(list(row.grant_scopes)), now),
            )
            # No ``DELETE FROM sticky`` here (L2b review round 2, R2-4): any sticky
            # row sends this grant down the revoke-wins arm above, so none can
            # exist on the success path.
            # The receipt notice (§5.7c, §15.4' C3): first grant vs widening.
            conn.execute(
                "INSERT INTO notices (tenant, kind, org_display_name, scopes, at)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    row.tenant,
                    "widen" if row.widening else "grant",
                    row.org_display_name,
                    json.dumps(list(row.asked_scopes)),
                    now,
                ),
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        if source != "desktop":
            self._settle_mirror(row)
        if row.namespace_epoch is not None and "trace_detail" in row.grant_scopes:
            from .optional_consent import OptionalConsent

            OptionalConsent(self).refresh(
                row.tenant, row.org_display_name, account_binding=row.account_binding
            )
        return AcceptOutcome("granted")

    # -- revoke ------------------------------------------------------------

    def revoke(self, tenant: str, *, _retry: bool = False) -> AcceptOutcome:
        """Stop sharing with ``tenant`` from this install. Always allowed (§5.4).

        Local state first, so a failed call can never leave this install
        sharing: the consent is marked revoked and the tenant sticky before the
        JWT-only revoke is sent. A failure leaves ``revoke_pending`` for the
        next admission point to retry.

        A row an accept is still committing is superseded too, so the grant's
        post-send step sees the revoke and keeps it (security round 1, S-1).
        """

        now = self._clock()
        name = self._revoke_name(tenant)
        bound = None
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            namespace = self._store._namespace(conn)
            if _retry and namespace is not None:
                # A legacy retry may have read its work just before cutover.
                return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
            if namespace is not None and not namespace.pending:
                bound = self._bind_revoke(conn, tenant, namespace.epoch)
            conn.execute(
                "UPDATE consents SET state = 'revoke_pending' WHERE tenant = ?"
                " AND state != 'revoke_reset_unverified'",
                (tenant,),
            )
            conn.execute("DELETE FROM declined_scopes WHERE tenant = ?", (tenant,))
            conn.execute(
                "INSERT OR REPLACE INTO sticky (tenant, state, origin, at) VALUES (?, ?, ?, ?)",
                (tenant, STICKY_REVOKED, "local", now),
            )
            conn.execute(
                "UPDATE prompts SET state = ? WHERE tenant = ? AND state IN (?, ?)",
                (PROMPT_SUPERSEDED, tenant, PROMPT_PENDING, PROMPT_COMMITTING),
            )
            mirrors = self._forget_optional(conn, tenant)
            if namespace is not None:
                conn.execute("DELETE FROM guard_optional_cards WHERE tenant = ?", (tenant,))
                conn.execute("DELETE FROM guard_active_grants WHERE tenant = ?", (tenant,))
            self._retire_agent_reports(tenant)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        for mirror in mirrors:
            self._withdraw_card(mirror)
        self._withdraw_superseded_mirrors(tenant, None)
        try:
            from local_operator.guard.v2_queue import GuardV2Queue
            from local_operator.guard.work_runtime import discard_buffers_for_org
            from local_operator.guard.work_scope import handoff_lock

            v2_queue = GuardV2Queue(self._config_dir)
            if v2_queue.exists():
                with handoff_lock(self._config_dir):
                    v2_queue.purge_tenant(tenant)
                    discard_buffers_for_org(self._config_dir, "", tenant)
            else:
                discard_buffers_for_org(self._config_dir, "", tenant)
        except Exception:  # noqa: BLE001 -- local consent revoke is already committed
            pass
        if namespace is not None and bound is None:
            return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
        return self._send_revoke(tenant, name, now, bound=bound)

    def _revoke_name(self, tenant: str) -> str:
        return (
            self._scalar(
                "SELECT org_display_name FROM prompts WHERE tenant = ?"
                " ORDER BY collection_rev DESC",
                (tenant,),
            )
            or tenant
        )

    @staticmethod
    def _bind_revoke(conn: sqlite3.Connection, tenant: str, epoch: int) -> _BoundRevoke | None:
        prior = conn.execute(
            "SELECT epoch, action_id FROM guard_pending_revokes WHERE tenant = ?", (tenant,)
        ).fetchone()
        if prior is not None:
            return _BoundRevoke(*prior) if prior["epoch"] == epoch else None
        if (
            conn.execute(
                "SELECT 1 FROM consents WHERE tenant = ?"
                " AND state IN ('revoke_pending', 'revoke_reset_unverified')",
                (tenant,),
            ).fetchone()
            is not None
        ):
            return None  # An existing, unbound action is not evidence of this epoch.
        # Commit the action with the local stop before even resolving credentials.
        # Its ID prevents a delayed ACK from settling another stop in the same epoch.
        bound = _BoundRevoke(epoch, secrets.token_hex(16))
        conn.execute(
            "INSERT INTO guard_pending_revokes (tenant, epoch, action_id) VALUES (?, ?, ?)",
            (tenant, bound.epoch, bound.action_id),
        )
        return bound

    def _can_send_revoke(self, tenant: str, bound: _BoundRevoke | None) -> bool:
        conn = self._store.connect()
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if bound is None:
                return state is None
            return (
                state == _NamespaceState(bound.epoch, False)
                and conn.execute(
                    "SELECT 1 FROM guard_pending_revokes WHERE tenant = ? AND epoch = ?"
                    " AND action_id = ?",
                    (tenant, bound.epoch, bound.action_id),
                ).fetchone()
                is not None
            )
        finally:
            conn.close()

    def _send_revoke(
        self,
        tenant: str,
        name: str,
        now: float,
        *,
        notice: bool = True,
        bound: _BoundRevoke | None = None,
    ) -> AcceptOutcome:
        """JWT-only stop. Only this action's committed echo can settle a bound stop.

        ``notice=False`` is the legacy post-grant re-send of a revoke the member
        already has a receipt for (L2a QA Q5: one stop, one receipt).
        """

        if not self._can_send_revoke(tenant, bound):
            return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
        try:
            transport = self._resolve_transport()
            if transport is None:
                return AcceptOutcome("failed", "guard_signed_out")
            # Credential resolution may block across a reset. The wire fence
            # covers the remaining race after this check, not a legacy request.
            if not self._can_send_revoke(tenant, bound):
                return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
            if bound is None:
                transport.guard_revoke(tenant)
            else:
                result = transport.guard_revoke(tenant, namespace_epoch=bound.epoch)
                echo = result.get("namespace_epoch") if isinstance(result, Mapping) else None
                if type(echo) is not int or echo != bound.epoch:
                    return AcceptOutcome("failed", "guard_revoke_unconfirmed")
        except Exception as exc:  # noqa: BLE001 -- stays revoke_pending, retried later
            return AcceptOutcome("failed", str(getattr(exc, "code", "") or "guard_revoke_failed"))
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            state = self._store._namespace(conn)
            if bound is None:
                # A headerless reply cannot prove a stop in an observed namespace.
                if state is not None:
                    return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
            elif (
                state != _NamespaceState(bound.epoch, False)
                or conn.execute(
                    "DELETE FROM guard_pending_revokes WHERE tenant = ? AND epoch = ?"
                    " AND action_id = ?",
                    (tenant, bound.epoch, bound.action_id),
                ).rowcount
                != 1
            ):
                # Consumption and the notice commit together. Concurrent retries
                # and stale ACKs cannot double-receipt or settle a different action.
                return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
            conn.execute(
                "UPDATE consents SET state = 'revoked'"
                " WHERE tenant = ? AND state = 'revoke_pending'",
                (tenant,),
            )
            if notice:
                conn.execute(
                    "INSERT INTO notices (tenant, kind, org_display_name, scopes, at)"
                    " VALUES (?, 'revoke', ?, '[]', ?)",
                    (tenant, name, now),
                )
            conn.execute("COMMIT")
        finally:
            conn.close()
        return AcceptOutcome("revoked")

    def _observe_console_revoke(self, row: PromptRow) -> None:
        now = self._clock()
        expected_ns = (
            None if row.namespace_epoch is None else _NamespaceState(row.namespace_epoch, False)
        )
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if self._store._namespace(conn) != expected_ns:
                return  # An old or stale-epoch reply must not create stop history or a receipt.
            conn.execute("UPDATE consents SET state = 'revoked' WHERE tenant = ?", (row.tenant,))
            self._retire_agent_reports(row.tenant)
            mirrors = self._forget_optional(conn, row.tenant)
            conn.execute("DELETE FROM declined_scopes WHERE tenant = ?", (row.tenant,))
            conn.execute(
                "INSERT OR REPLACE INTO sticky (tenant, state, origin, at) VALUES (?, ?, ?, ?)",
                (row.tenant, STICKY_REVOKED, "console", now),
            )
            conn.execute(
                "UPDATE prompts SET state = ? WHERE tenant = ? AND state IN (?, ?)",
                (PROMPT_SUPERSEDED, row.tenant, PROMPT_PENDING, PROMPT_COMMITTING),
            )
            conn.execute(
                "INSERT INTO notices (tenant, kind, org_display_name, scopes, at)"
                " VALUES (?, 'console_revoke', ?, '[]', ?)",
                (row.tenant, row.org_display_name, now),
            )
            if expected_ns is not None:
                conn.execute("DELETE FROM guard_optional_cards WHERE tenant = ?", (row.tenant,))
                conn.execute("DELETE FROM guard_active_grants WHERE tenant = ?", (row.tenant,))
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        for mirror in mirrors:
            self._withdraw_card(mirror)
        self._settle_mirror(row)
        self._strip_local_work_safety(self._config_dir, row.tenant)

    def retry_pending_revokes(self) -> None:
        """Re-send revokes and optional withdrawals a previous call could not deliver."""

        if not self._store.exists():
            return
        try:
            conn = self._store.connect()
            try:
                conn.execute("BEGIN")
                state = self._store._namespace(conn)
                work: list[tuple[str, _BoundRevoke | None]]
                if state is None:
                    rows = conn.execute(
                        "SELECT tenant FROM consents WHERE state = 'revoke_pending'"
                    )
                    work = [(r[0], None) for r in rows]
                elif state.pending:
                    return
                else:
                    rows = conn.execute(
                        "SELECT tenant, epoch, action_id FROM guard_pending_revokes"
                        " WHERE epoch = ?",
                        (state.epoch,),
                    )
                    work = [(r[0], _BoundRevoke(r[1], r[2])) for r in rows]
            finally:
                conn.close()
        except Exception:  # noqa: BLE001 -- a boundary may be offline or the store unavailable
            logger.debug("guard revoke retry could not read pending actions")
            return
        for tenant, bound in work:
            try:
                if bound is None:
                    self.revoke(tenant, _retry=True)
                else:
                    self._send_revoke(tenant, self._revoke_name(tenant), self._clock(), bound=bound)
            except Exception:  # noqa: BLE001
                logger.debug("guard revoke retry failed")
        self.retry_pending_optional_withdrawals()

    # -- optional capabilities (C4 RFC 433f0efb §2: work_safety_signals) ------

    @staticmethod
    def _load_scopes_json(raw: Any) -> tuple[str, ...]:
        """Parse a stored JSON scope array, raising ``consent_store_damaged`` on corruption."""

        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise GuardConsentRefused(
                "consent_store_damaged",
                "the Guard consent store contains corrupt scope data",
            ) from exc
        if not isinstance(parsed, list) or any(not isinstance(s, str) for s in parsed):
            raise GuardConsentRefused(
                "consent_store_damaged",
                "the Guard consent store contains corrupt scope data",
            )
        return tuple(parsed)

    @classmethod
    def _optional_card_from_row(cls, row: sqlite3.Row) -> OptionalCardDescriptor:
        return OptionalCardDescriptor(
            card_key=str(row["card_key"]),
            account_binding=row["account_binding"],
            kind=str(row["kind"]),
            item=str(row["item"]),
            tenant=str(row["tenant"]),
            collection_rev=int(row["collection_rev"]),
            revocation_gen=int(row["revocation_gen"]),
            scopes=cls._load_scopes_json(row["scopes"]),
            rendered_terms_digest=str(row["rendered_terms_digest"]),
            era=str(row["era"] or ""),
            base_gen=int(row["base_gen"] or 0),
            namespace_epoch=int(row["namespace_epoch"]),
        )

    @classmethod
    def _held_local_scopes(
        cls,
        conn: sqlite3.Connection,
        tenant: str,
        epoch: int,
        *,
        require_live: bool = True,
    ) -> tuple[set[str], bool]:
        """Return ``(held_scopes, has_base_row)`` from local ``consents`` + active grants."""

        base = conn.execute(
            "SELECT scopes, state FROM consents WHERE tenant = ?", (tenant,)
        ).fetchone()
        if base is None:
            return set(), False
        if require_live and base["state"] != "live":
            return set(), False
        held = set(cls._load_scopes_json(base["scopes"]))
        # Include other locally held optional scopes so an add-one or remove-only
        # check stays accurate alongside peer optional capabilities.
        for grow in conn.execute(
            "SELECT grant_key FROM guard_active_grants" " WHERE tenant = ? AND namespace_epoch = ?",
            (tenant, epoch),
        ).fetchall():
            opt_scope = _OPTIONAL_GRANT_KEY_TO_SCOPE.get(str(grow["grant_key"]))
            if opt_scope is not None:
                held.add(opt_scope)
        return held, True

    @classmethod
    def _validate_optional_offer_against_local(
        cls,
        conn: sqlite3.Connection,
        tenant: str,
        epoch: int,
        card: OptionalCardDescriptor,
    ) -> bool:
        """Enforce strict add-one delta + canonical digest against local held scopes (S-2)."""

        held, has_live = cls._held_local_scopes(conn, tenant, epoch, require_live=True)
        if not has_live or "trace_detail" not in held:
            return False
        if not card.era or card.base_gen < 1:
            return False
        expected_scopes = tuple(sorted((held - {card.item}) | {card.item}))
        if card.scopes != expected_scopes:
            return False
        if card.item == SCOPE_WORK_SAFETY:
            expected_digest = optional_terms_digest_work_safety(
                card.tenant, card.collection_rev, card.scopes, card.base_gen, card.era
            )
            if card.rendered_terms_digest != expected_digest:
                return False
        return True

    @classmethod
    def _validate_optional_withdrawal_against_local(
        cls,
        conn: sqlite3.Connection,
        tenant: str,
        epoch: int,
        card: OptionalCardDescriptor,
        *,
        had_active_grant: bool,
    ) -> bool:
        """Enforce strict remove-only subset + non-forged digest on withdrawal (S-2)."""

        if not card.era or card.item in card.scopes:
            return False
        held, has_base = cls._held_local_scopes(conn, tenant, epoch, require_live=False)
        if not has_base:
            return False
        allowed_remaining = held - {card.item}
        if not set(card.scopes) <= allowed_remaining:
            return False
        # Never sign any stored base-prompt TermsDigest through the withdrawal path.
        prompt_digests = {
            str(r[0])
            for r in conn.execute(
                "SELECT terms_digest FROM prompts WHERE tenant = ?", (tenant,)
            ).fetchall()
        }
        if card.rendered_terms_digest in prompt_digests:
            return False
        # Unconditionally reject canonical base TermsDigest and team-attribution
        # offer digests even for an unseen bumped collection_rev (S-10).
        forbidden_digests: set[str] = {
            base_terms_digest_v1(card.tenant, card.collection_rev, card.scopes)
        }
        if SCOPE_TEAM_ATTRIBUTION in card.scopes:
            without_ta = [s for s in card.scopes if s != SCOPE_TEAM_ATTRIBUTION]
            if without_ta:
                forbidden_digests.add(
                    base_terms_digest_v1(card.tenant, card.collection_rev, without_ta)
                )
            if card.base_gen >= 1:
                forbidden_digests.add(
                    team_attribution_terms_digest_v2(
                        card.tenant, card.collection_rev, card.scopes, card.base_gen, card.era
                    )
                )
        if card.rendered_terms_digest in forbidden_digests:
            return False
        if card.item == SCOPE_WORK_SAFETY:
            offer_like = optional_terms_digest_work_safety(
                card.tenant,
                card.collection_rev,
                sorted(set(card.scopes) | {card.item}),
                max(card.base_gen, 1),
                card.era,
            )
            if card.rendered_terms_digest == offer_like:
                return False
            if had_active_grant:
                expected_withdraw = optional_withdraw_digest_work_safety(
                    card.tenant, card.collection_rev, card.era
                )
                if card.rendered_terms_digest != expected_withdraw:
                    return False
        return True

    @staticmethod
    def _strip_local_work_safety(config_dir: Path, tenant: str) -> None:
        """Immediately strip queued ``work_safety_v1`` and clear in-memory trackers (S-5 safe)."""

        try:
            from local_operator.guard.v2_queue import GuardV2Queue
            from local_operator.guard.work_runtime import (
                discard_approval_trackers_for_org,
            )
            from local_operator.guard.work_scope import handoff_lock

            v2_queue = GuardV2Queue(config_dir)
            if v2_queue.exists():
                with handoff_lock(config_dir):
                    try:
                        v2_queue.strip_work_safety_for_tenant(tenant)
                    finally:
                        # A failed write can be why evidence is still in RAM.
                        # Another SQLite failure must not skip its withdrawal.
                        discard_approval_trackers_for_org(config_dir, tenant)
            else:
                discard_approval_trackers_for_org(config_dir, tenant)
        except Exception:  # noqa: BLE001 -- local consent update is already committed
            logger.debug("could not strip local work_safety state for %s", tenant, exc_info=True)

    @staticmethod
    def _strip_all_local_work_safety(config_dir: Path) -> None:
        """Strip queued ``work_safety_v1`` and clear trackers for every tenant (device revoke)."""

        try:
            from local_operator.guard.v2_queue import GuardV2Queue
            from local_operator.guard.work_runtime import discard_all_approval_trackers
            from local_operator.guard.work_scope import handoff_lock

            v2_queue = GuardV2Queue(config_dir)
            if v2_queue.exists():
                with handoff_lock(config_dir):
                    try:
                        v2_queue.strip_all_work_safety()
                    finally:
                        discard_all_approval_trackers(config_dir)
            else:
                discard_all_approval_trackers(config_dir)
        except Exception:  # noqa: BLE001 -- local consent update is already committed
            logger.debug("could not strip all local work_safety state", exc_info=True)

    @staticmethod
    def _typed_binding(conn: sqlite3.Connection, tenant: str) -> bool:
        return bool(
            conn.execute("SELECT 1 FROM sqlite_master WHERE name='guard_optional'").fetchone()
            and conn.execute("SELECT 1 FROM guard_optional WHERE tenant=?", (tenant,)).fetchone()
        )

    def sync_optional_status(
        self,
        tenant: str,
        answer: Mapping[str, Any],
        *,
        namespace_epoch: int,
        _binding: str | None = None,
    ) -> None:
        """Persist independently keyed optional offers, withdrawals, and active grants."""

        if type(namespace_epoch) is not int or namespace_epoch < 1:
            return
        if not isinstance(answer, Mapping):
            return
        now = self._clock()
        parsed_cards: list[OptionalCardDescriptor] = []
        raw_offers = answer.get("offers")
        if isinstance(raw_offers, Mapping) and OFFER_WORK_SAFETY_V1 in raw_offers:
            try:
                parsed_cards.append(
                    OptionalCardDescriptor.from_wire(
                        raw_offers[OFFER_WORK_SAFETY_V1],
                        card_key=OFFER_WORK_SAFETY_V1,
                        kind="offer",
                        expected_tenant=tenant,
                        expected_item=SCOPE_WORK_SAFETY,
                        namespace_epoch=namespace_epoch,
                    )
                )
            except GuardConsentRefused:
                logger.info("guard status carried an invalid optional work_safety offer")

        raw_withdrawals = answer.get("withdrawals")
        if isinstance(raw_withdrawals, Mapping) and OFFER_WORK_SAFETY_V1 in raw_withdrawals:
            try:
                parsed_cards.append(
                    OptionalCardDescriptor.from_wire(
                        raw_withdrawals[OFFER_WORK_SAFETY_V1],
                        card_key=OFFER_WORK_SAFETY_V1,
                        kind="withdrawal",
                        expected_tenant=tenant,
                        expected_item=SCOPE_WORK_SAFETY,
                        namespace_epoch=namespace_epoch,
                    )
                )
            except GuardConsentRefused:
                logger.info("guard status carried an invalid optional work_safety withdrawal")

        parsed_grants: dict[str, str] = {}
        raw_grants = answer.get("active_grants")
        if isinstance(raw_grants, Mapping):
            for grant_key in (OFFER_WORK_SAFETY_V1, SCOPE_ADVISORY_PROCESSOR):
                entry = raw_grants.get(grant_key)
                if isinstance(entry, Mapping):
                    gen = entry.get("grant_gen")
                    if type(gen) is str and _OPTIONAL_GRANT_GEN_RE.fullmatch(gen) is not None:
                        parsed_grants[grant_key] = gen

        has_safety_withdrawal = any(
            c.card_key == OFFER_WORK_SAFETY_V1 and c.kind == "withdrawal" for c in parsed_cards
        )
        known_status = answer.get("status") in (
            "sharing",
            "consent_required",
            "org_off",
            "entitlement_lapsed",
            "membership_ended",
        )

        lost_or_rotated_safety = False
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            state = self._store._namespace(conn)
            if state != _NamespaceState(namespace_epoch, False):
                conn.execute("ROLLBACK")
                return
            binding = _prompt_account(self._config_dir, tenant)
            if _binding is not None and binding != _binding:
                return
            if self._typed_binding(conn, tenant):
                # Never recreate a parallel safety ledger from a late legacy read.
                return
            declined_row = conn.execute(
                "SELECT state, was_active FROM guard_optional_declined"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                (tenant, namespace_epoch, OFFER_WORK_SAFETY_V1),
            ).fetchone()
            local_declined_state = str(declined_row["state"]) if declined_row is not None else ""

            # Fence (S-3 / BLOCKER-1): while a local withdrawal is pending or completed,
            # NEVER allow status sync to re-activate guard_work_safety_v1 locally.
            if local_declined_state in ("withdraw_pending", "withdrawn"):
                if local_declined_state == "withdraw_pending":
                    if OFFER_WORK_SAFETY_V1 in parsed_grants:
                        # Remember that server still sees an active grant for digest check.
                        conn.execute(
                            "UPDATE guard_optional_declined SET was_active = 1"
                            " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                            (tenant, namespace_epoch, OFFER_WORK_SAFETY_V1),
                        )
                    elif known_status and has_safety_withdrawal:
                        # Server transitioned the grant from active to retired (e.g.
                        # org_off, entitlement_lapsed, rev bump, or era change): clear
                        # stale was_active so the retired withdrawal digest succeeds (S-9).
                        conn.execute(
                            "UPDATE guard_optional_declined SET was_active = 0"
                            " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                            (tenant, namespace_epoch, OFFER_WORK_SAFETY_V1),
                        )
                    elif known_status and not has_safety_withdrawal:
                        # Server confirms neither active grant nor withdrawal card remains.
                        conn.execute(
                            "UPDATE guard_optional_declined"
                            " SET state = 'withdrawn', was_active = 0, at = ?"
                            " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                            (now, tenant, namespace_epoch, OFFER_WORK_SAFETY_V1),
                        )
                parsed_grants.pop(OFFER_WORK_SAFETY_V1, None)

            prior_row = conn.execute(
                "SELECT grant_gen FROM guard_active_grants"
                " WHERE tenant = ? AND namespace_epoch = ? AND grant_key = ?",
                (tenant, namespace_epoch, OFFER_WORK_SAFETY_V1),
            ).fetchone()
            prior_gen = str(prior_row["grant_gen"]) if prior_row is not None else None
            new_gen = parsed_grants.get(OFFER_WORK_SAFETY_V1)
            if prior_gen is not None and prior_gen != new_gen:
                lost_or_rotated_safety = True

            conn.execute(
                "DELETE FROM guard_optional_cards WHERE tenant = ? AND namespace_epoch = ?",
                (tenant, namespace_epoch),
            )
            for card in parsed_cards:
                conn.execute(
                    "INSERT OR REPLACE INTO guard_optional_cards"
                    " (tenant, namespace_epoch, card_key, kind, item, collection_rev,"
                    " revocation_gen, scopes, rendered_terms_digest, era, base_gen,"
                    " updated_at, account_binding)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        card.tenant,
                        namespace_epoch,
                        card.card_key,
                        card.kind,
                        card.item,
                        card.collection_rev,
                        card.revocation_gen,
                        json.dumps(list(card.scopes)),
                        card.rendered_terms_digest,
                        card.era,
                        card.base_gen,
                        now,
                        binding if card.kind == "offer" else None,
                    ),
                )
            conn.execute(
                "DELETE FROM guard_active_grants WHERE tenant = ? AND namespace_epoch = ?",
                (tenant, namespace_epoch),
            )
            for grant_key, grant_gen in parsed_grants.items():
                conn.execute(
                    "INSERT OR REPLACE INTO guard_active_grants"
                    " (tenant, namespace_epoch, grant_key, grant_gen, updated_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (tenant, namespace_epoch, grant_key, grant_gen, now),
                )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        if lost_or_rotated_safety:
            self._strip_local_work_safety(self._config_dir, tenant)

    def optional_offer(
        self, tenant: str, card_key: str = OFFER_WORK_SAFETY_V1
    ) -> OptionalCardDescriptor | None:
        """Return a pending optional offer card for ``tenant``, respecting local decline/stop."""

        conn = self._store.connect_readonly()
        if conn is None:
            return None
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is None or state.pending:
                return None
            # An optional card requires live base consent with trace_detail.
            base = conn.execute(
                "SELECT scopes, state FROM consents WHERE tenant = ?", (tenant,)
            ).fetchone()
            if base is None or base["state"] != "live":
                return None
            if "trace_detail" not in set(self._load_scopes_json(base["scopes"])):
                return None
            # Already actively held -> no offer card needed.
            active = conn.execute(
                "SELECT 1 FROM guard_active_grants"
                " WHERE tenant = ? AND namespace_epoch = ? AND grant_key = ?",
                (tenant, state.epoch, card_key),
            ).fetchone()
            if active is not None:
                return None
            found = conn.execute(
                "SELECT * FROM guard_optional_cards"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ? AND kind = 'offer'",
                (tenant, state.epoch, card_key),
            ).fetchone()
            if found is None:
                return None
            card = self._optional_card_from_row(found)
            if not self._current(card):
                return None
            if not self._validate_optional_offer_against_local(conn, tenant, state.epoch, card):
                return None
            declined = conn.execute(
                "SELECT era, terms_digest, state FROM guard_optional_declined"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                (tenant, state.epoch, card_key),
            ).fetchone()
            if declined is not None:
                if declined["state"] in ("withdrawn", "withdraw_pending"):
                    return None
                if (
                    str(declined["era"] or "") == card.era
                    and str(declined["terms_digest"] or "") == card.rendered_terms_digest
                ):
                    return None
            return card
        finally:
            conn.close()

    def optional_withdrawal(
        self, tenant: str, card_key: str = OFFER_WORK_SAFETY_V1
    ) -> OptionalCardDescriptor | None:
        """Return a standalone optional withdrawal descriptor (available even when paused/off)."""

        conn = self._store.connect_readonly()
        if conn is None:
            return None
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is None or state.pending:
                return None
            found = conn.execute(
                "SELECT * FROM guard_optional_cards"
                " WHERE tenant = ? AND namespace_epoch = ?"
                " AND card_key = ? AND kind = 'withdrawal'",
                (tenant, state.epoch, card_key),
            ).fetchone()
            return self._optional_card_from_row(found) if found is not None else None
        finally:
            conn.close()

    def optional_withdraw_pending(self, tenant: str, card_key: str = OFFER_WORK_SAFETY_V1) -> bool:
        """True when a local optional withdrawal is committed and awaiting server delivery."""

        conn = self._store.connect_readonly()
        if conn is None:
            return False
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is None or state.pending:
                return False
            row = conn.execute(
                "SELECT state FROM guard_optional_declined"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                (tenant, state.epoch, card_key),
            ).fetchone()
            return row is not None and str(row["state"]) == "withdraw_pending"
        finally:
            conn.close()

    def active_optional_grant(
        self,
        tenant: str,
        card_key: str = OFFER_WORK_SAFETY_V1,
        *,
        namespace_epoch: int | None = None,
    ) -> str | None:
        """Return the live 32-hex ``grant_gen`` witness for ``(tenant, card_key)``, or ``None``."""

        conn = self._store.connect_readonly()
        if conn is None:
            return None
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is None or state.pending:
                return None
            if namespace_epoch is not None and state.epoch != namespace_epoch:
                return None
            base = conn.execute(
                "SELECT scopes, state FROM consents WHERE tenant = ?", (tenant,)
            ).fetchone()
            if base is None or base["state"] != "live":
                return None
            if "trace_detail" not in set(self._load_scopes_json(base["scopes"])):
                return None
            declined = conn.execute(
                "SELECT state FROM guard_optional_declined"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                (tenant, state.epoch, card_key),
            ).fetchone()
            if declined is not None and str(declined["state"]) in (
                "withdraw_pending",
                "withdrawn",
            ):
                return None
            row = conn.execute(
                "SELECT grant_gen FROM guard_active_grants"
                " WHERE tenant = ? AND namespace_epoch = ? AND grant_key = ?",
                (tenant, state.epoch, card_key),
            ).fetchone()
            if row is None:
                return None
            gen = str(row["grant_gen"] or "")
            return gen if _OPTIONAL_GRANT_GEN_RE.fullmatch(gen) is not None else None
        finally:
            conn.close()

    def decline_optional(
        self,
        tenant: str,
        card_key: str = OFFER_WORK_SAFETY_V1,
        *,
        expected_digest: str | None = None,
    ) -> bool:
        """Member chose ``Keep current settings`` on an optional card (safe, no network)."""

        if not self._store.exists():
            return False
        now = self._clock()
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            state = self._store._namespace(conn)
            if state is None or state.pending:
                conn.execute("ROLLBACK")
                return False
            # Never downgrade an in-flight or completed withdrawal to a soft decline.
            existing = conn.execute(
                "SELECT state FROM guard_optional_declined"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                (tenant, state.epoch, card_key),
            ).fetchone()
            if existing is not None and str(existing["state"]) in (
                "withdraw_pending",
                "withdrawn",
            ):
                conn.execute("COMMIT")
                return True
            found = conn.execute(
                "SELECT * FROM guard_optional_cards"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ? AND kind = 'offer'",
                (tenant, state.epoch, card_key),
            ).fetchone()
            if found is not None or expected_digest is not None:
                if found is None:
                    return False
                card = self._optional_card_from_row(found)
                if not self._current(card) or (
                    expected_digest is not None and expected_digest != card.local_digest
                ):
                    return False
            era = str(found["era"] or "") if found is not None else ""
            terms = str(found["rendered_terms_digest"] or "") if found is not None else ""
            conn.execute(
                "INSERT OR REPLACE INTO guard_optional_declined"
                " (tenant, namespace_epoch, card_key, era, terms_digest, state, was_active, at)"
                " VALUES (?, ?, ?, ?, ?, 'declined', 0, ?)",
                (tenant, state.epoch, card_key, era, terms, now),
            )
            conn.execute("COMMIT")
            return True
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def optional_recovery_binding(self, tenant: str, account_id: str) -> str | None:
        """Snapshot the uploader destination *before* selecting its bearer."""
        return _prompt_account(self._config_dir, tenant, account_id=account_id)

    def refresh_optional_status(
        self,
        tenant: str,
        *,
        transport: GuardTransport | None = None,
        binding: str | None = None,
    ) -> bool:
        """Refetch ``GET /v1/guard/status?offers=...`` and sync optional cards/grants."""

        # A caller-supplied client must bring its original witness. Sampling
        # here would pair a previous login's bearer with today's membership.
        if transport is None:
            binding = _prompt_account(self._config_dir, tenant)
        if not binding or binding != _prompt_account(self._config_dir, tenant):
            return False
        client = transport or self._resolve_transport()
        if client is None:
            return False
        install_id = self.install_id() if self._store.exists() else None
        try:
            answer = _call_guard_status(
                client,
                tenant,
                install_id=install_id,
                offers=SUPPORTED_OPTIONAL_OFFERS if install_id else None,
            )
        except Exception:  # noqa: BLE001 -- best-effort status refresh
            return False
        if not isinstance(answer, Mapping):
            return False
        raw_epoch = answer.get("namespace_epoch")
        # Even observing a higher epoch can retire live consent and pending
        # stops. Discard the entire answer if the login moved during the GET.
        if raw_epoch is None or binding != _prompt_account(self._config_dir, tenant):
            return False
        admission = self._observe_namespace(
            _AuthenticatedNamespaceStatus(raw_epoch, (tenant, binding))
        )
        if admission is None:
            return False
        if _prompt_account(self._config_dir, tenant) != binding:
            return False
        self.sync_optional_status(tenant, answer, namespace_epoch=admission.epoch, _binding=binding)
        return True

    def invalidate_stale_optional_grant(
        self,
        tenant: str,
        *,
        rejected_grant_gens: Iterable[str] = (),
        transport: GuardTransport,
        binding: str | None,
        card_key: str = OFFER_WORK_SAFETY_V1,
    ) -> bool:
        """Strip a rejected witness (S-6); stop this flush if its login changed."""

        if not binding:
            return False
        refreshed = self.refresh_optional_status(tenant, transport=transport, binding=binding)
        rejected = {str(g) for g in rejected_grant_gens if isinstance(g, str) and g}
        if self._store.exists():
            conn = self._store.connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                # A stale login is not a transient refresh failure: never
                # apply the offline invalidation fallback to its successor.
                if binding != _prompt_account(self._config_dir, tenant):
                    return False
                state = self._store._namespace(conn)
                if state is not None and not state.pending:
                    row = conn.execute(
                        "SELECT grant_gen FROM guard_active_grants"
                        " WHERE tenant = ? AND namespace_epoch = ? AND grant_key = ?",
                        (tenant, state.epoch, card_key),
                    ).fetchone()
                    live_gen = str(row["grant_gen"]) if row is not None else None
                    if not refreshed or (live_gen is not None and live_gen in rejected):
                        conn.execute(
                            "DELETE FROM guard_active_grants"
                            " WHERE tenant = ? AND namespace_epoch = ? AND grant_key = ?",
                            (tenant, state.epoch, card_key),
                        )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        if binding != _prompt_account(self._config_dir, tenant):
            return False
        self._strip_local_work_safety(self._config_dir, tenant)
        return True

    def accept_optional(
        self,
        tenant: str,
        item: str,
        *,
        capability: bool,
        signature: bool | None,
        source: str,
        expected_digest: str | None = None,
    ) -> AcceptOutcome:
        """Sign and send an add-one optional grant (e.g. ``work_safety_signals``).

        Enforces :func:`admit_increasing` (host/operator only, never model-driven),
        strict add-one scope delta + canonical digest (S-2), revoke-wins
        concurrency fencing (S-7), and clean ``namespace_epoch`` (NO ``enroll``),
        then refetches ``GET /v1/guard/status`` so the live ``grant_gen`` witness
        and withdrawal descriptor land immediately.
        """

        from local_operator.guard import install_key
        from local_operator.harness.approval import admit_increasing

        card_key = _OPTIONAL_ITEM_TO_KEY.get(item)
        if card_key is None:
            return AcceptOutcome("refused", "guard_optional_item_unsupported")
        if not admit_increasing(capability=capability, signature=signature):
            self._record_refusal(tenant, 0, source, "guard_answer_not_admitted")
            return AcceptOutcome("refused", "guard_answer_not_admitted")

        # Validate offer atomically against local held scopes & digest BEFORE signing (S-2).
        started_at = self._clock()
        card: OptionalCardDescriptor | None = None
        if not self._store.exists():
            return AcceptOutcome("refused", "guard_optional_offer_unavailable")
        conn = self._store.connect()
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state is None or state.pending:
                return AcceptOutcome("refused", "guard_optional_offer_unavailable")
            found = conn.execute(
                "SELECT * FROM guard_optional_cards"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ? AND kind = 'offer'",
                (tenant, state.epoch, card_key),
            ).fetchone()
            if found is None:
                return AcceptOutcome("refused", "guard_optional_offer_unavailable")
            candidate = self._optional_card_from_row(found)
            if not self._current(candidate):
                return AcceptOutcome("refused", "guard_optional_offer_unavailable")
            if not self._validate_optional_offer_against_local(
                conn, tenant, state.epoch, candidate
            ):
                return AcceptOutcome("refused", "guard_optional_scope_mismatch")
            declined = conn.execute(
                "SELECT era, terms_digest, state FROM guard_optional_declined"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                (tenant, state.epoch, card_key),
            ).fetchone()
            if declined is not None and str(declined["state"]) in (
                "withdraw_pending",
                "withdrawn",
            ):
                return AcceptOutcome("refused", "guard_optional_offer_unavailable")
            if (
                declined is not None
                and str(declined["era"] or "") == candidate.era
                and str(declined["terms_digest"] or "") == candidate.rendered_terms_digest
            ):
                return AcceptOutcome("refused", "guard_optional_offer_unavailable")
            card = candidate
        finally:
            conn.close()

        if card is None or card.namespace_epoch is None:
            return AcceptOutcome("refused", "guard_optional_offer_unavailable")
        if expected_digest is not None and expected_digest not in (
            card.rendered_terms_digest,
            card.local_digest,
        ):
            raise GuardConsentRefused(
                "guard_prompt_changed",
                "this Guard safety card changed after it was shown; nothing was shared",
            )
        install_id = self.enrolled_install_id()
        if not install_id:
            return AcceptOutcome("failed", "guard_install_not_enrolled")
        transport = self._resolve_transport()
        if transport is None or not self._current(card):
            return AcceptOutcome("failed", "guard_signed_out")
        store = self._key_store or install_key.default_store(self._config_dir)
        try:
            key = install_key.load(store, install_id)
        except install_key.GuardKeyStoreError:
            return AcceptOutcome("failed", "guard_key_store_unavailable")
        if key is None:
            return AcceptOutcome("failed", "guard_key_store_unavailable")

        public = install_key.public_raw(key)
        payload: dict[str, Any] = {
            "tenant": card.tenant,
            "collection_rev": card.collection_rev,
            "revocation_gen": card.revocation_gen,
            "namespace_epoch": card.namespace_epoch,
            "scopes": list(card.scopes),
            "terms_digest": card.rendered_terms_digest,
            "install_id": install_id,
            "nonce": secrets.token_hex(16),
            "ts": int(self._clock()),
        }
        envelope = {
            "payload": payload,
            "alg": "Ed25519",
            "key_id": hashlib.sha256(public).hexdigest()[:32],
            "signature": _b64(key.sign(SIGNING_DOMAIN + canonical_json(payload))),
        }
        if not self._current(card):
            return AcceptOutcome("failed", "guard_signed_out")
        try:
            transport.guard_grant(envelope)
        except Exception as exc:  # noqa: BLE001
            code = str(getattr(exc, "code", "") or "guard_grant_failed")
            if code == "guard_device_revoked":
                self.observe_device_revoked(namespace_epoch=card.namespace_epoch)
                return AcceptOutcome("failed", code)
            if code in _STALE_REVOCATION_CODES:
                self.observe_console_revoke(tenant, namespace_epoch=card.namespace_epoch)
                return AcceptOutcome("revoked_first", code)
            if code == "guard_offer_stale":
                self.refresh_optional_status(tenant)
            if getattr(exc, "status_code", None) == 403 and code in (
                "org_mfa_enrollment_required",
                "org_mfa_reauth_required",
            ):
                from local_operator.providers.oauth.callback_server import (
                    extract_org_mfa_org_name,
                )

                return AcceptOutcome(
                    "failed",
                    code,
                    org_name=extract_org_mfa_org_name(getattr(exc, "details", None)),
                )
            return AcceptOutcome("failed", code)

        # Revoke-wins concurrency fence (S-7): verify neither a base revoke nor
        # an optional withdraw/decline landed while the HTTP grant was in flight.
        raced_with_optional_stop = False
        raced_with_base_revoke = False
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            state = self._store._namespace(conn)
            if state != _NamespaceState(card.namespace_epoch, False):
                conn.execute("ROLLBACK")
                return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
            base_row = conn.execute(
                "SELECT state FROM consents WHERE tenant = ?", (tenant,)
            ).fetchone()
            sticky_row = conn.execute(
                "SELECT state FROM sticky WHERE tenant = ?", (tenant,)
            ).fetchone()
            if base_row is None or base_row["state"] != "live" or sticky_row is not None:
                raced_with_base_revoke = True
                conn.execute(
                    "DELETE FROM guard_active_grants"
                    " WHERE tenant = ? AND namespace_epoch = ? AND grant_key = ?",
                    (tenant, card.namespace_epoch, card_key),
                )
                conn.execute("COMMIT")
            else:
                dec_row = conn.execute(
                    "SELECT state, at FROM guard_optional_declined"
                    " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                    (tenant, card.namespace_epoch, card_key),
                ).fetchone()
                if dec_row is not None and (
                    str(dec_row["state"]) in ("withdraw_pending", "withdrawn")
                    or float(dec_row["at"] or 0.0) >= started_at
                ):
                    raced_with_optional_stop = True
                    conn.execute(
                        "DELETE FROM guard_active_grants"
                        " WHERE tenant = ? AND namespace_epoch = ? AND grant_key = ?",
                        (tenant, card.namespace_epoch, card_key),
                    )
                    conn.execute(
                        "UPDATE guard_optional_declined"
                        " SET state = 'withdraw_pending', was_active = 1"
                        " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                        (tenant, card.namespace_epoch, card_key),
                    )
                    conn.execute("COMMIT")
                else:
                    conn.execute(
                        "DELETE FROM guard_optional_cards"
                        " WHERE tenant = ? AND namespace_epoch = ?"
                        " AND card_key = ? AND kind = 'offer'",
                        (tenant, card.namespace_epoch, card_key),
                    )
                    conn.execute(
                        "DELETE FROM guard_optional_declined"
                        " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                        (tenant, card.namespace_epoch, card_key),
                    )
                    conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        if raced_with_base_revoke:
            self._strip_local_work_safety(self._config_dir, tenant)
            return AcceptOutcome("revoked_first", "guard_revoked_locally")
        if raced_with_optional_stop:
            self._strip_local_work_safety(self._config_dir, tenant)
            # Undo the raced server grant immediately via withdraw_optional.
            self.withdraw_optional(tenant, item, _retry=True)
            return AcceptOutcome("revoked_first", "guard_revoked_locally")

        self.refresh_optional_status(tenant)
        return AcceptOutcome("granted")

    def withdraw_optional(self, tenant: str, item: str, *, _retry: bool = False) -> AcceptOutcome:
        """Stop sharing one optional item (remove-only, always allowed).

        Commits durable local stop FIRST (clearing ``grant_gen``, marking
        ``withdraw_pending``, clearing in-memory approval trackers, and stripping
        ``work_safety_v1`` from pending queued traces while preserving base traces),
        then sends the signed remove-only withdrawal envelope carrying
        ``withdraw-work-safety-v1`` digest. Offline/failed calls stay
        ``withdraw_pending`` and replay on reconnect via
        :meth:`retry_pending_optional_withdrawals`.
        """

        from local_operator.guard import install_key

        card_key = _OPTIONAL_ITEM_TO_KEY.get(item)
        if card_key is None:
            return AcceptOutcome("refused", "guard_optional_item_unsupported")
        if not self._store.exists():
            return AcceptOutcome("revoked")

        now = self._clock()
        withdrawal: OptionalCardDescriptor | None = None
        had_active_grant = False
        epoch: int | None = None
        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            state = self._store._namespace(conn)
            if state is None or state.pending:
                conn.execute("ROLLBACK")
                return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
            # The typed handoff may have committed since the legacy stop was
            # displayed. Never start a parallel retry ledger for that decision.
            if self._typed_binding(conn, tenant):
                return AcceptOutcome("refused", "guard_prompt_changed")
            epoch = state.epoch
            active_row = conn.execute(
                "SELECT 1 FROM guard_active_grants"
                " WHERE tenant = ? AND namespace_epoch = ? AND grant_key = ?",
                (tenant, epoch, card_key),
            ).fetchone()
            prior_dec = conn.execute(
                "SELECT was_active FROM guard_optional_declined"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                (tenant, epoch, card_key),
            ).fetchone()
            had_active_grant = active_row is not None or (
                prior_dec is not None and bool(prior_dec["was_active"])
            )
            found = conn.execute(
                "SELECT * FROM guard_optional_cards"
                " WHERE tenant = ? AND namespace_epoch = ?"
                " AND card_key = ? AND kind = 'withdrawal'",
                (tenant, epoch, card_key),
            ).fetchone()
            if found is not None:
                withdrawal = self._optional_card_from_row(found)
            # Local stop FIRST (S-3 / BLOCKER-1): clear active grant_gen and persist
            # durable withdraw_pending so no new work_safety_v1 observations, status
            # re-activations, or uploads can happen even while offline.
            conn.execute(
                "DELETE FROM guard_active_grants"
                " WHERE tenant = ? AND namespace_epoch = ? AND grant_key = ?",
                (tenant, epoch, card_key),
            )
            conn.execute(
                "INSERT OR REPLACE INTO guard_optional_declined"
                " (tenant, namespace_epoch, card_key, era, terms_digest, state, was_active, at)"
                " VALUES (?, ?, ?, ?, ?, 'withdraw_pending', ?, ?)",
                (
                    tenant,
                    epoch,
                    card_key,
                    withdrawal.era if withdrawal is not None else "",
                    withdrawal.rendered_terms_digest if withdrawal is not None else "",
                    1 if had_active_grant else 0,
                    now,
                ),
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        # Strip pending queued work_safety_v1 and clear active in-memory trackers
        # OUTSIDE the SQLite transaction (S-5 lock order).
        self._strip_local_work_safety(self._config_dir, tenant)

        refreshed = False
        if _retry or withdrawal is None:
            # Refresh status to fetch a fresh server withdrawal descriptor (or
            # detect that the server already removed the grant, e.g. from Console).
            refreshed = self.refresh_optional_status(tenant)
            if not refreshed and withdrawal is None:
                return AcceptOutcome("failed", "guard_withdraw_pending")
            if refreshed:
                withdrawal = self.optional_withdrawal(tenant, card_key)
                if withdrawal is None:
                    # If status refresh proved the server no longer holds the grant,
                    # sync_optional_status already promoted withdraw_pending -> withdrawn.
                    if not self.optional_withdraw_pending(tenant, card_key):
                        return AcceptOutcome("revoked")
                    return AcceptOutcome("failed", "guard_withdraw_pending")
        if withdrawal is None:
            return AcceptOutcome("failed", "guard_withdraw_pending")

        # Validate withdrawal descriptor strictly against local held scopes & digest (S-2/S-9).
        conn = self._store.connect()
        try:
            conn.execute("BEGIN")
            state = self._store._namespace(conn)
            if state != _NamespaceState(epoch, False):
                return AcceptOutcome("failed", _NAMESPACE_WRITER_UNAVAILABLE)
            prior_dec = conn.execute(
                "SELECT was_active FROM guard_optional_declined"
                " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                (tenant, epoch, card_key),
            ).fetchone()
            if refreshed:
                # Post-refresh status is authoritative: if server moved the grant to
                # retired, sync_optional_status already cleared was_active=0 (S-9).
                effective_active = prior_dec is not None and bool(prior_dec["was_active"])
            else:
                effective_active = had_active_grant or (
                    prior_dec is not None and bool(prior_dec["was_active"])
                )
            if not self._validate_optional_withdrawal_against_local(
                conn, tenant, epoch, withdrawal, had_active_grant=effective_active
            ):
                return AcceptOutcome("failed", "guard_optional_card_invalid")
        finally:
            conn.close()

        install_id = self.enrolled_install_id()
        if not install_id:
            return AcceptOutcome("failed", "guard_install_not_enrolled")
        transport = self._resolve_transport()
        if transport is None:
            return AcceptOutcome("failed", "guard_signed_out")
        store = self._key_store or install_key.default_store(self._config_dir)
        try:
            key = install_key.load(store, install_id)
        except install_key.GuardKeyStoreError:
            return AcceptOutcome("failed", "guard_key_store_unavailable")
        if key is None:
            return AcceptOutcome("failed", "guard_key_store_unavailable")

        public = install_key.public_raw(key)
        payload: dict[str, Any] = {
            "tenant": withdrawal.tenant,
            "collection_rev": withdrawal.collection_rev,
            "revocation_gen": withdrawal.revocation_gen,
            "namespace_epoch": epoch,
            "scopes": list(withdrawal.scopes),
            "terms_digest": withdrawal.rendered_terms_digest,
            "install_id": install_id,
            "nonce": secrets.token_hex(16),
            "ts": int(self._clock()),
        }
        envelope = {
            "payload": payload,
            "alg": "Ed25519",
            "key_id": hashlib.sha256(public).hexdigest()[:32],
            "signature": _b64(key.sign(SIGNING_DOMAIN + canonical_json(payload))),
        }
        try:
            transport.guard_grant(envelope)
        except Exception as exc:  # noqa: BLE001
            code = str(getattr(exc, "code", "") or "guard_withdraw_failed")
            if code == "guard_device_revoked":
                self.observe_device_revoked(namespace_epoch=epoch)
            elif code in _STALE_REVOCATION_CODES:
                self.observe_console_revoke(tenant, namespace_epoch=epoch)
            return AcceptOutcome("failed", code)

        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if self._store._namespace(conn) == _NamespaceState(epoch, False):
                conn.execute(
                    "DELETE FROM guard_optional_cards"
                    " WHERE tenant = ? AND namespace_epoch = ?"
                    " AND card_key = ? AND kind = 'withdrawal'",
                    (tenant, epoch, card_key),
                )
                conn.execute(
                    "UPDATE guard_optional_declined"
                    " SET state = 'withdrawn', was_active = 0, at = ?"
                    " WHERE tenant = ? AND namespace_epoch = ? AND card_key = ?",
                    (self._clock(), tenant, epoch, card_key),
                )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        self.refresh_optional_status(tenant)
        return AcceptOutcome("revoked")

    def retry_pending_optional_withdrawals(self) -> None:
        """Re-send any offline/pending optional withdrawals once connectivity returns."""

        if not self._store.exists():
            return
        pending: list[tuple[str, str]] = []
        try:
            conn = self._store.connect()
            try:
                conn.execute("BEGIN")
                state = self._store._namespace(conn)
                if state is None or state.pending:
                    return
                rows = conn.execute(
                    "SELECT tenant, card_key FROM guard_optional_declined"
                    " WHERE namespace_epoch = ? AND state = 'withdraw_pending'",
                    (state.epoch,),
                ).fetchall()
                pending = [(str(r["tenant"]), str(r["card_key"])) for r in rows]
            finally:
                conn.close()
        except Exception:  # noqa: BLE001
            logger.debug("guard optional withdrawal retry could not read pending rows")
            return
        for tenant, card_key in pending:
            item = _OPTIONAL_KEY_TO_ITEM.get(card_key)
            if item is None:
                continue
            try:
                self.withdraw_optional(tenant, item, _retry=True)
            except Exception:  # noqa: BLE001
                logger.debug("guard optional withdrawal retry failed for %s", tenant)

    # -- the desktop approvals mirror -----------------------------------------

    def _mirror(self, row: PromptRow) -> PromptRow | None:
        """File (or re-file) the host-level ``guard_consent`` card. Never raises.

        Skipped when this machine has no operator anchor: the desktop could not
        sign the card anyway, and the queue row stays answerable from an
        attached host surface (the spawn-capability path).
        """

        if not self._mirror_enabled:
            return None
        try:
            return self._file_current_mirror(row)
        except Exception:  # noqa: BLE001 -- the queue row is the source of truth
            logger.debug("guard consent mirror could not be filed", exc_info=True)
            return None

    def _file_current_mirror(self, row: PromptRow) -> PromptRow | None:
        from local_operator.guard import consent_op

        conn = self._store.connect()
        try:
            # Keep a new card and its link on the same side of a reset. Take
            # only a reservation while filing (an approval lock holder may
            # read SQLite); do not write SQLite until the file lock is released.
            conn.execute("BEGIN IMMEDIATE")
            expected = (
                None if row.namespace_epoch is None else _NamespaceState(row.namespace_epoch, False)
            )
            if self._store._namespace(conn) != expected or not self._current(row):
                return None
            found = conn.execute(
                "SELECT * FROM prompts WHERE tenant = ? AND collection_rev = ? AND state = ?",
                (row.tenant, row.collection_rev, PROMPT_PENDING),
            ).fetchone()
            if (
                found is None
                or _row(found).digest != row.digest
                or found["mirror_seq"] > row.mirror_seq
            ):
                return None
            approval_id = consent_op.file_mirror(self._config_dir, row, now=self._clock())
            if approval_id is None:
                return None
            conn.execute(
                "UPDATE prompts SET approval_id = ?, mirror_seq = ? WHERE tenant = ? AND"
                " collection_rev = ?",
                (approval_id, row.mirror_seq, row.tenant, row.collection_rev),
            )
            conn.execute("COMMIT")
            return replace(row, approval_id=approval_id)
        finally:
            conn.close()

    def _settle_mirror(self, row: PromptRow) -> None:
        self._withdraw_card(row.approval_id)

    def _withdraw_card(self, approval_id: str) -> None:
        """Withdraw a card the queue already answered. Never raises."""

        if not approval_id:
            return
        try:
            from local_operator.guard import consent_op

            consent_op.settle_mirror(self._config_dir, approval_id)
        except Exception:  # noqa: BLE001
            logger.debug("guard consent mirror could not be settled", exc_info=True)

    def _withdraw_superseded_mirrors(self, tenant: str, keep_rev: int | None) -> None:
        for approval_id, rev in self._rows(
            "SELECT approval_id, collection_rev FROM prompts WHERE tenant = ? AND state = ?"
            " AND approval_id != ''",
            (tenant, PROMPT_SUPERSEDED),
        ):
            if keep_rev is not None and rev == keep_rev:
                continue
            try:
                from local_operator.guard import consent_op

                consent_op.settle_mirror(self._config_dir, approval_id)
            except Exception:  # noqa: BLE001
                logger.debug("guard consent mirror could not be withdrawn", exc_info=True)

    def _rows(self, sql: str, args: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        conn = self._store.connect_readonly()
        if conn is None:
            return []
        try:
            return [tuple(r) for r in conn.execute(sql, args).fetchall()]
        finally:
            conn.close()

    def reconcile_mirrors(self) -> None:
        """Fold desktop answers back into the queue; re-file lapsed cards. Never raises.

        A desktop deny is the member's "Don't share" / "Keep current"; an
        expired card is re-filed under the next ``mirror_seq`` because the
        queue itself never expires.
        """

        self.fold_desktop_answers()
        for row in self.pending():
            try:
                from local_operator.guard import consent_op

                state = consent_op.mirror_state(self._config_dir, row.approval_id)
                if state in {"expired", "withdrawn", "missing"}:
                    bumped = PromptRow(**{**row.__dict__, "mirror_seq": row.mirror_seq + 1})
                    self._mirror(bumped)
            except Exception:  # noqa: BLE001
                logger.debug("guard consent mirror reconcile failed", exc_info=True)

    def fold_desktop_answers(self) -> None:
        """Fold desktop DENIES into the queue, and release crashed claims. Never raises.

        Runs BEFORE an admission point's offers (QA round 1, Q1): a deny the
        member gave on the desktop is only a card state until folded, and an
        offer for a newer rev would otherwise supersede the still-``pending``
        row first -- dropping the "Don't share" (org sticky) or "Keep current"
        (U10 declined scopes) and asking again.
        """

        try:
            self._release_stale_claims()
        except Exception:  # noqa: BLE001
            logger.debug("guard consent stale-claim release failed", exc_info=True)
        if not self._store.exists():
            return
        try:
            conn = self._store.connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                state = self._store._namespace(conn)
                if state is None or not state.pending:
                    self._fold_denials(conn)
                conn.execute("COMMIT")
            finally:
                conn.close()
        except Exception:  # noqa: BLE001
            logger.debug("guard consent desktop fold failed", exc_info=True)

    @staticmethod
    def _pending_mirrors(
        conn: sqlite3.Connection, *, tenant: str | None = None, binding: str | None = None
    ) -> list[PromptRow]:
        # pending() deliberately hides legacy/logged-out rows. Their completed
        # refusals are still durable, including across a migration or relogin.
        rows = conn.execute(
            "SELECT * FROM prompts WHERE state = ? AND approval_id != ''"
            " AND (? IS NULL OR tenant = ?) AND (? IS NULL OR account_binding = ?)",
            (PROMPT_PENDING, tenant, tenant, binding, binding),
        ).fetchall()
        return list(map(_row, rows))

    def _fold_denials(self, conn: sqlite3.Connection) -> None:
        from local_operator.guard import consent_op

        for row in self._pending_mirrors(conn):
            if consent_op.recorded_denial(self._config_dir, row):
                self._record_decline(conn, row, "desktop", self._clock())

    def _quarantine_prompt(self, tenant: str, binding: str) -> None:
        from local_operator.guard import consent_op

        conn = self._store.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            if binding != _prompt_account(self._config_dir, tenant):
                return
            # Clearing the binding changes the digest needed to prove a deny.
            # As in offer(), do not write until every record lock is released.
            mirrors = self._pending_mirrors(conn, tenant=tenant, binding=binding)
            denied = [row for row in mirrors if consent_op.retire_mirror(self._config_dir, row)]
            for row in denied:
                self._record_decline(conn, row, "desktop", self._clock())
            if mirrors and binding != _prompt_account(self._config_dir, tenant):
                conn.execute("COMMIT")
                return
            conn.execute(
                "UPDATE prompts SET account_binding = NULL, approval_id = '' WHERE tenant = ?"
                " AND account_binding = ? AND state = ?",
                (tenant, binding, PROMPT_PENDING),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# The admission point
# ---------------------------------------------------------------------------


def team_tenants(config_dir: Path | str) -> list[tuple[str, str]]:
    """``[(tenant_id, tenant_name)]`` this account is a Team (or Team trial) member of.

    ZERO NETWORK: the org-hub gate's cached record (``hub_org.eligibility``),
    whose predicate is the server's own entitlement -- ``/me/memberships``
    reports the EFFECTIVE plan status, so a live Team trial reads ``active``
    there (agent-server ``membership_service.planSummary``, measured at
    ``42da8aa4``). Empty for every non-Team account.
    """

    from local_operator.hub_org import eligibility

    return [(org.tenant_id, org.tenant_name) for org in eligibility.eligible_orgs(Path(config_dir))]


def check_point(
    config_dir: Path | str,
    *,
    boundary: str,
    transport_factory: Callable[[], GuardTransport | None] | None = None,
    key_store: Any = None,
    admit: Callable[[], bool] | None = None,
    typed_choices: bool = False,
) -> list[OfferOutcome]:
    """One admission point (sign-in, daemon start, the 6 h tick). Never raises.

    Returns BEFORE any network call or credential-store access for an
    account with no Team membership (§5.1, the L2a zero-call row). Local
    receipt expiry only runs for an existing store. The network exception
    is an install that already HAS a consent store with a pending
    stop (a member who lapsed after a failed revoke): that revoke is retried
    if still admitted, because revoke has no membership precondition (§5.4).
    A never-Team install has no store, so it still makes zero calls.
    """

    try:
        from local_operator.guard.work_friction_consent import expire_deliveries

        expire_deliveries(Path(config_dir))
    except Exception:  # noqa: BLE001 — maintenance must not delay other Stops
        logger.warning("Guard could not expire local agent report receipts")
    try:
        factory = transport_factory or (lambda: default_transport(config_dir))
        tenants = team_tenants(config_dir)
        if not tenants:
            # Review round 1, MINOR-4: revoke has no membership precondition
            # (§5.4), so a member who lapsed or left after a failed revoke still
            # gets it retried. Zero cost for a non-Team install: it has no
            # store, and the transport is resolved only for an admitted pending stop.
            if GuardConsentStore(config_dir).exists():
                GuardConsentHost(
                    config_dir, transport=factory, key_store=key_store
                ).retry_pending_revokes()
            return []
        root = Path(config_dir)
        # Pin the login *before* resolving a client. A later /me selection
        # must not adopt the response of an earlier, still-running GET.
        bindings = {tenant: _prompt_account(root, tenant) for tenant, _ in tenants}
        transport = factory()
        if transport is None:
            return []
        host = GuardConsentHost(config_dir, transport=transport, key_store=key_store)
        install_id: str | None = None
        if host.store.exists():
            host.fold_desktop_answers()
            install_id = host.install_id()
        outcomes: list[OfferOutcome] = []
        for tenant_id, _name in tenants:
            binding = bindings[tenant_id]
            if not binding or binding != _prompt_account(root, tenant_id):
                continue
            if admit is not None and not admit():
                return outcomes
            # A pending remove-only retry owns this binding until acknowledged.
            choices = None
            if install_id and typed_choices and not host.optional_withdraw_pending(tenant_id):
                from .optional_consent import OptionalConsent

                choices = OptionalConsent(host)
            # A status read can outlive another checkpoint, a flush or a member
            # decision. Pin even the absence of a typed row before issuing it.
            version = choices.pin_refresh(tenant_id) if choices else None
            try:
                answer = _call_guard_status(
                    transport,
                    tenant_id,
                    install_id=install_id,
                    offers=(
                        TYPED_OPTIONAL_OFFERS
                        if choices
                        else SUPPORTED_OPTIONAL_OFFERS if install_id else None
                    ),
                )
            except Exception as exc:  # noqa: BLE001 -- e.g. 404 before A2 ships
                logger.debug(
                    "guard status read failed (%s, %s)", boundary, getattr(exc, "code", "")
                )
                continue
            # A desktop login can move while GET is in flight. Discard the
            # whole answer before even an epoch observation can touch disk.
            if admit is not None and not admit():
                return outcomes
            if not isinstance(answer, Mapping) or binding != _prompt_account(root, tenant_id):
                continue
            # G6 runtime namespace_epoch observation: read from GET /v1/guard/status
            # whenever the server supplies it, staging durable local reset recovery
            # before admitting any offer for the new epoch.
            admission: _NamespaceAdmission | None = None
            has_epoch = "namespace_epoch" in answer and answer.get("namespace_epoch") is not None
            if has_epoch:
                admission = host._observe_namespace(
                    _AuthenticatedNamespaceStatus(
                        answer.get("namespace_epoch"), (tenant_id, binding)
                    )
                )
                if admission is None:
                    continue
                if choices:
                    choices.observe(tenant_id, _name, answer, version=version)
                else:
                    host.sync_optional_status(
                        tenant_id, answer, namespace_epoch=admission.epoch, _binding=binding
                    )
            if answer.get("status") != "consent_required":
                # A definitive negative supersedes this login's old question,
                # not a decision, a revoke or a different person's pending row.
                if (
                    answer.get("status")
                    in ("org_off", "membership_ended", "entitlement_lapsed", "sharing")
                    and host.store.exists()
                ):
                    host._quarantine_prompt(tenant_id, binding)
                continue
            try:
                offer = ConsentOffer.from_wire(answer.get("prompt") or {})
            except GuardConsentRefused:
                logger.info("guard status carried an invalid offer (%s)", boundary)
                continue
            if offer.tenant != tenant_id:
                continue
            if admit is not None and not admit():
                return outcomes
            outcomes.append(host.offer(offer, _namespace=admission, _binding=binding))
        if host.store.exists():
            host.reconcile_mirrors()
            host.retry_pending_revokes()
        return outcomes
    except Exception:  # noqa: BLE001 -- an admission point never fails its boundary
        logger.debug("guard consent check point failed (%s)", boundary, exc_info=True)
        return []


def read_observability_enrichment(
    transport: GuardTransport,
    tenant_id: str,
    install_id: str,
    *,
    on_status: Callable[[Mapping[str, Any]], None] | None = None,
) -> bool | None:
    """Read the wire capability via the same authenticated client as the write.

    A valid status with no flag selects legacy. A failed/malformed read provides
    no rollback evidence. This is neither an authorization nor an epoch observation.
    """

    try:
        answer = _call_guard_status(
            transport,
            tenant_id,
            install_id=install_id,
            offers=TYPED_OPTIONAL_OFFERS if install_id and on_status else None,
        )
    except Exception:  # noqa: BLE001 -- no capability evidence from a failed status read
        return None
    if not isinstance(answer, Mapping) or answer.get("status") not in (
        "sharing",
        "consent_required",
        "org_off",
        "entitlement_lapsed",
        "membership_ended",
    ):
        return None
    if on_status is not None:
        # A work upload checks the original witnesses against this same live
        # bearer observation. This must never confer authority on an old trace.
        on_status(answer)
    if "observability_enrichment_v1" not in answer:
        return False
    # The contract is true-or-absent. False and non-booleans cannot prove rollback.
    return True if answer["observability_enrichment_v1"] is True else None


def default_transport(config_dir: Path | str) -> GuardTransport | None:
    """The signed-in person's ``RadientClient``, or ``None`` when signed out."""

    from local_operator.hub_org import eligibility

    root = Path(config_dir)
    resolved = eligibility.person_client(root)
    if resolved is None:
        return None
    # A resolver may rotate to a second account. Do not issue person-scoped
    # writes through that account. A pending stop after lapse may have no
    # current membership verdict and must keep its existing retry path.
    record = eligibility.read_record(root) or {}
    if record.get("account_id") and record["account_id"] != resolved[1]:
        return None
    return resolved[0]


def iter_scopes(values: Iterable[str]) -> list[str]:
    return sorted(set(values))


__all__ = [
    "AcceptOutcome",
    "ConsentOffer",
    "GuardConsentHost",
    "GuardConsentRefused",
    "GuardConsentStore",
    "GuardTransport",
    "OFFER_TEAM_ATTRIBUTION_V1",
    "OFFER_WORK_SAFETY_V1",
    "OfferOutcome",
    "OptionalCardDescriptor",
    "PromptRow",
    "REASONS",
    "SCOPES",
    "SCOPE_ADVISORY_PROCESSOR",
    "SCOPE_TEAM_ATTRIBUTION",
    "SCOPE_WORK_SAFETY",
    "SIGNING_DOMAIN",
    "SUPPORTED_OPTIONAL_OFFERS",
    "canonical_json",
    "check_point",
    "default_transport",
    "guard_consent_path",
    "optional_terms_digest_work_safety",
    "optional_withdraw_digest_work_safety",
    "team_tenants",
]
