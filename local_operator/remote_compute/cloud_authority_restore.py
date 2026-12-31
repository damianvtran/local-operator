"""Reconcile only protected records; never read permissions out of an archive.

An authenticated archive identifies bytes, not who authorized an effect. The
external ledger must independently pin those bytes and attest the *current*
settlement, consumption, revocation and consent facts for this new generation.
The result contains review candidates, not auto mode or an execution grant.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from local_operator.remote_compute import runner_request_wire as wire
from local_operator.remote_compute.cloud_authority_codec import (
    digest,
    require,
    unsigned,
)
from local_operator.remote_compute.cloud_authority_roster import Roster

if TYPE_CHECKING:
    from local_operator.remote_compute.cloud_authority import CloudAuthority


@dataclass(frozen=True, slots=True, repr=False)
class OpenAsk:
    request_id: str
    request_digest: str
    generation: int
    trust_revision: str


@dataclass(frozen=True, slots=True, repr=False)
class GrantReview:
    grant_id: str
    purpose: str
    target_digest: str
    scopes: frozenset[str]
    expires_at_ms: int
    generation: int
    trust_revision: str
    policy_digest: str
    taint_revision: str


@dataclass(frozen=True, slots=True)
class RestoreVerdict:
    mode: str = field(default="ask", init=False)
    grants: tuple[GrantReview, ...] = ()
    open_asks: tuple[OpenAsk, ...] = ()

    @property
    def history_read_only(self) -> bool:
        return not self.open_asks


def _grant(row: dict[str, Any], route: dict[str, Any], prior: int, roster: Roster) -> GrantReview:
    # The protected attestor resolves the grant and its separate live consent
    # record by id. Neither a checkpoint surface label nor a challenge is one.
    require(row.keys() == {"grant", "consent", "rebound"})
    bound = row["rebound"]
    require(type(bound["purpose"]) is str and bound["purpose"])
    require(re.fullmatch("[0-9a-f]{64}", bound["target_digest"]))
    require(wire.SEGMENT.fullmatch(bound["grant_id"]))
    require(type(bound["taint_revision"]) is str and bound["taint_revision"])
    require(row["consent"]["record_id"] != row["grant"]["record_id"])
    for name, record in row.items():
        require(record["kind"] == name and wire.SEGMENT.fullmatch(record["record_id"]))
        require(
            record.keys()
            == {
                "kind",
                "record_id",
                "owner_binding",
                "session_id",
                "generation",
                "grant_id",
                "purpose",
                "target_digest",
                "scopes",
                "expires_at_ms",
                "resumable",
                "one_shot",
                "active",
                "policy_digest",
                "trust_revision",
                "taint_revision",
            }
        )
        require(record["active"] is True and record["resumable"] is True)
        require(record["one_shot"] is False)
        require(record["owner_binding"] == route["owner_binding"])
        require(record["session_id"] == route["session_id"])
        require(unsigned(record["generation"], minimum=1))
        require(record["generation"] == (route["generation"] if name == "rebound" else prior))
        require(record["trust_revision"] == roster.trust_revision)
        require(record["policy_digest"] == roster.policy_digest)
        for key in ("grant_id", "purpose", "target_digest", "taint_revision"):
            require(record[key] == bound[key])
        scopes = record["scopes"]
        require(type(scopes) is list and scopes and sorted(set(scopes)) == scopes)
        require(all(type(scope) is str and scope for scope in scopes))
        require(set(bound["scopes"]) <= set(scopes))
        require(unsigned(record["expires_at_ms"]))
        require(wire.now_ms() < bound["expires_at_ms"] <= record["expires_at_ms"])
    return GrantReview(
        bound["grant_id"],
        bound["purpose"],
        bound["target_digest"],
        frozenset(bound["scopes"]),
        bound["expires_at_ms"],
        route["generation"],
        roster.trust_revision,
        roster.policy_digest,
        bound["taint_revision"],
    )


def restore_verdict(
    *,
    authority: CloudAuthority | None = None,
    checkpoint_digest: str = "",
    prior_generation: int = 0,
) -> RestoreVerdict:
    """Before dispatch and again at use. Only an exact surviving candidate can be rebound.

    Callers must quarantine the original files regardless of the verdict. This
    function never imports a sidecar, transfers a label or delivers an answer.
    Legacy execution without that isolation is not a permissible fallback.
    """
    if authority is None:
        return RestoreVerdict()
    from local_operator.remote_compute.cloud_authority import CloudAuthority

    try:
        require(type(authority) is CloudAuthority and unsigned(prior_generation, minimum=1))
        require(re.fullmatch("[0-9a-f]{64}", checkpoint_digest))
        with authority._lock:
            route = json.loads(authority._route)
            require(prior_generation < route["generation"])
            roster, ledger = authority._observe("restore")
            require(
                ledger.keys()
                == {
                    "prior_generation",
                    "checkpoint_digest",
                    "ledger_revision",
                    "asks",
                    "grants",
                }
            )
            revision = ledger["ledger_revision"]
            require(unsigned(revision, minimum=1) and revision >= authority._ledger_revision)
            fingerprint = digest(ledger)
            if revision == authority._ledger_revision:
                require(fingerprint == authority._ledger_digest)
            authority._ledger_revision, authority._ledger_digest = revision, fingerprint
            require(ledger["checkpoint_digest"] == checkpoint_digest)
            require(
                unsigned(ledger["prior_generation"])
                and ledger["prior_generation"] == prior_generation
            )
            ask_rows: list[dict[str, Any]] = ledger["asks"]
            grant_rows: list[dict[str, Any]] = ledger["grants"]
            require(type(ask_rows) is list and type(grant_rows) is list)
            asks = []
            seen = set()
            for row in ask_rows:
                require(row.keys() == {"request_id", "request_digest", "state", "consumed"})
                key = row["request_id"]
                require(wire.SEGMENT.fullmatch(key) and key not in seen)
                seen.add(key)
                require(re.fullmatch("[0-9a-f]{64}", row["request_digest"]))
                if row["state"] == "settled" and type(row["consumed"]) is bool:
                    authority._closed_asks.add(key)
                    continue  # Includes the answered-but-not-yet-delivered case.
                require(key not in authority._closed_asks)
                require(row["state"] == "open" and row["consumed"] is False)
                asks.append(
                    OpenAsk(key, row["request_digest"], route["generation"], roster.trust_revision)
                )
            grants = tuple(_grant(g, route, prior_generation, roster) for g in grant_rows)
            require(len({g.grant_id for g in grants}) == len(grants))
            return RestoreVerdict(grants, tuple(asks))
    except Exception:  # Missing, offline, stale and inconsistent all restore as history only.
        return RestoreVerdict()
