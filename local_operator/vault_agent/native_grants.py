"""Bounded local Gen 2 lookup hints; never a source of Vault authorization."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from local_operator.vault_agent import eligibility as access
from local_operator.vault_agent import trust, wire
from local_operator.vault_agent.eligibility import Gate, Grant

_HISTORY_KEY = "candidate_history"
_HISTORY_VERSION = 1
# A hint may live as long as the grant it describes. Anything shorter would make
# a device forget a valid approval and ask the person to sync it again.
_HINT_LIFETIME = access.NATIVE_GRANT_MAX_AGE
# Authority issues a 60s challenge without clamping it to grant expiry, and
# accepts request timestamps at most 60s from its clock (g2_agent.go,
# g2_enrol_intake.go). A create may therefore be stamped up to 60s after our
# first local read, and its last signed read can expire another 60s past the
# grant. Keep a non-selectable tombstone across that overlap, not a live hint.
_PROOF_OVERLAP = 60 + 60
# Authority compiles 20 successful creates/account/UTC day (g2runtime/clients.go,
# authority/g2_limits_ops.go). Two maximum lifetimes (g2_delegation.go) plus the
# signed clock/challenge overlaps span at most two UTC buckets more than their
# days. This is a storage bound, not a live/wire grant limit.
# Pre-history rows get a separate 16-ID lane.
_HISTORY_ID_LIMIT = (2 * (_HINT_LIFETIME // 86_400) + 2) * 20
_LIMIT = access.NATIVE_GRANT_LIMIT

type Scope = tuple[str, str]
type _Hint = tuple[str, bool, int]  # hint expiry (not revocation), write, max share TTL
type _Pairs = dict[str, _Hint]


@dataclass(frozen=True)
class ReadEvidence:
    bootstrap: trust.VerifiedBootstrap
    observations: Mapping[Scope, tuple[int, int]]  # local observation, signed proof deadline

    def verified(self, grants: Sequence[Grant], *, now: float) -> list[Grant]:
        self.bootstrap.check_valid_at(now)  # The actual signing cert's deadline is per pair.
        return [
            replace(grant, vault_ids=vaults)
            for grant in grants
            if not access.grant_expired(grant, now=now)
            and (
                vaults := tuple(
                    v
                    for v in grant.vault_ids
                    if now < self.observations.get((grant.delegation_id, v), (0, 0))[1]
                )
            )
        ]


@dataclass(frozen=True)
class Views:
    # Status uses only the protocol-sized grouped view. Operations use exact
    # pairs with their own metadata and rank current and retained separately.
    primary: list[Grant]
    current: list[Grant]
    retained: list[Grant]


@dataclass
class _History:
    observed: dict[str, tuple[int, _Pairs]] = field(default_factory=dict)
    migrated: dict[str, _Pairs] = field(default_factory=dict)

    def check_bounds(self) -> None:
        if len(self.observed) > _HISTORY_ID_LIMIT or len(self.migrated) > _LIMIT:
            raise ValueError("Native grant history exceeds its ID bound")
        for did, (_, pairs) in self.observed.items():
            migrated = self.migrated.get(did, {})
            if pairs.keys() & migrated.keys() or len(pairs) + len(migrated) > _LIMIT:
                raise ValueError("Native grant history exceeds its scope bound")

    def prune(self, *, now: float) -> None:
        self.observed = {
            did: item
            for did, item in self.observed.items()
            if now < item[0] + _HINT_LIFETIME + _PROOF_OVERLAP
        }
        self.migrated = {
            did: kept
            for did, pairs in self.migrated.items()
            if (
                kept := {
                    v: hint for v, hint in pairs.items() if now < _expiry(hint[0]) + _PROOF_OVERLAP
                }
            )
        }

    def live(self, *, now: float) -> dict[Scope, _Hint]:
        self.prune(now=now)
        live = {
            (did, vault): hint
            for did, pairs in self.migrated.items()
            for vault, hint in pairs.items()
            if now < _expiry(hint[0])
        }
        live.update(
            ((did, vault), hint)
            for did, (_, pairs) in self.observed.items()
            for vault, hint in pairs.items()
            if now < _expiry(hint[0])
        )
        return live

    def encode(self) -> dict[str, Any]:
        return {"version": _HISTORY_VERSION, "observed": self.observed, "migrated": self.migrated}


def _expiry(stamp: str) -> float:
    value = access.parse_instant(stamp)
    if value is None:
        raise ValueError("Invalid native hint expiry")
    return value.timestamp()


def _bound(grant: Grant, gate: Gate) -> bool:
    return (
        grant.tenant_id,
        grant.endpoint_id,
        grant.ae,
        grant.tm_inc,
        grant.key_fingerprint,
        grant.generation,
    ) == (
        gate.tenant_id,
        gate.endpoint_id,
        gate.ae,
        gate.tm_inc,
        gate.key_fingerprint,
        gate.generation,
    ) and not grant.tenant_wide


def _primary(data: Mapping[str, Any], gate: Gate) -> list[Grant]:
    raw = data.get("grants", [data])
    if not isinstance(raw, list) or not 1 <= len(raw) <= _LIMIT:
        raise ValueError("Invalid native cache primary view")
    primary = []
    seen: set[str] = set()
    for item in raw:
        grant = access._grant_from_mapping(item) if isinstance(item, Mapping) else None
        if grant is None or not _valid_grant(grant, gate) or grant.delegation_id in seen:
            raise ValueError("Invalid native cache primary grant")
        seen.add(grant.delegation_id)
        primary.append(grant)
    return primary


def _valid_grant(grant: Grant, gate: Gate) -> bool:
    return (
        _bound(grant, gate)
        and bool(wire.DELEGATION_ID_V2_RE.fullmatch(grant.delegation_id))
        and 1 <= len(grant.vault_ids) <= _LIMIT
        and len(set(grant.vault_ids)) == len(grant.vault_ids)
        and all(access._NATIVE_VAULT_ID.fullmatch(vault) for vault in grant.vault_ids)
        and 0 <= grant.max_share_ttl_seconds <= access.MAX_ITEM_TTL_SECONDS
    )


def _decode_pairs(raw: Any) -> _Pairs:
    if not isinstance(raw, dict) or not 1 <= len(raw) <= _LIMIT:
        raise ValueError("Invalid native cache pairs")
    pairs = {}
    for vault, hint in raw.items():
        if (
            not isinstance(vault, str)
            or not access._NATIVE_VAULT_ID.fullmatch(vault)
            or not isinstance(hint, list)
            or len(hint) != 3
            or not isinstance(hint[0], str)
            or type(hint[1]) is not bool
            or type(hint[2]) is not int
            or not 0 <= hint[2] <= access.MAX_ITEM_TTL_SECONDS
        ):
            raise ValueError("Invalid native cache hint")
        _expiry(hint[0])
        pairs[vault] = (hint[0], hint[1], hint[2])
    return pairs


def _document(config_dir: Path, gate: Gate, *, now: float) -> tuple[list[Grant], _History]:
    try:
        data = json.loads((access.vault_dir(config_dir) / access.GRANT_NAME).read_text("utf-8"))
    except FileNotFoundError:
        return [], _History()
    if not isinstance(data, dict) or data.get("schema") != access.SCHEMA:
        raise ValueError("Invalid grant cache document")
    binding = access._grant_from_mapping(data)
    if binding is None:
        raise ValueError("Invalid grant cache binding")
    # History inherits the exact binding of its enclosing cache document. An
    # older binding is not migrated or used, including on an activation change.
    if not _bound(binding, gate):
        return [], _History()
    primary = _primary(data, gate)
    if _HISTORY_KEY not in data:
        return primary, _History(
            migrated={
                g.delegation_id: {
                    v: (g.expires_at, g.write, g.max_share_ttl_seconds) for v in g.vault_ids
                }
                for g in primary
            }
        )
    raw = data[_HISTORY_KEY]
    if (
        not isinstance(raw, dict)
        or type(raw.get("version")) is not int
        or raw["version"] != _HISTORY_VERSION
    ):
        raise ValueError("Unsupported native grant history version")
    observed, migrated = raw.get("observed"), raw.get("migrated")
    if (
        not isinstance(observed, dict)
        or len(observed) > _HISTORY_ID_LIMIT
        or not isinstance(migrated, dict)
        or len(migrated) > _LIMIT
        or any(
            not wire.DELEGATION_ID_V2_RE.fullmatch(did) for did in observed.keys() | migrated.keys()
        )
    ):
        raise ValueError("Invalid native grant history IDs")
    history = _History(migrated={did: _decode_pairs(item) for did, item in migrated.items()})
    for did, item in observed.items():
        if (
            not isinstance(item, list)
            or len(item) != 2
            or type(item[0]) is not int
            or not 0 < item[0] <= now
        ):
            raise ValueError("Invalid native grant observation time")
        pairs = _decode_pairs(item[1])
        if any(_expiry(hint[0]) > item[0] + _HINT_LIFETIME for hint in pairs.values()):
            raise ValueError("Native grant hint outlives its first observation")
        history.observed[did] = (item[0], pairs)
    history.check_bounds()
    return primary, history


def read_views(config_dir: Path, gate: Gate) -> Views:
    """Read the views from one atomic document, never merging across bindings."""
    now = time.time()
    try:
        if not gate.is_gen2 or access.gate(config_dir) != gate:
            return Views([], [], [])
        primary, history = _document(config_dir, gate, now=now)
        hints = history.live(now=now)
    except (ValueError, OverflowError, OSError):
        return Views([], [], [])
    if not primary:
        return Views([], [], [])
    rows, current = [], []
    for grant in primary:
        admitted = {
            v: hints.pop((grant.delegation_id, v))
            for v in grant.vault_ids
            if (grant.delegation_id, v) in hints
        }
        if admitted:
            rows.append(_preview_row(grant, admitted))
        current.extend(_as_grant(grant, grant.delegation_id, v, h) for v, h in admitted.items())
    retained = [_as_grant(primary[0], did, vault, hint) for (did, vault), hint in hints.items()]
    return Views(rows, current, retained)


def _as_grant(template: Grant, did: str, vault: str, hint: _Hint) -> Grant:
    expiry, write, ttl = hint
    return replace(
        template,
        delegation_id=did,
        vault_ids=(vault,),
        expires_at=expiry,
        write=write,
        max_share_ttl_seconds=ttl,
    )


def _preview_row(grant: Grant, hints: _Pairs) -> Grant:
    # The compatible grouped row cannot express mismatched pair hints. Never
    # spread write/TTL to a sibling; operations pick from exact pairs instead.
    modes = {(write, ttl) for _, write, ttl in hints.values()}
    write, ttl = next(iter(modes)) if len(modes) == 1 else (False, 0)
    return replace(
        grant,
        vault_ids=tuple(hints),
        expires_at=min((stamp for stamp, _, _ in hints.values()), key=_expiry),
        write=write,
        max_share_ttl_seconds=ttl,
    )


def _refine(
    history: _History, verified: list[Grant], proof: ReadEvidence, *, now: float
) -> list[Grant]:
    primary = []
    history.prune(now=now)
    first_observations: dict[str, int] = {}
    for (did, _), (seen, _) in proof.observations.items():
        first_observations[did] = min(first_observations.get(did, seen), seen)
    for grant in verified:
        did = grant.delegation_id
        first_seen, observed = history.observed.get(did, (first_observations[did], {}))
        horizon_unix = first_seen + _HINT_LIFETIME
        # A still-valid challenge issued near expiry cannot make this ID new
        # again (including when it mentions a previously unchecked scope).
        if now >= horizon_unix:
            continue
        horizon = datetime.fromtimestamp(horizon_unix, timezone.utc).isoformat()
        migrated = history.migrated.get(did, {})
        admitted = {}
        for vault in grant.vault_ids:
            # Read admission can reprioritize a known pair, but cannot attest
            # expiry or write/TTL. A grant ID's metadata is immutable at the
            # Authority: keep the first hint, including for a migrated pair.
            hint = observed.get(vault) or migrated.get(vault)
            if hint is None:
                hint = (
                    min(grant.expires_at, horizon, key=_expiry),
                    grant.write,
                    grant.max_share_ttl_seconds,
                )
                observed[vault] = hint
            if now < _expiry(hint[0]):
                admitted[vault] = hint
        if observed:
            history.observed[did] = (first_seen, observed)
        if admitted:
            primary.append(_preview_row(grant, admitted))
    history.prune(now=now)
    history.check_bounds()
    return primary


def commit(
    config_dir: Path,
    gate: Gate,
    revision: int,
    candidates: list[Grant],
    proof: ReadEvidence,
) -> list[Grant]:
    """Publish the view and history together; return only freshly verified rows."""
    if (
        not gate.is_gen2
        or not 1 <= len(candidates) <= _LIMIT
        or not all(_valid_grant(g, gate) for g in candidates)
        or len({g.delegation_id for g in candidates}) != len(candidates)
    ):
        return []
    # Like enrollment mutations, this commit nests locks grant -> HWM. Trust
    # verifiers release the HWM lock before taking any grant lock. Neither lock
    # is held for browser, standing, bootstrap or challenge I/O.
    with access._grant_lock(config_dir), trust._hwm_lock(config_dir):
        if access._read_grant_revision(config_dir) != revision or access.gate(config_dir) != gate:
            return []
        try:
            hwm = trust.read_hwm(config_dir)
            bootstrap = proof.bootstrap
            if (
                bootstrap.floor.global_generation != hwm.generation
                or bootstrap.krl.krl_epoch != hwm.krl_epoch
                or bootstrap.floor.serial != hwm.floor_serial
            ):
                return []
            now = time.time()
            verified = proof.verified(candidates, now=now)
            if not verified:
                return []
            _, history = _document(config_dir, gate, now=now)
            primary = _refine(history, verified, proof, now=now)
            if not primary:
                return []
            payload = access._grant_payload(primary[0], primary)
            payload[_HISTORY_KEY] = history.encode()
            access._advance_grant_revision(config_dir, revision)

            def proof_is_current() -> bool:
                now = time.time()
                return (
                    proof.verified(verified, now=now) == verified
                    and proof.verified(primary, now=now) == primary
                )

            def require_current() -> None:
                # Both fsyncs can block. With grant/HWM ownership still held,
                # check after staging and sample the clock after the reads.
                if (
                    access.gate(config_dir) != gate
                    or access._read_grant_revision(config_dir) != revision + 1
                    or not proof_is_current()
                ):
                    raise ValueError("Stale native grant publication")

            access._write_json(
                access.vault_dir(config_dir) / access.GRANT_NAME,
                payload,
                before_replace=require_current,
            )
            # A rename can itself cross the deadline. The published rows are
            # only lookup hints, and an expired proof cannot yield success.
            return primary if proof_is_current() else []
        except (ValueError, OverflowError, trust.TrustError):
            return []
