"""Whether this machine's agent may be OFFERED Vault access, and the cached grant.

THE OPERATOR'S CONSTRAINT. The vault capability is available only to a person
signed in to Radient AND on a Team plan, and it is advertised only when they
have access. So the ``secret`` tool's ``vault_resolve`` verb, its two
properties, the guide paragraph and the ``lop vault`` pointers all ask
:func:`gate` and nothing else. One answer, one rule.

THE GATE (zero network; every conjunct must hold; any failure reads CLOSED):

1. ``hub_org.eligibility.eligible_orgs`` — the existing Radient Team record
   (signed in, active membership, entitled plan).
2. A committed Team Bridge owner (``team_bridge.store.Store.active_owner_readonly``)
   whose tenant is among (1)'s orgs. Agent-server accepts an agent call only from
   the caller's OWN active endpoint in the vault's tenant (VAULT.md §6.20 item 5,
   step 6a, ``422 not_owned``), so no other endpoint could ever work.
3. This module's Vault record for that tenant and endpoint, written by
   :func:`refresh` from route 1: ``delegations_available`` (the deployment's dark
   gate, VAULT.md §6.12), ``eligible``, ``tenant_state == "enabled"`` and
   ``vault_principal.state == "approved"``. Route 1's ``eligible`` is the Vault
   service's own paid-Team decision, the same field the console reads, so the
   harness and the console cannot disagree about one organization.

While production's delegation port is unwired, route 1 answers
``delegations_available: false`` (or is not registered at all), so the gate stays
closed and nothing is advertised — the dark state, by construction.

REFRESH only at boundaries (sign-in and daemon start through
``hub_org.enrol.run_boundary``, TUI start, a 6 h TTL, ``lop vault status|connect``
forced, and a ``403 vault_not_available``/``plan_required`` that closes it at
once). Fail-closed reads mirror the hub record: no record, a record for another
Radient base, another tenant/endpoint, older than :data:`MAX_AGE_SECONDS`, or
corrupt.

THE GRANT CACHE (``agent_access.json``) holds the route-29 pickup — the
``vdl_`` id, its expiry and the (tenant, endpoint, fingerprint) it was selected
for. None of it is secret; the authority's verify of the agent proof is the only
check, so a stale or wrong id costs one ``403 delegation_required``, which clears
it. Two files rather than one so the refresh and the pickup never race a
read-modify-write over each other's keys.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from local_operator.vault_agent.client import VAULT_ID_RE

logger = logging.getLogger(__name__)

SCHEMA = 1
ELIGIBILITY_NAME = "eligibility.json"
GRANT_NAME = "agent_access.json"

#: Same horizon as the hub record: a plan lapse cannot keep the verb offered
#: indefinitely on a machine that never reaches a refresh boundary.
MAX_AGE_SECONDS = 7 * 24 * 3600
REFRESH_TTL_SECONDS = 6 * 3600
ERROR_BACKOFF_SECONDS = 30 * 60

#: Closed TTL bounds for expiring Vault items (matching UA MinItemTTL/MaxItemTTL).
MIN_ITEM_TTL_SECONDS = 60
MAX_ITEM_TTL_SECONDS = 30 * 24 * 3600


@dataclass(frozen=True)
class Gate:
    """An OPEN gate: the owner endpoint the agent proves as. Not secret."""

    tenant_id: str
    endpoint_id: str
    tenant_name: str


@dataclass(frozen=True)
class Grant:
    """The selected route-29 row, cached. Not secret.

    ``vault_ids``, ``tenant_wide``, ``write`` and ``max_share_ttl_seconds`` are
    additive (S-10) with backward-compatible defaults so an ``agent_access.json``
    written by an earlier build continues to load for read-only resolves.
    """

    delegation_id: str
    expires_at: str
    tenant_id: str
    endpoint_id: str
    key_fingerprint: str
    vault_ids: tuple[str, ...] = ()
    tenant_wide: bool = False
    write: bool = False
    max_share_ttl_seconds: int = 0


def vault_dir(config_dir: Path) -> Path:
    return Path(config_dir) / "vault"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    return data


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    # The hub record's writer (0700 dir, 0600 temp file, fsync, os.replace), not a
    # second spelling of it.
    from local_operator.hub_org.eligibility import _atomic_write

    _atomic_write(path, dict(payload, schema=SCHEMA))


def _configured_base_url(config_dir: Path) -> str:
    from local_operator.hub_org.eligibility import _configured_base_url as hub_base

    return hub_base(Path(config_dir))


def _owner(config_dir: Path) -> Any | None:
    from local_operator.team_bridge.store import Store

    return Store(Path(config_dir)).active_owner_readonly()


# -- the gate -------------------------------------------------------------------


def _record_open(
    data: Mapping[str, Any] | None, *, tenant_id: str, endpoint_id: str, base: str
) -> bool:
    if data is None:
        return False
    checked = data.get("checked_at")
    if not isinstance(checked, (int, float)) or time.time() - checked > MAX_AGE_SECONDS:
        return False
    return (
        data.get("base_url") == base
        and data.get("tenant_id") == tenant_id
        and data.get("endpoint_id") == endpoint_id
        and data.get("delegations_available") is True
        and data.get("eligible") is True
        and data.get("tenant_state") == "enabled"
        and data.get("principal_state") == "approved"
    )


def gate(config_dir: Path | None) -> Gate | None:
    """The open gate, or ``None`` (closed). Zero network; never raises."""

    if config_dir is None:
        return None
    try:
        return _gate(Path(config_dir))
    except Exception:  # noqa: BLE001 - a gate read must never break a session build
        logger.debug("vault agent gate read failed", exc_info=True)
        return None


def _gate(config_dir: Path) -> Gate | None:
    from local_operator.hub_org.eligibility import eligible_orgs

    orgs = {org.tenant_id: org for org in eligible_orgs(config_dir)}
    if not orgs:
        return None
    # The record before the owner: a JSON read is cheaper than opening SQLite,
    # and the record is absent on every machine that never ran a refresh.
    data = _read_json(vault_dir(config_dir) / ELIGIBILITY_NAME)
    if data is None:
        return None
    owner = _owner(config_dir)
    if owner is None or owner.tenant_id not in orgs:
        return None
    if not _record_open(
        data,
        tenant_id=owner.tenant_id,
        endpoint_id=owner.endpoint_id,
        base=_configured_base_url(config_dir),
    ):
        return None
    return Gate(
        tenant_id=owner.tenant_id,
        endpoint_id=owner.endpoint_id,
        tenant_name=orgs[owner.tenant_id].tenant_name,
    )


def is_open(config_dir: Path | None) -> bool:
    return gate(config_dir) is not None


# -- refresh (network) ------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """What a refresh learned, for ``lop vault status``/``connect`` to explain."""

    #: open | cached | signed_out | not_team | no_endpoint | unavailable |
    #: not_eligible | frozen | disabled | not_approved | error
    state: str
    tenant_id: str | None = None
    endpoint_id: str | None = None
    tenant_name: str | None = None


def _write_closed(config_dir: Path, **fields: Any) -> None:
    _write_json(
        vault_dir(config_dir) / ELIGIBILITY_NAME,
        {
            "base_url": _configured_base_url(config_dir),
            "checked_at": time.time(),
            "delegations_available": False,
            "eligible": False,
            **fields,
        },
    )


def close(config_dir: Path, *, reason: str) -> None:
    """Close the gate now (a server ``403 vault_not_available``/``plan_required``)."""

    with contextlib.suppress(Exception):
        _write_closed(Path(config_dir), closed_by=reason)


def refresh(config_dir: Path, *, boundary: str, force: bool = False) -> Observation:
    """Re-read route 1 for the owner tenant and rewrite the record. Never raises."""

    config_dir = Path(config_dir)
    try:
        return _refresh(config_dir, boundary=boundary, force=force)
    except Exception:  # noqa: BLE001 - boundaries must never fail on the gate
        logger.debug("vault agent gate refresh failed (%s)", boundary, exc_info=True)
        return Observation(state="error")


def _refresh(config_dir: Path, *, boundary: str, force: bool) -> Observation:
    from local_operator.hub_org import eligibility as hub

    path = vault_dir(config_dir) / ELIGIBILITY_NAME
    if not force:
        data = _read_json(path)
        if data is not None:
            now = time.time()
            checked = data.get("checked_at")
            failed = data.get("last_error_at")
            fresh = isinstance(checked, (int, float)) and now - checked < REFRESH_TTL_SECONDS
            backing_off = isinstance(failed, (int, float)) and now - failed < ERROR_BACKOFF_SECONDS
            if fresh or backing_off:
                current = gate(config_dir)
                return Observation(state="open" if current else "cached")

    base = _configured_base_url(config_dir)
    resolved = hub.person_client(config_dir, base)
    if resolved is None:
        _write_closed(config_dir)
        return Observation(state="signed_out")
    orgs = {org.tenant_id: org for org in hub.eligible_orgs(config_dir)}
    if not orgs:
        _write_closed(config_dir)
        return Observation(state="not_team")
    owner = _owner(config_dir)
    if owner is None or owner.tenant_id not in orgs:
        _write_closed(config_dir)
        return Observation(state="no_endpoint")

    from local_operator.vault_agent.client import VaultClient

    client = VaultClient.for_person(resolved[0])
    tenant = owner.tenant_id
    try:
        body = client.status(tenant)
    except Exception as exc:  # noqa: BLE001 - classified below
        status = getattr(exc, "status_code", None)
        if status == 404:
            # VAULT_ENABLED off: route 1 is not registered at all (VAULT.md
            # §6.12), which is the dark gate, not an outage.
            _write_closed(config_dir, tenant_id=tenant, endpoint_id=owner.endpoint_id)
            return Observation(state="unavailable", tenant_id=tenant)
        if status in (401, 403):
            _write_closed(config_dir, tenant_id=tenant, endpoint_id=owner.endpoint_id)
            return Observation(state="signed_out" if status == 401 else "not_eligible")
        data = _read_json(path) or {}
        data["last_error_at"] = time.time()
        _write_json(path, data)
        logger.debug("vault status read failed (%s)", boundary, exc_info=True)
        return Observation(state="error", tenant_id=tenant)

    org = next(
        (
            entry
            for entry in body.get("organizations") or []
            if isinstance(entry, Mapping) and entry.get("tenant_id") == tenant
        ),
        None,
    )
    principal = (org or {}).get("vault_principal")
    record = {
        "base_url": base,
        "checked_at": time.time(),
        "tenant_id": tenant,
        "endpoint_id": owner.endpoint_id,
        "delegations_available": body.get("delegations_available") is True,
        "eligible": bool(org) and org.get("eligible") is True,
        "tenant_state": (org or {}).get("tenant_state"),
        "principal_state": principal.get("state") if isinstance(principal, Mapping) else None,
        "last_error_at": None,
    }
    _write_json(path, record)
    name = orgs[tenant].tenant_name
    base_obs = {"tenant_id": tenant, "endpoint_id": owner.endpoint_id, "tenant_name": name}
    # Frozen and disabled first: route 1 answers a frozen tenant with
    # ``eligible:false`` too (VAULT.md §14), and "frozen" is the true reason.
    if record["tenant_state"] in ("frozen", "disabled"):
        return Observation(state=str(record["tenant_state"]), **base_obs)
    if not record["eligible"] or record["tenant_state"] == "not_available":
        return Observation(state="not_eligible", **base_obs)
    if record["tenant_state"] != "enabled" or record["principal_state"] != "approved":
        return Observation(state="not_approved", **base_obs)
    if not record["delegations_available"]:
        return Observation(state="unavailable", **base_obs)
    return Observation(state="open", **base_obs)


# -- the grant cache ------------------------------------------------------------


_ASCII_NONNEG_INT_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")


def _parse_max_share_ttl(raw: Any) -> int:
    """Parse ``max_share_ttl_seconds`` from cache or route-29 row. Fail closed on bad types."""

    if raw is None:
        return 0
    if isinstance(raw, bool):
        raise ValueError("max_share_ttl_seconds must be an integer")
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError("max_share_ttl_seconds must be non-negative")
        return raw
    if isinstance(raw, str) and _ASCII_NONNEG_INT_RE.fullmatch(raw):
        return int(raw)
    raise ValueError("max_share_ttl_seconds must be a non-negative integer")


def _parse_vault_ids(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)) and all(
        isinstance(v, str) and bool(VAULT_ID_RE.fullmatch(v)) for v in raw
    ):
        return tuple(raw)
    raise ValueError("vault_ids must be a list of valid vault IDs")


def _grant_from_mapping(
    data: Mapping[str, Any], *, default_tenant_id: str | None = None
) -> Grant | None:
    delegation_id = data.get("delegation_id")
    expires_at = data.get("expires_at")
    tenant_id = data.get("tenant_id") or default_tenant_id
    endpoint_id = data.get("endpoint_id")
    key_fingerprint = data.get("key_fingerprint")
    if not all(
        isinstance(field, str) and field
        for field in (delegation_id, expires_at, tenant_id, endpoint_id, key_fingerprint)
    ):
        return None
    tenant_wide_raw = data.get("tenant_wide", False)
    write_raw = data.get("write", False)
    if not isinstance(tenant_wide_raw, bool) or not isinstance(write_raw, bool):
        return None
    try:
        vault_ids = _parse_vault_ids(data.get("vault_ids"))
        max_share_ttl = _parse_max_share_ttl(data.get("max_share_ttl_seconds"))
    except ValueError:
        return None
    assert isinstance(delegation_id, str)
    assert isinstance(expires_at, str)
    assert isinstance(tenant_id, str)
    assert isinstance(endpoint_id, str)
    assert isinstance(key_fingerprint, str)
    return Grant(
        delegation_id=delegation_id,
        expires_at=expires_at,
        tenant_id=tenant_id,
        endpoint_id=endpoint_id,
        key_fingerprint=key_fingerprint,
        vault_ids=vault_ids,
        tenant_wide=tenant_wide_raw,
        write=write_raw,
        max_share_ttl_seconds=max_share_ttl,
    )


def _grant_to_dict(grant: Grant) -> dict[str, Any]:
    return {
        "delegation_id": grant.delegation_id,
        "expires_at": grant.expires_at,
        "tenant_id": grant.tenant_id,
        "endpoint_id": grant.endpoint_id,
        "key_fingerprint": grant.key_fingerprint,
        "vault_ids": list(grant.vault_ids),
        "tenant_wide": grant.tenant_wide,
        "write": grant.write,
        "max_share_ttl_seconds": grant.max_share_ttl_seconds,
    }


def read_grant(
    config_dir: Path, *, tenant_id: str, endpoint_id: str, fingerprint: str
) -> Grant | None:
    """The cached grant for EXACTLY this (tenant, endpoint, key), else ``None``."""

    data = _read_json(vault_dir(config_dir) / GRANT_NAME)
    if data is None:
        return None
    grant = _grant_from_mapping(data)
    if grant is None:
        return None
    if (grant.tenant_id, grant.endpoint_id, grant.key_fingerprint) != (
        tenant_id,
        endpoint_id,
        fingerprint,
    ):
        return None
    if grant_expired(grant):
        return None
    return grant


def read_grants(
    config_dir: Path, *, tenant_id: str, endpoint_id: str, fingerprint: str
) -> list[Grant]:
    """All unexpired cached grants for EXACTLY this ``(tenant, endpoint, key)``.

    Falls back to the single primary grant when reading an older
    ``agent_access.json`` that has no ``grants`` list.
    """

    data = _read_json(vault_dir(config_dir) / GRANT_NAME)
    if data is None:
        return []
    raw_list = data.get("grants")
    if isinstance(raw_list, list):
        found: list[Grant] = []
        seen: set[str] = set()
        for entry in raw_list:
            if not isinstance(entry, Mapping):
                continue
            grant = _grant_from_mapping(entry)
            if grant is None:
                continue
            if (grant.tenant_id, grant.endpoint_id, grant.key_fingerprint) != (
                tenant_id,
                endpoint_id,
                fingerprint,
            ):
                continue
            if grant_expired(grant) or grant.delegation_id in seen:
                continue
            seen.add(grant.delegation_id)
            found.append(grant)
        if found:
            return found
    primary = read_grant(
        config_dir, tenant_id=tenant_id, endpoint_id=endpoint_id, fingerprint=fingerprint
    )
    return [primary] if primary is not None else []


def has_cached_scope(config_dir: Path) -> bool:
    """Whether ``agent_access.json`` carries the S-10 scope metadata fields."""

    data = _read_json(vault_dir(config_dir) / GRANT_NAME)
    return data is not None and isinstance(data.get("write"), bool)


def parse_instant(stamp: str) -> datetime | None:
    """An RFC 3339 instant as an aware datetime, or ``None`` when unparseable.

    VAULT.md stamps every instant in UTC. A stamp WITHOUT an offset is therefore
    read as UTC, never as this machine's local time: ``datetime.timestamp()`` on
    a naive value would silently shift an expiry by the local UTC offset, which
    both mis-ranks the route-29 pickup and mis-reports when access ends.
    """

    try:
        when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when


def grant_expired(grant: Grant, now: float | None = None) -> bool:
    """Whether the cached expiry has passed. A display aid only: the authority's
    clock decides, and an unparseable value reads as expired (fail closed)."""

    when = parse_instant(grant.expires_at)
    if when is None:
        return True
    return (time.time() if now is None else now) >= when.timestamp()


def write_grant(config_dir: Path, grant: Grant, *, grants: Sequence[Grant] | None = None) -> None:
    payload = _grant_to_dict(grant)
    if grants is not None:
        payload["grants"] = [_grant_to_dict(item) for item in grants]
    _write_json(vault_dir(config_dir) / GRANT_NAME, payload)


def clear_grant(config_dir: Path) -> None:
    with contextlib.suppress(OSError):
        (vault_dir(config_dir) / GRANT_NAME).unlink()


def select_grants(
    rows: Sequence[Mapping[str, Any]], *, tenant_id: str, endpoint_id: str, fingerprint: str
) -> list[Grant]:
    """Every ``live`` route-29 row whose ``tenant_id``, ``endpoint_id``, and
    ``key_fingerprint`` equal ours byte for byte, ordered latest ``expires_at`` first."""

    ranked: list[tuple[float, Grant]] = []
    for row in rows:
        if row.get("state") != "live":
            continue
        if row.get("endpoint_id") != endpoint_id or row.get("key_fingerprint") != fingerprint:
            continue
        grant = _grant_from_mapping(row, default_tenant_id=tenant_id)
        if grant is None:
            continue
        # Reject foreign-tenant rows even if they somehow share endpoint_id + fingerprint.
        if grant.tenant_id != tenant_id:
            continue
        when = parse_instant(grant.expires_at)
        if when is None:
            continue
        ranked.append((when.timestamp(), grant))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [grant for _, grant in ranked]


def select_grant(
    rows: Sequence[Mapping[str, Any]], *, tenant_id: str, endpoint_id: str, fingerprint: str
) -> Grant | None:
    """VAULT.md §6.20's pickup: the ``live`` row whose ``endpoint_id`` AND
    ``key_fingerprint`` equal ours byte for byte; with several, the latest
    ``expires_at``. Selection, not verification (the authority verifies)."""

    grants = select_grants(
        rows, tenant_id=tenant_id, endpoint_id=endpoint_id, fingerprint=fingerprint
    )
    return grants[0] if grants else None


def grant_allows_read(
    grant: Grant,
    *,
    vault_id: str,
    tenant_id: str | None = None,
    endpoint_id: str | None = None,
    fingerprint: str | None = None,
    now: float | None = None,
) -> bool:
    """Whether ``grant`` permits an agent-delegated ``resolve`` for ``vault_id``.

    Both read-only and read+write delegations permit reads, provided the grant
    is live, matches any supplied ``(tenant_id, endpoint_id, fingerprint)``
    binding, has a non-empty ``delegation_id``, and covers a valid ``vlt_``
    ``vault_id`` either explicitly or via ``tenant_wide``. Empty ``vault_ids``
    with ``tenant_wide=False`` fails closed.
    """

    if not isinstance(vault_id, str) or not VAULT_ID_RE.fullmatch(vault_id):
        return False
    if not isinstance(grant.delegation_id, str) or not grant.delegation_id:
        return False
    if tenant_id is not None and grant.tenant_id != tenant_id:
        return False
    if endpoint_id is not None and grant.endpoint_id != endpoint_id:
        return False
    if fingerprint is not None and grant.key_fingerprint != fingerprint:
        return False
    if grant_expired(grant, now=now):
        return False
    return vault_id in grant.vault_ids or grant.tenant_wide


def select_read_grant(
    grants: Sequence[Grant],
    *,
    vault_id: str,
    tenant_id: str | None = None,
    endpoint_id: str | None = None,
    fingerprint: str | None = None,
    now: float | None = None,
) -> Grant | None:
    """Select the best live grant covering ``vault_id`` for reads.

    Prefers an explicit ``vault_id in grant.vault_ids`` match over a
    ``tenant_wide`` fallback (least privilege), then latest ``expires_at``,
    with ``delegation_id`` as a deterministic tie-breaker.
    """

    best_key: tuple[int, float, str] | None = None
    best_grant: Grant | None = None
    for grant in grants:
        if not grant_allows_read(
            grant,
            vault_id=vault_id,
            tenant_id=tenant_id,
            endpoint_id=endpoint_id,
            fingerprint=fingerprint,
            now=now,
        ):
            continue
        when = parse_instant(grant.expires_at)
        if when is None:
            continue
        exact = 1 if vault_id in grant.vault_ids else 0
        rank = (exact, when.timestamp(), grant.delegation_id)
        if best_key is None or rank > best_key:
            best_key = rank
            best_grant = grant
    return best_grant


def live_write_vault_ids(grants: Sequence[Grant], *, now: float | None = None) -> tuple[str, ...]:
    """Sorted unique vault IDs covered by live, explicit-vault write grants.

    Tenant-wide grants are excluded because write grants are never tenant-wide.
    Entries failing ``VAULT_ID_RE`` are excluded as defense in depth.
    """

    seen: set[str] = set()
    for grant in grants:
        if grant_expired(grant, now=now):
            continue
        if not grant.write or grant.tenant_wide:
            continue
        for vid in grant.vault_ids:
            if isinstance(vid, str) and VAULT_ID_RE.fullmatch(vid):
                seen.add(vid)
    return tuple(sorted(seen))


def default_share_ttl(grant: Grant) -> int | None:
    """Default ``ttl_seconds`` for ``grant`` when the caller omits ``ttl_seconds``.

    Returns ``0`` (durable) when ``max_share_ttl_seconds == 0``. When the grant
    caps item lifetime (e.g. the console's 24h default ``86_400``), defaults to
    that cap (clamped to ``MAX_ITEM_TTL_SECONDS``) rather than colliding with
    ``0`` (durable). Returns ``None`` if a malformed cap is below
    ``MIN_ITEM_TTL_SECONDS`` and cannot permit any item.
    """

    if grant.max_share_ttl_seconds == 0:
        return 0
    if grant.max_share_ttl_seconds < MIN_ITEM_TTL_SECONDS:
        return None
    return min(grant.max_share_ttl_seconds, MAX_ITEM_TTL_SECONDS)


def grant_allows_share(
    grant: Grant, *, vault_id: str, ttl_seconds: int, now: float | None = None
) -> bool:
    """Whether ``grant`` permits an agent-delegated ``item.create`` for
    ``(vault_id, ttl_seconds)`` (S-10).

    Write grants are NEVER tenant-wide: only explicit ``vault_ids`` with
    ``write=True`` qualify. When ``max_share_ttl_seconds > 0``, durable items
    (``ttl_seconds == 0``) are refused — only expiring items in
    ``[MIN_ITEM_TTL_SECONDS, max_share_ttl_seconds]`` are allowed.
    """

    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int):
        return False
    if not isinstance(vault_id, str) or not VAULT_ID_RE.fullmatch(vault_id):
        return False
    if not isinstance(grant.delegation_id, str) or not grant.delegation_id:
        return False
    if grant_expired(grant, now=now):
        return False
    if not grant.write or grant.tenant_wide:
        return False
    if vault_id not in grant.vault_ids:
        return False
    if ttl_seconds != 0 and not (MIN_ITEM_TTL_SECONDS <= ttl_seconds <= MAX_ITEM_TTL_SECONDS):
        return False
    if grant.max_share_ttl_seconds == 0:
        return True
    return MIN_ITEM_TTL_SECONDS <= ttl_seconds <= grant.max_share_ttl_seconds


def select_write_grant(
    grants: Sequence[Grant], *, vault_id: str, ttl_seconds: int, now: float | None = None
) -> Grant | None:
    """Select the live write-capable grant matching ``(vault_id, ttl_seconds)``
    with the latest ``expires_at``, or ``None`` if none qualifies (S-10)."""

    best_key: tuple[float, str] | None = None
    best_grant: Grant | None = None
    for grant in grants:
        if not grant_allows_share(grant, vault_id=vault_id, ttl_seconds=ttl_seconds, now=now):
            continue
        when = parse_instant(grant.expires_at)
        if when is None:
            continue
        rank = (when.timestamp(), grant.delegation_id)
        if best_key is None or rank > best_key:
            best_key = rank
            best_grant = grant
    return best_grant


def select_default_write_grant(
    grants: Sequence[Grant], *, vault_id: str, now: float | None = None
) -> tuple[Grant, int] | None:
    """Select the live write grant for ``vault_id`` with the latest ``expires_at``
    and return ``(grant, default_ttl_seconds)`` for omitted-TTL shares."""

    best_key: tuple[float, str] | None = None
    best_pair: tuple[Grant, int] | None = None
    for grant in grants:
        ttl = default_share_ttl(grant)
        if ttl is None:
            continue
        if not grant_allows_share(grant, vault_id=vault_id, ttl_seconds=ttl, now=now):
            continue
        when = parse_instant(grant.expires_at)
        if when is None:
            continue
        rank = (when.timestamp(), grant.delegation_id)
        if best_key is None or rank > best_key:
            best_key = rank
            best_pair = (grant, ttl)
    return best_pair


def select_write_grant_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    tenant_id: str,
    endpoint_id: str,
    fingerprint: str,
    vault_id: str,
    ttl_seconds: int,
    now: float | None = None,
) -> Grant | None:
    """Select the best matching live write grant directly from route-29 rows."""

    grants = select_grants(
        rows, tenant_id=tenant_id, endpoint_id=endpoint_id, fingerprint=fingerprint
    )
    return select_write_grant(grants, vault_id=vault_id, ttl_seconds=ttl_seconds, now=now)
