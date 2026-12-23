"""Whether this machine's agent may be OFFERED Vault access, and the cached grant.

THE OPERATOR'S CONSTRAINT. The vault capability is available only to a person
signed in to Radient AND on a Team plan, and it is advertised only when they
have access. So the ``secret`` tool's ``vault_resolve`` verb, its two
properties, the guide paragraph and the ``lop vault`` pointers all ask
:func:`gate` and nothing else. One answer, one rule.

THE GATE (zero network; every conjunct must hold; any failure reads CLOSED).

Gen 2 requires a verified active Authority enrollment and a matching, fresh
person-authenticated Team Vault status in Gen 2 console custody. The legacy
principal is display-only for that path, and legacy delegations cannot open it.

Gen 1 retains these three requirements:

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
   service's own Team-entitlement decision, the same field the console reads, so
   the harness and the console cannot disagree about one organization.

While production's delegation port is unwired, route 1 answers
``delegations_available: false`` (or is not registered at all), so the gate stays
closed and nothing is advertised — the dark state, by construction.

REFRESH only at boundaries (sign-in and daemon start through
``hub_org.enrol.run_boundary``, TUI start, a 6 h TTL, ``lop vault status|connect``
forced, and a ``403 vault_not_available``/``plan_required``/``team_trial_ended``
that closes it at once). Fail-closed reads mirror the hub record: no record, a record for another
Radient base, another tenant/endpoint, older than :data:`MAX_AGE_SECONDS`, or
corrupt.

THE GRANT CACHE (``agent_access.json``) holds Console handoff candidates (Gen 2)
or the route-29 pickup (Gen 1). Gen 2's primary view is separate from local
history of previously observed pairs. Neither is operation-time authorization;
an unsigned denial or omission cannot identify a permanently invalid pair.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import stat
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence

from local_operator.vault_agent import wire
from local_operator.vault_agent.client import VAULT_ID_RE

if TYPE_CHECKING:
    from local_operator.hub_org.eligibility import TeamRead
    from local_operator.vault_agent import trust

logger = logging.getLogger(__name__)

SCHEMA = 1
ELIGIBILITY_NAME = "eligibility.json"
GRANT_NAME = "agent_access.json"
_GRANT_REVISION_NAME = "agent_access_revision.json"
_DEVICE_REVISION_NAME = "device_lifecycle_revision.json"
_GRANT_LOCK_NAME = "agent_access.lock"
_GRANT_THREAD_LOCK = threading.Lock()
_SIGNER_LIFECYCLE_LOCK_NAME = ".signer_lifecycle.lock"
_SIGNER_LIFECYCLE_THREAD_LOCK = threading.Lock()
ENROLLMENT_NAME = "enrollment.json"
LOCAL_STOP_NAME = "local_stop.json"

_NATIVE_ENROLLMENT_GENERATION = 2
_VALID_ENDPOINT_STATES = frozenset({"active", "paused", "revoked"})

#: Same horizon as the hub record: a plan lapse cannot keep the verb offered
#: indefinitely on a machine that never reaches a refresh boundary.
MAX_AGE_SECONDS = 7 * 24 * 3600
REFRESH_TTL_SECONDS = 6 * 3600
ERROR_BACKOFF_SECONDS = 30 * 60

#: Closed TTL bounds for expiring Vault items (matching UA MinItemTTL/MaxItemTTL).
MIN_ITEM_TTL_SECONDS = 60
MAX_ITEM_TTL_SECONDS = 30 * 24 * 3600


@dataclass(frozen=True)
class Enrollment:
    """Gen 2 Authority-owned endpoint enrolment record, keyed by ``eid`` (``vep_...``).

    Team Bridge's ``bep_...`` is demoted to ``claimed_bridge_hint`` (unverified
    metadata only — never an authorizing identifier).
    """

    eid: str
    tenant_id: str
    ae: int
    row_rev: int
    tm_inc: int
    generation: int
    key_fingerprint: str
    state: str = "active"
    label: str = ""
    claimed_bridge_hint: str = ""
    authority_time: int = 0
    krl_epoch: int = 0
    floor_serial: int = 0


@dataclass(frozen=True)
class Gate:
    """An OPEN gate: the endpoint the agent proves as. Not secret.

    In Gen 2 v2.1, ``endpoint_id`` is the Authority-minted ``eid`` (``vep_...``),
    ``generation >= 2``, and ``ae``/``row_rev`` carry the Authority-signed epochs.
    In explicit Gen 1 mode, ``generation == 1`` and ``endpoint_id`` is ``bep_...``.
    """

    tenant_id: str
    endpoint_id: str
    tenant_name: str
    generation: int = 1
    ae: int = 0
    row_rev: int = 0
    claimed_bridge_hint: str = ""
    tm_inc: int = 0
    key_fingerprint: str = ""

    @property
    def is_gen2(self) -> bool:
        return self.generation >= 2 and bool(wire.ENDPOINT_ID_V2_RE.fullmatch(self.endpoint_id))


@dataclass(frozen=True)
class Grant:
    """The selected delegation grant, cached. Not secret.

    Gen 2 grants bind to ``{eid, ae}``, carry ``generation >= 2``, and NEVER
    accept ``tenant_wide=True``. Additive fields default to Gen 1 values so
    pre-existing Gen 1 ``agent_access.json`` files continue to load in explicit
    Gen 1 mode.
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
    ae: int = 0
    tm_inc: int = 0
    generation: int = 1

    @property
    def is_gen2(self) -> bool:
        return self.generation >= 2 or bool(wire.ENDPOINT_ID_V2_RE.fullmatch(self.endpoint_id))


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


def _write_json(
    path: Path, payload: Mapping[str, Any], *, before_replace: Callable[[], None] | None = None
) -> None:
    # The hub record's writer (0700 dir, 0600 temp file, fsync, os.replace), not a
    # second spelling of it.
    from local_operator.hub_org.eligibility import _atomic_write

    _atomic_write(path, dict(payload, schema=SCHEMA), before_replace=before_replace)


@contextlib.contextmanager
def _signer_lifecycle_lock(config_dir: Path) -> Iterator[None]:
    """Serialize guided staging with disconnect, even if grant state is inaccessible."""
    from local_operator.secrets.keys import secrets_dir
    from local_operator.vault_agent.trust import _file_lock

    # Beside the encrypted store, the lock can be created for a pre-existing
    # signer even when the separate grant/HWM directory is read-only. Guided
    # publication and disconnect both take it before grant, then HWM.
    with (
        _SIGNER_LIFECYCLE_THREAD_LOCK,
        _file_lock(secrets_dir(config_dir) / _SIGNER_LIFECYCLE_LOCK_NAME),
    ):
        yield


@contextlib.contextmanager
def _grant_lock(config_dir: Path) -> Iterator[None]:
    from local_operator.vault_agent.trust import _file_lock

    with _GRANT_THREAD_LOCK, _file_lock(vault_dir(config_dir) / _GRANT_LOCK_NAME):
        yield


def _read_grant_revision(config_dir: Path) -> int:
    return _read_revision(vault_dir(config_dir) / _GRANT_REVISION_NAME)


def _read_device_revision(config_dir: Path) -> int:
    # Called under the grant lock. Existing installations start at zero even
    # with a populated grant cache; their actual stop marker still vetoes use.
    return _read_revision(vault_dir(config_dir) / _DEVICE_REVISION_NAME)


def _read_revision(path: Path) -> int:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return 0  # Pre-CAS installations have no revision until the first mutation.
    # Only absence is revision zero: a dangling link or non-file must not make
    # an old attempt current or block the locked reader indefinitely.
    if not stat.S_ISREG(info.st_mode):
        raise OSError("Invalid grant cache revision")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate grant cache revision field")
        return data

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with os.fdopen(os.open(path, flags), encoding="utf-8") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(info, opened):
                raise OSError("Invalid grant cache revision")
            raw = json.load(handle, object_pairs_hook=unique_object)
    except (ValueError, RecursionError) as exc:
        raise OSError("Invalid grant cache revision") from exc
    if (
        not isinstance(raw, dict)
        or raw.keys() != {"schema", "revision"}
        or type(raw["schema"]) is not int
        or raw["schema"] != SCHEMA
        or type(raw["revision"]) is not int
        or raw["revision"] < 1
    ):
        raise OSError("Invalid grant cache revision")
    return raw["revision"]


def grant_cache_revision(config_dir: Path) -> int:
    """Take a coherent CAS snapshot before making any network request."""
    with _grant_lock(config_dir):
        return _read_grant_revision(config_dir)


def _advance_device_lifecycle(config_dir: Path) -> None:
    # Stop/resume and disconnect invalidate BOTH in-flight grant writes and
    # transfer signers. Ordinary grant/enrollment CAS changes only the former.
    # Persist both counters under the lock. A stop writes its fail-closed
    # marker first; a resume clears it only after both counters advance, so
    # a partial failure can only deny or invalidate an extra attempt.
    _advance_grant_revision(config_dir, _read_grant_revision(config_dir))
    _advance_revision(
        vault_dir(config_dir) / _DEVICE_REVISION_NAME, _read_device_revision(config_dir)
    )


def _advance_grant_revision(config_dir: Path, revision: int) -> None:
    _advance_revision(vault_dir(config_dir) / _GRANT_REVISION_NAME, revision)


def _advance_revision(path: Path, revision: int) -> None:
    # Persist the revision before touching the cache, including when deleting an
    # absent cache. A crash can invalidate an attempt, but cannot hide a write or
    # make a delete/recreate indistinguishable from the old snapshot (ABA).
    _write_json(path, {"revision": revision + 1})
    if os.name != "nt":  # Windows has no portable directory fsync.
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _configured_base_url(config_dir: Path) -> str:
    from local_operator.hub_org.eligibility import _configured_base_url as hub_base

    return hub_base(Path(config_dir))


def _owner(config_dir: Path) -> Any | None:
    from local_operator.team_bridge.store import Store

    return Store(Path(config_dir)).active_owner_readonly()


def read_claimed_bridge_hint(config_dir: Path) -> str:
    """Best-effort Team Bridge ``bep_`` read, demoted to unverified hint only."""

    try:
        owner = _owner(config_dir)
    except Exception:  # noqa: BLE001 - hint is purely advisory
        return ""
    raw = getattr(owner, "endpoint_id", None) if owner is not None else None
    if isinstance(raw, str) and wire.BRIDGE_HINT_RE.fullmatch(raw):
        return raw
    return ""


# -- local device stop (Annex §A6.1: device-only, zero Authority writes) --------


def is_locally_stopped(config_dir: Path) -> bool:
    """True when the operator ran ``lop vault stop`` / ``lop vault pause --local``."""

    path = vault_dir(Path(config_dir)) / LOCAL_STOP_NAME
    if not path.exists():
        return False
    data = _read_json(path)
    # Fail closed if the local-stop marker file exists but is unreadable/corrupt.
    if data is None:
        return True
    return bool(data.get("stopped", True))


def set_local_stop(config_dir: Path, stopped: bool) -> None:
    """Persist or clear the local-only stop state (never writes to Authority)."""
    with _grant_lock(config_dir):
        if stopped != is_locally_stopped(config_dir):
            if stopped:
                # An opt-out must remain effective even when a damaged revision
                # prevents its counter update. A crash here fails closed.
                _set_local_stop_unlocked(config_dir, True)
                _advance_device_lifecycle(config_dir)
            else:
                # Never resume until both counters have advanced; otherwise an
                # old transfer attempt could become current again.
                _advance_device_lifecycle(config_dir)
                _set_local_stop_unlocked(config_dir, False)


def _set_local_stop_unlocked(
    config_dir: Path, stopped: bool, *, strict_clear: bool = False
) -> None:
    path = vault_dir(config_dir) / LOCAL_STOP_NAME
    if stopped:
        _write_json(path, {"stopped": True, "stopped_at": int(time.time())})
    else:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            if strict_clear:
                raise


# -- Gen 2 Authority enrolment record (keyed by ``eid`` = ``vep_...``) ----------

# In-memory additions to Enrollment must not implicitly change a disk schema.
_ENROLLMENT_FIELDS = frozenset(
    {
        "eid",
        "tenant_id",
        "ae",
        "row_rev",
        "tm_inc",
        "generation",
        "key_fingerprint",
        "state",
        "label",
        "claimed_bridge_hint",
        "authority_time",
        "krl_epoch",
        "floor_serial",
    }
)


def _enrollment_payload(enrollment: Enrollment) -> dict[str, Any]:
    return {key: getattr(enrollment, key) for key in _ENROLLMENT_FIELDS}


def _enrollment_from_mapping(
    data: Mapping[str, Any], *, complete: bool = False
) -> Enrollment | None:
    # Only the legacy sidecar may supply defaults for fields older clients omitted.
    if complete and data.keys() != _ENROLLMENT_FIELDS:
        return None
    eid = data.get("eid")
    tenant_id = data.get("tenant_id")
    key_fingerprint = data.get("key_fingerprint")
    state = data.get("state")
    if not isinstance(eid, str) or not wire.ENDPOINT_ID_V2_RE.fullmatch(eid):
        return None
    if not isinstance(tenant_id, str) or not tenant_id:
        return None
    if not isinstance(key_fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", key_fingerprint):
        return None
    if not isinstance(state, str) or state not in _VALID_ENDPOINT_STATES:
        return None
    ae = data.get("ae")
    row_rev = data.get("row_rev")
    tm_inc = data.get("tm_inc", 0)
    generation = data.get("generation", 2)
    authority_time = data.get("authority_time", 0)
    krl_epoch = data.get("krl_epoch", 0)
    floor_serial = data.get("floor_serial", 0)
    for num in (ae, row_rev, tm_inc, generation, authority_time, krl_epoch, floor_serial):
        if isinstance(num, bool) or not isinstance(num, int) or num < 0:
            return None
        # The complete snapshot projects a signed receipt, not unconstrained
        # JSON integers. Keep the historical schema-1 sidecar acceptance here.
        if complete and num > wire._U64_MAX:
            return None
    assert isinstance(ae, int) and isinstance(row_rev, int) and isinstance(generation, int)
    assert isinstance(tm_inc, int) and isinstance(authority_time, int)
    assert isinstance(krl_epoch, int) and isinstance(floor_serial, int)
    if ae < 1 or row_rev < 1 or generation < 2:
        return None
    label = data.get("label", "")
    hint = data.get("claimed_bridge_hint", "")
    if not isinstance(label, str) or not isinstance(hint, str):
        return None
    return Enrollment(
        eid=eid,
        tenant_id=tenant_id,
        ae=ae,
        row_rev=row_rev,
        tm_inc=tm_inc,
        generation=generation,
        key_fingerprint=key_fingerprint,
        state=state,
        label=label,
        claimed_bridge_hint=hint,
        authority_time=authority_time,
        krl_epoch=krl_epoch,
        floor_serial=floor_serial,
    )


def _legacy_enrollment_present(config_dir: Path) -> bool:
    try:
        (vault_dir(config_dir) / ENROLLMENT_NAME).lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        from local_operator.vault_agent import trust

        raise trust._unreadable_hwm() from exc
    return True


def _read_enrollment_state(config_dir: Path) -> tuple[trust.TrustHWM, Enrollment | None, bool]:
    """Read HWM, enrollment and legacy veto from the same committed state on schema 2."""
    from local_operator.vault_agent import trust

    snapshot = trust._read_hwm_snapshot(config_dir)
    if snapshot.schema == trust._HWM_ENVELOPE_SCHEMA:
        return snapshot.hwm, snapshot.enrollment, True
    present = _legacy_enrollment_present(config_dir)
    data = _read_json(vault_dir(config_dir) / ENROLLMENT_NAME) if present else None
    enr = _enrollment_from_mapping(data) if data is not None else None
    return snapshot.hwm, enr, present or snapshot.hwm.generation >= 2


def read_enrollment(config_dir: Path, *, check_hwm: bool = True) -> Enrollment | None:
    """Read Gen 2 enrolment; status may skip freshness, never snapshot validation."""
    from local_operator.vault_agent import trust

    try:
        hwm, enr, _ = _read_enrollment_state(config_dir)
    except trust.TrustError:
        return None
    if (
        check_hwm
        and enr is not None
        and (
            hwm.generation > enr.generation
            or hwm.endpoint_row_revs.get(enr.eid, 0) > enr.row_rev
            or hwm.endpoint_ae.get(enr.eid, 0) > enr.ae
        )
    ):
        return None
    return enr


def write_enrollment(config_dir: Path, enrollment: Enrollment) -> None:
    from local_operator.vault_agent import trust

    if not wire.ENDPOINT_ID_V2_RE.fullmatch(enrollment.eid):
        raise ValueError("enrollment eid must be an Authority vep_<32 hex> id")
    payload = _enrollment_payload(enrollment)
    # Same lock order as native grant publication. A trust advance must not
    # overwrite a newer enrollment, and an enrollment write cannot lower HWMs.
    with _grant_lock(config_dir), trust._hwm_lock(config_dir):
        snapshot = trust._read_hwm_snapshot(config_dir)
        embedded = snapshot.schema == trust._HWM_ENVELOPE_SCHEMA
        if embedded and (
            _enrollment_from_mapping(payload, complete=True) is None
            or not trust._hwm_covers_enrollment(snapshot.hwm, enrollment)
        ):
            raise trust._unreadable_hwm()
        _advance_grant_revision(config_dir, _read_grant_revision(config_dir))
        if embedded:
            trust._write_hwm(config_dir, replace(snapshot, enrollment=enrollment))
        else:
            _write_json(vault_dir(config_dir) / ENROLLMENT_NAME, payload)


def _clear_enrollment_unlocked(config_dir: Path, snapshot: trust._HwmSnapshot) -> None:
    from local_operator.vault_agent import trust

    if snapshot.schema == trust._HWM_ENVELOPE_SCHEMA:
        if snapshot.enrollment is not None:
            trust._write_hwm(config_dir, replace(snapshot, enrollment=None))
    else:
        (vault_dir(config_dir) / ENROLLMENT_NAME).unlink(missing_ok=True)


def clear_enrollment(config_dir: Path) -> None:
    from local_operator.vault_agent import trust

    with _grant_lock(config_dir), trust._hwm_lock(config_dir):
        snapshot = trust._read_hwm_snapshot(config_dir)
        _advance_grant_revision(config_dir, _read_grant_revision(config_dir))
        _clear_enrollment_unlocked(config_dir, snapshot)


class _DeviceAccessCleanupError(Exception):
    """The signer sweep completed but forgetting the local access state did not."""

    def __init__(self, removed: int) -> None:
        super().__init__()
        self.removed = removed


def clear_device_access(config_dir: Path) -> int:
    """Erase all signers and forget local access without ever resetting HWMs."""
    from local_operator.vault_agent import keys, trust

    with _signer_lifecycle_lock(config_dir):
        # Erasure must not depend on being able to lock or read grant state.
        # Hold the lifecycle lock until cleanup finishes so guided staging
        # cannot introduce a signer between the sweep and revision advance.
        removed = keys.delete_all_seeds(config_dir)
        try:
            with _grant_lock(config_dir):
                # Invalidate in-flight publications even if enrollment ownership
                # is unclear. Neither the cache nor its CAS counter decides it.
                _advance_device_lifecycle(config_dir)
                (vault_dir(config_dir) / GRANT_NAME).unlink(missing_ok=True)
                # Layout changes require the grant lock; an HWM-only advance retains
                # the existing schema. A known legacy layout needs no HWM lock to
                # unlink its sidecar, whose contents need not be readable.
                snapshot = trust._read_hwm_snapshot(config_dir)
                if snapshot.schema == trust.HWM_SCHEMA:
                    _clear_enrollment_unlocked(config_dir, snapshot)
                else:
                    with trust._hwm_lock(config_dir):
                        # An HWM advance may have committed since the layout read.
                        snapshot = trust._read_hwm_snapshot(config_dir)
                        if snapshot.schema != trust._HWM_ENVELOPE_SCHEMA:
                            raise trust._unreadable_hwm()
                        _clear_enrollment_unlocked(config_dir, snapshot)
                # Clear the stop only after the entire access cleanup succeeded.
                _set_local_stop_unlocked(config_dir, False, strict_clear=True)
        except Exception as exc:
            raise _DeviceAccessCleanupError(removed) from exc
        return removed


def clear_eligibility(config_dir: Path) -> None:
    """Remove cached ``eligibility.json`` so a fresh enrolment is not masked by stale state."""

    with contextlib.suppress(OSError):
        (vault_dir(Path(config_dir)) / ELIGIBILITY_NAME).unlink()


def is_floor_pinned_gen2(config_dir: Path) -> bool:
    """True when persisted HWMs or enrolment pin this device to Generation >= 2."""

    from local_operator.vault_agent import trust

    try:
        return _legacy_enrollment_present(config_dir) or trust.read_hwm(config_dir).generation >= 2
    except trust.TrustError:
        # Fail closed: corrupt HWM never permits Gen 1 fallback.
        return True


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


def _native_enrollment(enr: Enrollment | None, hwm: trust.TrustHWM) -> Enrollment | None:
    if enr is None or enr.generation != _NATIVE_ENROLLMENT_GENERATION:
        return None
    # Only a verified Authority endpoint receipt pins BOTH per-eid values.
    # A missing HWM is not evidence, and an older enrollment cannot be reused.
    if (
        hwm.generation != enr.generation
        or hwm.endpoint_row_revs.get(enr.eid) != enr.row_rev
        or hwm.endpoint_ae.get(enr.eid) != enr.ae
    ):
        return None
    return enr


def _native_binding(enr: Enrollment) -> dict[str, Any]:
    return {
        "tenant_id": enr.tenant_id,
        "endpoint_id": enr.eid,
        "enrollment_generation": enr.generation,
        "enrollment_ae": enr.ae,
        "enrollment_tm_inc": enr.tm_inc,
        "enrollment_row_rev": enr.row_rev,
        "enrollment_fingerprint": enr.key_fingerprint,
    }


def _matches_native_binding(data: Mapping[str, Any], enr: Enrollment) -> bool:
    return all(
        type(data.get(key)) is type(value) and data.get(key) == value
        for key, value in _native_binding(enr).items()
    )


def _native_recent(value: Any, *, now: float, seconds: int) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= now - value < seconds
    )


def _native_record_open(data: Mapping[str, Any], enr: Enrollment, base: str) -> bool:
    return (
        _native_recent(data.get("checked_at"), now=time.time(), seconds=REFRESH_TTL_SECONDS)
        and data.get("base_url") == base
        and _matches_native_binding(data, enr)
        and data.get("native_custody") is True
        and data.get("eligible") is True
        and data.get("tenant_state") == "enabled"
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


def _account_matches(config_dir: Path, data: Mapping[str, Any]) -> bool:
    from local_operator.hub_org.eligibility import read_record

    # Older records predate desktop binding. A bound result, however, is
    # never evidence for another member of the very same Team and device.
    if "account_id" not in data:
        return True
    return bool(data["account_id"]) and data["account_id"] == (read_record(config_dir) or {}).get(
        "account_id"
    )


def _legacy_cache(path: Path) -> tuple[os.stat_result, dict[str, Any]] | None:
    # A linked or non-file record cannot safely be invalidated in place. It
    # must not authorize a legacy owner either, even if its target looks open.
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return None
    data = _read_json(path)
    return (info, data) if data is not None else None


def _gate(config_dir: Path) -> Gate | None:
    from local_operator.hub_org.eligibility import eligible_orgs

    if is_locally_stopped(config_dir):
        return None

    orgs = {org.tenant_id: org for org in eligible_orgs(config_dir)}
    if not orgs:
        return None

    # Gen 2 Authority-enrolled path: keyed strictly by Authority ``eid`` (vep_...),
    # never by Team Bridge ``bep_...``, and never silently falls back to Gen 1.
    hwm, stored, pinned = _read_enrollment_state(config_dir)
    enr = _native_enrollment(stored, hwm)
    if enr is not None:
        if enr.state != "active" or enr.tenant_id not in orgs:
            return None
        data = _read_json(vault_dir(config_dir) / ELIGIBILITY_NAME)
        if (
            data is None
            or not _account_matches(config_dir, data)
            or not _native_record_open(data, enr, _configured_base_url(config_dir))
        ):
            return None
        return Gate(
            tenant_id=enr.tenant_id,
            endpoint_id=enr.eid,
            tenant_name=orgs[enr.tenant_id].tenant_name,
            generation=enr.generation,
            ae=enr.ae,
            row_rev=enr.row_rev,
            claimed_bridge_hint=enr.claimed_bridge_hint,
            tm_inc=enr.tm_inc,
            key_fingerprint=enr.key_fingerprint,
        )

    # Invalid or forgotten Gen 2 enrollment does not reopen legacy access.
    if pinned:
        return None

    # Explicit Gen 1 fallback path (legacy Team Bridge owner + eligibility.json).
    # The record before the owner: a JSON read is cheaper than opening SQLite,
    # and the record is absent on every machine that never ran a refresh.
    record = _legacy_cache(vault_dir(config_dir) / ELIGIBILITY_NAME)
    if record is None:
        return None
    _, data = record
    if not _account_matches(config_dir, data):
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


def is_offered(config_dir: Path | None) -> bool:
    """Whether to show Vault to an agent: it is ready, or using it would finish setup."""

    if config_dir is None or is_open(config_dir):
        return config_dir is not None
    from local_operator.hub_org.eligibility import eligible_orgs

    if not eligible_orgs(config_dir):
        return False  # Most computers stop here, without importing the setup code.
    from . import auto

    return auto.needs_a_send(config_dir)


# -- refresh (network) ------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """What a refresh learned, for ``lop vault status``/``connect`` to explain."""

    #: open | cached | signed_out | not_team | no_endpoint | unavailable |
    #: not_eligible | paused | frozen | disabled | not_approved | error
    state: str
    tenant_id: str | None = None
    endpoint_id: str | None = None
    tenant_name: str | None = None


def is_failed_first_check(cache: Mapping[str, Any] | None) -> bool:
    """The whole record is "a status check failed": what an outage leaves with no device.

    A later good check doesn't rewrite it without a device, so it can stay for good.
    """
    return (
        cache is not None
        and cache.keys() == {"schema", "last_error_at"}
        and type(cache["last_error_at"]) in (int, float)
    )


def is_unbound_closed_cache(cache: Mapping[str, Any] | None) -> bool:
    """Only this legacy first-run shape can be refreshed without a device."""
    return bool(
        cache is not None
        and type(cache.get("schema")) is int
        and cache["schema"] == SCHEMA
        and cache.get("eligible") is False
        and cache.get("delegations_available") is False
        and isinstance(cache.get("base_url"), str)
        and type(cache.get("checked_at")) in (int, float)
        and cache.keys()
        <= {
            "schema",
            "base_url",
            "checked_at",
            "eligible",
            "delegations_available",
            "tenant_id",
            "closed_by",
        }
    )


# Serialize only the final admission + rename, not either remote read. A
# delayed writer cannot land *after* a newer writer that passed its own check.
_ELIGIBILITY_WRITE_LOCK = threading.Lock()


@dataclass(frozen=True)
class _RefreshCache:
    """One publication path for positive, refused, closed and backoff records."""

    config_dir: Path
    read: TeamRead | None = None
    expected: os.stat_result | None = None

    @property
    def path(self) -> Path:
        return vault_dir(self.config_dir) / ELIGIBILITY_NAME

    def write(self, payload: Mapping[str, Any]) -> None:
        if self.read is not None:
            self.read.require_current()
            # Invalidating an old record must not rebind it to a new person.
            if payload.get("endpoint_id") and self.expected is None:
                payload = dict(payload, account_id=self.read.login.account)

        def check() -> None:
            if self.read is not None:
                self.read.require_current()
            if self.expected is not None:
                now = self.path.lstat()
                if (
                    not os.path.samestat(now, self.expected)
                    or now.st_ctime_ns != self.expected.st_ctime_ns
                    or now.st_mtime_ns != self.expected.st_mtime_ns
                    or now.st_size != self.expected.st_size
                    or now.st_nlink != self.expected.st_nlink
                ):
                    raise PermissionError("Vault cache changed during refresh")

        with _ELIGIBILITY_WRITE_LOCK:
            _write_json(self.path, payload, before_replace=check)

    def closed(self, **fields: Any) -> None:
        self.write(
            {
                "base_url": _configured_base_url(self.config_dir),
                "checked_at": time.time(),
                "delegations_available": False,
                "eligible": False,
                **fields,
            }
        )

    def unenrolled(self, *, native_tenant: str | None = None) -> None:
        # A Bridge owner can cause a Gen 2 status read even on a device with
        # no Vault enrollment. Neither path may manufacture first-run evidence
        # from a lone grant lock, a corrupt cache or an existing device binding.
        record = _legacy_cache(self.path)
        if record is None:
            return
        info, data = record
        guarded = replace(self, expected=info)
        if is_unbound_closed_cache(data):
            guarded.closed(**({"tenant_id": native_tenant} if native_tenant else {}))
        elif (
            native_tenant is not None
            and data.get("endpoint_id")
            and data.get("eligible") is True
            and data.get("delegations_available") is True
        ):
            # Gen 2 supersedes a positive legacy verdict, not its provenance.
            guarded.write(dict(data, eligible=False, delegations_available=False))


def _write_closed(config_dir: Path, **fields: Any) -> None:
    _RefreshCache(config_dir).closed(**fields)


def close(config_dir: Path, *, reason: str) -> None:
    """Close the gate now after a plan or ended-trial 403 refusal."""

    with contextlib.suppress(Exception):
        _write_closed(Path(config_dir), closed_by=reason)


def refresh(
    config_dir: Path, *, boundary: str, force: bool = False, read: TeamRead | None = None
) -> Observation:
    """Re-read route 1 for the owner tenant and rewrite the record. Never raises."""

    config_dir = Path(config_dir)
    try:
        return _refresh(config_dir, boundary=boundary, force=force, read=read)
    except Exception:  # noqa: BLE001 - boundaries must never fail on the gate
        logger.debug("vault agent gate refresh failed (%s)", boundary, exc_info=True)
        return Observation(state="error")


def _reports_native_custody(body: Mapping[str, Any], tenant: str) -> bool:
    custody = body.get("custody")
    return (
        body.get("api_version") == "radient-vault-api-v1"
        and isinstance(custody, Mapping)
        and type(custody.get("generation")) is int
        and custody.get("generation") == 2
        and custody.get("human_auth_mode") == "console_session"
        and custody.get("assertion_required") is False
        and custody.get("tenant_id", tenant) == tenant
        and custody.get("t_present", True) is True
    )


def _native_status(
    cache: _RefreshCache,
    *,
    body: Mapping[str, Any],
    base: str,
    tenant: str,
    hub_org: Any,
    enr: Enrollment | None,
    fallback: Observation,
) -> Observation:
    if enr is None:
        cache.unenrolled(native_tenant=tenant)
    # The authenticated status request has an explicit tenant. A mixed, missing
    # or duplicated row cannot supply the org-wide custody decision for this eid.
    rows = body.get("organizations")
    if (
        not isinstance(rows, list)
        or len(rows) != 1
        or not isinstance(rows[0], Mapping)
        or rows[0].get("tenant_id") != tenant
    ):
        if enr is None:
            return fallback
        cache.closed()
        return Observation(state="error", tenant_id=tenant)
    org = rows[0]
    tenant_state = org.get("tenant_state")
    native = _reports_native_custody(body, tenant)
    eligible = hub_org is not None and org.get("eligible") is True
    org_name = org.get("name")
    name = (
        hub_org.tenant_name
        if hub_org is not None
        else (org_name if isinstance(org_name, str) and org_name else None)
    )
    base_obs = {"tenant_id": tenant, "endpoint_id": enr.eid if enr else None, "tenant_name": name}
    if enr is not None:
        cache.write(
            {
                **_native_binding(enr),
                "base_url": base,
                "checked_at": time.time(),
                "delegations_available": False,
                "native_custody": native,
                "eligible": eligible,
                "tenant_state": tenant_state,
            },
        )
    if tenant_state in ("paused", "frozen", "disabled"):
        return Observation(state=str(tenant_state), **base_obs)
    if hub_org is None:
        return fallback
    if not eligible or tenant_state == "not_available":
        return Observation(state="not_eligible", **base_obs)
    if tenant_state != "enabled" or not native:
        return Observation(state="unavailable", **base_obs)
    return Observation(state="open" if enr is not None else "enroll_required", **base_obs)


def _refresh(
    config_dir: Path, *, boundary: str, force: bool, read: TeamRead | None = None
) -> Observation:
    from local_operator.hub_org import eligibility as hub
    from local_operator.vault_agent import trust

    cache = _RefreshCache(config_dir, read)
    path = cache.path
    try:
        hwm, stored, pinned = _read_enrollment_state(config_dir)
        enr = _native_enrollment(stored, hwm)
    except trust.TrustError:
        enr, pinned = None, True
    if not force:
        data = _read_json(path)
        if data is not None:
            # Never skip refresh when a newly enrolled Gen 2 endpoint (or revised
            # row_rev) disagrees with a pre-enrolment cached eligibility.json (MAJOR-3).
            enr_changed = enr is not None and (
                not _matches_native_binding(data, enr)
                or data.get("base_url") != _configured_base_url(config_dir)
            )
            now = time.time()
            checked = data.get("checked_at")
            failed = data.get("last_error_at")
            fresh = isinstance(checked, (int, float)) and now - checked < REFRESH_TTL_SECONDS
            backing_off = isinstance(failed, (int, float)) and now - failed < ERROR_BACKOFF_SECONDS
            if enr is not None:
                fresh = _native_recent(checked, now=now, seconds=REFRESH_TTL_SECONDS)
                backing_off = _native_recent(failed, now=now, seconds=ERROR_BACKOFF_SECONDS)
            if not enr_changed and (fresh or backing_off) and _account_matches(config_dir, data):
                current = gate(config_dir)
                return Observation(state="open" if current else "cached")

    base = _configured_base_url(config_dir)
    resolved = (
        hub.person_client(config_dir, base) if read is None else (read.client(), read.login.account)
    )
    if resolved is None:
        cache.closed()
        return Observation(state="signed_out")
    orgs = {org.tenant_id: org for org in hub.eligible_orgs(config_dir)}
    explicit = boundary == "explicit"

    # Background boundaries (sign-in, daemon-start, tui-start, timer) stay
    # strictly gated on ``hub.eligible_orgs`` so non-Team accounts make zero
    # Vault status requests. On ``boundary == "explicit"`` (``lop vault status``
    # / ``lop vault connect``), an existing local active enrollment or legacy
    # owner whose org dropped out of ``orgs`` (e.g. a canceled/ended Team trial
    # or lapsed plan) still probes route 1 so the user sees ``paused`` /
    # ``frozen`` / ``disabled`` instead of misleading ``not_team`` /
    # ``no_endpoint`` — while keeping ``eligibility.json`` and ``gate()``
    # strictly closed.
    if not explicit and not orgs:
        cache.closed()
        return Observation(state="not_team")

    tenant: str
    endpoint_id: str | None
    if enr is not None:
        if enr.state != "active" or (not explicit and enr.tenant_id not in orgs):
            if not orgs:
                cache.closed()
                return Observation(state="not_team")
            cache.closed(tenant_id=enr.tenant_id, endpoint_id=enr.eid)
            return Observation(state="no_endpoint", tenant_id=enr.tenant_id, endpoint_id=enr.eid)
        tenant = enr.tenant_id
        endpoint_id = enr.eid
    elif pinned or is_floor_pinned_gen2(config_dir):
        # An initially legacy root can pin Gen 2 during credential lookup.
        cache.closed()
        return Observation(state="not_team" if not orgs else "no_endpoint")
    else:
        owner = _owner(config_dir)
        if owner is None:
            # A clean native device has no Bridge owner. Only an explicit read
            # for an unambiguous Team may diagnose native enrollment here.
            if not explicit or len(orgs) != 1:
                cache.unenrolled()
                return Observation(state="not_team" if not orgs else "no_endpoint")
            tenant, endpoint_id = next(iter(orgs)), None
        elif not explicit and owner.tenant_id not in orgs:
            cache.closed(tenant_id=owner.tenant_id, endpoint_id=owner.endpoint_id)
            return Observation(state="not_team" if not orgs else "no_endpoint")
        else:
            tenant, endpoint_id = owner.tenant_id, owner.endpoint_id

    entitled = tenant in orgs
    hub_org = orgs.get(tenant)
    fallback_obs = (
        Observation(state="not_team")
        if not orgs
        else Observation(state="no_endpoint", tenant_id=tenant, endpoint_id=endpoint_id)
    )

    from local_operator.vault_agent.client import VaultClient

    client = VaultClient.for_person(resolved[0])
    if read is not None:
        read.require_current()
    try:
        body = client.status(tenant)
    except Exception as exc:  # noqa: BLE001 - classified below
        if read is not None:
            read.require_current()
        if endpoint_id is None:
            cache.closed()
            return fallback_obs
        status = getattr(exc, "status_code", None)
        if status == 404:
            # VAULT_ENABLED off: route 1 is not registered at all (VAULT.md
            # §6.12), which is the dark gate, not an outage.
            cache.closed(tenant_id=tenant, endpoint_id=endpoint_id)
            return Observation(state="unavailable", tenant_id=tenant) if entitled else fallback_obs
        if status in (401, 403):
            code = getattr(exc, "code", None)
            if status == 403 and code in (
                "sso_required",
                "org_mfa_enrollment_required",
                "org_mfa_reauth_required",
            ):
                # Hybrid org-MFA 403 on an unexpired access token: treat like a
                # re-login-required signed_out state (never ``not_eligible`` and
                # never write ``closed_by``) so Vault re-activates as soon as the
                # user completes MFA sign-in. The Team's single sign-on is the same case.
                cache.closed(tenant_id=tenant, endpoint_id=endpoint_id, sign_in_required=True)
                return Observation(state="signed_out", tenant_id=tenant, endpoint_id=endpoint_id)
            closed_extra = {"closed_by": "team_trial_ended"} if code == "team_trial_ended" else {}
            cache.closed(tenant_id=tenant, endpoint_id=endpoint_id, **closed_extra)
            if status == 401:
                return Observation(state="signed_out", tenant_id=tenant, endpoint_id=endpoint_id)
            if code == "team_trial_ended":
                return Observation(
                    state="paused",
                    tenant_id=tenant,
                    endpoint_id=endpoint_id,
                    tenant_name=hub_org.tenant_name if hub_org is not None else None,
                )
            return (
                Observation(state="not_eligible", tenant_id=tenant, endpoint_id=endpoint_id)
                if entitled
                else fallback_obs
            )
        if not entitled:
            cache.closed(tenant_id=tenant, endpoint_id=endpoint_id)
            return fallback_obs
        if enr is not None:
            cache.closed(**_native_binding(enr), checked_at=None, last_error_at=time.time())
            return Observation(state="error", tenant_id=tenant)
        data = _read_json(path) or {}
        if not _account_matches(config_dir, data) or (
            read is not None and data.get("account_id") != read.login.account
        ):
            data = {}  # never re-label a previous person's positive as this person's
        data["last_error_at"] = time.time()
        cache.write(data)
        logger.debug("vault status read failed (%s)", boundary, exc_info=True)
        return Observation(state="error", tenant_id=tenant)

    if read is not None:
        read.require_current()
    custody = body.get("custody")
    if enr is not None or (
        isinstance(custody, Mapping)
        and (custody.get("generation") == 2 or custody.get("human_auth_mode") == "console_session")
    ):
        return _native_status(
            cache,
            body=body,
            base=base,
            tenant=tenant,
            hub_org=hub_org,
            enr=enr,
            fallback=fallback_obs,
        )
    if endpoint_id is None:
        cache.closed()
        return fallback_obs

    org = next(
        (
            entry
            for entry in body.get("organizations") or []
            if isinstance(entry, Mapping) and entry.get("tenant_id") == tenant
        ),
        None,
    )
    org_name_raw = (org or {}).get("name")
    name = (
        hub_org.tenant_name
        if hub_org is not None
        else (org_name_raw if isinstance(org_name_raw, str) and org_name_raw else None)
    )
    tenant_state = (org or {}).get("tenant_state")
    if not entitled:
        # Hub membership is unentitled (e.g. canceled trial / lapsed plan):
        # keep eligibility.json strictly closed so gate() can never open, and
        # surface paused / frozen / disabled diagnostics when route 1 confirms.
        closed_fields: dict[str, Any] = {
            "tenant_id": tenant,
            "endpoint_id": endpoint_id,
            "tenant_state": tenant_state,
        }
        cache.closed(**closed_fields)
        if tenant_state in ("frozen", "disabled", "paused"):
            return Observation(
                state=str(tenant_state),
                tenant_id=tenant,
                endpoint_id=endpoint_id,
                tenant_name=name,
            )
        return fallback_obs

    principal = (org or {}).get("vault_principal")
    record = {
        "base_url": base,
        "checked_at": time.time(),
        "tenant_id": tenant,
        "endpoint_id": endpoint_id,
        "delegations_available": body.get("delegations_available") is True,
        "eligible": bool(org) and org.get("eligible") is True,
        "tenant_state": tenant_state,
        "principal_state": principal.get("state") if isinstance(principal, Mapping) else None,
        "last_error_at": None,
    }
    cache.write(record)
    base_obs = {"tenant_id": tenant, "endpoint_id": endpoint_id, "tenant_name": name}
    # Frozen, disabled, and trial-paused first: route 1 answers all three with
    # ``eligible:false`` too (VAULT.md §14 / paused Team trial), and the tenant
    # state carries the true reason rather than generic ``not_eligible``.
    if record["tenant_state"] in ("frozen", "disabled", "paused"):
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
_NATIVE_VAULT_ID = re.compile(r"vlt_[0-9a-f]{24}")
# Native BFF / Authority v2.1 delegation bounds (not the legacy pickup format).
_NATIVE_GRANT_FIELDS = frozenset(
    {
        "id",
        "eid",
        "ae",
        "tm_inc",
        "fingerprint",
        "vaults",
        "write",
        "max_ttl",
        "state",
        "created_at",
        "expires_at",
    }
)
NATIVE_GRANT_LIMIT = 16
#: The longest agent-access approval this device accepts. The Authority still caps
#: them at 24 h today; the operator decided on 30 days (2026-12-22) and that server
#: change is separate. A longer row rejects the whole list, so this must never be
#: below the server's own maximum.
NATIVE_GRANT_MAX_AGE = 30 * 86_400
_NATIVE_GRANT_MIN_AGE = 180
_NATIVE_TIME_MAX = 4_102_444_800


def decode_native_grants(raw: Any, *, gate: Gate, now: float) -> list[Grant]:
    """Closed native receipt; empty is distinct from an invalid or failed handoff.

    These rows only select candidates. Authority challenges still enforce the
    current delegation, endpoint and tenant on every use.
    """
    if not gate.is_gen2 or not isinstance(raw, list) or len(raw) > NATIVE_GRANT_LIMIT:
        raise ValueError("invalid native grant list")
    grants: list[Grant] = []
    ids: set[str] = set()
    for row in raw:
        if not isinstance(row, dict) or row.keys() != _NATIVE_GRANT_FIELDS:
            raise ValueError("invalid native grant fields")
        did, vaults, write, cap = row["id"], row["vaults"], row["write"], row["max_ttl"]
        created, expires = row["created_at"], row["expires_at"]
        if (
            not isinstance(did, str)
            or not wire.DELEGATION_ID_V2_RE.fullmatch(did)
            or did in ids
            or row["eid"] != gate.endpoint_id
            or type(row["ae"]) is not int
            or row["ae"] != gate.ae
            or type(row["tm_inc"]) is not int
            or row["tm_inc"] != gate.tm_inc
            or row["fingerprint"] != gate.key_fingerprint
            or row["state"] != "active"
            or not isinstance(vaults, list)
            or not 1 <= len(vaults) <= NATIVE_GRANT_LIMIT
            or any(not isinstance(v, str) or not _NATIVE_VAULT_ID.fullmatch(v) for v in vaults)
            or len(set(vaults)) != len(vaults)
            or type(write) is not bool
            or type(cap) is not int
            or not 0 <= cap <= MAX_ITEM_TTL_SECONDS
            or (not write and cap != 0)
            or (0 < cap < MIN_ITEM_TTL_SECONDS)
            or type(created) is not int
            or type(expires) is not int
            or not 1 <= created <= now + 30
            or not now < expires <= _NATIVE_TIME_MAX
            or not _NATIVE_GRANT_MIN_AGE <= expires - created <= NATIVE_GRANT_MAX_AGE
        ):
            raise ValueError("invalid native grant binding or scope")
        ids.add(did)
        grants.append(
            Grant(
                delegation_id=did,
                expires_at=datetime.fromtimestamp(expires, tz=timezone.utc).isoformat(),
                tenant_id=gate.tenant_id,
                endpoint_id=gate.endpoint_id,
                key_fingerprint=gate.key_fingerprint,
                vault_ids=tuple(vaults),
                write=write,
                max_share_ttl_seconds=cap,
                ae=gate.ae,
                tm_inc=gate.tm_inc,
                generation=gate.generation,
            )
        )
    return sorted(grants, key=lambda g: g.expires_at, reverse=True)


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


def _parse_nonneg_int(raw: Any, *, default: int = 0) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError("expected non-negative int")
    return raw


def _grant_from_mapping(
    data: Mapping[str, Any], *, default_tenant_id: str | None = None
) -> Grant | None:
    delegation_id = data.get("delegation_id") or data.get("id")
    expires_at = data.get("expires_at")
    tenant_id = data.get("tenant_id") or default_tenant_id
    eid_raw = data.get("eid")
    endpoint_id = eid_raw if isinstance(eid_raw, str) and eid_raw else data.get("endpoint_id")
    key_fingerprint = data.get("key_fingerprint") or data.get("fingerprint")
    if not all(
        isinstance(field, str) and field
        for field in (delegation_id, expires_at, tenant_id, endpoint_id, key_fingerprint)
    ):
        return None
    tenant_wide_raw = data.get("tenant_wide", False)
    write_raw = data.get("write", False)
    if not isinstance(tenant_wide_raw, bool) or not isinstance(write_raw, bool):
        return None
    vaults_raw = data.get("vault_ids") if "vault_ids" in data else data.get("vaults")
    max_ttl_raw = (
        data.get("max_share_ttl_seconds")
        if "max_share_ttl_seconds" in data
        else data.get("max_ttl")
    )
    try:
        vault_ids = _parse_vault_ids(vaults_raw)
        max_share_ttl = _parse_max_share_ttl(max_ttl_raw)
        ae = _parse_nonneg_int(data.get("ae"), default=0)
        tm_inc = _parse_nonneg_int(data.get("tm_inc"), default=0)
        generation = _parse_nonneg_int(data.get("generation"), default=1)
    except ValueError:
        return None
    assert isinstance(delegation_id, str)
    assert isinstance(expires_at, str)
    assert isinstance(tenant_id, str)
    assert isinstance(endpoint_id, str)
    assert isinstance(key_fingerprint, str)

    is_v2_endpoint = bool(wire.ENDPOINT_ID_V2_RE.fullmatch(endpoint_id))
    if is_v2_endpoint or generation >= 2:
        generation = max(generation, 2)
        # Gen 2 v2.1 drops tenant_wide acceptance completely and binds to {eid, ae}.
        if not is_v2_endpoint or tenant_wide_raw or ae < 1:
            return None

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
        ae=ae,
        tm_inc=tm_inc,
        generation=generation,
    )


def _grant_to_dict(grant: Grant) -> dict[str, Any]:
    out: dict[str, Any] = {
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
    if grant.generation >= 2 or grant.ae > 0 or grant.tm_inc > 0:
        out["eid"] = grant.endpoint_id
        out["ae"] = grant.ae
        out["tm_inc"] = grant.tm_inc
        out["generation"] = grant.generation
    return out


def _grant_passes_hwm(config_dir: Path, grant: Grant) -> bool:
    if not grant.is_gen2:
        return True
    from local_operator.vault_agent import trust

    try:
        hwm = trust.read_hwm(config_dir)
    except trust.TrustError:
        return False
    if hwm.generation > grant.generation:
        return False
    if hwm.endpoint_ae.get(grant.endpoint_id, 0) > grant.ae:
        return False
    return True


def read_grant(
    config_dir: Path,
    *,
    tenant_id: str,
    endpoint_id: str,
    fingerprint: str,
    expected_ae: int | None = None,
    expected_tm_inc: int | None = None,
    min_generation: int = 1,
) -> Grant | None:
    """The cached grant for EXACTLY this ``(tenant, endpoint, key[, ae])``, else ``None``."""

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
    if grant.generation < min_generation:
        return None
    if expected_ae is not None and grant.ae != expected_ae:
        return None
    if expected_tm_inc is not None and (
        type(data.get("tm_inc")) is not int or grant.tm_inc != expected_tm_inc
    ):
        return None
    if not _grant_passes_hwm(config_dir, grant):
        return None
    if grant_expired(grant):
        return None
    return grant


def read_grants(
    config_dir: Path,
    *,
    tenant_id: str,
    endpoint_id: str,
    fingerprint: str,
    expected_ae: int | None = None,
    expected_tm_inc: int | None = None,
    min_generation: int = 1,
) -> list[Grant]:
    """All unexpired cached grants for EXACTLY this ``(tenant, endpoint, key[, ae])``.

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
            if grant.generation < min_generation:
                continue
            if expected_ae is not None and grant.ae != expected_ae:
                continue
            if expected_tm_inc is not None and (
                type(entry.get("tm_inc")) is not int or grant.tm_inc != expected_tm_inc
            ):
                continue
            if not _grant_passes_hwm(config_dir, grant):
                continue
            if grant_expired(grant) or grant.delegation_id in seen:
                continue
            seen.add(grant.delegation_id)
            found.append(grant)
        if found:
            return found
    primary = read_grant(
        config_dir,
        tenant_id=tenant_id,
        endpoint_id=endpoint_id,
        fingerprint=fingerprint,
        expected_ae=expected_ae,
        expected_tm_inc=expected_tm_inc,
        min_generation=min_generation,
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


def _grant_payload(grant: Grant, grants: Sequence[Grant] | None = None) -> dict[str, Any]:
    payload = _grant_to_dict(grant)
    if grants is not None:
        payload["grants"] = [_grant_to_dict(item) for item in grants]
    return payload


def write_grant(
    config_dir: Path,
    grant: Grant,
    *,
    grants: Sequence[Grant] | None = None,
    expected_revision: int | None = None,
) -> bool:
    """Commit the legacy pickup, never overwriting a concurrent cache transition."""
    with _grant_lock(config_dir):
        revision = _read_grant_revision(config_dir)
        if expected_revision is not None and expected_revision != revision:
            return False
        _advance_grant_revision(config_dir, revision)
        _write_json(vault_dir(config_dir) / GRANT_NAME, _grant_payload(grant, grants))
    return True


def clear_grant(config_dir: Path, *, expected_revision: int | None = None) -> bool:
    try:
        with _grant_lock(config_dir):
            revision = _read_grant_revision(config_dir)
            if expected_revision is not None and expected_revision != revision:
                return False
            _advance_grant_revision(config_dir, revision)
            (vault_dir(config_dir) / GRANT_NAME).unlink(missing_ok=True)
    except OSError:
        return False  # Legacy invalidation is best effort.
    return True


def select_grants(
    rows: Sequence[Mapping[str, Any]],
    *,
    tenant_id: str,
    endpoint_id: str,
    fingerprint: str,
    expected_ae: int | None = None,
    min_generation: int = 1,
) -> list[Grant]:
    """Every ``live``/``active`` grant row whose ``tenant_id``, ``endpoint_id``/``eid``,
    ``key_fingerprint``/``fingerprint``, and (for Gen 2) ``ae`` equal ours byte for byte,
    ordered latest ``expires_at`` first."""

    ranked: list[tuple[float, Grant]] = []
    for row in rows:
        state = row.get("state")
        if state not in ("live", "active"):
            continue
        row_ep = (
            row.get("eid")
            if isinstance(row.get("eid"), str) and row.get("eid")
            else row.get("endpoint_id")
        )
        row_fp = row.get("key_fingerprint") or row.get("fingerprint")
        if row_ep != endpoint_id or row_fp != fingerprint:
            continue
        grant = _grant_from_mapping(row, default_tenant_id=tenant_id)
        if grant is None:
            continue
        # Reject foreign-tenant rows even if they somehow share endpoint_id + fingerprint.
        if grant.tenant_id != tenant_id:
            continue
        if grant.generation < min_generation:
            continue
        if expected_ae is not None and grant.ae != expected_ae:
            continue
        when = parse_instant(grant.expires_at)
        if when is None:
            continue
        ranked.append((when.timestamp(), grant))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [grant for _, grant in ranked]


def select_grant(
    rows: Sequence[Mapping[str, Any]],
    *,
    tenant_id: str,
    endpoint_id: str,
    fingerprint: str,
    expected_ae: int | None = None,
    min_generation: int = 1,
) -> Grant | None:
    """VAULT.md §6.20's pickup: the matching live row with the latest ``expires_at``."""

    grants = select_grants(
        rows,
        tenant_id=tenant_id,
        endpoint_id=endpoint_id,
        fingerprint=fingerprint,
        expected_ae=expected_ae,
        min_generation=min_generation,
    )
    return grants[0] if grants else None


def grant_allows_read(
    grant: Grant,
    *,
    vault_id: str,
    tenant_id: str | None = None,
    endpoint_id: str | None = None,
    fingerprint: str | None = None,
    expected_ae: int | None = None,
    min_generation: int = 1,
    now: float | None = None,
) -> bool:
    """Whether ``grant`` permits an agent-delegated ``resolve`` for ``vault_id``.

    Gen 2 grants (``generation >= 2`` or ``vep_...``) strictly forbid
    ``tenant_wide=True`` and require explicit ``vault_id in grant.vault_ids``
    plus ``{eid, ae}`` binding (``grant.ae >= 1`` and matching ``expected_ae``).
    """

    if not isinstance(vault_id, str) or not VAULT_ID_RE.fullmatch(vault_id):
        return False
    if not isinstance(grant.delegation_id, str) or not grant.delegation_id:
        return False
    if grant.generation < min_generation:
        return False
    if tenant_id is not None and grant.tenant_id != tenant_id:
        return False
    if endpoint_id is not None and grant.endpoint_id != endpoint_id:
        return False
    if fingerprint is not None and grant.key_fingerprint != fingerprint:
        return False
    if expected_ae is not None and grant.ae != expected_ae:
        return False
    if grant_expired(grant, now=now):
        return False
    if grant.is_gen2:
        if grant.tenant_wide or grant.ae < 1:
            return False
        return vault_id in grant.vault_ids
    return vault_id in grant.vault_ids or grant.tenant_wide


def select_read_grant(
    grants: Sequence[Grant],
    *,
    vault_id: str,
    tenant_id: str | None = None,
    endpoint_id: str | None = None,
    fingerprint: str | None = None,
    expected_ae: int | None = None,
    min_generation: int = 1,
    now: float | None = None,
) -> Grant | None:
    """Select the best live grant covering ``vault_id`` for reads."""

    best_key: tuple[int, float, str] | None = None
    best_grant: Grant | None = None
    for grant in grants:
        if not grant_allows_read(
            grant,
            vault_id=vault_id,
            tenant_id=tenant_id,
            endpoint_id=endpoint_id,
            fingerprint=fingerprint,
            expected_ae=expected_ae,
            min_generation=min_generation,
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


def live_write_vault_ids(
    grants: Sequence[Grant],
    *,
    expected_ae: int | None = None,
    min_generation: int = 1,
    now: float | None = None,
) -> tuple[str, ...]:
    """Sorted unique vault IDs covered by live, explicit-vault write grants."""

    seen: set[str] = set()
    for grant in grants:
        if grant_expired(grant, now=now):
            continue
        if grant.generation < min_generation:
            continue
        if expected_ae is not None and grant.ae != expected_ae:
            continue
        if grant.is_gen2 and grant.ae < 1:
            continue
        if not grant.write or grant.tenant_wide:
            continue
        for vid in grant.vault_ids:
            if isinstance(vid, str) and VAULT_ID_RE.fullmatch(vid):
                seen.add(vid)
    return tuple(sorted(seen))


def default_share_ttl(grant: Grant) -> int | None:
    """Default ``ttl_seconds`` for ``grant`` when the caller omits ``ttl_seconds``."""

    if grant.max_share_ttl_seconds == 0:
        return 0
    if grant.max_share_ttl_seconds < MIN_ITEM_TTL_SECONDS:
        return None
    return min(grant.max_share_ttl_seconds, MAX_ITEM_TTL_SECONDS)


def grant_allows_share(
    grant: Grant,
    *,
    vault_id: str,
    ttl_seconds: int,
    expected_ae: int | None = None,
    min_generation: int = 1,
    now: float | None = None,
) -> bool:
    """Whether ``grant`` permits an agent-delegated share for ``(vault_id, ttl_seconds)``."""

    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int):
        return False
    if not isinstance(vault_id, str) or not VAULT_ID_RE.fullmatch(vault_id):
        return False
    if not isinstance(grant.delegation_id, str) or not grant.delegation_id:
        return False
    if grant.generation < min_generation:
        return False
    if expected_ae is not None and grant.ae != expected_ae:
        return False
    if grant.is_gen2 and grant.ae < 1:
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
    grants: Sequence[Grant],
    *,
    vault_id: str,
    ttl_seconds: int,
    expected_ae: int | None = None,
    min_generation: int = 1,
    now: float | None = None,
) -> Grant | None:
    """Select the live write-capable grant matching ``(vault_id, ttl_seconds)``."""

    best_key: tuple[float, str] | None = None
    best_grant: Grant | None = None
    for grant in grants:
        if not grant_allows_share(
            grant,
            vault_id=vault_id,
            ttl_seconds=ttl_seconds,
            expected_ae=expected_ae,
            min_generation=min_generation,
            now=now,
        ):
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
    grants: Sequence[Grant],
    *,
    vault_id: str,
    expected_ae: int | None = None,
    min_generation: int = 1,
    now: float | None = None,
) -> tuple[Grant, int] | None:
    """Select the live write grant for ``vault_id`` with the latest ``expires_at``."""

    best_key: tuple[float, str] | None = None
    best_pair: tuple[Grant, int] | None = None
    for grant in grants:
        ttl = default_share_ttl(grant)
        if ttl is None:
            continue
        if not grant_allows_share(
            grant,
            vault_id=vault_id,
            ttl_seconds=ttl,
            expected_ae=expected_ae,
            min_generation=min_generation,
            now=now,
        ):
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
    expected_ae: int | None = None,
    min_generation: int = 1,
    now: float | None = None,
) -> Grant | None:
    """Select the best matching live write grant directly from delegation rows."""

    grants = select_grants(
        rows,
        tenant_id=tenant_id,
        endpoint_id=endpoint_id,
        fingerprint=fingerprint,
        expected_ae=expected_ae,
        min_generation=min_generation,
    )
    return select_write_grant(
        grants,
        vault_id=vault_id,
        ttl_seconds=ttl_seconds,
        expected_ae=expected_ae,
        min_generation=min_generation,
        now=now,
    )
