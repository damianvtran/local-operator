"""Root trust anchor, purpose-cert chain, KRL, Floor GF, and monotone HWMs (v2.1).

SECURITY INVARIANTS (Spec §4.3 & §5.4):
* Chain depth strictly 1: ``root_pk -> purpose cert`` (and ``enrol-beacon`` cert
  signs the enrolment beacon).
* Hard ``valid_until`` with **zero grace period** (refuse at ``now >= valid_until``
  and ``now < not_before``).
* Persisted monotone high-water marks in ``<config_dir>/vault/trust_hwm.json``
  (``krl_epoch``, ``floor_serial``, ``generation``, and per-``eid`` ``row_rev``
  and ``ae``). Any rollback or corrupt HWM file fails closed.
* Withheld bootstrap/KRL/floor on an epoch bump fails closed — never downgrades
  to unsigned objects or Gen 1.
* Production ``RELEASE_ROOT_PKS`` is pinned per release (public keys only; zero
  secret material). One signature from ANY pinned key is enough, and every
  expiry, minimum and high-water rule applies whichever key signed. An empty set
  (``TrustAnchor(root_pks=None)``) fails closed. Test/fixture overrides are
  injected ONLY via explicit Python constructor DI (``TrustAnchor(root_pks=...)``),
  never via CLI flags or environment variables.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import re
import stat
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from local_operator.atomic_files import is_link
from local_operator.vault_agent import crypto, wire

if TYPE_CHECKING:
    from local_operator.vault_agent.eligibility import Enrollment

#: Release-pinned 32-byte Ed25519 root public keys (public only, zero secret material).
#: A set, so a replacement can overlap: a release that trusts both keys has to reach
#: people before the first file signed by the new one does. Each key is fully trusted
#: for every file, so list only keys in use and drop the old one after the switch.
RELEASE_ROOT_PKS: Final[tuple[bytes, ...]] = (
    # 2026-12-06 production root ceremony (B-1).
    bytes.fromhex("d03080aa3a393688fa2d07774177fcb8efbab37e0da523e172f8fdb414d9f3e8"),
)
RELEASE_MIN_KRL_EPOCH: Final[int] = 1
RELEASE_MIN_FLOOR_SERIAL: Final[int] = 1
RELEASE_MIN_GENERATION: Final[int] = 2

#: Closed map of purpose -> required cert algorithm (Spec §4.3).
PURPOSE_ALGS: Final[dict[str, str]] = {
    "enrol-beacon": "ed25519",
    "enrol-recipient": "p256-hpke",
    "share-recipient": "p256-hpke",
    "intake-receipt": "ed25519",
    "endpoint-receipt": "ed25519",
    "share-op": "ed25519",
    "resolve-op": "ed25519",
}

VALID_OP_STATUS_STATES: Final[frozenset[str]] = frozenset(
    {"none", "started", "released", "committed", "aborted"}
)
VALID_ENDPOINT_STATES: Final[frozenset[str]] = frozenset({"active", "paused", "revoked"})

HWM_SCHEMA: Final[int] = 1
# Ordinary advances only update existing envelopes. Guided completion is the
# only first emitter; keep it unwired until incompatible processes are drained.
# The compatible build is then the rollback floor for manual/forget.
_HWM_ENVELOPE_SCHEMA: Final[int] = 2
HWM_NAME: Final[str] = "trust_hwm.json"
HWM_LOCK_NAME: Final[str] = ".trust_hwm.lock"

#: No file in a bundle is signed by a root key this version has. That is what a version
#: older than a key replacement sees, and also what someone who signed a whole set with
#: their own key can cause: an unknown key can't be told from a forger's. So the words have
#: to be right for both. They claim no cause as fact, name one safe step (`lop update`
#: installs from PyPI, never from anything in the bundle), and say when to stop.
UNKNOWN_ROOT_CODE: Final[str] = "trust_unknown_root"
UNKNOWN_ROOT_MESSAGE: Final[str] = (
    "This version of Local Operator may be too old for Vault. Run `lop update`, then try "
    "again. If it's already up to date, stop using Vault on this computer and email "
    "support@radienthq.com: Vault's security files may not be from Radient."
)

#: Ceiling on certificates accepted inside one bootstrap bundle (S-10).
MAX_BOOTSTRAP_CERTS: Final[int] = 32

_U64_MAX: Final[int] = (1 << 64) - 1
_RFC3339_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$"
)
_HWM_THREAD_LOCK = threading.Lock()


class TrustError(Exception):
    """Fail-closed trust anchor, certificate, KRL, floor, or HWM refusal."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PurposeCert:
    purpose: str
    kid: str
    alg: str
    pk_bytes: bytes
    not_before: int
    valid_until: int
    generation: int
    serial: int
    sig: bytes
    body_hash: bytes


@dataclass(frozen=True)
class KRL:
    krl_epoch: int
    serial: int
    issued_at: int
    valid_until: int
    revoked_kids: frozenset[str]
    sig: bytes
    body_hash: bytes


@dataclass(frozen=True)
class FloorStatement:
    serial: int
    global_generation: int
    ledger_epoch: int
    issued_at: int
    valid_until: int
    legacy_allowlist: frozenset[str]
    sig: bytes
    body_hash: bytes

    def is_tenant_legacy_allowed(self, tenant_id: str) -> bool:
        """True iff ``SHA-256(tenant_id)`` hex is explicitly in ``legacy_allowlist``."""

        digest = hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()
        return digest in self.legacy_allowlist


@dataclass(frozen=True)
class EnrolBeacon:
    beacon_seq: int
    not_before: int
    valid_until: int
    random32: bytes
    provider_profiles: tuple[str, ...]
    krl_epoch: int
    floor_serial: int
    generation: int
    kid: str
    sig: bytes
    body_hash: bytes

    @property
    def beacon_digest(self) -> bytes:
        return self.body_hash


@dataclass(frozen=True)
class VerifiedBootstrap:
    """A root-verified snapshot of KRL, Floor GF, purpose certs, and optional beacon."""

    krl: KRL
    floor: FloorStatement
    certs: dict[tuple[str, str], PurposeCert]
    beacon: EnrolBeacon | None = None

    def cert_for(self, purpose: str, kid: str | None = None) -> PurposeCert:
        """Return a verified purpose cert for ``purpose`` (and exact ``kid`` if supplied)."""

        if kid is not None:
            cert = self.certs.get((purpose, kid))
            if cert is None:
                raise TrustError(
                    "trust_unknown_kid",
                    f"No verified {purpose!r} certificate found for kid {kid!r}.",
                )
            return cert
        matches = [c for (p, _k), c in self.certs.items() if p == purpose]
        if not matches:
            raise TrustError(
                "trust_missing_cert",
                f"Bootstrap bundle is missing a verified {purpose!r} certificate.",
            )
        # Prefer highest serial deterministically.
        matches.sort(key=lambda c: (c.serial, c.valid_until, c.kid), reverse=True)
        return matches[0]

    def check_valid_at(
        self,
        now: float | None = None,
        *,
        cert: PurposeCert | None = None,
        check_beacon: bool = False,
    ) -> None:
        """Re-enforce hard ``valid_until`` / ``not_before`` (zero grace) on a cached bundle."""

        ts = int(time.time() if now is None else now)
        if ts >= self.krl.valid_until:
            raise TrustError("trust_expired", "Verified KRL has expired (zero grace period).")
        if ts >= self.floor.valid_until:
            raise TrustError("trust_expired", "Verified Floor GF has expired (zero grace period).")
        if check_beacon and self.beacon is not None:
            if ts < self.beacon.not_before:
                raise TrustError("trust_not_yet_valid", "Enrolment beacon is not valid yet.")
            if ts >= self.beacon.valid_until:
                raise TrustError(
                    "trust_expired", "Enrolment beacon has expired (zero grace period)."
                )
        if cert is not None:
            if ts < cert.not_before:
                raise TrustError("trust_not_yet_valid", f"Cert {cert.kid!r} is not valid yet.")
            if ts >= cert.valid_until:
                raise TrustError(
                    "trust_expired", f"Cert {cert.kid!r} has expired (zero grace period)."
                )


@dataclass(frozen=True)
class TrustHWM:
    """Persisted monotone high-water marks (Spec §4.3)."""

    krl_epoch: int = 0
    floor_serial: int = 0
    generation: int = 0
    endpoint_row_revs: dict[str, int] = field(default_factory=dict)
    endpoint_ae: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifiedIntakeReceipt:
    intake_id: str
    ch_id: bytes
    pk32: bytes
    state: str
    exp_unix: int
    generation: int
    floor_serial: int
    krl_epoch: int
    authority_time: int
    kid: str


@dataclass(frozen=True)
class VerifiedEndpointReceipt:
    tenant: str
    eid: str
    state: str
    ae: int
    row_rev: int
    tm_inc: int
    pk32: bytes
    generation: int
    floor_serial: int
    krl_epoch: int
    authority_time: int
    kid: str


@dataclass(frozen=True)
class VerifiedChallenge:
    challenge_id: str
    op_kind: str
    tenant: str
    vault: str
    ledger: int
    eid: str
    ae: int
    de_epoch: int
    dg_epoch: int
    krl_epoch: int
    floor_serial: int
    generation: int
    exp_unix: int
    kid: str
    bootstrap: VerifiedBootstrap


@dataclass(frozen=True)
class VerifiedShareReceipt:
    op_id: str
    item_id: str
    state: str
    row_rev: int
    value_mac_digest: bytes
    expires_at: str | None
    generation: int
    floor_serial: int
    krl_epoch: int
    authority_time: int
    kid: str


@dataclass(frozen=True)
class VerifiedResolveHeader:
    op_id: str
    item_id: str
    kind: str
    expires_at: str | None
    kid: str
    krl_epoch: int
    floor_serial: int
    generation: int
    authority_time: int
    result_digest: bytes


@dataclass(frozen=True)
class VerifiedOpStatus:
    op_id: str
    state: str
    row_rev: int
    krl_epoch: int
    floor_serial: int
    generation: int
    authority_time: int
    kid: str


# -- parsing helpers --------------------------------------------------------


def _hwm_path(config_dir: Path) -> Path:
    return Path(config_dir) / "vault" / HWM_NAME


def _hwm_lock_path(config_dir: Path) -> Path:
    return Path(config_dir) / "vault" / HWM_LOCK_NAME


@contextlib.contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    """Portable process lock on a dedicated file that is never replaced or unlinked."""

    lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow and is_link(lock_path):
        raise OSError("Invalid Vault lock file")
    flags = os.O_CREAT | os.O_RDWR | nofollow | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(lock_path), flags, 0o600)
    try:
        # A link between the lifecycle, grant and HWM names would make nested
        # locking wait on itself. Check every name before taking its lock.
        opened, named = os.fstat(fd), lock_path.lstat()
        if (
            not stat.S_ISREG(opened.st_mode)
            or not stat.S_ISREG(named.st_mode)
            or opened.st_nlink != 1
            or not os.path.samestat(opened, named)
        ):
            raise OSError("Invalid Vault lock file")
        if os.name == "nt":  # pragma: no cover - Windows xplat lock
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextlib.contextmanager
def _hwm_lock(config_dir: Path) -> Iterator[None]:
    """Serialize read-modify-write of ``trust_hwm.json`` across threads and processes (S-5)."""

    with _HWM_THREAD_LOCK, _file_lock(_hwm_lock_path(config_dir)):
        yield


def _parse_optional_rfc3339(data: Mapping[str, Any], key: str) -> str | None:
    """Strictly parse an optional canonical RFC 3339 timestamp with zero control chars (S-4)."""

    raw = data.get(key)
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str) or not _RFC3339_RE.fullmatch(raw):
        raise TrustError(
            "trust_invalid_object", f"Field {key!r} must be empty or canonical RFC 3339."
        )
    try:
        datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise TrustError(
            "trust_invalid_object", f"Field {key!r} is not a valid RFC 3339 instant."
        ) from exc
    return raw


def _parse_u64(data: Mapping[str, Any], key: str, *, default: int | None = None) -> int:
    if key not in data:
        if default is not None:
            return default
        raise TrustError("trust_invalid_object", f"Missing required integer field {key!r}.")
    raw = data[key]
    if isinstance(raw, bool) or not isinstance(raw, int) or not 0 <= raw <= _U64_MAX:
        raise TrustError("trust_invalid_object", f"Field {key!r} must be an unsigned 64-bit int.")
    return raw


def _parse_str(data: Mapping[str, Any], key: str, *, allow_empty: bool = False) -> str:
    raw = data.get(key)
    if not isinstance(raw, str) or (not allow_empty and not raw):
        raise TrustError("trust_invalid_object", f"Field {key!r} must be a non-empty string.")
    return raw


def _parse_str_list(data: Mapping[str, Any], key: str, *, max_len: int | None = None) -> list[str]:
    raw = data.get(key)
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(x, str) and x for x in raw):
        raise TrustError("trust_invalid_object", f"Field {key!r} must be a list of strings.")
    if max_len is not None and len(raw) > max_len:
        raise TrustError("trust_invalid_object", f"Field {key!r} exceeds maximum count {max_len}.")
    return list(raw)


def _parse_b64u(data: Mapping[str, Any], key: str, *, expected_len: int | None = None) -> bytes:
    raw_str = _parse_str(data, key)
    try:
        decoded = crypto.b64url_decode_strict(raw_str)
    except ValueError as exc:
        raise TrustError("trust_invalid_object", f"Field {key!r} is not strict base64url.") from exc
    if expected_len is not None and len(decoded) != expected_len:
        raise TrustError(
            "trust_invalid_object",
            f"Field {key!r} must decode to {expected_len} bytes, got {len(decoded)}.",
        )
    return decoded


def _decode_bounded_object(
    raw: bytes | bytearray | str | Mapping[str, Any], *, max_bytes: int, name: str
) -> Mapping[str, Any]:
    """Enforce standalone wire byte cap BEFORE JSON/canonical decoding (Spec §1.4)."""

    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > max_bytes:
            raise TrustError(
                "trust_wire_cap_exceeded",
                f"{name} exceeds maximum wire size ({len(raw)} > {max_bytes} B).",
            )
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise TrustError("trust_invalid_object", f"{name} is not valid JSON.") from exc
    elif isinstance(raw, str):
        encoded = raw.encode("utf-8")
        if len(encoded) > max_bytes:
            raise TrustError(
                "trust_wire_cap_exceeded",
                f"{name} exceeds maximum wire size ({len(encoded)} > {max_bytes} B).",
            )
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise TrustError("trust_invalid_object", f"{name} is not valid JSON.") from exc
    elif isinstance(raw, Mapping):
        try:
            serialized = json.dumps(dict(raw), separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise TrustError("trust_invalid_object", f"{name} is not JSON-serializable.") from exc
        if len(serialized) > max_bytes:
            raise TrustError(
                "trust_wire_cap_exceeded",
                f"{name} exceeds maximum wire size ({len(serialized)} > {max_bytes} B).",
            )
        parsed = raw
    else:
        raise TrustError("trust_invalid_object", f"{name} must be a JSON object or bytes.")
    if not isinstance(parsed, Mapping):
        raise TrustError("trust_invalid_object", f"{name} must be a JSON object.")
    return parsed


# -- persisted monotone HWMs ------------------------------------------------


@dataclass(frozen=True)
class _HwmSnapshot:
    """One committed read; schema 2 binds enrollment and all trust minima together."""

    hwm: TrustHWM = field(default_factory=TrustHWM)
    schema: int = HWM_SCHEMA
    enrollment: Enrollment | None = None


def _unreadable_hwm() -> TrustError:
    return TrustError(
        "trust_hwm_corrupt",
        "Persisted Vault trust high-water marks could not be read; refusing to reset.",
    )


def _unique_hwm_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for key, value in pairs:
        if key in data:
            raise _unreadable_hwm()
        data[key] = value
    return data


def _read_hwm_snapshot(config_dir: Path) -> _HwmSnapshot:
    path = _hwm_path(config_dir)
    try:
        # Missing is the only zero state; a dangling link is not missing state.
        info = path.lstat()
    except FileNotFoundError:
        return _HwmSnapshot()
    except OSError as exc:
        raise _unreadable_hwm() from exc
    if not stat.S_ISREG(info.st_mode):
        raise _unreadable_hwm()
    # Inspect the opened inode before reading: a replacement link or FIFO
    # must not redirect or block a reader (including one holding both locks).
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with os.fdopen(os.open(path, flags), encoding="utf-8") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(info, opened):
                raise _unreadable_hwm()
            data = json.load(handle, object_pairs_hook=_unique_hwm_object)
    except (OSError, ValueError, RecursionError) as exc:
        raise _unreadable_hwm() from exc
    return _parse_hwm_snapshot(config_dir, data)


def _parse_hwm_snapshot(config_dir: Path, data: Any) -> _HwmSnapshot:
    if (
        not isinstance(data, dict)
        or type(data.get("schema")) is not int
        or data["schema"] not in (HWM_SCHEMA, _HWM_ENVELOPE_SCHEMA)
    ):
        raise TrustError(
            "trust_hwm_corrupt",
            "Persisted Vault trust high-water marks have an unsupported schema.",
        )
    schema = data["schema"]
    envelope = schema == _HWM_ENVELOPE_SCHEMA
    if envelope:
        if data.keys() != {
            "schema",
            "krl_epoch",
            "floor_serial",
            "generation",
            "endpoint_row_revs",
            "endpoint_ae",
            "enrollment",
        }:
            raise _unreadable_hwm()
    elif "enrollment" in data:
        raise _unreadable_hwm()
    krl_epoch = _parse_u64(data, "krl_epoch")
    floor_serial = _parse_u64(data, "floor_serial")
    generation = _parse_u64(data, "generation")
    revs: dict[str, int] = {}
    aes: dict[str, int] = {}
    for key, values in (("endpoint_row_revs", revs), ("endpoint_ae", aes)):
        raw = data.get(key, {})
        if not isinstance(raw, dict):
            raise TrustError("trust_hwm_corrupt", "Corrupt per-endpoint HWM maps.")
        for k, v in raw.items():
            if type(v) is not int or v < 0:
                raise TrustError("trust_hwm_corrupt", f"Corrupt {key} entry.")
            # Complete maps must address the same EIDs as the signed objects;
            # an alias would silently read back as a zero minimum.
            if envelope and (
                not isinstance(k, str) or not wire.ENDPOINT_ID_V2_RE.fullmatch(k) or v > _U64_MAX
            ):
                raise TrustError("trust_hwm_corrupt", f"Corrupt {key} entry.")
            values[k] = v
    hwm = TrustHWM(
        krl_epoch=krl_epoch,
        floor_serial=floor_serial,
        generation=generation,
        endpoint_row_revs=revs,
        endpoint_ae=aes,
    )
    if not envelope:
        return _HwmSnapshot(hwm=hwm)

    from local_operator.vault_agent import eligibility

    # Even a malformed or dangling sidecar makes ownership ambiguous. Do not
    # prefer one of two states, or overwrite either of them.
    if eligibility._legacy_enrollment_present(config_dir) or generation < 2:
        raise _unreadable_hwm()
    raw_enrollment = data["enrollment"]
    if raw_enrollment is None:
        return _HwmSnapshot(hwm=hwm, schema=schema)
    if not isinstance(raw_enrollment, dict):
        raise _unreadable_hwm()
    enrollment = eligibility._enrollment_from_mapping(raw_enrollment, complete=True)
    if enrollment is None or not _hwm_covers_enrollment(hwm, enrollment):
        raise _unreadable_hwm()
    return _HwmSnapshot(hwm=hwm, schema=schema, enrollment=enrollment)


def _hwm_covers_enrollment(hwm: TrustHWM, enrollment: Enrollment) -> bool:
    # A receipt can become stale but cannot be ahead of the minima committed
    # with it. Check both endpoint counters, including when reading for status.
    return (
        hwm.generation >= enrollment.generation
        and hwm.krl_epoch >= enrollment.krl_epoch
        and hwm.floor_serial >= enrollment.floor_serial
        and hwm.endpoint_row_revs.get(enrollment.eid, 0) >= enrollment.row_rev
        and hwm.endpoint_ae.get(enrollment.eid, 0) >= enrollment.ae
    )


def read_hwm(config_dir: Path) -> TrustHWM:
    """Read persisted monotone HWMs. Fails closed on corrupt JSON/schema."""

    return _read_hwm_snapshot(config_dir).hwm


def _hwm_payload(snapshot: _HwmSnapshot) -> dict[str, Any]:
    hwm = snapshot.hwm
    payload: dict[str, Any] = {
        "schema": snapshot.schema,
        "krl_epoch": hwm.krl_epoch,
        "floor_serial": hwm.floor_serial,
        "generation": hwm.generation,
        "endpoint_row_revs": dict(hwm.endpoint_row_revs),
        "endpoint_ae": dict(hwm.endpoint_ae),
    }
    # The envelope owns the version: its nullable member has the same receipt
    # fields as the sidecar, but no second schema tag.
    if snapshot.schema == _HWM_ENVELOPE_SCHEMA:
        from local_operator.vault_agent.eligibility import _enrollment_payload

        payload["enrollment"] = (
            _enrollment_payload(snapshot.enrollment) if snapshot.enrollment is not None else None
        )
    return payload


def _write_hwm(
    config_dir: Path,
    snapshot: _HwmSnapshot,
    *,
    before_replace: Callable[[], None] | None = None,
) -> None:
    from local_operator.hub_org.eligibility import _atomic_write

    payload = _hwm_payload(snapshot)
    if snapshot.schema == _HWM_ENVELOPE_SCHEMA:
        # An advance must not publish an envelope that the next reader refuses.
        _parse_hwm_snapshot(config_dir, payload)
    _atomic_write(_hwm_path(config_dir), payload, before_replace=before_replace)


def _check_and_advance_hwm_unlocked(
    config_dir: Path | None,
    *,
    krl_epoch: int | None = None,
    floor_serial: int | None = None,
    generation: int | None = None,
    eid: str | None = None,
    row_rev: int | None = None,
    ae: int | None = None,
    persist: bool = True,
) -> TrustHWM:
    snapshot = _read_hwm_snapshot(config_dir) if config_dir is not None else _HwmSnapshot()
    current = snapshot.hwm
    if krl_epoch is not None and krl_epoch < current.krl_epoch:
        raise TrustError(
            "trust_hwm_rollback",
            f"Refused stale krl_epoch {krl_epoch} below persisted high-water mark "
            f"{current.krl_epoch}.",
        )
    if floor_serial is not None and floor_serial < current.floor_serial:
        raise TrustError(
            "trust_hwm_rollback",
            f"Refused stale floor_serial {floor_serial} below persisted high-water mark "
            f"{current.floor_serial}.",
        )
    if generation is not None and generation < current.generation:
        raise TrustError(
            "trust_hwm_rollback",
            f"Refused stale generation {generation} below persisted high-water mark "
            f"{current.generation}.",
        )
    next_revs = dict(current.endpoint_row_revs)
    next_aes = dict(current.endpoint_ae)
    if eid is not None:
        if row_rev is not None:
            prev_rev = next_revs.get(eid, 0)
            if row_rev < prev_rev:
                raise TrustError(
                    "trust_hwm_rollback",
                    f"Refused stale row_rev {row_rev} for {eid} below persisted {prev_rev}.",
                )
            next_revs[eid] = max(prev_rev, row_rev)
        if ae is not None:
            prev_ae = next_aes.get(eid, 0)
            if ae < prev_ae:
                raise TrustError(
                    "trust_hwm_rollback",
                    f"Refused stale ae {ae} for {eid} below persisted {prev_ae}.",
                )
            next_aes[eid] = max(prev_ae, ae)

    updated = TrustHWM(
        krl_epoch=max(current.krl_epoch, krl_epoch or 0),
        floor_serial=max(current.floor_serial, floor_serial or 0),
        generation=max(current.generation, generation or 0),
        endpoint_row_revs=next_revs,
        endpoint_ae=next_aes,
    )
    if config_dir is not None and persist:
        _write_hwm(config_dir, replace(snapshot, hwm=updated))
    return updated


def check_and_advance_hwm(
    config_dir: Path | None,
    *,
    krl_epoch: int | None = None,
    floor_serial: int | None = None,
    generation: int | None = None,
    eid: str | None = None,
    row_rev: int | None = None,
    ae: int | None = None,
    persist: bool = True,
) -> TrustHWM:
    """Enforce monotonicity against persisted HWMs under thread + file lock; refuse rollback."""

    if config_dir is None:
        return _check_and_advance_hwm_unlocked(
            None,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            eid=eid,
            row_rev=row_rev,
            ae=ae,
            persist=False,
        )
    with _hwm_lock(config_dir):
        return _check_and_advance_hwm_unlocked(
            config_dir,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            eid=eid,
            row_rev=row_rev,
            ae=ae,
            persist=persist,
        )


# -- TrustAnchor ------------------------------------------------------------


class TrustAnchor:
    """Root Ed25519 trust anchor and chain verifier for Agent Delegate v2.1.

    Production code uses :meth:`default` (which binds :data:`RELEASE_ROOT_PKS`).
    Test/fixture code injects fixture keys explicitly via ``TrustAnchor(root_pks=...)``;
    no CLI flag or environment variable ever overrides the root keys.
    """

    def __init__(
        self,
        root_pks: Sequence[bytes] | None = RELEASE_ROOT_PKS,
        *,
        min_krl_epoch: int = RELEASE_MIN_KRL_EPOCH,
        min_floor_serial: int = RELEASE_MIN_FLOOR_SERIAL,
        min_generation: int = RELEASE_MIN_GENERATION,
    ) -> None:
        if not root_pks:
            raise TrustError(
                "trust_anchor_unconfigured",
                "Radient Vault v2.1 root trust anchor is not pinned.",
            )
        try:
            # One bare key is a sequence too, of ints: refuse it rather than read it wrong.
            if isinstance(root_pks, (bytes, bytearray)):
                raise ValueError("expected a sequence of keys")
            self.root_pks = tuple(crypto.validate_ed25519_public_key(pk) for pk in root_pks)
            if len(set(self.root_pks)) != len(self.root_pks):
                raise ValueError("duplicate root public key")
        except ValueError as exc:
            raise TrustError("trust_invalid_root", "Invalid Ed25519 root public key.") from exc
        self.min_krl_epoch = int(min_krl_epoch)
        self.min_floor_serial = int(min_floor_serial)
        self.min_generation = int(min_generation)

    @classmethod
    def default(cls) -> TrustAnchor:
        """Production trust anchor bound to release-pinned constants (fails closed)."""

        return cls(
            root_pks=RELEASE_ROOT_PKS,
            min_krl_epoch=RELEASE_MIN_KRL_EPOCH,
            min_floor_serial=RELEASE_MIN_FLOOR_SERIAL,
            min_generation=RELEASE_MIN_GENERATION,
        )

    def _root_signed(self, message: bytes, sig: bytes) -> bool:
        """Whether any pinned root key signed exactly ``message``.

        The files carry no key id, and an added field would break strict decoders that
        are already deployed, so each key is tried. Files are judged one at a time: a
        bundle may mix signers while a replacement is being published.
        """

        return any(crypto.verify_ed25519_strict(pk, message, sig) for pk in self.root_pks)

    def verify_krl(
        self,
        raw: bytes | bytearray | str | Mapping[str, Any],
        *,
        now: float | None = None,
        hwm: TrustHWM | None = None,
    ) -> KRL:
        data = _decode_bounded_object(raw, max_bytes=wire.MAX_KRL_WIRE_BYTES, name="KRL")
        krl_epoch = _parse_u64(data, "krl_epoch")
        serial = _parse_u64(data, "serial")
        issued_at = _parse_u64(data, "issued_at")
        valid_until = _parse_u64(data, "valid_until")
        revoked = _parse_str_list(data, "revoked_kids", max_len=wire.MAX_KRL_REVOKED_KIDS)
        sig = _parse_b64u(data, "sig", expected_len=64)

        try:
            body_hash = wire.krl_body_hash(
                krl_epoch=krl_epoch,
                serial=serial,
                issued_at=issued_at,
                valid_until=valid_until,
                revoked_kids=revoked,
            )
        except ValueError as exc:
            raise TrustError("trust_invalid_object", str(exc)) from exc

        if not self._root_signed(wire.krl_sig_message(body_hash), sig):
            raise TrustError("trust_invalid_signature", "KRL root signature verification failed.")

        ts = int(time.time() if now is None else now)
        if issued_at > valid_until:
            raise TrustError("trust_invalid_object", "KRL issued_at exceeds valid_until.")
        if ts >= valid_until:
            raise TrustError("trust_expired", "KRL has expired (zero grace period).")
        min_epoch = max(self.min_krl_epoch, hwm.krl_epoch if hwm else 0)
        if krl_epoch < min_epoch:
            raise TrustError(
                "trust_hwm_rollback",
                f"KRL epoch {krl_epoch} is below required minimum {min_epoch}.",
            )
        return KRL(
            krl_epoch=krl_epoch,
            serial=serial,
            issued_at=issued_at,
            valid_until=valid_until,
            revoked_kids=frozenset(revoked),
            sig=sig,
            body_hash=body_hash,
        )

    def verify_floor(
        self,
        raw: bytes | bytearray | str | Mapping[str, Any],
        *,
        now: float | None = None,
        hwm: TrustHWM | None = None,
        enforce_min_generation: bool = True,
    ) -> FloorStatement:
        data = _decode_bounded_object(raw, max_bytes=wire.MAX_FLOOR_WIRE_BYTES, name="Floor GF")
        serial = _parse_u64(data, "serial")
        global_generation = _parse_u64(data, "global_generation")
        ledger_epoch = _parse_u64(data, "ledger_epoch")
        issued_at = _parse_u64(data, "issued_at")
        valid_until = _parse_u64(data, "valid_until")
        legacy_allowlist = _parse_str_list(data, "legacy_allowlist")
        sig = _parse_b64u(data, "sig", expected_len=64)

        try:
            body_hash = wire.floor_body_hash(
                serial=serial,
                global_generation=global_generation,
                ledger_epoch=ledger_epoch,
                issued_at=issued_at,
                valid_until=valid_until,
                legacy_allowlist=legacy_allowlist,
            )
        except ValueError as exc:
            raise TrustError("trust_invalid_object", str(exc)) from exc

        if not self._root_signed(wire.floor_sig_message(body_hash), sig):
            raise TrustError(
                "trust_invalid_signature", "Floor GF root signature verification failed."
            )

        ts = int(time.time() if now is None else now)
        if issued_at > valid_until:
            raise TrustError("trust_invalid_object", "Floor GF issued_at exceeds valid_until.")
        if ts >= valid_until:
            raise TrustError("trust_expired", "Floor GF has expired (zero grace period).")
        min_serial = max(self.min_floor_serial, hwm.floor_serial if hwm else 0)
        if serial < min_serial:
            raise TrustError(
                "trust_hwm_rollback",
                f"Floor serial {serial} is below required minimum {min_serial}.",
            )
        min_gen = max(
            self.min_generation if enforce_min_generation else 0,
            hwm.generation if hwm else 0,
        )
        if global_generation < min_gen:
            raise TrustError(
                "trust_generation_floor",
                f"Floor global_generation {global_generation} is below minimum {min_gen}.",
            )
        return FloorStatement(
            serial=serial,
            global_generation=global_generation,
            ledger_epoch=ledger_epoch,
            issued_at=issued_at,
            valid_until=valid_until,
            legacy_allowlist=frozenset(legacy_allowlist),
            sig=sig,
            body_hash=body_hash,
        )

    def verify_cert(
        self,
        raw: bytes | bytearray | str | Mapping[str, Any],
        *,
        krl: KRL,
        floor: FloorStatement | None = None,
        expected_purpose: str | None = None,
        now: float | None = None,
    ) -> PurposeCert:
        data = _decode_bounded_object(raw, max_bytes=wire.MAX_CERT_WIRE_BYTES, name="PurposeCert")
        purpose = _parse_str(data, "purpose")
        kid = _parse_str(data, "kid")
        alg = _parse_str(data, "alg")
        pk_bytes = _parse_b64u(data, "pk")
        not_before = _parse_u64(data, "not_before")
        valid_until = _parse_u64(data, "valid_until")
        generation = _parse_u64(data, "generation")
        serial = _parse_u64(data, "serial")
        sig = _parse_b64u(data, "sig", expected_len=64)

        required_alg = PURPOSE_ALGS.get(purpose)
        if required_alg is None:
            raise TrustError("trust_invalid_object", f"Unknown cert purpose {purpose!r}.")
        if expected_purpose is not None and purpose != expected_purpose:
            raise TrustError(
                "trust_invalid_object",
                f"Cert purpose {purpose!r} does not match expected {expected_purpose!r}.",
            )
        if alg != required_alg:
            raise TrustError(
                "trust_invalid_object",
                f"Cert alg {alg!r} does not match required {required_alg!r} for {purpose!r}.",
            )

        # Validate the certified public key strictly according to alg.
        try:
            if alg == "p256-hpke":
                crypto.validate_p256_public_key_bytes(pk_bytes)
            elif alg == "ed25519":
                crypto.validate_ed25519_public_key(pk_bytes)
            else:  # pragma: no cover - guarded by PURPOSE_ALGS
                raise ValueError("unknown alg")
        except ValueError as exc:
            raise TrustError(
                "trust_invalid_object", f"Cert public key failed validation: {exc}"
            ) from exc

        try:
            body_hash = wire.cert_body_hash(
                purpose=purpose,
                kid=kid,
                alg=alg,
                pk_bytes=pk_bytes,
                not_before=not_before,
                valid_until=valid_until,
                generation=generation,
                serial=serial,
            )
        except ValueError as exc:
            raise TrustError("trust_invalid_object", str(exc)) from exc

        if not self._root_signed(wire.cert_sig_message(body_hash), sig):
            raise TrustError(
                "trust_invalid_signature", f"Purpose cert {kid!r} root signature invalid."
            )

        ts = int(time.time() if now is None else now)
        if not_before >= valid_until:
            raise TrustError("trust_invalid_object", f"Cert {kid!r} not_before >= valid_until.")
        if ts < not_before:
            raise TrustError("trust_not_yet_valid", f"Cert {kid!r} is not valid yet.")
        if ts >= valid_until:
            raise TrustError("trust_expired", f"Cert {kid!r} has expired (zero grace period).")
        if kid in krl.revoked_kids:
            raise TrustError("trust_revoked_kid", f"Cert {kid!r} is revoked by KRL.")
        if floor is not None and generation < floor.global_generation:
            raise TrustError(
                "trust_generation_floor",
                f"Cert {kid!r} generation {generation} is below floor {floor.global_generation}.",
            )
        return PurposeCert(
            purpose=purpose,
            kid=kid,
            alg=alg,
            pk_bytes=pk_bytes,
            not_before=not_before,
            valid_until=valid_until,
            generation=generation,
            serial=serial,
            sig=sig,
            body_hash=body_hash,
        )

    def verify_beacon(
        self,
        raw: bytes | bytearray | str | Mapping[str, Any],
        *,
        certs: Mapping[tuple[str, str], PurposeCert],
        krl: KRL,
        floor: FloorStatement,
        hwm: TrustHWM | None = None,
        now: float | None = None,
    ) -> EnrolBeacon:
        data = _decode_bounded_object(raw, max_bytes=wire.MAX_BEACON_WIRE_BYTES, name="Beacon")
        if "tenant" in data or "tenant_id" in data:
            raise TrustError(
                "trust_invalid_object", "Enrolment beacon must never carry a tenant ID."
            )
        beacon_seq = _parse_u64(data, "beacon_seq")
        not_before = _parse_u64(data, "not_before")
        valid_until = _parse_u64(data, "valid_until")
        random32 = _parse_b64u(data, "random32", expected_len=32)
        profiles = _parse_str_list(data, "provider_profiles")
        if not profiles:
            raise TrustError("trust_invalid_object", "Beacon must advertise provider_profiles.")
        krl_epoch = _parse_u64(data, "krl_epoch")
        floor_serial = _parse_u64(data, "floor_serial")
        generation = _parse_u64(data, "generation")
        kid = _parse_str(data, "kid")
        sig = _parse_b64u(data, "sig", expected_len=64)

        cert = certs.get(("enrol-beacon", kid))
        if cert is None:
            raise TrustError("trust_unknown_kid", f"No verified enrol-beacon cert for kid {kid!r}.")
        try:
            body_hash = wire.beacon_body_hash(
                beacon_seq=beacon_seq,
                not_before=not_before,
                valid_until=valid_until,
                random32=random32,
                provider_profiles=profiles,
                krl_epoch=krl_epoch,
                floor_serial=floor_serial,
                generation=generation,
                kid=kid,
            )
        except ValueError as exc:
            raise TrustError("trust_invalid_object", str(exc)) from exc

        if not crypto.verify_ed25519_strict(cert.pk_bytes, wire.beacon_sig_message(body_hash), sig):
            raise TrustError("trust_invalid_signature", "Enrolment beacon signature invalid.")

        ts = int(time.time() if now is None else now)
        if not_before >= valid_until:
            raise TrustError("trust_invalid_object", "Beacon not_before >= valid_until.")
        if ts < not_before:
            raise TrustError("trust_not_yet_valid", "Enrolment beacon is not valid yet.")
        if ts >= valid_until:
            raise TrustError("trust_expired", "Enrolment beacon has expired (zero grace period).")
        # Withheld KRL/floor check: if the beacon advertises an epoch/serial ahead
        # of the supplied KRL or Floor, the relay withheld the newer trust object.
        if krl_epoch > krl.krl_epoch:
            raise TrustError(
                "trust_withheld_bootstrap",
                f"Beacon krl_epoch {krl_epoch} exceeds supplied KRL epoch {krl.krl_epoch}.",
            )
        if floor_serial > floor.serial:
            raise TrustError(
                "trust_withheld_bootstrap",
                f"Beacon floor_serial {floor_serial} exceeds supplied Floor serial {floor.serial}.",
            )
        min_krl = max(self.min_krl_epoch, hwm.krl_epoch if hwm is not None else 0)
        min_floor = max(self.min_floor_serial, hwm.floor_serial if hwm is not None else 0)
        if krl_epoch < min_krl or floor_serial < min_floor:
            raise TrustError(
                "trust_hwm_rollback",
                "Enrolment beacon carries stale krl_epoch or floor_serial below minimum/HWM.",
            )
        if generation < floor.global_generation:
            raise TrustError(
                "trust_generation_floor",
                f"Beacon generation {generation} is below floor {floor.global_generation}.",
            )
        if generation > floor.global_generation:
            raise TrustError(
                "trust_withheld_bootstrap",
                f"Beacon generation {generation} exceeds verified floor "
                f"{floor.global_generation} without a fresh root-signed Floor.",
            )
        return EnrolBeacon(
            beacon_seq=beacon_seq,
            not_before=not_before,
            valid_until=valid_until,
            random32=random32,
            provider_profiles=tuple(profiles),
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            kid=kid,
            sig=sig,
            body_hash=body_hash,
        )

    def _none_root_signed(self, raw_krl: Any, raw_floor: Any, raw_certs: Sequence[Any]) -> bool:
        """Whether every root-signed file is well formed and no pinned key signed any of them.

        This only picks the words of a refusal that has already been decided. A planned
        replacement re-signs the whole set, so one file with a known signature, or one
        that is malformed, means damage or tampering and stays a signature failure.

        ``verify_*`` checks shape, then the signature, then dates and minimums, so
        ``trust_invalid_signature`` is the only outcome that means "readable, but not
        signed by us". Every other outcome counts against "unknown key".
        """

        def only_unknown_signer(check: Callable[[], object]) -> bool:
            try:
                check()
            except TrustError as exc:
                return exc.code == "trust_invalid_signature"
            return False

        # verify_cert checks the signature before it reads the KRL's revocations.
        revocation_unchecked = KRL(0, 0, 0, 0, frozenset(), b"", b"")
        return (
            only_unknown_signer(lambda: self.verify_krl(raw_krl))
            and only_unknown_signer(lambda: self.verify_floor(raw_floor))
            and all(
                only_unknown_signer(lambda raw=raw: self.verify_cert(raw, krl=revocation_unchecked))
                for raw in raw_certs
            )
        )

    def verify_bootstrap(
        self,
        bundle: Mapping[str, Any] | None,
        *,
        config_dir: Path | None = None,
        now: float | None = None,
        require_beacon: bool = False,
        required_purposes: Sequence[str] = (),
        persist_hwm: bool = True,
    ) -> VerifiedBootstrap:
        """Verify a complete bootstrap bundle (KRL + Floor + Certs + optional Beacon).

        Fails closed on missing/withheld KRL, Floor, or certs, any invalid
        signature, any expired object, or any HWM rollback. A whole set signed by no
        pinned root is refused just the same, with :data:`UNKNOWN_ROOT_CODE`.
        """

        if not isinstance(bundle, Mapping):
            raise TrustError(
                "trust_withheld_bootstrap",
                "Bootstrap bundle is missing or malformed; failing closed.",
            )
        raw_krl = bundle.get("krl")
        raw_floor = bundle.get("floor")
        raw_certs = bundle.get("certs")
        if raw_krl is None or raw_floor is None or not isinstance(raw_certs, list) or not raw_certs:
            raise TrustError(
                "trust_withheld_bootstrap",
                "Bootstrap bundle is missing required krl, floor, or certs; failing closed.",
            )
        if len(raw_certs) > MAX_BOOTSTRAP_CERTS:
            raise TrustError(
                "trust_wire_cap_exceeded",
                f"Bootstrap bundle carries too many certificates "
                f"({len(raw_certs)} > {MAX_BOOTSTRAP_CERTS}).",
            )
        hwm = read_hwm(config_dir) if config_dir is not None else TrustHWM()
        try:
            krl = self.verify_krl(raw_krl, now=now, hwm=hwm)
        except TrustError as exc:
            # The KRL is checked first, so an unknown key always shows here first.
            if exc.code == "trust_invalid_signature" and self._none_root_signed(
                raw_krl, raw_floor, raw_certs
            ):
                raise TrustError(UNKNOWN_ROOT_CODE, UNKNOWN_ROOT_MESSAGE) from None
            raise
        floor = self.verify_floor(raw_floor, now=now, hwm=hwm)

        verified_certs: dict[tuple[str, str], PurposeCert] = {}
        for raw_cert in raw_certs:
            cert = self.verify_cert(raw_cert, krl=krl, floor=floor, now=now)
            key = (cert.purpose, cert.kid)
            if key in verified_certs:
                raise TrustError(
                    "trust_invalid_object",
                    f"Duplicate certificate ({cert.purpose}, {cert.kid}) in bootstrap bundle.",
                )
            verified_certs[key] = cert

        for purpose in required_purposes:
            if not any(p == purpose for p, _ in verified_certs):
                raise TrustError(
                    "trust_withheld_bootstrap",
                    f"Bootstrap bundle is missing a valid {purpose!r} certificate.",
                )

        beacon: EnrolBeacon | None = None
        raw_beacon = bundle.get("beacon")
        if raw_beacon is not None:
            beacon = self.verify_beacon(
                raw_beacon, certs=verified_certs, krl=krl, floor=floor, hwm=hwm, now=now
            )
        elif require_beacon:
            raise TrustError(
                "trust_withheld_bootstrap",
                "Bootstrap bundle is missing required signed enrolment beacon.",
            )

        check_and_advance_hwm(
            config_dir,
            krl_epoch=krl.krl_epoch,
            floor_serial=floor.serial,
            generation=floor.global_generation,
            persist=persist_hwm,
        )
        return VerifiedBootstrap(krl=krl, floor=floor, certs=verified_certs, beacon=beacon)

    def _check_fresh_against_bootstrap(
        self,
        *,
        bootstrap: VerifiedBootstrap,
        krl_epoch: int,
        floor_serial: int,
        generation: int,
        config_dir: Path | None,
        eid: str | None = None,
        row_rev: int | None = None,
        ae: int | None = None,
        persist_hwm: bool = True,
    ) -> None:
        if krl_epoch > bootstrap.krl.krl_epoch:
            raise TrustError(
                "trust_withheld_bootstrap",
                f"Response krl_epoch {krl_epoch} exceeds verified KRL epoch "
                f"{bootstrap.krl.krl_epoch} without a fresh root-signed KRL.",
            )
        if floor_serial > bootstrap.floor.serial:
            raise TrustError(
                "trust_withheld_bootstrap",
                f"Response floor_serial {floor_serial} exceeds verified Floor serial "
                f"{bootstrap.floor.serial} without a fresh root-signed Floor.",
            )
        if generation < bootstrap.floor.global_generation:
            raise TrustError(
                "trust_generation_floor",
                f"Response generation {generation} is below verified floor "
                f"{bootstrap.floor.global_generation}.",
            )
        if generation > bootstrap.floor.global_generation:
            raise TrustError(
                "trust_withheld_bootstrap",
                f"Response generation {generation} exceeds verified floor "
                f"{bootstrap.floor.global_generation} without a fresh root-signed Floor.",
            )
        check_and_advance_hwm(
            config_dir,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            eid=eid,
            row_rev=row_rev,
            ae=ae,
            persist=persist_hwm,
        )

    def verify_intake_receipt(
        self,
        raw: Mapping[str, Any],
        *,
        bootstrap: VerifiedBootstrap,
        expected_ch_id: bytes,
        expected_pk32: bytes,
        config_dir: Path | None = None,
        now: float | None = None,
    ) -> VerifiedIntakeReceipt:
        intake_id = _parse_str(raw, "intake_id")
        if not wire.INTAKE_ID_RE.fullmatch(intake_id):
            raise TrustError("trust_invalid_object", "Invalid intake_id format in intake_receipt.")
        state = _parse_str(raw, "state")
        exp_unix = _parse_u64(raw, "exp")
        generation = _parse_u64(raw, "generation")
        floor_serial = _parse_u64(raw, "floor_serial")
        krl_epoch = _parse_u64(raw, "krl_epoch")
        authority_time = _parse_u64(raw, "authority_time")
        kid = _parse_str(raw, "kid")
        sig = _parse_b64u(raw, "sig", expected_len=64)

        cert = bootstrap.cert_for("intake-receipt", kid)
        bootstrap.check_valid_at(now, cert=cert)
        msg = wire.intake_receipt_sig_message(
            intake_id=intake_id,
            ch_id=expected_ch_id,
            pk32=expected_pk32,
            state=state,
            exp_unix=exp_unix,
            generation=generation,
            floor_serial=floor_serial,
            krl_epoch=krl_epoch,
            authority_time=authority_time,
            kid=kid,
        )
        if not crypto.verify_ed25519_strict(cert.pk_bytes, msg, sig):
            raise TrustError("trust_invalid_signature", "intake_receipt signature invalid.")
        self._check_fresh_against_bootstrap(
            bootstrap=bootstrap,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            config_dir=config_dir,
        )
        ts = int(time.time() if now is None else now)
        if state == "pending" and ts >= exp_unix:
            raise TrustError("trust_expired", "intake_receipt has already expired.")
        return VerifiedIntakeReceipt(
            intake_id=intake_id,
            ch_id=expected_ch_id,
            pk32=expected_pk32,
            state=state,
            exp_unix=exp_unix,
            generation=generation,
            floor_serial=floor_serial,
            krl_epoch=krl_epoch,
            authority_time=authority_time,
            kid=kid,
        )

    def verify_endpoint_receipt(
        self,
        raw: Mapping[str, Any],
        *,
        bootstrap: VerifiedBootstrap,
        expected_pk32: bytes,
        expected_eid: str | None = None,
        expected_tenant: str | None = None,
        config_dir: Path | None = None,
        now: float | None = None,
        session_setup: bool = False,
    ) -> VerifiedEndpointReceipt:
        """Verify a device's signed state.

        ``session_setup`` is the receipt of ``POST /vaults/agent/device``: the same fields,
        signed by the ``intake-receipt`` key under its own domain. The caller says which
        one it asked for; the answer never chooses its own key or domain.
        """
        tenant = _parse_str(raw, "tenant")
        eid = _parse_str(raw, "eid")
        if not wire.ENDPOINT_ID_V2_RE.fullmatch(eid):
            raise TrustError("trust_invalid_object", "Invalid Authority eid in endpoint_receipt.")
        if expected_eid is not None and eid != expected_eid:
            raise TrustError("trust_invalid_object", "endpoint_receipt eid mismatch.")
        if expected_tenant is not None and tenant != expected_tenant:
            raise TrustError("trust_invalid_object", "endpoint_receipt tenant mismatch.")
        state = _parse_str(raw, "state")
        if state not in VALID_ENDPOINT_STATES:
            raise TrustError("trust_invalid_object", f"Unknown endpoint state {state!r}.")
        ae = _parse_u64(raw, "ae")
        row_rev = _parse_u64(raw, "row_rev")
        if ae < 1 or row_rev < 1:
            raise TrustError("trust_invalid_object", "endpoint_receipt ae/row_rev must be >= 1.")
        tm_inc = _parse_u64(raw, "tm_inc")
        pk32 = _parse_b64u(raw, "pk", expected_len=32)
        if not hmac.compare_digest(pk32, expected_pk32):
            raise TrustError(
                "trust_invalid_object", "endpoint_receipt pk does not match this device."
            )
        generation = _parse_u64(raw, "generation")
        floor_serial = _parse_u64(raw, "floor_serial")
        krl_epoch = _parse_u64(raw, "krl_epoch")
        authority_time = _parse_u64(raw, "authority_time")
        kid = _parse_str(raw, "kid")
        sig = _parse_b64u(raw, "sig", expected_len=64)

        cert = bootstrap.cert_for("intake-receipt" if session_setup else "endpoint-receipt", kid)
        bootstrap.check_valid_at(now, cert=cert)
        msg = wire.endpoint_receipt_sig_message(
            tenant=tenant,
            eid=eid,
            state=state,
            ae=ae,
            row_rev=row_rev,
            tm_inc=tm_inc,
            pk32=pk32,
            generation=generation,
            floor_serial=floor_serial,
            krl_epoch=krl_epoch,
            authority_time=authority_time,
            kid=kid,
            domain=wire.DEVICE_RECEIPT_DOMAIN if session_setup else wire.ENDPOINT_RECEIPT_DOMAIN,
        )
        if not crypto.verify_ed25519_strict(cert.pk_bytes, msg, sig):
            raise TrustError("trust_invalid_signature", "endpoint_receipt signature invalid.")
        # Only verified E/ endpoint receipts advance per-eid endpoint_row_revs.
        self._check_fresh_against_bootstrap(
            bootstrap=bootstrap,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            config_dir=config_dir,
            eid=eid,
            row_rev=row_rev,
            ae=ae,
        )
        return VerifiedEndpointReceipt(
            tenant=tenant,
            eid=eid,
            state=state,
            ae=ae,
            row_rev=row_rev,
            tm_inc=tm_inc,
            pk32=pk32,
            generation=generation,
            floor_serial=floor_serial,
            krl_epoch=krl_epoch,
            authority_time=authority_time,
            kid=kid,
        )

    def verify_challenge_response(
        self,
        raw: Mapping[str, Any],
        *,
        bootstrap: VerifiedBootstrap,
        expected_op_kind: str,
        expected_tenant: str,
        expected_vault: str,
        expected_eid: str,
        expected_ae: int,
        config_dir: Path | None = None,
        now: float | None = None,
    ) -> VerifiedChallenge:
        if expected_op_kind not in ("share", "resolve"):
            raise TrustError("trust_invalid_object", "Challenge expected_op_kind invalid.")
        req_purposes: tuple[str, ...] = (
            ("share-op", "share-recipient") if expected_op_kind == "share" else ("resolve-op",)
        )
        active_bootstrap = bootstrap
        if isinstance(raw.get("bootstrap"), Mapping):
            active_bootstrap = self.verify_bootstrap(
                raw["bootstrap"],
                config_dir=config_dir,
                now=now,
                required_purposes=req_purposes,
            )
        challenge_id = _parse_str(raw, "challenge")
        if not wire.CHALLENGE_ID_V2_RE.fullmatch(challenge_id):
            raise TrustError("trust_invalid_object", "Invalid vch_ challenge id.")
        op_kind = _parse_str(raw, "op_kind")
        if op_kind != expected_op_kind:
            raise TrustError("trust_invalid_object", "Challenge op_kind mismatch.")
        tenant = _parse_str(raw, "tenant")
        vault = _parse_str(raw, "vault")
        eid = _parse_str(raw, "eid")
        if tenant != expected_tenant or vault != expected_vault or eid != expected_eid:
            raise TrustError("trust_invalid_object", "Challenge binding mismatch.")
        try:
            ledger = wire.parse_ledger_version(raw.get("ledger"))
        except ValueError as exc:
            raise TrustError("trust_invalid_object", "Invalid ledger string in challenge.") from exc
        ae = _parse_u64(raw, "ae")
        de_epoch = _parse_u64(raw, "de")
        dg_epoch = _parse_u64(raw, "dg")
        krl_epoch = _parse_u64(raw, "krl_epoch")
        floor_serial = _parse_u64(raw, "floor_serial")
        generation = _parse_u64(raw, "generation")
        exp_unix = _parse_u64(raw, "exp")
        kid = _parse_str(raw, "kid")
        sig = _parse_b64u(raw, "sig", expected_len=64)

        purpose = "share-op" if op_kind == "share" else "resolve-op"
        cert = active_bootstrap.cert_for(purpose, kid)
        active_bootstrap.check_valid_at(now, cert=cert)
        msg = wire.challenge_resp_sig_message(
            challenge_id=challenge_id,
            op_kind=op_kind,
            tenant=tenant,
            vault=vault,
            ledger=ledger,
            eid=eid,
            ae=ae,
            de_epoch=de_epoch,
            dg_epoch=dg_epoch,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            exp_unix=exp_unix,
            kid=kid,
        )
        if not crypto.verify_ed25519_strict(cert.pk_bytes, msg, sig):
            raise TrustError("trust_invalid_signature", "Challenge signature verification failed.")
        ts = int(time.time() if now is None else now)
        if ts >= exp_unix:
            raise TrustError("trust_expired", "Challenge has already expired.")
        self._check_fresh_against_bootstrap(
            bootstrap=active_bootstrap,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            config_dir=config_dir,
            eid=eid,
            ae=ae,
            persist_hwm=ae == expected_ae,
        )
        if ae != expected_ae:
            # Only current, cryptographically bound evidence can diagnose a stale local
            # activation. A refusal never advances the device epoch or authorizes an op.
            raise TrustError("trust_endpoint_epoch_mismatch", "Challenge endpoint epoch mismatch.")
        return VerifiedChallenge(
            challenge_id=challenge_id,
            op_kind=op_kind,
            tenant=tenant,
            vault=vault,
            ledger=ledger,
            eid=eid,
            ae=ae,
            de_epoch=de_epoch,
            dg_epoch=dg_epoch,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            exp_unix=exp_unix,
            kid=kid,
            bootstrap=active_bootstrap,
        )

    def verify_share_receipt(
        self,
        raw: Mapping[str, Any],
        *,
        bootstrap: VerifiedBootstrap,
        ctx: bytes,
        expected_op_id: str,
        expected_value_mac_digest: bytes,
        eid: str,
        expected_krl_epoch: int | None = None,
        expected_floor_serial: int | None = None,
        expected_generation: int | None = None,
        config_dir: Path | None = None,
        now: float | None = None,
    ) -> VerifiedShareReceipt:
        del eid  # Item/op row_rev must never conflate with E/ endpoint_row_revs (BLOCKER-1).
        # Spec §1.3 #2 & §5.1: share_receipt carries NO item name.
        if "name" in raw and raw["name"] is not None:
            raise TrustError(
                "trust_invalid_object",
                "share_receipt unexpectedly carried a plaintext name field.",
            )
        op_id = _parse_str(raw, "op")
        if op_id != expected_op_id:
            raise TrustError("trust_invalid_object", "share_receipt op_id mismatch.")
        item_id = _parse_str(raw, "item")
        state = _parse_str(raw, "state")
        row_rev = _parse_u64(raw, "row_rev")
        value_mac_digest = _parse_b64u(raw, "value_mac_digest", expected_len=32)
        if not hmac.compare_digest(value_mac_digest, expected_value_mac_digest):
            raise TrustError("trust_invalid_object", "share_receipt value_mac_digest mismatch.")
        expires_at = _parse_optional_rfc3339(raw, "expires_at")
        generation = _parse_u64(raw, "generation")
        floor_serial = _parse_u64(raw, "floor_serial")
        krl_epoch = _parse_u64(raw, "krl_epoch")
        authority_time = _parse_u64(raw, "authority_time")
        kid = _parse_str(raw, "kid")
        sig = _parse_b64u(raw, "sig", expected_len=64)

        # Outer JSON generation/krl_epoch/floor_serial are NOT directly in the share
        # receipt signature preimage (only bound via ctx_share); reject any relay
        # mismatch and never persist unauthenticated outer values to HWM (BLOCKER-2).
        want_krl = bootstrap.krl.krl_epoch if expected_krl_epoch is None else expected_krl_epoch
        want_floor = (
            bootstrap.floor.serial if expected_floor_serial is None else expected_floor_serial
        )
        want_gen = (
            bootstrap.floor.global_generation
            if expected_generation is None
            else expected_generation
        )
        if (krl_epoch, floor_serial, generation) != (want_krl, want_floor, want_gen):
            raise TrustError(
                "trust_invalid_object",
                "share_receipt outer generation/krl_epoch/floor_serial did not match "
                "verified context; refusing without modifying HWM.",
            )

        cert = bootstrap.cert_for("share-op", kid)
        bootstrap.check_valid_at(now, cert=cert)
        msg = wire.share_receipt_sig_message(
            ctx=ctx,
            op_id=op_id,
            item_id=item_id,
            state=state,
            row_rev=row_rev,
            value_mac_digest=value_mac_digest,
            kid=kid,
            authority_time=authority_time,
        )
        if not crypto.verify_ed25519_strict(cert.pk_bytes, msg, sig):
            raise TrustError(
                "trust_invalid_signature", "share_receipt signature verification failed."
            )
        # Verify HWM has not advanced past our ctx-bound epochs, without writing outer fields.
        check_and_advance_hwm(
            config_dir,
            krl_epoch=want_krl,
            floor_serial=want_floor,
            generation=want_gen,
            persist=False,
        )
        return VerifiedShareReceipt(
            op_id=op_id,
            item_id=item_id,
            state=state,
            row_rev=row_rev,
            value_mac_digest=value_mac_digest,
            expires_at=expires_at,
            generation=generation,
            floor_serial=floor_serial,
            krl_epoch=krl_epoch,
            authority_time=authority_time,
            kid=kid,
        )

    def verify_resolve_response_signature(
        self,
        raw: Mapping[str, Any],
        *,
        bootstrap: VerifiedBootstrap,
        ctx: bytes,
        expected_op_id: str,
        expected_item_id: str,
        expected_krl_epoch: int | None = None,
        expected_floor_serial: int | None = None,
        expected_generation: int | None = None,
        config_dir: Path | None = None,
        now: float | None = None,
    ) -> tuple[VerifiedResolveHeader, bytes]:
        """Verify Authority ``resolve-op`` Ed25519 signature BEFORE HPKE opening!

        Returns ``(header, sealed_bytes)`` only after strict signature, context,
        and HWM checks pass.
        """

        op_id = _parse_str(raw, "op")
        item_id = _parse_str(raw, "item")
        if op_id != expected_op_id or item_id != expected_item_id:
            raise TrustError("trust_invalid_object", "resolve response op/item mismatch.")
        kind = _parse_str(raw, "kind")
        if kind not in wire.ITEM_KIND_CODES:
            raise TrustError("trust_invalid_object", f"Unknown kind {kind!r} in resolve response.")
        expires_at = _parse_optional_rfc3339(raw, "expires_at")
        sealed = _parse_b64u(raw, "sealed")
        if len(sealed) < crypto.HPKE_MIN_SEALED_BYTES:
            raise TrustError("trust_invalid_object", "resolve sealed ciphertext too short.")
        result_digest = hashlib.sha256(sealed).digest()
        kid = _parse_str(raw, "kid")
        krl_epoch = _parse_u64(raw, "krl_epoch")
        floor_serial = _parse_u64(raw, "floor_serial")
        generation = _parse_u64(raw, "generation")
        authority_time = _parse_u64(raw, "authority_time")
        sig = _parse_b64u(raw, "sig", expected_len=64)

        # Outer JSON generation/krl_epoch/floor_serial are NOT directly in the resolve
        # response signature preimage (only bound via ctx_resolve); reject any relay
        # mutation and never persist unauthenticated outer fields to HWM (BLOCKER-2).
        want_krl = bootstrap.krl.krl_epoch if expected_krl_epoch is None else expected_krl_epoch
        want_floor = (
            bootstrap.floor.serial if expected_floor_serial is None else expected_floor_serial
        )
        want_gen = (
            bootstrap.floor.global_generation
            if expected_generation is None
            else expected_generation
        )
        if (krl_epoch, floor_serial, generation) != (want_krl, want_floor, want_gen):
            raise TrustError(
                "trust_invalid_object",
                "resolve response outer generation/krl_epoch/floor_serial did not match "
                "verified context; refusing without modifying HWM.",
            )

        cert = bootstrap.cert_for("resolve-op", kid)
        bootstrap.check_valid_at(now, cert=cert)
        msg = wire.resolve_resp_sig_message(
            ctx=ctx,
            result_digest=result_digest,
            kid=kid,
            authority_time=authority_time,
        )
        if not crypto.verify_ed25519_strict(cert.pk_bytes, msg, sig):
            raise TrustError(
                "trust_invalid_signature", "resolve response signature verification failed."
            )
        check_and_advance_hwm(
            config_dir,
            krl_epoch=want_krl,
            floor_serial=want_floor,
            generation=want_gen,
            persist=False,
        )
        return (
            VerifiedResolveHeader(
                op_id=op_id,
                item_id=item_id,
                kind=kind,
                expires_at=expires_at,
                kid=kid,
                krl_epoch=krl_epoch,
                floor_serial=floor_serial,
                generation=generation,
                authority_time=authority_time,
                result_digest=result_digest,
            ),
            sealed,
        )

    def verify_op_status_response(
        self,
        raw: Mapping[str, Any],
        *,
        bootstrap: VerifiedBootstrap,
        expected_op_id: str,
        eid: str,
        config_dir: Path | None = None,
        now: float | None = None,
    ) -> VerifiedOpStatus:
        del eid  # Operation row_rev must never conflate with E/ endpoint_row_revs (BLOCKER-1).
        op_id = _parse_str(raw, "op")
        if op_id != expected_op_id:
            raise TrustError("trust_invalid_object", "op_status op_id mismatch.")
        state = _parse_str(raw, "state")
        if state not in VALID_OP_STATUS_STATES:
            raise TrustError("trust_invalid_object", f"Unknown op_status state {state!r}.")
        row_rev = _parse_u64(raw, "row_rev")
        krl_epoch = _parse_u64(raw, "krl_epoch")
        floor_serial = _parse_u64(raw, "floor_serial")
        generation = _parse_u64(raw, "generation")
        authority_time = _parse_u64(raw, "authority_time")
        kid = _parse_str(raw, "kid")
        sig = _parse_b64u(raw, "sig", expected_len=64)

        purpose = "share-op" if wire.OP_SHARE_ID_RE.fullmatch(op_id) else "resolve-op"
        cert = bootstrap.cert_for(purpose, kid)
        bootstrap.check_valid_at(now, cert=cert)
        msg = wire.op_status_resp_sig_message(
            op_id=op_id,
            state=state,
            row_rev=row_rev,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            authority_time=authority_time,
            kid=kid,
        )
        if not crypto.verify_ed25519_strict(cert.pk_bytes, msg, sig):
            raise TrustError("trust_invalid_signature", "op_status signature verification failed.")
        self._check_fresh_against_bootstrap(
            bootstrap=bootstrap,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            config_dir=config_dir,
        )
        return VerifiedOpStatus(
            op_id=op_id,
            state=state,
            row_rev=row_rev,
            krl_epoch=krl_epoch,
            floor_serial=floor_serial,
            generation=generation,
            authority_time=authority_time,
            kid=kid,
        )
