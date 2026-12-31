"""Owner-device custody state for Radient Cloud ``refresh_custody`` leases (S3).

Design §4.6 — the authoritative protocol for this slice:

* **Single refresher.** While an active ``refresh_custody`` custody entry exists
  for a credential key, THIS laptop must not refresh that credential locally:
  the lease service is the one refresher. The owner's resolution path calls
  ``POST /v1/remote-compute/cloud/credential-leases/:id/bearer`` and uses the
  returned access token from process memory only — it is never written to
  ``auth.db``, the secret store, a log line or a transcript.
* **Handback.** When the user turns custody off (or the laptop wakes and wants
  its own credential back) the laptop calls ``POST …/:id/handback``, atomically
  rewrites its local row (``auth.db`` / secret store) from the returned rotated
  material, drops the custody entry, and only then may local refresh resume.
  A handback response that carries no material keeps custody in place: resuming
  local refresh with the stale pre-rotation token is what logs the user out.
* **Expired while offline.** The first online sync reads
  ``GET /credential-leases?include=returned_custody`` (7-day retention inside
  the server) and restores any returned material before purging the entry.

The custody registry (``<config_dir>/cloud_credential_custody.json``) is
METADATA ONLY: key, lease id, kind, label, state, expiry, material version.
It is written atomically (temp file + ``os.replace``) with mode 0600; no
secret value ever reaches it.

The wire contract this module implements against the server half (S3,
agent-server), in ``cloud_client.py``:

* ``POST /credential-leases/:id/bearer`` body ``{}`` → JSON carrying
  ``access_token`` and ``expires_at`` (top-level, or under ``bearer`` /
  ``material`` / ``lease``). Metadata only on the client side: the token
  stays in :class:`LeaseBearer` (``repr=False``) and the process-memory cache.
* ``POST /credential-leases/:id/handback`` body ``{}`` → JSON with the
  current ``material`` (top-level or under ``lease``) and a non-``active``
  state. Material is the sealed payload shape from design §4.2.
* ``GET /credential-leases?include=returned_custody`` → ``{leases: [...]}``;
  returned rows carry their material within the retention window.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from local_operator.remote_compute.errors import InvalidRequest, RemoteComputeError

logger = logging.getLogger(__name__)

#: Registry file name in the config dir (metadata only).
CUSTODY_REGISTRY_NAME = "cloud_credential_custody.json"
CUSTODY_REGISTRY_VERSION = 1

#: Refresh lead applied to a cached custody bearer (same 5 min the server uses).
BEARER_EXPIRY_LEEWAY_S = 300.0

#: Upper bound on waiting for the registry lock before failing with a retryable error.
REGISTRY_LOCK_TIMEOUT_S = 5.0

#: State names a handback response may use for "custody ended".
_RETURNED_STATES = frozenset(
    {"returned", "handed_back", "revoked", "expired", "ended", "completed"}
)

#: Lease keys understood by the local rewrite adapters.
GITHUB_KEY = "github"
MCP_KEY_PREFIX = "mcp:"
SECRET_KEY_PREFIX = "secret:"


class CustodyError(RemoteComputeError):
    """A custody operation refused; the message never carries material."""


class CustodyNotActive(CustodyError):
    """No active custody lease is recorded for this key on this device."""

    def __init__(self, key: str) -> None:
        super().__init__(
            f"credential key {key!r} is not in Radient Cloud refresh custody on this device",
            code="custody_not_active",
            status=409,
        )
        self.key = key


class CustodyHandbackError(CustodyError):
    """Handback did not yield material the laptop could atomically adopt."""

    def __init__(self, message: str, *, code: str = "custody_handback_failed") -> None:
        super().__init__(message, code=code, status=502)


class CustodyRegistryBusy(CustodyError):
    """Another process held the custody registry lock past the wait bound."""

    def __init__(self) -> None:
        super().__init__(
            "another process is updating the credential custody registry; retry shortly",
            code="custody_registry_busy",
            status=503,
        )


class CustodyRegistryUnavailable(CustodyError):
    """The custody registry exists but cannot be read/parsed.

    Fail CLOSED: an unreadable registry is NOT "no custody" — the single-refresher
    gate must keep blocking local refresh rather than resuming it against tokens
    the lease service may already be rotating.
    """

    def __init__(self) -> None:
        super().__init__(
            "the credential custody registry is unreadable; refusing to resume local refresh "
            "(re-run `lop cloud credentials reconcile` or repair the registry file)",
            code="custody_registry_unavailable",
            status=503,
        )


@dataclasses.dataclass(frozen=True)
class CustodyEntry:
    """One metadata-only custody record (no secret value)."""

    key: str
    lease_id: str
    kind: str = "refresh_custody"
    label: str = ""
    state: str = "active"
    expires_at: str | None = None
    material_version: Any = None
    recorded_at: float | None = None


@dataclasses.dataclass(frozen=True)
class LeaseBearer:
    """A server-resolved bearer for the owner device. In memory only."""

    lease_id: str
    key: str
    access_token: str = dataclasses.field(repr=False)
    expires_at: str | None = None
    material_version: Any = None
    scope: str | None = None


# ---------------------------------------------------------------------------
# Time helpers

def _parse_iso_epoch(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.timezone.utc)
    return moment.timestamp()


#: Public alias: the GitHub App serve path reasons about a bearer's deadline.
parse_iso_epoch = _parse_iso_epoch


def _iso_epoch(moment: float) -> str:
    return datetime.datetime.fromtimestamp(moment, tz=datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _resolve_root(config_dir: Path | None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    from local_operator.paths import config_dir as default_config_dir

    return default_config_dir()


# ---------------------------------------------------------------------------
# Registry (metadata only, atomic, 0600)

def custody_registry_path(root: Path | None = None) -> Path:
    return _resolve_root(root) / CUSTODY_REGISTRY_NAME


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:  # pragma: no cover - exotic filesystems
        pass
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    # Durability of the rename itself; failure is not a write failure.
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:  # pragma: no cover - platform dependent
        pass


def load_custody_registry(root: Path | None = None) -> dict[str, Any]:
    """The registry document, or an empty one only when it is ABSENT.

    An OSError or corrupt JSON raises :class:`CustodyRegistryUnavailable` instead
    of yielding an empty registry: treating unreadable as "no custody" would
    make the single-refresher gate fail open (S-5).
    """
    path = custody_registry_path(root)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"version": CUSTODY_REGISTRY_VERSION, "leases": {}}
    except OSError:
        logger.warning("custody registry unreadable")
        raise CustodyRegistryUnavailable() from None
    try:
        doc = json.loads(raw)
    except ValueError:
        logger.warning("custody registry is not valid JSON")
        raise CustodyRegistryUnavailable() from None
    if not isinstance(doc, dict) or not isinstance(doc.get("leases"), dict):
        logger.warning("custody registry has an unexpected shape")
        raise CustodyRegistryUnavailable()
    return doc


def _platform_is_windows() -> bool:
    """Split out so the Windows lock branch is testable on a POSIX host."""
    return os.name == "nt"


def _acquire_file_lock(fd: int) -> None:
    """Take an exclusive lock on ``fd``, bounded by REGISTRY_LOCK_TIMEOUT_S.

    fcntl is imported lazily: remote compute supports Windows, where fcntl does
    not exist. There the cross-process lock uses msvcrt's one-byte lock on a
    nonzero offset (the same shape the Windows file-locking API expects); when
    neither module is importable the caller still proceeds — registry writes
    stay atomic via temp + os.replace, so the worst case is a lost sibling
    update, never a torn file.
    """
    deadline = time.monotonic() + REGISTRY_LOCK_TIMEOUT_S
    if _platform_is_windows():
        try:
            import msvcrt
        except ImportError:
            return
        while True:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise CustodyRegistryBusy() from None
                time.sleep(0.05)
    try:
        import fcntl
    except ImportError:
        return
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise CustodyRegistryBusy() from None
            time.sleep(0.05)


def _release_file_lock(fd: int) -> None:
    if _platform_is_windows():
        try:
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 — best effort, the fd closes next
            pass
        return
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
    except ImportError:
        return


@contextlib.contextmanager
def _registry_lock(root: Path | None = None):
    """Cross-process lock for registry read-modify-write (S-9)."""
    path = custody_registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        _acquire_file_lock(fd)
        try:
            yield
        finally:
            _release_file_lock(fd)
    finally:
        os.close(fd)


def _save_custody_registry(doc: dict[str, Any], root: Path | None = None) -> None:
    _atomic_write_json(custody_registry_path(root), {"version": CUSTODY_REGISTRY_VERSION, **doc})


def _entry_from_record(key: str, record: Mapping[str, Any]) -> CustodyEntry | None:
    lease_id = str(record.get("lease_id") or "").strip()
    if not lease_id:
        return None
    version = record.get("material_version")
    return CustodyEntry(
        key=key,
        lease_id=lease_id,
        kind=str(record.get("kind") or "refresh_custody"),
        label=str(record.get("label") or ""),
        state=str(record.get("state") or "active"),
        expires_at=str(record["expires_at"]) if record.get("expires_at") else None,
        material_version=version,
        recorded_at=float(record["recorded_at"]) if record.get("recorded_at") else None,
    )


def list_custody_entries(root: Path | None = None) -> list[CustodyEntry]:
    doc = load_custody_registry(root)
    out: list[CustodyEntry] = []
    for key, record in doc.get("leases", {}).items():
        if isinstance(record, Mapping):
            entry = _entry_from_record(str(key), record)
            if entry is not None:
                out.append(entry)
    return sorted(out, key=lambda e: e.key)


def custody_entry_for_key(key: str, root: Path | None = None) -> CustodyEntry | None:
    doc = load_custody_registry(root)
    record = doc.get("leases", {}).get(key)
    if not isinstance(record, Mapping):
        return None
    return _entry_from_record(key, record)


def custody_entry_for_lease(lease_id: str, root: Path | None = None) -> CustodyEntry | None:
    for entry in list_custody_entries(root):
        if entry.lease_id == lease_id:
            return entry
    return None


def custody_active_for_key(key: str, root: Path | None = None) -> bool:
    """Whether this device is under an active custody lease for ``key``.

    Presence of an active entry is the single-refresher gate: even an entry
    whose ``expires_at`` passed while offline still blocks local refresh until
    the handback-read (``reconcile_custody_leases``) restores the rotated
    material — refreshing locally with the stale token is exactly what would
    log the user out. A registry that is unreadable/corrupt also answers True
    (fail closed: custody-unknown refuses local refresh).
    """
    try:
        entry = custody_entry_for_key(key, root)
    except CustodyRegistryUnavailable:
        logger.warning("credential custody registry unreadable; treating %s as in custody", key)
        return True
    return entry is not None and entry.state == "active"


def record_custody_lease(
    key: str,
    lease_id: str,
    *,
    kind: str = "refresh_custody",
    label: str = "",
    expires_at: str | None = None,
    material_version: Any = None,
    root: Path | None = None,
) -> CustodyEntry:
    """Record an active custody lease for ``key`` (metadata only)."""
    if not key or not lease_id:
        raise InvalidRequest("key and lease_id are required", code="invalid_request", status=400)
    with _registry_lock(root):
        return _record_custody_lease_locked(
            key,
            lease_id,
            kind=kind,
            label=label,
            expires_at=expires_at,
            material_version=material_version,
            root=root,
        )


def _record_custody_lease_locked(
    key: str,
    lease_id: str,
    *,
    kind: str = "refresh_custody",
    label: str = "",
    expires_at: str | None = None,
    material_version: Any = None,
    root: Path | None = None,
) -> CustodyEntry:
    doc = load_custody_registry(root)
    leases = doc.setdefault("leases", {})
    lease_record = {
        "lease_id": lease_id,
        "kind": kind,
        "label": label,
        "state": "active",
        "expires_at": expires_at,
        "material_version": material_version,
        "recorded_at": time.time(),
    }
    leases[key] = {k: v for k, v in lease_record.items() if v is not None}
    _save_custody_registry(doc, root)
    return CustodyEntry(
        key=key,
        lease_id=lease_id,
        kind=kind,
        label=label,
        state="active",
        expires_at=expires_at,
        material_version=material_version,
        recorded_at=lease_record["recorded_at"],
    )


def forget_custody_lease(
    *, key: str | None = None, lease_id: str | None = None, root: Path | None = None
) -> bool:
    """Drop the custody entry for ``key`` or ``lease_id``. Returns whether one was removed."""
    with _registry_lock(root):
        doc = load_custody_registry(root)
        leases = doc.get("leases", {})
        removed = False
        if key is not None and key in leases:
            leases.pop(key, None)
            removed = True
        if lease_id is not None:
            for stored_key, record in list(leases.items()):
                if isinstance(record, Mapping) and str(record.get("lease_id") or "") == lease_id:
                    leases.pop(stored_key, None)
                    removed = True
        if removed:
            _save_custody_registry(doc, root)
        return removed


def _update_custody_metadata(
    key: str,
    *,
    state: str | None = None,
    expires_at: str | None = None,
    material_version: Any = None,
    root: Path | None = None,
) -> None:
    with _registry_lock(root):
        doc = load_custody_registry(root)
        leases = doc.get("leases", {})
        record = leases.get(key)
        if not isinstance(record, dict):
            return
        if state:
            record["state"] = state
        if expires_at:
            record["expires_at"] = expires_at
        if material_version is not None:
            record["material_version"] = material_version
        _save_custody_registry(doc, root)


# ---------------------------------------------------------------------------
# In-process bearer cache (memory only)

_BEARER_CACHE: dict[str, tuple[LeaseBearer, float | None]] = {}
_BEARER_LOCK = threading.Lock()


def clear_custody_bearer_cache() -> None:
    """Drop every cached custody bearer (tests, logout, panic)."""
    with _BEARER_LOCK:
        _BEARER_CACHE.clear()


def _cached_bearer(lease_id: str, now: float) -> LeaseBearer | None:
    with _BEARER_LOCK:
        hit = _BEARER_CACHE.get(lease_id)
    if hit is None:
        return None
    bearer, deadline = hit
    if deadline is not None and now + BEARER_EXPIRY_LEEWAY_S >= deadline:
        return None
    return bearer


def _store_bearer(bearer: LeaseBearer) -> None:
    deadline = _parse_iso_epoch(bearer.expires_at)
    with _BEARER_LOCK:
        _BEARER_CACHE[bearer.lease_id] = (bearer, deadline)


def _forget_cached_bearer(lease_id: str) -> None:
    with _BEARER_LOCK:
        _BEARER_CACHE.pop(lease_id, None)


# ---------------------------------------------------------------------------
# Payload parsing (tolerant across the documented response shapes)

def _mapping_views(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    views: list[Mapping[str, Any]] = [payload]
    for field in ("bearer", "lease", "material", "credential"):
        nested = payload.get(field)
        if isinstance(nested, Mapping):
            views.append(nested)
            inner = nested.get("material")
            if isinstance(inner, Mapping):
                views.append(inner)
    return views


def _extract_bearer(payload: Mapping[str, Any], default_lease_id: str, key: str) -> LeaseBearer:
    token = ""
    expires_at: str | None = None
    material_version: Any = None
    scope: str | None = None
    for view in _mapping_views(payload):
        raw = view.get("access_token")
        if isinstance(raw, str) and raw.strip() and not token:
            token = raw.strip()
        if expires_at is None and isinstance(view.get("expires_at"), str):
            expires_at = view["expires_at"] or None
        if material_version is None and view.get("material_version") is not None:
            material_version = view.get("material_version")
        if scope is None and isinstance(view.get("scope"), str):
            scope = view["scope"] or None
    if not token:
        raise RemoteComputeError(
            "the credential lease bearer response carried no access token",
            code="credential_lease_bearer_missing",
            status=502,
        )
    return LeaseBearer(
        lease_id=str(payload.get("lease_id") or default_lease_id),
        key=str(payload.get("key") or key),
        access_token=token,
        expires_at=expires_at,
        material_version=material_version,
        scope=scope,
    )


def extract_handback_material(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    """The material a handback response carries, or ``None`` when absent.

    The handback route is the one owner route that returns material (design
    §4.4). Accepted shapes: ``{material: {...}}``, ``{lease: {material: {...}}}``,
    ``{returned_custody: {...}}`` or the material fields at the top level.
    """
    candidates: list[Any] = [
        payload.get("material"),
        payload.get("returned_custody"),
        payload.get("credential"),
    ]
    lease = payload.get("lease")
    if isinstance(lease, Mapping):
        candidates.extend([lease.get("material"), lease.get("returned_custody")])
    for candidate in candidates:
        if isinstance(candidate, Mapping) and candidate:
            return dict(candidate)
    if any(field in payload for field in ("access_token", "refresh_token", "app")):
        material = {
            field: payload[field]
            for field in (
                "access_token",
                "refresh_token",
                "expires_at",
                "scope",
                "account_label",
                "token_type",
                "client",
                "app",
            )
            if field in payload
        }
        return material or None
    return None


def _response_state(payload: Mapping[str, Any]) -> str:
    """Normalized custody state from server metadata or a handback response.

    The server emits ``refresh_state`` ("active"|"returned") plus a nullable
    ``revoked_at``; ``state``/``status`` are tolerated for mocks and older
    shapes. A non-null ``revoked_at`` with no explicit state reads "revoked".
    """
    lease = payload.get("lease")
    lease_view: Mapping[str, Any] = lease if isinstance(lease, Mapping) else {}
    for view in (payload, lease_view):
        for field in ("refresh_state", "state", "status"):
            value = view.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
    for view in (payload, lease_view):
        if view.get("revoked_at"):
            return "revoked"
    return ""


# ---------------------------------------------------------------------------
# Local rewrite adapters (handback → local store, atomic)

def _set_local_secret(name: str, value: bytes, root: Path) -> None:
    """Create or update one secret in the local encrypted store."""
    from local_operator.secrets.access import open_store

    store = open_store(root, create=True)
    try:
        store.update(name, value)
    except Exception as exc:  # noqa: BLE001 — absent name is a create, not a failure
        from local_operator.secrets.errors import SecretNotFound

        if not isinstance(exc, SecretNotFound):
            # Some errors wrap the NotFound; fall through to set() only when the
            # name is genuinely absent.
            try:
                store.describe(name)
            except Exception:  # noqa: BLE001
                store.set(name, value, description="Radient Cloud credential")
                return
            raise
        store.set(name, value, description="Radient Cloud credential")


def _apply_github_app_material(material: Mapping[str, Any], root: Path) -> dict[str, Any]:
    app = material.get("app")
    if not isinstance(app, Mapping):
        app = {
            field: material[field]
            for field in ("app_id", "installation_id", "pem", "private_key")
            if field in material
        }
    app_id = str(app.get("app_id") or "").strip()
    installation_id = str(app.get("installation_id") or "").strip()
    pem = str(app.get("pem") or app.get("private_key") or "")
    if not app_id or not installation_id or not pem:
        raise CustodyHandbackError(
            "handback material for github did not carry app_id, installation_id and pem",
            code="custody_handback_invalid_material",
        )
    payload = json.dumps(
        {"app_id": app_id, "installation_id": installation_id, "private_key": pem}
    ).encode("utf-8")
    _set_local_secret("GITHUB_APP", payload, root)
    return {"key": GITHUB_KEY, "storage": "secret:GITHUB_APP"}


def _apply_mcp_material(url: str, material: Mapping[str, Any], root: Path) -> dict[str, Any]:
    from local_operator.mcp.auth import MCP_OAUTH_PROVIDER, McpTokenStorage
    from local_operator.providers.auth_store import AuthStore

    refresh = material.get("refresh_token")
    if not isinstance(refresh, str) or not refresh.strip():
        # A custody lease for mcp:<url> only exists when the published payload
        # carried a refresh token, so the server provably holds one (S-3).
        # Adopting an access-token-only handback would keep the stale local
        # refresh token and drop custody.
        raise CustodyHandbackError(
            "handback material for an MCP custody lease carried no refresh_token; "
            "keeping custody so the stale local refresh token is not resumed",
            code="custody_handback_invalid_material",
        )
    storage = McpTokenStorage(url, AuthStore(db_path=root / "auth.db", config_dir=root))
    if not storage.apply_handback_material(material):
        raise CustodyHandbackError(
            "handback material for an MCP lease carried no access or refresh token",
            code="custody_handback_invalid_material",
        )
    return {"key": f"{MCP_KEY_PREFIX}{url}", "storage": MCP_OAUTH_PROVIDER}


def _apply_secret_material(name: str, material: Mapping[str, Any], root: Path) -> dict[str, Any]:
    token = material.get("access_token")
    if not isinstance(token, str) or not token:
        raise CustodyHandbackError(
            "handback material for a secret lease carried no access_token",
            code="custody_handback_invalid_material",
        )
    _set_local_secret(name, token.encode("utf-8"), root)
    return {"key": f"{SECRET_KEY_PREFIX}{name}", "storage": f"secret:{name}"}


def apply_handback_material(
    key: str, material: Mapping[str, Any], *, config_dir: Path | None = None
) -> dict[str, Any]:
    """Atomically rewrite the local store row for ``key`` from handback material.

    Raises :class:`CustodyHandbackError` when the material cannot be mapped to
    this key — the caller must NOT forget the custody entry in that case, so
    local refresh stays blocked rather than resuming with a stale token.
    """
    root = _resolve_root(config_dir)
    if not isinstance(material, Mapping) or not material:
        raise CustodyHandbackError(
            "handback carried no material", code="custody_handback_invalid_material"
        )
    if key == GITHUB_KEY:
        return _apply_github_app_material(material, root)
    if key.startswith(MCP_KEY_PREFIX):
        url = key[len(MCP_KEY_PREFIX) :]
        if not url:
            raise CustodyHandbackError(
                "custody key mcp: has no server url", code="custody_handback_invalid_material"
            )
        return _apply_mcp_material(url, material, root)
    if key.startswith(SECRET_KEY_PREFIX):
        name = key[len(SECRET_KEY_PREFIX) :]
        if not name:
            raise CustodyHandbackError(
                "custody key secret: has no secret name", code="custody_handback_invalid_material"
            )
        return _apply_secret_material(name, material, root)
    raise CustodyHandbackError(
        f"no local rewrite adapter for custody key {key!r}",
        code="custody_handback_unsupported_key",
    )


# ---------------------------------------------------------------------------
# Network operations (bearer, handback, expired-while-offline reconcile)

def _make_client() -> Any:
    from local_operator.remote_compute.cloud_client import CloudComputeClient

    return CloudComputeClient()


async def resolve_custody_bearer(
    key: str,
    *,
    config_dir: Path | None = None,
    client: Any = None,
    force: bool = False,
    now: float | None = None,
) -> LeaseBearer:
    """A fresh access token for ``key`` from the lease service (single refresher).

    Memory only: the token lives in the returned :class:`LeaseBearer` and the
    process-local cache keyed by lease id, never in a file or a log line.
    A cached bearer within :data:`BEARER_EXPIRY_LEEWAY_S` of its expiry is
    re-resolved; the lease service serializes provider refreshes under its
    row lock, so concurrent callers converge on one refresh.
    """
    root = _resolve_root(config_dir)
    entry = custody_entry_for_key(key, root)
    if entry is None or entry.state != "active":
        raise CustodyNotActive(key)
    current = time.time() if now is None else now
    if not force:
        cached = _cached_bearer(entry.lease_id, current)
        if cached is not None:
            return cached
    owns_client = client is None
    lease_client = client if client is not None else _make_client()
    try:
        payload = await lease_client.credential_lease_bearer(entry.lease_id)
    finally:
        if owns_client:
            try:
                await lease_client.aclose()
            except Exception:  # noqa: BLE001 — close best-effort
                pass
    bearer = _extract_bearer(payload if isinstance(payload, Mapping) else {}, entry.lease_id, key)
    _store_bearer(bearer)
    if bearer.material_version is not None and bearer.material_version != entry.material_version:
        _update_custody_metadata(
            key, material_version=bearer.material_version, root=root
        )
    return bearer


async def handback_custody_lease(
    *,
    key: str | None = None,
    lease_id: str | None = None,
    config_dir: Path | None = None,
    client: Any = None,
) -> dict[str, Any]:
    """Return the rotated material for a custody lease and end custody.

    Ordering matters (design §4.6.4): handback → atomic local rewrite → drop
    the custody entry → local refresh may resume. Any failure before the local
    write completes leaves the entry in place so local refresh stays blocked.
    Returns metadata only (never material).
    """
    root = _resolve_root(config_dir)
    entry: CustodyEntry | None = None
    if key:
        entry = custody_entry_for_key(key, root)
    if entry is None and lease_id:
        entry = custody_entry_for_lease(lease_id, root)
    if entry is None and not (key and lease_id):
        raise CustodyNotActive(key or lease_id or "")
    target_key = entry.key if entry is not None else str(key or "")
    target_lease = entry.lease_id if entry is not None else str(lease_id or "")
    if not target_lease:
        raise CustodyNotActive(target_key)

    owns_client = client is None
    lease_client = client if client is not None else _make_client()
    try:
        payload = await lease_client.handback_credential_lease(target_lease)
    finally:
        if owns_client:
            try:
                await lease_client.aclose()
            except Exception:  # noqa: BLE001
                pass
    if not isinstance(payload, Mapping):
        raise CustodyHandbackError("handback returned an unreadable payload")
    state = _response_state(payload)
    if state not in _RETURNED_STATES:
        # Fail closed (S-4): absent/unknown state (or still active) must not
        # resume local refresh while the lease service may still hold custody.
        raise CustodyHandbackError(
            f"the lease service answered handback with state {state or 'missing'!r}, "
            "not a terminal returned/revoked state; custody stays recorded",
            code="custody_handback_not_ended"
            if state == "active"
            else "custody_handback_state_unknown",
        )
    material = extract_handback_material(payload)
    if material is None:
        raise CustodyHandbackError(
            "the lease service answered handback without the rotated material; "
            "custody stays recorded so local refresh does not resume with a stale token",
            code="custody_handback_no_material",
        )
    if not target_key:
        # A lease id-only handback still needs a key to pick its adapter; the
        # response's `key` names it.
        response_key = payload.get("key")
        if isinstance(response_key, str) and response_key.strip():
            target_key = response_key.strip()
    if not target_key:
        raise CustodyHandbackError(
            "handback response named no credential key; cannot rewrite the local row",
            code="custody_handback_no_key",
        )
    apply_handback_material(target_key, material, config_dir=root)
    forget_custody_lease(key=target_key, root=root)
    forget_custody_lease(lease_id=target_lease, root=root)
    _forget_cached_bearer(target_lease)
    raw_lease = payload.get("lease")
    lease_block: Mapping[str, Any] = raw_lease if isinstance(raw_lease, Mapping) else {}
    row: dict[str, Any] = {
        "key": target_key,
        "kind": str(
            lease_block.get("kind")
            or payload.get("kind")
            or (entry.kind if entry is not None else "refresh_custody")
        ),
        "action": "handed_back",
        "lease_id": target_lease,
    }
    for field in ("expires_at", "material_version"):
        value = lease_block.get(field) if isinstance(lease_block, Mapping) else None
        if value is None:
            value = payload.get(field)
        if value is not None:
            row[field] = value
    return row


async def reconcile_custody_leases(
    client: Any = None,
    *,
    config_dir: Path | None = None,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """First-online-sync reconciliation for custody leases (design §4.6.4).

    Reads ``GET /credential-leases?include=returned_custody`` (7-day retention
    window on the server) and, per local custody entry:

    * active on the server → refresh local metadata;
    * returned/expired/revoked AND carrying material → restore the local row
      atomically, then drop the entry (``action=restored``);
    * ended without material, or absent from the server (past retention) →
      drop the entry (``action=purged``); the local credential needs re-auth.

    Returns metadata rows only. This is the only path that may resume local
    refresh after a lease expired while this device was offline.
    """
    root = _resolve_root(config_dir)
    entries = list_custody_entries(root)
    if not entries:
        return []
    current = time.time() if now is None else now
    owns_client = client is None
    lease_client = client if client is not None else _make_client()
    try:
        payload = await lease_client.list_credential_leases(include_returned_custody=True)
    finally:
        if owns_client:
            try:
                await lease_client.aclose()
            except Exception:  # noqa: BLE001
                pass
    rows = payload.get("leases") if isinstance(payload, Mapping) else None
    server_rows = (
        [row for row in rows if isinstance(row, Mapping)] if isinstance(rows, list) else []
    )
    by_lease = {
        str(row.get("lease_id") or ""): row for row in server_rows if row.get("lease_id")
    }
    by_key: dict[str, Mapping[str, Any]] = {}
    for row in server_rows:
        row_key = row.get("key")
        if isinstance(row_key, str) and row_key:
            by_key[row_key] = row
    results: list[dict[str, Any]] = []
    for entry in entries:
        row = by_lease.get(entry.lease_id)
        mismatched = False
        if row is not None:
            row_key = row.get("key")
            if isinstance(row_key, str) and row_key and row_key != entry.key:
                # S-8: never adopt a row that names a different credential key.
                # Anomalous server answer: fail closed keeping the custody entry.
                row = None
                mismatched = True
        if row is None and not mismatched:
            row = by_key.get(entry.key)
        state = _response_state(row) if row is not None else ""
        expires_epoch = _parse_iso_epoch(row.get("expires_at")) if row is not None else None
        revoked_at = bool(row.get("revoked_at")) if row is not None else False
        if revoked_at:
            # A cross-device explicit revoke leaves refresh_state="active" with a
            # non-null revoked_at: custody has ENDED, classify it as revoked.
            state = "revoked"
        # Only an explicitly active refresh_state with no revoked_at and an
        # unexpired lease is active; unknown shapes are NOT classified active
        # (MAJOR 3).
        server_active = (
            row is not None
            and state == "active"
            and not revoked_at
            and (expires_epoch is None or expires_epoch > current)
        )
        result: dict[str, Any] = {
            "key": entry.key,
            "kind": entry.kind,
            "lease_id": entry.lease_id,
        }
        if server_active and row is not None:
            _update_custody_metadata(
                entry.key,
                state="active",
                expires_at=str(row.get("expires_at")) if row.get("expires_at") else None,
                material_version=row.get("material_version"),
                root=root,
            )
            result["action"] = "active"
            if row.get("expires_at") is not None:
                result["expires_at"] = row.get("expires_at")
            results.append(result)
            continue
        material = extract_handback_material(row) if row is not None else None
        if material:
            try:
                apply_handback_material(entry.key, material, config_dir=root)
            except CustodyHandbackError as exc:
                result["action"] = "restore_failed"
                result["error"] = str(exc)
                results.append(result)
                continue
            forget_custody_lease(key=entry.key, root=root)
            _forget_cached_bearer(entry.lease_id)
            result["action"] = "restored"
            results.append(result)
            continue
        if mismatched:
            result["action"] = "unknown"
            results.append(result)
            continue
        if row is None:
            # Gone from the server (past the retention window): nothing to
            # restore; purge so local refresh can resume (a re-auth may be needed).
            forget_custody_lease(key=entry.key, root=root)
            _forget_cached_bearer(entry.lease_id)
            result["action"] = "purged"
            results.append(result)
            continue
        if state in _RETURNED_STATES or (
            expires_epoch is not None and expires_epoch <= current
        ):
            forget_custody_lease(key=entry.key, root=root)
            _forget_cached_bearer(entry.lease_id)
            result["action"] = "purged"
            results.append(result)
            continue
        # Ambiguous/unknown server state and no material: keep the entry so
        # local refresh stays blocked (fail closed).
        result["action"] = "unknown"
        results.append(result)
    return results


__all__ = [
    "BEARER_EXPIRY_LEEWAY_S",
    "CUSTODY_REGISTRY_NAME",
    "CustodyEntry",
    "CustodyError",
    "CustodyHandbackError",
    "CustodyNotActive",
    "LeaseBearer",
    "apply_handback_material",
    "clear_custody_bearer_cache",
    "custody_active_for_key",
    "custody_entry_for_key",
    "custody_entry_for_lease",
    "custody_registry_path",
    "extract_handback_material",
    "forget_custody_lease",
    "handback_custody_lease",
    "list_custody_entries",
    "parse_iso_epoch",
    "load_custody_registry",
    "record_custody_lease",
    "reconcile_custody_leases",
    "resolve_custody_bearer",
]
