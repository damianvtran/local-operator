"""Durable, fail-closed identity for Computer's one shortcut session per binding.

The registry lives below the config root, never ``run/``: cleanup may sweep the
latter while the conversation must remain discoverable.  Each record contains
only the conservative UI binding, the stable local create request id and
revision, the first-use cwd/model hints, and the resulting local session id.  It
deliberately has no tokens, native companion identifiers, peer targets, or
secret material.  ``root_key`` is a full SHA-256 of the resolved config root:
a stable, non-path-revealing cache namespace, NOT a secret or auth boundary.

``create=false`` readers do not create a directory, lock, record, or receipt.
Writers hold one :class:`local_operator.wakes.lock.WakeWriteLock` per binding
across the complete read/create/write transaction.  The shared lock follows a
symlink when opening its file, so this module adds narrow lstat/fstat identity
checks before and after acquisition rather than implementing another platform
lock.  Corrupt, future, foreign-owned, or symlinked state is always a typed
refusal; only a definitively absent session directory counts as deletion.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from local_operator.atomic_files import atomic_write_text
from local_operator.wakes.lock import LOCK_WAIT_S as _WAKE_LOCK_WAIT_S
from local_operator.wakes.lock import WakeWriteLock

SCHEMA_VERSION = 1
BINDING_PATTERN = r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$"
SESSION_ID_PATTERN = r"^[a-f0-9]{12}$"
# Keep the shared wake-lock bound rather than inventing a smaller timeout.  The
# dedicated real-create rig on 2026-12-17 (n=10, concurrent lint load) measured
# 14.085 ms median / 19.958 ms max hold; 15 s retains headroom for loaded hosts,
# receipt SQLite, and filesystem variance while still bounding a wedged peer.
LOCK_WAIT_S = _WAKE_LOCK_WAIT_S

_REGISTRY_PARENT = "computer-use"
_REGISTRY_DIRECTORY = "session-registry"
_BINDING_RE = re.compile(BINDING_PATTERN)
_SESSION_ID_RE = re.compile(SESSION_ID_PATTERN)
_REVISION_RE = re.compile(r"^[a-f0-9]{32}$")
_RECORD_FIELDS = {
    "schema_version",
    "binding",
    "request_id",
    "revision",
    "cwd",
    "model",
    "session_id",
    "created_at",
}
_RECORD_FIELDS_WITH_RECEIPT = _RECORD_FIELDS | {"receipt_store"}
_MODEL_FIELDS = {"provider", "model_id", "reasoning_effort", "fast_mode"}


class SessionRegistryError(RuntimeError):
    """A code-only refusal safe to map to an HTTP detail object."""

    def __init__(
        self,
        code: str,
        *,
        status: int = 409,
        retryable: bool = False,
        retry_after_ms: int | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.status = status
        self.retryable = retryable
        self.retry_after_ms = retry_after_ms


@dataclass(frozen=True)
class SessionRecord:
    """The complete schema-v1 record; ``cwd``/``model`` are first-use hints."""

    schema_version: int
    binding: str
    request_id: str
    revision: str
    cwd: str
    model: dict[str, Any] | None
    session_id: str | None
    created_at: int
    #: ``(st_dev, st_ino)`` captured before this empty record was published.
    #: Legacy records have no pin and therefore cannot prove a missing claim.
    receipt_store: tuple[int, int] | None = None

    @property
    def receipt_identity(self) -> tuple[int, int] | None:
        """Alias naming the pinned store identity at call sites."""

        return self.receipt_store

    def payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "binding": self.binding,
            "request_id": self.request_id,
            "revision": self.revision,
            "cwd": self.cwd,
            "model": self.model,
            "session_id": self.session_id,
            "created_at": self.created_at,
        }
        if self.receipt_store is not None:
            payload["receipt_store"] = {
                "dev": self.receipt_store[0],
                "ino": self.receipt_store[1],
            }
        return payload


def _current_uid() -> int | None:
    getuid = getattr(os, "getuid", None)
    if not callable(getuid):
        return None
    value: Any = getuid()
    return value if type(value) is int else None


def validate_binding(binding: str) -> str:
    if not isinstance(binding, str) or _BINDING_RE.fullmatch(binding) is None:
        raise SessionRegistryError("computer_session_invalid_binding", status=422)
    return binding


def _validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or _SESSION_ID_RE.fullmatch(session_id) is None:
        raise SessionRegistryError("computer_session_invalid_identity")
    return session_id


def _normalize_model(model: Any, *, code: str) -> dict[str, Any] | None:
    if model is None:
        return None
    if not isinstance(model, dict) or not {"provider", "model_id"} <= set(model):
        raise SessionRegistryError(code)
    if not set(model) <= _MODEL_FIELDS:
        raise SessionRegistryError(code)
    provider = model.get("provider")
    model_id = model.get("model_id")
    effort = model.get("reasoning_effort")
    fast_mode = model.get("fast_mode")
    if (
        not isinstance(provider, str)
        or not 1 <= len(provider) <= 64
        or not isinstance(model_id, str)
        or not 1 <= len(model_id) <= 256
        or (effort is not None and (not isinstance(effort, str) or len(effort) > 32))
        or (fast_mode is not None and type(fast_mode) is not bool)
    ):
        raise SessionRegistryError(code)
    return {
        "provider": provider,
        "model_id": model_id,
        "reasoning_effort": effort,
        "fast_mode": fast_mode,
    }


def _parse_record(payload: Any, binding: str) -> SessionRecord:
    code = "computer_session_registry_corrupt"
    if not isinstance(payload, dict) or set(payload) not in (
        _RECORD_FIELDS,
        _RECORD_FIELDS_WITH_RECEIPT,
    ):
        raise SessionRegistryError(code)
    version = payload.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise SessionRegistryError("computer_session_registry_schema")
    if payload.get("binding") != binding:
        raise SessionRegistryError("computer_session_owner_unknown")
    validate_binding(binding)

    request_id = payload.get("request_id")
    try:
        canonical_request_id = str(uuid.UUID(request_id))
    except (ValueError, TypeError, AttributeError):
        raise SessionRegistryError(code) from None
    if canonical_request_id != request_id:
        raise SessionRegistryError(code)
    revision = payload.get("revision")
    if not isinstance(revision, str) or _REVISION_RE.fullmatch(revision) is None:
        raise SessionRegistryError(code)

    cwd = payload.get("cwd")
    if not isinstance(cwd, str) or not 1 <= len(cwd) <= 4096 or "\0" in cwd:
        raise SessionRegistryError(code)
    raw_model = payload.get("model")
    model = _normalize_model(raw_model, code=code)
    if raw_model is not None and set(raw_model) != _MODEL_FIELDS:
        raise SessionRegistryError(code)
    session_id = payload.get("session_id")
    if session_id is not None:
        _validate_session_id(session_id)
    created_at = payload.get("created_at")
    if type(created_at) is not int or created_at <= 0:
        raise SessionRegistryError(code)
    receipt_store: tuple[int, int] | None = None
    if "receipt_store" in payload:
        raw_identity = payload["receipt_store"]
        if not isinstance(raw_identity, dict) or set(raw_identity) != {"dev", "ino"}:
            raise SessionRegistryError(code)
        dev, ino = raw_identity["dev"], raw_identity["ino"]
        if type(dev) is not int or dev < 0 or type(ino) is not int or ino <= 0:
            raise SessionRegistryError(code)
        receipt_store = (dev, ino)
    return SessionRecord(
        schema_version=SCHEMA_VERSION,
        binding=binding,
        request_id=canonical_request_id,
        revision=revision,
        cwd=cwd,
        model=model,
        session_id=session_id,
        created_at=created_at,
        receipt_store=receipt_store,
    )


def new_record(
    binding: str,
    cwd: str,
    model: dict[str, Any] | None,
    *,
    request_id: str | None = None,
    revision: str | None = None,
    session_id: str | None = None,
    created_at: int | None = None,
    receipt_store: tuple[int, int] | None = None,
) -> SessionRecord:
    """Generate a fresh request id/revision pair before any create attempt."""

    payload = {
        "schema_version": SCHEMA_VERSION,
        "binding": validate_binding(binding),
        "request_id": request_id if request_id is not None else str(uuid.uuid4()),
        "revision": revision if revision is not None else uuid.uuid4().hex,
        "cwd": cwd,
        "model": _normalize_model(model, code="computer_session_invalid_model"),
        "session_id": session_id,
        "created_at": (created_at if created_at is not None else time.time_ns() // 1_000_000),
    }
    if receipt_store is not None:
        if (
            not isinstance(receipt_store, tuple)
            or len(receipt_store) != 2
            or type(receipt_store[0]) is not int
            or receipt_store[0] < 0
            or type(receipt_store[1]) is not int
            or receipt_store[1] <= 0
        ):
            raise SessionRegistryError("computer_session_registry_corrupt")
        payload["receipt_store"] = {
            "dev": receipt_store[0],
            "ino": receipt_store[1],
        }
    return _parse_record(payload, binding)


def canonical_root(root: Path | str) -> Path:
    """Resolve a root or turn resolution failure into a typed refusal."""

    try:
        return Path(root).expanduser().resolve()
    except (OSError, RuntimeError):
        raise SessionRegistryError("computer_session_owner_unknown") from None


def root_key(root: Path | str) -> str:
    """Hash the canonical root for cache namespacing, never for authorization.

    Relay URLs and tokens deliberately play no part.  The digest is not a
    credential and must not be treated as one by the UI or any other caller.
    """

    canonical = canonical_root(root)
    return hashlib.sha256(os.fsencode(str(canonical))).hexdigest()


def registry_dir(root: Path | str) -> Path:
    return Path(root) / _REGISTRY_PARENT / _REGISTRY_DIRECTORY


def record_path(root: Path | str, binding: str) -> Path:
    return registry_dir(root) / f"{validate_binding(binding)}.json"


def lock_path(root: Path | str, binding: str) -> Path:
    return registry_dir(root) / f"ensure-{validate_binding(binding)}.lock"


def _owned(stat_result: os.stat_result, code: str) -> None:
    uid = _current_uid()
    if uid is not None and stat_result.st_uid != uid:
        raise SessionRegistryError("computer_session_owner_unknown")


def _lstat(path: Path, code: str, *, missing_ok: bool = False) -> os.stat_result | None:
    try:
        result = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return None
        raise SessionRegistryError(code) from None
    except OSError:
        raise SessionRegistryError(code) from None
    _owned(result, code)
    return result


def _directory(path: Path, code: str, *, missing_ok: bool = False) -> os.stat_result | None:
    result = _lstat(path, code, missing_ok=missing_ok)
    if result is None:
        return None
    if stat.S_ISLNK(result.st_mode) or not stat.S_ISDIR(result.st_mode):
        raise SessionRegistryError(code)
    return result


def _file(path: Path, code: str, *, missing_ok: bool = False) -> os.stat_result | None:
    result = _lstat(path, code, missing_ok=missing_ok)
    if result is None:
        return None
    if stat.S_ISLNK(result.st_mode) or not stat.S_ISREG(result.st_mode):
        raise SessionRegistryError(code)
    return result


def _reject_json_constant(_value: str) -> None:
    raise ValueError("non-finite JSON number")


def _read_json(path: Path, code: str) -> Any:
    """Read one regular file without following a final-component symlink."""

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        raise SessionRegistryError(code) from None
    try:
        held = os.fstat(fd)
        _owned(held, code)
        if not stat.S_ISREG(held.st_mode):
            raise SessionRegistryError(code)
        published = _lstat(path, code)
        assert published is not None
        if (held.st_dev, held.st_ino) != (published.st_dev, published.st_ino):
            raise SessionRegistryError(code)
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            return json.load(handle, parse_constant=_reject_json_constant)
    except SessionRegistryError:
        raise
    except (OSError, UnicodeError, ValueError):
        raise SessionRegistryError(code) from None
    finally:
        if fd >= 0:
            os.close(fd)


def read_record(root: Path | str, binding: str) -> SessionRecord | None:
    """Read a record without creating anything; all unknown state refuses."""

    validate_binding(binding)
    root_path = Path(root)
    code = "computer_session_registry_corrupt"
    parent = root_path / _REGISTRY_PARENT
    if _directory(parent, code, missing_ok=True) is None:
        return None
    if _directory(registry_dir(root_path), code, missing_ok=True) is None:
        return None
    path = record_path(root_path, binding)
    published = _file(path, code, missing_ok=True)
    if published is None:
        return None
    if stat.S_IMODE(published.st_mode) != 0o600:
        raise SessionRegistryError("computer_session_registry_permissions")
    return _parse_record(_read_json(path, code), binding)


def _ensure_directory(path: Path) -> None:
    code = "computer_session_registry_unavailable"
    existing = _directory(path, code, missing_ok=True)
    created = existing is None
    if created:
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
        except OSError:
            raise SessionRegistryError(code, status=503, retryable=True) from None
    published = _directory(path, code)
    assert published is not None
    if created:
        if hasattr(os, "fchmod"):
            flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
            fd = -1
            try:
                fd = os.open(path, flags)
                held = os.fstat(fd)
                _owned(held, code)
                if not stat.S_ISDIR(held.st_mode) or (held.st_dev, held.st_ino) != (
                    published.st_dev,
                    published.st_ino,
                ):
                    raise SessionRegistryError(code)
                os.fchmod(fd, 0o700)
            except SessionRegistryError:
                raise
            except OSError:
                raise SessionRegistryError(code, status=503, retryable=True) from None
            finally:
                if fd >= 0:
                    os.close(fd)
        published = _directory(path, code)
        assert published is not None
    if stat.S_IMODE(published.st_mode) != 0o700:
        raise SessionRegistryError("computer_session_registry_permissions")


def _ensure_registry_dir(root: Path | str) -> Path:
    root_path = Path(root)
    _directory(root_path, "computer_session_registry_unavailable")
    parent = root_path / _REGISTRY_PARENT
    _ensure_directory(parent)
    directory = registry_dir(root_path)
    _ensure_directory(directory)
    return directory


def write_record(
    root: Path | str,
    record: SessionRecord,
    *,
    replace: SessionRecord | None = None,
) -> None:
    """Publish one complete record; caller holds this binding's write lock.

    ``replace`` is the exact prior record when updating an existing identity.
    Comparing it prevents a caller from clobbering a record it did not read.
    """

    validate_binding(record.binding)
    record = _parse_record(record.payload(), record.binding)
    _ensure_registry_dir(root)
    current = read_record(root, record.binding)
    if replace is None:
        if current is not None:
            raise SessionRegistryError("computer_session_registry_conflict")
    elif current != replace:
        raise SessionRegistryError("computer_session_registry_conflict")

    path = record_path(root, record.binding)
    try:
        atomic_write_text(
            path,
            json.dumps(record.payload(), sort_keys=True, separators=(",", ":")),
            mode=0o600,
            fsync=True,
            hidden=True,
        )
    except OSError:
        raise SessionRegistryError(
            "computer_session_registry_unavailable",
            status=503,
            retryable=True,
        ) from None
    if read_record(root, record.binding) != record:
        raise SessionRegistryError("computer_session_registry_corrupt")


def clear_record(root: Path | str, expected: SessionRecord) -> None:
    """Remove only the caller's own still-empty record, never the lock/dir."""

    if expected.session_id is not None:
        raise SessionRegistryError("computer_session_registry_conflict")
    current = read_record(root, expected.binding)
    if current != expected:
        raise SessionRegistryError("computer_session_registry_conflict")
    path = record_path(root, expected.binding)
    _file(path, "computer_session_registry_corrupt")
    try:
        path.unlink()
    except OSError:
        raise SessionRegistryError("computer_session_registry_unavailable", status=503) from None
    if read_record(root, expected.binding) is not None:
        raise SessionRegistryError("computer_session_registry_corrupt")


def make_lock(root: Path | str, binding: str) -> WakeWriteLock:
    """Construct the shared per-binding lock after checking its path safety."""

    validate_binding(binding)
    directory = _ensure_registry_dir(root)
    path = lock_path(root, binding)
    published = _file(path, "computer_session_lock_unavailable", missing_ok=True)
    if published is not None and stat.S_IMODE(published.st_mode) != 0o600:
        raise SessionRegistryError("computer_session_lock_unavailable", status=503, retryable=True)
    return WakeWriteLock(
        directory,
        timeout_s=LOCK_WAIT_S,
        name=path.name,
        busy_sentence="computer_session_lock_busy",
    )


def assert_lock_held(lock: WakeWriteLock) -> None:
    """Prove the acquired fd and published lock path are the same safe file.

    ``WakeWriteLock`` intentionally owns platform locking and keeps its fd
    private.  This read-only fstat check is the narrow supplement its symlink
    following open needs; no locking or retry behavior is duplicated here.
    """

    code = "computer_session_lock_unavailable"
    path = Path(lock.path)
    _directory(path.parent, code)
    published = _file(path, code)
    assert published is not None
    fd = getattr(lock, "_fd", None)
    if not isinstance(fd, int):
        raise SessionRegistryError(code, status=503, retryable=True)
    try:
        held = os.fstat(fd)
    except OSError:
        raise SessionRegistryError(code, status=503, retryable=True) from None
    _owned(held, code)
    if (
        not stat.S_ISREG(held.st_mode)
        or (held.st_dev, held.st_ino) != (published.st_dev, published.st_ino)
        or stat.S_IMODE(held.st_mode) != 0o600
    ):
        raise SessionRegistryError(code, status=503, retryable=True)


def read_session_marker(root: Path | str, session_id: str) -> dict[str, Any] | None:
    """Strictly read one session marker; ``None`` only for proven deletion.

    The caller separately checks pool servability and any dedicated shape. An
    extant directory with a missing, corrupt, future or symlinked marker always
    refuses; it never becomes permission to repair or replace the conversation.
    """

    _validate_session_id(session_id)
    root_path = Path(root)
    code = "computer_session_marker_corrupt"
    _directory(root_path, code)
    sessions = root_path / "sessions"
    if _directory(sessions, code, missing_ok=True) is None:
        return None
    session_dir = sessions / session_id
    if _directory(session_dir, code, missing_ok=True) is None:
        return None
    marker = session_dir / "desktop.json"
    published = _file(marker, code, missing_ok=True)
    if published is None:
        raise SessionRegistryError(code)
    payload = _read_json(marker, code)
    if not isinstance(payload, dict) or type(payload.get("version")) is not int:
        raise SessionRegistryError(code)
    if payload["version"] != 1:
        raise SessionRegistryError("computer_session_marker_schema")
    cwd = payload.get("cwd")
    if not isinstance(cwd, str) or not cwd or "\0" in cwd:
        raise SessionRegistryError(code)
    if "model" in payload:
        if not isinstance(payload["model"], dict):
            raise SessionRegistryError(code)
        _normalize_model(payload["model"], code=code)
    return payload


def classify_session(
    root: Path | str,
    session_id: str,
    servable: Callable[[str], bool],
    *,
    expected_shape: str | None = None,
) -> Literal["valid", "deleted"]:
    """Return ``valid`` only for a strict marker the real pool can still serve.

    A missing session directory is definitive deletion.  An extant directory
    with a missing/corrupt/future/symlinked marker is not deletion and therefore
    can never authorize a replacement create. ``expected_shape`` is additive:
    existing callers retain the ordinary marker contract, while Computer's
    ensure route can fail closed on a missing or foreign dedicated shape.
    """

    payload = read_session_marker(root, session_id)
    if payload is None:
        return "deleted"
    if expected_shape is not None and payload.get("shape") != expected_shape:
        raise SessionRegistryError("computer_session_marker_shape")
    try:
        still_servable = servable(session_id)
    except Exception:
        raise SessionRegistryError("computer_session_owner_unknown") from None
    if not still_servable:
        raise SessionRegistryError("computer_session_owner_unknown")
    return "valid"


__all__ = [
    "BINDING_PATTERN",
    "LOCK_WAIT_S",
    "SCHEMA_VERSION",
    "SessionRecord",
    "SessionRegistryError",
    "assert_lock_held",
    "classify_session",
    "clear_record",
    "canonical_root",
    "lock_path",
    "make_lock",
    "new_record",
    "read_record",
    "read_session_marker",
    "record_path",
    "registry_dir",
    "root_key",
    "validate_binding",
    "write_record",
]
