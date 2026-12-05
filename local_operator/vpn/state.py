"""Durable VPN coordinator state, serialized state mutations, and host-wide transaction lock.

TWO SEPARATE LOCKS BY DESIGN (B2):
1. **Per-user host-wide vendor transaction lock** (``default_transaction_lock_path()``:
   ``/tmp/local-operator-vpn-<uid>.lock`` on POSIX or
   ``%LOCALAPPDATA%/local-operator/vpn-tx.lock`` on Windows, overridable for tests):
   AWS VPN Client is a single per-user OS daemon, so two config roots on the
   same host MUST contend on one shared transaction lock before triggering
   ``connect`` or waiting on SAML.
2. **Per-store state mutation lock** (``<config_dir>/vpn/state.lock`` plus an
   in-process mutex): serializes load -> mutate -> atomic-save in
   :meth:`StateStore.update` so concurrent ``set_paused`` / ``reset_breaker``
   calls and an in-flight ``ensure()`` can NEVER clobber each other's updates.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import re
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any, TypeVar

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from local_operator.vpn.settings import vpn_dir

MAX_EVENTS = 100
MAX_DETAIL_CHARS = 300

_T = TypeVar("_T")

# In-process mutexes keyed by resolved state.lock path so concurrent threads in
# the same process serialize cleanly alongside POSIX flock (which is per-OFD).
_STATE_THREAD_LOCKS: dict[str, threading.Lock] = {}
_STATE_THREAD_LOCKS_GUARD = threading.Lock()

# Defense-in-depth redaction patterns ensuring state.json NEVER records URLs
# with query strings, SAML assertions, cookies, bearer tokens, or credentials.
_URL_QUERY_RE = re.compile(r"https?://[^\s\"'<>]+\?[^\s\"'<>]+", re.IGNORECASE)
_SAML_RE = re.compile(
    r"(?:SAMLResponse|SAMLRequest|RelayState|Cookie|Set-Cookie|Authorization)\s*[=:]\s*\S+",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_SECRET_KV_RE = re.compile(
    r"\b(?:password|passwd|secret|token|apikey|api_key)\s*[=:]\s*\S+",
    re.IGNORECASE,
)


def default_transaction_lock_path() -> Path:
    """Per-user host-wide lock serializing AWS VPN Client transactions across config roots.

    On POSIX, uses ``/tmp`` directly (independent of ``TMPDIR`` and ``HOME``) so two
    processes with different temp or config directories still contend on the same
    per-user vendor transaction lock.
    """
    if hasattr(os, "getuid"):
        return Path("/tmp") / f"local-operator-vpn-{os.getuid()}.lock"
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(base) / "local-operator" / "vpn-tx.lock"


def _thread_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _STATE_THREAD_LOCKS_GUARD:
        lock = _STATE_THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _STATE_THREAD_LOCKS[key] = lock
        return lock


def sanitize_detail(detail: str) -> str:
    """Strip URLs with query parameters, SAML blobs, cookies, and tokens."""
    cleaned = " ".join(str(detail or "").split())
    cleaned = _URL_QUERY_RE.sub("<redacted-url>", cleaned)
    cleaned = _SAML_RE.sub("<redacted-auth>", cleaned)
    cleaned = _BEARER_RE.sub("Bearer <redacted>", cleaned)
    cleaned = _SECRET_KV_RE.sub("<redacted-secret>", cleaned)
    if len(cleaned) > MAX_DETAIL_CHARS:
        cleaned = cleaned[: MAX_DETAIL_CHARS - 1].rstrip() + "…"
    return cleaned


def _open_lock_file(path: Path) -> IO[str]:
    """Open a lock file safely with 0600 mode and ``O_NOFOLLOW`` when supported."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            pass
        return os.fdopen(fd, "a+", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


class StateStore:
    """Atomic JSON store, serialized ``state.lock`` mutations, and host transaction lock."""

    def __init__(
        self,
        config_dir: Path | str,
        *,
        transaction_lock_path: Path | str | None = None,
    ) -> None:
        self.config_dir = Path(config_dir)
        self.state_dir = vpn_dir(self.config_dir)
        self.state_file = self.state_dir / "state.json"
        self.state_lock_file = self.state_dir / "state.lock"
        self.lock_file = (
            Path(transaction_lock_path)
            if transaction_lock_path is not None
            else default_transaction_lock_path()
        )

    def load(self) -> dict[str, Any]:
        """Read ``state.json`` without mutating disk when absent or unreadable."""
        if not self.state_file.is_file():
            return {"profiles": {}, "events": []}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                profiles = data.get("profiles")
                events = data.get("events")
                return {
                    "profiles": dict(profiles) if isinstance(profiles, dict) else {},
                    "events": list(events) if isinstance(events, list) else [],
                }
        except Exception:  # noqa: BLE001 — corrupt state resets cleanly
            pass
        return {"profiles": {}, "events": []}

    def save(self, data: dict[str, Any]) -> None:
        """Atomically persist ``state.json`` with 0600 permissions and bounded events."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "profiles": (
                data.get("profiles", {}) if isinstance(data.get("profiles"), dict) else {}
            ),
            "events": list(data.get("events", []))[-MAX_EVENTS:],
        }
        encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".state.", suffix=".tmp", dir=str(self.state_dir))
        tmp_path = Path(tmp_name)
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
            os.replace(tmp_path, self.state_file)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    @contextlib.contextmanager
    def state_lock(self) -> Iterator[None]:
        """Serialize access to ``state.json`` across threads and processes via ``state.lock``."""
        thread_lock = _thread_lock_for(self.state_lock_file)
        with thread_lock:
            fh = _open_lock_file(self.state_lock_file)
            try:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                self.release_lock(fh)

    def update(self, mutator: Callable[[dict[str, Any]], _T]) -> _T:
        """Atomically load -> mutate -> save ``state.json`` under ``state.lock``.

        Prevents lost updates when ``lop vpn pause`` / ``reset-breaker`` races
        with a running ``ensure()`` or supervisor cycle.
        """
        with self.state_lock():
            data = self.load()
            result = mutator(data)
            self.save(data)
            return result

    def record_event(self, data: dict[str, Any], kind: str, profile: str, detail: str) -> None:
        """Append a sanitized audit event to ``data['events']``."""
        events = data.setdefault("events", [])
        if not isinstance(events, list):
            events = []
            data["events"] = events
        events.append(
            {
                "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                "kind": str(kind),
                "profile": str(profile),
                "detail": sanitize_detail(detail),
            }
        )

    def acquire_lock(self, *, non_blocking: bool = True) -> IO[str] | None:
        """Acquire the per-user host-wide vendor transaction lock.

        Returns an open file handle to pass to :meth:`release_lock`, or ``None``
        when another reconnect (even from another config root) is in flight and
        ``non_blocking=True``.
        """
        try:
            fh = _open_lock_file(self.lock_file)
        except OSError:
            return None
        if fcntl is None:  # pragma: no cover - non-POSIX fallback
            return fh
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0)
        try:
            fcntl.flock(fh.fileno(), flags)
            return fh
        except (BlockingIOError, OSError):
            fh.close()
            return None

    def release_lock(self, fh: IO[str] | None) -> None:
        """Release and close a handle returned by :meth:`acquire_lock`."""
        if fh is None:
            return
        try:
            if fcntl is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            try:
                fh.close()
            except OSError:
                pass
