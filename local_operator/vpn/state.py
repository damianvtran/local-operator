"""Durable VPN coordinator state and single-flight host lock.

Persists per-profile circuit breakers (``breaker_open``, ``breaker_reason``,
``notified_incident``), kill-switch pause state (``paused``), pre-expiry
warning watermarks, and a bounded, secret-free audit event ring under
``<config_dir>/vpn/state.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import tempfile
from pathlib import Path
from typing import IO, Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from local_operator.vpn.settings import vpn_dir

MAX_EVENTS = 100
MAX_DETAIL_CHARS = 300

# Redaction patterns ensuring state.json NEVER records URLs with query strings,
# SAML assertions, cookies, bearer tokens, or credentials.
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


class StateStore:
    """Atomic JSON store and single-flight coordinator lock under ``<config_dir>/vpn``."""

    def __init__(self, config_dir: Path | str) -> None:
        self.config_dir = Path(config_dir)
        self.state_dir = vpn_dir(self.config_dir)
        self.state_file = self.state_dir / "state.json"
        self.lock_file = self.state_dir / "coordinator.lock"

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
            "profiles": data.get("profiles", {}) if isinstance(data.get("profiles"), dict) else {},
            "events": list(data.get("events", []))[-MAX_EVENTS:],
        }
        encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".state.", suffix=".tmp", dir=str(self.state_dir)
        )
        tmp_path = Path(tmp_name)
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
            os.replace(tmp_path, self.state_file)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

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
        """Acquire the host-wide single-flight coordinator lock.

        Returns an open file handle to pass to :meth:`release_lock`, or ``None``
        when another reconnect is already in flight and ``non_blocking=True``.
        Uses ``fcntl.flock`` on POSIX and degrades gracefully on non-POSIX hosts.
        """
        self.state_dir.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_file, "a+", encoding="utf-8")
        try:
            os.chmod(self.lock_file, 0o600)
        except OSError:
            pass
        if fcntl is None:  # pragma: no cover - non-POSIX fallback
            return fh
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if non_blocking else 0)
        try:
            fcntl.flock(fh.fileno(), flags)
            return fh
        except BlockingIOError:
            fh.close()
            return None
        except OSError:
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
