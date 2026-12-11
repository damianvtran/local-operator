"""Native VPN provider adapters (AWS VPN Client 6.x and observe-only Tailscale).

SECURITY INVARIANTS:
- Every vendor command uses a fixed argv list (never ``shell=True``).
- ``AwsVpnClientAdapter.request_connect`` NEVER passes ``--auth-user-pass`` or
  credential flags for SAML profiles; authentication stays in the vendor client
  and the user's real browser/IdP session.
- Never automates IdP login forms, never clicks MFA prompts, never reads or
  caches browser cookies or SAML assertions.
- REDACTION BOUNDARY (B1): raw vendor stdout/stderr is NEVER propagated out of
  this module into ``breaker_reason``, ``ProbeReport.detail``, ``state.json``,
  CLI JSON output, or daemon logs. Only allowlisted AWS error codes and
  internal adapter error codes are mapped to static controlled messages.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Protocol

AWS_CLI_BIN = Path("/usr/local/bin/aws-vpn-client")

#: Allowlisted AWS VPN Client CLI error codes -> static controlled messages.
#: Raw stdout/stderr is scanned ONLY for exact token matches against this map
#: and then discarded immediately at the adapter boundary.
AWS_ERROR_MESSAGES: dict[str, str] = {
    "ProfileNotFound": "AWS VPN Client profile not found",
    "ProfileAlreadyConnected": "AWS VPN Client profile is already connected",
    "RouteConflict": "AWS VPN Client reported a route conflict",
    "AuthFailed": "AWS VPN Client authentication failed",
    "AuthTimeout": "AWS VPN Client authentication timed out",
    "SamlCallbackPortUnavailable": "AWS VPN Client SAML callback port is unavailable",
    "SamlAssertionTooLarge": "AWS VPN Client SAML assertion exceeded size limit",
    "SamlInvalidChallenge": "AWS VPN Client SAML challenge was rejected",
    "SamlInvalidUrl": "AWS VPN Client SAML URL was rejected",
    "MaxConnectionsReached": "AWS VPN Client maximum active connections reached",
    "ConnectionInProgress": "AWS VPN Client connection attempt already in progress",
    "ConnectRetryMaxExceeded": "AWS VPN Client exceeded maximum connect retries",
    "SessionTimeout": "AWS VPN Client session timed out",
    "ValidationError": "AWS VPN Client rejected request validation",
}

INTERNAL_ERROR_MESSAGES: dict[str, str] = {
    "cli_missing": "AWS VPN Client CLI is not installed",
    "cli_timeout": "AWS VPN Client CLI timed out",
    "invalid_json": "AWS VPN Client returned invalid JSON",
    "cli_failed": "AWS VPN Client CLI returned an error",
    "not_waiting_for_identity": "AWS VPN Client profile is not waiting for identity",
    "not_native_recovery": "AWS VPN Client profile is not in native recovery",
}

#: Verified AWS VPN Client 6.3.3 ``MSG_*`` error keys -> allowlisted codes.
_AWS_MSG_KEY_MAP: dict[str, str] = {
    "MSG_PROFILE_ALREADY_CONNECTED": "ProfileAlreadyConnected",
    "MSG_PROFILE_NOT_FOUND": "ProfileNotFound",
    "MSG_CONNECTION_IN_PROGRESS": "ConnectionInProgress",
    "MSG_SAML_CALLBACK_PORT_UNAVAILABLE": "SamlCallbackPortUnavailable",
    "MSG_ROUTE_CONFLICT": "RouteConflict",
    "MSG_MAX_CONNECTIONS_REACHED": "MaxConnectionsReached",
    "MSG_AUTH_FAILED": "AuthFailed",
    "MSG_AUTH_TIMEOUT": "AuthTimeout",
    "MSG_SAML_ASSERTION_TOO_LARGE": "SamlAssertionTooLarge",
    "MSG_CONNECT_RETRY_MAX_EXCEEDED": "ConnectRetryMaxExceeded",
    "MSG_SESSION_TIMEOUT": "SessionTimeout",
    "MSG_VALIDATION_ERROR": "ValidationError",
}

_AWS_ERROR_TOKEN_RE = re.compile(
    r"\b(" + "|".join(re.escape(code) for code in AWS_ERROR_MESSAGES) + r")\b"
)
_AWS_MSG_KEY_RE = re.compile(
    r"\b(" + "|".join(re.escape(key) for key in _AWS_MSG_KEY_MAP) + r")\b",
    re.IGNORECASE,
)

#: Verified AWS VPN Client 6.3.3 stderr JSON English messages -> allowlisted codes.
#: Patterns are anchored at the start of the candidate string/line so profile
#: names, URLs, or tokens interpolated later cannot hijack classification.
_AWS_ENGLISH_MESSAGE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^already connected to profile\b", re.IGNORECASE), "ProfileAlreadyConnected"),
    (re.compile(r"^profile not found\b", re.IGNORECASE), "ProfileNotFound"),
    (
        re.compile(
            r"^cannot connect while (?:[^\r\n]{0,200}\s)?connection is being established\b",
            re.IGNORECASE,
        ),
        "ConnectionInProgress",
    ),
    (
        re.compile(
            r"^the authentication flow could not be initiated\.\s*"
            r"a required network resource is unavailable\b",
            re.IGNORECASE,
        ),
        "SamlCallbackPortUnavailable",
    ),
    (
        re.compile(
            r"^cannot connect because network routes conflict with another profile\b",
            re.IGNORECASE,
        ),
        "RouteConflict",
    ),
    (
        re.compile(r"^the maximum number of connected profiles is\b", re.IGNORECASE),
        "MaxConnectionsReached",
    ),
    (re.compile(r"^the provided credentials are incorrect\b", re.IGNORECASE), "AuthFailed"),
    (re.compile(r"^the connection session has timed out\b", re.IGNORECASE), "AuthTimeout"),
    (
        re.compile(
            r"^the authentication credentials exceed the maximum supported size\b",
            re.IGNORECASE,
        ),
        "SamlAssertionTooLarge",
    ),
    (
        re.compile(
            r"^connection failed after reaching the maximum number of reconnection attempts\b",
            re.IGNORECASE,
        ),
        "ConnectRetryMaxExceeded",
    ),
    (
        re.compile(r"^the maximum connection duration has been reached\b", re.IGNORECASE),
        "SessionTimeout",
    ),
    (re.compile(r"^input validation failed\b", re.IGNORECASE), "ValidationError"),
)
_SAFE_STATUS_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")
_MAX_ISO_TIMESTAMP_LEN = 64


def _sanitize_status(value: Any, *, default: str = "Unknown") -> str:
    if isinstance(value, str):
        stripped = value.strip()
        if _SAFE_STATUS_RE.match(stripped):
            return stripped
    return default


def _normalize_iso_timestamp(value: Any) -> str | None:
    """Strictly parse and normalize a vendor ISO-8601 timestamp at the adapter boundary (B1).

    Rejects non-strings, oversized values (>64 chars), whitespace, URLs/query strings,
    or anything ``datetime.fromisoformat`` cannot parse. Returns canonical
    ``dt.isoformat()`` so raw vendor text can never leak into state or JSON output.
    """
    if not isinstance(value, str):
        return None
    if not value or len(value) > _MAX_ISO_TIMESTAMP_LEN:
        return None
    if any(ch.isspace() for ch in value) or "://" in value or "?" in value:
        return None
    normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        parsed = dt.datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return parsed.isoformat()


def _classify_aws_candidate(candidate: str) -> tuple[str, str] | None:
    """Match one vendor error string to ``(allowlisted_code, static_message)`` ONLY."""
    stripped = candidate.strip()
    if not stripped:
        return None
    if stripped in AWS_ERROR_MESSAGES:
        return stripped, AWS_ERROR_MESSAGES[stripped]
    mapped = _AWS_MSG_KEY_MAP.get(stripped.upper())
    if mapped is not None:
        return mapped, AWS_ERROR_MESSAGES[mapped]
    # Check anchored vendor English templates before substring token search so an
    # interpolated profile name cannot spoof another error code.
    for pattern, code in _AWS_ENGLISH_MESSAGE_PATTERNS:
        if pattern.match(stripped):
            return code, AWS_ERROR_MESSAGES[code]
    match = _AWS_ERROR_TOKEN_RE.search(stripped)
    if match:
        code = match.group(1)
        return code, AWS_ERROR_MESSAGES[code]
    msg_match = _AWS_MSG_KEY_RE.search(stripped)
    if msg_match:
        code = _AWS_MSG_KEY_MAP[msg_match.group(1).upper()]
        return code, AWS_ERROR_MESSAGES[code]
    return None


def _classify_aws_error(stdout: str, stderr: str) -> tuple[str, str]:
    """Map raw vendor stdout/stderr to ``(allowlisted_code, static_message)`` ONLY."""
    for text in (stderr, stdout):
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            for field in ("error-code", "errorCode", "code", "key", "error", "message"):
                candidate = parsed.get(field)
                if isinstance(candidate, str):
                    classified = _classify_aws_candidate(candidate)
                    if classified is not None:
                        return classified
        else:
            for line in text.splitlines():
                classified = _classify_aws_candidate(line)
                if classified is not None:
                    return classified
        match = _AWS_ERROR_TOKEN_RE.search(text)
        if match:
            code = match.group(1)
            return code, AWS_ERROR_MESSAGES[code]
        msg_match = _AWS_MSG_KEY_RE.search(text)
        if msg_match:
            code = _AWS_MSG_KEY_MAP[msg_match.group(1).upper()]
            return code, AWS_ERROR_MESSAGES[code]
    return "cli_failed", INTERNAL_ERROR_MESSAGES["cli_failed"]


class VpnProviderAdapter(Protocol):
    """Uniform read + connect contract for a local VPN provider."""

    provider_name: str

    def observe(self, profile_name: str) -> dict[str, Any]: ...
    def request_connect(self, profile_name: str) -> dict[str, Any]: ...
    def discover_profiles(self) -> list[dict[str, Any]]: ...


class AwsVpnClientAdapter:
    """Official AWS VPN Client 6.x CLI adapter (``/usr/local/bin/aws-vpn-client``)."""

    provider_name: str = "aws-vpn-client"

    def __init__(self, cli_bin: Path = AWS_CLI_BIN) -> None:
        self.cli_bin = Path(cli_bin)

    def is_installed(self) -> bool:
        return self.cli_bin.is_file() and os.access(self.cli_bin, os.X_OK)

    def _run_json(self, args: list[str], *, timeout_s: float = 15.0) -> dict[str, Any]:
        try:
            proc = subprocess.run(  # noqa: S603 — fixed binary + argv, no shell
                [str(self.cli_bin), *args],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except FileNotFoundError:
            return {
                "ok": False,
                "rc": -1,
                "unavailable": True,
                "error_code": "cli_missing",
                "error": INTERNAL_ERROR_MESSAGES["cli_missing"],
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "rc": -1,
                "error_code": "cli_timeout",
                "error": INTERNAL_ERROR_MESSAGES["cli_timeout"],
            }
        except OSError:
            return {
                "ok": False,
                "rc": -1,
                "error_code": "cli_failed",
                "error": INTERNAL_ERROR_MESSAGES["cli_failed"],
            }

        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0:
            code, message = _classify_aws_error(out, err)
            return {
                "ok": False,
                "rc": proc.returncode,
                "error_code": code,
                "error": message,
            }
        if not out:
            return {"ok": True, "rc": 0, "data": {}}
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError:
            return {
                "ok": False,
                "rc": 0,
                "error_code": "invalid_json",
                "error": INTERNAL_ERROR_MESSAGES["invalid_json"],
            }
        return {"ok": True, "rc": 0, "data": parsed}

    def list_connections(self) -> list[dict[str, Any]]:
        """Return currently active/known AWS VPN Client connections (sanitized at boundary)."""
        res = self._run_json(["list-connections"], timeout_s=10.0)
        if not res["ok"]:
            return []
        data = res.get("data")
        raw_entries: list[dict[str, Any]] = []
        if isinstance(data, list):
            raw_entries = [entry for entry in data if isinstance(entry, dict)]
        elif isinstance(data, dict):
            for key in ("connections", "active-connections", "items"):
                val = data.get(key)
                if isinstance(val, list):
                    raw_entries = [entry for entry in val if isinstance(entry, dict)]
                    break
        sanitized: list[dict[str, Any]] = []
        for entry in raw_entries:
            cname = entry.get("profile-name") or entry.get("profile_name") or entry.get("name")
            cstate = entry.get("connection-status") or entry.get("status") or entry.get("state")
            attempt = entry.get("latest-connection-attempt")
            attempt_dict = attempt if isinstance(attempt, dict) else {}
            raw_ts = (
                attempt_dict.get("updated-at")
                or entry.get("updated-at")
                or entry.get("last-updated-at")
            )
            cleaned: dict[str, Any] = {
                "connection-status": _sanitize_status(cstate),
                "updated-at": _normalize_iso_timestamp(raw_ts),
            }
            if isinstance(cname, str) and cname.strip():
                cleaned["profile-name"] = cname.strip()
            sanitized.append(cleaned)
        return sanitized

    def discover_profiles(self) -> list[dict[str, Any]]:
        """Discover installed AWS VPN Client profiles via ``list-profiles``.

        AWS VPN Client 6.3.3 ``list-profiles`` does not expose split-tunnel vs
        full-tunnel metadata; every profile therefore carries
        ``"tunnel_mode": "unknown"`` unless the vendor explicitly reports it.
        """
        res = self._run_json(["list-profiles"], timeout_s=10.0)
        if not res["ok"]:
            return []
        data = res.get("data")
        raw_items: list[Any] = []
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            for key in ("profiles", "connection-profiles", "items"):
                val = data.get(key)
                if isinstance(val, list):
                    raw_items = val
                    break

        conn_status: dict[str, str] = {}
        for conn in self.list_connections():
            cname = conn.get("profile-name") or conn.get("profile_name") or conn.get("name")
            cstate = conn.get("connection-status") or conn.get("status") or conn.get("state")
            if isinstance(cname, str) and cname.strip():
                conn_status[cname.strip()] = _sanitize_status(cstate)

        discovered: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in raw_items:
            if isinstance(item, str):
                pname = item.strip()
                if not pname or pname in seen:
                    continue
                seen.add(pname)
                discovered.append(
                    {
                        "name": pname,
                        "provider": self.provider_name,
                        "status": conn_status.get(pname, "Unknown"),
                        "tunnel_mode": "unknown",
                    }
                )
            elif isinstance(item, dict):
                pname = (
                    item.get("profile-name")
                    or item.get("profile_name")
                    or item.get("name")
                    or item.get("ProfileName")
                )
                if not isinstance(pname, str) or not pname.strip():
                    continue
                pname = pname.strip()
                if pname in seen:
                    continue
                seen.add(pname)
                status = conn_status.get(pname) or _sanitize_status(
                    item.get("connection-status") or item.get("status"),
                    default="NotConnected",
                )
                tunnel_mode = "unknown"
                if isinstance(item.get("split-tunnel"), bool):
                    tunnel_mode = "split" if item["split-tunnel"] else "full"
                entry: dict[str, Any] = {
                    "name": pname,
                    "provider": self.provider_name,
                    "status": status,
                    "tunnel_mode": tunnel_mode,
                }
                if isinstance(item.get("auth-type"), str) and _SAFE_STATUS_RE.match(
                    item["auth-type"].strip()
                ):
                    entry["auth_type"] = item["auth-type"].strip()
                discovered.append(entry)
        return discovered

    def observe(self, profile_name: str) -> dict[str, Any]:
        """Observe one profile via ``get-connection-status --profile-name <p> --show-details``."""
        res = self._run_json(
            ["get-connection-status", "--profile-name", profile_name, "--show-details"],
            timeout_s=10.0,
        )
        if not res["ok"]:
            status = "Unavailable" if res.get("unavailable") else "Error"
            return {
                "status": status,
                "error_code": res.get("error_code", "cli_failed"),
                "error": res.get("error", INTERNAL_ERROR_MESSAGES["cli_failed"]),
            }
        data = res.get("data")
        if not isinstance(data, dict):
            return {
                "status": "Error",
                "error_code": "invalid_json",
                "error": INTERNAL_ERROR_MESSAGES["invalid_json"],
            }
        attempt = data.get("latest-connection-attempt")
        attempt_dict = attempt if isinstance(attempt, dict) else {}
        raw_updated_at = attempt_dict.get("updated-at") or data.get("last-updated-at")
        initiated_by = attempt_dict.get("initiated-by")
        return {
            "status": _sanitize_status(data.get("connection-status")),
            "updated_at": _normalize_iso_timestamp(raw_updated_at),
            "initiated_by": _sanitize_status(initiated_by, default="") or None,
        }

    def request_connect(self, profile_name: str) -> dict[str, Any]:
        """Initiate a native reconnect via ``connect --profile-name <p>``.

        Strictly fixed argv: NEVER passes ``--auth-user-pass`` or credentials.
        """
        res = self._run_json(
            ["connect", "--profile-name", profile_name],
            timeout_s=20.0,
        )
        if not res["ok"]:
            return {
                "ok": False,
                "error_code": res.get("error_code", "cli_failed"),
                "error": res.get("error", INTERNAL_ERROR_MESSAGES["cli_failed"]),
            }
        data = res.get("data")
        status = _sanitize_status(data.get("status")) if isinstance(data, dict) else "Unknown"
        return {"ok": True, "status": status}

    def cancel_waiting_for_identity(self, profile_name: str) -> dict[str, Any]:
        """Cancel a stranded ``WaitingForIdentity`` attempt after re-checking live state.

        SAFETY INVARIANT: Re-observes the profile first and refuses to invoke
        ``disconnect`` unless the fresh vendor status is strictly
        ``WaitingForIdentity``. Never disconnects ``Connected``, ``Connecting``,
        ``Reconnecting``, or unknown/errored tunnels.
        """
        obs = self.observe(profile_name)
        live_status = str(obs.get("status", "Unknown"))
        if live_status != "WaitingForIdentity":
            return {
                "ok": False,
                "error_code": "not_waiting_for_identity",
                "error": INTERNAL_ERROR_MESSAGES["not_waiting_for_identity"],
                "status": live_status,
            }
        res = self._run_json(
            ["disconnect", "--profile-name", profile_name],
            timeout_s=15.0,
        )
        if not res["ok"]:
            return {
                "ok": False,
                "error_code": res.get("error_code", "cli_failed"),
                "error": res.get("error", INTERNAL_ERROR_MESSAGES["cli_failed"]),
            }
        return {"ok": True}

    def disconnect_stalled_native_recovery(self, profile_name: str) -> dict[str, Any]:
        """Disconnect a stalled native reconnect after re-checking live state.

        AWS VPN Client's own ``Connecting``/``Reconnecting`` loop can wedge for
        hours; one ``disconnect`` returns it to ``NotConnected``, from which the
        coordinator's normal focus-guarded connect path takes over.

        SAFETY INVARIANT: Re-observes the profile first and refuses to invoke
        ``disconnect`` unless the fresh vendor status is strictly ``Connecting``
        or ``Reconnecting``. Never disconnects ``Connected``,
        ``WaitingForIdentity`` (``cancel_waiting_for_identity`` owns that),
        ``NotConnected``/``Disconnected``, or unknown/errored tunnels. The
        coordinator calls it at most once per stalled-recovery incident, only
        after its grace window, never for a paused or observe-only profile.
        """
        obs = self.observe(profile_name)
        live_status = str(obs.get("status", "Unknown"))
        if live_status not in ("Connecting", "Reconnecting"):
            return {
                "ok": False,
                "error_code": "not_native_recovery",
                "error": INTERNAL_ERROR_MESSAGES["not_native_recovery"],
                "status": live_status,
            }
        res = self._run_json(
            ["disconnect", "--profile-name", profile_name],
            timeout_s=15.0,
        )
        if not res["ok"]:
            return {
                "ok": False,
                "error_code": res.get("error_code", "cli_failed"),
                "error": res.get("error", INTERNAL_ERROR_MESSAGES["cli_failed"]),
            }
        return {"ok": True}


class TailscaleAdapter:
    """Observe-only Tailscale adapter (``tailscale status --json``)."""

    provider_name: str = "tailscale"

    def observe(self, profile_name: str) -> dict[str, Any]:
        del profile_name
        try:
            proc = subprocess.run(  # noqa: S603 — fixed argv, no shell
                ["tailscale", "status", "--json"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode != 0:
                return {
                    "status": "NotConnected",
                    "error_code": "cli_failed",
                    "error": "Tailscale is not connected",
                }
            data = json.loads(proc.stdout or "{}")
            backend = (
                _sanitize_status(data.get("BackendState")) if isinstance(data, dict) else "Unknown"
            )
            mapped = "Connected" if backend == "Running" else backend
            return {"status": mapped, "backend_state": backend}
        except FileNotFoundError:
            return {
                "status": "Unavailable",
                "error_code": "cli_missing",
                "error": "tailscale CLI not installed",
            }
        except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
            return {
                "status": "Error",
                "error_code": "cli_failed",
                "error": "Tailscale status unavailable",
            }

    def request_connect(self, profile_name: str) -> dict[str, Any]:
        del profile_name
        return {
            "ok": False,
            "error_code": "observe_only",
            "error": "tailscale adapter is observe-only; enrollment/login is admin-managed",
        }

    def discover_profiles(self) -> list[dict[str, Any]]:
        obs = self.observe("tailscale")
        if obs.get("status") == "Unavailable":
            return []
        return [
            {
                "name": "tailscale",
                "provider": self.provider_name,
                "status": str(obs.get("status", "Unknown")),
                "observe_only": True,
            }
        ]
