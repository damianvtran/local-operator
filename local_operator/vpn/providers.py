"""Native VPN provider adapters (AWS VPN Client 6.x and observe-only Tailscale).

SECURITY INVARIANTS:
- Every vendor command uses a fixed argv list (never ``shell=True``).
- ``AwsVpnClientAdapter.request_connect`` NEVER passes ``--auth-user-pass`` or
  credential flags for SAML profiles; authentication stays in the vendor client
  and the user's real browser/IdP session.
- Never automates IdP login forms, never clicks MFA prompts, never reads or
  caches browser cookies or SAML assertions.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Protocol

AWS_CLI_BIN = Path("/usr/local/bin/aws-vpn-client")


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
                "error": f"AWS VPN Client CLI not found at {self.cli_bin}",
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "rc": -1,
                "error": f"aws-vpn-client {' '.join(args[:1])} timed out after {timeout_s:.0f}s",
            }
        except OSError as exc:
            return {"ok": False, "rc": -1, "error": str(exc)}

        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0:
            return {
                "ok": False,
                "rc": proc.returncode,
                "error": err or out or f"exit {proc.returncode}",
            }
        try:
            parsed = json.loads(out) if out else {}
        except json.JSONDecodeError:
            parsed = {"raw": out}
        return {"ok": True, "rc": 0, "data": parsed}

    def list_connections(self) -> list[dict[str, Any]]:
        """Return currently active/known AWS VPN Client connections."""
        res = self._run_json(["list-connections"], timeout_s=10.0)
        if not res["ok"]:
            return []
        data = res.get("data")
        if isinstance(data, list):
            return [entry for entry in data if isinstance(entry, dict)]
        if isinstance(data, dict):
            for key in ("connections", "active-connections", "items"):
                val = data.get(key)
                if isinstance(val, list):
                    return [entry for entry in val if isinstance(entry, dict)]
        return []

    def discover_profiles(self) -> list[dict[str, Any]]:
        """Discover installed AWS VPN Client profiles via ``list-profiles``."""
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
            else:
                if "raw" in data and isinstance(data["raw"], str):
                    raw_items = [line.strip() for line in data["raw"].splitlines() if line.strip()]

        # Index live connection status from list-connections when available so
        # discovery surfaces which profiles are already connected without extra calls.
        conn_status: dict[str, str] = {}
        for conn in self.list_connections():
            cname = (
                conn.get("profile-name")
                or conn.get("profile_name")
                or conn.get("name")
            )
            cstate = (
                conn.get("connection-status")
                or conn.get("status")
                or conn.get("state")
            )
            if isinstance(cname, str) and cname.strip() and isinstance(cstate, str):
                conn_status[cname.strip()] = cstate.strip()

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
                status = (
                    conn_status.get(pname)
                    or item.get("connection-status")
                    or item.get("status")
                    or "NotConnected"
                )
                entry: dict[str, Any] = {
                    "name": pname,
                    "provider": self.provider_name,
                    "status": str(status),
                }
                if "split-tunnel" in item:
                    entry["split_tunnel"] = bool(item["split-tunnel"])
                if "auth-type" in item:
                    entry["auth_type"] = str(item["auth-type"])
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
            return {"status": status, "error": res.get("error", "cli error")}
        data = res.get("data")
        if not isinstance(data, dict):
            return {"status": "Unknown", "details": {}}
        attempt = data.get("latest-connection-attempt")
        attempt_dict = attempt if isinstance(attempt, dict) else {}
        details = attempt_dict.get("details")
        return {
            "status": str(data.get("connection-status", "Unknown")),
            "updated_at": attempt_dict.get("updated-at"),
            "initiated_by": attempt_dict.get("initiated-by"),
            "details": details if isinstance(details, dict) else {},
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
            return {"ok": False, "error": res.get("error", "connect failed")}
        data = res.get("data")
        status = data.get("status", "Unknown") if isinstance(data, dict) else "Unknown"
        return {"ok": True, "status": str(status)}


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
                return {"status": "NotConnected", "error": (proc.stderr or "").strip()}
            data = json.loads(proc.stdout or "{}")
            backend = str(data.get("BackendState", "Unknown"))
            mapped = "Connected" if backend == "Running" else backend
            return {"status": mapped, "backend_state": backend}
        except FileNotFoundError:
            return {"status": "Unavailable", "error": "tailscale CLI not installed"}
        except Exception as exc:  # noqa: BLE001 — observation never raises
            return {"status": "Error", "error": str(exc)}

    def request_connect(self, profile_name: str) -> dict[str, Any]:
        del profile_name
        return {
            "ok": False,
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
            }
        ]
