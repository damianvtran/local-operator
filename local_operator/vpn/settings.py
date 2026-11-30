"""The ``vpn.*`` configuration keys and per-profile metadata overrides.

WHY THIS MODULE STAYS STDLIB-ONLY. ``settings_io`` keeps this package off its
import path (the settings registry is loaded on every CLI start), so the
registry carries LITERAL defaults and ``tests/unit/test_settings_io.py``
imports THESE constants to pin that the two cannot drift.

FAIL-CLOSED RULE. VPN keep-alive is strictly opt-in. An absent or unreadable
``vpn.enabled`` key MUST always read ``False`` — never coerced to ``True`` by
Python's ``bool("false")`` or a corrupt hand-edit.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

#: ``vpn.enabled`` — OFF by default; opt-in only.
DEFAULT_VPN_ENABLED: bool = False

#: ``vpn.profiles`` — comma-separated VPN profile names (e.g. ``"Corp Prod, Eng Staging"``).
DEFAULT_VPN_PROFILES: str = ""

#: ``vpn.defer_while_active_s`` — wait until keyboard/mouse have been idle this many seconds
#: before triggering a browser SSO reconnect so we do not steal focus while the user types.
DEFAULT_VPN_DEFER_WHILE_ACTIVE_S: int = 20
MIN_VPN_DEFER_WHILE_ACTIVE_S: int = 0
MAX_VPN_DEFER_WHILE_ACTIVE_S: int = 600

#: ``vpn.prevent_idle_sleep`` — optional process-scoped macOS ``caffeinate -i -w <pid>``
#: while the supervisor runs. OFF by default.
DEFAULT_VPN_PREVENT_IDLE_SLEEP: bool = False

DEFAULT_PROVIDER: str = "aws-vpn-client"
DEFAULT_DNS_PROBE_HOST: str = "amazonaws.com"
DEFAULT_SESSION_TIMEOUT_HOURS: float = 24.0
DEFAULT_WARN_BEFORE_EXPIRY_MINUTES: float = 60.0

VPN_ENABLED_PATH: tuple[str, ...] = ("vpn", "enabled")
VPN_PROFILES_PATH: tuple[str, ...] = ("vpn", "profiles")
VPN_DEFER_WHILE_ACTIVE_PATH: tuple[str, ...] = ("vpn", "defer_while_active_s")
VPN_PREVENT_IDLE_SLEEP_PATH: tuple[str, ...] = ("vpn", "prevent_idle_sleep")

_MISSING = object()
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify_profile(name: str) -> str:
    """Stable slug for forgiving CLI matching and notification dedup keys."""
    return _SLUG_RE.sub("-", name.strip().lower()).strip("-")


def vpn_dir(config_dir: Path | str) -> Path:
    """``<config_dir>/vpn`` — per-store runtime directory for VPN state & metadata."""
    return Path(config_dir) / "vpn"


def profiles_metadata_path(config_dir: Path | str) -> Path:
    """``<config_dir>/vpn/profiles.json`` — optional per-profile health-check overrides."""
    return vpn_dir(config_dir) / "profiles.json"


def _walk_subtree(values: Any, path: tuple[str, ...]) -> Any:
    node = values
    for step in path:
        if not isinstance(node, Mapping) or step not in node:
            return _MISSING
        node = node[step]
    return node


def _parse_bool_fail_closed(value: Any, *, default: bool = False) -> bool:
    """Parse a boolean strictly, failing closed to ``False`` on corrupt input.

    Matches ``settings_io.strict_bool(value, False)`` for valid YAML 1.1
    boolean spellings so the ``/settings`` page and the supervisor always agree
    on hand-edited config files, while an absent key reads ``default`` and any
    present-but-unparseable value (``null``, garbage text, list, dict) fails
    closed to ``False``.
    """
    if value is _MISSING:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "on", "1"):
            return True
        if lowered in ("false", "no", "off", "0"):
            return False
    return False


def _parse_profiles(value: Any) -> str:
    if value is _MISSING or value is None:
        return DEFAULT_VPN_PROFILES
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        return ", ".join(parts)
    return DEFAULT_VPN_PROFILES


def _parse_defer_seconds(value: Any) -> int:
    if value is _MISSING or isinstance(value, bool) or not isinstance(value, int):
        return DEFAULT_VPN_DEFER_WHILE_ACTIVE_S
    if MIN_VPN_DEFER_WHILE_ACTIVE_S <= value <= MAX_VPN_DEFER_WHILE_ACTIVE_S:
        return value
    return DEFAULT_VPN_DEFER_WHILE_ACTIVE_S


@dataclasses.dataclass(frozen=True)
class VpnSettings:
    """Machine-local ``vpn.*`` configuration snapshot."""

    enabled: bool = DEFAULT_VPN_ENABLED
    profiles: str = DEFAULT_VPN_PROFILES
    defer_while_active_s: int = DEFAULT_VPN_DEFER_WHILE_ACTIVE_S
    prevent_idle_sleep: bool = DEFAULT_VPN_PREVENT_IDLE_SLEEP

    @classmethod
    def from_values(cls, values: Mapping[str, Any] | None) -> "VpnSettings":
        """Build settings from a parsed ``config.yml`` ``values`` mapping (fail-closed)."""
        if not isinstance(values, Mapping):
            return cls()
        return cls(
            enabled=_parse_bool_fail_closed(
                _walk_subtree(values, VPN_ENABLED_PATH),
                default=DEFAULT_VPN_ENABLED,
            ),
            profiles=_parse_profiles(_walk_subtree(values, VPN_PROFILES_PATH)),
            defer_while_active_s=_parse_defer_seconds(
                _walk_subtree(values, VPN_DEFER_WHILE_ACTIVE_PATH)
            ),
            prevent_idle_sleep=_parse_bool_fail_closed(
                _walk_subtree(values, VPN_PREVENT_IDLE_SLEEP_PATH),
                default=DEFAULT_VPN_PREVENT_IDLE_SLEEP,
            ),
        )

    @classmethod
    def from_config_dir(cls, config_dir: Path | str) -> "VpnSettings":
        """Read ``vpn.*`` from ``<config_dir>/config.yml`` read-only; fail-closed on errors.

        Uses ``config.read_config_values`` so a torn or absent config file is
        never moved aside or written by the background supervisor.
        """
        from local_operator.config import read_config_values

        try:
            values = read_config_values(Path(config_dir))
        except Exception:  # noqa: BLE001 — fail-closed, never raises
            return cls()
        if values is None:
            return cls()
        return cls.from_values(values)

    def profile_list(self) -> tuple[str, ...]:
        """Ordered, deduplicated profile names parsed from ``self.profiles``."""
        seen: set[str] = set()
        out: list[str] = []
        for raw in self.profiles.split(","):
            name = raw.strip()
            if name and name not in seen:
                seen.add(name)
                out.append(name)
        return tuple(out)

    def is_active(self) -> bool:
        """True iff supervision is explicitly enabled AND at least one profile is listed."""
        return self.enabled and bool(self.profile_list())


@dataclasses.dataclass(frozen=True)
class ProfileMetadata:
    """Optional per-profile readiness probes and overrides stored in ``profiles.json``."""

    provider: str = DEFAULT_PROVIDER
    expected_cidrs: tuple[str, ...] = ()
    expected_dns_server: str | None = None
    dns_probe_host: str = DEFAULT_DNS_PROBE_HOST
    tcp_canary: tuple[str, int] | None = None
    tls_canary_sni: str | None = None
    session_timeout_hours: float = DEFAULT_SESSION_TIMEOUT_HOURS
    warn_before_expiry_minutes: float = DEFAULT_WARN_BEFORE_EXPIRY_MINUTES
    allow_auto_reconnect: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "expected_cidrs": list(self.expected_cidrs),
            "expected_dns_server": self.expected_dns_server,
            "dns_probe_host": self.dns_probe_host,
            "tcp_canary": list(self.tcp_canary) if self.tcp_canary is not None else None,
            "tls_canary_sni": self.tls_canary_sni,
            "session_timeout_hours": self.session_timeout_hours,
            "warn_before_expiry_minutes": self.warn_before_expiry_minutes,
            "allow_auto_reconnect": self.allow_auto_reconnect,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ProfileMetadata":
        provider = raw.get("provider")
        provider_str = (
            provider.strip()
            if isinstance(provider, str) and provider.strip()
            else DEFAULT_PROVIDER
        )

        raw_cidrs = raw.get("expected_cidrs")
        cidrs: list[str] = []
        if isinstance(raw_cidrs, (list, tuple)):
            for item in raw_cidrs:
                if isinstance(item, str) and item.strip():
                    cidrs.append(item.strip())

        raw_dns = raw.get("expected_dns_server")
        dns_server = raw_dns.strip() if isinstance(raw_dns, str) and raw_dns.strip() else None

        raw_probe_host = raw.get("dns_probe_host")
        dns_probe_host = (
            raw_probe_host.strip()
            if isinstance(raw_probe_host, str) and raw_probe_host.strip()
            else DEFAULT_DNS_PROBE_HOST
        )

        tcp_canary: tuple[str, int] | None = None
        raw_canary = raw.get("tcp_canary")
        if (
            isinstance(raw_canary, (list, tuple))
            and len(raw_canary) == 2
            and isinstance(raw_canary[0], str)
            and raw_canary[0].strip()
            and isinstance(raw_canary[1], int)
            and not isinstance(raw_canary[1], bool)
            and 1 <= raw_canary[1] <= 65535
        ):
            tcp_canary = (raw_canary[0].strip(), raw_canary[1])

        raw_sni = raw.get("tls_canary_sni")
        tls_sni = raw_sni.strip() if isinstance(raw_sni, str) and raw_sni.strip() else None

        raw_timeout = raw.get("session_timeout_hours", DEFAULT_SESSION_TIMEOUT_HOURS)
        if (
            isinstance(raw_timeout, (int, float))
            and not isinstance(raw_timeout, bool)
            and raw_timeout > 0
        ):
            session_timeout_hours = float(raw_timeout)
        else:
            session_timeout_hours = DEFAULT_SESSION_TIMEOUT_HOURS

        raw_warn = raw.get("warn_before_expiry_minutes", DEFAULT_WARN_BEFORE_EXPIRY_MINUTES)
        if (
            isinstance(raw_warn, (int, float))
            and not isinstance(raw_warn, bool)
            and raw_warn >= 0
        ):
            warn_before_expiry_minutes = float(raw_warn)
        else:
            warn_before_expiry_minutes = DEFAULT_WARN_BEFORE_EXPIRY_MINUTES

        raw_auto = raw.get("allow_auto_reconnect", True)
        allow_auto_reconnect = (
            raw_auto if isinstance(raw_auto, bool) else _parse_bool_fail_closed(raw_auto)
        )

        return cls(
            provider=provider_str,
            expected_cidrs=tuple(cidrs),
            expected_dns_server=dns_server,
            dns_probe_host=dns_probe_host,
            tcp_canary=tcp_canary,
            tls_canary_sni=tls_sni,
            session_timeout_hours=session_timeout_hours,
            warn_before_expiry_minutes=warn_before_expiry_minutes,
            allow_auto_reconnect=allow_auto_reconnect,
        )


@dataclasses.dataclass(frozen=True)
class ProfileRequirement:
    """Resolved readiness requirement for one configured VPN profile."""

    name: str
    profile_name: str
    provider: str = DEFAULT_PROVIDER
    expected_cidrs: tuple[str, ...] = ()
    expected_dns_server: str | None = None
    dns_probe_host: str = DEFAULT_DNS_PROBE_HOST
    tcp_canary: tuple[str, int] | None = None
    tls_canary_sni: str | None = None
    session_timeout_hours: float = DEFAULT_SESSION_TIMEOUT_HOURS
    warn_before_expiry_minutes: float = DEFAULT_WARN_BEFORE_EXPIRY_MINUTES
    allow_auto_reconnect: bool = True

    @classmethod
    def from_profile_name(
        cls,
        profile_name: str,
        metadata: ProfileMetadata | None = None,
    ) -> "ProfileRequirement":
        meta = metadata or ProfileMetadata()
        return cls(
            name=profile_name,
            profile_name=profile_name,
            provider=meta.provider,
            expected_cidrs=meta.expected_cidrs,
            expected_dns_server=meta.expected_dns_server,
            dns_probe_host=meta.dns_probe_host,
            tcp_canary=meta.tcp_canary,
            tls_canary_sni=meta.tls_canary_sni,
            session_timeout_hours=meta.session_timeout_hours,
            warn_before_expiry_minutes=meta.warn_before_expiry_minutes,
            allow_auto_reconnect=meta.allow_auto_reconnect,
        )


def load_profile_metadata(config_dir: Path | str) -> dict[str, ProfileMetadata]:
    """Load optional per-profile metadata from ``<config_dir>/vpn/profiles.json``.

    Never raises: absent or corrupt metadata falls back to empty overrides so
    profiles listed in ``vpn.profiles`` always work out of the box.
    """
    path = profiles_metadata_path(config_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — corrupt overrides must not break supervision
        return {}
    if not isinstance(raw, Mapping):
        return {}
    container = raw.get("profiles") if isinstance(raw.get("profiles"), Mapping) else raw
    if not isinstance(container, Mapping):
        return {}
    result: dict[str, ProfileMetadata] = {}
    for key, entry in container.items():
        if isinstance(key, str) and key.strip() and isinstance(entry, Mapping):
            result[key.strip()] = ProfileMetadata.from_dict(entry)
    return result


def save_profile_metadata(
    config_dir: Path | str,
    metadata: Mapping[str, ProfileMetadata],
) -> Path:
    """Atomically write ``<config_dir>/vpn/profiles.json`` with 0600 permissions."""
    path = profiles_metadata_path(config_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "profiles": {
            name: entry.to_dict() for name, entry in sorted(metadata.items())
        }
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".profiles.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def lookup_profile_metadata(
    profile_name: str,
    metadata_map: Mapping[str, ProfileMetadata],
) -> ProfileMetadata | None:
    """Find metadata by exact name, case-insensitive name, or normalized slug."""
    direct = metadata_map.get(profile_name)
    if direct is not None:
        return direct
    lower = profile_name.strip().lower()
    slug = slugify_profile(profile_name)
    for key, value in metadata_map.items():
        if key.strip().lower() == lower or slugify_profile(key) == slug:
            return value
    return None


def build_requirements(
    config_dir: Path | str,
    settings: VpnSettings | None = None,
) -> list[ProfileRequirement]:
    """Build resolved :class:`ProfileRequirement` objects for configured profiles.

    Profiles listed in ``vpn.profiles`` work out of the box with default
    readiness settings even when ``profiles.json`` is absent.
    """
    resolved_settings = (
        settings if settings is not None else VpnSettings.from_config_dir(config_dir)
    )
    metadata_map = load_profile_metadata(config_dir)
    return [
        ProfileRequirement.from_profile_name(
            name, lookup_profile_metadata(name, metadata_map)
        )
        for name in resolved_settings.profile_list()
    ]


def match_profile_name(query: str, candidates: tuple[str, ...] | list[str]) -> str | None:
    """Resolve a user-typed profile name or slug against known profile names."""
    trimmed = query.strip()
    if not trimmed:
        return None
    for candidate in candidates:
        if candidate == trimmed:
            return candidate
    lowered = trimmed.lower()
    for candidate in candidates:
        if candidate.strip().lower() == lowered:
            return candidate
    slug = slugify_profile(trimmed)
    for candidate in candidates:
        if slug and slugify_profile(candidate) == slug:
            return candidate
    return None
