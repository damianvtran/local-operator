"""CLI handler for ``lop vpn`` subcommands."""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from local_operator import settings_io
from local_operator.config import ConfigManager
from local_operator.i18n.keys import wire_vpn as _vpn_keys
from local_operator.i18n.text import tr
from local_operator.paths import config_dir as default_config_dir
from local_operator.vpn import install as vpn_install
from local_operator.vpn.coordinator import (
    CONNECTED_VERDICTS,
    VpnCoordinator,
    build_coordinator,
)
from local_operator.vpn.probes import (
    aws_client_upgrade_recommended,
    get_aws_client_version,
    get_hid_idle_seconds,
    get_scutil_primary_resolvers,
    is_screen_locked,
)
from local_operator.vpn.providers import AwsVpnClientAdapter, TailscaleAdapter
from local_operator.vpn.service import run_service
from local_operator.vpn.settings import (
    MAX_VPN_DEFER_WHILE_ACTIVE_S,
    MIN_VPN_DEFER_WHILE_ACTIVE_S,
    ProfileMetadata,
    ProfileRequirement,
    VpnSettings,
    build_requirements,
    load_profile_metadata,
    lookup_profile_metadata,
    match_profile_name,
    save_profile_metadata,
)

MAX_SESSION_TIMEOUT_HOURS = 168.0
_t = tr("wire.vpn")


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    sign = "-" if seconds < 0 else ""
    total = abs(int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{sign}{hours}h{minutes:02d}m{secs:02d}s"


def _host_posture(root: Path) -> dict[str, Any]:
    aws_ver = get_aws_client_version()
    return {
        "aws_vpn_client_version": aws_ver,
        "aws_client_upgrade_recommended": aws_client_upgrade_recommended(aws_ver),
        "hid_idle_s": get_hid_idle_seconds(),
        "screen_locked": is_screen_locked(),
        "scutil_primary_resolvers": get_scutil_primary_resolvers(),
        "service_state": vpn_install.service_state(root),
    }


def _resolve_targets(
    requirements: list[ProfileRequirement],
    requested: list[str],
) -> tuple[list[ProfileRequirement], list[str]]:
    if not requested:
        return requirements, []
    names = [req.name for req in requirements]
    by_name = {req.name: req for req in requirements}
    selected: list[ProfileRequirement] = []
    unknown: list[str] = []
    seen: set[str] = set()
    for query in requested:
        matched = match_profile_name(query, names)
        if matched is None:
            unknown.append(query)
        elif matched not in seen:
            seen.add(matched)
            selected.append(by_name[matched])
    return selected, unknown


def _resolve_configured_profile(root: Path, query: str) -> str | None:
    """Resolve a user-typed profile name/slug strictly against configured ``vpn.profiles``."""
    settings = VpnSettings.from_config_dir(root)
    return match_profile_name(query, settings.profile_list())


def _emit(as_json: bool, payload: Any, lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        for line in lines:
            print(line)


def _emit_error(as_json: bool, message: str, **extra: Any) -> int:
    if as_json:
        print(json.dumps({"ok": False, "error": message, **extra}, indent=2))
    else:
        print(message, file=sys.stderr)
    return 2


def _validate_enable_flags(
    *,
    defer_s: Any,
    timeout_hours: Any,
    dns_server: Any,
    cidrs: list[str] | None,
) -> tuple[int | None, float | None, str | None, tuple[str, ...] | None, str | None]:
    """Validate all ``lop vpn enable`` flags BEFORE mutating config.yml or profiles.json (M1)."""
    validated_defer: int | None = None
    if defer_s is not None:
        if (
            isinstance(defer_s, bool)
            or not isinstance(defer_s, int)
            or not (MIN_VPN_DEFER_WHILE_ACTIVE_S <= defer_s <= MAX_VPN_DEFER_WHILE_ACTIVE_S)
        ):
            return (
                None,
                None,
                None,
                None,
                _t(
                    _vpn_keys.error_defer_while_active(
                        value=repr(defer_s),
                        min=str(MIN_VPN_DEFER_WHILE_ACTIVE_S),
                        max=str(MAX_VPN_DEFER_WHILE_ACTIVE_S),
                    )
                ),
            )
        validated_defer = defer_s

    validated_timeout: float | None = None
    if timeout_hours is not None:
        if (
            isinstance(timeout_hours, bool)
            or not isinstance(timeout_hours, (int, float))
            or not math.isfinite(float(timeout_hours))
            or not (0.0 < float(timeout_hours) <= MAX_SESSION_TIMEOUT_HOURS)
        ):
            return (
                None,
                None,
                None,
                None,
                _t(
                    _vpn_keys.error_timeout_hours(
                        value=repr(timeout_hours),
                        max=str(int(MAX_SESSION_TIMEOUT_HOURS)),
                    )
                ),
            )
        validated_timeout = float(timeout_hours)

    validated_dns: str | None = None
    if dns_server is not None:
        raw_dns = str(dns_server).strip()
        try:
            validated_dns = str(ipaddress.ip_address(raw_dns))
        except ValueError:
            return (
                None,
                None,
                None,
                None,
                _t(_vpn_keys.error_dns(value=repr(dns_server))),
            )

    validated_cidrs: tuple[str, ...] | None = None
    if cidrs is not None:
        parsed_cidrs: list[str] = []
        for raw_cidr in cidrs:
            token = str(raw_cidr).strip()
            if not token or "/" not in token:
                return (
                    None,
                    None,
                    None,
                    None,
                    _t(_vpn_keys.error_cidr_format(value=repr(raw_cidr))),
                )
            try:
                net = ipaddress.ip_network(token, strict=False)
            except ValueError:
                return (
                    None,
                    None,
                    None,
                    None,
                    _t(_vpn_keys.error_cidr_invalid(value=repr(raw_cidr))),
                )
            parsed_cidrs.append(str(net))
        validated_cidrs = tuple(parsed_cidrs)

    return validated_defer, validated_timeout, validated_dns, validated_cidrs, None


def _cmd_status_or_doctor(
    root: Path,
    *,
    doctor: bool,
    as_json: bool,
    coordinator: VpnCoordinator | None = None,
) -> int:
    settings = VpnSettings.from_config_dir(root)
    requirements = build_requirements(root, settings)
    coord = coordinator if coordinator is not None else build_coordinator(root)
    reports = [coord.probe(req) for req in requirements]
    host = _host_posture(root)

    payload = {
        "enabled": settings.enabled,
        "profiles": list(settings.profile_list()),
        "defer_while_active_s": settings.defer_while_active_s,
        "prevent_idle_sleep": settings.prevent_idle_sleep,
        "host": host,
        "requirements": [rep.to_dict() for rep in reports],
    }

    aws_ver = host["aws_vpn_client_version"]
    upgrade_note = (
        " (upgrade recommended -> >= 6.3.3)" if host["aws_client_upgrade_recommended"] else ""
    )
    lines = [
        f"VPN keep-alive: {'enabled' if settings.enabled else 'disabled'} "
        f"| service={host['service_state']} "
        f"| defer_active={settings.defer_while_active_s}s "
        f"| prevent_idle_sleep={settings.prevent_idle_sleep}",
        f"Host: AWS VPN Client={aws_ver or 'missing'}{upgrade_note} "
        f"| idle={host['hid_idle_s']}s "
        f"| locked={host['screen_locked']} "
        f"| primary_dns={host['scutil_primary_resolvers']}",
    ]
    if not reports:
        lines.append(
            "  (no VPN profiles configured — run `lop vpn discover` "
            "then `lop vpn enable <profile>`)"
        )
    for rep in reports:
        lines.append(
            f"  [{rep.verdict.upper():20s}] {rep.requirement:18s} "
            f"vendor={rep.vendor_status:18s} "
            f"uptime={_format_duration(rep.elapsed_s):9s} "
            f"rem~={_format_duration(rep.remaining_s):9s} "
            f"dns_direct={rep.dns_direct_ok} shadowed={rep.dns_shadowed}"
        )
        if doctor:
            if rep.detail:
                lines.append(f"      detail: {rep.detail}")
            for warning in rep.warnings:
                lines.append(f"      WARN:   {warning}")

    _emit(as_json, payload, lines)
    if not reports:
        return 0
    return 0 if all(rep.verdict in CONNECTED_VERDICTS for rep in reports) else 2


def _cmd_discover(
    root: Path,
    *,
    as_json: bool,
    aws_adapter: AwsVpnClientAdapter | None = None,
    tailscale_adapter: TailscaleAdapter | None = None,
) -> int:
    settings = VpnSettings.from_config_dir(root)
    configured = set(settings.profile_list())
    aws = aws_adapter if aws_adapter is not None else AwsVpnClientAdapter()
    ts = tailscale_adapter if tailscale_adapter is not None else TailscaleAdapter()

    # Keep AWS enrollment choices separate from observe-only providers (M5).
    aws_profiles = aws.discover_profiles()
    ts_profiles = ts.discover_profiles()
    entries: list[dict[str, Any]] = []
    for item in aws_profiles:
        pname = str(item.get("name", ""))
        is_configured = (
            pname in configured or match_profile_name(pname, settings.profile_list()) is not None
        )
        entries.append(
            {
                **item,
                "tunnel_mode": item.get("tunnel_mode", "unknown"),
                "configured": is_configured,
                "enabled": settings.enabled and is_configured,
            }
        )

    payload = {
        "enabled": settings.enabled,
        "configured_profiles": list(settings.profile_list()),
        "aws_cli_installed": aws.is_installed(),
        "aws_vpn_client_version": get_aws_client_version(),
        "profiles": entries,
        "observe_only_providers": ts_profiles,
    }
    state_label = "enabled" if settings.enabled else "disabled"
    lines = [f"Discovered AWS VPN Client profiles (keep-alive {state_label}):"]
    if not entries:
        lines.append("  (none found — verify AWS VPN Client >= 6.3.3 is installed)")
    for entry in entries:
        marks: list[str] = []
        if entry["configured"]:
            marks.append("configured")
        if entry["enabled"]:
            marks.append("watched")
        suffix = f" [{', '.join(marks)}]" if marks else ""
        lines.append(
            f"  - {entry['name']} ({entry['provider']}, status={entry['status']}, "
            f"tunnel_mode={entry['tunnel_mode']}){suffix}"
        )
    if ts_profiles:
        lines.append("Observe-only providers (not enrolled into AWS keep-alive):")
        for obs in ts_profiles:
            lines.append(f"  - {obs['name']} ({obs['provider']}, status={obs['status']})")

    _emit(as_json, payload, lines)
    return 0


def _cmd_enable(
    root: Path, args: argparse.Namespace, *, before_config_write: Callable[[], None] | None
) -> int:
    as_json = bool(getattr(args, "json", False))
    # Flags and a non-empty profile selection must both pass before the CLI
    # startup seam can migrate config or record the key inventory (M1).
    validated_defer, validated_timeout, validated_dns, validated_cidrs, err = (
        _validate_enable_flags(
            defer_s=getattr(args, "defer_while_active", None),
            timeout_hours=getattr(args, "timeout_hours", None),
            dns_server=getattr(args, "dns_server", None),
            cidrs=getattr(args, "cidr", None),
        )
    )
    if err is not None:
        return _emit_error(as_json, err)

    raw_profiles: list[str] = []
    for token in getattr(args, "profiles", []) or []:
        for part in str(token).split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in raw_profiles:
                raw_profiles.append(cleaned)

    profiles = (
        raw_profiles if raw_profiles else list(VpnSettings.from_config_dir(root).profile_list())
    )
    if not profiles:
        return _emit_error(
            as_json,
            "No VPN profiles specified and vpn.profiles is empty. "
            "Run `lop vpn discover` and pass one or more profile names to `lop vpn enable`.",
        )

    if before_config_write is not None:
        before_config_write()
    manager = ConfigManager(root)
    profiles_str = ", ".join(profiles)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], profiles_str)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)

    if validated_defer is not None:
        settings_io.write_setting(
            manager, settings_io.BY_KEY["vpn.defer_while_active_s"], validated_defer
        )

    if getattr(args, "prevent_idle_sleep", False):
        settings_io.write_setting(manager, settings_io.BY_KEY["vpn.prevent_idle_sleep"], True)

    if validated_timeout is not None or validated_dns is not None or validated_cidrs is not None:
        metadata = load_profile_metadata(root)
        for pname in profiles:
            existing = lookup_profile_metadata(pname, metadata) or ProfileMetadata()
            metadata[pname] = ProfileMetadata(
                provider=existing.provider,
                expected_cidrs=(
                    validated_cidrs if validated_cidrs is not None else existing.expected_cidrs
                ),
                expected_dns_server=(
                    validated_dns if validated_dns is not None else existing.expected_dns_server
                ),
                dns_probe_host=existing.dns_probe_host,
                tcp_canary=existing.tcp_canary,
                tls_canary_sni=existing.tls_canary_sni,
                session_timeout_hours=(
                    validated_timeout
                    if validated_timeout is not None
                    else existing.session_timeout_hours
                ),
                warn_before_expiry_minutes=existing.warn_before_expiry_minutes,
                allow_auto_reconnect=existing.allow_auto_reconnect,
            )
        save_profile_metadata(root, metadata)

    if getattr(args, "no_start", False):
        outcome = vpn_install.ServiceOutcome("skipped", "--no-start requested")
    else:
        outcome = vpn_install.sync_vpn_service(root)

    payload = {
        "ok": True,
        "enabled": True,
        "profiles": profiles,
        "service": {"code": outcome.code, "detail": outcome.detail},
    }
    lines = [
        f"Enabled VPN keep-alive for: {profiles_str}",
        f"Supervisor service: {outcome.code}" + (f" ({outcome.detail})" if outcome.detail else ""),
    ]
    _emit(as_json, payload, lines)
    return 0


def _cmd_disable(root: Path, *, as_json: bool) -> int:
    manager = ConfigManager(root)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], False)
    outcome = vpn_install.sync_vpn_service(root)
    payload = {
        "ok": True,
        "enabled": False,
        "service": {"code": outcome.code, "detail": outcome.detail},
    }
    lines = [
        "Disabled VPN keep-alive (existing live VPN connections left untouched).",
        f"Supervisor service: {outcome.code}" + (f" ({outcome.detail})" if outcome.detail else ""),
    ]
    _emit(as_json, payload, lines)
    return 0


def _cmd_ensure(
    root: Path,
    args: argparse.Namespace,
    *,
    coordinator: VpnCoordinator | None = None,
) -> int:
    settings = VpnSettings.from_config_dir(root)
    requirements = build_requirements(root, settings)
    requested = list(getattr(args, "names", []) or [])
    targets, unknown = _resolve_targets(requirements, requested)
    as_json = bool(getattr(args, "json", False))

    if unknown:
        return _emit_error(
            as_json,
            f"Unknown VPN profile(s): {', '.join(unknown)}",
            unknown=unknown,
        )
    if not targets:
        return _emit_error(
            as_json,
            "No VPN profiles configured. Run `lop vpn discover` then `lop vpn enable <profile>`.",
            reports=[],
        )

    defer_override = getattr(args, "defer_while_active", None)
    defer_s = (
        float(defer_override)
        if defer_override is not None
        else float(settings.defer_while_active_s)
    )
    coord = coordinator if coordinator is not None else build_coordinator(root)
    reports = [
        coord.ensure(
            req,
            auth_timeout_s=float(getattr(args, "auth_timeout", 35.0)),
            defer_while_active_s=defer_s,
            force=bool(getattr(args, "force", False)),
            # Include all configured same-provider siblings (even when targeting
            # a single profile) so CLI ensure defers cleanly when a sibling is
            # establishing a connection.
            peer_profiles=tuple(
                other.profile_name
                for other in requirements
                if other.provider == req.provider and other.profile_name != req.profile_name
            ),
        )
        for req in targets
    ]
    payload = [rep.to_dict() for rep in reports]
    lines = [f"[{rep.verdict.upper()}] {rep.requirement}: {rep.detail}" for rep in reports]
    _emit(as_json, payload, lines)
    return 0 if all(rep.verdict in CONNECTED_VERDICTS for rep in reports) else 2


def main(
    args: argparse.Namespace,
    *,
    config_dir: Path | None = None,
    before_config_write: Callable[[], None] | None = None,
) -> int:
    """Dispatch ``lop vpn``; only enable/disable may run the config-write seam."""
    root = Path(config_dir) if config_dir is not None else default_config_dir()
    cmd = getattr(args, "vpn_command", None)
    as_json = bool(getattr(args, "json", False))

    if not cmd:
        return _cmd_status_or_doctor(root, doctor=False, as_json=as_json)

    if cmd == "status":
        return _cmd_status_or_doctor(root, doctor=False, as_json=as_json)
    if cmd == "doctor":
        return _cmd_status_or_doctor(root, doctor=True, as_json=as_json)
    if cmd == "discover":
        return _cmd_discover(root, as_json=as_json)
    if cmd == "enable":
        return _cmd_enable(root, args, before_config_write=before_config_write)
    if cmd == "disable":
        if before_config_write is not None:
            before_config_write()
        return _cmd_disable(root, as_json=as_json)
    if cmd == "ensure":
        return _cmd_ensure(root, args)

    if cmd == "pause":
        raw_name = str(args.name)
        target = _resolve_configured_profile(root, raw_name)
        if target is None:
            return _emit_error(as_json, f"Unknown VPN profile: {raw_name}", unknown=[raw_name])
        build_coordinator(root).set_paused(target, True)
        _emit(
            as_json,
            {"ok": True, "profile": target, "paused": True},
            [f"Paused VPN automation for {target} (live tunnel untouched)."],
        )
        return 0

    if cmd == "resume":
        raw_name = str(args.name)
        target = _resolve_configured_profile(root, raw_name)
        if target is None:
            return _emit_error(as_json, f"Unknown VPN profile: {raw_name}", unknown=[raw_name])
        coord = build_coordinator(root)
        coord.set_paused(target, False)
        coord.reset_breaker(target)
        _emit(
            as_json,
            {"ok": True, "profile": target, "paused": False, "breaker_open": False},
            [f"Resumed VPN automation and cleared breaker for {target}."],
        )
        return 0

    if cmd == "reset-breaker":
        raw_name = str(args.name)
        target = _resolve_configured_profile(root, raw_name)
        if target is None:
            return _emit_error(as_json, f"Unknown VPN profile: {raw_name}", unknown=[raw_name])
        build_coordinator(root).reset_breaker(target)
        _emit(
            as_json,
            {"ok": True, "profile": target, "breaker_open": False},
            [f"Cleared NeedsPerson circuit breaker for {target}."],
        )
        return 0

    if cmd == "install":
        outcome = vpn_install.sync_vpn_service(root)
        ok = outcome.code in (
            vpn_install.CODE_INSTALLED,
            vpn_install.CODE_CURRENT,
            vpn_install.CODE_REGISTERED,
            vpn_install.CODE_ABSENT,
            vpn_install.CODE_REMOVED,
        )
        _emit(
            as_json,
            {"ok": ok, "code": outcome.code, "detail": outcome.detail},
            [
                f"VPN supervisor: {outcome.code}"
                + (f" — {outcome.detail}" if outcome.detail else "")
            ],
        )
        return 0 if ok else 1

    if cmd == "uninstall":
        outcome = vpn_install.remove_vpn_service(root)
        ok = outcome.code in (vpn_install.CODE_REMOVED, vpn_install.CODE_ABSENT)
        _emit(
            as_json,
            {"ok": ok, "code": outcome.code, "detail": outcome.detail},
            [
                f"VPN supervisor uninstall: {outcome.code}"
                + (f" — {outcome.detail}" if outcome.detail else "")
            ],
        )
        return 0 if ok else 1

    if cmd == "serve":
        return run_service(
            root,
            interval_s=float(getattr(args, "interval", 30.0)),
            auth_timeout_s=float(getattr(args, "auth_timeout", 35.0)),
            iterations=int(getattr(args, "iterations", 0)),
        )

    return _emit_error(as_json, f"Unknown vpn subcommand: {cmd}")
