"""CLI handler for ``lop vpn`` subcommands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from local_operator import settings_io
from local_operator.config import ConfigManager
from local_operator.paths import config_dir as default_config_dir
from local_operator.vpn import install as vpn_install
from local_operator.vpn.coordinator import VpnCoordinator, build_coordinator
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
    ProfileMetadata,
    ProfileRequirement,
    VpnSettings,
    build_requirements,
    load_profile_metadata,
    lookup_profile_metadata,
    match_profile_name,
    save_profile_metadata,
)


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


def _resolve_single_name(root: Path, query: str) -> str:
    settings = VpnSettings.from_config_dir(root)
    matched = match_profile_name(query, settings.profile_list())
    return matched if matched is not None else query.strip()


def _emit(as_json: bool, payload: Any, lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        for line in lines:
            print(line)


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
        " (upgrade recommended -> >= 6.3.3)"
        if host["aws_client_upgrade_recommended"]
        else ""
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
    return 0 if all(rep.verdict == "ready" for rep in reports) else 2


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

    aws_profiles = aws.discover_profiles()
    ts_profiles = ts.discover_profiles()
    entries: list[dict[str, Any]] = []
    for item in [*aws_profiles, *ts_profiles]:
        pname = str(item.get("name", ""))
        is_configured = (
            pname in configured
            or match_profile_name(pname, settings.profile_list()) is not None
        )
        entries.append(
            {
                **item,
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
    }
    lines = [
        f"Discovered VPN profiles (keep-alive {'enabled' if settings.enabled else 'disabled'}):"
    ]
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
            f"  - {entry['name']} ({entry['provider']}, status={entry['status']}){suffix}"
        )

    _emit(as_json, payload, lines)
    return 0


def _cmd_enable(root: Path, args: argparse.Namespace) -> int:
    manager = ConfigManager(root)
    current = VpnSettings.from_config_dir(root)
    raw_profiles: list[str] = []
    for token in getattr(args, "profiles", []) or []:
        for part in str(token).split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in raw_profiles:
                raw_profiles.append(cleaned)

    profiles = raw_profiles if raw_profiles else list(current.profile_list())
    if not profiles:
        message = (
            "No VPN profiles specified and vpn.profiles is empty. "
            "Run `lop vpn discover` and pass one or more profile names to `lop vpn enable`."
        )
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": message}, indent=2))
        else:
            print(message, file=sys.stderr)
        return 2

    profiles_str = ", ".join(profiles)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], profiles_str)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)

    defer_s = getattr(args, "defer_while_active", None)
    if defer_s is not None:
        settings_io.write_setting(manager, settings_io.BY_KEY["vpn.defer_while_active_s"], defer_s)

    if getattr(args, "prevent_idle_sleep", False):
        settings_io.write_setting(manager, settings_io.BY_KEY["vpn.prevent_idle_sleep"], True)

    timeout_hours = getattr(args, "timeout_hours", None)
    dns_server = getattr(args, "dns_server", None)
    cidrs = getattr(args, "cidr", None)
    if timeout_hours is not None or dns_server is not None or cidrs is not None:
        metadata = load_profile_metadata(root)
        for pname in profiles:
            existing = lookup_profile_metadata(pname, metadata) or ProfileMetadata()
            metadata[pname] = ProfileMetadata(
                provider=existing.provider,
                expected_cidrs=tuple(c.strip() for c in cidrs if c.strip())
                if cidrs is not None
                else existing.expected_cidrs,
                expected_dns_server=dns_server.strip()
                if isinstance(dns_server, str) and dns_server.strip()
                else existing.expected_dns_server,
                dns_probe_host=existing.dns_probe_host,
                tcp_canary=existing.tcp_canary,
                tls_canary_sni=existing.tls_canary_sni,
                session_timeout_hours=float(timeout_hours)
                if timeout_hours is not None
                else existing.session_timeout_hours,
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
    _emit(bool(getattr(args, "json", False)), payload, lines)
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
        message = f"Unknown VPN profile(s): {', '.join(unknown)}"
        if as_json:
            print(json.dumps({"ok": False, "error": message, "unknown": unknown}, indent=2))
        else:
            print(message, file=sys.stderr)
        return 2
    if not targets:
        message = (
            "No VPN profiles configured. Run `lop vpn discover` then `lop vpn enable <profile>`."
        )
        if as_json:
            print(json.dumps({"ok": False, "error": message, "reports": []}, indent=2))
        else:
            print(message, file=sys.stderr)
        return 2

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
        )
        for req in targets
    ]
    payload = [rep.to_dict() for rep in reports]
    lines = [f"[{rep.verdict.upper()}] {rep.requirement}: {rep.detail}" for rep in reports]
    _emit(as_json, payload, lines)
    return 0 if all(rep.verdict == "ready" for rep in reports) else 2


def main(args: argparse.Namespace, *, config_dir: Path | None = None) -> int:
    """Dispatch ``lop vpn <subcommand>``."""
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
        return _cmd_enable(root, args)
    if cmd == "disable":
        return _cmd_disable(root, as_json=as_json)
    if cmd == "ensure":
        return _cmd_ensure(root, args)

    if cmd == "pause":
        target = _resolve_single_name(root, str(args.name))
        build_coordinator(root).set_paused(target, True)
        _emit(
            as_json,
            {"ok": True, "profile": target, "paused": True},
            [f"Paused VPN automation for {target} (live tunnel untouched)."],
        )
        return 0

    if cmd == "resume":
        target = _resolve_single_name(root, str(args.name))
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
        target = _resolve_single_name(root, str(args.name))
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

    print(f"Unknown vpn subcommand: {cmd}", file=sys.stderr)
    return 2
