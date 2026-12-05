"""``lop vpn`` argument registration — stdlib-only on every ``lop`` start.

Kept separate from ``local_operator.vpn.cli`` so ``lop --version`` and
``lop --help`` never import settings_io, YAML, or supervisor helpers.
"""

from __future__ import annotations

import argparse
from typing import Any


def add_parser(
    subparsers: Any,
    parent_parser: argparse.ArgumentParser | None = None,
) -> None:
    """Register the ``lop vpn`` command group and its subcommands."""
    parents = [parent_parser] if parent_parser is not None else []
    vpn_parser = subparsers.add_parser(
        "vpn",  # i18n: ignore CLI command name
        parents=parents,
        # i18n: ignore developer CLI help pending CLI copy-extraction tranche
        help="Opt-in VPN keep-alive & connection-readiness supervisor",
    )
    actions = vpn_parser.add_subparsers(dest="vpn_command")

    for verb, summary in (
        ("status", "Compact status for configured VPN profiles and supervisor"),
        ("doctor", "Deep health, client version, DNS shadowing, route, and posture check"),
        ("discover", "List installed AWS VPN Client profiles and mark configured ones"),
    ):
        child = actions.add_parser(
            verb,  # i18n: ignore CLI command name
            # i18n: ignore developer CLI help
            help=summary,
        )
        child.add_argument(
            "--json",
            action="store_true",
            # i18n: ignore developer CLI flag help
            help="Emit JSON output",
        )

    p_enable = actions.add_parser(
        "enable",  # i18n: ignore CLI command name
        # i18n: ignore developer CLI help
        help="Opt in to VPN keep-alive for one or more profiles and start the supervisor",
    )
    p_enable.add_argument(
        "profiles",
        nargs="*",
        # i18n: ignore developer CLI flag help
        help="VPN profile name(s) to supervise (default: existing vpn.profiles)",
    )
    p_enable.add_argument(
        "--timeout-hours",
        type=float,
        default=None,
        # i18n: ignore developer CLI flag help
        help="Optional per-profile session timeout cap in hours (saved to vpn/profiles.json)",
    )
    p_enable.add_argument(
        "--dns",
        dest="dns_server",
        default=None,
        # i18n: ignore developer CLI flag help
        help="Optional expected private VPC DNS IP for direct-probe and shadowing checks",
    )
    p_enable.add_argument(
        "--cidr",
        action="append",
        default=None,
        # i18n: ignore developer CLI flag help
        help="Optional expected utun CIDR route (repeatable)",
    )
    p_enable.add_argument(
        "--defer-while-active",
        type=int,
        default=None,
        # i18n: ignore developer CLI flag help
        help="Defer browser SSO reconnects while keyboard/mouse were active within S seconds",
    )
    p_enable.add_argument(
        "--prevent-idle-sleep",
        action="store_true",
        default=False,
        # i18n: ignore developer CLI flag help
        help="Hold scoped macOS caffeinate while the VPN supervisor runs",
    )
    p_enable.add_argument(
        "--no-start",
        action="store_true",
        default=False,
        # i18n: ignore developer CLI flag help
        help="Save vpn.* settings without installing or starting the background service",
    )
    p_enable.add_argument(
        "--json",
        action="store_true",
        # i18n: ignore developer CLI flag help
        help="Emit JSON output",
    )

    p_disable = actions.add_parser(
        "disable",  # i18n: ignore CLI command name
        # i18n: ignore developer CLI help
        help="Turn off VPN keep-alive and stop the supervisor (never drops live VPN tunnels)",
    )
    p_disable.add_argument(
        "--json",
        action="store_true",
        # i18n: ignore developer CLI flag help
        help="Emit JSON output",
    )

    p_ensure = actions.add_parser(
        "ensure",  # i18n: ignore CLI command name
        # i18n: ignore developer CLI help
        help="Verify or safely reconnect configured VPN profile(s)",
    )
    p_ensure.add_argument(
        "names",
        nargs="*",
        # i18n: ignore developer CLI flag help
        help="Profile name(s) or slug(s) to check/reconnect (default: all configured)",
    )
    p_ensure.add_argument(
        "--force",
        action="store_true",
        # i18n: ignore developer CLI flag help
        help="Clear breaker and ignore active-user focus deferral for this run",
    )
    p_ensure.add_argument(
        "--auth-timeout",
        type=float,
        default=35.0,
        # i18n: ignore developer CLI flag help
        help="Seconds to wait for SAML auth completion (default: 35)",
    )
    p_ensure.add_argument(
        "--defer-while-active",
        type=float,
        default=None,
        # i18n: ignore developer CLI flag help
        help="Override active-user focus deferral threshold in seconds",
    )
    p_ensure.add_argument(
        "--json",
        action="store_true",
        # i18n: ignore developer CLI flag help
        help="Emit JSON output",
    )

    for verb, summary in (
        ("pause", "Kill-switch: pause auto-reconnect for one profile (keeps live tunnel)"),
        ("resume", "Resume auto-reconnect and clear any tripped circuit breaker for one profile"),
        ("reset-breaker", "Clear a tripped NeedsPerson circuit breaker for one profile"),
    ):
        child = actions.add_parser(
            verb,  # i18n: ignore CLI command name
            # i18n: ignore developer CLI help
            help=summary,
        )
        child.add_argument(
            "name",
            # i18n: ignore developer CLI flag help
            help="Configured profile name or slug",
        )
        child.add_argument(
            "--json",
            action="store_true",
            # i18n: ignore developer CLI flag help
            help="Emit JSON output",
        )

    for verb, summary in (
        ("install", "Install or reconcile the background VPN supervisor unit"),
        ("uninstall", "Stop and remove the background VPN supervisor unit"),
    ):
        child = actions.add_parser(
            verb,  # i18n: ignore CLI command name
            # i18n: ignore developer CLI help
            help=summary,
        )
        child.add_argument(
            "--json",
            action="store_true",
            # i18n: ignore developer CLI flag help
            help="Emit JSON output",
        )

    p_serve = actions.add_parser(
        "serve",  # i18n: ignore CLI command name
        # i18n: ignore developer CLI help
        help="Run the VPN keep-alive supervisor in the foreground",
    )
    p_serve.add_argument(
        "--interval",
        type=float,
        default=30.0,
        # i18n: ignore developer CLI flag help
        help="Polling interval in seconds (default: 30)",
    )
    p_serve.add_argument(
        "--auth-timeout",
        type=float,
        default=35.0,
        # i18n: ignore developer CLI flag help
        help="Maximum seconds to wait for a browser SSO transaction (default: 35)",
    )
    p_serve.add_argument(
        "--iterations",
        type=int,
        default=0,
        # i18n: ignore developer CLI flag help
        help="Stop after N loops (0 = run until disabled or signalled)",
    )
