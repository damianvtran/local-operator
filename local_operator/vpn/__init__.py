"""Opt-in VPN keep-alive and connection-readiness supervision (`lop vpn`).

OFF BY DEFAULT. Users opt in via chat approval cards, `/settings`, or
`lop vpn enable`. Nothing in this package activates automatically, bypasses
MFA/SSO, or tears down active human VPN tunnels.
"""

from __future__ import annotations

from local_operator.vpn.settings import (
    DEFAULT_VPN_DEFER_WHILE_ACTIVE_S,
    DEFAULT_VPN_ENABLED,
    DEFAULT_VPN_PREVENT_IDLE_SLEEP,
    DEFAULT_VPN_PROFILES,
    ProfileMetadata,
    ProfileRequirement,
    VpnSettings,
)

__all__ = [
    "DEFAULT_VPN_DEFER_WHILE_ACTIVE_S",
    "DEFAULT_VPN_ENABLED",
    "DEFAULT_VPN_PREVENT_IDLE_SLEEP",
    "DEFAULT_VPN_PROFILES",
    "ProfileMetadata",
    "ProfileRequirement",
    "VpnSettings",
]
