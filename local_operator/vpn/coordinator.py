"""VPN connection-readiness coordinator with circuit breaker and DNS/route verification.

SAFETY INVARIANTS:
- Single-flight host lock prevents concurrent reconnect storms across CLI/daemon.
- Never tears down ``degraded`` or ``paused`` tunnels.
- Waits out native vendor ``Reconnecting``/``Connecting`` settle window before
  initiating a fresh SAML transaction.
- Never spawns a second SAML transaction when ``WaitingForIdentity`` is already
  in flight.
- Active-user focus deferral (``HIDIdleTime < defer_while_active_s``) prevents
  stealing browser focus while the operator is actively typing, unless forced.
- Persistent ``NeedsPerson`` circuit breaker survives daemon restarts and
  auto-clears once a manual ``Connected`` state is observed.
- Single-incident notifications (never spams on repeated polls).
- Explicit macOS concurrent-VPN DNS shadowing warning when ``expected_dns_server``
  is reachable over ``utun`` directly yet absent from ``scutil --dns`` primary
  resolvers.
- Pre-expiry warning at most once per ``(profile, connected_since)``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from local_operator.vpn.probes import (
    get_hid_idle_seconds,
    get_scutil_primary_resolvers,
    get_utun_routes,
    is_screen_locked,
    normalize_cidr_for_netstat,
    notify_vpn_incident,
    probe_dns_server,
    probe_tcp_tls_canary,
)
from local_operator.vpn.providers import (
    AwsVpnClientAdapter,
    TailscaleAdapter,
    VpnProviderAdapter,
)
from local_operator.vpn.settings import ProfileRequirement, slugify_profile
from local_operator.vpn.state import StateStore


@dataclasses.dataclass
class ProbeReport:
    """Multi-layer readiness verdict for one configured VPN profile."""

    requirement: str
    profile_name: str
    provider: str
    # ready | degraded | recovering | waiting_for_identity | disconnected |
    # needs_person | paused | error
    verdict: str
    vendor_status: str
    connected_since: str | None = None
    elapsed_s: float | None = None
    remaining_s: float | None = None
    missing_cidrs: list[str] = dataclasses.field(default_factory=list)
    dns_direct_ok: bool | None = None
    dns_system_resolvers: list[str] = dataclasses.field(default_factory=list)
    dns_shadowed: bool = False
    canary_ok: bool | None = None
    canary_detail: str | None = None
    breaker_open: bool = False
    breaker_reason: str | None = None
    paused: bool = False
    warnings: list[str] = dataclasses.field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def parse_iso_timestamp(ts: str | None) -> dt.datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        return dt.datetime.fromisoformat(normalized)
    except ValueError:
        return None


class VpnCoordinator:
    """Connection-readiness coordinator with circuit breaker and DNS/route probes."""

    def __init__(
        self,
        store: StateStore,
        adapters: dict[str, VpnProviderAdapter],
        *,
        notify_fn: Callable[[str, str, str], bool] | None = None,
        idle_fn: Callable[[], float | None] = get_hid_idle_seconds,
        lock_screen_fn: Callable[[], bool | None] = is_screen_locked,
        resolvers_fn: Callable[[], list[str]] = get_scutil_primary_resolvers,
        routes_fn: Callable[[], list[tuple[str, str]]] = get_utun_routes,
        dns_probe_fn: Callable[[str, str], bool] = probe_dns_server,
        canary_fn: Callable[[str, int, str | None], tuple[bool, str]] = probe_tcp_tls_canary,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc),
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.adapters = adapters
        self.notify_fn: Callable[[str, str, str], bool] = (
            notify_fn
            if notify_fn is not None
            else lambda title, body, key: notify_vpn_incident(store.config_dir, title, body, key)
        )
        self.idle_fn = idle_fn
        self.lock_screen_fn = lock_screen_fn
        self.resolvers_fn = resolvers_fn
        self.routes_fn = routes_fn
        self.dns_probe_fn = dns_probe_fn
        self.canary_fn = canary_fn
        self.sleep_fn = sleep_fn
        self.now_fn = now_fn
        self.monotonic_fn = monotonic_fn

    def probe(self, req: ProfileRequirement) -> ProbeReport:
        """Inspect vendor state, routes, private DNS, shadowing, and canary read-only.

        Auto-clears an open ``NeedsPerson`` circuit breaker when the operator
        manually restored the tunnel to ``Connected``.
        """
        state = self.store.load()
        pstate = state["profiles"].get(req.name, {})
        if not isinstance(pstate, dict):
            pstate = {}
        paused = bool(pstate.get("paused", False))
        breaker_open = bool(pstate.get("breaker_open", False))
        breaker_reason = pstate.get("breaker_reason")

        adapter = self.adapters.get(req.provider)
        if adapter is None:
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="error",
                vendor_status="UnknownProvider",
                detail=f"No adapter registered for provider {req.provider!r}",
            )

        obs = adapter.observe(req.profile_name)
        vstatus = str(obs.get("status", "Unknown"))
        updated_at = obs.get("updated_at")
        warnings: list[str] = []

        # Auto-clear circuit breaker when human manually restored the connection.
        if vstatus == "Connected" and breaker_open:
            pstate["breaker_open"] = False
            pstate["breaker_reason"] = None
            pstate["notified_incident"] = False
            state["profiles"][req.name] = pstate
            self.store.record_event(
                state, "breaker_cleared", req.name, "Observed Connected state"
            )
            self.store.save(state)
            breaker_open = False
            breaker_reason = None

        elapsed_s: float | None = None
        remaining_s: float | None = None
        if vstatus == "Connected":
            started = parse_iso_timestamp(updated_at if isinstance(updated_at, str) else None)
            if started is not None:
                now = self.now_fn()
                if started.tzinfo is None:
                    started = started.replace(tzinfo=dt.timezone.utc)
                elapsed_s = max(0.0, (now - started).total_seconds())
                budget_s = req.session_timeout_hours * 3600.0
                remaining_s = budget_s - elapsed_s
                if remaining_s <= req.warn_before_expiry_minutes * 60.0:
                    mins_left = max(0, int(remaining_s // 60))
                    warnings.append(
                        f"Approaching ~{req.session_timeout_hours:.0f}h session cap "
                        f"(~{mins_left}m remaining)"
                    )

        if paused:
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="paused",
                vendor_status=vstatus,
                connected_since=updated_at if isinstance(updated_at, str) else None,
                elapsed_s=elapsed_s,
                remaining_s=remaining_s,
                paused=True,
                warnings=warnings,
                detail="Automation paused by kill-switch; live tunnel untouched",
            )

        if vstatus in ("Reconnecting", "Connecting"):
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="recovering",
                vendor_status=vstatus,
                detail="Vendor native reconnect in progress",
            )

        if vstatus == "WaitingForIdentity":
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="waiting_for_identity",
                vendor_status=vstatus,
                detail="SAML browser identity transaction in flight",
            )

        if vstatus in ("Unavailable", "Error"):
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="error",
                vendor_status=vstatus,
                breaker_open=breaker_open,
                breaker_reason=breaker_reason,
                detail=str(obs.get("error") or f"Vendor status is {vstatus}"),
            )

        if vstatus != "Connected":
            verdict = "needs_person" if breaker_open else "disconnected"
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict=verdict,
                vendor_status=vstatus,
                breaker_open=breaker_open,
                breaker_reason=breaker_reason,
                detail=str(breaker_reason or f"Vendor status is {vstatus}"),
            )

        # Connected: verify route table, direct VPC DNS, macOS resolver shadowing, and canary.
        routes = self.routes_fn()
        route_dests = {dest for dest, _iface in routes}
        missing_cidrs: list[str] = []
        for cidr in req.expected_cidrs:
            if not (normalize_cidr_for_netstat(cidr) & route_dests):
                missing_cidrs.append(cidr)

        sys_resolvers = self.resolvers_fn()
        dns_direct_ok: bool | None = None
        dns_shadowed = False
        if req.expected_dns_server:
            dns_direct_ok = self.dns_probe_fn(req.expected_dns_server, req.dns_probe_host)
            if req.expected_dns_server not in sys_resolvers:
                dns_shadowed = True
                warnings.append(
                    f"Concurrent DNS shadowing: macOS primary resolver is "
                    f"{sys_resolvers or ['none']}, not {req.expected_dns_server} "
                    f"(reachable directly={dns_direct_ok}). "
                    f"Configure /etc/resolver/<private-domain> for concurrent split DNS."
                )

        canary_ok: bool | None = None
        canary_detail: str | None = None
        if req.tcp_canary is not None:
            canary_ok, canary_detail = self.canary_fn(
                req.tcp_canary[0], req.tcp_canary[1], req.tls_canary_sni
            )

        degraded_reasons: list[str] = []
        if missing_cidrs:
            degraded_reasons.append(f"missing utun routes: {', '.join(missing_cidrs)}")
        if dns_direct_ok is False:
            degraded_reasons.append(
                f"expected VPC DNS {req.expected_dns_server} unreachable over tunnel"
            )
        if canary_ok is False:
            degraded_reasons.append(canary_detail or "canary failed")

        verdict = "degraded" if degraded_reasons else "ready"
        detail = (
            "; ".join(degraded_reasons)
            if degraded_reasons
            else "Tunnel, routes, and DNS verified"
        )

        return ProbeReport(
            requirement=req.name,
            profile_name=req.profile_name,
            provider=req.provider,
            verdict=verdict,
            vendor_status=vstatus,
            connected_since=updated_at if isinstance(updated_at, str) else None,
            elapsed_s=elapsed_s,
            remaining_s=remaining_s,
            missing_cidrs=missing_cidrs,
            dns_direct_ok=dns_direct_ok,
            dns_system_resolvers=sys_resolvers,
            dns_shadowed=dns_shadowed,
            canary_ok=canary_ok,
            canary_detail=canary_detail,
            warnings=warnings,
            detail=detail,
        )

    def ensure(
        self,
        req: ProfileRequirement,
        *,
        auth_timeout_s: float = 35.0,
        native_settle_s: float = 12.0,
        defer_while_active_s: float = 0.0,
        force: bool = False,
    ) -> ProbeReport:
        """Ensure a profile is ready, obeying lock, focus, settle, and breaker rules."""
        lock_fh = self.store.acquire_lock(non_blocking=True)
        if lock_fh is None:
            rep = self.probe(req)
            rep.detail = "Skipped: another coordinator reconnect is already in flight"
            return rep

        try:
            rep = self.probe(req)
            if rep.verdict in ("ready", "paused", "degraded", "error"):
                # Never blindly tear down a degraded or paused tunnel.
                return rep

            if rep.verdict == "needs_person" and not force:
                return rep

            if not req.allow_auto_reconnect and not force:
                return self._trip_breaker(
                    req,
                    "Profile is observe-only; manual reconnection required",
                    notify=True,
                )

            # Let native vendor reconnect settle before initiating a new SAML transaction.
            if rep.verdict == "recovering":
                deadline = self.monotonic_fn() + native_settle_s
                while self.monotonic_fn() < deadline:
                    self.sleep_fn(1.0)
                    rep = self.probe(req)
                    if rep.verdict in ("ready", "degraded", "paused", "error"):
                        return rep
                    if rep.verdict == "disconnected":
                        break
                if rep.verdict == "recovering":
                    return rep

            # If a SAML transaction is already in flight, wait on it — NEVER spawn a second one.
            if rep.verdict == "waiting_for_identity":
                return self._await_identity(req, auth_timeout_s)

            # Active-user focus-theft guard: defer while actively typing unless forced.
            if defer_while_active_s > 0 and not force:
                idle_s = self.idle_fn()
                if idle_s is not None and idle_s < defer_while_active_s:
                    rep.detail = (
                        f"Deferred reconnect to avoid browser focus theft "
                        f"(user active {idle_s:.1f}s ago < {defer_while_active_s:.0f}s threshold)"
                    )
                    return rep

            if force:
                self.reset_breaker(req.name)

            adapter = self.adapters[req.provider]
            state = self.store.load()
            self.store.record_event(
                state,
                "connect_requested",
                req.name,
                f"screen_locked={self.lock_screen_fn()} idle_s={self.idle_fn()}",
            )
            self.store.save(state)

            res = adapter.request_connect(req.profile_name)
            if not res.get("ok"):
                return self._trip_breaker(
                    req, f"Native CLI connect rejected: {res.get('error')}", notify=True
                )

            return self._await_identity(req, auth_timeout_s)
        finally:
            self.store.release_lock(lock_fh)

    def _await_identity(self, req: ProfileRequirement, timeout_s: float) -> ProbeReport:
        deadline = self.monotonic_fn() + max(0.0, timeout_s)
        last_status = "WaitingForIdentity"
        while True:
            rep = self.probe(req)
            last_status = rep.vendor_status
            if rep.verdict in ("ready", "degraded"):
                state = self.store.load()
                self.store.record_event(
                    state, "connect_succeeded", req.name, f"verdict={rep.verdict}"
                )
                self.store.save(state)
                return rep
            if rep.vendor_status in ("NotConnected", "Disconnected", "Error", "Unavailable"):
                break
            if self.monotonic_fn() >= deadline:
                break
            self.sleep_fn(1.0)

        locked = self.lock_screen_fn()
        reason = (
            f"Auth did not complete within {timeout_s:.0f}s (last={last_status}, "
            f"screen_locked={locked}); likely IdP login/MFA or lock-screen prompt required"
        )
        return self._trip_breaker(req, reason, notify=True)

    def _trip_breaker(
        self, req: ProfileRequirement, reason: str, *, notify: bool
    ) -> ProbeReport:
        state = self.store.load()
        pstate = state["profiles"].setdefault(req.name, {})
        if not isinstance(pstate, dict):
            pstate = {}
            state["profiles"][req.name] = pstate
        already_notified = bool(pstate.get("notified_incident", False))
        pstate["breaker_open"] = True
        pstate["breaker_reason"] = reason
        pstate["tripped_at"] = self.now_fn().isoformat()
        if notify and not already_notified:
            key = f"vpn:needs-person:{slugify_profile(req.name) or 'profile'}"
            self.notify_fn(
                f"VPN sign-in needed: {req.profile_name}",
                "Automatic SAML reconnect paused (MFA/login required). "
                "Reconnect once in AWS VPN Client (or run `lop vpn reset-breaker`) to resume.",
                key,
            )
            pstate["notified_incident"] = True
        self.store.record_event(state, "breaker_tripped", req.name, reason)
        self.store.save(state)

        rep = self.probe(req)
        rep.verdict = "needs_person"
        rep.breaker_open = True
        rep.breaker_reason = reason
        rep.detail = reason
        return rep

    def check_pre_expiry_warning(self, req: ProfileRequirement, rep: ProbeReport) -> bool:
        """Send a proactive pre-expiry alert AT MOST ONCE per ``(profile, connected_since)``."""
        if (
            rep.verdict != "ready"
            or rep.remaining_s is None
            or not rep.connected_since
            or rep.remaining_s > req.warn_before_expiry_minutes * 60.0
        ):
            return False

        state = self.store.load()
        pstate = state["profiles"].setdefault(req.name, {})
        if not isinstance(pstate, dict):
            pstate = {}
            state["profiles"][req.name] = pstate
        if pstate.get("warned_expiry_since") == rep.connected_since:
            return False

        mins_left = max(0, int(rep.remaining_s // 60))
        key = f"vpn:expiring:{slugify_profile(req.name) or 'profile'}"
        self.notify_fn(
            f"VPN expiring soon: {req.profile_name}",
            f"~{mins_left}m left before server session cap (~{req.session_timeout_hours:.0f}h).",
            key,
        )
        pstate["warned_expiry_since"] = rep.connected_since
        self.store.record_event(
            state,
            "expiry_warned",
            req.name,
            f"connected_since={rep.connected_since} remaining_m={mins_left}",
        )
        self.store.save(state)
        return True

    def set_paused(self, name: str, paused: bool) -> None:
        state = self.store.load()
        pstate = state["profiles"].setdefault(name, {})
        if not isinstance(pstate, dict):
            pstate = {}
            state["profiles"][name] = pstate
        pstate["paused"] = paused
        self.store.record_event(
            state, "paused" if paused else "resumed", name, f"paused={paused}"
        )
        self.store.save(state)

    def reset_breaker(self, name: str) -> None:
        state = self.store.load()
        pstate = state["profiles"].setdefault(name, {})
        if not isinstance(pstate, dict):
            pstate = {}
            state["profiles"][name] = pstate
        pstate["breaker_open"] = False
        pstate["breaker_reason"] = None
        pstate["notified_incident"] = False
        self.store.record_event(state, "breaker_reset", name, "operator reset")
        self.store.save(state)


def build_coordinator(config_dir: Path | str) -> VpnCoordinator:
    """Construct the standard :class:`VpnCoordinator` for ``config_dir``."""
    return VpnCoordinator(
        store=StateStore(config_dir),
        adapters={
            "aws-vpn-client": AwsVpnClientAdapter(),
            "tailscale": TailscaleAdapter(),
        },
    )
