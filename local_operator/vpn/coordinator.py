"""VPN connection-readiness coordinator with circuit breaker and DNS/route verification.

SAFETY INVARIANTS:
- Per-user host-wide vendor transaction lock prevents concurrent reconnect
  storms across CLI/daemon and across distinct config roots.
- Serialized ``state.lock`` mutations (``StateStore.update``) prevent
  ``set_paused``/``reset_breaker`` and ``ensure`` from clobbering each other.
- Re-checks fresh control and vendor state before ``request_connect`` or a
  native-recovery timeout; never issues a command to interrupt native recovery.
- Never tears down ``degraded`` or ``paused`` tunnels.
- Never spawns a second SAML transaction when ``WaitingForIdentity`` is already
  in flight.
- Active-user focus deferral (``HIDIdleTime < defer_while_active_s``) prevents
  stealing browser focus while the operator is actively typing, unless forced.
- Persistent ``NeedsPerson`` circuit breaker survives daemon restarts and
  auto-clears once a manual ``Connected`` state is observed.
- Honest readiness: when zero route/DNS/canary probes are configured, reports
  ``connected_unverified`` instead of claiming routes and DNS were verified.
- Concurrent DNS shadowing is reported ONLY when direct VPC DNS probe succeeds
  AND the expected DNS server is absent from both ``scutil --dns`` primary
  resolvers and scoped ``/etc/resolver/*`` entries.
- Alert copy is localized via ``wire.vpn`` in-process (deferred namespace).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from local_operator.i18n.keys import wire_vpn as _vpn_keys
from local_operator.i18n.text import tr
from local_operator.vpn.probes import (
    get_hid_idle_seconds,
    get_scoped_etc_resolvers,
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

_t = tr("wire.vpn")

CONNECTED_VERDICTS = frozenset({"ready", "connected_unverified"})
_NATIVE_RECOVERY = frozenset({"Connecting", "Reconnecting"})
# About four normal 30s supervisor polls. Five observed successful reconnect
# requests took 8.18s median / 27.99s max; those are not native recovery samples.
# This is a conservative manual-action cutoff, not permission to reset a tunnel.
_NATIVE_RECOVERY_LIMIT = dt.timedelta(seconds=120)
_NATIVE_STALL_REASON = "AWS VPN Client recovery stalled; reconnect manually in AWS VPN Client"


@dataclasses.dataclass
class ProbeReport:
    """Multi-layer readiness verdict for one configured VPN profile."""

    requirement: str
    profile_name: str
    provider: str
    # ready | connected_unverified | degraded | recovering | waiting_for_identity |
    # disconnected | needs_person | paused | error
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
        scoped_resolvers_fn: Callable[[], list[str]] = get_scoped_etc_resolvers,
        routes_fn: Callable[[], list[tuple[str, str]]] = get_utun_routes,
        dns_probe_fn: Callable[[str, str], bool] = probe_dns_server,
        canary_fn: Callable[[str, int, str | None], tuple[bool, str]] = probe_tcp_tls_canary,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc),
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.adapters = adapters
        self.notify_fn = notify_fn
        self.idle_fn = idle_fn
        self.lock_screen_fn = lock_screen_fn
        self.resolvers_fn = resolvers_fn
        self.scoped_resolvers_fn = scoped_resolvers_fn
        self.routes_fn = routes_fn
        self.dns_probe_fn = dns_probe_fn
        self.canary_fn = canary_fn
        self.sleep_fn = sleep_fn
        self.now_fn = now_fn
        self.monotonic_fn = monotonic_fn

    def probe(self, req: ProfileRequirement) -> ProbeReport:
        """Inspect readiness, clearing stale recovery or breaker state on sight of recovery."""
        return self._observe(req)

    @staticmethod
    def _profile_state(data: dict[str, Any], name: str) -> dict[str, Any]:
        entry = data["profiles"].get(name)
        return entry if isinstance(entry, dict) else {}

    @staticmethod
    def _clear_breaker(pstate: dict[str, Any]) -> None:
        pstate.update(breaker_open=False, breaker_reason=None, notified_incident=False)
        pstate.pop("breaker_episode", None)
        pstate.pop("native_recovery_since", None)

    def _reconcile_observation(
        self,
        req: ProfileRequirement,
        data: dict[str, Any],
        pstate: dict[str, Any],
        status: str,
        *,
        track_recovery: bool,
    ) -> tuple[bool, bool]:
        """Under state.lock, reconcile profile state; return (changed, native_expired)."""
        if status == "Connected" and pstate.get("breaker_open"):
            self._clear_breaker(pstate)
            self.store.record_event(data, "breaker_cleared", req.name, "Observed Connected state")
            return True, False
        if status not in _NATIVE_RECOVERY or pstate.get("paused"):
            had_recovery = "native_recovery_since" in pstate
            pstate.pop("native_recovery_since", None)
            return had_recovery, False
        if not track_recovery or pstate.get("breaker_open"):
            return False, False

        # A local wall timestamp survives daemon/generation restarts. Never age
        # the phase from vendor metadata; malformed/future state (including a
        # clock rollback past the start) gets a fresh conservative window.
        now = self.now_fn()
        started = parse_iso_timestamp(pstate.get("native_recovery_since"))
        if started is None or started.tzinfo is None or started > now:
            pstate["native_recovery_since"] = now.isoformat()
            return True, False
        return False, now - started >= _NATIVE_RECOVERY_LIMIT

    def _observe(
        self,
        req: ProfileRequirement,
        *,
        track_recovery: bool = False,
        trip_reason: str | None = None,
        require_native_stall: bool = False,
    ) -> ProbeReport:
        """Observe once, rechecking once more only at the native-recovery cutoff."""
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

        # Do not hold state.lock during the vendor query: a pause or reset can
        # commit while it runs. Reconcile from current state after it returns.
        obs = adapter.observe(req.profile_name)
        status = str(obs.get("status", "Unknown"))
        if not track_recovery and trip_reason is None:
            pstate = self._profile_state(self.store.load(), req.name)
            if not (
                (status == "Connected" and pstate.get("breaker_open"))
                or (status not in _NATIVE_RECOVERY and "native_recovery_since" in pstate)
            ):
                return self._report_from_observation(req, obs, pstate)

        episode = None
        with self.store.state_lock():
            data = self.store.load()
            pstate = self._profile_state(data, req.name)
            changed, native_expired = self._reconcile_observation(
                req, data, pstate, status, track_recovery=track_recovery
            )
            if (
                trip_reason is not None
                and status != "Connected"
                and not pstate.get("paused")
                and not pstate.get("breaker_open")
                and (native_expired if require_native_stall else status not in _NATIVE_RECOVERY)
            ):
                # Claim the alert once with the breaker. Use an opaque incident
                # ID rather than wall time, which can repeat after reset/rollback.
                episode = uuid.uuid4().hex
                pstate.update(
                    breaker_open=True,
                    breaker_reason=trip_reason,
                    tripped_at=self.now_fn().isoformat(),
                    breaker_episode=episode,
                    notified_incident=True,
                )
                self.store.record_event(data, "breaker_tripped", req.name, trip_reason)
                changed = True
            if changed:
                data["profiles"][req.name] = pstate
                self.store.save(data)

        if native_expired and trip_reason is None:
            # A second fresh vendor observation and a still-expired phase are
            # both required: manual recovery, pause or reset can win this race.
            return self._observe(
                req,
                track_recovery=True,
                trip_reason=_NATIVE_STALL_REASON,
                require_native_stall=True,
            )
        if episode is not None:
            key = f"vpn:needs-person:{slugify_profile(req.name) or 'profile'}"
            title = _t(_vpn_keys.alert_needs_person_title(profile=req.profile_name))
            body = _t(_vpn_keys.alert_needs_person_body())
            self._notify(title, body, key, episode=episode)
        return self._report_from_observation(req, obs, pstate)

    def _report_from_observation(
        self, req: ProfileRequirement, obs: dict[str, Any], pstate: dict[str, Any]
    ) -> ProbeReport:
        vstatus = str(obs.get("status", "Unknown"))
        breaker_open = bool(pstate.get("breaker_open"))
        raw_reason = pstate.get("breaker_reason")
        breaker_reason = raw_reason if isinstance(raw_reason, str) else None
        updated_at = obs.get("updated_at")
        warnings: list[str] = []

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

        if pstate.get("paused"):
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

        if breaker_open and vstatus != "Connected":
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="needs_person",
                vendor_status=vstatus,
                breaker_open=True,
                breaker_reason=breaker_reason,
                detail=breaker_reason or f"Automatic reconnect paused; vendor status is {vstatus}",
            )

        if vstatus in _NATIVE_RECOVERY:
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
                detail=str(obs.get("error") or f"Vendor status is {vstatus}"),
            )

        if vstatus != "Connected":
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="disconnected",
                vendor_status=vstatus,
                detail=f"Vendor status is {vstatus}",
            )

        # Connected: honestly distinguish verified tunnels from unprobed ones (M4).
        has_probes = bool(
            req.expected_cidrs or req.expected_dns_server or req.tcp_canary is not None
        )
        if not has_probes:
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="connected_unverified",
                vendor_status=vstatus,
                connected_since=updated_at if isinstance(updated_at, str) else None,
                elapsed_s=elapsed_s,
                remaining_s=remaining_s,
                warnings=warnings,
                detail="Vendor reports Connected; no route, DNS, or canary probes configured",
            )

        # Connected with probes: verify route table, direct VPC DNS, shadowing, and canary.
        routes = self.routes_fn()
        route_dests = {dest for dest, _iface in routes}
        missing_cidrs: list[str] = []
        for cidr in req.expected_cidrs:
            if not (normalize_cidr_for_netstat(cidr) & route_dests):
                missing_cidrs.append(cidr)

        sys_resolvers = self.resolvers_fn()
        scoped_resolvers = self.scoped_resolvers_fn()
        effective_resolvers = set(sys_resolvers) | set(scoped_resolvers)
        dns_direct_ok: bool | None = None
        dns_shadowed = False
        if req.expected_dns_server:
            dns_direct_ok = self.dns_probe_fn(req.expected_dns_server, req.dns_probe_host)
            # Only flag concurrent DNS shadowing when direct VPC DNS IS reachable
            # over the tunnel yet absent from both primary and scoped /etc/resolver/*
            # resolvers. Unreachable DNS is a degraded tunnel, not shadowing (M4).
            if dns_direct_ok is True and req.expected_dns_server not in effective_resolvers:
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
            "; ".join(degraded_reasons) if degraded_reasons else "Tunnel, routes, and DNS verified"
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
            rep = self._observe(req, track_recovery=True)

            # CLI retains its brief observational settle window. The supervisor
            # passes zero and lets the persisted phase span polls instead.
            if rep.verdict == "recovering":
                deadline = self.monotonic_fn() + native_settle_s
                while rep.verdict == "recovering" and self.monotonic_fn() < deadline:
                    self.sleep_fn(1.0)
                    rep = self._observe(req, track_recovery=True)
                if rep.verdict == "recovering":
                    return rep

            if rep.verdict == "needs_person":
                # Force can admit a new attempt if disconnected, not restart or
                # wait again on a vendor transaction that is still in flight.
                if (
                    not force
                    or rep.vendor_status in _NATIVE_RECOVERY
                    or rep.vendor_status in ("WaitingForIdentity", "Unavailable", "Error")
                ):
                    return rep
            elif rep.verdict not in ("disconnected", "waiting_for_identity"):
                return rep

            if not req.allow_auto_reconnect and not force:
                return self._observe(
                    req,
                    track_recovery=True,
                    trip_reason="Profile is observe-only; manual reconnection required",
                )

            # If a SAML transaction is already in flight, wait on it — NEVER spawn a second one.
            if rep.verdict == "waiting_for_identity":
                return self._await_identity(req, auth_timeout_s)

            # Run host posture queries BEFORE acquiring the state serialization lock
            # (B2a) so any concurrent set_paused arriving during idle_fn/lock_screen_fn
            # commits first and blocks request_connect below.
            idle_now = self.idle_fn()
            if (
                not force
                and defer_while_active_s > 0
                and idle_now is not None
                and idle_now < defer_while_active_s
            ):
                rep.detail = (
                    f"Deferred reconnect to avoid browser focus theft "
                    f"(user active {idle_now:.1f}s ago < {defer_while_active_s:.0f}s threshold)"
                )
                return rep
            locked_now = self.lock_screen_fn()

            adapter = self.adapters[req.provider]
            early_obs: dict[str, Any] | None = None
            connect_res: dict[str, Any] | None = None

            # Serialize final control-state admission (paused, breaker_open), live
            # vendor observe check, connect_requested audit write, and request_connect
            # under state.lock, then release state.lock BEFORE _await_identity waits (B2a).
            with self.store.state_lock():
                data = self.store.load()
                pstate = self._profile_state(data, req.name)
                if pstate.get("paused") or (pstate.get("breaker_open") and not force):
                    early_obs = {"status": rep.vendor_status}
                else:
                    obs = adapter.observe(req.profile_name)
                    status = str(obs.get("status", "Unknown"))
                    # The preceding disconnected observation ended any native
                    # phase. If one just began, record it but don't connect.
                    changed, _ = self._reconcile_observation(
                        req, data, pstate, status, track_recovery=True
                    )
                    if status in _NATIVE_RECOVERY or status in (
                        "Connected",
                        "WaitingForIdentity",
                        "Unavailable",
                        "Error",
                    ):
                        early_obs = obs
                    else:
                        if pstate.get("breaker_open"):  # only an explicit force gets here
                            self._clear_breaker(pstate)
                            self.store.record_event(data, "breaker_reset", req.name, "Manual reset")
                        self.store.record_event(
                            data,
                            "connect_requested",
                            req.name,
                            f"screen_locked={locked_now} idle_s={idle_now}",
                        )
                        changed = True
                    if changed:
                        data["profiles"][req.name] = pstate
                        self.store.save(data)
                    if early_obs is None:
                        connect_res = adapter.request_connect(req.profile_name)

            if early_obs is not None:
                rep = self._report_from_observation(req, early_obs, pstate)
                if rep.verdict == "waiting_for_identity":
                    return self._await_identity(req, auth_timeout_s)
                return rep

            if not (connect_res or {}).get("ok"):
                err_msg = str((connect_res or {}).get("error") or "Native CLI connect rejected")
                return self._observe(req, track_recovery=True, trip_reason=err_msg)

            return self._await_identity(req, auth_timeout_s)
        finally:
            self.store.release_lock(lock_fh)

    def _await_identity(self, req: ProfileRequirement, timeout_s: float) -> ProbeReport:
        deadline = self.monotonic_fn() + max(0.0, timeout_s)
        last_status = "WaitingForIdentity"
        while True:
            rep = self._observe(req, track_recovery=True)
            last_status = rep.vendor_status
            if rep.verdict in ("paused", "needs_person"):
                return rep
            if rep.verdict in ("ready", "connected_unverified", "degraded"):
                self.store.update(
                    lambda data, verdict=rep.verdict: self.store.record_event(
                        data, "connect_succeeded", req.name, f"verdict={verdict}"
                    )
                )
                return rep
            if rep.vendor_status in ("NotConnected", "Disconnected", "Error", "Unavailable"):
                break
            if self.monotonic_fn() >= deadline:
                # Identity may have advanced to native recovery. That phase
                # has its own ceiling; do not call it an auth timeout.
                if rep.verdict == "recovering":
                    return rep
                break
            self.sleep_fn(1.0)

        locked = self.lock_screen_fn()
        reason = (
            f"Auth did not complete within {timeout_s:.0f}s (last={last_status}, "
            f"screen_locked={locked}); likely IdP login/MFA or lock-screen prompt required"
        )
        return self._observe(req, track_recovery=True, trip_reason=reason)

    def _notify(self, title: str, body: str, key: str, *, episode: str = "") -> bool:
        # Injected notifiers use the established three-argument callback contract.
        if self.notify_fn is not None:
            return self.notify_fn(title, body, key)
        return notify_vpn_incident(self.store.config_dir, title, body, key, episode=episode)

    def check_pre_expiry_warning(self, req: ProfileRequirement, rep: ProbeReport) -> bool:
        """Send a proactive pre-expiry alert AT MOST ONCE per ``(profile, connected_since)``."""
        if (
            rep.verdict not in CONNECTED_VERDICTS
            or rep.remaining_s is None
            or not rep.connected_since
            or rep.remaining_s > req.warn_before_expiry_minutes * 60.0
        ):
            return False

        mins_left = max(0, int(rep.remaining_s // 60))
        connected_since = rep.connected_since

        def _claim_warning(data: dict[str, Any]) -> bool:
            pstate = data["profiles"].setdefault(req.name, {})
            if not isinstance(pstate, dict):
                pstate = {}
                data["profiles"][req.name] = pstate
            if pstate.get("warned_expiry_since") == connected_since:
                return False
            pstate["warned_expiry_since"] = connected_since
            self.store.record_event(
                data,
                "expiry_warned",
                req.name,
                f"connected_since={connected_since} remaining_m={mins_left}",
            )
            return True

        if not self.store.update(_claim_warning):
            return False

        key = f"vpn:expiring:{slugify_profile(req.name) or 'profile'}"
        title = _t(_vpn_keys.alert_expiring_title(profile=req.profile_name))
        body = _t(_vpn_keys.alert_expiring_body(minutes=str(mins_left)))
        self._notify(title, body, key)
        return True

    def set_paused(self, name: str, paused: bool) -> None:
        def _mutate(data: dict[str, Any]) -> None:
            pstate = data["profiles"].setdefault(name, {})
            if not isinstance(pstate, dict):
                pstate = {}
                data["profiles"][name] = pstate
            pstate["paused"] = paused
            if paused:
                pstate.pop("native_recovery_since", None)
            self.store.record_event(
                data, "paused" if paused else "resumed", name, f"paused={paused}"
            )

        self.store.update(_mutate)

    def reset_breaker(self, name: str) -> None:
        def _mutate(data: dict[str, Any]) -> None:
            pstate = data["profiles"].setdefault(name, {})
            if not isinstance(pstate, dict):
                pstate = {}
                data["profiles"][name] = pstate
            self._clear_breaker(pstate)
            self.store.record_event(data, "breaker_reset", name, "operator reset")

        self.store.update(_mutate)


def build_coordinator(
    config_dir: Path | str,
    *,
    transaction_lock_path: Path | str | None = None,
) -> VpnCoordinator:
    """Construct the standard :class:`VpnCoordinator` for ``config_dir``."""
    return VpnCoordinator(
        store=StateStore(config_dir, transaction_lock_path=transaction_lock_path),
        adapters={
            "aws-vpn-client": AwsVpnClientAdapter(),
            "tailscale": TailscaleAdapter(),
        },
    )
