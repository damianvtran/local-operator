"""VPN connection-readiness coordinator with circuit breaker and DNS/route verification.

SAFETY INVARIANTS:
- Per-user host-wide vendor transaction lock prevents concurrent reconnect
  storms across CLI/daemon and across distinct config roots.
- Serialized ``state.lock`` mutations (``StateStore.update``) prevent
  ``set_paused``/``reset_breaker`` and ``ensure`` from clobbering each other.
- Re-checks fresh control and vendor state before ``request_connect`` or a
  native-recovery timeout. It never interrupts native recovery, with one
  bounded exception: once a native-only (``native_timeout``) breaker has stayed
  open for ``_NATIVE_STALL_CYCLE_GRACE_S`` of awake time and AWS VPN Client
  still reports ``Connecting``/``Reconnecting``, the supervisor's coordinator
  issues ONE guarded ``disconnect`` per incident (never while paused or
  observe-only, under the transaction lock and ``state.lock``, after
  re-reading control and vendor state; an unreadable re-read or an adapter
  refusal sends nothing and keeps the cycle for a later poll). The confirmed
  disconnect then releases into the normal focus-guarded, sibling-serialized
  connect path. Stalls that recovered on their own after the
  breaker tripped did so in 32-289s, but half of the stalls never recovered
  without a person (up to ~4h), and a manual disconnect fixed them (see
  ``_NATIVE_STALL_CYCLE_GRACE_S``).
- Never tears down ``degraded`` or ``paused`` tunnels.
- Never spawns a second SAML transaction when ``WaitingForIdentity`` is already
  in flight.
- A ``WaitingForIdentity`` this ``ensure()`` call did not request is cancelled
  before its breaker only when it is provably unattended at the auth timeout
  (see ``_unattended_signin``): the attempt is older than the host's last wake
  (``kern.waketime``), so a system sleep suspended it and its browser hand-off
  may never have run, or there has been no keyboard or mouse input since
  ``_UNATTENDED_SIGNIN_INPUT_LEAD_S`` before it began, so nobody started it and
  nobody is completing it. It is cancelled once (same guarded
  ``cancel_waiting_for_identity`` path) and the normal reconnect runs once; a
  second timeout trips the breaker and alerts. Missing or unreadable evidence
  keeps the breaker at the first timeout.
- A held native-stall breaker that meets a client-started ``WaitingForIdentity``
  keeps its alert held and its one automatic recovery while that sign-in is
  inside the auth timeout (measured from when it began). After it, a provably
  unattended sign-in is cancelled once and the normal reconnect runs; that is
  the incident's one automatic recovery (no stall cycle or second cancel
  follows). Otherwise the breaker becomes an identity breaker and the held
  alert is released, as before (see ``_resolve_held_signin``).
- Active-user focus deferral (``HIDIdleTime < defer_while_active_s``) prevents
  stealing browser focus while the operator is actively typing, unless forced.
  It is bounded per continuous episode (see ``_FOCUS_DEFER_CAP_S``) so constant
  activity cannot keep a dropped profile down indefinitely.
- Persistent ``NeedsPerson`` breakers clear on fresh ``Connected``. A
  native-only stall can also clear on a confirmed disconnect, and a lock-screen
  auth timeout allows one post-unlock retry once the vendor confirms disconnect.
- A native-only breaker that may still be fixed by the automatic cycle holds
  its alert until there is definite evidence the cycle failed (the vendor is
  back in ``Connecting``/``Reconnecting``, or the disconnect failed) or it
  cannot run (paused, observe-only, no adapter support). Unreadable statuses
  are never that evidence; they hold for at most
  ``_NATIVE_STALL_UNREADABLE_LIMIT_S``. Only the supervisor loop's coordinator
  (``supervised``) holds and cycles; one-shot callers alert at the trip, and
  every other cause alerts when it trips.
- Sibling-profile busy deferral prevents concurrent connect attempts while
  another profile on the same provider is establishing a connection.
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
import math
import re
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from local_operator.i18n.keys import wire_vpn as _vpn_keys
from local_operator.i18n.text import tr
from local_operator.vpn.probes import (
    get_hid_idle_seconds,
    get_last_wake_time,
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
# AWS VPN Client serializes connection establishment across all profiles on a
# single SAML callback port (35001). While any sibling profile is in one of
# these vendor states, requesting connect on another profile fails with
# ConnectionInProgress or SamlCallbackPortUnavailable.
_IN_PROGRESS_VENDOR_STATUSES = _NATIVE_RECOVERY | {"WaitingForIdentity"}
# Controlled static deferral message (B1): never include another profile's name
# or raw vendor text in ProbeReport.detail, breaker_reason, logs, or state.json.
_PEER_CONNECT_DEFER_DETAIL = (
    "Deferred reconnect while another VPN profile is establishing a connection"
)
_UNKNOWN_IDLE_DEFER_DETAIL = (
    "Deferred reconnect to avoid browser focus theft (unable to read macOS idle time)"
)
_CANCELLED_ORPHAN_IDENTITY_DETAIL = (
    "Cancelled orphaned WaitingForIdentity after failed CLI connect; retrying automatically"
)
# Report detail for the one cancel of a sign-in that a system sleep suspended.
# Incident 2026-12-16 (AWS VPN Client 6.3.3): the client's own reconnect reached
# WaitingForIdentity at 16:37:30 inside a brief maintenance wake and the Mac
# slept again ~3s later (kern.sleeptime 16:37:33), so the browser hand-off never
# ran. After the real wake (kern.waketime 16:39:03) the attempt sat through the
# whole 35s auth wait, tripped a permanent identity breaker with a
# high-priority alert, and held the single sign-in slot until the 180s cancel,
# so the sibling profile's connect was not requested until 16:43:19. A plain
# retry then signed in with no interaction in 4.1s (sibling: 8.3s): no person
# was needed at any point.
_CANCELLED_ASLEEP_IDENTITY_DETAIL = (
    "Cancelled WaitingForIdentity left over from before the last system wake; "
    "retrying automatically"
)
# Report detail for the one cancel of a sign-in that nobody was at the Mac for.
# Incident 2026-12-17 (lop 0.127.4, AWS VPN Client 6.3.3): the tunnel timed out
# at 07:34:17, the client sat in Reconnecting, and the native-stall breaker
# tripped at 07:36:42 with its alert held and one automatic cycle pending. At
# 07:39:55, 14s before the poll that would have cycled it, the client started a
# fresh sign-in by itself (WaitingForIdentity) whose browser hand-off never
# completed. That poll turned the breaker into an identity breaker and released
# a high-priority "reconnect manually" alert, discarding the cycle. Nobody was
# there: keyboard/mouse idle was 23,595s and the Mac had not slept since the
# day before, so the wake rule did not apply. A connect requested by keep-alive
# minutes later signed in with no interaction in 4.2s.
_CANCELLED_UNATTENDED_IDENTITY_DETAIL = (
    "Cancelled WaitingForIdentity that nobody was attending; retrying automatically"
)
# How long before a sign-in began the keyboard and mouse must already have been
# quiet for it to count as unattended (and quiet ever since). "No input since it
# began" alone is not enough: a person who clicks Connect and then approves a
# push on their phone gives the Mac no further input, and their click precedes
# the attempt's timestamp by however long the client takes to reach the sign-in
# step. AWS VPN Client daemon logs 2026-12-09..17 (30 WaitingForIdentity
# episodes): all 18 requested connects completed their sign-in within 8.3s
# (median 3.9s), and a connect that has to walk remote entries first adds 10s
# per "Server poll timeout, trying next remote entry" (the cadence in this
# incident's timeline). 60s covers a click followed by five such timeouts. A
# larger lead costs nothing in the case this rule exists for: the hung sign-in
# had 23,595s of idle.
_UNATTENDED_SIGNIN_INPUT_LEAD_S = 60.0
_DISCONNECTED = frozenset({"NotConnected", "Disconnected"})
_READ_ERRORS = frozenset({"Error", "Unavailable"})
_IDENTITY_FAILURES = _DISCONNECTED | {"WaitingForIdentity"}
_PHASE_EXITS = _IDENTITY_FAILURES | {"Connected"}
_BREAKER_SNAPSHOT_KEYS = (
    "breaker_open",
    "breaker_reason",
    "breaker_cause",
    "breaker_episode",
    "tripped_at",
    "notified_incident",
    "lock_screen_retry_used",
    "native_recovery_since",
    "identity_pending_reason",
    "identity_pending_locked",
    "transient_connect_failures",
    "connect_failed_before_identity",
    "stale_identity_retry_used",
    "stale_identity_cancelled_episode",
    "identity_breaker_since",
    "native_stall_alert_pending",
    "native_stall_cycled_episode",
)
_UNSET = object()
# About four normal 30s supervisor polls. Five observed successful reconnect
# requests took 8.18s median / 27.99s max; those are not native recovery samples.
# This is a conservative manual-action cutoff, not permission to reset a tunnel.
_NATIVE_RECOVERY_LIMIT = dt.timedelta(seconds=120)
_NATIVE_STALL_REASON = "AWS VPN Client recovery stalled; reconnect manually in AWS VPN Client"
# Automatic cycle of a stalled native reconnect. Measured from the supervisor's
# service.log and state.json (2026-12-03..11): 10 native-stall breaker trips.
# 5 recovered on their own after the trip (32s, 35s, 65s, 100s, 289s; median
# 65s). The other 5 stayed down until a person acted: 176s (manual), ~400s,
# 10928s, 14800s and 15134s. On 2026-12-11 one `aws-vpn-client disconnect`
# during `Reconnecting` reached NotConnected within 10s, and the normal connect
# path was Connected ~30s later without an SSO prompt. 180s covers 4 of the 5
# self-recoveries; the 289s outlier would be cycled ~110s early, costing about
# one 30s reconnect, while a grace above it would add minutes to every stall
# that never recovers (the shortest of those was already 176s). Timed with
# ``monotonic_fn`` from the first time this coordinator sees the open breaker,
# so system sleep never counts. The native timer that trips the breaker is
# wall-clock and persisted (it survives restarts and counts sleep); this grace
# is in memory, so a supervisor restart re-arms a full grace (never an early
# cycle) and the persisted ``native_stall_cycled_episode`` marker keeps the
# cycle to once per incident across restarts. Because the grace is in memory,
# only a ``supervised`` coordinator (the supervisor loop's, reused across polls)
# holds the alert and cycles; one-shot CLI ``ensure`` runs alert at the trip.
_NATIVE_STALL_CYCLE_GRACE_S = 180.0
# Bounded wait for the vendor to leave native recovery after the disconnect.
# Observed: NotConnected within 10s (2026-12-11); single-profile client.down ~1s
# and concurrent split-tunnel teardown ~9s (see _TRANSIENT_CONNECT_ERRORS).
_NATIVE_STALL_CYCLE_SETTLE_S = 20.0
NATIVE_STALL_CYCLE_PENDING_REASON = (
    "AWS VPN Client recovery stalled; cycling the connection once automatically "
    "if it stays stuck"
)
_NATIVE_STALL_CYCLE_FAILED_REASON = (
    "AWS VPN Client recovery stalled and one automatic cycle did not recover it; "
    "reconnect manually in AWS VPN Client"
)
# One-off prefix on the report of the poll that cycled the connection. It is a
# fixed string, so the supervisor's log dedup strips it like a focus escalation
# and keeps categorising the underlying outcome (logged once, never re-logged).
_NATIVE_STALL_CYCLED_NOTE = (
    "Cycled stalled AWS VPN Client recovery once (disconnect, then reconnect)"
)
# Measured macOS incident (2026-12-07): an abandoned or orphaned WaitingForIdentity
# holds AWS VPN Client's single connection-establishment slot (port 35001) for 7+
# minutes, starving sibling profiles. 180s exceeds normal interactive MFA/SSO logins
# while still unblocking sibling profiles promptly once a breaker is open.
_STALE_IDENTITY_CANCEL_AFTER = dt.timedelta(seconds=180)
# CLI connect failures that can leave aws-client-vpn-daemon stranded in
# WaitingForIdentity without a callback listener (e.g. exit error 268435456 or CLI
# timeout while the daemon kept the attempt half-open).
_CLI_CONNECT_ORPHAN_ERRORS = frozenset({"cli_failed", "cli_timeout"})
# Measured macOS AWS VPN Client 6.3.3 teardown and port-contention timings:
# single-profile client.down ~1s; concurrent split-tunnel client.down plus
# surviving-profile client.up DNS handoff ~9s; concurrent SAML callback port
# contention ~34s. With the 30s supervisor poll interval, 3 consecutive attempts
# (initial + 2 retries across ~60s) absorb teardown/port races and localized or
# unknown transient CLI errors while still tripping the breaker on persistent errors.
_TRANSIENT_CONNECT_ERRORS = frozenset(
    {
        "ProfileAlreadyConnected",
        "ConnectionInProgress",
        "SamlCallbackPortUnavailable",
        "cli_timeout",
        "cli_failed",
    }
)
_TRANSIENT_CONNECT_RETRY_LIMIT = 3
# Bounded focus deferral. The idle threshold alone has no upper bound: a user who
# never pauses for ``defer_while_active_s`` keeps a dropped profile down
# indefinitely. With the old 20s default (supervisor service.log, 2026-12-01..11):
# 68 focus-deferral transitions (logged idle median 0.1s, max 18.6s, 12/68 >= 3s);
# the 21 deferral episodes that ended in a reconnect lasted median 282s, 9 > 5 min,
# 6 > 10 min, max 3051s (~51 min), each ending only when the user happened to pause.
# The ladder trades at most one bounded focus interruption for a bounded outage:
# - by default a 3s reading or thinking pause suffices from the first poll;
# - after 120s (four 30s polls) longer configured thresholds relax to that same 3s;
# - after 300s, reconnect regardless of activity (or of an unreadable idle time).
# Episodes are timed with ``monotonic_fn`` (``mach_absolute_time`` on macOS), so
# system sleep never counts toward the cap. The tracker lives in memory on the
# coordinator: the supervisor reuses one coordinator across polls, while one-shot
# CLI ``ensure`` runs start a fresh episode and therefore never escalate.
_FOCUS_DEFER_MICRO_PAUSE_AFTER_S = 120.0
_FOCUS_DEFER_MICRO_PAUSE_S = 3.0
_FOCUS_DEFER_CAP_S = 300.0
# Longest continuous run of unreadable statuses (``Error``/``Unavailable``/
# ``Unknown`` or an unexpected vendor state) a held native-stall alert waits
# through while the automation needs a definite read to act: the locked re-check
# before the disconnect, the adapter's own guard read, and every read after the
# cycle until the reconnect starts. A failed read proves neither recovery nor
# failure. Measured from the supervisor's service.log (2026-12-01..11, 7680
# lines): one unreadable poll ("CLI timed out"), followed by Connected on the
# next poll ~37s later. Any readable status ends the run. A readable profile
# waits at most the 300s focus cap for its post-cycle reconnect, so a client
# still unreadable after that plus two 30s polls cannot be finished
# automatically (connect needs a confirmed NotConnected): alert once. Timed with
# ``monotonic_fn`` in memory, like the grace; a restart starts a fresh run.
_NATIVE_STALL_UNREADABLE_LIMIT_S = _FOCUS_DEFER_CAP_S + 60.0
# Escalation details are prefixed onto the post-connect report detail as
# ``"<escalation>; <detail>"``. Both formats below are controlled English strings
# whose single parenthesised group closes the prefix, so the supervisor's log
# dedup can strip it and keep categorising the underlying detail.
_FOCUS_ESCALATION_PREFIX_RE = re.compile(r"^Reconnecting (?:after|on) [^()]*\([^()]*\)(?:; |$)")


def strip_focus_escalation(detail: str) -> str:
    """Return ``detail`` without a leading bounded-focus-deferral escalation note."""
    return _FOCUS_ESCALATION_PREFIX_RE.sub("", detail or "", count=1)


def strip_native_stall_cycle_note(detail: str) -> str:
    """Return ``detail`` without the one-off automatic native-stall cycle note."""
    detail = detail or ""
    if detail == _NATIVE_STALL_CYCLED_NOTE:
        return ""
    return detail.removeprefix(f"{_NATIVE_STALL_CYCLED_NOTE}; ")


class _BreakerCause(StrEnum):
    # Only NATIVE_TIMEOUT and a single post-unlock retry of IDENTITY_LOCKED
    # admit an automatic retry. Missing causes in older entries fail closed,
    # independently of the breaker reason's display text.
    NATIVE_TIMEOUT = "native_timeout"
    IDENTITY = "identity"
    IDENTITY_LOCKED = "identity_locked"
    CONNECT_REJECTED = "connect_rejected"
    MANUAL_REQUIRED = "manual_required"


@dataclasses.dataclass(frozen=True)
class _IdentityCutoff:
    observed: tuple[Any, ...]
    reason: str
    elapsed: bool
    screen_locked: bool | None = None


@dataclasses.dataclass(frozen=True)
class _ConnectRejection:
    observed: tuple[Any, ...]
    error_code: str
    error_message: str


@dataclasses.dataclass
class _FocusGate:
    """Per-``ensure()`` focus-deferral outcome, applied by ``ensure`` afterwards.

    ``keep_episode`` is the only way an episode survives a call: every path that
    does not explicitly keep it (Connected/recovering, idle user, threshold 0,
    ``force``, a requested connect) ends it, so a stale start time can never
    make a later, unrelated drop escalate early and steal focus.
    """

    keep_episode: bool = False
    escalation: str | None = None
    escalation_kind: str | None = None
    deferred_s: float = 0.0
    admitted: bool = False


@dataclasses.dataclass
class _NativeCycle:
    """Per-``ensure()`` record of whether this call cycled a stalled native reconnect.

    ``ensure`` prefixes the final report with ``_NATIVE_STALL_CYCLED_NOTE`` so
    the one poll that disconnected the tunnel says why.
    """

    attempted: bool = False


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
        last_wake_fn: Callable[[], dt.datetime | None] = get_last_wake_time,
        resolvers_fn: Callable[[], list[str]] = get_scutil_primary_resolvers,
        scoped_resolvers_fn: Callable[[], list[str]] = get_scoped_etc_resolvers,
        routes_fn: Callable[[], list[tuple[str, str]]] = get_utun_routes,
        dns_probe_fn: Callable[[str, str], bool] = probe_dns_server,
        canary_fn: Callable[[str, int, str | None], tuple[bool, str]] = probe_tcp_tls_canary,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc),
        monotonic_fn: Callable[[], float] = time.monotonic,
        defer_on_unknown_idle: bool | None = None,
        supervised: bool = False,
    ) -> None:
        self.store = store
        # True only for the supervisor loop's long-lived coordinator (see
        # service.run_service). The native-stall grace and unreadable bound are
        # in memory, so only it may hold a native-stall alert and cycle.
        self.supervised = supervised
        self.adapters = adapters
        self.notify_fn = notify_fn
        self.idle_fn = idle_fn
        self.lock_screen_fn = lock_screen_fn
        # When the host last woke from sleep, or None when unknown (off macOS,
        # probe failure). Only _unattended_evidence reads it.
        self.last_wake_fn = last_wake_fn
        self.resolvers_fn = resolvers_fn
        self.scoped_resolvers_fn = scoped_resolvers_fn
        self.routes_fn = routes_fn
        self.dns_probe_fn = dns_probe_fn
        self.canary_fn = canary_fn
        self.sleep_fn = sleep_fn
        self.now_fn = now_fn
        self.monotonic_fn = monotonic_fn
        self.defer_on_unknown_idle = (
            (sys.platform == "darwin" and idle_fn is get_hid_idle_seconds)
            if defer_on_unknown_idle is None
            else bool(defer_on_unknown_idle)
        )
        # Profile name -> monotonic start of its current continuous focus
        # deferral episode. In memory only (see _FOCUS_DEFER_CAP_S).
        self._focus_deferral_since: dict[str, float] = {}
        # Profile name -> (breaker episode, monotonic start) of the grace before
        # cycling a stalled native reconnect. In memory only (see
        # _NATIVE_STALL_CYCLE_GRACE_S); keyed by episode so a new breaker always
        # earns a full grace.
        self._native_stall_since: dict[str, tuple[str, float]] = {}
        # Profile name -> (breaker episode, monotonic start) of the current run
        # of unreadable reads while a held alert waits on a definite read (see
        # _NATIVE_STALL_UNREADABLE_LIMIT_S).
        self._native_stall_unsure_since: dict[str, tuple[str, float]] = {}

    def retain_profiles(self, names: Iterable[str]) -> None:
        """Drop in-memory per-profile timers for profiles no longer configured.

        The supervisor calls this every poll. A profile removed from
        ``vpn.profiles`` stops reaching ``ensure()``, so without pruning its
        focus-deferral start (or stall grace) would survive until it is added
        back and make that later, unrelated drop escalate at once.
        """
        keep = set(names)
        for tracker in (
            self._focus_deferral_since,
            self._native_stall_since,
            self._native_stall_unsure_since,
        ):
            for name in [name for name in tracker if name not in keep]:
                tracker.pop(name, None)

    def probe(self, req: ProfileRequirement) -> ProbeReport:
        """Inspect readiness, clearing stale recovery or breaker state on sight of recovery."""
        return self._observe(req)[0]

    @staticmethod
    def _profile_state(data: dict[str, Any], name: str) -> dict[str, Any]:
        entry = data["profiles"].get(name)
        return entry if isinstance(entry, dict) else {}

    @staticmethod
    def _native_only_breaker(pstate: dict[str, Any]) -> bool:
        return bool(
            pstate.get("breaker_open")
            and pstate.get("breaker_cause") == _BreakerCause.NATIVE_TIMEOUT
        )

    @staticmethod
    def _native_cycle_pending(pstate: dict[str, Any]) -> bool:
        """Return True while this native-stall episode may still be cycled once.

        ``native_stall_alert_pending`` is set only when the trip deferred its
        alert because a cycle was possible; ``native_stall_cycled_episode``
        records that the one cycle of the incident has been used (or declined).
        """
        episode = pstate.get("breaker_episode")
        return bool(
            episode
            and VpnCoordinator._native_only_breaker(pstate)
            and pstate.get("native_stall_alert_pending") == episode
            and pstate.get("native_stall_cycled_episode") != episode
            and not pstate.get("paused")
        )

    def _native_stall_unsure(self, name: str, episode: str) -> bool:
        """Record an unreadable read for a held incident; True once the run hits the limit.

        The run is per breaker episode and continuous: callers drop it
        (``_native_stall_unsure_since.pop``) on any read that lets the
        automation act, so scattered transient failures never add up.
        """
        now = self.monotonic_fn()
        tracked = self._native_stall_unsure_since.get(name)
        if tracked is None or tracked[0] != episode:
            tracked = (episode, now)
            self._native_stall_unsure_since[name] = tracked
        return now - tracked[1] >= _NATIVE_STALL_UNREADABLE_LIMIT_S

    def _held_native_alert_due(self, name: str, pstate: dict[str, Any], status: str) -> bool:
        """Return True when a held native-stall alert can no longer be avoided.

        Due once automation cannot fix the incident by itself: the profile is
        paused, the breaker became an identity breaker (a sign-in that may be
        waiting for a person; ``_resolve_held_signin`` decides that for a
        still-recoverable incident), or, after the one cycle ran, there is
        definite evidence it failed: the vendor is back in
        ``Connecting``/``Reconnecting``.
        ``Connected`` clears the breaker first, and a confirmed disconnect
        means the reconnect is only waiting (focus, busy sibling). Unreadable
        statuses hold until ``_NATIVE_STALL_UNREADABLE_LIMIT_S``. Before the
        cycle, ``_maybe_cycle_native_stall`` owns the decision.
        """
        episode = pstate.get("breaker_episode")
        if not (
            episode
            and pstate.get("breaker_open")
            and pstate.get("native_stall_alert_pending") == episode
        ):
            return False
        if pstate.get("paused") or pstate.get("breaker_cause") != _BreakerCause.NATIVE_TIMEOUT:
            return True
        if pstate.get("native_stall_cycled_episode") != episode:
            return False
        if status in _NATIVE_RECOVERY:
            return True
        if status in _PHASE_EXITS:
            self._native_stall_unsure_since.pop(name, None)
            return False
        return self._native_stall_unsure(name, str(episode))

    def _release_held_native_alert(
        self, data: dict[str, Any], name: str, pstate: dict[str, Any]
    ) -> str:
        """Under state.lock, claim a held native-stall alert once; return its episode.

        The caller saves ``data`` and sends the alert after the lock.
        """
        episode = str(pstate["breaker_episode"])
        pstate.pop("native_stall_alert_pending", None)
        pstate["notified_incident"] = True
        if pstate.get("breaker_reason") == NATIVE_STALL_CYCLE_PENDING_REASON:
            # "did not recover it" only when a disconnect was actually sent.
            pstate["breaker_reason"] = (
                _NATIVE_STALL_CYCLE_FAILED_REASON
                if pstate.get("native_stall_cycled_episode") == episode and not pstate.get("paused")
                else _NATIVE_STALL_REASON
            )
        self.store.record_event(
            data,
            "breaker_alerted",
            name,
            str(pstate.get("breaker_reason") or _NATIVE_STALL_REASON),
        )
        return episode

    def _notify_needs_person(self, req: ProfileRequirement, episode: str) -> None:
        key = f"vpn:needs-person:{slugify_profile(req.name) or 'profile'}"
        title = _t(_vpn_keys.alert_needs_person_title(profile=req.profile_name))
        body = _t(_vpn_keys.alert_needs_person_body())
        self._notify(title, body, key, episode=episode)

    @staticmethod
    def _lock_screen_only_breaker(pstate: dict[str, Any], locked_now: bool | None) -> bool:
        # Require strictly False (confirmed unlocked); True or None (unknown on
        # headless/Linux/probe failure) must fail closed and stay needs_person.
        return bool(
            pstate.get("breaker_open")
            and pstate.get("breaker_cause") == _BreakerCause.IDENTITY_LOCKED
            and not pstate.get("lock_screen_retry_used")
            and locked_now is False
        )

    @staticmethod
    def _other_profile_in_progress(
        adapter: VpnProviderAdapter,
        req: ProfileRequirement,
        peer_profiles: Sequence[str],
        *,
        include_vendor_scan: bool = False,
    ) -> bool:
        """Return True if another profile on the same provider is mid-connection.

        Unreadable or error statuses (Error/Unavailable/Unknown) return False so
        an unreadable sibling never starves ``req``.
        """
        req_name = req.profile_name.strip()
        checked: set[str] = {req.profile_name, req_name}
        for raw_peer in peer_profiles:
            peer = raw_peer.strip() if isinstance(raw_peer, str) else ""
            if not peer or peer in checked:
                continue
            checked.add(peer)
            obs = adapter.observe(peer)
            if str((obs or {}).get("status", "")) in _IN_PROGRESS_VENDOR_STATUSES:
                return True

        # Only scan vendor-wide lists on reactive fallback after ConnectionInProgress
        # / SamlCallbackPortUnavailable so normal single-profile polls make zero
        # extra list-connections/list-profiles subprocess calls.
        if not include_vendor_scan:
            return False

        list_connections = getattr(adapter, "list_connections", None)
        if callable(list_connections):
            conns = list_connections()
            if isinstance(conns, list):
                for entry in conns:
                    if not isinstance(entry, dict):
                        continue
                    raw_name = (
                        entry.get("profile-name") or entry.get("profile_name") or entry.get("name")
                    )
                    cname = raw_name.strip() if isinstance(raw_name, str) else ""
                    if not cname or cname == req_name:
                        continue
                    cstatus = str(entry.get("connection-status") or entry.get("status") or "")
                    if cstatus in _IN_PROGRESS_VENDOR_STATUSES:
                        return True

        discover_profiles = getattr(adapter, "discover_profiles", None)
        if callable(discover_profiles):
            discovered = discover_profiles()
            if isinstance(discovered, list):
                inspected = 0
                for entry in discovered:
                    if not isinstance(entry, dict):
                        continue
                    raw_name = (
                        entry.get("name") or entry.get("profile-name") or entry.get("profile_name")
                    )
                    pname = raw_name.strip() if isinstance(raw_name, str) else ""
                    if not pname or pname in checked:
                        continue
                    checked.add(pname)
                    entry_status = str(entry.get("status", ""))
                    if entry_status in _IN_PROGRESS_VENDOR_STATUSES:
                        return True
                    # Already-connected profiles from list-connections do not hold
                    # the connection-establishment slot; skip redundant observe calls.
                    if entry_status == "Connected":
                        continue
                    if inspected >= 10:
                        continue
                    inspected += 1
                    obs = adapter.observe(pname)
                    if str((obs or {}).get("status", "")) in _IN_PROGRESS_VENDOR_STATUSES:
                        return True
        return False

    @staticmethod
    def _transient_connect_failures(pstate: dict[str, Any]) -> int:
        raw = pstate.get("transient_connect_failures")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
            return raw
        return 0

    @staticmethod
    def _observation_identity(pstate: dict[str, Any]) -> tuple[Any, ...]:
        # The revision prevents ABA across pause/resume, resets, and clock
        # rollback. Read legacy identities too; expiry warnings are independent.
        return tuple(
            pstate.get(key)
            for key in (
                "observation_revision",
                "paused",
                "native_recovery_since",
                "identity_pending_reason",
                "identity_pending_locked",
                "transient_connect_failures",
                "lock_screen_retry_used",
                "connect_failed_before_identity",
                "stale_identity_retry_used",
                "stale_identity_cancelled_episode",
                "identity_breaker_since",
                "native_stall_alert_pending",
                "native_stall_cycled_episode",
                "breaker_episode",
                "breaker_open",
                "breaker_cause",
                "breaker_reason",
                "tripped_at",
            )
        )

    def _save_observed_state(self, data: dict[str, Any], name: str, pstate: dict[str, Any]) -> None:
        pstate["observation_revision"] = uuid.uuid4().hex
        data["profiles"][name] = pstate
        self.store.save(data)

    @staticmethod
    def _clear_breaker(pstate: dict[str, Any], *, keep_cycle_marker: bool = False) -> None:
        # A cleared breaker has nothing left to alert about. The one-cycle
        # marker outlives automatic retries (keep_cycle_marker) so the connect
        # that follows a cycle cannot earn a second cycle if it stalls again;
        # only Connected, a manual reset or --force end the incident.
        pstate.update(breaker_open=False, breaker_reason=None, notified_incident=False)
        pstate.pop("native_stall_alert_pending", None)
        if not keep_cycle_marker:
            pstate.pop("native_stall_cycled_episode", None)
        pstate.pop("breaker_episode", None)
        pstate.pop("breaker_cause", None)
        pstate.pop("native_recovery_since", None)
        pstate.pop("identity_pending_reason", None)
        pstate.pop("identity_pending_locked", None)
        pstate.pop("transient_connect_failures", None)
        pstate.pop("lock_screen_retry_used", None)
        pstate.pop("connect_failed_before_identity", None)
        pstate.pop("stale_identity_retry_used", None)
        pstate.pop("stale_identity_cancelled_episode", None)
        pstate.pop("identity_breaker_since", None)

    def _probe_can_reconcile(self, pstate: dict[str, Any], status: str) -> bool:
        # Status/doctor must not create state.lock unless a probe could change state.
        return (
            (status in _PHASE_EXITS and "native_recovery_since" in pstate)
            or (
                status == "Connected"
                and (
                    bool(pstate.get("breaker_open"))
                    or "identity_pending_reason" in pstate
                    or "identity_pending_locked" in pstate
                    or "transient_connect_failures" in pstate
                    or "lock_screen_retry_used" in pstate
                    or "connect_failed_before_identity" in pstate
                    or "stale_identity_retry_used" in pstate
                    or "stale_identity_cancelled_episode" in pstate
                    or "identity_breaker_since" in pstate
                    or "native_stall_cycled_episode" in pstate
                )
            )
            # A held incident's sign-in is decided by ensure(), never by a
            # status/doctor read (see _resolve_held_signin).
            or (
                status == "WaitingForIdentity"
                and self._native_only_breaker(pstate)
                and not self._native_cycle_pending(pstate)
            )
        )

    def _reconcile_observation(
        self,
        req: ProfileRequirement,
        data: dict[str, Any],
        pstate: dict[str, Any],
        status: str,
        *,
        track_recovery: bool,
        clear_orphan_on_disconnect: bool = True,
        clear_retry_markers_on_connected: bool = True,
        signin_needs_person: bool = False,
    ) -> tuple[bool, bool]:
        """Under state.lock, reconcile profile state; return (changed, native_expired).

        ``signin_needs_person`` is passed only by ``_resolve_held_signin`` once
        it has decided that a sign-in seen on a held native-stall breaker is
        not automation's to retry.
        """
        if status == "Connected" and pstate.get("breaker_open"):
            self._clear_breaker(pstate)
            self.store.record_event(data, "breaker_cleared", req.name, "Observed Connected state")
            return True, False
        if status in _PHASE_EXITS:
            changed = "native_recovery_since" in pstate
            pstate.pop("native_recovery_since", None)
            if status == "Connected":
                for key in (
                    "identity_pending_reason",
                    "identity_pending_locked",
                    "lock_screen_retry_used",
                    "connect_failed_before_identity",
                    "stale_identity_retry_used",
                    "stale_identity_cancelled_episode",
                    "identity_breaker_since",
                    "native_stall_cycled_episode",
                ):
                    if (
                        key in ("native_stall_cycled_episode", "stale_identity_retry_used")
                        and not clear_retry_markers_on_connected
                    ):
                        # _await_identity clears both with connect_succeeded, so
                        # this read keeps the admitted revision (see below).
                        continue
                    if key in pstate:
                        pstate.pop(key, None)
                        changed = True
            elif (
                status in _DISCONNECTED
                and clear_orphan_on_disconnect
                and "connect_failed_before_identity" in pstate
            ):
                pstate.pop("connect_failed_before_identity", None)
                changed = True
            if (
                status in ("Connected", "WaitingForIdentity")
                and "transient_connect_failures" in pstate
            ):
                pstate.pop("transient_connect_failures", None)
                changed = True
            if (
                status == "WaitingForIdentity"
                and self._native_only_breaker(pstate)
                # A held incident that still has its one automatic recovery
                # keeps it while AWS VPN Client's own sign-in is undecided.
                # Seeing WaitingForIdentity is not evidence of a person: on
                # 2026-12-17 this conversion released a "reconnect manually"
                # alert 14s into a sign-in nobody was there for, and a plain
                # reconnect then signed in unaided. Only ensure() decides, with
                # the attempt's age and input evidence (_resolve_held_signin).
                and (signin_needs_person or not self._native_cycle_pending(pstate))
            ):
                # Don't reopen browser SSO after an observed identity attempt.
                # Retire retry eligibility, not the incident or its evidence, and
                # anchor the stale-identity grace window to when the sign-in was
                # judged to need a person (not the earlier native stall tripped_at).
                pstate["breaker_cause"] = _BreakerCause.IDENTITY
                pstate["identity_breaker_since"] = self.now_fn().isoformat()
                changed = True
            return changed, False
        # Failed or unknown reads cannot prove that the native phase ended.
        if status not in _NATIVE_RECOVERY:
            return False, False
        changed = "transient_connect_failures" in pstate
        pstate.pop("transient_connect_failures", None)
        if not track_recovery or pstate.get("breaker_open") or pstate.get("paused"):
            return changed, False

        # A local wall timestamp survives daemon/generation restarts. Never age
        # the phase from vendor metadata; malformed/future state (including a
        # clock rollback past the start) gets a fresh conservative window.
        now = self.now_fn()
        started = parse_iso_timestamp(pstate.get("native_recovery_since"))
        # A tracked native phase takes over from a timed-out browser handoff.
        handed_off = pstate.pop("identity_pending_reason", None)
        if "identity_pending_locked" in pstate:
            pstate.pop("identity_pending_locked", None)
            changed = True
        if handed_off or started is None or started.tzinfo is None or started > now:
            pstate["native_recovery_since"] = now.isoformat()
            return True, False
        return changed, now - started >= _NATIVE_RECOVERY_LIMIT

    def _observe(
        self,
        req: ProfileRequirement,
        *,
        track_recovery: bool = False,
        trip_reason: str | None = None,
        trip_cause: _BreakerCause = _BreakerCause.MANUAL_REQUIRED,
        identity_cutoff: _IdentityCutoff | None = None,
        connect_rejection: _ConnectRejection | None = None,
        clear_orphan_on_disconnect: bool = True,
        clear_retry_markers_on_connected: bool = True,
        hold_native_alert: bool = False,
        signin_needs_person: bool = False,
    ) -> tuple[ProbeReport, tuple[Any, ...]]:
        """Apply fresh vendor observations and return the revision they resolved against.

        ``hold_native_alert`` keeps a held native-stall alert held while this
        read still shows ``Connecting``/``Reconnecting``: right after the
        automatic disconnect the vendor may still be tearing the attempt down.
        A pause or an SSO prompt seen meanwhile still releases it.
        ``signin_needs_person`` lets this read turn a held, still-recoverable
        native-stall breaker into an identity breaker if it shows
        ``WaitingForIdentity`` (see ``_reconcile_observation``).
        """
        adapter = self.adapters.get(req.provider)
        if adapter is None:
            return (
                ProbeReport(
                    requirement=req.name,
                    profile_name=req.profile_name,
                    provider=req.provider,
                    verdict="error",
                    vendor_status="UnknownProvider",
                    detail=f"No adapter registered for provider {req.provider!r}",
                ),
                (),
            )

        episode = None
        alert_episode: str | None = None
        cutoff = None
        retry_detail: str | None = None
        reobserve = True
        while True:
            # Pauses, resets and other observations may commit during the vendor
            # query. Do not use its result to update a different episode/phase.
            sampled = self._observation_identity(self._profile_state(self.store.load(), req.name))
            obs = adapter.observe(req.profile_name)
            status = str(obs.get("status", "Unknown"))
            if (
                not track_recovery
                and trip_reason is None
                and identity_cutoff is None
                and connect_rejection is None
            ):
                pstate = self._profile_state(self.store.load(), req.name)
                if not self._probe_can_reconcile(pstate, status):
                    if sampled != self._observation_identity(pstate):
                        if reobserve:
                            reobserve = False
                            continue
                        obs = {"status": "Unknown"}
                    break

            with self.store.state_lock():
                data = self.store.load()
                pstate = self._profile_state(data, req.name)
                if sampled != self._observation_identity(pstate):
                    if reobserve:
                        # Retry once with no pending trip from the superseded state.
                        reobserve = False
                        cutoff = trip_reason = identity_cutoff = connect_rejection = None
                        continue
                    obs = {"status": "Unknown"}
                    break

                changed, native_expired = self._reconcile_observation(
                    req,
                    data,
                    pstate,
                    status,
                    track_recovery=track_recovery,
                    clear_orphan_on_disconnect=clear_orphan_on_disconnect,
                    clear_retry_markers_on_connected=clear_retry_markers_on_connected,
                    signin_needs_person=signin_needs_person,
                )
                native_confirmed = native_expired and cutoff == sampled
                pending = pstate.get("identity_pending_reason")
                # Diagnostics may confirm recovery but only ensure owns a new alert.
                identity_reason = (
                    pending if track_recovery and status in _IDENTITY_FAILURES else None
                )
                identity_locked_cutoff = (
                    bool(pstate.get("identity_pending_locked")) if identity_reason else False
                )
                if (
                    identity_cutoff is not None
                    and identity_cutoff.observed == sampled
                    and not (pending or pstate.get("paused") or pstate.get("breaker_open"))
                ):
                    if status in _DISCONNECTED or (
                        identity_cutoff.elapsed and status == "WaitingForIdentity"
                    ):
                        identity_reason = identity_cutoff.reason
                        identity_locked_cutoff = identity_cutoff.screen_locked is True
                    elif identity_cutoff.elapsed and status not in _PHASE_EXITS | _NATIVE_RECOVERY:
                        # A read failure isn't evidence that auth failed. Remember the
                        # elapsed handoff so the next definite read, even after a
                        # restart, resolves it before another connect can be admitted.
                        pstate["identity_pending_reason"] = identity_cutoff.reason
                        pstate["identity_pending_locked"] = identity_cutoff.screen_locked is True
                        changed = True

                rejection_reason: str | None = None
                if (
                    connect_rejection is not None
                    and connect_rejection.observed == sampled
                    and not pstate.get("paused")
                    and not pstate.get("breaker_open")
                ):
                    if (
                        connect_rejection.error_code in _CLI_CONNECT_ORPHAN_ERRORS
                        and status in _NATIVE_RECOVERY | {"WaitingForIdentity"}
                    ):
                        # Persist across ticks/restarts so if this failed CLI
                        # connect leaves aws-client-vpn-daemon stranded in
                        # WaitingForIdentity past the auth timeout, _await_identity
                        # can safely cancel the orphan and retry once.
                        pstate["connect_failed_before_identity"] = True
                        changed = True
                    if connect_rejection.error_code in _TRANSIENT_CONNECT_ERRORS:
                        # Active/recovering/identity states already cleared the
                        # retry counter in _reconcile_observation above.
                        if (
                            status != "Connected"
                            and status not in _NATIVE_RECOVERY
                            and status != "WaitingForIdentity"
                        ):
                            attempts = self._transient_connect_failures(pstate) + 1
                            if attempts < _TRANSIENT_CONNECT_RETRY_LIMIT:
                                pstate["transient_connect_failures"] = attempts
                                self.store.record_event(
                                    data,
                                    "connect_retry_scheduled",
                                    req.name,
                                    f"{connect_rejection.error_message} "
                                    f"(attempt {attempts}/{_TRANSIENT_CONNECT_RETRY_LIMIT})",
                                )
                                retry_detail = (
                                    f"{connect_rejection.error_message}; retrying automatically "
                                    f"({attempts}/{_TRANSIENT_CONNECT_RETRY_LIMIT})"
                                )
                                changed = True
                            else:
                                rejection_reason = connect_rejection.error_message
                    elif status != "Connected" and status not in _NATIVE_RECOVERY:
                        rejection_reason = connect_rejection.error_message

                reason, cause = trip_reason, trip_cause
                if native_confirmed:
                    reason, cause = _NATIVE_STALL_REASON, _BreakerCause.NATIVE_TIMEOUT
                elif identity_reason:
                    # A lock-screen/DarkWake timeout admits at most one retry
                    # after unlock; if that retry already ran (even if re-locked
                    # mid-attempt), escalate to a permanent IDENTITY breaker.
                    cause = (
                        _BreakerCause.IDENTITY_LOCKED
                        if identity_locked_cutoff and not pstate.get("lock_screen_retry_used")
                        else _BreakerCause.IDENTITY
                    )
                    reason = identity_reason
                elif rejection_reason is not None:
                    reason, cause = rejection_reason, _BreakerCause.CONNECT_REJECTED
                # A rejected connect is evidence even if its follow-up read
                # fails; a failed read alone does not prove stale SSO or recovery.
                rejected = (
                    cause == _BreakerCause.CONNECT_REJECTED and status not in _NATIVE_RECOVERY
                )
                if (
                    reason is not None
                    and status != "Connected"
                    and not pstate.get("paused")
                    and not pstate.get("breaker_open")
                    and (native_confirmed or status in _PHASE_EXITS or rejected)
                ):
                    # Claim the alert with the breaker. Wall time can repeat
                    # across resets and rollbacks; the incident ID cannot.
                    episode = uuid.uuid4().hex
                    # A native stall that the one automatic cycle may still fix
                    # holds its alert (see _NATIVE_STALL_CYCLE_GRACE_S): half of
                    # the measured stalls recovered without a person. Once this
                    # incident has used its cycle, or the profile cannot be
                    # cycled, it alerts now exactly as before.
                    hold_alert = (
                        cause == _BreakerCause.NATIVE_TIMEOUT
                        and self.supervised
                        and req.allow_auto_reconnect
                        and callable(getattr(adapter, "disconnect_stalled_native_recovery", None))
                        and "native_stall_cycled_episode" not in pstate
                    )
                    if hold_alert:
                        reason = NATIVE_STALL_CYCLE_PENDING_REASON
                        pstate["native_stall_alert_pending"] = episode
                    else:
                        alert_episode = episode
                    pstate.pop("identity_pending_reason", None)
                    pstate.pop("identity_pending_locked", None)
                    pstate.pop("transient_connect_failures", None)
                    pstate.pop("connect_failed_before_identity", None)
                    pstate.update(
                        breaker_open=True,
                        breaker_reason=reason,
                        breaker_cause=cause,
                        tripped_at=self.now_fn().isoformat(),
                        breaker_episode=episode,
                        notified_incident=not hold_alert,
                    )
                    self.store.record_event(data, "breaker_tripped", req.name, reason)
                    changed = True
                elif (
                    track_recovery
                    and not (hold_native_alert and status in _NATIVE_RECOVERY)
                    and self._held_native_alert_due(req.name, pstate, status)
                ):
                    # Release the held native-stall alert exactly once: the
                    # pending marker is claimed under state.lock with the save.
                    alert_episode = self._release_held_native_alert(data, req.name, pstate)
                    changed = True
                if changed:
                    self._save_observed_state(data, req.name, pstate)

            if (
                native_expired
                and cutoff is None
                and trip_reason is None
                and connect_rejection is None
            ):
                # A second sample must confirm expiration of this same phase.
                cutoff = sampled
                continue
            break
        if alert_episode is not None:
            self._notify_needs_person(req, alert_episode)
        report = self._report_from_observation(
            req, obs, pstate, just_tripped=episode is not None or alert_episode is not None
        )
        if retry_detail is not None and report.verdict == "disconnected":
            report.detail = retry_detail
        return report, self._observation_identity(pstate)

    def _report_from_observation(
        self,
        req: ProfileRequirement,
        obs: dict[str, Any],
        pstate: dict[str, Any],
        *,
        locked_now: bool | None | object = _UNSET,
        just_tripped: bool = False,
    ) -> ProbeReport:
        vstatus = str(obs.get("status", "Unknown"))
        breaker_open = bool(pstate.get("breaker_open"))
        raw_reason = pstate.get("breaker_reason")
        breaker_reason = raw_reason if isinstance(raw_reason, str) else None
        updated_at = obs.get("updated_at")
        warnings: list[str] = []
        if vstatus in _READ_ERRORS or (
            pstate.get("identity_pending_reason") and vstatus not in _PHASE_EXITS | _NATIVE_RECOVERY
        ):
            # Observe returns stable, allowlisted diagnostics, not raw CLI output.
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="error",
                vendor_status=vstatus,
                breaker_open=breaker_open,
                breaker_reason=breaker_reason,
                paused=bool(pstate.get("paused")),
                detail=str(obs.get("error") or f"Vendor status is {vstatus}"),
            )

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

        # A definite disconnect qualifies a native-only breaker for retry, or a
        # lock-screen identity timeout for its one-shot post-unlock retry. Only
        # query lock_screen_fn in that exact narrow case so ordinary probes and
        # unlocked breakers make zero extra posture calls. Suppress auto-retry
        # eligibility on the call that just tripped the breaker so its verdict
        # and detail always agree with the needs_person alert just emitted.
        lock_screen_eligible = False
        if (
            not just_tripped
            and vstatus in _DISCONNECTED
            and breaker_open
            and pstate.get("breaker_cause") == _BreakerCause.IDENTITY_LOCKED
            and not pstate.get("lock_screen_retry_used")
        ):
            locked_state = self.lock_screen_fn() if locked_now is _UNSET else locked_now
            lock_screen_eligible = locked_state is False
        eligible = (
            not just_tripped
            and vstatus in _DISCONNECTED
            and (self._native_only_breaker(pstate) or lock_screen_eligible)
        )
        if breaker_open and vstatus != "Connected" and not eligible:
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

        if vstatus != "Connected":
            return ProbeReport(
                requirement=req.name,
                profile_name=req.profile_name,
                provider=req.provider,
                verdict="disconnected",
                vendor_status=vstatus,
                breaker_open=breaker_open,
                breaker_reason=breaker_reason,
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
        peer_profiles: Sequence[str] = (),
    ) -> ProbeReport:
        """Ensure a profile is ready, obeying lock, focus, settle, and breaker rules."""
        gate = _FocusGate()
        cycle = _NativeCycle()
        rep = self._ensure(
            req,
            auth_timeout_s=auth_timeout_s,
            native_settle_s=native_settle_s,
            defer_while_active_s=defer_while_active_s,
            force=force,
            peer_profiles=peer_profiles,
            gate=gate,
            cycle=cycle,
        )
        if not gate.keep_episode:
            self._focus_deferral_since.pop(req.name, None)
        if not rep.breaker_open:
            # The stall episode is over (or never was); a later breaker has a new
            # episode ID and earns its own full grace either way.
            self._native_stall_since.pop(req.name, None)
            self._native_stall_unsure_since.pop(req.name, None)
        if gate.admitted and gate.escalation:
            # Say why a reconnect interrupted an active user. Only when a connect
            # was actually requested: a sibling-busy or paused outcome keeps its
            # own controlled detail (and dedup category) untouched.
            rep.detail = f"{gate.escalation}; {rep.detail}" if rep.detail else gate.escalation
        if cycle.attempted:
            rep.detail = (
                f"{_NATIVE_STALL_CYCLED_NOTE}; {rep.detail}"
                if rep.detail
                else _NATIVE_STALL_CYCLED_NOTE
            )
        return rep

    def _focus_gate(
        self,
        req: ProfileRequirement,
        idle_now: float | None,
        defer_while_active_s: float,
        gate: _FocusGate,
    ) -> str | None:
        """Return a focus-deferral detail, or ``None`` to admit the reconnect.

        Applies the bounded ladder documented at ``_FOCUS_DEFER_CAP_S`` to both
        the active-user and the unreadable-idle deferrals. Admission because the
        user is idle (or idle is unknown and not deferred) leaves
        ``gate.keep_episode`` False so ``ensure`` ends the episode.
        """
        if idle_now is None:
            if not self.defer_on_unknown_idle:
                return None
        elif idle_now >= defer_while_active_s:
            return None

        now = self.monotonic_fn()
        since = self._focus_deferral_since.setdefault(req.name, now)
        elapsed = max(0.0, now - since)
        gate.keep_episode = True
        if elapsed >= _FOCUS_DEFER_CAP_S:
            activity = (
                "macOS idle time unavailable"
                if idle_now is None
                else f"user active {idle_now:.1f}s ago"
            )
            gate.escalation_kind = "cap"
            gate.escalation = (
                f"Reconnecting after {_FOCUS_DEFER_CAP_S:.0f}s focus deferral cap "
                f"(deferred {elapsed:.0f}s; {activity})"
            )
        elif idle_now is not None and elapsed >= _FOCUS_DEFER_MICRO_PAUSE_AFTER_S:
            micro_pause_s = min(defer_while_active_s, _FOCUS_DEFER_MICRO_PAUSE_S)
            if idle_now < micro_pause_s:
                return self._focus_defer_detail(idle_now, defer_while_active_s)
            gate.escalation_kind = "micro_pause"
            gate.escalation = (
                f"Reconnecting on {idle_now:.1f}s input pause after {elapsed:.0f}s "
                f"focus deferral (pause threshold {micro_pause_s:.0f}s)"
            )
        else:
            return self._focus_defer_detail(idle_now, defer_while_active_s)
        gate.deferred_s = elapsed
        return None

    @staticmethod
    def _focus_defer_detail(idle_now: float | None, defer_while_active_s: float) -> str:
        if idle_now is None:
            return _UNKNOWN_IDLE_DEFER_DETAIL
        return (
            f"Deferred reconnect to avoid browser focus theft "
            f"(user active {idle_now:.1f}s ago < {defer_while_active_s:.0f}s threshold)"
        )

    def _ensure(
        self,
        req: ProfileRequirement,
        *,
        auth_timeout_s: float,
        native_settle_s: float,
        defer_while_active_s: float,
        force: bool,
        peer_profiles: Sequence[str],
        gate: _FocusGate,
        cycle: _NativeCycle,
    ) -> ProbeReport:
        lock_fh = self.store.acquire_lock(non_blocking=True)
        if lock_fh is None:
            # Nothing about this profile's focus episode was observed: keep it.
            gate.keep_episode = True
            rep = self.probe(req)
            if rep.verdict != "error":
                rep.detail = "Skipped: another coordinator reconnect is already in flight"
            return rep

        try:
            pending = self._profile_state(self.store.load(), req.name).get(
                "identity_pending_reason"
            )
            rep, observed = self._observe(req, track_recovery=True)
            if pending:
                # This call resolves the earlier handoff, not a fresh request (even
                # with --force if this read just opened the identity breaker).
                return rep

            # CLI retains its brief observational settle window. The supervisor
            # passes zero and lets the persisted phase span polls instead.
            if rep.verdict == "recovering":
                deadline = self.monotonic_fn() + native_settle_s
                while rep.verdict == "recovering" and self.monotonic_fn() < deadline:
                    self.sleep_fn(1.0)
                    rep, observed = self._observe(req, track_recovery=True)
                if rep.verdict == "recovering":
                    return rep

            # A stalled native reconnect gets one guarded disconnect after its
            # grace. A confirmed NotConnected then continues below through the
            # native-only breaker release, focus gate and sibling-busy check.
            if rep.breaker_open and not rep.paused and rep.vendor_status not in _DISCONNECTED:
                cycled = self._maybe_cycle_native_stall(req, observed, cycle)
                if cycled is not None:
                    rep, observed = cycled

            # AWS VPN Client started a sign-in by itself on a held native-stall
            # incident. Wait out its auth timeout, then either cancel it once
            # (provably unattended; the next poll reconnects) or hand the
            # incident to a person exactly as before.
            if rep.breaker_open and not rep.paused and rep.vendor_status == "WaitingForIdentity":
                resolved = self._resolve_held_signin(req, observed, auth_timeout_s)
                if resolved is not None:
                    rep, observed, cancelled = resolved
                    if cancelled:
                        return rep

            disconnected = rep.vendor_status in _DISCONNECTED and (
                rep.verdict == "disconnected" or (force and rep.verdict == "needs_person")
            )
            if not disconnected and rep.verdict != "waiting_for_identity":
                if (
                    rep.verdict == "needs_person"
                    and rep.vendor_status == "WaitingForIdentity"
                    and rep.breaker_open
                    and not rep.paused
                ):
                    cancelled_rep = self._maybe_cancel_stale_identity(req, observed)
                    if cancelled_rep is not None:
                        return cancelled_rep
                return rep

            if not req.allow_auto_reconnect and not force:
                return self._observe(
                    req,
                    track_recovery=True,
                    trip_reason="Profile is observe-only; manual reconnection required",
                )[0]

            # If a SAML transaction is already in flight, wait on it — NEVER spawn a second one.
            # This call did not request it (adopted), so it may be one nobody
            # is attending (see _unattended_signin).
            if rep.verdict == "waiting_for_identity":
                return self._await_identity(req, auth_timeout_s, observed, adopted=True)

            # Run host posture queries BEFORE acquiring the state serialization lock
            # (B2a) so any concurrent set_paused arriving during idle_fn/lock_screen_fn
            # commits first and blocks request_connect below.
            idle_now = self.idle_fn()
            if not force and defer_while_active_s > 0:
                focus_detail = self._focus_gate(req, idle_now, defer_while_active_s, gate)
                if focus_detail is not None:
                    rep.detail = focus_detail
                    return rep

            adapter = self.adapters[req.provider]
            # Proactive sibling busy check: even with force=True, AWS VPN Client
            # cannot establish two connections simultaneously on port 35001.
            # Defer before mutating state, consuming a lock-screen retry, or
            # clearing any breaker.
            if peer_profiles and self._other_profile_in_progress(
                adapter, req, peer_profiles, include_vendor_scan=False
            ):
                rep.verdict = "disconnected"
                rep.detail = _PEER_CONNECT_DEFER_DETAIL
                return rep

            locked_now = self.lock_screen_fn()

            early_obs: dict[str, Any] | None = None
            connect_res: dict[str, Any] | None = None
            breaker_snapshot: dict[str, Any] | None = None

            # Serialize final control-state admission (paused, breaker_open), live
            # vendor observe check, connect_requested audit write, and request_connect
            # under state.lock, then release state.lock BEFORE _await_identity waits (B2a).
            with self.store.state_lock():
                data = self.store.load()
                pstate = self._profile_state(data, req.name)
                native_only = self._native_only_breaker(pstate)
                lock_screen_only = self._lock_screen_only_breaker(pstate, locked_now)
                if pstate.get("paused") or (
                    pstate.get("breaker_open") and not (force or native_only or lock_screen_only)
                ):
                    early_obs = {"status": rep.vendor_status}
                else:
                    obs = adapter.observe(req.profile_name)
                    status = str(obs.get("status", "Unknown"))
                    # Only a fresh positive disconnect can admit a request.
                    # Reconcile but don't connect if the client is busy or unreadable.
                    changed, _ = self._reconcile_observation(
                        req, data, pstate, status, track_recovery=True
                    )
                    if status not in _DISCONNECTED:
                        early_obs = obs
                        # The drop that started any focus episode has ended (the
                        # profile is connected, recovering or in SSO), so a later
                        # drop must not inherit its start and escalate at once.
                        # An unreadable status proves nothing; keep the episode.
                        if status not in _READ_ERRORS and status != "Unknown":
                            gate.keep_episode = False
                    else:
                        # Snapshot pre-connect breaker/retry state before clearing
                        # it on disk for crash safety, so a reactive peer-busy
                        # rejection can CAS-restore it if the profile stayed idle.
                        if pstate.get("breaker_open") or (
                            force
                            and (
                                "lock_screen_retry_used" in pstate
                                or "stale_identity_retry_used" in pstate
                                or "stale_identity_cancelled_episode" in pstate
                                or "native_stall_cycled_episode" in pstate
                            )
                        ):
                            breaker_snapshot = {
                                key: pstate[key] for key in _BREAKER_SNAPSHOT_KEYS if key in pstate
                            }
                        if pstate.get("breaker_open"):
                            if native_only and not force:
                                self._clear_breaker(pstate, keep_cycle_marker=True)
                                kind, detail = (
                                    "breaker_cleared",
                                    "Native recovery ended with a confirmed disconnect",
                                )
                            elif lock_screen_only and not force:
                                self._clear_breaker(pstate, keep_cycle_marker=True)
                                pstate["lock_screen_retry_used"] = True
                                kind, detail = (
                                    "breaker_cleared",
                                    "Screen unlocked after lock-screen auth timeout; retrying once",
                                )
                            else:
                                self._clear_breaker(pstate)
                                kind, detail = ("breaker_reset", "Manual reset")
                            self.store.record_event(data, kind, req.name, detail)
                        elif force:
                            pstate.pop("lock_screen_retry_used", None)
                            pstate.pop("stale_identity_retry_used", None)
                            pstate.pop("stale_identity_cancelled_episode", None)
                            pstate.pop("native_stall_cycled_episode", None)
                        connect_detail = f"screen_locked={locked_now} idle_s={idle_now}"
                        if gate.escalation_kind:
                            connect_detail += (
                                f" focus_escalation={gate.escalation_kind}"
                                f" deferred_s={gate.deferred_s:.0f}"
                            )
                        self.store.record_event(
                            data,
                            "connect_requested",
                            req.name,
                            connect_detail,
                        )
                        changed = True
                    if changed:
                        self._save_observed_state(data, req.name, pstate)
                    if early_obs is None:
                        # A requested connect ends the focus episode: a further
                        # escalation must re-earn the full ladder, so an active
                        # user sees at most one interruption per cap window.
                        gate.keep_episode = False
                        gate.admitted = True
                        connect_res = adapter.request_connect(req.profile_name)
                        if (connect_res or {}).get("ok") and "transient_connect_failures" in pstate:
                            pstate.pop("transient_connect_failures", None)
                            self._save_observed_state(data, req.name, pstate)

            observed = self._observation_identity(pstate)
            if early_obs is not None:
                rep = self._report_from_observation(req, early_obs, pstate, locked_now=locked_now)
                if rep.verdict == "waiting_for_identity":
                    # No connect was requested above: also an adopted sign-in.
                    return self._await_identity(req, auth_timeout_s, observed, adopted=True)
                return rep

            if not (connect_res or {}).get("ok"):
                err_code = str((connect_res or {}).get("error_code") or "")
                err_msg = str((connect_res or {}).get("error") or "Native CLI connect rejected")
                # Reactive defense-in-depth: if an unconfigured or newly started
                # sibling profile holds the vendor slot, defer without burning a
                # transient connect retry or tripping the breaker.
                if err_code in (
                    "ConnectionInProgress",
                    "SamlCallbackPortUnavailable",
                ) and self._other_profile_in_progress(
                    adapter, req, peer_profiles, include_vendor_scan=True
                ):
                    rep, current = self._observe(req, track_recovery=True)
                    if rep.vendor_status not in _DISCONNECTED:
                        if rep.verdict == "waiting_for_identity":
                            return self._await_identity(req, auth_timeout_s, current)
                        return rep
                    restored_pstate: dict[str, Any] | None = None
                    if breaker_snapshot is not None:
                        with self.store.state_lock():
                            data = self.store.load()
                            current_pstate = self._profile_state(data, req.name)
                            if self._observation_identity(current_pstate) == observed:
                                for key in _BREAKER_SNAPSHOT_KEYS:
                                    if key in breaker_snapshot:
                                        current_pstate[key] = breaker_snapshot[key]
                                    else:
                                        current_pstate.pop(key, None)
                                self._save_observed_state(data, req.name, current_pstate)
                                restored_pstate = current_pstate
                            else:
                                rep = self._report_from_observation(
                                    req, {"status": rep.vendor_status}, current_pstate
                                )
                    if restored_pstate is not None:
                        raw_reason = restored_pstate.get("breaker_reason")
                        rep.verdict = "disconnected"
                        rep.breaker_open = bool(restored_pstate.get("breaker_open"))
                        rep.breaker_reason = raw_reason if isinstance(raw_reason, str) else None
                        rep.detail = _PEER_CONNECT_DEFER_DETAIL
                    elif rep.verdict == "disconnected":
                        rep.detail = _PEER_CONNECT_DEFER_DETAIL
                    # The vendor refused because a sibling holds the slot, so no
                    # SAML started for this profile: an escalated episode continues.
                    gate.admitted = False
                    gate.keep_episode = gate.escalation is not None
                    return rep
                rep, current = self._observe(
                    req,
                    track_recovery=True,
                    connect_rejection=_ConnectRejection(observed, err_code, err_msg),
                )
                if rep.verdict == "waiting_for_identity":
                    return self._await_identity(req, auth_timeout_s, current)
                return rep

            return self._await_identity(req, auth_timeout_s, observed)
        finally:
            self.store.release_lock(lock_fh)

    def _maybe_cycle_native_stall(
        self, req: ProfileRequirement, observed: tuple[Any, ...], cycle: _NativeCycle
    ) -> tuple[ProbeReport, tuple[Any, ...]] | None:
        """Disconnect a stalled native reconnect once, after its grace (>= 180s).

        Runs only while ``ensure()`` holds the host transaction lock. Returns a
        fresh observation for ``ensure`` to continue with (a confirmed
        disconnect releases into the normal connect path), or ``None`` while
        the grace is still running or the breaker is not a cyclable stall.
        """
        if not self.supervised:
            # The grace lives in this object's memory, so only the supervisor
            # loop's coordinator can time it. Others leave a held incident to
            # the supervisor (no cycle, no early release).
            return None
        adapter = self.adapters.get(req.provider)
        if adapter is None:
            return None
        pstate = self._profile_state(self.store.load(), req.name)
        if self._observation_identity(pstate) != observed or not self._native_cycle_pending(pstate):
            return None
        episode = str(pstate["breaker_episode"])
        cycle_fn = getattr(adapter, "disconnect_stalled_native_recovery", None)
        # The trip holds the alert only for cyclable profiles, but settings can
        # change mid-incident (observe-only): an ineligible profile releases
        # the alert at once instead of waiting out a grace that cannot help.
        eligible = callable(cycle_fn) and req.allow_auto_reconnect
        if eligible:
            now = self.monotonic_fn()
            tracked = self._native_stall_since.get(req.name)
            if tracked is None or tracked[0] != episode:
                tracked = (episode, now)
                self._native_stall_since[req.name] = tracked
            if now - tracked[1] < _NATIVE_STALL_CYCLE_GRACE_S:
                return None

        cycle_ok = False
        released: str | None = None
        with self.store.state_lock():
            data = self.store.load()
            pstate = self._profile_state(data, req.name)
            # A pause, reset, Connected or SSO transition may have committed
            # since `observed`; then this episode is not ours to cycle.
            if (
                self._observation_identity(pstate) == observed
                and self._native_cycle_pending(pstate)
                and pstate.get("breaker_episode") == episode
            ):
                status = (
                    str(adapter.observe(req.profile_name).get("status", "Unknown"))
                    if eligible
                    else "Ineligible"
                )
                # Set when the incident's one cycle is declined: the held alert
                # is released now, with the plain manual-reconnect reason.
                declined: str | None = None
                if not eligible:
                    declined = "(observe-only or unsupported)"
                elif status in _NATIVE_RECOVERY and callable(cycle_fn):
                    # Claim the incident's one cycle BEFORE the disconnect, so a
                    # crash or restart mid-cycle can never cycle it again.
                    pstate["native_stall_cycled_episode"] = episode
                    self._save_observed_state(data, req.name, pstate)
                    raw = cycle_fn(req.profile_name)
                    res: dict[str, Any] = raw if isinstance(raw, dict) else {}
                    if res.get("error_code") == "not_native_recovery":
                        # The adapter's own guard read refused: no disconnect
                        # was sent, so this was not the incident's cycle. Hand
                        # the claim back; the fresh read below decides.
                        pstate.pop("native_stall_cycled_episode", None)
                        guard_status = str(res.get("status") or "Unknown")
                        if guard_status in _PHASE_EXITS:
                            # The vendor left recovery by itself (Connected
                            # clears; a disconnect takes the native-only
                            # release; _resolve_held_signin decides SSO).
                            self._native_stall_unsure_since.pop(req.name, None)
                            self.store.record_event(
                                data,
                                "native_stall_cycle_skipped",
                                req.name,
                                "Stalled native recovery not cycled: AWS VPN Client left "
                                f"recovery before the disconnect (status={guard_status})",
                            )
                        elif self._native_stall_unsure(req.name, episode):
                            declined = f"(status={guard_status})"
                        self._save_observed_state(data, req.name, pstate)
                    else:
                        cycle.attempted = True
                        cycle_ok = bool(res.get("ok"))
                        self._native_stall_unsure_since.pop(req.name, None)
                        self.store.record_event(
                            data,
                            "native_stall_cycle",
                            req.name,
                            f"Disconnecting stalled native recovery once after "
                            f"{_NATIVE_STALL_CYCLE_GRACE_S:.0f}s grace (status={status})",
                        )
                        if not cycle_ok:
                            code = str(res.get("error_code") or "cli_failed")
                            self.store.record_event(
                                data,
                                "native_stall_cycle_failed",
                                req.name,
                                f"Disconnect of stalled native recovery failed ({code})",
                            )
                        self._save_observed_state(data, req.name, pstate)
                elif status not in _PHASE_EXITS:
                    # Unreadable (or an unexpected vendor state) is "not now":
                    # keep the cycle for a later poll's definite read, up to
                    # the unreadable bound, then decline it and alert once.
                    if self._native_stall_unsure(req.name, episode):
                        declined = f"(status={status})"
                else:
                    # Connected/NotConnected/Disconnected/WaitingForIdentity: the
                    # vendor left recovery by itself; the fresh read below takes
                    # the normal path without using the cycle (a sign-in keeps
                    # the incident held for _resolve_held_signin).
                    self._native_stall_unsure_since.pop(req.name, None)
                if declined is not None:
                    pstate["native_stall_cycled_episode"] = episode
                    pstate["breaker_reason"] = _NATIVE_STALL_REASON
                    self.store.record_event(
                        data,
                        "native_stall_cycle_skipped",
                        req.name,
                        f"Stalled native recovery not cycled {declined}",
                    )
                    released = self._release_held_native_alert(data, req.name, pstate)
                    self._save_observed_state(data, req.name, pstate)

        if released is not None:
            self._notify_needs_person(req, released)
        if not cycle.attempted or not cycle_ok:
            # No disconnect landed: this read reconciles (and releases a held
            # alert that is now due) and ensure continues from it.
            return self._observe(req, track_recovery=True)

        # Bounded settle while the vendor tears the stalled attempt down; hold
        # the alert until the settle is over so teardown reads cannot raise it.
        deadline = self.monotonic_fn() + _NATIVE_STALL_CYCLE_SETTLE_S
        polls_left = int(_NATIVE_STALL_CYCLE_SETTLE_S)  # also bounds a stuck clock
        rep, current = self._observe(req, track_recovery=True, hold_native_alert=True)
        while (
            rep.vendor_status in _NATIVE_RECOVERY
            and polls_left > 0
            and self.monotonic_fn() < deadline
        ):
            self.sleep_fn(1.0)
            polls_left -= 1
            rep, current = self._observe(req, track_recovery=True, hold_native_alert=True)
        if rep.vendor_status not in _NATIVE_RECOVERY:
            return rep, current
        # Still Connecting/Reconnecting after the disconnect: release the alert.
        return self._observe(req, track_recovery=True)

    def _resolve_held_signin(
        self, req: ProfileRequirement, observed: tuple[Any, ...], auth_timeout_s: float
    ) -> tuple[ProbeReport, tuple[Any, ...], bool] | None:
        """Decide a client-started sign-in that met a held native-stall breaker.

        Runs only while ``ensure()`` holds the host transaction lock, for a
        breaker whose alert is still held and whose one automatic recovery is
        unused (``_native_cycle_pending``). Seeing ``WaitingForIdentity`` there
        used to mean "a person must finish SSO" at once; the 2026-12-17
        incident showed it does not (see
        ``_CANCELLED_UNATTENDED_IDENTITY_DETAIL``). Now:

        - While the sign-in is younger than the auth timeout, measured from the
          vendor's own attempt time, nothing changes: return ``None`` and keep
          the alert held. Client-started sign-ins that work finish within 10s.
        - After it, a provably unattended sign-in (``_unattended_signin``) is
          cancelled once through the adapter's guarded cancel. This is the
          incident's one automatic recovery, so both budgets are claimed before
          the cancel is sent: ``native_stall_cycled_episode`` (no stall cycle
          and no held alert may follow) and ``stale_identity_retry_used`` (no
          second cancel). On a confirmed disconnect the breaker is released
          and the report says so; the next poll runs the normal reconnect with
          its focus gate, lock-screen rule and sibling-busy check, and frees
          the single sign-in slot for a sibling in this poll. If that
          reconnect fails, its breaker alerts when it trips.
        - Otherwise (not provably unattended, an unusable or future attempt
          time, an observe-only profile, a spent retry, no adapter support):
          the breaker becomes an identity breaker and the held alert is
          released once, exactly as before; the 180s stale cancel then applies.

        Returns ``(report, revision, cancelled)``; ``cancelled`` is True only
        when the sign-in was cancelled and the profile is confirmed
        disconnected, so ``ensure`` returns that report as is.
        """
        adapter = self.adapters.get(req.provider)
        if adapter is None:
            return None
        pstate = self._profile_state(self.store.load(), req.name)
        if self._observation_identity(pstate) != observed or not self._native_cycle_pending(pstate):
            return None
        episode = str(pstate["breaker_episode"])

        # One fresh read: the sign-in must still be live, and only the vendor's
        # own attempt time can say how long it has had.
        obs = adapter.observe(req.profile_name)
        if not isinstance(obs, dict) or str(obs.get("status", "")) != "WaitingForIdentity":
            # It ended or the read failed: nothing to decide on this poll. An
            # unreadable status is not evidence that a person is needed.
            return (*self._observe(req, track_recovery=True), False)
        began = self._attempt_began(obs)
        now = self.now_fn()
        if began is not None and now.tzinfo is not None and began <= now:
            if (now - began).total_seconds() < max(0.0, auth_timeout_s):
                return None
            evidence = self._unattended_evidence(began)
        else:
            # The attempt time is missing, naive or in the future: nothing to
            # measure the timeout from and no evidence possible, so fail
            # closed now, as before this rule existed.
            evidence = None

        cancel_fn = getattr(adapter, "cancel_waiting_for_identity", None)
        if (
            evidence is None
            or not callable(cancel_fn)
            # Observe-only profiles get no automatic reconnect, so cancelling
            # for one would only drop the sign-in (settings can change
            # mid-incident; --force does not change this).
            or not req.allow_auto_reconnect
            or pstate.get("stale_identity_retry_used")
        ):
            return (*self._observe(req, track_recovery=True, signin_needs_person=True), False)

        cancelled_what, cancelled_detail = evidence
        released = False
        with self.store.state_lock():
            data = self.store.load()
            pstate = self._profile_state(data, req.name)
            # A pause, reset or another observation may have committed during
            # the evidence reads; then this incident is not ours to act on.
            if (
                self._observation_identity(pstate) == observed
                and self._native_cycle_pending(pstate)
                and pstate.get("breaker_episode") == episode
                and not pstate.get("stale_identity_retry_used")
            ):
                # Claim the incident's one recovery BEFORE the cancel, so a
                # crash or restart mid-cancel can never earn a second one. The
                # cancel runs under state.lock (like the stall cycle), so a
                # pause cannot commit between this check and the disconnect.
                pstate["native_stall_cycled_episode"] = episode
                pstate["stale_identity_retry_used"] = True
                self._save_observed_state(data, req.name, pstate)
                raw = cancel_fn(req.profile_name)
                res: dict[str, Any] = raw if isinstance(raw, dict) else {}
                if res.get("error_code") == "not_waiting_for_identity":
                    # The adapter's own guard read refused: the sign-in ended
                    # by itself and no disconnect was sent, so this was not
                    # the incident's recovery. Hand the claim back; the fresh
                    # read below takes the normal path.
                    pstate.pop("native_stall_cycled_episode", None)
                    pstate.pop("stale_identity_retry_used", None)
                else:
                    cancel_ok = bool(res.get("ok"))
                    self.store.record_event(
                        data,
                        "stale_identity_cancelled",
                        req.name,
                        (
                            f"Cancelled {cancelled_what}"
                            if cancel_ok
                            else f"Failed to cancel {cancelled_what}"
                        ),
                    )
                    # Release the breaker only on a confirmed disconnect, like
                    # every other native-only release. Anything else leaves it
                    # open with its recovery spent, and the read below alerts
                    # if the sign-in is somehow still there.
                    if (
                        cancel_ok
                        and str(adapter.observe(req.profile_name).get("status", "Unknown"))
                        in _DISCONNECTED
                    ):
                        self._clear_breaker(pstate, keep_cycle_marker=True)
                        # _clear_breaker resets the cancel-and-retry budget
                        # (a cleared breaker normally ends the incident); this
                        # incident has just used it.
                        pstate["stale_identity_retry_used"] = True
                        self.store.record_event(
                            data,
                            "breaker_cleared",
                            req.name,
                            "Unattended sign-in cancelled with a confirmed disconnect; "
                            "retrying once",
                        )
                        released = True
                self._save_observed_state(data, req.name, pstate)

        rep, current = self._observe(req, track_recovery=True)
        if released and rep.verdict == "disconnected" and rep.vendor_status in _DISCONNECTED:
            rep.detail = cancelled_detail
            return rep, current, True
        return rep, current, False

    def _maybe_cancel_stale_identity(
        self, req: ProfileRequirement, observed: tuple[Any, ...]
    ) -> ProbeReport | None:
        """Cancel a stale ``WaitingForIdentity`` on an open identity breaker (>= 180s).

        Runs only while ``ensure()`` holds the host transaction lock. Unblocks
        sibling profiles without clearing ``breaker_open`` (preventing retry
        loops on real MFA prompts) and never interrupts a fresher manual login.
        """
        adapter = self.adapters.get(req.provider)
        cancel_fn = (
            getattr(adapter, "cancel_waiting_for_identity", None) if adapter is not None else None
        )
        if adapter is None or not callable(cancel_fn):
            return None

        pstate_now = self._profile_state(self.store.load(), req.name)
        if (
            self._observation_identity(pstate_now) != observed
            or pstate_now.get("paused")
            or not pstate_now.get("breaker_open")
            or pstate_now.get("breaker_cause")
            not in (_BreakerCause.IDENTITY, _BreakerCause.IDENTITY_LOCKED)
        ):
            return None

        now = self.now_fn()
        anchor_raw = pstate_now.get("identity_breaker_since") or pstate_now.get("tripped_at")
        tripped = parse_iso_timestamp(anchor_raw)
        if tripped is None or tripped.tzinfo is None:
            return None
        now_cmp = now if now.tzinfo is not None else now.replace(tzinfo=dt.timezone.utc)
        if now_cmp - tripped < _STALE_IDENTITY_CANCEL_AFTER:
            return None

        episode_key = str(
            pstate_now.get("breaker_episode") or pstate_now.get("tripped_at") or "open"
        )
        if pstate_now.get("stale_identity_cancelled_episode") == episode_key:
            return None

        fresh_obs = adapter.observe(req.profile_name)
        if str((fresh_obs or {}).get("status", "")) != "WaitingForIdentity":
            return None

        # Fresh manual login guard: if the vendor reports an updated_at younger
        # than _STALE_IDENTITY_CANCEL_AFTER, a human may have just started a
        # manual login in AWS VPN Client GUI; leave it untouched.
        raw_updated = fresh_obs.get("updated_at") if isinstance(fresh_obs, dict) else None
        updated = parse_iso_timestamp(raw_updated if isinstance(raw_updated, str) else None)
        if updated is not None:
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=dt.timezone.utc)
            fresh_now = self.now_fn()
            fresh_now_cmp = (
                fresh_now
                if fresh_now.tzinfo is not None
                else fresh_now.replace(tzinfo=dt.timezone.utc)
            )
            if fresh_now_cmp - updated < _STALE_IDENTITY_CANCEL_AFTER:
                return None

        # Re-check control state right before invoking disconnect so a concurrent
        # pause or breaker reset during adapter.observe() aborts cancellation.
        pstate_pre = self._profile_state(self.store.load(), req.name)
        if (
            self._observation_identity(pstate_pre) != observed
            or pstate_pre.get("paused")
            or not pstate_pre.get("breaker_open")
        ):
            return self._observe(req, track_recovery=True)[0]

        cancel_res = cancel_fn(req.profile_name)
        cancel_ok = bool(isinstance(cancel_res, dict) and cancel_res.get("ok"))

        with self.store.state_lock():
            data = self.store.load()
            pstate = self._profile_state(data, req.name)
            if (
                self._observation_identity(pstate) == observed
                and not pstate.get("paused")
                and pstate.get("breaker_open")
            ):
                pstate["stale_identity_cancelled_episode"] = episode_key
                pstate.pop("connect_failed_before_identity", None)
                self.store.record_event(
                    data,
                    "stale_identity_cancelled",
                    req.name,
                    (
                        "Cancelled stale WaitingForIdentity on open identity breaker"
                        if cancel_ok
                        else "Failed to cancel stale WaitingForIdentity on open identity breaker"
                    ),
                )
                self._save_observed_state(data, req.name, pstate)

        return self._observe(req, track_recovery=True)[0]

    def _identity_retry_open(self, pstate: dict[str, Any], observed: tuple[Any, ...]) -> bool:
        """Return True while this handoff may still use the incident's one cancel-and-retry."""
        return bool(
            self._observation_identity(pstate) == observed
            and not pstate.get("paused")
            and not pstate.get("breaker_open")
            and not pstate.get("stale_identity_retry_used")
        )

    @staticmethod
    def _attempt_began(obs: dict[str, Any]) -> dt.datetime | None:
        """Return when the observed connection attempt began, or ``None`` if unusable.

        AWS VPN Client reports the attempt's ``updated_at``; during a pending
        sign-in it stays at the attempt's start (2026-12-17: still 07:39:55 two
        minutes into the attempt). A missing or unparseable value, or one
        without a UTC offset, is unusable: a naive local time read as UTC
        would make a fresh sign-in look hours old.
        """
        raw_began = obs.get("updated_at")
        began = parse_iso_timestamp(raw_began if isinstance(raw_began, str) else None)
        if began is None or began.tzinfo is None:
            return None
        return began

    def _unattended_signin(
        self, adapter: VpnProviderAdapter, req: ProfileRequirement
    ) -> tuple[str, str] | None:
        """Return ``(event description, report detail)`` if a live sign-in is provably unattended.

        Costs one extra ``observe`` only at an elapsed cutoff of a sign-in this
        ``ensure()`` call did not request; that read also re-verifies the live
        status. See ``_unattended_evidence`` for the two kinds of evidence.
        """
        obs = adapter.observe(req.profile_name)
        if not isinstance(obs, dict) or str(obs.get("status", "")) != "WaitingForIdentity":
            return None
        began = self._attempt_began(obs)
        return None if began is None else self._unattended_evidence(began)

    def _unattended_evidence(self, began: dt.datetime) -> tuple[str, str] | None:
        """Return ``(event description, report detail)`` for a sign-in nobody is attending.

        ``began`` is the attempt time of a sign-in just read as
        ``WaitingForIdentity``. An auth timeout alone says nothing about
        whether a person is needed; either of these does prove nobody is
        completing the sign-in, so one cancel and one normal reconnect are
        safe (both incidents' retries signed in unaided, in 4.1s and 4.2s):

        (a) It began before the host's last wake. A system sleep suspended it
            and its browser hand-off may never have run (2026-12-16). The wake
            stamp alone is the signal, on purpose. It needs no sleep stamp: a
            sign-in that already existed at the wake was necessarily suspended
            across the sleep before it, wherever in the sleep transition it
            started. The lock screen cannot stand in for it: it is sampled
            only at the cutoff, and in that incident it was already unlocked
            by then.
        (b) There has been no keyboard or mouse input from
            ``_UNATTENDED_SIGNIN_INPUT_LEAD_S`` before it began until now
            (2026-12-17: AWS VPN Client started the sign-in itself after 6.5h
            without input, on a Mac that had not slept). The lead, not just
            "no input since it began", rules out a person who clicked Connect
            and is approving on a phone.

        A sign-in with neither has been awake the whole time with someone
        possibly at the Mac, so it keeps the breaker at the cutoff and the
        180s stale rule untouched. Anything short of positive evidence returns
        ``None``: no wake time (off macOS, probe failure) or one after ``now``
        (clock rollback); an idle time that is unknown, negative or not
        finite; an attempt time after ``now``; a clock without a UTC offset.
        """
        woke = self.last_wake_fn()
        # Idle is read before the clock, so the last-input instant computed
        # from them can only err later (towards "someone was here").
        idle_s = self.idle_fn()
        now = self.now_fn()
        if now.tzinfo is None:
            return None
        if isinstance(woke, dt.datetime) and woke.tzinfo is not None and began < woke <= now:
            return (
                "WaitingForIdentity that began before the last system wake "
                f"(began={began.isoformat()} woke={woke.isoformat()})",
                _CANCELLED_ASLEEP_IDENTITY_DETAIL,
            )
        if (
            isinstance(idle_s, bool)
            or not isinstance(idle_s, (int, float))
            or not math.isfinite(idle_s)
            or idle_s < 0
            or began > now
        ):
            return None
        try:
            last_input = now - dt.timedelta(seconds=float(idle_s))
        except OverflowError:
            return None
        if last_input > began - dt.timedelta(seconds=_UNATTENDED_SIGNIN_INPUT_LEAD_S):
            return None
        return (
            "WaitingForIdentity with no keyboard or mouse input since before it began "
            f"(began={began.isoformat()} last_input={last_input.isoformat(timespec='seconds')})",
            _CANCELLED_UNATTENDED_IDENTITY_DETAIL,
        )

    def _await_identity(
        self,
        req: ProfileRequirement,
        timeout_s: float,
        observed: tuple[Any, ...],
        *,
        adopted: bool = False,
    ) -> ProbeReport:
        """Wait out one sign-in; at the deadline trip the breaker or cancel-and-retry once.

        ``adopted`` marks a ``WaitingForIdentity`` this ``ensure()`` found in
        flight rather than requested. Only an adopted sign-in can be one that
        nobody is attending without this coordinator knowing why (a requested
        one just had its browser hand-off opened for a person), so only it
        consults ``_unattended_signin``.
        """
        deadline = self.monotonic_fn() + max(0.0, timeout_s)
        last_status = "WaitingForIdentity"
        while True:
            # Preserve connect_failed_before_identity on a pre-deadline drop to
            # NotConnected here so observation_revision stays equal to observed
            # and the identity_cutoff branch below trips the breaker cleanly.
            # Likewise keep the incident's spent-recovery markers on Connected
            # so the revision still matches and the success below records
            # connect_succeeded (and clears them with it). Without that, the
            # reconnect after an unattended sign-in cancel, which carries both
            # markers, would leave the one-cycle marker set while Connected.
            rep, current = self._observe(
                req,
                track_recovery=True,
                clear_orphan_on_disconnect=False,
                clear_retry_markers_on_connected=False,
            )
            # Only the admitted handoff may use this deadline. A newer control
            # revision or tracked native phase has superseded it.
            if current != observed or rep.paused or rep.breaker_open or rep.verdict == "recovering":
                return rep
            if rep.verdict in ("ready", "connected_unverified", "degraded"):
                self._record_connect_succeeded(req, rep.verdict)
                return rep
            if rep.vendor_status in _IDENTITY_FAILURES:
                last_status = rep.vendor_status
            elapsed = self.monotonic_fn() >= deadline
            if elapsed or rep.vendor_status in _DISCONNECTED:
                cutoff_observed = observed
                if elapsed and rep.vendor_status == "WaitingForIdentity":
                    adapter = self.adapters.get(req.provider)
                    cancel_fn = (
                        getattr(adapter, "cancel_waiting_for_identity", None)
                        if adapter is not None
                        else None
                    )
                    pstate_now = self._profile_state(self.store.load(), req.name)
                    # (what was cancelled, report detail) when this timeout may
                    # be answered with one cancel and one retry instead of the
                    # breaker. All causes share stale_identity_retry_used, so
                    # an incident gets at most one such retry in total, across
                    # restarts, until Connected, reset-breaker, resume, --force
                    # or one of the two automatic breaker clears (native-only
                    # release, post-unlock retry) ends it.
                    retry: tuple[str, str] | None = None
                    if (
                        adapter is not None
                        and callable(cancel_fn)
                        and self._identity_retry_open(pstate_now, observed)
                    ):
                        if pstate_now.get("connect_failed_before_identity") is True:
                            retry = (
                                "orphaned WaitingForIdentity after failed CLI connect",
                                _CANCELLED_ORPHAN_IDENTITY_DETAIL,
                            )
                        elif adopted and req.allow_auto_reconnect:
                            # Observe-only profiles get no automatic reconnect,
                            # so cancelling for one would only drop the sign-in.
                            unattended = self._unattended_signin(adapter, req)
                            # That read queried the vendor, so a pause, reset
                            # or breaker may have committed meanwhile: re-read
                            # control state before the cancel can act on it.
                            if unattended is not None and self._identity_retry_open(
                                self._profile_state(self.store.load(), req.name), observed
                            ):
                                retry = unattended
                    if retry is not None and callable(cancel_fn):
                        cancelled_what, cancelled_detail = retry
                        cancel_res = cancel_fn(req.profile_name)
                        cancel_ok = bool(isinstance(cancel_res, dict) and cancel_res.get("ok"))
                        cas_matched = False
                        with self.store.state_lock():
                            data = self.store.load()
                            pstate = self._profile_state(data, req.name)
                            if (
                                self._observation_identity(pstate) == observed
                                and not pstate.get("paused")
                                and not pstate.get("breaker_open")
                            ):
                                pstate.pop("connect_failed_before_identity", None)
                                pstate["stale_identity_retry_used"] = True
                                self.store.record_event(
                                    data,
                                    "stale_identity_cancelled",
                                    req.name,
                                    (
                                        f"Cancelled {cancelled_what}"
                                        if cancel_ok
                                        else f"Failed to cancel {cancelled_what}"
                                    ),
                                )
                                self._save_observed_state(data, req.name, pstate)
                                cas_matched = True
                        rep, current = self._observe(req, track_recovery=True)
                        if not cas_matched:
                            return rep
                        if (
                            cancel_ok
                            and rep.verdict == "disconnected"
                            and rep.vendor_status in _DISCONNECTED
                        ):
                            rep.detail = cancelled_detail
                            return rep
                        if rep.verdict in ("ready", "connected_unverified", "degraded"):
                            self._record_connect_succeeded(req, rep.verdict)
                            return rep
                        if rep.verdict in ("recovering", "paused") or rep.breaker_open:
                            return rep
                        cutoff_observed = current
                        if rep.vendor_status in _IDENTITY_FAILURES:
                            last_status = rep.vendor_status

                locked = self.lock_screen_fn()
                reason = (
                    f"Auth did not complete within {timeout_s:.0f}s (last={last_status}, "
                    f"screen_locked={locked}); likely IdP login/MFA or lock-screen prompt required"
                )
                rep, current = self._observe(
                    req,
                    track_recovery=True,
                    identity_cutoff=_IdentityCutoff(
                        cutoff_observed, reason, elapsed, screen_locked=locked
                    ),
                )
                if elapsed or current != cutoff_observed or rep.vendor_status == "Connected":
                    return rep
                # A transient disconnect did not end the handoff. Keep the same
                # deadline instead of timing out an in-flight or unreadable login.
            remaining = deadline - self.monotonic_fn()
            if remaining > 0:
                self.sleep_fn(min(1.0, remaining))

    def _record_connect_succeeded(self, req: ProfileRequirement, verdict: str) -> None:
        def _mutate(data: dict[str, Any]) -> None:
            # Connected ends the incident: a later stall may be cycled again,
            # and a later unattended sign-in may be cancelled and retried again.
            pstate = data["profiles"].get(req.name)
            if isinstance(pstate, dict):
                pstate.pop("native_stall_cycled_episode", None)
                pstate.pop("stale_identity_retry_used", None)
            self.store.record_event(data, "connect_succeeded", req.name, f"verdict={verdict}")

        self.store.update(_mutate)

    def _notify(
        self,
        title: str,
        body: str,
        key: str,
        *,
        episode: str = "",
        desktop_notification: bool = True,
    ) -> bool:
        # Injected notifiers use the established three-argument callback contract.
        if self.notify_fn is not None:
            return self.notify_fn(title, body, key)
        return notify_vpn_incident(
            self.store.config_dir,
            title,
            body,
            key,
            episode=episode,
            desktop_notification=desktop_notification,
        )

    def check_pre_expiry_warning(self, req: ProfileRequirement, rep: ProbeReport) -> bool:
        """Record a pre-expiry alert in the inbox AT MOST ONCE per ``(profile, connected_since)``.

        The reminder is inbox-only: it does not send an OS desktop notification.
        """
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
        # The supervisor reconnects on its own at session timeout, so the
        # routine pre-expiry reminder stays in the inbox without popping an OS
        # notification every hour.
        self._notify(title, body, key, desktop_notification=False)
        return True

    def set_paused(self, name: str, paused: bool) -> None:
        def _mutate(data: dict[str, Any]) -> None:
            pstate = data["profiles"].setdefault(name, {})
            if not isinstance(pstate, dict):
                pstate = {}
                data["profiles"][name] = pstate
            pstate["paused"] = paused
            pstate["observation_revision"] = uuid.uuid4().hex
            pstate.pop("identity_pending_reason", None)
            pstate.pop("identity_pending_locked", None)
            pstate.pop("transient_connect_failures", None)
            pstate.pop("lock_screen_retry_used", None)
            if paused:
                pstate.pop("native_recovery_since", None)
                pstate.pop("connect_failed_before_identity", None)
            else:
                pstate.pop("stale_identity_retry_used", None)
                pstate.pop("stale_identity_cancelled_episode", None)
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
            pstate["observation_revision"] = uuid.uuid4().hex
            self.store.record_event(data, "breaker_reset", name, "operator reset")

        self.store.update(_mutate)


def build_coordinator(
    config_dir: Path | str,
    *,
    transaction_lock_path: Path | str | None = None,
    supervised: bool = False,
) -> VpnCoordinator:
    """Construct the standard :class:`VpnCoordinator` for ``config_dir``."""
    return VpnCoordinator(
        store=StateStore(config_dir, transaction_lock_path=transaction_lock_path),
        adapters={
            "aws-vpn-client": AwsVpnClientAdapter(),
            "tailscale": TailscaleAdapter(),
        },
        supervised=supervised,
    )
