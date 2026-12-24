"""Unit tests for ``lop vpn`` (settings, probes, coordinator, service, CLI).

The native cutoff regressions advance a synthetic clock with a fake vendor;
check fresh recovery and control races without a VPN command or real waiting.
The inbox test uses a temporary store and a stubbed desktop fallback, not a
live app or notification delivery claim.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import plistlib
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from local_operator import cli as root_cli
from local_operator import launchd, procname, settings_io, supervisors
from local_operator.config import ConfigManager
from local_operator.notifications.store import VPN_SESSION_ID, NotificationStore
from local_operator.vpn import arguments as vpn_arguments
from local_operator.vpn import cli as vpn_cli
from local_operator.vpn import coordinator as vpn_coordinator
from local_operator.vpn import install as vpn_install
from local_operator.vpn import probes as vpn_probes
from local_operator.vpn import providers as vpn_providers
from local_operator.vpn import service as vpn_service
from local_operator.vpn import state as vpn_state
from local_operator.vpn.coordinator import VpnCoordinator
from local_operator.vpn.settings import (
    DEFAULT_VPN_DEFER_WHILE_ACTIVE_S,
    DEFAULT_VPN_ENABLED,
    DEFAULT_VPN_PREVENT_IDLE_SLEEP,
    DEFAULT_VPN_PROFILES,
    ProfileMetadata,
    ProfileRequirement,
    VpnSettings,
    build_requirements,
    load_profile_metadata,
    save_profile_metadata,
)
from local_operator.vpn.state import StateStore, sanitize_detail

_REAL_DEFAULT_TXN_LOCK_PATH = vpn_state.default_transaction_lock_path
_REAL_READ_SYSCTL_TIMEVAL = vpn_probes._read_sysctl_timeval


@pytest.fixture(autouse=True)
def _isolate_vpn_transaction_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests off the host-wide per-user lock unless explicitly testing it."""
    monkeypatch.setattr(
        vpn_state,
        "default_transaction_lock_path",
        lambda: tmp_path / "isolated-vpn-txn.lock",
    )


@pytest.fixture(autouse=True)
def _no_host_wake_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the default wake probe off this host's real ``kern.waketime``.

    A coordinator built without ``last_wake_fn`` would otherwise compare fake
    attempt timestamps with whenever the machine running the suite last woke,
    so the same test could take a different branch on a Mac than on CI.
    """
    monkeypatch.setattr(vpn_probes, "_read_sysctl_timeval", lambda _name: None)


class FakeAdapter:
    """Scriptable VPN provider adapter for deterministic coordinator tests."""

    provider_name = "aws-vpn-client"

    def __init__(
        self,
        statuses: list[dict[str, Any]],
        *,
        connect_result: dict[str, Any] | None = None,
        connect_results: list[dict[str, Any]] | None = None,
    ) -> None:
        self._statuses = list(statuses)
        self._connect_results = (
            list(connect_results)
            if connect_results is not None
            else [connect_result or {"ok": True, "status": "WaitingForIdentity"}]
        )
        self.observe_calls: list[str] = []
        self.connect_calls: list[str] = []

    def observe(self, profile_name: str) -> dict[str, Any]:
        self.observe_calls.append(profile_name)
        if len(self._statuses) > 1:
            return self._statuses.pop(0)
        return self._statuses[0]

    def request_connect(self, profile_name: str) -> dict[str, Any]:
        self.connect_calls.append(profile_name)
        if len(self._connect_results) > 1:
            return dict(self._connect_results.pop(0))
        return dict(self._connect_results[0])

    def discover_profiles(self) -> list[dict[str, Any]]:
        return [{"name": "Corp Prod", "provider": self.provider_name, "status": "Connected"}]


# ---------------------------------------------------------------------------
# 1. Settings & Metadata
# ---------------------------------------------------------------------------


def test_vpn_settings_defaults_are_strictly_off() -> None:
    settings = VpnSettings.from_values({})
    assert settings.enabled is False
    assert DEFAULT_VPN_ENABLED is False
    assert settings.profiles == DEFAULT_VPN_PROFILES == ""
    assert settings.defer_while_active_s == DEFAULT_VPN_DEFER_WHILE_ACTIVE_S == 3
    assert settings.prevent_idle_sleep is DEFAULT_VPN_PREVENT_IDLE_SLEEP is False
    assert settings.profile_list() == ()
    assert settings.is_active() is False


@pytest.mark.parametrize(
    "corrupt_enabled",
    [None, "garbage", "enabled", 2, -1, [], {}, object()],
)
def test_vpn_settings_enabled_fails_closed_on_corrupt_values(corrupt_enabled: Any) -> None:
    settings = VpnSettings.from_values(
        {"vpn": {"enabled": corrupt_enabled, "profiles": "Corp Prod"}}
    )
    assert settings.enabled is False
    assert settings.is_active() is False


def test_vpn_settings_parses_profiles_and_bounds() -> None:
    settings = VpnSettings.from_values(
        {
            "vpn": {
                "enabled": "yes",
                "profiles": " Corp Prod , Eng Staging , Corp Prod , ",
                "defer_while_active_s": 45,
                "prevent_idle_sleep": "on",
            }
        }
    )
    assert settings.enabled is True
    assert settings.profile_list() == ("Corp Prod", "Eng Staging")
    assert settings.defer_while_active_s == 45
    assert settings.prevent_idle_sleep is True
    assert settings.is_active() is True

    out_of_bounds = VpnSettings.from_values(
        {"vpn": {"defer_while_active_s": 9999, "enabled": True}}
    )
    assert out_of_bounds.defer_while_active_s == DEFAULT_VPN_DEFER_WHILE_ACTIVE_S

    bool_as_int = VpnSettings.from_values({"vpn": {"defer_while_active_s": True}})
    assert bool_as_int.defer_while_active_s == DEFAULT_VPN_DEFER_WHILE_ACTIVE_S


def test_profiles_work_out_of_the_box_and_merge_profiles_json(tmp_path: Path) -> None:
    settings = VpnSettings(enabled=True, profiles="Corp Prod, Eng Staging")
    # Without profiles.json: sensible defaults work immediately.
    reqs = build_requirements(tmp_path, settings)
    assert [r.name for r in reqs] == ["Corp Prod", "Eng Staging"]
    assert reqs[0].provider == "aws-vpn-client"
    assert reqs[0].session_timeout_hours == 24.0
    assert reqs[0].expected_cidrs == ()

    # With profiles.json: overrides merge cleanly (even by slug/case-insensitive key).
    save_profile_metadata(
        tmp_path,
        {
            "Corp Prod": ProfileMetadata(
                expected_cidrs=("10.100.0.0/16",),
                expected_dns_server="10.100.0.2",
                session_timeout_hours=12.0,
            ),
            "eng-staging": ProfileMetadata(
                expected_cidrs=("10.20.0.0/16",),
                expected_dns_server="10.200.0.2",
                warn_before_expiry_minutes=45.0,
            ),
        },
    )
    loaded = load_profile_metadata(tmp_path)
    assert "Corp Prod" in loaded
    merged = build_requirements(tmp_path, settings)
    assert merged[0].expected_cidrs == ("10.100.0.0/16",)
    assert merged[0].expected_dns_server == "10.100.0.2"
    assert merged[0].session_timeout_hours == 12.0
    assert merged[1].expected_dns_server == "10.200.0.2"
    assert merged[1].warn_before_expiry_minutes == 45.0


# ---------------------------------------------------------------------------
# 2. StateStore, Redaction & Single-Flight Lock
# ---------------------------------------------------------------------------


def test_state_store_redacts_secrets_and_bounds_events(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    data = store.load()
    assert not store.state_dir.exists(), "read-only load must not create vpn/"

    sanitized = sanitize_detail(
        "url=https://sso.example.com/auth?SAMLResponse=AAA&token=BBB "
        "Cookie=secretcookie Bearer eyJhbGciOi test"
    )
    assert "SAMLResponse" not in sanitized
    assert "secretcookie" not in sanitized
    assert "eyJhbGciOi" not in sanitized
    assert "<redacted" in sanitized

    for idx in range(130):
        store.record_event(data, "tick", "Corp Prod", f"event {idx}")
    store.save(data)

    reloaded = store.load()
    assert len(reloaded["events"]) == 100
    assert reloaded["events"][0]["detail"] == "event 30"
    assert reloaded["events"][-1]["detail"] == "event 129"


def test_state_store_single_flight_lock(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    fh1 = store.acquire_lock(non_blocking=True)
    assert fh1 is not None
    try:
        fh2 = store.acquire_lock(non_blocking=True)
        assert fh2 is None
    finally:
        store.release_lock(fh1)

    fh3 = store.acquire_lock(non_blocking=True)
    assert fh3 is not None
    store.release_lock(fh3)


# ---------------------------------------------------------------------------
# 3. Host Posture & Probes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ioreg_text", "expected"),
    [
        ('"IOConsoleLocked" = Yes', True),
        ('"CGSSessionScreenIsLocked"=Yes', True),
        ('"CGSSessionScreenIsLocked" = 1', True),
        ('"IOConsoleLocked" = No\n"CGSSessionScreenIsLocked"=No', False),
        ("", False),
    ],
)
def test_parse_ioreg_screen_locked_macos_27_formats(ioreg_text: str, expected: bool) -> None:
    assert vpn_probes.parse_ioreg_screen_locked(ioreg_text) is expected


def test_scutil_dns_parsing_cidr_normalization_and_version_check() -> None:
    sample = """
DNS configuration
resolver #1
  nameserver[0] : 10.200.0.2
  nameserver[1] : 1.1.1.1
resolver #2
  domain : internal.example
  nameserver[0] : 10.100.0.2
"""
    assert vpn_probes.parse_scutil_primary_resolvers(sample) == ["10.200.0.2", "1.1.1.1"]
    assert "10.20/16" in vpn_probes.normalize_cidr_for_netstat("10.20.0.0/16")
    assert "10/8" in vpn_probes.normalize_cidr_for_netstat("10.0.0.0/8")
    assert vpn_probes.aws_client_upgrade_recommended("6.0.3") is True
    assert vpn_probes.aws_client_upgrade_recommended("6.3.2") is True
    assert vpn_probes.aws_client_upgrade_recommended("6.3.3") is False
    assert vpn_probes.aws_client_upgrade_recommended("6.4.0") is False
    assert vpn_probes.aws_client_upgrade_recommended(None) is False


def test_notify_vpn_incident_writes_notification_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        vpn_probes,
        "send_desktop_notification",
        lambda title, msg, subtitle="lop vpn": desktop_calls.append((title, msg)) or True,
    )
    ok = vpn_probes.notify_vpn_incident(
        tmp_path,
        "VPN sign-in needed: Corp Prod",
        "MFA required",
        "vpn:needs-person:corp-prod",
    )
    assert ok is True
    assert len(desktop_calls) == 1

    store = NotificationStore(tmp_path)
    items, _cursor = store.list_items(state="unread", session_id=VPN_SESSION_ID)
    assert len(items) == 1
    assert items[0]["priority"] == "high"
    assert items[0]["key"] == "vpn:needs-person:corp-prod"
    assert items[0]["title"] == "VPN sign-in needed: Corp Prod"
    # Actionable alerts stay banner-eligible (the TUI/desktop banner ladder).
    banner_rows = store.undelivered(priority="high")
    assert [row["key"] for row in banner_rows] == ["vpn:needs-person:corp-prod"]


def test_notify_vpn_incident_desktop_notification_false_stays_in_inbox_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        vpn_probes,
        "send_desktop_notification",
        lambda title, msg, subtitle="lop vpn": desktop_calls.append((title, msg)) or True,
    )
    ok = vpn_probes.notify_vpn_incident(
        tmp_path,
        "VPN expiring soon: Corp Prod",
        "About 60 minutes left before the server session timeout.",
        "vpn:expiring:corp-prod",
        desktop_notification=False,
    )
    assert ok is True
    assert desktop_calls == []

    items, _cursor = NotificationStore(tmp_path).list_items(
        state="unread", session_id=VPN_SESSION_ID
    )
    assert [item["key"] for item in items] == ["vpn:expiring:corp-prod"]
    # Not banner-eligible: the TUI and desktop feed raise every unread high row
    # through undelivered(), so an inbox-only reminder must stay out of it.
    assert NotificationStore(tmp_path).undelivered(priority="high") == []

    # A later session's revision stays inbox-only too (suppress_banner on update).
    ok = vpn_probes.notify_vpn_incident(
        tmp_path,
        "VPN expiring soon: Corp Prod",
        "About 59 minutes left before the server session timeout.",
        "vpn:expiring:corp-prod",
        desktop_notification=False,
    )
    assert ok is True
    assert desktop_calls == []
    items, _cursor = NotificationStore(tmp_path).list_items(
        state="unread", session_id=VPN_SESSION_ID
    )
    assert [item["key"] for item in items] == ["vpn:expiring:corp-prod"]
    assert items[0]["revision"] == 2
    assert NotificationStore(tmp_path).undelivered(priority="high") == []


# ---------------------------------------------------------------------------
# 4. Provider Adapters
# ---------------------------------------------------------------------------


def test_aws_adapter_fixed_argv_and_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_argv: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_argv.append(list(argv))
        assert "--auth-user-pass" not in argv
        cmd = argv[1]
        if cmd == "list-profiles":
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps([{"profile-name": "Corp Prod"}, {"profile-name": "Eng Staging"}]),
                stderr="",
            )
        if cmd == "list-connections":
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    [{"profile-name": "Corp Prod", "connection-status": "Connected"}]
                ),
                stderr="",
            )
        if cmd == "get-connection-status":
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    {
                        "connection-status": "Connected",
                        "latest-connection-attempt": {
                            "updated-at": "2026-11-30T10:00:00+00:00",
                            "initiated-by": "User",
                            "details": {},
                        },
                    }
                ),
                stderr="",
            )
        if cmd == "connect":
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"status": "WaitingForIdentity"}), stderr=""
            )
        raise AssertionError(f"unexpected argv: {argv}")

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    adapter = vpn_providers.AwsVpnClientAdapter(cli_bin=tmp_path / "aws-vpn-client")

    discovered = adapter.discover_profiles()
    assert [p["name"] for p in discovered] == ["Corp Prod", "Eng Staging"]
    assert discovered[0]["status"] == "Connected"
    assert discovered[1]["status"] == "NotConnected"

    obs = adapter.observe("Corp Prod")
    assert obs["status"] == "Connected"
    assert obs["updated_at"] == "2026-11-30T10:00:00+00:00"

    conn = adapter.request_connect("Corp Prod")
    assert conn == {"ok": True, "status": "WaitingForIdentity"}
    assert seen_argv[-1] == [
        str(tmp_path / "aws-vpn-client"),
        "connect",
        "--profile-name",
        "Corp Prod",
    ]


def test_tailscale_adapter_is_observe_only(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps({"BackendState": "Running"}), stderr=""
        )

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    ts = vpn_providers.TailscaleAdapter()
    assert ts.observe("tailscale")["status"] == "Connected"
    res = ts.request_connect("tailscale")
    assert res["ok"] is False
    assert "observe-only" in res["error"]


# ---------------------------------------------------------------------------
# 5. Coordinator State Machine & Safety Invariants
# ---------------------------------------------------------------------------


def _make_req(**overrides: Any) -> ProfileRequirement:
    base: dict[str, Any] = {
        "name": "Corp Prod",
        "profile_name": "Corp Prod",
        "provider": "aws-vpn-client",
        "expected_cidrs": ("10.100.0.0/16",),
        "expected_dns_server": "10.100.0.2",
        "session_timeout_hours": 12.0,
        "warn_before_expiry_minutes": 60.0,
    }
    base.update(overrides)
    return ProfileRequirement(**base)


def test_coordinator_detects_dns_shadowing_and_preserves_degraded_tunnel(tmp_path: Path) -> None:
    now = dt.datetime(2026, 11, 30, 12, 0, tzinfo=dt.timezone.utc)
    adapter = FakeAdapter([{"status": "Connected", "updated_at": "2026-11-30T10:00:00+00:00"}])
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.200.0.2"],  # Staging primary shadows Corp Prod's 10.100.0.2
        scoped_resolvers_fn=lambda: [],
        dns_probe_fn=lambda ip, host: ip == "10.100.0.2",
        now_fn=lambda: now,
    )
    rep = coord.probe(_make_req())
    assert rep.verdict == "ready"
    assert rep.dns_direct_ok is True
    assert rep.dns_shadowed is True
    assert any("/etc/resolver/" in w for w in rep.warnings)

    # Degraded (missing CIDR): ensure NEVER tears down or calls connect.
    degraded_coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        routes_fn=lambda: [],
        resolvers_fn=lambda: ["10.100.0.2"],
        dns_probe_fn=lambda *_: True,
        now_fn=lambda: now,
    )
    rep_deg = degraded_coord.ensure(_make_req())
    assert rep_deg.verdict == "degraded"
    assert adapter.connect_calls == []


def test_coordinator_focus_deferral_and_force_override(tmp_path: Path) -> None:
    clock = [0.0]

    def advance(s: float) -> None:
        clock[0] += s

    adapter = FakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "Connected", "updated_at": "2026-11-30T12:00:00+00:00"},
        ]
    )
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        idle_fn=lambda: 3.5,  # user actively typing
        lock_screen_fn=lambda: False,
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.100.0.2"],
        dns_probe_fn=lambda *_: True,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    deferred = coord.ensure(_make_req(), defer_while_active_s=20.0)
    assert deferred.verdict == "disconnected"
    assert "Deferred reconnect" in deferred.detail
    assert adapter.connect_calls == []

    # force=True ignores active-user deferral.
    forced = coord.ensure(_make_req(), defer_while_active_s=20.0, force=True, auth_timeout_s=5.0)
    assert forced.verdict == "ready"
    assert adapter.connect_calls == ["Corp Prod"]


# ---------------------------------------------------------------------------
# Bounded focus deferral (micro-pause after 120s, hard cap at 300s)
# ---------------------------------------------------------------------------

_FOCUS_DETAIL = "Deferred reconnect to avoid browser focus theft"
_CONNECTED_DETAIL = "Vendor reports Connected; no route, DNS, or canary probes configured"


class _FocusRig:
    """Fake clock, idle time and vendor state driving one long-lived coordinator."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        idle: float | None = 0.4,
        defer_on_unknown_idle: bool | None = None,
    ) -> None:
        self.clock = 0.0
        self.idle: float | None = idle
        self.state: dict[str, str] = {"Corp Prod": "NotConnected"}
        self.connect_calls: list[str] = []
        self.store = StateStore(tmp_path)
        rig = self

        class _Adapter:
            provider_name = "aws-vpn-client"

            def observe(self, profile_name: str) -> dict[str, Any]:
                return {"status": rig.state.get(profile_name, "NotConnected")}

            def request_connect(self, profile_name: str) -> dict[str, Any]:
                rig.connect_calls.append(profile_name)
                rig.state[profile_name] = "Connected"
                return {"ok": True, "status": "Connected"}

            def discover_profiles(self) -> list[dict[str, Any]]:
                return []

        def _sleep(seconds: float) -> None:
            rig.clock += seconds

        self.coord = VpnCoordinator(
            store=self.store,
            adapters={"aws-vpn-client": _Adapter()},
            notify_fn=lambda *_: True,
            idle_fn=lambda: rig.idle,
            lock_screen_fn=lambda: False,
            sleep_fn=_sleep,
            monotonic_fn=lambda: rig.clock,
            defer_on_unknown_idle=defer_on_unknown_idle,
        )

    def ensure(self, at: float, *, idle: Any = "keep", **kwargs: Any) -> Any:
        self.clock = at
        if idle != "keep":
            self.idle = idle
        kwargs.setdefault("defer_while_active_s", 20.0)
        return self.coord.ensure(
            ProfileRequirement(name="Corp Prod", profile_name="Corp Prod"),
            auth_timeout_s=2.0,
            **kwargs,
        )

    def episode(self) -> float | None:
        return self.coord._focus_deferral_since.get("Corp Prod")

    def last_connect_event(self) -> str:
        events = [e for e in self.store.load()["events"] if e["kind"] == "connect_requested"]
        return str(events[-1]["detail"])


def test_focus_deferral_cap_reconnects_active_user_after_300s(tmp_path: Path) -> None:
    rig = _FocusRig(tmp_path, idle=0.4)

    for at, idle in ((0.0, 0.4), (119.0, 3.5), (120.0, 2.9), (299.0, 0.4)):
        rep = rig.ensure(at, idle=idle)
        assert rep.verdict == "disconnected", at
        assert rep.detail.startswith(_FOCUS_DETAIL), at
        assert rig.episode() == 0.0
    assert rig.connect_calls == []

    rep = rig.ensure(300.0, idle=0.4)
    assert rig.connect_calls == ["Corp Prod"]
    assert rep.verdict == "connected_unverified"
    assert rep.detail == (
        "Reconnecting after 300s focus deferral cap (deferred 300s; user active 0.4s ago); "
        + _CONNECTED_DETAIL
    )
    assert "focus_escalation=cap deferred_s=300" in rig.last_connect_event()
    assert rig.episode() is None

    # The next drop starts a fresh episode: no instant re-escalation, and a
    # Connected poll in between leaves no annotation behind.
    assert rig.ensure(310.0).detail == _CONNECTED_DETAIL
    rig.state["Corp Prod"] = "NotConnected"
    rep = rig.ensure(400.0, idle=0.4)
    assert rep.detail.startswith(_FOCUS_DETAIL)
    assert rig.episode() == 400.0
    assert rig.connect_calls == ["Corp Prod"]


def test_focus_deferral_micro_pause_admits_reconnect_after_120s(tmp_path: Path) -> None:
    rig = _FocusRig(tmp_path, idle=0.2)
    assert rig.ensure(0.0).detail.startswith(_FOCUS_DETAIL)
    # Before 120s a micro-pause is not enough; after it, idle >= 3s is.
    assert rig.ensure(90.0, idle=10.0).detail.startswith(_FOCUS_DETAIL)
    assert rig.ensure(150.0, idle=2.99).detail.startswith(_FOCUS_DETAIL)
    assert rig.connect_calls == []

    rep = rig.ensure(180.0, idle=3.0)
    assert rig.connect_calls == ["Corp Prod"]
    assert rep.detail == (
        "Reconnecting on 3.0s input pause after 180s focus deferral (pause threshold 3s); "
        + _CONNECTED_DETAIL
    )
    assert "focus_escalation=micro_pause deferred_s=180" in rig.last_connect_event()
    assert rig.episode() is None


def test_focus_deferral_threshold_below_micro_pause_keeps_plain_admission(
    tmp_path: Path,
) -> None:
    # With a 2s threshold the micro-pause tier is min(2, 3) = 2s: the ordinary
    # threshold already admits, so no escalation wording or event field appears.
    rig = _FocusRig(tmp_path, idle=1.0)
    assert rig.ensure(0.0, defer_while_active_s=2.0).detail.startswith(_FOCUS_DETAIL)
    rep = rig.ensure(200.0, idle=2.0, defer_while_active_s=2.0)
    assert rig.connect_calls == ["Corp Prod"]
    assert rep.detail == _CONNECTED_DETAIL
    assert "focus_escalation" not in rig.last_connect_event()
    assert rig.episode() is None


def test_focus_deferral_cap_never_overrides_sibling_busy(tmp_path: Path) -> None:
    rig = _FocusRig(tmp_path, idle=0.1)
    rig.state["Sibling"] = "WaitingForIdentity"
    peers = ("Sibling",)

    assert rig.ensure(0.0, peer_profiles=peers).detail.startswith(_FOCUS_DETAIL)
    for at in (300.0, 330.0, 600.0):
        rep = rig.ensure(at, peer_profiles=peers)
        assert rep.verdict == "disconnected"
        # Controlled static detail, unannotated, so the peer_busy category holds.
        assert rep.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
        assert rig.episode() == 0.0, "the escalated episode must survive the sibling wait"
    assert rig.connect_calls == []

    rig.state["Sibling"] = "Connected"
    rep = rig.ensure(630.0, peer_profiles=peers)
    assert rig.connect_calls == ["Corp Prod"]
    assert rep.detail.startswith(
        "Reconnecting after 300s focus deferral cap (deferred 630s; user active 0.1s ago); "
    )
    assert rig.episode() is None


def test_focus_deferral_episode_resets_when_deferral_stops_applying(tmp_path: Path) -> None:
    rig = _FocusRig(tmp_path, idle=0.3)

    # Connected (or recovering) ends the episode.
    assert rig.ensure(0.0).detail.startswith(_FOCUS_DETAIL)
    rig.state["Corp Prod"] = "Reconnecting"
    assert rig.ensure(200.0).verdict == "recovering"
    assert rig.episode() is None
    rig.state["Corp Prod"] = "NotConnected"
    assert rig.ensure(250.0).detail.startswith(_FOCUS_DETAIL)
    assert rig.ensure(549.0).detail.startswith(_FOCUS_DETAIL)
    assert rig.episode() == 250.0

    # An idle pause past the threshold ends it even when the sibling check then
    # defers without connecting; the next active poll starts over.
    rig.state["Sibling"] = "Connecting"
    rep = rig.ensure(560.0, idle=25.0, peer_profiles=("Sibling",))
    assert rep.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    assert rig.episode() is None
    rig.state["Sibling"] = "Connected"
    rep = rig.ensure(600.0, idle=0.3, peer_profiles=("Sibling",))
    assert rep.detail.startswith(_FOCUS_DETAIL)
    assert rig.episode() == 600.0

    # force=True keeps bypassing deferral and ends the episode.
    rep = rig.ensure(610.0, force=True)
    assert rig.connect_calls == ["Corp Prod"]
    assert rep.detail == _CONNECTED_DETAIL
    assert rig.episode() is None


def test_focus_deferral_threshold_zero_never_defers(tmp_path: Path) -> None:
    rig = _FocusRig(tmp_path, idle=0.0)
    rep = rig.ensure(0.0, defer_while_active_s=0.0)
    assert rig.connect_calls == ["Corp Prod"]
    assert rep.detail == _CONNECTED_DETAIL
    assert "focus_escalation" not in rig.last_connect_event()
    assert rig.episode() is None


def test_focus_deferral_cap_bounds_unknown_idle(tmp_path: Path) -> None:
    rig = _FocusRig(tmp_path, idle=None, defer_on_unknown_idle=True)
    unknown = vpn_coordinator._UNKNOWN_IDLE_DEFER_DETAIL
    # No micro-pause tier without a readable idle time: only the cap admits.
    for at in (0.0, 120.0, 299.0):
        assert rig.ensure(at).detail == unknown
    assert rig.connect_calls == []

    rep = rig.ensure(300.0)
    assert rig.connect_calls == ["Corp Prod"]
    assert rep.detail == (
        "Reconnecting after 300s focus deferral cap "
        "(deferred 300s; macOS idle time unavailable); " + _CONNECTED_DETAIL
    )
    assert "idle_s=None focus_escalation=cap deferred_s=300" in rig.last_connect_event()


@pytest.mark.parametrize(
    ("threshold", "idle", "busy_peer", "connect"),
    [
        (None, 0.1, False, False),
        (None, 2.99, False, False),
        (None, 3.0, False, True),
        (None, 3.9, False, True),
        (None, 3.9, True, False),
        (20, 3.9, False, False),
        (45, 20.0, False, False),
        (0, 0.0, False, True),
    ],
)
def test_service_first_poll_respects_input_pause_and_busy_peer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    threshold: int | None,
    idle: float,
    busy_peer: bool,
    connect: bool,
) -> None:
    # Exercise the real settings path, not _FocusRig.ensure's explicit 20s threshold.
    cfg = ConfigManager(tmp_path / "cfg")
    profiles = "Corp Prod, Sibling" if busy_peer else "Corp Prod"
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], profiles)
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    if threshold is not None:
        settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.defer_while_active_s"], threshold)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    rig = _FocusRig(tmp_path / "state", idle=idle)
    if busy_peer:
        rig.state["Sibling"] = "Connecting"

    assert vpn_service.run_service(tmp_path / "cfg", iterations=1, coordinator=rig.coord) == 0
    assert rig.connect_calls == (["Corp Prod"] if connect else [])
    if connect:
        assert "focus_escalation" not in rig.last_connect_event()
    elif busy_peer:
        assert rig.episode() is None
    else:
        assert rig.episode() == 0.0


def test_service_reuses_coordinator_so_focus_cap_spans_polls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = ConfigManager(tmp_path / "cfg")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    rig = _FocusRig(tmp_path / "state", idle=0.4)

    def _poll_sleep(step: float) -> None:
        rig.clock += step

    # 30s polls at t=0..330: the 11th poll (t=300) reaches the cap.
    with caplog.at_level(logging.INFO, logger=vpn_service.__name__):
        rc = vpn_service.run_service(
            tmp_path / "cfg",
            interval_s=30.0,
            iterations=12,
            coordinator=rig.coord,
            sleep_fn=_poll_sleep,
        )
    assert rc == 0
    assert rig.connect_calls == ["Corp Prod"]
    assert caplog.messages == [
        "vpn [disconnected] Corp Prod (NotConnected): "
        f"{_FOCUS_DETAIL} (user active 0.4s ago < 3s threshold)",
        "vpn [connected_unverified] Corp Prod (Connected): Reconnecting after 300s focus "
        f"deferral cap (deferred 300s; user active 0.4s ago); {_CONNECTED_DETAIL}",
    ]


def test_service_log_key_strips_focus_escalation_prefix() -> None:
    def _rep(verdict: str, status: str, detail: str) -> vpn_coordinator.ProbeReport:
        return vpn_coordinator.ProbeReport(
            requirement="Alpha",
            profile_name="Alpha",
            provider="aws-vpn-client",
            verdict=verdict,
            vendor_status=status,
            detail=detail,
        )

    cap = "Reconnecting after 300s focus deferral cap (deferred 312s; user active 0.4s ago)"
    pause = "Reconnecting on 3.4s input pause after 125s focus deferral (pause threshold 3s)"
    orphan = vpn_coordinator._CANCELLED_ORPHAN_IDENTITY_DETAIL
    for prefix in (cap, pause):
        assert vpn_coordinator.strip_focus_escalation(f"{prefix}; {orphan}") == orphan
        assert vpn_coordinator.strip_focus_escalation(prefix) == ""
        assert vpn_service._log_state_key(
            _rep("disconnected", "NotConnected", f"{prefix}; {orphan}")
        ) == ("disconnected", "NotConnected", "cancelled_orphaned_identity")
        assert vpn_service._log_state_key(
            _rep("error", "Error", f"{prefix}; AWS VPN Client profile not found")
        ) == vpn_service._log_state_key(_rep("error", "Error", "AWS VPN Client profile not found"))
    # Ordinary details (including parenthesised ones) are left untouched.
    retry = "AWS VPN Client CLI timed out; retrying automatically (1/3)"
    assert vpn_coordinator.strip_focus_escalation(retry) == retry
    assert vpn_coordinator.strip_focus_escalation(_CONNECTED_DETAIL) == _CONNECTED_DETAIL


def test_coordinator_native_settle_and_single_saml_transaction(tmp_path: Path) -> None:
    clock = [0.0]

    def advance(s: float) -> None:
        clock[0] += s

    # Case 1: Native Reconnecting settles to Connected — NEVER calls connect.
    recovering_adapter = FakeAdapter(
        [
            {"status": "Reconnecting"},
            {"status": "Reconnecting"},
            {"status": "Connected", "updated_at": "2026-11-30T12:00:00+00:00"},
        ]
    )
    coord1 = VpnCoordinator(
        store=StateStore(tmp_path / "c1"),
        adapters={"aws-vpn-client": recovering_adapter},
        notify_fn=lambda *_: True,
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.100.0.2"],
        dns_probe_fn=lambda *_: True,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    rep1 = coord1.ensure(_make_req(), native_settle_s=5.0)
    assert rep1.verdict == "ready"
    assert recovering_adapter.connect_calls == []

    # Case 2: WaitingForIdentity already in flight — waits without spawning second SAML request.
    waiting_adapter = FakeAdapter(
        [
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "Connected", "updated_at": "2026-11-30T12:00:00+00:00"},
        ]
    )
    coord2 = VpnCoordinator(
        store=StateStore(tmp_path / "c2"),
        adapters={"aws-vpn-client": waiting_adapter},
        notify_fn=lambda *_: True,
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.100.0.2"],
        dns_probe_fn=lambda *_: True,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    rep2 = coord2.ensure(_make_req(), auth_timeout_s=5.0)
    assert rep2.verdict == "ready"
    assert waiting_adapter.connect_calls == []


def test_coordinator_native_recovery_stall_across_329_polls_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)
    elapsed = 0
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    # Vendor timestamps are not our first observation (and may be arbitrarily old).
    adapter = FakeAdapter(
        [{"status": "Connecting", "updated_at": "2000-01-01T00:00:00Z"}] * 3
        + [{"status": "Reconnecting"}]
    )
    alerts: list[str] = []
    writes: list[Path] = []
    save = StateStore.save

    def record_save(store: StateStore, data: dict[str, Any]) -> None:
        writes.append(store.state_file)
        save(store, data)

    monkeypatch.setattr(StateStore, "save", record_save)

    def restart() -> VpnCoordinator:
        return VpnCoordinator(
            store=StateStore(tmp_path),
            adapters={"aws-vpn-client": adapter},
            now_fn=lambda: start + dt.timedelta(seconds=elapsed),
            notify_fn=lambda _title, _body, key: alerts.append(key) or True,
        )

    coord = restart()
    verdicts = []
    for poll in range(329):
        elapsed = 30 * min(poll, 4) + 45 * max(poll - 4, 0)
        if poll == 2:
            coord = restart()
        verdicts.append(coord.ensure(req, native_settle_s=0).verdict)

    assert verdicts == ["recovering"] * 4 + ["needs_person"] * 325
    assert alerts == ["vpn:needs-person:example-vpn"]
    assert adapter.connect_calls == []
    assert adapter.observe_calls == [req.profile_name] * 330  # one fresh recheck at cutoff
    assert writes == [coord.store.state_file] * 2  # phase start and one breaker
    saved = coord.store.load()
    assert saved["profiles"][req.name]["native_recovery_since"] == start.isoformat()
    assert [event["kind"] for event in saved["events"]] == ["breaker_tripped"]


@pytest.mark.parametrize("late_status", ["NotConnected", "Disconnected"])
def test_coordinator_late_native_disconnect_resumes_only_when_idle(
    tmp_path: Path, late_status: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    peer = ProfileRequirement(name="Stable VPN", profile_name="Stable VPN")
    now = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)
    idle = 1.0
    store = StateStore(tmp_path)
    adapter = FakeAdapter([{"status": "Reconnecting"}])
    alerts: list[str] = []

    def restart() -> VpnCoordinator:
        return VpnCoordinator(
            store=store,
            adapters={"aws-vpn-client": adapter},
            now_fn=lambda: now,
            idle_fn=lambda: idle,
            lock_screen_fn=lambda: False,
            notify_fn=lambda _title, _body, key: alerts.append(key) or True,
        )

    coord = restart()
    assert coord.ensure(req, native_settle_s=0).verdict == "recovering"
    now += dt.timedelta(seconds=120)
    assert coord.ensure(req, native_settle_s=0).verdict == "needs_person"
    coord = restart()  # Eligibility must survive a daemon restart, not depend on reason copy.
    now += dt.timedelta(seconds=30)
    adapter._statuses = [{"status": late_status}]
    rep = coord.ensure(req, native_settle_s=0, defer_while_active_s=20)
    assert rep.verdict == "disconnected"
    assert "Deferred reconnect" in rep.detail
    assert adapter.connect_calls == []
    assert store.load()["profiles"][req.name]["breaker_open"] is True

    now += dt.timedelta(seconds=30)
    idle = 120.0
    adapter._statuses = [{"status": late_status}] * 2 + [{"status": "Connected"}]
    assert coord.ensure(req, native_settle_s=0, defer_while_active_s=20).verdict == (
        "connected_unverified"
    )
    assert coord.ensure(peer, native_settle_s=0).verdict == "connected_unverified"
    assert adapter.connect_calls == [req.profile_name]
    saved = store.load()
    assert peer.name not in saved["profiles"]
    assert [event["kind"] for event in saved["events"]] == [
        "breaker_tripped",
        "breaker_cleared",
        "connect_requested",
        "connect_succeeded",
    ]
    assert alerts == ["vpn:needs-person:example-vpn"]


def test_coordinator_native_breaker_keeps_incident_if_identity_appears_before_connect(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    now = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)
    store = StateStore(tmp_path)
    adapter = FakeAdapter([{"status": "Connecting"}])
    alerts: list[str] = []
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        now_fn=lambda: now,
        idle_fn=lambda: 1.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: pytest.fail("must not wait on a breaker that is already open"),
        notify_fn=lambda _title, _body, key: alerts.append(key) or True,
    )
    assert coord.ensure(req, native_settle_s=0).verdict == "recovering"
    now += dt.timedelta(seconds=120)
    assert coord.ensure(req, native_settle_s=0).verdict == "needs_person"
    original = store.load()
    for status in ("Error", "Unavailable", "Unknown", "Connecting", "Reconnecting"):
        adapter._statuses = [{"status": status}]
        assert coord.ensure(req, force=True, native_settle_s=0).breaker_open
        assert store.load() == original
    # A historical disconnect cannot authorize a connect if the final read is unknown.
    adapter._statuses = [{"status": "NotConnected"}, {"status": "Unknown"}]
    assert coord.ensure(req, force=True, native_settle_s=0).breaker_open
    assert not adapter.connect_calls
    # The final locked check can also show that the client has reached SSO.
    adapter._statuses = [{"status": "NotConnected"}, {"status": "WaitingForIdentity"}]
    rep = coord.ensure(req, force=True, native_settle_s=0, defer_while_active_s=20)
    assert rep.verdict == "needs_person" and rep.vendor_status == "WaitingForIdentity"
    after_identity = store.load()
    before = original["profiles"][req.name]
    after = after_identity["profiles"][req.name]
    assert before["breaker_cause"] != after["breaker_cause"]
    for field in ("breaker_episode", "tripped_at", "breaker_reason", "notified_incident"):
        assert after[field] == before[field]
    assert "native_recovery_since" not in after
    assert after_identity["events"] == original["events"]

    adapter._statuses = [{"status": "Disconnected"}]
    assert coord.ensure(req, native_settle_s=0).verdict == "needs_person"
    assert store.load() == after_identity
    assert not adapter.connect_calls
    adapter._statuses = [{"status": "Connected"}]
    assert coord.probe(req).verdict == "connected_unverified"
    assert not store.load()["profiles"][req.name]["breaker_open"]
    assert alerts == ["vpn:needs-person:example-vpn"]


@pytest.mark.parametrize(
    ("fresh_status", "control", "expected_verdict"),
    [
        ("Connected", None, "connected_unverified"),
        ("NotConnected", None, "disconnected"),
        ("Reconnecting", "pause", "paused"),
        ("Reconnecting", "reset", "recovering"),
    ],
)
def test_coordinator_native_cutoff_rechecks_vendor_and_control(
    tmp_path: Path, fresh_status: str, control: str | None, expected_verdict: str
) -> None:
    now = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    disconnection = [{"status": "NotConnected"}] * 2 + [{"status": "Connected"}]
    adapter = FakeAdapter(
        [{"status": "Reconnecting"}] * 2
        + [{"status": fresh_status}]
        + (disconnection if fresh_status == "NotConnected" else [])
    )
    idle = 1.0
    alerts: list[str] = []
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        now_fn=lambda: now,
        idle_fn=lambda: idle,
        lock_screen_fn=lambda: False,
        notify_fn=lambda _title, _body, key: alerts.append(key) or True,
    )
    observe = adapter.observe

    def observe_at_cutoff(profile: str) -> dict[str, Any]:
        status = observe(profile)
        if len(adapter.observe_calls) == 3:
            # The control operation commits while the fresh vendor query is in flight.
            if control == "pause":
                coord.set_paused(req.name, True)
            elif control == "reset":
                coord.reset_breaker(req.name)
        return status

    adapter.observe = observe_at_cutoff  # type: ignore[method-assign]
    assert coord.ensure(req, native_settle_s=0).verdict == "recovering"
    now += dt.timedelta(seconds=120)
    report = coord.ensure(req, native_settle_s=0, defer_while_active_s=20)
    assert report.verdict == expected_verdict
    assert report.vendor_status == fresh_status
    assert not (report.breaker_open or adapter.connect_calls or alerts)
    state = coord.store.load()["profiles"][req.name]
    if control == "reset":
        assert state["native_recovery_since"] == now.isoformat()
    else:
        assert "native_recovery_since" not in state
    if fresh_status == "NotConnected":
        assert "Deferred reconnect" in report.detail
        idle = 120.0
        assert coord.ensure(req).verdict == "connected_unverified"
        assert adapter.connect_calls == [req.profile_name]


@pytest.mark.parametrize("saved", ["invalid", "2029-12-01T00:00:00", "2030-01-01T00:00:30Z"])
def test_coordinator_invalid_or_rolled_back_native_start_gets_fresh_window(
    tmp_path: Path, saved: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    now = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)
    store = StateStore(tmp_path)
    store.update(lambda data: data["profiles"].update({req.name: {"native_recovery_since": saved}}))
    adapter = FakeAdapter([{"status": "Connecting"}])
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        now_fn=lambda: now,
        notify_fn=lambda *_: True,
    )
    assert coord.ensure(req, native_settle_s=0).verdict == "recovering"
    assert store.load()["profiles"][req.name]["native_recovery_since"] == now.isoformat()
    now += dt.timedelta(seconds=119)
    assert coord.ensure(req, native_settle_s=0).verdict == "recovering"
    now += dt.timedelta(seconds=1)
    assert coord.ensure(req, native_settle_s=0).verdict == "needs_person"
    assert not adapter.connect_calls


@pytest.mark.parametrize("gap", ["Error", "Unavailable", "Unknown"])
def test_coordinator_native_timer_survives_uncertain_vendor_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gap: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    start = now = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)
    cli_bin = tmp_path / "synthetic-vpn-client"
    store = StateStore(tmp_path)
    statuses = ["Reconnecting"]
    alerts: list[str] = []

    def vendor(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        # Exercise the real adapter's parsing, without starting a vendor process.
        assert argv == [
            str(cli_bin),
            "get-connection-status",
            "--profile-name",
            req.name,
            "--show-details",
        ]
        status = statuses.pop(0) if len(statuses) > 1 else statuses[0]
        if status == "Unavailable":
            raise FileNotFoundError(cli_bin)
        output = {"Error": "invalid JSON", "Unknown": "{}"}.get(
            status, json.dumps({"connection-status": status})
        )
        return subprocess.CompletedProcess(argv, 0, stdout=output, stderr="")

    monkeypatch.setattr(vpn_providers.subprocess, "run", vendor)
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": vpn_providers.AwsVpnClientAdapter(cli_bin)},
        now_fn=lambda: now,
        notify_fn=lambda _title, _body, key: alerts.append(key) or True,
    )
    assert coord.ensure(req, native_settle_s=0).verdict == "recovering"
    statuses[:] = [gap]
    for elapsed in (90, 120):
        now = start + dt.timedelta(seconds=elapsed)
        assert coord.ensure(req, native_settle_s=0).vendor_status == gap
        assert store.load()["profiles"][req.name]["native_recovery_since"] == start.isoformat()
        assert not store.load()["events"] and not alerts

    # Uncertainty also means a failed fresh cutoff check cannot trip.
    statuses[:] = ["Reconnecting", gap]
    assert coord.ensure(req, native_settle_s=0).vendor_status == gap
    assert store.load()["profiles"][req.name]["native_recovery_since"] == start.isoformat()
    assert not alerts
    statuses[:] = ["Reconnecting"]
    assert coord.ensure(req, native_settle_s=0).verdict == "needs_person"
    # Only a supervisor-driven coordinator holds the alert for the automatic
    # cycle; a directly built one alerts at the trip as before.
    assert alerts == ["vpn:needs-person:example-vpn"]
    assert "native_stall_alert_pending" not in store.load()["profiles"][req.name]


def test_coordinator_healthy_probe_ends_untripped_native_phase(tmp_path: Path) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    now = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)
    store = StateStore(tmp_path)
    adapter = FakeAdapter(
        [{"status": status} for status in ("Connecting", "Connected", "Reconnecting")]
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        now_fn=lambda: now,
        notify_fn=lambda *_: True,
    )
    assert coord.ensure(req, native_settle_s=0).verdict == "recovering"
    now += dt.timedelta(seconds=90)
    assert coord.probe(req).verdict == "connected_unverified"
    assert "native_recovery_since" not in store.load()["profiles"][req.name]
    now += dt.timedelta(seconds=90)
    assert coord.ensure(req, native_settle_s=0).verdict == "recovering"
    assert store.load()["profiles"][req.name]["native_recovery_since"] == now.isoformat()


def test_coordinator_open_breaker_does_not_wait_again_for_identity(tmp_path: Path) -> None:
    elapsed = 0.0

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    adapter = FakeAdapter([{"status": "WaitingForIdentity"}])
    alerts: list[str] = []
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        sleep_fn=advance,
        monotonic_fn=lambda: elapsed,
        now_fn=lambda: dt.datetime(2030, 1, 1, tzinfo=dt.UTC) + dt.timedelta(seconds=elapsed),
        lock_screen_fn=lambda: False,
        notify_fn=lambda _title, _body, key: alerts.append(key) or True,
    )
    assert coord.ensure(req, auth_timeout_s=2).verdict == "needs_person"
    saved = store.load()
    adapter.observe_calls.clear()
    for _ in range(3):
        assert coord.ensure(req, auth_timeout_s=3).verdict == "needs_person"

    assert elapsed == 2
    assert adapter.observe_calls == [req.profile_name] * 3
    assert coord.probe(req).verdict == "needs_person"
    assert not adapter.connect_calls
    assert store.load() == saved
    assert alerts == ["vpn:needs-person:example-vpn"]


@pytest.mark.parametrize("status", ["Connected", "Error", "Unavailable"])
def test_coordinator_probe_without_reconciliation_is_read_only(tmp_path: Path, status: str) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    coord = VpnCoordinator(
        store=store, adapters={"aws-vpn-client": FakeAdapter([{"status": status}])}
    )
    assert coord.probe(req).vendor_status == status
    assert not store.state_dir.exists()


def test_coordinator_delayed_connected_cannot_clear_new_auth_breaker(tmp_path: Path) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    adapter = FakeAdapter([{"status": "Connected"}, {"status": "WaitingForIdentity"}])
    alerts: list[str] = []
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        lock_screen_fn=lambda: False,
        notify_fn=lambda _title, _body, key: alerts.append(key) or True,
    )
    observe = adapter.observe
    sampled = threading.Event()
    delivered = threading.Event()

    def delayed_observation(profile: str) -> dict[str, Any]:
        status = observe(profile)
        if len(adapter.observe_calls) == 1:
            # AWS has sampled Connected but the result won't arrive until an
            # auth breaker opens. The control lock must be free in the meantime.
            sampled.set()
            assert delivered.wait(5)
        return status

    adapter.observe = delayed_observation  # type: ignore[method-assign]
    reports: list[bool] = []
    probe = threading.Thread(
        target=lambda: reports.append(coord.probe(req).breaker_open), daemon=True
    )
    probe.start()
    try:
        assert sampled.wait(5)
        assert coord.ensure(req, auth_timeout_s=0).verdict == "needs_person"
    finally:
        delivered.set()
        probe.join(5)
    assert not probe.is_alive()
    assert reports == [True]
    assert coord.ensure(req, auth_timeout_s=0).verdict == "needs_person"
    assert [e["kind"] for e in store.load()["events"]] == ["breaker_tripped"]
    assert len(alerts) == 1
    assert not adapter.connect_calls

    adapter._statuses = [{"status": "Connected"}]
    assert coord.probe(req).verdict == "connected_unverified"
    assert [e["kind"] for e in store.load()["events"]] == ["breaker_tripped", "breaker_cleared"]


@pytest.mark.parametrize(
    ("new_state", "verdict"),
    [
        ({"native_recovery_since": "2030-01-01T00:00:00+00:00"}, "recovering"),
        ({"breaker_open": True, "breaker_reason": "Legacy incident"}, "needs_person"),
    ],
)
def test_coordinator_delayed_connected_cannot_clear_legacy_state(
    tmp_path: Path, new_state: dict[str, Any], verdict: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    adapter = FakeAdapter([{"status": "Connected"}, {"status": "Reconnecting"}])
    coord = VpnCoordinator(store=store, adapters={"aws-vpn-client": adapter})
    observe = adapter.observe

    def delayed_observation(profile: str) -> dict[str, Any]:
        status = observe(profile)
        if len(adapter.observe_calls) == 1:
            # Simulate a writer that predates observation revisions.
            store.update(lambda data: data["profiles"].update({req.name: new_state}))
        return status

    adapter.observe = delayed_observation  # type: ignore[method-assign]
    assert coord.probe(req).verdict == verdict
    assert store.load() == {"profiles": {req.name: new_state}, "events": []}
    assert adapter.observe_calls == [req.name] * 2


@pytest.mark.parametrize("status", ["Connecting", "Reconnecting", "WaitingForIdentity", "Unknown"])
def test_coordinator_force_cannot_interrupt_in_flight_vendor_transaction(
    tmp_path: Path, status: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    state = {"breaker_open": True, "breaker_reason": "Existing incident", "notified_incident": True}
    store.update(lambda data: data["profiles"].update({req.name: state}))
    adapter = FakeAdapter([{"status": "NotConnected"}, {"status": status}])
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        idle_fn=lambda: 1.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: pytest.fail("must not wait again on an open breaker"),
        notify_fn=lambda *_: pytest.fail("must not alert again on an open breaker"),
    )
    # The preliminary snapshot looked disconnected. The command admission
    # still has to honor a newer native/SSO transaction.
    rep = coord.ensure(req, force=True, defer_while_active_s=20)
    assert rep.verdict == "needs_person" and rep.vendor_status == status
    assert coord.ensure(req, force=True).verdict == "needs_person"
    assert not adapter.connect_calls
    assert store.load() == {"profiles": {req.name: state}, "events": []}

    adapter._statuses = [{"status": "NotConnected"}] * 2 + [{"status": "Connected"}]
    coord.set_paused(req.name, True)
    assert coord.ensure(req, force=True).verdict == "paused"
    assert not adapter.connect_calls
    coord.set_paused(req.name, False)
    # An explicit force is still effective once there is no live transaction.
    adapter._statuses.insert(0, {"status": "NotConnected"})
    assert coord.ensure(req, force=True, defer_while_active_s=20).verdict == "connected_unverified"
    assert adapter.connect_calls == [req.profile_name]
    assert store.load()["profiles"][req.name]["breaker_open"] is False


def test_coordinator_does_not_trip_if_auth_finishes_at_deadline(tmp_path: Path) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    adapter = FakeAdapter([{"status": "WaitingForIdentity"}] * 2 + [{"status": "Connected"}])
    store = StateStore(tmp_path)
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        lock_screen_fn=lambda: False,
        notify_fn=lambda *_: pytest.fail("must not notify after Connected"),
    )
    rep = coord.ensure(req, auth_timeout_s=0)
    assert rep.verdict == "connected_unverified" and not rep.breaker_open
    assert not adapter.connect_calls
    assert store.load() == {"profiles": {}, "events": []}


@pytest.mark.parametrize(
    ("fresh_status", "verdict"),
    [
        ("NotConnected", "needs_person"),
        ("Disconnected", "needs_person"),
        ("WaitingForIdentity", "needs_person"),
        ("Connected", "connected_unverified"),
    ],
)
def test_coordinator_identity_error_at_cutoff_requires_fresh_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_status: str, verdict: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    adapter = FakeAdapter(
        [{"status": "WaitingForIdentity"}] * 3
        + [{"status": "Error", "error": "AWS VPN Client returned invalid JSON"}]
        + [{"status": fresh_status}]
    )
    ticks: list[float] = []
    monkeypatch.setattr(vpn_probes, "send_desktop_notification", lambda *_: False)
    store = StateStore(tmp_path)
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        lock_screen_fn=lambda: False,
        sleep_fn=ticks.append,
        monotonic_fn=lambda: sum(ticks),
    )

    rep = coord.ensure(req, auth_timeout_s=2)
    assert rep.verdict == verdict and rep.vendor_status == fresh_status
    assert ticks == [1.0, 1.0] and len(adapter.observe_calls) == 5
    assert not adapter.connect_calls
    trips = [event for event in store.load()["events"] if event["kind"] == "breaker_tripped"]
    inbox = NotificationStore(tmp_path)
    rows, _ = inbox.list_items(state="unread", session_id=VPN_SESSION_ID)
    if verdict == "needs_person":
        [row] = rows
        assert row["priority"] == "high" and row["revision"] == 1
        assert len(trips) == 1 and "Auth did not complete" in trips[0]["detail"]
        assert coord.ensure(req, auth_timeout_s=2).verdict == verdict
        assert not adapter.connect_calls
        assert inbox.list_items(state="unread", session_id=VPN_SESSION_ID)[0] == rows
    else:
        assert not trips and not rows


@pytest.mark.parametrize("control", ["pause", "reset"])
@pytest.mark.parametrize("persisted", [False, True])
def test_coordinator_identity_control_supersedes_a_delayed_disconnect(
    tmp_path: Path, control: str, persisted: bool
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    adapter = FakeAdapter(
        [{"status": "WaitingForIdentity"}] * 3
        + [{"status": "Error"}, {"status": "Unavailable" if persisted else "NotConnected"}]
    )
    ticks: list[float] = []
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        lock_screen_fn=lambda: False,
        sleep_fn=ticks.append,
        monotonic_fn=lambda: sum(ticks),
        notify_fn=lambda *_: pytest.fail("superseded identity handoff cannot alert"),
    )
    if persisted:
        assert coord.ensure(req, auth_timeout_s=2).verdict == "error"
        assert coord.store.load()["profiles"][req.name]["identity_pending_reason"]
        adapter._statuses = [{"status": "NotConnected"}]
    cutoff_read = 6 if persisted else 5
    observe = adapter.observe

    def delayed_observation(profile: str) -> dict[str, Any]:
        obs = observe(profile)
        if len(adapter.observe_calls) == cutoff_read:
            assert obs["status"] == "NotConnected"
            if control == "pause":
                coord.set_paused(req.name, True)
            else:
                coord.reset_breaker(req.name)
        return obs

    adapter.observe = delayed_observation  # type: ignore[method-assign]
    rep = coord.ensure(req, auth_timeout_s=2)
    assert rep.verdict == ("paused" if control == "pause" else "disconnected")
    state = coord.store.load()
    assert "identity_pending_reason" not in state["profiles"][req.name]
    assert [event["kind"] for event in state["events"]] == [
        "paused" if control == "pause" else "breaker_reset"
    ]
    assert len(adapter.observe_calls) == cutoff_read + 1 and not adapter.connect_calls


def test_identity_pending_diagnostics_do_not_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    settings_io.write_setting(ConfigManager(tmp_path), settings_io.BY_KEY["vpn.profiles"], req.name)
    adapter = FakeAdapter([{"status": "WaitingForIdentity"}, {"status": "Error"}])
    store = StateStore(tmp_path)
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        lock_screen_fn=lambda: False,
        notify_fn=lambda *_: pytest.fail("diagnostics must never open an identity incident"),
    )
    assert coord.ensure(req, auth_timeout_s=0).verdict == "error"
    pending = store.load()
    assert pending["profiles"][req.name]["identity_pending_reason"]
    monkeypatch.setattr(vpn_cli, "build_coordinator", lambda _: coord)
    monkeypatch.setattr(
        vpn_cli,
        "_host_posture",
        lambda _: {
            "aws_vpn_client_version": "6.3.3",
            "aws_client_upgrade_recommended": False,
            "service_state": "synthetic",
            "hid_idle_s": 120.0,
            "screen_locked": False,
            "scutil_primary_resolvers": [],
        },
    )
    adapter._statuses = [{"status": status} for status in ("NotConnected", "WaitingForIdentity")]

    for command, verdict in (("status", "disconnected"), ("doctor", "waiting_for_identity")):
        assert vpn_cli.main(_parse_vpn_args([command, "--json"]), config_dir=tmp_path) == 2
        [report] = json.loads(capsys.readouterr().out)["requirements"]
        assert report["verdict"] == verdict and not report["breaker_open"]
        assert store.load() == pending

    adapter._statuses = [{"status": "Connected"}]
    assert vpn_cli.main(_parse_vpn_args(["status", "--json"]), config_dir=tmp_path) == 0
    [report] = json.loads(capsys.readouterr().out)["requirements"]
    assert report["verdict"] == "connected_unverified"
    assert "identity_pending_reason" not in store.load()["profiles"][req.name]
    assert not adapter.connect_calls


def test_coordinator_distinct_breakers_update_same_inbox_row_and_make_it_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    adapter = FakeAdapter([{"status": "WaitingForIdentity"}])
    attempts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        vpn_probes, "send_desktop_notification", lambda t, b: attempts.append((t, b)) or False
    )

    def restart() -> VpnCoordinator:
        return VpnCoordinator(
            store=StateStore(tmp_path),
            adapters={"aws-vpn-client": adapter},
            # Distinct incidents must not depend on a different wall timestamp.
            now_fn=lambda: dt.datetime(2030, 1, 1, tzinfo=dt.UTC),
            lock_screen_fn=lambda: False,
        )

    coord = restart()
    inbox = NotificationStore(tmp_path)
    assert coord.ensure(req, auth_timeout_s=0).verdict == "needs_person"
    first_state = coord.store.load()["profiles"][req.name]
    rows, _ = inbox.list_items(state="unread", session_id=VPN_SESSION_ID)
    [first] = rows
    assert first["priority"] == "high" and first["key"] == "vpn:needs-person:example-vpn"
    assert first["read"] is False and first["revision"] == 1
    # Global VPN alerts have no conversation anchor; session presence is not
    # evidence they rendered. The inbox uses the explicit, revision-bound read.
    seen = inbox.seen(
        [first],
        session_id=VPN_SESSION_ID,
        input_at_ms=first["updated_at"] + 1,
        now=first["updated_at"] + 2,
        surface="tui",
    )
    assert seen.skipped == [{"id": first["id"], "reason": "anchor_mismatch"}]
    first_ref = (first["id"], first["revision"])
    assert inbox.apply("read", ids=[first_ref]).changed == [first["id"]]

    coord = restart()
    assert coord.ensure(req, auth_timeout_s=0).verdict == "needs_person"
    assert inbox.list_items(state="unread", session_id=VPN_SESSION_ID)[0] == []
    assert len(attempts) == 1
    assert coord.store.load()["profiles"][req.name] == first_state

    adapter._statuses = [{"status": "Connected"}, {"status": "WaitingForIdentity"}]
    assert coord.ensure(req).verdict == "connected_unverified"
    assert coord.ensure(req, auth_timeout_s=0).verdict == "needs_person"
    second_state = coord.store.load()["profiles"][req.name]
    assert second_state["tripped_at"] == first_state["tripped_at"]
    assert second_state["breaker_episode"] != first_state["breaker_episode"]
    [second], _ = inbox.list_items(state="unread", session_id=VPN_SESSION_ID)
    assert (second["id"], second["revision"], second["repeat_count"]) == (first["id"], 2, 2)
    assert second["read"] is False and second["priority"] == "high"
    assert attempts == [(first["title"], first["body_md"])] * 2
    assert (second["title"], second["body_md"]) == attempts[0]
    assert inbox.apply("read", ids=[first_ref]).skipped == [
        {"id": first["id"], "reason": "stale_revision"}
    ]
    assert len(inbox.list_items(state="unread", session_id=VPN_SESSION_ID)[0]) == 1
    assert not adapter.connect_calls


def test_coordinator_breaker_persistence_single_alert_and_autoclear(tmp_path: Path) -> None:
    clock = [0.0]

    def advance(s: float) -> None:
        clock[0] += s

    alerts: list[tuple[str, str, str]] = []
    req = _make_req()

    # Auth times out while screen is locked -> trips breaker & alerts once.
    failing_adapter = FakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
        ]
    )
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": failing_adapter},
        notify_fn=lambda t, b, k: alerts.append((t, b, k)) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: True,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    rep = coord.ensure(req, auth_timeout_s=2.0)
    assert rep.verdict == "needs_person"
    assert rep.breaker_open is True
    assert len(alerts) == 1
    assert len(failing_adapter.connect_calls) == 1

    # Fresh coordinator instance (simulates daemon restart while screen stays locked):
    # breaker persists, no repeat alert.
    restart_adapter = FakeAdapter([{"status": "NotConnected"}])
    coord_after_restart = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": restart_adapter},
        notify_fn=lambda t, b, k: alerts.append((t, b, k)) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: True,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    rep2 = coord_after_restart.ensure(req, auth_timeout_s=2.0)
    assert rep2.verdict == "needs_person"
    assert restart_adapter.connect_calls == []
    assert len(alerts) == 1

    # Manual reconnect observed -> breaker auto-clears!
    restored_adapter = FakeAdapter(
        [{"status": "Connected", "updated_at": "2026-11-30T12:00:00+00:00"}]
    )
    coord_restored = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": restored_adapter},
        notify_fn=lambda t, b, k: alerts.append((t, b, k)) or True,
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.100.0.2"],
        dns_probe_fn=lambda *_: True,
    )
    rep3 = coord_restored.probe(req)
    assert rep3.verdict == "ready"
    assert rep3.breaker_open is False
    saved = StateStore(tmp_path).load()
    assert saved["profiles"]["Corp Prod"]["breaker_open"] is False
    assert saved["profiles"]["Corp Prod"]["notified_incident"] is False


def test_coordinator_pre_expiry_warning_fires_once_per_session(tmp_path: Path) -> None:
    alerts: list[tuple[str, str, str]] = []
    connected_at = "2026-11-30T00:30:00+00:00"
    now = dt.datetime(2026, 11, 30, 12, 0, tzinfo=dt.timezone.utc)  # 11h30m elapsed of 12h cap
    req = _make_req(session_timeout_hours=12.0, warn_before_expiry_minutes=60.0)
    adapter = FakeAdapter([{"status": "Connected", "updated_at": connected_at}])
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda t, b, k: alerts.append((t, b, k)) or True,
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.100.0.2"],
        dns_probe_fn=lambda *_: True,
        now_fn=lambda: now,
    )
    rep = coord.probe(req)
    assert rep.verdict == "ready"
    assert coord.check_pre_expiry_warning(req, rep) is True
    assert coord.check_pre_expiry_warning(req, rep) is False
    assert len(alerts) == 1
    assert alerts[0][2] == "vpn:expiring:corp-prod"


def test_pre_expiry_warning_is_inbox_only_and_sends_no_os_notification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        vpn_probes,
        "send_desktop_notification",
        lambda title, msg, subtitle="lop vpn": desktop_calls.append((title, msg)) or True,
    )
    connected_at = "2026-11-30T00:30:00+00:00"
    now = dt.datetime(2026, 11, 30, 12, 0, tzinfo=dt.timezone.utc)  # 11h30m of 12h cap
    req = _make_req(session_timeout_hours=12.0, warn_before_expiry_minutes=60.0)
    adapter = FakeAdapter([{"status": "Connected", "updated_at": connected_at}])
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.100.0.2"],
        dns_probe_fn=lambda *_: True,
        now_fn=lambda: now,
    )
    rep = coord.probe(req)
    assert rep.verdict == "ready"
    assert coord.check_pre_expiry_warning(req, rep) is True
    # The routine pre-expiry reminder stays in the inbox but never pops an OS
    # notification through either the direct toast or the banner ladder.
    assert desktop_calls == []
    items, _cursor = NotificationStore(tmp_path).list_items(
        state="unread", session_id=VPN_SESSION_ID
    )
    assert [item["key"] for item in items] == ["vpn:expiring:corp-prod"]
    assert NotificationStore(tmp_path).undelivered(priority="high") == []
    assert coord.check_pre_expiry_warning(req, rep) is False


def test_coordinator_pause_never_reconnects_and_single_flight_skips(tmp_path: Path) -> None:
    adapter = FakeAdapter([{"status": "NotConnected"}])
    store = StateStore(tmp_path)
    coord = VpnCoordinator(store=store, adapters={"aws-vpn-client": adapter})
    req = _make_req()

    coord.set_paused("Corp Prod", True)
    rep_paused = coord.ensure(req)
    assert rep_paused.verdict == "paused"
    assert adapter.connect_calls == []

    coord.set_paused("Corp Prod", False)
    held = store.acquire_lock(non_blocking=True)
    assert held is not None
    try:
        rep_locked = coord.ensure(req)
        assert "already in flight" in rep_locked.detail
        assert adapter.connect_calls == []
    finally:
        store.release_lock(held)


# ---------------------------------------------------------------------------
# 6. Service Loop & Self-Retirement
# ---------------------------------------------------------------------------


def test_service_retires_cleanly_when_disabled_and_manages_caffeinate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The daemon owns its process handlers; this in-process test must not leave
    # them installed in a pytest worker that goes on to test Ctrl-C.
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    manager = ConfigManager(tmp_path)
    # Disabled by default -> immediate clean exit 0.
    assert vpn_service.run_service(tmp_path, iterations=5, sleep_fn=lambda _: None) == 0

    # Enable with prevent_idle_sleep=True and run 1 iteration, verify caffeinate started & reaped.
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.prevent_idle_sleep"], True)

    class FakeCaff:
        def __init__(self) -> None:
            self.terminated = False

        def poll(self) -> int | None:
            return 0 if self.terminated else None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

        def kill(self) -> None:
            self.terminated = True

    caffs: list[FakeCaff] = []
    adapter = FakeAdapter([{"status": "Connected", "updated_at": "2026-11-30T11:00:00+00:00"}])
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        routes_fn=lambda: [],
        resolvers_fn=lambda: [],
    )
    rc = vpn_service.run_service(
        tmp_path,
        iterations=1,
        coordinator=coord,
        sleep_fn=lambda _: None,
        caffeinate_factory=lambda: (
            caffs.append(FakeCaff()) or caffs[-1]  # type: ignore[return-value]
        ),
    )
    assert rc == 0
    assert len(caffs) == 1
    assert caffs[0].terminated is True


def test_service_logs_each_profile_transition_without_blocking_on_native_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(
        manager, settings_io.BY_KEY["vpn.profiles"], "Example VPN, Stable VPN"
    )
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    elapsed = 0.0

    def advance(step: float) -> None:
        nonlocal elapsed
        elapsed += step

    class ServiceAdapter(FakeAdapter):
        def observe(self, profile_name: str) -> dict[str, Any]:
            self.observe_calls.append(profile_name)
            status = (
                "Connected" if profile_name == "Stable VPN" or elapsed >= 150 else "Reconnecting"
            )
            return {"status": status}

    adapter = ServiceAdapter([])
    alerts: list[str] = []
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _title, _body, key: alerts.append(key) or True,
        now_fn=lambda: dt.datetime(2030, 1, 1, tzinfo=dt.UTC) + dt.timedelta(seconds=elapsed),
        monotonic_fn=lambda: elapsed,
        sleep_fn=lambda _: pytest.fail("native recovery must not consume service poll time"),
    )
    with caplog.at_level(logging.INFO, logger=vpn_service.__name__):
        assert (
            vpn_service.run_service(tmp_path, iterations=7, coordinator=coord, sleep_fn=advance)
            == 0
        )
    logs = [
        rec.message.split(":", 1)[0] for rec in caplog.records if rec.name == vpn_service.__name__
    ]
    assert logs == [
        "vpn [recovering] Example VPN (Reconnecting)",
        "vpn [connected_unverified] Stable VPN (Connected)",
        "vpn [needs_person] Example VPN (Reconnecting)",
        "vpn [connected_unverified] Example VPN (Connected)",
    ]
    assert adapter.observe_calls.count("Example VPN") == 8  # seven polls plus cutoff recheck
    assert adapter.observe_calls.count("Stable VPN") == 7
    assert alerts == ["vpn:needs-person:example-vpn"]
    assert not adapter.connect_calls


@pytest.mark.parametrize("opened", [False, True])
def test_service_logs_changed_sanitized_vendor_errors_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, opened: bool
) -> None:
    cfg = ConfigManager(tmp_path)
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Example VPN, Focus VPN")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    # Keep the focus profile deferred for all four reads (idle varies from 1s to 4s).
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.defer_while_active_s"], 20)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    cli_bin = tmp_path / "synthetic-vpn-client"
    store = StateStore(tmp_path)
    if opened:
        store.update(
            lambda data: data["profiles"].update(
                {req.name: {"breaker_open": True, "breaker_reason": "Previous auth timeout"}}
            )
        )
    saved = store.load()
    reads = 0

    def vendor(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        nonlocal reads
        assert argv[:3] == [str(cli_bin), "get-connection-status", "--profile-name"]
        assert len(argv) == 5 and argv[4] == "--show-details"
        if argv[3] == "Focus VPN":
            return subprocess.CompletedProcess(
                argv, 0, stdout='{"connection-status": "NotConnected"}', stderr=""
            )
        assert argv[3] == req.profile_name
        reads += 1
        raw = f"synthetic private vendor payload {reads}"
        if reads <= 2:
            return subprocess.CompletedProcess(argv, 1, stdout=raw, stderr=f"ProfileNotFound {raw}")
        return subprocess.CompletedProcess(argv, 0, stdout=raw, stderr="")

    monkeypatch.setattr(vpn_providers.subprocess, "run", vendor)
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": vpn_providers.AwsVpnClientAdapter(cli_bin)},
        idle_fn=lambda: float(reads),  # Each poll varies the active user's duration.
        notify_fn=lambda *_: pytest.fail("a vendor read error must not trip a breaker"),
    )
    with caplog.at_level(logging.INFO, logger=vpn_service.__name__):
        assert (
            vpn_service.run_service(
                tmp_path, iterations=4, coordinator=coord, sleep_fn=lambda _: None
            )
            == 0
        )
    assert reads == 4
    assert caplog.messages == [
        "vpn [error] Example VPN (Error): AWS VPN Client profile not found",
        "vpn [disconnected] Focus VPN (NotConnected): "
        "Deferred reconnect to avoid browser focus theft (user active 1.0s ago < 20s threshold)",
        "vpn [error] Example VPN (Error): AWS VPN Client returned invalid JSON",
    ]
    held = store.acquire_lock()
    assert held is not None
    try:
        # Single-flight contention must not mask a genuine read error either.
        report = coord.ensure(req)
    finally:
        store.release_lock(held)
    assert report.verdict == "error" and report.breaker_open is opened
    assert report.breaker_reason == ("Previous auth timeout" if opened else None)
    assert report.detail == "AWS VPN Client returned invalid JSON"
    assert store.load() == saved


@pytest.mark.parametrize("admitted_connect", [False, True])
@pytest.mark.parametrize("definite", ["NotConnected", "Connected", "Reconnecting"])
def test_service_resolves_pending_identity_after_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    admitted_connect: bool,
    definite: str,
) -> None:
    cfg = ConfigManager(tmp_path)
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], req.name)
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    monkeypatch.setattr(vpn_probes, "send_desktop_notification", lambda *_: False)
    cli_bin = tmp_path / "synthetic-vpn-client"
    samples = iter(
        (["NotConnected"] * 2 if admitted_connect else ["WaitingForIdentity"])
        + ["WaitingForIdentity", "Error", "Unavailable", "Error"]
        + ["Unavailable", "Unknown", definite, definite]
    )
    trace: list[str] = []

    def vendor(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        assert argv[:1] == [str(cli_bin)] and argv[2:4] == ["--profile-name", req.name]
        if argv[1] == "connect":
            assert len(argv) == 4
            trace.append("connect")
            return subprocess.CompletedProcess(argv, 0, '{"status":"WaitingForIdentity"}', "")
        assert argv[1] == "get-connection-status" and argv[4:] == ["--show-details"]
        status = next(samples)
        trace.append(status)
        if status == "Unavailable":
            raise FileNotFoundError(cli_bin)
        if status == "Error":
            return subprocess.CompletedProcess(argv, 0, "synthetic-private-malformed-payload", "")
        return subprocess.CompletedProcess(
            argv, 0, json.dumps({} if status == "Unknown" else {"connection-status": status}), ""
        )

    monkeypatch.setattr(vpn_providers.subprocess, "run", vendor)
    elapsed = 0.0

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    def start(iterations: int) -> StateStore:
        store = StateStore(tmp_path)
        coord = VpnCoordinator(
            store=store,
            adapters={"aws-vpn-client": vpn_providers.AwsVpnClientAdapter(cli_bin)},
            idle_fn=lambda: 120.0,
            lock_screen_fn=lambda: False,
            sleep_fn=advance,
            monotonic_fn=lambda: elapsed,
        )
        assert (
            vpn_service.run_service(
                tmp_path,
                iterations=iterations,
                auth_timeout_s=2,
                coordinator=coord,
                sleep_fn=advance,
            )
            == 0
        )
        return store

    inbox = NotificationStore(tmp_path)
    with caplog.at_level(logging.INFO, logger=vpn_service.__name__):
        saved = start(1).load()
        assert elapsed == 2 and saved["profiles"][req.name]["identity_pending_reason"]
        assert [event["kind"] for event in saved["events"]] == (
            ["connect_requested"] if admitted_connect else []
        )
        assert inbox.list_items(state="unread", session_id=VPN_SESSION_ID)[0] == []
        final = start(4).load()

    assert trace == (
        (
            ["NotConnected", "NotConnected", "connect"]
            if admitted_connect
            else ["WaitingForIdentity"]
        )
        + ["WaitingForIdentity", "Error", "Unavailable", "Error", "Unavailable", "Unknown"]
        + [definite, definite]
    )
    assert (
        caplog.messages[0]
        == "vpn [error] Example VPN (Error): AWS VPN Client returned invalid JSON"
    )
    assert caplog.messages[1].startswith("vpn [error] Example VPN (Unavailable): ")
    assert caplog.messages[2] == "vpn [error] Example VPN (Unknown): Vendor status is Unknown"
    assert "synthetic-private" not in caplog.text and "synthetic-private" not in str(final)
    pstate = final["profiles"][req.name]
    assert "identity_pending_reason" not in pstate
    trips = [event for event in final["events"] if event["kind"] == "breaker_tripped"]
    rows, _ = inbox.list_items(state="unread", session_id=VPN_SESSION_ID)
    if definite == "NotConnected":
        [row] = rows
        assert row["priority"] == "high" and row["revision"] == 1
        assert len(trips) == 1 and pstate["breaker_cause"] == "identity"
    else:
        assert not trips and not rows
        assert not pstate.get("breaker_open")
        assert ("native_recovery_since" in pstate) == (definite == "Reconnecting")


# ---------------------------------------------------------------------------
# 7. Install, Isolation & Plist Refresh (Strict Isolated tmp_path)
# ---------------------------------------------------------------------------


def test_render_plist_and_systemd_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = (
        tmp_path
        / "lop"
        / "bin"
        / "Local Operator.lopruntime"
        / "Contents"
        / "MacOS"
        / "Local Operator"
    )
    monkeypatch.setattr(procname, "supervised_image", lambda: launcher)

    plist = vpn_install.render_plist(tmp_path)
    assert plist["Label"] == "com.local-operator.vpn"
    assert plist["RunAtLoad"] is True
    assert plist["KeepAlive"] == {"SuccessfulExit": False}
    assert plist["ThrottleInterval"] == 10
    assert plist["Program"] == str(launcher)
    assert plist["AssociatedBundleIdentifiers"] == ["com.local-operator"]
    assert plist["StandardOutPath"] == str(tmp_path / "vpn" / "service.log")
    # Must round-trip through plistlib cleanly.
    assert plistlib.loads(plistlib.dumps(plist))["Label"] == "com.local-operator.vpn"

    unit = vpn_install.render_systemd(tmp_path)
    assert "local_operator.vpn.service" in unit
    assert "Restart=on-failure" in unit
    assert "UMask=0077" in unit


def test_sync_vpn_service_refuses_isolated_store_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(supervisors, "supervisor", lambda: supervisors.LAUNCHCTL)
    # Real shared_label_refusal blocks tmp_path from ever touching ~/Library/LaunchAgents.
    outcome = vpn_install.sync_vpn_service(tmp_path)
    assert outcome.code == vpn_install.CODE_ISOLATED


def test_sync_vpn_service_and_refresh_lifecycle_in_isolated_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plist_file = tmp_path / "LaunchAgents" / f"{vpn_install.LABEL}.plist"
    launcher = tmp_path / "bin" / "Local Operator"
    launcher.parent.mkdir(parents=True)
    launcher.touch()

    monkeypatch.setattr(supervisors, "supervisor", lambda: supervisors.LAUNCHCTL)
    monkeypatch.setattr(vpn_install, "plist_path", lambda: plist_file)
    monkeypatch.setattr(vpn_install, "_ownership_refusal", lambda _cfg: None)
    monkeypatch.setattr(vpn_install, "_source_checkout_refusal", lambda: None)
    monkeypatch.setattr(procname, "supervised_image", lambda: launcher)
    monkeypatch.setattr(launchd, "is_own_plist", lambda path, label: path == plist_file)
    monkeypatch.setattr(launchd, "_sleep", lambda _s: None)

    loaded = [False]
    calls: list[tuple[str, ...]] = []

    def fake_launchctl(*args: str) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        verb = args[0]
        if verb == "print":
            return subprocess.CompletedProcess(
                list(args),
                0 if loaded[0] else 1,
                stdout="\tpid = 4242\n" if loaded[0] else "",
                stderr="",
            )
        if verb == "bootout":
            loaded[0] = False
            return subprocess.CompletedProcess(list(args), 0, stdout="", stderr="")
        if verb == "bootstrap":
            loaded[0] = True
            return subprocess.CompletedProcess(list(args), 0, stdout="", stderr="")
        return subprocess.CompletedProcess(list(args), 0, stdout="", stderr="")

    monkeypatch.setattr(vpn_install, "_launchctl", fake_launchctl)

    # Off by default -> cheap absent no-op, refresh returns not-installed.
    assert vpn_install.sync_vpn_service(tmp_path).code == vpn_install.CODE_ABSENT
    assert not plist_file.exists()
    assert vpn_install.refresh_plist_if_stale().kind == "not-installed"
    assert calls == []

    # Enable vpn in config.yml -> installs and loads LaunchAgent.
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)

    installed = vpn_install.sync_vpn_service(tmp_path)
    assert installed.code == vpn_install.CODE_INSTALLED
    assert plist_file.is_file()
    assert loaded[0] is True

    # Idempotent repeat -> current.
    monkeypatch.setattr(
        launchd,
        "restart_if_build_moved",
        lambda **kwargs: launchd.PlistRefresh(name=kwargs["name"], kind="current"),
    )
    assert vpn_install.sync_vpn_service(tmp_path).code == vpn_install.CODE_CURRENT
    assert vpn_install.refresh_plist_if_stale().kind == "current"

    # Disable vpn -> boots out and unlinks plist cleanly.
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], False)
    removed = vpn_install.sync_vpn_service(tmp_path)
    assert removed.code == vpn_install.CODE_REMOVED
    assert not plist_file.exists()
    assert loaded[0] is False


# ---------------------------------------------------------------------------
# 8. CLI Subcommands & Live Sync via `setting` Tool
# ---------------------------------------------------------------------------


def _parse_vpn_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="lop")
    sub = parser.add_subparsers(dest="subcommand", required=True)
    vpn_arguments.add_parser(sub)
    return parser.parse_args(["vpn", *argv])


def test_cli_discover_enable_status_doctor_pause_resume_disable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sync_calls: list[Path] = []
    monkeypatch.setattr(
        vpn_install,
        "sync_vpn_service",
        lambda cfg: sync_calls.append(Path(cfg)) or vpn_install.ServiceOutcome("installed"),
    )
    monkeypatch.setattr(vpn_install, "service_state", lambda _cfg: "loaded")
    monkeypatch.setattr(vpn_cli, "get_aws_client_version", lambda: "6.3.3")
    monkeypatch.setattr(vpn_cli, "get_hid_idle_seconds", lambda: 42.0)
    monkeypatch.setattr(vpn_cli, "is_screen_locked", lambda: False)
    monkeypatch.setattr(vpn_cli, "get_scutil_primary_resolvers", lambda: ["10.100.0.2"])

    # 1. Discover
    monkeypatch.setattr(
        vpn_cli.AwsVpnClientAdapter,
        "discover_profiles",
        lambda self: [{"name": "Corp Prod", "provider": "aws-vpn-client", "status": "Connected"}],
    )
    monkeypatch.setattr(vpn_cli.AwsVpnClientAdapter, "is_installed", lambda self: True)
    monkeypatch.setattr(vpn_cli.TailscaleAdapter, "discover_profiles", lambda self: [])
    assert vpn_cli.main(_parse_vpn_args(["discover", "--json"]), config_dir=tmp_path) == 0
    disc = json.loads(capsys.readouterr().out)
    assert disc["enabled"] is False
    assert disc["profiles"][0]["name"] == "Corp Prod"
    assert disc["profiles"][0]["configured"] is False

    # 2. Enable with metadata flags
    rc = vpn_cli.main(
        _parse_vpn_args(
            [
                "enable",
                "Corp Prod",
                "--timeout-hours",
                "12",
                "--dns",
                "10.100.0.2",
                "--cidr",
                "10.100.0.0/16",
                "--defer-while-active",
                "30",
                "--prevent-idle-sleep",
                "--json",
            ]
        ),
        config_dir=tmp_path,
    )
    assert rc == 0
    en = json.loads(capsys.readouterr().out)
    assert en["enabled"] is True
    assert en["profiles"] == ["Corp Prod"]
    assert len(sync_calls) == 1

    saved = VpnSettings.from_config_dir(tmp_path)
    assert saved.enabled is True
    assert saved.profile_list() == ("Corp Prod",)
    assert saved.defer_while_active_s == 30
    assert saved.prevent_idle_sleep is True
    meta = load_profile_metadata(tmp_path)["Corp Prod"]
    assert meta.session_timeout_hours == 12.0
    assert meta.expected_dns_server == "10.100.0.2"
    assert meta.expected_cidrs == ("10.100.0.0/16",)

    # 3. Status & doctor
    fake_coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={
            "aws-vpn-client": FakeAdapter(
                [{"status": "Connected", "updated_at": "2026-11-30T11:00:00+00:00"}]
            )
        },
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.100.0.2"],
        dns_probe_fn=lambda *_: True,
    )
    monkeypatch.setattr(vpn_cli, "build_coordinator", lambda _root: fake_coord)
    assert vpn_cli.main(_parse_vpn_args(["doctor", "--json"]), config_dir=tmp_path) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["requirements"][0]["verdict"] == "ready"

    # 4. Pause -> status shows paused -> Resume
    assert vpn_cli.main(_parse_vpn_args(["pause", "corp-prod", "--json"]), config_dir=tmp_path) == 0
    assert json.loads(capsys.readouterr().out)["profile"] == "Corp Prod"
    assert vpn_cli.main(_parse_vpn_args(["status", "--json"]), config_dir=tmp_path) == 2
    assert json.loads(capsys.readouterr().out)["requirements"][0]["verdict"] == "paused"

    assert (
        vpn_cli.main(_parse_vpn_args(["resume", "corp-prod", "--json"]), config_dir=tmp_path) == 0
    )
    capsys.readouterr()

    # 5. Disable
    assert vpn_cli.main(_parse_vpn_args(["disable", "--json"]), config_dir=tmp_path) == 0
    dis = json.loads(capsys.readouterr().out)
    assert dis["enabled"] is False
    assert len(sync_calls) == 2
    assert VpnSettings.from_config_dir(tmp_path).enabled is False


@pytest.mark.asyncio
async def test_setting_tool_triggers_vpn_service_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tools import builtin as builtin_tools

    synced: list[Path] = []
    monkeypatch.setattr(builtin_tools, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(
        vpn_install,
        "sync_vpn_service",
        lambda cfg: synced.append(Path(cfg)) or vpn_install.ServiceOutcome("installed"),
    )

    res1 = await builtin_tools.execute_setting(
        "tc-1", {"op": "set", "key": "vpn.profiles", "value": "Corp Prod"}, None
    )
    assert res1.details is not None
    assert res1.details["key"] == "vpn.profiles"
    res2 = await builtin_tools.execute_setting(
        "tc-2", {"op": "set", "key": "vpn.enabled", "value": True}, None
    )
    assert res2.details is not None
    assert res2.details["key"] == "vpn.enabled"
    assert len(synced) == 2
    assert VpnSettings.from_config_dir(tmp_path).is_active() is True


# ---------------------------------------------------------------------------
# 9. Wave 1 Remediation Regressions (B1, B2, M1-M7, Minors 1-3)
# ---------------------------------------------------------------------------


def test_b1_vendor_stderr_secrets_discarded_at_adapter_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_marker = "SECRET_TOKEN_XYZ"
    raw_stderr_known = (
        f"AuthTimeout: https://sso.example.com/callback?SAMLResponse={secret_marker}&Cookie=abc"
    )
    raw_stderr_unknown = (
        f"Unexpected failure https://sso.example.com/callback?SAMLResponse={secret_marker}"
    )

    calls = [0]

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls[0] += 1
        cmd = argv[1]
        if cmd == "connect":
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr=raw_stderr_known)
        if cmd == "get-connection-status":
            if calls[0] <= 2:
                return subprocess.CompletedProcess(
                    argv, 0, stdout=json.dumps({"connection-status": "NotConnected"}), stderr=""
                )
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr=raw_stderr_unknown)
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr=raw_stderr_unknown)

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    adapter = vpn_providers.AwsVpnClientAdapter(cli_bin=tmp_path / "aws-vpn-client")

    # Direct adapter contract: static messages only, zero raw stderr leakage.
    conn = adapter.request_connect("Corp Prod")
    assert conn["ok"] is False
    assert conn["error_code"] == "AuthTimeout"
    assert conn["error"] == vpn_providers.AWS_ERROR_MESSAGES["AuthTimeout"]
    assert secret_marker not in json.dumps(conn)

    # Full coordinator + daemon log + state.json + CLI JSON verification.
    calls[0] = 0
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)

    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    with caplog.at_level(logging.DEBUG, logger="local_operator.vpn"):
        rep = coord.ensure(_make_req(), auth_timeout_s=1.0)
        # A rejected connect trips the breaker, independently of the failed read.
        assert rep.verdict == "error" and rep.vendor_status == "Error"
        assert (
            rep.breaker_open
            and rep.breaker_reason == vpn_providers.AWS_ERROR_MESSAGES["AuthTimeout"]
        )
        assert rep.detail == vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"]
        assert secret_marker not in rep.detail
        assert secret_marker not in json.dumps(rep.to_dict())

        # Service cycle and CLI JSON doctor output must also stay free of raw stderr.
        # Keep the daemon from replacing the shared pytest worker's signal handlers.
        monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
        vpn_service.run_service(
            tmp_path,
            iterations=1,
            coordinator=coord,
            sleep_fn=lambda _: None,
        )
        monkeypatch.setattr(vpn_cli, "build_coordinator", lambda _root: coord)
        monkeypatch.setattr(vpn_install, "service_state", lambda _cfg: "loaded")
        monkeypatch.setattr(vpn_cli, "get_aws_client_version", lambda: "6.3.3")
        monkeypatch.setattr(vpn_cli, "get_hid_idle_seconds", lambda: 60.0)
        monkeypatch.setattr(vpn_cli, "is_screen_locked", lambda: False)
        monkeypatch.setattr(vpn_cli, "get_scutil_primary_resolvers", lambda: [])
        assert vpn_cli.main(_parse_vpn_args(["doctor", "--json"]), config_dir=tmp_path) == 2

    cli_out = capsys.readouterr().out
    [report] = json.loads(cli_out)["requirements"]
    assert report["detail"] == rep.detail and report["breaker_open"] is True
    assert report["breaker_reason"] == rep.breaker_reason
    assert f"(Error): {rep.detail}" in caplog.text
    state_raw = (tmp_path / "vpn" / "state.json").read_text(encoding="utf-8")
    assert secret_marker not in state_raw
    assert "SAMLResponse" not in state_raw
    assert secret_marker not in cli_out
    assert secret_marker not in caplog.text


def test_b2_concurrent_pause_before_request_connect_aborts_and_persists(tmp_path: Path) -> None:
    adapter = FakeAdapter([{"status": "NotConnected"}, {"status": "NotConnected"}])
    store = StateStore(tmp_path)
    coord_holder: list[VpnCoordinator] = []

    def idle_with_concurrent_pause() -> float:
        # Simulates `lop vpn pause` running right before `request_connect`.
        coord_holder[0].set_paused("Corp Prod", True)
        return 120.0

    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        idle_fn=idle_with_concurrent_pause,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    coord_holder.append(coord)

    rep = coord.ensure(_make_req(), defer_while_active_s=20.0)
    assert rep.verdict == "paused"
    assert adapter.connect_calls == []
    persisted = store.load()["profiles"]["Corp Prod"]
    assert persisted["paused"] is True


def test_b2_breaker_open_with_reconnecting_to_not_connected_never_connects(
    tmp_path: Path,
) -> None:
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    store = StateStore(tmp_path)
    store.update(
        lambda data: data.setdefault("profiles", {}).setdefault(
            "Corp Prod",
            {"breaker_open": True, "breaker_reason": "Prior auth timeout", "paused": False},
        )
    )
    adapter = FakeAdapter(
        [
            {"status": "Reconnecting"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
        ]
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    rep = coord.ensure(_make_req(), native_settle_s=5.0)
    assert rep.verdict == "needs_person"
    assert rep.breaker_open is True
    assert adapter.connect_calls == []


def test_b2_cross_root_transaction_lock_excludes_second_config_dir(tmp_path: Path) -> None:
    if hasattr(os, "getuid"):
        expected_default = Path("/tmp") / f"local-operator-vpn-{os.getuid()}.lock"
        assert _REAL_DEFAULT_TXN_LOCK_PATH() == expected_default

    shared_lock = tmp_path / "shared-user-vpn.lock"
    store_a = StateStore(tmp_path / "root_a", transaction_lock_path=shared_lock)
    store_b = StateStore(tmp_path / "root_b", transaction_lock_path=shared_lock)
    adapter_b = FakeAdapter([{"status": "NotConnected"}])
    coord_b = VpnCoordinator(
        store=store_b,
        adapters={"aws-vpn-client": adapter_b},
        notify_fn=lambda *_: True,
    )

    held = store_a.acquire_lock(non_blocking=True)
    assert held is not None
    try:
        assert store_b.acquire_lock(non_blocking=True) is None
        rep = coord_b.ensure(_make_req())
        assert "already in flight" in rep.detail
        assert adapter_b.connect_calls == []
    finally:
        store_a.release_lock(held)

    reacquired = store_b.acquire_lock(non_blocking=True)
    assert reacquired is not None
    store_b.release_lock(reacquired)


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["enable", "Corp Prod", "--defer-while-active", "-1", "--json"],
        ["enable", "Corp Prod", "--defer-while-active", "601", "--json"],
        ["enable", "Corp Prod", "--timeout-hours", "0", "--json"],
        ["enable", "Corp Prod", "--timeout-hours", "-5", "--json"],
        ["enable", "Corp Prod", "--timeout-hours", "169", "--json"],
        ["enable", "Corp Prod", "--timeout-hours", "nan", "--json"],
        ["enable", "Corp Prod", "--timeout-hours", "inf", "--json"],
        ["enable", "Corp Prod", "--dns", "not-an-ip", "--json"],
        ["enable", "Corp Prod", "--cidr", "not-a-cidr", "--json"],
        ["enable", "Corp Prod", "--cidr", "10.64.0.0", "--json"],
    ],
)
def test_m1_enable_rejects_invalid_flags_without_mutating_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_argv: list[str],
) -> None:
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], "Existing")
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], False)
    profiles_file = save_profile_metadata(
        tmp_path, {"Existing": ProfileMetadata(expected_dns_server="10.1.0.2")}
    )
    config_file = tmp_path / "config.yml"
    before_config = config_file.read_bytes()
    before_profiles = profiles_file.read_bytes()

    sync_calls: list[Path] = []
    monkeypatch.setattr(
        vpn_install,
        "sync_vpn_service",
        lambda cfg: sync_calls.append(Path(cfg)) or vpn_install.ServiceOutcome("installed"),
    )

    rc = vpn_cli.main(_parse_vpn_args(bad_argv), config_dir=tmp_path)
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["error"]
    assert sync_calls == []
    assert config_file.read_bytes() == before_config
    assert profiles_file.read_bytes() == before_profiles


def test_m2_cli_config_edit_clear_reconciles_vpn_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)

    synced: list[Path] = []
    monkeypatch.setattr(root_cli, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(
        vpn_install,
        "sync_vpn_service",
        lambda cfg: synced.append(Path(cfg)) or vpn_install.ServiceOutcome("removed"),
    )

    rc = root_cli.config_edit_command(argparse.Namespace(key="vpn.profiles", value=""))
    assert rc == 0
    assert synced == [tmp_path]
    assert VpnSettings.from_config_dir(tmp_path).profiles == ""


@pytest.mark.asyncio
async def test_m2_setting_tool_runs_sync_off_event_loop_and_surfaces_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tools import builtin as builtin_tools

    loop_tid = threading.get_ident()
    sync_tids: list[int] = []

    def fake_sync(cfg: Path | str) -> vpn_install.ServiceOutcome:
        del cfg
        sync_tids.append(threading.get_ident())
        return vpn_install.ServiceOutcome(vpn_install.CODE_ISOLATED, "sandbox refusal")

    monkeypatch.setattr(builtin_tools, "config_dir", lambda: tmp_path)
    monkeypatch.setattr(vpn_install, "sync_vpn_service", fake_sync)

    res = await builtin_tools.execute_setting(
        "tc-sync-1", {"op": "set", "key": "vpn.enabled", "value": True}, None
    )
    assert len(sync_tids) == 1
    assert sync_tids[0] != loop_tid
    first_block = res.content[0]
    assert first_block.type == "text"
    body = json.loads(first_block.text)
    assert body["key"] == "vpn.enabled"
    assert body["value"] is True
    assert body["service_sync"] == {"code": "isolated", "detail": "sandbox refusal"}
    assert VpnSettings.from_config_dir(tmp_path).enabled is True

    # Sync raising an exception still preserves the saved setting and reports failed sync.
    def raising_sync(cfg: Path | str) -> vpn_install.ServiceOutcome:
        del cfg
        raise RuntimeError("launchctl unavailable")

    monkeypatch.setattr(vpn_install, "sync_vpn_service", raising_sync)
    res_err = await builtin_tools.execute_setting(
        "tc-sync-2", {"op": "set", "key": "vpn.profiles", "value": "Corp Prod"}, None
    )
    err_block = res_err.content[0]
    assert err_block.type == "text"
    err_body = json.loads(err_block.text)
    assert err_body["value"] == "Corp Prod"
    assert err_body["service_sync"] == {"code": "failed", "detail": "launchctl unavailable"}
    assert VpnSettings.from_config_dir(tmp_path).profiles == "Corp Prod"


def test_m3_refresh_plist_if_stale_removes_stale_plist_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plist_file = tmp_path / "LaunchAgents" / f"{vpn_install.LABEL}.plist"
    plist_file.parent.mkdir(parents=True)
    plist_file.write_bytes(
        plistlib.dumps(
            {
                "Label": vpn_install.LABEL,
                "ProgramArguments": [
                    "/usr/bin/python3",
                    "-m",
                    "local_operator.vpn.service",
                    "--config-dir",
                    str(tmp_path),
                ],
            }
        )
    )

    monkeypatch.setattr(supervisors, "supervisor", lambda: supervisors.LAUNCHCTL)
    monkeypatch.setattr(vpn_install, "plist_path", lambda: plist_file)
    monkeypatch.setattr(vpn_install, "_ownership_refusal", lambda _cfg: None)
    monkeypatch.setattr(launchd, "is_own_plist", lambda path, label: path == plist_file)
    monkeypatch.setattr(launchd, "_sleep", lambda _s: None)

    loaded = [True]
    calls: list[tuple[str, ...]] = []

    def fake_launchctl(*args: str) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        verb = args[0]
        if verb == "print":
            return subprocess.CompletedProcess(
                list(args),
                0 if loaded[0] else 1,
                stdout="\tpid = 9001\n" if loaded[0] else "",
                stderr="",
            )
        if verb == "bootout":
            loaded[0] = False
            return subprocess.CompletedProcess(list(args), 0, stdout="", stderr="")
        return subprocess.CompletedProcess(list(args), 0, stdout="", stderr="")

    monkeypatch.setattr(vpn_install, "_launchctl", fake_launchctl)

    # vpn.enabled is False by default -> must NOT repair/bootstrap/kickstart; removes stale plist.
    outcome = vpn_install.refresh_plist_if_stale()
    assert outcome.kind == "not-installed"
    assert not plist_file.exists()
    verbs = [c[0] for c in calls]
    assert "bootstrap" not in verbs
    assert "kickstart" not in verbs


def test_m3_sync_vpn_service_revives_registered_but_stopped_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plist_file = tmp_path / "LaunchAgents" / f"{vpn_install.LABEL}.plist"
    launcher = tmp_path / "bin" / "Local Operator"
    launcher.parent.mkdir(parents=True)
    launcher.touch()

    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)

    monkeypatch.setattr(supervisors, "supervisor", lambda: supervisors.LAUNCHCTL)
    monkeypatch.setattr(vpn_install, "plist_path", lambda: plist_file)
    monkeypatch.setattr(vpn_install, "_ownership_refusal", lambda _cfg: None)
    monkeypatch.setattr(vpn_install, "_source_checkout_refusal", lambda: None)
    monkeypatch.setattr(procname, "supervised_image", lambda: launcher)
    monkeypatch.setattr(launchd, "is_own_plist", lambda path, label: path == plist_file)

    now = [0.0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(launchd, "_monotonic", lambda: now[0])
    monkeypatch.setattr(launchd, "_sleep", fake_sleep)

    plist_file.parent.mkdir(parents=True, exist_ok=True)
    plist_file.write_bytes(plistlib.dumps(vpn_install.render_plist(tmp_path)))

    # Delayed PID publication: after kickstart, the FIRST print still reports no PID,
    # and the SECOND print reports pid = 5150 -> bounded poll must succeed (M3).
    prints_after_kick = [0]
    kickstart_delay = [1]  # number of post-kick prints without PID before PID appears
    kickstart_revives = [True]
    kickstart_fails = [False]
    kicked = [False]
    calls: list[tuple[str, ...]] = []

    def fake_launchctl(*args: str) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        verb = args[0]
        if verb == "print":
            if kicked[0]:
                prints_after_kick[0] += 1
                if kickstart_revives[0] and prints_after_kick[0] > kickstart_delay[0]:
                    return subprocess.CompletedProcess(
                        list(args), 0, stdout="\tpid = 5150\n\tstate = running\n", stderr=""
                    )
            return subprocess.CompletedProcess(
                list(args), 0, stdout="\tstate = not running\n", stderr=""
            )
        if verb == "kickstart":
            if kickstart_fails[0]:
                return subprocess.CompletedProcess(
                    list(args), 1, stdout="", stderr="Could not find service"
                )
            kicked[0] = True
            prints_after_kick[0] = 0
            return subprocess.CompletedProcess(list(args), 0, stdout="", stderr="")
        return subprocess.CompletedProcess(list(args), 0, stdout="", stderr="")

    monkeypatch.setattr(vpn_install, "_launchctl", fake_launchctl)

    revived = vpn_install.sync_vpn_service(tmp_path)
    assert revived.code == vpn_install.CODE_REGISTERED
    assert any(c[0] == "kickstart" for c in calls)
    assert prints_after_kick[0] == 2

    # If kickstart leaves job stopped past deadline, report localized failure honestly.
    kicked[0] = False
    kickstart_revives[0] = False
    failed = vpn_install.sync_vpn_service(tmp_path)
    assert failed.code == vpn_install.CODE_FAILED
    assert (
        failed.detail
        == "launchctl kickstarted the VPN supervisor, but no running process appeared."
    )

    # If kickstart itself returns non-zero, report localized error detail.
    kicked[0] = False
    kickstart_fails[0] = True
    errored = vpn_install.sync_vpn_service(tmp_path)
    assert errored.code == vpn_install.CODE_FAILED
    assert errored.detail == "launchctl could not start the VPN supervisor: Could not find service"


def test_m4_connected_with_zero_probes_is_connected_unverified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req = ProfileRequirement(name="Corp Prod", profile_name="Corp Prod")
    adapter = FakeAdapter([{"status": "Connected", "updated_at": "2026-11-30T11:00:00+00:00"}])
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
    )
    rep = coord.probe(req)
    assert rep.verdict == "connected_unverified"
    assert "no route, DNS, or canary probes configured" in rep.detail

    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_cli, "build_coordinator", lambda _root: coord)
    monkeypatch.setattr(vpn_install, "service_state", lambda _cfg: "loaded")
    monkeypatch.setattr(vpn_cli, "get_aws_client_version", lambda: "6.3.3")
    monkeypatch.setattr(vpn_cli, "get_hid_idle_seconds", lambda: 60.0)
    monkeypatch.setattr(vpn_cli, "is_screen_locked", lambda: False)
    monkeypatch.setattr(vpn_cli, "get_scutil_primary_resolvers", lambda: [])

    assert vpn_cli.main(_parse_vpn_args(["status", "--json"]), config_dir=tmp_path) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["requirements"][0]["verdict"] == "connected_unverified"


def test_m4_unreachable_dns_not_shadowed_and_etc_resolver_clears_shadow(tmp_path: Path) -> None:
    adapter = FakeAdapter([{"status": "Connected", "updated_at": "2026-11-30T11:00:00+00:00"}])
    req = _make_req()

    # Unreachable DNS server -> degraded, NOT dns_shadowed.
    coord_down = VpnCoordinator(
        store=StateStore(tmp_path / "down"),
        adapters={"aws-vpn-client": adapter},
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["1.1.1.1"],
        scoped_resolvers_fn=lambda: [],
        dns_probe_fn=lambda _ip, _host: False,
    )
    rep_down = coord_down.probe(req)
    assert rep_down.verdict == "degraded"
    assert rep_down.dns_direct_ok is False
    assert rep_down.dns_shadowed is False

    # Scoped /etc/resolver/* entry satisfies system resolution -> NOT shadowed.
    resolver_dir = tmp_path / "etc-resolver"
    resolver_dir.mkdir()
    (resolver_dir / "corp.internal").write_text(
        "# split DNS\nnameserver 10.100.0.2\nnameserver 10.100.0.3\n",
        encoding="utf-8",
    )
    scoped = vpn_probes.get_scoped_etc_resolvers(resolver_dir)
    assert scoped == ["10.100.0.2", "10.100.0.3"]

    coord_scoped = VpnCoordinator(
        store=StateStore(tmp_path / "scoped"),
        adapters={"aws-vpn-client": adapter},
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["1.1.1.1"],
        scoped_resolvers_fn=lambda: scoped,
        dns_probe_fn=lambda _ip, _host: True,
    )
    rep_scoped = coord_scoped.probe(req)
    assert rep_scoped.verdict == "ready"
    assert rep_scoped.dns_direct_ok is True
    assert rep_scoped.dns_shadowed is False
    assert not any("/etc/resolver/" in w for w in rep_scoped.warnings)


def test_m5_discover_reports_unknown_tunnel_mode_and_separates_observe_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd = argv[1]
        if cmd == "list-profiles":
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    [
                        {"profile-name": "Corp Prod"},
                        {"profile-name": "Split One", "split-tunnel": True},
                        {"profile-name": "Full One", "split-tunnel": False},
                    ]
                ),
                stderr="",
            )
        if cmd == "list-connections":
            return subprocess.CompletedProcess(argv, 0, stdout="[]", stderr="")
        raise AssertionError(f"unexpected argv: {argv}")

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    adapter = vpn_providers.AwsVpnClientAdapter(cli_bin=tmp_path / "aws-vpn-client")
    discovered = adapter.discover_profiles()
    modes = {p["name"]: p["tunnel_mode"] for p in discovered}
    assert modes == {
        "Corp Prod": "unknown",
        "Split One": "split",
        "Full One": "full",
    }

    monkeypatch.setattr(vpn_cli.AwsVpnClientAdapter, "discover_profiles", lambda self: discovered)
    monkeypatch.setattr(vpn_cli.AwsVpnClientAdapter, "is_installed", lambda self: True)
    monkeypatch.setattr(
        vpn_cli.TailscaleAdapter,
        "discover_profiles",
        lambda self: [
            {
                "name": "tailscale",
                "provider": "tailscale",
                "status": "Connected",
                "observe_only": True,
            }
        ],
    )
    monkeypatch.setattr(vpn_cli, "get_aws_client_version", lambda: "6.3.3")

    assert vpn_cli.main(_parse_vpn_args(["discover", "--json"]), config_dir=tmp_path) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [p["name"] for p in payload["profiles"]] == ["Corp Prod", "Split One", "Full One"]
    assert all(p["provider"] == "aws-vpn-client" for p in payload["profiles"])
    assert payload["observe_only_providers"][0]["name"] == "tailscale"
    assert payload["observe_only_providers"][0]["observe_only"] is True


def test_m6_desktop_notification_gated_on_ownership_while_inbox_still_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.tui import notify as tui_notify

    monkeypatch.setattr(tui_notify, "desktop_belongs_to_this_process", lambda report=False: False)
    osascript_calls: list[list[str]] = []

    def fail_if_called(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        osascript_calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(vpn_probes.subprocess, "run", fail_if_called)

    assert vpn_probes.send_desktop_notification("Title", "Body") is False
    assert osascript_calls == []

    ok = vpn_probes.notify_vpn_incident(tmp_path, "Title", "Body", "vpn:m6-test")
    assert ok is True
    assert osascript_calls == []
    items, _ = NotificationStore(tmp_path).list_items(state="unread", session_id=VPN_SESSION_ID)
    assert len(items) == 1
    assert items[0]["key"] == "vpn:m6-test"


def test_m7_coordinator_alerts_use_wire_vpn_catalogue(tmp_path: Path) -> None:
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    alerts: list[tuple[str, str, str]] = []
    req = _make_req(session_timeout_hours=12.0, warn_before_expiry_minutes=60.0)

    # needs_person alert uses wire.vpn.alert.needs_person.{title,body}
    coord_fail = VpnCoordinator(
        store=StateStore(tmp_path / "fail"),
        adapters={
            "aws-vpn-client": FakeAdapter(
                [
                    {"status": "NotConnected"},
                    {"status": "NotConnected"},
                    {"status": "WaitingForIdentity"},
                ]
            )
        },
        notify_fn=lambda t, b, k: alerts.append((t, b, k)) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: True,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    coord_fail.ensure(req, auth_timeout_s=1.0)
    assert alerts[0] == (
        "VPN reconnect needed: Corp Prod",
        (
            "Automatic reconnect is paused. Reconnect this profile once in AWS VPN Client. "
            "Complete sign-in or MFA if prompted."
        ),
        "vpn:needs-person:corp-prod",
    )

    # expiring alert uses wire.vpn.alert.expiring.{title,body}
    now = dt.datetime(2026, 11, 30, 12, 0, tzinfo=dt.timezone.utc)
    coord_exp = VpnCoordinator(
        store=StateStore(tmp_path / "exp"),
        adapters={
            "aws-vpn-client": FakeAdapter(
                [{"status": "Connected", "updated_at": "2026-11-30T00:30:00+00:00"}]
            )
        },
        notify_fn=lambda t, b, k: alerts.append((t, b, k)) or True,
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.100.0.2"],
        scoped_resolvers_fn=lambda: [],
        dns_probe_fn=lambda *_: True,
        now_fn=lambda: now,
    )
    rep = coord_exp.probe(req)
    assert coord_exp.check_pre_expiry_warning(req, rep) is True
    assert alerts[1] == (
        "VPN expiring soon: Corp Prod",
        "About 30 minutes left before the server session timeout.",
        "vpn:expiring:corp-prod",
    )


@pytest.mark.parametrize("subcmd", ["pause", "resume", "reset-breaker"])
def test_minor1_control_commands_reject_unknown_profile(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    subcmd: str,
) -> None:
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")

    rc = vpn_cli.main(_parse_vpn_args([subcmd, "Unknown Profile", "--json"]), config_dir=tmp_path)
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "Unknown Profile" in payload["error"]
    assert not (tmp_path / "vpn" / "state.json").exists()


def test_minor2_stop_caffeinate_waits_after_kill() -> None:
    events: list[str] = []

    class StubbornCaff:
        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            events.append("terminate")

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            events.append("wait")
            if events.count("wait") == 1:
                raise subprocess.TimeoutExpired(cmd="caffeinate", timeout=2)
            return -9

        def kill(self) -> None:
            events.append("kill")

    vpn_service._stop_caffeinate(StubbornCaff())  # type: ignore[arg-type]
    assert events == ["terminate", "wait", "kill", "wait"]


def test_minor3_ownership_refusal_mentions_vpn_serve_not_wakes(tmp_path: Path) -> None:
    refusal = vpn_install._ownership_refusal(tmp_path)
    assert refusal is not None
    assert "lop vpn serve" in refusal
    assert "wakes" not in refusal.lower()


# ---------------------------------------------------------------------------
# 10. Wave 2 Delta Regressions (B1 timestamp, B2a lock-screen pause, B2b
#     cross-process TMPDIR exclusion, M1 unmigrated config, M7 localized errors)
# ---------------------------------------------------------------------------


def test_b1_malformed_updated_at_url_dropped_at_adapter_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    injected = "https://sso.example.com/callback?SAMLResponse=LEAK_TS_999"

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmd = argv[1]
        if cmd == "get-connection-status":
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    {
                        "connection-status": "Connected",
                        "latest-connection-attempt": {
                            "updated-at": injected,
                            "initiated-by": "User",
                        },
                    }
                ),
                stderr="",
            )
        if cmd == "list-connections":
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps(
                    [
                        {
                            "profile-name": "Corp Prod",
                            "connection-status": "Connected",
                            "latest-connection-attempt": {"updated-at": injected},
                        },
                        {
                            "profile-name": "Eng Staging",
                            "connection-status": "Connected",
                            "last-updated-at": "2026-11-30T10:00:00Z",
                        },
                    ]
                ),
                stderr="",
            )
        raise AssertionError(f"unexpected argv: {argv}")

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    adapter = vpn_providers.AwsVpnClientAdapter(cli_bin=tmp_path / "aws-vpn-client")

    obs = adapter.observe("Corp Prod")
    assert obs["status"] == "Connected"
    assert obs["updated_at"] is None

    conns = adapter.list_connections()
    assert conns[0]["updated-at"] is None
    assert conns[1]["updated-at"] == "2026-11-30T10:00:00+00:00"

    # End-to-end through doctor --json: connected_since is None and callback URL never leaks.
    manager = ConfigManager(tmp_path)
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    settings_io.write_setting(manager, settings_io.BY_KEY["vpn.enabled"], True)
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
    )
    monkeypatch.setattr(vpn_cli, "build_coordinator", lambda _root: coord)
    monkeypatch.setattr(vpn_install, "service_state", lambda _cfg: "loaded")
    monkeypatch.setattr(vpn_cli, "get_aws_client_version", lambda: "6.3.3")
    monkeypatch.setattr(vpn_cli, "get_hid_idle_seconds", lambda: 60.0)
    monkeypatch.setattr(vpn_cli, "is_screen_locked", lambda: False)
    monkeypatch.setattr(vpn_cli, "get_scutil_primary_resolvers", lambda: [])

    rc = vpn_cli.main(_parse_vpn_args(["doctor", "--json"]), config_dir=tmp_path)
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert "LEAK_TS_999" not in raw_out
    assert "SAMLResponse" not in raw_out
    payload = json.loads(raw_out)
    assert payload["requirements"][0]["connected_since"] is None


def test_b2a_pause_during_lock_screen_fn_blocks_request_connect(tmp_path: Path) -> None:
    adapter = FakeAdapter([{"status": "NotConnected"}, {"status": "NotConnected"}])
    store = StateStore(tmp_path)
    coord_holder: list[VpnCoordinator] = []

    def lock_screen_with_concurrent_pause() -> bool:
        # Simulates `lop vpn pause` landing while lock_screen_fn is executing,
        # BEFORE the serialized state-lock admission block enters.
        coord_holder[0].set_paused("Corp Prod", True)
        return False

    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lock_screen_with_concurrent_pause,
        sleep_fn=lambda _: None,
    )
    coord_holder.append(coord)

    rep = coord.ensure(_make_req(), defer_while_active_s=20.0)
    assert rep.verdict == "paused"
    assert adapter.connect_calls == []
    assert store.load()["profiles"]["Corp Prod"]["paused"] is True


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="POSIX /tmp per-user lock check")
def test_b2b_cross_process_default_lock_excludes_across_different_tmpdirs(
    tmp_path: Path,
) -> None:
    """Two subprocesses with distinct TMPDIR and config_dir contend on the default user lock."""
    tmp_a = tmp_path / "tmp_a"
    tmp_b = tmp_path / "tmp_b"
    cfg_a = tmp_path / "cfg_a"
    cfg_b = tmp_path / "cfg_b"
    for d in (tmp_a, tmp_b, cfg_a, cfg_b):
        d.mkdir(parents=True, exist_ok=True)

    holder_code = (
        "import sys; from pathlib import Path; "
        "from local_operator.vpn.state import StateStore; "
        "s = StateStore(Path(sys.argv[1])); "
        "fh = s.acquire_lock(non_blocking=True); "
        "print('ACQUIRED' if fh is not None else 'CONTENDED', flush=True); "
        "sys.stdin.read(); "
        "s.release_lock(fh)"
    )
    prober_code = (
        "import sys; from pathlib import Path; "
        "from local_operator.vpn.state import StateStore; "
        "s = StateStore(Path(sys.argv[1])); "
        "fh = s.acquire_lock(non_blocking=True); "
        "print('ACQUIRED' if fh is not None else 'CONTENDED', flush=True); "
        "s.release_lock(fh)"
    )

    env_a = dict(os.environ, TMPDIR=str(tmp_a), HOME=str(tmp_path / "home_a"))
    env_b = dict(os.environ, TMPDIR=str(tmp_b), HOME=str(tmp_path / "home_b"))

    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(cfg_a)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env_a,
    )
    try:
        assert holder.stdout is not None
        first_line = holder.stdout.readline().strip()
        assert first_line == "ACQUIRED", f"unexpected holder output: {first_line!r}"

        probe = subprocess.run(
            [sys.executable, "-c", prober_code, str(cfg_b)],
            capture_output=True,
            text=True,
            timeout=10,
            env=env_b,
            check=True,
        )
        assert probe.stdout.strip() == "CONTENDED"
    finally:
        if holder.stdin is not None:
            holder.stdin.close()
        try:
            holder.wait(timeout=5)
        except subprocess.TimeoutExpired:
            holder.kill()
            holder.wait(timeout=5)

    # After holder releases the lock, process B with its own TMPDIR can acquire it.
    after = subprocess.run(
        [sys.executable, "-c", prober_code, str(cfg_b)],
        capture_output=True,
        text=True,
        timeout=10,
        env=env_b,
        check=True,
    )
    assert after.stdout.strip() == "ACQUIRED"


def test_m1_enable_invalid_flags_does_not_migrate_unmigrated_config_yml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid flags or missing profiles must exit 2 BEFORE ConfigManager startup migration."""
    # Unmigrated raw config.yml without `version:` or `values:` wrapper that
    # ConfigManager(root) would rewrite if constructed prematurely.
    config_file = tmp_path / "config.yml"
    raw_unmigrated = "hosting: radient\nmodel_name: example\n"
    config_file.write_text(raw_unmigrated, encoding="utf-8")
    profiles_file = save_profile_metadata(
        tmp_path, {"Existing": ProfileMetadata(expected_dns_server="10.1.0.2")}
    )
    before_config = config_file.read_bytes()
    before_profiles = profiles_file.read_bytes()

    monkeypatch.setattr(
        vpn_cli,
        "ConfigManager",
        lambda _root: (_ for _ in ()).throw(AssertionError("ConfigManager must not be called")),
    )

    # 1. Invalid --cidr format uses generic RFC 1918 example (10.0.0.0/16) from wire.vpn.
    rc1 = vpn_cli.main(
        _parse_vpn_args(["enable", "Corp Prod", "--cidr", "10.0.0.0", "--json"]),
        config_dir=tmp_path,
    )
    assert rc1 == 2
    p1 = json.loads(capsys.readouterr().out)
    assert p1["ok"] is False
    assert "10.0.0.0/16" in p1["error"]
    assert "10.64.0.0/16" not in p1["error"]

    # 2. Invalid --timeout-hours rejected before ConfigManager.
    rc2 = vpn_cli.main(
        _parse_vpn_args(["enable", "Corp Prod", "--timeout-hours", "0", "--json"]),
        config_dir=tmp_path,
    )
    assert rc2 == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 3. Missing profiles rejected before ConfigManager.
    rc3 = vpn_cli.main(_parse_vpn_args(["enable", "--json"]), config_dir=tmp_path)
    assert rc3 == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

    assert config_file.read_bytes() == before_config
    assert profiles_file.read_bytes() == before_profiles


# ---------------------------------------------------------------------------
# AWS VPN Client 6.3.3 error classification & transient connect retry policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_stderr", "expected_code"),
    [
        (
            json.dumps({"status": "Error", "message": "Already connected to profile"}),
            "ProfileAlreadyConnected",
        ),
        (
            json.dumps({"status": "Error", "message": "already connected to profile."}),
            "ProfileAlreadyConnected",
        ),
        (
            json.dumps({"status": "Error", "message": "Profile not found"}),
            "ProfileNotFound",
        ),
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": "Cannot connect while another connection is being established",
                }
            ),
            "ConnectionInProgress",
        ),
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": "Cannot connect while Corp Prod connection is being established.",
                }
            ),
            "ConnectionInProgress",
        ),
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": (
                        "The authentication flow could not be initiated. "
                        "A required network resource is unavailable."
                    ),
                }
            ),
            "SamlCallbackPortUnavailable",
        ),
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": (
                        "Cannot connect because network routes conflict with another profile"
                    ),
                }
            ),
            "RouteConflict",
        ),
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": "The maximum number of connected profiles is 5.",
                }
            ),
            "MaxConnectionsReached",
        ),
        (
            json.dumps({"status": "Error", "message": "The provided credentials are incorrect"}),
            "AuthFailed",
        ),
        (
            json.dumps({"status": "Error", "message": "The connection session has timed out."}),
            "AuthTimeout",
        ),
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": "The authentication credentials exceed the maximum supported size",
                }
            ),
            "SamlAssertionTooLarge",
        ),
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": (
                        "Connection failed after reaching the maximum number of "
                        "reconnection attempts"
                    ),
                }
            ),
            "ConnectRetryMaxExceeded",
        ),
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": "The maximum connection duration has been reached",
                }
            ),
            "SessionTimeout",
        ),
        (
            json.dumps(
                {"status": "Error", "message": "Input validation failed: missing profile name"}
            ),
            "ValidationError",
        ),
        # Verified AWS VPN Client 6.3.3 MSG_* keys (plain log line and JSON key field)
        ('code=268435457 key="MSG_PROFILE_ALREADY_CONNECTED"', "ProfileAlreadyConnected"),
        (json.dumps({"status": "Error", "key": "MSG_PROFILE_NOT_FOUND"}), "ProfileNotFound"),
        ('key="MSG_CONNECTION_IN_PROGRESS"', "ConnectionInProgress"),
        ('key="MSG_SAML_CALLBACK_PORT_UNAVAILABLE"', "SamlCallbackPortUnavailable"),
        ('key="MSG_ROUTE_CONFLICT"', "RouteConflict"),
        ('key="MSG_MAX_CONNECTIONS_REACHED"', "MaxConnectionsReached"),
        ('key="MSG_AUTH_FAILED"', "AuthFailed"),
        ('key="MSG_AUTH_TIMEOUT"', "AuthTimeout"),
        ('key="MSG_SAML_ASSERTION_TOO_LARGE"', "SamlAssertionTooLarge"),
        ('key="MSG_CONNECT_RETRY_MAX_EXCEEDED"', "ConnectRetryMaxExceeded"),
        ('key="MSG_SESSION_TIMEOUT"', "SessionTimeout"),
        ('key="MSG_VALIDATION_ERROR"', "ValidationError"),
        # Existing PascalCase token classification still works
        (
            json.dumps({"error-code": "ProfileAlreadyConnected", "message": "raw detail"}),
            "ProfileAlreadyConnected",
        ),
    ],
)
def test_aws_633_error_classification_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_stderr: str,
    expected_code: str,
) -> None:
    def fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr=raw_stderr)

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    adapter = vpn_providers.AwsVpnClientAdapter(cli_bin=tmp_path / "aws-vpn-client")
    res = adapter.request_connect("Corp Prod")
    assert res["ok"] is False
    assert res["error_code"] == expected_code
    assert res["error"] == vpn_providers.AWS_ERROR_MESSAGES[expected_code]


def test_aws_633_error_classification_never_leaks_interpolated_profile_or_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload_marker = "SAML_PAYLOAD_MARKER_999"
    samples = [
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": (
                        f"Cannot connect while SecretProfile-{payload_marker} "
                        "connection is being established "
                        f"https://sso.example.com/auth?token={payload_marker}"
                    ),
                }
            ),
            "ConnectionInProgress",
        ),
        # Anchored English template wins over a profile name containing another PascalCase code.
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": f"Already connected to profile 'ProfileNotFound-{payload_marker}'",
                }
            ),
            "ProfileAlreadyConnected",
        ),
        # Unanchored English phrase inside an arbitrary payload must not hijack classification.
        (
            json.dumps(
                {
                    "status": "Error",
                    "message": (
                        "Unexpected failure https://sso.example.com/"
                        f"?msg=Profile not found&t={payload_marker}"
                    ),
                }
            ),
            "cli_failed",
        ),
    ]
    for raw_stderr, expected_code in samples:
        assert payload_marker in raw_stderr
        monkeypatch.setattr(
            vpn_providers.subprocess,
            "run",
            lambda argv, _err=raw_stderr, **_kw: subprocess.CompletedProcess(
                argv, 1, stdout="", stderr=_err
            ),
        )
        adapter = vpn_providers.AwsVpnClientAdapter(cli_bin=tmp_path / "aws-vpn-client")
        res = adapter.request_connect("Corp Prod")
        assert res["ok"] is False
        assert res["error_code"] == expected_code
        expected_msg = (
            vpn_providers.AWS_ERROR_MESSAGES[expected_code]
            if expected_code in vpn_providers.AWS_ERROR_MESSAGES
            else vpn_providers.INTERNAL_ERROR_MESSAGES[expected_code]
        )
        assert res["error"] == expected_msg
        serialized = json.dumps(res)
        assert payload_marker not in serialized
        assert "SecretProfile" not in serialized
        assert "https://" not in serialized


def test_coordinator_recovers_after_633_already_connected_teardown_race_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduce the exact AWS VPN Client 6.3.3 teardown-window race across a daemon restart."""
    connect_calls = 0
    status_seq = [
        # Poll 1: initial observe -> pre-connect observe -> follow-up observe after rejection
        "NotConnected",
        "NotConnected",
        "NotConnected",
        # Poll 2 (after daemon restart): initial observe -> pre-connect observe -> connected
        "NotConnected",
        "NotConnected",
        "Connected",
    ]

    def fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal connect_calls
        cmd = argv[1]
        if cmd == "get-connection-status":
            status = status_seq.pop(0) if len(status_seq) > 1 else status_seq[0]
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"connection-status": status}), stderr=""
            )
        if cmd == "connect":
            connect_calls += 1
            if connect_calls == 1:
                return subprocess.CompletedProcess(
                    argv,
                    1,
                    stdout="",
                    stderr=json.dumps(
                        {"status": "Error", "message": "Already connected to profile"}
                    ),
                )
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"status": "WaitingForIdentity"}), stderr=""
            )
        raise AssertionError(f"unexpected argv: {argv}")

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    alerts: list[tuple[str, str, str]] = []
    adapter1 = vpn_providers.AwsVpnClientAdapter(cli_bin=tmp_path / "aws-vpn-client")
    coord1 = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter1},
        notify_fn=lambda t, b, k: alerts.append((t, b, k)) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    # Attempt 1: transient rejection schedules retry with zero breaker and zero alert.
    rep1 = coord1.ensure(req, auth_timeout_s=2.0)
    assert rep1.verdict == "disconnected"
    assert rep1.breaker_open is False
    assert rep1.detail == (
        f"{vpn_providers.AWS_ERROR_MESSAGES['ProfileAlreadyConnected']}; "
        "retrying automatically (1/3)"
    )
    assert alerts == []
    state1 = StateStore(tmp_path).load()
    assert state1["profiles"][req.name]["transient_connect_failures"] == 1
    assert state1["events"][-1]["kind"] == "connect_retry_scheduled"
    assert state1["events"][-1]["detail"] == (
        f"{vpn_providers.AWS_ERROR_MESSAGES['ProfileAlreadyConnected']} (attempt 1/3)"
    )

    # Poll 2 on a fresh coordinator instance (simulating daemon restart): connect succeeds
    # and clears transient_connect_failures before awaiting identity.
    adapter2 = vpn_providers.AwsVpnClientAdapter(cli_bin=tmp_path / "aws-vpn-client")
    coord2 = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter2},
        notify_fn=lambda t, b, k: alerts.append((t, b, k)) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    rep2 = coord2.ensure(req, auth_timeout_s=2.0)
    assert rep2.verdict == "connected_unverified"
    assert rep2.breaker_open is False
    assert connect_calls == 2
    assert alerts == []
    state2 = StateStore(tmp_path).load()
    assert "transient_connect_failures" not in state2["profiles"][req.name]
    assert [e["kind"] for e in state2["events"]] == [
        "connect_requested",
        "connect_retry_scheduled",
        "connect_requested",
        "connect_succeeded",
    ]


@pytest.mark.parametrize(
    ("error_code", "error_message"),
    [
        ("ProfileAlreadyConnected", vpn_providers.AWS_ERROR_MESSAGES["ProfileAlreadyConnected"]),
        ("ConnectionInProgress", vpn_providers.AWS_ERROR_MESSAGES["ConnectionInProgress"]),
        (
            "SamlCallbackPortUnavailable",
            vpn_providers.AWS_ERROR_MESSAGES["SamlCallbackPortUnavailable"],
        ),
        ("cli_timeout", vpn_providers.INTERNAL_ERROR_MESSAGES["cli_timeout"]),
        ("cli_failed", vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"]),
    ],
)
def test_coordinator_transient_connect_errors_retry_then_recover(
    tmp_path: Path, error_code: str, error_message: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    alerts: list[str] = []
    adapter = FakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "Connected"},
        ],
        connect_results=[
            {"ok": False, "error_code": error_code, "error": error_message},
            {"ok": True, "status": "WaitingForIdentity"},
        ],
    )
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep1 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep1.verdict == "disconnected"
    assert rep1.breaker_open is False
    assert rep1.detail == f"{error_message}; retrying automatically (1/3)"
    assert alerts == []
    assert StateStore(tmp_path).load()["profiles"][req.name]["transient_connect_failures"] == 1

    rep2 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep2.verdict == "connected_unverified"
    assert rep2.breaker_open is False
    assert len(adapter.connect_calls) == 2
    assert alerts == []
    assert "transient_connect_failures" not in StateStore(tmp_path).load()["profiles"][req.name]


def test_coordinator_persistent_transient_error_trips_breaker_on_third_attempt(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    alerts: list[str] = []
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["SamlCallbackPortUnavailable"]
    adapter = FakeAdapter(
        [{"status": "NotConnected"}],
        connect_result={
            "ok": False,
            "error_code": "SamlCallbackPortUnavailable",
            "error": err_msg,
        },
    )
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep1 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep1.verdict == "disconnected" and rep1.breaker_open is False
    assert rep1.detail == f"{err_msg}; retrying automatically (1/3)"
    assert alerts == []

    rep2 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep2.verdict == "disconnected" and rep2.breaker_open is False
    assert rep2.detail == f"{err_msg}; retrying automatically (2/3)"
    assert alerts == []
    assert StateStore(tmp_path).load()["profiles"][req.name]["transient_connect_failures"] == 2

    rep3 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep3.verdict == "needs_person"
    assert rep3.breaker_open is True
    assert rep3.breaker_reason == err_msg
    assert alerts == ["vpn:needs-person:example-vpn"]
    assert len(adapter.connect_calls) == 3
    pstate3 = StateStore(tmp_path).load()["profiles"][req.name]
    assert "transient_connect_failures" not in pstate3
    assert pstate3["breaker_cause"] == "connect_rejected"

    # Subsequent poll stays tripped without retrying or alerting again.
    rep4 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep4.verdict == "needs_person"
    assert len(adapter.connect_calls) == 3
    assert len(alerts) == 1


def test_coordinator_transient_connect_error_with_read_error_followup_retries_then_trips(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    alerts: list[str] = []
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["ProfileAlreadyConnected"]
    read_err = vpn_providers.INTERNAL_ERROR_MESSAGES["cli_timeout"]
    adapter = FakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "Error", "error_code": "cli_timeout", "error": read_err},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "Error", "error_code": "cli_timeout", "error": read_err},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "Error", "error_code": "cli_timeout", "error": read_err},
        ],
        connect_result={
            "ok": False,
            "error_code": "ProfileAlreadyConnected",
            "error": err_msg,
        },
    )
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep1 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep1.verdict == "error" and rep1.breaker_open is False
    assert rep1.detail == read_err
    assert alerts == []

    rep2 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep2.verdict == "error" and rep2.breaker_open is False
    assert rep2.detail == read_err
    assert alerts == []

    rep3 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep3.verdict == "error" and rep3.breaker_open is True
    assert rep3.breaker_reason == err_msg
    assert rep3.detail == read_err
    assert alerts == ["vpn:needs-person:example-vpn"]
    assert "transient_connect_failures" not in StateStore(tmp_path).load()["profiles"][req.name]


@pytest.mark.parametrize(
    ("error_code", "error_message"),
    [
        ("ProfileNotFound", vpn_providers.AWS_ERROR_MESSAGES["ProfileNotFound"]),
        ("AuthTimeout", vpn_providers.AWS_ERROR_MESSAGES["AuthTimeout"]),
        ("RouteConflict", vpn_providers.AWS_ERROR_MESSAGES["RouteConflict"]),
        ("MaxConnectionsReached", vpn_providers.AWS_ERROR_MESSAGES["MaxConnectionsReached"]),
        ("ValidationError", vpn_providers.AWS_ERROR_MESSAGES["ValidationError"]),
        ("cli_missing", vpn_providers.INTERNAL_ERROR_MESSAGES["cli_missing"]),
    ],
)
def test_coordinator_hard_connect_errors_trip_breaker_immediately(
    tmp_path: Path, error_code: str, error_message: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    store.update(
        lambda data: data["profiles"].update({req.name: {"transient_connect_failures": 1}})
    )
    alerts: list[str] = []
    adapter = FakeAdapter(
        [{"status": "NotConnected"}],
        connect_result={"ok": False, "error_code": error_code, "error": error_message},
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep = coord.ensure(req, auth_timeout_s=2.0)
    assert rep.verdict == "needs_person"
    assert rep.breaker_open is True
    assert rep.breaker_reason == error_message
    assert len(adapter.connect_calls) == 1
    assert alerts == ["vpn:needs-person:example-vpn"]
    pstate = store.load()["profiles"][req.name]
    assert "transient_connect_failures" not in pstate
    assert pstate["breaker_cause"] == "connect_rejected"


@pytest.mark.parametrize(
    ("followup_statuses", "expected_verdict"),
    [
        ([{"status": "Connected"}], "connected_unverified"),
        ([{"status": "Connecting"}], "recovering"),
        (
            [{"status": "WaitingForIdentity"}, {"status": "Connected"}],
            "connected_unverified",
        ),
    ],
)
def test_coordinator_transient_rejection_clears_counter_when_followup_active(
    tmp_path: Path, followup_statuses: list[dict[str, Any]], expected_verdict: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    store.update(
        lambda data: data["profiles"].update({req.name: {"transient_connect_failures": 2}})
    )
    alerts: list[str] = []
    adapter = FakeAdapter(
        [{"status": "NotConnected"}, {"status": "NotConnected"}, *followup_statuses],
        connect_result={
            "ok": False,
            "error_code": "ConnectionInProgress",
            "error": vpn_providers.AWS_ERROR_MESSAGES["ConnectionInProgress"],
        },
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep = coord.ensure(req, auth_timeout_s=2.0, native_settle_s=0.0)
    assert rep.verdict == expected_verdict
    assert rep.breaker_open is False
    assert len(adapter.connect_calls) == 1
    assert alerts == []
    assert "transient_connect_failures" not in store.load()["profiles"][req.name]


def test_coordinator_probe_clears_transient_connect_failures_on_connected(tmp_path: Path) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    store.update(
        lambda data: data["profiles"].update({req.name: {"transient_connect_failures": 2}})
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": FakeAdapter([{"status": "Connected"}])},
    )
    rep = coord.probe(req)
    assert rep.verdict == "connected_unverified"
    assert "transient_connect_failures" not in store.load()["profiles"][req.name]


@pytest.mark.parametrize("control", ["pause", "reset"])
@pytest.mark.parametrize("timing", ["before_sample", "during_observe"])
@pytest.mark.parametrize(
    ("error_code", "error_message"),
    [
        ("ProfileAlreadyConnected", vpn_providers.AWS_ERROR_MESSAGES["ProfileAlreadyConnected"]),
        ("ProfileNotFound", vpn_providers.AWS_ERROR_MESSAGES["ProfileNotFound"]),
    ],
)
def test_coordinator_control_race_during_connect_rejection_does_not_mutate_stale_state(
    tmp_path: Path, control: str, timing: str, error_code: str, error_message: str
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    # Pre-seed at 2 so an unguarded transient rejection would trip the breaker on attempt 3.
    store.update(
        lambda data: data["profiles"].update({req.name: {"transient_connect_failures": 2}})
    )
    alerts: list[str] = []
    adapter = FakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
        ],
        connect_result={"ok": False, "error_code": error_code, "error": error_message},
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    def apply_control() -> None:
        if control == "pause":
            coord.set_paused(req.name, True)
        else:
            coord.reset_breaker(req.name)

    if timing == "before_sample":
        orig_observe_method = coord._observe
        triggered = False

        def raced_observe(*args: Any, **kwargs: Any) -> tuple[Any, tuple[Any, ...]]:
            nonlocal triggered
            if not triggered and kwargs.get("connect_rejection") is not None:
                triggered = True
                apply_control()
            return orig_observe_method(*args, **kwargs)

        coord._observe = raced_observe  # type: ignore[method-assign]
    else:
        orig_adapter_observe = adapter.observe

        def raced_adapter_observe(profile: str) -> dict[str, Any]:
            res = orig_adapter_observe(profile)
            # Call 3 is the follow-up observe after request_connect failed.
            if len(adapter.observe_calls) == 3:
                apply_control()
            return res

        adapter.observe = raced_adapter_observe  # type: ignore[method-assign]

    rep = coord.ensure(req, auth_timeout_s=2.0)
    assert rep.breaker_open is False
    assert alerts == []
    pstate = store.load()["profiles"][req.name]
    assert "transient_connect_failures" not in pstate
    assert pstate.get("breaker_open", False) is False
    if control == "pause":
        assert rep.verdict == "paused"
        assert pstate["paused"] is True
    else:
        assert rep.verdict == "disconnected"


@pytest.mark.parametrize("malformed", [True, False, -5, "bad", 1.5, None])
def test_coordinator_malformed_transient_connect_failures_degrades_safely(
    tmp_path: Path, malformed: Any
) -> None:
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    store = StateStore(tmp_path)
    store.update(
        lambda data: data["profiles"].update({req.name: {"transient_connect_failures": malformed}})
    )
    alerts: list[str] = []
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["ProfileAlreadyConnected"]
    adapter = FakeAdapter(
        [{"status": "NotConnected"}, {"status": "NotConnected"}, {"status": "NotConnected"}],
        connect_result={
            "ok": False,
            "error_code": "ProfileAlreadyConnected",
            "error": err_msg,
        },
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    rep = coord.ensure(req, auth_timeout_s=2.0)
    assert rep.verdict == "disconnected"
    assert rep.breaker_open is False
    assert rep.detail == f"{err_msg}; retrying automatically (1/3)"
    assert alerts == []
    assert store.load()["profiles"][req.name]["transient_connect_failures"] == 1


# ---------------------------------------------------------------------------
# 10. Cross-profile vendor busy deferral & lock-screen post-unlock retry
# ---------------------------------------------------------------------------


class MultiProfileFakeAdapter:
    """Per-profile scriptable VPN adapter supporting list_connections/discover_profiles."""

    provider_name = "aws-vpn-client"

    def __init__(
        self,
        statuses_by_profile: dict[str, list[dict[str, Any]]],
        *,
        connect_results: dict[str, list[dict[str, Any]]] | None = None,
        connections: list[dict[str, Any]] | None = None,
        discovered: list[dict[str, Any]] | None = None,
        on_connect: Any | None = None,
    ) -> None:
        self._statuses = {k: list(v) for k, v in statuses_by_profile.items()}
        self._connect_results = (
            {k: list(v) for k, v in connect_results.items()} if connect_results else {}
        )
        self._connections = list(connections) if connections is not None else []
        self._discovered = list(discovered) if discovered is not None else []
        self._on_connect = on_connect
        self.observe_calls: list[str] = []
        self.connect_calls: list[str] = []
        self.list_connections_calls = 0
        self.discover_profiles_calls = 0

    def observe(self, profile_name: str) -> dict[str, Any]:
        self.observe_calls.append(profile_name)
        queue = self._statuses.get(profile_name)
        if not queue:
            return {"status": "NotConnected"}
        if len(queue) > 1:
            return queue.pop(0)
        return queue[0]

    def request_connect(self, profile_name: str) -> dict[str, Any]:
        self.connect_calls.append(profile_name)
        if self._on_connect is not None:
            self._on_connect(profile_name)
        queue = self._connect_results.get(profile_name)
        if queue:
            if len(queue) > 1:
                return dict(queue.pop(0))
            return dict(queue[0])
        return {"ok": True, "status": "WaitingForIdentity"}

    def list_connections(self) -> list[dict[str, Any]]:
        self.list_connections_calls += 1
        return list(self._connections)

    def discover_profiles(self) -> list[dict[str, Any]]:
        self.discover_profiles_calls += 1
        return list(self._discovered)


@pytest.mark.parametrize("peer_status", ["Connecting", "Reconnecting", "WaitingForIdentity"])
@pytest.mark.parametrize("force", [False, True])
def test_coordinator_proactive_peer_busy_deferral_and_redaction(
    tmp_path: Path, peer_status: str, force: bool
) -> None:
    req = ProfileRequirement(name="Alpha VPN", profile_name="Alpha VPN")
    peer_name = "Secret Sibling Corp"
    store = StateStore(tmp_path)
    alerts: list[str] = []
    adapter = MultiProfileFakeAdapter(
        {
            "Alpha VPN": [{"status": "NotConnected"}],
            peer_name: [{"status": peer_status}],
        }
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep = coord.ensure(
        req,
        auth_timeout_s=2.0,
        force=force,
        peer_profiles=(peer_name, "Alpha VPN", "", peer_name),
    )
    assert rep.verdict == "disconnected"
    assert rep.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    assert rep.breaker_open is False
    assert adapter.connect_calls == []
    assert alerts == []
    assert adapter.list_connections_calls == 0
    assert adapter.discover_profiles_calls == 0
    assert peer_name not in rep.detail
    assert peer_name not in str(rep.breaker_reason)
    saved = store.load()
    assert peer_name not in json.dumps(saved)
    assert "transient_connect_failures" not in saved["profiles"].get(req.name, {})

    # Once the sibling finishes establishing its connection, Alpha VPN connects cleanly.
    adapter._statuses[peer_name] = [{"status": "Connected"}]
    adapter._statuses["Alpha VPN"] = [
        {"status": "NotConnected"},
        {"status": "NotConnected"},
        {"status": "Connected"},
    ]
    rep2 = coord.ensure(req, auth_timeout_s=2.0, force=force, peer_profiles=(peer_name,))
    assert rep2.verdict == "connected_unverified"
    assert adapter.connect_calls == ["Alpha VPN"]
    assert alerts == []


def test_coordinator_proactive_peer_deferral_with_force_does_not_clear_existing_breaker(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Alpha VPN", profile_name="Alpha VPN")
    peer_name = "Secret Sibling Corp"
    store = StateStore(tmp_path)
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "breaker_open": True,
                    "breaker_cause": "identity",
                    "breaker_reason": "Prior auth timeout",
                }
            }
        )
    )
    adapter = MultiProfileFakeAdapter(
        {
            "Alpha VPN": [{"status": "NotConnected"}],
            peer_name: [{"status": "WaitingForIdentity"}],
        }
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: pytest.fail("must not notify on peer deferral"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep = coord.ensure(req, force=True, peer_profiles=(peer_name,))
    assert rep.verdict == "disconnected"
    assert rep.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    assert adapter.connect_calls == []
    pstate = store.load()["profiles"][req.name]
    assert pstate["breaker_open"] is True
    assert pstate["breaker_cause"] == "identity"


@pytest.mark.parametrize("peer_status", ["Error", "Unavailable", "Unknown"])
def test_coordinator_unreadable_peer_does_not_starve_reconnect(
    tmp_path: Path, peer_status: str
) -> None:
    req = ProfileRequirement(name="Alpha VPN", profile_name="Alpha VPN")
    adapter = MultiProfileFakeAdapter(
        {
            "Alpha VPN": [
                {"status": "NotConnected"},
                {"status": "NotConnected"},
                {"status": "Connected"},
            ],
            "Broken Peer": [{"status": peer_status}],
        }
    )
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    rep = coord.ensure(req, auth_timeout_s=2.0, peer_profiles=("Broken Peer",))
    assert rep.verdict == "connected_unverified"
    assert adapter.connect_calls == ["Alpha VPN"]


def test_service_two_profiles_defer_sibling_on_tick_one_and_connect_on_tick_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ConfigManager(tmp_path)
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Alpha VPN, Beta VPN")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)

    state: dict[str, str] = {"Alpha VPN": "NotConnected", "Beta VPN": "NotConnected"}
    tick = [0]

    class TickAdapter:
        provider_name = "aws-vpn-client"

        def __init__(self) -> None:
            self.connect_calls: list[str] = []

        def observe(self, profile_name: str) -> dict[str, Any]:
            return {"status": state[profile_name]}

        def request_connect(self, profile_name: str) -> dict[str, Any]:
            # Simulate AWS VPN Client rejecting concurrent establishment.
            for other, other_status in state.items():
                if other != profile_name and other_status in (
                    "Connecting",
                    "Reconnecting",
                    "WaitingForIdentity",
                ):
                    return {
                        "ok": False,
                        "error_code": "ConnectionInProgress",
                        "error": vpn_providers.AWS_ERROR_MESSAGES["ConnectionInProgress"],
                    }
            self.connect_calls.append(profile_name)
            state[profile_name] = "Connecting" if profile_name == "Alpha VPN" else "Connected"
            return {"ok": True, "status": state[profile_name]}

        def discover_profiles(self) -> list[dict[str, Any]]:
            return []

    def advance_sleep(_step: float) -> None:
        if tick[0] == 0:
            tick[0] = 1
            # Between tick 1 and tick 2, Alpha VPN finishes connecting.
            state["Alpha VPN"] = "Connected"

    adapter = TickAdapter()
    store = StateStore(tmp_path)
    alerts: list[str] = []
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rc = vpn_service.run_service(
        tmp_path,
        interval_s=1.0,
        iterations=2,
        coordinator=coord,
        sleep_fn=advance_sleep,
    )
    assert rc == 0
    assert adapter.connect_calls == ["Alpha VPN", "Beta VPN"]
    assert state == {"Alpha VPN": "Connected", "Beta VPN": "Connected"}
    assert alerts == []
    saved = store.load()
    for name in ("Alpha VPN", "Beta VPN"):
        pstate = saved["profiles"].get(name, {})
        assert "transient_connect_failures" not in pstate
        assert pstate.get("breaker_open", False) is False


@pytest.mark.parametrize("error_code", ["ConnectionInProgress", "SamlCallbackPortUnavailable"])
@pytest.mark.parametrize("source", ["list_connections", "discover_status", "discover_observe"])
def test_coordinator_reactive_fallback_defers_for_unconfigured_busy_peer(
    tmp_path: Path, error_code: str, source: str
) -> None:
    req = ProfileRequirement(name="Alpha VPN", profile_name="Alpha VPN")
    secret_peer = "Unconfigured Secret VPN"
    err_msg = vpn_providers.AWS_ERROR_MESSAGES[error_code]
    connections: list[dict[str, Any]] = []
    discovered: list[dict[str, Any]] = []
    statuses: dict[str, list[dict[str, Any]]] = {
        "Alpha VPN": [{"status": "NotConnected"}],
    }
    if source == "list_connections":
        connections = [{"profile-name": secret_peer, "connection-status": "Connecting"}]
    elif source == "discover_status":
        discovered = [{"name": secret_peer, "status": "WaitingForIdentity"}]
    else:
        discovered = [
            {"name": "Already Connected Peer", "status": "Connected"},
            {"name": secret_peer, "status": "Unknown"},
        ]
        statuses[secret_peer] = [{"status": "WaitingForIdentity"}]

    adapter = MultiProfileFakeAdapter(
        statuses,
        connect_results={"Alpha VPN": [{"ok": False, "error_code": error_code, "error": err_msg}]},
        connections=connections,
        discovered=discovered,
    )
    store = StateStore(tmp_path)
    alerts: list[str] = []
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep = coord.ensure(req, auth_timeout_s=2.0)
    assert rep.verdict == "disconnected"
    assert rep.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    assert rep.breaker_open is False
    assert alerts == []
    assert secret_peer not in rep.detail
    assert secret_peer not in json.dumps(store.load())
    assert "transient_connect_failures" not in store.load()["profiles"].get(req.name, {})
    if source == "discover_observe":
        assert "Already Connected Peer" not in adapter.observe_calls
        assert secret_peer in adapter.observe_calls


def test_coordinator_reactive_fallback_still_trips_after_three_retries_when_no_peer_busy(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Alpha VPN", profile_name="Alpha VPN")
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["ConnectionInProgress"]
    # 15 unknown profiles prove vendor scan caps observe probes at 10 per attempt.
    discovered = [{"name": f"IdlePeer-{idx}", "status": "Unknown"} for idx in range(15)]
    statuses: dict[str, list[dict[str, Any]]] = {
        "Alpha VPN": [{"status": "NotConnected"}],
        **{f"IdlePeer-{idx}": [{"status": "NotConnected"}] for idx in range(15)},
    }
    adapter = MultiProfileFakeAdapter(
        statuses,
        connect_results={
            "Alpha VPN": [{"ok": False, "error_code": "ConnectionInProgress", "error": err_msg}]
        },
        connections=[{"profile-name": "Other Connected", "connection-status": "Connected"}],
        discovered=discovered,
    )
    store = StateStore(tmp_path)
    alerts: list[str] = []
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep1 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep1.verdict == "disconnected" and rep1.breaker_open is False
    peer_probes_first_attempt = [p for p in adapter.observe_calls if p.startswith("IdlePeer-")]
    assert len(peer_probes_first_attempt) == 10

    rep2 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep2.verdict == "disconnected" and rep2.breaker_open is False

    rep3 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep3.verdict == "needs_person"
    assert rep3.breaker_open is True
    assert alerts == ["vpn:needs-person:alpha-vpn"]
    assert store.load()["profiles"][req.name]["breaker_cause"] == "connect_rejected"


def test_coordinator_reactive_fallback_awaits_identity_if_followup_is_waiting(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Alpha VPN", profile_name="Alpha VPN")
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["ConnectionInProgress"]
    adapter = MultiProfileFakeAdapter(
        {
            "Alpha VPN": [
                {"status": "NotConnected"},
                {"status": "NotConnected"},
                {"status": "WaitingForIdentity"},
                {"status": "Connected"},
            ]
        },
        connect_results={
            "Alpha VPN": [{"ok": False, "error_code": "ConnectionInProgress", "error": err_msg}]
        },
        connections=[{"profile-name": "Other Busy", "connection-status": "Connecting"}],
    )
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: pytest.fail("must not notify when identity succeeds"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    rep = coord.ensure(req, auth_timeout_s=2.0)
    assert rep.verdict == "connected_unverified"
    assert rep.breaker_open is False


def test_cli_ensure_single_profile_passes_configured_siblings_as_peers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = ConfigManager(tmp_path)
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Alpha VPN, Secret Peer")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)

    adapter = MultiProfileFakeAdapter(
        {
            "Alpha VPN": [{"status": "NotConnected"}],
            "Secret Peer": [{"status": "WaitingForIdentity"}],
        }
    )
    store = StateStore(tmp_path)
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    monkeypatch.setattr(vpn_cli, "build_coordinator", lambda _root: coord)

    for argv in (["ensure", "Alpha VPN", "--json"], ["ensure", "Alpha VPN", "--force", "--json"]):
        rc = vpn_cli.main(_parse_vpn_args(argv), config_dir=tmp_path)
        raw_out = capsys.readouterr().out
        assert rc == 2
        [report] = json.loads(raw_out)
        assert report["verdict"] == "disconnected"
        assert report["detail"] == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
        assert "Secret Peer" not in raw_out
        assert adapter.connect_calls == []
    assert "Secret Peer" not in json.dumps(store.load())


def test_coordinator_lock_screen_timeout_retries_once_after_unlock_and_honors_guards(
    tmp_path: Path,
) -> None:
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    locked_state: list[bool | None] = [True]
    idle_state = [120.0]
    alerts: list[str] = []
    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)
    adapter = MultiProfileFakeAdapter(
        {
            "Minerva Agents": [
                {"status": "NotConnected"},
                {"status": "NotConnected"},
                {"status": "WaitingForIdentity"},
            ],
            "Pergamon": [{"status": "Connected"}],
        }
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: idle_state[0],
        lock_screen_fn=lambda: locked_state[0],
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )

    # 1. Auth times out while screen is locked -> trips identity_locked breaker.
    rep1 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep1.verdict == "needs_person"
    assert rep1.breaker_open is True
    assert alerts == ["vpn:needs-person:minerva-agents"]
    assert len(adapter.connect_calls) == 1
    pstate = store.load()["profiles"][req.name]
    assert pstate["breaker_cause"] == "identity_locked"
    assert not pstate.get("lock_screen_retry_used")

    # 2. Still locked + NotConnected -> remains needs_person, no connect.
    adapter._statuses[req.name] = [{"status": "NotConnected"}]
    rep_locked = coord.ensure(req, auth_timeout_s=2.0)
    assert rep_locked.verdict == "needs_person"
    assert len(adapter.connect_calls) == 1

    # 3. Unknown lock state (None) + NotConnected -> fails closed as needs_person.
    locked_state[0] = None
    rep_unknown = coord.ensure(req, auth_timeout_s=2.0)
    assert rep_unknown.verdict == "needs_person"
    assert len(adapter.connect_calls) == 1

    # 4. Unlocked, but vendor is STILL WaitingForIdentity -> remains needs_person.
    locked_state[0] = False
    adapter._statuses[req.name] = [{"status": "WaitingForIdentity"}]
    rep_waiting = coord.ensure(req, auth_timeout_s=2.0)
    assert rep_waiting.verdict == "needs_person"
    assert len(adapter.connect_calls) == 1
    assert store.load()["profiles"][req.name]["breaker_cause"] == "identity_locked"

    # 5. Unlocked + NotConnected + user actively typing -> focus-deferred, breaker kept open.
    adapter._statuses[req.name] = [{"status": "NotConnected"}]
    idle_state[0] = 5.0
    rep_focus = coord.ensure(req, auth_timeout_s=2.0, defer_while_active_s=20.0)
    assert rep_focus.verdict == "disconnected"
    assert "focus theft" in rep_focus.detail
    assert len(adapter.connect_calls) == 1
    pstate_focus = store.load()["profiles"][req.name]
    assert pstate_focus["breaker_open"] is True
    assert pstate_focus["breaker_cause"] == "identity_locked"
    assert "lock_screen_retry_used" not in pstate_focus

    # 6. Unlocked + NotConnected + idle + sibling busy -> peer-deferred, breaker kept open.
    idle_state[0] = 120.0
    adapter._statuses["Pergamon"] = [{"status": "Connecting"}]
    rep_peer = coord.ensure(
        req, auth_timeout_s=2.0, defer_while_active_s=20.0, peer_profiles=("Pergamon",)
    )
    assert rep_peer.verdict == "disconnected"
    assert rep_peer.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    assert len(adapter.connect_calls) == 1
    pstate_peer = store.load()["profiles"][req.name]
    assert pstate_peer["breaker_open"] is True
    assert pstate_peer["breaker_cause"] == "identity_locked"
    assert "lock_screen_retry_used" not in pstate_peer

    # 7. Sibling finishes -> unlocked + idle + NotConnected clears breaker ONCE and connects!
    adapter._statuses["Pergamon"] = [{"status": "Connected"}]
    seen_retry_flag: list[bool] = []

    def capture_retry_flag(_profile: str) -> None:
        seen_retry_flag.append(
            bool(store.load()["profiles"][req.name].get("lock_screen_retry_used"))
        )

    adapter._on_connect = capture_retry_flag
    adapter._statuses[req.name] = [
        {"status": "NotConnected"},
        {"status": "NotConnected"},
        {"status": "Connected"},
    ]
    rep_ok = coord.ensure(
        req, auth_timeout_s=2.0, defer_while_active_s=20.0, peer_profiles=("Pergamon",)
    )
    assert rep_ok.verdict == "connected_unverified"
    assert rep_ok.breaker_open is False
    assert len(adapter.connect_calls) == 2
    assert seen_retry_flag == [True]
    saved = store.load()
    assert "lock_screen_retry_used" not in saved["profiles"][req.name]
    assert any(
        ev["kind"] == "breaker_cleared"
        and ev["detail"] == "Screen unlocked after lock-screen auth timeout; retrying once"
        for ev in saved["events"]
    )


def test_coordinator_probe_and_controls_clear_lock_screen_retry_used(tmp_path: Path) -> None:
    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)

    # Probe observing Connected clears stale lock_screen_retry_used even if breaker is closed.
    store.update(lambda data: data["profiles"].update({req.name: {"lock_screen_retry_used": True}}))
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": FakeAdapter([{"status": "Connected"}])},
    )
    assert coord.probe(req).verdict == "connected_unverified"
    assert "lock_screen_retry_used" not in store.load()["profiles"][req.name]

    # set_paused clears both lock_screen_retry_used and identity_pending_locked.
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "lock_screen_retry_used": True,
                    "identity_pending_reason": "timeout",
                    "identity_pending_locked": True,
                }
            }
        )
    )
    coord.set_paused(req.name, True)
    pstate_paused = store.load()["profiles"][req.name]
    assert "lock_screen_retry_used" not in pstate_paused
    assert "identity_pending_locked" not in pstate_paused

    # Manual force=True ensure clears lock_screen_retry_used too.
    coord.set_paused(req.name, False)
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "breaker_open": True,
                    "breaker_cause": "identity",
                    "breaker_reason": "Prior auth timeout",
                    "lock_screen_retry_used": True,
                }
            }
        )
    )
    seen_after_force: list[bool] = []
    adapter = MultiProfileFakeAdapter(
        {
            req.name: [
                {"status": "NotConnected"},
                {"status": "NotConnected"},
                {"status": "Connected"},
            ]
        },
        on_connect=lambda _p: seen_after_force.append(
            "lock_screen_retry_used" in store.load()["profiles"][req.name]
        ),
    )
    coord_force = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    assert coord_force.ensure(req, force=True, auth_timeout_s=2.0).verdict == "connected_unverified"
    assert seen_after_force == [False]


@pytest.mark.parametrize("retry_screen_locked", [False, True])
def test_coordinator_lock_screen_retry_is_strictly_one_shot(
    tmp_path: Path, retry_screen_locked: bool
) -> None:
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    locked_state = [True]
    alerts: list[str] = []
    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)

    def flip_lock_during_retry(_profile: str) -> None:
        if len(adapter.connect_calls) == 2:
            # Simulate either staying unlocked or re-locking mid-retry.
            locked_state[0] = retry_screen_locked

    adapter = MultiProfileFakeAdapter(
        {
            req.name: [
                {"status": "NotConnected"},
                {"status": "NotConnected"},
                {"status": "WaitingForIdentity"},
            ]
        },
        on_connect=flip_lock_during_retry,
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: locked_state[0],
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )

    # Initial lock-screen timeout -> identity_locked.
    rep1 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep1.verdict == "needs_person"
    assert store.load()["profiles"][req.name]["breaker_cause"] == "identity_locked"
    assert len(adapter.connect_calls) == 1

    # Unlock + NotConnected -> triggers the ONE allowed post-unlock retry, which also times out.
    locked_state[0] = False
    adapter._statuses[req.name] = [
        {"status": "NotConnected"},
        {"status": "NotConnected"},
        {"status": "WaitingForIdentity"},
    ]
    rep2 = coord.ensure(req, auth_timeout_s=2.0)
    assert rep2.verdict == "needs_person"
    assert rep2.breaker_open is True
    assert len(adapter.connect_calls) == 2
    pstate2 = store.load()["profiles"][req.name]
    assert pstate2["breaker_cause"] == "identity"
    assert pstate2["lock_screen_retry_used"] is True

    # Subsequent unlocks + NotConnected NEVER retry again.
    locked_state[0] = False
    adapter._statuses[req.name] = [{"status": "NotConnected"}]
    for _ in range(3):
        rep_next = coord.ensure(req, auth_timeout_s=2.0)
        assert rep_next.verdict == "needs_person"
        assert rep_next.breaker_open is True
    assert len(adapter.connect_calls) == 2

    # Manual reset clears both the breaker and lock_screen_retry_used.
    coord.reset_breaker(req.name)
    pstate_reset = store.load()["profiles"][req.name]
    assert pstate_reset["breaker_open"] is False
    assert "lock_screen_retry_used" not in pstate_reset


def test_coordinator_pending_lock_screen_cutoff_survives_errors_and_restart(
    tmp_path: Path,
) -> None:
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)
    alerts: list[str] = []

    # Cutoff happens while screen is locked and vendor returns unreadable Error.
    adapter1 = FakeAdapter(
        [
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "Error", "error": "AWS VPN Client returned invalid JSON"},
        ]
    )
    coord1 = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter1},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: True,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    rep1 = coord1.ensure(req, auth_timeout_s=2.0)
    assert rep1.verdict == "error"
    assert rep1.breaker_open is False
    assert alerts == []
    pstate1 = store.load()["profiles"][req.name]
    assert pstate1["identity_pending_reason"]
    assert pstate1["identity_pending_locked"] is True

    # Simulate daemon restart with fresh VpnCoordinator reading the same StateStore.
    locked_state = [True]
    adapter2 = FakeAdapter(
        [
            {"status": "Unavailable", "error": "AWS VPN Client CLI is not installed"},
            {"status": "Unknown"},
            {"status": "NotConnected"},
        ]
    )
    coord2 = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter2},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: locked_state[0],
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )

    # Unreadable statuses preserve pending lock-screen metadata.
    assert coord2.ensure(req, auth_timeout_s=2.0).verdict == "error"
    assert coord2.ensure(req, auth_timeout_s=2.0).verdict == "error"
    pstate_still_pending = store.load()["profiles"][req.name]
    assert pstate_still_pending["identity_pending_reason"]
    assert pstate_still_pending["identity_pending_locked"] is True

    # Read-only probe must not trip or clear pending lock-screen state.
    probe_rep = coord2.probe(req)
    assert probe_rep.verdict == "disconnected"
    assert probe_rep.breaker_open is False
    assert store.load()["profiles"][req.name]["identity_pending_locked"] is True

    # Definite NotConnected during ensure resolves to identity_locked and pops pending keys.
    rep_resolve = coord2.ensure(req, auth_timeout_s=2.0)
    assert rep_resolve.verdict == "needs_person"
    assert rep_resolve.breaker_open is True
    assert alerts == ["vpn:needs-person:minerva-agents"]
    pstate_tripped = store.load()["profiles"][req.name]
    assert pstate_tripped["breaker_cause"] == "identity_locked"
    assert "identity_pending_reason" not in pstate_tripped
    assert "identity_pending_locked" not in pstate_tripped

    # Once unlocked, one-shot post-unlock retry succeeds and clears lock_screen_retry_used.
    locked_state[0] = False
    adapter2._statuses = [
        {"status": "NotConnected"},
        {"status": "NotConnected"},
        {"status": "Connected"},
    ]
    rep_recovered = coord2.ensure(req, auth_timeout_s=2.0)
    assert rep_recovered.verdict == "connected_unverified"
    assert rep_recovered.breaker_open is False
    assert adapter2.connect_calls == [req.profile_name]
    assert "lock_screen_retry_used" not in store.load()["profiles"][req.name]


def test_coordinator_pending_lock_screen_cleared_on_native_handoff_and_respects_used_flag(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)

    # Handoff to native recovery pops identity_pending_locked alongside identity_pending_reason.
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "identity_pending_reason": "Auth did not complete",
                    "identity_pending_locked": True,
                }
            }
        )
    )
    coord_handoff = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": FakeAdapter([{"status": "Connecting"}])},
        notify_fn=lambda *_: pytest.fail("native handoff must not alert"),
        lock_screen_fn=lambda: True,
        sleep_fn=lambda _: None,
    )
    rep_handoff = coord_handoff.ensure(req, native_settle_s=0.0)
    assert rep_handoff.verdict == "recovering"
    pstate_handoff = store.load()["profiles"][req.name]
    assert "identity_pending_reason" not in pstate_handoff
    assert "identity_pending_locked" not in pstate_handoff

    # If lock_screen_retry_used is already True, resolving a pending locked cutoff
    # trips a permanent identity breaker.
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "identity_pending_reason": "Auth did not complete",
                    "identity_pending_locked": True,
                    "lock_screen_retry_used": True,
                }
            }
        )
    )
    alerts: list[str] = []
    coord_used = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": FakeAdapter([{"status": "NotConnected"}])},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    rep_used = coord_used.ensure(req, auth_timeout_s=2.0)
    assert rep_used.verdict == "needs_person"
    assert rep_used.breaker_open is True
    assert store.load()["profiles"][req.name]["breaker_cause"] == "identity"
    assert alerts == ["vpn:needs-person:minerva-agents"]


def test_coordinator_pending_locked_cutoff_resolving_after_unlock_reports_needs_person_then_retries(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)
    pending_reason = (
        "Auth did not complete within 35s (last=WaitingForIdentity, screen_locked=True); "
        "likely IdP login/MFA or lock-screen prompt required"
    )
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "identity_pending_reason": pending_reason,
                    "identity_pending_locked": True,
                }
            }
        )
    )
    alerts: list[str] = []
    lock_calls = 0

    def unlocked_probe() -> bool:
        nonlocal lock_calls
        lock_calls += 1
        return False

    adapter = FakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "Connected"},
        ]
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=unlocked_probe,
        sleep_fn=lambda _: None,
    )

    # First ensure resolves the persisted locked cutoff: must report needs_person
    # with breaker_reason matching the emitted alert and skip lock_screen_fn().
    rep_trip = coord.ensure(req, auth_timeout_s=2.0)
    assert rep_trip.verdict == "needs_person"
    assert rep_trip.breaker_open is True
    assert rep_trip.breaker_reason == pending_reason
    assert rep_trip.detail == pending_reason
    assert alerts == ["vpn:needs-person:minerva-agents"]
    assert lock_calls == 0
    assert adapter.connect_calls == []
    pstate_tripped = store.load()["profiles"][req.name]
    assert pstate_tripped["breaker_cause"] == "identity_locked"
    assert "identity_pending_reason" not in pstate_tripped
    assert "identity_pending_locked" not in pstate_tripped

    # Subsequent ensure on the unlocked host admits the one-shot post-unlock retry.
    rep_retry = coord.ensure(req, auth_timeout_s=2.0)
    assert rep_retry.verdict == "connected_unverified"
    assert rep_retry.breaker_open is False
    assert adapter.connect_calls == [req.profile_name]
    assert alerts == ["vpn:needs-person:minerva-agents"]
    assert "lock_screen_retry_used" not in store.load()["profiles"][req.name]


def test_coordinator_unlock_between_cutoff_and_report_preserves_needs_person_without_extra_probe(
    tmp_path: Path,
) -> None:
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)
    alerts: list[str] = []
    # 1st call: before request_connect -> True; 2nd call: _await_identity cutoff -> True;
    # any unexpected 3rd call during _report_from_observation would see False.
    lock_results = [True, True, False]
    lock_calls = 0

    def flapping_lock() -> bool:
        nonlocal lock_calls
        idx = min(lock_calls, len(lock_results) - 1)
        lock_calls += 1
        return lock_results[idx]

    adapter = FakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "NotConnected"},
        ]
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=flapping_lock,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )

    rep = coord.ensure(req, auth_timeout_s=2.0)
    assert rep.verdict == "needs_person"
    assert rep.breaker_open is True
    assert rep.breaker_reason is not None
    assert rep.detail == rep.breaker_reason
    assert alerts == ["vpn:needs-person:minerva-agents"]
    # Exactly 2 probes: pre-connect in ensure() + cutoff in _await_identity();
    # _report_from_observation() must NOT re-query lock_screen_fn when just_tripped=True.
    assert lock_calls == 2
    assert store.load()["profiles"][req.name]["breaker_cause"] == "identity_locked"


def test_coordinator_reactive_peer_deferral_restores_identity_locked_breaker_across_relock(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)
    tripped_at = "2026-12-04T09:00:00+00:00"
    original_reason = "Auth did not complete within 35s (screen_locked=True)"
    original_episode = "ep-locked-123"
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "breaker_open": True,
                    "breaker_cause": "identity_locked",
                    "breaker_reason": original_reason,
                    "breaker_episode": original_episode,
                    "tripped_at": tripped_at,
                    "notified_incident": True,
                }
            }
        )
    )
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["ConnectionInProgress"]
    locked_state = [False]
    alerts: list[str] = []
    adapter = MultiProfileFakeAdapter(
        {req.name: [{"status": "NotConnected"}]},
        connect_results={
            req.name: [{"ok": False, "error_code": "ConnectionInProgress", "error": err_msg}]
        },
        connections=[
            {"profile-name": "Unconfigured Peer", "connection-status": "WaitingForIdentity"}
        ],
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: locked_state[0],
        sleep_fn=lambda _: None,
    )

    # 1. Unlocked poll attempts post-unlock retry, hits reactive unconfigured-peer
    #    busy rejection, defers cleanly, and restores exact identity_locked state.
    rep_defer = coord.ensure(req, auth_timeout_s=2.0)
    assert rep_defer.verdict == "disconnected"
    assert rep_defer.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    assert rep_defer.breaker_open is True
    assert rep_defer.breaker_reason == original_reason
    assert len(adapter.connect_calls) == 1
    assert alerts == []
    pstate_restored = store.load()["profiles"][req.name]
    assert pstate_restored["breaker_open"] is True
    assert pstate_restored["breaker_cause"] == "identity_locked"
    assert pstate_restored["breaker_reason"] == original_reason
    assert pstate_restored["breaker_episode"] == original_episode
    assert pstate_restored["tripped_at"] == tripped_at
    assert pstate_restored["notified_incident"] is True
    assert "lock_screen_retry_used" not in pstate_restored

    # 2. Screen re-locks before next poll: stays needs_person with zero connect calls.
    locked_state[0] = True
    rep_relocked = coord.ensure(req, auth_timeout_s=2.0)
    assert rep_relocked.verdict == "needs_person"
    assert rep_relocked.breaker_open is True
    assert rep_relocked.breaker_reason == original_reason
    assert len(adapter.connect_calls) == 1
    assert alerts == []

    # 3. Screen unlocks again and unconfigured peer is idle -> one-shot retry succeeds.
    locked_state[0] = False
    adapter._connections = []
    adapter._connect_results[req.name] = [{"ok": True, "status": "WaitingForIdentity"}]
    adapter._statuses[req.name] = [
        {"status": "NotConnected"},
        {"status": "NotConnected"},
        {"status": "Connected"},
    ]
    rep_ok = coord.ensure(req, auth_timeout_s=2.0)
    assert rep_ok.verdict == "connected_unverified"
    assert rep_ok.breaker_open is False
    assert len(adapter.connect_calls) == 2
    assert alerts == []
    assert "lock_screen_retry_used" not in store.load()["profiles"][req.name]


def test_coordinator_reactive_peer_deferral_with_force_restores_permanent_identity_breaker(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)
    original_reason = "Manual IdP login required"
    original_episode = "ep-perm-456"
    tripped_at = "2026-12-04T09:05:00+00:00"
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "breaker_open": True,
                    "breaker_cause": "identity",
                    "breaker_reason": original_reason,
                    "breaker_episode": original_episode,
                    "tripped_at": tripped_at,
                    "notified_incident": True,
                }
            }
        )
    )
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["SamlCallbackPortUnavailable"]
    adapter = MultiProfileFakeAdapter(
        {req.name: [{"status": "NotConnected"}]},
        connect_results={
            req.name: [{"ok": False, "error_code": "SamlCallbackPortUnavailable", "error": err_msg}]
        },
        connections=[{"profile-name": "Other Unconfigured", "connection-status": "Connecting"}],
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: pytest.fail("must not alert on forced peer deferral"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep_defer = coord.ensure(req, force=True, auth_timeout_s=2.0)
    assert rep_defer.verdict == "disconnected"
    assert rep_defer.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    assert rep_defer.breaker_open is True
    assert rep_defer.breaker_reason == original_reason
    assert len(adapter.connect_calls) == 1

    pstate = store.load()["profiles"][req.name]
    assert pstate["breaker_open"] is True
    assert pstate["breaker_cause"] == "identity"
    assert pstate["breaker_reason"] == original_reason
    assert pstate["breaker_episode"] == original_episode
    assert pstate["tripped_at"] == tripped_at
    assert pstate["notified_incident"] is True

    # Subsequent non-forced poll must stay needs_person and never auto-connect.
    adapter._connections = []
    rep_next = coord.ensure(req, force=False, auth_timeout_s=2.0)
    assert rep_next.verdict == "needs_person"
    assert rep_next.breaker_open is True
    assert rep_next.breaker_reason == original_reason
    assert len(adapter.connect_calls) == 1


@pytest.mark.parametrize("concurrent_op", ["reset_breaker", "set_paused"])
def test_coordinator_reactive_peer_deferral_restore_respects_cas_guard(
    tmp_path: Path, concurrent_op: str
) -> None:
    req = ProfileRequirement(name="Minerva Agents", profile_name="Minerva Agents")
    store = StateStore(tmp_path)
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "breaker_open": True,
                    "breaker_cause": "identity_locked",
                    "breaker_reason": "Locked timeout",
                    "breaker_episode": "ep-cas-789",
                    "notified_incident": True,
                }
            }
        )
    )
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["ConnectionInProgress"]
    triggered = False

    class RacingPeerAdapter(MultiProfileFakeAdapter):
        def list_connections(self) -> list[dict[str, Any]]:
            nonlocal triggered
            if not triggered:
                triggered = True
                if concurrent_op == "reset_breaker":
                    coord.reset_breaker(req.name)
                else:
                    coord.set_paused(req.name, True)
            return super().list_connections()

    adapter = RacingPeerAdapter(
        {req.name: [{"status": "NotConnected"}]},
        connect_results={
            req.name: [{"ok": False, "error_code": "ConnectionInProgress", "error": err_msg}]
        },
        connections=[{"profile-name": "Other Busy", "connection-status": "Connecting"}],
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: pytest.fail("must not alert"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )

    rep = coord.ensure(req, auth_timeout_s=2.0)
    pstate = store.load()["profiles"][req.name]
    assert pstate["breaker_open"] is False
    assert "lock_screen_retry_used" not in pstate
    if concurrent_op == "reset_breaker":
        assert rep.verdict == "disconnected"
        assert rep.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
        assert rep.breaker_open is False
    else:
        assert rep.verdict == "paused"
        assert rep.paused is True
        assert pstate["paused"] is True


def test_coordinator_vendor_scan_normalizes_self_name_and_checks_post_cap_in_progress_status(
    tmp_path: Path,
) -> None:
    # 1. Whitespace-padded profile_name must not self-match as a busy peer in list_connections.
    req_padded = ProfileRequirement(name="Alpha VPN", profile_name="  Alpha VPN  ")
    adapter_self = MultiProfileFakeAdapter(
        {"  Alpha VPN  ": [{"status": "NotConnected"}]},
        connections=[{"profile-name": "Alpha VPN", "connection-status": "Connecting"}],
    )
    assert (
        VpnCoordinator._other_profile_in_progress(
            adapter_self, req_padded, (), include_vendor_scan=True
        )
        is False
    )

    # 2. An 11th discovered profile with an already-in-progress entry status must still
    #    trigger deferral even after 10 Unknown entries exhausted the observe() probe cap.
    req = ProfileRequirement(name="Alpha VPN", profile_name="Alpha VPN")
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["ConnectionInProgress"]
    discovered = [{"name": f"IdlePeer-{idx}", "status": "Unknown"} for idx in range(10)]
    discovered.append({"name": "Eleventh Busy Peer", "status": "WaitingForIdentity"})
    statuses: dict[str, list[dict[str, Any]]] = {
        "Alpha VPN": [{"status": "NotConnected"}],
        **{f"IdlePeer-{idx}": [{"status": "NotConnected"}] for idx in range(10)},
    }
    adapter = MultiProfileFakeAdapter(
        statuses,
        connect_results={
            "Alpha VPN": [{"ok": False, "error_code": "ConnectionInProgress", "error": err_msg}]
        },
        discovered=discovered,
    )
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: pytest.fail("must not alert when 11th peer is busy"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    rep = coord.ensure(req, auth_timeout_s=2.0)
    assert rep.verdict == "disconnected"
    assert rep.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    assert len([p for p in adapter.observe_calls if p.startswith("IdlePeer-")]) == 10
    assert "Eleventh Busy Peer" not in adapter.observe_calls


# ---------------------------------------------------------------------------
# 10. Resilient macOS idle probes, guarded cancel_waiting_for_identity,
#     orphaned/stale WaitingForIdentity recovery, and deferral logging
# ---------------------------------------------------------------------------


class CancellableFakeAdapter(FakeAdapter):
    """FakeAdapter extended with scriptable ``cancel_waiting_for_identity``."""

    def __init__(
        self,
        statuses: list[dict[str, Any]],
        *,
        connect_result: dict[str, Any] | None = None,
        connect_results: list[dict[str, Any]] | None = None,
        cancel_results: list[dict[str, Any]] | None = None,
        on_cancel: Any | None = None,
        on_observe: Any | None = None,
    ) -> None:
        super().__init__(
            statuses,
            connect_result=connect_result,
            connect_results=connect_results,
        )
        self._cancel_results = (
            list(cancel_results) if cancel_results is not None else [{"ok": True}]
        )
        self._on_cancel = on_cancel
        self._on_observe = on_observe
        self.cancel_calls: list[str] = []

    def observe(self, profile_name: str) -> dict[str, Any]:
        if self._on_observe is not None:
            self._on_observe(profile_name, len(self.observe_calls))
        return super().observe(profile_name)

    def cancel_waiting_for_identity(self, profile_name: str) -> dict[str, Any]:
        self.cancel_calls.append(profile_name)
        if self._on_cancel is not None:
            self._on_cancel(profile_name)
        if len(self._cancel_results) > 1:
            return dict(self._cancel_results.pop(0))
        return dict(self._cancel_results[0])


def test_get_hid_idle_seconds_bounded_ioreg_coregraphics_fallback_and_lock_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vpn_probes.sys, "platform", "darwin")
    calls: list[tuple[list[str], Any]] = []

    # 1. Successful single-node ioreg call uses bounded depth=1 and timeout=5,
    #    and does not call CoreGraphics fallback.
    def fake_ioreg_ok(argv: list[str], **kw: Any) -> str:
        calls.append((argv, kw.get("timeout")))
        return '  "HIDIdleTime" = 12345678900\n'

    monkeypatch.setattr(vpn_probes.subprocess, "check_output", fake_ioreg_ok)
    monkeypatch.setattr(
        vpn_probes,
        "_get_coregraphics_idle_seconds",
        lambda: pytest.fail("fallback must not run when ioreg succeeds"),
    )
    assert vpn_probes.get_hid_idle_seconds() == 12.35
    assert calls == [(["ioreg", "-r", "-c", "IOHIDSystem", "-d", "1"], 5)]

    # 2. ioreg TimeoutExpired falls back to CoreGraphics.
    def fake_ioreg_timeout(argv: list[str], **kw: Any) -> str:
        raise subprocess.TimeoutExpired(argv, kw.get("timeout", 5))

    monkeypatch.setattr(vpn_probes.subprocess, "check_output", fake_ioreg_timeout)
    monkeypatch.setattr(vpn_probes, "_get_coregraphics_idle_seconds", lambda: 7.42)
    assert vpn_probes.get_hid_idle_seconds() == 7.42

    # 3. ioreg output without HIDIdleTime falls back to CoreGraphics.
    monkeypatch.setattr(vpn_probes.subprocess, "check_output", lambda *_a, **_kw: "+-o IOHIDSystem")
    monkeypatch.setattr(vpn_probes, "_get_coregraphics_idle_seconds", lambda: 4.5)
    assert vpn_probes.get_hid_idle_seconds() == 4.5

    # 4. is_screen_locked uses timeout=5.
    lock_calls: list[tuple[list[str], Any]] = []

    def fake_lock_ok(argv: list[str], **kw: Any) -> str:
        lock_calls.append((argv, kw.get("timeout")))
        return '"CGSSessionScreenIsLocked"=Yes'

    monkeypatch.setattr(vpn_probes.subprocess, "check_output", fake_lock_ok)
    assert vpn_probes.is_screen_locked() is True
    assert lock_calls == [(["ioreg", "-n", "Root", "-d1"], 5)]

    # 5. Off-macOS returns None without spawning subprocesses.
    monkeypatch.setattr(vpn_probes.sys, "platform", "linux")
    monkeypatch.setattr(
        vpn_probes.subprocess,
        "check_output",
        lambda *_a, **_kw: pytest.fail("must not run ioreg off darwin"),
    )
    assert vpn_probes.get_hid_idle_seconds() is None
    assert vpn_probes.is_screen_locked() is None


def test_coregraphics_idle_seconds_validation_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vpn_probes.sys, "platform", "darwin")
    cg_return: list[float] = [15.678]

    class FakeCGFn:
        def __init__(self) -> None:
            self.argtypes: Any = None
            self.restype: Any = None
            self.seen_args: list[tuple[int, int]] = []

        def __call__(self, state_id: int, event_type: int) -> float:
            self.seen_args.append((state_id, event_type))
            return cg_return[0]

    fake_fn = FakeCGFn()

    class FakeCDLL:
        def __init__(self, path: str) -> None:
            assert path == "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
            self.CGEventSourceSecondsSinceLastEventType = fake_fn

    monkeypatch.setattr(vpn_probes.ctypes, "CDLL", FakeCDLL)
    assert vpn_probes._get_coregraphics_idle_seconds() == 15.68
    assert fake_fn.seen_args == [(0, 0xFFFFFFFF)]

    for bad_val in (float("nan"), float("inf"), float("-inf"), -0.5):
        cg_return[0] = bad_val
        assert vpn_probes._get_coregraphics_idle_seconds() is None

    monkeypatch.setattr(vpn_probes.ctypes, "CDLL", lambda _p: (_ for _ in ()).throw(OSError("no")))
    assert vpn_probes._get_coregraphics_idle_seconds() is None

    monkeypatch.setattr(vpn_probes.sys, "platform", "linux")
    assert vpn_probes._get_coregraphics_idle_seconds() is None


def test_coordinator_defer_on_unknown_idle_defaults_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default on darwin + default get_hid_idle_seconds => True; non-darwin => False;
    # custom idle_fn => False unless explicitly enabled.
    adapter = FakeAdapter(
        [{"status": "NotConnected"}, {"status": "NotConnected"}, {"status": "Connected"}]
    )
    monkeypatch.setattr(vpn_coordinator.sys, "platform", "darwin")
    c_darwin_default = VpnCoordinator(
        store=StateStore(tmp_path), adapters={"aws-vpn-client": adapter}
    )
    assert c_darwin_default.defer_on_unknown_idle is True

    c_darwin_custom = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        idle_fn=lambda: None,
    )
    assert c_darwin_custom.defer_on_unknown_idle is False

    monkeypatch.setattr(vpn_coordinator.sys, "platform", "linux")
    c_linux_default = VpnCoordinator(
        store=StateStore(tmp_path), adapters={"aws-vpn-client": adapter}
    )
    assert c_linux_default.defer_on_unknown_idle is False

    # Fail closed when defer_on_unknown_idle=True and idle_fn returns None.
    adapter_closed = FakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "Connected"},
        ]
    )
    coord_closed = VpnCoordinator(
        store=StateStore(tmp_path / "closed"),
        adapters={"aws-vpn-client": adapter_closed},
        idle_fn=lambda: None,
        lock_screen_fn=lambda: False,
        defer_on_unknown_idle=True,
        sleep_fn=lambda _: None,
    )
    req = ProfileRequirement(name="Example VPN", profile_name="Example VPN")
    rep = coord_closed.ensure(req, defer_while_active_s=20.0)
    assert rep.verdict == "disconnected"
    assert rep.detail == (
        "Deferred reconnect to avoid browser focus theft (unable to read macOS idle time)"
    )
    assert adapter_closed.connect_calls == []

    # force=True still overrides unknown-idle deferral.
    forced = coord_closed.ensure(req, defer_while_active_s=20.0, force=True, auth_timeout_s=2.0)
    assert forced.verdict == "connected_unverified"
    assert adapter_closed.connect_calls == ["Example VPN"]

    # Fail open when defer_on_unknown_idle=False (non-macOS / custom idle_fn).
    adapter_open = FakeAdapter(
        [{"status": "NotConnected"}, {"status": "NotConnected"}, {"status": "Connected"}]
    )
    coord_open = VpnCoordinator(
        store=StateStore(tmp_path / "open"),
        adapters={"aws-vpn-client": adapter_open},
        idle_fn=lambda: None,
        lock_screen_fn=lambda: False,
        defer_on_unknown_idle=False,
        sleep_fn=lambda _: None,
    )
    opened = coord_open.ensure(req, defer_while_active_s=20.0, auth_timeout_s=2.0)
    assert opened.verdict == "connected_unverified"
    assert adapter_open.connect_calls == ["Example VPN"]


@pytest.mark.parametrize(
    "live_status",
    [
        "Connected",
        "Connecting",
        "Reconnecting",
        "NotConnected",
        "Disconnected",
        "Error",
        "Unavailable",
        "Unknown",
    ],
)
def test_aws_adapter_cancel_waiting_for_identity_refuses_non_waiting_statuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_status: str
) -> None:
    cli_bin = tmp_path / "aws-vpn-client"
    invoked: list[list[str]] = []

    def fake_run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        invoked.append(list(argv))
        assert argv[1] == "get-connection-status", f"must NEVER call disconnect for {live_status}"
        if live_status == "Unavailable":
            raise FileNotFoundError(cli_bin)
        if live_status == "Error":
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="opaque vendor err")
        if live_status == "Unknown":
            return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")
        return subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps({"connection-status": live_status}), stderr=""
        )

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    adapter = vpn_providers.AwsVpnClientAdapter(cli_bin)
    res = adapter.cancel_waiting_for_identity("Pergamon")
    assert res == {
        "ok": False,
        "error_code": "not_waiting_for_identity",
        "error": vpn_providers.INTERNAL_ERROR_MESSAGES["not_waiting_for_identity"],
        "status": live_status,
    }
    assert len(invoked) == 1
    assert invoked[0][1] == "get-connection-status"


def test_aws_adapter_cancel_waiting_for_identity_disconnects_only_waiting_and_redacts_b1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli_bin = tmp_path / "aws-vpn-client"
    invoked: list[tuple[list[str], Any]] = []
    disconnect_mode = ["ok_empty"]
    secret_payload = "https://idp.example/sso?SAMLResponse=TOPSECRET_ASSERTION&token=abc123"

    def fake_run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        invoked.append((list(argv), kw.get("timeout")))
        if argv[1] == "get-connection-status":
            return subprocess.CompletedProcess(
                argv, 0, stdout='{"connection-status": "WaitingForIdentity"}', stderr=""
            )
        assert argv == [str(cli_bin), "disconnect", "--profile-name", "Pergamon"]
        assert kw.get("timeout") == 15.0
        mode = disconnect_mode[0]
        if mode == "ok_empty":
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if mode == "fail_secret":
            return subprocess.CompletedProcess(
                argv, 1, stdout=secret_payload, stderr=secret_payload
            )
        raise subprocess.TimeoutExpired(argv, 15.0)

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    adapter = vpn_providers.AwsVpnClientAdapter(cli_bin)

    assert adapter.cancel_waiting_for_identity("Pergamon") == {"ok": True}
    assert [argv[1] for argv, _ in invoked] == ["get-connection-status", "disconnect"]

    disconnect_mode[0] = "fail_secret"
    res_fail = adapter.cancel_waiting_for_identity("Pergamon")
    assert res_fail == {
        "ok": False,
        "error_code": "cli_failed",
        "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
    }
    assert "TOPSECRET" not in json.dumps(res_fail)
    assert "idp.example" not in json.dumps(res_fail)

    disconnect_mode[0] = "timeout"
    res_timeout = adapter.cancel_waiting_for_identity("Pergamon")
    assert res_timeout == {
        "ok": False,
        "error_code": "cli_timeout",
        "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_timeout"],
    }


@pytest.mark.parametrize("error_code", ["cli_failed", "cli_timeout"])
def test_coordinator_path_a_cancels_orphaned_waiting_after_failed_cli_connect_and_retries_once(
    tmp_path: Path, error_code: str
) -> None:
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    store = StateStore(tmp_path)
    clock = [0.0]

    def advance(step: float) -> None:
        clock[0] += step

    idle_val = [120.0]
    alerts: list[str] = []
    # Observe sequence for tick 1:
    # 1. ensure initial observe -> NotConnected
    # 2. ensure locked admission observe -> NotConnected
    # 3. request_connect fails (cli_failed/cli_timeout)
    # 4. _observe(connect_rejection) -> WaitingForIdentity (persists connect_failed_before_identity)
    # 5-6. _await_identity loop polls -> WaitingForIdentity until deadline
    # 7. cancel_waiting_for_identity -> ok=True
    # 8. Path A re-observe -> NotConnected
    adapter = CancellableFakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "NotConnected"},
        ],
        connect_results=[
            {
                "ok": False,
                "error_code": error_code,
                "error": vpn_providers.INTERNAL_ERROR_MESSAGES[error_code],
            },
            {"ok": True, "status": "WaitingForIdentity"},
        ],
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: idle_val[0],
        lock_screen_fn=lambda: False,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )

    rep = coord.ensure(req, auth_timeout_s=1.0, native_settle_s=0.0, defer_while_active_s=20.0)
    assert rep.verdict == "disconnected"
    assert rep.vendor_status == "NotConnected"
    assert rep.breaker_open is False
    assert rep.detail == (
        "Cancelled orphaned WaitingForIdentity after failed CLI connect; retrying automatically"
    )
    assert adapter.cancel_calls == ["Pergamon"]
    assert alerts == []
    saved = store.load()
    pstate = saved["profiles"][req.name]
    assert "connect_failed_before_identity" not in pstate
    assert pstate["stale_identity_retry_used"] is True
    assert pstate.get("breaker_open", False) is False
    assert any(ev["kind"] == "stale_identity_cancelled" for ev in saved["events"])

    # Next poll honors focus deferral while user is active.
    idle_val[0] = 3.0
    adapter._statuses = [{"status": "NotConnected"}]
    rep_focus = coord.ensure(
        req, auth_timeout_s=1.0, native_settle_s=0.0, defer_while_active_s=20.0
    )
    assert rep_focus.verdict == "disconnected"
    assert "Deferred reconnect to avoid browser focus theft" in rep_focus.detail
    assert len(adapter.connect_calls) == 1

    # Once user is idle, one focus-guarded retry succeeds and clears stale_identity_retry_used.
    idle_val[0] = 60.0
    adapter._statuses = [
        {"status": "NotConnected"},
        {"status": "NotConnected"},
        {"status": "Connected"},
    ]
    rep_retry = coord.ensure(
        req, auth_timeout_s=1.0, native_settle_s=0.0, defer_while_active_s=20.0
    )
    assert rep_retry.verdict == "connected_unverified"
    assert len(adapter.connect_calls) == 2
    assert "stale_identity_retry_used" not in store.load()["profiles"][req.name]
    assert alerts == []


def test_coordinator_path_a_anti_loop_trips_breaker_on_second_orphan_failure(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    store = StateStore(tmp_path)
    clock = [0.0]

    def advance(step: float) -> None:
        clock[0] += step

    alerts: list[str] = []
    adapter = CancellableFakeAdapter(
        [
            # Attempt 1: cancel + auto-retry
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "NotConnected"},
            # Attempt 2: fails again, must NOT cancel a second time -> trips breaker
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
        ],
        connect_result={
            "ok": False,
            "error_code": "cli_failed",
            "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
        },
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )

    rep1 = coord.ensure(req, auth_timeout_s=1.0, native_settle_s=0.0)
    assert rep1.verdict == "disconnected"
    assert adapter.cancel_calls == ["Pergamon"]
    assert alerts == []

    rep2 = coord.ensure(req, auth_timeout_s=1.0, native_settle_s=0.0)
    assert rep2.verdict == "needs_person"
    assert rep2.breaker_open is True
    assert adapter.cancel_calls == ["Pergamon"]  # Strictly one-shot
    assert alerts == ["vpn:needs-person:pergamon"]
    pstate = store.load()["profiles"][req.name]
    assert pstate["breaker_cause"] == "identity"
    assert "connect_failed_before_identity" not in pstate


def test_coordinator_path_a_survives_connecting_then_waiting_across_restart(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    store = StateStore(tmp_path)
    clock = [0.0]

    def advance(step: float) -> None:
        clock[0] += step

    # Tick 1: cli_failed followed by Connecting -> persists connect_failed_before_identity.
    adapter1 = CancellableFakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "Connecting"},
        ],
        connect_result={
            "ok": False,
            "error_code": "cli_failed",
            "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
        },
    )
    coord1 = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter1},
        notify_fn=lambda *_: pytest.fail("must not alert on recovering"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    rep1 = coord1.ensure(req, auth_timeout_s=1.0, native_settle_s=0.0)
    assert rep1.verdict == "recovering"
    assert store.load()["profiles"][req.name]["connect_failed_before_identity"] is True

    # Simulated daemon restart: brand-new coordinator sees WaitingForIdentity and cancels orphan.
    adapter2 = CancellableFakeAdapter(
        [
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "NotConnected"},
        ]
    )
    coord2 = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter2},
        notify_fn=lambda *_: pytest.fail("must not alert when orphan cancel succeeds"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    rep2 = coord2.ensure(req, auth_timeout_s=1.0, native_settle_s=0.0)
    assert rep2.verdict == "disconnected"
    assert adapter2.cancel_calls == ["Pergamon"]
    assert "Cancelled orphaned WaitingForIdentity" in rep2.detail


@pytest.mark.parametrize("failure_mode", ["cancel_error", "stays_waiting"])
def test_coordinator_path_a_cancel_failure_or_still_waiting_trips_breaker_honestly(
    tmp_path: Path, failure_mode: str
) -> None:
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    store = StateStore(tmp_path)
    clock = [0.0]

    def advance(step: float) -> None:
        clock[0] += step

    alerts: list[str] = []
    cancel_result = (
        {"ok": False, "error_code": "cli_failed", "error": "AWS VPN Client CLI returned an error"}
        if failure_mode == "cancel_error"
        else {"ok": True}
    )
    post_cancel_status = "NotConnected" if failure_mode == "cancel_error" else "WaitingForIdentity"
    adapter = CancellableFakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": post_cancel_status},
            {"status": post_cancel_status},
        ],
        connect_result={
            "ok": False,
            "error_code": "cli_failed",
            "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
        },
        cancel_results=[cancel_result],
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda _t, _b, key: alerts.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=advance,
        monotonic_fn=lambda: clock[0],
    )
    rep = coord.ensure(req, auth_timeout_s=1.0, native_settle_s=0.0)
    assert rep.verdict == "needs_person"
    assert rep.breaker_open is True
    assert adapter.cancel_calls == ["Pergamon"]
    assert alerts == ["vpn:needs-person:pergamon"]
    pstate = store.load()["profiles"][req.name]
    assert pstate["stale_identity_retry_used"] is True
    assert "connect_failed_before_identity" not in pstate


def test_coordinator_path_a_races_normal_connect_and_pre_deadline_disconnect(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")

    # 1. Vendor reaches Connected in the same millisecond after cancel -> ready, no breaker.
    store1 = StateStore(tmp_path / "connected_race")
    clock1 = [0.0]
    adapter1 = CancellableFakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "Connected"},
        ],
        connect_result={
            "ok": False,
            "error_code": "cli_failed",
            "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
        },
    )
    coord1 = VpnCoordinator(
        store=store1,
        adapters={"aws-vpn-client": adapter1},
        notify_fn=lambda *_: pytest.fail("must not alert when Connected wins"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda s: clock1.__setitem__(0, clock1[0] + s),
        monotonic_fn=lambda: clock1[0],
    )
    rep1 = coord1.ensure(req, auth_timeout_s=1.0, native_settle_s=0.0)
    assert rep1.verdict == "connected_unverified"
    assert rep1.breaker_open is False
    saved1 = store1.load()
    assert "stale_identity_retry_used" not in saved1["profiles"][req.name]
    assert any(ev["kind"] == "connect_succeeded" for ev in saved1["events"])

    # 2. Concurrent set_paused(True) during cancel_waiting_for_identity -> CAS fails cleanly.
    store2 = StateStore(tmp_path / "cas_pause")
    clock2 = [0.0]
    coord2_holder: list[VpnCoordinator] = []
    adapter2 = CancellableFakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "NotConnected"},
        ],
        connect_result={
            "ok": False,
            "error_code": "cli_failed",
            "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
        },
        on_cancel=lambda _p: coord2_holder[0].set_paused(req.name, True),
    )
    coord2 = VpnCoordinator(
        store=store2,
        adapters={"aws-vpn-client": adapter2},
        notify_fn=lambda *_: pytest.fail("must not alert when paused concurrently"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda s: clock2.__setitem__(0, clock2[0] + s),
        monotonic_fn=lambda: clock2[0],
    )
    coord2_holder.append(coord2)
    rep2 = coord2.ensure(req, auth_timeout_s=1.0, native_settle_s=0.0)
    assert rep2.verdict == "paused"
    pstate2 = store2.load()["profiles"][req.name]
    assert pstate2["paused"] is True
    assert "stale_identity_retry_used" not in pstate2

    # 3. Pre-deadline drop from WaitingForIdentity to NotConnected while
    #    connect_failed_before_identity=True must still trip breaker cleanly (no loop).
    store3 = StateStore(tmp_path / "pre_deadline_drop")
    alerts3: list[str] = []
    adapter3 = CancellableFakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
            {"status": "NotConnected"},
            {"status": "NotConnected"},
        ],
        connect_result={
            "ok": False,
            "error_code": "cli_failed",
            "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
        },
    )
    coord3 = VpnCoordinator(
        store=store3,
        adapters={"aws-vpn-client": adapter3},
        notify_fn=lambda _t, _b, key: alerts3.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
    )
    rep3 = coord3.ensure(req, auth_timeout_s=30.0, native_settle_s=0.0)
    assert rep3.verdict == "needs_person"
    assert adapter3.cancel_calls == []
    assert alerts3 == ["vpn:needs-person:pergamon"]
    assert "connect_failed_before_identity" not in store3.load()["profiles"][req.name]

    # 4. Normal successful CLI connect (ok=True) timing out on MFA NEVER triggers Path A cancel.
    store4 = StateStore(tmp_path / "normal_mfa_timeout")
    clock4 = [0.0]
    alerts4: list[str] = []
    adapter4 = CancellableFakeAdapter(
        [
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
            {"status": "WaitingForIdentity"},
        ],
        connect_result={"ok": True, "status": "WaitingForIdentity"},
    )
    coord4 = VpnCoordinator(
        store=store4,
        adapters={"aws-vpn-client": adapter4},
        notify_fn=lambda _t, _b, key: alerts4.append(key) or True,
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda s: clock4.__setitem__(0, clock4[0] + s),
        monotonic_fn=lambda: clock4[0],
    )
    rep4 = coord4.ensure(req, auth_timeout_s=1.0, native_settle_s=0.0)
    assert rep4.verdict == "needs_person"
    assert adapter4.cancel_calls == []
    assert alerts4 == ["vpn:needs-person:pergamon"]


def test_coordinator_path_b_cancels_stale_identity_breaker_after_180s_and_unblocks_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ConfigManager(tmp_path)
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Pergamon, Minerva Agents")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)

    t0 = dt.datetime(2026, 12, 7, 16, 40, 0, tzinfo=dt.UTC)
    now = [t0]
    store = StateStore(tmp_path)
    # Pergamon has an open IDENTITY breaker tripped at t0, stranded in WaitingForIdentity.
    store.update(
        lambda data: data["profiles"].update(
            {
                "Pergamon": {
                    "breaker_open": True,
                    "breaker_cause": "identity",
                    "breaker_reason": "Auth did not complete within 35s",
                    "breaker_episode": "ep-pergamon-1",
                    "tripped_at": t0.isoformat(),
                    "notified_incident": True,
                }
            }
        )
    )

    state = {"Pergamon": "WaitingForIdentity", "Minerva Agents": "NotConnected"}

    class StaleSiblingAdapter:
        provider_name = "aws-vpn-client"

        def __init__(self) -> None:
            self.connect_calls: list[str] = []
            self.cancel_calls: list[str] = []

        def observe(self, profile_name: str) -> dict[str, Any]:
            return {"status": state[profile_name], "updated_at": t0.isoformat()}

        def request_connect(self, profile_name: str) -> dict[str, Any]:
            self.connect_calls.append(profile_name)
            state[profile_name] = "Connected"
            return {"ok": True, "status": "Connected"}

        def cancel_waiting_for_identity(self, profile_name: str) -> dict[str, Any]:
            self.cancel_calls.append(profile_name)
            assert state[profile_name] == "WaitingForIdentity"
            state[profile_name] = "NotConnected"
            return {"ok": True}

        def discover_profiles(self) -> list[dict[str, Any]]:
            return []

    adapter = StaleSiblingAdapter()
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: pytest.fail("must not send duplicate alert on open breaker"),
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        now_fn=lambda: now[0],
        sleep_fn=lambda _: None,
    )

    # At t0 + 179s: still under 180s threshold -> Pergamon NOT cancelled, Minerva Agents defers.
    now[0] = t0 + dt.timedelta(seconds=179)
    assert (
        vpn_service.run_service(tmp_path, iterations=1, coordinator=coord, sleep_fn=lambda _: None)
        == 0
    )
    assert adapter.cancel_calls == []
    assert adapter.connect_calls == []
    assert state == {"Pergamon": "WaitingForIdentity", "Minerva Agents": "NotConnected"}

    # At t0 + 180s: Path B cancels Pergamon -> NotConnected (breaker stays OPEN, no Pergamon
    # reconnect loop) AND Minerva Agents immediately connects on the VERY SAME tick!
    now[0] = t0 + dt.timedelta(seconds=180)
    assert (
        vpn_service.run_service(tmp_path, iterations=1, coordinator=coord, sleep_fn=lambda _: None)
        == 0
    )
    assert adapter.cancel_calls == ["Pergamon"]
    assert adapter.connect_calls == ["Minerva Agents"]
    assert state == {"Pergamon": "NotConnected", "Minerva Agents": "Connected"}
    pstate = store.load()["profiles"]["Pergamon"]
    assert pstate["breaker_open"] is True
    assert pstate["stale_identity_cancelled_episode"] == "ep-pergamon-1"
    assert any(ev["kind"] == "stale_identity_cancelled" for ev in store.load()["events"])

    # Even if vendor somehow reports WaitingForIdentity again under the same episode,
    # Path B is strictly one-shot per episode and never loops.
    state["Pergamon"] = "WaitingForIdentity"
    now[0] = t0 + dt.timedelta(seconds=400)
    rep_again = coord.ensure(
        ProfileRequirement(name="Pergamon", profile_name="Pergamon"), native_settle_s=0.0
    )
    assert rep_again.verdict == "needs_person"
    assert adapter.cancel_calls == ["Pergamon"]


def test_coordinator_path_b_fresh_manual_login_guard_causes_and_control_race(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    t0 = dt.datetime(2026, 12, 7, 16, 40, 0, tzinfo=dt.UTC)
    now = [t0 + dt.timedelta(seconds=200)]

    # 1. Fresh manual login guard: updated_at is only 10s old -> DO NOT cancel, and do NOT
    #    mark episode as cancelled so if THAT attempt is later abandoned for >=180s, it can cancel.
    store1 = StateStore(tmp_path / "manual_guard")
    store1.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "breaker_open": True,
                    "breaker_cause": "identity",
                    "breaker_reason": "Auth timed out",
                    "breaker_episode": "ep-manual",
                    "tripped_at": t0.isoformat(),
                    "notified_incident": True,
                }
            }
        )
    )
    manual_started = t0 + dt.timedelta(seconds=190)
    adapter1 = CancellableFakeAdapter(
        [{"status": "WaitingForIdentity", "updated_at": manual_started.isoformat()}]
    )
    coord1 = VpnCoordinator(
        store=store1,
        adapters={"aws-vpn-client": adapter1},
        now_fn=lambda: now[0],
        sleep_fn=lambda _: None,
    )
    rep_fresh = coord1.ensure(req, native_settle_s=0.0)
    assert rep_fresh.verdict == "needs_person"
    assert adapter1.cancel_calls == []
    assert "stale_identity_cancelled_episode" not in store1.load()["profiles"][req.name]

    # Once 180s pass since the fresh manual attempt (manual_started + 180s), Path B cleans it up.
    now[0] = manual_started + dt.timedelta(seconds=180)
    adapter1._statuses = [
        {"status": "WaitingForIdentity", "updated_at": manual_started.isoformat()},
        {"status": "WaitingForIdentity", "updated_at": manual_started.isoformat()},
        {"status": "NotConnected"},
    ]
    rep_stale = coord1.ensure(req, native_settle_s=0.0)
    assert rep_stale.verdict == "needs_person"
    assert rep_stale.vendor_status == "NotConnected"
    assert adapter1.cancel_calls == ["Pergamon"]

    # 2. Non-identity causes and invalid/naive tripped_at MUST fail closed (never cancel).
    for idx, bad_state in enumerate(
        [
            {"breaker_cause": "native_timeout", "tripped_at": t0.isoformat()},
            {"breaker_cause": "connect_rejected", "tripped_at": t0.isoformat()},
            {"breaker_cause": "manual_required", "tripped_at": t0.isoformat()},
            {"tripped_at": t0.isoformat()},  # missing legacy breaker_cause
            {"breaker_cause": "identity", "tripped_at": "2026-12-07T16:40:00"},  # naive
            {"breaker_cause": "identity", "tripped_at": "corrupt"},
        ]
    ):
        sub_store = StateStore(tmp_path / f"bad_{idx}")
        sub_store.update(
            lambda data, bs=bad_state: data["profiles"].update(
                {req.name: {"breaker_open": True, "breaker_reason": "x", **bs}}
            )
        )
        sub_adapter = CancellableFakeAdapter([{"status": "WaitingForIdentity"}])
        sub_coord = VpnCoordinator(
            store=sub_store,
            adapters={"aws-vpn-client": sub_adapter},
            now_fn=lambda: t0 + dt.timedelta(seconds=600),
            sleep_fn=lambda _: None,
        )
        assert sub_coord.ensure(req, native_settle_s=0.0).verdict == "needs_person"
        assert sub_adapter.cancel_calls == []

    # 3. Concurrent set_paused(True) during Path B's fresh observe aborts BEFORE cancel_fn runs.
    store3 = StateStore(tmp_path / "race_before_cancel")
    store3.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "breaker_open": True,
                    "breaker_cause": "identity",
                    "breaker_reason": "Auth timed out",
                    "breaker_episode": "ep-race",
                    "tripped_at": t0.isoformat(),
                    "notified_incident": True,
                }
            }
        )
    )
    coord3_holder: list[VpnCoordinator] = []

    def pause_on_second_observe(_profile: str, call_idx: int) -> None:
        if call_idx == 1:
            coord3_holder[0].set_paused(req.name, True)

    adapter3 = CancellableFakeAdapter(
        [{"status": "WaitingForIdentity", "updated_at": t0.isoformat()}],
        on_observe=pause_on_second_observe,
    )
    coord3 = VpnCoordinator(
        store=store3,
        adapters={"aws-vpn-client": adapter3},
        now_fn=lambda: t0 + dt.timedelta(seconds=300),
        sleep_fn=lambda _: None,
    )
    coord3_holder.append(coord3)
    rep3 = coord3.ensure(req, native_settle_s=0.0)
    assert rep3.verdict == "paused"
    assert adapter3.cancel_calls == []


def test_coordinator_path_b_identity_locked_unblocks_post_unlock_one_shot_retry(
    tmp_path: Path,
) -> None:
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    t0 = dt.datetime(2026, 12, 7, 16, 40, 0, tzinfo=dt.UTC)
    now = [t0 + dt.timedelta(seconds=200)]
    store = StateStore(tmp_path)
    store.update(
        lambda data: data["profiles"].update(
            {
                req.name: {
                    "breaker_open": True,
                    "breaker_cause": "identity_locked",
                    "breaker_reason": "Auth timed out while screen locked",
                    "breaker_episode": "ep-locked-1",
                    "tripped_at": t0.isoformat(),
                    "notified_incident": True,
                }
            }
        )
    )
    adapter = CancellableFakeAdapter(
        [
            {"status": "WaitingForIdentity", "updated_at": t0.isoformat()},
            {"status": "WaitingForIdentity", "updated_at": t0.isoformat()},
            {"status": "NotConnected"},
            # Next tick: unlocked one-shot retry succeeds.
            {"status": "NotConnected"},
            {"status": "NotConnected"},
            {"status": "Connected"},
        ],
        connect_result={"ok": True, "status": "WaitingForIdentity"},
    )
    coord = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": adapter},
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,  # Screen is now unlocked.
        now_fn=lambda: now[0],
        sleep_fn=lambda _: None,
    )
    rep1 = coord.ensure(req, native_settle_s=0.0, defer_while_active_s=20.0)
    assert adapter.cancel_calls == ["Pergamon"]
    assert rep1.vendor_status == "NotConnected"
    assert rep1.verdict == "disconnected"  # Unlocked IDENTITY_LOCKED is now eligible on next poll.
    assert adapter.connect_calls == []

    rep2 = coord.ensure(req, native_settle_s=0.0, defer_while_active_s=20.0, auth_timeout_s=2.0)
    assert rep2.verdict == "connected_unverified"
    assert adapter.connect_calls == ["Pergamon"]
    pstate = store.load()["profiles"][req.name]
    assert pstate["breaker_open"] is False
    assert "stale_identity_cancelled_episode" not in pstate


def test_coordinator_state_field_cleanup_on_controls_force_and_probe(tmp_path: Path) -> None:
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    store = StateStore(tmp_path)

    def seed() -> None:
        store.update(
            lambda data: data["profiles"].update(
                {
                    req.name: {
                        "connect_failed_before_identity": True,
                        "stale_identity_retry_used": True,
                        "stale_identity_cancelled_episode": "ep-1",
                    }
                }
            )
        )

    # 1. probe(Connected) clears all three fields.
    seed()
    coord_conn = VpnCoordinator(
        store=store, adapters={"aws-vpn-client": FakeAdapter([{"status": "Connected"}])}
    )
    assert coord_conn.probe(req).verdict == "connected_unverified"
    p1 = store.load()["profiles"][req.name]
    assert "connect_failed_before_identity" not in p1
    assert "stale_identity_retry_used" not in p1
    assert "stale_identity_cancelled_episode" not in p1

    # 2. set_paused(True) clears connect_failed_before_identity;
    #    set_paused(False) clears retry/episode.
    seed()
    coord_conn.set_paused(req.name, True)
    p2 = store.load()["profiles"][req.name]
    assert "connect_failed_before_identity" not in p2
    assert p2["stale_identity_retry_used"] is True
    assert p2["stale_identity_cancelled_episode"] == "ep-1"
    coord_conn.set_paused(req.name, False)
    p3 = store.load()["profiles"][req.name]
    assert "stale_identity_retry_used" not in p3
    assert "stale_identity_cancelled_episode" not in p3

    # 3. reset_breaker clears all three fields.
    seed()
    coord_conn.reset_breaker(req.name)
    p4 = store.load()["profiles"][req.name]
    assert "connect_failed_before_identity" not in p4
    assert "stale_identity_retry_used" not in p4
    assert "stale_identity_cancelled_episode" not in p4

    # 4. force=True connect admission clears stale_identity_retry_used & episode,
    #    and reactive peer-busy restores them from breaker_snapshot.
    seed()
    err_msg = vpn_providers.AWS_ERROR_MESSAGES["ConnectionInProgress"]
    peer_adapter = MultiProfileFakeAdapter(
        {
            "Pergamon": [
                {"status": "NotConnected"},
                {"status": "NotConnected"},
                {"status": "NotConnected"},
            ],
            "Sibling": [{"status": "Connecting"}],
        },
        connect_results={
            "Pergamon": [{"ok": False, "error_code": "ConnectionInProgress", "error": err_msg}]
        },
        connections=[{"profile-name": "Sibling", "connection-status": "Connecting"}],
    )
    coord_peer = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": peer_adapter},
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
    )
    rep_peer = coord_peer.ensure(req, force=True, native_settle_s=0.0)
    assert rep_peer.verdict == "disconnected"
    assert rep_peer.detail == vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    p5 = store.load()["profiles"][req.name]
    assert p5["stale_identity_retry_used"] is True
    assert p5["stale_identity_cancelled_episode"] == "ep-1"

    # When force=True connect succeeds (no busy peer), both fields clear cleanly.
    ok_adapter = FakeAdapter(
        [{"status": "NotConnected"}, {"status": "NotConnected"}, {"status": "WaitingForIdentity"}],
        connect_result={"ok": True, "status": "WaitingForIdentity"},
    )
    coord_ok = VpnCoordinator(
        store=store,
        adapters={"aws-vpn-client": ok_adapter},
        idle_fn=lambda: 120.0,
        lock_screen_fn=lambda: False,
        sleep_fn=lambda _: None,
        monotonic_fn=lambda: 0.0,
    )
    coord_ok.ensure(req, force=True, auth_timeout_s=0.0, native_settle_s=0.0)
    p6 = store.load()["profiles"][req.name]
    assert "stale_identity_retry_used" not in p6
    assert "stale_identity_cancelled_episode" not in p6


def test_service_logs_deferral_category_transitions_without_numeric_spam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Unit-check _log_state_key directly across all categories.
    def _rep(verdict: str, status: str, detail: str) -> vpn_coordinator.ProbeReport:
        return vpn_coordinator.ProbeReport(
            requirement="Alpha",
            profile_name="Alpha",
            provider="aws-vpn-client",
            verdict=verdict,
            vendor_status=status,
            detail=detail,
        )

    focus_1s = (
        "Deferred reconnect to avoid browser focus theft " "(user active 1.0s ago < 20s threshold)"
    )
    focus_5s = (
        "Deferred reconnect to avoid browser focus theft " "(user active 5.5s ago < 20s threshold)"
    )
    focus_9s = (
        "Deferred reconnect to avoid browser focus theft " "(user active 9.5s ago < 20s threshold)"
    )
    retry_1 = "AWS VPN Client CLI timed out; retrying automatically (1/3)"
    connected_msg = "Vendor reports Connected; no route, DNS, or canary probes configured"

    assert vpn_service._log_state_key(_rep("disconnected", "NotConnected", focus_1s)) == (
        "disconnected",
        "NotConnected",
        "focus_deferred",
    )
    assert vpn_service._log_state_key(_rep("disconnected", "NotConnected", focus_9s)) == (
        "disconnected",
        "NotConnected",
        "focus_deferred",
    )
    assert vpn_service._log_state_key(
        _rep("disconnected", "NotConnected", vpn_coordinator._UNKNOWN_IDLE_DEFER_DETAIL)
    ) == ("disconnected", "NotConnected", "idle_unknown")
    assert vpn_service._log_state_key(
        _rep("disconnected", "NotConnected", vpn_coordinator._PEER_CONNECT_DEFER_DETAIL)
    ) == ("disconnected", "NotConnected", "peer_busy")
    assert vpn_service._log_state_key(
        _rep("disconnected", "NotConnected", vpn_coordinator._CANCELLED_ORPHAN_IDENTITY_DETAIL)
    ) == ("disconnected", "NotConnected", "cancelled_orphaned_identity")
    assert vpn_service._log_state_key(_rep("disconnected", "NotConnected", retry_1)) == (
        "disconnected",
        "NotConnected",
        "retry_scheduled",
    )
    assert vpn_service._log_state_key(
        _rep("error", "Error", "AWS VPN Client profile not found")
    ) == ("error", "Error", "AWS VPN Client profile not found")

    # End-to-end run_service verification across consecutive deferral category transitions.
    cfg = ConfigManager(tmp_path)
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Alpha VPN")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)

    scripted_reports = [
        _rep("disconnected", "NotConnected", focus_1s),
        _rep("disconnected", "NotConnected", focus_5s),
        _rep("disconnected", "NotConnected", vpn_coordinator._UNKNOWN_IDLE_DEFER_DETAIL),
        _rep("disconnected", "NotConnected", vpn_coordinator._PEER_CONNECT_DEFER_DETAIL),
        _rep("disconnected", "NotConnected", vpn_coordinator._PEER_CONNECT_DEFER_DETAIL),
        _rep("disconnected", "NotConnected", retry_1),
        _rep("disconnected", "NotConnected", vpn_coordinator._CANCELLED_ORPHAN_IDENTITY_DETAIL),
        _rep("connected_unverified", "Connected", connected_msg),
    ]

    class ScriptedCoordinator:
        def ensure(self, *_a: Any, **_kw: Any) -> vpn_coordinator.ProbeReport:
            return scripted_reports.pop(0)

        def check_pre_expiry_warning(self, *_a: Any, **_kw: Any) -> bool:
            return False

        def retain_profiles(self, *_a: Any, **_kw: Any) -> None:
            return None

    with caplog.at_level(logging.INFO, logger=vpn_service.__name__):
        rc = vpn_service.run_service(
            tmp_path,
            iterations=len(scripted_reports),
            coordinator=ScriptedCoordinator(),  # type: ignore[arg-type]
            sleep_fn=lambda _: None,
        )
    assert rc == 0
    unknown_msg = vpn_coordinator._UNKNOWN_IDLE_DEFER_DETAIL
    peer_msg = vpn_coordinator._PEER_CONNECT_DEFER_DETAIL
    cancel_msg = vpn_coordinator._CANCELLED_ORPHAN_IDENTITY_DETAIL
    assert caplog.messages == [
        f"vpn [disconnected] Alpha VPN (NotConnected): {focus_1s}",
        f"vpn [disconnected] Alpha VPN (NotConnected): {unknown_msg}",
        f"vpn [disconnected] Alpha VPN (NotConnected): {peer_msg}",
        f"vpn [disconnected] Alpha VPN (NotConnected): {retry_1}",
        f"vpn [disconnected] Alpha VPN (NotConnected): {cancel_msg}",
        f"vpn [connected_unverified] Alpha VPN (Connected): {connected_msg}",
    ]


# ---------------------------------------------------------------------------
# Automatic cycle of a stalled AWS VPN Client native reconnect
# ---------------------------------------------------------------------------

_PENDING_REASON = vpn_coordinator.NATIVE_STALL_CYCLE_PENDING_REASON
_CYCLED_NOTE = vpn_coordinator._NATIVE_STALL_CYCLED_NOTE
_STALL_ALERT = "vpn:needs-person:corp-prod"


class _StallRig:
    """Wall and monotonic clocks, a scripted AWS-like vendor and captured alerts.

    The vendor keeps each profile in ``state``; after a successful disconnect it
    replays ``after_disconnect`` (one status per read, the last one sticks), and a
    successful connect moves the profile to ``after_connect``. ``guard_reads``
    are one-shot statuses the adapter's own pre-disconnect read returns instead
    of ``state`` (the vendor moved on, or that read failed). The coordinator is
    ``supervised`` by default, as the supervisor loop's coordinator is.
    """

    def __init__(
        self, tmp_path: Path, *, idle: float | None = 120.0, supervised: bool = True
    ) -> None:
        self.supervised = supervised
        self.guard_reads: list[str] = []
        self.start = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)
        self.wall = 0.0
        self.mono = 0.0
        self.idle = idle
        self.locked: bool | None = False
        self.state: dict[str, str] = {"Corp Prod": "Reconnecting"}
        self.after_disconnect: list[str] = ["NotConnected"]
        self.after_connect = "Connected"
        self.disconnect_result: dict[str, Any] = {"ok": True}
        self.connect_result: dict[str, Any] = {"ok": True, "status": "Connecting"}
        self.replay: dict[str, list[str]] = {}
        self.disconnect_calls: list[str] = []
        self.refused_disconnects: list[str] = []
        self.connect_calls: list[str] = []
        self.alerts: list[str] = []
        self.mono_hook: Any = None  # runs on each monotonic read (race injection)
        self.store = StateStore(tmp_path)
        self.req = ProfileRequirement(name="Corp Prod", profile_name="Corp Prod")
        rig = self

        class _Adapter:
            provider_name = "aws-vpn-client"

            def observe(self, profile_name: str) -> dict[str, Any]:
                queue = rig.replay.get(profile_name)
                if queue:
                    rig.state[profile_name] = queue.pop(0)
                return {"status": rig.state.get(profile_name, "NotConnected")}

            def request_connect(self, profile_name: str) -> dict[str, Any]:
                rig.connect_calls.append(profile_name)
                if rig.connect_result.get("ok"):
                    rig.state[profile_name] = rig.after_connect
                return dict(rig.connect_result)

            def disconnect_stalled_native_recovery(self, profile_name: str) -> dict[str, Any]:
                # Same contract as the real adapter: re-observe, refuse otherwise.
                live = (
                    rig.guard_reads.pop(0)
                    if rig.guard_reads
                    else rig.state.get(profile_name, "NotConnected")
                )
                if live not in ("Connecting", "Reconnecting"):
                    rig.refused_disconnects.append(live)
                    return {"ok": False, "error_code": "not_native_recovery", "status": live}
                rig.disconnect_calls.append(profile_name)
                if rig.disconnect_result.get("ok"):
                    rig.replay[profile_name] = list(rig.after_disconnect)
                return dict(rig.disconnect_result)

            def discover_profiles(self) -> list[dict[str, Any]]:
                return []

        self.adapter = _Adapter()
        self.coord = self.restart()

    def _sleep(self, seconds: float) -> None:
        self.wall += seconds
        self.mono += seconds

    def restart(self) -> VpnCoordinator:
        self.coord = VpnCoordinator(
            store=self.store,
            adapters={"aws-vpn-client": self.adapter},
            notify_fn=lambda _title, _body, key: self.alerts.append(key) or True,
            idle_fn=lambda: self.idle,
            lock_screen_fn=lambda: self.locked,
            sleep_fn=self._sleep,
            now_fn=lambda: self.start + dt.timedelta(seconds=self.wall),
            monotonic_fn=self._monotonic,
            supervised=self.supervised,
        )
        return self.coord

    def _monotonic(self) -> float:
        if self.mono_hook is not None:
            hook, self.mono_hook = self.mono_hook, None
            hook()
        return self.mono

    def poll(self, at: float, *, wall: float | None = None, **kwargs: Any) -> Any:
        self.mono = at
        self.wall = at if wall is None else wall
        kwargs.setdefault("native_settle_s", 0)
        kwargs.setdefault("defer_while_active_s", 20.0)
        kwargs.setdefault("auth_timeout_s", 5.0)
        req = kwargs.pop("req", self.req)
        return self.coord.ensure(req, **kwargs)

    def trip(self) -> Any:
        """Poll every 30s until the 120s native cutoff trips the held breaker."""
        for at in (0.0, 30.0, 60.0, 90.0):
            assert self.poll(at).verdict == "recovering", at
        rep = self.poll(120.0)
        assert rep.verdict == "needs_person"
        return rep

    def pstate(self) -> dict[str, Any]:
        return dict(self.store.load()["profiles"].get("Corp Prod", {}))

    def kinds(self) -> list[str]:
        return [event["kind"] for event in self.store.load()["events"]]


def test_native_stall_trip_holds_alert_and_never_cycles_before_grace(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rep = rig.trip()
    assert rep.detail == _PENDING_REASON
    assert rep.breaker_reason == _PENDING_REASON
    state = rig.pstate()
    assert state["breaker_cause"] == "native_timeout"
    assert state["native_stall_alert_pending"] == state["breaker_episode"]
    assert state["notified_incident"] is False
    # Polls up to 179s after the trip only wait (180s grace, monotonic clock).
    for at in (150.0, 180.0, 210.0, 240.0, 270.0, 299.0):
        rep = rig.poll(at)
        assert (rep.verdict, rep.detail) == ("needs_person", _PENDING_REASON), at
    assert rig.disconnect_calls == [] and rig.connect_calls == [] and rig.alerts == []
    assert rig.kinds() == ["breaker_tripped"]


def test_native_stall_grace_excludes_system_sleep(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    # Hours of wall time pass during sleep, but only 30s of awake (monotonic) time.
    rep = rig.poll(150.0, wall=150.0 + 6 * 3600)
    assert rep.detail == _PENDING_REASON
    assert rig.disconnect_calls == [] and rig.alerts == []
    rig.poll(300.0, wall=300.0 + 6 * 3600)
    assert rig.disconnect_calls == ["Corp Prod"]


def test_native_stall_cycle_after_grace_reconnects_without_alert(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.poll(270.0)
    # The disconnect takes two reads to land (settle), then the normal path connects.
    rig.after_disconnect = ["Reconnecting", "Reconnecting", "NotConnected"]
    rig.after_connect = "Connected"
    rep = rig.poll(300.0)
    assert rig.disconnect_calls == ["Corp Prod"]
    assert rig.connect_calls == ["Corp Prod"]
    assert rep.verdict == "connected_unverified"
    assert rep.detail == f"{_CYCLED_NOTE}; {_CONNECTED_DETAIL}"
    assert not rep.breaker_open
    assert rig.alerts == []
    assert rig.kinds() == [
        "breaker_tripped",
        "native_stall_cycle",
        "breaker_cleared",
        "connect_requested",
        "connect_succeeded",
    ]
    state = rig.pstate()
    for key in (
        "breaker_episode",
        "native_stall_alert_pending",
        "native_stall_cycled_episode",
        "native_recovery_since",
    ):
        assert key not in state, key
    assert state["breaker_open"] is False
    assert rig.coord._native_stall_since == {}
    # Steady state: no further disconnects, connects or alerts.
    assert rig.poll(330.0).detail == _CONNECTED_DETAIL
    assert (rig.disconnect_calls, rig.connect_calls, rig.alerts) == (
        ["Corp Prod"],
        ["Corp Prod"],
        [],
    )


def test_native_stall_self_recovery_before_grace_never_alerts_or_cycles(
    tmp_path: Path,
) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.state["Corp Prod"] = "Connected"
    rep = rig.poll(220.0)
    assert rep.verdict == "connected_unverified" and not rep.breaker_open
    for at in (300.0, 600.0):
        assert rig.poll(at).verdict == "connected_unverified"
    assert rig.disconnect_calls == [] and rig.connect_calls == [] and rig.alerts == []
    assert rig.kinds() == ["breaker_tripped", "breaker_cleared"]
    assert "native_stall_alert_pending" not in rig.pstate()


def test_native_stall_vendor_disconnect_during_grace_reconnects_without_alert(
    tmp_path: Path,
) -> None:
    # AWS VPN Client gave up by itself: the existing native-only release runs,
    # no cycle is needed and no alert is raised.
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.state["Corp Prod"] = "NotConnected"
    rig.after_connect = "Connected"
    rep = rig.poll(200.0)
    assert rep.verdict == "connected_unverified"
    assert rig.disconnect_calls == [] and rig.connect_calls == ["Corp Prod"]
    assert rig.alerts == []


@pytest.mark.parametrize("failure", ["disconnect_does_not_take", "disconnect_cli_fails"])
def test_native_stall_failed_cycle_alerts_once_and_never_cycles_again(
    tmp_path: Path, failure: str
) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    if failure == "disconnect_does_not_take":
        rig.after_disconnect = ["Reconnecting"]
    else:
        rig.disconnect_result = {"ok": False, "error_code": "cli_timeout", "error": "timed out"}
    rep = rig.poll(300.0)
    assert rig.disconnect_calls == ["Corp Prod"]
    assert rep.verdict == "needs_person" and rep.vendor_status == "Reconnecting"
    assert rep.detail == f"{_CYCLED_NOTE}; {vpn_coordinator._NATIVE_STALL_CYCLE_FAILED_REASON}"
    assert rig.alerts == [_STALL_ALERT]
    state = rig.pstate()
    assert state["breaker_open"] is True
    assert state["notified_incident"] is True
    assert "native_stall_alert_pending" not in state
    assert state["native_stall_cycled_episode"] == state["breaker_episode"]
    expected_kinds = ["breaker_tripped", "native_stall_cycle"]
    if failure == "disconnect_cli_fails":
        expected_kinds.append("native_stall_cycle_failed")
    assert rig.kinds() == [*expected_kinds, "breaker_alerted"]

    # Later polls, and a restarted supervisor past a fresh grace, never cycle
    # or alert again for this episode.
    for at in (330.0, 600.0):
        assert rig.poll(at).verdict == "needs_person"
    rig.restart()
    for at in (1000.0, 1300.0, 1600.0):
        rep = rig.poll(at)
        assert rep.detail == vpn_coordinator._NATIVE_STALL_CYCLE_FAILED_REASON
    assert rig.disconnect_calls == ["Corp Prod"]
    assert rig.alerts == [_STALL_ALERT]
    assert rig.connect_calls == []


def test_native_stall_cycle_whose_reconnect_stalls_again_alerts_at_retrip(
    tmp_path: Path,
) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.after_connect = "Connecting"  # the post-cycle connect stalls too
    rep = rig.poll(300.0)
    assert rig.disconnect_calls == ["Corp Prod"] and rig.connect_calls == ["Corp Prod"]
    assert rep.verdict == "recovering" and rep.detail.startswith(_CYCLED_NOTE)
    assert rig.alerts == []
    assert rig.pstate()["native_stall_cycled_episode"]
    # A restart between the cycle and the re-trip keeps the incident's marker.
    rig.restart()
    for at in (330.0, 360.0, 390.0):
        assert rig.poll(at).verdict == "recovering"
    rep = rig.poll(420.0)
    assert rep.verdict == "needs_person"
    assert rep.detail == vpn_coordinator._NATIVE_STALL_REASON
    assert rig.alerts == [_STALL_ALERT]
    for at in (700.0, 1000.0):
        rig.poll(at)
    assert rig.disconnect_calls == ["Corp Prod"]
    assert rig.connect_calls == ["Corp Prod"]
    assert rig.alerts == [_STALL_ALERT]


def test_native_stall_cycle_whose_reconnect_is_rejected_alerts_once(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.connect_result = {
        "ok": False,
        "error_code": "ProfileNotFound",
        "error": "AWS VPN Client profile not found",
    }
    rep = rig.poll(300.0)
    assert rig.disconnect_calls == ["Corp Prod"] and rig.connect_calls == ["Corp Prod"]
    assert rep.verdict == "needs_person" and rep.vendor_status == "NotConnected"
    assert rig.pstate()["breaker_cause"] == "connect_rejected"
    assert rig.alerts == [_STALL_ALERT]
    for at in (330.0, 600.0, 900.0):
        rig.poll(at)
    assert rig.disconnect_calls == ["Corp Prod"] and rig.connect_calls == ["Corp Prod"]
    assert rig.alerts == [_STALL_ALERT]


def test_native_stall_restart_rearms_grace_without_cycling_early(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.restart()  # the new process first sees the open breaker at t=200
    for at in (200.0, 300.0, 379.0):
        assert rig.poll(at).detail == _PENDING_REASON
    assert rig.disconnect_calls == [] and rig.alerts == []
    rig.poll(380.0)
    assert rig.disconnect_calls == ["Corp Prod"]
    assert rig.alerts == []


def test_native_stall_paused_never_cycles_and_releases_held_alert(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.coord.set_paused("Corp Prod", True)
    rep = rig.poll(150.0)
    assert rep.verdict == "paused"
    assert rig.alerts == [_STALL_ALERT]
    assert rig.pstate()["breaker_reason"] == vpn_coordinator._NATIVE_STALL_REASON
    for at in (300.0, 600.0, 900.0):
        assert rig.poll(at).verdict == "paused"
    # Resuming keeps the incident (no cycle, no second alert) until Connected.
    rig.coord.set_paused("Corp Prod", False)
    for at in (1200.0, 1500.0):
        rig.poll(at)
    assert rig.disconnect_calls == [] and rig.connect_calls == []
    assert rig.alerts == [_STALL_ALERT]


@pytest.mark.parametrize("control", ["pause", "reset"])
def test_native_stall_cycle_rechecks_control_under_lock_before_disconnect(
    tmp_path: Path, control: str
) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.poll(270.0)

    def _commit_control() -> None:
        # Commits after this poll's first read, as the grace check runs.
        if control == "pause":
            rig.coord.set_paused("Corp Prod", True)
        else:
            rig.coord.reset_breaker("Corp Prod")

    rig.mono_hook = _commit_control
    rep = rig.poll(300.0)
    assert rig.disconnect_calls == [] and rig.connect_calls == []
    assert "native_stall_cycled_episode" not in rig.pstate()
    if control == "pause":
        # Paused can no longer be cycled: the held alert is released instead.
        assert rep.verdict == "paused"
        assert rig.alerts == [_STALL_ALERT]
    else:
        # The reset ends the incident; native recovery is tracked afresh.
        assert rep.verdict == "recovering" and not rep.breaker_open
        assert rig.alerts == []


def test_native_stall_observe_only_profile_alerts_at_trip_and_never_cycles(
    tmp_path: Path,
) -> None:
    rig = _StallRig(tmp_path)
    rig.req = ProfileRequirement(
        name="Corp Prod", profile_name="Corp Prod", allow_auto_reconnect=False
    )
    rep = rig.trip()
    assert rep.detail == vpn_coordinator._NATIVE_STALL_REASON
    assert rig.alerts == [_STALL_ALERT]
    for at in (300.0, 600.0):
        rig.poll(at)
    assert rig.disconnect_calls == [] and rig.alerts == [_STALL_ALERT]


def test_native_stall_adapter_without_cycle_support_alerts_at_trip(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rig.adapter.disconnect_stalled_native_recovery = None  # type: ignore[attr-defined]
    rig.trip()
    assert rig.alerts == [_STALL_ALERT]
    assert "native_stall_alert_pending" not in rig.pstate()
    rig.poll(400.0)
    assert rig.alerts == [_STALL_ALERT]


def test_native_stall_profile_turned_observe_only_mid_grace_releases_alert(
    tmp_path: Path,
) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    observe_only = ProfileRequirement(
        name="Corp Prod", profile_name="Corp Prod", allow_auto_reconnect=False
    )
    rep = rig.poll(150.0, req=observe_only)
    assert rep.detail == vpn_coordinator._NATIVE_STALL_REASON
    assert rig.alerts == [_STALL_ALERT]
    rig.poll(400.0, req=observe_only)
    assert rig.disconnect_calls == [] and rig.alerts == [_STALL_ALERT]


def test_native_stall_identity_transition_releases_held_alert(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    # AWS VPN Client moved into SSO by itself: a person must finish it.
    rig.state["Corp Prod"] = "WaitingForIdentity"
    rep = rig.poll(150.0)
    assert rep.verdict == "needs_person"
    assert rig.pstate()["breaker_cause"] == "identity"
    assert rig.alerts == [_STALL_ALERT]
    rig.state["Corp Prod"] = "Reconnecting"
    rig.poll(400.0)
    assert rig.disconnect_calls == [] and rig.alerts == [_STALL_ALERT]


def test_non_native_breaker_never_cycles_and_alerts_at_trip(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rig.state["Corp Prod"] = "NotConnected"
    rig.after_connect = "WaitingForIdentity"
    rep = rig.poll(0.0)
    # The SSO handoff times out: an identity breaker alerts immediately, as before.
    assert rep.verdict == "needs_person"
    assert rig.pstate()["breaker_cause"] == "identity"
    assert rig.alerts == [_STALL_ALERT]
    rig.state["Corp Prod"] = "Reconnecting"
    for at in (60.0, 300.0, 600.0, 900.0):
        assert rig.poll(at).verdict == "needs_person"
    assert rig.disconnect_calls == [] and rig.connect_calls == ["Corp Prod"]
    assert rig.alerts == [_STALL_ALERT]


def test_native_stall_cycle_connect_still_defers_to_busy_sibling(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.state["Sibling"] = "Connecting"
    rep = rig.poll(300.0, peer_profiles=("Sibling",))
    # The disconnect is fine while a sibling connects; the connect waits for it.
    assert rig.disconnect_calls == ["Corp Prod"] and rig.connect_calls == []
    assert rep.verdict == "disconnected"
    assert rep.detail == f"{_CYCLED_NOTE}; {vpn_coordinator._PEER_CONNECT_DEFER_DETAIL}"
    assert rig.alerts == []
    rig.state["Sibling"] = "Connected"
    rig.after_connect = "Connected"
    rep = rig.poll(330.0, peer_profiles=("Sibling",))
    assert rep.verdict == "connected_unverified"
    assert rig.connect_calls == ["Corp Prod"] and rig.alerts == []


def test_native_stall_cycle_connect_keeps_focus_deferral(tmp_path: Path) -> None:
    rig = _StallRig(tmp_path, idle=0.5)
    rig.trip()
    rep = rig.poll(300.0)
    assert rig.disconnect_calls == ["Corp Prod"] and rig.connect_calls == []
    assert rep.verdict == "disconnected" and rep.detail.startswith(
        f"{_CYCLED_NOTE}; {_FOCUS_DETAIL}"
    )
    # NotConnected with the cycle used is not an alert: the reconnect is coming.
    rig.poll(330.0)
    assert rig.alerts == []
    rig.after_connect = "Connected"
    rig.idle = 30.0
    assert rig.poll(360.0).verdict == "connected_unverified"
    assert rig.connect_calls == ["Corp Prod"] and rig.alerts == []


def test_service_logs_native_stall_cycle_once_per_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = ConfigManager(tmp_path / "cfg")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    # A coordinator built unsupervised still holds and cycles once the
    # supervisor loop drives it: run_service marks its coordinator supervised.
    rig = _StallRig(tmp_path / "state", supervised=False)
    rig.after_connect = "Connected"

    def _poll_sleep(step: float) -> None:
        rig.mono += step
        rig.wall += step

    # 30s polls from t=0: trip at 120, cycle at 300, then steady.
    with caplog.at_level(logging.INFO, logger=vpn_service.__name__):
        rc = vpn_service.run_service(
            tmp_path / "cfg",
            interval_s=30.0,
            iterations=13,
            coordinator=rig.coord,
            sleep_fn=_poll_sleep,
        )
    assert rc == 0
    assert caplog.messages == [
        "vpn [recovering] Corp Prod (Reconnecting): Vendor native reconnect in progress",
        f"vpn [needs_person] Corp Prod (Reconnecting): {_PENDING_REASON}",
        f"vpn [connected_unverified] Corp Prod (Connected): {_CYCLED_NOTE}; {_CONNECTED_DETAIL}",
    ]
    assert rig.disconnect_calls == ["Corp Prod"] and rig.alerts == []
    assert rig.coord.supervised is True


def test_service_log_key_for_native_stall_cycle() -> None:
    def _rep(verdict: str, status: str, detail: str) -> vpn_coordinator.ProbeReport:
        return vpn_coordinator.ProbeReport(
            requirement="Alpha",
            profile_name="Alpha",
            provider="aws-vpn-client",
            verdict=verdict,
            vendor_status=status,
            detail=detail,
        )

    pending = vpn_service._log_state_key(_rep("needs_person", "Reconnecting", _PENDING_REASON))
    manual = vpn_service._log_state_key(
        _rep("needs_person", "Reconnecting", vpn_coordinator._NATIVE_STALL_CYCLE_FAILED_REASON)
    )
    assert pending == ("needs_person", "Reconnecting", "native_stall_cycle_pending")
    assert manual == ("needs_person", "Reconnecting", None)
    # The one-off cycle note keeps the underlying category, like a focus escalation.
    focus = f"{_FOCUS_DETAIL} (user active 0.4s ago < 20s threshold)"
    assert vpn_service._log_state_key(
        _rep("disconnected", "NotConnected", f"{_CYCLED_NOTE}; {focus}")
    ) == ("disconnected", "NotConnected", "focus_deferred")
    assert vpn_coordinator.strip_native_stall_cycle_note(_CYCLED_NOTE) == ""
    assert vpn_coordinator.strip_native_stall_cycle_note(focus) == focus


@pytest.mark.parametrize(
    "live_status",
    [
        "Connected",
        "WaitingForIdentity",
        "NotConnected",
        "Disconnected",
        "Error",
        "Unavailable",
        "Unknown",
    ],
)
def test_aws_adapter_stalled_recovery_disconnect_refuses_non_recovery_statuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_status: str
) -> None:
    cli_bin = tmp_path / "aws-vpn-client"
    invoked: list[list[str]] = []

    def fake_run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        invoked.append(list(argv))
        assert argv[1] == "get-connection-status", f"must NEVER disconnect {live_status}"
        if live_status == "Unavailable":
            raise FileNotFoundError(cli_bin)
        if live_status == "Error":
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="opaque vendor err")
        if live_status == "Unknown":
            return subprocess.CompletedProcess(argv, 0, stdout="{}", stderr="")
        return subprocess.CompletedProcess(
            argv, 0, stdout=json.dumps({"connection-status": live_status}), stderr=""
        )

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    adapter = vpn_providers.AwsVpnClientAdapter(cli_bin)
    assert adapter.disconnect_stalled_native_recovery("Pergamon") == {
        "ok": False,
        "error_code": "not_native_recovery",
        "error": vpn_providers.INTERNAL_ERROR_MESSAGES["not_native_recovery"],
        "status": live_status,
    }
    assert [argv[1] for argv in invoked] == ["get-connection-status"]


@pytest.mark.parametrize("live_status", ["Connecting", "Reconnecting"])
def test_aws_adapter_stalled_recovery_disconnect_only_in_recovery_and_redacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_status: str
) -> None:
    cli_bin = tmp_path / "aws-vpn-client"
    invoked: list[tuple[list[str], Any]] = []
    mode = ["ok"]
    secret = "https://idp.example/sso?SAMLResponse=TOPSECRET_ASSERTION"

    def fake_run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        invoked.append((list(argv), kw.get("timeout")))
        if argv[1] == "get-connection-status":
            return subprocess.CompletedProcess(
                argv, 0, stdout=json.dumps({"connection-status": live_status}), stderr=""
            )
        assert argv == [str(cli_bin), "disconnect", "--profile-name", "Pergamon"]
        assert kw.get("timeout") == 15.0
        if mode[0] == "ok":
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        if mode[0] == "fail":
            return subprocess.CompletedProcess(argv, 1, stdout=secret, stderr=secret)
        raise subprocess.TimeoutExpired(argv, 15.0)

    monkeypatch.setattr(vpn_providers.subprocess, "run", fake_run)
    adapter = vpn_providers.AwsVpnClientAdapter(cli_bin)
    assert adapter.disconnect_stalled_native_recovery("Pergamon") == {"ok": True}
    assert [argv[1] for argv, _ in invoked] == ["get-connection-status", "disconnect"]

    mode[0] = "fail"
    failed = adapter.disconnect_stalled_native_recovery("Pergamon")
    assert failed == {
        "ok": False,
        "error_code": "cli_failed",
        "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
    }
    assert "TOPSECRET" not in json.dumps(failed)
    mode[0] = "timeout"
    assert adapter.disconnect_stalled_native_recovery("Pergamon")["error_code"] == "cli_timeout"


# ---------------------------------------------------------------------------
# PR #5145 round 1: hold the native-stall alert only on definite evidence
# ---------------------------------------------------------------------------

_UNREADABLE_LIMIT = vpn_coordinator._NATIVE_STALL_UNREADABLE_LIMIT_S


@pytest.mark.parametrize("window", ["settle", "focus_deferred", "sibling_busy"])
def test_native_stall_one_unreadable_read_after_cycle_never_alerts(
    tmp_path: Path, window: str
) -> None:
    # MAJOR-1: after a disconnect that worked, a single failed status read is
    # not evidence that the cycle failed, wherever it lands.
    rig = _StallRig(tmp_path, idle=0.5 if window == "focus_deferred" else 120.0)
    peers = ("Sibling",) if window == "sibling_busy" else ()
    rig.trip()
    if window == "sibling_busy":
        rig.state["Sibling"] = "Connecting"
    if window == "settle":
        # The first read after the disconnect fails; the next one confirms it.
        rig.after_disconnect = ["Error", "NotConnected"]
    rep = rig.poll(300.0, peer_profiles=peers)
    assert rig.disconnect_calls == ["Corp Prod"] and rig.connect_calls == []
    if window != "settle":
        # The reconnect waits (focus or a busy sibling); one read fails meanwhile.
        assert rep.verdict == "disconnected"
        rig.replay["Corp Prod"] = ["Error", "NotConnected"]
        rep = rig.poll(330.0, peer_profiles=peers)
    assert rep.vendor_status == "Error"
    assert rig.alerts == []
    state = rig.pstate()
    assert state["breaker_reason"] == _PENDING_REASON
    assert state["native_stall_alert_pending"] == state["breaker_episode"]
    # The wait ends and the normal reconnect runs, still without an alert.
    rig.idle = 120.0
    rig.state["Sibling"] = "Connected"
    rep = rig.poll(360.0, peer_profiles=peers)
    assert rep.verdict == "connected_unverified"
    assert rig.disconnect_calls == ["Corp Prod"] and rig.connect_calls == ["Corp Prod"]
    assert rig.alerts == []
    assert "breaker_alerted" not in rig.kinds()


def test_native_stall_persistently_unreadable_after_cycle_alerts_once_after_bound(
    tmp_path: Path,
) -> None:
    # MAJOR-1 bound: a client that stops answering after the disconnect cannot
    # be reconnected automatically (connect needs a confirmed NotConnected).
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.after_disconnect = ["Error"]
    rig.poll(300.0)  # disconnect; the settle read is the first unreadable one
    assert rig.disconnect_calls == ["Corp Prod"] and rig.alerts == []
    at = 330.0
    while at < 300.0 + _UNREADABLE_LIMIT:
        assert rig.poll(at).vendor_status == "Error"
        assert rig.alerts == [], at
        at += 30.0
    rig.poll(300.0 + _UNREADABLE_LIMIT)
    assert rig.alerts == [_STALL_ALERT]
    state = rig.pstate()
    assert state["breaker_reason"] == vpn_coordinator._NATIVE_STALL_CYCLE_FAILED_REASON
    assert state["notified_incident"] is True
    assert "native_stall_alert_pending" not in state
    for at in (690.0, 900.0, 1500.0):
        rig.poll(at)
    assert rig.alerts == [_STALL_ALERT]
    assert rig.disconnect_calls == ["Corp Prod"] and rig.connect_calls == []
    assert rig.kinds().count("breaker_alerted") == 1


def test_native_stall_readable_disconnect_restarts_the_unreadable_bound(
    tmp_path: Path,
) -> None:
    # The bound counts one continuous unreadable run: a confirmed NotConnected
    # in between means the reconnect is only waiting (here on focus).
    rig = _StallRig(tmp_path, idle=0.5)
    rig.trip()
    rig.after_disconnect = ["Error"]
    rig.poll(300.0)
    rig.replay["Corp Prod"] = ["NotConnected", "Error"]
    rig.poll(300.0 + _UNREADABLE_LIMIT - 30.0)  # NotConnected resets the run
    for at in (300.0 + _UNREADABLE_LIMIT, 300.0 + _UNREADABLE_LIMIT + 30.0):
        rig.poll(at)
    assert rig.alerts == []


@pytest.mark.parametrize("stage", ["recheck", "adapter_guard"])
def test_native_stall_unreadable_recheck_keeps_the_cycle_for_the_next_poll(
    tmp_path: Path, stage: str
) -> None:
    # MINOR-3: an unreadable read right before the disconnect means "not now".
    rig = _StallRig(tmp_path)
    rig.trip()
    if stage == "recheck":
        # First read Reconnecting, the locked re-check fails, then Reconnecting.
        rig.replay["Corp Prod"] = ["Reconnecting", "Error", "Reconnecting"]
    else:
        rig.guard_reads = ["Error"]  # the adapter's own pre-disconnect read fails
    rep = rig.poll(300.0)
    assert rig.disconnect_calls == [] and rig.alerts == []
    assert rep.detail == _PENDING_REASON
    state = rig.pstate()
    assert "native_stall_cycled_episode" not in state
    assert state["native_stall_alert_pending"] == state["breaker_episode"]
    assert rig.kinds() == ["breaker_tripped"]
    # Next poll, still Reconnecting: exactly one disconnect, then Connected.
    rep = rig.poll(330.0)
    assert rig.disconnect_calls == ["Corp Prod"] and rig.connect_calls == ["Corp Prod"]
    assert rep.verdict == "connected_unverified"
    assert rep.detail == f"{_CYCLED_NOTE}; {_CONNECTED_DETAIL}"
    assert rig.alerts == []
    rig.poll(360.0)
    assert rig.disconnect_calls == ["Corp Prod"] and rig.alerts == []


def test_native_stall_persistently_unreadable_recheck_alerts_once_after_bound(
    tmp_path: Path,
) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.state["Corp Prod"] = "Error"  # the client stops answering mid-grace
    for at in (150.0, 210.0, 270.0):
        rig.poll(at)
    # The grace ends at 300; the run of unreadable re-checks starts there.
    at = 300.0
    while at < 300.0 + _UNREADABLE_LIMIT:
        assert rig.poll(at).breaker_reason == _PENDING_REASON, at
        at += 30.0
    assert rig.alerts == [] and "native_stall_cycled_episode" not in rig.pstate()
    rep = rig.poll(300.0 + _UNREADABLE_LIMIT)
    assert rig.alerts == [_STALL_ALERT]
    # No disconnect ran, so the reason says nothing about a cycle.
    assert rep.breaker_reason == vpn_coordinator._NATIVE_STALL_REASON
    for at in (690.0, 1200.0):
        rig.poll(at)
    assert rig.disconnect_calls == [] and rig.alerts == [_STALL_ALERT]
    assert rig.kinds() == ["breaker_tripped", "native_stall_cycle_skipped", "breaker_alerted"]


@pytest.mark.parametrize("moved_to", ["Connected", "NotConnected", "WaitingForIdentity"])
def test_native_stall_adapter_refusal_is_not_a_cycle(tmp_path: Path, moved_to: str) -> None:
    # MINOR-2: the vendor left recovery between the coordinator's re-check and
    # the adapter's guard, so the adapter refused and no disconnect ran.
    rig = _StallRig(tmp_path)
    rig.trip()
    rig.guard_reads = [moved_to]
    rig.replay["Corp Prod"] = ["Reconnecting", "Reconnecting", moved_to]
    if moved_to == "NotConnected":
        rig.after_connect = "Connecting"  # the normal reconnect stalls again
    rep = rig.poll(300.0)
    assert rig.disconnect_calls == [] and rig.refused_disconnects == [moved_to]
    assert _CYCLED_NOTE not in rep.detail
    assert "native_stall_cycled_episode" not in rig.pstate()
    events = rig.store.load()["events"]
    kinds = [event["kind"] for event in events]
    assert "native_stall_cycle" not in kinds and "native_stall_cycle_failed" not in kinds
    skipped = [event["detail"] for event in events if event["kind"] == "native_stall_cycle_skipped"]
    assert skipped == [
        f"Stalled native recovery not cycled: AWS VPN Client left recovery before "
        f"the disconnect (status={moved_to})"
    ]
    if moved_to == "Connected":
        assert (rep.verdict, rep.detail) == ("connected_unverified", _CONNECTED_DETAIL)
        assert rig.alerts == [] and rig.connect_calls == []
    elif moved_to == "WaitingForIdentity":
        # A person must finish SSO; nothing was cycled, so the reason says so.
        assert rep.verdict == "needs_person"
        assert rep.breaker_reason == vpn_coordinator._NATIVE_STALL_REASON
        assert rig.alerts == [_STALL_ALERT]
    else:
        # The normal release reconnected; its stall is a fresh incident whose
        # one cycle is still unused, so it holds its alert and cycles once.
        assert rig.connect_calls == ["Corp Prod"] and rep.verdict == "recovering"
        assert rig.alerts == []
        for at in (330.0, 360.0, 390.0):
            assert rig.poll(at).verdict == "recovering"
        assert rig.poll(420.0).detail == _PENDING_REASON
        assert rig.alerts == []
        rig.after_connect = "Connected"
        rep = rig.poll(600.0)
        assert rig.disconnect_calls == ["Corp Prod"]
        assert rep.verdict == "connected_unverified" and rig.alerts == []


def test_native_stall_unsupervised_coordinator_alerts_at_trip_and_never_cycles(
    tmp_path: Path,
) -> None:
    # MINOR-1: only the supervisor's long-lived coordinator can finish the
    # in-memory grace, so any other caller keeps the base behaviour.
    assert vpn_coordinator.build_coordinator(tmp_path / "a").supervised is False
    assert vpn_coordinator.build_coordinator(tmp_path / "b", supervised=True).supervised
    rig = _StallRig(tmp_path / "state", supervised=False)
    rep = rig.trip()
    assert rep.detail == vpn_coordinator._NATIVE_STALL_REASON
    assert rig.alerts == [_STALL_ALERT]
    assert "native_stall_alert_pending" not in rig.pstate()
    for at in (300.0, 600.0, 900.0):
        assert rig.poll(at).detail == vpn_coordinator._NATIVE_STALL_REASON
    assert rig.disconnect_calls == [] and rig.alerts == [_STALL_ALERT]


def test_native_stall_unsupervised_ensure_leaves_a_held_incident_to_the_supervisor(
    tmp_path: Path,
) -> None:
    rig = _StallRig(tmp_path)
    rig.trip()  # the supervisor holds the alert
    rig.supervised = False
    rig.restart()  # e.g. `lop vpn ensure` while the supervisor runs
    for at in (300.0, 600.0):
        assert rig.poll(at).detail == _PENDING_REASON
    assert rig.disconnect_calls == [] and rig.alerts == []
    rig.supervised = True
    rig.restart()  # back to the supervisor: a full grace, then the cycle
    rig.poll(700.0)
    assert rig.disconnect_calls == []
    rig.poll(880.0)
    assert rig.disconnect_calls == ["Corp Prod"] and rig.alerts == []


def test_native_stall_one_shot_cli_ensure_alerts_at_trip_and_never_cycles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # MINOR-1 repro: supervisor off, `lop vpn ensure` builds a fresh coordinator
    # per run. The trip alerts once and the output never promises a cycle.
    cfg = ConfigManager(tmp_path / "cfg")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Corp Prod")
    rig = _StallRig(tmp_path / "state", supervised=False)
    args = argparse.Namespace(
        names=[], json=False, auth_timeout=5.0, force=False, defer_while_active=None
    )
    outputs: list[str] = []
    for run in range(8):  # one-shot runs ~150s apart
        rig.mono = rig.wall = 150.0 * run
        assert vpn_cli._cmd_ensure(tmp_path / "cfg", args, coordinator=rig.restart()) == 2
        outputs.append(capsys.readouterr().out)
    assert "reconnect manually" in outputs[1]
    assert not any("cycling" in out for out in outputs)
    assert rig.alerts == [_STALL_ALERT]
    assert rig.disconnect_calls == [] and rig.connect_calls == []


# ---------------------------------------------------------------------------
# #5138 MINOR-1: focus-deferral episodes must not outlive their outage
# ---------------------------------------------------------------------------


def test_service_prunes_focus_episode_of_removed_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ConfigManager(tmp_path / "cfg")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Corp Prod, Other")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    rig = _FocusRig(tmp_path / "state", idle=0.4)
    rig.state["Other"] = "Connected"

    def _poll_sleep(step: float) -> None:
        rig.clock += step
        # Remove the profile at t=180 and add it back at t=420 (no daemon restart).
        if rig.clock == 180.0:
            settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Other")
        elif rig.clock == 420.0:
            settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Corp Prod, Other")

    rc = vpn_service.run_service(
        tmp_path / "cfg",
        interval_s=30.0,
        iterations=15,  # polls at t=0..420
        coordinator=rig.coord,
        sleep_fn=_poll_sleep,
    )
    assert rc == 0
    # Before the fix the re-added profile inherited the t=0 start and connected
    # at once at t=420 ("deferred 420s"); now its episode starts over.
    assert rig.connect_calls == []
    assert rig.episode() == 420.0


def test_retain_profiles_drops_only_unconfigured_timers(tmp_path: Path) -> None:
    rig = _FocusRig(tmp_path)
    rig.coord._focus_deferral_since.update({"Corp Prod": 1.0, "Gone": 2.0})
    rig.coord._native_stall_since.update({"Corp Prod": ("e1", 3.0), "Gone": ("e2", 4.0)})
    rig.coord._native_stall_unsure_since.update({"Corp Prod": ("e1", 5.0), "Gone": ("e2", 6.0)})
    rig.coord.retain_profiles(["Corp Prod"])
    assert rig.coord._focus_deferral_since == {"Corp Prod": 1.0}
    assert rig.coord._native_stall_since == {"Corp Prod": ("e1", 3.0)}
    assert rig.coord._native_stall_unsure_since == {"Corp Prod": ("e1", 5.0)}


@pytest.mark.parametrize(
    ("admission_status", "episode_kept"),
    [
        ("Connected", False),
        ("Reconnecting", False),
        ("WaitingForIdentity", False),
        ("Error", True),
        ("Unknown", True),
    ],
)
def test_focus_episode_resets_when_admission_recheck_is_not_disconnected(
    tmp_path: Path, admission_status: str, episode_kept: bool
) -> None:
    rig = _FocusRig(tmp_path, idle=0.4)
    assert rig.ensure(0.0).detail.startswith(_FOCUS_DETAIL)
    assert rig.episode() == 0.0

    # At the 300s cap the escalation admits a reconnect, but the locked
    # pre-connect re-check sees the profile has left NotConnected.
    observe = rig.coord.adapters["aws-vpn-client"].observe
    reads = [0]

    def observe_flip(profile_name: str) -> dict[str, Any]:
        reads[0] += 1
        if reads[0] == 2:
            rig.state[profile_name] = admission_status
        return observe(profile_name)

    rig.coord.adapters["aws-vpn-client"].observe = observe_flip  # type: ignore[method-assign]
    rep = rig.ensure(300.0)
    assert rig.connect_calls == []
    assert rep.vendor_status == admission_status
    assert (rig.episode() == 0.0) is episode_kept
    if admission_status in ("Connected", "Reconnecting"):
        # A fresh drop later starts a new episode instead of escalating at once.
        rig.state["Corp Prod"] = "NotConnected"
        rig.coord.adapters["aws-vpn-client"].observe = observe  # type: ignore[method-assign]
        rep = rig.ensure(330.0)
        assert rep.detail.startswith(_FOCUS_DETAIL)
        assert rig.episode() == 330.0
        assert rig.connect_calls == []


# ---------------------------------------------------------------------------
# Sign-in suspended by a system sleep (incident 2026-12-16): one cancel and one
# normal reconnect before the identity breaker
# ---------------------------------------------------------------------------

# The incident's own instants in UTC (EST + 5h): AWS VPN Client's reconnect
# reached WaitingForIdentity inside a maintenance wake, the Mac slept again,
# woke for real (kern.waketime), and the supervisor's first poll followed.
_SLEPT_BEGAN = dt.datetime(2026, 12, 16, 21, 37, 30, 500000, tzinfo=dt.UTC)
_SLEPT_WOKE = dt.datetime(2026, 12, 16, 21, 39, 3, 591175, tzinfo=dt.UTC)
_SLEPT_FIRST_POLL = dt.datetime(2026, 12, 16, 21, 39, 20, tzinfo=dt.UTC)
_SLEPT_ALERT = "vpn:needs-person:pergamon"
_SLEPT_CANCEL_EVENT = (
    "WaitingForIdentity that began before the last system wake "
    "(began=2026-12-16T21:37:30.500000+00:00 woke=2026-12-16T21:39:03.591175+00:00)"
)
_NO_WAKE_FN: Any = object()
_IN_PROGRESS = ("Connecting", "Reconnecting", "WaitingForIdentity")


class _SleptSigninRig:
    """Fake AWS VPN Client with its single sign-in slot, and a coordinator on a fake clock.

    The first profile starts in ``WaitingForIdentity`` with the given attempt
    time; the others start ``NotConnected``. ``signin_s`` is how long a
    requested connect takes to reach ``Connected`` (``None``: it never does,
    as when the IdP really needs a person).

    Keyboard/mouse idle is ``idle`` seconds at every read (default 5s: past
    the focus threshold, but someone was just at the Mac, so the wake tests
    exercise wake evidence alone), unless ``last_input`` fixes the instant of
    the last input and idle grows with the clock.
    """

    provider_name = "aws-vpn-client"

    def __init__(
        self,
        tmp_path: Path,
        *,
        profiles: tuple[str, ...] = ("Pergamon",),
        began: str | None = _SLEPT_BEGAN.isoformat(),
        woke: Any = _SLEPT_WOKE,
        signin_s: float | None = 4.0,
        cancel_result: dict[str, Any] | None = None,
        supervised: bool = True,
        idle: float | None = 5.0,
        last_input: dt.datetime | None = None,
    ) -> None:
        self.tmp_path = tmp_path
        self.profiles = profiles
        self.idle = idle
        self.last_input = last_input
        self.now = _SLEPT_FIRST_POLL
        self.mono = 1000.0
        self.status = {name: "NotConnected" for name in profiles}
        self.status[profiles[0]] = "WaitingForIdentity"
        self.updated_at: dict[str, str | None] = {profiles[0]: began}
        self.woke = woke
        self.signin_s = signin_s
        self.cancel_result = cancel_result
        self.supervised = supervised
        self._done_at: dict[str, dt.datetime] = {}
        self.connect_calls: list[str] = []
        self.cancel_calls: list[str] = []
        self.slot_violations: list[str] = []
        self.alerts: list[str] = []
        self.coord = self._build()

    def _build(self) -> VpnCoordinator:
        kwargs: dict[str, Any] = {}
        if self.woke is not _NO_WAKE_FN:
            kwargs["last_wake_fn"] = lambda: self.woke
        return VpnCoordinator(
            store=StateStore(self.tmp_path),
            adapters={"aws-vpn-client": self},  # type: ignore[dict-item]
            notify_fn=lambda _t, _b, key: self.alerts.append(key) or True,
            idle_fn=self._idle,
            lock_screen_fn=lambda: False,
            now_fn=lambda: self.now,
            sleep_fn=self.advance,
            monotonic_fn=lambda: self.mono,
            supervised=self.supervised,
            **kwargs,
        )

    def _idle(self) -> float | None:
        if self.last_input is not None:
            return (self.now - self.last_input).total_seconds()
        return self.idle

    def restart(self) -> None:
        """A supervisor restart: a new coordinator over the same state directory."""
        self.coord = self._build()

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.now += dt.timedelta(seconds=seconds)

    # -- the fake vendor ---------------------------------------------------

    def observe(self, profile_name: str) -> dict[str, Any]:
        done_at = self._done_at.get(profile_name)
        if done_at is not None and self.now >= done_at:
            self._done_at.pop(profile_name)
            self.status[profile_name] = "Connected"
            self.updated_at[profile_name] = done_at.isoformat()
        obs: dict[str, Any] = {"status": self.status.get(profile_name, "NotConnected")}
        if self.updated_at.get(profile_name) is not None:
            obs["updated_at"] = self.updated_at[profile_name]
        return obs

    def request_connect(self, profile_name: str) -> dict[str, Any]:
        self.connect_calls.append(profile_name)
        if any(status in _IN_PROGRESS for status in self.status.values()):
            # One SAML callback slot: a second transaction must never be asked for.
            self.slot_violations.append(profile_name)
            return {
                "ok": False,
                "error_code": "ConnectionInProgress",
                "error": vpn_providers.INTERNAL_ERROR_MESSAGES["ConnectionInProgress"],
            }
        self.status[profile_name] = "WaitingForIdentity"
        self.updated_at[profile_name] = self.now.isoformat()
        if self.signin_s is not None:
            self._done_at[profile_name] = self.now + dt.timedelta(seconds=self.signin_s)
        return {"ok": True, "status": "WaitingForIdentity"}

    def cancel_waiting_for_identity(self, profile_name: str) -> dict[str, Any]:
        self.cancel_calls.append(profile_name)
        if self.cancel_result is not None:
            return dict(self.cancel_result)
        # The real adapter's guard: only ever disconnect WaitingForIdentity.
        assert self.status[profile_name] == "WaitingForIdentity"
        self.status[profile_name] = "NotConnected"
        self._done_at.pop(profile_name, None)
        return {"ok": True}

    def discover_profiles(self) -> list[dict[str, Any]]:
        return []

    # -- helpers -----------------------------------------------------------

    def ensure(self, name: str = "Pergamon", **overrides: Any) -> vpn_coordinator.ProbeReport:
        req_overrides = {
            key: overrides.pop(key) for key in ("allow_auto_reconnect",) if key in overrides
        }
        kwargs: dict[str, Any] = {
            "auth_timeout_s": 35.0,
            "native_settle_s": 0.0,
            "defer_while_active_s": 3.0,
            "peer_profiles": tuple(other for other in self.profiles if other != name),
        }
        kwargs.update(overrides)
        return self.coord.ensure(
            ProfileRequirement(name=name, profile_name=name, **req_overrides), **kwargs
        )

    def pstate(self, name: str = "Pergamon") -> dict[str, Any]:
        return dict(self.coord.store.load()["profiles"].get(name, {}))

    def events(self, kind: str) -> list[str]:
        return [ev["detail"] for ev in self.coord.store.load()["events"] if ev["kind"] == kind]


def _assert_identity_breaker_at_first_cutoff(rig: _SleptSigninRig) -> None:
    """The pre-existing behavior: wait the auth timeout, trip, alert once, cancel nothing."""
    rep = rig.ensure()
    assert rep.verdict == "needs_person"
    assert rep.vendor_status == "WaitingForIdentity"
    assert rep.breaker_open is True
    assert rep.breaker_reason == (
        "Auth did not complete within 35s (last=WaitingForIdentity, screen_locked=False); "
        "likely IdP login/MFA or lock-screen prompt required"
    )
    assert rig.mono == 1035.0
    assert rig.cancel_calls == []
    assert rig.connect_calls == []
    assert rig.alerts == [_SLEPT_ALERT]
    pstate = rig.pstate()
    assert pstate["breaker_cause"] == "identity"
    assert "stale_identity_retry_used" not in pstate
    assert rig.events("stale_identity_cancelled") == []
    assert len(rig.events("breaker_tripped")) == 1


@pytest.mark.parametrize("supervised", [True, False])
def test_slept_signin_incident_replay_cancels_once_and_reconnects_without_alert(
    tmp_path: Path, supervised: bool
) -> None:
    # A one-shot `lop vpn ensure` (supervised=False) gets the same rule as the
    # supervisor, like the orphaned-sign-in retry: the marker is persisted, so
    # whichever ensure runs next makes the reconnect.
    rig = _SleptSigninRig(tmp_path, supervised=supervised)

    # First poll after the wake: the whole auth timeout passes, then the dead
    # attempt is cancelled once. No breaker, no alert, no second sign-in.
    first = rig.ensure()
    assert first.verdict == "disconnected"
    assert first.vendor_status == "NotConnected"
    assert first.breaker_open is False
    assert first.detail == vpn_coordinator._CANCELLED_ASLEEP_IDENTITY_DETAIL
    assert vpn_service._log_state_key(first) == (
        "disconnected",
        "NotConnected",
        "cancelled_asleep_identity",
    )
    assert rig.mono == 1035.0
    assert rig.cancel_calls == ["Pergamon"]
    assert rig.connect_calls == []
    assert rig.alerts == []
    pstate = rig.pstate()
    assert pstate["stale_identity_retry_used"] is True
    assert not pstate.get("breaker_open")
    assert rig.events("breaker_tripped") == []
    assert rig.events("stale_identity_cancelled") == [f"Cancelled {_SLEPT_CANCEL_EVENT}"]

    # Next poll: the normal reconnect runs once and signs in with no person.
    rig.advance(30.0)
    second = rig.ensure()
    assert second.verdict == "connected_unverified"
    assert second.vendor_status == "Connected"
    assert rig.connect_calls == ["Pergamon"]
    assert rig.cancel_calls == ["Pergamon"]
    assert rig.slot_violations == []
    assert rig.alerts == []
    assert rig.events("breaker_tripped") == []
    assert len(rig.events("connect_requested")) == 1
    # Connected ends the incident: a later one may use the retry again.
    assert "stale_identity_retry_used" not in rig.pstate()


def test_slept_signin_retry_that_also_times_out_trips_breaker_with_one_alert(
    tmp_path: Path,
) -> None:
    rig = _SleptSigninRig(tmp_path, signin_s=None)  # the IdP really needs a person

    assert rig.ensure().breaker_open is False
    assert rig.alerts == []

    rig.advance(30.0)
    second = rig.ensure()
    assert second.verdict == "needs_person"
    assert second.breaker_open is True
    assert rig.pstate()["breaker_cause"] == "identity"
    assert rig.connect_calls == ["Pergamon"]
    assert rig.cancel_calls == ["Pergamon"]
    assert rig.alerts == [_SLEPT_ALERT]

    # Later polls neither alert again, nor cancel the live prompt, nor reconnect.
    rig.advance(30.0)
    third = rig.ensure()
    assert third.verdict == "needs_person"
    assert rig.connect_calls == ["Pergamon"]
    assert rig.cancel_calls == ["Pergamon"]
    assert rig.alerts == [_SLEPT_ALERT]
    assert rig.slot_violations == []


def test_awake_born_signin_keeps_breaker_at_cutoff_and_the_180s_cancel_rule(
    tmp_path: Path,
) -> None:
    # Began 10s AFTER the last wake: awake the whole time, so a person may be
    # completing MFA in it. Breaker at the cutoff, exactly as before.
    began = _SLEPT_WOKE + dt.timedelta(seconds=10)
    rig = _SleptSigninRig(tmp_path, began=began.isoformat())
    _assert_identity_breaker_at_first_cutoff(rig)

    # And no cancel before the existing 180s stale-identity rule.
    rig.advance(179.0)
    assert rig.ensure().verdict == "needs_person"
    assert rig.cancel_calls == []
    rig.advance(1.0)
    rep = rig.ensure()
    assert rig.cancel_calls == ["Pergamon"]
    assert rep.verdict == "needs_person"
    assert rig.pstate()["breaker_open"] is True
    assert rig.connect_calls == []
    assert rig.alerts == [_SLEPT_ALERT]


@pytest.mark.parametrize(
    ("began", "woke"),
    [
        pytest.param(_SLEPT_BEGAN.isoformat(), None, id="wake-probe-unreadable"),
        pytest.param(None, _SLEPT_WOKE, id="attempt-has-no-updated-at"),
        pytest.param("not-a-timestamp", _SLEPT_WOKE, id="attempt-time-unparseable"),
        pytest.param(
            _SLEPT_BEGAN.replace(tzinfo=None).isoformat(),
            _SLEPT_WOKE,
            id="attempt-time-has-no-utc-offset",
        ),
        pytest.param(
            _SLEPT_BEGAN.isoformat(), _SLEPT_WOKE.replace(tzinfo=None), id="wake-time-naive"
        ),
        pytest.param(
            _SLEPT_BEGAN.isoformat(),
            _SLEPT_FIRST_POLL + dt.timedelta(hours=1),
            id="wake-time-in-the-future",
        ),
        pytest.param(_SLEPT_WOKE.isoformat(), _SLEPT_WOKE, id="attempt-began-at-the-wake-instant"),
        pytest.param(
            _SLEPT_BEGAN.isoformat(), "2026-12-16T21:39:03Z", id="wake-time-not-a-datetime"
        ),
    ],
)
def test_slept_signin_unreadable_wake_evidence_fails_closed(
    tmp_path: Path, began: str | None, woke: Any
) -> None:
    _assert_identity_breaker_at_first_cutoff(_SleptSigninRig(tmp_path, began=began, woke=woke))


def test_slept_signin_default_wake_probe_is_wired_and_fails_closed_off_macos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Off macOS the default probe reads nothing: unchanged behavior.
    monkeypatch.setattr(vpn_probes.sys, "platform", "linux")
    monkeypatch.setattr(
        vpn_probes,
        "_read_sysctl_timeval",
        lambda _name: pytest.fail("no sysctl read off macOS"),
    )
    linux = _SleptSigninRig(tmp_path / "linux", woke=_NO_WAKE_FN)
    assert linux.coord.last_wake_fn is vpn_probes.get_last_wake_time
    _assert_identity_breaker_at_first_cutoff(linux)

    # On macOS the same default reads kern.waketime (this incident's stamp).
    monkeypatch.setattr(vpn_probes.sys, "platform", "darwin")
    monkeypatch.setattr(vpn_probes, "_read_sysctl_timeval", lambda _name: (1797457143, 591175))
    mac = _SleptSigninRig(tmp_path / "mac", woke=_NO_WAKE_FN)
    assert mac.ensure().detail == vpn_coordinator._CANCELLED_ASLEEP_IDENTITY_DETAIL
    assert mac.cancel_calls == ["Pergamon"]
    assert mac.alerts == []
    assert mac.events("stale_identity_cancelled") == [f"Cancelled {_SLEPT_CANCEL_EVENT}"]


def test_slept_signin_retry_is_once_per_incident_across_supervisor_restart(
    tmp_path: Path,
) -> None:
    rig = _SleptSigninRig(tmp_path, signin_s=None)
    assert rig.ensure().detail == vpn_coordinator._CANCELLED_ASLEEP_IDENTITY_DETAIL
    assert rig.cancel_calls == ["Pergamon"]

    # The supervisor restarts between the cancel and the retry. Meanwhile the
    # client starts another sign-in by itself and the Mac sleeps and wakes
    # again, so every condition for the retry holds once more, except the
    # persisted marker.
    rig.restart()
    assert rig.pstate()["stale_identity_retry_used"] is True
    rig.status["Pergamon"] = "WaitingForIdentity"
    rig.updated_at["Pergamon"] = (rig.now + dt.timedelta(seconds=5)).isoformat()
    rig.advance(60.0)
    rig.woke = rig.now - dt.timedelta(seconds=10)
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    assert rig.coord._unattended_signin(rig, req) is not None  # type: ignore[arg-type]

    rep = rig.ensure()
    assert rep.verdict == "needs_person"
    assert rep.breaker_open is True
    assert rig.cancel_calls == ["Pergamon"]  # no second cancel
    assert rig.connect_calls == []
    assert rig.alerts == [_SLEPT_ALERT]

    # reset-breaker ends the incident, like the other retry markers: a new
    # incident of the same kind may use its own one retry.
    rig.coord.reset_breaker("Pergamon")
    assert "stale_identity_retry_used" not in rig.pstate()
    assert rig.ensure().detail == vpn_coordinator._CANCELLED_ASLEEP_IDENTITY_DETAIL
    assert rig.cancel_calls == ["Pergamon", "Pergamon"]
    assert rig.alerts == [_SLEPT_ALERT]


def test_slept_signin_cancel_admits_sibling_in_the_same_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ConfigManager(tmp_path)
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Pergamon, Minerva Agents")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    rig = _SleptSigninRig(tmp_path, profiles=("Pergamon", "Minerva Agents"), signin_s=8.0)

    def poll() -> None:
        assert (
            vpn_service.run_service(
                tmp_path, iterations=1, coordinator=rig.coord, sleep_fn=lambda _: None
            )
            == 0
        )

    # Poll 1: Pergamon's dead attempt is cancelled at its 35s auth timeout, so
    # the single sign-in slot is free and Minerva Agents signs in (8s) in the
    # same poll, instead of waiting for the 180s stale-identity rule.
    poll()
    assert rig.connect_calls == ["Minerva Agents"]
    assert rig.cancel_calls == ["Pergamon"]
    assert rig.status == {"Pergamon": "NotConnected", "Minerva Agents": "Connected"}
    assert rig.now - _SLEPT_FIRST_POLL == dt.timedelta(seconds=35 + 8)
    assert rig.alerts == []

    # Poll 2: Pergamon's one retry runs alone; the slot was never shared.
    rig.advance(30.0)
    poll()
    assert rig.connect_calls == ["Minerva Agents", "Pergamon"]
    assert rig.status == {"Pergamon": "Connected", "Minerva Agents": "Connected"}
    assert rig.cancel_calls == ["Pergamon"]
    assert rig.slot_violations == []
    assert rig.alerts == []
    assert rig.events("breaker_tripped") == []


def test_signin_the_supervisor_started_keeps_breaker_at_cutoff_even_after_a_wake(
    tmp_path: Path,
) -> None:
    # The rule is only for a sign-in the coordinator found in flight. One it
    # requested itself keeps the breaker at the cutoff even when the Mac slept
    # and woke during the wait.
    rig = _SleptSigninRig(tmp_path, signin_s=None)
    rig.status["Pergamon"] = "NotConnected"
    rig.updated_at.clear()
    rig.coord.last_wake_fn = lambda: rig.now  # "woke a moment ago" at every read

    rep = rig.ensure()
    assert rig.connect_calls == ["Pergamon"]
    assert rep.verdict == "needs_person"
    assert rep.breaker_open is True
    assert rig.cancel_calls == []
    assert rig.alerts == [_SLEPT_ALERT]
    # The wake evidence itself would have qualified; the "not started here" gate held.
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    assert rig.coord._unattended_signin(rig, req) is not None  # type: ignore[arg-type]


def test_slept_signin_failed_cancel_trips_breaker_and_never_reconnects_over_it(
    tmp_path: Path,
) -> None:
    rig = _SleptSigninRig(
        tmp_path,
        cancel_result={
            "ok": False,
            "error_code": "cli_failed",
            "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
        },
    )
    rep = rig.ensure()
    # The sign-in is still in flight, so nothing can be retried: a person is needed.
    assert rep.verdict == "needs_person"
    assert rep.vendor_status == "WaitingForIdentity"
    assert rep.breaker_open is True
    assert rig.cancel_calls == ["Pergamon"]
    assert rig.connect_calls == []
    assert rig.alerts == [_SLEPT_ALERT]
    assert rig.pstate()["stale_identity_retry_used"] is True
    assert rig.events("stale_identity_cancelled") == [f"Failed to cancel {_SLEPT_CANCEL_EVENT}"]


@pytest.mark.parametrize("force", [False, True])
def test_slept_signin_is_never_cancelled_for_an_observe_only_profile(
    tmp_path: Path, force: bool
) -> None:
    rig = _SleptSigninRig(tmp_path)
    rep = rig.ensure(allow_auto_reconnect=False, force=force)
    assert rep.breaker_open is True
    assert rig.cancel_calls == []
    assert rig.connect_calls == []
    assert rig.status["Pergamon"] == "WaitingForIdentity"
    assert rig.alerts == [_SLEPT_ALERT]


def test_slept_signin_is_never_cancelled_for_a_paused_profile(tmp_path: Path) -> None:
    rig = _SleptSigninRig(tmp_path)
    rig.coord.set_paused("Pergamon", True)
    rep = rig.ensure()
    assert rep.verdict == "paused"
    assert rig.mono == 1000.0  # no auth wait either
    assert rig.cancel_calls == []
    assert rig.status["Pergamon"] == "WaitingForIdentity"
    assert rig.alerts == []


def test_slept_signin_cancel_yields_to_a_pause_committed_during_the_evidence_read(
    tmp_path: Path,
) -> None:
    rig = _SleptSigninRig(tmp_path)

    def woke_while_operator_pauses() -> dt.datetime:
        # The wake probe runs right after the evidence read's vendor query: a
        # pause that commits here must stop the cancel.
        rig.coord.set_paused("Pergamon", True)
        return _SLEPT_WOKE

    rig.coord.last_wake_fn = woke_while_operator_pauses
    rep = rig.ensure()
    assert rep.verdict == "paused"
    assert rig.cancel_calls == []
    assert rig.status["Pergamon"] == "WaitingForIdentity"
    assert rig.alerts == []
    assert not rig.pstate().get("breaker_open")
    assert "stale_identity_retry_used" not in rig.pstate()


def test_get_last_wake_time_reads_kern_waketime_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vpn_probes.sys, "platform", "darwin")
    names: list[bytes] = []

    def fake_read(name: bytes) -> tuple[int, int]:
        names.append(name)
        return (1797457143, 591175)

    monkeypatch.setattr(vpn_probes, "_read_sysctl_timeval", fake_read)
    assert vpn_probes.get_last_wake_time() == _SLEPT_WOKE
    assert names == [b"kern.waketime"]

    for bad in (None, (0, 0), (-5, 0), (1797457143, -1), (1797457143, 1_000_000), (2**62, 0)):
        monkeypatch.setattr(vpn_probes, "_read_sysctl_timeval", lambda _name, bad=bad: bad)
        assert vpn_probes.get_last_wake_time() is None, bad

    monkeypatch.setattr(vpn_probes.sys, "platform", "linux")
    monkeypatch.setattr(
        vpn_probes,
        "_read_sysctl_timeval",
        lambda _name: pytest.fail("no sysctl read off macOS"),
    )
    assert vpn_probes.get_last_wake_time() is None


def test_read_sysctl_timeval_checks_status_and_size_and_never_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcome: dict[str, Any] = {"rc": 0, "size": 16}
    seen: list[bytes] = []

    def fake_sysctlbyname(name: bytes, oldp: Any, oldlenp: Any, _newp: Any, _newlen: int) -> int:
        seen.append(name)
        oldp._obj.tv_sec = 1797457143
        oldp._obj.tv_usec = 591175
        oldlenp._obj.value = outcome["size"]
        return int(outcome["rc"])

    class _FakeLibc:
        sysctlbyname = staticmethod(fake_sysctlbyname)

    monkeypatch.setattr(vpn_probes.ctypes, "CDLL", lambda _name: _FakeLibc())
    assert _REAL_READ_SYSCTL_TIMEVAL(b"kern.waketime") == (1797457143, 591175)
    assert seen == [b"kern.waketime"]
    outcome["rc"] = -1  # e.g. ENOENT: no such sysctl on this kernel
    assert _REAL_READ_SYSCTL_TIMEVAL(b"kern.waketime") is None
    outcome.update(rc=0, size=8)  # a different struct layout than the verified one
    assert _REAL_READ_SYSCTL_TIMEVAL(b"kern.waketime") is None

    def no_libc(_name: Any) -> Any:
        raise OSError("dlopen failed")

    monkeypatch.setattr(vpn_probes.ctypes, "CDLL", no_libc)
    assert _REAL_READ_SYSCTL_TIMEVAL(b"kern.waketime") is None


# ---------------------------------------------------------------------------
# Sign-in nobody is attending (incident 2026-12-17): one cancel and one normal
# reconnect before a person is asked for
# ---------------------------------------------------------------------------

# The incident's own instants in UTC (EST + 5h), from the incident record:
# the supervisor's first poll of the dropped tunnel, the native-stall trip that
# held its alert, AWS VPN Client's own sign-in (the adapter reported exactly
# this attempt time), the first poll after the 180s cycle grace (the attempt
# was 14s old) and the next two polls on the supervisor's ~35s cadence. HID
# idle read 23,595s at 07:41:59 EST, and the Mac had not slept since the day
# before (kern.waketime 2026-12-16 16:39:03 EST, the same stamp as above).
_HELD_FIRST_POLL = dt.datetime(2026, 12, 17, 12, 34, 23, tzinfo=dt.UTC)
_HELD_TRIP = dt.datetime(2026, 12, 17, 12, 36, 42, tzinfo=dt.UTC)
_HELD_SIGNIN_BEGAN = "2026-12-17T07:39:55-05:00"
_HELD_BEGAN = dt.datetime(2026, 12, 17, 12, 39, 55, tzinfo=dt.UTC)
_HELD_FIRST_SIGHT = dt.datetime(2026, 12, 17, 12, 40, 9, tzinfo=dt.UTC)
_HELD_DECISION = dt.datetime(2026, 12, 17, 12, 40, 44, tzinfo=dt.UTC)
_HELD_RETRY = dt.datetime(2026, 12, 17, 12, 41, 19, tzinfo=dt.UTC)
_HELD_LAST_INPUT = dt.datetime(2026, 12, 17, 12, 41, 59, tzinfo=dt.UTC) - dt.timedelta(
    seconds=23595
)
_UNATTENDED_DETAIL = (
    "Cancelled WaitingForIdentity that nobody was attending; retrying automatically"
)
_HELD_CANCEL_EVENT = (
    "WaitingForIdentity with no keyboard or mouse input since before it began "
    "(began=2026-12-17T07:39:55-05:00 last_input=2026-12-17T06:08:44+00:00)"
)
_MANUAL_REASON = "AWS VPN Client recovery stalled; reconnect manually in AWS VPN Client"


class _HeldSigninRig(_SleptSigninRig):
    """The 2026-12-17 incident: a held native-stall breaker meets a client-started sign-in.

    Starts at the supervisor's first poll with the first profile in
    ``Reconnecting``. ``cancel_guard_reads`` are one-shot statuses the
    adapter's own pre-cancel read returns instead of the live status (the
    sign-in moved on); like the real adapter it then refuses the cancel.
    ``connect_lands_in`` overrides where a requested connect ends up.
    """

    def __init__(self, tmp_path: Path, **kwargs: Any) -> None:
        kwargs.setdefault("last_input", _HELD_LAST_INPUT)
        kwargs.setdefault("signin_s", 4.2)
        super().__init__(tmp_path, began=None, **kwargs)
        self.now = _HELD_FIRST_POLL
        self.status[self.profiles[0]] = "Reconnecting"
        self.stall_cycle_calls: list[str] = []
        self.refused_cancels: list[str] = []
        self.cancel_guard_reads: list[str] = []
        self.connect_lands_in: str | None = None

    # -- the fake vendor ---------------------------------------------------

    def disconnect_stalled_native_recovery(self, profile_name: str) -> dict[str, Any]:
        # Its presence lets the supervisor hold the stall alert at the trip.
        self.stall_cycle_calls.append(profile_name)
        live = self.status[profile_name]
        if live not in ("Connecting", "Reconnecting"):
            return {"ok": False, "error_code": "not_native_recovery", "status": live}
        self.status[profile_name] = "NotConnected"
        return {"ok": True}

    def cancel_waiting_for_identity(self, profile_name: str) -> dict[str, Any]:
        live = (
            self.cancel_guard_reads.pop(0) if self.cancel_guard_reads else self.status[profile_name]
        )
        if live != "WaitingForIdentity":
            self.status[profile_name] = live
            self.refused_cancels.append(live)
            return {"ok": False, "error_code": "not_waiting_for_identity", "status": live}
        return super().cancel_waiting_for_identity(profile_name)

    def request_connect(self, profile_name: str) -> dict[str, Any]:
        res = super().request_connect(profile_name)
        if res.get("ok") and self.connect_lands_in is not None:
            self.status[profile_name] = self.connect_lands_in
            self._done_at.pop(profile_name, None)
        return res

    # -- helpers -----------------------------------------------------------

    def poll_at(self, when: dt.datetime, **overrides: Any) -> vpn_coordinator.ProbeReport:
        delta = (when - self.now).total_seconds()
        assert delta >= 0, "polls only move forward"
        self.advance(delta)
        return self.ensure(**overrides)

    def trip(self) -> None:
        """Poll on the supervisor's cadence until the stall trips with its alert held."""
        for second in (0, 35, 69, 104):
            rep = self.poll_at(_HELD_FIRST_POLL + dt.timedelta(seconds=second))
            assert rep.verdict == "recovering", second
        rep = self.poll_at(_HELD_TRIP)
        assert (rep.verdict, rep.detail) == ("needs_person", _PENDING_REASON)
        # The 180s cycle grace is due from 12:39:42; these polls only wait.
        for second in (34, 69, 104, 138, 173):
            rep = self.poll_at(_HELD_TRIP + dt.timedelta(seconds=second))
            assert rep.detail == _PENDING_REASON, second
        assert self.alerts == [] and self.stall_cycle_calls == []
        assert self.pstate()["native_stall_alert_pending"] == self.pstate()["breaker_episode"]

    def client_starts_signin(self, began: str | None = _HELD_SIGNIN_BEGAN) -> None:
        """AWS VPN Client gives up reconnecting and starts a fresh sign-in by itself."""
        self.advance((_HELD_BEGAN - self.now).total_seconds())
        self.status[self.profiles[0]] = "WaitingForIdentity"
        self.updated_at[self.profiles[0]] = began

    def kinds(self) -> list[str]:
        return [event["kind"] for event in self.coord.store.load()["events"]]


def _held_incident(tmp_path: Path, **kwargs: Any) -> _HeldSigninRig:
    """The incident up to the instant the client's own sign-in appears."""
    began = kwargs.pop("began", _HELD_SIGNIN_BEGAN)
    rig = _HeldSigninRig(tmp_path, **kwargs)
    rig.trip()
    rig.client_starts_signin(began)
    return rig


def _assert_held_signin_handed_to_a_person(rig: _HeldSigninRig, rep: Any) -> None:
    """The pre-existing outcome: identity breaker, the held alert released once, no cancel."""
    assert rep.verdict == "needs_person" and rep.vendor_status == "WaitingForIdentity"
    assert rep.detail == _MANUAL_REASON
    assert rig.pstate()["breaker_cause"] == "identity"
    assert "native_stall_alert_pending" not in rig.pstate()
    assert rig.alerts == [_SLEPT_ALERT]
    assert rig.cancel_calls == [] and rig.refused_cancels == []
    assert rig.connect_calls == [] and rig.stall_cycle_calls == []
    assert rig.events("stale_identity_cancelled") == []
    assert rig.events("breaker_alerted") == [_MANUAL_REASON]


def test_unattended_signin_incident_replay_cancels_once_and_reconnects_without_alert(
    tmp_path: Path,
) -> None:
    rig = _held_incident(tmp_path)

    # 07:40:09 EST, the poll that alerted in the incident. The sign-in is 14s
    # old: still inside its auth timeout, so nothing is decided and nobody is
    # told to reconnect manually.
    first = rig.poll_at(_HELD_FIRST_SIGHT)
    assert rig.alerts == []
    assert (first.verdict, first.vendor_status) == ("needs_person", "WaitingForIdentity")
    assert first.detail == _PENDING_REASON and "manually" not in first.detail
    assert vpn_service._log_state_key(first) == (
        "needs_person",
        "WaitingForIdentity",
        "native_stall_cycle_pending",
    )
    held = rig.pstate()
    assert held["breaker_cause"] == "native_timeout"
    assert held["native_stall_alert_pending"] == held["breaker_episode"]
    assert rig.cancel_calls == [] and rig.stall_cycle_calls == []
    # `lop vpn status` while the decision is pending: truthful and read-only.
    before = rig.coord.store.load()
    status = rig.coord.probe(ProfileRequirement(name="Pergamon", profile_name="Pergamon"))
    assert (status.verdict, status.detail) == ("needs_person", _PENDING_REASON)
    assert rig.coord.store.load() == before

    # Next poll: 49s old, past the 35s auth timeout, and no input since long
    # before it began. One cancel; the breaker is released without an alert.
    second = rig.poll_at(_HELD_DECISION)
    assert (second.verdict, second.vendor_status) == ("disconnected", "NotConnected")
    assert second.breaker_open is False
    assert second.detail == _UNATTENDED_DETAIL
    assert second.detail == vpn_coordinator._CANCELLED_UNATTENDED_IDENTITY_DETAIL
    assert vpn_service._log_state_key(second) == (
        "disconnected",
        "NotConnected",
        "cancelled_unattended_identity",
    )
    assert rig.cancel_calls == ["Pergamon"] and rig.connect_calls == []
    assert rig.alerts == []
    assert rig.events("stale_identity_cancelled") == [f"Cancelled {_HELD_CANCEL_EVENT}"]
    spent = rig.pstate()
    assert spent["stale_identity_retry_used"] is True
    assert spent["native_stall_cycled_episode"] == held["breaker_episode"]
    assert "native_stall_alert_pending" not in spent

    # Next poll: keep-alive's own connect signs in with no person (4.2s).
    third = rig.poll_at(_HELD_RETRY)
    assert third.verdict == "connected_unverified" and third.vendor_status == "Connected"
    assert rig.connect_calls == ["Pergamon"]
    assert rig.cancel_calls == ["Pergamon"]
    assert rig.stall_cycle_calls == [] and rig.slot_violations == []
    assert rig.alerts == []
    assert rig.kinds() == [
        "breaker_tripped",
        "stale_identity_cancelled",
        "breaker_cleared",
        "connect_requested",
        "connect_succeeded",
    ]
    # Connected ends the incident: nothing of it is left for the next one.
    cleared = rig.pstate()
    assert cleared["breaker_open"] is False
    for key in (
        "breaker_episode",
        "breaker_cause",
        "native_stall_alert_pending",
        "native_stall_cycled_episode",
        "stale_identity_retry_used",
        "identity_breaker_since",
    ):
        assert key not in cleared, key


def test_held_signin_with_recent_input_is_handed_to_a_person_and_keeps_the_180s_rule(
    tmp_path: Path,
) -> None:
    # Input 5s ago at every read: someone is at the Mac and may be signing in.
    rig = _held_incident(tmp_path, last_input=None, idle=5.0)
    first = rig.poll_at(_HELD_FIRST_SIGHT)
    assert first.detail == _PENDING_REASON and rig.alerts == []

    _assert_held_signin_handed_to_a_person(rig, rig.poll_at(_HELD_DECISION))
    assert rig.pstate()["identity_breaker_since"] == _HELD_DECISION.isoformat()

    # The existing 180s stale-identity rule is untouched: nothing before it,
    # then one cancel that frees the sign-in slot and leaves the breaker open.
    for second in (35, 69, 104, 138, 179):
        rep = rig.poll_at(_HELD_DECISION + dt.timedelta(seconds=second))
        assert rep.verdict == "needs_person" and rig.cancel_calls == [], second
    rep = rig.poll_at(_HELD_DECISION + dt.timedelta(seconds=180))
    assert rig.cancel_calls == ["Pergamon"]
    assert rep.verdict == "needs_person" and rig.pstate()["breaker_open"] is True
    assert rig.connect_calls == [] and rig.stall_cycle_calls == []
    assert rig.alerts == [_SLEPT_ALERT]


@pytest.mark.parametrize(
    ("quiet_before_s", "unattended"),
    [
        pytest.param(20.0, False, id="clicked-connect-then-approving-on-a-phone"),
        pytest.param(59.0, False, id="one-second-short-of-the-lead"),
        pytest.param(60.0, True, id="exactly-the-lead"),
        pytest.param(3600.0, True, id="an-hour"),
    ],
)
def test_held_signin_is_unattended_only_if_input_stopped_60s_before_it_began(
    tmp_path: Path, quiet_before_s: float, unattended: bool
) -> None:
    rig = _held_incident(tmp_path)
    # The last input came this long before the sign-in began; none since.
    rig.last_input = _HELD_BEGAN - dt.timedelta(seconds=quiet_before_s)
    assert rig.poll_at(_HELD_FIRST_SIGHT).detail == _PENDING_REASON
    assert rig.alerts == [] and rig.cancel_calls == []
    rep = rig.poll_at(_HELD_DECISION)
    if unattended:
        assert rep.detail == _UNATTENDED_DETAIL
        assert rig.cancel_calls == ["Pergamon"] and rig.alerts == []
    else:
        _assert_held_signin_handed_to_a_person(rig, rep)


@pytest.mark.parametrize(
    "idle",
    [
        pytest.param(None, id="idle-unreadable"),
        pytest.param(float("nan"), id="idle-nan"),
        pytest.param(float("inf"), id="idle-infinite"),
        pytest.param(-1.0, id="idle-negative"),
        pytest.param(True, id="idle-bool"),
        pytest.param("23595", id="idle-not-a-number"),
    ],
)
def test_held_signin_unusable_idle_reading_fails_closed(tmp_path: Path, idle: Any) -> None:
    rig = _held_incident(tmp_path, last_input=None, idle=idle)
    assert rig.poll_at(_HELD_FIRST_SIGHT).detail == _PENDING_REASON
    assert rig.alerts == []
    _assert_held_signin_handed_to_a_person(rig, rig.poll_at(_HELD_DECISION))


@pytest.mark.parametrize(
    "began",
    [
        pytest.param(None, id="attempt-has-no-updated-at"),
        pytest.param("not-a-timestamp", id="attempt-time-unparseable"),
        pytest.param("2026-12-17T07:39:55", id="attempt-time-has-no-utc-offset"),
        pytest.param(
            (_HELD_FIRST_SIGHT + dt.timedelta(hours=1)).isoformat(),
            id="attempt-time-in-the-future",
        ),
    ],
)
def test_held_signin_unusable_attempt_time_fails_closed_at_first_sight(
    tmp_path: Path, began: str | None
) -> None:
    # Nothing to measure the auth timeout from, and no evidence possible: the
    # nobody-at-the-Mac incident is handed to a person at once, as before.
    rig = _held_incident(tmp_path, began=began)
    _assert_held_signin_handed_to_a_person(rig, rig.poll_at(_HELD_FIRST_SIGHT))


def test_held_signin_that_completes_inside_its_auth_timeout_never_alerts(tmp_path: Path) -> None:
    # Half of the client-started sign-ins complete by themselves (within 10s).
    # A poll that lands inside one used to alert; with someone at the Mac too.
    rig = _held_incident(tmp_path, last_input=None, idle=5.0)
    assert rig.poll_at(_HELD_FIRST_SIGHT).detail == _PENDING_REASON
    rig.status["Pergamon"] = "Connected"
    rep = rig.poll_at(_HELD_DECISION)
    assert rep.verdict == "connected_unverified" and rep.breaker_open is False
    assert rig.alerts == [] and rig.cancel_calls == [] and rig.connect_calls == []
    assert rig.kinds() == ["breaker_tripped", "breaker_cleared"]


def test_held_signin_older_than_the_last_wake_is_cancelled_on_the_wake_evidence(
    tmp_path: Path,
) -> None:
    # Someone touched the Mac a moment ago (no idle evidence), but it slept
    # and woke after the sign-in began: the existing wake rule, on this path.
    rig = _held_incident(tmp_path, last_input=None, idle=5.0)
    rig.poll_at(_HELD_FIRST_SIGHT)
    rig.woke = _HELD_BEGAN + dt.timedelta(seconds=20)
    rep = rig.poll_at(_HELD_DECISION)
    assert rep.detail == vpn_coordinator._CANCELLED_ASLEEP_IDENTITY_DETAIL
    assert rig.cancel_calls == ["Pergamon"] and rig.alerts == []
    assert rig.events("stale_identity_cancelled") == [
        "Cancelled WaitingForIdentity that began before the last system wake "
        "(began=2026-12-17T07:39:55-05:00 woke=2026-12-17T12:40:15+00:00)"
    ]


def test_unattended_signin_retry_that_times_out_alerts_once_and_is_never_repeated(
    tmp_path: Path,
) -> None:
    rig = _held_incident(tmp_path, signin_s=None)  # the IdP really needs a person
    rig.poll_at(_HELD_FIRST_SIGHT)
    assert rig.poll_at(_HELD_DECISION).detail == _UNATTENDED_DETAIL
    assert rig.alerts == []

    # Keep-alive's own sign-in waits its 35s and times out: breaker, one alert.
    rep = rig.poll_at(_HELD_RETRY)
    assert rep.verdict == "needs_person" and rep.breaker_open is True
    assert rig.pstate()["breaker_cause"] == "identity"
    assert rig.connect_calls == ["Pergamon"] and rig.cancel_calls == ["Pergamon"]
    assert rig.alerts == [_SLEPT_ALERT]
    assert len(rig.events("breaker_tripped")) == 2

    # Still nobody at the Mac, so the evidence holds again; the spent budget
    # does not. No second cancel-and-retry, no stall cycle, no second alert.
    for second in (70, 105, 139, 174, 209):
        rep = rig.poll_at(_HELD_RETRY + dt.timedelta(seconds=second))
        assert rep.verdict == "needs_person" and rig.cancel_calls == ["Pergamon"], second
    # The existing 180s rule then frees the sign-in slot; the breaker stays.
    rep = rig.poll_at(_HELD_RETRY + dt.timedelta(seconds=35 + 180))
    assert rig.cancel_calls == ["Pergamon", "Pergamon"]
    assert rep.verdict == "needs_person" and rig.pstate()["breaker_open"] is True
    assert rig.connect_calls == ["Pergamon"] and rig.stall_cycle_calls == []
    assert rig.alerts == [_SLEPT_ALERT]


def test_unattended_signin_retry_that_stalls_alerts_at_the_trip_and_is_never_cycled(
    tmp_path: Path,
) -> None:
    rig = _held_incident(tmp_path)
    rig.connect_lands_in = "Connecting"  # the reconnect wedges in native recovery
    rig.poll_at(_HELD_FIRST_SIGHT)
    assert rig.poll_at(_HELD_DECISION).detail == _UNATTENDED_DETAIL
    assert rig.poll_at(_HELD_RETRY).verdict == "recovering"
    assert rig.connect_calls == ["Pergamon"] and rig.alerts == []

    # The stall trips again 120s later. The incident's one automatic recovery
    # is spent, so this alert is not held ...
    rep = rig.poll_at(_HELD_RETRY + dt.timedelta(seconds=121))
    assert (rep.verdict, rep.detail) == ("needs_person", _MANUAL_REASON)
    assert rig.alerts == [_SLEPT_ALERT]
    assert "native_stall_alert_pending" not in rig.pstate()
    # ... and the connection is never cycled, however long it stays stuck.
    for second in (301, 331, 601, 901):
        assert rig.poll_at(_HELD_RETRY + dt.timedelta(seconds=second)).verdict == "needs_person"
    assert rig.stall_cycle_calls == [] and rig.cancel_calls == ["Pergamon"]
    assert rig.connect_calls == ["Pergamon"] and rig.alerts == [_SLEPT_ALERT]


def test_unattended_signin_recovery_is_once_per_incident_across_supervisor_restart(
    tmp_path: Path,
) -> None:
    rig = _held_incident(tmp_path, signin_s=None)
    rig.poll_at(_HELD_FIRST_SIGHT)
    assert rig.poll_at(_HELD_DECISION).detail == _UNATTENDED_DETAIL

    # The supervisor restarts, and before its reconnect the client starts yet
    # another sign-in by itself. Still nobody there: every condition for the
    # cancel holds once more, except the persisted markers.
    rig.restart()
    rig.status["Pergamon"] = "WaitingForIdentity"
    rig.updated_at["Pergamon"] = (rig.now + dt.timedelta(seconds=5)).isoformat()
    rig.advance(30.0)
    req = ProfileRequirement(name="Pergamon", profile_name="Pergamon")
    assert rig.coord._unattended_signin(rig, req) is not None  # type: ignore[arg-type]

    rep = rig.ensure()
    assert rep.verdict == "needs_person" and rep.breaker_open is True
    assert rig.cancel_calls == ["Pergamon"]  # no second cancel
    assert rig.connect_calls == [] and rig.stall_cycle_calls == []
    assert rig.alerts == [_SLEPT_ALERT]

    # reset-breaker ends the incident, as for every other retry marker.
    rig.coord.reset_breaker("Pergamon")
    assert "stale_identity_retry_used" not in rig.pstate()
    assert "native_stall_cycled_episode" not in rig.pstate()


def test_held_signin_after_the_incident_already_used_its_cancel_and_retry_is_not_cancelled(
    tmp_path: Path,
) -> None:
    rig = _held_incident(tmp_path)

    def _spent(data: dict[str, Any]) -> None:
        # As left by an earlier cancel-and-retry of this incident (orphan or
        # wake rule) whose reconnect then stalled into this breaker.
        data["profiles"]["Pergamon"]["stale_identity_retry_used"] = True

    rig.coord.store.update(_spent)
    assert rig.poll_at(_HELD_FIRST_SIGHT).detail == _PENDING_REASON
    _assert_held_signin_handed_to_a_person(rig, rig.poll_at(_HELD_DECISION))


def test_held_unattended_signin_failed_cancel_alerts_once_and_spends_the_recovery(
    tmp_path: Path,
) -> None:
    rig = _held_incident(
        tmp_path,
        cancel_result={
            "ok": False,
            "error_code": "cli_failed",
            "error": vpn_providers.INTERNAL_ERROR_MESSAGES["cli_failed"],
        },
    )
    rig.poll_at(_HELD_FIRST_SIGHT)
    rep = rig.poll_at(_HELD_DECISION)
    # The sign-in is still in flight, so nothing can be retried: a person is needed.
    assert rep.verdict == "needs_person" and rep.vendor_status == "WaitingForIdentity"
    assert rep.detail == vpn_coordinator._NATIVE_STALL_CYCLE_FAILED_REASON
    assert rig.cancel_calls == ["Pergamon"] and rig.connect_calls == []
    assert rig.alerts == [_SLEPT_ALERT]
    assert rig.events("stale_identity_cancelled") == [f"Failed to cancel {_HELD_CANCEL_EVENT}"]
    pstate = rig.pstate()
    assert pstate["breaker_cause"] == "identity"
    assert pstate["stale_identity_retry_used"] is True
    assert pstate["native_stall_cycled_episode"] == pstate["breaker_episode"]
    for second in (35, 69, 104):
        rep = rig.poll_at(_HELD_DECISION + dt.timedelta(seconds=second))
        assert rep.verdict == "needs_person"
    assert rig.cancel_calls == ["Pergamon"] and rig.stall_cycle_calls == []
    assert rig.connect_calls == [] and rig.alerts == [_SLEPT_ALERT]


@pytest.mark.parametrize("moved_to", ["Connected", "Connecting", "Reconnecting"])
@pytest.mark.parametrize("seen_by", ["coordinator-re-read", "adapter-guard"])
def test_held_unattended_signin_cancel_rereads_live_status_and_never_touches_other_states(
    tmp_path: Path, moved_to: str, seen_by: str
) -> None:
    rig = _held_incident(tmp_path)
    rig.poll_at(_HELD_FIRST_SIGHT)
    held_episode = rig.pstate()["breaker_episode"]
    if seen_by == "adapter-guard":
        # The sign-in ends between the coordinator's read and the adapter's own.
        rig.cancel_guard_reads = [moved_to]
    else:
        # It ends between the poll's first read and the decision's fresh read.
        reads = [0]
        plain_observe = rig.observe

        def observe_then_signin_ends(profile_name: str) -> dict[str, Any]:
            reads[0] += 1
            if reads[0] == 4:  # poll, cycle re-check, its follow-up, the decision
                rig.status[profile_name] = moved_to
            return plain_observe(profile_name)

        rig.observe = observe_then_signin_ends  # type: ignore[method-assign]
    rep = rig.poll_at(_HELD_DECISION)

    # No disconnect was sent for a tunnel that is connected or connecting, and
    # nothing of the incident's one recovery was spent on the attempt.
    assert rig.cancel_calls == []
    assert rig.refused_cancels == ([moved_to] if seen_by == "adapter-guard" else [])
    assert rig.status["Pergamon"] == moved_to
    assert rig.alerts == [] and rig.connect_calls == []
    assert rig.events("stale_identity_cancelled") == []
    pstate = rig.pstate()
    assert "stale_identity_retry_used" not in pstate
    assert "native_stall_cycled_episode" not in pstate
    if moved_to == "Connected":
        assert rep.verdict == "connected_unverified" and rep.breaker_open is False
    else:
        # Back in native recovery on the still-held incident: the stall cycle
        # remains available, exactly as if the sign-in had never appeared.
        assert (rep.verdict, rep.detail) == ("needs_person", _PENDING_REASON)
        assert pstate["native_stall_alert_pending"] == held_episode
        rig.observe = _SleptSigninRig.observe.__get__(rig)  # type: ignore[method-assign]
        rig.poll_at(_HELD_DECISION + dt.timedelta(seconds=35))
        assert rig.stall_cycle_calls == ["Pergamon"] and rig.alerts == []


def test_held_signin_unreadable_status_at_the_decision_is_not_a_reason_to_alert(
    tmp_path: Path,
) -> None:
    rig = _held_incident(tmp_path)
    rig.poll_at(_HELD_FIRST_SIGHT)
    reads = [0]
    plain_observe = rig.observe

    def observe_with_one_failed_read(profile_name: str) -> dict[str, Any]:
        reads[0] += 1
        if reads[0] == 4:  # the decision's fresh read
            return {"status": "Error", "error": "CLI timed out"}
        return plain_observe(profile_name)

    rig.observe = observe_with_one_failed_read  # type: ignore[method-assign]
    rep = rig.poll_at(_HELD_DECISION)
    assert (rep.verdict, rep.detail) == ("needs_person", _PENDING_REASON)
    assert rig.alerts == [] and rig.cancel_calls == []
    assert rig.pstate()["breaker_cause"] == "native_timeout"
    # The next poll reads it again and makes the decision.
    rep = rig.poll_at(_HELD_DECISION + dt.timedelta(seconds=35))
    assert rep.detail == _UNATTENDED_DETAIL
    assert rig.cancel_calls == ["Pergamon"] and rig.alerts == []


def test_held_unattended_signin_is_never_cancelled_while_paused(tmp_path: Path) -> None:
    rig = _held_incident(tmp_path)
    rig.poll_at(_HELD_FIRST_SIGHT)
    rig.coord.set_paused("Pergamon", True)
    for second in (0, 35, 69, 300):
        rep = rig.poll_at(_HELD_DECISION + dt.timedelta(seconds=second))
        assert rep.verdict == "paused", second
    assert rig.cancel_calls == [] and rig.connect_calls == [] and rig.stall_cycle_calls == []
    assert rig.status["Pergamon"] == "WaitingForIdentity"
    # A pause hands the held incident to the person, once (unchanged).
    assert rig.alerts == [_SLEPT_ALERT]


def test_held_unattended_signin_cancel_yields_to_a_pause_committed_during_the_evidence_read(
    tmp_path: Path,
) -> None:
    rig = _held_incident(tmp_path)
    rig.poll_at(_HELD_FIRST_SIGHT)

    def woke_while_operator_pauses() -> dt.datetime:
        # The evidence probes run after the decision's vendor read: a pause
        # that commits here must stop the cancel.
        rig.coord.set_paused("Pergamon", True)
        return _SLEPT_WOKE

    rig.coord.last_wake_fn = woke_while_operator_pauses
    rep = rig.poll_at(_HELD_DECISION)
    assert rep.verdict == "paused"
    assert rig.cancel_calls == [] and rig.refused_cancels == []
    assert rig.status["Pergamon"] == "WaitingForIdentity"
    assert "stale_identity_retry_used" not in rig.pstate()
    assert "native_stall_cycled_episode" not in rig.pstate()


@pytest.mark.parametrize("supervised", [True, False])
@pytest.mark.parametrize("force", [False, True])
def test_held_unattended_signin_is_never_cancelled_for_an_observe_only_profile(
    tmp_path: Path, supervised: bool, force: bool
) -> None:
    # The profile was switched to observe-only mid-incident. The supervisor
    # declines its recovery at the cycle check; a one-shot `lop vpn ensure`
    # declines it at the sign-in decision. Either way: no cancel, one alert.
    rig = _held_incident(tmp_path)
    rig.poll_at(_HELD_FIRST_SIGHT)
    if not supervised:
        rig.supervised = False
        rig.restart()
    rep = rig.poll_at(_HELD_DECISION, allow_auto_reconnect=False, force=force)
    assert rep.verdict == "needs_person" and rep.breaker_open is True
    assert rep.detail == _MANUAL_REASON
    assert rig.cancel_calls == [] and rig.connect_calls == []
    assert rig.status["Pergamon"] == "WaitingForIdentity"
    assert rig.alerts == [_SLEPT_ALERT]
    rig.poll_at(_HELD_DECISION + dt.timedelta(seconds=35), allow_auto_reconnect=False, force=force)
    assert rig.cancel_calls == [] and rig.alerts == [_SLEPT_ALERT]


def test_one_shot_ensure_gets_the_same_unattended_signin_rule_on_a_held_incident(
    tmp_path: Path,
) -> None:
    # `lop vpn ensure` while the supervisor holds the incident: the decision
    # needs no in-memory timer (the attempt time is the vendor's), so whichever
    # ensure runs at the timeout makes it, and the persisted markers keep it once.
    rig = _held_incident(tmp_path)
    rig.supervised = False
    rig.restart()
    assert rig.poll_at(_HELD_FIRST_SIGHT).detail == _PENDING_REASON
    assert rig.poll_at(_HELD_DECISION).detail == _UNATTENDED_DETAIL
    assert rig.cancel_calls == ["Pergamon"] and rig.alerts == []
    assert rig.poll_at(_HELD_RETRY).verdict == "connected_unverified"
    assert rig.connect_calls == ["Pergamon"] and rig.alerts == []


def test_held_unattended_signin_cancel_admits_sibling_in_the_same_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = ConfigManager(tmp_path)
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.profiles"], "Pergamon, Minerva Agents")
    settings_io.write_setting(cfg, settings_io.BY_KEY["vpn.enabled"], True)
    monkeypatch.setattr(vpn_service.signal, "signal", lambda *_: None)
    rig = _held_incident(tmp_path, profiles=("Pergamon", "Minerva Agents"), signin_s=8.0)

    def poll(when: dt.datetime) -> None:
        rig.advance((when - rig.now).total_seconds())
        assert (
            vpn_service.run_service(
                tmp_path, iterations=1, coordinator=rig.coord, sleep_fn=lambda _: None
            )
            == 0
        )

    # The sibling dropped too. While Pergamon's sign-in holds the single
    # sign-in slot, its connect can only wait.
    caplog.set_level(logging.INFO, logger=vpn_service.__name__)
    poll(_HELD_FIRST_SIGHT)
    assert rig.connect_calls == [] and rig.cancel_calls == []
    assert rig.status == {"Pergamon": "WaitingForIdentity", "Minerva Agents": "NotConnected"}

    # The decision poll cancels Pergamon's unattended sign-in, and the sibling
    # signs in (8s) in that same poll instead of waiting for the 180s rule.
    poll(_HELD_DECISION)
    assert rig.cancel_calls == ["Pergamon"]
    assert rig.connect_calls == ["Minerva Agents"]
    assert rig.status == {"Pergamon": "NotConnected", "Minerva Agents": "Connected"}

    # Next poll: Pergamon's one reconnect runs alone; the slot was never shared.
    poll(_HELD_RETRY)
    assert rig.connect_calls == ["Minerva Agents", "Pergamon"]
    assert rig.status == {"Pergamon": "Connected", "Minerva Agents": "Connected"}
    assert rig.cancel_calls == ["Pergamon"] and rig.slot_violations == []
    assert rig.alerts == []

    # The service log told the truth throughout: never "reconnect manually".
    pergamon = [
        record.getMessage() for record in caplog.records if "] Pergamon (" in record.getMessage()
    ]
    assert pergamon == [
        f"vpn [needs_person] Pergamon (WaitingForIdentity): {_PENDING_REASON}",
        f"vpn [disconnected] Pergamon (NotConnected): {_UNATTENDED_DETAIL}",
        f"vpn [connected_unverified] Pergamon (Connected): {_CONNECTED_DETAIL}",
    ]


# -- the same evidence for a sign-in found in flight with no breaker open ------


def _idle_only_rig(tmp_path: Path, **kwargs: Any) -> _SleptSigninRig:
    """A sign-in found in flight that began AFTER the last wake, on a Mac untouched for an hour."""
    began = _SLEPT_WOKE + dt.timedelta(seconds=10)
    kwargs.setdefault("last_input", began - dt.timedelta(hours=1))
    return _SleptSigninRig(tmp_path, began=began.isoformat(), **kwargs)


_IDLE_ONLY_CANCEL_EVENT = (
    "WaitingForIdentity with no keyboard or mouse input since before it began "
    "(began=2026-12-16T21:39:13.591175+00:00 last_input=2026-12-16T20:39:13+00:00)"
)


@pytest.mark.parametrize("woke", [_SLEPT_WOKE, None], ids=["awake-since-it-began", "no-wake-time"])
def test_unattended_adopted_signin_cancels_once_and_reconnects_without_alert(
    tmp_path: Path, woke: Any
) -> None:
    # No breaker is open and the wake rule does not apply (the sign-in began
    # after the last wake, or the wake time is unknown): idle evidence alone.
    rig = _idle_only_rig(tmp_path, woke=woke)
    first = rig.ensure()
    assert (first.verdict, first.vendor_status) == ("disconnected", "NotConnected")
    assert first.breaker_open is False
    assert first.detail == _UNATTENDED_DETAIL
    assert rig.mono == 1035.0  # the whole auth timeout was given first
    assert rig.cancel_calls == ["Pergamon"] and rig.connect_calls == []
    assert rig.alerts == []
    assert rig.pstate()["stale_identity_retry_used"] is True
    assert rig.events("breaker_tripped") == []
    assert rig.events("stale_identity_cancelled") == [f"Cancelled {_IDLE_ONLY_CANCEL_EVENT}"]

    rig.advance(30.0)
    second = rig.ensure()
    assert second.verdict == "connected_unverified"
    assert rig.connect_calls == ["Pergamon"] and rig.cancel_calls == ["Pergamon"]
    assert rig.slot_violations == [] and rig.alerts == []
    assert rig.events("connect_succeeded") == ["verdict=connected_unverified"]
    assert "stale_identity_retry_used" not in rig.pstate()


def test_unattended_adopted_signin_retry_that_times_out_trips_breaker_with_one_alert(
    tmp_path: Path,
) -> None:
    rig = _idle_only_rig(tmp_path, signin_s=None)
    assert rig.ensure().detail == _UNATTENDED_DETAIL
    rig.advance(30.0)
    rep = rig.ensure()
    assert rep.verdict == "needs_person" and rep.breaker_open is True
    assert rig.connect_calls == ["Pergamon"] and rig.cancel_calls == ["Pergamon"]
    assert rig.alerts == [_SLEPT_ALERT]
    rig.advance(30.0)
    assert rig.ensure().verdict == "needs_person"
    assert rig.cancel_calls == ["Pergamon"] and rig.alerts == [_SLEPT_ALERT]


@pytest.mark.parametrize(
    "rig_kwargs",
    [
        pytest.param({"last_input": None, "idle": 5.0}, id="input-5s-ago"),
        pytest.param(
            {"last_input": _SLEPT_WOKE + dt.timedelta(seconds=10 - 20)},
            id="clicked-connect-then-approving-on-a-phone",
        ),
        pytest.param({"last_input": None, "idle": None}, id="idle-unreadable"),
        pytest.param({"last_input": None, "idle": float("nan")}, id="idle-nan"),
        pytest.param({"last_input": None, "idle": -3600.0}, id="idle-negative"),
    ],
)
def test_adopted_signin_that_is_not_provably_unattended_keeps_breaker_at_cutoff(
    tmp_path: Path, rig_kwargs: dict[str, Any]
) -> None:
    _assert_identity_breaker_at_first_cutoff(_idle_only_rig(tmp_path, **rig_kwargs))


@pytest.mark.parametrize(
    "began",
    [
        pytest.param(None, id="attempt-has-no-updated-at"),
        pytest.param("not-a-timestamp", id="attempt-time-unparseable"),
        pytest.param("2026-12-16T16:39:13", id="attempt-time-has-no-utc-offset"),
        pytest.param(
            (_SLEPT_FIRST_POLL + dt.timedelta(hours=1)).isoformat(),
            id="attempt-time-in-the-future",
        ),
    ],
)
def test_adopted_signin_without_a_usable_attempt_time_keeps_breaker_at_cutoff(
    tmp_path: Path, began: str | None
) -> None:
    rig = _SleptSigninRig(
        tmp_path, began=began, woke=None, last_input=_SLEPT_WOKE - dt.timedelta(hours=1)
    )
    _assert_identity_breaker_at_first_cutoff(rig)


@pytest.mark.parametrize("unattended", [True, False])
def test_signin_first_seen_by_the_locked_connect_check_gets_the_same_rule(
    tmp_path: Path, unattended: bool
) -> None:
    # The second adopted site: the poll's read shows NotConnected, and AWS VPN
    # Client starts its own sign-in before the locked pre-connect re-check.
    rig = _SleptSigninRig(
        tmp_path,
        woke=None,
        last_input=_SLEPT_FIRST_POLL - dt.timedelta(hours=1) if unattended else None,
    )
    rig.status["Pergamon"] = "NotConnected"
    rig.updated_at.clear()
    reads = [0]
    plain_observe = rig.observe

    def observe_then_client_signs_in(profile_name: str) -> dict[str, Any]:
        reads[0] += 1
        if reads[0] == 2:
            rig.status[profile_name] = "WaitingForIdentity"
            rig.updated_at[profile_name] = rig.now.isoformat()
        return plain_observe(profile_name)

    rig.observe = observe_then_client_signs_in  # type: ignore[method-assign]
    rep = rig.ensure()
    assert reads[0] >= 2
    assert rig.connect_calls == []  # this call requested nothing
    assert rig.events("connect_requested") == []
    assert rig.mono == 1035.0
    if not unattended:
        assert rep.verdict == "needs_person" and rep.breaker_open is True
        assert rig.cancel_calls == [] and rig.alerts == [_SLEPT_ALERT]
        return
    assert (rep.verdict, rep.detail) == ("disconnected", _UNATTENDED_DETAIL)
    assert rig.cancel_calls == ["Pergamon"] and rig.alerts == []
    assert rig.events("stale_identity_cancelled") == [
        "Cancelled WaitingForIdentity with no keyboard or mouse input since before it began "
        "(began=2026-12-16T21:39:20+00:00 last_input=2026-12-16T20:39:20+00:00)"
    ]
    rig.advance(30.0)
    assert rig.ensure().verdict == "connected_unverified"
    assert rig.connect_calls == ["Pergamon"] and rig.cancel_calls == ["Pergamon"]
    assert rig.alerts == [] and rig.slot_violations == []


@pytest.mark.parametrize("force", [False, True])
def test_unattended_adopted_signin_is_never_cancelled_for_an_observe_only_profile(
    tmp_path: Path, force: bool
) -> None:
    rig = _idle_only_rig(tmp_path)
    rep = rig.ensure(allow_auto_reconnect=False, force=force)
    assert rep.breaker_open is True
    assert rig.cancel_calls == [] and rig.connect_calls == []
    assert rig.status["Pergamon"] == "WaitingForIdentity"
    assert rig.alerts == [_SLEPT_ALERT]


def test_unattended_adopted_signin_is_never_cancelled_while_paused(tmp_path: Path) -> None:
    rig = _idle_only_rig(tmp_path)
    rig.coord.set_paused("Pergamon", True)
    assert rig.ensure().verdict == "paused"
    assert rig.mono == 1000.0  # no auth wait either
    assert rig.cancel_calls == [] and rig.alerts == []
    assert rig.status["Pergamon"] == "WaitingForIdentity"


def test_signin_this_ensure_requested_is_never_cancelled_as_unattended(tmp_path: Path) -> None:
    # Keep-alive's own request, on a Mac untouched for an hour: the rule is only
    # for a sign-in this ensure() call did not request.
    rig = _SleptSigninRig(
        tmp_path, signin_s=None, woke=None, last_input=_SLEPT_FIRST_POLL - dt.timedelta(hours=1)
    )
    rig.status["Pergamon"] = "NotConnected"
    rig.updated_at.clear()
    rep = rig.ensure()
    assert rig.connect_calls == ["Pergamon"]
    assert rep.verdict == "needs_person" and rep.breaker_open is True
    assert rig.cancel_calls == [] and rig.alerts == [_SLEPT_ALERT]


@pytest.mark.parametrize("moved_to", ["Connected", "Connecting", "Reconnecting"])
def test_unattended_adopted_signin_evidence_read_rechecks_the_live_status(
    tmp_path: Path, moved_to: str
) -> None:
    # The sign-in ends between the cutoff's read and the evidence read, which
    # still carries the old attempt time: no evidence, so no cancel is tried.
    rig = _idle_only_rig(tmp_path)
    plain_observe = rig.observe
    at_cutoff = [0]

    def observe_then_signin_ends(profile_name: str) -> dict[str, Any]:
        if rig.mono >= 1035.0:
            at_cutoff[0] += 1
            if at_cutoff[0] == 2:  # 1: the cutoff's own read, 2: the evidence read
                rig.status[profile_name] = moved_to
        return plain_observe(profile_name)

    rig.observe = observe_then_signin_ends  # type: ignore[method-assign]
    rig.ensure()
    assert at_cutoff[0] >= 2
    assert rig.cancel_calls == []
    assert rig.status["Pergamon"] == moved_to
    assert rig.events("stale_identity_cancelled") == []
    assert "stale_identity_retry_used" not in rig.pstate()


def test_unattended_evidence_reads_idle_before_the_clock(tmp_path: Path) -> None:
    # Input that lands between the two reads must count: the last-input instant
    # computed from an older idle reading and a newer clock can only err later.
    rig = _idle_only_rig(tmp_path)
    order: list[str] = []
    coord = rig.coord
    idle_fn, now_fn = coord.idle_fn, coord.now_fn
    coord.idle_fn = lambda: order.append("idle") or idle_fn()  # type: ignore[func-returns-value]
    coord.now_fn = lambda: order.append("now") or now_fn()  # type: ignore[func-returns-value]
    began = dt.datetime.fromisoformat(str(rig.updated_at["Pergamon"]))
    assert coord._unattended_evidence(began) is not None
    assert order == ["idle", "now"]
