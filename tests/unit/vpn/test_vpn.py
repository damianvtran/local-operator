"""Unit tests for productized ``lop vpn`` (settings, probes, coordinator, service, CLI)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import plistlib
import subprocess
from pathlib import Path
from typing import Any

import pytest

from local_operator import launchd, procname, settings_io, supervisors
from local_operator.config import ConfigManager
from local_operator.notifications.store import VPN_SESSION_ID, NotificationStore
from local_operator.vpn import arguments as vpn_arguments
from local_operator.vpn import cli as vpn_cli
from local_operator.vpn import install as vpn_install
from local_operator.vpn import probes as vpn_probes
from local_operator.vpn import providers as vpn_providers
from local_operator.vpn import service as vpn_service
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


class FakeAdapter:
    """Scriptable VPN provider adapter for deterministic coordinator tests."""

    provider_name = "aws-vpn-client"

    def __init__(
        self,
        statuses: list[dict[str, Any]],
        *,
        connect_result: dict[str, Any] | None = None,
    ) -> None:
        self._statuses = list(statuses)
        self._connect_result = connect_result or {"ok": True, "status": "WaitingForIdentity"}
        self.observe_calls: list[str] = []
        self.connect_calls: list[str] = []

    def observe(self, profile_name: str) -> dict[str, Any]:
        self.observe_calls.append(profile_name)
        if len(self._statuses) > 1:
            return self._statuses.pop(0)
        return self._statuses[0]

    def request_connect(self, profile_name: str) -> dict[str, Any]:
        self.connect_calls.append(profile_name)
        return dict(self._connect_result)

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
    assert settings.defer_while_active_s == DEFAULT_VPN_DEFER_WHILE_ACTIVE_S == 20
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
                stdout=json.dumps(
                    [{"profile-name": "Corp Prod"}, {"profile-name": "Eng Staging"}]
                ),
                stderr="",
            )
        if cmd == "list-connections":
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout=json.dumps([{"profile-name": "Corp Prod", "connection-status": "Connected"}]),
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
    adapter = FakeAdapter(
        [{"status": "Connected", "updated_at": "2026-11-30T10:00:00+00:00"}]
    )
    coord = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": adapter},
        notify_fn=lambda *_: True,
        routes_fn=lambda: [("10.100/16", "utun5")],
        resolvers_fn=lambda: ["10.200.0.2"],  # Staging primary shadows Corp Prod's 10.100.0.2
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


def test_coordinator_breaker_persistence_single_alert_and_autoclear(tmp_path: Path) -> None:
    clock = [0.0]

    def advance(s: float) -> None:
        clock[0] += s

    alerts: list[tuple[str, str, str]] = []
    req = _make_req()

    # Auth times out while screen is locked -> trips breaker & alerts once.
    failing_adapter = FakeAdapter([{"status": "NotConnected"}, {"status": "WaitingForIdentity"}])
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

    # Fresh coordinator instance (simulates daemon restart): breaker persists, no repeat alert.
    restart_adapter = FakeAdapter([{"status": "NotConnected"}])
    coord_after_restart = VpnCoordinator(
        store=StateStore(tmp_path),
        adapters={"aws-vpn-client": restart_adapter},
        notify_fn=lambda t, b, k: alerts.append((t, b, k)) or True,
        idle_fn=lambda: 120.0,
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


def test_service_retires_cleanly_when_disabled_and_manages_caffeinate(tmp_path: Path) -> None:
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

    assert vpn_cli.main(_parse_vpn_args(["resume", "corp-prod", "--json"]), config_dir=tmp_path) == 0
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
