"""Exercise the VPN startup boundary, not just the subcommand handler."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator import cli
from local_operator.config import read_config_values
from local_operator.vpn import cli as vpn_cli
from local_operator.vpn.settings import (
    ProfileMetadata,
    VpnSettings,
    load_profile_metadata,
)


@pytest.fixture
def vpn_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "custom-store"
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.chdir(tmp_path)
    return root


def _run_vpn(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # Use a new process per command: the first CLI invocation's config and
    # locale caches cannot hide a write on the next invocation.
    return subprocess.run(
        [sys.executable, "-m", "local_operator.cli", "vpn", *args, "--json"],
        cwd=root.parent,
        env={
            "HOME": str(root.parent / "home"),
            "LOCAL_OPERATOR_CONFIG_DIR": str(root),
            "TMPDIR": str(root.parent),
            "PATH": os.defpath,
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _snapshot(root: Path) -> dict[Path, tuple[bytes, int] | None]:
    # Include dirs, config/inventory sidecars and timestamps, not just the
    # parsed VPN settings: no-op commands must not reserialize the store.
    return {
        item.relative_to(root): (
            (item.read_bytes(), item.stat().st_mtime_ns) if item.is_file() else None
        )
        for item in root.rglob("*")
    }


def test_rejected_vpn_enable_preserves_legacy_config(vpn_root: Path) -> None:
    legacy = b"values:\n  language: fr\n  session:\n    reap_unused: true\n"
    (vpn_root / "config.yml").write_bytes(legacy)
    before = _snapshot(vpn_root.parent)

    invalid = _run_vpn(vpn_root, "enable", "Synthetic VPN", "--dns", "not-an-ip", "--no-start")
    assert invalid.returncode == 2, invalid
    assert json.loads(invalid.stdout) == {
        "ok": False,
        "error": "Invalid --dns IP address 'not-an-ip'.",
    }
    assert _snapshot(vpn_root.parent) == before

    missing = _run_vpn(vpn_root, "enable", " , , ", "--no-start")
    assert missing.returncode == 2, missing
    assert "No VPN profiles specified" in json.loads(missing.stdout)["error"]
    assert _snapshot(vpn_root.parent) == before

    # A legitimate config write still runs the startup seam, before enabling.
    valid = _run_vpn(vpn_root, "enable", "Synthetic VPN", "--no-start")
    assert valid.returncode == 0, valid
    assert json.loads(valid.stdout)["service"]["code"] == "skipped"
    assert VpnSettings.from_config_dir(vpn_root).is_active()
    backups = list(vpn_root.glob("config.yml.pre-cleanup-migration.*"))
    assert [backup.read_bytes() for backup in backups] == [legacy]
    values = read_config_values(vpn_root)
    assert values is not None and values["session"]["reap_unused"] is False


def test_rejected_vpn_enable_after_no_start_changes_nothing(vpn_root: Path) -> None:
    valid = _run_vpn(vpn_root, "enable", "Synthetic VPN", "--dns", "192.0.2.53", "--no-start")
    assert valid.returncode == 0, valid
    expected = {
        "ok": True,
        "enabled": True,
        "profiles": ["Synthetic VPN"],
        "service": {"code": "skipped", "detail": "--no-start requested"},
    }
    assert json.loads(valid.stdout) == expected
    settings = VpnSettings.from_config_dir(vpn_root)
    assert settings.is_active() and settings.profile_list() == ("Synthetic VPN",)
    assert load_profile_metadata(vpn_root) == {
        "Synthetic VPN": ProfileMetadata(expected_dns_server="192.0.2.53")
    }
    assert not (vpn_root / "vpn" / "state.json").exists()
    assert not (vpn_root.parent / "home" / "Library" / "LaunchAgents").exists()
    before = _snapshot(vpn_root.parent)

    invalid = _run_vpn(vpn_root, "enable", "Other VPN", "--dns", "not-an-ip", "--no-start")
    assert invalid.returncode == 2, invalid
    assert json.loads(invalid.stdout)["ok"] is False
    assert _snapshot(vpn_root.parent) == before


def test_vpn_inspection_and_foreground_serve_skip_startup_writes(
    vpn_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (vpn_root / "config.yml").write_text(
        "values:\n  language: en\n  session:\n    reap_unused: true\n  vpn:\n    enabled: true\n",
        encoding="utf-8",
    )
    state_dir = vpn_root / "vpn"
    state_dir.mkdir()
    (state_dir / "state.json").write_text('{"profiles": {}, "events": []}', encoding="utf-8")
    before = _snapshot(vpn_root.parent)

    # No host VPN/daemon contact. Leave actual CLI parsing, dispatch and config
    # reads alone, replacing only OS posture/discovery and the service loop.
    monkeypatch.setattr(
        vpn_cli,
        "_host_posture",
        lambda _: {
            "aws_vpn_client_version": None,
            "aws_client_upgrade_recommended": False,
            "hid_idle_s": None,
            "screen_locked": None,
            "scutil_primary_resolvers": [],
            "service_state": "isolated",
        },
    )
    monkeypatch.setattr(vpn_cli, "get_aws_client_version", lambda: None)
    monkeypatch.setattr(vpn_cli.AwsVpnClientAdapter, "discover_profiles", lambda _: [])
    monkeypatch.setattr(vpn_cli.AwsVpnClientAdapter, "is_installed", lambda _: False)
    monkeypatch.setattr(vpn_cli.TailscaleAdapter, "discover_profiles", lambda _: [])

    for verb in ("status", "doctor", "discover"):
        monkeypatch.setattr(sys, "argv", ["lop", "vpn", verb, "--json"])
        assert cli.main() == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["enabled"] is True and payload["profiles"] == []
        assert _snapshot(vpn_root.parent) == before, verb

    roots = []

    def run_service(root: Path, **_: Any) -> int:
        roots.append(root)
        return 0

    monkeypatch.setattr(vpn_cli, "run_service", run_service)
    monkeypatch.setattr(sys, "argv", ["lop", "vpn", "serve", "--iterations", "1"])
    assert cli.main() == 0
    assert roots == [vpn_root]
    assert _snapshot(vpn_root.parent) == before
