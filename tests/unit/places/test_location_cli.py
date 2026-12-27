"""D1 regression tests: `lop permissions location ...` CLI contract parity."""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import sys
from pathlib import Path

import pytest

from local_operator import permissions_cli
from local_operator.places import consent as consent_mod

NOTICE_PIN = "4ca2de061909b0cf039b3674f1990cbd2f320c3d8ff6a8f6e58c747c42d03b47"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lop")
    sub = p.add_subparsers(dest="command")
    permissions_cli.register(sub, help_locale="en")
    return p


def _run_cli(argv: list[str]) -> int:
    args = _parser().parse_args(["permissions", *argv])
    return int(permissions_cli.permissions_command(args))


@pytest.fixture()
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cd = tmp_path / "cfg"
    cd.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(cd))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return cd


def test_notice_bytes_and_hash_unchanged(cfg: Path) -> None:
    assert consent_mod.notice_sha256() == NOTICE_PIN


def test_status_prints_settings_and_devices_no_coordinates(
    cfg: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dev = "phone_install_abc123"
    consent_mod.record_grant(
        cfg, dev, scopes=(consent_mod.SCOPE_DEVICE_GPS,), surface="mobile", device_label="Pixel"
    )
    assert _run_cli(["location", "status"]) == 0
    out = capsys.readouterr().out
    for token in (
        "privacy.location_access=",
        "privacy.location_precision=",
        "privacy.location_ip_fallback=",
        "consent_epoch=",
        "device_id=",
        "device_label=",
        "granted_surface=",
        "scopes=",
        "revoked=",
        "revoked_at=",
        "granted_at=",
        "last_denied_at=",
        dev,
    ):
        assert token in out, f"missing {token!r} in:\n{out}"
    assert "latitude" not in out and "longitude" not in out and '"lat"' not in out

    # Bare `lop permissions location` defaults to status.
    assert _run_cli(["location"]) == 0
    assert "privacy.location_access=" in capsys.readouterr().out


def test_revoke_default_device_all_and_block_all(cfg: Path) -> None:
    host = consent_mod.local_host_device_id(cfg)
    other = "phone_install_xyz999"
    consent_mod.grant_local_device_tty(cfg, surface="cli")
    consent_mod.record_grant(cfg, other, scopes=(consent_mod.SCOPE_DEVICE_GPS,), surface="mobile")
    assert consent_mod.effective_grant(cfg, host, scope="device_gps") is True

    # Default revokes only local host.
    assert _run_cli(["location", "revoke"]) == 0
    assert consent_mod.effective_grant(cfg, host, scope="device_gps") is False
    assert consent_mod.effective_grant(cfg, other, scope="device_gps") is True

    # --device revokes named device only.
    assert _run_cli(["location", "revoke", "--device", host]) == 0
    assert _run_cli(["location", "revoke", "--device", other]) == 0
    assert consent_mod.effective_grant(cfg, other, scope="device_gps") is False

    # --all revokes every row without setting deny.
    consent_mod.grant_local_device_tty(cfg, surface="cli")
    consent_mod.record_grant(cfg, other, scopes=(consent_mod.SCOPE_DEVICE_GPS,), surface="mobile")
    assert _run_cli(["location", "revoke", "--all"]) == 0
    assert consent_mod.effective_grant(cfg, host, scope="device_gps") is False
    assert consent_mod.effective_grant(cfg, other, scope="device_gps") is False
    assert consent_mod.read_location_access_setting(cfg) != "deny"

    # --block-all revokes all AND sets privacy.location_access="deny".
    consent_mod.set_device_gps_grant(cfg, host, True)
    assert consent_mod.read_location_access_setting(cfg) in ("ask", "allow")
    assert _run_cli(["location", "revoke", "--block-all"]) == 0
    assert consent_mod.read_location_access_setting(cfg) == "deny"
    assert consent_mod.effective_grant(cfg, host, scope="device_gps") is False


def test_grant_non_tty_refused_and_tty_yes_flow(
    cfg: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    consent_mod.revoke_all(cfg, block_all=True)
    assert consent_mod.read_location_access_setting(cfg) == "deny"

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert _run_cli(["location", "grant"]) == 2
    assert consent_mod.read_location_access_setting(cfg) == "deny"

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": "yes")
    assert _run_cli(["location", "grant"]) == 1
    host = consent_mod.local_host_device_id(cfg)
    assert consent_mod.effective_grant(cfg, host, scope="device_gps") is False

    monkeypatch.setattr(getpass, "getpass", lambda prompt="": "YES")
    assert _run_cli(["location", "grant"]) == 0
    assert consent_mod.effective_grant(cfg, host, scope="device_gps") is True
    assert consent_mod.read_location_access_setting(cfg) == "ask"


def test_network_approx_tty_rules(cfg: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert _run_cli(["location", "network-approx", "on"]) == 2
    assert consent_mod.read_location_ip_fallback_setting(cfg) is False

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "no")
    assert _run_cli(["location", "network-approx", "on"]) == 1
    assert consent_mod.read_location_ip_fallback_setting(cfg) is False

    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    assert _run_cli(["location", "network-approx", "on"]) == 0
    assert consent_mod.read_location_ip_fallback_setting(cfg) is True
    assert (
        consent_mod.effective_grant(
            cfg, consent_mod.local_host_device_id(cfg), scope="network_approx"
        )
        is True
    )

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert _run_cli(["location", "network-approx", "off"]) == 0
    assert consent_mod.read_location_ip_fallback_setting(cfg) is False


def test_subprocess_real_cli_smoke(tmp_path: Path) -> None:
    wt = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": str(wt),
            "LOCAL_OPERATOR_CONFIG_DIR": str(tmp_path / "cfg"),
            "HOME": str(tmp_path / "home"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [sys.executable, "-m", "local_operator.cli", "permissions", "location", "status"],
        cwd=str(wt),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert r.returncode == 0, f"rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}"
    assert "privacy.location_access=" in r.stdout

    r2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "local_operator.cli",
            "permissions",
            "location",
            "network-approx",
            "on",
        ],
        cwd=str(wt),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        stdin=subprocess.DEVNULL,
    )
    assert (
        r2.returncode == 2
    ), f"expected non-TTY exit 2, got {r2.returncode}: {r2.stdout}\n{r2.stderr}"
