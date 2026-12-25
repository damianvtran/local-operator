"""Unit tests for general System Settings policy & computer forbidden-target parity."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.computer_use.policy import (
    HARD_DENIED_APP_IDS,
    SYSTEM_SETTINGS_APP_IDS,
    ComputerPolicyStore,
    PolicyError,
    is_hard_denied_app,
    is_sensitive_system_settings_pane,
)
from local_operator.computer_use.protocol import ErrorCode, Target


@pytest.mark.parametrize(
    "app_id",
    [
        "com.apple.systempreferences",
        "com.apple.systemsettings",
        "COM.APPLE.SYSTEMPREFERENCES",
        "Com.Apple.SystemSettings",
    ],
)
@pytest.mark.parametrize(
    "pane_title",
    [
        None,
        "",
        "System Settings",
        "Desktop & Dock",
        "Appearance",
        "Displays",
        "Sound",
        "Wi-Fi",
        "Bluetooth",
        "Keyboard",
        "Trackpad",
        "Notifications",
        "Wallpaper",
        "Battery",
        "Focus",
        "General",
        "Date & Time",
        "Language & Region",
    ],
)
def test_ordinary_system_settings_panes_are_allowed(
    tmp_path: Path,
    app_id: str,
    pane_title: str | None,
) -> None:
    """All ordinary System Settings panes are allowed through general desktop control."""
    assert app_id.lower() in SYSTEM_SETTINGS_APP_IDS
    assert app_id.lower() not in HARD_DENIED_APP_IDS
    assert is_hard_denied_app(app_id) is False
    assert is_sensitive_system_settings_pane(app_id, pane_title) is False

    store = ComputerPolicyStore(tmp_path)
    for fn in (
        store.evaluate_target,
        store.evaluate_observation,
        store.evaluate_input,
    ):
        decision = fn(app_id, session_id="s-sys", window_title=pane_title)
        assert decision.allowed is True, f"{fn.__name__} denied {app_id!r} ({pane_title!r})"


@pytest.mark.parametrize("app_id", ["com.apple.systempreferences", "com.apple.systemsettings"])
@pytest.mark.parametrize(
    "sensitive_title",
    [
        "Privacy & Security",
        "Privacy and Security",
        "Security & Privacy",
        "Security and Privacy",
        "System Preferences — Security & Privacy",
        "System Settings — Privacy & Security",
        "Accessibility",
        "Screen & System Audio Recording",
        "Screen Recording",
        "Input Monitoring",
        "Full Disk Access",
        "Touch ID & Password",
        "Touch ID",
        "Passwords",
        "FileVault",
        "Lock Screen",
        "Login Password",
        "Users & Groups",
        "PRIVACY & SECURITY",
    ],
)
def test_sensitive_system_settings_panes_are_hard_denied(
    tmp_path: Path,
    app_id: str,
    sensitive_title: str,
) -> None:
    """TCC, Privacy, Password, Touch ID, FileVault, and Users panes remain hard-denied."""
    assert is_sensitive_system_settings_pane(app_id, sensitive_title) is True

    store = ComputerPolicyStore(tmp_path)
    for fn in (
        store.evaluate_target,
        store.evaluate_observation,
        store.evaluate_input,
    ):
        decision = fn(
            Target(app_id=app_id),
            session_id="s-sys",
            window_title=sensitive_title,
            allowed_app_ids=[app_id],
        )
        assert decision.allowed is False
        assert decision.code is ErrorCode.HARD_DENIED_SURFACE


def test_non_system_settings_app_not_flagged_by_pane_guard(tmp_path: Path) -> None:
    """Another app showing a tab or document titled 'Privacy & Security' is unaffected."""
    assert is_sensitive_system_settings_pane("com.apple.Notes", "Privacy & Security") is False
    assert is_sensitive_system_settings_pane("com.apple.Safari", "Accessibility Guide") is False

    store = ComputerPolicyStore(tmp_path)
    decision = store.evaluate_target(
        "com.apple.Notes", session_id="s-notes", window_title="Accessibility checklist"
    )
    assert decision.allowed is True


@pytest.mark.parametrize(
    "hard_denied_app",
    [
        # Password managers & vaults (including NordPass + Proton Pass)
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.bitwarden.desktop",
        "org.keepassxc.keepassxc",
        "com.lastpass.lastpass",
        "com.dashlane.dashlane",
        "com.nordpass.macos",
        "ch.protonmail.pass",
        "me.proton.pass",
        "com.authy.authy-mac",
        "com.yubico.yubioath",
        # macOS security/auth/credential surfaces
        "com.apple.keychainaccess",
        "com.apple.passwords",
        "com.apple.SecurityAgent",
        "com.apple.LocalAuthentication.UIAgent",
        "com.apple.CoreAuthUI",
        "com.apple.AuthorizationHost",
        "com.apple.ctkahp",
        "com.apple.tcc",
        "com.apple.usernotificationcenter",
        # Companion self-protection
        "com.local-operator.computer",
        "com.local-operator.computer.helper",
        # Windows security surfaces
        "consent.exe",
        "credentialuibroker.exe",
        "winlogon.exe",
        "microsoft.windows.sechealthui",
        # Linux polkit/pinentry/keyrings
        "polkit-gnome-authentication-agent-1",
        "pinentry-mac",
        "gnome-keyring-daemon",
    ],
)
def test_security_and_credential_surfaces_remain_hard_denied(
    tmp_path: Path,
    hard_denied_app: str,
) -> None:
    """Real security/credential apps stay unconditionally hard-denied."""
    assert is_hard_denied_app(hard_denied_app) is True
    store = ComputerPolicyStore(tmp_path)
    decision = store.evaluate_target(
        hard_denied_app,
        session_id="s-sec",
        allowed_app_ids=[hard_denied_app],
    )
    assert decision.allowed is False
    assert decision.code is ErrorCode.HARD_DENIED_SURFACE
    with pytest.raises(PolicyError) as exc_info:
        store.block_app(hard_denied_app, authority="operator_ui")
    assert exc_info.value.code is ErrorCode.HARD_DENIED_SURFACE


def test_user_can_voluntarily_block_and_unblock_system_settings(tmp_path: Path) -> None:
    """Users can still opt in to blocking System Settings via their blocklist."""
    store = ComputerPolicyStore(tmp_path)

    blocked = store.block_app("com.apple.systempreferences", authority="operator_ui")
    assert "com.apple.systempreferences" in blocked

    ordinary = store.evaluate_target(
        "com.apple.systempreferences",
        session_id="s-user-block",
        window_title="Displays",
    )
    assert ordinary.allowed is False
    assert ordinary.code is ErrorCode.POLICY_DENIED
    assert ordinary.blocked_by_user is True

    # Sensitive panes still fail as hard-denied even when System Settings is user-blocked.
    sensitive = store.evaluate_target(
        "com.apple.systempreferences",
        session_id="s-user-block",
        window_title="Privacy & Security",
    )
    assert sensitive.allowed is False
    assert sensitive.code is ErrorCode.HARD_DENIED_SURFACE

    # Unblocking restores ordinary pane access cleanly.
    removed = store.unblock_app("com.apple.systempreferences", authority="operator_ui")
    assert removed is True
    assert "com.apple.systempreferences" not in store.list_blocked_apps()
    restored = store.evaluate_target(
        "com.apple.systempreferences",
        session_id="s-user-block",
        window_title="Displays",
    )
    assert restored.allowed is True
