"""Unit tests for the computer-use policy layer (design §4.6 boundaries).

Python's policy mirror enforces only boundaries that do not depend on names or
locale: Secure Input / secure fields, the companion's own controls, the user
block list (fail-closed), narrowing ``app_ids`` scope, and the V7 voice
invariant. OS consent/security surfaces and credential apps are refused by the
native engine, never guessed here by app name or English window title.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import local_operator.computer_use.policy as policy_module
from local_operator.computer_use.policy import (
    COMPANION_OWN_APP_IDS,
    SECURE_FIELD_ROLES,
    ComputerPolicyStore,
    PolicyError,
    is_hard_denied_app,
    is_hard_denied_node,
)
from local_operator.computer_use.protocol import ErrorCode, Node, Target


@pytest.mark.parametrize(
    "window_title",
    [
        None,
        "",
        "System Settings",
        "Desktop & Dock",
        "Privacy & Security",
        "Passwords",
        "Touch ID & Password",
        "Keychain Access",
        "Keychain Access wants to use your confidential information",
        "macOS Keychain Access Password Prompt",
        "com.apple.SecurityAgent wants to control this computer",
        "Authentication Required",
        "User Account Control",
        "Enter your password to allow this",
        "System Settings — FileVault",
    ],
)
@pytest.mark.parametrize(
    "app_id",
    [
        "com.apple.systempreferences",
        "com.apple.systemSettings",
        "com.apple.keychainaccess",
        "com.apple.passwords",
        "com.1password.1password",
        "com.apple.Notes",
    ],
)
def test_python_policy_ignores_window_titles_and_app_names(
    tmp_path: Path,
    app_id: str,
    window_title: str | None,
) -> None:
    """Titles and credential app names are not a Python policy input.

    The native companion refuses OS consent/security surfaces and credential
    apps at the boundary; Python's mirror must not second-guess it with
    locale-dependent English title keywords or hard-coded app-name lists.
    """
    assert is_hard_denied_app(app_id) is False

    store = ComputerPolicyStore(tmp_path)
    for fn in (
        store.evaluate_target,
        store.evaluate_observation,
        store.evaluate_input,
    ):
        decision = fn(
            Target(app_id=app_id),
            session_id="s-titles",
            window_title=window_title,
            allowed_app_ids=[app_id],
        )
        assert decision.allowed is True, f"{fn.__name__} denied {app_id!r} ({window_title!r})"


def test_no_title_keyword_or_credential_name_matching_remains_in_module() -> None:
    """The removed name/title keyword lists must not linger in any form."""
    for removed in (
        "HARD_DENIED_APP_IDS",
        "HARD_DENIED_APP_PREFIXES",
        "HARD_DENIED_ROLES",
        "HARD_DENIED_TITLES",
        "_HARD_DENIED_TITLE_RE",
        "_HARD_DENIED_MATCH_IDS",
        "SENSITIVE_SYSTEM_SETTINGS_PANES",
        "SYSTEM_SETTINGS_APP_IDS",
        "is_hard_denied_window_title",
        "is_sensitive_system_settings_pane",
    ):
        assert not hasattr(policy_module, removed), removed

    # Every remaining name list is the companion's own controls only; every
    # remaining secure-field role is a structural platform role identifier.
    for entry in COMPANION_OWN_APP_IDS:
        collapsed = entry.lower().replace("-", "").replace(" ", "").replace(".", "")
        assert "localoperatorcomputer" in collapsed, entry
    assert all(role.isascii() and " " not in role for role in SECURE_FIELD_ROLES)


@pytest.mark.parametrize(
    "app_id",
    [
        "com.local-operator.computer",
        "COM.LOCAL-OPERATOR.COMPUTER",
        "com.local-operator.computer.hotkey-helper",
        "com.local-operator.computer.helper",
        "local-operator-computer",
        "LocalOperatorComputer",
        "Local Operator Computer",
        "local-operator-computer.exe",
        "C:\\Program Files\\Local Operator Computer\\local-operator-computer.exe",
        "/Applications/Local Operator Computer.app/Contents/MacOS/local-operator-computer",
    ],
)
def test_companion_own_controls_are_always_refused(
    tmp_path: Path,
    app_id: str,
) -> None:
    """The companion can never drive its own controls, whatever the spelling."""
    assert is_hard_denied_app(app_id) is True
    store = ComputerPolicyStore(tmp_path)
    decision = store.evaluate_target(
        app_id,
        session_id="s-self",
        allowed_app_ids=[app_id],
    )
    assert decision.allowed is False
    assert decision.code is ErrorCode.HARD_DENIED_SURFACE
    with pytest.raises(PolicyError) as exc_info:
        store.block_app(app_id, authority="operator_ui")
    assert exc_info.value.code is ErrorCode.HARD_DENIED_SURFACE
    with pytest.raises(PolicyError) as unblock_exc:
        store.unblock_app(app_id, authority="operator_ui")
    assert unblock_exc.value.code is ErrorCode.HARD_DENIED_SURFACE


def test_secure_input_refuses_input_regardless_of_app_or_title(tmp_path: Path) -> None:
    store = ComputerPolicyStore(tmp_path)
    for app_id in ("com.example.Notes", "com.apple.systempreferences"):
        decision = store.evaluate_target(
            Target(app_id=app_id),
            session_id="s-secure",
            window_title="Passwords",
            is_secure_input=True,
        )
        assert decision.allowed is False
        assert decision.code is ErrorCode.SECURE_INPUT_ACTIVE


@pytest.mark.parametrize(
    "node",
    [
        Node(ref="e1", role="AXSecureTextField", name="Secret", value="pw123"),
        Node(ref="e1", role="AXTextField", redacted=True),
        {"role": "PasswordBox", "redacted": False},
        {"role": "PasswordText", "redacted": False},
        {"role": "AXTextField", "redacted": True},
    ],
)
def test_secure_fields_are_refused_and_redacted(
    tmp_path: Path, node: Node | dict[str, object]
) -> None:
    """Secure values stay redacted and password fields stay non-targetable."""
    assert is_hard_denied_node(node) is True
    store = ComputerPolicyStore(tmp_path)
    decision = store.evaluate_target(
        "com.example.Notes",
        session_id="s-field",
        node=node,
    )
    assert decision.allowed is False
    assert decision.code is ErrorCode.HARD_DENIED_SURFACE


def test_ordinary_node_is_not_a_secure_field(tmp_path: Path) -> None:
    node = Node(ref="e1", role="AXButton", name="Save", value="", redacted=False)
    assert is_hard_denied_node(node) is False
    store = ComputerPolicyStore(tmp_path)
    decision = store.evaluate_target("com.example.Notes", session_id="s-field", node=node)
    assert decision.allowed is True


def test_user_block_list_still_denies_and_supports_system_settings(tmp_path: Path) -> None:
    """Users can still block any app, including System Settings, via their blocklist."""
    store = ComputerPolicyStore(tmp_path)

    blocked = store.block_app("com.apple.systempreferences", authority="operator_ui")
    assert "com.apple.systempreferences" in blocked
    store.block_app("com.apple.keychainaccess", authority="operator_ui")

    for app_id, title in (
        ("com.apple.systempreferences", "Displays"),
        ("com.apple.keychainaccess", "Keychain Access"),
    ):
        decision = store.evaluate_target(
            Target(app_id=app_id),
            session_id="s-user-block",
            window_title=title,
            allowed_app_ids=[app_id],
        )
        assert decision.allowed is False
        assert decision.code is ErrorCode.POLICY_DENIED
        assert decision.blocked_by_user is True

    removed = store.unblock_app("com.apple.systempreferences", authority="operator_ui")
    assert removed is True
    restored = store.evaluate_target(
        "com.apple.systempreferences",
        session_id="s-user-block",
        window_title="Privacy & Security",
    )
    assert restored.allowed is True


def test_corrupt_or_symlinked_policy_file_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "cfg"
    store = ComputerPolicyStore(root)
    store.policy_path.parent.mkdir(parents=True, exist_ok=True)
    store.policy_path.write_text("{not-json", encoding="utf-8")

    decision = store.evaluate_target("com.example.Notes", session_id="s-corrupt")
    assert decision.allowed is False
    assert decision.code is ErrorCode.POLICY_DENIED

    decoy = tmp_path / "decoy.json"
    decoy.write_text(json.dumps({"version": 2, "blocked_apps": []}), encoding="utf-8")
    store.policy_path.unlink()
    store.policy_path.symlink_to(decoy)
    sym_decision = store.evaluate_target("com.example.Notes", session_id="s-corrupt")
    assert sym_decision.allowed is False
    assert sym_decision.code is ErrorCode.POLICY_DENIED
