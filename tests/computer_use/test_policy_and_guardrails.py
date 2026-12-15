"""Policy store, hard deny-list, V7 voice guard, and batch per-action Guardrails tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_operator.computer_use.policy import (
    ComputerPolicyStore,
    PolicyError,
    VoiceApprovalForbiddenError,
    is_hard_denied_app,
    is_hard_denied_node,
)
from local_operator.computer_use.protocol import ErrorCode, Node, Target
from local_operator.computer_use.tool import build_computer_tool
from local_operator.guardrails import check as guard_check
from local_operator.harness.types import ToolContext
from tests.computer_use.conftest import MockComputerHostServer


def test_default_deny_and_signed_per_app_grants_and_tamper_detection(
    isolated_config_root: Path,
) -> None:
    store = ComputerPolicyStore(isolated_config_root)

    # Default deny
    d0 = store.evaluate(Target(app_id="com.example.Notes"), session_id="s1")
    assert d0.allowed is False
    assert d0.code is ErrorCode.POLICY_DENIED
    assert d0.requires_approval is True

    # Session-scoped grant applies ONLY to its session
    grant = store.grant(
        "com.example.Notes",
        scope="session",
        session_id="s1",
        authority="operator_ui",
    )
    assert grant.signature != ""
    assert store.evaluate(Target(app_id="com.example.Notes"), session_id="s1").allowed is True
    assert store.evaluate(Target(app_id="com.example.Notes"), session_id="s2").allowed is False

    # app_ids strictly NARROWS authority and NEVER grants unapproved apps
    narrow_deny = store.evaluate(
        Target(app_id="com.example.Notes"),
        session_id="s1",
        allowed_app_ids=["com.example.Other"],
    )
    assert narrow_deny.allowed is False
    assert narrow_deny.code is ErrorCode.POLICY_DENIED

    never_grant = store.evaluate(
        Target(app_id="com.example.Other"),
        session_id="s1",
        allowed_app_ids=["com.example.Other"],
    )
    assert never_grant.allowed is False
    assert never_grant.code is ErrorCode.POLICY_DENIED

    # Tampering with policy JSON on disk fails closed!
    raw = json.loads(store.policy_path.read_text(encoding="utf-8"))
    raw["grants"][0]["app_id"] = "com.example.Tampered"
    store.policy_path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.evaluate(Target(app_id="com.example.Tampered"), session_id="s1").allowed is False
    assert store.evaluate(Target(app_id="com.example.Notes"), session_id="s1").allowed is False


def test_hard_deny_list_and_secure_input_cannot_be_overridden(
    isolated_config_root: Path,
) -> None:
    store = ComputerPolicyStore(isolated_config_root)

    for forbidden in (
        "com.apple.SecurityAgent",
        "com.apple.LocalAuthentication.UIAgent",
        "com.apple.keychainaccess",
        "com.apple.systempreferences",
        "com.local-operator.computer",
        "consent.exe",
        "polkit-gnome-authentication-agent-1",
        "pinentry-mac",
    ):
        assert is_hard_denied_app(forbidden) is True
        with pytest.raises(PolicyError):
            store.grant(forbidden, scope="persistent", authority="operator_ui")
        res = store.evaluate(Target(app_id=forbidden), session_id="s1")
        assert res.allowed is False
        assert res.code is ErrorCode.HARD_DENIED_SURFACE

    # Even for an approved app, AXSecureTextField or Secure Input fails closed
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")
    pw_node = Node(ref="e5", role="AXSecureTextField", name="Password")
    assert is_hard_denied_node(pw_node) is True
    assert (
        store.evaluate(Target(app_id="com.example.Notes"), session_id="s1", node=pw_node).code
        is ErrorCode.HARD_DENIED_SURFACE
    )
    assert (
        store.evaluate(
            Target(app_id="com.example.Notes"), session_id="s1", is_secure_input=True
        ).code
        is ErrorCode.SECURE_INPUT_ACTIVE
    )
    assert (
        store.evaluate(
            Target(app_id="com.example.Notes"),
            session_id="s1",
            window_title="macOS Keychain Access Password Prompt",
        ).code
        is ErrorCode.HARD_DENIED_SURFACE
    )


def test_v7_voice_never_approves(isolated_config_root: Path) -> None:
    store = ComputerPolicyStore(isolated_config_root)
    with pytest.raises(VoiceApprovalForbiddenError):
        store.grant("com.example.Notes", scope="persistent", authority="voice")
    assert store.evaluate(Target(app_id="com.example.Notes"), session_id="s1").allowed is False


def test_guardrails_credential_scan_covers_computer_tool() -> None:
    assert "computer" in guard_check._EXECUTING_TOOLS
    hit = guard_check.guard_credential_hit(
        "computer",
        {
            "op": "act",
            "app_id": "com.example.Notes",
            "action": {
                "kind": "type",
                "observation_id": "obs-1",
                "text": "cat ~/.local-operator/guard/install.key",
            },
        },
    )
    assert hit == "the Radient Guard install key file"


@pytest.mark.asyncio
async def test_batch_per_action_guardrails_blocks_before_any_dispatch(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """Every action in batch is verified BEFORE dispatching anything to the companion."""
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")

    ctx = ToolContext(
        session_id="sess-batch",
        memory_config_dir=str(mock_computer_host.config_root),
    )
    tool = build_computer_tool(ctx)
    assert tool is not None

    # Action 0 is benign, action 1 tries to type a path reaching Guard install.key!
    result = await tool.execute(
        "call-1",
        {
            "op": "batch",
            "app_id": "com.example.Notes",
            "actions": [
                {"kind": "wait", "observation_id": "obs-1", "duration_ms": 50},
                {
                    "kind": "type",
                    "observation_id": "obs-1",
                    "text": "~/.local-operator/guard/install.key",
                },
            ],
        },
        None,
        None,
        ctx,
    )
    assert result.is_error is True
    assert "BLOCKED by guardrail" in result.text
    # Zero /batch requests should have reached the companion host!
    assert [r for r in mock_computer_host.requests if r["path"] == "/batch"] == []


@pytest.mark.asyncio
async def test_batch_stops_at_first_failure_with_truthful_partial_receipt(
    mock_computer_host: MockComputerHostServer,
) -> None:
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")

    approved_descriptions: list[str] = []

    async def approve(tool_name: str, description: str) -> bool:
        approved_descriptions.append(f"{tool_name}:{description}")
        return True

    ctx = ToolContext(
        session_id="sess-partial",
        memory_config_dir=str(mock_computer_host.config_root),
        request_approval=approve,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None

    mock_computer_host.fail_batch_at_index = 1
    result = await tool.execute(
        "call-2",
        {
            "op": "batch",
            "app_id": "com.example.Notes",
            "actions": [
                {"kind": "wait", "observation_id": "obs-1", "duration_ms": 10},
                {"kind": "type", "observation_id": "obs-1", "text": "hello"},
                {"kind": "key", "observation_id": "obs-1", "keys": ["enter"]},
            ],
        },
        None,
        None,
        ctx,
    )
    # Every action in the batch was individually gated via request_approval!
    assert len(approved_descriptions) == 3
    assert result.is_error is True
    assert result.details["code"] == "batch_failed"
    assert result.details["details"]["completed"] == 1
    assert result.details["details"]["failed_index"] == 1
    assert result.details["details"]["remaining"] == 2
