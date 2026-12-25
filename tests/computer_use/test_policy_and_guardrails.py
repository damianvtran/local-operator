"""Policy store (blanket access + block list), hard deny-list, V7, and batch Guardrails."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
from pydantic import ValidationError

from local_operator.computer_use.policy import (
    ComputerPolicyStore,
    PolicyError,
    VoiceApprovalForbiddenError,
    VoicePolicyForbiddenError,
    is_hard_denied_app,
    is_hard_denied_node,
)
from local_operator.computer_use.protocol import ErrorCode, Node, Target, Tree
from local_operator.computer_use.tool import build_computer_tool, format_ax_tree
from local_operator.computer_use.worker import ComputerUseWorkerController
from local_operator.guardrails import check as guard_check
from local_operator.harness.bridge_egress import BridgeTaintLatch
from local_operator.harness.types import ToolContext
from tests.computer_use.conftest import MockComputerHostServer


def test_blanket_access_user_blocklist_legacy_compat_and_fail_closed(
    isolated_config_root: Path,
    tmp_path: Path,
) -> None:
    store = ComputerPolicyStore(isolated_config_root)

    # 1. Missing policy file => empty block list => blanket allow for ordinary apps
    assert store.list_blocked_apps() == []
    d0 = store.evaluate(Target(app_id="com.example.Notes"), session_id="s1")
    assert d0.allowed is True
    assert d0.code is None
    assert d0.blocked_by_user is False

    # 2. Blocking an app persists v2 JSON at 0600 and refuses target with blocked_by_user=True
    blocked = store.block_app("Com.Example.Notes", authority="operator_ui")
    assert blocked == ["com.example.notes"]
    assert store.is_user_blocked_app("com.example.Notes") is True
    raw_on_disk = json.loads(store.policy_path.read_text(encoding="utf-8"))
    assert raw_on_disk == {"version": 2, "blocked_apps": ["com.example.notes"]}
    assert stat.S_IMODE(store.policy_path.stat().st_mode) == 0o600

    d_blocked = store.evaluate(Target(app_id="com.example.Notes"), session_id="s1")
    assert d_blocked.allowed is False
    assert d_blocked.code is ErrorCode.POLICY_DENIED
    assert d_blocked.blocked_by_user is True
    assert "lop computer blocklist remove com.example.notes" in d_blocked.reason
    assert "Settings -> Computer" in d_blocked.reason

    # 3. app_ids strictly NARROWS authority and NEVER overrides the user block list
    never_override = store.evaluate(
        Target(app_id="com.example.Notes"),
        session_id="s1",
        allowed_app_ids=["com.example.Notes"],
    )
    assert never_override.allowed is False
    assert never_override.code is ErrorCode.POLICY_DENIED
    assert never_override.blocked_by_user is True

    narrow_deny = store.evaluate(
        Target(app_id="com.example.Mail"),
        session_id="s1",
        allowed_app_ids=["com.example.Other"],
    )
    assert narrow_deny.allowed is False
    assert narrow_deny.code is ErrorCode.POLICY_DENIED
    assert narrow_deny.blocked_by_user is False

    # 4. Unblocking restores blanket access cleanly
    assert store.unblock_app("com.example.Notes", authority="operator_cli") is True
    assert store.unblock_app("com.example.Notes", authority="operator_cli") is False
    assert store.evaluate(Target(app_id="com.example.Notes"), session_id="s1").allowed is True

    # 5. Legacy v1 file: merges denied_apps & ignores legacy grants/allowed_apps/mode
    store.policy_path.write_text(
        json.dumps(
            {
                "version": 1,
                "grants": [{"app_id": "com.example.Legacy"}],
                "allowed_apps": ["com.example.BlockedLegacy"],
                "mode": "allowlist",
                "denied_apps": ["Com.Example.BlockedLegacy"],
            }
        ),
        encoding="utf-8",
    )
    assert store.list_blocked_apps() == ["com.example.blockedlegacy"]
    d_legacy = store.evaluate(Target(app_id="com.example.BlockedLegacy"), session_id="s1")
    assert d_legacy.allowed is False
    assert d_legacy.code is ErrorCode.POLICY_DENIED
    assert d_legacy.blocked_by_user is True
    assert store.evaluate(Target(app_id="com.example.Ordinary"), session_id="s1").allowed is True

    # 6. Invalid app_ids (empty, control chars/NUL, >256 chars) refused cleanly
    for bad_id in ("", "   ", "com.example.\x00bad", "com.example.\nbad", "a" * 257):
        with pytest.raises(PolicyError) as bad_exc:
            store.block_app(bad_id, authority="operator_ui")
        assert bad_exc.value.code is ErrorCode.INVALID_REQUEST

    # 7. Corrupt JSON on disk MUST fail closed (never silently drop user blocks!)
    store.policy_path.write_text("{corrupt-json", encoding="utf-8")
    d_corrupt = store.evaluate(Target(app_id="com.example.Notes"), session_id="s1")
    assert d_corrupt.allowed is False
    assert d_corrupt.code is ErrorCode.POLICY_DENIED
    assert d_corrupt.blocked_by_user is False
    with pytest.raises(PolicyError) as corrupt_exc:
        store.list_blocked_apps()
    assert corrupt_exc.value.code is ErrorCode.POLICY_DENIED

    # 8. Symlinked policy file MUST fail closed!
    sym_root = tmp_path / "sym-cfg"
    sym_root.mkdir(parents=True, exist_ok=True)
    decoy = tmp_path / "decoy.json"
    decoy.write_text(json.dumps({"version": 2, "blocked_apps": []}), encoding="utf-8")
    sym_store = ComputerPolicyStore(sym_root)
    sym_store.policy_path.symlink_to(decoy)
    d_sym = sym_store.evaluate(Target(app_id="com.example.Notes"), session_id="s1")
    assert d_sym.allowed is False
    assert d_sym.code is ErrorCode.POLICY_DENIED
    with pytest.raises(PolicyError) as sym_exc:
        sym_store.block_app("com.example.Notes", authority="operator_ui")
    assert sym_exc.value.code is ErrorCode.POLICY_DENIED


def test_hard_deny_list_and_secure_input_cannot_be_overridden(
    isolated_config_root: Path,
) -> None:
    store = ComputerPolicyStore(isolated_config_root)

    # Python's only app-name boundary is the companion's own controls.
    for forbidden in (
        "com.local-operator.computer",
        "com.local-operator.computer.hotkey-helper",
        "local-operator-computer",
        "localoperatorcomputer",
        "Local Operator Computer",
    ):
        assert is_hard_denied_app(forbidden) is True
        with pytest.raises(PolicyError) as unblock_exc:
            store.unblock_app(forbidden, authority="operator_ui")
        assert unblock_exc.value.code is ErrorCode.HARD_DENIED_SURFACE
        res = store.evaluate(
            Target(app_id=forbidden),
            session_id="s1",
            allowed_app_ids=[forbidden],
        )
        assert res.allowed is False
        assert res.code is ErrorCode.HARD_DENIED_SURFACE

    # Credential apps / OS security agents are refused by the native engine;
    # Python keeps no name list for them (design §4.6).
    for native_owned in (
        "com.apple.SecurityAgent",
        "com.apple.LocalAuthentication.UIAgent",
        "com.apple.keychainaccess",
        "com.apple.passwords",
        "com.1password.1password",
        "com.bitwarden.desktop",
        "consent.exe",
        "polkit-gnome-authentication-agent-1",
        "pinentry-mac",
    ):
        assert is_hard_denied_app(native_owned) is False
        assert store.evaluate(Target(app_id=native_owned), session_id="s1").allowed is True

    # System Settings panes are never classified by window title in Python;
    # OS consent/security surfaces are refused by the native companion.
    for sys_app in ("com.apple.systempreferences", "com.apple.systemsettings"):
        assert is_hard_denied_app(sys_app) is False
        for title in (
            "Desktop & Dock",
            "Privacy & Security",
            "Passwords",
            None,
        ):
            assert (
                store.evaluate(Target(app_id=sys_app), session_id="s1", window_title=title).allowed
                is True
            ), title

    # Even for an allowed app, AXSecureTextField and Secure Input still fail closed.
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
    # A Keychain-looking window title alone is NOT a Python policy input.
    assert (
        store.evaluate(
            Target(app_id="com.apple.Notes"),
            session_id="s1",
            window_title="macOS Keychain Access Password Prompt",
        ).allowed
        is True
    )


def test_v7_voice_never_modifies_policy(isolated_config_root: Path) -> None:
    store = ComputerPolicyStore(isolated_config_root)
    assert VoiceApprovalForbiddenError is VoicePolicyForbiddenError
    with pytest.raises(VoicePolicyForbiddenError):
        store.block_app("com.example.Notes", authority="voice")
    with pytest.raises(VoicePolicyForbiddenError):
        store.block_app("com.example.Notes", authority="voice_copilot")
    assert store.list_blocked_apps() == []

    store.block_app("com.example.Notes", authority="operator_ui")
    with pytest.raises(VoicePolicyForbiddenError):
        store.unblock_app("com.example.Notes", authority="voice")
    assert store.is_user_blocked_app("com.example.Notes") is True

    # Arbitrary non-operator authorities are also refused
    with pytest.raises(PolicyError) as auth_exc:
        store.block_app("com.example.Mail", authority="agent_tool")
    assert auth_exc.value.code is ErrorCode.POLICY_DENIED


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
    controller = ComputerUseWorkerController(
        session_id="sess-batch",
        config_dir=mock_computer_host.config_root,
    )
    ctx = ToolContext(
        session_id="sess-batch",
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    try:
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
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_batch_stops_at_first_failure_with_truthful_partial_receipt(
    mock_computer_host: MockComputerHostServer,
) -> None:
    approved_descriptions: list[str] = []

    async def approve(tool_name: str, description: str) -> bool:
        approved_descriptions.append(f"{tool_name}:{description}")
        return True

    controller = ComputerUseWorkerController(
        session_id="sess-partial",
        config_dir=mock_computer_host.config_root,
    )
    ctx = ToolContext(
        session_id="sess-partial",
        memory_config_dir=str(mock_computer_host.config_root),
        request_approval=approve,
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    try:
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
        assert result.details is not None
        assert result.details["code"] == "batch_failed"
        assert result.details["details"]["completed"] == 1
        assert result.details["details"]["failed_index"] == 1
        assert result.details["details"]["remaining"] == 2
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_act_op_succeeds_and_reports_failure_without_crashing(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """B1: op='act' uses Receipt.elapsed_ms/details and _ok_result(is_error=...)."""
    controller = ComputerUseWorkerController(
        session_id="sess-act",
        config_dir=mock_computer_host.config_root,
    )
    ctx = ToolContext(
        session_id="sess-act",
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    try:
        obs = await tool.execute(
            "c-obs",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert obs.is_error is False
        assert obs.details is not None
        obs_id = obs.details["observation_id"]

        # ok=True path
        ok_res = await tool.execute(
            "c-act-ok",
            {
                "op": "act",
                "app_id": "com.example.Notes",
                "action": {
                    "kind": "ax_action",
                    "observation_id": obs_id,
                    "ref": "e2",
                    "ax_op": "press",
                },
            },
            None,
            None,
            ctx,
        )
        assert ok_res.is_error is False
        assert "succeeded in 5.0ms" in ok_res.text
        assert ok_res.details is not None
        assert ok_res.details["ok"] is True

        # ok=False path
        mock_computer_host.next_act_ok = False
        mock_computer_host.next_act_details = {"reason": "button_disabled"}
        fail_res = await tool.execute(
            "c-act-fail",
            {
                "op": "act",
                "app_id": "com.example.Notes",
                "action": {
                    "kind": "ax_action",
                    "observation_id": obs_id,
                    "ref": "e2",
                    "ax_op": "press",
                },
            },
            None,
            None,
            ctx,
        )
        assert fail_res.is_error is True
        assert "failed in 5.0ms" in fail_res.text
        assert "button_disabled" in fail_res.text
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_act_and_batch_reject_stale_observation_and_secure_input(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """B2: Reusing an observation for another app is a clear stale_observation refusal (not
    spoofing), and cached secure_input=True fails closed; target sent on RPC."""
    controller = ComputerUseWorkerController(
        session_id="sess-b2",
        config_dir=mock_computer_host.config_root,
    )
    ctx = ToolContext(
        session_id="sess-b2",
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    try:
        # 1. Observe Notes, then try spoofing app_id='com.example.Other' on act & batch!
        obs = await tool.execute(
            "c-obs-1",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert obs.details is not None
        obs1_id = obs.details["observation_id"]

        spoof_act = await tool.execute(
            "c-spoof-act",
            {
                "op": "act",
                "app_id": "com.example.Other",
                "action": {
                    "kind": "ax_action",
                    "observation_id": obs1_id,
                    "ref": "e2",
                    "ax_op": "press",
                },
            },
            None,
            None,
            ctx,
        )
        assert spoof_act.is_error is True
        assert spoof_act.details is not None
        assert spoof_act.details["code"] == "stale_observation"
        assert "stale observation" in spoof_act.text

        spoof_batch = await tool.execute(
            "c-spoof-batch",
            {
                "op": "batch",
                "app_id": "com.example.Other",
                "actions": [
                    {"kind": "ax_action", "observation_id": obs1_id, "ref": "e2", "ax_op": "press"}
                ],
            },
            None,
            None,
            ctx,
        )
        assert spoof_batch.is_error is True
        assert spoof_batch.details is not None
        assert spoof_batch.details["code"] == "stale_observation"
        assert "stale observation" in spoof_batch.text
        assert [r for r in mock_computer_host.requests if r["path"] in {"/act", "/batch"}] == []

        # 2. Observe with secure_input=True -> act & batch MUST refuse with secure_input_active!
        mock_computer_host.next_observe_overrides.append({"secure_input": True})
        obs_sec = await tool.execute(
            "c-obs-sec",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert obs_sec.is_error is False
        assert obs_sec.details is not None
        obs_sec_id = obs_sec.details["observation_id"]

        sec_act = await tool.execute(
            "c-sec-act",
            {
                "op": "act",
                "app_id": "com.example.Notes",
                "action": {"kind": "type", "observation_id": obs_sec_id, "text": "hello"},
            },
            None,
            None,
            ctx,
        )
        assert sec_act.is_error is True
        assert sec_act.details is not None
        assert sec_act.details["code"] == "secure_input_active"

        sec_batch = await tool.execute(
            "c-sec-batch",
            {
                "op": "batch",
                "app_id": "com.example.Notes",
                "actions": [{"kind": "type", "observation_id": obs_sec_id, "text": "hello"}],
            },
            None,
            None,
            ctx,
        )
        assert sec_batch.is_error is True
        assert sec_batch.details is not None
        assert sec_batch.details["code"] == "secure_input_active"
        assert [r for r in mock_computer_host.requests if r["path"] in {"/act", "/batch"}] == []

        # 3. Valid act & batch include target in RPC params for native cross-check!
        good_act = await tool.execute(
            "c-good-act",
            {
                "op": "act",
                "app_id": "com.example.Notes",
                "action": {
                    "kind": "ax_action",
                    "observation_id": obs1_id,
                    "ref": "e2",
                    "ax_op": "press",
                },
            },
            None,
            None,
            ctx,
        )
        assert good_act.is_error is False
        act_reqs = [r for r in mock_computer_host.requests if r["path"] == "/act"]
        assert act_reqs[-1]["envelope"]["params"]["target"] == {"app_id": "com.example.Notes"}

        good_batch = await tool.execute(
            "c-good-batch",
            {
                "op": "batch",
                "app_id": "com.example.Notes",
                "actions": [{"kind": "wait", "observation_id": obs1_id, "duration_ms": 10}],
            },
            None,
            None,
            ctx,
        )
        assert good_batch.is_error is False
        batch_reqs = [r for r in mock_computer_host.requests if r["path"] == "/batch"]
        assert batch_reqs[-1]["envelope"]["params"]["target"] == {"app_id": "com.example.Notes"}
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_harness_callbacks_accept_cwd_and_3arg_approval_with_taint(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """B6: describe_approval/resource_keys accept (args, cwd) and batch uses ask_approval."""
    controller = ComputerUseWorkerController(
        session_id="sess-b6",
        config_dir=mock_computer_host.config_root,
    )

    seen_calls: list[tuple[str, str, str | None]] = []

    async def three_arg_gate(tool_name: str, description: str, job_id: str | None) -> bool:
        seen_calls.append((tool_name, description, job_id))
        return True

    ctx = ToolContext(
        session_id="sess-b6",
        job_id="job-xyz",
        cwd="/tmp/example",
        memory_config_dir=str(mock_computer_host.config_root),
        request_approval=three_arg_gate,
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    assert tool.describe_approval is not None
    assert tool.resource_keys is not None

    try:
        assert "computer act (type)" in tool.describe_approval(
            {"op": "act", "app_id": "com.example.Notes", "action": {"kind": "type"}},
            "/tmp/example",
        )
        assert tool.resource_keys({"op": "act"}, "/tmp/example") == ("computer:desktop",)
        assert tool.resource_keys({"op": "status"}, "/tmp/example") == ()

        res = await tool.execute(
            "c-3arg",
            {
                "op": "batch",
                "app_id": "com.example.Notes",
                "actions": [{"kind": "wait", "observation_id": "obs-1", "duration_ms": 5}],
            },
            None,
            None,
            ctx,
        )
        assert res.is_error is False
        assert len(seen_calls) == 1
        assert seen_calls[0][0] == "computer"
        assert seen_calls[0][2] == "job-xyz"

        # Team Bridge taint fails closed when gate cannot receive taint flags!
        taint_latch = BridgeTaintLatch()
        taint_latch.mark()
        latched_ctx = ctx.model_copy(update={"bridge_taint": taint_latch})
        blocked = await tool.execute(
            "c-taint-fail",
            {
                "op": "batch",
                "app_id": "com.example.Notes",
                "actions": [{"kind": "wait", "observation_id": "obs-1", "duration_ms": 5}],
            },
            None,
            None,
            latched_ctx,
        )
        assert blocked.is_error is True
        assert "Approval unavailable" in blocked.text

        # Gate accepting taint flags receives bridge_latched=True and succeeds.
        taint_seen: list[bool] = []

        async def approve_taint(
            tool_name: str,
            desc: str,
            job_id: str | None = None,
            *,
            taint_raised: bool = False,
            bridge_latched: bool = False,
        ) -> bool:
            del tool_name, desc, job_id, taint_raised
            taint_seen.append(bridge_latched)
            return True

        latched_ok_ctx = ctx.model_copy(
            update={"request_approval": approve_taint, "bridge_taint": taint_latch}
        )
        ok_tainted = await tool.execute(
            "c-taint-ok",
            {
                "op": "batch",
                "app_id": "com.example.Notes",
                "actions": [{"kind": "wait", "observation_id": "obs-1", "duration_ms": 5}],
            },
            None,
            None,
            latched_ok_ctx,
        )
        assert ok_tainted.is_error is False
        assert taint_seen == [True]
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_ax_diff_merges_preserving_refs_redactions_and_return_diff(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """M1 + M2(return_diff): ax_diff merges onto base tree preserving e2 and secure e3 redaction."""
    controller = ComputerUseWorkerController(
        session_id="sess-m1",
        config_dir=mock_computer_host.config_root,
    )
    ctx = ToolContext(
        session_id="sess-m1",
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    try:
        # 1. Initial full observation with e1 (Window), e2 (Save), e3 (AXSecureTextField redacted)
        mock_computer_host.next_observe_overrides.append(
            {
                "tree": {
                    "kind": "full",
                    "base_observation_id": None,
                    "nodes": [
                        {
                            "ref": "e1",
                            "parent": None,
                            "index": 0,
                            "role": "AXWindow",
                            "name": "Notes",
                        },
                        {
                            "ref": "e2",
                            "parent": "e1",
                            "index": 0,
                            "role": "AXButton",
                            "name": "Save",
                            "actions": ["press"],
                        },
                        {
                            "ref": "e3",
                            "parent": "e1",
                            "index": 1,
                            "role": "AXSecureTextField",
                            "name": "Pass",
                            "redacted": True,
                        },
                    ],
                    "removed": [],
                    "truncated": False,
                }
            }
        )
        obs1 = await tool.execute(
            "c-full",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert obs1.is_error is False
        assert obs1.details is not None
        obs1_id = obs1.details["observation_id"]

        # 2. Incremental ax_diff adds ONLY e4 (e2 and e3 are unchanged and omitted from diff)
        mock_computer_host.next_observe_overrides.append(
            {
                "tree": {
                    "kind": "diff",
                    "base_observation_id": obs1_id,
                    "nodes": [
                        {
                            "ref": "e4",
                            "parent": "e1",
                            "index": 2,
                            "role": "AXStaticText",
                            "name": "Ready",
                        },
                    ],
                    "removed": [],
                    "truncated": False,
                }
            }
        )
        obs2 = await tool.execute(
            "c-diff",
            {
                "op": "observe",
                "app_id": "com.example.Notes",
                "mode": "ax_diff",
                "base_observation_id": obs1_id,
            },
            None,
            None,
            ctx,
        )
        assert obs2.is_error is False
        assert obs2.details is not None
        obs2_id = obs2.details["observation_id"]

        # Surviving ref e2 MUST still validate and execute on obs2!
        press_e2 = await tool.execute(
            "c-act-e2",
            {
                "op": "act",
                "app_id": "com.example.Notes",
                "return_diff": True,
                "action": {
                    "kind": "ax_action",
                    "observation_id": obs2_id,
                    "ref": "e2",
                    "ax_op": "press",
                },
            },
            None,
            None,
            ctx,
        )
        assert press_e2.is_error is False
        assert press_e2.details is not None
        assert press_e2.details["post_observation"] is not None
        post_obs_id = press_e2.details["post_observation"]["observation_id"]
        assert "Tree diff" in press_e2.text

        # Unchanged redacted AXSecureTextField e3 MUST STILL BE REFUSED on obs2 AND post_obs_id!
        for target_obs_id in (obs2_id, post_obs_id):
            hit_e3 = await tool.execute(
                f"c-act-e3-{target_obs_id}",
                {
                    "op": "act",
                    "app_id": "com.example.Notes",
                    "action": {
                        "kind": "ax_action",
                        "observation_id": target_obs_id,
                        "ref": "e3",
                        "ax_op": "set_value",
                        "value": "secret",
                    },
                },
                None,
                None,
                ctx,
            )
            assert hit_e3.is_error is True
            assert hit_e3.details is not None
            assert hit_e3.details["code"] == "hard_denied_surface"

        # Batch with return_diff=True also returns and caches post_observation
        batch_diff = await tool.execute(
            "c-batch-diff",
            {
                "op": "batch",
                "app_id": "com.example.Notes",
                "return_diff": True,
                "actions": [
                    {
                        "kind": "ax_action",
                        "observation_id": post_obs_id,
                        "ref": "e2",
                        "ax_op": "press",
                    }
                ],
            },
            None,
            None,
            ctx,
        )
        assert batch_diff.is_error is False
        assert batch_diff.details is not None
        assert batch_diff.details["post_observation"] is not None
        assert "Tree diff" in batch_diff.text
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_params_app_ids_narrowing_enforced_on_direct_ops(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """M4: params.app_ids strictly narrows direct ops and never widens closure allowed_app_ids."""
    controller = ComputerUseWorkerController(
        session_id="sess-m4",
        config_dir=mock_computer_host.config_root,
    )
    ctx = ToolContext(
        session_id="sess-m4",
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx, allowed_app_ids=["com.example.Notes"])
    assert tool is not None
    try:
        # Passing app_ids=['com.example.Mail'] narrows Notes out AND cannot widen to Mail!
        for payload in (
            {"op": "observe", "app_id": "com.example.Notes", "app_ids": ["com.example.Mail"]},
            {"op": "observe", "app_id": "com.example.Mail", "app_ids": ["com.example.Mail"]},
            {
                "op": "act",
                "app_id": "com.example.Notes",
                "app_ids": ["com.example.Mail"],
                "action": {"kind": "wait", "observation_id": "obs-1", "duration_ms": 5},
            },
            {
                "op": "batch",
                "app_id": "com.example.Notes",
                "app_ids": ["com.example.Mail"],
                "actions": [{"kind": "wait", "observation_id": "obs-1", "duration_ms": 5}],
            },
            {
                "op": "lease_acquire",
                "app_id": "com.example.Notes",
                "app_ids": ["com.example.Mail"],
                "lease_mode": "input",
            },
        ):
            res = await tool.execute("c-m4", payload, None, None, ctx)
            assert res.is_error is True, f"expected refusal for {payload}"
            assert res.details is not None
            assert res.details["code"] == "policy_denied"
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_minors_formatting_none_target_post_observe_policy_and_key_hardening(
    mock_computer_host: MockComputerHostServer,
    tmp_path: Path,
) -> None:
    """m1, m2, m4, n2: line_budget, hard-denied node mask, cycle guard, None target, key safety."""
    # m1: cyclic tree + unredacted AXSecureTextField + line_budget
    cyclic_tree = Tree(
        kind="full",
        nodes=(
            Node(ref="e1", parent="e2", index=0, role="AXGroup", name="CycleA"),
            Node(
                ref="e2",
                parent="e1",
                index=0,
                role="AXSecureTextField",
                name="Secret",
                value="pw123",
                redacted=False,
            ),
            Node(ref="e3", parent=None, index=0, role="AXButton", name="Top"),
            Node(ref="e4", parent="e3", index=0, role="AXStaticText", name="Extra"),
        ),
    )
    formatted_full = format_ax_tree(cyclic_tree, max_lines=10)
    assert "[REDACTED]" in formatted_full
    assert "pw123" not in formatted_full
    assert "Secret" not in formatted_full
    formatted_capped = format_ax_tree(cyclic_tree, max_lines=1)
    assert "more nodes" in formatted_capped

    # m4: LocalOperatorComputer names hard-denied + corrupt/symlinked policy file fails closed
    assert is_hard_denied_app("LocalOperatorComputer") is True
    assert is_hard_denied_app("Local Operator Computer") is True

    corrupt_root = tmp_path / "corrupt-cfg"
    corrupt_store = ComputerPolicyStore(corrupt_root)
    corrupt_store.policy_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_store.policy_path.write_text("not-valid-json!", encoding="utf-8")
    with pytest.raises(PolicyError) as corrupt_exc:
        corrupt_store.block_app("com.example.Notes", authority="operator_ui")
    assert corrupt_exc.value.code is ErrorCode.POLICY_DENIED

    symlink_root = tmp_path / "symlink-cfg"
    symlink_store = ComputerPolicyStore(symlink_root)
    symlink_store.policy_path.parent.mkdir(parents=True, exist_ok=True)
    decoy = tmp_path / "decoy.json"
    decoy.write_text("{}", encoding="utf-8")
    symlink_store.policy_path.symlink_to(decoy)
    with pytest.raises(PolicyError) as sym_exc:
        symlink_store.block_app("com.example.Notes", authority="operator_ui")
    assert sym_exc.value.code is ErrorCode.POLICY_DENIED

    # m2 + n2: observe handles target=None safely AND blocks hard-denied returned window_title
    controller = ComputerUseWorkerController(
        session_id="sess-m2n2",
        config_dir=mock_computer_host.config_root,
    )
    ctx = ToolContext(
        session_id="sess-m2n2",
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    try:
        # m2: target=None + line_budget=1 honored in output
        mock_computer_host.next_observe_overrides.append({"target": None})
        res_none = await tool.execute(
            "c-none",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax", "line_budget": 1},
            None,
            None,
            ctx,
        )
        assert res_none.is_error is False
        assert "more nodes" in res_none.text

        # n2: a Keychain-consent-looking window title is NOT refused by Python
        # policy — titles are locale-dependent and never a policy input; the
        # native companion refuses OS consent surfaces at the boundary.
        mock_computer_host.next_observe_overrides.append(
            {"window_title": "Keychain Access wants to use your confidential information"}
        )
        res_title = await tool.execute(
            "c-title",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_title.is_error is False
    finally:
        await controller.dispose()


def test_wave1_control_char_bypass_hard_deny_block_app_and_strict_version(
    isolated_config_root: Path,
) -> None:
    """Regression coverage for BLOCKER-1, MAJOR-1, and MINOR-2."""
    store = ComputerPolicyStore(isolated_config_root)
    store.block_app("com.apple.iWork.Numbers", authority="operator_ui")

    # BLOCKER-1: NUL, C0/DEL/C1 control chars, and invisible format chars fail closed
    # across is_hard_denied_app(), Target, and ComputerPolicyStore.evaluate().
    malicious_ids = (
        "com.apple.securityagent\x00",
        "com.apple.securityagent\n",
        "com.apple.securityagent\r",
        "com.apple.securityagent\x1f",
        "com.apple.securityagent\x7f",
        "com.apple.securityagent\u200b",
        "com.apple.iwork.numbers\x00",
        "com.apple.iwork.numbers\n",
        "com.apple.iwork.numbers\r",
        "com.apple.iwork.numbers\x1f",
        "com.apple.iwork.numbers\x7f",
        "com.bitwarden.desktop\x00",
        "consent.exe\x00",
        "   ",
        "a" * 257,
    )
    for bad_id in malicious_ids:
        assert is_hard_denied_app(bad_id) is True, bad_id
        with pytest.raises(ValidationError):
            Target(app_id=bad_id)
        decision = store.evaluate(
            bad_id,
            session_id="s-sec",
            allowed_app_ids=[bad_id, "com.apple.iwork.numbers"],
        )
        assert decision.allowed is False, bad_id
        assert decision.code is ErrorCode.POLICY_DENIED, bad_id

    # MAJOR-1: block_app() refuses the companion's own controls with HARD_DENIED_SURFACE
    for denied in (
        "com.local-operator.computer",
        "com.local-operator.computer.hotkey-helper",
        "local-operator-computer",
        "LocalOperatorComputer",
    ):
        with pytest.raises(PolicyError) as exc_info:
            store.block_app(denied, authority="operator_ui")
        assert exc_info.value.code is ErrorCode.HARD_DENIED_SURFACE
    assert store.list_blocked_apps() == ["com.apple.iwork.numbers"]

    # Credential apps are ordinary user-blockable entries in Python now.
    assert store.block_app("com.1password.1password", authority="operator_ui") == [
        "com.1password.1password",
        "com.apple.iwork.numbers",
    ]
    assert store.evaluate("com.1password.1password", session_id="s-sec").blocked_by_user is True
    assert store.unblock_app("com.1password.1password", authority="operator_ui") is True

    # MAJOR-1: legacy v1 denied_apps containing companion self-control entries are
    # filtered from list_blocked_apps() while remaining unconditionally enforced;
    # credential entries stay as ordinary user block-list entries.
    store.policy_path.write_text(
        json.dumps(
            {
                "version": 1,
                "denied_apps": [
                    "Com.Example.BlockedLegacy",
                    "com.local-operator.computer",
                    "com.1password.1password",
                ],
            }
        ),
        encoding="utf-8",
    )
    assert store.list_blocked_apps() == ["com.1password.1password", "com.example.blockedlegacy"]
    d_hard = store.evaluate("com.local-operator.computer", session_id="s-sec")
    assert d_hard.allowed is False
    assert d_hard.code is ErrorCode.HARD_DENIED_SURFACE
    d_cred = store.evaluate("com.1password.1password", session_id="s-sec")
    assert d_cred.allowed is False
    assert d_cred.code is ErrorCode.POLICY_DENIED
    assert d_cred.blocked_by_user is True

    # MINOR-2: boolean version (e.g. {"version": true}) fails closed as corrupt policy
    for bad_payload in (
        {"version": True, "blocked_apps": []},
        {"version": False, "blocked_apps": []},
        {"version": "2", "blocked_apps": []},
        {"version": 2, "blocked_apps": ["com.example.notes\x00"]},
    ):
        store.policy_path.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(PolicyError) as bad_pol_exc:
            store.list_blocked_apps()
        assert bad_pol_exc.value.code is ErrorCode.POLICY_DENIED
        d_corrupt = store.evaluate("com.example.Notes", session_id="s-sec")
        assert d_corrupt.allowed is False
        assert d_corrupt.code is ErrorCode.POLICY_DENIED


# --- Process-name coverage --------------------------------------------------------
#
# Under blanket access an app missing from the policy boundaries is reachable by
# default. The only app-name boundary Python still owns is the companion's own
# controls (self-protection); credential apps, OS security agents and Settings
# panes are refused by the native engine, not by a Python name list (design §4.6).

#: Companion self-protection ids that must be refused as ``hard_denied_surface``
#: however they are spelled.
_COMPANION_OWN_BY_PROCESS_NAME: tuple[str, ...] = (
    "local-operator-computer",
    "LocalOperatorComputer",
    r"C:\Program Files\Local Operator Computer\local-operator-computer.exe",
    "/usr/bin/local-operator-computer",
    "com.local-operator.computer",
    "com.local-operator.computer.hotkey-helper",
)

#: Credential apps / OS security agents the native engine owns: Python must NOT
#: deny them by name, but the user may still voluntarily block them.
_NATIVE_OWNED_NAMES: tuple[str, ...] = (
    "1password.exe",
    "1password",
    "keepassxc",
    "bitwarden.exe",
    "seahorse",
    "lockapp.exe",
    "com.1password.1password",
    "com.apple.keychainaccess",
    "com.apple.passwords",
    "com.apple.SecurityAgent",
    "consent.exe",
    "polkit-gnome-authentication-agent-1",
    "pinentry-mac",
)

#: Ordinary apps that must stay ALLOWED with an empty block list: no substring
#: or prefix leakage from the companion self-protection entries.
_ALLOWED_WITH_EMPTY_BLOCK_LIST: tuple[str, ...] = (
    "com.apple.iWork.Numbers",
    "com.apple.finder",
    "notepad.exe",
    "slack.exe",
    "firefox",
    "passwords-demo.exe",
    "keepassxc-helper-not-real",
    "local-operator-computer-helper-not-real",
    "notlocaloperatorcomputer.exe",
    "com.local-operator.computerx",
    "com.example.local-operator.computer",
)


def _spelling_variants(app_id: str) -> tuple[str, ...]:
    """Spellings under which one process can reach policy (case, ``.exe``, path)."""
    bare = app_id[: -len(".exe")] if app_id.lower().endswith(".exe") else app_id
    return (
        app_id,
        app_id.upper(),
        app_id.lower(),
        app_id.swapcase(),
        f"  {app_id}  ",
        bare,
        f"{app_id}.exe",
        f"{app_id}.EXE",
        f"{bare}.Exe",
        rf"C:\Program Files\Vendor\{app_id}",
        rf"C:\Program Files\Vendor\{bare}.exe",
        rf"\\server\share\{app_id}",
        f"/usr/bin/{app_id}",
        f"/opt/vendor/bin/{bare}",
        rf"C:\mixed/separators\{app_id}",
        f"{app_id}/",
        f"/usr/bin/{app_id}/",
        f"{app_id}\\",
    )


@pytest.mark.parametrize("app_id", _COMPANION_OWN_BY_PROCESS_NAME)
def test_companion_own_controls_are_refused_by_process_name(
    isolated_config_root: Path,
    app_id: str,
) -> None:
    store = ComputerPolicyStore(isolated_config_root)

    assert is_hard_denied_app(app_id) is True
    decision = store.evaluate(Target(app_id=app_id), session_id="s-proc")
    assert decision.allowed is False
    assert decision.code is ErrorCode.HARD_DENIED_SURFACE
    assert decision.blocked_by_user is False

    # Narrowing app_ids can never re-admit the companion's own controls.
    narrowed = store.evaluate(
        Target(app_id=app_id),
        session_id="s-proc",
        allowed_app_ids=[app_id],
    )
    assert narrowed.allowed is False
    assert narrowed.code is ErrorCode.HARD_DENIED_SURFACE


@pytest.mark.parametrize("app_id", _NATIVE_OWNED_NAMES)
def test_native_owned_names_are_not_denied_by_python(
    isolated_config_root: Path,
    app_id: str,
) -> None:
    """Credential apps / OS security agents are the companion's boundary, not a name list."""
    store = ComputerPolicyStore(isolated_config_root)
    assert is_hard_denied_app(app_id) is False
    decision = store.evaluate(Target(app_id=app_id), session_id="s-native")
    assert decision.allowed is True
    assert decision.code is None
    assert decision.blocked_by_user is False

    # The user can still voluntarily block and unblock such an app.
    assert store.block_app(app_id, authority="operator_ui") == [app_id.lower()]
    blocked = store.evaluate(Target(app_id=app_id), session_id="s-native")
    assert blocked.allowed is False
    assert blocked.code is ErrorCode.POLICY_DENIED
    assert blocked.blocked_by_user is True
    assert store.unblock_app(app_id, authority="operator_ui") is True


@pytest.mark.parametrize("app_id", _ALLOWED_WITH_EMPTY_BLOCK_LIST)
def test_process_name_deny_entries_do_not_leak_to_unrelated_apps(
    isolated_config_root: Path,
    app_id: str,
) -> None:
    store = ComputerPolicyStore(isolated_config_root)
    assert store.list_blocked_apps() == []

    assert is_hard_denied_app(app_id) is False
    decision = store.evaluate(Target(app_id=app_id), session_id="s-proc")
    assert decision.allowed is True
    assert decision.code is None
    assert decision.blocked_by_user is False


def test_companion_self_protection_spelling_sweep(
    isolated_config_root: Path,
) -> None:
    """No case, ``.exe`` or path spelling flips a decision in either direction."""
    store = ComputerPolicyStore(isolated_config_root)

    denied_seeds = ("local-operator-computer", "com.local-operator.computer.hotkey-helper")
    for seed in denied_seeds:
        for variant in _spelling_variants(seed):
            assert is_hard_denied_app(variant) is True, (seed, variant)
            decision = store.evaluate(variant, session_id="s-sweep")
            assert decision.allowed is False, (seed, variant)
            assert decision.code is ErrorCode.HARD_DENIED_SURFACE, (seed, variant)

    for seed in _ALLOWED_WITH_EMPTY_BLOCK_LIST:
        for variant in _spelling_variants(seed):
            assert is_hard_denied_app(variant) is False, (seed, variant)
            decision = store.evaluate(variant, session_id="s-sweep")
            assert decision.allowed is True, (seed, variant)

    # Equality only, never substring/suffix: a denied name embedded in a longer
    # process name, or a bare name that is the tail of a bundle id, is unrelated.
    for unrelated in (
        "finder",
        "local-operator-computer-helper-not-real",
        "notlocaloperatorcomputer.exe",
        "com.local-operator.computerx",
        "com.example.local-operator.computer",
        "com.example.1password",
        "not-bitwarden",
    ):
        assert is_hard_denied_app(unrelated) is False, unrelated
        assert store.evaluate(unrelated, session_id="s-sweep").allowed is True, unrelated


def test_user_block_list_matches_every_spelling_of_a_process(
    isolated_config_root: Path,
) -> None:
    store = ComputerPolicyStore(isolated_config_root)
    assert store.block_app("slack.exe", authority="operator_ui") == ["slack.exe"]

    for blocked in (
        "slack.exe",
        "slack",
        "Slack.EXE",
        r"C:\Program Files\Slack\slack.exe",
        "/opt/slack/slack",
    ):
        assert store.is_user_blocked_app(blocked) is True, blocked
        decision = store.evaluate(Target(app_id=blocked), session_id="s-ubl")
        assert decision.allowed is False, blocked
        assert decision.code is ErrorCode.POLICY_DENIED, blocked
        assert decision.blocked_by_user is True, blocked
        # The removal hint names the STORED entry: removing the requested
        # spelling would report "not on the block list".
        assert "lop computer blocklist remove slack.exe'" in decision.reason, blocked
        # Narrowing app_ids never overrides the user block list.
        narrowed = store.evaluate(blocked, session_id="s-ubl", allowed_app_ids=[blocked])
        assert narrowed.blocked_by_user is True, blocked

    exact = store.evaluate("slack.exe", session_id="s-ubl")
    assert "blocked as" not in exact.reason
    via_variant = store.evaluate("slack", session_id="s-ubl")
    assert "(blocked as 'slack.exe')" in via_variant.reason

    for allowed in ("notslack.exe", "slackware", "slack-helper.exe", "com.tinyspeck.slackmacgap"):
        assert store.is_user_blocked_app(allowed) is False, allowed
        decision = store.evaluate(Target(app_id=allowed), session_id="s-ubl")
        assert decision.allowed is True, allowed
        assert decision.blocked_by_user is False, allowed

    # Removal stays by exact stored entry, and lifts every spelling at once.
    assert store.unblock_app("slack", authority="operator_ui") is False
    assert store.is_user_blocked_app("slack") is True
    assert store.unblock_app("slack.exe", authority="operator_ui") is True
    for restored in ("slack.exe", "slack", "Slack.EXE", "/opt/slack/slack"):
        assert store.evaluate(restored, session_id="s-ubl").allowed is True, restored

    # The stored entry's own forms are compared too: a bare name or a full path
    # on the list covers the ``.exe`` image and other install locations.
    store.block_app("Discord", authority="operator_ui")
    store.block_app(r"C:\Tools\Zoom\Zoom.exe", authority="operator_ui")
    assert store.list_blocked_apps() == [r"c:\tools\zoom\zoom.exe", "discord"]
    for blocked in ("discord.exe", r"C:\Users\me\AppData\Local\Discord\Discord.exe", "zoom"):
        decision = store.evaluate(blocked, session_id="s-ubl")
        assert decision.blocked_by_user is True, blocked
    assert store.evaluate("zoom", session_id="s-ubl").reason.count("blocked as") == 1
    for allowed in ("discordptb", "zoomit.exe"):
        assert store.evaluate(allowed, session_id="s-ubl").allowed is True, allowed


def test_user_block_list_bundle_id_matching_is_unchanged(
    isolated_config_root: Path,
) -> None:
    store = ComputerPolicyStore(isolated_config_root)
    store.block_app("com.apple.iWork.Numbers", authority="operator_ui")

    denied = store.evaluate(Target(app_id="com.apple.iwork.numbers"), session_id="s-mac")
    assert denied.allowed is False
    assert denied.code is ErrorCode.POLICY_DENIED
    assert denied.blocked_by_user is True
    assert "lop computer blocklist remove com.apple.iwork.numbers'" in denied.reason
    assert "blocked as" not in denied.reason

    for allowed in ("com.apple.iWork.Pages", "com.apple.iWork", "numbers", "iwork.numbers"):
        decision = store.evaluate(Target(app_id=allowed), session_id="s-mac")
        assert decision.allowed is True, allowed
        assert store.is_user_blocked_app(allowed) is False, allowed


def test_block_app_refuses_companion_own_controls(
    isolated_config_root: Path,
) -> None:
    store = ComputerPolicyStore(isolated_config_root)

    # Already protected by self-protection, so it must not be storable (a stored
    # copy would look removable) nor "unblockable".
    for denied in (
        "local-operator-computer",
        "LocalOperatorComputer",
        "Local Operator Computer",
        r"C:\Program Files\Local Operator Computer\local-operator-computer.exe",
        "/usr/bin/local-operator-computer",
        "com.local-operator.computer",
    ):
        with pytest.raises(PolicyError) as block_exc:
            store.block_app(denied, authority="operator_ui")
        assert block_exc.value.code is ErrorCode.HARD_DENIED_SURFACE, denied
        with pytest.raises(PolicyError) as unblock_exc:
            store.unblock_app(denied, authority="operator_cli")
        assert unblock_exc.value.code is ErrorCode.HARD_DENIED_SURFACE, denied
    assert store.list_blocked_apps() == []
    assert not store.policy_path.exists()

    # A policy file written before this boundary existed may already hold one:
    # it is filtered from the removable list and stays refused.
    store.policy_path.write_text(
        json.dumps({"version": 2, "blocked_apps": ["local-operator-computer.exe", "slack.exe"]}),
        encoding="utf-8",
    )
    assert store.list_blocked_apps() == ["slack.exe"]
    decision = store.evaluate("local-operator-computer.exe", session_id="s-proc")
    assert decision.code is ErrorCode.HARD_DENIED_SURFACE
    assert decision.blocked_by_user is False


@pytest.mark.asyncio
async def test_computer_tool_refuses_companion_own_controls_on_the_real_path(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """The tool refuses the companion's own controls both as requested and as returned."""
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.block_app("slack.exe", authority="operator_ui")
    controller = ComputerUseWorkerController(
        session_id="sess-proc",
        config_dir=mock_computer_host.config_root,
    )
    ctx = ToolContext(
        session_id="sess-proc",
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    try:
        # Requested directly, in the spellings the Windows/Linux companions use.
        for call_id, app_id in (
            ("c-win", "local-operator-computer.exe"),
            ("c-bundle", "com.local-operator.computer"),
            ("c-path", r"C:\Program Files\Local Operator Computer\local-operator-computer.exe"),
        ):
            res = await tool.execute(
                call_id,
                {"op": "observe", "app_id": app_id, "mode": "ax"},
                None,
                None,
                ctx,
            )
            assert res.is_error is True, app_id
            assert res.details is not None
            assert res.details["code"] == "hard_denied_surface", app_id

        # Requested as an ordinary app, but the companion resolved the target to
        # its own controls: refused before anything is emitted or cached.
        mock_computer_host.next_observe_overrides.append(
            {"target": {"app_id": "local-operator-computer.exe", "window_id": "w-self"}}
        )
        res_redirect = await tool.execute(
            "c-redirect",
            {"op": "observe", "app_id": "com.example.Notes", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_redirect.is_error is True
        assert res_redirect.details is not None
        assert res_redirect.details["code"] == "hard_denied_surface"

        # User block list holds on the real path for a spelling the user never typed.
        res_blocked = await tool.execute(
            "c-user-blocked",
            {"op": "observe", "app_id": "slack", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_blocked.is_error is True
        assert res_blocked.details is not None
        assert res_blocked.details["code"] == "policy_denied"
        assert res_blocked.details["details"]["blocked_by_user"] is True
        assert "blocklist remove slack.exe'" in res_blocked.details["message"]

        # Control: an ordinary process name is still observable.
        res_ok = await tool.execute(
            "c-ok",
            {"op": "observe", "app_id": "notepad.exe", "mode": "ax"},
            None,
            None,
            ctx,
        )
        assert res_ok.is_error is False
    finally:
        await controller.dispose()


@pytest.mark.asyncio
async def test_computer_tool_has_no_title_keyword_list_in_the_decision_path(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """Titles and credential app names never deny in Python on the real path.

    A window titled 'Keychain Access …' on a non-secure host (Secure Input
    false) and a credential-vault app id are observed normally; the native
    companion and OS consent/security surfaces are the boundary instead.
    """
    controller = ComputerUseWorkerController(
        session_id="sess-titles",
        config_dir=mock_computer_host.config_root,
    )
    ctx = ToolContext(
        session_id="sess-titles",
        memory_config_dir=str(mock_computer_host.config_root),
        computer_worker=controller,
    )
    tool = build_computer_tool(ctx)
    assert tool is not None
    try:
        for call_id, title in (
            ("c-keychain", "Keychain Access wants to use your confidential information"),
            ("c-passwords", "Passwords"),
            ("c-pane", "Privacy & Security"),
            ("c-uac", "User Account Control"),
        ):
            mock_computer_host.next_observe_overrides.append({"window_title": title})
            res = await tool.execute(
                call_id,
                {"op": "observe", "app_id": "com.apple.systempreferences", "mode": "ax"},
                None,
                None,
                ctx,
            )
            assert res.is_error is False, title

        for call_id, app_id in (
            ("c-1p", "com.1password.1password"),
            ("c-keychain-app", "com.apple.keychainaccess"),
            ("c-passwords-app", "1password.exe"),
        ):
            res = await tool.execute(
                call_id,
                {"op": "observe", "app_id": app_id, "mode": "ax"},
                None,
                None,
                ctx,
            )
            assert res.is_error is False, app_id
    finally:
        await controller.dispose()
