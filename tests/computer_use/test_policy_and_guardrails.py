"""Policy store, hard deny-list, V7 voice guard, and batch per-action Guardrails tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from local_operator.computer_use.policy import (
    ComputerPolicyStore,
    PolicyError,
    VoiceApprovalForbiddenError,
    approval_signed_payload,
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
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")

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
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")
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
async def test_act_and_batch_reject_target_app_spoofing_and_secure_input(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """B2: Spoofed app_id mismatch and cached secure_input=True fail closed; target sent on RPC."""
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")
    store.grant("com.example.Other", scope="persistent", authority="operator_ui")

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
        assert "spoofing" in spoof_act.text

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
        assert "spoofing" in spoof_batch.text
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
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")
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
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")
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


def test_es256_anchor_verification_and_no_hmac_downgrade(
    isolated_config_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3: ES256 verifies via OperatorAnchor.spki (raw point & DER) and refuses HMAC downgrade."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    from local_operator.operator import trust as op_trust
    from local_operator.operator.verify import key_id_for

    priv = ec.generate_private_key(ec.SECP256R1())
    pub = priv.public_key()
    raw_point = pub.public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    der_spki = pub.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    store = ComputerPolicyStore(isolated_config_root)

    # 1. operator_signed WITHOUT es256_signature MUST FAIL (never downgrade to HMAC!)
    with pytest.raises(PolicyError) as exc_info:
        store.grant("com.example.Notes", scope="persistent", authority="operator_signed")
    assert exc_info.value.code is ErrorCode.UNAUTHORIZED

    # 2. Verify with real OperatorAnchor (65-byte uncompressed point)
    anchor_raw = op_trust.OperatorAnchor(
        key_id=key_id_for(raw_point),
        spki=raw_point,
        backend="file_only",
        presence=False,
    )
    monkeypatch.setattr(
        op_trust,
        "load_anchor",
        lambda uid=None: op_trust.AnchorLoad(
            anchor=anchor_raw,
            path=isolated_config_root / "anchor.json",
            root_owned=True,
            reason="",
            exists=True,
        ),
    )
    now_ts = 1797350000
    payload = approval_signed_payload(
        app_id="com.example.Notes",
        scope="persistent",
        session_id="",
        decision="allow",
        granted_at=now_ts,
        expires_at=0,
        authority="operator_signed",
    )
    sig_b64 = base64.b64encode(priv.sign(payload, ec.ECDSA(hashes.SHA256()))).decode("ascii")
    grant = store.grant(
        "com.example.Notes",
        scope="persistent",
        authority="operator_signed",
        es256_signature=sig_b64,
        now=float(now_ts),
    )
    assert grant.sig_alg == "es256"
    assert store.evaluate("com.example.Notes", session_id="s1").allowed is True

    # 3. Also verifies when anchor.spki carries DER SubjectPublicKeyInfo bytes
    anchor_der = op_trust.OperatorAnchor(
        key_id=key_id_for(der_spki),
        spki=der_spki,
        backend="file_only",
        presence=False,
    )
    monkeypatch.setattr(
        op_trust,
        "load_anchor",
        lambda uid=None: op_trust.AnchorLoad(
            anchor=anchor_der,
            path=isolated_config_root / "anchor.json",
            root_owned=True,
            reason="",
            exists=True,
        ),
    )
    assert store.evaluate("com.example.Notes", session_id="s1").allowed is True

    # 4. Unusable anchor (root_owned=False) fails closed!
    monkeypatch.setattr(
        op_trust,
        "load_anchor",
        lambda uid=None: op_trust.AnchorLoad(
            anchor=anchor_raw,
            path=isolated_config_root / "anchor.json",
            root_owned=False,
            reason="not root-owned",
            exists=True,
        ),
    )
    assert store.evaluate("com.example.Notes", session_id="s1").allowed is False

    # 5. Tampered on-disk grant claiming operator_signed with hmac-sha256 fails closed!
    store.grant("com.example.Mail", scope="persistent", authority="operator_ui")
    raw = json.loads(store.policy_path.read_text(encoding="utf-8"))
    for row in raw["grants"]:
        if row["app_id"] == "com.example.mail":
            row["authority"] = "operator_signed"
    store.policy_path.write_text(json.dumps(raw), encoding="utf-8")
    assert store.evaluate("com.example.Mail", session_id="s1").allowed is False


@pytest.mark.asyncio
async def test_params_app_ids_narrowing_enforced_on_direct_ops(
    mock_computer_host: MockComputerHostServer,
) -> None:
    """M4: params.app_ids strictly narrows direct ops and never widens closure allowed_app_ids."""
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")
    store.grant("com.example.Mail", scope="persistent", authority="operator_ui")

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

    # m4: LocalOperatorComputer names hard-denied + corrupt/symlinked policy.key refused cleanly
    assert is_hard_denied_app("LocalOperatorComputer") is True
    assert is_hard_denied_app("Local Operator Computer") is True

    corrupt_root = tmp_path / "corrupt-cfg"
    corrupt_store = ComputerPolicyStore(corrupt_root)
    corrupt_store.key_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_store.key_path.write_text("not-valid-hex!", encoding="utf-8")
    with pytest.raises(PolicyError) as corrupt_exc:
        corrupt_store.grant("com.example.Notes", scope="persistent", authority="operator_ui")
    assert corrupt_exc.value.code is ErrorCode.INTERNAL_ERROR

    symlink_root = tmp_path / "symlink-cfg"
    symlink_store = ComputerPolicyStore(symlink_root)
    symlink_store.key_path.parent.mkdir(parents=True, exist_ok=True)
    decoy = tmp_path / "decoy.key"
    decoy.write_text("aa" * 32, encoding="utf-8")
    symlink_store.key_path.symlink_to(decoy)
    with pytest.raises(PolicyError) as sym_exc:
        symlink_store.grant("com.example.Notes", scope="persistent", authority="operator_ui")
    assert sym_exc.value.code is ErrorCode.POLICY_DENIED

    # m2 + n2: observe handles target=None safely AND blocks hard-denied returned window_title
    store = ComputerPolicyStore(mock_computer_host.config_root)
    store.grant("com.example.Notes", scope="persistent", authority="operator_ui")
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

        # n2: returned Keychain consent window title refused before emitting!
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
        assert res_title.is_error is True
        assert res_title.details is not None
        assert res_title.details["code"] == "hard_denied_surface"
    finally:
        await controller.dispose()
