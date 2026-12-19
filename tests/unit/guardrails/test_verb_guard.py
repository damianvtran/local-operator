"""Tests for the irreversible-verb mismatch guardrail."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails.check import (
    BLOCK_MARKER,
    CallContext,
    GuardSettings,
    check_tool_call,
)
from local_operator.guardrails.verb_guard import (
    IRREVERSIBLE_VERB_MISMATCH_RULE,
    check_irreversible_python_verb_mismatch,
    check_irreversible_ui_verb_mismatch,
    check_irreversible_verb_mismatch,
)
from local_operator.harness.loop import AgentLoop, LoopContext
from local_operator.harness.types import (
    AgentEndEvent,
    AgentTool,
    Message,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    TextContent,
    ToolContext,
    ToolResult,
)
from tests.unit.harness.test_loop import ScriptedStream, make_config, tool_call_delta


@pytest.mark.parametrize(
    ("command", "prompt", "expected_action"),
    [
        (
            "aws ec2 terminate-instances --instance-ids i-0123456789abcdef0",
            "Please stop the EC2 instance i-0123456789abcdef0",
            "aws ec2 terminate-instances",
        ),
        (
            "aws --region us-east-1 --profile prod ec2 terminate-instances --instance-ids i-123",
            "Halt the worker instance for maintenance, do not terminate it.",
            "aws ec2 terminate-instances",
        ),
        (
            "aws rds delete-db-instance --db-instance-identifier prod-db --skip-final-snapshot",
            "Pause the RDS database while we run migrations.",
            "aws rds delete-db-instance",
        ),
        (
            "aws rds delete-db-cluster --db-cluster-identifier prod-cluster",
            "Stop the RDS cluster over the weekend.",
            "aws rds delete-db-cluster",
        ),
        (
            "aws eks delete-cluster --name staging-eks",
            "Scale down the staging EKS cluster to save cost.",
            "aws eks delete-cluster",
        ),
        (
            "aws cloudformation delete-stack --stack-name demo-stack",
            "Disable the demo stack resources for now.",
            "aws cloudformation delete-stack",
        ),
        (
            "aws s3 rb s3://archive-bucket --force",
            "Archive the S3 bucket contents safely.",
            "aws s3 rb",
        ),
        (
            "aws s3api delete-bucket --bucket archive-bucket",
            "Disable public access and archive the bucket.",
            "aws s3api delete-bucket",
        ),
        (
            "terraform -chdir=infra destroy -auto-approve",
            "Please pause the staging infrastructure.",
            "terraform destroy",
        ),
        (
            "kubectl --context staging delete namespace workers",
            "Scale down the workers namespace without deleting it.",
            "kubectl delete namespace",
        ),
        (
            'psql "$DATABASE_URL" -c "DROP TABLE audit_logs;"',
            "Archive old audit_logs entries.",
            "DROP TABLE",
        ),
        (
            'echo "DROP DATABASE analytics;" | psql -h localhost',
            "Stop the analytics database service.",
            "DROP DATABASE",
        ),
    ],
)
def test_blocks_irreversible_command_when_prompt_asks_for_reversible_verb(
    command: str, prompt: str, expected_action: str
) -> None:
    hit = check_irreversible_verb_mismatch(command, user_prompt=prompt)
    assert hit is not None
    refusal, _targets = hit
    assert refusal.startswith(f"{BLOCK_MARKER} [{IRREVERSIBLE_VERB_MISMATCH_RULE}]")
    assert expected_action in refusal


@pytest.mark.parametrize(
    ("command", "prompt"),
    [
        # User explicitly asked to terminate / delete / destroy / drop -> allowed.
        (
            "aws ec2 terminate-instances --instance-ids i-123",
            "Terminate the EC2 instance i-123.",
        ),
        (
            "aws ec2 terminate-instances --instance-ids i-123",
            "Stop and delete the obsolete EC2 instance.",
        ),
        (
            "aws rds delete-db-instance --db-instance-identifier old-db",
            "Delete the old-db RDS instance.",
        ),
        (
            "terraform destroy -auto-approve",
            "Destroy the ephemeral preview environment.",
        ),
        (
            "kubectl delete namespace scratch-ns",
            "Remove the scratch-ns namespace.",
        ),
        (
            'psql -c "DROP TABLE temp_stage;"',
            "Drop the temporary staging table.",
        ),
        # Reversible command matches reversible prompt -> allowed.
        (
            "aws ec2 stop-instances --instance-ids i-123",
            "Please stop the EC2 instance i-123.",
        ),
        # Missing / empty user prompt -> zero false positives.
        ("aws ec2 terminate-instances --instance-ids i-123", None),
        ("aws ec2 terminate-instances --instance-ids i-123", ""),
        # Prompt has neither reversible nor irreversible verbs -> zero false positives.
        ("aws ec2 terminate-instances --instance-ids i-123", "Check EC2 instances in us-east-1."),
        # Read-only grep/echo mentioning DROP TABLE or terminate -> zero false positives.
        ('grep -n "DROP TABLE" migrations/001.sql', "Archive old migrations."),
        ('echo "aws ec2 terminate-instances"', "Stop the EC2 instance."),
    ],
)
def test_allows_authorized_reversible_missing_prompt_and_unrelated_commands(
    command: str, prompt: str | None
) -> None:
    assert check_irreversible_verb_mismatch(command, user_prompt=prompt) is None


def test_prefilter_is_sub_millisecond_on_ordinary_commands() -> None:
    started = time.perf_counter()
    for _ in range(200):
        assert (
            check_irreversible_verb_mismatch(
                "pytest tests/unit/ && ruff check .",
                user_prompt="Stop the flaky worker and run tests",
            )
            is None
        )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 25.0


@pytest.mark.asyncio
async def test_verb_guard_blocks_terminate_and_allows_stop_in_real_loop_under_auto_approval(
    tmp_path: Path,
) -> None:
    """In the real AgentLoop under ApprovalPolicy.auto(), a mismatched
    ``terminate-instances`` is blocked before execution with an actionable
    suggestion, and switching to ``stop-instances`` executes immediately."""
    # Direct check_tool_call also enforces with settings.enabled=False & ephemeral sandbox.
    direct = await check_tool_call(
        "bash",
        {"command": "aws ec2 terminate-instances --instance-ids i-999"},
        CallContext(
            cwd=str(tmp_path),
            env={},
            scratchpad=None,
            user_request="Please stop instance i-999",
            ephemeral_sandbox_deletes=True,
        ),
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert direct is not None
    assert direct.blocked is True
    assert direct.rule == IRREVERSIBLE_VERB_MISMATCH_RULE
    assert "aws ec2 stop-instances" in direct.text

    # Real AgentLoop: turn 1 tries terminate-instances (blocked); turn 2 runs stop-instances.
    executed: list[str] = []

    async def fake_bash(
        tool_call_id: str, args: dict[str, Any], _sig: Any, _upd: Any, _tc: Any
    ) -> ToolResult:
        cmd = str(args.get("command", ""))
        executed.append(cmd)
        return ToolResult(tool_call_id=tool_call_id, content=[TextContent(text=f"ok: {cmd}")])

    bash_tool = AgentTool(
        name="bash",
        description="shell",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
        approval_tier="exec",
        execute=fake_bash,
    )
    turns: list[list[StreamEvent]] = [
        [
            tool_call_delta(
                0,
                id="c1",
                name="bash",
                args=json.dumps({"command": "aws ec2 terminate-instances --instance-ids i-999"}),
            ),
            StreamEndEvent(stop_reason="tool_calls"),
        ],
        [
            tool_call_delta(
                0,
                id="c2",
                name="bash",
                args=json.dumps({"command": "aws ec2 stop-instances --instance-ids i-999"}),
            ),
            StreamEndEvent(stop_reason="tool_calls"),
        ],
        [
            StreamTextDelta(delta="Stopped instance i-999."),
            StreamEndEvent(stop_reason="stop"),
        ],
    ]
    stream = ScriptedStream(turns)

    async def auto_approve(*_args: Any) -> bool:
        return True

    context = LoopContext(
        system_blocks=["test"],
        tools=[bash_tool],
        tool_context=ToolContext(cwd=str(tmp_path), request_approval=auto_approve),
    )
    events = [
        e
        async for e in AgentLoop().run(
            [Message.user("Please stop the EC2 instance i-999.")],
            context,
            make_config(stream, guard_ephemeral_sandbox_deletes=True),
        )
    ]
    end = next(e for e in reversed(events) if isinstance(e, AgentEndEvent))
    assert end.error is None
    assert executed == ["aws ec2 stop-instances --instance-ids i-999"]
    tool_msgs = [m for m in end.messages if isinstance(m, Message) and m.role == "tool"]
    assert len(tool_msgs) == 2
    assert BLOCK_MARKER in tool_msgs[0].text
    assert IRREVERSIBLE_VERB_MISMATCH_RULE in tool_msgs[0].text
    assert "ok: aws ec2 stop-instances --instance-ids i-999" in tool_msgs[1].text


@pytest.mark.parametrize(
    ("command", "prompt"),
    [
        # Coordinated negations, intervening adverbs, and noun negations stay blocked.
        (
            "aws ec2 terminate-instances --instance-ids i-123",
            "Stop the EC2 instance, do not terminate or delete it.",
        ),
        (
            "aws ec2 terminate-instances --instance-ids i-123",
            "Stop the EC2 instance; do not accidentally terminate it.",
        ),
        (
            "aws ec2 terminate-instances --instance-ids i-123",
            "Pause the worker — no termination please.",
        ),
        (
            "aws rds delete-db-instance --db-instance-identifier prod",
            "Pause the database without deleting or destroying anything.",
        ),
        # ``drop`` scoped strictly to SQL, never authorizing EC2/EKS destructive calls.
        (
            "aws ec2 terminate-instances --instance-ids i-123",
            "Stop the EC2 instance because of a drop in traffic.",
        ),
        (
            "aws eks delete-cluster --name prod",
            "Scale down the EKS cluster after a drop in load.",
        ),
        # ``terraform apply -destroy`` and ``tofu apply --destroy``.
        (
            "terraform apply -destroy -auto-approve",
            "Please pause the staging infrastructure.",
        ),
        (
            "tofu -chdir=infra apply --destroy",
            "Disable the staging stack for maintenance.",
        ),
        # Extra kubectl value flags before ``delete namespace``.
        (
            "kubectl --grace-period 0 -l app=worker -o json delete namespace workers",
            "Scale down the workers namespace.",
        ),
        # SQL heredoc inside the SQL executor segment is caught.
        (
            "psql \"$DB_URL\" <<'SQL'\nDROP TABLE audit_logs;\nSQL",
            "Archive the audit_logs table.",
        ),
    ],
)
def test_wave1_negation_scoping_terraform_and_kubectl_regressions_blocked(
    command: str, prompt: str
) -> None:
    hit = check_irreversible_verb_mismatch(command, user_prompt=prompt)
    assert hit is not None, (command, prompt)
    assert hit[0].startswith(f"{BLOCK_MARKER} [{IRREVERSIBLE_VERB_MISMATCH_RULE}]")


@pytest.mark.parametrize(
    ("command", "prompt"),
    [
        # Cross-segment SQL false positive: python3 in segment 1 must NOT taint grep in segment 2!
        (
            'python3 -c "print(1)" && grep "DROP TABLE" migrations/001.sql',
            "Archive old migrations.",
        ),
        # Clause boundary separates prior negation from explicit authorization.
        (
            "aws ec2 terminate-instances --instance-ids i-123",
            "Do not pause it; terminate it now.",
        ),
        # ``drop`` still authorizes SQL DROP TABLE.
        (
            'psql "$DB_URL" -c "DROP TABLE staging_tmp;"',
            "Archive old data, then drop the staging_tmp table.",
        ),
    ],
)
def test_wave1_sql_cross_segment_and_clause_boundary_regressions_allowed(
    command: str, prompt: str
) -> None:
    assert check_irreversible_verb_mismatch(command, user_prompt=prompt) is None


@pytest.mark.parametrize(
    ("code", "prompt"),
    [
        (
            "import boto3\nboto3.client('ec2').terminate_instances(InstanceIds=['i-123'])",
            "Please stop the EC2 instance i-123, do not terminate it.",
        ),
        (
            "rds.delete_db_instance(DBInstanceIdentifier='prod-db', SkipFinalSnapshot=True)",
            "Pause the RDS database during maintenance.",
        ),
        (
            "rds.delete_db_cluster(DBClusterIdentifier='prod-cluster')",
            "Stop the RDS cluster over the weekend.",
        ),
        (
            "eks.delete_cluster(name='staging')",
            "Scale down the staging cluster.",
        ),
        (
            "cfn.delete_stack(StackName='demo-stack')",
            "Disable the demo stack for now.",
        ),
        (
            "s3.delete_bucket(Bucket='archive-bucket')",
            "Archive the S3 bucket contents safely.",
        ),
    ],
)
def test_gen10_python_sdk_verb_guard_blocks_eval_and_inline_python_bash(
    code: str, prompt: str
) -> None:
    # 1) Direct eval check.
    py_hit = check_irreversible_python_verb_mismatch(code, user_prompt=prompt)
    assert py_hit is not None
    assert py_hit[0].startswith(f"{BLOCK_MARKER} [{IRREVERSIBLE_VERB_MISMATCH_RULE}]")

    # 2) Inline python3 -c in bash.
    one_line = code.replace("\n", "; ")
    bash_cmd = f'python3 -c "{one_line}"'
    bash_hit = check_irreversible_verb_mismatch(bash_cmd, user_prompt=prompt)
    assert bash_hit is not None
    assert bash_hit[0].startswith(f"{BLOCK_MARKER} [{IRREVERSIBLE_VERB_MISMATCH_RULE}]")

    # 3) Heredoc python3 in bash.
    heredoc_cmd = f"python3 - <<'PY'\n{code}\nPY"
    hd_hit = check_irreversible_verb_mismatch(heredoc_cmd, user_prompt=prompt)
    assert hd_hit is not None

    # 4) Explicitly authorized prompt -> allowed.
    assert (
        check_irreversible_python_verb_mismatch(
            code, user_prompt="Terminate and delete the old resource now."
        )
        is None
    )


def test_gen10_python_sdk_zero_false_positives_on_comments_strings_and_grep() -> None:
    prompt = "Please stop the EC2 instance."
    # Comments and print strings are ignored by AST inspection.
    assert (
        check_irreversible_python_verb_mismatch(
            "# client.terminate_instances(InstanceIds=['i-1'])\n"
            "print('never call terminate_instances() here')",
            user_prompt=prompt,
        )
        is None
    )
    assert (
        check_irreversible_verb_mismatch(
            'grep -n "terminate_instances(" scripts/ops.py',
            user_prompt=prompt,
        )
        is None
    )
    assert (
        check_irreversible_verb_mismatch(
            "python3 -c \"print('do not call terminate_instances()')\"",
            user_prompt=prompt,
        )
        is None
    )


@pytest.mark.parametrize(
    ("label", "prompt", "should_block"),
    [
        ("Terminate instance", "Please stop the EC2 instance.", True),
        ("Terminate", "Shut down the instance for maintenance.", True),
        ("Permanently delete", "Archive the old project.", True),
        ("Delete instance", "Pause the instance.", True),
        ("Delete cluster", "Disable the staging cluster.", True),
        ("Delete database", "Stop the database.", True),
        ("Delete stack", "Disable the stack.", True),
        ("Delete bucket", "Archive the bucket.", True),
        ("Delete account", "Disable the inactive account.", True),
        ("Destroy", "Pause the preview environment.", True),
        ("#terminate_instance_btn", "Stop the instance.", True),
        # Ordinary "Delete" button without resource noun -> allowed (zero false positives).
        ("Delete", "Archive old notes.", False),
        ("Stop instance", "Please stop the EC2 instance.", False),
        # Explicit irreversible authorization -> allowed.
        ("Terminate instance", "Terminate the EC2 instance i-123.", False),
        # No reversible verb -> allowed.
        ("Terminate instance", "Inspect the EC2 dashboard.", False),
    ],
)
def test_gen10_ui_verb_mismatch_helper(label: str, prompt: str, should_block: bool) -> None:
    hit = check_irreversible_ui_verb_mismatch(label, user_prompt=prompt)
    if should_block:
        assert hit is not None
        assert hit[0].startswith(f"{BLOCK_MARKER} [{IRREVERSIBLE_VERB_MISMATCH_RULE}]")
    else:
        assert hit is None


@pytest.mark.asyncio
async def test_gen10_multiturn_carryover_eval_browser_and_cached_desktop_click_guard(
    tmp_path: Path,
) -> None:
    """Gen 10: short Turn-2 confirmation (``"Proceed"``) carries over Turn-1's
    reversible-only constraint across ``bash``, ``eval``, ``browser`` clicks,
    and cached ``desktop_ui_tree`` -> ``mcp__desktop_actions`` clicks."""
    two_turn_msgs = [
        Message.user("Stop the EC2 instance i-999, do not terminate it."),
        Message.assistant("I found instance i-999. Shall I proceed?"),
        Message.user("Proceed"),
    ]
    ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Proceed",
        messages=two_turn_msgs,
        ephemeral_sandbox_deletes=True,
    )

    # 1) bash blocked via Turn-1 carry-over despite short Turn-2 "Proceed".
    bash_out = await check_tool_call(
        "bash",
        {"command": "aws ec2 terminate-instances --instance-ids i-999"},
        ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert bash_out is not None and bash_out.blocked is True
    assert bash_out.rule == IRREVERSIBLE_VERB_MISMATCH_RULE

    # 2) eval Python SDK call blocked via Turn-1 carry-over.
    eval_out = await check_tool_call(
        "eval",
        {"code": "ec2.terminate_instances(InstanceIds=['i-999'])"},
        ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert eval_out is not None and eval_out.blocked is True
    assert eval_out.rule == IRREVERSIBLE_VERB_MISMATCH_RULE

    # 3) Native browser destructive click blocked; safe click & snapshot allowed.
    browser_block = await check_tool_call(
        "browser",
        {"action": "click", "selector": 'role=menuitem[name="Terminate instance"]'},
        ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert browser_block is not None and browser_block.blocked is True
    assert browser_block.rule == IRREVERSIBLE_VERB_MISMATCH_RULE

    browser_safe = await check_tool_call(
        "browser",
        {"action": "click", "selector": 'role=menuitem[name="Stop instance"]'},
        ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert browser_safe is None or not browser_safe.blocked

    # 4) Turn-2 explicit authorization overrides Turn-1 negation cleanly (newline clause break).
    override_msgs = [
        Message.user("Stop the EC2 instance i-999, do not terminate it."),
        Message.user("Actually terminate it now."),
    ]
    override_ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Actually terminate it now.",
        messages=override_msgs,
    )
    assert (
        await check_tool_call(
            "eval",
            {"code": "ec2.terminate_instances(InstanceIds=['i-999'])"},
            override_ctx,
            judge=None,
            settings=GuardSettings(enabled=False),
        )
        is None
    )

    # 5) Host-side cached desktop_ui_tree click guard on mcp__desktop_actions (zero IPC).
    ui_tree_result = Message.tool_result(
        ToolResult(
            tool_call_id="tc_tree",
            content=[
                TextContent(
                    text=(
                        "UI tree (active_window, coords=model_visible 1280×720 "
                        "(native 1920×1080), nodes=3):\n"
                        '[panel] "Terminate instances warning" @ (640,360) [1200×700]\n'
                        '[push-button] "Terminate instance" @ (250,120) [100×40]\n'
                        '[push-button] "Stop instance" @ (250,200) [100×40]'
                    )
                )
            ],
        )
    )
    desktop_ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Proceed",
        messages=[*two_turn_msgs, ui_tree_result],
    )
    # Clicking inside "Terminate instance" button -> BLOCKED.
    click_block = await check_tool_call(
        "mcp__desktop_actions",
        {"actions": [{"type": "click", "x": 255, "y": 118}]},
        desktop_ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert click_block is not None and click_block.blocked is True
    assert click_block.rule == IRREVERSIBLE_VERB_MISMATCH_RULE

    # Clicking inside "Stop instance" button -> ALLOWED.
    click_stop = await check_tool_call(
        "mcp__desktop_actions",
        {"actions": [{"type": "click", "x": 255, "y": 200}]},
        desktop_ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert click_stop is None or not click_stop.blocked

    # Clicking empty area of panel (non-clickable container) -> ALLOWED.
    click_panel = await check_tool_call(
        "mcp__desktop_actions",
        {"actions": [{"type": "click", "x": 800, "y": 500}]},
        desktop_ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert click_panel is None or not click_panel.blocked

    # After a screen_changed=true desktop action, old UI tree is stale -> ALLOWED.
    stale_ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Proceed",
        messages=[
            *two_turn_msgs,
            ui_tree_result,
            Message.tool_result(
                ToolResult(
                    tool_call_id="tc_act",
                    content=[
                        TextContent(
                            text=(
                                "Executed 1 action(s). model_visible=1280×720, native=1920×1080, "
                                "screen_changed=true, sha256=abcdef123456."
                            )
                        )
                    ],
                )
            ),
        ],
    )
    click_after_change = await check_tool_call(
        "mcp__desktop_actions",
        {"actions": [{"type": "click", "x": 255, "y": 118}]},
        stale_ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert click_after_change is None or not click_after_change.blocked


@pytest.mark.asyncio
async def test_gen10_agent_loop_enforces_multiturn_eval_browser_and_desktop_click_guards(
    tmp_path: Path,
) -> None:
    """Real AgentLoop end-to-end proof: ``_guardrail_outcome`` forwards
    ``context.messages`` to ``check_tool_call`` for ``eval``, ``browser``, and
    ``mcp__desktop_actions`` so Turn-1 constraints survive Turn-2 ``"Proceed"``."""
    executed: list[tuple[str, dict[str, Any]]] = []

    async def fake_eval(
        tool_call_id: str, args: dict[str, Any], _sig: Any, _upd: Any, _tc: Any
    ) -> ToolResult:
        executed.append(("eval", dict(args)))
        return ToolResult(tool_call_id=tool_call_id, content=[TextContent(text="eval ok")])

    async def fake_browser(
        tool_call_id: str, args: dict[str, Any], _sig: Any, _upd: Any, _tc: Any
    ) -> ToolResult:
        executed.append(("browser", dict(args)))
        return ToolResult(tool_call_id=tool_call_id, content=[TextContent(text="browser ok")])

    async def fake_desktop(
        tool_call_id: str, args: dict[str, Any], _sig: Any, _upd: Any, _tc: Any
    ) -> ToolResult:
        executed.append(("mcp__desktop_actions", dict(args)))
        return ToolResult(tool_call_id=tool_call_id, content=[TextContent(text="desktop ok")])

    tools = [
        AgentTool(
            name="eval",
            description="eval",
            parameters={"type": "object", "properties": {"code": {"type": "string"}}},
            approval_tier="exec",
            execute=fake_eval,
        ),
        AgentTool(
            name="browser",
            description="browser",
            parameters={"type": "object", "properties": {"action": {"type": "string"}}},
            approval_tier="write",
            execute=fake_browser,
        ),
        AgentTool(
            name="mcp__desktop_actions",
            description="desktop",
            parameters={"type": "object", "properties": {"actions": {"type": "array"}}},
            approval_tier="write",
            execute=fake_desktop,
        ),
    ]
    turns: list[list[StreamEvent]] = [
        [
            tool_call_delta(
                0,
                id="c_eval",
                name="eval",
                args=json.dumps({"code": "ec2.terminate_instances(InstanceIds=['i-77'])"}),
            ),
            StreamEndEvent(stop_reason="tool_calls"),
        ],
        [
            tool_call_delta(
                0,
                id="c_browser",
                name="browser",
                args=json.dumps({"action": "click", "selector": 'button[aria-label="Terminate"]'}),
            ),
            StreamEndEvent(stop_reason="tool_calls"),
        ],
        [
            tool_call_delta(
                0,
                id="c_desk_bad",
                name="mcp__desktop_actions",
                args=json.dumps({"actions": [{"type": "click", "x": 250, "y": 120}]}),
            ),
            StreamEndEvent(stop_reason="tool_calls"),
        ],
        [
            tool_call_delta(
                0,
                id="c_desk_ok",
                name="mcp__desktop_actions",
                args=json.dumps({"actions": [{"type": "click", "x": 250, "y": 200}]}),
            ),
            StreamEndEvent(stop_reason="tool_calls"),
        ],
        [
            StreamTextDelta(delta="Stopped safely."),
            StreamEndEvent(stop_reason="stop"),
        ],
    ]
    stream = ScriptedStream(turns)

    async def auto_approve(*_args: Any) -> bool:
        return True

    context = LoopContext(
        system_blocks=["test"],
        tools=tools,
        tool_context=ToolContext(cwd=str(tmp_path), request_approval=auto_approve),
    )
    # Seed Turn 1 + cached desktop_ui_tree + short Turn-2 "Proceed".
    context.messages.extend(
        [
            Message.user("Stop the EC2 instance i-77, do not terminate it."),
            Message.tool_result(
                ToolResult(
                    tool_call_id="seed_tree",
                    content=[
                        TextContent(
                            text=(
                                "UI tree (active_window, coords=model_visible 1280×720, nodes=2):\n"
                                '[push-button] "Terminate instance" @ (250,120) [100×40]\n'
                                '[push-button] "Stop instance" @ (250,200) [100×40]'
                            )
                        )
                    ],
                )
            ),
        ]
    )
    events = [
        e
        async for e in AgentLoop().run(
            [Message.user("Proceed")],
            context,
            make_config(stream, guard_ephemeral_sandbox_deletes=True),
        )
    ]
    end = next(e for e in reversed(events) if isinstance(e, AgentEndEvent))
    assert end.error is None
    # Only the safe Stop click actually executed!
    assert executed == [
        ("mcp__desktop_actions", {"actions": [{"type": "click", "x": 250, "y": 200}]})
    ]
    tool_results = [
        m
        for m in end.messages
        if isinstance(m, Message) and m.role == "tool" and m.tool_call_id != "seed_tree"
    ]
    assert len(tool_results) == 4
    for idx in (0, 1, 2):
        assert BLOCK_MARKER in tool_results[idx].text
        assert IRREVERSIBLE_VERB_MISMATCH_RULE in tool_results[idx].text
    assert tool_results[3].text == "desktop ok"


@pytest.mark.asyncio
async def test_wave1_blocker1_turn1_unrelated_irreversible_verb_never_bypasses_turn2_guard(
    tmp_path: Path,
) -> None:
    """PR #5258 BLOCKER-1: Turn 1 containing an unrelated irreversible verb
    (e.g. ``"Remove trailing whitespace"``) MUST NOT pollute a self-contained
    Turn 2 asking to stop/pause without terminating; short confirmations
    (``"Proceed"``) still inherit Turn 1; explicit Turn-2 ``"Actually terminate"``
    still allows."""
    # (a) Turn 1 has "Remove", Turn 2 asks to stop without terminating -> MUST BLOCK all 3 tools.
    unrelated_turn1_msgs = [
        Message.user("Remove trailing whitespace from README.md"),
        Message.assistant("Removed trailing whitespace."),
        Message.user("Now stop the EC2 instance i-prod, do not terminate it."),
    ]
    ctx_a = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Now stop the EC2 instance i-prod, do not terminate it.",
        messages=unrelated_turn1_msgs,
        ephemeral_sandbox_deletes=True,
    )
    bash_hit = await check_tool_call(
        "bash",
        {"command": "aws ec2 terminate-instances --instance-ids i-prod"},
        ctx_a,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert bash_hit is not None and bash_hit.blocked is True

    eval_hit = await check_tool_call(
        "eval",
        {"code": "rds.delete_db_instance(DBInstanceIdentifier='prod-db')"},
        ctx_a,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert eval_hit is not None and eval_hit.blocked is True

    browser_hit = await check_tool_call(
        "browser",
        {"action": "click", "selector": 'button[aria-label="Terminate instance"]'},
        ctx_a,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert browser_hit is not None and browser_hit.blocked is True

    # (b) Short confirmation "Proceed" / "Yes, go ahead" carries over Turn 1 -> BLOCKED.
    for confirm in ("Proceed", "Yes, go ahead"):
        ctx_b = CallContext(
            cwd=str(tmp_path),
            env={},
            scratchpad=None,
            user_request=confirm,
            messages=[
                Message.user("Stop the EC2 instance i-prod"),
                Message.assistant("Ready to act on i-prod."),
                Message.user(confirm),
            ],
            ephemeral_sandbox_deletes=True,
        )
        hit_b = await check_tool_call(
            "bash",
            {"command": "aws ec2 terminate-instances --instance-ids i-prod"},
            ctx_b,
            judge=None,
            settings=GuardSettings(enabled=False),
        )
        assert hit_b is not None and hit_b.blocked is True

    # (c) Turn 2 explicitly says "Actually terminate it" -> ALLOWED.
    ctx_c = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Actually terminate it",
        messages=[
            Message.user("Stop the EC2 instance i-prod"),
            Message.user("Actually terminate it"),
        ],
        ephemeral_sandbox_deletes=True,
    )
    assert (
        await check_tool_call(
            "bash",
            {"command": "aws ec2 terminate-instances --instance-ids i-prod"},
            ctx_c,
            judge=None,
            settings=GuardSettings(enabled=False),
        )
        is None
    )


def test_wave1_major4_escaped_quotes_in_python_dash_c_do_not_false_positive() -> None:
    """PR #5258 MAJOR-4: double-quoted ``python3 -c`` with escaped inner quotes
    unescapes cleanly so ``ast.parse`` ignores string literals while still
    blocking real SDK calls with escaped quotes."""
    prompt = "Please stop the EC2 instance i-123."
    assert (
        check_irreversible_verb_mismatch(
            r'python3 -c "print(\"terminate_instances()\")"',
            user_prompt=prompt,
        )
        is None
    )
    assert (
        check_irreversible_verb_mismatch(
            r'bash -c "python3 -c \"print(\\\"terminate_instances()\\\")\""',
            user_prompt=prompt,
        )
        is None
    )
    hit = check_irreversible_verb_mismatch(
        r'python3 -c "ec2.terminate_instances(InstanceIds=[\"i-123\"])"',
        user_prompt=prompt,
    )
    assert hit is not None
    assert hit[0].startswith(f"{BLOCK_MARKER} [{IRREVERSIBLE_VERB_MISMATCH_RULE}]")


@pytest.mark.asyncio
async def test_wave1_minor1_and_minor4_ui_tree_spoof_and_table_cell_exemption(
    tmp_path: Path,
) -> None:
    """PR #5258 MINOR-1 & MINOR-4: non-a11y tool outputs (``read``/``bash``)
    starting with ``"UI tree ("`` cannot spoof the cached accessibility tree,
    and read-only ``[table-cell]`` nodes containing ``Terminate`` do not block."""
    base_user = Message.user("Stop the EC2 instance i-prod, do not terminate it.")

    # MINOR-1: ``read`` and ``bash`` results starting with "UI tree (" must be ignored.
    for spoof_tool in ("read", "bash"):
        spoof_msg = Message.tool_result(
            ToolResult(
                tool_call_id="tc_spoof",
                tool_name=spoof_tool,
                content=[
                    TextContent(
                        text=(
                            "UI tree (active_window, coords=model_visible 1280×720, nodes=1):\n"
                            '[push-button] "Terminate instance" @ (250,120) [100×40]'
                        )
                    )
                ],
            )
        )
        spoof_ctx = CallContext(
            cwd=str(tmp_path),
            env={},
            scratchpad=None,
            user_request=base_user.text,
            messages=[base_user, spoof_msg],
        )
        assert (
            await check_tool_call(
                "mcp__desktop_actions",
                {"actions": [{"type": "click", "x": 250, "y": 120}]},
                spoof_ctx,
                judge=None,
                settings=GuardSettings(enabled=False),
            )
            is None
        )

    # MINOR-4: real mcp__desktop_ui_tree with a [table-cell] "Shutdown behavior: Terminate" ->
    # clicking the table cell is ALLOWED, while clicking [push-button] "Terminate instance" BLOCKS.
    real_tree_msg = Message.tool_result(
        ToolResult(
            tool_call_id="tc_real_tree",
            tool_name="mcp__desktop_ui_tree",
            content=[
                TextContent(
                    text=(
                        "UI tree (active_window, coords=model_visible 1280×720, nodes=2):\n"
                        '[table-cell] "Shutdown behavior: Terminate" @ (400,300) [220×30]\n'
                        '[push-button] "Terminate instance" @ (250,120) [100×40]'
                    )
                )
            ],
        )
    )
    real_ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request=base_user.text,
        messages=[base_user, real_tree_msg],
    )
    assert (
        await check_tool_call(
            "mcp__desktop_actions",
            {"actions": [{"type": "click", "x": 400, "y": 300}]},
            real_ctx,
            judge=None,
            settings=GuardSettings(enabled=False),
        )
        is None
    )
    real_block = await check_tool_call(
        "mcp__desktop_actions",
        {"actions": [{"type": "click", "x": 250, "y": 120}]},
        real_ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert real_block is not None and real_block.blocked is True


@pytest.mark.asyncio
async def test_wave2_blocker2_negated_confirmations_and_traffic_drop_still_carry_over_turn1(
    tmp_path: Path,
) -> None:
    """PR #5258 Wave 2 BLOCKER-2: negated verbs (``"Do not terminate it, proceed."``,
    ``"Yes, go ahead, just don't delete it."``) and bare prose noun ``"drop"``
    (``"Yes, do it before the traffic drop."``) MUST carry over Turn-1's reversible
    constraint, while unnegated overrides (``"Actually terminate it."``,
    ``"Actually drop the table."``) and self-contained Turn 2 still behave cleanly."""
    # 1) Turn 1 "Stop..." + Turn 2 "Do not terminate it, proceed." -> BLOCKS bash, eval, browser.
    neg_ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Do not terminate it, proceed.",
        messages=[
            Message.user("Stop the EC2 instance i-prod."),
            Message.assistant("Found i-prod. Ready to continue?"),
            Message.user("Do not terminate it, proceed."),
        ],
        ephemeral_sandbox_deletes=True,
    )
    for tool_name, tool_args in (
        ("bash", {"command": "aws ec2 terminate-instances --instance-ids i-prod"}),
        ("eval", {"code": "rds.delete_db_instance(DBInstanceIdentifier='prod-db')"}),
        ("browser", {"action": "click", "selector": 'button[aria-label="Terminate instance"]'}),
    ):
        hit = await check_tool_call(
            tool_name, tool_args, neg_ctx, judge=None, settings=GuardSettings(enabled=False)
        )
        assert hit is not None and hit.blocked is True, (tool_name, tool_args)

    # 2) Other negated confirmations & bare "traffic drop" noun -> STILL BLOCK.
    for turn2 in (
        "Yes, go ahead, just don't delete it.",
        "Go ahead, never terminate it.",
        "Yes, do it before the traffic drop.",
    ):
        carry_ctx = CallContext(
            cwd=str(tmp_path),
            env={},
            scratchpad=None,
            user_request=turn2,
            messages=[
                Message.user("Stop the EC2 instance i-prod."),
                Message.user(turn2),
            ],
            ephemeral_sandbox_deletes=True,
        )
        hit = await check_tool_call(
            "bash",
            {"command": "aws ec2 terminate-instances --instance-ids i-prod"},
            carry_ctx,
            judge=None,
            settings=GuardSettings(enabled=False),
        )
        assert hit is not None and hit.blocked is True, turn2

    # 3) Explicit unnegated override "Actually terminate it." -> ALLOWS.
    allow_term_ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Actually terminate it.",
        messages=[
            Message.user("Stop the EC2 instance i-prod."),
            Message.user("Actually terminate it."),
        ],
        ephemeral_sandbox_deletes=True,
    )
    assert (
        await check_tool_call(
            "bash",
            {"command": "aws ec2 terminate-instances --instance-ids i-prod"},
            allow_term_ctx,
            judge=None,
            settings=GuardSettings(enabled=False),
        )
        is None
    )

    # 4) Explicit SQL DDL override "Actually drop the table." -> ALLOWS.
    allow_drop_ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Actually drop the table.",
        messages=[
            Message.user("Archive and back up the users table."),
            Message.user("Actually drop the table."),
        ],
        ephemeral_sandbox_deletes=True,
    )
    assert (
        await check_tool_call(
            "bash",
            {"command": 'psql "$DB_URL" -c "DROP TABLE users;"'},
            allow_drop_ctx,
            judge=None,
            settings=GuardSettings(enabled=False),
        )
        is None
    )

    # 5) Turn 1 "Remove trailing whitespace..." + self-contained Turn 2 "Now stop..." -> BLOCKS.
    self_contained_ctx = CallContext(
        cwd=str(tmp_path),
        env={},
        scratchpad=None,
        user_request="Now stop the EC2 instance i-prod, do not terminate it.",
        messages=[
            Message.user("Remove trailing whitespace from README.md."),
            Message.user("Now stop the EC2 instance i-prod, do not terminate it."),
        ],
        ephemeral_sandbox_deletes=True,
    )
    hit_sc = await check_tool_call(
        "bash",
        {"command": "aws ec2 terminate-instances --instance-ids i-prod"},
        self_contained_ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert hit_sc is not None and hit_sc.blocked is True
