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
    assert f"{BLOCK_MARKER} [{IRREVERSIBLE_VERB_MISMATCH_RULE}]" in tool_msgs[0].text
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
