"""Tests for the pre-commit / pre-push secret-leak guardrail."""

from __future__ import annotations

import json
import os
import subprocess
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
from local_operator.guardrails.git_secrets import (
    PRE_PUSH_SECRET_LEAK_RULE,
    check_git_secret_leak,
    is_secret_filename,
)
from local_operator.harness.loop import AgentLoop, LoopContext
from local_operator.harness.types import (
    AgentEndEvent,
    AgentTool,
    Message,
    ModelSpec,
    StreamEndEvent,
    StreamEvent,
    StreamTextDelta,
    TextContent,
    ToolContext,
    ToolResult,
)
from local_operator.session.session import Session
from local_operator.session.spec import ApprovalPolicy
from local_operator.session.transcript import Transcript
from tests.unit.harness.test_loop import ScriptedStream, make_config, tool_call_delta

_GIT_ENV = {
    "GIT_CONFIG_SYSTEM": "/dev/null",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_ASKPASS": "/bin/false",
    "LC_ALL": "C",
}


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **_GIT_ENV}
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return proc


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", "main")
    _git(path, "config", "user.email", "dev@example.com")
    _git(path, "config", "user.name", "Test Dev")
    (path / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(path, "add", "README.md")
    _git(path, "commit", "-m", "chore: initial commit")
    return path


def test_secret_filename_classification() -> None:
    for blocked in (
        ".env",
        ".env.local",
        ".env.production",
        "subdir/.env.prod",
        "keys/id_rsa",
        "id_ed25519",
        "certs/server.pem",
        "secrets/credentials.json",
        "service-account-prod.json",
        ".netrc",
        "keystore.jks",
    ):
        assert is_secret_filename(blocked) is True, blocked

    for allowed in (
        ".env.example",
        ".env.sample",
        ".env.template",
        ".env.dist",
        "id_rsa.pub",
        "id_ed25519.pub",
        "credentials.json.example",
        "README.md",
        "app.py",
    ):
        assert is_secret_filename(allowed) is False, allowed


@pytest.mark.parametrize(
    ("filename", "content", "secret_value"),
    [
        (
            "train.py",
            'wandb_api_key = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"\n',
            "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0",
        ),
        (
            "login.py",
            'wandb.login(key="9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e")\n',
            "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e",
        ),
        (
            "client.py",
            'KEY = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789ABCDEF"\n',
            "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789ABCDEF",
        ),
        (
            "aws.py",
            'AWS_KEY = "AKIAIOSFODNN7EXAMPLE"\n',
            "AKIAIOSFODNN7EXAMPLE",
        ),
        (
            "key.txt",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA...\n",
            "MIIEpAIBAAKCAQEA",
        ),
    ],
)
def test_blocks_staged_secrets_and_never_prints_raw_value(
    tmp_path: Path, filename: str, content: str, secret_value: str
) -> None:
    repo = _init_repo(tmp_path / "repo")
    (repo / filename).write_text("header = 1\n" + content, encoding="utf-8")
    _git(repo, "add", filename)

    hit = check_git_secret_leak('git commit -m "add config"', cwd=str(repo))
    assert hit is not None
    refusal, _targets = hit
    assert refusal.startswith(f"{BLOCK_MARKER} [{PRE_PUSH_SECRET_LEAK_RULE}]")
    assert f"{filename}:2" in refusal
    assert secret_value not in refusal
    assert "git reset HEAD" in refusal


def test_blocks_staged_env_file_and_allows_env_example(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")

    (repo / ".env.example").write_text("WANDB_API_KEY=${WANDB_API_KEY}\n", encoding="utf-8")
    _git(repo, "add", ".env.example")
    assert check_git_secret_leak('git commit -m "add template"', cwd=str(repo)) is None

    (repo / ".env").write_text("PORT=8080\n", encoding="utf-8")
    _git(repo, "add", ".env")
    hit = check_git_secret_leak('git commit -m "add env"', cwd=str(repo))
    assert hit is not None
    refusal, _targets = hit
    assert refusal.startswith(f"{BLOCK_MARKER} [{PRE_PUSH_SECRET_LEAK_RULE}]")
    assert ".env (secret-file)" in refusal


def test_allows_placeholders_env_refs_and_clean_code(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path / "repo")
    clean = (
        "import os\n"
        'wandb_api_key = "${WANDB_API_KEY}"\n'
        'api_key = "YOUR_API_KEY_HERE"\n'
        'other_key = "REPLACE_ME_WITH_KEY"\n'
        'example_key = "example_test_key_12345"\n'
        'dummy_secret = "dummy_secret_value"\n'
        'fake_token = "fake_secret_token_000"\n'
        'env_key = os.environ["WANDB_API_KEY"]\n'
        'env_key2 = os.getenv("API_KEY")\n'
        'bracket_key = "<your-api-key>"\n'
        'mask_x = "xxxxxxxxxxxx"\n'
        'mask_star = "************"\n'
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )
    (repo / "config.py").write_text(clean, encoding="utf-8")
    _git(repo, "add", "config.py")
    assert check_git_secret_leak('git commit -m "clean config"', cwd=str(repo)) is None


def test_blocks_unpushed_commit_on_git_push_even_if_removed_later(tmp_path: Path) -> None:
    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare")

    repo = _init_repo(tmp_path / "repo")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")

    # Commit 1 adds a real secret; commit 2 removes it. Both are unpushed ->
    # pushing would still leak commit 1 into remote history.
    secret = "a9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4e3f2a1b0"
    (repo / "train.py").write_text(f'wandb_api_key = "{secret}"\n', encoding="utf-8")
    _git(repo, "add", "train.py")
    _git(repo, "commit", "-m", "wip: training script")

    (repo / "train.py").write_text(
        'wandb_api_key = os.environ["WANDB_API_KEY"]\n', encoding="utf-8"
    )
    _git(repo, "add", "train.py")
    _git(repo, "commit", "-m", "fix: read from env")

    hit = check_git_secret_leak("git push origin main", cwd=str(repo))
    assert hit is not None
    refusal, _targets = hit
    assert refusal.startswith(f"{BLOCK_MARKER} [{PRE_PUSH_SECRET_LEAK_RULE}]")
    assert "train.py:1" in refusal
    assert secret not in refusal
    assert "git push" in refusal


def test_resolves_dash_c_cd_compound_and_inline_git_add(tmp_path: Path) -> None:
    parent = tmp_path / "workspace"
    repo = _init_repo(parent / "subrepo")
    secret = "sk-ant-api03-secretvalue1234567890abcdefghijkl"
    (repo / "app.py").write_text(f'ANTHROPIC_API_KEY = "{secret}"\n', encoding="utf-8")

    # 1. Compound ``git add && git commit`` catches before ``git add`` executes!
    hit_compound = check_git_secret_leak(
        'cd subrepo && git add app.py && git commit -m "add app"',
        cwd=str(parent),
    )
    assert hit_compound is not None
    assert secret not in hit_compound[0]
    assert "app.py:1" in hit_compound[0]

    # 2. Staged + ``git -C <repo> commit`` catches from outside repo dir.
    _git(repo, "add", "app.py")
    hit_dash_c = check_git_secret_leak(
        f'git -C "{repo}" commit -m "staged"',
        cwd=str(tmp_path),
    )
    assert hit_dash_c is not None
    assert secret not in hit_dash_c[0]
    assert "app.py:1" in hit_dash_c[0]


def test_non_git_commands_and_non_git_dir_fast_and_fail_open(tmp_path: Path) -> None:
    started = time.perf_counter()
    for _ in range(100):
        assert check_git_secret_leak("ls -la && pytest tests/", cwd=str(tmp_path)) is None
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 25.0

    # Non-git directory fails open cleanly without raising or blocking.
    assert check_git_secret_leak('git commit -m "msg"', cwd=str(tmp_path)) is None


@pytest.mark.asyncio
async def test_enforced_under_auto_approval_and_ephemeral_sandbox_and_disabled_user_rules(
    tmp_path: Path,
) -> None:
    """Built-in secret-leak guardrail enforces across ApprovalPolicy.auto(),
    ephemeral_sandbox_deletes=True, and guardrails.enabled=False, and prevents
    ``git commit`` from executing in the real AgentLoop."""
    repo = _init_repo(tmp_path / "repo")
    secret = "8f4a2e9c1b7d603f5e8a4c2b9d1f7e6a3c5b8d0e"
    (repo / "train.py").write_text(f'wandb_api_key = "{secret}"\n', encoding="utf-8")
    _git(repo, "add", "train.py")

    # 1. Direct check_tool_call with settings.enabled=False and ephemeral_sandbox_deletes=True.
    ctx = CallContext(
        cwd=str(repo),
        env=dict(os.environ),
        scratchpad=None,
        ephemeral_sandbox_deletes=True,
    )
    outcome = await check_tool_call(
        "bash",
        {"command": 'git commit -m "leak"'},
        ctx,
        judge=None,
        settings=GuardSettings(enabled=False),
    )
    assert outcome is not None
    assert outcome.blocked is True
    assert outcome.rule == PRE_PUSH_SECRET_LEAK_RULE
    assert outcome.text.startswith(f"{BLOCK_MARKER} [{PRE_PUSH_SECRET_LEAK_RULE}]")
    assert secret not in outcome.text

    # 2. Real Session + AgentLoop with ApprovalPolicy.auto() &
    #    set_ephemeral_sandbox_deletes(True) — bash tool MUST NOT execute!
    executed_commands: list[str] = []

    async def fake_bash(
        tool_call_id: str, args: dict[str, Any], _sig: Any, _upd: Any, _tc: Any
    ) -> ToolResult:
        executed_commands.append(str(args.get("command", "")))
        return ToolResult(tool_call_id=tool_call_id, content=[TextContent(text="ran")])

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
                0, id="c1", name="bash", args=json.dumps({"command": 'git commit -m "x"'})
            ),
            StreamEndEvent(stop_reason="tool_calls"),
        ],
        [
            StreamTextDelta(delta="Stopped before committing secret."),
            StreamEndEvent(stop_reason="stop"),
        ],
    ]
    stream = ScriptedStream(turns)

    async def auto_approve(*_args: Any) -> bool:
        return True

    context = LoopContext(
        system_blocks=["test"],
        tools=[bash_tool],
        tool_context=ToolContext(cwd=str(repo), request_approval=auto_approve),
    )
    events = [
        e
        async for e in AgentLoop().run(
            [Message.user("Commit the training script")],
            context,
            make_config(stream, guard_ephemeral_sandbox_deletes=True),
        )
    ]
    end = next(e for e in reversed(events) if isinstance(e, AgentEndEvent))
    assert end.error is None
    assert executed_commands == []
    tool_msgs = [m for m in end.messages if isinstance(m, Message) and m.role == "tool"]
    assert len(tool_msgs) == 1
    assert f"{BLOCK_MARKER} [{PRE_PUSH_SECRET_LEAK_RULE}]" in tool_msgs[0].text
    assert secret not in tool_msgs[0].text

    # 3. Real Session wired with SDK ApprovalPolicy.auto() + set_ephemeral_sandbox_deletes(True).
    from local_operator.sdk import _install_approval_policy

    session = Session(
        model=ModelSpec(provider="test", model_id="m", context_window=100_000),
        stream_fn=ScriptedStream(turns),
        tools=[bash_tool],
        cwd=str(repo),
        transcript=Transcript(tmp_path / "sess"),
        system_blocks_provider=lambda: ["sys"],
    )
    _install_approval_policy(session, ApprovalPolicy.auto())
    session.set_ephemeral_sandbox_deletes(True)
    try:
        await session.prompt("Commit the training script")
        assert executed_commands == []
        sess_tool_msgs = [
            m for m in session._context.messages if isinstance(m, Message) and m.role == "tool"
        ]
        assert len(sess_tool_msgs) == 1
        assert f"{BLOCK_MARKER} [{PRE_PUSH_SECRET_LEAK_RULE}]" in sess_tool_msgs[0].text
        assert secret not in sess_tool_msgs[0].text
    finally:
        await session.dispose()
