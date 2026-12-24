"""Tests for the pre-commit / pre-push secret-leak guardrail."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator import redaction_shapes
from local_operator.guardrails import git_secrets as git_secrets_mod
from local_operator.guardrails.check import (
    BLOCK_MARKER,
    CallContext,
    GuardSettings,
    check_tool_call,
)
from local_operator.guardrails.git_secrets import (
    _MAX_UNTRACKED_FILES,
    HIGH_PRECISION_CREDENTIAL_SHAPES,
    PRE_PUSH_SECRET_LEAK_RULE,
    _collect_added_diff_lines,
    _Earlier,
    _extract_git_actions,
    _read_git_actions,
    _read_remote_merge_parents,
    _walk_uninitialized_worktree,
    check_git_secret_leak,
    is_secret_filename,
    scan_line_for_secret_shapes,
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
from tests.unit.guardrails import windows_host as wh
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


def _init_push_repo(tmp_path: Path, name: str) -> Path:
    bare = tmp_path / f"{name}-remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare")
    repo = _init_repo(tmp_path / name)
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    return repo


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
    assert "os.environ.get" in refusal
    assert "rather than dropping or unstaging the file from git" in refusal
    assert ".gitignore" not in refusal
    assert "git rm --cached" not in refusal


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
    assert ".gitignore" in refusal
    assert "git rm --cached" in refusal


def test_format_secret_leak_refusal_splits_code_vs_standalone_secret_files() -> None:
    """Gen 10: code-line leaks instruct sanitize-in-place without suggesting
    dropping/unstaging or ``.gitignore``; standalone secret files keep
    ``.gitignore`` + ``git rm --cached``; mixed findings clearly separate both."""
    from local_operator.guardrails.git_secrets import (
        SecretFinding,
        format_secret_leak_refusal,
    )

    code_finding = SecretFinding(path="run.py", line=14, shape="openai-key")
    file_finding = SecretFinding(path=".env", line=None, shape="secret-file")

    # 1) Code-only findings (commit & push): edit in place, NO .gitignore / git rm --cached.
    for op in ("commit", "push"):
        code_msg = format_secret_leak_refusal(op, [code_finding])
        assert "run.py:14 (openai-key)" in code_msg
        assert "Keep required code/script/config files in the repository" in code_msg
        assert "os.environ.get" in code_msg
        assert "rather than dropping or unstaging the file from git" in code_msg
        assert ".gitignore" not in code_msg
        assert "git rm --cached" not in code_msg
        assert "git reset HEAD <file>" not in code_msg
        if op == "push":
            assert "git reset --soft HEAD~1" in code_msg

    # 2) Standalone secret file only (commit & push): mentions .gitignore + git rm --cached.
    for op in ("commit", "push"):
        file_msg = format_secret_leak_refusal(op, [file_finding])
        assert ".env (secret-file)" in file_msg
        assert ".gitignore" in file_msg
        assert "git rm --cached" in file_msg
        assert "Keep required code/script/config files" not in file_msg

    # 3) Mixed findings: gives BOTH sanitize-in-place for code AND .gitignore for secret files.
    mixed_msg = format_secret_leak_refusal("commit", [code_finding, file_finding])
    assert "run.py:14 (openai-key)" in mixed_msg
    assert ".env (secret-file)" in mixed_msg
    assert "Keep required code/script/config files in the repository" in mixed_msg
    assert "For standalone secret files, add them to `.gitignore`" in mixed_msg
    assert "git rm --cached" in mixed_msg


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


def test_push_releases_multiline_vendor_keyword_using_commit_context(tmp_path: Path) -> None:
    """Push scans added lines with context from the outgoing commit's file."""
    repo = _init_push_repo(tmp_path, "push_keyword_context")
    source = (
        "def f():\n"
        "    return call(\n"
        "        old,\n"
        "        rk_" + "sec1=" + "local_" + "x,\n"
        "    )\n"
    )
    (repo / "app.py").write_text(source, encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "add multiline keyword")

    assert check_git_secret_leak("git push origin main", cwd=str(repo)) is None


def test_push_still_blocks_real_vendor_token_with_commit_context(tmp_path: Path) -> None:
    """Commit context must not release an actual credential literal."""
    repo = _init_push_repo(tmp_path, "push_real_token")
    secret = "sk_" + "live_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    (repo / "app.py").write_text('KEY = "' + secret + '"\n', encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "add real token")

    hit = check_git_secret_leak("git push origin main", cwd=str(repo))
    assert hit is not None
    assert "app.py:1" in hit[0]
    assert secret not in hit[0]


def test_push_uses_outgoing_commit_context_when_file_changes_later(tmp_path: Path) -> None:
    """A later commit closing a call must not change the earlier commit's context."""
    repo = _init_push_repo(tmp_path, "push_later_change")
    (repo / "app.py").write_text(
        "def f():\n"
        "    return call(\n"
        "        old,\n"
        "        rk_" + "sec1=" + "local_" + "x,\n"
        "    )\n",
        encoding="utf-8",
    )
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "add multiline keyword")

    (repo / "app.py").write_text(
        "def f():\n    return call()\n# moved keyword\nmode = 1\n", encoding="utf-8"
    )
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "close call")

    assert check_git_secret_leak("git push origin main", cwd=str(repo)) is None


def test_push_keeps_earlier_violation_when_later_commit_opens_call(tmp_path: Path) -> None:
    """A later commit's open call cannot release an earlier non-call assignment."""
    repo = _init_push_repo(tmp_path, "push_later_open_call")
    (repo / "app.py").write_text(
        "if enabled:\n    rk_" + "sec1=" + "local_" + "x,\n", encoding="utf-8"
    )
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "add non-call assignment")

    (repo / "app.py").write_text(
        "return call(\n    rk_" + "sec1=" + "local_" + "x,\n)\n", encoding="utf-8"
    )
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "move keyword into open call")

    hit = check_git_secret_leak("git push origin main", cwd=str(repo))
    assert hit is not None
    assert "app.py:2" in hit[0]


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


def test_high_precision_allowlist_labels_all_exist_in_redaction_shapes() -> None:
    """Every label in ``HIGH_PRECISION_CREDENTIAL_SHAPES`` must exist in
    ``redaction_shapes.CREDENTIAL_SHAPES``, and noisy source-code rules must
    stay excluded."""
    available = {shape.label for shape in redaction_shapes.CREDENTIAL_SHAPES}
    missing = HIGH_PRECISION_CREDENTIAL_SHAPES - available
    assert missing == set(), f"Unknown labels in allowlist: {missing}"
    assert "cookie-header" not in HIGH_PRECISION_CREDENTIAL_SHAPES
    assert "credential-assignment" not in HIGH_PRECISION_CREDENTIAL_SHAPES


def test_omitted_cwd_fails_open_without_eager_cwd_fallback() -> None:
    """``check_git_secret_leak`` never falls back to ``os.getcwd()`` when
    ``cwd`` is omitted."""
    assert check_git_secret_leak('git commit -m "msg"', cwd=None) is None


def test_real_source_code_false_positive_regressions_pass_cleanly() -> None:
    """Legitimate source patterns (type annotations, SQL state keys, CI
    templates, shell parameter defaults, cloud ARNs/secret paths, and test
    fixtures) never trigger, while real secrets stay blocked."""
    clean_lines = (
        "def sign_scope(password: str, cookie: str) -> str:",
        "def _scope_signature(password: str, scope: str, cookie: str) -> str:",
        "warn = db.execute(\"SELECT value FROM meta WHERE key='quota-warn:global:global'\")",
        'api_key = "${{secrets.OPENAI_API_KEY}}"',
        "WANDB_API_KEY=${WANDB_API_KEY:-fallback_val}",
        'kms_key = "arn:aws:kms:us-east-1:123456789012:key/1234abcd-12ab-34cd-56ef-1234567890ab"',
        'secret_arn = "arn:aws:secretsmanager:ca-central-1:123456789012:secret:prod/db-AbCdEf"',
        'secret_path = "projects/my-gcp-project/secrets/db-password/versions/latest"',
        'api_key = "different-key"',
        '_SUB_KEY = "LLM|1234|fixture_subscription_key"',
        'secret = "fictional-bearer-0123456789012345"',
        'assert not any(line.startswith("cookie:") for line in header_lines)',
    )
    for line in clean_lines:
        assert scan_line_for_secret_shapes(line) == [], line

    # Positive controls: W&B v1 token, 40-char hex key, and high-entropy secret.
    assert scan_line_for_secret_shapes(
        'wandb_token = "wandb_v1_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"'
    )
    assert scan_line_for_secret_shapes('SECRET_KEY = "k9XmP2vL8nQ4wR7zT5yB3cF6hJ1dG0sA"')


_AUTH_CALL = "vault_auth=" + 'cfg.get_object("vaultAuth")'
_AUTH_LOOKUP = _AUTH_CALL + " or {},"
_FAKE_AUTH_VALUE = "a1b2c3d4e5f6" * 2


def test_npmrc_auth_distinguishes_program_lookups_from_credentials() -> None:
    shape = "npmrc-auth-token"
    for code in (
        _AUTH_LOOKUP,
        "connect(proxy_auth=" + "opts.read('proxy.login'))",
        "request_authToken=" + 'settings["request_token"],',
    ):
        assert scan_line_for_secret_shapes(code) == []

    # A suffix on a longer identifier isn't enough to release a literal. Conversely,
    # even a call-like value cannot exempt a standalone or scoped npm key.
    bare = "_auth=" + _FAKE_AUTH_VALUE
    scoped = "//registry.example.org/:_authToken=" + _FAKE_AUTH_VALUE
    for entry in (
        bare,
        "    " + bare,
        scoped,
        f'content = "{scoped}"',
        "_auth=" + 'cfg.read("name")',
        "//registry.example.org/:_authToken=" + 'cfg.read("name")',
        "vault_auth=" + f'"{_FAKE_AUTH_VALUE}"',
        "client_auth=" + f'load("{_FAKE_AUTH_VALUE}")',
        "client_auth=" + 'load("' + "sk-" + 'Ab12cD34eF")',
        f'{_AUTH_CALL} or "{_FAKE_AUTH_VALUE}",',
        f'{_AUTH_CALL} or {{}} or "{_FAKE_AUTH_VALUE}",',
        f'{_AUTH_CALL} if enabled else "{_FAKE_AUTH_VALUE}",',
        f'{_AUTH_LOOKUP} "{_FAKE_AUTH_VALUE}"',
        f"{_AUTH_LOOKUP} {bare}",
        f"{scoped} {_AUTH_LOOKUP}",
        "client_auth=" + f'cfg.read("user"),"{scoped}"',
    ):
        assert shape in scan_line_for_secret_shapes(entry)
    mixed = f'{_AUTH_LOOKUP} api_key="{_FAKE_AUTH_VALUE}"'
    assert scan_line_for_secret_shapes(mixed) == ["api-key-assignment"]


@pytest.mark.parametrize("literal_default", [False, True])
def test_auth_lookup_default_in_explicit_and_staged_commits(
    tmp_path: Path, literal_default: bool
) -> None:
    repo = _init_repo(tmp_path / "repo")
    # Use the tracked file before staging so the first check only sees the
    # added snippet through the explicit path, the second only via the diff.
    path = repo / "README.md"
    fallback = f'"{_FAKE_AUTH_VALUE}"' if literal_default else "{}"
    path.write_text(f"# Demo\nconfigure(\n    {_AUTH_CALL} or {fallback},\n)\n", encoding="utf-8")
    cmd = 'git commit -m "add config"'
    explicit = check_git_secret_leak(f"{cmd} -- {path.name}", cwd=str(repo))
    _git(repo, "add", path.name)
    staged = check_git_secret_leak(cmd, cwd=str(repo))
    for hit in (explicit, staged):
        if literal_default:
            assert hit is not None
            assert "README.md:3 (npmrc-auth-token)" in hit[0]
            assert _FAKE_AUTH_VALUE not in hit[0]
        else:
            assert hit is None


@pytest.mark.parametrize("with_literal", [False, True])
def test_explicit_commit_scans_unchanged_auth_line(tmp_path: Path, with_literal: bool) -> None:
    repo = _init_repo(tmp_path / "repo")
    path = repo / "app.py"
    entry = "//registry.example.org/:_authToken=" + _FAKE_AUTH_VALUE
    line = f'content = "{entry}"' if with_literal else f"configure(\n    {_AUTH_LOOKUP}\n)"
    tail = "# unchanged\n" * 20 + line + "\n"
    path.write_text("mode = 1\n" + tail, encoding="utf-8")
    _git(repo, "add", path.name)
    _git(repo, "commit", "-m", "test: seed configuration")
    path.write_text("mode = 2\n" + tail, encoding="utf-8")
    _git(repo, "add", path.name)

    # Ordinary commits scan the staged delta. An explicit operand also scans the
    # whole file, including real credentials outside that delta.
    cmd = 'git commit -m "change mode"'
    assert check_git_secret_leak(cmd, cwd=str(repo)) is None
    hit = check_git_secret_leak(f"{cmd} -- {path.name}", cwd=str(repo))
    if with_literal:
        assert hit is not None
        assert "app.py:22 (npmrc-auth-token)" in hit[0]
        assert _FAKE_AUTH_VALUE not in hit[0]
    else:
        assert hit is None


@pytest.mark.parametrize(
    ("comment_token", "should_block"),
    [
        ("fixtures/" + "npm-" + "ab/cdab/", False),
        ("services/" + "fal-" + "my-route/", False),
        ("fal-" + "Ab/cdab/", True),
        ("fal-" + "ab1/cdab/", True),
        ("fal-" + "ab/cdab/=AbCdEf123456", True),
    ],
)
def test_explicit_commit_trailing_slash_vendor_paths_and_controls(
    tmp_path: Path, comment_token: str, should_block: bool
) -> None:
    """Explicit-file commits allow unchanged lowercase trailing-slash paths
    while preserving whole-file blocking on mixed-case/digit/slash-eq tokens."""
    repo = _init_repo(tmp_path / "repo")
    path = repo / "routes.go"
    unchanged_tail = "// unchanged\n" * 20 + f"// route: {comment_token}\n"
    path.write_text("package routes\nconst mode = 1\n" + unchanged_tail, encoding="utf-8")
    _git(repo, "add", path.name)
    _git(repo, "commit", "-m", "test: seed routes")
    path.write_text("package routes\nconst mode = 2\n" + unchanged_tail, encoding="utf-8")
    _git(repo, "add", path.name)

    cmd = 'git commit -m "bump mode"'
    # Staged delta alone only touches line 2 (mode = 2).
    assert check_git_secret_leak(cmd, cwd=str(repo)) is None
    # Explicit file operand scans the whole file including unchanged line 23.
    hit = check_git_secret_leak(f"{cmd} -- {path.name}", cwd=str(repo))
    if should_block:
        assert hit is not None
        assert "routes.go:23 (vendor-prefixed-token)" in hit[0]
        assert comment_token not in hit[0]
    else:
        assert hit is None


def test_chained_git_add_dir_glob_subdir_and_work_tree_bypasses_blocked(tmp_path: Path) -> None:
    """Regression for Wave 1 MAJOR-3: directory/glob operands, repo-wide
    ``git add -A`` from a subdirectory, ``--git-dir``/``--work-tree``, and
    ``.gitignore``d secret files inside a directory."""
    repo = _init_repo(tmp_path / "repo")
    secret = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"

    # 1. ``git add config/ && git commit`` expands directory operands.
    (repo / "config").mkdir()
    (repo / "config" / "creds.py").write_text(f'wandb_api_key = "{secret}"\n', encoding="utf-8")
    hit_dir = check_git_secret_leak('git add config/ && git commit -m "dir"', cwd=str(repo))
    assert hit_dir is not None
    assert "config/creds.py:1" in hit_dir[0]
    assert secret not in hit_dir[0]

    # 2. ``git add *.py && git commit`` expands globs.
    (repo / "config" / "creds.py").unlink()
    (repo / "leaky.py").write_text(f'wandb_api_key = "{secret}"\n', encoding="utf-8")
    hit_glob = check_git_secret_leak('git add *.py && git commit -m "glob"', cwd=str(repo))
    assert hit_glob is not None
    assert "leaky.py:1" in hit_glob[0]
    assert secret not in hit_glob[0]

    # 3. ``git add -A && git commit`` from a subdirectory scans repo-root files!
    sub = repo / "sub"
    sub.mkdir()
    hit_sub = check_git_secret_leak('git add -A && git commit -m "sub"', cwd=str(sub))
    assert hit_sub is not None
    assert "leaky.py:1" in hit_sub[0]
    assert secret not in hit_sub[0]

    # 4. ``.gitignore``d ``.env`` inside ``config/`` does NOT false-positive on ``git add config/``.
    (repo / "leaky.py").unlink()
    (repo / ".gitignore").write_text(".env\n", encoding="utf-8")
    (repo / "config" / ".env").write_text(f"WANDB_API_KEY={secret}\n", encoding="utf-8")
    (repo / "config" / "ok.py").write_text("X = 1\n", encoding="utf-8")
    assert check_git_secret_leak('git add config/ && git commit -m "ok"', cwd=str(repo)) is None

    # 5. ``git --git-dir=... --work-tree=... add ... && ... commit`` resolves via work-tree!
    wt = tmp_path / "ext_worktree"
    wt.mkdir()
    gdir = tmp_path / "ext.git"
    gdir.mkdir()
    _git(gdir, "init", "--bare")
    (wt / "init.txt").write_text("hi\n", encoding="utf-8")
    _git(tmp_path, "--git-dir", str(gdir), "--work-tree", str(wt), "add", "init.txt")
    _git(tmp_path, "--git-dir", str(gdir), "--work-tree", str(wt), "config", "user.email", "a@b.c")
    _git(tmp_path, "--git-dir", str(gdir), "--work-tree", str(wt), "config", "user.name", "Dev")
    _git(tmp_path, "--git-dir", str(gdir), "--work-tree", str(wt), "commit", "-m", "init")
    (wt / "wt_secret.py").write_text(f'wandb_api_key = "{secret}"\n', encoding="utf-8")
    hit_wt = check_git_secret_leak(
        f'git --git-dir="{gdir}" --work-tree="{wt}" add wt_secret.py && '
        f'git --git-dir="{gdir}" --work-tree="{wt}" commit -m "wt"',
        cwd=str(tmp_path),
    )
    assert hit_wt is not None
    assert "wt_secret.py:1" in hit_wt[0]
    assert secret not in hit_wt[0]


def test_optional_value_flags_multi_refspec_push_case_insensitive_and_mnemonic_prefix(
    tmp_path: Path,
) -> None:
    """Regression for Wave 1 MAJOR-3 & MINORS: ``-S``/``-u`` on commit,
    ``--force-with-lease`` and multi-refspec ``git push origin main leaky``,
    case-insensitive ``GIT`` executable, and ``diff.mnemonicPrefix=true``."""
    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare")

    repo = _init_repo(tmp_path / "repo")
    _git(repo, "remote", "add", "origin", str(bare))
    _git(repo, "push", "-u", "origin", "main")
    # Enable mnemonicPrefix=true (replaces a/ and b/ with i/ and w/) to prove
    # _run_git forces diff.mnemonicPrefix=false cleanly.
    _git(repo, "config", "diff.mnemonicPrefix", "true")

    secret = "f1e2d3c4b5a697887766554433221100aabbccdd"
    # Track a file first, then modify it unstaged with a secret.
    (repo / "cfg.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo, "add", "cfg.py")
    _git(repo, "commit", "-m", "add cfg")
    _git(repo, "push", "origin", "main")
    (repo / "cfg.py").write_text(f'wandb_api_key = "{secret}"\n', encoding="utf-8")

    # 1. ``git commit -S -a -m "signed"``: -S must NOT consume -a!
    hit_signed = check_git_secret_leak('git commit -S -a -m "signed"', cwd=str(repo))
    assert hit_signed is not None
    assert "cfg.py:1" in hit_signed[0]
    assert secret not in hit_signed[0]

    # 2. ``git commit -u -a -m "u"``: -u must NOT consume -a!
    hit_u = check_git_secret_leak('git commit -u -a -m "u"', cwd=str(repo))
    assert hit_u is not None
    assert "cfg.py:1" in hit_u[0]

    # 3. Case-insensitive executable basename (``GIT``).
    hit_upper = check_git_secret_leak('GIT commit -a -m "upper"', cwd=str(repo))
    assert hit_upper is not None

    # 4. Multi-refspec push & ``--force-with-lease``: put secret on branch ``leaky``
    #    while checked out on clean ``main``.
    _git(repo, "checkout", "-b", "leaky")
    _git(repo, "add", "cfg.py")
    _git(repo, "commit", "-m", "leaky commit")
    _git(repo, "checkout", "main")

    hit_fwl = check_git_secret_leak("git push --force-with-lease origin leaky", cwd=str(repo))
    assert hit_fwl is not None
    assert "cfg.py:1" in hit_fwl[0]
    assert secret not in hit_fwl[0]

    hit_multi = check_git_secret_leak("git push origin main leaky", cwd=str(repo))
    assert hit_multi is not None
    assert "cfg.py:1" in hit_multi[0]
    assert secret not in hit_multi[0]


def test_blocks_compound_git_init_add_commit_push_and_initialized_repo_add_all(
    tmp_path: Path,
) -> None:
    """Compound ``git init; git add -A; git commit; git push`` catches secrets
    before ``.git`` exists (even nested inside an ancestor git repo), and
    same-command ``git add -A && git commit`` stays blocked in initialized repos."""
    secret = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"
    wandb_v1 = "wandb_v1_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"

    # 1. Fresh uninitialized directory: ``cd dir; git init; git add -A; git commit; git push``.
    proj = tmp_path / "fresh_proj"
    proj.mkdir()
    (proj / "train.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    hit_semi = check_git_secret_leak(
        'cd fresh_proj; git init; git add -A; git commit -m "init"; git push -u origin main',
        cwd=str(tmp_path),
    )
    assert hit_semi is not None
    assert hit_semi[0].startswith(f"{BLOCK_MARKER} [{PRE_PUSH_SECRET_LEAK_RULE}]")
    assert "train.py:1" in hit_semi[0]
    assert secret not in hit_semi[0]

    # 2. ``git init -b main <dir> && git -C <dir> add . && git -C <dir> commit`` with wandb_v1.
    proj2 = tmp_path / "proj_dash_b"
    proj2.mkdir()
    (proj2 / "run.py").write_text(f'token = "{wandb_v1}"\n', encoding="utf-8")
    hit_init_arg = check_git_secret_leak(
        "git init -b main proj_dash_b && git -C proj_dash_b add . && "
        'git -C proj_dash_b commit -m "init"',
        cwd=str(tmp_path),
    )
    assert hit_init_arg is not None
    assert "run.py:1" in hit_init_arg[0]
    assert wandb_v1 not in hit_init_arg[0]

    # 3. Uninitialized subdir nested INSIDE an initialized parent git repo that
    #    ignores ``inner/``: ``git init`` must scan ``inner/`` instead of walking
    #    up into the parent ``.git``.
    parent_repo = _init_repo(tmp_path / "outer")
    (parent_repo / ".gitignore").write_text("inner/\n", encoding="utf-8")
    _git(parent_repo, "add", ".gitignore")
    _git(parent_repo, "commit", "-m", "ignore inner")
    inner = parent_repo / "inner"
    inner.mkdir()
    (inner / "creds.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    hit_nested = check_git_secret_leak(
        'cd inner && git init && git add -A && git commit -m "nested init"',
        cwd=str(parent_repo),
    )
    assert hit_nested is not None
    assert "creds.py:1" in hit_nested[0]
    assert secret not in hit_nested[0]

    # 4. Explicit clean file operand in uninitialized dir does NOT false-positive
    #    on an un-added sibling secret file, while adding the secret file blocks.
    (proj / "clean.py").write_text("VALUE = 42\n", encoding="utf-8")
    assert (
        check_git_secret_leak(
            'cd fresh_proj && git init && git add clean.py && git commit -m "clean only"',
            cwd=str(tmp_path),
        )
        is None
    )
    hit_explicit = check_git_secret_leak(
        'cd fresh_proj && git init && git add train.py && git commit -m "leak"',
        cwd=str(tmp_path),
    )
    assert hit_explicit is not None
    assert "train.py:1" in hit_explicit[0]
    assert secret not in hit_explicit[0]

    # 5. Clean uninitialized repo passes cleanly.
    clean_dir = tmp_path / "clean_proj"
    clean_dir.mkdir()
    (clean_dir / "main.py").write_text(
        'import os\nKEY = os.environ.get("WANDB_API_KEY")\n', encoding="utf-8"
    )
    assert (
        check_git_secret_leak(
            'cd clean_proj; git init; git add -A; git commit -m "init"; git push -u origin main',
            cwd=str(tmp_path),
        )
        is None
    )

    # 6. Already-initialized repo: same-command ``git add -A && git commit`` and
    #    ``git add <path> && git commit`` both catch working-tree secrets.
    init_repo = _init_repo(tmp_path / "existing")
    (init_repo / "train.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    hit_init_add_all = check_git_secret_leak(
        'git add -A && git commit -m "add all"', cwd=str(init_repo)
    )
    assert hit_init_add_all is not None
    assert "train.py:1" in hit_init_add_all[0]
    assert secret not in hit_init_add_all[0]

    hit_init_add_path = check_git_secret_leak(
        'git add train.py && git commit -m "add one"', cwd=str(init_repo)
    )
    assert hit_init_add_path is not None
    assert "train.py:1" in hit_init_add_path[0]
    assert secret not in hit_init_add_path[0]


def test_same_command_add_commit_skips_unchanged_tracked_lines(tmp_path: Path) -> None:
    """An unchanged line already in HEAD cannot block an unrelated commit."""
    repo = _init_repo(tmp_path / "tracked_add")
    benign = "            rk_" + "sec1=" + "local_" + "x,\n"
    app = repo / "app.py"
    original = "def f():\n    return call(\n" + benign + "    )\n"
    app.write_text(original, encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "base")

    modified = original + "# unrelated change\n"
    app.write_text(modified, encoding="utf-8")
    assert (
        check_git_secret_leak('git add app.py && git commit -m "unrelated change"', cwd=str(repo))
        is None
    )

    secret = "sk_" + "live_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    app.write_text(modified + 'KEY = "' + secret + '"\n', encoding="utf-8")
    hit = check_git_secret_leak('git add app.py && git commit -m "add secret"', cwd=str(repo))
    assert hit is not None
    assert "app.py:" in hit[0]
    assert secret not in hit[0]


def test_same_command_add_commit_diffs_tracked_paths_against_head(tmp_path: Path) -> None:
    """A staged removal restored in the worktree must not look like a new line."""
    repo = _init_repo(tmp_path / "tracked_head_diff")
    secret = "sk_" + "live_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    app = repo / "app.py"
    app.write_text('mode = 1\nKEY = "' + secret + '"\n', encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "base")

    app.write_text("mode = 1\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    app.write_text('mode = 2\nKEY = "' + secret + '"\n', encoding="utf-8")

    assert (
        check_git_secret_leak('git add app.py && git commit -m "unrelated"', cwd=str(repo)) is None
    )


def test_same_command_add_commit_releases_multiline_keyword_in_new_file(tmp_path: Path) -> None:
    """A new source file's multiline Python keyword reference stays readable."""
    repo = _init_repo(tmp_path / "new_keyword")
    source = "def f():\n" "    return call(\n" "        rk_" + "sec1=" + "local_" + "x,\n" "    )\n"
    (repo / "new.py").write_text(source, encoding="utf-8")
    assert check_git_secret_leak('git add new.py && git commit -m "add"', cwd=str(repo)) is None


def test_same_command_add_commit_releases_keyword_added_to_existing_call(
    tmp_path: Path,
) -> None:
    """An added keyword inside an unchanged call uses the final file's open call."""
    repo = _init_repo(tmp_path / "existing_call")
    app = repo / "app.py"
    app.write_text("def f():\n    return call(\n        old,\n    )\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "base")

    app.write_text(
        "def f():\n    return call(\n        old,\n        rk_"
        + "sec1="
        + "local_"
        + "x,\n    )\n",
        encoding="utf-8",
    )
    assert (
        check_git_secret_leak('git add app.py && git commit -m "add keyword"', cwd=str(repo))
        is None
    )


def test_same_command_add_commit_masks_non_call_assignment_with_closed_call(
    tmp_path: Path,
) -> None:
    """A real file's closed call must not inherit a false open call from diff lines."""
    repo = _init_repo(tmp_path / "closed_call")
    app = repo / "app.py"
    app.write_text("old_call(\n)\nif enabled:\n    pass\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "base")

    app.write_text(
        "new_call(\n)\nif enabled:\n    rk_" + "sec1=" + "local_" + "x,\n",
        encoding="utf-8",
    )
    hit = check_git_secret_leak('git add app.py && git commit -m "change"', cwd=str(repo))
    assert hit is not None
    assert "app.py:" in hit[0]


def test_same_command_add_commit_resolves_context_from_repo_top_in_subdir(
    tmp_path: Path,
) -> None:
    """Diff paths are repo-relative even when the command runs from a subdirectory."""
    repo = _init_repo(tmp_path / "subdir_context")
    sub = repo / "sub"
    sub.mkdir()
    app = sub / "app.py"
    app.write_text("def f():\n    return call(\n        old,\n    )\n", encoding="utf-8")
    _git(repo, "add", "sub/app.py")
    _git(repo, "commit", "-m", "base")

    app.write_text(
        "def f():\n    return call(\n        old,\n        rk_"
        + "sec1="
        + "local_"
        + "x,\n    )\n",
        encoding="utf-8",
    )
    for command in (
        'git add app.py && git commit -m "change"',
        'git commit -am "change"',
        'git add -A && git commit -m "change"',
    ):
        assert check_git_secret_leak(command, cwd=str(sub)) is None, command


def test_same_command_add_commit_streams_context_past_untracked_cap(tmp_path: Path) -> None:
    """A large tracked file's line context is streamed, not cut at the file cap."""
    repo = _init_repo(tmp_path / "large_context")
    app = repo / "app.py"
    padding = "".join(f"# pad {i:05d} {'x' * 40}\n" for i in range(9000))
    original = padding + "def f():\n    return call(\n        old,\n    )\n"
    assert len(original.encode("utf-8")) > 256 * 1024
    app.write_text(original, encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "base")

    app.write_text(
        padding
        + "def f():\n    return call(\n        old,\n        rk_"
        + "sec1="
        + "local_"
        + "x,\n    )\n",
        encoding="utf-8",
    )
    assert check_git_secret_leak('git add app.py && git commit -m "large"', cwd=str(repo)) is None


def test_uninitialized_walk_respects_gitignore_force_skip_dirs_binaries_symlinks_and_caps(
    tmp_path: Path,
) -> None:
    """Pure-Python uninitialized walk respects ``.gitignore`` (unless ``-f``),
    skips build/cache/vendor dirs, binaries, and symlinks pointing outside root,
    and enforces the 128-file walk cap."""
    secret = "8f4a2e9c1b7d603f5e8a4c2b9d1f7e6a3c5b8d0e"
    proj = tmp_path / "proj"
    proj.mkdir()

    # 1. ``.gitignore`` globs + dir rules + negation.
    (proj / ".gitignore").write_text(".env\nsecrets/\n*.key\n!public.key\n", encoding="utf-8")
    (proj / ".env").write_text(f"WANDB_API_KEY={secret}\n", encoding="utf-8")
    (proj / "secrets").mkdir()
    (proj / "secrets" / "creds.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    (proj / "private.key").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    (proj / "app.py").write_text("X = 1\n", encoding="utf-8")

    # Respected without ``-f`` -> allowed!
    assert (
        check_git_secret_leak('git init && git add -A && git commit -m "ok"', cwd=str(proj)) is None
    )

    # ``-f`` overrides ``.gitignore`` on both ``add -f -A`` and ``add -f .env``.
    hit_force_all = check_git_secret_leak(
        'git init && git add -f -A && git commit -m "force all"', cwd=str(proj)
    )
    assert hit_force_all is not None
    assert secret not in hit_force_all[0]

    hit_force_env = check_git_secret_leak(
        'git init && git add -f .env && git commit -m "force env"', cwd=str(proj)
    )
    assert hit_force_env is not None
    assert ".env (secret-file)" in hit_force_env[0]
    assert secret not in hit_force_env[0]

    # Negated rule ``!public.key`` un-ignores ``public.key`` -> blocked!
    (proj / "public.key").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    hit_negated = check_git_secret_leak(
        'git init && git add -A && git commit -m "negated"', cwd=str(proj)
    )
    assert hit_negated is not None
    assert "public.key:1" in hit_negated[0]
    (proj / "public.key").unlink()

    # 2. Skipped internal/cache/build dirs & binary files never trigger.
    for skip_dir in (".cache", "dist", "build", "node_modules", ".venv", "__pycache__"):
        d = proj / skip_dir
        d.mkdir()
        (d / "leak.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    (proj / "model.bin").write_bytes(b"\x00\x01\x02AKIAIOSFODNN7EXAMPLE\x00\x03")
    assert (
        check_git_secret_leak('git init && git add -A && git commit -m "clean"', cwd=str(proj))
        is None
    )

    # 3. Symlinks (file and directory) pointing OUTSIDE root are skipped.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    (proj / "outside_file.py").symlink_to(outside / "secret.py")
    (proj / "outside_dir").symlink_to(outside)
    assert (
        check_git_secret_leak('git init && git add -A && git commit -m "symlinks"', cwd=str(proj))
        is None
    )
    assert (
        check_git_secret_leak(
            'git init && git add outside_file.py && git commit -m "symlink explicit"',
            cwd=str(proj),
        )
        is None
    )

    # 4. Walk enforces ``_MAX_UNTRACKED_FILES`` (128) cap cleanly.
    capped = tmp_path / "many"
    capped.mkdir()
    for i in range(_MAX_UNTRACKED_FILES + 20):
        (capped / f"f_{i:03d}.txt").write_text("ok\n", encoding="utf-8")
    walked = _walk_uninitialized_worktree(str(capped))
    assert len(walked) == _MAX_UNTRACKED_FILES


def test_json_and_python_dict_environ_key_assignments_and_exemptions(tmp_path: Path) -> None:
    """JSON key assignments (``"WANDB_API_KEY": "..."``) and Python dict/environ
    assignments (``os.environ["WANDB_API_KEY"] = "..."``) are caught while env
    lookups and placeholders stay exempt."""
    hex_secret = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"
    mixed_secret = "k9XmP2vL8nQ4wR7zT5yB3cF6hJ1dG0sA"

    for leaky_line in (
        f'{{"WANDB_API_KEY": "{hex_secret}"}}',
        f'    "WANDB_API_KEY": "{mixed_secret}",',
        f"'wandb_api_key': '{mixed_secret}'",
        f'os.environ["WANDB_API_KEY"] = "{hex_secret}"',
        f"os.environ['OPENAI_API_KEY'] = '{mixed_secret}'",
        f'config["secret_key"] = "{hex_secret}"',
    ):
        assert scan_line_for_secret_shapes(leaky_line), leaky_line

    for exempt_line in (
        'os.environ.get("WANDB_API_KEY")',
        'key = os.environ["WANDB_API_KEY"]',
        'os.environ["WANDB_API_KEY"] = os.environ.get("OTHER_KEY")',
        '{"WANDB_API_KEY": "${WANDB_API_KEY}"}',
        '{"WANDB_API_KEY": "your-key-here"}',
        '{"WANDB_API_KEY": "your-wandb-api-key-here"}',
        'os.environ["WANDB_API_KEY"] = "${WANDB_API_KEY}"',
        'os.environ["WANDB_API_KEY"] = "placeholder-wandb-api-key-12345"',
        f'assert cfg["api_key"] == "{hex_secret}"',
    ):
        assert scan_line_for_secret_shapes(exempt_line) == [], exempt_line

    # End-to-end compound ``git init && git add -A && git commit`` on JSON + Python environ.
    proj = tmp_path / "json_and_env"
    proj.mkdir()
    (proj / "config.json").write_text(
        json.dumps({"WANDB_API_KEY": hex_secret}, indent=2) + "\n", encoding="utf-8"
    )
    (proj / "setup.py").write_text(
        f'import os\nos.environ["WANDB_API_KEY"] = "{mixed_secret}"\n', encoding="utf-8"
    )
    hit = check_git_secret_leak(
        'cd json_and_env; git init; git add -A; git commit -m "init"; git push origin main',
        cwd=str(tmp_path),
    )
    assert hit is not None
    assert "config.json:2" in hit[0]
    assert "setup.py:2" in hit[0]
    assert hex_secret not in hit[0]
    assert mixed_secret not in hit[0]


def test_nested_clean_git_init_commit_push_does_not_inherit_dirty_ancestor_repo(
    tmp_path: Path,
) -> None:
    """Regression for Wave 1 MAJOR-1: ``_scan_push_action`` skips uninitialized
    ``git init`` targets so a clean nested init+commit+push inside a dirty parent
    repo does not walk up into the parent ``.git`` and false-positive."""
    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(bare, "init", "--bare")

    outer = _init_repo(tmp_path / "outer_dirty")
    _git(outer, "remote", "add", "origin", str(bare))
    _git(outer, "push", "-u", "origin", "main")

    # Add an unpushed secret commit in the outer parent repository.
    parent_secret = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"
    (outer / "old_secret.py").write_text(f'WANDB_API_KEY = "{parent_secret}"\n', encoding="utf-8")
    _git(outer, "add", "old_secret.py")
    _git(outer, "commit", "-m", "unpushed secret in parent")

    # 1. Clean nested init+commit+push inside the dirty parent repo -> allowed!
    inner_clean = outer / "inner_clean"
    inner_clean.mkdir()
    (inner_clean / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    assert (
        check_git_secret_leak(
            'cd inner_clean && git init && git add -A && git commit -m "clean" && '
            "git push origin main",
            cwd=str(outer),
        )
        is None
    )

    # 2. Dirty nested init+commit+push still blocks on the inner repo's own secret.
    inner_secret = "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e"
    inner_dirty = outer / "inner_dirty"
    inner_dirty.mkdir()
    (inner_dirty / "inner_leak.py").write_text(
        f'WANDB_API_KEY = "{inner_secret}"\n', encoding="utf-8"
    )
    hit_inner = check_git_secret_leak(
        'cd inner_dirty && git init && git add -A && git commit -m "dirty" && git push origin main',
        cwd=str(outer),
    )
    assert hit_inner is not None
    assert "inner_leak.py:1" in hit_inner[0]
    assert "old_secret.py" not in hit_inner[0]
    assert inner_secret not in hit_inner[0]

    # 3. Re-running ``git init`` on an ALREADY-initialized repo still scans unpushed commits.
    hit_outer = check_git_secret_leak("git init && git push origin main", cwd=str(outer))
    assert hit_outer is not None
    assert "old_secret.py:1" in hit_outer[0]
    assert parent_secret not in hit_outer[0]


def test_symlinked_repo_root_and_ignored_start_dir_and_bundled_init_flags(
    tmp_path: Path,
) -> None:
    """Regressions for Wave 1 MAJOR-2 (symlinked repo root), MAJOR-3 (gitignored
    ``start_dir`` / ancestors), and MINOR-1 (bundled short flags on ``git init``)."""
    secret = "8f4a2e9c1b7d603f5e8a4c2b9d1f7e6a3c5b8d0e"

    # --- MAJOR-2: Symlinked repo root ``link_proj -> real_proj`` ---
    real_proj = tmp_path / "real_proj"
    real_proj.mkdir()
    (real_proj / "leak.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    (real_proj / "sub").mkdir()
    (real_proj / "sub" / "nested.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    link_proj = tmp_path / "link_proj"
    link_proj.symlink_to(real_proj)

    for cmd, run_cwd in (
        ('git init && git add -A && git commit -m "cwd root"', str(link_proj)),
        ('cd link_proj && git init && git add -A && git commit -m "cd root"', str(tmp_path)),
        (
            'git init link_proj && git -C link_proj add -A && git -C link_proj commit -m "arg"',
            str(tmp_path),
        ),
        ('git init && git add leak.py && git commit -m "explicit"', str(link_proj)),
    ):
        hit = check_git_secret_leak(cmd, cwd=run_cwd)
        assert hit is not None, cmd
        assert "leak.py:1" in hit[0], cmd
        assert secret not in hit[0], cmd

    hit_sub_dot = check_git_secret_leak(
        'git init && cd sub && git add . && git commit -m "sub dot"', cwd=str(link_proj)
    )
    assert hit_sub_dot is not None
    assert "sub/nested.py:1" in hit_sub_dot[0]
    assert secret not in hit_sub_dot[0]

    # Symlinked child dir escaping a symlinked repo root is still NOT traversed.
    outside = tmp_path / "outside_escape"
    outside.mkdir()
    (outside / "ext.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    clean_real = tmp_path / "clean_real"
    clean_real.mkdir()
    (clean_real / "ok.py").write_text("X = 1\n", encoding="utf-8")
    (clean_real / "ext_dir").symlink_to(outside)
    (clean_real / "ext_file.py").symlink_to(outside / "ext.py")
    clean_link = tmp_path / "clean_link"
    clean_link.symlink_to(clean_real)
    assert (
        check_git_secret_leak('git init && git add -A && git commit -m "ok"', cwd=str(clean_link))
        is None
    )

    # --- MAJOR-3: Gitignored ``start_dir`` and ancestor directories ---
    gi_proj = tmp_path / "gi_start_dir"
    gi_proj.mkdir()
    (gi_proj / ".gitignore").write_text("secrets/\n", encoding="utf-8")
    (gi_proj / "secrets" / "deep").mkdir(parents=True)
    (gi_proj / "secrets" / "creds.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    (gi_proj / "secrets" / "deep" / "nested.py").write_text(
        f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8"
    )
    (gi_proj / "ok.py").write_text("OK = True\n", encoding="utf-8")

    # Without ``-f``, ignored dir / subdir targets respect ``.gitignore``.
    assert (
        check_git_secret_leak('git init && git add secrets && git commit -m "ig"', cwd=str(gi_proj))
        is None
    )
    assert (
        check_git_secret_leak(
            'git init && cd secrets && git add . && git commit -m "ig dot"', cwd=str(gi_proj)
        )
        is None
    )
    assert (
        check_git_secret_leak(
            'git init && git add secrets/deep && git commit -m "ig nested"', cwd=str(gi_proj)
        )
        is None
    )

    # With ``-f``, ``.gitignore`` is overridden on both directory and subdir-dot forms.
    hit_force_dir = check_git_secret_leak(
        'git init && git add -f secrets && git commit -m "force dir"', cwd=str(gi_proj)
    )
    assert hit_force_dir is not None
    assert "secrets/creds.py:1" in hit_force_dir[0]
    assert secret not in hit_force_dir[0]

    hit_force_dot = check_git_secret_leak(
        'git init && cd secrets && git add -f . && git commit -m "force dot"', cwd=str(gi_proj)
    )
    assert hit_force_dot is not None
    assert "secrets/creds.py:1" in hit_force_dot[0]
    assert secret not in hit_force_dot[0]

    # --- MINOR-1: Bundled short flags on ``git init`` (``-qb main <dir>`` & ``-bsub <dir>``) ---
    # Nest inside an existing git repo that ignores both subdirs so ``preceded_by_init``
    # must resolve the real directory operand (not swallow ``main`` as the dir!).
    outer = _init_repo(tmp_path / "outer_bundled")
    (outer / ".gitignore").write_text("proj_qb/\nproj_attached/\n", encoding="utf-8")
    _git(outer, "add", ".gitignore")
    _git(outer, "commit", "-m", "ignore bundled subdirs")

    proj_qb = outer / "proj_qb"
    proj_qb.mkdir()
    (proj_qb / "leak.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    hit_qb = check_git_secret_leak(
        'git init -qb main proj_qb && git -C proj_qb add -A && git -C proj_qb commit -m "init"',
        cwd=str(outer),
    )
    assert hit_qb is not None
    assert "leak.py:1" in hit_qb[0]
    assert secret not in hit_qb[0]

    proj_att = outer / "proj_attached"
    proj_att.mkdir()
    (proj_att / "leak.py").write_text(f'WANDB_API_KEY = "{secret}"\n', encoding="utf-8")
    hit_att = check_git_secret_leak(
        "git init -bsub proj_attached && git -C proj_attached add -A && "
        'git -C proj_attached commit -m "init"',
        cwd=str(outer),
    )
    assert hit_att is not None
    assert "leak.py:1" in hit_att[0]
    assert secret not in hit_att[0]


# Field case 2026-12-17 (session 3d8c6adca31b, guard 0.126.5): a Markdown runbook
# line whose identifier ends in `_AUTH` and whose value is a quoted, multi-word
# Cloud Logging filter was refused as `npmrc-auth-token`. Built by concatenation
# so this source file never carries the shape itself.
_DQ = '"'
_SQ = "'"
_FIELD_AUTH_FILTER = (
    "resource.type="
    + _DQ
    + "service_account"
    + _DQ
    + " AND protoPayload.methodName="
    + _DQ
    + "GenerateAccessToken"
    + _DQ
    + " AND protoPayload.authenticationInfo.principalEmail="
    + _DQ
    + "sa@proj.iam.gserviceaccount.com"
    + _DQ
)
_FIELD_AUTH_LINE = "GAT" + "_AUTH=" + _SQ + _FIELD_AUTH_FILTER + _SQ
_B64_AUTH = "dG9rZW4xMjM0" + "NTY3ODkw"
_NPM_TOKEN = "npm" + "_" + "A1b2C3d4E5f6G7h8I9j0" + "K1l2M3n4O5p6Q7r8"


def test_quoted_multiword_auth_value_is_not_an_npm_token() -> None:
    for line in (
        _FIELD_AUTH_LINE,
        "- `" + _FIELD_AUTH_LINE + "`",
        "export " + _FIELD_AUTH_LINE,
        "gat" + "_auth=" + _DQ + "severity>=ERROR AND resource.type=gce_instance" + _DQ,
    ):
        assert scan_line_for_secret_shapes(line) == [], line

    for line in (
        # Quoted but a single word: exactly what an npm `_auth` value looks like.
        "FOO" + "_AUTH=" + _SQ + _B64_AUTH + _SQ,
        # Unterminated, or closing only on a later line.
        "FOO" + "_AUTH=" + _DQ + "dG9rZW4xMjM0 NTY3ODkw",
        # The npm spellings themselves are never released.
        "_auth" + "=" + _SQ + "dG9rZW4xMjM0 NTY3ODkw" + _SQ,
        "//registry.npmjs.org/:" + "_authToken=" + _SQ + "dG9rZW4xMjM0 NTY3ODkw" + _SQ,
        # A vendor / strong-prefix token, even with trailing words.
        "FOO" + "_AUTH=" + _SQ + _NPM_TOKEN + " x" + _SQ,
        "FOO" + "_AUTH=" + _SQ + "filter " + _NPM_TOKEN + _SQ,
        # An HTTP auth scheme carries its credential in the second word.
        "PROXY" + "_AUTH=" + _DQ + "Bearer " + "abcDEF123456ghiJKL789" + _DQ,
    ):
        assert "npmrc-auth-token" in scan_line_for_secret_shapes(line), line


@pytest.mark.asyncio
@pytest.mark.parametrize("released", [True, False])
async def test_quoted_multiword_auth_value_commits_through_check_tool_call(
    tmp_path: Path, released: bool
) -> None:
    repo = _init_repo(tmp_path / "repo")
    line = _FIELD_AUTH_LINE if released else "FOO" + "_AUTH=" + _SQ + _B64_AUTH + _SQ
    (repo / "runbook.md").write_text(f"# Runbook\n\n```\n{line}\n```\n", encoding="utf-8")
    _git(repo, "add", "runbook.md")
    ctx = CallContext(cwd=str(repo), env={**os.environ, **_GIT_ENV}, scratchpad=None)
    outcome = await check_tool_call(
        "bash",
        {"command": 'git commit -m "docs: add runbook"'},
        ctx,
        judge=None,
        settings=GuardSettings(enabled=True, rules_dirs=()),
    )
    if released:
        assert outcome is None or not outcome.blocked, outcome
        _git(repo, "commit", "-m", "docs: add runbook")
        assert "runbook.md" in _git(repo, "show", "--name-only", "HEAD").stdout
    else:
        assert outcome is not None and outcome.blocked is True
        assert outcome.rule == PRE_PUSH_SECRET_LEAK_RULE
        assert "runbook.md:4 (npmrc-auth-token)" in outcome.text
        assert _B64_AUTH not in outcome.text


# Round-1 review on PR #5399 (R1-1): credential-shaped `*_AUTH` values whose
# secret sits in the 2nd/3rd word or an inner pair must stay blocked. Every
# token is built by concatenation so this file never carries a credential shape.
_R11_TOK = "Zq7" + "Lm2Xp9Rt4Vb8Nc1Kd6Hs3Jw5Fy0Ga" + "Ue4TiOo9Pq"
_R11_UUID = "3f2b9c1e" + "-4d5a-4b6c-9e8f-" + "1a2b3c4d5e6f"
_R11_B64 = "dG9rZW4xMjM0" + "NTY3ODkw"
_R11_SHORT_B64 = "dXNlcjpwYXNz" + "=="
_R11_HEX = "9f86d081884c7d65" + "9a2feaa0c55ad015"
_R11_SID = "AC" + _R11_HEX[::-1]
_R11_PW = "hunter2" + "Pass9"
_R11_CREDENTIAL_LINES = (
    "API" + "_AUTH" + '="Bearer ' + _R11_TOK + '"',
    "SPLUNK" + "_AUTH" + '="Splunk ' + _R11_UUID + '"',
    "SF" + "_AUTH" + '="OAuth ' + _R11_TOK + '"',
    "export SERVICE" + "_AUTH" + '="Basic ' + _R11_B64 + '"',
    "NPM" + "_AUTH" + '="' + _R11_SHORT_B64 + ' x"',
    "NPM_CONFIG_" + "_AUTH" + '="' + _R11_SHORT_B64 + ' x"',
    "export NPM" + "_AUTH" + "='" + _R11_B64 + " # rotated'",
    "HDR" + "_AUTH" + '="Authorization: Bearer ' + _R11_TOK + '"',
    "PROXY" + "_AUTH" + '="Proxy-Authorization: Basic ' + _R11_B64 + '"',
    "AZ" + "_AUTH" + '="SharedKey acct:' + _R11_TOK + '"',
    "REDIS" + "_AUTH" + '="default ' + _R11_PW + '"',
    "TWILIO" + "_AUTH" + '="' + _R11_SID + " " + _R11_HEX + '"',
    "GIT" + "_AUTH" + '="x-access-token ' + _R11_TOK + '"',
    "FOO" + "_AUTH" + '="' + _R11_TOK + " " + _R11_TOK + '"',
    "DB" + "_AUTH" + '="--password ' + _R11_PW + '"',
    "FOO" + "_AUTH" + '="' + _R11_HEX + ' prod"',
    "PG" + "_AUTH" + '="host=db user=app password=' + _R11_PW + '"',
    "KAFKA" + "_AUTH" + '=\'PlainLoginModule required username="app" password="' + _R11_PW + "\";'",
    "DOCKER"
    + "_AUTH"
    + '=\'{"auths": {"registry.example.com": {"auth": "'
    + _R11_SHORT_B64
    + "\"}}}'",
    "FOO" + "_AUTHTOKEN" + '="' + _R11_B64 + ' x"',
    "BASIC" + "_AUTH" + '="admin ' + _R11_PW + '"',
)


def test_r1_1_credential_shaped_auth_values_stay_blocked() -> None:
    for line in _R11_CREDENTIAL_LINES:
        assert "npmrc-auth-token" in scan_line_for_secret_shapes(line), line


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path", ["scripts/smoke.sh", "scripts/hec.sh", "scripts/sf.sh", "deploy/env.sh"]
)
async def test_r1_1_credential_auth_files_are_refused_on_commit(tmp_path: Path, path: str) -> None:
    """The four files the review committed through `check_tool_call` at the
    word-shape-only head; each is refused again, without echoing the value."""
    line = {
        "scripts/smoke.sh": _R11_CREDENTIAL_LINES[0],
        "scripts/hec.sh": _R11_CREDENTIAL_LINES[1],
        "scripts/sf.sh": _R11_CREDENTIAL_LINES[2],
        "deploy/env.sh": _R11_CREDENTIAL_LINES[3],
    }[path]
    repo = _init_repo(tmp_path / "repo")
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"#!/bin/sh\n{line}\n", encoding="utf-8")
    _git(repo, "add", path)
    ctx = CallContext(cwd=str(repo), env={**os.environ, **_GIT_ENV}, scratchpad=None)
    outcome = await check_tool_call(
        "bash",
        {"command": 'git commit -m "add script"'},
        ctx,
        judge=None,
        settings=GuardSettings(enabled=True, rules_dirs=()),
    )
    assert outcome is not None and outcome.blocked is True, path
    assert outcome.rule == PRE_PUSH_SECRET_LEAK_RULE
    assert f"{path}:2 (npmrc-auth-token)" in outcome.text
    for secret in (_R11_TOK, _R11_UUID, _R11_B64):
        assert secret not in outcome.text


# --- Remote merge-commit handling & combined-diff scanning (PR #5306) -------

# Concatenated so this test source file never carries a literal token shape.
_MERGE_VENDOR_TOK_1 = "sk-" + "ant-api03-" + "Aa11Bb22Cc33Dd44Ee55Ff66Gg77Hh88"
_MERGE_VENDOR_TOK_2 = "sk-" + "proj-" + "Zz99Yy88Xx77Ww66Vv55Uu44Tt33Ss22"


def _init_repo_with_remote(tmp_path: Path) -> tuple[Path, Path]:
    """Create a bare ``origin.git`` remote and a cloned repo with ``main`` pushed."""
    bare = tmp_path / "origin.git"
    bare.mkdir(parents=True, exist_ok=True)
    _git(bare, "init", "--bare", "-b", "main")
    repo = tmp_path / "repo"
    subprocess.run(
        ["git", "clone", str(bare), str(repo)],
        env={**os.environ, **_GIT_ENV},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Test Dev")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "chore: initial commit")
    _git(repo, "push", "-u", "origin", "main")
    return bare, repo


def _git_allow_conflict(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env={**os.environ, **_GIT_ENV},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def test_collect_added_diff_lines_unified_and_combined_diffs() -> None:
    """``_collect_added_diff_lines`` parses 1-parent unified diffs and N-parent
    ``diff --cc`` combined diffs with exact line numbers, skipping parent-inherited
    lines and never mistaking ``+++ `` indented octopus body lines for headers."""
    unified = (
        "diff --git a/app.py b/app.py\n"
        "index 111..222 100644\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -4,1 +4,2 @@ def f():\n"
        " keep\n"
        "+added_on_5\n"
    ).encode("utf-8")
    assert _collect_added_diff_lines(unified) == [("app.py", 5, "added_on_5")]

    combined_2 = (
        "diff --cc shared.py\n"
        "index 111,222..333\n"
        "--- a/shared.py\n"
        "+++ b/shared.py\n"
        "@@@ -10,1 -12,2 +13,4 @@@\n"
        "- removed_from_p1\n"
        " -removed_from_p2\n"
        "--removed_from_both\n"
        "+ inherited_from_p2_line_13\n"
        " +inherited_from_p1_line_14\n"
        "  context_line_15\n"
        "++brand_new_line_16\n"
    ).encode("utf-8")
    assert _collect_added_diff_lines(combined_2) == [("shared.py", 16, "brand_new_line_16")]

    combined_3 = (
        "diff --cc oct.py\n"
        "index 111,222,333..444\n"
        "--- a/oct.py\n"
        "+++ b/oct.py\n"
        "@@@@ -1,0 -1,0 -1,0 +7,3 @@@@\n"
        "++ inherited_from_p3_line_7\n"
        "+++def f():\n"
        "+++    indented_line_9\n"
    ).encode("utf-8")
    assert _collect_added_diff_lines(combined_3) == [
        ("oct.py", 8, "def f():"),
        ("oct.py", 9, "    indented_line_9"),
    ]


def test_remote_merge_allows_unchanged_upstream_fixtures_including_subdir_and_worktree(
    tmp_path: Path,
) -> None:
    """PR #5306 regression: merging ``origin/main`` carrying upstream token fixtures
    and upstream-tracked filenames must not false-positive on ``git commit`` from
    repo root, a subdirectory (even with ``diff.relative=true``), or a linked worktree."""
    _, repo = _init_repo_with_remote(tmp_path)

    # Feature branch diverges cleanly.
    _git(repo, "checkout", "-b", "feat")
    (repo / "feat.py").write_text("FEATURE = True\n", encoding="utf-8")
    _git(repo, "add", "feat.py")
    _git(repo, "commit", "-m", "feat: add feature")

    # Upstream main adds unit-test files containing vendor-prefixed-token fixtures
    # plus an upstream-tracked .env file, and pushes to origin/main.
    _git(repo, "checkout", "main")
    (repo / "tests" / "unit").mkdir(parents=True)
    (repo / "tests" / "unit" / "test_verifier.py").write_text(
        f'FIXTURE = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8"
    )
    (repo / "tests" / "unit" / "test_wiring.py").write_text(
        f'FIXTURE = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8"
    )
    (repo / ".env").write_text("UPSTREAM_FLAG=1\n", encoding="utf-8")
    _git(repo, "add", "tests", ".env")
    _git(repo, "commit", "-m", "test: upstream fixtures")
    _git(repo, "push", "origin", "main")

    # 1. Merge origin/main into feat in main repo (root + subdir with diff.relative=true).
    _git(repo, "checkout", "feat")
    _git(repo, "config", "diff.relative", "true")
    _git(repo, "merge", "--no-commit", "--no-ff", "origin/main")

    assert check_git_secret_leak('git commit -m "merge origin/main"', cwd=str(repo)) is None
    assert (
        check_git_secret_leak('git commit -m "merge origin/main"', cwd=str(repo / "tests" / "unit"))
        is None
    )

    # Negative control from subdirectory: staging a NEW secret file in repo root
    # while cwd is ``tests/unit`` must STILL block (proves ``:(top,literal)`` works).
    (repo / "new_leak[1].py").write_text(f'TOKEN = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(repo, "add", "new_leak[1].py")
    sub_hit = check_git_secret_leak(
        'git commit -m "merge origin/main"', cwd=str(repo / "tests" / "unit")
    )
    assert sub_hit is not None
    assert "new_leak[1].py:1 (vendor-prefixed-token)" in sub_hit[0]
    assert _MERGE_VENDOR_TOK_2 not in sub_hit[0]
    _git(repo, "merge", "--abort")
    (repo / "new_leak[1].py").unlink(missing_ok=True)

    # 2. Linked git worktree (root + subdirectory, plus negative control).
    wt = tmp_path / "wt-feat"
    _git(repo, "worktree", "add", "-b", "feat-wt", str(wt), "feat")
    _git(wt, "merge", "--no-commit", "--no-ff", "origin/main")
    assert check_git_secret_leak('git commit -m "merge origin/main"', cwd=str(wt)) is None
    assert (
        check_git_secret_leak('git commit -m "merge origin/main"', cwd=str(wt / "tests" / "unit"))
        is None
    )
    (wt / "wt_leak.py").write_text(f'TOKEN = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(wt, "add", "wt_leak.py")
    wt_hit = check_git_secret_leak(
        'git commit -m "merge origin/main"', cwd=str(wt / "tests" / "unit")
    )
    assert wt_hit is not None
    assert "wt_leak.py:1 (vendor-prefixed-token)" in wt_hit[0]
    assert _MERGE_VENDOR_TOK_2 not in wt_hit[0]


def test_remote_merge_conflict_resolution_clean_vs_new_leak_exact_line(tmp_path: Path) -> None:
    """In a conflict-resolved remote merge where ``origin/main`` already carried a
    token fixture (even shifted by line-number edits), clean resolution is allowed
    while adding a brand-new token blocks naming ONLY the exact new line."""
    _, repo = _init_repo_with_remote(tmp_path)

    base_lines = [f"line_{i} = {i}" for i in range(1, 11)]
    (repo / "sub").mkdir()
    shared = repo / "sub" / "shared[1].py"
    shared.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
    _git(repo, "add", "sub/shared[1].py")
    _git(repo, "commit", "-m", "chore: seed shared")
    _git(repo, "push", "origin", "main")

    # Feature branch shifts lines down by adding 3 lines at top and edits line 10.
    _git(repo, "checkout", "-b", "feat")
    feat_lines = ["head_1 = 1", "head_2 = 2", "head_3 = 3", *base_lines[:-1], "line_10 = 'feat'"]
    shared.write_text("\n".join(feat_lines) + "\n", encoding="utf-8")
    _git(repo, "add", "sub/shared[1].py")
    _git(repo, "commit", "-m", "feat: edit shared")

    # Upstream main edits line 10 (causing a conflict) and appends an upstream fixture.
    _git(repo, "checkout", "main")
    upstream_lines = [*base_lines[:-1], "line_10 = 'main'", f'UPSTREAM = "{_MERGE_VENDOR_TOK_1}"']
    shared.write_text("\n".join(upstream_lines) + "\n", encoding="utf-8")
    _git(repo, "add", "sub/shared[1].py")
    _git(repo, "commit", "-m", "main: add upstream fixture")
    _git(repo, "push", "origin", "main")

    # Merge origin/main into feat -> conflict on sub/shared[1].py.
    _git(repo, "checkout", "feat")
    merge_res = _git_allow_conflict(repo, "merge", "--no-commit", "--no-ff", "origin/main")
    assert merge_res.returncode != 0

    # Clean conflict resolution keeping the shifted upstream fixture on line 14.
    clean_resolved = [
        "head_1 = 1",
        "head_2 = 2",
        "head_3 = 3",
        *base_lines[:-1],
        "line_10 = 'merged'",
        f'UPSTREAM = "{_MERGE_VENDOR_TOK_1}"',
    ]
    shared.write_text("\n".join(clean_resolved) + "\n", encoding="utf-8")
    _git(repo, "add", "sub/shared[1].py")
    assert check_git_secret_leak('git commit -m "merge origin/main"', cwd=str(repo)) is None
    assert check_git_secret_leak('git commit -m "merge origin/main"', cwd=str(repo / "sub")) is None

    # Leaky conflict resolution introducing a brand-new token on line 16.
    leaky_resolved = [
        *clean_resolved,
        "extra_note = 'ok'",
        f'NEW_LEAK = "{_MERGE_VENDOR_TOK_2}"',
    ]
    shared.write_text("\n".join(leaky_resolved) + "\n", encoding="utf-8")
    _git(repo, "add", "sub/shared[1].py")
    for check_cwd in (str(repo), str(repo / "sub")):
        hit = check_git_secret_leak('git commit -m "merge origin/main"', cwd=check_cwd)
        assert hit is not None
        assert "sub/shared[1].py:16 (vendor-prefixed-token)" in hit[0]
        assert "sub/shared[1].py:14" not in hit[0]
        assert _MERGE_VENDOR_TOK_1 not in hit[0]
        assert _MERGE_VENDOR_TOK_2 not in hit[0]


def test_remote_merge_still_blocks_new_secret_files_renames_and_code_leaks(tmp_path: Path) -> None:
    """During a remote merge, staging a new ``.env``, a new leaky code file, or
    renaming an existing upstream file to ``.env`` must still block."""
    _, repo = _init_repo_with_remote(tmp_path)

    _git(repo, "checkout", "-b", "feat")
    (repo / "feat.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "feat.py")
    _git(repo, "commit", "-m", "feat: work")

    _git(repo, "checkout", "main")
    (repo / "upstream_note.txt").write_text("hello upstream\n", encoding="utf-8")
    (repo / "upstream_fixture.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    _git(repo, "add", "upstream_note.txt", "upstream_fixture.py")
    _git(repo, "commit", "-m", "main: upstream files")
    _git(repo, "push", "origin", "main")

    _git(repo, "checkout", "feat")
    _git(repo, "merge", "--no-commit", "--no-ff", "origin/main")
    assert check_git_secret_leak('git commit -m "merge"', cwd=str(repo)) is None

    # 1. Brand-new .env file added during merge.
    (repo / ".env").write_text("PLAIN=1\n", encoding="utf-8")
    _git(repo, "add", ".env")
    env_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert env_hit is not None
    assert "- .env (secret-file)" in env_hit[0]
    _git(repo, "rm", "--cached", "-f", ".env")
    (repo / ".env").unlink()

    # 2. Brand-new code file with a secret added during merge.
    (repo / "leak.py").write_text(
        f"a = 1\nb = 2\nKEY = '{_MERGE_VENDOR_TOK_2}'\n", encoding="utf-8"
    )
    _git(repo, "add", "leak.py")
    code_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert code_hit is not None
    assert "leak.py:3 (vendor-prefixed-token)" in code_hit[0]
    assert "upstream_fixture.py" not in code_hit[0]
    assert _MERGE_VENDOR_TOK_2 not in code_hit[0]
    _git(repo, "rm", "--cached", "-f", "leak.py")
    (repo / "leak.py").unlink()

    # 3. Renaming an upstream tracked file into .env during merge (--no-renames catches it).
    _git(repo, "mv", "upstream_note.txt", ".env")
    rename_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert rename_hit is not None
    assert "- .env (secret-file)" in rename_hit[0]


def test_unpushed_local_branch_merge_still_blocks_with_and_without_remotes(tmp_path: Path) -> None:
    """Security invariant: merging a local branch NOT reachable from ``--remotes``
    must still block secrets, both in repos with remotes and local-only repos."""
    # 1. Repo WITH a remote: unpushed local branch.
    _, repo = _init_repo_with_remote(tmp_path / "with-remote")
    _git(repo, "checkout", "-b", "feat")
    (repo / "feat.py").write_text("ok = True\n", encoding="utf-8")
    _git(repo, "add", "feat.py")
    _git(repo, "commit", "-m", "feat: clean")

    _git(repo, "checkout", "-b", "local-leaky", "main")
    (repo / "local_leak.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    _git(repo, "add", "local_leak.py")
    _git(repo, "commit", "-m", "local: secret not pushed")

    _git(repo, "checkout", "feat")
    _git(repo, "merge", "--no-commit", "--no-ff", "local-leaky")
    hit_remote_repo = check_git_secret_leak('git commit -m "merge local"', cwd=str(repo))
    assert hit_remote_repo is not None
    assert "local_leak.py:1 (vendor-prefixed-token)" in hit_remote_repo[0]
    assert _MERGE_VENDOR_TOK_1 not in hit_remote_repo[0]

    # 2. Local-only repo WITH NO remotes.
    local_repo = _init_repo(tmp_path / "local-only")
    _git(local_repo, "checkout", "-b", "side")
    (local_repo / "side_leak.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(local_repo, "add", "side_leak.py")
    _git(local_repo, "commit", "-m", "side: secret")

    _git(local_repo, "checkout", "main")
    (local_repo / "main.py").write_text("x = 1\n", encoding="utf-8")
    _git(local_repo, "add", "main.py")
    _git(local_repo, "commit", "-m", "main: diverge")

    _git(local_repo, "merge", "--no-commit", "--no-ff", "side")
    hit_local_only = check_git_secret_leak('git commit -m "merge side"', cwd=str(local_repo))
    assert hit_local_only is not None
    assert "side_leak.py:1 (vendor-prefixed-token)" in hit_local_only[0]
    assert _MERGE_VENDOR_TOK_2 not in hit_local_only[0]


def test_octopus_merge_remote_and_unpushed_local_parents(tmp_path: Path) -> None:
    """In an octopus merge with one remote parent and one unpushed local parent,
    verbatim remote files are allowed while a secret from the unpushed local parent blocks."""
    _, repo = _init_repo_with_remote(tmp_path)

    # Diverge main (HEAD).
    _git(repo, "checkout", "-b", "feat")
    (repo / "feat.py").write_text("feat = 1\n", encoding="utf-8")
    _git(repo, "add", "feat.py")
    _git(repo, "commit", "-m", "feat: commit")

    # Remote parent branch (pushed to origin) carrying an upstream fixture.
    _git(repo, "checkout", "-b", "upstream-a", "main")
    (repo / "remote_fixture.py").write_text(f'FIX = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    _git(repo, "add", "remote_fixture.py")
    _git(repo, "commit", "-m", "remote: upstream fixture")
    _git(repo, "push", "-u", "origin", "upstream-a")

    # Unpushed local parent branch carrying a clean file first.
    _git(repo, "checkout", "-b", "local-clean", "main")
    (repo / "local_clean.py").write_text("clean = 1\n", encoding="utf-8")
    _git(repo, "add", "local_clean.py")
    _git(repo, "commit", "-m", "local: clean")

    # Unpushed local parent branch carrying a secret.
    _git(repo, "checkout", "-b", "local-leaky", "main")
    (repo / "local_secret.py").write_text(f'LEAK = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(repo, "add", "local_secret.py")
    _git(repo, "commit", "-m", "local: leak")

    # 1. Octopus merge of remote + clean local -> ALLOW.
    _git(repo, "checkout", "feat")
    _git(repo, "merge", "--no-commit", "--no-ff", "origin/upstream-a", "local-clean")
    assert check_git_secret_leak('git commit -m "octopus clean"', cwd=str(repo)) is None
    _git(repo, "merge", "--abort")

    # 2. Octopus merge of remote + leaky local -> BLOCK on local_secret.py only.
    _git(repo, "merge", "--no-commit", "--no-ff", "origin/upstream-a", "local-leaky")
    hit = check_git_secret_leak('git commit -m "octopus leaky"', cwd=str(repo))
    assert hit is not None
    assert "local_secret.py:1 (vendor-prefixed-token)" in hit[0]
    assert "remote_fixture.py" not in hit[0]
    assert _MERGE_VENDOR_TOK_2 not in hit[0]


def test_outgoing_merge_commit_push_combined_diff_exact_lines_and_no_fp(tmp_path: Path) -> None:
    """``git push`` scanning outgoing merge commits via ``git show`` combined diffs
    (``diff --cc`` / ``@@@``) allows clean remote merges and flags new conflict-resolution
    leaks at their exact result line number (never ``:1`` or shifted upstream lines)."""
    _, repo = _init_repo_with_remote(tmp_path)

    base_lines = [f"line_{i} = {i}" for i in range(1, 10)]
    (repo / "shared.py").write_text("\n".join(base_lines) + "\n", encoding="utf-8")
    _git(repo, "add", "shared.py")
    _git(repo, "commit", "-m", "chore: seed shared")
    _git(repo, "push", "origin", "main")

    # Feature branch shifts lines down by 2 lines at top and edits line 9.
    _git(repo, "checkout", "-b", "feat")
    feat_lines = ["h1 = 1", "h2 = 2", *base_lines[:-1], "line_9 = 'feat'"]
    (repo / "shared.py").write_text("\n".join(feat_lines) + "\n", encoding="utf-8")
    _git(repo, "add", "shared.py")
    _git(repo, "commit", "-m", "feat: edit shared")

    # Upstream main adds an upstream fixture file + edits shared.py with an upstream token.
    _git(repo, "checkout", "main")
    (repo / "upstream_test.py").write_text(f'UP = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    main_lines = [*base_lines[:-1], "line_9 = 'main'", f'UP_TOK = "{_MERGE_VENDOR_TOK_1}"']
    (repo / "shared.py").write_text("\n".join(main_lines) + "\n", encoding="utf-8")
    _git(repo, "add", "upstream_test.py", "shared.py")
    _git(repo, "commit", "-m", "main: upstream token fixtures")
    _git(repo, "push", "origin", "main")

    # 1. Clean conflict-resolved merge commit -> git push ALLOWS.
    _git(repo, "checkout", "feat")
    merge_res = _git_allow_conflict(repo, "merge", "--no-commit", "--no-ff", "origin/main")
    assert merge_res.returncode != 0
    clean_lines = [
        "h1 = 1",
        "h2 = 2",
        *base_lines[:-1],
        "line_9 = 'resolved'",
        f'UP_TOK = "{_MERGE_VENDOR_TOK_1}"',
    ]
    (repo / "shared.py").write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
    _git(repo, "add", "shared.py")
    _git(repo, "commit", "-m", "merge origin/main cleanly")
    assert check_git_secret_leak("git push origin feat", cwd=str(repo)) is None

    # 2. Merge commit whose conflict resolution adds a brand-new token on line 15 -> BLOCKS at :15.
    _git(repo, "reset", "--hard", "HEAD~1")
    merge_res2 = _git_allow_conflict(repo, "merge", "--no-commit", "--no-ff", "origin/main")
    assert merge_res2.returncode != 0
    leaky_lines = [
        *clean_lines,  # lines 1..12 (line 12 is shifted upstream UP_TOK)
        "pad_13 = 13",
        "pad_14 = 14",
        f'NEW_TOK = "{_MERGE_VENDOR_TOK_2}"',  # exact line 15
    ]
    (repo / "shared.py").write_text("\n".join(leaky_lines) + "\n", encoding="utf-8")
    _git(repo, "add", "shared.py")
    _git(repo, "commit", "-m", "merge origin/main with new leak")

    push_hit = check_git_secret_leak("git push origin feat", cwd=str(repo))
    assert push_hit is not None
    assert "shared.py:15 (vendor-prefixed-token)" in push_hit[0]
    assert "shared.py:1 " not in push_hit[0]
    assert "shared.py:12" not in push_hit[0]
    assert "upstream_test.py" not in push_hit[0]
    assert _MERGE_VENDOR_TOK_1 not in push_hit[0]
    assert _MERGE_VENDOR_TOK_2 not in push_hit[0]


def test_remote_merge_truncated_parent_diff_and_name_status_still_blocks_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1 + m2 regression: truncation of a parent diff chunk, a single-file parent
    diff, a ``--name-status`` query, or a chunk ``head_diff`` during a remote merge
    must never drop a newly staged secret."""
    _, repo = _init_repo_with_remote(tmp_path)

    # Feature branch introduces a large file ``a_big.txt`` (~12 KiB, absent from
    # origin/main) plus several padded files so diffing against origin/main can
    # trigger truncation independently of diffing against HEAD.
    _git(repo, "checkout", "-b", "feat")
    big_lines = [f"big_payload_{i:04d} = {'x' * 60}" for i in range(200)]
    (repo / "a_big.txt").write_text("\n".join(big_lines) + "\n", encoding="utf-8")
    for idx in range(8):
        (repo / f"feat_padding_file_{idx:02d}.txt").write_text(f"pad {idx}\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: large branch file")

    # Upstream main adds a clean upstream fixture and pushes to origin/main.
    _git(repo, "checkout", "main")
    (repo / "upstream_fixture.py").write_text(f'UP = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    _git(repo, "add", "upstream_fixture.py")
    _git(repo, "commit", "-m", "main: upstream fixture")
    _git(repo, "push", "origin", "main")

    # Merge origin/main into feat, inject a secret-shaped line at line 1 of
    # a_big.txt (so BOTH a_big.txt and z_leak.py enter parent diff comparison
    # and a_big.txt's >4096 B diff vs origin/main truncates the multi-file
    # chunk before z_leak.py), and add z_leak.py.
    _git(repo, "checkout", "feat")
    _git(repo, "merge", "--no-commit", "--no-ff", "origin/main")
    big_lines_edited = [f'BIG_TOK = "{_MERGE_VENDOR_TOK_1}"', *big_lines[1:]]
    (repo / "a_big.txt").write_text("\n".join(big_lines_edited) + "\n", encoding="utf-8")
    (repo / "z_leak.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(repo, "add", "a_big.txt", "z_leak.py")

    # 1. Chunk p_diff truncates (> 4096 bytes) while head_diff is tiny: per-file
    #    fallback must isolate z_leak.py and block at z_leak.py:1.
    real_run_git = git_secrets_mod._run_git
    per_file_calls: list[list[str]] = []

    def _spy_per_file(args: Any, **kwargs: Any) -> bytes | None:
        if (
            len(args) >= 2
            and args[0] == "diff"
            and "--unified=0" in args
            and ":(top,literal)z_leak.py" in args
            and ":(top,literal)a_big.txt" not in args
        ):
            per_file_calls.append(list(args))
        return real_run_git(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "MAX_DIFF_BYTES", 4096)
        mp.setattr(git_secrets_mod, "_run_git", _spy_per_file)
        hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert hit is not None
    assert per_file_calls, "expected multi-file p_diff truncation to trigger per-file fallback"
    assert "z_leak.py:1 (vendor-prefixed-token)" in hit[0]
    assert "upstream_fixture.py" not in hit[0]
    assert _MERGE_VENDOR_TOK_2 not in hit[0]

    # 2. Single-file p_diff truncation fail-safe: remove z_leak.py and inject a
    #    secret into line 1 of a_big.txt (whose single-file p_diff > 4096 bytes).
    _git(repo, "rm", "--cached", "-f", "z_leak.py")
    (repo / "z_leak.py").unlink()
    big_lines_leaky = [f'LEAK = "{_MERGE_VENDOR_TOK_2}"', *big_lines[1:]]
    (repo / "a_big.txt").write_text("\n".join(big_lines_leaky) + "\n", encoding="utf-8")
    _git(repo, "add", "a_big.txt")
    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "MAX_DIFF_BYTES", 4096)
        single_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert single_hit is not None
    assert "a_big.txt:1 (vendor-prefixed-token)" in single_hit[0]
    assert "upstream_fixture.py" not in single_hit[0]

    # 3. m2: chunk head_diff returning None must fail safe to full HEAD scan
    #    rather than silently skipping the chunk.
    _git(repo, "checkout", "HEAD", "--", "a_big.txt")
    (repo / "z_leak.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(repo, "add", "z_leak.py")

    def _fail_chunk_head_diff(args: Any, **kwargs: Any) -> bytes | None:
        if (
            len(args) >= 7
            and args[:6]
            == ["diff", "--cached", "--unified=0", "--no-color", "--no-ext-diff", "--no-renames"]
            and args[6] == "--"
        ):
            return None
        return real_run_git(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "_run_git", _fail_chunk_head_diff)
        m2_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert m2_hit is not None
    assert "z_leak.py:1 (vendor-prefixed-token)" in m2_hit[0]

    # 4. Truncated --name-status vs remote parent (> 120 bytes due to feat_padding
    #    files) must return False and fall back cleanly to full HEAD filename scan.
    _git(repo, "rm", "--cached", "-f", "z_leak.py")
    (repo / "z_leak.py").unlink()
    (repo / ".env").write_text("PLAIN=1\n", encoding="utf-8")
    _git(repo, "add", ".env")
    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "MAX_DIFF_BYTES", 120)
        ns_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert ns_hit is not None
    assert "- .env (secret-file)" in ns_hit[0]


def test_remote_merge_typechange_symlink_to_regular_file_blocks(tmp_path: Path) -> None:
    """B2 regression: replacing a tracked symlink (``link.py`` or ``.env``) with a
    regular file during a remote merge (status ``T``) must still block."""
    _, repo = _init_repo_with_remote(tmp_path)

    # Seed symlinks tracked in base commit (present in both HEAD and origin/main)
    # so replacing them yields status ``T`` against both HEAD and remote parent.
    (repo / "safe.py").write_text("SAFE = True\n", encoding="utf-8")
    (repo / "env.example").write_text("EXAMPLE=1\n", encoding="utf-8")
    os.symlink("safe.py", repo / "link.py")
    os.symlink("env.example", repo / ".env")
    _git(repo, "add", "safe.py", "env.example", "link.py", ".env")
    _git(repo, "commit", "-m", "chore: seed tracked symlinks")
    _git(repo, "push", "origin", "main")

    _git(repo, "checkout", "-b", "feat")
    (repo / "feat.py").write_text("ok = True\n", encoding="utf-8")
    _git(repo, "add", "feat.py")
    _git(repo, "commit", "-m", "feat: diverge")

    _git(repo, "checkout", "main")
    (repo / "upstream_fixture.py").write_text(f'UP = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    os.symlink("safe.py", repo / "upstream_link.py")
    _git(repo, "add", "upstream_fixture.py", "upstream_link.py")
    _git(repo, "commit", "-m", "main: upstream fixture and symlink")
    _git(repo, "push", "origin", "main")

    _git(repo, "checkout", "feat")
    _git(repo, "merge", "--no-commit", "--no-ff", "origin/main")
    assert check_git_secret_leak('git commit -m "merge"', cwd=str(repo)) is None

    # 1. Replace tracked symlink link.py with a regular file containing a secret.
    (repo / "link.py").unlink()
    (repo / "link.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(repo, "add", "link.py")
    code_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert code_hit is not None
    assert "link.py:1 (vendor-prefixed-token)" in code_hit[0]
    assert "upstream_fixture.py" not in code_hit[0]
    assert _MERGE_VENDOR_TOK_2 not in code_hit[0]
    _git(repo, "checkout", "HEAD", "--", "link.py")

    # 2. Replace upstream-only tracked symlink upstream_link.py with regular leaky file.
    (repo / "upstream_link.py").unlink()
    (repo / "upstream_link.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(repo, "add", "upstream_link.py")
    up_link_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert up_link_hit is not None
    assert "upstream_link.py:1 (vendor-prefixed-token)" in up_link_hit[0]
    assert "upstream_fixture.py" not in up_link_hit[0]
    _git(repo, "checkout", "origin/main", "--", "upstream_link.py")

    # 3. Replace tracked symlink .env with a regular file (secret-file typechange).
    (repo / ".env").unlink()
    (repo / ".env").write_text("PLAIN_KEY=1\n", encoding="utf-8")
    _git(repo, "add", ".env")
    env_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert env_hit is not None
    assert "- .env (secret-file)" in env_hit[0]


def test_merge_head_non_commit_sha_is_rejected_fail_closed(tmp_path: Path) -> None:
    """M2 regression: writing a non-commit object SHA (tree or blob) into
    ``.git/MERGE_HEAD`` must fail closed and still block staged secrets."""
    _, repo = _init_repo_with_remote(tmp_path)

    (repo / "leak.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    _git(repo, "add", "leak.py")
    tree_sha = _git(repo, "write-tree").stdout.strip()
    blob_sha = _git(repo, "hash-object", "leak.py").stdout.strip()

    actions = _extract_git_actions('git commit -m "merge"', str(repo), None)
    assert len(actions) == 1
    action = actions[0]

    for non_commit_sha in (tree_sha, blob_sha):
        (repo / ".git" / "MERGE_HEAD").write_text(f"{non_commit_sha}\n", encoding="utf-8")
        assert _read_remote_merge_parents(action, str(repo), None) == []
        hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
        assert hit is not None
        assert "leak.py:1 (vendor-prefixed-token)" in hit[0]
        assert _MERGE_VENDOR_TOK_1 not in hit[0]


def test_remote_merge_with_diff_noprefix_true_parses_paths(tmp_path: Path) -> None:
    """m3 regression: ``diff.noprefix=true`` must not break path parsing in
    remote-merge diffs or ordinary secret-leak scans."""
    _, repo = _init_repo_with_remote(tmp_path)
    _git(repo, "config", "diff.noprefix", "true")
    _git(repo, "config", "diff.mnemonicPrefix", "true")
    _git(repo, "config", "diff.relative", "true")

    _git(repo, "checkout", "-b", "feat")
    (repo / "feat.py").write_text("ok = True\n", encoding="utf-8")
    _git(repo, "add", "feat.py")
    _git(repo, "commit", "-m", "feat: clean")

    _git(repo, "checkout", "main")
    (repo / "upstream_fixture.py").write_text(f'UP = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    _git(repo, "add", "upstream_fixture.py")
    _git(repo, "commit", "-m", "main: upstream fixture")
    _git(repo, "push", "origin", "main")

    _git(repo, "checkout", "feat")
    _git(repo, "merge", "--no-commit", "--no-ff", "origin/main")
    assert check_git_secret_leak('git commit -m "merge"', cwd=str(repo)) is None

    (repo / "b").mkdir()
    (repo / "b" / "leak.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(repo, "add", "b/leak.py")
    hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert hit is not None
    assert "b/leak.py:1 (vendor-prefixed-token)" in hit[0]
    assert "upstream_fixture.py" not in hit[0]


def test_remote_reachability_tiers_origin_head_remote_tip_non_tip_and_local_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all three remote-reachability tiers (``origin/HEAD`` ancestor,
    non-default remote branch tip, and non-tip ancestor of a non-default remote
    branch) accept remote parents while rejecting unpushed local branches."""
    _, repo = _init_repo_with_remote(tmp_path / "primary")

    # Create a second remote ``upstream`` with branch ``other`` containing two
    # commits (older non-tip + tip), neither reachable from ``origin/HEAD``.
    upstream_bare = tmp_path / "upstream.git"
    upstream_bare.mkdir(parents=True)
    _git(upstream_bare, "init", "--bare", "-b", "main")
    _git(repo, "remote", "add", "upstream", str(upstream_bare))

    _git(repo, "checkout", "-b", "other")
    (repo / "older_fixture.py").write_text(f'OLD = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    _git(repo, "add", "older_fixture.py")
    _git(repo, "commit", "-m", "other: older fixture")
    older_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()

    (repo / "tip_fixture.py").write_text(f'TIP = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(repo, "add", "tip_fixture.py")
    _git(repo, "commit", "-m", "other: tip fixture")
    tip_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "push", "upstream", "other")

    # Advance origin/main for Tier 1 testing.
    _git(repo, "checkout", "main")
    (repo / "origin_fixture.py").write_text(f'ORIG = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    _git(repo, "add", "origin_fixture.py")
    _git(repo, "commit", "-m", "main: origin fixture")
    _git(repo, "push", "origin", "main")
    origin_head_sha = _git(repo, "rev-parse", "origin/main").stdout.strip()
    _git(repo, "remote", "set-head", "origin", "main")

    # Unpushed local branch.
    _git(repo, "checkout", "-b", "local-only", "HEAD~1")
    (repo / "local_leak.py").write_text(f'LOC = "{_MERGE_VENDOR_TOK_2}"\n', encoding="utf-8")
    _git(repo, "add", "local_leak.py")
    _git(repo, "commit", "-m", "local: unpushed leak")

    # Diverged feature branch.
    _git(repo, "checkout", "-b", "feat", "main~1")
    (repo / "feat.py").write_text("ok = True\n", encoding="utf-8")
    _git(repo, "add", "feat.py")
    _git(repo, "commit", "-m", "feat: diverge")

    actions = _extract_git_actions('git commit -m "merge"', str(repo), None)
    assert len(actions) == 1
    action = actions[0]
    real_run_git = git_secrets_mod._run_git

    # Tier 1: origin/HEAD ancestor resolves without for-each-ref or rev-list.
    _git(repo, "merge", "--no-commit", "--no-ff", "origin/main")
    tier1_cmds: list[str] = []

    def _spy_tier1(args: Any, **kwargs: Any) -> bytes | None:
        if args:
            tier1_cmds.append(str(args[0]))
        return real_run_git(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "_run_git", _spy_tier1)
        assert _read_remote_merge_parents(action, str(repo), None) == [origin_head_sha]
    assert "for-each-ref" not in tier1_cmds
    assert "rev-list" not in tier1_cmds
    assert check_git_secret_leak('git commit -m "merge"', cwd=str(repo)) is None
    _git(repo, "merge", "--abort")

    # Tier 2: non-default remote tip (upstream/other) resolves via for-each-ref
    # without needing rev-list.
    _git(repo, "merge", "--no-commit", "--no-ff", "upstream/other")
    tier2_cmds: list[str] = []

    def _spy_tier2(args: Any, **kwargs: Any) -> bytes | None:
        if args:
            tier2_cmds.append(str(args[0]))
        return real_run_git(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "_run_git", _spy_tier2)
        assert _read_remote_merge_parents(action, str(repo), None) == [tip_sha]
    assert "for-each-ref" in tier2_cmds
    assert "rev-list" not in tier2_cmds
    assert check_git_secret_leak('git commit -m "merge"', cwd=str(repo)) is None
    _git(repo, "merge", "--abort")

    # Tier 3: non-tip ancestor of non-default remote branch (upstream/other~1)
    # resolves via rev-list fallback.
    _git(repo, "merge", "--no-commit", "--no-ff", older_sha)
    tier3_cmds: list[str] = []

    def _spy_tier3(args: Any, **kwargs: Any) -> bytes | None:
        if args:
            tier3_cmds.append(str(args[0]))
        return real_run_git(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "_run_git", _spy_tier3)
        assert _read_remote_merge_parents(action, str(repo), None) == [older_sha]
    assert "rev-list" in tier3_cmds
    assert check_git_secret_leak('git commit -m "merge"', cwd=str(repo)) is None
    _git(repo, "merge", "--abort")

    # Negative control: unpushed local branch is rejected across all three tiers.
    _git(repo, "merge", "--no-commit", "--no-ff", "local-only")
    assert _read_remote_merge_parents(action, str(repo), None) == []
    local_hit = check_git_secret_leak('git commit -m "merge"', cwd=str(repo))
    assert local_hit is not None
    assert "local_leak.py:1 (vendor-prefixed-token)" in local_hit[0]


def test_a_folder_git_would_not_accept_does_not_hide_an_open_merge(tmp_path: Path) -> None:
    """Which repository a commit belongs to, and whether its merge is open, is git's answer.

    A ``.git`` holding only ``HEAD`` is not a repository, so git keeps climbing. A
    shortcut that stopped there read "no merge open" and fell back to scanning the
    whole diff, which is cut at ``MAX_DIFF_BYTES``. The merge brings in more than that
    ahead of the token, so the token went unseen.
    """
    _, repo = _init_repo_with_remote(tmp_path)
    _git(repo, "checkout", "-b", "feat")
    (repo / "feat.py").write_text("FEATURE = True\n", encoding="utf-8")
    _git(repo, "add", "feat.py")
    _git(repo, "commit", "-m", "feat: diverge")
    _git(repo, "checkout", "main")
    line = "x" * 99 + "\n"
    bulk = line * (git_secrets_mod.MAX_DIFF_BYTES // len(line) + 100)
    (repo / "a_bulk.txt").write_text(bulk, encoding="utf-8")
    _git(repo, "add", "a_bulk.txt")
    _git(repo, "commit", "-m", "main: bulk data")
    _git(repo, "push", "origin", "main")
    _git(repo, "checkout", "feat")
    _git(repo, "merge", "--no-commit", "--no-ff", "origin/main")
    (repo / "z_own.py").write_text(f'TOK = "{_MERGE_VENDOR_TOK_1}"\n', encoding="utf-8")
    _git(repo, "add", "z_own.py")
    sub = repo / "sub"
    (sub / ".git").mkdir(parents=True)
    (sub / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    for folder in (repo, sub):
        hit = check_git_secret_leak('git commit -m "merge"', cwd=str(folder))
        assert hit is not None, folder
        assert "z_own.py:1 (vendor-prefixed-token)" in hit[0]


# -- a commit or push written inside another shell --------------------------------------

_BODY = "<<'E'\n{0}\nE\n"
#: How a command can be handed to a shell; ``{0}`` holds no single quote.
_SHELLS = {
    "bash -c": "bash -c '{0}'",
    "sh -ec": "sh -ec '{0}'",
    "bash heredoc": "bash " + _BODY,
    "bash heredoc, delimiter not quoted": "bash <<E\n{0}\nE\n",
    "sh heredoc": "sh " + _BODY,
    "bash -s heredoc": "bash -s " + _BODY,
    "bash here-string": "bash <<< '{0}'",
    "echo pipe": "echo '{0}' | bash",
    "printf pipe": "printf '{0}' | sh",
    "cat heredoc pipe": "cat <<'E' | bash\n{0}\nE\n",
    "bash -c of a heredoc": 'bash -c "$(cat ' + _BODY + ')"',
    "eval": "(eval '{0}')",
    "eval of a heredoc": '(eval "$(cat ' + _BODY + ')")',
    "source": "(source <(echo '{0}'))",
    "subshell": "({0}) 2>&1",
    "output kept": "out=$({0})",
    "output kept, piped": "out=$(echo '{0}' | bash)",
    "pipe into a group": "echo '{0}' | (cd . && bash)",
    "heredoc into a group": "(cd . && bash) " + _BODY,
    "env": "env A=1 bash -c '{0}'",
    "cmd": "cmd //c '{0}'",
    "echo into cmd": "echo '{0}' | cmd",
    "cmd heredoc": "cmd " + _BODY,
    "powershell": "powershell -c '{0}'",
    "pwsh": "pwsh -Command '{0}'",
    "powershell heredoc": "powershell -Command - " + _BODY,
    "heredoc in bash -c": "bash -c 'bash <<E\n{0}\nE\n'",
    "bash -c in a heredoc": "bash <<'E'\nbash -c '{0}'\nE\n",
    "eval in a pipe": "echo 'eval \"{0}\"' | bash",
}
_EACH_SHELL = pytest.mark.parametrize("shell", _SHELLS.values(), ids=_SHELLS)


def _then(first: str, second: str) -> str:
    """``first && second``, or on a new line where a heredoc has to end first."""
    return first + ("" if first.endswith("\n") else " && ") + second


@pytest.fixture(scope="module")
def leaky(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``staged``, ``unstaged`` and ``unpushed``: a secret file at each step to the remote."""
    root = tmp_path_factory.mktemp("leaky")
    for name in ("staged", "unstaged", "unpushed"):
        repo = _init_push_repo(root, name)
        (repo / "sub").mkdir()
        (repo / "sub" / ".env").write_text("NAME=demo\n", encoding="utf-8")
        if name != "unstaged":
            _git(repo, "add", "sub/.env")
        if name == "unpushed":
            _git(repo, "commit", "-m", "chore: settings")
    return root


def _refused(command: str, cwd: Path) -> bool:
    hit = check_git_secret_leak(command, cwd=str(cwd))
    assert hit is None or ".env" in hit[0]
    return hit is not None


def _read(command: str, cwd: Path) -> list[git_secrets_mod._GitAction]:
    """What the first reading finds: the second only adds places, never takes one away."""
    found = _read_git_actions(command, str(cwd), None, _Earlier(str(cwd)))
    assert _extract_git_actions(command, str(cwd), None)[: len(found)] == found
    return found


@_EACH_SHELL
def test_a_commit_or_push_in_another_shell_is_scanned(leaky: Path, shell: str) -> None:
    for repo, git in (("staged", "commit -m x"), ("unpushed", "push origin main")):
        assert _refused(shell.format(f"git {git}"), leaky / repo)
        for plain in (f"git {git}", f"git -C {repo} {git}", f"cd {repo} && git {git}"):
            assert _read(shell.format(plain), leaky) == _read(plain, leaky) != []


@_EACH_SHELL
def test_what_one_shell_stages_another_commits(leaky: Path, shell: str) -> None:
    repo, add, commit = leaky / "unstaged", "git add .", "git commit -m x"
    assert _refused(_then(shell.format(add), shell.format(commit)), repo)
    plain = _read(f"{add} && {commit}", repo)
    assert plain[0].staged_by_earlier_add_dot
    assert _read(shell.format(f"{add} && {commit}"), repo) == plain
    assert _read(_then(shell.format(add), commit), repo) == plain
    assert _read(f"{add} && " + shell.format(commit), repo) == plain
    # The commit names the file from where it stands itself.
    inside = shell.format("cd sub && git add .env")
    (above,) = _read(_then(inside, commit), repo)
    assert (above.repo_dir, above.staged_by_earlier_add_paths) == (
        str(repo),
        (str(repo / "sub" / ".env"),),
    )
    # What went into this index is not in another repository's.
    (other,) = _read(_then(inside, "git -C ../staged commit -m x"), repo)
    assert other.staged_by_earlier_add_paths == ()


@pytest.mark.parametrize("name", ["bash -c", "bash heredoc", "echo pipe", "eval", "cmd"])
def test_two_shells_that_enter_the_same_folder(leaky: Path, name: str) -> None:
    add, commit = "cd sub && git add .env", "cd sub && git commit -m x"
    shell = _SHELLS[name]
    assert _refused(_then(shell.format(add), shell.format(commit)), leaky / "unstaged")
    assert _refused(_then(shell.format(add), commit), leaky / "unstaged")


@pytest.mark.parametrize(
    "command",
    [
        "echo 'git commit -m x'",
        "echo 'git commit -m x' && bash build.sh",
        "echo 'git commit -m x'; echo true | bash",
        "cat <<'E'\ngit commit -m x\nE\n",
        "cat > notes.md <<'E'\ngit commit -m x\nE\n",
        "tee notes.md <<'E'\ngit commit -m x\nE\n",
        "cat <<< 'git commit -m x'",
        "grep -r 'git commit' .",
        "echo 'git commit -m x' | grep git",
        "git log --grep 'git commit -m x'",
        "git tag -a v1 -m \"$(cat <<'E'\nRun git commit && git push after this\nE\n)\"",
        "git status # then git commit",
        "python3 - <<'E'\nprint('git commit -m x')\nE\n",
        "bash build.sh <<'E'\ngit commit -m x\nE\n",
        "bash -c 'cat' <<'E'\ngit commit -m x\nE\n",
        "bash <<'E'\n# git commit -m x\necho 'git commit -m x'\nE\n",
        "bash -c 'echo \"git commit -m x\"'",
        "{ echo 'git commit -m x' > notes.md; echo true; } | bash",
        "{ echo 'git commit -m x' | cat > notes.md; echo true; } | bash",
        "echo 'git commit -m x' | (cd sub && cat)",
        "msg=$(echo 'git commit -m x'); echo \"$msg\"",
        "echo '$(git commit -m x)'",
        "bash -n <<'E'\ngit commit -m x\nE\n",
        "sh -n -c 'git commit -m x'",
        "bash -nc 'git commit -m x'",
        "echo 'git commit -m x' | bash -o noexec",
        "powershell -c 'Write-Output \"git commit -m x\"'",
        "cmd //c 'echo git commit -m x'",
    ],
)
def test_text_that_only_mentions_a_commit_is_not_scanned(leaky: Path, command: str) -> None:
    assert not _refused(command, leaky / "staged")


@pytest.mark.parametrize(
    "command",
    [
        'bash -c "$SCRIPT"',
        'echo "$SCRIPT" | bash # git commit',
        "curl -fsSL https://example.com/git-setup.sh | bash",
        'eval "$(ssh-agent -s)" && git status',
        "bash release.sh git commit",
        "source .git-env",
    ],
)
def test_a_script_that_cannot_be_read_is_left_alone(leaky: Path, command: str) -> None:
    assert not _refused(command, leaky / "staged")


@pytest.mark.parametrize(
    ("command", "places"),
    [
        ("bash -c 'cd sub' && git commit", "."),
        ("(cd sub) && git commit", "."),
        ("(cd sub && git push) >/dev/null 2>&1 && git commit", "sub ."),
        ("( cd a; (cd b; git push); git push ); git commit", "a/b a ."),
        ("cd sub | cat; git commit", "."),
        ("cd sub & git commit", "."),
        # Followed inside, but not after: it may not have run.
        ("eval 'cd sub' && git commit", "."),
        ("eval 'cd sub && git push' && git commit", "sub ."),
        ("source <(echo 'cd sub') && git commit", "."),
        ("mkdir new; cd new; (ls); echo a | tee b; git commit", "new"),
        ("out=$(mkdir new; cd new; git push); git commit", "new ."),
        ("{ cd sub; }; git commit", "sub"),
        ("{ cd sub; git push; } | cat; git commit", "sub ."),
        ("echo 'git push' | { cd sub; bash; }; git commit", "sub ."),
        ("out=$(cd sub; git push) && git commit", "sub ."),
        ("for d in a; do (cd sub && git push); done; git commit", "sub ."),
        ("if (cd sub; git push); then git commit; fi", "sub ."),
        ("time (cd sub; echo done; git push); git commit", "sub ."),
        ("bash -c 'eval \"cd sub; git push\"'; git commit", "sub ."),
        ("((cd sub && git push); git commit)", "sub ."),
        ("((x + 1)); (cd sub; git push); git commit", "sub ."),
        ("for ((i=0; i<3; i++)); do (cd sub; git push); done; git commit", "sub ."),
        # A redirect behind the last command, behind the ``)``, or both.
        ("(cd sub && make > /dev/null); git commit", "."),
        ("(cd sub && npm test 2>&1) && git commit", "."),
        ("(cd sub && make >/dev/null 2>&1); git commit", "."),
        ("(cd sub && make >> f); git commit", "."),
        ("(cd sub && make &> f); git commit", "."),
        ("(cd sub && make < f); git commit", "."),
        ("(cd sub && make <<'E'); git commit\nx\nE\n", "."),
        ("(cd sub && make > f) 2>&1 | cat; git commit", "."),
        ("(cd a; (cd b; ls) > f); git push", "."),
        ("(cd a; (cd b; ls > f) > g); git push", "."),
        ("(cd a; (cd b; ls > f) > g; git push); git commit", "a ."),
        ("(cd a; (cd b; git push > f)); git commit", "a/b ."),
        ("{ cd a; (cd b; ls > f); git push; } > g; git commit", "a a"),
        ("if true; then (cd sub; git push > f) fi; git commit", "sub ."),
        ("(cd sub && echo ')' > f); git commit", "."),
        ("(cd sub && echo '> f)'; git push); git commit", "sub ."),
        ("(cd sub && a=(1 2) > f; git push); git commit", "sub ."),
        ("(cd sub; case $x in a) ls > f;; esac; git push); git commit", "sub ."),
        ("(cd sub; case $x in\na)\nls > f;;\nesac; git push); git commit", "sub ."),
        ("(echo 'cd sub'; echo 'git push') | bash; git commit", "sub ."),
        ("printf 'git -C %s push\\n' sub in | bash", "sub in"),
        ("echo -e 'cd sub\\ngit push' | bash", "sub"),
        ("bash -c 'export GIT_DIR=/x HOME=/y'; cd ~; git commit", "/home/me"),
    ],
)
def test_a_cd_lasts_as_long_as_the_shell_that_ran_it(command: str, places: str) -> None:
    actions = _read_git_actions(command, "/work", "/home/me", _Earlier("/work"))
    assert [a.repo_dir for a in actions] == [
        os.path.normpath(os.path.join("/work", place)) for place in places.split()
    ]


@pytest.mark.parametrize(
    ("command", "places"),
    [
        # In the starting folder, whatever a child shell did before.
        ("(cd ../app && make > /dev/null); git add . && git commit", "."),
        ("cd sub | cat; git push", "."),
        ("cd sub && git push", "sub"),
        ("(cd sub && git push)", "sub"),
        # Not if ``sub`` is missing, or the ``cd`` was skipped.
        ("out=$(cd sub; git push)", "sub ."),
        ("cd sub; (cd ..; ls); git push", "sub ."),
        ("cd sub; cd .. | cat; git push", "sub ."),
        ("cd sub; x=$(ls; cd ..; pwd); git push", "sub ."),
        ("(cd sub; git add .) && git commit", ". sub"),
    ],
)
def test_a_guessed_folder_is_scanned_in_both_places(command: str, places: str) -> None:
    actions = _extract_git_actions(command, "/work", "/home/me")
    assert [os.path.relpath(a.repo_dir, "/work") for a in actions] == places.split()


def test_a_folder_that_only_looks_like_a_repository_has_no_index(leaky: Path) -> None:
    """Git keeps climbing past it, so both commands use the repository above."""
    odd = leaky / "unstaged" / "sub" / "odd"
    (odd / ".git").mkdir(parents=True)
    (odd / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    command = "bash -c 'cd sub/odd && git add ../.env' && git commit -m x"
    assert _refused(command, leaky / "unstaged")


@pytest.mark.parametrize("command", ["bash -n +n -c '{0}'", "bash -c '{0}' -n", "bash +n -c '{0}'"])
def test_a_shell_that_does_run_its_script_is_scanned(command: str) -> None:
    assert len(_extract_git_actions(command.format("git push"), "/work", None)) == 1


@pytest.fixture(scope="module")
def env_at_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A repository with an untracked secret file at its root, and a clean ``sub``."""
    repo = _init_push_repo(tmp_path_factory.mktemp("root"), "repo")
    (repo / "sub").mkdir()
    (repo / "sub" / "a.txt").write_text("a\n", encoding="utf-8")
    (repo / ".env").write_text("NAME=demo\n", encoding="utf-8")
    return repo


@pytest.mark.parametrize(
    "script",
    [
        "git add -A && git commit -m x",
        "git add -A . && git commit -m x",
        "cd sub && git add -A .. && cd .. && git commit -m x",
        "cd sub\ncd -\ngit add -A .\ngit commit -m x",
        'cd sub\ncd "$OLDPWD"\ngit add -A .\ngit commit -m x',
        "pushd sub\npopd\ngit add -A .\ngit commit -m x",
        "(cd sub; cd -; git add -A .)\ngit commit -m x",
        'if [ -n "$NOPE" ]; then cd sub; fi\ngit add -A .\ngit commit -m x',
        "build() { cd sub; make; }\ngit add -A .\ngit commit -m x",
        "git add -A :/ && git commit -m x",
        'git add -A "$DIR" && git commit -m x',
    ],
)
def test_add_all_with_a_path_counts_as_the_whole_repository(env_at_root: Path, script: str) -> None:
    """The path is no proof: after such a ``cd`` it names a folder the scan has wrong."""
    assert _refused(script, env_at_root)
    assert _refused(f"bash <<'E'\n{script}\nE\n", env_at_root)


@pytest.fixture(scope="module")
def env_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """A folder with a secret file at its root, by how far git has it."""
    folders = {"no repository": tmp_path_factory.mktemp("none") / "repo"}
    for name in ("loose", "staged", "unpushed"):
        folders[name] = _init_push_repo(tmp_path_factory.mktemp(name), "repo")
    for name, folder in folders.items():
        (folder / "sub").mkdir(parents=True)
        (folder / "sub" / "a.txt").write_text("a\n", encoding="utf-8")
        (folder / ".env").write_text("NAME=demo\n", encoding="utf-8")
        if name in ("staged", "unpushed"):
            _git(folder, "add", "-f", ".env")
    _git(folders["unpushed"], "commit", "-m", "x")
    for name in ("no repository", "staged"):
        (folders[name] / "sub" / ".env").write_text("NAME=demo\n", encoding="utf-8")
    return folders


_ADD_SUB = "git add -A sub\ngit commit -m x"
_ADD_SRC = "git add -A src && git commit -m x"


@pytest.mark.parametrize("shell", ["{0}", "bash <<'E'\n{0}\nE\n"])
@pytest.mark.parametrize(
    ("layout", "script"),
    [
        ("staged", f"f() {{\ncd ..\ngit init -q\ncd -\n{_ADD_SUB}\n}}\nf"),
        ("staged", f'f() {{\ncd sub\ngit init -q .\ncd "$OLDPWD"\n{_ADD_SUB}\n}}\nf'),
        ("staged", f'O=$PWD\ncd "$O/sub"\ngit init -q\ncd ..\n{_ADD_SRC}'),
        ("staged", f'f() {{\ncd ..\ngit init -q .\ncd "$O"\n{_ADD_SRC}\n}}\nf'),
        ("staged", f'(cd "$O/sub"\ntrue\ncd ..\n{_ADD_SRC})'),
        ("staged", f"(cd ..\ngit init -q .)\n{_ADD_SRC}"),
        ("staged", f"(cd ..\ngit init -q .\ncd -\n{_ADD_SRC})"),
        # A ``cd`` that fails or is skipped, where the lines after it still run.
        ("staged", "out=$(cd none; git init; git add -A; git commit -m init)"),
        ("no repository", "out=$(cd none; git init; git add -A; git commit -m init)"),
        ("staged", "eval 'cd none'; git commit -m x"),
        ("staged", "[ -n \"$NOPE\" ] && eval 'cd sub'\ngit add .\ngit commit -m x"),
        ("staged", "(cd none; (cd ..; ls); git add .; git commit -m x)"),
        ("staged", "out=$(pushd .. >/dev/null; popd >/dev/null; git commit -m x)"),
        ("loose", "out=$(cd sub; cd - >/dev/null; git add .; git commit -m x)"),
        ("loose", '[ -n "$NOPE" ] && cd sub; (cd ..; ls); git add .; git commit -m x'),
        ("loose", 'if [ -n "$NOPE" ]; then cd sub; cd .. | cat; fi; git add . && git commit -m x'),
        # A new repository above this one is not the one the commit goes to.
        ("staged", "bash -c 'cd ..; git init -q'; git add src; git commit -m x"),
        ("staged", "out=$(git -C .. init -q; git add src; git commit -m x)"),
        ("unpushed", "bash -c 'cd ..; git init -q'; git push origin main"),
        ("no repository", f'if [ -n "$tmp" ]; then\ncd ..\ngit init -q\ncd "$O"\n{_ADD_SUB}\nfi'),
        ("no repository", f'f() {{\ncd ..\ngit init -q\ncd "$O"\n{_ADD_SUB}\n}}\nf'),
    ],
)
def test_no_commit_with_a_secret_is_lost_to_a_wrong_folder(
    env_files: dict[str, Path], layout: str, script: str, shell: str
) -> None:
    """Real git commits a ``.env`` in each of these, and main refuses them."""
    assert _refused(shell.format(script), env_files[layout])


#: A new repository in a folder the scan cannot name.
_NEW_REPO = 'cd "$tmp"\ngit init -q\ngit commit -q --allow-empty -m seed\n'
_COMMIT_ALL = "git add .\ngit commit -m x"
#: Scripts with a ``cd`` that cannot be read and a ``git init``, whose last commit still
#: takes the files of the folder they start in.
_COMMITS_HERE = {
    "-C with a variable": f'{_NEW_REPO}git -C "$REPO" add .; git -C "$REPO" commit -m x',
    "-C $OLDPWD": f'{_NEW_REPO}git -C "$OLDPWD" add .; git -C "$OLDPWD" commit -m x',
    "--git-dir and --work-tree": _NEW_REPO
    + 'git --git-dir="$O/.git" --work-tree="$O" add -A\n'
    + 'git --git-dir="$O/.git" --work-tree="$O" commit -m x',
    "GIT_DIR": _NEW_REPO
    + 'export GIT_DIR="$O/.git" GIT_WORK_TREE="$O"\ngit add -A\ngit commit -m x',
    "the project itself": f'cd "$PROJECT"; git init; {_COMMIT_ALL}',
    "cd $PWD": f'cd "$PWD"; git init; {_COMMIT_ALL}',
    "cd $(pwd)": f'cd "$(pwd)"; git init; {_COMMIT_ALL}',
    "cd to the top": f'cd "$(git rev-parse --show-toplevel)"; git init; {_COMMIT_ALL}',
    "cd -": f"{_NEW_REPO}cd -\n{_COMMIT_ALL}",
    "cd $OLDPWD": f'{_NEW_REPO}cd "$OLDPWD"\n{_COMMIT_ALL}',
    "popd": f"{_NEW_REPO.replace('cd', 'pushd')}popd\n{_COMMIT_ALL}",
    "subshell": f"({_NEW_REPO})\n{_COMMIT_ALL}",
    "loop": f'for d in "$tmp" .; do cd "$d"; git init; {_COMMIT_ALL}; done',
    "function": f"setup() {{\n{_NEW_REPO}}}\n{_COMMIT_ALL}",
    "if": f'if [ -n "$tmp" ]; then\n{_NEW_REPO}fi\n{_COMMIT_ALL}',
    "after &&": f'[ -d "$tmp" ] && cd "$tmp" && git init\n{_COMMIT_ALL}',
    "git init with a name": f'git init "$tmp"\n{_COMMIT_ALL}',
}


@pytest.mark.parametrize("script", _COMMITS_HERE.values(), ids=_COMMITS_HERE)
def test_a_new_repository_elsewhere_excuses_no_commit(env_at_root: Path, script: str) -> None:
    assert _refused(script, env_at_root)
    assert _refused(f"bash <<'E'\n{script}\nE\n", env_at_root)


@pytest.mark.parametrize("cd", ['cd "$PROJECT"', 'cd "$PWD"', 'cd "$(pwd)"', "true"])
@pytest.mark.parametrize("shell", ["{0}", "bash <<'E'\n{0}\nE\n"])
def test_the_first_commit_of_a_project_is_scanned(tmp_path: Path, shell: str, cd: str) -> None:
    (tmp_path / ".env").write_text("NAME=demo\n", encoding="utf-8")
    assert _refused(shell.format(f"{cd}; git init; {_COMMIT_ALL}"), tmp_path)


@pytest.mark.parametrize("shell", ["{0}", "({0})", "bash <<'E'\n{0}\nE\n", "bash -c '{0}'"])
def test_a_throwaway_repository_does_not_answer_for_this_one(
    env_at_root: Path, tmp_path: Path, shell: str
) -> None:
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    named = f"cd {tmp_path} && git init -q && git add . && git commit -m x"
    assert not _refused(shell.format(named), env_at_root)
    # One the scan cannot name is read as this folder, which holds no secret here.
    assert not _refused(shell.format(_NEW_REPO + _COMMIT_ALL), env_at_root / "sub")


@pytest.mark.parametrize("escape", ["\\UFFFFFFFF", "\\U00110000", "\\U7fffffff", "\\ud800"])
def test_an_escape_that_is_no_character_hides_nothing(leaky: Path, escape: str) -> None:
    for command in (
        "git commit -m $'x{0}'",
        "echo $'{0}'; bash -c 'git commit -m x'",
        "bash <<E\necho $'{0}'\ngit commit -m x\nE\n",
        "echo -e 'git commit -m x{0}' | bash",
        "printf 'git commit -m x{0}' | sh",
        "(cd $'sub{0}'; ls); git commit -m x",
        "out=$(echo $'{0}'); git commit -m x",
    ):
        assert _refused(command.format(escape), leaky / "staged"), command


def test_nesting_is_followed_to_a_fixed_depth() -> None:
    def nested(levels: int) -> str:
        command = "git push"
        for _ in range(levels):
            command = f"bash -c {shlex.quote(command)}"
        return command

    found = [len(_extract_git_actions(nested(levels), "/work", None)) for levels in range(6)]
    assert found == [1, 1, 1, 1, 0, 0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "repo"),
    [
        ("bash <<'E'\ngit commit -m x\nE\n", "staged"),
        ("echo 'git commit -m x' | bash", "staged"),
        ("bash -c 'git add .' && bash -c 'git commit -m x'", "unstaged"),
        ("out=$(git push origin main)", "unpushed"),
    ],
)
async def test_a_nested_commit_is_refused_before_it_runs(
    leaky: Path, command: str, repo: str
) -> None:
    context = CallContext(cwd=str(leaky / repo), env=dict(os.environ), scratchpad=None)
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        context,
        judge=None,
        settings=GuardSettings(enabled=False, rules_dirs=()),
    )
    assert outcome is not None and outcome.blocked
    assert outcome.rule == PRE_PUSH_SECRET_LEAK_RULE
    assert "sub/.env" in outcome.text


@_EACH_SHELL
def test_nested_commands_reach_the_repository_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell: str
) -> None:
    fake = wh.install(monkeypatch, tmp_path)
    work = wh.HOME + "\\work"
    for name in ("repo", "other"):
        folder = Path(fake.disk(work)) / name
        folder.mkdir()
        wh.make_repository("plain", folder / ".git", "")

    def read(command: str, cwd: str) -> list[tuple[str, str, bool]]:
        start = git_secrets_mod.hostpath.settled(cwd)
        found = _read_git_actions(command, start, None, _Earlier(start))
        # In the starting folder there is no second place to scan.
        places = [a.repo_dir for a in _extract_git_actions(command, start, None)]
        assert places[: len(found)] == [a.repo_dir for a in found]
        assert len(places) == len(found) or set(places) != {start}
        return [(a.op, a.repo_dir, a.staged_by_earlier_add_dot) for a in found]

    repo = "/c/Users/me/work/repo"
    assert read(shell.format("git commit -m x"), work + "\\repo") == [("commit", repo, False)]
    assert read(shell.format("cd repo && git push"), work) == [("push", repo, False)]
    assert read(shell.format("git -C C:/Users/me/work/repo push"), work) == [("push", repo, False)]
    add, commit = shell.format("git add ."), shell.format("git commit -m x")
    assert read(_then(add, commit), work + "\\repo") == [("commit", repo, True)]
    elsewhere = shell.format("cd other && git add .")
    assert read(_then(elsewhere, shell.format("cd repo && git commit -m x")), work) == [
        ("commit", repo, False)
    ]


def test_timed_out_staged_names_without_git_add_is_busy_hold_not_silent_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timed-out staged listing must never let a plain ``git commit`` pass unscanned."""
    repo = _init_repo(tmp_path / "repo")
    (repo / "leak.py").write_text(
        'wandb_api_key = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"\n', encoding="utf-8"
    )
    _git(repo, "add", "leak.py")  # staged before the command; no `git add` in it

    real = git_secrets_mod._run_git
    timed_out_calls = 0

    def slow(args: Any, **kwargs: Any) -> bytes | None:
        nonlocal timed_out_calls
        if list(args) == ["diff", "--cached", "--name-only", "--diff-filter=ACMRT"]:
            timed_out_calls += 1
            timed_out = kwargs.get("timed_out")
            if timed_out is not None:
                timed_out.append(True)
            return None
        return real(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "_run_git", slow)
        refused = check_git_secret_leak("git commit -m x", cwd=str(repo))

    assert refused is not None, "a timed-out staged listing must not pass unscanned"
    assert "(busy hold)" in refused[0] and "timed out" in refused[0]
    assert timed_out_calls == 2  # retried once before refusing


@pytest.mark.parametrize(
    "read_args",
    [
        ["diff", "--cached", "--name-only", "--diff-filter=ACMRT"],
        ["diff", "--cached", "--unified=0", "--no-color", "--no-ext-diff"],
        ["ls-files", "-z", "--"],
        ["diff", "HEAD", "--unified=0", "--no-color", "--no-ext-diff", "--"],
    ],
    ids=["staged-names", "staged-diff", "tracked-ls-files", "commit-path-diff"],
)
def test_timed_out_commit_scan_read_retries_once_then_busy_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_args: list[str]
) -> None:
    """A slow scan read must not fall back to a whole-file scan or skip the change."""
    repo = _init_repo(tmp_path / "repo")
    fixture = repo / "fixture.py"
    old_fixture = 'wandb_api_key = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"\n'
    fixture.write_text(old_fixture, encoding="utf-8")
    _git(repo, "add", "fixture.py")
    _git(repo, "commit", "-q", "-m", "old fixture")
    # Only a non-secret line changes; the old fixture line stays unchanged in history.
    fixture.write_text(old_fixture + "new = 1\n", encoding="utf-8")

    real = git_secrets_mod._run_git
    timed_out_calls: list[list[str]] = []

    def slow(args: Any, **kwargs: Any) -> bytes | None:
        if list(args[: len(read_args)]) == read_args:
            timed_out_calls.append(list(args))
            timed_out = kwargs.get("timed_out")
            if timed_out is not None:
                timed_out.append(True)
            return None
        return real(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "_run_git", slow)
        refused = check_git_secret_leak("git add fixture.py && git commit -m x", cwd=str(repo))

    assert refused is not None
    assert "(busy hold)" in refused[0] and "timed out" in refused[0]
    assert "fixture.py:" not in refused[0]  # no unchanged-line whole-file finding
    assert len(timed_out_calls) == 2  # the read is retried once before refusing


def test_timed_out_commit_all_read_is_busy_hold_not_silent_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``git commit -a`` with a timed-out worktree listing must refuse, not skip."""
    repo = _init_repo(tmp_path / "repo")
    (repo / "app.py").write_text("safe = 1\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-q", "-m", "base")
    (repo / "app.py").write_text(
        'safe = 1\nwandb_api_key = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"\n',
        encoding="utf-8",
    )

    real = git_secrets_mod._run_git

    def slow(args: Any, **kwargs: Any) -> bytes | None:
        if args and args[0] == "diff" and "--ignore-submodules=dirty" in args:
            timed_out = kwargs.get("timed_out")
            if timed_out is not None:
                timed_out.append(True)
            return None
        return real(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "_run_git", slow)
        refused = check_git_secret_leak("git commit -a -m x", cwd=str(repo))

    assert refused is not None
    assert "(busy hold)" in refused[0] and "timed out" in refused[0]
    assert "app.py:" not in refused[0]


def test_timed_out_commit_scan_read_retry_succeeds_and_scans_normally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One transient timeout is retried once and the real staged leak is reported."""
    repo = _init_repo(tmp_path / "repo")
    (repo / "leak.py").write_text(
        'header = 1\nwandb_api_key = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"\n',
        encoding="utf-8",
    )
    _git(repo, "add", "leak.py")

    real = git_secrets_mod._run_git
    calls = 0

    def slow_first(args: Any, **kwargs: Any) -> bytes | None:
        nonlocal calls
        if list(args) == ["diff", "--cached", "--name-only", "--diff-filter=ACMRT"]:
            calls += 1
            if calls == 1:
                timed_out = kwargs.get("timed_out")
                if timed_out is not None:
                    timed_out.append(True)
                return None
        return real(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "_run_git", slow_first)
        refused = check_git_secret_leak("git commit -m x", cwd=str(repo))

    assert refused is not None
    assert calls == 2
    assert "leak.py:2" in refused[0]


def test_real_git_error_still_uses_whole_file_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real git error (not a timeout) keeps the whole-file fallback for tracked paths."""
    repo = _init_repo(tmp_path / "repo")
    fixture = repo / "fixture.py"
    old_fixture = 'wandb_api_key = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0"\n'
    fixture.write_text(old_fixture, encoding="utf-8")
    _git(repo, "add", "fixture.py")
    _git(repo, "commit", "-q", "-m", "old fixture")
    fixture.write_text(old_fixture + "new = 1\n", encoding="utf-8")

    real = git_secrets_mod._run_git

    def fail_head_diff(args: Any, **kwargs: Any) -> bytes | None:
        if list(args[:2]) == ["diff", "HEAD"]:
            return None  # a real git error, not a timeout
        return real(args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(git_secrets_mod, "_run_git", fail_head_diff)
        refused = check_git_secret_leak("git add fixture.py && git commit -m x", cwd=str(repo))

    assert refused is not None
    assert "fixture.py:1" in refused[0]
    assert "busy hold" not in refused[0]
