"""The scan before a commit or push reads git's real output on every host.

On Windows it could not read a pipe, took that for "git had nothing to say", and
let every secret through. Unskipped and on a real repository on purpose: a
simulated host cannot show whether the real pipe is readable.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from local_operator.guardrails import git_secrets
from local_operator.guardrails.check import (
    PRE_PUSH_SECRET_LEAK_RULE,
    CallContext,
    GuardOutcome,
    GuardSettings,
    check_tool_call,
)

_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
#: Joined at run time, so the scan does not refuse this file's own commit.
_SECRET = "ghp" + "_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3zA5"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, env={**os.environ, **_ENV}, check=True, timeout=60)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    remote, work = tmp_path / "origin.git", tmp_path / "work dir"
    remote.mkdir()
    _git(remote, "init", "-q", "--bare", "-b", "main")
    _git(tmp_path, "clone", "-q", str(remote), str(work))
    _git(work, "config", "user.email", "dev@example.com")
    _git(work, "config", "user.name", "Dev")
    _git(work, "checkout", "-q", "-B", "main")
    (work / "a.txt").write_text("one\n", encoding="utf-8")
    _git(work, "add", "a.txt")
    _git(work, "commit", "-q", "-m", "first")
    _git(work, "push", "-q", "-u", "origin", "main")
    return work


async def _check(command: str, cwd: Path) -> GuardOutcome | None:
    context = CallContext(cwd=str(cwd), env={**os.environ, **_ENV}, scratchpad=None)
    settings = GuardSettings(enabled=True, rules_dirs=())
    return await check_tool_call(
        "bash", {"command": command}, context, judge=None, settings=settings
    )


def _refused(outcome: GuardOutcome | None) -> str | None:
    """The rule that refused, so a refusal for another reason cannot pass."""
    if outcome is None or not outcome.blocked:
        return None
    assert _SECRET not in outcome.text
    return outcome.rule


@pytest.mark.asyncio
async def test_a_secret_is_caught_before_commit_and_before_push(repo: Path, tmp_path: Path) -> None:
    commits = [
        ('git commit -m "x"', repo),
        (f"cd '{repo}' && git commit -m x", tmp_path),
        (f"git -C '{repo}' commit -m x", tmp_path),
        (f"git -C '{repo.as_posix()}' commit -m x", tmp_path),
    ]
    (repo / "b.py").write_text("name = 'x'\n", encoding="utf-8")
    _git(repo, "add", "b.py")
    assert [_refused(await _check(command, cwd)) for command, cwd in commits] == [None] * 4

    (repo / "b.py").write_text(f"token = '{_SECRET}'\n", encoding="utf-8")
    _git(repo, "add", "b.py")
    assert [_refused(await _check(command, cwd)) for command, cwd in commits] == [
        PRE_PUSH_SECRET_LEAK_RULE
    ] * 4

    # Committed outside Guard's sight, it is still caught on the way out.
    _git(repo, "commit", "-q", "-m", "x")
    pushes = [("git push origin main", repo), (f"git -C '{repo}' push", tmp_path)]
    assert [_refused(await _check(command, cwd)) for command, cwd in pushes] == [
        PRE_PUSH_SECRET_LEAK_RULE
    ] * 2


@pytest.mark.asyncio
async def test_a_secret_is_caught_through_a_native_shell(repo: Path, tmp_path: Path) -> None:
    """``cmd`` and PowerShell start the same ``git``, so the same scan applies."""
    commits = [
        ("cmd //c 'git commit -m x'", repo),
        (f"cmd //c 'cd /d \"{repo}\" && git commit -m x'", tmp_path),
        ("powershell -NoProfile -Command 'git commit -m x'", repo),
        (f"pwsh -c 'Set-Location \"{repo}\"; git commit -m x'", tmp_path),
        ("powershell -c '& git.exe commit -m x'", repo),
    ]
    (repo / "b.py").write_text("name = 'x'\n", encoding="utf-8")
    _git(repo, "add", "b.py")
    assert [_refused(await _check(command, cwd)) for command, cwd in commits] == [None] * 5
    (repo / "b.py").write_text(f"token = '{_SECRET}'\n", encoding="utf-8")
    _git(repo, "add", "b.py")
    assert [_refused(await _check(command, cwd)) for command, cwd in commits] == [
        PRE_PUSH_SECRET_LEAK_RULE
    ] * 5
    _git(repo, "commit", "-q", "-m", "x")
    for command in ("cmd //c 'git push origin main'", "pwsh -c 'git push'"):
        assert _refused(await _check(command, repo)) == PRE_PUSH_SECRET_LEAK_RULE, command


def test_the_reader_keeps_its_cap_and_its_deadline(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (repo / "a.txt").write_text("line\n" * 60_000, encoding="utf-8")
    monkeypatch.setattr(git_secrets, "MAX_DIFF_BYTES", 100_000)
    assert len(git_secrets._run_git(["diff"], cwd=str(repo)) or b"") == 100_000
    assert git_secrets._run_git(["diff"], cwd=str(repo), fail_on_truncation=True) is None
    assert git_secrets._run_git(["no-such-subcommand"], cwd=str(repo)) is None

    # A git that prints nothing and does not end: the call gives up on time.
    alias = f"alias.hang=!'{Path(sys.executable).as_posix()}' -c 'import time; time.sleep(4)'"
    started = time.monotonic()
    assert git_secrets._run_git(["-c", alias, "hang"], cwd=str(repo), timeout=0.5) is None
    assert time.monotonic() - started < 3.5
    # The orphaned child still holds the pipe, so its reader outlives the call.
    for thread in threading.enumerate():
        if thread.name == "guard-git-read":
            thread.join(15)
            assert not thread.is_alive()
