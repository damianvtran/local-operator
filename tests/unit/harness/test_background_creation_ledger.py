"""A background bash command's creations settle with the job, not the tool return."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails import provenance
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.loop import AgentLoop, LoopContext, _PlannedCall
from local_operator.harness.types import LoopConfig, Message, ToolCall, ToolContext
from local_operator.model.configure import build_model_spec
from local_operator.tools.builtin import build_bash_tool

ACTOR = "b0123456789c"


class RaisingSettledJobs(AsyncJobManager):
    """A protocol-valid manager whose optional settlement accessor fails."""

    def settled_event(self, job_id: str) -> asyncio.Event:
        raise RuntimeError("optional settlement capability failed")


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=cwd,
        text=True,
        timeout=60,
    ).strip()


def _env(home: Path) -> dict[str, str]:
    return {
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator"),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }


@pytest.fixture
def home_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    home = tmp_path / "home"
    state = home / ".local-operator"
    (state / "sessions" / ACTOR / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    monkeypatch.setattr(provenance, "_live_cwd_inside", lambda _, **_kw: False)
    monkeypatch.setattr(provenance, "_cwd_entries", lambda *, fresh=False: ())
    monkeypatch.setattr(provenance, "_github_repo", lambda _: "example/background-creation")
    monkeypatch.setattr(provenance, "_gh_prs", lambda *_: [])
    monkeypatch.setattr(provenance, "_gh_open_prs", lambda *_: [])
    monkeypatch.setattr(provenance, "_glab_mrs", lambda *_: [])
    monkeypatch.setattr(provenance, "_glab_open_mrs", lambda *_: [])
    monkeypatch.setattr(provenance, "_running_owners", lambda real, sid: ())
    for key in [k for k in os.environ if k.startswith(("CMUX_", "GIT_", "LOP_"))]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    real_git = provenance._git

    def slow_git(args: Any, cwd: str, *, timeout: float = 120.0) -> str | None:
        return real_git(args, cwd, timeout=max(timeout, 120.0))

    monkeypatch.setattr(provenance, "_git", slow_git)
    repo = home / "local-operator"
    repo.mkdir()
    _git(repo, "init", "-qb", "main")
    (repo / "tracked.txt").write_text("base\n")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-qm", "base")
    return home, repo


async def _run_background(
    repo: Path, jobs: AsyncJobManager, command: str
) -> tuple[Any, list[asyncio.Task[Any]]]:
    async def approve(*_: Any) -> bool:
        return True

    spawned: list[asyncio.Task[Any]] = []

    def spawn(coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        spawned.append(task)
        return task

    ctx = LoopContext(
        messages=[Message.user("Clean up the profiling worktree when it is done")],
        tool_context=ToolContext(
            cwd=str(repo),
            session_id=ACTOR,
            job_label="audit-coder",
            request_approval=approve,
            jobs=jobs,
            spawn_background=spawn,
        ),
    )
    config = LoopConfig(
        model=build_model_spec("anthropic", "claude-sonnet-4-5"),
        convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        stream_fn=lambda *_: None,
    )
    args = {"command": command, "background": True, "timeout": 60}
    call = ToolCall(id="bg-creation", name="bash", arguments=args, raw_arguments=json.dumps(args))
    result = await AgentLoop()._runner_result(
        _PlannedCall(call=call, tool=build_bash_tool(), args=args),
        ctx,
        config,
        None,
        asyncio.Queue(),
    )
    return result, spawned


@pytest.mark.asyncio
async def test_background_creation_is_recorded_after_job_settles(
    home_repo: tuple[Path, Path],
) -> None:
    home, repo = home_repo
    release = repo / "release-creation"
    command = (
        f"while [ ! -e {shlex.quote(str(release))} ]; do sleep 0.05; done; "
        "git worktree add --detach .worktrees/runtime-latency-base HEAD; "
        "printf 'scratch\\n' > .worktrees/runtime-latency-base/scratch.txt"
    )
    jobs = AsyncJobManager()
    try:
        result, spawned = await _run_background(repo, jobs, command)
        assert result.details and result.details.get("backgrounded") is True
        worktree = repo / ".worktrees" / "runtime-latency-base"
        assert not worktree.exists()
        assert provenance.owned_record(str(worktree), ACTOR) is None

        release.touch()
        await asyncio.wait_for(jobs.settled_event(result.details["job_id"]).wait(), timeout=20)
        if spawned:
            await asyncio.wait_for(asyncio.gather(*spawned), timeout=10)

        assert worktree.is_dir()
        record = provenance.owned_record(str(worktree), ACTOR)
        assert record is not None
        verdict = classify_bash(
            "git worktree remove --force .worktrees/runtime-latency-base",
            cwd=str(repo),
            env=_env(home),
            scratchpad=None,
            session_id=ACTOR,
        )
        assert verdict.risk is Risk.LOW, verdict.targets[0].reason
    finally:
        await jobs.dispose()


@pytest.mark.asyncio
async def test_raising_settled_event_does_not_turn_launch_into_tool_error(
    home_repo: tuple[Path, Path],
) -> None:
    _, repo = home_repo
    jobs = RaisingSettledJobs()
    try:
        result, spawned = await _run_background(repo, jobs, "mkdir late-dir; sleep 5")
        assert result.is_error is False, result.content
        assert result.details and result.details.get("backgrounded") is True
        assert not spawned
        await jobs.cancel(result.details["job_id"])
    finally:
        await jobs.dispose()
        await asyncio.sleep(0.3)


@pytest.mark.asyncio
async def test_cancelled_background_job_never_grants_ownership(
    home_repo: tuple[Path, Path],
) -> None:
    _, repo = home_repo
    release = repo / "release-creation"
    command = (
        f"while [ ! -e {shlex.quote(str(release))} ]; do sleep 0.05; done; "
        "git worktree add --detach .worktrees/runtime-latency-base HEAD"
    )
    jobs = AsyncJobManager()
    try:
        result, spawned = await _run_background(repo, jobs, command)
        assert result.details and result.details.get("backgrounded") is True
        await jobs.cancel(result.details["job_id"])
        await asyncio.wait_for(jobs.settled_event(result.details["job_id"]).wait(), timeout=20)
        if spawned:
            await asyncio.wait_for(asyncio.gather(*spawned), timeout=10)
        worktree = repo / ".worktrees" / "runtime-latency-base"
        assert not worktree.exists()
        assert provenance.owned_record(str(worktree), ACTOR) is None
    finally:
        await jobs.dispose()
        await asyncio.sleep(0.3)
