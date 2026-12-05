"""Real isolated tool dispatch, Git effects and the shipped history query."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails import provenance, removals
from local_operator.harness.jobs import AsyncJobManager
from local_operator.harness.loop import AgentLoop, LoopContext, _PlannedCall
from local_operator.harness.types import LoopConfig, Message, ToolCall, ToolContext
from local_operator.model.configure import build_model_spec
from local_operator.tools.builtin import build_bash_tool
from local_operator.tools.eval import build_eval_tool, close_session_kernel

OWNER = "a0123456789b"
ACTOR = "b0123456789c"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    state = tmp_path / "state"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    # A present top-level session directory makes synthetic direct operator
    # rows trusted, just as with an operator-opened transcript.
    (state / "sessions" / ACTOR).mkdir(parents=True)
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-qb", "main")
    git(root, "config", "user.email", "qa@example.invalid")
    git(root, "config", "user.name", "QA")
    (root / "tracked").write_text("base")
    git(root, "add", "tracked")
    git(root, "commit", "-qm", "base")
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(root, "remote", "add", "origin", str(origin))
    git(root, "push", "-q", "origin", "main")
    git(root, "remote", "set-head", "origin", "main")
    # An empty forge result keeps this entirely local; Git's worktree and
    # merged/dirty proofs still run against the real filesystem and origin.
    monkeypatch.setattr(provenance, "_github_repo", lambda _: "example/audit-fixture")
    monkeypatch.setattr(provenance, "_gh_prs", lambda *_: [])
    monkeypatch.setattr(provenance, "_gh_open_prs", lambda *_: [])
    return root


def git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True, timeout=15).strip()


def tree(repo: Path, name: str = "topic", *, owner: str = OWNER) -> Path:
    path = Path(git(repo, "rev-parse", "--show-toplevel")) / ".worktrees" / name
    git(repo, "worktree", "add", "-qb", name, str(path))
    record(path, "worktree", owner=owner)
    return path


def record(path: Path, kind: str = "mkdir", *, owner: str = OWNER) -> None:
    provenance.write_records(
        [(str(path.resolve()), kind)],
        owners=["parent-alias", owner],
        creator=owner,
        command="synthetic marker must not be copied",
    )


class Judge:
    def __init__(self, verdict: str) -> None:
        self.verdict = verdict
        self.calls: list[str] = []

    async def __call__(self, system: str, prompt: str) -> str:
        self.calls.append(prompt)
        return self.verdict


async def run(
    repo: Path,
    text: str,
    *,
    sid: str = ACTOR,
    judge: Any = None,
    name: str = "bash",
    user_text: str = "Inspect disposable QA fixtures",
    jobs: AsyncJobManager | None = None,
    **extra: Any,
) -> Any:
    async def approve(*_: Any) -> bool:
        return True

    ctx = LoopContext(
        messages=[Message.user(user_text)],
        tool_context=ToolContext(
            cwd=str(repo),
            session_id=sid,
            job_label="audit-coder",
            request_approval=approve,
            jobs=jobs,
        ),
    )
    config = LoopConfig(
        model=build_model_spec("anthropic", "claude-sonnet-4-5"),
        guard_judge=judge,
        convert_to_llm=lambda msgs: [m for m in msgs if isinstance(m, Message)],
        stream_fn=lambda *_: None,
    )
    tool = build_bash_tool() if name == "bash" else build_eval_tool()
    args = {"command" if name == "bash" else "code": text, **extra}
    call = ToolCall(id="audit-fixture", name=name, arguments=args, raw_arguments=json.dumps(args))
    return await AgentLoop()._runner_result(
        _PlannedCall(call=call, tool=tool, args=args), ctx, config, None, asyncio.Queue()
    )


@pytest.mark.asyncio
async def test_real_bash_then_cli_foreign_clean_own_finished_and_prune(repo: Path) -> None:
    foreign = tree(repo, "foreign")
    own = tree(repo, "own", owner=ACTOR)
    judge = Judge("BLOCK: unexpected consultation")
    for path in (foreign, own):
        result = await run(repo, f"git worktree remove {shlex.quote(str(path))}", judge=judge)
        assert not result.is_error, result.content
        assert not path.exists()
    assert judge.calls == []
    # An already missing path supplies no pre-call witness. Git prune only
    # removes registrations; it cannot take credit for another deletion.
    missing = tree(repo, "missing")
    import shutil

    shutil.rmtree(missing)
    assert not (await run(repo, "git worktree prune --expire now")).is_error
    assert removals.history(missing) == []
    assert str(missing) not in git(repo, "worktree", "list", "--porcelain")
    rows = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "local_operator", "disk", "removals", str(foreign)],
            cwd=repo,
            text=True,
            timeout=30,
        )
    )
    assert len(rows) == 1
    assert rows[0] == {
        "path": str(foreign),
        "removed_at": rows[0]["removed_at"],
        "acting_session": ACTOR,
        "subagent_label": "audit-coder",
        "creating_owner": OWNER,
        "dirty": False,
        "untracked": False,
        "guard_decision": "allow:low",
        "source": "bash",
    }
    assert removals.history(own)[0]["creating_owner"] == ACTOR


@pytest.mark.parametrize("untracked", [False, True], ids=["tracked", "untracked"])
@pytest.mark.asyncio
async def test_foreign_dirty_judged_and_nested_rm_receipt(repo: Path, untracked: bool) -> None:
    path = tree(repo)
    (path / ("extra" if untracked else "tracked")).write_text("local edits")
    # Match the current creation generation on Linux, whose directory ctime
    # moves when the synthetic untracked entry is introduced.
    record(path, "worktree")
    command = f"rm -rf {shlex.quote(str(path.parent))}; exit 31"
    block = Judge("BLOCK: preserve the other session's work")
    result = await run(repo, command, judge=block)
    assert result.is_error and block.calls and path.is_dir() and removals.history(path) == []
    allow = Judge("ALLOW operator")
    result = await run(
        repo, command, judge=allow, user_text=f"Please delete {path.parent} and {path}"
    )
    assert result.details["exit_code"] == 31 and allow.calls and not path.exists(), result.content
    (row,) = removals.history(path)
    assert (row["dirty"], row["untracked"], row["creating_owner"], row["guard_decision"]) == (
        not untracked,
        untracked,
        OWNER,
        "allow:high",
    )


@pytest.mark.asyncio
async def test_literal_python_removals_and_symlink_non_effect(repo: Path) -> None:
    via_bash = repo / "bash-py"
    via_eval = repo / "eval-py"
    for path in (via_bash, via_eval):
        path.mkdir()
        record(path, owner=ACTOR)
    link = repo / "link"
    link.symlink_to(via_bash, target_is_directory=True)
    assert not (await run(repo, f"rm {shlex.quote(str(link))}")).is_error
    assert via_bash.is_dir() and removals.history(via_bash) == []
    code = f"import shutil as su; su.rmtree({str(via_bash)!r})"
    result = await run(
        repo,
        f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}",
        judge=Judge("ALLOW operator"),
        user_text=f"Please delete {via_bash}",
    )
    assert not result.is_error and not via_bash.exists(), result.content
    assert removals.history(via_bash)[0]["source"] == "bash"
    try:
        result = await run(
            repo, f"from shutil import rmtree; rmtree({str(via_eval)!r})", name="eval"
        )
        assert not result.is_error and not via_eval.exists(), result.content
        assert removals.history(via_eval)[0]["source"] == "eval"
    finally:
        await close_session_kernel(ACTOR)


@pytest.mark.asyncio
async def test_literal_eval_foreign_dirty_uses_existing_judge(repo: Path) -> None:
    path = tree(repo)
    (path / "tracked").write_text("local edit")
    code = f"import shutil; shutil.rmtree({str(path)!r})"
    block = Judge("BLOCK: preserve the other session's work")
    result = await run(repo, code, name="eval", judge=block)
    assert result.is_error and block.calls and path.exists() and removals.history(path) == []


@pytest.mark.parametrize("name", ["bash", "eval"])
@pytest.mark.asyncio
async def test_background_job_settles_the_removal(repo: Path, name: str) -> None:
    path = repo / "background-fixture"
    path.mkdir()
    record(path, owner=ACTOR)
    # Delay until after the job is returned; the observation belongs to the
    # actual job, not the earlier tool result that merely names the job.
    source = (
        f"sleep 1; rm -rf {shlex.quote(str(path))}"
        if name == "bash"
        else f"import time, shutil; time.sleep(1); shutil.rmtree({str(path)!r})"
    )
    finished = asyncio.Event()

    async def on_complete(_job_id: str, _text: str, _job: Any) -> None:
        finished.set()

    jobs = AsyncJobManager(on_job_complete=on_complete)
    try:
        result = await run(repo, source, name=name, jobs=jobs, background=True)
        assert result.details["backgrounded"] and removals.history(path) == []
        await asyncio.wait_for(finished.wait(), timeout=15)
        assert not path.exists()
        (row,) = removals.history(path)
        assert row["source"] == name and row["acting_session"] == ACTOR
    finally:
        await jobs.dispose()
