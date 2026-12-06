"""Real isolated tool dispatch, Git effects and the shipped history query."""

from __future__ import annotations

import asyncio
import json
import shlex
import sqlite3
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
from local_operator.session.runtime import registry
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
    # No live LOP sessions in this isolated audit fixture, rather than an
    # unavailable owner inventory (which must hold exact cleanup).
    registry.ensure_run_dir(state)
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
    from local_operator.guardrails.check import CallContext
    from local_operator.guardrails.preview import preview_tool_call

    path = tree(repo)
    (path / "tracked").write_text("local edit")
    code = f"import shutil; shutil.rmtree({str(path)!r})"
    preview = preview_tool_call(
        "eval", {"code": code}, ctx=CallContext(str(repo), {}, None, session_id=ACTOR)
    )
    assert preview.action == "review" and preview.builtin_effect == "judge"
    assert str(path) in preview.builtin_targets
    block = Judge("BLOCK: preserve the other session's work")
    result = await run(repo, code, name="eval", judge=block)
    assert result.is_error and block.calls and path.exists() and removals.history(path) == []


@pytest.mark.asyncio
async def test_relative_eval_allows_own_and_clean_merged_foreign_without_judge(repo: Path) -> None:
    paths = [tree(repo, "own-eval", owner=ACTOR), tree(repo, "merged-foreign-eval")]
    (paths[0] / "tracked").write_text("own unfinished change")
    judge = Judge("BLOCK: unexpected consultation")
    try:
        for path in paths:
            code = f"import shutil; shutil.rmtree({str(path.relative_to(repo))!r})"
            result = await run(repo, code, name="eval", judge=judge)
            assert not result.is_error and not path.exists(), result.content
            assert removals.history(path)[0]["acting_session"] == ACTOR
        assert judge.calls == []
    finally:
        await close_session_kernel(ACTOR)


@pytest.mark.parametrize("resident", [False, True], ids=["fresh", "resident-chdir"])
@pytest.mark.asyncio
async def test_relative_literal_eval_uses_real_worker_cwd(repo: Path, resident: bool) -> None:
    path = tree(repo)
    (path / "tracked").write_text("unfinished")
    try:
        if resident:
            result = await run(repo, f"import os; os.chdir({str(path.parent)!r})", name="eval")
            assert not result.is_error, result.content
        literal = path.name if resident else str(path.relative_to(repo))
        judge = Judge("BLOCK: preserve unfinished work")
        result = await run(
            repo, f"import shutil; shutil.rmtree({literal!r})", name="eval", judge=judge
        )
        assert result.is_error and judge.calls and path.exists(), result.content
        assert removals.history(path) == []
    finally:
        await close_session_kernel(ACTOR)


@pytest.mark.asyncio
async def test_linux_root_ctime_drift_does_not_erase_foreign_creator(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provenance, "creation_stamp", lambda st: st.st_ctime_ns)
    path = tree(repo)
    record(path / ".git", provenance.WORKTREE_GITFILE_KIND)
    with sqlite3.connect(provenance.ledger_path()) as conn:
        (before,) = conn.execute("SELECT stamp FROM created WHERE path=?", (str(path),)).fetchone()
    (path / "untracked").touch()
    assert path.stat().st_ctime_ns != before
    judge = Judge("BLOCK: preserve untracked work")
    result = await run(
        repo, f"import shutil; shutil.rmtree({str(path)!r})", name="eval", judge=judge
    )
    assert result.is_error and judge.calls and path.exists(), result.content


@pytest.mark.parametrize("unreadable", [False, True], ids=["dirty", "status-unknown"])
@pytest.mark.asyncio
async def test_foreign_eval_review_is_independent_of_audit_probe_budget(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    unreadable: bool,
) -> None:
    from local_operator.guardrails import classify

    # An unreadable audit DB and exhausted audit status budget cannot grant
    # admission, even with many clean roots before the last foreign target.
    actual_git = provenance._git
    paths = [tree(repo, f"tree-{i:02}") for i in range(17)]
    dirty = paths[-1]
    (dirty / "tracked").write_text("unfinished")
    monkeypatch.setattr(classify, "_MAX_OWN_CHECKED", 0)
    removals._path(None).mkdir(parents=True)
    monkeypatch.setattr(
        provenance,
        "_git",
        lambda args, cwd, **kw: (
            None
            if unreadable and cwd == str(dirty) and args[0] == "status"
            else actual_git(args, cwd, **kw)
        ),
    )
    judge = Judge("BLOCK: unreadable status is not clean")
    code = "import shutil; " + "; ".join(f"shutil.rmtree({str(p)!r})" for p in paths)
    result = await run(repo, code, name="eval", judge=judge)
    assert result.is_error and judge.calls and all(p.exists() for p in paths), result.content
    assert str(dirty) in judge.calls[0]
    assert str(paths[0]) not in judge.calls[0]


def query(repo: Path, path: Path) -> list[dict[str, Any]]:
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "local_operator", "disk", "removals", str(path)],
            cwd=repo,
            text=True,
            timeout=30,
        )
    )


@pytest.mark.asyncio
async def test_overlapping_background_and_foreground_have_one_unattributed_receipt(
    repo: Path,
) -> None:
    path = repo / "target"
    path.mkdir()
    record(path, owner=ACTOR)
    release = repo / "release"
    finished = asyncio.Event()

    async def on_complete(_id: str, _text: str, _job: Any) -> None:
        finished.set()

    jobs = AsyncJobManager(on_job_complete=on_complete)
    try:
        # A has claimed its target but cannot remove until B's real rm returns.
        result = await run(
            repo,
            f"while ! test -f {shlex.quote(str(release))}; do sleep 0.1; done; "
            f"rm -rf {shlex.quote(str(path))}",
            jobs=jobs,
            background=True,
        )
        assert result.details["backgrounded"] and path.exists()
        result = await run(repo, f"rm -rf {shlex.quote(str(path))}", sid=OWNER)
        assert not result.is_error and not path.exists(), result.content
        release.touch()
        await asyncio.wait_for(finished.wait(), timeout=15)
        (row,) = query(repo, path)
        assert row["acting_session"] is row["subagent_label"] is None
        assert row["source"] == "overlap" and row["guard_decision"] == "unknown"
        assert row["creating_owner"] == ACTOR
    finally:
        await jobs.dispose()


@pytest.mark.asyncio
async def test_recursive_bash_audits_current_recorded_child_of_unrecorded_parent(
    repo: Path,
) -> None:
    parent = repo / "unrecorded"
    child = parent / "child"
    child.mkdir(parents=True)
    record(child, owner=ACTOR)
    stale = parent / "stale"
    stale.mkdir()
    record(stale, owner=ACTOR)
    stale.rename(parent / "moved")
    stale.mkdir()
    assert not (await run(repo, f"rm -rf {shlex.quote(str(parent))}")).is_error
    assert not parent.exists()
    (row,) = query(repo, child)
    assert row["creating_owner"] == row["acting_session"] == ACTOR
    assert query(repo, parent) == query(repo, stale) == []


@pytest.mark.parametrize("name", ["bash", "eval"])
@pytest.mark.parametrize("kind", ["mkdir", "worktree"])
@pytest.mark.asyncio
async def test_recursive_python_audits_recorded_descendant(
    repo: Path, name: str, kind: str
) -> None:
    parent = repo.parent / "unrecorded"
    child = parent / "nested" / "child"
    child.parent.mkdir(parents=True)
    if kind == "worktree":
        git(repo, "worktree", "add", "-qb", "nested-child", str(child))
        # The primary checkout is a sibling of the operand, and the linked
        # child is deeper than the direct-child Git reach probe. This fixture
        # must use the creation ledger to discover it.
        assert provenance.linked_worktrees_reached([str(parent)]) == []
    else:
        child.mkdir()
    record(child, kind, owner=ACTOR)
    code = f"import shutil; shutil.rmtree({str(parent)!r})"
    try:
        if name == "bash":
            result = await run(
                repo,
                f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}",
                judge=Judge("ALLOW operator"),
                user_text=f"Please delete {parent}",
            )
        else:
            result = await run(repo, code, name="eval")
        assert not result.is_error and not parent.exists(), result.content
        (row,) = query(repo, child)
        assert row["source"] == name and row["creating_owner"] == row["acting_session"] == ACTOR
        expected = False if kind == "worktree" else None
        assert row["dirty"] is row["untracked"] is expected
        assert query(repo, parent) == []
    finally:
        if name == "eval":
            await close_session_kernel(ACTOR)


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
