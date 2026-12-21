"""Transient ``(busy hold)`` refusals for ``git worktree remove`` and negative controls.

Covers the three ``git worktree remove`` classification sites:
- Site 1: ``_exact_plain_cleanup`` (standalone ``git worktree remove``)
- Site 2: ``_exact_linked_cleanup`` (exact ``git worktree remove --force``)
- Site 3: legacy ``worktree_remove`` (compound bash, e.g. ``git ... && echo done``)

and pins every negative control that must stay FINAL (never ``(busy hold)``):
``busy=unknown``, unreadable-cwd hidden pids, ``owners_running``, busy + open PR
(CRITICAL), compound mixed targets (dirty/foreign HIGH, CRITICAL with or without
``critical_override``, opaque/call-level reasons, vanished operands, matching
user ``block`` rule), mixed ``HOLD_BUSY + HOLD_IGNORED_UNVERIFIED``, and
``rm -rf <busy-worktree>`` (``_reached_worktrees``).
"""

from __future__ import annotations

import errno
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails import check as check_mod
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import (
    BLOCK_MARKER,
    DANGEROUS_DELETE_RULE,
    CallContext,
    GuardSettings,
    _is_busy_only_hold,
    check_tool_call,
    cleanup_hold_text,
)
from local_operator.guardrails.classify import (
    HOLD_BUSY,
    HOLD_IGNORED_UNVERIFIED,
    RankedTarget,
    Risk,
    Verdict,
    classify_bash,
)
from local_operator.guardrails.preview import preview_tool_call
from local_operator.guardrails.resolve import CallReview, Target
from local_operator.guardrails.review import (
    System1ReviewRequest,
    System1ReviewResult,
    reason_for_block,
)
from local_operator.session.runtime import registry


class _BusySystem1:
    """Stub System 1 reviewer returning ``busy_worktree`` blocks."""

    def __init__(self) -> None:
        self.calls: list[System1ReviewRequest] = []

    async def review(
        self, request: System1ReviewRequest, *, timeout_s: float
    ) -> System1ReviewResult:
        _ = timeout_s
        self.calls.append(request)
        return System1ReviewResult(
            allowed=False,
            reason=reason_for_block(request.kind, "busy_worktree"),
            category="busy_worktree",
            vendor="radient",
            model="jev-1.16",
            latency_s=0.05,
        )


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX cwd/process semantics")

ME = "aa14c6503d96"
OTHER = "b85b3a639c3f"
_BUSY_HEADER = f"{BLOCK_MARKER} {DANGEROUS_DELETE_RULE} (busy hold):"

_REAL_LIVE_CWD_INSIDE = prov._live_cwd_inside
_REAL_CWD_ENTRIES = prov._cwd_entries
_REAL_READLINK = os.readlink
_PROC_CWD = re.compile(r"/proc/\d+/cwd")


def _is_busy_hold_text(text: str) -> bool:
    """True only when the refusal itself is a transient ``(busy hold)``."""
    return text.startswith(_BUSY_HEADER) and "Transient busy hold:" in text


def _readlink_skipping_unrelated_eacces(path: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return _REAL_READLINK(path, *args, **kwargs)
    except PermissionError:
        if isinstance(path, str) and _PROC_CWD.fullmatch(path):
            raise FileNotFoundError(errno.ENOENT, "unrelated unreadable cwd", path) from None
        raise


def _git(*args: str, cwd: Path) -> str:
    env = {
        **os.environ,
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
    }
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@e", *args],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home_dir = tmp_path / "home"
    state = home_dir / ".local-operator"
    (state / "sessions" / ME / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n", encoding="utf-8")
    registry.run_dir(state).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    for key in [k for k in os.environ if k.startswith(("CMUX_", "GIT_"))]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    monkeypatch.setattr(prov, "_github_repo", lambda _: "o/r")
    monkeypatch.setattr(prov, "_gh_prs", lambda _repo, _branch: [])
    monkeypatch.setattr(prov, "_cwd_inventory_cache", None)
    return home_dir


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch, home: Path) -> Iterator[list[int]]:
    monkeypatch.setattr(prov, "_live_cwd_inside", _REAL_LIVE_CWD_INSIDE)
    monkeypatch.setattr(prov, "_cwd_entries", _REAL_CWD_ENTRIES)
    monkeypatch.setattr(prov.os, "readlink", _readlink_skipping_unrelated_eacces)
    monkeypatch.setattr(prov, "_cwd_inventory_cache", None)
    pids: list[int] = []
    yield pids
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)
            continue
        except (ProcessLookupError, PermissionError):
            pass
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.fixture
def repo(home: Path) -> Path:
    origin = home / "origin.git"
    origin.mkdir()
    _git("init", "-q", "--bare", str(origin), cwd=home)

    primary = home / "repo"
    primary.mkdir()
    _git("init", "-q", "-b", "main", cwd=primary)
    (primary / ".gitignore").write_text(".env\n", encoding="utf-8")
    (primary / "README.md").write_text("base\n", encoding="utf-8")
    _git("add", ".gitignore", "README.md", cwd=primary)
    _git("commit", "-q", "-m", "init", cwd=primary)
    _git("remote", "add", "origin", str(origin), cwd=primary)
    _git("push", "-q", "-u", "origin", "main", cwd=primary)
    return primary


def _env(home: Path) -> dict[str, str]:
    # Clean Git env (no GIT_CONFIG_*) so Site 1 `_exact_plain_cleanup` qualifies.
    return {
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator"),
    }


def _ctx(home: Path, *, cwd: Path | None = None, session_id: str = ME) -> CallContext:
    return CallContext(
        cwd=str(cwd or home),
        env=_env(home),
        scratchpad=str(home / ".local-operator" / "sessions" / session_id / "scratchpad"),
        session_id=session_id,
        intent="clean up finished worktree",
    )


def _record(home: Path, path: Path, *, creator: str = ME) -> None:
    prov.write_records(
        [(os.path.realpath(path), "worktree")],
        owners=[creator],
        creator=creator,
        command=f"git worktree add {path}",
        state_root=home / ".local-operator",
    )


def _make_worktree(repo: Path, name: str, *, push: bool = False, unmerged: bool = False) -> Path:
    wt = repo / ".worktrees" / name
    wt.parent.mkdir(parents=True, exist_ok=True)
    _git("worktree", "add", "-q", "-b", f"feat/{name}", str(wt), "main", cwd=repo)
    if unmerged:
        (wt / "unmerged.txt").write_text("only here\n", encoding="utf-8")
        _git("add", "unmerged.txt", cwd=wt)
        _git("commit", "-q", "-m", "unmerged commit", cwd=wt)
    if push:
        _git("push", "-q", "-u", "origin", f"feat/{name}", cwd=wt)
    return wt


def _spawn_orphan(tree: Path, pids: list[int]) -> int:
    out = subprocess.run(
        ["bash", "-c", "nohup sleep 120 >/dev/null 2>&1 & echo $!"],
        cwd=tree,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    pid = int(out)
    pids.append(pid)
    real = os.path.realpath(tree)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        prov._cwd_inventory_cache = None
        entries = _REAL_CWD_ENTRIES(fresh=True) or ()
        if (pid, real) in entries and (prov._process_table() or {}).get(pid, (0, ""))[1] == "sleep":
            prov._cwd_inventory_cache = None
            return pid
        time.sleep(0.05)
    raise AssertionError(f"orphan pid {pid} never appeared inside {tree}")


def _kill_and_wait(pid: int, tree: Path) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    real = os.path.realpath(tree)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and (
        prov._still_exists(pid) or _REAL_LIVE_CWD_INSIDE(real, fresh=True) is not False
    ):
        time.sleep(0.05)
    prov._cwd_inventory_cache = None


def _stub_foreign_holder(
    monkeypatch: pytest.MonkeyPatch, trees: list[Path], *, pid: int = 88001, cmd: str = "sleep"
) -> None:
    """Fast deterministic cwd inventory for combinatorial negative controls.

    Drives the real ``_live_cwd_inside`` -> ``cwd_holders`` -> ``busy_detail``
    code paths without paying full-host ``lsof`` scans on every test row.
    """
    real_trees = tuple(os.path.realpath(t) for t in trees)

    def fake_inventory(*, fresh: bool = False) -> prov.CwdInventory:
        return prov.CwdInventory(cwds=real_trees, hidden=())

    def fake_entries(*, fresh: bool = False) -> tuple[tuple[int, str], ...]:
        return tuple((pid + i, path) for i, path in enumerate(real_trees))

    table = {pid + i: (1, cmd) for i in range(len(real_trees))}
    monkeypatch.setattr(prov, "_live_cwd_inside", _REAL_LIVE_CWD_INSIDE)
    monkeypatch.setattr(prov, "_cwd_inventory", fake_inventory)
    monkeypatch.setattr(prov, "_cwd_entries", fake_entries)
    monkeypatch.setattr(prov, "_process_table", lambda: table)
    monkeypatch.setattr(prov, "_still_exists", lambda p: p in table)
    monkeypatch.setattr(prov, "_cwd_inventory_cache", None)


class _SpyJudge:
    def __init__(self, reply: str = "BLOCK: refused by judge") -> None:
        self.prompts: list[str] = []
        self.reply = reply

    async def __call__(self, _system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


# -- Positive controls: real processes across Sites 1, 2, 3 -------------------


@pytest.mark.asyncio
async def test_site1_standalone_plain_worktree_remove_busy_hold_and_reissue(
    home: Path, repo: Path, live: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Site 1 (``_exact_plain_cleanup``): deterministic ``(busy hold)`` → LOW on re-issue."""
    wt = _make_worktree(repo, "site1-clean")
    pid = _spawn_orphan(wt, live)
    command = f"git -C {repo} worktree remove -- {wt}"
    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())
    judge = _SpyJudge()
    journaled: list[tuple[Any, ...]] = []
    real_journal = check_mod._journal

    def spy_journal(*args: Any, **kwargs: Any) -> None:
        journaled.append(args)
        real_journal(*args, **kwargs)

    monkeypatch.setattr(check_mod, "_journal", spy_journal)

    verdict = classify_bash(
        command, cwd=ctx.cwd, env=ctx.env, scratchpad=ctx.scratchpad, session_id=ME
    )
    assert verdict.risk is Risk.HIGH
    assert verdict.targets[0].cleanup_hold
    assert verdict.targets[0].hold_conditions == (HOLD_BUSY,)

    s1 = _BusySystem1()
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=None,
        settings=settings,
        forked_judge=judge,
        system1=s1,
    )
    report = preview_tool_call("bash", {"command": command}, ctx, settings=settings)
    assert outcome is not None and outcome.blocked
    assert len(s1.calls) == 1
    assert judge.prompts == [], "fallback judge must not run after System 1 verdict"
    assert _is_busy_hold_text(outcome.text)
    assert f"pid {pid} sleep" in outcome.text
    assert report.builtin_effect == "judge"

    _kill_and_wait(pid, wt)
    reissued = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=None,
        settings=settings,
        forked_judge=judge,
        system1=s1,
    )
    assert reissued is not None and not reissued.blocked and reissued.risk == "low"
    assert len(s1.calls) == 1 and judge.prompts == []


@pytest.mark.asyncio
async def test_site2_exact_linked_force_cleanup_busy_hold_and_reissue(
    home: Path, repo: Path, live: list[int]
) -> None:
    """Site 2 (``_exact_linked_cleanup``): deterministic ``(busy hold)`` → LOW on re-issue."""
    wt = _make_worktree(repo, "site2-own", push=True)
    _record(home, wt, creator=ME)
    pid = _spawn_orphan(wt, live)
    command = f"git -C {repo} worktree remove --force -- {wt}"
    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())
    judge = _SpyJudge()

    s1 = _BusySystem1()
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=None,
        settings=settings,
        forked_judge=judge,
        system1=s1,
    )
    report = preview_tool_call("bash", {"command": command}, ctx, settings=settings)
    assert outcome is not None and outcome.blocked
    assert len(s1.calls) == 1 and judge.prompts == []
    assert _is_busy_hold_text(outcome.text)
    assert f"pid {pid} sleep" in outcome.text
    assert report.builtin_effect == "judge"

    _kill_and_wait(pid, wt)
    reissued = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=None,
        settings=settings,
        forked_judge=judge,
        system1=s1,
    )
    assert reissued is not None and not reissued.blocked and reissued.risk == "low"
    assert len(s1.calls) == 1 and judge.prompts == []


@pytest.mark.asyncio
async def test_site3_compound_worktree_remove_busy_hold_and_reissue(
    home: Path, repo: Path, live: list[int]
) -> None:
    """Site 3 (legacy ``worktree_remove``): compound command gets ``(busy hold)`` → LOW."""
    wt = _make_worktree(repo, "site3-compound")
    pid = _spawn_orphan(wt, live)
    command = f"git -C {repo} worktree remove {wt} && echo done"
    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())
    judge = _SpyJudge()

    s1 = _BusySystem1()
    outcome = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=None,
        settings=settings,
        forked_judge=judge,
        system1=s1,
    )
    report = preview_tool_call("bash", {"command": command}, ctx, settings=settings)
    assert outcome is not None and outcome.blocked
    assert len(s1.calls) == 1 and judge.prompts == []
    assert _is_busy_hold_text(outcome.text)
    assert f"pid {pid} sleep" in outcome.text
    assert report.builtin_effect == "judge"

    _kill_and_wait(pid, wt)
    reissued = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=None,
        settings=settings,
        forked_judge=judge,
        system1=s1,
    )
    assert reissued is not None and not reissued.blocked and reissued.risk == "low"
    assert len(s1.calls) == 1 and judge.prompts == []


# -- Non-busy hazards hidden behind a busy holder become FINAL on re-issue ----


@pytest.mark.asyncio
@pytest.mark.parametrize("hazard", ["dirty", "sensitive-env", "unmerged-foreign"])
async def test_non_busy_hazard_behind_busy_holder_is_final_after_exit(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch, hazard: str
) -> None:
    """Attempt 1 holds without running; once the holder exits, Attempt 2 is FINAL."""
    if hazard == "dirty":
        wt = _make_worktree(repo, "hazard-dirty")
        (wt / "untracked.txt").write_text("unsaved edits\n", encoding="utf-8")
        command = f"git -C {repo} worktree remove -- {wt}"
    elif hazard == "sensitive-env":
        wt = _make_worktree(repo, "hazard-env")
        (wt / ".env").write_text("SYNTHETIC_KEY=value\n", encoding="utf-8")
        command = f"git -C {repo} worktree remove -- {wt}"
    else:
        wt = _make_worktree(repo, "hazard-foreign", unmerged=True)
        _record(home, wt, creator=OTHER)
        command = f"git -C {repo} worktree remove --force {wt} && echo done"

    _stub_foreign_holder(monkeypatch, [wt])
    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())
    judge = _SpyJudge()

    s1 = _BusySystem1()
    attempt1 = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=None,
        settings=settings,
        forked_judge=judge,
        system1=s1,
    )
    assert attempt1 is not None and attempt1.blocked
    assert _is_busy_hold_text(attempt1.text)
    assert len(s1.calls) == 1 and judge.prompts == []
    assert wt.exists(), "Attempt 1 must not execute anything"

    # Holder exits -> re-issue hits the underlying non-busy hazard as FINAL.
    _stub_foreign_holder(monkeypatch, [])
    attempt2 = await check_tool_call(
        "bash",
        {"command": command},
        ctx,
        judge=None,
        settings=settings,
        forked_judge=judge,
        system1=s1,
    )
    assert attempt2 is not None and attempt2.blocked
    assert not _is_busy_hold_text(attempt2.text), attempt2.text
    assert "a live process holds" not in attempt2.text


# -- Negative controls: MUST stay FINAL (never `(busy hold)`) -----------------


@pytest.mark.asyncio
@pytest.mark.parametrize("site", ["site1", "site2", "site3"])
async def test_busy_unknown_unreadable_inventory_stays_final(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch, site: str
) -> None:
    wt = _make_worktree(repo, f"unknown-{site}", push=(site == "site2"))
    if site == "site2":
        _record(home, wt, creator=ME)
        command = f"git -C {repo} worktree remove --force -- {wt}"
    elif site == "site1":
        command = f"git -C {repo} worktree remove -- {wt}"
    else:
        command = f"git -C {repo} worktree remove {wt} && echo done"

    def unreadable(*, fresh: bool = False) -> None:
        prov._cwd_inventory_error = "lsof failed: Permission denied"
        return None

    monkeypatch.setattr(prov, "_live_cwd_inside", _REAL_LIVE_CWD_INSIDE)
    monkeypatch.setattr(prov, "_cwd_inventory", unreadable)
    monkeypatch.setattr(prov, "_cwd_entries", unreadable)
    monkeypatch.setattr(prov, "_cwd_inventory_cache", None)

    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())
    judge = _SpyJudge()
    outcome = await check_tool_call(
        "bash", {"command": command}, ctx, judge=judge, settings=settings
    )
    report = preview_tool_call("bash", {"command": command}, ctx, settings=settings)
    assert outcome is not None and outcome.blocked
    assert not _is_busy_hold_text(outcome.text)
    assert not _is_busy_hold_text(report.builtin_text)
    first_prompt = judge.prompts[0] if judge.prompts else ""
    assert "busy=unknown" in outcome.text or "busy=unknown" in first_prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("site", ["site2", "site3"])
async def test_hidden_unreadable_cwd_pid_stays_final(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch, site: str
) -> None:
    wt = _make_worktree(repo, f"hidden-{site}", push=(site == "site2"))
    _record(home, wt, creator=ME)
    command = (
        f"git -C {repo} worktree remove --force -- {wt}"
        if site == "site2"
        else f"git -C {repo} worktree remove --force {wt} && echo done"
    )

    hidden_holder = prov.CwdHolder(9991, "?", prov._HIDDEN_HOLDER_OWNER, False)
    monkeypatch.setattr(prov, "_live_cwd_inside", lambda _p, **_kw: None)
    monkeypatch.setattr(prov, "cwd_holders", lambda _p, _s="", **_kw: (hidden_holder,))

    phrase, transient = prov.busy_detail(str(wt), ME, hidden_blocks=True)
    assert not transient and prov._HIDDEN_HOLDER_OWNER in phrase

    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())
    judge = _SpyJudge()
    outcome = await check_tool_call(
        "bash", {"command": command}, ctx, judge=judge, settings=settings
    )
    report = preview_tool_call("bash", {"command": command}, ctx, settings=settings)
    assert outcome is not None and outcome.blocked
    assert not _is_busy_hold_text(outcome.text)
    assert not _is_busy_hold_text(report.builtin_text)


@pytest.mark.asyncio
async def test_detached_commit_and_ignored_pid_do_not_identify_a_holder(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = repo / ".worktrees" / "detached"
    _git("worktree", "add", "-q", "--detach", str(wt), "main", cwd=repo)
    (wt / "README.md").write_text("only here\n", encoding="utf-8")
    _git("commit", "-qam", "local commit", cwd=wt)
    _stub_foreign_holder(monkeypatch, [])
    monkeypatch.setattr(prov, "_cwd_entries", lambda *, fresh=False: ((9991, None),))
    monkeypatch.setattr(prov, "_cwd_unreadable", {9991: ()})
    s1 = _BusySystem1()
    out = await check_tool_call(
        "bash",
        {"command": f"git -C {repo} worktree remove -- {wt}"},
        _ctx(home),
        judge=None,
        settings=GuardSettings(rules_dirs=()),
        system1=s1,
    )
    facts = "\n".join(s1.calls[0].facts)
    assert "ignored: no evidence they hold the tree" in facts
    assert "uncommitted changes: none" in facts
    assert "reachable from NO ref (removal risks losing local commits" in facts
    assert "cwd held by" not in facts
    assert out is not None and out.blocked and wt.exists()
    assert "possible worktree activity" in out.text
    assert "a live process holds" not in out.text
    assert not _is_busy_hold_text(out.text)


@pytest.mark.asyncio
async def test_owners_running_stays_final_across_all_sites_and_fixes_site1_wording(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running owning sessions stay FINAL; Site 1 no longer prints 'holder exited'."""
    running_activity = prov.WorktreeActivity(
        branch="feat/owners-s1",
        pr_state="none",
        owners_running=(f"{OTHER} (pid 4242)",),
    )

    # Site 1 WITHOUT any cwd holder inside -> must say "another session still holds it",
    # never "the holder exited before it could be named", and never `(busy hold)`.
    wt1 = _make_worktree(repo, "owners-s1")
    _stub_foreign_holder(monkeypatch, [])
    monkeypatch.setattr(prov, "worktree_activity", lambda *_a, **_kw: running_activity)
    cmd1 = f"git -C {repo} worktree remove -- {wt1}"
    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())
    s1 = _BusySystem1()
    out1 = await check_tool_call(
        "bash", {"command": cmd1}, ctx, judge=None, settings=settings, system1=s1
    )
    facts = "\n".join(s1.calls[0].facts)
    assert "owning session running" in facts and "cwd held by" not in facts
    rep1 = preview_tool_call("bash", {"command": cmd1}, ctx, settings=settings)
    assert out1 is not None and out1.blocked
    assert not _is_busy_hold_text(out1.text)
    assert "another session still holds it" in out1.text
    # An owner can be running without a single process in the tree. The model's
    # choice of category must not turn the owner hold into an observed cwd.
    assert "possible worktree activity" in out1.text
    assert "a live process holds" not in out1.text
    assert "the holder exited before it could be named" not in out1.text
    assert rep1.builtin_effect == "judge"

    # Site 1 WITH a live cwd holder inside AND owners_running -> still FINAL, names holder.
    _stub_foreign_holder(monkeypatch, [wt1], pid=88101)
    out1_cwd = await check_tool_call("bash", {"command": cmd1}, ctx, judge=None, settings=settings)
    assert out1_cwd is not None and out1_cwd.blocked
    assert not _is_busy_hold_text(out1_cwd.text)
    assert "pid 88101 sleep" in out1_cwd.text

    # Site 2 with owners_running + busy cwd -> FINAL.
    wt2 = _make_worktree(repo, "owners-s2", push=True)
    _record(home, wt2, creator=ME)
    _stub_foreign_holder(monkeypatch, [wt2], pid=88102)
    cmd2 = f"git -C {repo} worktree remove --force -- {wt2}"
    out2 = await check_tool_call("bash", {"command": cmd2}, ctx, judge=None, settings=settings)
    assert out2 is not None and out2.blocked
    assert not _is_busy_hold_text(out2.text)
    assert "another session still holds it" in out2.text

    # Site 3 with owners_running + busy cwd -> FINAL (reaches judge, never busy hold).
    wt3 = _make_worktree(repo, "owners-s3")
    _stub_foreign_holder(monkeypatch, [wt3], pid=88103)
    cmd3 = f"git -C {repo} worktree remove {wt3} && echo done"
    judge = _SpyJudge()
    out3 = await check_tool_call("bash", {"command": cmd3}, ctx, judge=judge, settings=settings)
    assert out3 is not None and out3.blocked
    assert not _is_busy_hold_text(out3.text)


@pytest.mark.asyncio
@pytest.mark.parametrize("site", ["site1", "site2", "site3"])
async def test_busy_with_open_pr_returns_critical_and_final_on_all_sites(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch, site: str
) -> None:
    wt = _make_worktree(repo, f"openpr-{site}", push=(site == "site2"))
    if site == "site2":
        _record(home, wt, creator=ME)
        command = f"git -C {repo} worktree remove --force -- {wt}"
    elif site == "site1":
        command = f"git -C {repo} worktree remove -- {wt}"
    else:
        command = f"git -C {repo} worktree remove {wt} && echo done"

    _stub_foreign_holder(monkeypatch, [wt])
    monkeypatch.setattr(
        prov,
        "worktree_activity",
        lambda *_a, **_kw: prov.WorktreeActivity(f"feat/openpr-{site}", "open", pr_number=999),
    )

    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())
    verdict = classify_bash(
        command, cwd=ctx.cwd, env=ctx.env, scratchpad=ctx.scratchpad, session_id=ME
    )
    assert verdict.risk is Risk.CRITICAL

    outcome = await check_tool_call(
        "bash", {"command": command}, ctx, judge=None, settings=settings, system1=_BusySystem1()
    )
    report = preview_tool_call("bash", {"command": command}, ctx, settings=settings)
    assert outcome is not None and outcome.blocked and outcome.risk == "critical"
    assert "(review)" in outcome.text
    assert not _is_busy_hold_text(outcome.text)
    assert report.builtin_risk == "CRITICAL" and report.builtin_effect == "judge"


@pytest.mark.asyncio
async def test_compound_mixing_busy_worktree_with_other_hazards_stays_final(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixing a busy worktree with a dirty HIGH target or CRITICAL target stays FINAL."""
    busy_wt = _make_worktree(repo, "mix-busy")
    dirty_wt = _make_worktree(repo, "mix-dirty")
    (dirty_wt / "notes.txt").write_text("uncommitted\n", encoding="utf-8")
    _stub_foreign_holder(monkeypatch, [busy_wt])
    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())

    # Busy worktree + dirty worktree -> FINAL (no busy hold) in both check and preview.
    cmd_mixed = (
        f"git -C {repo} worktree remove {busy_wt} && git -C {repo} worktree remove {dirty_wt}"
    )
    out_mixed = await check_tool_call(
        "bash", {"command": cmd_mixed}, ctx, judge=None, settings=settings, system1=_BusySystem1()
    )
    rep_mixed = preview_tool_call("bash", {"command": cmd_mixed}, ctx, settings=settings)
    assert out_mixed is not None and out_mixed.blocked
    assert not _is_busy_hold_text(out_mixed.text)
    assert rep_mixed.builtin_effect == "judge"

    # Busy worktree + CRITICAL target (even under critical_override=True) -> FINAL.
    cmd_crit = f"git -C {repo} worktree remove {busy_wt} && rm -rf ~/.local-operator"
    for override in (False, True):
        s = GuardSettings(rules_dirs=(), critical_override=override)
        out_crit = await check_tool_call(
            "bash", {"command": cmd_crit}, ctx, judge=None, settings=s, system1=_BusySystem1()
        )
        rep_crit = preview_tool_call("bash", {"command": cmd_crit}, ctx, settings=s)
        assert out_crit is not None and out_crit.blocked
        assert not _is_busy_hold_text(out_crit.text)
        assert rep_crit.builtin_effect == "judge"


@pytest.mark.asyncio
async def test_user_block_rule_suppresses_busy_hold_in_check_and_preview(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A matching user ``block`` rule makes the refusal FINAL with byte-identical preview."""
    wt = _make_worktree(repo, "user-blocked")
    _stub_foreign_holder(monkeypatch, [wt])
    rules_dir = tmp_path / "rules"
    rules_dir.mkdir()
    (rules_dir / "no-wt-remove.md").write_text(
        "---\n"
        "name: no-wt-remove\n"
        "scope: tool:bash\n"
        "condition:\n"
        "  - 'worktree\\s+remove'\n"
        "action: block\n"
        "---\n"
        "Never remove worktrees here.\n",
        encoding="utf-8",
    )
    command = f"git -C {repo} worktree remove -- {wt}"
    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=(rules_dir,))

    outcome = await check_tool_call(
        "bash", {"command": command}, ctx, judge=None, settings=settings, system1=_BusySystem1()
    )
    report = preview_tool_call("bash", {"command": command}, ctx, settings=settings)
    assert outcome is not None and outcome.blocked
    assert not _is_busy_hold_text(outcome.text)
    assert report.action == "review" and any(r.name == "no-wt-remove" for r in report.rules)


@pytest.mark.asyncio
async def test_rm_rf_busy_worktree_stays_outside_busy_hold(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Site 4 (``_reached_worktrees`` / ``rm -rf``) is excluded from ``(busy hold)``."""
    wt = _make_worktree(repo, "rmrf-busy")
    _record(home, wt, creator=ME)
    _stub_foreign_holder(monkeypatch, [wt])
    command = f"rm -rf {wt}"
    ctx = _ctx(home)
    settings = GuardSettings(rules_dirs=())
    judge = _SpyJudge()

    outcome = await check_tool_call(
        "bash", {"command": command}, ctx, judge=judge, settings=settings
    )
    assert outcome is not None and outcome.blocked
    assert not _is_busy_hold_text(outcome.text)
    assert len(judge.prompts) == 1, "rm -rf on a busy worktree must stay on the judge path"


def test_is_busy_only_hold_edge_cases_and_mixed_hold_text() -> None:
    """Direct invariant tests on ``_is_busy_only_hold`` and ``cleanup_hold_text``."""
    busy_t1 = RankedTarget(
        Target(path="/synthetic/wt1", op="delete", program="git"),
        Risk.HIGH,
        "linked worktree state: busy: cwd held by pid 10 sleep (no session record)",
        cleanup_hold=True,
        hold_conditions=(HOLD_BUSY,),
    )
    busy_t2 = RankedTarget(
        Target(path="/synthetic/wt2", op="delete", program="git"),
        Risk.HIGH,
        busy_t1.reason,
        cleanup_hold=True,
        hold_conditions=(HOLD_BUSY,),
    )
    low_t = RankedTarget(
        Target(path="/synthetic/tmp", op="delete", program="rm"),
        Risk.LOW,
        "own scratch",
    )

    # Two busy targets sharing identical reason + a LOW target -> valid busy-only hold.
    v_dup = Verdict(Risk.HIGH, [busy_t1, busy_t2, low_t], reasons=[busy_t1.reason, busy_t2.reason])
    assert _is_busy_only_hold(v_dup)
    assert _is_busy_hold_text(cleanup_hold_text(v_dup))

    # CallReview / opaque reason alongside a busy target -> rejected.
    v_call_review = Verdict(
        Risk.HIGH, [busy_t1], reasons=[busy_t1.reason, CallReview.FORWARDED_HELPER]
    )
    assert not _is_busy_only_hold(v_call_review)
    assert not _is_busy_hold_text(cleanup_hold_text(v_call_review))

    # Extra opaque string reason (even duplicating held reason text!) -> rejected.
    v_extra_opaque = Verdict(Risk.HIGH, [busy_t1], reasons=[busy_t1.reason, busy_t1.reason])
    assert not _is_busy_only_hold(v_extra_opaque)
    assert not _is_busy_hold_text(cleanup_hold_text(v_extra_opaque))

    v_other_opaque = Verdict(
        Risk.HIGH, [busy_t1], reasons=[busy_t1.reason, "opaque shell expansion"]
    )
    assert not _is_busy_only_hold(v_other_opaque)

    # Vanished delete operands -> rejected.
    v_vanished = Verdict(
        Risk.HIGH, [busy_t1], reasons=[busy_t1.reason], vanished_delete_operands=True
    )
    assert not _is_busy_only_hold(v_vanished)
    assert not _is_busy_hold_text(cleanup_hold_text(v_vanished))

    # CRITICAL verdict even when target is HOLD_BUSY -> rejected.
    v_crit = Verdict(Risk.CRITICAL, [busy_t1], reasons=[busy_t1.reason])
    assert not _is_busy_only_hold(v_crit)
    assert not _is_busy_hold_text(cleanup_hold_text(v_crit))

    # Mixed HOLD_BUSY + HOLD_IGNORED_UNVERIFIED -> FINAL and never claims "ignored files only".
    mixed_t = RankedTarget(
        Target(path="/synthetic/wt-mixed", op="delete", program="git"),
        Risk.HIGH,
        "linked worktree state: busy + ignored",
        cleanup_hold=True,
        hold_conditions=(HOLD_BUSY, HOLD_IGNORED_UNVERIFIED),
    )
    v_mixed = Verdict(Risk.HIGH, [mixed_t], reasons=[mixed_t.reason])
    assert not _is_busy_only_hold(v_mixed)
    mixed_text = cleanup_hold_text(v_mixed)
    assert not _is_busy_hold_text(mixed_text)
    assert "ignored files only" not in mixed_text
    assert "Preserve unknown files outside the checkout" in mixed_text
