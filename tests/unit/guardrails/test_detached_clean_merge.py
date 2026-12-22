"""Throwaway detached worktrees holding a clean 2-parent merge are not dangling.

Field cases (2026-12-19):
- Session ``43541`` (``i18n-audit-5533-mergeprobe``, commit ``d4232f4174d``)
- Session ``deb3a984f34f`` (``i18n-5533-mergecheck``, commit ``5c8cec02f31``)

Both sessions created throwaway detached worktrees with
``git worktree add --detach <wt> <pushed-sha>`` and ran a clean
``git merge --no-edit origin/main`` to run combined-target checks, then removed
the worktree. Because no ref pointed at the temporary merge commit, all three
detached-HEAD reachability checks in ``provenance.py`` (``worktree_state``,
``registered_plain_worktree``, and ``detached_head``) treated HEAD as a
dangling unreferenced commit.

When HEAD is an exact, unmodified 2-parent merge of two commits that are EACH
contained in a durable ref (``refs/heads``, ``refs/remotes``, or ``refs/tags``)
and ``git merge-tree --write-tree --no-messages <p1> <p2>`` reproduces
``HEAD^{tree}`` byte-for-byte, removing the worktree loses zero unique commit
content. Every deviation (single-parent commit, stacked commit, evil merge,
conflict resolution, ``-s ours``, unreferenced parent, octopus merge, unrelated
histories, git error/timeout) fails closed, and so do parents faked for reads
by ``refs/replace`` or ``info/grafts`` (the proof reads the raw commit object).
The proof never runs a configured program: a configured merge driver (or an
unreadable config) fails closed, and filters and lazy fetches stay off.

Every test builds real repositories in a tmp HOME; nothing touches a live
session or the operator's ledger.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from local_operator.guardrails import classify
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import BUILTIN_JUDGE, CallContext, GuardSettings
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.guardrails.preview import (
    BUILTIN_PASS,
    PreviewReport,
    preview_tool_call,
)

S = "deb3a984f34f"  # the owning session (synthetic store here)
S2 = "999999999999"  # an unrelated foreign session


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    state = home / ".local-operator"
    for sid in (S, S2):
        (state / "sessions" / sid / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    # Synthetic trees: no live cwd, no open PR, no running owner.
    monkeypatch.setattr(prov, "_live_cwd_inside", lambda _, **_kw: False)
    monkeypatch.setattr(prov, "_cwd_entries", lambda *, fresh=False: ())
    monkeypatch.setattr(prov, "_cwd_inventory_cache", None)
    monkeypatch.setattr(prov, "_github_repo", lambda _: "damianvtran/local-operator")
    monkeypatch.setattr(prov, "_gh_prs", lambda repo, branch: [])
    monkeypatch.setattr(prov, "_gh_open_prs", lambda repo, branch: [])
    monkeypatch.setattr(prov, "_glab_mrs", lambda repo, branch: [])
    monkeypatch.setattr(prov, "_glab_open_mrs", lambda repo, branch: [])
    monkeypatch.setattr(prov, "_running_owners", lambda real, sid, **_kw: ())
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    for key in [k for k in os.environ if k.startswith(("CMUX_", "GIT_", "LOP_"))]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    return home


def _env(home: Path) -> dict[str, str]:
    return {"HOME": str(home), "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator")}


def _git(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@e", *args],
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
    )


def _run_recorded(home: Path, command: str, *, sid: str = S, cwd: Path | None = None) -> None:
    """Run ``command`` the way the harness loop does: plan, execute, commit."""
    env = {**_env(home), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    where = str(cwd or home)
    pending = prov.plan_creations(command, cwd=where, env=env)
    subprocess.run(
        ["bash", "-c", command],
        cwd=where,
        env={**os.environ, **env},
        check=True,
        capture_output=True,
    )
    assert pending is not None, command
    prov.commit_creations(pending, session_id=sid, env=env, scratchpad=None)


def _preview(home: Path, command: str, *, sid: str = S, cwd: Path | None = None) -> PreviewReport:
    ctx = CallContext(
        cwd=str(cwd or home),
        env=_env(home),
        scratchpad=None,
        session_id=sid,
    )
    return preview_tool_call("bash", {"command": command}, ctx, settings=GuardSettings())


def _rank(home: Path, command: str, *, sid: str = S, cwd: Path | None = None) -> tuple[Risk, str]:
    v = classify_bash(
        command,
        cwd=str(cwd or home),
        env=_env(home),
        scratchpad=None,
        session_id=sid,
    )
    return v.risk, " | ".join(t.reason for t in v.targets)


@pytest.fixture
def repo(home: Path) -> Path:
    """Repo with a bare ``origin`` remote, ``origin/main``, and diverged branches."""
    bare = home / "origin.git"
    _git("init", "-q", "--bare", str(bare), cwd=home)

    repo = home / "local-operator"
    repo.mkdir()
    _git("init", "-q", "-b", "main", cwd=repo)
    _git("remote", "add", "origin", str(bare), cwd=repo)
    (repo / ".gitignore").write_text(".worktrees/\n__pycache__/\n")
    (repo / "shared.py").write_text("line = 'base'\n")
    (repo / "a.py").write_text("a = 1\n")
    (repo / "b.py").write_text("b = 1\n")
    (repo / "c.py").write_text("c = 1\n")
    _git("add", ".", cwd=repo)
    _git("commit", "-qm", "init", cwd=repo)

    # Branch 1: edits a.py (clean merge against main).
    _git("checkout", "-qb", "feat-a", cwd=repo)
    (repo / "a.py").write_text("a = 2\n")
    _git("commit", "-qam", "feat-a", cwd=repo)

    # Branch 2: edits c.py (for 3-parent octopus merge test).
    _git("checkout", "-q", "main", cwd=repo)
    _git("checkout", "-qb", "feat-c", cwd=repo)
    (repo / "c.py").write_text("c = 2\n")
    _git("commit", "-qam", "feat-c", cwd=repo)

    # Conflicting branch: edits shared.py on the same line as main.
    _git("checkout", "-q", "main", cwd=repo)
    _git("checkout", "-qb", "conflict-branch", cwd=repo)
    (repo / "shared.py").write_text("line = 'branch'\n")
    _git("commit", "-qam", "conflict-branch", cwd=repo)

    # Advance main so it diverges from feat-a, feat-c, and conflict-branch.
    _git("checkout", "-q", "main", cwd=repo)
    (repo / "b.py").write_text("b = 2\n")
    (repo / "shared.py").write_text("line = 'main'\n")
    _git("commit", "-qam", "main-advance", cwd=repo)

    # Push all branches to origin so refs/remotes/origin/* exist like in the field.
    _git("push", "-q", "origin", "main", "feat-a", "feat-c", "conflict-branch", cwd=repo)
    (repo / ".worktrees").mkdir()
    return repo


def _add_detached(
    home: Path,
    repo: Path,
    name: str,
    target_ref: str = "origin/feat-a",
    *,
    sid: str = S,
) -> Path:
    _run_recorded(
        home,
        f"cd ~/local-operator && git worktree add --detach .worktrees/{name} {target_ref}",
        sid=sid,
    )
    return repo / ".worktrees" / name


#: The three removal spellings: plain from the repository root (the
#: ``registered_plain_worktree`` route), plain by absolute path, and ``--force``.
def _removals(wt: Path) -> tuple[str, ...]:
    return (
        f"git -C ~/local-operator worktree remove .worktrees/{wt.name}",
        f"git worktree remove {wt}",
        f"git worktree remove --force {wt}",
    )


def _assert_dangling_rejected(home: Path, repo: Path, wt: Path) -> None:
    """Assert every detached-HEAD check and removal path fails closed."""
    short = _git("rev-parse", "--short", "HEAD", cwd=wt).stdout.strip()
    assert prov._reproducible_clean_merge(str(wt), "HEAD") is None
    assert prov.worktree_state(str(wt)) == "dirty"
    assert prov.worktree_state(str(wt), own=True) == "dirty"

    plain_state, _ = prov.registered_plain_worktree(str(wt), str(repo), S, own=lambda: True)
    assert plain_state == "detached HEAD has no durable ref"

    detached = prov.detached_head(str(wt))
    assert detached == (short, None)
    assert prov.own_detached_scratch(str(wt)) is None

    # One preview per spelling: it runs ``classify_bash`` itself and reports
    # that verdict's risk, so a separate classify call would only double the cost.
    for cmd in _removals(wt):
        rep = _preview(home, cmd)
        assert rep.builtin_risk == "HIGH", f"{cmd}: {rep.render()}"
        assert rep.builtin_effect != BUILTIN_PASS, f"{cmd}: {rep.render()}"


# -- Positive cases ------------------------------------------------------------


def test_positive_clean_2parent_merge_plain_and_force_allowed(home: Path, repo: Path) -> None:
    """Exact field workflow: detached checkout of a pushed SHA + clean merge of origin/main."""
    # Delete local feat-a so parent 1 is ONLY kept by refs/remotes/origin/feat-a,
    # matching the field sessions (43541 / deb3a984f34f) checking out a pushed SHA.
    pushed_sha = _git("rev-parse", "origin/feat-a", cwd=repo).stdout.strip()
    _git("branch", "-D", "feat-a", cwd=repo)

    wt = _add_detached(home, repo, "i18n-5533-mergecheck", target_ref=pushed_sha)
    _git("merge", "--no-edit", "origin/main", cwd=wt)

    short = _git("rev-parse", "--short", "HEAD", cwd=wt).stdout.strip()
    assert prov._first_containing_ref(str(wt), "HEAD") == ""
    assert prov.worktree_state(str(wt)) == "clean"
    assert prov.worktree_state(str(wt), own=True) == "clean"

    plain_state, _ = prov.registered_plain_worktree(str(wt), str(repo), S, own=lambda: True)
    assert plain_state == "clean"

    detached = prov.detached_head(str(wt))
    assert detached is not None
    assert detached[0] == short
    assert detached[1] is not None
    assert detached[1].startswith("clean merge of ")
    assert "origin/feat-a" in detached[1]
    assert "main" in detached[1]

    phrase = prov.own_detached_scratch(str(wt))
    assert phrase is not None
    assert "clean merge of " in phrase

    # Plain removal from repo root (exercises registered_plain_worktree) and --force.
    for cmd in _removals(wt):
        rep = _preview(home, cmd)
        assert rep.builtin_risk == "LOW", f"{cmd}: {rep.render()}"
        assert rep.action == "allow", f"{cmd}: {rep.render()}"
        assert rep.builtin_effect == BUILTIN_PASS, f"{cmd}: {rep.render()}"


def test_positive_parent_no_longer_a_ref_tip_is_kept_by_history(home: Path, repo: Path) -> None:
    """``origin/main`` moved after the merge (a peer fetched): its history still keeps it."""
    wt = _add_detached(home, repo, "mergeprobe-moved-main")
    _git("merge", "--no-edit", "origin/main", cwd=wt)
    old_main = _git("rev-parse", "HEAD^2", cwd=wt).stdout.strip()

    (repo / "b.py").write_text("b = 3\n")
    _git("commit", "-qam", "main moves on", cwd=repo)
    _git("push", "-q", "origin", "main", cwd=repo)
    tips = _git(
        "for-each-ref", "--points-at", old_main, "refs/heads", "refs/remotes", "refs/tags", cwd=wt
    ).stdout.strip()
    assert tips == ""  # no ref tip names the old parent: the history walk is what keeps it

    assert prov._first_containing_ref(str(wt), old_main) == prov._IN_DURABLE_HISTORY
    assert prov.worktree_state(str(wt)) == "clean"
    detached = prov.detached_head(str(wt))
    assert detached is not None
    # Parent 1 is still a tip: local ``feat-a`` sorts before ``origin/feat-a``.
    assert detached[1] == (
        "clean merge of two ref-kept parents (feat-a; history of a branch/remote/tag)"
    )


def test_first_containing_ref_answers_tip_history_and_nothing(home: Path, repo: Path) -> None:
    """The three non-error answers, each from a real repository state."""
    wt = _add_detached(home, repo, "refs-probe", target_ref="origin/main")
    # A tip is named (``main`` sorts first among the refs pointing at it).
    assert prov._first_containing_ref(str(wt), "HEAD") == "main"
    assert prov._first_containing_ref(str(wt), "HEAD~1") == prov._IN_DURABLE_HISTORY
    (wt / "a.py").write_text("a = 'unpushed'\n")
    _git("commit", "-qam", "unpushed", cwd=wt)
    assert prov._first_containing_ref(str(wt), "HEAD") == ""
    assert prov._first_containing_ref(str(wt), "--all") is None  # never an option


def test_positive_clean_merge_with_regenerable_pycache_and_scratch_edits(
    home: Path, repo: Path
) -> None:
    """Ignored ``__pycache__`` stays clean; scratch edits pass via own_detached_scratch."""
    wt = _add_detached(home, repo, "mergeprobe-scratch")
    _git("merge", "--no-edit", "origin/main", cwd=wt)

    # Ignored regenerable __pycache__: still clean for both plain and --force.
    cache = wt / "__pycache__"
    cache.mkdir()
    (cache / "a.cpython-314.pyc").write_bytes(b"\x00\x00")
    assert prov.worktree_state(str(wt)) == "clean"
    plain_cmd = f"git -C ~/local-operator worktree remove .worktrees/{wt.name}"
    risk, reason = _rank(home, plain_cmd)
    assert risk is Risk.LOW, reason
    rep = _preview(home, plain_cmd)
    assert rep.action == "allow"
    assert rep.builtin_effect == BUILTIN_PASS

    # Add uncommitted scratch edits: worktree_state is dirty, but own_detached_scratch
    # recognizes HEAD as kept by the clean merge so --force settles LOW.
    (wt / "a.py").write_text("a = 'temp-probe'\n")
    (wt / "probe.log").write_text("check ok\n")
    assert prov.worktree_state(str(wt), own=True) == "dirty"
    phrase = prov.own_detached_scratch(str(wt))
    assert phrase is not None
    assert "clean merge of " in phrase

    force_cmd = f"git worktree remove --force {wt}"
    risk, reason = _rank(home, force_cmd)
    assert risk is Risk.LOW, reason
    assert "clean merge of " in reason
    rep = _preview(home, force_cmd)
    assert rep.action == "allow"
    assert rep.builtin_effect == BUILTIN_PASS


def test_dangling_head_reason_is_unchanged_for_a_plain_unreferenced_commit(
    home: Path, repo: Path
) -> None:
    """The agent-facing "reachable from NO ref" fact still names real dangling commits.

    Asserted at ``classify._dangling_phrase``, the one source of that fact in
    ranking reasons: which reason a given spelling surfaces depends on the
    route (``--force`` may stop first at the preservation hold).
    """
    wt = _add_detached(home, repo, "neg-dangling-reason")
    _git("merge", "--no-edit", "origin/main", cwd=wt)
    assert classify._dangling_phrase(str(wt)) == ""  # a clean merge is kept
    (wt / "a.py").write_text("a = 'local'\n")
    _git("commit", "-qam", "local", cwd=wt)
    (wt / "probe.log").write_text("x\n")
    assert "reachable from NO ref" in classify._dangling_phrase(str(wt))
    risk, reason = _rank(home, f"git worktree remove --force {wt}")
    assert risk is Risk.HIGH, reason


# -- Adversarial negative cases ------------------------------------------------


def test_negative_1_single_parent_unpushed_commit(home: Path, repo: Path) -> None:
    wt = _add_detached(home, repo, "neg-single-parent")
    (wt / "a.py").write_text("a = 99\n")
    _git("commit", "-qam", "local unpushed work", cwd=wt)
    _assert_dangling_rejected(home, repo, wt)


def test_negative_2_commit_stacked_on_clean_merge(home: Path, repo: Path) -> None:
    wt = _add_detached(home, repo, "neg-stacked")
    _git("merge", "--no-edit", "origin/main", cwd=wt)
    assert prov.worktree_state(str(wt)) == "clean"  # clean right after merge

    # Stack one local commit on top of the clean merge -> must fail closed.
    (wt / "extra.py").write_text("extra = True\n")
    _git("add", "extra.py", cwd=wt)
    _git("commit", "-qm", "commit on top of merge", cwd=wt)
    _assert_dangling_rejected(home, repo, wt)


def test_negative_3_evil_merge_with_no_commit_edit(home: Path, repo: Path) -> None:
    wt = _add_detached(home, repo, "neg-evil-merge")
    _git("merge", "--no-commit", "--no-ff", "origin/main", cwd=wt)
    # Silently tamper with a file inside the merge commit.
    (wt / "a.py").write_text("a = 'evil-edit'\n")
    _git("add", "a.py", cwd=wt)
    _git("commit", "-qm", "evil merge", cwd=wt)
    _assert_dangling_rejected(home, repo, wt)


def test_negative_4_conflict_resolved_merge(home: Path, repo: Path) -> None:
    wt = _add_detached(home, repo, "neg-conflict", target_ref="origin/conflict-branch")
    res = _git("merge", "--no-edit", "origin/main", cwd=wt, check=False)
    assert res.returncode != 0, "expected merge conflict on shared.py"

    # Manually resolve the conflict and commit: resolution is unique human/agent work.
    (wt / "shared.py").write_text("line = 'manual-resolution'\n")
    _git("add", "shared.py", cwd=wt)
    _git("commit", "-qm", "resolved conflict", cwd=wt)
    _assert_dangling_rejected(home, repo, wt)


def test_negative_5_strategy_ours_merge(home: Path, repo: Path) -> None:
    wt = _add_detached(home, repo, "neg-ours")
    # Tree matches parent 1 instead of the real auto-merge tree.
    _git("merge", "-s", "ours", "--no-edit", "origin/main", cwd=wt)
    _assert_dangling_rejected(home, repo, wt)


def test_negative_6_merge_with_unreferenced_parent(home: Path, repo: Path) -> None:
    # Case 6a: p1 is an unreferenced local detached commit, p2 is origin/main.
    wt1 = _add_detached(home, repo, "neg-unref-p1")
    (wt1 / "a.py").write_text("a = 'local-only'\n")
    _git("commit", "-qam", "local commit before merge", cwd=wt1)
    _git("merge", "--no-edit", "origin/main", cwd=wt1)
    _assert_dangling_rejected(home, repo, wt1)

    # Case 6b: p1 is origin/main, p2 is an unreferenced detached commit SHA.
    local_sha = _git("rev-parse", "HEAD^1", cwd=wt1).stdout.strip()
    wt2 = _add_detached(home, repo, "neg-unref-p2", target_ref="origin/main")
    _git("merge", "--no-edit", local_sha, cwd=wt2)
    _assert_dangling_rejected(home, repo, wt2)


def test_negative_7_octopus_merge_three_parents(home: Path, repo: Path) -> None:
    wt = _add_detached(home, repo, "neg-octopus")
    _git("merge", "--no-edit", "origin/main", "origin/feat-c", cwd=wt)
    parents = _git("rev-list", "--parents", "-n", "1", "HEAD", cwd=wt).stdout.strip().split()
    assert len(parents) == 4  # commit + 3 parents
    _assert_dangling_rejected(home, repo, wt)


def test_negative_8_git_errors_and_missing_merge_tree_fail_closed(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = _add_detached(home, repo, "neg-git-error")
    _git("merge", "--no-edit", "origin/main", cwd=wt)
    short = _git("rev-parse", "--short", "HEAD", cwd=wt).stdout.strip()

    real_git = prov._git

    # 8a: Missing/unsupported `git merge-tree --write-tree` (returns None).
    def _no_merge_tree(
        args: Sequence[str], cwd: str, *, timeout: float = prov._GIT_TIMEOUT_S
    ) -> str | None:
        if "merge-tree" in args:
            return None
        return real_git(args, cwd, timeout=timeout)

    monkeypatch.setattr(prov, "_git", _no_merge_tree)
    assert prov.worktree_state(str(wt)) == "dirty"
    assert prov.registered_plain_worktree(str(wt), str(repo), S, own=lambda: True)[0] == (
        "detached HEAD has no durable ref"
    )
    assert prov.detached_head(str(wt)) == (short, None)
    assert prov.own_detached_scratch(str(wt)) is None
    rep = _preview(home, f"git worktree remove --force {wt}")
    assert rep.builtin_risk == "HIGH", rep.render()

    # 8b: Extra unexpected output from merge-tree fails closed even if line 0 matches.
    head_tree = _git("rev-parse", "HEAD^{tree}", cwd=wt).stdout.strip()

    def _noisy_merge_tree(
        args: Sequence[str], cwd: str, *, timeout: float = prov._GIT_TIMEOUT_S
    ) -> str | None:
        if "merge-tree" in args:
            return f"{head_tree}\nunexpected trailing line\n"
        return real_git(args, cwd, timeout=timeout)

    monkeypatch.setattr(prov, "_git", _noisy_merge_tree)
    assert prov._reproducible_clean_merge(str(wt), "HEAD") is None
    assert prov.worktree_state(str(wt)) == "dirty"

    # 8c: `for-each-ref` error/timeout returns None everywhere (detached_head returns None).
    def _broken_refs(
        args: Sequence[str], cwd: str, *, timeout: float = prov._GIT_TIMEOUT_S
    ) -> str | None:
        if "for-each-ref" in args:
            return None
        return real_git(args, cwd, timeout=timeout)

    monkeypatch.setattr(prov, "_git", _broken_refs)
    assert prov._first_containing_ref(str(wt), "HEAD") is None
    _assert_unknown_reachability_fails_closed(home, repo, wt)

    # 8c, second probe: the reachability walk failing (timeout/error) is unknown too.
    def _broken_walk(
        args: Sequence[str], cwd: str, *, timeout: float = prov._GIT_TIMEOUT_S
    ) -> str | None:
        if "rev-list" in args:
            return None
        return real_git(args, cwd, timeout=timeout)

    monkeypatch.setattr(prov, "_git", _broken_walk)
    assert prov._first_containing_ref(str(wt), "HEAD") is None
    _assert_unknown_reachability_fails_closed(home, repo, wt)


def _assert_unknown_reachability_fails_closed(home: Path, repo: Path, wt: Path) -> None:
    fact = "detached HEAD reachability from durable refs could not be verified"
    assert prov.worktree_state(str(wt)) == "dirty"
    assert prov.registered_plain_worktree(str(wt), str(repo), S, own=lambda: True)[0] == fact
    assert prov.detached_head(str(wt)) is None
    assert prov.own_detached_scratch(str(wt)) is None

    # Plain removal from the primary checkout must report uncertainty to both judges,
    # without granting the retry reserved for a transient cwd holder.
    rep = _preview(home, f"git -C {repo} worktree remove {wt}")
    assert rep.builtin_risk == "HIGH" and rep.builtin_effect == BUILTIN_JUDGE, rep.render()
    assert any(
        line.startswith("Worktree cleanup hold (general):") and fact in line
        for line in rep.builtin_facts
    ), rep.render()
    assert "has no durable ref" not in "\n".join(rep.builtin_facts)


def test_negative_8d_unrelated_histories_and_identical_parents_fail_closed(
    home: Path, repo: Path
) -> None:
    # Create a ref-backed orphan branch (unrelated history).
    _git("checkout", "--orphan", "unrelated", cwd=repo)
    _git("rm", "-rf", ".", cwd=repo)
    (repo / "orphan.txt").write_text("unrelated\n")
    _git("add", "orphan.txt", cwd=repo)
    _git("commit", "-qm", "orphan root", cwd=repo)
    _git("checkout", "-q", "main", cwd=repo)

    wt_unrel = _add_detached(home, repo, "neg-unrelated")
    _git("merge", "--allow-unrelated-histories", "--no-edit", "unrelated", cwd=wt_unrel)
    _assert_dangling_rejected(home, repo, wt_unrel)

    # A forged "merge" naming origin/main twice: Git drops the duplicate
    # parent, so this is an unreferenced single-parent commit on origin/main's
    # tree. (The helper's own ``p1 == p2`` check is defence in depth for a
    # hand-written object.)
    wt_dup = _add_detached(home, repo, "neg-dup-parents", target_ref="origin/main")
    p = _git("rev-parse", "origin/main", cwd=wt_dup).stdout.strip()
    tree = _git("rev-parse", "origin/main^{tree}", cwd=wt_dup).stdout.strip()
    forged = _git("commit-tree", tree, "-p", p, "-p", p, "-m", "dup", cwd=wt_dup).stdout.strip()
    _git("checkout", "-q", "--detach", forged, cwd=wt_dup)
    _assert_dangling_rejected(home, repo, wt_dup)


def _spoofable_commit(wt: Path) -> tuple[str, str, str]:
    """A real single-parent commit whose tree IS the clean merge of two ref tips.

    Its only real parent ``x`` is unreferenced and holds content found nowhere
    else, so removing the tree loses ``x``. Returns ``(commit, p1, p2)``.
    """
    p1 = _git("rev-parse", "origin/feat-a", cwd=wt).stdout.strip()
    p2 = _git("rev-parse", "origin/main", cwd=wt).stdout.strip()
    merged = _git("merge-tree", "--write-tree", "--no-messages", p1, p2, cwd=wt).stdout.strip()
    (wt / "a.py").write_text("a = 'unique, unreferenced'\n")
    _git("commit", "-qam", "unique work", cwd=wt)
    x = _git("rev-parse", "HEAD", cwd=wt).stdout.strip()
    commit = _git("commit-tree", merged, "-p", x, "-m", "looks like a merge", cwd=wt)
    _git("checkout", "-q", "--detach", commit.stdout.strip(), cwd=wt)
    return commit.stdout.strip(), p1, p2


def _read_parents(wt: Path) -> list[str]:
    return _git("rev-list", "--parents", "-n", "1", "HEAD", cwd=wt).stdout.split()[1:]


def test_negative_10_replace_ref_faking_merge_parents(home: Path, repo: Path) -> None:
    """``git replace --graft`` makes reads see a clean merge; the raw object does not."""
    wt = _add_detached(home, repo, "neg-replace")
    commit, p1, p2 = _spoofable_commit(wt)
    _git("replace", "--graft", commit, p1, p2, cwd=wt)
    assert _read_parents(wt) == [p1, p2]  # the spoof is live for ordinary reads
    _assert_dangling_rejected(home, repo, wt)


def test_negative_11_grafts_file_faking_merge_parents(home: Path, repo: Path) -> None:
    """``info/grafts`` (still honoured, even with ``--no-replace-objects``) fails closed."""
    wt = _add_detached(home, repo, "neg-grafts")
    commit, p1, p2 = _spoofable_commit(wt)
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "grafts").write_text(f"{commit} {p1} {p2}\n")
    assert _read_parents(wt) == [p1, p2]  # the spoof is live for ordinary reads
    _assert_dangling_rejected(home, repo, wt)


def test_negative_9_foreign_and_non_scratch_location_worktrees_stay_gated(
    home: Path, repo: Path
) -> None:
    """Clean-merge reachability never bypasses ownership or scratch-location checks."""
    wt = _add_detached(home, repo, "foreign-clean-merge", sid=S)
    _git("merge", "--no-edit", "origin/main", cwd=wt)

    # Foreign --force on another session's clean detached tree still ranks HIGH
    # (finished_foreign_worktree requires a named branch).
    rep = _preview(home, f"git worktree remove --force {wt}", sid=S2)
    assert rep.builtin_risk == "HIGH", rep.render()
    assert rep.builtin_effect != BUILTIN_PASS

    # Foreign dirty detached clean-merge tree with scratch edits stays HIGH for both
    # plain and --force (own_detached_scratch only applies to ledger-owned trees).
    (wt / "a.py").write_text("a = 'scratch'\n")
    for cmd in (
        f"git worktree remove {wt}",
        f"git worktree remove --force {wt}",
    ):
        rep = _preview(home, cmd, sid=S2)
        assert rep.builtin_risk == "HIGH", f"{cmd}: {rep.render()}"
        assert rep.builtin_effect != BUILTIN_PASS

    # Own detached clean-merge tree OUTSIDE .worktrees/ with uncommitted scratch
    # edits still ranks HIGH (_scratch_location refuses trees outside .worktrees/).
    outside = home / "outside-wt"
    _run_recorded(
        home,
        f"cd ~/local-operator && git worktree add --detach {outside} origin/feat-a",
        sid=S,
    )
    _git("merge", "--no-edit", "origin/main", cwd=outside)
    (outside / "a.py").write_text("a = 'outside-scratch'\n")
    rep = _preview(home, f"git worktree remove --force {outside}", sid=S)
    assert rep.builtin_risk == "HIGH", rep.render()
    assert rep.builtin_effect != BUILTIN_PASS


# -- Nothing configured runs (PR #5539 review MAJOR-1) -------------------------
#
# The proof runs during classification, including ``preview_tool_call``
# ("Nothing runs"). Each test plants a program that writes a marker, shows
# with the pre-fix ``merge-tree`` invocation that git WOULD run it here (so an
# absent marker afterwards is evidence, not a vacuous pass), and then asserts
# the guard's own proof never runs it.


def _unguarded_merge_tree(cwd: Path, p1: str, p2: str) -> subprocess.CompletedProcess[str]:
    """The proof's ``merge-tree`` call as it was before the fix (the positive control).

    Plain git, not ``prov._git_proc``: that one goes through Guard's launcher, which
    switches off what this control has to show.
    """
    return subprocess.run(
        [
            "git",
            "--no-replace-objects",
            "-c",
            "core.commitGraph=false",
            "merge-tree",
            "--write-tree",
            "--no-messages",
            p1,
            p2,
        ],
        cwd=cwd,
        env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _both_sides_merge(
    home: Path, repo: Path, name: str, *, merge_attr: str | None = "probe"
) -> tuple[Path, str, str]:
    """A clean probe merge whose parents BOTH edit ``multi.txt``; ``(wt, p1, p2)``.

    Only a path changed on both sides reaches a content merge, which is where
    git runs a merge driver or renormalizes; the fixture's branches touch
    disjoint files. ``None`` leaves the attribute unset (use ``merge.default``);
    an empty string explicitly selects the empty-name driver.
    """
    lines = [f"l{i}\n" for i in range(1, 11)]
    (repo / "multi.txt").write_text("".join(lines))
    (repo / ".gitattributes").write_text("" if merge_attr is None else f"* merge={merge_attr}\n")
    _git("add", "multi.txt", ".gitattributes", cwd=repo)
    _git("commit", "-qm", "multi base", cwd=repo)
    _git("checkout", "-qb", "feat-m", cwd=repo)
    (repo / "multi.txt").write_text("".join(["L1 feat\n", *lines[1:]]))
    _git("commit", "-qam", "feat-m edits line 1", cwd=repo)
    _git("checkout", "-q", "main", cwd=repo)
    (repo / "multi.txt").write_text("".join([*lines[:-1], "L10 main\n"]))
    _git("commit", "-qam", "main edits line 10", cwd=repo)
    _git("push", "-q", "origin", "main", "feat-m", cwd=repo)

    wt = _add_detached(home, repo, name, target_ref="origin/feat-m")
    _git("merge", "--no-edit", "origin/main", cwd=wt)
    p1, p2 = (_git("rev-parse", f"HEAD^{n}", cwd=wt).stdout.strip() for n in (1, 2))
    assert (wt / "multi.txt").read_text().splitlines()[::9] == ["L1 feat", "L10 main"]
    return wt, p1, p2


@pytest.mark.parametrize(
    "scope,driver_name,via_default",
    [
        pytest.param("local", "probe", False, id="local"),
        pytest.param("global", "probe", False, id="global"),
        pytest.param("local", "", False, id="empty-attribute"),
        pytest.param("local", "", True, id="empty-default"),
    ],
)
def test_configured_merge_driver_never_runs_and_fails_closed(
    home: Path, repo: Path, scope: str, driver_name: str, via_default: bool
) -> None:
    """Any configured ``merge.<name>.driver`` means no fast path, and it never runs.

    ``global``: ``_git_proc`` strips every ``GIT_*`` variable (the fixture's
    ``GIT_CONFIG_GLOBAL=/dev/null`` included), so the guard's global scope is
    ``$HOME/.gitconfig`` — exactly the file planted here.
    """
    wt, p1, p2 = _both_sides_merge(
        home, repo, f"driver-{scope}", merge_attr=None if via_default else driver_name
    )
    marker = home / f"driver-{scope}.ran"
    # Same result as the built-in merge that built HEAD, so before the fix the
    # proof matched (LOW) *and* ran the driver.
    driver = f"echo ran >> {marker}; git merge-file %A %O %B"
    # ``git config`` quotes the value (``;`` would start a comment in the file).
    where = [] if scope == "local" else ["--file", str(home / ".gitconfig")]
    key = f"merge.{driver_name}.driver"
    _git("config", *where, key, driver, cwd=repo)
    if via_default:
        _git("config", *where, "merge.default", driver_name, cwd=repo)
    shown = prov._git_proc(["config", "--show-scope", "--get", key], str(wt))
    assert shown is not None and shown.returncode == 0
    assert shown.stdout.split(maxsplit=1) == [scope, driver + "\n"]

    control = _unguarded_merge_tree(wt, p1, p2)
    head_tree = _git("rev-parse", "HEAD^{tree}", cwd=wt).stdout.strip()
    assert (control.returncode, control.stdout.strip()) == (0, head_tree)
    assert marker.read_text() == "ran\n"  # the pre-fix proof ran the driver
    marker.unlink()

    assert prov._reproducible_clean_merge(str(wt), "HEAD") is None
    assert not marker.exists()
    # Same ranking as origin/main for this tree: HIGH on every spelling.
    _assert_dangling_rejected(home, repo, wt)
    assert not marker.exists()


def test_undefined_driver_attribute_runs_nothing_and_renormalize_filters_stay_off(
    home: Path, repo: Path
) -> None:
    """``merge=probe`` with no driver is the built-in merge; filters never run.

    With ``merge.renormalize=true``, merge-ort runs ``filter.<name>.clean`` on
    every blob it content-merges; the proof's ``-c merge.renormalize=false``
    keeps it off while the proof still holds (an identity filter changes no
    byte, so the tree still matches).
    """
    wt, p1, p2 = _both_sides_merge(home, repo, "filter-probe")
    expected = "clean merge of two ref-kept parents (feat-m; main)"
    # The attribute alone names an undefined driver: git falls back to the
    # built-in 3-way merge, so it neither runs anything nor blocks the proof.
    assert prov._reproducible_clean_merge(str(wt), "HEAD") == expected

    marker = home / "filter.ran"
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "attributes").write_text("* filter=probe\n")
    _git("config", "merge.renormalize", "true", cwd=repo)
    _git("config", "filter.probe.clean", f"sh -c 'echo ran >> {marker}; cat'", cwd=repo)

    control = _unguarded_merge_tree(wt, p1, p2)
    assert control.returncode == 0
    assert marker.exists()  # the pre-fix proof ran the clean filter
    marker.unlink()

    assert prov._reproducible_clean_merge(str(wt), "HEAD") == expected
    assert not marker.exists()


def test_merge_driver_config_read_errors_fail_closed(
    home: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only rc 1 ("no such key") clears the driver probe; errors and timeouts do not."""
    wt = _add_detached(home, repo, "driver-probe-error")
    _git("merge", "--no-edit", "origin/main", cwd=wt)
    assert prov._reproducible_clean_merge(str(wt), "HEAD") is not None  # baseline

    real_git_proc = prov._git_proc
    merge_tree_calls: list[Sequence[str]] = []

    def _config_probe_fails(
        result: subprocess.CompletedProcess[str] | None,
    ) -> None:
        def _fake(
            args: Sequence[str], cwd: str, *, timeout: float = prov._GIT_TIMEOUT_S
        ) -> subprocess.CompletedProcess[str] | None:
            if list(args[:2]) == ["config", "--get-regexp"]:
                return result
            if "merge-tree" in args:
                merge_tree_calls.append(args)
            return real_git_proc(args, cwd, timeout=timeout)

        monkeypatch.setattr(prov, "_git_proc", _fake)

    for result in (
        subprocess.CompletedProcess(["git"], 2, "", "error: bad option"),
        subprocess.CompletedProcess(["git"], 128, "", "fatal: bad config line 3"),
        subprocess.CompletedProcess(["git"], 1, "merge.x.driver true\n", ""),
        subprocess.CompletedProcess(["git"], 1, "", "error: could not read config"),
        None,  # timeout / OSError
    ):
        _config_probe_fails(result)
        assert prov._reproducible_clean_merge(str(wt), "HEAD") is None, result
    assert merge_tree_calls == []  # never reached merge-tree


def test_partial_clone_missing_blob_is_never_lazily_fetched(home: Path, repo: Path) -> None:
    """A blobless clone's missing blob fails the proof; it never fetches.

    ``~/local-operator`` itself is a ``blob:none`` partial clone. A lazy fetch
    spawns ``git fetch`` and with it ssh/``core.sshCommand``,
    ``remote.<name>.uploadpack`` or a credential helper — configured
    programs. Once the blobs are local (as after the merge that built HEAD
    in the field), the proof works again.
    """
    wt, p1, p2 = _both_sides_merge(home, repo, "partial-src")
    bare = home / "origin.git"
    _git("config", "uploadpack.allowFilter", "true", cwd=bare)
    _git("push", "-q", "origin", "HEAD:refs/heads/tmp-merge", cwd=wt)
    clone = home / "partial"
    _git(
        "clone", "-q", "--no-checkout", "--filter=blob:none", f"file://{bare}", str(clone), cwd=home
    )
    _git("checkout", "-q", "--detach", "origin/tmp-merge", cwd=clone)  # fetches HEAD's blobs only
    _git("update-ref", "-d", "refs/remotes/origin/tmp-merge", cwd=clone)
    _git("push", "-q", "origin", "--delete", "tmp-merge", cwd=repo)
    assert _git("rev-parse", "HEAD^1", "HEAD^2", cwd=clone).stdout.split() == [p1, p2]

    # The blobs the content merge reads; ``rev-parse <commit>:<path>`` reads
    # only trees, which a blobless clone always has.
    base = _git("merge-base", p1, p2, cwd=clone).stdout.strip()
    needed = [_git("rev-parse", f"{c}:multi.txt", cwd=clone).stdout.strip() for c in (base, p1, p2)]

    def _missing() -> int:
        probes = (
            _git("--no-lazy-fetch", "cat-file", "-e", oid, cwd=clone, check=False) for oid in needed
        )
        return sum(p.returncode != 0 for p in probes)

    assert _missing() == 3  # never fetched: not in HEAD's tree
    marker = home / "fetch.ran"
    _git("config", "remote.origin.uploadpack", f"echo ran >> {marker}; git-upload-pack", cwd=clone)

    assert prov._reproducible_clean_merge(str(clone), "HEAD") is None
    assert not marker.exists()
    assert _missing() == 3

    control = _unguarded_merge_tree(clone, p1, p2)
    head_tree = _git("rev-parse", "HEAD^{tree}", cwd=clone).stdout.strip()
    assert (control.returncode, control.stdout.strip()) == (0, head_tree)
    assert marker.exists()  # the pre-fix proof ran the configured upload-pack
    assert _missing() == 0
    marker.unlink()

    kept = prov._reproducible_clean_merge(str(clone), "HEAD")
    assert kept is not None and kept.startswith("clean merge of two ref-kept parents (")
    assert not marker.exists()
