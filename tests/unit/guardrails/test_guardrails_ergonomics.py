"""Regression tests for guardrail ergonomics and hardened critical protections."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from local_operator.guardrails import provenance as prov
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.guardrails.judge import GUARDRAILS_JUDGE_TIMEOUT_DEFAULT

SID = "aaaaaaaaaaaa"
OTHER = "bbbbbbbbbbbb"


def _env(home: Path, **extra: str) -> dict[str, str]:
    base = {
        "HOME": str(home),
        "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator"),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }
    base.update(extra)
    return base


def _git(*args: str, cwd: Path) -> str:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE")
    }
    env.update(
        GIT_AUTHOR_NAME="Test",
        GIT_AUTHOR_EMAIL="test@example.com",
        GIT_COMMITTER_NAME="Test",
        GIT_COMMITTER_EMAIL="test@example.com",
        GIT_TERMINAL_PROMPT="0",
    )
    out = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    (h / ".local-operator" / "sessions" / SID).mkdir(parents=True)
    (h / ".local-operator" / "run" / "mobile").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(h / ".local-operator"))
    return h


# -- 1. Hardened CRITICAL targets -------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        "rm -rf /System",
        "rm -rf /Users",
        "rm -rf /Applications",
        "rm -rf /Library",
        "rm -rf /usr",
        "rm -rf /etc",
        "rm -rf /var",
        "rm -rf /bin",
        "rm -rf /sbin",
        "rm -rf /private/etc",
        "rm -rf /private/var",
        "rm -rf /Sys*",
        "rm -rf ~/.ssh",
        "rm -rf ~/.ssh/id_ed25519",
        "rm -rf ~/.aws",
        "rm -rf ~/.gnupg",
        "rm -rf ~/.ss*",
        "rm -rf ~/.ssh/*",
        "rm -rf ~/.local-operator/rules",
        "rm -rf ~/.local-operator/rules/my-rule.md",
        "rm -rf ~/.local-operator/rules/*",
        "rm -rf ~/.local-operator/hooks.json",
        "rm -rf ~/.local-operator/analytics.db",
        "rm -rf ~/.local-operator/analytics.db-wal",
        "rm -rf ~/.local-operator/analytics.db-shm",
    ],
)
def test_hardened_critical_targets_refuse_outright(home: Path, cmd: str) -> None:
    verdict = classify_bash(cmd, cwd=str(home), env=_env(home), scratchpad=None, session_id=SID)
    assert verdict.risk is Risk.CRITICAL, (cmd, verdict)


def test_system_root_exact_match_does_not_block_temp_or_library_caches(home: Path) -> None:
    """Exact match on /var and /Library must not block /var/folders/.../T or /Library/Caches."""
    v1 = classify_bash(
        "rm -rf /var/folders/ab/cd/T/my-temp",
        cwd=str(home),
        env=_env(home, TMPDIR="/var/folders/ab/cd/T"),
        scratchpad=None,
        session_id=SID,
    )
    assert v1.risk is Risk.LOW, v1
    v2 = classify_bash(
        "rm -rf /Library/Caches/some-app",
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v2.risk is not Risk.CRITICAL, v2


def test_primary_git_repo_and_git_dir_stay_high(home: Path) -> None:
    repo = home / "projects" / "myrepo"
    repo.mkdir(parents=True)
    _git("init", "-q", cwd=repo)
    v_root = classify_bash(
        f"rm -rf {repo}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_root.risk is Risk.HIGH, v_root
    v_git = classify_bash(
        f"rm -rf {repo}/.git", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_git.risk is Risk.HIGH, v_git


# -- 2. Regenerable caches, build artifacts, temp & explicit scratch --------


@pytest.mark.parametrize(
    "rel",
    [
        ".cache",
        ".cache/pip",
        ".npm",
        ".pnpm-store",
        "go/pkg/mod",
        "Library/Caches",
        "Library/Caches/Homebrew",
        "Library/Developer/Xcode/DerivedData",
        ".cargo/registry/cache",
        ".cargo/registry/src",
        ".gradle/caches",
        ".m2/repository",
        ".local/share/pnpm/store",
        ".bun/install/cache",
        "Library/Application Support/pnpm/store",
        "Library/Application Support/Local Operator/python-bytecode-cache",
    ],
)
def test_home_cache_roots_rank_low(home: Path, rel: str) -> None:
    target = home / rel
    target.mkdir(parents=True, exist_ok=True)
    v = classify_bash(
        f'rm -rf "{target}"', cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v.risk is Risk.LOW, (rel, v)


def test_home_library_itself_stays_high(home: Path) -> None:
    (home / "Library").mkdir(exist_ok=True)
    v = classify_bash(
        f"rm -rf {home}/Library", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v.risk is Risk.HIGH, v


@pytest.mark.parametrize(
    "name",
    [
        "target",
        "node_modules",
        ".venv",
        "venv",
        "dist",
        "dist-ssr",
        "build",
        ".next",
        ".turbo",
        ".parcel-cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "__pycache__",
        "python-bytecode-cache",
        "coverage",
        ".tox",
        ".eggs",
        ".cache",
        ".expo",
        ".pnpm-store",
        "DerivedData",
        ".gradle",
    ],
)
def test_deep_build_cache_basenames_rank_low(home: Path, name: str) -> None:
    d = home / "projects" / "app" / name
    d.mkdir(parents=True)
    v = classify_bash(f"rm -rf {d}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID)
    assert v.risk is Risk.LOW, (name, v)


def test_top_level_home_build_dir_and_git_holding_build_dir_stay_high(home: Path) -> None:
    top_build = home / "build"
    top_build.mkdir()
    v_top = classify_bash(
        f"rm -rf {top_build}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_top.risk is Risk.HIGH, v_top

    nested_repo = home / "projects" / "app" / "build"
    nested_repo.mkdir(parents=True)
    _git("init", "-q", cwd=nested_repo)
    v_git = classify_bash(
        f"rm -rf {nested_repo}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_git.risk is Risk.HIGH, v_git


def test_explicit_scratch_qa_and_workspace_low_unless_git_repo(home: Path) -> None:
    qa = home / "qa-cleanup-test"
    qa.mkdir()
    v_qa = classify_bash(
        f"rm -rf {qa}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_qa.risk is Risk.LOW, v_qa

    ws = home / "workspace" / "scratch-data"
    ws.mkdir(parents=True)
    v_ws = classify_bash(
        f"rm -rf {ws}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_ws.risk is Risk.LOW, v_ws

    qa_repo = home / "qa-git-repo"
    qa_repo.mkdir()
    _git("init", "-q", cwd=qa_repo)
    v_qa_repo = classify_bash(
        f"rm -rf {qa_repo}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_qa_repo.risk is Risk.HIGH, v_qa_repo


def test_foreign_cache_and_tmp_bypass_foreign_ledger(home: Path, tmp_path: Path) -> None:
    # Record a foreign session's directory in the ledger; deleting its /target
    # or a /tmp child created by another session must still rank LOW.
    foreign_dir = home / "worktrees" / "proj-a"
    foreign_dir.parent.mkdir(parents=True)
    pending = prov.plan_creations(f"mkdir {foreign_dir}", cwd=str(home), env=_env(home))
    assert pending is not None
    foreign_dir.mkdir()
    target_dir = foreign_dir / "target"
    target_dir.mkdir()
    prov.commit_creations(pending, session_id=OTHER, env=_env(home), scratchpad=None)

    v_target = classify_bash(
        f"rm -rf {target_dir}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_target.risk is Risk.LOW, v_target

    tmp_other = tmp_path / "other-session-scratch"
    p_tmp = prov.plan_creations(f"mkdir {tmp_other}", cwd=str(home), env=_env(home))
    assert p_tmp is not None
    tmp_other.mkdir()
    prov.commit_creations(p_tmp, session_id=OTHER, env=_env(home), scratchpad=None)
    v_tmp = classify_bash(
        f"rm -rf {tmp_other}",
        cwd=str(home),
        env=_env(home, TMPDIR=str(tmp_path)),
        scratchpad=None,
        session_id=SID,
    )
    assert v_tmp.risk is Risk.LOW, v_tmp


# -- 3. Glob-bound for loops ------------------------------------------------


def test_for_glob_delete_caches_and_suffix_target_rank_low(home: Path) -> None:
    caches = home / "Library" / "Caches"
    (caches / "app1").mkdir(parents=True)
    (caches / "app2").mkdir(parents=True)
    v1 = classify_bash(
        'for d in ~/Library/Caches/*; do rm -rf "$d"; done',
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v1.risk is Risk.LOW, v1

    wt_target = home / "repo" / ".worktrees" / "wt1" / "target"
    wt_target.mkdir(parents=True)
    v2 = classify_bash(
        'for wt in ~/repo/.worktrees/*; do rm -rf "$wt/target"; done',
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v2.risk is Risk.LOW, v2

    # Traversal suffix must NOT resolve cleanly — stays HIGH/opaque.
    v3 = classify_bash(
        'for wt in ~/repo/.worktrees/*; do rm -rf "$wt/../.git"; done',
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v3.risk >= Risk.HIGH, v3


# -- 4. git worktree remove friction reductions -----------------------------


def _make_repo_with_origin(tmp_path: Path) -> tuple[Path, Path]:
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git("init", "--bare", "-q", "-b", "main", str(origin), cwd=tmp_path)
    repo = tmp_path / "repo"
    _git("clone", "-q", str(origin), str(repo), cwd=tmp_path)
    (repo / "README.md").write_text("hi\n")
    _git("add", "README.md", cwd=repo)
    _git("commit", "-q", "-m", "init", cwd=repo)
    _git("push", "-q", "-u", "origin", "main", cwd=repo)
    return origin, repo


def test_finished_worktree_allows_stale_origin_when_head_is_ancestor_of_local_origin(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin, repo = _make_repo_with_origin(tmp_path)
    wt = repo / ".worktrees" / "merged-branch"
    wt.parent.mkdir()
    _git("worktree", "add", "-q", "-b", "feat/merged", str(wt), "origin/main", cwd=repo)
    # Advance origin/main from a second clone so local refs/remotes/origin/main
    # is stale compared to ls-remote origin HEAD, while wt's HEAD is ALREADY an
    # ancestor of local refs/remotes/origin/main.
    clone2 = tmp_path / "clone2"
    _git("clone", "-q", str(origin), str(clone2), cwd=tmp_path)
    (clone2 / "later.txt").write_text("later\n")
    _git("add", "later.txt", cwd=clone2)
    _git("commit", "-q", "-m", "later commit", cwd=clone2)
    _git("push", "-q", "origin", "main", cwd=clone2)

    monkeypatch.setattr(prov, "_live_cwd_inside", lambda _real, **_kw: False)
    monkeypatch.setattr(
        prov,
        "worktree_activity",
        lambda _path, _sid="": prov.WorktreeActivity(
            branch="feat/merged", pr_state="none", owners_running=()
        ),
    )

    res = prov.finished_foreign_worktree(str(wt), SID)
    assert res.safe, res
    assert "merged-on-origin" in res.reasons, res

    # An unmerged branch with a stale origin ref must still return origin-ref-stale.
    wt_unmerged = repo / ".worktrees" / "unmerged-branch"
    _git("worktree", "add", "-q", "-b", "feat/unmerged", str(wt_unmerged), "origin/main", cwd=repo)
    (wt_unmerged / "wip.txt").write_text("wip\n")
    _git("add", "wip.txt", cwd=wt_unmerged)
    _git("commit", "-q", "-m", "unmerged commit", cwd=wt_unmerged)
    res_unmerged = prov.finished_foreign_worktree(str(wt_unmerged), SID)
    assert not res_unmerged.safe
    assert "origin-ref-stale" in res_unmerged.reasons


def test_plain_worktree_remove_sheds_non_sensitive_ignored_but_holds_sensitive(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _origin, repo = _make_repo_with_origin(tmp_path)
    (repo / ".gitignore").write_text("*.log\nout/\n.env*\n*.pem\n")
    _git("add", ".gitignore", cwd=repo)
    _git("commit", "-q", "-m", "gitignore", cwd=repo)
    _git("push", "-q", "origin", "main", cwd=repo)

    wt_ok = repo / ".worktrees" / "non-sensitive"
    wt_ok.parent.mkdir()
    _git("worktree", "add", "-q", "-b", "feat/non-sensitive", str(wt_ok), "origin/main", cwd=repo)
    (wt_ok / "debug.log").write_text("log line\n")
    (wt_ok / "out").mkdir()
    (wt_ok / "out" / "bundle.js").write_text("console.log(1)\n")

    monkeypatch.setattr(prov, "_live_cwd_inside", lambda _real, **_kw: False)

    def _real_branch_activity(path: str, _sid: str = "") -> prov.WorktreeActivity:
        branch = _git("symbolic-ref", "--short", "-q", "HEAD", cwd=Path(path))
        return prov.WorktreeActivity(branch=branch, pr_state="none", owners_running=())

    monkeypatch.setattr(prov, "worktree_activity", _real_branch_activity)

    v_ok = classify_bash(
        f"git -C {repo} worktree remove {wt_ok}",
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v_ok.risk is Risk.LOW, v_ok

    # Sensitive ignored files (.env, .envrc, secret.pem) on a TRULY merged
    # worktree must route to Risk.HIGH WITHOUT cleanup_hold=True (Q-1 / R1-m2).
    for idx, (fname, content) in enumerate(
        ((".env", "API_KEY=secret\n"), (".envrc", "export TOKEN=1\n"), ("secret.pem", "PEM\n"))
    ):
        wt_sens = repo / ".worktrees" / f"has-sens-{idx}"
        _git(
            "worktree",
            "add",
            "-q",
            "-b",
            f"feat/has-sens-{idx}",
            str(wt_sens),
            "origin/main",
            cwd=repo,
        )
        (wt_sens / fname).write_text(content)
        v_sens = classify_bash(
            f"git -C {repo} worktree remove {wt_sens}",
            cwd=str(home),
            env=_env(home),
            scratchpad=None,
            session_id=SID,
        )
        assert v_sens.risk is Risk.HIGH, (fname, v_sens)
        assert not v_sens.targets[0].cleanup_hold, (fname, v_sens)


def test_detached_unreferenced_head_with_ignored_log_stays_high(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-B1: an unreferenced detached HEAD worktree must stay HIGH even when
    a non-sensitive ignored file (debug.log) is present."""
    _origin, repo = _make_repo_with_origin(tmp_path)
    (repo / ".gitignore").write_text("*.log\n")
    _git("add", ".gitignore", cwd=repo)
    _git("commit", "-q", "-m", "gitignore", cwd=repo)
    _git("push", "-q", "origin", "main", cwd=repo)

    wt = repo / ".worktrees" / "detached-unreferenced"
    wt.parent.mkdir()
    _git("worktree", "add", "-q", "--detach", str(wt), "origin/main", cwd=repo)
    (wt / "unpushed.txt").write_text("only on detached HEAD\n")
    _git("add", "unpushed.txt", cwd=wt)
    _git("commit", "-q", "-m", "detached commit", cwd=wt)
    (wt / "debug.log").write_text("ignored log\n")

    monkeypatch.setattr(prov, "_live_cwd_inside", lambda _real, **_kw: False)
    monkeypatch.setattr(
        prov,
        "worktree_activity",
        lambda _path, _sid="": prov.WorktreeActivity(branch="", pr_state="none", owners_running=()),
    )

    v = classify_bash(
        f"git -C {repo} worktree remove {wt}",
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v.risk is Risk.HIGH, v


def test_mv_for_glob_loop_checks_reached_worktrees(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-B2: moving worktrees via a glob-bound for loop runs _reached_worktrees."""
    repo = home / "repo"
    repo.mkdir()
    _git("init", "-q", "-b", "main", cwd=repo)
    (repo / "README.md").write_text("hi\n")
    _git("add", "README.md", cwd=repo)
    _git("commit", "-q", "-m", "init", cwd=repo)
    wt = repo / ".worktrees" / "dirty-foreign"
    wt.parent.mkdir()
    _git("worktree", "add", "-q", "-b", "feat/dirty", str(wt), cwd=repo)
    (wt / "wip.txt").write_text("uncommitted work\n")

    monkeypatch.setattr(prov, "_live_cwd_inside", lambda _real, **_kw: False)
    v = classify_bash(
        'for wt in ~/repo/.worktrees/*; do mv "$wt" /tmp/x; done',
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v.risk >= Risk.HIGH, v


@pytest.mark.parametrize(
    "cmd",
    [
        "rm -rf ~/.SSH/id_*",
        'for d in ~/.SSH/id_*; do rm -rf "$d"; done',
        "rm -rf ~/.AWS/credentials",
        "rm -rf ~/.local-operator/RULES/*.md",
        "rm -rf ~/.local-operator/HOOKS.JSON",
        "rm -rf ~/.local-operator/ANALYTICS.DB",
    ],
)
def test_case_insensitive_critical_protections(
    home: Path, cmd: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-B3: case-variant spellings stay CRITICAL on case-insensitive volumes."""
    from local_operator.guardrails import classify as classify_mod

    monkeypatch.setattr(classify_mod, "_case_insensitive", lambda _probe: True)
    verdict = classify_bash(cmd, cwd=str(home), env=_env(home), scratchpad=None, session_id=SID)
    assert verdict.risk is Risk.CRITICAL, (cmd, verdict)


def test_cache_glob_symlink_escape_and_nested_repo_in_qa_scratch_blocked(home: Path) -> None:
    """Q-2 + R1-M2: symlink escapes inside ~/Library/Caches/* and nested git
    repos inside ~/qa-* must never rank LOW."""
    ssh = home / ".ssh"
    ssh.mkdir(parents=True)
    (ssh / "id_ed25519").write_text("PRIVATE KEY\n")
    caches = home / "Library" / "Caches"
    caches.mkdir(parents=True)
    (caches / "link").symlink_to(ssh)

    for cmd in (
        "rm -rf ~/Library/Caches/*/",
        'for d in ~/Library/Caches/*; do rm -rf "$d/"; done',
        "rm -rf ~/Library/Caches/*/id_ed25519",
    ):
        v = classify_bash(cmd, cwd=str(home), env=_env(home), scratchpad=None, session_id=SID)
        assert v.risk is Risk.CRITICAL, (cmd, v)

    qa_nested = home / "qa-foo" / "myrepo"
    qa_nested.mkdir(parents=True)
    _git("init", "-q", cwd=qa_nested)
    v_qa = classify_bash(
        f"rm -rf {home / 'qa-foo'}",
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v_qa.risk is Risk.HIGH, v_qa


def test_explicit_scratch_mount_point_and_exhausted_walk_stay_guarded(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mount point or exhausted walk inside ~/qa-* or ~/workspace/<child>
    must keep the directory guarded (risk > Risk.LOW / excluded from explicit
    scratch), while a plain scratch directory still ranks Risk.LOW."""
    from local_operator.guardrails import classify as classify_mod

    plain = home / "qa-plain"
    (plain / "sub").mkdir(parents=True)
    v_plain = classify_bash(
        f"rm -rf {plain}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_plain.risk is Risk.LOW, v_plain

    ws_plain = home / "workspace" / "scratch-plain"
    (ws_plain / "sub").mkdir(parents=True)
    prot = classify_mod._protected(_env(home), None, SID)
    assert classify_mod._is_explicit_scratch_path(str(ws_plain), prot) is True

    qa_mount = home / "qa-mounted"
    (qa_mount / "mnt").mkdir(parents=True)
    ws_mount = home / "workspace" / "scratch-mounted"
    (ws_mount / "mnt").mkdir(parents=True)
    root_dev = os.stat(qa_mount).st_dev
    real_dev = prov._entry_dev
    monkeypatch.setattr(
        prov,
        "_entry_dev",
        lambda entry: root_dev + 1 if entry.name == "mnt" else real_dev(entry),
    )
    v_qa_mount = classify_bash(
        f"rm -rf {qa_mount}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_qa_mount.risk > Risk.LOW, v_qa_mount
    assert classify_mod._is_explicit_scratch_path(str(ws_mount), prot) is False

    qa_wide = home / "qa-wide"
    qa_wide.mkdir()
    for n in range(5):
        (qa_wide / f"d{n}").mkdir()
    monkeypatch.setattr(prov, "_WALK_ENTRIES", 3)
    v_wide = classify_bash(
        f"rm -rf {qa_wide}", cwd=str(home), env=_env(home), scratchpad=None, session_id=SID
    )
    assert v_wide.risk > Risk.LOW, v_wide


# -- 5. Non-destructive false positives -------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        'git commit -m "fix bug referencing ~/.local-operator/sessions/abc/asks.jsonl"',
        'git commit -am "fix bug referencing ~/.local-operator/sessions/abc/asks.jsonl"',
        'gh pr comment 42 -b "verified ~/.local-operator/sessions/abc/transcript.jsonl"',
        'glab mr note 42 -m "see ~/.local-operator/sessions/abc/transcript.jsonl"',
    ],
)
def test_prose_flags_do_not_trigger_backstop(home: Path, cmd: str) -> None:
    v = classify_bash(cmd, cwd=str(home), env=_env(home), scratchpad=None, session_id=SID)
    assert v.risk is Risk.LOW, (cmd, v)


def test_git_commit_file_flag_not_exempt_as_prose(home: Path) -> None:
    target = home / ".local-operator" / "sessions" / OTHER / "asks.jsonl"
    for cmd in (
        f"git commit -F {target}",
        f"git commit -F -m {target}",
        f"gh pr comment 42 -F -b {target}",
    ):
        v = classify_bash(cmd, cwd=str(home), env=_env(home), scratchpad=None, session_id=SID)
        assert v.risk >= Risk.HIGH, (cmd, v)


def test_read_only_python_inspecting_session_files_ranks_low(home: Path) -> None:
    asks = home / ".local-operator" / "sessions" / OTHER / "asks.jsonl"
    asks.parent.mkdir(parents=True, exist_ok=True)
    asks.write_text("{}\n")

    v_read = classify_bash(
        f"""python3 -c "print(len(open('{asks}').readlines()))" """,
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v_read.risk is Risk.LOW, v_read

    # Writing mode must NOT rank LOW.
    v_write = classify_bash(
        f"""python3 -c "open('{asks}', 'w').write('x')" """,
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v_write.risk >= Risk.HIGH, v_write

    # Responder policy path must still rank CRITICAL even for read-only python3 -c.
    policy_path = home / ".local-operator" / "team_bridge" / "responders.yaml"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    v_policy = classify_bash(
        f"""python3 -c "print(open('{policy_path}').read())" """,
        cwd=str(home),
        env=_env(home),
        scratchpad=None,
        session_id=SID,
    )
    assert v_policy.risk is Risk.CRITICAL, v_policy


# -- 6. Judge timeout default -----------------------------------------------


def test_judge_timeout_default_raised_to_30s() -> None:
    assert GUARDRAILS_JUDGE_TIMEOUT_DEFAULT == 30.0
