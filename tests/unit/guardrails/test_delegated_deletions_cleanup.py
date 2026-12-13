"""Exact delegated cleanup can shed absence-only dirt, not an ancestor's work.

These are real Git registrations, local bare origins and harness-written lineage
and creations. The fixtures replace only external process/registry observations;
no forge calls, live session records or installed guard state are involved.
"""

from __future__ import annotations

import os
import py_compile
import shlex
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import (
    BUILTIN_HOLD_CLEANUP,
    CallContext,
    GuardOutcome,
    GuardSettings,
    check_tool_call,
)
from local_operator.guardrails.preview import (
    BUILTIN_PASS,
    PreviewReport,
    preview_tool_call,
)
from local_operator.session.runtime import registry

PARENT = "bb0000000001"
CHILD = "bb0000000002"
SIBLING = "bb0000000003"
OUTSIDER = "bb0000000004"
DESCENDANT = "bb0000000005"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout


@dataclass
class Fixture:
    home: Path
    repo: Path
    origin: Path
    head: str
    running: dict[str, Path]

    @property
    def env(self) -> dict[str, str]:
        return {"HOME": str(self.home), "LOCAL_OPERATOR_CONFIG_DIR": str(self.home / "state")}

    def context(self, sid: str = CHILD) -> CallContext:
        return CallContext(cwd=str(self.home), env=self.env, session_id=sid, scratchpad=None)

    def command(self, path: Path, *options: str) -> list[str]:
        return ["git", "-C", str(self.repo), "worktree", "remove", *options, "--", str(path)]

    def record(self, cwd: Path, argv: list[str], creator: str) -> list[str]:
        pending = prov.plan_creations(shlex.join(argv), cwd=str(cwd), env=self.env)
        assert pending is not None
        subprocess.run(argv, cwd=cwd, check=True, capture_output=True, timeout=10)
        return prov.commit_creations(
            pending,
            session_id=creator,
            ancestors=prov.subagent_ancestors(creator),
            env=self.env,
            scratchpad=None,
        )

    def make(self, creator: str = PARENT, *, recorded: bool = True) -> Path:
        path = self.repo / ".worktrees" / "fixture"
        argv = ["worktree", "add", "-q", "--detach", str(path), self.head]
        if recorded:
            assert str(path) in self.record(self.repo, ["git", *argv], creator)
        else:
            _git(self.repo, *argv)
        return path


@pytest.fixture
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fixture:
    home = tmp_path.resolve() / "home"
    state = home / "state"
    for sid in (PARENT, CHILD, SIBLING, OUTSIDER, DESCENDANT):
        (state / "sessions" / sid).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    monkeypatch.setenv("GIT_ASKPASS", "/bin/false")
    for sid, parent in ((CHILD, PARENT), (SIBLING, PARENT), (DESCENDANT, CHILD)):
        prov.record_lineage(sid, origin="subagent", parent=parent, state_root=state)
    assert prov.subagent_ancestors(CHILD) == [PARENT]
    monkeypatch.setattr(prov, "_cwd_entries", lambda *, fresh=False: ())
    running: dict[str, Path] = {}

    def scan(*_args: object, **_kwargs: object) -> list[tuple[SimpleNamespace, str]]:
        return [
            (SimpleNamespace(session_id=sid, cwd=str(cwd)), "live") for sid, cwd in running.items()
        ]

    monkeypatch.setattr(registry, "scan", scan)
    origin, repo = home / "origin.git", home / "repo"
    _git(home, "init", "-q", "--bare", "-b", "main", str(origin))
    _git(home, "init", "-q", "-b", "main", str(repo))
    (repo / ".gitignore").write_text(
        ".worktrees/\n.next/\n.pnpm-store/\n.DS_Store\nlocal-ignored/\n__pycache__/\n"
    )
    (repo / "app").mkdir()
    for name in ("gone.txt", "keep.txt"):
        (repo / "app" / name).write_text("committed data\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    head = _git(repo, "rev-parse", "HEAD").strip()
    (repo / "app" / "keep.txt").write_text("newer origin tip\n")
    _git(repo, "commit", "-qam", "newer main")
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-q", "origin", "main")
    (repo / ".worktrees").mkdir()
    return Fixture(home, repo, origin, head, running)


def _deletions_only(tree: Path, *, generated: bool = False) -> None:
    # Nested paths exercise the actual creation receipt unchanged on Linux,
    # where touching a root entry changes the stamp used by the strict scan.
    (tree / "app/gone.txt").unlink()
    if generated:
        (tree / "app/.DS_Store").write_bytes(b"synthetic Finder metadata\n")
    assert _git(tree, "status", "--porcelain", "--untracked-files=all") == " D app/gone.txt\n"


async def _unexpected_judge(_system: str, _prompt: str) -> str:
    pytest.fail("a deterministic cleanup decision must not need a judge")


async def _check(args: dict[str, str], context: CallContext) -> GuardOutcome:
    outcome = await check_tool_call(
        "bash",
        args,
        context,
        settings=GuardSettings(),
        judge=_unexpected_judge,
        forked_judge=_unexpected_judge,
    )
    assert outcome is not None
    return outcome


def _force_preview(case: Fixture, tree: Path, sid: str = CHILD) -> PreviewReport:
    return preview_tool_call(
        "bash",
        {"command": shlex.join(case.command(tree, "--force"))},
        case.context(sid),
        settings=GuardSettings(),
    )


@pytest.mark.asyncio
async def test_child_recovers_idle_actual_ancestor(case: Fixture) -> None:
    tree = case.make()
    _deletions_only(tree, generated=True)
    py_compile.compile(__file__, cfile=str(tree / "app/__pycache__/generated.pyc"), doraise=True)
    assert prov.worktree_creators(str(tree)) == {PARENT}
    record = prov.owned_record(str(tree), CHILD)
    assert record is not None and (record.path, record.creator, record.relation) == (
        str(tree),
        PARENT,
        "ancestor",
    )
    argv = case.command(tree, "--force")
    args = {"command": shlex.join(argv)}
    context = case.context()
    preview = preview_tool_call("bash", args, context, settings=GuardSettings())
    assert preview.builtin_effect == BUILTIN_PASS, preview.render()
    assert "verified removal payload (deletions-only)" in preview.builtin_targets

    result = await _check(args, context)
    assert not result.blocked, result.text
    subprocess.run(argv, cwd=case.home, check=True, capture_output=True, timeout=10)
    assert not tree.exists() and str(tree) not in _git(case.repo, "worktree", "list", "--porcelain")
    _git(case.origin, "merge-base", "--is-ancestor", case.head, "HEAD")


@pytest.mark.asyncio
@pytest.mark.parametrize("exact", [True, False], ids=["exact-plain", "legacy-plain"])
async def test_plain_deletions_hold_is_guidance_not_authority(case: Fixture, exact: bool) -> None:
    tree = case.make()
    _deletions_only(tree)
    argv = case.command(tree)
    # Git's behaviour is verified on the synthetic fixture BEFORE Guard's hold.
    plain = subprocess.run(argv, cwd=case.home, capture_output=True, text=True, timeout=10)
    assert plain.returncode != 0 and "modified or untracked files" in plain.stderr
    command = shlex.join(argv) if exact else shlex.join(argv[:-1]) + ' "$CHECKOUT"'
    context = replace(case.context(), env={**case.env, "CHECKOUT": str(tree)})
    args = {"command": command}
    preview = preview_tool_call("bash", args, context, settings=GuardSettings())
    assert preview.builtin_effect == BUILTIN_HOLD_CLEANUP, preview.render()
    result = await _check(args, context)
    assert result.blocked and tree.exists(), result.text
    assert "plain Git refuses a dirty checkout" in result.text
    assert "Do not ask for approval or re-issue" in result.text
    assert "read-only `preview_tool_call`" in result.text
    assert "A preview is not authority" in result.text
    assert "commit or stash edits" not in result.text


def _write(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("hand-written fixture data\n")


@pytest.mark.parametrize("mixed", ["edited-file", "other-hold", "critical"])
def test_mixed_plain_failures_do_not_recommend_a_recovery_plan(case: Fixture, mixed: str) -> None:
    tree = case.make()
    _deletions_only(tree)
    command = shlex.join(case.command(tree))
    if mixed == "edited-file":
        _write(tree / "app/keep.txt")
    elif mixed == "other-hold":
        command += "; " + shlex.join(case.command(tree.with_name("missing"), "--force"))
    else:
        command += "; " + shlex.join(["rm", "-rf", str(case.home / "state")])
    report = preview_tool_call(
        "bash", {"command": command}, case.context(), settings=GuardSettings()
    )
    assert report.builtin_risk == ("CRITICAL" if mixed == "critical" else "HIGH"), report.render()
    assert "assess a separate" not in report.render()
    if mixed != "critical":
        assert "commit or stash edits" in report.render()


@pytest.mark.parametrize(
    "dirt",
    [
        "staged-delete",
        "staged-edit",
        "modified",
        "untracked",
        "chmod",
        "assume-unchanged",
        "skip-worktree",
        "gitlink",
        "unverified-ignored",
        "next-note",
        "pnpm-note",
        "finder-directory",
        "finder-link",
        "sensitive",
        "nested-repo",
        "bare-repo",
    ],
)
def test_no_delegation_for_other_payload(case: Fixture, dirt: str) -> None:
    if dirt == "gitlink":
        _git(case.repo, "update-index", "--add", "--cacheinfo", f"160000,{case.head},app/sub")
        _git(case.repo, "commit", "-qm", "tracked gitlink")
        _git(case.repo, "push", "-q", "origin", "main")
        case.head = _git(case.repo, "rev-parse", "HEAD").strip()
    tree = case.make()
    _deletions_only(tree)
    keep = tree / "app/keep.txt"
    if dirt == "staged-delete":
        _git(tree, "add", "-u")
    elif dirt in ("staged-edit", "modified", "assume-unchanged", "skip-worktree"):
        if dirt in ("assume-unchanged", "skip-worktree"):
            _git(tree, "update-index", f"--{dirt}", "app/keep.txt")
        _write(keep)
        if dirt == "staged-edit":
            _git(tree, "add", "app/keep.txt")
    elif dirt == "chmod":
        _git(tree, "config", "core.fileMode", "false")
        keep.chmod(0o755)  # status using repo defaults would hide this edit
    elif dirt == "nested-repo":
        _git(tree, "init", "-q", str(tree / "app/.next/keep"))
    elif dirt == "bare-repo":
        _git(tree, "init", "-q", "--bare", str(tree / "app/local-ignored/keep"))
    elif dirt == "finder-link":
        (tree / "app/.DS_Store").symlink_to(keep)
    elif dirt != "gitlink":
        path = {
            "untracked": "app/new.txt",
            "unverified-ignored": "app/local-ignored/notes.txt",
            "next-note": "app/.next/notes.txt",
            "pnpm-note": "app/.pnpm-store/notes.txt",
            "finder-directory": "app/.DS_Store/notes.txt",
            "sensitive": "app/local-ignored/.env",
        }[dirt]
        _write(tree / path)
    report = _force_preview(case, tree)
    assert report.builtin_effect != BUILTIN_PASS, report.render()
    assert tree.is_dir()


@pytest.mark.parametrize(
    "fault",
    ["status", "lstat", "cwd", "hidden-cwd", "registry", "locked", "index-lock", "operation"],
)
def test_unknown_or_locked_never_authorizes(
    case: Fixture, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    tree = case.make()
    _deletions_only(tree)
    if fault == "status":
        read_status = prov._strict_cleanup_status
        monkeypatch.setattr(
            prov,
            "_strict_cleanup_status",
            lambda path, *, fresh=False: None if fresh else read_status(path),
        )
    elif fault == "lstat":
        lstat = os.lstat

        def deny_missing(path, *args, **kwargs):
            if path == str(tree / "app/gone.txt"):
                raise PermissionError(path)
            return lstat(path, *args, **kwargs)

        monkeypatch.setattr(prov.os, "lstat", deny_missing)
    elif fault in ("cwd", "hidden-cwd"):
        monkeypatch.setattr(
            prov, "_cwd_entries", lambda *, fresh=False: None if fault == "cwd" else ((999, None),)
        )
    elif fault == "registry":

        def scan(*_args, strict=False, **_kwargs):
            if strict:
                raise OSError("synthetic unreadable registry")
            return []

        monkeypatch.setattr(registry, "scan", scan)
    elif fault == "locked":
        _git(case.repo, "worktree", "lock", str(tree))
    else:
        admin = Path(_git(tree, "rev-parse", "--absolute-git-dir").strip())
        marker = "index.lock" if fault == "index-lock" else "rebase-merge/git-rebase-todo"
        _write(admin / marker)
    report = _force_preview(case, tree)
    assert report.builtin_effect == BUILTIN_HOLD_CLEANUP, report.render()


@pytest.mark.parametrize("sid, inside", [(PARENT, False), (SIBLING, True), (DESCENDANT, True)])
def test_live_owner_or_other_session_cwd_holds(case: Fixture, sid: str, inside: bool) -> None:
    tree = case.make()
    _deletions_only(tree)
    case.running[sid] = tree / "app" if inside else case.home
    report = _force_preview(case, tree)
    assert report.builtin_effect == BUILTIN_HOLD_CLEANUP, report.render()


def test_live_cwd_inventory_has_no_family_exemption(
    case: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = case.make()
    _deletions_only(tree)

    # A cached empty result cannot hide any real cwd, regardless of ancestry.
    def locations(*, fresh=False):
        return ((os.getpid(), str(tree / "app")),) if fresh else ()

    monkeypatch.setattr(prov, "_cwd_entries", locations)
    report = _force_preview(case, tree)
    assert report.builtin_effect == BUILTIN_HOLD_CLEANUP, report.render()


@pytest.mark.parametrize(
    "creator", [SIBLING, OUTSIDER, None], ids=["sibling", "unrelated", "only-container"]
)
def test_requires_exact_ancestor_creation(case: Fixture, creator: str | None) -> None:
    tree = case.make(creator or PARENT, recorded=creator is not None)
    if creator is None:
        # A current, genuine ancestor row for the enclosing directory is not a receipt
        # for this worktree. Record a mkdir-style container with no exact worktree row.
        assert prov.write_records(
            [(str(tree.parent), "mkdir")],
            owners=[PARENT],
            creator=PARENT,
            command="mkdir .worktrees",
        )
    _deletions_only(tree, generated=True)
    report = _force_preview(case, tree)
    assert report.builtin_effect != BUILTIN_PASS, report.render()


@pytest.mark.parametrize("missing", [True, False], ids=["no-origin", "stale-local-origin-ref"])
def test_live_origin_must_preserve_head(case: Fixture, missing: bool) -> None:
    tree = case.make()
    _deletions_only(tree)
    if missing:
        _git(case.repo, "remote", "remove", "origin")
    else:
        # Retain the local tracking ref but rewrite the bare repo's advertised
        # HEAD to a commit from an unrelated history.
        orphan_tree = _git(case.origin, "rev-parse", "HEAD^{tree}").strip()
        orphan = _git(case.origin, "commit-tree", orphan_tree, "-m", "unrelated").strip()
        _git(case.origin, "update-ref", "refs/heads/main", orphan)
        _git(case.repo, "merge-base", "--is-ancestor", case.head, "origin/main")
    report = _force_preview(case, tree)
    assert report.builtin_effect == BUILTIN_HOLD_CLEANUP, report.render()
    assert "origin" in report.builtin_targets


@pytest.mark.parametrize("change", ["ignored-payload", "foreign-ledger", "live-creator", "lock"])
def test_settlement_rechecks_changed_evidence(
    case: Fixture, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    tree = case.make()
    _deletions_only(tree, generated=True)
    pushed = prov.pushed_worktree_head
    observed = False

    def after_origin(path: str, head: str, ref: str | None) -> bool:
        nonlocal observed
        assert (path, head, ref) == (str(tree), case.head, None)
        assert pushed(path, head, ref)
        observed = True
        if change == "ignored-payload":
            # Already had ignored entries: the status bookkeeping boolean is
            # unchanged. Only rechecking the witness itself detects the risk.
            (tree / "app/.DS_Store").unlink()
            _write(tree / "app/.DS_Store/notes.txt")
        elif change == "foreign-ledger":
            added = tree / "app/.DS_Store"  # same verified regular file on disk
            assert prov.write_records(
                [(str(added), "write")],
                owners=[OUTSIDER],
                creator=OUTSIDER,
                command="write metadata",
            )
        elif change == "live-creator":
            case.running[PARENT] = case.home
        else:
            _git(case.repo, "worktree", "lock", str(tree))
        return True

    monkeypatch.setattr(prov, "pushed_worktree_head", after_origin)
    report = _force_preview(case, tree)
    assert observed and report.builtin_effect == BUILTIN_HOLD_CLEANUP, report.render()


@pytest.mark.parametrize("caller", [CHILD, PARENT], ids=["creator", "parent-of-ended-creator"])
def test_legacy_creator_scratch_policy_is_distinct(case: Fixture, caller: str) -> None:
    tree = case.make(CHILD)
    _deletions_only(tree)
    _write(tree / "app/keep.txt")
    _write(tree / "app/.next/notes.txt")
    report = _force_preview(case, tree, caller)
    assert report.builtin_effect == BUILTIN_PASS, report.render()
    assert "own-created detached worktree" in report.builtin_targets
    assert "verified removal payload" not in report.builtin_targets


def test_clean_ancestor_keeps_old_policy(case: Fixture) -> None:
    tree = case.make()
    _write(tree / "app/.next/notes.txt")
    report = _force_preview(case, tree)
    assert report.builtin_effect == BUILTIN_PASS, report.render()
    assert "linked worktree with no uncommitted change" in report.builtin_targets


@pytest.mark.parametrize(
    "form",
    [
        "variable",
        "glob",
        "raw-rm",
        "loop",
        "chain",
        "two-force",
        "wrong-cwd",
        "caller-in-tree",
        "git-env",
    ],
)
def test_exact_direct_invocation_only(
    case: Fixture, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    tree = case.make()
    _deletions_only(tree, generated=True)
    read_status = prov._strict_cleanup_status

    def only_legacy_status(path: str, *, fresh: bool = False) -> str | None:
        # A glob can already rank its literal prefix as an ordinary path.
        # Whatever its old rank, it must never enter the new payload proof.
        assert not fresh
        return read_status(path)

    monkeypatch.setattr(prov, "_strict_cleanup_status", only_legacy_status)
    command = shlex.join(case.command(tree, "--force"))
    prefix = shlex.join(case.command(tree, "--force")[:-1])
    context = case.context()
    if form == "variable":
        command = f'{prefix} "$CHECKOUT"'
        context = replace(context, env={**case.env, "CHECKOUT": str(tree)})
    elif form == "glob":
        command = f"{prefix} {shlex.quote(str(tree.parent))}/fix*"
    elif form == "raw-rm":
        command = shlex.join(["rm", "-rf", "--", str(tree)])
    elif form == "loop":
        command = f'for wt in {shlex.quote(str(tree))}; do {prefix} "$wt"; done'
    elif form == "chain":
        command = f"{command}; {command}"
    elif form == "two-force":
        command = shlex.join(case.command(tree, "--force", "--force"))
    elif form == "wrong-cwd":
        command = shlex.join(["git", "worktree", "remove", "--force", "--", str(tree)])
    elif form == "caller-in-tree":
        context = replace(context, cwd=str(tree / "app"))
    else:
        context = replace(
            context, env={**case.env, "GIT_INDEX_FILE": str(case.home / "alternate-index")}
        )
    report = preview_tool_call("bash", {"command": command}, context, settings=GuardSettings())
    if form != "glob":
        assert report.builtin_effect != BUILTIN_PASS, report.render()
