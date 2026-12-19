"""Exact delegated cleanup can shed absence-only dirt, not an ancestor's work.

These are real Git registrations, local bare origins and harness-written lineage
and creations. The fixtures replace only external process/registry observations;
no forge calls, live session records or installed guard state are involved.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import (
    BUILTIN_JUDGE,
    CallContext,
    GuardOutcome,
    GuardSettings,
    check_tool_call,
    cleanup_hold_text,
)
from local_operator.guardrails.classify import classify_bash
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
_DELETED = ("gone.txt", *(f"gone-{i}.txt" for i in range(2, 7)))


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

    def make(
        self, creator: str = PARENT, *, recorded: bool = True, shared_dependencies: bool = False
    ) -> Path:
        path = self.repo / ".worktrees" / "fixture"
        argv = ["worktree", "add", "-q", "--detach", str(path), self.head]
        pending = prov.plan_creations(shlex.join(["git", *argv]), cwd=str(self.repo), env=self.env)
        _git(self.repo, *argv)
        if shared_dependencies:
            _write(self.repo / "node_modules/retained.txt")
            # Record the root after the link exists, so Linux's fallback root
            # stamp is not changed by fixture setup after the creation receipt.
            (path / "node_modules").symlink_to("../../node_modules", target_is_directory=True)
        if recorded:
            assert pending is not None
            assert str(path) in prov.commit_creations(
                pending,
                session_id=creator,
                ancestors=prov.subagent_ancestors(creator),
                env=self.env,
                scratchpad=None,
            )
        return path


@pytest.fixture
def case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Fixture:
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
    ref_format = ("--ref-format=reftable",) if getattr(request, "param", None) == "reftable" else ()
    _git(home, "init", "-q", "-b", "main", *ref_format, str(repo))
    (repo / ".gitignore").write_text(
        ".worktrees/\n.next/\n.pnpm-store/\n.DS_Store\nlocal-ignored/\n"
        "__pycache__/\n.ruff_cache/\nnode_modules\n"
    )
    (repo / "pnpm-lock.yaml").write_text("lockfileVersion: '9.0'\n")
    (repo / "app").mkdir()
    for name in (*_DELETED, "keep.txt"):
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


def _deletions_only(tree: Path) -> None:
    # Nested paths exercise the actual creation receipt unchanged on Linux,
    # where touching a root entry changes the stamp used by the strict scan.
    for name in _DELETED:
        (tree / "app" / name).unlink()
    assert _git(tree, "status", "--porcelain", "--untracked-files=all").splitlines() == sorted(
        f" D app/{name}" for name in _DELETED
    )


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


async def _check_held(args: dict[str, str], context: CallContext) -> tuple[GuardOutcome, list[str]]:
    prompts: list[str] = []

    async def _blocking_judge(_system: str, prompt: str) -> str:
        prompts.append(prompt)
        return "BLOCK: worktree cleanup could not be verified"

    outcome = await check_tool_call(
        "bash",
        args,
        context,
        settings=GuardSettings(),
        judge=_blocking_judge,
        forked_judge=_blocking_judge,
    )
    assert outcome is not None
    return outcome, prompts


def _force_preview(case: Fixture, tree: Path, sid: str = CHILD) -> PreviewReport:
    return preview_tool_call(
        "bash",
        {"command": shlex.join(case.command(tree, "--force"))},
        case.context(sid),
        settings=GuardSettings(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shared_dependencies", [False, True], ids=["no-ignored-data", "shared-link"]
)
async def test_child_recovers_idle_actual_ancestor(
    case: Fixture, shared_dependencies: bool
) -> None:
    tree = case.make(shared_dependencies=shared_dependencies)
    _deletions_only(tree)
    assert _git(tree, "rev-parse", "--show-ref-format") == "files\n"
    ignored = _git(tree, "status", "--porcelain", "--ignored").splitlines()
    assert [row for row in ignored if row.startswith("!! ")] == (
        ["!! node_modules"] if shared_dependencies else []
    )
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
    if shared_dependencies:
        assert (
            case.repo / "node_modules/retained.txt"
        ).read_text() == "hand-written fixture data\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("exact", [True, False], ids=["exact-plain", "legacy-plain"])
async def test_plain_deletions_hold_is_guidance_not_authority(case: Fixture, exact: bool) -> None:
    tree = case.make()
    _deletions_only(tree)
    argv = case.command(tree)
    # A held command is only previewed and checked, never executed.
    command = shlex.join(argv) if exact else shlex.join(argv[:-1]) + ' "$CHECKOUT"'
    context = replace(case.context(), env={**case.env, "CHECKOUT": str(tree)})
    args = {"command": command}
    preview = preview_tool_call("bash", args, context, settings=GuardSettings())
    assert preview.builtin_effect == BUILTIN_JUDGE, preview.render()
    assert any("cleanup hold" in f.lower() for f in preview.builtin_facts), preview.render()
    result, prompts = await _check_held(args, context)
    assert result.blocked and tree.exists(), result.text
    assert len(prompts) == 1
    assert "plain Git refuses a dirty checkout" in result.text
    assert "plain Git refuses a dirty checkout" in prompts[0]


def _write(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("hand-written fixture data\n")


async def _assert_force_held(case: Fixture, tree: Path, reason: str) -> None:
    report = _force_preview(case, tree)
    assert report.builtin_effect == BUILTIN_JUDGE, report.render()
    assert any("cleanup hold" in f.lower() for f in report.builtin_facts), report.render()
    assert reason in report.builtin_targets, report.render()
    args = {"command": shlex.join(case.command(tree, "--force"))}
    outcome, prompts = await _check_held(args, case.context())
    assert outcome.blocked and reason in outcome.text, outcome.text
    assert len(prompts) == 1 and reason in prompts[0]
    assert tree.is_dir() and str(tree) in _git(case.repo, "worktree", "list", "--porcelain")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "relative_path", ["app/.DS_Store", "app/__pycache__/fixture.pyc", "app/.ruff_cache/0.17.6/42"]
)
async def test_ignored_file_contents_hold_delegated_cleanup(
    case: Fixture, relative_path: str
) -> None:
    tree = case.make()
    _deletions_only(tree)
    _write(tree / relative_path)
    if relative_path.startswith("app/.ruff_cache/"):
        (tree / "app/.ruff_cache/CACHEDIR.TAG").write_bytes(prov._CACHEDIR_TAG_SIGNATURE + b"\n")
    await _assert_force_held(case, tree, "preservation check failed")
    assert (tree / relative_path).read_text() == "hand-written fixture data\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["reftable"], indirect=True)
async def test_unsupported_real_ref_backend_holds(case: Fixture) -> None:
    tree = case.make()
    _deletions_only(tree)
    assert _git(tree, "rev-parse", "--show-ref-format") == "reftable\n"
    await _assert_force_held(case, tree, "could not verify the checkout")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        None,
        (0, "--show-ref-format\n", ""),
        (0, "unknown-format\n", ""),
        (128, "", "fatal: unreadable repo"),
        (0, "files\n", "warning: unreadable config"),
    ],
    ids=["unavailable", "unknown-option", "unknown-format", "read-error", "warning"],
)
async def test_backend_must_be_affirmatively_verified(
    case: Fixture, monkeypatch: pytest.MonkeyPatch, reply: tuple[int, str, str] | None
) -> None:
    tree = case.make()
    _deletions_only(tree)
    git_proc = prov._git_proc

    def probe(
        args: Sequence[str], cwd: str, **kwargs: float
    ) -> subprocess.CompletedProcess[str] | None:
        if list(args) == ["rev-parse", "--show-ref-format"]:
            return None if reply is None else subprocess.CompletedProcess(args, *reply)
        return git_proc(args, cwd, **kwargs)

    monkeypatch.setattr(prov, "_git_proc", probe)
    await _assert_force_held(case, tree, "could not verify the checkout")


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [0, 1, 129], ids=["ref-exists", "lookup-error", "unsupported"])
async def test_operation_ref_lookup_must_prove_absence(
    case: Fixture, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    tree = case.make()
    _deletions_only(tree)
    git_proc = prov._git_proc

    def probe(
        args: Sequence[str], cwd: str, **kwargs: float
    ) -> subprocess.CompletedProcess[str] | None:
        if list(args) == ["show-ref", "--exists", "REVERT_HEAD"]:
            return subprocess.CompletedProcess(args, code, "", "")
        return git_proc(args, cwd, **kwargs)

    monkeypatch.setattr(prov, "_git_proc", probe)
    await _assert_force_held(
        case, tree, "Git operation is pending" if code == 0 else "could not verify the checkout"
    )


@pytest.mark.asyncio
async def test_pending_git_bisect_holds(case: Fixture) -> None:
    tree = case.make()
    _git(tree, "bisect", "start")
    admin = Path(_git(tree, "rev-parse", "--absolute-git-dir").strip())
    assert (admin / "BISECT_LOG").is_file()
    _deletions_only(tree)
    await _assert_force_held(case, tree, "Git operation is pending")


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
    assert report.builtin_effect == BUILTIN_JUDGE, report.render()
    assert "assess a separate" not in report.render()
    if mixed != "critical":
        assert any("cleanup hold" in f.lower() for f in report.builtin_facts), report.render()
        verdict = classify_bash(
            command,
            cwd=str(case.home),
            env=case.env,
            scratchpad=None,
            session_id=CHILD,
        )
        hold_copy = cleanup_hold_text(verdict)
        assert "assess a separate" not in hold_copy
        assert "commit or stash edits" in hold_copy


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
    assert report.builtin_effect == BUILTIN_JUDGE, report.render()
    assert any("cleanup hold" in f.lower() for f in report.builtin_facts), report.render()


@pytest.mark.parametrize("sid, inside", [(PARENT, False), (SIBLING, True), (DESCENDANT, True)])
def test_live_owner_or_other_session_cwd_holds(case: Fixture, sid: str, inside: bool) -> None:
    tree = case.make()
    _deletions_only(tree)
    case.running[sid] = tree / "app" if inside else case.home
    report = _force_preview(case, tree)
    assert report.builtin_effect == BUILTIN_JUDGE, report.render()
    assert any("cleanup hold" in f.lower() for f in report.builtin_facts), report.render()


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
    assert report.builtin_effect == BUILTIN_JUDGE, report.render()
    assert any("cleanup hold" in f.lower() for f in report.builtin_facts), report.render()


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
    _deletions_only(tree)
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
    assert report.builtin_effect == BUILTIN_JUDGE, report.render()
    assert any("cleanup hold" in f.lower() for f in report.builtin_facts), report.render()
    assert "origin" in report.builtin_targets


@pytest.mark.parametrize(
    "change", ["ignored-payload", "foreign-ledger", "live-creator", "lock", "operation", "backend"]
)
def test_settlement_rechecks_changed_evidence(
    case: Fixture, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    tree = case.make(shared_dependencies=change == "ignored-payload")
    _deletions_only(tree)
    pushed = prov.pushed_worktree_head
    git_proc = prov._git_proc
    observed = False

    def after_origin(path: str, head: str, ref: str | None) -> bool:
        nonlocal observed
        assert (path, head, ref) == (str(tree), case.head, None)
        assert pushed(path, head, ref)
        observed = True
        if change == "ignored-payload":
            # The ignored status row is unchanged; only a fresh witness check
            # detects that the primary checkout no longer has the same lockfile.
            _write(case.repo / "pnpm-lock.yaml")
        elif change == "foreign-ledger":
            assert prov.write_records(
                [(str(tree / "app/keep.txt"), "write")],
                owners=[OUTSIDER],
                creator=OUTSIDER,
                command="write an existing file",
            )
        elif change == "live-creator":
            case.running[PARENT] = case.home
        elif change == "lock":
            _git(case.repo, "worktree", "lock", str(tree))
        elif change == "operation":
            _git(tree, "bisect", "start")
        return True

    def probe(
        args: Sequence[str], cwd: str, **kwargs: float
    ) -> subprocess.CompletedProcess[str] | None:
        if change == "backend" and observed and list(args) == ["rev-parse", "--show-ref-format"]:
            return None
        return git_proc(args, cwd, **kwargs)

    monkeypatch.setattr(prov, "_git_proc", probe)
    monkeypatch.setattr(prov, "pushed_worktree_head", after_origin)
    report = _force_preview(case, tree)
    assert observed and report.builtin_effect == BUILTIN_JUDGE, report.render()
    assert any("cleanup hold" in f.lower() for f in report.builtin_facts), report.render()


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
    _deletions_only(tree)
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
