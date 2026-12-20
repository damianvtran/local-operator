"""Removing a symlink this session created (q1029 incident, remote node 0.101.44).

A session made ``ln -s <its scratchpad> ~/q1029`` as a short TMPDIR alias; a
later ``rm ~/q1029`` was refused with "the safety check's approval could not
be verified for <scratchpad>": the ln was never recorded, and the target was
ranked and verified on the POINTEE's realpath, which the creating call's
citation can never cover. ``rm LINK`` removes only the link entry.

HOME is laid out like a Linux node (``<tmp>/home/ec2-user``) with its own
state root and synthetic session ids; nothing touches the operator's dirs.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.guardrails import evidence as ev_mod
from local_operator.guardrails import provenance as prov
from local_operator.guardrails.check import (
    CallContext,
    GuardSettings,
    build_delete_case,
    check_tool_call,
)
from local_operator.guardrails.classify import Risk, classify_bash
from local_operator.guardrails.resolve import resolve_command
from local_operator.harness.types import Message, ToolCall, Usage

SID = "aaaaaaaaaaaa"
OTHER = "cccccccccccc"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home" / "ec2-user"
    state = home / ".local-operator"
    for sid in (SID, OTHER):
        (state / "sessions" / sid / "scratchpad").mkdir(parents=True)
    (state / "config.yml").write_text("version: 1\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(state))
    for key in [k for k in os.environ if k.startswith(("CMUX_", "GIT_"))]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    ev_mod._TREE_CACHE.clear()
    return home


def _env(home: Path) -> dict[str, str]:
    return {"HOME": str(home), "LOCAL_OPERATOR_CONFIG_DIR": str(home / ".local-operator")}


def _pad(home: Path, sid: str = SID) -> str:
    return str(home / ".local-operator" / "sessions" / sid / "scratchpad")


def _run(home: Path, command: str, sid: str = SID) -> list[str]:
    """Run ``command`` for real between the loop's plan/commit hooks."""
    pending = prov.plan_creations(command, cwd=str(home), env=_env(home))
    subprocess.run(["bash", "-c", command], cwd=home, check=True, env={**os.environ})
    if pending is None:
        return []
    return prov.commit_creations(
        pending, session_id=sid, env=_env(home), scratchpad=_pad(home, sid)
    )


def _verdict(home: Path, command: str, sid: str = SID):
    return classify_bash(
        command, cwd=str(home), env=_env(home), scratchpad=_pad(home, sid), session_id=sid
    )


class _Judge:
    def __init__(self, answer: str = "ALLOW evidence=e1") -> None:
        self.answer = answer
        self.prompts: list[str] = []

    async def __call__(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer


def _history(command: str, at: float) -> list[Any]:
    call = Message(
        role="assistant",
        tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": command})],
        usage=Usage(at_ms=int(at * 1000)),
    )
    return [call, Message(role="tool", tool_call_id="c1", content=[])]


def _ctx(home: Path, command: str, history: list[Any] | None = None) -> CallContext:
    history = history or []
    return CallContext(
        cwd=str(home),
        env=_env(home),
        scratchpad=_pad(home),
        session_id=SID,
        intent="remove my TMPDIR alias",
        operator=prov.operator_brief(history, session_id=SID, cited=(command,)),
        messages=history,
    )


async def _check(home: Path, command: str, judge: _Judge | None, history: list[Any] | None = None):
    return await check_tool_call(
        "bash",
        {"command": command},
        _ctx(home, command, history),
        judge=judge,
        settings=GuardSettings(),
    )


def _link_cmd(home: Path, name: str = "q1029", flags: str = "-s") -> str:
    return f"ln {flags} {_pad(home)} {home / name}"


# -- resolver ----------------------------------------------------------------------


def test_resolver_records_only_the_two_operand_link_form(tmp_path: Path) -> None:
    def kinds(cmd: str) -> list[tuple[str, str | None]]:
        res = resolve_command(cmd, cwd=str(tmp_path), env={}, home=str(tmp_path))
        return [(c.kind, c.path) for c in res.created]

    assert kinds("ln -s /a b") == [("symlink", str(tmp_path / "b"))]
    assert kinds("ln -sfn /a b") == [("symlink", str(tmp_path / "b"))]
    assert kinds("ln /a b") == []  # a hard link is a file, not this rule's concern
    assert kinds("ln -s /a d/") == []  # placed INSIDE d
    assert kinds("ln -s -t d /a") == []
    assert kinds("ln -s /a /b d") == []


# -- the incident, end to end ---------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("precheck", [False, True])
async def test_own_link_removal_is_allowed_without_a_judge(home: Path, precheck: bool) -> None:
    time.sleep(2.1)  # the pad predates the ln call's window, as in the incident
    assert _run(home, _link_cmd(home)) == [str(home / "q1029")]
    rm = "rm $HOME/q1029"
    if precheck:
        rm = f'[ "$(readlink $HOME/q1029)" = "{_pad(home)}" ] && {rm}'
    verdict = _verdict(home, rm)
    assert verdict.risk is Risk.LOW
    assert "a symlink created by this session (symlink" in verdict.targets[0].reason
    judge = _Judge()
    outcome = await _check(home, rm, judge)
    assert outcome is None or not outcome.blocked
    assert judge.prompts == []


@pytest.mark.asyncio
async def test_history_alone_settles_own_link_on_the_link_not_the_pointee(home: Path) -> None:
    """No ledger row (e.g. the write failed): the cited ln call covers the LINK."""
    time.sleep(2.1)
    start = time.time()
    subprocess.run(["bash", "-c", _link_cmd(home)], check=True)
    judge = _Judge()
    outcome = await _check(home, "rm -f $HOME/q1029", judge, _history(_link_cmd(home), start))
    assert outcome is not None and not outcome.blocked and judge.prompts == []
    assert any(f"{home / 'q1029'} created by call c1" in w for w in outcome.warnings)


@pytest.mark.asyncio
async def test_foreign_link_stays_judged_and_unverifiable_citation_refuses(home: Path) -> None:
    os.symlink(_pad(home, OTHER), home / "q1029")
    rec = prov.write_records(
        [(str(home / "q1029"), "symlink")], owners=[OTHER], creator=OTHER, command="ln -s"
    )
    assert rec
    verdict = _verdict(home, "rm $HOME/q1029")
    assert verdict.risk is Risk.HIGH
    assert "a symlink at the top level of the home directory" in verdict.targets[0].reason
    # DeleteCase.verify pins that an unverifiable citation fails on the LINK path.
    case = build_delete_case(verdict, _ctx(home, "rm $HOME/q1029"))
    basis, missing = case.verify("ALLOW evidence=e1")
    assert not basis and str(home / "q1029") in missing
    # Runtime triage routes the foreign link facts to the context-free judge.
    judge = _Judge("BLOCK: foreign symlink")
    outcome = await _check(home, "rm $HOME/q1029", judge)
    assert outcome is not None and outcome.blocked
    assert len(judge.prompts) == 1
    assert str(home / "q1029") in judge.prompts[0]
    assert "only the link is removed" in outcome.text
    no_judge = await _check(home, "rm $HOME/q1029", None)
    assert no_judge is not None and no_judge.blocked


def test_link_spellings_never_include_the_pointee(home: Path) -> None:
    # #3793's flake: re-casing the link entry opened it, so the pointee's
    # path became a "spelling" and ``_rank`` returned whichever reason the
    # set yielded first ("another session's files" on some hash seeds).
    from local_operator.guardrails.classify import _link_spellings

    os.symlink(_pad(home, OTHER), home / "q1029")
    link = prov.link_path(str(home / "q1029"))
    spelled = _link_spellings(str(home / "q1029"), link)
    real_pointee = os.path.realpath(_pad(home, OTHER))
    pointees = (real_pointee, _pad(home, OTHER))
    assert not any(s.startswith(pointees) for s in spelled)
    assert link in spelled


def test_spelling_order_is_stable_and_lexical_first() -> None:
    from local_operator.guardrails.classify import _spelling_order

    spelled = {"/z/real", "/a/Cased", "/m/typed"}
    # Python's set order varies with PYTHONHASHSEED; the order must not.
    assert _spelling_order("/m/typed", spelled) == ["/m/typed", "/a/Cased", "/z/real"]
    assert _spelling_order("/m/typed", set(reversed(sorted(spelled)))) == [
        "/m/typed",
        "/a/Cased",
        "/z/real",
    ]


@pytest.mark.asyncio
async def test_trailing_slash_ranks_and_verifies_the_pointee(home: Path) -> None:
    time.sleep(2.1)
    start = time.time()
    _run(home, _link_cmd(home))
    rm = "rm -r $HOME/q1029/"
    verdict = _verdict(home, rm)
    assert verdict.risk is Risk.HIGH
    assert verdict.targets[0].reason == "a top-level directory of the home directory"
    history = _history(_link_cmd(home), start)
    case = build_delete_case(verdict, _ctx(home, rm, history))
    basis, missing = case.verify("ALLOW evidence=e1")
    assert not basis and os.path.realpath(_pad(home)) in missing
    judge = _Judge("BLOCK: trailing slash targets the pointee directory")
    outcome = await _check(home, rm, judge, history)
    assert outcome is not None and outcome.blocked
    assert len(judge.prompts) == 1
    assert os.path.realpath(_pad(home)) in judge.prompts[0]
    assert str(home / "q1029") in outcome.text
    assert _verdict(home, "rm -rf $HOME/q1029/.").risk is Risk.HIGH


def test_link_replaced_by_a_directory_is_not_owned(home: Path) -> None:
    _run(home, _link_cmd(home))
    assert prov.owned_link(str(home / "q1029"), SID) is not None
    os.remove(home / "q1029")
    (home / "q1029").mkdir()
    assert prov.owned_link(str(home / "q1029"), SID) is None
    assert prov.owned_record(str(home / "q1029"), SID) is None
    assert _verdict(home, "rm -rf $HOME/q1029").risk is Risk.HIGH


def test_link_row_never_covers_the_pointee_or_paths_below(home: Path) -> None:
    _run(home, _link_cmd(home))
    assert prov.owned_record(_pad(home), SID) is None
    assert prov.owned_record(str(home / "q1029" / "x"), SID) is None


def test_ln_sf_overwrite_records_the_new_link(home: Path) -> None:
    os.symlink("/nonexistent-old", home / "alias")  # someone else's, unrecorded
    assert _verdict(home, "rm $HOME/alias").risk is Risk.HIGH
    assert _run(home, f"ln -sfn {_pad(home)} {home / 'alias'}") == [str(home / "alias")]
    assert _verdict(home, "rm $HOME/alias").risk is Risk.LOW
    # ``ln -sf`` through a link to a DIRECTORY (no -n) makes its link inside
    # the pointee: the alias entry is unchanged, so nothing is recorded for it.
    os.remove(home / "alias")
    (home / "real").mkdir()
    os.symlink(home / "real", home / "alias")
    assert _run(home, f"ln -sf /x {home / 'alias'}") == []
    assert _verdict(home, "rm $HOME/alias").risk is Risk.HIGH


def test_critical_link_paths_stay_critical_whoever_made_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home" / "ec2-user"
    real_state = tmp_path / "data" / "lop"
    (real_state / "sessions" / SID / "scratchpad").mkdir(parents=True)
    home.mkdir(parents=True)
    os.symlink(real_state, home / ".local-operator")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(real_state))
    env = {"HOME": str(home), "LOCAL_OPERATOR_CONFIG_DIR": str(real_state)}
    pad = str(real_state / "sessions" / SID / "scratchpad")
    for cmd in ("rm ~/.local-operator", "unlink ~/.local-operator", "rm -rf ~/.local-op*"):
        verdict = classify_bash(cmd, cwd=str(home), env=env, scratchpad=pad, session_id=SID)
        assert verdict.risk is Risk.CRITICAL, cmd
    # And the ledger never records a link AT a protected path.
    (real_state / "config.yml").write_text("v\n")
    pending = prov.plan_creations(f"ln -sfn /tmp {real_state / 'secrets'}", cwd=str(home), env=env)
    assert pending is not None
    os.symlink("/tmp", real_state / "secrets")
    assert prov.commit_creations(pending, session_id=SID, env=env, scratchpad=pad) == []


def test_empty_expansion_is_unchanged(home: Path) -> None:
    _run(home, _link_cmd(home))
    assert _verdict(home, "rm -rf $UNSET_VAR_X/").risk is Risk.CRITICAL
    assert _verdict(home, "rm -rf $HOME/$UNSET_VAR_X").risk is Risk.CRITICAL
    assert _verdict(home, 'rm -rf "$UNSET_VAR_X"').risk is Risk.CRITICAL
    # An empty expansion next to an OWNED link is still unresolved, never LOW.
    assert _verdict(home, 'rm -rf "$UNSET_VAR_X"/q1029').risk is Risk.HIGH
    assert _verdict(home, "rm -rf $HOME/q1029$UNSET_VAR_X").risk is Risk.HIGH
    assert _verdict(home, "rm -rf $HOME/q1029").risk is Risk.LOW  # the control


# -- symlink pointing to a git repository / worktree / .git directory -----------------


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_CONFIG_SYSTEM="/dev/null",
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_TERMINAL_PROMPT="0",
    )
    return env


def _init_git_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]
    env = _git_env()
    subprocess.run([*git, "init", "-q", "-b", "main"], cwd=repo, check=True, env=env)
    (repo / "README.md").write_text("repo\n")
    subprocess.run([*git, "add", "README.md"], cwd=repo, check=True, env=env)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=repo, check=True, env=env)
    return repo


def _add_linked_worktree(repo: Path, wt: Path, branch: str = "feat/wt") -> Path:
    wt.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "worktree", "add", "-q", "-b", branch, str(wt), "main"],
        cwd=repo,
        check=True,
        env=_git_env(),
    )
    return wt


def _is_case_insensitive_fs(path: Path) -> bool:
    probe = path / "CaseProbe"
    probe.mkdir()
    try:
        return (path / "caseprobe").exists()
    finally:
        probe.rmdir()


@pytest.mark.asyncio
async def test_unlink_and_rm_of_symlink_to_primary_git_repo_are_low(home: Path) -> None:
    """Field case (session a652c7346bc5, guard 0.129.4): bare unlink/rm of a
    symlink pointing to a primary git repo removes only the symlink entry."""
    primary_repo = _init_git_repo(home / "hyperplane-cpp" / "vcpkg")
    wt = home / "projects" / "wt"
    wt.mkdir(parents=True)
    link = wt / "vcpkg"
    os.symlink(primary_repo, link)

    for cmd in (
        f'unlink "{link}"',
        f'rm "{link}"',
        f'rm -f "{link}"',
        f'rm -rf "{link}"',
        f'WT="{wt}"; test -L "$WT/vcpkg"; unlink "$WT/vcpkg"',
    ):
        verdict = _verdict(home, cmd)
        assert verdict.risk is Risk.LOW, (cmd, verdict.targets)
        assert all("a git repository root" not in t.reason for t in verdict.targets), cmd

    # Real-path check_tool_call allows the compound command without invoking the judge.
    compound = f'WT="{wt}"; test -L "$WT/vcpkg"; unlink "$WT/vcpkg"'
    judge = _Judge("BLOCK: should not be called")
    outcome = await _check(home, compound, judge)
    assert outcome is None or not outcome.blocked
    assert judge.prompts == []


def test_unlink_and_rm_of_symlink_to_linked_worktree_and_git_dir(home: Path) -> None:
    """Bare unlink/rm of symlinks to a linked worktree (.git pointer file) or
    a .git directory rank LOW; trailing-slash deletes stay HIGH."""
    repo = _init_git_repo(home / "repos" / "app")
    linked_wt = _add_linked_worktree(repo, home / "repos" / "app-wt")
    holder = home / "projects" / "holder"
    holder.mkdir(parents=True)

    wt_link = holder / "wt-link"
    os.symlink(linked_wt, wt_link)
    dotgit_link = holder / "dotgit-link"
    os.symlink(repo / ".git", dotgit_link)
    named_dotgit_dir = holder / "named"
    named_dotgit_dir.mkdir()
    named_dotgit_link = named_dotgit_dir / ".git"
    os.symlink(repo / ".git", named_dotgit_link)

    for target_link in (wt_link, dotgit_link, named_dotgit_link):
        for cmd in (
            f'unlink "{target_link}"',
            f'rm "{target_link}"',
            f'rm -f "{target_link}"',
            f'rm -rf "{target_link}"',
        ):
            verdict = _verdict(home, cmd)
            assert verdict.risk is Risk.LOW, (cmd, verdict.targets)
        trailing = _verdict(home, f'rm -rf "{target_link}/"')
        assert trailing.risk is Risk.HIGH, (target_link, trailing.targets)


def test_symlink_to_git_repo_fail_closed_forms_stay_high(home: Path) -> None:
    """Trailing slash, glob, dot component, real repo, mv, shred, find, and
    top-level $HOME symlinks all keep fail-closed HIGH protection."""
    primary_repo = _init_git_repo(home / "hyperplane-cpp" / "vcpkg")
    wt = home / "projects" / "wt"
    wt.mkdir(parents=True)
    link = wt / "vcpkg"
    os.symlink(primary_repo, link)
    home_link = home / "repo-link"
    os.symlink(primary_repo, home_link)

    for cmd in (
        f'rm -rf "{link}/"',
        f'rm -rf "{link}/"*',
        f'rm -rf "{link}/."',
        f'rm -rf "{primary_repo}"',
        f'mv "{link}" "{wt / "vcpkg2"}"',
        f'shred "{link}"',
        f'find "{link}" -delete',
    ):
        verdict = _verdict(home, cmd)
        assert verdict.risk is Risk.HIGH, (cmd, verdict.targets)
        assert any("a git repository root" in t.reason for t in verdict.targets), (
            cmd,
            verdict.targets,
        )

    for cmd in (f'rm "{home_link}"', f'unlink "{home_link}"'):
        verdict = _verdict(home, cmd)
        assert verdict.risk is Risk.HIGH, (cmd, verdict.targets)
        assert (
            verdict.targets[0].reason
            == "a symlink at the top level of the home directory; only the link is removed"
        )


def test_symlink_to_git_repo_ancestor_link_case_fold_and_own_worktree(
    home: Path, tmp_path: Path
) -> None:
    """Symlinked ancestor (e.g. /var -> /private/var), APFS case-folded spelling,
    and a symlink sitting inside a real linked worktree all stay LOW on bare unlink/rm."""
    primary_repo = _init_git_repo(home / "hyperplane-cpp" / "vcpkg")
    host_repo = _init_git_repo(home / "repos" / "host")
    own_wt = _add_linked_worktree(host_repo, home / "repos" / "host" / ".worktrees" / "own")
    os.symlink(primary_repo, own_wt / "vcpkg")
    prov.write_records(
        [(os.path.realpath(own_wt), "worktree")],
        owners=[SID],
        creator=SID,
        command="git worktree add",
        state_root=home / ".local-operator",
    )

    # Inside a real own linked worktree: _reached_worktrees skips symlinks and
    # _high_reason skips git-repo check for link=True.
    assert _verdict(home, f'unlink "{own_wt / "vcpkg"}"').risk is Risk.LOW
    assert _verdict(home, f'rm -rf "{own_wt / "vcpkg"}"').risk is Risk.LOW

    # Reached through a symlinked ancestor directory (models /var -> /private/var).
    alias_parent = tmp_path / "var-alias"
    os.symlink(home / "repos", alias_parent)
    aliased_link = alias_parent / "host" / ".worktrees" / "own" / "vcpkg"
    assert _verdict(home, f'unlink "{aliased_link}"').risk is Risk.LOW
    assert _verdict(home, f'rm -f "{aliased_link}"').risk is Risk.LOW

    # Case-folded spelling on case-insensitive filesystems (APFS).
    if _is_case_insensitive_fs(home):
        folded = home / "REPOS" / "HOST" / ".worktrees" / "OWN" / "VCPKG"
        assert _verdict(home, f'unlink "{folded}"').risk is Risk.LOW
        assert _verdict(home, f'rm -f "{folded}"').risk is Risk.LOW


def test_symlink_to_git_repo_inside_foreign_dir_stays_high(home: Path) -> None:
    """A symlink inside another session's created directory stays HIGH naming the
    foreign creator; a symlink outside pointing into a foreign dir stays LOW on
    bare unlink/rm and HIGH with a trailing slash."""
    primary_repo = _init_git_repo(home / "hyperplane-cpp" / "vcpkg")
    foreign_dir = home / "projects" / "other-dir"
    foreign_dir.mkdir(parents=True)
    foreign_link = foreign_dir / "vcpkg"
    os.symlink(primary_repo, foreign_link)
    # Record after populating foreign_dir so Linux st_ctime_ns matches.
    prov.write_records(
        [(os.path.realpath(foreign_dir), "mkdir")],
        owners=[OTHER],
        creator=OTHER,
        command="mkdir ~/projects/other-dir",
        state_root=home / ".local-operator",
    )

    for cmd in (f'unlink "{foreign_link}"', f'rm "{foreign_link}"', f'rm -rf "{foreign_link}"'):
        verdict = _verdict(home, cmd)
        assert verdict.risk is Risk.HIGH, (cmd, verdict.targets)
        assert f"created by another session ({OTHER}" in verdict.targets[0].reason
        assert "a git repository root" not in verdict.targets[0].reason

    if _is_case_insensitive_fs(home):
        folded = home / "PROJECTS" / "OTHER-DIR" / "VCPKG"
        verdict = _verdict(home, f'unlink "{folded}"')
        assert verdict.risk is Risk.HIGH
        assert f"created by another session ({OTHER}" in verdict.targets[0].reason

    # Symlink in a non-foreign directory pointing INTO OTHER's directory:
    # bare unlink/rm removes only the local link; trailing slash targets OTHER's dir.
    local_dir = home / "projects" / "local"
    local_dir.mkdir(parents=True)
    pointer = local_dir / "to-foreign"
    os.symlink(foreign_dir, pointer)
    assert _verdict(home, f'unlink "{pointer}"').risk is Risk.LOW
    assert _verdict(home, f'rm -f "{pointer}"').risk is Risk.LOW
    trailing = _verdict(home, f'rm -rf "{pointer}/"')
    assert trailing.risk is Risk.HIGH
    assert f"created by another session ({OTHER}" in trailing.targets[0].reason

    # Symlink inside a foreign linked worktree stays HIGH naming the foreign creator.
    host_repo = _init_git_repo(home / "repos" / "foreign-host")
    foreign_wt = _add_linked_worktree(
        host_repo, host_repo / ".worktrees" / "other-wt", branch="feat/other"
    )
    os.symlink(primary_repo, foreign_wt / "vcpkg")
    prov.write_records(
        [(os.path.realpath(foreign_wt), "worktree")],
        owners=[OTHER],
        creator=OTHER,
        command="git worktree add .worktrees/other-wt",
        state_root=home / ".local-operator",
    )
    wt_verdict = _verdict(home, f'unlink "{foreign_wt / "vcpkg"}"')
    assert wt_verdict.risk is Risk.HIGH
    assert f"created by another session ({OTHER}" in wt_verdict.targets[0].reason
    assert "a git repository root" not in wt_verdict.targets[0].reason


def test_symlink_to_git_repo_inside_state_root_stays_high_or_critical(home: Path) -> None:
    """Symlinks inside ~/.local-operator keep state-root HIGH/CRITICAL protection."""
    primary_repo = _init_git_repo(home / "hyperplane-cpp" / "vcpkg")
    state = home / ".local-operator"

    state_link = state / "repo-link"
    os.symlink(primary_repo, state_link)
    verdict = _verdict(home, f'unlink "{state_link}"')
    assert verdict.risk is Risk.HIGH
    assert verdict.targets[0].reason == "inside the local-operator state root"

    other_pad_link = state / "sessions" / OTHER / "scratchpad" / "repo-link"
    os.symlink(primary_repo, other_pad_link)
    verdict = _verdict(home, f'unlink "{other_pad_link}"')
    assert verdict.risk is Risk.HIGH
    assert verdict.targets[0].reason == "another session's files"

    other_session_link = state / "sessions" / OTHER / "repo-link"
    os.symlink(primary_repo, other_session_link)
    assert _verdict(home, f'unlink "{other_session_link}"').risk is Risk.CRITICAL

    rules_dir = state / "rules"
    rules_dir.mkdir()
    rules_link = rules_dir / "repo-link"
    os.symlink(primary_repo, rules_link)
    assert _verdict(home, f'unlink "{rules_link}"').risk is Risk.CRITICAL
