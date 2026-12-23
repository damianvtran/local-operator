"""Pushes and fetches as a GitHub worker: real git over HTTP, made tokens, raw calls.

The git server lets a push in only with a live token that may write contents, and a fetch with
one that may read them, so every test here also shows which token git was given.
"""

from __future__ import annotations

import base64
import http.server
import shutil
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from local_operator.network.credentials.forge import facts, gitexec, github_tokens
from local_operator.network.credentials.forge import jobs as jobs_mod
from local_operator.network.credentials.forge import requests
from tests.fixtures.fake_github import BOT_ID, HUMAN_ID, LOGIN, MINTED, FakeGithub
from tests.unit.network import forge_git_rig as rig_mod
from tests.unit.network.forge_git_rig import HUMAN, REPO, Rig
from tests.unit.network.test_forge_git_http import _Forge
from tests.unit.network.test_forge_github import WORKER, github  # noqa: F401 — fixture

BOT = (LOGIN, f"{BOT_ID}+{LOGIN}@users.noreply.github.com")
FLOW = ".github/workflows/ci.yml"


class Hub(Rig):
    """The git rig with a GitHub worker, the real facts and a fake GitHub behind them."""

    api: FakeGithub

    def push(self, where: Path, branch: str = "feat/a", **more: Any) -> dict[str, Any]:
        """Push ``where``'s HEAD; the web API and the git server show the same branches."""
        self.show_branches()
        head = self.git("rev-parse", "HEAD", cwd=where)
        return self.raw_push(where, {f"refs/heads/{branch}": head}, **more)

    def show_branches(self) -> None:
        form = "%(refname:lstrip=2)|%(objectname)|%(committername)|%(committeremail:trim)"
        rows = self.git("for-each-ref", f"--format={form}", cwd=self.bare()).splitlines()
        tips: dict[str, tuple[str, str, str]] = {}
        for row in rows:
            name, sha, name_on, email = row.split("|")
            tips[name] = (sha, name_on, email)
        self.api.repos[REPO].branches, self.api.repos[REPO].tips = set(tips), tips

    def open_from(self, branch: str) -> dict[str, Any]:
        self.show_branches()
        fields = {"repo": REPO, "title": "X", "source": branch, "target": "main"}
        return self.finish(self.start("open", fields, "open-" + branch.replace("/", "-")))

    def code(self, view: dict[str, Any]) -> str:
        return view["error"]["code"] if view["state"] == "failed" else view["state"]


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: Any, github: FakeGithub) -> Iterator[Hub]:  # noqa: F811
    made = Hub(tmp_path)
    source, facts_of = gitexec.TOKEN_SOURCES["github"], facts._sources["github"]
    rig_mod.install(made, monkeypatch)
    monkeypatch.setitem(rig_mod.HANDLERS, "open", requests.HANDLERS["open"])
    assert gitexec.TOKEN_SOURCES["github"] is source and facts._sources["github"] is facts_of
    made.worker, made.api = WORKER, github
    github.add_repo(REPO)
    made.git("config", "http.receivepack", "true", cwd=made.bare())

    class Server(_Forge):
        root = tmp_path / "forge"
        seen: list[tuple[str, str]] = []

        def accepts(self, auth: str) -> bool:
            user, _, value = base64.b64decode(auth.removeprefix("Basic ")).decode().partition(":")
            token = github.tokens.get(value)
            (self.root / "last-token").write_text(value)
            wanted = "write" if "receive-pack" in self.path else "read"
            return (
                user == "x-access-token"
                and token is not None
                and not token.ended
                and token.repo == REPO
                and token.permissions == {"metadata": "read", "contents": wanted}
            )

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    base = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    monkeypatch.setattr(gitexec, "ALLOWED_PROTOCOLS", ("http",))
    monkeypatch.setattr(gitexec, "remote_base", lambda worker: base)
    monkeypatch.setattr(gitexec, "remote_url", lambda worker, repo: f"{base}/{repo}.git")
    yield made
    made.close()
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def work(hub: Hub) -> Path:
    where = hub.base / "work"
    hub.git("clone", "-q", str(hub.bare()), str(where))
    return where


def _write(where: Path, name: str, text: str = "on: push\n") -> None:
    path = where / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _human_flow_on_main(hub: Hub, text: str = "on: push\n") -> None:
    _write(hub.seed(), FLOW, text)
    hub.commit(hub.seed(), text, HUMAN)
    hub.git("push", "-q", str(hub.bare()), "main", cwd=hub.seed())


def test_two_pushes_and_a_fetch_and_no_token_left_or_shown(
    hub: Hub, work: Path, monkeypatch: Any, caplog: Any
) -> None:
    caplog.set_level("DEBUG")
    argvs: list[str] = []
    real = subprocess.Popen

    class Recorded(real):  # type: ignore[type-arg,valid-type,misc]
        def __init__(self, argv: Any, *args: Any, **kwargs: Any) -> None:
            argvs.append(repr(argv))
            super().__init__(argv, *args, **kwargs)

    monkeypatch.setattr(jobs_mod.subprocess, "Popen", Recorded)
    # Set on every branch, as organizations do; it must not lock the bot out of its own.
    hub.api.repos[REPO].rulesets["~ALL"] = ["deletion", "non_fast_forward"]
    views = []
    for text in ("one more", "and another"):
        head = hub.commit(work, text, BOT)
        views.append(hub.push(work))
        assert hub.code(views[-1]) == "done", views[-1]
        assert hub.on_forge("refs/heads/feat/a") == head
    main = hub.on_forge("refs/heads/main")
    views.append(hub.finish(hub.start("git_fetch", {"repo": REPO, "wants": [main], "haves": []})))
    assert hub.code(views[-1]) == "done"
    # The forge repeats the token in a refusal; the borrower must not get to see it.
    hook = hub.bare() / "hooks" / "pre-receive"
    hook.parent.mkdir(exist_ok=True)
    last = hub.forge / "last-token"  # the forge quotes the very token it was sent
    hook.write_text(f'#!/bin/sh\necho "denied for $(cat {last})" >&2\nexit 1\n')
    hook.chmod(0o755)
    hub.commit(work, "refused", BOT)
    views.append(hub.push(work))
    assert hub.code(views[-1]) == "forge_error"
    assert "denied for" in repr(views[-1]) and last.read_text().startswith(MINTED)

    github_tokens.wait_for_deletions()
    assert hub.api.tokens and hub.api.live_tokens == []
    key = "PRIVATE KEY"
    told = [*argvs, caplog.text, repr(views)]
    shown = [line for text in told for line in text.splitlines() if MINTED in line or key in line]
    assert argvs and shown == []
    for path in hub.root.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert MINTED.encode() not in content and key.encode() not in content, path


@pytest.mark.parametrize("how", ["add", "change", "delete", "rename", "undone", "link"])
def test_a_commit_that_touches_a_workflow_is_refused(hub: Hub, work: Path, how: str) -> None:
    if how in ("change", "delete", "rename"):
        _human_flow_on_main(hub)
        hub.git("pull", "-q", "--ff-only", cwd=work)
    if how in ("add", "undone", "change"):
        _write(work, FLOW, "on: [push, pull_request]\n")
    elif how == "delete":
        (work / FLOW).unlink()
    elif how == "rename":
        (work / FLOW).rename(work / "ci.yml")
    else:
        (work / ".github").mkdir()
        (work / ".github/workflows").symlink_to("../elsewhere")
    hub.commit(work, how, BOT)
    if how == "undone":
        shutil.rmtree(work / ".github")
        hub.commit(work, "gone again", BOT)
    view = hub.push(work)
    assert hub.code(view) == "workflow_file", view
    assert ".github/workflows" in view["error"]["message"]
    assert hub.on_forge("refs/heads/feat/a") == ""


def test_files_beside_the_workflows_are_fine(hub: Hub, work: Path) -> None:
    _human_flow_on_main(hub)
    hub.git("pull", "-q", "--ff-only", cwd=work)
    _write(work, ".github/CODEOWNERS", "* @acme\n")
    _write(work, "docs/.github/workflows/ci.yml")
    hub.commit(work, "beside", BOT)
    assert hub.code(hub.push(work)) == "done"


@pytest.mark.parametrize(
    ("how", "code"), [("plain", "done"), ("ours", "workflow_file"), ("edited", "workflow_file")]
)
def test_merging_main_brings_its_workflows_and_nothing_else(
    hub: Hub, work: Path, how: str, code: str
) -> None:
    hub.git("switch", "-q", "-c", "feat/a", cwd=work)
    _write(work, "mine.txt")
    hub.git("add", "-A", cwd=work)
    hub.commit_index(work, "mine", BOT)
    _human_flow_on_main(hub)
    hub.git("fetch", "-q", cwd=work)
    options = ["-s", "ours"] if how == "ours" else []
    names = ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL")
    env: dict[str, str] = dict(zip(names, BOT * 2, strict=True))
    hub.git("merge", "-q", "--no-commit", "--no-ff", *options, "origin/main", cwd=work, env=env)
    if how == "edited":
        _write(work, FLOW, "on: workflow_dispatch\n")
        hub.git("add", "-A", cwd=work)
    hub.commit_index(work, "merge main", BOT)
    assert len(hub.git("rev-list", "--parents", "-1", "HEAD", cwd=work).split()) == 3
    view = hub.push(work)
    assert hub.code(view) == code, view


def test_the_forges_protection_decides_the_push(hub: Hub, work: Path) -> None:
    repo = hub.api.repos[REPO]
    hub.commit(work, "x", BOT)
    repo.rulesets["feat/*"] = ["pull_request"]
    assert hub.code(hub.push(work)) == "protected_branch"
    repo.rulesets.clear()
    hub.api.deny = "rules/branches"
    assert hub.code(hub.push(work)) == "forge_error"
    hub.api.deny = ""
    hub.api.add_pull(repo, head="feat/a", author=HUMAN_ID, auto_merge={"merge_method": "merge"})
    assert hub.code(hub.push(work)) == "auto_merge_on"
    repo.pulls.clear()
    assert hub.on_forge("refs/heads/feat/a") == ""
    assert hub.code(hub.push(work, dry_run=True)) == "done"
    # Nothing was ever allowed to write: a refused push does not even get such a token.
    assert not [t for t in hub.api.tokens.values() if t.permissions["contents"] == "write"]
    assert hub.code(hub.push(work)) == "done"


def test_a_request_in_a_merge_queue_holds_even_the_bots_own_branch(hub: Hub, work: Path) -> None:
    repo = hub.api.repos[REPO]
    hub.commit(work, "x", BOT)
    assert hub.code(hub.push(work)) == "done"
    number = hub.api.add_pull(repo, head="feat/a")
    repo.timeline[number].append("added_to_merge_queue")
    pushed = hub.on_forge("refs/heads/feat/a")
    hub.commit(work, "y", BOT)
    assert hub.code(hub.push(work)) == "auto_merge_on"
    assert hub.on_forge("refs/heads/feat/a") == pushed
    repo.timeline[number].append("removed_from_merge_queue")
    assert hub.code(hub.push(work)) == "done"


def test_a_request_cannot_be_used_to_take_over_a_persons_branch(hub: Hub, work: Path) -> None:
    seed = hub.seed()
    hub.git("switch", "-q", "-c", "theirs", cwd=seed)
    tip = hub.commit(seed, "theirs", HUMAN)
    hub.git("push", "-q", str(hub.bare()), "theirs", cwd=seed)
    assert hub.code(hub.open_from("theirs")) == "branch_not_ours"
    assert hub.api.repos[REPO].pulls == {}
    hub.git("fetch", "-q", str(hub.bare()), "theirs", cwd=work)
    hub.git("switch", "-q", "--detach", tip, cwd=work)
    hub.commit(work, "x", BOT)
    assert hub.code(hub.push(work, "theirs")) == "branch_not_ours"
    assert hub.on_forge("refs/heads/theirs") == tip

    # The bot's own branch opens, also one that is only a new name for a person's commit.
    hub.git("switch", "-q", "--detach", tip, cwd=work)
    assert hub.code(hub.push(work, "feat/mine")) == "done"
    assert hub.code(hub.open_from("feat/mine")) == "done"
    # Once a person has moved it, it is theirs, until the bot's request says otherwise.
    hub.api.repos[REPO].pulls.clear()
    hub.commit(seed, "more", HUMAN)
    hub.git("push", "-q", str(hub.bare()), "theirs:feat/mine", cwd=seed)
    hub.show_branches()
    fields = {"repo": REPO, "title": "Y", "source": "feat/mine", "target": "main"}
    assert hub.code(hub.finish(hub.start("open", fields, "again-00001"))) == "branch_not_ours"
