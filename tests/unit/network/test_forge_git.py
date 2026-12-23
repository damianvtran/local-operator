"""Git through the owner: unmodified git on the borrower's side, raw calls against every rule."""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import resource
import signal
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network.credentials.forge import gitexec
from local_operator.network.credentials.forge import jobs as jobs_mod
from local_operator.network.credentials.forge import (
    mirror,
    node_env,
    packscan,
    push,
    remote_helper,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.facts import (
    BotIdentity,
    BranchTip,
    RequestFacts,
    require_bot_branch,
)
from tests.unit.network import forge_git_rig as rig_mod
from tests.unit.network.forge_git_rig import (
    BOT,
    DEVICE,
    HUMAN,
    REPO,
    TOKEN,
    WORKER,
    Rig,
)

URL = "https://gitlab.example/acme/widget.git"
FEATURE = "refs/heads/feat/a"


@pytest.fixture()
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Rig]:
    made = Rig(tmp_path)
    rig_mod.install(made, monkeypatch)
    yield made
    made.close()


@pytest.fixture()
def work(rig: Rig) -> Path:
    """The borrower's repository, made without the helper so raw tests stay independent of it."""
    path = rig.base / "work"
    rig.git("clone", "-q", str(rig.bare()), str(path))
    rig.git("switch", "-q", "-c", "feat/a", cwd=path)
    return path


def _refused(view: dict[str, Any], code: str) -> dict[str, Any]:
    assert view["state"] == "failed", view
    assert view["error"]["code"] == code, view
    return view["error"]


def _forge_refs(rig: Rig) -> str:
    return rig.git("for-each-ref", cwd=rig.bare())


# -- unmodified git -----------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        URL,
        "git@gitlab.example:acme/widget.git",
        "ssh://git@gitlab.example/acme/widget.git",
        "https://gitlab.example/acme/widget",
    ],
)
def test_clone_commit_push_and_fetch(rig: Rig, url: str) -> None:
    env = rig.session()
    rig.user_git("clone", url, "w", cwd=rig.base, env=env)
    work = rig.base / "w"
    assert rig.git("rev-parse", "origin/HEAD", cwd=work) == rig.on_forge("refs/heads/main")
    # The repository says somebody else; the bot's identity still wins.
    rig.user_git("config", "user.name", HUMAN[0], cwd=work, env=env)
    rig.user_git("config", "user.email", HUMAN[1], cwd=work, env=env)
    rig.user_git("switch", "-c", "feat/a", cwd=work, env=env)
    (work / "new.txt").write_text("new")
    rig.user_git("add", "-A", cwd=work, env=env)
    rig.user_git("commit", "-m", "by the bot", cwd=work, env=env)
    who = rig.git("log", "-1", "--format=%an|%ae|%cn|%ce", cwd=work)
    assert who == "|".join([*BOT, *BOT])
    rig.user_git("push", "-u", "origin", "feat/a", cwd=work, env=env)
    head = rig.git("rev-parse", "HEAD", cwd=work)
    assert rig.on_forge(FEATURE) == head
    # Somebody else moves main; an ordinary fetch brings it.
    theirs = rig.commit(rig.seed(), "two", HUMAN)
    rig.git("push", "-q", str(rig.bare()), "main", cwd=rig.seed())
    rig.user_git("fetch", cwd=work, env=env)
    assert rig.git("rev-parse", "origin/main", cwd=work) == theirs
    rig.git("fsck", "--strict", cwd=work)
    assert "Everything up-to-date" in rig.user_git("push", cwd=work, env=env).stderr
    assert not list((work / ".git/objects/pack").glob("*.keep"))


def test_other_owners_and_hosts_are_not_routed(rig: Rig) -> None:
    env = rig.session()
    for url in (
        "https://gitlab.example/acme-evil/widget",
        "https://gitlab.example/globex/widget",
        "https://github.example/acme/widget",
        "git@github.example:acme/widget",
    ):
        rig.git("init", "-q", str(rig.base / "plain"))
        done = rig.user_git("ls-remote", "--get-url", url, cwd=rig.base / "plain", env=env)
        assert done.stdout.strip() == url


def test_a_non_latin_branch_name_pushes_from_a_latin1_shell(rig: Rig, work: Path) -> None:
    env = {**rig.session(), "PYTHONIOENCODING": "latin-1"}
    rig.git("remote", "set-url", "origin", URL, cwd=work)
    branch = "feat/日本"
    rig.user_git("switch", "-c", branch, cwd=work, env=env)
    sha = rig.commit(work, "x", BOT)
    rig.user_git("push", "origin", branch, cwd=work, env=env)
    assert rig.on_forge(f"refs/heads/{branch}") == sha


def test_the_identity_stays_out_of_other_repositories(rig: Rig) -> None:
    env = rig.session()
    path = rig.base / "personal"
    rig.git("init", "-q", str(path))
    rig.git("remote", "add", "origin", "https://github.example/ada/tool", cwd=path)
    rig.git("config", "user.email", HUMAN[1], cwd=path)
    assert rig.user_git("config", "user.email", cwd=path, env=env).stdout.strip() == HUMAN[1]


def test_a_refused_push_says_why_and_pushes_nothing(rig: Rig) -> None:
    env = rig.session()
    rig.user_git("clone", URL, "w", cwd=rig.base, env=env)
    work = rig.base / "w"
    rig.user_git("commit", "--allow-empty", "-m", "x", cwd=work, env=env)
    before = _forge_refs(rig)
    # One good branch and one bad one: neither is pushed.
    done = rig.user_git(
        "push", "origin", "HEAD:refs/heads/feat/a", "HEAD:main", cwd=work, env=env, ok=False
    )
    assert "[protected_branch]" in done.stderr
    for args in (("HEAD:refs/tags/v1",), (":main",), ("-o", "merge_request.auto_merge", "HEAD:f")):
        rig.user_git("push", "origin", *args, cwd=work, env=env, ok=False)
    rig.user_git("push", "--dry-run", "origin", "HEAD:refs/heads/feat/dry", cwd=work, env=env)
    assert _forge_refs(rig) == before


def test_access_off_is_told_and_nothing_else_is_tried(rig: Rig) -> None:
    env = rig.session()
    rig.open = False
    done = rig.user_git("clone", URL, "w", cwd=rig.base, env=env, ok=False)
    assert "[access_off]" in done.stderr


def test_shallow_and_filtered_clones_end_up_complete(rig: Rig) -> None:
    env = rig.session()
    rig.commit(rig.seed(), "two", HUMAN)
    rig.git("push", "-q", str(rig.bare()), "main", cwd=rig.seed())
    for name, option in (("deep", "--depth=1"), ("filtered", "--filter=blob:none")):
        rig.user_git("clone", option, URL, name, cwd=rig.base, env=env)
        assert rig.git("rev-list", "--count", "HEAD", cwd=rig.base / name) == "2"
        rig.git("fsck", cwd=rig.base / name)
    # A clone that was shallow already must not have its missing history taken for granted.
    old = rig.base / "old"
    rig.git("clone", "-q", "--depth=1", f"file://{rig.bare()}", str(old))
    rig.git("remote", "set-url", "origin", URL, cwd=old)
    rig.commit(rig.seed(), "three", HUMAN)
    rig.git("push", "-q", str(rig.bare()), "main", cwd=rig.seed())
    rig.user_git("fetch", cwd=old, env=env)
    rig.git("rev-list", "--objects", "origin/main", cwd=old)


def test_tags_and_a_request_ref_can_be_fetched(rig: Rig) -> None:
    env = rig.session()
    rig.git(
        "-c", "user.name=a", "-c", "user.email=a@b", "tag", "-a", "v1", "-m", "v", cwd=rig.seed()
    )
    side = rig.commit(rig.seed(), "side", HUMAN)
    rig.git("push", "-q", str(rig.bare()), "v1", "HEAD:refs/merge-requests/5/head", cwd=rig.seed())
    rig.user_git("clone", URL, "w", cwd=rig.base, env=env)
    assert rig.git("tag", cwd=rig.base / "w") == "v1"
    rig.user_git("fetch", "origin", "merge-requests/5/head", cwd=rig.base / "w", env=env)
    assert rig.git("rev-parse", "FETCH_HEAD", cwd=rig.base / "w") == side


def test_more_refs_than_one_request_holds(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    assert remote_helper.WANTS_PER_FETCH <= mirror.MAX_WANTS
    assert remote_helper.MAX_HAVES <= mirror.MAX_HAVES
    assert remote_helper.REFS_PER_FETCH <= mirror.MAX_EXTRA_REFS
    assert remote_helper.MAX_PACK_BYTES == gitexec.MAX_PACK_BYTES
    asked: list[tuple[int, int]] = []
    helper = remote_helper.Helper(URL, None, None)  # type: ignore[arg-type]
    monkeypatch.setattr(remote_helper, "WANTS_PER_FETCH", 3)
    monkeypatch.setattr(remote_helper, "REFS_PER_FETCH", 2)
    monkeypatch.setattr(helper, "_haves", lambda: [])
    monkeypatch.setattr(helper, "_say", lambda *lines: None)
    monkeypatch.setattr(
        helper, "_fetch_pack", lambda wants, haves, refs: asked.append((len(wants), len(refs)))
    )
    helper._fetch(
        [f"{i:040x} refs/heads/b{i}" for i in range(7)]
        + [f"{i:040x} refs/pull/{i}/head" for i in range(100, 103)]
    )
    assert sorted(asked) == [(1, 0), (1, 1), (2, 2), (3, 0), (3, 0)]


# -- the push rules, by raw handler call --------------------------------------


def test_a_bot_commit_on_a_new_and_then_an_existing_branch(rig: Rig, work: Path) -> None:
    first = rig.commit(work, "a1", BOT)
    view = rig.raw_push(work, {FEATURE: first})
    assert view["result"]["updates"] == [{"ref": FEATURE, "old": "", "new": first}]
    second = rig.commit(work, "a2", BOT)
    thin = rig.pack(work, second, without=(first,))
    assert rig.raw_push(work, {FEATURE: second}, pack=thin)["state"] == "done"
    assert rig.on_forge(FEATURE) == second
    # The same push again, as after a lost reply.
    assert rig.raw_push(work, {FEATURE: second})["result"]["updates"] == []
    assert rig.rechecks == 2


@pytest.mark.parametrize(
    "branch, protected",
    [
        ("main", ()),
        ("Main", ()),
        ("master", ()),
        ("production", ()),
        ("trunk", ()),
        ("release/1.2", ("release/*",)),
        ("release/1/2", ("release/*",)),
        ("RELEASE/1", ("release/*",)),
        ("team/hotfix", ("*hotfix",)),
        ("a/b", ("a/**/b",)),
        ("stable", ("stable",)),
    ],
)
def test_protected_branch(rig: Rig, work: Path, branch: str, protected: tuple[str, ...]) -> None:
    rig.facts.default_branch = "trunk"
    rig.facts.protected = protected
    sha = rig.commit(work, "a", BOT)
    before = _forge_refs(rig)
    updates = {FEATURE: sha, f"refs/heads/{branch}": sha}
    _refused(rig.raw_push(work, updates), "protected_branch")
    assert _forge_refs(rig) == before


def test_an_empty_repository_has_no_branch_to_push_beside(rig: Rig, work: Path) -> None:
    rig.facts.default_branch = ""
    _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "a", BOT)}), "protected_branch")


def test_protection_added_during_the_upload_counts(rig: Rig, work: Path) -> None:
    sha = rig.commit(work, "a", BOT)
    pack = rig.pack(work, sha)
    job = rig.start(
        "git_push",
        {"repo": REPO, "updates": [{"ref": FEATURE, "sha": sha}], "pack_size": len(pack)},
    )
    rig.until(lambda: rig.jobs.poll(job, DEVICE)["receiving"])
    rig.facts.protected = ("feat/*",)
    rig.jobs.chunk_put(job, DEVICE, 0, pack)
    _refused(rig.finish(job), "protected_branch")


@pytest.mark.parametrize(
    "ref",
    [
        "refs/tags/v1",
        "refs/merge-requests/1/head",
        "refs/heads/",
        "refs/heads/refs/heads/main",
        "refs/heads/HEAD",
        "refs/heads/a..b",
        "refs/heads/a b",
        "refs/heads/a:main",
        "refs/heads/*",
        "refs/heads/a.lock",
        "refs/heads/-x",
        "main",
        "HEAD",
        "refs/heads/x\nrefs/heads/main",
    ],
)
def test_branches_only(rig: Rig, work: Path, ref: str) -> None:
    before = _forge_refs(rig)
    _refused(rig.raw_push(work, {ref: rig.commit(work, "a", BOT)}), "branches_only")
    assert _forge_refs(rig) == before


def test_a_branch_must_point_at_a_commit(rig: Rig, work: Path) -> None:
    rig.commit(work, "a", BOT)
    rig.git("-c", "user.name=a", "-c", "user.email=a@b", "tag", "-a", "t", "-m", "t", cwd=work)
    tag = rig.git("rev-parse", "t", cwd=work)
    _refused(rig.raw_push(work, {FEATURE: tag}), "branches_only")
    tree = rig.git("rev-parse", "HEAD^{tree}", cwd=work)
    _refused(rig.raw_push(work, {FEATURE: tree}), "branches_only")


@pytest.mark.parametrize("sha", ["", "0" * 40])
def test_no_delete(rig: Rig, work: Path, sha: str) -> None:
    rig.raw_push(work, {FEATURE: rig.commit(work, "a", BOT)})
    before = _forge_refs(rig)
    _refused(rig.raw_push(work, {FEATURE: sha}), "no_delete")
    assert _forge_refs(rig) == before


def test_no_force(rig: Rig, work: Path) -> None:
    first = rig.commit(work, "a", BOT)
    rig.raw_push(work, {FEATURE: first})
    rig.git("reset", "-q", "--hard", "main", cwd=work)
    other = rig.commit(work, "rewritten", BOT)
    _refused(rig.raw_push(work, {FEATURE: other}), "no_force")
    assert rig.on_forge(FEATURE) == first


@pytest.mark.parametrize(
    "author, committer",
    [
        (HUMAN, BOT),
        (BOT, HUMAN),
        ((BOT[0], HUMAN[1]), BOT),
        ((HUMAN[0], BOT[1]), BOT),
        (BOT, (BOT[0], BOT[1].upper())),
    ],
)
def test_author_not_bot(rig: Rig, work: Path, author: Any, committer: Any) -> None:
    sha = rig.commit(work, "a", author, committer)
    error = _refused(rig.raw_push(work, {FEATURE: sha}), "author_not_bot")
    assert sha[:9] in error["message"]
    assert rig.on_forge(FEATURE) == ""


def test_a_persons_commit_below_a_bot_commit_is_found(rig: Rig, work: Path) -> None:
    rig.commit(work, "human", HUMAN)
    top = rig.commit(work, "bot", BOT)
    _refused(rig.raw_push(work, {FEATURE: top}), "author_not_bot")


def test_merging_main_with_other_peoples_commits_is_allowed(rig: Rig, work: Path) -> None:
    rig.commit(work, "mine", BOT)
    (rig.seed() / "other.txt").write_text("other")
    rig.commit(rig.seed(), "one", HUMAN)
    rig.git("push", "-q", str(rig.bare()), "main", cwd=rig.seed())
    rig.git("fetch", "-q", "origin", cwd=work)
    names = ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL")
    env: dict[str, str] = dict(zip(names, BOT * 2, strict=True))
    rig.git("merge", "-q", "--no-edit", "origin/main", cwd=work, env=env)
    head = rig.git("rev-parse", "HEAD", cwd=work)
    assert rig.raw_push(work, {FEATURE: head})["state"] == "done"


def _craft(rig: Rig, work: Path, headers: str) -> str:
    """A commit object written by hand, as a borrower that does not use git could."""
    tree = rig.git("rev-parse", "HEAD^{tree}", cwd=work)
    parent = rig.git("rev-parse", "main", cwd=work)
    raw = f"tree {tree}\nparent {parent}\n{headers}\n\nmessage\n"
    path = rig.base / "crafted"
    path.write_text(raw)
    return rig.git("hash-object", "-t", "commit", "--literally", "-w", str(path), cwd=work)


def test_a_crafted_commit_cannot_hide_its_author(rig: Rig, work: Path) -> None:
    bot = f"{BOT[0]} <{BOT[1]}> 1700000000 +0000"
    human = f"{HUMAN[0]} <{HUMAN[1]}> 1700000000 +0000"
    for headers in (
        f"author {human}\nauthor {bot}\ncommitter {bot}",
        f"author {human}\ncommitter {bot}\nencoding UTF-7",
        f"author {human}\ncommitter {bot}\n\nauthor {bot}",
        f"author {human}\ncommitter {bot}\nnote x\n author {bot}",
        f"committer {bot}",
    ):
        view = rig.raw_push(work, {FEATURE: _craft(rig, work, headers)})
        assert view["state"] == "failed", headers
        assert view["error"]["code"] in ("author_not_bot", "forge_error")
    assert rig.on_forge(FEATURE) == ""


def test_a_replacement_ref_cannot_stand_in_for_a_commit(rig: Rig, work: Path) -> None:
    human = rig.commit(work, "a", HUMAN)
    rig.git("reset", "-q", "--hard", "main", cwd=work)
    bot = rig.commit(work, "a", BOT)
    git_dir = mirror.mirror_path(rig.root, WORKER, REPO)
    rig.raw_push(work, {"refs/heads/feat/seed": bot})
    rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [bot]}))
    rig.git("update-ref", f"refs/replace/{human}", bot, cwd=git_dir)
    _refused(
        rig.raw_push(work, {FEATURE: human}, pack=rig.pack(work, human, bot)), "author_not_bot"
    )


def test_branch_not_ours(rig: Rig, work: Path) -> None:
    human = rig.commit(rig.seed(), "theirs", HUMAN)
    rig.git("push", "-q", str(rig.bare()), f"{human}:{FEATURE}", cwd=rig.seed())
    rig.git("fetch", "-q", "origin", cwd=work)
    rig.git("reset", "-q", "--hard", "origin/feat/a", cwd=work)
    sha = rig.commit(work, "mine on top", BOT)
    _refused(rig.raw_push(work, {FEATURE: sha}), "branch_not_ours")
    rig.facts.requests["feat/a"] = [RequestFacts(by_bot=False, auto_merge=False)]
    _refused(rig.raw_push(work, {FEATURE: sha}), "branch_not_ours")
    assert rig.on_forge(FEATURE) == human
    rig.facts.requests["feat/a"] = [RequestFacts(by_bot=True, auto_merge=False)]
    assert rig.raw_push(work, {FEATURE: sha})["state"] == "done"


@pytest.mark.parametrize("by_bot", [True, False])
def test_auto_merge_on(rig: Rig, work: Path, by_bot: bool) -> None:
    rig.facts.requests["feat/a"] = [RequestFacts(True, False), RequestFacts(by_bot, True)]
    _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "a", BOT)}), "auto_merge_on")
    assert rig.on_forge(FEATURE) == ""


@pytest.mark.parametrize(
    "repo",
    [
        "globex/widget",
        "acme",
        "acme/../globex/widget",
        "acme/%2e%2e/globex/widget",
        "acme%2Fwidget",
        "acme-evil/widget",
        "acme/wid\nget",
        "https://gitlab.example/acme/widget",
        "",
        None,
    ],
)
@pytest.mark.parametrize("verb", ["git_push", "git_fetch", "git_refs"])
def test_wrong_org(rig: Rig, verb: str, repo: Any) -> None:
    more: dict[str, Any] = {
        "git_push": {"updates": [{"ref": FEATURE, "sha": "1" * 40}], "pack_size": 5},
        "git_fetch": {"wants": ["1" * 40]},
        "git_refs": {},
    }[verb]
    _refused(rig.finish(rig.start(verb, {"repo": repo, **more})), "wrong_org")


@pytest.mark.parametrize("now_at", ["globex/widget", "acme/renamed"])
def test_wrong_org_when_the_forge_says_it_moved(rig: Rig, work: Path, now_at: str) -> None:
    rig.facts.canonical_path = now_at
    _refused(rig.finish(rig.start("git_refs", {"repo": REPO})), "wrong_org")
    main = rig.on_forge("refs/heads/main")
    _refused(rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [main]})), "wrong_org")
    _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "a", BOT)}), "wrong_org")


def test_push_options_are_not_a_field(rig: Rig, work: Path) -> None:
    sha = rig.commit(work, "a", BOT)
    for name in ("options", "push_options", "force"):
        extra: dict[str, Any] = {name: ["merge_request.auto_merge"]}
        view = rig.raw_push(work, {FEATURE: sha}, **extra)
        _refused(view, "forge_error")
    assert rig.on_forge(FEATURE) == ""


@pytest.mark.parametrize("fact", ["repository", "open_requests", "identity"])
def test_a_failed_lookup_refuses(rig: Rig, work: Path, fact: str) -> None:
    rig.facts.fail.add(fact)
    error = _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "a", BOT)}), "forge_error")
    assert TOKEN not in str(error)
    assert rig.on_forge(FEATURE) == ""


@pytest.mark.parametrize(
    "name, value",
    [
        ("default_branch", None),
        ("canonical_path", None),
        ("protected", None),
        ("protected", ["main"]),
        ("protected", (None,)),
        ("requests", {"feat/a": None}),
        ("requests", {"feat/a": [RequestFacts(True, None)]}),  # type: ignore[arg-type]
        ("requests", {"feat/a": [RequestFacts(None, False)]}),  # type: ignore[arg-type]
        ("bot", BotIdentity("", BOT[1])),
        ("bot", None),
    ],
)
def test_an_incomplete_answer_refuses(rig: Rig, work: Path, name: str, value: Any) -> None:
    setattr(rig.facts, name, value)
    _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "a", BOT)}), "forge_error")
    assert rig.on_forge(FEATURE) == ""


def test_a_forge_kind_without_a_source_is_refused(rig: Rig) -> None:
    app = replace(WORKER, kind="github")
    with pytest.raises(ForgeRefusal):
        gitexec.git_token(app, rig.root)  # its stored secret is a private key: never sent
    with pytest.raises(ForgeRefusal):
        push.facts_mod.repository(app, REPO, rig.root)


@pytest.mark.parametrize(
    "updates",
    [
        None,
        [],
        {},
        [{"ref": FEATURE}],
        [{"ref": FEATURE, "sha": "abc"}],
        [{"ref": FEATURE, "sha": "--all"}],
        [{"ref": FEATURE, "sha": "1" * 40, "force": True}],
        [{"ref": FEATURE, "sha": "1" * 40}] * 2,
        [{"ref": f"refs/heads/b{i}", "sha": "1" * 40} for i in range(21)],
    ],
)
def test_malformed_updates(rig: Rig, updates: Any) -> None:
    job = rig.start("git_push", {"repo": REPO, "updates": updates, "pack_size": 5})
    _refused(rig.finish(job), "forge_error")


def test_the_pack_cap_and_a_broken_pack(rig: Rig, work: Path) -> None:
    sha = rig.commit(work, "a", BOT)
    fields = {"repo": REPO, "updates": [{"ref": FEATURE, "sha": sha}]}
    over = {**fields, "pack_size": gitexec.MAX_PACK_BYTES + 1}
    _refused(rig.finish(rig.start("git_push", over)), "too_large")
    _refused(rig.raw_push(work, {FEATURE: sha}, pack=b"PACK not really"), "forge_error")
    # A pack that leaves out what the commit needs.
    only = subprocess.run(
        ["git", "pack-objects", "--stdout", "-q"],
        cwd=work,
        env=rig_mod.clean_env(rig.home),
        input=f"{sha}\n".encode(),
        capture_output=True,
        check=True,
    ).stdout
    _refused(rig.raw_push(work, {FEATURE: sha}, pack=only), "forge_error")


def test_too_many_commits_and_a_huge_commit(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.commit(work, "1", BOT)
    sha = rig.commit(work, "2", BOT)
    monkeypatch.setattr(push, "MAX_NEW_COMMITS", 1)
    _refused(rig.raw_push(work, {FEATURE: sha}), "too_large")
    monkeypatch.setattr(push, "MAX_NEW_COMMITS", 10)
    monkeypatch.setattr(push, "MAX_COMMIT_BYTES", 50)
    _refused(rig.raw_push(work, {FEATURE: sha}), "too_large")


def test_rejected_objects_are_deleted(rig: Rig, work: Path) -> None:
    sha = rig.commit(work, "a", HUMAN)
    _refused(rig.raw_push(work, {FEATURE: sha}), "author_not_bot")
    assert not list(rig.jobs.jobs_dir.rglob("*.pack"))
    git_dir = mirror.mirror_path(rig.root, WORKER, REPO)
    done = subprocess.run(["git", "cat-file", "-e", sha], cwd=git_dir, capture_output=True)
    assert done.returncode != 0


def test_a_branch_that_moves_after_the_checks_is_left_alone(rig: Rig, work: Path) -> None:
    first = rig.commit(work, "a", BOT)
    rig.raw_push(work, {FEATURE: first})
    moved = rig.git("rev-parse", "main", cwd=work)
    rig.before_write = lambda job: rig.git("update-ref", FEATURE, moved, cwd=rig.bare())
    _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "b", BOT)}), "forge_error")
    assert rig.on_forge(FEATURE) == moved


def test_two_branches_are_pushed_together_or_not_at_all(rig: Rig, work: Path) -> None:
    first, second = "refs/heads/feat/a", "refs/heads/feat/b"
    sha = rig.commit(work, "a", BOT)
    main = rig.git("rev-parse", "main", cwd=work)
    # Somebody creates the second branch after the checks, so the forge refuses that one.
    rig.before_write = lambda job: rig.git("update-ref", second, main, cwd=rig.bare())
    _refused(rig.raw_push(work, {first: sha, second: sha}), "forge_error")
    assert (rig.on_forge(first), rig.on_forge(second)) == ("", main)


def test_a_request_ref_fetched_once_is_not_remembered(rig: Rig, work: Path) -> None:
    """The mirror keeps its objects, but neither the push rules nor a fetch may lean on it."""
    ref = "refs/merge-requests/1/head"
    human = rig.commit(rig.seed(), "a person's request", HUMAN)
    rig.git("push", "-q", str(rig.bare()), f"{human}:{ref}", cwd=rig.seed())
    fetch = {"repo": REPO, "wants": [human]}
    assert rig.finish(rig.start("git_fetch", {**fetch, "refs": [ref]}))["state"] == "done"
    rig.git("fetch", "-q", "origin", ref, cwd=work)
    rig.git("reset", "-q", "--hard", human, cwd=work)
    sha = rig.commit(work, "the bot's, on top", BOT)
    _refused(rig.raw_push(work, {FEATURE: sha}), "author_not_bot")
    rig.git("update-ref", "-d", ref, cwd=rig.bare())
    _refused(rig.finish(rig.start("git_fetch", fetch)), "forge_error")


def _raw_object(rig: Rig, repo: Path, kind: str, data: bytes) -> str:
    """Write an object that git itself would refuse to make."""
    done = subprocess.run(
        ["git", "hash-object", "-t", kind, "-w", "--literally", "--stdin"],
        cwd=repo,
        env=rig_mod.clean_env(rig.home),
        input=data,
        capture_output=True,
        check=True,
    )
    return done.stdout.decode().strip()


def _raw_commit(rig: Rig, repo: Path, tree: str, parent: str, who: str) -> str:
    lines = [f"tree {tree}", f"parent {parent}", f"author {who}", f"committer {who}", "", "old\n"]
    return _raw_object(rig, repo, "commit", "\n".join(lines).encode())


def _tree(rig: Rig, repo: Path, *entries: tuple[str, str, str]) -> str:
    data = b"".join(
        f"{mode} {name}".encode() + b"\0" + bytes.fromhex(sha) for mode, name, sha in entries
    )
    return _raw_object(rig, repo, "tree", data)


@pytest.mark.parametrize(
    "who",
    [
        "Old Importer <old@example.test> 1112911993 +051800",
        "Old Importer <old@example.test>1112911993 +0000",
        "Old Importer <old@example.test> 01112911993 +0000",
        "Old Importer 1112911993 +0000",
        "<old@example.test> 1112911993 +0000",
    ],
)
def test_a_repository_with_old_malformed_commits_still_works(
    rig: Rig, work: Path, who: str
) -> None:
    bare = rig.bare()
    main = rig.on_forge("refs/heads/main")
    blob = rig.git("rev-parse", "main:file.txt", cwd=bare)
    folder = _tree(rig, bare, ("100644", "file.txt", blob))
    tree = _tree(rig, bare, ("100644", "file.txt", blob), ("040000", "old", folder))
    old = _raw_commit(rig, bare, tree, main, who)
    rig.git("update-ref", "refs/heads/main", old, cwd=bare)
    done = rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [old]}))
    assert done["state"] == "done", done
    # The bot can build on it.
    rig.git("fetch", "-q", "origin", cwd=work)
    rig.git("reset", "-q", "--hard", old, cwd=work)
    sha = rig.commit(work, "new work", BOT)
    pack = rig.pack(work, sha, without=(old,))
    assert rig.raw_push(work, {FEATURE: sha}, pack=pack)["state"] == "done"
    # But it may not send a new one of the kind, not even under its own name.
    bad = _raw_commit(rig, work, tree, old, f"{BOT[0]} <{BOT[1]}> 1112911993 +0000")
    refused = rig.raw_push(
        work, {"refs/heads/feat/b": bad}, pack=rig.pack(work, bad, without=(main,))
    )
    _refused(refused, "forge_error")
    assert rig.on_forge("refs/heads/feat/b") == ""


ADA, BY_BOT = "Ada <ada@example.test> 1 +0000", f"{BOT[0]} <{BOT[1]}> 1 +0000"
SIGNED = "gpgsig -----BEGIN PGP SIGNATURE-----\n x\n -----END PGP SIGNATURE-----"


@pytest.mark.parametrize(
    "headers",
    [
        [f"author {ADA}", f"committer {ADA}", f"author {BY_BOT}", f"committer {BY_BOT}"],
        [f"author {BY_BOT}", f"committer {BY_BOT}", f"author {ADA}", f"committer {ADA}"],
        [f"author {ADA}", f"committer {BY_BOT}", f"author {BY_BOT}"],
        [f"author {ADA}", f"committer {ADA}", SIGNED, f"author {BY_BOT}", f"committer {BY_BOT}"],
        [f"author {BY_BOT}", f"committer {BY_BOT}", f"committer {ADA}"],
        [f"committer {BY_BOT}", f"author {BY_BOT}"],
        [f"author {BY_BOT}", f"committer {BY_BOT}", f" author {ADA}"],
        [f"author {BY_BOT}"],
    ],
)
def test_a_commit_with_uncertain_authors_is_refused(
    rig: Rig, work: Path, headers: list[str]
) -> None:
    main = rig.on_forge("refs/heads/main")
    tree = rig.git("rev-parse", "HEAD^{tree}", cwd=work)
    text = "\n".join([f"tree {tree}", f"parent {main}", *headers, "", "text\n"])
    sha = _raw_object(rig, work, "commit", text.encode())
    view = rig.raw_push(work, {FEATURE: sha})
    assert view["state"] == "failed", view
    # Some of these are already stopped by git's own strict check.
    assert view["error"]["code"] in ("author_not_bot", "forge_error"), view
    assert rig.on_forge(FEATURE) == ""


@pytest.mark.parametrize("extra", ["change-id I123", "gitbutler-change-id abc", "HG:extra x y"])
def test_extra_tool_headers_after_committer_are_allowed(rig: Rig, work: Path, extra: str) -> None:
    main = rig.on_forge("refs/heads/main")
    tree = rig.git("rev-parse", "HEAD^{tree}", cwd=work)
    head = [f"tree {tree}", f"parent {main}", f"author {BY_BOT}", f"committer {BY_BOT}", extra]
    sha = _raw_object(rig, work, "commit", "\n".join([*head, "", "text\n"]).encode())
    assert rig.raw_push(work, {FEATURE: sha})["state"] == "done"


def test_what_was_checked_is_what_git_shows(rig: Rig, work: Path) -> None:
    """Every kind of commit git writes for the bot passes, and git names only the bot."""
    main = rig.on_forge("refs/heads/main")
    tree = rig.git("rev-parse", "HEAD^{tree}", cwd=work)
    tag = f"object {main}\n type commit\n tag v1\n tagger {ADA}\n \n text"
    for number, more in enumerate(
        ([], ["encoding ISO-8859-1"], [SIGNED], [f"mergetag {tag}", f"mergetag {tag}", SIGNED])
    ):
        head = [f"tree {tree}", f"parent {main}", f"author {BY_BOT}", f"committer {BY_BOT}"]
        text = "\n".join([*head, *more, "", f"text {number}\n"])
        sha = _raw_object(rig, work, "commit", text.encode())
        ref = f"refs/heads/feat/kind-{number}"
        view = rig.raw_push(work, {ref: sha})
        assert view["state"] == "done", view
        shown = rig.git("log", "-1", "--format=%an|%ae|%cn|%ce", sha, cwd=rig.bare())
        assert shown == "|".join([*BOT, *BOT])
        raw = rig.git("cat-file", "commit", sha, cwd=rig.bare()).split("\n\n")[0].split("\n")
        people = [line for line in raw if line.startswith(("author ", "committer "))]
        assert people == [f"author {BY_BOT}", f"committer {BY_BOT}"]


def test_git_itself_is_asked_who_wrote_the_commits(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    person = rig.commit(work, "a", HUMAN)
    monkeypatch.setattr(
        push,
        "_people",
        lambda raw: {role: (BOT[0].encode(), BOT[1].encode()) for role in ("author", "committer")},
    )
    _refused(rig.raw_push(work, {FEATURE: person}), "author_not_bot")


# -- how large a push may become -----------------------------------------------------


def _number(value: int) -> bytes:
    out = b""
    while value > 0x7F:
        out, value = out + bytes([value & 0x7F | 0x80]), value >> 7
    return out + bytes([value])


def _entry(kind: int, size: int, data: bytes, base: bytes = b"") -> bytes:
    first, rest = size & 15, size >> 4
    head = bytes([kind << 4 | first | (0x80 if rest else 0)]) + (_number(rest) if rest else b"")
    return head + base + zlib.compress(data, 9)


def _bomb(base_size: int, copies: int, deltas: int = 1) -> bytes:
    """One blob of zeros, and deltas that each say "that again" ``copies`` times."""
    blob = b"\0" * base_size
    name = hashlib.sha1(b"blob %d\0" % base_size + blob).digest()
    step = 0xFFFFFF if base_size > 0xFFFFFF else base_size
    copy = bytes([0x80 | 0x70, *step.to_bytes(3, "little")])
    entries = [_entry(3, base_size, blob)]
    for number in range(deltas):
        tail = b"%08d" % number
        delta = _number(base_size) + _number(step * copies + 8) + copy * copies + b"\x08" + tail
        entries.append(_entry(7, len(delta), delta, name))
    body = b"PACK" + (2).to_bytes(4, "big") + len(entries).to_bytes(4, "big") + b"".join(entries)
    return body + hashlib.sha1(body).digest()


def _peak_child_mib(who: int = resource.RUSAGE_CHILDREN) -> float:
    unit = 1024 if sys.platform != "darwin" else 1024 * 1024
    return resource.getrusage(who).ru_maxrss / unit


@pytest.mark.parametrize("copies", [8, 64, 128])
def test_a_tiny_pack_cannot_fill_the_owners_memory(rig: Rig, work: Path, copies: int) -> None:
    sha = rig.commit(work, "a", BOT)
    pack = _bomb(16 * 1024 * 1024 - 1, copies + 1)
    assert len(pack) < 20_000
    # A child counts this process's size until it becomes git.
    before = max(_peak_child_mib(), _peak_child_mib(resource.RUSAGE_SELF))
    _refused(rig.raw_push(work, {FEATURE: sha}, pack=pack), "too_large")
    assert _peak_child_mib() < before + 32


def test_many_small_expansions_are_added_up(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = rig.commit(work, "a", BOT)
    monkeypatch.setattr(packscan, "MAX_EXPANDED_BYTES", 64 * 1024 * 1024)
    pack = _bomb(1024 * 1024, 4, deltas=20)
    _refused(rig.raw_push(work, {FEATURE: sha}, pack=pack), "too_large")
    monkeypatch.setattr(packscan, "MAX_OBJECTS", 20)
    _refused(rig.raw_push(work, {FEATURE: sha}, pack=pack), "too_large")


def test_git_has_a_memory_limit_of_its_own(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second line, with the first one switched off."""
    sha = rig.commit(work, "a", BOT)
    monkeypatch.setattr(
        packscan, "check_pack", lambda *args, **kwargs: packscan.PackInfo(0, frozenset())
    )
    pack = _bomb(16 * 1024 * 1024 - 1, 20)
    _refused(rig.raw_push(work, {FEATURE: sha}, pack=pack), "forge_error")
    if sys.platform == "darwin":
        return  # macOS does not enforce the next one
    # And without git's own limit on one allocation, the system's holds.
    monkeypatch.setattr(gitexec, "MAX_OBJECT_BYTES", 2**40)
    monkeypatch.setattr(jobs_mod, "UNTRUSTED_MEMORY_BYTES", 256 * 1024 * 1024)
    _refused(rig.raw_push(work, {FEATURE: sha}, pack=pack), "forge_error")


def _large_thin_pack(rig: Rig) -> tuple[Path, str, bytes]:
    """A 30 MiB blob on the forge's main, and a small thin pack changing one byte of it."""
    seed = rig.seed()
    big = os.urandom(30 * 1024 * 1024)
    (seed / "big.bin").write_bytes(big)
    rig.git("add", "-A", cwd=seed)
    main = rig.commit_index(seed, "big", HUMAN)
    rig.git("push", "-q", str(rig.bare()), "main", cwd=seed)
    path = rig.base / "thin-work"
    rig.git("clone", "-q", str(rig.bare()), str(path))
    rig.git("switch", "-q", "-c", "feat/thin", cwd=path)
    changed = bytearray(big)
    changed[-1] ^= 1
    (path / "big.bin").write_bytes(bytes(changed))
    rig.git("add", "-A", cwd=path)
    sha = rig.commit_index(path, "thin", BOT)
    return path, sha, rig.pack(path, sha, without=(main,))


def test_a_tiny_thin_pack_is_bounded_by_its_base_objects(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer's repro: 1 KiB uploaded, 30 MiB mirror base copied; bounded, not capped out."""
    path, sha, pack = _large_thin_pack(rig)
    assert len(pack) < 4096
    seen: dict[str, int] = {}
    original = push._check_quarantine

    def observe(quarantine: Path) -> None:
        files = [p for p in quarantine.rglob("*") if p.is_file()]
        seen["completed"] = sum(p.stat().st_size for p in files if p.suffix == ".pack")
        seen["largest"] = max((p.stat().st_size for p in files), default=0)
        original(quarantine)

    monkeypatch.setattr(push, "_check_quarantine", observe)
    peak = [0]
    stop = threading.Event()
    jobs_dir = rig.root / "network" / "forge" / "jobs"

    def watch() -> None:
        while not stop.is_set():
            total = 0
            if jobs_dir.exists():
                for item in jobs_dir.rglob("*"):
                    with contextlib.suppress(OSError):
                        total += item.stat().st_size
            peak[0] = max(peak[0], total)
            stop.wait(0.005)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        assert rig.raw_push(path, {"refs/heads/feat/thin": sha}, pack=pack)["state"] == "done"
    finally:
        stop.set()
        thread.join()
    assert seen["completed"] >= 30 * 1024 * 1024
    assert seen["largest"] <= push.MAX_CHECK_PACK_BYTES
    assert peak[0] <= push.MAX_CHECK_PEAK_BYTES


def test_a_thin_pack_over_the_check_budget_is_refused_before_it_runs(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, sha, pack = _large_thin_pack(rig)
    monkeypatch.setattr(push, "MAX_CHECK_PACK_BYTES", 4 * 1024 * 1024)
    called = []
    monkeypatch.setattr(push, "_check_quarantine", lambda quarantine: called.append(1))
    _refused(rig.raw_push(path, {"refs/heads/feat/thin": sha}, pack=pack), "too_large")
    assert called == []


def _tiny_bases_forge(rig: Rig, count: int) -> list[str]:
    """``count`` distinct 8-byte blobs on the forge main, so a mirror can name them as bases."""
    bare = rig.bare()
    main = rig.on_forge("refs/heads/main")
    objects = bare / "objects"
    oids: list[str] = []
    entries: list[str] = []
    for number in range(count):
        content = b"%08d" % number
        raw = b"blob %d\0" % len(content) + content
        oid = hashlib.sha1(raw).hexdigest()
        folder = objects / oid[:2]
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / oid[2:]
        if not target.exists():
            target.write_bytes(zlib.compress(raw))
        oids.append(oid)
        entries.append(f"100644 blob {oid}\tf{number:05d}\n")
    env = rig_mod.clean_env(rig.home)
    tree = (
        subprocess.run(
            ["git", "mktree"],
            cwd=bare,
            env=env,
            input="".join(entries).encode(),
            capture_output=True,
            check=True,
        )
        .stdout.decode()
        .strip()
    )
    commit = subprocess.run(
        ["git", "commit-tree", tree, "-p", main, "-m", "tiny bases"],
        cwd=bare,
        env={
            **env,
            "GIT_AUTHOR_NAME": HUMAN[0],
            "GIT_AUTHOR_EMAIL": HUMAN[1],
            "GIT_COMMITTER_NAME": HUMAN[0],
            "GIT_COMMITTER_EMAIL": HUMAN[1],
        },
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    rig.git("update-ref", "refs/heads/main", commit, main, cwd=bare)
    return oids


def _tiny_bases_pack(oids: list[str]) -> bytes:
    delta = b"\x08\x08\x90\x08"  # base 8, result 8, copy 8 from offset 0
    entries = [_entry(7, len(delta), delta, bytes.fromhex(oid)) for oid in oids]
    body = b"PACK" + (2).to_bytes(4, "big") + len(entries).to_bytes(4, "big")
    body += b"".join(entries)
    return body + hashlib.sha1(body).digest()


def test_many_tiny_thin_bases_are_counted_with_their_framing(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    count = 4000
    pack = _tiny_bases_pack(_tiny_bases_forge(rig, count))
    # The old accounting (sizes only) fits under this scaled cap; per-object framing does not.
    monkeypatch.setattr(push, "MAX_CHECK_PACK_BYTES", len(pack) + count * 8 + 1000)
    monkeypatch.setattr(push, "_PACK_SLACK", 512)
    called: list[int] = []
    monkeypatch.setattr(push, "_check_quarantine", lambda quarantine: called.append(1))
    view = rig.raw_push(
        rig.seed(),
        {"refs/heads/feat/tiny": rig.on_forge("refs/heads/main")},
        pack=pack,
    )
    _refused(view, "too_large")
    assert called == []


def test_the_pack_reader_uses_the_mirror_object_format(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = rig.commit(work, "a", BOT)
    main = rig.on_forge("refs/heads/main")
    pack = rig.pack(work, sha, without=(main,))
    seen: list[int] = []
    original = packscan.check_pack

    def spy(path: Path, tick: Any, *, id_bytes: int = 20) -> packscan.PackInfo:
        seen.append(id_bytes)
        return original(path, tick, id_bytes=id_bytes)

    monkeypatch.setattr(packscan, "check_pack", spy)
    view = rig.raw_push(work, {FEATURE: "f" * 64}, pack=pack)
    assert seen == [20]
    _refused(view, "branches_only")


def test_a_normal_thin_pack_still_passes(rig: Rig, work: Path) -> None:
    main = rig.on_forge("refs/heads/main")
    sha = rig.commit(work, "normal thin", BOT)
    pack = rig.pack(work, sha, without=(main,))
    assert rig.raw_push(work, {FEATURE: sha}, pack=pack)["state"] == "done"


def test_the_pack_reader_agrees_with_git(rig: Rig, work: Path, tmp_path: Path) -> None:
    """An ordinary pack with deltas of both kinds passes, and damage does not."""
    sha = ""
    for number in range(30):
        (work / "file.txt").write_text("".join(f"line {n * number}\n" for n in range(400)))
        rig.git("add", "-A", cwd=work)
        sha = rig.commit(work, f"c{number}", BOT)
    main = rig.on_forge("refs/heads/main")
    path = tmp_path / "pack"
    for args in (["--thin"], ["--delta-base-offset"]):
        data = subprocess.run(
            ["git", "pack-objects", "--revs", "--stdout", "-q", *args],
            cwd=work,
            env=rig_mod.clean_env(rig.home),
            input=f"{sha}\n^{main}\n".encode(),
            capture_output=True,
            check=True,
        ).stdout
        path.write_bytes(data)
        packscan.check_pack(path, lambda: None)
        for broken in (data[:40], data[: len(data) // 2], b"PACK" + data[8:], b"x" * 50):
            path.write_bytes(broken)
            with pytest.raises(ForgeRefusal):
                packscan.check_pack(path, lambda: None)
    assert rig.raw_push(work, {FEATURE: sha})["state"] == "done"


def _ofs_number(value: int) -> bytes:
    out = bytes([value & 0x7F])
    value >>= 7
    while value:
        value -= 1
        out = bytes([0x80 | (value & 0x7F)]) + out
        value >>= 7
    return out


def _ofs_chain(deltas: int) -> bytes:
    delta = _number(1) + _number(1) + b"\x01A"
    entries = [_entry(3, 1, b"A")]
    offsets = [12]
    for _ in range(deltas):
        current = 12 + sum(len(entry) for entry in entries)
        distance = current - offsets[-1]
        entry = _entry(6, len(delta), delta, _ofs_number(distance))
        entries.append(entry)
        offsets.append(current)
    body = b"PACK" + (2).to_bytes(4, "big") + len(entries).to_bytes(4, "big") + b"".join(entries)
    return body + hashlib.sha1(body).digest()


def test_a_delta_chain_deeper_than_the_limit_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "pack"
    path.write_bytes(_ofs_chain(packscan.MAX_DELTA_DEPTH))
    packscan.check_pack(path, lambda: None)
    path.write_bytes(_ofs_chain(packscan.MAX_DELTA_DEPTH + 20))
    with pytest.raises(ForgeRefusal) as refused:
        packscan.check_pack(path, lambda: None)
    assert refused.value.code == "too_large" and "delta chain" in refused.value.message


def test_a_slow_pack_scan_is_cut_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(packscan, "MAX_SCAN_SECONDS", 0.0)
    path = tmp_path / "pack"
    path.write_bytes(_ofs_chain(1))
    with pytest.raises(ForgeRefusal) as refused:
        packscan.check_pack(path, lambda: None)
    assert refused.value.code == "forge_error" and "took too long" in refused.value.message


def test_owner_git_memory_limits_apply_to_every_command(tmp_path: Path) -> None:
    env = gitexec.git_environment(WORKER, tmp_path, mirror=tmp_path)
    entries = dict(
        (env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"])
        for i in range(int(env["GIT_CONFIG_COUNT"]))
    )
    assert entries["pack.threads"] == str(gitexec.OWNER_GIT_THREADS)
    assert entries["pack.windowMemory"] == "32m"
    assert entries["pack.deltaCacheSize"] == "32m"
    assert entries["core.deltaBaseCacheLimit"] == "16m"
    assert entries["core.bigFileThreshold"] == "32m"
    assert entries["core.packedGitLimit"] == "128m"
    assert entries["core.packedGitWindowSize"] == "16m"
    quarantine = gitexec.git_environment(
        WORKER, tmp_path, mirror=tmp_path, quarantine=tmp_path / "q"
    )
    qentries = [
        quarantine[f"GIT_CONFIG_KEY_{i}"] for i in range(int(quarantine["GIT_CONFIG_COUNT"]))
    ]
    assert qentries.count("pack.threads") == 1 and qentries.count("pack.windowMemory") == 1


def test_the_total_size_of_the_commits_is_limited(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(push, "MAX_COMMITS_BYTES", 3000)
    sha = ""
    for number in range(4):
        sha = rig.commit(work, "x" * 1000 + str(number), BOT)
    _refused(rig.raw_push(work, {FEATURE: sha}), "too_large")


# -- names that look like another ----------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "main\u200b",
        "ma\u00adin",
        "feat/a\u2028b",
        "feat/a\u0085b",
        "feat/\udc80",
        "feat/\u202ea",
        "feat/a\u3164",
        "feat/\u00a0a",
        "feat/a\ufe0f",
        "feat/a\x1b",
    ],
)
def test_a_branch_name_must_show_what_it_is(rig: Rig, work: Path, name: str) -> None:
    sha = rig.commit(work, "a", BOT)
    _refused(rig.raw_push(work, {f"refs/heads/{name}": sha}), "branches_only")


def test_full_width_letters_do_not_get_round_protection(rig: Rig, work: Path) -> None:
    sha = rig.commit(work, "a", BOT)
    _refused(rig.raw_push(work, {"refs/heads/\uff4dain": sha}), "protected_branch")
    # Ordinary names in any language stay allowed, composed or not.
    for name in ("feat/caf\u00e9", "feat/cafe\u0301", "feat/\u4fee\u590d"):
        assert rig.raw_push(work, {f"refs/heads/{name}": sha})["state"] == "done"


@pytest.mark.parametrize("name", [".git", "..", ".GIT", "a/b", "git~1"])
def test_a_dangerous_path_on_the_forge_is_not_passed_on(rig: Rig, name: str) -> None:
    bare = rig.bare()
    blob = rig.git("rev-parse", "main:file.txt", cwd=bare)
    tree = _tree(rig, bare, ("100644", name, blob))
    bad = _raw_commit(
        rig, bare, tree, rig.on_forge("refs/heads/main"), "A <a@example.test> 1112911993 +0000"
    )
    rig.git("update-ref", "refs/heads/bad", bad, cwd=bare)
    _refused(rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [bad]})), "forge_error")


def test_names_that_differ_only_in_case_live_side_by_side(rig: Rig, work: Path) -> None:
    """The owner is often a Mac, whose disk would make one file, or a file and a folder, of them."""
    main = rig.on_forge("refs/heads/main")
    person = rig.commit(rig.seed(), "a person's", HUMAN)
    rig.git("push", "-q", str(rig.bare()), f"{person}:refs/heads/Fix", cwd=rig.seed())
    names = ("fix", "FIX", "a", "A/b", "A/B/c")
    for name in names:
        rig.git("update-ref", f"refs/heads/{name}", main, cwd=rig.bare())
    rig.git("update-ref", "refs/tags/V1", main, cwd=rig.bare())
    rig.git("update-ref", "refs/tags/v1", person, cwd=rig.bare())
    done = rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [main, person]}))
    assert done["state"] == "done", done

    path = mirror.mirror_path(rig.root, WORKER, REPO)
    held = rig.git("for-each-ref", "--format=%(refname)", cwd=path).splitlines()
    assert len(held) == 9
    folded = [ref.casefold() for ref in held]
    assert len(set(folded)) == len(folded)
    assert not any(one.startswith(f"{other}/") for one in folded for other in folded)

    # The rules read the tip of the exact name: ``Fix`` is a person's, and has moved on.
    rig.git("fetch", "-q", "origin", cwd=work)
    rig.git("reset", "-q", "--hard", person, cwd=work)
    _refused(rig.raw_push(work, {"refs/heads/Fix": rig.commit(work, "b", BOT)}), "branch_not_ours")
    # One of them going away takes only itself.
    rig.git("update-ref", "-d", "refs/heads/Fix", cwd=rig.bare())
    rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [main]}))
    assert len(rig.git("for-each-ref", cwd=path).splitlines()) == 8


def test_a_branch_deleted_between_the_listing_and_the_fetch(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = rig.on_forge("refs/heads/main")
    rig.git("update-ref", "refs/heads/short-lived", main, cwd=rig.bare())
    real = mirror.fetch_refs

    def racing(*args: Any) -> None:
        if rig.on_forge("refs/heads/short-lived"):
            rig.git("update-ref", "-d", "refs/heads/short-lived", cwd=rig.bare())
        real(*args)

    monkeypatch.setattr(mirror, "fetch_refs", racing)
    done = rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [main]}))
    assert done["state"] == "done", done


# -- the read verbs, by raw handler call --------------------------------------


def test_a_fetch_serves_only_what_the_forge_offers_now(rig: Rig, work: Path) -> None:
    gone = rig.commit(work, "a", BOT)
    rig.raw_push(work, {FEATURE: gone})
    ask = {"repo": REPO, "wants": [gone]}
    assert rig.finish(rig.start("git_fetch", ask))["state"] == "done"
    blob = rig.git("rev-parse", f"{gone}:file.txt", cwd=work)
    rig.git("update-ref", "-d", FEATURE, cwd=rig.bare())
    _refused(rig.finish(rig.start("git_fetch", ask)), "forge_error")
    _refused(rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [blob]})), "forge_error")
    # An older commit of a branch that is still there is fine: git may ask for it.
    old = rig.on_forge("refs/heads/main")
    rig.commit(rig.seed(), "two", HUMAN)
    rig.git("push", "-q", str(rig.bare()), "main", cwd=rig.seed())
    assert rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [old]}))["state"] == "done"


@pytest.mark.parametrize(
    "more",
    [
        {"wants": []},
        {"wants": ["--upload-pack=x"]},
        {"wants": "1" * 40},
        {"haves": ["HEAD"]},
        {"refs": ["--exec=x"]},
        {"refs": ["refs/heads/main:refs/heads/x"]},
        {"refs": ["refs/pull/../../x"]},
        {"depth": 1},
    ],
)
def test_malformed_fetches(rig: Rig, more: dict[str, Any]) -> None:
    fields = {"repo": REPO, "wants": [rig.on_forge("refs/heads/main")], **more}
    _refused(rig.finish(rig.start("git_fetch", fields)), "forge_error")


def test_repository_content_makes_the_owner_fetch_or_run_nothing_else(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = rig.base / "ran"
    trap = rig.base / "trap"
    trap.mkdir()
    for name in ("git-lfs", "git-remote-trap", "ssh", "curl"):
        (trap / name).write_text(f"#!/bin/sh\necho {name} >> {ran}\nexit 1\n")
        (trap / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{trap}{os.pathsep}{os.environ['PATH']}")
    # The owner's own git settings, which must not apply either.
    (rig.root / ".gitconfig").write_text("[core]\n\thooksPath = /nonexistent\n[bad\n")
    monkeypatch.setenv("HOME", str(rig.root))
    monkeypatch.setenv("GIT_SSH_COMMAND", str(trap / "ssh"))
    (work / ".gitattributes").write_text("* filter=lfs diff=lfs merge=lfs\n")
    (work / ".lfsconfig").write_text("[lfs]\n\turl = trap::x\n")
    (work / ".gitmodules").write_text('[submodule "s"]\n\tpath = s\n\turl = trap::x\n')
    (work / "big.bin").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:" + "a" * 64 + "\nsize 9\n"
    )
    rig.git("update-index", "--add", "--cacheinfo", f"160000,{'2' * 40},s", cwd=work)
    rig.git("add", ".gitattributes", ".lfsconfig", ".gitmodules", "big.bin", cwd=work)
    sha = rig.commit_index(work, "content", BOT)
    alternates = work / ".git/objects/info/alternates"
    alternates.write_text("trap::x\n")
    pack = rig.pack(work, sha)
    assert rig.raw_push(work, {FEATURE: sha}, pack=pack)["state"] == "done"
    fetched = rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [sha]}))
    assert fetched["state"] == "done"
    assert not ran.exists()


# -- the cut-off ----------------------------------------------------------------


def _slow_git(rig: Rig, monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    """The owner's ``git <command>`` hangs, with a child of its own, instead of running."""
    folder = rig.base / "slow"
    folder.mkdir(exist_ok=True)
    real = subprocess.run(["which", "git"], capture_output=True, text=True).stdout.strip()
    (folder / "git").write_text(
        "#!/bin/sh\n"
        f'for word in "$@"; do [ "$word" = {command} ] && '
        "{ trap '' TERM; sleep 300 & sleep 300; }; done\n"
        f'exec {real} "$@"\n'
    )
    (folder / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")


def _cut(rig: Rig, job: str, pgid: int | None) -> None:
    began = time.monotonic()
    rig.open = False
    assert rig.jobs.kill(worker_name="acme", device_id=DEVICE, cause="access_off") == 1
    if pgid is not None:
        with pytest.raises(ProcessLookupError):
            while time.monotonic() - began < 2.0:
                os.killpg(pgid, 0)
                time.sleep(0.01)
    assert time.monotonic() - began < 2.0
    _refused(rig.finish(job), "access_off")


def _group(rig: Rig, job: str) -> int:
    held = rig.jobs._jobs[job]

    def hanging() -> bool:
        proc = held._proc
        if proc is None:
            return False
        table = subprocess.run(["ps", "-eo", "pgid=,args="], capture_output=True, text=True).stdout
        rows = [line.split(None, 1) for line in table.splitlines()]
        return sum(row[0] == str(proc.pid) and "sleep" in row[1] for row in rows) >= 2

    rig.until(hanging)
    assert held._proc is not None
    return held._proc.pid


def test_cut_off_during_a_fetch(rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main = rig.on_forge("refs/heads/main")
    with monkeypatch.context() as patch:
        _slow_git(rig, patch, "fetch")
        job = rig.start("git_fetch", {"repo": REPO, "wants": [main]})
        _cut(rig, job, _group(rig, job))
    # What the killed git left in the mirror does not break the next use.
    git_dir = mirror.mirror_path(rig.root, WORKER, REPO)
    (git_dir / "packed-refs.lock").touch()
    rig.open = True
    again = rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [main]}))
    assert again["state"] == "done"


def test_cut_off_during_the_upload(rig: Rig, work: Path) -> None:
    sha = rig.commit(work, "a", BOT)
    pack = rig.pack(work, sha)
    before = _forge_refs(rig)
    job = rig.start(
        "git_push",
        {"repo": REPO, "updates": [{"ref": FEATURE, "sha": sha}], "pack_size": len(pack)},
    )
    rig.until(lambda: rig.jobs.poll(job, DEVICE)["receiving"])
    rig.jobs.chunk_put(job, DEVICE, 0, pack[:-10])
    _cut(rig, job, None)
    with pytest.raises(ForgeRefusal):
        rig.jobs.chunk_put(job, DEVICE, len(pack) - 10, pack[-10:])
    assert _forge_refs(rig) == before
    assert not (rig.jobs.jobs_dir / job).exists()


def test_cut_off_between_the_checks_and_the_push(rig: Rig, work: Path) -> None:
    sha = rig.commit(work, "a", BOT)
    before = _forge_refs(rig)

    def turn_off(job: Any) -> None:
        rig.open = False

    rig.before_write = turn_off
    _refused(rig.raw_push(work, {FEATURE: sha}), "access_off")
    assert _forge_refs(rig) == before
    # The switch still reads on, but the kill has landed: the push does not start.
    rig.open = True
    rig.before_write = lambda job: job._kill(ForgeRefusal("access_off", "off"))
    _refused(rig.raw_push(work, {FEATURE: sha}), "access_off")
    assert _forge_refs(rig) == before


def test_cut_off_while_the_push_runs(rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sha = rig.commit(work, "a", BOT)
    pack = rig.pack(work, sha)
    before = _forge_refs(rig)
    _slow_git(rig, monkeypatch, "push")
    job = rig.start(
        "git_push",
        {"repo": REPO, "updates": [{"ref": FEATURE, "sha": sha}], "pack_size": len(pack)},
    )
    rig.upload(job, pack)
    _cut(rig, job, _group(rig, job))
    assert _forge_refs(rig) == before


# -- what a push that ended badly has done ------------------------------------------


def _push_ends(rig: Rig, monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    """The owner's ``git push`` runs ``script``, where ``$real "$@"`` is the push itself.

    While the file ``down`` exists the forge cannot be listed.
    """
    folder = rig.base / "ends"
    folder.mkdir(exist_ok=True)
    real = subprocess.run(["which", "git"], capture_output=True, text=True).stdout.strip()
    (folder / "git").write_text(
        f'#!/bin/sh\nreal={real}\ndown={folder}/down\nfor word in "$@"; do\n'
        f'[ "$word" = --porcelain ] && {{ {script}; }}\n'
        '[ "$word" = ls-remote ] && [ -e "$down" ] && exit 128\n'
        'done\nexec $real "$@"\n'
    )
    (folder / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.parametrize(
    "script",
    [
        '$real "$@" >/dev/null 2>&1; exit 128',  # the connection dropped before the reply
        '$real "$@" >/dev/null 2>&1; sleep 300',  # it hung, and ran out of time
        '$real "$@"; exit 1',
        'head -c 200000 /dev/zero | tr "\\0" x; echo; $real "$@"; exit',  # a very long report
        '$real "$@"; head -c 200000 /dev/zero | tr "\\0" x >&2; exit',
    ],
)
def test_a_push_that_arrived_is_never_reported_as_failed(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch, script: str
) -> None:
    sha = rig.commit(work, "a", BOT)
    monkeypatch.setattr(jobs_mod, "MAX_OUTPUT_BYTES", 100_000)
    monkeypatch.setattr(gitexec, "NETWORK_TIMEOUT_S", 2.0)
    _push_ends(rig, monkeypatch, script)
    done = rig.raw_push(work, {FEATURE: sha})
    assert done["state"] == "done", done
    assert rig.on_forge(FEATURE) == sha


def test_a_push_that_arrived_before_the_cut_off_is_reported_as_done(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = rig.commit(work, "a", BOT)
    _push_ends(rig, monkeypatch, '$real "$@"; sleep 300')
    pack = rig.pack(work, sha)
    job = rig.start(
        "git_push",
        {"repo": REPO, "updates": [{"ref": FEATURE, "sha": sha}], "pack_size": len(pack)},
    )
    rig.upload(job, pack)
    rig.until(lambda: rig.on_forge(FEATURE) == sha)
    rig.until(lambda: "Done" in (rig.jobs.jobs_dir / job / "report").read_text())
    assert rig.jobs.kill(worker_name="acme", device_id=DEVICE, cause="access_off") == 1
    assert rig.finish(job)["state"] == "done"


def test_an_unknown_result_is_called_unknown(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = rig.commit(work, "a", BOT)
    with monkeypatch.context() as patch:
        _push_ends(rig, patch, '$real "$@" >/dev/null 2>&1; touch "$down"; exit 128')
        error = _refused(rig.raw_push(work, {FEATURE: sha}), "forge_error")
    assert "unknown whether it arrived" in error["message"]
    assert error["params"]["outcome"] == "unknown"
    # Trying again finds out.
    assert rig.raw_push(work, {FEATURE: sha})["state"] == "done"


def test_a_cut_off_push_with_no_report_is_called_unknown(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = rig.commit(work, "a", BOT)
    pack = rig.pack(work, sha)
    _slow_git(rig, monkeypatch, "push")
    job = rig.start(
        "git_push",
        {"repo": REPO, "updates": [{"ref": FEATURE, "sha": sha}], "pack_size": len(pack)},
    )
    rig.upload(job, pack)
    _cut(rig, job, _group(rig, job))
    assert "unknown" in _refused(rig.finish(job), "access_off")["message"]


def test_a_push_that_did_not_arrive_says_so(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = rig.commit(work, "a", BOT)
    with monkeypatch.context() as patch:
        _push_ends(rig, patch, "exit 128")
        error = _refused(rig.raw_push(work, {FEATURE: sha}), "forge_error")
    assert "Nothing had arrived" in error["message"]
    # The forge's own refusal is an answer, and needs no second question.
    hook = rig.bare() / "hooks" / "pre-receive"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\necho no thanks >&2\nexit 1\n")
    hook.chmod(0o755)
    error = _refused(rig.raw_push(work, {FEATURE: sha}), "forge_error")
    assert "no thanks" in error["message"]
    assert "unknown" not in error["message"] and "arrived" not in error["message"]


def test_git_push_tells_the_person_that_the_result_is_unknown(
    rig: Rig, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = rig.session()
    rig.git("remote", "set-url", "origin", URL, cwd=work)
    rig.commit(work, "a", BOT)
    _push_ends(rig, monkeypatch, '$real "$@" >/dev/null 2>&1; touch "$down"; exit 128')
    done = rig.user_git("push", "origin", f"HEAD:{FEATURE}", cwd=work, env=env, ok=False)
    assert "result unknown" in done.stderr and "unknown whether it arrived" in done.stderr
    assert "[remote failure]" in done.stderr and "rejected" not in done.stderr


@pytest.mark.parametrize("encoding", ["utf-8", "latin-1"])
def test_odd_branch_names_come_through_a_clone(rig: Rig, encoding: str) -> None:
    main = rig.on_forge("refs/heads/main")
    odd = ["x\u2028y".encode(), "main\u0085z".encode(), b"caf\xe9", "\u65e5\u672c".encode()]
    # Written as git packs them: not every disk takes such names for files.
    rig.git("pack-refs", "--all", cwd=rig.bare())
    with open(rig.bare() / "packed-refs", "wb") as packed:
        packed.writelines(
            b"%s refs/heads/%s\n" % (main.encode(), n) for n in sorted([b"main", *odd])
        )
    env = {**rig.session(), "PYTHONIOENCODING": encoding, "PYTHONUTF8": "0"}
    rig.user_git("clone", "-q", URL, "odd", cwd=rig.base, env=env)
    listed = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname:lstrip=3)", "refs/remotes/origin"],
        cwd=rig.base / "odd",
        env=env,
        capture_output=True,
        check=True,
    ).stdout.split(b"\n")
    assert {name for name in listed if name not in (b"", b"HEAD")} == {b"main", *odd}


def test_an_unusable_branch_name_is_skipped_with_a_note(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refs(*_args: Any, download: Path, **_more: Any) -> dict[str, Any]:
        sha = "1" * 40
        download.write_text(
            f"{sha}\trefs/heads/a b\n{sha}\trefs/heads/\x1b[2J\n{sha}\trefs/heads/ok\n"
        )
        return {}

    view = {"host": "gitlab.example", "owner": "acme", "key": "k"}
    monkeypatch.setattr(node_env, "known_workers", lambda root=None, refresh=True: [view])
    monkeypatch.setattr(node_env, "run_job", refs)
    sink = io.StringIO()
    remote_helper.Helper(URL, io.StringIO("list\n\n"), sink).serve()
    assert sink.getvalue() == f"{'1' * 40} refs/heads/ok\n\n"
    said = capsys.readouterr().err
    assert said.count("skipped a branch") == 2 and "\x1b" not in said


@pytest.mark.parametrize("again", [0.0, 0.02, 0.2])
def test_ctrl_c_stops_the_owner_too(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, again: float
) -> None:
    env = rig.session()
    _slow_git(rig, monkeypatch, "fetch")
    clone = subprocess.Popen(
        ["git", "clone", "-q", URL, "never"],
        cwd=rig.base,
        env=env,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        rig.until(lambda: any(job.verb == "git_fetch" and job._proc for job in _jobs(rig)))
        # The terminal signals everybody, and git then signals its helper once more.
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(clone.pid, number)
            time.sleep(again)
        rig.until(lambda: all(job.state in ("done", "failed") for job in _jobs(rig)), timeout=5.0)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(clone.pid, signal.SIGKILL)
        clone.wait()


def _jobs(rig: Rig) -> list[Any]:
    return list(rig.jobs._jobs.values())


# -- branches the bot made on somebody's commit --------------------------------------


def _made_from_main(rig: Rig, work: Path) -> str:
    """The bot pushes a new branch before its first commit: the tip is a person's commit."""
    person = rig.git("rev-parse", "HEAD", cwd=work)
    done = rig.raw_push(work, {FEATURE: person}, pack=b"")
    assert done["state"] == "done", done
    assert rig.on_forge(FEATURE) == person
    return person


def test_the_bot_goes_on_with_a_branch_it_made_from_main(rig: Rig, work: Path) -> None:
    _made_from_main(rig, work)
    # The mirror may be evicted in between; what was made is still known.
    mirror.evict(rig.root, limit=0)
    assert not mirror.mirror_path(rig.root, WORKER, REPO).exists()
    first = rig.commit(work, "first", BOT)
    assert rig.raw_push(work, {FEATURE: first})["state"] == "done"
    # Every other rule still holds for it.
    rig.facts.requests["feat/a"] = [RequestFacts(by_bot=False, auto_merge=True)]
    _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "second", BOT)}), "auto_merge_on")


@pytest.mark.parametrize("seen", [True, False])
def test_a_made_branch_that_somebody_moved_is_theirs(rig: Rig, work: Path, seen: bool) -> None:
    made = _made_from_main(rig, work)
    theirs = rig.commit(rig.seed(), "theirs", HUMAN)
    rig.git("push", "-q", str(rig.bare()), f"{theirs}:{FEATURE}", cwd=rig.seed())
    rig.git("fetch", "-q", "origin", cwd=work)
    if seen:
        # Moved back again: once seen in other hands, it stays theirs.
        rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [theirs]}))
        rig.git("update-ref", FEATURE, made, cwd=rig.bare())
    else:
        rig.git("reset", "-q", "--hard", theirs, cwd=work)
    _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "b", BOT)}), "branch_not_ours")


def test_a_made_branch_is_forgotten_when_it_disappears(rig: Rig, work: Path) -> None:
    made = _made_from_main(rig, work)
    rig.git("update-ref", "-d", FEATURE, cwd=rig.bare())
    rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [made]}))
    rig.git("update-ref", FEATURE, made, cwd=rig.bare())  # somebody else's, of the same name
    _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "b", BOT)}), "branch_not_ours")


def test_a_branch_somebody_made_at_the_same_moment_is_theirs(rig: Rig, work: Path) -> None:
    person = rig.git("rev-parse", "HEAD", cwd=work)

    def race(job: Any) -> None:
        rig.git("update-ref", FEATURE, person, cwd=rig.bare())

    rig.before_write = race
    rig.raw_push(work, {FEATURE: person}, pack=b"")
    rig.before_write = None
    _refused(rig.raw_push(work, {FEATURE: rig.commit(work, "b", BOT)}), "branch_not_ours")


def test_the_record_of_made_branches_can_be_asked(rig: Rig, work: Path) -> None:
    ctx = SimpleNamespace(worker=WORKER, server=SimpleNamespace(root=rig.root))
    person = rig.git("rev-parse", "HEAD", cwd=work)
    assert not mirror.was_made_by_bot(ctx, REPO, FEATURE, person)
    _made_from_main(rig, work)
    assert mirror.was_made_by_bot(ctx, REPO, FEATURE, person)
    assert not mirror.was_made_by_bot(ctx, REPO, FEATURE, "0" * 40)
    assert not mirror.was_made_by_bot(ctx, REPO, FEATURE, "")
    assert not mirror.was_made_by_bot(ctx, REPO, "refs/heads/other", person)
    assert not mirror.was_made_by_bot(ctx, "acme/gadget", FEATURE, person)
    rig.facts.bot = BotIdentity("other-bot", "other-bot@example.test")
    assert not mirror.was_made_by_bot(ctx, REPO, FEATURE, person)


def test_a_branch_the_forge_itself_calls_protected_refuses_the_whole_push(
    rig: Rig, work: Path
) -> None:
    before = _forge_refs(rig)
    sha = rig.commit(work, "a", BOT)
    rig.facts.protected_by_name = {"feat/guarded"}
    error = _refused(
        rig.raw_push(work, {FEATURE: sha, "refs/heads/feat/guarded": sha}), "protected_branch"
    )
    assert "feat/guarded" in error["message"]
    assert _forge_refs(rig) == before
    # Asked again after the upload: it can become protected meanwhile.
    rig.facts.protected_by_name = set()
    rig.facts.asked.clear()
    assert rig.raw_push(work, {FEATURE: sha})["state"] == "done"
    assert rig.facts.asked == [("feat/a",), ("feat/a",)]


def test_whose_branch_it_is() -> None:
    bot = BotIdentity(*BOT)

    def ask(tip: BranchTip | None, made: bool = False) -> None:
        require_bot_branch(ref=FEATURE, tip=tip, bot=bot, made=made)

    ask(None)
    ask(BranchTip("1" * 40, *BOT))
    ask(BranchTip("1" * 40, *HUMAN), made=True)
    for person in (HUMAN, (BOT[0], HUMAN[1]), (HUMAN[0], BOT[1]), ("", "")):
        with pytest.raises(ForgeRefusal) as refused:
            ask(BranchTip("1" * 40, *person))
        assert refused.value.code == "branch_not_ours"


def test_only_a_branch_the_bot_made_is_remembered(rig: Rig, work: Path) -> None:
    person = rig.git("rev-parse", "HEAD", cwd=work)
    rig.git("update-ref", FEATURE, person, cwd=rig.bare())
    # Nothing to do, a dry run, or another spelling: none of them makes the branch the bot's.
    rig.raw_push(work, {FEATURE: person}, pack=b"")
    rig.raw_push(work, {"refs/heads/feat/dry": person}, pack=b"", dry_run=True)
    rig.git("update-ref", "refs/heads/feat/dry", person, cwd=rig.bare())
    rig.raw_push(work, {"refs/heads/FEAT/a": person}, pack=b"")
    sha = rig.commit(work, "b", BOT)
    for ref in (FEATURE, "refs/heads/feat/dry"):
        _refused(rig.raw_push(work, {ref: sha}), "branch_not_ours")
    # Another bot on the same repository did not make it either.
    rig.facts.bot = BotIdentity("other-bot", "other-bot@example.test")
    rig.git("reset", "-q", "--hard", person, cwd=work)
    other = rig.commit(work, "c", ("other-bot", "other-bot@example.test"))
    _refused(rig.raw_push(work, {"refs/heads/FEAT/a": other}), "branch_not_ours")


# -- mirrors ----------------------------------------------------------------------


def test_the_least_recently_used_mirror_goes_first(rig: Rig) -> None:
    rig.make_repo("acme/gadget")
    for repo in ("acme/widget", "acme/gadget"):
        rig.facts.canonical_path = repo
        main = rig.on_forge("refs/heads/main", repo)
        rig.finish(rig.start("git_fetch", {"repo": repo, "wants": [main]}))
    old, new = (
        mirror.mirror_path(rig.root, WORKER, f"acme/{name}") for name in ("widget", "gadget")
    )
    assert old.exists() and new.exists()
    size = sum(path.stat().st_size for path in new.rglob("*") if path.is_file())
    with mirror._lock_for(old):
        mirror.evict(rig.root, limit=0)
        assert old.exists() and not new.exists()  # one in use is never deleted
    mirror.evict(rig.root, limit=size * 10)
    assert old.exists()
    mirror.evict(rig.root, limit=0)
    assert not old.exists()


def test_many_packs_are_combined_and_deleted_branches_forgotten(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mirror, "MAX_PACKS", 2)
    for step in range(5):
        rig.commit(rig.seed(), f"step {step}", HUMAN)
        rig.git("push", "-q", str(rig.bare()), "main", cwd=rig.seed())
        main = rig.on_forge("refs/heads/main")
        assert (
            rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [main]}))["state"] == "done"
        )
    packs = mirror.mirror_path(rig.root, WORKER, REPO) / "objects/pack"
    assert len(list(packs.glob("*.pack"))) <= 3


def test_hooks_in_a_mirror_do_not_run(rig: Rig, work: Path) -> None:
    """The mirror is made without any; one that got there some other way must stay dead."""
    main = rig.on_forge("refs/heads/main")
    rig.finish(rig.start("git_fetch", {"repo": REPO, "wants": [main]}))
    hooks = mirror.mirror_path(rig.root, WORKER, REPO) / "hooks"
    hooks.mkdir(exist_ok=True)
    ran = rig.base / "hook-ran"
    for name in ("reference-transaction", "pre-push", "post-checkout", "pre-auto-gc"):
        (hooks / name).write_text(f"#!/bin/sh\necho {name} >> {ran}\n")
        (hooks / name).chmod(0o755)
    rig.commit(rig.seed(), "two", HUMAN)
    rig.git("push", "-q", str(rig.bare()), "main", cwd=rig.seed())
    assert rig.raw_push(work, {FEATURE: rig.commit(work, "a", BOT)})["state"] == "done"
    assert not ran.exists()


def test_two_jobs_on_one_mirror_take_turns(rig: Rig) -> None:
    main = rig.on_forge("refs/heads/main")
    jobs = [rig.start("git_fetch", {"repo": REPO, "wants": [main]}) for _ in range(6)]
    assert {rig.finish(job)["state"] for job in jobs} == {"done"}
