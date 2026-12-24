"""A GitLab and a GitHub bot on one owner: neither reaches the other's repositories, and the
operator's personal GitHub lend reaches neither's.

The frames cross a real link between two relays; the node's side is the raw ``ask`` with any
fields it likes, except where a test runs the shipped commands.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from local_operator import settings_io
from local_operator.config import ConfigManager
from local_operator.network import relay
from local_operator.network.credentials import github as personal
from local_operator.network.credentials.forge import (
    api,
    dispatch,
    gitexec,
    github_api,
    github_tokens,
    gitlab_api,
    node_env,
    workers,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.types import lent_forge_key
from local_operator.secrets import access
from tests.fixtures import fake_github, fake_gitlab
from tests.unit.network.finite_recovery import restore_finite
from tests.unit.network.test_credentials_real_link import (  # noqa: F401 — fixtures
    _lop_network,
    _pull,
    devices,
    idp,
    mesh,
    stub_provider,
)

LAB, HUB = workers.forge_key("lab"), workers.forge_key("hub")
LAB_REPO, HUB_REPO = "acme/app", "globex/app"
SECRETS = {
    "LAB_BOT_MARKER_NAME": fake_gitlab.TOKEN,
    "HUB_APP_MARKER_NAME": fake_github.app_key()[0],
}
WORKERS: dict[str, Any] = {
    "lab": {
        "host": "gitlab.example",
        "owner": "acme",
        "login": "acme-bot",
        "bot_id": fake_gitlab.BOT_ID,
        "secret": "LAB_BOT_MARKER_NAME",
    },
    "hub": {
        "host": "github.com",
        "owner": "globex",
        "login": fake_github.LOGIN,
        "bot_id": fake_github.BOT_ID,
        "app_id": fake_github.APP_ID,
        "installation_id": fake_github.INSTALLATION_ID,
        "secret": "HUB_APP_MARKER_NAME",
    },
}
BOT_EMAIL = f"{fake_github.BOT_ID}+{fake_github.LOGIN}@users.noreply.github.com"


def _configure(root: Path, **forge: Any) -> None:
    path = root / "config.yml"
    config = yaml.safe_load(path.read_text("utf-8")) if path.exists() else {}
    config = {"version": "0.0.0", **(config or {})}
    network = config.setdefault("values", {}).setdefault("network", {})
    network.setdefault("credentials", {})["forge"] = {"workers": WORKERS, **forge}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


@pytest.fixture
def both(mesh: Any, monkeypatch: Any) -> Iterator[Any]:  # noqa: F811
    real = access.retrieve_secret

    def retrieve(name: str, root: Any = None) -> bytes:
        return SECRETS[name].encode() if name in SECRETS else real(name, root)

    monkeypatch.setattr(access, "retrieve_secret", retrieve)
    owner, node = mesh.a, mesh.b
    with fake_gitlab.running_gitlab() as lab, fake_github.running_github() as hub:
        monkeypatch.setattr(gitlab_api, "TRANSPORT", lab.transport())
        monkeypatch.setattr(github_tokens, "TRANSPORT", hub.transport())
        monkeypatch.setattr(api, "_resolve", lambda host: [hub.ip])
        # Each forge also has a repository under the OTHER bot's owner name.
        for path in (LAB_REPO, HUB_REPO):
            lab.add_project(path)
            hub.add_repo(path)
        hub.installed_on = "globex/"
        _configure(owner.root, github_enabled=True)
        for key in (LAB, HUB):
            assert _lop_network("credential", "share", key, "--with", node.identity.name) == 0
        _pull(mesh)
        try:
            yield SimpleNamespace(mesh=mesh, owner=owner, node=node, lab=lab, hub=hub)
        finally:
            dispatch.close_jobs(owner)
        lab.assert_only_allowed_writes()
        hub.assert_only_allowed_writes()
        assert hub.live_tokens == []


def _run(both: Any, key: str, verb: str, **fields: Any) -> Any:
    lent = lent_forge_key(key, both.owner.identity.device_id)
    return node_env.run_job(
        lent, verb, fields, request_id=node_env.new_request_id(), root=both.node.root
    )


def _refused(both: Any, key: str, verb: str, **fields: Any) -> str:
    with pytest.raises(ForgeRefusal) as caught:
        _run(both, key, verb, **fields)
    return caught.value.code


def test_each_bot_serves_its_own_owner_and_no_other(both: Any) -> None:
    assert _run(both, LAB, "check", repo=LAB_REPO)["worker"] == "acme-bot"
    assert _run(both, HUB, "check", repo=HUB_REPO)["worker"] == fake_github.LOGIN
    github_tokens.wait_for_deletions()  # those of the jobs before arrive on their own time
    seen = len(both.lab.requests), len(both.hub.requests)
    oid = "a" * 40
    calls: list[tuple[str, dict[str, Any]]] = [
        ("check", {}),
        ("open", {"title": "x", "source": "feature/x", "target": "main"}),
        ("comment", {"number": 1, "body": "x"}),
        ("diff", {"number": 1}),
        ("git_refs", {}),
        ("git_fetch", {"wants": [oid]}),
        ("git_push", {"updates": [{"ref": "refs/heads/x", "sha": oid}], "pack_size": 0}),
    ]
    for key, theirs in ((LAB, HUB_REPO), (HUB, LAB_REPO)):
        for repo in (theirs, theirs.upper(), f"{theirs}.git", "initech/app"):
            for verb, fields in calls:
                assert _refused(both, key, verb, repo=repo, **fields) == "wrong_org", (key, verb)
    assert (len(both.lab.requests), len(both.hub.requests)) == seen


@pytest.mark.parametrize(
    ("off", "other", "repo"), [(HUB, LAB, HUB_REPO), (LAB, HUB, LAB_REPO)], ids=["hub", "lab"]
)
def test_one_switch_off_leaves_no_way_round_through_the_other(
    both: Any, off: str, other: str, repo: str
) -> None:
    name = both.node.identity.name
    assert _lop_network("credential", "revoke", off, "--from", name) == 0
    github_tokens.wait_for_deletions()  # those of the jobs before arrive on their own time
    seen = len(both.lab.requests), len(both.hub.requests)
    assert _refused(both, off, "check", repo=repo) == "access_off"
    assert _refused(both, other, "check", repo=repo) == "wrong_org"
    assert (len(both.lab.requests), len(both.hub.requests)) == seen


def _raw(both: Any, **frame: Any) -> dict[str, Any]:
    """One hand-built frame from the node's relay to the owner's."""
    node = both.node
    link, _why = node._ensure_link_with_reason(both.owner.identity.device_id)  # noqa: SLF001
    reply = link.request({"op": "net_broker", "req": node._next_relay_req(), **frame}, timeout=20.0)
    return reply["detail"]


def test_github_workers_are_off_until_the_owner_turns_them_on(both: Any) -> None:
    job = _raw(both, kind="forge_start", key=HUB, verb="check", fields={"repo": HUB_REPO})["job"]
    while _raw(both, kind="forge_poll", key=HUB, job=job)["state"] not in ("done", "failed"):
        pass
    github_tokens.wait_for_deletions()
    seen = len(both.hub.requests)
    for value in ({}, {"github_enabled": False}, {"github_enabled": "true"}):
        _configure(both.owner.root, **value)
        shown = _raw(both, kind="forge_describe", key=LAB)["workers"]
        names = [view["name"] for view in shown]
        assert names == ["lab"]
        for frame in (
            {"kind": "forge_describe"},
            {"kind": "forge_start", "verb": "check", "fields": {"repo": HUB_REPO}},
            {"kind": "forge_poll", "job": job},
            {"kind": "forge_cancel", "job": job},
            {"kind": "forge_chunk_put", "job": job, "offset": 0, "data": ""},
            {"kind": "forge_chunk_get", "job": job, "offset": 0, "limit": 1},
        ):
            assert _raw(both, key=HUB, **frame)["code"] == "access_off", frame
        assert _run(both, LAB, "check", repo=LAB_REPO)["repo"] == LAB_REPO
        assert len(both.hub.requests) == seen
    name = both.node.identity.name
    assert _lop_network("credential", "share", HUB, "--with", name) != 0
    _configure(both.owner.root, github_enabled=True)
    assert [view["name"] for view in _raw(both, kind="forge_describe", key=HUB)["workers"]] == [
        "hub"
    ]


@pytest.mark.parametrize("how", ["revoke", "shutdown"])
def test_a_cut_off_deletes_the_token_of_a_running_operation(
    both: Any, monkeypatch: Any, how: str
) -> None:
    held, go = threading.Event(), threading.Event()

    def stuck(self: Any) -> dict[str, Any]:
        held.set()
        go.wait(30)
        return {}

    monkeypatch.setattr(github_api.Github, "check", stuck)
    try:
        _raw(both, kind="forge_start", key=HUB, verb="check", fields={"repo": HUB_REPO})
        assert held.wait(20) and len(both.hub.live_tokens) == 1
        if how == "revoke":
            name = both.node.identity.name
            assert _lop_network("credential", "revoke", HUB, "--from", name) == 0
            until = time.monotonic() + 20
            while both.hub.live_tokens and time.monotonic() < until:
                time.sleep(0.02)
        else:
            dispatch.close_jobs(both.owner)
        assert both.hub.live_tokens == [] and not go.is_set()
    finally:
        go.set()


@pytest.mark.parametrize("how", ["revoke", "shutdown", "cancel"])
def test_a_cut_off_deletes_the_token_that_ends_a_draft(
    both: Any, monkeypatch: Any, how: str
) -> None:
    """Held between the making of the strong token and the one call it is for."""
    held, go = threading.Event(), threading.Event()
    strong = {"metadata": "read", **github_api.END_DRAFT}

    def live() -> list[Any]:
        return [made for made in both.hub.live_tokens if made.permissions == strong]

    def stuck(self: Any, *_: Any, read_token: Any, **__: Any) -> dict[str, Any]:
        read_token()
        held.set()
        go.wait(30)
        raise ForgeRefusal("forge_error", "stopped")

    repo = both.hub.repos[HUB_REPO]
    number = both.hub.add_pull(repo, draft=True)
    monkeypatch.setattr(github_api.Github, "_graphql", stuck)
    try:
        fields = {"repo": HUB_REPO, "number": number}
        started = _raw(both, kind="forge_start", key=HUB, verb="ready", fields=fields)
        assert held.wait(20) and len(live()) == 1
        if how == "revoke":
            name = both.node.identity.name
            assert _lop_network("credential", "revoke", HUB, "--from", name) == 0
        elif how == "cancel":
            _raw(both, kind="forge_cancel", key=HUB, job=started["job"])
        else:
            dispatch.close_jobs(both.owner)
        until = time.monotonic() + 20
        while live() and time.monotonic() < until:
            time.sleep(0.02)
        assert live() == [] and not go.is_set()
        assert repo.pulls[number]["draft"] is True
    finally:
        go.set()


@pytest.mark.parametrize("answer", ["done", "refused"])
def test_the_token_that_ends_a_draft_stays_on_the_owner(
    both: Any, monkeypatch: Any, caplog: Any, tmp_path: Path, answer: str
) -> None:
    """Looked for in every frame, log line, child process, variable and file of both devices,
    also at the very moment it is in use."""
    caplog.set_level("DEBUG")
    frames: list[str] = []
    children: list[str] = []
    real_write, real_popen = relay.PeerLink._write, subprocess.Popen.__init__

    def write(self: Any, frame: dict[str, Any]) -> None:
        frames.append(repr(frame))
        real_write(self, frame)

    def popen(self: Any, *args: Any, **kwargs: Any) -> None:
        children.append(repr((args, kwargs)))
        real_popen(self, *args, **kwargs)

    monkeypatch.setattr(relay.PeerLink, "_write", write)
    monkeypatch.setattr(subprocess.Popen, "__init__", popen)
    marker, used = fake_github.MINTED, []

    def nowhere() -> None:
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert marker.encode() not in path.read_bytes(), path
        told = [*frames, *children, caplog.text, repr(dict(os.environ)), repr(sys.argv)]
        assert not [text for text in told if marker in text]

    real = both.hub._graphql

    def graphql(body: Any, mine: Any) -> Any:
        (value,) = [value for value, made in both.hub.tokens.items() if made is mine]
        used.append(mine.permissions)
        nowhere()
        if answer == "refused":
            return 200, {"data": None, "errors": [{"message": f"denied for {value}"}]}, {}
        return real(body, mine)

    monkeypatch.setattr(both.hub, "_graphql", graphql)
    assert both.owner.root.is_relative_to(tmp_path) and both.node.root.is_relative_to(tmp_path)
    number = both.hub.add_pull(both.hub.repos[HUB_REPO], draft=True)
    if answer == "done":
        assert _run(both, HUB, "ready", repo=HUB_REPO, number=number)["draft"] is False
    else:
        with pytest.raises(ForgeRefusal) as caught:
            _run(both, HUB, "ready", repo=HUB_REPO, number=number)
        assert "denied for" in str(caught.value) and marker not in repr(caught.value.to_detail())
    github_tokens.wait_for_deletions()
    assert used == [{"metadata": "read", **github_api.END_DRAFT}] and both.hub.live_tokens == []
    assert any("forge_start" in frame for frame in frames)
    nowhere()


def test_merging_and_reviewing_are_no_verbs_on_either_forge(both: Any) -> None:
    github_tokens.wait_for_deletions()  # those of the jobs before arrive on their own time
    seen = len(both.lab.requests), len(both.hub.requests)
    for key, repo in ((LAB, LAB_REPO), (HUB, HUB_REPO)):
        for verb in ("merge", "approve", "review", "auto_merge", "dispatch", "rerun", "graphql"):
            assert _refused(both, key, verb, repo=repo, number=1) == "mac_only"
    assert (len(both.lab.requests), len(both.hub.requests)) == seen


def test_the_shipped_commands_work_on_both_forges(
    both: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    bare, seed = tmp_path / "forge.git", tmp_path / "seed"
    plain = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "LOCAL_OPERATOR_CONFIG_DIR": str(both.node.root),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
    }

    def run(*argv: str, cwd: Path = tmp_path, env: Any = None, ok: bool = True) -> str:
        done = subprocess.run(
            argv, cwd=cwd, env=env or plain, capture_output=True, text=True, timeout=120
        )
        assert (done.returncode == 0) is ok, done.stderr
        return done.stdout if ok else done.stderr

    person = ("-c", "user.name=A Person", "-c", "user.email=person@globex.example")
    run("git", "init", "-q", "--bare", "-b", "main", str(bare))
    run("git", "init", "-q", "-b", "main", str(seed))
    run("git", *person, "commit", "-q", "--allow-empty", "-m", "start", cwd=seed)
    run("git", "push", "-q", str(bare), "main", cwd=seed)
    asked: list[str] = []

    def local(_worker: Any, repo: str) -> str:
        asked.append(repo)
        return f"file://{bare}"

    monkeypatch.setattr(gitexec, "ALLOWED_PROTOCOLS", ("file",))
    monkeypatch.setattr(gitexec, "remote_url", local)
    env = {**plain, **node_env.session_env(plain, root=both.node.root)}
    run("git", "clone", "-q", f"https://github.com/{HUB_REPO}", "work", env=env)
    work = tmp_path / "work"
    run("git", "switch", "-q", "-c", "feature/new", cwd=work, env=env)
    run("git", "commit", "-q", "--allow-empty", "-m", "x", cwd=work, env=env)
    run("git", "push", "-q", "origin", "feature/new", cwd=work, env=env)
    who = run("git", "log", "-1", "--format=%an <%ae>", "feature/new", cwd=bare).strip()
    assert who == f"{fake_github.LOGIN} <{BOT_EMAIL}>"
    (work / ".github/workflows").mkdir(parents=True)
    (work / ".github/workflows/ci.yml").write_text("on: push\n")
    run("git", "add", "-A", cwd=work, env=env)
    run("git", "commit", "-q", "-m", "flow", cwd=work, env=env)
    assert "[workflow_file]" in run("git", "push", "origin", "HEAD", cwd=work, env=env, ok=False)

    agent = (sys.executable, "-m", "local_operator.network.credentials.forge.agent_cli")
    repo = both.hub.repos[HUB_REPO]
    repo.branches.add("feature/new")
    told = run(*agent, "check", cwd=work, env=env)
    assert told == (
        f"worker={fake_github.LOGIN} id={fake_github.BOT_ID} repo={HUB_REPO} "
        "expires=2027-01-31T10:00:00Z\n"
    )
    opened = ("open", "--source", "feature/new", "--target", "main", "--title", "X")
    run(*agent, *opened, cwd=work, env=env)
    assert repo.pulls[1]["head"]["ref"] == "feature/new"

    # The other owner's repositories on the same host are nobody's: git asks no bot for them.
    asked.clear()
    refused = {**env, "GIT_ALLOW_PROTOCOL": "file"}
    run("git", "ls-remote", f"https://github.com/{LAB_REPO}", env=refused, ok=False)
    run("git", "ls-remote", f"https://gitlab.example/{HUB_REPO}", env=refused, ok=False)
    assert asked == []
    for path in Path(both.node.root).rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert fake_github.MINTED.encode() not in content, path
            assert b"PRIVATE KEY" not in content, path


@pytest.mark.parametrize(("key", "repo"), [(HUB, HUB_REPO), (LAB, LAB_REPO)], ids=["hub", "lab"])
def test_a_comment_cut_off_by_a_revoke_is_unknown_and_then_written_once(
    both: Any, key: str, repo: str, tmp_path: Path
) -> None:
    fake = both.hub if key == HUB else both.lab
    if key == HUB:
        both.hub.add_pull(both.hub.repos[repo])
    else:
        both.lab.add_request(both.lab.projects[repo])
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "LOCAL_OPERATOR_CONFIG_DIR": str(both.node.root),
        "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
    }

    def comment(device: str) -> subprocess.CompletedProcess[str]:
        words = ("comment", "1", "--repo", repo, "--body", "Done", "--device", device)
        module = "local_operator.network.credentials.forge.agent_cli"
        return subprocess.run(
            [sys.executable, "-m", module, *words],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def comments() -> int:
        return len([seen for seen in fake.requests if _is_comment(seen)])

    owner, node = both.owner.identity.name, both.node.identity.name
    wrong = comment("tower")
    assert wrong.returncode == 1 and f"--device with one of {owner}." in wrong.stderr
    assert comments() == 0

    # The forge takes the comment, and its answer is held back until the switch is off.
    real, taken, go = fake._route, threading.Event(), threading.Event()

    def route(*args: Any) -> Any:
        answer = real(*args)
        if comments() and not taken.is_set():
            taken.set()
            go.wait(30)
        return answer

    fake._route = route
    done: list[Any] = []
    thread = threading.Thread(target=lambda: done.append(comment(owner)))
    thread.start()
    assert taken.wait(60)
    assert _lop_network("credential", "revoke", key, "--from", node) == 0
    thread.join(60)
    go.set()
    (lost,) = done
    assert lost.returncode == 1 and lost.stderr.startswith("[access_off] "), lost.stderr
    assert "unknown whether this was done" in lost.stderr
    off = comment(owner)
    assert off.stderr.startswith("[access_off] ") and comments() == 1

    restore_finite(both.owner.root, key, node, scope="device")
    _pull(both.mesh)
    again = comment(owner)
    assert again.returncode == 0, again.stderr
    assert comments() == 1


def _is_comment(seen: Any) -> bool:
    return seen.method == "POST" and seen.path.endswith(("/comments", "/notes"))


@pytest.mark.parametrize(("key", "repo"), [(HUB, HUB_REPO), (LAB, LAB_REPO)], ids=["hub", "lab"])
def test_a_revoke_this_device_knows_of_is_not_called_offline(
    both: Any, key: str, repo: str
) -> None:
    assert _lop_network("credential", "revoke", key, "--from", both.node.identity.name) == 0
    _pull(both.mesh)
    both.owner.stop()
    assert _refused(both, key, "check", repo=repo) == "access_off"
    # Without a revoke, silence is only silence.
    other, theirs = (LAB, LAB_REPO) if key == HUB else (HUB, HUB_REPO)
    assert _refused(both, other, "check", repo=theirs) == "mac_offline"


# -- the operator's own lend --------------------------------------------------------------


LISTED = ["globex/app", "Globex/Other", "acme/app", "me/dotfiles"]


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("explicit", [True, False])
def test_the_personal_lend_leaves_out_every_owner_with_a_github_bot(
    explicit: bool, enabled: bool, tmp_path: Path, monkeypatch: Any
) -> None:
    _configure(tmp_path, github_enabled=enabled)
    monkeypatch.setattr(personal, "_enumerate", lambda *_, **__: list(LISTED))
    if explicit:
        monkeypatch.setattr(personal, "explicit_repositories", lambda root=None: tuple(LISTED))

    def lent() -> tuple[str, ...]:
        found = personal.designation(tmp_path, source=personal.SOURCE_TOKEN, token="t")
        return found.repositories

    # ``acme`` has a bot on GitLab only, so github.com/acme stays an ordinary owner.
    assert lent() == ("acme/app", "me/dotfiles")
    assert lent() == ("acme/app", "me/dotfiles")  # from the saved list this time
    _configure(tmp_path, workers={**WORKERS, "hub": {"host": "github.com"}})
    assert lent() == ()
    _configure(tmp_path, workers={})
    assert lent() == tuple(LISTED)


def test_no_settings_writer_can_turn_github_workers_on(tmp_path: Path) -> None:
    _configure(tmp_path)
    setting = settings_io.BY_KEY[workers.GITHUB_ENABLED_SETTING]
    manager = ConfigManager(tmp_path)
    with pytest.raises(ValueError, match="config.yml"):
        settings_io.write_setting(manager, setting, True)
    assert not workers.is_kind_on(workers.load_workers(tmp_path)["hub"], tmp_path)
