"""The borrower's side: session settings, and git over two real relays."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network import audit, identity, relay, store
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials.forge import dispatch, facts, gitexec, node_env
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.github import git_env_for_token
from local_operator.network.credentials.types import (
    CredentialPlacementEntry,
    lent_forge_key,
    split_lent_forge_key,
)
from tests.unit.network import conftest as net_fixtures  # noqa: F401
from tests.unit.network.forge_git_rig import (
    BOT,
    HANDLERS,
    KEY,
    Rig,
    clean_env,
    tls_forge,
)
from tests.unit.network.test_forge_workers import (
    ACME,
    SECRET_NAME,
    SECRET_VALUE,
    _configure,
    _raw,
    _seed_secret,
    _switch,
)
from tests.unit.network.test_relay_e2e import (  # noqa: F401 — fixtures by import
    _pair,
    devices,
    serve_shaped_relay,
)

VIEW = {
    "name": "acme",
    "host": "gitlab.example",
    "owner": "acme",
    "key": KEY,
    "identity": {"name": BOT[0], "email": BOT[1]},
}
URL = "https://gitlab.example/acme/widget.git"


def _config(env: dict[str, str]) -> list[tuple[str, str]]:
    return [
        (env[f"GIT_CONFIG_KEY_{index}"], env[f"GIT_CONFIG_VALUE_{index}"])
        for index in range(int(env["GIT_CONFIG_COUNT"]))
    ]


@pytest.fixture()
def lent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(node_env, "known_workers", lambda root=None, refresh=True: [VIEW])


# -- the environment ----------------------------------------------------------


def test_nothing_is_added_when_no_worker_is_lent(tmp_path: Path) -> None:
    assert node_env.session_env({"PATH": "/bin"}, root=tmp_path) == {}
    assert list(tmp_path.iterdir()) == []


def test_the_settings_follow_the_github_logins(lent: None, tmp_path: Path) -> None:
    github = git_env_for_token("gh-token")
    env = {**github, **node_env.session_env({"PATH": "/bin", **github}, root=tmp_path)}
    config = _config(env)
    assert config[:3] == _config(github)
    assert ("url.lop-forge::https://gitlab.example/acme/.insteadOf", URL[:-10]) in config
    assert env["PATH"].endswith(":/bin")
    # Git reads the whole list, both parts of it.
    done = subprocess.run(
        ["git", "config", "--get-all", "credential.https://github.com.helper"],
        env={**clean_env(tmp_path), **env},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "git-helper" in done.stdout


def test_a_persons_own_numbered_settings_survive_a_filtered_environment(
    lent: None, tmp_path: Path
) -> None:
    base = {
        "PATH": "/bin",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "core.pager",
        "GIT_CONFIG_VALUE_0": "less",
        # Entry 1 is missing, which would stop git altogether if it were counted.
    }
    assert _config(node_env.session_env(base, root=tmp_path))[0] == ("core.pager", "less")


def test_only_the_two_commands_are_put_on_the_path(lent: None, tmp_path: Path) -> None:
    env = node_env.session_env({"PATH": "/bin"}, root=tmp_path)
    folder = Path(env["PATH"].split(os.pathsep)[0])
    assert {path.name for path in folder.iterdir()} <= {"git-remote-lop-forge", "forge-agent"}


def test_with_two_lent_bots_plain_git_commits_as_the_one_it_pushes_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    other = {**VIEW, "key": "forge:other", "identity": {"name": "Other", "email": "o@x.example"}}
    monkeypatch.setattr(node_env, "known_workers", lambda root=None, refresh=True: [VIEW, other])
    env = {**clean_env(tmp_path), **node_env.session_env(clean_env(tmp_path), root=tmp_path)}
    repo = tmp_path / "repo"
    for args in (["init", "-q", str(repo)], ["-C", str(repo), "remote", "add", "origin", URL]):
        subprocess.run(["git", *args], env=env, check=True)
    argv = ["git", "-C", str(repo), "config", "user.email"]
    done = subprocess.run(argv, env=env, capture_output=True, text=True)
    pushes_with = node_env.worker_for_url("gitlab.example", "acme/widget")
    assert pushes_with is not None and done.stdout == f"{pushes_with['identity']['email']}\n"


def test_a_name_with_quotes_reaches_git_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    name = 'Acme "the" Bot; #1 \\ x'
    view = {**VIEW, "identity": {"name": name, "email": BOT[1]}}
    monkeypatch.setattr(node_env, "known_workers", lambda root=None, refresh=True: [view])
    env = {**clean_env(tmp_path), **node_env.session_env(clean_env(tmp_path), root=tmp_path)}
    repo = tmp_path / "repo"
    for args in (["init", "-q", str(repo)], ["-C", str(repo), "remote", "add", "origin", URL]):
        subprocess.run(["git", *args], env=env, check=True)
    done = subprocess.run(
        ["git", "-C", str(repo), "config", "user.name"], env=env, capture_output=True, text=True
    )
    assert done.stdout == f"{name}\n"


@pytest.mark.parametrize(
    "change",
    [
        {"host": "gitlab.example/x"},
        {"host": "-evil"},
        {"owner": "acme\n[core]"},
        {"owner": "acme/../other"},
        {"owner": ""},
        {"host": 5},
    ],
)
def test_a_view_that_is_unsafe_to_configure_is_ignored(change: dict[str, Any]) -> None:
    assert node_env._checked_view({**VIEW, **change}) is None


def test_an_unusable_identity_is_dropped_but_not_the_worker() -> None:
    view = node_env._checked_view({**VIEW, "identity": {"name": "a\nb", "email": "x"}})
    assert view is not None and "identity" not in view


def test_a_peers_message_cannot_control_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    detail = {"kind": "error", "code": "made_up", "message": "a\x1b[2Jb\r", "params": {"code": 1}}
    monkeypatch.setattr(store, "find_own_relay", lambda root=None: object())
    monkeypatch.setattr(relay, "control_request", lambda *a, **k: {"detail": detail})
    with pytest.raises(ForgeRefusal) as refused:
        node_env.ask(KEY, "forge_poll")
    assert (refused.value.code, refused.value.message) == ("forge_error", "a[2Jb")


# -- the relay's local op --------------------------------------------------------


class _Client:
    self_device = "me"
    network_id = "net"
    placement = SimpleNamespace(root=None)

    def __init__(self, owner: str = "mac") -> None:
        self.owner = owner
        self.sent: list[tuple[str, dict[str, Any]]] = []

    def owner_of(self, key: str) -> str:
        return self.owner

    def owner_label(self, key: str) -> str:
        return "the-mac"

    def entry(self, key: str) -> Any:
        return None

    def _ask_owner_directly(self, owner: str, frame: dict[str, Any]) -> Any:
        self.sent.append((owner, frame))
        return None


def test_the_local_op_carries_only_forge_kinds_to_the_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node_env, "may_lend", lambda root, network_id, device: device == "mac")
    client = _Client()
    body = {"job": "j", "op": "net_exec", "kind": "grant", "key": "openai", "from_device": "x"}
    reply = node_env.forward(client, {"credential_key": KEY, "kind": "forge_poll", "body": body})
    assert (reply["kind"], reply["code"]) == ("error", "mac_offline")
    ((owner, frame),) = client.sent
    assert owner == "mac"
    assert (frame["op"], frame["kind"], frame["key"]) == ("net_broker", "forge_poll", KEY)
    assert (frame["from_device"], frame["job"]) == ("me", "j")

    for bad in (
        {"credential_key": KEY, "kind": "grant", "body": {}},
        {"credential_key": "openai", "kind": "forge_poll", "body": {}},
        {"credential_key": KEY, "kind": "forge_merge", "body": {}},
        {"credential_key": KEY, "kind": ["forge_poll"], "body": {}},
        {"credential_key": KEY, "kind": "forge_poll", "body": "x"},
    ):
        assert node_env.forward(client, bad)["kind"] == "error"
    for nobody in (None, _Client(""), _Client("me"), _Client("stranger")):
        frame_ = {"credential_key": KEY, "kind": "forge_poll", "body": {}}
        assert node_env.forward(nobody, frame_)["code"] == "access_off"
    assert len(client.sent) == 1


# -- two real relays ---------------------------------------------------------------


@pytest.fixture()
def mesh(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Any]:
    """Owner A and borrower B over a real link; A's real job table, git and secret store."""
    pair = request.getfixturevalue("devices")
    server_a, server_b, host, port = pair
    record, _host, _port = _pair(pair, monkeypatch, role="drive")
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(server_a.root))
    borrower = server_b.identity.device_id
    with store.mutate(record.network_id, server_a.root) as mine:
        relay.set_member_capabilities(mine, device_id=borrower, grant=["broker_credential"])
        store.save(mine, server_a.root)
    with store.mutate(record.network_id, server_b.root) as copy:
        row = copy.member(server_a.identity.device_id)
        assert row is not None
        row.endpoints = [f"{host}:{port}"]
        store.save(copy, server_b.root)
    _configure(server_a.root, {"acme": ACME})
    _seed_secret(server_a.root, SECRET_NAME, SECRET_VALUE)
    rig = Rig(tmp_path / "rig") if (tmp_path / "rig").mkdir() is None else None
    assert rig is not None
    monkeypatch.setattr(dispatch, "_handlers", dict(HANDLERS))
    monkeypatch.setattr(dispatch, "_loaded", True)
    monkeypatch.setattr(gitexec, "ALLOWED_PROTOCOLS", ("file",))
    monkeypatch.setattr(gitexec, "remote_url", lambda worker, repo: f"file://{rig.bare(repo)}")
    monkeypatch.setitem(facts._sources, "gitlab", rig.facts)
    monkeypatch.setattr(node_env, "_retry_at", {})
    server_b.start()
    made = SimpleNamespace(
        a=server_a,
        b=server_b,
        network_id=record.network_id,
        owner=server_a.identity.device_id,
        borrower=borrower,
        rig=rig,
    )
    try:
        yield made
    finally:
        server_b.stop()
        rig.close()


def _lent(mesh: Any) -> str:
    return lent_forge_key(KEY, mesh.owner)


def _share(mesh: Any) -> None:
    _switch(mesh, True)
    found = store.find_own_relay(mesh.b.root)
    assert found is not None
    relay.control_request(found, "credential_placement", timeout=30.0)


def _session(mesh: Any) -> dict[str, str]:
    base = clean_env(mesh.rig.home)
    return {**base, **node_env.session_env(base, root=mesh.b.root)}


def test_git_over_a_real_link(mesh: Any) -> None:
    rig: Rig = mesh.rig
    _share(mesh)
    env = _session(mesh)
    work = rig.base / "w"
    (rig.seed() / "large.bin").write_bytes(os.urandom(3 * 1024 * 1024))
    rig.git("add", "-A", cwd=rig.seed())
    rig.git("-c", "user.name=a", "-c", "user.email=a@b", "commit", "-qm", "large", cwd=rig.seed())
    rig.git("push", "-q", str(rig.bare()), "main", cwd=rig.seed())

    began = time.monotonic()
    rig.user_git("clone", URL, "w", cwd=rig.base, env=env)
    cloned = time.monotonic() - began
    assert (work / "large.bin").read_bytes() == (rig.seed() / "large.bin").read_bytes()
    rig.user_git("switch", "-c", "feat/a", cwd=work, env=env)
    (work / "new.txt").write_text("new")
    rig.user_git("add", "-A", cwd=work, env=env)
    rig.user_git("commit", "-m", "by the bot", cwd=work, env=env)
    began = time.monotonic()
    rig.user_git("push", "-u", "origin", "feat/a", cwd=work, env=env)
    print(f"clone of 3 MiB {cloned:.2f} s, small push {time.monotonic() - began:.2f} s")
    assert rig.on_forge("refs/heads/feat/a") == rig.git("rev-parse", "HEAD", cwd=work)
    assert rig.git("log", "-1", "--format=%an|%ae", cwd=work) == "|".join(BOT)

    before = rig.on_forge("refs/heads/feat/a")
    rig.user_git("commit", "--allow-empty", "-m", "too late", cwd=work, env=env)
    _switch(mesh, False)
    done = rig.user_git("push", "origin", "feat/a", cwd=work, env=env, ok=False)
    assert "[access_off]" in done.stderr
    assert rig.on_forge("refs/heads/feat/a") == before
    for path in mesh.b.root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            assert SECRET_VALUE.encode() not in data and SECRET_NAME.encode() not in data, path


def test_a_worker_switched_off_keeps_its_repositories_away_from_other_logins(mesh: Any) -> None:
    _share(mesh)
    assert "GIT_CONFIG_COUNT" in _session(mesh)
    _switch(mesh, False)
    found = store.find_own_relay(mesh.b.root)
    assert found is not None
    relay.control_request(found, "credential_placement", timeout=30.0)
    config = dict(_config(_session(mesh)))
    assert "url.lop-forge::https://gitlab.example/acme/.insteadOf" in config


def _refusal(mesh: Any) -> ForgeRefusal:
    with pytest.raises(ForgeRefusal) as refused:
        node_env.ask(_lent(mesh), "forge_describe", root=mesh.b.root)
    assert mesh.owner in refused.value.message
    return refused.value


@pytest.mark.parametrize("writes", [True, False])
def test_an_owner_lost_after_the_start_leaves_a_write_unknown(
    monkeypatch: pytest.MonkeyPatch, writes: bool
) -> None:
    def ask(key: str, kind: str, body: Any, **_more: Any) -> dict[str, Any]:
        if kind == "forge_start":
            return {"job": "j"}
        raise ForgeRefusal("mac_offline", "the owner is not reachable.")

    monkeypatch.setattr(node_env, "ask", ask)
    monkeypatch.setattr(node_env, "RECONNECT_S", -1.0)
    with pytest.raises(ForgeRefusal) as caught:
        node_env.run_job(KEY, "git_push", {}, writes=writes)
    assert caught.value.code == "mac_offline"
    assert ("unknown" in caught.value.message) is writes
    assert (caught.value.params.get("outcome") == "unknown") is writes


OFFLINE = ForgeRefusal("mac_offline", "the owner is not reachable.")
NO_JOB = ForgeRefusal("forge_error", "there is no such operation")


@pytest.mark.parametrize(
    ("size", "fails", "unknown"),
    [
        (0, {"forge_start": [OFFLINE]}, True),
        (0, {"forge_start": [ForgeRefusal("access_off", "it is off")]}, False),
        (0, {"forge_poll": [NO_JOB]}, True),
        (2, {"forge_start": [OFFLINE]}, False),
        (2, {"chunk 0": [NO_JOB]}, False),
        (2, {"chunk 1": [OFFLINE] * 9}, True),
        (2, {"chunk 1": [OFFLINE, NO_JOB]}, True),
        (2, {"chunk 1": [ForgeRefusal("access_off", "it is off")]}, False),
        (2, {"chunk 0": [OFFLINE], "chunk 1": [NO_JOB]}, False),
        (2, {"last poll": [NO_JOB]}, True),
    ],
)
def test_a_missing_answer_is_unknown_once_the_owner_can_have_begun(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    size: int,
    fails: dict[str, list[ForgeRefusal]],
    unknown: bool,
) -> None:
    left = {name: list(answers) for name, answers in fails.items()}
    done: list[str] = []

    def ask(_key: str, kind: str, body: Any, **_more: Any) -> dict[str, Any]:
        name = f"chunk {body['offset']}" if kind == "forge_chunk_put" else kind
        if kind == "forge_poll" and "chunk 1" in done:
            name = "last poll"
        if left.get(name):
            raise left[name].pop(0)
        done.append(name)
        return {"job": "j", "state": "running", "receiving": bool(size)}

    monkeypatch.setattr(node_env, "ask", ask)
    monkeypatch.setattr(node_env, "RECONNECT_S", 2.0)
    monkeypatch.setattr(node_env.time, "sleep", lambda _s: None)
    monkeypatch.setattr("local_operator.network.sync.SYNC_CHUNK_BYTES", 1)
    clock = iter(range(10**6))
    monkeypatch.setattr(node_env.time, "monotonic", lambda: next(clock) / 2)
    upload = tmp_path / "pack"
    upload.write_bytes(b"x" * size)
    with pytest.raises(ForgeRefusal) as caught:
        node_env.run_job(KEY, "git_push", {}, upload=upload if size else None, writes=True)
    assert (caught.value.params.get("outcome") == "unknown") is unknown, caught.value


@pytest.mark.parametrize("lost", ["forge_chunk_put", "forge_start"])
def test_a_push_whose_answer_was_lost_is_not_called_refused(
    mesh: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lost: str
) -> None:
    """The owner handles the frame, and only then does the link go away."""
    _share(mesh)
    rig, ref = mesh.rig, "refs/heads/feat/a"
    if lost == "forge_start":  # a new branch on a commit the forge has: nothing to upload
        sha, pack = rig.on_forge("refs/heads/main"), b""
    else:
        sha = rig.commit(rig.seed(), "a", BOT)
        pack = rig.pack(rig.seed(), sha)
    (tmp_path / "pack").write_bytes(pack)
    real, cut = node_env.ask, []

    def ask(key: str, kind: str, *args: Any, **more: Any) -> dict[str, Any]:
        reply = {} if cut else real(key, kind, *args, **more)
        if cut or kind == lost:
            cut.append(kind)
            raise ForgeRefusal("mac_offline", "the owner is not reachable.")
        return reply

    monkeypatch.setattr(node_env, "ask", ask)
    monkeypatch.setattr(node_env, "RECONNECT_S", 0.0)
    with pytest.raises(ForgeRefusal) as caught:
        node_env.run_job(
            _lent(mesh),
            "git_push",
            {"repo": "acme/widget", "updates": [{"ref": ref, "sha": sha}], "pack_size": len(pack)},
            upload=tmp_path / "pack" if pack else None,
            root=mesh.b.root,
            writes=True,
        )
    assert caught.value.params["outcome"] == "unknown"
    rig.until(lambda: rig.on_forge(ref) == sha)


def test_access_off_and_offline_are_told_apart(mesh: Any) -> None:
    _share(mesh)
    assert node_env.ask(_lent(mesh), "forge_describe", root=mesh.b.root)["workers"]
    # A full revoke takes the permission to ask as well, so the owner's relay answers alone.
    _switch(mesh, False)
    with store.mutate(mesh.network_id, mesh.a.root) as mine:
        relay.set_member_capabilities(mine, device_id=mesh.borrower, revoke=["broker_credential"])
        store.save(mine, mesh.a.root)
    assert _refusal(mesh).code == "access_off"
    mesh.a.stop()
    assert _refusal(mesh).code == "mac_offline"


def test_the_forge_is_asked_with_the_relays_own_config_folder(
    mesh: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _share(mesh)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "somebody-elses"))
    bot = node_env.run_job(_lent(mesh), "git_identity", {}, root=mesh.b.root)
    assert bot == {"name": BOT[0], "email": BOT[1]}
    assert set(mesh.rig.facts.roots) == {mesh.a.root}


def test_a_raw_frame_cannot_merge_or_push_past_the_rules(mesh: Any) -> None:
    _share(mesh)
    for verb in ("merge", "approve", "rerun", "git_push_force"):
        assert _raw(mesh, kind="forge_start", key=KEY, verb=verb, fields={})["code"] == "mac_only"
    main = mesh.rig.on_forge("refs/heads/main")
    fields = {
        "repo": "acme/widget",
        "updates": [{"ref": "refs/heads/main", "sha": main}],
        "pack_size": 0,
    }
    job = _raw(mesh, kind="forge_start", key=KEY, verb="git_push", fields=fields)["job"]
    view: dict[str, Any] = {}

    def settled() -> bool:
        view.update(_raw(mesh, kind="forge_poll", key=KEY, job=job))
        return view["state"] == "failed"

    Rig.until(settled)
    assert view["error"]["code"] == "protected_branch"


def test_a_key_from_another_device_cannot_name_a_file_elsewhere(mesh: Any) -> None:
    keys = ("forge:../../sessions/x", "forge:..", "forge:a/b", "forge:")
    with placement_mod.mutate(mesh.network_id, mesh.b.root, self_device=mesh.borrower) as document:
        for key in keys:
            entry = CredentialPlacementEntry.from_json(
                {
                    "key": key,
                    "owner_device": mesh.owner,
                    "kind": "forge-worker",
                    "holders": [{"device": mesh.borrower, "scope": "device"}],
                }
            )
            entry.lent = True
            document.entries[entry.slot] = entry
    asked: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(node_env, "ask", lambda key, *args, **kwargs: asked.append(key))
        assert node_env.known_workers(mesh.b.root) == []
    assert asked == []


SPELLINGS = [
    "https://gitlab.example/acme/widget",
    "https://gitlab.example:443/acme/widget.git",
    "http://gitlab.example/acme/widget",
    "https://gitlab.example/ACME/widget",
    "https://gitlab.example/Acme/widget",
    "git@gitlab.example:acme/widget.git",
    "gitlab.example:acme/widget.git",
    "git@gitlab.example:/acme/widget.git",
    "ssh://git@gitlab.example/acme/widget.git",
    "ssh://git@gitlab.example:22/acme/widget.git",
    "ssh://gitlab.example/Acme/widget.git",
]


@pytest.mark.parametrize("url", SPELLINGS)
def test_every_spelling_of_the_address_goes_to_the_worker(
    lent: None, tmp_path: Path, url: str
) -> None:
    env = {**clean_env(tmp_path), **node_env.session_env({}, root=tmp_path)}
    env["PATH"] = os.environ["PATH"]
    for extra in ([], ["--push"]):
        subprocess.run(["git", "init", "-q", "r"], cwd=tmp_path, env=env, check=True)
        subprocess.run(["git", "config", "remote.o.url", url], cwd=tmp_path / "r", env=env)
        done = subprocess.run(
            ["git", "remote", "get-url", *extra, "o"],
            cwd=tmp_path / "r",
            env=env,
            capture_output=True,
            text=True,
        )
        assert done.stdout.startswith("lop-forge::https://gitlab.example/acme/widget"), done


def test_addresses_that_git_cannot_rewrite_are_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Over real TLS: nothing reaches the server, and another owner on the host still works."""
    host, asked, stop = tls_forge(tmp_path)
    try:
        view = {**VIEW, "host": host}
        monkeypatch.setattr(node_env, "known_workers", lambda root=None, refresh=True: [view])
        env = {
            **clean_env(tmp_path),
            **node_env.session_env({"PATH": os.environ["PATH"]}, root=tmp_path),
            "GIT_TERMINAL_PROMPT": "0",
        }
        upper = host.replace("localhost", "LOCALHOST")

        def ask(url: str, **more: str) -> str:
            done = subprocess.run(
                ["git", "ls-remote", url], env={**env, **more}, capture_output=True, text=True
            )
            assert done.returncode != 0
            return done.stderr

        for url in (f"https://me@{host}/acme/w", f"https://me:pw@{upper}/Acme/w"):
            said = ask(url)
            assert f"write the address as https://{host}/acme/" in said
            # With the settings a person may have for their own certificates, too.
            ask(url, GIT_SSL_NO_VERIFY="1", GIT_SSL_CAINFO=str(tmp_path / "cert.pem"))
        assert asked == []
        ask(f"https://me@{host}/acme-other/w", GIT_SSL_NO_VERIFY="1")
        assert asked and all("/acme-other/w/" in path for path in asked)
    finally:
        stop()


def test_the_first_commands_all_go_to_the_worker(mesh: Any) -> None:
    _share(mesh)
    ready = threading.Barrier(3)

    def first(_number: int) -> tuple[str, bool]:
        ready.wait()
        env = _session(mesh)
        found = subprocess.run(
            ["git", "ls-remote", "--get-url", URL], env=env, capture_output=True, text=True
        )
        return found.stdout.strip(), any(key.startswith("includeIf") for key, _ in _config(env))

    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(first, range(3)))
    assert results == [(f"lop-forge::{URL}", True)] * 3


def test_an_owner_offline_at_first_use_does_not_send_git_elsewhere(mesh: Any) -> None:
    _share(mesh)
    mesh.a.stop()
    for _ in range(2):  # the second is inside the pause before the owner is asked again
        env = _session(mesh)
        done = subprocess.run(
            ["git", "ls-remote", URL], env=env, capture_output=True, text=True, timeout=60
        )
        assert done.returncode != 0 and "[mac_offline]" in done.stderr, done.stderr
    # Switched off before it was ever reached: still not handed to this device's own login.
    _write_row_without_holder(mesh)
    assert _goes_to(mesh) == mesh.owner


def test_a_folder_that_cannot_be_written_does_not_send_git_elsewhere(
    mesh: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _share(mesh)

    def full(*_args: Any, **_kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(node_env, "_write", full)
    assert _goes_to(mesh) == mesh.owner


@pytest.mark.asyncio
async def test_code_in_an_eval_cell_gets_the_settings_too(
    lent: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator.harness.types import ToolContext
    from local_operator.tools import eval as eval_mod

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    code = (
        "import subprocess\n"
        f"subprocess.run(['git', 'ls-remote', '--get-url', {URL!r}], "
        "capture_output=True, text=True).stdout"
    )
    context = ToolContext(cwd=str(tmp_path), session_id="forge-eval")
    try:
        result = await eval_mod.execute_eval("call", {"code": code}, None, None, context)
    finally:
        await eval_mod.close_session_kernel("forge-eval")
    text = json.dumps([getattr(part, "text", "") for part in result.content])
    assert f"lop-forge::{URL}" in text, text


def _write_row_without_holder(mesh: Any) -> None:
    with placement_mod.mutate(mesh.network_id, mesh.b.root, self_device=mesh.borrower) as document:
        document.entries[_lent(mesh)].holders = []


# -- a third device ----------------------------------------------------------------


@pytest.fixture()
def third(mesh: Any, root: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """C: a real relay in the same network, which has NO rights on B. It lends B a worker of the
    same name as A's, for whatever owner a test configures."""
    server = serve_shaped_relay(
        root / "c",
        monkeypatch,
        identity=identity.mint(root / "c", name="device-c"),
        audit=audit.AuditLog(root / "c"),
    )
    host, port = server.bind()
    server.bind_control()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(mesh.a.root))
    me = server.identity
    with store.mutate(mesh.network_id, mesh.b.root) as record:
        relay.admit(
            record,
            device_id=me.device_id,
            public_key=me.public_key,
            name=me.name,
            role="read",
            capabilities=["list", "view"],
            added_by=mesh.owner,
            added_via="invite",
            root=mesh.b.root,
            persist=False,
        )
        row = record.member(me.device_id)
        assert row is not None
        row.endpoints = [f"{host}:{port}"]
        store.save(record, mesh.b.root)
    # C's own copy of the network: everybody is in it, and B may use what C lends.
    copy = store.load(mesh.network_id, mesh.b.root)
    assert copy is not None
    copy.self_device_id = me.device_id
    copy.self_role = "read"
    copy.self_capabilities = ["list", "view"]
    borrower = copy.member(mesh.borrower)
    assert borrower is not None
    borrower.capabilities = sorted({*borrower.capabilities, "broker_credential"})
    store.save(copy, server.root)
    store.save_secrets(store.load_secrets(mesh.network_id, mesh.b.root), server.root)
    _seed_secret(server.root, SECRET_NAME, SECRET_VALUE)
    server.start()
    try:
        yield SimpleNamespace(
            a=server,
            b=mesh.b,
            network_id=mesh.network_id,
            owner=me.device_id,
            borrower=mesh.borrower,
            rig=mesh.rig,
        )
    finally:
        server.stop()


def _may_prompt(mesh: Any, device: str, on: bool) -> None:
    with store.mutate(mesh.network_id, mesh.b.root) as record:
        row = record.member(device)
        assert row is not None
        row.capabilities = ["list", "view", *(["prompt"] if on else [])]
        store.save(record, mesh.b.root)


def _goes_to(mesh: Any, url: str = URL) -> str:
    """The device that B's git would ask for ``url``; ``""`` for none."""
    done = subprocess.run(
        ["git", "ls-remote", "--get-url", url], env=_session(mesh), capture_output=True, text=True
    )
    if not done.stdout.startswith("lop-forge::"):
        return ""
    host, _, path = done.stdout.strip().partition("https://")[2].partition("/")
    view = node_env.worker_for_url(host, path, mesh.b.root)
    assert view is not None
    return split_lent_forge_key(view["key"])[1]


def test_a_device_without_rights_here_cannot_route_git(mesh: Any, third: Any) -> None:
    other = "https://github.example/localorg/app"
    _configure(third.a.root, {"acme": {**ACME, "host": "github.example", "owner": "localorg"}})
    _share(third)
    # Its row did arrive, and its relay does answer; it is still not listened to.
    placement = placement_mod.PlacementDocument.load(mesh.network_id, mesh.b.root)
    assert placement.is_holder(_lent(third), mesh.borrower)
    assert _goes_to(mesh, other) == ""
    assert "prompt" in node_env.lend_ignored(mesh.b.root, mesh.network_id, third.owner)
    assert node_env.lend_ignored(mesh.b.root, mesh.network_id, mesh.owner) == ""
    env = _session(mesh)
    assert "GIT_CONFIG_COUNT" not in env and not node_env.node_dir(mesh.b.root).exists()
    with pytest.raises(ForgeRefusal) as refused:
        node_env.ask(_lent(third), "forge_describe", root=mesh.b.root)
    assert refused.value.code == "access_off"

    # The name it took first does not shut out the device that may lend.
    _share(mesh)
    assert _goes_to(mesh) == mesh.owner
    assert _goes_to(mesh, other) == ""

    # With the right to prompt here, both work, under the same worker name.
    _may_prompt(mesh, third.owner, True)
    assert _goes_to(mesh, other) == third.owner
    assert _goes_to(mesh) == mesh.owner
    # And it ends with that right, for a device that was in use too.
    _may_prompt(mesh, third.owner, False)
    assert _goes_to(mesh, other) == ""


def test_ignored_workers_names_the_lend_and_its_reason(mesh: Any, third: Any) -> None:
    _configure(third.a.root, {"acme": {**ACME, "host": "github.example", "owner": "localorg"}})
    _share(third)
    found = {one["key"]: one for one in node_env.ignored_workers(mesh.b.root)}
    key = _lent(third)
    assert key in found
    assert found[key]["host"] == "github.example" and found[key]["owner"] == "localorg"
    reason = node_env.lend_ignored(mesh.b.root, mesh.network_id, third.owner)
    assert found[key]["reason"] == reason and "prompt" in reason
    assert found[key]["device"] == "studio" or found[key]["device"]


@pytest.mark.parametrize("owner", ["acme", "ACME", "acme/widget"])
def test_a_newcomer_does_not_take_over_a_route(mesh: Any, third: Any, owner: str) -> None:
    _may_prompt(mesh, third.owner, True)
    url = "https://gitlab.example/acme/widget/app.git"
    _share(mesh)
    assert _goes_to(mesh, url) == mesh.owner
    # The host is the same one in another spelling.
    _configure(third.a.root, {"acme": {**ACME, "host": "gitlab.example:443", "owner": owner}})
    _share(third)
    for _ in range(3):
        assert _goes_to(mesh, url) == mesh.owner
    # It takes over when the first device no longer lends to this one, and then it stays.
    _switch(mesh, False)
    _share_again(mesh)
    assert _goes_to(mesh, url) == third.owner
    _share(mesh)
    assert _goes_to(mesh, url) == third.owner


def _share_again(mesh: Any) -> None:
    found = store.find_own_relay(mesh.b.root)
    assert found is not None
    relay.control_request(found, "credential_placement", timeout=30.0)


def test_the_first_choice_between_two_devices_is_stable(tmp_path: Path) -> None:
    views = {
        f"{KEY}@{device}": {**VIEW, "key": f"{KEY}@{device}"} for device in ("one", "two", "three")
    }
    first = node_env._settle_routes(tmp_path, dict(reversed(views.items())), set(views))
    assert first == node_env._settle_routes(tmp_path, views, set(views))
    assert len(first) == 1
    # A device that sorts first, and arrives later, changes nothing.
    early = {**VIEW, "key": f"{KEY}@a"}
    more = {**views, early["key"]: early}
    again = node_env._settle_routes(tmp_path, more, set(more))
    assert again == first


def test_a_worker_configured_here_is_not_replaced_by_a_lent_one(mesh: Any) -> None:
    _share(mesh)
    assert _goes_to(mesh) == mesh.owner
    _configure(mesh.b.root, {"mine": {**ACME, "owner": "acme/widget"}})
    assert node_env.known_workers(mesh.b.root) == []


def test_the_owner_device_keeps_its_own_tools(mesh: Any) -> None:
    _share(mesh)
    assert node_env.known_workers(mesh.a.root) == []


def test_http_default_port_and_double_slash_routes_are_present(mesh: Any) -> None:
    _share(mesh)
    env = _session(mesh)
    config = _config(env)
    values = [value for key, value in config if key.endswith(".insteadOf")]
    assert "http://gitlab.example:80/acme/" in values
    assert "https://gitlab.example//acme/" in values
    assert "http://gitlab.example//acme/" in values


@pytest.mark.asyncio
async def test_a_session_shell_gets_the_settings(
    lent: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Through the bash tool itself, with the settings a person already has kept."""
    from local_operator.harness.types import ToolContext
    from local_operator.tools.builtin import execute_bash

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.pager")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "cat")
    result = await execute_bash(
        "call",
        {
            "command": "git config core.pager; command -v git-remote-lop-forge; "
            "git config --get-regexp 'url.*insteadof' | head -1"
        },
        None,
        None,
        ToolContext(cwd=str(tmp_path)),
    )
    text = json.dumps([getattr(part, "text", "") for part in result.content])
    assert re.search(r"cat\\n.*/git-remote-lop-forge\\nurl\.lop-forge::https", text), text
