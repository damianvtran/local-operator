"""The borrower's side: session settings, and git over two real relays."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.network import relay, store
from local_operator.network.credentials import placement as placement_mod
from local_operator.network.credentials.forge import (
    dispatch,
    facts,
    gitexec,
    node_env,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.github import git_env_for_token
from local_operator.network.credentials.types import CredentialPlacementEntry
from tests.unit.network import conftest as net_fixtures  # noqa: F401
from tests.unit.network.forge_git_rig import (
    BOT,
    HANDLERS,
    KEY,
    Rig,
    clean_env,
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

    def __init__(self, owner: str = "mac") -> None:
        self.owner = owner
        self.sent: list[tuple[str, dict[str, Any]]] = []

    def owner_of(self, key: str) -> str:
        return self.owner

    def owner_label(self, key: str) -> str:
        return "the-mac"

    def _ask_owner_directly(self, owner: str, frame: dict[str, Any]) -> Any:
        self.sent.append((owner, frame))
        return None


def test_the_local_op_carries_only_forge_kinds_to_the_owner() -> None:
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
    for nobody in (None, _Client(""), _Client("me")):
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
        node_env.ask(KEY, "forge_describe", root=mesh.b.root)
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


def test_access_off_and_offline_are_told_apart(mesh: Any) -> None:
    _share(mesh)
    assert node_env.ask(KEY, "forge_describe", root=mesh.b.root)["workers"]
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
    bot = node_env.run_job(KEY, "git_identity", {}, root=mesh.b.root)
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
            document.entries[key] = CredentialPlacementEntry.from_json(
                {
                    "key": key,
                    "owner_device": mesh.owner,
                    "kind": "forge-worker",
                    "holders": [{"device": mesh.borrower, "scope": "device"}],
                }
            )
    asked: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(node_env, "ask", lambda key, *args, **kwargs: asked.append(key))
        assert node_env.known_workers(mesh.b.root) == []
    assert asked == []


def test_the_owner_device_keeps_its_own_tools(mesh: Any) -> None:
    _share(mesh)
    assert node_env.known_workers(mesh.a.root) == []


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
