"""``forge-agent`` on a borrower, over a real link, to a fake GitLab behind the owner.

Two relays, two config roots, the shipped share and revoke commands, and the command run as
its own process the way a session's shell runs it. Only the forge is a stand-in.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from local_operator.network.credentials.forge import (
    dispatch,
    gitexec,
    gitlab_api,
    node_env,
    workers,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.secrets import access
from tests.fixtures.fake_gitlab import BOT_ID, HUMAN_ID, TOKEN, running_gitlab
from tests.unit.network.finite_recovery import restore_finite
from tests.unit.network.test_credentials_real_link import (  # noqa: F401 — fixtures
    _lop_network,
    _pull,
    devices,
    idp,
    mesh,
    stub_provider,
)

SECRET_NAME = "ACME_BOT_MARKER_NAME"
REPO = "acme/app"
SWITCH = workers.forge_key("acme")


def _configure(root: Path) -> None:
    path = root / "config.yml"
    config = yaml.safe_load(path.read_text("utf-8")) if path.exists() else {}
    config = {"version": "0.0.0", **(config or {})}
    network = config.setdefault("values", {}).setdefault("network", {})
    network.setdefault("credentials", {})["forge"] = {
        "workers": {
            "acme": {
                "host": "gitlab.example",
                "owner": "acme",
                "login": "acme-bot",
                "bot_id": BOT_ID,
                "secret": SECRET_NAME,
            }
        }
    }
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


def _hold_the_secret(monkeypatch: Any) -> list[Any]:
    """Give the owner's store the bot credential; returns the config folder of every read."""
    real, roots = access.retrieve_secret, []

    def retrieve(name: str, root: Any = None) -> bytes:
        if name != SECRET_NAME:
            return real(name, root)
        roots.append(root)
        return TOKEN.encode()

    monkeypatch.setattr(access, "retrieve_secret", retrieve)
    return roots


def test_a_borrower_opens_and_comments_until_it_is_cut_off(
    mesh: Any, monkeypatch: Any, tmp_path: Path  # noqa: F811
) -> None:
    owner, node = mesh.a, mesh.b
    _hold_the_secret(monkeypatch)
    said: list[str] = []

    def forge_agent(*argv: str) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "LOCAL_OPERATOR_CONFIG_DIR": str(node.root),
            "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
        }
        done = subprocess.run(
            [sys.executable, "-m", "local_operator.network.credentials.forge.agent_cli", *argv],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
        said.extend((done.stdout, done.stderr))
        return done

    with running_gitlab() as gitlab:
        monkeypatch.setattr(gitlab_api, "TRANSPORT", gitlab.transport())
        project = gitlab.add_project(REPO)
        gitlab.add_request(project, author=HUMAN_ID)
        _configure(owner.root)
        try:
            share = ("credential", "share", SWITCH, "--with", node.identity.name)
            assert _lop_network(*share) == 0
            _pull(mesh)
            checked = forge_agent("check", REPO)
            assert checked.stdout == (
                f"worker=acme-bot id={BOT_ID} repo={REPO} expires=2027-01-31\n"
            ), checked.stderr
            opened = forge_agent(
                "open", "--repo", REPO, "--source", "feature/x", "--target", "main", "--title", "X"
            )
            assert opened.returncode == 0, opened.stderr
            assert project.requests[2]["author"]["id"] == BOT_ID
            assert forge_agent("comment", "1", "--repo", REPO, "--body", "Done").returncode == 0
            gitlab.drop_after_write = 1
            lost = forge_agent("comment", "1", "--repo", REPO, "--body", "Again")
            assert lost.returncode == 1 and "It may have been posted" in lost.stderr, lost.stderr
            before = len(gitlab.requests)
            hidden = forge_agent("comment", "1", "--repo", REPO, "--body", "Done\n/merge")
            assert hidden.returncode == 1 and hidden.stderr.startswith("[quick_action] ")
            assert len(gitlab.requests) == before

            revoke = ("credential", "revoke", SWITCH, "--from", node.identity.name)
            assert _lop_network(*revoke) == 0
            off = forge_agent("comment", "1", "--repo", REPO, "--body", "Again")
            assert off.returncode == 1 and off.stderr.startswith("[access_off] "), off.stderr
            assert len(gitlab.requests) == before
            # On again: a plain share is refused, a request the operator approves is not.
            restore_finite(owner.root, SWITCH, node.identity.name, scope="device")
            _pull(mesh)
            back = forge_agent("comment", "1", "--repo", REPO, "--body", "Again")
            assert back.returncode == 0, back.stderr
            # The one whose answer was lost, found again: the refusal in between forgot nothing.
            said = [note["body"] for note in project.notes[1]]
            assert said == ["Done", "Again"]
        finally:
            dispatch.close_jobs(owner)
        gitlab.assert_only_allowed_writes()
    # No credential, and not even its name, on the borrowing device.
    files = [path for path in Path(node.root).rglob("*") if path.is_file()]
    for marker in (TOKEN, SECRET_NAME):
        assert not any(marker in text for text in said)
        assert not any(marker.encode() in path.read_bytes() for path in files)


def test_git_fetches_and_pushes_by_the_rules_of_the_fake_gitlab(
    mesh: Any, monkeypatch: Any, tmp_path: Path  # noqa: F811
) -> None:
    """Real git on both devices, with the production facts reading the fake's web API.

    Only the bytes of the repository take a shortcut: the owner's git reads a local folder
    instead of the forge's HTTPS address (``test_forge_git_http`` covers that leg).
    """
    owner, node = mesh.a, mesh.b
    secrets = _hold_the_secret(monkeypatch)
    bare, seed = tmp_path / "forge.git", tmp_path / "seed"
    plain = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
    }

    def git(*argv: str, cwd: Path = tmp_path, env: Any = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *argv],
            env=env or plain,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=120,
        )

    person = ("-c", "user.name=A Person", "-c", "user.email=person@acme.example")
    assert git("init", "-q", "--bare", "-b", "main", str(bare)).returncode == 0
    assert git("init", "-q", "-b", "main", str(seed)).returncode == 0
    assert git(*person, "commit", "-q", "--allow-empty", "-m", "start", cwd=seed).returncode == 0
    assert git("push", "-q", str(bare), "main", cwd=seed).returncode == 0
    monkeypatch.setattr(gitexec, "ALLOWED_PROTOCOLS", ("file",))
    monkeypatch.setattr(gitexec, "remote_url", lambda _worker, _repo: f"file://{bare}")

    with running_gitlab() as gitlab:
        monkeypatch.setattr(gitlab_api, "TRANSPORT", gitlab.transport())
        project = gitlab.add_project(REPO)
        project.protected = ["main", "release/*"]
        _configure(owner.root)
        try:
            share = ("credential", "share", SWITCH, "--with", node.identity.name)
            assert _lop_network(*share) == 0
            _pull(mesh)
            session = {**plain, **node_env.session_env(plain, root=node.root)}
            view = node_env.worker_for_url("gitlab.example", REPO, node.root)
            assert view is not None
            key = view["key"]
            work = tmp_path / "work"
            cloned = git("clone", "-q", "https://gitlab.example/acme/app.git", "work", env=session)
            assert cloned.returncode == 0, cloned.stderr

            def push(branch: str) -> subprocess.CompletedProcess[str]:
                return git("push", "origin", f"HEAD:refs/heads/{branch}", cwd=work, env=session)

            def commit(*more: str) -> None:
                made = git(*more, "commit", "-q", "--allow-empty", "-m", "x", cwd=work, env=session)
                assert made.returncode == 0, made.stderr

            theirs = git("push", "-q", str(bare), "main:theirs", cwd=seed)
            assert theirs.returncode == 0, theirs.stderr
            tip = git("rev-parse", "theirs", cwd=bare).stdout.strip()
            commit()
            # Opening a request from a person's branch must not be the way to push to it.
            project.branches.add("theirs")
            project.tips["theirs"] = (tip, "A Person", "person@acme.example")
            for author in (None, HUMAN_ID):
                if author:
                    gitlab.add_request(project, author=author, source_branch="theirs")
                fields = {"repo": REPO, "source": "theirs", "target": "main", "title": "X"}
                with pytest.raises(ForgeRefusal) as opened:
                    node_env.run_job(key, "open", fields, root=node.root)
                assert opened.value.code == "branch_not_ours"
                stopped = push("theirs")
                assert "[branch_not_ours]" in stopped.stderr, stopped.stderr
            assert git("rev-parse", "theirs", cwd=bare).stdout.strip() == tip
            project.requests.clear()

            # A new name for a person's commit is the bot's, although that person made its tip.
            named = git("push", "origin", "origin/main:refs/heads/mine", cwd=work, env=session)
            assert named.returncode == 0, named.stderr
            project.branches.add("mine")
            project.tips["mine"] = project.tips["theirs"]
            fields = {"repo": REPO, "source": "mine", "target": "main", "title": "X"}
            assert node_env.run_job(key, "open", fields, root=node.root)["number"] == 1
            project.requests.clear()

            pushed = push("feature/y")
            assert pushed.returncode == 0, pushed.stderr
            line = git("log", "-1", "--format=%an <%ae>, %cn <%ce>", "feature/y", cwd=bare).stdout
            bot = "Acme Bot <acme-bot@gitlab.example>"
            assert line.strip() == f"{bot}, {bot}"

            for branch, code in (("main", "protected_branch"), ("release/9", "protected_branch")):
                refused = push(branch)
                assert refused.returncode != 0 and f"[{code}]" in refused.stderr, refused.stderr
            gitlab.add_request(
                project, source_branch="feature/y", merge_when_pipeline_succeeds=True
            )
            commit()
            held = push("feature/y")
            assert held.returncode != 0 and "[auto_merge_on]" in held.stderr, held.stderr
            project.requests.clear()
            again = push("feature/y")
            assert again.returncode == 0, again.stderr

            # A request from a person's branch would make that branch the bot's to push to.
            theirs = ("commit", "-q", "--allow-empty", "-m", "theirs")
            assert git("switch", "-q", "-c", "theirs", cwd=seed).returncode == 0
            assert git(*person, *theirs, cwd=seed).returncode == 0
            assert git("push", "-q", str(bare), "theirs", cwd=seed).returncode == 0
            tip = git("rev-parse", "theirs", cwd=seed).stdout.strip()
            project.branches |= {"theirs"}
            project.tips["theirs"] = (tip, "A Person", "person@acme.example")
            words = ("--source", "theirs", "--target", "main", "--title", "X")
            opened = subprocess.run(
                [sys.executable, "-m", f"{node_env.__package__}.agent_cli", "open", *words],
                env={**session, "LOCAL_OPERATOR_CONFIG_DIR": str(node.root)},
                cwd=work,
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert opened.returncode == 1, opened.stdout
            assert opened.stderr.startswith("[branch_not_ours] "), opened.stderr
            assert git("fetch", "-q", "origin", "theirs", cwd=work, env=session).returncode == 0
            assert git("switch", "-q", "--detach", tip, cwd=work).returncode == 0
            commit()
            taken = push("theirs")
            assert taken.returncode != 0 and "[branch_not_ours]" in taken.stderr, taken.stderr
            assert git("switch", "-q", "main", cwd=seed).returncode == 0

            assert (
                git(*person, "commit", "-q", "--allow-empty", "-m", "y", cwd=seed).returncode == 0
            )
            assert git("push", "-q", str(bare), "main", cwd=seed).returncode == 0
            fetched = git("fetch", "-q", "origin", cwd=work, env=session)
            assert fetched.returncode == 0, fetched.stderr
            tips = [
                git("rev-parse", name, cwd=where).stdout
                for name, where in (("main", bare), ("origin/main", work))
            ]
            assert tips[0] == tips[1] != ""
        finally:
            dispatch.close_jobs(owner)
        assert [seen.body["source_branch"] for seen in gitlab.writes] == ["mine"]
    # The facts read the secret from the owner's own folder, not from the ambient one.
    assert secrets and set(secrets) == {Path(owner.root)}
