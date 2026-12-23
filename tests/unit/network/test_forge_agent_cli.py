"""``forge-agent`` as a session runs it: real git, a fake forge, the owner's real handlers.

The mesh between the two is replaced by one function (``run_job``); its frames have their
own tests.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from local_operator.network.credentials.forge import (
    agent_cli,
    gitlab_api,
    node_env,
    requests,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.workers import ForgeWorker
from local_operator.secrets import access
from tests.fixtures.fake_gitlab import (
    BOT_ID,
    TOKEN,
    FakeGitlab,
    Project,
    running_gitlab,
)

WORKER = ForgeWorker(
    name="acme",
    host="gitlab.example",
    owner="acme",
    login="acme-bot",
    bot_id=BOT_ID,
    secret="ACME_TOKEN",
    kind="gitlab",
)
VIEW = {
    "key": "forge:acme",
    "host": "gitlab.example",
    "owner": "acme",
    "identity": {"name": "Acme Bot", "email": "acme-bot@gitlab.example"},
    "device": "studio",
    "device_id": "d_1",
}
ORIGIN = "https://gitlab.example/acme/app.git"

REAL_RUN_JOB = node_env.run_job


class Mesh:
    """``node_env.run_job`` without a mesh; ``lose`` drops that many answers on the way back."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls: list[tuple[str, dict[str, Any], str]] = []
        self.lose = 0
        self.asleep = False

    def run_job(
        self, key: str, verb: str, fields: Any, *, request_id: str = "", **_: Any
    ) -> dict[str, Any]:
        assert key == "forge:acme"
        self.calls.append((verb, dict(fields), request_id))
        if self.asleep:
            raise ForgeRefusal("mac_offline", "studio is not reachable.")
        ctx = SimpleNamespace(
            server=SimpleNamespace(root=self.root),
            worker=WORKER,
            device_id="node",
            job=SimpleNamespace(request_id=request_id, check=lambda: None),
            recheck=lambda: None,
        )
        result = requests.HANDLERS[verb](ctx, dict(fields))
        if self.lose:
            self.lose -= 1
            raise ForgeRefusal("mac_offline", "studio is not reachable.")
        return result


@pytest.fixture
def gitlab(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeGitlab]:
    monkeypatch.setattr(access, "retrieve_secret", lambda name, root=None: TOKEN.encode())
    with running_gitlab() as fake:
        monkeypatch.setattr(gitlab_api, "TRANSPORT", fake.transport())
        yield fake


@pytest.fixture
def project(gitlab: FakeGitlab) -> Project:
    return gitlab.add_project("acme/app")


@pytest.fixture
def mesh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mesh:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "node"))
    found = Mesh(tmp_path / "owner")
    monkeypatch.setattr(node_env, "run_job", found.run_job)
    monkeypatch.setattr(node_env, "known_workers", lambda *a, **k: [dict(VIEW)])
    return found


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path, mesh: Mesh, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    folder = tmp_path / "app"
    git("init", "-q", "-b", "feature/x", str(folder))
    monkeypatch.chdir(folder)
    git("config", "user.name", "A Person")
    git("config", "user.email", "person@globex.example")
    git("remote", "add", "origin", ORIGIN)
    (folder / "a").write_text("1")
    git("add", "a")
    return folder


def people() -> str:
    return git("log", "-1", "--format=%an <%ae> / %cn <%ce>")


BOT = "Acme Bot <acme-bot@gitlab.example>"


def test_check_prints_the_familiar_line(checkout, project, capsys) -> None:
    assert agent_cli.main(["check"]) == 0
    out = capsys.readouterr().out
    assert out == f"worker=acme-bot id={BOT_ID} repo=acme/app expires=2027-01-31\n"


@pytest.mark.parametrize(
    "url",
    [
        ORIGIN,
        "https://gitlab.example/Acme/app",
        "https://GitLab.Example/ACME/app.git",
        "git@gitlab.example:Acme/app.git",
        "ssh://git@gitlab.example/ACME/app.git",
    ],
)
def test_commit_is_by_the_bot_and_fixes_the_remotes_case(url, checkout, project) -> None:
    git("remote", "set-url", "origin", url)
    assert agent_cli.main(["commit", "-q", "-m", "feat: a"]) == 0
    assert people() == f"{BOT} / {BOT}"
    assert git("config", "remote.origin.url") == url.replace(
        "GitLab.Example", "gitlab.example"
    ).replace("ACME", "acme").replace("Acme", "acme")


def test_commit_works_while_the_owner_sleeps_and_amends_a_persons_commit(checkout, mesh) -> None:
    mesh.asleep = True
    git("commit", "-q", "-m", "by a person")
    assert "A Person" in people()
    assert agent_cli.main(["commit", "-q", "--amend", "--no-edit"]) == 0
    assert people() == f"{BOT} / {BOT}"
    assert agent_cli.main(["commit", "-q", "--amend", "--no-edit", "--reset-author"]) == 0
    assert people() == f"{BOT} / {BOT}"


def test_commit_refuses_another_author(checkout, capsys) -> None:
    assert agent_cli.main(["commit", "--author=A <a@b.example>", "-m", "x"]) == 1
    assert capsys.readouterr().err.startswith("[author_not_bot] ")


def test_push_never_goes_out_with_a_personal_login(checkout, capsys) -> None:
    """Without the session's rewrite, origin would be pushed to directly."""
    assert agent_cli.main(["push", "origin", "HEAD"]) == 1
    assert "origin does not go through the bot" in capsys.readouterr().err


def test_push_is_git_push_through_the_helper(checkout, tmp_path, monkeypatch) -> None:
    helper = tmp_path / "bin" / f"git-remote-{node_env.TRANSPORT}"
    helper.parent.mkdir()
    helper.write_text(f'#!/bin/sh\necho "$2" > {tmp_path}/pushed\nexit 1\n')
    helper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{helper.parent}{os.pathsep}{os.environ['PATH']}")
    base = f"{node_env.TRANSPORT}::https://gitlab.example/acme/"
    git("config", "--global", f"url.{base}.insteadOf", "https://gitlab.example/acme/")
    git("config", "--global", f"protocol.{node_env.TRANSPORT}.allow", "always")
    git("remote", "set-url", "origin", "https://gitlab.example/ACME/app.git")
    git("commit", "-q", "-m", "x")
    assert agent_cli.main(["push", "origin", "HEAD"]) != 0
    assert (tmp_path / "pushed").read_text().strip() == "https://gitlab.example/acme/app.git"


def test_open_comment_reply_edit_ready_and_reads(
    checkout, gitlab, project, capsys, tmp_path
) -> None:
    text = tmp_path / "text.md"
    text.write_text("Why\n")
    opened = ["open", "--target", "main", "--title", "Add x", "--draft"]
    assert agent_cli.main([*opened, "--description-file", str(text)]) == 0
    row = project.requests[1]
    assert (row["source_branch"], row["description"], row["draft"]) == ("feature/x", "Why\n", True)
    assert agent_cli.main(["comment", "1", "--body", "Done"]) == 0
    thread = gitlab.add_note(project, 1, "Why?")
    assert agent_cli.main(["reply", "1", thread, "--body", "Because"]) == 0
    assert agent_cli.main(["edit", "1", "--title", "Add y"]) == 0
    assert project.requests[1]["draft"] is True
    assert agent_cli.main(["ready", "1"]) == 0
    assert (project.requests[1]["title"], project.requests[1]["draft"]) == ("Add y", False)
    project.diffs = [{"old_path": "a", "new_path": "b", "diff": "+\x1b[31mred", "too_large": True}]
    project.jobs = [{"id": 9, "name": "unit", "status": "failed"}]
    project.logs = {9: b"\x1b[0;32mok\x1b[0m\r\nboom\n"}
    capsys.readouterr()
    for command in ("request", "discussions", "commits", "pipelines"):
        assert agent_cli.main([command, "1"]) == 0
    assert agent_cli.main(["jobs", "5"]) == 0
    capsys.readouterr()
    assert agent_cli.main(["diff", "1"]) == 0
    shown = capsys.readouterr()
    assert shown.out == "--- a\n+++ b\n+\\u001b[31mred\n" and shown.err.startswith("Cut: ")
    assert agent_cli.main(["job-log", "9"]) == 0
    assert capsys.readouterr().out == "ok\nboom\n\n"
    gitlab.assert_only_allowed_writes()


def test_refusals_go_to_stderr_with_their_code(checkout, project, gitlab, capsys) -> None:
    for argv, code in (
        (["comment", "1", "--body", "/merge"], "quick_action"),
        (["merge", "1"], "mac_only"),
        (["approve", "1"], "mac_only"),
        (["request", "1", "--repo", "globex/app"], "wrong_org"),
        (["request", "1", "--repo", "https://github.example/acme/app"], "wrong_org"),
    ):
        assert agent_cli.main(argv) == 1
        shown = capsys.readouterr()
        assert shown.out == "" and shown.err.startswith(f"[{code}] ")
    assert gitlab.requests == []


def test_the_same_command_after_a_lost_answer_writes_once(checkout, project, mesh, capsys) -> None:
    gitlab_notes = project.notes
    project.requests.clear()
    mesh.lose = 1
    opened = ["open", "--target", "main", "--title", "Add x"]
    assert agent_cli.main(opened) == 1
    assert capsys.readouterr().err.startswith("[mac_offline] ")
    assert agent_cli.main(opened) == 0
    assert len(project.requests) == 1
    # Answered, so the same words are a new comment now.
    for _ in range(2):
        assert agent_cli.main(["comment", "1", "--body", "ping"]) == 0
    assert len(gitlab_notes[1]) == 2
    ids = [request_id for verb, _fields, request_id in mesh.calls if verb == "comment"]
    assert len(set(ids)) == 2 and all(ids)


def test_a_later_refusal_does_not_forget_a_lost_answer(
    checkout, project, mesh, monkeypatch
) -> None:
    opened = ["open", "--target", "main", "--title", "Add x"]
    mesh.lose = 1
    assert agent_cli.main(opened) == 1
    real = node_env.run_job

    def revoked(*_args: Any, **_more: Any) -> Any:
        raise ForgeRefusal("access_off", "acme access is off for this device.")

    monkeypatch.setattr(node_env, "run_job", revoked)
    assert agent_cli.main(opened) == 1
    monkeypatch.setattr(node_env, "run_job", real)
    assert agent_cli.main(opened) == 0
    assert len(project.requests) == 1


def test_open_takes_the_branch_only_from_a_checkout_of_that_repository(
    checkout, gitlab, project, capsys
) -> None:
    gitlab.add_project("acme/other")
    opened = ["open", "--target", "main", "--title", "X"]
    assert agent_cli.main([*opened, "--repo", "acme/other"]) == 1
    assert "with --source" in capsys.readouterr().err
    assert gitlab.requests == []
    assert agent_cli.main([*opened, "--repo", "acme/other", "--source", "feature/x"]) == 0
    assert agent_cli.main([*opened, "--repo", "Acme/App"]) == 0
    git("commit", "-q", "-m", "x")
    git("checkout", "-q", "--detach")
    assert agent_cli.main(opened) == 1
    assert "with --source" in capsys.readouterr().err


@pytest.mark.parametrize("exact", [False, True])
def test_text_from_the_forge_cannot_hide_other_text(exact) -> None:
    for start in ("\x1b]", "\x1b]0;t", "\x1bP", "\x1b_", "\x1b[", "\x1b[31", "\x9d", "\x1b"):
        for end in ("", "\x07", "\x1b\\"):
            shown = agent_cli._printable(f"one {start}two\nthree{end}\nfour", exact=exact)
            # A cut-off colour takes the one letter that ends it, as on any terminal.
            assert [word in shown for word in ("wo", "\nthree", "\nfour")] == [True] * 3
            assert all(ch.isprintable() or ch == "\n" for ch in shown)


def test_what_a_reader_cannot_see_is_written_out() -> None:
    show = agent_cli._printable
    for ch in "\u202e\u2066\u200b\u200d\ufeff\u2028\u00ad\u3164\ufe0f\U000e0041":
        assert show(f"a{ch}b") == f"a{json.dumps(ch)[1:-1]}b"
    assert show("\x1b[1;31mred\x1b[0m\r\n\tcaf\u00e9\u00a0\u65e5\n") == (
        "red\n\tcaf\u00e9\u00a0\u65e5\n"
    )
    assert show("-a\r\n+a\n", exact=True) == "-a\\r\n+a\n"


def test_the_json_results_stay_json(checkout, gitlab, project, capsys) -> None:
    gitlab.add_request(project, title="a\u202eb\U000e0041\x1b]\r")
    assert agent_cli.main(["request", "1"]) == 0
    out = capsys.readouterr().out
    assert "\u202e" not in out and json.loads(out)["title"] == "a\u202eb\U000e0041\x1b]\r"


def test_nothing_on_this_device_holds_the_credential(checkout, project, tmp_path, mesh) -> None:
    mesh.lose = 1
    agent_cli.main(["open", "--target", "main", "--title", "Add x"])
    agent_cli.main(["check"])
    for path in (tmp_path / "node").rglob("*"):
        assert not path.is_file() or TOKEN not in path.read_text()


def test_help_and_reasons_follow_the_language_and_the_check_line_does_not(
    checkout, project, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(agent_cli, "_t", lambda message: f"<{message.code}>")
    with pytest.raises(SystemExit):
        agent_cli.main(["open", "--help"])
    assert "<cli.forge_agent.help.open>" in capsys.readouterr().out
    assert agent_cli.main(["merge", "1"]) == 1
    assert capsys.readouterr().err == "[mac_only] <cli.forge_agent.reason.not_here>\n"
    assert agent_cli.main(["check"]) == 0
    assert capsys.readouterr().out == (
        f"worker=acme-bot id={BOT_ID} repo=acme/app expires=2027-01-31\n"
    )


# -- a lost owner, and two of them -------------------------------------------------------


@pytest.mark.parametrize(
    ("words", "writes"),
    [
        (["open", "--target", "main", "--title", "T"], True),
        (["comment", "1", "--body", "x"], True),
        (["reply", "1", "abc", "--body", "x"], True),
        (["edit", "1", "--title", "T"], True),
        (["ready", "1"], True),
        (["request", "1"], False),
        (["check"], False),
    ],
)
@pytest.mark.parametrize("code", ["mac_offline", "access_off"])
def test_an_owner_lost_under_a_write_leaves_the_result_unknown(
    words, writes, code, checkout, monkeypatch, capsys
) -> None:
    started: list[str] = []

    def ask(key: str, kind: str, fields: Any = None, **_: Any) -> dict[str, Any]:
        if kind == "forge_start":
            started.append(fields["request_id"])
            return {"kind": "forge", "job": "j1"}
        raise ForgeRefusal(code, "studio is gone.")

    monkeypatch.setattr(node_env, "run_job", REAL_RUN_JOB)
    monkeypatch.setattr(node_env, "ask", ask)
    monkeypatch.setattr(node_env, "CANCEL_BUDGET_S", 0.1)
    for _ in range(2):
        assert agent_cli.main(words) == 1
        said = capsys.readouterr().err
        assert said.startswith(f"[{code}] ")
        assert ("unknown whether this was done" in said) is writes
    # The same command again asks for the same request, so it cannot be written twice.
    assert (started[0] == started[1]) is (words[0] in ("open", "comment", "reply"))


def test_two_lending_devices_are_told_apart_by_name(
    checkout, mesh, project, monkeypatch, capsys
) -> None:
    other = {
        **VIEW,
        "key": "forge:other",
        "device": "laptop",
        "device_id": "d_2",
        "identity": {"name": "Other Bot", "email": "other@gitlab.example"},
    }
    views = [dict(VIEW), other]
    monkeypatch.setattr(node_env, "known_workers", lambda *a, **k: views)
    before = len(mesh.calls)
    for words in (["check"], ["check", "--device", "tower"], ["commit", "-m", "x"], ["push"]):
        assert agent_cli.main(words) == 1
        said = capsys.readouterr().err
        assert said.startswith("[forge_error] ") and "--device with one of laptop, studio" in said
    assert len(mesh.calls) == before
    for name in ("studio", "Studio", "d_1"):
        assert agent_cli.main(["check", "--device", name]) == 0
    assert agent_cli.main(["commit", "--device=laptop", "-q", "-m", "x"]) == 0
    assert people() == "Other Bot <other@gitlab.example> / Other Bot <other@gitlab.example>"
    # Two devices of one name are told apart by id.
    other["device"] = "Studio"
    capsys.readouterr()
    assert agent_cli.main(["check", "--device", "studio"]) == 1
    assert "one of Studio (d_2), studio (d_1)" in capsys.readouterr().err
    assert agent_cli.main(["check", "--device", "d_1"]) == 0


def test_check_says_when_a_lend_is_ignored(checkout, monkeypatch, capsys) -> None:
    reason = node_env.lend_ignored(checkout / "node", "net", "d_9")
    assert "not active" in reason
    monkeypatch.setattr(node_env, "known_workers", lambda *a, **k: [])
    monkeypatch.setattr(
        node_env,
        "ignored_workers",
        lambda *a, **k: [
            {
                "key": "forge:acme@d_9",
                "host": "gitlab.example",
                "owner": "acme",
                "device": "studio",
                "device_id": "d_9",
                "reason": reason,
            }
        ],
    )
    assert agent_cli.main(["check"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("[wrong_org] ") and "studio" in err and reason in err
    assert "Nothing was sent." in err


def test_push_hands_the_chosen_device_to_the_helper(checkout, monkeypatch) -> None:
    other = {**VIEW, "key": "forge:other", "device": "laptop", "device_id": "d_2"}
    monkeypatch.setattr(node_env, "known_workers", lambda *a, **k: [dict(VIEW), other])
    git("config", "remote.origin.pushurl", f"{node_env.TRANSPORT}::{ORIGIN}")
    seen: list[dict[str, str]] = []
    real = subprocess.run

    def run(argv: Any, *args: Any, **kwargs: Any) -> Any:
        if argv[:2] == ["git", "push"]:
            assert argv == ["git", "push", "origin", "HEAD"]
            seen.append(kwargs["env"])
            return SimpleNamespace(returncode=0)
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(agent_cli.subprocess, "run", run)
    assert agent_cli.main(["push", "--device", "laptop", "origin", "HEAD"]) == 0
    monkeypatch.setenv(node_env.DEVICE_ENV, seen[0][node_env.DEVICE_ENV])
    chosen = node_env.worker_for_url("gitlab.example", "acme/app")
    assert chosen is not None and chosen["key"] == "forge:other"
    monkeypatch.delenv(node_env.DEVICE_ENV)
    first = node_env.worker_for_url("gitlab.example", "acme/app")
    assert first is not None and first["key"] == "forge:acme"
