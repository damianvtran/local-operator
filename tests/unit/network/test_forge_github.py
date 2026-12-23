"""GitHub workers against a fake GitHub: raw calls to the verbs, the tokens and the facts."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from local_operator.network import wire
from local_operator.network.credentials.forge import (
    api,
    github_api,
    github_tokens,
    requests,
)
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.workers import ForgeWorker
from local_operator.secrets import access
from tests.fixtures.fake_github import (
    APP_ID,
    BOT_ID,
    HUMAN_ID,
    INSTALLATION_ID,
    LOG_QUERY,
    LOGIN,
    MINTED,
    FakeGithub,
    Repo,
    app_key,
    running_github,
)
from tests.unit.network.test_forge_requests import Owner as _Owner
from tests.unit.network.test_forge_requests import _tls_server, refused

WORKER = ForgeWorker(
    name="hub",
    host="github.com",
    owner="acme",
    login=LOGIN,
    bot_id=BOT_ID,
    secret="ACME_APP_MARKER_NAME",
    assignee_id=HUMAN_ID,
    app_id=APP_ID,
    installation_id=INSTALLATION_ID,
    kind="github",
)
REPO = "acme/app"
OPEN = {"title": "Add x", "source": "feature/x", "target": "main"}


class Owner(_Owner):
    def still_on(self) -> None:
        if not self.on:
            raise ForgeRefusal("access_off", "acme access is off for this device.")

    def call(self, verb: str, /, **fields: Any) -> dict[str, Any]:  # type: ignore[override]
        worker = fields.pop("worker", WORKER)
        with github_tokens.scope(worker.name, fields.get("device", "node-1"), self.still_on):
            return super().call(verb, worker=worker, **{"repo": REPO, **fields})


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeGithub]:
    monkeypatch.setattr(access, "retrieve_secret", lambda name, root=None: app_key()[0].encode())
    with running_github() as fake:
        monkeypatch.setattr(github_tokens, "TRANSPORT", fake.transport())
        monkeypatch.setattr(api, "_resolve", lambda host: [fake.ip])
        yield fake
        github_tokens.wait_for_deletions()
        fake.assert_only_allowed_writes()
        assert fake.live_tokens == [], "a token outlived its job"


@pytest.fixture
def repo(github: FakeGithub) -> Repo:
    return github.add_repo(REPO)


@pytest.fixture
def owner(tmp_path: Path) -> Owner:
    return Owner(tmp_path)


# -- every verb works ----------------------------------------------------------------


def test_check_names_the_bot_and_never_the_token(owner, github, repo) -> None:
    found = owner.call("check")
    assert found == {
        "worker": LOGIN,
        "id": BOT_ID,
        "repo": REPO,
        "scopes": ["actions:read", "contents:write", "metadata:read", "pull_requests:write"],
        "expires": "2027-01-31T10:00:00Z",
        "archived": False,
    }


@pytest.mark.parametrize(
    "spoil",
    [
        lambda fake, repo: setattr(repo, "archived", True),
        lambda fake, repo: fake.app.update(slug="other-app"),
        lambda fake, repo: fake.app.update(id=1),
        lambda fake, repo: fake.bot.update(id=HUMAN_ID),
        lambda fake, repo: fake.granted.update(contents="read"),
        lambda fake, repo: fake.granted.pop("pull_requests"),
    ],
)
def test_check_refuses_a_worker_that_cannot_do_the_work(spoil, owner, github, repo) -> None:
    spoil(github, repo)
    refused("forge_error", owner.call, "check")


def test_open_sends_the_fixed_fields_and_then_the_assignee(owner, github, repo) -> None:
    opened = owner.call("open", **OPEN, description="why", draft=True)
    made, assigned = github.forge_writes
    assert made.body == {
        "title": "Add x",
        "body": "why",
        "head": "feature/x",
        "base": "main",
        "draft": True,
    }
    assert assigned.body == {"assignees": [f"user-{HUMAN_ID}"]}
    assert opened == {
        "number": 1,
        "url": f"https://github.com/{REPO}/pull/1",
        "title": "Add x",
        "draft": True,
        "assigned": True,
    }


def test_open_reports_a_failed_assignment_and_still_opens(owner, github, repo) -> None:
    github.deny = r".*/assignees"
    assert owner.call("open", **OPEN)["assigned"] is False
    assert len(repo.pulls) == 1


def test_open_refuses_a_branch_that_is_not_the_bots(owner, github, repo) -> None:
    # The bot's name with another address is somebody else, and so is a tip nobody is named for.
    name = LOGIN
    for tip in (("b" * 40, "A Person", "person@globex.example"), ("b" * 40, name, "x@y.example")):
        repo.tips["feature/x"] = tip
        refused("branch_not_ours", owner.call, "open", **OPEN)
    repo.tips["feature/x"] = ("b" * 40, name, "")
    refused("forge_error", owner.call, "open", **OPEN)
    assert github.forge_writes == []
    # The target may be anybody's.
    repo.tips = {"main": ("b" * 40, "A Person", "person@globex.example")}
    owner.call("open", **OPEN)


@pytest.mark.parametrize("missing", ["source", "target"])
def test_open_needs_both_branches(missing, owner, github, repo) -> None:
    refused("forge_error", owner.call, "open", **{**OPEN, missing: "nowhere"})
    # The owner part of ``head`` would name a fork.
    refused("forge_error", owner.call, "open", **{**OPEN, missing: "globex:main"})
    assert github.forge_writes == []


def test_comment_reply_edit_and_ready(owner, github, repo) -> None:
    number = github.add_pull(repo, draft=True)
    thread = github.note("why?", path="a.py", line=3, side="RIGHT")
    repo.replies[number].append(thread)
    owner.call("comment", number=number, body="done")
    owner.call("reply", number=number, discussion=str(thread["id"]), body="because")
    assert repo.comments[number][-1]["body"] == "done"
    assert repo.replies[number][-1]["in_reply_to_id"] == thread["id"]
    owner.call("edit", number=number, title="Add y", description="more")
    assert (repo.pulls[number]["title"], repo.pulls[number]["body"]) == ("Add y", "more")
    assert repo.pulls[number]["draft"] is True  # an edit leaves a draft a draft
    assert owner.call("ready", number=number)["draft"] is False
    assert repo.pulls[number]["draft"] is False
    writes = len(github.forge_writes)
    owner.call("ready", number=number)
    assert len(github.forge_writes) == writes


def test_a_reply_needs_a_thread_of_that_request(owner, github, repo) -> None:
    number, other = github.add_pull(repo), github.add_pull(repo)
    note = github.note("why?")
    repo.replies[other].append(note)
    refused("forge_error", owner.call, "reply", number=number, discussion=str(note["id"]), body="x")
    for bad in ("a" * 40, "0", "-1", "1/replies", "1?x=y"):
        refused("forge_error", owner.call, "reply", number=number, discussion=bad, body="x")
    assert github.forge_writes == []


def test_the_reads(owner, github, repo, monkeypatch) -> None:
    number = github.add_pull(repo, body="text")
    root = github.note("inline", path="a.py", line=3, side="LEFT")
    repo.replies[number] += [root, github.note("answer", BOT_ID, in_reply_to_id=root["id"])]
    repo.comments[number].append(github.note("plain"))
    repo.reviews[number].append(github.note("fine", state="APPROVED"))
    repo.files += [
        {"filename": "b.py", "previous_filename": "a.py", "status": "renamed", "patch": "+x"},
        {"filename": "big.bin", "status": "added", "changes": 9},
    ]
    person = {"name": "Ada", "email": "ada@example.test", "date": "2026-01-01"}
    repo.commits.append(
        {
            "sha": "c" * 40,
            "commit": {"message": "one\n\ntwo", "author": person, "committer": person},
        }
    )
    repo.runs.append({"id": 5, "name": "ci", "status": "completed", "conclusion": "failure"})
    steps = [{"name": "build", "conclusion": "success"}, {"name": "test", "conclusion": "failure"}]
    repo.jobs.append({"id": 6, "name": "unit", "status": "completed", "conclusion": "failure"})
    repo.jobs[0]["steps"] = steps
    repo.logs[6] = b"line one\nline two\n"

    shown = owner.call("request", number=number)
    assert (shown["number"], shown["description"], shown["auto_merge"]) == (number, "text", False)
    threads = owner.call("discussions", number=number)["items"]
    assert [len(thread["notes"]) for thread in threads] == [2, 1, 1]
    assert threads[0]["id"] == str(root["id"]) and threads[1]["id"] is None
    assert threads[0]["notes"][0]["position"]["old_line"] == 3
    assert threads[2]["notes"][0]["review"] == "APPROVED"
    files = owner.call("diff", number=number)["items"]
    assert (files[0]["old_path"], files[0]["renamed_file"]) == ("a.py", True)
    assert files[1]["diff_cut"] is True
    assert owner.call("commits", number=number)["items"][0]["title"] == "one"
    assert owner.call("pipelines", number=number)["items"][0]["status"] == "failure"
    assert owner.call("jobs", pipeline=5)["items"][0]["failed_steps"] == ["test"]
    log = owner.call("job_log", job=6)
    assert (log["text"], log["cut"]) == ("line one\nline two\n", False)
    assert github.forge_writes == []


# -- what is refused -----------------------------------------------------------------


@pytest.mark.parametrize(
    "verb",
    ["merge", "approve", "review", "auto_merge", "dispatch", "rerun", "close", "update_branch", ""],
)
def test_other_verbs_are_refused_with_nothing_sent(verb, owner, github, repo) -> None:
    refused("mac_only", owner.call, verb, number=1)
    assert github.requests == []


@pytest.mark.parametrize(
    ("verb", "fields", "extra"),
    [
        ("open", OPEN, {"maintainer_can_modify": True}),
        ("open", OPEN, {"auto_merge": True}),
        ("comment", {"number": 1, "body": "x"}, {"event": "APPROVE"}),
        ("reply", {"number": 1, "discussion": "1", "body": "x"}, {"event": "APPROVE"}),
        ("edit", {"number": 1, "title": "x"}, {"state": "closed"}),
        ("edit", {"number": 1, "title": "x"}, {"base": "release/1"}),
        ("ready", {"number": 1}, {"query": "mutation { x }"}),
    ],
)
def test_other_fields_are_refused_with_nothing_sent(
    verb, fields, extra, owner, github, repo
) -> None:
    refused("forge_error", owner.call, verb, **fields, **extra)
    assert github.requests == []


@pytest.mark.parametrize(
    ("verb", "fields"),
    [
        ("open", {**OPEN, "title": "/merge"}),
        ("open", {**OPEN, "description": "x\n/merge"}),
        ("edit", {"number": 1, "description": "x\r/approve"}),
        ("comment", {"number": 1, "body": "/merge"}),
        ("reply", {"number": 1, "discussion": "1", "body": " /merge"}),
    ],
)
def test_command_lines_are_refused_here_too(verb, fields, owner, github, repo) -> None:
    refused("quick_action", owner.call, verb, **fields)
    assert github.requests == []


@pytest.mark.parametrize("change", [{"verb": "edit", "title": "x"}, {"verb": "ready"}])
def test_only_the_bots_own_requests_are_changed(change, owner, github, repo) -> None:
    verb = change["verb"]
    fields = {key: value for key, value in change.items() if key != "verb"}
    theirs = github.add_pull(repo, author=HUMAN_ID, draft=True)
    # The same login under another id is another account.
    copied = github.add_pull(repo, draft=True, user={"id": 1, "login": LOGIN})
    for number in (theirs, copied):
        refused("not_ours", owner.call, verb, number=number, **fields)
    armed = github.add_pull(repo, draft=True, auto_merge={"merge_method": "squash"})
    refused("auto_merge_on", owner.call, verb, number=armed, **fields)
    queued = github.add_pull(repo, draft=True)
    repo.timeline[queued] += ["added_to_merge_queue", "commented"]
    refused("auto_merge_on", owner.call, verb, number=queued, **fields)
    unsaid = github.add_pull(repo, draft=True)
    del repo.pulls[unsaid]["auto_merge"]
    refused("forge_error", owner.call, verb, number=unsaid, **fields)
    assert github.forge_writes == []


@pytest.mark.parametrize("path", ["globex/app", "acme-evil/app", "acme/app/x", "acme", "acme/../x"])
def test_another_organization_is_refused_with_nothing_sent(path, owner, github, repo) -> None:
    github.add_repo("globex/app")
    refused("wrong_org", owner.call, "request", repo=path, number=1)
    assert github.requests == []


@pytest.mark.parametrize("now", ["acme/renamed", "globex/app"])
def test_a_moved_repository_is_refused(now, owner, github) -> None:
    github.add_repo(now)
    github.moved[REPO] = now
    # GitHub makes a token under the old name too, and says which repository it is for.
    with pytest.raises(ForgeRefusal) as caught:
        owner.call("comment", number=1, body="x")
    assert caught.value.code in ("wrong_org", "forge_error")
    assert github.forge_writes == []


# -- a lost answer -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("verb", "fields", "count"),
    [
        ("open", OPEN, lambda repo: len(repo.pulls)),
        ("comment", {"number": 1, "body": "done"}, lambda repo: len(repo.comments[1])),
        ("reply", {"number": 1, "discussion": "50", "body": "yes"}, lambda r: len(r.replies[1])),
    ],
)
def test_a_lost_answer_and_a_retry_make_one_write(verb, fields, count, owner, github, repo) -> None:
    """The two kinds of comment have ids of their own, here far apart."""
    github.add_pull(repo, head="feature/z")
    repo.replies[1].append({**github.note("root"), "id": 50})
    if verb == "reply":
        repo.comments[1].append({**github.note("old"), "id": 9_000_000})
    before = count(repo)
    github.drop_after_write = 1
    lost = refused("forge_error", owner.call, verb, request_id="request-one", **fields)
    where = "https://github.com/acme/app/pull" + ("s." if verb == "open" else "/1.")
    assert lost.params == {"outcome": "unknown"} and where in lost.message
    again = owner.call(verb, request_id="request-one", **fields)
    assert owner.call(verb, request_id="request-one", **fields) == again
    assert count(repo) == before + 1


def test_a_comment_is_found_again_below_newer_review_comments(owner, github, repo) -> None:
    github.add_pull(repo)
    repo.replies[1].append({**github.note("root"), "id": 9_000_000})
    github.drop_after_write = 1
    refused("forge_error", owner.call, "comment", request_id="request-one", number=1, body="done")
    owner.call("comment", request_id="request-one", number=1, body="done")
    assert [note["body"] for note in repo.comments[1]] == ["done"]


# -- tokens --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("verb", "fields", "permissions"),
    [
        ("request", {"number": 1}, {"contents": "read", "pull_requests": "read"}),
        ("comment", {"number": 1, "body": "x"}, {"contents": "read", "pull_requests": "write"}),
        ("jobs", {"pipeline": 1}, {"actions": "read"}),
    ],
)
def test_a_token_is_for_one_repository_and_one_operation(
    verb, fields, permissions, owner, github, repo
) -> None:
    github.add_pull(repo, draft=True)
    owner.call(verb, **fields)
    minted = [seen.body for seen in github.writes if seen.path.endswith("/access_tokens")]
    assert minted == [{"repositories": ["app"], "permissions": permissions}]


def test_no_verbs_own_token_can_write_contents_and_nothing_can_write_workflows() -> None:
    verbs = github_api.PERMISSIONS
    assert set(verbs) == set(requests.HANDLERS)
    assert [name for name, asked in verbs.items() if asked.get("contents") == "write"] == []
    assert github_api.END_DRAFT == {"contents": "write", "pull_requests": "write"}
    strong = (github_api.END_DRAFT, github_api.GIT_PUSH)
    for asked in (*verbs.values(), *strong, github_api.GIT_FETCH):
        assert set(asked) <= {"contents", "pull_requests", "actions"}
        assert asked.get("actions", "read") == "read"


@pytest.mark.parametrize(
    "answer",
    [
        {"repositories": [{"full_name": "globex/app"}]},
        {"repositories": [{"full_name": REPO}, {"full_name": "acme/other"}]},
        {"repositories": None},
        {"permissions": {"contents": "write", "pull_requests": "read"}},
        {"permissions": {"contents": "read", "administration": "read"}},
        {"permissions": None},
    ],
)
def test_a_token_that_reaches_further_is_not_used(answer, owner, github, repo) -> None:
    github.add_pull(repo)
    github.mint_answer = answer
    refused("forge_error", owner.call, "request", number=1)
    assert not [seen for seen in github.requests if seen.path.startswith("/repos/")]


def test_a_cut_off_ends_the_tokens_of_a_job_that_is_still_running(github, repo, tmp_path) -> None:
    made, go, seen = threading.Event(), threading.Event(), []

    def job() -> None:
        with github_tokens.scope("hub", "node-1"):
            github_tokens.token(WORKER, tmp_path, REPO, github_api.GIT_PUSH)
            made.set()
            go.wait(10)
            seen.append(refused("access_off", github_tokens.token, WORKER, tmp_path, REPO, {}))

    thread = threading.Thread(target=job)
    thread.start()
    assert made.wait(10)
    github_tokens.end_scopes("hub", "node-2")
    github_tokens.end_scopes("other", None)
    github_tokens.wait_for_deletions()
    assert len(github.live_tokens) == 1
    github_tokens.end_scopes("hub", "node-1")
    github_tokens.wait_for_deletions()
    assert github.live_tokens == []
    go.set()
    thread.join(10)
    assert seen


def test_neither_key_nor_token_shows_up_anywhere(owner, github, repo, caplog, tmp_path) -> None:
    caplog.set_level(logging.DEBUG)
    github.add_pull(repo)
    repo.logs[6] = b"text"
    repo.jobs.append({"id": 6})
    said = [
        json.dumps(owner.call("request", number=1)),
        json.dumps(owner.call("comment", number=1, body="x")),
        json.dumps(owner.call("job_log", job=6)),
    ]
    # An error text that quotes the token is not passed on.
    quoted = json.dumps({"message": f"bad token {MINTED}-3"}).encode()
    github.canned = []
    real = github._route
    github._route = lambda *args: (  # type: ignore[method-assign]
        (422, json.loads(quoted), {}) if args[1][0] == "repos" else real(*args)
    )
    said.append(str(refused("forge_error", owner.call, "request", number=1)))
    github._route = real  # type: ignore[method-assign]
    files = [path.read_text() for path in tmp_path.rglob("*") if path.is_file()]
    key_line = app_key()[0].splitlines()[1]
    for text in (*said, *files, caplog.text, repr(github_tokens.Token(MINTED, "x"))):
        assert MINTED not in text and key_line not in text
        assert LOG_QUERY not in text and WORKER.secret not in text
    for seen in github.requests:
        where = {k: v for k, v in seen.headers.items() if k != "authorization"}
        assert MINTED not in json.dumps([seen.path, seen.query, where, seen.body])


# -- the token that ends a draft --------------------------------------------------------


def _strong(github: FakeGithub) -> list[str]:
    """The values of the tokens that were made to end a draft."""
    wanted = {"metadata": "read", **github_api.END_DRAFT}
    return [value for value, made in github.tokens.items() if made.permissions == wanted]


def test_the_strong_token_ends_one_draft_and_is_deleted(owner, github, repo) -> None:
    github.add_repo("acme/other")
    number = github.add_pull(repo, draft=True)
    with github_tokens.scope("hub", "node-1"):
        owner.call("ready", number=number)
        github_tokens.wait_for_deletions()
        # The job goes on, and only its reading token is left.
        assert [made.permissions for made in github.live_tokens] == [
            {"metadata": "read", **github_api.PERMISSIONS["ready"]}
        ]
    asked = [seen.body for seen in github.writes if seen.path.endswith("/access_tokens")]
    assert asked == [
        {"repositories": ["app"], "permissions": {"contents": "read", "pull_requests": "read"}},
        {"repositories": ["app"], "permissions": {"contents": "write", "pull_requests": "write"}},
    ]
    (strong,) = _strong(github)
    assert github.tokens[strong].repo == REPO
    used = [seen for seen in github.requests if strong in seen.headers.get("authorization", "")]
    assert [(seen.method, seen.path) for seen in used] == [
        ("POST", "/graphql"),
        ("DELETE", "/installation/token"),
    ]
    assert used[0].body["query"].startswith("mutation($id: ID!) { markPullRequestReadyForReview(")


def test_no_strong_token_is_made_without_a_draft_of_the_bots_to_end(owner, github, repo) -> None:
    done = github.add_pull(repo)
    theirs = github.add_pull(repo, author=HUMAN_ID, draft=True)
    command = github.add_pull(repo, draft=True, body="Why\n/approve")
    owner.call("ready", number=done)
    refused("not_ours", owner.call, "ready", number=theirs)
    refused("quick_action", owner.call, "ready", number=command)
    refused("quick_action", owner.call, "edit", number=command, title="t")
    draft = github.add_pull(repo, draft=True)
    # Off after the reads: the token is not even asked for.
    real = github_api.Github.mark_ready

    def late(self: Any, row: Any) -> Any:
        owner.on = False
        return real(self, row)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(github_api.Github, "mark_ready", late)
        refused("access_off", owner.call, "ready", number=draft)
    assert _strong(github) == [] and github.forge_writes == []


def test_a_cut_after_the_strong_token_was_made_stops_its_use(owner, github, repo) -> None:
    number = github.add_pull(repo, draft=True)
    real = github._app

    def cut(method: str, path: list[str], body: Any) -> Any:
        if method == "POST" and body["permissions"] == github_api.END_DRAFT:
            owner.on = False
        return real(method, path, body)

    github._app = cut  # type: ignore[method-assign]
    refused("access_off", owner.call, "ready", number=number)
    github_tokens.wait_for_deletions()
    assert len(_strong(github)) == 1 and github.live_tokens == []
    assert github.forge_writes == [] and repo.pulls[number]["draft"] is True


@pytest.mark.parametrize("answer", ["lost", "unreadable", "refused", "quoted"])
def test_the_strong_token_is_deleted_whatever_the_answer(answer, owner, github, repo) -> None:
    number = github.add_pull(repo, draft=True)
    real = github._graphql

    def spoiled(body: Any, mine: Any) -> Any:
        real(body, mine)
        if answer == "unreadable":
            return 200, {"data": {}}, {}
        if answer == "lost":
            return 502, {"message": "Bad gateway"}, {}
        repo.pulls[number]["draft"] = True
        said = f"no, {_strong(github)[0]}" if answer == "quoted" else "no"
        return 200, {"data": None, "errors": [{"message": said}]}, {}

    github._graphql = spoiled  # type: ignore[method-assign]
    stopped = refused("forge_error", owner.call, "ready", number=number)
    unknown = answer in ("lost", "unreadable")
    assert (stopped.params.get("outcome") == "unknown") is unknown
    assert MINTED not in str(stopped) and "no" in str(stopped)
    github_tokens.wait_for_deletions()
    assert len(_strong(github)) == 1 and github.live_tokens == []
    if unknown:
        # The draft was ended, so saying it again asks for nothing stronger than a read.
        assert owner.call("ready", number=number)["draft"] is False
        assert len(_strong(github)) == 1


def test_a_hard_kill_leaves_the_strong_token_to_its_hour(github, repo, tmp_path) -> None:
    """What nothing here can prevent: the token outlives the process, and only in GitHub."""
    script = """
import sys, time
from pathlib import Path
from local_operator.network.credentials.forge import github_api, github_tokens
from local_operator.secrets import access
from tests.fixtures.fake_github import FakeGithub
from tests.unit.network.test_forge_github import REPO, WORKER
key = sys.stdin.read()
access.retrieve_secret = lambda name, root=None: key.encode()
fake = object.__new__(FakeGithub)
fake.port = int(sys.argv[1])
github_tokens.TRANSPORT = fake.transport()
with github_tokens.scope("hub", "node-1"):
    github_tokens.token(WORKER, Path(sys.argv[2]), REPO, github_api.END_DRAFT)
    print("held", flush=True)
    time.sleep(60)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(github.port), str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
        },
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        process.stdin.write(app_key()[0])
        process.stdin.close()
        assert process.stdout.readline() == "held\n"
    finally:
        process.kill()
        process.wait(30)
        process.stdout.close()
    (left,) = github.live_tokens
    assert (left.repo, left.permissions) == (REPO, {"metadata": "read", **github_api.END_DRAFT})
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert not [path for path in files if MINTED.encode() in path.read_bytes()]
    left.ended = True  # GitHub's hour


@pytest.mark.parametrize("cut", [True, False])
def test_a_cut_during_the_handshake_stops_the_making_of_a_token(cut, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(access, "retrieve_secret", lambda name, root=None: app_key()[0].encode())
    switch = {"on": True}

    def still_on() -> None:
        if not switch["on"]:
            raise ForgeRefusal("access_off", "acme access is off for this device.")

    with _tls_server(tmp_path, lambda: switch.update(on=not cut)) as (host, received):
        monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "server.pem"))
        monkeypatch.setattr(github_tokens, "GITHUB_API_BASE", f"https://{host}")
        with github_tokens.scope("hub", "node-1", still_on):
            # The other server's empty answer holds no token.
            code = "access_off" if cut else "forge_error"
            make = (WORKER, tmp_path, REPO, github_api.END_DRAFT)
            refused(code, github_tokens.token, *make)
    assert len(received) == 1 and (received[0] == b"") is cut


# -- the log on another host ------------------------------------------------------------


@pytest.fixture
def log(github: FakeGithub, repo: Repo) -> FakeGithub:
    repo.jobs.append({"id": 6, "name": "unit"})
    repo.logs[6] = b"the log"
    return github


def test_the_log_host_gets_no_credential(log, owner) -> None:
    assert owner.call("job_log", job=6)["text"] == "the log"
    fetched = [seen for seen in log.requests if seen.headers["x-fake-host"] == log.ip]
    assert len(fetched) == 1
    assert not {"authorization", "cookie"} & set(fetched[0].headers)


@pytest.mark.parametrize(
    "target",
    [
        "http://logs.example/x",
        "https://logs.example:8443/x",
        "https://user@logs.example/x",
        "file:///etc/passwd",
        "//logs.example/x",
        "",
    ],
)
def test_only_plain_https_is_followed(target, log, owner) -> None:
    log.log_url = target
    refused("forge_error", owner.call, "job_log", job=6)
    assert not [seen for seen in log.requests if seen.headers["x-fake-host"] == log.ip]


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.0.0.8", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "::1"]
    + ["fe80::1%eth0", "fd00::1", "::ffff:127.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::"],
)
def test_an_inside_address_is_not_connected_to(address, log, owner, monkeypatch) -> None:
    for found in ([address], ["93.184.216.34", address]):
        monkeypatch.setattr(api, "_resolve", lambda host, found=found: found)
        refused("forge_error", owner.call, "job_log", job=6)
    assert not [seen for seen in log.requests if seen.headers["x-fake-host"] == log.ip]


def test_a_second_redirect_is_not_followed(log, owner) -> None:
    log.log_answer = (302, {"Location": f"https://logs.example/again?{LOG_QUERY}"})
    said = refused("forge_error", owner.call, "job_log", job=6)
    assert LOG_QUERY not in str(said)
    assert len([seen for seen in log.requests if seen.headers["x-fake-host"] == log.ip]) == 1


def test_an_oversized_log_is_cut_and_says_so(log, repo, owner, monkeypatch) -> None:
    repo.logs[6] = b"x" * 5000 + b"end"
    monkeypatch.setattr(api, "REPLY_TEXT_BYTES", 1000)
    tail = owner.call("job_log", job=6)
    assert tail["cut"] is True and tail["text"].endswith("end") and len(tail["text"]) == 1000
    monkeypatch.setattr(api, "MAX_LOG_BYTES", 2000)
    assert owner.call("job_log", job=6)["size_is_total"] is False


def test_every_other_call_refuses_a_redirect(owner, github, repo) -> None:
    github.add_pull(repo)
    github.redirect = "/pulls"
    refused("wrong_org", owner.call, "request", number=1)
    assert not [seen for seen in github.requests if seen.headers["x-fake-host"] == github.ip]


@pytest.mark.parametrize(
    ("verb", "fields"),
    [
        ("open", OPEN),
        ("comment", {"number": 1, "body": "x"}),
        ("reply", {"number": 1, "discussion": "50", "body": "x"}),
        ("edit", {"number": 1, "title": "t"}),
    ],
)
def test_a_repository_that_moves_before_the_write_is_refused(
    verb, fields, owner, github, repo
) -> None:
    github.add_pull(repo, head="feature/z")
    repo.replies[1].append({**github.note("root"), "id": 50})
    owner.at_recheck = lambda: github.moved.update({REPO: "globex/app"})
    before = json.dumps([repo.pulls, repo.comments, repo.replies], default=str)
    refused("wrong_org", owner.call, verb, **fields)
    assert json.dumps([repo.pulls, repo.comments, repo.replies], default=str) == before


def test_no_single_item_outgrows_a_mesh_record(owner, github, repo, monkeypatch) -> None:
    huge = "\U0001f600" * 1_000_000
    monkeypatch.setattr(api, "MAX_JSON_BYTES", 2**30)
    number = github.add_pull(repo, author=HUMAN_ID, title=huge, body=huge, html_url=huge)
    person = {"name": huge, "email": huge, "date": huge}
    repo.commits = [{"sha": huge, "commit": {"message": huge, "author": person}}]
    repo.files = [{"filename": huge, "previous_filename": huge, "status": huge, "patch": huge}]
    repo.comments[number].append({**github.note(huge), "user": {"id": 1, "login": huge}})
    repo.replies[number].append(github.note(huge, path=huge, line=3, side="RIGHT"))
    repo.reviews[number].append({**github.note(huge), "state": huge})
    for verb in ("request", "commits", "diff", "discussions"):
        size = len(json.dumps(owner.call(verb, number=number)))
        assert size < wire.MAX_RECORD_BYTES // 4, verb


# -- what the push rules read ----------------------------------------------------------


def _protected(github: FakeGithub, root: Path, *branches: str) -> tuple[str, ...]:
    found = github_api.GithubFacts().repository(WORKER, REPO, root=root, branches=branches)
    return found.protected


def test_the_usual_rule_on_the_default_branch_leaves_new_branches_free(
    github, repo, tmp_path
) -> None:
    for told in (True, False):
        github.tells_patterns = told
        assert _protected(github, tmp_path, "feature/new") == ("main",)
        assert _protected(github, tmp_path, "feature/x") == ()
        assert _protected(github, tmp_path, "main") == ("main",)


def test_a_wildcard_rule_covers_a_branch_that_is_not_there_yet(github, repo, tmp_path) -> None:
    repo.branches.add("release/1")
    repo.classic.append("release/*")
    assert "release/*" in _protected(github, tmp_path, "release/2")
    assert _protected(github, tmp_path, "release/1") == ("release/1",)
    assert _protected(github, tmp_path, "feature/x") == ()
    github.tells_patterns = False
    said = refused("protected_branch", _protected, github, tmp_path, "release/2")
    assert "release/1" in said.message and "release/2" in said.message
    assert _protected(github, tmp_path, "feature/x") == ()  # it exists, so GitHub says


@pytest.mark.parametrize(
    ("rules", "blocks_old", "blocks_new"),
    [
        (["deletion", "non_fast_forward"], False, False),
        (["required_status_checks", "required_signatures"], False, False),
        (["pull_request"], True, True),
        (["update"], True, True),
        (["merge_queue"], True, True),
        (["creation"], False, True),
        (["something_github_adds_later"], True, True),
    ],
)
def test_rulesets_block_only_when_they_keep_a_push_away(
    rules, blocks_old, blocks_new, github, repo, tmp_path
) -> None:
    repo.rulesets["~ALL"] = rules
    assert ("feature/x" in _protected(github, tmp_path, "feature/x")) is blocks_old
    assert ("feature/new" in _protected(github, tmp_path, "feature/new")) is blocks_new


@pytest.mark.parametrize("path", [r".*/rules/branches/.*", r".*/branches", r".*/branches/.*"])
def test_a_denied_protection_lookup_refuses(path, github, repo, tmp_path) -> None:
    github.deny = path
    refused("forge_error", _protected, github, tmp_path, "feature/new")


def test_an_incomplete_protection_list_refuses(github, repo, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(github_api, "_COMPLETE_PAGES", 1)
    monkeypatch.setattr(github_api, "_FULL_PAGE", 1)
    repo.rulesets["~ALL"] = ["deletion", "non_fast_forward"]
    refused("forge_error", _protected, github, tmp_path, "feature/x")


def test_two_protected_branches_leave_ordinary_new_branches_free(github, repo, tmp_path) -> None:
    repo.branches.add("develop")
    repo.classic.append("develop")
    assert set(_protected(github, tmp_path, "feature/new")) == {"main", "develop"}
    assert _protected(github, tmp_path, "develop") == ("develop",)
    # Asked with the token that reads contents; more is never minted for the question.
    assert {json.dumps(one.permissions) for one in github.tokens.values()} == {
        '{"metadata": "read", "contents": "read"}'
    }
    github.tells_patterns = False
    said = refused("protected_branch", _protected, github, tmp_path, "feature/new")
    assert "develop" in said.message and "feature/new" in said.message
    assert github.forge_writes == []


def test_a_request_in_a_merge_queue_counts_as_merging_by_itself(
    github, repo, owner, tmp_path, monkeypatch
) -> None:
    # The newest move is on the second page.
    monkeypatch.setattr(github_api, "_FULL_PAGE", 2)
    number = github.add_pull(repo)

    def merges_itself() -> bool:
        (found,) = github_api.GithubFacts().open_requests(WORKER, REPO, "feature/x", root=tmp_path)
        assert owner.call("request", number=number)["auto_merge"] is found.auto_merge
        return found.auto_merge

    assert merges_itself() is False
    repo.timeline[number] += ["added_to_merge_queue", "commented"]
    assert merges_itself() is True
    repo.timeline[number] += ["removed_from_merge_queue"]
    assert merges_itself() is False
    repo.timeline[number] += ["added_to_merge_queue"]
    assert merges_itself() is True
    github.deny = "timeline"
    refused(
        "forge_error",
        github_api.GithubFacts().open_requests,
        WORKER,
        REPO,
        "feature/x",
        root=tmp_path,
    )


def test_the_facts_about_requests_and_the_bot(github, repo, tmp_path) -> None:
    facts = github_api.GithubFacts()
    github.add_pull(repo)
    github.add_pull(repo, author=HUMAN_ID, auto_merge={"merge_method": "merge"})
    fork = github.add_pull(repo)
    repo.pulls[fork]["head"]["repo"] = {"id": 999}
    found = facts.open_requests(WORKER, REPO, "feature/x", root=tmp_path)
    assert sorted((one.by_bot, one.auto_merge) for one in found) == [(False, True), (True, False)]
    bot = facts.identity(WORKER, root=tmp_path)
    assert bot.name == LOGIN
    assert bot.email == f"{BOT_ID}+{LOGIN}@users.noreply.github.com"
    github.bot["id"] = HUMAN_ID
    refused("forge_error", facts.repository, WORKER, REPO, root=tmp_path)


def test_an_empty_repository_has_no_default_branch(github, repo, tmp_path) -> None:
    repo.branches.clear()
    found = github_api.GithubFacts().repository(WORKER, REPO, root=tmp_path, branches=["x"])
    assert found.default_branch == ""


def test_the_deletion_wait_is_bounded() -> None:
    started = time.monotonic()
    github_tokens.wait_for_deletions(0.1)
    assert time.monotonic() - started < 2
