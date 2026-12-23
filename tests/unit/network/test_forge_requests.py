"""The merge-request verbs against a fake GitLab, called the way a hostile node would.

Every test calls the raw handlers: nothing of ``forge-agent`` stands in front of the rules.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from local_operator.network.credentials.forge import api, gitlab_api, requests
from local_operator.network.credentials.forge.errors import ForgeRefusal
from local_operator.network.credentials.forge.workers import ForgeWorker
from local_operator.secrets import access
from tests.fixtures.fake_gitlab import (
    BOT_ID,
    HUMAN_ID,
    TOKEN,
    FakeGitlab,
    Project,
    running_gitlab,
)

SECRET_NAME = "ACME_BOT_MARKER_NAME"
WORKER = ForgeWorker(
    name="acme",
    host="gitlab.example",
    owner="acme",
    login="acme-bot",
    bot_id=BOT_ID,
    secret=SECRET_NAME,
    assignee_id=HUMAN_ID,
    kind="gitlab",
)
REPO = "acme/team/app"


class Owner:
    """The owner side for one device: its config root and the raw handler table."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.on = True
        self.rechecks = 0
        self._ids = 0

    def call(
        self,
        verb: str,
        /,
        *,
        device: str = "node-1",
        request_id: str | None = None,
        worker: ForgeWorker = WORKER,
        **fields: Any,
    ) -> dict[str, Any]:
        self._ids += 1

        def recheck() -> None:
            self.rechecks += 1
            if not self.on:
                raise ForgeRefusal("access_off", "acme access is off for this device.")

        ctx = SimpleNamespace(
            server=SimpleNamespace(root=self.root),
            worker=worker,
            device_id=device,
            network_id="net",
            recheck=recheck,
            job=SimpleNamespace(
                request_id=f"request-{self._ids}" if request_id is None else request_id,
                check=lambda: None,
            ),
        )
        return requests.handle(ctx, verb, {"repo": REPO, **fields})


@pytest.fixture
def gitlab(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeGitlab]:
    monkeypatch.setattr(access, "retrieve_secret", lambda name, root=None: TOKEN.encode())
    with running_gitlab() as fake:
        monkeypatch.setattr(gitlab_api, "TRANSPORT", fake.transport())
        yield fake
        fake.assert_only_allowed_writes()


@pytest.fixture
def project(gitlab: FakeGitlab) -> Project:
    return gitlab.add_project(REPO)


@pytest.fixture
def owner(tmp_path: Path) -> Owner:
    return Owner(tmp_path)


def refused(code: str, call: Any, *args: Any, **fields: Any) -> ForgeRefusal:
    with pytest.raises(ForgeRefusal) as caught:
        call(*args, **fields)
    assert caught.value.code == code, str(caught.value)
    return caught.value


OPEN = {"title": "Add x", "source": "feature/x", "target": "main"}


# -- every verb works ----------------------------------------------------------------


def test_check_reports_the_bot_and_never_the_token(owner: Owner, gitlab, project) -> None:
    assert owner.call("check") == {
        "worker": "acme-bot",
        "id": BOT_ID,
        "repo": REPO,
        "scopes": ["api"],
        "expires": "2027-01-31",
        "access_level": 30,
        "archived": False,
    }


@pytest.mark.parametrize(
    "spoil",
    [
        lambda fake, project: setattr(project, "archived", True),
        lambda fake, project: project.members.update({BOT_ID: 20}),
        lambda fake, project: project.members.clear(),
        lambda fake, project: fake.token_info.update(scopes=["read_api"]),
        lambda fake, project: fake.token_info.update(active=False),
        lambda fake, project: fake.account.update(id=HUMAN_ID),
    ],
)
def test_check_refuses_a_worker_that_cannot_do_the_work(spoil, owner, gitlab, project) -> None:
    spoil(gitlab, project)
    refused("forge_error", owner.call, "check")


def test_open_sends_only_the_fixed_fields(owner, gitlab, project) -> None:
    result = owner.call("open", **OPEN, description="Why.\n\nSee /usr/bin.", draft=True)
    assert result == {
        "number": 1,
        "url": f"https://gitlab.example/{REPO}/-/merge_requests/1",
        "title": "Draft: Add x",
        "draft": True,
    }
    assert [seen.body for seen in gitlab.writes] == [
        {
            "title": "Draft: Add x",
            "description": "Why.\n\nSee /usr/bin.",
            "source_branch": "feature/x",
            "target_branch": "main",
            "assignee_ids": [HUMAN_ID],
        }
    ]


def test_the_project_path_and_branch_stay_one_encoded_segment(owner, gitlab, project) -> None:
    owner.call("open", **OPEN)
    paths = [seen.path for seen in gitlab.requests]
    assert "/api/v4/projects/acme%2Fteam%2Fapp" in paths
    assert "/api/v4/projects/acme%2Fteam%2Fapp/repository/branches/feature%2Fx" in paths


@pytest.mark.parametrize("missing", ["source", "target"])
def test_open_needs_both_branches_in_this_project(missing, owner, gitlab, project) -> None:
    refused("forge_error", owner.call, "open", **{**OPEN, missing: "elsewhere"})
    refused("forge_error", owner.call, "open", **{**OPEN, "source": "main"})
    assert gitlab.writes == []


def test_comment_reply_edit_and_ready(owner, gitlab, project) -> None:
    number = gitlab.add_request(project, title="Draft: Add x")
    thread = gitlab.add_note(project, number, "Why?")
    note = owner.call("comment", number=number, body="Hello")
    assert note["url"].endswith(f"/merge_requests/{number}#note_{note['note']}")
    owner.call("reply", number=number, discussion=thread, body="Because.")
    assert [n["thread"] == thread for n in project.notes[number]] == [True, False, True]
    # A plain new title would silently take the request out of draft on GitLab.
    assert owner.call("edit", number=number, title="Add y", description="d")["draft"] is True
    assert project.requests[number]["title"] == "Draft: Add y"
    assert owner.call("ready", number=number)["draft"] is False
    assert project.requests[number]["title"] == "Add y"


def test_the_reads(owner, gitlab, project) -> None:
    number = gitlab.add_request(project, author=HUMAN_ID)
    gitlab.add_note(project, number, "Why?")
    project.diffs = [
        {"old_path": "a", "new_path": "a", "diff": "+1"},
        {"old_path": "b", "new_path": "b", "diff": "", "too_large": True},
    ]
    project.commits = [{"id": "c1", "title": "t", "author_name": "Acme Bot"}]
    project.pipelines = [{"id": 5, "status": "failed"}]
    project.jobs = [{"id": 9, "name": "unit", "status": "failed"}]
    project.logs = {9: b"boom\n"}
    assert owner.call("request", number=number)["author"] == f"user-{HUMAN_ID}"
    diff = owner.call("diff", number=number, per_page=1)
    assert (diff["items"][0]["diff"], diff["next_page"]) == ("+1", 2)
    second = owner.call("diff", number=number, per_page=1, page=2)
    assert second["items"][0]["diff_cut"] is True and second["next_page"] is None
    thread = owner.call("discussions", number=number)["items"][0]
    assert thread["notes"][0]["body"] == "Why?"
    assert owner.call("commits", number=number)["items"][0]["author_name"] == "Acme Bot"
    assert owner.call("pipelines", number=number)["items"][0]["id"] == 5
    assert owner.call("jobs", pipeline=5)["items"][0]["name"] == "unit"
    log = owner.call("job_log", job=9)
    assert (log["text"], log["cut"], log["status"]) == ("boom\n", False, "failed")
    assert gitlab.writes == []


# -- what does not exist -----------------------------------------------------------------


@pytest.mark.parametrize(
    "verb",
    ["merge", "approve", "unapprove", "rerun", "retry", "pipeline", "close", "delete", "Open", ""],
)
def test_other_verbs_are_refused_with_nothing_sent(verb, owner, gitlab, project) -> None:
    refused("mac_only", owner.call, verb, number=1)
    assert verb not in requests.HANDLERS
    assert gitlab.requests == []


@pytest.mark.parametrize(
    ("verb", "extra"),
    [
        ("open", {"merge_when_pipeline_succeeds": True}),
        ("open", {"auto_merge": True}),
        ("open", {"squash": True}),
        ("open", {"approvals_before_merge": 0}),
        ("open", {"target_project_id": 9}),
        ("open", {"assignee_ids": [1]}),
        ("open", {"url": "https://elsewhere.example"}),
        ("edit", {"state_event": "close"}),
        ("edit", {"target": "main"}),
        ("edit", {"labels": "x"}),
        ("comment", {"merge_request_diff_head_sha": "a" * 40}),
        ("comment", {"method": "PUT"}),
        ("comment", {"headers": {}}),
        ("diff", {"query": "a=b"}),
        ("check", {"number": 1}),
    ],
)
def test_other_fields_are_refused_with_nothing_sent(verb, extra, owner, gitlab, project) -> None:
    gitlab.add_request(project)
    base = {
        "open": OPEN,
        "edit": {"number": 1, "title": "t"},
        "comment": {"number": 1, "body": "b"},
    }
    usual: dict[str, Any] = base.get(verb, {} if verb == "check" else {"number": 1})
    refused("forge_error", owner.call, verb, **{**usual, **extra})
    assert gitlab.requests == []


@pytest.mark.parametrize(
    ("verb", "fields"),
    [
        ("request", {"number": "1/merge"}),
        ("request", {"number": True}),
        ("request", {"number": -1}),
        ("request", {}),
        ("reply", {"number": 1, "discussion": "../../merge", "body": "b"}),
        ("open", {**OPEN, "source": "../x"}),
        ("open", {**OPEN, "source": "a b"}),
        ("open", {**OPEN, "target": "-x"}),
        ("open", {**OPEN, "title": "a\nb"}),
        ("open", {**OPEN, "title": ["a"]}),
        ("open", {**OPEN, "draft": "yes"}),
        ("comment", {"number": 1, "body": "  "}),
        ("comment", {"number": 1, "body": "\ud800"}),
        ("comment", {"number": 1, "body": "b", "request_id": "x"}),
        ("diff", {"number": 1, "per_page": 101}),
    ],
)
def test_malformed_values_are_refused_with_nothing_sent(
    verb, fields, owner, gitlab, project
) -> None:
    refused("forge_error", owner.call, verb, **fields)
    assert gitlab.requests == []


def test_oversized_text_is_refused(owner, gitlab, project) -> None:
    body = "x" * (requests.MAX_TEXT_CHARS + 1)
    refused("too_large", owner.call, "comment", number=1, body=body)
    assert gitlab.requests == []


@pytest.mark.parametrize(
    "repo",
    [
        "globex/app",
        "acme/../globex/app",
        "acme%2Fapp",
        "acme/app%2f..%2f..%2fglobex",
        "acme",
        "https://gitlab.example/acme/app",
        "acme/app?x=1",
        "acmeother/app",
        "acme/./app",
        7,
    ],
)
def test_another_organization_is_refused_with_nothing_sent(repo, owner, gitlab, project) -> None:
    refused("wrong_org", owner.call, "check", repo=repo)
    assert gitlab.requests == []


def test_a_project_that_moved_is_refused(owner, gitlab, project) -> None:
    # GitLab keeps answering on the old path after a rename or a transfer.
    project.path = "globex/app"
    refused("wrong_org", owner.call, "comment", number=1, body="b")
    project.path = "acme/renamed"
    refused("wrong_org", owner.call, "comment", number=1, body="b")
    assert gitlab.writes == []


def test_case_differences_reach_the_same_project(owner, gitlab, project) -> None:
    assert owner.call("check", repo="Acme/Team/App")["repo"] == REPO


def test_a_github_worker_is_not_served_by_the_gitlab_code(owner, gitlab, project) -> None:
    github = ForgeWorker(
        name="globex",
        host="github.example",
        owner="globex",
        login="globex-bot[bot]",
        bot_id=1,
        secret="X",
        app_id=1,
        installation_id=1,
        kind="github",
    )
    refused("forge_error", owner.call, "check", worker=github, repo="globex/app")
    assert gitlab.requests == []


@pytest.mark.parametrize("char", ["\x00", "\x0b", "\x0c", "\x1b", "\x7f", "\x85"])
def test_control_characters_are_refused_in_every_text_field(char, owner, gitlab) -> None:
    text = f"a{char}/merge"
    for verb, fields in (
        ("open", {**OPEN, "description": text}),
        ("open", {**OPEN, "title": text}),
        ("edit", {"number": 1, "description": text}),
        ("edit", {"number": 1, "title": text}),
        ("comment", {"number": 1, "body": text}),
        ("reply", {"number": 1, "discussion": "a" * 40, "body": text}),
    ):
        refused("forge_error", owner.call, verb, **fields)
    assert gitlab.requests == []


# -- commands hidden in text --------------------------------------------------------------

COMMANDS = ("/merge", "/approve", "/submit_review approve")
FORMS = {
    "alone": "{}",
    "after LF": "text\n{}\nmore",
    "after CRLF": "text\r\n{}\r\nmore",
    "after bare CR": "text\r{}\rmore",
    "CR first": "\r{}",
    "CRLF last": "{}\r\n",
    "text starts indented": " \t{}",
    "text starts with blank lines": "\n \n  {}",
    "fence": "```\n{}\n```",
    "HTML comment": "<!--\n{}\n-->",
    "under a quote": "> quoted\n{}",
    "under a list": "- item\n{}",
    "trailing tab": "{}\t",
    "no-break space": "{}\u00a0now",
    "upper case": "text\n{}",
}


def hidden(form: str, command: str) -> str:
    return FORMS[form].format(command.upper() if form == "upper case" else command)


@pytest.mark.parametrize("form", FORMS)
def test_command_lines_are_refused_everywhere(form, owner, gitlab, project) -> None:
    number = gitlab.add_request(project)
    thread = gitlab.add_note(project, number, "Why?")
    for command in COMMANDS:
        text = hidden(form, command)
        for verb, fields in (
            ("open", {**OPEN, "description": text}),
            ("open", {**OPEN, "title": text}),
            ("edit", {"number": number, "description": text}),
            ("edit", {"number": number, "title": text}),
            ("comment", {"number": number, "body": text}),
            ("reply", {"number": number, "discussion": thread, "body": text}),
        ):
            refused("quick_action", owner.call, verb, **fields)
    assert gitlab.requests == []


@pytest.mark.parametrize(
    "text",
    [
        "/mer\rge",  # GitLab deletes every CR before it looks for commands
        "/\rmerge",
        "text\n/mer\r\r\nge",
        "/mer\u200bge",
        "/assign me",  # any command, known here or not
        "Draft: /merge",
    ],
)
def test_split_and_unknown_commands_are_refused(text, owner, gitlab, project) -> None:
    if text.startswith("Draft"):
        refused("quick_action", owner.call, "open", **{**OPEN, "title": text})
    else:
        refused("quick_action", owner.call, "comment", number=1, body=text)
    assert gitlab.requests == []


@pytest.mark.parametrize(
    "text",
    [
        "/usr/bin holds it",
        "Run /usr/bin/env",
        "- /usr/local/bin",
        "Please do not /merge yet",
        # GitLab runs a command only from the first column.
        "text\n  /merge",
        "text\n\t/merge",
        "> /merge",
        "- /merge",
        "1. /merge",
        "**/tests are skipped",
        "and/or",
        "http://a.example/merge",
        "`/merge` runs as a command",
        "/ alone",
    ],
)
def test_ordinary_prose_passes(text, owner, gitlab, project) -> None:
    number = gitlab.add_request(project)
    owner.call("comment", number=number, body=text)
    assert gitlab.writes[-1].body == {"body": text}


# -- other people's requests, and requests that merge themselves ---------------------------------


@pytest.mark.parametrize(("verb", "fields"), [("edit", {"title": "t"}), ("ready", {})])
def test_only_the_bots_own_requests_change(verb, fields, owner, gitlab, project) -> None:
    number = gitlab.add_request(project, author=HUMAN_ID, title="Draft: theirs")
    # A renamed account can leave its login behind; the number is what counts.
    project.requests[number]["author"]["username"] = "acme-bot"
    refused("not_ours", owner.call, verb, number=number, **fields)
    assert gitlab.writes == []


@pytest.mark.parametrize(("verb", "fields"), [("edit", {"title": "t"}), ("ready", {})])
def test_a_request_set_to_merge_itself_is_left_alone(verb, fields, owner, gitlab, project) -> None:
    number = gitlab.add_request(project, title="Draft: ours", merge_when_pipeline_succeeds=True)
    refused("auto_merge_on", owner.call, verb, number=number, **fields)
    del project.requests[number]["merge_when_pipeline_succeeds"]
    refused("forge_error", owner.call, verb, number=number, **fields)
    assert gitlab.writes == []


# -- the switch -------------------------------------------------------------------------------


def test_the_switch_is_read_again_just_before_each_write(owner, gitlab, project) -> None:
    number = gitlab.add_request(project, title="Draft: ours")
    thread = gitlab.add_note(project, number, "Why?")
    owner.on = False
    for verb, fields in (
        ("open", OPEN),
        ("comment", {"number": number, "body": "b"}),
        ("reply", {"number": number, "discussion": thread, "body": "b"}),
        ("edit", {"number": number, "title": "t"}),
        ("ready", {"number": number}),
    ):
        refused("access_off", owner.call, verb, request_id="same-request", **fields)
    assert owner.rechecks == 5
    assert gitlab.writes == []
    # A write that was stopped here never happened, so its id is free again.
    owner.on = True
    owner.call("comment", request_id="same-request", number=number, body="b")
    assert len(gitlab.writes) == 1


# -- replays -----------------------------------------------------------------------------------


def _creating(gitlab: FakeGitlab, project: Project) -> list[tuple[str, dict[str, Any]]]:
    number = gitlab.add_request(project, source_branch="other")
    thread = gitlab.add_note(project, number, "Why?")
    # The same words from the bot, long ago: never to be taken for the new write.
    gitlab.add_note(project, number, "Hello", author=BOT_ID)
    return [
        ("open", OPEN),
        ("comment", {"number": number, "body": "Hello\r\n"}),
        ("reply", {"number": number, "discussion": thread, "body": "Hello"}),
    ]


def test_a_retry_returns_the_first_result(owner, gitlab, project, tmp_path) -> None:
    for verb, fields in _creating(gitlab, project):
        before = len(gitlab.writes)
        first = owner.call(verb, request_id=f"{verb}-request", **fields)
        # A new Owner over the same folder is a relay that restarted.
        again = Owner(tmp_path).call(verb, request_id=f"{verb}-request", **fields)
        assert again == first
        assert len(gitlab.writes) == before + 1


def test_a_lost_answer_and_a_retry_make_one_write(owner, gitlab, project, tmp_path) -> None:
    for verb, fields in _creating(gitlab, project):
        before = len(gitlab.writes)
        gitlab.drop_after_write = 1
        refused("forge_error", owner.call, verb, request_id=f"{verb}-request", **fields)
        found = Owner(tmp_path).call(verb, request_id=f"{verb}-request", **fields)
        assert len(gitlab.writes) == before + 1
        newest = max(note["id"] for notes in project.notes.values() for note in notes)
        assert found.get("note", newest) == newest
        assert found["number"] == (2 if verb == "open" else 1)


def test_a_lost_answer_is_not_resent_until_the_forge_has_settled(
    owner, gitlab, project, monkeypatch
) -> None:
    number = gitlab.add_request(project)
    gitlab.canned = []
    comment = {"request_id": "one-request", "number": number, "body": "Hello"}
    gitlab.drop_after_write = 1
    refused("forge_error", owner.call, "comment", **comment)
    project.notes[number].clear()  # the forge gave up on it after all
    refused("forge_error", owner.call, "comment", **comment)
    assert len(gitlab.writes) == 1
    later = time.time() + requests.SETTLE_S + 1
    monkeypatch.setattr(requests.time, "time", lambda: later)
    owner.call("comment", **comment)
    assert len(gitlab.writes) == 2 and len(project.notes[number]) == 1


def test_two_retries_at_once_make_one_write(owner, gitlab, project) -> None:
    number = gitlab.add_request(project)
    results: list[dict[str, Any]] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(
                owner.call("comment", request_id="one-request", number=number, body="Hello")
            )
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4 and len({json.dumps(r) for r in results}) == 1
    assert len(gitlab.writes) == 1


def test_a_request_id_belongs_to_one_device_worker_verb_and_content(owner, gitlab, project) -> None:
    number = gitlab.add_request(project)
    same = {"request_id": "one-request", "number": number}
    owner.call("comment", body="Hello", **same)
    refused("forge_error", owner.call, "comment", body="Other", **same)
    refused("forge_error", owner.call, "open", request_id="one-request", **OPEN)
    other = ForgeWorker(**{**vars(WORKER), "name": "acme-two"})
    refused("forge_error", owner.call, "comment", body="Hello", worker=other, **same)
    assert len(gitlab.writes) == 1
    # Another device's id is its own, and it does not learn the first one's result.
    owner.call("comment", device="node-2", body="Hello", **same)
    assert len(gitlab.writes) == 2


@pytest.mark.parametrize("request_id", ["", "short", "a/../../b-c-d", "x" * 129])
def test_writes_need_a_usable_request_id(request_id, owner, gitlab, project) -> None:
    refused("forge_error", owner.call, "open", request_id=request_id, **OPEN)
    refused("forge_error", owner.call, "comment", request_id=request_id, number=1, body="b")
    assert gitlab.requests == []


def test_a_damaged_record_refuses_rather_than_writing_again(
    owner, gitlab, project, tmp_path
) -> None:
    number = gitlab.add_request(project)
    comment = {"request_id": "one-request", "number": number, "body": "Hello"}
    owner.call("comment", **comment)
    [record] = tmp_path.rglob("forge-requests/*/*.json")
    record.write_text("{")
    refused("forge_error", owner.call, "comment", **comment)
    assert len(gitlab.writes) == 1


def test_one_device_cannot_push_out_anothers_records(
    owner, gitlab, project, monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(requests, "_KEEP", 2)
    number = gitlab.add_request(project)
    owner.call("comment", request_id="kept-request", device="node-2", number=number, body="a")
    for turn in range(4):
        owner.call("comment", request_id=f"request-{turn}", number=number, body="a")
    assert len(list(tmp_path.rglob("forge-requests/*/*.json"))) == 3
    before = len(gitlab.writes)
    owner.call("comment", request_id="kept-request", device="node-2", number=number, body="a")
    assert len(gitlab.writes) == before


# -- the connection ------------------------------------------------------------------------------


def test_a_redirect_is_not_followed(owner, gitlab, project) -> None:
    gitlab.canned = [(302, {"Location": f"http://127.0.0.1:{gitlab.port}/steal"}, b"")]
    refused("forge_error", owner.call, "check")
    assert len(gitlab.requests) == 1


def test_forge_errors_become_one_short_safe_line(owner, gitlab, project) -> None:
    long = json.dumps({"message": "bad\n\x1b[31m" + "x" * 5000}).encode()
    gitlab.canned = [(400, {}, long)]
    message = refused("forge_error", owner.call, "check").message
    assert len(message) < 300 and message.isprintable()
    gitlab.canned = [(400, {}, json.dumps({"message": f"token {TOKEN} is bad"}).encode())]
    assert TOKEN not in str(refused("forge_error", owner.call, "check"))
    gitlab.canned = [(502, {}, b"<html>internal-proxy-7</html>")]
    assert "internal-proxy" not in str(refused("forge_error", owner.call, "check"))


def test_a_huge_answer_is_cut_off(owner, gitlab, project, monkeypatch) -> None:
    monkeypatch.setattr(api, "MAX_JSON_BYTES", 1000)
    gitlab.canned = [(200, {}, b'"' + b"x" * 5000 + b'"')]
    refused("too_large", owner.call, "check")


def test_a_compressed_answer_is_refused(owner, gitlab, project) -> None:
    gitlab.canned = [(200, {"Content-Encoding": "gzip"}, b"\x1f\x8b")]
    refused("forge_error", owner.call, "check")
    assert gitlab.requests[0].headers["accept-encoding"] == "identity"


def test_a_long_log_is_windowed_and_says_so(owner, gitlab, project, monkeypatch) -> None:
    monkeypatch.setattr(api, "REPLY_TEXT_BYTES", 1000)
    lines = b"".join(b"line %05d\n" % n for n in range(2000))
    project.jobs, project.logs = [{"id": 9, "status": "failed"}], {9: lines}
    log = owner.call("job_log", job=9)
    assert log["text"].encode() == lines[-1000:]
    assert (log["cut"], log["size"], log["offset"]) == (True, len(lines), len(lines) - 1000)
    part = owner.call("job_log", job=9, offset=5000)
    assert part["text"].encode() == lines[5000:6000] and part["cut"] is True
    whole, at = b"", 0
    while at < log["size"]:
        part = owner.call("job_log", job=9, offset=at)
        whole, at = whole + part["text"].encode(), part["end"]
    assert whole == lines


def test_a_large_diff_is_cut_and_says_so(owner, gitlab, project, monkeypatch) -> None:
    monkeypatch.setattr(requests, "REPLY_TEXT_BYTES", 2000)
    number = gitlab.add_request(project)
    project.diffs = [{"new_path": str(n), "diff": "x" * 900} for n in range(5)]
    page = owner.call("diff", number=number)
    assert page["omitted"] == 5 - len(page["items"]) > 0
    project.diffs = [{"new_path": "big", "diff": "x" * 5000}]
    [item] = owner.call("diff", number=number)["items"]
    assert len(item["diff"]) == 1000 and item["diff_cut"] is True


def test_production_checks_the_forges_certificate(owner, monkeypatch, tmp_path) -> None:
    """A real TLS server with a certificate nobody signed gets no request at all."""
    import datetime
    import socketserver
    import ssl

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
        .sign(key, hashes.SHA256())
    )
    pem = tmp_path / "server.pem"
    pem.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        + certificate.public_bytes(serialization.Encoding.PEM)
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pem)
    received: list[bytes] = []

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            try:
                received.append(context.wrap_socket(self.request, server_side=True).recv(4096))
            except OSError:
                pass  # the client hung up on the certificate, which is the point

    monkeypatch.setattr(access, "retrieve_secret", lambda name, root=None: TOKEN.encode())
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            host = f"localhost:{server.server_address[1]}"
            local = ForgeWorker(**{**vars(WORKER), "host": host})
            refused("forge_error", owner.call, "check", worker=local)
        finally:
            server.shutdown()
            thread.join()
    assert b"".join(received) == b""


# -- the credential -------------------------------------------------------------------------------


def test_the_credential_appears_only_in_the_forges_auth_header(
    owner, gitlab, project, tmp_path, caplog
) -> None:
    caplog.set_level(logging.DEBUG)
    said: list[str] = []
    for verb, fields in _creating(gitlab, project):
        said.append(repr(owner.call(verb, request_id=f"{verb}-request", **fields)))
    said.append(repr(owner.call("check")))
    gitlab.canned = [(401, {}, b'{"message": "401 Unauthorized"}')]
    said.append(repr(refused("forge_error", owner.call, "check").to_detail()))
    gitlab.drop_after_write = 1
    lost = refused("forge_error", owner.call, "comment", number=1, body="lost")
    said.append(repr(lost.to_detail()))
    said.append(caplog.text)
    said += [path.read_text() for path in tmp_path.rglob("*") if path.is_file()]
    for seen in gitlab.requests:
        assert seen.headers.pop("private-token") == TOKEN
        said.append(repr(seen))
    for marker in (TOKEN, SECRET_NAME):
        assert not any(marker in text for text in said)


# -- what the push rules read --------------------------------------------------------------------


def test_facts_for_the_push_rules(gitlab, project, tmp_path) -> None:
    facts = gitlab_api.GitlabFacts()
    project.protected = [f"release/{n}" for n in range(150)] + ["stable-*"]
    found = facts.repository(WORKER, "ACME/team/app", root=tmp_path)
    assert (found.canonical_path, found.default_branch) == (REPO, "main")
    assert len(found.protected) == 151 and found.protected[-1] == "stable-*"
    gitlab.add_request(project, author=HUMAN_ID, merge_when_pipeline_succeeds=True)
    gitlab.add_request(project)
    gitlab.add_request(project, source_project_id=99)  # a fork's branch of the same name
    gitlab.add_request(project, state="merged")
    rows = facts.open_requests(WORKER, REPO, "feature/x", root=tmp_path)
    assert {(row.by_bot, row.auto_merge) for row in rows} == {(True, False), (False, True)}
    assert facts.open_requests(WORKER, REPO, "feature/other", root=tmp_path) == []
    who = facts.identity(WORKER, root=tmp_path)
    assert (who.name, who.email) == ("Acme Bot", "acme-bot@gitlab.example")


def test_facts_are_complete_or_refused(gitlab, project, tmp_path) -> None:
    facts = gitlab_api.GitlabFacts()
    project.protected = [str(n) for n in range(2001)]
    refused("forge_error", facts.repository, WORKER, REPO, root=tmp_path)
    gitlab.canned = [(200, {}, b"[]")]
    refused("forge_error", facts.open_requests, WORKER, REPO, "feature/x", root=tmp_path)
    gitlab.canned = [(500, {}, b"")]
    refused("forge_error", facts.open_requests, WORKER, REPO, "feature/x", root=tmp_path)
    gitlab.account["commit_email"] = ""
    refused("forge_error", facts.identity, WORKER, root=tmp_path)
    gitlab.account.update(commit_email="a@b.example", id=HUMAN_ID)
    refused("forge_error", facts.identity, WORKER, root=tmp_path)
