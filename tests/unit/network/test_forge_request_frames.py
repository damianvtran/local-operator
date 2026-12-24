"""Raw ``forge_*`` frames from a modified node, through dispatch and the job threads.

The rules themselves are covered in ``test_forge_requests``; this proves that the wire
reaches them and offers no way round: a frame's verb and fields are all a node controls.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from local_operator.network import audit
from local_operator.network.credentials.forge import dispatch, gate, gitlab_api
from local_operator.secrets import access
from tests.fixtures.fake_gitlab import (
    BOT_ID,
    HUMAN_ID,
    TOKEN,
    FakeGitlab,
    running_gitlab,
)

REPO = "acme/app"
SECRET_NAME = "ACME_BOT_MARKER_NAME"


class Node:
    """A peer that sends whatever it likes over an authenticated link."""

    def __init__(self, server: Any) -> None:
        self.server = server
        self.link = SimpleNamespace(device_id="node-1", network_id="net-1")
        self.replies: list[dict[str, Any]] = []

    def send(self, kind: str, **frame: Any) -> dict[str, Any]:
        reply = dispatch.on_forge_frame(
            None, self.link, {"key": "forge:acme", **frame, "kind": kind}, server=self.server
        )
        self.replies.append(reply)
        return reply

    def run(self, verb: Any, fields: Any, request_id: str = "request-1") -> dict[str, Any]:
        """The job's result, or whichever refusal came first."""
        started = self.send("forge_start", verb=verb, fields=fields, request_id=request_id)
        if "job" not in started:
            return started
        until = time.monotonic() + 60
        while time.monotonic() < until:
            view = self.send("forge_poll", job=started["job"])
            if view.get("state") == "done":
                return view["result"]
            if view.get("state") == "failed":
                return view["error"]
            time.sleep(0.01)
        raise AssertionError("the job did not finish")


@pytest.fixture
def switch(monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    state = {"on": True}
    monkeypatch.setattr(gate, "is_open", lambda *_args: state["on"])
    return state


@pytest.fixture
def gitlab(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeGitlab]:
    monkeypatch.setattr(access, "retrieve_secret", lambda name, root=None: TOKEN.encode())
    with running_gitlab() as fake:
        monkeypatch.setattr(gitlab_api, "TRANSPORT", fake.transport())
        project = fake.add_project(REPO)
        fake.add_request(project, author=HUMAN_ID)
        yield fake
        fake.assert_only_allowed_writes()


@pytest.fixture
def node(tmp_path: Path, switch: dict[str, bool]) -> Iterator[Node]:
    worker = {
        "host": "gitlab.example",
        "owner": "acme",
        "login": "acme-bot",
        "bot_id": BOT_ID,
        "secret": SECRET_NAME,
    }
    values = {"network": {"credentials": {"forge": {"workers": {"acme": worker}}}}}
    (tmp_path / "config.yml").write_text(json.dumps({"version": "0.0.0", "values": values}))
    server = SimpleNamespace(
        root=tmp_path, identity=SimpleNamespace(device_id="owner-1", name="studio")
    )
    peer = Node(server)
    yield peer
    dispatch.close_jobs(peer.server)


def test_a_frame_runs_a_verb_and_a_repeat_writes_once(node: Node, gitlab: FakeGitlab) -> None:
    fields = {"repo": REPO, "number": 1, "body": "Done"}
    first = node.run("comment", fields)
    assert first["note"]
    # The relay restarts: only what is on disk is left.
    dispatch.close_jobs(node.server)
    node.server = SimpleNamespace(root=node.server.root, identity=node.server.identity)
    assert node.run("comment", fields) == first
    assert len(gitlab.writes) == 1
    assert node.run("comment", fields, request_id="")["code"] == "forge_error"
    said = json.dumps(node.replies)
    assert TOKEN not in said and SECRET_NAME not in said


@pytest.mark.parametrize(
    ("verb", "fields", "code"),
    [
        ("merge", {"repo": REPO, "number": 1}, "mac_only"),
        ("approve", {"repo": REPO, "number": 1}, "mac_only"),
        (["merge"], {"repo": REPO, "number": 1}, "mac_only"),
        ("comment", {"repo": REPO, "number": 1, "body": "x", "url": "https://a"}, "forge_error"),
        ("request", {"repo": REPO, "number": "1/merge"}, "forge_error"),
        ("request", {"repo": "globex/app", "number": 1}, "wrong_org"),
        ("comment", {"repo": REPO, "number": 1, "body": "a\n/merge"}, "quick_action"),
        ("comment", {"repo": REPO, "number": 1, "body": "/mer\rge"}, "quick_action"),
        ("request", [REPO], "forge_error"),
    ],
)
def test_what_a_modified_node_cannot_do(verb, fields, code, node: Node, gitlab) -> None:
    assert node.run(verb, fields)["code"] == code
    assert gitlab.requests == []


def test_another_authors_request_stays_as_it_is(node: Node, gitlab: FakeGitlab) -> None:
    assert node.run("ready", {"repo": REPO, "number": 1})["code"] == "not_ours"
    assert gitlab.writes == []


def test_nothing_runs_once_the_switch_is_off(node: Node, gitlab: FakeGitlab, switch) -> None:
    switch["on"] = False
    fields = {"repo": REPO, "number": 1, "body": "Done"}
    assert node.run("comment", fields)["code"] == "access_off"
    assert gitlab.requests == []


def test_a_lost_forge_answer_can_be_retried_through_the_wire(
    node: Node, gitlab: FakeGitlab
) -> None:
    fields = {"repo": REPO, "number": 1, "body": "Done"}
    rows: list[Any] = []
    node.server.audit = SimpleNamespace(record=rows.append)
    gitlab.drop_after_write = 1
    lost = node.run("comment", fields)
    assert (lost["code"], lost["params"]) == ("forge_error", {"outcome": "unknown"})
    assert node.run("comment", fields)["note"]
    assert len(gitlab.writes) == 1
    assert node.run("comment", {**fields, "body": "/merge"})["code"] == "quick_action"
    # The owner's log does not call a comment that is there "refused".
    assert [row.outcome for row in rows] == ["unknown", "ok", "refused"]
    assert {row.outcome for row in rows} <= set(audit.OUTCOMES)
