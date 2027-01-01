"""CLI hub history verbs: revisions / rollback / archive / restore / delete.

Drives the handlers with a recording fake client and the real parser, so the
flags a user types, the target they send and the printed lines are pinned
without a network or a login.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from local_operator import hub_history_cli
from local_operator.cli import build_cli_parser
from local_operator.clients._http import APIError


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    # -- revisions -----------------------------------------------------------

    def list_agent_revisions(self, hub_id: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("list_agent_revisions", (hub_id,), kwargs))
        return {
            "family": "agent",
            "item_id": hub_id,
            "content_revision": 2,
            "revision": '"revision-v1-2"',
            "revisions": [
                {
                    "content_revision": 2,
                    "revision": '"revision-v1-2"',
                    "operation": "republish",
                    "created_at": "2026-12-31T00:00:00Z",
                    "current": True,
                },
                {
                    "content_revision": 1,
                    "revision": '"revision-v1-1"',
                    "operation": "publish",
                    "created_at": "2026-12-30T00:00:00Z",
                    "current": False,
                },
            ],
            "sync_contract": {"revision_cas": 1, "history": 1, "archive": 1},
        }

    def rollback_agent(self, hub_id: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("rollback_agent", (hub_id,), kwargs))
        return {"content_revision": 3, "revision": '"revision-v1-3"', "rolled_back_to": 1}

    def archive_agent(self, hub_id: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("archive_agent", (hub_id,), kwargs))
        return {"id": hub_id, "archived_at": "2026-12-31T00:00:00Z"}

    def restore_agent(self, hub_id: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("restore_agent", (hub_id,), kwargs))
        return {"id": hub_id}

    def delete_agent(self, hub_id: str, **kwargs: Any) -> None:
        self.calls.append(("delete_agent", (hub_id,), kwargs))
        return None

    # -- teams / skills ------------------------------------------------------

    def list_team_revisions(self, hub_id: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("list_team_revisions", (hub_id,), kwargs))
        return {
            "family": "team",
            "item_id": hub_id,
            "content_revision": 1,
            "revision": '"t1"',
            "revisions": [],
        }

    def archive_team(self, hub_id: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("archive_team", (hub_id,), kwargs))
        return {"id": hub_id}

    def delete_skill(self, hub_id: str, **kwargs: Any) -> None:
        self.calls.append(("delete_skill", (hub_id,), kwargs))
        return None

    def restore_skill(self, hub_id: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("restore_skill", (hub_id,), kwargs))
        return {"id": hub_id}


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    fake = FakeClient()
    monkeypatch.setattr(hub_history_cli, "_client", lambda _base: fake)
    return fake


def _run(argv: list[str], family: str, action: str, base: Path = Path(".")) -> int:
    args = build_cli_parser().parse_args(argv)
    return hub_history_cli.command(family, action, args, base)


def test_agents_revisions_prints_the_table_and_etag(client: FakeClient, capsys) -> None:
    assert _run(["agents", "revisions", "ag-1"], "agent", "revisions") == 0
    out = capsys.readouterr().out
    assert "current revision 2" in out
    assert 'If-Match: "revision-v1-2"' in out
    assert "*    2  republish" in out
    assert client.calls[0] == (
        "list_agent_revisions",
        ("ag-1",),
        {"visibility": "public", "tenant_id": None, "page": None, "per_page": None},
    )


def test_revisions_json_and_org_target(client: FakeClient, capsys) -> None:
    assert (
        _run(
            ["agents", "revisions", "ag-1", "--org", "t-1", "--page", "2", "--json"],
            "agent",
            "revisions",
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["revisions"][0]["content_revision"] == 2
    assert client.calls[0][2] == {
        "visibility": "org",
        "tenant_id": "t-1",
        "page": 2,
        "per_page": None,
    }


def test_rollback_reads_the_current_etag_when_if_match_is_omitted(
    client: FakeClient, capsys
) -> None:
    assert _run(["agents", "rollback", "ag-1", "1"], "agent", "rollback") == 0
    assert client.calls[0][0] == "list_agent_revisions"
    assert client.calls[1] == (
        "rollback_agent",
        ("ag-1",),
        {
            "content_revision": 1,
            "visibility": "public",
            "tenant_id": None,
            "if_match": '"revision-v1-2"',
        },
    )
    assert "Rolled back agent ag-1 to revision 1 (now revision 3)" in capsys.readouterr().out


def test_rollback_uses_the_given_if_match_without_a_read(client: FakeClient) -> None:
    assert (
        _run(
            ["agents", "rollback", "ag-1", "1", "--if-match", '"held"', "--json"],
            "agent",
            "rollback",
        )
        == 0
    )
    assert [call[0] for call in client.calls] == ["rollback_agent"]
    assert client.calls[0][2]["if_match"] == '"held"'


def test_archive_restore_and_team_target(client: FakeClient) -> None:
    assert _run(["teams", "archive", "tm-1", "--org", "t-1"], "team", "archive") == 0
    assert client.calls[-1] == (
        "archive_team",
        ("tm-1",),
        {"visibility": "org", "tenant_id": "t-1", "if_match": None},
    )
    assert _run(["skills", "restore", "skill-1"], "skill", "restore") == 0
    assert client.calls[-1] == (
        "restore_skill",
        ("skill-1",),
        {"visibility": "public", "tenant_id": None, "if_match": None},
    )


def test_delete_defaults_to_archive_and_permanent_deletes(client: FakeClient, capsys) -> None:
    assert _run(["agents", "delete", "--id", "ag-1"], "agent", "delete") == 0
    assert client.calls[-1][0] == "archive_agent"
    assert "reversible" in capsys.readouterr().out

    assert _run(["skills", "delete", "skill-1", "--permanent"], "skill", "delete") == 0
    assert client.calls[-1] == (
        "delete_skill",
        ("skill-1",),
        {"visibility": "public", "tenant_id": None},
    )
    assert "Permanently deleted skill skill-1" in capsys.readouterr().out

    assert _run(["teams", "delete", "tm-1", "--org", "t-1"], "team", "delete") == 0
    assert client.calls[-1] == (
        "archive_team",
        ("tm-1",),
        {"visibility": "org", "tenant_id": "t-1", "if_match": None},
    )


def test_archive_required_prints_the_archive_hint(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    class Refusing(FakeClient):
        def delete_agent(self, hub_id: str, **kwargs: Any) -> None:
            raise APIError("item is not archived", status_code=409, code="archive_required")

    monkeypatch.setattr(hub_history_cli, "_client", lambda _base: Refusing())
    assert _run(["agents", "delete", "--id", "ag-1", "--permanent"], "agent", "delete") == 1
    out = capsys.readouterr().out
    assert "archive_required" in out
    assert "archive it first" in out


def test_rollback_revision_must_be_positive() -> None:
    args = build_cli_parser().parse_args(["agents", "rollback", "ag-1", "0"])
    assert hub_history_cli._rollback(FakeClient(), "agent", "ag-1", "public", None, args) == 1


def test_refusal_prints_the_code_and_the_matching_hint(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    class Refusing(FakeClient):
        def rollback_agent(self, hub_id: str, **kwargs: Any) -> dict[str, Any]:
            raise APIError("stale", status_code=412, code="remote-revision-changed")

    monkeypatch.setattr(hub_history_cli, "_client", lambda _base: Refusing())
    args = build_cli_parser().parse_args(
        ["agents", "rollback", "ag-1", "1", "--if-match", '"held"']
    )
    assert hub_history_cli._rollback(Refusing(), "agent", "ag-1", "public", None, args) == 1
    out = capsys.readouterr().out
    assert "remote-revision-changed" in out
    assert "re-run `revisions`" in out
