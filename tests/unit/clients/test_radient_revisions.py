"""Hub version history / rollback / archive client surface.

Pins the wire shape of the new routes (public and org paths, the If-Match
header, the rollback body, opt-in ``archived`` list queries) and that refusals
keep their machine-readable half (status/code/details) so the CLI and relay can
branch on ``archive_required`` / ``precondition_required`` /
``remote-revision-changed`` without parsing prose.
"""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest
import requests
from pydantic import SecretStr

from local_operator.clients._http import APIError
from local_operator.clients.radient import (
    IF_MATCH_HEADER,
    RadientClient,
    hub_item_path,
    if_match_headers,
    sync_contract_from,
)


@pytest.fixture
def base_url() -> str:
    return "https://api.test.radient.com"


@pytest.fixture
def radient_client(base_url: str) -> RadientClient:
    return RadientClient(api_key=SecretStr("test_api_key"), base_url=base_url)


def _envelope(result: Any, *, status: int = 200) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    response.json.return_value = {"msg": "ok", "result": result}
    return response


def _refusal(status: int, body: Dict[str, Any]) -> requests.exceptions.HTTPError:
    response = MagicMock()
    response.status_code = status
    response.content = json.dumps(body).encode()
    return requests.exceptions.HTTPError("refused", response=response)


REVISIONS = {
    "family": "agent",
    "item_id": "ag-1",
    "content_revision": 2,
    "revision": '"revision-v1-current"',
    "max_retained_revisions": 50,
    "revisions": [
        {
            "content_revision": 2,
            "revision": '"revision-v1-current"',
            "operation": "republish",
            "created_at": "2026-12-31T00:00:00Z",
            "current": True,
        },
        {
            "content_revision": 1,
            "revision": '"revision-v1-old"',
            "operation": "publish",
            "created_at": "2026-12-30T00:00:00Z",
            "current": False,
        },
    ],
    "sync_contract": {"revision_cas": 1, "history": 1, "archive": 1},
}


def test_list_agent_revisions_public_shape(radient_client: RadientClient, base_url: str) -> None:
    with patch("requests.get", return_value=_envelope(REVISIONS)) as mock_get:
        result = radient_client.list_agent_revisions("ag-1")

    assert result == REVISIONS
    args, kwargs = mock_get.call_args
    assert args[0] == f"{base_url}/agents/ag-1/revisions"
    assert "params" not in kwargs
    assert kwargs["allow_redirects"] is False
    assert kwargs["headers"]["Authorization"] == "Bearer test_api_key"


def test_list_agent_revisions_org_path_and_pagination(
    radient_client: RadientClient, base_url: str
) -> None:
    with patch("requests.get", return_value=_envelope(REVISIONS)) as mock_get:
        radient_client.list_agent_revisions(
            "ag-1", visibility="org", tenant_id="org-a", page=2, per_page=10
        )
    args, kwargs = mock_get.call_args
    assert args[0] == f"{base_url}/tenants/org-a/agents/ag-1/revisions"
    assert kwargs["params"] == {"page": 2, "per_page": 10}


def test_list_team_revisions_public_and_org(radient_client: RadientClient, base_url: str) -> None:
    with patch("requests.get", return_value=_envelope(REVISIONS)) as mock_get:
        radient_client.list_team_revisions("tm-1", visibility="public")
    assert mock_get.call_args.args[0] == f"{base_url}/teams/tm-1/revisions"

    with patch("requests.get", return_value=_envelope(REVISIONS)) as mock_get:
        radient_client.list_team_revisions("tm-1", visibility="org", tenant_id="org-a")
    assert mock_get.call_args.args[0] == f"{base_url}/tenants/org-a/teams/tm-1/revisions"

    # The team target rule: a lone tenant_id is the org spelling.
    with patch("requests.get", return_value=_envelope(REVISIONS)) as mock_get:
        radient_client.list_team_revisions("tm-1", tenant_id="org-a")
    assert mock_get.call_args.args[0] == f"{base_url}/tenants/org-a/teams/tm-1/revisions"


def test_list_skill_revisions_public_and_org(radient_client: RadientClient, base_url: str) -> None:
    with patch("requests.get", return_value=_envelope(REVISIONS)) as mock_get:
        radient_client.list_skill_revisions("skill-1")
    assert mock_get.call_args.args[0] == f"{base_url}/skills/skill-1/revisions"

    with patch("requests.get", return_value=_envelope(REVISIONS)) as mock_get:
        radient_client.list_skill_revisions("skill-1", visibility="org", tenant_id="org-a")
    assert mock_get.call_args.args[0] == f"{base_url}/tenants/org-a/skills/skill-1/revisions"


def test_get_agent_revision_reads_one_revision(
    radient_client: RadientClient, base_url: str
) -> None:
    detail = {**REVISIONS["revisions"][1], "document": {"name": "Coder"}, "sync_contract": {}}
    with patch("requests.get", return_value=_envelope(detail)) as mock_get:
        result = radient_client.get_agent_revision("ag-1", 1)
    assert result == detail
    assert mock_get.call_args.args[0] == f"{base_url}/agents/ag-1/revisions/1"


def test_rollback_agent_sends_content_revision_body_and_if_match_header(
    radient_client: RadientClient, base_url: str
) -> None:
    rolled = {
        "content_revision": 3,
        "revision": '"revision-v1-new"',
        "rolled_back_to": 1,
        "sync_contract": {"revision_cas": 1, "history": 1, "archive": 1},
    }
    with patch("requests.post", return_value=_envelope(rolled)) as mock_post:
        result = radient_client.rollback_agent(
            "ag-1", content_revision=1, if_match='"revision-v1-current"'
        )

    assert result == rolled
    args, kwargs = mock_post.call_args
    assert args[0] == f"{base_url}/agents/ag-1/rollback"
    assert kwargs["json"] == {"content_revision": 1}
    assert kwargs["headers"][IF_MATCH_HEADER] == '"revision-v1-current"'
    assert kwargs["allow_redirects"] is False


def test_rollback_omits_if_match_when_absent(
    radient_client: RadientClient,
) -> None:
    """No header at all: the server's 428 is the refusal, never an empty validator."""
    with patch("requests.post", return_value=_envelope({})) as mock_post:
        radient_client.rollback_agent("ag-1", content_revision=1)
    assert IF_MATCH_HEADER not in mock_post.call_args.kwargs["headers"]


def test_rollback_team_and_skill_paths(radient_client: RadientClient, base_url: str) -> None:
    with patch("requests.post", return_value=_envelope({})) as mock_post:
        radient_client.rollback_team(
            "tm-1", content_revision=2, visibility="org", tenant_id="org-a", if_match='"r"'
        )
    assert mock_post.call_args.args[0] == f"{base_url}/tenants/org-a/teams/tm-1/rollback"

    with patch("requests.post", return_value=_envelope({})) as mock_post:
        radient_client.rollback_skill("skill-1", content_revision=4, if_match='"r"')
    assert mock_post.call_args.args[0] == f"{base_url}/skills/skill-1/rollback"


def test_rollback_refuses_a_non_positive_revision_before_any_request(
    radient_client: RadientClient,
) -> None:
    with patch("requests.post") as mock_post:
        for bad in (0, -1, True, "1"):
            with pytest.raises(ValueError, match="content_revision"):
                radient_client.rollback_agent(
                    "ag-1", content_revision=bad  # type: ignore[arg-type]
                )
    mock_post.assert_not_called()


def test_archive_and_restore_post_with_optional_if_match(
    radient_client: RadientClient, base_url: str
) -> None:
    detail = {"id": "ag-1", "archived_at": "2026-12-31T00:00:00Z", "revision": '"r2"'}
    with patch("requests.post", return_value=_envelope(detail)) as mock_post:
        result = radient_client.archive_agent("ag-1", if_match='"r2"')
    assert result == detail
    args, kwargs = mock_post.call_args
    assert args[0] == f"{base_url}/agents/ag-1/archive"
    assert "json" not in kwargs
    assert kwargs["headers"][IF_MATCH_HEADER] == '"r2"'

    with patch("requests.post", return_value=_envelope(detail)) as mock_post:
        radient_client.restore_agent("ag-1")
    assert mock_post.call_args.args[0] == f"{base_url}/agents/ag-1/restore"
    assert IF_MATCH_HEADER not in mock_post.call_args.kwargs["headers"]

    with patch("requests.post", return_value=_envelope(detail)) as mock_post:
        radient_client.archive_team("tm-1", visibility="org", tenant_id="org-a")
    assert mock_post.call_args.args[0] == f"{base_url}/tenants/org-a/teams/tm-1/archive"

    with patch("requests.post", return_value=_envelope(detail)) as mock_post:
        radient_client.restore_skill("skill-1")
    assert mock_post.call_args.args[0] == f"{base_url}/skills/skill-1/restore"


def test_unified_delete_paths(radient_client: RadientClient, base_url: str) -> None:
    ok = MagicMock()
    ok.status_code = 204
    with patch("requests.delete", return_value=ok) as mock_delete:
        radient_client.delete_agent("ag-1")
    assert mock_delete.call_args.args[0] == f"{base_url}/agents/ag-1"

    with patch("requests.delete", return_value=ok) as mock_delete:
        radient_client.delete_agent("ag-1", visibility="org", tenant_id="org-a")
    assert mock_delete.call_args.args[0] == f"{base_url}/tenants/org-a/agents/ag-1"

    with patch("requests.delete", return_value=ok) as mock_delete:
        radient_client.delete_team("tm-1", visibility="public")
    assert mock_delete.call_args.args[0] == f"{base_url}/teams/tm-1"

    with patch("requests.delete", return_value=ok) as mock_delete:
        radient_client.delete_team("tm-1", visibility="org", tenant_id="org-a")
    assert mock_delete.call_args.args[0] == f"{base_url}/tenants/org-a/teams/tm-1"

    with patch("requests.delete", return_value=ok) as mock_delete:
        radient_client.delete_skill("skill-1")
    assert mock_delete.call_args.args[0] == f"{base_url}/skills/skill-1"

    with patch("requests.delete", return_value=ok) as mock_delete:
        radient_client.delete_skill("skill-1", visibility="org", tenant_id="org-a")
    assert mock_delete.call_args.args[0] == f"{base_url}/tenants/org-a/skills/skill-1"


def test_delete_surfaces_archive_required_with_code_and_details(
    radient_client: RadientClient,
) -> None:
    refusal = _refusal(
        409,
        {
            "error": "archive the item before deleting it",
            "code": "archive_required",
            "details": {"item_id": "ag-1"},
        },
    )
    with patch("requests.delete", side_effect=refusal):
        with pytest.raises(APIError) as exc_info:
            radient_client.delete_agent("ag-1")

    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "archive_required"
    assert exc_info.value.details == {"item_id": "ag-1"}
    assert str(exc_info.value) == "archive the item before deleting it"


def test_rollback_surfaces_precondition_and_revision_codes(
    radient_client: RadientClient,
) -> None:
    with patch(
        "requests.post",
        side_effect=_refusal(
            428, {"error": "If-Match is required", "code": "precondition_required"}
        ),
    ):
        with pytest.raises(APIError) as exc_info:
            radient_client.rollback_agent("ag-1", content_revision=1)
    assert exc_info.value.status_code == 428
    assert exc_info.value.code == "precondition_required"

    with patch(
        "requests.post",
        side_effect=_refusal(
            412,
            {"error": "revision changed", "code": "remote-revision-changed", "details": {}},
        ),
    ):
        with pytest.raises(APIError) as exc_info:
            radient_client.rollback_agent("ag-1", content_revision=1, if_match='"old"')
    assert exc_info.value.status_code == 412
    assert exc_info.value.code == "remote-revision-changed"


def test_archive_surfaces_item_archived_conflict(radient_client: RadientClient) -> None:
    with patch(
        "requests.post",
        side_effect=_refusal(409, {"error": "item is archived", "code": "item_archived"}),
    ):
        with pytest.raises(APIError) as exc_info:
            radient_client.restore_agent("ag-1")
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "item_archived"


# --- opt-in archived list queries ------------------------------------------------


def test_list_org_agents_archived_is_opt_in(radient_client: RadientClient, base_url: str) -> None:
    with patch("requests.get", return_value=_envelope({"records": []})) as mock_get:
        radient_client.list_org_agents("org-a")
    assert "archived" not in mock_get.call_args.kwargs["params"]

    with patch("requests.get", return_value=_envelope({"records": [], "archived": True})):
        mock_get.reset_mock()
    with patch("requests.get", return_value=_envelope({"records": []})) as mock_get:
        radient_client.list_org_agents("org-a", archived=True)
    assert mock_get.call_args.kwargs["params"]["archived"] == "true"


def test_org_team_skill_and_public_team_lists_accept_archived(
    radient_client: RadientClient, base_url: str
) -> None:
    with patch("requests.get", return_value=_envelope({"teams": []})) as mock_get:
        radient_client.list_org_teams("org-a")
    assert "params" not in mock_get.call_args.kwargs
    with patch("requests.get", return_value=_envelope({"teams": []})) as mock_get:
        radient_client.list_org_teams("org-a", archived=True)
    assert mock_get.call_args.kwargs["params"] == {"archived": "true"}

    with patch("requests.get", return_value=_envelope({"skills": []})) as mock_get:
        radient_client.list_org_skills("org-a")
    assert "params" not in mock_get.call_args.kwargs
    with patch("requests.get", return_value=_envelope({"skills": []})) as mock_get:
        radient_client.list_org_skills("org-a", archived=True)
    assert mock_get.call_args.kwargs["params"] == {"archived": "true"}

    with patch("requests.get", return_value=_envelope({"records": []})) as mock_get:
        radient_client.list_public_teams(page=2, per_page=5)
    assert mock_get.call_args.kwargs["params"] == {"page": 2, "per_page": 5}
    with patch("requests.get", return_value=_envelope({"records": []})) as mock_get:
        radient_client.list_public_teams(archived=True)
    assert mock_get.call_args.kwargs["params"]["archived"] == "true"


# --- capability reading and helpers ----------------------------------------------


def test_probe_hub_capabilities_reads_sync_contract_for_each_family(
    radient_client: RadientClient, base_url: str
) -> None:
    contract = {"revision_cas": 1, "skills": 1, "history": 1, "archive": 1}
    for family, stem in (("skill", "skills"), ("agent", "agents"), ("team", "teams")):
        payload = {"records": [], "sync_contract": contract}
        if family == "skill":
            payload = {"skills": [], "sync_contract": contract}
        with patch("requests.get", return_value=_envelope(payload)) as mock_get:
            observed = radient_client.probe_hub_capabilities(family)
        assert observed == contract
        assert mock_get.call_args.args[0] == f"{base_url}/{stem}"
        assert mock_get.call_args.kwargs["params"] == {"per_page": 1}


def test_probe_skill_capabilities_delegates_to_the_hub_probe(
    radient_client: RadientClient, base_url: str
) -> None:
    with patch(
        "requests.get", return_value=_envelope({"skills": [], "sync_contract": {"skills": 1}})
    ) as mock_get:
        assert radient_client.probe_skill_capabilities() == {"skills": 1}
    assert mock_get.call_args.args[0] == f"{base_url}/skills"
    with pytest.raises(ValueError, match="unknown hub family"):
        radient_client.probe_hub_capabilities("model")


def test_helpers_are_total_and_refuse_malformed_inputs() -> None:
    assert if_match_headers(None) == {}
    assert if_match_headers("  ") == {}
    assert if_match_headers(' "r1" ') == {IF_MATCH_HEADER: '"r1"'}
    assert sync_contract_from(None) == {}
    assert sync_contract_from({"sync_contract": {"history": 1}}) == {"history": 1}
    assert sync_contract_from({"sync_contract": "nope"}) == {}
    with pytest.raises(ValueError):
        hub_item_path("agent", "../x")
    with pytest.raises(ValueError, match="tenant_id"):
        hub_item_path("agent", "ag-1", visibility="org")
    with pytest.raises(ValueError, match="unknown hub family"):
        hub_item_path("model", "m-1")
    # Team history/archive/delete default to the public hub when no target is given.
    assert hub_item_path("team", "tm-1") == "/teams/tm-1"
    assert hub_item_path("team", "tm-1", tenant_id="t-1") == "/tenants/t-1/teams/tm-1"


def test_hub_history_requests_carry_a_timeout(radient_client: RadientClient) -> None:
    with patch("requests.post", return_value=_envelope({})) as mock_post:
        radient_client.archive_agent("ag-1")
    assert mock_post.call_args.kwargs["timeout"] == 30
    with patch("requests.delete", return_value=MagicMock(status_code=204)) as mock_delete:
        radient_client.delete_agent("ag-1")
    assert mock_delete.call_args.kwargs["timeout"] == 30
