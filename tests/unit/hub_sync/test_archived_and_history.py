"""Archived hub rows and history/archive capability surface in hub_sync.

The hub keeps archived rows readable by id with ``archived_at``; the check must
surface that as its own class (the remedy is restore, not a failed read) and the
push side must refuse an archived row (the server answers 409 item_archived).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from local_operator.hub_sync import check as chk
from local_operator.hub_sync.identity import LinkIdentity
from local_operator.hub_sync.provenance import make_record
from local_operator.hub_sync.skill_document import SkillDocument
from local_operator.hub_sync.skill_storage import ManagedSkillStorage

from .test_skill_document import manifest


def _linked_skill(tmp_path: Path):
    value = manifest(files=[{"path": "scripts/inert.py", "content": "print('x')\n"}])
    document = SkillDocument.from_json(value)
    identity = LinkIdentity(
        "skill", "immutable-local", "https://example.invalid/v1", "public", None, "remote"
    )
    baseline = replace(
        make_record("skill", identity.local_id, identity.hub_id, None, document.to_json(), "pull"),
        identity=identity,
        remote_revision='"revision-1"',
        lineage="clean",
        local_alias=document.name,
    )
    storage = ManagedSkillStorage(tmp_path / "profile")
    storage.apply(identity, document.name, document, baseline, expected_fingerprint=None)
    return identity, document, storage


def test_an_archived_remote_skill_is_unavailable_with_its_own_reason(tmp_path: Path) -> None:
    _identity, document, storage = _linked_skill(tmp_path)
    archived = {**document.to_json(), "archived_at": "2026-12-31T00:00:00Z"}

    class _Client:
        base_url = "https://example.invalid/v1"

        def get_skill(self, skill_id, **_kw):
            return archived

    (check,) = chk.check_hub_skills(
        config_dir=storage.config_dir, client_for_tenant=lambda _t: _Client()
    )
    assert check.verdict == "unavailable"
    assert check.reason == "archived"
    assert "archived" in check.detail
    # The recorded class is what push_eligibility reads to refuse the push.
    assert check.served_by is not None


def test_a_restored_skill_checks_normally_again(tmp_path: Path) -> None:
    _identity, document, storage = _linked_skill(tmp_path)

    class _Client:
        base_url = "https://example.invalid/v1"

        def get_skill(self, skill_id, **_kw):
            return document.to_json()

    (check,) = chk.check_hub_skills(
        config_dir=storage.config_dir, client_for_tenant=lambda _t: _Client()
    )
    assert check.verdict == "up-to-date"
    assert check.reason == ""


def test_desktop_features_advertise_revisions_and_archive_independently() -> None:
    from local_operator.server import features

    flags = features.static_feature_flags()
    assert flags["hub_revisions"] == 1
    assert flags["hub_archive"] == 1
    # Existing keys are never bumped by additive capabilities.
    assert flags["hub_links"] == 1
    assert flags["hub_skills"] == 1


def test_catalogue_archived_is_opt_in(tmp_path: Path) -> None:
    from local_operator.hub_org import catalogue as cat

    calls: list[tuple[str, Any]] = []

    class _C:
        def list_org_agents(self, tenant, *, page=1, per_page=20, **kw):
            calls.append(("agent", kw))
            return {"records": [], "total_pages": 1}

        def list_org_teams(self, tenant, **kw):
            calls.append(("team", kw))
            return []

        def list_org_skills(self, tenant, **kw):
            calls.append(("skill", kw))
            return []

    client = _C()
    cat.list_catalogue(client, "t1", config_dir=tmp_path)
    assert all(kw == {} for _kind, kw in calls)
    calls.clear()
    cat.list_catalogue(client, "t1", config_dir=tmp_path, archived=True)
    assert calls and all(kw == {"archived": True} for _kind, kw in calls)


def test_fake_hub_serves_archived_rows_only_on_the_opt_in_list() -> None:
    """The fake honours the server's archive contract: detail keeps archived_at,
    the default list excludes archived rows, and `?archived=true` returns them
    with the additive `archived: true` + history/archive sync_contract."""
    import httpx

    from .fake_hub import FakeHub

    hub = FakeHub(archived=True)
    detail = hub.handler(httpx.Request("GET", "https://hub.test/v1/skills/skill-1"))
    assert detail.status_code == 200
    assert detail.json()["result"]["archived_at"]

    active = hub.handler(httpx.Request("GET", "https://hub.test/v1/skills"))
    body = active.json()["result"]
    assert body["skills"] == [] and "archived" not in body
    assert body["sync_contract"] == {"revision_cas": 1, "skills": 1}

    archived = hub.handler(httpx.Request("GET", "https://hub.test/v1/skills?archived=true"))
    body = archived.json()["result"]
    assert body["archived"] is True
    assert len(body["skills"]) == 1 and body["skills"][0]["archived_at"]
    assert body["sync_contract"]["history"] == 1 and body["sync_contract"]["archive"] == 1


def test_an_archived_remote_agent_is_unavailable_with_its_own_reason(tmp_path: Path) -> None:
    from types import SimpleNamespace

    agent = SimpleNamespace(id="a1", name="agent-a", description="d", tags=["hub:h1"])

    class _Registry:
        config_dir = str(tmp_path / "profile")

        def list_agents(self):
            return [agent]

        def get_agent_system_prompt(self, _id):
            return "body"

    class _Client:
        base_url = "https://hub.test/v1"

        def get_agent(self, hub_id, **_kw):
            return {
                "instructions": "body",
                "description": "d",
                "revision": '"r1"',
                "sync_contract": {"revision_cas": 1},
                "archived_at": "2026-12-31T00:00:00Z",
            }

    (check,) = chk.check_hub_agents(_Registry(), client_for_tenant=lambda _t: _Client())
    assert check.verdict == "unavailable"
    assert check.reason == "archived"
    assert "archived" in check.detail


def test_an_archived_remote_team_is_unavailable_with_its_own_reason(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from local_operator.hub_sync import provenance as prov

    team = SimpleNamespace(
        id="tm-1",
        name="team-a",
        description="d",
        manager="m",
        members=[],
        instructions="i",
        project="",
    )
    fields = {"description": "d", "manager": "m", "members": [], "instructions": "i", "project": ""}
    prov.write_baseline(tmp_path, make_record("team", "tm-1", "h1", None, fields, "pull"))

    class _Registry:
        config_dir = tmp_path

        def list_teams(self):
            return [team]

        def get_team(self, _id):
            return team

    class _Client:
        base_url = "https://hub.test/v1"

        def get_team(self, team_id, **_kw):
            return {
                "id": "h1",
                "name": "team-a",
                "description": "d",
                "manager": "m",
                "members": [],
                "instructions": "i",
                "project": "",
                "tenant_id": "",
                "archived_at": "2026-12-31T00:00:00Z",
            }

    (check,) = chk.check_hub_teams(_Registry(), client_for_tenant=lambda _t: _Client())
    assert check.verdict == "unavailable"
    assert check.reason == "archived"
    assert "archived" in check.detail
