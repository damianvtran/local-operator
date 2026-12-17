"""Hub roster additions re-bind bound sessions (move_team "Hub roster additions").

Operator decision a-02ff (2026-12-10): "Any active subscription counts". A hub
update that ADDS a role to a linked team, applied from a link whose
subscription is active (at apply time and now), is consent to the roster
addition: every session bound to the team re-derives once, with one notice and
a ``source=hub`` journal row, instead of refusing until a manual ``/team``.

Every fixture goes through the real write path: the team is linked with a
confirmed identity (``record_team_pull`` with an origin), the hub update is a
real ``hub_sync.service.apply_items`` merge against a fake hub, and the
subscription is switched with the real ``policies.update_policy``.
"""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

from local_operator import cli
from local_operator.agent_shell import AGENT_SHELL_ENV
from local_operator.agents import AgentRegistry
from local_operator.config import ConfigManager
from local_operator.hub_sync import apply_origin
from local_operator.hub_sync import provenance as prov
from local_operator.hub_sync import service as svc
from local_operator.hub_sync.identity import link_origin
from local_operator.hub_sync.policies import read_policy, update_policy
from local_operator.network import move_team
from local_operator.network.move_team import LOCAL_BINDING_NAME, TeamIdentityRefused
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from tests.unit.network.test_local_binding_rederivation import (
    TEAM,
    _binding,
    _bound,
    _journal,
    _notices,
    _reopen,
    _restore,
    _tags,
)
from tests.unit.network.test_move_parity import (
    SID,
    _role,
    _session_with_stored_attachment,
)

SOURCE = "https://api.radienthq.com/v1"
TENANT = "5b72d9f4-8ce7-4821-ac8a-f92c365ed5b3"
OTHER_TENANT = "0c6f1a2e-3b4d-4e5f-8a9b-1c2d3e4f5a6b"
HUB_ID = "ht1"
REMEDY = f"run /team {TEAM} in this session"


class Hub:
    """Serves one team document the way the hub client's ``get_team`` does."""

    base_url = SOURCE

    def __init__(self, doc: dict[str, Any]) -> None:
        self.doc = doc
        self.revision = '"rev-2"'

    def get_team(self, team_id: str, **_kw: Any) -> dict[str, Any]:
        assert team_id == HUB_ID
        return {**self.doc, "revision": self.revision}


def _link(root: Path, *, tenant: str = TENANT) -> Hub:
    """Link the bound team to hub document ``ht1`` with a confirmed identity."""
    team = TeamRegistry(root).get_team_by_name(TEAM)
    assert team is not None
    doc = {
        "id": HUB_ID,
        "tenant_id": tenant,
        "name": team.name,
        "description": team.description,
        "manager": team.manager,
        "members": [{"role": m.role, "kind": m.kind, "count": m.count} for m in team.members],
        "instructions": team.instructions,
        "project": team.project,
        "version": "1.0.0",
    }
    record = prov.record_team_pull(
        root, team, doc, tenant_id=tenant, origin=link_origin(SOURCE, "org", tenant)
    )
    assert record is not None and record.identity is not None
    return Hub(doc)


def _relink(root: Path) -> None:
    """Unlink, then link the team to ANOTHER organization's document.

    ``write_baseline`` refuses to rewrite a confirmed identity in place, so a
    changed link is an unlink followed by a fresh pull's record."""
    prov.baseline_path(root, "team", _team_id(root)).unlink()
    _link(root, tenant=OTHER_TENANT)


def _hub_update(
    root: Path,
    hub: Hub,
    *,
    add: tuple[dict[str, Any], ...] = (),
    manager: str | None = None,
    trigger: str | None = apply_origin.RUNNER,
    authorized_by: str | None = None,
) -> None:
    """Publish a change on the hub and apply it through the real merge path."""
    hub.doc = {
        **hub.doc,
        "members": [*hub.doc["members"], *add],
        **({"manager": manager} if manager else {}),
    }
    cm = ConfigManager(root)
    ctx = svc.HubSyncContext(
        config_dir=root,
        config_manager=cm,
        client_for_tenant=lambda _t: hub,
        agent_registry=AgentRegistry(root),
        team_registry=TeamRegistry(root),
    )
    scope = (
        apply_origin.applying_as(trigger, authorized_by) if trigger is not None else nullcontext()
    )
    with scope:
        report = svc.apply_items(ctx, kind="team", allow_llm=False)
    (item,) = report.reports
    assert item.applied, item


def _agent(name: str) -> dict[str, Any]:
    return {"role": name, "kind": "agent", "count": 1}


def _translator(root: Path, tags: list[str] | None = None) -> None:
    agents = AgentRegistry(root)
    _role(agents, "translator", "Translate.")
    _tags(agents, "translator", tags or ["role", "tools:read"])


def _set_subscribe(root: Path, subscribe: bool) -> None:
    record = prov.read_baseline(root, "team", _team_id(root))
    assert record is not None and record.identity is not None
    cm = ConfigManager(root)
    current = read_policy(cm.get_config().values, record.identity)
    update_policy(cm, record.identity, expected_revision=current.revision, subscribe=subscribe)


def _team_id(root: Path) -> str:
    team = TeamRegistry(root).get_team_by_name(TEAM)
    assert team is not None
    return team.id


def _hub_records(root: Path) -> list[Path]:
    return [
        path
        for path in sorted((root / "profile-transactions").glob("edit-*.json"))
        if '"source"' in path.read_text()
    ]


def _refuses(root: Path, directory: Path, *needles: str) -> str:
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    rows = len(_journal(directory))
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(root, directory)
    text = str(refused.value)
    assert REMEDY in text, text
    for needle in needles:
        assert needle in text, text
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert len(_journal(directory)) == rows
    return text


# ---------------------------------------------------------------------------
# (a) an actively subscribed hub add-role re-derives once, journaled source=hub
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_subscribed_hub_roster_addition_rederives_once_with_source_hub(
    tmp_path: Path,
) -> None:
    """The 2026-12-05 shape (a merge-pull added a role), now with the journal.

    Negative control (run when written): with ``_hub_team_edges`` returning
    ``[]`` the reopen refuses ("roles added to the roster: translator") and
    this test fails on its first assertion."""
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path)
    _hub_update(tmp_path, hub, add=(_agent("translator"),))

    (record_path,) = _hub_records(tmp_path)
    record = json.loads(record_path.read_text())
    assert record["source"]["trigger"] == "runner"
    assert record["source"]["subscribed"] is True
    assert record["source"]["remote_revision"] == '"rev-2"'
    assert set(record["source"]["added_role_digests"]) == {"translator"}
    assert "translator" in [m["role"] for m in record["after_image"]["members"]]

    reopened = await _reopen(tmp_path)
    try:
        assert reopened.active_team_name == TEAM, reopened.attachment_restore_notice
        assert not reopened.attachment_restore_notice
        await reopened.async_init()
    finally:
        await reopened.dispose()

    (row,) = _journal(directory)
    assert row["source"] == "hub"
    (source,) = row["hub"]
    assert source["edit"] == record_path.stem
    assert source["link_id"] == record["source"]["link_id"]
    assert source["remote_revision"] == '"rev-2"'
    assert source["trigger"] == "runner"
    link = record["source"]["link_id"][:12]
    assert row["reason"] == (
        f"local definition changed (hub roster change source=hub (link {link}, "
        'revision "rev-2"))'
    )
    assert move_team._CHECK_HUB in row["verified"]
    assert move_team._CHECK_APPROVED not in row["verified"]
    added = [c for c in row["changes"] if c.get("ceiling") == "added"]
    assert [c["name"] for c in added] == ["translator"]
    assert _binding(directory)["delegation"]["roles"]["translator"]["pins"] == ["read"]

    (notice,) = _notices(directory)
    assert "added translator" in notice
    assert (
        "Roster widened by an update from an actively subscribed hub link "
        f'(source=hub (link {link}, revision "rev-2")).'
    ) in notice
    assert "operator approval" not in notice
    checked = notice.split("Checked and not widened: ", 1)[1]
    assert f"unchanged since hub apply (link {link})" in checked
    assert "approval" not in checked and "hub link" not in checked, notice

    # Second open: the binding now matches, so no second row or notice.
    again = await _reopen(tmp_path)
    try:
        assert again.active_team_name == TEAM and not again.attachment_restore_notice
        await again.async_init()
    finally:
        await again.dispose()
    assert len(_journal(directory)) == 1
    assert len(_notices(directory)) == 1


@pytest.mark.parametrize(
    ("trigger", "authorized_by"),
    [
        (apply_origin.DESKTOP_HUB, None),
        (apply_origin.CLI, None),
        (apply_origin.ORG_PULL, f"auto-policy:hub_pull:{TENANT}"),
        (apply_origin.ORG_PULL, "ask:a-02ff"),
    ],
)
def test_operator_surfaces_and_authorized_org_pulls_count(
    tmp_path: Path, trigger: str, authorized_by: str | None
) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path)
    _hub_update(
        tmp_path, hub, add=(_agent("translator"),), trigger=trigger, authorized_by=authorized_by
    )
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    assert authority.rederived["hub"][0]["trigger"] == trigger
    assert authority.rederived["hub"][0]["authorized_by"] == authorized_by


def test_a_default_on_subscription_counts(tmp_path: Path) -> None:
    """No ``hub`` key in config.yml at all (this Mac's shape): the default-on
    creation policy is an active subscription (a-02ff: "any")."""
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    assert "hub" not in (ConfigManager(tmp_path).get_config().values or {})
    _translator(tmp_path)
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    assert _restore(tmp_path, directory).rederived is not None


def test_a_hub_count_increase_rederives(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    hub.doc = {
        **hub.doc,
        "members": [
            {**m, "count": 2} if m["role"] == "designer" else m for m in hub.doc["members"]
        ],
    }
    _hub_update(tmp_path, hub)
    assert _restore(tmp_path, directory).rederived is not None


# ---------------------------------------------------------------------------
# (b) every unconsented shape refuses with the /team remedy
# ---------------------------------------------------------------------------


def test_an_unsubscribed_link_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _set_subscribe(tmp_path, False)
    _translator(tmp_path)
    _hub_update(tmp_path, hub, add=(_agent("translator"),), trigger=apply_origin.CLI)
    _refuses(
        tmp_path,
        directory,
        "roles added to the roster: translator",
        "was applied from a link that was not subscribed",
    )


def test_a_subscription_revoked_since_the_apply_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path)
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    _set_subscribe(tmp_path, False)
    _refuses(tmp_path, directory, "subscription is no longer active")
    # Re-subscribing restores the consent (both ends active again).
    _set_subscribe(tmp_path, True)
    assert _restore(tmp_path, directory).rederived is not None


def test_a_link_that_changed_since_the_apply_refuses(tmp_path: Path) -> None:
    """Link mismatch: the team now follows another organization's document."""
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path)
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    _relink(tmp_path)
    _refuses(tmp_path, directory, "came from a different hub link than the team's current one")


def test_an_unlinked_team_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path)
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    prov.baseline_path(tmp_path, "team", _team_id(tmp_path)).unlink()
    _refuses(tmp_path, directory, "came from a hub link the team no longer has")


def test_an_unattributed_edit_after_the_hub_update_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    agents = AgentRegistry(tmp_path)
    _translator(tmp_path)
    _role(agents, "auditor", "Audit.")
    _tags(agents, "auditor", ["role", "tools:read"])
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    registry = TeamRegistry(tmp_path)
    team = registry.get_team_by_name(TEAM)
    assert team is not None
    registry.update_team(
        team.id, TeamEditFields(members=[*team.members, TeamMember(role="auditor")])
    )
    _refuses(
        tmp_path,
        directory,
        "roles added to the roster: auditor, translator",
        "the roster changed after hub update",
    )


def test_an_unattributed_edit_before_the_hub_update_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    agents = AgentRegistry(tmp_path)
    _translator(tmp_path)
    _role(agents, "auditor", "Audit.")
    _tags(agents, "auditor", ["role", "tools:read"])
    registry = TeamRegistry(tmp_path)
    team = registry.get_team_by_name(TEAM)
    assert team is not None
    registry.update_team(
        team.id, TeamEditFields(members=[*team.members, TeamMember(role="auditor")])
    )
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    _refuses(
        tmp_path,
        directory,
        "roles added to the roster",
        "no recorded hub update or approval starts at the bound roster",
    )


@pytest.mark.parametrize(
    ("tags", "named"),
    [
        (["role", "tools:read,browser"], "pins tools no recorded role has: browser"),
        (["role"], "from a hub update has unrestricted tools"),
        (["role", "tools:read", "delegate:yes"], "from a hub update may delegate"),
        (["role", "tools:read", "class:proactive"], "its class is proactive"),
    ],
)
def test_a_hub_added_role_above_the_floor_or_beyond_the_record_refuses(
    tmp_path: Path, tags: list[str], named: str
) -> None:
    """Stricter than an approved proposal: the bound roster here has
    UNRESTRICTED members, which #4983 reads as "any pin is within the record";
    a hub-added role must still be pinned within the recorded pins."""
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path, tags)
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    _refuses(tmp_path, directory, named)


@pytest.mark.parametrize("lead_has_bash", [False, True])
def test_a_hub_added_shell_requires_unconfined_bash_in_the_record(
    tmp_path: Path, lead_has_bash: bool
) -> None:
    agents = AgentRegistry(tmp_path)
    for name in ("lead", "scout", "reviewer", "helper"):
        _role(agents, name, f"{name} brief.")
    _tags(agents, "lead", ["role", "tools:read,todo" + (",bash" if lead_has_bash else "")])
    _tags(agents, "scout", ["role", "tools:read,bash"])
    _tags(agents, "reviewer", ["role", "tools:read,grep"])
    _tags(agents, "helper", ["role", "tools:read,bash"])
    team = TeamRegistry(tmp_path).create_team(
        TeamEditFields(
            name=TEAM,
            manager="lead",
            members=[TeamMember(role="scout"), TeamMember(role="reviewer")],
        )
    )
    session, _ = _session_with_stored_attachment(tmp_path, scoped_profiles=True)
    session.attach_team(team)
    directory = tmp_path / "sessions" / SID
    scout = _binding(directory)["delegation"]["roles"]["scout"]
    assert scout["readonly_shell"] is True and "bash" in scout["pins"]

    _hub_update(tmp_path, _link(tmp_path), add=(_agent("helper"),))
    if not lead_has_bash:
        _refuses(tmp_path, directory, "added role 'helper' pins tools no recorded role has: bash")
    else:
        authority = _restore(tmp_path, directory)
        assert authority.roles["helper"][0]["readonly_shell"] is False
        assert authority.rederived is not None


@pytest.mark.parametrize(
    "malformed", [{}, {"readonly_shell": "false"}, {"readonly_shell": False, "digest": "invalid"}]
)
@pytest.mark.parametrize("from_hub", [False, True])
def test_invalid_removed_role_ceiling_cannot_vouch_for_bash(
    malformed: dict[str, str | bool], from_hub: bool
) -> None:
    valid = {
        "kind": "role",
        "digest": "a" * 64,
        "readonly_shell": False,
        "unrestricted_tools": False,
        "may_delegate": False,
    }
    recorded = [
        {**valid, "id": "lead", "name": "lead", "pins": ["read", "todo"]},
        {**valid, "id": "removed", "name": "removed", "pins": ["read", "bash"]},
    ]
    added = {**valid, "id": "helper", "name": "helper", "pins": ["read", "bash"]}
    assert move_team._added_role_beyond_record(added, recorded, from_hub=from_hub) is None
    recorded[1].pop("readonly_shell")
    recorded[1].update(malformed)
    assert "no recorded role has: bash" in (
        move_team._added_role_beyond_record(added, recorded, from_hub=from_hub) or ""
    )


def test_hub_added_role_pin_edit_inside_the_ceiling_still_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    _translator(tmp_path)
    _hub_update(tmp_path, _link(tmp_path), add=(_agent("translator"),))
    (record_path,) = _hub_records(tmp_path)
    source = json.loads(record_path.read_text())["source"]
    # grep is already recorded by reviewer. This refusal must come from the
    # apply-time definition proof, not from the union ceiling.
    _tags(AgentRegistry(tmp_path), "translator", ["role", "tools:read,grep"])
    link = source["link_id"][:12]
    text = _refuses(
        tmp_path,
        directory,
        f"added role 'translator' changed after the hub update (link {link}, revision \"rev-2\")",
    )
    assert "operator approved" not in text and "pins tools no recorded role has" not in text


def test_hub_added_role_adoption_uses_content_not_role_file_timestamps(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    _translator(tmp_path)
    _hub_update(tmp_path, _link(tmp_path), add=(_agent("translator"),))
    row = AgentRegistry(tmp_path).get_agent_by_name("translator")
    assert row is not None
    (tmp_path / "agents" / row.id / "agent.yml").touch()
    assert _restore(tmp_path, directory).rederived is not None


def test_role_installed_after_hub_apply_has_no_definition_proof(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    _hub_update(tmp_path, _link(tmp_path), add=(_agent("translator"),))
    _translator(tmp_path)
    _refuses(tmp_path, directory, "has no definition recorded by the hub update")


@pytest.mark.parametrize("agent_shell", [False, True])
def test_real_teams_sync_records_the_shell_and_only_operator_cli_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    agent_shell: bool,
) -> None:
    _, directory = _bound(tmp_path)
    _translator(tmp_path)
    hub = _link(tmp_path)
    hub.doc["members"].append(_agent("translator"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv(AGENT_SHELL_ENV, "1" if agent_shell else "0")
    monkeypatch.setattr(sys, "argv", ["lop", "teams", "sync", "--name", TEAM])
    monkeypatch.setattr(svc, "build_clients_sync", lambda _manager: ((lambda _tenant: hub), "ok"))

    assert cli.main() == 0
    assert "updated from the hub" in capsys.readouterr().out
    (path,) = _hub_records(tmp_path)
    source = json.loads(path.read_text())["source"]
    assert source["subscribed"] is True
    assert source["trigger"] == ("cli-agent" if agent_shell else "cli")
    if agent_shell:
        _refuses(
            tmp_path, directory, "was applied by cli-agent, not the subscription or the operator"
        )
    else:
        assert _restore(tmp_path, directory).rederived is not None


def test_a_pruned_hub_record_is_a_gap_and_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path)
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    (record,) = _hub_records(tmp_path)
    record.unlink()
    _refuses(tmp_path, directory, "roles added to the roster: translator")


def test_a_hub_edit_without_a_source_record_refuses_no_backfill(tmp_path: Path) -> None:
    """(d) The 2026-12-05 software-development +copy-reviewer shape: a hub merge
    journaled before ``source`` existed. Nothing is inferred from timestamps."""
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path)
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    (path,) = _hub_records(tmp_path)
    record = json.loads(path.read_text())
    del record["source"], record["after_image"]
    path.write_text(json.dumps(record))
    text = _refuses(tmp_path, directory, "roles added to the roster: translator")
    assert "hub update" not in text, text


def test_a_tampered_after_image_is_not_an_edge(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path)
    _hub_update(tmp_path, hub, add=(_agent("translator"),))
    (path,) = _hub_records(tmp_path)
    record = json.loads(path.read_text())
    record["after_image"]["description"] = "not what was committed"
    path.write_text(json.dumps(record))
    _refuses(tmp_path, directory, "roles added to the roster: translator")


def test_a_hub_manager_change_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _role(AgentRegistry(tmp_path), "boss", "Boss.")
    _hub_update(tmp_path, hub, manager="boss")
    _refuses(tmp_path, directory, "different manager role")


def test_a_hub_added_nested_team_refuses(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    agents = AgentRegistry(tmp_path)
    for name in ("sub-lead", "sub-worker"):
        _role(agents, name, f"{name} brief.")
    TeamRegistry(tmp_path).create_team(
        TeamEditFields(name="sub", manager="sub-lead", members=[TeamMember(role="sub-worker")])
    )
    _hub_update(tmp_path, hub, add=({"role": "sub", "kind": "team", "count": 1},))
    _refuses(tmp_path, directory, "added nested team 'sub'")


@pytest.mark.parametrize(
    ("trigger", "authorized_by"),
    [
        # An agent's org pull granted only on "the owner's words".
        (apply_origin.ORG_PULL, f"owner-prompt:{SID}@1"),
        (apply_origin.ORG_PULL, f"local-agent:{SID}@1"),
        (apply_origin.ORG_PULL, None),
        (apply_origin.ORG_PULL, "ask:"),
        # Any caller that never named itself.
        (None, None),
    ],
)
def test_an_unauthorized_or_unattributed_apply_refuses(
    tmp_path: Path, trigger: str | None, authorized_by: str | None
) -> None:
    _, directory = _bound(tmp_path)
    hub = _link(tmp_path)
    _translator(tmp_path)
    _hub_update(
        tmp_path, hub, add=(_agent("translator"),), trigger=trigger, authorized_by=authorized_by
    )
    _refuses(tmp_path, directory, "not the subscription or the operator")


# ---------------------------------------------------------------------------
# Journal shape and cache invalidation
# ---------------------------------------------------------------------------


def test_only_the_named_teams_update_is_attributed(tmp_path: Path) -> None:
    """``edit_source`` names its team: any other team write in the block keeps
    the plain journal, and the plain journal is byte-for-byte unchanged."""
    from local_operator.definition_transaction import edit_source

    registry = TeamRegistry(tmp_path)
    _role(AgentRegistry(tmp_path), "lead", "Lead.")
    team = registry.create_team(TeamEditFields(name="other", manager="lead"))
    with edit_source({"kind": "hub", "team_id": "some-other-team"}):
        registry.update_team(team.id, TeamEditFields(description="edited"))
    records = [
        json.loads(path.read_text())
        for path in sorted((tmp_path / "profile-transactions").glob("edit-*.json"))
    ]
    assert records and all(
        set(r) == {"schema", "state", "before", "before_image", "after"} for r in records
    )


def test_the_roster_generation_watches_the_subscription_and_link(tmp_path: Path) -> None:
    _, directory = _bound(tmp_path)
    _link(tmp_path)
    binding = _binding(directory)
    before = move_team.local_roster_generation(tmp_path, binding)
    _set_subscribe(tmp_path, False)
    after_policy = move_team.local_roster_generation(tmp_path, binding)
    assert after_policy != before
    _relink(tmp_path)
    assert move_team.local_roster_generation(tmp_path, binding) != after_policy
