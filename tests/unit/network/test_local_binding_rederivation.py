"""Local re-derivation of a drifted team binding (move_team "Local re-derivation").

Regression for sessions that refused to restore ("This session's team or
profile could not be restored") once a role's PROSE was rewritten, or a roster
slot removed, after the session was bound: a census of one Mac found 45 such
sessions refused on "role definition 'manager' differs from the recorded one"
and one on "team definition 'marketing' does not match" (a removed slot).

The fixtures build the same binding SHAPES with the code's own APIs: bind a
synthetic team locally, then edit a role's prose, drop a roster slot, or widen
something, and restore.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from local_operator.agents import AgentEditFields, AgentRegistry
from local_operator.network import move_team
from local_operator.network.move_team import (
    KEY,
    LOCAL_BINDING_NAME,
    REDERIVATION_JOURNAL_NAME,
    TeamIdentityRefused,
)
from local_operator.profile_scope import scope_agent_registry
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from tests.unit.network.test_move_parity import (
    SID,
    _role,
    _session_with_stored_attachment,
)

TEAM = "drift-team"


def _tags(agents: AgentRegistry, name: str, tags: list[str]) -> None:
    row = agents.get_agent_by_name(name)
    assert row is not None
    agents.update_agent(row.id, AgentEditFields.model_validate({"tags": tags}))


def _hosting(root: Path, name: str, hosting: str) -> None:
    agents = AgentRegistry(root)
    row = agents.get_agent_by_name(name)
    assert row is not None
    agents.update_agent(row.id, AgentEditFields.model_validate({"hosting": hosting}))


def _prose(agents: AgentRegistry, name: str, text: str) -> None:
    row = agents.get_agent_by_name(name)
    assert row is not None
    agents.set_agent_system_prompt(row.id, text)


def _bound(root: Path, *, extra: tuple[str, ...] = ("qa-tester",)) -> tuple[Any, Path]:
    """Bind ``TEAM`` explicitly in session ``SID`` and close it (stored only).

    Shape of the real refused bindings: a pinned delegating manager, a pinned
    reviewer, unrestricted members, flat roster.
    """
    agents = AgentRegistry(root)
    for name in ("lead", "reviewer", "designer", *extra):
        _role(agents, name, f"Original {name} brief.")
    _tags(agents, "lead", ["role", "tools:read,bash,todo", "delegate:yes"])
    _tags(agents, "reviewer", ["role", "tools:read,grep"])
    team = TeamRegistry(root).create_team(
        TeamEditFields(
            name=TEAM,
            manager="lead",
            members=[TeamMember(role=name) for name in ("reviewer", "designer", *extra)],
        )
    )
    session, _ = _session_with_stored_attachment(root, scoped_profiles=True)
    session.attach_team(team)
    directory = root / "sessions" / SID
    assert json.loads((directory / LOCAL_BINDING_NAME).read_text())[KEY]["explicit_local"]
    return team, directory


def _restore(root: Path, directory: Path) -> move_team.TeamAuthority:
    team = TeamRegistry(root).get_team_by_name(TEAM)
    assert team is not None
    agents = scope_agent_registry(AgentRegistry(root), directory)
    return move_team.bind_runtime_authority(
        directory, team, TeamRegistry(root), agents, restoring=True
    )


def _journal(directory: Path) -> list[dict[str, Any]]:
    path = directory / REDERIVATION_JOURNAL_NAME
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _binding(directory: Path) -> dict[str, Any]:
    return json.loads((directory / LOCAL_BINDING_NAME).read_text())[KEY]


async def _reopen(root: Path) -> Any:
    session, _ = _session_with_stored_attachment(root, team=TEAM, scoped_profiles=True)
    return session


@pytest.mark.asyncio
async def test_prose_only_manager_drift_restores_once_with_journal_and_notice(
    tmp_path: Path,
) -> None:
    """The 42-session census shape: the manager's prose rewritten, nothing else.

    Negative control (run when written): with ``_rederivation_widening``
    forced to refuse, the reopen leaves ``active_team_name`` empty and this
    test fails on its first assertion."""
    _, directory = _bound(tmp_path)
    before = _binding(directory)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")

    reopened = await _reopen(tmp_path)
    try:
        assert reopened.active_team_name == TEAM, reopened.attachment_restore_notice
        assert not reopened.attachment_restore_notice
        info = reopened.attachment_restore_info
        assert info.startswith(f"team '{TEAM}' now uses its current local definition"), info
        assert "instructions changed for lead" in info and REDERIVATION_JOURNAL_NAME in info
        await reopened.prompt("sends are not blocked")
    finally:
        await reopened.dispose()

    after = _binding(directory)
    assert (
        after["explicit_local"] is True
        and after["manager"]["digest"] != before["manager"]["digest"]
    )
    assert after["manager"]["pins"] == before["manager"]["pins"]
    (row,) = _journal(directory)
    assert row["team"] == TEAM and row["reason"] == "local definition changed (prose-only)"
    assert (row["old_digest"], row["new_digest"]) == (before["digest"], after["digest"])
    assert row["changed_roles"] == [
        {
            "role": "lead",
            "id": before["manager"]["id"],
            "old_digest": before["manager"]["digest"],
            "new_digest": after["manager"]["digest"],
        }
    ]
    assert row["removed_roles"] == [] and row["removed_teams"] == []

    # Second open: the binding now matches, so no notice and no second row.
    again = await _reopen(tmp_path)
    try:
        assert again.active_team_name == TEAM and not again.attachment_restore_info
        assert not again.attachment_restore_notice
    finally:
        await again.dispose()
    assert len(_journal(directory)) == 1


def test_mixed_member_and_manager_prose_drift_restores(tmp_path: Path) -> None:
    """The pergamondev shape: manager plus member prose drift together."""
    _, directory = _bound(tmp_path, extra=("qa-tester", "iac-engineer"))
    agents = AgentRegistry(tmp_path)
    for name in ("lead", "designer", "iac-engineer"):
        _prose(agents, name, f"Rewritten {name} brief.")
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    changed = {row["role"] for row in authority.rederived["changed_roles"]}
    assert changed == {"lead", "designer", "iac-engineer"}
    assert len(_journal(directory)) == 1


def test_roster_contraction_restores_as_narrowed(tmp_path: Path) -> None:
    """The marketing shape: a slot removed after binding with no roster receipt.

    A bare contraction of an account-scoped flat roster is already continued
    by ``_local_roster_continuation``; that proof gives up as soon as anything
    else differs (here the lead's prose too), which is where the census
    session fell through to a refusal. Both changes are journaled together.
    """
    team, directory = _bound(tmp_path)
    TeamRegistry(tmp_path).update_team(
        team.id, TeamEditFields(members=[TeamMember(role="reviewer"), TeamMember(role="designer")])
    )
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    authority = _restore(tmp_path, directory)
    assert authority.rederived is not None
    assert authority.rederived["removed_roles"] == ["qa-tester"]
    assert [row["role"] for row in authority.rederived["changed_roles"]] == ["lead"]
    assert authority.rederived["reason"] == "local definition changed (prose-only/narrowed)"
    assert "qa-tester" not in _binding(directory)["delegation"]["roles"]
    notice = move_team.rederivation_notice(authority.rederived)
    assert "instructions changed for lead" in notice and "removed qa-tester" in notice


def test_bare_roster_contraction_still_restores(tmp_path: Path) -> None:
    team, directory = _bound(tmp_path)
    TeamRegistry(tmp_path).update_team(
        team.id, TeamEditFields(members=[TeamMember(role="reviewer"), TeamMember(role="designer")])
    )
    _restore(tmp_path, directory)  # either proof may take it; it must not refuse
    assert "qa-tester" not in _binding(directory)["delegation"]["roles"]


@pytest.mark.parametrize(
    ("edit", "named"),
    [
        pytest.param(
            lambda root, team: TeamRegistry(root).update_team(
                team.id,
                TeamEditFields(
                    members=[
                        *team.members,
                        TeamMember(role="intruder"),
                    ]
                ),
            ),
            "roles added to the roster: intruder",
            id="added-role",
        ),
        pytest.param(
            lambda root, team: _tags(
                AgentRegistry(root), "reviewer", ["role", "tools:read,grep,web_fetch"]
            ),
            "role 'reviewer' gained tool pins: web_fetch",
            id="new-pin",
        ),
        pytest.param(
            lambda root, team: _tags(AgentRegistry(root), "reviewer", ["role"]),
            "role 'reviewer' gained unrestricted tools",
            id="unrestricted-tools",
        ),
        pytest.param(
            lambda root, team: _tags(
                AgentRegistry(root), "reviewer", ["role", "tools:read,grep", "delegate:yes"]
            ),
            "role 'reviewer' gained delegation",
            id="may-delegate",
        ),
        pytest.param(
            lambda root, team: TeamRegistry(root).update_team(
                team.id, TeamEditFields(members=[*team.members, TeamMember(role="designer")])
            ),
            f"team '{TEAM}' gained roster slots",
            id="duplicated-slot",
        ),
        pytest.param(
            lambda root, team: _hosting(root, "designer", "openai"),
            "role 'designer' changed and it pins hosting openai",
            id="hosting-floor",
        ),
        pytest.param(
            lambda root, team: _tags(AgentRegistry(root), "designer", ["role", "class:proactive"]),
            "role 'designer' changed and its class is proactive",
            id="proactive-floor",
        ),
    ],
)
def test_a_widening_refuses_with_an_actionable_message(
    tmp_path: Path, edit: Any, named: str
) -> None:
    team, directory = _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")  # plus prose drift
    edit(tmp_path, team)
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    text = str(refused.value)
    assert named in text, text
    assert text.endswith(f"run /team {TEAM} in this session to accept the current definition")
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


def test_a_higher_depth_is_a_widening() -> None:
    """``max_depth`` is clamped to the record on restore; the predicate still
    refuses a record that exceeds it (defence in depth)."""
    expected = {
        "name": "t",
        "id": "i",
        "manager": {
            "name": "m",
            "id": "m1",
            "kind": "role",
            "digest": "d",
            "pins": [],
            "unrestricted_tools": False,
            "may_delegate": True,
            "readonly_shell": False,
        },
        "delegation": {"teams": {"t": {"id": "i"}}, "roles": {}, "max_depth": 2},
    }
    actual = {
        **expected,
        "delegation": {"teams": {"t": {"id": "i"}}, "roles": {}, "max_depth": 3},
    }
    snapshot = cast(
        Any, SimpleNamespace(teams={}, roles={}, manager=(expected["manager"], None, ""))
    )
    assert (
        move_team._rederivation_widening(expected, snapshot, actual) == "delegation depth rose to 3"
    )
    assert move_team._rederivation_widening(expected, snapshot, expected) is None


@pytest.mark.parametrize("marker", ["mesh", "fork-boundary", "non-explicit", "team-id"])
def test_non_local_or_replaced_bindings_stay_strict(tmp_path: Path, marker: str) -> None:
    from local_operator.fork import FORK_BOUNDARY_NAME
    from local_operator.session.placement import MESH_STAMP_NAME

    team, directory = _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    if marker == "mesh":
        (directory / MESH_STAMP_NAME).write_text("{}")
    elif marker == "fork-boundary":
        (directory / FORK_BOUNDARY_NAME).write_text("{}")
    elif marker == "non-explicit":
        path = directory / LOCAL_BINDING_NAME
        raw = json.loads(path.read_text())
        raw[KEY]["explicit_local"] = False
        path.write_text(json.dumps(raw))
    else:
        registry = TeamRegistry(tmp_path)
        registry.delete_team(team.id)
        registry.create_team(
            TeamEditFields(name=TEAM, manager="lead", members=[TeamMember(role="reviewer")])
        )
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    with pytest.raises(TeamIdentityRefused) as refused:
        _restore(tmp_path, directory)
    if marker == "team-id":
        # Locally chosen, so it reaches the re-derivation -- which names it.
        assert f"team '{TEAM}' is now a different definition" in str(refused.value)
    else:
        assert "accept the current definition" not in str(refused.value), refused.value
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


def test_a_failed_binding_write_authorises_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, directory = _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    before = (directory / LOCAL_BINDING_NAME).read_bytes()

    def fail(*_args: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(move_team, "_write_local_binding", fail)
    with pytest.raises(OSError):
        _restore(tmp_path, directory)
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []


def test_cold_preview_agrees_and_writes_nothing(tmp_path: Path) -> None:
    from local_operator.session.attached import AttachedSession

    _, directory = _bound(tmp_path)
    _prose(AgentRegistry(tmp_path), "lead", "Rewritten lead brief.")
    before = (directory / LOCAL_BINDING_NAME).read_bytes()
    attached = cast("AttachedSession", SimpleNamespace(_config_dir=tmp_path, _session_id=SID))
    # The cold frame names the team the warm restore will now attach...
    assert AttachedSession._cold_bound_team(attached) == TEAM
    # ...and never re-derives, journals or rebinds itself.
    assert (directory / LOCAL_BINDING_NAME).read_bytes() == before
    assert _journal(directory) == []
    assert _restore(tmp_path, directory).rederived is not None


@pytest.mark.asyncio
async def test_team_command_repairs_a_widened_binding(tmp_path: Path) -> None:
    """The refusal's one-step repair: an explicit ``/team <name>`` re-binds."""
    from local_operator.tools.team_tool import (  # noqa: F401 - same path as /team
        execute_team,
    )

    _, directory = _bound(tmp_path)
    _tags(AgentRegistry(tmp_path), "reviewer", ["role", "tools:read,grep,web_fetch"])
    refused = await _reopen(tmp_path)
    try:
        assert refused.active_team is None and refused._unresolved_team == TEAM
        notice = refused.attachment_restore_notice
        assert "role 'reviewer' gained tool pins: web_fetch" in notice, notice
        assert notice.endswith(f"run /team {TEAM} in this session to accept the current definition")
        team = refused.team_registry.get_team_by_name(TEAM)
        refused.attach_team(team)  # what /team <name> calls
        assert refused.active_team_name == TEAM
    finally:
        await refused.dispose()
    assert "web_fetch" in _binding(directory)["delegation"]["roles"]["reviewer"]["pins"]
    repaired = await _reopen(tmp_path)
    try:
        assert repaired.active_team_name == TEAM and not repaired.attachment_restore_notice
        assert not repaired.attachment_restore_info
    finally:
        await repaired.dispose()
